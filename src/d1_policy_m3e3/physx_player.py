#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 D1 Policy M3E-3 contributors
"""Interactive pure-BASE Isaac Lab / PhysX player for DynaMimic-D1 COMFix+WM-V1.

Requires an Isaac Lab 0.54.2 / Isaac Sim 5.1.0 environment (Python 3.11).
Default runtime: 200 Hz physics (sim_dt=0.005 s), decimation 4, 50 Hz policy.
Keyboard: W/S vx, A/D vy, Q/E wz, T/G height, R/F pitch, Space zero velocity,
H home posture, C camera, P pause, Backspace reset, Escape quit.
Focus loss immediately clears held keys.

CPU-only preflight (no GPU, no Kit/AppLauncher import, no physics steps):
  PYTHONPATH=src CUDA_VISIBLE_DEVICES="" python -m d1_policy_m3e3.physx_player --dry-run-preflight
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np
import torch

from .commands import (
    CommandController,
    CommandLimits,
    KEYBIND_HELP_LINE,
    TelemetryTracker,
    build_preflight_summary,
    quat_wxyz_to_ypr_rad,
    wheel_tilt_deg_from_quat_wxyz,
)
from .config import (
    DEFAULT_ACTOR_PATH,
    DEFAULT_CFG_PATH,
    ISAAC_DYNAMICS_USD_PATH,
    ISAAC_URDF_PATH,
    ISAAC_VISUAL_USD_PATH,
    load_verified_config,
    verify_frozen_assets,
)
from .frozen_assets import ACTOR_DEPLOY_SHA256, CFG_SHA256
from .interface import (
    DECIMATION,
    SIM_DT,
    STEP_DT,
    W0_ISAAC_JOINT_ORDER,
    W0_VEL_CMD_SCALES,
    build_proprio_54,
    map_isaac_to_sm_16,
    sm_proprio_cmd_to_isaac_obs59,
)
from .policy import load_actor_from_file


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _build_carb_keymap(keyboard_input_enum: Any) -> dict[Any, str]:
    K = keyboard_input_enum
    return {
        K.W: "W",
        K.S: "S",
        K.A: "A",
        K.D: "D",
        K.Q: "Q",
        K.E: "E",
        K.T: "T",
        K.G: "G",
        K.R: "R",
        K.F: "F",
        K.SPACE: "SPACE",
        K.H: "H",
        K.C: "C",
        K.P: "P",
        K.BACKSPACE: "BACKSPACE",
        K.ESCAPE: "ESCAPE",
    }


def _apply_camera(raw_env: Any, mode: str, robot_pos_w: np.ndarray, anchor_xy: tuple[float, float]) -> None:
    if mode == "FIXED_TOP":
        ax, ay = float(anchor_xy[0]), float(anchor_xy[1])
        raw_env.sim.set_camera_view(eye=[ax, ay - 0.01, 3.6], target=[ax, ay, 0.30])
    else:
        px, py, pz = float(robot_pos_w[0]), float(robot_pos_w[1]), float(robot_pos_w[2])
        raw_env.sim.set_camera_view(
            eye=[px + 1.5, py - 1.5, max(0.85, pz + 0.65)],
            target=[px, py, max(0.25, pz)],
        )


def _urdf_summary(path: Path) -> dict[str, Any]:
    root = ET.parse(path).getroot()
    links = [el.attrib.get("name") for el in root.findall("link")]
    joints = [el.attrib.get("name") for el in root.findall("joint")]
    return {
        "urdf_path": str(path),
        "link_count": len(links),
        "joint_count": len(joints),
        "links": links,
        "joints": joints,
    }


def _preflight(args: argparse.Namespace) -> int:
    frozen = verify_frozen_assets()
    cfg, cfg_sha = load_verified_config(args.cfg, args.expected_cfg_sha)
    limits = CommandLimits.from_cfg(cfg)
    actor_cpu, actor_sha = load_actor_from_file(
        args.actor_deploy, expected_sha256=args.expected_actor_sha, device="cpu"
    )
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        raise RuntimeError("PREFLIGHT_INITIALIZED_CUDA")
    usd_path = ISAAC_VISUAL_USD_PATH if args.usd_mode == "visual" else ISAAC_DYNAMICS_USD_PATH
    urdf = _urdf_summary(ISAAC_URDF_PATH)
    joint_names_ok = all(n in urdf["joints"] for n in W0_ISAAC_JOINT_ORDER)
    if not joint_names_ok:
        raise RuntimeError("URDF_JOINT_NAMES_MISMATCH")
    summary = build_preflight_summary(
        engine="isaaclab_0.54.2_physx",
        cfg=cfg,
        cfg_sha=cfg_sha,
        actor=actor_cpu,
        actor_sha=actor_sha,
        limits=limits,
        extra={
            "frozen_assets_verified": len(frozen),
            "python_version": sys.version.split()[0],
            "torch_version": str(torch.__version__),
            "usd_mode": args.usd_mode,
            "usd_asset": str(usd_path),
            "usd_asset_exists": usd_path.is_file(),
            "dynamics_usd_asset": str(ISAAC_DYNAMICS_USD_PATH),
            "visual_usd_asset": str(ISAAC_VISUAL_USD_PATH),
            "isaac_urdf": urdf,
            "urdf_contains_all_16_policy_joints": joint_names_ok,
            "isaaclab_imported": False,
            "app_launcher_imported": False,
            "isaaclab_app_launched": False,
            "render_every": max(1, int(args.render_every)),
            "use_gpu": False,
        },
    )
    if args.out_dir is not None:
        _atomic_json(args.out_dir / "preflight_physx_play.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Interactive pure-BASE Isaac Lab PhysX player for DynaMimic-D1 COMFix+WM-V1.")
    ap.add_argument("--actor-deploy", type=Path, default=DEFAULT_ACTOR_PATH)
    ap.add_argument("--expected-actor-sha", type=str, default=ACTOR_DEPLOY_SHA256)
    ap.add_argument("--cfg", type=Path, default=DEFAULT_CFG_PATH)
    ap.add_argument("--expected-cfg-sha", type=str, default=CFG_SHA256)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--usd-mode", choices=["visual", "dynamics"], default="visual")
    ap.add_argument("--render-every", type=int, default=1)
    ap.add_argument("--no-terminal-hud", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument(
        "--dry-run-preflight",
        action="store_true",
        help="CPU-only preflight: verify assets, 59D parity, URDF/USD presence (0 GPU, no Kit import).",
    )
    args = ap.parse_args(argv)

    try:
        verify_frozen_assets()
    except Exception as exc:
        print(f"[preflight] asset verification failed: {exc}", file=sys.stderr)
        return 2
    if args.dry_run_preflight:
        try:
            return _preflight(args)
        except Exception as exc:
            print(f"[preflight] {type(exc).__name__}: {exc}", file=sys.stderr)
            traceback.print_exc()
            return 1

    os.environ.setdefault("DISPLAY", ":1")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(key, "4")

    try:
        cfg, cfg_sha = load_verified_config(args.cfg, args.expected_cfg_sha)
        limits = CommandLimits.from_cfg(cfg)
    except Exception as exc:
        print(f"[launch] config verification failed: {exc}", file=sys.stderr)
        return 2

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(headless=False, device=args.device)
    sim_app = app_launcher.app

    t0_boot = time.monotonic()
    render_every = max(1, int(args.render_every))
    controller = CommandController(limits)
    telemetry = TelemetryTracker()
    usd_path = ISAAC_VISUAL_USD_PATH if args.usd_mode == "visual" else ISAAC_DYNAMICS_USD_PATH

    def _sig_handler(_signum: int, _frame: Any) -> None:
        controller.exit_requested = True

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    env_handles: dict[str, Any] | None = None
    inp = None
    kbd = None
    sub_kbd = None
    sub_focus = None
    actor = None
    status = "ERROR"
    err_msg = ""
    try:
        import carb.input
        import omni.appwindow
        from .physx_env import build_play_env, make_play_env_cfg

        actor, actor_sha = load_actor_from_file(
            args.actor_deploy, expected_sha256=args.expected_actor_sha, device=args.device
        )
        env_cfg = make_play_env_cfg(usd_path=usd_path, num_envs=1, seed=int(args.seed), device=args.device)
        env_handles = build_play_env(env_cfg, seed=int(args.seed))
        raw = env_handles["raw"]
        robot = env_handles["robot"]
        cs = env_handles["contact_sensor"]
        foot_body_ids = env_handles["foot_body_ids"]
        foot_cs_ids = env_handles["foot_cs_ids"]
        non_foot_cs_ids = env_handles["non_foot_cs_ids"]
        joint_ids = env_handles["joint_ids"]
        origins = raw.scene.env_origins
        dev = raw.device

        def _reset_scene() -> np.ndarray:
            raw.reset()
            root_st = robot.data.default_root_state.clone()
            root_st[:, :2] = origins[:, :2]
            root_st[:, 3:7] = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev)
            root_st[:, 7:] = 0.0
            robot.write_root_state_to_sim(root_st)
            robot.write_joint_state_to_sim(
                robot.data.default_joint_pos.clone(),
                torch.zeros_like(robot.data.default_joint_vel),
            )
            raw.scene.write_data_to_sim()
            raw.sim.forward()
            raw.scene.update(dt=0.0)
            return (robot.data.root_pos_w[0] - origins[0]).detach().cpu().numpy().copy()

        pos_w_init = _reset_scene()
        anchor_xy = (float(pos_w_init[0]), float(pos_w_init[1]))
        _apply_camera(raw, controller.camera_mode, pos_w_init, anchor_xy)

        def _read_pose_tuple() -> tuple[float, float, float]:
            pw = (robot.data.root_pos_w[0] - origins[0]).detach().cpu().numpy()
            qw = robot.data.root_quat_w[0].detach().cpu().numpy()
            yw, _pw, _rw = quat_wxyz_to_ypr_rad(qw)
            return float(pw[0]), float(pw[1]), float(yw)

        keymap = _build_carb_keymap(carb.input.KeyboardInput)
        appwindow = omni.appwindow.get_default_app_window()
        inp = carb.input.acquire_input_interface()
        kbd = appwindow.get_keyboard()
        win_iface = None
        os_win = None
        try:
            import carb.windowing

            win_iface = carb.windowing.acquire_windowing_interface()
            os_win = appwindow.get_window()
        except Exception:
            win_iface = None
            os_win = None

        def _on_key(event: Any, *_a: Any, **_kw: Any) -> bool:
            tok = keymap.get(event.input)
            if tok is None:
                return True
            et = event.type
            if et == carb.input.KeyboardEventType.KEY_PRESS:
                controller.on_key_event(tok, pressed=True, is_repeat=False)
            elif et == carb.input.KeyboardEventType.KEY_REPEAT:
                controller.on_key_event(tok, pressed=True, is_repeat=True)
            elif et == carb.input.KeyboardEventType.KEY_RELEASE:
                controller.on_key_event(tok, pressed=False, is_repeat=False)
            return True

        sub_kbd = inp.subscribe_to_keyboard_events(kbd, _on_key)
        try:
            focus_stream = appwindow.get_window_focus_event_stream()

            def _on_focus_evt(evt: Any) -> None:
                is_f = bool(evt.payload.get("focused", True)) if hasattr(evt, "payload") else True
                controller.on_focus_change(is_f)

            sub_focus = focus_stream.create_subscription_to_pop(_on_focus_evt, name="m3e3_focus")
        except Exception:
            sub_focus = None

        last_action_sm = torch.zeros((1, 16), device=dev, dtype=torch.float32)
        sim_t = 0.0
        tick = 0
        t_next = time.monotonic()
        t_prev = t_next
        t_last_print = t_next
        print(
            f"[D1 Policy M3E-3 PhysX READY] actor={actor_sha[:12]} cfg={cfg_sha[:12]} mode=BASE usd={args.usd_mode}",
            flush=True,
        )
        print(f"[KEYS] {KEYBIND_HELP_LINE}", flush=True)

        with torch.no_grad():
            while sim_app.is_running() and not controller.exit_requested:
                if win_iface is not None and os_win is not None:
                    try:
                        focused_now = bool(win_iface.is_window_focused(os_win))
                        if not focused_now and controller.focused:
                            controller.on_focus_change(False)
                        elif focused_now and not controller.focused:
                            controller.on_focus_change(True)
                    except Exception:
                        pass

                if controller.consume_reset_request():
                    pos_w_r = _reset_scene()
                    last_action_sm.zero_()
                    controller.reset_state()
                    telemetry.reset(increment_count=True)
                    sim_t = 0.0
                    anchor_xy = (float(pos_w_r[0]), float(pos_w_r[1]))
                    _apply_camera(raw, controller.camera_mode, pos_w_r, anchor_xy)
                    t_next = time.monotonic()

                if controller.consume_camera_toggle():
                    pw_now = (robot.data.root_pos_w[0] - origins[0]).detach().cpu().numpy()
                    anchor_xy = (float(pw_now[0]), float(pw_now[1]))
                    _apply_camera(raw, controller.camera_mode, pw_now, anchor_xy)

                if controller.paused:
                    sim_app.update()
                    t_prev = time.monotonic()
                    time.sleep(STEP_DT)
                    tick += 1
                    continue

                cmd_5 = controller.step(STEP_DT)
                cmd_t = torch.from_numpy(cmd_5).to(device=dev, dtype=torch.float32).unsqueeze(0)

                q_rel = robot.data.joint_pos[:, joint_ids] - robot.data.default_joint_pos[:, joint_ids]
                qd_rel = robot.data.joint_vel[:, joint_ids]
                g_b = robot.data.projected_gravity_b
                w_b = robot.data.root_ang_vel_b
                proprio_54 = build_proprio_54(g_b, w_b, q_rel, qd_rel, last_action_sm)
                obs_59 = sm_proprio_cmd_to_isaac_obs59(proprio_54, cmd_t)
                act_isaac = actor.act_inference(obs_59)
                act_sm = map_isaac_to_sm_16(act_isaac)
                if not bool(torch.isfinite(act_sm).all().item()):
                    raise RuntimeError("NONFINITE_POLICY_ACTION")
                last_action_sm = act_sm.clone()

                do_render_step = (tick % render_every == 0)
                raw.action_manager.process_action(act_sm)
                for sub_k in range(DECIMATION):
                    raw.action_manager.apply_action()
                    raw.scene.write_data_to_sim()
                    do_r = bool(do_render_step and sub_k == DECIMATION - 1)
                    raw.sim.step(render=do_r)
                    raw.scene.update(dt=SIM_DT)
                    sim_t += SIM_DT
                    fz_4_np = cs.data.net_forces_w[0, foot_cs_ids, 2].clamp_min(0.0).detach().cpu().numpy()
                    nw_fz_val = float(
                        torch.linalg.norm(cs.data.net_forces_w[0, non_foot_cs_ids, :], dim=-1).max().item()
                    )
                    telemetry.update_substep(fz_4_np, nw_fz_val, sim_time_s=sim_t)

                pos_w = (robot.data.root_pos_w[0] - origins[0]).detach().cpu().numpy()
                quat_w = robot.data.root_quat_w[0].detach().cpu().numpy()
                lin_b = robot.data.root_lin_vel_b[0].detach().cpu().numpy()
                ang_b = robot.data.root_ang_vel_b[0].detach().cpu().numpy()
                w_quat_4 = robot.data.body_quat_w[0, foot_body_ids, :].detach().cpu().numpy()
                yaw_rad, pitch_rad, _roll_rad = quat_wxyz_to_ypr_rad(quat_w)
                tilt_deg_4 = wheel_tilt_deg_from_quat_wxyz(w_quat_4)
                actual_5d = np.array([lin_b[0], lin_b[1], ang_b[2], pos_w[2], pitch_rad], dtype=np.float64)
                t_now = time.monotonic()
                rtf_inst = STEP_DT / max(1e-6, t_now - t_prev)
                t_prev = t_now
                telemetry.update_step(
                    cmd_5d=cmd_5,
                    actual_5d=actual_5d,
                    tilt_deg_4=tilt_deg_4,
                    pos_w=pos_w,
                    yaw_deg=math.degrees(yaw_rad),
                    rtf_inst=rtf_inst,
                )
                if controller.camera_mode == "FOLLOW" and (tick % max(render_every, 2) == 0):
                    _apply_camera(raw, controller.camera_mode, pos_w, anchor_xy)
                if not args.no_terminal_hud and (t_now - t_last_print) >= 0.5:
                    print(telemetry.format_terminal_line(controller, "PhysX"), flush=True)
                    t_last_print = t_now
                tick += 1
                t_next = max(t_next + STEP_DT, time.monotonic())
                sleep_s = t_next - time.monotonic()
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
        status = "COMPLETE"
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        print(err_msg, file=sys.stderr, flush=True)
        return 1
    finally:
        if sub_focus is not None:
            try:
                sub_focus.unsubscribe()
            except Exception:
                pass
        if inp is not None and kbd is not None and sub_kbd is not None:
            try:
                inp.unsubscribe_to_keyboard_events(kbd, sub_kbd)
            except Exception:
                pass
        if env_handles is not None and env_handles.get("raw") is not None:
            try:
                env_handles["raw"].close()
            except Exception:
                pass
        del actor
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            try:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            except Exception:
                pass
        if args.out_dir is not None:
            try:
                summary = telemetry.to_summary_dict("isaaclab_0.54.2_physx")
                summary.update(
                    {
                        "status": status,
                        "wall_s": round(time.monotonic() - t0_boot, 3),
                        "physics_hz": int(round(1.0 / SIM_DT)),
                        "control_hz": int(round(1.0 / STEP_DT)),
                        "decimation": int(DECIMATION),
                        "usd_mode": args.usd_mode,
                        "error": err_msg[:2000],
                    }
                )
                _atomic_json(args.out_dir / "session_summary_physx.json", summary)
            except Exception:
                pass
        try:
            sim_app.close()
        except Exception:
            pass
        print(
            f"[D1 Policy M3E-3 PhysX EXIT] status={status} steps={telemetry.total_env_steps} peak_Fz={telemetry.peak_fz_n:.1f}N",
            flush=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
