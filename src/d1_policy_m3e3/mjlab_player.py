#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 D1 Policy M3E-3 contributors
"""Interactive pure-BASE mjlab (MuJoCo Warp) player for DynaMimic-D1 COMFix+WM-V1.

Default runtime: 200 Hz physics (sim_dt=0.005 s), decimation 4, 50 Hz policy.
Keyboard: W/S vx, A/D vy, Q/E wz, T/G height, R/F pitch, Space zero velocity,
H home posture, C camera, P pause, Backspace reset, Escape quit.
Focus loss immediately clears held keys.

CPU-only preflight (no GPU, no window, no physics steps):
  PYTHONPATH=src CUDA_VISIBLE_DEVICES="" python -m d1_policy_m3e3.mjlab_player --dry-run-preflight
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
    load_verified_config,
    verify_frozen_assets,
)
from .frozen_assets import ACTOR_DEPLOY_SHA256, CFG_SHA256
from .interface import (
    DECIMATION,
    SIM_DT,
    STEP_DT,
    W0_VEL_CMD_SCALES,
    map_isaac_to_sm_16,
    sm_proprio_cmd_to_isaac_obs59,
)
from .policy import load_actor_from_file


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _build_glfw_keymap(glfw_mod: Any) -> dict[int, str]:
    return {
        glfw_mod.KEY_W: "W",
        glfw_mod.KEY_S: "S",
        glfw_mod.KEY_A: "A",
        glfw_mod.KEY_D: "D",
        glfw_mod.KEY_Q: "Q",
        glfw_mod.KEY_E: "E",
        glfw_mod.KEY_T: "T",
        glfw_mod.KEY_G: "G",
        glfw_mod.KEY_R: "R",
        glfw_mod.KEY_F: "F",
        glfw_mod.KEY_SPACE: "SPACE",
        glfw_mod.KEY_H: "H",
        glfw_mod.KEY_C: "C",
        glfw_mod.KEY_P: "P",
        glfw_mod.KEY_BACKSPACE: "BACKSPACE",
        glfw_mod.KEY_ESCAPE: "ESCAPE",
    }


def _configure_camera(cam: Any, mujoco_mod: Any, mode: str, base_body_id: int, anchor_xy: tuple[float, float]) -> None:
    if mode == "FIXED_TOP":
        cam.type = mujoco_mod.mjtCamera.mjCAMERA_FREE
        cam.lookat[0] = float(anchor_xy[0])
        cam.lookat[1] = float(anchor_xy[1])
        cam.lookat[2] = 0.30
        cam.distance = 3.5
        cam.azimuth = 90.0
        cam.elevation = -89.0
    else:
        cam.type = mujoco_mod.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = int(base_body_id)
        cam.distance = 2.2
        cam.azimuth = 135.0
        cam.elevation = -22.0


def _preflight(args: argparse.Namespace) -> int:
    frozen = verify_frozen_assets()
    cfg, cfg_sha = load_verified_config(args.cfg, args.expected_cfg_sha)
    limits = CommandLimits.from_cfg(cfg)
    actor_cpu, actor_sha = load_actor_from_file(
        args.actor_deploy, expected_sha256=args.expected_actor_sha, device="cpu"
    )
    import glfw
    import mujoco

    from .sim_mjlab import make_play_env_cfg, validate_mjcf_asset

    mjcf_info = validate_mjcf_asset()
    env_cfg = make_play_env_cfg(seed=int(args.seed))
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        raise RuntimeError("PREFLIGHT_INITIALIZED_CUDA")
    summary = build_preflight_summary(
        engine="mjlab_mujoco_warp",
        cfg=cfg,
        cfg_sha=cfg_sha,
        actor=actor_cpu,
        actor_sha=actor_sha,
        limits=limits,
        extra={
            "frozen_assets_verified": len(frozen),
            "python_version": sys.version.split()[0],
            "torch_version": str(torch.__version__),
            "mujoco_version": str(mujoco.__version__),
            "glfw_version": str(getattr(glfw, "__version__", "installed")),
            "mjlab_mjcf": mjcf_info,
            "mjlab_env_cfg": {
                "decimation": int(env_cfg.decimation),
                "sim_timestep_s": float(env_cfg.sim.mujoco.timestep),
                "step_dt_s": float(env_cfg.decimation * env_cfg.sim.mujoco.timestep),
                "episode_length_s": float(env_cfg.episode_length_s),
                "action_terms": list(env_cfg.actions.keys()),
                "observation_groups": list(env_cfg.observations.keys()),
                "sensors": [getattr(s, "name", "") for s in env_cfg.scene.sensors],
                "commands_configured": list(env_cfg.commands.keys()),
                "events_configured": list(env_cfg.events.keys()),
            },
            "use_gpu": False,
        },
    )
    if args.out_dir is not None:
        _atomic_json(args.out_dir / "preflight_mjlab_play.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Interactive pure-BASE mjlab player for DynaMimic-D1 COMFix+WM-V1.")
    ap.add_argument("--actor-deploy", type=Path, default=DEFAULT_ACTOR_PATH)
    ap.add_argument("--expected-actor-sha", type=str, default=ACTOR_DEPLOY_SHA256)
    ap.add_argument("--cfg", type=Path, default=DEFAULT_CFG_PATH)
    ap.add_argument("--expected-cfg-sha", type=str, default=CFG_SHA256)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--no-terminal-hud", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument(
        "--dry-run-preflight",
        action="store_true",
        help="CPU-only preflight: verify assets, 59D parity, MJCF compile and env cfg (0 GPU, no window).",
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

    import glfw
    import mujoco
    from mjlab.envs import ManagerBasedRlEnv

    from .sensors import read_foot_and_nonwheel_200hz
    from .sim_mjlab import make_play_env_cfg

    t0_boot = time.monotonic()
    controller = CommandController(limits)
    telemetry = TelemetryTracker()

    def _sig_handler(_signum: int, _frame: Any) -> None:
        controller.exit_requested = True

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    base_env = None
    env_cfg = None
    window = None
    orig_update = None
    unwrapped = None
    actor = None
    status = "ERROR"
    err_msg = ""
    try:
        env_cfg = make_play_env_cfg(seed=int(args.seed))
        actor, actor_sha = load_actor_from_file(
            args.actor_deploy, expected_sha256=args.expected_actor_sha, device=args.device
        )
        base_env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
        unwrapped = base_env
        robot = unwrapped.scene["robot"]
        foot_sensor = unwrapped.scene["foot_ground_forces"]
        nw_sensor = unwrapped.scene["nonwheel_support"]
        origins = unwrapped.scene.env_origins.detach()
        foot_body_ids = torch.tensor(
            robot.find_bodies([f"{w}_foot" for w in ("FL", "FR", "RL", "RR")], preserve_order=True)[0],
            device=args.device,
            dtype=torch.long,
        )
        wheel_jids = torch.tensor(
            robot.find_joints([f"{w}_foot_joint" for w in ("FL", "FR", "RL", "RR")], preserve_order=True)[0],
            device=args.device,
            dtype=torch.long,
        )
        orig_update = unwrapped.scene.update
        sub_state: dict[str, Any] = {"active": False, "sim_t": 0.0}

        def _wrapped_update(dt: float = 0.0) -> None:
            orig_update(dt)
            if not sub_state["active"]:
                return
            sub_state["sim_t"] += SIM_DT
            with torch.no_grad():
                sr = read_foot_and_nonwheel_200hz(foot_sensor, nw_sensor)
                fz_4_np = sr["foot_fz_4"][0].detach().cpu().numpy()
                nw_fz_val = float(sr["nonwheel_fz_sum"][0].detach().item())
                telemetry.update_substep(fz_4_np, nw_fz_val, sim_time_s=sub_state["sim_t"])

        unwrapped.scene.update = _wrapped_update

        base_env.reset()
        telemetry.reset(increment_count=False)

        def _read_pose_tuple() -> tuple[float, float, float]:
            pw = (robot.data.root_link_pos_w[0] - origins[0]).detach().cpu().numpy()
            qw = robot.data.root_link_quat_w[0].detach().cpu().numpy()
            yw, _pw, _rw = quat_wxyz_to_ypr_rad(qw)
            return float(pw[0]), float(pw[1]), float(yw)

        if not glfw.init():
            raise RuntimeError("GLFW_INIT_FAILED: check DISPLAY and OpenGL drivers")
        window = glfw.create_window(
            int(args.width), int(args.height), "D1 Policy M3E-3 [mjlab | pure BASE | 50Hz/200Hz]", None, None
        )
        if not window:
            raise RuntimeError("GLFW_CREATE_WINDOW_FAILED")
        glfw.make_context_current(window)
        glfw.swap_interval(1)

        mjm = unwrapped.sim.mj_model
        mjd = mujoco.MjData(mjm)
        base_body_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        if base_body_id < 0:
            base_body_id = 1
        cam = mujoco.MjvCamera()
        opt = mujoco.MjvOption()
        mujoco.mjv_defaultCamera(cam)
        mujoco.mjv_defaultOption(opt)
        scn = mujoco.MjvScene(mjm, maxgeom=10000)
        con = mujoco.MjrContext(mjm, mujoco.mjtFontScale.mjFONTSCALE_150)
        keymap = _build_glfw_keymap(glfw)
        mouse_state = {"last_x": 0.0, "last_y": 0.0, "left": False, "right": False, "middle": False}

        def _on_key(_win: Any, key: int, _scancode: int, action: int, _mods: int) -> None:
            tok = keymap.get(key)
            if tok is None:
                return
            if action == glfw.PRESS:
                controller.on_key_event(tok, pressed=True, is_repeat=False)
            elif action == glfw.REPEAT:
                controller.on_key_event(tok, pressed=True, is_repeat=True)
            elif action == glfw.RELEASE:
                controller.on_key_event(tok, pressed=False, is_repeat=False)

        def _on_focus(_win: Any, focused: int) -> None:
            controller.on_focus_change(bool(focused))

        def _on_mouse_button(win: Any, button: int, action: int, _mods: int) -> None:
            down = action == glfw.PRESS
            if button == glfw.MOUSE_BUTTON_LEFT:
                mouse_state["left"] = down
            elif button == glfw.MOUSE_BUTTON_RIGHT:
                mouse_state["right"] = down
            elif button == glfw.MOUSE_BUTTON_MIDDLE:
                mouse_state["middle"] = down
            mx, my = glfw.get_cursor_pos(win)
            mouse_state["last_x"] = mx
            mouse_state["last_y"] = my

        def _on_cursor_pos(_win: Any, xpos: float, ypos: float) -> None:
            dx = xpos - mouse_state["last_x"]
            dy = ypos - mouse_state["last_y"]
            mouse_state["last_x"] = xpos
            mouse_state["last_y"] = ypos
            if not (mouse_state["left"] or mouse_state["right"] or mouse_state["middle"]):
                return
            _fb_w, fb_h = glfw.get_framebuffer_size(window)
            h_px = max(1, fb_h)
            if mouse_state["right"]:
                act = mujoco.mjtMouse.mjMOUSE_MOVE_H
            elif mouse_state["left"]:
                act = mujoco.mjtMouse.mjMOUSE_ROTATE_H
            else:
                act = mujoco.mjtMouse.mjMOUSE_ZOOM
            mujoco.mjv_moveCamera(mjm, act, dx / h_px, dy / h_px, cam)

        def _on_scroll(_win: Any, _xoff: float, yoff: float) -> None:
            mujoco.mjv_moveCamera(mjm, mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.05 * yoff, cam)

        glfw.set_key_callback(window, _on_key)
        glfw.set_window_focus_callback(window, _on_focus)
        glfw.set_mouse_button_callback(window, _on_mouse_button)
        glfw.set_cursor_pos_callback(window, _on_cursor_pos)
        glfw.set_scroll_callback(window, _on_scroll)

        def _sync_mjdata() -> None:
            sd = unwrapped.sim.data
            if mjm.nq > 0:
                mjd.qpos[:] = sd.qpos[0].detach().cpu().numpy()
                mjd.qvel[:] = sd.qvel[0].detach().cpu().numpy()
            if mjm.nu > 0:
                mjd.ctrl[:] = sd.ctrl[0].detach().cpu().numpy()
            if mjm.nmocap > 0:
                mjd.mocap_pos[:] = sd.mocap_pos[0].detach().cpu().numpy()
                mjd.mocap_quat[:] = sd.mocap_quat[0].detach().cpu().numpy()
            mjd.xfrc_applied[:] = sd.xfrc_applied[0].detach().cpu().numpy()
            mujoco.mj_forward(mjm, mjd)

        def _get_anchor_xy() -> tuple[float, float]:
            p = (robot.data.root_link_pos_w[0] - origins[0]).detach().cpu().numpy()
            return (float(p[0]), float(p[1]))

        anchor_xy = _get_anchor_xy()
        _configure_camera(cam, mujoco, controller.camera_mode, base_body_id, anchor_xy)
        print(
            f"[D1 Policy M3E-3 mjlab READY] actor={actor_sha[:12]} cfg={cfg_sha[:12]} mode=BASE",
            flush=True,
        )
        print(f"[KEYS] {KEYBIND_HELP_LINE}", flush=True)

        tick = 0
        t_next = time.monotonic()
        t_prev = t_next
        t_last_print = t_next
        with torch.no_grad():
            while not glfw.window_should_close(window) and not controller.exit_requested:
                glfw.poll_events()
                if controller.consume_reset_request():
                    base_env.reset()
                    controller.reset_state()
                    telemetry.reset(increment_count=True)
                    sub_state["sim_t"] = 0.0
                    anchor_xy = _get_anchor_xy()
                    if controller.camera_mode == "FIXED_TOP":
                        _configure_camera(cam, mujoco, controller.camera_mode, base_body_id, anchor_xy)
                    t_next = time.monotonic()
                if controller.consume_camera_toggle():
                    _configure_camera(cam, mujoco, controller.camera_mode, base_body_id, _get_anchor_xy())

                if not controller.paused:
                    cmd_5 = controller.step(STEP_DT)
                    cmd_t = torch.from_numpy(cmd_5).to(device=args.device, dtype=torch.float32).unsqueeze(0)
                    obs_dict = base_env.observation_manager.compute()
                    proprio_54 = obs_dict["actor"].to(device=args.device, dtype=torch.float32)
                    obs_59 = sm_proprio_cmd_to_isaac_obs59(proprio_54, cmd_t)
                    act_isaac = actor.act_inference(obs_59)
                    act_sm = map_isaac_to_sm_16(act_isaac)
                    if not bool(torch.isfinite(act_sm).all().item()):
                        raise RuntimeError("NONFINITE_POLICY_ACTION")
                    sub_state["sim_t"] = telemetry.sim_time_s
                    sub_state["active"] = True
                    base_env.step(act_sm)
                    sub_state["active"] = False

                    pos_w = (robot.data.root_link_pos_w[0] - origins[0]).detach().cpu().numpy()
                    quat_w = robot.data.root_link_quat_w[0].detach().cpu().numpy()
                    lin_b = robot.data.root_link_lin_vel_b[0].detach().cpu().numpy()
                    ang_b = robot.data.root_link_ang_vel_b[0].detach().cpu().numpy()
                    w_quat_4 = robot.data.body_link_quat_w[0, foot_body_ids, :].detach().cpu().numpy()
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
                    if controller.camera_mode == "FOLLOW" and (tick % 2 == 0):
                        _configure_camera(cam, mujoco, controller.camera_mode, base_body_id, _get_anchor_xy())
                else:
                    t_prev = time.monotonic()

                _sync_mjdata()
                fb_w, fb_h = glfw.get_framebuffer_size(window)
                viewport = mujoco.MjrRect(0, 0, max(1, fb_w), max(1, fb_h))
                mujoco.mjv_updateScene(mjm, mjd, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL.value, scn)
                mujoco.mjr_render(viewport, scn, con)
                mujoco.mjr_overlay(
                    mujoco.mjtFontScale.mjFONTSCALE_150,
                    mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                    viewport,
                    KEYBIND_HELP_LINE,
                    "",
                    con,
                )
                if telemetry.is_alert_active():
                    mujoco.mjr_overlay(
                        mujoco.mjtFontScale.mjFONTSCALE_200,
                        mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                        viewport,
                        f"!!! Fz > {telemetry.fz_alert_threshold_n:.0f} N ALERT !!!",
                        f"Peak {telemetry.peak_fz_n:.1f} N ({telemetry.peak_fz_wheel} @ {telemetry.peak_fz_time_s:.2f}s)",
                        con,
                    )
                glfw.swap_buffers(window)

                t_now = time.monotonic()
                if not args.no_terminal_hud and (t_now - t_last_print) >= 0.5:
                    print(telemetry.format_terminal_line(controller, "mjlab"), flush=True)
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
        if unwrapped is not None and orig_update is not None:
            try:
                unwrapped.scene.update = orig_update
            except Exception:
                pass
        if window is not None:
            try:
                glfw.destroy_window(window)
            except Exception:
                pass
        try:
            glfw.terminate()
        except Exception:
            pass
        if base_env is not None:
            try:
                base_env.close()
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
                summary = telemetry.to_summary_dict("mjlab_mujoco_warp")
                summary.update(
                    {
                        "status": status,
                        "wall_s": round(time.monotonic() - t0_boot, 3),
                        "physics_hz": int(round(1.0 / SIM_DT)),
                        "control_hz": int(round(1.0 / STEP_DT)),
                        "decimation": int(DECIMATION),
                        "error": err_msg[:2000],
                    }
                )
                _atomic_json(args.out_dir / "session_summary_mjlab.json", summary)
            except Exception:
                pass
        print(
            f"[D1 Policy M3E-3 mjlab EXIT] status={status} steps={telemetry.total_env_steps} peak_Fz={telemetry.peak_fz_n:.1f}N",
            flush=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
