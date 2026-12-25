#!/usr/bin/env python3
"""Standalone same-protocol E2 mjlab (MuJoCo Warp) 5 x 62 s pure-BASE holds.

Exact protocol budget: 5 scenarios x 3,100 steps = 15,500 active env steps
(0 padding, 62,000 physics substeps; effective report window t=2.0 s -> 62.0 s).
Control is STRICT pure BASE actor (no outer loop, no wheel lock). Does not use
the sealed final-test matrix.

Machine requirements: mjlab 1.6.0 / mujoco-warp 4.0.1 / torch 2.14.1 (Py3.13
training environment). --dry-run-preflight is CPU-only (0 GPU).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any

for _tv in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_tv, "2")

import numpy as np
import torch

try:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

TRAINING_ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = TRAINING_ROOT.parent
for _p in (str(TRAINING_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.d1_loco.sm_native_5d.interface import (  # noqa: E402
    DECIMATION,
    compute_sha256,
    map_isaac_to_sm_16,
    sm_proprio_cmd_to_isaac_obs59,
    w0_wheel_torque_sm,
)
from scripts.d1_loco.sm_native_5d_m3e import eval_common as EC  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e import frozen_contract as FC  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e import repro_ledger as RL  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e.eval_metrics import (  # noqa: E402
    HOLD_STEPS,
    build_hold_schedules,
    evaluate_m3d_rollout,
)
from scripts.d1_loco.sm_native_5d_m3e.launch_m3e3 import M3E3_CFG_SHA  # noqa: E402

WHEEL_NAMES = ("FL", "FR", "RL", "RR")
HOLD_STEPS = 3100
E2_CLEANUP_RESERVE_S = 10.0


def _wheel_tilt_deg_from_quat_wxyz(q_wxyz: np.ndarray) -> np.ndarray:
    qn = q_wxyz / np.maximum(np.linalg.norm(q_wxyz, axis=-1, keepdims=True), 1e-12)
    x, y = qn[..., 1], qn[..., 2]
    az = 1.0 - 2.0 * (x * x + y * y)
    return np.degrees(np.arcsin(np.clip(np.abs(az), 0.0, 1.0)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--actor-deploy", type=Path, default=EC.DEFAULT_DEPLOY_ACTOR)
    ap.add_argument("--expected-actor-sha", type=str, default=None)
    ap.add_argument("--train-summary", type=Path, default=None)
    ap.add_argument("--checkpoint", type=Path, default=None, help="Bound final checkpoint for retrained provenance")
    ap.add_argument("--cfg", type=Path, default=EC.DEFAULT_CFG)
    ap.add_argument("--contract", type=Path, default=EC.DEFAULT_CONTRACT)
    ap.add_argument("--budget-ledger", type=Path, default=RL.DEFAULT_BUDGET_LEDGER)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-eval-wall-s", type=float, default=150.0)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--render-keyframes", action="store_true")
    ap.add_argument("--dry-run-preflight", action="store_true")
    args = ap.parse_args(argv)

    try:
        wall_budget_info = RL.EvalWallBudget.validate_only(args.max_eval_wall_s, E2_CLEANUP_RESERVE_S)
    except ValueError as exc:
        print(f"INVALID_WALL_BUDGET: {exc}", file=sys.stderr)
        return 2
    try:
        cfg_sha = compute_sha256(args.cfg)
        if cfg_sha != M3E3_CFG_SHA:
            raise ValueError(f"CONFIG_SHA_MISMATCH: expected {M3E3_CFG_SHA}, got {cfg_sha}")
    except Exception as exc:
        print(f"CONFIG_BLOCKED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3
    try:
        contract, contract_sha = FC.load_verified_contract(args.contract)
    except FC.ContractGuardError as exc:
        print(f"CONTRACT_BLOCKED: {exc}", file=sys.stderr)
        return 3
    try:
        if contract.get("config_file_sha256") != cfg_sha:
            raise ValueError("CONTRACT_CONFIG_SHA_MISMATCH")
        prov = EC.verify_actor_file(
            args.actor_deploy,
            expected_sha=args.expected_actor_sha,
            train_summary=args.train_summary,
            expected_cfg_sha=cfg_sha,
            expected_contract_sha=contract_sha if args.train_summary is not None else None,
            checkpoint=args.checkpoint,
        )
    except Exception as exc:
        print(f"PROVENANCE_BLOCKED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3

    cfg = json.loads(args.cfg.read_text(encoding="utf-8"))
    hold_scs = build_hold_schedules(HOLD_STEPS)
    n_hold = len(hold_scs)
    planned_steps = n_hold * HOLD_STEPS

    if args.dry_run_preflight:
        actor_cpu, actor_sha = EC.load_verified_deploy_actor(
            args.actor_deploy, expected_sha=prov["artifact_sha256"], device="cpu"
        )
        obs59 = torch.zeros((2, 59), dtype=torch.float32)
        obs59[:, 5] = -1.0
        obs59[:, 57] = 0.35
        obs59[1, 9:14] = torch.tensor([0.0, 0.0, 0.0, 0.40, 0.174533])
        with torch.no_grad():
            act = actor_cpu.act_inference(obs59)
        assert tuple(act.shape) == (2, 16) and bool(torch.isfinite(act).all().item())
        assert n_hold == 5 and planned_steps == 15500
        pf = {
            "schema": "d1-m3e3-mjlab-holds-standalone-preflight-v1",
            "candidate_name": "DynaMimic-D1 COMFix+WM-V1",
            "engine": "mjlab_mujoco_warp",
            "status": "CPU_PREFLIGHT_PASS",
            "billing_bucket": "evaluation",
            "gpu_used": False,
            "cuda_initialized": bool(torch.cuda.is_available() and torch.cuda.is_initialized()),
            "control_mode": "BASE_PURE_POLICY_ONLY",
            "d_vio_enabled": False,
            "outer_loop_enabled": False,
            "wheel_lock_enabled": False,
            "provenance": prov,
            "reference_metrics_applicable": bool(prov["reference_metrics_applicable"]),
            "retrained_weights_may_differ_from_reference": bool(prov["retrained_weights_may_differ_from_reference"]),
            "actor_sha256": actor_sha,
            "cfg_sha256": cfg_sha,
            "contract_sha256": contract_sha,
            "wall_budget": wall_budget_info,
            "budget_ledger_default": str(RL.DEFAULT_BUDGET_LEDGER.relative_to(EC.REPO_ROOT)),
            "hold_scenarios": [s["name"] for s in hold_scs],
            "planned_env_steps": planned_steps,
            "planned_padding_env_steps": 0,
            "planned_substeps": planned_steps * DECIMATION,
            "training_updates": 0,
            "heldout_112_used": False,
        }
        EC.atomic_json(args.out_dir / "preflight_mjlab_holds.json", pf)
        print(json.dumps(pf, indent=2, ensure_ascii=False))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    accounting = RL.EvalRunAccounting(
        role="eval_mjlab_holds",
        out_dir=args.out_dir,
        ledger_path=args.budget_ledger,
        contract=contract,
        planned_steps=planned_steps,
        max_eval_wall_s=args.max_eval_wall_s,
        cleanup_reserve_s=E2_CLEANUP_RESERVE_S,
        state_filename="mjlab_holds_run_state.json",
    )
    try:
        accounting.begin()
    except RL.BudgetCapExceeded as exc:
        print(f"BUDGET_BLOCKED: {exc}", file=sys.stderr)
        accounting.finalize(status="BUDGET_BLOCKED", error=str(exc))
        return 3
    budget = accounting.wall_budget
    hold_steps_charged = 0
    status = "ERROR"
    error_text: str | None = None
    cleanup_info: dict[str, Any] = {"cleanup_ok": True, "errors": []}
    env_closed = False
    base_env: Any = None

    from mjlab.envs import ManagerBasedRlEnv  # noqa: PLC0415
    from mjlab.rl import RslRlVecEnvWrapper  # noqa: PLC0415
    from scripts.d1_loco.sm_native_5d.env_cfg import Native5DCommandSpec, make_d1_native_5d_env_cfg  # noqa: PLC0415
    from scripts.d1_loco.sm_native_5d.m2_sensors_and_slip import read_foot_and_nonwheel_200hz  # noqa: PLC0415

    cmd_raw = cfg["commands"]
    cmd_spec = Native5DCommandSpec(
        lin_vel_x=tuple(cmd_raw["lin_vel_x"]),
        lin_vel_y=tuple(cmd_raw["lin_vel_y"]),
        lin_vel_y_supercritical_min=float(cmd_raw["lin_vel_y_supercritical_min"]),
        ang_vel_z=tuple(cmd_raw["ang_vel_z"]),
        target_height=tuple(cmd_raw["target_height"]),
        target_pitch=tuple(cmd_raw["target_pitch"]),
        height_reference_m=float(cmd_raw.get("height_reference_m", 0.35)),
        height_slew_rate_m_s=float(cmd_raw.get("height_slew_rate_m_s", 0.04)),
        pitch_slew_rate_rad_s=float(cmd_raw.get("pitch_slew_rate_rad_s", 0.16)),
    )

    try:
        actor, actor_sha = EC.load_verified_deploy_actor(
            args.actor_deploy, expected_sha=prov["artifact_sha256"], device="cuda:0"
        )
        ec = make_d1_native_5d_env_cfg(play=True, dr_level=0, episode_length_s=90.0, cmd_spec=cmd_spec)
        ec.scene.num_envs = int(n_hold)
        ec.seed = int(args.seed)
        for tn in list(ec.terminations.keys()):
            if tn != "time_out":
                ec.terminations.pop(tn, None)

        base_env = ManagerBasedRlEnv(cfg=ec, device="cuda:0")
        env = RslRlVecEnvWrapper(base_env)
        unwrapped = env.unwrapped
        robot = unwrapped.scene["robot"]
        cmd_term = unwrapped.command_manager.get_term("twist")
        foot_sensor = unwrapped.scene["foot_ground_forces"]
        nw_sensor = unwrapped.scene["nonwheel_support"]
        origins = unwrapped.scene.env_origins.detach()
        foot_body_ids = torch.tensor(
            robot.find_bodies([f"{w}_foot" for w in WHEEL_NAMES], preserve_order=True)[0],
            device="cuda:0", dtype=torch.long,
        )
        wheel_jids = torch.tensor(
            robot.find_joints([f"{w}_foot_joint" for w in WHEEL_NAMES], preserve_order=True)[0],
            device="cuda:0", dtype=torch.long,
        )

        renderer = None
        writer = None
        imageio = None
        kf_dir = args.out_dir / "keyframes"
        render_status = "DISABLED"
        if args.render_keyframes:
            try:
                import imageio.v2 as imageio  # noqa: PLC0415
                from mjlab.viewer.offscreen_renderer import OffscreenRenderer  # noqa: PLC0415
                from mjlab.viewer.viewer_config import ViewerConfig  # noqa: PLC0415

                kf_dir.mkdir(parents=True, exist_ok=True)
                vcfg = ViewerConfig(
                    origin_type=ViewerConfig.OriginType.ASSET_ROOT,
                    entity_name="robot",
                    env_idx=3,
                    distance=2.1,
                    elevation=-15.0,
                    azimuth=135.0,
                    width=1280,
                    height=720,
                )
                unwrapped.sim.mj_model.vis.global_.offwidth = max(int(unwrapped.sim.mj_model.vis.global_.offwidth), 1280)
                unwrapped.sim.mj_model.vis.global_.offheight = max(int(unwrapped.sim.mj_model.vis.global_.offheight), 720)
                renderer = OffscreenRenderer(
                    model=unwrapped.sim.mj_model,
                    cfg=vcfg,
                    scene=unwrapped.scene,
                    sim_model=unwrapped.sim.model,
                    expanded_fields=unwrapped.sim.expanded_fields,
                )
                renderer.initialize()
                mp4_p = args.out_dir / "mjlab_hold_pitch_pos10_62s.mp4"
                writer = imageio.get_writer(str(mp4_p), fps=25, codec="libx264", quality=7)
                render_status = "ACTIVE"
            except Exception as exc:
                render_status = f"INIT_FAILED_SOFT:{type(exc).__name__}:{exc}"
                renderer = None
                writer = None

        orig_update = unwrapped.scene.update
        sub_buf = {
            "active": False,
            "fz_max_4": torch.zeros((n_hold, 4), device="cuda:0", dtype=torch.float32),
            "nw_max": torch.zeros((n_hold,), device="cuda:0", dtype=torch.float32),
            "gt320_cnt": torch.zeros((n_hold,), device="cuda:0", dtype=torch.int64),
        }

        def _wrapped_update(dt: float = 0.0) -> None:
            orig_update(dt)
            if not sub_buf["active"]:
                return
            with torch.no_grad():
                sr = read_foot_and_nonwheel_200hz(foot_sensor, nw_sensor)
                fz_cur = sr["foot_fz_4"]
                torch.maximum(sub_buf["fz_max_4"], fz_cur, out=sub_buf["fz_max_4"])
                torch.maximum(sub_buf["nw_max"], sr["nonwheel_fz_sum"], out=sub_buf["nw_max"])
                sub_buf["gt320_cnt"] += (fz_cur.amax(dim=-1) > 320.0).to(torch.int64)

        unwrapped.scene.update = _wrapped_update

        pos_log = np.zeros((HOLD_STEPS, n_hold, 3), dtype=np.float32)
        quat_log = np.zeros((HOLD_STEPS, n_hold, 4), dtype=np.float32)
        vel_log = np.zeros((HOLD_STEPS, n_hold, 3), dtype=np.float32)
        wz_log = np.zeros((HOLD_STEPS, n_hold), dtype=np.float32)
        tilt_log = np.zeros((HOLD_STEPS, n_hold, 4), dtype=np.float32)
        dqw_log = np.zeros((HOLD_STEPS, n_hold, 4), dtype=np.float32)
        fz_log = np.zeros((HOLD_STEPS, n_hold, 4), dtype=np.float32)
        nw_log = np.zeros((HOLD_STEPS, n_hold), dtype=np.float32)
        tau_abs_log = np.zeros((HOLD_STEPS, n_hold), dtype=np.float32)
        tau_jmp_log = np.zeros((HOLD_STEPS, n_hold), dtype=np.float32)
        gt320_log = np.zeros((HOLD_STEPS, n_hold), dtype=np.int64)
        q_i_log = np.zeros((HOLD_STEPS, n_hold, 16), dtype=np.float32)
        act_sm_log = np.zeros((HOLD_STEPS, n_hold, 16), dtype=np.float32)
        cmd_log = np.stack([np.asarray(sc["cmd_sched"], dtype=np.float32)[:HOLD_STEPS] for sc in hold_scs], axis=1)
        prev_tau_w = np.zeros((n_hold, 4), dtype=np.float64)
        kf_steps = {100: "kf_pitch_pos10_t02s.png", 500: "kf_pitch_pos10_t10s.png", 915: "kf_pitch_pos10_t18p3s.png", 1500: "kf_pitch_pos10_t30s.png", 3050: "kf_pitch_pos10_t61s.png"}

        env.reset()
        try:
            for t in range(HOLD_STEPS):
                budget.check(where="mjlab_holds")
                accounting.charge(n_hold, "mjlab_holds")
                hold_steps_charged += n_hold
                cmd_t = torch.from_numpy(cmd_log[t]).to(device="cuda:0", dtype=torch.float32)
                cmd_term.time_left.fill_(1e9)
                cmd_term._command.copy_(cmd_t)
                if hasattr(cmd_term, "_target_cmd"):
                    cmd_term._target_cmd.copy_(cmd_t)
                with torch.no_grad():
                    obs = env.get_observations()
                    proprio_54 = obs["actor"].to(device="cuda:0", dtype=torch.float32)
                    obs_59 = sm_proprio_cmd_to_isaac_obs59(proprio_54, cmd_t)
                    act_sm = map_isaac_to_sm_16(actor.act_inference(obs_59))
                    dqw_t = robot.data.joint_vel[:, wheel_jids]
                    tau_w_np = w0_wheel_torque_sm(act_sm[:, 12:16], dqw_t).cpu().numpy()
                sub_buf["fz_max_4"].zero_()
                sub_buf["nw_max"].zero_()
                sub_buf["gt320_cnt"].zero_()
                sub_buf["active"] = True
                env.step(act_sm)
                sub_buf["active"] = False

                pos_log[t] = (robot.data.root_link_pos_w - origins).detach().cpu().numpy()
                quat_log[t] = robot.data.root_link_quat_w.detach().cpu().numpy()
                vel_log[t] = robot.data.root_link_lin_vel_b.detach().cpu().numpy()
                wz_log[t] = robot.data.root_link_ang_vel_b[:, 2].detach().cpu().numpy()
                q_i_log[t] = robot.data.joint_pos.detach().cpu().numpy()
                act_sm_log[t] = act_sm.detach().cpu().numpy()
                dqw_log[t] = dqw_t.detach().cpu().numpy()
                wquat_np = robot.data.body_link_quat_w[:, foot_body_ids, :].detach().cpu().numpy()
                for i in range(n_hold):
                    tilt_log[t, i] = _wheel_tilt_deg_from_quat_wxyz(wquat_np[i])
                fz_log[t] = sub_buf["fz_max_4"].cpu().numpy()
                nw_log[t] = sub_buf["nw_max"].cpu().numpy()
                tau_abs_log[t] = np.max(np.abs(tau_w_np), axis=-1)
                if t > 0:
                    tau_jmp_log[t] = np.max(np.abs(tau_w_np - prev_tau_w), axis=-1)
                prev_tau_w = tau_w_np.copy()
                gt320_log[t] = sub_buf["gt320_cnt"].cpu().numpy()

                if renderer is not None and ((t % 2 == 0) or (t in kf_steps)):
                    try:
                        renderer.update(unwrapped.sim.data)
                        img = renderer.render()
                        if t in kf_steps and imageio is not None:
                            imageio.imwrite(str(kf_dir / kf_steps[t]), img)
                        if writer is not None and t % 2 == 0:
                            writer.append_data(img)
                    except Exception as exc:
                        render_status = f"FRAME_FAILED_SOFT_AT_{t}:{type(exc).__name__}:{exc}"
                        try:
                            if writer is not None:
                                writer.close()
                        except Exception:
                            pass
                        writer = None
                        renderer = None
        finally:
            unwrapped.scene.update = orig_update
            if writer is not None:
                try:
                    writer.close()
                except Exception:
                    pass
            if renderer is not None:
                try:
                    renderer.close()
                except Exception:
                    pass
            try:
                env.close()
                env_closed = True
            except Exception as exc:
                cleanup_info["errors"].append(f"env.close: {type(exc).__name__}: {exc}")
                cleanup_info["cleanup_ok"] = False

        hold_results = []
        for i, sc in enumerate(hold_scs):
            r = evaluate_m3d_rollout(
                is_hold=True,
                scenario_name=sc["name"],
                arm_name="DYNAMIMIC_COMFIX_BASE",
                pos_w=pos_log[:, i],
                quat_w=quat_log[:, i],
                vel_b=vel_log[:, i],
                wz_b=wz_log[:, i],
                tilt_deg_4=tilt_log[:, i],
                step_fz_max_4=fz_log[:, i],
                step_nw_max=nw_log[:, i],
                step_tau_w_abs_max=tau_abs_log[:, i],
                step_tau_w_jump_max=tau_jmp_log[:, i],
                step_gt320_substeps=gt320_log[:, i],
                user_cmd=cmd_log[:, i],
                reanchor_count=0,
                t_ref_step=100,
            )
            r_m3d_t60 = evaluate_m3d_rollout(
                is_hold=True,
                scenario_name=sc["name"],
                arm_name="DYNAMIMIC_COMFIX_BASE",
                pos_w=pos_log[:3000, i],
                quat_w=quat_log[:3000, i],
                vel_b=vel_log[:3000, i],
                wz_b=wz_log[:3000, i],
                tilt_deg_4=tilt_log[:3000, i],
                step_fz_max_4=fz_log[:3000, i],
                step_nw_max=nw_log[:3000, i],
                step_tau_w_abs_max=tau_abs_log[:3000, i],
                step_tau_w_jump_max=tau_jmp_log[:3000, i],
                step_gt320_substeps=gt320_log[:3000, i],
                user_cmd=cmd_log[:3000, i],
                reanchor_count=0,
                t_ref_step=100,
            )
            r["hold_58s_m3d_t60"] = r_m3d_t60["hold_60s"]
            r["effective_hold_window_s"] = "t=2.0s->62.0s (60.0s)"
            r["fz_mean_4_n"] = [round(float(v), 2) for v in np.mean(fz_log[100:, i], axis=0)]
            r["fz_max_4_n"] = [round(float(v), 2) for v in np.max(fz_log[100:, i], axis=0)]
            r["tilt_p95_4_deg"] = [round(float(v), 2) for v in np.percentile(tilt_log[100:, i], 95, axis=0)]
            r["wheel_dq_abs_max_rad_s"] = round(float(np.max(np.abs(dqw_log[:, i]))), 4)
            r["wheel_dq_end_rms_rad_s"] = round(float(np.sqrt(np.mean(dqw_log[-250:, i] ** 2))), 4)
            hold_results.append(r)

        np.savez_compressed(
            args.out_dir / "mjlab_holds_60s_trajs.npz",
            pos_w=pos_log, quat_w=quat_log, vel_b=vel_log, wz_b=wz_log,
            tilt_deg_4=tilt_log, dqw_4=dqw_log, step_fz_max_4=fz_log,
            step_nw_max=nw_log, step_tau_w_abs_max=tau_abs_log, cmd=cmd_log,
            q_isaac=q_i_log, act_sm=act_sm_log,
        )
        EC.atomic_json(
            args.out_dir / "mjlab_holds_60s.json",
            {
                "schema": "d1-m3e3-mjlab-holds-60s-v1",
                "candidate_name": "DynaMimic-D1 COMFix+WM-V1",
                "engine": "mjlab_mujoco_warp",
                "control_mode": "BASE_PURE_POLICY_ONLY",
                "d_vio_enabled": False,
                "outer_loop_enabled": False,
                "wheel_lock_enabled": False,
                "provenance": prov,
                "provenance_kind": prov["kind"],
                "reference_metrics_applicable": bool(prov["reference_metrics_applicable"]),
                "retrained_weights_may_differ_from_reference": bool(prov["retrained_weights_may_differ_from_reference"]),
                "actor_deploy_sha256": actor_sha,
                "env_steps": hold_steps_charged,
                "effective_hold_window_s": "t=2.0s->62.0s (60.0s)",
                "leg_joints_and_actions_saved": True,
                "render_status": render_status,
                "results": hold_results,
            },
        )
        status = "COMPLETE"
        return 0
    except RL.EvalWallBudgetExceeded as exc:
        status = "INTERRUPTED_WALL_BUDGET"
        error_text = str(exc)
        EC.atomic_json(args.out_dir / "mjlab_holds_failure.json", {
            "schema": "d1-m3e3-eval-failure-v1",
            "status": status,
            "error": error_text,
            "failure_kind": "wall_budget",
            "accounting": accounting.snapshot(),
        })
        return 2
    except Exception as exc:
        status = "FAIL"
        error_text = f"{type(exc).__name__}: {exc}"
        EC.atomic_json(args.out_dir / "mjlab_holds_failure.json", {
            "schema": "d1-m3e3-eval-failure-v1",
            "status": status,
            "error": error_text,
            "failure_kind": "exception",
            "traceback": traceback.format_exc(),
            "accounting": accounting.snapshot(),
        })
        return 1
    finally:
        if base_env is not None and not env_closed:
            try:
                base_env.close()
                env_closed = True
            except Exception as exc:
                cleanup_info["errors"].append(f"base_env.close: {type(exc).__name__}: {exc}")
                cleanup_info["cleanup_ok"] = False
        if status == "COMPLETE" and cleanup_info.get("cleanup_ok") is False:
            status = "COMPLETE_CLEANUP_ERROR"
        accounting.finalize(status=status, cleanup=cleanup_info, error=error_text)


if __name__ == "__main__":
    raise SystemExit(main())
