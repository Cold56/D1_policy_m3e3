#!/usr/bin/env python3
"""Standalone same-protocol E3 Isaac Lab / PhysX evaluation for `DynaMimic-D1 COMFix+WM-V1`.

Protocol (52,800 env steps / 211,200 physics substeps @ 200 Hz):
  Part A: 26 internal curriculum-validation scenarios x 4 envs (14 batches x 8 envs x 250
          steps = 28,000 [26,000 active + 2,000 padding]), evaluated with the exact
          phase-separated Pure-5D v2 gates (full-trajectory safety, init/motion/braking/
          steady-stop phases, 200 Hz wheel support, >320 N hard gate).
  Part B: 5 x 62 s pure-BASE holds (8 envs x 3,100 steps = 24,800 [15,500 primary +
          9,300 replicate]), effective window t=2.0 s -> 62.0 s.

Control is STRICT pure BASE Actor (no outer loop, no wheel lock). Evaluation uses
the deployment PhysX play environment (verified visual/dynamics USD, nominal PD
actuators, friction 1.0, 59D Actor interface). Does not use the sealed final-test
matrix. --dry-run-preflight is CPU-only (0 GPU, no Kit launch).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any

import numpy as np
import torch

TRAINING_ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = TRAINING_ROOT.parent
for _p in (str(TRAINING_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.d1_loco.sm_native_5d.interface import (  # noqa: E402
    DECIMATION,
    SIM_DT,
    W0_DEFAULT_Q_ISAAC,
    W0_ISAAC_JOINT_ORDER,
    W0_ISAAC_WHEEL_INDICES,
    W0_VEL_CMD_SCALES,
    compute_sha256,
    map_isaac_to_sm_16,
    sm_proprio_cmd_to_isaac_obs59,
)
from scripts.d1_loco.sm_native_5d_m3e import eval_common as EC  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e import eval_metrics as EM  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e import frozen_contract as FC  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e import repro_ledger as RL  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e.launch_m3e3 import M3E3_CFG_SHA  # noqa: E402
from scripts.d1_loco.pure_5d_p0.eval_matrix_5d import build_scenario_cmd_schedule  # noqa: E402
from scripts.d1_loco.pure_5d_v2.eval_matrix_5d_v2 import (  # noqa: E402
    build_curriculum_val_suite_v2,
    evaluate_trajectory_5d_v2,
    summarize_multi_env_eval_v2,
)

PHYSX_NUM_ENVS = 8
ENVS_PER_SCENARIO = 4
SC_MAX_STEPS = 250
HOLD_STEPS = 3100
HIP_IDX_16 = (0, 4, 8, 12)
LEG_IDX_16 = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14)
WHEEL_IDX_16 = W0_ISAAC_WHEEL_INDICES
STAGE_ID = "M3E2D_COMFIX_PHYSX_XENGINE"
INIT_SPAWN_HEIGHT_M = 0.4524
E3_CLEANUP_RESERVE_S = 12.0


def build_26_scenarios() -> list[dict[str, Any]]:
    stage_cfg = {
        "stage_id": STAGE_ID,
        "cmd_ranges": {
            "vx": [-0.35, 0.35],
            "vy": [-0.25, 0.25],
            "wz": [-0.40, 0.40],
            "height": [0.29, 0.43],
            "pitch": [-0.06, 0.06],
        },
    }
    sc = list(build_curriculum_val_suite_v2(stage_cfg))
    for base_id, p_val in (("cval_pitch_pos_10deg", 0.174533), ("cval_pitch_neg_10deg", -0.174533)):
        for s_id in (9001, 9002):
            sc.append({
                "id": base_id,
                "family": "pitch",
                "cmd": [0.0, 0.0, 0.0, 0.40, p_val],
                "suite_role": "CURRICULUM_INTERNAL_VAL_ONLY",
                "stage_id": stage_cfg["stage_id"],
                "friction_mu": 1.0,
                "settle_steps": 100,
                "eval_seed": s_id,
                "case_id": f"{stage_cfg['stage_id'].lower()}_{base_id}_s{s_id}",
            })
    return sc


def count_26_batches(scenarios: list[dict[str, Any]]) -> int:
    grouped: dict[tuple[int, float], int] = {}
    for sc in scenarios:
        key = (int(sc.get("eval_seed", 9001)), float(sc.get("friction_mu", 1.0)))
        grouped[key] = grouped.get(key, 0) + 1
    max_sc_per_batch = max(1, PHYSX_NUM_ENVS // ENVS_PER_SCENARIO)
    return sum((n + max_sc_per_batch - 1) // max_sc_per_batch for n in grouped.values())


def _quat_wxyz_to_ypr(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    qn = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    gx, gy, gz = -r20, -r21, -r22
    pitch = torch.atan2(gx, torch.sqrt((gy * gy + gz * gz).clamp_min(1e-12)))
    roll = torch.atan2(gy, -gz)
    return yaw, pitch, roll


def _wheel_tilt_deg_torch(q: torch.Tensor) -> torch.Tensor:
    qn = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-12)
    x, y = qn[..., 1], qn[..., 2]
    az = (1.0 - 2.0 * (x * x + y * y)).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.asin(az.abs()))


def _apply_init_height_ramp(cmd: torch.Tensor, step_idx: int, init_h: float = 0.45, ramp_s: float = 0.5, dt: float = 0.02) -> torch.Tensor:
    t_s = float(step_idx) * float(dt)
    alpha = min(1.0, max(0.0, t_s / float(ramp_s)))
    out = cmd.clone()
    out[:, 3] = float(init_h) + alpha * (cmd[:, 3] - float(init_h))
    return out


def _build_obs59(robot: Any, joint_ids: torch.Tensor, cmd_5d: torch.Tensor, last_act_isaac: torch.Tensor) -> torch.Tensor:
    q_rel = robot.data.joint_pos[:, joint_ids] - robot.data.default_joint_pos[:, joint_ids]
    qd_rel = robot.data.joint_vel[:, joint_ids]
    g_b = robot.data.projected_gravity_b
    w_b = robot.data.root_ang_vel_b
    last_sm = map_isaac_to_sm_16(last_act_isaac)
    qj = q_rel.clone()
    qj[:, list(W0_ISAAC_WHEEL_INDICES)] = 0.0
    proprio_54 = torch.cat([g_b, w_b, qj, qd_rel, last_sm], dim=-1)
    return sm_proprio_cmd_to_isaac_obs59(proprio_54, cmd_5d, vel_cmd_scales=W0_VEL_CMD_SCALES)


def _reset_scene(raw: Any, robot: Any, origins: torch.Tensor, spawn_h: float) -> None:
    raw.reset()
    root_st = robot.data.default_root_state.clone()
    root_st[:, :3] = root_st[:, :3] + origins
    root_st[:, 2] = origins[:, 2] + float(spawn_h)
    root_st[:, 3:7] = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=root_st.device, dtype=root_st.dtype)
    root_st[:, 7:] = 0.0
    robot.write_root_state_to_sim(root_st)
    robot.write_joint_state_to_sim(
        robot.data.default_joint_pos.clone(),
        torch.zeros_like(robot.data.default_joint_vel),
    )
    raw.scene.write_data_to_sim()
    raw.sim.forward()
    raw.scene.update(dt=0.0)


def _run_26sc(
    env_handles: dict[str, Any],
    actor: Any,
    scenarios: list[dict[str, Any]],
    out_dir: Path,
    seed: int,
    deadline: float | None,
    *,
    budget: RL.EvalWallBudget | None = None,
    accounting: RL.EvalRunAccounting | None = None,
    max_steps: int = SC_MAX_STEPS,
    evaluate_fn: Any | None = None,
    summarize_fn: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    raw = env_handles["raw"]
    robot = env_handles["robot"]
    cs = env_handles["contact_sensor"]
    joint_ids = env_handles["joint_ids"]
    foot_body_ids = env_handles["foot_body_ids"]
    foot_cs_ids = env_handles["foot_cs_ids"]
    non_foot_cs_ids = env_handles["non_foot_cs_ids"]
    device = raw.device
    n = PHYSX_NUM_ENVS
    k_env = ENVS_PER_SCENARIO
    max_sc_per_batch = n // k_env
    grouped: dict[tuple[int, float], list[dict[str, Any]]] = {}
    for sc in scenarios:
        grouped.setdefault((int(sc.get("eval_seed", 9001)), float(sc.get("friction_mu", 1.0))), []).append(sc)
    summaries: list[dict[str, Any]] = []
    saved_trajs: dict[str, np.ndarray] = {}
    steps_charged = 0
    eval_fn = evaluate_fn or evaluate_trajectory_5d_v2
    summ_fn = summarize_fn or summarize_multi_env_eval_v2
    with torch.no_grad():
        for (eval_seed, _friction_mu), group_sc in grouped.items():
            for b_start in range(0, len(group_sc), max_sc_per_batch):
                batch_sc = group_sc[b_start : b_start + max_sc_per_batch]
                n_sc = len(batch_sc)
                active_m = n_sc * k_env
                cmd_seqs: list[np.ndarray] = []
                phases: list[dict[str, tuple[int, int]]] = []
                for sc in batch_sc:
                    c_np, pw = build_scenario_cmd_schedule(sc, max_steps, dt=0.02)
                    cmd_seqs.append(c_np)
                    phases.append(pw)
                cmd_grid = torch.zeros((max_steps, n, 5), device=device, dtype=torch.float32)
                for si, c_np in enumerate(cmd_seqs):
                    c_t = torch.tensor(c_np, device=device, dtype=torch.float32).unsqueeze(1).expand(-1, k_env, -1)
                    cmd_grid[:, si * k_env : (si + 1) * k_env, :] = c_t
                if active_m < n:
                    cmd_grid[:, active_m:, 3] = 0.35

                torch.manual_seed(eval_seed)
                np.random.seed(eval_seed)
                _reset_scene(raw, robot, raw.scene.env_origins, INIT_SPAWN_HEIGHT_M)
                origins = raw.scene.env_origins.clone()
                last_act = torch.zeros((n, 16), device=device, dtype=torch.float32)
                terminated = torch.zeros((active_m,), device=device, dtype=torch.bool)

                all_keys = (
                    "base_xy_w", "fc_xy_w", "yaw_rad", "vx_b", "vy_b", "wz_b",
                    "roll_deg", "pitch_rad", "height_m", "wheel_fz_4",
                    "wheel_fz_min_4", "wheel_fz_max_4",
                    "sub_n_loaded_min_200hz", "sub_zero_support_any_200hz",
                    "sub_n_loaded_4_200hz", "sub_wheel_contact_4x4_200hz",
                    "raw_target_height_m", "effective_target_height_m",
                    "nonwheel_max_force_n", "q_hip_4",
                    "leg_torque_abs_max_nm", "wheel_torque_abs_max_nm",
                    "wheel_quat_wxyz",
                )
                recs: dict[str, list[np.ndarray]] = {k: [] for k in all_keys}
                for t in range(max_steps):
                    if budget is not None:
                        budget.check(where="physx_26sc")
                    if deadline is not None and time.monotonic() >= deadline:
                        raise RuntimeError("PHYSX_E3_WALL_RESERVE_26SC")
                    steps_charged += n
                    if accounting is not None:
                        accounting.charge(n, "26sc")
                    c_raw = cmd_grid[t]
                    c_eff = _apply_init_height_ramp(c_raw, t)
                    obs59 = _build_obs59(robot, joint_ids, c_eff, last_act)
                    act_isaac = actor.act_inference(obs59)
                    if not bool(torch.isfinite(act_isaac).all().item()):
                        raise RuntimeError("NONFINITE_POLICY_ACTION")
                    act_sm = map_isaac_to_sm_16(act_isaac)
                    last_act = act_isaac.clone()

                    sub_fz_min = torch.full((n, 4), float("inf"), device=device)
                    sub_fz_max = torch.zeros((n, 4), device=device)
                    sub_n_loaded_min = torch.full((n,), 4, device=device, dtype=torch.int64)
                    sub_zero_any = torch.zeros((n,), device=device, dtype=torch.bool)
                    sub_n_loaded_4 = torch.full((n, 4), 4, device=device, dtype=torch.uint8)
                    sub_wc_4x4 = torch.zeros((n, 4, 4), device=device, dtype=torch.uint8)
                    sub_nf_max = torch.zeros((n,), device=device)
                    sub_leg_tau = torch.zeros((n,), device=device)
                    sub_wh_tau = torch.zeros((n,), device=device)

                    raw.action_manager.process_action(act_sm)
                    for sub_k in range(DECIMATION):
                        raw.action_manager.apply_action()
                        raw.scene.write_data_to_sim()
                        raw.sim.step(render=False)
                        raw.scene.update(dt=SIM_DT)
                        fz_k = cs.data.net_forces_w[:active_m, foot_cs_ids, 2].clamp_min(0.0)
                        c_bool = fz_k >= 10.0
                        n_lk = c_bool.sum(dim=-1)
                        sub_n_loaded_4[:active_m, sub_k] = n_lk.to(torch.uint8)
                        sub_wc_4x4[:active_m, sub_k, :] = c_bool.to(torch.uint8)
                        torch.minimum(sub_n_loaded_min[:active_m], n_lk, out=sub_n_loaded_min[:active_m])
                        sub_zero_any[:active_m] |= n_lk == 0
                        nf_k = torch.linalg.norm(cs.data.net_forces_w[:active_m, non_foot_cs_ids, :], dim=-1).amax(dim=-1)
                        tau_k = robot.data.applied_torque[:active_m, joint_ids].abs()
                        torch.minimum(sub_fz_min[:active_m], fz_k, out=sub_fz_min[:active_m])
                        torch.maximum(sub_fz_max[:active_m], fz_k, out=sub_fz_max[:active_m])
                        torch.maximum(sub_nf_max[:active_m], nf_k, out=sub_nf_max[:active_m])
                        torch.maximum(sub_leg_tau[:active_m], tau_k[:, list(LEG_IDX_16)].amax(dim=-1), out=sub_leg_tau[:active_m])
                        torch.maximum(sub_wh_tau[:active_m], tau_k[:, list(WHEEL_IDX_16)].amax(dim=-1), out=sub_wh_tau[:active_m])

                    yw, pt, rl = _quat_wxyz_to_ypr(robot.data.root_quat_w[:active_m])
                    h_act = robot.data.root_pos_w[:active_m, 2] - origins[:active_m, 2]
                    terminated |= h_act < 0.22
                    recs["base_xy_w"].append((robot.data.root_pos_w[:active_m, :2] - origins[:active_m, :2]).cpu().numpy())
                    recs["fc_xy_w"].append((robot.data.body_pos_w[:active_m, foot_body_ids, :2].mean(dim=1) - origins[:active_m, :2]).cpu().numpy())
                    recs["yaw_rad"].append(yw.cpu().numpy())
                    recs["vx_b"].append(robot.data.root_lin_vel_b[:active_m, 0].cpu().numpy())
                    recs["vy_b"].append(robot.data.root_lin_vel_b[:active_m, 1].cpu().numpy())
                    recs["wz_b"].append(robot.data.root_ang_vel_b[:active_m, 2].cpu().numpy())
                    recs["roll_deg"].append(torch.rad2deg(rl).cpu().numpy())
                    recs["pitch_rad"].append(pt.cpu().numpy())
                    recs["height_m"].append(h_act.cpu().numpy())
                    recs["wheel_fz_4"].append(cs.data.net_forces_w[:active_m, foot_cs_ids, 2].clamp_min(0.0).cpu().numpy())
                    recs["wheel_fz_min_4"].append(sub_fz_min[:active_m].cpu().numpy())
                    recs["wheel_fz_max_4"].append(sub_fz_max[:active_m].cpu().numpy())
                    recs["sub_n_loaded_min_200hz"].append(sub_n_loaded_min[:active_m].cpu().numpy())
                    recs["sub_zero_support_any_200hz"].append(sub_zero_any[:active_m].to(torch.uint8).cpu().numpy())
                    recs["sub_n_loaded_4_200hz"].append(sub_n_loaded_4[:active_m].cpu().numpy())
                    recs["sub_wheel_contact_4x4_200hz"].append(sub_wc_4x4[:active_m].cpu().numpy())
                    recs["raw_target_height_m"].append(c_raw[:active_m, 3].cpu().numpy())
                    recs["effective_target_height_m"].append(c_eff[:active_m, 3].cpu().numpy())
                    recs["nonwheel_max_force_n"].append(sub_nf_max[:active_m].cpu().numpy())
                    recs["q_hip_4"].append(robot.data.joint_pos[:active_m, joint_ids[list(HIP_IDX_16)]].cpu().numpy())
                    recs["leg_torque_abs_max_nm"].append(sub_leg_tau[:active_m].cpu().numpy())
                    recs["wheel_torque_abs_max_nm"].append(sub_wh_tau[:active_m].cpu().numpy())
                    recs["wheel_quat_wxyz"].append(robot.data.body_quat_w[:active_m, foot_body_ids, :].cpu().numpy())

                stacked = {k: np.asarray(v, dtype=np.float64) for k, v in recs.items()}
                term_np = terminated.cpu().numpy()
                for si, sc in enumerate(batch_sc):
                    env_rows = []
                    for j in range(k_env):
                        ei = si * k_env + j
                        traj = {k: stacked[k][:, ei] for k in all_keys}
                        traj["cmd_seq"] = cmd_seqs[si]
                        traj["phase_windows"] = phases[si]
                        traj["terminated"] = np.array(bool(term_np[ei]))
                        env_rows.append(
                            eval_fn(
                                traj, sc, dt=0.02,
                                init_landing_s=0.50, brake_grace_s=0.50,
                                available_channels_only=False,
                            )
                        )
                    cid = str(sc.get("case_id", sc.get("id", f"sc_{si}")))
                    ei0 = si * k_env
                    for k in all_keys:
                        saved_trajs[f"{cid}__{k}"] = stacked[k][:, ei0]
                    saved_trajs[f"{cid}__cmd_seq"] = cmd_seqs[si]
                    summaries.append(summ_fn(env_rows))
    np.savez_compressed(out_dir / "physx_26sc_trajs.npz", **saved_trajs)
    return summaries, {"steps": steps_charged}, steps_charged


def _run_holds(
    env_handles: dict[str, Any],
    actor: Any,
    out_dir: Path,
    deadline: float | None,
    *,
    budget: RL.EvalWallBudget | None = None,
    accounting: RL.EvalRunAccounting | None = None,
    provenance: dict[str, Any] | None = None,
    hold_steps: int = HOLD_STEPS,
    evaluate_fn: Any | None = None,
) -> tuple[list[dict[str, Any]], int]:
    raw = env_handles["raw"]
    robot = env_handles["robot"]
    cs = env_handles["contact_sensor"]
    joint_ids = env_handles["joint_ids"]
    foot_body_ids = env_handles["foot_body_ids"]
    foot_cs_ids = env_handles["foot_cs_ids"]
    non_foot_cs_ids = env_handles["non_foot_cs_ids"]
    origins = raw.scene.env_origins
    device = raw.device
    n = PHYSX_NUM_ENVS
    wheel_jids = joint_ids[list(W0_ISAAC_WHEEL_INDICES)]
    hold_scs = EM.build_hold_schedules(hold_steps)

    torch.manual_seed(101)
    np.random.seed(101)
    _reset_scene(raw, robot, origins, INIT_SPAWN_HEIGHT_M)

    cmd_full = np.zeros((hold_steps, n, 5), dtype=np.float32)
    slot_meta: list[dict[str, Any]] = []
    for i in range(min(5, n)):
        cmd_full[:, i, :] = hold_scs[i]["cmd_sched"][:hold_steps]
        slot_meta.append({"slot": i, "scenario": hold_scs[i]["name"], "role": "primary"})
    for i in range(5, n):
        src_i = i - 5
        cmd_full[:, i, :] = hold_scs[src_i]["cmd_sched"][:hold_steps]
        slot_meta.append({"slot": i, "scenario": hold_scs[src_i]["name"], "role": "replicate"})

    last_act = torch.zeros((n, 16), device=device, dtype=torch.float32)
    pos_log = np.zeros((hold_steps, n, 3), dtype=np.float32)
    quat_log = np.zeros((hold_steps, n, 4), dtype=np.float32)
    vel_log = np.zeros((hold_steps, n, 3), dtype=np.float32)
    wz_log = np.zeros((hold_steps, n), dtype=np.float32)
    tilt_log = np.zeros((hold_steps, n, 4), dtype=np.float32)
    dqw_log = np.zeros((hold_steps, n, 4), dtype=np.float32)
    fz_log = np.zeros((hold_steps, n, 4), dtype=np.float32)
    nw_log = np.zeros((hold_steps, n), dtype=np.float32)
    tau_abs_log = np.zeros((hold_steps, n), dtype=np.float32)
    tau_jmp_log = np.zeros((hold_steps, n), dtype=np.float32)
    gt320_log = np.zeros((hold_steps, n), dtype=np.int64)
    prev_tau_w = np.zeros((n, 4), dtype=np.float64)
    hold_steps_charged = 0
    eval_fn = evaluate_fn or EM.evaluate_m3d_rollout

    with torch.no_grad():
        for t in range(hold_steps):
            if budget is not None:
                budget.check(where="physx_holds")
            if deadline is not None and time.monotonic() >= deadline:
                raise RuntimeError("PHYSX_E3_WALL_RESERVE_HOLD")
            hold_steps_charged += n
            if accounting is not None:
                accounting.charge(n, "holds")
            cmd_t = torch.from_numpy(cmd_full[t]).to(device=device, dtype=torch.float32)
            obs59 = _build_obs59(robot, joint_ids, cmd_t, last_act)
            act_isaac = actor.act_inference(obs59)
            if not bool(torch.isfinite(act_isaac).all().item()):
                raise RuntimeError("NONFINITE_POLICY_ACTION")
            last_act = act_isaac.clone()
            act_sm = map_isaac_to_sm_16(act_isaac)

            sub_fz_max = torch.zeros((n, 4), device=device, dtype=torch.float32)
            sub_nw_max = torch.zeros((n,), device=device, dtype=torch.float32)
            sub_tau_w_abs = torch.zeros((n,), device=device, dtype=torch.float32)
            sub_tau_w_last = torch.zeros((n, 4), device=device, dtype=torch.float32)
            sub_gt320 = torch.zeros((n,), device=device, dtype=torch.int64)
            raw.action_manager.process_action(act_sm)
            for _sk in range(DECIMATION):
                raw.action_manager.apply_action()
                raw.scene.write_data_to_sim()
                raw.sim.step(render=False)
                raw.scene.update(dt=SIM_DT)
                fz_k = cs.data.net_forces_w[:, foot_cs_ids, 2].clamp_min(0.0)
                nw_k = torch.linalg.norm(cs.data.net_forces_w[:, non_foot_cs_ids, :], dim=-1).amax(dim=-1)
                tw_k = robot.data.applied_torque[:, wheel_jids]
                torch.maximum(sub_fz_max, fz_k, out=sub_fz_max)
                torch.maximum(sub_nw_max, nw_k, out=sub_nw_max)
                torch.maximum(sub_tau_w_abs, tw_k.abs().amax(dim=-1), out=sub_tau_w_abs)
                sub_gt320 += (fz_k.amax(dim=-1) > 320.0).to(torch.int64)
                sub_tau_w_last.copy_(tw_k)

            pos_log[t] = (robot.data.root_pos_w - origins).detach().cpu().numpy()
            quat_log[t] = robot.data.root_quat_w.detach().cpu().numpy()
            vel_log[t] = robot.data.root_lin_vel_b.detach().cpu().numpy()
            wz_log[t] = robot.data.root_ang_vel_b[:, 2].detach().cpu().numpy()
            dqw_log[t] = robot.data.joint_vel[:, wheel_jids].detach().cpu().numpy()
            wquat = robot.data.body_quat_w[:, foot_body_ids, :]
            tilt_log[t] = _wheel_tilt_deg_torch(wquat).detach().cpu().numpy()
            fz_log[t] = sub_fz_max.cpu().numpy()
            nw_log[t] = sub_nw_max.cpu().numpy()
            tau_abs_log[t] = sub_tau_w_abs.cpu().numpy()
            tw_last_np = sub_tau_w_last.cpu().numpy()
            if t > 0:
                tau_jmp_log[t] = np.max(np.abs(tw_last_np - prev_tau_w), axis=-1)
            prev_tau_w = tw_last_np.copy()
            gt320_log[t] = sub_gt320.cpu().numpy()

    hold_results: list[dict[str, Any]] = []
    t60 = min(3000, hold_steps)
    for meta in slot_meta:
        i = meta["slot"]
        r = eval_fn(
            is_hold=True,
            scenario_name=meta["scenario"],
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
            user_cmd=cmd_full[:, i],
            reanchor_count=0,
            t_ref_step=100,
        )
        r_t60 = eval_fn(
            is_hold=True,
            scenario_name=meta["scenario"],
            arm_name="DYNAMIMIC_COMFIX_BASE",
            pos_w=pos_log[:t60, i],
            quat_w=quat_log[:t60, i],
            vel_b=vel_log[:t60, i],
            wz_b=wz_log[:t60, i],
            tilt_deg_4=tilt_log[:t60, i],
            step_fz_max_4=fz_log[:t60, i],
            step_nw_max=nw_log[:t60, i],
            step_tau_w_abs_max=tau_abs_log[:t60, i],
            step_tau_w_jump_max=tau_jmp_log[:t60, i],
            step_gt320_substeps=gt320_log[:t60, i],
            user_cmd=cmd_full[:t60, i],
            reanchor_count=0,
            t_ref_step=100,
        )
        r["slot"] = i
        r["role"] = meta["role"]
        r["hold_58s_m3d_t60"] = r_t60["hold_60s"]
        r["effective_hold_window_s"] = "t=2.0s->62.0s (60.0s)"
        r["fz_mean_4_n"] = [round(float(v), 2) for v in np.mean(fz_log[min(100, hold_steps - 1):, i], axis=0)]
        r["fz_max_4_n"] = [round(float(v), 2) for v in np.max(fz_log[min(100, hold_steps - 1):, i], axis=0)]
        r["tilt_p95_4_deg"] = [round(float(v), 2) for v in np.percentile(tilt_log[min(100, hold_steps - 1):, i], 95, axis=0)]
        r["wheel_dq_abs_max_rad_s"] = round(float(np.max(np.abs(dqw_log[:, i]))), 4)
        r["wheel_dq_end_rms_rad_s"] = round(float(np.sqrt(np.mean(dqw_log[-min(250, hold_steps):, i] ** 2))), 4)
        hold_results.append(r)

    np.savez_compressed(
        out_dir / "physx_holds_60s_trajs.npz",
        pos_w=pos_log, quat_w=quat_log, vel_b=vel_log, wz_b=wz_log,
        tilt_deg_4=tilt_log, dqw_4=dqw_log, step_fz_max_4=fz_log,
        step_nw_max=nw_log, step_tau_w_abs_max=tau_abs_log, cmd=cmd_full,
    )
    EC.atomic_json(
        out_dir / "physx_holds_60s.json",
        {
            "schema": "d1-m3e3-physx-holds-60s-v1",
            "engine": "isaaclab_0.54.2_physx",
            "control_mode": "BASE_PURE_POLICY_ONLY",
            "d_vio_enabled": False,
            "outer_loop_enabled": False,
            "wheel_lock_enabled": False,
            "provenance": provenance,
            "env_steps": hold_steps_charged,
            "effective_hold_window_s": "t=2.0s->62.0s (60.0s)",
            "results": hold_results,
        },
    )
    return hold_results, hold_steps_charged


def run_live_phases(
    *,
    accounting: RL.EvalRunAccounting,
    budget: RL.EvalWallBudget,
    setup_and_26sc: Any,
    holds: Any,
    cleanup_fn: Any,
    out_dir: Path,
) -> tuple[int, str, dict[str, Any]]:
    """E3-specific phase orchestration; preserved accounting/status on every exit path."""
    return EC.run_eval_phases(
        accounting=accounting,
        budget=budget,
        stages=[("setup_26sc", setup_and_26sc), ("holds", holds)],
        cleanup_fn=cleanup_fn,
        out_dir=out_dir,
        failure_filename="physx_eval_failure.json",
    )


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
    ap.add_argument("--max-eval-wall-s", type=float, default=180.0)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--dry-run-preflight", action="store_true")
    args = ap.parse_args(argv)

    try:
        wall_budget_info = RL.EvalWallBudget.validate_only(args.max_eval_wall_s, E3_CLEANUP_RESERVE_S)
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
    scenarios = build_26_scenarios()
    n_sc = len(scenarios)
    n_batches = count_26_batches(scenarios)
    planned_sc_steps = n_batches * PHYSX_NUM_ENVS * SC_MAX_STEPS
    planned_hold_steps = PHYSX_NUM_ENVS * HOLD_STEPS
    planned_total = planned_sc_steps + planned_hold_steps

    if args.dry_run_preflight:
        actor_cpu, actor_sha = EC.load_verified_deploy_actor(
            args.actor_deploy, expected_sha=prov["artifact_sha256"], device="cpu"
        )
        obs59 = torch.zeros((5, 59), dtype=torch.float32)
        obs59[1, 9:14] = torch.tensor([0.0, 0.5, 0.0, 0.35, 0.0])
        obs59[2, 9:14] = torch.tensor([0.0, 0.0, 0.1, 0.35, 0.0])
        obs59[3, 9:14] = torch.tensor([0.0, 0.0, 0.0, 0.40, 0.174533])
        obs59[4, 9:14] = torch.tensor([0.0, 0.0, 0.0, 0.40, -0.174533])
        with torch.no_grad():
            act = actor_cpu.act_inference(obs59)
        assert tuple(act.shape) == (5, 16) and bool(torch.isfinite(act).all().item())
        p10_checks = {}
        for sc in scenarios:
            if "10deg" in sc["case_id"]:
                sch, _ = build_scenario_cmd_schedule(sc, t_len=SC_MAX_STEPS, dt=0.02)
                p10_checks[sc["case_id"]] = {
                    "h_end": round(float(sch[-1, 3]), 4),
                    "pitch_end_deg": round(float(np.degrees(sch[-1, 4])), 3),
                }
        assert n_sc == 26 and n_batches == 14 and planned_sc_steps == 28000
        assert planned_hold_steps == 24800 and planned_total == 52800
        caps = contract["evaluation_budget_caps"]
        assert planned_total <= int(caps["max_eval_env_steps_total"])
        assert RL.FULL_EVAL_PLAN_STEPS["eval_physx_26sc_holds"] == planned_total
        assert RL.TOTAL_PLANNED_EVAL_ENV_STEPS == 187532
        pf = {
            "schema": "d1-m3e3-physx-standalone-preflight-v1",
            "candidate_name": "DynaMimic-D1 COMFix+WM-V1",
            "engine": "isaaclab_0.54.2_physx",
            "status": "CPU_PREFLIGHT_PASS",
            "billing_bucket": "evaluation",
            "gpu_used": False,
            "cuda_initialized": bool(torch.cuda.is_available() and torch.cuda.is_initialized()),
            "control_mode": "BASE_PURE_POLICY_ONLY",
            "provenance": prov,
            "actor_sha256": actor_sha,
            "cfg_sha256": cfg_sha,
            "contract_sha256": contract_sha,
            "reference_metrics_applicable": bool(prov["reference_metrics_applicable"]),
            "retrained_weights_may_differ_from_reference": bool(prov["retrained_weights_may_differ_from_reference"]),
            "num_scenarios": n_sc,
            "batch_num_envs": PHYSX_NUM_ENVS,
            "num_batches": n_batches,
            "planned_26sc_active_env_steps": n_sc * ENVS_PER_SCENARIO * SC_MAX_STEPS,
            "planned_26sc_padding_env_steps": planned_sc_steps - n_sc * ENVS_PER_SCENARIO * SC_MAX_STEPS,
            "planned_26sc_total_env_steps": planned_sc_steps,
            "planned_hold_primary_env_steps": 5 * HOLD_STEPS,
            "planned_hold_replicate_env_steps": (PHYSX_NUM_ENVS - 5) * HOLD_STEPS,
            "planned_hold_total_env_steps": planned_hold_steps,
            "planned_total_env_steps": planned_total,
            "planned_total_substeps": planned_total * DECIMATION,
            "training_updates": 0,
            "heldout_112_used": False,
            "pitch_10deg_schedule_check": p10_checks,
            "hold_scenarios": [s[0] for s in EM.HOLD_SCENARIOS],
            "physics_engine_env": "isaaclab_0.54.2 (launch only in live mode)",
            "wall_budget": wall_budget_info,
            "budget_ledger_default": str(RL.DEFAULT_BUDGET_LEDGER.relative_to(EC.REPO_ROOT)),
        }
        EC.atomic_json(args.out_dir / "preflight_physx_eval.json", pf)
        print(json.dumps(pf, indent=2, ensure_ascii=False))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    accounting = RL.EvalRunAccounting(
        role="eval_physx_26sc_holds",
        out_dir=args.out_dir,
        ledger_path=args.budget_ledger,
        contract=contract,
        planned_steps=planned_total,
        max_eval_wall_s=args.max_eval_wall_s,
        cleanup_reserve_s=E3_CLEANUP_RESERVE_S,
        state_filename="physx_eval_run_state.json",
    )
    try:
        accounting.begin()
    except RL.BudgetCapExceeded as exc:
        print(f"BUDGET_BLOCKED: {exc}", file=sys.stderr)
        accounting.finalize(status="BUDGET_BLOCKED", error=str(exc))
        return 3
    budget = accounting.wall_budget
    state: dict[str, Any] = {
        "env_handles": None,
        "sim_app": None,
        "actor": None,
        "actor_sha": None,
        "summaries": None,
    }

    def _stage_setup_and_26sc() -> None:
        os.environ.setdefault("DISPLAY", ":1")
        from isaaclab.app import AppLauncher  # noqa: PLC0415

        app_launcher = AppLauncher(headless=True, device="cuda:0")
        state["sim_app"] = app_launcher.app
        from d1_policy_m3e3.physx_env import build_play_env, make_play_env_cfg  # noqa: PLC0415

        actor, actor_sha = EC.load_verified_deploy_actor(
            args.actor_deploy, expected_sha=prov["artifact_sha256"], device="cuda:0"
        )
        state["actor"], state["actor_sha"] = actor, actor_sha
        env_cfg = make_play_env_cfg(num_envs=PHYSX_NUM_ENVS, seed=int(args.seed), device="cuda:0")
        handles = build_play_env(env_cfg, seed=int(args.seed))
        state["env_handles"] = handles
        accounting.set_phase("26sc")
        summaries, _sc_meta, sc_steps = _run_26sc(
            handles,
            actor,
            scenarios,
            args.out_dir,
            int(args.seed),
            None,
            budget=budget,
            accounting=accounting,
        )
        state["summaries"] = summaries
        EC.atomic_json(
            args.out_dir / "physx_eval_summary.json",
            {
                "schema": "d1-m3e3-physx-26sc-eval-v1",
                "engine": "isaaclab_0.54.2_physx",
                "status": "COMPLETED",
                "actor_deploy_sha256": actor_sha,
                "control_mode": "BASE_PURE_POLICY_ONLY",
                "provenance": prov,
                "provenance_kind": prov["kind"],
                "reference_metrics_applicable": bool(prov["reference_metrics_applicable"]),
                "retrained_weights_may_differ_from_reference": bool(prov["retrained_weights_may_differ_from_reference"]),
                "heldout_112_used": False,
                "num_scenarios": n_sc,
                "physx_env_steps_used": int(sc_steps),
                "scenarios": summaries,
            },
        )

    def _stage_holds() -> None:
        accounting.set_phase("holds")
        _hold_results, _hold_steps = _run_holds(
            state["env_handles"],
            state["actor"],
            args.out_dir,
            None,
            budget=budget,
            accounting=accounting,
            provenance=prov,
        )

    def _cleanup() -> dict[str, Any]:
        errors: list[str] = []
        raw_ok = True
        app_ok = True
        handles = state.get("env_handles")
        if handles is not None and handles.get("raw") is not None:
            try:
                handles["raw"].close()
            except Exception as exc:
                raw_ok = False
                errors.append(f"raw.close: {type(exc).__name__}: {exc}")
        sim_app = state.get("sim_app")
        if sim_app is not None:
            try:
                sim_app.close()
            except Exception as exc:
                app_ok = False
                errors.append(f"sim_app.close: {type(exc).__name__}: {exc}")
        return {
            "raw_close_ok": raw_ok,
            "sim_app_close_ok": app_ok,
            "cleanup_ok": len(errors) == 0,
            "errors": errors,
        }

    rc, status, _snap = run_live_phases(
        accounting=accounting,
        budget=budget,
        setup_and_26sc=_stage_setup_and_26sc,
        holds=_stage_holds,
        cleanup_fn=_cleanup,
        out_dir=args.out_dir,
    )
    print(json.dumps({
        "status": status,
        "rc": int(rc),
        "env_steps_eval": int(accounting.env_steps_eval),
        "sc_steps": int(accounting.sc_steps),
        "hold_steps": int(accounting.hold_steps),
        "budget_ledger": str(args.budget_ledger),
    }, ensure_ascii=False))
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
