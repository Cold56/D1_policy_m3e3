"""M3A M2-grade mjlab diagnostic pipeline (real sensors, 200 Hz trajs, native videos, 3-track L3, L4).

Strictly reuses M2-verified `m2_sensors_and_slip.py`, `m2_l3_l4_probe.py`, and
`eval_and_probes.py:run_l2_wm_self_rollout`. Fixes the historical M2 `drift_attribution`
wheel-velocity slice bug (uses `W0_ISAAC_WHEEL_INDICES=(3,7,11,15)` instead of `[12:16]`).
Supports BOTH `cuda:0` (Launch #2 production, 192 envs) and `cpu` (real CPU production-path test).
Bills EVERY real env step into the unified ledger and flushes inside `finally:`.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import torch
from tensordict import TensorDict

from .eval_and_probes import (
    _build_m1_eval_scenarios,
    _scenario_cmd_schedule,
    run_l2_wm_self_rollout,
)
from .interface import (
    DECIMATION,
    STEP_DT,
    W0_ISAAC_WHEEL_INDICES,
    W0_WEIGHT_N,
    W0_WHEEL_RADIUS_M,
    w0_actuator_torques_isaac,
)
from .m2_l3_l4_probe import (
    L3_EPS_SCALES,
    STATE_JAC_KEY_COLS,
    aggregate_l3_horizon_result,
    compute_actor_param_directional_grad_wm,
    compute_effective_fd_grad,
    compute_wm_action_and_state_jacobians,
    eps_key,
    replicate_branch_states_with_origins,
    run_l4_temporary_perturbation_probe,
    verify_full_state_restore_parity,
)
from .m2_sensors_and_slip import (
    STATIC_CALIBRATION_LEG12_ACTION,
    WHEEL_ORDER,
    compute_masked_slip_and_airborne_spin,
    evaluate_sensor_trust_gate,
    is_motion_settled,
    read_foot_and_nonwheel_200hz,
    summarize_contact_timing_200hz,
    verify_turning_slip_formula_consistency,
)
from .rewards import NativeW0WheelKinematics, compute_native_5d_wm_reward

REGIME_NAMES: tuple[str, ...] = ("stand", "vx_pos", "vy_pos", "vy_neg", "wz_pos", "coupled_5d")
L3_HORIZONS: tuple[int, ...] = (1, 4, 8, 12)
DEFAULT_VIDEO_SCENARIOS: tuple[str, ...] = (
    "stand", "vx_pos", "vy_pos", "vy_neg", "wz_pos", "height_low", "height_high", "pitch_pos", "coupled_5d",
)


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _touch_hb(hb_path: Path | None) -> None:
    if hb_path is None:
        return
    try:
        hb_path.write_text(f"{time.time():.3f}\n", encoding="utf-8")
    except OSError:
        pass


def _build_l3_fd_entry(
    *,
    ret_p: torch.Tensor,
    rs_h_key4: torch.Tensor,
    u0_reg: torch.Tensor,
    u_pos_reg: torch.Tensor,
    u_neg_reg: torch.Tensor,
    eps: float,
    n_reg: int,
) -> dict[str, Any]:
    rp = ret_p.detach().view(n_reg, 16, 2).cpu().numpy()
    sp = rs_h_key4.detach().view(n_reg, 16, 2, len(STATE_JAC_KEY_COLS)).cpu().numpy()
    s_pos = sp[:, :, 0, :].transpose(0, 2, 1)
    s_neg = sp[:, :, 1, :].transpose(0, 2, 1)
    return {
        "reward_fd": compute_effective_fd_grad(
            rp[:, :, 0], rp[:, :, 1], u0_reg.detach().cpu().numpy(), u_pos_reg.detach().cpu().numpy(), u_neg_reg.detach().cpu().numpy(), eps
        ),
        "state_jac_fd": compute_effective_fd_grad(
            s_pos, s_neg, u0_reg.detach().cpu().numpy(), u_pos_reg.detach().cpu().numpy(), u_neg_reg.detach().cpu().numpy(), eps
        ),
    }


def _compute_m3a_drift_and_motion_summary(
    *,
    scenarios: list[dict[str, Any]],
    reps: int,
    full_50: np.ndarray,
    act_50: np.ndarray,
    cmd_50: np.ndarray,
    sub_fz4: np.ndarray,
    sub_nw: np.ndarray,
    sub_slip_long: np.ndarray,
    sub_slip_lat: np.ndarray,
    sub_air_spin: np.ndarray,
    sub_foot_z: np.ndarray,
    foot_pos_50: np.ndarray,
    rep: Any,
    fk_mod: NativeW0WheelKinematics,
    soft_lim: torch.Tensor,
    rcfg: Any,
    action_limits: tuple[torch.Tensor, torch.Tensor],
) -> dict[str, Any]:
    """Fixed-wheel-index motion quality & drift summary (uses W0_ISAAC_WHEEL_INDICES=[3,7,11,15])."""
    dev = soft_lim.device
    lo_np = action_limits[0].detach().cpu().numpy()
    hi_np = action_limits[1].detach().cpu().numpy()
    t0_ss = max(0, full_50.shape[0] // 2)
    t0_sub = t0_ss * DECIMATION
    out: dict[str, Any] = {"wheel_indices_isaac": list(W0_ISAAC_WHEEL_INDICES), "scenarios": {}}
    for si, sc in enumerate(scenarios):
        nm = sc["name"]
        lo, hi = si * reps, (si + 1) * reps
        fs_ss = full_50[t0_ss:, lo:hi, :]
        ac_ss = act_50[t0_ss:, lo:hi, :]
        cm_ss = cmd_50[t0_ss:, lo:hi, :]
        fz_ss = sub_fz4[t0_sub:, lo:hi, :]
        nw_ss = sub_nw[t0_sub:, lo:hi]
        sl_l = sub_slip_long[t0_sub:, lo:hi]
        sl_y = sub_slip_lat[t0_sub:, lo:hi]
        sp_ss = sub_air_spin[t0_sub:, lo:hi]
        fz_z = sub_foot_z[t0_sub:, lo:hi, :] - W0_WHEEL_RADIUS_M

        qj = fs_ss[..., 7:23]
        qd_all = fs_ss[..., 29:45]
        qd_whl = qd_all[..., list(W0_ISAAC_WHEEL_INDICES)]  # FIXED: Isaac wheel slots [3,7,11,15]!

        # Mechanical power & energy per meter over steady window
        qj_t = torch.from_numpy(qj.reshape(-1, 16)).to(dev, dtype=torch.float32)
        qd_t = torch.from_numpy(qd_all.reshape(-1, 16)).to(dev, dtype=torch.float32)
        ac_t = torch.from_numpy(ac_ss.reshape(-1, 16)).to(dev, dtype=torch.float32)
        with torch.no_grad():
            tau_t = w0_actuator_torques_isaac(qj_t, qd_t, ac_t)
            mech_power_w = float((tau_t * qd_t).abs().sum(dim=-1).mean().item())

        fs_flat = torch.from_numpy(fs_ss.reshape(-1, 45)).to(dev, dtype=torch.float32)
        cm_flat = torch.from_numpy(cm_ss.reshape(-1, 5)).to(dev, dtype=torch.float32)
        with torch.no_grad():
            rs_flat = rep.represent(fs_flat)
            p_w_b, _ = fk_mod(rs_flat[:, 10:26].index_select(-1, fk_mod.leg_idx))
            r_tot, _ = compute_native_5d_wm_reward(
                rs_flat, ac_t, ac_t, cm_flat, soft_lim, rcfg, fk_mod, lat_scrub_scale=1.0
            )
            vb_mean = rs_flat[:, 4:7].mean(dim=0).cpu().numpy()
            wz_mean = float(rs_flat[:, 9].mean().item())
            z_mean = float(rs_flat[:, 0].mean().item())
            x_foot_mean = p_w_b[:, :, 0].mean(dim=0).cpu().numpy()
            y_foot_mean = p_w_b[:, :, 1].mean(dim=0).cpu().numpy()

        dist_m = float(np.linalg.norm(full_50[-1, lo:hi, :2] - full_50[t0_ss, lo:hi, :2], axis=-1).mean())
        dur_s = float((full_50.shape[0] - t0_ss) * STEP_DT)
        j_per_m = (mech_power_w * dur_s / dist_m) if dist_m > 0.05 else None
        fc_y_reloc = float((foot_pos_50[-1, lo:hi, :, 1].mean(axis=-1) - foot_pos_50[0, lo:hi, :, 1].mean(axis=-1)).mean())
        fc_x_reloc = float((foot_pos_50[-1, lo:hi, :, 0].mean(axis=-1) - foot_pos_50[0, lo:hi, :, 0].mean(axis=-1)).mean())

        fz_mean = np.mean(fz_ss, axis=(0, 1))
        sat_lo = np.mean(ac_ss <= (lo_np + 1e-3), axis=(0, 1))
        sat_hi = np.mean(ac_ss >= (hi_np - 1e-3), axis=(0, 1))
        act_mean = np.mean(ac_ss, axis=(0, 1))
        qd_w_mean = np.mean(qd_whl, axis=(0, 1))
        ct = summarize_contact_timing_200hz(
            sub_fz4[:, lo:hi, :].reshape(-1, 4),
            sub_nw[:, lo:hi].reshape(-1),
        )
        out["scenarios"][nm] = {
            "mean_cmd_5d": [round(float(x), 4) for x in np.mean(cm_ss, axis=(0, 1))],
            "mean_z_m": round(z_mean, 4),
            "mean_vb_m_s": [round(float(x), 4) for x in vb_mean],
            "mean_wz_rad_s": round(wz_mean, 4),
            "mean_reward_rate_b1": round(float(r_tot.mean().item()), 4),
            "mean_fz_4_n": {w: round(float(fz_mean[wi]), 2) for wi, w in enumerate(WHEEL_ORDER)},
            "front_minus_rear_fz_n": round(float((fz_mean[0] + fz_mean[1]) - (fz_mean[2] + fz_mean[3])), 2),
            "left_minus_right_fz_n": round(float((fz_mean[0] + fz_mean[2]) - (fz_mean[1] + fz_mean[3])), 2),
            "nonwheel_max_n": round(float(np.max(nw_ss)), 3),
            "mean_foot_x_b_4": [round(float(x), 4) for x in x_foot_mean],
            "mean_foot_y_b_4": [round(float(x), 4) for x in y_foot_mean],
            "foot_centroid_dx_m": round(fc_x_reloc, 4),
            "foot_centroid_dy_m": round(fc_y_reloc, 4),
            "z_clear_p95_mm_4": [round(float(np.quantile(fz_z[..., wi], 0.95) * 1000.0), 2) for wi in range(4)],
            "z_clear_max_mm_4": [round(float(np.max(fz_z[..., wi]) * 1000.0), 2) for wi in range(4)],
            "slip_long_loaded_mean_m_s": round(float(np.mean(sl_l)), 4),
            "slip_lat_loaded_mean_m_s": round(float(np.mean(sl_y)), 4),
            "airborne_spin_max_mean_rad_s": round(float(np.mean(sp_ss)), 3),
            "wheel_qd_mean_rad_s_4": {w: round(float(qd_w_mean[wi]), 3) for wi, w in enumerate(WHEEL_ORDER)},
            "wheel_action_mean_4": {w: round(float(act_mean[12 + wi]), 3) for wi, w in enumerate(WHEEL_ORDER)},
            "wheel_sat_lo_frac_4": {w: round(float(sat_lo[12 + wi]), 4) for wi, w in enumerate(WHEEL_ORDER)},
            "wheel_sat_hi_frac_4": {w: round(float(sat_hi[12 + wi]), 4) for wi, w in enumerate(WHEEL_ORDER)},
            "mech_power_mean_w": round(mech_power_w, 2),
            "energy_per_meter_j_m": round(j_per_m, 2) if j_per_m is not None else None,
            "contact_200hz": ct,
        }
    return out


def run_m3a_mjlab_diagnostics(
    *,
    stack: dict[str, Any],
    cfg: dict[str, Any],
    out_dir: Path,
    bill_fn: Callable[[int, str], None],
    remaining_steps_fn: Callable[[], int],
    save_ledger_fn: Callable[[], None],
    l4_param_charge_fn: Callable[[int], None] | None = None,
    device: str = "cuda:0",
    num_envs: int = 192,
    max_steps: int = 250,
    seed: int = 101,
    render_videos: bool = True,
    run_l3: bool = True,
    run_l4: bool = True,
    horizons: tuple[int, ...] = L3_HORIZONS,
    eps_scales: tuple[float, ...] = L3_EPS_SCALES,
    settle_max_steps: int = 200,
    hb_path: Path | None = None,
    eval_scenarios: list[dict[str, Any]] | None = None,
    l3_regimes: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Run full M2-grade diagnostics on a fresh mjlab scene with real 200 Hz sensors."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from supermimic.sim_context import SimContext
    from scripts.d1_loco.sm_native_5d.env_cfg import Native5DCommandSpec, make_d1_native_5d_env_cfg

    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd_raw = cfg["commands"]
    cmd_spec = Native5DCommandSpec(
        lin_vel_x=tuple(cmd_raw["lin_vel_x"]),
        lin_vel_y=tuple(cmd_raw["lin_vel_y"]),
        lin_vel_y_supercritical_min=float(cmd_raw["lin_vel_y_supercritical_min"]),
        ang_vel_z=tuple(cmd_raw["ang_vel_z"]),
        target_height=tuple(cmd_raw["target_height"]),
        target_pitch=tuple(cmd_raw["target_pitch"]),
        height_slew_rate_m_s=float(cmd_raw.get("height_slew_rate_m_s", 0.04)),
        pitch_slew_rate_rad_s=float(cmd_raw.get("pitch_slew_rate_rad_s", 0.08)),
    )
    env_cfg = make_d1_native_5d_env_cfg(play=False, dr_level=int(cfg["env"]["dr_level"]), cmd_spec=cmd_spec)
    env_cfg.scene.num_envs = int(num_envs)
    env_cfg.seed = int(seed)
    env_cfg.episode_length_s = 30.0

    base_env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    renderer = None
    try:
        env = RslRlVecEnvWrapper(base_env)
        unwrapped = env.unwrapped
        robot = unwrapped.scene["robot"]
        foot_sensor = unwrapped.scene["foot_ground_forces"]
        nw_sensor = unwrapped.scene["nonwheel_support"]
        origins = unwrapped.scene.env_origins.detach()
        cmd_term = unwrapped.command_manager.get_term("twist")
        sim_ctx = SimContext.from_env(unwrapped)
        act_mgr = unwrapped.action_manager

        foot_body_ids = torch.tensor(
            robot.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)[0],
            device=device, dtype=torch.long,
        )
        whl_jids = torch.tensor(
            robot.find_joints(["FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint"], preserve_order=True)[0],
            device=device, dtype=torch.long,
        )
        leg_jids = torch.tensor(
            robot.find_joints(
                [
                    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
                    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
                    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
                    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
                ],
                preserve_order=True,
            )[0],
            device=device, dtype=torch.long,
        )

        actor = stack["actor"]
        dynamics = stack["dynamics"]
        rep = stack["representation"]
        rcfg = stack["reward_cfg"]
        wm_env = stack["wm_env"]
        fk_mod = wm_env.fk_mod
        soft_lim = wm_env._soft_limits
        lo_a, hi_a = stack["action_limits"]
        actor.eval()
        dynamics.eval()

        # --- Stage 1: M2-verified SensorTrustGate (static calibration pose ONLY for sensors!) ---
        env.reset()
        cal_act = torch.zeros((num_envs, 16), device=device, dtype=torch.float32)
        cal_act[:, :12] = torch.tensor(STATIC_CALIBRATION_LEG12_ACTION, device=device, dtype=torch.float32)
        cmd_term.time_left.fill_(1e9)
        cmd_term._command.zero_()
        cmd_term._command[:, 3] = 0.35
        landing_peak_fz = 0.0
        landing_peak_step = -1
        settle_detected = False
        settle_detected_step: int | None = None
        consec_settled = 0
        static_fz_win: list[torch.Tensor] = []
        static_nw_win: list[torch.Tensor] = []
        static_window_any_reset = False
        settled_metrics: dict[str, float] = {}
        consec_req = 3
        win_req = 10
        for s_idx in range(settle_max_steps):
            _, _, dones_s, _ = env.step(cal_act)
            bill_fn(num_envs, "sensor_trust_env_steps")
            sr = read_foot_and_nonwheel_200hz(foot_sensor, nw_sensor)
            fz_sum_mean = float(sr["foot_fz_4"].sum(dim=-1).mean().item())
            if fz_sum_mean > landing_peak_fz:
                landing_peak_fz = fz_sum_mean
                landing_peak_step = s_idx + 1
            settled_now, settled_metrics = is_motion_settled(
                robot.data.root_link_lin_vel_w,
                robot.data.root_link_ang_vel_w,
                robot.data.joint_vel[:, leg_jids],
            )
            if not settle_detected:
                if settled_now:
                    consec_settled += 1
                    if consec_settled >= consec_req:
                        settle_detected = True
                        settle_detected_step = s_idx + 1
                else:
                    consec_settled = 0
            else:
                if bool((dones_s > 0).any().item()):
                    static_window_any_reset = True
                static_fz_win.append(sr["foot_fz_4"].clone())
                static_nw_win.append(sr["nonwheel_fz_sum"].clone())
                if len(static_fz_win) >= win_req:
                    break
        if not static_fz_win:
            sr_last = read_foot_and_nonwheel_200hz(foot_sensor, nw_sensor)
            static_fz_win.append(sr_last["foot_fz_4"].clone())
            static_nw_win.append(sr_last["nonwheel_fz_sum"].clone())

        roll_act = cal_act.clone()
        roll_act[:, 12:16] = 0.8
        for _ in range(10):
            env.step(roll_act)
            bill_fn(num_envs, "sensor_trust_env_steps")
        rl_read = read_foot_and_nonwheel_200hz(foot_sensor, nw_sensor)
        rl_slip = compute_masked_slip_and_airborne_spin(
            wheel_pos_w=robot.data.body_link_pos_w[:, foot_body_ids, :],
            wheel_lin_vel_w=robot.data.body_link_lin_vel_w[:, foot_body_ids, :],
            wheel_ang_vel_w=robot.data.body_link_ang_vel_w[:, foot_body_ids, :],
            wheel_joint_vel_4=robot.data.joint_vel[:, whl_jids],
            root_quat_w=robot.data.root_link_quat_w,
            foot_fz_4=rl_read["foot_fz_4"],
        )
        pure_roll_slip = float(rl_slip["mean_abs_slip_long"].median().item())

        turn_act = cal_act.clone()
        turn_act[:, (12, 14)] = -0.6
        turn_act[:, (13, 15)] = 0.6
        for _ in range(3):
            env.step(turn_act)
            bill_fn(num_envs, "sensor_trust_env_steps")
        tr_read = read_foot_and_nonwheel_200hz(foot_sensor, nw_sensor)
        tr_lin = robot.data.body_link_lin_vel_w[:, foot_body_ids, :]
        tr_ang = robot.data.body_link_ang_vel_w[:, foot_body_ids, :]
        tr_quat = robot.data.root_link_quat_w
        tr_slip = compute_masked_slip_and_airborne_spin(
            wheel_pos_w=robot.data.body_link_pos_w[:, foot_body_ids, :],
            wheel_lin_vel_w=tr_lin,
            wheel_ang_vel_w=tr_ang,
            wheel_joint_vel_4=robot.data.joint_vel[:, whl_jids],
            root_quat_w=tr_quat,
            foot_fz_4=tr_read["foot_fz_4"],
        )
        turn_formula_err = verify_turning_slip_formula_consistency(
            wheel_lin_vel_w=tr_lin,
            wheel_ang_vel_w=tr_ang,
            root_quat_w=tr_quat,
            foot_fz_4=tr_read["foot_fz_4"],
            slip_out=tr_slip,
        )
        air_qpos = unwrapped.sim.data.qpos.clone()
        air_qpos[:, 2] = origins[:, 2] + 1.5
        unwrapped.sim.data.qpos.copy_(air_qpos)
        unwrapped.sim.data.qvel.zero_()
        unwrapped.sim.forward()
        unwrapped.scene.update(dt=0.0)
        air_read = read_foot_and_nonwheel_200hz(foot_sensor, nw_sensor)
        trust = evaluate_sensor_trust_gate(
            static_foot_fz_4=torch.stack(static_fz_win, dim=0),
            static_nonwheel_fz_sum=torch.stack(static_nw_win, dim=0),
            pure_roll_slip_long_abs_m_s=pure_roll_slip,
            airborne_foot_fz_4=air_read["foot_fz_4"],
            airborne_contact_mask_4=air_read["foot_fz_4"] > 1.0,
            turning_slip_xy_m_s=float(tr_slip["mean_slip_xy"].median().item()),
            turning_foot_fz_4=tr_read["foot_fz_4"],
            turning_slip_long_abs_m_s=float(tr_slip["mean_abs_slip_long"].median().item()),
            turning_slip_lat_abs_m_s=float(tr_slip["mean_abs_slip_lat"].median().item()),
            turning_kinematics_formula_err_m_s=turn_formula_err,
            expected_weight_n=W0_WEIGHT_N,
            fail_closed=False,
            landing_impact_fz_sum_peak_n=landing_peak_fz,
            landing_impact_peak_step=landing_peak_step,
            settle_detected=settle_detected,
            settle_detected_step=settle_detected_step,
            settled_motion_metrics=settled_metrics,
            static_window_any_reset=static_window_any_reset,
        )
        _atomic_json(out_dir / "sensor_trust_gate.json", trust.to_dict())
        _touch_hb(hb_path)
        save_ledger_fn()

        # --- Stage 2: 200 Hz 14-scenario (or 16-scenario for expanded M3C pitch) closed-loop eval ---
        if eval_scenarios is not None:
            scenarios = list(eval_scenarios)
        else:
            scenarios = list(_build_m1_eval_scenarios())
            if abs(float(cmd_raw["target_pitch"][1])) >= 0.15:
                scenarios.extend([
                    {"name": "pitch_pos_10deg", "family": "pitch", "cmd": (0.0, 0.0, 0.0, 0.40, 0.174533)},
                    {"name": "pitch_neg_10deg", "family": "pitch", "cmd": (0.0, 0.0, 0.0, 0.40, -0.174533)},
                ])
        sc_name_to_idx = {s["name"]: i for i, s in enumerate(scenarios)}
        n_sc = len(scenarios)
        reps = max(1, num_envs // n_sc)
        active_m = min(num_envs, n_sc * reps)
        active_scenarios = scenarios if num_envs >= n_sc else scenarios[:num_envs]
        if num_envs < n_sc:
            reps = 1
            active_m = num_envs
        cmd_sched = torch.zeros((max_steps, num_envs, 5), device=device, dtype=torch.float32)
        for si, sc in enumerate(active_scenarios):
            c_t = torch.from_numpy(_scenario_cmd_schedule(sc, max_steps)).to(device=device)
            cmd_sched[:, si * reps : (si + 1) * reps, :] = c_t.unsqueeze(1).expand(-1, reps, -1)

        T_sub = max_steps * DECIMATION
        sub_fz4 = np.zeros((T_sub, active_m, 4), dtype=np.float32)
        sub_nw = np.zeros((T_sub, active_m), dtype=np.float32)
        sub_slip_long = np.zeros((T_sub, active_m), dtype=np.float32)
        sub_slip_lat = np.zeros((T_sub, active_m), dtype=np.float32)
        sub_air_spin = np.zeros((T_sub, active_m), dtype=np.float32)
        sub_foot_z = np.zeros((T_sub, active_m, 4), dtype=np.float32)
        foot_pos_50 = np.zeros((max_steps, active_m, 4, 3), dtype=np.float32)
        full_50 = np.zeros((max_steps, active_m, 45), dtype=np.float32)
        act_50 = np.zeros((max_steps, active_m, 16), dtype=np.float32)
        cmd_50 = np.zeros((max_steps, active_m, 5), dtype=np.float32)
        sim_ctx_50 = np.zeros((max_steps, active_m, sim_ctx.output_dim), dtype=np.float32)

        sub_ptr = {"t": 0, "k": 0, "active": False}
        orig_update = unwrapped.scene.update

        def _wrapped_update(dt: float = 0.0) -> None:
            orig_update(dt)
            if not sub_ptr["active"] or sub_ptr["k"] >= DECIMATION:
                return
            idx = sub_ptr["t"] * DECIMATION + sub_ptr["k"]
            sub_ptr["k"] += 1
            with torch.no_grad():
                r = read_foot_and_nonwheel_200hz(foot_sensor, nw_sensor)
                fz_cur = r["foot_fz_4"][:active_m]
                sub_fz4[idx] = fz_cur.cpu().numpy()
                sub_nw[idx] = r["nonwheel_fz_sum"][:active_m].cpu().numpy()
                sl = compute_masked_slip_and_airborne_spin(
                    wheel_pos_w=robot.data.body_link_pos_w[:active_m, foot_body_ids, :],
                    wheel_lin_vel_w=robot.data.body_link_lin_vel_w[:active_m, foot_body_ids, :],
                    wheel_ang_vel_w=robot.data.body_link_ang_vel_w[:active_m, foot_body_ids, :],
                    wheel_joint_vel_4=robot.data.joint_vel[:active_m, whl_jids],
                    root_quat_w=robot.data.root_link_quat_w[:active_m],
                    foot_fz_4=fz_cur,
                )
                sub_slip_long[idx] = sl["mean_abs_slip_long"].cpu().numpy()
                sub_slip_lat[idx] = sl["mean_abs_slip_lat"].cpu().numpy()
                sub_air_spin[idx] = sl["airborne_wheel_spin_max_rad_s"].cpu().numpy()
                sub_foot_z[idx] = (robot.data.body_link_pos_w[:active_m, foot_body_ids, 2] - origins[:active_m, 2:3]).cpu().numpy()

        vid_status = "SKIPPED_NO_VIDEO"
        vid_paths: dict[str, str] = {}
        keyframe_paths: list[str] = []
        video_scs = [nm for nm in DEFAULT_VIDEO_SCENARIOS if nm in {s["name"] for s in active_scenarios}]
        for extra_nm in ("pitch_pos_10deg", "pitch_neg_10deg"):
            if extra_nm in sc_name_to_idx and extra_nm not in video_scs:
                video_scs.append(extra_nm)
        fixed_top_scs = [
            nm for nm in (
                "stand", "height_high", "pitch_pos_10deg", "pitch_neg_10deg",
                "vx_pos", "vy_pos", "vy_neg", "wz_pos", "coupled_5d",
            )
            if nm in sc_name_to_idx
        ]
        frames_map: dict[str, list[np.ndarray]] = {nm: [] for nm in video_scs}
        fixed_top_frames_map: dict[str, list[np.ndarray]] = {nm: [] for nm in fixed_top_scs}
        fixed_top_cam: Any = None
        fixed_top_lookats: dict[str, tuple[float, float, float]] = {}
        if render_videos and device.startswith("cuda"):
            try:
                from mjlab.viewer.offscreen_renderer import OffscreenRenderer
                v_kw: dict[str, Any] = {"height": 480, "width": 640, "distance": 1.8, "elevation": -18.0, "azimuth": 135.0}
                if hasattr(env_cfg.viewer, "max_extra_envs"):
                    v_kw["max_extra_envs"] = 0
                if hasattr(env_cfg.viewer, "env_idx"):
                    v_kw["env_idx"] = 0
                viewer_cfg = dataclasses.replace(env_cfg.viewer, **v_kw)
                renderer = OffscreenRenderer(
                    model=unwrapped.sim.mj_model,
                    cfg=viewer_cfg,
                    scene=unwrapped.scene,
                    sim_model=unwrapped.sim.model,
                    expanded_fields=unwrapped.sim.expanded_fields,
                )
                renderer.initialize()
                vid_status = "ACTIVE"
            except Exception as exc:
                vid_status = f"UNAVAILABLE:{type(exc).__name__}:{exc}"
                renderer = None

        kf_dir = out_dir / "keyframes"
        kf_views = (("front", 180.0, -8.0), ("side", 90.0, -8.0), ("oblique", 135.0, -18.0), ("top", 90.0, -75.0))
        onpolicy_snaps: dict[str, torch.Tensor] = {}
        snap_step = max_steps // 2
        kf_steps = {snap_step, max_steps - 1}

        env.reset()
        if renderer is not None and fixed_top_scs:
            import mujoco as _mj
            fixed_top_cam = _mj.MjvCamera()
            _mj.mjv_defaultCamera(fixed_top_cam)
            fixed_top_cam.type = _mj.mjtCamera.mjCAMERA_FREE
            fixed_top_cam.distance = 3.2
            fixed_top_cam.elevation = -89.0
            fixed_top_cam.azimuth = 90.0
            # Lock each scenario's fixed-world camera to its t=0 robot XY in renderer coords (zero camera follow!).
            init_xy_all = robot.data.root_link_pos_w[:, :2].detach().cpu().numpy()
            for nm in fixed_top_scs:
                ei = int(sc_name_to_idx[nm] * reps)
                # Note: OffscreenRenderer subtracts env origin? Check actual renderer frame via origin-relative offset if synced.
                ox = float(init_xy_all[ei, 0] - origins[ei, 0].item())
                oy = float(init_xy_all[ei, 1] - origins[ei, 1].item())
                # If _sync_data_fields keeps world coords, add origin back: safe to inspect origins.
                fixed_top_lookats[nm] = (float(init_xy_all[ei, 0]), float(init_xy_all[ei, 1]), 0.35)
                _ = (ox, oy)
        unwrapped.scene.update = _wrapped_update
        try:
            for t in range(max_steps):
                c_now = cmd_sched[t]
                cmd_term.time_left.fill_(1e9)
                cmd_term._command.copy_(c_now)
                if hasattr(cmd_term, "_target_cmd"):
                    cmd_term._target_cmd.copy_(c_now)
                obs = env.get_observations()
                fs_now = obs["full_state"][:active_m].to(device)
                sens = obs["actor"].to(device)
                td = TensorDict({"history": sens.unsqueeze(1), "goal_velocity": c_now}, batch_size=[num_envs], device=device)
                with torch.no_grad():
                    u = actor(td).clamp(lo_a.to(device), hi_a.to(device))

                full_50[t] = fs_now.cpu().numpy()
                foot_pos_50[t] = (robot.data.body_link_pos_w[:active_m, foot_body_ids, :] - origins[:active_m].unsqueeze(1)).cpu().numpy()
                act_50[t] = u[:active_m].cpu().numpy()
                cmd_50[t] = c_now[:active_m].cpu().numpy()
                sim_ctx_50[t] = sim_ctx.read(unwrapped)[:active_m].cpu().numpy()

                if t == snap_step:
                    onpolicy_snaps = {
                        "qpos": unwrapped.sim.data.qpos.clone(),
                        "qvel": unwrapped.sim.data.qvel.clone(),
                        "ctrl": unwrapped.sim.data.ctrl.clone(),
                        "action": act_mgr._action.clone(),
                        "prev_action": act_mgr._prev_action.clone(),
                        "prev_prev_action": act_mgr._prev_prev_action.clone(),
                        "episode_length_buf": unwrapped.episode_length_buf.clone(),
                        "cmd": c_now.clone(),
                        "full_state": obs["full_state"].clone(),
                        "actor_obs": obs["actor"].clone(),
                        "sim_ctx": sim_ctx.read(unwrapped).clone(),
                    }
                    if hasattr(unwrapped.sim.data, "act") and unwrapped.sim.data.act is not None and unwrapped.sim.data.act.numel() > 0:
                        onpolicy_snaps["act"] = unwrapped.sim.data.act.clone()

                sub_ptr["t"] = t
                sub_ptr["k"] = 0
                sub_ptr["active"] = True
                env.step(u)
                sub_ptr["active"] = False
                bill_fn(num_envs, "mjlab_eval_env_steps")

                if renderer is not None:
                    if t % 2 == 0:
                        renderer._cam.azimuth = 135.0
                        renderer._cam.elevation = -18.0
                        for nm in video_scs:
                            ei = int(sc_name_to_idx[nm] * reps)
                            try:
                                renderer._env_ids = (ei,)
                                renderer.update(unwrapped.sim.data)
                                frames_map[nm].append(renderer.render().copy())
                                if fixed_top_cam is not None and nm in fixed_top_lookats:
                                    lx, ly, lz = fixed_top_lookats[nm]
                                    fixed_top_cam.lookat[0] = lx
                                    fixed_top_cam.lookat[1] = ly
                                    fixed_top_cam.lookat[2] = lz
                                    renderer.update(unwrapped.sim.data, camera=fixed_top_cam)
                                    fixed_top_frames_map[nm].append(renderer.render().copy())
                            except Exception as exc:
                                vid_status = f"RENDER_ABORT:{type(exc).__name__}:{exc}"
                                renderer.close()
                                renderer = None
                                break
                    if renderer is not None and t in kf_steps:
                        from PIL import Image
                        kf_dir.mkdir(parents=True, exist_ok=True)
                        for nm in video_scs:
                            ei = int(sc_name_to_idx[nm] * reps)
                            renderer._env_ids = (ei,)
                            for vname, az, el in kf_views:
                                renderer._cam.azimuth = az
                                renderer._cam.elevation = el
                                renderer.update(unwrapped.sim.data)
                                fp = kf_dir / f"mjlab_{nm}_t{t:03d}_{vname}.png"
                                Image.fromarray(renderer.render()).save(str(fp))
                                keyframe_paths.append(str(fp))
                            if fixed_top_cam is not None and nm in fixed_top_lookats:
                                lx, ly, lz = fixed_top_lookats[nm]
                                fixed_top_cam.lookat[0] = lx
                                fixed_top_cam.lookat[1] = ly
                                fixed_top_cam.lookat[2] = lz
                                renderer.update(unwrapped.sim.data, camera=fixed_top_cam)
                                fp_top = kf_dir / f"mjlab_{nm}_t{t:03d}_fixed_top.png"
                                Image.fromarray(renderer.render()).save(str(fp_top))
                                keyframe_paths.append(str(fp_top))
                if t % 50 == 0:
                    _touch_hb(hb_path)
        finally:
            unwrapped.scene.update = orig_update

        if frames_map and any(frames_map.values()):
            import imageio.v2 as imageio
            vdir = out_dir / "videos"
            vdir.mkdir(parents=True, exist_ok=True)
            for nm, fl in frames_map.items():
                if fl:
                    vp = vdir / f"mjlab_{nm}.mp4"
                    imageio.mimsave(str(vp), fl, fps=25, macro_block_size=1)
                    vid_paths[nm] = str(vp)
            for nm, fl in fixed_top_frames_map.items():
                if fl:
                    vp_t = vdir / f"mjlab_{nm}_fixed_top.mp4"
                    imageio.mimsave(str(vp_t), fl, fps=25, macro_block_size=1)
                    vid_paths[f"{nm}_fixed_top"] = str(vp_t)

        npz_path = out_dir / "mjlab_m3a_200hz_trajs.npz"
        keep_sc_idx = np.repeat(np.arange(len(active_scenarios), dtype=np.int32), reps)
        np.savez_compressed(
            npz_path,
            scenario_names=np.array([s["name"] for s in active_scenarios]),
            reps=np.array([reps], dtype=np.int32),
            full_state_50hz=full_50,
            action_50hz=act_50,
            cmd_50hz=cmd_50,
            sub_fz4_200hz=sub_fz4,
            sub_nw_200hz=sub_nw,
            sub_slip_long_200hz=sub_slip_long,
            sub_slip_lat_200hz=sub_slip_lat,
            sub_air_spin_200hz=sub_air_spin,
            sub_foot_z_200hz=sub_foot_z,
            foot_pos_w_50hz=foot_pos_50,
        )
        l2_npz_path = out_dir / "mjlab_m3a_l2_trajs.npz"
        np.savez_compressed(
            l2_npz_path,
            scenario_names=np.array([s["name"] for s in active_scenarios]),
            keep_sc_idx=keep_sc_idx,
            full_state=full_50,
            action=act_50,
            sim_ctx=sim_ctx_50,
        )

        # Fixed-wheel-index motion quality & drift summary (zero extra env steps!)
        motion_sum = _compute_m3a_drift_and_motion_summary(
            scenarios=active_scenarios,
            reps=reps,
            full_50=full_50,
            act_50=act_50,
            cmd_50=cmd_50,
            sub_fz4=sub_fz4,
            sub_nw=sub_nw,
            sub_slip_long=sub_slip_long,
            sub_slip_lat=sub_slip_lat,
            sub_air_spin=sub_air_spin,
            sub_foot_z=sub_foot_z,
            foot_pos_50=foot_pos_50,
            rep=rep,
            fk_mod=fk_mod,
            soft_lim=soft_lim,
            rcfg=rcfg,
            action_limits=(lo_a.to(device), hi_a.to(device)),
        )
        motion_sum["sensor_trust_passed"] = bool(trust.passed)
        motion_sum["video_status"] = vid_status
        motion_sum["videos"] = vid_paths
        motion_sum["num_keyframes"] = len(keyframe_paths)
        motion_sum["keyframe_paths"] = keyframe_paths
        _atomic_json(out_dir / "mjlab_m3a_eval_summary.json", motion_sum)
        save_ledger_fn()

        # --- Stage 2b: L2 WM self-rollout (0 extra real env steps!) ---
        l2_sum: dict[str, Any] = {"status": "NOT_RUN"}
        try:
            l2_sum = run_l2_wm_self_rollout(stack, l2_npz_path, out_dir, device=device)
            l2_sum["status"] = "COMPLETED"
        except Exception as exc:
            l2_sum = {"status": f"ERROR:{type(exc).__name__}:{exc}"}
        _atomic_json(out_dir / "l2_wm_self_rollout_summary.json", l2_sum)

        # --- Stage 3: M2-verified 3-track multi-scale L3 ---
        l3_report: dict[str, Any] = {
            "schema": "d1-sm-native-5d-m3a-l3-v2",
            "status": "NOT_RUN",
            "horizons": list(horizons),
            "eps_scales": [eps_key(e) for e in eps_scales],
            "restore_checks": {},
            "track_a_off_policy": {},
            "track_b1_on_policy_open_loop": {},
            "track_b2_on_policy_closed_loop": {},
        }
        reg_names_cfg = l3_regimes if l3_regimes is not None else REGIME_NAMES
        reg_sc_names = [nm for nm in reg_names_cfg if nm in {s["name"] for s in active_scenarios}]
        n_reg = len(reg_sc_names)
        n_needed = n_reg * 32
        restore_ok = False
        obs_rep_ok = False
        onpol_rep: dict[str, torch.Tensor] | None = None
        fs0_reg = pa0_reg = cm0_reg = sc0_reg = None

        def _restore_from(snap: dict[str, torch.Tensor]) -> None:
            unwrapped.sim.data.qpos.copy_(snap["qpos"])
            unwrapped.sim.data.qvel.copy_(snap["qvel"])
            unwrapped.sim.data.ctrl.copy_(snap["ctrl"])
            if "act" in snap and hasattr(unwrapped.sim.data, "act") and unwrapped.sim.data.act is not None and unwrapped.sim.data.act.numel() > 0:
                unwrapped.sim.data.act.copy_(snap["act"])
            act_mgr._action.copy_(snap["action"])
            act_mgr._prev_action.copy_(snap["prev_action"])
            act_mgr._prev_prev_action.copy_(snap["prev_prev_action"])
            unwrapped.episode_length_buf.copy_(snap["episode_length_buf"])
            cmd_term.time_left.fill_(1e9)
            cmd_term._command.copy_(snap["cmd"])
            if hasattr(cmd_term, "_target_cmd"):
                cmd_term._target_cmd.copy_(snap["cmd"])
            unwrapped.sim.forward()
            unwrapped.scene.update(dt=0.0)
            # CRITICAL (mjlab 1.6.0): observation_manager.compute() defaults to update_history=False
            # and returns stale cached obs; force recompute so env.get_observations() reflects restored state!
            unwrapped.obs_buf = unwrapped.observation_manager.compute(update_history=True)

        def _capture_live_dict() -> dict[str, torch.Tensor]:
            return {
                "qpos": unwrapped.sim.data.qpos.clone(),
                "qvel": unwrapped.sim.data.qvel.clone(),
                "ctrl": unwrapped.sim.data.ctrl.clone(),
                "action": act_mgr._action.clone(),
                "prev_action": act_mgr._prev_action.clone(),
                "prev_prev_action": act_mgr._prev_prev_action.clone(),
                "cmd": cmd_term._command.clone(),
            }

        def _rollout_l3_fd(
            *,
            rep_state: dict[str, torch.Tensor],
            H: int,
            eps: float,
            closed_loop: bool,
            open_loop_seq: torch.Tensor | None,
            u0_base_reg: torch.Tensor,
        ) -> dict[str, Any]:
            _restore_from(rep_state)
            u0_pos = (u0_base_reg + eps).clamp(lo_a.to(device), hi_a.to(device))
            u0_neg = (u0_base_reg - eps).clamp(lo_a.to(device), hi_a.to(device))
            u0_all = torch.zeros((num_envs, 16), device=device, dtype=torch.float32)
            for ri in range(n_reg):
                for j in range(16):
                    u0_all[ri * 32 + 2 * j + 0] = u0_base_reg[ri]
                    u0_all[ri * 32 + 2 * j + 0, j] = u0_pos[ri, j]
                    u0_all[ri * 32 + 2 * j + 1] = u0_base_reg[ri]
                    u0_all[ri * 32 + 2 * j + 1, j] = u0_neg[ri, j]
            ret = torch.zeros(n_needed, device=device, dtype=torch.float32)
            pa = rep_state["action"][:n_needed].clone()
            rs_final = None
            for t in range(H):
                if t == 0:
                    u_t = u0_all
                elif closed_loop:
                    obs_t = env.get_observations()
                    td_t = TensorDict({"history": obs_t["actor"].unsqueeze(1), "goal_velocity": rep_state["cmd"]}, batch_size=[num_envs], device=device)
                    with torch.no_grad():
                        u_t = actor(td_t).clamp(lo_a.to(device), hi_a.to(device))
                elif open_loop_seq is not None:
                    u_t = torch.zeros((num_envs, 16), device=device, dtype=torch.float32)
                    u_t[:n_needed] = open_loop_seq[:, t, :].repeat_interleave(32, dim=0)
                else:
                    u_t = torch.zeros((num_envs, 16), device=device, dtype=torch.float32)
                no_t, _, _, _ = env.step(u_t)
                bill_fn(num_envs, "l3_fd_probe_env_steps")
                rs_t = rep.represent(no_t["full_state"][:n_needed])
                rate_t, _ = compute_native_5d_wm_reward(
                    rs_t, u_t[:n_needed], pa, rep_state["cmd"][:n_needed], soft_lim, rcfg, fk_mod, lat_scrub_scale=1.0
                )
                ret = ret + (0.99 ** t) * (rate_t * STEP_DT)
                pa = u_t[:n_needed].clone()
                if t == H - 1:
                    rs_final = rs_t
            assert rs_final is not None
            return _build_l3_fd_entry(
                ret_p=ret,
                rs_h_key4=rs_final[:, list(STATE_JAC_KEY_COLS)],
                u0_reg=u0_base_reg,
                u_pos_reg=u0_pos,
                u_neg_reg=u0_neg,
                eps=eps,
                n_reg=n_reg,
            )

        if run_l3 and num_envs >= n_needed and n_reg > 0 and onpolicy_snaps:
            # Verify budget headroom for L3 before running
            est_l3 = num_envs * (1 + max(horizons) + len(horizons) * (2 * len(eps_scales) + 1) * int(np.mean(horizons)))
            if remaining_steps_fn() < num_envs * (max(horizons) + 2):
                l3_report["status"] = f"NOT_RUN_INSUFFICIENT_BUDGET(rem={remaining_steps_fn()},est={est_l3})"
            else:
                _restore_from(onpolicy_snaps)
                snap_keys = ("qpos", "qvel", "ctrl", "action", "prev_action", "prev_prev_action", "cmd")
                restore_chk = verify_full_state_restore_parity(
                    {k: onpolicy_snaps[k] for k in snap_keys if k in onpolicy_snaps},
                    _capture_live_dict(),
                    tol=1e-4,
                )
                restore_ok = bool(restore_chk["passed"])
                l3_report["restore_checks"]["on_policy_full_state"] = restore_chk
                src_ids = torch.tensor([sc_name_to_idx[nm] * reps for nm in reg_sc_names], device=device, dtype=torch.long)
                onpol_rep = replicate_branch_states_with_origins(
                    qpos=onpolicy_snaps["qpos"], qvel=onpolicy_snaps["qvel"], ctrl=onpolicy_snaps["ctrl"],
                    action=onpolicy_snaps["action"], prev_action=onpolicy_snaps["prev_action"],
                    prev_prev_action=onpolicy_snaps["prev_prev_action"], cmd=onpolicy_snaps["cmd"],
                    episode_length_buf=onpolicy_snaps["episode_length_buf"],
                    act=onpolicy_snaps.get("act"), src_ids=src_ids, origins=origins, repeats=32,
                )
                fs0_reg = onpolicy_snaps["full_state"][src_ids].clone()
                pa0_reg = onpolicy_snaps["action"][src_ids].clone()
                cm0_reg = onpolicy_snaps["cmd"][src_ids].clone()
                sc0_reg = onpolicy_snaps["sim_ctx"][src_ids].clone()
                ao0_reg = onpolicy_snaps["actor_obs"][src_ids].clone()

                _restore_from(onpol_rep)
                obs_chk = env.get_observations()
                fs_rep_err = float((obs_chk["full_state"][:n_needed] - fs0_reg.repeat_interleave(32, dim=0)).abs().max().item())
                ao_rep_err = float((obs_chk["actor"][:n_needed] - ao0_reg.repeat_interleave(32, dim=0)).abs().max().item())
                fs_pm_err = float((obs_chk["full_state"][0:n_needed:2] - obs_chk["full_state"][1:n_needed:2]).abs().max().item())
                ao_pm_err = float((obs_chk["actor"][0:n_needed:2] - obs_chk["actor"][1:n_needed:2]).abs().max().item())
                obs_rep_ok = max(fs_rep_err, ao_rep_err, fs_pm_err, ao_pm_err) <= 1e-4
                l3_report["restore_checks"]["obs_replication_parity"] = {
                    "passed": obs_rep_ok,
                    "full_state_vs_src_max_abs_err": fs_rep_err,
                    "actor_obs_vs_src_max_abs_err": ao_rep_err,
                    "plus_minus_full_state_err": fs_pm_err,
                    "plus_minus_actor_obs_err": ao_pm_err,
                }
                if restore_ok and obs_rep_ok:
                    H_max = max(horizons)
                    _restore_from(onpol_rep)
                    open_seq = torch.zeros((n_reg, H_max, 16), device=device, dtype=torch.float32)
                    for t in range(H_max):
                        obs_t = env.get_observations()
                        td_t = TensorDict({"history": obs_t["actor"].unsqueeze(1), "goal_velocity": onpol_rep["cmd"]}, batch_size=[num_envs], device=device)
                        with torch.no_grad():
                            u_t = actor(td_t).clamp(lo_a.to(device), hi_a.to(device))
                        open_seq[:, t, :] = u_t[0:n_needed:32].clone()
                        env.step(u_t)
                        bill_fn(num_envs, "l3_fd_probe_env_steps")
                    u0_onpol_reg = open_seq[:, 0, :].clone()

                    for H in horizons:
                        if remaining_steps_fn() < num_envs * H * (2 * len(eps_scales) + 1):
                            break
                        fd_b1, fd_b2 = {}, {}
                        for eps in eps_scales:
                            fd_b1[eps_key(eps)] = _rollout_l3_fd(rep_state=onpol_rep, H=H, eps=eps, closed_loop=False, open_loop_seq=open_seq, u0_base_reg=u0_onpol_reg)
                            fd_b2[eps_key(eps)] = _rollout_l3_fd(rep_state=onpol_rep, H=H, eps=eps, closed_loop=True, open_loop_seq=None, u0_base_reg=u0_onpol_reg)
                        wm_b1 = compute_wm_action_and_state_jacobians(
                            dynamics=dynamics, representation=rep, actor=actor,
                            init_full_state=fs0_reg, init_prev_action=pa0_reg, init_cmd=cm0_reg, init_sim_ctx=sc0_reg,
                            open_loop_actions=open_seq[:, :H, :], soft_limits=soft_lim, reward_cfg=rcfg, fk_mod=fk_mod,
                            action_limits=(lo_a.to(device), hi_a.to(device)), horizon=H, closed_loop=False, a0_applied=u0_onpol_reg,
                        )
                        wm_b2 = compute_wm_action_and_state_jacobians(
                            dynamics=dynamics, representation=rep, actor=actor,
                            init_full_state=fs0_reg, init_prev_action=pa0_reg, init_cmd=cm0_reg, init_sim_ctx=sc0_reg,
                            open_loop_actions=None, soft_limits=soft_lim, reward_cfg=rcfg, fk_mod=fk_mod,
                            action_limits=(lo_a.to(device), hi_a.to(device)), horizon=H, closed_loop=True, a0_applied=u0_onpol_reg,
                        )
                        l3_report["track_b1_on_policy_open_loop"][f"H{H}"] = aggregate_l3_horizon_result(wm_reward_grad=wm_b1["reward_grad_a0"], wm_state_jac_key4=wm_b1["state_jac_key4"], fd_by_eps=fd_b1)
                        l3_report["track_b2_on_policy_closed_loop"][f"H{H}"] = aggregate_l3_horizon_result(wm_reward_grad=wm_b2["reward_grad_a0"], wm_state_jac_key4=wm_b2["state_jac_key4"], fd_by_eps=fd_b2)
                        _touch_hb(hb_path)

                    # Track A (off-policy zero-action impulse baseline, eps=0.05)
                    env.reset()
                    off_cmd_all = torch.zeros((num_envs, 5), device=device, dtype=torch.float32)
                    off_cmd_all[:, 3] = 0.35
                    off_src = torch.arange(0, n_needed, 32, device=device, dtype=torch.long)
                    for ri, nm in enumerate(reg_sc_names):
                        off_cmd_all[off_src[ri]] = cmd_sched[snap_step, sc_name_to_idx[nm] * reps]
                    off_snap = replicate_branch_states_with_origins(
                        qpos=unwrapped.sim.data.qpos, qvel=unwrapped.sim.data.qvel, ctrl=unwrapped.sim.data.ctrl,
                        action=act_mgr._action, prev_action=act_mgr._prev_action,
                        prev_prev_action=act_mgr._prev_prev_action, cmd=off_cmd_all,
                        episode_length_buf=unwrapped.episode_length_buf,
                        act=unwrapped.sim.data.act if (hasattr(unwrapped.sim.data, "act") and unwrapped.sim.data.act is not None and unwrapped.sim.data.act.numel() > 0) else None,
                        src_ids=off_src, origins=origins, repeats=32,
                    )
                    _restore_from(off_snap)
                    off_chk = env.get_observations()
                    off_pm_err = float((off_chk["full_state"][0:n_needed:2] - off_chk["full_state"][1:n_needed:2]).abs().max().item())
                    l3_report["restore_checks"]["off_policy_plus_minus_obs_err"] = off_pm_err
                    if off_pm_err <= 1e-4:
                        off_fs0 = off_chk["full_state"][off_src].clone()
                        off_pa0 = off_snap["action"][off_src].clone()
                        off_cm0 = off_snap["cmd"][off_src].clone()
                        off_sc0 = sim_ctx.read(unwrapped)[off_src].clone()
                        u0_zero = torch.zeros((n_reg, 16), device=device, dtype=torch.float32)
                        for H in horizons:
                            if remaining_steps_fn() < num_envs * H:
                                break
                            fd_a = {eps_key(0.05): _rollout_l3_fd(rep_state=off_snap, H=H, eps=0.05, closed_loop=False, open_loop_seq=None, u0_base_reg=u0_zero)}
                            wm_a = compute_wm_action_and_state_jacobians(
                                dynamics=dynamics, representation=rep, actor=None,
                                init_full_state=off_fs0, init_prev_action=off_pa0, init_cmd=off_cm0, init_sim_ctx=off_sc0,
                                open_loop_actions=None, soft_limits=soft_lim, reward_cfg=rcfg, fk_mod=fk_mod,
                                action_limits=(lo_a.to(device), hi_a.to(device)), horizon=H, closed_loop=False, a0_applied=u0_zero,
                            )
                            l3_report["track_a_off_policy"][f"H{H}"] = aggregate_l3_horizon_result(wm_reward_grad=wm_a["reward_grad_a0"], wm_state_jac_key4=wm_a["state_jac_key4"], fd_by_eps=fd_a)
                            _touch_hb(hb_path)
                    l3_report["status"] = "COMPLETED" if l3_report["track_b2_on_policy_closed_loop"] else "PARTIAL"
        _atomic_json(out_dir / "l3_m3a_multiscale_report.json", l3_report)
        save_ledger_fn()

        # --- Stage 4: Conditional L4 temporary parameter perturbation transfer (0 formal updates!) ---
        l4_needed = 7 * 12 * num_envs
        if not run_l4:
            l4_report: dict[str, Any] = {"status": "NOT_RUN_DISABLED", "formal_actor_updates": 0, "l4_probe_param_steps": 0}
        elif not (restore_ok and obs_rep_ok and onpol_rep is not None and fs0_reg is not None):
            l4_report = {"status": "NOT_RUN_RESTORE_OR_OBS_PARITY_FAILED", "formal_actor_updates": 0, "l4_probe_param_steps": 0}
        elif remaining_steps_fn() < l4_needed:
            l4_report = {"status": f"NOT_RUN_INSUFFICIENT_BUDGET(rem={remaining_steps_fn()},needed={l4_needed})", "formal_actor_updates": 0, "l4_probe_param_steps": 0}
        else:
            for p in actor.parameters():
                p.requires_grad_(True)
            try:
                td_start = TensorDict({"state": fs0_reg, "prev_action": pa0_reg, "command": cm0_reg, "sim_ctx": sc0_reg}, batch_size=[n_reg], device=device)
                grad_wm_dict, wm_gnorm = compute_actor_param_directional_grad_wm(wm_env=wm_env, actor=actor, start_batch=td_start, horizon=12, gamma=0.99)
            finally:
                for p in actor.parameters():
                    p.requires_grad_(False)
                actor.zero_grad(set_to_none=True)

            def _eval_l4_real_h12(act_m: torch.nn.Module) -> float:
                assert onpol_rep is not None
                _restore_from(onpol_rep)
                ret = torch.zeros(n_needed, device=device, dtype=torch.float32)
                pa = onpol_rep["action"][:n_needed].clone()
                for t in range(12):
                    obs_t = env.get_observations()
                    td_t = TensorDict({"history": obs_t["actor"].unsqueeze(1), "goal_velocity": onpol_rep["cmd"]}, batch_size=[num_envs], device=device)
                    with torch.no_grad():
                        u_t = act_m(td_t).clamp(lo_a.to(device), hi_a.to(device))
                    no_t, _, _, _ = env.step(u_t)
                    bill_fn(num_envs, "l4_probe_env_steps")
                    rs_t = rep.represent(no_t["full_state"][:n_needed])
                    rate_t, _ = compute_native_5d_wm_reward(
                        rs_t, u_t[:n_needed], pa, onpol_rep["cmd"][:n_needed], soft_lim, rcfg, fk_mod, lat_scrub_scale=1.0
                    )
                    ret = ret + (0.99 ** t) * (rate_t * STEP_DT)
                    pa = u_t[:n_needed].clone()
                return float(ret.mean().item())

            l4_report = run_l4_temporary_perturbation_probe(actor=actor, grad_wm_dict=grad_wm_dict, eval_return_fn=_eval_l4_real_h12, alphas=(1e-4, 3e-4), seed=2026)
            l4_report["wm_actor_grad_norm"] = wm_gnorm
            for ak in l4_report.get("by_alpha", {}):
                l4_report["by_alpha"][ak]["wm_predicted_delta_ret"] = float(ak) * wm_gnorm
            if l4_param_charge_fn is not None:
                l4_param_charge_fn(int(l4_report.get("l4_probe_param_steps", 0)))
        _atomic_json(out_dir / "l4_m3a_transfer_report.json", l4_report)
        save_ledger_fn()

        return {
            "schema": "d1-sm-native-5d-m3a-diag-summary-v1",
            "status": "COMPLETED",
            "sensor_trust_passed": bool(trust.passed),
            "video_status": vid_status,
            "videos": vid_paths,
            "num_keyframes": len(keyframe_paths),
            "traj_npz": str(npz_path),
            "l2_status": l2_sum.get("status", "UNKNOWN"),
            "l3_status": l3_report.get("status", "UNKNOWN"),
            "l4_status": l4_report.get("status", "UNKNOWN"),
            "wall_s": round(time.monotonic() - t0, 3),
        }
    finally:
        if renderer is not None:
            try:
                renderer.close()
            except Exception:
                pass
        save_ledger_fn()
        try:
            base_env.close()
        except Exception:
            pass
