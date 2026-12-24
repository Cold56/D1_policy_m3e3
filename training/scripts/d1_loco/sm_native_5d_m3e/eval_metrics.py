"""Standalone same-protocol rollout metrics for pure-BASE 62 s holds and motion scenarios.

Extracted verbatim (pure NumPy) from the frozen M3E-3 evaluation protocol:
closed-loop fixed-reference drift, virtual EE error, dynamic Fz/torque metrics
and independent >320 N event counting. Auxiliary stationkeeping controllers are
intentionally excluded from the public reproduction package.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from scripts.d1_loco.sm_native_5d.interface import (
    STEP_DT,
    W0_WHEEL_EFFORT_LIMIT,
)


def _slew(cur: float, target: float, max_rate: float, dt: float) -> float:
    dmax = max(0.0, float(max_rate) * float(dt))
    delta = float(target) - float(cur)
    if delta > dmax:
        return float(cur) + dmax
    if delta < -dmax:
        return float(cur) - dmax
    return float(target)


M3D_HOLD_SCENARIOS: tuple[tuple[str, float, float], ...] = (
    ("stand", 0.35, 0.0),
    ("height_lo", 0.29, 0.0),
    ("height_hi", 0.43, 0.0),
    ("pitch_pos_10deg", 0.40, 0.174533),
    ("pitch_neg_10deg", 0.40, -0.174533),
)


def _quat_to_R_wb_np(q_wxyz: np.ndarray) -> np.ndarray:
    qn = q_wxyz / np.maximum(np.linalg.norm(q_wxyz, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    R = np.empty(q_wxyz.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[..., 0, 1] = 2.0 * (x * y - w * z)
    R[..., 0, 2] = 2.0 * (x * z + w * y)
    R[..., 1, 0] = 2.0 * (x * y + w * z)
    R[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[..., 1, 2] = 2.0 * (y * z - w * x)
    R[..., 2, 0] = 2.0 * (x * z - w * y)
    R[..., 2, 1] = 2.0 * (y * z + w * x)
    R[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def _count_merged_gt320_events(step_fz_max: np.ndarray, thresh_n: float = 320.0, merge_gap_steps: int = 3) -> int:
    """Count independent >320 N events merging spikes separated by <60 ms (3 steps @ 50 Hz)."""
    hits = np.where(step_fz_max > thresh_n)[0]
    if len(hits) == 0:
        return 0
    events = 1
    for i in range(1, len(hits)):
        if (hits[i] - hits[i - 1]) >= merge_gap_steps:
            events += 1
    return int(events)


def evaluate_m3d_rollout(
    *,
    is_hold: bool,
    scenario_name: str,
    arm_name: str,
    pos_w: np.ndarray,
    quat_w: np.ndarray,
    vel_b: np.ndarray,
    wz_b: np.ndarray,
    tilt_deg_4: np.ndarray,
    step_fz_max_4: np.ndarray,
    step_nw_max: np.ndarray,
    step_tau_w_abs_max: np.ndarray,
    step_tau_w_jump_max: np.ndarray,
    step_gt320_substeps: np.ndarray,
    user_cmd: np.ndarray,
    z_lift_max_mm: float = 0.0,
    reanchor_count: int = 0,
    t_ref_step: int = 100,
    t_release_step: int | None = None,
) -> dict[str, Any]:
    """Compute exact closed-loop fixed-reference drift, 30s/60s virtual EE error, and safety gates."""
    T = pos_w.shape[0]
    R_wb = _quat_to_R_wb_np(quat_w)
    yaw_u = np.unwrap(np.arctan2(R_wb[:, 1, 0], R_wb[:, 0, 0]))
    fz_step_max = np.max(step_fz_max_4, axis=-1)
    # Full dynamic max after initial drop (t > 2 steps = 40 ms)
    fz_dyn_max = float(np.max(fz_step_max[2:])) if T > 2 else float(np.max(fz_step_max))
    fz_init_max = float(np.max(fz_step_max[:3])) if T >= 3 else float(np.max(fz_step_max))
    nw_max = float(np.max(step_nw_max))
    tau_w_max = float(np.max(step_tau_w_abs_max))
    gt320_sub_cnt = int(np.sum(step_gt320_substeps))
    gt320_ev_cnt = _count_merged_gt320_events(fz_step_max[2:] if T > 2 else fz_step_max)

    gr_mask = step_fz_max_4 > 5.0
    tilt_p95 = float(np.percentile(tilt_deg_4[2:][gr_mask[2:]], 95)) if np.any(gr_mask[2:]) else 0.0

    out: dict[str, Any] = {
        "scenario": scenario_name,
        "arm": arm_name,
        "is_hold": is_hold,
        "duration_s": round(T * STEP_DT, 2),
        "reanchor_count": int(reanchor_count),
        "fz_max_n": round(float(np.max(fz_step_max)), 1),
        "fz_init_max_n": round(fz_init_max, 1),
        "fz_dyn_max_n": round(fz_dyn_max, 1),
        "gt320_events_dyn": gt320_ev_cnt,
        "gt320_substeps_all": gt320_sub_cnt,
        "nonwheel_max_n": round(nw_max, 2),
        "tau_w_abs_max_nm": round(tau_w_max, 3),
        "tau_w_within_12nm": bool(tau_w_max <= W0_WHEEL_EFFORT_LIMIT + 0.15),
        "gr_tilt_p95_deg": round(tilt_p95, 2),
        "z_lift_max_mm": round(float(z_lift_max_mm), 1),
    }

    if is_hold:
        # FIXED WORLD REFERENCE (never re-anchored!)
        t_r = min(t_ref_step, max(0, T - 1))
        def _win_stats(t_end: int) -> dict[str, Any]:
            te = min(t_end, T - 1)
            d_xy = pos_w[te, :2] - pos_w[t_r, :2]
            d_xy_span = np.linalg.norm(pos_w[t_r : te + 1, :2] - pos_w[t_r : t_r + 1, :2], axis=-1)
            cy0, sy0 = math.cos(float(yaw_u[t_r])), math.sin(float(yaw_u[t_r]))
            dx_b = cy0 * d_xy[0] + sy0 * d_xy[1]
            dy_b = -sy0 * d_xy[0] + cy0 * d_xy[1]
            # Exact closed-loop 6D virtual EE drift (ZERO linear extrapolation!)
            ee_res = {}
            for arm_l, lbl in ((0.3, "0p3m"), (0.5, "0p5m")):
                p_b = np.array([arm_l, 0.0, 0.15], dtype=np.float64)
                p_ee = pos_w[t_r : te + 1] + np.einsum("tij,j->ti", R_wb[t_r : te + 1], p_b)
                dp_ee = p_ee - p_ee[0:1]
                dp_base = pos_w[t_r : te + 1] - pos_w[t_r : t_r + 1]
                dR_arm = np.einsum("tij,j->ti", R_wb[t_r : te + 1] - R_wb[t_r : t_r + 1], p_b)
                ee_res[lbl] = {
                    "end_mm": round(float(np.linalg.norm(dp_ee[-1]) * 1000.0), 2),
                    "max_mm": round(float(np.max(np.linalg.norm(dp_ee, axis=-1)) * 1000.0), 2),
                    "trans_end_mm": round(float(np.linalg.norm(dp_base[-1]) * 1000.0), 2),
                    "rot_end_mm": round(float(np.linalg.norm(dR_arm[-1]) * 1000.0), 2),
                }
            v_ss = float(np.mean(np.sqrt(vel_b[max(t_r, te - 250) : te + 1, 0] ** 2 + vel_b[max(t_r, te - 250) : te + 1, 1] ** 2)))
            return {
                "dx_body_end_mm": round(float(dx_b * 1000.0), 2),
                "dy_body_uncomp_end_mm": round(float(dy_b * 1000.0), 2),
                "dy_body_max_mm": round(float(np.max(np.abs(-sy0 * (pos_w[t_r : te + 1, 0] - pos_w[t_r, 0]) + cy0 * (pos_w[t_r : te + 1, 1] - pos_w[t_r, 1]))) * 1000.0), 2),
                "dxy_end_mm": round(float(np.linalg.norm(d_xy) * 1000.0), 2),
                "dxy_max_mm": round(float(np.max(d_xy_span) * 1000.0), 2),
                "dyaw_end_deg": round(float(math.degrees(yaw_u[te] - yaw_u[t_r])), 3),
                "dyaw_max_abs_deg": round(float(np.max(np.abs(np.degrees(yaw_u[t_r : te + 1] - yaw_u[t_r])))), 3),
                "v_ss_mag_m_s": round(v_ss, 5),
                "virtual_ee_closed_loop": ee_res,
            }

        out["hold_ref_step"] = t_r
        out["hold_30s"] = _win_stats(min(T - 1, t_r + 1500))
        out["hold_60s"] = _win_stats(T - 1)
        out["disp_from_spawn_end_mm"] = round(float(np.linalg.norm(pos_w[-1, :2] - pos_w[0, :2]) * 1000.0), 2)
    else:
        # Motion preservation, brake-release transient, and post-stop braking
        act_slice = slice(100, 195) if scenario_name not in ("stop_go_vx", "stop_go_vy", "reversal_vy") else slice(75, 135)
        out["vx_act_mean"] = round(float(np.mean(vel_b[act_slice, 0])), 4)
        out["vy_act_mean"] = round(float(np.mean(vel_b[act_slice, 1])), 4)
        out["wz_act_mean"] = round(float(np.mean(wz_b[act_slice])), 4)
        if t_release_step is not None and t_release_step < T - 25:
            rel_sl = slice(t_release_step, min(T, t_release_step + 25))
            out["release_peak_fz_n"] = round(float(np.max(fz_step_max[rel_sl])), 1)
            out["release_tau_w_jump_max_nm"] = round(float(np.max(step_tau_w_jump_max[rel_sl])), 3)
            # Response time to 50% commanded speed magnitude
            cmd_ref = user_cmd[min(T - 1, t_release_step + 10)]
            if abs(cmd_ref[0]) > 0.1:
                sig, tgt = np.abs(vel_b[t_release_step:, 0]), 0.5 * abs(cmd_ref[0])
            elif abs(cmd_ref[1]) > 0.1:
                sig, tgt = np.abs(vel_b[t_release_step:, 1]), 0.5 * abs(cmd_ref[1])
            elif abs(cmd_ref[2]) > 0.1:
                sig, tgt = np.abs(wz_b[t_release_step:]), 0.5 * abs(cmd_ref[2])
            else:
                sig, tgt = np.zeros(1), 1.0
            hits = np.where(sig >= tgt)[0]
            out["t_resp_50pct_s"] = round(float(hits[0] * STEP_DT), 3) if len(hits) > 0 else None
        # Post-stop braking (last active drop -> end)
        c_mag = np.linalg.norm(user_cmd[:, :2], axis=-1) + np.abs(user_cmd[:, 2]) * 0.2
        active = np.where(c_mag > 0.05)[0]
        if len(active) > 0 and active[-1] < T - 10:
            t_stop = int(active[-1]) + 1
            d_brk = float(np.max(np.linalg.norm(pos_w[t_stop:, :2] - pos_w[t_stop : t_stop + 1, :2], axis=-1)))
            tail_v = float(np.mean(np.sqrt(vel_b[-25:, 0] ** 2 + vel_b[-25:, 1] ** 2)))
            out["d_brake_m"] = round(d_brk, 4)
            out["v_tail_m_s"] = round(tail_v, 4)
            out["brake_peak_fz_n"] = round(float(np.max(fz_step_max[t_stop:])), 1)
    return out



def _slew_cmd_schedule(
    raw_sched: np.ndarray,
    *,
    h_init: float = 0.35,
    h_rate: float = 0.04,
    p_rate: float = 0.16,
    dt: float = STEP_DT,
) -> np.ndarray:
    """Apply exact single-gated pitch & height slew matching M3C-v1 command spec."""
    out = np.asarray(raw_sched, dtype=np.float32).copy()
    h_cur = float(h_init)
    p_cur = 0.0
    for t in range(out.shape[0]):
        h_cur = _slew(h_cur, float(out[t, 3]), h_rate, dt)
        h_cur = float(np.clip(h_cur, 0.28, 0.45))
        gate = min(1.0, max(0.0, (h_cur - 0.30) / 0.10))
        p_tgt = float(np.clip(float(out[t, 4]), -0.21, 0.21)) * gate
        p_cur = _slew(p_cur, p_tgt, p_rate, dt)
        p_cur = float(np.clip(p_cur, -0.21 * gate, 0.21 * gate))
        out[t, 3] = h_cur
        out[t, 4] = p_cur
    return out


HOLD_SCENARIOS: tuple[tuple[str, float, float], ...] = M3D_HOLD_SCENARIOS
HOLD_STEPS: int = 3100


def build_hold_schedules(t_hold: int = HOLD_STEPS) -> list[dict[str, Any]]:
    """Build the exact 5 x 62 s pure-BASE hold command schedules (padded to t_hold)."""
    t_base = 3000
    out: list[dict[str, Any]] = []
    for name, h_val, p_val in HOLD_SCENARIOS:
        raw = np.zeros((t_base, 5), dtype=np.float32)
        raw[:, 3] = float(h_val)
        raw[:, 4] = float(p_val)
        sched = _slew_cmd_schedule(raw, h_init=0.35)
        if sched.shape[0] < t_hold:
            sched = np.concatenate([sched, np.repeat(sched[-1:], t_hold - sched.shape[0], axis=0)], axis=0)
        else:
            sched = sched[:t_hold]
        out.append({"name": name, "family": "hold", "cmd_sched": sched, "t_release": None})
    return out
