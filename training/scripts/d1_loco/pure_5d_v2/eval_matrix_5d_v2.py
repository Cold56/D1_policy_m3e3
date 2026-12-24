"""Trimmed standalone Pure-5D v2 phase-separated evaluator (pure NumPy).

Extracted from the frozen M3E-3 same-protocol evaluation matrix; contains the
exact full-trajectory safety gates, proportional tracking gates, 200 Hz contact
support statistics and multi-env summarizer for the public 26-scenario protocol.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from scripts.d1_loco.pure_5d_p0.eval_matrix_5d import (
    CURRICULUM_VAL_ROLE,
    _max_consecutive_true,
    _stl_limit_deg_np,
    build_curriculum_val_suite_for_stage,
    build_scenario_cmd_schedule,
    compute_desired_yaw_schedule,
    project_world_to_desired_frame,
    wheel_tilt_deg_from_quat_wxyz,
    wrap_pi_np,
)


NOT_SAVED = "NOT_SAVED_IN_NPZ"


def build_curriculum_val_suite_v2(stage_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Build internal in-range validation suite (strictly `CURRICULUM_INTERNAL_VAL_ONLY`)."""
    cases = build_curriculum_val_suite_for_stage(stage_cfg)
    for c in cases:
        c["suite_role"] = CURRICULUM_VAL_ROLE
    return cases


def _body_frame_xy_diff(base_xy_w: np.ndarray, fc_xy_w: np.ndarray, yaw_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    diff = base_xy_w - fc_xy_w
    c = np.cos(yaw_rad)
    s = np.sin(yaw_rad)
    dx_b = c * diff[:, 0] + s * diff[:, 1]
    dy_b = -s * diff[:, 0] + c * diff[:, 1]
    return dx_b, dy_b


def _eval_vx_prop(vx_b, vy_b, wz_b, bxy_d, fxy_d, s: int, e: int, vx_c: float, dt: float, check_bleed: bool = True) -> dict[str, bool]:
    sgn = 1.0 if vx_c >= 0.0 else -1.0
    dur_s = max(dt, (e - s - 1) * dt)
    vx_ss = float(np.mean(vx_b[s:e]))
    dx_b = float(bxy_d[e - 1, 0] - bxy_d[s, 0]) * sgn
    dx_f = float(fxy_d[e - 1, 0] - fxy_d[s, 0]) * sgn
    out = {
        "vx_signed_ratio_ge_0p80": bool((vx_ss * sgn) >= 0.80 * abs(vx_c)),
        "dx_base_signed_ok": bool(dx_b >= 0.50 * abs(vx_c) * dur_s),
        "dx_fc_signed_ok": bool(dx_f >= 0.50 * abs(vx_c) * dur_s),
    }
    if check_bleed:
        bleed_lim = max(0.03, 0.25 * abs(vx_c))
        out["vx_bleed_vy_rms_ok"] = bool(float(np.sqrt(np.mean(vy_b[s:e] ** 2))) <= bleed_lim)
        out["vx_bleed_wz_rms_ok"] = bool(float(np.sqrt(np.mean(wz_b[s:e] ** 2))) <= 0.12)
    return out


def _eval_vy_prop(
    vx_b,
    vy_b,
    wz_b,
    bxy_d,
    fxy_d,
    lean_body,
    yaw_err_des_deg,
    s: int,
    e: int,
    vy_c: float,
    dt: float,
    *,
    check_bleed: bool = True,
    lean_cap_m: float = 0.040,
) -> dict[str, bool]:
    sgn = 1.0 if vy_c >= 0.0 else -1.0
    dur_s = max(dt, (e - s - 1) * dt)
    vy_ss = float(np.mean(vy_b[s:e]))
    dy_b = float(bxy_d[e - 1, 1] - bxy_d[s, 1])
    dy_f = float(fxy_d[e - 1, 1] - fxy_d[s, 1])
    v_fc = (dy_f * sgn) / dur_s
    path_y = float(np.sum(np.abs(np.diff(bxy_d[s:e, 1]))))
    net_over_path = abs(dy_b) / max(path_y, 1e-6)
    win = max(1, int(round(1.0 / dt)))
    w_fc = [float((fxy_d[k + win, 1] - fxy_d[k, 1]) * sgn) for k in range(s, max(s, e - win), win)]
    min_1s_fc = min(w_fc) if w_fc else dy_f * sgn
    lean_body_p95 = float(np.percentile(lean_body[s:e], 95))
    out = {
        "vy_ss_signed_ok": bool((vy_ss * sgn) >= 0.60 * abs(vy_c)),
        "v_fc_signed_ok": bool(v_fc >= 0.50 * abs(vy_c)),
        "dy_base_signed_ok": bool((dy_b * sgn) >= 0.45 * abs(vy_c) * dur_s),
        "dy_fc_signed_ok": bool((dy_f * sgn) >= 0.45 * abs(vy_c) * dur_s),
        "min_1s_win_dy_fc_ok": bool(min_1s_fc >= 0.30 * abs(vy_c)),
        "net_over_path_ge_0p40": bool(net_over_path >= 0.40),
        "lean_body_p95_le_0p040m": bool(lean_body_p95 <= float(lean_cap_m)),
        "yaw_err_des_peak_le_8deg": bool(float(np.max(np.abs(yaw_err_des_deg[s:e]))) <= 8.0),
    }
    if check_bleed:
        bleed_lim = max(0.03, 0.25 * abs(vy_c))
        out["vy_bleed_vx_rms_ok"] = bool(float(np.sqrt(np.mean(vx_b[s:e] ** 2))) <= bleed_lim)
        out["vy_bleed_wz_rms_ok"] = bool(float(np.sqrt(np.mean(wz_b[s:e] ** 2))) <= 0.12)
    return out


def _eval_wz_prop(vx_b, vy_b, wz_b, s: int, e: int, wz_c: float, check_bleed: bool = True) -> dict[str, bool]:
    sgn = 1.0 if wz_c >= 0.0 else -1.0
    wz_ss = float(np.mean(wz_b[s:e]))
    out = {"wz_signed_ratio_ge_0p80": bool((wz_ss * sgn) / max(abs(wz_c), 1e-3) >= 0.80)}
    if check_bleed:
        out["wz_bleed_vx_rms_ok"] = bool(float(np.sqrt(np.mean(vx_b[s:e] ** 2))) <= 0.04)
        out["wz_bleed_vy_rms_ok"] = bool(float(np.sqrt(np.mean(vy_b[s:e] ** 2))) <= 0.04)
    return out


def _eval_still_window_v2(
    vx_b, vy_b, wz_b, roll_deg, q_hip, tilt_deg, s: int, e: int
) -> dict[str, bool | str]:
    out: dict[str, bool | str] = {
        "vx_rms_le_0p020": bool(float(np.sqrt(np.mean(vx_b[s:e] ** 2))) <= 0.020),
        "vy_rms_le_0p020": bool(float(np.sqrt(np.mean(vy_b[s:e] ** 2))) <= 0.020),
        "wz_rms_le_0p050": bool(float(np.sqrt(np.mean(wz_b[s:e] ** 2))) <= 0.050),
        "roll_p95_le_2p5deg": bool(float(np.percentile(np.abs(roll_deg[s:e]), 95)) <= 2.5) if roll_deg is not None else NOT_SAVED,
        "tilt_mean_le_5deg": bool(float(np.mean(tilt_deg[s:e])) <= 5.0) if tilt_deg is not None else NOT_SAVED,
    }
    if q_hip is not None:
        lr_m = float(np.mean(np.degrees(np.abs(q_hip[s:e, 0] + q_hip[s:e, 1]) + np.abs(q_hip[s:e, 2] + q_hip[s:e, 3]))))
        out["lr_asym_le_5deg"] = bool(lr_m <= 5.0)
    else:
        out["lr_asym_le_5deg"] = NOT_SAVED
    return out


def _prefix(prefix: str, d: dict[str, bool | str]) -> dict[str, bool | str]:
    return {f"{prefix}:{k}": v for k, v in d.items()}


def evaluate_trajectory_5d_v2(
    traj: dict[str, np.ndarray],
    scenario: dict[str, Any],
    dt: float = 0.02,
    *,
    init_landing_s: float = 0.50,
    brake_grace_s: float = 0.50,
    available_channels_only: bool = False,
) -> dict[str, Any]:
    """Evaluate one trajectory with 4-phase separation, proportional gates & exact 200 Hz contact stats."""
    cmd = np.asarray(scenario["cmd"], dtype=np.float64)
    vx_c, vy_c, wz_c, h_c, p_c = [float(x) for x in cmd]
    fam = str(scenario.get("family", "stand"))

    bxy_w = np.asarray(traj["base_xy_w"], dtype=np.float64)
    fxy_w = np.asarray(traj["fc_xy_w"], dtype=np.float64)
    t_len = int(bxy_w.shape[0])
    cmd_seq = np.asarray(traj["cmd_seq"], dtype=np.float64)
    if cmd_seq.shape != (t_len, 5):
        raise ValueError(f"cmd_seq shape {cmd_seq.shape} != {(t_len, 5)}")

    phase_windows = traj.get("phase_windows")
    if phase_windows is None:
        _, phase_windows = build_scenario_cmd_schedule(scenario, t_len, dt=dt)

    yaw_rad = np.asarray(traj["yaw_rad"], dtype=np.float64)
    vx_b = np.asarray(traj["vx_b"], dtype=np.float64)
    vy_b = np.asarray(traj["vy_b"], dtype=np.float64)
    wz_b = np.asarray(traj["wz_b"], dtype=np.float64)
    h_act = np.asarray(traj["height_m"], dtype=np.float64)
    pitch_rad = np.asarray(traj["pitch_rad"], dtype=np.float64)
    nonwheel_f = np.asarray(traj["nonwheel_max_force_n"], dtype=np.float64)

    h_raw = np.asarray(traj["raw_target_height_m"], dtype=np.float64) if "raw_target_height_m" in traj else cmd_seq[:, 3]
    h_eff = (
        np.asarray(traj["effective_target_height_m"], dtype=np.float64)
        if "effective_target_height_m" in traj
        else cmd_seq[:, 3]
    )
    p_ref = cmd_seq[:, 4]

    if "wheel_fz_min_4" in traj and "wheel_fz_max_4" in traj:
        fz_min_4 = np.asarray(traj["wheel_fz_min_4"], dtype=np.float64)
        fz_max_4 = np.asarray(traj["wheel_fz_max_4"], dtype=np.float64)
    else:
        wfz = np.asarray(traj["wheel_fz_4"], dtype=np.float64)
        fz_min_4 = wfz
        fz_max_4 = wfz
    fz_min_all = np.min(fz_min_4, axis=-1)
    fz_max_all = np.max(fz_max_4, axis=-1)

    has_sub_n4 = "sub_n_loaded_4_200hz" in traj
    has_sub_n = "sub_n_loaded_min_200hz" in traj
    has_sub_z = "sub_zero_support_any_200hz" in traj
    has_sub_wc = "sub_wheel_contact_4x4_200hz" in traj
    has_roll = "roll_deg" in traj
    has_qhip = "q_hip_4" in traj
    has_tilt = ("wheel_tilt_deg" in traj) or ("wheel_quat_wxyz" in traj)
    has_leg_tau = "leg_torque_abs_max_nm" in traj
    has_whl_tau = "wheel_torque_abs_max_nm" in traj

    def _require_or_na(present: bool, key: str) -> None:
        if not present and not available_channels_only:
            raise KeyError(
                f"Trajectory missing required channel {key!r} (pass available_channels_only=True for partial NPZ replay)"
            )

    _require_or_na(has_roll, "roll_deg")
    _require_or_na(has_qhip, "q_hip_4")
    _require_or_na(has_tilt, "wheel_tilt_deg/wheel_quat_wxyz")
    _require_or_na(has_leg_tau, "leg_torque_abs_max_nm")
    _require_or_na(has_whl_tau, "wheel_torque_abs_max_nm")

    roll_deg = np.asarray(traj["roll_deg"], dtype=np.float64) if has_roll else None
    q_hip = np.asarray(traj["q_hip_4"], dtype=np.float64) if has_qhip else None
    if "wheel_tilt_deg" in traj:
        tilt_deg = np.asarray(traj["wheel_tilt_deg"], dtype=np.float64)
    elif "wheel_quat_wxyz" in traj:
        tilt_deg = wheel_tilt_deg_from_quat_wxyz(traj["wheel_quat_wxyz"])
    else:
        tilt_deg = None
    leg_tau = np.asarray(traj["leg_torque_abs_max_nm"], dtype=np.float64) if has_leg_tau else None
    whl_tau = np.asarray(traj["wheel_torque_abs_max_nm"], dtype=np.float64) if has_whl_tau else None
    terminated = bool(traj.get("terminated", False))

    yaw_des, yaw_mid = compute_desired_yaw_schedule(cmd_seq, yaw_rad=yaw_rad, dt=dt)
    bxy_d, fxy_d = project_world_to_desired_frame(bxy_w, fxy_w, yaw_mid)
    yaw_err_des_deg = np.degrees(wrap_pi_np(yaw_rad - yaw_des))
    yaw_change_deg = np.degrees(wrap_pi_np(yaw_rad - yaw_rad[0]))

    _, diff_y_b = _body_frame_xy_diff(bxy_w, fxy_w, yaw_rad)
    lean_body = np.abs(diff_y_b - diff_y_b[0])
    lean_des0 = np.abs((bxy_w[:, 1] - fxy_w[:, 1]) - (bxy_w[0, 1] - fxy_w[0, 1]))

    init_end = min(max(1, int(round(init_landing_s / dt))), max(1, t_len - 1))
    is_static_fam = fam in ("stand", "height", "pitch")

    if fam == "reversal":
        p1, p2 = phase_windows["neg_phase"][0], phase_windows["post_stop"][0]
        s_start = min(init_end, max(0, p1 - 1))
        s_end = p2
        brake_start = p2
        brake_end = min(t_len, brake_start + int(round(brake_grace_s / dt)))
        steady_start = brake_end
        has_stop_tail = t_len > brake_start
    elif fam == "sequential":
        sp_s, sp_e = phase_windows["stop_phase"]
        s_start = min(init_end, max(0, sp_s - 1))
        s_end = sp_s
        brake_start = sp_s
        brake_end = min(sp_e, brake_start + int(round(brake_grace_s / dt)))
        steady_start = brake_end
        has_stop_tail = sp_e > brake_start
    elif is_static_fam:
        s_start = min(max(init_end, int(round(1.0 / dt))), t_len - 1)
        s_end = t_len
        brake_start = t_len
        brake_end = t_len
        steady_start = t_len
        has_stop_tail = False
    else:
        stop_cand = phase_windows.get("post_stop", (int(round(4.0 / dt)), t_len))[0]
        has_stop_tail = (t_len >= stop_cand + 10) and (np.max(np.abs(cmd_seq[stop_cand:, :3])) < 0.01)
        if has_stop_tail:
            s_start = min(int(round(1.0 / dt)), max(0, stop_cand - 1))
            s_end = min(stop_cand, t_len)
            brake_start = s_end
            brake_end = min(t_len, brake_start + int(round(brake_grace_s / dt)))
            steady_start = brake_end
        else:
            s_start = min(int(round(1.0 / dt)), t_len - 1)
            s_end = t_len
            brake_start = t_len
            brake_end = t_len
            steady_start = t_len

    # ---- 1. FULL-TRAJECTORY HARD SAFETY [0, T] (ZERO RELAXATION) ----
    full_safety: dict[str, bool | str] = {
        "no_fall": not terminated,
        "nonwheel_max_force_le_1N": bool(float(np.max(nonwheel_f)) <= 1.0),
        "full_traj_max_fz_hard_le_320N": bool(float(np.max(fz_max_all)) <= 320.0),
        "roll_p95_le_8deg": bool(float(np.percentile(np.abs(roll_deg), 95)) <= 8.0) if roll_deg is not None else NOT_SAVED,
    }
    if q_hip is not None:
        stl_lim = _stl_limit_deg_np(h_act)[:, None]
        signs = np.array([[1.0, -1.0, 1.0, -1.0]])
        stl_min = float(np.min(np.degrees(q_hip) * signs - stl_lim))
        full_safety["stl_margin_min_ge_3deg"] = bool(stl_min >= 3.0)
    else:
        stl_min = None
        full_safety["stl_margin_min_ge_3deg"] = NOT_SAVED
    full_safety["leg_torque_le_80Nm"] = bool(float(np.max(leg_tau)) <= 80.0) if leg_tau is not None else NOT_SAVED
    full_safety["wheel_torque_le_12Nm"] = bool(float(np.max(whl_tau)) <= 12.0) if whl_tau is not None else NOT_SAVED

    contact_200hz_exact = bool(has_sub_n4 and has_sub_wc)
    dyn_ge2_val: float | None = None
    dyn_zs_ms_val: float | None = None
    dyn_wh_ul_ms_val: float | None = None

    if is_static_fam:
        c4w_all = float(np.mean(fz_min_all >= 10.0))
        min_fz_p05_all = float(np.percentile(fz_min_all, 5))
        ll_ms_all = float(_max_consecutive_true(fz_min_all < 10.0) * dt * 1000.0)
        full_safety["static_c4w_ge_0p95"] = bool(c4w_all >= 0.95)
        full_safety["static_min_fz_p05_ge_15N"] = bool(min_fz_p05_all >= 15.0)
        full_safety["static_low_load_lt10N_consec_lt_100ms"] = bool(ll_ms_all < 100.0)
    else:
        sub_dt_ms = 5.0
        if has_sub_n4:
            n4 = np.asarray(traj["sub_n_loaded_4_200hz"], dtype=np.float64)[init_end:].reshape(-1)
            dyn_ge2_val = float(np.mean(n4 >= 2))
            dyn_zs_ms_val = float(_max_consecutive_true(n4 == 0) * sub_dt_ms)
        else:
            if has_sub_n:
                n_loaded_sus = np.asarray(traj["sub_n_loaded_min_200hz"], dtype=np.float64)[init_end:]
                dyn_ge2_val = float(np.mean(n_loaded_sus >= 2))
            else:
                dyn_ge2_val = float(np.mean(np.sum(fz_min_4[init_end:] >= 10.0, axis=-1) >= 2))
            if has_sub_z:
                zs = np.asarray(traj["sub_zero_support_any_200hz"], dtype=np.float64)[init_end:] > 0.5
                dyn_zs_ms_val = float(_max_consecutive_true(zs) * dt * 1000.0)
            else:
                dyn_zs_ms_val = float(_max_consecutive_true(np.sum(fz_max_4[init_end:] >= 10.0, axis=-1) == 0) * dt * 1000.0)

        if has_sub_wc:
            wc = np.asarray(traj["sub_wheel_contact_4x4_200hz"], dtype=np.float64)[init_end:].reshape(-1, 4)
            dyn_wh_ul_ms_val = float(max(_max_consecutive_true(wc[:, w] < 0.5) for w in range(4)) * sub_dt_ms)
        else:
            dyn_wh_ul_ms_val = float(max(_max_consecutive_true(fz_min_4[init_end:, w] < 10.0) for w in range(4)) * dt * 1000.0)

        full_safety["dyn_support_wheels_ge_2_frac_ge_0p98"] = bool(dyn_ge2_val >= 0.98)
        full_safety["dyn_zero_support_consec_lt_60ms"] = bool(dyn_zs_ms_val < 60.0)
        full_safety["dyn_single_wheel_max_unload_lt_600ms"] = bool(dyn_wh_ul_ms_val < 600.0)

    # ---- 2. INIT PHASE [0, 0.50 s] ----
    init_max_fz = float(np.max(fz_max_all[:init_end]))
    init_ll_ms = float(_max_consecutive_true(fz_min_all[:init_end] < 10.0) * dt * 1000.0)
    init_h_rmse_eff = float(np.sqrt(np.mean((h_act[:init_end] - h_eff[:init_end]) ** 2)))
    init_phase: dict[str, bool | str] = {
        "init_max_fz_le_320N": bool(init_max_fz <= 320.0),
        "init_low_load_lt10N_consec_lt_100ms": bool(init_ll_ms < 100.0),
        "init_height_rmse_vs_eff_le_0p025m": bool(init_h_rmse_eff <= 0.025),
    }

    # ---- 3. MOTION PHASE ----
    motion_phase: dict[str, bool | str] = {}
    h_rmse_eff = float(np.sqrt(np.mean((h_act[s_start:s_end] - h_eff[s_start:s_end]) ** 2)))
    h_rmse_raw_all = float(np.sqrt(np.mean((h_act - h_raw) ** 2)))
    h_rmse_eff_all = float(np.sqrt(np.mean((h_act - h_eff) ** 2)))
    motion_phase["height_rmse_vs_eff_le_0p025m"] = bool(h_rmse_eff <= 0.025)
    motion_phase["height_endpoint_err_le_0p025m"] = bool(abs(float(h_act[s_end - 1] - h_eff[s_end - 1])) <= 0.025)

    p_rmse = float(np.sqrt(np.mean((pitch_rad[s_start:s_end] - p_ref[s_start:s_end]) ** 2)))
    motion_phase["pitch_rmse_le_0p020rad"] = bool(p_rmse <= 0.020)
    if fam == "pitch" and abs(p_c) >= 0.03:
        sgn_p = 1.0 if p_c >= 0.0 else -1.0
        motion_phase["pitch_signed_ratio_ge_0p75"] = bool((float(np.mean(pitch_rad[s_start:s_end])) * sgn_p) / abs(p_c) >= 0.75)

    if is_static_fam:
        motion_phase.update(_eval_still_window_v2(vx_b, vy_b, wz_b, roll_deg, q_hip, tilt_deg, s_start, s_end))
    elif fam == "vx":
        motion_phase.update(_eval_vx_prop(vx_b, vy_b, wz_b, bxy_d, fxy_d, s_start, s_end, vx_c, dt, check_bleed=True))
    elif fam in ("vy_pos", "vy_neg"):
        motion_phase.update(
            _eval_vy_prop(vx_b, vy_b, wz_b, bxy_d, fxy_d, lean_body, yaw_err_des_deg, s_start, s_end, vy_c, dt, check_bleed=True)
        )
    elif fam == "wz":
        motion_phase.update(_eval_wz_prop(vx_b, vy_b, wz_b, s_start, s_end, wz_c, check_bleed=True))
    elif fam == "combined":
        if abs(vx_c) >= 0.03:
            motion_phase.update(_prefix("comb_vx", _eval_vx_prop(vx_b, vy_b, wz_b, bxy_d, fxy_d, s_start, s_end, vx_c, dt, check_bleed=False)))
        if abs(vy_c) >= 0.03:
            motion_phase.update(
                _prefix("comb_vy", _eval_vy_prop(vx_b, vy_b, wz_b, bxy_d, fxy_d, lean_body, yaw_err_des_deg, s_start, s_end, vy_c, dt, check_bleed=False, lean_cap_m=0.045))
            )
        if abs(wz_c) >= 0.03:
            motion_phase.update(_prefix("comb_wz", _eval_wz_prop(vx_b, vy_b, wz_b, s_start, s_end, wz_c, check_bleed=False)))
    elif fam == "reversal":
        for pname in ("pos_phase", "neg_phase"):
            pa, pb = phase_windows[pname]
            pa_eff = max(pa, init_end) if pname == "pos_phase" else pa
            if pb <= pa_eff + 2:
                motion_phase[f"{pname}:nonempty"] = False
                continue
            c_ph = cmd_seq[(pa_eff + pb) // 2]
            if abs(c_ph[0]) >= 0.03:
                motion_phase.update(_prefix(pname, _eval_vx_prop(vx_b, vy_b, wz_b, bxy_d, fxy_d, pa_eff, pb, float(c_ph[0]), dt, check_bleed=True)))
            if abs(c_ph[1]) >= 0.03:
                motion_phase.update(_prefix(pname, _eval_vy_prop(vx_b, vy_b, wz_b, bxy_d, fxy_d, lean_body, yaw_err_des_deg, pa_eff, pb, float(c_ph[1]), dt, check_bleed=True)))
            if abs(c_ph[2]) >= 0.03:
                motion_phase.update(_prefix(pname, _eval_wz_prop(vx_b, vy_b, wz_b, pa_eff, pb, float(c_ph[2]), check_bleed=True)))
    elif fam == "height_motion":
        dh_ref = float(h_eff[s_end - 1] - h_eff[s_start])
        if abs(dh_ref) >= 0.04:
            sgn_h = 1.0 if dh_ref >= 0.0 else -1.0
            dh_act = float(h_act[s_end - 1] - h_act[s_start]) * sgn_h
            motion_phase["height_ramp_signed_progress_ge_0p70"] = bool(dh_act >= 0.70 * abs(dh_ref))
        if abs(vx_c) >= 0.03:
            motion_phase.update(_prefix("hm_vx", _eval_vx_prop(vx_b, vy_b, wz_b, bxy_d, fxy_d, s_start, s_end, vx_c, dt, check_bleed=False)))
        if abs(vy_c) >= 0.03:
            motion_phase.update(_prefix("hm_vy", _eval_vy_prop(vx_b, vy_b, wz_b, bxy_d, fxy_d, lean_body, yaw_err_des_deg, s_start, s_end, vy_c, dt, check_bleed=False, lean_cap_m=0.045)))
        if abs(wz_c) >= 0.03:
            motion_phase.update(_prefix("hm_wz", _eval_wz_prop(vx_b, vy_b, wz_b, s_start, s_end, wz_c, check_bleed=False)))
    elif fam == "sequential":
        sa, sb = phase_windows["stand_1"]
        sa_eff = max(sa, init_end)
        if sb > sa_eff + 2:
            motion_phase.update(_prefix("stand_1", _eval_still_window_v2(vx_b, vy_b, wz_b, roll_deg, q_hip, tilt_deg, sa_eff, sb)))
        for pname, ax_idx in (("vx_phase", 0), ("vy_phase", 1), ("wz_phase", 2)):
            pa, pb = phase_windows[pname]
            if pb <= pa + 2:
                motion_phase[f"{pname}:nonempty"] = False
                continue
            cv = float(cmd_seq[(pa + pb) // 2, ax_idx])
            if ax_idx == 0 and abs(cv) >= 0.03:
                motion_phase.update(_prefix(pname, _eval_vx_prop(vx_b, vy_b, wz_b, bxy_d, fxy_d, pa, pb, cv, dt, check_bleed=True)))
            elif ax_idx == 1 and abs(cv) >= 0.03:
                motion_phase.update(_prefix(pname, _eval_vy_prop(vx_b, vy_b, wz_b, bxy_d, fxy_d, lean_body, yaw_err_des_deg, pa, pb, cv, dt, check_bleed=True)))
            elif ax_idx == 2 and abs(cv) >= 0.03:
                motion_phase.update(_prefix(pname, _eval_wz_prop(vx_b, vy_b, wz_b, pa, pb, cv, check_bleed=True)))

    # ---- 4. BRAKING TRANSITION PHASE ----
    braking_phase: dict[str, bool | str] = {}
    brake_metrics: dict[str, float | None] = {
        "brake_max_fz_n": None,
        "brake_end_vx_abs_ms": None,
        "brake_end_vy_abs_ms": None,
        "brake_end_wz_abs_rads": None,
        "brake_settling_time_s": None,
    }
    if has_stop_tail and brake_end > brake_start:
        v_ref = max(0.05, abs(vx_c), abs(vy_c))
        v_mag_brk = np.sqrt(vx_b[brake_start:brake_end] ** 2 + vy_b[brake_start:brake_end] ** 2)
        b_fz_max = float(np.max(fz_max_all[brake_start:brake_end]))
        b_nw_max = float(np.max(nonwheel_f[brake_start:brake_end]))
        end_vx = float(abs(vx_b[brake_end - 1]))
        end_vy = float(abs(vy_b[brake_end - 1]))
        end_wz = float(abs(wz_b[brake_end - 1]))
        settled = v_mag_brk <= 0.025
        settle_s = None
        for idx in range(len(settled)):
            if bool(np.all(settled[idx:])):
                settle_s = float(idx * dt)
                break
        braking_phase["brake_max_fz_le_320N"] = bool(b_fz_max <= 320.0)
        braking_phase["brake_nonwheel_le_1N"] = bool(b_nw_max <= 1.0)
        braking_phase["brake_peak_speed_ratio_le_1p25"] = bool(float(np.max(v_mag_brk)) <= max(0.05, 1.25 * v_ref))
        braking_phase["brake_end_vx_abs_le_0p030"] = bool(end_vx <= 0.030)
        braking_phase["brake_end_vy_abs_le_0p030"] = bool(end_vy <= 0.030)
        braking_phase["brake_end_wz_abs_le_0p060"] = bool(end_wz <= 0.060)
        brake_metrics = {
            "brake_max_fz_n": b_fz_max,
            "brake_end_vx_abs_ms": end_vx,
            "brake_end_vy_abs_ms": end_vy,
            "brake_end_wz_abs_rads": end_wz,
            "brake_settling_time_s": settle_s,
        }

    # ---- 5. STEADY STOP PHASE ----
    steady_stop_phase: dict[str, bool | str] = {}
    post_v1_vx_rms = None
    post_v2_vx_rms = None
    if has_stop_tail and t_len > steady_start:
        post_v1_vx_rms = float(np.sqrt(np.mean(vx_b[brake_start:t_len] ** 2)))
        post_v2_vx_rms = float(np.sqrt(np.mean(vx_b[steady_start:t_len] ** 2)))
        steady_stop_phase.update(_eval_still_window_v2(vx_b, vy_b, wz_b, roll_deg, q_hip, tilt_deg, steady_start, t_len))
        steady_stop_phase["post_stop_c4w_ge_0p90"] = bool(float(np.mean(fz_min_all[steady_start:t_len] >= 10.0)) >= 0.90)
        steady_stop_phase["post_stop_min_fz_p05_ge_15N"] = bool(float(np.percentile(fz_min_all[steady_start:t_len], 5)) >= 15.0)

    def _agg_pass(d: dict[str, bool | str]) -> tuple[bool, list[str], list[str]]:
        missing = [k for k, v in d.items() if v == NOT_SAVED]
        failed = [k for k, v in d.items() if v is False]
        return len(failed) == 0, failed, missing

    s_ok, s_fail, s_miss = _agg_pass(full_safety)
    i_ok, i_fail, i_miss = _agg_pass(init_phase)
    m_ok, m_fail, m_miss = _agg_pass(motion_phase)
    b_ok, b_fail, b_miss = _agg_pass(braking_phase)
    st_ok, st_fail, st_miss = _agg_pass(steady_stop_phase)
    all_missing = s_miss + i_miss + m_miss + b_miss + st_miss
    overall_saved_pass = bool(s_ok and i_ok and m_ok and b_ok and st_ok)
    overall_strict_pass = bool(overall_saved_pass and len(all_missing) == 0)

    return {
        "case_id": str(scenario.get("case_id", "")),
        "family": fam,
        "suite_role": str(scenario.get("suite_role", "")),
        "cmd": [vx_c, vy_c, wz_c, h_c, p_c],
        "contact_200hz_exact": contact_200hz_exact,
        "full_safety_gates": full_safety,
        "init_phase_gates": init_phase,
        "motion_phase_gates": motion_phase,
        "braking_phase_gates": braking_phase,
        "steady_stop_phase_gates": steady_stop_phase,
        "phase_pass": {
            "full_safety": s_ok,
            "init": i_ok,
            "motion": m_ok,
            "braking": b_ok,
            "steady_stop": st_ok,
        },
        "failed_gates": {
            "full_safety": s_fail,
            "init": i_fail,
            "motion": m_fail,
            "braking": b_fail,
            "steady_stop": st_fail,
        },
        "missing_channels": sorted(set(all_missing)),
        "overall_saved_channels_pass": overall_saved_pass,
        "overall_strict_pass": overall_strict_pass,
        "metrics": {
            "height_rmse_vs_raw_all_m": round(h_rmse_raw_all, 5),
            "height_rmse_vs_eff_all_m": round(h_rmse_eff_all, 5),
            "height_rmse_vs_eff_motion_m": round(h_rmse_eff, 5),
            "pitch_rmse_motion_rad": round(p_rmse, 5),
            "vy_ss_m_s": round(float(np.mean(vy_b[s_start:s_end])), 5),
            "vx_ss_m_s": round(float(np.mean(vx_b[s_start:s_end])), 5),
            "wz_ss_rad_s": round(float(np.mean(wz_b[s_start:s_end])), 5),
            "max_fz_hard_n": round(float(np.max(fz_max_all)), 2),
            "nonwheel_max_n": round(float(np.max(nonwheel_f)), 3),
            "stl_margin_min_deg": round(stl_min, 3) if stl_min is not None else None,
            "lean_body_p95_m": round(float(np.percentile(lean_body[s_start:s_end], 95)), 5),
            "lean_des0_p95_m": round(float(np.percentile(lean_des0[s_start:s_end], 95)), 5),
            "yaw_err_des_peak_deg": round(float(np.max(np.abs(yaw_err_des_deg[s_start:s_end]))), 3),
            "yaw_change_peak_deg": round(float(np.max(np.abs(yaw_change_deg[s_start:s_end]))), 3),
            "dyn_support_ge2_frac": round(dyn_ge2_val, 5) if dyn_ge2_val is not None else None,
            "dyn_zero_support_max_ms": round(dyn_zs_ms_val, 2) if dyn_zs_ms_val is not None else None,
            "dyn_single_wheel_max_unload_ms": round(dyn_wh_ul_ms_val, 2) if dyn_wh_ul_ms_val is not None else None,
            "post_v1_zero_grace_vx_rms_ms": round(post_v1_vx_rms, 5) if post_v1_vx_rms is not None else None,
            "post_v2_steady_vx_rms_ms": round(post_v2_vx_rms, 5) if post_v2_vx_rms is not None else None,
            "post_vy_rms_m_s": round(float(np.sqrt(np.mean(vy_b[steady_start:t_len] ** 2))), 5) if (has_stop_tail and t_len > steady_start) else None,
            "unload_lt10n_frac_4": [round(float(np.mean(fz_min_4[s_start:s_end, w] < 10.0)), 4) for w in range(4)],
            **brake_metrics,
        },
    }


def summarize_multi_env_eval_v2(per_env_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-env v2 evaluation results for one scenario."""
    if not per_env_rows:
        raise ValueError("Empty per_env_rows")
    n = len(per_env_rows)
    first = per_env_rows[0]
    strict_pass = [1.0 if r["overall_strict_pass"] else 0.0 for r in per_env_rows]
    saved_pass = [1.0 if r["overall_saved_channels_pass"] else 0.0 for r in per_env_rows]
    safety_pass = [1.0 if r["phase_pass"]["full_safety"] else 0.0 for r in per_env_rows]
    fz320_pass = [1.0 if r["full_safety_gates"]["full_traj_max_fz_hard_le_320N"] is True else 0.0 for r in per_env_rows]
    fail_counts: dict[str, int] = {}
    for r in per_env_rows:
        for ph, flist in r["failed_gates"].items():
            for g in flist:
                k = f"{ph}:{g}"
                fail_counts[k] = fail_counts.get(k, 0) + 1
    metric_keys = ("vy_ss_m_s", "vx_ss_m_s", "wz_ss_rad_s", "max_fz_hard_n", "nonwheel_max_n", "lean_body_p95_m", "height_rmse_vs_eff_motion_m")
    mstats: dict[str, dict[str, float]] = {}
    for mk in metric_keys:
        vals = [float(r["metrics"][mk]) for r in per_env_rows if r["metrics"].get(mk) is not None]
        if vals:
            mstats[mk] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}
    return {
        "case_id": first["case_id"],
        "family": first["family"],
        "suite_role": first.get("suite_role", ""),
        "num_envs": n,
        "pass_rate": float(np.mean(strict_pass)),
        "saved_channels_pass_rate": float(np.mean(saved_pass)),
        "full_safety_pass_rate": float(np.mean(safety_pass)),
        "full_traj_max_fz_hard_le_320N_pass_rate": float(np.mean(fz320_pass)),
        "contact_200hz_exact": bool(all(r.get("contact_200hz_exact", False) for r in per_env_rows)),
        "failed_gate_counts": dict(sorted(fail_counts.items())),
        "metric_stats": mstats,
    }

