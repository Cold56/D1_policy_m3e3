"""M2 fixed real contact force readout, 3D wheel-ground slip, and SensorTrustGate.

Fixes M1's zero-sentinel bug:
  `mjlab.sensor.ContactSensorCfg(reduce="netforce", primary=foot, secondary=terrain)`
  returns NEGATIVE Z force (-118 N/wheel in static equilibrium). M1 called `.clamp_min(0.0)`,
  zeroing out all real contact forces. Here we ALWAYS use `force[..., 2].abs()` paired with
  `found > 0` (when exposed) and validate via fail-closed `SensorTrustGate`.

Reuses the verified 3D contact material-point slip helper `compute_real_wheel_contact_slip`
from `scripts/d1_loco/sm2x_common.py:230` (never conflating airborne wheel spin with ground slip!).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from scripts.d1_loco.sm2x_common import compute_real_wheel_contact_slip, quat_rotate_wxyz
from .interface import W0_WEIGHT_N, W0_WHEEL_RADIUS_M

WHEEL_ORDER: tuple[str, ...] = ("FL", "FR", "RL", "RR")

# Left-right symmetric upright PD leg action strictly for Stage 1 SensorTrustGate calibration.
# NEVER used in frozen-policy evaluation (Stage 2) or L3/L4 probes!
# Joint order matches ActionManager 'joint_pos': (FL h,t,c, FR h,t,c, RL h,t,c, RR h,t,c).
STATIC_CALIBRATION_LEG12_ACTION: tuple[float, ...] = (
    -0.439, 1.312, -0.625,
    +0.439, 1.312, -0.625,
    +0.700, 2.378, -0.309,
    -0.700, 2.378, -0.309,
)


@dataclass
class SensorTrustResult:
    """Structured result of M2 fail-closed contact/slip sensor trust verification.

    Strictly separates SENSOR/KINEMATICS integrity (hard-fail gates) from real physical
    tire scrub during differential/skid-steer turning (logged diagnostically).
    """

    passed: bool
    static_load_ok: bool
    static_per_env_ok: bool
    static_window_no_reset_ok: bool
    static_nonwheel_ok: bool
    pure_rolling_ok: bool
    airborne_excluded_ok: bool
    turning_sensor_ok: bool
    static_fz_sum_n: float
    expected_weight_n: float
    static_fz_ratio: float
    static_per_env_ratio_min: float
    static_per_env_ratio_max: float
    static_per_env_ratio_p05: float
    static_per_env_ratio_p95: float
    static_nonwheel_max_n: float
    pure_roll_slip_long_abs_m_s: float
    airborne_fz_max_n: float
    airborne_contact_masked: bool
    turning_fz_sum_n: float
    turning_fz_ratio: float
    turning_physical_slip_xy_m_s: float
    turning_physical_slip_long_m_s: float
    turning_physical_slip_lat_m_s: float
    turning_kinematics_formula_err_m_s: float
    errors: list[str]
    diagnostics: list[str]
    landing_impact_fz_sum_peak_n: float | None = None
    landing_impact_ratio: float | None = None
    landing_impact_peak_step: int | None = None
    settle_detected: bool | None = None
    settle_detected_step: int | None = None
    static_window_steps: int = 1
    static_window_fz_sum_per_step_n: list[float] | None = None
    settled_motion_metrics: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_motion_settled(
    root_lin_vel_w: torch.Tensor,
    root_ang_vel_w: torch.Tensor,
    leg_joint_vel_12: torch.Tensor,
    *,
    vz_tol: float = 0.02,
    vxy_tol: float = 0.05,
    omega_tol: float = 0.10,
    qd_leg_tol: float = 0.15,
) -> tuple[bool, dict[str, float]]:
    """Determine static-equilibrium settlement strictly from motion state across ALL envs.

    No env is dropped or excluded: checks strict `max` across the entire batch so residual
    landing bounce in any env keeps the settlement detector False.
    """
    vz_abs = root_lin_vel_w[:, 2].abs()
    vxy_norm = torch.linalg.norm(root_lin_vel_w[:, :2], dim=-1)
    omega_norm = torch.linalg.norm(root_ang_vel_w, dim=-1)
    qd_max = leg_joint_vel_12.abs().amax(dim=-1)

    m = {
        "vz_max_m_s": float(vz_abs.max().item()),
        "vz_p95_m_s": float(torch.quantile(vz_abs.float(), 0.95).item()),
        "vxy_max_m_s": float(vxy_norm.max().item()),
        "omega_max_rad_s": float(omega_norm.max().item()),
        "leg_qd_max_rad_s": float(qd_max.max().item()),
        "vz_tol_m_s": float(vz_tol),
        "vxy_tol_m_s": float(vxy_tol),
        "omega_tol_rad_s": float(omega_tol),
        "leg_qd_tol_rad_s": float(qd_leg_tol),
    }
    settled = (
        all(np.isfinite(m[k]) for k in ("vz_max_m_s", "vxy_max_m_s", "omega_max_rad_s", "leg_qd_max_rad_s"))
        and m["vz_max_m_s"] <= float(vz_tol)
        and m["vxy_max_m_s"] <= float(vxy_tol)
        and m["omega_max_rad_s"] <= float(omega_tol)
        and m["leg_qd_max_rad_s"] <= float(qd_leg_tol)
    )
    return settled, m


def read_contact_force_z_abs(sensor: Any) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Read exact non-negative vertical contact force `|Fz|` and optional `found > 0` mask.

    Never calls `.clamp_min(0.0)` on signed MuJoCo netforce!
    """
    data = sensor.data
    force = data.force
    if force is None:
        raise RuntimeError("CONTACT_SENSOR_FORCE_NONE: sensor.data.force is None")
    fz_abs = force[..., 2].abs()
    found = getattr(data, "found", None)
    found_mask = (found > 0) if found is not None else None
    if found_mask is not None and found_mask.shape == fz_abs.shape:
        fz_abs = torch.where(found_mask, fz_abs, torch.zeros_like(fz_abs))
    return fz_abs, found_mask


def read_foot_and_nonwheel_200hz(
    foot_sensor: Any,
    nonwheel_sensor: Any,
    *,
    nonwheel_thresh_n: float = 5.0,
) -> dict[str, torch.Tensor]:
    """Read synchronous 200 Hz foot Fz (4D), total 3D force, found mask, and nonwheel force."""
    f_raw = foot_sensor.data.force
    if f_raw is None:
        raise RuntimeError("FOOT_SENSOR_FORCE_NONE")
    fz4, found4 = read_contact_force_z_abs(foot_sensor)
    nw_raw = nonwheel_sensor.data.force
    if nw_raw is None:
        raise RuntimeError("NONWHEEL_SENSOR_FORCE_NONE")
    nw_z = nw_raw[..., 2].abs().sum(dim=-1)
    nw_hit = nw_z > float(nonwheel_thresh_n)
    out: dict[str, torch.Tensor] = {
        "foot_force_3d": f_raw,
        "foot_fz_4": fz4,
        "nonwheel_fz_sum": nw_z,
        "nonwheel_hit": nw_hit,
    }
    if found4 is not None:
        out["foot_found_4"] = found4
    return out


def compute_masked_slip_and_airborne_spin(
    *,
    wheel_pos_w: torch.Tensor,
    wheel_lin_vel_w: torch.Tensor,
    wheel_ang_vel_w: torch.Tensor,
    wheel_joint_vel_4: torch.Tensor,
    root_quat_w: torch.Tensor,
    foot_fz_4: torch.Tensor,
    contact_fz_thresh_n: float = 1.0,
    wheel_radius: float = W0_WHEEL_RADIUS_M,
) -> dict[str, torch.Tensor]:
    """Compute real 3D contact-point slip masked by `Fz > thresh`, SEPARATELY from airborne spin.

    Grounded wheels contribute to `mean_abs_slip_long` / `mean_abs_slip_lat` / `mean_slip_xy`.
    Airborne/unloaded wheels (`Fz <= thresh`) are strictly excluded from contact slip and logged
    in `airborne_wheel_spin_rad_s` & `unloaded_wheel_frac` so RL-like free-spin is never hidden.
    """
    contact_mask = foot_fz_4 > float(contact_fz_thresh_n)
    slip = compute_real_wheel_contact_slip(
        wheel_pos_w=wheel_pos_w,
        wheel_lin_vel_w=wheel_lin_vel_w,
        wheel_ang_vel_w=wheel_ang_vel_w,
        root_quat_w=root_quat_w,
        wheel_radius=wheel_radius,
        wheel_contact_mask=contact_mask,
    )
    air_mask = (~contact_mask).to(wheel_joint_vel_4.dtype)
    air_count = air_mask.sum(dim=-1)
    air_spin_mean = (wheel_joint_vel_4.abs() * air_mask).sum(dim=-1) / air_count.clamp_min(1.0)
    air_spin_max = (wheel_joint_vel_4.abs() * air_mask).amax(dim=-1)
    slip["airborne_wheel_mask"] = ~contact_mask
    slip["airborne_wheel_spin_mean_rad_s"] = torch.where(air_count > 0, air_spin_mean, torch.zeros_like(air_spin_mean))
    slip["airborne_wheel_spin_max_rad_s"] = air_spin_max
    slip["unloaded_wheel_frac"] = air_mask.mean(dim=-1)
    slip["has_valid_contact_wheel"] = contact_mask.any(dim=-1)
    return slip


def verify_turning_slip_formula_consistency(
    *,
    wheel_lin_vel_w: torch.Tensor,
    wheel_ang_vel_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    foot_fz_4: torch.Tensor,
    slip_out: dict[str, torch.Tensor],
    wheel_radius: float = W0_WHEEL_RADIUS_M,
    contact_fz_thresh_n: float = 1.0,
) -> float:
    """Independently cross-check `slip_out` against 3D rigid-body contact-point velocity.

    Uses direct world-frame `v_contact_w = v_wheel_w + omega_wheel_w x [0, 0, -R]` projected onto
    the chassis horizontal heading frame (`fwd_h`, `left_h`) derived from `root_quat_w`.
    Returns max absolute discrepancy (m/s) across grounded wheels.
    """
    B = wheel_lin_vel_w.shape[0]
    dev = wheel_lin_vel_w.device
    dt = wheel_lin_vel_w.dtype
    r_vec = torch.tensor([0.0, 0.0, -float(wheel_radius)], device=dev, dtype=dt).view(1, 1, 3)
    vc = wheel_lin_vel_w + torch.cross(wheel_ang_vel_w, r_vec.expand(B, 4, 3), dim=-1)

    ex = torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=dt).expand(B, 3)
    fwd_w = quat_rotate_wxyz(root_quat_w, ex)
    fwd_h = torch.stack([fwd_w[:, 0], fwd_w[:, 1], torch.zeros_like(fwd_w[:, 0])], dim=-1)
    fwd_h = fwd_h / fwd_h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    left_h = torch.stack([-fwd_h[:, 1], fwd_h[:, 0], torch.zeros_like(fwd_h[:, 0])], dim=-1)

    ref_long = (vc * fwd_h.unsqueeze(1)).sum(dim=-1)
    ref_lat = (vc * left_h.unsqueeze(1)).sum(dim=-1)
    ref_xy = torch.sqrt(ref_long.square() + ref_lat.square() + 1e-12)

    m = foot_fz_4 > float(contact_fz_thresh_n)
    if not bool(m.any().item()):
        return 0.0
    err_long = (slip_out["slip_long"][m] - ref_long[m]).abs().max().item()
    err_lat = (slip_out["slip_lat"][m] - ref_lat[m]).abs().max().item()
    err_xy = (slip_out["slip_xy"][m] - ref_xy[m]).abs().max().item()
    return float(max(err_long, err_lat, err_xy))


def evaluate_sensor_trust_gate(
    *,
    static_foot_fz_4: torch.Tensor,
    static_nonwheel_fz_sum: torch.Tensor,
    pure_roll_slip_long_abs_m_s: float,
    airborne_foot_fz_4: torch.Tensor,
    airborne_contact_mask_4: torch.Tensor,
    turning_slip_xy_m_s: float,
    turning_foot_fz_4: torch.Tensor | None = None,
    turning_slip_long_abs_m_s: float | None = None,
    turning_slip_lat_abs_m_s: float | None = None,
    turning_kinematics_formula_err_m_s: float = 0.0,
    expected_weight_n: float = W0_WEIGHT_N,
    fail_closed: bool = True,
    landing_impact_fz_sum_peak_n: float | None = None,
    landing_impact_peak_step: int | None = None,
    settle_detected: bool | None = None,
    settle_detected_step: int | None = None,
    settled_motion_metrics: dict[str, float] | None = None,
    static_window_any_reset: bool = False,
) -> SensorTrustResult:
    """Fail-closed validation of contact force & 3D slip pipelines across 4 physical regimes.

    Immediately rejects zero-sentinel bugs (`INVALID_CONTACT_SENSOR_ZERO_SENTINEL`).
    Does NOT misclassify real physical lateral tire scrub during differential/skid-steer turning
    as a sensor defect; instead checks load/finiteness/kinematic-formula consistency and logs
    physical turning slip diagnostically.
    Accepts `static_foot_fz_4` of shape `(B, 4)` or `(W, B, 4)` (time-averaged over ALL `(W, B)`
    samples with zero sample dropping; `[0.90, 1.10]` aggregate & `[0.85, 1.15]` per-env limits).
    """
    errors: list[str] = []
    diagnostics: list[str] = []
    w_exp = max(1e-6, float(expected_weight_n))
    if static_foot_fz_4.ndim == 3:
        win_steps = int(static_foot_fz_4.shape[0])
        fz_wb = static_foot_fz_4.sum(dim=-1)  # (W, B)
        per_step_fz_sum = [float(x) for x in fz_wb.mean(dim=-1).detach().cpu().tolist()]
        per_env_fz_sum = fz_wb.mean(dim=0)  # (B,)
        fz_sum = float(fz_wb.mean().item())
    else:
        win_steps = 1
        per_env_fz_sum = static_foot_fz_4.sum(dim=-1)  # (B,)
        fz_sum = float(per_env_fz_sum.mean().item())
        per_step_fz_sum = [fz_sum]
    per_env_ratios = (per_env_fz_sum / w_exp).detach().float().cpu().numpy()
    pe_min = float(np.min(per_env_ratios))
    pe_max = float(np.max(per_env_ratios))
    pe_p05 = float(np.percentile(per_env_ratios, 5))
    pe_p95 = float(np.percentile(per_env_ratios, 95))
    ratio = fz_sum / w_exp
    nw_max = float(static_nonwheel_fz_sum.max().item())
    air_fz_max = float(airborne_foot_fz_4.abs().max().item())
    air_masked = not bool(airborne_contact_mask_4.any().item())
    imp_ratio = (
        float(landing_impact_fz_sum_peak_n) / w_exp
        if landing_impact_fz_sum_peak_n is not None
        else None
    )

    if fz_sum < 1.0:
        errors.append(
            f"INVALID_CONTACT_SENSOR_ZERO_SENTINEL: static sum(Fz_4)={fz_sum:.3f} N "
            f"(expected ~{expected_weight_n:.1f} N). Check netforce sign (.abs()) and ContactMatch!"
        )
    static_load_ok = 0.90 <= ratio <= 1.10
    if not static_load_ok:
        errors.append(f"STATIC_LOAD_OUT_OF_RANGE: ratio={ratio:.4f} (expected [0.90, 1.10])")

    static_per_env_ok = bool(np.all(np.isfinite(per_env_ratios))) and (pe_min >= 0.85) and (pe_max <= 1.15)
    if not static_per_env_ok:
        errors.append(
            f"STATIC_PER_ENV_LOAD_ANOMALY: min={pe_min:.4f}, max={pe_max:.4f} (expected [0.85, 1.15])"
        )

    static_no_reset_ok = not bool(static_window_any_reset)
    if not static_no_reset_ok:
        errors.append("STATIC_WINDOW_AUTO_RESET_DETECTED")

    static_nw_ok = nw_max <= 1.0
    if not static_nw_ok:
        errors.append(f"STATIC_NONWHEEL_LOAD: max={nw_max:.3f} N > 1.0 N")

    roll_val = float(pure_roll_slip_long_abs_m_s)
    roll_ok = bool(np.isfinite(roll_val)) and (roll_val <= 0.08)
    if not roll_ok:
        errors.append(f"PURE_ROLL_SLIP_HIGH: {roll_val:.4f} m/s > 0.08")

    air_ok = bool(np.isfinite(air_fz_max)) and (air_fz_max <= 0.5) and air_masked
    if not air_ok:
        errors.append(f"AIRBORNE_SENSOR_FAIL: max_fz={air_fz_max:.3f} N, masked={air_masked}")

    # Turning regime: separate sensor/formula integrity from genuine physical tire scrub!
    turn_xy = float(turning_slip_xy_m_s)
    turn_long = float(turning_slip_long_abs_m_s) if turning_slip_long_abs_m_s is not None else float("nan")
    turn_lat = float(turning_slip_lat_abs_m_s) if turning_slip_lat_abs_m_s is not None else float("nan")
    turn_ferr = float(turning_kinematics_formula_err_m_s)
    if turning_foot_fz_4 is not None:
        turn_fz_sum = float(turning_foot_fz_4.sum(dim=-1).mean().item())
        turn_fz_ratio = turn_fz_sum / max(1e-6, float(expected_weight_n))
        turn_load_ok = bool(np.isfinite(turn_fz_sum)) and (0.50 <= turn_fz_ratio <= 1.50)
    else:
        turn_fz_sum = float("nan")
        turn_fz_ratio = float("nan")
        turn_load_ok = True
    turn_finite_ok = bool(np.isfinite(turn_xy)) and (turn_xy < 10.0)
    turn_formula_ok = bool(np.isfinite(turn_ferr)) and (turn_ferr <= 1e-4)
    turning_sensor_ok = turn_load_ok and turn_finite_ok and turn_formula_ok
    if not turn_load_ok:
        errors.append(f"TURNING_LOAD_OUT_OF_RANGE: ratio={turn_fz_ratio:.4f} (expected [0.50, 1.50])")
    if not turn_finite_ok:
        errors.append(f"TURNING_SLIP_INVALID: {turn_xy} m/s")
    if not turn_formula_ok:
        errors.append(f"TURNING_KINEMATICS_FORMULA_MISMATCH: err={turn_ferr:.2e} m/s > 1e-4")
    if turn_finite_ok and turn_xy > 0.15:
        diagnostics.append(
            f"PHYSICAL_TURNING_SCRUB_OBSERVED: slip_xy={turn_xy:.4f} m/s "
            f"(long={turn_long:.4f}, lat={turn_lat:.4f}); NOT a sensor fault."
        )

    passed = (
        static_load_ok
        and static_per_env_ok
        and static_no_reset_ok
        and static_nw_ok
        and roll_ok
        and air_ok
        and turning_sensor_ok
    )
    res = SensorTrustResult(
        passed=passed,
        static_load_ok=static_load_ok,
        static_per_env_ok=static_per_env_ok,
        static_window_no_reset_ok=static_no_reset_ok,
        static_nonwheel_ok=static_nw_ok,
        pure_rolling_ok=roll_ok,
        airborne_excluded_ok=air_ok,
        turning_sensor_ok=turning_sensor_ok,
        static_fz_sum_n=fz_sum,
        expected_weight_n=float(expected_weight_n),
        static_fz_ratio=ratio,
        static_per_env_ratio_min=pe_min,
        static_per_env_ratio_max=pe_max,
        static_per_env_ratio_p05=pe_p05,
        static_per_env_ratio_p95=pe_p95,
        static_nonwheel_max_n=nw_max,
        pure_roll_slip_long_abs_m_s=roll_val,
        airborne_fz_max_n=air_fz_max,
        airborne_contact_masked=air_masked,
        turning_fz_sum_n=turn_fz_sum,
        turning_fz_ratio=turn_fz_ratio,
        turning_physical_slip_xy_m_s=turn_xy,
        turning_physical_slip_long_m_s=turn_long,
        turning_physical_slip_lat_m_s=turn_lat,
        turning_kinematics_formula_err_m_s=turn_ferr,
        errors=errors,
        diagnostics=diagnostics,
        landing_impact_fz_sum_peak_n=landing_impact_fz_sum_peak_n,
        landing_impact_ratio=imp_ratio,
        landing_impact_peak_step=landing_impact_peak_step,
        settle_detected=settle_detected,
        settle_detected_step=settle_detected_step,
        static_window_steps=win_steps,
        static_window_fz_sum_per_step_n=per_step_fz_sum,
        settled_motion_metrics=settled_motion_metrics,
    )
    if fail_closed and not passed:
        raise RuntimeError(f"SENSOR_TRUST_GATE_FAILED: {'; '.join(errors)}")
    return res


def summarize_contact_timing_200hz(
    sub_fz_4: np.ndarray,
    sub_nonwheel_fz: np.ndarray,
    *,
    load_thresh_n: float = 5.0,
    sub_dt_s: float = 0.005,
) -> dict[str, Any]:
    """Exact flattened 200 Hz contact statistics per wheel & whole robot."""
    fz = np.asarray(sub_fz_4, dtype=np.float64)
    nw = np.asarray(sub_nonwheel_fz, dtype=np.float64)
    loaded = fz >= float(load_thresh_n)
    n_loaded = loaded.sum(axis=-1)

    def _max_run(mask_1d: np.ndarray) -> int:
        best = cur = 0
        for v in mask_1d:
            if v:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
        return best

    per_wheel = {}
    for wi, wn in enumerate(WHEEL_ORDER):
        w_air = ~loaded[:, wi]
        trans = int(np.sum(loaded[1:, wi] != loaded[:-1, wi])) if fz.shape[0] > 1 else 0
        per_wheel[wn] = {
            "fz_mean_n": float(np.mean(fz[:, wi])),
            "fz_p95_n": float(np.percentile(fz[:, wi], 95)),
            "fz_max_n": float(np.max(fz[:, wi])),
            "unloaded_frac": float(np.mean(w_air)),
            "max_unload_ms": float(_max_run(w_air) * sub_dt_s * 1000.0),
            "contact_transitions": trans,
        }
    return {
        "n_substeps": int(fz.shape[0]),
        "max_fz_n": float(np.max(fz)),
        "nonwheel_max_n": float(np.max(nw)),
        "nonwheel_gt5n_frac": float(np.mean(nw > 5.0)),
        "zero_support_frac": float(np.mean(n_loaded == 0)),
        "max_zero_support_ms": float(_max_run(n_loaded == 0) * sub_dt_s * 1000.0),
        "ge2_wheels_frac": float(np.mean(n_loaded >= 2)),
        "n_loaded_mean": float(np.mean(n_loaded)),
        "modal_hist": {f"wheel_{k}": float(np.mean(n_loaded == k)) for k in range(5)},
        "per_wheel": per_wheel,
    }
