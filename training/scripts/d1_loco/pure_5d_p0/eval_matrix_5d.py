"""Trimmed standalone 5D evaluation protocol helpers (pure NumPy).

Extracted from the frozen M3E-3 same-protocol evaluation matrix. Only the
leak-free internal curriculum-validation suite (26-scenario cross-engine
protocol) and gate helper functions are vendored; unrelated final-test
matrices are intentionally excluded.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .stl_clearance import STL_CLEARANCE_CURVE


CURRICULUM_VAL_ROLE = "CURRICULUM_INTERNAL_VAL_ONLY"


def wrap_pi_np(angle: np.ndarray | float) -> np.ndarray:
    """Wrap angle(s) in radians to (-pi, pi]."""
    return np.arctan2(np.sin(angle), np.cos(angle))


def compute_desired_yaw_schedule(
    cmd_seq: np.ndarray,
    yaw_rad: np.ndarray | None = None,
    yaw_init: float = 0.0,
    dt: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate desired heading from cmd_seq[:, 2] matching `YawReferenceTracker` semantics."""
    cs = np.asarray(cmd_seq, dtype=np.float64)
    t_len = int(cs.shape[0])
    yaw_des = np.zeros(t_len, dtype=np.float64)
    yaw_mid = np.zeros(t_len, dtype=np.float64)
    cur = float(wrap_pi_np(yaw_rad[0] if yaw_rad is not None else yaw_init))
    prev_wz = 0.0
    for t in range(t_len):
        wz = float(cs[t, 2])
        if t == 0:
            yaw_mid[0] = cur
            yaw_des[0] = cur
            prev_wz = wz
            continue
        stop_trans = abs(prev_wz) >= 0.03 and abs(wz) < 0.03
        rev_trans = (prev_wz * wz) < -1e-6
        dwz = wz * dt if abs(wz) >= 0.03 else 0.0
        if (stop_trans or rev_trans) and yaw_rad is not None:
            cur = float(wrap_pi_np(yaw_rad[t]))
            yaw_mid[t] = float(wrap_pi_np(cur - 0.5 * dwz))
        else:
            yaw_mid[t] = float(wrap_pi_np(cur + 0.5 * dwz))
            cur = float(wrap_pi_np(cur + dwz))
        yaw_des[t] = cur
        prev_wz = wz
    return yaw_des, yaw_mid


def project_world_to_desired_frame(
    base_xy_w: np.ndarray,
    fc_xy_w: np.ndarray,
    yaw_mid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project world XY trajectories into cumulative path-integrated commanded-heading frame."""
    bw = np.asarray(base_xy_w, dtype=np.float64)
    fw = np.asarray(fc_xy_w, dtype=np.float64)
    ym = np.asarray(yaw_mid, dtype=np.float64)
    t_len = int(bw.shape[0])
    bd = np.zeros_like(bw)
    fd = np.zeros_like(fw)
    if t_len <= 1:
        return bd, fd
    db = np.diff(bw, axis=0)
    df = np.diff(fw, axis=0)
    c = np.cos(ym[1:])
    s = np.sin(ym[1:])
    bd[1:, 0] = np.cumsum(c * db[:, 0] + s * db[:, 1])
    bd[1:, 1] = np.cumsum(-s * db[:, 0] + c * db[:, 1])
    fd[1:, 0] = np.cumsum(c * df[:, 0] + s * df[:, 1])
    fd[1:, 1] = np.cumsum(-s * df[:, 0] + c * df[:, 1])
    return bd, fd


def quat_wxyz_to_yaw_pitch_roll(q_wxyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert Isaac Lab / MuJoCo `(w, x, y, z)` quaternion to `(yaw, pitch, roll)` radians."""
    q = np.asarray(q_wxyz, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"Expected quaternion last dim 4 (wxyz), got {q.shape}")
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    gx, gy, gz = -r20, -r21, -r22
    pitch = np.arctan2(gx, np.sqrt(np.maximum(gy * gy + gz * gz, 1e-12)))
    roll = np.arctan2(gy, -gz)
    return yaw, pitch, roll


def wheel_tilt_deg_from_quat_wxyz(quat_wxyz: np.ndarray) -> np.ndarray:
    """Canonical ground-plane wheel tilt: asin(clamp(|a_wheel . g_hat|, 0, 1)) for `(w, x, y, z)`.

    Matches `r2_metrics.py:wheel_tilt_deg_from_quat` verbatim:
    For D1 wheel cylinder (local spin axis `[0, 0, 1]`) and `g_hat = [0, 0, -1]`:
      `a_wheel_z = 1 - 2*(x^2 + y^2)`
    Returns 0 deg when axle is horizontal (upright wheel), 90 deg when wheel lies flat.
    """
    q = np.asarray(quat_wxyz, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"Expected quaternion last dim 4 (wxyz), got {q.shape}")
    qn = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    x, y = qn[..., 1], qn[..., 2]
    az = 1.0 - 2.0 * (x * x + y * y)
    return np.degrees(np.arcsin(np.clip(np.abs(az), 0.0, 1.0)))


def wheel_tilt_deg_from_quat_xyzw(quat_xyzw: np.ndarray) -> np.ndarray:
    """Adapter for external `(x, y, z, w)` quaternions; delegates to canonical `wxyz`."""
    q = np.asarray(quat_xyzw, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"Expected quaternion last dim 4 (xyzw), got {q.shape}")
    q_wxyz = np.concatenate([q[..., 3:4], q[..., 0:3]], axis=-1)
    return wheel_tilt_deg_from_quat_wxyz(q_wxyz)


def _stl_limit_deg_np(h: np.ndarray) -> np.ndarray:
    xs = np.array([p[0] for p in STL_CLEARANCE_CURVE], dtype=np.float64)
    ys = np.array([p[1] for p in STL_CLEARANCE_CURVE], dtype=np.float64)
    return np.interp(np.clip(h, xs[0], xs[-1]), xs, ys)


def build_curriculum_val_suite_for_stage(stage_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Build stage-aligned IN-RANGE curriculum validation suite strictly inside stage cmd_ranges."""
    ranges = stage_cfg["cmd_ranges"]
    in_cfg = stage_cfg.get("in_range_cval_cmds", {})
    h_lo, h_hi = float(ranges["height"][0]), float(ranges["height"][1])
    p_lo, p_hi = float(ranges["pitch"][0]), float(ranges["pitch"][1])
    vx_lo, vx_hi = float(ranges["vx"][0]), float(ranges["vx"][1])
    vy_lo, vy_hi = float(ranges["vy"][0]), float(ranges["vy"][1])
    wz_lo, wz_hi = float(ranges["wz"][0]), float(ranges["wz"][1])

    def _clamp(v: float, lo: float, hi: float) -> float:
        return float(max(lo, min(hi, v)))

    stand_h = _clamp(float(in_cfg.get("stand_h", 0.35)), h_lo, h_hi)
    heights = [_clamp(float(x), h_lo, h_hi) for x in in_cfg.get("heights", [0.85 * h_lo + 0.15 * h_hi, 0.15 * h_lo + 0.85 * h_hi])]
    pitches = [_clamp(float(x), p_lo, p_hi) for x in in_cfg.get("pitches", [0.85 * p_hi, 0.85 * p_lo])]

    base: list[dict[str, Any]] = [
        {"id": "cval_stand", "family": "stand", "cmd": [0.0, 0.0, 0.0, stand_h, 0.0]},
        {"id": "cval_height_lo", "family": "height", "cmd": [0.0, 0.0, 0.0, heights[0], 0.0]},
        {"id": "cval_height_hi", "family": "height", "cmd": [0.0, 0.0, 0.0, heights[1], 0.0]},
        {"id": "cval_pitch_pos", "family": "pitch", "cmd": [0.0, 0.0, 0.0, stand_h, pitches[0]]},
        {"id": "cval_pitch_neg", "family": "pitch", "cmd": [0.0, 0.0, 0.0, stand_h, pitches[1]]},
    ]
    if vx_hi > 0.0 or vx_lo < 0.0:
        vx_p, vx_n = in_cfg.get("vx", [0.85 * vx_hi, 0.85 * vx_lo])
        base.append({"id": "cval_vx_pos", "family": "vx", "cmd": [_clamp(float(vx_p), vx_lo, vx_hi), 0.0, 0.0, stand_h, 0.0]})
        base.append({"id": "cval_vx_neg", "family": "vx", "cmd": [_clamp(float(vx_n), vx_lo, vx_hi), 0.0, 0.0, stand_h, 0.0]})
    if vy_hi > 0.0 or vy_lo < 0.0:
        vy_p, vy_n = in_cfg.get("vy", [0.90 * vy_hi, 0.90 * vy_lo])
        base.append({"id": "cval_vy_pos", "family": "vy_pos", "cmd": [0.0, _clamp(float(vy_p), vy_lo, vy_hi), 0.0, stand_h, 0.0]})
        base.append({"id": "cval_vy_neg", "family": "vy_neg", "cmd": [0.0, _clamp(float(vy_n), vy_lo, vy_hi), 0.0, stand_h, 0.0]})
    if wz_hi > 0.0 or wz_lo < 0.0:
        wz_p, wz_n = in_cfg.get("wz", [0.85 * wz_hi, 0.85 * wz_lo])
        base.append({"id": "cval_wz_pos", "family": "wz", "cmd": [0.0, 0.0, _clamp(float(wz_p), wz_lo, wz_hi), stand_h, 0.0]})
        base.append({"id": "cval_wz_neg", "family": "wz", "cmd": [0.0, 0.0, _clamp(float(wz_n), wz_lo, wz_hi), stand_h, 0.0]})

    stage_tag = str(stage_cfg.get("stage_id", "stage")).lower()
    out: list[dict[str, Any]] = []
    for sc in base:
        for seed in (9001, 9002):
            row = dict(sc)
            row["suite_role"] = CURRICULUM_VAL_ROLE
            row["stage_id"] = str(stage_cfg.get("stage_id", ""))
            row["friction_mu"] = 1.0
            row["settle_steps"] = 100
            row["eval_seed"] = seed
            row["case_id"] = f"{stage_tag}_{sc['id']}_s{seed}"
            out.append(row)
    return out


def build_scenario_cmd_schedule(
    scenario: dict[str, Any],
    t_len: int,
    dt: float = 0.02,
) -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    """Return per-step reference `cmd_seq (T, 5)` and explicit `(start, end)` phase windows."""
    cmd = np.asarray(scenario["cmd"], dtype=np.float64)
    fam = str(scenario.get("family", ""))
    seq = np.repeat(cmd[None, :], t_len, axis=0)
    phases: dict[str, tuple[int, int]] = {}

    if fam == "reversal":
        p1 = t_len // 3
        p2 = (2 * t_len) // 3
        seq[p1:p2, 0:3] = -cmd[0:3]
        seq[p2:, 0:3] = 0.0
        phases = {"pos_phase": (0, p1), "neg_phase": (p1, p2), "post_stop": (p2, t_len)}
    elif fam == "height_motion":
        h0 = float(cmd[3])
        h1 = float(scenario.get("h_end", h0))
        s_end = max(2, int(round(0.8 * t_len)))
        seq[:s_end, 3] = np.linspace(h0, h1, s_end)
        seq[s_end:, 3] = h1
        seq[s_end:, 0:3] = 0.0
        phases = {"active_ramp": (0, s_end), "post_stop": (s_end, t_len)}
    elif fam == "sequential":
        sc = scenario.get(
            "seq_cmds",
            {
                "stand_1": [0.0, 0.0, 0.0, cmd[3], 0.0],
                "vx_phase": [cmd[0], 0.0, 0.0, cmd[3], 0.0],
                "vy_phase": [0.0, cmd[1], 0.0, cmd[3], 0.0],
                "wz_phase": [0.0, 0.0, cmd[2], cmd[3], 0.0],
                "stop_phase": [0.0, 0.0, 0.0, cmd[3], 0.0],
            },
        )
        names = ("stand_1", "vx_phase", "vy_phase", "wz_phase", "stop_phase")
        edges = np.linspace(0, t_len, len(names) + 1, dtype=int)
        for i, name in enumerate(names):
            a, b = int(edges[i]), int(edges[i + 1])
            seq[a:b] = np.asarray(sc[name], dtype=np.float64)
            phases[name] = (a, b)
    else:
        s_end = max(2, int(round(0.8 * t_len)))
        seq[s_end:, 0:3] = 0.0
        phases = {"active": (0, s_end), "post_stop": (s_end, t_len)}
    return seq, phases


def _max_consecutive_true(mask: np.ndarray) -> int:
    best = cur = 0
    for v in mask:
        if v:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best

