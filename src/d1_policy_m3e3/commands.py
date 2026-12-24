# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 D1 Policy M3E-3 contributors
"""Pure-BASE keyboard command state machine, telemetry tracker, and preflight helpers.

This module intentionally contains no auxiliary stationkeeping, outer-loop, wheel-lock, or training code.
The command semantics match the frozen M3E-3 training/deployment contract:
  W/S: vx, A/D: vy, Q/E: wz, T/G: height, R/F: pitch;
  Space: zero linear/angular velocity; H: home height/pitch;
  C: camera mode; P: pause; Backspace: reset robot; Escape: quit.
Focus loss immediately clears held keys. Pitch is single-gated by
`clip((h - 0.30) / 0.10, 0, 1)` exactly once.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch

from .interface import (
    DECIMATION,
    SIM_DT,
    STEP_DT,
    W0_VEL_CMD_SCALES,
    map_isaac_to_sm_16,
    sm_proprio_cmd_to_isaac_obs59,
)

WHEEL_NAMES: tuple[str, ...] = ("FL", "FR", "RL", "RR")
FZ_ALERT_THRESHOLD_N: float = 320.0
EVENT_MERGE_GAP_S: float = 0.050
ALERT_HOLD_DISPLAY_S: float = 1.50

MOTION_HOLD_KEYS: frozenset[str] = frozenset({"W", "S", "A", "D", "Q", "E"})
POSTURE_HOLD_KEYS: frozenset[str] = frozenset({"T", "G", "R", "F"})
ALL_HOLD_KEYS: frozenset[str] = MOTION_HOLD_KEYS | POSTURE_HOLD_KEYS
EDGE_KEYS: frozenset[str] = frozenset({"SPACE", "H", "C", "P", "BACKSPACE", "ESCAPE"})
CANONICAL_KEYS: frozenset[str] = ALL_HOLD_KEYS | EDGE_KEYS

KEYBIND_HELP_LINE: str = (
    "W/S:vx A/D:vy Q/E:wz T/G:h R/F:pitch | "
    "Space:ZeroVel H:Home C:Cam P:Pause Bksp:Reset Esc:Quit"
)


def pitch_gate_scalar(target_height_m: float) -> float:
    """Single-gated feasible pitch factor matching the training sampler exactly once."""
    return min(1.0, max(0.0, (float(target_height_m) - 0.30) / 0.10))


def _slew_scalar(cur: float, target: float, max_rate_per_s: float, dt: float) -> float:
    max_delta = max(0.0, float(max_rate_per_s) * float(dt))
    delta = float(target) - float(cur)
    if delta > max_delta:
        return float(cur) + max_delta
    if delta < -max_delta:
        return float(cur) - max_delta
    return float(target)


def _wrap_angle_rad(angle_rad: float) -> float:
    return (float(angle_rad) + math.pi) % (2.0 * math.pi) - math.pi


def quat_wxyz_to_ypr_rad(q_wxyz: np.ndarray) -> tuple[float, float, float]:
    """Convert `(w, x, y, z)` quaternion to `(yaw, pitch, roll)`."""
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return 0.0, 0.0, 0.0
    w, x, y, z = q / n
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    gx, gy, gz = -r20, -r21, -r22
    pitch = math.atan2(gx, math.sqrt(max(1e-12, gy * gy + gz * gz)))
    roll = math.atan2(gy, -gz)
    return yaw, pitch, roll


def wheel_tilt_deg_from_quat_wxyz(q_wxyz_4x4: np.ndarray) -> np.ndarray:
    """Unsigned wheel tilt angle (deg) from the vertical wheel plane (all 4 wheels)."""
    q = np.asarray(q_wxyz_4x4, dtype=np.float64).reshape(4, 4)
    n = np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    qn = q / n
    x, y = qn[:, 1], qn[:, 2]
    az = np.clip(np.abs(1.0 - 2.0 * (x * x + y * y)), 0.0, 1.0)
    return np.degrees(np.arcsin(az))


@dataclass(frozen=True)
class CommandLimits:
    """Unified 5D command ranges and slew-rate limits read from frozen cfg."""

    vx_range: tuple[float, float] = (-0.40, 0.40)
    vy_range: tuple[float, float] = (-0.30, 0.30)
    wz_range: tuple[float, float] = (-0.45, 0.45)
    height_range: tuple[float, float] = (0.28, 0.45)
    pitch_range: tuple[float, float] = (-0.21, 0.21)
    height_default: float = 0.35
    pitch_default: float = 0.0
    vx_slew_rate: float = 0.80
    vy_slew_rate: float = 0.60
    wz_slew_rate: float = 0.90
    height_slew_rate: float = 0.04
    pitch_slew_rate: float = 0.16

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any]) -> "CommandLimits":
        cmd = cfg["commands"]
        return cls(
            vx_range=(float(cmd["lin_vel_x"][0]), float(cmd["lin_vel_x"][1])),
            vy_range=(float(cmd["lin_vel_y"][0]), float(cmd["lin_vel_y"][1])),
            wz_range=(float(cmd["ang_vel_z"][0]), float(cmd["ang_vel_z"][1])),
            height_range=(float(cmd["target_height"][0]), float(cmd["target_height"][1])),
            pitch_range=(float(cmd["target_pitch"][0]), float(cmd["target_pitch"][1])),
            height_default=float(cmd.get("height_reference_m", 0.35)),
            pitch_default=0.0,
            vx_slew_rate=0.80,
            vy_slew_rate=0.60,
            wz_slew_rate=0.90,
            height_slew_rate=float(cmd.get("height_slew_rate_m_s", 0.04)),
            pitch_slew_rate=float(cmd.get("pitch_slew_rate_rad_s", 0.16)),
        )

    def feasible_pitch_bounds(self, height_m: float) -> tuple[float, float]:
        g = pitch_gate_scalar(height_m)
        return (self.pitch_range[0] * g, self.pitch_range[1] * g)


class CommandController:
    """Engine-agnostic 50 Hz keyboard command controller (pure BASE only)."""

    def __init__(self, limits: CommandLimits | None = None) -> None:
        self.limits = limits if limits is not None else CommandLimits()
        self.keys_held: set[str] = set()
        self.focused: bool = True
        self.paused: bool = False
        self.camera_mode: str = "FOLLOW"
        self.reset_requested: bool = False
        self.exit_requested: bool = False
        self.camera_toggled: bool = False
        self.h_target: float = self.limits.height_default
        self.pitch_target: float = self.limits.pitch_default
        self.cmd_5: np.ndarray = np.array(
            [0.0, 0.0, 0.0, self.limits.height_default, self.limits.pitch_default],
            dtype=np.float32,
        )

    def on_key_event(self, token: str, pressed: bool, is_repeat: bool = False) -> None:
        tok = str(token).upper()
        if tok not in CANONICAL_KEYS:
            return
        if not pressed:
            self.keys_held.discard(tok)
            return
        if tok in ALL_HOLD_KEYS:
            self.keys_held.add(tok)
            return
        if is_repeat:
            return
        if tok == "SPACE":
            self.cmd_5[0] = 0.0
            self.cmd_5[1] = 0.0
            self.cmd_5[2] = 0.0
            self.keys_held.difference_update(MOTION_HOLD_KEYS)
        elif tok == "H":
            self.h_target = float(self.limits.height_default)
            self.pitch_target = float(self.limits.pitch_default)
        elif tok == "C":
            self.camera_mode = "FIXED_TOP" if self.camera_mode == "FOLLOW" else "FOLLOW"
            self.camera_toggled = True
        elif tok == "P":
            self.paused = not self.paused
        elif tok == "BACKSPACE":
            self.reset_requested = True
            self.keys_held.clear()
        elif tok == "ESCAPE":
            self.exit_requested = True
            self.keys_held.clear()

    def on_focus_change(self, focused: bool) -> None:
        self.focused = bool(focused)
        if not self.focused:
            self.keys_held.clear()

    def consume_camera_toggle(self) -> bool:
        toggled = self.camera_toggled
        self.camera_toggled = False
        return toggled

    def consume_reset_request(self) -> bool:
        req = self.reset_requested
        self.reset_requested = False
        return req

    def reset_state(self) -> None:
        self.keys_held.clear()
        self.reset_requested = False
        self.paused = False
        self.h_target = float(self.limits.height_default)
        self.pitch_target = float(self.limits.pitch_default)
        self.cmd_5[:] = np.array(
            [0.0, 0.0, 0.0, self.limits.height_default, self.limits.pitch_default],
            dtype=np.float32,
        )

    def step(self, dt: float = STEP_DT) -> np.ndarray:
        if self.paused:
            return self.cmd_5.copy()
        dt_f = max(0.0, float(dt))
        lim = self.limits
        held = self.keys_held if self.focused else set()

        vx_t = (lim.vx_range[1] if "W" in held else 0.0) + (lim.vx_range[0] if "S" in held else 0.0)
        vy_t = (lim.vy_range[1] if "A" in held else 0.0) + (lim.vy_range[0] if "D" in held else 0.0)
        wz_t = (lim.wz_range[1] if "Q" in held else 0.0) + (lim.wz_range[0] if "E" in held else 0.0)

        self.cmd_5[0] = float(np.clip(_slew_scalar(float(self.cmd_5[0]), vx_t, lim.vx_slew_rate, dt_f), lim.vx_range[0], lim.vx_range[1]))
        self.cmd_5[1] = float(np.clip(_slew_scalar(float(self.cmd_5[1]), vy_t, lim.vy_slew_rate, dt_f), lim.vy_range[0], lim.vy_range[1]))
        self.cmd_5[2] = float(np.clip(_slew_scalar(float(self.cmd_5[2]), wz_t, lim.wz_slew_rate, dt_f), lim.wz_range[0], lim.wz_range[1]))

        dh_in = (1 if "T" in held else 0) - (1 if "G" in held else 0)
        if dh_in != 0:
            self.h_target = float(np.clip(self.h_target + dh_in * lim.height_slew_rate * dt_f, lim.height_range[0], lim.height_range[1]))
        h_next = float(np.clip(_slew_scalar(float(self.cmd_5[3]), self.h_target, lim.height_slew_rate, dt_f), lim.height_range[0], lim.height_range[1]))
        self.cmd_5[3] = h_next

        p_feas_lo, p_feas_hi = lim.feasible_pitch_bounds(h_next)
        dp_in = (1 if "R" in held else 0) - (1 if "F" in held else 0)
        if dp_in != 0:
            self.pitch_target = float(np.clip(self.pitch_target + dp_in * lim.pitch_slew_rate * dt_f, p_feas_lo, p_feas_hi))
        else:
            self.pitch_target = float(np.clip(self.pitch_target, p_feas_lo, p_feas_hi))
        p_next = float(np.clip(_slew_scalar(float(self.cmd_5[4]), self.pitch_target, lim.pitch_slew_rate, dt_f), p_feas_lo, p_feas_hi))
        self.cmd_5[4] = p_next
        return self.cmd_5.copy()


class TelemetryTracker:
    """200 Hz contact-peak / >320 N alert tracker and terminal formatter."""

    def __init__(self, fz_alert_threshold_n: float = FZ_ALERT_THRESHOLD_N) -> None:
        self.fz_alert_threshold_n = float(fz_alert_threshold_n)
        self.reset_count = 0
        self.total_env_steps = 0
        self.total_substeps = 0
        self.reset(increment_count=False)

    def reset(self, increment_count: bool = True) -> None:
        if increment_count:
            self.reset_count += 1
        self.sim_time_s = 0.0
        self.step_count = 0
        self.substep_count = 0
        self.peak_fz_n = 0.0
        self.peak_fz_wheel = "-"
        self.peak_fz_time_s = 0.0
        self.gt320_event_count = 0
        self.gt320_substep_count = 0
        self._last_gt320_sample_time_s = -1e9
        self.last_gt320_alert_time_s = -1e9
        self._step_fz_max_4 = np.zeros(4, dtype=np.float64)
        self._step_nw_max = 0.0
        self.current_fz_4 = np.zeros(4, dtype=np.float64)
        self.current_nonwheel_fz = 0.0
        self.current_tilt_deg_4 = np.zeros(4, dtype=np.float64)
        self.current_pos_w = np.zeros(3, dtype=np.float64)
        self.current_yaw_deg = 0.0
        self.current_actual_5d = np.zeros(5, dtype=np.float64)
        self.current_cmd_5d = np.array([0.0, 0.0, 0.0, 0.35, 0.0], dtype=np.float64)
        self.rtf_ema = 1.0

    def update_substep(self, fz_4: np.ndarray, nonwheel_fz: float, sim_time_s: float | None = None) -> None:
        self.substep_count += 1
        self.total_substeps += 1
        t_s = float(sim_time_s) if sim_time_s is not None else self.substep_count * SIM_DT
        self.sim_time_s = t_s
        fz = np.asarray(fz_4, dtype=np.float64).reshape(4)
        nw = float(nonwheel_fz)
        self._step_fz_max_4 = np.maximum(self._step_fz_max_4, fz)
        self._step_nw_max = max(self._step_nw_max, nw)
        w_idx = int(np.argmax(fz))
        fz_max = float(fz[w_idx])
        if fz_max > self.peak_fz_n:
            self.peak_fz_n = fz_max
            self.peak_fz_wheel = WHEEL_NAMES[w_idx]
            self.peak_fz_time_s = t_s
        if fz_max > self.fz_alert_threshold_n:
            self.gt320_substep_count += 1
            if (t_s - self._last_gt320_sample_time_s) >= EVENT_MERGE_GAP_S:
                self.gt320_event_count += 1
            self._last_gt320_sample_time_s = t_s
            self.last_gt320_alert_time_s = t_s

    def update_step(
        self,
        *,
        cmd_5d: np.ndarray,
        actual_5d: np.ndarray,
        tilt_deg_4: np.ndarray,
        pos_w: np.ndarray,
        yaw_deg: float,
        rtf_inst: float | None = None,
    ) -> None:
        self.step_count += 1
        self.total_env_steps += 1
        self.current_cmd_5d = np.asarray(cmd_5d, dtype=np.float64).reshape(5).copy()
        self.current_actual_5d = np.asarray(actual_5d, dtype=np.float64).reshape(5).copy()
        self.current_tilt_deg_4 = np.asarray(tilt_deg_4, dtype=np.float64).reshape(4).copy()
        self.current_pos_w = np.asarray(pos_w, dtype=np.float64).reshape(3).copy()
        self.current_yaw_deg = float(yaw_deg)
        self.current_fz_4 = self._step_fz_max_4.copy()
        self.current_nonwheel_fz = float(self._step_nw_max)
        self._step_fz_max_4.fill(0.0)
        self._step_nw_max = 0.0
        if rtf_inst is not None and math.isfinite(rtf_inst):
            self.rtf_ema = float(rtf_inst) if self.step_count == 1 else (0.9 * self.rtf_ema + 0.1 * float(rtf_inst))

    def has_exceeded_320(self) -> bool:
        return self.peak_fz_n > self.fz_alert_threshold_n

    def is_alert_active(self) -> bool:
        return (
            float(np.max(self.current_fz_4)) > self.fz_alert_threshold_n
            or (self.sim_time_s - self.last_gt320_alert_time_s) <= ALERT_HOLD_DISPLAY_S
        )

    def format_terminal_line(self, controller: CommandController, engine_name: str) -> str:
        c = self.current_cmd_5d
        a = self.current_actual_5d
        fz = self.current_fz_4
        tl = self.current_tilt_deg_4
        pw = self.current_pos_w
        alert = " [ALERT >320N!]" if self.is_alert_active() else ""
        st = "PAUSE" if controller.paused else "RUN"
        return (
            f"[{engine_name}|{st}|BASE|t={self.sim_time_s:5.1f}s] "
            f"cmd/act vx={c[0]:+.2f}/{a[0]:+.2f} vy={c[1]:+.2f}/{a[1]:+.2f} "
            f"wz={c[2]:+.2f}/{a[2]:+.2f} h={c[3]:.2f}/{a[3]:.2f} "
            f"p={math.degrees(c[4]):+.1f}/{math.degrees(a[4]):+.1f}d | "
            f"Fz=[{fz[0]:.0f},{fz[1]:.0f},{fz[2]:.0f},{fz[3]:.0f}] pk={self.peak_fz_n:.0f}N({self.peak_fz_wheel}@{self.peak_fz_time_s:.2f}s) | "
            f"tilt=[{tl[0]:.1f},{tl[1]:.1f},{tl[2]:.1f},{tl[3]:.1f}]d | "
            f"pos=({pw[0]:+.2f},{pw[1]:+.2f},{pw[2]:.2f}) yaw={self.current_yaw_deg:+.1f}d | "
            f"RTF={self.rtf_ema:.2f}x{alert}"
        )

    def to_summary_dict(self, engine_name: str) -> dict[str, Any]:
        return {
            "engine": engine_name,
            "mode": "BASE",
            "sim_time_s": round(self.sim_time_s, 4),
            "step_count_50hz": int(self.step_count),
            "substep_count_200hz": int(self.substep_count),
            "total_env_steps_50hz": int(self.total_env_steps),
            "total_substeps_200hz": int(self.total_substeps),
            "reset_count": int(self.reset_count),
            "peak_fz_n": round(self.peak_fz_n, 2),
            "peak_fz_wheel": self.peak_fz_wheel,
            "peak_fz_time_s": round(self.peak_fz_time_s, 4),
            "gt320_event_count": int(self.gt320_event_count),
            "gt320_substep_count": int(self.gt320_substep_count),
            "fz_alert_threshold_n": self.fz_alert_threshold_n,
        }


def build_probe_obs59() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic 4-case probe set shared by preflight and tests.

    Returns `(obs59, proprio54, cmd5)` all float32 on CPU.
    """
    obs59 = torch.zeros((4, 59), dtype=torch.float32)
    obs59[:, 5] = -1.0  # gravity [0, 0, -1]
    obs59[0, 57:59] = torch.tensor([0.35, 0.0])  # stand
    obs59[1, 6:9] = torch.tensor([0.0, 0.25 * W0_VEL_CMD_SCALES[1], 0.0])
    obs59[1, 57:59] = torch.tensor([0.35, 0.0])  # vy+
    obs59[2, 57:59] = torch.tensor([0.40, 0.174533])  # +10 deg
    obs59[3, 57:59] = torch.tensor([0.40, -0.174533])  # -10 deg
    p_sm = torch.zeros((4, 54), dtype=torch.float32)
    c_sm = torch.zeros((4, 5), dtype=torch.float32)
    c_sm[0] = torch.tensor([0.0, 0.0, 0.0, 0.35, 0.0])
    c_sm[1] = torch.tensor([0.0, 0.25, 0.0, 0.35, 0.0])
    c_sm[2] = torch.tensor([0.0, 0.0, 0.0, 0.40, 0.174533])
    c_sm[3] = torch.tensor([0.0, 0.0, 0.0, 0.40, -0.174533])
    p_sm[:, 2] = -1.0
    return obs59, p_sm, c_sm


def build_preflight_summary(
    *,
    engine: str,
    cfg: dict[str, Any],
    cfg_sha: str,
    actor: Any,
    actor_sha: str,
    limits: CommandLimits,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """CPU-only 59D->16D parity and command-controller smoke check for preflight JSON."""
    obs59, p_sm, c_sm = build_probe_obs59()
    with torch.no_grad():
        act_isaac = actor.act_inference(obs59)
        obs59_rt = sm_proprio_cmd_to_isaac_obs59(p_sm, c_sm)
        act_sm_via_isaac = map_isaac_to_sm_16(actor.act_inference(obs59_rt))
        act_sm_direct = actor.forward_sm(p_sm.unsqueeze(1), c_sm).clamp(actor._act_lo_sm, actor._act_hi_sm)
        max_parity_diff = float((act_sm_via_isaac - act_sm_direct).abs().max().item())
        obs_rt_diff = float((obs59_rt - obs59).abs().max().item())
    if not (torch.isfinite(act_isaac).all().item() and max_parity_diff < 1e-5 and obs_rt_diff < 1e-6):
        raise RuntimeError(f"PREFLIGHT_PARITY_FAIL: obs_rt_diff={obs_rt_diff}, act_parity_diff={max_parity_diff}")

    ctrl = CommandController(limits)
    init_cmd = ctrl.step(STEP_DT)
    ctrl.on_key_event("W", True)
    ctrl.on_key_event("A", True)
    moved = ctrl.step(STEP_DT)
    ctrl.on_focus_change(False)
    after_focus_loss = ctrl.step(STEP_DT)
    ctrl.on_focus_change(True)
    ctrl.on_key_event("W", False)
    ctrl.on_key_event("A", False)
    ctrl.on_key_event("SPACE", True)
    zeroed = ctrl.step(STEP_DT)

    out: dict[str, Any] = {
        "schema": "d1-policy-m3e3-preflight-v1",
        "engine": engine,
        "status": "CPU_PREFLIGHT_PASS",
        "mode": "BASE_ONLY",
        "pure_base_only": True,
        "auxiliary_outer_loop_included": False,
        "gpu_used": False,
        "cuda_initialized": bool(torch.cuda.is_available() and torch.cuda.is_initialized()),
        "cfg_sha256": cfg_sha,
        "actor_deploy_sha256": actor_sha,
        "obs_dim_59_roundtrip_max_diff": round(obs_rt_diff, 10),
        "act_sm_vs_isaac_max_diff": round(max_parity_diff, 10),
        "act_probe_abs_max": round(float(act_isaac.abs().max().item()), 6),
        "physics_hz": int(round(1.0 / SIM_DT)),
        "control_hz": int(round(1.0 / STEP_DT)),
        "decimation": int(DECIMATION),
        "fz_alert_threshold_n": FZ_ALERT_THRESHOLD_N,
        "command_limits": {
            "vx_range": list(limits.vx_range),
            "vy_range": list(limits.vy_range),
            "wz_range": list(limits.wz_range),
            "height_range": list(limits.height_range),
            "pitch_range": list(limits.pitch_range),
            "height_default": limits.height_default,
            "pitch_default": limits.pitch_default,
            "vx_slew_rate": limits.vx_slew_rate,
            "vy_slew_rate": limits.vy_slew_rate,
            "wz_slew_rate": limits.wz_slew_rate,
            "height_slew_rate": limits.height_slew_rate,
            "pitch_slew_rate": limits.pitch_slew_rate,
        },
        "controller_smoke": {
            "init_cmd": [round(float(x), 6) for x in init_cmd],
            "moved_cmd": [round(float(x), 6) for x in moved],
            "after_focus_loss_cmd": [round(float(x), 6) for x in after_focus_loss],
            "zeroed_cmd": [round(float(x), 6) for x in zeroed],
        },
        "keybindings": KEYBIND_HELP_LINE,
        "training_authorized": False,
        "hardware_authorized": False,
        "heldout_112_used": False,
        "chassis_qualification": "HOLD",
        "baseline_id": str(cfg.get("baseline_id", "DynaMimic-D1 COMFix+WM-V1")),
    }
    if extra:
        out.update(extra)
    return out
