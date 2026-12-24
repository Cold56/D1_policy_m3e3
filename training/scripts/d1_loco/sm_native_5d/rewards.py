"""Clean, strictly Markovian, differentiable 5D locomotion reward for SM-Native-5D-B0.

Design principles (grounded in official D1_W0_5D_REWARD_CFG + FLORES/RFM/Wheel-Legged-Gym):
- Zero historical failed Pure-5D reward terms (NO yaw_des leak, NO 50-step boxcar, NO 250 N c_load,
  NO micro_enhanced_kernel deadzone, NO p_leg_effort_std fighting leg lifting).
- Zero gait prescription (no forced frequency, no forced air_time, no always-4-wheels constraint).
- Decoupled smooth exp tracking for vx, vy, wz, h, pitch with strictly non-zero gradient at v=0.
- Single-gated p_exec = p_raw * clip((h_cmd - 0.30)/0.10, 0, 1) applied ONCE (fixes CONFLICT-01).
- Smooth speed-gated posture protection: releases symmetry constraint during active vy/wz stepping
  so lateral lifting & turning are never fought, while preventing 22-31 deg splay at stand/straight.
- Exact analytical PD/wheel torque & power regularization (zero learned Fz head).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .interface import (
    ISAAC_LEG_INDICES,
    SM_TO_ISAAC,
    SUPERMIMIC_D1_ROOT,
    W0_ACTION_OFFSET_SM,
    W0_ACTION_SCALE_SM,
    W0_DEFAULT_Q_ISAAC,
    W0_HIP_KD,
    W0_HIP_KP,
    W0_ISAAC_WHEEL_INDICES,
    W0_LEG_EFFORT_LIMIT,
    W0_THIGH_CALF_KD,
    W0_THIGH_CALF_KP,
    W0_WHEEL_EFFORT_LIMIT,
    W0_WHEEL_KD,
    W0_WHEEL_RADIUS_M,
    mirror_action_sm_16,
    mirror_cmd_5,
    mirror_rep_state_42,
    w0_actuator_torques_isaac,
)

DEFAULT_W0_XML = Path(__file__).resolve().parents[4] / "assets/robot/mjlab/d1_w0_robot.xml"
LEG_ORDER = ("FL", "FR", "RL", "RR")
# COM-centered natural foot rectangle in upright base frame (x_mid=+0.0025m ~= x_COM=+0.00271m).
# Derived from d1_w0_robot.xml kinematics; matches R3_V4_LOCK_S3_stand_hold_h035_t3.0s.png silhouette
# across h in [0.28, 0.45] m without locking wheels or fixing joint angles.
W0_FOOT_STANCE_X_REF: tuple[float, float, float, float] = (0.190, 0.190, -0.185, -0.185)
W0_FOOT_STANCE_Y_REF: tuple[float, float, float, float] = (0.2203, -0.2203, 0.2203, -0.2203)


def _quat_wxyz_to_mat_np(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rodrigues_z(theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta)
    s = torch.sin(theta)
    z = torch.zeros_like(theta)
    o = torch.ones_like(theta)
    return torch.stack(
        [
            torch.stack([c, -s, z], dim=-1),
            torch.stack([s, c, z], dim=-1),
            torch.stack([z, z, o], dim=-1),
        ],
        dim=-2,
    )


class NativeW0WheelKinematics(nn.Module):
    """Differentiable PyTorch FK for W0 wheel axes in base_link frame (reads d1_w0_robot.xml)."""

    def __init__(self, xml_path: Path = DEFAULT_W0_XML) -> None:
        super().__init__()
        tree = ET.parse(xml_path)
        base = tree.getroot().find(".//body[@name='base_link']")
        assert base is not None, f"base_link not found in {xml_path}"
        r0 = np.empty((4, 4, 3, 3), dtype=np.float64)
        t0 = np.empty((4, 4, 3), dtype=np.float64)
        for li, leg in enumerate(LEG_ORDER):
            cur = base
            for mi, sfx in enumerate(("hip", "thigh", "calf", "foot")):
                b = cur.find(f"body[@name='{leg}_{sfx}']")
                assert b is not None, f"{leg}_{sfx} missing in {xml_path}"
                pos = np.fromstring(b.attrib.get("pos", "0 0 0"), sep=" ")
                quat = np.fromstring(b.attrib.get("quat", "1 0 0 0"), sep=" ")
                r0[li, mi] = _quat_wxyz_to_mat_np(quat)
                t0[li, mi] = pos
                cur = b
        self.register_buffer("r0", torch.from_numpy(r0.astype(np.float32)))
        self.register_buffer("t0", torch.from_numpy(t0.astype(np.float32)))
        # Pre-registered CUDA-Graph-safe constant buffers (zero CPU->GPU copies during capture).
        self.register_buffer("eye3", torch.eye(3, dtype=torch.float32), persistent=False)
        self.register_buffer("leg_idx", torch.tensor(ISAAC_LEG_INDICES, dtype=torch.long), persistent=False)
        self.register_buffer("wheel_idx", torch.tensor(W0_ISAAC_WHEEL_INDICES, dtype=torch.long), persistent=False)
        self.register_buffer("foot_x_ref_h", torch.tensor(W0_FOOT_STANCE_X_REF, dtype=torch.float32), persistent=False)
        self.register_buffer("foot_y_ref_h", torch.tensor(W0_FOOT_STANCE_Y_REF, dtype=torch.float32), persistent=False)
        self.register_buffer("sm_to_isaac_idx", torch.tensor(SM_TO_ISAAC, dtype=torch.long), persistent=False)
        self.register_buffer("scale_sm", torch.tensor(W0_ACTION_SCALE_SM, dtype=torch.float32), persistent=False)
        self.register_buffer("offset_sm", torch.tensor(W0_ACTION_OFFSET_SM, dtype=torch.float32), persistent=False)
        kp_leg = (W0_HIP_KP, W0_THIGH_CALF_KP, W0_THIGH_CALF_KP, 0.0)
        kd_leg = (W0_HIP_KD, W0_THIGH_CALF_KD, W0_THIGH_CALF_KD, W0_WHEEL_KD)
        self.register_buffer("kp_isaac", torch.tensor(kp_leg * 4, dtype=torch.float32), persistent=False)
        self.register_buffer("kd_isaac", torch.tensor(kd_leg * 4, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "eff_isaac",
            torch.tensor((W0_LEG_EFFORT_LIMIT, W0_LEG_EFFORT_LIMIT, W0_LEG_EFFORT_LIMIT, W0_WHEEL_EFFORT_LIMIT) * 4, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "is_wheel_isaac",
            torch.tensor((False, False, False, True) * 4, dtype=torch.bool),
            persistent=False,
        )

    def forward(self, q_leg_12: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = q_leg_12.shape[0]
        q4 = q_leg_12.reshape(B, 4, 3)
        r0 = self.r0
        t0 = self.t0
        eye3 = self.eye3
        if r0.device != q_leg_12.device or r0.dtype != q_leg_12.dtype:
            r0 = r0.to(device=q_leg_12.device, dtype=q_leg_12.dtype)
            t0 = t0.to(device=q_leg_12.device, dtype=q_leg_12.dtype)
            eye3 = eye3.to(device=q_leg_12.device, dtype=q_leg_12.dtype)
        R_cur = eye3.view(1, 1, 3, 3).expand(B, 4, 3, 3)
        p_cur = torch.zeros((B, 4, 3), device=q_leg_12.device, dtype=q_leg_12.dtype)
        for mi in range(3):
            p_cur = p_cur + torch.einsum("blij,blj->bli", R_cur, t0[:, mi, :].unsqueeze(0))
            R_cur = torch.matmul(R_cur, torch.matmul(r0[:, mi, :, :].unsqueeze(0), _rodrigues_z(q4[:, :, mi])))
        p_w = p_cur + torch.einsum("blij,blj->bli", R_cur, t0[:, 3, :].unsqueeze(0))
        R_f = torch.matmul(R_cur, r0[:, 3, :, :].unsqueeze(0))
        ax_w = R_f[..., :, 2]
        ax_w = ax_w / torch.linalg.norm(ax_w, dim=-1, keepdim=True).clamp_min(1e-12)
        return p_w, ax_w

    def forward_with_vel(
        self, q_leg_12: torch.Tensor, dq_leg_12: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact differentiable FK + geometric Jacobian wheel-center velocity in base_link frame."""
        B = q_leg_12.shape[0]
        q4 = q_leg_12.reshape(B, 4, 3)
        dq4 = dq_leg_12.reshape(B, 4, 3)
        r0 = self.r0
        t0 = self.t0
        eye3 = self.eye3
        if r0.device != q_leg_12.device or r0.dtype != q_leg_12.dtype:
            r0 = r0.to(device=q_leg_12.device, dtype=q_leg_12.dtype)
            t0 = t0.to(device=q_leg_12.device, dtype=q_leg_12.dtype)
            eye3 = eye3.to(device=q_leg_12.device, dtype=q_leg_12.dtype)
        R_cur = eye3.view(1, 1, 3, 3).expand(B, 4, 3, 3)
        p_cur = torch.zeros((B, 4, 3), device=q_leg_12.device, dtype=q_leg_12.dtype)
        p_joints: list[torch.Tensor] = []
        u_joints: list[torch.Tensor] = []
        for mi in range(3):
            p_cur = p_cur + torch.einsum("blij,blj->bli", R_cur, t0[:, mi, :].unsqueeze(0))
            R_cur = torch.matmul(R_cur, r0[:, mi, :, :].unsqueeze(0))
            p_joints.append(p_cur)
            u_joints.append(R_cur[..., :, 2])
            R_cur = torch.matmul(R_cur, _rodrigues_z(q4[:, :, mi]))
        p_w = p_cur + torch.einsum("blij,blj->bli", R_cur, t0[:, 3, :].unsqueeze(0))
        R_f = torch.matmul(R_cur, r0[:, 3, :, :].unsqueeze(0))
        ax_w = R_f[..., :, 2]
        ax_w = ax_w / torch.linalg.norm(ax_w, dim=-1, keepdim=True).clamp_min(1e-12)
        v_leg = torch.zeros_like(p_w)
        for mi in range(3):
            v_leg = v_leg + torch.cross(u_joints[mi], p_w - p_joints[mi], dim=-1) * dq4[:, :, mi : mi + 1]
        return p_w, ax_w, v_leg


def single_pitch_gate(h_cmd: torch.Tensor) -> torch.Tensor:
    return ((h_cmd - 0.30) / 0.10).clamp(0.0, 1.0)


def extract_p_exec_once(cmd_5d: torch.Tensor, *, command_already_gated: bool) -> torch.Tensor:
    """Single pitch gate contract (prevents CONFLICT-01 double gating p_raw * gate^2)."""
    if command_already_gated:
        return cmd_5d[..., 4]
    return cmd_5d[..., 4] * single_pitch_gate(cmd_5d[..., 3])


def actual_pitch_from_gravity(g_b: torch.Tensor) -> torch.Tensor:
    return torch.atan2(
        g_b[..., 0],
        torch.sqrt((g_b[..., 1].square() + g_b[..., 2].square()).clamp_min(1e-12)),
    )


def upright_gate_07(g_b: torch.Tensor) -> torch.Tensor:
    return torch.clamp(-g_b[..., 2], 0.0, 0.7) / 0.7


def upright_gate_10(g_b: torch.Tensor) -> torch.Tensor:
    return torch.clamp(-g_b[..., 2], 0.0, 1.0)


def compute_w0_foot_stance_ref_b(
    h_cmd: torch.Tensor,
    p_exec: torch.Tensor,
    x_ref_h: torch.Tensor,
    y_ref_h: torch.Tensor,
    wheel_radius: float = W0_WHEEL_RADIUS_M,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Height- & pitch-adaptive foot center reference in base_link frame (pure geometry, zero Fz)."""
    dz = h_cmd - float(wheel_radius)
    cp = torch.cos(p_exec).unsqueeze(-1)
    sp = torch.sin(p_exec).unsqueeze(-1)
    xr = x_ref_h.unsqueeze(0) if x_ref_h.ndim == 1 else x_ref_h
    yr = y_ref_h.unsqueeze(0) if y_ref_h.ndim == 1 else y_ref_h
    x_b_ref = cp * xr + sp * dz.unsqueeze(-1)
    y_b_ref = yr.expand_as(x_b_ref)
    z_b_ref = sp * xr - cp * dz.unsqueeze(-1)
    return x_b_ref, y_b_ref, z_b_ref


def _smooth_abs(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return torch.sqrt(torch.square(x) + eps)


def _soft_cap_sq(u: torch.Tensor, cap: float) -> torch.Tensor:
    """C^inf bounded quadratic: u^2 near 0, smoothly saturating to `cap` as |u|->inf."""
    u2 = torch.square(u)
    return u2 / (1.0 + u2 / float(cap))


def _soft_cap_lin(u: torch.Tensor, cap: float) -> torch.Tensor:
    """Smooth bounded monotone map for non-negative u: ~u near 0, saturating to `cap`."""
    return u / (1.0 + u / float(cap))


def _default_reward_weights() -> dict[str, float]:
    return {
        "track_lin_vel_x": 1.5,
        "track_lin_vel_y": 2.0,
        "track_ang_vel": 1.5,
        "track_height": 2.5,
        "track_pitch": 1.5,
        "orientation_target": -1.0,
        "lin_vel_z": -1.5,
        "ang_vel_xy": -0.05,
        "action_rate": -0.01,
        "dof_pos_limits": -10.0,
        "stand_still_vel": -0.5,
        "posture_lr_symmetry": -0.3,
        "posture_wheel_tilt": -0.6,
        "joint_torques_l2": -2.0e-5,
        "joint_power": -1.0e-4,
        # B1/B2/B3 extensions default strictly to 0.0 so historical configs stay bit-identical!
        "alive_upright": 0.0,
        "foot_stance_x": 0.0,
        "foot_stance_y": 0.0,
        "foot_excess_lift": 0.0,
        "stop_foot_settle": 0.0,
        "wheel_kinematic_consistency": 0.0,
        "wheel_lat_scrub_proxy": 0.0,
        "wheel_action_saturation": 0.0,
        "stand_still_wheel_vel": 0.0,
        "leg_vel_l2": 0.0,
        # B3 refinement extensions (default strictly 0.0 => bit-identical B0/B1/B2)
        "foot_touchdown_vel": 0.0,
        "zero_cmd_axis_drift": 0.0,
    }


@dataclass
class Native5DRewardCfg:
    weights: dict[str, float] = field(default_factory=_default_reward_weights)
    lin_vel_x_sigma_sq: float = 0.25
    lin_vel_y_sigma_sq: float = 0.25
    ang_vel_sigma_sq: float = 0.0625  # (0.25 rad/s)^2
    height_sigma_wide: float = 0.08
    height_sigma_tight: float = 0.025
    pitch_sigma: float = 0.05
    sym_gate_vy_scale: float = 0.04
    sym_gate_wz_scale: float = 0.08
    sym_deadband_rad: float = 0.04
    tilt_deadband_still_deg: float = 4.0
    tilt_deadband_active_deg: float = 10.0
    tilt_norm_deg: float = 15.0
    tilt_norm_active_deg: float | None = None
    command_already_gated: bool = True
    # B1 geometric stance & wheel-kinematics hyperparameters (WM-observable only, zero Fz).
    foot_x_ref_h: tuple[float, float, float, float] = W0_FOOT_STANCE_X_REF
    foot_y_ref_h: tuple[float, float, float, float] = W0_FOOT_STANCE_Y_REF
    foot_x_db_still_m: float = 0.030
    foot_x_db_active_m: float = 0.060
    foot_x_norm_m: float = 0.10
    foot_y_db_still_m: float = 0.025
    foot_y_db_active_m: float = 0.100
    foot_y_norm_m: float = 0.08
    foot_excess_lift_cap_m: float = 0.065
    foot_excess_lift_norm_m: float = 0.05
    stop_foot_settle_db_m: float = 0.008
    stop_foot_settle_norm_m: float = 0.02
    wheel_kin_margin_m_s: float = 0.12
    wheel_kin_margin_active_m_s: float | None = None
    wheel_kin_vy_release: bool = False
    wheel_kin_vy_scale: float = 0.08
    wheel_kin_norm_m_s: float = 0.30
    wheel_action_sat_thresh: float = 4.0
    # Smooth bounded penalties + geometric lateral-scrub proxy (strictly kinematic, NEVER Fz!).
    use_bounded_b1_penalties: bool = False
    lat_scrub_z_mid_m: float = 0.012
    lat_scrub_z_temp_m: float = 0.004
    lat_scrub_db_m_s: float = 0.04
    lat_scrub_yaw_margin: float = 1.05
    lat_scrub_norm_m_s: float = 0.20
    # Optional smooth linear curriculum for wheel_lat_scrub_proxy (0,0 => disabled, always 1.0).
    lat_scrub_curriculum_start_iter: int = 0
    lat_scrub_curriculum_end_iter: int = 0
    # B3 refinement parameters (all default-off / zero-weight => B0/B1/B2 bit-identical).
    # P0: near-ground downward wheel-center velocity damping (strictly WM-observable, zero Fz, zero lift ban).
    touchdown_z_mid_m: float = 0.045
    touchdown_z_temp_m: float = 0.012
    touchdown_v_db_m_s: float = 0.30
    touchdown_v_norm_m_s: float = 0.60
    # P1: per-axis zero-command pseudo-Huber drift penalty (strictly Markovian, deploy-obs compatible).
    zero_axis_v_delta_m_s: float = 0.02
    zero_axis_v_scale_m_s: float = 0.08
    zero_axis_wz_delta_rad_s: float = 0.015
    zero_axis_wz_scale_rad_s: float = 0.06
    # P2: decouple wz from straight_gate in wheel_kinematic_consistency + true axle/Jacobian + low-clearance weight.
    wheel_kin_decouple_wz: bool = False
    wheel_kin_use_true_axle_jac: bool = False
    wheel_kin_margin_air_m_s: float = 0.45
    wheel_kin_air_weight: float = 0.25
    # M3C refinement parameters (all default-off / None => B0/B1/B2/B3/B2-WMV1 BIT-IDENTICAL 0.0 diff).
    # M3C-P0: bounded smooth pseudo-Huber stillness penalty for hold/stop-tail drift (zero change when still=0).
    still_use_huber: bool = False
    still_vel_delta_m_s: float = 0.015
    still_vel_scale_m_s: float = 0.08
    still_wheel_delta_m_s: float = 0.02
    still_wheel_scale_m_s: float = 0.10
    # M3C-P1: decouple wz from posture_wheel_tilt & gate vy tilt relaxation by clearance w_low(z_clear).
    wheel_tilt_clearance_gated: bool = False
    tilt_deadband_vy_low_deg: float = 3.5
    tilt_norm_vy_low_deg: float = 8.0
    # M3C-P2: dual-sigma track_pitch (prevents gradient vanishing at +-10..18 deg while keeping fine precision).
    pitch_sigma_wide: float | None = None
    pitch_wide_share: float = 0.4

    def has_b1_terms(self) -> bool:
        b1_keys = (
            "alive_upright",
            "foot_stance_x",
            "foot_stance_y",
            "foot_excess_lift",
            "stop_foot_settle",
            "wheel_kinematic_consistency",
            "wheel_lat_scrub_proxy",
            "wheel_action_saturation",
            "stand_still_wheel_vel",
            "leg_vel_l2",
            "foot_touchdown_vel",
            "zero_cmd_axis_drift",
        )
        return any(float(self.weights.get(k, 0.0)) != 0.0 for k in b1_keys)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None, *, command_already_gated: bool | None = None) -> "Native5DRewardCfg":
        if not raw:
            return cls(command_already_gated=True if command_already_gated is None else command_already_gated)
        known_weights = set(_default_reward_weights().keys())
        known_fields = {
            "weights",
            "lin_vel_x_sigma_sq",
            "lin_vel_y_sigma_sq",
            "ang_vel_sigma_sq",
            "height_sigma_wide",
            "height_sigma_tight",
            "pitch_sigma",
            "sym_gate_vy_scale",
            "sym_gate_wz_scale",
            "sym_deadband_rad",
            "tilt_deadband_still_deg",
            "tilt_deadband_active_deg",
            "tilt_norm_deg",
            "tilt_norm_active_deg",
            "command_already_gated",
            "foot_x_ref_h",
            "foot_y_ref_h",
            "foot_x_db_still_m",
            "foot_x_db_active_m",
            "foot_x_norm_m",
            "foot_y_db_still_m",
            "foot_y_db_active_m",
            "foot_y_norm_m",
            "foot_excess_lift_cap_m",
            "foot_excess_lift_norm_m",
            "stop_foot_settle_db_m",
            "stop_foot_settle_norm_m",
            "wheel_kin_margin_m_s",
            "wheel_kin_margin_active_m_s",
            "wheel_kin_vy_release",
            "wheel_kin_vy_scale",
            "wheel_kin_norm_m_s",
            "wheel_action_sat_thresh",
            "use_bounded_b1_penalties",
            "lat_scrub_z_mid_m",
            "lat_scrub_z_temp_m",
            "lat_scrub_db_m_s",
            "lat_scrub_yaw_margin",
            "lat_scrub_norm_m_s",
            "lat_scrub_curriculum_start_iter",
            "lat_scrub_curriculum_end_iter",
            "touchdown_z_mid_m",
            "touchdown_z_temp_m",
            "touchdown_v_db_m_s",
            "touchdown_v_norm_m_s",
            "zero_axis_v_delta_m_s",
            "zero_axis_v_scale_m_s",
            "zero_axis_wz_delta_rad_s",
            "zero_axis_wz_scale_rad_s",
            "wheel_kin_decouple_wz",
            "wheel_kin_use_true_axle_jac",
            "wheel_kin_margin_air_m_s",
            "wheel_kin_air_weight",
            "still_use_huber",
            "still_vel_delta_m_s",
            "still_vel_scale_m_s",
            "still_wheel_delta_m_s",
            "still_wheel_scale_m_s",
            "wheel_tilt_clearance_gated",
            "tilt_deadband_vy_low_deg",
            "tilt_norm_vy_low_deg",
            "pitch_sigma_wide",
            "pitch_wide_share",
        }
        unknown_top = sorted(set(raw.keys()) - known_fields)
        if unknown_top:
            raise ValueError(f"Unknown Native5DRewardCfg keys: {unknown_top}")
        merged_weights = _default_reward_weights()
        if "weights" in raw and raw["weights"] is not None:
            unknown_w = sorted(set(raw["weights"].keys()) - known_weights)
            if unknown_w:
                raise ValueError(f"Unknown Native5DRewardCfg weight keys: {unknown_w}")
            for k, v in raw["weights"].items():
                merged_weights[k] = float(v)
        kwargs: dict[str, Any] = {"weights": merged_weights}
        for k, v in raw.items():
            if k == "weights":
                continue
            if k in ("foot_x_ref_h", "foot_y_ref_h"):
                if len(v) != 4:
                    raise ValueError(f"{k} must have length 4, got {len(v)}")
                kwargs[k] = tuple(float(x) for x in v)
            elif k in (
                "command_already_gated",
                "use_bounded_b1_penalties",
                "wheel_kin_vy_release",
                "wheel_kin_decouple_wz",
                "wheel_kin_use_true_axle_jac",
                "still_use_huber",
                "wheel_tilt_clearance_gated",
            ):
                kwargs[k] = bool(v)
            elif k in ("lat_scrub_curriculum_start_iter", "lat_scrub_curriculum_end_iter"):
                kwargs[k] = int(v)
            elif k in ("wheel_kin_margin_active_m_s", "tilt_norm_active_deg", "pitch_sigma_wide"):
                kwargs[k] = None if v is None else float(v)
            else:
                kwargs[k] = float(v)
        if command_already_gated is not None:
            kwargs["command_already_gated"] = bool(command_already_gated)
        return cls(**kwargs)

    def max_positive_step_rate(self) -> float:
        return sum(float(v) for v in self.weights.values() if float(v) > 0.0)


def compute_lat_scrub_curriculum_scale(iteration: int, cfg: Native5DRewardCfg) -> float:
    """Deterministic linear ramp for `wheel_lat_scrub_proxy`: 0.0 -> 1.0 over [start, end].

    Returns 1.0 whenever `lat_scrub_curriculum_end_iter <= lat_scrub_curriculum_start_iter`
    so B0/B1 behavior is bit-identical.
    """
    s = int(cfg.lat_scrub_curriculum_start_iter)
    e = int(cfg.lat_scrub_curriculum_end_iter)
    if e <= s:
        return 1.0
    if iteration <= s:
        return 0.0
    if iteration >= e:
        return 1.0
    return float(iteration - s) / float(e - s)


def compute_native_5d_wm_reward(
    rep_state: torch.Tensor,
    action_sm: torch.Tensor,
    last_action_sm: torch.Tensor,
    cmd_5d: torch.Tensor,
    soft_joint_pos_limits_isaac: torch.Tensor,
    cfg: Native5DRewardCfg,
    fk_mod: NativeW0WheelKinematics,
    *,
    lat_scrub_scale: float | torch.Tensor = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Differentiable Markovian 5D locomotion reward (rate, before dt scaling)."""
    z = rep_state[..., 0]
    g_b = rep_state[..., 1:4]
    v_b = rep_state[..., 4:7]
    w_b = rep_state[..., 7:10]
    qj = rep_state[..., 10:26]
    vj = rep_state[..., 26:42]

    gate07 = upright_gate_07(g_b)
    gate10 = upright_gate_10(g_b)

    vx_c, vy_c, wz_c, h_c = cmd_5d[..., 0], cmd_5d[..., 1], cmd_5d[..., 2], cmd_5d[..., 3]
    p_exec = extract_p_exec_once(cmd_5d, command_already_gated=cfg.command_already_gated)

    terms: dict[str, torch.Tensor] = {}

    # 1. Decoupled smooth tracking (strictly non-zero gradient at v=0, NO deadzone).
    terms["track_lin_vel_x"] = gate07 * torch.exp(-torch.square(vx_c - v_b[..., 0]) / cfg.lin_vel_x_sigma_sq)
    terms["track_lin_vel_y"] = gate07 * torch.exp(-torch.square(vy_c - v_b[..., 1]) / cfg.lin_vel_y_sigma_sq)
    terms["track_ang_vel"] = gate07 * torch.exp(-torch.square(wz_c - w_b[..., 2]) / cfg.ang_vel_sigma_sq)

    err_h = z - h_c
    terms["track_height"] = gate07 * (
        0.4 * torch.exp(-torch.square(err_h / cfg.height_sigma_wide))
        + 0.6 * torch.exp(-torch.square(err_h / cfg.height_sigma_tight))
    )
    err_p = actual_pitch_from_gravity(g_b) - p_exec
    if cfg.pitch_sigma_wide is not None:
        ws = float(cfg.pitch_wide_share)
        terms["track_pitch"] = gate07 * (
            ws * torch.exp(-torch.square(err_p / float(cfg.pitch_sigma_wide)))
            + (1.0 - ws) * torch.exp(-torch.square(err_p / cfg.pitch_sigma))
        )
    else:
        terms["track_pitch"] = gate07 * torch.exp(-torch.square(err_p / cfg.pitch_sigma))

    # 2. Attitude & base stability.
    terms["orientation_target"] = gate10 * (
        torch.square(g_b[..., 0] - torch.sin(p_exec)) + torch.square(g_b[..., 1])
    )
    terms["lin_vel_z"] = gate10 * torch.square(v_b[..., 2])
    terms["ang_vel_xy"] = gate10 * torch.sum(torch.square(w_b[..., :2]), dim=-1)

    # 3. Joint limits & action smoothness.
    lo = soft_joint_pos_limits_isaac[..., 0]
    hi = soft_joint_pos_limits_isaac[..., 1]
    out_of_lim = -(qj - lo).clamp(max=0.0) + (qj - hi).clamp(min=0.0)
    terms["dof_pos_limits"] = gate10 * torch.sum(out_of_lim, dim=-1)
    terms["action_rate"] = gate10 * torch.sum(torch.square(action_sm - last_action_sm), dim=-1)

    # 4. Stop-command stillness (strictly zero during active motion commands).
    cmd_lin = torch.sqrt(torch.square(vx_c) + torch.square(vy_c) + 1e-12)
    still = ((cmd_lin < 0.02) & (wz_c.abs() < 0.02)).to(g_b.dtype)
    if cfg.still_use_huber:
        dv = float(cfg.still_vel_delta_m_s)
        sv = float(cfg.still_vel_scale_m_s)
        h_sx = (torch.sqrt(torch.square(v_b[..., 0]) + dv * dv) - dv) / sv
        h_sy = (torch.sqrt(torch.square(v_b[..., 1]) + dv * dv) - dv) / sv
        h_sw = (torch.sqrt(torch.square(w_b[..., 2]) + (1.5 * dv) ** 2) - 1.5 * dv) / (1.5 * sv)
        terms["stand_still_vel"] = gate10 * still * (
            _soft_cap_lin(h_sx, 2.0) + _soft_cap_lin(h_sy, 2.0) + 0.5 * _soft_cap_lin(h_sw, 2.0)
        )
    else:
        terms["stand_still_vel"] = gate10 * still * (
            torch.square(v_b[..., 0]) + torch.square(v_b[..., 1]) + 0.5 * torch.square(w_b[..., 2])
        )

    # 5. Speed-gated posture protection: releases smoothly during active vy / wz stepping.
    straight_gate = torch.exp(
        -torch.square(vy_c / cfg.sym_gate_vy_scale) - torch.square(wz_c / cfg.sym_gate_wz_scale)
    )
    leg_idx = fk_mod.leg_idx
    if leg_idx.device != qj.device:
        leg_idx = leg_idx.to(device=qj.device)
    q_leg = qj.index_select(-1, leg_idx)
    q4 = q_leg.reshape(-1, 4, 3)
    # Mirror-symmetric pairs: FL<->FR (0,1), RL<->RR (2,3); hip negates, thigh/calf same sign.
    db = cfg.sym_deadband_rad
    f_h = F.relu((q4[:, 0, 0] + q4[:, 1, 0]).abs() - db) / 0.15
    f_t = F.relu((q4[:, 0, 1] - q4[:, 1, 1]).abs() - db) / 0.25
    f_c = F.relu((q4[:, 0, 2] - q4[:, 1, 2]).abs() - db) / 0.25
    r_h = F.relu((q4[:, 2, 0] + q4[:, 3, 0]).abs() - db) / 0.15
    r_t = F.relu((q4[:, 2, 1] - q4[:, 3, 1]).abs() - db) / 0.25
    r_c = F.relu((q4[:, 2, 2] - q4[:, 3, 2]).abs() - db) / 0.25
    terms["posture_lr_symmetry"] = gate10 * straight_gate * 0.5 * (
        f_h.square() + f_t.square() + f_c.square() + r_h.square() + r_t.square() + r_c.square()
    )

    # Upright alive bonus (0.0 in B0 default; positive in B1 to eliminate termination escape).
    terms["alive_upright"] = gate07

    # Exact wheel FK (position + axis + geometric Jacobian leg vel) from rep_state alone (zero Fz).
    vj_leg = vj.index_select(-1, leg_idx)
    p_w_b, ax_w_b, v_leg_b = fk_mod.forward_with_vel(q_leg, vj_leg)
    g_hat_b = g_b / torch.linalg.norm(g_b, dim=-1, keepdim=True).clamp_min(1e-12)
    # Exact wheel clearance strictly from rep_state: z_clear = z_base - (p_w_b . g_hat_b) - R_wheel.
    z_clear = z.unsqueeze(-1) - torch.einsum("bli,bi->bl", p_w_b, g_hat_b) - W0_WHEEL_RADIUS_M
    w_low = torch.sigmoid((cfg.lat_scrub_z_mid_m - z_clear) / cfg.lat_scrub_z_temp_m)

    sin_tilt = torch.einsum("bli,bi->bl", ax_w_b, g_hat_b).abs()
    sin_still = math.sin(math.radians(cfg.tilt_deadband_still_deg))
    sin_active = math.sin(math.radians(cfg.tilt_deadband_active_deg))
    sin_norm_still = math.sin(math.radians(cfg.tilt_norm_deg))
    if cfg.wheel_tilt_clearance_gated:
        # M3C-P1: decouple wz from tilt relaxation (vy-only gate) and blend low-clearance stance
        # wheels vs lifted swing wheels via w_low(z_clear) so swing legs stay free while grounded
        # wheels stay upright during stand, height/pitch, vx, wz, and vy stance.
        vy_gate = torch.exp(-torch.square(vy_c / cfg.sym_gate_vy_scale)).unsqueeze(-1)
        sin_vy_low = math.sin(math.radians(float(cfg.tilt_deadband_vy_low_deg)))
        sin_db_low = vy_gate * sin_still + (1.0 - vy_gate) * sin_vy_low
        sin_db = w_low * sin_db_low + (1.0 - w_low) * sin_active
        sin_norm_active = math.sin(math.radians(float(cfg.tilt_norm_active_deg or cfg.tilt_norm_deg)))
        sin_norm_vy_low = math.sin(math.radians(float(cfg.tilt_norm_vy_low_deg)))
        sin_norm_low = vy_gate * sin_norm_still + (1.0 - vy_gate) * sin_norm_vy_low
        sin_norm = w_low * sin_norm_low + (1.0 - w_low) * sin_norm_active
    else:
        sin_db = straight_gate.unsqueeze(-1) * sin_still + (1.0 - straight_gate.unsqueeze(-1)) * sin_active
        if cfg.tilt_norm_active_deg is not None:
            sin_norm_active = math.sin(math.radians(float(cfg.tilt_norm_active_deg)))
            sin_norm = straight_gate.unsqueeze(-1) * sin_norm_still + (1.0 - straight_gate.unsqueeze(-1)) * sin_norm_active
        else:
            sin_norm = sin_norm_still
    terms["posture_wheel_tilt"] = gate10 * torch.sum(
        torch.square(F.relu(sin_tilt - sin_db) / sin_norm), dim=-1
    )

    # 5b. B1 motion-quality terms (strictly WM-observable from rep_state/action/cmd; zero Fz/lock/gait).
    x_ref_h = fk_mod.foot_x_ref_h
    y_ref_h = fk_mod.foot_y_ref_h
    if x_ref_h.device != qj.device or x_ref_h.dtype != qj.dtype:
        x_ref_h = x_ref_h.to(device=qj.device, dtype=qj.dtype)
        y_ref_h = y_ref_h.to(device=qj.device, dtype=qj.dtype)
    if cfg.foot_x_ref_h != W0_FOOT_STANCE_X_REF:
        x_ref_h = torch.tensor(cfg.foot_x_ref_h, device=qj.device, dtype=qj.dtype)
    if cfg.foot_y_ref_h != W0_FOOT_STANCE_Y_REF:
        y_ref_h = torch.tensor(cfg.foot_y_ref_h, device=qj.device, dtype=qj.dtype)

    x_b_ref, y_b_ref, _ = compute_w0_foot_stance_ref_b(h_c, p_exec, x_ref_h, y_ref_h)
    db_x = straight_gate.unsqueeze(-1) * cfg.foot_x_db_still_m + (1.0 - straight_gate.unsqueeze(-1)) * cfg.foot_x_db_active_m
    db_y = straight_gate.unsqueeze(-1) * cfg.foot_y_db_still_m + (1.0 - straight_gate.unsqueeze(-1)) * cfg.foot_y_db_active_m
    u_sx = F.relu(_smooth_abs(p_w_b[..., 0] - x_b_ref) - db_x) / cfg.foot_x_norm_m
    u_sy = F.relu(_smooth_abs(p_w_b[..., 1] - y_b_ref) - db_y) / cfg.foot_y_norm_m

    u_lift = F.relu(z_clear - cfg.foot_excess_lift_cap_m) / cfg.foot_excess_lift_norm_m
    u_settle = F.relu(z_clear - cfg.stop_foot_settle_db_m) / cfg.stop_foot_settle_norm_m

    # Kinematic rolling/turning consistency:
    # - Legacy B0/B1/B2 path (flags False): bit-identical straight_gate & planar (vx - wz * y_foot).
    # - B3 P2 path (flags True): decouples wz from straight_gate (vy-only gate keeps ±vy open while wz
    #   keeps tight rolling margin), uses actual wheel spin axis + leg Jacobian velocity v_wheel_center_b,
    #   and relaxes margin/weight smoothly with clearance w_low (while still crushing airborne rail-spin).
    wheel_idx = fk_mod.wheel_idx
    if wheel_idx.device != vj.device:
        wheel_idx = wheel_idx.to(device=vj.device)
    dq_w_isaac = vj.index_select(-1, wheel_idx)
    v_wheel_tan = W0_WHEEL_RADIUS_M * dq_w_isaac
    v_wheel_center_b = v_b.unsqueeze(1) + torch.cross(w_b.unsqueeze(1), p_w_b, dim=-1) + v_leg_b

    if cfg.wheel_kin_use_true_axle_jac:
        up_b = -g_hat_b.unsqueeze(1).expand_as(ax_w_b)
        t_raw = torch.cross(ax_w_b, up_b, dim=-1)
        t_hat_b = t_raw / torch.linalg.norm(t_raw, dim=-1, keepdim=True).clamp_min(1e-8)
        v_kin_expected = torch.einsum("bli,bli->bl", v_wheel_center_b, t_hat_b)
    else:
        v_kin_expected = v_b[..., 0:1] - w_b[..., 2:3] * p_w_b[..., 1]

    if cfg.wheel_kin_decouple_wz:
        wkin_gate = torch.exp(-torch.square(vy_c / cfg.sym_gate_vy_scale))
    else:
        wkin_gate = straight_gate

    if cfg.wheel_kin_margin_active_m_s is not None:
        wkin_margin = (
            wkin_gate.unsqueeze(-1) * cfg.wheel_kin_margin_m_s
            + (1.0 - wkin_gate.unsqueeze(-1)) * float(cfg.wheel_kin_margin_active_m_s)
        )
    else:
        wkin_margin = cfg.wheel_kin_margin_m_s

    if cfg.wheel_kin_use_true_axle_jac:
        wkin_margin_eff = w_low * wkin_margin + (1.0 - w_low) * cfg.wheel_kin_margin_air_m_s
        wkin_weight_eff = cfg.wheel_kin_air_weight + (1.0 - cfg.wheel_kin_air_weight) * w_low
    else:
        wkin_margin_eff = wkin_margin
        wkin_weight_eff = 1.0

    u_wkin = F.relu(_smooth_abs(v_wheel_tan - v_kin_expected) - wkin_margin_eff) / cfg.wheel_kin_norm_m_s
    wkin_vy_gate = (
        torch.exp(-torch.square(vy_c / cfg.wheel_kin_vy_scale))
        if cfg.wheel_kin_vy_release
        else 1.0
    )

    # Soft GEOMETRIC lateral-scrub proxy (strictly kinematic, NEVER Fz):
    # w_low -> 1 when wheel clearance ~0mm, -> 0 during natural >=25-30mm swing lift.
    # Pure rolling (vx) and pure skid-steer turning (wz) sit inside the turning-aware deadband.
    v_lat_axle = torch.einsum("bli,bli->bl", v_wheel_center_b, ax_w_b)
    db_lat = cfg.lat_scrub_db_m_s + cfg.lat_scrub_yaw_margin * _smooth_abs(w_b[..., 2:3] * p_w_b[..., 0])
    u_lat = F.relu(_smooth_abs(v_lat_axle) - db_lat) / cfg.lat_scrub_norm_m_s

    # B3 P0: Near-ground downward wheel-center velocity damping (strictly WM-observable, zero Fz).
    # v_down > 0 means descending toward ground; upward lift (v_down <= 0) incurs strictly 0.0 penalty.
    v_down = torch.einsum("bli,bi->bl", v_wheel_center_b, g_hat_b)
    w_td = torch.sigmoid((cfg.touchdown_z_mid_m - z_clear) / cfg.touchdown_z_temp_m)
    u_td = F.relu(v_down - cfg.touchdown_v_db_m_s) / cfg.touchdown_v_norm_m_s

    # B3 P1: Per-axis zero-command pseudo-Huber drift penalty (strictly Markovian, deploy-obs compatible).
    zero_vx = (vx_c.abs() < 0.02).to(g_b.dtype)
    zero_vy = (vy_c.abs() < 0.02).to(g_b.dtype)
    zero_wz = (wz_c.abs() < 0.02).to(g_b.dtype)
    h_vx0 = (torch.sqrt(torch.square(v_b[..., 0]) + cfg.zero_axis_v_delta_m_s ** 2) - cfg.zero_axis_v_delta_m_s) / cfg.zero_axis_v_scale_m_s
    h_vy0 = (torch.sqrt(torch.square(v_b[..., 1]) + cfg.zero_axis_v_delta_m_s ** 2) - cfg.zero_axis_v_delta_m_s) / cfg.zero_axis_v_scale_m_s
    h_wz0 = (torch.sqrt(torch.square(w_b[..., 2]) + cfg.zero_axis_wz_delta_rad_s ** 2) - cfg.zero_axis_wz_delta_rad_s) / cfg.zero_axis_wz_scale_rad_s
    terms["zero_cmd_axis_drift"] = gate10 * (
        zero_vx * _soft_cap_lin(h_vx0, 2.0)
        + zero_vy * _soft_cap_lin(h_vy0, 2.0)
        + zero_wz * _soft_cap_lin(h_wz0, 2.0)
    )

    a_w = action_sm[..., 12:16]
    u_wsat = F.relu(_smooth_abs(a_w) - cfg.wheel_action_sat_thresh)

    if cfg.use_bounded_b1_penalties:
        terms["foot_stance_x"] = gate10 * torch.sum(_soft_cap_sq(u_sx, 1.8), dim=-1)
        terms["foot_stance_y"] = gate10 * torch.sum(_soft_cap_sq(u_sy, 1.5), dim=-1)
        terms["foot_excess_lift"] = gate10 * torch.sum(_soft_cap_sq(u_lift, 1.5), dim=-1)
        terms["stop_foot_settle"] = gate10 * still * torch.sum(_soft_cap_sq(u_settle, 1.5), dim=-1)
        terms["wheel_kinematic_consistency"] = gate10 * wkin_vy_gate * torch.sum(wkin_weight_eff * _soft_cap_sq(u_wkin, 2.0), dim=-1)
        terms["wheel_lat_scrub_proxy"] = gate10 * torch.sum(w_low * _soft_cap_sq(u_lat, 2.0), dim=-1)
        terms["wheel_action_saturation"] = gate10 * torch.sum(_soft_cap_sq(u_wsat, 2.0), dim=-1)
        if cfg.still_use_huber:
            dw = float(cfg.still_wheel_delta_m_s)
            sw = float(cfg.still_wheel_scale_m_s)
            h_wh = (torch.sqrt(torch.square(v_wheel_tan) + dw * dw) - dw) / sw
            terms["stand_still_wheel_vel"] = gate10 * still * torch.sum(_soft_cap_lin(h_wh, 2.0), dim=-1)
        else:
            terms["stand_still_wheel_vel"] = gate10 * still * torch.sum(_soft_cap_sq(v_wheel_tan, 2.0), dim=-1)
        terms["leg_vel_l2"] = gate10 * torch.sum(_soft_cap_sq(vj_leg, 100.0), dim=-1)
        terms["foot_touchdown_vel"] = gate10 * torch.sum(w_td * _soft_cap_sq(u_td, 2.0), dim=-1)
    else:
        terms["foot_stance_x"] = gate10 * torch.sum(torch.square(u_sx), dim=-1)
        terms["foot_stance_y"] = gate10 * torch.sum(torch.square(u_sy), dim=-1)
        terms["foot_excess_lift"] = gate10 * torch.sum(torch.square(u_lift), dim=-1)
        terms["stop_foot_settle"] = gate10 * still * torch.sum(torch.square(u_settle), dim=-1)
        terms["wheel_kinematic_consistency"] = gate10 * wkin_vy_gate * torch.sum(wkin_weight_eff * torch.square(u_wkin), dim=-1)
        terms["wheel_lat_scrub_proxy"] = gate10 * torch.sum(w_low * torch.square(u_lat), dim=-1)
        terms["wheel_action_saturation"] = gate10 * torch.sum(torch.square(u_wsat), dim=-1)
        if cfg.still_use_huber:
            dw = float(cfg.still_wheel_delta_m_s)
            sw = float(cfg.still_wheel_scale_m_s)
            h_wh = (torch.sqrt(torch.square(v_wheel_tan) + dw * dw) - dw) / sw
            terms["stand_still_wheel_vel"] = gate10 * still * torch.sum(h_wh, dim=-1)
        else:
            terms["stand_still_wheel_vel"] = gate10 * still * torch.sum(torch.square(v_wheel_tan), dim=-1)
        terms["leg_vel_l2"] = gate10 * torch.sum(torch.square(vj_leg), dim=-1)
        terms["foot_touchdown_vel"] = gate10 * torch.sum(w_td * torch.square(u_td), dim=-1)

    # 6. Analytical W0 actuator effort & power regularization (zero learned Fz head, CUDA-Graph-safe buffers).
    scale_sm = fk_mod.scale_sm
    offset_sm = fk_mod.offset_sm
    sm_idx = fk_mod.sm_to_isaac_idx
    kp = fk_mod.kp_isaac
    kd = fk_mod.kd_isaac
    eff = fk_mod.eff_isaac
    is_wh = fk_mod.is_wheel_isaac
    if scale_sm.device != action_sm.device or scale_sm.dtype != action_sm.dtype:
        scale_sm = scale_sm.to(device=action_sm.device, dtype=action_sm.dtype)
        offset_sm = offset_sm.to(device=action_sm.device, dtype=action_sm.dtype)
        sm_idx = sm_idx.to(device=action_sm.device)
        kp = kp.to(device=action_sm.device, dtype=action_sm.dtype)
        kd = kd.to(device=action_sm.device, dtype=action_sm.dtype)
        eff = eff.to(device=action_sm.device, dtype=action_sm.dtype)
        is_wh = is_wh.to(device=action_sm.device)
    proc_isaac = (action_sm * scale_sm + offset_sm).index_select(-1, sm_idx)
    tau_leg = kp * (proc_isaac - qj) - kd * vj
    tau_wheel = W0_WHEEL_KD * (proc_isaac - vj)
    tau = torch.clamp(torch.where(is_wh, tau_wheel, tau_leg), -eff, eff)
    terms["joint_torques_l2"] = gate10 * torch.sum(torch.square(tau), dim=-1)
    # Smooth |tau * dq| avoids non-differentiable corner at zero power.
    terms["joint_power"] = gate10 * torch.sum(torch.sqrt(torch.square(tau * vj) + 1e-6), dim=-1)

    total = torch.zeros_like(z)
    for name, val in terms.items():
        w = float(cfg.weights.get(name, 0.0))
        if w != 0.0:
            if name == "wheel_lat_scrub_proxy":
                total = total + (w * lat_scrub_scale) * val
            else:
                total = total + w * val
    return total, terms


def _default_soft_limits(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    leg = (
        (-0.7854, 0.7854),
        (-1.8326, 3.4034),
        (-2.72, -0.85),
        (-1.0e6, 1.0e6),
    ) * 4
    return torch.tensor(leg, device=device, dtype=dtype)


def run_reward_conflict_audit(
    cfg: Native5DRewardCfg | None = None,
    *,
    reward_fn=compute_native_5d_wm_reward,
    command_already_gated: bool | None = None,
) -> dict[str, Any]:
    """Quantitative CPU conflict audit across 5D tracking, lateral stepping, posture, and stop recovery."""
    rc = cfg if cfg is not None else Native5DRewardCfg()
    if command_already_gated is not None:
        rc = Native5DRewardCfg(**{**rc.__dict__, "command_already_gated": command_already_gated})
    fk = NativeW0WheelKinematics()
    lim = _default_soft_limits(torch.device("cpu"), torch.float64)
    fk = fk.double()

    def _make_state(
        *,
        z: float = 0.35,
        pitch: float = 0.0,
        vx: float = 0.0,
        vy: float = 0.0,
        wz: float = 0.0,
        hip_offset: float = 0.0,
        asym_hip: float = 0.0,
        splay_deg: float = 0.0,
    ) -> torch.Tensor:
        g_b = torch.tensor([math.sin(pitch), 0.0, -math.cos(pitch)], dtype=torch.float64)
        v_b = torch.tensor([vx, vy, 0.0], dtype=torch.float64)
        w_b = torch.tensor([0.0, 0.0, wz], dtype=torch.float64)
        qj = torch.tensor(W0_DEFAULT_Q_ISAAC, dtype=torch.float64)
        if hip_offset != 0.0:
            qj[0] += hip_offset
            qj[4] -= hip_offset
            qj[8] += hip_offset
            qj[12] -= hip_offset
        if asym_hip != 0.0:
            qj[0] += asym_hip
            qj[8] += asym_hip
        if splay_deg != 0.0:
            rad = math.radians(splay_deg)
            qj[0] = rad
            qj[4] = -rad
            qj[8] = rad
            qj[12] = -rad
        vj = torch.zeros(16, dtype=torch.float64)
        return torch.cat([torch.tensor([z], dtype=torch.float64), g_b, v_b, w_b, qj, vj]).unsqueeze(0)

    a0 = torch.zeros((1, 16), dtype=torch.float64)

    # 1. Motion inversion check (must beat standing still for vy = +-0.25)
    c_pos = torch.tensor([[0.0, 0.25, 0.0, 0.35, 0.0]], dtype=torch.float64)
    c_neg = torch.tensor([[0.0, -0.25, 0.0, 0.35, 0.0]], dtype=torch.float64)
    r_stand_p, _ = reward_fn(_make_state(vy=0.0), a0, a0, c_pos, lim, rc, fk)
    r_stand_n, _ = reward_fn(_make_state(vy=0.0), a0, a0, c_neg, lim, rc, fk)
    s_move_p = _make_state(vy=0.25, asym_hip=0.15)
    s_move_n = _make_state(vy=-0.25, asym_hip=-0.15)
    if rc.wheel_tilt_clearance_gated:
        # Under clearance-gated wheel tilt (M3C-P1), a leg tilted 8.6 deg WITH z_clear=0 is
        # intentionally treated as grounded camber; model actual lifted swing legs (z_clear~35mm)
        # by adjusting thigh/calf slightly so swing wheels clear ground naturally while stance stays upright.
        for sm in (s_move_p, s_move_n):
            for li in (0, 2):  # left pair shifted by asym_hip
                sm[0, 10 + li * 4 + 1] += 0.14
                sm[0, 10 + li * 4 + 2] -= 0.28
    if float(rc.weights.get("wheel_lat_scrub_proxy", 0.0)) != 0.0:
        # When B1 geometric lateral-scrub proxy is active, a zero-lift / zero-hip-abduction state
        # IS a grounded sideways drag (intentionally penalized below standing!). Test natural stepping
        # with stance-hip abduction canceling ground slip (swing legs free).
        for sm in (s_move_p, s_move_n):
            ql = sm[:, 10:26].index_select(-1, fk.leg_idx)
            for li in range(4):
                dq_u = torch.zeros((1, 12), dtype=torch.float64)
                dq_u[0, li * 3] = 1.0
                _, ax_u, v_u = fk.forward_with_vel(ql, dq_u)
                sens = float(torch.dot(v_u[0, li], ax_u[0, li]).item())
                base_lat = float(torch.dot(sm[0, 4:7], ax_u[0, li]).item())
                if abs(sens) > 1e-6:
                    sm[0, 26 + li * 4] = -base_lat / sens
    r_move_p, t_move_p = reward_fn(s_move_p, a0, a0, c_pos, lim, rc, fk)
    r_move_n, t_move_n = reward_fn(s_move_n, a0, a0, c_neg, lim, rc, fk)
    margin_pos = float((r_move_p - r_stand_p).item())
    margin_neg = float((r_move_n - r_stand_n).item())

    # 2. Initial acceleration gradient dR/d(vy) at (vy=0, cmd_y=+-0.25)
    s_gp = _make_state(vy=0.0).requires_grad_(True)
    rg_p, _ = reward_fn(s_gp, a0, a0, c_pos, lim, rc, fk)
    grad_vy_pos = float(torch.autograd.grad(rg_p.sum(), s_gp)[0][0, 5].item())
    s_gn = _make_state(vy=0.0).requires_grad_(True)
    rg_n, _ = reward_fn(s_gn, a0, a0, c_neg, lim, rc, fk)
    grad_vy_neg = float(torch.autograd.grad(rg_n.sum(), s_gn)[0][0, 5].item())

    # 3. Symmetry release check during active vy/wz stepping
    active_sym_vy = float(t_move_p["posture_lr_symmetry"].item())
    c_wz = torch.tensor([[0.0, 0.0, 0.30, 0.35, 0.0]], dtype=torch.float64)
    _, t_wz = reward_fn(_make_state(wz=0.30, asym_hip=0.15), a0, a0, c_wz, lim, rc, fk)
    active_sym_wz = float(t_wz["posture_lr_symmetry"].item())

    # 4. Stop-command recovery & splay rejection
    c_stop = torch.tensor([[0.0, 0.0, 0.0, 0.35, 0.0]], dtype=torch.float64)
    r_stop_clean, _ = reward_fn(_make_state(vy=0.0, splay_deg=0.0), a0, a0, c_stop, lim, rc, fk)
    r_stop_drift, _ = reward_fn(_make_state(vy=0.15, splay_deg=0.0), a0, a0, c_stop, lim, rc, fk)
    r_stop_splay, t_splay = reward_fn(_make_state(vy=0.0, splay_deg=25.0), a0, a0, c_stop, lim, rc, fk)
    stop_drift_margin = float((r_stop_clean - r_stop_drift).item())
    stop_splay_margin = float((r_stop_clean - r_stop_splay).item())
    splay_tilt_pen = float(t_splay["posture_wheel_tilt"].item())

    # 5. Single p_exec gating check (no double gating p_raw * gate^2!)
    p_raw = 0.05
    p_check = {}
    for h_val, exp_gate in ((0.28, 0.0), (0.35, 0.5), (0.40, 1.0)):
        c_h = torch.tensor([[0.0, 0.0, 0.0, h_val, p_raw * exp_gate]], dtype=torch.float64)
        pe = float(extract_p_exec_once(c_h, command_already_gated=rc.command_already_gated).item())
        p_check[f"h_{h_val:.2f}"] = {"p_exec": pe, "expected": p_raw * exp_gate, "err": abs(pe - p_raw * exp_gate)}
    p_exec_ok = all(v["err"] < 1e-12 for v in p_check.values())

    # 6. Exact XZ mirror invariance
    s_rand = _make_state(z=0.36, pitch=0.02, vx=0.2, vy=0.18, wz=-0.25, asym_hip=0.11)
    a_rand = torch.linspace(-0.5, 0.5, 16, dtype=torch.float64).unsqueeze(0)
    la_rand = torch.linspace(0.3, -0.4, 16, dtype=torch.float64).unsqueeze(0)
    c_rand = torch.tensor([[0.25, 0.22, -0.20, 0.36, 0.02]], dtype=torch.float64)
    r_orig, _ = reward_fn(s_rand, a_rand, la_rand, c_rand, lim, rc, fk)
    r_mir, _ = reward_fn(
        mirror_rep_state_42(s_rand),
        mirror_action_sm_16(a_rand),
        mirror_action_sm_16(la_rand),
        mirror_cmd_5(c_rand),
        lim,
        rc,
        fk,
    )
    mirror_err = float((r_orig - r_mir).abs().item())

    checks = {
        "no_motion_inversion_vy_pos": margin_pos > 0.30,
        "no_motion_inversion_vy_neg": margin_neg > 0.30,
        "nonzero_init_grad_vy_pos": grad_vy_pos > 2.5,
        "nonzero_init_grad_vy_neg": grad_vy_neg < -2.5,
        "symmetry_released_on_vy": active_sym_vy < 1e-3,
        "symmetry_released_on_wz": active_sym_wz < 1e-3,
        "stop_prefers_zero_vel": stop_drift_margin > 0.15,
        "stop_rejects_25deg_splay": stop_splay_margin > 0.50 and splay_tilt_pen > 1.0,
        "single_p_exec_gate_exact": p_exec_ok,
        # Frozen d1_w0_robot.xml uses ~6-digit quaternions (~3.97e-6 m FL/FR FK residual -> ~1.75e-5 with sigmoid scrub gate).
        "xz_mirror_invariance": mirror_err < 5e-5,
    }
    extra_metrics: dict[str, Any] = {}
    if rc.has_b1_terms():
        # B1 checks: (a) COM-centered stance beats rear-swept (-0.22m rear leg shift) at h in {0.28,0.35,0.45}, p in {-0.05,0,0.05}
        def _fk_ik(h_val: float, p_eff: float, x_tgts: tuple[float, float, float, float]) -> torch.Tensor:
            dz_m = max(0.16, h_val - W0_WHEEL_RADIUS_M)
            cp, sp = math.cos(p_eff), math.sin(p_eff)
            tgt = torch.zeros((1, 4, 3), dtype=torch.float64)
            for li in range(4):
                tgt[0, li, 0] = cp * x_tgts[li] + sp * dz_m
                tgt[0, li, 1] = rc.foot_y_ref_h[li]
                tgt[0, li, 2] = sp * x_tgts[li] - cp * dz_m
            q_leg = torch.tensor([[0.0, 0.8, -1.6] * 4], dtype=torch.float64)
            lo_l = torch.tensor([-0.7854, -1.8326, -2.72] * 4, dtype=torch.float64)
            hi_l = torch.tensor([0.7854, 3.4034, -0.85] * 4, dtype=torch.float64)
            for _ in range(30):
                qi = q_leg.clone().requires_grad_(True)
                p_c, _ = fk(qi)
                err = (p_c - tgt).reshape(-1)
                if float(err.abs().max().item()) < 1e-7:
                    break
                J = torch.zeros((12, 12), dtype=torch.float64)
                for ri in range(12):
                    J[ri] = torch.autograd.grad(err[ri], qi, retain_graph=True)[0][0]
                dq = torch.linalg.solve(J.T @ J + 1e-5 * torch.eye(12, dtype=torch.float64), -J.T @ err)
                q_leg = (q_leg + dq.unsqueeze(0)).clamp(lo_l, hi_l)
            qj_out = torch.zeros(16, dtype=torch.float64)
            for li in range(4):
                qj_out[li * 4 : li * 4 + 3] = q_leg[0, li * 3 : li * 3 + 3]
            return qj_out

        stance_margins: list[float] = []
        for h_val in (0.28, 0.35, 0.45):
            for p_val in (-0.05, 0.0, 0.05):
                p_eff = p_val * float(single_pitch_gate(torch.tensor(h_val)).item())
                c_hp = torch.tensor([[0.0, 0.0, 0.0, h_val, p_eff]], dtype=torch.float64)
                s_nom = _make_state(z=h_val, pitch=p_eff)
                s_swp = _make_state(z=h_val, pitch=p_eff)
                s_nom[0, 10:26] = _fk_ik(h_val, p_eff, rc.foot_x_ref_h)
                s_swp[0, 10:26] = _fk_ik(h_val, p_eff, (rc.foot_x_ref_h[0], rc.foot_x_ref_h[1], -0.405, -0.405))
                r_nom, _ = reward_fn(s_nom, a0, a0, c_hp, lim, rc, fk)
                r_swp, _ = reward_fn(s_swp, a0, a0, c_hp, lim, rc, fk)
                stance_margins.append(float((r_nom - r_swp).item()))

        # (b) Natural lateral step (stance hip tracks -vy) beats standing & zero excess_lift/stop_settle
        r_nat_vy, t_nat_vy = reward_fn(s_move_p, a0, a0, c_pos, lim, rc, fk)
        # (c) Non-spinning wheel beats -26.7 rad/s free-spin & a_RL=-6.0 rail
        s_spin = _make_state(z=0.35)
        s_spin[0, 26 + 11] = -26.7
        a_spin = torch.zeros((1, 16), dtype=torch.float64)
        a_spin[0, 14] = -6.0
        r_spin, _ = reward_fn(s_spin, a_spin, a_spin, c_stop, lim, rc, fk)
        free_spin_margin = float((r_stop_clean - r_spin).item())
        # (d) Pure forward rolling and pure CCW turning incur zero spurious wheel_kinematic_consistency & wheel_lat_scrub_proxy
        s_roll = _make_state(z=0.35, vx=0.35)
        omega_roll = 0.35 / W0_WHEEL_RADIUS_M
        for wi in W0_ISAAC_WHEEL_INDICES:
            s_roll[0, 26 + wi] = omega_roll
        c_roll = torch.tensor([[0.35, 0.0, 0.0, 0.35, 0.0]], dtype=torch.float64)
        _, t_roll = reward_fn(s_roll, a0, a0, c_roll, lim, rc, fk)

        s_turn = _make_state(z=0.35, wz=0.40)
        p_turn, _ = fk(s_turn[:, 10:26].index_select(-1, fk.leg_idx))
        for li, wi in enumerate(W0_ISAAC_WHEEL_INDICES):
            s_turn[0, 26 + wi] = float(-0.40 * p_turn[0, li, 1].item() / W0_WHEEL_RADIUS_M)
        c_turn = torch.tensor([[0.0, 0.0, 0.40, 0.35, 0.0]], dtype=torch.float64)
        _, t_turn = reward_fn(s_turn, a0, a0, c_turn, lim, rc, fk)

        spin_thr = 1.0 if rc.use_bounded_b1_penalties else 5.0
        checks["b1_com_stance_beats_rear_splay_all_hp"] = min(stance_margins) > 0.50
        checks["b1_nat_vy_zero_excess_lift_and_settle"] = (
            float(t_nat_vy["foot_excess_lift"].item()) < 1e-9
            and float(t_nat_vy["stop_foot_settle"].item()) < 1e-9
            and float((r_nat_vy - r_stand_p).item()) > 0.15
        )
        checks["b1_stop_crushes_freespin_and_rail"] = free_spin_margin > spin_thr
        checks["b1_pure_roll_zero_wheel_kin_pen"] = float(t_roll["wheel_kinematic_consistency"].item()) < 1e-9
        checks["b1_pure_turn_zero_wheel_kin_pen"] = float(t_turn["wheel_kinematic_consistency"].item()) < 1e-9
        checks["b1_pure_roll_zero_lat_scrub"] = float(t_roll["wheel_lat_scrub_proxy"].item()) < 1e-9
        checks["b1_pure_turn_zero_lat_scrub"] = float(t_turn["wheel_lat_scrub_proxy"].item()) < 1e-9
        extra_metrics = {
            "b1_stance_min_margin_hp_grid": min(stance_margins),
            "b1_free_spin_margin": free_spin_margin,
            "b1_pure_roll_wheel_kin_pen": float(t_roll["wheel_kinematic_consistency"].item()),
            "b1_pure_turn_wheel_kin_pen": float(t_turn["wheel_kinematic_consistency"].item()),
            "b1_pure_roll_lat_scrub": float(t_roll["wheel_lat_scrub_proxy"].item()),
            "b1_pure_turn_lat_scrub": float(t_turn["wheel_lat_scrub_proxy"].item()),
        }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "vy_pos_move_minus_stand": margin_pos,
            "vy_neg_move_minus_stand": margin_neg,
            "grad_vy_pos_at_zero": grad_vy_pos,
            "grad_vy_neg_at_zero": grad_vy_neg,
            "active_sym_penalty_vy025": active_sym_vy,
            "active_sym_penalty_wz030": active_sym_wz,
            "stop_clean_minus_drift": stop_drift_margin,
            "stop_clean_minus_25deg_splay": stop_splay_margin,
            "splay_25deg_tilt_term": splay_tilt_pen,
            "p_exec_single_gate": p_check,
            "xz_mirror_max_err": mirror_err,
            **extra_metrics,
        },
    }
