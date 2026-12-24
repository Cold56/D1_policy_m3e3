# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 D1 Policy M3E-3 contributors
"""Frozen 59D->16D deployment interface, joint mapping, and W0 actuator laws.

Pure PyTorch / standard library module: safe to import in CPU-only environments
without simulator, GUI, world-model or training-framework imports.

Interface summary
-----------------
* Actor proprioception: 54D ``[g_b(3), w_b(3), qj_rel_isaac(16; wheel pos zeroed),
  vj_isaac(16), last_action_sm(16)]``.
* Command: 5D ``[vx, vy, wz, target_height, target_pitch]``.
* Actor frame: 59D = 54D proprio + 5D command (history length 1).
* Action: 16D Isaac leg-major order ``[FL h,t,c,w, FR ..., RL ..., RR ...]``;
  the network output is clamped in SM leg-then-wheel space before mapping back
  to the simulator's Isaac leg-major action vector.
* Timing: 200 Hz physics (dt=0.005 s), decimation 4, 50 Hz policy (dt=0.02 s).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import torch

# ---------------------------------------------------------------------------
# Canonical joint / action orderings
# ---------------------------------------------------------------------------
W0_ISAAC_JOINT_ORDER: tuple[str, ...] = (
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint", "FL_foot_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint", "FR_foot_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint", "RL_foot_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint", "RR_foot_joint",
)
SM_LEG_ACTION_ORDER: tuple[str, ...] = (
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
)
SM_WHEEL_ACTION_ORDER: tuple[str, ...] = (
    "FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint",
)
SM_ACTION_ORDER: tuple[str, ...] = SM_LEG_ACTION_ORDER + SM_WHEEL_ACTION_ORDER

W0_ISAAC_WHEEL_INDICES: tuple[int, ...] = (3, 7, 11, 15)
SM_WHEEL_INDICES: tuple[int, ...] = (12, 13, 14, 15)
SM_LEG_INDICES: tuple[int, ...] = tuple(range(12))
ISAAC_LEG_INDICES: tuple[int, ...] = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14)

# sm[i] = isaac[ISAAC_TO_SM[i]], isaac[j] = sm[SM_TO_ISAAC[j]]
ISAAC_TO_SM: tuple[int, ...] = tuple(W0_ISAAC_JOINT_ORDER.index(n) for n in SM_ACTION_ORDER)
SM_TO_ISAAC: tuple[int, ...] = tuple(SM_ACTION_ORDER.index(n) for n in W0_ISAAC_JOINT_ORDER)

# Masked wheel position slots inside the 54D proprio vector.
PROPRIO_54_WHEEL_POS_ZERO_INDICES: tuple[int, ...] = (9, 13, 17, 21)

# ---------------------------------------------------------------------------
# Frozen W0 physical / timing / actuator constants
# ---------------------------------------------------------------------------
SIM_DT: float = 0.005
DECIMATION: int = 4
STEP_DT: float = SIM_DT * DECIMATION  # 0.02 s -> 50 Hz control
SUBSTEP_COEFF: float = (DECIMATION + 1) / (2.0 * DECIMATION)  # 0.625

W0_MASS_KG: float = 48.146865
W0_GRAVITY: float = 9.81
W0_WEIGHT_N: float = W0_MASS_KG * W0_GRAVITY
W0_WHEEL_RADIUS_M: float = 0.087
W0_DEFAULT_STAND_HEIGHT_M: float = 0.4524
W0_INIT_POS: tuple[float, float, float] = (0.0, 0.0, 0.48)
W0_DEFAULT_Q_ISAAC: tuple[float, ...] = (
    0.0, 0.8, -1.5, 0.0,
    0.0, 0.8, -1.5, 0.0,
    0.0, 0.8, -1.5, 0.0,
    0.0, 0.8, -1.5, 0.0,
)
W0_VEL_CMD_SCALES: tuple[float, float, float] = (2.0, 2.0, 0.25)
W0_ISAAC_ANG_VEL_SCALE: float = 0.25
W0_ISAAC_JOINT_VEL_SCALE: float = 0.05

W0_HIP_KP: float = 100.0
W0_HIP_KD: float = 4.0
W0_THIGH_CALF_KP: float = 80.0
W0_THIGH_CALF_KD: float = 2.5
W0_LEG_EFFORT_LIMIT: float = 80.0
W0_LEG_VEL_LIMIT: float = 20.0
W0_WHEEL_FF_SCALE: float = 2.5
W0_WHEEL_KD: float = 0.5
W0_WHEEL_VEL_SCALE: float = 5.0  # 2.5 / 0.5
W0_WHEEL_EFFORT_LIMIT: float = 12.0
W0_WHEEL_VEL_LIMIT: float = 30.0
W0_NOMINAL_FRICTION: float = 1.0

W0_ACTION_SCALE_SM: tuple[float, ...] = (
    0.125, 0.25, 0.25,
    0.125, 0.25, 0.25,
    0.125, 0.25, 0.25,
    0.125, 0.25, 0.25,
    5.0, 5.0, 5.0, 5.0,
)
W0_ACTION_OFFSET_SM: tuple[float, ...] = (
    0.0, 0.8, -1.5,
    0.0, 0.8, -1.5,
    0.0, 0.8, -1.5,
    0.0, 0.8, -1.5,
    0.0, 0.0, 0.0, 0.0,
)
W0_LEG_POS_CLIP: dict[str, tuple[float, float]] = {
    name: (
        (-0.7854, 0.7854)
        if "_hip_" in name
        else (-1.8326, 3.4034)
        if "_thigh_" in name
        else (-2.72, -0.85)
    )
    for name in SM_LEG_ACTION_ORDER
}


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def map_isaac_to_sm_16(x: torch.Tensor) -> torch.Tensor:
    idx = torch.as_tensor(ISAAC_TO_SM, device=x.device, dtype=torch.long)
    return x.index_select(-1, idx)


def map_sm_to_isaac_16(x: torch.Tensor) -> torch.Tensor:
    idx = torch.as_tensor(SM_TO_ISAAC, device=x.device, dtype=torch.long)
    return x.index_select(-1, idx)


def sm_raw_action_limits_16(
    *, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Authoritative W0 raw action bounds in SM leg-then-wheel order."""
    lo_list: list[float] = []
    hi_list: list[float] = []
    for i, name in enumerate(SM_LEG_ACTION_ORDER):
        c_lo, c_hi = W0_LEG_POS_CLIP[name]
        off = W0_ACTION_OFFSET_SM[i]
        sc = W0_ACTION_SCALE_SM[i]
        r_lo = (c_lo - off) / sc
        r_hi = (c_hi - off) / sc
        lo_list.append(min(r_lo, r_hi))
        hi_list.append(max(r_lo, r_hi))
    # Wheels: [-30/5, +30/5] = [-6, +6]
    lo_list.extend([-6.0] * 4)
    hi_list.extend([6.0] * 4)
    return (
        torch.tensor(lo_list, device=device, dtype=dtype),
        torch.tensor(hi_list, device=device, dtype=dtype),
    )


def build_proprio_54(
    g_b: torch.Tensor,
    w_b: torch.Tensor,
    qj_rel_isaac: torch.Tensor,
    vj_isaac: torch.Tensor,
    last_action_sm: torch.Tensor,
) -> torch.Tensor:
    """Assemble the canonical 54D proprio vector from sensor tensors.

    ``qj_rel_isaac`` and ``vj_isaac`` are in Isaac leg-major order
    (:data:`W0_ISAAC_JOINT_ORDER`); ``last_action_sm`` is in SM leg-then-wheel
    order. Wheel joint positions are zeroed (unbounded continuous joints).
    """
    if g_b.shape[-1] != 3 or w_b.shape[-1] != 3:
        raise ValueError("g_b and w_b must have last dimension 3")
    if qj_rel_isaac.shape[-1] != 16 or vj_isaac.shape[-1] != 16 or last_action_sm.shape[-1] != 16:
        raise ValueError("joint/last-action tensors must have last dimension 16")
    qj = qj_rel_isaac.clone()
    qj[..., list(W0_ISAAC_WHEEL_INDICES)] = 0.0
    return torch.cat([g_b, w_b, qj, vj_isaac, last_action_sm], dim=-1)


def sm_proprio_cmd_to_isaac_obs59(
    proprio_54: torch.Tensor,
    cmd_5: torch.Tensor,
    vel_cmd_scales: tuple[float, float, float] = W0_VEL_CMD_SCALES,
    ang_vel_scale: float = W0_ISAAC_ANG_VEL_SCALE,
    joint_vel_scale: float = W0_ISAAC_JOINT_VEL_SCALE,
) -> torch.Tensor:
    """Convert SM deploy tensors to the 59D actor observation layout.

    SM proprio_54: ``[g_b(3), w_b(3), qj_rel_isaac(16; wheels=0), vj_isaac(16),
    last_action_sm(16)]``; SM cmd_5: ``[vx, vy, wz, target_base_height,
    target_pitch]``. Isaac obs59: ``[w_b*0.25(3), g_b(3), cmd_vel*(2,2,0.25)(3),
    qj_rel_isaac(16; wheels=0), vj_isaac*0.05(16), last_action_isaac(16),
    target_base_height(1), target_pitch(1)]``.
    """
    if proprio_54.shape[-1] != 54 or cmd_5.shape[-1] != 5:
        raise ValueError(f"Expected (...,54) and (...,5), got {tuple(proprio_54.shape)} and {tuple(cmd_5.shape)}")
    scales = torch.tensor(vel_cmd_scales, device=cmd_5.device, dtype=cmd_5.dtype)
    g_b = proprio_54[..., 0:3]
    w_b_obs = proprio_54[..., 3:6] * float(ang_vel_scale)
    qj = proprio_54[..., 6:22].clone()
    qj[..., list(W0_ISAAC_WHEEL_INDICES)] = 0.0
    vj_obs = proprio_54[..., 22:38] * float(joint_vel_scale)
    la_isaac = map_sm_to_isaac_16(proprio_54[..., 38:54])
    vel_scaled = cmd_5[..., 0:3] * scales
    h_p = cmd_5[..., 3:5]
    return torch.cat([w_b_obs, g_b, vel_scaled, qj, vj_obs, la_isaac, h_p], dim=-1)


def isaac_obs59_to_sm_proprio_cmd(
    obs_59: torch.Tensor,
    vel_cmd_scales: tuple[float, float, float] = W0_VEL_CMD_SCALES,
    ang_vel_scale: float = W0_ISAAC_ANG_VEL_SCALE,
    joint_vel_scale: float = W0_ISAAC_JOINT_VEL_SCALE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of :func:`sm_proprio_cmd_to_isaac_obs59` (physical SM units)."""
    if obs_59.shape[-1] != 59:
        raise ValueError(f"Expected (...,59), got {tuple(obs_59.shape)}")
    scales = torch.tensor(vel_cmd_scales, device=obs_59.device, dtype=obs_59.dtype)
    w_b = obs_59[..., 0:3] / float(ang_vel_scale)
    g_b = obs_59[..., 3:6]
    vel_raw = obs_59[..., 6:9] / scales
    qj = obs_59[..., 9:25].clone()
    qj[..., list(W0_ISAAC_WHEEL_INDICES)] = 0.0
    vj = obs_59[..., 25:41] / float(joint_vel_scale)
    la_sm = map_isaac_to_sm_16(obs_59[..., 41:57])
    h_p = obs_59[..., 57:59]
    proprio_54 = torch.cat([g_b, w_b, qj, vj, la_sm], dim=-1)
    cmd_5 = torch.cat([vel_raw, h_p], dim=-1)
    return proprio_54, cmd_5


def w0_actuator_torques_isaac(
    qj_isaac: torch.Tensor,
    vj_isaac: torch.Tensor,
    action_sm: torch.Tensor,
) -> torch.Tensor:
    """Exact W0 actuator torque law in Isaac 16D leg-major order.

    Legs:  clip(Kp * (action*scale + offset - q) - Kd*dq, -80, 80)
    Wheels: clip(2.5*a_w - 0.5*dq_w, -12, 12)
    """
    dev, dt = action_sm.device, action_sm.dtype
    scale_sm = torch.tensor(W0_ACTION_SCALE_SM, device=dev, dtype=dt)
    offset_sm = torch.tensor(W0_ACTION_OFFSET_SM, device=dev, dtype=dt)
    proc_sm = action_sm * scale_sm + offset_sm
    proc_isaac = map_sm_to_isaac_16(proc_sm)

    kp_leg = (W0_HIP_KP, W0_THIGH_CALF_KP, W0_THIGH_CALF_KP, 0.0)
    kd_leg = (W0_HIP_KD, W0_THIGH_CALF_KD, W0_THIGH_CALF_KD, W0_WHEEL_KD)
    kp = torch.tensor(kp_leg * 4, device=dev, dtype=dt)
    kd = torch.tensor(kd_leg * 4, device=dev, dtype=dt)
    eff = torch.tensor(
        (W0_LEG_EFFORT_LIMIT, W0_LEG_EFFORT_LIMIT, W0_LEG_EFFORT_LIMIT, W0_WHEEL_EFFORT_LIMIT) * 4,
        device=dev,
        dtype=dt,
    )
    is_wheel = torch.tensor((False, False, False, True) * 4, device=dev)
    tau_leg = kp * (proc_isaac - qj_isaac) - kd * vj_isaac
    tau_wheel = W0_WHEEL_KD * (proc_isaac - vj_isaac)
    tau_raw = torch.where(is_wheel, tau_wheel, tau_leg)
    return torch.clamp(tau_raw, -eff, eff)


def w0_wheel_torque_sm(a_w_sm: torch.Tensor, dq_w_sm: torch.Tensor) -> torch.Tensor:
    return torch.clamp(
        W0_WHEEL_FF_SCALE * a_w_sm - W0_WHEEL_KD * dq_w_sm,
        -W0_WHEEL_EFFORT_LIMIT,
        W0_WHEEL_EFFORT_LIMIT,
    )


@dataclass(frozen=True)
class Native5DDeployContract:
    """Deployment interface contract (pure BASE; no privileged inputs or wheel-lock FSM)."""

    actor_proprio_dim: int = 54
    cmd_dim: int = 5
    total_actor_input_dim: int = 59
    action_dim: int = 16
    history_length: int = 1
    actual_height_in_actor: bool = False
    privileged_fz_in_actor: bool = False
    wm_latent_in_actor: bool = False
    ctrl_summary_10_in_actor: bool = False
    enable_wheel_lock_fsm: bool = False

    def validate(self) -> None:
        if (
            self.actor_proprio_dim != 54
            or self.cmd_dim != 5
            or self.total_actor_input_dim != 59
            or self.action_dim != 16
        ):
            raise ValueError("Unapproved deployment dimensions for D1 Policy M3E-3")
        if self.history_length != 1:
            raise ValueError(f"M3E-3 deploy contract expects history_length=1, got {self.history_length}")
        if any(
            (
                self.actual_height_in_actor,
                self.privileged_fz_in_actor,
                self.wm_latent_in_actor,
                self.ctrl_summary_10_in_actor,
                self.enable_wheel_lock_fsm,
            )
        ):
            raise ValueError("Deployment Actor must not contain privileged inputs or wheel-lock FSM")
