"""Shared SM-2X cross-simulator evaluation contract, standalone actor, and real wheel-contact slip.

Compatible with BOTH Python 3.11 (Isaac Lab torch 2.7.0+cu128) and Python 3.13 (mjlab torch 2.14.1+cu130)
with zero cross-environment dependency leakage.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

# Exact W0 leg-major joint order (shared by d1_w0_robot.xml MJCF and Isaac Lab W0 CHASSIS_JOINT_NAMES)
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
W0_WHEEL_INDICES_LEG_MAJOR: tuple[int, ...] = (3, 7, 11, 15)
SM_WHEEL_INDICES: tuple[int, ...] = (12, 13, 14, 15)

ISAAC_TO_SM: tuple[int, ...] = tuple(W0_ISAAC_JOINT_ORDER.index(n) for n in SM_ACTION_ORDER)
SM_TO_ISAAC: tuple[int, ...] = tuple(SM_ACTION_ORDER.index(n) for n in W0_ISAAC_JOINT_ORDER)

W0_WHEEL_RADIUS_M: float = 0.0870
W0_DEFAULT_Q_LEG_MAJOR: tuple[float, ...] = (
    0.0, 0.8, -1.5, 0.0,
    0.0, 0.8, -1.5, 0.0,
    0.0, 0.8, -1.5, 0.0,
    0.0, 0.8, -1.5, 0.0,
)
W0_DEFAULT_Q_SM_LEG: tuple[float, ...] = (
    0.0, 0.8, -1.5,
    0.0, 0.8, -1.5,
    0.0, 0.8, -1.5,
    0.0, 0.8, -1.5,
)
W0_POS_SCALE_SM_LEG: tuple[float, ...] = (
    0.125, 0.25, 0.25,
    0.125, 0.25, 0.25,
    0.125, 0.25, 0.25,
    0.125, 0.25, 0.25,
)
W0_LEG_POS_CLIP_SM: tuple[tuple[float, float], ...] = (
    (-0.7854, 0.7854), (-1.8326, 3.4034), (-2.72, -0.85),
    (-0.7854, 0.7854), (-1.8326, 3.4034), (-2.72, -0.85),
    (-0.7854, 0.7854), (-1.8326, 3.4034), (-2.72, -0.85),
    (-0.7854, 0.7854), (-1.8326, 3.4034), (-2.72, -0.85),
)
W0_WHEEL_FF_SCALE: float = 2.5
W0_WHEEL_KD: float = 0.5
W0_WHEEL_VEL_SCALE: float = 5.0
W0_WHEEL_EFFORT_LIMIT: float = 12.0

PARENT_CKPTS_BASE = Path(__file__).resolve().parents[2] / "runs" / "parent_checkpoints"
PARENT_CKPT_NAMES: tuple[str, ...] = ("milestone_1000k", "milestone_2500k", "milestone_5120k")
EVAL_SEEDS: tuple[int, ...] = (101, 202, 303)


def w0_sm_action_bounds(device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Exact match to supermimic_d1.actions.d1_w0_action_limits."""
    lo_t = torch.tensor([c[0] for c in W0_LEG_POS_CLIP_SM], device=device, dtype=torch.float32)
    hi_t = torch.tensor([c[1] for c in W0_LEG_POS_CLIP_SM], device=device, dtype=torch.float32)
    off = torch.tensor(W0_DEFAULT_Q_SM_LEG, device=device, dtype=torch.float32)
    sc = torch.tensor(W0_POS_SCALE_SM_LEG, device=device, dtype=torch.float32)
    raw_lo = (lo_t - off) / sc
    raw_hi = (hi_t - off) / sc
    w_lo = torch.full((4,), -6.0, device=device, dtype=torch.float32)
    w_hi = torch.full((4,), 6.0, device=device, dtype=torch.float32)
    return torch.cat([torch.minimum(raw_lo, raw_hi), w_lo]), torch.cat([torch.maximum(raw_lo, raw_hi), w_hi])


class StandaloneEmpiricalNorm(nn.Module):
    """Exact bit-for-bit match to rsl_rl.modules.EmpiricalNormalization (eps=1e-2)."""

    def __init__(self, dim: int, eps: float = 1e-2) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("_mean", torch.zeros(1, dim))
        self.register_buffer("_var", torch.ones(1, dim))
        self.register_buffer("_std", torch.ones(1, dim))
        self.register_buffer("count", torch.tensor(0, dtype=torch.int64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self._mean) / (self._std + self.eps)


def _build_supermimic_mlp(in_dim: int, hidden_dims: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur = in_dim
    for h in hidden_dims:
        layers.extend([nn.Linear(cur, h), nn.LayerNorm(h), nn.GELU()])
        cur = h
    layers.append(nn.Linear(cur, out_dim))
    return nn.Sequential(*layers)


class SM2ActorStandalone(nn.Module):
    """Pure-PyTorch replica of supermimic MultiEncoderAE (54D proprio + 5D goal -> 16D SM action)."""

    def __init__(
        self,
        obs_dim: int = 54,
        goal_dim: int = 5,
        action_dim: int = 16,
        latent_dim: int = 32,
        hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256),
        history_length: int = 1,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.goal_dim = goal_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.history_length = history_length
        self.obs_normalizer = StandaloneEmpiricalNorm(obs_dim)
        self.goal_normalizers = nn.ModuleDict({"velocity": StandaloneEmpiricalNorm(goal_dim)})
        self.encoders = nn.ModuleDict(
            {"velocity": _build_supermimic_mlp(goal_dim, hidden_dims, latent_dim)}
        )
        self.decoder = _build_supermimic_mlp(
            latent_dim + history_length * obs_dim, hidden_dims, action_dim
        )

    @classmethod
    def from_checkpoint(cls, actor_pt: Path | str, device: torch.device | str = "cpu") -> "SM2ActorStandalone":
        sd = torch.load(str(actor_pt), map_location="cpu", weights_only=True)
        obs_dim = int(sd["obs_normalizer._mean"].shape[-1])
        goal_dim = int(sd["goal_normalizers.velocity._mean"].shape[-1])
        latent_dim = int(sd["encoders.velocity.12.weight"].shape[0])
        action_dim = int(sd["decoder.12.weight"].shape[0])
        hist_len = (int(sd["decoder.0.weight"].shape[1]) - latent_dim) // obs_dim
        model = cls(
            obs_dim=obs_dim,
            goal_dim=goal_dim,
            action_dim=action_dim,
            latent_dim=latent_dim,
            history_length=hist_len,
        )
        missing, unexpected = model.load_state_dict(sd, strict=True)
        assert not missing and not unexpected, f"State dict mismatch: {missing} {unexpected}"
        model.eval().to(device)
        for p in model.parameters():
            p.requires_grad_(False)
        return model

    def forward(self, proprio_54: torch.Tensor, goal_5: torch.Tensor) -> torch.Tensor:
        """proprio_54: (B, 54) or (B, H, 54); goal_5: (B, 5) -> raw SM action (B, 16)."""
        if proprio_54.ndim == 2:
            hist = proprio_54.unsqueeze(1)
        else:
            hist = proprio_54
        g_n = self.goal_normalizers["velocity"](goal_5)
        z = torch.tanh(self.encoders["velocity"](g_n))
        h_n = self.obs_normalizer(hist)
        return self.decoder(torch.cat([z, h_n.flatten(start_dim=1)], dim=-1))


def build_sm2_actor_obs(
    projected_gravity_b: torch.Tensor,
    base_ang_vel_b: torch.Tensor,
    joint_pos_leg_major: torch.Tensor,
    joint_vel_leg_major: torch.Tensor,
    last_action_sm: torch.Tensor,
) -> torch.Tensor:
    """Build exact 54D deploy-shape proprio obs matching mjlab _sensor_actor_group.

    - [0:3]   projected_gravity_b
    - [3:6]   base_ang_vel_b (IMU gyro, body frame)
    - [6:22]  joint_pos_rel in leg-major order with wheel angles [3,7,11,15] masked to 0
    - [22:38] joint_vel_rel in leg-major order (wheels unmasked)
    - [38:54] last_action in SM leg-then-wheel order
    """
    dev = projected_gravity_b.device
    default_q = torch.tensor(W0_DEFAULT_Q_LEG_MAJOR, device=dev, dtype=torch.float32)
    q_masked = joint_pos_leg_major.clone()
    q_masked[:, list(W0_WHEEL_INDICES_LEG_MAJOR)] = 0.0
    q_rel = q_masked - default_q
    return torch.cat(
        [projected_gravity_b, base_ang_vel_b, q_rel, joint_vel_leg_major, last_action_sm], dim=-1
    )


def sm_action_to_w0_targets(
    action_sm_clamped: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert clamped 16D SM action -> (leg_pos_target_sm_12, wheel_vel_target_4).

    Also note exact W0 wheel torque law: tau_w = clip(2.5*a_w - 0.5*dq_w, -12, 12)
    = clip(0.5 * (5.0*a_w - dq_w), -12, 12).
    """
    dev = action_sm_clamped.device
    off = torch.tensor(W0_DEFAULT_Q_SM_LEG, device=dev, dtype=torch.float32)
    sc = torch.tensor(W0_POS_SCALE_SM_LEG, device=dev, dtype=torch.float32)
    leg_q_target = off + sc * action_sm_clamped[:, :12]
    wheel_vel_target = W0_WHEEL_VEL_SCALE * action_sm_clamped[:, 12:16]
    return leg_q_target, wheel_vel_target


def quat_rotate_wxyz(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector v (..., 3) by unit quaternion q (..., 4) in wxyz order."""
    w = q[..., 0:1]
    xyz = q[..., 1:4]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def quat_rotate_inv_wxyz(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector v (..., 3) by conjugate of unit quaternion q (..., 4) in wxyz order."""
    q_conj = torch.cat([q[..., 0:1], -q[..., 1:4]], dim=-1)
    return quat_rotate_wxyz(q_conj, v)


def compute_real_wheel_contact_slip(
    wheel_pos_w: torch.Tensor,
    wheel_lin_vel_w: torch.Tensor,
    wheel_ang_vel_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    wheel_radius: float = W0_WHEEL_RADIUS_M,
    wheel_contact_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Exact 3D wheel-ground contact material-point slip velocity (contract §5).

    v_contact_w = v_wheel_center_w + omega_wheel_w x r_contact_w
    where r_contact_w = [0, 0, -wheel_radius] (downward vector from wheel center to flat ground contact).
    Decomposed into chassis horizontal heading frame (forward x_h, left y_h):
    - slip_long: longitudinal contact-point slip along chassis horizontal forward axis
    - slip_lat:  lateral contact-point slip along chassis horizontal left axis
    - slip_xy:   sqrt(slip_long^2 + slip_lat^2)
    Masked by wheel_contact_mask (True = in ground contact; False = lifted/airborne -> excluded).
    All inputs:
      wheel_pos_w, wheel_lin_vel_w, wheel_ang_vel_w: (B, 4, 3)
      root_quat_w: (B, 4) wxyz
      wheel_contact_mask: (B, 4) bool (if None, inferred from wheel_pos_w[..., 2] <= wheel_radius + 0.020)
    """
    B = wheel_lin_vel_w.shape[0]
    dev = wheel_lin_vel_w.device
    if wheel_contact_mask is None:
        wheel_contact_mask = wheel_pos_w[..., 2] <= (wheel_radius + 0.020)
    r_contact_w = torch.zeros((B, 4, 3), device=dev, dtype=wheel_lin_vel_w.dtype)
    r_contact_w[..., 2] = -float(wheel_radius)
    v_contact_w = wheel_lin_vel_w + torch.cross(wheel_ang_vel_w, r_contact_w, dim=-1)

    # Chassis horizontal heading axes in world frame
    ex_b = torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=wheel_lin_vel_w.dtype).expand(B, 3)
    fwd_w = quat_rotate_wxyz(root_quat_w, ex_b)
    fwd_h = torch.stack([fwd_w[:, 0], fwd_w[:, 1], torch.zeros_like(fwd_w[:, 0])], dim=-1)
    fwd_h = fwd_h / fwd_h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    left_h = torch.stack([-fwd_h[:, 1], fwd_h[:, 0], torch.zeros_like(fwd_h[:, 0])], dim=-1)

    slip_long = (v_contact_w * fwd_h.unsqueeze(1)).sum(dim=-1)  # (B, 4)
    slip_lat = (v_contact_w * left_h.unsqueeze(1)).sum(dim=-1)   # (B, 4)
    slip_xy = torch.sqrt(slip_long.square() + slip_lat.square() + 1e-12)

    m = wheel_contact_mask.to(wheel_lin_vel_w.dtype)
    denom = m.sum(dim=-1).clamp_min(1.0)
    return {
        "v_contact_w": v_contact_w,
        "slip_long": slip_long,
        "slip_lat": slip_lat,
        "slip_xy": slip_xy,
        "contact_mask": wheel_contact_mask,
        "mean_abs_slip_long": (slip_long.abs() * m).sum(dim=-1) / denom,
        "mean_abs_slip_lat": (slip_lat.abs() * m).sum(dim=-1) / denom,
        "mean_slip_xy": (slip_xy * m).sum(dim=-1) / denom,
        "any_contact": wheel_contact_mask.any(dim=-1),
        "lift_frac": (~wheel_contact_mask).float().mean(dim=-1),
    }


def build_sm2x_scenarios() -> list[dict[str, Any]]:
    """Exact 16 SM-2X scenarios: 12 SM-2 base scenarios + 4 §3.1 supplementary scenarios.

    Total runs across both simulators:
      Base: 3 ckpts x 12 scenarios x 3 seeds x 2 sims = 216 runs
      Supp: 3 ckpts x  4 scenarios x 3 seeds x 2 sims =  72 runs
      Total = 288 runs (exact match to §3.1 & §16 budget cap).
    Each scenario runs 200 control steps (4.0 s @ 50 Hz; settle/transient in first 100 steps [0..2s],
    steady evaluation in steps [100..200] for base; 2-phase split [0..2s] & [2..4s] for supp).
    """
    base = [
        {"name": "stand_h035", "group": "base", "cmd": (0.0, 0.0, 0.0, 0.35, 0.0)},
        {"name": "height_028", "group": "base", "cmd": (0.0, 0.0, 0.0, 0.28, 0.0)},
        {"name": "height_030", "group": "base", "cmd": (0.0, 0.0, 0.0, 0.30, 0.0)},
        {"name": "height_034", "group": "base", "cmd": (0.0, 0.0, 0.0, 0.34, 0.0)},
        {"name": "height_042", "group": "base", "cmd": (0.0, 0.0, 0.0, 0.42, 0.0)},
        {"name": "pitch_pos005", "group": "base", "cmd": (0.0, 0.0, 0.0, 0.40, 0.05)},
        {"name": "pitch_neg005", "group": "base", "cmd": (0.0, 0.0, 0.0, 0.40, -0.05)},
        {"name": "vx_pos030", "group": "base", "cmd": (0.30, 0.0, 0.0, 0.35, 0.0)},
        {"name": "vx_neg030", "group": "base", "cmd": (-0.30, 0.0, 0.0, 0.35, 0.0)},
        {"name": "wz_pos030", "group": "base", "cmd": (0.0, 0.0, 0.30, 0.35, 0.0)},
        {"name": "wz_neg030", "group": "base", "cmd": (0.0, 0.0, -0.30, 0.35, 0.0)},
        {"name": "low_vx_005", "group": "base", "cmd": (0.05, 0.0, 0.0, 0.35, 0.0)},
    ]
    # 4 supplementary scenarios covering ALL §3.1 items:
    # 1) low-speed +/-0.05 m/s bidir
    # 2) low-speed +/-0.05 rad/s yaw bidir
    # 3) +/-0.30 m/s motion reversal
    # 4) coupled non-zero vx + wz + height + pitch joint command
    supp = [
        {
            "name": "sup_low_vx_pm005",
            "group": "supp",
            "cmd_p1": (0.05, 0.0, 0.0, 0.35, 0.0),
            "cmd_p2": (-0.05, 0.0, 0.0, 0.35, 0.0),
        },
        {
            "name": "sup_low_wz_pm005",
            "group": "supp",
            "cmd_p1": (0.0, 0.0, 0.05, 0.35, 0.0),
            "cmd_p2": (0.0, 0.0, -0.05, 0.35, 0.0),
        },
        {
            "name": "sup_vx_reversal",
            "group": "supp",
            "cmd_p1": (0.30, 0.0, 0.0, 0.35, 0.0),
            "cmd_p2": (-0.30, 0.0, 0.0, 0.35, 0.0),
        },
        {
            "name": "sup_coupled_vel_pose",
            "group": "supp",
            "cmd_p1": (0.25, 0.0, 0.15, 0.32, 0.02),
            "cmd_p2": (-0.25, 0.0, -0.15, 0.40, -0.04),
        },
    ]
    return base + supp


def scenario_cmd_at_step(sc: dict[str, Any], step: int, total_steps: int = 200) -> tuple[float, float, float, float, float]:
    """Return 5D command [vx, vy, wz, h, pitch] at 50 Hz step."""
    if sc["group"] == "base":
        return sc["cmd"]
    half = total_steps // 2
    return sc["cmd_p1"] if step < half else sc["cmd_p2"]
