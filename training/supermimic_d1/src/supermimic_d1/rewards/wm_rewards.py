"""Locomotion reward spec shared by the real env and the world-model env.

Ported from ddc_ddt-new ``d1_flat_config.py`` / ``d1h_flat_config.py`` reward
functions. The world-model env version (``locomotion_wm_reward``) is THE policy
training signal (BPTT); the real-env terms in ``sim_rewards.py`` mirror it for
data-collection logging and baseline comparison.

DDC convention kept: most penalties are gated by ``clamp(-g_b_z, 0, 1)`` so a
fallen robot stops accumulating them (they are then dominated by termination).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from supermimic_d1.constants import D1_JOINT_NAMES, D1H_JOINT_NAMES


@dataclass
class LocoRewardCfg:
  """Per-robot reward weights and constants (ddc_ddt-new scales)."""

  weights: dict[str, float] = field(default_factory=dict)
  tracking_sigma: float = 0.25
  yaw_sigma: float = 0.15
  height_sigma_wide: float = 0.08
  height_sigma_tight: float = 0.025
  pitch_sigma: float = 0.04
  base_height_target: float = 0.435
  command_dependent_sigma: bool = True  # ddc d1h tracking sigma style
  upright_gate: bool = True  # multiply penalties by clamp(-g_z, 0, 1)
  is_5d_w0: bool = False  # True for D1-W0-5D-VelocityPose
  use_executable_pitch: bool = False  # True for SM-4 (§4.2 level crouch + active pitch tracking)
  joint_names: tuple[str, ...] = ()  # Canonical state order, left/right by axle.

  @property
  def leg_symmetry_joint_names(self) -> tuple[str, ...]:
    return tuple(
      name for name in self.joint_names if name.endswith(("_thigh_joint", "_calf_joint"))
    )


D1_W0_5D_REWARD_CFG = LocoRewardCfg(
  weights={
    "track_lin_vel": 2.0,
    "track_ang_vel": 1.0,
    "track_height": 3.0,
    "track_pitch": 2.0,
    "orientation_target": -1.0,
    "lin_vel_z": -2.0,
    "ang_vel_xy": -0.05,
    "action_rate": -0.01,
    "dof_pos_limits": -10.0,
    "stand_still_vel": -0.5,
  },
  tracking_sigma=0.25,
  yaw_sigma=0.15,
  height_sigma_wide=0.08,
  height_sigma_tight=0.025,
  pitch_sigma=0.04,
  base_height_target=0.45,
  command_dependent_sigma=False,
  upright_gate=True,
  is_5d_w0=True,
  use_executable_pitch=False,
  joint_names=D1_JOINT_NAMES,
)


D1_W0_5D_SM4_REWARD_CFG = LocoRewardCfg(
  weights={
    "track_lin_vel": 2.0,
    "track_ang_vel": 1.0,
    "track_height": 3.0,
    "track_pitch": 2.0,
    "orientation_target": -1.0,
    "lin_vel_z": -2.0,
    "ang_vel_xy": -0.05,
    "action_rate": -0.01,
    "dof_pos_limits": -10.0,
    "stand_still_vel": -0.5,
    "locked_wheel_tau": -0.05,
  },
  tracking_sigma=0.25,
  yaw_sigma=0.15,
  height_sigma_wide=0.08,
  height_sigma_tight=0.025,
  pitch_sigma=0.04,
  base_height_target=0.45,
  command_dependent_sigma=False,
  upright_gate=True,
  is_5d_w0=True,
  use_executable_pitch=True,
  joint_names=D1_JOINT_NAMES,
)


D1_REWARD_CFG = LocoRewardCfg(
  weights={
    "track_lin_vel": 2.0,
    "track_ang_vel": 1.0,
    "lin_vel_z": -2.0,
    "orientation": -1.0,
    "orientation_y": -10.0,
    "ang_vel_xy": -0.05,
    "base_height": -1.0,
    "action_rate": -0.01,
    "upward": 0.5,
    "dof_pos_limits": -10.0,
    "keep_still": -0.5,
    "leg_symmetry": -0.05,
  },
  base_height_target=0.45,
  joint_names=D1_JOINT_NAMES,
)

D1H_REWARD_CFG = LocoRewardCfg(
  weights={
    "track_lin_vel_x": 30.0,
    "track_lin_vel_y": 20.0,
    "track_ang_vel": 15.0,
    "lin_vel_z": -1.0,
    "orientation": -20.0,
    "ang_vel_xy": -0.05,
    "base_height": -80.0,
    "action_rate": -0.1,
    "upward": 2.0,
    "dof_pos_limits": 0.0,  # ddc d1h costs.pos_limit = 0
    "keep_still": -0.5,
    "leg_symmetry": -0.4,
  },
  base_height_target=0.435,
  joint_names=D1H_JOINT_NAMES,
)


def _gate(g_b: torch.Tensor, enabled: bool) -> torch.Tensor:
  if not enabled:
    return torch.ones(g_b.shape[0], device=g_b.device)
  return torch.clamp(-g_b[..., 2], 0.0, 1.0)


def _upright_gate_07(g_b: torch.Tensor) -> torch.Tensor:
  """Exact W0 upright posture gate: clamp(-g_z, 0, 0.7) / 0.7."""
  return torch.clamp(-g_b[..., 2], 0.0, 0.7) / 0.7


def _actual_pitch(g_b: torch.Tensor) -> torch.Tensor:
  """Exact W0 body pitch from projected gravity: atan2(g_x, sqrt(g_y^2 + g_z^2))."""
  return torch.atan2(
    g_b[..., 0],
    torch.sqrt(torch.clamp(g_b[..., 1].square() + g_b[..., 2].square(), min=1e-12)),
  )


def _pitch_gate(target_height: torch.Tensor) -> torch.Tensor:
  return ((target_height - 0.30) / 0.10).clamp(0.0, 1.0)


def _locomotion_wm_reward_5d_w0(
  rep_state: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  command: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  cfg: LocoRewardCfg,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  """Exact W0-aligned 5D [vx, vy, wz, target_height, target_pitch] reward."""
  w = cfg.weights
  N = joint_state.shape[-1] // 2
  z = rep_state[..., 0]
  g_b = rep_state[..., 1:4]
  v_b = rep_state[..., 4:7]
  w_b = rep_state[..., 7:10]
  qj = rep_state[..., 10 : 10 + N]

  gate10 = _gate(g_b, cfg.upright_gate)
  gate07 = _upright_gate_07(g_b)
  h_cmd = command[..., 3]
  p_cmd = command[..., 4]

  terms: dict[str, torch.Tensor] = {}

  # 1. Longitudinal/planar linear velocity tracking (exact W0 sigma^2=0.25)
  err_xy = torch.sum(torch.square(command[..., :2] - v_b[..., :2]), dim=-1)
  terms["track_lin_vel"] = torch.exp(-err_xy / cfg.tracking_sigma) * gate07

  # 2. Bidirectional yaw velocity tracking (exact MB-YR verified sigma_yaw=0.15)
  err_wz = torch.square((command[..., 2] - w_b[..., 2]) / cfg.yaw_sigma)
  terms["track_ang_vel"] = torch.exp(-err_wz) * gate07

  # 3. Target height tracking (dual-scale kernel: wide 0.08 m + tight W0 0.025 m)
  err_h = z - h_cmd
  terms["track_height"] = (
    0.4 * torch.exp(-torch.square(err_h / cfg.height_sigma_wide))
    + 0.6 * torch.exp(-torch.square(err_h / cfg.height_sigma_tight))
  ) * gate07

  # 4. Target pitch tracking
  # SM-4 (§4.2): separate external requested pitch vs executable pitch p_exec = p_cmd * pitch_gate(h_cmd)
  # so level-attitude tracking stays active at low crouch (0.28 m -> p_exec = 0) without penalizing legal pitch!
  if cfg.use_executable_pitch:
    p_exec = p_cmd * _pitch_gate(h_cmd)
    err_p = _actual_pitch(g_b) - p_exec
    terms["track_pitch"] = torch.exp(-torch.square(err_p / cfg.pitch_sigma)) * gate07
    terms["orientation_target"] = gate10 * (
      torch.square(g_b[..., 0] - torch.sin(p_exec)) + torch.square(g_b[..., 1])
    )
  else:
    err_p = _actual_pitch(g_b) - p_cmd
    terms["track_pitch"] = (
      torch.exp(-torch.square(err_p / cfg.pitch_sigma)) * gate07 * _pitch_gate(h_cmd)
    )
    terms["orientation_target"] = gate10 * (
      torch.square(g_b[..., 0] - torch.sin(p_cmd)) + torch.square(g_b[..., 1])
    )

  # 6. Vertical linear velocity & roll/pitch angular velocity penalties
  terms["lin_vel_z"] = gate10 * torch.square(v_b[..., 2])
  terms["ang_vel_xy"] = gate10 * torch.sum(torch.square(w_b[..., :2]), dim=-1)

  # 7. Action smoothness
  terms["action_rate"] = gate10 * torch.sum(torch.square(action - last_action), dim=-1)

  # 8. Leg soft joint position limits (wheels have ±1e6 limits -> zero violation)
  lo, hi = soft_joint_pos_limits[..., 0], soft_joint_pos_limits[..., 1]
  out_of_limits = -(qj - lo).clamp(max=0.0) + (qj - hi).clamp(min=0.0)
  terms["dof_pos_limits"] = gate10 * torch.sum(out_of_limits, dim=-1)

  # 9. Smooth standing stability at zero horizontal command (does not fight crouch pose)
  cmd_lin = torch.linalg.vector_norm(command[..., :2], dim=-1)
  still = ((cmd_lin < 0.02) & (command[..., 2].abs() < 0.02)).float()
  terms["stand_still_vel"] = gate10 * still * (
    torch.sum(torch.square(v_b[..., :2]), dim=-1) + 0.5 * torch.square(w_b[..., 2])
  )

  total = torch.zeros_like(z)
  for name, value in terms.items():
    weight = w.get(name, 0.0)
    if weight != 0.0:
      total = total + weight * value
  return total, terms


def _tracking_sigma(error_cmd: torch.Tensor, base_sigma: float) -> torch.Tensor:
  """ddc d1h style command-magnitude-dependent sigma."""
  return base_sigma * (0.1 + error_cmd.abs()) / (0.25 + error_cmd.abs())


def _leg_symmetry_cost(
  joint_pos_rel: torch.Tensor, command: torch.Tensor, upright: torch.Tensor
) -> torch.Tensor:
  """Compare each axle's left and right thigh/calf offsets from neutral."""
  left, right = joint_pos_rel.unflatten(-1, (-1, 2, 2)).unbind(-2)
  excess = ((left - right).abs() - 0.08).clamp_min(0.0)
  pose_cost = (excess / 0.20).square().mean(dim=(-2, -1))
  linear_speed = torch.linalg.vector_norm(command[..., :2], dim=-1)
  linear_gate = (1.0 - linear_speed / 0.6).clamp(0.0, 1.0)
  yaw_gate = (1.0 - command[..., 2].abs() / 0.35).clamp(0.0, 1.0)
  return upright * linear_gate * yaw_gate * pose_cost


def locomotion_wm_reward(
  rep_state: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  command: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  default_joint_pos: torch.Tensor,
  cfg: LocoRewardCfg,
  *,
  leg_symmetry_joint_ids: Sequence[int] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  """Per-env scalar locomotion reward from world-model state.

  ``rep_state`` layout (gencoord): ``[z(1), g_b(3), v_b(3), w_b(3), qj(N), vj(N)]``.
  ``command`` is the body-frame velocity command ``[vx_b, vy_b, wz_b]``.
  Returns ``(total_reward (E,), per-term dict)`` — all differentiable.
  """
  if cfg.is_5d_w0 or command.shape[-1] == 5:
    return _locomotion_wm_reward_5d_w0(
      rep_state, joint_state, action, last_action, command, soft_joint_pos_limits, cfg
    )

  w = cfg.weights
  N = joint_state.shape[-1] // 2
  z = rep_state[..., 0]
  g_b = rep_state[..., 1:4]
  v_b = rep_state[..., 4:7]
  w_b = rep_state[..., 7:10]
  qj = rep_state[..., 10 : 10 + N]
  gate = _gate(g_b, cfg.upright_gate)

  terms: dict[str, torch.Tensor] = {}

  # --- Velocity tracking (ddc d1h style; d1 uses the same shape without the
  # per-axis split when lin_vel_y weight is absent). ---
  base_height_sigma = torch.clamp(z / cfg.base_height_target, 0.0, 1.0) + 0.2

  def _track(axis: int) -> torch.Tensor:
    err = torch.clamp(torch.square(command[..., axis] - v_b[..., axis]), 0.0, 1.0)
    if cfg.command_dependent_sigma:
      sigma = _tracking_sigma(command[..., axis], cfg.tracking_sigma)
    else:
      sigma = torch.full_like(err, cfg.tracking_sigma)
    return torch.exp(-err / sigma) * base_height_sigma

  if "track_lin_vel_x" in w:
    terms["track_lin_vel_x"] = _track(0)
  if "track_lin_vel_y" in w:
    terms["track_lin_vel_y"] = _track(1)
  if "track_lin_vel" in w:
    err = torch.sum(torch.square(command[..., :2] - v_b[..., :2]), dim=-1)
    terms["track_lin_vel"] = torch.exp(-err / cfg.tracking_sigma) * gate

  ang_err = torch.square(command[..., 2] - w_b[..., 2])
  if cfg.command_dependent_sigma:
    ang_sigma = _tracking_sigma(command[..., 2], cfg.tracking_sigma)
  else:
    ang_sigma = torch.full_like(ang_err, cfg.tracking_sigma)
  terms["track_ang_vel"] = torch.exp(-ang_err / ang_sigma) * base_height_sigma

  # --- Posture / stability penalties (gated, as in ddc). ---
  terms["lin_vel_z"] = gate * torch.square(v_b[..., 2])
  terms["orientation"] = gate * torch.sum(torch.square(g_b[..., :2]), dim=-1)
  if "orientation_y" in w:
    terms["orientation_y"] = gate * torch.square(g_b[..., 1])
  terms["ang_vel_xy"] = gate * torch.sum(torch.square(w_b[..., :2]), dim=-1)
  terms["base_height"] = gate * torch.square(z - cfg.base_height_target)
  terms["upward"] = 1.0 - torch.clamp(g_b[..., 2], -1.0, 1.0)
  if w.get("leg_symmetry", 0.0) != 0.0:
    if leg_symmetry_joint_ids is None:
      leg_symmetry_joint_ids = [
        cfg.joint_names.index(name) for name in cfg.leg_symmetry_joint_names
      ]
    joint_pos_rel = (
      qj[..., leg_symmetry_joint_ids] - default_joint_pos[..., leg_symmetry_joint_ids]
    )
    terms["leg_symmetry"] = _leg_symmetry_cost(joint_pos_rel, command, gate)

  # --- Smoothness / effort. ---
  terms["action_rate"] = gate * torch.sum(torch.square(action - last_action), dim=-1)

  # --- Joint limits (soft, matching ddc dof_pos_limits). ---
  lo, hi = soft_joint_pos_limits[..., 0], soft_joint_pos_limits[..., 1]
  out_of_limits = -(qj - lo).clamp(max=0.0) + (qj - hi).clamp(min=0.0)
  terms["dof_pos_limits"] = gate * torch.sum(out_of_limits, dim=-1)

  # --- Keep still at zero command (ddc keep_still). ---
  still = (torch.norm(command[..., :2], dim=-1) < 0.1).float()
  terms["keep_still"] = still * (1.0 + 10.0 * torch.norm(v_b[..., :2], dim=-1))

  total = torch.zeros_like(z)
  for name, value in terms.items():
    weight = w.get(name, 0.0)
    if weight != 0.0:
      total = total + weight * value
  return total, terms


def max_step_reward(cfg: LocoRewardCfg, reward_scale: float) -> float:
  """Bound the positive reward terms in the same units as the rollout."""
  term_maxima = {
    "track_lin_vel": 1.0,
    "track_lin_vel_x": 1.2,
    "track_lin_vel_y": 1.2,
    "track_ang_vel": 1.0 if cfg.is_5d_w0 else 1.2,
    "track_height": 1.0,
    "track_pitch": 1.0,
    "upward": 2.0,
    "orientation": 1.0,
    "orientation_y": 1.0,
  }
  return reward_scale * sum(
    weight * term_maxima.get(name, math.inf)
    for name, weight in cfg.weights.items()
    if weight > 0.0
  )
