"""5D command term [vx, vy, wz, target_height, target_pitch] for D1-W0-5D-VelocityPose.

Reuses mature MB-YW/W0 semantics:
- vx in [-0.4, +0.4] m/s, vy fixed 0.0, wz in [-0.4, +0.4] rad/s
- rel_standing_envs = 0.25, heading_command = False
- Height curriculum: initial_range (0.38, 0.45) -> target_range (0.28, 0.45) with 0.04 m/s slew
- Pitch target: [-0.05, +0.05] rad (25% zero, 25% +bound, 25% -bound, 25% uniform),
  0.05 rad/s slew, gated by pitch_gate(h_cmd) = clamp((h_cmd - 0.30) / 0.10, 0, 1).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def pitch_gate_from_height(target_height: torch.Tensor) -> torch.Tensor:
  return ((target_height - 0.30) / 0.10).clamp(0.0, 1.0)


@dataclass(kw_only=True)
class VelocityPoseCommandCfg(CommandTermCfg):
  asset_name: str = "robot"
  resampling_time_range: tuple[float, float] = (5.0, 8.0)
  rel_standing_envs: float = 0.25
  heading_command: bool = False

  @dataclass
  class Ranges:
    lin_vel_x: tuple[float, float] = (-0.4, 0.4)
    lin_vel_y: tuple[float, float] = (0.0, 0.0)
    ang_vel_z: tuple[float, float] = (-0.4, 0.4)
    target_height: tuple[float, float] = (0.28, 0.45)
    target_pitch: tuple[float, float] = (-0.05, 0.05)

  ranges: Ranges = field(default_factory=Ranges)

  # Height curriculum (MB-style)
  height_reference_m: float = 0.45
  height_initial_range: tuple[float, float] = (0.38, 0.45)
  height_target_range: tuple[float, float] = (0.28, 0.45)
  height_curriculum_steps: int = 1500
  height_slew_rate_m_s: float = 0.04

  # Pitch slew
  pitch_slew_rate_rad_s: float = 0.05

  def build(self, env: ManagerBasedRlEnv) -> VelocityPoseCommand:
    return VelocityPoseCommand(self, env)


class VelocityPoseCommand(CommandTerm):
  cfg: VelocityPoseCommandCfg

  def __init__(self, cfg: VelocityPoseCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot = env.scene[cfg.asset_name]
    self._command = torch.zeros((self.num_envs, 5), device=self.device)
    self._command[:, 3] = cfg.height_reference_m
    self._height_target = torch.full(
      (self.num_envs,), cfg.height_reference_m, device=self.device
    )
    self._pitch_target = torch.zeros((self.num_envs,), device=self.device)
    self.is_standing_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_height"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_pitch"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self._command

  def _curriculum_progress(self) -> float:
    if self.cfg.height_curriculum_steps <= 0:
      return 1.0
    return max(
      0.0,
      min(1.0, float(self._env.common_step_counter) / float(self.cfg.height_curriculum_steps)),
    )

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)
    if n == 0:
      return
    r = torch.empty(n, device=self.device)
    self._command[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
    self._command[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
    self._command[env_ids, 2] = r.uniform_(*self.cfg.ranges.ang_vel_z)

    # Standing envs (zero horizontal velocity, height & pitch still active!)
    self.is_standing_env[env_ids] = (
      torch.rand(n, device=self.device) <= self.cfg.rel_standing_envs
    )
    stand_ids = env_ids[self.is_standing_env[env_ids]]
    if len(stand_ids) > 0:
      self._command[stand_ids, :3] = 0.0

    # MB-style height curriculum: floor moves linearly from initial_range[0] to target_range[0]
    prog = self._curriculum_progress()
    h_lo = self.cfg.height_initial_range[0] + prog * (
      self.cfg.height_target_range[0] - self.cfg.height_initial_range[0]
    )
    h_hi = self.cfg.height_target_range[1]
    h_vals = torch.empty(n, device=self.device).uniform_(h_lo, h_hi)
    h_choice = torch.rand(n, device=self.device)
    h_vals[h_choice < 0.25] = h_lo
    review = h_choice >= 0.75
    if review.any():
      h_vals[review] = torch.empty(int(review.sum()), device=self.device).uniform_(
        max(0.42, h_lo), h_hi
      )
    self._height_target[env_ids] = h_vals

    # Pitch command (25% zero, 25% +bound, 25% -bound, 25% uniform)
    p_lo, p_hi = self.cfg.ranges.target_pitch
    p_vals = torch.empty(n, device=self.device).uniform_(p_lo, p_hi)
    p_choice = torch.rand(n, device=self.device)
    p_vals[p_choice < 0.25] = 0.0
    p_vals[(p_choice >= 0.25) & (p_choice < 0.50)] = p_hi
    p_vals[(p_choice >= 0.50) & (p_choice < 0.75)] = p_lo
    self._pitch_target[env_ids] = p_vals

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    if env_ids is not None:
      # On reset, snap standing envs & reset command height/pitch cleanly
      if len(env_ids) == 0:
        return
      stand = self.is_standing_env[env_ids]
      if stand.any():
        self._command[env_ids[stand], :3] = 0.0
      self._command[env_ids, 3] = self._height_target[env_ids].clamp(
        self.cfg.height_target_range[0], self.cfg.height_target_range[1]
      )
      gate = pitch_gate_from_height(self._command[env_ids, 3])
      p_max = max(abs(self.cfg.ranges.target_pitch[0]), abs(self.cfg.ranges.target_pitch[1]))
      self._command[env_ids, 4] = (self._pitch_target[env_ids] * gate).clamp(-p_max, p_max)
      return

    # Per-step update across all environments
    if self.is_standing_env.any():
      self._command[self.is_standing_env, :3] = 0.0

    # Slew height command
    h_step = self.cfg.height_slew_rate_m_s * self._env.step_dt
    dh = (self._height_target - self._command[:, 3]).clamp(-h_step, h_step)
    self._command[:, 3] = (self._command[:, 3] + dh).clamp(
      self.cfg.height_target_range[0], self.cfg.height_target_range[1]
    )

    # Slew pitch command gated by height
    gate = pitch_gate_from_height(self._command[:, 3])
    p_step = self.cfg.pitch_slew_rate_rad_s * self._env.step_dt
    p_goal = self._pitch_target * gate
    dp = (p_goal - self._command[:, 4]).clamp(-p_step, p_step)
    p_max = max(abs(self.cfg.ranges.target_pitch[0]), abs(self.cfg.ranges.target_pitch[1]))
    p_lim = p_max * gate
    self._command[:, 4] = torch.maximum(
      torch.minimum(self._command[:, 4] + dp, p_lim), -p_lim
    )

  def _update_metrics(self) -> None:
    max_steps = self._env.max_episode_length
    v_b = self.robot.data.root_link_lin_vel_b
    w_b = self.robot.data.root_link_ang_vel_b
    g_b = self.robot.data.projected_gravity_b
    z = self.robot.data.root_link_pos_w[:, 2] - self._env.scene.env_origins[:, 2]
    act_pitch = torch.atan2(g_b[:, 0], torch.linalg.vector_norm(g_b[:, 1:], dim=-1))
    self.metrics["error_vel_xy"] += (
      torch.linalg.vector_norm(self._command[:, :2] - v_b[:, :2], dim=-1) / max_steps
    )
    self.metrics["error_vel_yaw"] += (self._command[:, 2] - w_b[:, 2]).abs() / max_steps
    self.metrics["error_height"] += (self._command[:, 3] - z).abs() / max_steps
    self.metrics["error_pitch"] += (self._command[:, 4] - act_pitch).abs() / max_steps
