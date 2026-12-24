"""Real-env (mjlab) reward terms mirroring the ddc_ddt-new locomotion rewards.

These run during world-model data collection; they are the same quantities as
``rewards/wm_rewards.py`` computed from simulator state, so collected returns
and imagined returns stay comparable. The world-model reward is the actual
training signal.
"""

from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg

from supermimic_d1.rewards.wm_rewards import (
  LocoRewardCfg,
  _gate,
  _leg_symmetry_cost,
  _tracking_sigma,
)

_DEFAULT = SceneEntityCfg("robot")


def _robot(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg):
  return env.scene[asset_cfg.name]


def _cmd(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Body-frame velocity command ``[vx_b, vy_b, wz_b]``."""
  return env.command_manager.get_command(command_name)


def _g_b(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  return _robot(env, asset_cfg).data.projected_gravity_b


def ddc_track_lin_vel_x(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT,
  cfg: LocoRewardCfg | None = None,
) -> torch.Tensor:
  cfg = cfg or LocoRewardCfg()
  robot = _robot(env, asset_cfg)
  v_b = robot.data.root_link_lin_vel_b
  z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  sigma_flag = torch.clamp(z / cfg.base_height_target, 0.0, 1.0) + 0.2
  cmd = _cmd(env, command_name)
  err = torch.clamp(torch.square(cmd[:, 0] - v_b[:, 0]), 0.0, 1.0)
  sigma = _tracking_sigma(cmd[:, 0], cfg.tracking_sigma)
  return torch.exp(-err / sigma) * sigma_flag


def ddc_track_lin_vel_y(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT,
  cfg: LocoRewardCfg | None = None,
) -> torch.Tensor:
  cfg = cfg or LocoRewardCfg()
  robot = _robot(env, asset_cfg)
  v_b = robot.data.root_link_lin_vel_b
  z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  sigma_flag = torch.clamp(z / cfg.base_height_target, 0.0, 1.0) + 0.2
  cmd = _cmd(env, command_name)
  err = torch.clamp(torch.square(cmd[:, 1] - v_b[:, 1]), 0.0, 1.0)
  sigma = _tracking_sigma(cmd[:, 1], cfg.tracking_sigma)
  return torch.exp(-err / sigma) * sigma_flag


def ddc_track_ang_vel(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT,
  cfg: LocoRewardCfg | None = None,
) -> torch.Tensor:
  cfg = cfg or LocoRewardCfg()
  robot = _robot(env, asset_cfg)
  w_b = robot.data.root_link_ang_vel_b
  z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  sigma_flag = torch.clamp(z / cfg.base_height_target, 0.0, 1.0) + 0.2
  cmd = _cmd(env, command_name)
  err = torch.square(cmd[:, 2] - w_b[:, 2])
  sigma = _tracking_sigma(cmd[:, 2], cfg.tracking_sigma)
  return torch.exp(-err / sigma) * sigma_flag


def ddc_upward(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT
) -> torch.Tensor:
  return 1.0 - torch.clamp(_g_b(env, asset_cfg)[:, 2], -1.0, 1.0)


def ddc_orientation(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT,
  cfg: LocoRewardCfg | None = None,
) -> torch.Tensor:
  cfg = cfg or LocoRewardCfg()
  return _gate(_g_b(env, asset_cfg), cfg.upright_gate) * torch.sum(
    torch.square(_g_b(env, asset_cfg)[:, :2]), dim=1
  )


def ddc_orientation_y(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT,
  cfg: LocoRewardCfg | None = None,
) -> torch.Tensor:
  cfg = cfg or LocoRewardCfg()
  return _gate(_g_b(env, asset_cfg), cfg.upright_gate) * torch.square(
    _g_b(env, asset_cfg)[:, 1]
  )


def ddc_lin_vel_z(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT,
  cfg: LocoRewardCfg | None = None,
) -> torch.Tensor:
  cfg = cfg or LocoRewardCfg()
  v_b = _robot(env, asset_cfg).data.root_link_lin_vel_b
  return _gate(_g_b(env, asset_cfg), cfg.upright_gate) * torch.square(v_b[:, 2])


def ddc_ang_vel_xy(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT,
  cfg: LocoRewardCfg | None = None,
) -> torch.Tensor:
  cfg = cfg or LocoRewardCfg()
  w_b = _robot(env, asset_cfg).data.root_link_ang_vel_b
  return _gate(_g_b(env, asset_cfg), cfg.upright_gate) * torch.sum(
    torch.square(w_b[:, :2]), dim=1
  )


def ddc_base_height(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT,
  cfg: LocoRewardCfg | None = None,
) -> torch.Tensor:
  cfg = cfg or LocoRewardCfg()
  robot = _robot(env, asset_cfg)
  z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return _gate(_g_b(env, asset_cfg), cfg.upright_gate) * torch.square(
    z - cfg.base_height_target
  )


def leg_symmetry(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  cfg: LocoRewardCfg,
  command_name: str = "twist",
) -> torch.Tensor:
  data = _robot(env, asset_cfg).data
  joint_ids = asset_cfg.joint_ids
  joint_pos_rel = data.joint_pos[..., joint_ids] - data.default_joint_pos[..., joint_ids]
  upright = _gate(data.projected_gravity_b, cfg.upright_gate)
  return _leg_symmetry_cost(joint_pos_rel, _cmd(env, command_name), upright)


def ddc_keep_still(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  v_b = _robot(env, asset_cfg).data.root_link_lin_vel_b
  cmd = _cmd(env, command_name)
  still = (torch.norm(cmd[:, :2], dim=1) < 0.1).float()
  return still * (1.0 + 10.0 * torch.norm(v_b[:, :2], dim=1))


def ddc_joint_vel_penalty(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT
) -> torch.Tensor:
  return torch.sum(torch.square(_robot(env, asset_cfg).data.joint_vel), dim=1)


def ddc_joint_acc_penalty(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT
) -> torch.Tensor:
  return torch.sum(torch.square(_robot(env, asset_cfg).data.joint_acc), dim=1)


# ---------------------------------------------------------------------------
# W0 5D VelocityPose real-env reward terms (exact 1:1 mirror of _locomotion_wm_reward_5d_w0)
# ---------------------------------------------------------------------------


def w0_5d_track_lin_vel(
  env: ManagerBasedRlEnv, command_name: str = "twist", cfg: LocoRewardCfg | None = None
) -> torch.Tensor:
  from supermimic_d1.rewards.wm_rewards import D1_W0_5D_REWARD_CFG, _upright_gate_07

  cfg = cfg or D1_W0_5D_REWARD_CFG
  robot = _robot(env, _DEFAULT)
  cmd = _cmd(env, command_name)
  err_xy = torch.sum(torch.square(cmd[:, :2] - robot.data.root_link_lin_vel_b[:, :2]), dim=-1)
  return torch.exp(-err_xy / cfg.tracking_sigma) * _upright_gate_07(robot.data.projected_gravity_b)


def w0_5d_track_ang_vel(
  env: ManagerBasedRlEnv, command_name: str = "twist", cfg: LocoRewardCfg | None = None
) -> torch.Tensor:
  from supermimic_d1.rewards.wm_rewards import D1_W0_5D_REWARD_CFG, _upright_gate_07

  cfg = cfg or D1_W0_5D_REWARD_CFG
  robot = _robot(env, _DEFAULT)
  cmd = _cmd(env, command_name)
  err_wz = torch.square((cmd[:, 2] - robot.data.root_link_ang_vel_b[:, 2]) / cfg.yaw_sigma)
  return torch.exp(-err_wz) * _upright_gate_07(robot.data.projected_gravity_b)


def w0_5d_track_height(
  env: ManagerBasedRlEnv, command_name: str = "twist", cfg: LocoRewardCfg | None = None
) -> torch.Tensor:
  from supermimic_d1.rewards.wm_rewards import D1_W0_5D_REWARD_CFG, _upright_gate_07

  cfg = cfg or D1_W0_5D_REWARD_CFG
  robot = _robot(env, _DEFAULT)
  z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  err_h = z - _cmd(env, command_name)[:, 3]
  return (
    0.4 * torch.exp(-torch.square(err_h / cfg.height_sigma_wide))
    + 0.6 * torch.exp(-torch.square(err_h / cfg.height_sigma_tight))
  ) * _upright_gate_07(robot.data.projected_gravity_b)


def w0_5d_track_pitch(
  env: ManagerBasedRlEnv, command_name: str = "twist", cfg: LocoRewardCfg | None = None
) -> torch.Tensor:
  from supermimic_d1.rewards.wm_rewards import (
    D1_W0_5D_REWARD_CFG,
    _actual_pitch,
    _pitch_gate,
    _upright_gate_07,
  )

  cfg = cfg or D1_W0_5D_REWARD_CFG
  robot = _robot(env, _DEFAULT)
  cmd = _cmd(env, command_name)
  g_b = robot.data.projected_gravity_b
  if cfg.use_executable_pitch:
    p_exec = cmd[:, 4] * _pitch_gate(cmd[:, 3])
    err_p = _actual_pitch(g_b) - p_exec
    return torch.exp(-torch.square(err_p / cfg.pitch_sigma)) * _upright_gate_07(g_b)
  err_p = _actual_pitch(g_b) - cmd[:, 4]
  return (
    torch.exp(-torch.square(err_p / cfg.pitch_sigma))
    * _upright_gate_07(g_b)
    * _pitch_gate(cmd[:, 3])
  )


def w0_5d_orientation_target(
  env: ManagerBasedRlEnv, command_name: str = "twist", cfg: LocoRewardCfg | None = None
) -> torch.Tensor:
  from supermimic_d1.rewards.wm_rewards import D1_W0_5D_REWARD_CFG, _pitch_gate

  cfg = cfg or D1_W0_5D_REWARD_CFG
  g_b = _g_b(env, _DEFAULT)
  cmd = _cmd(env, command_name)
  p_tgt = cmd[:, 4] * _pitch_gate(cmd[:, 3]) if cfg.use_executable_pitch else cmd[:, 4]
  return _gate(g_b, cfg.upright_gate) * (
    torch.square(g_b[:, 0] - torch.sin(p_tgt)) + torch.square(g_b[:, 1])
  )


def w0_5d_locked_wheel_tau(
  env: ManagerBasedRlEnv, cfg: LocoRewardCfg | None = None
) -> torch.Tensor:
  """§4.3 Bounded locked-mode wheel holding-torque regularization (unloads unnecessary leg-wheel fight)."""
  from supermimic_d1.rewards.wm_rewards import D1_W0_5D_SM4_REWARD_CFG
  from supermimic_d1.hybrid.controller import MODE_LOCKED
  from supermimic_d1.w0_mapping import W0_WHEEL_EFFORT_LIMIT

  cfg = cfg or D1_W0_5D_SM4_REWARD_CFG
  g_b = _g_b(env, _DEFAULT)
  whl_term = env.action_manager.get_term("wheel_vel")
  is_lck = (whl_term.ctrl_state.mode == MODE_LOCKED).float() * whl_term.ctrl_state.lock_blend
  tau_norm = (whl_term.last_tau_w_mean / W0_WHEEL_EFFORT_LIMIT).clamp(-1.0, 1.0)
  return _gate(g_b, cfg.upright_gate) * is_lck * tau_norm.square().mean(dim=-1)


def w0_5d_action_rate(
  env: ManagerBasedRlEnv, cfg: LocoRewardCfg | None = None
) -> torch.Tensor:
  from supermimic_d1.rewards.wm_rewards import D1_W0_5D_REWARD_CFG

  cfg = cfg or D1_W0_5D_REWARD_CFG
  g_b = _g_b(env, _DEFAULT)
  diff = env.action_manager.action - env.action_manager.prev_action
  return _gate(g_b, cfg.upright_gate) * torch.sum(torch.square(diff), dim=-1)


def w0_5d_dof_pos_limits(
  env: ManagerBasedRlEnv, cfg: LocoRewardCfg | None = None
) -> torch.Tensor:
  from supermimic_d1.rewards.wm_rewards import D1_W0_5D_REWARD_CFG

  cfg = cfg or D1_W0_5D_REWARD_CFG
  robot = _robot(env, _DEFAULT)
  g_b = robot.data.projected_gravity_b
  qj = robot.data.joint_pos
  lo = robot.data.soft_joint_pos_limits[..., 0]
  hi = robot.data.soft_joint_pos_limits[..., 1]
  out = -(qj - lo).clamp(max=0.0) + (qj - hi).clamp(min=0.0)
  return _gate(g_b, cfg.upright_gate) * torch.sum(out, dim=-1)


def w0_5d_stand_still_vel(
  env: ManagerBasedRlEnv, command_name: str = "twist", cfg: LocoRewardCfg | None = None
) -> torch.Tensor:
  from supermimic_d1.rewards.wm_rewards import D1_W0_5D_REWARD_CFG

  cfg = cfg or D1_W0_5D_REWARD_CFG
  robot = _robot(env, _DEFAULT)
  cmd = _cmd(env, command_name)
  g_b = robot.data.projected_gravity_b
  v_b = robot.data.root_link_lin_vel_b
  w_b = robot.data.root_link_ang_vel_b
  still = ((torch.linalg.vector_norm(cmd[:, :2], dim=-1) < 0.02) & (cmd[:, 2].abs() < 0.02)).float()
  return _gate(g_b, cfg.upright_gate) * still * (
    torch.sum(torch.square(v_b[:, :2]), dim=-1) + 0.5 * torch.square(w_b[:, 2])
  )
