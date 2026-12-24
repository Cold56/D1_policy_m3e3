"""D1/D1H locomotion rewards (real-env terms)."""

from supermimic_d1.rewards.sim_rewards import (
  ddc_ang_vel_xy,
  ddc_base_height,
  ddc_keep_still,
  ddc_joint_acc_penalty,
  ddc_joint_vel_penalty,
  ddc_lin_vel_z,
  ddc_orientation,
  ddc_orientation_y,
  ddc_track_ang_vel,
  ddc_track_lin_vel_x,
  ddc_track_lin_vel_y,
  ddc_upward,
)
from supermimic_d1.rewards.wm_rewards import (
  D1_REWARD_CFG,
  D1H_REWARD_CFG,
  LocoRewardCfg,
  locomotion_wm_reward,
  max_step_reward,
)

__all__ = [
  "D1_REWARD_CFG",
  "D1H_REWARD_CFG",
  "LocoRewardCfg",
  "ddc_ang_vel_xy",
  "ddc_base_height",
  "ddc_keep_still",
  "ddc_joint_acc_penalty",
  "ddc_joint_vel_penalty",
  "ddc_lin_vel_z",
  "ddc_orientation",
  "ddc_orientation_y",
  "ddc_track_ang_vel",
  "ddc_track_lin_vel_x",
  "ddc_track_lin_vel_y",
  "ddc_upward",
  "locomotion_wm_reward",
  "max_step_reward",
]
