"""Shared D1 / D1H constants ported from ddc_ddt-new configs.

D1  — wheeled quadruped, 16 joints: FL/FR/RL/RR x (hip, thigh, calf, foot-wheel).
D1H — wheeled biped,    8 joints:  FL/FR x (hip, thigh, calf, foot-wheel).

Control contract (from ddc_ddt-new ``d1_flat_config.py`` / ``d1h_flat_config.py``):
hip/thigh/calf are PD position targets, foot joints are wheel velocity targets.
"""

from __future__ import annotations

D1_LEG_IDS = ("FL", "FR", "RL", "RR")
D1H_LEG_IDS = ("FL", "FR")

D1_JOINT_NAMES: tuple[str, ...] = tuple(
  f"{leg}_{part}_joint" for leg in D1_LEG_IDS for part in ("hip", "thigh", "calf", "foot")
)
D1H_JOINT_NAMES: tuple[str, ...] = tuple(
  f"{leg}_{part}_joint" for leg in D1H_LEG_IDS for part in ("hip", "thigh", "calf", "foot")
)

D1_LEG_JOINTS: tuple[str, ...] = tuple(j for j in D1_JOINT_NAMES if not j.endswith("_foot_joint"))
D1H_LEG_JOINTS: tuple[str, ...] = tuple(j for j in D1H_JOINT_NAMES if not j.endswith("_foot_joint"))
D1_WHEEL_JOINTS: tuple[str, ...] = tuple(j for j in D1_JOINT_NAMES if j.endswith("_foot_joint"))
D1H_WHEEL_JOINTS: tuple[str, ...] = tuple(j for j in D1H_JOINT_NAMES if j.endswith("_foot_joint"))

# PD gains from ddc_ddt-new control configs.
LEG_STIFFNESS = 40.0  # [N*m/rad] hip / thigh / calf
LEG_DAMPING = 1.0  # [N*m*s/rad]
WHEEL_STIFFNESS = 10.0  # [N*m/rad] foot (ddc uses p_gains on wheel velocity error)
WHEEL_DAMPING = 0.5  # [N*m*s/rad]

LEG_EFFORT_LIMIT = 80.0  # MJCF actuatorfrcrange
WHEEL_EFFORT_LIMIT = 12.0

# Action scaling (ddc_ddt-new control configs).
D1_ACTION_SCALE = 0.25
D1H_ACTION_SCALE = 0.5
HIP_SCALE_REDUCTION = 0.5
WHEEL_VEL_SCALE = 10.0  # ddc d1 vel_scale: wheel target = action * 10 [rad/s]

# Default joint angles (ddc_ddt-new init_state).
D1_DEFAULT_JOINT_POS: dict[str, float] = {
  "FL_hip_joint": 0.1, "FR_hip_joint": -0.1, "RL_hip_joint": 0.1, "RR_hip_joint": -0.1,
  "FL_thigh_joint": 0.8, "FR_thigh_joint": 0.8, "RL_thigh_joint": 1.0, "RR_thigh_joint": 1.0,
  "FL_calf_joint": -1.5, "FR_calf_joint": -1.5, "RL_calf_joint": -1.5, "RR_calf_joint": -1.5,
  "FL_foot_joint": 0.0, "FR_foot_joint": 0.0, "RL_foot_joint": 0.0, "RR_foot_joint": 0.0,
}
D1H_DEFAULT_JOINT_POS: dict[str, float] = {
  "FL_hip_joint": 0.0, "FR_hip_joint": 0.0,
  "FL_thigh_joint": 0.8, "FR_thigh_joint": 0.8,
  "FL_calf_joint": -1.5, "FR_calf_joint": -1.5,
  "FL_foot_joint": 0.0, "FR_foot_joint": 0.0,
}
D1_INIT_POS = (0.0, 0.0, 0.60)
D1H_INIT_POS = (0.0, 0.0, 0.50)

D1_BASE_HEIGHT_TARGET = 0.45
D1H_BASE_HEIGHT_TARGET = 0.435

# Velocity command ranges (ddc_ddt-new commands.ranges, pre-curriculum).
D1_CMD_RANGES = {"lin_vel_x": (-1.0, 1.0), "lin_vel_y": (-1.0, 1.0), "ang_vel_z": (-1.0, 1.0)}
D1H_CMD_RANGES = {"lin_vel_x": (-1.0, 1.0), "lin_vel_y": (-0.5, 0.5), "ang_vel_z": (-0.5, 0.5)}

# Base body / sensor names shared by both MJCFs.
BASE_BODY = "base_link"
IMU_SITE = "trunk_imu"
FOOT_BODIES_D1 = tuple(f"{leg}_foot" for leg in D1_LEG_IDS)
FOOT_BODIES_D1H = tuple(f"{leg}_foot" for leg in D1H_LEG_IDS)
