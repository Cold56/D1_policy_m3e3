"""Real-aligned W0 16-DoF bare chassis EntityCfg for SM-1/SM-2 (D1-W0-5D-VelocityPose).

Matches live W0 Isaac Lab `D1InstalledPitchAdaptEnvCfg` + `d1_installed_dynamics_only.urdf`:
- Zero passive joint damping / armature / frictionloss
- Leg PD: hip Kp=100 Kd=4.0, thigh/calf Kp=80 Kd=2.5, effort=80 Nm, armature=0
- Wheel torque law at 200 Hz: tau_w = clip(2.5*a_w - 0.5*dq_w, -12, 12) via
  BuiltinVelocityActuatorCfg(damping=0.5, effort_limit=12.0, armature=0.0) + scale=5.0
- Self-collisions disabled (contype=0, conaffinity=1 vs terrain contype=1, conaffinity=1)
- Nominal foot friction = 1.0, init_pos = (0, 0, 0.48), default_q = (0, 0.8, -1.5, 0)
"""
from __future__ import annotations

from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg, BuiltinVelocityActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from supermimic_d1.w0_mapping import (
  SM_WHEEL_ACTION_ORDER,
  W0_DEFAULT_JOINT_POS,
  W0_HIP_JOINTS,
  W0_HIP_KD,
  W0_HIP_KP,
  W0_INIT_POS,
  W0_LEG_EFFORT_LIMIT,
  W0_NOMINAL_FRICTION,
  W0_THIGH_CALF_JOINTS,
  W0_THIGH_CALF_KD,
  W0_THIGH_CALF_KP,
  W0_WHEEL_EFFORT_LIMIT,
  W0_WHEEL_KD,
)

_ASSET_DIR = Path(__file__).resolve().parents[5] / "assets" / "robot" / "mjlab"


def _d1_w0_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(_ASSET_DIR / "d1_w0_robot.xml"))
  # Remove placeholder XML motors so only W0 aligned actuators exist (model.nu == 16).
  for actuator in list(spec.actuators):
    spec.delete(actuator)
  return spec


# Self-collisions disabled (contype=0, conaffinity=1) while terrain (contype=1, conaffinity=1)
# retains full robot-ground contact: (0 & 1) | (1 & 1) = 1 vs robot-robot (0 & 1) | (0 & 1) = 0.
_W0_ROBOT_COLLISION = CollisionCfg(
  geom_names_expr=(r".*_collision(?:_\d+)?$",),
  contype=0,
  conaffinity=1,
  condim={r".*_foot_collision$": 3, ".*": 1},
  priority={r".*_foot_collision$": 1, ".*": 0},
  friction={r".*_foot_collision$": (W0_NOMINAL_FRICTION,)},
)

D1_W0_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    BuiltinPositionActuatorCfg(
      target_names_expr=W0_HIP_JOINTS,
      stiffness=W0_HIP_KP,
      damping=W0_HIP_KD,
      effort_limit=W0_LEG_EFFORT_LIMIT,
      armature=0.0,
      frictionloss=0.0,
    ),
    BuiltinPositionActuatorCfg(
      target_names_expr=W0_THIGH_CALF_JOINTS,
      stiffness=W0_THIGH_CALF_KP,
      damping=W0_THIGH_CALF_KD,
      effort_limit=W0_LEG_EFFORT_LIMIT,
      armature=0.0,
      frictionloss=0.0,
    ),
    BuiltinVelocityActuatorCfg(
      target_names_expr=SM_WHEEL_ACTION_ORDER,
      damping=W0_WHEEL_KD,
      effort_limit=W0_WHEEL_EFFORT_LIMIT,
      armature=0.0,
      frictionloss=0.0,
    ),
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_d1_w0_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=W0_INIT_POS,
      joint_pos=dict(W0_DEFAULT_JOINT_POS),
      joint_vel={".*": 0.0},
    ),
    collisions=(_W0_ROBOT_COLLISION,),
    spec_fn=_d1_w0_spec,
    articulation=D1_W0_ARTICULATION,
  )
