"""Authoritative W0 real-aligned parameter spec & explicit bidirectional joint/action mapping.

Bridges Isaac Lab W0 leg-major ordering (wheels at [3, 7, 11, 15]) and SuperMimic/mjlab
leg-then-wheel action ordering (wheels at [12, 13, 14, 15]) with zero implicit index guessing.
"""
from __future__ import annotations

import torch

# Canonical Isaac Lab W0 leg-major order (canonical D1 chassis joint naming)
W0_ISAAC_JOINT_ORDER: tuple[str, ...] = (
  "FL_hip_joint",
  "FL_thigh_joint",
  "FL_calf_joint",
  "FL_foot_joint",
  "FR_hip_joint",
  "FR_thigh_joint",
  "FR_calf_joint",
  "FR_foot_joint",
  "RL_hip_joint",
  "RL_thigh_joint",
  "RL_calf_joint",
  "RL_foot_joint",
  "RR_hip_joint",
  "RR_thigh_joint",
  "RR_calf_joint",
  "RR_foot_joint",
)

# SuperMimic / mjlab split action order: 12 leg position targets then 4 wheel velocity targets
SM_LEG_ACTION_ORDER: tuple[str, ...] = (
  "FL_hip_joint",
  "FL_thigh_joint",
  "FL_calf_joint",
  "FR_hip_joint",
  "FR_thigh_joint",
  "FR_calf_joint",
  "RL_hip_joint",
  "RL_thigh_joint",
  "RL_calf_joint",
  "RR_hip_joint",
  "RR_thigh_joint",
  "RR_calf_joint",
)

SM_WHEEL_ACTION_ORDER: tuple[str, ...] = (
  "FL_foot_joint",
  "FR_foot_joint",
  "RL_foot_joint",
  "RR_foot_joint",
)

SM_ACTION_ORDER: tuple[str, ...] = SM_LEG_ACTION_ORDER + SM_WHEEL_ACTION_ORDER

W0_ISAAC_WHEEL_INDICES: tuple[int, ...] = (3, 7, 11, 15)
SM_WHEEL_INDICES: tuple[int, ...] = (12, 13, 14, 15)

# Explicit permutation tables:
# sm_vec[i] = isaac_vec[ISAAC_TO_SM[i]]
ISAAC_TO_SM: tuple[int, ...] = tuple(
  W0_ISAAC_JOINT_ORDER.index(name) for name in SM_ACTION_ORDER
)
# isaac_vec[j] = sm_vec[SM_TO_ISAAC[j]]
SM_TO_ISAAC: tuple[int, ...] = tuple(
  SM_ACTION_ORDER.index(name) for name in W0_ISAAC_JOINT_ORDER
)

# Authoritative live W0 parameters (D1InstalledPitchAdaptEnvCfg + train_loco_2mb/2mbyw)
W0_INIT_POS: tuple[float, float, float] = (0.0, 0.0, 0.48)
W0_WHEEL_RADIUS_M: float = 0.0870
W0_NOMINAL_FRICTION: float = 1.0

W0_DEFAULT_JOINT_POS: dict[str, float] = {
  "FL_hip_joint": 0.0,
  "FL_thigh_joint": 0.8,
  "FL_calf_joint": -1.5,
  "FL_foot_joint": 0.0,
  "FR_hip_joint": 0.0,
  "FR_thigh_joint": 0.8,
  "FR_calf_joint": -1.5,
  "FR_foot_joint": 0.0,
  "RL_hip_joint": 0.0,
  "RL_thigh_joint": 0.8,
  "RL_calf_joint": -1.5,
  "RL_foot_joint": 0.0,
  "RR_hip_joint": 0.0,
  "RR_thigh_joint": 0.8,
  "RR_calf_joint": -1.5,
  "RR_foot_joint": 0.0,
}

W0_HIP_JOINTS: tuple[str, ...] = (
  "FL_hip_joint",
  "FR_hip_joint",
  "RL_hip_joint",
  "RR_hip_joint",
)
W0_THIGH_CALF_JOINTS: tuple[str, ...] = (
  "FL_thigh_joint",
  "FL_calf_joint",
  "FR_thigh_joint",
  "FR_calf_joint",
  "RL_thigh_joint",
  "RL_calf_joint",
  "RR_thigh_joint",
  "RR_calf_joint",
)

# Live W0 IdealPDActuatorCfg gains & limits (D1InstalledBase58EnvCfg)
W0_HIP_KP: float = 100.0
W0_HIP_KD: float = 4.0
W0_THIGH_CALF_KP: float = 80.0
W0_THIGH_CALF_KD: float = 2.5
W0_LEG_EFFORT_LIMIT: float = 80.0
W0_LEG_VEL_LIMIT: float = 20.0

# Live W0 wheel law: tau_w = clip(2.5 * a_w - 0.5 * dq_w, -12, 12)
# Implemented in MuJoCo as BuiltinVelocityActuatorCfg(damping=0.5, effort_limit=12.0, armature=0.0)
# paired with JointVelocityActionCfg(scale=5.0, use_default_offset=False), since
# tau_w = clip(0.5 * (5.0 * a_w - dq_w), -12, 12) == clip(2.5 * a_w - 0.5 * dq_w, -12, 12).
W0_WHEEL_FF_SCALE: float = 2.5
W0_WHEEL_KD: float = 0.5
W0_WHEEL_VEL_SCALE: float = W0_WHEEL_FF_SCALE / W0_WHEEL_KD  # 5.0
W0_WHEEL_EFFORT_LIMIT: float = 12.0
W0_WHEEL_VEL_LIMIT: float = 30.0

W0_POS_ACTION_SCALE: dict[str, float] = {
  name: (0.125 if "_hip_" in name else 0.25) for name in SM_LEG_ACTION_ORDER
}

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

# Left-right mirror maps (FL <-> FR, RL <-> RR; hip sign = -1, thigh/calf/foot sign = +1)
_MIRROR_SWAP = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}


def _mirror_name(joint_name: str) -> str:
  leg, rest = joint_name.split("_", 1)
  return f"{_MIRROR_SWAP[leg]}_{rest}"


def _mirror_sign(joint_name: str) -> float:
  return -1.0 if "_hip_" in joint_name else 1.0


ISAAC_MIRROR_PERM: tuple[int, ...] = tuple(
  W0_ISAAC_JOINT_ORDER.index(_mirror_name(n)) for n in W0_ISAAC_JOINT_ORDER
)
ISAAC_MIRROR_SIGN: tuple[float, ...] = tuple(
  _mirror_sign(n) for n in W0_ISAAC_JOINT_ORDER
)

SM_ACTION_MIRROR_PERM: tuple[int, ...] = tuple(
  SM_ACTION_ORDER.index(_mirror_name(n)) for n in SM_ACTION_ORDER
)
SM_ACTION_MIRROR_SIGN: tuple[float, ...] = tuple(
  _mirror_sign(n) for n in SM_ACTION_ORDER
)


def map_isaac_to_sm_action(x: torch.Tensor) -> torch.Tensor:
  """Map last-axis 16D vector from Isaac W0 [3,7,11,15] to SM [12,13,14,15]."""
  idx = torch.as_tensor(ISAAC_TO_SM, device=x.device, dtype=torch.long)
  return x.index_select(-1, idx)


def map_sm_to_isaac_action(x: torch.Tensor) -> torch.Tensor:
  """Map last-axis 16D vector from SM [12,13,14,15] to Isaac W0 [3,7,11,15]."""
  idx = torch.as_tensor(SM_TO_ISAAC, device=x.device, dtype=torch.long)
  return x.index_select(-1, idx)


def mirror_joint_isaac(x: torch.Tensor) -> torch.Tensor:
  """Apply exact left-right reflection to a 16D vector in Isaac W0 order."""
  idx = torch.as_tensor(ISAAC_MIRROR_PERM, device=x.device, dtype=torch.long)
  sgn = torch.as_tensor(ISAAC_MIRROR_SIGN, device=x.device, dtype=x.dtype)
  return x.index_select(-1, idx) * sgn


def mirror_action_sm(x: torch.Tensor) -> torch.Tensor:
  """Apply exact left-right reflection to a 16D action in SM leg-then-wheel order."""
  idx = torch.as_tensor(SM_ACTION_MIRROR_PERM, device=x.device, dtype=torch.long)
  sgn = torch.as_tensor(SM_ACTION_MIRROR_SIGN, device=x.device, dtype=x.dtype)
  return x.index_select(-1, idx) * sgn


def w0_wheel_torque_law(a_w: torch.Tensor, dq_w: torch.Tensor) -> torch.Tensor:
  """Authoritative W0 wheel torque law: clip(2.5 * a_w - 0.5 * dq_w, -12, 12)."""
  return torch.clamp(
    W0_WHEEL_FF_SCALE * a_w - W0_WHEEL_KD * dq_w,
    -W0_WHEEL_EFFORT_LIMIT,
    W0_WHEEL_EFFORT_LIMIT,
  )
