"""Training-only readout of non-wheel ground forces from MuJoCo contacts."""

import math

import torch
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.sensor import ContactMatch, ContactSensorCfg

NONWHEEL_SUPPORT = "nonwheel_support"
NONWHEEL_SUPPORT_WEIGHT = -20.0


def nonwheel_ground_readout() -> ContactSensorCfg:
  return ContactSensorCfg(
    name=NONWHEEL_SUPPORT,
    primary=ContactMatch(
      mode="geom",
      pattern=(r"base_link_collision(?:_\d+)?", r"F[LR]_(?:thigh|calf)_collision"),
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("force",),
    reduce="netforce",
  )


def d1_nonwheel_ground_readout() -> ContactSensorCfg:
  """Quadruped D1 non-wheel ground contact readout: chassis + ALL 4 thighs + ALL 4 calves."""
  return ContactSensorCfg(
    name=NONWHEEL_SUPPORT,
    primary=ContactMatch(
      mode="geom",
      pattern=(r"base_link_collision(?:_\d+)?", r"[FR][LR]_(?:thigh|calf)_collision"),
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("force",),
    reduce="netforce",
  )


class NonwheelSupport(ManagerTermBase):
  """Consecutive load-bearing control steps and the last pre-reset label."""

  def __init__(self, cfg, env):
    super().__init__(env)
    self._readout = env.scene[NONWHEEL_SUPPORT]
    # Isaac Gym archives can store a float32 version of the exact control step.
    self.hold_steps = math.ceil(round(cfg.params["hold_s"] / env.step_dt, 6))
    self.steps = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
    self.loaded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

  def __call__(self, env, force_threshold: float, hold_s: float) -> torch.Tensor:
    del env, hold_s
    force = self._readout.data.force
    self.loaded.copy_(force[..., 2].abs().sum(-1) > force_threshold)
    self.steps.copy_(torch.where(self.loaded, self.steps + 1, 0))
    return self.steps >= self.hold_steps

  def reset(self, env_ids=None) -> None:
    self.steps[slice(None) if env_ids is None else env_ids] = 0
    # The runner reads loaded after env.step(), including rows that auto-reset.


def nonwheel_support_cost(env) -> torch.Tensor:
  term = env.termination_manager.get_term_cfg(NONWHEEL_SUPPORT).func
  return term.loaded.float()
