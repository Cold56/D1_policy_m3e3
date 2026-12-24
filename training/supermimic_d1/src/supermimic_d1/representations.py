"""GenCoord representation without motion-tracking dependencies.

GenCoordRepresentation.bind normally pulls the motion command's forward
kinematics (used only by ``world_frame_bodies`` for the tracking reward).
D1/D1H locomotion never calls that path, so we bind without a motion command.
"""

from __future__ import annotations

import torch
from supermimic.representations import (
  GenCoordRepresentation,
  StateRepresentation,
)


class D1GenCoordRepresentation(GenCoordRepresentation):
  """GenCoord representation bound to a locomotion env (no mocap FK).

  ``world_frame_bodies`` is intentionally unsupported: the D1/D1H locomotion
  reward operates on root + joint states only (see rewards/wm_rewards.py).
  """

  def bind(self, env, sim_context) -> None:  # type: ignore[no-untyped-def]
    # StateRepresentation.bind: resolve soft joint pos limits only.
    StateRepresentation.bind(self, env, sim_context)
    mask = torch.ones_like(self._default_joint_pos)
    mask[env.action_manager.get_term("wheel_vel").target_ids] = 0.0
    self.register_buffer("_joint_position_mask", mask, persistent=False)

  def apply_prediction(
    self,
    aux_state: torch.Tensor,
    curr_rep_state: torch.Tensor,
    prediction: torch.Tensor,
    dt: float,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    aux, rep = super().apply_prediction(aux_state, curr_rep_state, prediction, dt)
    q, v = self.joint_state(rep).chunk(2, dim=-1)
    return aux, torch.cat(
      (rep[..., : -2 * self.num_joints], q * self._joint_position_mask, v), dim=-1
    )

  def world_frame_bodies(self, aux_state, rep_state):  # type: ignore[no-untyped-def]
    raise RuntimeError(
      "D1GenCoordRepresentation does not support per-body forward kinematics; "
      "locomotion rewards must not call world_frame_bodies."
    )

  def joint_state(self, rep_state: torch.Tensor) -> torch.Tensor:
    # Same layout as the parent: qj, vj are the last 2N channels.
    n = self.num_joints
    return rep_state[..., -2 * n :]
