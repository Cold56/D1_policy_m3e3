"""Locomotion velocity task spec for the multi-encoder actor.

Replaces supermimic's ``make_velocity_task`` whose training goal is projected
from a mocap clip. Here the goal IS the velocity command the env samples at
reset — no motion reference involved.
"""

from __future__ import annotations

import torch

from supermimic.tasks.task_spec import ContinuousGoalSpec, TaskSpec


def make_loco_velocity_task(
  lin_vel_x_range: tuple[float, float],
  lin_vel_y_range: tuple[float, float],
  ang_vel_z_range: tuple[float, float],
) -> TaskSpec:
  """Body-frame ``[vx_b, vy_b, wz_b]`` command task.

  ``extract_training_goal`` is unused by the D1 runner (goals are read from
  the env's command manager / stored in the replay buffer), so it raises if
  called accidentally. The slider specs keep play/viewer parity.
  """

  def _extract(*args, **kwargs):  # type: ignore[no-untyped-def]
    raise RuntimeError(
      "loco velocity task reads goals from the env command manager, not from "
      "a motion clip — use the D1 runner's goal path."
    )

  return TaskSpec(
    name="velocity",
    goal_dim=3,
    extract_training_goal=_extract,
    goal_specs=(
      ContinuousGoalSpec("Lin Vel X (m/s)", *lin_vel_x_range, step=0.1, default=0.0),
      ContinuousGoalSpec("Lin Vel Y (m/s)", *lin_vel_y_range, step=0.1, default=0.0),
      ContinuousGoalSpec("Ang Vel Z (rad/s)", *ang_vel_z_range, step=0.1, default=0.0),
    ),
    build_inference_goal_obs=lambda raw: raw,
    raw_goal_dim=3,
  )


def make_loco_velocity_pose_task(
  lin_vel_x_range: tuple[float, float],
  lin_vel_y_range: tuple[float, float],
  ang_vel_z_range: tuple[float, float],
  target_height_range: tuple[float, float],
  target_pitch_range: tuple[float, float],
) -> TaskSpec:
  """5D body-frame ``[vx_b, vy_b, wz_b, target_height_m, target_pitch_rad]`` task."""

  def _extract(*args, **kwargs):  # type: ignore[no-untyped-def]
    raise RuntimeError(
      "loco velocity_pose task reads 5D goals from the env command manager."
    )

  return TaskSpec(
    name="velocity",
    goal_dim=5,
    extract_training_goal=_extract,
    goal_specs=(
      ContinuousGoalSpec("Lin Vel X (m/s)", *lin_vel_x_range, step=0.05, default=0.0),
      ContinuousGoalSpec("Lin Vel Y (m/s)", *lin_vel_y_range, step=0.05, default=0.0),
      ContinuousGoalSpec("Ang Vel Z (rad/s)", *ang_vel_z_range, step=0.05, default=0.0),
      ContinuousGoalSpec("Target Height (m)", *target_height_range, step=0.01, default=0.35),
      ContinuousGoalSpec("Target Pitch (rad)", *target_pitch_range, step=0.01, default=0.0),
    ),
    build_inference_goal_obs=lambda raw: raw,
    raw_goal_dim=5,
  )


def resolve_loco_task_specs(cmd_ranges: dict[str, tuple[float, float]]) -> list[TaskSpec]:
  """Single-slot task list: velocity (3D) or velocity+pose (5D)."""
  if "target_height" in cmd_ranges and "target_pitch" in cmd_ranges:
    return [
      make_loco_velocity_pose_task(
        cmd_ranges["lin_vel_x"],
        cmd_ranges["lin_vel_y"],
        cmd_ranges["ang_vel_z"],
        cmd_ranges["target_height"],
        cmd_ranges["target_pitch"],
      )
    ]
  return [
    make_loco_velocity_task(
      cmd_ranges["lin_vel_x"],
      cmd_ranges["lin_vel_y"],
      cmd_ranges["ang_vel_z"],
    )
  ]
