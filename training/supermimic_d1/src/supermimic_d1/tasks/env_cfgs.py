"""D1 / D1H flat-terrain velocity env configurations (mjlab).

Forked from mjlab's ``make_velocity_env_cfg`` + supermimic's
``gencoord_env_cfg`` conventions:

- ``full_state`` obs group reproduces supermimic's GenCoord full-state layout
  ``[root_pos(3), root_quat(4), qj(N), root_lin_vel_w(3), root_ang_vel_w(3), vj(N)]``
  with unbounded wheel angles masked to their default (0) — ddc_ddt-new's
  ``_get_observed_dof_pos`` convention. Wheel velocities stay unmasked.
- ``actor`` obs group is supermimic's deploy-shape sensor proprio
  ``[projected_gravity(3), base_ang_vel(3), joint_pos_rel(N), joint_vel(N),
  actions(A)]`` with corruption disabled (noise owned by the representation).
- Actions split: PD position targets on hip/thigh/calf, wheel velocity targets
  on foot joints (ddc ``d1h_position_and_wheel_velocity_targets_v1`` schema).
- DR events ``foot_friction`` / ``base_com`` / ``encoder_bias`` are required by
  supermimic's ``SimContext`` and stay on.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.viewer import ViewerConfig

from supermimic_d1 import constants as C
from supermimic_d1.rewards import sim_rewards as SR
from supermimic_d1.rewards.wm_rewards import (
  D1_REWARD_CFG,
  D1_W0_5D_REWARD_CFG,
  D1H_REWARD_CFG,
  LocoRewardCfg,
)
from supermimic_d1.robots import (
  D1_POS_ACTION_SCALE,
  D1H_POS_ACTION_SCALE,
  get_d1_robot_cfg,
  get_d1h_robot_cfg,
)
from supermimic_d1.robots.w0_robot import get_d1_w0_robot_cfg
from supermimic_d1.tasks.nonwheel_support import (
  NONWHEEL_SUPPORT,
  NONWHEEL_SUPPORT_WEIGHT,
  NonwheelSupport,
  d1_nonwheel_ground_readout,
  nonwheel_ground_readout,
  nonwheel_support_cost,
)
from supermimic_d1.tasks.velocity_pose_command import VelocityPoseCommandCfg
from supermimic_d1.w0_mapping import (
  SM_LEG_ACTION_ORDER,
  SM_WHEEL_ACTION_ORDER,
  W0_POS_ACTION_SCALE,
  W0_WHEEL_VEL_SCALE,
)

RobotCfgFactory = Callable[[], object]


# ---------------------------------------------------------------------------
# Observation term functions
# ---------------------------------------------------------------------------


def _mask_wheel_pos(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, wheel_names: tuple[str, ...]
) -> torch.Tensor:
  """Hide unbounded wheel angles (ddc_ddt-new ``_get_observed_dof_pos``)."""
  robot = env.scene[asset_cfg.name]
  pos = robot.data.joint_pos.clone()
  if wheel_names:
    idx = robot.find_joints(wheel_names)[0]
    pos[:, idx] = 0.0  # wheels have zero default position
  return pos


def make_full_state_group(
  wheel_names: tuple[str, ...],
) -> ObservationGroupCfg:
  """GenCoord full state with wheel angles masked to zero."""
  robot_cfg = SceneEntityCfg("robot")
  return ObservationGroupCfg(
    terms={
      "root_pos": ObservationTermCfg(
        func=lambda env, asset_cfg=robot_cfg: env.scene[asset_cfg.name].data.root_link_pos_w
        - env.scene.env_origins
      ),
      "root_ori": ObservationTermCfg(
        func=lambda env, asset_cfg=robot_cfg: env.scene[asset_cfg.name].data.root_link_quat_w
      ),
      "joint_pos": ObservationTermCfg(
        func=lambda env, asset_cfg=robot_cfg: _mask_wheel_pos(env, asset_cfg, wheel_names)
      ),
      "root_lin_vel": ObservationTermCfg(
        func=lambda env, asset_cfg=robot_cfg: env.scene[asset_cfg.name].data.root_link_lin_vel_w
      ),
      "root_ang_vel": ObservationTermCfg(
        func=lambda env, asset_cfg=robot_cfg: env.scene[asset_cfg.name].data.root_link_ang_vel_w
      ),
      "joint_vel": ObservationTermCfg(
        func=lambda env, asset_cfg=robot_cfg: env.scene[asset_cfg.name].data.joint_vel
      ),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )


def _sensor_actor_group(wheel_names: tuple[str, ...]) -> ObservationGroupCfg:
  """Supermimic deploy-shape proprio; wheel angles hidden, wheel vel kept."""
  robot_cfg = SceneEntityCfg("robot")
  return ObservationGroupCfg(
    terms={
      "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
      "base_ang_vel": ObservationTermCfg(
        func=mdp.builtin_sensor, params={"sensor_name": "robot/trunk_gyro"}
      ),
      "joint_pos": ObservationTermCfg(
        func=lambda env, asset_cfg=robot_cfg: _mask_wheel_pos(env, asset_cfg, wheel_names)
        - env.scene[asset_cfg.name].data.default_joint_pos
      ),
      "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel),
      "actions": ObservationTermCfg(func=mdp.last_action),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )


# ---------------------------------------------------------------------------
# Termination
# ---------------------------------------------------------------------------


def base_too_low(
  env: ManagerBasedRlEnv,
  min_height: float,
  asset_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
  """Terminate when the root collapses below ``min_height`` (ddc:
  ``reset_buf |= base_height < 0``)."""
  robot = env.scene[asset_cfg.name if asset_cfg is not None else "robot"]
  z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return z < min_height


# ---------------------------------------------------------------------------
# Configuration factory
# ---------------------------------------------------------------------------


def _d1h_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """D1H wheeled-biped velocity env (ddc ``d1h_flat`` port)."""
  cfg = _make_loco_env(
    robot_cfg_factory=get_d1h_robot_cfg,
    wheel_joints=C.D1H_WHEEL_JOINTS,
    pos_scale=D1H_POS_ACTION_SCALE,
    wheel_scale=C.WHEEL_VEL_SCALE,
    cmd_ranges=C.D1H_CMD_RANGES,
    reward_cfg=D1H_REWARD_CFG,
    track_split=True,  # d1h tracks x / y separately
    orientation_y=False,
    base_height_min=0.15,
    viewer_z_offset=0.75,
    play=play,
  )
  cfg.scene.sensors += (nonwheel_ground_readout(),)
  cfg.terminations[NONWHEEL_SUPPORT] = TerminationTermCfg(
    func=NonwheelSupport, params={"force_threshold": 5.0, "hold_s": 0.1}
  )
  cfg.rewards[NONWHEEL_SUPPORT] = RewardTermCfg(
    func=nonwheel_support_cost, weight=NONWHEEL_SUPPORT_WEIGHT
  )
  return cfg


def _d1_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """D1 wheeled-quadruped velocity env (ddc ``d1_flat`` port)."""
  return _make_loco_env(
    robot_cfg_factory=get_d1_robot_cfg,
    wheel_joints=C.D1_WHEEL_JOINTS,
    pos_scale=D1_POS_ACTION_SCALE,
    wheel_scale=C.WHEEL_VEL_SCALE,
    cmd_ranges=C.D1_CMD_RANGES,
    reward_cfg=D1_REWARD_CFG,
    track_split=False,  # d1 tracks xy jointly
    orientation_y=True,
    base_height_min=0.15,
    viewer_z_offset=0.85,
    play=play,
  )


def _make_loco_env(
  robot_cfg_factory: RobotCfgFactory,
  wheel_joints: tuple[str, ...],
  pos_scale: dict[str, float],
  wheel_scale: float,
  cmd_ranges: dict[str, tuple[float, float]],
  reward_cfg: LocoRewardCfg,
  track_split: bool,
  orientation_y: bool,
  base_height_min: float,
  viewer_z_offset: float,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = make_velocity_env_cfg()

  # --- Scene: flat plane, our robot, no terrain sensors. ---
  cfg.scene.entities = {"robot": robot_cfg_factory()}
  cfg.scene.terrain.terrain_type = "plane"  # type: ignore[union-attr]
  cfg.scene.terrain.terrain_generator = None  # type: ignore[union-attr]
  cfg.scene.sensors = ()  # no terrain_scan / foot_height_scan on plane

  # --- Observations. ---
  cfg.observations["actor"] = _sensor_actor_group(wheel_joints)
  cfg.observations["full_state"] = make_full_state_group(wheel_joints)
  cfg.observations.pop("critic", None)  # WM critic obs are synthesized in the runner

  # --- Actions: position targets (legs) + wheel velocity targets. ---
  cfg.actions = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=tuple(pos_scale.keys()),
      scale=pos_scale,
      use_default_offset=True,
    ),
    "wheel_vel": JointVelocityActionCfg(
      entity_name="robot",
      actuator_names=wheel_joints,
      scale=wheel_scale,
      use_default_offset=True,
    ),
  }

  # --- Commands: body-frame velocity, resampled like ddc (5-10 s). ---
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.ranges.lin_vel_x = cmd_ranges["lin_vel_x"]
  twist_cmd.ranges.lin_vel_y = cmd_ranges["lin_vel_y"]
  twist_cmd.ranges.ang_vel_z = cmd_ranges["ang_vel_z"]
  twist_cmd.heading_command = False
  twist_cmd.ranges.heading = None
  twist_cmd.resampling_time_range = (5.0, 10.0)
  twist_cmd.rel_standing_envs = 0.1
  twist_cmd.rel_heading_envs = 0.0
  twist_cmd.rel_forward_envs = 0.0
  twist_cmd.viz.z_offset = viewer_z_offset

  # --- Events: reset ranges from ddc; DR subset required by SimContext. ---
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (0.0, 0.05),
    "roll": (-0.1 * math.pi, 0.1 * math.pi),
    "pitch": (-0.1 * math.pi, 0.1 * math.pi),
    "yaw": (-math.pi, math.pi),
  }
  cfg.events["reset_base"].params["velocity_range"] = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.5, 0.5),
    "roll": (-0.5, 0.5),
    "pitch": (-0.5, 0.5),
    "yaw": (-0.5, 0.5),
  }
  legs = tuple(sorted({j.split("_")[0] for j in wheel_joints}))
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = tuple(
    f"{leg}_foot_collision" for leg in legs
  )
  cfg.events["base_com"].params["asset_cfg"].body_names = (C.BASE_BODY,)
  # Push robot: ddc d1h has it disabled; keep a mild version for world-model
  # data diversity (set velocity_range to 0 to disable).
  cfg.events["push_robot"].params["velocity_range"] = {
    "x": (-0.3, 0.3),
    "y": (-0.3, 0.3),
    "z": (-0.2, 0.2),
    "roll": (-0.3, 0.3),
    "pitch": (-0.3, 0.3),
    "yaw": (-0.3, 0.3),
  }

  # --- Rewards: ddc_ddt-new locomotion terms. ---
  w = reward_cfg.weights
  rc = {"cfg": reward_cfg}
  rewards: dict[str, RewardTermCfg] = {}
  if track_split:
    rewards["track_lin_vel_x"] = RewardTermCfg(
      func=SR.ddc_track_lin_vel_x, weight=w["track_lin_vel_x"],
      params={"command_name": "twist", **rc},
    )
    rewards["track_lin_vel_y"] = RewardTermCfg(
      func=SR.ddc_track_lin_vel_y, weight=w["track_lin_vel_y"],
      params={"command_name": "twist", **rc},
    )
  else:
    # d1 tracks xy jointly: reuse the x func summed over both axes via a
    # combined term (same functional form as ddc _reward_tracking_lin_vel).
    rewards["track_lin_vel"] = RewardTermCfg(
      func=_track_lin_vel_xy, weight=w["track_lin_vel"],
      params={"command_name": "twist", **rc},
    )
  rewards["track_ang_vel"] = RewardTermCfg(
    func=SR.ddc_track_ang_vel, weight=w["track_ang_vel"],
    params={"command_name": "twist", **rc},
  )
  rewards["upward"] = RewardTermCfg(func=SR.ddc_upward, weight=w["upward"])
  rewards["orientation"] = RewardTermCfg(
    func=SR.ddc_orientation, weight=w["orientation"], params=rc
  )
  if orientation_y:
    rewards["orientation_y"] = RewardTermCfg(
      func=SR.ddc_orientation_y, weight=w["orientation_y"], params=rc
    )
  rewards["lin_vel_z"] = RewardTermCfg(func=SR.ddc_lin_vel_z, weight=w["lin_vel_z"], params=rc)
  rewards["ang_vel_xy"] = RewardTermCfg(
    func=SR.ddc_ang_vel_xy, weight=w["ang_vel_xy"], params=rc
  )
  rewards["base_height"] = RewardTermCfg(
    func=SR.ddc_base_height, weight=w["base_height"], params=rc
  )
  if w.get("leg_symmetry", 0.0) != 0.0:
    rewards["leg_symmetry"] = RewardTermCfg(
      func=SR.leg_symmetry,
      weight=w["leg_symmetry"],
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=reward_cfg.leg_symmetry_joint_names, preserve_order=True
        ),
        "command_name": "twist",
        **rc,
      },
    )
  rewards["action_rate"] = RewardTermCfg(
    func=mdp.action_rate_l2, weight=w["action_rate"]
  )
  if w.get("dof_pos_limits", 0.0) != 0.0:
    rewards["dof_pos_limits"] = RewardTermCfg(
      func=mdp.joint_pos_limits, weight=w["dof_pos_limits"]
    )
  rewards["keep_still"] = RewardTermCfg(
    func=SR.ddc_keep_still, weight=w["keep_still"], params={"command_name": "twist"}
  )
  cfg.rewards = rewards

  # --- Terminations. ---
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(
      func=mdp.bad_orientation, params={"limit_angle": math.radians(70.0)}
    ),
    "base_too_low": TerminationTermCfg(
      func=base_too_low, params={"min_height": base_height_min}
    ),
  }

  # --- Curriculum: command ranges widen with tracking performance (ddc
  # command curriculum); no terrain curriculum on a plane. ---
  cfg.curriculum = {
    "command_vel": _command_curriculum(cmd_ranges),
  }

  # --- Sim / viewer. ---
  cfg.sim = SimulationCfg(
    nconmax=35,
    njmax=500,
    mujoco=MujocoCfg(
      timestep=0.005,
      iterations=50,
      ls_iterations=50,
      cone="elliptic",
      impratio=100.0,
    ),
  )
  cfg.decimation = 4  # 50 Hz control (ddc d1 uses the same effective rate)
  cfg.episode_length_s = 10.0
  cfg.viewer = ViewerConfig(
    origin_type=ViewerConfig.OriginType.ASSET_BODY,
    entity_name="robot",
    body_name=C.BASE_BODY,
    distance=3.0,
    elevation=-5.0,
    azimuth=90.0,
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}

  return cfg


def _track_lin_vel_xy(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  cfg: object | None = None,
) -> torch.Tensor:
  """ddc d1 ``_reward_tracking_lin_vel``: joint xy tracking with upright gate."""
  from supermimic_d1.rewards.wm_rewards import _gate

  robot = env.scene["robot"]
  v_b = robot.data.root_link_lin_vel_b
  g_b = robot.data.projected_gravity_b
  cmd = env.command_manager.get_command(command_name)
  err = torch.sum(torch.square(cmd[:, :2] - v_b[:, :2]), dim=1)
  base_cfg = cfg if cfg is not None else D1_REWARD_CFG
  return torch.exp(-err / base_cfg.tracking_sigma) * _gate(g_b, base_cfg.upright_gate)  # type: ignore[attr-defined]


def _command_curriculum(cmd_ranges: dict[str, tuple[float, float]]) -> object:
  """Widen command ranges in stages, mirroring ddc's tracking-based widening."""
  x_max = max(abs(cmd_ranges["lin_vel_x"][0]), abs(cmd_ranges["lin_vel_x"][1]))
  stages = [
    {"step": 0, "lin_vel_x": cmd_ranges["lin_vel_x"], "ang_vel_z": cmd_ranges["ang_vel_z"]},
    {
      "step": 3000 * 24,
      "lin_vel_x": (-1.5 * x_max, 1.5 * x_max),
      "ang_vel_z": (-1.0, 1.0),
    },
    {
      "step": 6000 * 24,
      "lin_vel_x": (-2.0 * x_max, 2.0 * x_max),
      "ang_vel_z": (-1.5, 1.5),
    },
  ]
  from mjlab.managers.curriculum_manager import CurriculumTermCfg

  return CurriculumTermCfg(
    func=mdp.commands_vel,
    params={"command_name": "twist", "velocity_stages": stages},
  )


D1_W0_5D_CMD_RANGES: dict[str, tuple[float, float]] = {
  "lin_vel_x": (-0.4, 0.4),
  "lin_vel_y": (0.0, 0.0),
  "ang_vel_z": (-0.4, 0.4),
  "target_height": (0.28, 0.45),
  "target_pitch": (-0.05, 0.05),
}


def d1_w0_5d_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Real-aligned W0 16-DoF bare chassis 5D [vx, vy, wz, target_height, target_pitch] env."""
  cfg = make_velocity_env_cfg()

  # --- Scene: flat plane, real-aligned W0 bare chassis, quadruped non-wheel contact readout ---
  cfg.scene.entities = {"robot": get_d1_w0_robot_cfg()}
  cfg.scene.terrain.terrain_type = "plane"  # type: ignore[union-attr]
  cfg.scene.terrain.terrain_generator = None  # type: ignore[union-attr]
  cfg.scene.sensors = (d1_nonwheel_ground_readout(),)

  # --- Observations: deploy-shape 54D proprio + 45D full_state (no ground-truth vel in actor) ---
  cfg.observations["actor"] = _sensor_actor_group(SM_WHEEL_ACTION_ORDER)
  cfg.observations["full_state"] = make_full_state_group(SM_WHEEL_ACTION_ORDER)
  cfg.observations.pop("critic", None)

  # --- Actions: W0 leg PD position targets + W0 wheel torque law (scale=5.0, kd=0.5 -> 2.5*a - 0.5*dq) ---
  cfg.actions = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=SM_LEG_ACTION_ORDER,
      scale=W0_POS_ACTION_SCALE,
      use_default_offset=True,
    ),
    "wheel_vel": JointVelocityActionCfg(
      entity_name="robot",
      actuator_names=SM_WHEEL_ACTION_ORDER,
      scale=W0_WHEEL_VEL_SCALE,
      use_default_offset=False,
    ),
  }

  # --- Commands: 5D [vx, vy=0, wz, target_height, target_pitch] ---
  cfg.commands = {
    "twist": VelocityPoseCommandCfg(
      resampling_time_range=(5.0, 8.0),
      rel_standing_envs=0.25,
      heading_command=False,
      height_reference_m=0.45,
      height_initial_range=(0.38, 0.45),
      height_target_range=(0.28, 0.45),
      height_curriculum_steps=0 if play else 1500,
      height_slew_rate_m_s=0.04,
      pitch_slew_rate_rad_s=0.05,
    )
  }

  # --- Events: W0 upright collision-free reset + mild mature chassis DR (matches MB-YW) ---
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.2, 0.2),
    "y": (-0.2, 0.2),
    "z": (0.0, 0.03),
    "roll": (-0.08, 0.08),
    "pitch": (-0.08, 0.08),
    "yaw": (-math.pi, math.pi),
  }
  cfg.events["reset_base"].params["velocity_range"] = {
    "x": (-0.05, 0.05),
    "y": (-0.05, 0.05),
    "z": (-0.05, 0.05),
    "roll": (-0.05, 0.05),
    "pitch": (-0.05, 0.05),
    "yaw": (-0.05, 0.05),
  }
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = (
    "FL_foot_collision",
    "FR_foot_collision",
    "RL_foot_collision",
    "RR_foot_collision",
  )
  cfg.events["foot_friction"].params["ranges"] = (0.75, 1.25)
  cfg.events["base_com"].params["asset_cfg"].body_names = (C.BASE_BODY,)
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.03, 0.03),
    1: (-0.03, 0.03),
    2: (-0.03, 0.03),
  }
  cfg.events.pop("push_robot", None)

  # --- Rewards: exact 1:1 mirror of D1_W0_5D_REWARD_CFG + quadruped non-wheel contact penalty ---
  w = D1_W0_5D_REWARD_CFG.weights
  rc = {"cfg": D1_W0_5D_REWARD_CFG}
  cfg.rewards = {
    "track_lin_vel": RewardTermCfg(
      func=SR.w0_5d_track_lin_vel, weight=w["track_lin_vel"], params={"command_name": "twist", **rc}
    ),
    "track_ang_vel": RewardTermCfg(
      func=SR.w0_5d_track_ang_vel, weight=w["track_ang_vel"], params={"command_name": "twist", **rc}
    ),
    "track_height": RewardTermCfg(
      func=SR.w0_5d_track_height, weight=w["track_height"], params={"command_name": "twist", **rc}
    ),
    "track_pitch": RewardTermCfg(
      func=SR.w0_5d_track_pitch, weight=w["track_pitch"], params={"command_name": "twist", **rc}
    ),
    "orientation_target": RewardTermCfg(
      func=SR.w0_5d_orientation_target,
      weight=w["orientation_target"],
      params={"command_name": "twist", **rc},
    ),
    "lin_vel_z": RewardTermCfg(func=SR.ddc_lin_vel_z, weight=w["lin_vel_z"], params=rc),
    "ang_vel_xy": RewardTermCfg(func=SR.ddc_ang_vel_xy, weight=w["ang_vel_xy"], params=rc),
    "action_rate": RewardTermCfg(func=SR.w0_5d_action_rate, weight=w["action_rate"], params=rc),
    "dof_pos_limits": RewardTermCfg(
      func=SR.w0_5d_dof_pos_limits, weight=w["dof_pos_limits"], params=rc
    ),
    "stand_still_vel": RewardTermCfg(
      func=SR.w0_5d_stand_still_vel,
      weight=w["stand_still_vel"],
      params={"command_name": "twist", **rc},
    ),
    NONWHEEL_SUPPORT: RewardTermCfg(func=nonwheel_support_cost, weight=-2.0),
  }

  # --- Terminations: match W0 base_flip_or_collapse (pg_z > -0.35 or z < 0.11 m) + nonwheel hold ---
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(
      func=mdp.bad_orientation, params={"limit_angle": math.acos(0.35)}
    ),
    "base_too_low": TerminationTermCfg(func=base_too_low, params={"min_height": 0.11}),
    NONWHEEL_SUPPORT: TerminationTermCfg(
      func=NonwheelSupport, params={"force_threshold": 5.0, "hold_s": 0.1}
    ),
  }

  cfg.curriculum = {}
  cfg.sim = SimulationCfg(
    nconmax=35,
    njmax=500,
    mujoco=MujocoCfg(
      timestep=0.005,
      iterations=50,
      ls_iterations=50,
      cone="elliptic",
      impratio=100.0,
    ),
  )
  cfg.decimation = 4
  cfg.episode_length_s = 20.0
  cfg.viewer = ViewerConfig(
    origin_type=ViewerConfig.OriginType.ASSET_BODY,
    entity_name="robot",
    body_name=C.BASE_BODY,
    distance=3.0,
    elevation=-5.0,
    azimuth=90.0,
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events["foot_friction"].params["ranges"] = (1.0, 1.0)
    cfg.events["base_com"].params["ranges"] = {0: (0.0, 0.0), 1: (0.0, 0.0), 2: (0.0, 0.0)}
    if "encoder_bias" in cfg.events:
      cfg.events["encoder_bias"].params["bias_range"] = (0.0, 0.0)
    cfg.events["reset_base"].params["pose_range"] = {
      "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
      "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
    }
    cfg.events["reset_base"].params["velocity_range"] = {
      "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
      "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
    }

  return cfg


d1h_flat_env_cfg = _d1h_env_cfg
d1_flat_env_cfg = _d1_env_cfg
