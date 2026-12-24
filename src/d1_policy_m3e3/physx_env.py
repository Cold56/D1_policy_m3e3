# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 D1 Policy M3E-3 contributors
"""Minimal standalone Isaac Lab / PhysX interactive environment config.

This module is imported only AFTER the Isaac Sim application is launched
(requires the Kit/pxr Python runtime). It contains no original research-repository imports, no training framework,
no auxiliary stationkeeping/outer-loop, no wheel-lock FSM and no domain
randomization.

Scene: visible flat ground plane (friction 1.0), D1 W0 robot spawned from the
verified USD asset, contact-force sensor for wheel/non-wheel readout.
Actions: 12 leg position targets in SM leg order followed by 4 wheel velocity
targets in FL/FR/RL/RR order (identical concatenated order to the mjlab entry).
"""
from pathlib import Path

import gymnasium as gym
import torch

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporter, TerrainImporterCfg
from isaaclab.utils import configclass

from .config import ISAAC_DYNAMICS_USD_PATH, ISAAC_VISUAL_USD_PATH
from .interface import (
    DECIMATION,
    SIM_DT,
    SM_LEG_ACTION_ORDER,
    SM_WHEEL_ACTION_ORDER,
    W0_DEFAULT_Q_ISAAC,
    W0_DEFAULT_STAND_HEIGHT_M,
    W0_HIP_KD,
    W0_HIP_KP,
    W0_ISAAC_JOINT_ORDER,
    W0_LEG_EFFORT_LIMIT,
    W0_LEG_POS_CLIP,
    W0_LEG_VEL_LIMIT,
    W0_THIGH_CALF_KD,
    W0_THIGH_CALF_KP,
    W0_WHEEL_EFFORT_LIMIT,
    W0_WHEEL_KD,
    W0_WHEEL_VEL_LIMIT,
)


class LocalPlaneTerrainImporter(TerrainImporter):
    """Ground plane with exact friction/restitution material and no external MDL assets."""

    def _import_ground_plane(self, name: str):
        cfg_p = sim_utils.GroundPlaneCfg(
            physics_material=self.cfg.physics_material,
            size=(400.0, 400.0),
        )
        cfg_p.func(f"{self.cfg.prim_path}/{name}", cfg_p)

    def import_ground_plane(self, name: str, size=(400.0, 400.0)):
        cfg_p = sim_utils.GroundPlaneCfg(
            physics_material=self.cfg.physics_material,
            size=(float(size[0]), float(size[1])),
        )
        cfg_p.func(f"{self.cfg.prim_path}/{name}", cfg_p)


def _make_robot_actuators():
    actuators = {}
    for part in ("hip", "thigh", "calf", "wheel"):
        wheel = part == "wheel"
        names = [f"{leg}_{'foot' if wheel else part}_joint" for leg in ("FL", "FR", "RL", "RR")]
        if part == "hip":
            kp, kd = W0_HIP_KP, W0_HIP_KD
        elif wheel:
            kp, kd = 0.0, W0_WHEEL_KD
        else:
            kp, kd = W0_THIGH_CALF_KP, W0_THIGH_CALF_KD
        effort = W0_WHEEL_EFFORT_LIMIT if wheel else W0_LEG_EFFORT_LIMIT
        vel = W0_WHEEL_VEL_LIMIT if wheel else W0_LEG_VEL_LIMIT
        actuators[part] = IdealPDActuatorCfg(
            joint_names_expr=names,
            stiffness=float(kp),
            damping=float(kd),
            effort_limit=float(effort),
            effort_limit_sim=float(effort),
            velocity_limit=float(vel),
            velocity_limit_sim=float(vel),
            friction=0.0,
        )
    return actuators


@configclass
class PlaySceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        terrain_generator=None,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=None,
        debug_vis=False,
    )
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(ISAAC_VISUAL_USD_PATH),
            activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, float(W0_DEFAULT_STAND_HEIGHT_M)),
            joint_pos={n: float(q) for n, q in zip(W0_ISAAC_JOINT_ORDER, W0_DEFAULT_Q_ISAAC)},
            joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=0.9,
        actuators=_make_robot_actuators(),
    )
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        update_period=0.0,
        history_length=4,
        track_air_time=False,
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(color=(0.13, 0.13, 0.13), intensity=1000.0),
    )


@configclass
class ActionsCfg:
    """SM leg-then-wheel concatenated action layout (12 leg pos + 4 wheel vel)."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(SM_LEG_ACTION_ORDER),
        scale={".*_hip_joint": 0.125, ".*_thigh_joint": 0.25, ".*_calf_joint": 0.25},
        clip={
            ".*_hip_joint": W0_LEG_POS_CLIP["FL_hip_joint"],
            ".*_thigh_joint": W0_LEG_POS_CLIP["FL_thigh_joint"],
            ".*_calf_joint": W0_LEG_POS_CLIP["FL_calf_joint"],
        },
        use_default_offset=True,
        preserve_order=True,
    )
    wheel_vel = mdp.JointVelocityActionCfg(
        asset_name="robot",
        joint_names=list(SM_WHEEL_ACTION_ORDER),
        scale=5.0,
        clip={".*": (-W0_WHEEL_VEL_LIMIT, W0_WHEEL_VEL_LIMIT)},
        use_default_offset=False,
        preserve_order=True,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        projected_gravity = ObsTerm(func=mdp.projected_gravity)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    pass


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class D1M3E3PlayEnvCfg(ManagerBasedRLEnvCfg):
    decimation: int = DECIMATION
    episode_length_s: float = 3600.0
    scene: PlaySceneCfg = PlaySceneCfg(num_envs=1, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        self.sim.dt = SIM_DT
        self.sim.render_interval = DECIMATION
        self.sim.disable_contact_processing = True
        self.sim.physics_material = self.scene.terrain.physics_material
        self.viewer.eye = (1.5, -1.5, 1.0)
        self.viewer.lookat = (0.0, 0.0, 0.35)
        self.scene.terrain.class_type = LocalPlaneTerrainImporter


def make_play_env_cfg(
    *,
    usd_path: Path | None = None,
    num_envs: int = 1,
    seed: int = 101,
    device: str = "cuda:0",
):
    """Build and validate the single-env visual PhysX play configuration."""
    cfg = D1M3E3PlayEnvCfg()
    cfg.scene.num_envs = int(num_envs)
    cfg.scene.env_spacing = 2.5
    cfg.seed = int(seed)
    cfg.sim.device = str(device)
    chosen_usd = Path(usd_path) if usd_path is not None else ISAAC_VISUAL_USD_PATH
    if not chosen_usd.is_file():
        raise FileNotFoundError(f"USD robot asset not found: {chosen_usd}")
    cfg.scene.robot.spawn = sim_utils.UsdFileCfg(
        usd_path=str(chosen_usd),
        activate_contact_sensors=True,
        articulation_props=cfg.scene.robot.spawn.articulation_props,
        rigid_props=cfg.scene.robot.spawn.rigid_props,
    )
    return cfg


def build_play_env(cfg, *, seed: int = 101):
    """Instantiate the configured Isaac Lab environment and return handles."""
    task_id = f"D1PolicyM3E3-Play-N{int(cfg.scene.num_envs)}-v0"
    if task_id not in gym.envs.registry:
        gym.register(id=task_id, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True)
    env = gym.make(task_id, cfg=cfg)
    raw = env.unwrapped
    robot = raw.scene["robot"]
    cs = raw.scene["contact_forces"]

    joint_ids, joint_names = robot.find_joints(list(W0_ISAAC_JOINT_ORDER), preserve_order=True)
    if tuple(joint_names) != W0_ISAAC_JOINT_ORDER:
        raise RuntimeError(f"Joint ordering mismatch: {joint_names}")
    foot_body_ids = [robot.body_names.index(f"{s}_foot") for s in ("FL", "FR", "RL", "RR")]
    foot_cs_ids = cs.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)[0]
    non_foot_cs_ids = cs.find_bodies("^(?!.*_foot).*", preserve_order=True)[0]

    exact_def_q = torch.tensor(W0_DEFAULT_Q_ISAAC, device=raw.device, dtype=torch.float32)
    if not torch.allclose(robot.data.default_joint_pos[:, joint_ids], exact_def_q.unsqueeze(0)):
        raise RuntimeError("Default joint pose differs from action offset construction")
    expected_limits = {
        "hip": (W0_HIP_KP, W0_HIP_KD, W0_LEG_EFFORT_LIMIT, W0_LEG_VEL_LIMIT),
        "thigh": (W0_THIGH_CALF_KP, W0_THIGH_CALF_KD, W0_LEG_EFFORT_LIMIT, W0_LEG_VEL_LIMIT),
        "calf": (W0_THIGH_CALF_KP, W0_THIGH_CALF_KD, W0_LEG_EFFORT_LIMIT, W0_LEG_VEL_LIMIT),
        "wheel": (0.0, W0_WHEEL_KD, W0_WHEEL_EFFORT_LIMIT, W0_WHEEL_VEL_LIMIT),
    }
    for part, (kp, kd, limit, speed) in expected_limits.items():
        act = robot.actuators[part]
        checks = {
            "stiffness": kp,
            "damping": kd,
            "effort_limit": limit,
            "velocity_limit_sim": speed,
        }
        for key, value in checks.items():
            actual = getattr(act, key)
            if not torch.allclose(actual, torch.full_like(actual, float(value))):
                raise RuntimeError(f"ACTUATOR_CONTRACT_MISMATCH:{part}:{key}")

    return {
        "env": env,
        "raw": raw,
        "robot": robot,
        "contact_sensor": cs,
        "joint_ids": torch.tensor(joint_ids, device=raw.device, dtype=torch.long),
        "foot_body_ids": foot_body_ids,
        "foot_cs_ids": foot_cs_ids,
        "non_foot_cs_ids": non_foot_cs_ids,
    }
