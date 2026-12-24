# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 D1 Policy M3E-3 contributors
"""Minimal standalone mjlab (MuJoCo Warp) environment config for pure-BASE play.

No training framework, reward model, auxiliary stationkeeping/outer-loop or
wheel-lock FSM and no domain-randomization events are included. The robot XML and 59D->16D interface
match the frozen M3E-3 deployment contract.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .config import MJLAB_XML_PATH
from .interface import (
    DECIMATION,
    SIM_DT,
    SM_LEG_ACTION_ORDER,
    SM_WHEEL_ACTION_ORDER,
    W0_DEFAULT_Q_ISAAC,
    W0_HIP_KD,
    W0_HIP_KP,
    W0_INIT_POS,
    W0_ISAAC_JOINT_ORDER,
    W0_LEG_EFFORT_LIMIT,
    W0_NOMINAL_FRICTION,
    W0_THIGH_CALF_KD,
    W0_THIGH_CALF_KP,
    W0_WHEEL_EFFORT_LIMIT,
    W0_WHEEL_KD,
    W0_WHEEL_VEL_SCALE,
)
_W0_HIP_JOINT_NAMES: tuple[str, ...] = (
    "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
)
_W0_THIGH_CALF_JOINT_NAMES: tuple[str, ...] = (
    "FL_thigh_joint", "FL_calf_joint",
    "FR_thigh_joint", "FR_calf_joint",
    "RL_thigh_joint", "RL_calf_joint",
    "RR_thigh_joint", "RR_calf_joint",
)
_W0_POS_ACTION_SCALE: dict[str, float] = {
    name: (0.125 if "_hip_" in name else 0.25) for name in SM_LEG_ACTION_ORDER
}


def make_play_env_cfg(
    *,
    xml_path: Path | None = None,
    num_envs: int = 1,
    seed: int = 101,
    episode_length_s: float = 3600.0,
) -> Any:
    """Build a minimal mjlab `ManagerBasedRlEnvCfg` for pure-policy interactive play.

    Caller must have `mjlab`, `mujoco` and `torch` installed (the mjlab runtime
    environment). This function only builds configuration objects and does not
    initialize CUDA or advance physics.
    """
    from mjlab.actuator import BuiltinPositionActuatorCfg, BuiltinVelocityActuatorCfg
    import mujoco
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
    from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
    from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    from mjlab.managers.termination_manager import TerminationTermCfg
    from mjlab.sensor import ContactMatch, ContactSensorCfg
    from mjlab.sim import MujocoCfg, SimulationCfg
    from mjlab.tasks.velocity import mdp
    from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
    from mjlab.utils.spec_config import CollisionCfg
    from mjlab.viewer import ViewerConfig

    xml = Path(xml_path) if xml_path is not None else MJLAB_XML_PATH
    if not xml.is_file():
        raise FileNotFoundError(f"MJCF model not found: {xml}")

    def _spec_fn():
        spec = mujoco.MjSpec.from_file(str(xml))
        for actuator in list(spec.actuators):
            spec.delete(actuator)
        return spec

    collision = CollisionCfg(
        geom_names_expr=(r".*_collision(?:_\d+)?$",),
        contype=0,
        conaffinity=1,
        condim={r".*_foot_collision$": 3, ".*": 1},
        priority={r".*_foot_collision$": 1, ".*": 0},
        friction={r".*_foot_collision$": (W0_NOMINAL_FRICTION,)},
    )
    articulation = EntityArticulationInfoCfg(
        actuators=(
            BuiltinPositionActuatorCfg(
                target_names_expr=_W0_HIP_JOINT_NAMES,
                stiffness=W0_HIP_KP,
                damping=W0_HIP_KD,
                effort_limit=W0_LEG_EFFORT_LIMIT,
                armature=0.0,
                frictionloss=0.0,
            ),
            BuiltinPositionActuatorCfg(
                target_names_expr=_W0_THIGH_CALF_JOINT_NAMES,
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
    robot_cfg = EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=W0_INIT_POS,
            joint_pos={n: float(q) for n, q in zip(W0_ISAAC_JOINT_ORDER, W0_DEFAULT_Q_ISAAC)},
            joint_vel={".*": 0.0},
        ),
        collisions=(collision,),
        spec_fn=_spec_fn,
        articulation=articulation,
    )

    robot_asset_cfg = SceneEntityCfg("robot")

    def _joint_pos_rel_without_wheel(env, asset_cfg):
        robot = env.scene[asset_cfg.name]
        pos = robot.data.joint_pos.clone()
        wheel_ids = robot.find_joints(list(SM_WHEEL_ACTION_ORDER))[0]
        pos[:, wheel_ids] = 0.0
        return pos - robot.data.default_joint_pos

    actor_group = ObservationGroupCfg(
        terms={
            "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
            "base_ang_vel": ObservationTermCfg(
                func=mdp.builtin_sensor, params={"sensor_name": "robot/trunk_gyro"}
            ),
            "joint_pos": ObservationTermCfg(
                func=_joint_pos_rel_without_wheel, params={"asset_cfg": robot_asset_cfg}
            ),
            "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel),
            "actions": ObservationTermCfg(func=mdp.last_action),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )

    nonwheel_sensor = ContactSensorCfg(
        name="nonwheel_support",
        primary=ContactMatch(
            mode="geom",
            pattern=(
                r"base_link_collision(?:_\d+)?",
                r"[FR][LR]_(?:thigh|calf)_collision",
            ),
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("force",),
        reduce="netforce",
    )
    foot_sensor = ContactSensorCfg(
        name="foot_ground_forces",
        primary=ContactMatch(
            mode="geom",
            pattern=(
                "FL_foot_collision",
                "FR_foot_collision",
                "RL_foot_collision",
                "RR_foot_collision",
            ),
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("force",),
        reduce="netforce",
    )

    cfg = make_velocity_env_cfg()
    cfg.scene.entities = {"robot": robot_cfg}
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.sensors = (nonwheel_sensor, foot_sensor)
    cfg.scene.num_envs = int(num_envs)
    cfg.observations = {"actor": actor_group}
    cfg.actions = {
        "joint_pos": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=SM_LEG_ACTION_ORDER,
            scale=_W0_POS_ACTION_SCALE,
            use_default_offset=True,
        ),
        "wheel_vel": JointVelocityActionCfg(
            entity_name="robot",
            actuator_names=SM_WHEEL_ACTION_ORDER,
            scale=W0_WHEEL_VEL_SCALE,
            use_default_offset=False,
        ),
    }
    cfg.commands = {}
    cfg.events = {}
    cfg.rewards = {}
    cfg.curriculum = {}
    cfg.terminations = {"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)}
    cfg.decimation = DECIMATION
    cfg.episode_length_s = float(episode_length_s)
    cfg.seed = int(seed)
    cfg.sim = SimulationCfg(
        nconmax=45,
        njmax=500,
        mujoco=MujocoCfg(
            timestep=SIM_DT,
            iterations=50,
            ls_iterations=50,
            cone="elliptic",
            impratio=100.0,
        ),
    )
    cfg.viewer = ViewerConfig(
        origin_type=ViewerConfig.OriginType.ASSET_BODY,
        entity_name="robot",
        body_name="base_link",
        distance=3.0,
        elevation=-5.0,
        azimuth=90.0,
    )
    return cfg


def validate_mjcf_asset(xml_path: Path | None = None) -> dict[str, Any]:
    """CPU-only MuJoCo XML compilation check (zero physics steps)."""
    import mujoco

    xml = Path(xml_path) if xml_path is not None else MJLAB_XML_PATH
    model = mujoco.MjModel.from_xml_path(str(xml))
    joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)]
    gyro_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i) for i in range(model.nsensor)]
    return {
        "xml_path": str(xml),
        "mujoco_version": str(mujoco.__version__),
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "njnt": int(model.njnt),
        "nbody": int(model.nbody),
        "total_mass_kg": round(float(model.body_mass.sum()), 6),
        "joint_names_present": [n for n in W0_ISAAC_JOINT_ORDER if n in joint_names],
        "has_trunk_gyro": "trunk_gyro" in gyro_names,
        "has_base_link": "base_link" in body_names,
    }
