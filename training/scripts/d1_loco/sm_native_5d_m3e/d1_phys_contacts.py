"""D1 contact wrench target recording (mjlab 1.6.0 wrapper + pure-CPU MuJoCo extractor).

Mirrors official `tasks/phys_contacts.py` verbatim in sign convention and temporal indexing
WITHOUT modifying frozen `scripts/d1_loco/sm_native_5d/env_cfg.py`.
"""
from __future__ import annotations

from typing import Any

import mujoco
import numpy as np
import torch

from .d1_phys_model import D1_CONTACT_BODIES, D1_CONTACT_DIM, D1_CONTACT_GROUP_DIM, D1_CONTACT_GROUPS, D1_SUBSTEPS

BODY_SENSOR_NAME = "d1_phys_body_contact"
ROBOT_SENSOR_NAME = "d1_phys_robot_contact"
METRIC_NAME = "d1_phys_contact_record"
CONTACT_FIELDS = ("found", "force", "torque", "pos")


def _local_name(name: str) -> str:
    return name.rsplit("/", 1)[-1]


def configure_d1_phys_contacts(cfg: Any, *, ground_geom_name: str = "terrain", terrain_body: bool = False) -> Any:
    """Attach 4x5ms world-frame netforce sensors onto a freshly built D1 mjlab env cfg."""
    from mjlab.managers import MetricsTermCfg
    from mjlab.sensor import ContactMatch, ContactSensorCfg

    if cfg.decimation != D1_SUBSTEPS or abs(cfg.sim.mujoco.timestep - 0.005) > 1e-12:
        raise ValueError("D1 PHYS contact labels require 4 x 5 ms simulator substeps")
    if not isinstance(ground_geom_name, str) or not ground_geom_name:
        raise ValueError("An exact ground geom name is required")
    sensors = tuple(cfg.scene.sensors or ())
    names = {s.name for s in sensors}
    if names.intersection((BODY_SENSOR_NAME, ROBOT_SENSOR_NAME)) or METRIC_NAME in getattr(cfg, "metrics", {}):
        raise ValueError("D1 PHYS contact recording is already configured")
    secondary = ContactMatch(mode="body" if terrain_body else "geom", pattern=ground_geom_name)
    cfg.scene.sensors = sensors + (
        ContactSensorCfg(
            name=BODY_SENSOR_NAME,
            primary=ContactMatch(mode="body", pattern=D1_CONTACT_BODIES, entity="robot"),
            secondary=secondary,
            fields=CONTACT_FIELDS,
            reduce="netforce",
            num_slots=1,
            secondary_policy="error",
            history_length=0,
        ),
        ContactSensorCfg(
            name=ROBOT_SENSOR_NAME,
            primary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
            secondary=ContactMatch(mode="body" if terrain_body else "geom", pattern=ground_geom_name),
            fields=CONTACT_FIELDS,
            reduce="netforce",
            num_slots=1,
            secondary_policy="error",
            history_length=0,
        ),
    )
    cfg.metrics = dict(getattr(cfg, "metrics", {}))
    cfg.metrics[METRIC_NAME] = MetricsTermCfg(
        func=record_d1_phys_contacts_substep,
        per_substep=True,
        params={"ground_geom_name": ground_geom_name, "terrain_body": terrain_body},
    )
    return cfg


class D1PhysContactRecorder:
    """Chronological 4x5ms ground-on-robot wrench recorder for mjlab 1.6.0 live envs."""

    def __init__(self, env: Any, *, ground_geom_name: str = "terrain", terrain_body: bool = False) -> None:
        self.env = getattr(env, "unwrapped", env)
        env = self.env
        if env.cfg.decimation != D1_SUBSTEPS or abs(float(env.physics_dt) - 0.005) > 1e-12:
            raise ValueError("D1PhysContactRecorder requires four 5 ms native substeps")
        self.ground_geom_name = ground_geom_name
        model = env.sim.mj_model
        try:
            ground = model.body(ground_geom_name) if terrain_body else model.geom(ground_geom_name)
        except KeyError as exc:
            raise ValueError(f"Ground geom/body {ground_geom_name!r} not found") from exc
        ground_id = int(ground.id)
        if not terrain_body and int(model.geom_type[ground_id]) != int(mujoco.mjtGeom.mjGEOM_PLANE):
            raise ValueError("Flat-ground D1 PHYS recorder requires a plane geom")
        robot = env.scene["robot"]
        body_names = [_local_name(n) for n in robot.body_names]
        if len(set(body_names)) != len(body_names):
            raise ValueError("Ambiguous D1 body names after namespace removal")
        local_indices = [body_names.index(n) for n in D1_CONTACT_BODIES]
        global_ids = torch.as_tensor(robot.indexing.body_ids, device=env.device, dtype=torch.long)
        self.body_ids = global_ids[torch.tensor(local_indices, device=env.device)]
        ground_body_id = ground_id if terrain_body else int(model.geom_bodyid[ground_id])
        if ground_body_id in global_ids.tolist():
            raise ValueError("Ground filter unexpectedly resolves to a robot body")
        self.body_sensor = env.scene[BODY_SENSOR_NAME]
        self.robot_sensor = env.scene[ROBOT_SENSOR_NAME]
        for sensor in (self.body_sensor, self.robot_sensor):
            match = sensor.cfg.secondary
            if (
                sensor.cfg.reduce != "netforce"
                or sensor.cfg.num_slots != 1
                or tuple(sensor.cfg.fields) != CONTACT_FIELDS
                or match is None
                or match.mode != ("body" if terrain_body else "geom")
                or match.pattern != ground_geom_name
                or match.entity not in (None, "")
                or sensor.cfg.secondary_policy != "error"
            ):
                raise ValueError("D1 PHYS labels require exact ground-only world-frame net wrenches")
        sensor_names = [_local_name(n) for n in self.body_sensor.primary_names]
        if len(sensor_names) != len(D1_CONTACT_BODIES) or set(sensor_names) != set(D1_CONTACT_BODIES):
            raise ValueError("Body sensor must resolve each of the 4 D1 foot bodies exactly once")
        self.body_order = torch.tensor([sensor_names.index(n) for n in D1_CONTACT_BODIES], device=env.device)
        if [_local_name(n) for n in self.robot_sensor.primary_names] != ["base_link"]:
            raise ValueError("Robot contact sensor must resolve only the base_link subtree")
        dtype = env.sim.data.xpos.dtype
        self.buffer = torch.zeros(
            (env.num_envs, D1_SUBSTEPS, len(D1_CONTACT_GROUPS), D1_CONTACT_GROUP_DIM),
            dtype=dtype,
            device=env.device,
        )
        self.metric_zero = torch.zeros(env.num_envs, dtype=dtype, device=env.device)
        self.last_sim_step: int | None = None
        self.recorded_bins = 0
        self.completed_steps = 0
        env._d1_phys_contact_buffer = self.buffer
        env._d1_phys_contact_recorder = self

    def _frame(self) -> torch.Tensor:
        env = self.env
        origins = env.sim.data.xpos[:, self.body_ids] - env.scene.env_origins[:, None]
        groups: list[torch.Tensor] = []
        for sensor, order, origin in (
            (self.body_sensor, self.body_order, origins),
            (self.robot_sensor, None, torch.zeros_like(origins[:, :1])),
        ):
            data = sensor.data
            values = (data.found, data.force, data.torque, data.pos)
            if any(v is None for v in values):
                raise ValueError("Missing D1 PHYS net-contact sensor field")
            found, force, torque, pos = values
            if order is not None:
                found, force, torque, pos = (v[:, order] for v in values)
            if found.shape != origin.shape[:2] or any(v.shape != origin.shape for v in (force, torque, pos)):
                raise ValueError("D1 PHYS sensor field shape mismatch")
            found = (found > 0).to(dtype=force.dtype).unsqueeze(-1)
            pos = (pos - env.scene.env_origins[:, None]) * found
            # Negate sensor reaction to obtain ground-on-robot wrench (matches official phys_contacts.py:151).
            groups.append(torch.cat((found, -force, -torque, pos, origin), dim=-1))
        return torch.cat(groups, dim=1)

    def capture_substep(self) -> torch.Tensor:
        counter = int(self.env._sim_step_counter)
        slot = (counter - 1) % D1_SUBSTEPS
        if self.last_sim_step is None:
            if slot != 0:
                raise RuntimeError("D1 PHYS recording must start at physics substep slot 0")
        elif counter != self.last_sim_step + 1:
            raise RuntimeError("Missing/repeated physics callback in D1 PHYS contact recording")
        if slot == 0:
            self.recorded_bins = 0
        if slot != self.recorded_bins:
            raise RuntimeError("D1 PHYS contact substeps out of chronological order")
        with torch.no_grad():
            self.buffer[:, slot].copy_(self._frame())
        self.recorded_bins += 1
        self.last_sim_step = counter
        if self.recorded_bins == D1_SUBSTEPS:
            self.completed_steps += 1
        return self.metric_zero

    def labels(self, *, clone: bool = True) -> torch.Tensor:
        if self.recorded_bins != D1_SUBSTEPS:
            raise RuntimeError("D1 PHYS contact labels requested before all 4 substeps recorded")
        value = self.buffer.flatten(start_dim=1)
        assert value.shape[-1] == D1_CONTACT_DIM
        return value.clone() if clone else value


def bind_d1_phys_contacts(env: Any, *, ground_geom_name: str = "terrain") -> D1PhysContactRecorder:
    env = getattr(env, "unwrapped", env)
    existing = getattr(env, "_d1_phys_contact_recorder", None)
    if existing is not None:
        if existing.ground_geom_name != ground_geom_name:
            raise ValueError("D1 PHYS recorder already bound to another ground geom")
        return existing
    terrain_body = bool(env.cfg.metrics[METRIC_NAME].params.get("terrain_body", False))
    return D1PhysContactRecorder(env, ground_geom_name=ground_geom_name, terrain_body=terrain_body)


def record_d1_phys_contacts_substep(env: Any, *, ground_geom_name: str = "terrain", terrain_body: bool = False) -> torch.Tensor:
    return bind_d1_phys_contacts(env, ground_geom_name=ground_geom_name).capture_substep()


def extract_cpu_mujoco_contact_frame(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    wheel_body_ids: tuple[int, ...] | list[int],
    ground_geom_ids: set[int],
    *,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-CPU MuJoCo 4.0.1 ground-on-robot contact wrench extractor for M3E-0 verification.

    Returns `(label_5x13, wrench_world_4x6_at_body_origin, contact_point_4x3)` where
    `wrench_world_4x6_at_body_origin` holds `[Fx, Fy, Fz, nx_o, ny_o, nz_o]` in world frame.
    MuJoCo `mj_contactForce` returns force/torque applied by geom1 on geom2 in the contact
    frame (normal pointing from geom1 -> geom2); we convert rigorously to ground-on-robot
    in world frame and shift moment from contact point `c` to wheel body origin `p_b`.
    """
    n_w = len(wheel_body_ids)
    id_to_slot = {int(bid): i for i, bid in enumerate(wheel_body_ids)}
    found = np.zeros((n_w + 1,), dtype=np.float64)
    f_sum = np.zeros((n_w + 1, 3), dtype=np.float64)
    n_sum_at_origin = np.zeros((n_w + 1, 3), dtype=np.float64)
    c_weighted = np.zeros((n_w + 1, 3), dtype=np.float64)
    fn_weight = np.zeros((n_w + 1,), dtype=np.float64)
    origins = np.zeros((n_w + 1, 3), dtype=np.float64)
    for i, bid in enumerate(wheel_body_ids):
        origins[i] = d.xpos[int(bid)]

    cf = np.zeros(6, dtype=np.float64)
    for cid in range(int(d.ncon)):
        con = d.contact[cid]
        g1, g2 = int(con.geom1), int(con.geom2)
        g1_is_gnd = g1 in ground_geom_ids
        g2_is_gnd = g2 in ground_geom_ids
        if g1_is_gnd == g2_is_gnd:
            continue
        robot_geom = g2 if g1_is_gnd else g1
        robot_body = int(m.geom_bodyid[robot_geom])
        mujoco.mj_contactForce(m, d, cid, cf)
        # Contact frame columns are rows of con.frame.reshape(3,3) (axes x=normal, y=t1, z=t2).
        R_c = np.array(con.frame, dtype=np.float64).reshape(3, 3).T
        f_c = R_c @ cf[:3]
        n_c = R_c @ cf[3:]
        # mj_contactForce gives force of geom1 on geom2.
        # If geom1 is ground, +f_c is ground-on-robot; if geom2 is ground, negate.
        sign = 1.0 if g1_is_gnd else -1.0
        f_w = sign * f_c
        n_cw = sign * n_c
        pos = np.array(con.pos, dtype=np.float64)

        # Accumulate into robot diagnostic group (slot n_w, origin=0)
        found[n_w] = 1.0
        f_sum[n_w] += f_w
        n_sum_at_origin[n_w] += n_cw + np.cross(pos, f_w)
        wt = max(float(np.linalg.norm(f_w)), 1e-12)
        c_weighted[n_w] += wt * pos
        fn_weight[n_w] += wt

        if robot_body in id_to_slot:
            sl = id_to_slot[robot_body]
            found[sl] = 1.0
            f_sum[sl] += f_w
            n_sum_at_origin[sl] += n_cw + np.cross(pos - origins[sl], f_w)
            c_weighted[sl] += wt * pos
            fn_weight[sl] += wt

    c_avg = np.zeros_like(c_weighted)
    for k in range(n_w + 1):
        if fn_weight[k] > 0.0:
            c_avg[k] = c_weighted[k] / fn_weight[k]

    # Store moment about contact point c_avg so `n_o = n_c + (c - origin) x f` matches contact_loss() exactly.
    n_about_c = np.zeros_like(n_sum_at_origin)
    for k in range(n_w + 1):
        if found[k] > 0.0:
            n_about_c[k] = n_sum_at_origin[k] - np.cross(c_avg[k] - origins[k], f_sum[k])

    label = np.concatenate([found[:, None], f_sum, n_about_c, c_avg, origins], axis=-1)
    wrench_at_origin = np.concatenate([f_sum[:n_w], n_sum_at_origin[:n_w]], axis=-1)
    return (
        torch.tensor(label, dtype=dtype),
        torch.tensor(wrench_at_origin, dtype=dtype),
        torch.tensor(c_avg[:n_w], dtype=dtype),
    )
