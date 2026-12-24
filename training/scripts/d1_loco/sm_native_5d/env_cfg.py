"""Clean Native 5D [vx, vy, wz, h, pitch] command sampler & mjlab env cfg factory.

Restores bidirectional vy (fixing SM1-SM8 hardcoded vy=0.0), enforces single pitch gating
(fixing CONFLICT-01), eliminates hidden startup DR leaks (fixing F0 negative control),
and strips all SM3-SM8 wheel-lock / ctrl_state / dist_state / a_w_eff complexity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import torch

from .interface import (
    DECIMATION,
    SIM_DT,
    STEP_DT,
    W0_ACTION_SCALE_SM,
    W0_DEFAULT_Q_ISAAC,
    W0_WHEEL_VEL_SCALE,
)


@dataclass
class Native5DCommandSpec:
    """Pure-Python 5D command family spec (shared by CPU mock, unit tests, and mjlab)."""

    lin_vel_x: tuple[float, float] = (-0.40, 0.40)
    lin_vel_y: tuple[float, float] = (-0.30, 0.30)
    lin_vel_y_supercritical_min: float = 0.12
    ang_vel_z: tuple[float, float] = (-0.45, 0.45)
    target_height: tuple[float, float] = (0.28, 0.45)
    target_pitch: tuple[float, float] = (-0.08, 0.08)
    height_reference_m: float = 0.35
    height_slew_rate_m_s: float = 0.04
    pitch_slew_rate_rad_s: float = 0.08
    resampling_time_range_s: tuple[float, float] = (4.0, 7.0)
    family_shares: dict[str, float] = field(
        default_factory=lambda: {
            "standing": 0.15,
            "single_vx": 0.15,
            "single_vy_bidir": 0.25,
            "single_wz": 0.15,
            "height_pitch": 0.10,
            "stop_go_reversal": 0.15,
            "coupled_5d": 0.05,
        }
    )

    def validate(self) -> None:
        total = sum(self.family_shares.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"family_shares must sum to 1.0, got {total}")
        if self.lin_vel_y[0] >= 0.0 or self.lin_vel_y[1] <= 0.0:
            raise ValueError(f"lin_vel_y must be bidirectional, got {self.lin_vel_y}")
        if self.lin_vel_y_supercritical_min <= 0.0:
            raise ValueError("lin_vel_y_supercritical_min must be > 0")


def pitch_gate_once(target_height: torch.Tensor) -> torch.Tensor:
    return ((target_height - 0.30) / 0.10).clamp(0.0, 1.0)


def sample_native_5d_commands_batch(
    num_envs: int,
    spec: Native5DCommandSpec,
    generator: torch.Generator | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    apply_pitch_gate: bool = True,
) -> tuple[torch.Tensor, list[str]]:
    """Sample balanced 5D [vx, vy, wz, h, p] goals.

    When `apply_pitch_gate=True`, `cmds[:, 4]` is single-gated `p_exec`.
    When `apply_pitch_gate=False`, `cmds[:, 4]` holds raw `p_cmd` so the caller
    (e.g. `_MjlabNative5DCommand._update_command`) gates it EXACTLY ONCE.
    """
    spec.validate()
    names = list(spec.family_shares.keys())
    probs = torch.tensor([spec.family_shares[k] for k in names], dtype=torch.float64)
    fam_idx = torch.multinomial(probs, num_envs, replacement=True, generator=generator).tolist()
    fam_names = [names[i] for i in fam_idx]

    cmds = torch.zeros((num_envs, 5), device="cpu", dtype=torch.float64)
    cmds[:, 3] = spec.height_reference_m

    def _u(lo: float, hi: float) -> float:
        r = float(torch.rand((), generator=generator).item())
        return lo + r * (hi - lo)

    for i, fam in enumerate(fam_names):
        if fam == "standing":
            cmds[i, 3] = _u(0.30, 0.44)
            cmds[i, 4] = 0.0
        elif fam == "single_vx":
            cmds[i, 0] = _u(*spec.lin_vel_x)
            cmds[i, 3] = spec.height_reference_m
        elif fam == "single_vy_bidir":
            sgn = 1.0 if float(torch.rand((), generator=generator).item()) >= 0.5 else -1.0
            mag = _u(spec.lin_vel_y_supercritical_min, max(abs(spec.lin_vel_y[0]), abs(spec.lin_vel_y[1])))
            cmds[i, 1] = sgn * mag
            cmds[i, 3] = spec.height_reference_m
        elif fam == "single_wz":
            cmds[i, 2] = _u(*spec.ang_vel_z)
            cmds[i, 3] = spec.height_reference_m
        elif fam == "height_pitch":
            h = _u(*spec.target_height)
            cmds[i, 3] = h
            cmds[i, 4] = _u(*spec.target_pitch)
        elif fam == "stop_go_reversal":
            mode = float(torch.rand((), generator=generator).item())
            if mode < 0.40:
                cmds[i, 1] = 0.0  # stop segment
            elif mode < 0.70:
                cmds[i, 1] = _u(spec.lin_vel_y_supercritical_min, spec.lin_vel_y[1])
            else:
                cmds[i, 1] = _u(spec.lin_vel_y[0], -spec.lin_vel_y_supercritical_min)
            cmds[i, 3] = spec.height_reference_m
        elif fam == "coupled_5d":
            cmds[i, 0] = _u(*spec.lin_vel_x)
            cmds[i, 1] = _u(*spec.lin_vel_y)
            cmds[i, 2] = _u(*spec.ang_vel_z)
            cmds[i, 3] = _u(0.30, 0.43)
            cmds[i, 4] = _u(*spec.target_pitch)

    # Apply pitch gate EXACTLY ONCE only when requested (never double-gate!).
    if apply_pitch_gate:
        cmds[:, 4] = cmds[:, 4] * pitch_gate_once(cmds[:, 3])
    return cmds.to(device=device, dtype=dtype), fam_names


def make_d1_native_5d_env_cfg(
    *,
    play: bool = False,
    dr_level: int = 0,
    episode_length_s: float = 20.0,
    cmd_spec: Native5DCommandSpec | None = None,
) -> Any:
    """Build real mjlab `ManagerBasedRlEnvCfg` for SM-Native-5D-B0 (only imported on live M1).

    Fixes SM8 Stage A's hidden startup DR bug: at `dr_level=0`, `foot_friction=(1.0,1.0)`,
    `base_com=(0,0,0)` (no per-env randomized mass/inertia/ipos), and `encoder_bias` &
    `push_robot` are removed. Note: `SimContext` keeps deterministic 4D (`foot_friction(1) + base_com(3)`).
    """
    from . import ensure_supermimic_paths
    ensure_supermimic_paths()

    import math as _m
    from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.managers.termination_manager import TerminationTermCfg
    from mjlab.sensor import ContactMatch, ContactSensorCfg
    from mjlab.sim import MujocoCfg, SimulationCfg
    from mjlab.tasks.velocity import mdp
    from supermimic_d1.tasks.env_cfgs import d1_w0_5d_env_cfg
    from supermimic_d1.tasks.nonwheel_support import NONWHEEL_SUPPORT, NonwheelSupport

    spec = cmd_spec if cmd_spec is not None else Native5DCommandSpec()
    spec.validate()
    family_names = tuple(spec.family_shares.keys())
    family_name_to_id = {name: i for i, name in enumerate(family_names)}

    @dataclass(kw_only=True)
    class _MjlabNative5DCommandCfg(CommandTermCfg):
        asset_name: str = "robot"
        resampling_time_range: tuple[float, float] = spec.resampling_time_range_s
        spec_obj: Native5DCommandSpec = field(default_factory=lambda: spec)

        def build(self, env):  # type: ignore[no-untyped-def]
            return _MjlabNative5DCommand(self, env)

    class _MjlabNative5DCommand(CommandTerm):
        def __init__(self, c: _MjlabNative5DCommandCfg, env):  # type: ignore[no-untyped-def]
            super().__init__(c, env)
            self._spec = c.spec_obj
            self.family_names: tuple[str, ...] = family_names
            self._command = torch.zeros((self.num_envs, 5), device=self.device)
            self._command[:, 3] = self._spec.height_reference_m
            self._target_cmd = self._command.clone()
            self.family_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)

        @property
        def command(self) -> torch.Tensor:
            return self._command

        def _resample_command(self, env_ids: torch.Tensor) -> None:
            n = int(len(env_ids))
            if n == 0:
                return
            # Store raw p_cmd; _update_command applies pitch_gate_once() EXACTLY ONCE.
            sampled, fams = sample_native_5d_commands_batch(
                n, self._spec, device=self.device, apply_pitch_gate=False
            )
            self._target_cmd[env_ids] = sampled
            fids = torch.tensor([family_name_to_id[nm] for nm in fams], dtype=torch.long, device=self.device)
            self.family_ids[env_ids] = fids

        def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
            if env_ids is not None:
                if len(env_ids) > 0:
                    self._command[env_ids, :4] = self._target_cmd[env_ids, :4]
                    gate = pitch_gate_once(self._command[env_ids, 3])
                    p_lo, p_hi = self._spec.target_pitch
                    self._command[env_ids, 4] = (
                        self._target_cmd[env_ids, 4].clamp(p_lo, p_hi) * gate
                    )
                return
            # Instant vel/yaw updates for crisp stop-go & reversal; slew h & pitch smoothly.
            self._command[:, :3] = self._target_cmd[:, :3]
            dh_lim = self._spec.height_slew_rate_m_s * self._env.step_dt
            dp_lim = self._spec.pitch_slew_rate_rad_s * self._env.step_dt
            dh = (self._target_cmd[:, 3] - self._command[:, 3]).clamp(-dh_lim, dh_lim)
            self._command[:, 3] = (self._command[:, 3] + dh).clamp(*self._spec.target_height)
            gate = pitch_gate_once(self._command[:, 3])
            p_lim_lo, p_lim_hi = self._spec.target_pitch
            p_goal = self._target_cmd[:, 4].clamp(p_lim_lo, p_lim_hi) * gate
            dp = (p_goal - self._command[:, 4]).clamp(-dp_lim, dp_lim)
            self._command[:, 4] = torch.clamp(self._command[:, 4] + dp, p_lim_lo * gate, p_lim_hi * gate)

        def _update_metrics(self) -> None:
            robot = self._env.scene["robot"]
            v_b = robot.data.root_link_lin_vel_b
            self.metrics["error_vel_xy"] += (
                torch.linalg.vector_norm(self._command[:, :2] - v_b[:, :2], dim=-1)
                / max(1, int(self._env.max_episode_length))
            )

    cfg = d1_w0_5d_env_cfg(play=play)
    # Add read-only per-wheel ground force sensor alongside d1_nonwheel_ground_readout().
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
    existing_names = {getattr(s, "name", "") for s in cfg.scene.sensors}
    if "foot_ground_forces" not in existing_names:
        cfg.scene.sensors = tuple(cfg.scene.sensors) + (foot_sensor,)
    cfg.commands = {"twist": _MjlabNative5DCommandCfg(resampling_time_range=spec.resampling_time_range_s)}
    cfg.decimation = DECIMATION
    cfg.episode_length_s = float(episode_length_s)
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

    # Remove encoder_bias & push_robot to avoid hidden startup randomization in B0.
    cfg.events.pop("encoder_bias", None)
    cfg.events.pop("push_robot", None)
    if dr_level == 0:
        cfg.events["foot_friction"].params["ranges"] = (1.0, 1.0)
        cfg.events["base_com"].params["ranges"] = {0: (0.0, 0.0), 1: (0.0, 0.0), 2: (0.0, 0.0)}
    elif dr_level == 1:
        cfg.events["foot_friction"].params["ranges"] = (0.75, 1.25)
        cfg.events["base_com"].params["ranges"] = {0: (-0.015, 0.015), 1: (-0.015, 0.015), 2: (-0.015, 0.015)}
    else:
        raise ValueError(f"Unsupported dr_level={dr_level} in M0/M1")

    # Safety-only real-env terminations (mirrors W0 + nonwheel support >5N for 0.1s).
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "fell_over": TerminationTermCfg(
            func=mdp.bad_orientation, params={"limit_angle": _m.acos(0.35)}
        ),
        "base_too_low": TerminationTermCfg(func=lambda env: (
            env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        ) < 0.11),
        NONWHEEL_SUPPORT: TerminationTermCfg(
            func=NonwheelSupport, params={"force_threshold": 5.0, "hold_s": 0.1}
        ),
    }

    # Logging reward stub; BPTT training signal comes from compute_native_5d_wm_reward in WM env.
    def _zero_rew(env):  # type: ignore[no-untyped-def]
        return torch.zeros(env.num_envs, device=env.device)

    cfg.rewards = {"native_5d_log_only": RewardTermCfg(func=_zero_rew, weight=1.0)}
    return cfg
