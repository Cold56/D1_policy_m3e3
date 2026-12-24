"""Clean native SuperMimic 5D core wrapping official `HybridRobotics/supermimic`.

Strictly reuses upstream `Dynamics`, `MultiEncoderAE`, `WorldModelLearner`,
`ActorCriticPolicyLearner`, `ReplayBuffer`, and `D1GenCoordRepresentation`.
Zero `ctrl_state`, zero `dist_state`, zero `a_w_eff` 4:1 inversion, zero Fz head,
zero wheel-lock FSM, zero research innovations.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import torch
import torch.nn as nn
from tensordict import TensorDict

from . import ensure_supermimic_paths
ensure_supermimic_paths()

from supermimic.learners.learner_utils import _optimize_step  # noqa: E402
from supermimic.learners.policy_learner import (  # noqa: E402
    ActorCriticPolicyLearner,
    ActorCriticPolicyLearnerCfg,
)
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg  # noqa: E402
from supermimic.models import Dynamics, MultiEncoderAE, _CudaGraphNormalization, build_mlp  # noqa: E402
from supermimic.replay_buffer import FieldSpec, ReplayBuffer  # noqa: E402
from supermimic.tasks.task_spec import build_actor_obs_td  # noqa: E402
from supermimic_d1.representations import D1GenCoordRepresentation  # noqa: E402
from supermimic_d1.tasks.task_spec import resolve_loco_task_specs  # noqa: E402

from scripts.d1_loco.pure_5d_p0.numerical_integrity import (  # noqa: E402
    NumericalIntegrityConfig,
    NumericalIntegrityError,
)
from .interface import (  # noqa: E402
    DECIMATION,
    PROPRIO_54_WHEEL_POS_ZERO_INDICES,
    REP_STATE_WHEEL_POS_ZERO_INDICES,
    STEP_DT,
    SUBSTEP_COEFF,
    W0_ACTION_OFFSET_SM,
    W0_ACTION_SCALE_SM,
    W0_DEFAULT_Q_ISAAC,
    sm_raw_action_limits_16,
)
from .rewards import (  # noqa: E402
    Native5DRewardCfg,
    NativeW0WheelKinematics,
    compute_lat_scrub_curriculum_scale,
    compute_native_5d_wm_reward,
)

AmpDtypeName = Literal["float32", "bfloat16"]


def _resolve_amp_dtype(amp_dtype: AmpDtypeName) -> torch.dtype | None:
    if amp_dtype == "float32":
        return None
    if amp_dtype == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unsupported amp_dtype={amp_dtype!r}; expected 'float32' or 'bfloat16'")


class SafeCudaGraphNormalization(_CudaGraphNormalization):
    """CUDA-graph-safe EmpiricalNormalization with std floor, zero-slot pinning, and finiteness check.

    Preserves all upstream buffer pointers (`_mean`, `_var`, `_std`, `count`) via in-place ops.
    """

    def __init__(
        self,
        shape: int,
        *,
        eps: float = 1e-6,
        min_std_floor: float = 0.05,
        frozen_zero_dims: tuple[int, ...] = (),
        until: int | None = None,
    ) -> None:
        super().__init__(shape, eps=eps, until=until)
        self.dim = int(shape)
        self.min_std_floor = float(min_std_floor)
        self.frozen_zero_dims = tuple(int(i) for i in frozen_zero_dims)
        self._has_frozen_dims: bool = len(self.frozen_zero_dims) > 0
        mask = torch.zeros((self.dim,), dtype=torch.bool)
        for idx in self.frozen_zero_dims:
            if not (0 <= idx < self.dim):
                raise ValueError(f"frozen_zero_dim {idx} out of bounds for dim={self.dim}")
            mask[idx] = True
        self.register_buffer("_frozen_mask", mask, persistent=False)

    def _effective_mean_std(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self._mean
        std = torch.clamp(self._std, min=self.min_std_floor)
        if self._has_frozen_dims:
            m = self._frozen_mask.unsqueeze(0)
            mean = torch.where(m, torch.zeros_like(mean), mean)
            std = torch.where(m, torch.ones_like(std), std)
        if mean.device != x.device or mean.dtype != x.dtype:
            mean = mean.to(device=x.device, dtype=x.dtype)
        std_eps = std + self.eps
        if std_eps.device != x.device or std_eps.dtype != x.dtype:
            std_eps = std_eps.to(device=x.device, dtype=x.dtype)
        return mean, std_eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean, std = self._effective_mean_std(x)
        return (x - mean) / std

    @torch.jit.unused
    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        mean, std = self._effective_mean_std(y)
        return y * std + mean

    @torch.jit.unused
    def update(self, x: torch.Tensor) -> None:
        if not self.training:
            return
        if self.until is not None and self.count >= self.until:
            return
        if not bool(torch.isfinite(x).all()):
            raise NumericalIntegrityError(
                "NUM_INTEGRITY_NORM_UPDATE_NONFINITE",
                f"Non-finite value passed to SafeCudaGraphNormalization.update (dim={self.dim})",
                {"dim": self.dim},
            )
        flat = x.reshape(-1, self.dim)
        if flat.shape[0] == 0:
            return
        # Save pointers before calling super().update() so buffers remain graph-stable.
        mean_buf, var_buf, std_buf, count_buf = self._mean, self._var, self._std, self.count
        super().update(flat)
        if self._mean is not mean_buf:
            mean_buf.copy_(self._mean)
            self._mean = mean_buf
        if self._var is not var_buf:
            var_buf.copy_(self._var)
            self._var = var_buf
        if self._std is not std_buf:
            std_buf.copy_(self._std)
            self._std = std_buf
        if self.count is not count_buf:
            count_buf.copy_(self.count)
            self.count = count_buf
        if self._has_frozen_dims:
            m = self._frozen_mask.unsqueeze(0)
            self._mean.masked_fill_(m, 0.0)
            self._var.masked_fill_(m, 1.0)
            self._std.masked_fill_(m, 1.0)


class Native5DDynamics(Dynamics):
    """Official SuperMimic Dynamics with configurable precision (`float32` vs `bfloat16`)
    and `SafeCudaGraphNormalization` on `rep_state` (wheel zero slots pinned) and `action`.
    """

    def __init__(
        self,
        representation: D1GenCoordRepresentation,
        num_actions: int,
        sim_ctx_dim: int,
        action_scale: torch.Tensor,
        action_offset: torch.Tensor,
        hidden_dims: tuple[int, ...] = (2048, 2048, 2048),
        *,
        amp_dtype: AmpDtypeName = "float32",
        min_std_floor: float = 0.05,
        rep_zero_dims: tuple[int, ...] = REP_STATE_WHEEL_POS_ZERO_INDICES,
    ) -> None:
        super().__init__(
            representation=representation,
            num_actions=num_actions,
            sim_ctx_dim=sim_ctx_dim,
            action_scale=action_scale,
            action_offset=action_offset,
            hidden_dims=hidden_dims,
        )
        self.amp_dtype_name: AmpDtypeName = amp_dtype
        self._amp_dtype = _resolve_amp_dtype(amp_dtype)
        self.sim_ctx_dim = int(sim_ctx_dim)
        self.state_normalizer = SafeCudaGraphNormalization(
            self.num_rep_state,
            min_std_floor=min_std_floor,
            frozen_zero_dims=rep_zero_dims,
        )
        self.action_normalizer = SafeCudaGraphNormalization(
            num_actions,
            min_std_floor=min_std_floor,
        )

    def forward(
        self,
        rep_state: torch.Tensor,
        action: torch.Tensor,
        aux_state: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state_norm = self.state_normalizer(rep_state)
        action_norm = self.action_normalizer(self.proc(action))
        x = torch.cat([state_norm, action_norm, sim_ctx], dim=-1)
        if self._amp_dtype is not None:
            with torch.autocast(device_type=x.device.type, dtype=self._amp_dtype):
                prediction = self.mlp(x).float()
        else:
            with torch.autocast(device_type=x.device.type, enabled=False):
                prediction = self.mlp(x)
        return self._apply_prediction(aux_state, rep_state, prediction, self.dt)


class Native5DMultiEncoderAE(MultiEncoderAE):
    """Official MultiEncoderAE with `SafeCudaGraphNormalization` on deploy proprio (wheel zeros pinned)."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        task_specs: list[Any],
        slot_mix: dict[str, float],
        latent_dim: int,
        hidden_dims: tuple[int, ...],
        latent_bc_weight: float,
        history_length: int,
        *,
        min_std_floor: float = 0.05,
        obs_zero_dims: tuple[int, ...] = PROPRIO_54_WHEEL_POS_ZERO_INDICES,
    ) -> None:
        super().__init__(
            obs_dim=obs_dim,
            action_dim=action_dim,
            task_specs=task_specs,
            slot_mix=slot_mix,
            latent_dim=latent_dim,
            hidden_dims=hidden_dims,
            latent_bc_weight=latent_bc_weight,
            history_length=history_length,
        )
        self.obs_normalizer = SafeCudaGraphNormalization(
            obs_dim,
            min_std_floor=min_std_floor,
            frozen_zero_dims=obs_zero_dims,
        )
        self.goal_normalizers = nn.ModuleDict(
            {
                ts.name: SafeCudaGraphNormalization(ts.goal_dim, min_std_floor=min_std_floor)
                for ts in task_specs
            }
        )


class Native5DWorldModelEnv:
    """Clean 50 Hz differentiable world-model env for SM-Native-5D-B0 (zero lock FSM / Fz head)."""

    def __init__(
        self,
        dynamics: Native5DDynamics,
        representation: D1GenCoordRepresentation,
        *,
        history_length: int,
        termination_softness: float,
        reward_cfg: Native5DRewardCfg,
        soft_joint_pos_limits_isaac: torch.Tensor,
        action_limits: tuple[torch.Tensor, torch.Tensor],
        step_dt: float = STEP_DT,
        min_base_height: float = 0.11,
        height_threshold: float = 0.08,
        fall_limit_angle_rad: float = math.acos(0.35),
    ) -> None:
        if termination_softness <= 0.0:
            raise ValueError(f"termination_softness must be > 0, got {termination_softness}")
        self.dynamics = dynamics
        self.representation = representation
        self.history_length = int(history_length)
        self.reward_cfg = reward_cfg
        self._termination_softness = float(termination_softness)
        self._action_limits = action_limits
        self._soft_limits = soft_joint_pos_limits_isaac
        self._reward_scale = float(step_dt)
        self.max_step_reward = reward_cfg.max_positive_step_rate() * self._reward_scale
        self._min_base_height = float(min_base_height)
        self._height_threshold = float(height_threshold)
        self._fall_gravity_z = -math.cos(float(fall_limit_angle_rad))
        dev = next(dynamics.parameters()).device
        dt = next(dynamics.parameters()).dtype
        self._soft_limits = soft_joint_pos_limits_isaac.to(device=dev, dtype=dt)
        self.fk_mod = NativeW0WheelKinematics().to(device=dev, dtype=dt)
        self._lat_scrub_scale = torch.tensor(1.0, device=dev, dtype=dt)
        self.noisy_sensor: bool = True

    def set_training_iteration(self, iteration: int) -> float:
        """In-place CUDA-Graph-safe update of lateral-scrub curriculum scale."""
        scale = compute_lat_scrub_curriculum_scale(int(iteration), self.reward_cfg)
        self._lat_scrub_scale.fill_(scale)
        return scale

    def reset(self, batch: TensorDict) -> TensorDict:
        full_states = batch["state"]
        self.aux_state = self.representation.extract_aux_state(full_states).detach()
        self.rep_state = self.representation.represent(full_states).detach()
        self.joint_state = self.representation.joint_state(self.rep_state)
        self.last_actions = batch["prev_action"].detach()
        self.sim_ctx = batch["sim_ctx"].detach()
        self.commands = batch["command"].detach()
        if self.history_length > 1:
            self._past_sensors = self._warmstart_past_sensors(batch)
        self._latest_sensor = self._synth_sensor()
        return self.get_observations()

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
        if self._action_limits is not None:
            actions = actions.clamp(*self._action_limits)
        self.aux_state, self.rep_state = self.dynamics(
            self.rep_state, actions, self.aux_state, self.sim_ctx
        )
        self.joint_state = self.representation.joint_state(self.rep_state)

        soft_lim = self._soft_limits
        if soft_lim.device != self.rep_state.device or soft_lim.dtype != self.rep_state.dtype:
            soft_lim = soft_lim.to(device=self.rep_state.device, dtype=self.rep_state.dtype)
        fk_mod = self.fk_mod
        if fk_mod.r0.device != self.rep_state.device or fk_mod.r0.dtype != self.rep_state.dtype:
            fk_mod = fk_mod.to(device=self.rep_state.device, dtype=self.rep_state.dtype)
        rate, _ = compute_native_5d_wm_reward(
            self.rep_state,
            actions,
            self.last_actions,
            self.commands,
            soft_lim,
            self.reward_cfg,
            fk_mod,
            lat_scrub_scale=self._lat_scrub_scale,
        )
        term_prob = self._compute_term_prob()
        self.last_actions = actions

        if self.history_length > 1:
            self._past_sensors = torch.cat(
                [self._past_sensors[:, 1:], self._latest_sensor.unsqueeze(1)], dim=1
            )
        self._latest_sensor = self._synth_sensor()
        return self.get_observations(), rate * self._reward_scale, term_prob

    def _synth_sensor(self) -> torch.Tensor:
        return self.representation.compute_actor_sensor(
            self.rep_state,
            self.sim_ctx,
            aux_state=self.aux_state,
            joint_state=self.joint_state,
            last_action=self.last_actions,
            noisy=self.noisy_sensor,
        )

    def get_observations(self) -> TensorDict:
        history = self._latest_sensor.unsqueeze(1)
        if self.history_length > 1:
            history = torch.cat([self._past_sensors, history], dim=1)
        goal = self.commands
        critic = torch.cat([self.rep_state, goal, self.sim_ctx], dim=-1)
        return build_actor_obs_td({"velocity": goal}, history, critic)

    def _compute_term_prob(self) -> torch.Tensor:
        z = self.rep_state[..., 0]
        g_b = self.rep_state[..., 1:4]
        height_err = torch.clamp(
            self._min_base_height + self._height_threshold - z, min=0.0
        ) / self._height_threshold
        tilt_err = (g_b[..., 2] + 1.0) / (self._fall_gravity_z + 1.0)
        normalized_error = torch.maximum(height_err, tilt_err)
        return torch.sigmoid((normalized_error - 1.0) / self._termination_softness)

    def _warmstart_past_sensors(self, batch: TensorDict) -> torch.Tensor:
        raw_win = batch["sensor_window"][:, :-1]
        noisy = self.representation.add_proprio_noise(raw_win) if self.noisy_sensor else raw_win
        pad = batch["pad_mask"][:, :-1]
        first_real = (~pad).int().argmax(dim=1)
        shared = noisy[torch.arange(len(noisy), device=noisy.device), first_real]
        return torch.where(pad.unsqueeze(-1), shared.unsqueeze(1), noisy)


class Native5DActorCriticLearner(ActorCriticPolicyLearner):
    """Official ActorCriticPolicyLearner (SHAC BPTT + GAE Critic + Muon/Adam) with configurable precision."""

    def __init__(
        self,
        policy: nn.Module,
        critic: nn.Module,
        wm_env: Native5DWorldModelEnv,
        cfg: ActorCriticPolicyLearnerCfg,
        device: str = "cpu",
        *,
        amp_dtype: AmpDtypeName = "float32",
    ) -> None:
        super().__init__(policy, critic, wm_env, cfg, device=device)
        self.amp_dtype_name: AmpDtypeName = amp_dtype
        self._amp_dtype = _resolve_amp_dtype(amp_dtype)

    def _train_batch(self, start: TensorDict) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        obs = self.wm_env.reset(start)
        ret, aux_loss, survival = 0.0, 0.0, 1.0
        rollout: list[TensorDict] = []
        term_prob = torch.zeros(obs.shape[0], device=obs.device, dtype=torch.float32)
        for t in range(cfg.horizon):
            if self._amp_dtype is not None:
                with torch.autocast(device_type=obs.device.type, dtype=self._amp_dtype):
                    actions = self._rollout_actor(obs).float()
            else:
                with torch.autocast(device_type=obs.device.type, enabled=False):
                    actions = self._rollout_actor(obs)
            next_obs, reward, term_prob = self.wm_env.step(actions)
            step = {"critic": obs["critic"], "reward": reward, "done": term_prob}
            rollout.append(TensorDict(step, batch_size=reward.shape).detach())
            ret = ret + (cfg.gamma ** t) * survival * reward
            aux_loss = aux_loss + getattr(self.actor, "auxiliary_loss", lambda: 0.0)()
            if cfg.survival_masking:
                survival = survival * (1.0 - term_prob)
            obs = next_obs
        ret = ret + self._bootstrap(obs, survival, term_prob)
        loss = (-ret + aux_loss).mean()
        grad_norm = _optimize_step(
            self.actor_optimizers, loss, self.actor_params, 1.0, cfg.grad_clip_value
        )
        return {
            "return": ret.mean().detach(),
            "grad_norm": grad_norm,
            **self._fit_critic(rollout, obs),
            **getattr(self.actor, "auxiliary_stats", lambda: {})(),
        }

    def _graph_state(self) -> list[torch.Tensor]:
        """Track the in-place curriculum scalar buffer so CapturedUpdate stays valid across replays."""
        return super()._graph_state() + [self.wm_env._lat_scrub_scale]


def build_native_5d_representation(
    *,
    num_joints: int = 16,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    dt: float = STEP_DT,
    decimation: int = DECIMATION,
) -> D1GenCoordRepresentation:
    """Build D1GenCoordRepresentation directly without requiring a live mjlab scene."""
    default_q = torch.tensor(W0_DEFAULT_Q_ISAAC, device=device, dtype=dtype)
    rep = D1GenCoordRepresentation(num_joints=num_joints, default_joint_pos=default_q)
    rep.actor_obs_mode = "proprio"
    rep.register_buffer(
        "_proprio_noise_bounds",
        rep.proprio_noise_bounds(num_joints, torch.device(device)).to(dtype=dtype),
        persistent=False,
    )
    wheel_mask = torch.ones(num_joints, device=device, dtype=dtype)
    for idx in (3, 7, 11, 15):
        wheel_mask[idx] = 0.0
    rep.register_buffer("_joint_position_mask", wheel_mask, persistent=False)
    rep.dt = float(dt)
    rep.substep_coeff = (decimation + 1) / (2.0 * decimation)
    return rep.to(device=device, dtype=dtype)


class Native5DWorldModelLearner(WorldModelLearner):
    """WorldModelLearner with optional exact additive v_b/w_b supervision (WM-V1).

    Preserves the exact upstream 4-block loss denominator (44.0) and effective weights
    (0.0000% dilution), adding:
        loss_vel = (3.0 * w_vb * mse(v_b) + 3.0 * w_wb * mse(w_b)) / 44.0
    CUDA-Graph-safe: uses only pre-allocated scalar tensors / device-side ops.
    """

    def __init__(
        self,
        dynamics: Dynamics,
        representation: D1GenCoordRepresentation,
        cfg: WorldModelLearnerCfg,
        device: str = "cpu",
        *,
        nominal_error_root_lin_vel: float = 0.15,
        nominal_error_root_ang_vel: float = 0.25,
    ) -> None:
        super().__init__(dynamics, representation, cfg, device=device)
        self.base_total_width: float = 44.0  # root_pos(3) + root_ori(9) + joint_pos(16) + joint_vel(16)
        self.w_vb: float = 0.0 if nominal_error_root_lin_vel <= 0.0 else 1.0 / (float(nominal_error_root_lin_vel) ** 2)
        self.w_wb: float = 0.0 if nominal_error_root_ang_vel <= 0.0 else 1.0 / (float(nominal_error_root_ang_vel) ** 2)
        self.nominal_error_root_lin_vel = float(nominal_error_root_lin_vel)
        self.nominal_error_root_ang_vel = float(nominal_error_root_ang_vel)
        # Register names so upstream _update_from() logs Loss/root_lin_vel & Loss/root_ang_vel automatically.
        self.loss_group_weights = {
            **self.loss_group_weights,
            "root_lin_vel": self.w_vb,
            "root_ang_vel": self.w_wb,
        }
        # Re-bind compiled loss to overridden _compute_losses.
        self._compiled_compute_losses = (
            torch.compile(self._compute_losses)
            if torch.device(device).type == "cuda"
            else self._compute_losses
        )

    def _compute_losses(
        self,
        pred_rep_states: torch.Tensor,
        pred_aux_states: torch.Tensor,
        gt_rep_states: torch.Tensor,
        gt_aux_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pred_blocks = self.representation.loss_blocks(pred_rep_states, pred_aux_states)
        gt_blocks = self.representation.loss_blocks(gt_rep_states, gt_aux_states)
        sq_errs = {name: (pred_blocks[name] - gt_blocks[name]) ** 2 for name in pred_blocks}
        base_mse = torch.stack([sq.mean() for sq in sq_errs.values()])
        widths = torch.stack([base_mse.new_full((), sq.shape[-1]) for sq in sq_errs.values()])
        weights = torch.stack([base_mse.new_full((), self.loss_group_weights[name]) for name in sq_errs])
        loss_base = (base_mse * weights * widths).sum() / widths.sum()

        mse_vb = ((pred_rep_states[..., 4:7] - gt_rep_states[..., 4:7]) ** 2).mean()
        mse_wb = ((pred_rep_states[..., 7:10] - gt_rep_states[..., 7:10]) ** 2).mean()
        coeff_vb = base_mse.new_full((), self.w_vb * 3.0 / self.base_total_width)
        coeff_wb = base_mse.new_full((), self.w_wb * 3.0 / self.base_total_width)
        loss_total = loss_base + mse_vb * coeff_vb + mse_wb * coeff_wb
        group_mse = torch.cat([base_mse, mse_vb.unsqueeze(0), mse_wb.unsqueeze(0)])
        return loss_total, group_mse


def build_native_5d_stack(
    cfg: dict[str, Any],
    *,
    sim_ctx_dim: int = 4,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Construct complete random-scratch SM-Native-5D-B0 stack from config dict."""
    flags = cfg.get("pure_policy_flags", {})
    if flags.get("init_mode") != "random_scratch" or flags.get("init_checkpoint") is not None:
        raise ValueError("SM-Native-5D-B0 requires random_scratch with null init_checkpoint")
    if flags.get("enable_wheel_lock_fsm") or flags.get("enable_fz_load_head"):
        raise ValueError("SM-Native-5D-B0 forbids wheel-lock FSM and Fz load head")

    amp_dtype: AmpDtypeName = cfg.get("precision", {}).get("amp_dtype", "float32")
    min_std_floor = float(cfg.get("normalization", {}).get("min_std_floor", 0.05))
    history_length = int(cfg.get("interface", {}).get("history_length", 1))
    num_actions = 16

    rep = build_native_5d_representation(num_joints=num_actions, device=device, dtype=dtype)
    action_scale = torch.tensor(W0_ACTION_SCALE_SM, device=device, dtype=dtype)
    action_offset = torch.tensor(W0_ACTION_OFFSET_SM, device=device, dtype=dtype)
    action_limits = sm_raw_action_limits_16(device=device, dtype=dtype)
    soft_limits = torch.tensor(
        ((-0.7854, 0.7854), (-1.8326, 3.4034), (-2.72, -0.85), (-1.0e6, 1.0e6)) * 4,
        device=device,
        dtype=dtype,
    )

    dyn_hidden = tuple(int(h) for h in cfg["model"]["dynamics_hidden_dims"])
    dynamics = Native5DDynamics(
        rep,
        num_actions,
        sim_ctx_dim,
        action_scale,
        action_offset,
        hidden_dims=dyn_hidden,
        amp_dtype=amp_dtype,
        min_std_floor=min_std_floor,
    ).to(device=device, dtype=dtype)

    cmd_spec = cfg["commands"]
    task_specs = resolve_loco_task_specs(
        {
            "lin_vel_x": tuple(cmd_spec["lin_vel_x"]),
            "lin_vel_y": tuple(cmd_spec["lin_vel_y"]),
            "ang_vel_z": tuple(cmd_spec["ang_vel_z"]),
            "target_height": tuple(cmd_spec["target_height"]),
            "target_pitch": tuple(cmd_spec["target_pitch"]),
        }
    )
    actor_hidden = tuple(int(h) for h in cfg["model"]["actor_hidden_dims"])
    critic_hidden = tuple(int(h) for h in cfg["model"]["critic_hidden_dims"])
    latent_dim = int(cfg["model"].get("latent_dim", 32))

    actor = Native5DMultiEncoderAE(
        obs_dim=rep.proprio_obs_dim(num_actions),
        action_dim=num_actions,
        task_specs=task_specs,
        slot_mix={"velocity": 1.0},
        latent_dim=latent_dim,
        hidden_dims=actor_hidden,
        latent_bc_weight=0.0,
        history_length=history_length,
        min_std_floor=min_std_floor,
    ).to(device=device, dtype=dtype)

    critic_in = rep.rep_state_dim + 5 + sim_ctx_dim
    critic = build_mlp(critic_in, critic_hidden, output_dim=1).to(device=device, dtype=dtype)

    rew_cfg_raw = cfg.get("rewards", {})
    reward_cfg = Native5DRewardCfg.from_dict(rew_cfg_raw, command_already_gated=True)

    wm_env = Native5DWorldModelEnv(
        dynamics=dynamics,
        representation=rep,
        history_length=history_length,
        termination_softness=float(cfg.get("termination_softness", 0.05)),
        reward_cfg=reward_cfg,
        soft_joint_pos_limits_isaac=soft_limits,
        action_limits=action_limits,
        step_dt=STEP_DT,
    )

    wm_cfg = WorldModelLearnerCfg(
        lr=float(cfg["wm"]["lr"]),
        num_batches=int(cfg["wm"]["num_batches"]),
        batch_size=int(cfg["wm"]["batch_size"]),
        horizon=int(cfg["wm"]["horizon"]),
    )
    wmv1_enabled = bool(cfg["wm"].get("wmv1_add_vb_wb_loss", False))
    if wmv1_enabled:
        wm_learner: WorldModelLearner = Native5DWorldModelLearner(
            dynamics,
            rep,
            wm_cfg,
            device=device,
            nominal_error_root_lin_vel=float(cfg["wm"].get("nominal_error_root_lin_vel", 0.15)),
            nominal_error_root_ang_vel=float(cfg["wm"].get("nominal_error_root_ang_vel", 0.25)),
        )
    else:
        wm_learner = WorldModelLearner(dynamics, rep, wm_cfg, device=device)
    if device == "cpu":
        # Avoid torch.compile inductor overhead/fragility during CPU unit tests & mocks.
        wm_learner._compiled_rollout = wm_learner._rollout
        wm_learner._compiled_compute_losses = wm_learner._compute_losses
        wm_learner._compiled_represent = rep.represent

    pol_cfg = ActorCriticPolicyLearnerCfg(
        lr=float(cfg["policy"]["lr"]),
        num_batches=int(cfg["policy"]["num_batches"]),
        batch_size=int(cfg["policy"]["batch_size"]),
        horizon=int(cfg["policy"]["horizon"]),
        gamma=float(cfg["policy"]["gamma"]),
        lam=float(cfg["policy"]["lam"]),
        survival_masking=bool(cfg["policy"].get("survival_masking", True)),
        beta2=float(cfg["policy"].get("beta2", 0.95)),
        grad_clip_value=float(cfg["policy"].get("grad_clip_value", 0.0)),
    )
    policy_learner = Native5DActorCriticLearner(
        actor, critic, wm_env, pol_cfg, device=device, amp_dtype=amp_dtype
    )

    buffer_schema = {
        "state": FieldSpec(rep.full_state_dim),
        "action": FieldSpec(num_actions),
        "prev_action": FieldSpec(num_actions),
        "command": FieldSpec(5),
        "terminated": FieldSpec(dtype=torch.bool),
        "truncated": FieldSpec(dtype=torch.bool),
        "sim_ctx": FieldSpec(sim_ctx_dim),
    }
    if history_length > 1:
        buffer_schema["actor_obs"] = FieldSpec(rep.proprio_obs_dim(num_actions))

    ni_cfg = NumericalIntegrityConfig.from_dict(cfg.get("numerical_integrity"))

    return {
        "representation": rep,
        "dynamics": dynamics,
        "actor": actor,
        "critic": critic,
        "wm_env": wm_env,
        "wm_learner": wm_learner,
        "policy_learner": policy_learner,
        "buffer_schema": buffer_schema,
        "action_limits": action_limits,
        "reward_cfg": reward_cfg,
        "ni_cfg": ni_cfg,
        "amp_dtype": amp_dtype,
    }
