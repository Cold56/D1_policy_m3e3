"""D1 physics WM learner, high-force filter fairness guard, and isolated M3E stack builder.

Strict separation:
- `wmv1_add_vb_wb_loss=False` -> M3E-DynaMimic-Vanilla (exact official loss: state/44 + contact + 1e-3*res)
- `wmv1_add_vb_wb_loss=True`  -> M3E-DynaMimic+WMV1 ablation (exact additive v_b/w_b over /44.0, 0% dilution)
- `fair_comparison_mode=True` -> strictly forbids `phys_max_contact_force_bw > 0.0` (never drops >320 N slams!)
- `d_vio_in_training=False`   -> strictly asserted (fail-closed)
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import mujoco
import torch
from tensordict import TensorDict

from scripts.d1_loco.pure_5d_p0.numerical_integrity import NumericalIntegrityConfig
from scripts.d1_loco.sm_native_5d.interface import (
    STEP_DT,
    Native5DDeployContract,
    W0_ACTION_OFFSET_SM,
    W0_ACTION_SCALE_SM,
    sm_raw_action_limits_16,
)
from scripts.d1_loco.sm_native_5d.native_core import (
    Native5DActorCriticLearner,
    Native5DMultiEncoderAE,
    Native5DWorldModelEnv,
    build_native_5d_representation,
)
from scripts.d1_loco.sm_native_5d.rewards import Native5DRewardCfg
from supermimic.learners.learner_utils import CapturedUpdate, _optimize_step, graph_state
from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import build_mlp
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic_d1.tasks.task_spec import resolve_loco_task_specs

from ._official_loader import load_official_phys_modules
from .d1_dynamics import build_d1_w0_cpu_mjmodel
from .d1_phys_model import (
    D1_CONTACT_BODIES,
    D1_CONTACT_DIM,
    D1_CONTACT_GROUPS,
    D1_CONTACT_GROUP_DIM,
    D1_NUM_J,
    D1_SIM_CTX_DIM,
    D1_TORQUE_ARM_WHEEL,
    D1PhysDynamics,
)

_OFF = load_official_phys_modules()
AtomicOptimizerGroup = _OFF["atomic_optimizer"].AtomicOptimizerGroup


class D1PhysReplayBuffer(ReplayBuffer):
    """ReplayBuffer with high-force fairness guard and passive >320 N / BW telemetry."""

    def __init__(
        self,
        schema: dict[str, FieldSpec],
        buffer_size: int,
        num_envs: int,
        device: str = "cpu",
        *,
        robot_weight_n: float,
        phys_max_contact_force_bw: float = 0.0,
        fair_comparison_mode: bool = True,
    ) -> None:
        if "contact" not in schema or schema["contact"].dim != D1_CONTACT_DIM:
            raise ValueError(f"D1PhysReplayBuffer requires 'contact' field with dim={D1_CONTACT_DIM}")
        mult = float(phys_max_contact_force_bw)
        if not (mult >= 0.0) or not torch.isfinite(torch.tensor(mult)):
            raise ValueError(f"phys_max_contact_force_bw must be finite and >= 0, got {phys_max_contact_force_bw}")
        if fair_comparison_mode and mult > 0.0:
            raise ValueError(
                f"FAIRNESS_VIOLATION: phys_max_contact_force_bw={mult} > 0.0 is strictly forbidden "
                "in fair comparison mode because it silently drops >320 N slam windows!"
            )
        super().__init__(schema=schema, buffer_size=buffer_size, num_envs=num_envs, device=device)
        self.robot_weight_n = float(robot_weight_n)
        self.phys_max_contact_force_bw = mult
        self.fair_comparison_mode = bool(fair_comparison_mode)
        self.contact_force_limit_n: float | None = (mult * self.robot_weight_n) if mult > 0.0 else None
        self._invalid_contact = (
            torch.zeros((num_envs, buffer_size), dtype=torch.bool, device=device)
            if self.contact_force_limit_n is not None
            else None
        )
        # Passive high-force telemetry counters (never alter sampling when filter is disabled).
        # gt_320n_env_steps measures PER-WHEEL force (FL/FR/RL/RR, excluding whole-robot subtree sum),
        # matching D1's single-wheel 320 N gate; all-group counters match official replay_buffer.py:60.
        self.telemetry: dict[str, int] = {
            "inserted_env_steps": 0,
            "gt_320n_env_steps": 0,
            "gt_320n_all_group_env_steps": 0,
            "gt_1bw_env_steps": 0,
            "gt_1bw_wheel_env_steps": 0,
            "gt_2bw_env_steps": 0,
            "gt_3bw_env_steps": 0,
            "nonfinite_contact_env_steps": 0,
            "filtered_out_env_steps": 0,
        }

    def insert(self, td: TensorDict) -> None:
        if td.batch_size != torch.Size([self.num_envs]):
            raise ValueError(f"insert expects batch_size=[{self.num_envs}], got {list(td.batch_size)}")
        if set(td.keys()) != set(self._storage.keys()):
            raise ValueError("schema mismatch")
        # Extract per-substep, per-group 3D forces: (E, 4, 5, 3)
        n_groups = len(D1_CONTACT_GROUPS)
        n_wheels = len(D1_CONTACT_BODIES)
        force = td["contact"].unflatten(-1, (-1, D1_CONTACT_GROUP_DIM))[..., 1:4]
        mag = torch.linalg.vector_norm(force, dim=-1)
        nonfin = (~torch.isfinite(mag)).any(dim=-1)
        safe_mag = torch.where(torch.isfinite(mag), mag, torch.zeros_like(mag))
        max_mag = safe_mag.max(dim=-1).values
        wheel_max_mag = safe_mag.unflatten(-1, (-1, n_groups))[..., :n_wheels].flatten(-2).max(dim=-1).values
        bw = self.robot_weight_n
        self.telemetry["inserted_env_steps"] += self.num_envs
        self.telemetry["nonfinite_contact_env_steps"] += int(nonfin.sum().item())
        self.telemetry["gt_320n_env_steps"] += int((wheel_max_mag > 320.0).sum().item())
        self.telemetry["gt_320n_all_group_env_steps"] += int((max_mag > 320.0).sum().item())
        self.telemetry["gt_1bw_env_steps"] += int((max_mag > 1.0 * bw).sum().item())
        self.telemetry["gt_1bw_wheel_env_steps"] += int((wheel_max_mag > 1.0 * bw).sum().item())
        self.telemetry["gt_2bw_env_steps"] += int((max_mag > 2.0 * bw).sum().item())
        self.telemetry["gt_3bw_env_steps"] += int((max_mag > 3.0 * bw).sum().item())
        if self._invalid_contact is not None and self.contact_force_limit_n is not None:
            invalid = nonfin | (max_mag > self.contact_force_limit_n)
            self._invalid_contact[:, self._step] = invalid
            self.telemetry["filtered_out_env_steps"] += int(invalid.sum().item())
        self._storage[:, self._step] = td
        self._step = (self._step + 1) % self.buffer_size
        self.num_transitions = min(self.buffer_size, self.num_transitions + 1)

    def sample_with_indices(
        self, sequence_length: int, batch_size: int
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, int]]:
        """Sample contiguous H-length windows and return (td, env_idx, start_step, window_stats).

        Read-only diagnostic sibling of `sample()`; uses the exact same validity mask.
        """
        L, B, E, T = sequence_length, batch_size, self.num_envs, self.buffer_size
        dev, n = self.device, self.num_transitions
        if L > T:
            raise ValueError(f"sequence_length {L} exceeds buffer_size {T}")
        base = self._step if n == T else 0
        ages = torch.arange(T, device=dev)
        term = self._storage["terminated"]
        trunc = self._storage["truncated"]
        blocked = term | trunc
        if self._invalid_contact is not None:
            blocked = blocked | self._invalid_contact
        ended = blocked[:, (base + ages) % T].long()
        c = torch.cat([ended.new_zeros(E, 1), ended.cumsum(1), ended.new_zeros(E, L - 1)], dim=1)
        valid = (c[:, L - 1 : L - 1 + T] == c[:, :T]) & (ages + L - 1 < n)
        csum = valid.cumsum(dim=1, dtype=torch.long)
        total = csum[:, -1]
        if not (total > 0).any():
            raise RuntimeError(f"no valid sequences L={L} n={n}")
        env_idx = torch.multinomial((total > 0).float(), B, replacement=True)
        u = (torch.rand(B, device=dev) * total[env_idx].float()).long()
        age_start = torch.searchsorted(csum[env_idx], u[:, None], right=True).squeeze(-1)
        storage_idx = (base + age_start[:, None] + torch.arange(L, device=dev)) % T
        window_stats = {
            "total_valid_windows": int(total.sum().item()),
            "envs_with_valid_window": int((total > 0).sum().item()),
            "terminated_steps": int(term.sum().item()),
            "truncated_steps": int(trunc.sum().item()),
            "buffer_transitions": int(n),
        }
        return self._storage[env_idx[:, None], storage_idx], env_idx, storage_idx[:, 0], window_stats

    def sample(self, sequence_length: int, batch_size: int) -> TensorDict:
        if self._invalid_contact is None:
            return super().sample(sequence_length, batch_size)
        td, _, _, _ = self.sample_with_indices(sequence_length, batch_size)
        return td


class D1PhysWorldModelLearner(WorldModelLearner):
    """D1 DynaMimic WM learner with strict Vanilla vs +WM-V1 additive separation."""

    def __init__(
        self,
        dynamics: D1PhysDynamics,
        representation: Any,
        cfg: WorldModelLearnerCfg,
        device: str = "cpu",
        *,
        contact_weight: float = 1.0,
        res_weight: float = 1e-3,
        wmv1_add_vb_wb_loss: bool = False,
        nominal_error_root_lin_vel: float = 0.15,
        nominal_error_root_ang_vel: float = 0.25,
        use_atomic_optimizer: bool = True,
        enable_cuda_graph: bool = True,
    ) -> None:
        super().__init__(dynamics, representation, cfg, device=device)
        self.contact_weight = float(contact_weight)
        self.res_weight = float(res_weight)
        self.wmv1_add_vb_wb_loss = bool(wmv1_add_vb_wb_loss)
        self.base_total_width = 44.0  # root_pos(3) + root_ori(9) + joint_pos(16) + joint_vel(16)
        self.w_vb = (
            (0.0 if nominal_error_root_lin_vel <= 0.0 else 1.0 / (float(nominal_error_root_lin_vel) ** 2))
            if self.wmv1_add_vb_wb_loss
            else 0.0
        )
        self.w_wb = (
            (0.0 if nominal_error_root_ang_vel <= 0.0 else 1.0 / (float(nominal_error_root_ang_vel) ** 2))
            if self.wmv1_add_vb_wb_loss
            else 0.0
        )
        if self.wmv1_add_vb_wb_loss:
            self.loss_group_weights = {
                **self.loss_group_weights,
                "root_lin_vel": self.w_vb,
                "root_ang_vel": self.w_wb,
            }
        self.use_atomic_optimizer = bool(use_atomic_optimizer)
        self.enable_cuda_graph = bool(enable_cuda_graph)
        self.atomic = AtomicOptimizerGroup(self.optimizers, self._all_params) if self.use_atomic_optimizer else None
        # Re-bind CapturedUpdate AFTER AtomicOptimizerGroup creation so CUDA Graph tracks
        # ALL model parameters, D1RunningNorm buffers, optimizer states, and atomic snapshots/counters.
        self._captured_update = CapturedUpdate(
            self._update_from,
            lambda: graph_state([dynamics, representation], self.optimizers)
            + (self.atomic.graph_tensors() if self.atomic is not None else []),
        )
        # Re-bind CPU path directly (no inductor overhead in CPU unit tests)
        if torch.device(device).type == "cpu":
            self._compiled_rollout = self._rollout
            self._compiled_compute_losses = self._compute_losses
            self._compiled_represent = self.representation.represent
        else:
            self._compiled_rollout = torch.compile(self._rollout)
            self._compiled_compute_losses = torch.compile(self._compute_losses)

    def cuda_graph_diagnostics(self) -> dict[str, Any]:
        """Inspect CUDA Graph capture status and tracked tensor identity (0 sync)."""
        cu = self._captured_update
        tracked = cu._state()
        return {
            "enable_cuda_graph": self.enable_cuda_graph,
            "captured": cu._graph is not None,
            "warmup_remaining": int(cu._warmup),
            "tracked_tensor_count": len(tracked),
            "atomic_enabled": self.atomic is not None,
            "atomic_tensor_count": len(self.atomic.graph_tensors()) if self.atomic is not None else 0,
            "tracked_data_ptrs_sha": hash(tuple(t.data_ptr() for t in tracked)),
        }

    def refresh_atomic_after_load(self) -> None:
        if self.atomic is not None:
            self.atomic.refresh_after_load()

    def update_normalization(self, states: torch.Tensor, actions_sm: torch.Tensor, sim_ctx: torch.Tensor) -> torch.Tensor:
        return self.dynamics.update_normalization(states, actions_sm, sim_ctx)

    def update(self, data: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
        self.dynamics.train()
        for p in self._all_params:
            p.requires_grad_(True)
        batches = torch.stack([td.select("state", "action", "sim_ctx", "contact") for td in data])
        if not self.enable_cuda_graph:
            return self._update_from(batches)
        return self._captured_update(batches)

    def _rollout(
        self,
        init_rep_state: torch.Tensor,
        actions_sm: torch.Tensor,
        init_aux: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        rep, aux = init_rep_state, init_aux
        reps, poses, wrenches, residuals, origins = [], [], [], [], []
        for step in range(actions_sm.shape[1] - 1):
            aux, rep, info = self.dynamics.forward_with_aux(rep, actions_sm[:, step], aux, sim_ctx)
            reps.append(rep)
            poses.append(aux)
            wrenches.append(info["wrench_w"])
            residuals.append(info["res"])
            origins.append(info["foot_origin"])
        return tuple(torch.stack(v, dim=1) for v in (reps, poses, wrenches, residuals, origins))

    def _compute_losses(
        self,
        pred_rep_states: torch.Tensor,
        pred_aux_states: torch.Tensor,
        gt_rep_states: torch.Tensor,
        gt_aux_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pred_blocks = self.representation.loss_blocks(pred_rep_states, pred_aux_states)
        gt_blocks = self.representation.loss_blocks(gt_rep_states, gt_aux_states)
        sq_errs = {nm: (pred_blocks[nm] - gt_blocks[nm]) ** 2 for nm in pred_blocks}
        base_mse = torch.stack([sq.mean() for sq in sq_errs.values()])
        widths = torch.stack([base_mse.new_full((), sq.shape[-1]) for sq in sq_errs.values()])
        weights = torch.stack([base_mse.new_full((), self.loss_group_weights[nm]) for nm in sq_errs])
        loss_base = (base_mse * weights * widths).sum() / widths.sum()
        if not self.wmv1_add_vb_wb_loss:
            return loss_base, base_mse
        mse_vb = ((pred_rep_states[..., 4:7] - gt_rep_states[..., 4:7]) ** 2).mean()
        mse_wb = ((pred_rep_states[..., 7:10] - gt_rep_states[..., 7:10]) ** 2).mean()
        loss_total = (
            loss_base
            + mse_vb * base_mse.new_full((), self.w_vb * 3.0 / self.base_total_width)
            + mse_wb * base_mse.new_full((), self.w_wb * 3.0 / self.base_total_width)
        )
        return loss_total, torch.cat([base_mse, mse_vb.unsqueeze(0), mse_wb.unsqueeze(0)])

    def _update_from(self, batches: TensorDict) -> dict[str, torch.Tensor]:
        stats = []
        diag_stats = []
        for td in batches.unbind(0):
            states, actions = td["state"], td["action"]
            truth = self._compiled_represent(states)
            aux_truth = self.representation.extract_aux_state(states)
            pred, poses, wrench, residual, origins = self._compiled_rollout(
                truth[:, 0], actions, aux_truth[:, 0], td["sim_ctx"][:, 0]
            )
            state_loss, group_mse = self._compiled_compute_losses(pred, poses, truth[:, 1:], aux_truth[:, 1:])
            contacts = []
            for step in range(actions.shape[1] - 1):
                info = {"wrench_w": wrench[:, step], "res": residual[:, step], "foot_origin": origins[:, step]}
                contacts.append(self.dynamics.contact_loss(info, td["contact"][:, step]))
            contact_loss = torch.stack(contacts).mean()
            residual_loss = (residual / self.dynamics.res_scale).square().mean()
            loss = state_loss + self.contact_weight * contact_loss + self.res_weight * residual_loss
            if self.atomic is not None:
                step_res = self.atomic.step(loss, max_norm=1.0)
                gn_t = step_res["grad_norm"].detach()
                rf_t = step_res["raw_finite"].detach().to(dtype=loss.dtype)
            else:
                _optimize_step(self.optimizers, loss, self._all_params, max_norm=1.0)
                gn_t = loss.new_zeros(())
                rf_t = torch.isfinite(loss.detach()).all().to(dtype=loss.dtype)
            extra = torch.stack((contact_loss, residual_loss, loss))
            stats.append(torch.cat((state_loss.unsqueeze(0), group_mse, extra)).detach())
            res_base_rms = residual[..., :6].square().mean().sqrt()
            res_joint_rms = residual[..., 6:].square().mean().sqrt()
            fz_pred_bw = (wrench[..., 2] / self.dynamics.mg).mean()
            diag_stats.append(torch.stack((res_base_rms, res_joint_rms, fz_pred_bw, gn_t, rf_t)).detach())

        names = ("state", *self.loss_group_weights, "contact", "residual", "total")
        out = {f"Loss/{nm}": val for nm, val in zip(names, torch.stack(stats).mean(0), strict=True)}
        d_stack = torch.stack(diag_stats)
        d_mean = d_stack.mean(0)
        out["Diag/res_base_rms"] = d_mean[0]
        out["Diag/res_joint_rms"] = d_mean[1]
        out["Diag/fz_pred_mean_bw"] = d_mean[2]
        out["Diag/grad_norm"] = d_stack[:, 3].max()
        out["Diag/raw_finite"] = d_stack[:, 4].min()
        if self.atomic is not None:
            out.update(self.atomic.counters("wm"))
        return out


def build_m3e_stack(
    cfg: dict[str, Any],
    *,
    mj_model: mujoco.MjModel | None = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    fair_comparison_mode: bool = True,
) -> dict[str, Any]:
    """Build isolated D1 DynaMimic stack reusing frozen Native-5D Actor/Critic/Reward untouched."""
    flags = cfg.get("pure_policy_flags", {})
    if flags.get("init_mode") != "random_scratch" or flags.get("init_checkpoint") is not None:
        raise ValueError("M3E requires random_scratch with null init_checkpoint")
    if flags.get("d_vio_in_training", False):
        raise ValueError("FAIRNESS_VIOLATION: auxiliary stationkeeping module is strictly excluded from M3E training")
    if flags.get("enable_wheel_lock_fsm") or flags.get("enable_fz_load_head"):
        raise ValueError("M3E forbids wheel-lock FSM and Fz load head")
    if flags.get("m4_innovations_enabled", False):
        raise ValueError("M3E-0 forbids M4 candidate innovations")

    iface = cfg["interface"]
    Native5DDeployContract(
        actor_proprio_dim=int(iface["actor_proprio_dim"]),
        cmd_dim=int(iface["cmd_dim"]),
        total_actor_input_dim=int(iface["total_actor_input_dim"]),
        action_dim=int(iface["action_dim"]),
        history_length=int(iface["history_length"]),
        actual_height_in_actor=bool(iface["actual_height_in_actor"]),
        privileged_fz_in_actor=bool(iface["privileged_fz_in_actor"]),
        wm_latent_in_actor=bool(iface["wm_latent_in_actor"]),
        ctrl_summary_10_in_actor=bool(iface["ctrl_summary_10_in_actor"]),
        enable_wheel_lock_fsm=bool(iface["enable_wheel_lock_fsm"]),
    ).validate()

    wm_cfg_d = cfg["wm"]
    max_bw = float(wm_cfg_d.get("phys_max_contact_force_bw", 0.0))
    if fair_comparison_mode and max_bw > 0.0:
        raise ValueError(f"FAIRNESS_VIOLATION: phys_max_contact_force_bw={max_bw} must be 0.0 in fair mode")

    model = build_d1_w0_cpu_mjmodel() if mj_model is None else mj_model
    rep = build_native_5d_representation(num_joints=D1_NUM_J, device=device, dtype=dtype)
    action_limits = sm_raw_action_limits_16(device=device, dtype=dtype)
    soft_limits = torch.tensor(
        ((-0.7854, 0.7854), (-1.8326, 3.4034), (-2.72, -0.85), (-1.0e6, 1.0e6)) * 4,
        device=device,
        dtype=dtype,
    )

    dynamics = D1PhysDynamics(
        rep,
        model,
        hidden_dims=tuple(int(h) for h in cfg["model"]["dynamics_hidden_dims"]),
        res_scale=float(wm_cfg_d.get("res_scale", 5.0)),
        model_substeps=int(wm_cfg_d.get("model_substeps", 2)),
        refresh_every=int(wm_cfg_d.get("refresh_every", 4)),
        factor_once=bool(wm_cfg_d.get("factor_once", True)),
        torque_arm_wheel=tuple(float(v) for v in wm_cfg_d.get("torque_arm_wheel_m", D1_TORQUE_ARM_WHEEL)),
        use_bf16_reverse_linear=bool(wm_cfg_d.get("use_bf16_reverse_linear", False)),
        cached_spd_backward=bool(wm_cfg_d.get("cached_spd_backward", True)),
        dtype=dtype,
        device=device,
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
    min_std_floor = float(cfg.get("normalization", {}).get("min_std_floor", 0.05))
    actor = Native5DMultiEncoderAE(
        obs_dim=rep.proprio_obs_dim(D1_NUM_J),
        action_dim=D1_NUM_J,
        task_specs=task_specs,
        slot_mix={"velocity": 1.0},
        latent_dim=int(cfg["model"].get("latent_dim", 32)),
        hidden_dims=tuple(int(h) for h in cfg["model"]["actor_hidden_dims"]),
        latent_bc_weight=0.0,
        history_length=int(iface["history_length"]),
        min_std_floor=min_std_floor,
    ).to(device=device, dtype=dtype)
    critic = build_mlp(rep.rep_state_dim + 5 + D1_SIM_CTX_DIM, tuple(int(h) for h in cfg["model"]["critic_hidden_dims"]), output_dim=1).to(
        device=device, dtype=dtype
    )

    reward_cfg = Native5DRewardCfg.from_dict(cfg.get("rewards", {}), command_already_gated=True)
    wm_env = Native5DWorldModelEnv(
        dynamics=dynamics,
        representation=rep,
        history_length=int(iface["history_length"]),
        termination_softness=float(cfg.get("termination_softness", 0.05)),
        reward_cfg=reward_cfg,
        soft_joint_pos_limits_isaac=soft_limits,
        action_limits=action_limits,
        step_dt=STEP_DT,
    )

    wm_cfg = WorldModelLearnerCfg(
        lr=float(wm_cfg_d["lr"]),
        num_batches=int(wm_cfg_d["num_batches"]),
        batch_size=int(wm_cfg_d["batch_size"]),
        horizon=int(wm_cfg_d["horizon"]),
    )
    wm_learner = D1PhysWorldModelLearner(
        dynamics,
        rep,
        wm_cfg,
        device=device,
        contact_weight=float(wm_cfg_d.get("contact_weight", 1.0)),
        res_weight=float(wm_cfg_d.get("res_weight", 1e-3)),
        wmv1_add_vb_wb_loss=bool(wm_cfg_d.get("wmv1_add_vb_wb_loss", False)),
        nominal_error_root_lin_vel=float(wm_cfg_d.get("nominal_error_root_lin_vel", 0.15)),
        nominal_error_root_ang_vel=float(wm_cfg_d.get("nominal_error_root_ang_vel", 0.25)),
        use_atomic_optimizer=bool(wm_cfg_d.get("use_atomic_optimizer", True)),
        enable_cuda_graph=bool(wm_cfg_d.get("enable_cuda_graph", True)),
    )

    pol_cfg = ActorCriticPolicyLearnerCfg(
        lr=float(cfg["policy"]["lr"]),
        num_batches=int(cfg["policy"]["num_batches"]),
        batch_size=int(cfg["policy"]["batch_size"]),
        horizon=int(cfg["policy"]["horizon"]),
        gamma=float(cfg["policy"]["gamma"]),
        lam=float(cfg["policy"]["lam"]),
        survival_masking=bool(cfg["policy"].get("survival_masking", True)),
        beta2=float(cfg["policy"].get("beta2", 0.95)),
        grad_clip_value=float(cfg["policy"].get("grad_clip_value", 0.1)),
    )
    # Force FP32 on policy rollout over physics WM when precision.amp_dtype == 'float32'.
    pol_amp = cfg.get("precision", {}).get("actor_amp_dtype", "float32")
    policy_learner = Native5DActorCriticLearner(actor, critic, wm_env, pol_cfg, device=device, amp_dtype=pol_amp)

    buffer_schema = {
        "state": FieldSpec(rep.full_state_dim),
        "action": FieldSpec(D1_NUM_J),
        "prev_action": FieldSpec(D1_NUM_J),
        "command": FieldSpec(5),
        "terminated": FieldSpec(dtype=torch.bool),
        "truncated": FieldSpec(dtype=torch.bool),
        "sim_ctx": FieldSpec(D1_SIM_CTX_DIM),
        "contact": FieldSpec(D1_CONTACT_DIM),
    }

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
        "ni_cfg": NumericalIntegrityConfig.from_dict(cfg.get("numerical_integrity")),
        "robot_weight_n": float(dynamics.mg.item()),
    }
