"""D1 physics-informed world model adapted from official DynaMimic `PhysDynamics`.

Classification (§24.2 / M3E-0 strict boundary):
- OFFICIAL ALGORITHM (verbatim reused/mirrored): heading-frame link features, Eq.(3) softplus
  unilateral + smooth tanh friction cone + moment bounds, zero-initialized 3x1024 LayerNorm+SiLU
  MLP head, 2x10ms semi-implicit Euler with refresh_every=4 & cached FP32/FP64 Cholesky implicit
  backward, NV residual force (res_scale=5.0), Eq.(7) world-frame contact wrench loss.
- NECESSARY D1 PLATFORM PORTING (minimal): D1 topology (rep42/full45/action16, 4 wheel links,
  NV=22), SM->ISAAC joint permutation, 4D sim_ctx (foot_friction + base_com; no encoder_bias),
  cylinder-wheel torque arm derived from geom (R=0.087m, W=0.02m), strict FP32/FP64 physics guard,
  D1RunningNorm with zero-slot pinning & non-finite skip telemetry.
- CANDIDATE M4 INNOVATION: NONE (no contact-patch slip velocity feature, no 3D-force-at-point
  wrench rewrite, no wheel-spin no-slip constraint, no landing-impact penalty).
"""
from __future__ import annotations

from typing import Any

import mujoco
import torch
from torch import nn
import torch.nn.functional as F

from scripts.d1_loco.sm_native_5d.interface import (
    REP_STATE_WHEEL_POS_ZERO_INDICES,
    W0_ACTION_OFFSET_SM,
    W0_ACTION_SCALE_SM,
    W0_WHEEL_RADIUS_M,
    map_sm_to_isaac_16,
)

from ._official_loader import load_official_phys_modules
from .d1_dynamics import D1_JOINT_NAMES, D1_NUM_J, D1_NV, D1Dynamics

_OFF = load_official_phys_modules()
_fixed_spd_solve = _OFF["fixed_spd"].fixed_spd_solve
_physical_matmul = _OFF["matrix_ops"].physical_matmul
_BF16ReverseLinear = _OFF["neural_linear"].BF16ReverseLinear
_quat_to_mat = _OFF["rotations"].quat_to_mat
_mat_to_quat = _OFF["rotations"].mat_to_quat
_mat_to_6d = _OFF["rotations"].mat_to_6d
_yaw_mat = _OFF["rotations"].yaw_mat
_so3_exp = _OFF["rotations"].so3_exp

D1_SUBSTEPS = 4
D1_CONTROL_DT = 0.02
D1_WHEEL_RADIUS_M = W0_WHEEL_RADIUS_M  # 0.087 m
D1_WHEEL_HALF_WIDTH_M = 0.02  # from d1_w0_robot.xml cylinder size="0.087 0.02"

D1_CONTACT_BODIES: tuple[str, ...] = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
D1_CONTACT_GROUPS: tuple[str, ...] = D1_CONTACT_BODIES + ("robot",)
D1_CONTACT_GROUP_DIM = 13  # found(1), force(3), torque(3), pos(3), origin(3)
D1_CONTACT_DIM = D1_SUBSTEPS * len(D1_CONTACT_GROUPS) * D1_CONTACT_GROUP_DIM  # 260
D1_FOOT_FEAT = 7  # height(1), rel_pos_h(3), lin_vel_h(3)
D1_WRENCH = 6  # [Fx, Fy, Fz, nx, ny, nz] in heading frame
D1_INV_DIM = 1 + 6 + 3 + 3 + D1_NUM_J + D1_NUM_J  # 45
D1_SIM_CTX_DIM = 4  # [foot_friction(1), base_com(3)]

# Cylinder wheel moment arm upper bound around wheel center:
# R + W = 0.087 + 0.02 = 0.107 -> 0.11 m for x/y tilted rim contact; W = 0.02 m for z.
D1_TORQUE_ARM_WHEEL: tuple[float, float, float] = (0.11, 0.11, 0.02)
# Reference point-contact / upright-wheel arm (for diagnostic comparison in M3E-0 only).
D1_TORQUE_ARM_WHEEL_UPRIGHT: tuple[float, float, float] = (D1_WHEEL_RADIUS_M, D1_WHEEL_RADIUS_M, 0.0)


def invariant_features_d1(
    S: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
) -> torch.Tensor:
    """Official heading-invariant state features for D1 (45D)."""
    p, R, v, w, q, qd = S
    H = _yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            _mat_to_6d(_physical_matmul(H.transpose(-1, -2), R)),
            _physical_matmul(Rt, v.unsqueeze(-1)).squeeze(-1),
            _physical_matmul(Rt, w.unsqueeze(-1)).squeeze(-1),
            q,
            qd,
        ),
        dim=-1,
    )


class D1RunningNorm(nn.Module):
    """Official DynaMimic `RunningNorm` with zero-variance wheel-slot pinning & skip telemetry."""

    def __init__(
        self,
        dim: int,
        max_count: float = 2e8,
        eps: float = 1e-2,
        frozen_zero_dims: tuple[int, ...] = (),
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.register_buffer("nonfinite_skips", torch.zeros((), dtype=torch.long))
        self.frozen_zero_dims = tuple(int(i) for i in frozen_zero_dims)
        mask = torch.zeros((self.dim,), dtype=torch.bool)
        for idx in self.frozen_zero_dims:
            if not (0 <= idx < self.dim):
                raise ValueError(f"frozen_zero_dim {idx} out of bounds for dim={self.dim}")
            mask[idx] = True
        self.register_buffer("_frozen_mask", mask, persistent=False)
        self._has_frozen = len(self.frozen_zero_dims) > 0
        self.max_count = float(max_count)
        self.eps = float(eps)

    @torch.no_grad()
    def update(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x.reshape(-1, self.dim).to(dtype=torch.float32)
        valid = torch.isfinite(x).all(-1)
        if mask is not None:
            valid = valid & mask.reshape(-1).bool()
        safe = torch.where(valid[:, None], x, torch.zeros_like(x))
        frozen = self.count >= self.max_count
        n = valid.float().sum()
        m = safe.sum(0) / n.clamp(min=1)
        centered = torch.where(valid[:, None], safe - m, torch.zeros_like(safe))
        v = centered.square().sum(0) / n.clamp(min=1)
        tot = self.count + n
        delta = m - self.mean.float()
        denom = tot.clamp(min=1)
        mean = self.mean.float() + delta * n / denom
        var = (self.var.float() * self.count + v * n + delta**2 * self.count * n / denom) / denom
        finite = torch.isfinite(mean).all() & torch.isfinite(var).all() & (var >= 0).all()
        commit = (~frozen) & (n > 0) & finite
        self.mean.copy_(torch.where(commit, mean, self.mean.float()).to(self.mean.dtype))
        self.var.copy_(torch.where(commit, var, self.var.float()).to(self.var.dtype))
        self.count.copy_(torch.where(commit, tot, self.count))
        if self._has_frozen:
            self.mean.masked_fill_(self._frozen_mask, 0.0)
            self.var.masked_fill_(self._frozen_mask, 1.0)
        skipped = (~frozen) & (n > 0) & (~finite)
        # Sync-free in-place counter update (CUDA-graph & zero host-sync safe).
        self.nonfinite_skips.add_(skipped.to(torch.long))
        return skipped

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = self.mean.to(device=x.device, dtype=x.dtype)
        var = self.var.to(device=x.device, dtype=x.dtype)
        std = torch.sqrt(var + self.eps**2)
        if self._has_frozen:
            fm = self._frozen_mask.to(device=x.device)
            mean = torch.where(fm, torch.zeros_like(mean), mean)
            std = torch.where(fm, torch.ones_like(std), std)
        return (x - mean) / std

    def std(self) -> torch.Tensor:
        std = torch.sqrt(self.var + self.eps**2)
        if self._has_frozen:
            std = torch.where(self._frozen_mask, torch.ones_like(std), std)
        return std


class D1PhysDynamics(nn.Module):
    """D1 16-DoF physics-informed world model (vanilla DynaMimic adaptation).

    Accepts `action_sm` (16D SM leg-then-wheel order) at `forward`/`forward_with_aux`,
    permutes internally to ISAAC leg-major order via `map_sm_to_isaac_16`.
    """

    def __init__(
        self,
        representation: Any,
        mj_model: mujoco.MjModel,
        *,
        num_actions: int = D1_NUM_J,
        sim_ctx_dim: int = D1_SIM_CTX_DIM,
        sim_ctx_mean: torch.Tensor | None = None,
        sim_ctx_scale: torch.Tensor | None = None,
        mu_columns: tuple[int, ...] = (0,),
        com_columns: tuple[int, ...] = (1, 2, 3),
        action_scale_sm: torch.Tensor | None = None,
        action_offset_sm: torch.Tensor | None = None,
        hidden_dims: tuple[int, ...] = (1024, 1024, 1024),
        res_scale: float = 5.0,
        model_substeps: int = 2,
        refresh_every: int = 4,
        factor_once: bool = True,
        contact_bodies: tuple[str, ...] = D1_CONTACT_BODIES,
        torque_arm_wheel: tuple[float, float, float] = D1_TORQUE_ARM_WHEEL,
        use_bf16_reverse_linear: bool = False,
        cached_spd_backward: bool = True,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if dtype not in (torch.float32, torch.float64):
            raise TypeError(f"D1PhysDynamics requires FP32/FP64 (got {dtype}); reduced precision forbidden")
        if num_actions != D1_NUM_J or representation.rep_state_dim != 42 or representation.full_state_dim != 45:
            raise ValueError(
                f"D1PhysDynamics requires GenCoord full45/rep42/action16 "
                f"(got full={representation.full_state_dim}, rep={representation.rep_state_dim}, act={num_actions})"
            )
        if abs(float(representation.dt) - D1_CONTROL_DT) > 1e-10:
            raise ValueError(f"D1PhysDynamics requires 20ms control period (got dt={representation.dt})")
        if D1_SUBSTEPS % refresh_every or D1_SUBSTEPS % model_substeps:
            raise ValueError("model_substeps and refresh_every must divide 4 physical substeps")
        if not set(contact_bodies) <= set(D1_CONTACT_BODIES):
            raise ValueError(f"contact_bodies must be subset of {D1_CONTACT_BODIES}, got {contact_bodies}")
        if sim_ctx_dim != D1_SIM_CTX_DIM:
            raise ValueError(f"D1PhysDynamics expects sim_ctx_dim={D1_SIM_CTX_DIM}, got {sim_ctx_dim}")

        self.num_rep_state = int(representation.rep_state_dim)
        self.num_actions = int(num_actions)
        self.dt = float(representation.dt)
        self.model_substeps = int(model_substeps)
        self.refresh_every = int(refresh_every)
        self.factor_once = bool(factor_once)
        self.cached_spd_backward = bool(cached_spd_backward)
        self.use_bf16_reverse_linear = bool(use_bf16_reverse_linear)
        self.res_scale = float(res_scale)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.sim_ctx_dim = int(sim_ctx_dim)
        self.torque_arm_wheel_cfg = tuple(float(v) for v in torque_arm_wheel)

        self._represent = representation.represent
        self._extract_aux_state = representation.extract_aux_state
        self._reconstruct_full_state = representation.reconstruct_full_state

        self.dyn = D1Dynamics(mj_model, D1_JOINT_NAMES, device=device, dtype=dtype)
        self.contact_bodies = tuple(contact_bodies)
        self.label_idx = [D1_CONTACT_BODIES.index(nm) for nm in contact_bodies]
        self.cb = [self.dyn.body_names.index(nm) for nm in contact_bodies]
        self.nc = len(self.cb)
        self.register_buffer("cb_idx", torch.tensor(self.cb, dtype=torch.long, device=device))
        self.register_buffer("label_idx_t", torch.tensor(self.label_idx, dtype=torch.long, device=device))
        self.register_buffer("cb_chain", self.dyn.chain_matrix(self.cb))

        # Action scale & offset stored in BOTH SM order (for callers) and ISAAC order (for dynamics).
        sc_sm = (
            torch.tensor(W0_ACTION_SCALE_SM, device=device, dtype=dtype)
            if action_scale_sm is None
            else action_scale_sm.reshape(-1).clone().to(device=device, dtype=dtype)
        )
        off_sm = (
            torch.tensor(W0_ACTION_OFFSET_SM, device=device, dtype=dtype)
            if action_offset_sm is None
            else action_offset_sm.reshape(-1).clone().to(device=device, dtype=dtype)
        )
        if sc_sm.numel() != D1_NUM_J or off_sm.numel() != D1_NUM_J:
            raise ValueError("action_scale_sm and action_offset_sm must contain 16 entries")
        self.register_buffer("action_scale_sm", sc_sm)
        self.register_buffer("action_offset_sm", off_sm)
        self.register_buffer("alpha_isaac", map_sm_to_isaac_16(sc_sm))
        self.register_buffer("default_q_isaac", map_sm_to_isaac_16(off_sm))

        # Default SimContext stats match dr_level=0: foot_friction=(1.0,1.0)->(mean=1.0,scale=1.0), base_com=(0,0,0)->(mean=0,scale=1).
        c_mean = (
            torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=dtype)
            if sim_ctx_mean is None
            else sim_ctx_mean.reshape(-1).clone().to(device=device, dtype=dtype)
        )
        c_scale = (
            torch.tensor([1.0, 1.0, 1.0, 1.0], device=device, dtype=dtype)
            if sim_ctx_scale is None
            else sim_ctx_scale.reshape(-1).clone().to(device=device, dtype=dtype)
        )
        self.register_buffer("context_mean", c_mean)
        self.register_buffer("context_scale", c_scale)
        self._mu_columns = tuple(int(i) for i in mu_columns)
        self._com_columns = tuple(int(i) for i in com_columns)

        self.in_dim = D1_INV_DIM + D1_NUM_J + D1_SIM_CTX_DIM + self.nc * D1_FOOT_FEAT  # 93 for 4 wheels
        self.out_dim = D1_SUBSTEPS * self.nc * D1_WRENCH + D1_NV  # 118 for 4 wheels

        linear_cls: type[nn.Linear] = _BF16ReverseLinear if self.use_bf16_reverse_linear else nn.Linear
        layers: list[nn.Module] = []
        width = self.in_dim
        for size in self.hidden_dims:
            layers.extend((linear_cls(width, size), nn.LayerNorm(size), nn.SiLU()))
            width = size
        layers.append(linear_cls(width, self.out_dim))
        self.net = nn.Sequential(*layers).to(device=device, dtype=dtype)
        # Official DynaMimic zero-initialized output head (disclosed TRAP-07: u_z=0 -> 0.1269*mg/link).
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

        # Pin the 4 masked wheel-position zero slots inside invariant_features_d1:
        # invariant_features = [z(1), rot6d(6), v_b(3), w_b(3), q_isaac(16), qd_isaac(16)] -> offset 13.
        inv_wheel_zero_dims = tuple(13 + (idx - 10) for idx in REP_STATE_WHEEL_POS_ZERO_INDICES)  # (16,20,24,28)
        self.in_norm = D1RunningNorm(self.in_dim, frozen_zero_dims=inv_wheel_zero_dims).to(device=device, dtype=dtype)

        self.register_buffer("mg", self.dyn.mass.sum() * (-self.dyn.gravity[2]))
        arm = torch.tensor([self.torque_arm_wheel_cfg for _ in contact_bodies], device=device, dtype=dtype)
        self.register_buffer("torque_arm", arm)

    def proc(self, action_sm: torch.Tensor) -> torch.Tensor:
        """Processed actuator targets in SM order (matches Native5D action normalizer convention)."""
        return self.action_offset_sm + self.action_scale_sm * action_sm

    def proc_isaac(self, action_sm: torch.Tensor) -> torch.Tensor:
        """Processed actuator targets in ISAAC leg-major order for `D1Dynamics.actuator_force`."""
        act_isaac = map_sm_to_isaac_16(action_sm)
        return self.default_q_isaac + self.alpha_isaac * act_isaac

    @property
    def action_scale(self) -> torch.Tensor:
        return self.action_scale_sm

    @property
    def action_offset(self) -> torch.Tensor:
        return self.action_offset_sm

    def normalizers(self) -> list[nn.Module]:
        return [self.in_norm]

    def _denorm_sim_ctx(self, sim_ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(xi_norm_for_net, mu_physical, com_offset_physical)` from Native-5D 4D `sim_ctx`."""
        ctx = sim_ctx.to(dtype=self.dyn.dtype)
        raw = ctx * self.context_scale + self.context_mean
        mu = raw[..., list(self._mu_columns)].squeeze(-1)
        com = raw[..., list(self._com_columns)]
        # Feed normalized physical context aligned to official scale ((mu-0.75)/0.45, com/0.05)
        xi_n = torch.cat((((mu.unsqueeze(-1) - 0.75) / 0.45), com / 0.05), dim=-1)
        return xi_n, mu, com

    def configuration_metadata(self) -> dict[str, Any]:
        return {
            "backend": "phys_d1_dynamimic_vanilla",
            "hidden_dims": list(self.hidden_dims),
            "activation": "SiLU",
            "layer_norm": True,
            "zero_initialized_output_head": True,
            "input_dim": self.in_dim,
            "output_dim": self.out_dim,
            "res_scale": self.res_scale,
            "torque_arm_wheel_m": list(self.torque_arm_wheel_cfg),
            "use_bf16_reverse_linear": self.use_bf16_reverse_linear,
            "integrator": {
                "control_dt": self.dt,
                "substeps": D1_SUBSTEPS,
                "model_substeps": self.model_substeps,
                "refresh_every": self.refresh_every,
                "factor_once": self.factor_once,
                "centered_origin": True,
                "strict_fp32_or_fp64_solve": True,
            },
            "contact_bodies": list(self.contact_bodies),
            "contact_label_dim": D1_CONTACT_DIM,
            "action_order_in": "SM_12LEG_4WHEEL",
            "dynamics_order_internal": "ISAAC_4X_HIP_THIGH_CALF_FOOT",
            "m4_innovations_included": False,
            "compiled_robot_binding": self.dyn.binding_metadata,
        }

    @staticmethod
    def _full_to_state(
        full: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # D1 full_state (45D): [p(3), quat_wxyz(4), q_isaac(16), v_w(3), w_w(3), qd_isaac(16)]
        return (
            full[..., 0:3],
            _quat_to_mat(full[..., 3:7]),
            full[..., 23:26],
            full[..., 26:29],
            full[..., 7:23],
            full[..., 29:45],
        )

    def _from_rep(
        self, rep_state: torch.Tensor, aux_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._full_to_state(self._reconstruct_full_state(aux_state, rep_state))

    def _to_rep(
        self, S: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p, R, v, w, q, qd = S
        full = torch.cat((p, _mat_to_quat(R), q, v, w, qd), dim=-1)
        return self._extract_aux_state(full), self._represent(full)

    @torch.no_grad()
    def update_normalization(self, full_states: torch.Tensor, actions_sm: torch.Tensor, sim_ctx: torch.Tensor) -> torch.Tensor:
        S = self._full_to_state(full_states.to(dtype=self.dyn.dtype))
        act_isaac = map_sm_to_isaac_16(actions_sm.to(dtype=self.dyn.dtype))
        xi_n, _, _ = self._denorm_sim_ctx(sim_ctx)
        return self.in_norm.update(self.inputs(S, act_isaac, xi_n))

    def foot_features(
        self,
        S: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        kin: tuple[torch.Tensor, ...] | None = None,
        kin_origin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Official 7D wheel-center features in pelvis heading frame (NO M4 slip feature)."""
        p, R, v, w, q, qd = S
        if kin is None:
            kin_origin = p
            kin = self.dyn.kinematics(p, R, q, origin=kin_origin)
        frame_p = p if kin_origin is None else p - kin_origin
        P, _, _, _, Sub = kin
        qvel = self.dyn.generalized_velocity(R, v, w, qd)
        tw = _physical_matmul(Sub * qvel.unsqueeze(-2), self.cb_chain)
        pb = P[..., self.cb_idx, :]
        vb = tw[..., 3:, :].transpose(-1, -2) + torch.cross(tw[..., :3, :].transpose(-1, -2), pb, dim=-1)
        Ht = _yaw_mat(R).transpose(-1, -2).unsqueeze(-3)
        rel = _physical_matmul(Ht, (pb - frame_p.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
        vh = _physical_matmul(Ht, vb.unsqueeze(-1)).squeeze(-1)
        height = pb[..., 2:3] if kin_origin is None else pb[..., 2:3] + kin_origin[..., None, 2:3]
        return torch.cat((height, rel, vh), dim=-1).flatten(-2)

    def inputs(
        self,
        S: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        act_isaac: torch.Tensor,
        xi_n: torch.Tensor,
        kin: tuple[torch.Tensor, ...] | None = None,
        kin_origin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return torch.cat((invariant_features_d1(S), act_isaac, xi_n, self.foot_features(S, kin, kin_origin)), dim=-1)

    def constrain_wrenches(self, u_raw: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        """Official Eq.(3): unilateral Fz>=0, smooth tanh friction cone, Fz-proportional moment bounds."""
        fn = self.mg * F.softplus(u_raw[..., 0] - 2.0)
        t = u_raw[..., 1:3]
        tn = t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        ft = mu[..., None, None, None] * fn.unsqueeze(-1) * t * torch.tanh(tn) / tn
        n = fn.unsqueeze(-1) * self.torque_arm * torch.tanh(u_raw[..., 3:6])
        n = torch.cat((n[..., :2], n[..., 2:3] * mu[..., None, None, None]), dim=-1)
        return torch.cat((ft, fn.unsqueeze(-1), n), dim=-1)

    def heads(
        self,
        S: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        act_isaac: torch.Tensor,
        xi_n: torch.Tensor,
        mu: torch.Tensor,
        kin: tuple[torch.Tensor, ...] | None = None,
        kin_origin: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.in_norm(self.inputs(S, act_isaac, xi_n, kin, kin_origin))
        y = self.net(features)
        B = y.shape[:-1]
        u = y[..., : D1_SUBSTEPS * self.nc * D1_WRENCH].reshape(B + (D1_SUBSTEPS, self.nc, D1_WRENCH))
        wrench_h = self.constrain_wrenches(u, mu)
        res = self.res_scale * y[..., -D1_NV:]
        return wrench_h, res

    def integrate(
        self,
        S: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        target_isaac: torch.Tensor,
        com_offset: torch.Tensor | None,
        wrench_h: torch.Tensor,
        res: torch.Tensor,
        *,
        return_aux: bool = False,
        ext_wrench: torch.Tensor | None = None,
        kin0: tuple[torch.Tensor, ...] | None = None,
        kin0_centered: bool = False,
    ) -> Any:
        """Exact official 2x10ms semi-implicit Euler in strict FP32/FP64 (never reduced precision)."""
        dyn = self.dyn
        nsub = self.model_substeps
        grp = D1_SUBSTEPS // nsub
        dt = D1_CONTROL_DT / nsub
        p, R, v, w, q, qd = S
        if p.dtype not in (torch.float32, torch.float64):
            raise TypeError(f"Physics integrate forbids reduced precision (got {p.dtype})")

        with torch.autocast(device_type=p.device.type, enabled=False):
            frame_origin = p
            H = _yaw_mat(R)
            qvel = dyn.generalized_velocity(R, v, w, qd)
            if ext_wrench is not None:
                f_all, n_all, pt_all = ext_wrench[..., 0:3], ext_wrench[..., 3:6], ext_wrench[..., 6:9]
            else:
                Hb = H.unsqueeze(-3).unsqueeze(-3)
                f_all = _physical_matmul(Hb, wrench_h[..., :3].unsqueeze(-1)).squeeze(-1)
                n_all = _physical_matmul(Hb, wrench_h[..., 3:].unsqueeze(-1)).squeeze(-1)
            wl: list[torch.Tensor] = []
            ol: list[torch.Tensor] = []
            M = bias = Sub = P = A = L = None
            for k in range(nsub):
                refresh = (k * grp) % self.refresh_every == 0
                if refresh:
                    kin = (
                        kin0
                        if (k == 0 and kin0 is not None and kin0_centered)
                        else dyn.kinematics(p, R, q, com_offset, origin=frame_origin)
                    )
                    M, bias, Sub, P, _ = dyn.terms_from_kin(kin, qvel)
                qd_cur = qvel[..., 6:]
                act = dyn.actuator_force(q, qd_cur, target_isaac)
                raw = dyn.kp * target_isaac + dyn.b0 + dyn.b1 * q + dyn.b2 * qd_cur
                kv = torch.where((raw > dyn.frc_lo) & (raw < dyn.frc_hi), -dyn.b2, torch.zeros_like(raw))
                tau = torch.cat((torch.zeros_like(qvel[..., :6]), act + dyn.passive_force(qd_cur)), dim=-1) - bias + res
                sl = slice(k * grp, (k + 1) * grp)
                origin = P[..., self.cb_idx, :]
                f = f_all[..., sl, :, :]
                pt = (
                    pt_all[..., sl, :, :] - frame_origin[..., None, None, :]
                    if ext_wrench is not None
                    else origin.unsqueeze(-3)
                )
                nO = (n_all[..., sl, :, :] + torch.cross(pt.expand_as(f), f, dim=-1)).mean(-3)
                tau = tau + dyn.wrenches_from_subspace(Sub, self.cb_idx, torch.zeros_like(origin), f.mean(-3), nO)
                for g in range(k * grp, (k + 1) * grp):
                    wl.append(torch.cat((f_all[..., g, :, :], n_all[..., g, :, :]), dim=-1))
                    ol.append(origin + frame_origin.unsqueeze(-2))
                if self.factor_once:
                    if refresh:
                        D = torch.cat((torch.zeros_like(qvel[..., :6]), kv + dyn.damping), dim=-1)
                        A = M + dt * torch.diag_embed(D)
                        L = torch.linalg.cholesky_ex(A.detach() if self.cached_spd_backward else A)[0]
                    if self.cached_spd_backward:
                        dq = _fixed_spd_solve(A, tau.unsqueeze(-1), L=L).squeeze(-1)
                    else:
                        dq = torch.cholesky_solve(tau.unsqueeze(-1), L).squeeze(-1)
                else:
                    D = torch.cat((torch.zeros_like(qvel[..., :6]), kv + dyn.damping), dim=-1)
                    dq = torch.linalg.solve_ex(M + dt * torch.diag_embed(D), tau.unsqueeze(-1))[0].squeeze(-1)
                qvel = qvel + dt * dq
                p = p + dt * qvel[..., :3]
                R = _physical_matmul(R, _so3_exp(dt * qvel[..., 3:6]))
                q = q + dt * qvel[..., 6:]
            w_world = _physical_matmul(R, qvel[..., 3:6].unsqueeze(-1)).squeeze(-1)
            S1 = (p, R, qvel[..., :3], w_world, q, qvel[..., 6:])
            if return_aux:
                return S1, {"wrench_w": torch.stack(wl, dim=-3), "foot_origin": torch.stack(ol, dim=-3)}
            return S1

    def step(
        self,
        S: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        action_sm: torch.Tensor,
        sim_ctx: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> Any:
        with torch.autocast(device_type=action_sm.device.type, enabled=False):
            dt = self.dyn.dtype
            S_f = tuple(t.to(dtype=dt) for t in S)
            act_sm_f = action_sm.to(dtype=dt)
            act_isaac = map_sm_to_isaac_16(act_sm_f)
            target_isaac = self.default_q_isaac + self.alpha_isaac * act_isaac
            xi_n, mu, com_offset = self._denorm_sim_ctx(sim_ctx)
            kin0 = self.dyn.kinematics(S_f[0], S_f[1], S_f[4], com_offset, origin=S_f[0])
            wrench_h, res = self.heads(S_f, act_isaac, xi_n, mu, kin0, kin_origin=S_f[0])
            S1, aux = self.integrate(
                S_f, target_isaac, com_offset, wrench_h, res, return_aux=True, kin0=kin0, kin0_centered=True
            )
            if return_aux:
                aux["res"] = res
                aux["wrench_h"] = wrench_h
                return S1, aux
            return S1

    def forward(
        self,
        rep_state: torch.Tensor,
        action: torch.Tensor,
        aux_state: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        S = self._from_rep(rep_state, aux_state)
        next_state = self.step(S, action, sim_ctx, return_aux=False)
        return self._to_rep(next_state)

    def forward_with_aux(
        self,
        rep_state: torch.Tensor,
        action: torch.Tensor,
        aux_state: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        S = self._from_rep(rep_state, aux_state)
        next_state, aux = self.step(S, action, sim_ctx, return_aux=True)
        next_aux, next_rep = self._to_rep(next_state)
        return next_aux, next_rep, aux

    def contact_loss(
        self,
        aux: dict[str, torch.Tensor],
        contact_label: torch.Tensor,
        mask: torch.Tensor | None = None,
        huber_delta: float | None = None,
    ) -> torch.Tensor:
        """Exact official Eq.(7) world-frame contact wrench loss normalized by mg and 0.1*mg."""
        lab = contact_label.reshape(
            contact_label.shape[:-1] + (D1_SUBSTEPS, len(D1_CONTACT_GROUPS), D1_CONTACT_GROUP_DIM)
        )
        lab = lab.index_select(-2, self.label_idx_t)
        origin = lab[..., 10:13]
        f, n, c = lab[..., 1:4], lab[..., 4:7], lab[..., 7:10]
        found = lab[..., :1]
        n_o = n + torch.cross((c - origin) * found, f, dim=-1)
        pred = aux["wrench_w"]
        ef = (pred[..., :3] - f) / self.mg
        en = (pred[..., 3:] - n_o) / (self.mg * 0.1)
        e = torch.cat((ef, en), dim=-1)
        if huber_delta is None:
            per = e.square().sum(-1)
        else:
            d = float(huber_delta)
            a = e.abs()
            per = (2.0 * torch.where(a < d, 0.5 * a.square(), d * (a - 0.5 * d))).sum(-1)
        per = per.flatten(-2).mean(-1)
        if mask is None:
            return per.mean()
        return (per * mask).sum() / mask.sum().clamp(min=1)
