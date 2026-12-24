"""D1 16-DoF rigid-body dynamics generalized from official DynaMimic `A3Dynamics`.

Classification (§24.2 / M3E-0 strict boundary):
- OFFICIAL ALGORITHM (verbatim reused): CRBA mass matrix, RNEA bias force, subtree sum,
  centered-origin spatial inertia/kinematics, `physical_matmul`, `rotations`, `tree_ops`.
- NECESSARY D1 PLATFORM PORTING (minimal): parameterized constants (`NUM_J=16`, `NV=22`,
  `root='base_link'`, 17 robot bodies, ISAAC joint order), `base_link` COM offset slot,
  strict FP32/FP64 dtype enforcement, `build_d1_w0_cpu_mjmodel()`.
- CANDIDATE M4 INNOVATION: NONE.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import mujoco
import numpy as np
import torch
from torch import nn

from scripts.d1_loco.sm_native_5d.interface import W0_ISAAC_JOINT_ORDER

from ._official_loader import load_official_phys_modules

_OFF = load_official_phys_modules()
_physical_matmul = _OFF["matrix_ops"].physical_matmul
_axis_angle_to_mat = _OFF["rotations"].axis_angle_to_mat
_quat_to_mat = _OFF["rotations"].quat_to_mat
_skew = _OFF["rotations"].skew
_subtree_sum = _OFF["tree_ops"].subtree_sum

D1_NUM_J = 16
D1_NV = 6 + D1_NUM_J  # 22
D1_ROOT_BODY = "base_link"
D1_JOINT_NAMES: tuple[str, ...] = W0_ISAAC_JOINT_ORDER


def _cross_motion(v: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Verbatim spatial motion cross product [ang(3), lin(3)] from official `dynamics.py`."""
    w, v0 = v[..., :3], v[..., 3:]
    a, b = u[..., :3], u[..., 3:]
    return torch.cat(
        (torch.cross(w, a, dim=-1), torch.cross(v0, a, dim=-1) + torch.cross(w, b, dim=-1)),
        dim=-1,
    )


def _cross_force(v: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """Verbatim spatial force cross product [moment(3), force(3)] from official `dynamics.py`."""
    w, v0 = v[..., :3], v[..., 3:]
    n, fl = f[..., :3], f[..., 3:]
    return torch.cat(
        (torch.cross(w, n, dim=-1) + torch.cross(v0, fl, dim=-1), torch.cross(w, fl, dim=-1)),
        dim=-1,
    )


def build_d1_w0_cpu_mjmodel() -> mujoco.MjModel:
    """Compile authoritative D1 W0 EntityCfg directly on CPU (0 GPU, 0 simulation steps)."""
    from mjlab.entity import Entity
    from supermimic_d1.robots.w0_robot import get_d1_w0_robot_cfg

    ent = Entity(get_d1_w0_robot_cfg())
    return ent.compile()


class D1Dynamics(nn.Module):
    """Differentiable FP32/FP64 articulated rigid-body dynamics for D1 W0 (16 DoF, NV=22).

    Mirrors official `A3Dynamics` verbatim except for D1 topology/order/root parameters.
    Generalized velocity ordering: `qvel = [v_world(3), w_local(3), qd_isaac(16)]`.
    Spatial twist ordering: `S = [ang(3); lin(3)]`.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        joint_names: tuple[str, ...] | list[str] = D1_JOINT_NAMES,
        *,
        root_body_name: str = D1_ROOT_BODY,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        prefix: str = "",
        use_tree_kernels: bool = True,
    ) -> None:
        super().__init__()
        if dtype not in (torch.float32, torch.float64):
            raise TypeError(f"D1Dynamics supports FP32/FP64 only (got {dtype}); reduced precision forbidden")
        m = model
        if m.nv != D1_NV or m.nu != D1_NUM_J or m.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(
                f"D1Dynamics requires 1 free joint and {D1_NUM_J} actuated DoFs "
                f"(got nv={m.nv}, nu={m.nu}, jnt_type[0]={int(m.jnt_type[0])})"
            )
        # Resolve root body with graceful optional namespace prefix detection.
        resolved_prefix = prefix
        if resolved_prefix == "":
            try:
                m.body(root_body_name)
            except KeyError:
                candidate = "robot/" + root_body_name
                try:
                    m.body(candidate)
                    resolved_prefix = "robot/"
                except KeyError:
                    pass
        full_root_name = resolved_prefix + root_body_name
        try:
            root = int(m.body(full_root_name).id)
        except KeyError as exc:
            raise ValueError(f"Missing articulated root body {full_root_name!r}") from exc

        selected: list[int] = []
        for body in range(1, m.nbody):
            parent = body
            while parent > 0 and parent != root:
                parent = int(m.body_parentid[parent])
            if parent == root:
                selected.append(body)
        global_to_local = {body: local for local, body in enumerate(selected)}
        if not selected or selected[0] != root:
            raise ValueError("D1 root must precede all descendants in MjModel")

        self.prefix = resolved_prefix
        self.root_body_name = root_body_name
        self.global_body_ids = tuple(selected)
        self.body_names = [m.body(b).name.removeprefix(resolved_prefix) for b in selected]
        self.joint_names = tuple(joint_names)
        actual_joints = [
            m.joint(m.dof_jntid[i]).name.removeprefix(resolved_prefix) for i in range(6, D1_NV)
        ]
        if actual_joints != list(self.joint_names):
            raise ValueError(f"D1 joint order mismatch: expected {list(self.joint_names)}, got {actual_joints}")
        if float(np.abs(m.jnt_pos).max()) != 0.0:
            raise ValueError(f"D1 analytical model requires joint anchors at body origins (max={np.abs(m.jnt_pos).max()})")
        if not (
            np.all(m.actuator_gear[:, 0] == 1.0)
            and np.all(m.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
        ):
            raise ValueError("Unsupported actuator gear or transmission type")

        self.num_bodies = len(selected)
        self.parent = [global_to_local.get(int(m.body_parentid[b]), -1) for b in selected]
        if self.parent[0] != -1 or any(p < 0 for p in self.parent[1:]):
            raise ValueError("Robot must be a single rooted articulated tree")
        self.body_dof = [int(m.body_dofadr[b]) if m.body_dofnum[b] == 1 else -1 for b in selected]
        self.com_body_idx = self.body_names.index(root_body_name)  # base_link for D1 CoMOffsetSpec

        def _buf(name: str, value: Any, tensor_dtype: torch.dtype = dtype) -> None:
            self.register_buffer(name, torch.tensor(np.array(value, copy=True), dtype=tensor_dtype, device=device))

        for name, array in (
            ("off_p", m.body_pos),
            ("ipos", m.body_ipos),
            ("mass", m.body_mass),
            ("inertia", m.body_inertia),
        ):
            _buf(name, array[selected])
        _buf("off_R", np.tile(np.eye(3), (len(selected), 1, 1)))
        self.off_R.copy_(_quat_to_mat(torch.tensor(np.array(m.body_quat[selected]), dtype=dtype, device=device)))
        _buf("iR", np.tile(np.eye(3), (len(selected), 1, 1)))
        self.iR.copy_(_quat_to_mat(torch.tensor(np.array(m.body_iquat[selected]), dtype=dtype, device=device)))

        axes = np.zeros((len(selected), 3))
        for i, dof in enumerate(self.body_dof):
            if dof >= 0:
                axes[i] = m.jnt_axis[m.dof_jntid[dof]]
        _buf("axes", axes)
        _buf("gravity", m.opt.gravity)
        _buf("armature", m.dof_armature)
        _buf("damping", m.dof_damping[6:])
        _buf("frictionloss", m.dof_frictionloss[6:])

        try:
            dof_body = np.array([global_to_local[int(b)] for b in m.dof_bodyid])
        except KeyError as exc:
            raise ValueError("Articulated coordinates outside D1 subtree") from exc
        chains = []
        for body in range(len(selected)):
            chain = set()
            par = body
            while par >= 0:
                chain.add(par)
                par = self.parent[par]
            chains.append([int(b) in chain for b in dof_body])
        body_chains = np.array(chains).T
        anc = body_chains[:, dof_body].T
        _buf("dof_body", dof_body, torch.long)
        _buf("body_chains", body_chains)
        _buf("anc", anc, torch.bool)
        _buf("anc_T", anc.T, torch.bool)

        depth: list[int] = []
        for par in self.parent:
            depth.append(0 if par < 0 else depth[par] + 1)
        levels = [[i for i in range(len(selected)) if depth[i] == lv] for lv in range(max(depth) + 1)]
        positions = {body: i for lv in levels for i, body in enumerate(lv)}
        self.num_levels = len(levels)
        for lv, bodies in enumerate(levels):
            _buf(f"level_idx_{lv}", bodies, torch.long)
            _buf(f"level_q_{lv}", [self.body_dof[b] - 6 if self.body_dof[b] >= 0 else D1_NUM_J for b in bodies], torch.long)
            if lv:
                _buf(f"level_par_{lv}", [positions[self.parent[b]] for b in bodies], torch.long)
        _buf("inv_perm", np.argsort([b for lv in levels for b in lv]), torch.long)

        # Sort actuators into canonical ISAAC joint/DOF order (dof 6..21 -> index 0..15).
        act_j = np.array([int(m.jnt_dofadr[m.actuator_trnid[a, 0]]) - 6 for a in range(m.nu)])
        if sorted(act_j.tolist()) != list(range(D1_NUM_J)):
            raise ValueError(f"Actuators must address each D1 hinge exactly once (got {act_j.tolist()})")
        order = np.argsort(act_j)
        _buf("kp", m.actuator_gainprm[order, 0])
        for k, nm in enumerate(("b0", "b1", "b2")):
            _buf(nm, m.actuator_biasprm[order, k])
        frc = np.where(
            m.actuator_forcelimited[order, None].astype(bool),
            m.actuator_forcerange[order],
            [-np.inf, np.inf],
        )
        jfrc = np.full((D1_NUM_J, 2), [-np.inf, np.inf])
        for joint in range(1, m.njnt):
            if m.jnt_actfrclimited[joint]:
                jfrc[int(m.jnt_dofadr[joint]) - 6] = m.jnt_actfrcrange[joint]
        _buf("frc_lo", np.maximum(frc[:, 0], jfrc[:, 0]))
        _buf("frc_hi", np.minimum(frc[:, 1], jfrc[:, 1]))

        # Parameter digest matching official DynaMimic binding metadata pattern.
        digest = hashlib.sha256()
        digest.update(
            json.dumps(
                {"body_names": self.body_names, "parent": self.parent, "joint_names": list(self.joint_names)},
                sort_keys=True,
            ).encode()
        )
        for nm, val in self.named_buffers():
            arr = val.detach().cpu().contiguous().numpy()
            digest.update(nm.encode())
            digest.update(str(arr.dtype).encode())
            digest.update(str(arr.shape).encode())
            digest.update(arr.tobytes())
        self.compiled_robot_parameter_sha256 = digest.hexdigest()

        asset_digest = hashlib.sha256(digest.digest())
        robot_geoms = np.isin(m.geom_bodyid, selected)
        for nm in (
            "geom_type",
            "geom_bodyid",
            "geom_pos",
            "geom_quat",
            "geom_size",
            "geom_dataid",
            "geom_contype",
            "geom_conaffinity",
            "geom_friction",
            "geom_solref",
            "geom_solimp",
        ):
            arr = np.ascontiguousarray(getattr(m, nm)[robot_geoms])
            asset_digest.update(nm.encode())
            asset_digest.update(arr.tobytes())
        self.compiled_robot_asset_parameter_sha256 = asset_digest.hexdigest()

        self.binding_metadata: dict[str, Any] = {
            "root": full_root_name,
            "body_count": self.num_bodies,
            "num_joints": D1_NUM_J,
            "nv": D1_NV,
            "body_names": list(self.body_names),
            "joint_names": list(self.joint_names),
            "excluded_nonrobot_body_names": [m.body(b).name for b in range(1, m.nbody) if b not in global_to_local],
            "compiled_robot_parameter_sha256": self.compiled_robot_parameter_sha256,
            "compiled_robot_asset_parameter_sha256": self.compiled_robot_asset_parameter_sha256,
        }

        def _cache(name: str, value: torch.Tensor) -> None:
            self.register_buffer(name, value, persistent=False)

        _cache("_tree_body_q", torch.tensor([d - 6 if d >= 0 else D1_NUM_J for d in self.body_dof], dtype=torch.long, device=device))
        _cache("_tree_eye3", torch.eye(3, dtype=dtype, device=device))
        _cache("_tree_S_trans", torch.cat((torch.zeros_like(self._tree_eye3), self._tree_eye3), dim=-2))
        _cache("_tree_armature_diag", torch.diag(self.armature))
        _cache("_tree_hinge_axes", self.axes[self.dof_body[6:]])
        _cache("_tree_lower_mass", self.mass[..., None, None] * self._tree_eye3)
        _cache("_tree_gravity6", torch.cat((torch.zeros_like(self.gravity), -self.gravity)))
        for lv in range(self.num_levels):
            idx = getattr(self, f"level_idx_{lv}")
            _cache(f"_tree_level_p_{lv}", self.off_p[idx])
            _cache(f"_tree_level_R_{lv}", self.off_R[idx])
        self._identity_rotation_levels = tuple(
            torch.equal(rot, self._tree_eye3.expand_as(rot))
            for rot in (getattr(self, f"_tree_level_R_{lv}") for lv in range(self.num_levels))
        )
        self.tree_reverse_order = tuple((b, self.parent[b]) for lv in reversed(levels[1:]) for b in lv)
        self.tree_forward_order = tuple((b, self.parent[b]) for lv in levels[1:] for b in lv)
        self.use_tree_kernels = bool(use_tree_kernels)

    @property
    def dtype(self) -> torch.dtype:
        return self.mass.dtype

    @property
    def device(self) -> torch.device:
        return self.mass.device

    @property
    def lev_idx(self) -> list[torch.Tensor]:
        return [getattr(self, f"level_idx_{lv}") for lv in range(self.num_levels)]

    @property
    def lev_q(self) -> list[torch.Tensor]:
        return [getattr(self, f"level_q_{lv}") for lv in range(self.num_levels)]

    @property
    def lev_par(self) -> list[torch.Tensor | None]:
        return [None] + [getattr(self, f"level_par_{lv}") for lv in range(1, self.num_levels)]

    @property
    def tree_spec(self) -> tuple[Any, ...]:
        return (self.lev_idx, self.lev_par, self.inv_perm, self.tree_reverse_order, self.tree_forward_order)

    def kinematics(
        self,
        p: torch.Tensor,
        R: torch.Tensor,
        q: torch.Tensor,
        com_offset: torch.Tensor | None = None,
        *,
        origin: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p = p if origin is None else p - origin
        qp = torch.cat((q, torch.zeros_like(q[..., :1])), dim=-1)
        joint_R = _axis_angle_to_mat(self.axes, qp[..., self._tree_body_q])
        Pl = [p.unsqueeze(-2)]
        Rl = [R.unsqueeze(-3)]
        for lv in range(1, len(self.lev_idx)):
            idx, par = self.lev_idx[lv], self.lev_par[lv]
            Rp = Rl[-1][..., par, :, :]
            offset = getattr(self, f"_tree_level_p_{lv}").unsqueeze(-1)
            Pl.append(Pl[-1][..., par, :] + _physical_matmul(Rp, offset).squeeze(-1))
            fixed = Rp
            if not self._identity_rotation_levels[lv]:
                fixed = _physical_matmul(Rp, getattr(self, f"_tree_level_R_{lv}"))
            Rl.append(_physical_matmul(fixed, joint_R[..., idx, :, :]))
        P = torch.cat(Pl, dim=-2)[..., self.inv_perm, :]
        Rs = torch.cat(Rl, dim=-3)[..., self.inv_perm, :, :]
        ipos = self.ipos.expand(P.shape).clone()
        if com_offset is not None:
            ipos[..., self.com_body_idx, :] = ipos[..., self.com_body_idx, :] + com_offset
        com = P + _physical_matmul(Rs, ipos.unsqueeze(-1)).squeeze(-1)
        Ri = _physical_matmul(Rs, self.iR)
        Ic = _physical_matmul(
            _physical_matmul(Ri, torch.diag_embed(self.inertia.expand(P.shape))),
            Ri.transpose(-1, -2),
        )
        rot_axes = R
        S_trans = self._tree_S_trans.expand(p.shape[:-1] + (6, 3))
        S_rot = torch.cat((rot_axes, torch.cross(p.unsqueeze(-1).expand_as(rot_axes), rot_axes, dim=-2)), dim=-2)
        hinge_b = self.dof_body[6:]
        a = _physical_matmul(Rs[..., hinge_b, :, :], self._tree_hinge_axes.unsqueeze(-1)).squeeze(-1)
        S_hinge = torch.cat((a, torch.cross(P[..., hinge_b, :], a, dim=-1)), dim=-1).transpose(-1, -2)
        S = torch.cat((S_trans, S_rot, S_hinge), dim=-1)
        return P, Rs, com, Ic, S

    def spatial_inertia(self, com: torch.Tensor, Ic: torch.Tensor) -> torch.Tensor:
        m = self.mass[..., None, None]
        cx = _skew(com)
        top = torch.cat((Ic + m * _physical_matmul(cx, cx.transpose(-1, -2)), m * cx), dim=-1)
        bot = torch.cat((m * cx.transpose(-1, -2), self._tree_lower_mass.expand(cx.shape)), dim=-1)
        return torch.cat((top, bot), dim=-2)

    def _subtree_sum(self, X: torch.Tensor, dim: int) -> torch.Tensor:
        if self.use_tree_kernels and X.is_cuda and X.dtype in (torch.float32, torch.float64):
            return _subtree_sum(X, self.tree_spec, dim, fused_forward=True)
        lv = [X.index_select(dim, idx) for idx in self.lev_idx]
        for level in range(len(lv) - 1, 0, -1):
            lv[level - 1] = lv[level - 1].index_add(dim, self.lev_par[level], lv[level])
        return torch.cat(lv, dim).index_select(dim, self.inv_perm)

    def _composite(self, I6: torch.Tensor) -> torch.Tensor:
        return self._subtree_sum(I6, I6.dim() - 3)

    def _mass(self, kin: tuple[torch.Tensor, ...]) -> torch.Tensor:
        _, _, com, Ic, S = kin
        Icomp = self._composite(self.spatial_inertia(com, Ic))[..., self.dof_body, :, :]
        U = _physical_matmul(Icomp, S.transpose(-1, -2).unsqueeze(-1)).squeeze(-1)
        X = _physical_matmul(U, S)
        M = torch.where(self.anc, X, torch.where(self.anc_T, X.transpose(-1, -2), torch.zeros_like(X)))
        return M + self._tree_armature_diag

    def _bias(self, kin: tuple[torch.Tensor, ...], qvel: torch.Tensor) -> torch.Tensor:
        _, _, com, Ic, S = kin
        I6 = self.spatial_inertia(com, Ic)
        Sq = S * qvel.unsqueeze(-2)
        a0 = self._tree_gravity6.expand(qvel.shape[:-1] + (6,))
        V0 = Sq[..., :6].sum(-1)
        A0 = a0 + _cross_motion(V0.unsqueeze(-2), Sq[..., 3:6].transpose(-1, -2)).sum(-2)
        hinge = Sq[..., 6:].transpose(-1, -2)
        vj = torch.cat((hinge, torch.zeros_like(hinge[..., :1, :])), dim=-2)
        Vl = [V0.unsqueeze(-2)]
        Al = [A0.unsqueeze(-2)]
        for lv in range(1, len(self.lev_idx)):
            par, vL = self.lev_par[lv], vj[..., self.lev_q[lv], :]
            V = Vl[-1][..., par, :] + vL
            Vl.append(V)
            Al.append(Al[-1][..., par, :] + _cross_motion(V, vL))
        V = torch.cat(Vl, dim=-2)[..., self.inv_perm, :]
        A = torch.cat(Al, dim=-2)[..., self.inv_perm, :]
        Ia = _physical_matmul(I6, A.unsqueeze(-1)).squeeze(-1)
        Iv = _physical_matmul(I6, V.unsqueeze(-1)).squeeze(-1)
        f = Ia + _cross_force(V, Iv)
        F = self._subtree_sum(f, f.dim() - 2)[..., self.dof_body, :]
        return (S.transpose(-1, -2) * F).sum(-1)

    def mass_matrix(self, p: torch.Tensor, R: torch.Tensor, q: torch.Tensor, com_offset: torch.Tensor | None = None) -> torch.Tensor:
        return self._mass(self.kinematics(p, R, q, com_offset, origin=p))

    def bias_force(
        self,
        p: torch.Tensor,
        R: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        q: torch.Tensor,
        qd: torch.Tensor,
        com_offset: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._bias(self.kinematics(p, R, q, com_offset, origin=p), self.generalized_velocity(R, v, w, qd))

    def terms(
        self,
        p: torch.Tensor,
        R: torch.Tensor,
        q: torch.Tensor,
        qvel: torch.Tensor,
        com_offset: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        M, bias, S, P, Rs = self.terms_from_kin(self.kinematics(p, R, q, com_offset, origin=p), qvel)
        angular = S[..., :3, :]
        linear = S[..., 3:, :] + torch.cross(p.unsqueeze(-1).expand_as(angular), angular, dim=-2)
        return M, bias, torch.cat((angular, linear), dim=-2), P + p.unsqueeze(-2), Rs

    def terms_from_kin(
        self, kin: tuple[torch.Tensor, ...], qvel: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._mass(kin), self._bias(kin, qvel), kin[4], kin[0], kin[1]

    def chain_mask(self, body: int) -> torch.Tensor:
        return self.body_chains[:, body]

    def chain_matrix(self, bodies: list[int]) -> torch.Tensor:
        return torch.stack([self.chain_mask(b) for b in bodies], dim=-1)

    def body_twist(self, S: torch.Tensor, qvel: torch.Tensor, body: int) -> torch.Tensor:
        return (S * (qvel * self.chain_mask(body)).unsqueeze(-2)).sum(-1)

    def generalized_velocity(self, R: torch.Tensor, v: torch.Tensor, w: torch.Tensor, qd: torch.Tensor) -> torch.Tensor:
        w_local = _physical_matmul(R.transpose(-1, -2), w.unsqueeze(-1)).squeeze(-1)
        return torch.cat((v, w_local, qd), dim=-1)

    def actuator_force(self, q: torch.Tensor, qd: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Exact MuJoCo affine actuator law in ISAAC 16D order (legs pos-PD + wheels vel-PD)."""
        f = self.kp * target + self.b0 + self.b1 * q + self.b2 * qd
        return torch.clamp(f, self.frc_lo, self.frc_hi)

    def passive_force(self, qd: torch.Tensor) -> torch.Tensor:
        return -self.damping * qd

    def wrench_to_generalized(
        self, p: torch.Tensor, R: torch.Tensor, q: torch.Tensor, body: int, point: torch.Tensor, force: torch.Tensor, torque: torch.Tensor
    ) -> torch.Tensor:
        return self.wrench_from_subspace(self.kinematics(p, R, q, origin=p)[4], body, point - p, force, torque)

    def wrenches_from_subspace(
        self, S: torch.Tensor, bodies: torch.Tensor, point: torch.Tensor, force: torch.Tensor, torque: torch.Tensor
    ) -> torch.Tensor:
        fO = torch.cat((torque + torch.cross(point, force, dim=-1), force), dim=-1)
        f = torch.zeros(fO.shape[:-2] + (self.num_bodies, 6), dtype=fO.dtype, device=fO.device)
        f = f.index_add(f.dim() - 2, bodies, fO)
        F = self._subtree_sum(f, f.dim() - 2)[..., self.dof_body, :]
        return (S.transpose(-1, -2) * F).sum(-1)

    def wrench_from_subspace(
        self, S: torch.Tensor, body: int, point: torch.Tensor, force: torch.Tensor, torque: torch.Tensor
    ) -> torch.Tensor:
        fO = torch.cat((torque + torch.cross(point, force, dim=-1), force), dim=-1)
        return (S * fO.unsqueeze(-1)).sum(-2) * self.chain_mask(body)
