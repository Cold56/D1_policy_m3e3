"""Passive read-only physics diagnostics & fixed Stage 4 checks for DynaMimic-D1 (M3E-2).

Strictly diagnostic: NEVER feeds into Actor, Critic, World Model, or loss.
Zero M4 innovations (no residual regularization, no impact penalty, no gradient gating).

Provides:
1. `audit_res_base_rms_definition(dyn)`: exact math, units, and normalization audit of `res_base_rms`.
2. `run_fp32_spd_diagnostic(dyn, rep, batch)`: fixed Stage 4 FP32 SPD check (`grp = D1_SUBSTEPS // dyn.model_substeps`).
3. `compute_passive_physics_diagnostics(dyn, rep, wm_learner, batch)`:
   - Unit-separated generalized force decomposition: `tau_contact`, `tau_actuator`, `tau_residual`
   - Residual mechanical power (W) and signed/unsigned cumulative work (J)
   - Wheel spin-axis phantom torque (`n_pred_at_c` projected on wheel spin axis) & airborne wrench
   - Contact impulse (N·s) & slip work (J)
   - Contact wrench error vs residual contribution correlations (Pearson r & Spearman rho)
4. `compute_substep_impulse_and_slip_work(npz_arrays)`: 200 Hz `.npz` contact impulse & slip work.
5. Passive L2 / L3 / L4 wrappers reusing frozen `eval_and_probes.py` and `m2_l3_l4_probe.py`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
import torch
from tensordict import TensorDict

from scripts.d1_loco.sm_native_5d.eval_and_probes import run_l2_wm_self_rollout
from scripts.d1_loco.sm_native_5d.interface import W0_ISAAC_WHEEL_INDICES, map_sm_to_isaac_16
from scripts.d1_loco.sm_native_5d.m2_l3_l4_probe import (
    compute_actor_param_directional_grad_wm,
    compute_wm_action_and_state_jacobians,
    run_l4_temporary_perturbation_probe,
)
from scripts.d1_loco.sm_native_5d_m3e.d1_phys_model import (
    D1_CONTACT_BODIES,
    D1_CONTACT_GROUP_DIM,
    D1_CONTACT_GROUPS,
    D1_SUBSTEPS,
    _physical_matmul,
    _yaw_mat,
)

LEG_JOINT_INDICES: tuple[int, ...] = tuple(i for i in range(16) if i not in W0_ISAAC_WHEEL_INDICES)
WHEEL_JOINT_INDICES: tuple[int, ...] = W0_ISAAC_WHEEL_INDICES  # (3, 7, 11, 15)


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    val = spearmanr(x, y).statistic
    return float(val) if np.isfinite(val) else 0.0


def audit_res_base_rms_definition(dyn: Any) -> dict[str, Any]:
    """Verify exact mathematical definition, physical units, and normalization of `Diag/res_base_rms`."""
    mg_val = float(dyn.mg.item())
    res_scale = float(dyn.res_scale)
    return {
        "schema": "d1-m3e2-res-base-rms-math-audit-v1",
        "forward_equation": "res = res_scale * y_raw  (d1_phys_model.py:442; official model.py:255)",
        "loss_equation": "residual_loss = mean((res / res_scale)^2) == mean(y_raw^2)  (d1_phys_learner.py:308; official phys_learner.py:71)",
        "res_scale_value": res_scale,
        "res_scale_is_hard_bound": False,
        "res_scale_meaning": "Unconstrained output-head gain and L2 normalization denominator (res_scale=5.0), NOT a physical torque/force limit or clamp.",
        "res_weight_in_total_loss": 1e-3,
        "generalized_force_slots_nv22": {
            "res[0:3]": "world-frame base linear force residual [N]",
            "res[3:6]": "body-frame base angular moment residual [N·m]",
            "res[6:22]": "actuated joint torque residual in ISAAC order [N·m] (12 leg + 4 wheel)",
        },
        "diag_res_base_rms_formula": "sqrt(mean(res[..., 0:6]^2))",
        "diag_res_base_rms_is_heterogeneous_unit": True,
        "can_claim_physical_limit_violation_from_res_base_rms_alone": False,
        "interpretation_note": (
            f"Diag/res_base_rms=5.7072 mixes N and N·m; even if all 6 entries were linear force, "
            f"5.7072 N is only {5.7072 / mg_val * 100:.2f}% of robot weight mg={mg_val:.2f} N. "
            "Must evaluate res_base_lin [N / mg], res_base_ang [N·m], residual power [W], and work [J] separately."
        ),
        "robot_weight_mg_n": round(mg_val, 4),
    }


def run_fp32_spd_diagnostic(
    dyn: Any,
    rep: Any,
    batch: TensorDict,
) -> dict[str, Any]:
    """Fixed Stage 4 FP32 SPD check (`grp = D1_SUBSTEPS // dyn.model_substeps`, fixing M3E1B-STAGE4-BUG-01)."""
    with torch.no_grad():
        st0 = batch["state"][:, 0]
        act0 = batch["action"][:, 0]
        ctx0 = batch["sim_ctx"][:, 0]
        rep0 = rep.represent(st0)
        aux0 = rep.extract_aux_state(st0)
        S0 = dyn._from_rep(rep0, aux0)
        act_isaac0 = map_sm_to_isaac_16(act0.to(dtype=dyn.dyn.dtype))
        target_isaac0 = dyn.default_q_isaac + dyn.alpha_isaac * act_isaac0
        xi_n0, mu0, com0 = dyn._denorm_sim_ctx(ctx0)
        kin0 = dyn.dyn.kinematics(S0[0], S0[1], S0[4], com0, origin=S0[0])
        wrench_h0, res0 = dyn.heads(S0, act_isaac0, xi_n0, mu0, kin0, kin_origin=S0[0])

        nsub = int(dyn.model_substeps)
        grp = D1_SUBSTEPS // nsub
        dt_sub = float(dyn.dt) / float(nsub)
        qvel0 = dyn.dyn.generalized_velocity(S0[1], S0[2], S0[3], S0[5])
        M0, bias0, Sub0, P0, _ = dyn.dyn.terms_from_kin(kin0, qvel0)
        act_f0 = dyn.dyn.actuator_force(S0[4], qvel0[..., 6:], target_isaac0)
        raw_f0 = dyn.dyn.kp * target_isaac0 + dyn.dyn.b0 + dyn.dyn.b1 * S0[4] + dyn.dyn.b2 * qvel0[..., 6:]
        kv0 = torch.where((raw_f0 > dyn.dyn.frc_lo) & (raw_f0 < dyn.dyn.frc_hi), -dyn.dyn.b2, torch.zeros_like(raw_f0))
        tau0 = torch.cat((torch.zeros_like(qvel0[..., :6]), act_f0 + dyn.dyn.passive_force(qvel0[..., 6:])), dim=-1) - bias0 + res0

        H0 = _yaw_mat(S0[1])
        Hb0 = H0.unsqueeze(-3).unsqueeze(-3)
        f_all0 = _physical_matmul(Hb0, wrench_h0[..., :3].unsqueeze(-1)).squeeze(-1)
        n_all0 = _physical_matmul(Hb0, wrench_h0[..., 3:].unsqueeze(-1)).squeeze(-1)
        orig_k0 = P0[:, dyn.cb_idx, :]
        tau_c0 = dyn.dyn.wrenches_from_subspace(Sub0, dyn.cb_idx, torch.zeros_like(orig_k0), f_all0[:, :grp].mean(1), n_all0[:, :grp].mean(1))
        tau0 = tau0 + tau_c0

        D0 = torch.cat((torch.zeros_like(qvel0[..., :6]), kv0 + dyn.dyn.damping), dim=-1)
        A0 = M0 + dt_sub * torch.diag_embed(D0)
        L0, info0 = torch.linalg.cholesky_ex(A0)
        dq0 = torch.cholesky_solve(tau0.unsqueeze(-1), L0).squeeze(-1)
        spd_res = torch.linalg.vector_norm((A0 @ dq0.unsqueeze(-1)).squeeze(-1) - tau0, dim=-1) / torch.linalg.vector_norm(tau0, dim=-1).clamp(min=1e-6)
        diag_L = torch.diagonal(L0, dim1=-2, dim2=-1)
        diag_ratio = diag_L.max(dim=-1).values / diag_L.min(dim=-1).values.clamp(min=1e-12)
        return {
            "dyn_dtype": str(dyn.dyn.dtype),
            "M_dtype": str(M0.dtype),
            "A_dtype": str(A0.dtype),
            "L_dtype": str(L0.dtype),
            "dq_dtype": str(dq0.dtype),
            "model_substeps": nsub,
            "groups_per_substep": grp,
            "spd_backend": "fp32_cached_cholesky_fallback_nv22",
            "batch_size": int(st0.shape[0]),
            "cholesky_info_zero_rate": float((info0 == 0).float().mean().item()),
            "spd_residual_rel_mean": float(spd_res.mean().item()),
            "spd_residual_rel_max": float(spd_res.max().item()),
            "diag_L_ratio_mean": float(diag_ratio.mean().item()),
            "diag_L_ratio_max": float(diag_ratio.max().item()),
            "all_finite": bool(torch.isfinite(dq0).all() and torch.isfinite(spd_res).all()),
        }


def compute_passive_physics_diagnostics(
    dyn: Any,
    rep: Any,
    batch: TensorDict,
    *,
    dt_step: float = 0.02,
    dt_substep: float = 0.005,
    extra_res_bias: torch.Tensor | None = None,
    extra_spin_torque_nm: float = 0.0,
) -> dict[str, Any]:
    """Comprehensive read-only physics diagnostics over a batch of contiguous H-step windows.

    `extra_res_bias` and `extra_spin_torque_nm` are strictly for CPU mutation-testing so tests
    verify that injected residuals / phantom torques increase the measured metrics.
    """
    was_training = dyn.training
    dyn.eval()
    try:
        with torch.no_grad():
            states = batch["state"]
            actions = batch["action"]
            sim_ctx = batch["sim_ctx"][:, 0]
            contacts = batch["contact"]
            B, H, _ = states.shape
            T_steps = H - 1
            nsub = int(dyn.model_substeps)
            grp = D1_SUBSTEPS // nsub
            mg_val = float(dyn.mg.item())

            rep_cur = rep.represent(states[:, 0])
            aux_cur = rep.extract_aux_state(states[:, 0])

            tau_c_list, tau_a_list, tau_r_list = [], [], []
            p_res_lin_l, p_res_ang_l, p_res_leg_l, p_res_wh_l, p_res_tot_l, p_act_l = [], [], [], [], [], []
            gt_n_c_g, pred_n_c_g, pred_n_spin_g, pred_n_perp_g = [], [], [], []
            pred_f_air_l, pred_n_air_l = [], []
            gt_imp_z_l, pred_imp_z_l = [], []
            w_slip_signed_l, w_slip_abs_l = [], []
            err_wrench_step_l, res_norm_step_l, res_lin_step_l, res_ang_step_l, p_res_abs_step_l = [], [], [], [], []

            leg_cols = [6 + j for j in LEG_JOINT_INDICES]
            wh_cols = [6 + j for j in WHEEL_JOINT_INDICES]

            for t in range(T_steps):
                S = dyn._from_rep(rep_cur, aux_cur)
                act_isaac = map_sm_to_isaac_16(actions[:, t].to(dtype=dyn.dyn.dtype))
                target_isaac = dyn.default_q_isaac + dyn.alpha_isaac * act_isaac
                xi_n, mu, com = dyn._denorm_sim_ctx(sim_ctx)
                kin = dyn.dyn.kinematics(S[0], S[1], S[4], com, origin=S[0])
                wrench_h, res = dyn.heads(S, act_isaac, xi_n, mu, kin, kin_origin=S[0])
                if extra_res_bias is not None:
                    res = res + extra_res_bias.to(device=res.device, dtype=res.dtype)

                qvel = dyn.dyn.generalized_velocity(S[1], S[2], S[3], S[5])
                _, _, Sub, P, _ = dyn.dyn.terms_from_kin(kin, qvel)
                act_f = dyn.dyn.actuator_force(S[4], qvel[..., 6:], target_isaac)
                pas_f = dyn.dyn.passive_force(qvel[..., 6:])
                tau_a = torch.cat((torch.zeros_like(qvel[..., :6]), act_f + pas_f), dim=-1)

                H_mat = _yaw_mat(S[1])
                Hb = H_mat.unsqueeze(-3).unsqueeze(-3)
                f_all = _physical_matmul(Hb, wrench_h[..., :3].unsqueeze(-1)).squeeze(-1)  # (B, 4, 4, 3)
                n_all = _physical_matmul(Hb, wrench_h[..., 3:].unsqueeze(-1)).squeeze(-1)  # (B, 4, 4, 3)
                if extra_spin_torque_nm != 0.0:
                    spin_ax = kin[1][:, dyn.cb_idx, :, 2].unsqueeze(1).expand_as(n_all)
                    n_all = n_all + float(extra_spin_torque_nm) * spin_ax

                orig_k = P[:, dyn.cb_idx, :]
                tau_c = dyn.dyn.wrenches_from_subspace(Sub, dyn.cb_idx, torch.zeros_like(orig_k), f_all[:, :grp].mean(1), n_all[:, :grp].mean(1))

                tau_c_list.append(tau_c)
                tau_a_list.append(tau_a)
                tau_r_list.append(res)

                # Dual pairing mechanical power [W] = force [N] * v [m/s] + torque [N·m] * omega [rad/s]
                pq = res * qvel
                p_lin = pq[..., 0:3].sum(dim=-1)
                p_ang = pq[..., 3:6].sum(dim=-1)
                p_leg = pq[..., leg_cols].sum(dim=-1)
                p_wh = pq[..., wh_cols].sum(dim=-1)
                p_tot = pq.sum(dim=-1)
                p_act = (act_f * qvel[..., 6:]).sum(dim=-1)
                p_res_lin_l.append(p_lin)
                p_res_ang_l.append(p_ang)
                p_res_leg_l.append(p_leg)
                p_res_wh_l.append(p_wh)
                p_res_tot_l.append(p_tot)
                p_act_l.append(p_act)

                # Contact labels for step t: (B, 4, 4, 13)
                lab = contacts[:, t].reshape(B, D1_SUBSTEPS, len(D1_CONTACT_GROUPS), D1_CONTACT_GROUP_DIM)
                lab = lab.index_select(-2, dyn.label_idx_t)
                gt_found = lab[..., 0] > 0.5
                gt_f = lab[..., 1:4]
                gt_nc = lab[..., 4:7]
                gt_c = lab[..., 7:10]
                gt_orig = lab[..., 10:13]
                gt_no = gt_nc + torch.cross((gt_c - gt_orig) * gt_found.float().unsqueeze(-1), gt_f, dim=-1)

                n_pred_at_c = n_all - torch.cross(gt_c - gt_orig, f_all, dim=-1)
                a_spin_w = kin[1][:, dyn.cb_idx, :, 2].unsqueeze(1).expand_as(n_pred_at_c)
                spin_proj = (n_pred_at_c * a_spin_w).sum(dim=-1)
                perp_vec = n_pred_at_c - spin_proj.unsqueeze(-1) * a_spin_w

                if gt_found.any():
                    gt_n_c_g.append(gt_nc[gt_found])
                    pred_n_c_g.append(n_pred_at_c[gt_found])
                    pred_n_spin_g.append(spin_proj[gt_found])
                    pred_n_perp_g.append(perp_vec[gt_found])
                air = ~gt_found
                if air.any():
                    pred_f_air_l.append(f_all[air])
                    pred_n_air_l.append(n_all[air])

                # Substep impulse over 4 x 5 ms [N·s]
                gt_imp_z_l.append((gt_f[..., 2] * dt_substep).sum(dim=1))
                pred_imp_z_l.append((f_all[..., 2] * dt_substep).sum(dim=1))

                # Approximate wheel contact-patch slip work [J] using body-origin velocities
                v_base_w = S[2]
                w_base_w = _physical_matmul(S[1], S[3].unsqueeze(-1)).squeeze(-1)
                r_bw = P[:, dyn.cb_idx, :]  # origin is S[0]
                v_wh_w = v_base_w.unsqueeze(1) + torch.cross(w_base_w.unsqueeze(1).expand_as(r_bw), r_bw, dim=-1)
                w_wh_w = w_base_w.unsqueeze(1) + a_spin_w[:, 0] * qvel[:, wh_cols].unsqueeze(-1)
                r_cw = (gt_c - gt_orig) * gt_found.float().unsqueeze(-1)
                v_patch = v_wh_w.unsqueeze(1) + torch.cross(w_wh_w.unsqueeze(1).expand_as(r_cw), r_cw, dim=-1)
                p_slip_xy = (gt_f[..., :2] * v_patch[..., :2]).sum(dim=-1) * gt_found.float()
                w_slip_signed_l.append((p_slip_xy * dt_substep).sum(dim=(1, 2)))
                w_slip_abs_l.append((p_slip_xy.abs() * dt_substep).sum(dim=(1, 2)))

                # Per-sample wrench error vs residual contribution (correlation inputs)
                ef = (f_all - gt_f) / dyn.mg
                en = (n_all - gt_no) / (dyn.mg * 0.1)
                err_w_norm = torch.cat((ef, en), dim=-1).square().mean(dim=(1, 2, 3)).sqrt()
                err_wrench_step_l.append(err_w_norm)
                res_norm_step_l.append(res.norm(dim=-1))
                res_lin_step_l.append(res[..., 0:3].norm(dim=-1))
                res_ang_step_l.append(res[..., 3:6].norm(dim=-1))
                p_res_abs_step_l.append(p_tot.abs())

                # Roll forward 1 step
                S1 = dyn.integrate(S, target_isaac, com, wrench_h, res, return_aux=False, kin0=kin, kin0_centered=True)
                aux_cur, rep_cur = dyn._to_rep(S1)

            tc = torch.stack(tau_c_list, dim=1)
            ta = torch.stack(tau_a_list, dim=1)
            tr = torch.stack(tau_r_list, dim=1)

            def _rms(x: torch.Tensor) -> float:
                return float(x.square().mean().sqrt().item())

            pr_tot = torch.stack(p_res_tot_l, dim=1)
            pr_act = torch.stack(p_act_l, dim=1)
            w_res_signed = (pr_tot * dt_step).sum(dim=1)
            w_res_abs = (pr_tot.abs() * dt_step).sum(dim=1)
            w_act_abs = (pr_act.abs() * dt_step).sum(dim=1)

            gt_iz = torch.stack(gt_imp_z_l, dim=1)
            pr_iz = torch.stack(pred_imp_z_l, dim=1)
            ws_s = torch.stack(w_slip_signed_l, dim=1).sum(dim=1)
            ws_a = torch.stack(w_slip_abs_l, dim=1).sum(dim=1)

            ew_np = torch.cat(err_wrench_step_l).cpu().numpy()
            rn_np = torch.cat(res_norm_step_l).cpu().numpy()
            rl_np = torch.cat(res_lin_step_l).cpu().numpy()
            ra_np = torch.cat(res_ang_step_l).cpu().numpy()
            pa_np = torch.cat(p_res_abs_step_l).cpu().numpy()

            return {
                "schema": "d1-m3e2-passive-physics-diag-v1",
                "horizon_steps": T_steps,
                "batch_size": B,
                "generalized_force_decomposition": {
                    "base_lin_N": {
                        "contact_rms": round(_rms(tc[..., 0:3]), 4),
                        "residual_rms": round(_rms(tr[..., 0:3]), 4),
                        "residual_over_mg": round(_rms(tr[..., 0:3]) / mg_val, 5),
                        "res_over_contact_ratio": round(_rms(tr[..., 0:3]) / max(_rms(tc[..., 0:3]), 1e-6), 5),
                    },
                    "base_ang_Nm": {
                        "contact_rms": round(_rms(tc[..., 3:6]), 4),
                        "residual_rms": round(_rms(tr[..., 3:6]), 4),
                        "res_over_contact_ratio": round(_rms(tr[..., 3:6]) / max(_rms(tc[..., 3:6]), 1e-6), 5),
                    },
                    "leg_joints_12_Nm": {
                        "contact_rms": round(_rms(tc[..., leg_cols]), 4),
                        "actuator_rms": round(_rms(ta[..., leg_cols]), 4),
                        "residual_rms": round(_rms(tr[..., leg_cols]), 4),
                        "res_over_actuator_ratio": round(_rms(tr[..., leg_cols]) / max(_rms(ta[..., leg_cols]), 1e-6), 5),
                    },
                    "wheel_joints_4_Nm": {
                        "contact_rms": round(_rms(tc[..., wh_cols]), 4),
                        "actuator_rms": round(_rms(ta[..., wh_cols]), 4),
                        "residual_rms": round(_rms(tr[..., wh_cols]), 4),
                        "res_over_actuator_ratio": round(_rms(tr[..., wh_cols]) / max(_rms(ta[..., wh_cols]), 1e-6), 5),
                    },
                },
                "residual_power_and_work": {
                    "p_res_base_lin_abs_mean_W": round(float(torch.stack(p_res_lin_l).abs().mean().item()), 4),
                    "p_res_base_ang_abs_mean_W": round(float(torch.stack(p_res_ang_l).abs().mean().item()), 4),
                    "p_res_leg_abs_mean_W": round(float(torch.stack(p_res_leg_l).abs().mean().item()), 4),
                    "p_res_wheel_abs_mean_W": round(float(torch.stack(p_res_wh_l).abs().mean().item()), 4),
                    "p_res_total_signed_mean_W": round(float(pr_tot.mean().item()), 4),
                    "p_res_total_rms_W": round(_rms(pr_tot), 4),
                    "p_act_abs_mean_W": round(float(pr_act.abs().mean().item()), 4),
                    "cum_work_res_signed_mean_J": round(float(w_res_signed.mean().item()), 5),
                    "cum_work_res_abs_mean_J": round(float(w_res_abs.mean().item()), 5),
                    "cum_work_act_abs_mean_J": round(float(w_act_abs.mean().item()), 5),
                    "work_res_over_act_abs_ratio": round(float(w_res_abs.mean().item() / max(w_act_abs.mean().item(), 1e-6)), 5),
                },
                "wheel_phantom_torque_and_airborne": {
                    "gt_n_c_rms_nm": round(_rms(torch.cat(gt_n_c_g)), 5) if gt_n_c_g else 0.0,
                    "pred_n_at_c_rms_nm": round(_rms(torch.cat(pred_n_c_g)), 5) if pred_n_c_g else 0.0,
                    "pred_n_at_c_spin_axis_rms_nm": round(_rms(torch.cat(pred_n_spin_g)), 5) if pred_n_spin_g else 0.0,
                    "pred_n_at_c_perp_rms_nm": round(_rms(torch.cat(pred_n_perp_g)), 5) if pred_n_perp_g else 0.0,
                    "pred_f_airborne_rms_n": round(_rms(torch.cat(pred_f_air_l)), 4) if pred_f_air_l else 0.0,
                    "pred_n_airborne_rms_nm": round(_rms(torch.cat(pred_n_air_l)), 5) if pred_n_air_l else 0.0,
                },
                "contact_impulse_and_slip_work": {
                    "gt_impulse_z_mean_ns": round(float(gt_iz.mean().item()), 5),
                    "pred_impulse_z_mean_ns": round(float(pr_iz.mean().item()), 5),
                    "impulse_z_err_rms_ns": round(_rms(pr_iz - gt_iz), 5),
                    "slip_work_signed_mean_J": round(float(ws_s.mean().item()), 5),
                    "slip_work_abs_mean_J": round(float(ws_a.mean().item()), 5),
                },
                "contact_error_vs_residual_correlation": {
                    "n_samples": int(ew_np.size),
                    "wrench_err_vs_res_norm": {"pearson_r": round(_safe_pearson(ew_np, rn_np), 4), "spearman_rho": round(_safe_spearman(ew_np, rn_np), 4)},
                    "wrench_err_vs_res_base_lin": {"pearson_r": round(_safe_pearson(ew_np, rl_np), 4), "spearman_rho": round(_safe_spearman(ew_np, rl_np), 4)},
                    "wrench_err_vs_res_base_ang": {"pearson_r": round(_safe_pearson(ew_np, ra_np), 4), "spearman_rho": round(_safe_spearman(ew_np, ra_np), 4)},
                    "wrench_err_vs_p_res_abs": {"pearson_r": round(_safe_pearson(ew_np, pa_np), 4), "spearman_rho": round(_safe_spearman(ew_np, pa_np), 4)},
                },
                "all_finite": bool(
                    torch.isfinite(tc).all()
                    and torch.isfinite(ta).all()
                    and torch.isfinite(tr).all()
                    and torch.isfinite(pr_tot).all()
                ),
            }
    finally:
        dyn.train(was_training)


def compute_substep_impulse_and_slip_work(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """Read-only contact impulse & slip work directly from a 200 Hz `.npz` trajectory archive."""
    dt = float(arrays.get("dt_s", 0.005))
    found = arrays["contact_found"][:, :, :4] > 0.5  # (T, E, 4)
    f_w = arrays["contact_force_w"][:, :, :4, :]  # (T, E, 4, 3)
    c_pos = arrays["contact_pos_w"][:, :, :4, :]
    orig = arrays["link_origin_w"][:, :, :4, :]
    v_w = arrays["wheel_body_lin_vel_w"]
    w_w = arrays["wheel_body_ang_vel_w"]
    r = (c_pos - orig) * found[..., None]
    v_patch = v_w + np.cross(w_w, r)
    p_slip_xy = np.sum(f_w[..., :2] * v_patch[..., :2], axis=-1) * found
    imp_z_per_env_wheel = np.sum(f_w[..., 2] * dt, axis=0)  # (E, 4) N·s
    imp_xy_per_env_wheel = np.sum(np.linalg.norm(f_w[..., :2], axis=-1) * dt, axis=0)
    slip_work_signed_env = np.sum(p_slip_xy * dt, axis=(0, 2))  # (E,) J
    slip_work_abs_env = np.sum(np.abs(p_slip_xy) * dt, axis=(0, 2))
    return {
        "schema": "d1-m3e2-substep-impulse-slip-work-v1",
        "num_substeps": int(f_w.shape[0]),
        "num_envs": int(f_w.shape[1]),
        "duration_s": round(float(f_w.shape[0] * dt), 4),
        "impulse_z_per_env_wheel_mean_ns": round(float(imp_z_per_env_wheel.mean()), 4),
        "impulse_z_per_env_wheel_max_ns": round(float(imp_z_per_env_wheel.max()), 4),
        "impulse_xy_per_env_wheel_mean_ns": round(float(imp_xy_per_env_wheel.mean()), 4),
        "slip_work_signed_mean_J": round(float(slip_work_signed_env.mean()), 4),
        "slip_work_abs_mean_J": round(float(slip_work_abs_env.mean()), 4),
        "slip_work_abs_max_J": round(float(slip_work_abs_env.max()), 4),
        "slip_power_abs_rms_W": round(float(np.sqrt(np.mean(p_slip_xy ** 2))), 4),
        "wheel_names": list(D1_CONTACT_BODIES),
    }


def run_d1_phys_l2_l3_l4_cpu_check(
    stack: dict[str, Any],
    eval_npz_path: Path,
    out_dir: Path,
    *,
    device: str = "cpu",
) -> dict[str, Any]:
    """Reuse frozen L2/L3/L4 diagnostic functions directly on `D1PhysDynamics` (zero duplication)."""
    from scripts.d1_loco.sm_native_5d.rewards import NativeW0WheelKinematics

    l2 = run_l2_wm_self_rollout(stack, eval_npz_path, out_dir, horizons=(1, 4), device=device)
    data = np.load(eval_npz_path, allow_pickle=False)
    fs0 = torch.from_numpy(data["full_state"][0, :2]).to(device=device, dtype=torch.float32)
    act_seq = torch.from_numpy(data["action"][:4, :2]).transpose(0, 1).to(device=device, dtype=torch.float32)
    cmd0 = torch.from_numpy(data["command"][0, :2]).to(device=device, dtype=torch.float32)
    ctx0 = torch.from_numpy(data["sim_ctx"][0, :2]).to(device=device, dtype=torch.float32)
    prev_a0 = torch.zeros_like(act_seq[:, 0])
    wm_env = stack["wm_env"]
    fk_mod = NativeW0WheelKinematics().to(device=device, dtype=torch.float32)

    l3 = compute_wm_action_and_state_jacobians(
        dynamics=stack["dynamics"],
        representation=stack["representation"],
        actor=None,
        init_full_state=fs0,
        init_prev_action=prev_a0,
        init_cmd=cmd0,
        init_sim_ctx=ctx0,
        open_loop_actions=act_seq,
        soft_limits=wm_env._soft_limits,
        reward_cfg=wm_env.reward_cfg,
        fk_mod=fk_mod,
        action_limits=stack["action_limits"],
        horizon=4,
        closed_loop=False,
    )
    start_td = TensorDict(
        {"state": fs0, "prev_action": prev_a0, "command": cmd0, "sim_ctx": ctx0},
        batch_size=[fs0.shape[0]],
        device=device,
    )
    grad_wm, gnorm = compute_actor_param_directional_grad_wm(
        wm_env=wm_env, actor=stack["actor"], start_batch=start_td, horizon=4
    )

    def _eval_wm_ret(act_mod: torch.nn.Module) -> float:
        with torch.no_grad():
            obs = wm_env.reset(start_td)
            ret = torch.zeros(obs.shape[0], device=obs.device, dtype=torch.float32)
            for _ in range(4):
                obs, r, _ = wm_env.step(act_mod(obs))
                ret = ret + r
            return float(ret.mean().item())

    l4 = run_l4_temporary_perturbation_probe(
        actor=stack["actor"],
        grad_wm_dict=grad_wm,
        eval_return_fn=_eval_wm_ret,
        alphas=(1e-4,),
    )
    return {
        "schema": "d1-m3e2-l2-l3-l4-smoke-v1",
        "l2_h1_vb_rmse": l2["horizons"]["H1"]["v_b_rmse_m_s"],
        "l2_h4_vb_rmse": l2["horizons"]["H4"]["v_b_rmse_m_s"],
        "l3_reward_grad_finite": bool(np.isfinite(l3["reward_grad_a0"]).all()),
        "l3_state_jac_finite": bool(np.isfinite(l3["state_jac_key4"]).all()),
        "l3_reward_grad_norm": float(np.linalg.norm(l3["reward_grad_a0"])),
        "l4_wm_actor_grad_norm": gnorm,
        "l4_status": l4.get("status", "OK"),
        "l4_bit_exact_restored": bool(l4.get("restore_max_abs_diff", 1.0) == 0.0),
    }
