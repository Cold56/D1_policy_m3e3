"""M2 revised multi-scale L3 physical gradient probe & conditional L4 transfer probe.

Strictly separates:
  1. Off-policy zero-action impulse baseline (Track A, matches M1 control).
  2. On-policy closed-loop trajectory perturbation (Track B, real frozen u1800 states).
  3. Open-loop action-sequence grad vs closed-loop policy grad (re-evaluating frozen actor).
  4. State Jacobian (d s_H / d a_0) vs reward grad (d R_H / d a_0) vs Actor parameter
     directional derivative (grad_theta J . dtheta).
  5. Multi-scale eps in (0.005, 0.02, 0.05) across H in (1, 4, 8, 12) for noise & contact sensitivity.
  6. Conditional L4 temporary parameter perturbation transfer (+alpha*g_WM, -alpha*g_WM, random)
     with exact zero-mutation weight restoration assertion and separated `l4_probe_param_steps`
     accounting (`formal_actor_updates` ALWAYS stays 0!).
"""
from __future__ import annotations

import copy
from typing import Any, Callable

import numpy as np
import torch
from tensordict import TensorDict

from .interface import STEP_DT
from .rewards import NativeW0WheelKinematics, compute_native_5d_wm_reward

L3_EPS_SCALES: tuple[float, ...] = (0.005, 0.02, 0.05)
STATE_JAC_KEY_CHANNELS: tuple[str, ...] = ("z", "vx_b", "vy_b", "wz_b")
STATE_JAC_KEY_COLS: tuple[int, ...] = (0, 4, 5, 9)


def eps_key(eps: float) -> str:
    """Canonical dictionary key for multi-scale FD perturbations (e.g. 'eps_0.0050')."""
    return f"eps_{float(eps):.4f}"


def _parse_eps_key(k: str) -> float:
    s = str(k).strip()
    if s.startswith("eps_"):
        s = s[4:]
    return float(s)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).reshape(-1)
    bf = np.asarray(b, dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).reshape(-1)
    bf = np.asarray(b, dtype=np.float64).reshape(-1)
    if af.size < 3 or np.std(af) < 1e-12 or np.std(bf) < 1e-12:
        return 0.0
    ra = np.argsort(np.argsort(af)).astype(np.float64)
    rb = np.argsort(np.argsort(bf)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    return float(np.dot(ra, rb) / denom) if denom > 0.0 else 0.0


def _sign_agree(a: np.ndarray, b: np.ndarray, thresh: float = 1e-6) -> float:
    af = np.asarray(a, dtype=np.float64).reshape(-1)
    bf = np.asarray(b, dtype=np.float64).reshape(-1)
    m = np.abs(bf) > thresh
    return float(np.mean(np.sign(af[m]) == np.sign(bf[m]))) if bool(m.any()) else 0.0


def compare_grad_pair(g_wm: np.ndarray, g_phys: np.ndarray) -> dict[str, Any]:
    """Compare WM autodiff vs physical FD vectors without conflating norms or axes."""
    n_wm = float(np.linalg.norm(g_wm))
    n_ph = float(np.linalg.norm(g_phys))
    out: dict[str, Any] = {
        "overall_cos": _cosine(g_wm, g_phys),
        "spearman": _spearman(g_wm, g_phys),
        "sign_agreement": _sign_agree(g_wm, g_phys),
        "norm_wm": n_wm,
        "norm_phys": n_ph,
        "norm_ratio_wm_over_phys": float(n_wm / max(1e-12, n_ph)),
    }
    if g_wm.ndim == 2 and g_wm.shape[1] == 16 and g_phys.shape == g_wm.shape:
        out["leg12_cos"] = _cosine(g_wm[:, :12], g_phys[:, :12])
        out["wheel4_cos"] = _cosine(g_wm[:, 12:], g_phys[:, 12:])
    return out


def compare_grad_pair_masked(
    g_wm: np.ndarray,
    g_phys: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    centered_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare WM AD vs physical FD separately on all valid dims and centered-only interior dims.

    Handles both reward-grad `(R, 16)` and state-Jacobian `(R, 4, 16)` arrays.
    """
    gw = np.asarray(g_wm, dtype=np.float64)
    gp = np.asarray(g_phys, dtype=np.float64)
    if valid_mask is None:
        vm = np.ones_like(gp, dtype=bool)
    else:
        vm_arr = np.asarray(valid_mask, dtype=bool)
        if gp.ndim == 3 and vm_arr.ndim == 2 and vm_arr.shape == (gp.shape[0], gp.shape[2]):
            vm_arr = vm_arr[:, None, :]
        vm = np.broadcast_to(vm_arr, gp.shape)
    if centered_mask is None:
        cm = vm
    else:
        cm_arr = np.asarray(centered_mask, dtype=bool)
        if gp.ndim == 3 and cm_arr.ndim == 2 and cm_arr.shape == (gp.shape[0], gp.shape[2]):
            cm_arr = cm_arr[:, None, :]
        cm = np.broadcast_to(cm_arr, gp.shape) & vm

    def _masked_metrics(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
        if not bool(mask.any()):
            return {"n_entries": 0, "overall_cos": 0.0, "spearman": 0.0, "sign_agreement": 0.0, "norm_wm": 0.0, "norm_phys": 0.0, "norm_ratio_wm_over_phys": 0.0}
        m_out = compare_grad_pair(a[mask], b[mask])
        m_out["n_entries"] = int(mask.sum())
        if a.ndim == 2 and a.shape[1] == 16:
            ml = mask[:, :12]
            mw = mask[:, 12:]
            m_out["leg12_cos"] = _cosine(a[:, :12][ml], b[:, :12][ml]) if bool(ml.any()) else 0.0
            m_out["wheel4_cos"] = _cosine(a[:, 12:][mw], b[:, 12:][mw]) if bool(mw.any()) else 0.0
        return m_out

    out: dict[str, Any] = {
        "all_valid": _masked_metrics(gw, gp, vm),
        "centered_only": _masked_metrics(gw, gp, cm),
    }
    if gw.ndim == 3 and gw.shape[1] == len(STATE_JAC_KEY_CHANNELS):
        per_ch: dict[str, dict[str, Any]] = {}
        for ci, cn in enumerate(STATE_JAC_KEY_CHANNELS):
            per_ch[cn] = _masked_metrics(gw[:, ci, :], gp[:, ci, :], vm[:, ci, :])
        out["per_channel_all_valid"] = per_ch
    return out


def compute_effective_fd_grad(
    val_pos: np.ndarray,
    val_neg: np.ndarray,
    u0: np.ndarray,
    u_pos: np.ndarray,
    u_neg: np.ndarray,
    eps: float,
    *,
    tol: float = 1e-6,
    min_du: float = 1e-7,
) -> dict[str, Any]:
    """Compute FD derivative using EXACT effective perturbation amplitude `du = u_pos - u_neg`.

    Never divides asymmetrically clamped boundary differences (e.g. RL wheel saturated at -6.0)
    by `2 * eps`. Explicitly classifies every `(regime, dim)` as centered, one_sided_pos,
    one_sided_neg, asymmetric_both, or degenerate.

    Supports:
      - scalar outputs per dim: `val_pos, val_neg` shape `(R, 16)`
      - vector outputs per dim: `val_pos, val_neg` shape `(R, D, 16)`
    """
    vp = np.asarray(val_pos, dtype=np.float64)
    vn = np.asarray(val_neg, dtype=np.float64)
    u0a = np.asarray(u0, dtype=np.float64)
    upa = np.asarray(u_pos, dtype=np.float64)
    una = np.asarray(u_neg, dtype=np.float64)
    if u0a.shape != upa.shape or u0a.shape != una.shape:
        raise ValueError(f"u0/u_pos/u_neg shape mismatch: {u0a.shape}, {upa.shape}, {una.shape}")
    du = upa - una
    d_pos = upa - u0a
    d_neg = u0a - una
    full_pos = np.abs(d_pos - float(eps)) <= tol
    full_neg = np.abs(d_neg - float(eps)) <= tol
    valid_2d = du > min_du
    centered_2d = valid_2d & full_pos & full_neg
    one_sided_pos_2d = valid_2d & (~full_neg) & (d_neg <= tol) & full_pos
    one_sided_neg_2d = valid_2d & (~full_pos) & (d_pos <= tol) & full_neg
    asym_both_2d = valid_2d & (~centered_2d) & (~one_sided_pos_2d) & (~one_sided_neg_2d)
    degen_2d = ~valid_2d

    if vp.ndim == 2:
        du_bc = du
        valid_bc = valid_2d
    elif vp.ndim == 3 and vp.shape[0] == u0a.shape[0] and vp.shape[2] == u0a.shape[1]:
        du_bc = du[:, None, :]
        valid_bc = valid_2d[:, None, :]
    else:
        raise ValueError(f"Unsupported val_pos shape {vp.shape} for u0 shape {u0a.shape}")

    grad = np.zeros_like(vp, dtype=np.float64)
    np.divide(vp - vn, du_bc, out=grad, where=valid_bc)
    sat_coords = [[int(r), int(c)] for r, c in np.argwhere(~centered_2d)]
    return {
        "grad": grad,
        "effective_du": du,
        "centered_mask": centered_2d,
        "valid_mask": valid_2d,
        "saturation_stats": {
            "eps_nominal": float(eps),
            "n_total": int(u0a.size),
            "n_centered": int(centered_2d.sum()),
            "n_one_sided_pos": int(one_sided_pos_2d.sum()),
            "n_one_sided_neg": int(one_sided_neg_2d.sum()),
            "n_asymmetric_both": int(asym_both_2d.sum()),
            "n_degenerate": int(degen_2d.sum()),
            "centered_frac": float(centered_2d.mean()),
            "min_effective_du": float(du[valid_2d].min()) if bool(valid_2d.any()) else 0.0,
            "max_effective_du": float(du[valid_2d].max()) if bool(valid_2d.any()) else 0.0,
            "saturated_indices": sat_coords,
        },
    }


def compute_multiscale_consistency(
    grads_by_eps: dict[str, np.ndarray],
    *,
    common_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Quantify finite-difference step-size sensitivity (noise vs contact-switching)."""
    keys = sorted(grads_by_eps.keys(), key=_parse_eps_key)
    pairs: dict[str, dict[str, float]] = {}
    for i in range(len(keys) - 1):
        k1, k2 = keys[i], keys[i + 1]
        g1, g2 = np.asarray(grads_by_eps[k1], dtype=np.float64), np.asarray(grads_by_eps[k2], dtype=np.float64)
        if common_mask is not None:
            m_arr = np.asarray(common_mask, dtype=bool)
            if g1.ndim == 3 and m_arr.ndim == 2 and m_arr.shape == (g1.shape[0], g1.shape[2]):
                m_arr = m_arr[:, None, :]
            m = np.broadcast_to(m_arr, g1.shape)
            v1, v2 = (g1[m], g2[m]) if bool(m.any()) else (np.zeros(1), np.zeros(1))
        else:
            v1, v2 = g1, g2
        pairs[f"{k1}_vs_{k2}"] = {
            "cos": _cosine(v1, v2),
            "rel_l2": float(np.linalg.norm(v1 - v2) / max(1e-12, np.linalg.norm(v2))),
            "sign_agreement": _sign_agree(v1, v2),
        }
    return pairs


def replicate_branch_states_with_origins(
    *,
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    ctrl: torch.Tensor,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    prev_prev_action: torch.Tensor,
    cmd: torch.Tensor,
    src_ids: torch.Tensor,
    origins: torch.Tensor,
    repeats: int = 32,
    episode_length_buf: torch.Tensor | None = None,
    act: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Clone `src_ids` simulator states across `len(src_ids) * repeats` envs with origin translation.

    CRITICAL: `qpos[:, 0:3]` is in WORLD coordinates including `origins[src_id]`.
    Without subtracting `src_origins` and adding `dst_origins`, replicated envs spawn on top of
    `src_id` and corrupt `root_pos_w - env_origins[dst]`!
    """
    n_needed = int(src_ids.numel()) * int(repeats)
    src_orig = origins[src_ids].repeat_interleave(repeats, dim=0)
    dst_orig = origins[:n_needed]

    q_rep = qpos[src_ids].repeat_interleave(repeats, dim=0).clone()
    q_rep[:, 0:3] = q_rep[:, 0:3] - src_orig + dst_orig

    out: dict[str, torch.Tensor] = {
        "qpos": q_rep,
        "qvel": qvel[src_ids].repeat_interleave(repeats, dim=0).clone(),
        "ctrl": ctrl[src_ids].repeat_interleave(repeats, dim=0).clone(),
        "action": action[src_ids].repeat_interleave(repeats, dim=0).clone(),
        "prev_action": prev_action[src_ids].repeat_interleave(repeats, dim=0).clone(),
        "prev_prev_action": prev_prev_action[src_ids].repeat_interleave(repeats, dim=0).clone(),
        "cmd": cmd[src_ids].repeat_interleave(repeats, dim=0).clone(),
    }
    if episode_length_buf is not None:
        out["episode_length_buf"] = episode_length_buf[src_ids].repeat_interleave(repeats, dim=0).clone()
    if act is not None and act.numel() > 0:
        out["act"] = act[src_ids].repeat_interleave(repeats, dim=0).clone()
    return out


def aggregate_l3_horizon_result(
    *,
    wm_reward_grad: np.ndarray,
    wm_state_jac_key4: np.ndarray,
    fd_by_eps: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Production aggregator for one L3 `(track, horizon)` block.

    Guarantees canonical `eps_key` schema across reward grads, state Jacobians, saturation counts,
    and multiscale FD consistency.
    """
    rew_vs_wm: dict[str, Any] = {}
    jac_vs_wm: dict[str, Any] = {}
    sat_by_eps: dict[str, Any] = {}
    rew_grads: dict[str, np.ndarray] = {}
    jac_grads: dict[str, np.ndarray] = {}
    common_centered: np.ndarray | None = None

    for k in sorted(fd_by_eps.keys(), key=_parse_eps_key):
        entry = fd_by_eps[k]
        rew_fd = entry["reward_fd"]
        jac_fd = entry["state_jac_fd"]
        rew_grads[k] = rew_fd["grad"]
        jac_grads[k] = jac_fd["grad"]
        sat_by_eps[k] = rew_fd["saturation_stats"]
        rew_vs_wm[k] = compare_grad_pair_masked(
            wm_reward_grad, rew_fd["grad"],
            valid_mask=rew_fd["valid_mask"], centered_mask=rew_fd["centered_mask"],
        )
        jac_vs_wm[k] = compare_grad_pair_masked(
            wm_state_jac_key4, jac_fd["grad"],
            valid_mask=jac_fd["valid_mask"], centered_mask=jac_fd["centered_mask"],
        )
        common_centered = rew_fd["centered_mask"] if common_centered is None else (common_centered & rew_fd["centered_mask"])

    return {
        "reward_grad_vs_wm": rew_vs_wm,
        "state_jacobian_key4_vs_wm": jac_vs_wm,
        "state_jacobian_channels": list(STATE_JAC_KEY_CHANNELS),
        "saturation_by_eps": sat_by_eps,
        "multiscale_reward_fd_consistency": compute_multiscale_consistency(rew_grads) if len(rew_grads) > 1 else {},
        "multiscale_reward_fd_consistency_centered": (
            compute_multiscale_consistency(rew_grads, common_mask=common_centered) if len(rew_grads) > 1 else {}
        ),
        "multiscale_state_jac_fd_consistency": compute_multiscale_consistency(jac_grads) if len(jac_grads) > 1 else {},
        "wm_reward_grad_norm": float(np.linalg.norm(wm_reward_grad)),
        "wm_state_jac_norm": float(np.linalg.norm(wm_state_jac_key4)),
    }


def compute_wm_action_and_state_jacobians(
    *,
    dynamics: Any,
    representation: Any,
    actor: Any | None,
    init_full_state: torch.Tensor,
    init_prev_action: torch.Tensor,
    init_cmd: torch.Tensor,
    init_sim_ctx: torch.Tensor,
    open_loop_actions: torch.Tensor | None,
    soft_limits: torch.Tensor,
    reward_cfg: Any,
    fk_mod: NativeW0WheelKinematics,
    action_limits: tuple[torch.Tensor, torch.Tensor],
    horizon: int,
    closed_loop: bool,
    gamma: float = 0.99,
    a0_applied: torch.Tensor | None = None,
) -> dict[str, np.ndarray]:
    """Exact WM autodiff returning BOTH reward grad `dR_H/da_0` and state Jacobian `d s_H / d a_0`.

    - `closed_loop=False`: holds `open_loop_actions[t]` (or zeros if None) for t>=1.
    - `closed_loop=True`: re-evaluates frozen `actor` at each imagined state for t>=1.
    - When `a0_applied` is provided, differentiates directly w.r.t. the exact applied action
      vector (without re-clamping at `t=0`) so boundary dims retain their local inward sensitivity
      to match `compute_effective_fd_grad`.
    """
    B = init_full_state.shape[0]
    dev = init_full_state.device
    lo_a, hi_a = action_limits
    if a0_applied is not None:
        a0_ref = a0_applied.detach().clone()
    else:
        a0_ref = (
            open_loop_actions[:, 0].detach().clone()
            if (open_loop_actions is not None and not closed_loop)
            else (
                actor(
                    TensorDict(
                        {
                            "history": representation.compute_actor_sensor(
                                representation.represent(init_full_state),
                                init_sim_ctx,
                                aux_state=representation.extract_aux_state(init_full_state),
                                joint_state=representation.joint_state(representation.represent(init_full_state)),
                                last_action=init_prev_action,
                                noisy=False,
                            ).unsqueeze(1),
                            "goal_velocity": init_cmd,
                        },
                        batch_size=[B],
                        device=dev,
                    )
                ).detach().clone()
                if actor is not None
                else torch.zeros((B, 16), device=dev, dtype=torch.float32)
            )
        )
    a0_in = a0_ref.requires_grad_(True)
    rs = representation.represent(init_full_state).detach()
    ax = representation.extract_aux_state(init_full_state).detach()
    prev_a = init_prev_action.detach()
    ret = torch.zeros(B, device=dev, dtype=torch.float32)
    for t in range(horizon):
        if t == 0:
            u = a0_in if (a0_applied is not None) else a0_in.clamp(lo_a, hi_a)
        elif closed_loop:
            assert actor is not None
            sens = representation.compute_actor_sensor(
                rs, init_sim_ctx, aux_state=ax, joint_state=representation.joint_state(rs), last_action=prev_a, noisy=False
            )
            u = actor(TensorDict({"history": sens.unsqueeze(1), "goal_velocity": init_cmd}, batch_size=[B], device=dev)).clamp(lo_a, hi_a)
        else:
            u = (
                open_loop_actions[:, t].detach().clamp(lo_a, hi_a)
                if open_loop_actions is not None
                else torch.zeros((B, 16), device=dev, dtype=torch.float32)
            )
        ax, rs = dynamics(rs, u, ax, init_sim_ctx)
        rate, _ = compute_native_5d_wm_reward(rs, u, prev_a, init_cmd, soft_limits, reward_cfg, fk_mod)
        ret = ret + (gamma ** t) * (rate * STEP_DT)
        prev_a = u

    g_rew = torch.autograd.grad(ret.sum(), a0_in, retain_graph=True)[0].detach().cpu().numpy()
    # Compact state-Jacobian rows for physical key channels: [z(0), vx_b(4), vy_b(5), wz_b(9)]
    key_cols = (0, 4, 5, 9)
    jac_rows = []
    for col in key_cols:
        g_col = torch.autograd.grad(rs[:, col].sum(), a0_in, retain_graph=(col != key_cols[-1]))[0].detach().cpu().numpy()
        jac_rows.append(g_col)
    state_jac = np.stack(jac_rows, axis=1)  # (B, 4, 16)
    return {
        "reward_grad_a0": g_rew,
        "state_jac_key4": state_jac,
        "final_rep_state": rs.detach().cpu().numpy(),
    }


def verify_full_state_restore_parity(
    before: dict[str, torch.Tensor],
    after: dict[str, torch.Tensor],
    *,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Verify exact equality of qpos/qvel/ctrl/action/command after simulator restore."""
    errs: dict[str, float] = {}
    ok = True
    for k in sorted(before.keys()):
        if k not in after:
            errs[k] = float("inf")
            ok = False
            continue
        diff = float((before[k] - after[k]).abs().max().item())
        errs[k] = diff
        if not np.isfinite(diff) or diff > tol:
            ok = False
    return {"passed": ok, "tol": tol, "max_abs_errs": errs}


def compute_actor_param_directional_grad_wm(
    *,
    wm_env: Any,
    actor: torch.nn.Module,
    start_batch: TensorDict,
    horizon: int,
    gamma: float = 0.99,
) -> tuple[dict[str, torch.Tensor], float]:
    """Compute exact WM BPTT actor parameter gradient `d J_WM / d theta` without updating weights."""
    for p in wm_env.dynamics.parameters():
        p.requires_grad_(False)
    actor.zero_grad(set_to_none=True)
    obs = wm_env.reset(start_batch)
    ret = torch.zeros(obs.shape[0], device=obs.device, dtype=torch.float32)
    surv = torch.ones(obs.shape[0], device=obs.device, dtype=torch.float32)
    for t in range(horizon):
        u = actor(obs)
        obs, r, tp = wm_env.step(u)
        ret = ret + (gamma ** t) * surv * r
        surv = surv * (1.0 - tp)
    loss = -ret.mean()
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in actor.named_parameters() if p.grad is not None}
    gnorm = float(torch.sqrt(sum(g.double().pow(2).sum() for g in grads.values())).item())
    actor.zero_grad(set_to_none=True)
    return grads, gnorm


def run_l4_temporary_perturbation_probe(
    *,
    actor: torch.nn.Module,
    grad_wm_dict: dict[str, torch.Tensor],
    eval_return_fn: Callable[[torch.nn.Module], float],
    alphas: tuple[float, ...] = (1e-4, 3e-4),
    seed: int = 2026,
) -> dict[str, Any]:
    """Temporary L4 actor parameter perturbation transfer probe (ZERO permanent weight mutation!).

    Compares normalized step along:
      - `+alpha * (-g_loss)` (WM ascent direction: should INCREASE real return)
      - `-alpha * (-g_loss)` (anti-WM descent direction: control)
      - `+alpha * random_unit` (random orthogonal control)
    Asserts bit-exact restoration of every frozen actor parameter (`max_abs_diff == 0.0`).
    """
    orig_sd = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    # Descent direction of loss = -ret is -grad_loss; normalize globally.
    gnorm = float(torch.sqrt(sum(g.double().pow(2).sum() for g in grad_wm_dict.values())).item())
    if gnorm < 1e-12:
        return {"status": "SKIPPED_ZERO_WM_GRAD", "l4_probe_param_steps": 0, "formal_actor_updates": 0}

    rng = torch.Generator(device="cpu").manual_seed(seed)
    rand_dir: dict[str, torch.Tensor] = {}
    r_sq = 0.0
    for k, g in grad_wm_dict.items():
        rv = torch.randn(g.shape, generator=rng, dtype=torch.float32).to(device=g.device)
        rand_dir[k] = rv
        r_sq += float(rv.double().pow(2).sum().item())
    rnorm = float(np.sqrt(max(1e-24, r_sq)))

    base_ret = float(eval_return_fn(actor))
    probe_steps = 0
    results: dict[str, Any] = {"base_return": base_ret, "by_alpha": {}}

    def _apply_and_eval(direction_dict: dict[str, torch.Tensor], scale: float) -> float:
        nonlocal probe_steps
        with torch.no_grad():
            for n, p in actor.named_parameters():
                p.copy_(orig_sd[n])
                if n in direction_dict:
                    p.add_(direction_dict[n], alpha=scale)
        val = float(eval_return_fn(actor))
        probe_steps += 1
        return val

    try:
        for alpha in alphas:
            ascent_ret = _apply_and_eval(grad_wm_dict, -float(alpha) / gnorm)
            descent_ret = _apply_and_eval(grad_wm_dict, +float(alpha) / gnorm)
            rand_ret = _apply_and_eval(rand_dir, +float(alpha) / rnorm)
            d_asc = ascent_ret - base_ret
            d_desc = descent_ret - base_ret
            d_rand = rand_ret - base_ret
            results["by_alpha"][f"{alpha:.1e}"] = {
                "ascent_ret": ascent_ret,
                "descent_ret": descent_ret,
                "random_ret": rand_ret,
                "delta_ascent": d_asc,
                "delta_descent": d_desc,
                "delta_random": d_rand,
                "ascent_beats_descent": bool(d_asc > d_desc),
                "ascent_beats_random": bool(d_asc > d_rand),
                "positive_transfer": bool(d_asc > 0.0 and d_asc > d_desc and d_asc > d_rand),
            }
    finally:
        with torch.no_grad():
            actor.load_state_dict(orig_sd, strict=True)

    restore_max_diff = max(
        float((v.detach() - orig_sd[k]).abs().max().item()) for k, v in actor.state_dict().items()
    )
    assert restore_max_diff == 0.0, f"L4_FROZEN_WEIGHT_MUTATED: max_abs_diff={restore_max_diff}"
    results.update(
        {
            "status": "COMPLETED",
            "restore_max_abs_diff": restore_max_diff,
            "l4_probe_param_steps": probe_steps,
            "formal_actor_updates": 0,
            "frozen_weights_unchanged": True,
        }
    )
    return results
