"""GPU startup checks, mjlab 5D closed-loop eval, L2 WM rollout, and L3 real-physics FD probe.

All real simulator steps MUST be charged via the passed `bill_fn(steps, kind)` callback
so the cumulative M1 campaign ledger stays exact across train, eval, and L3 probes.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from tensordict import TensorDict

from .env_cfg import pitch_gate_once
from .interface import (
    PROPRIO_54_WHEEL_POS_ZERO_INDICES,
    STEP_DT,
    W0_ACTION_OFFSET_SM,
    W0_ACTION_SCALE_SM,
    W0_DEFAULT_Q_ISAAC,
    W0_WHEEL_RADIUS_M,
    w0_actuator_torques_isaac,
)
from .native_core import Native5DWorldModelEnv
from .rewards import Native5DRewardCfg, NativeW0WheelKinematics, compute_native_5d_wm_reward


def _cosine(a: torch.Tensor | np.ndarray, b: torch.Tensor | np.ndarray) -> float:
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


def _quat_wxyz_to_yaw_pitch_roll(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr, cosr)
    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny, cosy)
    return yaw, pitch, roll


def _read_sensor_force_z(unwrapped: Any, name: str, num_envs: int, device: str) -> torch.Tensor | None:
    try:
        sensor = unwrapped.scene[name]
        f = sensor.data.force
        if f is None:
            return None
        return f[..., 2].to(device=device, dtype=torch.float32)
    except Exception:
        return None


def _read_sensor_force_3d(unwrapped: Any, name: str) -> torch.Tensor | None:
    try:
        return unwrapped.scene[name].data.force
    except Exception:
        return None


def _build_5d_probe_states(device: str, dtype: torch.dtype = torch.float32) -> tuple[list[str], TensorDict]:
    names = ["stand", "crouch", "vx", "vy_pos", "vy_neg", "wz", "pitch", "coupled"]
    regimes = [
        (0.35, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.35, 0.00),
        (0.29, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.28, 0.00),
        (0.35, 0.01, 0.20, 0.00, 0.00, 0.30, 0.00, 0.00, 0.35, 0.00),
        (0.35, 0.00, 0.00, 0.12, 0.00, 0.00, 0.25, 0.00, 0.35, 0.00),
        (0.35, 0.00, 0.00, -0.12, 0.00, 0.00, -0.25, 0.00, 0.35, 0.00),
        (0.35, 0.00, 0.00, 0.00, 0.20, 0.00, 0.00, 0.40, 0.35, 0.00),
        (0.40, 0.04, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.40, 0.05),
        (0.38, 0.03, 0.15, 0.12, -0.15, 0.25, 0.20, -0.25, 0.38, 0.04),
    ]
    B = len(regimes)
    states = torch.zeros((B, 45), device=device, dtype=dtype)
    cmds = torch.zeros((B, 5), device=device, dtype=dtype)
    q0 = torch.tensor(W0_DEFAULT_Q_ISAAC, device=device, dtype=dtype)
    for i, (z, pitch, vx, vy, wz, cvx, cvy, cwz, ch, cp) in enumerate(regimes):
        states[i, 2] = z
        half = 0.5 * pitch
        states[i, 3] = math.cos(half)
        states[i, 5] = math.sin(half)
        states[i, 7:23] = q0
        states[i, 23] = vx
        states[i, 24] = vy
        states[i, 28] = wz
        cmds[i] = torch.tensor([cvx, cvy, cwz, ch, cp], device=device, dtype=dtype)
    td = TensorDict(
        {
            "state": states,
            "prev_action": torch.zeros((B, 16), device=device, dtype=dtype),
            "command": cmds,
            "sim_ctx": torch.zeros((B, 4), device=device, dtype=dtype),
        },
        batch_size=[B],
        device=device,
    )
    return names, td


def run_cuda_startup_checks(
    env: Any,
    stack: dict[str, Any],
    cfg: dict[str, Any],
    *,
    device: str = "cuda:0",
    seed: int = 101,
) -> dict[str, Any]:
    """Zero-env-step launch #1 startup verification:
    1) Real mjlab obs/action layout & wheel-zero masking & action scale/offset parity.
    2) Real dr_level=0 startup DR readback (foot_friction, base_com, encoder_bias/push_robot absent).
    3) Real CUDA TensorCore BF16 vs FP32 gradient check across H in (1, 4, 8, 12).
    """
    unwrapped = env.unwrapped
    obs = env.get_observations()
    actor_obs = obs["actor"]
    full_state = obs["full_state"]
    am = unwrapped.action_manager
    active_terms = list(am.active_terms)

    scales, offsets = [], []
    for tname in active_terms:
        term = am.get_term(tname)
        sc = torch.as_tensor(term.scale, device="cpu", dtype=torch.float32)
        of = torch.as_tensor(term.offset, device="cpu", dtype=torch.float32)
        if sc.ndim > 1:
            sc = sc[0]
        if of.ndim > 1:
            of = of[0]
        scales.append(sc.expand(term.action_dim))
        offsets.append(of.expand(term.action_dim))
    cat_scale = torch.cat(scales, dim=0)
    cat_offset = torch.cat(offsets, dim=0)
    ref_scale = torch.tensor(W0_ACTION_SCALE_SM, dtype=torch.float32)
    ref_offset = torch.tensor(W0_ACTION_OFFSET_SM, dtype=torch.float32)
    scale_max_err = float((cat_scale - ref_scale).abs().max().item())
    offset_max_err = float((cat_offset - ref_offset).abs().max().item())

    wheel_zero_actor_max = float(actor_obs[:, PROPRIO_54_WHEEL_POS_ZERO_INDICES].abs().max().item())
    wheel_zero_full_max = float(full_state[:, (10, 14, 18, 22)].abs().max().item())

    # DR=0 readback directly from mjlab Warp model buffers.
    dr_info: dict[str, Any] = {
        "dr_level_cfg": int(cfg["env"]["dr_level"]),
        "encoder_bias_event_present": "encoder_bias" in unwrapped.cfg.events,
        "push_robot_event_present": "push_robot" in unwrapped.cfg.events,
        "sensors_present": sorted(list(unwrapped.scene.sensors.keys())) if hasattr(unwrapped.scene, "sensors") else [],
    }
    try:
        robot = unwrapped.scene["robot"]
        foot_names = ("FL_foot_collision", "FR_foot_collision", "RL_foot_collision", "RR_foot_collision")
        local_gids = [robot.geom_names.index(n) for n in foot_names if n in robot.geom_names]
        global_gids = [int(robot.indexing.geom_ids[i].item()) for i in local_gids]
        fric = unwrapped.sim.model.geom_friction[:, global_gids, 0].detach().float()
        dr_info["foot_friction_mean"] = float(fric.mean().item())
        dr_info["foot_friction_std"] = float(fric.std().item())
        dr_info["foot_friction_min"] = float(fric.min().item())
        dr_info["foot_friction_max"] = float(fric.max().item())

        base_local = robot.body_names.index("base_link")
        base_global = int(robot.indexing.body_ids[base_local].item())
        ipos = unwrapped.sim.model.body_ipos[:, base_global, :].detach().float()
        dr_info["base_ipos_mean"] = [float(x) for x in ipos.mean(dim=0).tolist()]
        dr_info["base_ipos_std_max"] = float(ipos.std(dim=0).max().item())
    except Exception as exc:
        dr_info["readback_error"] = str(exc)

    layout_ok = (
        tuple(actor_obs.shape[1:]) == (54,)
        and tuple(full_state.shape[1:]) == (45,)
        and active_terms == ["joint_pos", "wheel_vel"]
        and scale_max_err < 1e-5
        and offset_max_err < 1e-5
        and wheel_zero_actor_max == 0.0
        and wheel_zero_full_max == 0.0
        and not dr_info["encoder_bias_event_present"]
        and not dr_info["push_robot_event_present"]
    )
    if int(cfg["env"]["dr_level"]) == 0 and "foot_friction_std" in dr_info:
        layout_ok = layout_ok and dr_info["foot_friction_std"] < 1e-5 and dr_info["base_ipos_std_max"] < 1e-5
        layout_ok = layout_ok and abs(dr_info["foot_friction_mean"] - 1.0) < 1e-4

    # CUDA BF16 vs FP32 real hardware TensorCore gradient check (cloned temporary modules, 0 real steps).
    cuda_grad_rows: dict[str, Any] = {}
    fallback_to_fp32 = False
    fallback_reasons: list[str] = []
    if torch.device(device).type == "cuda" and torch.cuda.is_available():
        rng_cuda = torch.cuda.get_rng_state()
        rng_cpu = torch.get_rng_state()
        try:
            torch.manual_seed(seed + 999)
            dyn_ref = copy.deepcopy(stack["dynamics"]).to(device=device)
            act_ref = copy.deepcopy(stack["actor"]).to(device=device)
            cri_ref = copy.deepcopy(stack["critic"]).to(device=device)
            dyn_bf = copy.deepcopy(dyn_ref)
            act_bf = copy.deepcopy(act_ref)
            cri_bf = copy.deepcopy(cri_ref)

            dyn_ref._amp_dtype = None
            dyn_bf._amp_dtype = torch.bfloat16
            for m in (dyn_ref, dyn_bf, cri_ref, cri_bf):
                m.eval()
                m.requires_grad_(False)
            act_ref.eval()
            act_bf.eval()

            env_ref = Native5DWorldModelEnv(
                dyn_ref, stack["representation"], history_length=int(cfg["interface"]["history_length"]),
                termination_softness=float(cfg.get("termination_softness", 0.05)),
                reward_cfg=stack["wm_env"].reward_cfg,
                soft_joint_pos_limits_isaac=stack["wm_env"]._soft_limits.clone(),
                action_limits=stack["action_limits"],
            )
            env_bf = Native5DWorldModelEnv(
                dyn_bf, stack["representation"], history_length=int(cfg["interface"]["history_length"]),
                termination_softness=float(cfg.get("termination_softness", 0.05)),
                reward_cfg=stack["wm_env"].reward_cfg,
                soft_joint_pos_limits_isaac=stack["wm_env"]._soft_limits.clone(),
                action_limits=stack["action_limits"],
            )
            env_ref.noisy_sensor = False
            env_bf.noisy_sensor = False
            _, probe_td = _build_5d_probe_states(device=device, dtype=torch.float32)

            def _actor_grad(wm_e: Native5DWorldModelEnv, a_m: Any, c_m: Any, H: int, use_bf16: bool) -> tuple[torch.Tensor, float]:
                a_m.zero_grad(set_to_none=True)
                for p in wm_e.dynamics.parameters():
                    p.grad = None
                o = wm_e.reset(probe_td)
                ret = torch.zeros(o.shape[0], device=device, dtype=torch.float32)
                surv = torch.ones(o.shape[0], device=device, dtype=torch.float32)
                for t in range(H):
                    if use_bf16:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            u = a_m(o).float()
                    else:
                        with torch.autocast("cuda", enabled=False):
                            u = a_m(o)
                    o, r, tp = wm_e.step(u)
                    ret = ret + (0.99 ** t) * surv * r
                    surv = surv * (1.0 - tp)
                vh = c_m(o["critic"]).squeeze(-1)
                ret = ret + (0.99 ** H) * surv * vh
                ret.mean().backward()
                g = torch.cat([p.grad.detach().reshape(-1) for p in a_m.parameters() if p.grad is not None])
                wm_g = max((0.0 if p.grad is None else float(p.grad.abs().max().item()) for p in wm_e.dynamics.parameters()), default=0.0)
                return g, wm_g

            for H in (1, 4, 8, 12):
                g32, wm_g32 = _actor_grad(env_ref, act_ref, cri_ref, H, use_bf16=False)
                gbf, wm_gbf = _actor_grad(env_bf, act_bf, cri_bf, H, use_bf16=True)
                fin32 = bool(torch.isfinite(g32).all())
                finbf = bool(torch.isfinite(gbf).all())
                cos = _cosine(gbf.cpu().numpy(), g32.cpu().numpy()) if (fin32 and finbf) else 0.0
                n32 = float(g32.norm().item()) if fin32 else float("nan")
                nbf = float(gbf.norm().item()) if finbf else float("nan")
                rel = float((gbf - g32).norm().item() / max(1e-12, n32)) if (fin32 and finbf) else float("inf")
                ratio = float(nbf / max(1e-12, n32)) if (fin32 and finbf) else float("nan")
                if not finbf:
                    fallback_to_fp32 = True
                    fallback_reasons.append(f"H{H}:nonfinite_bf16_grad")
                elif cos < 0.99:
                    fallback_to_fp32 = True
                    fallback_reasons.append(f"H{H}:cos={cos:.5f}<0.99")
                cuda_grad_rows[f"H{H}"] = {
                    "cos_bf16_vs_fp32": cos,
                    "rel_l2_bf16_vs_fp32": rel,
                    "norm_ratio_bf16_vs_fp32": ratio,
                    "grad_norm_fp32": n32,
                    "grad_norm_bf16": nbf,
                    "finite_fp32": fin32,
                    "finite_bf16": finbf,
                    "frozen_wm_grad_fp32": wm_g32,
                    "frozen_wm_grad_bf16": wm_gbf,
                }
            # CUDA Graph capture smoke on wm_env.step() + backward (catches any CPU->CUDA copy before training!)
            cuda_graph_step_ok = False
            cuda_graph_step_err = ""
            try:
                g_stream = torch.cuda.Stream()
                with torch.cuda.stream(g_stream):
                    o_w = env_bf.reset(probe_td)
                    a_w = torch.zeros((probe_td.shape[0], 16), device=device, dtype=torch.float32, requires_grad=True)
                    _, r_w, tp_w = env_bf.step(a_w)
                    (r_w.mean() + tp_w.mean()).backward()
                torch.cuda.current_stream().wait_stream(g_stream)
                env_bf.rep_state = env_bf.rep_state.detach()
                env_bf.aux_state = env_bf.aux_state.detach()
                env_bf.joint_state = env_bf.joint_state.detach()
                env_bf.last_actions = env_bf.last_actions.detach()
                a_g = torch.zeros((probe_td.shape[0], 16), device=device, dtype=torch.float32, requires_grad=True)
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg, stream=g_stream):
                    _, r_g, tp_g = env_bf.step(a_g)
                    (r_g.mean() + tp_g.mean()).backward()
                del cg, a_g, r_g, tp_g, a_w, r_w, tp_w, o_w
                cuda_graph_step_ok = True
            except Exception as cg_exc:
                cuda_graph_step_err = f"{type(cg_exc).__name__}: {cg_exc}"
            del dyn_ref, act_ref, cri_ref, dyn_bf, act_bf, cri_bf, env_ref, env_bf
            torch.cuda.empty_cache()
        finally:
            torch.set_rng_state(rng_cpu)
            torch.cuda.set_rng_state(rng_cuda)
    else:
        cuda_graph_step_ok = False
        cuda_graph_step_err = "NOT_CUDA"

    return {
        "schema": "d1-sm-native-5d-m1-startup-checks-v1",
        "layout_and_dr_passed": bool(layout_ok),
        "cuda_graph_step_ok": bool(cuda_graph_step_ok),
        "cuda_graph_step_error": cuda_graph_step_err,
        "actor_obs_shape": list(actor_obs.shape),
        "full_state_shape": list(full_state.shape),
        "active_action_terms": active_terms,
        "action_scale_max_err": scale_max_err,
        "action_offset_max_err": offset_max_err,
        "wheel_zero_actor_max_abs": wheel_zero_actor_max,
        "wheel_zero_full_max_abs": wheel_zero_full_max,
        "dr_readback": dr_info,
        "cuda_bf16_vs_fp32_grad": cuda_grad_rows,
        "fallback_to_float32": fallback_to_fp32,
        "fallback_reasons": fallback_reasons,
        "real_env_steps_used": 0,
    }


def _build_m1_eval_scenarios() -> list[dict[str, Any]]:
    """14 deterministic 5D scenarios for internal closed-loop diagnostics."""
    return [
        {"name": "stand", "family": "stand", "cmd": (0.0, 0.0, 0.0, 0.35, 0.0)},
        {"name": "height_low", "family": "height", "cmd": (0.0, 0.0, 0.0, 0.29, 0.0)},
        {"name": "height_high", "family": "height", "cmd": (0.0, 0.0, 0.0, 0.43, 0.0)},
        {"name": "pitch_pos", "family": "pitch", "cmd": (0.0, 0.0, 0.0, 0.40, 0.06)},
        {"name": "pitch_neg", "family": "pitch", "cmd": (0.0, 0.0, 0.0, 0.40, -0.06)},
        {"name": "vx_pos", "family": "vx", "cmd": (0.35, 0.0, 0.0, 0.35, 0.0)},
        {"name": "vx_neg", "family": "vx", "cmd": (-0.35, 0.0, 0.0, 0.35, 0.0)},
        {"name": "vy_pos", "family": "vy_pos", "cmd": (0.0, 0.25, 0.0, 0.35, 0.0)},
        {"name": "vy_neg", "family": "vy_neg", "cmd": (0.0, -0.25, 0.0, 0.35, 0.0)},
        {"name": "wz_pos", "family": "wz", "cmd": (0.0, 0.0, 0.40, 0.35, 0.0)},
        {"name": "wz_neg", "family": "wz", "cmd": (0.0, 0.0, -0.40, 0.35, 0.0)},
        {"name": "reversal_vy", "family": "reversal", "cmd": (0.0, 0.25, 0.0, 0.35, 0.0)},
        {"name": "stop_go_vy", "family": "stop_go", "cmd": (0.0, 0.25, 0.0, 0.35, 0.0)},
        {"name": "coupled_5d", "family": "coupled", "cmd": (0.20, 0.18, -0.25, 0.38, 0.04)},
    ]


def _scenario_cmd_schedule(sc: dict[str, Any], max_steps: int) -> np.ndarray:
    vx, vy, wz, h, p_raw = [float(x) for x in sc["cmd"]]
    sched = np.zeros((max_steps, 5), dtype=np.float32)
    sched[:, 3] = h
    gate = float(np.clip((h - 0.30) / 0.10, 0.0, 1.0))
    p_exec = p_raw * gate
    fam = sc["family"]
    if fam == "reversal":
        t1, t2 = int(0.4 * max_steps), int(0.8 * max_steps)
        sched[:t1, 1] = vy
        sched[t1:t2, 1] = -vy
        sched[t2:, 1] = 0.0
    elif fam == "stop_go":
        t1, t2 = int(0.5 * max_steps), int(0.8 * max_steps)
        sched[:t1, 1] = vy
        sched[t1:t2, 1] = 0.0
        sched[t2:, 1] = vy
    elif fam in ("vx", "vy_pos", "vy_neg", "wz", "coupled"):
        t_stop = int(0.8 * max_steps)
        sched[:t_stop, :3] = [vx, vy, wz]
        sched[:t_stop, 4] = p_exec
        sched[t_stop:, :3] = 0.0
        sched[t_stop:, 4] = 0.0
    else:
        sched[:, :3] = [vx, vy, wz]
        sched[:, 4] = p_exec
    return sched


@torch.no_grad()
def run_mjlab_5d_eval(
    env: Any,
    stack: dict[str, Any],
    cfg: dict[str, Any],
    out_dir: Path,
    *,
    bill_fn: Callable[[int, str], None],
    max_steps: int = 250,
    save_reps_per_scenario: int = 4,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Deterministic 14-scenario 5D closed-loop eval in mjlab (every real step billed!)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    unwrapped = env.unwrapped
    actor = stack["actor"]
    rep = stack["representation"]
    history_length = int(cfg["interface"]["history_length"])
    actor.eval()

    scenarios = _build_m1_eval_scenarios()
    n_envs = env.num_envs
    n_sc = len(scenarios)
    reps = max(1, n_envs // n_sc)
    active_m = n_sc * reps
    cmd_sched_all = torch.zeros((max_steps, n_envs, 5), device=device, dtype=torch.float32)
    sc_id_per_env = np.full(n_envs, -1, dtype=np.int32)
    for si, sc in enumerate(scenarios):
        c_np = _scenario_cmd_schedule(sc, max_steps)
        c_t = torch.from_numpy(c_np).to(device=device)
        lo, hi = si * reps, (si + 1) * reps
        cmd_sched_all[:, lo:hi, :] = c_t.unsqueeze(1).expand(-1, reps, -1)
        sc_id_per_env[lo:hi] = si
    if active_m < n_envs:
        cmd_sched_all[:, active_m:, 3] = 0.35

    obs, _ = env.reset()
    cmd_term = unwrapped.command_manager.get_term("twist")
    fk_mod = NativeW0WheelKinematics().to(device=device, dtype=torch.float32)

    if history_length > 1:
        seed_s = obs["actor"].to(device)
        sim_hist = seed_s.unsqueeze(1).repeat(1, history_length, 1)
    else:
        sim_hist = None

    # Save representative trajectories for L2 rollout + offline CPU figures.
    keep_idx = []
    keep_sc_idx = []
    k_save = min(save_reps_per_scenario, reps)
    for si in range(n_sc):
        for r in range(k_save):
            keep_idx.append(si * reps + r)
            keep_sc_idx.append(si)
    keep_t = torch.tensor(keep_idx, device=device, dtype=torch.long)

    # Full-population online accumulators (no huge GPU arrays!)
    t_state_hist = np.zeros((max_steps, active_m, 14), dtype=np.float32)
    # 14 channels: vx_b, vy_b, wz_b, z, pitch, roll, max_fz, nonwheel_f, zero_sup, n_loaded, tilt_p95, lr_asym, mech_pw, slip_rms
    keep_full_state = np.zeros((max_steps, len(keep_idx), 45), dtype=np.float32)
    keep_action = np.zeros((max_steps, len(keep_idx), 16), dtype=np.float32)
    keep_prev_action = np.zeros((max_steps, len(keep_idx), 16), dtype=np.float32)
    keep_cmd = np.zeros((max_steps, len(keep_idx), 5), dtype=np.float32)
    keep_sim_ctx = np.zeros((max_steps, len(keep_idx), 4), dtype=np.float32)
    keep_fz4 = np.zeros((max_steps, len(keep_idx), 4), dtype=np.float32)
    keep_fc_xy = np.zeros((max_steps, len(keep_idx), 2), dtype=np.float32)
    terminated_ever = np.zeros(active_m, dtype=bool)
    unload_transitions = np.zeros(active_m, dtype=np.int32)
    prev_loaded4: np.ndarray | None = None

    sim_ctx_fn = stack.get("sim_ctx_reader")
    for t in range(max_steps):
        # Override twist command directly for deterministic closed-loop scenario schedule.
        c_now = cmd_sched_all[t]
        cmd_term._command.copy_(c_now)
        if hasattr(cmd_term, "_target_cmd"):
            cmd_term._target_cmd.copy_(c_now)

        obs = env.get_observations()
        full_s = obs["full_state"].to(device)
        sensor = obs["actor"].to(device)
        prev_a = unwrapped.action_manager.action.to(device).clone()
        hist = sensor.unsqueeze(1) if history_length == 1 else sim_hist
        assert hist is not None
        actor_td = TensorDict({"history": hist, "goal_velocity": c_now}, batch_size=[n_envs], device=device)
        act = actor(actor_td).clamp(*stack["action_limits"])

        # Capture pre-step state/cmd for L2 open-loop WM validation
        keep_full_state[t] = full_s[keep_t].cpu().numpy()
        keep_action[t] = act[keep_t].cpu().numpy()
        keep_prev_action[t] = prev_a[keep_t].cpu().numpy()
        keep_cmd[t] = c_now[keep_t].cpu().numpy()
        if sim_ctx_fn is not None:
            keep_sim_ctx[t] = sim_ctx_fn(unwrapped)[keep_t].cpu().numpy()

        next_obs, _, dones, extras = env.step(act)
        bill_fn(n_envs, "eval")

        if history_length > 1 and sim_hist is not None:
            ns = next_obs["actor"].to(device)
            sim_hist = torch.cat([sim_hist[:, 1:], ns.unsqueeze(1)], dim=1)

        truncated = extras.get("time_outs", torch.zeros(n_envs, dtype=torch.bool, device=device)).to(device, torch.bool)
        term = dones.to(device, torch.bool) & ~truncated
        terminated_ever |= term[:active_m].cpu().numpy()

        # Read post-step kinematics & contacts
        ns_full = next_obs["full_state"][:active_m].to(device)
        rep_s = rep.represent(ns_full)
        z = rep_s[:, 0].cpu().numpy()
        g_b = rep_s[:, 1:4].cpu().numpy()
        v_b = rep_s[:, 4:7].cpu().numpy()
        w_b = rep_s[:, 7:10].cpu().numpy()
        qj = rep_s[:, 10:26]
        vj = rep_s[:, 26:42]
        q_wxyz = ns_full[:, 3:7].cpu().numpy()
        yaw, pitch, roll = _quat_wxyz_to_yaw_pitch_roll(q_wxyz)

        q_leg = qj[:, (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14)]
        p_w, ax_w = fk_mod(q_leg)
        # Body wheel tilt: asin(clamp(|ax_w . g_hat_b|, 0, 1))
        g_hat = rep_s[:, 1:4] / torch.linalg.norm(rep_s[:, 1:4], dim=-1, keepdim=True).clamp_min(1e-8)
        tilt_deg = torch.rad2deg(torch.asin((ax_w * g_hat.unsqueeze(1)).sum(-1).abs().clamp(0.0, 1.0)))
        tilt_max = tilt_deg.max(dim=-1).values.cpu().numpy()
        # World foot centroid XY for relocation metric
        p_fc_b = p_w.mean(dim=1).cpu().numpy()
        bxy = ns_full[:, 0:2].cpu().numpy()
        cy, sy = np.cos(yaw), np.sin(yaw)
        fc_xy_w = np.stack([
            bxy[:, 0] + cy * p_fc_b[:, 0] - sy * p_fc_b[:, 1],
            bxy[:, 1] + sy * p_fc_b[:, 0] + cy * p_fc_b[:, 1],
        ], axis=-1)
        keep_fc_xy[t] = fc_xy_w[[i for i in keep_idx]]

        # LR hip symmetry
        q_hip = qj[:, (0, 4, 8, 12)].cpu().numpy()
        lr_asym = np.degrees(0.5 * (np.abs(q_hip[:, 0] + q_hip[:, 1]) + np.abs(q_hip[:, 2] + q_hip[:, 3])))

        # Torque & mechanical power & approximate tangential wheel slip
        tau_isaac = w0_actuator_torques_isaac(qj, vj, act[:active_m])
        mech_pw = (tau_isaac * vj).abs().sum(dim=-1).cpu().numpy()
        omega_w = vj[:, (3, 7, 11, 15)].cpu().numpy()
        slip_rms = np.sqrt(np.mean((v_b[:, 0:1] - omega_w * W0_WHEEL_RADIUS_M) ** 2, axis=-1))

        fz4_t = _read_sensor_force_z(unwrapped, "foot_ground_forces", n_envs, device)
        if fz4_t is not None:
            fz4 = fz4_t[:active_m].clamp_min(0.0).cpu().numpy()
            keep_fz4[t] = fz4_t[keep_t].clamp_min(0.0).cpu().numpy()
        else:
            fz4 = np.full((active_m, 4), np.nan, dtype=np.float32)
            keep_fz4[t] = np.nan

        nf_t = _read_sensor_force_z(unwrapped, "nonwheel_support", n_envs, device)
        nf_max = nf_t[:active_m].abs().max(dim=-1).values.cpu().numpy() if nf_t is not None else np.full(active_m, np.nan, dtype=np.float32)
        if np.isfinite(fz4).all():
            loaded4 = fz4 >= 5.0
            n_loaded = loaded4.sum(axis=-1).astype(np.float32)
            zero_sup = (n_loaded == 0).astype(np.float32)
            max_fz = fz4.max(axis=-1)
            if prev_loaded4 is not None:
                unload_transitions += np.sum(loaded4 != prev_loaded4, axis=-1).astype(np.int32)
            prev_loaded4 = loaded4.copy()
        else:
            n_loaded = np.full(active_m, np.nan, dtype=np.float32)
            zero_sup = np.full(active_m, np.nan, dtype=np.float32)
            max_fz = np.full(active_m, np.nan, dtype=np.float32)

        t_state_hist[t, :, 0] = v_b[:, 0]
        t_state_hist[t, :, 1] = v_b[:, 1]
        t_state_hist[t, :, 2] = w_b[:, 2]
        t_state_hist[t, :, 3] = z
        t_state_hist[t, :, 4] = pitch
        t_state_hist[t, :, 5] = np.degrees(roll)
        t_state_hist[t, :, 6] = max_fz
        t_state_hist[t, :, 7] = nf_max
        t_state_hist[t, :, 8] = zero_sup
        t_state_hist[t, :, 9] = n_loaded
        t_state_hist[t, :, 10] = tilt_max
        t_state_hist[t, :, 11] = lr_asym
        t_state_hist[t, :, 12] = mech_pw
        t_state_hist[t, :, 13] = slip_rms

    # Aggregate per scenario
    per_sc: dict[str, Any] = {}
    s0, s1 = int(0.2 * max_steps), int(0.8 * max_steps)
    st0 = int(0.9 * max_steps)
    for si, sc in enumerate(scenarios):
        lo, hi = si * reps, (si + 1) * reps
        arr = t_state_hist[:, lo:hi, :]  # (T, reps, 14)
        c_np = _scenario_cmd_schedule(sc, max_steps)
        vx_rmse = float(np.sqrt(np.mean((arr[s0:s1, :, 0] - c_np[s0:s1, 0:1]) ** 2)))
        vy_rmse = float(np.sqrt(np.mean((arr[s0:s1, :, 1] - c_np[s0:s1, 1:2]) ** 2)))
        wz_rmse = float(np.sqrt(np.mean((arr[s0:s1, :, 2] - c_np[s0:s1, 2:3]) ** 2)))
        h_rmse = float(np.sqrt(np.mean((arr[s0:s1, :, 3] - c_np[s0:s1, 3:4]) ** 2)))
        p_rmse = float(np.sqrt(np.mean((arr[s0:s1, :, 4] - c_np[s0:s1, 4:5]) ** 2)))
        stop_vel_rms = float(np.sqrt(np.mean(arr[st0:, :, 0:2] ** 2)))
        stop_wz_rms = float(np.sqrt(np.mean(arr[st0:, :, 2] ** 2)))

        # Representative relocation metrics for +/-vy scenarios
        sc_k = [j for j, sci in enumerate(keep_sc_idx) if sci == si]
        dy_base = float(np.mean(keep_full_state[s1 - 1, sc_k, 1] - keep_full_state[s0, sc_k, 1]))
        dy_fc = float(np.mean(keep_fc_xy[s1 - 1, sc_k, 1] - keep_fc_xy[s0, sc_k, 1]))
        dur_s = max(STEP_DT, (s1 - 1 - s0) * STEP_DT)
        v_fc = dy_fc / dur_s
        vy_ss = float(np.mean(arr[s0:s1, :, 1]))
        per_sc[sc["name"]] = {
            "family": sc["family"],
            "n_reps": reps,
            "fall_rate": float(np.mean(terminated_ever[lo:hi])),
            "vx_rmse": vx_rmse,
            "vy_rmse": vy_rmse,
            "vy_ss_mean": vy_ss,
            "wz_rmse": wz_rmse,
            "height_rmse_m": h_rmse,
            "pitch_rmse_rad": p_rmse,
            "stop_vxy_rms": stop_vel_rms,
            "stop_wz_rms": stop_wz_rms,
            "dy_base_m_rep": dy_base,
            "dy_fc_m_rep": dy_fc,
            "v_fc_m_s_rep": v_fc,
            "unload_transitions_mean": float(np.mean(unload_transitions[lo:hi])),
            "max_fz_n": float(np.nanmax(arr[:, :, 6])) if np.isfinite(arr[:, :, 6]).any() else None,
            "nonwheel_max_n": float(np.nanmax(arr[:, :, 7])) if np.isfinite(arr[:, :, 7]).any() else None,
            "zero_support_frac": float(np.nanmean(arr[:, :, 8])) if np.isfinite(arr[:, :, 8]).any() else None,
            "n_loaded_mean": float(np.nanmean(arr[:, :, 9])) if np.isfinite(arr[:, :, 9]).any() else None,
            "wheel_tilt_p95_deg": float(np.nanpercentile(arr[:, :, 10], 95)),
            "roll_p95_deg": float(np.nanpercentile(np.abs(arr[:, :, 5]), 95)),
            "lr_hip_asym_mean_deg": float(np.nanmean(arr[:, :, 11])),
            "mech_power_mean_w": float(np.nanmean(arr[:, :, 12])),
            "wheel_slip_rms_m_s": float(np.nanmean(arr[:, :, 13])),
        }

    npz_path = out_dir / "mjlab_eval_trajs.npz"
    np.savez_compressed(
        npz_path,
        scenario_names=np.array([s["name"] for s in scenarios]),
        keep_sc_idx=np.array(keep_sc_idx, dtype=np.int32),
        full_state=keep_full_state,
        action=keep_action,
        prev_action=keep_prev_action,
        command=keep_cmd,
        sim_ctx=keep_sim_ctx,
        fz4=keep_fz4,
        fc_xy_w=keep_fc_xy,
        dt=np.array([STEP_DT], dtype=np.float32),
    )
    summary = {
        "schema": "d1-sm-native-5d-m1-mjlab-eval-v1",
        "physics_engine": "mjlab_1.6.0_mujoco_warp_4.0.1",
        "max_steps": max_steps,
        "envs_total": n_envs,
        "env_steps_billed": int(n_envs * max_steps),
        "heldout_112_used": False,
        "scenarios": per_sc,
        "traj_npz": str(npz_path),
    }
    (out_dir / "mjlab_eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


@torch.no_grad()
def run_l2_wm_self_rollout(
    stack: dict[str, Any],
    eval_npz_path: Path,
    out_dir: Path,
    *,
    horizons: tuple[int, ...] = (1, 4, 8, 12),
    device: str = "cuda:0",
) -> dict[str, Any]:
    """0-extra-env-step open-loop WM multi-step rollout accuracy on real mjlab eval trajectories."""
    data = np.load(eval_npz_path, allow_pickle=False)
    fs = torch.from_numpy(data["full_state"]).to(device=device, dtype=torch.float32)  # (T, K, 45)
    act = torch.from_numpy(data["action"]).to(device=device, dtype=torch.float32)
    sc_ctx = torch.from_numpy(data["sim_ctx"]).to(device=device, dtype=torch.float32)
    sc_names = [str(x) for x in data["scenario_names"].tolist()]
    keep_sc_idx = data["keep_sc_idx"]

    rep = stack["representation"]
    dyn = stack["dynamics"]
    dyn.eval()
    T, K, _ = fs.shape
    stride = 10
    results: dict[str, Any] = {}
    for H in horizons:
        t0s = list(range(0, T - H - 1, stride))
        errs_all: list[torch.Tensor] = []
        errs_by_sc: dict[str, list[torch.Tensor]] = {nm: [] for nm in sc_names}
        for t0 in t0s:
            rs = rep.represent(fs[t0])
            ax = rep.extract_aux_state(fs[t0])
            sc = sc_ctx[t0]
            for h in range(H):
                ax, rs = dyn(rs, act[t0 + h], ax, sc)
            gt_rs = rep.represent(fs[t0 + H])
            diff = rs - gt_rs
            errs_all.append(diff)
            for k in range(K):
                errs_by_sc[sc_names[int(keep_sc_idx[k])]].append(diff[k : k + 1])
        E = torch.cat(errs_all, dim=0)
        rmse = lambda sl: float(torch.sqrt(torch.mean(E[:, sl] ** 2)).item())
        by_sc_out = {}
        for nm, lst in errs_by_sc.items():
            if not lst:
                continue
            es = torch.cat(lst, dim=0)
            by_sc_out[nm] = {
                "vb_rmse": float(torch.sqrt(torch.mean(es[:, 4:7] ** 2)).item()),
                "z_rmse": float(torch.sqrt(torch.mean(es[:, 0:1] ** 2)).item()),
                "gb_rmse": float(torch.sqrt(torch.mean(es[:, 1:4] ** 2)).item()),
                "vj_rmse": float(torch.sqrt(torch.mean(es[:, 26:42] ** 2)).item()),
            }
        results[f"H{H}"] = {
            "n_windows": int(E.shape[0]),
            "z_rmse_m": rmse(slice(0, 1)),
            "g_b_rmse": rmse(slice(1, 4)),
            "v_b_rmse_m_s": rmse(slice(4, 7)),
            "w_b_rmse_rad_s": rmse(slice(7, 10)),
            "qj_rmse_rad": rmse(slice(10, 26)),
            "vj_rmse_rad_s": rmse(slice(26, 42)),
            "by_scenario": by_sc_out,
        }
    out = {
        "schema": "d1-sm-native-5d-m1-l2-rollout-v1",
        "extra_real_env_steps": 0,
        "horizons": results,
    }
    (out_dir / "l2_wm_rollout.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def run_l3_real_physics_fd_probe(
    env: Any,
    stack: dict[str, Any],
    cfg: dict[str, Any],
    out_dir: Path,
    *,
    bill_fn: Callable[[int, str], None],
    horizons: tuple[int, ...] = (1, 4, 8),
    eps: float = 0.05,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """L3 real mjlab physics centered FD vs WM BPTT AD across 8 5D regimes x 16 actions.

    Checks exact Warp qpos/qvel restore parity first; if unsupported, returns BLOCKED_STATE_RESTORE
    honestly without fabricating gradients.
    """
    unwrapped = env.unwrapped
    n_envs = env.num_envs
    reg_names, probe_td = _build_5d_probe_states(device=device, dtype=torch.float32)
    n_reg = len(reg_names)
    n_act = 16
    n_needed = n_reg * n_act * 2  # 8 * 16 * 2 = 256 envs
    if n_envs < n_needed:
        return {"status": "SKIPPED_INSUFFICIENT_ENVS", "n_envs": n_envs, "n_needed": n_needed}

    # Check if mjlab Warp sim exposes writable qpos/qvel tensors for exact state reset.
    try:
        obs, _ = env.reset()
        sim_data = unwrapped.sim.data
        base_qpos = sim_data.qpos.clone()
        base_qvel = sim_data.qvel.clone()
        cmd_term = unwrapped.command_manager.get_term("twist")
        origins = unwrapped.scene.env_origins
        q0 = torch.tensor(W0_DEFAULT_Q_ISAAC, device=device, dtype=torch.float32)
    except Exception as exc:
        out = {"status": "BLOCKED_STATE_RESTORE", "error": str(exc), "real_env_steps_used": 0}
        (out_dir / "l3_physical_fd_report.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        return out

    # Prepare nominal per-branch states for (8 regimes x 16 actions x 2 signs) inside envs 0..255.
    init_qpos = base_qpos.clone()
    init_qvel = base_qvel.clone()
    init_cmd = torch.zeros((n_envs, 5), device=device, dtype=torch.float32)
    init_cmd[:, 3] = 0.35
    delta_a = torch.zeros((n_envs, 16), device=device, dtype=torch.float32)

    for ri in range(n_reg):
        st = probe_td["state"][ri]
        cm = probe_td["command"][ri]
        for ai in range(n_act):
            for si_idx, sgn in enumerate((1.0, -1.0)):
                idx = (ri * n_act + ai) * 2 + si_idx
                init_qpos[idx, 0:2] = origins[idx, 0:2]
                init_qpos[idx, 2] = origins[idx, 2] + st[2]
                init_qpos[idx, 3:7] = st[3:7]
                init_qpos[idx, 7:23] = q0
                init_qvel[idx, 0:6] = st[23:29]
                init_qvel[idx, 6:22] = 0.0
                init_cmd[idx] = cm
                delta_a[idx, ai] = sgn * eps

    # Apply initial state & verify readback parity BEFORE charging steps.
    def _restore() -> None:
        sim_data.qpos.copy_(init_qpos)
        sim_data.qvel.copy_(init_qvel)
        if hasattr(sim_data, "ctrl"):
            sim_data.ctrl.zero_()
        unwrapped.sim.forward()
        cmd_term._command.copy_(init_cmd)
        if hasattr(cmd_term, "_target_cmd"):
            cmd_term._target_cmd.copy_(init_cmd)
        unwrapped.action_manager.action.zero_()
        unwrapped.scene.update(dt=0.0)

    try:
        _restore()
        rb_qpos = sim_data.qpos[:n_needed].detach()
        rb_err = float((rb_qpos - init_qpos[:n_needed]).abs().max().item())
        if rb_err > 1e-4:
            raise RuntimeError(f"restore qpos max_err={rb_err:.3e} > 1e-4")
    except Exception as exc:
        out = {"status": "BLOCKED_STATE_RESTORE", "error": str(exc), "real_env_steps_used": 0}
        (out_dir / "l3_physical_fd_report.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        return out

    rep = stack["representation"]
    dyn = stack["dynamics"]
    wm_env = stack["wm_env"]
    dyn.eval()
    fk_mod = NativeW0WheelKinematics().to(device=device, dtype=torch.float32)
    soft_lim = wm_env._soft_limits.to(device=device, dtype=torch.float32)
    rcfg = wm_env.reward_cfg
    lo_a, hi_a = stack["action_limits"]
    sim_ctx_fn = stack.get("sim_ctx_reader")
    sim_ctx0 = sim_ctx_fn(unwrapped)[:n_needed].clone() if sim_ctx_fn is not None else torch.zeros((n_needed, 4), device=device)

    horizon_reports: dict[str, Any] = {}
    steps_used = 0
    for H in horizons:
        _restore()
        obs0 = env.get_observations()
        init_full_obs = obs0["full_state"][:n_needed].clone()
        # Hold perturbed a0 on t=0, zero actions for t>0 so both FD & AD isolate dR_H/da0 cleanly.
        ret_phys = torch.zeros(n_needed, device=device, dtype=torch.float32)
        prev_a_tr = torch.zeros((n_needed, 16), device=device, dtype=torch.float32)
        for t in range(H):
            a_step = torch.zeros((n_envs, 16), device=device, dtype=torch.float32)
            if t == 0:
                a_step[:n_needed] = delta_a[:n_needed].clamp(lo_a, hi_a)
            next_obs, _, _, _ = env.step(a_step)
            bill_fn(n_envs, "l3")
            steps_used += n_envs
            rs_next = rep.represent(next_obs["full_state"][:n_needed].to(device))
            rate, _ = compute_native_5d_wm_reward(
                rs_next, a_step[:n_needed], prev_a_tr, init_cmd[:n_needed], soft_lim, rcfg, fk_mod
            )
            ret_phys = ret_phys + (0.99 ** t) * (rate * STEP_DT)
            prev_a_tr = a_step[:n_needed].clone()

        # Centered FD gradient (8, 16)
        r_pair = ret_phys.view(n_reg, n_act, 2)
        g_fd = ((r_pair[:, :, 0] - r_pair[:, :, 1]) / (2.0 * eps)).cpu().numpy()

        # Exact WM BPTT AD gradient (8, 16) from same initial states
        reg_idx = torch.tensor([(ri * n_act) * 2 for ri in range(n_reg)], device=device, dtype=torch.long)
        s0_reg = init_full_obs[reg_idx]
        c_reg = init_cmd[reg_idx]
        sc_reg = sim_ctx0[reg_idx]
        a0_in = torch.zeros((n_reg, 16), device=device, dtype=torch.float32, requires_grad=True)
        rs_w = rep.represent(s0_reg)
        ax_w = rep.extract_aux_state(s0_reg)
        prev_w = torch.zeros((n_reg, 16), device=device, dtype=torch.float32)
        ret_w = torch.zeros(n_reg, device=device, dtype=torch.float32)
        for t in range(H):
            u_w = a0_in.clamp(lo_a, hi_a) if t == 0 else torch.zeros_like(a0_in)
            ax_w, rs_w = dyn(rs_w, u_w, ax_w, sc_reg)
            rate_w, _ = compute_native_5d_wm_reward(rs_w, u_w, prev_w, c_reg, soft_lim, rcfg, fk_mod)
            ret_w = ret_w + (0.99 ** t) * (rate_w * STEP_DT)
            prev_w = u_w
        g_wm = torch.autograd.grad(ret_w.sum(), a0_in)[0].detach().cpu().numpy()

        per_reg = {}
        for ri, rname in enumerate(reg_names):
            per_reg[rname] = {
                "cos": _cosine(g_wm[ri], g_fd[ri]),
                "spearman": _spearman(g_wm[ri], g_fd[ri]),
                "norm_wm": float(np.linalg.norm(g_wm[ri])),
                "norm_fd": float(np.linalg.norm(g_fd[ri])),
            }
        nonzero_mask = np.abs(g_fd) > 1e-6
        sign_agree = float(np.mean(np.sign(g_wm[nonzero_mask]) == np.sign(g_fd[nonzero_mask]))) if bool(nonzero_mask.any()) else 0.0
        horizon_reports[f"H{H}"] = {
            "overall_cos": _cosine(g_wm, g_fd),
            "leg12_cos": _cosine(g_wm[:, :12], g_fd[:, :12]),
            "wheel4_cos": _cosine(g_wm[:, 12:], g_fd[:, 12:]),
            "spearman": _spearman(g_wm, g_fd),
            "sign_agreement": sign_agree,
            "norm_ratio_wm_over_fd": float(np.linalg.norm(g_wm) / max(1e-12, np.linalg.norm(g_fd))),
            "per_regime": per_reg,
        }

    out = {
        "schema": "d1-sm-native-5d-m1-l3-fd-v1",
        "status": "COMPLETED",
        "eps": eps,
        "restore_qpos_max_err": rb_err,
        "real_env_steps_used": int(steps_used),
        "horizons": horizon_reports,
    }
    (out_dir / "l3_physical_fd_report.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out
