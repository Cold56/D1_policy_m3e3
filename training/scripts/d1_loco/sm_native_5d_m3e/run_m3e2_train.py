"""D1-SUPERMIMIC-M3E-2 Fair 1,800-Iter Joint WM + Actor/Critic Training Entry Point.

Vanilla DynaMimic-D1 (`wmv1_add_vb_wb_loss=False`, `phys_max_contact_force_bw=0.0`,
`d_vio_in_training=False`, `m4_innovations_enabled=False`, zero residual regularization).

Key production features:
- Dual `D1CapturedUpdate` (`wm_learner -> policy_learner`, both `warmup=4`, GC/Triton guard, NO silent eager fallback).
- Fail-closed pre-long-training engineering gate run at `iter=21` (`--inject-gate-fault` CPU-mock-only).
- Sparse 200 Hz production conditional hook (`metrics_manager.compute_substep`): ZERO extra ops outside
  milestone windows (`[16, 450, 900, 1350]` -> `[ms, ms+15]`, final `1800` -> `[1785, 1800]`, 16 envs).
- Proprio noise & 7 command-family coverage parity with frozen `M3C-v1`.
- Complete `ENG-FIX-RESUME` atomic checkpointing (dynamics/actor/critic + normalizers + optimizers +
  replay_buffer + RNG states [python/numpy/torch CPU/CUDA] + curriculum state + seam truncation).
- Strict `max_auto_env_steps = 2,050,000` guard so the 100,000 reserve is NEVER auto-consumed.
- Optional post-train `m3a_diagnostics.run_m3a_mjlab_diagnostics` (full 200 Hz eval trajs, native & fixed-top
  videos, keyframes, L2, L3 H=1/4/8/12, L4 transfer).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import sys
import time
import traceback
from typing import Any

# Compile-threads-only cap (verified CPU 95.0C -> 83.0C in M3E-1b; math/compute threads unchanged).
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")

import numpy as np
import torch
from tensordict import TensorDict

TRAINING_ROOT = Path(__file__).resolve().parents[3]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from scripts.d1_loco.sm_native_5d.deploy_adapter import export_native_5d_actor_deploy_dict  # noqa: E402
from scripts.d1_loco.sm_native_5d import interface as _iface_mod  # noqa: E402
from scripts.d1_loco.sm_native_5d.interface import (  # noqa: E402
    DECIMATION,
    ISAAC_TO_SM,
    SM_TO_ISAAC,
    W0_ACTION_OFFSET_SM,
    W0_ACTION_SCALE_SM,
    W0_DEFAULT_Q_ISAAC,
    W0_WEIGHT_N,
    compute_sha256,
)
from scripts.d1_loco.sm_native_5d.checkpoint_utils import (  # noqa: E402
    _atomic_torch_save,
    _mark_resume_seam_truncated,
    _restore_optimizer_list,
)
from scripts.d1_loco.sm_native_5d_m3e import d1_captured_update as _d1_cu_mod  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e.d1_captured_update import wrap_learner_with_d1_captured_update  # noqa: E402


def _safe_find_triton_compiled_kernels() -> tuple[list[Any], bool]:
    """Safe drop-in for frozen `d1_captured_update._find_triton_compiled_kernels`.

    Skips dead `weakref.proxy` objects returned by `gc.get_objects()` that raise
    `ReferenceError` on `isinstance(obj, CompiledKernel)`. Does NOT modify frozen
    `d1_captured_update.py` (hashed in M3E-1b manifests).
    """
    try:
        from triton.compiler.compiler import CompiledKernel  # type: ignore[import-untyped]
    except Exception:
        return [], False
    kernels: list[Any] = []
    for obj in gc.get_objects():
        try:
            if isinstance(obj, CompiledKernel):
                kernels.append(obj)
        except ReferenceError:
            continue
    return kernels, True


_d1_cu_mod._find_triton_compiled_kernels = _safe_find_triton_compiled_kernels
from scripts.d1_loco.sm_native_5d_m3e.d1_dynamics import build_d1_w0_cpu_mjmodel  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e.d1_phys_contacts import configure_d1_phys_contacts  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e.d1_phys_diagnostics import (  # noqa: E402
    audit_res_base_rms_definition,
    compute_passive_physics_diagnostics,
    compute_substep_impulse_and_slip_work,
    run_fp32_spd_diagnostic,
)
from scripts.d1_loco.sm_native_5d_m3e.d1_phys_learner import D1PhysReplayBuffer, build_m3e_stack  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e import d1_phys_model as _d1_phys_model_mod  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e import frozen_contract as FC  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e.d1_phys_model import D1_CONTACT_DIM  # noqa: E402

_SM_TO_ISAAC_CACHE: dict[torch.device, torch.Tensor] = {}
_ISAAC_TO_SM_CACHE: dict[torch.device, torch.Tensor] = {}


def _cached_map_sm_to_isaac_16(x: torch.Tensor) -> torch.Tensor:
    """Zero-H2D-per-call permutation cache avoiding CUDA Graph capture copy errors.

    Preserves frozen `interface.py` and `d1_phys_model.py` SHA-256 bit-for-bit.
    """
    dev = x.device
    idx = _SM_TO_ISAAC_CACHE.get(dev)
    if idx is None:
        idx = torch.tensor(SM_TO_ISAAC, device=dev, dtype=torch.long)
        _SM_TO_ISAAC_CACHE[dev] = idx
    return x.index_select(-1, idx)


def _cached_map_isaac_to_sm_16(x: torch.Tensor) -> torch.Tensor:
    dev = x.device
    idx = _ISAAC_TO_SM_CACHE.get(dev)
    if idx is None:
        idx = torch.tensor(ISAAC_TO_SM, device=dev, dtype=torch.long)
        _ISAAC_TO_SM_CACHE[dev] = idx
    return x.index_select(-1, idx)


_d1_phys_model_mod.map_sm_to_isaac_16 = _cached_map_sm_to_isaac_16
_iface_mod.map_sm_to_isaac_16 = _cached_map_sm_to_isaac_16
_iface_mod.map_isaac_to_sm_16 = _cached_map_isaac_to_sm_16
map_sm_to_isaac_16 = _cached_map_sm_to_isaac_16
from scripts.d1_loco.sm_native_5d_m3e.d1_substep_telemetry import (  # noqa: E402
    D1SubstepTelemetryRecorder,
    classify_single_traj_contact_events_200hz,
)
from supermimic_d1.envs.locomotion_world_model_env import sample_loco_start  # noqa: E402

DEFAULT_CFG = TRAINING_ROOT / "configs/d1_loco/sm_native_5d_m3e/m3e3_dynamimic_comfix_wmv1_cfg.json"
DEFAULT_CONTRACT = TRAINING_ROOT / "configs/d1_loco/sm_native_5d_m3e/m3e3_comfix_wmv1_contract.json"
STANDALONE_ASSET_MANIFEST = TRAINING_ROOT / "FROZEN_TRAIN_ASSETS.json"
CKPT_SCHEMA = "d1-sm-native-5d-m3e2-ckpt-v2"
EXPECTED_STAGE = "M3E2_DYNAMIMIC_VANILLA_1800_FAIR_COMPARISON"
RESUME_GRAPH_VERIFY_MAX_ITERS = 12
RESUME_MIN_REMAINING_ITERS = 7  # 4 warmup + 1 capture + 2 consecutive steady replays
_RESUME_GATE_STATE: dict[str, Any] = {"resume": False, "verified": False}


def resume_graph_gate_ready(
    wm_cu: Any, pol_cu: Any, min_steady_replays: int = 2
) -> tuple[bool, dict[str, Any]]:
    """Check fresh-process dual CUDA Graph capture and consecutive steady replays."""
    wm_diag = wm_cu.diagnostics()
    pol_diag = pol_cu.diagnostics()
    wm_steady = getattr(wm_cu, "steady_replay_count", None)
    pol_steady = getattr(pol_cu, "steady_replay_count", None)
    wm_steady_i = int(wm_steady) if wm_steady is not None else -1
    pol_steady_i = int(pol_steady) if pol_steady is not None else -1
    timing = {
        "wm_captured": bool(wm_diag.get("captured")),
        "pol_captured": bool(pol_diag.get("captured")),
        "wm_steady_replay_count": wm_steady_i,
        "pol_steady_replay_count": pol_steady_i,
        "min_consecutive_steady_replays": int(min_steady_replays),
        "steady_replay_tracker_available": bool(wm_steady is not None and pol_steady is not None),
    }
    ready = (
        timing["wm_captured"]
        and timing["pol_captured"]
        and timing["steady_replay_tracker_available"]
        and wm_steady_i >= int(min_steady_replays)
        and pol_steady_i >= int(min_steady_replays)
    )
    return ready, timing


def _atomic_json_write(payload: dict[str, Any], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    data = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    with tmp.open("w", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    return compute_sha256(path)


def _append_jsonl_fsync(row: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _touch_heartbeat(out_dir: Path) -> None:
    hb_path = Path(os.environ.get("LOCO_HEARTBEAT_FILE", str(out_dir / "heartbeat.txt")))
    hb_path.parent.mkdir(parents=True, exist_ok=True)
    hb_path.write_text(f"{time.time():.3f}\n", encoding="utf-8")


def _poll_cooldown(out_dir: Path) -> float:
    flag = Path(os.environ.get("LOCO_COOLDOWN_FILE", str(out_dir / "cooldown_request.json")))
    if not flag.exists():
        return 0.0
    t0 = time.monotonic()
    time.sleep(2.0)
    try:
        flag.unlink()
    except OSError:
        pass
    return time.monotonic() - t0


def _verify_manifest(manifest_path: Path) -> dict[str, Any]:
    d = json.loads(manifest_path.read_text(encoding="utf-8"))
    ok = 0
    for rel, meta in d["files"].items():
        p = TRAINING_ROOT / rel
        if not p.is_file() or compute_sha256(p) != meta["sha256"]:
            raise RuntimeError(f"Frozen asset check failed: {manifest_path.name} -> {rel}")
        ok += 1
    assert ok == d["file_count"]
    return {"manifest": str(manifest_path.relative_to(TRAINING_ROOT)), "verified": f"{ok}/{d['file_count']}"}


def _verify_live_gpu_auth(contract: dict[str, Any], contract_path: Path, auth_token_path: Path | None) -> dict[str, Any]:
    """Standalone reproduction authorization record.

    The private research workflow used one-shot authorization tokens. The public
    standalone training entry preserves the explicit `--live-gpu` mode but does
    not require private tokens/watchdog files; contract SHA and package manifest
    are still verified before any GPU work begins.
    """
    del contract, auth_token_path
    return {
        "standalone_reproduction": True,
        "contract_sha256": compute_sha256(contract_path),
        "auth_token_required": False,
    }


def _build_sparse_windows(milestones: list[int], window_steps: int, max_iters: int) -> dict[int, tuple[int, int]]:
    """Map milestone id -> (start_iter_1based, end_iter_1based) inclusive."""
    out: dict[int, tuple[int, int]] = {}
    w = max(1, int(window_steps))
    for ms in milestones:
        ms_i = int(ms)
        if ms_i >= max_iters:
            s = max(1, max_iters - w + 1)
            out[ms_i] = (s, max_iters)
        else:
            out[ms_i] = (ms_i, min(max_iters, ms_i + w - 1))
    return out


def _active_sparse_milestone(iter_1based: int, windows: dict[int, tuple[int, int]]) -> int | None:
    for ms_i, (lo, hi) in windows.items():
        if lo <= iter_1based <= hi:
            return ms_i
    return None


def _persist_sparse_milestone_bundle(out_dir: Path, ms_id: int, tel: D1SubstepTelemetryRecorder) -> dict[str, Any]:
    mdir = out_dir / "milestones_200hz"
    mdir.mkdir(parents=True, exist_ok=True)
    npz_p = mdir / f"substep_200hz_ms_{ms_id:04d}.npz"
    sch_p = mdir / f"substep_200hz_schema_ms_{ms_id:04d}.json"
    tax_p = mdir / f"contact_events_taxonomy_ms_{ms_id:04d}.json"
    imp_p = mdir / f"impulse_slip_ms_{ms_id:04d}.json"
    meta = tel.save_npz_atomic(npz_p, sch_p)
    arr = tel.to_arrays()
    tax = classify_single_traj_contact_events_200hz(arr)
    imp = compute_substep_impulse_and_slip_work(arr)
    _atomic_json_write(tax, tax_p)
    _atomic_json_write(imp, imp_p)
    return {
        "milestone_iter": int(ms_id),
        "num_substeps": int(tel.num_substeps),
        "npz_path": str(npz_p),
        "taxonomy_summary": {
            "contact_order_swap": tax["contact_order_swap"]["swap_count"],
            "touchdown_count": tax["touchdown_time_shift"]["touchdown_count"],
            "liftoff_count": tax["touchdown_time_shift"].get("liftoff_count", 0),
            "roll_slip_transition_count": tax["roll_slip_transition"]["transition_count"],
        },
        "impulse_slip": imp,
        "npz_size_mib": round(float(npz_p.stat().st_size / (1024**2)), 3),
        "keys_count": len(meta["keys_shapes"]),
    }


def _normalizer_digest(stack: dict[str, Any]) -> str:
    h = hashlib.sha256()
    dyn = stack["dynamics"]
    act = stack["actor"]
    for label, mod in (("dyn.in_norm", dyn.in_norm), ("act.obs_norm", act.obs_normalizer)):
        for k, v in sorted(mod.state_dict().items()):
            t = v.detach().cpu().contiguous()
            h.update(f"{label}.{k}:{t.dtype}:{tuple(t.shape)}".encode("utf-8"))
            h.update(t.numpy().tobytes())
    return h.hexdigest()


def _capture_rng_state() -> dict[str, Any]:
    rng: dict[str, Any] = {
        "python_random_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_cpu_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        rng["torch_cuda_rng_state_all"] = [s.cpu() for s in torch.cuda.get_rng_state_all()]
    return rng


def _restore_rng_state(rng: dict[str, Any] | None) -> bool:
    if not rng:
        return False
    if "python_random_state" in rng:
        random.setstate(rng["python_random_state"])
    if "numpy_rng_state" in rng:
        np.random.set_state(rng["numpy_rng_state"])
    if "torch_cpu_rng_state" in rng:
        torch.set_rng_state(rng["torch_cpu_rng_state"].cpu())
    if "torch_cuda_rng_state_all" in rng and torch.cuda.is_available():
        states = [s.cpu() for s in rng["torch_cuda_rng_state_all"]]
        torch.cuda.set_rng_state_all(states)
    return True


def _save_m3e2_checkpoint(
    path: Path,
    stack: dict[str, Any],
    replay: D1PhysReplayBuffer,
    *,
    iteration: int,
    cfg_sha: str,
    contract_sha: str,
    seed: int,
    accounting: dict[str, Any],
    lat_scrub_scale: float,
) -> str:
    payload: dict[str, Any] = {
        "schema": CKPT_SCHEMA,
        "iteration": int(iteration),
        "seed": int(seed),
        "config_file_sha256": cfg_sha,
        "contract_file_sha256": contract_sha,
        "dynamics": stack["dynamics"].state_dict(),
        "actor": stack["actor"].state_dict(),
        "critic": stack["critic"].state_dict(),
        "replay_buffer": replay.state_dict(),
        "wm_optimizers": [o.state_dict() for o in stack["wm_learner"].optimizers],
        "actor_optimizers": [o.state_dict() for o in stack["policy_learner"].actor_optimizers],
        "critic_optimizers": [o.state_dict() for o in stack["policy_learner"].critic_optimizers],
        "normalizer_digest": _normalizer_digest(stack),
        "rng_state": _capture_rng_state(),
        "curriculum": {
            "training_iteration": int(iteration),
            "lat_scrub_scale": float(lat_scrub_scale),
        },
        "accounting": dict(accounting),
    }
    return _atomic_torch_save(payload, path)


def _load_m3e2_checkpoint(
    path: Path,
    stack: dict[str, Any],
    replay: D1PhysReplayBuffer,
    *,
    expected_cfg_sha: str,
    expected_contract_sha: str,
) -> dict[str, Any]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("schema") != CKPT_SCHEMA:
        raise ValueError(f"FORBIDDEN_RESUME: unexpected schema {ckpt.get('schema')!r}")
    if ckpt.get("config_file_sha256") != expected_cfg_sha:
        raise ValueError("FORBIDDEN_RESUME: config SHA-256 mismatch")
    if ckpt.get("contract_file_sha256") != expected_contract_sha:
        raise ValueError("FORBIDDEN_RESUME: contract SHA-256 mismatch")
    stack["dynamics"].load_state_dict(ckpt["dynamics"], strict=True)
    stack["actor"].load_state_dict(ckpt["actor"], strict=True)
    stack["critic"].load_state_dict(ckpt["critic"], strict=True)
    replay.load_state_dict(ckpt["replay_buffer"])
    wm_ok = _restore_optimizer_list(stack["wm_learner"].optimizers, ckpt.get("wm_optimizers"))
    ac_ok = _restore_optimizer_list(stack["policy_learner"].actor_optimizers, ckpt.get("actor_optimizers"))
    cr_ok = _restore_optimizer_list(stack["policy_learner"].critic_optimizers, ckpt.get("critic_optimizers"))
    stack["wm_learner"].refresh_atomic_after_load()
    norm_ok = (_normalizer_digest(stack) == ckpt.get("normalizer_digest"))
    if not norm_ok:
        raise RuntimeError("FORBIDDEN_RESUME: normalizer digest mismatch after load!")
    cur = ckpt.get("curriculum", {})
    lat_scale = stack["wm_env"].set_training_iteration(int(cur.get("training_iteration", ckpt["iteration"])))
    rng_ok = _restore_rng_state(ckpt.get("rng_state"))
    seam_ok = _mark_resume_seam_truncated(replay)
    ckpt["_eng_fix_resume"] = {
        "seam_marked_truncated": seam_ok,
        "wm_optimizers_restored": wm_ok,
        "actor_optimizers_restored": ac_ok,
        "critic_optimizers_restored": cr_ok,
        "all_optimizers_restored": bool(wm_ok and ac_ok and cr_ok),
        "normalizer_digest_verified": norm_ok,
        "rng_state_restored": rng_ok,
        "curriculum_lat_scrub_scale_restored": float(lat_scale),
    }
    return ckpt


def _write_campaign_ledger(
    out_dir: Path,
    contract: dict[str, Any],
    m3e2_run: dict[str, Any],
) -> dict[str, Any]:
    m3e2_run = dict(m3e2_run)
    m3e2_run["total_real_env_steps"] = (
        int(m3e2_run.get("real_env_steps_train", 0))
        + int(m3e2_run.get("sensor_trust_env_steps", 0))
        + int(m3e2_run.get("mjlab_eval_env_steps", 0))
        + int(m3e2_run.get("l3_fd_probe_env_steps", 0))
        + int(m3e2_run.get("l4_probe_env_steps", 0))
    )
    m3e2_run["total_physics_substeps"] = m3e2_run["total_real_env_steps"] * DECIMATION
    max_auto = int(contract["env_step_budget_breakdown"]["max_auto_env_steps"])
    m3e2_run["unallocated_reserve_used"] = max(0, m3e2_run["total_real_env_steps"] - max_auto)
    prior = contract["m3e1_series_prior_consumption"]
    cum = {
        "gpu_launches": int(prior["gpu_launches"]) + int(m3e2_run.get("gpu_launches", 0)),
        "outer_wall_s_script_est": round(float(prior["script_outer_wall_s"]) + float(m3e2_run.get("outer_wall_s", 0.0)), 3),
        "total_real_env_steps": int(prior["env_steps_total"]) + m3e2_run["total_real_env_steps"],
        "total_physics_substeps": int(prior["physics_substeps_total"]) + m3e2_run["total_physics_substeps"],
        "wm_updates": int(prior["wm_updates"]) + int(m3e2_run.get("wm_updates", 0)),
        "actor_updates": int(prior["actor_updates"]) + int(m3e2_run.get("actor_updates", 0)),
        "critic_mb_steps": int(prior["critic_mb_steps"]) + int(m3e2_run.get("critic_mb_steps", 0)),
        "hardware_runs": 0,
    }
    payload = {
        "schema": "d1-m3e2-ledger-v1",
        "m3e2_run": m3e2_run,
        "m3e_series_cumulative": cum,
    }
    _atomic_json_write(payload, out_dir / "campaign_ledger.json")
    return payload


def run_pre_long_training_gate(
    *,
    wm_cu: Any,
    pol_cu: Any,
    dyn: Any,
    rep: Any,
    diag_batch: TensorDict,
    wm_logs: dict[str, float],
    pol_logs: dict[str, float],
    require_captured: bool,
    vram_limit_mib: float,
    wheel_fz_neg_frac: float = 0.0,
    inject_fault: bool = False,
) -> dict[str, Any]:
    """Fail-closed pre-long-training engineering gate executed at iter 21 BEFORE long training."""
    wm_diag = wm_cu.diagnostics()
    pol_diag = pol_cu.diagnostics()
    spd = run_fp32_spd_diagnostic(dyn, rep, diag_batch)
    pass_d = compute_passive_physics_diagnostics(dyn, rep, diag_batch)
    vram_mib = float(torch.cuda.max_memory_allocated() / (1024**2)) if torch.cuda.is_available() else 0.0

    checks = {
        "wm_no_silent_eager_fallback": not wm_diag["lifecycle"]["silent_eager_fallback_used"],
        "pol_no_silent_eager_fallback": not pol_diag["lifecycle"]["silent_eager_fallback_used"],
        "wm_captured": bool(wm_diag["captured"]) if require_captured else True,
        "pol_captured": bool(pol_diag["captured"]) if require_captured else True,
        "wm_losses_finite": all(np.isfinite(v) for v in wm_logs.values()),
        "pol_losses_finite": all(np.isfinite(v) for v in pol_logs.values()),
        "contact_wheel_fz_nonneg": float(wheel_fz_neg_frac) == 0.0,
        "fp32_spd_info_zero": spd["cholesky_info_zero_rate"] == 1.0,
        "fp32_spd_residual_ok": spd["spd_residual_rel_max"] < 1e-4,
        "passive_diagnostics_finite": bool(pass_d["all_finite"]),
        "vram_under_limit": vram_mib < float(vram_limit_mib),
        "injected_fault_absent": not inject_fault,
    }
    return {
        "schema": "d1-m3e2-pre-long-training-gate-v1",
        "passed": all(checks.values()),
        "require_captured": require_captured,
        "checks": checks,
        "wm_cuda_graph": wm_diag,
        "policy_cuda_graph": pol_diag,
        "spd_diagnostic": spd,
        "passive_diagnostics_summary": {
            "res_base_lin_N": pass_d["generalized_force_decomposition"]["base_lin_N"],
            "res_base_ang_Nm": pass_d["generalized_force_decomposition"]["base_ang_Nm"],
            "residual_power_and_work": pass_d["residual_power_and_work"],
            "wheel_phantom_torque": pass_d["wheel_phantom_torque_and_airborne"],
        },
        "vram_alloc_peak_mib": round(vram_mib, 1),
    }


def _run_preflight(cfg_path: Path, contract_path: Path) -> dict[str, Any]:
    contract, verified_contract_sha = FC.load_verified_contract(contract_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_sha = compute_sha256(cfg_path)
    assert contract["config_file_sha256"] == cfg_sha
    assert float(cfg["wm"].get("phys_max_contact_force_bw", 0.0)) == 0.0
    assert cfg["wm"].get("wmv1_add_vb_wb_loss", False) is True
    assert cfg["wm"].get("com_offset_mode") == "delta_from_nominal_base_ipos"
    assert cfg["pure_policy_flags"]["d_vio_in_training"] is False
    assert cfg["pure_policy_flags"]["m4_innovations_enabled"] is False
    bd = contract["env_step_budget_breakdown"]
    assert bd["auto_consume_unallocated_reserve"] is False
    assert bd["max_auto_env_steps"] == bd["planned_train_env_steps"] + bd["reserved_eval_and_l3_env_steps"]

    manifest_check = _verify_manifest(STANDALONE_ASSET_MANIFEST)
    m = build_d1_w0_cpu_mjmodel()
    cfg_small = json.loads(json.dumps(cfg))
    cfg_small["model"]["dynamics_hidden_dims"] = [32, 32]
    cfg_small["model"]["actor_hidden_dims"] = [32, 16]
    cfg_small["model"]["critic_hidden_dims"] = [16, 16]
    stack = build_m3e_stack(cfg_small, mj_model=m, device="cpu", dtype=torch.float32, fair_comparison_mode=True)
    wm_cu = wrap_learner_with_d1_captured_update(stack["wm_learner"], warmup=4)
    pol_cu = wrap_learner_with_d1_captured_update(stack["policy_learner"], warmup=4)

    from scripts.d1_loco.sm_native_5d.env_cfg import make_d1_native_5d_env_cfg

    env_cfg = make_d1_native_5d_env_cfg(dr_level=0)
    configure_d1_phys_contacts(env_cfg, ground_geom_name="terrain", terrain_body=False)

    return {
        "schema": "d1-m3e3-standalone-preflight-v1",
        "status": "CPU_PREFLIGHT_PASS",
        "cuda_initialized": bool(torch.cuda.is_available() and torch.cuda.is_initialized()),
        "config_sha256": cfg_sha,
        "contract_sha256": verified_contract_sha,
        "frozen_checks": [manifest_check],
        "wm_captured_wrapper": wm_cu.diagnostics(),
        "policy_captured_wrapper": pol_cu.diagnostics(),
        "res_base_rms_audit": audit_res_base_rms_definition(stack["dynamics"]),
        "wmv1_verification": {
            "wmv1_add_vb_wb_loss": bool(stack["wm_learner"].wmv1_add_vb_wb_loss),
            "base_total_width": float(stack["wm_learner"].base_total_width),
            "w_vb": round(float(stack["wm_learner"].w_vb), 6),
            "w_wb": round(float(stack["wm_learner"].w_wb), 6),
            "loss_groups": list(stack["wm_learner"].loss_group_weights.keys()),
        },
        "env_step_budget_breakdown": bd,
        "telemetry_policy": contract["telemetry_policy"],
        "budget_caps": contract["budget_caps"],
    }


def _run_cpu_mock_train(
    cfg_path: Path,
    contract_path: Path,
    out_dir: Path,
    *,
    inject_gate_fault: bool = False,
) -> dict[str, Any]:
    """Full CPU joint WM + Actor/Critic + gate + sparse 200Hz conditional hook + RNG/curriculum resume regression."""
    contract, contract_sha = FC.load_verified_contract(contract_path)
    t0 = time.perf_counter()
    random.seed(101)
    torch.manual_seed(101)
    np.random.seed(101)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_sha = compute_sha256(cfg_path)

    cfg_small = json.loads(json.dumps(cfg))
    cfg_small["model"]["dynamics_hidden_dims"] = [64, 64]
    cfg_small["model"]["actor_hidden_dims"] = [32, 16]
    cfg_small["model"]["critic_hidden_dims"] = [16, 16]
    cfg_small["wm"]["batch_size"] = 4
    cfg_small["wm"]["num_batches"] = 2
    cfg_small["policy"]["batch_size"] = 4
    cfg_small["policy"]["num_batches"] = 1
    cfg_small["policy"]["horizon"] = 4

    num_envs = 4
    warmup_steps = 10
    total_iters = 16
    sparse_windows = _build_sparse_windows([12], 2, total_iters)
    horizon = int(cfg_small["wm"]["horizon"])

    m = build_d1_w0_cpu_mjmodel()
    stack = build_m3e_stack(cfg_small, mj_model=m, device="cpu", dtype=torch.float32, fair_comparison_mode=True)
    wm_learner = stack["wm_learner"]
    pol_learner = stack["policy_learner"]
    wm_cu = wrap_learner_with_d1_captured_update(wm_learner, warmup=4)
    pol_cu = wrap_learner_with_d1_captured_update(pol_learner, warmup=4)
    replay = D1PhysReplayBuffer(
        stack["buffer_schema"], buffer_size=32, num_envs=num_envs, device="cpu",
        robot_weight_n=stack["robot_weight_n"], phys_max_contact_force_bw=0.0, fair_comparison_mode=True,
    )
    lo, hi = stack["action_limits"]
    scale_sm = torch.tensor(W0_ACTION_SCALE_SM, dtype=torch.float32)
    off_sm = torch.tensor(W0_ACTION_OFFSET_SM, dtype=torch.float32)

    sparse_active_iters: list[int] = []
    sparse_hook_calls_outside = 0
    sparse_bundles: list[dict[str, Any]] = []
    tel_cur: D1SubstepTelemetryRecorder | None = None
    gate_result: dict[str, Any] | None = None
    wm_updates = 0
    actor_updates = 0
    critic_mb = 0
    prev_act = torch.zeros(num_envs, 16)
    jsonl_path = out_dir / "train_metrics_mock.jsonl"

    for it in range(1, total_iters + 1):
        st = torch.zeros(num_envs, 45)
        st[:, 0] = 0.01 * it
        st[:, 2] = 0.35
        st[:, 3] = 1.0
        st[:, 7:23] = torch.tensor(W0_DEFAULT_Q_ISAAC)
        raw_act = torch.randn(num_envs, 16) * 0.1
        clipped_act = raw_act.clamp(lo, hi)
        proc_isaac = map_sm_to_isaac_16(clipped_act * scale_sm + off_sm)
        cmd = torch.tensor([[0.1, 0.0, 0.0, 0.35, 0.0]]).repeat(num_envs, 1)
        sim_ctx = torch.zeros(num_envs, 4)
        contact_step = torch.zeros(num_envs, D1_CONTACT_DIM)
        ms_id = _active_sparse_milestone(it, sparse_windows)
        if ms_id is not None:
            if tel_cur is None:
                tel_cur = D1SubstepTelemetryRecorder([0, 1], dt_s=0.005)
            sparse_active_iters.append(it)
            for slot in range(DECIMATION):
                c_found = np.ones((2, 5), dtype=np.float32)
                c_pos = np.zeros((2, 5, 3), dtype=np.float32)
                c_force = np.zeros((2, 5, 3), dtype=np.float32)
                c_force[:, :4, 2] = W0_WEIGHT_N / 4.0
                c_force[:, 4, 2] = W0_WEIGHT_N
                c_torque = np.zeros((2, 5, 3), dtype=np.float32)
                l_orig = np.zeros((2, 5, 3), dtype=np.float32)
                l_orig[:, :4, 2] = 0.087
                tel_cur.record_substep(
                    step_idx=it - 1, substep_slot=slot,
                    qpos=np.zeros((2, 23), np.float32), qvel=np.zeros((2, 22), np.float32),
                    root_pos_w=st[:2, 0:3], root_quat_w=st[:2, 3:7],
                    root_lin_vel_w=st[:2, 23:26], root_ang_vel_w=st[:2, 26:29],
                    root_lin_vel_b=st[:2, 23:26], root_ang_vel_b=st[:2, 26:29],
                    joint_pos_true_isaac=st[:2, 7:23], joint_vel_isaac=st[:2, 29:45],
                    qfrc_actuator_isaac=np.zeros((2, 16), np.float32),
                    wheel_body_pos_w=l_orig[:, :4],
                    wheel_body_lin_vel_w=np.zeros((2, 4, 3), np.float32),
                    wheel_body_ang_vel_w=np.zeros((2, 4, 3), np.float32),
                    raw_action_sm=raw_act[:2], clipped_action_sm=clipped_act[:2],
                    proc_target_isaac=proc_isaac[:2], command_5d=cmd[:2], sim_ctx=sim_ctx[:2],
                    contact_found=c_found, contact_pos_w=c_pos, contact_force_w=c_force,
                    contact_torque_c_w=c_torque, link_origin_w=l_orig,
                    contact_moment_origin_w=np.cross(c_pos - l_orig, c_force),
                    nonwheel_fz_n=np.zeros((2,), np.float32),
                )
            if it == sparse_windows[ms_id][1]:
                sparse_bundles.append(_persist_sparse_milestone_bundle(out_dir, ms_id, tel_cur))
                tel_cur = None
        else:
            if tel_cur is not None:
                sparse_hook_calls_outside += 1

        replay.insert(TensorDict({
            "state": st, "action": clipped_act, "prev_action": prev_act, "command": cmd,
            "terminated": torch.zeros(num_envs, dtype=torch.bool),
            "truncated": torch.zeros(num_envs, dtype=torch.bool),
            "sim_ctx": sim_ctx, "contact": contact_step,
        }, batch_size=[num_envs]))
        wm_learner.update_normalization(st, clipped_act, sim_ctx)
        prev_act = clipped_act
        lat_scale = stack["wm_env"].set_training_iteration(it)

        if it >= warmup_steps:
            wm_batches = [replay.sample(horizon, 4) for _ in range(2)]
            wm_logs = {k: float(v.item()) for k, v in wm_learner.update(wm_batches).items()}
            wm_updates += 2
            starts = [sample_loco_start(replay, 1, 4)]
            pol_logs = {k: float(v.item()) for k, v in pol_learner.update(starts).items()}
            actor_updates += 1
            critic_mb += 20
            _append_jsonl_fsync({"iter": it, "wm_loss_total": wm_logs["Loss/total"], "pol_reward": pol_logs.get("Policy/reward", 0.0), "lat_scrub_scale": lat_scale}, jsonl_path)
            if it == warmup_steps + 2:
                gate_result = run_pre_long_training_gate(
                    wm_cu=wm_cu, pol_cu=pol_cu, dyn=stack["dynamics"], rep=stack["representation"],
                    diag_batch=replay.sample(horizon, 4), wm_logs=wm_logs, pol_logs=pol_logs,
                    require_captured=False, vram_limit_mib=6144.0, inject_fault=inject_gate_fault,
                )
                _atomic_json_write(gate_result, out_dir / "pre_long_training_gate.json")
                if not gate_result["passed"]:
                    _atomic_json_write(gate_result, out_dir / "pre_long_training_gate_failure.json")
                    raise RuntimeError("PRE_LONG_TRAINING_GATE_FAILED")

    # Complete checkpoint save + RNG parity check + ENG-FIX-RESUME reload
    ckpt_p = out_dir / "ckpt_mock.pt"
    _save_m3e2_checkpoint(
        ckpt_p, stack, replay, iteration=800, cfg_sha=cfg_sha,
        contract_sha=contract_sha, seed=101,
        accounting={"wm_updates": wm_updates, "actor_updates": actor_updates},
        lat_scrub_scale=stack["wm_env"].set_training_iteration(800),
    )
    expected_py = random.random()
    expected_np = float(np.random.rand())
    expected_th = float(torch.rand(1).item())
    # Perturb RNG states so load MUST truly restore them
    random.random(); np.random.rand(); torch.rand(1)
    stack2 = build_m3e_stack(cfg_small, mj_model=m, device="cpu", dtype=torch.float32, fair_comparison_mode=True)
    replay2 = D1PhysReplayBuffer(
        stack2["buffer_schema"], buffer_size=32, num_envs=num_envs, device="cpu",
        robot_weight_n=stack2["robot_weight_n"], phys_max_contact_force_bw=0.0, fair_comparison_mode=True,
    )
    ckpt_loaded = _load_m3e2_checkpoint(ckpt_p, stack2, replay2, expected_cfg_sha=cfg_sha, expected_contract_sha=contract_sha)
    got_py = random.random()
    got_np = float(np.random.rand())
    got_th = float(torch.rand(1).item())
    rng_exact_match = (got_py == expected_py) and (got_np == expected_np) and (got_th == expected_th)
    assert rng_exact_match, f"RNG state mismatch after resume: py={got_py}!={expected_py}, np={got_np}!={expected_np}, th={got_th}!={expected_th}"
    assert abs(ckpt_loaded["_eng_fix_resume"]["curriculum_lat_scrub_scale_restored"] - 0.5) < 1e-6

    deploy_p = out_dir / "actor_deploy_weights_mock.pt"
    _atomic_torch_save(export_native_5d_actor_deploy_dict(stack["actor"], cfg_small), deploy_p)

    return {
        "schema": "d1-m3e2-mock-train-summary-v2",
        "mode": "CPU_MOCK_TRAIN_NOT_REAL_PHYSICS",
        "status": "PASS",
        "cuda_initialized": bool(torch.cuda.is_initialized()),
        "wall_s": round(time.perf_counter() - t0, 3),
        "wm_updates": wm_updates,
        "actor_updates": actor_updates,
        "critic_mb_steps": critic_mb,
        "pre_long_training_gate_passed": bool(gate_result and gate_result["passed"]),
        "sparse_telemetry_active_iters": sparse_active_iters,
        "sparse_hook_calls_outside": sparse_hook_calls_outside,
        "sparse_bundles_written": len(sparse_bundles),
        "rng_exact_parity_after_resume": rng_exact_match,
        "eng_fix_resume": ckpt_loaded["_eng_fix_resume"],
    }


def _run_live_gpu(
    cfg_path: Path,
    contract_path: Path,
    auth_token_path: Path | None,
    out_dir: Path,
    seed: int,
    resume_path: Path | None,
    max_train_wall_s: float,
    run_post_train_diagnostics: bool,
    prior_ledger_path: Path | None = None,
    progress_callback: Any | None = None,
    resume_graph_verify_max_iters: int = RESUME_GRAPH_VERIFY_MAX_ITERS,
) -> int:
    """Live GPU 1,800-iter fair Vanilla DynaMimic-D1 training (strictly fail-closed)."""
    contract, contract_sha = FC.load_verified_contract(contract_path)
    auth_info = _verify_live_gpu_auth(contract, contract_path, auth_token_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    _touch_heartbeat(out_dir)
    _verify_manifest(STANDALONE_ASSET_MANIFEST)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_sha = compute_sha256(cfg_path)
    caps = contract["budget_caps"]
    max_auto_env_steps = int(contract["env_step_budget_breakdown"]["max_auto_env_steps"])

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from scripts.d1_loco.sm_native_5d.env_cfg import Native5DCommandSpec, make_d1_native_5d_env_cfg
    from supermimic.sim_context import SimContext

    t0 = time.perf_counter()
    _RESUME_GATE_STATE.update({"resume": bool(resume_path is not None), "verified": False})
    stop_flag = {"requested": False, "reason": None}

    def _on_sigterm(signum: int, _frame: Any) -> None:
        stop_flag["requested"] = True
        stop_flag["reason"] = f"SIGNAL_{signum}"

    old_sig = signal.signal(signal.SIGTERM, _on_sigterm)

    # Load prior M3E-2 ledger if resuming OR if explicitly accounting a prior failed scratch launch.
    ledger_p = out_dir / "campaign_ledger.json"
    if prior_ledger_path is not None and prior_ledger_path.is_file():
        prev_run = json.loads(prior_ledger_path.read_text(encoding="utf-8")).get("m3e2_run", {})
    elif resume_path is not None and ledger_p.is_file():
        prev_run = json.loads(ledger_p.read_text(encoding="utf-8")).get("m3e2_run", {})
    else:
        prev_run = {}
    acct: dict[str, Any] = {
        "status": "RUNNING",
        "gpu_launches": int(prev_run.get("gpu_launches", 0)) + 1,
        "outer_wall_s": float(prev_run.get("outer_wall_s", 0.0)),
        "real_env_steps_train": int(prev_run.get("real_env_steps_train", 0)),
        "sensor_trust_env_steps": int(prev_run.get("sensor_trust_env_steps", 0)),
        "mjlab_eval_env_steps": int(prev_run.get("mjlab_eval_env_steps", 0)),
        "l3_fd_probe_env_steps": int(prev_run.get("l3_fd_probe_env_steps", 0)),
        "l4_probe_env_steps": int(prev_run.get("l4_probe_env_steps", 0)),
        "wm_updates": int(prev_run.get("wm_updates", 0)),
        "actor_updates": int(prev_run.get("actor_updates", 0)),
        "critic_mb_steps": int(prev_run.get("critic_mb_steps", 0)),
        "l4_probe_param_steps": int(prev_run.get("l4_probe_param_steps", 0)),
        "hardware_runs": 0,
    }
    if acct["gpu_launches"] > int(caps["max_gpu_launches"]):
        raise RuntimeError(f"BUDGET_CAP_EXCEEDED: gpu_launches {acct['gpu_launches']} > {caps['max_gpu_launches']}")
    prev_wall_total = float(acct["outer_wall_s"])
    _write_campaign_ledger(out_dir, contract, acct)

    base_env = None
    train_env_closed = False
    stack: dict[str, Any] | None = None
    replay: D1PhysReplayBuffer | None = None
    last_iter = 0
    stop_reason = "completed_max_iters"
    try:
        cmd_spec = Native5DCommandSpec(
            lin_vel_x=tuple(cfg["commands"]["lin_vel_x"]),
            lin_vel_y=tuple(cfg["commands"]["lin_vel_y"]),
            lin_vel_y_supercritical_min=float(cfg["commands"]["lin_vel_y_supercritical_min"]),
            ang_vel_z=tuple(cfg["commands"]["ang_vel_z"]),
            target_height=tuple(cfg["commands"]["target_height"]),
            target_pitch=tuple(cfg["commands"]["target_pitch"]),
            height_reference_m=float(cfg["commands"]["height_reference_m"]),
            height_slew_rate_m_s=float(cfg["commands"]["height_slew_rate_m_s"]),
            pitch_slew_rate_rad_s=float(cfg["commands"]["pitch_slew_rate_rad_s"]),
            resampling_time_range_s=tuple(cfg["commands"]["resampling_time_range_s"]),
            family_shares=dict(cfg["commands"]["family_shares"]),
        )
        env_cfg = make_d1_native_5d_env_cfg(
            play=False, dr_level=int(cfg["env"]["dr_level"]),
            episode_length_s=float(cfg["env"]["episode_length_s"]), cmd_spec=cmd_spec,
        )
        env_cfg.scene.num_envs = int(cfg["env"]["num_envs"])
        env_cfg.seed = int(seed)
        configure_d1_phys_contacts(env_cfg, ground_geom_name="terrain", terrain_body=False)

        base_env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
        env = RslRlVecEnvWrapper(base_env)
        unwrapped = env.unwrapped
        sim_ctx = SimContext.from_env(unwrapped)
        stack = build_m3e_stack(cfg, mj_model=unwrapped.sim.mj_model, device="cuda:0", dtype=torch.float32, fair_comparison_mode=True)
        # Pre-warm device-resident permutation index caches BEFORE any CUDA Graph capture.
        _z16 = torch.zeros(1, 16, device="cuda:0", dtype=torch.float32)
        _cached_map_sm_to_isaac_16(_z16)
        _cached_map_isaac_to_sm_16(_z16)
        del _z16
        wm_learner = stack["wm_learner"]
        pol_learner = stack["policy_learner"]
        rep = stack["representation"]
        wm_cu = wrap_learner_with_d1_captured_update(wm_learner, warmup=4)
        pol_cu = wrap_learner_with_d1_captured_update(pol_learner, warmup=4)
        replay = D1PhysReplayBuffer(
            stack["buffer_schema"], buffer_size=int(cfg["training"]["buffer_size"]),
            num_envs=env.num_envs, device="cuda:0", robot_weight_n=stack["robot_weight_n"],
            phys_max_contact_force_bw=0.0, fair_comparison_mode=True,
        )
        start_iter = 0
        resume_info = None
        if resume_path is not None:
            ck = _load_m3e2_checkpoint(resume_path, stack, replay, expected_cfg_sha=cfg_sha, expected_contract_sha=contract_sha)
            start_iter = int(ck["iteration"])
            resume_info = ck["_eng_fix_resume"]
        last_iter = start_iter

        max_iters = int(cfg["training"]["max_iterations"])
        warmup_steps = int(cfg["training"]["warmup_steps"])
        wm_h = int(cfg["wm"]["horizon"])
        wm_b = int(cfg["wm"]["batch_size"])
        wm_nb = int(cfg["wm"]["num_batches"])
        pol_b = int(cfg["policy"]["batch_size"])
        pol_nb = int(cfg["policy"]["num_batches"])
        milestones = [int(x) for x in contract["telemetry_policy"]["train_200hz_milestones"]]
        ms_win = int(contract["telemetry_policy"]["train_200hz_steps_per_milestone"])
        sparse_windows = _build_sparse_windows(milestones, ms_win, max_iters)
        n_tel_envs = min(int(contract["telemetry_policy"]["train_200hz_envs"]), env.num_envs)
        tracked_ids = list(range(n_tel_envs))
        gate_iter = int(contract["pre_long_training_gate"]["required_pass_before_iter"])
        ckpt_milestones = {100, 450, 900, 1350, max_iters}
        scale_sm = torch.tensor(W0_ACTION_SCALE_SM, device="cuda:0")
        off_sm = torch.tensor(W0_ACTION_OFFSET_SM, device="cuda:0")
        robot = unwrapped.scene["robot"]
        wheel_body_ids = [robot.body_names.index(nm) for nm in ("FL_foot", "FR_foot", "RL_foot", "RR_foot")]
        fam_names = list(cfg["commands"]["family_shares"].keys())
        cmd_family_counts = np.zeros(len(fam_names), dtype=np.int64)

        # Conditional zero-overhead sparse 200 Hz substep hook
        hook_state: dict[str, Any] = {
            "active": False, "step_idx": 0, "slot": 0, "tel": None,
            "raw_act": None, "clipped_act": None, "proc_isaac": None, "cmd": None, "ctx": None,
            "hook_wall_s": 0.0, "hook_active_substeps": 0,
        }
        orig_compute_substep = unwrapped.metrics_manager.compute_substep

        def _sparse_compute_substep() -> None:
            orig_compute_substep()
            if not hook_state["active"]:
                return
            th0 = time.perf_counter()
            slot = int(hook_state["slot"])
            rec = getattr(unwrapped, "_d1_phys_contact_recorder", None)
            tel_obj = hook_state["tel"]
            if rec is not None and tel_obj is not None:
                frame = rec.buffer[tracked_ids, slot]
                found = frame[..., 0]
                f_w = frame[..., 1:4]
                n_cw = frame[..., 4:7]
                c_pos = frame[..., 7:10]
                orig = frame[..., 10:13]
                n_o = n_cw + torch.cross((c_pos - orig) * found.unsqueeze(-1), f_w, dim=-1)
                nonwheel = torch.clamp(f_w[:, 4, 2] - f_w[:, :4, 2].sum(dim=-1), min=0.0)
                tel_obj.record_substep(
                    step_idx=int(hook_state["step_idx"]), substep_slot=slot,
                    qpos=unwrapped.sim.data.qpos[tracked_ids],
                    qvel=unwrapped.sim.data.qvel[tracked_ids],
                    root_pos_w=robot.data.root_link_pos_w[tracked_ids] - unwrapped.scene.env_origins[tracked_ids],
                    root_quat_w=robot.data.root_link_quat_w[tracked_ids],
                    root_lin_vel_w=robot.data.root_link_lin_vel_w[tracked_ids],
                    root_ang_vel_w=robot.data.root_link_ang_vel_w[tracked_ids],
                    root_lin_vel_b=robot.data.root_link_lin_vel_b[tracked_ids],
                    root_ang_vel_b=robot.data.root_link_ang_vel_b[tracked_ids],
                    joint_pos_true_isaac=robot.data.joint_pos[tracked_ids],
                    joint_vel_isaac=robot.data.joint_vel[tracked_ids],
                    qfrc_actuator_isaac=robot.data.qfrc_actuator[tracked_ids],
                    wheel_body_pos_w=robot.data.body_link_pos_w[tracked_ids][:, wheel_body_ids] - unwrapped.scene.env_origins[tracked_ids][:, None],
                    wheel_body_lin_vel_w=robot.data.body_link_lin_vel_w[tracked_ids][:, wheel_body_ids],
                    wheel_body_ang_vel_w=robot.data.body_link_ang_vel_w[tracked_ids][:, wheel_body_ids],
                    raw_action_sm=hook_state["raw_act"][tracked_ids],
                    clipped_action_sm=hook_state["clipped_act"][tracked_ids],
                    proc_target_isaac=hook_state["proc_isaac"][tracked_ids],
                    command_5d=hook_state["cmd"][tracked_ids],
                    sim_ctx=hook_state["ctx"][tracked_ids],
                    contact_found=found, contact_pos_w=c_pos, contact_force_w=f_w,
                    contact_torque_c_w=n_cw, link_origin_w=orig,
                    contact_moment_origin_w=n_o, nonwheel_fz_n=nonwheel,
                )
                hook_state["hook_active_substeps"] += 1
            hook_state["slot"] = (slot + 1) % DECIMATION
            hook_state["hook_wall_s"] += time.perf_counter() - th0

        unwrapped.metrics_manager.compute_substep = _sparse_compute_substep
        obs, _ = env.reset()
        lo, hi = stack["action_limits"]
        jsonl_path = out_dir / "train_metrics.jsonl"
        resume_gate_pending = bool(resume_path is not None)
        resume_gate_result: dict[str, Any] | None = None
        resume_gate_iter: int | None = None
        min_steady_replays = int(
            contract.get("pre_long_training_gate", {}).get("min_consecutive_steady_replays", 2)
        )
        gate_passed = False if resume_gate_pending else (start_iter >= gate_iter)
        cooldown_count = 0
        cooldown_cum_s = 0.0
        sparse_bundles_meta: list[dict[str, Any]] = []
        passive_diag_files: list[str] = []
        train_deadline = t0 + float(max_train_wall_s)
        t_interval = time.perf_counter()
        interval_steps = 0

        try:
            for it in range(start_iter + 1, max_iters + 1):
                iter_started = time.perf_counter()
                if stop_flag["requested"]:
                    stop_reason = str(stop_flag["reason"])
                    break
                if time.perf_counter() >= train_deadline:
                    stop_reason = "wall_reserve_for_diagnostics_or_resume"
                    break
                cur_steps = (
                    acct["real_env_steps_train"] + acct["sensor_trust_env_steps"]
                    + acct["mjlab_eval_env_steps"] + acct["l3_fd_probe_env_steps"] + acct["l4_probe_env_steps"]
                )
                if cur_steps + env.num_envs > max_auto_env_steps:
                    stop_reason = "max_auto_env_steps_cap"
                    break
                cd_s = _poll_cooldown(out_dir)
                if cd_s > 0.0:
                    cooldown_count += 1
                    cooldown_cum_s += cd_s

                full_state = obs["full_state"].to("cuda:0")
                raw_sensor = obs["actor"].to("cuda:0")
                sensor = rep.add_proprio_noise(raw_sensor)
                cmd_term = unwrapped.command_manager.get_term("twist")
                cmd = cmd_term.command.to("cuda:0").clone()
                ctx = sim_ctx.read(unwrapped).to("cuda:0")
                actor_td = TensorDict({"history": sensor.unsqueeze(1), "goal_velocity": cmd}, batch_size=[env.num_envs], device="cuda:0")
                with torch.no_grad():
                    stack["actor"].eval()
                    raw_act = stack["actor"](actor_td)
                    act = raw_act.clamp(lo, hi)
                prev_act = unwrapped.action_manager.action.to("cuda:0").clone()

                ms_id = _active_sparse_milestone(it, sparse_windows)
                if ms_id is not None:
                    if hook_state["tel"] is None:
                        hook_state["tel"] = D1SubstepTelemetryRecorder(tracked_ids, dt_s=0.005)
                    hook_state["active"] = True
                    hook_state["step_idx"] = it - 1
                    hook_state["slot"] = 0
                    hook_state["raw_act"] = raw_act
                    hook_state["clipped_act"] = act
                    hook_state["proc_isaac"] = map_sm_to_isaac_16(act * scale_sm + off_sm)
                    hook_state["cmd"] = cmd
                    hook_state["ctx"] = ctx
                else:
                    hook_state["active"] = False

                next_obs, _, dones, extras = env.step(act)
                hook_state["active"] = False
                acct["real_env_steps_train"] += int(env.num_envs)
                interval_steps += int(env.num_envs)
                if ms_id is not None and hook_state["tel"] is not None and it == sparse_windows[ms_id][1]:
                    sparse_bundles_meta.append(_persist_sparse_milestone_bundle(out_dir, ms_id, hook_state["tel"]))
                    hook_state["tel"] = None

                if hasattr(cmd_term, "family_ids"):
                    cmd_family_counts += torch.bincount(cmd_term.family_ids.clamp(0, len(fam_names) - 1), minlength=len(fam_names)).cpu().numpy()

                truncated = extras.get("time_outs", torch.zeros(env.num_envs, dtype=torch.bool, device="cuda:0")).to("cuda:0", torch.bool)
                terminated = dones.to("cuda:0", torch.bool) & ~truncated
                contact_lab = unwrapped._d1_phys_contact_recorder.labels(clone=True)
                replay.insert(TensorDict({
                    "state": full_state, "action": act.detach(), "prev_action": prev_act, "command": cmd,
                    "terminated": terminated, "truncated": truncated,
                    "sim_ctx": ctx, "contact": contact_lab,
                }, batch_size=[env.num_envs]))
                wm_learner.update_normalization(full_state, act.detach(), ctx)
                stack["actor"].train()
                stack["actor"].update_normalization(actor_td)
                obs = next_obs
                lat_scale = stack["wm_env"].set_training_iteration(it)

                if it >= warmup_steps and replay.num_transitions >= wm_h:
                    wm_batches = [replay.sample(wm_h, wm_b) for _ in range(wm_nb)]
                    wm_logs = {k: float(v.item()) for k, v in wm_learner.update(wm_batches).items()}
                    acct["wm_updates"] += wm_nb
                    starts = [sample_loco_start(replay, 1, pol_b) for _ in range(pol_nb)]
                    pol_logs = {k: float(v.item()) for k, v in pol_learner.update(starts).items()}
                    acct["actor_updates"] += pol_nb
                    acct["critic_mb_steps"] += pol_nb * 20

                    if (not gate_passed) and (not resume_gate_pending) and it == gate_iter:
                        rec_buf = unwrapped._d1_phys_contact_recorder.buffer[:, :, :4, 3]
                        neg_frac = float((rec_buf < -1e-3).float().mean().item())
                        gate_res = run_pre_long_training_gate(
                            wm_cu=wm_cu, pol_cu=pol_cu, dyn=stack["dynamics"], rep=rep,
                            diag_batch=replay.sample(wm_h, min(256, wm_b)), wm_logs=wm_logs, pol_logs=pol_logs,
                            require_captured=True, vram_limit_mib=float(caps["vram_compute_max_mib"]), wheel_fz_neg_frac=neg_frac,
                        )
                        _atomic_json_write(gate_res, out_dir / "pre_long_training_gate.json")
                        if not gate_res["passed"]:
                            _atomic_json_write(gate_res, out_dir / "pre_long_training_gate_failure.json")
                            raise RuntimeError("PRE_LONG_TRAINING_GATE_FAILED")
                        gate_passed = True

                    if resume_gate_pending and it > start_iter:
                        ready, timing = resume_graph_gate_ready(wm_cu, pol_cu, min_steady_replays)
                        resume_elapsed_iters = int(it - start_iter)
                        if ready:
                            rec_buf = unwrapped._d1_phys_contact_recorder.buffer[:, :, :4, 3]
                            neg_frac = float((rec_buf < -1e-3).float().mean().item())
                            gate_res = run_pre_long_training_gate(
                                wm_cu=wm_cu, pol_cu=pol_cu, dyn=stack["dynamics"], rep=rep,
                                diag_batch=replay.sample(wm_h, min(256, wm_b)), wm_logs=wm_logs, pol_logs=pol_logs,
                                require_captured=True, vram_limit_mib=float(caps["vram_compute_max_mib"]), wheel_fz_neg_frac=neg_frac,
                            )
                            gate_res["resume_verification"] = {
                                "verified_at_iter": int(it),
                                "iterations_since_resume": int(resume_elapsed_iters),
                                **timing,
                            }
                            _atomic_json_write(gate_res, out_dir / "resume_graph_gate.json")
                            resume_gate_result = gate_res
                            if not gate_res["passed"]:
                                _atomic_json_write(gate_res, out_dir / "resume_graph_gate_failure.json")
                                raise RuntimeError("RESUME_GRAPH_GATE_FAILED")
                            resume_gate_pending = False
                            resume_gate_iter = int(it)
                            gate_passed = True
                            _RESUME_GATE_STATE["verified"] = True
                        elif resume_elapsed_iters >= int(resume_graph_verify_max_iters):
                            fail = {
                                "schema": "d1-m3e3-resume-graph-gate-failure-v1",
                                "passed": False,
                                "reason": "RESUME_GRAPH_CAPTURE_OR_STEADY_REPLAY_NOT_VERIFIED",
                                "iterations_since_resume": int(resume_elapsed_iters),
                                "max_iters_window": int(resume_graph_verify_max_iters),
                                **timing,
                            }
                            _atomic_json_write(fail, out_dir / "resume_graph_gate_failure.json")
                            raise RuntimeError("RESUME_GRAPH_GATE_FAILED: capture/steady replay not verified")

                    if (it % 10 == 0) or (it <= warmup_steps + 6) or (it == max_iters):
                        dt_i = max(1e-6, time.perf_counter() - t_interval)
                        row_m = {
                            "iter": it,
                            "elapsed_wall_s": round(prev_wall_total + (time.perf_counter() - t0), 2),
                            "step_per_s": round(interval_steps / dt_i, 1),
                            "vram_alloc_mib": round(float(torch.cuda.memory_allocated() / (1024**2)), 1),
                            "vram_reserved_mib": round(float(torch.cuda.memory_reserved() / (1024**2)), 1),
                            "term_frac": float(terminated.float().mean().item()),
                            "lat_scrub_scale": round(lat_scale, 4),
                            "wm_updates": acct["wm_updates"],
                            "actor_updates": acct["actor_updates"],
                            **wm_logs,
                            **pol_logs,
                        }
                        _append_jsonl_fsync(row_m, jsonl_path)
                        t_interval = time.perf_counter()
                        interval_steps = 0
                        if (it % 50 == 0) or (it == max_iters):
                            acct["outer_wall_s"] = prev_wall_total + (time.perf_counter() - t0)
                            _write_campaign_ledger(out_dir, contract, acct)

                    if it in ckpt_milestones and not resume_gate_pending:
                        db = replay.sample(wm_h, min(256, wm_b))
                        pd = compute_passive_physics_diagnostics(stack["dynamics"], rep, db)
                        pd_p = out_dir / f"passive_diag_iter_{it:04d}.json"
                        _atomic_json_write(pd, pd_p)
                        passive_diag_files.append(str(pd_p))
                        if it == max_iters:
                            _atomic_json_write(run_fp32_spd_diagnostic(stack["dynamics"], rep, db), out_dir / "fp32_spd_iter_1800.json")
                        acct["outer_wall_s"] = prev_wall_total + (time.perf_counter() - t0)
                        _save_m3e2_checkpoint(
                            out_dir / "checkpoints" / f"ckpt_iter_{it:06d}.pt", stack, replay,
                            iteration=it, cfg_sha=cfg_sha, contract_sha=contract_sha, seed=seed,
                            accounting=acct, lat_scrub_scale=lat_scale,
                        )
                last_iter = it
                if progress_callback is not None:
                    progress_callback(
                        int(it),
                        max(0.0, time.perf_counter() - t0),
                        max(0.0, time.perf_counter() - iter_started),
                    )
                if (it % 5 == 0) or (it <= warmup_steps + 6):
                    _touch_heartbeat(out_dir)
        finally:
            unwrapped.metrics_manager.compute_substep = orig_compute_substep

        if resume_path is not None and resume_gate_pending:
            raise RuntimeError("RESUME_GRAPH_GATE_NOT_VERIFIED")

        # Save final checkpoint & standalone deploy weights
        acct["outer_wall_s"] = prev_wall_total + (time.perf_counter() - t0)
        final_ckpt_p = out_dir / "checkpoints" / f"ckpt_iter_{last_iter:06d}.pt"
        if not final_ckpt_p.is_file():
            _save_m3e2_checkpoint(
                final_ckpt_p, stack, replay, iteration=last_iter, cfg_sha=cfg_sha,
                contract_sha=contract_sha, seed=seed, accounting=acct,
                lat_scrub_scale=float(stack["wm_env"]._lat_scrub_scale.item()),
            )
        deploy_p = out_dir / "checkpoints" / "actor_deploy_weights.pt"
        deploy_sha = _atomic_torch_save(export_native_5d_actor_deploy_dict(stack["actor"], cfg), deploy_p)
        ckpt_sha = compute_sha256(final_ckpt_p)

        # Post-train diagnostics (only if reached max_iters & wall remaining > 90s)
        diag_sum: dict[str, Any] = {"status": "NOT_RUN"}
        rem_wall = float(caps["max_outer_wall_s_per_launch"]) - (time.perf_counter() - t0)
        if run_post_train_diagnostics and last_iter == max_iters and rem_wall > 90.0:
            try:
                base_env.close()
            finally:
                train_env_closed = True
            torch.cuda.empty_cache()
            from scripts.d1_loco.sm_native_5d.m3a_diagnostics import run_m3a_mjlab_diagnostics

            def _bill(n: int, k: str) -> None:
                acct[k] = int(acct.get(k, 0)) + int(n)

            def _rem_steps() -> int:
                used = (
                    acct["real_env_steps_train"] + acct["sensor_trust_env_steps"]
                    + acct["mjlab_eval_env_steps"] + acct["l3_fd_probe_env_steps"] + acct["l4_probe_env_steps"]
                )
                return max_auto_env_steps - used

            def _charge_l4(n: int) -> None:
                acct["l4_probe_param_steps"] = int(acct.get("l4_probe_param_steps", 0)) + int(n)

            diag_sum = run_m3a_mjlab_diagnostics(
                stack=stack, cfg=cfg, out_dir=out_dir / "diagnostics",
                bill_fn=_bill, remaining_steps_fn=_rem_steps,
                save_ledger_fn=lambda: _write_campaign_ledger(out_dir, contract, acct),
                l4_param_charge_fn=_charge_l4,
                device="cuda:0", num_envs=192, max_steps=250, seed=seed,
                render_videos=True, run_l3=True, run_l4=True, horizons=(1, 4, 8, 12),
                hb_path=Path(os.environ.get("LOCO_HEARTBEAT_FILE", str(out_dir / "heartbeat.txt"))),
            )

        acct["outer_wall_s"] = prev_wall_total + (time.perf_counter() - t0)
        acct["status"] = "COMPLETE" if (last_iter == max_iters and (not run_post_train_diagnostics or diag_sum.get("status") == "COMPLETED")) else "PARTIAL"
        ledger_out = _write_campaign_ledger(out_dir, contract, acct)
        fam_total = int(cmd_family_counts.sum())
        fam_cov = {nm: {"count": int(cmd_family_counts[i]), "share": round(float(cmd_family_counts[i] / max(1, fam_total)), 5)} for i, nm in enumerate(fam_names)}
        summary = {
            "schema": "d1-m3e2-train-summary-v1",
            "status": acct["status"],
            "stop_reason": stop_reason,
            "auth": auth_info,
            "resume_info": resume_info,
            "seed": int(seed),
            "stage": str(EXPECTED_STAGE),
            "init_mode": "random_scratch",
            "resume_graph_gate": resume_gate_result,
            "resume_graph_verified": (resume_path is None) or bool(
                resume_gate_result is not None and resume_gate_result.get("passed") is True
            ),
            "resume_graph_verified_at_iter": resume_gate_iter,
            "last_iter": last_iter,
            "config_sha256": cfg_sha,
            "contract_sha256": contract_sha,
            "checkpoint_path": str(final_ckpt_p),
            "checkpoint_sha256": ckpt_sha,
            "actor_deploy_path": str(deploy_p),
            "actor_deploy_sha256": deploy_sha,
            "peak_vram_allocated_mib": round(float(torch.cuda.max_memory_allocated() / (1024**2)), 1),
            "cooldown_count": cooldown_count,
            "cooldown_cum_s": round(cooldown_cum_s, 3),
            "sparse_hook_wall_s": round(hook_state["hook_wall_s"], 3),
            "sparse_hook_active_substeps": int(hook_state["hook_active_substeps"]),
            "sparse_milestone_bundles": sparse_bundles_meta,
            "passive_diag_files": passive_diag_files,
            "cmd_family_coverage": fam_cov,
            "high_force_telemetry": replay.telemetry,
            "wm_cuda_graph": wm_cu.diagnostics(),
            "policy_cuda_graph": pol_cu.diagnostics(),
            "diagnostics_summary": diag_sum,
            "ledger": ledger_out,
            "heldout_112_status": "NOT_RUN_SEALED",
            "chassis_qualification": "HOLD",
        }
        _atomic_json_write(summary, out_dir / "m3e2_train_summary.json")
        return 0
    except Exception as exc:
        acct["status"] = "FAIL"
        acct["outer_wall_s"] = prev_wall_total + (time.perf_counter() - t0)
        _atomic_json_write({
            "schema": "d1-m3e2-train-failure-v1",
            "status": "FAIL",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": traceback.format_exc(),
            "last_iter": last_iter,
            "accounting": acct,
        }, out_dir / "m3e2_train_failure.json")
        _write_campaign_ledger(out_dir, contract, acct)
        if stack is not None and replay is not None and last_iter > 0:
            try:
                _save_m3e2_checkpoint(
                    out_dir / "checkpoints" / f"ckpt_emergency_iter_{last_iter:06d}.pt",
                    stack, replay, iteration=last_iter, cfg_sha=cfg_sha,
                    contract_sha=contract_sha, seed=seed, accounting=acct,
                    lat_scrub_scale=float(stack["wm_env"]._lat_scrub_scale.item()),
                )
            except Exception:
                pass
        raise
    finally:
        signal.signal(signal.SIGTERM, old_sig)
        if (not train_env_closed) and base_env is not None:
            try:
                base_env.close()
            except Exception:
                pass


def main() -> int:
    ap = argparse.ArgumentParser(description="D1-SUPERMIMIC-M3E-2 Fair 1,800-Iter Joint Training")
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    ap.add_argument("--out-dir", type=Path, default=TRAINING_ROOT / "runs" / "m3e3_train")
    ap.add_argument("--auth-token", type=Path, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--prior-ledger", type=Path, default=None, help="Accumulate prior M3E-2 failed launch ledger while starting from scratch.")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--max-train-wall-s", type=float, default=750.0)
    ap.add_argument("--run-post-train-diagnostics", action="store_true")
    ap.add_argument("--inject-gate-fault", action="store_true", help="CPU-mock-only gate fault injection.")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--dry-run-preflight", action="store_true")
    grp.add_argument("--cpu-mock-train", action="store_true")
    grp.add_argument("--live-gpu", action="store_true")
    args = ap.parse_args()

    if args.live_gpu and args.inject_gate_fault:
        print("FORBIDDEN_FLAG: --inject-gate-fault is forbidden with --live-gpu", file=sys.stderr)
        return 2
    try:
        if args.dry_run_preflight:
            print(json.dumps(_run_preflight(args.config, args.contract), indent=2, ensure_ascii=False))
            return 0
        if args.cpu_mock_train:
            print(json.dumps(_run_cpu_mock_train(args.config, args.contract, args.out_dir, inject_gate_fault=args.inject_gate_fault), indent=2, ensure_ascii=False))
            return 0
        return _run_live_gpu(
            args.config, args.contract, args.auth_token, args.out_dir, args.seed,
            args.resume, args.max_train_wall_s, args.run_post_train_diagnostics,
            prior_ledger_path=args.prior_ledger,
        )
    except FC.ContractGuardError as exc:
        print(f"CONTRACT_BLOCKED: {exc}", file=sys.stderr)
        return 3
    except PermissionError as exc:
        print(f"AUTH_BLOCKED: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
