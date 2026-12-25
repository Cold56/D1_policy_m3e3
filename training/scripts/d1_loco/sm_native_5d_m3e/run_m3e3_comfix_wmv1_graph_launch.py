#!/usr/bin/env python3
"""Standalone M3E-3 reproduction entry point for `DynaMimic-D1 COMFix+WM-V1`.

Supports three CPU/GPU modes:
  --dry-run-preflight : CPU-only frozen-asset / config / stack / graph-class preflight (0 GPU).
  --cpu-mock-train    : Full joint WM + Actor/Critic + pre-long gate + sparse 200 Hz hook +
                        checkpoint/RNG/curriculum resume regression on synthetic CPU data
                        (NOT real physics; 0 GPU).
  --live-gpu          : Real 1,800-iteration mjlab (MuJoCo Warp) joint training from random
                        scratch (seed 101, 1024 envs) with dual CUDA Graph capture, iter-22
                        steady-replay gate, rolling checkpoints and full-state resume.
                        Requires an explicit user-authorized GPU environment; not executed
                        during the isolated construction round.

Sole scientific variable vs frozen `DynaMimic-D1 Vanilla-COMFix`:
  wm.wmv1_add_vb_wb_loss: false -> true (direct v_b/w_b MSE over /44.0, 0% dilution).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

for _tv in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "TORCHINDUCTOR_COMPILE_THREADS",
):
    os.environ.setdefault(_tv, "2")

import torch

try:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

TRAINING_ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = TRAINING_ROOT.parent
for _p in (str(TRAINING_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.d1_loco.sm_native_5d_m3e import d1_phys_learner as learner  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e import run_m3e2_train as train  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e.d1_comfix_model import COMFIX_MODE, GraphDynamicsCOMFix  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e import frozen_contract as FC  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e import repro_ledger as RL  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e.launch_m3e3 import (  # noqa: E402
    KEY_MILESTONE_ITERS,
    M3E3_CFG_PATH,
    M3E3_CFG_SHA,
    M3E3_CONTRACT_PATH,
    M3E3_STAGE,
    compute_safe_train_wall_s,
    m3e3_launch_entry,
    prune_rolling_checkpoints,
)

MAX_ITERS = 1800
NUM_ENVS = 1024


def _run_m3e3_preflight(cfg_path: Path, contract_path: Path) -> dict[str, Any]:
    from scripts.d1_loco.sm_native_5d.env_cfg import make_d1_native_5d_env_cfg
    from scripts.d1_loco.sm_native_5d_m3e.d1_captured_update import (
        wrap_learner_with_d1_captured_update as _wrap_raw,
    )
    from scripts.d1_loco.sm_native_5d_m3e.d1_dynamics import build_d1_w0_cpu_mjmodel
    from scripts.d1_loco.sm_native_5d_m3e.d1_phys_contacts import configure_d1_phys_contacts
    from scripts.d1_loco.sm_native_5d_m3e.d1_phys_diagnostics import audit_res_base_rms_definition

    contract, verified_contract_sha = FC.load_verified_contract(contract_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_sha = train.compute_sha256(cfg_path)
    if cfg_sha != M3E3_CFG_SHA:
        raise RuntimeError(f"M3E3_CFG_SHA mismatch: {cfg_sha}")
    if contract.get("config_file_sha256") != cfg_sha:
        raise RuntimeError("CONTRACT_CONFIG_SHA_MISMATCH")
    if contract.get("stage") != M3E3_STAGE:
        raise RuntimeError(f"STAGE_MISMATCH: {contract.get('stage')!r}")
    if cfg["wm"].get("wmv1_add_vb_wb_loss") is not True:
        raise RuntimeError("WMV1 flag must be true")
    if float(cfg["wm"].get("nominal_error_root_lin_vel")) != 0.15:
        raise RuntimeError("nominal_error_root_lin_vel changed")
    if float(cfg["wm"].get("nominal_error_root_ang_vel")) != 0.25:
        raise RuntimeError("nominal_error_root_ang_vel changed")
    if cfg["wm"].get("com_offset_mode") != COMFIX_MODE:
        raise RuntimeError(f"COMFix mode mismatch: {cfg['wm'].get('com_offset_mode')!r}")
    if float(cfg["wm"].get("phys_max_contact_force_bw", 0.0)) != 0.0:
        raise RuntimeError("phys_max_contact_force_bw must be 0.0")
    ppf = cfg["pure_policy_flags"]
    if ppf.get("init_mode") != "random_scratch" or ppf.get("init_checkpoint") is not None:
        raise RuntimeError("random_scratch init contract violated")
    if ppf.get("d_vio_in_training") is not False or ppf.get("m4_innovations_enabled") is not False:
        raise RuntimeError("pure BASE policy flags violated")
    caps = contract["training_budget_caps"]
    if bool(caps.get("auto_consume_train_reserve")) is not False:
        raise RuntimeError("auto_consume_train_reserve must be false")
    bd = contract["env_step_budget_breakdown"]
    if bd["max_auto_env_steps"] != bd["planned_train_env_steps"] + bd["reserved_eval_and_l3_env_steps"]:
        raise RuntimeError("env step budget breakdown mismatch")
    if contract.get("training_spec", {}).get("seed") != 101:
        raise RuntimeError("training_spec seed must be 101")
    if int(contract["pre_long_training_gate"]["required_pass_before_iter"]) != 22:
        raise RuntimeError("pre-long gate timing mismatch")

    manifest_check = train._verify_manifest(train.STANDALONE_ASSET_MANIFEST)
    mj_model = build_d1_w0_cpu_mjmodel()
    cfg_small = json.loads(json.dumps(cfg))
    cfg_small["model"]["dynamics_hidden_dims"] = [32, 32]
    cfg_small["model"]["actor_hidden_dims"] = [32, 16]
    cfg_small["model"]["critic_hidden_dims"] = [16, 16]
    stack = learner.build_m3e_stack(
        cfg_small, mj_model=mj_model, device="cpu", dtype=torch.float32, fair_comparison_mode=True
    )
    dyn = stack["dynamics"]
    if type(dyn) is not GraphDynamicsCOMFix:
        raise RuntimeError(f"Expected GraphDynamicsCOMFix, got {type(dyn)!r}")
    if learner.D1PhysDynamics is not GraphDynamicsCOMFix:
        raise RuntimeError("learner.D1PhysDynamics override missing")
    wm = stack["wm_learner"]
    if wm.wmv1_add_vb_wb_loss is not True or float(wm.w_vb) <= 0.0 or float(wm.w_wb) <= 0.0:
        raise RuntimeError("WM-V1 direct vb/wb supervision missing")

    raw_nom = torch.zeros((1, 4), dtype=dyn.dyn.dtype)
    raw_nom[0, list(dyn._mu_columns)] = 1.0
    raw_nom[0, list(dyn._com_columns)] = dyn._nominal_base_ipos
    nom_ctx = (raw_nom - dyn.context_mean.to(dtype=dyn.dyn.dtype)) / dyn.context_scale.to(dtype=dyn.dyn.dtype)
    _, _, com_off = dyn._denorm_sim_ctx(nom_ctx)
    nom_max_abs = float(com_off.abs().max().item())
    if nom_max_abs != 0.0:
        raise RuntimeError(f"Nominal COM offset must be exactly 0.0, got {nom_max_abs}")

    env_cfg = make_d1_native_5d_env_cfg(dr_level=0)
    configure_d1_phys_contacts(env_cfg, ground_geom_name="terrain", terrain_body=False)

    wm_cu = _wrap_raw(wm, warmup=4)
    pol_cu = _wrap_raw(stack["policy_learner"], warmup=4)
    cuda_init = bool(torch.cuda.is_available() and torch.cuda.is_initialized())

    return {
        "schema": "d1-m3e3-comfix-wmv1-standalone-preflight-v1",
        "status": "CPU_PREFLIGHT_PASS",
        "cuda_initialized": cuda_init,
        "config_sha256": cfg_sha,
        "contract_sha256": verified_contract_sha,
        "manifest_check": manifest_check,
        "wmv1_verification": {
            "wmv1_add_vb_wb_loss": bool(wm.wmv1_add_vb_wb_loss),
            "base_total_width": float(wm.base_total_width),
            "w_vb": round(float(wm.w_vb), 6),
            "w_wb": round(float(wm.w_wb), 6),
            "loss_groups": list(wm.loss_group_weights.keys()),
        },
        "comfix_verification": {
            "dynamics_class": type(dyn).__name__,
            "com_offset_mode": COMFIX_MODE,
            "nominal_com_offset_max_abs_m": nom_max_abs,
            "nominal_com_offset_exact_zero": nom_max_abs == 0.0,
        },
        "res_base_rms_audit": audit_res_base_rms_definition(dyn),
        "captured_update_defaults": {
            "wm": wm_cu.diagnostics(),
            "policy": pol_cu.diagnostics(),
        },
        "env_step_budget_breakdown": bd,
        "training_budget_caps": caps,
        "telemetry_policy": contract["telemetry_policy"],
        "pre_long_training_gate": contract["pre_long_training_gate"],
        "training_spec": contract["training_spec"],
    }

def _prepare_live_launch(args: argparse.Namespace, contract: dict[str, Any]) -> dict[str, Any]:
    contract, contract_sha = FC.load_verified_contract(args.contract)
    if args.seed != 101:
        raise PermissionError("Cold-start/resume scientific reproduction requires --seed 101")
    if contract.get("stage") != M3E3_STAGE:
        raise PermissionError(f"STAGE_MISMATCH: expected {M3E3_STAGE!r}, got {contract.get('stage')!r}")
    if contract.get("config_file_sha256") != M3E3_CFG_SHA or train.compute_sha256(M3E3_CFG_PATH) != M3E3_CFG_SHA:
        raise PermissionError("M3E3_CONFIG_SHA_MISMATCH")
    if learner.D1PhysDynamics is not GraphDynamicsCOMFix:
        raise PermissionError("PRODUCTION_OVERRIDE_MISSING: learner.D1PhysDynamics is not GraphDynamicsCOMFix")
    if args.out_dir is None:
        raise PermissionError("--out-dir is required for --live-gpu")
    out = args.out_dir.resolve()
    if args.resume is None and out.exists() and any(out.iterdir()):
        raise PermissionError("Use a fresh --out-dir for a cold-start run (or pass --resume)")

    wd_wall = float(args.watchdog_wall_s if args.watchdog_wall_s is not None else args.max_train_wall_s)
    if not (0.0 < wd_wall <= float(contract["training_budget_caps"]["max_train_outer_wall_s_per_launch"])):
        raise PermissionError("Invalid per-launch wall limit")
    try:
        safe_wall = compute_safe_train_wall_s(
            requested_train_wall_s=float(args.max_train_wall_s),
            watchdog_wall_s=wd_wall,
            grace_exit_margin_s=float(args.grace_exit_margin_s),
        )
    except ValueError as exc:
        raise PermissionError(str(exc)) from exc

    budget_ledger_path = Path(args.budget_ledger)
    allowed_contracts = [contract_sha]
    parent_sha = contract.get("parent_contract_sha256")
    if isinstance(parent_sha, str) and parent_sha:
        allowed_contracts.append(parent_sha)

    campaign_ledger_path = out / "campaign_ledger.json"
    baseline_accounting: dict[str, Any] = {}
    if args.prior_ledger is not None:
        if Path(args.prior_ledger).resolve() != campaign_ledger_path.resolve():
            raise PermissionError(
                "--prior-ledger is deprecated for standalone runs; it may only point to <out-dir>/campaign_ledger.json"
            )
        if not campaign_ledger_path.is_file():
            raise PermissionError(f"prior ledger not found: {campaign_ledger_path}")

    start_iter = 0
    resume_meta: dict[str, Any] | None = None
    resume_file_sha: str | None = None
    resume_torch_meta: dict[str, Any] | None = None
    if args.resume is not None:
        resume_p = Path(args.resume).resolve()
        if not resume_p.is_file() or "emergency" in resume_p.name:
            raise PermissionError("Only a complete checkpoint may resume")
        binding = RL.get_resume_binding(budget_ledger_path)
        if not isinstance(binding, dict):
            raise PermissionError("RESUME_LEDGER_BINDING_MISSING: no checkpoint recorded in cumulative budget ledger")
        if str(Path(binding.get("run_dir", "")).resolve()) != str(out):
            raise PermissionError(
                f"RESUME_OUT_DIR_MISMATCH: resume must use original run dir {binding.get('run_dir')!r}, got {str(out)!r}"
            )
        resume_file_sha = train.compute_sha256(resume_p)
        if resume_file_sha != str(binding.get("sha256")):
            raise PermissionError("RESUME_CHECKPOINT_LEDGER_SHA_MISMATCH")
        if str(binding.get("config_sha256")) != M3E3_CFG_SHA:
            raise PermissionError("RESUME_LEDGER_CONFIG_SHA_MISMATCH")
        if str(binding.get("contract_sha256")) not in allowed_contracts:
            raise PermissionError("RESUME_LEDGER_CONTRACT_SHA_MISMATCH")
        # File SHA is now bound to the cumulative ledger before any torch.load.
        ckpt = torch.load(resume_p, map_location="cpu", weights_only=False)
        if ckpt.get("schema") != "d1-sm-native-5d-m3e2-ckpt-v2":
            raise PermissionError(f"RESUME_CHECKPOINT_SCHEMA_MISMATCH: {ckpt.get('schema')!r}")
        start_iter = int(ckpt.get("iteration", -1))
        if start_iter != int(binding.get("iteration", -2)):
            raise PermissionError("RESUME_CHECKPOINT_LEDGER_ITERATION_MISMATCH")
        if not 21 <= start_iter < MAX_ITERS:
            raise PermissionError(f"Invalid resume iteration: {start_iter}")
        if MAX_ITERS - start_iter < train.RESUME_MIN_REMAINING_ITERS:
            raise PermissionError(
                f"INSUFFICIENT_ITERS_FOR_RESUME_GRAPH_VERIFICATION: start={start_iter}, "
                f"need at least {train.RESUME_MIN_REMAINING_ITERS} iterations remaining"
            )
        if ckpt.get("config_file_sha256") != M3E3_CFG_SHA:
            raise PermissionError("Resume checkpoint config_file_sha256 != M3E3_CFG_SHA")
        if str(ckpt.get("contract_file_sha256")) != str(binding.get("contract_sha256")):
            raise PermissionError("RESUME_CHECKPOINT_LEDGER_CONTRACT_SHA_MISMATCH")
        if str(ckpt.get("contract_file_sha256")) not in allowed_contracts:
            raise PermissionError("Resume checkpoint contract_file_sha256 not in allowed lineage")
        if int(ckpt.get("seed", -1)) != 101:
            raise PermissionError("Resume checkpoint seed != 101")
        resume_torch_meta = {
            "iteration": start_iter,
            "config_file_sha256": ckpt.get("config_file_sha256"),
            "contract_file_sha256": ckpt.get("contract_file_sha256"),
            "seed": int(ckpt.get("seed", -1)),
        }
        del ckpt
        resume_meta = {
            "path": str(resume_p),
            "sha256": resume_file_sha,
            "iteration": start_iter,
            "config_sha256": M3E3_CFG_SHA,
            "contract_sha256": str(binding.get("contract_sha256")),
            "run_dir": str(out),
        }
        if not campaign_ledger_path.is_file():
            raise PermissionError("RESUME_CAMPAIGN_LEDGER_MISSING: <out-dir>/campaign_ledger.json required")
        baseline_accounting = json.loads(campaign_ledger_path.read_text(encoding="utf-8")).get("m3e2_run", {})
    else:
        if args.prior_ledger is not None:
            raise PermissionError("--prior-ledger is only valid with --resume in standalone accounting")

    try:
        reserved = RL.begin_training_launch(
            ledger_path=budget_ledger_path,
            contract=contract,
            out_dir=out,
            start_iter=start_iter,
            planned_end_iter=MAX_ITERS,
            watchdog_wall_s=wd_wall,
            cfg_sha256=M3E3_CFG_SHA,
            contract_sha256=contract_sha,
            stage=M3E3_STAGE,
            seed=101,
            num_envs=NUM_ENVS,
            resume_checkpoint=resume_meta,
            resume_file_sha256=resume_file_sha,
            allowed_contract_shas=allowed_contracts,
        )
    except RL.BudgetCapExceeded as exc:
        raise PermissionError(str(exc)) from exc
    return {
        "launch_id": reserved["launch_id"],
        "budget_ledger": str(budget_ledger_path),
        "out_dir": out,
        "start_iter": start_iter,
        "resume_path": Path(args.resume).resolve() if args.resume is not None else None,
        "resume_torch_meta": resume_torch_meta,
        "watchdog_wall_s": wd_wall,
        "safe_train_wall_s": safe_wall,
        "baseline_accounting": baseline_accounting,
        "reserved": reserved,
    }


def _read_campaign_run(out_dir: Path) -> dict[str, Any] | None:
    p = out_dir / "campaign_ledger.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("m3e2_run", {})
    except Exception:
        return None


def _finalize_live_training(
    meta: dict[str, Any],
    *,
    status: str,
    rc: int,
    wall_s: float,
    error: str | None,
) -> dict[str, Any]:
    out_dir = Path(meta["out_dir"])
    final_run = _read_campaign_run(out_dir)
    baseline = meta.get("baseline_accounting") or {}
    if final_run is not None:
        def _delta_int(key: str) -> int:
            return max(0, int(final_run.get(key, 0)) - int(baseline.get(key, 0)))

        env_d = _delta_int("real_env_steps_train") + _delta_int("sensor_trust_env_steps") + _delta_int("mjlab_eval_env_steps") + _delta_int("l3_fd_probe_env_steps") + _delta_int("l4_probe_env_steps")
        wm_d = _delta_int("wm_updates")
        actor_d = _delta_int("actor_updates")
        critic_d = _delta_int("critic_mb_steps")
        final_wall = max(0.0, float(final_run.get("outer_wall_s", 0.0)) - float(baseline.get("outer_wall_s", 0.0)))
        wall_d = max(final_wall, max(0.0, float(wall_s)))
        finalized = RL.finalize_training_launch(
            Path(meta["budget_ledger"]),
            meta["launch_id"],
            status=status,
            env_steps_delta=env_d,
            wm_updates_delta=wm_d,
            actor_updates_delta=actor_d,
            critic_mb_steps_delta=critic_d,
            wall_delta_s=wall_d,
            error=error,
        )
    else:
        finalized = RL.finalize_training_launch(
            Path(meta["budget_ledger"]),
            meta["launch_id"],
            status=status,
            error=error,
            wall_delta_s=max(0.0, float(wall_s)),
        )
    return finalized


def _execute_live_launch(args: argparse.Namespace, meta: dict[str, Any]) -> int:
    t0 = time.monotonic()
    rc = 1
    status = "FAIL"
    error: str | None = None
    orig_save = train._save_m3e2_checkpoint

    def _wrapped_save(path: Path, stack: dict[str, Any], replay: Any, **kwargs: Any):
        result = orig_save(path, stack, replay, **kwargs)
        try:
            sha = train.compute_sha256(Path(path))
            it = kwargs.get("iteration")
            if it is None:
                raise RuntimeError("missing iteration kwarg in checkpoint save")
            RL.record_training_checkpoint(
                Path(meta["budget_ledger"]),
                meta["launch_id"],
                checkpoint_path=Path(path),
                sha256=sha,
                iteration=int(it),
                config_sha256=str(kwargs.get("cfg_sha", M3E3_CFG_SHA)),
                contract_sha256=str(kwargs.get("contract_sha", train.compute_sha256(args.contract))),
            )
        except Exception as exc:
            raise RuntimeError(f"BUDGET_LEDGER_CHECKPOINT_RECORD_FAILED: {type(exc).__name__}: {exc}") from exc
        return result

    def _progress(it: int, wall_s: float, iter_duration_s: float) -> None:
        RL.update_training_progress(
            Path(meta["budget_ledger"]),
            meta["launch_id"],
            iteration=int(it),
            wall_s=float(wall_s),
            iter_duration_s=float(iter_duration_s),
        )

    train._save_m3e2_checkpoint = _wrapped_save
    try:
        try:
            rc = train._run_live_gpu(
                args.config,
                args.contract,
                None,
                meta["out_dir"],
                101,
                meta["resume_path"],
                float(meta["safe_train_wall_s"]),
                False,
                prior_ledger_path=None,
                progress_callback=_progress,
            )
            summary_p = Path(meta["out_dir"]) / "m3e2_train_summary.json"
            if summary_p.is_file():
                summary = json.loads(summary_p.read_text(encoding="utf-8"))
                status = str(summary.get("status", "FAIL"))
            else:
                status = "COMPLETE" if rc == 0 else "FAIL"
            if rc != 0 and status == "COMPLETE":
                status = "FAIL"
        except Exception as exc:
            rc = 1
            status = "FAIL"
            error = f"{type(exc).__name__}: {exc}"
            print(f"TRAINING_FAILED: {error}", file=sys.stderr)
        finally:
            train._save_m3e2_checkpoint = orig_save
    finally:
        wall_s = time.monotonic() - t0
        try:
            finalized = _finalize_live_training(
                meta, status=status, rc=rc, wall_s=wall_s, error=error
            )
            ledger_totals = finalized.get("totals", {})
        except Exception as exc:
            print(f"BUDGET_LEDGER_FINALIZE_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
            ledger_totals = {}
        print(json.dumps({
            "status": status,
            "rc": int(rc),
            "script_wall_s": round(wall_s, 3),
            "launch_id": meta["launch_id"],
            "budget_ledger": meta["budget_ledger"],
            "budget_totals": {
                k: ledger_totals.get(k)
                for k in ("gpu_launches", "env_steps_train", "outer_wall_s", "wm_updates", "actor_updates", "critic_mb_steps")
            },
        }, ensure_ascii=False))
    return int(rc)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run-preflight", action="store_true")
    mode.add_argument("--cpu-mock-train", action="store_true")
    mode.add_argument("--live-gpu", action="store_true")
    ap.add_argument("--config", type=Path, default=M3E3_CFG_PATH)
    ap.add_argument("--contract", type=Path, default=M3E3_CONTRACT_PATH)
    ap.add_argument("--out-dir", type=Path, default=TRAINING_ROOT / "runs" / "m3e3_train")
    ap.add_argument("--budget-ledger", type=Path, default=RL.DEFAULT_BUDGET_LEDGER)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--prior-ledger", type=Path, default=None, help="Deprecated; may only alias <out-dir>/campaign_ledger.json on resume.")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--max-train-wall-s", type=float, default=720.0)
    ap.add_argument("--watchdog-wall-s", type=float, default=750.0)
    ap.add_argument("--grace-exit-margin-s", type=float, default=25.0)
    ap.add_argument("--max-consec-cooldowns", type=int, default=6)
    ap.add_argument("--inject-gate-fault", action="store_true", help="CPU-mock-only gate fault injection.")
    args = ap.parse_args(argv)

    if args.live_gpu and args.inject_gate_fault:
        print("FORBIDDEN_FLAG: --inject-gate-fault is forbidden with --live-gpu", file=sys.stderr)
        return 2
    if args.config.resolve() != M3E3_CFG_PATH.resolve():
        print("FORBIDDEN_CONFIG: scientific reproduction requires the frozen M3E-3 config", file=sys.stderr)
        return 2

    try:
        contract, _contract_sha = FC.load_verified_contract(args.contract)
    except FC.ContractGuardError as exc:
        print(f"CONTRACT_BLOCKED: {exc}", file=sys.stderr)
        return 3
    min_replays = int(contract.get("pre_long_training_gate", {}).get("min_consecutive_steady_replays", 2))
    with m3e3_launch_entry(
        min_steady_replays=min_replays,
        max_consec_cooldowns=int(args.max_consec_cooldowns),
        seed=int(args.seed),
    ):
        if args.dry_run_preflight:
            out = _run_m3e3_preflight(args.config, args.contract)
            print(json.dumps(out, indent=2, ensure_ascii=False))
            return 0
        if args.cpu_mock_train:
            if args.config.resolve() != M3E3_CFG_PATH.resolve():
                print("FORBIDDEN_CONFIG: mock train requires frozen M3E-3 config", file=sys.stderr)
                return 2
            summary = train._run_cpu_mock_train(
                args.config, args.contract, args.out_dir, inject_gate_fault=args.inject_gate_fault
            )
            summary["candidate_name"] = "DynaMimic-D1 COMFix+WM-V1"
            summary["config_sha256"] = train.compute_sha256(args.config)
            summary["contract_sha256"] = train.compute_sha256(args.contract)
            train._atomic_json_write(summary, args.out_dir / "cpu_mock_train_summary.json")
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0
        try:
            meta = _prepare_live_launch(args, contract)
        except FC.ContractGuardError as exc:
            print(f"CONTRACT_BLOCKED: {exc}", file=sys.stderr)
            return 3
        except (PermissionError, RL.BudgetCapExceeded) as exc:
            print(f"LAUNCH_BLOCKED: {exc}", file=sys.stderr)
            return 3
        return _execute_live_launch(args, meta)


if __name__ == "__main__":
    raise SystemExit(main())
