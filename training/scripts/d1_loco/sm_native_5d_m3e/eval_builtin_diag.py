#!/usr/bin/env python3
"""Standalone same-protocol E1 built-in diagnostics for `DynaMimic-D1 COMFix+WM-V1`.

Protocol (119,232 env steps / 476,928 physics substeps, 0 training updates):
  - sensor trust (19,200) + 200 Hz L2 16-scenario histories (48,000) +
    L3 real-physics FD gradient probes (35,904) + L4 perturbation transfer (16,128)
  - 20 native mjlab closed-loop videos/keyframes (fail-soft when offscreen renderer unavailable)
  - passive physics residuals + FP32 SPD diagnostics reconstructed from the checkpoint replay buffer

--dry-run-preflight is strictly CPU-only (0 GPU, no simulator step).
--max-eval-wall-s is enforced as a script soft deadline with a cleanup reserve
(external Watchdog/operator hard stop is a distinct layer not implemented by the script).
Checkpoint loading is provenance-gated: either the exact frozen public v1.0.0
reference SHA or a COMPLETE retrained summary binding (--train-summary).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback
from typing import Any

for _tv in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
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

from scripts.d1_loco.sm_native_5d.interface import DECIMATION, compute_sha256  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e import eval_common as EC  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e import frozen_contract as FC  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e import repro_ledger as RL  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e.d1_comfix_model import (  # noqa: E402
    COMFIX_MODE,
    GraphDynamicsCOMFix,
    build_m3e2d_comfix_stack,
)
from scripts.d1_loco.sm_native_5d_m3e.d1_dynamics import build_d1_w0_cpu_mjmodel  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e.d1_phys_diagnostics import (  # noqa: E402
    compute_passive_physics_diagnostics,
    run_fp32_spd_diagnostic,
)

PLANNED_BUILTIN_DIAG_STEPS = 119232
E1_CLEANUP_RESERVE_S = 10.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True, help="Final ckpt_iter_001800.pt of the reproduction run")
    ap.add_argument("--train-summary", type=Path, default=None)
    ap.add_argument("--cfg", type=Path, default=EC.DEFAULT_CFG)
    ap.add_argument("--contract", type=Path, default=EC.DEFAULT_CONTRACT)
    ap.add_argument("--budget-ledger", type=Path, default=RL.DEFAULT_BUDGET_LEDGER)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-eval-wall-s", type=float, default=180.0)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--expected-iter", type=int, default=1800)
    ap.add_argument("--dry-run-preflight", action="store_true")
    args = ap.parse_args(argv)

    try:
        wall_budget_info = RL.EvalWallBudget.validate_only(args.max_eval_wall_s, E1_CLEANUP_RESERVE_S)
    except ValueError as exc:
        print(f"INVALID_WALL_BUDGET: {exc}", file=sys.stderr)
        return 2

    try:
        cfg_sha = compute_sha256(args.cfg)
        if cfg_sha != EC.CFG_SHA_EXPECTED:
            raise ValueError(f"CONFIG_SHA_MISMATCH: expected {EC.CFG_SHA_EXPECTED}, got {cfg_sha}")
    except Exception as exc:
        print(f"CONFIG_BLOCKED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3
    try:
        contract, contract_sha = FC.load_verified_contract(args.contract)
    except FC.ContractGuardError as exc:
        print(f"CONTRACT_BLOCKED: {exc}", file=sys.stderr)
        return 3
    try:
        if contract.get("config_file_sha256") != cfg_sha:
            raise ValueError("CONTRACT_CONFIG_SHA_MISMATCH")
        prov = EC.verify_trusted_checkpoint(
            args.checkpoint,
            train_summary=args.train_summary,
            expected_iter=args.expected_iter,
            expected_cfg_sha=cfg_sha,
            expected_contract_sha=contract_sha if args.train_summary is not None else None,
        )
    except Exception as exc:
        print(f"PROVENANCE_BLOCKED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3

    cfg = json.loads(args.cfg.read_text(encoding="utf-8"))
    if RL.FULL_EVAL_PLAN_STEPS["eval_builtin_diag"] != PLANNED_BUILTIN_DIAG_STEPS:
        raise RuntimeError("PLANNED_BUILTIN_DIAG_STEPS drift")
    assert RL.TOTAL_PLANNED_EVAL_ENV_STEPS == 187532

    if args.dry_run_preflight:
        # Provenance/SHA already verified; safe to load CPU copy for strict state-dict checks.
        ck_cpu = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        mj_model = build_d1_w0_cpu_mjmodel()
        cfg_small = EC.infer_model_dims_from_checkpoint(ck_cpu, cfg)
        stack = build_m3e2d_comfix_stack(cfg_small, mj_model=mj_model, device="cpu", dtype=torch.float32, use_graph_class=True)
        dyn = stack["dynamics"]
        assert type(dyn) is GraphDynamicsCOMFix
        dyn.load_state_dict(ck_cpu["dynamics"], strict=True)
        stack["actor"].load_state_dict(ck_cpu["actor"], strict=True)
        stack["critic"].load_state_dict(ck_cpu["critic"], strict=True)
        raw_nom = torch.zeros((1, 4), dtype=dyn.dyn.dtype)
        raw_nom[0, list(dyn._mu_columns)] = 1.0
        raw_nom[0, list(dyn._com_columns)] = dyn._nominal_base_ipos
        nom_ctx = (raw_nom - dyn.context_mean.to(dtype=dyn.dyn.dtype)) / dyn.context_scale.to(dtype=dyn.dyn.dtype)
        _, _, com_off = dyn._denorm_sim_ctx(nom_ctx)
        nom_abs = float(com_off.abs().max().item())
        assert nom_abs == 0.0, f"Nominal comb offset must be exact zero, got {nom_abs}"
        pf = {
            "schema": "d1-m3e3-builtin-diag-standalone-preflight-v1",
            "candidate_name": "DynaMimic-D1 COMFix+WM-V1",
            "engine": "mjlab_1.6.0_mujoco_warp_4.0.1",
            "role": "eval_builtin_diag",
            "status": "CPU_PREFLIGHT_PASS",
            "gpu_used": False,
            "cuda_initialized": bool(torch.cuda.is_available() and torch.cuda.is_initialized()),
            "dynamics_class": type(dyn).__name__,
            "com_offset_mode": COMFIX_MODE,
            "nominal_com_offset_exact_zero": True,
            "strict_state_dict_loaded": True,
            "checkpoint_iteration": int(ck_cpu.get("iteration", -1)),
            "model_dims": {
                "dynamics_hidden_dims": cfg_small["model"]["dynamics_hidden_dims"],
                "actor_hidden_dims": cfg_small["model"]["actor_hidden_dims"],
                "critic_hidden_dims": cfg_small["model"]["critic_hidden_dims"],
            },
            "planned_env_steps": PLANNED_BUILTIN_DIAG_STEPS,
            "planned_substeps": PLANNED_BUILTIN_DIAG_STEPS * DECIMATION,
            "training_updates": 0,
            "provenance": prov,
            "reference_metrics_applicable": bool(prov["reference_metrics_applicable"]),
            "retrained_weights_may_differ_from_reference": bool(prov["retrained_weights_may_differ_from_reference"]),
            "cfg_sha256": cfg_sha,
            "contract_sha256": contract_sha,
            "wall_budget": wall_budget_info,
            "budget_ledger_default": str(RL.DEFAULT_BUDGET_LEDGER.relative_to(EC.REPO_ROOT)),
        }
        EC.atomic_json(args.out_dir / "preflight_builtin_diag.json", pf)
        print(json.dumps(pf, indent=2, ensure_ascii=False))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    accounting = RL.EvalRunAccounting(
        role="eval_builtin_diag",
        out_dir=args.out_dir,
        ledger_path=args.budget_ledger,
        contract=contract,
        planned_steps=PLANNED_BUILTIN_DIAG_STEPS,
        max_eval_wall_s=args.max_eval_wall_s,
        cleanup_reserve_s=E1_CLEANUP_RESERVE_S,
        state_filename="builtin_diag_run_state.json",
    )
    try:
        accounting.begin()
    except RL.BudgetCapExceeded as exc:
        print(f"BUDGET_BLOCKED: {exc}", file=sys.stderr)
        accounting.finalize(status="BUDGET_BLOCKED", error=str(exc))
        return 3
    budget = accounting.wall_budget
    l4_params = {"n": 0}
    status = "ERROR"
    error_text: str | None = None
    cleanup_info: dict[str, Any] = {"cleanup_ok": True, "errors": []}

    def _on_signal(signum: int, _frame: Any) -> None:
        raise RL.EvalInterrupted(f"SIGNAL_{signum}")

    old_sigterm = signal.signal(signal.SIGTERM, _on_signal)
    old_sigint = signal.signal(signal.SIGINT, _on_signal)
    try:
        from scripts.d1_loco.sm_native_5d.m3a_diagnostics import run_m3a_mjlab_diagnostics
        from scripts.d1_loco.sm_native_5d_m3e.d1_phys_learner import D1PhysReplayBuffer

        budget.check(where="builtin_diag:setup")
        mj_model = build_d1_w0_cpu_mjmodel()
        stack = build_m3e2d_comfix_stack(cfg, mj_model=mj_model, device="cuda:0", dtype=torch.float32, use_graph_class=True)
        # Checkpoint SHA/provenance verified before this trusted load.
        ck = torch.load(args.checkpoint, map_location="cuda:0", weights_only=False)
        stack["dynamics"].load_state_dict(ck["dynamics"], strict=True)
        stack["actor"].load_state_dict(ck["actor"], strict=True)
        stack["critic"].load_state_dict(ck["critic"], strict=True)
        stack["dynamics"].eval()
        stack["actor"].eval()
        stack["critic"].eval()

        run_root = args.checkpoint.resolve().parent.parent
        comp_pd = run_root / "passive_diag_iter_1800.json"
        comp_spd = run_root / "fp32_spd_iter_1800.json"
        if comp_pd.is_file() and comp_spd.is_file():
            EC.atomic_json(args.out_dir / "passive_diag_iter_1800_recovery.json", json.loads(comp_pd.read_text(encoding="utf-8")))
            EC.atomic_json(args.out_dir / "fp32_spd_iter_1800_recovery.json", json.loads(comp_spd.read_text(encoding="utf-8")))
        elif "replay_buffer" in ck and "storage" in ck["replay_buffer"]:
            rb_tmp = D1PhysReplayBuffer(
                stack["buffer_schema"],
                buffer_size=int(cfg["training"]["buffer_size"]),
                num_envs=int(ck["replay_buffer"]["num_envs"]),
                device="cuda:0",
                robot_weight_n=stack["robot_weight_n"],
                phys_max_contact_force_bw=0.0,
                fair_comparison_mode=True,
            )
            rb_tmp.load_state_dict(ck["replay_buffer"])
            db = rb_tmp.sample(8, min(256, int(cfg["wm"]["batch_size"])))
            EC.atomic_json(
                args.out_dir / "passive_diag_iter_1800_recovery.json",
                compute_passive_physics_diagnostics(stack["dynamics"], stack["representation"], db),
            )
            EC.atomic_json(
                args.out_dir / "fp32_spd_iter_1800_recovery.json",
                run_fp32_spd_diagnostic(stack["dynamics"], stack["representation"], db),
            )
            del rb_tmp, db

        eval_cap = int(contract["evaluation_budget_caps"]["max_eval_env_steps_total"])
        del eval_cap  # cumulative budget enforced by EvalRunAccounting/ledger

        def _bill(n: int, k: str) -> None:
            # Charge first so a soft-deadline exception never loses a consumed step.
            accounting.charge(int(n), str(k))
            budget.check(where=f"builtin_diag:{k}")

        def _rem() -> int:
            return max(0, PLANNED_BUILTIN_DIAG_STEPS - int(accounting.env_steps_eval))

        def _charge_l4(n: int) -> None:
            l4_params["n"] = int(l4_params["n"]) + int(n)

        accounting.set_phase("diagnostics")
        budget.check(where="builtin_diag:before_diagnostics")
        diag_sum = run_m3a_mjlab_diagnostics(
            stack=stack,
            cfg=cfg,
            out_dir=args.out_dir / "diagnostics",
            bill_fn=_bill,
            remaining_steps_fn=_rem,
            save_ledger_fn=accounting.persist,
            l4_param_charge_fn=_charge_l4,
            device="cuda:0",
            num_envs=192,
            max_steps=250,
            seed=int(args.seed),
            render_videos=True,
            run_l3=True,
            run_l4=True,
            horizons=(1, 4, 8, 12),
            hb_path=args.out_dir / "heartbeat.txt",
        )
        budget.check(where="builtin_diag:after_diagnostics")
        EC.atomic_json(
            args.out_dir / "builtin_diag_summary.json",
            {
                "schema": "d1-m3e3-builtin-diag-standalone-summary-v1",
                "status": diag_sum.get("status", "UNKNOWN"),
                "provenance": prov,
                "provenance_kind": prov["kind"],
                "reference_metrics_applicable": bool(prov["reference_metrics_applicable"]),
                "retrained_weights_may_differ_from_reference": bool(prov["retrained_weights_may_differ_from_reference"]),
                "env_steps_billed": int(accounting.env_steps_eval),
                "l4_param_steps": int(l4_params["n"]),
                "training_updates": 0,
                "diagnostics_summary": diag_sum,
            },
        )
        status = "COMPLETE" if diag_sum.get("status") == "COMPLETED" else "PARTIAL"
        return 0 if status == "COMPLETE" else 1
    except RL.EvalWallBudgetExceeded as exc:
        status = "INTERRUPTED_WALL_BUDGET"
        error_text = str(exc)
        EC.atomic_json(args.out_dir / "builtin_diag_failure.json", {
            "schema": "d1-m3e3-eval-failure-v1",
            "status": status,
            "error": error_text,
            "failure_kind": "wall_budget",
            "accounting": accounting.snapshot(),
        })
        return 2
    except RL.EvalInterrupted as exc:
        status = "INTERRUPTED_SIGNAL"
        error_text = str(exc)
        EC.atomic_json(args.out_dir / "builtin_diag_failure.json", {
            "schema": "d1-m3e3-eval-failure-v1",
            "status": status,
            "error": error_text,
            "failure_kind": "signal",
            "accounting": accounting.snapshot(),
        })
        return 2
    except Exception as exc:
        status = "FAIL"
        error_text = f"{type(exc).__name__}: {exc}"
        EC.atomic_json(args.out_dir / "builtin_diag_failure.json", {
            "schema": "d1-m3e3-eval-failure-v1",
            "status": status,
            "error": error_text,
            "failure_kind": "exception",
            "traceback": traceback.format_exc(),
            "accounting": accounting.snapshot(),
        })
        return 1
    finally:
        signal.signal(signal.SIGTERM, old_sigterm)
        signal.signal(signal.SIGINT, old_sigint)
        accounting.finalize(status=status, cleanup=cleanup_info, error=error_text)


if __name__ == "__main__":
    raise SystemExit(main())
