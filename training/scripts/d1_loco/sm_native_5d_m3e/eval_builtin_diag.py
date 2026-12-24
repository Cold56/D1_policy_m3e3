#!/usr/bin/env python3
"""Standalone same-protocol E1 built-in diagnostics for `DynaMimic-D1 COMFix+WM-V1`.

Protocol (119,232 env steps / 476,928 physics substeps, 0 training updates):
  - sensor trust (19,200) + 200 Hz L2 16-scenario histories (48,000) +
    L3 real-physics FD gradient probes (35,904) + L4 perturbation transfer (16,128)
  - 20 native mjlab closed-loop videos/keyframes (fail-soft when offscreen renderer unavailable)
  - passive physics residuals + FP32 SPD diagnostics reconstructed from the checkpoint replay buffer

The evaluator math, scenarios and metrics are inherited from the frozen M3E-3
path; only private ledger/auth token/Watchdog gates are removed. Runs E1
diagnostics on CUDA when invoked without --dry-run-preflight; --dry-run-preflight
is strictly CPU-only (0 GPU, no simulator step).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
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
from scripts.d1_loco.sm_native_5d_m3e.launch_m3e3 import M3E3_CFG_SHA, M3E3_STAGE  # noqa: E402

PLANNED_BUILTIN_DIAG_STEPS = 119232


def _verify_checkpoint_header(ck: dict[str, Any], path: Path, expected_iter: int | None = 1800) -> dict[str, Any]:
    if str(ck.get("config_file_sha256", "")) != M3E3_CFG_SHA:
        raise ValueError("CHECKPOINT_CONFIG_SHA_MISMATCH")
    if ck.get("schema") != "d1-sm-native-5d-m3e2-ckpt-v2":
        raise ValueError(f"CHECKPOINT_SCHEMA_MISMATCH: {ck.get('schema')!r}")
    it = int(ck.get("iteration", -1))
    if expected_iter is not None and it != int(expected_iter):
        raise ValueError(f"CHECKPOINT_ITERATION_MISMATCH: expected {expected_iter}, got {it}")
    return {
        "checkpoint": path.name,
        "artifact_sha256": compute_sha256(path),
        "iteration": it,
        "config_file_sha256": ck["config_file_sha256"],
        "contract_file_sha256": ck.get("contract_file_sha256"),
        "seed": ck.get("seed"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True, help="Final ckpt_iter_001800.pt of the reproduction run")
    ap.add_argument("--train-summary", type=Path, default=None)
    ap.add_argument("--cfg", type=Path, default=EC.DEFAULT_CFG)
    ap.add_argument("--contract", type=Path, default=EC.DEFAULT_CONTRACT)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-eval-wall-s", type=float, default=180.0)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--expected-iter", type=int, default=1800)
    ap.add_argument("--dry-run-preflight", action="store_true")
    args = ap.parse_args(argv)

    try:
        cfg_sha = compute_sha256(args.cfg)
        if cfg_sha != M3E3_CFG_SHA:
            raise ValueError(f"CONFIG_SHA_MISMATCH: expected {M3E3_CFG_SHA}, got {cfg_sha}")
        contract = json.loads(args.contract.read_text(encoding="utf-8"))
        if contract.get("config_file_sha256") != cfg_sha:
            raise ValueError("CONTRACT_CONFIG_SHA_MISMATCH")
        if args.train_summary is not None:
            summ = json.loads(args.train_summary.read_text(encoding="utf-8"))
            if str(summ.get("config_sha256", "")) != cfg_sha:
                raise ValueError("TRAIN_SUMMARY_CONFIG_SHA_MISMATCH")
        ck_cpu = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        prov = _verify_checkpoint_header(ck_cpu, args.checkpoint, expected_iter=args.expected_iter)
    except Exception as exc:
        print(f"PROVENANCE_BLOCKED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3

    cfg = json.loads(args.cfg.read_text(encoding="utf-8"))
    contract_sha = compute_sha256(args.contract)

    if args.dry_run_preflight:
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
            "cfg_sha256": cfg_sha,
            "contract_sha256": contract_sha,
        }
        EC.atomic_json(args.out_dir / "preflight_builtin_diag.json", pf)
        print(json.dumps(pf, indent=2, ensure_ascii=False))
        return 0

    del ck_cpu
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    billed_steps = {"n": 0}
    l4_params = {"n": 0}
    status = "ERROR"
    try:
        from scripts.d1_loco.sm_native_5d.m3a_diagnostics import run_m3a_mjlab_diagnostics
        from scripts.d1_loco.sm_native_5d_m3e.d1_phys_learner import D1PhysReplayBuffer

        mj_model = build_d1_w0_cpu_mjmodel()
        stack = build_m3e2d_comfix_stack(cfg, mj_model=mj_model, device="cuda:0", dtype=torch.float32, use_graph_class=True)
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

        def _bill(n: int, _k: str) -> None:
            billed_steps["n"] += int(n)

        def _rem() -> int:
            return max(0, eval_cap - billed_steps["n"])

        diag_sum = run_m3a_mjlab_diagnostics(
            stack=stack,
            cfg=cfg,
            out_dir=args.out_dir / "diagnostics",
            bill_fn=_bill,
            remaining_steps_fn=_rem,
            save_ledger_fn=lambda: None,
            l4_param_charge_fn=lambda n: l4_params.__setitem__("n", l4_params["n"] + int(n)),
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
        EC.atomic_json(
            args.out_dir / "builtin_diag_summary.json",
            {
                "schema": "d1-m3e3-builtin-diag-standalone-summary-v1",
                "status": diag_sum.get("status", "UNKNOWN"),
                "provenance": prov,
                "env_steps_billed": billed_steps["n"],
                "l4_param_steps": l4_params["n"],
                "training_updates": 0,
                "diagnostics_summary": diag_sum,
            },
        )
        status = "COMPLETE" if diag_sum.get("status") == "COMPLETED" else "PARTIAL"
        return 0 if status == "COMPLETE" else 1
    except Exception:
        status = "FAIL"
        EC.atomic_json(args.out_dir / "builtin_diag_failure.json", {"status": "FAIL", "traceback": traceback.format_exc()})
        raise
    finally:
        EC.atomic_json(
            args.out_dir / "builtin_diag_run_state.json",
            {"status": status, "wall_s": round(time.monotonic() - t0, 3), "env_steps_eval": billed_steps["n"]},
        )


if __name__ == "__main__":
    raise SystemExit(main())
