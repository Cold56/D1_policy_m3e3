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

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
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
        "contract_sha256": train.compute_sha256(contract_path),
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


def _check_live_launch(args: argparse.Namespace, contract: dict[str, Any]) -> dict[str, Any]:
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
    try:
        safe_wall = compute_safe_train_wall_s(
            requested_train_wall_s=float(args.max_train_wall_s),
            watchdog_wall_s=wd_wall,
            grace_exit_margin_s=float(args.grace_exit_margin_s),
        )
    except ValueError as exc:
        raise PermissionError(str(exc)) from exc

    t_caps = contract["training_budget_caps"]
    contract_sha = train.compute_sha256(args.contract)
    prev_run: dict[str, Any] = {}
    start = 0
    if args.resume is not None:
        if not args.resume.is_file() or "emergency" in args.resume.name:
            raise PermissionError("Only a complete checkpoint may resume")
        prior = args.prior_ledger
        if prior is None:
            cand = out / "campaign_ledger.json"
            prior = cand if cand.is_file() else None
        if prior is None or not prior.is_file():
            raise PermissionError("Resume requires --prior-ledger (campaign_ledger.json) from the same run")
        prev_run = json.loads(prior.read_text(encoding="utf-8")).get("m3e2_run", {})
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        start = int(ckpt.get("iteration", -1))
        if not 21 <= start < MAX_ITERS:
            raise PermissionError(f"Invalid resume iteration: {start}")
        if ckpt.get("config_file_sha256") != M3E3_CFG_SHA:
            raise PermissionError("Resume checkpoint config_file_sha256 != M3E3_CFG_SHA")
        allowed_contract = {contract_sha}
        parent_sha = contract.get("parent_contract_sha256")
        if isinstance(parent_sha, str) and parent_sha:
            allowed_contract.add(parent_sha)
        if ckpt.get("contract_file_sha256") not in allowed_contract:
            raise PermissionError("Resume checkpoint contract_file_sha256 not in allowed lineage")
        del ckpt

    if not (0.0 < wd_wall <= float(t_caps["max_train_outer_wall_s_per_launch"])):
        raise PermissionError("Invalid per-launch wall limit")
    if args.resume is None and args.seed != 101:
        raise PermissionError("Cold-start scientific reproduction requires --seed 101")
    rem = MAX_ITERS - start
    batches = 2 * (MAX_ITERS - max(15, start))
    if int(prev_run.get("gpu_launches", 0)) >= int(t_caps["max_train_gpu_launches"]):
        raise PermissionError("No M3E-3 training GPU launches remain")
    if float(prev_run.get("outer_wall_s", 0.0)) + wd_wall > float(t_caps["max_train_outer_wall_s_total"]):
        raise PermissionError("M3E-3 cumulative wall cap exceeded")
    if int(prev_run.get("real_env_steps_train", 0)) + NUM_ENVS * rem > int(t_caps["max_train_auto_env_steps"]):
        raise PermissionError("M3E-3 training auto env-step cap exceeded")
    if int(prev_run.get("wm_updates", 0)) + batches > int(t_caps["max_wm_updates"]):
        raise PermissionError("M3E-3 WM update cap exceeded")
    if int(prev_run.get("actor_updates", 0)) + batches > int(t_caps["max_actor_updates"]):
        raise PermissionError("M3E-3 Actor update cap exceeded")
    if int(prev_run.get("critic_mb_steps", 0)) + 20 * batches > int(t_caps["max_critic_mb_steps"]):
        raise PermissionError("M3E-3 Critic minibatch cap exceeded")
    return {"start_iter": start, "prev_run": prev_run, "watchdog_wall_s": wd_wall, "safe_train_wall_s": safe_wall}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run-preflight", action="store_true")
    mode.add_argument("--cpu-mock-train", action="store_true")
    mode.add_argument("--live-gpu", action="store_true")
    ap.add_argument("--config", type=Path, default=M3E3_CFG_PATH)
    ap.add_argument("--contract", type=Path, default=M3E3_CONTRACT_PATH)
    ap.add_argument("--out-dir", type=Path, default=TRAINING_ROOT / "runs" / "m3e3_train")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--prior-ledger", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--max-train-wall-s", type=float, default=720.0)
    ap.add_argument("--watchdog-wall-s", type=float, default=750.0)
    ap.add_argument("--grace-exit-margin-s", type=float, default=25.0)
    ap.add_argument("--max-consec-cooldowns", type=int, default=6)
    ap.add_argument("--run-post-train-diagnostics", action="store_true")
    ap.add_argument("--inject-gate-fault", action="store_true", help="CPU-mock-only gate fault injection.")
    args = ap.parse_args(argv)

    if args.live_gpu and args.inject_gate_fault:
        print("FORBIDDEN_FLAG: --inject-gate-fault is forbidden with --live-gpu", file=sys.stderr)
        return 2
    if args.config.resolve() != M3E3_CFG_PATH.resolve():
        print("FORBIDDEN_CONFIG: scientific reproduction requires the frozen M3E-3 config", file=sys.stderr)
        return 2

    contract = json.loads(args.contract.read_text(encoding="utf-8"))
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
            meta = _check_live_launch(args, contract)
        except PermissionError as exc:
            print(f"LAUNCH_BLOCKED: {exc}", file=sys.stderr)
            return 3
        t0 = time.monotonic()
        rc = train._run_live_gpu(
            args.config,
            args.contract,
            None,
            args.out_dir,
            101,
            args.resume,
            float(meta["safe_train_wall_s"]),
            bool(args.run_post_train_diagnostics),
            prior_ledger_path=args.prior_ledger,
        )
        print(json.dumps({"status": "EXIT", "rc": int(rc), "script_wall_s": round(time.monotonic() - t0, 3)}))
        return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
