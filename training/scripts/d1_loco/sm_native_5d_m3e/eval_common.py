"""Shared standalone evaluation helpers (no private research paths or ledgers).

Includes:
- trusted provenance verification distinguishing the frozen public v1.0.0
  reference Actor/checkpoint from independently retrained checkpoints bound to
  a COMPLETE training summary;
- script soft wall-budget helpers and orchestration that preserves consumed
  env-step accounting across normal completion, stage interruption, exceptions
  and cleanup paths.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import traceback
from typing import Any, Callable

import torch

from . import frozen_contract as FC

TRAINING_ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = TRAINING_ROOT.parent
CFG_SHA_EXPECTED = "05e98a2c3801ba9aedc5f17ff58ce3dce1ddeffb641cef7cf5c5fc34703dce9d"
FROZEN_CONTRACT_SHA256 = FC.FROZEN_CONTRACT_SHA256
PUBLIC_ACTOR_SHA = "cf28b56adeb8a78330e4967d961ed61735c8f5d70209eab9778ecd95c8bac12a"
REFERENCE_FINAL_CHECKPOINT_SHA = "3acdcc7567eba6108fb913c219f85e8fc3fd66639f8c5d90d6e555c63b220487"
EXPECTED_STAGE = "M3E3_DYNAMIMIC_COMFIX_WMV1_1800"
EXPECTED_SEED = 101
EXPECTED_FINAL_ITER = 1800
DEFAULT_CFG = TRAINING_ROOT / "configs/d1_loco/sm_native_5d_m3e/m3e3_dynamimic_comfix_wmv1_cfg.json"
DEFAULT_CONTRACT = FC.FROZEN_CONTRACT_PATH
DEFAULT_DEPLOY_ACTOR = REPO_ROOT / "assets/policy/actor_deploy_weights.pt"


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value.lower())


def _resolve_summary_checkpoint(summary: dict[str, Any], summary_path: Path) -> Path:
    raw = summary.get("checkpoint_path")
    if not isinstance(raw, str) or not raw:
        raise ValueError("TRAIN_SUMMARY_CHECKPOINT_PATH_MISSING")
    p = Path(raw)
    candidates = [p] if p.is_absolute() else [summary_path.parent / p, Path.cwd() / p, p]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    # Fall back to the standard checkpoint name next to the summary directory.
    std = summary_path.parent / "checkpoints" / f"ckpt_iter_{int(summary.get('last_iter', -1)):06d}.pt"
    if std.is_file():
        return std.resolve()
    raise ValueError(f"TRAIN_SUMMARY_BOUND_CHECKPOINT_MISSING: {raw}")


def verify_train_summary_binding(
    train_summary: Path,
    *,
    expected_cfg_sha: str = CFG_SHA_EXPECTED,
    expected_contract_sha: str | None = None,
    checkpoint_path: Path | None = None,
    expected_checkpoint_sha: str | None = None,
    require_actor_sha: str | None = None,
) -> dict[str, Any]:
    """Bind an evaluation artifact to a COMPLETE, final-iteration training record."""
    summary_p = Path(train_summary).resolve()
    if not summary_p.is_file():
        raise ValueError(f"TRAIN_SUMMARY_MISSING: {summary_p}")
    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError("TRAIN_SUMMARY_INVALID")
    if summary.get("schema") != "d1-m3e2-train-summary-v1":
        raise ValueError(f"TRAIN_SUMMARY_SCHEMA_MISMATCH: {summary.get('schema')!r}")
    if summary.get("status") != "COMPLETE":
        raise ValueError(f"TRAIN_SUMMARY_NOT_COMPLETE: {summary.get('status')!r}")
    if int(summary.get("last_iter", -1)) != EXPECTED_FINAL_ITER:
        raise ValueError(f"TRAIN_SUMMARY_LAST_ITER_MISMATCH: {summary.get('last_iter')!r}")
    if int(summary.get("seed", -1)) != EXPECTED_SEED:
        raise ValueError(f"TRAIN_SUMMARY_SEED_MISMATCH: {summary.get('seed')!r}")
    if summary.get("stage") != EXPECTED_STAGE:
        raise ValueError(f"TRAIN_SUMMARY_STAGE_MISMATCH: {summary.get('stage')!r}")
    if summary.get("init_mode") != "random_scratch":
        raise ValueError(f"TRAIN_SUMMARY_INIT_MODE_MISMATCH: {summary.get('init_mode')!r}")
    if str(summary.get("config_sha256", "")) != str(expected_cfg_sha):
        raise ValueError("TRAIN_SUMMARY_CONFIG_SHA_MISMATCH")
    if expected_contract_sha is not None and str(summary.get("contract_sha256", "")) != str(expected_contract_sha):
        raise ValueError("TRAIN_SUMMARY_CONTRACT_SHA_MISMATCH")
    ckpt_sha = str(summary.get("checkpoint_sha256", ""))
    actor_sha = str(summary.get("actor_deploy_sha256", ""))
    if not _is_sha256_hex(ckpt_sha):
        raise ValueError("TRAIN_SUMMARY_CHECKPOINT_SHA_INVALID")
    if not _is_sha256_hex(actor_sha):
        raise ValueError("TRAIN_SUMMARY_ACTOR_SHA_INVALID")
    if require_actor_sha is not None and actor_sha != str(require_actor_sha):
        raise ValueError("TRAIN_SUMMARY_ACTOR_SHA_MISMATCH")
    if expected_checkpoint_sha is not None and ckpt_sha != str(expected_checkpoint_sha):
        raise ValueError("TRAIN_SUMMARY_EXPECTED_CHECKPOINT_SHA_MISMATCH")
    ckpt_p = Path(checkpoint_path).resolve() if checkpoint_path is not None else _resolve_summary_checkpoint(summary, summary_p)
    if not ckpt_p.is_file():
        raise ValueError(f"TRAIN_SUMMARY_BOUND_CHECKPOINT_MISSING: {ckpt_p}")
    ckpt_actual = file_sha256(ckpt_p)
    if ckpt_actual != ckpt_sha:
        raise ValueError(f"TRAIN_SUMMARY_CHECKPOINT_SHA_MISMATCH: summary={ckpt_sha} actual={ckpt_actual}")
    return {
        "summary_path": str(summary_p),
        "summary_sha256": file_sha256(summary_p),
        "status": "COMPLETE",
        "last_iter": EXPECTED_FINAL_ITER,
        "seed": EXPECTED_SEED,
        "stage": EXPECTED_STAGE,
        "init_mode": "random_scratch",
        "config_sha256": str(summary["config_sha256"]),
        "contract_sha256": str(summary.get("contract_sha256")),
        "checkpoint_path": str(ckpt_p),
        "checkpoint_sha256": ckpt_sha,
        "actor_deploy_sha256": actor_sha,
    }


def load_verified_deploy_actor(
    deploy_path: Path,
    expected_sha: str | None = None,
    device: str = "cpu",
):
    """Load the pure-PyTorch standalone deploy Actor; trusted SHA-256 is mandatory."""
    from scripts.d1_loco.sm_native_5d.deploy_adapter import StandaloneNative5DActor

    if not _is_sha256_hex(expected_sha):
        raise ValueError("ACTOR_TRUSTED_SHA_REQUIRED: verify provenance before loading the actor")
    p = Path(deploy_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"deploy actor not found: {p}")
    actual = file_sha256(p)
    if actual != str(expected_sha):
        raise ValueError(f"ACTOR_SHA_MISMATCH: expected {expected_sha}, got {actual}")
    payload = torch.load(p, map_location="cpu", weights_only=False)
    if payload.get("schema") != "d1-sm-native-5d-actor-deploy-v1":
        raise ValueError(f"ACTOR_SCHEMA_MISMATCH: {payload.get('schema')!r}")
    actor = StandaloneNative5DActor(payload, device=device)
    actor.eval()
    return actor, actual


def verify_actor_file(
    actor_deploy: Path,
    *,
    expected_sha: str | None = None,
    train_summary: Path | None = None,
    expected_cfg_sha: str = CFG_SHA_EXPECTED,
    expected_contract_sha: str | None = None,
    checkpoint: Path | None = None,
    expected_checkpoint_sha: str | None = None,
) -> dict[str, Any]:
    """Validate deploy Actor provenance.

    Two explicit modes:
    - PUBLIC_REFERENCE_FROZEN_V1_0_0: no --train-summary; actor SHA must equal
      the frozen public v1.0.0 reference actor SHA.
    - RETRAINED_COMPLETE_SUMMARY_BOUND: --train-summary provided; actor SHA,
      config, contract, COMPLETE training record, final checkpoint and exported
      actor are bound by SHA-256. Retrained weights need not match the public
      reference actor byte-for-byte.
    """
    p = Path(actor_deploy).resolve()
    if not p.is_file():
        raise ValueError(f"ACTOR_MISSING: {p}")
    actual = file_sha256(p)
    if train_summary is None:
        if actual != PUBLIC_ACTOR_SHA:
            raise ValueError(
                f"ACTOR_PROVENANCE_UNBOUND: actor SHA {actual} is not the frozen public reference "
                f"actor {PUBLIC_ACTOR_SHA}; supply --train-summary and --checkpoint for a retrained Actor"
            )
        if expected_sha is not None and str(expected_sha) != actual:
            raise ValueError(f"ACTOR_SHA_MISMATCH: expected {expected_sha}, got {actual}")
        if expected_cfg_sha != CFG_SHA_EXPECTED:
            raise ValueError("PUBLIC_REFERENCE_CONFIG_SHA_MISMATCH")
        ckpt_info = None
        if checkpoint is not None or expected_checkpoint_sha is not None:
            if checkpoint is None:
                raise ValueError("PUBLIC_REFERENCE_CHECKPOINT_PATH_REQUIRED")
            ckpt_p = Path(checkpoint).resolve()
            ckpt_sha = file_sha256(ckpt_p)
            if ckpt_sha != REFERENCE_FINAL_CHECKPOINT_SHA:
                raise ValueError(
                    f"PUBLIC_REFERENCE_CHECKPOINT_SHA_MISMATCH: expected {REFERENCE_FINAL_CHECKPOINT_SHA}, got {ckpt_sha}"
                )
            if expected_checkpoint_sha is not None and str(expected_checkpoint_sha) != ckpt_sha:
                raise ValueError("PUBLIC_REFERENCE_EXPECTED_CHECKPOINT_SHA_MISMATCH")
            ckpt_info = {"checkpoint_path": str(ckpt_p), "checkpoint_sha256": ckpt_sha}
        kind = "PUBLIC_REFERENCE_FROZEN_V1_0_0"
        is_public = True
        is_retrained = False
        binding = None
    else:
        binding = verify_train_summary_binding(
            train_summary,
            expected_cfg_sha=expected_cfg_sha,
            expected_contract_sha=expected_contract_sha,
            checkpoint_path=checkpoint,
            expected_checkpoint_sha=expected_checkpoint_sha,
            require_actor_sha=actual,
        )
        if expected_sha is not None and str(expected_sha) != actual:
            raise ValueError(f"ACTOR_SHA_MISMATCH: expected {expected_sha}, got {actual}")
        kind = "RETRAINED_COMPLETE_SUMMARY_BOUND"
        is_public = False
        is_retrained = True
        ckpt_info = {
            "checkpoint_path": binding["checkpoint_path"],
            "checkpoint_sha256": binding["checkpoint_sha256"],
        }
    payload = torch.load(p, map_location="cpu", weights_only=False)
    if payload.get("schema") != "d1-sm-native-5d-actor-deploy-v1":
        raise ValueError(f"ACTOR_SCHEMA_MISMATCH: {payload.get('schema')!r}")
    dims = (
        int(payload.get("obs_dim", -1)),
        int(payload.get("cmd_dim", -1)),
        int(payload.get("action_dim", -1)),
        int(payload.get("history_length", -1)),
    )
    if dims != (54, 5, 16, 1):
        raise ValueError(f"ACTOR_INTERFACE_MISMATCH: {dims}")
    return {
        "kind": kind,
        "is_public_reference": is_public,
        "is_retrained": is_retrained,
        "reference_metrics_applicable": is_public,
        "retrained_weights_may_differ_from_reference": is_retrained,
        "artifact": str(p.name),
        "artifact_sha256": actual,
        "schema": payload.get("schema"),
        "obs_dim": dims[0],
        "cmd_dim": dims[1],
        "action_dim": dims[2],
        "history_length": dims[3],
        "match_public_reference_actor": actual == PUBLIC_ACTOR_SHA,
        "config_sha256": expected_cfg_sha,
        "contract_sha256": expected_contract_sha,
        "train_summary_binding": binding,
        **(ckpt_info or {}),
    }


def verify_trusted_checkpoint(
    checkpoint: Path,
    *,
    train_summary: Path | None = None,
    expected_iter: int = EXPECTED_FINAL_ITER,
    expected_cfg_sha: str = CFG_SHA_EXPECTED,
    expected_contract_sha: str | None = None,
    expected_checkpoint_sha: str | None = None,
) -> dict[str, Any]:
    """Verify SHA-256/provenance BEFORE loading a checkpoint, then validate its header.

    Only exact frozen public reference SHA or a checkpoint bound to a COMPLETE
    training summary is loaded.
    """
    ckpt_p = Path(checkpoint).resolve()
    if not ckpt_p.is_file():
        raise ValueError(f"CHECKPOINT_MISSING: {ckpt_p}")
    actual = file_sha256(ckpt_p)
    if train_summary is None:
        if actual != REFERENCE_FINAL_CHECKPOINT_SHA:
            raise ValueError(
                f"CHECKPOINT_PROVENANCE_UNBOUND: checkpoint SHA {actual} is not the frozen public "
                f"reference checkpoint {REFERENCE_FINAL_CHECKPOINT_SHA}; supply --train-summary for retrained evaluation"
            )
        if expected_checkpoint_sha is not None and str(expected_checkpoint_sha) != actual:
            raise ValueError("CHECKPOINT_SHA_MISMATCH")
        if actual != REFERENCE_FINAL_CHECKPOINT_SHA:
            raise ValueError("PUBLIC_REFERENCE_CHECKPOINT_SHA_MISMATCH")
        kind = "PUBLIC_REFERENCE_FROZEN_V1_0_0"
        is_public = True
        is_retrained = False
        binding = None
        expected_contract = None
        expected_seed = EXPECTED_SEED
    else:
        binding = verify_train_summary_binding(
            train_summary,
            expected_cfg_sha=expected_cfg_sha,
            expected_contract_sha=expected_contract_sha,
            checkpoint_path=ckpt_p,
            expected_checkpoint_sha=expected_checkpoint_sha,
        )
        kind = "RETRAINED_COMPLETE_SUMMARY_BOUND"
        is_public = False
        is_retrained = True
        expected_contract = binding["contract_sha256"]
        expected_seed = binding["seed"]
    # File is now provenance-trusted; load for header validation.
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    if ck.get("schema") != "d1-sm-native-5d-m3e2-ckpt-v2":
        raise ValueError(f"CHECKPOINT_SCHEMA_MISMATCH: {ck.get('schema')!r}")
    if str(ck.get("config_file_sha256", "")) != str(expected_cfg_sha):
        raise ValueError("CHECKPOINT_CONFIG_SHA_MISMATCH")
    it = int(ck.get("iteration", -1))
    if it != int(expected_iter):
        raise ValueError(f"CHECKPOINT_ITERATION_MISMATCH: expected {expected_iter}, got {it}")
    if expected_contract is not None and str(ck.get("contract_file_sha256", "")) != str(expected_contract):
        raise ValueError("CHECKPOINT_SUMMARY_CONTRACT_SHA_MISMATCH")
    if is_retrained and int(ck.get("seed", -1)) != int(expected_seed):
        raise ValueError("CHECKPOINT_SUMMARY_SEED_MISMATCH")
    header = {
        "checkpoint": ckpt_p.name,
        "checkpoint_path": str(ckpt_p),
        "checkpoint_sha256": actual,
        "iteration": it,
        "config_file_sha256": ck["config_file_sha256"],
        "contract_file_sha256": ck.get("contract_file_sha256"),
        "seed": ck.get("seed"),
    }
    prov = {
        "kind": kind,
        "is_public_reference": is_public,
        "is_retrained": is_retrained,
        "reference_metrics_applicable": is_public,
        "retrained_weights_may_differ_from_reference": is_retrained,
        "artifact_sha256": actual,
        "checkpoint_path": str(ckpt_p),
        "checkpoint_sha256": actual,
        "iteration": it,
        "config_sha256": str(expected_cfg_sha),
        "contract_sha256": ck.get("contract_file_sha256"),
        "seed": ck.get("seed"),
        "train_summary_binding": binding,
        "header": header,
    }
    return prov


def _cleanup_safe(cleanup_fn: Callable[[], Any] | None) -> dict[str, Any]:
    if cleanup_fn is None:
        return {"cleanup_ok": True, "errors": []}
    try:
        info = cleanup_fn()
        if info is None:
            info = {}
        if not isinstance(info, dict):
            info = {"result": info}
        errors = list(info.get("errors", []))
        info["errors"] = errors
        info.setdefault("cleanup_ok", len(errors) == 0)
        return info
    except Exception as exc:
        return {"cleanup_ok": False, "errors": [f"{type(exc).__name__}: {exc}"]}


def run_eval_phases(
    *,
    accounting: Any,
    budget: Any,
    stages: list[tuple[str, Callable[[], None]]],
    cleanup_fn: Callable[[], Any] | None,
    out_dir: Path,
    failure_filename: str,
) -> tuple[int, str, dict[str, Any]]:
    """Execute evaluation stages with soft-deadline, failure accounting and cleanup.

    Status semantics:
    - COMPLETE: all stages returned and cleanup succeeded.
    - COMPLETE_CLEANUP_ERROR: evaluation completed but cleanup reported an error.
    - INTERRUPTED_WALL_BUDGET: script soft deadline reached; partial accounting preserved.
    - INTERRUPTED_SIGNAL: controlled SIGTERM/SIGINT interruption; partial accounting preserved.
    - FAIL: stage/runtime exception; partial accounting preserved.
    """
    from scripts.d1_loco.sm_native_5d_m3e.repro_ledger import (
        EvalInterrupted,
        EvalWallBudgetExceeded,
    )

    status = "ERROR"
    rc = 1
    error: str | None = None
    failure_kind = "exception"
    traceback_text: str | None = None
    try:
        budget.check(where="pre_stage")
        for name, fn in stages:
            accounting.set_phase(name)
            budget.check(where=f"before:{name}")
            fn()
            budget.check(where=f"after:{name}")
        status = "COMPLETE"
        rc = 0
    except EvalWallBudgetExceeded as exc:
        status = "INTERRUPTED_WALL_BUDGET"
        rc = 2
        error = str(exc)
        failure_kind = "wall_budget"
    except EvalInterrupted as exc:
        status = "INTERRUPTED_SIGNAL"
        rc = 2
        error = str(exc)
        failure_kind = "signal"
    except Exception as exc:
        status = "FAIL"
        rc = 1
        error = f"{type(exc).__name__}: {exc}"
        failure_kind = "exception"
        traceback_text = traceback.format_exc()
    finally:
        cleanup_info = _cleanup_safe(cleanup_fn)
        if status == "COMPLETE" and cleanup_info.get("cleanup_ok") is False:
            status = "COMPLETE_CLEANUP_ERROR"
            rc = 4
            error = "CLEANUP_ERROR_AFTER_COMPLETE_EVAL"
        snap = accounting.finalize(status=status, cleanup=cleanup_info, error=error)
        if rc != 0:
            payload: dict[str, Any] = {
                "schema": "d1-m3e3-eval-failure-v1",
                "role": accounting.role,
                "status": status,
                "error": error,
                "cleanup": cleanup_info,
                "accounting": snap,
            }
            if failure_kind == "exception" and traceback_text:
                payload["traceback"] = traceback_text
            payload["failure_kind"] = failure_kind
            atomic_json(Path(out_dir) / failure_filename, payload)
    return rc, status, snap


def infer_model_dims_from_checkpoint(ck: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Infer network widths from checkpoint state_dict so mini smoke checkpoints can preflight."""
    cfg_small = json.loads(json.dumps(cfg))
    ds = ck.get("dynamics", {})
    dyn_widths: list[int] = []
    idxs = sorted(
        int(k.split(".")[1])
        for k in ds
        if k.startswith("net.") and k.endswith(".weight") and getattr(ds[k], "ndim", 0) == 2
    )
    for idx in idxs[:-1]:
        dyn_widths.append(int(ds[f"net.{idx}.weight"].shape[0]))
    if dyn_widths:
        cfg_small["model"]["dynamics_hidden_dims"] = dyn_widths
    ac = ck.get("actor", {})
    enc_idx = sorted(
        int(k.split(".")[2])
        for k in ac
        if k.startswith("encoders.velocity.") and k.endswith(".weight") and ac[k].ndim == 2
    )
    if enc_idx:
        cfg_small["model"]["actor_hidden_dims"] = [
            int(ac[f"encoders.velocity.{i}.weight"].shape[0]) for i in enc_idx[:-1]
        ]
    cr = ck.get("critic", {})
    cr_idx = sorted({int(k.split(".")[0]) for k in cr if k.endswith(".weight") and cr[k].ndim == 2})
    if cr_idx:
        cfg_small["model"]["critic_hidden_dims"] = [
            int(cr[f"{i}.weight"].shape[0]) for i in cr_idx[:-1]
        ]
    return cfg_small
