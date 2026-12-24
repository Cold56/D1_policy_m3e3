"""Shared standalone evaluation helpers (no private research paths or ledgers)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch

TRAINING_ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = TRAINING_ROOT.parent
CFG_SHA_EXPECTED = "05e98a2c3801ba9aedc5f17ff58ce3dce1ddeffb641cef7cf5c5fc34703dce9d"
PUBLIC_ACTOR_SHA = "cf28b56adeb8a78330e4967d961ed61735c8f5d70209eab9778ecd95c8bac12a"
DEFAULT_CFG = TRAINING_ROOT / "configs/d1_loco/sm_native_5d_m3e/m3e3_dynamimic_comfix_wmv1_cfg.json"
DEFAULT_CONTRACT = TRAINING_ROOT / "configs/d1_loco/sm_native_5d_m3e/m3e3_comfix_wmv1_contract.json"
DEFAULT_DEPLOY_ACTOR = REPO_ROOT / "assets/policy/actor_deploy_weights.pt"


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_verified_deploy_actor(
    deploy_path: Path,
    expected_sha: str | None = None,
    device: str = "cpu",
):
    """Load the pure-PyTorch standalone deploy Actor with fail-closed SHA check."""
    from scripts.d1_loco.sm_native_5d.deploy_adapter import StandaloneNative5DActor
    from scripts.d1_loco.sm_native_5d.interface import compute_sha256

    p = Path(deploy_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"deploy actor not found: {p}")
    actual = compute_sha256(p)
    if expected_sha is not None and actual != expected_sha:
        raise ValueError(f"ACTOR_SHA_MISMATCH: expected {expected_sha}, got {actual}")
    payload = torch.load(p, map_location="cpu", weights_only=False)
    actor = StandaloneNative5DActor(payload, device=device)
    actor.eval()
    return actor, actual


def verify_actor_file(
    actor_deploy: Path,
    *,
    expected_sha: str | None = None,
    train_summary: Path | None = None,
    expected_cfg_sha: str = CFG_SHA_EXPECTED,
) -> dict[str, Any]:
    """Validate deploy actor provenance for pure-BASE evaluation."""
    from scripts.d1_loco.sm_native_5d.interface import compute_sha256

    p = Path(actor_deploy).resolve()
    if not p.is_file():
        raise ValueError(f"ACTOR_MISSING: {p}")
    actual = compute_sha256(p)
    if expected_sha is not None and actual != expected_sha:
        raise ValueError(f"ACTOR_SHA_MISMATCH: expected {expected_sha}, got {actual}")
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
    if train_summary is not None:
        summ = json.loads(Path(train_summary).read_text(encoding="utf-8"))
        if str(summ.get("config_sha256", "")) != expected_cfg_sha:
            raise ValueError("TRAIN_SUMMARY_CONFIG_SHA_MISMATCH")
        if "actor_deploy_sha256" in summ and str(summ["actor_deploy_sha256"]) != actual:
            # A training summary must match the actor being evaluated when it names one.
            raise ValueError("TRAIN_SUMMARY_ACTOR_SHA_MISMATCH")
    return {
        "artifact": str(p.name),
        "artifact_sha256": actual,
        "schema": payload.get("schema"),
        "obs_dim": dims[0],
        "cmd_dim": dims[1],
        "action_dim": dims[2],
        "history_length": dims[3],
        "match_public_reference_actor": actual == PUBLIC_ACTOR_SHA,
    }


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
