"""Fail-closed guard for the frozen M3E-3 reproduction contract.

The contract fixes all action budgets (training/evaluation launches, env steps,
substeps, wall time, update/minibatch caps). Public training and E1/E2/E3 entry
points must use the single canonical in-repository contract file and its exact
SHA-256; alternate paths, symlinks and modified content are rejected before any
CUDA initialization, Isaac Lab startup or physics stepping.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

TRAINING_ROOT = Path(__file__).resolve().parents[3]
FROZEN_CONTRACT_RELATIVE = Path(
    "configs/d1_loco/sm_native_5d_m3e/m3e3_comfix_wmv1_contract.json"
)
FROZEN_CONTRACT_PATH = TRAINING_ROOT / FROZEN_CONTRACT_RELATIVE
FROZEN_CONTRACT_SHA256 = "016608c8d703f83225c3886e930ae3a9355d8f66e3fb2cb151f12d019d02d1e6"


class ContractGuardError(ValueError):
    """Raised when the contract path, file type, or content hash is not the frozen one."""


def _lexical_abspath(path: Path | str) -> Path:
    return Path(os.path.abspath(os.path.normpath(os.path.expanduser(os.fspath(path)))))


def load_verified_contract(contract_path: Path | str | None = None) -> tuple[dict[str, Any], str]:
    """Verify and load the ONLY permitted frozen contract.

    Rejects:
    - any path other than the canonical in-repository contract (same content at a
      different path is still rejected);
    - symlink contract path or symlinked canonical contract file;
    - non-regular/missing contract files;
    - any SHA-256 mismatch (including modifications to budget caps);
    - invalid/non-object JSON.
    Returns ``(contract_dict, sha256_hex)``.
    """
    canonical = Path(FROZEN_CONTRACT_PATH)
    canonical_abs = _lexical_abspath(canonical)
    candidate = canonical if contract_path is None else Path(contract_path)
    candidate_abs = _lexical_abspath(candidate)
    # Reject symlinks at the candidate and at any canonical path component inside
    # training/ (e.g. replacing the configs directory with a symlink).
    cursor = TRAINING_ROOT
    for part in FROZEN_CONTRACT_RELATIVE.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ContractGuardError(
                f"CONTRACT_SYMLINK_FORBIDDEN: canonical={canonical_abs} candidate={candidate_abs} component={cursor}"
            )
    if candidate.is_symlink():
        raise ContractGuardError(
            f"CONTRACT_SYMLINK_FORBIDDEN: canonical={canonical_abs} candidate={candidate_abs}"
        )
    if candidate_abs != canonical_abs:
        raise ContractGuardError(
            f"CONTRACT_PATH_MISMATCH: only the frozen contract path is permitted "
            f"(expected={canonical_abs}, got={candidate_abs}); --contract cannot override it"
        )
    try:
        st = os.lstat(canonical)
    except OSError as exc:
        raise ContractGuardError(f"CONTRACT_MISSING: {canonical_abs}: {exc}") from exc
    import stat as stat_mod

    if not stat_mod.S_ISREG(st.st_mode):
        raise ContractGuardError(f"CONTRACT_NOT_REGULAR_FILE: {canonical_abs}")
    try:
        data = canonical.read_bytes()
    except OSError as exc:
        raise ContractGuardError(f"CONTRACT_UNREADABLE: {canonical_abs}: {exc}") from exc
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha != FROZEN_CONTRACT_SHA256:
        raise ContractGuardError(
            f"CONTRACT_SHA_MISMATCH: expected={FROZEN_CONTRACT_SHA256} got={actual_sha}"
        )
    try:
        parsed = json.loads(data.decode("utf-8"))
    except Exception as exc:
        raise ContractGuardError(f"CONTRACT_JSON_INVALID: {type(exc).__name__}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ContractGuardError(f"CONTRACT_JSON_NOT_OBJECT: {type(parsed).__name__}")
    return parsed, actual_sha
