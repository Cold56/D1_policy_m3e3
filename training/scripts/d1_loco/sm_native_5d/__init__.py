"""Standalone D1 native 5D training package (extracted M3E-3 production path).

Paths are resolved relative to the repository root; no local absolute path or
private research workspace is referenced. Behavior and mathematical definitions
are inherited verbatim from the frozen deployment/research code.
"""
from __future__ import annotations

import sys
from pathlib import Path

TRAINING_ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = TRAINING_ROOT.parent
SUPERMIMIC_D1_ROOT = TRAINING_ROOT / "supermimic_d1"
SUPERMIMIC_D1_SRC = SUPERMIMIC_D1_ROOT / "src"
SUPERMIMIC_UPSTREAM_SRC = SUPERMIMIC_D1_ROOT / "supermimic" / "src"
DEPLOY_SRC = REPO_ROOT / "src"


def ensure_supermimic_paths() -> None:
    """Ensure vendored training packages and deployment interface are importable."""
    for p in (TRAINING_ROOT, SUPERMIMIC_D1_SRC, SUPERMIMIC_UPSTREAM_SRC, DEPLOY_SRC):
        s = str(p)
        if p.exists() and s not in sys.path:
            sys.path.insert(0, s)
