"""Isolated D1-SUPERMIMIC-M3E (DynaMimic D1 reproduction) namespace.

Zero modifications to frozen `scripts/d1_loco/sm_native_5d/` or `third_party/dynamimic_official/`.
Reuses official DynaMimic low-level modules verbatim via `_official_loader.py` and reuses
frozen Native-5D interfaces/rewards/policy learners untouched.

NO M4 innovations are permitted in M3E-0 (no contact-patch slip velocity feature, no 3D-force
wrench rewrite, no landing-impact penalty, no D_VIO in training, no WM-V2/V3 regularizers).
"""
from __future__ import annotations

from pathlib import Path
import sys

TRAINING_ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = TRAINING_ROOT.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from scripts.d1_loco.sm_native_5d import ensure_supermimic_paths  # noqa: E402

ensure_supermimic_paths()

OFFICIAL_DYNAMIMIC_ROOT = TRAINING_ROOT / "third_party" / "dynamimic_official"
OFFICIAL_DYNAMIMIC_SM_SRC = OFFICIAL_DYNAMIMIC_ROOT / "supermimic" / "src" / "supermimic"
OFFICIAL_DYNAMIMIC_COMMIT = "635a38501fbf0ee56e60ded9a1ee4f780cbbfa11"

__all__ = [
    "TRAINING_ROOT",
    "OFFICIAL_DYNAMIMIC_ROOT",
    "OFFICIAL_DYNAMIMIC_SM_SRC",
    "OFFICIAL_DYNAMIMIC_COMMIT",
    "ensure_supermimic_paths",
]
