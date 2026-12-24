"""Verbatim loader for official DynaMimic low-level modules under private namespaces.

Loads unmodified `.py` files from `third_party/dynamimic_official/supermimic/src/supermimic/`
into `_dynamimic_phys_backend` and `_dynamimic_atomic_optimizer` using `importlib.util`,
preventing any shadowing of `supermimic_d1/supermimic` while keeping official code verbatim.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys
import types
from typing import Any

from . import OFFICIAL_DYNAMIMIC_COMMIT, OFFICIAL_DYNAMIMIC_SM_SRC

_PHYS_PKG_NAME = "_dynamimic_phys_backend"
_ATOMIC_MOD_NAME = "_dynamimic_atomic_optimizer"

_LOADED_MODULE_SHA256: dict[str, dict[str, Any]] = {}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_module_from_file(mod_name: str, file_path: Path, package: str | None = None) -> types.ModuleType:
    if not file_path.is_file():
        raise FileNotFoundError(f"Official DynaMimic file missing: {file_path}")
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {mod_name} at {file_path}")
    mod = importlib.util.module_from_spec(spec)
    if package is not None:
        mod.__package__ = package
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    _LOADED_MODULE_SHA256[mod_name] = {
        "path": str(file_path),
        "sha256": _sha256_file(file_path),
        "commit": OFFICIAL_DYNAMIMIC_COMMIT,
        "disposition": "VERBATIM_OFFICIAL_UNMODIFIED",
    }
    return mod


def _ensure_phys_package() -> types.ModuleType:
    if _PHYS_PKG_NAME in sys.modules:
        return sys.modules[_PHYS_PKG_NAME]
    pkg = types.ModuleType(_PHYS_PKG_NAME)
    pkg.__path__ = [str(OFFICIAL_DYNAMIMIC_SM_SRC / "phys_backend")]
    pkg.__package__ = _PHYS_PKG_NAME
    sys.modules[_PHYS_PKG_NAME] = pkg
    return pkg


def load_official_phys_modules() -> dict[str, types.ModuleType]:
    """Load verbatim official DynaMimic phys_backend utility modules & AtomicOptimizerGroup."""
    _ensure_phys_package()
    pb = OFFICIAL_DYNAMIMIC_SM_SRC / "phys_backend"
    # Dependency order: matrix_ops -> rotations, spd_solve -> fixed_spd, tree_ops, neural_linear
    mods: dict[str, types.ModuleType] = {}
    for name in ("matrix_ops", "rotations", "spd_solve", "fixed_spd", "tree_ops", "neural_linear"):
        full = f"{_PHYS_PKG_NAME}.{name}"
        mods[name] = _load_module_from_file(full, pb / f"{name}.py", package=_PHYS_PKG_NAME)
    mods["atomic_optimizer"] = _load_module_from_file(
        _ATOMIC_MOD_NAME,
        OFFICIAL_DYNAMIMIC_SM_SRC / "learners" / "atomic_optimizer.py",
        package=None,
    )
    return mods


def loaded_official_manifest() -> dict[str, dict[str, Any]]:
    """Return SHA-256 provenance manifest for all verbatim-loaded official modules."""
    if not _LOADED_MODULE_SHA256:
        load_official_phys_modules()
    return dict(_LOADED_MODULE_SHA256)
