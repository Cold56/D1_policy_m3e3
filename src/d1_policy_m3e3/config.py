# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 D1 Policy M3E-3 contributors
"""Asset paths, SHA-256 verification, and frozen deployment config validation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .frozen_assets import ACTOR_DEPLOY_SHA256, CFG_SHA256, FROZEN_ASSET_SHA256
from .interface import compute_sha256

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
ASSETS_DIR: Path = REPO_ROOT / "assets"
POLICY_ASSETS_DIR: Path = ASSETS_DIR / "policy"
ROBOT_ASSETS_DIR: Path = ASSETS_DIR / "robot"

DEFAULT_ACTOR_PATH: Path = POLICY_ASSETS_DIR / "actor_deploy_weights.pt"
DEFAULT_CFG_PATH: Path = POLICY_ASSETS_DIR / "m3e3_dynamimic_comfix_wmv1_cfg.json"
MJLAB_XML_PATH: Path = ROBOT_ASSETS_DIR / "mjlab" / "d1_w0_robot.xml"
ISAAC_URDF_PATH: Path = ROBOT_ASSETS_DIR / "isaaclab" / "d1_installed_dynamics_only.urdf"
ISAAC_DYNAMICS_USD_PATH: Path = (
    ROBOT_ASSETS_DIR
    / "isaaclab"
    / "dynamics"
    / "d1_installed_dynamics_only_usd"
    / "d1_installed_dynamics_only.usd"
)
ISAAC_VISUAL_USD_PATH: Path = (
    ROBOT_ASSETS_DIR
    / "isaaclab"
    / "visual"
    / "d1_installed_full_visual_usd"
    / "d1_installed_full_visual.usd"
)


def verify_frozen_assets(*, paths: dict[str, Path] | None = None) -> dict[str, dict[str, Any]]:
    """Verify SHA-256 of every packaged policy/robot asset; raise on any mismatch."""
    results: dict[str, dict[str, Any]] = {}
    for rel, expected in FROZEN_ASSET_SHA256.items():
        path = (REPO_ROOT / rel) if paths is None else paths.get(rel, REPO_ROOT / rel)
        if not path.is_file():
            raise FileNotFoundError(f"Frozen asset missing: {rel} ({path})")
        actual = compute_sha256(path)
        if actual != expected:
            raise RuntimeError(f"Frozen asset SHA-256 mismatch ({rel}): expected {expected}, got {actual}")
        results[rel] = {"path": str(path), "sha256": actual, "verified": True}
    return results


def load_verified_config(
    cfg_path: Path | None = None,
    expected_sha256: str | None = CFG_SHA256,
) -> tuple[dict[str, Any], str]:
    """Load the frozen M3E-3 JSON config with fail-closed SHA-256 verification."""
    path = Path(cfg_path) if cfg_path is not None else DEFAULT_CFG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    actual = compute_sha256(path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise RuntimeError(f"FROZEN_CFG_SHA_MISMATCH: expected {expected_sha256}, got {actual}")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    validate_config(cfg)
    return cfg, actual


def validate_config(cfg: dict[str, Any]) -> None:
    """Validate frozen interface flags and deployment timing values."""
    if cfg.get("baseline_id") != "DynaMimic-D1 COMFix+WM-V1":
        raise ValueError(f"Unexpected baseline_id: {cfg.get('baseline_id')!r}")
    iface = cfg.get("interface", {})
    if (
        int(iface.get("actor_proprio_dim", -1)),
        int(iface.get("cmd_dim", -1)),
        int(iface.get("total_actor_input_dim", -1)),
        int(iface.get("action_dim", -1)),
        int(iface.get("history_length", -1)),
    ) != (54, 5, 59, 16, 1):
        raise ValueError("Config interface is not the approved 54+5->16 / history=1 contract")
    for flag in (
        "actual_height_in_actor",
        "privileged_fz_in_actor",
        "wm_latent_in_actor",
        "ctrl_summary_10_in_actor",
        "enable_wheel_lock_fsm",
    ):
        if bool(iface.get(flag, True)):
            raise ValueError(f"Forbidden deployment interface flag enabled: {flag}")
    pure = cfg.get("pure_policy_flags", {})
    if str(pure.get("init_mode", "")) != "random_scratch":
        raise ValueError(f"Unexpected init_mode: {pure.get('init_mode')!r}")
    for flag, value in pure.items():
        if isinstance(value, bool) and value:
            raise ValueError(f"Forbidden pure-policy flag enabled: {flag}")
    ts = cfg.get("time_scales", {})
    if (
        abs(float(ts.get("sim_dt_s", 0.0)) - 0.005) > 1e-12
        or int(ts.get("decimation", 0)) != 4
        or abs(float(ts.get("step_dt_s", 0.0)) - 0.02) > 1e-12
    ):
        raise ValueError("Config time scales must be 200 Hz physics / decimation 4 / 50 Hz policy")
    norm = cfg.get("normalization", {})
    if abs(float(norm.get("min_std_floor", 0.0)) - 0.05) > 1e-12:
        raise ValueError("Config normalization min_std_floor must be 0.05")
    if list(norm.get("frozen_zero_dims_proprio_54", [])) != [9, 13, 17, 21]:
        raise ValueError("Config frozen_zero_dims_proprio_54 mismatch")
    model = cfg.get("model", {})
    if list(model.get("actor_hidden_dims", [])) != [2048, 1024, 512, 256] or int(model.get("latent_dim", 0)) != 32:
        raise ValueError("Config actor architecture mismatch")
    cmds = cfg.get("commands", {})
    for key in (
        "lin_vel_x", "lin_vel_y", "ang_vel_z", "target_height", "target_pitch",
        "height_reference_m", "height_slew_rate_m_s", "pitch_slew_rate_rad_s",
    ):
        if key not in cmds:
            raise ValueError(f"Config missing command field: {key}")
