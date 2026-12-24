#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 D1 Policy M3E-3 contributors
"""Release hygiene checks: SHA-256 manifest, secrets/absolute paths, forbidden artifacts.

Run with any Python 3.11+ interpreter (no torch required):
  python tests/test_release_hygiene.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_NAME = "SHA256SUMS.json"
SKIP_PARTS = {".git", "__pycache__", ".pytest_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo"}

REQUIRED_PATHS = (
    "LICENSE",
    "NOTICE",
    "README.md",
    "README.zh-CN.md",
    "PROVENANCE.md",
    "RELEASE_NOTES.md",
    "THIRD_PARTY_NOTICES.md",
    "pyproject.toml",
    "SHA256SUMS.json",
    "assets/policy/actor_deploy_weights.pt",
    "assets/policy/m3e3_dynamimic_comfix_wmv1_cfg.json",
    "assets/robot/mjlab/d1_w0_robot.xml",
    "assets/robot/isaaclab/d1_installed_dynamics_only.urdf",
    "assets/robot/isaaclab/dynamics/d1_installed_dynamics_only_usd/d1_installed_dynamics_only.usd",
    "assets/robot/isaaclab/visual/d1_installed_full_visual_usd/d1_installed_full_visual.usd",
    "src/d1_policy_m3e3/__init__.py",
    "src/d1_policy_m3e3/config.py",
    "src/d1_policy_m3e3/interface.py",
    "src/d1_policy_m3e3/policy.py",
    "src/d1_policy_m3e3/commands.py",
    "src/d1_policy_m3e3/sensors.py",
    "src/d1_policy_m3e3/sim_mjlab.py",
    "src/d1_policy_m3e3/mjlab_player.py",
    "src/d1_policy_m3e3/physx_env.py",
    "src/d1_policy_m3e3/physx_player.py",
    "tests/test_cpu_parity.py",
    "tests/test_release_hygiene.py",
    "tests/golden_actor_parity.json",
    "scripts/run_mjlab.sh",
    "scripts/run_physx.sh",
    "scripts/verify_cpu.sh",
    "scripts/install_cpu_env.sh",
    "environment/requirements-cpu.txt",
    "environment/requirements-mjlab.txt",
    "environment/requirements-physx.txt",
    "licenses/Dynamimic-LICENSE-Apache-2.0.txt",
    "licenses/IsaacLab-LICENSE-BSD-3-Clause.txt",
)

FORBIDDEN_NAME_TOKENS = (
    "d_vio", "dvio", "world_model", "critic", "replay", "optimizer",
    "ckpt_iter", "auth_token", "secret", "id_rsa", ".pem", ".key", ".env",
)
FORBIDDEN_CODE_RE = re.compile(
    r"d_vio|D_VIO|DVIO|ddt_lab|DDT_Lab|world_model|replay_buffer|optimizer|critic|ckpt_iter"
)
SECRET_PATTERNS = [
    re.compile(rb"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----"),
    re.compile(rb"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b"),
    re.compile(rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(rb"\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{24,}|xox[baprs]-[A-Za-z0-9-]{20,})\b"),
]


def iter_repo_files() -> list[Path]:
    out = []
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(part in SKIP_PARTS for part in p.parts):
            continue
        if p.suffix.lower() in SKIP_SUFFIXES:
            continue
        out.append(p)
    return sorted(out)


def main() -> int:
    # 1. Required paths
    for rel in REQUIRED_PATHS:
        path = REPO_ROOT / rel
        if not path.is_file():
            raise AssertionError(f"required file missing: {rel}")
    print(f"PASS required files present ({len(REQUIRED_PATHS)})")

    # 2. Manifest completeness and SHA-256 verification
    manifest_path = REPO_ROOT / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("algorithm") != "sha256":
        raise AssertionError("manifest algorithm must be sha256")
    files = manifest.get("files", {})
    if len(files) != int(manifest.get("file_count", -1)):
        raise AssertionError("manifest file_count mismatch")
    repo_files = iter_repo_files()
    rel_set = {p.relative_to(REPO_ROOT).as_posix() for p in repo_files}
    expected_set = set(files) | {MANIFEST_NAME}
    extra = sorted(rel_set - expected_set)
    missing = sorted(expected_set - rel_set)
    if extra or missing:
        raise AssertionError(f"manifest set mismatch: extra={extra[:10]} missing={missing[:10]}")
    for rel, row in files.items():
        p = REPO_ROOT / rel
        if p.is_symlink():
            raise AssertionError(f"symlink not allowed: {rel}")
        data = p.read_bytes()
        if len(data) != int(row["size_bytes"]):
            raise AssertionError(f"size mismatch: {rel}")
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise AssertionError(f"sha256 mismatch: {rel}")
    print(f"PASS SHA-256 manifest verified ({len(files)} files, manifest excluded itself)")

    # 3. Filename / artifact restrictions
    for p in repo_files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        low = rel.lower()
        for tok in FORBIDDEN_NAME_TOKENS:
            if tok in low and not (rel.endswith(".py") and tok in ("critic", "optimizer")):
                # no shipped file name may embed these tokens
                if tok in p.name.lower():
                    raise AssertionError(f"forbidden filename token {tok!r}: {rel}")
        if p.suffix.lower() in {".pt", ".pth", ".ckpt", ".pkl", ".pickle"} and rel != "assets/policy/actor_deploy_weights.pt":
            raise AssertionError(f"unexpected model/checkpoint-like file: {rel}")
        if ".git" in p.parts:
            raise AssertionError(f"nested git metadata: {rel}")
    print("PASS artifact/filename restrictions (single deploy actor; no checkpoints/caches)")

    # 4. No absolute local paths in any file (raw byte scan)
    for p in repo_files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        data = p.read_bytes()
        for pat in (b"/" + b"home/", b"/" + b"Users/", b"/" + b"tmp/opencode", b"C:\\Users"):
            if pat in data:
                raise AssertionError(f"local absolute path pattern {pat!r} in {rel}")
    print("PASS no local absolute paths in any file")

    # 5. Python/shell source must not depend on original research repository or auxiliary modes
    code_files = []
    for p in repo_files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        if rel.startswith(("src/", "scripts/")) and p.suffix.lower() in {".py", ".sh"}:
            code_files.append(p)
        if rel in ("pyproject.toml",):
            code_files.append(p)
    for p in code_files:
        text = p.read_text(encoding="utf-8")
        m = FORBIDDEN_CODE_RE.search(text)
        if m:
            raise AssertionError(f"forbidden code token {m.group(0)!r} in {p.relative_to(REPO_ROOT)}")
    print(f"PASS code hygiene ({len(code_files)} code/entry files)")

    # 6. Credential / secrets scan over text-like files
    text_suffixes = {".py", ".sh", ".md", ".json", ".toml", ".txt", ".yml", ".yaml", ".xml", ".urdf"}
    scanned = 0
    for p in repo_files:
        if p.suffix.lower() not in text_suffixes:
            continue
        data = p.read_bytes()
        scanned += 1
        for pat in SECRET_PATTERNS:
            if pat.search(data):
                raise AssertionError(f"credential-like pattern found in {p.relative_to(REPO_ROOT)}")
    print(f"PASS secret scan ({scanned} text files; no credential patterns)")

    # 7. Documentation boundary statements and licenses
    en = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    zh = (REPO_ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
    for token in ("DynaMimic", "AgibotTech/Dynamimic", "arXiv:2611.32944v2", "COMFix", "WM-V1", "320 N", "HOLD", "simulation research candidate", "Apache-2.0"):
        if token not in en:
            raise AssertionError(f"README.md missing required statement/token: {token}")
    for token in ("DynaMimic", "COMFix", "WM-V1", "320 N", "HOLD", "仿真科研候选", "不授予", "112", "Apache-2.0"):
        if token not in zh:
            raise AssertionError(f"README.zh-CN.md missing required statement/token: {token}")
    for lf in ("LICENSE", "licenses/Dynamimic-LICENSE-Apache-2.0.txt", "licenses/IsaacLab-LICENSE-BSD-3-Clause.txt"):
        if (REPO_ROOT / lf).stat().st_size < 1000:
            raise AssertionError(f"license file unexpectedly small: {lf}")
    if not (REPO_ROOT / "LICENSE").read_text(encoding="utf-8").startswith("\n                                 Apache License"):
        # tolerate leading whitespace differences; just require Apache 2.0 text
        if "Apache License" not in (REPO_ROOT / "LICENSE").read_text(encoding="utf-8"):
            raise AssertionError("LICENSE is not Apache-2.0 text")
    print("PASS documentation boundaries and license files")
    print("ALL RELEASE HYGIENE TESTS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
