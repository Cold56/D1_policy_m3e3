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

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_NAME = "SHA256SUMS.json"
SKIP_PARTS = {".git", "__pycache__", ".pytest_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo"}

REQUIRED_PATHS = (
    "LICENSE",
    "NOTICE",
    "README.md",
    "README.zh-CN.md",
    "TRAINING.md",
    "TRAINING.zh-CN.md",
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
    "tests/test_training_cpu_regression.py",
    "tests/test_supervisor_remediation_cpu.py",
    "tests/test_contract_guard_and_wall_recovery_cpu.py",
    "tests/golden_actor_parity.json",
    "tests/golden_runtime_parity.json",
    "scripts/run_mjlab.sh",
    "scripts/run_physx.sh",
    "scripts/verify_cpu.sh",
    "scripts/install_cpu_env.sh",
    "environment/requirements-cpu.txt",
    "environment/requirements-mjlab.txt",
    "environment/requirements-physx.txt",
    "environment/requirements-train.txt",
    "environment/requirements-train.lock.txt",
    "licenses/Dynamimic-LICENSE-Apache-2.0.txt",
    "licenses/IsaacLab-LICENSE-BSD-3-Clause.txt",
    "training/FROZEN_TRAIN_ASSETS.json",
    "training/PROVENANCE.md",
    "training/THIRD_PARTY_NOTICES.md",
    "training/reference_metrics.json",
    "training/verify_cpu.sh",
    "training/licenses/Dynamimic-LICENSE-Apache-2.0.txt",
    "training/licenses/SuperMimic-LICENSE-Apache-2.0.txt",
    "training/licenses/mjlab-LICENSE-Apache-2.0.txt",
    "training/configs/d1_loco/sm_native_5d_m3e/m3e3_dynamimic_comfix_wmv1_cfg.json",
    "training/configs/d1_loco/sm_native_5d_m3e/m3e3_comfix_wmv1_contract.json",
    "training/scripts/d1_loco/sm_native_5d_m3e/run_m3e3_comfix_wmv1_graph_launch.py",
    "training/scripts/d1_loco/sm_native_5d_m3e/launch_m3e3.py",
    "training/scripts/d1_loco/sm_native_5d_m3e/eval_builtin_diag.py",
    "training/scripts/d1_loco/sm_native_5d_m3e/eval_mjlab_holds.py",
    "training/scripts/d1_loco/sm_native_5d_m3e/eval_physx.py",
    "training/scripts/d1_loco/sm_native_5d_m3e/repro_ledger.py",
    "training/scripts/d1_loco/sm_native_5d_m3e/frozen_contract.py",
    "training/third_party/dynamimic_official/LICENSE",
    "training/third_party/dynamimic_official/supermimic/src/supermimic/learners/atomic_optimizer.py",
    "training/third_party/dynamimic_official/supermimic/src/supermimic/phys_backend/matrix_ops.py",
    "training/third_party/dynamimic_official/supermimic/src/supermimic/phys_backend/rotations.py",
    "training/third_party/dynamimic_official/supermimic/src/supermimic/phys_backend/spd_solve.py",
    "training/third_party/dynamimic_official/supermimic/src/supermimic/phys_backend/fixed_spd.py",
    "training/third_party/dynamimic_official/supermimic/src/supermimic/phys_backend/tree_ops.py",
    "training/third_party/dynamimic_official/supermimic/src/supermimic/phys_backend/neural_linear.py",
)

FORBIDDEN_DEPLOY_NAME_TOKENS = (
    "d_vio", "dvio", "world_model", "critic", "replay", "optimizer",
    "ckpt_iter", "auth_token", "secret", "id_rsa", ".pem", ".key", ".env",
)
FORBIDDEN_TRAINING_NAME_TOKENS = (
    "d_vio", "dvio", "sealed", "112", "auth_token", "secret", "id_rsa",
    ".pem", ".key", ".env", "private_backup", "backup_", "m4_",
)
FORBIDDEN_CODE_RE = re.compile(
    r"d_vio|D_VIO|DVIO|ddt_lab|DDT_Lab|world_model|replay_buffer|optimizer|critic|ckpt_iter"
)
TRAINING_FORBIDDEN_CODE = (
    "/" + "home/", "/" + "Users/", "C:\\" + "Users", "ddt_lab", "DDT_Lab", "DDT_Lab-private-backup",
    "AUTH_TOKEN_MISSING", "AUTH_TOKEN_ALREADY_CONSUMED", "AUTH_TOKEN_STAGE_MISMATCH",
    "AUTH_TOKEN_USER_EXPLICIT_AUTH_FALSE", "FROZEN_M3C_MANIFEST", "FROZEN_DVIO_MANIFEST",
    "m3e2d_f1_ledger", "m3e3_ledger", "watchdog_loco", "watchdog_telemetry",
    "private-backup", "sealed_test", "heldout_112_cases",
)
SECRET_PATTERNS = [
    re.compile(rb"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----"),
    re.compile(rb"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b"),
    re.compile(rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(rb"\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{24,}|xox[baprs]-[A-Za-z0-9]{20,})\b"),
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
        if rel in ("LICENSE", "NOTICE", "README.md", "README.zh-CN.md", "TRAINING.md", "TRAINING.zh-CN.md"):
            continue
        if not rel.startswith("training/"):
            for tok in FORBIDDEN_DEPLOY_NAME_TOKENS:
                if tok in p.name.lower() and not (rel.endswith(".py") and tok in ("critic", "optimizer")):
                    raise AssertionError(f"forbidden deploy filename token {tok!r}: {rel}")
        else:
            for tok in FORBIDDEN_TRAINING_NAME_TOKENS:
                if tok in p.name.lower():
                    raise AssertionError(f"forbidden training filename token {tok!r}: {rel}")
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

    # 5. Deployment surface code hygiene (unchanged strict rules)
    deploy_files = []
    for p in repo_files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        if rel.startswith(("src/", "scripts/")) and p.suffix.lower() in {".py", ".sh"}:
            deploy_files.append(p)
        if rel == "pyproject.toml":
            deploy_files.append(p)
    for p in deploy_files:
        text = p.read_text(encoding="utf-8")
        m = FORBIDDEN_CODE_RE.search(text)
        if m:
            raise AssertionError(f"forbidden deploy code token {m.group(0)!r} in {p.relative_to(REPO_ROOT)}")
    print(f"PASS deploy code hygiene ({len(deploy_files)} code/entry files)")

    # 5b. Training closure code hygiene: no private workspace paths/ledgers/auth/watchdog dependencies
    train_code = []
    for p in repo_files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        if rel.startswith("training/") and p.suffix.lower() in {".py", ".sh"}:
            train_code.append(p)
    for p in train_code:
        text = p.read_text(encoding="utf-8")
        for tok in TRAINING_FORBIDDEN_CODE:
            if tok in text:
                raise AssertionError(f"forbidden training code token {tok!r} in {p.relative_to(REPO_ROOT)}")
        m = re.search(r"\bDDT_LAB_ROOT\b", text)
        if m:
            raise AssertionError(f"legacy private-root name in {p.relative_to(REPO_ROOT)}")
    # Official DynaMimic vendored files must be verbatim; check known hashes
    official_expected = {
        "training/third_party/dynamimic_official/supermimic/src/supermimic/phys_backend/matrix_ops.py": "0a66aa2aca7bb22f3d1f574a2e77de639afe45c7eedde93829bf23309ede68d1",
        "training/third_party/dynamimic_official/supermimic/src/supermimic/phys_backend/rotations.py": "a414222f0ea7feccb1b1725411d33bd43d716b91b8db6c4da4ce45bfb30c1a1c",
        "training/third_party/dynamimic_official/supermimic/src/supermimic/phys_backend/spd_solve.py": "4faeb7c5b505ad90f03e9186a63dd704f5ec95d50927fd714524c2e7404ca2ba",
        "training/third_party/dynamimic_official/supermimic/src/supermimic/phys_backend/fixed_spd.py": "c653f8d0f91522cb39c44d4c624411b4f729e1e06d9b65286c3e7287a651d370",
        "training/third_party/dynamimic_official/supermimic/src/supermimic/phys_backend/tree_ops.py": "89cc08eb7994b9dff80250e5089870cb9b4467365f3873c3e81984085e4cfd9e",
        "training/third_party/dynamimic_official/supermimic/src/supermimic/phys_backend/neural_linear.py": "eec3e1683d2686a4929f37d325cd198ee8a9309e9b8e27dd72a92b26129a421c",
        "training/third_party/dynamimic_official/supermimic/src/supermimic/learners/atomic_optimizer.py": "c5851e4ca8c7607315cee0874b03b8d28abe2515cb2a7fb10b7a8faefebd400b",
    }
    for rel, exp in official_expected.items():
        actual = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
        if actual != exp:
            raise AssertionError(f"official DynaMimic file modified: {rel}")
    print(f"PASS training code hygiene ({len(train_code)} files; 7 official DynaMimic files verbatim)")

    # 5c. v1.0.0 deployment runtime parity (src/assets/runtime scripts/licenses)
    golden = json.loads((REPO_ROOT / "tests/golden_runtime_parity.json").read_text(encoding="utf-8"))["files"]
    for rel, exp in golden.items():
        p = REPO_ROOT / rel
        if not p.is_file():
            raise AssertionError(f"golden runtime file missing: {rel}")
        if hashlib.sha256(p.read_bytes()).hexdigest() != exp:
            raise AssertionError(f"v1.0.0 runtime file changed: {rel}")
    print(f"PASS v1.0.0 deployment runtime parity ({len(golden)} files byte-identical)")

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
    train_en = (REPO_ROOT / "TRAINING.md").read_text(encoding="utf-8")
    train_zh = (REPO_ROOT / "TRAINING.zh-CN.md").read_text(encoding="utf-8")
    for token in (
        "NOT_RUN", "random_scratch", "seed=101", "1800", "1024", "1,843,200", "6,144 MiB",
        "500", "1100", "16–19", "21–22", "Apache-2.0", "Known limitations",
        "Single training lineage", "320 N", "HOLD", "19.8", "13.7", "39.6", "7.9",
        "18/26", "16/26", "ERR-M3E3-CPU", "100 °C", "soft deadline", "cleanup reserve",
        "187,532", "195,000", "repro_budget_ledger", "COMPLETE", "retrained",
        "frozen_contract", "CONTRACT_BLOCKED", "BUDGET_LEDGER_CORRUPT", "started_epoch_s",
    ):
        if token not in train_en:
            raise AssertionError(f"TRAINING.md missing required token: {token}")
    for token in (
        "NOT_RUN", "random_scratch", "种子", "101", "1800", "1024", "1,843,200", "6,144 MiB",
        "500", "1100", "16–19", "21–22", "Apache-2.0", "已知局限", "单条训练谱系", "320 N", "HOLD",
        "19.8", "13.7", "39.6", "7.9", "18/26", "16/26", "ERR-M3E3-CPU", "100 °C",
        "软截止", "清理裕度", "187,532", "195,000", "repro_budget_ledger", "COMPLETE", "重训",
        "frozen_contract", "CONTRACT_BLOCKED", "BUDGET_LEDGER_CORRUPT", "started_epoch_s",
    ):
        if token not in train_zh:
            raise AssertionError(f"TRAINING.zh-CN.md missing required token: {token}")
    ref_metrics = json.loads((REPO_ROOT / "training/reference_metrics.json").read_text(encoding="utf-8"))
    cb = ref_metrics.get("claim_boundaries", {})
    for key in ("contact_force_320n", "single_seed_lineage", "paired_cpu_errata", "l3_scope",
                "applicability", "thermal_boundary", "release_status"):
        if key not in cb:
            raise AssertionError(f"reference_metrics.json claim_boundaries missing {key}")
    cb_text = json.dumps(cb, ensure_ascii=False)
    for token in ("360-381", "19.8", "13.7", "39.6", "7.9", "18/26", "16/26",
                  "partial source/state-distribution", "NOT_RUN"):
        if token not in cb_text:
            raise AssertionError(f"reference_metrics.json claim_boundaries missing {token}")
    for p_rel in ("README.md", "README.zh-CN.md", "TRAINING.md", "TRAINING.zh-CN.md",
                  "PROVENANCE.md", "RELEASE_NOTES.md", "training/PROVENANCE.md",
                  "training/reference_metrics.json"):
        body = (REPO_ROOT / p_rel).read_text(encoding="utf-8")
        if "small numeric differences" in body:
            raise AssertionError(f"unverified 'small numeric differences' wording in {p_rel}")
    if "main contains the source candidate" not in (REPO_ROOT / "RELEASE_NOTES.md").read_text(encoding="utf-8").lower():
        raise AssertionError("RELEASE_NOTES.md missing main-contains-source / not-formally-released status")
    for lf in (
        "LICENSE",
        "licenses/Dynamimic-LICENSE-Apache-2.0.txt",
        "licenses/IsaacLab-LICENSE-BSD-3-Clause.txt",
        "training/licenses/Dynamimic-LICENSE-Apache-2.0.txt",
        "training/licenses/SuperMimic-LICENSE-Apache-2.0.txt",
        "training/licenses/mjlab-LICENSE-Apache-2.0.txt",
        "training/third_party/dynamimic_official/LICENSE",
    ):
        if (REPO_ROOT / lf).stat().st_size < 1000:
            raise AssertionError(f"license file unexpectedly small: {lf}")
    if "Apache License" not in (REPO_ROOT / "LICENSE").read_text(encoding="utf-8"):
        raise AssertionError("LICENSE is not Apache-2.0 text")
    print("PASS documentation boundaries, training docs and license files")
    print("ALL RELEASE HYGIENE TESTS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
