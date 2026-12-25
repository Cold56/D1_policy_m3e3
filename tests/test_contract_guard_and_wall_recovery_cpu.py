#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 D1 Policy M3E-3 contributors
"""CPU-only P1/P2 compliance tests: frozen contract guard + abnormal-exit wall recovery.

Run with the training environment from environment/requirements-train.txt, CUDA hidden:
  CUDA_VISIBLE_DEVICES="" python tests/test_contract_guard_and_wall_recovery_cpu.py
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_ROOT = REPO_ROOT / "training"
for _p in (str(TRAINING_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from scripts.d1_loco.sm_native_5d_m3e import frozen_contract as FC  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e import repro_ledger as RL  # noqa: E402

CONTRACT_PATH = TRAINING_ROOT / "configs/d1_loco/sm_native_5d_m3e/m3e3_comfix_wmv1_contract.json"
CONTRACT_SHA = "016608c8d703f83225c3886e930ae3a9355d8f66e3fb2cb151f12d019d02d1e6"
CONTRACT = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
ENTRIES = {
    "train": "scripts.d1_loco.sm_native_5d_m3e.run_m3e3_comfix_wmv1_graph_launch",
    "train_legacy": "scripts.d1_loco.sm_native_5d_m3e.run_m3e2_train",
    "e1": "scripts.d1_loco.sm_native_5d_m3e.eval_builtin_diag",
    "e2": "scripts.d1_loco.sm_native_5d_m3e.eval_mjlab_holds",
    "e3": "scripts.d1_loco.sm_native_5d_m3e.eval_physx",
}
ARGV_STYLE_ENTRIES = {"train_legacy"}

PROBE_CODE = r"""
import importlib, json, os, sys
import torch
args = json.loads(os.environ["PROBE_ARGS"])
mod = importlib.import_module(os.environ["PROBE_ENTRY"])
try:
    if os.environ.get("PROBE_ARGV_STYLE") == "1":
        sys.argv = ["entry"] + list(args)
        rc = mod.main()
    else:
        rc = mod.main(args)
except SystemExit as exc:
    rc = exc.code if isinstance(exc.code, int) else 1
print("PROBE_RESULT=" + json.dumps({
    "rc": int(rc),
    "cuda_initialized": bool(torch.cuda.is_initialized()),
}))
"""


def _entry_args(entry: str, out_root: Path, extra: list[str] | None = None) -> list[str]:
    out = out_root / f"out_{entry}"
    if entry in ("train", "train_legacy"):
        args = ["--dry-run-preflight"]
    elif entry == "e1":
        args = ["--checkpoint", str(out_root / "dummy_missing_checkpoint.pt"), "--dry-run-preflight", "--out-dir", str(out)]
    else:
        args = ["--dry-run-preflight", "--out-dir", str(out)]
    if extra:
        args += extra
    return args


def _probe(entry: str, args: list[str], repo_root: Path, cwd: Path) -> tuple[dict, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PROBE_ENTRY"] = ENTRIES[entry]
    env["PROBE_ARGS"] = json.dumps(args)
    env["PROBE_ARGV_STYLE"] = "1" if entry in ARGV_STYLE_ENTRIES else "0"
    env["PYTHONPATH"] = str(repo_root / "training")
    proc = subprocess.run(
        [sys.executable, "-B", "-c", PROBE_CODE],
        cwd=str(cwd), env=env, text=True, capture_output=True, timeout=180,
    )
    if proc.returncode != 0:
        raise AssertionError(f"probe crashed rc={proc.returncode} entry={entry} stderr={proc.stderr[-2000:]}")
    result = None
    for line in proc.stdout.splitlines():
        if line.startswith("PROBE_RESULT="):
            result = json.loads(line[len("PROBE_RESULT="):])
    if result is None:
        raise AssertionError(f"probe result missing for {entry}: stdout={proc.stdout[-1000:]}")
    return result, proc.stderr


def _make_temp_repo(tmp: Path, contract_bytes: bytes | None = None, contract_symlink: Path | None = None) -> Path:
    repo = tmp / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        REPO_ROOT / "training", repo / "training",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "runs"),
    )
    os.symlink(REPO_ROOT / "assets", repo / "assets")
    os.symlink(REPO_ROOT / "src", repo / "src")
    canonical = repo / "training/configs/d1_loco/sm_native_5d_m3e/m3e3_comfix_wmv1_contract.json"
    if contract_bytes is not None:
        canonical.write_bytes(contract_bytes)
    if contract_symlink is not None:
        canonical.unlink()
        os.symlink(contract_symlink, canonical)
    return repo


def _modified_contract_bytes() -> bytes:
    obj = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    obj["training_budget_caps"]["max_train_auto_env_steps"] = int(obj["training_budget_caps"]["max_train_auto_env_steps"]) + 1000
    obj["evaluation_budget_caps"]["max_eval_env_steps_total"] = int(obj["evaluation_budget_caps"]["max_eval_env_steps_total"]) + 1000
    return (json.dumps(obj, indent=2) + "\n").encode("utf-8")


def test_p1_unified_contract_guard_matrix(tmp: Path) -> None:
    parsed, sha = FC.load_verified_contract()
    assert sha == CONTRACT_SHA and parsed["schema"] == CONTRACT["schema"]
    assert FC.FROZEN_CONTRACT_PATH == CONTRACT_PATH

    mod_bytes = _modified_contract_bytes()
    assert hashlib.sha256(mod_bytes).hexdigest() != CONTRACT_SHA
    mod_file = tmp / "modified_contract.json"
    mod_file.write_bytes(mod_bytes)
    same_file = tmp / "same_content_contract.json"
    same_file.write_bytes(CONTRACT_PATH.read_bytes())
    link_file = tmp / "contract_link.json"
    os.symlink(mod_file, link_file)

    # Case 1: canonical contract content modified (budget caps changed), all four entries.
    repo_mod = _make_temp_repo(tmp / "case_modified_canonical", contract_bytes=mod_bytes)
    # Case 2: canonical contract replaced by a symlink to an alternative contract.
    repo_link = _make_temp_repo(tmp / "case_canonical_symlink", contract_symlink=mod_file)
    # Cases via --contract on the real repo: modified path, same-content other path, symlink path.
    for entry in ENTRIES:
        out_root = tmp / f"outs_{entry}"
        out_root.mkdir(exist_ok=True)
        # canonical modified
        res, err = _probe(entry, _entry_args(entry, out_root), repo_mod, repo_mod)
        assert res["rc"] != 0 and res["cuda_initialized"] is False, (entry, res, err)
        assert "CONTRACT_BLOCKED" in err and "CONTRACT_SHA_MISMATCH" in err, (entry, err[-1000:])
        # canonical symlink
        res, err = _probe(entry, _entry_args(entry, out_root), repo_link, repo_link)
        assert res["rc"] != 0 and res["cuda_initialized"] is False, (entry, res, err)
        assert "CONTRACT_BLOCKED" in err and "CONTRACT_SYMLINK_FORBIDDEN" in err, (entry, err[-1000:])
        # --contract modified path
        res, err = _probe(entry, _entry_args(entry, out_root, ["--contract", str(mod_file)]), REPO_ROOT, REPO_ROOT)
        assert res["rc"] != 0 and res["cuda_initialized"] is False, (entry, res, err)
        assert "CONTRACT_BLOCKED" in err and "CONTRACT_PATH_MISMATCH" in err, (entry, err[-1000:])
        # --contract same content but different path
        res, err = _probe(entry, _entry_args(entry, out_root, ["--contract", str(same_file)]), REPO_ROOT, REPO_ROOT)
        assert res["rc"] != 0 and res["cuda_initialized"] is False, (entry, res, err)
        assert "CONTRACT_BLOCKED" in err and "CONTRACT_PATH_MISMATCH" in err, (entry, err[-1000:])
        # --contract symlink pointing to an alternative contract
        res, err = _probe(entry, _entry_args(entry, out_root, ["--contract", str(link_file)]), REPO_ROOT, REPO_ROOT)
        assert res["rc"] != 0 and res["cuda_initialized"] is False, (entry, res, err)
        assert "CONTRACT_BLOCKED" in err and "CONTRACT_SYMLINK_FORBIDDEN" in err, (entry, err[-1000:])
    assert not torch.cuda.is_initialized()
    print("PASS P1 frozen contract guard: modified caps/path/same-content-other-path/symlink rejected by train/public launcher/legacy train entry/E1/E2/E3; cuda_initialized=false")


def _env_snapshot(ledger: Path) -> dict:
    return json.loads(ledger.read_text(encoding="utf-8"))["evaluation"]


def _legacy_ledger_skeleton(*, evaluation: dict | None = None) -> dict:
    """Minimal pre-P2 (R3) ledger shape: no P2 timestamps/reconciliation_events yet."""
    return {
        "schema": RL.LEDGER_SCHEMA,
        "training": {
            "gpu_launches": 0, "outer_wall_s": 0.0, "env_steps_train": 0,
            "wm_updates": 0, "actor_updates": 0, "critic_mb_steps": 0,
            "lineage": None, "last_checkpoint": None, "last_run_dir": None,
            "active": None, "launches": [],
        },
        "evaluation": {
            "gpu_launches": 1, "outer_wall_s": 0.0, "env_steps_eval": 0,
            "physics_substeps_eval": 0, "launches": [], "active": None,
            **(evaluation or {}),
        },
    }


def _mark_stale(ledger: Path, *, updates: dict, pid: int = 2147483000) -> None:
    obj = json.loads(ledger.read_text(encoding="utf-8"))
    active = obj["evaluation"]["active"]
    assert isinstance(active, dict)
    active["pid"] = pid
    active["hostname"] = socket.gethostname()
    active.update(updates)
    ledger.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _begin(ledger: Path, out: Path, *, planned: int = 100, max_wall: float = 60.0, role: str = "eval_test") -> str:
    res = RL.begin_eval_launch(
        ledger_path=ledger, contract=CONTRACT, role=role, out_dir=out,
        planned_steps=planned, max_eval_wall_s=max_wall,
    )
    return res["launch_id"]


def _events(ledger: Path) -> list[dict]:
    return json.loads(ledger.read_text(encoding="utf-8")).get("reconciliation_events", [])


def test_p2_no_steps_exit_and_init_exit_cap(tmp: Path) -> None:
    # 1) abnormal exit immediately after begin, before any physical step.
    ledger = tmp / "p2_no_steps.json"
    out = tmp / "p2_no_steps_out"
    lid = _begin(ledger, out, planned=100, max_wall=30.0)
    ev = _env_snapshot(ledger)
    assert ev["gpu_launches"] == 1 and ev["env_steps_eval"] == 0
    active = ev["active"]
    assert active["launch_id"] == lid and active["started_epoch_s"] > 0
    assert isinstance(active["started_at_utc"], str) and active["started_at_utc"].endswith("Z")
    started = time.time() - 5.0
    _mark_stale(ledger, updates={"started_epoch_s": started, "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started))})
    _begin(ledger, tmp / "p2_no_steps_out2", planned=100, max_wall=20.0)
    ev = _env_snapshot(ledger)
    rec = ev["launches"][-1]
    assert rec["status"] == "ABANDONED_RECONCILED" and rec["active"] is False
    wr = rec["wall_recovery"]
    assert 4.5 <= wr["recovered_wall_charge_s"] <= 5.8, wr
    assert ev["env_steps_eval"] == 0 and ev["physics_substeps_eval"] == 0
    assert 4.5 <= ev["outer_wall_s"] <= 5.8
    assert len([e for e in _events(ledger) if e.get("kind") == "evaluation_abnormal_exit_wall_reconciliation"]) == 1

    # 2) abnormal exit during initialization, elapsed exceeds max_wall -> capped at max_eval_wall_s.
    ledger2 = tmp / "p2_init.json"
    out2 = tmp / "p2_init_out"
    _begin(ledger2, out2, planned=100, max_wall=30.0)
    old = time.time() - 500.0
    _mark_stale(ledger2, updates={"started_epoch_s": old, "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(old))})
    _begin(ledger2, tmp / "p2_init_out2", planned=100, max_wall=50.0)
    ev2 = _env_snapshot(ledger2)
    rec2 = ev2["launches"][-1]["wall_recovery"]
    assert rec2["recovered_wall_charge_s"] == 30.0
    assert ev2["outer_wall_s"] == 30.0
    assert rec2["max_eval_wall_s"] == 30.0 and rec2["utc_elapsed_s"] >= 499.0
    print("PASS P2 abnormal no-step/init exit bills conservative UTC wall capped by max_eval_wall_s")


def test_p2_partial_steps_and_last_progress_hard_kill(tmp: Path) -> None:
    # Partial physical steps: already billed steps/wall preserved, only remaining wall is settled.
    ledger = tmp / "p2_partial.json"
    out = tmp / "p2_partial_out"
    lid = _begin(ledger, out, planned=100, max_wall=100.0)
    RL.record_eval_progress(ledger, lid, steps_delta=64, substeps_delta=256, elapsed_wall_s=10.0)
    ev_before = _env_snapshot(ledger)
    assert ev_before["env_steps_eval"] == 64 and ev_before["physics_substeps_eval"] == 256
    assert ev_before["outer_wall_s"] == 10.0
    # Simulate process killed ~40 s after launch start (30 s after last recorded progress).
    started = time.time() - 40.0
    _mark_stale(ledger, updates={"started_epoch_s": started, "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started))})
    _begin(ledger, tmp / "p2_partial_out2", planned=100, max_wall=50.0)
    ev_after = _env_snapshot(ledger)
    rec = ev_after["launches"][-1]
    wr = rec["wall_recovery"]
    assert ev_after["env_steps_eval"] == 64 and ev_after["physics_substeps_eval"] == 256
    assert wr["already_charged_wall_s"] == 10.0
    assert 29.0 <= wr["recovered_wall_charge_s"] <= 31.0, wr
    assert 39.0 <= ev_after["outer_wall_s"] <= 41.0, ev_after["outer_wall_s"]
    assert wr["recovered_total_wall_s"] <= wr["max_eval_wall_s"]

    # Hard termination after last progress record: wall from start to recovery is billed, not just last progress.
    ledger2 = tmp / "p2_hard_after_progress.json"
    lid2 = _begin(ledger2, tmp / "p2_hard_out", planned=100, max_wall=60.0)
    RL.record_eval_progress(ledger2, lid2, steps_delta=8, substeps_delta=32, elapsed_wall_s=5.0)
    now = time.time()
    started2 = now - 50.0
    last_prog = now - 10.0
    _mark_stale(ledger2, updates={
        "started_epoch_s": started2,
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started2)),
        "last_progress_epoch_s": last_prog,
        "last_progress_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(last_prog)),
        "charged_wall_s": 5.0,
    })
    _begin(ledger2, tmp / "p2_hard_out2", planned=100, max_wall=30.0)
    ev2 = _env_snapshot(ledger2)
    wr2 = ev2["launches"][-1]["wall_recovery"]
    assert 44.0 <= wr2["recovered_wall_charge_s"] <= 46.0, wr2
    assert 49.0 <= ev2["outer_wall_s"] <= 52.0, ev2["outer_wall_s"]
    assert ev2["env_steps_eval"] == 8 and ev2["physics_substeps_eval"] == 32

    # Elapsed beyond launch max wall after partial progress: only the remaining cap up to max_eval_wall_s is charged.
    ledger3 = tmp / "p2_partial_cap.json"
    lid3 = _begin(ledger3, tmp / "p2_partial_cap_out", planned=100, max_wall=30.0)
    RL.record_eval_progress(ledger3, lid3, steps_delta=4, substeps_delta=16, elapsed_wall_s=25.0)
    old3 = time.time() - 500.0
    _mark_stale(ledger3, updates={"started_epoch_s": old3, "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(old3))})
    _begin(ledger3, tmp / "p2_partial_cap_out2", planned=100, max_wall=20.0)
    ev3 = _env_snapshot(ledger3)
    wr3 = ev3["launches"][-1]["wall_recovery"]
    assert wr3["already_charged_wall_s"] == 25.0
    assert wr3["recovered_wall_charge_s"] == 5.0 and wr3["recovered_total_wall_s"] == 30.0
    assert ev3["outer_wall_s"] == 30.0 and ev3["env_steps_eval"] == 4
    print("PASS P2 partial steps / hard-kill after last progress: retained steps + conservative remaining wall capped by max_eval_wall_s")


def test_p2_no_double_billing_and_cap_still_enforced(tmp: Path) -> None:
    ledger = tmp / "p2_repeat.json"
    # Seed ledger with 300 s already consumed (old minimal shape must be accepted/completed).
    seeded = _legacy_ledger_skeleton(evaluation={
        "outer_wall_s": 300.0, "env_steps_eval": 1000, "physics_substeps_eval": 4000,
    })
    ledger.write_text(json.dumps(seeded, indent=2), encoding="utf-8")
    _begin(ledger, tmp / "p2_repeat_out", planned=100, max_wall=30.0)
    old = time.time() - 40.0
    _mark_stale(ledger, updates={"started_epoch_s": old, "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(old))})
    # Next launch with 60 s budget: recovery charges 30 s (would fit 360 if max_wall=30), but 330+60 > 360 -> reject after persist.
    try:
        _begin(ledger, tmp / "p2_repeat_out2", planned=100, max_wall=60.0)
        raise AssertionError("expected wall cap rejection")
    except RL.BudgetCapExceeded as exc:
        assert "max_eval_outer_wall_s_total" in str(exc)
    ev = _env_snapshot(ledger)
    assert ev["outer_wall_s"] == 330.0 and ev["active"] is None
    events1 = [e for e in _events(ledger) if e.get("kind") == "evaluation_abnormal_exit_wall_reconciliation"]
    assert len(events1) == 1 and events1[0]["recovered_wall_charge_s"] == 30.0
    # Repeat the rejected call: no active launch remains, recovery must not bill again.
    for _ in range(2):
        try:
            _begin(ledger, tmp / "p2_repeat_out2", planned=100, max_wall=60.0)
            raise AssertionError("expected repeated wall cap rejection")
        except RL.BudgetCapExceeded:
            pass
    ev2 = _env_snapshot(ledger)
    assert ev2["outer_wall_s"] == 330.0
    events2 = [e for e in _events(ledger) if e.get("kind") == "evaluation_abnormal_exit_wall_reconciliation"]
    assert len(events2) == 1
    print("PASS P2 repeated recovery does not double-bill and cumulative wall cap remains enforced")


def test_p2_clock_rollback_old_ledger_and_corruption(tmp: Path) -> None:
    # Clock rollback / future start: never under-bill; settle full max_eval_wall_s minus already billed.
    ledger = tmp / "p2_rollback.json"
    lid = _begin(ledger, tmp / "p2_rollback_out", planned=100, max_wall=30.0)
    RL.record_eval_progress(ledger, lid, steps_delta=16, substeps_delta=64, elapsed_wall_s=4.0)
    future = time.time() + 3600.0
    _mark_stale(ledger, updates={"started_epoch_s": future, "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(future))})
    _begin(ledger, tmp / "p2_rollback_out2", planned=100, max_wall=20.0)
    ev = _env_snapshot(ledger)
    wr = ev["launches"][-1]["wall_recovery"]
    assert wr["clock_anomaly"] is True and "CLOCK_ROLLBACK" in wr["basis"]
    assert wr["recovered_wall_charge_s"] == 26.0
    assert ev["outer_wall_s"] == 30.0 and ev["env_steps_eval"] == 16

    # Legacy ledger active record without started_epoch_s: parse legacy ISO started_at_utc.
    ledger_old = tmp / "p2_old_iso.json"
    started_old = time.time() - 15.0
    ledger_old.write_text(json.dumps(_legacy_ledger_skeleton(evaluation={
        "active": {
            "launch_id": "legacy-1", "kind": "evaluation", "role": "legacy", "pid": 2147483000,
            "hostname": socket.gethostname(),
            "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started_old)),
            "out_dir": str(tmp / "legacy_out"), "planned_steps": 100, "max_eval_wall_s": 25.0,
            "charged_steps": 0, "charged_substeps": 0, "charged_wall_s": 0.0,
            "status": "RUNNING", "active": True,
        },
    }), indent=2), encoding="utf-8")
    _begin(ledger_old, tmp / "p2_old_out2", planned=100, max_wall=20.0)
    ev_old = _env_snapshot(ledger_old)
    rec_old = ev_old["launches"][-1]["wall_recovery"]
    assert rec_old["started_epoch_source"] == "started_at_utc_legacy_iso"
    assert 14.0 <= rec_old["recovered_wall_charge_s"] <= 16.5, rec_old
    assert ev_old["outer_wall_s"] <= 25.0

    # Legacy active without any start timestamp -> conservative full max_eval_wall_s fallback.
    ledger_old2 = tmp / "p2_old_missing.json"
    ledger_old2.write_text(json.dumps(_legacy_ledger_skeleton(evaluation={
        "active": {
            "launch_id": "legacy-2", "kind": "evaluation", "role": "legacy", "pid": 2147483000,
            "hostname": socket.gethostname(), "out_dir": str(tmp / "legacy2_out"),
            "planned_steps": 100, "max_eval_wall_s": 25.0, "charged_steps": 0,
            "charged_substeps": 0, "charged_wall_s": 0.0, "status": "RUNNING", "active": True,
        },
    }), indent=2), encoding="utf-8")
    _begin(ledger_old2, tmp / "p2_old2_out2", planned=100, max_wall=20.0)
    ev_old2 = _env_snapshot(ledger_old2)
    rec_old2 = ev_old2["launches"][-1]["wall_recovery"]
    assert rec_old2["clock_anomaly"] is True and rec_old2["recovered_wall_charge_s"] == 25.0
    assert ev_old2["outer_wall_s"] == 25.0

    # Corrupted ledger JSON / wrong schema / missing section / malformed billing counter:
    # fail closed and never overwrite or reset consumption to zero.
    bad_payloads = [
        b"{not valid json",
        b"{\"schema\":\"unknown-v0\"}",
        b"[]",
        json.dumps({"schema": RL.LEDGER_SCHEMA, "evaluation": _legacy_ledger_skeleton()["evaluation"]}).encode(),
        json.dumps(_legacy_ledger_skeleton(evaluation={"outer_wall_s": -1.0}), indent=2).encode(),
        json.dumps(_legacy_ledger_skeleton(evaluation={"env_steps_eval": "1000"}), indent=2).encode(),
        json.dumps(
            {**_legacy_ledger_skeleton(), "training": "corrupted"},
            indent=2,
        ).encode(),
    ]
    for idx, raw in enumerate(bad_payloads):
        bad = tmp / f"p2_corrupt_{idx}.json"
        bad.write_bytes(raw)
        try:
            _begin(bad, tmp / f"p2_corrupt_out_{idx}", planned=100, max_wall=20.0)
            raise AssertionError(f"expected ledger corruption rejection for case {idx}")
        except RL.BudgetCapExceeded as exc:
            assert "BUDGET_LEDGER_CORRUPT" in str(exc)
        assert bad.read_bytes() == raw
    print("PASS P2 clock rollback/legacy ledger compatibility/corrupted ledger fail-closed")


def main() -> int:
    assert not torch.cuda.is_initialized()
    with tempfile.TemporaryDirectory(prefix="m3e3_p1_p2_cpu_") as td:
        tmp = Path(td)
        test_p1_unified_contract_guard_matrix(tmp)
        test_p2_no_steps_exit_and_init_exit_cap(tmp)
        test_p2_partial_steps_and_last_progress_hard_kill(tmp)
        test_p2_no_double_billing_and_cap_still_enforced(tmp)
        test_p2_clock_rollback_old_ledger_and_corruption(tmp)
    assert not torch.cuda.is_initialized()
    print("ALL P1/P2 CONTRACT GUARD + WALL RECOVERY CPU TESTS PASS (0 GPU)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
