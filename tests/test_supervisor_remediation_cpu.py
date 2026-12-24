#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 D1 Policy M3E-3 contributors
"""CPU-only regression tests for Supervisor remediation R1-R5.

Requires the training environment (`environment/requirements-train.txt`). No GPU,
real training, simulator launch or hardware access is used.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_ROOT = REPO_ROOT / "training"
for _p in (str(TRAINING_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from scripts.d1_loco.sm_native_5d_m3e import eval_common as EC  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e import eval_physx as E3  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e import repro_ledger as RL  # noqa: E402
from scripts.d1_loco.sm_native_5d_m3e import run_m3e2_train as TRAIN  # noqa: E402

CFG = json.loads((TRAINING_ROOT / "configs/d1_loco/sm_native_5d_m3e/m3e3_dynamimic_comfix_wmv1_cfg.json").read_text())
CONTRACT = json.loads((TRAINING_ROOT / "configs/d1_loco/sm_native_5d_m3e/m3e3_comfix_wmv1_contract.json").read_text())
CFG_SHA = hashlib.sha256((TRAINING_ROOT / "configs/d1_loco/sm_native_5d_m3e/m3e3_dynamimic_comfix_wmv1_cfg.json").read_bytes()).hexdigest()
CONTRACT_SHA = hashlib.sha256((TRAINING_ROOT / "configs/d1_loco/sm_native_5d_m3e/m3e3_comfix_wmv1_contract.json").read_bytes()).hexdigest()
STAGE = "M3E3_DYNAMIMIC_COMFIX_WMV1_1800"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expect_raises(exc_type, fn, contains: str | None = None) -> None:
    try:
        fn()
    except exc_type as exc:
        if contains and contains not in str(exc):
            raise AssertionError(f"exception {exc!r} missing {contains!r}")
        return
    raise AssertionError(f"expected {exc_type.__name__}")


class _FakeData:
    def __init__(self, n: int = 8) -> None:
        self.default_root_state = torch.zeros((n, 13))
        self.default_joint_pos = torch.zeros((n, 16))
        self.default_joint_vel = torch.zeros((n, 16))
        self.joint_pos = torch.zeros((n, 16))
        self.joint_vel = torch.zeros((n, 16))
        self.projected_gravity_b = torch.zeros((n, 3))
        self.root_ang_vel_b = torch.zeros((n, 3))
        self.root_lin_vel_b = torch.zeros((n, 3))
        self.root_quat_w = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1)
        self.root_pos_w = torch.zeros((n, 3))
        self.body_pos_w = torch.zeros((n, 12, 3))
        self.body_quat_w = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 12, 1)
        self.applied_torque = torch.zeros((n, 16))


class _FakeRobot:
    def __init__(self, n: int = 8) -> None:
        self.data = _FakeData(n)

    def write_root_state_to_sim(self, _state) -> None:
        pass

    def write_joint_state_to_sim(self, _pos, _vel) -> None:
        pass


class _FakeEnv:
    def __init__(self, n: int = 8) -> None:
        self.device = "cpu"
        self.robot = _FakeRobot(n)
        self.contact_sensor = SimpleNamespace(data=SimpleNamespace(net_forces_w=torch.zeros((n, 20, 3))))
        self.action_manager = SimpleNamespace(process_action=lambda _a: None, apply_action=lambda: None)
        self.scene = SimpleNamespace(
            env_origins=torch.zeros((n, 3)),
            write_data_to_sim=lambda: None,
            update=lambda dt=0.0: None,
        )
        self.sim = SimpleNamespace(step=lambda render=False: None, forward=lambda: None)
        self.reset = lambda: None
        self.handles = {
            "raw": self,
            "robot": self.robot,
            "contact_sensor": self.contact_sensor,
            "joint_ids": torch.arange(16, dtype=torch.long),
            "foot_body_ids": [0, 1, 2, 3],
            "foot_cs_ids": torch.tensor([0, 1, 2, 3], dtype=torch.long),
            "non_foot_cs_ids": torch.tensor([4, 5, 6, 7], dtype=torch.long),
        }


class _FakeActor:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
        if self.fail:
            raise RuntimeError("INJECTED_ACTOR_FAILURE")
        return torch.zeros((obs.shape[0], 16), dtype=torch.float32)


def test_wall_budget() -> None:
    expect_raises(ValueError, lambda: RL.EvalWallBudget.validate_only(10.0, 10.0), "must strictly exceed")
    expect_raises(ValueError, lambda: RL.EvalWallBudget.validate_only(0.0, 0.0), "must be > 0")
    info = RL.EvalWallBudget.validate_only(180.0, 12.0)
    assert info["script_soft_deadline_elapsed_s"] == 168.0
    assert info["external_watchdog_hard_stop"] == "NOT_IMPLEMENTED_BY_SCRIPT"
    budget = RL.EvalWallBudget(start_monotonic=100.0, max_wall_s=30.0, cleanup_reserve_s=10.0)
    assert abs(budget.soft_deadline_elapsed_s - 20.0) < 1e-9
    budget.check(now_monotonic=119.9)
    expect_raises(RL.EvalWallBudgetExceeded, lambda: budget.check(now_monotonic=120.0), "EVAL_WALL_SOFT_DEADLINE_REACHED")
    assert budget.remaining(now_monotonic=115.0) == 5.0
    print("PASS R2 wall-budget validation and soft-deadline enforcement")


def test_eval_ledger_cumulative_and_caps(tmp: Path) -> None:
    assert RL.TOTAL_PLANNED_EVAL_ENV_STEPS == 187532
    assert sum(RL.FULL_EVAL_PLAN_STEPS.values()) == 187532
    ledger = tmp / "eval_ledger.json"
    out1 = tmp / "e1_out"
    l1 = RL.begin_eval_launch(ledger_path=ledger, contract=CONTRACT, role="eval_builtin_diag", out_dir=out1,
                              planned_steps=119232, max_eval_wall_s=180.0)["launch_id"]
    RL.record_eval_progress(ledger, l1, steps_delta=119232, substeps_delta=119232 * 4, elapsed_wall_s=34.0)
    RL.finalize_eval_launch(ledger, l1, status="COMPLETE", wall_s=34.189)
    snap = RL.get_ledger_snapshot(ledger)["evaluation"]
    assert snap["env_steps_eval"] == 119232 and snap["physics_substeps_eval"] == 476928
    assert snap["gpu_launches"] == 1 and snap["active"] is None

    l2 = RL.begin_eval_launch(ledger_path=ledger, contract=CONTRACT, role="eval_mjlab_holds", out_dir=tmp / "e2_out",
                              planned_steps=15500, max_eval_wall_s=150.0)["launch_id"]
    RL.record_eval_progress(ledger, l2, steps_delta=15500, substeps_delta=15500 * 4, elapsed_wall_s=20.0)
    RL.finalize_eval_launch(ledger, l2, status="COMPLETE", wall_s=20.864)

    l3 = RL.begin_eval_launch(ledger_path=ledger, contract=CONTRACT, role="eval_physx_26sc_holds", out_dir=tmp / "e3_out",
                              planned_steps=52800, max_eval_wall_s=180.0)["launch_id"]
    RL.record_eval_progress(ledger, l3, steps_delta=52800, substeps_delta=52800 * 4, elapsed_wall_s=108.0)
    RL.finalize_eval_launch(ledger, l3, status="COMPLETE", wall_s=108.512)
    snap = RL.get_ledger_snapshot(ledger)["evaluation"]
    assert snap["env_steps_eval"] == 187532
    assert snap["physics_substeps_eval"] == 750128
    assert snap["gpu_launches"] == 3
    assert snap["outer_wall_s"] < 360.0
    # Re-running E1 (even with a different out-dir) is blocked by cumulative budget.
    expect_raises(RL.BudgetCapExceeded,
                  lambda: RL.begin_eval_launch(ledger_path=ledger, contract=CONTRACT, role="eval_builtin_diag",
                                               out_dir=tmp / "e1_other_out", planned_steps=119232, max_eval_wall_s=180.0),
                  "EVAL_BUDGET_CAP_EXCEEDED")
    # Training bucket stays independent.
    t = RL.get_ledger_snapshot(ledger)["training"]
    assert t["gpu_launches"] == 0 and t["env_steps_train"] == 0
    print("PASS R3 cumulative evaluation accounting plan 187,532 <= 195,000 and duplicate E1 blocked")


def test_eval_failure_accumulates_and_blocks(tmp: Path) -> None:
    ledger = tmp / "eval_fail_ledger.json"
    l1 = RL.begin_eval_launch(ledger_path=ledger, contract=CONTRACT, role="eval_builtin_diag", out_dir=tmp / "fail1",
                              planned_steps=119232, max_eval_wall_s=180.0)["launch_id"]
    RL.record_eval_progress(ledger, l1, steps_delta=50000, substeps_delta=50000 * 4, elapsed_wall_s=40.0)
    RL.finalize_eval_launch(ledger, l1, status="FAIL", wall_s=41.0)
    assert RL.get_ledger_snapshot(ledger)["evaluation"]["env_steps_eval"] == 50000
    # Retry is allowed only within remaining cap, and failure consumption stays cumulative.
    l2 = RL.begin_eval_launch(ledger_path=ledger, contract=CONTRACT, role="eval_builtin_diag", out_dir=tmp / "fail2",
                              planned_steps=119232, max_eval_wall_s=180.0)["launch_id"]
    RL.record_eval_progress(ledger, l2, steps_delta=119232, substeps_delta=119232 * 4, elapsed_wall_s=34.0)
    RL.finalize_eval_launch(ledger, l2, status="COMPLETE", wall_s=34.0)
    l3 = RL.begin_eval_launch(ledger_path=ledger, contract=CONTRACT, role="eval_mjlab_holds", out_dir=tmp / "fail3",
                              planned_steps=15500, max_eval_wall_s=150.0)["launch_id"]
    RL.record_eval_progress(ledger, l3, steps_delta=15500, substeps_delta=15500 * 4, elapsed_wall_s=20.0)
    RL.finalize_eval_launch(ledger, l3, status="COMPLETE", wall_s=20.0)
    # 50,000 + 119,232 + 15,500 = 184,732 used; E3 52,800 would exceed 195,000.
    expect_raises(RL.BudgetCapExceeded,
                  lambda: RL.begin_eval_launch(ledger_path=ledger, contract=CONTRACT, role="eval_physx_26sc_holds",
                                               out_dir=tmp / "fail4", planned_steps=52800, max_eval_wall_s=180.0),
                  "EVAL_BUDGET_CAP_EXCEEDED")
    print("PASS R3 failed launch consumption is retained and blocks over-cap restart/new out-dir")


def test_e3_phase_status_accounting_and_cleanup(tmp: Path) -> None:
    contract = CONTRACT

    def make_acc(name: str, planned: int = 20):
        out = tmp / name
        ledger = tmp / f"{name}_ledger.json"
        acc = RL.EvalRunAccounting(
            role="eval_physx_26sc_holds", out_dir=out, ledger_path=ledger, contract=contract,
            planned_steps=planned, max_eval_wall_s=180.0, cleanup_reserve_s=12.0,
            state_filename="physx_eval_run_state.json",
        )
        acc.begin()
        return acc, out, ledger

    # Normal completion: status COMPLETE must not be overwritten to ERROR by finally.
    acc, out, ledger = make_acc("e3_normal")
    cleanup_called = {"n": 0}

    def cleanup_ok():
        cleanup_called["n"] += 1
        return {"cleanup_ok": True, "errors": []}

    rc, status, snap = E3.run_live_phases(
        accounting=acc, budget=acc.wall_budget,
        setup_and_26sc=lambda: acc.charge(8, "26sc"),
        holds=lambda: acc.charge(12, "holds"),
        cleanup_fn=cleanup_ok, out_dir=out,
    )
    assert (rc, status, snap["status"]) == (0, "COMPLETE", "COMPLETE")
    state = json.loads((out / "physx_eval_run_state.json").read_text())
    assert state["status"] == "COMPLETE" and state["sc_steps"] == 8 and state["hold_steps"] == 12
    assert state["env_steps_eval"] == 20 and cleanup_called["n"] == 1
    assert RL.get_ledger_snapshot(ledger)["evaluation"]["env_steps_eval"] == 20
    assert not (out / "physx_eval_failure.json").exists()

    # Stage interruption (soft wall budget): preserve step count, cleanup, failure evidence.
    acc, out, ledger = make_acc("e3_wall")
    cleanup_called = {"n": 0}

    def stage_int():
        acc.charge(8, "26sc")
        raise RL.EvalWallBudgetExceeded("EVAL_WALL_SOFT_DEADLINE_REACHED", elapsed_s=168.0, max_wall_s=180.0, cleanup_reserve_s=12.0)

    rc, status, snap = E3.run_live_phases(
        accounting=acc, budget=acc.wall_budget,
        setup_and_26sc=stage_int,
        holds=lambda: (_ for _ in ()).throw(AssertionError("holds must not run")),
        cleanup_fn=lambda: (cleanup_called.__setitem__("n", cleanup_called["n"] + 1) or {"cleanup_ok": True}),
        out_dir=out,
    )
    assert (rc, status) == (2, "INTERRUPTED_WALL_BUDGET")
    state = json.loads((out / "physx_eval_run_state.json").read_text())
    assert state["status"] == "INTERRUPTED_WALL_BUDGET" and state["env_steps_eval"] == 8 and state["hold_steps"] == 0
    fail = json.loads((out / "physx_eval_failure.json").read_text())
    assert fail["status"] == "INTERRUPTED_WALL_BUDGET" and fail["accounting"]["env_steps_eval"] == 8
    assert RL.get_ledger_snapshot(ledger)["evaluation"]["env_steps_eval"] == 8
    assert cleanup_called["n"] == 1

    # Exception exit: consumed steps preserved, ledger finalized, cleanup executes.
    acc, out, ledger = make_acc("e3_exception")
    cleanup_called = {"n": 0}

    def stage_exc():
        acc.charge(8, "26sc")
        acc.charge(4, "26sc")
        raise RuntimeError("INJECTED_STAGE_EXCEPTION")

    rc, status, snap = E3.run_live_phases(
        accounting=acc, budget=acc.wall_budget,
        setup_and_26sc=stage_exc,
        holds=lambda: None,
        cleanup_fn=lambda: (cleanup_called.__setitem__("n", cleanup_called["n"] + 1) or {"cleanup_ok": True}),
        out_dir=out,
    )
    assert (rc, status) == (1, "FAIL")
    state = json.loads((out / "physx_eval_run_state.json").read_text())
    assert state["status"] == "FAIL" and state["env_steps_eval"] == 12
    assert state["error"] and "INJECTED_STAGE_EXCEPTION" in state["error"]
    fail = json.loads((out / "physx_eval_failure.json").read_text())
    assert fail["status"] == "FAIL" and "INJECTED_STAGE_EXCEPTION" in fail["traceback"]
    led = RL.get_ledger_snapshot(ledger)["evaluation"]
    assert led["env_steps_eval"] == 12 and led["active"] is None
    assert cleanup_called["n"] == 1

    # Cleanup path error after successful stages is recorded without overwriting COMPLETE silently.
    acc, out, ledger = make_acc("e3_cleanup_err")

    def cleanup_bad():
        raise RuntimeError("INJECTED_CLEANUP_ERROR")

    rc, status, snap = E3.run_live_phases(
        accounting=acc, budget=acc.wall_budget,
        setup_and_26sc=lambda: acc.charge(2, "26sc"),
        holds=lambda: acc.charge(2, "holds"),
        cleanup_fn=cleanup_bad, out_dir=out,
    )
    assert (rc, status) == (4, "COMPLETE_CLEANUP_ERROR")
    state = json.loads((out / "physx_eval_run_state.json").read_text())
    assert state["status"] == "COMPLETE_CLEANUP_ERROR"
    assert state["cleanup"]["cleanup_ok"] is False
    assert any("INJECTED_CLEANUP_ERROR" in e for e in state["cleanup"]["errors"])
    assert state["env_steps_eval"] == 4
    assert RL.get_ledger_snapshot(ledger)["evaluation"]["env_steps_eval"] == 4
    print("PASS R1 E3 status/accounting: COMPLETE, wall interruption, exception, cleanup error paths")


def test_e3_stage_runner_incremental_charge(tmp: Path) -> None:
    # Direct _run_26sc stage test with fake CPU env: verify incremental charge before actor exception.
    scenarios = E3.build_26_scenarios()[:1]
    out = tmp / "e3_stage_direct"
    out.mkdir(parents=True, exist_ok=True)
    ledger = tmp / "e3_stage_direct_ledger.json"
    acc = RL.EvalRunAccounting(
        role="eval_physx_26sc_holds", out_dir=out, ledger_path=ledger, contract=CONTRACT,
        planned_steps=20, max_eval_wall_s=180.0, cleanup_reserve_s=12.0,
        state_filename="physx_eval_run_state.json",
    )
    acc.begin()
    env = _FakeEnv()
    summaries, meta, steps = E3._run_26sc(
        env.handles, _FakeActor(), scenarios, out, 101, None,
        budget=acc.wall_budget, accounting=acc, max_steps=1,
        evaluate_fn=lambda traj, sc, **kw: {"dummy": True},
        summarize_fn=lambda rows: {"num_envs": len(rows)},
    )
    assert steps == 8 and acc.env_steps_eval == 8 and acc.sc_steps == 8
    assert summaries == [{"num_envs": 4}]
    acc.finalize(status="COMPLETE", cleanup={"cleanup_ok": True, "errors": []})
    assert RL.get_ledger_snapshot(ledger)["evaluation"]["env_steps_eval"] == 8

    out2 = tmp / "e3_stage_fail"
    out2.mkdir(parents=True, exist_ok=True)
    ledger2 = tmp / "e3_stage_fail_ledger.json"
    acc2 = RL.EvalRunAccounting(
        role="eval_physx_26sc_holds", out_dir=out2, ledger_path=ledger2, contract=CONTRACT,
        planned_steps=20, max_eval_wall_s=180.0, cleanup_reserve_s=12.0,
        state_filename="physx_eval_run_state.json",
    )
    acc2.begin()
    expect_raises(RuntimeError, lambda: E3._run_26sc(
        env.handles, _FakeActor(fail=True), scenarios, out2, 101, None,
        budget=acc2.wall_budget, accounting=acc2, max_steps=1,
        evaluate_fn=lambda traj, sc, **kw: {"dummy": True},
        summarize_fn=lambda rows: {"num_envs": len(rows)},
    ), "INJECTED_ACTOR_FAILURE")
    # Charge happens at the start of the control step, so the failed step is still billed.
    assert acc2.env_steps_eval == 8
    state2 = json.loads((out2 / "physx_eval_run_state.json").read_text())
    assert state2["env_steps_eval"] == 8
    assert RL.get_ledger_snapshot(ledger2)["evaluation"]["env_steps_eval"] == 8
    acc2.finalize(status="FAIL", error="INJECTED_ACTOR_FAILURE", cleanup={"cleanup_ok": True, "errors": []})

    # E3 loop enforces script soft deadline before a new control step (no GPU needed).
    out3 = tmp / "e3_stage_wall"
    out3.mkdir(parents=True, exist_ok=True)
    ledger3 = tmp / "e3_stage_wall_ledger.json"
    acc3 = RL.EvalRunAccounting(
        role="eval_physx_26sc_holds", out_dir=out3, ledger_path=ledger3, contract=CONTRACT,
        planned_steps=20, max_eval_wall_s=180.0, cleanup_reserve_s=12.0,
        state_filename="physx_eval_run_state.json",
    )
    acc3.begin()
    expired = RL.EvalWallBudget(start_monotonic=time.monotonic() - 200.0, max_wall_s=180.0, cleanup_reserve_s=12.0)
    expect_raises(RL.EvalWallBudgetExceeded, lambda: E3._run_26sc(
        env.handles, _FakeActor(), scenarios, out3, 101, None,
        budget=expired, accounting=acc3, max_steps=1,
        evaluate_fn=lambda traj, sc, **kw: {"dummy": True},
        summarize_fn=lambda rows: {"num_envs": len(rows)},
    ), "EVAL_WALL_SOFT_DEADLINE_REACHED")
    assert acc3.env_steps_eval == 0
    acc3.finalize(status="INTERRUPTED_WALL_BUDGET", error="soft deadline")
    print("PASS R1 incremental per-step charging survives actor exception and soft-deadline block in E3 stage")


def test_training_ledger_resume_and_hard_stop(tmp: Path) -> None:
    out = tmp / "run_dir"
    out.mkdir()
    ledger = tmp / "train_ledger.json"
    fresh = RL.begin_training_launch(
        ledger_path=ledger, contract=CONTRACT, out_dir=out, start_iter=0, planned_end_iter=1800,
        watchdog_wall_s=720.0, cfg_sha256=CFG_SHA, contract_sha256=CONTRACT_SHA, stage=STAGE,
    )
    assert fresh["launch_id"]
    snap = RL.get_ledger_snapshot(ledger)
    assert snap["training"]["gpu_launches"] == 1 and snap["evaluation"]["gpu_launches"] == 0
    assert snap["training"]["lineage"]["stage"] == STAGE and snap["training"]["lineage"]["seed"] == 101
    RL.update_training_progress(ledger, fresh["launch_id"], iteration=400, wall_s=200.0, iter_duration_s=0.5)
    ckpt = tmp / "ckpt_iter_000400.pt"
    torch.save({
        "schema": "d1-sm-native-5d-m3e2-ckpt-v2", "iteration": 400, "seed": 101,
        "config_file_sha256": CFG_SHA, "contract_file_sha256": CONTRACT_SHA,
    }, ckpt)
    ckpt_sha = sha(ckpt)
    RL.record_training_checkpoint(
        ledger, fresh["launch_id"], checkpoint_path=ckpt, sha256=ckpt_sha, iteration=400,
        config_sha256=CFG_SHA, contract_sha256=CONTRACT_SHA,
    )
    # Hard stop: active launch is left unfinalized. Next resume reconciles conservatively.
    resumed = RL.begin_training_launch(
        ledger_path=ledger, contract=CONTRACT, out_dir=out, start_iter=400, planned_end_iter=1800,
        watchdog_wall_s=750.0, cfg_sha256=CFG_SHA, contract_sha256=CONTRACT_SHA, stage=STAGE,
        resume_checkpoint={"sha256": ckpt_sha, "iteration": 400, "config_sha256": CFG_SHA,
                           "contract_sha256": CONTRACT_SHA, "run_dir": str(out.resolve())},
        resume_file_sha256=ckpt_sha, allowed_contract_shas=[CONTRACT_SHA],
    )
    snap = RL.get_ledger_snapshot(ledger)
    tr = snap["training"]
    assert tr["gpu_launches"] == 2
    # Conservative reconciliation: last_iter 400 -> bill iterations 1..401 = 401 iters.
    assert tr["env_steps_train"] == 401 * 1024
    assert tr["wm_updates"] == (401 - 15) * 2
    assert tr["critic_mb_steps"] == (401 - 15) * 40
    assert abs(tr["outer_wall_s"] - 201.0) < 1e-6
    assert any(e["kind"] == "training_hard_stop_conservative_reconciliation" for e in snap["reconciliation_events"])
    assert tr["launches"][-1]["status"] == "ABORTED_RECONCILED_CONSERVATIVE"
    assert RL.get_resume_binding(ledger)["sha256"] == ckpt_sha
    RL.finalize_training_launch(
        ledger, resumed["launch_id"], status="FAIL", env_steps_delta=0, wm_updates_delta=0,
        actor_updates_delta=0, critic_mb_steps_delta=0, wall_delta_s=1.0, error="test_stop",
    )
    assert RL.get_ledger_snapshot(ledger)["training"]["active"] is None

    # Wrong checkpoint SHA and wrong out-dir are rejected by strict lineage binding.
    expect_raises(RL.BudgetCapExceeded, lambda: RL.begin_training_launch(
        ledger_path=ledger, contract=CONTRACT, out_dir=out, start_iter=400, planned_end_iter=1800,
        watchdog_wall_s=750.0, cfg_sha256=CFG_SHA, contract_sha256=CONTRACT_SHA, stage=STAGE,
        resume_checkpoint={"sha256": "0" * 64, "iteration": 400, "config_sha256": CFG_SHA,
                           "contract_sha256": CONTRACT_SHA, "run_dir": str(out.resolve())},
        resume_file_sha256="0" * 64, allowed_contract_shas=[CONTRACT_SHA],
    ), "RESUME_CHECKPOINT_SHA_MISMATCH")
    other_out = tmp / "other_run_dir"
    other_out.mkdir()
    expect_raises(RL.BudgetCapExceeded, lambda: RL.begin_training_launch(
        ledger_path=ledger, contract=CONTRACT, out_dir=other_out, start_iter=400, planned_end_iter=1800,
        watchdog_wall_s=750.0, cfg_sha256=CFG_SHA, contract_sha256=CONTRACT_SHA, stage=STAGE,
        resume_checkpoint={"sha256": ckpt_sha, "iteration": 400, "config_sha256": CFG_SHA,
                           "contract_sha256": CONTRACT_SHA, "run_dir": str(out.resolve())},
        resume_file_sha256=ckpt_sha, allowed_contract_shas=[CONTRACT_SHA],
    ), "RESUME_OUT_DIR_MISMATCH")
    # Fresh start on a new ledger: conservative finalize fallback also bills consumed steps.
    ledger2 = tmp / "train_ledger2.json"
    fresh2 = RL.begin_training_launch(
        ledger_path=ledger2, contract=CONTRACT, out_dir=tmp / "run_dir2", start_iter=0, planned_end_iter=1800,
        watchdog_wall_s=100.0, cfg_sha256=CFG_SHA, contract_sha256=CONTRACT_SHA, stage=STAGE,
    )
    RL.update_training_progress(ledger2, fresh2["launch_id"], iteration=10, wall_s=5.0, iter_duration_s=0.2)
    fin = RL.finalize_training_launch(ledger2, fresh2["launch_id"], status="FAIL", env_steps_delta=None, wall_delta_s=None)
    assert fin["deltas"]["env_steps_train"] == 11 * 1024
    assert RL.get_ledger_snapshot(ledger2)["training"]["env_steps_train"] == 11 * 1024
    print("PASS R4 training ledger binding, checkpoint SHA binding, conservative hard-stop reconciliation")


def test_public_launcher_resume_binding(tmp: Path) -> None:
    from scripts.d1_loco.sm_native_5d_m3e import run_m3e3_comfix_wmv1_graph_launch as LAUNCH
    from scripts.d1_loco.sm_native_5d_m3e.launch_m3e3 import m3e3_launch_entry

    def make_args(out_dir: Path, ledger: Path, resume: Path | None = None):
        return SimpleNamespace(
            out_dir=out_dir, budget_ledger=ledger, resume=resume, prior_ledger=None, seed=101,
            max_train_wall_s=720.0, watchdog_wall_s=750.0, grace_exit_margin_s=25.0,
            contract=TRAINING_ROOT / "configs/d1_loco/sm_native_5d_m3e/m3e3_comfix_wmv1_contract.json",
        )

    ledger = tmp / "launcher_ledger.json"
    out = tmp / "launcher_run"
    out.mkdir()
    with m3e3_launch_entry(min_steady_replays=2, max_consec_cooldowns=6, seed=101):
        meta = LAUNCH._prepare_live_launch(make_args(out, ledger), CONTRACT)
        assert meta["start_iter"] == 0
        ckpt = out / "checkpoints" / "ckpt_iter_000100.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "schema": "d1-sm-native-5d-m3e2-ckpt-v2", "iteration": 100, "seed": 101,
            "config_file_sha256": CFG_SHA, "contract_file_sha256": CONTRACT_SHA,
        }, ckpt)
        ck_sha = sha(ckpt)
        RL.record_training_checkpoint(
            ledger, meta["launch_id"], checkpoint_path=ckpt, sha256=ck_sha,
            iteration=100, config_sha256=CFG_SHA, contract_sha256=CONTRACT_SHA,
        )
        (out / "campaign_ledger.json").write_text(json.dumps({
            "m3e2_run": {"gpu_launches": 1, "outer_wall_s": 10.0, "real_env_steps_train": 102400,
                         "wm_updates": 170, "actor_updates": 170, "critic_mb_steps": 3400}
        }))
        LAUNCH._finalize_live_training(meta, status="PARTIAL", rc=0, wall_s=10.0, error=None)
        meta2 = LAUNCH._prepare_live_launch(make_args(out, ledger, resume=ckpt), CONTRACT)
        assert meta2["start_iter"] == 100
        LAUNCH._finalize_live_training(meta2, status="PARTIAL", rc=0, wall_s=1.0, error=None)
        # Wrong checkpoint SHA in the same out-dir must be rejected.
        bad_ckpt = out / "checkpoints" / "ckpt_copy_tampered.pt"
        torch.save({
            "schema": "d1-sm-native-5d-m3e2-ckpt-v2", "iteration": 100, "seed": 101,
            "config_file_sha256": CFG_SHA, "contract_file_sha256": CONTRACT_SHA, "tampered": 1,
        }, bad_ckpt)
        expect_raises(PermissionError, lambda: LAUNCH._prepare_live_launch(
            make_args(out, ledger, resume=bad_ckpt), CONTRACT), "RESUME_CHECKPOINT_LEDGER_SHA_MISMATCH")

        # Resume too close to iteration 1800 (<7 iterations remaining) is rejected.
        ledger_near = tmp / "launcher_ledger_near.json"
        out_near = tmp / "launcher_run_near"
        out_near.mkdir()
        meta_near = LAUNCH._prepare_live_launch(make_args(out_near, ledger_near), CONTRACT)
        ckpt_near = out_near / "checkpoints" / "ckpt_iter_001795.pt"
        ckpt_near.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "schema": "d1-sm-native-5d-m3e2-ckpt-v2", "iteration": 1795, "seed": 101,
            "config_file_sha256": CFG_SHA, "contract_file_sha256": CONTRACT_SHA,
        }, ckpt_near)
        RL.record_training_checkpoint(
            ledger_near, meta_near["launch_id"], checkpoint_path=ckpt_near, sha256=sha(ckpt_near),
            iteration=1795, config_sha256=CFG_SHA, contract_sha256=CONTRACT_SHA,
        )
        (out_near / "campaign_ledger.json").write_text(json.dumps({"m3e2_run": {}}))
        LAUNCH._finalize_live_training(meta_near, status="PARTIAL", rc=0, wall_s=1.0, error=None)
        expect_raises(PermissionError, lambda: LAUNCH._prepare_live_launch(
            make_args(out_near, ledger_near, resume=ckpt_near), CONTRACT),
            "INSUFFICIENT_ITERS_FOR_RESUME_GRAPH_VERIFICATION")
    print("PASS R4/R5 public launcher resume SHA/lineage binding and remaining-iteration guard")


def test_resume_graph_gate_helper() -> None:
    class FakeCu:
        def __init__(self, captured: bool, count: int | None):
            self._captured = captured
            self._count = count
            if count is not None:
                self.steady_replay_count = count

        def diagnostics(self):
            return {"captured": self._captured}

    ready, timing = TRAIN.resume_graph_gate_ready(FakeCu(False, 2), FakeCu(True, 2), 2)
    assert not ready and not timing["wm_captured"] and timing["pol_captured"]
    ready, timing = TRAIN.resume_graph_gate_ready(FakeCu(True, 1), FakeCu(True, 2), 2)
    assert not ready and timing["wm_steady_replay_count"] == 1
    ready, timing = TRAIN.resume_graph_gate_ready(FakeCu(True, 2), FakeCu(True, 2), 2)
    assert ready and timing["steady_replay_tracker_available"]
    ready, timing = TRAIN.resume_graph_gate_ready(FakeCu(True, None), FakeCu(True, 2), 2)
    assert not ready and not timing["steady_replay_tracker_available"]
    assert TRAIN.RESUME_MIN_REMAINING_ITERS == 7
    assert TRAIN.RESUME_GRAPH_VERIFY_MAX_ITERS == 12
    print("PASS R4 resume dual-CUDA-Graph capture + 2 consecutive steady replay readiness gate")


def test_provenance_modes(tmp: Path) -> None:
    public_actor = EC.DEFAULT_DEPLOY_ACTOR
    prov_pub = EC.verify_actor_file(public_actor)
    assert prov_pub["kind"] == "PUBLIC_REFERENCE_FROZEN_V1_0_0"
    assert prov_pub["is_public_reference"] and prov_pub["reference_metrics_applicable"]
    assert not prov_pub["is_retrained"]
    expect_raises(ValueError, lambda: EC.verify_actor_file(public_actor, expected_sha="0" * 64), "ACTOR_SHA_MISMATCH")
    expect_raises(ValueError, lambda: EC.load_verified_deploy_actor(public_actor, expected_sha=None), "ACTOR_TRUSTED_SHA_REQUIRED")

    # Retrained actor: modify one deploy payload tensor so its SHA differs from the public reference.
    payload = torch.load(public_actor, map_location="cpu", weights_only=False)
    key = next(k for k, v in payload["state_dict"].items() if getattr(v, "is_floating_point", lambda: False)() and v.numel() > 0)
    payload["state_dict"][key] = payload["state_dict"][key].clone()
    payload["state_dict"][key].view(-1)[0] += 1e-6
    retrained_actor = tmp / "retrained_actor.pt"
    torch.save(payload, retrained_actor)
    retrained_sha = sha(retrained_actor)
    assert retrained_sha != EC.PUBLIC_ACTOR_SHA
    expect_raises(ValueError, lambda: EC.verify_actor_file(retrained_actor), "ACTOR_PROVENANCE_UNBOUND")

    fake_ckpt = tmp / "final_ckpt_trusted.pt"
    torch.save({
        "schema": "d1-sm-native-5d-m3e2-ckpt-v2", "iteration": 1800, "seed": 101,
        "config_file_sha256": CFG_SHA, "contract_file_sha256": CONTRACT_SHA,
    }, fake_ckpt)
    ckpt_sha = sha(fake_ckpt)
    summary_p = tmp / "summary.json"
    summary = {
        "schema": "d1-m3e2-train-summary-v1", "status": "COMPLETE", "last_iter": 1800,
        "seed": 101, "stage": STAGE, "init_mode": "random_scratch",
        "config_sha256": CFG_SHA, "contract_sha256": CONTRACT_SHA,
        "actor_deploy_sha256": retrained_sha, "checkpoint_sha256": ckpt_sha,
        "checkpoint_path": str(fake_ckpt),
    }
    summary_p.write_text(json.dumps(summary, indent=2) + "\n")
    prov_rt = EC.verify_actor_file(
        retrained_actor, train_summary=summary_p, expected_contract_sha=CONTRACT_SHA, checkpoint=fake_ckpt,
    )
    assert prov_rt["kind"] == "RETRAINED_COMPLETE_SUMMARY_BOUND"
    assert prov_rt["is_retrained"] and not prov_rt["reference_metrics_applicable"]
    assert prov_rt["match_public_reference_actor"] is False
    assert prov_rt["train_summary_binding"]["checkpoint_sha256"] == ckpt_sha
    expect_raises(ValueError, lambda: EC.verify_actor_file(
        public_actor, train_summary=summary_p, expected_contract_sha=CONTRACT_SHA, checkpoint=fake_ckpt,
    ), "TRAIN_SUMMARY_ACTOR_SHA_MISMATCH")

    # Checkpoint provenance: unbound rejected BEFORE torch.load (even invalid pickle bytes),
    # and retrained bound accepted after SHA checks.
    junk_ckpt = tmp / "untrusted_junk.pt"
    junk_ckpt.write_bytes(b"not a torch checkpoint; must be rejected by SHA before loading")
    expect_raises(ValueError, lambda: EC.verify_trusted_checkpoint(junk_ckpt), "CHECKPOINT_PROVENANCE_UNBOUND")
    expect_raises(ValueError, lambda: EC.verify_trusted_checkpoint(fake_ckpt), "CHECKPOINT_PROVENANCE_UNBOUND")
    prov_ck = EC.verify_trusted_checkpoint(
        fake_ckpt, train_summary=summary_p, expected_cfg_sha=CFG_SHA, expected_contract_sha=CONTRACT_SHA,
    )
    assert prov_ck["kind"] == "RETRAINED_COMPLETE_SUMMARY_BOUND" and prov_ck["iteration"] == 1800
    # Non-COMPLETE summary rejected.
    bad_summary = dict(summary); bad_summary["status"] = "PARTIAL"
    bad_summary_p = tmp / "summary_partial.json"
    bad_summary_p.write_text(json.dumps(bad_summary))
    expect_raises(ValueError, lambda: EC.verify_actor_file(
        retrained_actor, train_summary=bad_summary_p, checkpoint=fake_ckpt,
    ), "TRAIN_SUMMARY_NOT_COMPLETE")
    # Tampered checkpoint hash rejected.
    bad_summary2 = dict(summary); bad_summary2["checkpoint_sha256"] = "f" * 64
    bad_summary2_p = tmp / "summary_bad_ckpt.json"
    bad_summary2_p.write_text(json.dumps(bad_summary2))
    expect_raises(ValueError, lambda: EC.verify_trusted_checkpoint(
        fake_ckpt, train_summary=bad_summary2_p, expected_contract_sha=CONTRACT_SHA,
    ), "TRAIN_SUMMARY_CHECKPOINT_SHA_MISMATCH")

    # E2 endpoint in retrained mode: preflight accepts modified actor bound to summary+checkpoint,
    # while public-reference mode rejects the same unbound actor.
    base_cmd = [sys.executable, "-B", str(TRAINING_ROOT / "scripts/d1_loco/sm_native_5d_m3e/eval_mjlab_holds.py")]
    out_rt = tmp / "e2_rt_out"
    proc = subprocess.run(
        base_cmd + ["--actor-deploy", str(retrained_actor), "--train-summary", str(summary_p),
                    "--checkpoint", str(fake_ckpt), "--dry-run-preflight", "--out-dir", str(out_rt)],
        cwd=str(REPO_ROOT), env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, text=True, capture_output=True, timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    pf = json.loads(proc.stdout)
    assert pf["provenance"]["kind"] == "RETRAINED_COMPLETE_SUMMARY_BOUND"
    assert pf["reference_metrics_applicable"] is False
    proc_bad = subprocess.run(
        base_cmd + ["--actor-deploy", str(retrained_actor), "--dry-run-preflight", "--out-dir", str(tmp / "e2_bad_out")],
        cwd=str(REPO_ROOT), env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, text=True, capture_output=True, timeout=180,
    )
    assert proc_bad.returncode == 3 and "PROVENANCE_BLOCKED" in proc_bad.stderr
    print("PASS R5 provenance: frozen reference vs retrained summary/checkpoint-bound actor and checkpoint")


def main() -> int:
    assert not torch.cuda.is_initialized()
    with tempfile.TemporaryDirectory(prefix="m3e3_remediation_cpu_") as td:
        tmp = Path(td)
        test_wall_budget()
        test_eval_ledger_cumulative_and_caps(tmp)
        test_eval_failure_accumulates_and_blocks(tmp)
        test_e3_phase_status_accounting_and_cleanup(tmp)
        test_e3_stage_runner_incremental_charge(tmp)
        test_training_ledger_resume_and_hard_stop(tmp)
        test_public_launcher_resume_binding(tmp)
        test_resume_graph_gate_helper()
        test_provenance_modes(tmp)
    assert not torch.cuda.is_initialized()
    print("ALL SUPERVISOR REMEDIATION CPU TESTS PASS (0 GPU)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
