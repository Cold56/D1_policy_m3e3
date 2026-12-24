#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 D1 Policy M3E-3 contributors
"""CPU-only regression for the standalone v1.1.0 training/evaluation closure.

Requires the training environment from `environment/requirements-train.txt` (torch, numpy,
tensordict, mjlab). Runs with CUDA hidden and asserts no CUDA initialization:
  CUDA_VISIBLE_DEVICES="" /path/to/.venv-train/bin/python tests/test_training_cpu_regression.py

Covers: training preflight, CPU mock joint training + gate + checkpoint/RNG resume, fail-closed
gate fault injection, rolling-checkpoint pruning, wall-margin helper, evaluation protocol helpers,
and CPU preflights of E1/E2/E3. No GPU, no real physics simulation, no training updates on real
data are performed.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_ROOT = REPO_ROOT / "training"
TRAIN_ENTRY = TRAINING_ROOT / "scripts/d1_loco/sm_native_5d_m3e/run_m3e3_comfix_wmv1_graph_launch.py"
EVAL_E1 = TRAINING_ROOT / "scripts/d1_loco/sm_native_5d_m3e/eval_builtin_diag.py"
EVAL_E2 = TRAINING_ROOT / "scripts/d1_loco/sm_native_5d_m3e/eval_mjlab_holds.py"
EVAL_E3 = TRAINING_ROOT / "scripts/d1_loco/sm_native_5d_m3e/eval_physx.py"
CONFIG_SHA = "05e98a2c3801ba9aedc5f17ff58ce3dce1ddeffb641cef7cf5c5fc34703dce9d"
ACTOR_SHA = "cf28b56adeb8a78330e4967d961ed61735c8f5d70209eab9778ecd95c8bac12a"

for _p in (str(TRAINING_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch  # noqa: E402

assert not torch.cuda.is_initialized(), "CUDA must stay uninitialized for CPU regression"


def run_json(args: list[str], env_extra: dict[str, str] | None = None, expect_rc: int = 0) -> tuple[subprocess.CompletedProcess[str], dict | None]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [sys.executable, "-B", *args],
        cwd=str(REPO_ROOT), env=env, text=True, capture_output=True, timeout=240,
    )
    if proc.returncode != expect_rc:
        raise AssertionError(
            f"command failed rc={proc.returncode} expected={expect_rc}: {args}\nSTDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-3000:]}"
        )
    payload = None
    if expect_rc == 0:
        payload = json.loads(proc.stdout)
    return proc, payload


def main() -> int:
    print("[test] CPU environment:", sys.version.split()[0], "torch", torch.__version__)
    assert not torch.cuda.is_initialized()

    # 1. Training CPU preflight
    _p, pf = run_json([str(TRAIN_ENTRY), "--dry-run-preflight"])
    assert pf is not None
    assert pf["status"] == "CPU_PREFLIGHT_PASS", pf.get("status")
    assert pf["cuda_initialized"] is False
    assert pf["config_sha256"] == CONFIG_SHA
    assert pf["manifest_check"]["verified"].split("/")[0] == pf["manifest_check"]["verified"].split("/")[1]
    assert pf["wmv1_verification"]["wmv1_add_vb_wb_loss"] is True
    assert pf["wmv1_verification"]["base_total_width"] == 44.0
    assert pf["wmv1_verification"]["w_vb"] == 44.444444
    assert pf["wmv1_verification"]["w_wb"] == 16.0
    assert pf["comfix_verification"]["dynamics_class"] == "GraphDynamicsCOMFix"
    assert pf["comfix_verification"]["nominal_com_offset_exact_zero"] is True
    assert pf["pre_long_training_gate"]["required_pass_before_iter"] == 22
    assert pf["training_spec"]["seed"] == 101
    assert pf["training_spec"]["max_iterations"] == 1800
    print("PASS training CPU preflight (frozen hashes, WM-V1, COMFix, manifest)")

    with tempfile.TemporaryDirectory(prefix="m3e3_cpu_reg_") as td:
        tmp = Path(td)
        mock_dir = tmp / "mock"
        # 2. CPU mock joint training
        _p, mock = run_json([str(TRAIN_ENTRY), "--cpu-mock-train", "--out-dir", str(mock_dir)])
        assert mock is not None
        assert mock["status"] == "PASS"
        assert mock["mode"] == "CPU_MOCK_TRAIN_NOT_REAL_PHYSICS"
        assert mock["cuda_initialized"] is False
        assert mock["pre_long_training_gate_passed"] is True
        assert mock["rng_exact_parity_after_resume"] is True
        assert mock["sparse_telemetry_active_iters"] == [12, 13]
        assert mock["sparse_hook_calls_outside"] == 0
        assert mock["sparse_bundles_written"] == 1
        assert mock["eng_fix_resume"]["all_optimizers_restored"] is True
        assert mock["eng_fix_resume"]["rng_state_restored"] is True
        assert mock["eng_fix_resume"]["seam_marked_truncated"] is True
        assert abs(mock["eng_fix_resume"]["curriculum_lat_scrub_scale_restored"] - 0.5) < 1e-6
        assert mock["config_sha256"] == CONFIG_SHA
        assert (mock_dir / "ckpt_mock.pt").is_file()
        assert (mock_dir / "pre_long_training_gate.json").is_file()
        assert (mock_dir / "cpu_mock_train_summary.json").is_file()
        print("PASS CPU mock training (WM+actor/critic updates, gate, sparse hook, RNG/curriculum resume)")

        # 3. Fail-closed gate fault injection
        fault_dir = tmp / "mock_fault"
        proc, _ = run_json(
            [str(TRAIN_ENTRY), "--cpu-mock-train", "--inject-gate-fault", "--out-dir", str(fault_dir)],
            expect_rc=1,
        )
        failure = json.loads((fault_dir / "pre_long_training_gate_failure.json").read_text())
        assert failure["passed"] is False
        assert "PRE_LONG_TRAINING_GATE_FAILED" in proc.stderr
        assert torch.cuda.is_initialized() is False
        print("PASS gate fault injection fails closed and writes failure evidence")

        # 4. Rolling checkpoint pruning / wall-margin / evaluation protocol helpers
        for fname in ("ckpt_iter_000050.pt", "ckpt_iter_000100.pt", "ckpt_iter_000150.pt",
                      "ckpt_iter_000200.pt", "ckpt_iter_000450.pt", "ckpt_iter_001800.pt"):
            (mock_dir / "checkpoints").mkdir(exist_ok=True)
            (mock_dir / "checkpoints" / fname).write_bytes(b"x")
        import scripts.d1_loco.sm_native_5d_m3e  # noqa: F401 (installs vendored paths)
        from scripts.d1_loco.sm_native_5d_m3e.launch_m3e3 import compute_safe_train_wall_s, prune_rolling_checkpoints
        from scripts.d1_loco.sm_native_5d_m3e.eval_metrics import build_hold_schedules
        from scripts.d1_loco.sm_native_5d_m3e.eval_physx import build_26_scenarios, count_26_batches
        from scripts.d1_loco.pure_5d_p0.eval_matrix_5d import build_scenario_cmd_schedule

        removed = prune_rolling_checkpoints(mock_dir / "checkpoints", keep_rolling=2)
        assert sorted(removed) == ["ckpt_iter_000050.pt"], removed
        remaining = sorted(p.name for p in (mock_dir / "checkpoints").iterdir())
        assert remaining == [
            "ckpt_iter_000100.pt", "ckpt_iter_000150.pt", "ckpt_iter_000200.pt",
            "ckpt_iter_000450.pt", "ckpt_iter_001800.pt",
        ], remaining
        assert compute_safe_train_wall_s(requested_train_wall_s=720.0, watchdog_wall_s=750.0, grace_exit_margin_s=25.0) == 720.0
        try:
            compute_safe_train_wall_s(requested_train_wall_s=720.0, watchdog_wall_s=750.0, grace_exit_margin_s=19.0)
            raise AssertionError("grace margin <20 s must fail")
        except ValueError:
            pass
        holds = build_hold_schedules(3100)
        assert [h["name"] for h in holds] == ["stand", "height_lo", "height_hi", "pitch_pos_10deg", "pitch_neg_10deg"]
        assert all(h["cmd_sched"].shape == (3100, 5) for h in holds)
        scenarios = build_26_scenarios()
        assert len(scenarios) == 26 and count_26_batches(scenarios) == 14
        p10 = [s for s in scenarios if "10deg" in s["case_id"]]
        assert len(p10) == 4
        for sc in p10:
            sch, _ = build_scenario_cmd_schedule(sc, t_len=250, dt=0.02)
            assert abs(abs(sch[-1, 4]) - 0.174533) < 1e-4
        print("PASS rolling-checkpoint pruning, wall-margin guard, and evaluation protocol helpers")

        # 5. E1 preflight using a miniature 1800-iteration checkpoint saved by CPU mock
        ck = torch.load(mock_dir / "ckpt_mock.pt", map_location="cpu", weights_only=False)
        ck["iteration"] = 1800
        mini = tmp / "ckpt_1800_mini.pt"
        torch.save(ck, mini)
        mini_sha = hashlib.sha256(mini.read_bytes()).hexdigest()
        contract_sha = hashlib.sha256(
            (TRAINING_ROOT / "configs/d1_loco/sm_native_5d_m3e/m3e3_comfix_wmv1_contract.json").read_bytes()
        ).hexdigest()
        summary_mock = tmp / "train_summary_mock.json"
        summary_mock.write_text(json.dumps({
            "schema": "d1-m3e2-train-summary-v1",
            "status": "COMPLETE",
            "last_iter": 1800,
            "seed": 101,
            "stage": "M3E3_DYNAMIMIC_COMFIX_WMV1_1800",
            "init_mode": "random_scratch",
            "config_sha256": CONFIG_SHA,
            "contract_sha256": contract_sha,
            "actor_deploy_sha256": ACTOR_SHA,
            "checkpoint_sha256": mini_sha,
            "checkpoint_path": str(mini),
        }, indent=2) + "\n")
        _p, e1 = run_json([
            str(EVAL_E1), "--checkpoint", str(mini), "--train-summary", str(summary_mock),
            "--dry-run-preflight", "--out-dir", str(tmp / "e1"),
        ])
        assert e1 is not None
        assert e1["status"] == "CPU_PREFLIGHT_PASS" and e1["cuda_initialized"] is False
        assert e1["strict_state_dict_loaded"] is True
        assert e1["dynamics_class"] == "GraphDynamicsCOMFix"
        assert e1["nominal_com_offset_exact_zero"] is True
        assert e1["planned_env_steps"] == 119232
        assert e1["checkpoint_iteration"] == 1800
        assert e1["provenance"]["kind"] == "RETRAINED_COMPLETE_SUMMARY_BOUND"
        assert e1["reference_metrics_applicable"] is False
        assert e1["wall_budget"]["script_soft_deadline_elapsed_s"] == 170.0
        print("PASS E1 built-in diagnostics CPU preflight (strict checkpoint load, GraphDynamicsCOMFix, bound retrained provenance)")

        # 6. E2 + E3 preflights
        _p, e2 = run_json([str(EVAL_E2), "--dry-run-preflight", "--out-dir", str(tmp / "e2")])
        assert e2 is not None and e2["status"] == "CPU_PREFLIGHT_PASS"
        assert e2["cuda_initialized"] is False and e2["actor_sha256"] == ACTOR_SHA
        assert e2["planned_env_steps"] == 15500 and e2["planned_substeps"] == 62000
        assert len(e2["hold_scenarios"]) == 5
        assert e2["provenance"]["kind"] == "PUBLIC_REFERENCE_FROZEN_V1_0_0"
        assert e2["reference_metrics_applicable"] is True
        assert e2["wall_budget"]["script_soft_deadline_elapsed_s"] == 140.0
        _p, e3 = run_json([str(EVAL_E3), "--dry-run-preflight", "--out-dir", str(tmp / "e3")])
        assert e3 is not None and e3["status"] == "CPU_PREFLIGHT_PASS"
        assert e3["cuda_initialized"] is False and e3["actor_sha256"] == ACTOR_SHA
        assert e3["num_scenarios"] == 26 and e3["num_batches"] == 14
        assert e3["planned_26sc_total_env_steps"] == 28000
        assert e3["planned_hold_total_env_steps"] == 24800
        assert e3["planned_total_env_steps"] == 52800
        assert e3["control_mode"] == "BASE_PURE_POLICY_ONLY"
        assert e3["provenance"]["kind"] == "PUBLIC_REFERENCE_FROZEN_V1_0_0"
        assert e3["reference_metrics_applicable"] is True
        assert e3["wall_budget"]["script_soft_deadline_elapsed_s"] == 168.0
        # Invalid wall budgets fail closed in CPU preflight without touching GPU.
        for script in (EVAL_E1, EVAL_E2, EVAL_E3):
            extra = ["--checkpoint", str(mini), "--train-summary", str(summary_mock)] if script == EVAL_E1 else []
            proc, _ = run_json(
                [str(script), *extra, "--dry-run-preflight", "--max-eval-wall-s", "5", "--out-dir", str(tmp / ("bad_" + script.stem))],
                expect_rc=2,
            )
            assert "INVALID_WALL_BUDGET" in proc.stderr
        print("PASS E2/E3 CPU preflights (protocol budget + provenance + invalid wall budget, 0 GPU)")

    proc, _ = run_json(
        [str(TRAIN_ENTRY), "--live-gpu", "--run-post-train-diagnostics",
         "--out-dir", str(Path(tempfile.gettempdir()) / "m3e3_should_not_exist")],
        expect_rc=2,
    )
    assert "unrecognized arguments" in proc.stderr
    print("PASS training entry point has no duplicate in-process E1 diagnostics flag")
    assert not torch.cuda.is_initialized()
    print("ALL TRAINING CPU REGRESSION TESTS PASS (0 GPU, 0 real physics)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
