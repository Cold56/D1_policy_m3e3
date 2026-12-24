#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 D1 Policy M3E-3 contributors
"""CPU-only inference, interface, normalization, command-controller parity tests.

Run with either supported PyTorch environment (no GPU, no simulator):
  PYTHONPATH=src python tests/test_cpu_parity.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from d1_policy_m3e3 import __version__  # noqa: E402
from d1_policy_m3e3.commands import (  # noqa: E402
    CommandController,
    CommandLimits,
    TelemetryTracker,
    build_probe_obs59,
    pitch_gate_scalar,
    quat_wxyz_to_ypr_rad,
    wheel_tilt_deg_from_quat_wxyz,
)
from d1_policy_m3e3.config import (  # noqa: E402
    DEFAULT_ACTOR_PATH,
    DEFAULT_CFG_PATH,
    load_verified_config,
    validate_config,
    verify_frozen_assets,
)
from d1_policy_m3e3.frozen_assets import ACTOR_DEPLOY_SHA256, CFG_SHA256  # noqa: E402
from d1_policy_m3e3.interface import (  # noqa: E402
    DECIMATION,
    PROPRIO_54_WHEEL_POS_ZERO_INDICES,
    SIM_DT,
    SM_LEG_ACTION_ORDER,
    SM_WHEEL_ACTION_ORDER,
    STEP_DT,
    W0_ACTION_OFFSET_SM,
    W0_ACTION_SCALE_SM,
    W0_DEFAULT_Q_ISAAC,
    W0_ISAAC_JOINT_ORDER,
    W0_ISAAC_WHEEL_INDICES,
    W0_LEG_POS_CLIP,
    Native5DDeployContract,
    build_proprio_54,
    isaac_obs59_to_sm_proprio_cmd,
    map_isaac_to_sm_16,
    map_sm_to_isaac_16,
    sm_raw_action_limits_16,
    sm_proprio_cmd_to_isaac_obs59,
    w0_actuator_torques_isaac,
    w0_wheel_torque_sm,
)
from d1_policy_m3e3.policy import StandaloneNative5DActor, load_actor_from_file  # noqa: E402


def approx(a: float, b: float, tol: float = 1e-6) -> None:
    if abs(float(a) - float(b)) > tol:
        raise AssertionError(f"expected {b} but got {a} (tol={tol})")


def main() -> int:
    print(f"[test] package version {__version__}")
    # 1. Frozen assets and config
    verified = verify_frozen_assets()
    assert len(verified) == 25, len(verified)
    cfg, cfg_sha = load_verified_config()
    assert cfg_sha == CFG_SHA256 == verified[str(DEFAULT_CFG_PATH.relative_to(REPO_ROOT))]["sha256"]
    validate_config(cfg)
    assert cfg["wm"]["wmv1_add_vb_wb_loss"] is True
    assert cfg["baseline_id"] == "DynaMimic-D1 COMFix+WM-V1"
    assert cfg["commands"]["target_pitch"] == [-0.21, 0.21]
    assert cfg["commands"]["target_height"] == [0.28, 0.45]
    assert cfg["time_scales"]["physics_hz"] == 200
    assert cfg["time_scales"]["control_hz"] == 50
    print("PASS frozen assets/config hashes (25 files)")

    # 2. Timing / contract constants
    approx(STEP_DT, 0.02)
    approx(SIM_DT, 0.005)
    assert DECIMATION == 4
    assert len(W0_ISAAC_JOINT_ORDER) == 16
    assert len(SM_LEG_ACTION_ORDER) == 12 and len(SM_WHEEL_ACTION_ORDER) == 4
    assert len(W0_ISAAC_JOINT_ORDER) == 16
    assert tuple(W0_DEFAULT_Q_ISAAC) == (0.0, 0.8, -1.5, 0.0) * 4
    assert PROPRIO_54_WHEEL_POS_ZERO_INDICES == (9, 13, 17, 21)
    Native5DDeployContract().validate()
    print("PASS timing/default-pose/interface contract")

    # 3. Actor load, schema, golden parity
    actor, actor_sha = load_actor_from_file(
        DEFAULT_ACTOR_PATH, expected_sha256=ACTOR_DEPLOY_SHA256, device="cpu"
    )
    assert isinstance(actor, StandaloneNative5DActor)
    assert actor_sha == ACTOR_DEPLOY_SHA256
    assert (actor.obs_dim, actor.cmd_dim, actor.action_dim, actor.history_length) == (54, 5, 16, 1)
    assert actor.hidden_dims == [2048, 1024, 512, 256] and actor.latent_dim == 32
    golden = json.loads((REPO_ROOT / "tests" / "golden_actor_parity.json").read_text())
    assert golden["actor_sha256"] == actor_sha and golden["cfg_sha256"] == cfg_sha
    max_diff = 0.0
    for case in golden["cases"]:
        obs = torch.tensor([case["obs59"]], dtype=torch.float32)
        expected = torch.tensor([case["expected_action_isaac"]], dtype=torch.float32)
        with torch.no_grad():
            got = actor.act_inference(obs)
            got_direct = map_sm_to_isaac_16(
                actor.forward_sm(
                    isaac_obs59_to_sm_proprio_cmd(obs)[0].unsqueeze(1),
                    isaac_obs59_to_sm_proprio_cmd(obs)[1],
                ).clamp(actor._act_lo_sm, actor._act_hi_sm)
            )
        assert torch.isfinite(got).all()
        diff = float((got - expected).abs().max().item())
        direct_diff = float((got_direct - got).abs().max().item())
        max_diff = max(max_diff, diff, direct_diff)
        assert diff <= 1e-5, (case["name"], diff)
        assert direct_diff <= 1e-6, (case["name"], direct_diff)
        sm = map_isaac_to_sm_16(got)
        assert bool((sm >= actor._act_lo_sm - 1e-6).all()) and bool((sm <= actor._act_hi_sm + 1e-6).all())
    # changing masked wheel positions must not change the policy output
    base = torch.tensor([golden["cases"][0]["obs59"]], dtype=torch.float32)
    modified = base.clone()
    for idx in (9 + 3, 9 + 7, 9 + 11, 9 + 15):
        modified[0, idx] = 99.0
    with torch.no_grad():
        a0 = actor.act_inference(base)
        a1 = actor.act_inference(modified)
    assert float((a0 - a1).abs().max().item()) == 0.0
    print(f"PASS actor golden parity ({len(golden['cases'])} cases, max_diff={max_diff:.2e})")

    # 4. 59D <-> 54D+5D roundtrip and joint permutation invariants
    torch.manual_seed(11)
    proprio = torch.randn(5, 54)
    proprio[:, 2] = -1.0
    cmd = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.35, 0.0],
            [0.4, -0.3, 0.45, 0.40, 0.20],
            [-0.2, 0.15, -0.2, 0.30, -0.1],
            [0.1, 0.1, 0.05, 0.28, 0.0],
            [0.0, 0.0, 0.0, 0.45, 0.0],
        ],
        dtype=torch.float32,
    )
    obs59 = sm_proprio_cmd_to_isaac_obs59(proprio, cmd)
    p2, c2 = isaac_obs59_to_sm_proprio_cmd(obs59)
    expected_p = proprio.clone()
    for dim in PROPRIO_54_WHEEL_POS_ZERO_INDICES:
        expected_p[:, dim] = 0.0
    assert float((p2 - expected_p).abs().max().item()) <= 1e-6
    assert float((c2 - cmd).abs().max().item()) <= 1e-6
    x = torch.arange(16, dtype=torch.float32).unsqueeze(0)
    assert torch.equal(map_sm_to_isaac_16(map_isaac_to_sm_16(x)), x)
    # verify mapping puts wheels in expected slots
    x_sm = map_isaac_to_sm_16(x)
    assert [int(x_sm[0, i].item()) for i in (12, 13, 14, 15)] == list(W0_ISAAC_WHEEL_INDICES)
    # build_proprio_54 zeroes wheel positions and matches obs59 assembly
    g_b = torch.randn(3, 3); w_b = torch.randn(3, 3)
    qj = torch.randn(3, 16); vj = torch.randn(3, 16); la = torch.randn(3, 16); c3 = torch.randn(3, 5)
    p54 = build_proprio_54(g_b, w_b, qj, vj, la)
    assert bool((p54[:, [6 + i for i in W0_ISAAC_WHEEL_INDICES]] == 0.0).all())
    assert torch.equal(p54[:, 38:54], la)
    assert float((sm_proprio_cmd_to_isaac_obs59(p54, c3)[:, 41:57] - map_sm_to_isaac_16(la)).abs().max().item()) == 0.0
    print("PASS 59D<->54D+5D roundtrip and joint permutation")

    # 5. Action limits, actuator laws
    lo, hi = sm_raw_action_limits_16()
    assert lo.shape == hi.shape == (16,)
    for i, name in enumerate(SM_LEG_ACTION_ORDER):
        c_lo, c_hi = W0_LEG_POS_CLIP[name]
        exp_lo = (c_lo - W0_ACTION_OFFSET_SM[i]) / W0_ACTION_SCALE_SM[i]
        exp_hi = (c_hi - W0_ACTION_OFFSET_SM[i]) / W0_ACTION_SCALE_SM[i]
        approx(lo[i], min(exp_lo, exp_hi), 1e-6)
        approx(hi[i], max(exp_lo, exp_hi), 1e-6)
    assert [float(lo[i]) for i in range(12, 16)] == [-6.0] * 4
    assert [float(hi[i]) for i in range(12, 16)] == [6.0] * 4
    qj = torch.zeros(2, 16); vj = torch.zeros(2, 16)
    a_sm = torch.zeros(2, 16)
    tau_isaac = w0_actuator_torques_isaac(qj, vj, a_sm)
    for name, value in zip(W0_ISAAC_JOINT_ORDER, tau_isaac[0].tolist()):
        if name.endswith("_foot_joint"):
            approx(value, 0.0, 1e-6)
        elif name.endswith("_hip_joint"):
            approx(value, 100.0 * (0.0 - 0.0), 1e-6)  # default hip target 0
        elif name.endswith("_thigh_joint"):
            approx(value, 80.0 * (0.8 - 0.0), 1e-6)
        elif name.endswith("_calf_joint"):
            approx(value, -80.0, 1e-6)  # 80 * -1.5 clipped to -80
    # wheel torque law clip
    aw = torch.tensor([100.0, -100.0, 0.0, 1.0])
    dq = torch.tensor([0.0, 0.0, 0.0, 2.0])
    tw = w0_wheel_torque_sm(aw, dq)
    assert float(tw[0]) == 12.0 and float(tw[1]) == -12.0 and float(tw[2]) == 0.0
    approx(tw[3], min(12.0, max(-12.0, 2.5 * 1.0 - 0.5 * 2.0)), 1e-6)
    print("PASS action limits and W0 actuator laws")

    # 6. Command controller pure-BASE semantics
    limits = CommandLimits.from_cfg(cfg)
    ctrl = CommandController(limits)
    c0 = ctrl.step(STEP_DT)
    assert np.allclose(c0, [0.0, 0.0, 0.0, 0.35, 0.0], atol=1e-6)
    assert not hasattr(ctrl, "control_mode")  # pure BASE, no alternate mode state
    for tok in ("M", "V", "B"):
        ctrl.on_key_event(tok, True)
        ctrl.on_key_event(tok, False)
    assert np.allclose(ctrl.step(STEP_DT), c0, atol=1e-6)
    ctrl.on_key_event("W", True)
    ctrl.on_key_event("D", True)
    cmds = [ctrl.step(STEP_DT) for _ in range(40)]
    approx(cmds[-1][0], 0.4, 1e-5)
    approx(cmds[-1][1], -0.3, 1e-5)
    ctrl.on_focus_change(False)
    assert len(ctrl.keys_held) == 0
    after_focus = ctrl.step(STEP_DT)
    assert after_focus[0] <= 0.4 and after_focus[1] >= -0.3
    ctrl.on_focus_change(True)
    ctrl.on_key_event("W", True)
    ctrl.step(STEP_DT)
    ctrl.on_key_event("SPACE", True)
    z = ctrl.step(STEP_DT)
    assert z[0] == 0.0 and z[1] == 0.0 and z[2] == 0.0
    ctrl.on_key_event("W", False)
    # pitch gate: at h=0.30 no pitch allowed; raise height then pitch moves
    assert pitch_gate_scalar(0.30) == 0.0 and pitch_gate_scalar(0.40) == 1.0
    ctrl.on_key_event("H", True)
    for _ in range(100):
        ctrl.step(STEP_DT)
    ctrl.on_key_event("T", True)
    for _ in range(200):
        c = ctrl.step(STEP_DT)
    ctrl.on_key_event("T", False)
    assert c[3] <= 0.45 + 1e-6 and c[3] > 0.35
    feasible_lo, feasible_hi = limits.feasible_pitch_bounds(float(c[3]))
    assert feasible_lo <= c[4] <= feasible_hi
    ctrl.on_key_event("P", True)
    paused = ctrl.step(STEP_DT)
    assert np.allclose(paused, c, atol=1e-6)
    ctrl.on_key_event("P", False)
    ctrl.on_key_event("P", True)
    ctrl.on_key_event("P", False)
    ctrl.on_key_event("BACKSPACE", True)
    assert ctrl.consume_reset_request() is True
    assert ctrl.consume_reset_request() is False
    ctrl.on_key_event("ESCAPE", True)
    assert ctrl.exit_requested is True
    print("PASS command controller pure-BASE semantics")

    # 7. Telemetry / quaternion helpers
    tel = TelemetryTracker()
    tel.update_substep([100.0, 330.0, 100.0, 100.0], 0.0, sim_time_s=0.1)
    assert tel.gt320_event_count == 1 and tel.has_exceeded_320()
    tel.update_substep([100.0, 100.0, 100.0, 100.0], 0.0, sim_time_s=0.11)
    tel.update_step(cmd_5d=np.array([0, 0, 0, 0.35, 0]), actual_5d=np.zeros(5),
                    tilt_deg_4=np.zeros(4), pos_w=np.zeros(3), yaw_deg=0.0, rtf_inst=1.0)
    s = tel.to_summary_dict("test")
    assert s["mode"] == "BASE" and s["peak_fz_n"] == 330.0 and s["gt320_event_count"] == 1
    yaw, pitch, roll = quat_wxyz_to_ypr_rad(np.array([1.0, 0.0, 0.0, 0.0]))
    approx(yaw, 0.0); approx(pitch, 0.0); approx(roll, 0.0)
    tilt = wheel_tilt_deg_from_quat_wxyz(np.array([[1.0, 0, 0, 0]] * 4))
    assert np.allclose(tilt, [90.0, 90.0, 90.0, 90.0])
    c45 = math.cos(math.pi / 4.0)
    tilt_flat = wheel_tilt_deg_from_quat_wxyz(np.array([[c45, c45, 0.0, 0.0]] * 4))
    assert np.allclose(tilt_flat, [0.0, 0.0, 0.0, 0.0])
    print("PASS telemetry and quaternion helpers")
    print("ALL CPU PARITY TESTS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
