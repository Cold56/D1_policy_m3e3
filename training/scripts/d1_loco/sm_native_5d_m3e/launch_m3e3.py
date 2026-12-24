"""Standalone M3E-3 (DynaMimic-D1 COMFix+WM-V1) production training hook layer.

Preserves the real M3E-3 production wrapping chain:
  graph_entry (dual CUDA Graph engineering fixes + checkpoint counter validation)
  -> launch_entry (steady-replay-tracked capture + iter-22 pre-long gate)
  -> comfix_launch_entry (GraphDynamicsCOMFix + rolling 50-iter checkpoints)
  -> m3e3_launch_entry (consecutive soft-cooldown graceful checkpoint hook).

Only private authorization tokens, Watchdog process management and private
research ledger paths are removed; training math, rewards, curriculum,
optimizer, checkpoint and resume semantics are unchanged.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import signal
import sys
from typing import Any

import torch

TRAINING_ROOT = Path(__file__).resolve().parents[3]
COMFIX_STAGE = "M3E2D_DYNAMIMIC_VANILLA_COMFIX_1800_F1"
M3E3_STAGE = "M3E3_DYNAMIMIC_COMFIX_WMV1_1800"
M3E3_CFG_PATH = TRAINING_ROOT / "configs/d1_loco/sm_native_5d_m3e/m3e3_dynamimic_comfix_wmv1_cfg.json"
M3E3_CONTRACT_PATH = TRAINING_ROOT / "configs/d1_loco/sm_native_5d_m3e/m3e3_comfix_wmv1_contract.json"
M3E3_CFG_SHA = "05e98a2c3801ba9aedc5f17ff58ce3dce1ddeffb641cef7cf5c5fc34703dce9d"
KEY_MILESTONE_ITERS: frozenset[int] = frozenset({100, 450, 900, 1350, 1800})
ROLLING_CKPT_RE = re.compile(r"^ckpt_iter_(\d{6})\.pt$")


def prune_rolling_checkpoints(
    ckpt_dir: Path,
    *,
    keep_rolling: int = 2,
    milestones: frozenset[int] = KEY_MILESTONE_ITERS,
) -> list[str]:
    """Retain ALL key milestone checkpoints plus the newest non-milestone rolling checkpoints."""
    if not ckpt_dir.is_dir():
        return []
    rolling: list[tuple[int, Path]] = []
    for path in ckpt_dir.iterdir():
        if not path.is_file():
            continue
        m = ROLLING_CKPT_RE.match(path.name)
        if not m:
            continue
        it = int(m.group(1))
        if it in milestones:
            continue
        rolling.append((it, path))
    rolling.sort(key=lambda x: x[0])
    removed: list[str] = []
    if len(rolling) > keep_rolling:
        for _, old_p in rolling[: len(rolling) - keep_rolling]:
            try:
                old_p.unlink()
                removed.append(old_p.name)
            except OSError:
                pass
    return removed


def compute_safe_train_wall_s(
    *,
    requested_train_wall_s: float,
    watchdog_wall_s: float,
    grace_exit_margin_s: float,
) -> float:
    """Enforce >=20 s graceful save/exit margin before the configured wall budget."""
    if grace_exit_margin_s < 20.0:
        raise ValueError(f"grace_exit_margin_s must be >= 20.0 s, got {grace_exit_margin_s}")
    if watchdog_wall_s <= grace_exit_margin_s:
        raise ValueError(f"watchdog_wall_s ({watchdog_wall_s}) must exceed grace_exit_margin_s ({grace_exit_margin_s})")
    safe = min(float(requested_train_wall_s), float(watchdog_wall_s) - float(grace_exit_margin_s))
    if safe <= 0.0:
        raise ValueError(f"Computed safe_train_wall_s must be > 0, got {safe}")
    return safe


@contextmanager
def comfix_launch_entry(
    *,
    min_steady_replays: int = 2,
    rolling_ckpt_interval: int = 50,
    keep_rolling: int = 2,
    seed: int = 101,
):
    """Install GraphDynamicsCOMFix, rolling 50-iter checkpoints, and resume hooks."""
    from scripts.d1_loco.sm_native_5d_m3e import d1_phys_learner as learner
    from scripts.d1_loco.sm_native_5d_m3e import run_m3e2_graph_launch as graph_launch
    from scripts.d1_loco.sm_native_5d_m3e import run_m3e2_train as train
    from scripts.d1_loco.sm_native_5d_m3e.d1_comfix_model import GraphDynamicsCOMFix

    with graph_launch.launch_entry(min_steady_replays=min_steady_replays):
        orig_dyn = learner.D1PhysDynamics
        orig_stage = train.EXPECTED_STAGE
        orig_cfg = train.DEFAULT_CFG
        orig_contract = train.DEFAULT_CONTRACT
        orig_build_stack = train.build_m3e_stack
        orig_replay_cls = train.D1PhysReplayBuffer
        orig_load_ckpt = train._load_m3e2_checkpoint
        orig_write_ledger = train._write_campaign_ledger

        live: dict[str, Any] = {
            "stack": None,
            "replay": None,
            "start_iter": 0,
            "start_steps": None,
            "last_rolling_it": -1,
            "cfg_sha": M3E3_CFG_SHA,
        }

        def _hooked_build_stack(*args: Any, **kwargs: Any):
            st = orig_build_stack(*args, **kwargs)
            live["stack"] = st
            return st

        def _hooked_replay(*args: Any, **kwargs: Any):
            rb = orig_replay_cls(*args, **kwargs)
            live["replay"] = rb
            return rb

        def _hooked_load_ckpt(
            path: Path,
            stack: dict[str, Any],
            replay: Any,
            *,
            expected_cfg_sha: str,
            expected_contract_sha: str,
        ) -> dict[str, Any]:
            ck_hdr = torch.load(path, map_location="cpu", weights_only=False)
            eff_contract_sha = expected_contract_sha
            cur_contract = json.loads(train.DEFAULT_CONTRACT.read_text(encoding="utf-8"))
            parent_sha = cur_contract.get("parent_contract_sha256")
            if (
                expected_cfg_sha == M3E3_CFG_SHA
                and isinstance(parent_sha, str)
                and ck_hdr.get("contract_file_sha256") == parent_sha
                and expected_contract_sha == train.compute_sha256(train.DEFAULT_CONTRACT)
            ):
                eff_contract_sha = parent_sha
            del ck_hdr
            ck = orig_load_ckpt(
                path,
                stack,
                replay,
                expected_cfg_sha=expected_cfg_sha,
                expected_contract_sha=eff_contract_sha,
            )
            live["start_iter"] = int(ck["iteration"])
            live["start_steps"] = None
            live["cfg_sha"] = expected_cfg_sha
            return ck

        def _hooked_write_ledger(out_dir: Path, contract: dict[str, Any], m3e2_run: dict[str, Any]) -> dict[str, Any]:
            res = orig_write_ledger(out_dir, contract, m3e2_run)
            gate_state = getattr(train, "_RESUME_GATE_STATE", {})
            if gate_state.get("resume") and not gate_state.get("verified"):
                return res
            cur_steps = int(m3e2_run.get("real_env_steps_train", 0))
            if live["start_steps"] is None:
                live["start_steps"] = cur_steps
                return res
            st = live["stack"]
            rb = live["replay"]
            if st is None or rb is None:
                return res
            n_envs = max(1, int(rb.num_envs))
            it = live["start_iter"] + (cur_steps - int(live["start_steps"])) // n_envs
            if (
                rolling_ckpt_interval > 0
                and it > live["start_iter"]
                and (it % rolling_ckpt_interval == 0)
                and it != live["last_rolling_it"]
                and it not in KEY_MILESTONE_ITERS
            ):
                ckpt_dir = out_dir / "checkpoints"
                ckpt_p = ckpt_dir / f"ckpt_iter_{it:06d}.pt"
                if not ckpt_p.is_file():
                    contract_sha_now = train.compute_sha256(train.DEFAULT_CONTRACT)
                    train._save_m3e2_checkpoint(
                        ckpt_p,
                        st,
                        rb,
                        iteration=it,
                        cfg_sha=live["cfg_sha"],
                        contract_sha=contract_sha_now,
                        seed=seed,
                        accounting=m3e2_run,
                        lat_scrub_scale=float(st["wm_env"]._lat_scrub_scale.item()),
                    )
                    prune_rolling_checkpoints(ckpt_dir, keep_rolling=keep_rolling)
                live["last_rolling_it"] = it
            return res

        learner.D1PhysDynamics = GraphDynamicsCOMFix
        train.EXPECTED_STAGE = COMFIX_STAGE
        train.DEFAULT_CFG = M3E3_CFG_PATH
        train.DEFAULT_CONTRACT = M3E3_CONTRACT_PATH
        train.build_m3e_stack = _hooked_build_stack
        train.D1PhysReplayBuffer = _hooked_replay
        train._load_m3e2_checkpoint = _hooked_load_ckpt
        train._write_campaign_ledger = _hooked_write_ledger
        try:
            yield
        finally:
            learner.D1PhysDynamics = orig_dyn
            train.EXPECTED_STAGE = orig_stage
            train.DEFAULT_CFG = orig_cfg
            train.DEFAULT_CONTRACT = orig_contract
            train.build_m3e_stack = orig_build_stack
            train.D1PhysReplayBuffer = orig_replay_cls
            train._load_m3e2_checkpoint = orig_load_ckpt
            train._write_campaign_ledger = orig_write_ledger


@contextmanager
def m3e3_launch_entry(
    *,
    min_steady_replays: int = 2,
    rolling_ckpt_interval: int = 50,
    keep_rolling: int = 2,
    seed: int = 101,
    max_consec_cooldowns: int = 6,
):
    """Layer M3E-3 stage/config/contract bindings and consecutive-cooldown graceful save hook."""
    from scripts.d1_loco.sm_native_5d_m3e import run_m3e2_train as train

    with comfix_launch_entry(
        min_steady_replays=min_steady_replays,
        rolling_ckpt_interval=rolling_ckpt_interval,
        keep_rolling=keep_rolling,
        seed=seed,
    ):
        orig_stage = train.EXPECTED_STAGE
        orig_cfg = train.DEFAULT_CFG
        orig_contract = train.DEFAULT_CONTRACT
        orig_poll_cooldown = train._poll_cooldown
        cd_state: dict[str, Any] = {
            "consec": 0,
            "clean_streak": 0,
            "triggered": False,
            "total_events": 0,
        }

        def _wrapped_poll_cooldown(out_dir: Path) -> float:
            cd_s = float(orig_poll_cooldown(out_dir))
            if cd_s > 0.0:
                cd_state["consec"] += 1
                cd_state["total_events"] += 1
                cd_state["clean_streak"] = 0
                if (
                    (not cd_state["triggered"])
                    and max_consec_cooldowns > 0
                    and cd_state["consec"] >= max_consec_cooldowns
                ):
                    cd_state["triggered"] = True
                    print(
                        f"[M3E3] CONSECUTIVE_SOFT_COOLDOWN_EARLY_SAVE: "
                        f"consec={cd_state['consec']} total={cd_state['total_events']} -> sending SIGTERM for clean checkpoint exit",
                        file=sys.stderr,
                        flush=True,
                    )
                    os.kill(os.getpid(), signal.SIGTERM)
            else:
                cd_state["clean_streak"] += 1
                if cd_state["clean_streak"] >= 2:
                    cd_state["consec"] = 0
            return cd_s

        train.EXPECTED_STAGE = M3E3_STAGE
        train.DEFAULT_CFG = M3E3_CFG_PATH
        train.DEFAULT_CONTRACT = M3E3_CONTRACT_PATH
        train._poll_cooldown = _wrapped_poll_cooldown
        try:
            yield
        finally:
            train.EXPECTED_STAGE = orig_stage
            train.DEFAULT_CFG = orig_cfg
            train.DEFAULT_CONTRACT = orig_contract
            train._poll_cooldown = orig_poll_cooldown
