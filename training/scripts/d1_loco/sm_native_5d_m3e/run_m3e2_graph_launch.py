"""Thin post-Astra launcher wrapping `run_m3e2_graph.py` verbatim.

Adds ONLY:
1. Post-capture consecutive steady-state replay counter (`SteadyReplayTrackedCapture`).
2. Same-process pre-long-training gate assertion requiring >= `min_consecutive_steady_replays`
   (default 2: iters 21 and 22) before auto-continuing to iter 23..1800.
3. Optional forwarding of `--run-post-train-diagnostics` with strict auto env-step headroom check.
4. Cumulative Watchdog outer-wall check anchored to `prior_m3e2_consumption.watchdog_wall_s`.

Zero edits to Astra's `run_m3e2_graph.py`, `run_m3e2_train.py`, math, rewards, or physics.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from typing import Any

os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")

from . import d1_captured_update as capture
from . import run_m3e2_graph as graph
from . import run_m3e2_train as train

DEFAULT_CONTRACT = train.TRAINING_ROOT / "configs/d1_loco/sm_native_5d_m3e/m3e3_comfix_wmv1_contract.json"
EST_FULL_DIAG_ENV_STEPS = 119232


class SteadyReplayTrackedCapture(capture.D1CapturedUpdate):
    """Counts post-capture steady-state replays without altering capture/replay semantics."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.steady_replay_count = 0

    def __call__(self, inputs: Any) -> dict[str, Any]:
        was_captured = self._graph is not None
        out = super().__call__(inputs)
        if was_captured and self._graph is not None:
            self.steady_replay_count += 1
        return out

    def diagnostics(self) -> dict[str, Any]:
        d = super().diagnostics()
        d["steady_replay_count"] = int(self.steady_replay_count)
        return d


def _wrap_tracked(wm_learner: Any, *, warmup: int = 4) -> SteadyReplayTrackedCapture:
    state_fn = wm_learner._captured_update._state
    wrapper = SteadyReplayTrackedCapture(wm_learner._update_from, state_fn, warmup=warmup)
    wm_learner._captured_update = wrapper
    return wrapper


@contextmanager
def launch_entry(*, min_steady_replays: int = 2):
    """Install minimal steady-replay gate hooks on top of Astra's verbatim `graph_entry`."""
    orig_wrap = train.wrap_learner_with_d1_captured_update
    orig_gate = train.run_pre_long_training_gate

    def _gate_with_steady_replays(**kwargs: Any) -> dict[str, Any]:
        res = orig_gate(**kwargs)
        wm_cnt = int(getattr(kwargs["wm_cu"], "steady_replay_count", 0))
        pol_cnt = int(getattr(kwargs["pol_cu"], "steady_replay_count", 0))
        req = bool(kwargs.get("require_captured", False))
        res["min_consecutive_steady_replays"] = int(min_steady_replays)
        res["wm_steady_replay_count"] = wm_cnt
        res["pol_steady_replay_count"] = pol_cnt
        res["checks"]["wm_steady_replays_ok"] = (wm_cnt >= min_steady_replays) if req else True
        res["checks"]["pol_steady_replays_ok"] = (pol_cnt >= min_steady_replays) if req else True
        res["passed"] = all(res["checks"].values())
        return res

    with graph.graph_entry():
        train.wrap_learner_with_d1_captured_update = _wrap_tracked
        train.run_pre_long_training_gate = _gate_with_steady_replays
        try:
            yield
        finally:
            train.wrap_learner_with_d1_captured_update = orig_wrap
            train.run_pre_long_training_gate = orig_gate
