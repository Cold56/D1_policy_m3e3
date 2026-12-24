"""M3E-2 dual-graph entry point. Run as a module in a dedicated worker process."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")

import torch

from . import d1_captured_update as capture
from . import d1_phys_learner as learner
from . import run_m3e2_train as train
from .d1_phys_model import D1PhysDynamics



class GraphDynamics(D1PhysDynamics):
    """Build all column indices before compile/warmup. Keep the v2 checkpoint keys."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for name, cols in (("_mu_idx", self._mu_columns), ("_com_idx", self._com_columns)):
            index = torch.tensor(cols, device=self.context_mean.device, dtype=torch.long)
            self.register_buffer(name, index, persistent=False)

    def _denorm_sim_ctx(self, sim_ctx):
        ctx = sim_ctx.to(dtype=self.dyn.dtype)
        raw = ctx * self.context_scale + self.context_mean
        mu = raw[..., self._mu_idx].squeeze(-1)
        com = raw[..., self._com_idx]
        xi_n = torch.cat((((mu.unsqueeze(-1) - 0.75) / 0.45), com / 0.05), dim=-1)
        return xi_n, mu, com


def _real_kernels():
    # isinstance(proxy, CompiledKernel) can dereference a dead proxy or pin only the proxy.
    from triton.compiler.compiler import CompiledKernel

    return [x for x in gc.get_objects() if issubclass(type(x), CompiledKernel)], True


_save = train._save_m3e2_checkpoint
_load = train._load_m3e2_checkpoint


def _save_with_counters(path, stack, replay, *, accounting, **kwargs):
    atomic = stack["wm_learner"].atomic
    extra = {
        "wm_attempts": int(atomic.attempts),
        "wm_rejections": int(atomic.rejections),
        "replay_telemetry": dict(replay.telemetry),
    }
    return _save(path, stack, replay, accounting={**accounting, **extra}, **kwargs)


def _check_saved_state(ck, replay):
    # The upstream loader silently initializes missing optimizer slots and replay fields.
    if ck["accounting"].get("status") == "FAIL":
        raise ValueError("FORBIDDEN_RESUME: emergency checkpoint")
    storage = ck["replay_buffer"]["storage"]
    if set(storage) != set(replay._storage.keys()) or any(
        v.shape != replay._storage[k].shape or v.dtype != replay._storage[k].dtype for k, v in storage.items()
    ):
        raise ValueError("FORBIDDEN_RESUME: incomplete replay")
    for key in ("wm_optimizers", "actor_optimizers", "critic_optimizers"):
        for opt in ck[key]:
            for group in opt["param_groups"]:
                slots = {"step", "exp_avg", "exp_avg_sq"} if "betas" in group else {"momentum_buffer"}
                if any(not slots <= opt["state"].get(i, {}).keys() for i in group["params"]):
                    raise ValueError(f"FORBIDDEN_RESUME: incomplete {key} state")


def _restore(path, stack, replay, **kwargs):
    ck = _load(path, stack, replay, **kwargs)
    info = ck["_eng_fix_resume"]
    if not (info["all_optimizers_restored"] and info["rng_state_restored"] and info["seam_marked_truncated"]):
        raise ValueError("FORBIDDEN_RESUME: incomplete optimizer/RNG/replay state")
    _check_saved_state(ck, replay)
    rng_keys = {"python_random_state", "numpy_rng_state", "torch_cpu_rng_state"}
    atomic = stack["wm_learner"].atomic
    if atomic.device.type == "cuda":
        rng_keys.add("torch_cuda_rng_state_all")
    if not rng_keys.issubset(ck["rng_state"]):
        raise ValueError("FORBIDDEN_RESUME: incomplete RNG state")
    acct = ck["accounting"]
    if not {"wm_attempts", "wm_rejections", "replay_telemetry"}.issubset(acct):
        raise ValueError("FORBIDDEN_RESUME: missing graph-run counters")
    atomic.attempts.fill_(acct["wm_attempts"])
    atomic.rejections.fill_(acct["wm_rejections"])
    replay.telemetry.update(acct["replay_telemetry"])
    return ck


@contextmanager
def graph_entry():
    """Only substitute dependencies in this single-threaded launcher, never edit archived sources."""
    original = learner.D1PhysDynamics, capture._find_triton_compiled_kernels
    previous_io = train._save_m3e2_checkpoint, train._load_m3e2_checkpoint
    learner.D1PhysDynamics = GraphDynamics
    capture._find_triton_compiled_kernels = _real_kernels
    train._save_m3e2_checkpoint = _save_with_counters
    train._load_m3e2_checkpoint = _restore
    try:
        yield
    finally:
        learner.D1PhysDynamics, capture._find_triton_compiled_kernels = original
        train._save_m3e2_checkpoint, train._load_m3e2_checkpoint = previous_io
