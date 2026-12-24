"""Checkpoint/optimizer persistence helpers extracted verbatim from the frozen training code."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .interface import compute_sha256


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return compute_sha256(path)


def _mark_resume_seam_truncated(replay_buffer: ReplayBuffer) -> bool:
    """ENG-FIX-RESUME: mark the newest pre-resume slot truncated before env.reset() so no
    sampled H-step WM window or L-step Actor history can stitch across the reset discontinuity.
    """
    if int(replay_buffer.num_transitions) <= 0:
        return False
    last_slot = (int(replay_buffer._step) - 1) % int(replay_buffer.buffer_size)
    replay_buffer._storage["truncated"][:, last_slot] = True
    return True


def _restore_optimizer_list(opts: list[Any], saved: list[dict[str, Any]] | None) -> bool:
    if not saved:
        return False
    if len(saved) != len(opts):
        raise ValueError(f"FORBIDDEN_RESUME: optimizer count mismatch ({len(saved)} vs {len(opts)})")
    for opt, sd in zip(opts, saved, strict=True):
        opt.load_state_dict(sd)
        for group in opt.param_groups:
            params = group.get("params") or []
            if not params:
                continue
            dev = params[0].device
            for gk, gv in list(group.items()):
                if gk != "params" and isinstance(gv, torch.Tensor) and gv.device != dev:
                    group[gk] = gv.to(device=dev)
            keep_step_on_dev = bool(group.get("capturable") or group.get("fused"))
            for p in params:
                st = opt.state.get(p)
                if not isinstance(st, dict):
                    continue
                for sk, sv in list(st.items()):
                    if not isinstance(sv, torch.Tensor):
                        continue
                    target_dev = p.device if (sk != "step" or keep_step_on_dev) else torch.device("cpu")
                    if sv.device != target_dev:
                        st[sk] = sv.to(device=target_dev)
    return True

