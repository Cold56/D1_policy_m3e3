"""Minimal D1 locomotion reset-start helper used by the M3E-3 training loop.

Only `sample_loco_start` from the production training path is vendored; the
unused differentiable world-model environment wrapper and unrelated contact
prediction/hybrid modules are intentionally excluded.
"""
from __future__ import annotations

import torch
from tensordict import TensorDict


def sample_loco_start(
  buffer, history_length: int, batch_size: int
) -> TensorDict:
  """Start states for replay-buffer reset sampling (verbatim production helper)."""
  if history_length == 1:
    return buffer.sample(1, batch_size).squeeze(1)
  window, padded = buffer.sample_causal(history_length, batch_size)
  return window[:, -1].set("sensor_window", window["actor_obs"]).set(
    "pad_mask", padded
  )
