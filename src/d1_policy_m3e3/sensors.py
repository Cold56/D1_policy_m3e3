# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 D1 Policy M3E-3 contributors
"""Simulator-agnostic contact-force readout helpers (pure PyTorch, no sim imports)."""
from __future__ import annotations

from typing import Any

import torch


def read_contact_force_z_abs(sensor: Any) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Read non-negative vertical contact force `|Fz|` and optional `found > 0` mask."""
    data = sensor.data
    force = data.force
    if force is None:
        raise RuntimeError("CONTACT_SENSOR_FORCE_NONE: sensor.data.force is None")
    fz_abs = force[..., 2].abs()
    found = getattr(data, "found", None)
    found_mask = (found > 0) if found is not None else None
    if found_mask is not None and found_mask.shape == fz_abs.shape:
        fz_abs = torch.where(found_mask, fz_abs, torch.zeros_like(fz_abs))
    return fz_abs, found_mask


def read_foot_and_nonwheel_200hz(
    foot_sensor: Any,
    nonwheel_sensor: Any,
    *,
    nonwheel_thresh_n: float = 5.0,
) -> dict[str, torch.Tensor]:
    """Read synchronous 200 Hz foot Fz (4D), total 3D force, found mask, and nonwheel force."""
    f_raw = foot_sensor.data.force
    if f_raw is None:
        raise RuntimeError("FOOT_SENSOR_FORCE_NONE")
    fz4, found4 = read_contact_force_z_abs(foot_sensor)
    nw_raw = nonwheel_sensor.data.force
    if nw_raw is None:
        raise RuntimeError("NONWHEEL_SENSOR_FORCE_NONE")
    nw_z = nw_raw[..., 2].abs().sum(dim=-1)
    nw_hit = nw_z > float(nonwheel_thresh_n)
    out: dict[str, torch.Tensor] = {
        "foot_force_3d": f_raw,
        "foot_fz_4": fz4,
        "nonwheel_fz_sum": nw_z,
        "nonwheel_hit": nw_hit,
    }
    if found4 is not None:
        out["foot_found_4"] = found4
    return out
