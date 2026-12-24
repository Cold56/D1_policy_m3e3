# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 D1 Policy M3E-3 contributors
"""Pure-PyTorch inference wrapper for the frozen 59D->16D deploy Actor.

Matches the training-time MultiEncoderAE Actor bit-for-bit:
  ISAAC obs59 = [w_b*0.25(3), g_b(3), cmd_vel*(2,2,0.25)(3),
                 qj_rel_isaac(16; wheels=0), vj_isaac*0.05(16),
                 last_action_isaac(16), target_height(1), target_pitch(1)]
  -> SM (proprio54, cmd5) -> obs/goal normalizers -> velocity encoder -> tanh
  -> decoder -> clamp(*SM action limits) -> map_sm_to_isaac_16 -> Isaac action16.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .interface import (
    PROPRIO_54_WHEEL_POS_ZERO_INDICES,
    isaac_obs59_to_sm_proprio_cmd,
    map_sm_to_isaac_16,
    sm_raw_action_limits_16,
)

DEPLOY_SCHEMA = "d1-sm-native-5d-actor-deploy-v1"


def _build_mlp_plain(in_dim: int, hidden_dims: list[int] | tuple[int, ...], out_dim: int) -> nn.Sequential:
    """Exact structural mirror of the supervised MLP: Linear + LayerNorm + GELU."""
    layers: list[nn.Module] = []
    cur = int(in_dim)
    for h in hidden_dims:
        layers.append(nn.Linear(cur, int(h)))
        layers.append(nn.LayerNorm(int(h)))
        layers.append(nn.GELU())
        cur = int(h)
    layers.append(nn.Linear(cur, int(out_dim)))
    return nn.Sequential(*layers)


class _PlainNorm(nn.Module):
    def __init__(self, dim: int, min_std_floor: float, eps: float = 1e-6, zero_dims: tuple[int, ...] = ()) -> None:
        super().__init__()
        self.dim = int(dim)
        self.min_std_floor = float(min_std_floor)
        self.eps = float(eps)
        self.zero_dims = tuple(int(i) for i in zero_dims)
        self.register_buffer("_mean", torch.zeros(1, self.dim))
        self.register_buffer("_std", torch.ones(1, self.dim))
        mask = torch.zeros(self.dim, dtype=torch.bool)
        for i in self.zero_dims:
            mask[i] = True
        self.register_buffer("_frozen_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = self._mean
        std = torch.clamp(self._std, min=self.min_std_floor)
        if self.zero_dims:
            m = self._frozen_mask.unsqueeze(0)
            mean = torch.where(m, torch.zeros_like(mean), mean)
            std = torch.where(m, torch.ones_like(std), std)
        return (x - mean.to(device=x.device, dtype=x.dtype)) / (
            std + self.eps
        ).to(device=x.device, dtype=x.dtype)


class StandaloneNative5DActor(nn.Module):
    """Cross-environment inference wrapper for `DynaMimic-D1 COMFix+WM-V1` (Isaac 59D -> Isaac 16D)."""

    def __init__(self, payload: dict[str, Any], *, device: str = "cpu") -> None:
        super().__init__()
        if payload.get("schema") != DEPLOY_SCHEMA:
            raise ValueError(f"Unexpected deploy actor schema: {payload.get('schema')!r}")
        self.obs_dim = int(payload["obs_dim"])
        self.cmd_dim = int(payload["cmd_dim"])
        self.action_dim = int(payload["action_dim"])
        self.history_length = int(payload["history_length"])
        self.latent_dim = int(payload["latent_dim"])
        self.hidden_dims = list(payload["hidden_dims"])
        min_std_floor = float(payload["min_std_floor"])
        eps = float(payload.get("eps", 1e-6))
        zero_dims = tuple(int(i) for i in payload.get("obs_zero_dims", PROPRIO_54_WHEEL_POS_ZERO_INDICES))

        if (self.obs_dim, self.cmd_dim, self.action_dim, self.history_length) != (54, 5, 16, 1):
            raise ValueError(
                "Unsupported deploy actor contract: "
                f"obs={self.obs_dim}, cmd={self.cmd_dim}, action={self.action_dim}, history={self.history_length}"
            )
        if zero_dims != tuple(PROPRIO_54_WHEEL_POS_ZERO_INDICES):
            raise ValueError(f"Unexpected obs_zero_dims: {zero_dims}")

        self.obs_normalizer = _PlainNorm(self.obs_dim, min_std_floor=min_std_floor, eps=eps, zero_dims=zero_dims)
        self.goal_normalizer = _PlainNorm(self.cmd_dim, min_std_floor=min_std_floor, eps=eps)

        sd: dict[str, torch.Tensor] = payload["state_dict"]
        enc_prefix = "encoders.velocity."
        enc_keys = [k for k in sd if k.startswith(enc_prefix)]
        if not enc_keys:
            raise KeyError("Deploy state_dict missing 'encoders.velocity.*' keys")
        enc_lin_indices = sorted(
            {int(k.split(".")[2]) for k in enc_keys if k.endswith(".weight") and sd[k].ndim == 2}
        )
        enc_in = int(sd[f"{enc_prefix}{enc_lin_indices[0]}.weight"].shape[1])
        enc_hidden = [int(sd[f"{enc_prefix}{i}.weight"].shape[0]) for i in enc_lin_indices[:-1]]
        enc_out = int(sd[f"{enc_prefix}{enc_lin_indices[-1]}.weight"].shape[0])
        self.encoder = _build_mlp_plain(enc_in, enc_hidden, enc_out)

        dec_keys = [k for k in sd if k.startswith("decoder.")]
        dec_lin_indices = sorted(
            {int(k.split(".")[1]) for k in dec_keys if k.endswith(".weight") and sd[k].ndim == 2}
        )
        dec_in = int(sd[f"decoder.{dec_lin_indices[0]}.weight"].shape[1])
        dec_hidden = [int(sd[f"decoder.{i}.weight"].shape[0]) for i in dec_lin_indices[:-1]]
        dec_out = int(sd[f"decoder.{dec_lin_indices[-1]}.weight"].shape[0])
        self.decoder = _build_mlp_plain(dec_in, dec_hidden, dec_out)

        self.obs_normalizer._mean.copy_(sd["obs_normalizer._mean"])
        self.obs_normalizer._std.copy_(sd["obs_normalizer._std"])
        self.goal_normalizer._mean.copy_(sd["goal_normalizers.velocity._mean"])
        self.goal_normalizer._std.copy_(sd["goal_normalizers.velocity._std"])
        self.encoder.load_state_dict(
            {k[len(enc_prefix):]: v for k, v in sd.items() if k.startswith(enc_prefix)}, strict=True
        )
        self.decoder.load_state_dict(
            {k[len("decoder."):]: v for k, v in sd.items() if k.startswith("decoder.")}, strict=True
        )

        lo, hi = sm_raw_action_limits_16(device=device, dtype=torch.float32)
        self.register_buffer("_act_lo_sm", lo, persistent=False)
        self.register_buffer("_act_hi_sm", hi, persistent=False)
        self.to(device=device)
        self.eval()

    def forward_sm(self, history_sm: torch.Tensor, cmd_5d: torch.Tensor) -> torch.Tensor:
        """Exact mirror of the training Actor forward for slot='velocity' (SM action space, unclamped)."""
        goal_n = self.goal_normalizer(cmd_5d)
        z = torch.tanh(self.encoder(goal_n))
        history_n = self.obs_normalizer(history_sm)
        return self.decoder(torch.cat([z, history_n.flatten(start_dim=1)], dim=-1))

    @torch.no_grad()
    def act_inference(self, hist_isaac_59: torch.Tensor) -> torch.Tensor:
        """Accept `(B, H, 59)` or `(B, 59)` 59D observations; return `(B, 16)` Isaac actions."""
        if hist_isaac_59.ndim == 2:
            hist_isaac_59 = hist_isaac_59.unsqueeze(1)
        if hist_isaac_59.shape[-1] != 59:
            raise ValueError(f"Expected last dimension 59, got {tuple(hist_isaac_59.shape)}")
        if hist_isaac_59.shape[1] < self.history_length:
            raise ValueError(
                f"History length {hist_isaac_59.shape[1]} < required {self.history_length}"
            )
        p_all, c_all = isaac_obs59_to_sm_proprio_cmd(hist_isaac_59)
        hist_sm = p_all[:, -self.history_length :, :]
        cmd_5d = c_all[:, -1, :]
        a_sm = self.forward_sm(hist_sm, cmd_5d)
        a_sm = a_sm.clamp(self._act_lo_sm.to(a_sm.device), self._act_hi_sm.to(a_sm.device))
        return map_sm_to_isaac_16(a_sm)


def load_actor_from_file(
    path: Path,
    *,
    expected_sha256: str,
    device: str = "cpu",
) -> tuple[StandaloneNative5DActor, str]:
    """Load deploy actor with fail-closed SHA-256 verification."""
    from .interface import compute_sha256

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Deploy actor not found: {path}")
    actual = compute_sha256(path)
    if actual != expected_sha256:
        raise RuntimeError(f"FROZEN_ACTOR_SHA_MISMATCH: expected {expected_sha256}, got {actual}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    actor = StandaloneNative5DActor(payload, device=device)
    actor.eval()
    return actor, actual
