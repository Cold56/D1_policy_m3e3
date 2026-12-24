"""Fail-closed numerical integrity guards for D1 Pure-5D NP3O training (zero simulator imports).

Design principles:
  - ZERO silent clamping and ZERO `nan_to_num` masking of corrupted tensors.
  - Preserves exact raw sampled action, executed action, and log_prob semantics.
  - Detects catastrophic finite-magnitude explosions BEFORE they poison
    `EmpiricalNormalization`, `BatchNorm`, or execute Adam updates.
  - Thresholds are grounded in historical healthy P1m (1200u) and P1o (u1..u150)
    distributions plus physical actuator/observation bounds.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
from typing import Any

import torch


class NumericalIntegrityError(RuntimeError):
    """Fail-closed exception carrying structured abort diagnostics."""

    def __init__(self, code: str, message: str, diag: dict[str, Any] | None = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = str(code)
        self.message = str(message)
        self.diag: dict[str, Any] = dict(diag or {})
        self.diag.setdefault("code", self.code)
        self.diag.setdefault("message", self.message)


@dataclass(frozen=True)
class NumericalIntegrityConfig:
    enabled: bool = True
    obs_abs_max: float = 35.0
    action_abs_max: float = 25.0
    mb_kl_max: float = 5.0
    actor_grad_norm_max: float = 5000.0
    norm_std_jump_ratio_max: float = 3.0
    norm_std_jump_abs_min: float = 0.5
    policy_mu_l2_delta_max: float = 1.0

    def __post_init__(self) -> None:
        for field_name in (
            "obs_abs_max",
            "action_abs_max",
            "mb_kl_max",
            "actor_grad_norm_max",
            "norm_std_jump_ratio_max",
            "norm_std_jump_abs_min",
            "policy_mu_l2_delta_max",
        ):
            val = float(getattr(self, field_name))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"NumericalIntegrityConfig.{field_name} must be finite > 0, got {val}")

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> NumericalIntegrityConfig:
        if not raw:
            return cls(enabled=False)
        return cls(
            enabled=bool(raw.get("enabled", True)),
            obs_abs_max=float(raw.get("obs_abs_max", 35.0)),
            action_abs_max=float(raw.get("action_abs_max", 25.0)),
            mb_kl_max=float(raw.get("mb_kl_max", 5.0)),
            actor_grad_norm_max=float(raw.get("actor_grad_norm_max", 5000.0)),
            norm_std_jump_ratio_max=float(raw.get("norm_std_jump_ratio_max", 3.0)),
            norm_std_jump_abs_min=float(raw.get("norm_std_jump_abs_min", 0.5)),
            policy_mu_l2_delta_max=float(raw.get("policy_mu_l2_delta_max", 1.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tensor_abs_max_info(t: torch.Tensor) -> tuple[float, list[int]]:
    abs_t = t.detach().abs()
    flat_idx = int(abs_t.argmax().item())
    val = float(abs_t.reshape(-1)[flat_idx].item())
    coords = list(torch.unravel_index(torch.tensor(flat_idx), abs_t.shape))
    return val, [int(c.item()) for c in coords]


def check_obs_bounds(
    obs: torch.Tensor,
    cfg: NumericalIntegrityConfig,
    *,
    stage: str,
    label: str = "obs",
    update: int | None = None,
    step: int | None = None,
) -> None:
    if not cfg.enabled:
        return
    if not bool(torch.isfinite(obs).all()):
        raise NumericalIntegrityError(
            "NUM_INTEGRITY_OBS_NONFINITE",
            f"Non-finite value in {label} at {stage}",
            {"stage": stage, "label": label, "update": update, "step": step},
        )
    max_val, coords = _tensor_abs_max_info(obs)
    if max_val > cfg.obs_abs_max:
        raise NumericalIntegrityError(
            "NUM_INTEGRITY_OBS_MAGNITUDE",
            f"|{label}|_max={max_val:.4f} > {cfg.obs_abs_max:.4f} at {stage}",
            {
                "stage": stage,
                "label": label,
                "measured": max_val,
                "threshold": cfg.obs_abs_max,
                "argmax_coords": coords,
                "update": update,
                "step": step,
            },
        )


def check_action_bounds(
    actions: torch.Tensor,
    cfg: NumericalIntegrityConfig,
    *,
    stage: str,
    update: int | None = None,
    step: int | None = None,
) -> None:
    if not cfg.enabled:
        return
    if not bool(torch.isfinite(actions).all()):
        raise NumericalIntegrityError(
            "NUM_INTEGRITY_ACTION_NONFINITE",
            f"Non-finite sampled action at {stage}",
            {"stage": stage, "update": update, "step": step},
        )
    max_val, coords = _tensor_abs_max_info(actions)
    if max_val > cfg.action_abs_max:
        raise NumericalIntegrityError(
            "NUM_INTEGRITY_ACTION_MAGNITUDE",
            f"|action|_max={max_val:.4f} > {cfg.action_abs_max:.4f} at {stage}",
            {
                "stage": stage,
                "measured": max_val,
                "threshold": cfg.action_abs_max,
                "argmax_coords": coords,
                "update": update,
                "step": step,
            },
        )


def check_latent_bounds(
    latent_u: torch.Tensor,
    cfg: NumericalIntegrityConfig,
    *,
    latent_abs_max: float = 1.0e4,
    stage: str,
    update: int | None = None,
    step: int | None = None,
) -> None:
    """Guard pre-squashed latent action `u` against non-finite or float-overflow extremes."""
    if not cfg.enabled:
        return
    if not bool(torch.isfinite(latent_u).all()):
        raise NumericalIntegrityError(
            "NUM_INTEGRITY_LATENT_NONFINITE",
            f"Non-finite pre-squashed latent action at {stage}",
            {"stage": stage, "update": update, "step": step},
        )
    max_val, coords = _tensor_abs_max_info(latent_u)
    if max_val > float(latent_abs_max):
        raise NumericalIntegrityError(
            "NUM_INTEGRITY_LATENT_MAGNITUDE",
            f"|latent_u|_max={max_val:.4f} > {float(latent_abs_max):.4f} at {stage}",
            {
                "stage": stage,
                "measured": max_val,
                "threshold": float(latent_abs_max),
                "argmax_coords": coords,
                "update": update,
                "step": step,
            },
        )


def check_minibatch_kl(
    kl_mean: float,
    cfg: NumericalIntegrityConfig,
    *,
    batch_idx: int,
    update: int | None = None,
) -> None:
    if not cfg.enabled:
        return
    if not math.isfinite(kl_mean):
        raise NumericalIntegrityError(
            "NUM_INTEGRITY_MB_KL_NONFINITE",
            f"Non-finite minibatch KL at batch={batch_idx}",
            {"batch_idx": batch_idx, "update": update, "measured": str(kl_mean)},
        )
    if kl_mean > cfg.mb_kl_max:
        raise NumericalIntegrityError(
            "NUM_INTEGRITY_MB_KL_SPIKE",
            f"minibatch KL={kl_mean:.4f} > {cfg.mb_kl_max:.4f} at batch={batch_idx}",
            {
                "batch_idx": batch_idx,
                "update": update,
                "measured": float(kl_mean),
                "threshold": cfg.mb_kl_max,
            },
        )


def check_actor_grad_norm(
    gn_actor_pre_clip: float,
    cfg: NumericalIntegrityConfig,
    *,
    batch_idx: int,
    update: int | None = None,
) -> None:
    if not cfg.enabled:
        return
    if not math.isfinite(gn_actor_pre_clip):
        raise NumericalIntegrityError(
            "NUM_INTEGRITY_ACTOR_GRAD_NONFINITE",
            f"Non-finite actor grad norm at batch={batch_idx}",
            {"batch_idx": batch_idx, "update": update},
        )
    if gn_actor_pre_clip > cfg.actor_grad_norm_max:
        raise NumericalIntegrityError(
            "NUM_INTEGRITY_ACTOR_GRAD_SPIKE",
            f"actor pre-clip grad norm={gn_actor_pre_clip:.2f} > {cfg.actor_grad_norm_max:.2f} at batch={batch_idx}",
            {
                "batch_idx": batch_idx,
                "update": update,
                "measured": float(gn_actor_pre_clip),
                "threshold": cfg.actor_grad_norm_max,
            },
        )


def _iter_normalizers(model: torch.nn.Module) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    bb = getattr(model, "actor_teacher_backbone", None)
    if bb is not None and getattr(bb, "obs_normalizer", None) is not None:
        out.append(("actor_obs_normalizer", bb.obs_normalizer))
    cn = getattr(model, "critic_obs_normalizer", None)
    if cn is not None:
        out.append(("critic_obs_normalizer", cn))
    return out


def snapshot_normalizers(model: torch.nn.Module) -> dict[str, dict[str, Any]]:
    snap: dict[str, dict[str, Any]] = {}
    for name, mod in _iter_normalizers(model):
        snap[name] = {
            "mean": mod._mean.detach().clone(),
            "var": mod._var.detach().clone(),
            "std": mod._std.detach().clone(),
            "count": int(getattr(mod, "count", 0)),
        }
    return snap


def restore_normalizers(model: torch.nn.Module, snap: dict[str, dict[str, Any]]) -> None:
    for name, mod in _iter_normalizers(model):
        if name not in snap:
            continue
        st = snap[name]
        with torch.no_grad():
            mod._mean.copy_(st["mean"])
            mod._var.copy_(st["var"])
            mod._std.copy_(st["std"])
        mod.count = int(st["count"])


def check_normalizer_std_jump(
    model: torch.nn.Module,
    snap_before: dict[str, dict[str, Any]],
    cfg: NumericalIntegrityConfig,
    *,
    update: int | None = None,
) -> float:
    """Verify no normalizer dimension suffered an outlier std blow-up; rollback on failure."""
    max_ratio = 1.0
    for name, mod in _iter_normalizers(model):
        if name not in snap_before:
            continue
        std_pre = snap_before[name]["std"].squeeze()
        std_post = mod._std.detach().squeeze()
        if not bool(torch.isfinite(std_post).all()):
            restore_normalizers(model, snap_before)
            raise NumericalIntegrityError(
                "NUM_INTEGRITY_NORM_NONFINITE",
                f"Non-finite std in {name} after stats refresh",
                {"normalizer": name, "update": update},
            )
        delta = std_post - std_pre
        ratio = std_post / std_pre.clamp_min(1e-6)
        bad_mask = (std_pre > 1e-4) & (delta > cfg.norm_std_jump_abs_min) & (ratio > cfg.norm_std_jump_ratio_max)
        valid_r = ratio[std_pre > 1e-4]
        if valid_r.numel() > 0:
            max_ratio = max(max_ratio, float(valid_r.max().item()))
        if cfg.enabled and bool(bad_mask.any()):
            bad_idx = int(torch.where(bad_mask, ratio, torch.zeros_like(ratio)).argmax().item())
            pre_v = float(std_pre[bad_idx].item())
            post_v = float(std_post[bad_idx].item())
            rat_v = float(ratio[bad_idx].item())
            restore_normalizers(model, snap_before)
            raise NumericalIntegrityError(
                "NUM_INTEGRITY_NORM_STD_JUMP",
                f"{name} dim[{bad_idx}] std jumped {pre_v:.4f} -> {post_v:.4f} ({rat_v:.2f}x > {cfg.norm_std_jump_ratio_max:.2f}x)",
                {
                    "normalizer": name,
                    "dim": bad_idx,
                    "std_pre": pre_v,
                    "std_post": post_v,
                    "ratio": rat_v,
                    "threshold_ratio": cfg.norm_std_jump_ratio_max,
                    "threshold_abs_min": cfg.norm_std_jump_abs_min,
                    "rolled_back": True,
                    "update": update,
                },
            )
    return max_ratio


def check_policy_mu_shift(
    mu_l2_delta_mean: float,
    cfg: NumericalIntegrityConfig,
    *,
    update: int | None = None,
) -> None:
    if not cfg.enabled:
        return
    if not math.isfinite(mu_l2_delta_mean) or mu_l2_delta_mean > cfg.policy_mu_l2_delta_max:
        raise NumericalIntegrityError(
            "NUM_INTEGRITY_POLICY_MU_SHIFT",
            f"stats refresh policy mu_l2_delta={mu_l2_delta_mean:.4f} > {cfg.policy_mu_l2_delta_max:.4f}",
            {
                "measured": float(mu_l2_delta_mean),
                "threshold": cfg.policy_mu_l2_delta_max,
                "update": update,
            },
        )


def save_numerical_abort_evidence(
    out_dir: Path,
    err: NumericalIntegrityError,
    *,
    phase_id: str,
    update: int,
    last_healthy_ckpt: Path | None,
    last_healthy_sha256: str | None,
    extra: dict[str, Any] | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    abort_path = out_dir / "numerical_integrity_abort.json"
    payload: dict[str, Any] = {
        "schema": "d1-loco-5d-pure-numerical-integrity-abort-v1",
        "status": "NUMERICAL_INTEGRITY_STOP_NOT_QUALIFIED",
        "auto_resume_allowed": False,
        "phase_id": str(phase_id),
        "failed_update": int(update),
        "error_code": err.code,
        "error_message": err.message,
        "diag": err.diag,
        "last_healthy_checkpoint_path": str(last_healthy_ckpt) if last_healthy_ckpt else None,
        "last_healthy_checkpoint_sha256": last_healthy_sha256,
        "extra": dict(extra or {}),
    }
    tmp = abort_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, abort_path)
    return abort_path
