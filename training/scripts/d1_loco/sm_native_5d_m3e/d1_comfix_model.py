"""Isolated RC-1 adaptation correctness fix: `DynaMimic-D1 Vanilla-COMFix`.

Single scientific variable ONLY:
    com_offset = raw_com - nominal_base_ipos

Root cause fixed (`BUG-M3E2-COM-DOUBLECOUNT`):
- `sim_ctx[:, 1:4]` carries nominal ABSOLUTE `base_link.ipos` from `d1_w0_robot.xml`
  (`[+0.0298661559, +0.0001498400, -0.0146567355] m`), NOT a relative delta from nominal.
- `D1Dynamics.kinematics` (frozen `d1_dynamics.py:348`) adds `com_offset` on top of
  `self.ipos[..., self.com_body_idx, :]`, which already contains `m.body_ipos`.
- Historical `D1PhysDynamics` and Astra's `GraphDynamics` passed `raw_com` directly,
  double-counting `base_link.ipos` and injecting a phantom `-6.635 N*m` bias shift in `bias[4]`
  (equivalent to `+6.635 N*m` nose-down gravity torque via `tau = ... - bias + res`).

STRICT INVARIANTS:
- Zero modifications to ANY historical frozen file (`d1_dynamics.py`, `d1_phys_model.py`,
  `run_m3e2_graph.py`, `run_m3e2_graph_launch.py`, `m3e_dynamimic_vanilla_cfg.json`, etc.).
- Neural network context features `xi_n` remain 100% BIT-IDENTICAL (`raw_com / 0.05`).
- All added buffers are `persistent=False`, so v2 checkpoint `state_dict` keys remain
  100% identical to historical `D1PhysDynamics` and `GraphDynamics`.
- BOTH `D1PhysDynamicsCOMFix` (base / CPU eval) AND `GraphDynamicsCOMFix` (production
  CUDA-Graph override matching `run_m3e2_graph.GraphDynamics`) implement the exact same fix.
"""
from __future__ import annotations

from typing import Any

import mujoco
import torch

from .d1_phys_learner import build_m3e_stack
from .d1_phys_model import D1PhysDynamics
from .run_m3e2_graph import GraphDynamics

COMFIX_MODE = "delta_from_nominal_base_ipos"
COMFIX_BASELINE_NAME = "DynaMimic-D1 Vanilla-COMFix"


def _register_comfix_buffers(module: D1PhysDynamics) -> None:
    """Pre-register non-persistent index & nominal-ipos buffers before compile/capture."""
    dev = module.context_mean.device
    for name, cols in (("_mu_idx", module._mu_columns), ("_com_idx", module._com_columns)):
        if not hasattr(module, name):
            idx = torch.tensor(cols, device=dev, dtype=torch.long)
            module.register_buffer(name, idx, persistent=False)
    if not hasattr(module, "_nominal_base_ipos"):
        nom = module.dyn.ipos[module.dyn.com_body_idx].detach().clone().to(device=dev, dtype=module.dyn.dtype)
        module.register_buffer("_nominal_base_ipos", nom, persistent=False)


def _denorm_sim_ctx_comfix(
    module: D1PhysDynamics, sim_ctx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(xi_n_unchanged, mu_physical, com_offset_delta)` with zero double-counting."""
    ctx = sim_ctx.to(dtype=module.dyn.dtype)
    raw = ctx * module.context_scale + module.context_mean
    mu = raw[..., module._mu_idx].squeeze(-1)
    raw_com = raw[..., module._com_idx]
    # NN context features xi_n stay 100% BIT-IDENTICAL to historical Vanilla DynaMimic-D1.
    xi_n = torch.cat((((mu.unsqueeze(-1) - 0.75) / 0.45), raw_com / 0.05), dim=-1)
    # RC-1 single-factor fix: pass ONLY the delta from XML nominal base_link.ipos.
    com_offset = raw_com - module._nominal_base_ipos
    return xi_n, mu, com_offset


class D1PhysDynamicsCOMFix(D1PhysDynamics):
    """Non-graph `D1PhysDynamics` subclass with RC-1 `com_offset = raw_com - nominal_base_ipos`."""

    com_offset_mode: str = COMFIX_MODE

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        _register_comfix_buffers(self)

    def _denorm_sim_ctx(
        self, sim_ctx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _denorm_sim_ctx_comfix(self, sim_ctx)


class GraphDynamicsCOMFix(GraphDynamics):
    """Production CUDA-Graph `GraphDynamics` subclass with RC-1 `com_offset = raw_com - nominal_base_ipos`.

    Matches `run_m3e2_graph.GraphDynamics` buffer tracking (`_mu_idx`, `_com_idx`) plus
    pre-registered `_nominal_base_ipos` (all `persistent=False` -> identical v2 checkpoint keys).
    """

    com_offset_mode: str = COMFIX_MODE

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        _register_comfix_buffers(self)

    def _denorm_sim_ctx(
        self, sim_ctx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _denorm_sim_ctx_comfix(self, sim_ctx)


def build_m3e2d_comfix_stack(
    cfg: dict[str, Any],
    *,
    mj_model: mujoco.MjModel | None = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    fair_comparison_mode: bool = True,
    use_graph_class: bool = True,
) -> dict[str, Any]:
    """Build isolated `DynaMimic-D1 Vanilla-COMFix` stack without modifying frozen modules."""
    from . import d1_phys_learner as learner_mod

    orig = learner_mod.D1PhysDynamics
    learner_mod.D1PhysDynamics = GraphDynamicsCOMFix if use_graph_class else D1PhysDynamicsCOMFix
    try:
        stack = build_m3e_stack(
            cfg,
            mj_model=mj_model,
            device=device,
            dtype=dtype,
            fair_comparison_mode=fair_comparison_mode,
        )
    finally:
        learner_mod.D1PhysDynamics = orig
    return stack
