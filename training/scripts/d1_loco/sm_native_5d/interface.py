"""Frozen W0 interface, exact observation/action mappings, actuator laws, and credibility accounting.

Pure-PyTorch / stdlib module: importable on CPU without CUDA or simulator imports.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
from pathlib import Path
from typing import Any

import torch

TRAINING_ROOT = Path(__file__).resolve().parents[3]  # training/ root
REPO_ROOT = TRAINING_ROOT.parent
SUPERMIMIC_D1_ROOT = TRAINING_ROOT / "supermimic_d1"

# Frozen SHA-256 registry (included deployment assets; read-only verified).
FROZEN_ASSET_SHA256: dict[str, tuple[Path, str]] = {
    "w0_urdf": (
        REPO_ROOT / "assets/robot/isaaclab/d1_installed_dynamics_only.urdf",
        "225b636cc67cb640774896363c464443990eb6714c55a7e3b72334d3bc75958c",
    ),
    "w0_usd": (
        REPO_ROOT / "assets/robot/isaaclab/dynamics/d1_installed_dynamics_only_usd/d1_installed_dynamics_only.usd",
        "13c60968a13ccb3965a33e6bcc1bae51d2d8ac0f7e2624239abc34ffdbeb9bd7",
    ),
    "w0_mjcf": (
        REPO_ROOT / "assets/robot/mjlab/d1_w0_robot.xml",
        "5379e1276193f48f17adda251b2a49619ccb3d51c0b45d618c469f13aa2dc77a",
    ),
    "m3e3_cfg": (
        REPO_ROOT / "assets/policy/m3e3_dynamimic_comfix_wmv1_cfg.json",
        "05e98a2c3801ba9aedc5f17ff58ce3dce1ddeffb641cef7cf5c5fc34703dce9d",
    ),
}

# Canonical joint orderings (verified against d1_w0_robot.xml and w0_mapping.py).
W0_ISAAC_JOINT_ORDER: tuple[str, ...] = (
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint", "FL_foot_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint", "FR_foot_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint", "RL_foot_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint", "RR_foot_joint",
)
SM_LEG_ACTION_ORDER: tuple[str, ...] = (
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
)
SM_WHEEL_ACTION_ORDER: tuple[str, ...] = (
    "FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint",
)
SM_ACTION_ORDER: tuple[str, ...] = SM_LEG_ACTION_ORDER + SM_WHEEL_ACTION_ORDER

W0_ISAAC_WHEEL_INDICES: tuple[int, ...] = (3, 7, 11, 15)
SM_WHEEL_INDICES: tuple[int, ...] = (12, 13, 14, 15)
SM_LEG_INDICES: tuple[int, ...] = tuple(range(12))
ISAAC_LEG_INDICES: tuple[int, ...] = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14)

# sm[i] = isaac[ISAAC_TO_SM[i]], isaac[j] = sm[SM_TO_ISAAC[j]]
ISAAC_TO_SM: tuple[int, ...] = tuple(W0_ISAAC_JOINT_ORDER.index(n) for n in SM_ACTION_ORDER)
SM_TO_ISAAC: tuple[int, ...] = tuple(SM_ACTION_ORDER.index(n) for n in W0_ISAAC_JOINT_ORDER)

# Masked wheel position zero slots.
# rep_state (42D) = [z(1), g_b(3), v_b(3), w_b(3), qj_isaac(16), vj_isaac(16)]
REP_STATE_WHEEL_POS_ZERO_INDICES: tuple[int, ...] = (13, 17, 21, 25)
# proprio_54 = [g_b(3), w_b(3), qj_rel_isaac(16), vj_isaac(16), last_action_sm(16)]
PROPRIO_54_WHEEL_POS_ZERO_INDICES: tuple[int, ...] = (9, 13, 17, 21)

# Authoritative W0 physical & actuator parameters (sim_dt=0.005s / 200Hz, decimation=4 / 50Hz).
SIM_DT: float = 0.005
DECIMATION: int = 4
STEP_DT: float = SIM_DT * DECIMATION  # 0.02 s
SUBSTEP_COEFF: float = (DECIMATION + 1) / (2.0 * DECIMATION)  # 0.625

W0_MASS_KG: float = 48.146865
W0_GRAVITY: float = 9.81
W0_WEIGHT_N: float = W0_MASS_KG * W0_GRAVITY
W0_WHEEL_RADIUS_M: float = 0.087
W0_INIT_POS: tuple[float, float, float] = (0.0, 0.0, 0.48)
W0_DEFAULT_Q_ISAAC: tuple[float, ...] = (
    0.0, 0.8, -1.5, 0.0,
    0.0, 0.8, -1.5, 0.0,
    0.0, 0.8, -1.5, 0.0,
    0.0, 0.8, -1.5, 0.0,
)
W0_VEL_CMD_SCALES: tuple[float, float, float] = (2.0, 2.0, 0.25)
W0_ISAAC_ANG_VEL_SCALE: float = 0.25
W0_ISAAC_JOINT_VEL_SCALE: float = 0.05

W0_HIP_KP: float = 100.0
W0_HIP_KD: float = 4.0
W0_THIGH_CALF_KP: float = 80.0
W0_THIGH_CALF_KD: float = 2.5
W0_LEG_EFFORT_LIMIT: float = 80.0
W0_LEG_VEL_LIMIT: float = 20.0
W0_WHEEL_FF_SCALE: float = 2.5
W0_WHEEL_KD: float = 0.5
W0_WHEEL_VEL_SCALE: float = 5.0  # 2.5 / 0.5
W0_WHEEL_EFFORT_LIMIT: float = 12.0
W0_WHEEL_VEL_LIMIT: float = 30.0

W0_ACTION_SCALE_SM: tuple[float, ...] = (
    0.125, 0.25, 0.25,
    0.125, 0.25, 0.25,
    0.125, 0.25, 0.25,
    0.125, 0.25, 0.25,
    5.0, 5.0, 5.0, 5.0,
)
W0_ACTION_OFFSET_SM: tuple[float, ...] = (
    0.0, 0.8, -1.5,
    0.0, 0.8, -1.5,
    0.0, 0.8, -1.5,
    0.0, 0.8, -1.5,
    0.0, 0.0, 0.0, 0.0,
)
W0_LEG_POS_CLIP: dict[str, tuple[float, float]] = {
    name: (
        (-0.7854, 0.7854)
        if "_hip_" in name
        else (-1.8326, 3.4034)
        if "_thigh_" in name
        else (-2.72, -0.85)
    )
    for name in SM_LEG_ACTION_ORDER
}

# Exact XZ-plane mirror maps.
_MIRROR_SWAP = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}


def _mirror_name(joint_name: str) -> str:
    leg, rest = joint_name.split("_", 1)
    return f"{_MIRROR_SWAP[leg]}_{rest}"


def _mirror_sign(joint_name: str) -> float:
    return -1.0 if "_hip_" in joint_name else 1.0


ISAAC_MIRROR_PERM: tuple[int, ...] = tuple(W0_ISAAC_JOINT_ORDER.index(_mirror_name(n)) for n in W0_ISAAC_JOINT_ORDER)
ISAAC_MIRROR_SIGN: tuple[float, ...] = tuple(_mirror_sign(n) for n in W0_ISAAC_JOINT_ORDER)
SM_MIRROR_PERM: tuple[int, ...] = tuple(SM_ACTION_ORDER.index(_mirror_name(n)) for n in SM_ACTION_ORDER)
SM_MIRROR_SIGN: tuple[float, ...] = tuple(_mirror_sign(n) for n in SM_ACTION_ORDER)


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_assets() -> dict[str, dict[str, Any]]:
    """Verify SHA-256 of every frozen dependency; raises RuntimeError on mismatch."""
    results: dict[str, dict[str, Any]] = {}
    for name, (path, expected) in FROZEN_ASSET_SHA256.items():
        if not path.is_file():
            raise FileNotFoundError(f"Frozen asset missing ({name}): {path}")
        actual = compute_sha256(path)
        if actual != expected:
            raise RuntimeError(f"Frozen asset SHA-256 mismatch ({name}): expected {expected}, got {actual}")
        results[name] = {"path": str(path), "sha256": actual, "verified": True}
    return results


def map_isaac_to_sm_16(x: torch.Tensor) -> torch.Tensor:
    idx = torch.as_tensor(ISAAC_TO_SM, device=x.device, dtype=torch.long)
    return x.index_select(-1, idx)


def map_sm_to_isaac_16(x: torch.Tensor) -> torch.Tensor:
    idx = torch.as_tensor(SM_TO_ISAAC, device=x.device, dtype=torch.long)
    return x.index_select(-1, idx)


def mirror_joint_isaac_16(x: torch.Tensor) -> torch.Tensor:
    idx = torch.as_tensor(ISAAC_MIRROR_PERM, device=x.device, dtype=torch.long)
    sgn = torch.as_tensor(ISAAC_MIRROR_SIGN, device=x.device, dtype=x.dtype)
    return x.index_select(-1, idx) * sgn


def mirror_action_sm_16(x: torch.Tensor) -> torch.Tensor:
    idx = torch.as_tensor(SM_MIRROR_PERM, device=x.device, dtype=torch.long)
    sgn = torch.as_tensor(SM_MIRROR_SIGN, device=x.device, dtype=x.dtype)
    return x.index_select(-1, idx) * sgn


def mirror_rep_state_42(rep_state: torch.Tensor) -> torch.Tensor:
    """XZ mirror of gencoord rep_state [z(1), g_b(3), v_b(3), w_b(3), qj_isaac(16), vj_isaac(16)]."""
    if rep_state.shape[-1] != 42:
        raise ValueError(f"Expected 42D rep_state, got {tuple(rep_state.shape)}")
    dev, dt = rep_state.device, rep_state.dtype
    z = rep_state[..., 0:1]
    g_b = rep_state[..., 1:4] * torch.tensor([1.0, -1.0, 1.0], device=dev, dtype=dt)
    v_b = rep_state[..., 4:7] * torch.tensor([1.0, -1.0, 1.0], device=dev, dtype=dt)
    w_b = rep_state[..., 7:10] * torch.tensor([-1.0, 1.0, -1.0], device=dev, dtype=dt)
    qj = mirror_joint_isaac_16(rep_state[..., 10:26])
    vj = mirror_joint_isaac_16(rep_state[..., 26:42])
    return torch.cat([z, g_b, v_b, w_b, qj, vj], dim=-1)


def mirror_cmd_5(cmd_5: torch.Tensor) -> torch.Tensor:
    """XZ mirror of [vx, vy, wz, target_height, target_pitch]."""
    if cmd_5.shape[-1] != 5:
        raise ValueError(f"Expected 5D cmd, got {tuple(cmd_5.shape)}")
    sgn = torch.tensor([1.0, -1.0, -1.0, 1.0, 1.0], device=cmd_5.device, dtype=cmd_5.dtype)
    return cmd_5 * sgn


def mirror_proprio_54(proprio_54: torch.Tensor) -> torch.Tensor:
    """XZ mirror of [g_b(3), w_b(3), qj_rel_isaac(16), vj_isaac(16), last_action_sm(16)]."""
    if proprio_54.shape[-1] != 54:
        raise ValueError(f"Expected 54D proprio, got {tuple(proprio_54.shape)}")
    dev, dt = proprio_54.device, proprio_54.dtype
    g_b = proprio_54[..., 0:3] * torch.tensor([1.0, -1.0, 1.0], device=dev, dtype=dt)
    w_b = proprio_54[..., 3:6] * torch.tensor([-1.0, 1.0, -1.0], device=dev, dtype=dt)
    qj = mirror_joint_isaac_16(proprio_54[..., 6:22])
    vj = mirror_joint_isaac_16(proprio_54[..., 22:38])
    la = mirror_action_sm_16(proprio_54[..., 38:54])
    return torch.cat([g_b, w_b, qj, vj, la], dim=-1)


def sm_raw_action_limits_16(
    *, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Authoritative W0 raw action bounds in SM leg-then-wheel order."""
    lo_list: list[float] = []
    hi_list: list[float] = []
    for i, name in enumerate(SM_LEG_ACTION_ORDER):
        c_lo, c_hi = W0_LEG_POS_CLIP[name]
        off = W0_ACTION_OFFSET_SM[i]
        sc = W0_ACTION_SCALE_SM[i]
        r_lo = (c_lo - off) / sc
        r_hi = (c_hi - off) / sc
        lo_list.append(min(r_lo, r_hi))
        hi_list.append(max(r_lo, r_hi))
    # Wheels: [-30/5, +30/5] = [-6, +6]
    lo_list.extend([-6.0] * 4)
    hi_list.extend([6.0] * 4)
    return (
        torch.tensor(lo_list, device=device, dtype=dtype),
        torch.tensor(hi_list, device=device, dtype=dtype),
    )


def sm_proprio_cmd_to_isaac_obs59(
    proprio_54: torch.Tensor,
    cmd_5: torch.Tensor,
    vel_cmd_scales: tuple[float, float, float] = W0_VEL_CMD_SCALES,
    ang_vel_scale: float = W0_ISAAC_ANG_VEL_SCALE,
    joint_vel_scale: float = W0_ISAAC_JOINT_VEL_SCALE,
) -> torch.Tensor:
    """Convert SM deploy tensors to Isaac Lab Pure-5D 59D actor observation layout.

    Matches `scripts/d1_loco/pure_5d_p0/command_sampler_5d.py:assemble_59d_actor_frame`:
      SM proprio_54: [g_b(3), w_b(3), qj_rel_isaac(16; wheels=0), vj_isaac(16), last_action_sm(16)]
      SM cmd_5:      [vx, vy, wz, target_base_height, target_pitch]
      Isaac obs_59:  [w_b*0.25(3), g_b(3), cmd_vel*(2,2,0.25)(3), qj_rel_isaac(16; wheels=0),
                      vj_isaac*0.05(16), last_action_isaac(16), target_base_height(1), target_pitch(1)]
    """
    if proprio_54.shape[-1] != 54 or cmd_5.shape[-1] != 5:
        raise ValueError(f"Expected (...,54) and (...,5), got {tuple(proprio_54.shape)} and {tuple(cmd_5.shape)}")
    scales = torch.tensor(vel_cmd_scales, device=cmd_5.device, dtype=cmd_5.dtype)
    g_b = proprio_54[..., 0:3]
    w_b_obs = proprio_54[..., 3:6] * float(ang_vel_scale)
    qj = proprio_54[..., 6:22].clone()
    qj[..., list(W0_ISAAC_WHEEL_INDICES)] = 0.0
    vj_obs = proprio_54[..., 22:38] * float(joint_vel_scale)
    la_isaac = map_sm_to_isaac_16(proprio_54[..., 38:54])
    vel_scaled = cmd_5[..., 0:3] * scales
    h_p = cmd_5[..., 3:5]
    return torch.cat([w_b_obs, g_b, vel_scaled, qj, vj_obs, la_isaac, h_p], dim=-1)


def isaac_obs59_to_sm_proprio_cmd(
    obs_59: torch.Tensor,
    vel_cmd_scales: tuple[float, float, float] = W0_VEL_CMD_SCALES,
    ang_vel_scale: float = W0_ISAAC_ANG_VEL_SCALE,
    joint_vel_scale: float = W0_ISAAC_JOINT_VEL_SCALE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of `assemble_59d_actor_frame` / `sm_proprio_cmd_to_isaac_obs59`.

    Unscales Isaac Lab Pure-5D actor frame back into physical SM units:
      w_b = obs_59[..., 0:3] / ang_vel_scale   (default 0.25 -> * 4.0 rad/s)
      vj  = obs_59[..., 25:41] / joint_vel_scale (default 0.05 -> * 20.0 rad/s)
    """
    if obs_59.shape[-1] != 59:
        raise ValueError(f"Expected (...,59), got {tuple(obs_59.shape)}")
    scales = torch.tensor(vel_cmd_scales, device=obs_59.device, dtype=obs_59.dtype)
    w_b = obs_59[..., 0:3] / float(ang_vel_scale)
    g_b = obs_59[..., 3:6]
    vel_raw = obs_59[..., 6:9] / scales
    qj = obs_59[..., 9:25].clone()
    qj[..., list(W0_ISAAC_WHEEL_INDICES)] = 0.0
    vj = obs_59[..., 25:41] / float(joint_vel_scale)
    la_sm = map_isaac_to_sm_16(obs_59[..., 41:57])
    h_p = obs_59[..., 57:59]
    proprio_54 = torch.cat([g_b, w_b, qj, vj, la_sm], dim=-1)
    cmd_5 = torch.cat([vel_raw, h_p], dim=-1)
    return proprio_54, cmd_5


def w0_actuator_torques_isaac(
    qj_isaac: torch.Tensor,
    vj_isaac: torch.Tensor,
    action_sm: torch.Tensor,
) -> torch.Tensor:
    """Differentiable exact W0 actuator torque law in Isaac 16D leg-major order.

    No 4:1 `a_w_eff` inversion: takes raw policy action directly.
      Legs:   clip(Kp * (action * scale + offset - q) - Kd * dq, -80, 80)
      Wheels: clip(2.5 * a_w - 0.5 * dq_w, -12, 12)
    """
    dev, dt = action_sm.device, action_sm.dtype
    scale_sm = torch.tensor(W0_ACTION_SCALE_SM, device=dev, dtype=dt)
    offset_sm = torch.tensor(W0_ACTION_OFFSET_SM, device=dev, dtype=dt)
    proc_sm = action_sm * scale_sm + offset_sm
    proc_isaac = map_sm_to_isaac_16(proc_sm)

    kp_leg = (W0_HIP_KP, W0_THIGH_CALF_KP, W0_THIGH_CALF_KP, 0.0)
    kd_leg = (W0_HIP_KD, W0_THIGH_CALF_KD, W0_THIGH_CALF_KD, W0_WHEEL_KD)
    kp = torch.tensor(kp_leg * 4, device=dev, dtype=dt)
    kd = torch.tensor(kd_leg * 4, device=dev, dtype=dt)
    eff = torch.tensor((W0_LEG_EFFORT_LIMIT, W0_LEG_EFFORT_LIMIT, W0_LEG_EFFORT_LIMIT, W0_WHEEL_EFFORT_LIMIT) * 4, device=dev, dtype=dt)

    # For wheels, kp=0 and proc_isaac = 5.0 * a_w, so kd * (proc - vj) = 2.5*a_w - 0.5*dq_w.
    is_wheel = torch.tensor((False, False, False, True) * 4, device=dev)
    tau_leg = kp * (proc_isaac - qj_isaac) - kd * vj_isaac
    tau_wheel = W0_WHEEL_KD * (proc_isaac - vj_isaac)
    tau_raw = torch.where(is_wheel, tau_wheel, tau_leg)
    return torch.clamp(tau_raw, -eff, eff)


def w0_wheel_torque_sm(a_w_sm: torch.Tensor, dq_w_sm: torch.Tensor) -> torch.Tensor:
    return torch.clamp(
        W0_WHEEL_FF_SCALE * a_w_sm - W0_WHEEL_KD * dq_w_sm,
        -W0_WHEEL_EFFORT_LIMIT,
        W0_WHEEL_EFFORT_LIMIT,
    )


@dataclass(frozen=True)
class Native5DDeployContract:
    """Deployment interface contract aligned with AGENTS.md §5 (zero privileged/lock FSM)."""

    actor_proprio_dim: int = 54
    cmd_dim: int = 5
    total_actor_input_dim: int = 59
    action_dim: int = 16
    history_length: int = 1
    actual_height_in_actor: bool = False
    privileged_fz_in_actor: bool = False
    wm_latent_in_actor: bool = False
    ctrl_summary_10_in_actor: bool = False
    enable_wheel_lock_fsm: bool = False

    def validate(self) -> None:
        if (
            self.actor_proprio_dim != 54
            or self.cmd_dim != 5
            or self.total_actor_input_dim != 59
            or self.action_dim != 16
        ):
            raise ValueError("Unapproved deployment dimensions for SM-Native-5D-B0")
        if self.history_length not in (1, 10):
            raise ValueError(f"history_length must be 1 or 10, got {self.history_length}")
        if any(
            (
                self.actual_height_in_actor,
                self.privileged_fz_in_actor,
                self.wm_latent_in_actor,
                self.ctrl_summary_10_in_actor,
                self.enable_wheel_lock_fsm,
            )
        ):
            raise ValueError("Deployment Actor must not contain privileged inputs or wheel-lock FSM")


@dataclass
class WMCredibilityStatus:
    """Tracks L1-L4 WM physical gradient credibility independently from motion metrics."""

    l1_ad_fd_m0: str = "NOT_RUN"
    l2_self_rollout: str = "NOT_RUN"
    l3_physical_fd: str = "NOT_RUN"
    l4_update_transfer: str = "NOT_RUN"
    wm_physical_credibility_verified: bool = False

    def refresh_flag(self) -> bool:
        self.wm_physical_credibility_verified = (
            self.l1_ad_fd_m0 == "PASS"
            and self.l2_self_rollout == "PASS"
            and self.l3_physical_fd == "PASS"
            and self.l4_update_transfer == "PASS"
        )
        return self.wm_physical_credibility_verified

    def assert_can_claim_physical_gradient_credibility(self) -> None:
        if not self.refresh_flag():
            raise PermissionError(
                "WM_PHYSICAL_CREDIBILITY_NOT_VERIFIED: cannot claim trustworthy physical WM gradients "
                f"(L1={self.l1_ad_fd_m0}, L2={self.l2_self_rollout}, "
                f"L3={self.l3_physical_fd}, L4={self.l4_update_transfer}). "
                "Motion metrics alone never certify gradient credibility."
            )

    def to_dict(self) -> dict[str, Any]:
        self.refresh_flag()
        return asdict(self)


@dataclass
class SuperMimicAccountingV2:
    """Separates formal training updates from L4 temporary perturbation probes and charges train+eval."""

    phase_id: str = "M0_CPU_PREP"
    physics_engine: str = "mjlab_1.6.0_mujoco_warp_4.0.1"
    real_env_steps_train: int = 0
    real_env_steps_eval: int = 0
    l3_fd_probe_env_steps: int = 0
    imagined_rollout_steps: int = 0
    formal_wm_updates: int = 0
    formal_actor_updates: int = 0
    formal_critic_mb_steps: int = 0
    l4_probe_param_steps: int = 0
    outer_wall_s: float = 0.0
    failed_run_wall_s: float = 0.0
    gpu_launches: int = 0
    hardware_runs: int = 0
    credibility: WMCredibilityStatus = field(default_factory=WMCredibilityStatus)

    @property
    def total_real_env_steps(self) -> int:
        return int(self.real_env_steps_train + self.real_env_steps_eval + self.l3_fd_probe_env_steps)

    @property
    def total_physics_substeps(self) -> int:
        return int(self.total_real_env_steps * DECIMATION)

    @property
    def total_wall_s(self) -> float:
        return float(self.outer_wall_s + self.failed_run_wall_s)

    def validate(self) -> None:
        for fld in (
            "real_env_steps_train",
            "real_env_steps_eval",
            "l3_fd_probe_env_steps",
            "imagined_rollout_steps",
            "formal_wm_updates",
            "formal_actor_updates",
            "formal_critic_mb_steps",
            "l4_probe_param_steps",
            "gpu_launches",
            "hardware_runs",
        ):
            if int(getattr(self, fld)) < 0:
                raise ValueError(f"Negative accounting field {fld}")
        if self.outer_wall_s < 0.0 or self.failed_run_wall_s < 0.0:
            raise ValueError("Negative wall clock accounting")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        d = asdict(self)
        d["total_real_env_steps"] = self.total_real_env_steps
        d["total_physics_substeps"] = self.total_physics_substeps
        d["total_wall_s"] = self.total_wall_s
        d["credibility"] = self.credibility.to_dict()
        return d


UNIFIED_M3A_LEDGER_SCHEMA = "d1-sm-native-5d-m3a-ledger-v1"
M3A_ENV_STEP_BUCKETS: tuple[str, ...] = (
    "b0_physx_retest_env_steps",
    "real_env_steps_train",
    "sensor_trust_env_steps",
    "mjlab_eval_env_steps",
    "l3_fd_probe_env_steps",
    "l4_probe_env_steps",
    "b1_physx_eval_env_steps",
    "failed_env_steps",
)


def make_empty_m3a_ledger() -> dict[str, Any]:
    """Create a fresh cross-launch unified M3A ledger (train + eval + L3 + L4 + PhysX + failed)."""
    d: dict[str, Any] = {
        "schema": UNIFIED_M3A_LEDGER_SCHEMA,
        "gpu_launches": 0,
        "outer_wall_s": 0.0,
        "failed_run_wall_s": 0.0,
    }
    for k in M3A_ENV_STEP_BUCKETS:
        d[k] = 0
    d.update(
        {
            "total_real_env_steps": 0,
            "total_physics_substeps": 0,
            "imagined_rollout_steps": 0,
            "formal_wm_updates": 0,
            "formal_actor_updates": 0,
            "formal_critic_mb_steps": 0,
            "l4_probe_param_steps": 0,
            "hardware_runs": 0,
            "b0_physx_retest": "NOT_RUN",
            "b1_mjlab_diag": "NOT_RUN",
            "b1_physx_eval": "NOT_RUN",
            "launches": [],
        }
    )
    return d


def sync_unified_m3a_ledger_totals(ledger: dict[str, Any]) -> dict[str, Any]:
    """Recompute total_real_env_steps & total_physics_substeps strictly from all 8 additive buckets."""
    for k in M3A_ENV_STEP_BUCKETS:
        ledger.setdefault(k, 0)
    total = sum(int(ledger[k]) for k in M3A_ENV_STEP_BUCKETS)
    ledger["total_real_env_steps"] = int(total)
    ledger["total_physics_substeps"] = int(total) * DECIMATION
    return ledger
