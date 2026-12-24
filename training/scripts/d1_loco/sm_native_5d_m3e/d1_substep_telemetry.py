"""Read-only 200 Hz substep telemetry archiver & strictly separated 3-channel contact-event taxonomy.

Strictly diagnostic (post-hoc paired sensitivity prep): NEVER fed into Actor, Critic, or World Model.
Zero M4 innovations (no Saltation Matrix, no gradient gating, no new reward).

Three strictly disjoint event channels (NEVER merged into one class):
1. `contact_order_swap`   (接触换序): touchdown/liftoff sequence order inversions across wheels.
2. `touchdown_time_shift` (触地时移): timing shift delta_ms ONLY for order-preserved matching events.
3. `roll_slip_transition` (滚滑转换): grounded stick<->slip transitions via contact-patch velocity & friction ratio.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .d1_phys_model import D1_CONTACT_BODIES, D1_CONTACT_GROUPS

WHEEL_NAMES: tuple[str, ...] = D1_CONTACT_BODIES  # ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
WHEEL_ISAAC_INDICES: tuple[int, ...] = (3, 7, 11, 15)
SUBSTEP_DT_S: float = 0.005
SUBSTEP_DT_MS: float = 5.0

TELEMETRY_SCHEMA = "d1-m3e1-substep-200hz-telemetry-v1"
TELEMETRY_KEYS: tuple[str, ...] = (
    "qpos",
    "qvel",
    "root_pos_w",
    "root_quat_w",
    "root_lin_vel_w",
    "root_ang_vel_w",
    "root_lin_vel_b",
    "root_ang_vel_b",
    "joint_pos_true_isaac",
    "joint_vel_isaac",
    "qfrc_actuator_isaac",
    "wheel_body_pos_w",
    "wheel_body_lin_vel_w",
    "wheel_body_ang_vel_w",
    "raw_action_sm",
    "clipped_action_sm",
    "proc_target_isaac",
    "command_5d",
    "sim_ctx",
    "contact_found",
    "contact_pos_w",
    "contact_force_w",
    "contact_torque_c_w",
    "link_origin_w",
    "contact_moment_origin_w",
    "nonwheel_fz_n",
)


class D1SubstepTelemetryRecorder:
    """In-memory 200 Hz substep archive for a subset of envs (atomic `.npz` export)."""

    def __init__(self, env_indices: list[int] | np.ndarray, *, dt_s: float = SUBSTEP_DT_S) -> None:
        self.env_indices = np.asarray(env_indices, dtype=np.int64).reshape(-1)
        if self.env_indices.size == 0:
            raise ValueError("env_indices must be non-empty")
        self.num_tracked = int(self.env_indices.size)
        self.dt_s = float(dt_s)
        self._buf: dict[str, list[np.ndarray]] = {k: [] for k in TELEMETRY_KEYS}
        self._steps: list[int] = []
        self._substep_slots: list[int] = []

    def _to_np(self, x: Any, dtype: Any = np.float32) -> np.ndarray:
        if hasattr(x, "detach"):
            arr = x.detach().cpu().numpy()
        else:
            arr = np.asarray(x)
        return np.asarray(arr, dtype=dtype)

    def record_substep(
        self,
        *,
        step_idx: int,
        substep_slot: int,
        qpos: Any,
        qvel: Any,
        root_pos_w: Any,
        root_quat_w: Any,
        root_lin_vel_w: Any,
        root_ang_vel_w: Any,
        root_lin_vel_b: Any,
        root_ang_vel_b: Any,
        joint_pos_true_isaac: Any,
        joint_vel_isaac: Any,
        qfrc_actuator_isaac: Any,
        wheel_body_pos_w: Any,
        wheel_body_lin_vel_w: Any,
        wheel_body_ang_vel_w: Any,
        raw_action_sm: Any,
        clipped_action_sm: Any,
        proc_target_isaac: Any,
        command_5d: Any,
        sim_ctx: Any,
        contact_found: Any,
        contact_pos_w: Any,
        contact_force_w: Any,
        contact_torque_c_w: Any,
        link_origin_w: Any,
        contact_moment_origin_w: Any,
        nonwheel_fz_n: Any,
    ) -> None:
        E = self.num_tracked
        expected: dict[str, tuple[Any, tuple[int, ...], Any]] = {
            "qpos": (qpos, (E, 23), np.float32),
            "qvel": (qvel, (E, 22), np.float32),
            "root_pos_w": (root_pos_w, (E, 3), np.float32),
            "root_quat_w": (root_quat_w, (E, 4), np.float32),
            "root_lin_vel_w": (root_lin_vel_w, (E, 3), np.float32),
            "root_ang_vel_w": (root_ang_vel_w, (E, 3), np.float32),
            "root_lin_vel_b": (root_lin_vel_b, (E, 3), np.float32),
            "root_ang_vel_b": (root_ang_vel_b, (E, 3), np.float32),
            "joint_pos_true_isaac": (joint_pos_true_isaac, (E, 16), np.float32),
            "joint_vel_isaac": (joint_vel_isaac, (E, 16), np.float32),
            "qfrc_actuator_isaac": (qfrc_actuator_isaac, (E, 16), np.float32),
            "wheel_body_pos_w": (wheel_body_pos_w, (E, 4, 3), np.float32),
            "wheel_body_lin_vel_w": (wheel_body_lin_vel_w, (E, 4, 3), np.float32),
            "wheel_body_ang_vel_w": (wheel_body_ang_vel_w, (E, 4, 3), np.float32),
            "raw_action_sm": (raw_action_sm, (E, 16), np.float32),
            "clipped_action_sm": (clipped_action_sm, (E, 16), np.float32),
            "proc_target_isaac": (proc_target_isaac, (E, 16), np.float32),
            "command_5d": (command_5d, (E, 5), np.float32),
            "sim_ctx": (sim_ctx, (E, 4), np.float32),
            "contact_found": (contact_found, (E, 5), np.float32),
            "contact_pos_w": (contact_pos_w, (E, 5, 3), np.float32),
            "contact_force_w": (contact_force_w, (E, 5, 3), np.float32),
            "contact_torque_c_w": (contact_torque_c_w, (E, 5, 3), np.float32),
            "link_origin_w": (link_origin_w, (E, 5, 3), np.float32),
            "contact_moment_origin_w": (contact_moment_origin_w, (E, 5, 3), np.float32),
            "nonwheel_fz_n": (nonwheel_fz_n, (E,), np.float32),
        }
        for key, (val, shape, dt) in expected.items():
            arr = self._to_np(val, dt)
            if arr.shape != shape:
                raise ValueError(f"Telemetry field {key!r} expected shape {shape}, got {arr.shape}")
            self._buf[key].append(arr.copy())
        self._steps.append(int(step_idx))
        self._substep_slots.append(int(substep_slot))

    @property
    def num_substeps(self) -> int:
        return len(self._steps)

    def to_arrays(self) -> dict[str, np.ndarray]:
        if self.num_substeps == 0:
            raise RuntimeError("No 200 Hz substeps recorded")
        out: dict[str, np.ndarray] = {
            "env_indices": self.env_indices,
            "step_idx": np.asarray(self._steps, dtype=np.int32),
            "substep_slot": np.asarray(self._substep_slots, dtype=np.int8),
            "dt_s": np.asarray(self.dt_s, dtype=np.float64),
        }
        for k in TELEMETRY_KEYS:
            out[k] = np.stack(self._buf[k], axis=0)  # (T, E, ...)
        return out

    def save_npz_atomic(self, npz_path: Path, meta_path: Path | None = None) -> dict[str, Any]:
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        arrays = self.to_arrays()
        tmp = npz_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(npz_path)
        meta = {
            "schema": TELEMETRY_SCHEMA,
            "wheel_names": list(WHEEL_NAMES),
            "contact_groups": list(D1_CONTACT_GROUPS),
            "num_substeps": int(self.num_substeps),
            "num_tracked_envs": int(self.num_tracked),
            "dt_s": self.dt_s,
            "sampling_hz": round(1.0 / self.dt_s, 3),
            "joint_pos_true_unmasked": True,
            "diagnostic_only_never_in_actor_or_wm": True,
            "keys_shapes": {k: list(v.shape) for k, v in arrays.items()},
            "keys_dtypes": {k: str(v.dtype) for k, v in arrays.items()},
        }
        if meta_path is not None:
            meta_tmp = meta_path.with_suffix(".json.tmp")
            meta_tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            meta_tmp.replace(meta_path)
        return meta


def _extract_env_contact_events(
    contact_force_w: np.ndarray,
    contact_pos_w: np.ndarray,
    link_origin_w: np.ndarray,
    wheel_lin_vel_w: np.ndarray,
    wheel_ang_vel_w: np.ndarray,
    *,
    fz_thresh_n: float = 5.0,
    v_slip_thresh_m_s: float = 0.05,
    mu: float = 1.0,
    rho_slip_thresh: float = 0.95,
    dt_ms: float = SUBSTEP_DT_MS,
) -> dict[str, Any]:
    """Extract raw single-env touchdown, liftoff, and grounded roll-slip events."""
    T = contact_force_w.shape[0]
    fz = contact_force_w[:, :4, 2]
    grounded = fz > float(fz_thresh_n)

    touchdowns: list[dict[str, Any]] = []
    liftoffs: list[dict[str, Any]] = []
    roll_slip_transitions: list[dict[str, Any]] = []
    grounded_substeps = 0
    slipping_substeps = 0

    for wi, wname in enumerate(WHEEL_NAMES):
        prev_g = bool(grounded[0, wi])
        prev_slip: bool | None = None
        if prev_g:
            r = contact_pos_w[0, wi] - link_origin_w[0, wi]
            vp = wheel_lin_vel_w[0, wi] + np.cross(wheel_ang_vel_w[0, wi], r)
            v_xy = float(np.linalg.norm(vp[:2]))
            f_xy = float(np.linalg.norm(contact_force_w[0, wi, :2]))
            rho = f_xy / max(float(mu) * float(fz[0, wi]), 1e-6)
            prev_slip = (v_xy >= v_slip_thresh_m_s) or (rho >= rho_slip_thresh)
            grounded_substeps += 1
            slipping_substeps += int(prev_slip)

        for t in range(1, T):
            cur_g = bool(grounded[t, wi])
            if (not prev_g) and cur_g:
                touchdowns.append({
                    "substep": int(t),
                    "time_ms": round(float(t * dt_ms), 3),
                    "wheel": wname,
                    "wheel_idx": wi,
                    "fz_n": round(float(fz[t, wi]), 3),
                    "vz_pre_m_s": round(float(wheel_lin_vel_w[t - 1, wi, 2]), 4),
                })
                prev_slip = None
            elif prev_g and (not cur_g):
                liftoffs.append({
                    "substep": int(t),
                    "time_ms": round(float(t * dt_ms), 3),
                    "wheel": wname,
                    "wheel_idx": wi,
                })
                prev_slip = None
            elif prev_g and cur_g:
                r = contact_pos_w[t, wi] - link_origin_w[t, wi]
                vp = wheel_lin_vel_w[t, wi] + np.cross(wheel_ang_vel_w[t, wi], r)
                v_xy = float(np.linalg.norm(vp[:2]))
                f_xy = float(np.linalg.norm(contact_force_w[t, wi, :2]))
                rho = f_xy / max(float(mu) * float(fz[t, wi]), 1e-6)
                cur_slip = (v_xy >= v_slip_thresh_m_s) or (rho >= rho_slip_thresh)
                grounded_substeps += 1
                slipping_substeps += int(cur_slip)
                if prev_slip is not None and cur_slip != prev_slip:
                    roll_slip_transitions.append({
                        "substep": int(t),
                        "time_ms": round(float(t * dt_ms), 3),
                        "wheel": wname,
                        "wheel_idx": wi,
                        "direction": "stick_to_slip" if cur_slip else "slip_to_stick",
                        "v_patch_xy_m_s": round(v_xy, 5),
                        "friction_util_rho": round(rho, 4),
                        "fz_n": round(float(fz[t, wi]), 3),
                    })
                prev_slip = cur_slip
            prev_g = cur_g

    touchdowns.sort(key=lambda e: (e["substep"], e["wheel_idx"]))
    liftoffs.sort(key=lambda e: (e["substep"], e["wheel_idx"]))
    roll_slip_transitions.sort(key=lambda e: (e["substep"], e["wheel_idx"]))
    return {
        "touchdowns": touchdowns,
        "liftoffs": liftoffs,
        "touchdown_order": [e["wheel"] for e in touchdowns],
        "liftoff_order": [e["wheel"] for e in liftoffs],
        "roll_slip_transitions": roll_slip_transitions,
        "grounded_substeps": grounded_substeps,
        "slipping_substeps": slipping_substeps,
    }


def classify_single_traj_contact_events_200hz(
    arrays: dict[str, np.ndarray],
    *,
    fz_thresh_n: float = 5.0,
    v_slip_thresh_m_s: float = 0.05,
    mu: float = 1.0,
    rho_slip_thresh: float = 0.95,
) -> dict[str, Any]:
    """Classify 200 Hz contact events across all tracked envs in 3 strictly separated channels."""
    T, E = arrays["contact_force_w"].shape[:2]
    dt_ms = float(arrays.get("dt_s", SUBSTEP_DT_S)) * 1000.0
    per_env = []
    td_count = 0
    lo_count = 0
    rs_count = 0
    for e in range(E):
        ev = _extract_env_contact_events(
            arrays["contact_force_w"][:, e],
            arrays["contact_pos_w"][:, e],
            arrays["link_origin_w"][:, e],
            arrays["wheel_body_lin_vel_w"][:, e],
            arrays["wheel_body_ang_vel_w"][:, e],
            fz_thresh_n=fz_thresh_n,
            v_slip_thresh_m_s=v_slip_thresh_m_s,
            mu=mu,
            rho_slip_thresh=rho_slip_thresh,
            dt_ms=dt_ms,
        )
        td_count += len(ev["touchdowns"])
        lo_count += len(ev["liftoffs"])
        rs_count += len(ev["roll_slip_transitions"])
        per_env.append({
            "env_idx": int(arrays["env_indices"][e]) if "env_indices" in arrays else e,
            "touchdown_order": ev["touchdown_order"],
            "liftoff_order": ev["liftoff_order"],
            "touchdowns": ev["touchdowns"],
            "liftoffs": ev["liftoffs"],
            "roll_slip_transitions": ev["roll_slip_transitions"],
            "grounded_substeps": ev["grounded_substeps"],
            "slipping_substeps": ev["slipping_substeps"],
        })
    return {
        "schema": "d1-m3e1-contact-event-taxonomy-single-v1",
        "channels_strictly_separated": True,
        "thresholds": {
            "fz_thresh_n": fz_thresh_n,
            "v_slip_thresh_m_s": v_slip_thresh_m_s,
            "mu": mu,
            "rho_slip_thresh": rho_slip_thresh,
            "dt_ms": dt_ms,
        },
        "num_substeps": T,
        "num_envs": E,
        "contact_order_swap": {
            "comparison_mode": "SINGLE_TRAJ_SEQUENCE_ONLY_NO_PAIR",
            "swap_count": 0,
            "sequences_recorded": td_count + lo_count,
        },
        "touchdown_time_shift": {
            "comparison_mode": "SINGLE_TRAJ_TIMESTAMPS_ONLY_NO_PAIR",
            "touchdown_count": td_count,
            "liftoff_count": lo_count,
            "shift_count": 0,
        },
        "roll_slip_transition": {
            "transition_count": rs_count,
            "stick_to_slip_count": sum(
                1 for env in per_env for x in env["roll_slip_transitions"] if x["direction"] == "stick_to_slip"
            ),
            "slip_to_stick_count": sum(
                1 for env in per_env for x in env["roll_slip_transitions"] if x["direction"] == "slip_to_stick"
            ),
        },
        "per_env": per_env,
    }


def classify_paired_contact_events_200hz(
    traj_a: dict[str, np.ndarray],
    traj_b: dict[str, np.ndarray],
    *,
    fz_thresh_n: float = 5.0,
    v_slip_thresh_m_s: float = 0.05,
    mu: float = 1.0,
    rho_slip_thresh: float = 0.95,
) -> dict[str, Any]:
    """Compare two paired 200 Hz single-env trajectories in 3 strictly disjoint event channels.

    - `contact_order_swap`: touchdown or liftoff wheel-sequence order differs between A and B.
    - `touchdown_time_shift`: exact `delta_ms = (t_B - t_A) * dt_ms` ONLY for order-preserved pairs
      (NEVER mixes order-swapped sequences into time-shift stats!).
    - `roll_slip_transition`: grounded stick<->slip transitions independent of touchdown/liftoff.
    """
    dt_ms = float(traj_a.get("dt_s", SUBSTEP_DT_S)) * 1000.0
    ea = _extract_env_contact_events(
        traj_a["contact_force_w"],
        traj_a["contact_pos_w"],
        traj_a["link_origin_w"],
        traj_a["wheel_body_lin_vel_w"],
        traj_a["wheel_body_ang_vel_w"],
        fz_thresh_n=fz_thresh_n,
        v_slip_thresh_m_s=v_slip_thresh_m_s,
        mu=mu,
        rho_slip_thresh=rho_slip_thresh,
        dt_ms=dt_ms,
    )
    eb = _extract_env_contact_events(
        traj_b["contact_force_w"],
        traj_b["contact_pos_w"],
        traj_b["link_origin_w"],
        traj_b["wheel_body_lin_vel_w"],
        traj_b["wheel_body_ang_vel_w"],
        fz_thresh_n=fz_thresh_n,
        v_slip_thresh_m_s=v_slip_thresh_m_s,
        mu=mu,
        rho_slip_thresh=rho_slip_thresh,
        dt_ms=dt_ms,
    )

    td_order_swapped = ea["touchdown_order"] != eb["touchdown_order"]
    lo_order_swapped = ea["liftoff_order"] != eb["liftoff_order"]

    # Record contact_order_swap events ONLY where order differs (excluding pure count mismatch of identical prefix? No: same multiset, different order!)
    td_multiset_same = sorted(ea["touchdown_order"]) == sorted(eb["touchdown_order"])
    lo_multiset_same = sorted(ea["liftoff_order"]) == sorted(eb["liftoff_order"])

    order_swaps: list[dict[str, Any]] = []
    if td_order_swapped and td_multiset_same:
        order_swaps.append({"event_kind": "touchdown", "order_a": ea["touchdown_order"], "order_b": eb["touchdown_order"]})
    if lo_order_swapped and lo_multiset_same:
        order_swaps.append({"event_kind": "liftoff", "order_a": ea["liftoff_order"], "order_b": eb["liftoff_order"]})

    # Record touchdown_time_shift ONLY for order-preserved matching sequences (strictly disjoint from swaps).
    shifts: list[dict[str, Any]] = []
    if not td_order_swapped:
        for xa, xb in zip(ea["touchdowns"], eb["touchdowns"], strict=True):
            dt_ev = round(float((xb["substep"] - xa["substep"]) * dt_ms), 3)
            if dt_ev != 0.0:
                shifts.append({
                    "event_kind": "touchdown",
                    "wheel": xa["wheel"],
                    "substep_a": xa["substep"],
                    "substep_b": xb["substep"],
                    "delta_ms": dt_ev,
                })
    if not lo_order_swapped:
        for xa, xb in zip(ea["liftoffs"], eb["liftoffs"], strict=True):
            dt_ev = round(float((xb["substep"] - xa["substep"]) * dt_ms), 3)
            if dt_ev != 0.0:
                shifts.append({
                    "event_kind": "liftoff",
                    "wheel": xa["wheel"],
                    "substep_a": xa["substep"],
                    "substep_b": xb["substep"],
                    "delta_ms": dt_ev,
                })

    rs_a = ea["roll_slip_transitions"]
    rs_b = eb["roll_slip_transitions"]
    return {
        "schema": "d1-m3e1-contact-event-taxonomy-paired-v1",
        "channels_strictly_separated": True,
        "contact_order_swap": {
            "count": len(order_swaps),
            "touchdown_order_swapped": bool(td_order_swapped and td_multiset_same),
            "liftoff_order_swapped": bool(lo_order_swapped and lo_multiset_same),
            "events": order_swaps,
        },
        "touchdown_time_shift": {
            "count": len(shifts),
            "excluded_due_to_order_swap": bool(td_order_swapped or lo_order_swapped),
            "events": shifts,
        },
        "roll_slip_transition": {
            "count_a": len(rs_a),
            "count_b": len(rs_b),
            "delta_count": len(rs_b) - len(rs_a),
            "events_a": rs_a,
            "events_b": rs_b,
        },
        "unmatched_count_mismatch": {
            "touchdown": not td_multiset_same,
            "liftoff": not lo_multiset_same,
        },
    }
