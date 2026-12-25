"""Standalone cumulative budget ledger and wall-clock helpers for D1 M3E-3 reproduction.

This module replaces private research ledgers with a portable, public, file-locked
accounting ledger shared by training and E1/E2/E3 evaluation entry points. It does
not modify training/evaluation mathematics.

Accounting rules:
- Training and evaluation buckets are strictly separate (no cross-borrowing).
- Training caps apply to cumulative GPU launches, environment steps, optimizer updates,
  critic minibatch steps and outer wall; evaluation caps apply to launches, environment
  steps, physics substeps and outer wall.
- Every launch is billed at start (launch count) and incrementally as work is consumed.
- An unfinished training launch found in the ledger (hard stop/SIGKILL) is reconciled
  conservatively: completed progress + one uncertain iteration is charged for environment
  steps, optimizer/critic updates, and its last recorded wall plus an iteration margin.
- Script wall limits are soft deadlines leaving a cleanup reserve; external Watchdog /
  operator thermal protection remains a distinct, separate hard-stop layer (not implemented
  by these scripts).
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import socket
import time
from typing import Any, Callable
from uuid import uuid4

TRAINING_ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = TRAINING_ROOT.parent
DEFAULT_BUDGET_LEDGER = REPO_ROOT / "runs" / "m3e3_repro_budget_ledger.json"
LEDGER_SCHEMA = "d1-m3e3-standalone-budget-ledger-v1"
TRAINING_ENV_STEPS_PER_ITER = 1024
TRAINING_WARMUP_START_ITER = 16  # updates begin at iteration 16
WM_UPDATES_PER_ITER = 2
ACTOR_UPDATES_PER_ITER = 2
CRITIC_MB_STEPS_PER_ITER = 40
FULL_TRAIN_ITERS = 1800
FULL_EVAL_PLAN_STEPS = {
    "eval_builtin_diag": 119232,
    "eval_mjlab_holds": 15500,
    "eval_physx_26sc_holds": 52800,
}
TOTAL_PLANNED_EVAL_ENV_STEPS = sum(FULL_EVAL_PLAN_STEPS.values())  # 187,532
PHYSICS_SUBSTEPS_PER_ENV_STEP = 4
DEFAULT_ABNORMAL_RECOVERY_MAX_WALL_S = 360.0


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def utc_from_epoch(epoch_s: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(epoch_s)))


def _parse_utc_epoch(value: Any) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return float(dt.timestamp())
    except Exception:
        return None


def _finite_nonneg_float(value: Any, default: float = 0.0) -> tuple[float, bool]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default, False
    if not math.isfinite(out) or out < 0.0:
        return default, False
    return out, True


class BudgetCapExceeded(RuntimeError):
    """Raised before/while work would exceed the cumulative contract budget."""


class EvalWallBudgetExceeded(RuntimeError):
    """Script soft wall deadline reached (external Watchdog hard stop is separate)."""

    def __init__(self, message: str, *, elapsed_s: float, max_wall_s: float, cleanup_reserve_s: float) -> None:
        super().__init__(message)
        self.elapsed_s = float(elapsed_s)
        self.max_wall_s = float(max_wall_s)
        self.cleanup_reserve_s = float(cleanup_reserve_s)


class EvalInterrupted(RuntimeError):
    """Controlled interruption (for example SIGTERM) that still preserves accounting."""


class EvalWallBudget:
    """Validate and enforce the script soft deadline inside --max-eval-wall-s.

    The script reserves `cleanup_reserve_s` for environment/renderer/Kit cleanup and
    final state flush. Time spent after the soft deadline is not guaranteed to fit
    in the remaining reserve; external thermal/watchdog supervision is a separate
    authoritative hard-stop mechanism supplied by the operator.
    """

    def __init__(self, *, start_monotonic: float, max_wall_s: float, cleanup_reserve_s: float) -> None:
        self.validate(max_wall_s, cleanup_reserve_s)
        self.start_monotonic = float(start_monotonic)
        self.max_wall_s = float(max_wall_s)
        self.cleanup_reserve_s = float(cleanup_reserve_s)
        self.soft_deadline_elapsed_s = self.max_wall_s - self.cleanup_reserve_s
        self.soft_deadline_monotonic = self.start_monotonic + self.soft_deadline_elapsed_s

    @staticmethod
    def validate(max_wall_s: float, cleanup_reserve_s: float) -> None:
        max_wall = float(max_wall_s)
        reserve = float(cleanup_reserve_s)
        if not (max_wall > 0.0):
            raise ValueError(f"INVALID_EVAL_WALL_BUDGET: max_eval_wall_s={max_wall_s!r} must be > 0")
        if reserve < 0.0:
            raise ValueError(f"INVALID_EVAL_WALL_BUDGET: cleanup_reserve_s={cleanup_reserve_s!r} must be >= 0")
        if max_wall <= reserve:
            raise ValueError(
                "INVALID_EVAL_WALL_BUDGET: max_eval_wall_s="
                f"{max_wall} must strictly exceed cleanup_reserve_s={reserve}"
            )

    @classmethod
    def validate_only(cls, max_wall_s: float, cleanup_reserve_s: float) -> dict[str, Any]:
        cls.validate(max_wall_s, cleanup_reserve_s)
        return {
            "max_eval_wall_s": float(max_wall_s),
            "cleanup_reserve_s": float(cleanup_reserve_s),
            "script_soft_deadline_elapsed_s": float(max_wall_s) - float(cleanup_reserve_s),
            "external_watchdog_hard_stop": "NOT_IMPLEMENTED_BY_SCRIPT",
        }

    def elapsed(self, now_monotonic: float | None = None) -> float:
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        return max(0.0, now - self.start_monotonic)

    def remaining(self, now_monotonic: float | None = None) -> float:
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        return max(0.0, self.soft_deadline_monotonic - now)

    def check(self, now_monotonic: float | None = None, *, where: str = "eval") -> None:
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        if now >= self.soft_deadline_monotonic:
            elapsed = max(0.0, now - self.start_monotonic)
            raise EvalWallBudgetExceeded(
                f"EVAL_WALL_SOFT_DEADLINE_REACHED: {where} elapsed={elapsed:.3f}s "
                f"soft_deadline={self.soft_deadline_elapsed_s:.3f}s "
                f"(max_eval_wall_s={self.max_wall_s:.3f}s, cleanup_reserve_s={self.cleanup_reserve_s:.3f}s)",
                elapsed_s=elapsed,
                max_wall_s=self.max_wall_s,
                cleanup_reserve_s=self.cleanup_reserve_s,
            )

    def snapshot(self) -> dict[str, Any]:
        return {
            "max_eval_wall_s": self.max_wall_s,
            "cleanup_reserve_s": self.cleanup_reserve_s,
            "script_soft_deadline_elapsed_s": self.soft_deadline_elapsed_s,
            "external_watchdog_hard_stop": "NOT_IMPLEMENTED_BY_SCRIPT",
        }


def _default_ledger() -> dict[str, Any]:
    now = utc_now()
    return {
        "schema": LEDGER_SCHEMA,
        "created_at_utc": now,
        "updated_at_utc": now,
        "training": {
            "gpu_launches": 0,
            "outer_wall_s": 0.0,
            "env_steps_train": 0,
            "wm_updates": 0,
            "actor_updates": 0,
            "critic_mb_steps": 0,
            "lineage": None,
            "last_checkpoint": None,
            "last_run_dir": None,
            "active": None,
            "launches": [],
        },
        "evaluation": {
            "gpu_launches": 0,
            "outer_wall_s": 0.0,
            "env_steps_eval": 0,
            "physics_substeps_eval": 0,
            "active": None,
            "launches": [],
        },
        "reconciliation_events": [],
    }


def _validate_nonneg_int(section: dict[str, Any], key: str, where: str) -> None:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"INVALID_LEDGER_COUNTER: {where}.{key}={value!r}")


def _validate_nonneg_wall(section: dict[str, Any], key: str, where: str) -> None:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"INVALID_LEDGER_WALL: {where}.{key}={value!r}")
    section[key] = float(value)


def _ensure_ledger_shape(ledger: dict[str, Any]) -> dict[str, Any]:
    """Validate ledger shape without ever forgiving corrupted billing counters.

    Backward compatibility is intentionally limited to additive, non-billing fields
    (e.g. missing created/last metadata or P2 progress timestamps inside an older
    active record). Missing or malformed sections/counters fail closed instead of
    being reset to zero, which could otherwise erase already-billed consumption.
    """
    if not isinstance(ledger, dict) or ledger.get("schema") != LEDGER_SCHEMA:
        raise ValueError(
            f"UNSUPPORTED_BUDGET_LEDGER_SCHEMA: "
            f"{ledger.get('schema') if isinstance(ledger, dict) else type(ledger)!r}"
        )
    base = _default_ledger()
    int_counters = {
        "training": ("gpu_launches", "env_steps_train", "wm_updates", "actor_updates", "critic_mb_steps"),
        "evaluation": ("gpu_launches", "env_steps_eval", "physics_substeps_eval"),
    }
    for section in ("training", "evaluation"):
        sec = ledger.get(section)
        if not isinstance(sec, dict):
            raise ValueError(f"MISSING_OR_INVALID_LEDGER_SECTION: {section}")
        for key in int_counters[section]:
            if key not in sec:
                raise ValueError(f"MISSING_LEDGER_COUNTER: {section}.{key}")
            _validate_nonneg_int(sec, key, section)
        if "outer_wall_s" not in sec:
            raise ValueError(f"MISSING_LEDGER_COUNTER: {section}.outer_wall_s")
        _validate_nonneg_wall(sec, "outer_wall_s", section)
        if "active" not in sec:
            sec["active"] = None
        elif sec["active"] is not None and not isinstance(sec["active"], dict):
            raise ValueError(f"INVALID_LEDGER_ACTIVE: {section}.active")
        if section == "evaluation" and isinstance(sec.get("active"), dict):
            act = sec["active"]
            for key in ("charged_steps", "charged_substeps"):
                if key in act:
                    _validate_nonneg_int(act, key, "evaluation.active")
            if "charged_wall_s" in act:
                _validate_nonneg_wall(act, "charged_wall_s", "evaluation.active")
            if "max_eval_wall_s" in act:
                mw = act.get("max_eval_wall_s")
                if isinstance(mw, bool) or not isinstance(mw, (int, float)) or not math.isfinite(float(mw)) or float(mw) <= 0.0:
                    raise ValueError(f"INVALID_LEDGER_WALL: evaluation.active.max_eval_wall_s={mw!r}")
        if "launches" not in sec:
            sec["launches"] = []
        elif not isinstance(sec["launches"], list):
            raise ValueError(f"INVALID_LEDGER_LAUNCHES: {section}.launches")
        # Non-billing optional metadata may be absent in older compatible ledgers.
        for key in ("lineage", "last_checkpoint", "last_run_dir"):
            if key in base[section]:
                sec.setdefault(key, copy.deepcopy(base[section][key]))
    ledger.setdefault("created_at_utc", utc_now())
    ledger.setdefault("updated_at_utc", utc_now())
    if "reconciliation_events" not in ledger:
        ledger["reconciliation_events"] = []
    elif not isinstance(ledger["reconciliation_events"], list):
        raise ValueError("INVALID_LEDGER_RECONCILIATION_EVENTS")
    return ledger


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return _default_ledger()
    if not path.is_file():
        raise BudgetCapExceeded(f"BUDGET_LEDGER_CORRUPT: {path} is not a regular file")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise BudgetCapExceeded(
            f"BUDGET_LEDGER_CORRUPT: {path}: {type(exc).__name__}: {exc}"
        ) from exc
    try:
        return _ensure_ledger_shape(raw)
    except Exception as exc:
        raise BudgetCapExceeded(f"BUDGET_LEDGER_CORRUPT: {path}: {exc}") from exc


def _write_json_atomic(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@contextmanager
def _ledger_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _active_process_is_live(active: dict[str, Any]) -> bool:
    try:
        pid = int(active.get("pid", -1))
    except (TypeError, ValueError):
        return False
    if active.get("hostname") != socket.gethostname():
        return False
    return pid != os.getpid() and _pid_alive(pid)


def _conservative_training_charge(active: dict[str, Any]) -> dict[str, Any]:
    start = int(active.get("start_iter", 0))
    planned_end = int(active.get("planned_end_iter", FULL_TRAIN_ITERS))
    last_iter = int(active.get("last_iter", start))
    cp = active.get("latest_checkpoint")
    if isinstance(cp, dict) and cp.get("iteration") is not None:
        last_iter = max(last_iter, int(cp["iteration"]))
    # Charge completed iterations plus one uncertain iteration (hard stop may have
    # occurred mid-iteration), capped at the launch's planned end iteration.
    conservative_end = min(planned_end, max(start, last_iter) + 1)
    billed_iters = max(0, conservative_end - start)
    num_envs = int(active.get("num_envs", TRAINING_ENV_STEPS_PER_ITER))
    env_steps = billed_iters * num_envs
    # Updates begin at iteration 16 (inclusive): count iterations in
    # (start, conservative_end] with iteration >= 16.
    billed_update_iters = max(0, conservative_end - max(start, TRAINING_WARMUP_START_ITER - 1))
    wm_updates = billed_update_iters * WM_UPDATES_PER_ITER
    actor_updates = billed_update_iters * ACTOR_UPDATES_PER_ITER
    critic_mb_steps = billed_update_iters * CRITIC_MB_STEPS_PER_ITER
    last_wall = max(0.0, float(active.get("last_wall_s", 0.0)))
    last_iter_dt = max(0.0, float(active.get("last_iter_duration_s", 0.0)))
    per_launch_cap = float(active.get("watchdog_wall_s", last_wall + max(1.0, 2.0 * last_iter_dt)))
    wall_delta = min(per_launch_cap, last_wall + max(1.0, 2.0 * last_iter_dt))
    return {
        "conservative_end_iter": conservative_end,
        "billed_iters": billed_iters,
        "env_steps_train": env_steps,
        "wm_updates": wm_updates,
        "actor_updates": actor_updates,
        "critic_mb_steps": critic_mb_steps,
        "outer_wall_s": wall_delta,
        "basis": {
            "last_iter": last_iter,
            "latest_checkpoint_iter": int(cp["iteration"]) if isinstance(cp, dict) and cp.get("iteration") is not None else None,
            "uncertain_iterations_billed": 1,
            "last_wall_s": last_wall,
            "last_iter_duration_s": last_iter_dt,
        },
    }


def _reconcile_active_training_unlocked(ledger: dict[str, Any], *, now: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    tr = ledger["training"]
    active = tr.get("active")
    while isinstance(active, dict):
        if _active_process_is_live(active):
            raise BudgetCapExceeded(
                f"ACTIVE_TRAINING_LAUNCH_RUNNING: launch_id={active.get('launch_id')} pid={active.get('pid')}"
            )
        charge = _conservative_training_charge(active)
        tr["env_steps_train"] += int(charge["env_steps_train"])
        tr["wm_updates"] += int(charge["wm_updates"])
        tr["actor_updates"] += int(charge["actor_updates"])
        tr["critic_mb_steps"] += int(charge["critic_mb_steps"])
        tr["outer_wall_s"] = round(float(tr["outer_wall_s"]) + float(charge["outer_wall_s"]), 6)
        cp = active.get("latest_checkpoint")
        if isinstance(cp, dict):
            tr["last_checkpoint"] = copy.deepcopy(cp)
        tr["last_run_dir"] = active.get("out_dir")
        record = copy.deepcopy(active)
        record.update({
            "active": False,
            "status": "ABORTED_RECONCILED_CONSERVATIVE",
            "finalized_at_utc": now,
            "conservative_charge": charge,
        })
        tr["launches"].append(record)
        event = {
            "at_utc": now,
            "kind": "training_hard_stop_conservative_reconciliation",
            "launch_id": active.get("launch_id"),
            "out_dir": active.get("out_dir"),
            "charge": charge,
        }
        ledger["reconciliation_events"].append(event)
        events.append(event)
        tr["active"] = None
        active = tr.get("active")
    return events


def get_resume_binding(ledger_path: Path) -> dict[str, Any] | None:
    """Read-only effective last checkpoint binding without mutating the ledger."""
    path = Path(ledger_path)
    with _ledger_lock(path):
        ledger = _read_json(path)
    tr = ledger["training"]
    active = tr.get("active")
    if isinstance(active, dict):
        cp = active.get("latest_checkpoint")
        if isinstance(cp, dict):
            return copy.deepcopy(cp)
    cp = tr.get("last_checkpoint")
    return copy.deepcopy(cp) if isinstance(cp, dict) else None


def get_ledger_snapshot(ledger_path: Path) -> dict[str, Any]:
    path = Path(ledger_path)
    with _ledger_lock(path):
        return copy.deepcopy(_read_json(path))


def begin_training_launch(
    *,
    ledger_path: Path,
    contract: dict[str, Any],
    out_dir: Path,
    start_iter: int,
    planned_end_iter: int,
    watchdog_wall_s: float,
    cfg_sha256: str,
    contract_sha256: str,
    stage: str,
    seed: int = 101,
    num_envs: int = TRAINING_ENV_STEPS_PER_ITER,
    resume_checkpoint: dict[str, Any] | None = None,
    resume_file_sha256: str | None = None,
    allowed_contract_shas: list[str] | None = None,
) -> dict[str, Any]:
    """Reconcile stale launches, bind resume lineage, check caps, and reserve a launch."""
    path = Path(ledger_path)
    now = utc_now()
    out_resolved = str(Path(out_dir).resolve())
    start = int(start_iter)
    planned_end = int(planned_end_iter)
    if not (0 <= start < planned_end):
        raise BudgetCapExceeded(f"INVALID_TRAINING_ITER_RANGE: start={start}, end={planned_end}")
    if start > 0:
        if resume_checkpoint is None or not resume_file_sha256:
            raise BudgetCapExceeded("RESUME_BINDING_REQUIRED: resume checkpoint metadata and SHA-256 are required")
    elif resume_checkpoint is not None or resume_file_sha256 is not None:
        raise BudgetCapExceeded("RESUME_BINDING_INCONSISTENT: fresh launch cannot carry resume metadata")
    if int(seed) != 101:
        raise BudgetCapExceeded(f"SEED_MISMATCH: standalone reproduction requires seed=101, got {seed}")

    allowed_contracts = {str(contract_sha256)}
    for s in allowed_contract_shas or []:
        if s:
            allowed_contracts.add(str(s))

    with _ledger_lock(path):
        ledger = _read_json(path)
        tr = ledger["training"]
        rec_events = _reconcile_active_training_unlocked(ledger, now=now)
        if rec_events:
            # Persist hard-stop conservative billing before any cap check can reject the new launch.
            ledger["updated_at_utc"] = now
            _write_json_atomic(path, ledger)

        lineage = tr.get("lineage")
        expected_lineage = {"stage": str(stage), "config_sha256": str(cfg_sha256), "seed": 101}
        if isinstance(lineage, dict):
            for key, val in expected_lineage.items():
                if lineage.get(key) != val:
                    raise BudgetCapExceeded(
                        f"TRAINING_LINEAGE_MISMATCH: {key} ledger={lineage.get(key)!r} expected={val!r}"
                    )
            if str(lineage.get("contract_sha256")) not in allowed_contracts:
                raise BudgetCapExceeded(
                    f"TRAINING_LINEAGE_CONTRACT_MISMATCH: ledger={lineage.get('contract_sha256')!r} not in allowed lineage"
                )
        else:
            lineage = {**expected_lineage, "contract_sha256": str(contract_sha256)}
            tr["lineage"] = lineage

        if start > 0:
            cp = tr.get("last_checkpoint")
            if not isinstance(cp, dict):
                raise BudgetCapExceeded("RESUME_BINDING_MISSING: no bound last checkpoint in cumulative ledger")
            if str(cp.get("sha256")) != str(resume_file_sha256):
                raise BudgetCapExceeded(
                    f"RESUME_CHECKPOINT_SHA_MISMATCH: ledger={cp.get('sha256')} file={resume_file_sha256}"
                )
            if int(cp.get("iteration", -1)) != start:
                raise BudgetCapExceeded(
                    f"RESUME_CHECKPOINT_ITERATION_MISMATCH: ledger={cp.get('iteration')} requested={start}"
                )
            if str(cp.get("config_sha256")) != str(cfg_sha256):
                raise BudgetCapExceeded("RESUME_CHECKPOINT_CONFIG_SHA_MISMATCH")
            if str(cp.get("contract_sha256")) != str(contract_sha256):
                raise BudgetCapExceeded("RESUME_CHECKPOINT_CONTRACT_SHA_MISMATCH")
            if str(cp.get("run_dir")) != out_resolved:
                raise BudgetCapExceeded(
                    f"RESUME_OUT_DIR_MISMATCH: resume must use original run dir {cp.get('run_dir')!r}, got {out_resolved!r}"
                )
            if resume_checkpoint is not None:
                for key in ("sha256", "iteration", "config_sha256", "contract_sha256"):
                    if key in resume_checkpoint and cp.get(key) != resume_checkpoint.get(key):
                        raise BudgetCapExceeded(f"RESUME_METADATA_MISMATCH: {key}")
        else:
            tr["last_checkpoint"] = None
            tr["last_run_dir"] = out_resolved

        tc = contract["training_budget_caps"]
        planned_env = int(num_envs) * (planned_end - start)
        planned_batches = WM_UPDATES_PER_ITER * (planned_end - max(15, start))
        checks = [
            ("max_train_gpu_launches", int(tr["gpu_launches"]) + 1, int(tc["max_train_gpu_launches"])),
            ("max_train_outer_wall_s_total", float(tr["outer_wall_s"]) + float(watchdog_wall_s), float(tc["max_train_outer_wall_s_total"])),
            ("max_train_auto_env_steps", int(tr["env_steps_train"]) + planned_env, int(tc["max_train_auto_env_steps"])),
            ("max_wm_updates", int(tr["wm_updates"]) + planned_batches, int(tc["max_wm_updates"])),
            ("max_actor_updates", int(tr["actor_updates"]) + planned_batches, int(tc["max_actor_updates"])),
            ("max_critic_mb_steps", int(tr["critic_mb_steps"]) + planned_batches * 20, int(tc["max_critic_mb_steps"])),
        ]
        for name, proposed, cap in checks:
            if proposed > cap + 1e-9:
                raise BudgetCapExceeded(f"TRAINING_BUDGET_CAP_EXCEEDED: {name} proposed={proposed} cap={cap}")
        if float(watchdog_wall_s) > float(tc["max_train_outer_wall_s_per_launch"]):
            raise BudgetCapExceeded(
                f"TRAINING_BUDGET_CAP_EXCEEDED: per-launch wall {watchdog_wall_s} > {tc['max_train_outer_wall_s_per_launch']}"
            )

        launch_id = f"train-{int(time.time())}-{uuid4().hex[:8]}"
        active = {
            "launch_id": launch_id,
            "kind": "training",
            "role": "train",
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "started_at_utc": now,
            "out_dir": out_resolved,
            "start_iter": start,
            "planned_end_iter": planned_end,
            "num_envs": int(num_envs),
            "planned_env_steps": planned_env,
            "planned_batches": planned_batches,
            "watchdog_wall_s": float(watchdog_wall_s),
            "last_iter": start,
            "last_wall_s": 0.0,
            "last_iter_duration_s": 0.0,
            "latest_checkpoint": copy.deepcopy(tr.get("last_checkpoint")) if start > 0 else None,
            "status": "RUNNING",
            "active": True,
        }
        tr["gpu_launches"] = int(tr["gpu_launches"]) + 1
        tr["active"] = active
        tr["last_run_dir"] = out_resolved
        ledger["updated_at_utc"] = now
        _write_json_atomic(path, ledger)
        return {
            "launch_id": launch_id,
            "ledger_path": str(path),
            "lineage": copy.deepcopy(lineage),
            "totals_before": {
                "gpu_launches": int(tr["gpu_launches"]) - 1,
                "env_steps_train": int(tr["env_steps_train"]),
                "outer_wall_s": float(tr["outer_wall_s"]),
                "wm_updates": int(tr["wm_updates"]),
                "actor_updates": int(tr["actor_updates"]),
                "critic_mb_steps": int(tr["critic_mb_steps"]),
            },
            "planned": {"env_steps": planned_env, "batches": planned_batches, "watchdog_wall_s": float(watchdog_wall_s)},
        }


def update_training_progress(
    ledger_path: Path,
    launch_id: str,
    *,
    iteration: int,
    wall_s: float,
    iter_duration_s: float,
) -> None:
    path = Path(ledger_path)
    with _ledger_lock(path):
        ledger = _read_json(path)
        tr = ledger["training"]
        active = tr.get("active")
        if not isinstance(active, dict) or active.get("launch_id") != launch_id:
            raise BudgetCapExceeded(f"TRAINING_ACTIVE_LAUNCH_MISMATCH: {launch_id}")
        active["last_iter"] = max(int(active.get("last_iter", 0)), int(iteration))
        active["last_wall_s"] = max(float(active.get("last_wall_s", 0.0)), float(wall_s))
        active["last_iter_duration_s"] = max(0.0, float(iter_duration_s))
        ledger["updated_at_utc"] = utc_now()
        _write_json_atomic(path, ledger)


def record_training_checkpoint(
    ledger_path: Path,
    launch_id: str,
    *,
    checkpoint_path: Path,
    sha256: str,
    iteration: int,
    config_sha256: str,
    contract_sha256: str,
) -> dict[str, Any]:
    path = Path(ledger_path)
    cp_path = Path(checkpoint_path).resolve()
    if "emergency" in cp_path.name:
        return {"recorded": False, "reason": "EMERGENCY_CHECKPOINT_NOT_RESUMABLE"}
    with _ledger_lock(path):
        ledger = _read_json(path)
        tr = ledger["training"]
        active = tr.get("active")
        if not isinstance(active, dict) or active.get("launch_id") != launch_id:
            raise BudgetCapExceeded(f"TRAINING_ACTIVE_LAUNCH_MISMATCH: {launch_id}")
        cp = {
            "path": str(cp_path),
            "sha256": str(sha256),
            "iteration": int(iteration),
            "config_sha256": str(config_sha256),
            "contract_sha256": str(contract_sha256),
            "run_dir": active["out_dir"],
            "recorded_at_utc": utc_now(),
        }
        cur = active.get("latest_checkpoint")
        if not isinstance(cur, dict) or int(iteration) >= int(cur.get("iteration", -1)):
            active["latest_checkpoint"] = cp
            tr["last_checkpoint"] = copy.deepcopy(cp)
        active["last_iter"] = max(int(active.get("last_iter", 0)), int(iteration))
        ledger["updated_at_utc"] = utc_now()
        _write_json_atomic(path, ledger)
        return {"recorded": True, **cp}


def finalize_training_launch(
    ledger_path: Path,
    launch_id: str,
    *,
    status: str,
    env_steps_delta: int | None = None,
    wm_updates_delta: int | None = None,
    actor_updates_delta: int | None = None,
    critic_mb_steps_delta: int | None = None,
    wall_delta_s: float | None = None,
    error: str | None = None,
    cleanup: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Finalize an active launch with actual deltas, or conservative fallback if deltas absent."""
    path = Path(ledger_path)
    now = utc_now()
    with _ledger_lock(path):
        ledger = _read_json(path)
        tr = ledger["training"]
        active = tr.get("active")
        if not isinstance(active, dict):
            return {"already_inactive": True, **tr}
        if active.get("launch_id") != launch_id:
            raise BudgetCapExceeded(f"TRAINING_ACTIVE_LAUNCH_MISMATCH: {launch_id}")
        conservative = env_steps_delta is None
        if conservative:
            charge = _conservative_training_charge(active)
            env_d = int(charge["env_steps_train"])
            wm_d = int(charge["wm_updates"])
            ar_d = int(charge["actor_updates"])
            cr_d = int(charge["critic_mb_steps"])
            wall_d = float(charge["outer_wall_s"])
        else:
            charge = None
            env_d = max(0, int(env_steps_delta))
            wm_d = max(0, int(wm_updates_delta or 0))
            ar_d = max(0, int(actor_updates_delta or 0))
            cr_d = max(0, int(critic_mb_steps_delta or 0))
            wall_d = max(0.0, float(wall_delta_s or 0.0))
        tr["env_steps_train"] += env_d
        tr["wm_updates"] += wm_d
        tr["actor_updates"] += ar_d
        tr["critic_mb_steps"] += cr_d
        tr["outer_wall_s"] = round(float(tr["outer_wall_s"]) + wall_d, 6)
        cp = active.get("latest_checkpoint")
        if isinstance(cp, dict):
            tr["last_checkpoint"] = copy.deepcopy(cp)
        tr["last_run_dir"] = active.get("out_dir")
        record = copy.deepcopy(active)
        record.update({
            "active": False,
            "status": str(status),
            "finalized_at_utc": now,
            "error": error,
            "cleanup": cleanup or {},
            "deltas": {
                "env_steps_train": env_d,
                "wm_updates": wm_d,
                "actor_updates": ar_d,
                "critic_mb_steps": cr_d,
                "outer_wall_s": round(wall_d, 6),
            },
            "conservative_fallback_used": bool(conservative),
        })
        if charge is not None:
            record["conservative_charge"] = charge
            ledger["reconciliation_events"].append({
                "at_utc": now,
                "kind": "training_finalize_conservative_fallback",
                "launch_id": launch_id,
                "charge": charge,
            })
        tr["launches"].append(record)
        tr["active"] = None
        ledger["updated_at_utc"] = now
        _write_json_atomic(path, ledger)
        return {
            "launch_id": launch_id,
            "status": str(status),
            "deltas": record["deltas"],
            "totals": copy.deepcopy(tr),
        }


def _settle_abnormal_eval_wall(active: dict[str, Any], *, now_epoch: float) -> dict[str, Any]:
    """Conservatively settle wall time for an abandoned evaluation launch (P2).

    - Never reduces already-billed wall time and never bills the same time twice.
    - Uses persisted UTC start/progress epochs to estimate elapsed wall, capped by
      the launch's max_eval_wall_s.
    - Clock rollback, missing/unparseable/old-schema timestamps, or invalid values
      fall back to billing the full max_eval_wall_s (never under-bill).
    """
    max_wall, max_wall_ok = _finite_nonneg_float(
        active.get("max_eval_wall_s", DEFAULT_ABNORMAL_RECOVERY_MAX_WALL_S),
        DEFAULT_ABNORMAL_RECOVERY_MAX_WALL_S,
    )
    if not max_wall_ok or max_wall <= 0.0:
        max_wall = DEFAULT_ABNORMAL_RECOVERY_MAX_WALL_S
    already, already_ok = _finite_nonneg_float(active.get("charged_wall_s", 0.0), 0.0)
    clock_anomaly = not already_ok

    started_epoch_raw = active.get("started_epoch_s")
    started_epoch = None
    started_source = None
    if started_epoch_raw is not None:
        try:
            val = float(started_epoch_raw)
            if math.isfinite(val):
                started_epoch = val
                started_source = "started_epoch_s"
        except (TypeError, ValueError):
            started_epoch = None
    if started_epoch is None:
        parsed = _parse_utc_epoch(active.get("started_at_utc"))
        if parsed is not None:
            started_epoch = parsed
            started_source = "started_at_utc_legacy_iso"

    last_progress_epoch = None
    if active.get("last_progress_epoch_s") is not None:
        try:
            val = float(active.get("last_progress_epoch_s"))
            if math.isfinite(val) and val >= 0.0:
                last_progress_epoch = val
        except (TypeError, ValueError):
            last_progress_epoch = None
    if last_progress_epoch is None:
        last_progress_epoch = _parse_utc_epoch(active.get("last_progress_at_utc"))

    utc_elapsed = None
    basis = "CONSERVATIVE_FULL_MAX_WALL_FALLBACK"
    if started_epoch is None:
        clock_anomaly = True
        basis = "MISSING_OR_UNPARSEABLE_START_EPOCH_FULL_MAX_WALL_FALLBACK"
    elif now_epoch + 1e-6 < started_epoch:
        clock_anomaly = True
        basis = "CLOCK_ROLLBACK_OR_FUTURE_START_FULL_MAX_WALL_FALLBACK"
    elif last_progress_epoch is not None and last_progress_epoch + 1e-6 < started_epoch:
        clock_anomaly = True
        basis = "INCONSISTENT_PROGRESS_BEFORE_START_FULL_MAX_WALL_FALLBACK"
    elif last_progress_epoch is not None and now_epoch + 1e-6 < last_progress_epoch:
        clock_anomaly = True
        basis = "CLOCK_ROLLBACK_BEFORE_LAST_PROGRESS_FULL_MAX_WALL_FALLBACK"
    else:
        utc_elapsed = max(0.0, float(now_epoch) - float(started_epoch))
        basis = "UTC_START_TO_RECOVERY_CAPPED_BY_MAX_WALL"

    if clock_anomaly:
        target_total_wall = max_wall
        utc_elapsed = None
    else:
        target_total_wall = min(max_wall, max(already, float(utc_elapsed or 0.0)))
    # Never re-bill already charged wall time; settlement is capped by max_eval_wall_s.
    recovered_charge = max(0.0, min(max_wall, target_total_wall) - already)
    return {
        "already_charged_wall_s": round(already, 6),
        "max_eval_wall_s": round(max_wall, 6),
        "recovered_wall_charge_s": round(recovered_charge, 6),
        "recovered_total_wall_s": round(already + recovered_charge, 6),
        "utc_elapsed_s": round(float(utc_elapsed), 6) if utc_elapsed is not None else None,
        "clock_anomaly": bool(clock_anomaly),
        "started_epoch_s": started_epoch,
        "started_epoch_source": started_source,
        "last_progress_epoch_s": last_progress_epoch,
        "recovery_epoch_s": round(float(now_epoch), 6),
        "basis": basis,
    }


def _reconcile_stale_eval_unlocked(ledger: dict[str, Any], *, now: str, now_epoch: float | None = None) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    ev = ledger["evaluation"]
    if now_epoch is None:
        now_epoch = time.time()
    active = ev.get("active")
    while isinstance(active, dict):
        if _active_process_is_live(active):
            raise BudgetCapExceeded(
                f"ACTIVE_EVALUATION_LAUNCH_RUNNING: launch_id={active.get('launch_id')} pid={active.get('pid')}"
            )
        settlement = _settle_abnormal_eval_wall(active, now_epoch=float(now_epoch))
        ev["outer_wall_s"] = round(float(ev["outer_wall_s"]) + float(settlement["recovered_wall_charge_s"]), 6)
        record = copy.deepcopy(active)
        record.update({
            "active": False,
            "status": "ABANDONED_RECONCILED",
            "finalized_at_utc": now,
            "wall_recovery": settlement,
            "note": "Incremental steps/wall preserved; abnormal-exit wall settled conservatively (P2).",
        })
        ev["launches"].append(record)
        event = {
            "at_utc": now,
            "kind": "evaluation_abnormal_exit_wall_reconciliation",
            "launch_id": active.get("launch_id"),
            "role": active.get("role"),
            "out_dir": active.get("out_dir"),
            "charged_steps": int(active.get("charged_steps", 0) or 0),
            "recovered_wall_charge_s": settlement["recovered_wall_charge_s"],
            "recovered_total_wall_s": settlement["recovered_total_wall_s"],
            "already_charged_wall_s": settlement["already_charged_wall_s"],
            "max_eval_wall_s": settlement["max_eval_wall_s"],
            "utc_elapsed_s": settlement["utc_elapsed_s"],
            "clock_anomaly": settlement["clock_anomaly"],
            "started_epoch_s": settlement["started_epoch_s"],
            "started_epoch_source": settlement["started_epoch_source"],
            "last_progress_epoch_s": settlement["last_progress_epoch_s"],
            "recovery_epoch_s": settlement["recovery_epoch_s"],
            "basis": settlement["basis"],
        }
        ledger["reconciliation_events"].append(event)
        events.append(event)
        ev["active"] = None
        active = ev.get("active")
    return events


def begin_eval_launch(
    *,
    ledger_path: Path,
    contract: dict[str, Any],
    role: str,
    out_dir: Path,
    planned_steps: int,
    max_eval_wall_s: float,
) -> dict[str, Any]:
    path = Path(ledger_path)
    planned = int(planned_steps)
    if planned <= 0:
        raise BudgetCapExceeded(f"INVALID_EVAL_PLANNED_STEPS: {planned_steps}")
    with _ledger_lock(path):
        ledger = _read_json(path)
        ev = ledger["evaluation"]
        # Measure recovery time inside the lock so lock wait cannot shorten any
        # conservative wall settlement for a previously abandoned launch.
        recovery_epoch = time.time()
        recovery_now = utc_from_epoch(recovery_epoch)
        rec_events = _reconcile_stale_eval_unlocked(ledger, now=recovery_now, now_epoch=recovery_epoch)
        if rec_events:
            # Persist abnormal-exit settlement before cap checks can reject the new launch.
            ledger["updated_at_utc"] = recovery_now
            _write_json_atomic(path, ledger)
        ec = contract["evaluation_budget_caps"]
        max_steps = int(ec["max_eval_env_steps_total"])
        max_substeps = int(ec["max_eval_physics_substeps_total"])
        max_launches = int(ec["max_eval_gpu_launches"])
        max_wall_total = float(ec["max_eval_outer_wall_s_total"])
        proposed_steps = int(ev["env_steps_eval"]) + planned
        proposed_substeps = int(ev["physics_substeps_eval"]) + planned * PHYSICS_SUBSTEPS_PER_ENV_STEP
        proposed_wall = float(ev["outer_wall_s"]) + float(max_eval_wall_s)
        checks = [
            ("max_eval_gpu_launches", int(ev["gpu_launches"]) + 1, max_launches),
            ("max_eval_env_steps_total", proposed_steps, max_steps),
            ("max_eval_physics_substeps_total", proposed_substeps, max_substeps),
            ("max_eval_outer_wall_s_total", proposed_wall, max_wall_total),
        ]
        for name, proposed, cap in checks:
            if proposed > cap + 1e-9:
                raise BudgetCapExceeded(f"EVAL_BUDGET_CAP_EXCEEDED: {name} proposed={proposed} cap={cap}")
        start_epoch = time.time()
        start_now = utc_from_epoch(start_epoch)
        launch_id = f"eval-{role}-{int(start_epoch)}-{uuid4().hex[:8]}"
        active = {
            "launch_id": launch_id,
            "kind": "evaluation",
            "role": str(role),
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "started_at_utc": start_now,
            "started_epoch_s": float(start_epoch),
            "last_progress_at_utc": None,
            "last_progress_epoch_s": None,
            "out_dir": str(Path(out_dir).resolve()),
            "planned_steps": planned,
            "max_eval_wall_s": float(max_eval_wall_s),
            "charged_steps": 0,
            "charged_substeps": 0,
            "charged_wall_s": 0.0,
            "status": "RUNNING",
            "active": True,
        }
        ev["gpu_launches"] = int(ev["gpu_launches"]) + 1
        ev["active"] = active
        ledger["updated_at_utc"] = start_now
        _write_json_atomic(path, ledger)
        return {
            "launch_id": launch_id,
            "ledger_path": str(path),
            "role": str(role),
            "planned_steps": planned,
            "totals_before": {
                "gpu_launches": int(ev["gpu_launches"]) - 1,
                "env_steps_eval": int(ev["env_steps_eval"]),
                "physics_substeps_eval": int(ev["physics_substeps_eval"]),
                "outer_wall_s": float(ev["outer_wall_s"]),
            },
        }


def record_eval_progress(
    ledger_path: Path,
    launch_id: str,
    *,
    steps_delta: int,
    substeps_delta: int,
    elapsed_wall_s: float,
) -> dict[str, Any]:
    path = Path(ledger_path)
    steps = max(0, int(steps_delta))
    substeps = max(0, int(substeps_delta))
    with _ledger_lock(path):
        ledger = _read_json(path)
        ev = ledger["evaluation"]
        active = ev.get("active")
        if not isinstance(active, dict) or active.get("launch_id") != launch_id:
            raise BudgetCapExceeded(f"EVAL_ACTIVE_LAUNCH_MISMATCH: {launch_id}")
        elapsed = max(0.0, float(elapsed_wall_s))
        wall_delta = max(0.0, elapsed - float(active.get("charged_wall_s", 0.0)))
        active["charged_steps"] = int(active.get("charged_steps", 0)) + steps
        active["charged_substeps"] = int(active.get("charged_substeps", 0)) + substeps
        active["charged_wall_s"] = max(float(active.get("charged_wall_s", 0.0)), elapsed)
        progress_epoch = time.time()
        active["last_progress_epoch_s"] = float(progress_epoch)
        active["last_progress_at_utc"] = utc_from_epoch(progress_epoch)
        ev["env_steps_eval"] = int(ev["env_steps_eval"]) + steps
        ev["physics_substeps_eval"] = int(ev["physics_substeps_eval"]) + substeps
        ev["outer_wall_s"] = round(float(ev["outer_wall_s"]) + wall_delta, 6)
        ledger["updated_at_utc"] = utc_from_epoch(progress_epoch)
        _write_json_atomic(path, ledger)
        totals = {
            "env_steps_eval": int(ev["env_steps_eval"]),
            "physics_substeps_eval": int(ev["physics_substeps_eval"]),
            "outer_wall_s": float(ev["outer_wall_s"]),
        }
    return totals


def finalize_eval_launch(
    ledger_path: Path,
    launch_id: str,
    *,
    status: str,
    wall_s: float,
    cleanup: dict[str, Any] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    path = Path(ledger_path)
    now_epoch = time.time()
    now = utc_from_epoch(now_epoch)
    with _ledger_lock(path):
        ledger = _read_json(path)
        ev = ledger["evaluation"]
        active = ev.get("active")
        if not isinstance(active, dict):
            return {"already_inactive": True, "totals": copy.deepcopy(ev)}
        if active.get("launch_id") != launch_id:
            raise BudgetCapExceeded(f"EVAL_ACTIVE_LAUNCH_MISMATCH: {launch_id}")
        elapsed = max(0.0, float(wall_s))
        wall_delta = max(0.0, elapsed - float(active.get("charged_wall_s", 0.0)))
        ev["outer_wall_s"] = round(float(ev["outer_wall_s"]) + wall_delta, 6)
        record = copy.deepcopy(active)
        if "last_progress_epoch_s" not in record or record.get("last_progress_epoch_s") is None:
            record["last_progress_epoch_s"] = float(now_epoch)
            record["last_progress_at_utc"] = now
        record.update({
            "active": False,
            "status": str(status),
            "finalized_at_utc": now,
            "final_wall_s": round(elapsed, 6),
            "remaining_wall_s": round(wall_delta, 6),
            "cleanup": cleanup or {},
            "error": error,
        })
        ev["launches"].append(record)
        ev["active"] = None
        ledger["updated_at_utc"] = now
        _write_json_atomic(path, ledger)
        return {
            "launch_id": launch_id,
            "status": str(status),
            "final_wall_s": round(elapsed, 6),
            "totals": copy.deepcopy(ev),
        }


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class EvalRunAccounting:
    """Incremental env-step accounting + run-state persistence for one evaluation launch."""

    def __init__(
        self,
        *,
        role: str,
        out_dir: Path,
        ledger_path: Path,
        contract: dict[str, Any],
        planned_steps: int,
        max_eval_wall_s: float,
        cleanup_reserve_s: float,
        state_filename: str,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.role = str(role)
        self.out_dir = Path(out_dir)
        self.ledger_path = Path(ledger_path)
        self.contract = contract
        self.planned_steps = int(planned_steps)
        self.clock = clock
        self.start_monotonic = float(clock())
        self.wall_budget = EvalWallBudget(
            start_monotonic=self.start_monotonic,
            max_wall_s=float(max_eval_wall_s),
            cleanup_reserve_s=float(cleanup_reserve_s),
        )
        self.state_path = self.out_dir / state_filename
        self.launch_id: str | None = None
        self.status = "INITIALIZING"
        self.phase = "init"
        self.steps_by_stage: dict[str, int] = {}
        self.env_steps_eval = 0
        self.cleanup: dict[str, Any] = {}
        self.error: str | None = None
        self.started_at_utc = utc_now()
        self.persist()

    @property
    def sc_steps(self) -> int:
        return int(self.steps_by_stage.get("26sc", 0))

    @property
    def hold_steps(self) -> int:
        return int(self.steps_by_stage.get("holds", 0))

    def snapshot(self) -> dict[str, Any]:
        wall_s = max(0.0, float(self.clock()) - self.start_monotonic)
        return {
            "schema": "d1-m3e3-eval-run-state-v1",
            "role": self.role,
            "launch_id": self.launch_id,
            "status": self.status,
            "phase": self.phase,
            "steps_by_stage": dict(self.steps_by_stage),
            "env_steps_eval": int(self.env_steps_eval),
            "sc_steps": self.sc_steps,
            "hold_steps": self.hold_steps,
            "planned_env_steps": self.planned_steps,
            "wall_s": round(wall_s, 3),
            "started_at_utc": self.started_at_utc,
            "updated_at_utc": utc_now(),
            "error": self.error,
            "cleanup": dict(self.cleanup),
            "wall_budget": self.wall_budget.snapshot(),
        }

    def persist(self) -> None:
        _atomic_json(self.state_path, self.snapshot())

    def begin(self) -> str:
        started = begin_eval_launch(
            ledger_path=self.ledger_path,
            contract=self.contract,
            role=self.role,
            out_dir=self.out_dir,
            planned_steps=self.planned_steps,
            max_eval_wall_s=self.wall_budget.max_wall_s,
        )
        self.launch_id = str(started["launch_id"])
        self.status = "RUNNING"
        self.phase = "started"
        self.persist()
        return self.launch_id

    def set_phase(self, phase: str) -> None:
        self.phase = str(phase)
        self.persist()

    def charge(self, env_steps: int, stage: str) -> None:
        n = max(0, int(env_steps))
        if n == 0:
            return
        if self.launch_id is None:
            raise RuntimeError("EVAL_ACCOUNTING_NOT_STARTED")
        elapsed = max(0.0, float(self.clock()) - self.start_monotonic)
        self.steps_by_stage[stage] = int(self.steps_by_stage.get(stage, 0)) + n
        self.env_steps_eval += n
        try:
            record_eval_progress(
                self.ledger_path,
                self.launch_id,
                steps_delta=n,
                substeps_delta=n * PHYSICS_SUBSTEPS_PER_ENV_STEP,
                elapsed_wall_s=elapsed,
            )
        finally:
            self.persist()

    def finalize(
        self,
        *,
        status: str,
        cleanup: dict[str, Any] | None = None,
        error: str | None = None,
        phase: str | None = None,
    ) -> dict[str, Any]:
        self.status = str(status)
        if phase is not None:
            self.phase = str(phase)
        self.cleanup = dict(cleanup or {})
        self.error = error
        wall_s = max(0.0, float(self.clock()) - self.start_monotonic)
        ledger_result: dict[str, Any] = {}
        if self.launch_id is not None:
            try:
                ledger_result = finalize_eval_launch(
                    self.ledger_path,
                    self.launch_id,
                    status=self.status,
                    wall_s=wall_s,
                    cleanup=self.cleanup,
                    error=self.error,
                )
            except Exception as exc:  # preserve run state even if ledger finalize fails
                self.cleanup = {**self.cleanup, "ledger_finalize_error": f"{type(exc).__name__}: {exc}"}
            finally:
                self.persist()
        else:
            self.persist()
        snap = self.snapshot()
        snap["ledger_finalize"] = {"status": ledger_result.get("status"), "already_inactive": ledger_result.get("already_inactive", False)}
        return snap
