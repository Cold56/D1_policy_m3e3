"""Isolated CUDA Graph capture wrapper with pre-capture GC & Triton lifecycle guard (`Fix B`).

Does NOT modify `d1_phys_learner.py`, official `learner_utils.py`, physics math, precision,
or optimizer behavior. NEVER falls back silently to eager mode on CUDA Graph capture failure.
"""
from __future__ import annotations

from collections.abc import Callable
import gc
from typing import Any

import torch
from tensordict import TensorDict

from supermimic.learners.learner_utils import _capture_stream_and_pool, _identity


def _find_triton_compiled_kernels() -> tuple[list[Any], bool]:
    """Return `(live_compiled_kernels, triton_available)` without importing/initializing CUDA."""
    try:
        from triton.compiler.compiler import CompiledKernel  # type: ignore[import-untyped]
    except Exception:
        return [], False
    kernels = [obj for obj in gc.get_objects() if isinstance(obj, CompiledKernel)]
    return kernels, True


def triton_kernel_lifecycle_snapshot() -> dict[str, Any]:
    """Inspect live Triton `CompiledKernel` instances and loaded CUDA modules."""
    kernels, avail = _find_triton_compiled_kernels()
    loaded = 0
    for k in kernels:
        try:
            if getattr(k, "module", None) is not None:
                loaded += 1
        except Exception:
            pass
    return {
        "triton_available": avail,
        "total_instances": len(kernels),
        "with_loaded_module": loaded,
    }


def _live_kernel_ids() -> set[int]:
    kernels, _ = _find_triton_compiled_kernels()
    return {id(k) for k in kernels}


class D1CapturedUpdate:
    """Drop-in CUDA Graph capture wrapper protecting stream capture from Python/Triton GC.

    Key guarantees (M3E-1b Fix B):
    1. Runs `warmup` eager calls on the capture stream before capture (`warmup=4` by default)
       so TorchDynamo frames, guards, and Triton kernels finish compiling/initializing.
    2. Immediately before capture: executes `gc.collect()` (all generations) + CUDA sync
       (outside capture, letting dead/cyclic `CompiledKernel.__del__` unload cleanly).
    3. Pins all live `CompiledKernel` objects in a local list AND suspends cyclic GC
       (`gc.disable()`) strictly around the capture body.
    4. Unconditionally restores the exact prior GC state (`True` or `False`) and releases
       pinned references in `finally:`.
    5. NEVER silently falls back to eager mode if graph capture raises.
    """

    def __init__(
        self,
        fn: Callable[[TensorDict], dict[str, torch.Tensor]],
        state: Callable[[], list[torch.Tensor]],
        warmup: int = 4,
        *,
        _test_sync_fn: Callable[[], None] | None = None,
        _test_extra_pin_predicate: Callable[[Any], bool] | None = None,
    ) -> None:
        self._fn = fn
        self._state = state
        self._warmup = int(warmup)
        self._warmup_initial = int(warmup)
        self._inputs: TensorDict | None = None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._identity: list[int] = []
        self._outputs: dict[str, torch.Tensor] = {}
        self._test_sync_fn = _test_sync_fn
        self._test_extra_pin_predicate = _test_extra_pin_predicate
        self.lifecycle_report: dict[str, Any] = {
            "wrapper": "D1CapturedUpdate",
            "warmup_initial": self._warmup_initial,
            "warmup_completed": 0,
            "capture_attempted": False,
            "capture_succeeded": False,
            "capture_failed": False,
            "capture_error": None,
            "silent_eager_fallback_used": False,
            "gc_was_enabled_before_capture": None,
            "gc_disabled_during_capture": False,
            "gc_restored_after_capture": None,
            "pre_capture_gc_collected": 0,
            "pinned_kernel_count_during_capture": 0,
            "pinned_extra_count_during_capture": 0,
            "torch_force_cudagraph_gc": None,
            "kernels_before_gc": None,
            "kernels_after_gc_before_capture": None,
            "kernels_unloaded_by_pre_capture_gc": 0,
            "kernels_after_capture": None,
            "newly_created_during_capture": 0,
        }

    def _capture_with_gc_guard(self, capture_fn: Callable[[], None], *, use_cuda_sync: bool = True) -> None:
        """Execute `capture_fn` with pre-capture GC, Triton kernel pinning, and strict GC restore."""
        try:
            force_gc_cfg = bool(getattr(torch.compiler.config, "force_cudagraph_gc", False))
        except Exception:
            force_gc_cfg = None

        self.lifecycle_report["capture_attempted"] = True
        self.lifecycle_report["torch_force_cudagraph_gc"] = force_gc_cfg
        before_gc = triton_kernel_lifecycle_snapshot()
        self.lifecycle_report["kernels_before_gc"] = before_gc

        collected = gc.collect()
        self.lifecycle_report["pre_capture_gc_collected"] = int(collected)
        if self._test_sync_fn is not None:
            self._test_sync_fn()
        elif use_cuda_sync and torch.cuda.is_available():
            torch.cuda.synchronize()

        after_gc = triton_kernel_lifecycle_snapshot()
        self.lifecycle_report["kernels_after_gc_before_capture"] = after_gc
        self.lifecycle_report["kernels_unloaded_by_pre_capture_gc"] = max(
            0, int(before_gc["with_loaded_module"]) - int(after_gc["with_loaded_module"])
        )

        # Pin currently live Triton CompiledKernel objects for the duration of capture
        # so refcount drops cannot invoke CompiledKernel.__del__ -> cuModuleUnload mid-capture.
        pinned_kernels, _ = _find_triton_compiled_kernels()
        ids_before = {id(k) for k in pinned_kernels}
        pinned_extra: list[Any] = []
        if self._test_extra_pin_predicate is not None:
            pinned_extra = [o for o in gc.get_objects() if self._test_extra_pin_predicate(o)]
        self.lifecycle_report["pinned_kernel_count_during_capture"] = len(pinned_kernels)
        self.lifecycle_report["pinned_extra_count_during_capture"] = len(pinned_extra)

        gc_was_enabled = gc.isenabled()
        self.lifecycle_report["gc_was_enabled_before_capture"] = bool(gc_was_enabled)
        if gc_was_enabled:
            gc.disable()
        self.lifecycle_report["gc_disabled_during_capture"] = (not gc.isenabled())
        try:
            capture_fn()
            self.lifecycle_report["capture_succeeded"] = True
        except Exception as exc:
            self.lifecycle_report["capture_failed"] = True
            self.lifecycle_report["capture_error"] = f"{type(exc).__name__}: {exc}"
            # Strict rule: NEVER swallow or silently fall back to eager mode.
            raise
        finally:
            if gc_was_enabled:
                gc.enable()
            pinned_kernels.clear()
            pinned_extra.clear()
            self.lifecycle_report["gc_restored_after_capture"] = (gc.isenabled() == gc_was_enabled)

        after_cap = triton_kernel_lifecycle_snapshot()
        ids_after = _live_kernel_ids()
        self.lifecycle_report["kernels_after_capture"] = after_cap
        self.lifecycle_report["newly_created_during_capture"] = len(ids_after - ids_before)

    def __call__(self, inputs: TensorDict) -> dict[str, torch.Tensor]:
        state = self._state()
        if not state[0].is_cuda:
            return self._fn(inputs)
        with torch.cuda.device(state[0].device):
            stream, pool = _capture_stream_and_pool(state[0].device)
            if self._inputs is None:
                self._inputs = inputs.clone()
            else:
                self._inputs.update_(inputs)
            if self._warmup > 0:
                self._warmup -= 1
                self.lifecycle_report["warmup_completed"] += 1
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    outputs = self._fn(self._inputs)
                torch.cuda.current_stream().wait_stream(stream)
                return outputs
            if self._graph is None:
                graph = torch.cuda.CUDAGraph()

                def _do_capture() -> None:
                    with torch.cuda.graph(graph, pool=pool, stream=stream):
                        self._outputs = self._fn(self._inputs)

                self._capture_with_gc_guard(_do_capture, use_cuda_sync=True)
                self._graph, self._identity = graph, _identity(self._state())
            elif _identity(state) != self._identity:
                raise RuntimeError("a captured tensor moved")
            self._graph.replay()
            torch.cuda.current_stream().synchronize()
            return self._outputs

    def diagnostics(self) -> dict[str, Any]:
        tracked = self._state()
        return {
            "wrapper": "D1CapturedUpdate",
            "captured": self._graph is not None,
            "warmup_remaining": int(self._warmup),
            "tracked_tensor_count": len(tracked),
            "tracked_data_ptrs_sha": hash(tuple(t.data_ptr() for t in tracked)),
            "lifecycle": dict(self.lifecycle_report),
        }


def wrap_learner_with_d1_captured_update(wm_learner: Any, *, warmup: int = 4) -> D1CapturedUpdate:
    """Replace `wm_learner._captured_update` with `D1CapturedUpdate` without editing `d1_phys_learner.py`."""
    state_fn = wm_learner._captured_update._state
    wrapper = D1CapturedUpdate(wm_learner._update_from, state_fn, warmup=warmup)
    wm_learner._captured_update = wrapper
    return wrapper
