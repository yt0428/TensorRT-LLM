# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-level host/runtime hooks for Mistral Large 4 deployments.

Provides unified :class:`RuntimeHooks` builders shared across TP, TEP, and DEP
ModelCores without cross-ModelCore imports or model-specific boolean fields on
:class:`RuntimeHooks`:

- NUMA-local exclusive executor thread pinning (respecting
  ``TLLM_NUMA_AWARE_WORKER_AFFINITY``, avoiding CPU 0, evicting other process
  threads from the reserved core and its SMT siblings, and restoring masks on
  shutdown) and 200 us Python thread switch interval (:class:`Ml4ExecutorEvents`);
- :class:`MistralLarge4PerfCacheManager` (subclass of
  :class:`MistralLarge4CacheManager`) preserving the owner-only ``fp8_ds_mla``
  latent pool while skipping unchanged KV block-offset uploads and patching
  small page-boundary spans incrementally through ``step_inputs`` or a
  NUMA-local pinned ring;
- :class:`MistralLarge4SteadyDSABackend` / :class:`MistralLarge4SteadyDSAMetadata`
  implementing the standard ``supports_steady_decode_step`` and
  ``prepare_steady_decode_step`` hooks so steady pure-decode steps patch
  indexer block tables incrementally and defer derived metadata recomputed
  inside ``on_update_kv_lens``;
- Single-launch Triton :func:`fused_spec_offsets_op` plugged into
  ``RuntimeHooks.spec_offsets_op``.

Invocation lifecycle: each SM107 ModelCore assigns ``self.runtime_hooks`` in
``__init__``; ``PyExecutor`` / ``ModelEngine`` read it via ``runtime_hooks_of(model)``
at KV-cache & attention-backend creation (``pyexecutor/_util.py``, ``engine/model_setup.py``),
decoder runner init (``engine/runners/decoder/{runner,inputs,metadata}.py``), executor
lifecycle boundaries (``py_executor.py``: ``after_warmup``, ``before_overlap_loop``,
``at_shutdown``), and per-step decode input preparation (``inputs.py``: ``spec_offsets_op``).
"""

from __future__ import annotations

import copy
import ctypes
import gc
import math
import os
import sys
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Callable, List, Optional, Sequence

import numpy as np
import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.attention.backends.sparse.dsa.backend import DSATrtllmAttention
from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import DSAtrtllmAttentionMetadata
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    MistralLarge4CacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dspark.ctx_ops import (
    fused_spec_offsets_op,
)
from tensorrt_llm._torch.pyexecutor import h2d_cache, step_inputs
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    KV_BALANCE_WINDOW,
    plan_kv_balanced_admission,
)
from tensorrt_llm._torch.utils import get_global_attrs, get_model_extra_attrs
from tensorrt_llm._utils import maybe_pin_memory, prefer_pinned
from tensorrt_llm.bindings.executor import KvCacheRetentionConfig
from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
    copy_batch_block_offsets_to_device,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

try:
    from tensorrt_llm._torch.pyexecutor.numa_pinned import (
        gpu_numa_node,
        numa_node_cpus,
        numa_pinned_empty,
    )
except ImportError:

    def gpu_numa_node(*_args, **_kwargs) -> Optional[int]:
        return None

    def numa_node_cpus(*_args, **_kwargs) -> Optional[set[int]]:
        return None

    def numa_pinned_empty(
        *shape: int,
        dtype: torch.dtype,
        device: Optional[int | torch.device] = None,
        pin_memory: Optional[bool] = None,
    ) -> torch.Tensor:
        del device
        pin = prefer_pinned() if pin_memory is None else bool(pin_memory)
        if not pin:
            return torch.empty(*shape, dtype=dtype, device="cpu", pin_memory=False)
        return torch.empty(*shape, dtype=dtype, device="cpu", pin_memory=prefer_pinned())


__all__ = [
    "GIL_SWITCH_US",
    "PIN_REFRESH_ITERS",
    "ExecutorThreadPin",
    "MistralLarge4PerfCacheManager",
    "MistralLarge4SteadyDSABackend",
    "MistralLarge4SteadyDSAMetadata",
    "Ml4ExecutorEvents",
    "Ml4HbmAwareAdmissionPlanner",
    "build_dep_runtime_hooks",
    "build_tep_runtime_hooks",
    "build_tp_runtime_hooks",
    "fused_spec_offsets_op",
    "gpu_numa_node",
    "numa_node_cpus",
    "physical_gpu_index",
    "pin_executor_cpu",
    "smt_siblings",
]

_LOG = "ML4 runtime"

# Python thread switch interval while serving (interpreter default is 5000 us).
GIL_SWITCH_US = 200.0
# Iterations between scans that move newly spawned threads off the executor CPU.
PIN_REFRESH_ITERS = 16384

_LOCAL_RANK_ENV_VARS = (
    "OMPI_COMM_WORLD_LOCAL_RANK",
    "SLURM_LOCALID",
    "LOCAL_RANK",
    "PMI_LOCAL_RANK",
)


def _load_memcmp():
    try:
        libc = ctypes.CDLL(None)
        fn = libc.memcmp
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        fn.restype = ctypes.c_int
        return fn
    except OSError:
        return None


_MEMCMP = _load_memcmp()


def _parse_cpu_list(text: str) -> set[int]:
    """Parse a Linux sysfs CPU list (e.g. ``"0-87,176-263"`` or ``"4,68"``) into a set."""
    cpus: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            cpus.update(range(int(start_s), int(end_s) + 1))
        else:
            cpus.add(int(part))
    return cpus


def smt_siblings(cpu: int) -> set[int]:
    """Return ``cpu`` and its SMT siblings (just ``{cpu}`` when sysfs does not report them)."""
    path = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    try:
        with open(path) as f:
            text = f.read().strip()
        return _parse_cpu_list(text) | {cpu}
    except (OSError, ValueError):
        return {cpu}


def _resolve_physical_gpu_index(
    fallback_local_rank: Optional[int] = None,
) -> tuple[Optional[int], bool]:
    """Return ``(gpu_index, from_rank_fallback)`` for the current CUDA device."""
    try:
        if not torch.cuda.is_available():
            return None, False
        device = torch.cuda.current_device()
    except RuntimeError:
        return None, False
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return device, False
    devices = visible.split(",")
    if device < len(devices):
        identifier = devices[device].strip()
        if identifier.isdecimal():
            return int(identifier), False
    # UUID masks (common on Slurm nodes) hide the numeric ordinal; fall back to local rank.
    for env_var in _LOCAL_RANK_ENV_VARS:
        raw = os.environ.get(env_var)
        if raw is not None and raw.strip().isdecimal():
            return int(raw.strip()), True
    if fallback_local_rank is not None and fallback_local_rank >= 0:
        return int(fallback_local_rank), True
    return None, False


def physical_gpu_index(fallback_local_rank: Optional[int] = None) -> Optional[int]:
    """Return the node-local GPU index when it can be determined."""
    idx, _ = _resolve_physical_gpu_index(fallback_local_rank=fallback_local_rank)
    return idx


def _resolve_gpu_numa_cpus(
    numa_node: Optional[int] = None,
) -> tuple[Optional[int], Optional[set[int]]]:
    """Resolve ``(numa_node, numa_cpus)`` via ``numa_pinned`` or NVML ``get_numa_aware_cpu_affinity``."""
    resolved_numa = gpu_numa_node() if numa_node is None else numa_node
    node_cpus = numa_node_cpus(resolved_numa) if resolved_numa is not None else None
    if node_cpus is not None:
        return resolved_numa, node_cpus
    if numa_node is not None:
        return resolved_numa, None
    try:
        if not torch.cuda.is_available():
            return None, None
        from tensorrt_llm.llmapi.utils import get_numa_aware_cpu_affinity

        cpus = get_numa_aware_cpu_affinity(torch.cuda.current_device())
        return None, set(cpus) if cpus else None
    except Exception:  # noqa: BLE001 -- NVML or sysfs unavailable; fall back to no NUMA scoping
        return None, None


def pin_executor_cpu(
    available: set[int],
    gpu_index: Optional[int] = None,
    *,
    fallback_local_rank: Optional[int] = None,
    numa_cpus: Optional[set[int]] = None,
) -> Optional[int]:
    """Pick the ``gpu_index``-th non-CPU-0 physical core from ``available`` on the GPU's NUMA node.

    When ``numa_cpus`` is provided (or resolved dynamically from :func:`gpu_numa_node` /
    :func:`numa_node_cpus` / NVML), selection is restricted to ``available & numa_cpus`` so ranks
    stay socket-local to their GPU and host KV cache across TP, TEP, and DEP topologies.
    Falls back to ``available`` only when the intersection is empty. Returns ``None`` if
    ``gpu_index`` exceeds the number of available non-CPU-0 cores, if ``gpu_index`` came only
    from a local-rank fallback, or if reserving the chosen core's SMT group leaves no CPU for
    other threads.
    """
    if not available:
        return None
    if gpu_index is None:
        gpu_index, from_fallback = _resolve_physical_gpu_index(
            fallback_local_rank=fallback_local_rank
        )
        if gpu_index is None or from_fallback:
            return None
    if gpu_index < 0:
        return None
    if numa_cpus is None:
        _, numa_cpus = _resolve_gpu_numa_cpus()
    scoped = (available & numa_cpus) if numa_cpus else set()
    cpus = sorted(scoped if scoped else available)
    cores: list[int] = []
    seen: set[int] = set()
    for cpu in cpus:
        if cpu in seen:
            continue
        siblings = smt_siblings(cpu)
        seen |= siblings
        if 0 not in siblings:
            cores.append(cpu)
    if gpu_index >= len(cores):
        return None
    chosen = cores[gpu_index]
    if not (available - smt_siblings(chosen)):
        return None
    return chosen


class ExecutorThreadPin:
    """Reserves one NUMA-local physical CPU core exclusively for the executor loop thread.

    The calling thread's affinity is set to ``{cpu}``. Every other thread in the
    process has ``cpu`` and its SMT siblings removed from its affinity mask when
    that leaves at least one allowed CPU; threads spawned later that inherit the
    executor thread's single-CPU mask are moved onto ``base_affinity - reserved``.
    Calling :meth:`restore` restores every modified thread's affinity mask.
    """

    def __init__(
        self,
        cpu: int,
        refresh_iters: int = PIN_REFRESH_ITERS,
        *,
        numa_node: Optional[int] = None,
        base_affinity: Optional[set[int]] = None,
    ) -> None:
        self.cpu = cpu
        self.numa_node = numa_node
        self.tid = threading.get_native_id()
        self._reserved_cpus = smt_siblings(cpu)
        self._base_affinity: set[int] = (
            set(base_affinity) if base_affinity is not None else set(os.sched_getaffinity(0))
        )
        self.refresh_iters = max(1, int(refresh_iters))
        self._known: set[int] = set()
        self._orig_masks: dict[int, set[int]] = {}

    @classmethod
    def create(
        cls,
        *,
        gpu_index: Optional[int] = None,
        fallback_local_rank: Optional[int] = None,
        refresh_iters: int = PIN_REFRESH_ITERS,
        numa_node: Optional[int] = None,
        available: Optional[set[int]] = None,
    ) -> Optional["ExecutorThreadPin"]:
        """Pin the calling thread; return None when opted out, unsafe, or OS refuses."""
        if os.environ.get("TLLM_NUMA_AWARE_WORKER_AFFINITY") not in (None, "1"):
            return None
        try:
            base = set(os.sched_getaffinity(0)) if available is None else set(available)
            resolved_numa, node_cpus = _resolve_gpu_numa_cpus(numa_node=numa_node)
            if node_cpus is not None and not (base & node_cpus):
                logger.warning(
                    f"{_LOG}: available CPUs do not intersect GPU NUMA node {resolved_numa}; "
                    f"falling back to unrestricted affinity mask"
                )
            cpu = pin_executor_cpu(
                base,
                gpu_index=gpu_index,
                fallback_local_rank=fallback_local_rank,
                numa_cpus=node_cpus if node_cpus is not None else set(),
            )
            if cpu is None:
                return None
            pin = cls(
                cpu,
                refresh_iters=refresh_iters,
                numa_node=resolved_numa,
                base_affinity=base,
            )
            os.sched_setaffinity(0, {cpu})
            pin.refresh()
        except (OSError, ValueError) as error:
            logger.warning(f"{_LOG}: executor thread not pinned ({error})")
            return None
        numa_desc = f"NUMA node {resolved_numa}, " if resolved_numa is not None else ""
        logger.info(
            f"{_LOG}: executor thread {pin.tid} pinned to CPU {cpu} "
            f"({numa_desc}reserved SMT group {sorted(pin._reserved_cpus)})"
        )
        return pin

    def refresh(self) -> int:
        """Move newly observed process threads off the reserved core; return count moved."""
        moved = 0
        try:
            tids = [int(t) for t in os.listdir("/proc/self/task")]
        except OSError:
            return 0
        non_reserved_base = self._base_affinity - self._reserved_cpus
        for tid in tids:
            if tid == self.tid or tid in self._known:
                continue
            try:
                current = os.sched_getaffinity(tid)
                if current.issubset(self._reserved_cpus):
                    if non_reserved_base:
                        os.sched_setaffinity(tid, non_reserved_base)
                        self._orig_masks.setdefault(tid, set(self._base_affinity))
                        moved += 1
                else:
                    remaining = current - self._reserved_cpus
                    if remaining and remaining != current:
                        os.sched_setaffinity(tid, remaining)
                        self._orig_masks.setdefault(tid, set(current))
                        moved += 1
            except OSError:
                # Thread exited or its affinity is not ours to change.
                pass
            self._known.add(tid)
        self._known.intersection_update(tids)
        return moved

    def restore(self) -> None:
        """Restore the affinity mask on the executor thread and every thread refresh() narrowed."""
        try:
            os.sched_setaffinity(self.tid, self._base_affinity)
        except OSError:
            pass
        for tid, mask in list(self._orig_masks.items()):
            try:
                os.sched_setaffinity(tid, mask)
            except OSError:
                pass
        self._orig_masks.clear()
        self._known.clear()

    def maybe_refresh(self, iteration: int) -> None:
        if iteration % self.refresh_iters == 0:
            self.refresh()


class Ml4ExecutorEvents:
    """Executor lifecycle events for Mistral Large 4 serving (``ExecutorEvents``).

    Pins the executor loop thread to an exclusive NUMA-local physical core (when
    ``TLLM_NUMA_AWARE_WORKER_AFFINITY`` permits), lowers the Python GIL switch
    interval during the overlap serving loop, and restores thread affinity and
    interpreter state cleanly on shutdown.
    """

    def __init__(
        self,
        *,
        pin_refresh_iters: int = PIN_REFRESH_ITERS,
        gil_switch_us: float = GIL_SWITCH_US,
        local_rank: Optional[int] = None,
        freeze_gc: bool = True,
        disable_gc: bool = True,
    ) -> None:
        self.pin_refresh_iters = max(1, int(pin_refresh_iters))
        self.gil_switch_us = float(gil_switch_us)
        self.local_rank = local_rank
        self.freeze_gc = bool(freeze_gc)
        self._disable_gc = bool(disable_gc)
        self.pin: Optional[ExecutorThreadPin] = None
        self._initial_affinity: Optional[set[int]] = None
        self._prev_switch_interval: Optional[float] = None
        self._gc_frozen: bool = False
        self._gc_prev_enabled: Optional[bool] = None

    def after_warmup(self) -> None:
        if self._gc_frozen or self._gc_prev_enabled is not None:
            return
        if self.freeze_gc:
            gc.collect()
            gc.freeze()
            self._gc_frozen = True
        if self._disable_gc:
            self._gc_prev_enabled = gc.isenabled()
            if self._gc_prev_enabled:
                gc.disable()
        logger.info(
            f"{_LOG}: after_warmup gc frozen={self._gc_frozen} disabled={not gc.isenabled()}"
        )

    def before_overlap_loop(self) -> None:
        if self._initial_affinity is None:
            try:
                self._initial_affinity = set(os.sched_getaffinity(0))
            except OSError:
                self._initial_affinity = None
        self.pin = ExecutorThreadPin.create(
            fallback_local_rank=self.local_rank,
            refresh_iters=self.pin_refresh_iters,
            available=self._initial_affinity,
        )
        self._prev_switch_interval = sys.getswitchinterval()
        sys.setswitchinterval(self.gil_switch_us / 1_000_000)
        logger.info(f"{_LOG}: thread switch interval {sys.getswitchinterval() * 1e6:.0f} us")

    def on_iteration(self, iteration: int) -> None:
        if self.pin is not None:
            self.pin.maybe_refresh(iteration)

    def at_shutdown(self) -> None:
        if self._gc_frozen:
            gc.unfreeze()
            self._gc_frozen = False
        if self._gc_prev_enabled is not None:
            if self._gc_prev_enabled:
                gc.enable()
            self._gc_prev_enabled = None
        if self.pin is not None:
            self.pin.restore()
            self.pin = None
        if self._prev_switch_interval is not None:
            sys.setswitchinterval(self._prev_switch_interval)
            self._prev_switch_interval = None


class _IncrementalBlockOffsetPatcher:
    """Host-side shadow tracker for incremental KV block-offset updates.

    Skips unchanged ``copy_batch_block_offsets_to_device`` launches during steady decode
    and patches small page-boundary spans through ``step_inputs`` (when open on the same
    stream) or a 4-slot NUMA-local pinned staging ring.
    """

    BLOCK_OFFSET_MAX_SPAN = 128

    def __init__(self) -> None:
        self._shadows: dict[
            int, tuple[object, tuple, tuple[int, ...], np.ndarray, list[list[int]]]
        ] = {}
        self._stage_ring: list[torch.Tensor] = []
        self._stage_events: list[Optional[torch.cuda.Event]] = []
        self._stage_idx: int = 0
        self._stage_cap: int = 0
        self._k1 = torch.empty(1, dtype=torch.int32)
        self._v1 = torch.empty(1, dtype=torch.int32)

    def clear(self) -> None:
        self._shadows.clear()

    def _get_stage(self, n_ints: int, device: torch.device) -> tuple[int, torch.Tensor]:
        if n_ints > self._stage_cap or not self._stage_ring:
            for ev in self._stage_events:
                if ev is not None and not ev.query():
                    ev.synchronize()
            cap = max(n_ints, 256)
            self._stage_ring = [
                numa_pinned_empty(cap, dtype=torch.int32, device=device) for _ in range(4)
            ]
            self._stage_events = [None] * 4
            self._stage_cap = cap
            self._stage_idx = 0
        slot = self._stage_idx
        self._stage_idx = (slot + 1) & 3
        ev = self._stage_events[slot]
        if ev is not None and not ev.query():
            ev.synchronize()
        return slot, self._stage_ring[slot]

    @staticmethod
    def _build_snapshot(
        src_np: np.ndarray,
        slots_tuple: tuple[int, ...],
        num_pools: int,
        num_seqs: int,
        bad_page_index: int,
        prev_slots: Optional[tuple[int, ...]] = None,
        prev_snap: Optional[np.ndarray] = None,
        prev_tails: Optional[list[list[int]]] = None,
    ) -> tuple[np.ndarray, list[list[int]]]:
        prev_pos: dict[int, int] = {}
        if prev_slots is not None and prev_snap is not None and prev_tails is not None:
            for s_old, sl in enumerate(prev_slots):
                prev_pos[sl] = s_old
        n_cols = src_np.shape[3]
        snap = np.empty((num_pools, num_seqs, n_cols), dtype=src_np.dtype)
        tails: list[list[int]] = [[0] * num_seqs for _ in range(num_pools)]
        row_bytes = n_cols * 4
        memcmp = _MEMCMP
        for s, slot in enumerate(slots_tuple):
            s_old = prev_pos.get(slot)
            for p in range(num_pools):
                cur_row = src_np[p, slot, 0, :]
                if s_old is not None:
                    old_row = prev_snap[p, s_old, :]
                    if (
                        memcmp is not None
                        and cur_row.flags.c_contiguous
                        and old_row.flags.c_contiguous
                        and memcmp(cur_row.ctypes.data, old_row.ctypes.data, row_bytes) == 0
                    ):
                        snap[p, s, :] = old_row
                        tails[p][s] = prev_tails[p][s_old]
                        continue
                snap[p, s, :] = cur_row
                bads = np.flatnonzero(cur_row == bad_page_index)
                tails[p][s] = int(bads[0]) if bads.size > 0 else int(n_cols)
        return snap, tails

    def copy_block_offsets(
        self,
        dst_tensor: torch.Tensor,
        host_src: torch.Tensor,
        copy_idx_list: Sequence[int],
        index_scales: Sequence[int],
        kv_offsets: Sequence[int],
        bad_page_index: int,
        fallback_fn: Callable[[], None],
        *,
        cache_key: object,
        stream: Optional[torch.cuda.Stream] = None,
        max_span: Optional[int] = None,
    ) -> str:
        storage = dst_tensor.untyped_storage()
        addr = storage.data_ptr()
        num_seqs = len(copy_idx_list)
        if (
            num_seqs == 0
            or not dst_tensor.is_cuda
            or not dst_tensor.is_contiguous()
            or dst_tensor.dim() != 4
            or dst_tensor.shape[2] != 2
            or dst_tensor.dtype != torch.int32
            or host_src.is_cuda
            or host_src.dtype != torch.int32
            or torch.cuda.is_current_stream_capturing()
        ):
            self._shadows.pop(addr, None)
            fallback_fn()
            return "full"

        num_pools = host_src.shape[0]
        if dst_tensor.shape[0] != num_pools or dst_tensor.shape[3] != host_src.shape[3]:
            self._shadows.pop(addr, None)
            fallback_fn()
            return "full"

        slots_tuple = tuple(int(s) for s in copy_idx_list)
        scales_tuple = tuple(int(v) for v in index_scales[:num_pools])
        offsets_tuple = tuple(int(v) for v in kv_offsets[:num_pools])
        base_key = (
            cache_key,
            dst_tensor.storage_offset(),
            tuple(dst_tensor.shape),
            tuple(dst_tensor.stride()),
            scales_tuple,
            offsets_tuple,
        )
        src_np = host_src.numpy()
        entry = self._shadows.get(addr)
        if entry is None or entry[1] != base_key or entry[2] != slots_tuple:
            prev_slots = entry[2] if (entry is not None and entry[1] == base_key) else None
            prev_snap = entry[3] if (entry is not None and entry[1] == base_key) else None
            prev_tails = entry[4] if (entry is not None and entry[1] == base_key) else None
            self._shadows.pop(addr, None)
            fallback_fn()
            snap, tails = self._build_snapshot(
                src_np,
                slots_tuple,
                num_pools,
                num_seqs,
                bad_page_index,
                prev_slots=prev_slots,
                prev_snap=prev_snap,
                prev_tails=prev_tails,
            )
            self._shadows[addr] = (storage, base_key, slots_tuple, snap, tails)
            return "full"

        snap = entry[3]
        tails = entry[4]
        limit = self.BLOCK_OFFSET_MAX_SPAN if max_span is None else int(max_span)
        patches: list[tuple[int, int, int, int, np.ndarray]] = []
        total_span = 0
        n_cols = snap.shape[2]
        row_bytes = n_cols * 4
        memcmp = _MEMCMP
        for p in range(num_pools):
            for s, slot in enumerate(slots_tuple):
                cur_row = src_np[p, slot, 0, :]
                prev_row = snap[p, s, :]
                if (
                    memcmp is not None
                    and cur_row.flags.c_contiguous
                    and prev_row.flags.c_contiguous
                ):
                    c_ptr = cur_row.ctypes.data
                    p_ptr = prev_row.ctypes.data
                    if memcmp(c_ptr, p_ptr, row_bytes) == 0:
                        continue
                    t_hint = tails[p][s]
                    w_lo = max(0, min(t_hint, n_cols) - 1)
                    w_hi = min(n_cols, max(0, t_hint) + 8)
                    lo = -1
                    hi = -1
                    pre_ok = (w_lo == 0) or (memcmp(c_ptr, p_ptr, w_lo * 4) == 0)
                    suf_b = (n_cols - w_hi) * 4
                    suf_ok = (suf_b == 0) or (
                        memcmp(c_ptr + w_hi * 4, p_ptr + w_hi * 4, suf_b) == 0
                    )
                    if pre_ok and suf_ok:
                        for idx in range(w_lo, w_hi):
                            if cur_row[idx] != prev_row[idx]:
                                if lo < 0:
                                    lo = idx
                                hi = idx + 1
                else:
                    if np.array_equal(cur_row, prev_row):
                        continue
                    lo = -1
                    hi = -1
                if lo < 0:
                    diff = np.flatnonzero(cur_row != prev_row)
                    lo = int(diff[0])
                    hi = int(diff[-1]) + 1
                total_span += hi - lo
                if total_span > limit:
                    self._shadows.pop(addr, None)
                    fallback_fn()
                    new_snap, new_tails = self._build_snapshot(
                        src_np,
                        slots_tuple,
                        num_pools,
                        num_seqs,
                        bad_page_index,
                        prev_slots=slots_tuple,
                        prev_snap=snap,
                        prev_tails=tails,
                    )
                    self._shadows[addr] = (storage, base_key, slots_tuple, new_snap, new_tails)
                    return "full"
                tails[p][s] = hi
                patches.append((p, s, lo, hi, cur_row))

        if not patches:
            return "skip"

        cur_stream = torch.cuda.current_stream(dst_tensor.device)
        can_pack = step_inputs.is_open() and (stream is None or stream == cur_stream)
        for p, s, lo, hi, cur_row in patches:
            span = hi - lo
            scale = scales_tuple[p]
            kv_off = offsets_tuple[p]
            if span == 1:
                val = int(cur_row[lo])
                kv0 = 0 if val == bad_page_index else val * scale
                kv1 = 0 if val == bad_page_index else kv0 + kv_off
                self._k1[0] = kv0
                self._v1[0] = kv1
                k_t = self._k1
                v_t = self._v1
            else:
                sub = cur_row[lo:hi]
                bad = sub == bad_page_index
                k_t = torch.from_numpy(np.where(bad, 0, sub * scale).astype(np.int32, copy=False))
                v_t = torch.from_numpy(
                    np.where(bad, 0, sub * scale + kv_off).astype(np.int32, copy=False)
                )
            if can_pack:
                step_inputs.copy_(dst_tensor[p, s, 0, lo:hi], k_t)
                step_inputs.copy_(dst_tensor[p, s, 1, lo:hi], v_t)
            else:
                slot, stage = self._get_stage(span * 2, dst_tensor.device)
                stage[:span].copy_(k_t)
                stage[span : 2 * span].copy_(v_t)
                copy_stream = (
                    stream if (stream is not None and stream != cur_stream) else cur_stream
                )
                if copy_stream != cur_stream:
                    with torch.cuda.stream(copy_stream):
                        dst_tensor[p, s, 0, lo:hi].copy_(stage[:span], non_blocking=True)
                        dst_tensor[p, s, 1, lo:hi].copy_(stage[span : 2 * span], non_blocking=True)
                else:
                    dst_tensor[p, s, 0, lo:hi].copy_(stage[:span], non_blocking=True)
                    dst_tensor[p, s, 1, lo:hi].copy_(stage[span : 2 * span], non_blocking=True)
                ev = self._stage_events[slot]
                if ev is None:
                    ev = torch.cuda.Event()
                    self._stage_events[slot] = ev
                ev.record(copy_stream)
            snap[p, s, lo:hi] = cur_row[lo:hi]
        return "incremental"


class MistralLarge4PerfCacheManager(MistralLarge4CacheManager):
    """``MistralLarge4CacheManager`` with incremental block-offset patching and static retention.

    Preserves the owner-only ``fp8_ds_mla`` latent pool and every layout accessor of
    :class:`MistralLarge4CacheManager`, routes ``copy_batch_block_offsets`` through
    :class:`_IncrementalBlockOffsetPatcher` whenever an ``H2DSkipCache`` scope is active,
    and applies a static non-TTL retention filter on disk-backed block-reuse pools so
    short first-turn prompts drop at HBM instead of offloading to Host/Disk.
    """

    AUTO_COLD_TIER_OFFLOAD_MIN_PRIORITY: int = 35
    AUTO_DISK_OFFLOAD_MIN_PRIORITY: int = 45
    RETENTION_DROP_PRIORITY: int = 30
    RETENTION_HOST_ONLY_PRIORITY: int = 40
    RETENTION_KEEP_PRIORITY: int = 50
    RETENTION_SHORT_T0_MAX_TOKENS: int = 16384
    RETENTION_SUBAGENT_T0_PURE_U_MAX_TOKENS: int = 163840
    RETENTION_SEEN_CONV_CAP: int = 65536

    def __init__(self, *args, **kwargs) -> None:
        self._ml4_cold_tier_offload_min_priority: int = 0
        self._ml4_disk_offload_min_priority: int = 0
        self._ml4_seen_conv_ids: OrderedDict[object, None] = OrderedDict()
        super().__init__(*args, **kwargs)
        self._kv_offset_ints: List[int] = self.kv_offset.tolist()
        self._uncached_block_offset_gen: int = 0
        self._block_offset_patcher = _IncrementalBlockOffsetPatcher()
        self._registered_hbm_planners: tuple[Ml4HbmAwareAdmissionPlanner, ...] = ()
        self._maybe_register_hbm_admission_capacity()
        if self._is_static_retention_filter_active():
            logger.info(
                f"{_LOG}: static non-TTL KV retention filter active "
                f"(cold_tier_offload_min_priority={self._ml4_cold_tier_offload_min_priority}, "
                f"disk_offload_min_priority={self._ml4_disk_offload_min_priority}, "
                f"drop_prio={self.RETENTION_DROP_PRIORITY}, "
                f"host_only_prio={self.RETENTION_HOST_ONLY_PRIORITY}, "
                f"keep_prio={self.RETENTION_KEEP_PRIORITY}, "
                f"short_t0_max_tokens={self.RETENTION_SHORT_T0_MAX_TOKENS})"
            )

    def _is_static_retention_filter_active(self) -> bool:
        return (
            getattr(self, "_ml4_cold_tier_offload_min_priority", 0) > self.RETENTION_DROP_PRIORITY
            and getattr(self, "enable_block_reuse", False)
            and not getattr(self, "is_draft", False)
            and not getattr(self, "is_estimating_kv_cache", False)
        )

    def _build_manager_config(
        self,
        kv_cache_config,
        *,
        tokens_per_block: int,
        cache_tiers,
    ):
        auto_retention = (
            getattr(kv_cache_config, "enable_block_reuse", False)
            and not getattr(self, "is_draft", False)
            and not getattr(self, "is_estimating_kv_cache", False)
            and bool(getattr(kv_cache_config, "disk_cache_path", None))
            and getattr(kv_cache_config, "cold_tier_offload_min_priority", None) is None
        )
        disk_offload_min_prio = 0
        tiers_for_build = cache_tiers
        if cache_tiers:
            updated_tiers = []
            for tier in cache_tiers:
                if hasattr(tier, "offload_min_priority"):
                    cur_prio = int(getattr(tier, "offload_min_priority", 0) or 0)
                    if auto_retention and cur_prio == 0:
                        tier = copy.copy(tier)
                        setattr(tier, "offload_min_priority", self.AUTO_DISK_OFFLOAD_MIN_PRIORITY)
                        cur_prio = self.AUTO_DISK_OFFLOAD_MIN_PRIORITY
                    disk_offload_min_prio = max(disk_offload_min_prio, cur_prio)
                updated_tiers.append(tier)
            tiers_for_build = updated_tiers
        config = super()._build_manager_config(
            kv_cache_config,
            tokens_per_block=tokens_per_block,
            cache_tiers=tiers_for_build,
        )
        if auto_retention:
            config = replace(
                config,
                cold_tier_offload_min_priority=self.AUTO_COLD_TIER_OFFLOAD_MIN_PRIORITY,
            )
        self._ml4_cold_tier_offload_min_priority = int(
            getattr(config, "cold_tier_offload_min_priority", 0)
        )
        self._ml4_disk_offload_min_priority = disk_offload_min_prio
        return config

    @staticmethod
    def _conversation_id_for_request(req) -> object:
        conv_params = getattr(req, "py_conversation_params", None)
        return getattr(conv_params, "conversation_id", None) if conv_params is not None else None

    def _mark_conversation_seen(self, conv_id: object) -> bool:
        seen = getattr(self, "_ml4_seen_conv_ids", None)
        if seen is None:
            seen = OrderedDict()
            self._ml4_seen_conv_ids = seen
        if conv_id in seen:
            seen.move_to_end(conv_id)
            return False
        seen[conv_id] = None
        if len(seen) > self.RETENTION_SEEN_CONV_CAP:
            seen.popitem(last=False)
        return True

    def _retention_config_for_request(self, req) -> Optional[KvCacheRetentionConfig]:
        base = super()._retention_config_for_request(req)
        if (
            base is not None
            or getattr(req, "is_dummy", False)
            or not self._is_static_retention_filter_active()
        ):
            return base

        token_range_cls = KvCacheRetentionConfig.TokenRangeRetentionConfig
        min_offload_prio = int(getattr(self, "_ml4_cold_tier_offload_min_priority", 0))
        keep_prio = min(100, max(self.RETENTION_KEEP_PRIORITY, min_offload_prio))
        drop_prio = self.RETENTION_DROP_PRIORITY
        prompt_len = int(getattr(req, "prompt_len", 0) or 0)
        conv_id = self._conversation_id_for_request(req)
        seen = getattr(self, "_ml4_seen_conv_ids", None)
        is_first_turn = conv_id is not None and (seen is None or conv_id not in seen)

        if is_first_turn and 0 < prompt_len < self.RETENTION_SHORT_T0_MAX_TOKENS:
            probed = self.probe_context_reuse(req)
            matched = max(0, min(int(probed) if probed is not None else 0, prompt_len))
            if matched < prompt_len:
                if matched > 0:
                    ranges = [
                        token_range_cls(0, matched, keep_prio, None),
                        token_range_cls(matched, None, drop_prio, None),
                    ]
                else:
                    ranges = [token_range_cls(0, None, drop_prio, None)]
                return KvCacheRetentionConfig(
                    ranges,
                    decode_retention_priority=drop_prio,
                    decode_duration_ms=None,
                )

        disk_min_prio = int(getattr(self, "_ml4_disk_offload_min_priority", 0))
        host_only_prio = self.RETENTION_HOST_ONLY_PRIORITY
        if disk_min_prio > host_only_prio and host_only_prio >= min_offload_prio:
            sched = getattr(req, "py_scheduling_params", None)
            affinity_id = (
                getattr(sched, "subagent_affinity_id", None) if sched is not None else None
            )
            is_subagent = bool(affinity_id) and affinity_id != conv_id
            if is_subagent and prompt_len > 0:
                probed = self.probe_context_reuse(req)
                matched = max(0, min(int(probed) if probed is not None else 0, prompt_len))
                unmatched = prompt_len - matched
                if (not is_first_turn) or unmatched < self.RETENTION_SUBAGENT_T0_PURE_U_MAX_TOKENS:
                    if matched > 0:
                        ranges = [
                            token_range_cls(0, matched, keep_prio, None),
                            token_range_cls(matched, None, host_only_prio, None),
                        ]
                    else:
                        ranges = [token_range_cls(0, None, host_only_prio, None)]
                    return KvCacheRetentionConfig(
                        ranges,
                        decode_retention_priority=host_only_prio,
                        decode_duration_ms=None,
                    )

        return KvCacheRetentionConfig(
            [token_range_cls(0, None, keep_prio, None)],
            decode_retention_priority=keep_prio,
            decode_duration_ms=None,
        )

    def prepare_context_cache(self, req, reuse_limit: Optional[int] = None) -> Optional[int]:
        req_id = getattr(req, "py_request_id", None)
        kv_cache_map = getattr(self, "kv_cache_map", None)
        was_present = req_id in kv_cache_map if kv_cache_map is not None else True
        res = super().prepare_context_cache(req, reuse_limit)
        if (
            not was_present
            and kv_cache_map is not None
            and req_id in kv_cache_map
            and getattr(req, "is_first_context_chunk", False)
            and not getattr(req, "is_dummy", False)
            and self._is_static_retention_filter_active()
        ):
            conv_id = self._conversation_id_for_request(req)
            if conv_id is not None:
                self._mark_conversation_seen(conv_id)
        return res

    def _resolve_primary_max_num_blocks(self) -> int:
        block_counts = getattr(type(self), "get_primary_block_counts", None)
        if callable(block_counts):
            try:
                _, total = block_counts(self)
                if isinstance(total, int) and not isinstance(total, bool) and total > 0:
                    return total
            except Exception:  # noqa: BLE001 -- partial test stubs may omit storage impl
                pass
        for attr in ("max_num_blocks", "blocks_in_primary_pool", "num_blocks"):
            try:
                val = getattr(self, attr, 0)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val
        return 0

    def _maybe_register_hbm_admission_capacity(self) -> None:
        if getattr(self, "is_estimating_kv_cache", False) or getattr(
            self, "enable_block_reuse", True
        ):
            return
        max_num_blocks = self._resolve_primary_max_num_blocks()
        tokens_per_block = int(getattr(self, "tokens_per_block", 0) or 0)
        rank_hbm_tokens = max_num_blocks * tokens_per_block
        if rank_hbm_tokens <= 0:
            return
        max_util = float(
            getattr(
                self,
                "_max_util_for_resume",
                Ml4HbmAwareAdmissionPlanner.DEFAULT_MAX_UTIL_FOR_RESUME,
            )
        )
        self._registered_hbm_planners = _register_dep_hbm_capacity(rank_hbm_tokens, max_util)
        if self._registered_hbm_planners:
            cap = self._registered_hbm_planners[0].rank_plan_cap
            logger.info(
                f"{_LOG}: registered pooled HBM admission capacity "
                f"rank_hbm_tokens={rank_hbm_tokens} "
                f"(blocks={max_num_blocks}, tokens_per_block={tokens_per_block}), "
                f"max_util_for_resume={max_util:.4f}, rank_plan_cap={cap}"
            )

    def copy_batch_block_offsets(
        self,
        dst_tensor: torch.Tensor,
        request_ids: List[int],
        beam_width: int,
        num_contexts: int,
        num_seqs: int,
        max_blocks: Optional[int] = None,
    ):
        assert beam_width <= self.max_copy_beam_width
        copy_idx = self.index_mapper.get_copy_index(
            request_ids,
            num_contexts,
            beam_width,
            self.kv_cache_type == CacheTypeCpp.CROSS,
        )
        assert copy_idx.shape[0] == num_seqs

        if self._use_per_layer_page_tables:
            self._uncached_block_offset_gen += 1
            self._copy_batch_block_offsets_per_layer(
                dst_tensor, request_ids, copy_idx, num_contexts, num_seqs, max_blocks
            )
            return

        if self._page_table_materializer.uses_device_expansion:
            self._uncached_block_offset_gen += 1
            self._page_table_materializer.copy_block_offsets_to(dst_tensor, copy_idx)
            return

        get_current = getattr(h2d_cache, "current", None)
        active_cache = get_current() if get_current is not None else None
        cache_gen = getattr(active_cache, "generation", None)
        if active_cache is not None and cache_gen is not None:
            self._block_offset_patcher.copy_block_offsets(
                dst_tensor,
                self.host_kv_cache_block_offsets,
                copy_idx.tolist(),
                self._index_scale_ints,
                self._kv_offset_ints,
                BAD_PAGE_INDEX,
                lambda: copy_batch_block_offsets_to_device(
                    self.host_kv_cache_block_offsets,
                    dst_tensor,
                    copy_idx,
                    self.index_scales,
                    self.kv_offset,
                    self._stream.cuda_stream,
                ),
                cache_key=(
                    id(active_cache),
                    cache_gen,
                    id(self),
                    self._uncached_block_offset_gen,
                ),
                stream=self._stream,
            )
            return

        self._uncached_block_offset_gen += 1
        copy_batch_block_offsets_to_device(
            self.host_kv_cache_block_offsets,
            dst_tensor,
            copy_idx,
            self.index_scales,
            self.kv_offset,
            self._stream.cuda_stream,
        )

    def shutdown(self) -> None:
        for planner in getattr(self, "_registered_hbm_planners", ()):
            planner.reset_rank_capacity()
        self._registered_hbm_planners = ()
        seen = getattr(self, "_ml4_seen_conv_ids", None)
        if seen is not None:
            seen.clear()
        self._block_offset_patcher.clear()
        super().shutdown()


@dataclass
class _SteadyDsaSnapshot:
    """Host snapshot of the last full pure-decode DSA metadata prepare."""

    request_ids: tuple[int, ...]
    raw_blocks: np.ndarray
    num_blocks: list[int]
    max_blocks: int
    tokens_per_step: int


class MistralLarge4SteadyDSAMetadata(DSAtrtllmAttentionMetadata):
    """``DSAtrtllmAttentionMetadata`` opting into ``prepare_steady_decode_step``.

    On matching pure-decode CUDA-graph steps (including partial request-set churn
    reusing per-``req_id`` row shadows for surviving slots), skips unchanged indexer
    block tables and packs small page-boundary spans into ``step_inputs``, deferring
    derived buffers (``req_idx_per_token``, ``slot_mapping_*``, ``gen_*_indptr``,
    indexer schedule) that ``on_update_kv_lens()`` recomputes inside the captured graph.
    """

    DSA_BLOCK_PATCH_MAX_SPAN = 128

    def __post_init__(self) -> None:
        super().__post_init__()
        self._ml4_steady_dsa_snapshot: Optional[_SteadyDsaSnapshot] = None
        self._ml4_bt_stage_ring: list[torch.Tensor] = []
        self._ml4_bt_stage_events: list[Optional[torch.cuda.Event]] = []
        self._ml4_bt_stage_idx: int = 0
        self._ml4_bt_stage_cap: int = 0
        self._ml4_ix_row_event: Optional[torch.cuda.Event] = None

    def _get_bt_row_stage(self, n_ints: int, device: torch.device) -> tuple[int, torch.Tensor]:
        if n_ints > self._ml4_bt_stage_cap or not self._ml4_bt_stage_ring:
            for ev in self._ml4_bt_stage_events:
                if ev is not None and not ev.query():
                    ev.synchronize()
            cap = max(n_ints, 256)
            self._ml4_bt_stage_ring = [
                numa_pinned_empty(cap, dtype=torch.int32, device=device) for _ in range(4)
            ]
            self._ml4_bt_stage_events = [None] * 4
            self._ml4_bt_stage_cap = cap
            self._ml4_bt_stage_idx = 0
        slot = self._ml4_bt_stage_idx
        self._ml4_bt_stage_idx = (slot + 1) & 3
        ev = self._ml4_bt_stage_events[slot]
        if ev is not None and not ev.query():
            ev.synchronize()
        return slot, self._ml4_bt_stage_ring[slot]

    @property
    def supports_steady_decode_step(self) -> bool:
        """Whether ``prepare_steady_decode_step`` may stand in for this metadata's ``prepare()``."""
        return getattr(self, "_ml4_steady_dsa_snapshot", None) is not None

    def _can_snapshot_steady_dsa(self) -> bool:
        cache_mgr = self.kv_cache_manager
        if (
            cache_mgr is None
            or not self.is_cuda_graph
            or self.num_contexts != 0
            or self.num_generations <= 0
            or self.beam_width != 1
            or self.enable_helix
            or self.is_ragged_verify
            or self.device_windows_mode
            or self.sparse_offload_state is not None
            or self.skip_indexer_for_gen_reqs
            or self.fp4_mla_state is not None
            or self._has_mixed_precision_staging()
            or self.mixed_precision_high_block_table is not None
            or self.kv_cache_params.use_full_generation_page_table
            or getattr(self, "use_expanded_buffers_for_mtp", False)
            or getattr(self, "expand_for_dsl", False)
            or getattr(self, "draft_indexer_k_cache_block_offsets", None) is not None
            or self.request_ids is None
            or len(self.request_ids) != self.num_seqs
        ):
            return False
        materializer = getattr(cache_mgr, "_page_table_materializer", None)
        if materializer is not None and getattr(materializer, "uses_device_expansion", False):
            return False
        return (
            hasattr(self, "indexer_k_cache_block_offsets")
            and hasattr(self, "host_indexer_k_cache_block_offsets")
            and hasattr(self, "block_table")
            and hasattr(cache_mgr, "host_kv_cache_block_offsets")
            and hasattr(cache_mgr, "index_mapper")
            and hasattr(cache_mgr, "indexer_k_cache_page_scale")
            and hasattr(cache_mgr, "num_blocks")
            and bool(getattr(cache_mgr, "tokens_per_block", 0))
            and not getattr(cache_mgr, "_use_per_layer_page_tables", False)
        )

    def _wait_ix_row_event(self) -> None:
        ix_buf = getattr(self, "indexer_k_cache_block_offsets", None)
        if ix_buf is not None and ix_buf.is_cuda:
            ix_ev = getattr(self, "_ml4_ix_row_event", None)
            if ix_ev is not None and not ix_ev.query():
                ix_ev.synchronize()

    def prepare(self) -> None:
        self._ml4_steady_dsa_snapshot = None
        self._wait_ix_row_event()
        super().prepare()
        if not self._can_snapshot_steady_dsa():
            return
        cache_mgr = self.kv_cache_manager
        num_seqs = self.num_seqs
        req_ids = list(self.request_ids)
        num_extra = self.kv_cache_params.num_extra_kv_tokens
        kv_lens = [int(v) - num_extra for v in self.kv_lens[:num_seqs].tolist()]
        if self.enable_indexer_skip and kv_lens:
            if max(kv_lens) <= self.num_sparse_topk - num_extra:
                return
        copy_idx = cache_mgr.index_mapper.get_copy_index(req_ids, 0, 1)
        slots = copy_idx.tolist()
        src_np = cache_mgr.host_kv_cache_block_offsets.numpy()
        raw_blocks = np.stack([src_np[0, slot, 0, :] for slot in slots], axis=0).copy()
        tpb = int(cache_mgr.tokens_per_block)
        num_blocks = [max(1, (kl + tpb - 1) // tpb) for kl in kv_lens]
        tokens_per_step = int(self.max_gen_seq_len) if self.max_gen_seq_len > 0 else 1
        self._ml4_steady_dsa_snapshot = _SteadyDsaSnapshot(
            request_ids=tuple(req_ids),
            raw_blocks=raw_blocks,
            num_blocks=num_blocks,
            max_blocks=max(num_blocks) if num_blocks else 1,
            tokens_per_step=tokens_per_step,
        )

    def prepare_steady_decode_step(
        self,
        kv_lens: List[int],
        prompt_lens: Optional[List[int]] = None,
    ) -> None:
        """Steady pure-decode prepare; falls back to full ``prepare()`` on drift."""
        if not self._try_prepare_steady_dsa(kv_lens, prompt_lens):
            self._ml4_steady_dsa_snapshot = None
            self.prepare()

    def _try_prepare_steady_dsa(
        self, kv_lens: List[int], prompt_lens: Optional[List[int]] = None
    ) -> bool:
        snap = self._ml4_steady_dsa_snapshot
        cache_mgr = self.kv_cache_manager
        if snap is None or cache_mgr is None or self.num_contexts != 0:
            return False
        if self.block_table.is_cuda and torch.cuda.is_current_stream_capturing():
            return False
        if (
            getattr(self, "use_expanded_buffers_for_mtp", False)
            or getattr(self, "expand_for_dsl", False)
            or getattr(self, "draft_indexer_k_cache_block_offsets", None) is not None
        ):
            return False
        b = len(kv_lens)
        if b != len(snap.request_ids) or b != self.num_seqs:
            return False
        if self.request_ids is None or len(self.request_ids) != b:
            return False
        if prompt_lens is not None and len(prompt_lens) != b:
            return False
        cur_req_ids = tuple(self.request_ids)
        churned_slots = [s for s in range(b) if cur_req_ids[s] != snap.request_ids[s]]
        if (
            churned_slots
            and b > 1
            and (len(churned_slots) >= b or len(churned_slots) > max(2, b // 2))
        ):
            return False
        num_extra = self.kv_cache_params.num_extra_kv_tokens
        max_kv_len = max(kv_lens) if b > 0 else 0
        if max_kv_len + num_extra > cache_mgr.max_seq_len:
            return False
        if self.enable_indexer_skip and max_kv_len <= self.num_sparse_topk - num_extra:
            return False

        # Compute incremental patches before mutating metadata so a span overflow falls
        # back cleanly to full prepare() without partial writes.
        req_ids = list(cur_req_ids)
        copy_idx = cache_mgr.index_mapper.get_copy_index(req_ids, 0, 1)
        slots = copy_idx.tolist()
        src_np = cache_mgr.host_kv_cache_block_offsets.numpy()
        tpb = int(cache_mgr.tokens_per_block)
        cur_nb = [max(1, (int(kl) + tpb - 1) // tpb) for kl in kv_lens]
        new_max_nb = max(cur_nb) if cur_nb else 1
        old_max_nb = snap.max_blocks
        bt_width = max(old_max_nb, new_max_nb)

        ix_patches: list[tuple[int, int, int, np.ndarray]] = []
        bt_patches: list[tuple[int, int, int, np.ndarray]] = []
        churn_rows: list[tuple[int, np.ndarray]] = []
        total_span = 0
        n_cols = snap.raw_blocks.shape[1]
        row_bytes = n_cols * 4
        memcmp = _MEMCMP
        churned_set = set(churned_slots)
        for s in range(b):
            cur_row = src_np[0, slots[s], 0, :]
            if s in churned_set:
                churn_rows.append((s, cur_row))
                continue
            prev_row = snap.raw_blocks[s, :]
            old_nb_s = snap.num_blocks[s]
            new_nb_s = cur_nb[s]
            lo_chg = hi_chg = -1
            if memcmp is not None and cur_row.flags.c_contiguous and prev_row.flags.c_contiguous:
                c_ptr = cur_row.ctypes.data
                p_ptr = prev_row.ctypes.data
                if memcmp(c_ptr, p_ptr, row_bytes) == 0:
                    changed = False
                else:
                    changed = True
                    w_lo = max(0, min(old_nb_s, n_cols) - 1)
                    w_hi = min(n_cols, max(old_nb_s, new_nb_s) + 8)
                    pre_ok = (w_lo == 0) or (memcmp(c_ptr, p_ptr, w_lo * 4) == 0)
                    suf_b = (n_cols - w_hi) * 4
                    suf_ok = (suf_b == 0) or (
                        memcmp(c_ptr + w_hi * 4, p_ptr + w_hi * 4, suf_b) == 0
                    )
                    if pre_ok and suf_ok:
                        for idx in range(w_lo, w_hi):
                            if cur_row[idx] != prev_row[idx]:
                                if lo_chg < 0:
                                    lo_chg = idx
                                hi_chg = idx + 1
            else:
                changed = not np.array_equal(cur_row, prev_row)
            if changed:
                if lo_chg < 0:
                    diff = np.flatnonzero(cur_row != prev_row)
                    lo_chg = int(diff[0])
                    hi_chg = int(diff[-1]) + 1
                total_span += hi_chg - lo_chg
                if total_span > self.DSA_BLOCK_PATCH_MAX_SPAN:
                    return False
                ix_patches.append((s, lo_chg, hi_chg, cur_row))
            bt_lo = new_max_nb
            bt_hi = 0
            if changed and lo_chg < new_nb_s:
                bt_lo = min(bt_lo, lo_chg)
                bt_hi = max(bt_hi, min(hi_chg, new_nb_s))
            if new_nb_s != old_nb_s:
                bt_lo = min(bt_lo, min(old_nb_s, new_nb_s))
                bt_hi = max(bt_hi, max(old_nb_s, new_nb_s))
            if new_max_nb > old_max_nb and new_nb_s < new_max_nb:
                bt_lo = min(bt_lo, old_max_nb)
                bt_hi = max(bt_hi, new_max_nb)
            if bt_hi > bt_lo:
                total_span += bt_hi - bt_lo
                if total_span > self.DSA_BLOCK_PATCH_MAX_SPAN:
                    return False
                bt_patches.append((s, bt_lo, bt_hi, cur_row))

        AttentionMetadata.prepare(self)
        self._invalidate_mla_scheduler_buffers()
        self._invalidate_pool_view_cache()
        if get_model_extra_attrs() is None:
            get_global_attrs().attention_metadata = weakref.ref(self)

        if prompt_lens is not None:
            self.prompt_lens_cpu[:b].copy_(
                torch.as_tensor(prompt_lens, dtype=torch.int32, device="cpu")
            )
            h2d_cache.forget(self.prompt_lens_cuda)

        kv_lens_t = torch.tensor(kv_lens, dtype=torch.int32, device="cpu")
        self.kv_lens[:b].copy_(kv_lens_t + num_extra)
        self.host_total_kv_lens[0] = 0
        self.host_total_kv_lens[1] = int(sum(kv_lens))
        self.host_request_types[:b].fill_(1)
        if self.enable_context_mla_with_cached_kv:
            self.num_ctx_cached_tokens = 0
            self.max_ctx_cached_token_len = 0
            self.max_ctx_kv_len = 0
            self.max_ctx_seq_len = 0

        # Target block offsets route through MistralLarge4PerfCacheManager's incremental/skip path;
        # draft block offsets reuse the base steady block-table key when unchanged.
        cache_mgr.copy_batch_block_offsets(
            self.kv_cache_block_offsets,
            req_ids,
            1,
            0,
            b,
            max_blocks=None,
        )
        draft_mgr = self.draft_kv_cache_manager
        draft_key = None
        if draft_mgr is not None:
            prev_keys = self._steady_block_table_keys
            prev_draft_key = prev_keys[1] if len(prev_keys) >= 2 else None
            draft_key = draft_mgr.batch_block_table_key(req_ids)
            if draft_key is None or draft_key != prev_draft_key:
                draft_mgr.copy_batch_block_offsets(
                    self.draft_kv_cache_block_offsets,
                    req_ids,
                    1,
                    0,
                    b,
                    max_blocks=None,
                )
        self._steady_block_table_keys = (None, draft_key)

        self._bind_runtime_views(
            kv_lens_cuda=self.kv_lens_cuda[:b],
            kv_lens=kv_lens_t,
            prompt_lens_cuda=self.prompt_lens_cuda[:b],
            prompt_lens_cpu=self.prompt_lens_cpu[:b],
            host_request_types=self.host_request_types[:b],
        )

        self.num_ctx_cached_tokens = 0
        self.num_ctx_mla_kv_tokens = 0
        self.max_ctx_kv_len = 0
        self.max_ctx_seq_len = 0
        self.max_gen_seq_len = snap.tokens_per_step
        self.skip_indexer_for_ctx_reqs = False
        self.skip_indexer_for_gen_reqs = False
        self.num_ctx_kv_tokens = 0

        max_blk_id = int(cache_mgr.num_blocks) - 1
        page_scale = int(cache_mgr.indexer_k_cache_page_scale)
        if ix_patches:
            self._wait_ix_row_event()
        for s, lo, hi, cur_row in ix_patches:
            clamped = np.clip(cur_row[lo:hi], 0, max_blk_id).astype(np.int32, copy=False)
            page_vals = (clamped * page_scale).astype(np.int32, copy=False)
            host_slice = self.host_indexer_k_cache_block_offsets[s, lo:hi]
            host_slice.copy_(torch.from_numpy(page_vals))
            step_inputs.copy_(self.indexer_k_cache_block_offsets[s, lo:hi], host_slice)
            snap.raw_blocks[s, lo:hi] = cur_row[lo:hi]

        for s, bt_lo, bt_hi, cur_row in bt_patches:
            cols = np.arange(bt_lo, bt_hi, dtype=np.int32)
            clamped = np.clip(cur_row[bt_lo:bt_hi], 0, max_blk_id).astype(np.int32, copy=False)
            bt_vals = np.where(cols < cur_nb[s], clamped, -1).astype(np.int32, copy=False)
            bt_src = torch.from_numpy(bt_vals)
            if not step_inputs.is_open():
                bt_src = maybe_pin_memory(bt_src)
            step_inputs.copy_(self.block_table[s, bt_lo:bt_hi], bt_src)

        if churn_rows:
            self._wait_ix_row_event()
        for s, cur_row in churn_rows:
            clamped_all = np.clip(cur_row, 0, max_blk_id).astype(np.int32, copy=False)
            page_vals = (
                clamped_all
                if page_scale == 1
                else (clamped_all * page_scale).astype(np.int32, copy=False)
            )
            host_row = self.host_indexer_k_cache_block_offsets[s, :n_cols]
            host_row.copy_(torch.from_numpy(page_vals))
            self.indexer_k_cache_block_offsets[s, :n_cols].copy_(host_row, non_blocking=True)
            nb_s = cur_nb[s]
            if self.block_table.is_cuda:
                stage_slot, stage = self._get_bt_row_stage(bt_width, self.block_table.device)
                stage[:nb_s].copy_(torch.from_numpy(clamped_all[:nb_s]))
                if nb_s < bt_width:
                    stage[nb_s:bt_width].fill_(-1)
                self.block_table[s, :bt_width].copy_(stage[:bt_width], non_blocking=True)
                ev = self._ml4_bt_stage_events[stage_slot]
                if ev is None:
                    ev = torch.cuda.Event()
                    self._ml4_bt_stage_events[stage_slot] = ev
                ev.record(torch.cuda.current_stream(self.block_table.device))
            else:
                self.block_table[s, :nb_s].copy_(torch.from_numpy(clamped_all[:nb_s]))
                if nb_s < bt_width:
                    self.block_table[s, nb_s:bt_width].fill_(-1)
            snap.raw_blocks[s, :] = cur_row
        if (
            churn_rows or (ix_patches and not step_inputs.is_open())
        ) and self.indexer_k_cache_block_offsets.is_cuda:
            ix_ev = getattr(self, "_ml4_ix_row_event", None)
            if ix_ev is None:
                ix_ev = torch.cuda.Event()
                self._ml4_ix_row_event = ix_ev
            ix_ev.record(torch.cuda.current_stream(self.indexer_k_cache_block_offsets.device))

        snap.request_ids = cur_req_ids
        snap.num_blocks = cur_nb
        snap.max_blocks = new_max_nb
        return True


class MistralLarge4SteadyDSABackend(DSATrtllmAttention):
    """DSA attention backend subclass declaring :class:`MistralLarge4SteadyDSAMetadata`."""

    Metadata = MistralLarge4SteadyDSAMetadata


class Ml4HbmAwareAdmissionPlanner:
    """Deterministic pooled HBM-aware attention-DP admission planner for disagg GEN.

    Admits waiting generation-only requests only onto ranks whose projected
    effective token load (``loads[r] + counts[r] * osl_headroom_per_request``)
    stays within ``rank_plan_cap`` (derived from ``rank_hbm_tokens`` and
    ``max_util_for_resume``) while keeping post-admission per-rank request
    counts balanced within ``count_slack``. Unfitted requests stay in the shared
    global waiting queue until any rank has headroom. Forced candidates
    (``skipped_rounds >= 64``) reserve the least-loaded open rank to prevent
    starvation of long prompts, and prompts larger than ``rank_plan_cap`` admit
    onto any empty rank (``loads[r] == 0``) to prevent deadlock. Falls back to
    ``plan_kv_balanced_admission`` when ``rank_hbm_tokens`` is unset or
    non-positive.
    """

    DEFAULT_WINDOW = KV_BALANCE_WINDOW
    DEFAULT_COUNT_SLACK = 1
    DEFAULT_MAX_UTIL_FOR_RESUME = 0.985
    DEFAULT_OSL_HEADROOM_PER_REQUEST = 768
    MAX_PLAN_CAP_UTIL = 0.994
    MAX_RESERVED_RANKS = 1

    def __init__(
        self,
        *,
        rank_hbm_tokens: Optional[int] = None,
        max_util_for_resume: float = DEFAULT_MAX_UTIL_FOR_RESUME,
        count_slack: int = DEFAULT_COUNT_SLACK,
        window_size: int = DEFAULT_WINDOW,
        max_reserved_ranks: int = MAX_RESERVED_RANKS,
        osl_headroom_per_request: int = DEFAULT_OSL_HEADROOM_PER_REQUEST,
    ) -> None:
        self.rank_hbm_tokens: Optional[int] = (
            int(rank_hbm_tokens) if rank_hbm_tokens is not None else None
        )
        self.max_util_for_resume: float = float(max_util_for_resume)
        self.count_slack: int = max(0, int(count_slack))
        self.window_size: int = max(1, int(window_size))
        self.max_reserved_ranks: int = max(1, int(max_reserved_ranks))
        self.osl_headroom_per_request: int = max(0, int(osl_headroom_per_request))

    def configure_rank_capacity(
        self,
        rank_hbm_tokens: Optional[int],
        max_util_for_resume: Optional[float] = None,
    ) -> None:
        self.rank_hbm_tokens = int(rank_hbm_tokens) if rank_hbm_tokens is not None else None
        if max_util_for_resume is not None:
            self.max_util_for_resume = float(max_util_for_resume)

    def reset_rank_capacity(self) -> None:
        self.rank_hbm_tokens = None

    @property
    def rank_plan_cap(self) -> Optional[int]:
        if self.rank_hbm_tokens is None or self.rank_hbm_tokens <= 0:
            return None
        raw_util = float(self.max_util_for_resume)
        if not math.isfinite(raw_util) or raw_util <= 0.0:
            return None
        util = min(raw_util, self.MAX_PLAN_CAP_UTIL)
        return max(1, int(self.rank_hbm_tokens * util))

    def window(self, max_new_requests: int, free_slots: int) -> int:
        return max(self.window_size, min(max_new_requests, free_slots))

    def plan(
        self,
        *,
        candidate_tokens: List[int],
        candidate_forced: List[bool],
        rank_tokens: List[int],
        rank_num_requests: List[int],
        max_requests_per_rank: int,
        max_new_requests: int,
        candidate_groups: Optional[List[int]] = None,
    ) -> List[tuple[int, int]]:
        cap = self.rank_plan_cap
        if cap is None:
            return plan_kv_balanced_admission(
                candidate_tokens=candidate_tokens,
                candidate_forced=candidate_forced,
                rank_tokens=rank_tokens,
                rank_num_requests=rank_num_requests,
                max_requests_per_rank=max_requests_per_rank,
                max_new_requests=max_new_requests,
                candidate_groups=candidate_groups,
            )

        loads = list(rank_tokens)
        counts = list(rank_num_requests)
        num_ranks = len(counts)
        if num_ranks == 0 or max_requests_per_rank <= 0 or not candidate_tokens:
            return []
        free_slots = sum(max(0, max_requests_per_rank - count) for count in counts)
        budget = min(max_new_requests, free_slots, len(candidate_tokens))
        if budget <= 0:
            return []

        groups = [0] * len(candidate_tokens) if candidate_groups is None else list(candidate_groups)
        slack = self.count_slack
        osl_headroom = self.osl_headroom_per_request
        effective_loads = [loads[r] + counts[r] * osl_headroom for r in range(num_ranks)]
        max_reserved = min(self.max_reserved_ranks, num_ranks)
        plan: List[tuple[int, int]] = []
        reserved_ranks: set[int] = set()

        def choose_rank(tokens: int) -> Optional[int]:
            open_unreserved = [
                r
                for r in range(num_ranks)
                if counts[r] < max_requests_per_rank and r not in reserved_ranks
            ]
            if not open_unreserved:
                return None
            if tokens > cap:
                fitting = [r for r in open_unreserved if loads[r] == 0]
            else:
                fitting = [r for r in open_unreserved if effective_loads[r] + tokens <= cap]
            if not fitting:
                return None
            min_count = min(counts[r] for r in open_unreserved)
            count_limit = min_count + slack
            return min(
                fitting,
                key=lambda r: (
                    max(0, (counts[r] + 1) - count_limit),
                    effective_loads[r],
                    counts[r],
                    r,
                ),
            )

        def admit(idx: int, rank: int) -> None:
            plan.append((idx, rank))
            loads[rank] += candidate_tokens[idx]
            counts[rank] += 1
            effective_loads[rank] += candidate_tokens[idx] + osl_headroom

        for group in dict.fromkeys(groups):
            if len(plan) >= budget:
                break
            members = [i for i, g in enumerate(groups) if g == group]
            admitted_in_group: set[int] = set()

            for idx in members:
                if len(plan) >= budget:
                    break
                if not candidate_forced[idx]:
                    continue
                rank = choose_rank(candidate_tokens[idx])
                if rank is not None:
                    admit(idx, rank)
                    admitted_in_group.add(idx)
                elif len(reserved_ranks) < max_reserved:
                    open_unreserved = [
                        r
                        for r in range(num_ranks)
                        if counts[r] < max_requests_per_rank and r not in reserved_ranks
                    ]
                    if open_unreserved:
                        res_rank = min(
                            open_unreserved,
                            key=lambda r: (effective_loads[r], counts[r], r),
                        )
                        reserved_ranks.add(res_rank)

            remaining = [
                idx for idx in members if idx not in admitted_in_group and not candidate_forced[idx]
            ]
            remaining.sort(key=lambda i: (-candidate_tokens[i], i))
            for idx in remaining:
                if len(plan) >= budget:
                    break
                rank = choose_rank(candidate_tokens[idx])
                if rank is not None:
                    admit(idx, rank)
                    admitted_in_group.add(idx)

            if len(admitted_in_group) < len(members):
                break

        return plan


_DEP_HBM_PLANNERS: weakref.WeakSet[Ml4HbmAwareAdmissionPlanner] = weakref.WeakSet()


def _register_dep_hbm_capacity(
    rank_hbm_tokens: int,
    max_util_for_resume: float,
) -> tuple[Ml4HbmAwareAdmissionPlanner, ...]:
    planners = tuple(_DEP_HBM_PLANNERS)
    for planner in planners:
        planner.configure_rank_capacity(rank_hbm_tokens, max_util_for_resume)
    return planners


def _build_runtime_hooks(
    mapping: object,
    *,
    use_cuda_graph: bool,
    enable_attention_dp: bool,
) -> RuntimeHooks:
    local_rank = getattr(mapping, "local_rank", None)
    graph_worker = bool(use_cuda_graph)
    steady_decode = graph_worker
    events = Ml4ExecutorEvents(
        local_rank=local_rank if isinstance(local_rank, int) else None,
        disable_gc=not enable_attention_dp,
    )
    admission_planner: Optional[Ml4HbmAwareAdmissionPlanner] = None
    if enable_attention_dp and graph_worker:
        admission_planner = Ml4HbmAwareAdmissionPlanner()
        _DEP_HBM_PLANNERS.add(admission_planner)
    tp_size = getattr(mapping, "tp_size", 0)
    kv_cost_budget: Optional[tuple[float, float]] = (
        (37000.0, 82100.0)
        if enable_attention_dp and not graph_worker and isinstance(tp_size, int) and tp_size >= 8
        else None
    )
    return RuntimeHooks(
        kv_cache_manager_cls=MistralLarge4PerfCacheManager,
        attention_backend_cls=MistralLarge4SteadyDSABackend if steady_decode else None,
        pack_step_inputs=graph_worker,
        pack_parallel_scatter=graph_worker,
        pack_in_graph=graph_worker,
        pack_early_copy=graph_worker,
        executor_events=events,
        skip_unchanged_h2d=graph_worker,
        h2d_changed_span=graph_worker,
        kv_lens_update_once=True,
        spec_offsets_op=fused_spec_offsets_op,
        loop_on_execution_stream=True,
        steady_decode_prepare=steady_decode,
        pack_spec_rng_uploads=steady_decode,
        iteration_timing_one_event=True,
        perf_metrics_timing_side_stream=True,
        kv_balanced_admission_planner=admission_planner,
        context_kv_cost_budget=kv_cost_budget,
        prompts_to_owners=enable_attention_dp and not graph_worker,
    )


def build_tp_runtime_hooks(
    mapping: object = None,
    *,
    use_cuda_graph: bool = True,
) -> RuntimeHooks:
    """Build Mistral Large 4 :class:`RuntimeHooks` for tensor-parallel (TP) deployments."""
    return _build_runtime_hooks(
        mapping,
        use_cuda_graph=use_cuda_graph,
        enable_attention_dp=False,
    )


def build_tep_runtime_hooks(
    mapping: object = None,
    *,
    use_cuda_graph: bool = True,
) -> RuntimeHooks:
    """Build Mistral Large 4 :class:`RuntimeHooks` for TP-attention + EP-MoE (TEP) deployments."""
    return _build_runtime_hooks(
        mapping,
        use_cuda_graph=use_cuda_graph,
        enable_attention_dp=False,
    )


def build_dep_runtime_hooks(
    mapping: object = None,
    *,
    use_cuda_graph: bool = True,
    enable_attention_dp: Optional[bool] = None,
) -> RuntimeHooks:
    """Build Mistral Large 4 :class:`RuntimeHooks` for attention-DP (DEP) deployments.

    Args:
        mapping: Parallelism mapping providing ``local_rank`` and ``enable_attention_dp``.
        use_cuda_graph: Whether the worker replays CUDA graphs. Eager disaggregated context
            workers set ``use_cuda_graph=False`` so graph-only packing/skip caches stay off while
            preserving :class:`MistralLarge4CacheManager`, NUMA thread pinning,
            ``spec_offsets_op``, single-stream loop ordering, and side-stream timing.
        enable_attention_dp: Explicit override for attention-DP mode; defaults to
            ``bool(getattr(mapping, "enable_attention_dp", True))``.
    """
    if enable_attention_dp is None:
        enable_attention_dp = bool(getattr(mapping, "enable_attention_dp", True))
    return _build_runtime_hooks(
        mapping,
        use_cuda_graph=use_cuda_graph,
        enable_attention_dp=enable_attention_dp,
    )
