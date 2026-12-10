# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Worker side of the Mooncake store KV cache connector.

One worker per rank owns a `MooncakeDistributedStore` handle and moves pages
between that pool and its own GPU KV cache. It is also the only place that
knows how a page is addressed and how a key is spelled, which is why the
leader, colocated with rank 0's worker, asks it to run prefix lookups.

Loads are synchronous: the runtime has already told the scheduler those tokens
are computed, so a failed load is a wrong answer rather than a slow one.

Saves are asynchronous and gated on a CUDA event, since the pages are complete
only once the forward pass that wrote them has retired and blocking the
executor loop on an RDMA write is the cost the store exists to avoid. The
scheduler reports such a request as saving asynchronously, which keeps its
pages pinned until `get_finished` says the writes landed. A save that fails is
logged and dropped: a write that did not land costs a future cache miss and
nothing else, so the request retires either way. Only the save thread failing
to start is fatal, because that would strand every request behind pages
nothing will release.

A capacity-only worker opens its handle and stops there, with no layout, no
buffer registration and no save thread, so a node can lend host memory to the
pool without an HCA that can pin GPU pages.
"""

import contextlib
import threading
import time
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch

from tensorrt_llm._utils import mpi_rank, mpi_world_size
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.logger import logger

from ..kv_cache_connector import KvCacheConnectorWorker
from ..kv_cache_layout import KvCacheLayout
from .addressing import PageAddressing
from .config import CONFIG_PATH_ENV, MooncakeStoreConnectorConfig, local_address, pool_config
from .gpudirect import PEERMEM_ENV, allocation_range, format_diagnosis, select_registration_path
from .keys import KeyNamespace
from .ledger import record_segment
from .metadata import MooncakeStoreMetadata, RequestEvictionTags, RequestTransfers
from .staging import (
    MAX_STAGING_BUFFER_BYTES,
    HostStagingPool,
    describe_batch_for_get,
    plan_slot_geometry,
    stage_batch_for_put,
    unstage_batch_after_get,
)
from .staging import sync_stream as _sync_stream
from .validation import validate_layout, validate_llm_args, validate_node_budget

__all__ = ["MooncakeStoreConnectorWorker", "resolve_local_worker"]

_GIB = 1 << 30
_MIB = 1 << 20
_DEFAULT_GUARDRAIL_BURST_BYTES = 256 * _MIB


class _TokenBucket:
    """Thread-safe byte token bucket for pacing cross-node Mooncake transfers."""

    def __init__(
        self,
        rate_bytes_per_sec: float,
        burst_bytes: float,
        *,
        stop_event: Optional[threading.Event] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Optional[Callable[[float], None]] = None,
    ) -> None:
        self._rate = float(rate_bytes_per_sec)
        self._burst = max(1.0, float(burst_bytes))
        self._tokens = self._burst
        self._stop_event = stop_event
        self._clock = clock
        self._sleep = sleep
        self._last = self._clock()
        self._lock = threading.Lock()
        self.total_wait_s = 0.0
        self.total_bytes = 0

    def consume(self, num_bytes: int) -> float:
        if num_bytes <= 0 or self._rate <= 0.0:
            return 0.0
        with self._lock:
            now = self._clock()
            elapsed = max(0.0, now - self._last)
            self._last = now
            self._tokens = min(self._burst, self._tokens + elapsed * self._rate)
            self._tokens -= float(num_bytes)
            self.total_bytes += int(num_bytes)
            wait_s = (-self._tokens / self._rate) if self._tokens < 0.0 else 0.0
            if wait_s > 0.0:
                self.total_wait_s += wait_s
        if wait_s > 0.0:
            if self._sleep is not None:
                self._sleep(wait_s)
            elif self._stop_event is not None:
                self._stop_event.wait(wait_s)
            else:
                time.sleep(wait_s)
        return wait_s

#: Set by the worker's constructor so the leader, which the executor builds in
#: the same process on rank 0, can reach the store handle without a second
#: connection. `py_executor_creator` constructs the two concurrently, so the
#: leader waits on `_LOCAL_WORKER_READY`.
_LOCAL_WORKER: Optional["MooncakeStoreConnectorWorker"] = None
_LOCAL_WORKER_READY = threading.Event()

#: Seconds `shutdown` gives the save thread to drain its queue and return.
#: Sized for a backlog of pages over a congested fabric rather than a healthy
#: one, since what follows the wait is only safe once the thread has stopped.
SAVE_DRAIN_TIMEOUT = 30.0


def resolve_local_worker(timeout: float = 60.0) -> "MooncakeStoreConnectorWorker":
    """The worker living in this process, once it has been constructed.

    Args:
        timeout: Seconds to wait. Exceeding it means construction failed.
    """
    if not _LOCAL_WORKER_READY.wait(timeout):
        raise RuntimeError(
            "The mooncake-store leader could not find a worker in its process. "
            "The leader only runs on rank 0, where the executor also builds a "
            "worker, so this means worker construction failed."
        )
    assert _LOCAL_WORKER is not None
    return _LOCAL_WORKER


def _open_store(config: MooncakeStoreConnectorConfig):
    """Connect to the Mooncake master and return a live store handle.

    Returns:
        The store handle, and the host the segment is registered under.
    """
    # Every role selects, since the first client in the process fixes the path
    # for all of them.
    if select_registration_path(
        config.protocol,
        registers_device_memory=not (config.capacity_only or config.stage_through_host),
    ):
        logger.warning(
            "mooncake-store: no peer-memory module is loaded and every visible "
            f"device supports dma-buf, so {PEERMEM_ENV}=0 is set to register the "
            "KV pools through dma-buf. Set it explicitly to choose otherwise."
        )
    try:
        from mooncake.store import MooncakeDistributedStore
    except ImportError as exc:
        raise ImportError(
            "The mooncake-store connector needs the Mooncake Python bindings, "
            "which `tensorrt-llm` pulls in as `mooncake-transfer-engine-cuda13`, "
            "so reinstall that package if this environment dropped it. The C++ "
            "transfer engine built into the container is a different component "
            "and does not provide MooncakeDistributedStore."
        ) from exc

    store = MooncakeDistributedStore()
    hostname = config.local_hostname or local_address(config.master_server_address)
    setup_kwargs = {}
    if config.tenant_id:
        setup_kwargs["tenant_id"] = config.tenant_id
    status = store.setup(
        hostname,
        config.metadata_server,
        config.global_segment_size,
        config.local_buffer_size,
        config.protocol,
        config.device_name,
        config.master_server_address,
        **setup_kwargs,
    )
    if status != 0:
        raise RuntimeError(
            f"MooncakeDistributedStore.setup failed with status {status} "
            f"(master={config.master_server_address!r}, "
            f"metadata={config.metadata_server!r}, protocol={config.protocol!r}, "
            f"global_segment_size={config.global_segment_size}). The master "
            "must already be accepting connections; the protocol and device "
            "must be usable from this host; and this node must have the "
            "segment's worth of memory to spare once every rank on it has "
            f"claimed one. Check the config named by {CONFIG_PATH_ENV}."
        )
    return store, hostname


def _batched(items: Sequence, size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _batched_reads(
    keys: Sequence[str],
    addresses: Sequence[List[int]],
    sizes: Sequence[List[int]],
    request_ids: Sequence[int],
    max_pages: int,
    max_bytes: int,
):
    """Yield read batches bounded by both page count and aggregate byte budget."""
    n = len(keys)
    start = 0
    while start < n:
        end = start
        batch_bytes = 0
        while end < n and (end - start) < max_pages:
            page_bytes = sum(sizes[end])
            if end > start and batch_bytes + page_bytes > max_bytes:
                break
            batch_bytes += page_bytes
            end += 1
        yield (
            keys[start:end],
            addresses[start:end],
            sizes[start:end],
            request_ids[start:end],
        )
        start = end


def _stream_handle(stream: Optional[torch.cuda.Stream]) -> int:
    """The raw CUDA stream handle behind a torch stream.

    `None` maps to 0, the default stream, which is what the runtime passes when
    it has no stream of its own to offer.
    """
    if stream is None:
        return 0
    return int(stream.cuda_stream)


class MooncakeStoreConnectorWorker(KvCacheConnectorWorker):
    """Moves KV pages between this rank's GPU cache and the Mooncake pool."""

    supports_attention_dp: bool = True

    def __init__(self, llm_args: TorchLlmArgs):
        super().__init__(llm_args)

        validate_llm_args(llm_args)
        self._config = MooncakeStoreConnectorConfig.resolve(llm_args)
        # Where this rank records the segment it mounts. `None` when the
        # deployment named no directory, which only makes the run
        # unreportable; see `ledger.record_segment`.
        pool = pool_config(llm_args)
        self._run_dir = pool.run_dir if pool is not None else None
        self._rank = mpi_rank()
        self._world_size = mpi_world_size()
        self._enable_attention_dp = bool(getattr(llm_args, "enable_attention_dp", False))
        # Under attention DP (PP=1, CP=1), each DP rank holds full attention
        # heads (attention-TP size 1, rank 0), so keys use `w1r0` across all
        # DP ranks and across CTX instances.
        self._kv_shard_rank = 0 if self._enable_attention_dp else self._rank
        self._kv_shard_world_size = 1 if self._enable_attention_dp else self._world_size
        self._model_key = self._config.resolve_model_key(llm_args.model)

        self._addressing: Optional[PageAddressing] = None
        # Namespaces for this rank, used for both directions of transfer.
        self._namespaces: Dict[int, KeyNamespace] = {}
        # The same namespaces for every rank. A prefix is only reusable when all
        # shards of it are present, so a lookup has to ask about all of them.
        self._peer_namespaces: Dict[int, Tuple[KeyNamespace, ...]] = {}

        # Checked before the segment is mounted, since the kernel answers an
        # unaffordable total by killing the process rather than by failing the
        # allocation.
        validate_node_budget(self._config)

        self._store, self._segment_host = _open_store(self._config)
        record_segment(
            self._run_dir,
            host=self._segment_host,
            rank=self._rank,
            segment_size=self._config.global_segment_size,
            role=self._config.role.value,
            model_key=self._model_key,
        )

        self._save_queue: "Queue[Optional[Tuple[torch.cuda.Event, List[RequestTransfers]]]]" = (
            Queue()
        )
        self._save_thread: Optional[threading.Thread] = None
        #: Set once the save thread has finished its device and stream setup,
        #: whether or not that succeeded.
        self._save_started = threading.Event()
        self._stop_event = threading.Event()
        self._save_lock = threading.Lock()
        self._save_done_cond = threading.Condition(self._save_lock)
        # GEN-node bandwidth & concurrency guardrails (disabled when 0).
        burst_bytes = (
            self._config.bandwidth_burst_bytes
            if self._config.bandwidth_burst_bytes > 0
            else max(_DEFAULT_GUARDRAIL_BURST_BYTES, self._config.max_read_batch_bytes)
        )
        self._load_semaphore: Optional[threading.Semaphore] = (
            threading.Semaphore(self._config.max_concurrent_loads)
            if self._config.max_concurrent_loads > 0
            else None
        )
        self._load_bucket: Optional[_TokenBucket] = (
            _TokenBucket(
                self._config.load_bandwidth_limit_mbps * _MIB,
                burst_bytes,
                stop_event=self._stop_event,
            )
            if self._config.load_bandwidth_limit_mbps > 0.0
            else None
        )
        self._save_bucket: Optional[_TokenBucket] = (
            _TokenBucket(
                self._config.save_bandwidth_limit_mbps * _MIB,
                burst_bytes,
                stop_event=self._stop_event,
            )
            if self._config.save_bandwidth_limit_mbps > 0.0
            else None
        )
        self._dropped_save_batches = 0
        # KV pool ranges registered with the store, in registration order.
        self._registered_ranges: List[Tuple[int, int]] = []
        # Host staging, when the pool cannot register device memory.
        self._load_staging: Optional[HostStagingPool] = None
        self._save_staging: Optional[HostStagingPool] = None
        self._save_stream: Optional[torch.cuda.Stream] = None
        # This rank's device, captured on the executor thread; see _drain_saves.
        self._device_index: Optional[int] = None
        # Pages per store call. Staging narrows this to the slots it can afford;
        # reads are additionally bounded by `max_read_batch_bytes`.
        self._batch_size = self._config.transfer_batch_size
        self._load_batch_size = self._batch_size
        # Request IDs whose last synchronous prefix load came up short.
        self._failed_load_requests: Set[int] = set()
        # Background thread pool & state for true asynchronous prefix loads (`async_load=True`).
        self._load_executor: Optional[ThreadPoolExecutor] = None
        self._lookup_executor: Optional[ThreadPoolExecutor] = None
        self._load_lock = threading.Lock()
        self._load_staging_lock = threading.Lock()
        self._inflight_async_loads: Set[int] = set()
        self._completed_async_loads: Set[int] = set()
        self._failed_async_loads: Set[int] = set()
        self._reported_failed_async_loads: Set[int] = set()
        self._known_async_loads: Set[int] = set()
        self._async_load_fatal_error: Optional[BaseException] = None
        # Whether `self._store.batch_get_into_multi_buffers` accepts the 4th
        # `prefer_alloc_in_same_node` (`group_by_target`) boolean argument.
        self._store_supports_group_by_target: Optional[bool] = None
        # Whether `self._store.batch_probe_key` is available and functional.
        self._store_supports_probe_key: Optional[bool] = None
        # Save submissions still in flight, per request.
        self._outstanding_saves: Dict[int, int] = defaultdict(int)
        # Requests the runtime has told us are done producing KV. Their pages
        # stay pinned until we report them back through `get_finished`.
        self._closed_requests: Set[int] = set()
        # Why the save thread never reached its transfer loop, read back by
        # `register_kv_cache_layout`. A failure inside the loop is dropped
        # there instead.
        self._save_startup_error: Optional[BaseException] = None
        # Eviction-triggered Host L1 -> Mooncake L2/L3 offload ring & background consumers.
        self._eviction_ring = None
        self._eviction_ring_registered_base: Optional[int] = None
        self._eviction_threads: List[threading.Thread] = []
        self._eviction_tags_lock = threading.Lock()
        self._pending_eviction_tags: Dict[int, Dict[int, bytes]] = {}
        self._eviction_stats_lock = threading.Lock()
        self._eviction_put_pages = 0
        self._eviction_put_bytes = 0
        self._eviction_dedup_skipped = 0
        self._eviction_put_failures = 0
        self._last_eviction_stats_log_ts = 0.0

        global _LOCAL_WORKER
        _LOCAL_WORKER = self
        _LOCAL_WORKER_READY.set()

        logger.warning(
            f"mooncake-store worker rank {self._rank}/{self._world_size} ready "
            f"(role={self._config.role.value}, model_key={self._model_key}, "
            f"master={self._config.master_server_address}, "
            f"segment={self._config.global_segment_size / (1 << 30):.1f} GiB "
            f"on {self._segment_host})"
        )
        if self.capacity_only:
            # Said plainly, since every other sign of a working connector is
            # absent by design and otherwise looks like a broken deployment.
            logger.warning(
                f"mooncake-store worker rank {self._rank}: capacity-only. Its "
                "memory is in the pool and its KV cache is not: no lookups, no "
                "loads, no saves, and no KV registration, so this rank needs no "
                "GPUDirect RDMA."
            )

    # ---- registration ----

    @property
    def capacity_only(self) -> bool:
        """Whether this rank lends memory to the pool and transfers nothing."""
        return self._config.capacity_only

    @property
    def reports_failed_loads(self) -> bool:
        """Report failed loads for local recompute restart when owner-local (ADP)."""
        return self._enable_attention_dp and not self.capacity_only

    @property
    def supports_host_cache_tier(self) -> bool:
        """Whether this worker is configured to coexist with a KVCM2 HOST_MEM L1 tier."""
        return bool(self._config.allow_host_cache_tier) and not self.capacity_only

    @property
    def eviction_only_save(self) -> bool:
        """Whether saves are triggered only on KVCM2 Host L1 eviction instead of eager GPU writes."""
        return (
            bool(self._config.eviction_only_save)
            and bool(self._config.role.saves)
            and not self.capacity_only
        )

    def attach_eviction_ring(self, ring) -> None:
        """Register KVCM2's NUMA-local pinned Host eviction ring and start the offload thread."""
        if self._addressing is None:
            raise RuntimeError("register_kv_cache_layout must run before attach_eviction_ring")
        if self._eviction_ring is not None:
            raise RuntimeError("eviction ring already attached")

        base_addr = int(ring.base_address)
        total_bytes = int(ring.total_bytes)
        status = self._store.register_buffer(base_addr, total_bytes)
        if status != 0:
            raise RuntimeError(
                f"MooncakeDistributedStore.register_buffer failed with status {status} "
                f"for external eviction ring [{base_addr:#x}, {base_addr + total_bytes:#x})"
            )
        self._eviction_ring = ring
        self._eviction_ring_registered_base = base_addr

        gpu_numa = int(getattr(ring, "gpu_numa_node", -1))
        actual_numa = int(getattr(ring, "actual_numa_node", -1))
        pinned = bool(getattr(ring, "is_pinned", False))
        if gpu_numa >= 0 and actual_numa >= 0 and gpu_numa != actual_numa:
            logger.warning(
                f"mooncake-store rank {self._rank}: eviction ring NUMA mismatch "
                f"(gpu_numa={gpu_numa}, actual_numa={actual_numa}); cross-socket writes may be slower"
            )
        num_workers = max(1, int(getattr(self._config, "eviction_num_workers", 4)))
        pop_batch_size = max(1, min(int(getattr(self._config, "eviction_batch_size", 256)), self._batch_size))
        enqueue_timeout_ms = int(getattr(ring, "enqueue_timeout_ms", getattr(self._config, "eviction_enqueue_timeout_ms", 150)))
        logger.warning(
            f"mooncake-store rank {self._rank} attached Host L1 eviction ring: "
            f"{int(ring.capacity_slots)} slots x {int(ring.payload_bytes)} B "
            f"(stride={int(ring.slot_stride)} B, total={total_bytes / _MIB:.1f} MiB, "
            f"pinned={pinned}, gpu_numa={gpu_numa}, actual_numa={actual_numa}, "
            f"workers={num_workers}, pop_batch={pop_batch_size}, enqueue_timeout_ms={enqueue_timeout_ms})"
        )

        self._last_eviction_stats_log_ts = time.monotonic()
        self._eviction_threads = []
        for worker_idx in range(num_workers):
            thread = threading.Thread(
                target=self._drain_eviction_ring,
                name=f"mooncake-store-evict-offload-{self._rank}-{worker_idx}",
                daemon=True,
            )
            thread.start()
            self._eviction_threads.append(thread)

    def register_eviction_tags(self, tags: Sequence[RequestEvictionTags]) -> None:
        """Stage newly computed full-block hashes to attach on commit."""
        if not tags:
            return
        with self._eviction_tags_lock:
            for entry in tags:
                if not entry.block_ordinals:
                    continue
                req_map = self._pending_eviction_tags.setdefault(int(entry.request_id), {})
                for ordinal, block_hash in zip(entry.block_ordinals, entry.block_hashes):
                    req_map.setdefault(int(ordinal), bytes(block_hash))

    def apply_eviction_tags(self, request_id: int, kv_cache, num_committed_blocks: int) -> int:
        """Attach pending external key hashes to newly committed KVCM2 blocks for *request_id*."""
        if not self.eviction_only_save or num_committed_blocks <= 0:
            return 0
        with self._eviction_tags_lock:
            req_map = self._pending_eviction_tags.get(int(request_id))
            if not req_map:
                return 0
            ready_ordinals = sorted(o for o in req_map if o < num_committed_blocks)
            if not ready_ordinals:
                return 0
            ready_hashes = [req_map.pop(o) for o in ready_ordinals]
            if not req_map:
                self._pending_eviction_tags.pop(int(request_id), None)
        setter = getattr(kv_cache, "set_external_block_keys", None)
        if setter is None:
            return 0
        return int(setter(ready_ordinals, ready_hashes))

    def clear_eviction_tags(self, request_id: int) -> None:
        """Discard any uncommitted eviction tags when a request finishes, resets, or cancels."""
        with self._eviction_tags_lock:
            self._pending_eviction_tags.pop(int(request_id), None)

    def eviction_offload_stats(self) -> Dict[str, float]:
        """Snapshot Host L1 eviction-triggered offload counters."""
        with self._eviction_stats_lock:
            stats: Dict[str, float] = {
                "eviction_put_pages": float(self._eviction_put_pages),
                "eviction_put_bytes": float(self._eviction_put_bytes),
                "eviction_dedup_skipped": float(self._eviction_dedup_skipped),
                "eviction_put_failures": float(self._eviction_put_failures),
            }
        ring = self._eviction_ring
        if ring is not None and hasattr(ring, "stats"):
            for key, val in ring.stats().items():
                stats[f"ring_{key}"] = float(val) if not isinstance(val, bool) else (1.0 if val else 0.0)
        return stats

    def _log_eviction_stats(self, *, final: bool = False) -> None:
        if self._eviction_ring is None:
            return
        st = self.eviction_offload_stats()
        tag = "FINAL" if final else "PERIODIC"
        logger.warning(
            f"[EVICTION-RING-STATS] {tag} rank={self._rank} "
            f"enqueued={int(st.get('ring_enqueued_pages', 0))} "
            f"dropped_full={int(st.get('ring_dropped_full_pages', 0))} "
            f"skipped_untagged={int(st.get('ring_skipped_untagged_pages', 0))} "
            f"reserve_evicted={int(st.get('ring_reserve_evicted_pages', 0))} "
            f"bp_waits={int(st.get('ring_backpressure_waits', 0))} "
            f"bp_wait_ms={st.get('ring_backpressure_wait_us', 0.0) / 1000.0:.2f} "
            f"free_slots={int(st.get('ring_free_slots', 0))}/{int(st.get('ring_capacity_slots', 0))} "
            f"put_pages={int(st.get('eviction_put_pages', 0))} "
            f"dedup_skipped={int(st.get('eviction_dedup_skipped', 0))} "
            f"put_failures={int(st.get('eviction_put_failures', 0))}"
        )

    def _maybe_log_eviction_stats(self) -> None:
        interval = float(getattr(self._config, "eviction_stats_log_interval_s", 60.0))
        if interval <= 0.0:
            return
        now = time.monotonic()
        should_log = False
        with self._eviction_stats_lock:
            if now - self._last_eviction_stats_log_ts >= interval:
                self._last_eviction_stats_log_ts = now
                should_log = True
        if should_log:
            self._log_eviction_stats(final=False)

    def wait_for_request_saves(
        self, request_id: int, timeout: float = SAVE_DRAIN_TIMEOUT
    ) -> None:
        """Block until all queued/in-flight saves reading `request_id`'s GPU pages finish."""
        with self._save_done_cond:
            if self._outstanding_saves.get(request_id, 0) <= 0:
                return
            deadline = time.monotonic() + max(0.0, float(timeout))
            while self._outstanding_saves.get(request_id, 0) > 0:
                thread = self._save_thread
                if thread is None or not thread.is_alive():
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise RuntimeError(
                        f"mooncake-store rank {self._rank}: timed out waiting for "
                        f"in-flight saves of request {request_id} before suspend"
                    )
                self._save_done_cond.wait(timeout=remaining)

    def guardrail_stats(self) -> Dict[str, float]:
        """Snapshot GEN-node bandwidth & concurrency guardrail counters."""
        return {
            "max_concurrent_loads": float(self._config.max_concurrent_loads),
            "load_bandwidth_limit_mbps": float(self._config.load_bandwidth_limit_mbps),
            "save_bandwidth_limit_mbps": float(self._config.save_bandwidth_limit_mbps),
            "load_throttled_bytes": float(
                self._load_bucket.total_bytes if self._load_bucket is not None else 0
            ),
            "load_throttle_wait_s": float(
                self._load_bucket.total_wait_s if self._load_bucket is not None else 0.0
            ),
            "save_throttled_bytes": float(
                self._save_bucket.total_bytes if self._save_bucket is not None else 0
            ),
            "save_throttle_wait_s": float(
                self._save_bucket.total_wait_s if self._save_bucket is not None else 0.0
            ),
            "dropped_save_batches": float(self._dropped_save_batches),
        }

    def take_failed_load_requests(self) -> Set[int]:
        """Return and clear request IDs whose last synchronous prefix load failed."""
        failed = set(self._failed_load_requests)
        self._failed_load_requests.clear()
        return failed

    def take_failed_async_load_requests(self) -> Set[int]:
        """Return and clear parked request IDs whose async load failed in the last `get_finished`."""
        with self._load_lock:
            failed = set(self._reported_failed_async_loads)
            self._reported_failed_async_loads.clear()
            return failed

    def drop_bound_saves(self, request_ids: Iterable[int]) -> None:
        """Drop failed-load requests' saves from the metadata bound for this pass."""
        drop_ids = set(request_ids)
        if not drop_ids:
            return
        metadata: Optional[MooncakeStoreMetadata] = self.get_connector_meta()
        if metadata is None or not metadata.saves:
            return
        metadata.saves = [entry for entry in metadata.saves if entry.request_id not in drop_ids]

    def register_kv_caches(self, kv_cache_tensor: torch.Tensor):
        """Reject the V1 single-pool registration, unless capacity-only.

        Raises:
            NotImplementedError: Unless capacity-only. V1 supplies block hashes
                over a single flat block space, while this connector keys pages
                per layer group from a hash chain of its own, so running the V2
                addressing against V1 block ids would mislabel pages.
        """
        if self.capacity_only:
            # Nothing is addressed, so which manager describes the cache does
            # not matter.
            return
        raise NotImplementedError(
            "The mooncake-store connector requires KVCacheManagerV2. Set "
            "kv_cache_config.use_kv_cache_manager_v2=True."
        )

    def register_kv_cache_layout(self, layout: KvCacheLayout) -> None:
        """Register the KV pools with Mooncake and start the save thread."""
        if self._addressing is not None:
            raise RuntimeError("KV cache layout already registered")

        if self.capacity_only:
            # Nothing will ask the store to reach this rank's pages, so the
            # addressing, buffer registration, staging pool and save thread
            # are all skipped.
            logger.warning(
                f"mooncake-store worker rank {self._rank}: capacity-only, so "
                "the KV cache layout is not registered and no page of it is "
                "reachable from the pool."
            )
            return

        validate_layout(layout)
        # Torch's current device is thread-local, so read it here on the
        # executor thread; the save thread would otherwise see device 0.
        if torch.cuda.is_available():
            self._device_index = torch.cuda.current_device()
        if self._config.stage_through_host:
            addressing = PageAddressing(layout)
            self._open_staging(addressing)
        else:
            addressing = PageAddressing(layout, allocation_lookup=allocation_range)
            self._register_pools(addressing)

        self._addressing = addressing
        max_bytes_per_page = max(
            addressing.bytes_per_page(layer_group_id)
            for layer_group_id in addressing.layer_group_ids
        )
        max_read_pages = max(1, self._config.max_read_batch_bytes // max_bytes_per_page)
        self._load_batch_size = min(self._batch_size, max_read_pages)
        for layer_group_id in addressing.layer_group_ids:
            bytes_per_page = addressing.bytes_per_page(layer_group_id)
            self._namespaces[layer_group_id] = self._namespace(
                self._kv_shard_rank, layer_group_id, bytes_per_page
            )
            self._peer_namespaces[layer_group_id] = tuple(
                self._namespace(rank, layer_group_id, bytes_per_page)
                for rank in range(self._kv_shard_world_size)
            )

        if self._config.role.saves and not self._config.eviction_only_save:
            self._save_thread = threading.Thread(
                target=self._drain_saves,
                name=f"mooncake-store-save-{self._rank}",
                daemon=True,
            )
            self._save_thread.start()
            # A thread that cannot bind this rank's device has to fail bringup
            # here, or its requests stay pinned on saves nothing will consume.
            self._save_started.wait()
            with self._save_lock:
                startup_error, self._save_startup_error = self._save_startup_error, None
            if startup_error is not None:
                raise RuntimeError(
                    f"mooncake-store: the save thread for rank {self._rank} "
                    "could not start, so this worker would accept pages it "
                    "could never write to the pool."
                ) from startup_error

        if self._config.async_load and self._config.role.loads:
            self._load_executor = ThreadPoolExecutor(
                max_workers=self._config.load_threads,
                thread_name_prefix=f"mooncake-store-load-{self._rank}",
            )
        if self._config.lookup_async and self._config.role.loads:
            self._lookup_executor = ThreadPoolExecutor(
                max_workers=self._config.lookup_threads,
                thread_name_prefix=f"mooncake-store-lookup-{self._rank}",
            )

        logger.warning(
            f"mooncake-store worker rank {self._rank} registered layout: {addressing.describe()} "
            f"(async_load={self._config.async_load}, load_threads={self._config.load_threads}, "
            f"group_by_target={self._config.group_by_target}, "
            f"lookup_async={self._config.lookup_async}, "
            f"max_inflight_async_loads={self._config.max_inflight_async_loads}, "
            f"selective_lease={self._config.selective_lease}, "
            f"allow_host_cache_tier={self._config.allow_host_cache_tier}, "
            f"max_concurrent_loads={self._config.max_concurrent_loads}, "
            f"load_bw_mbps={self._config.load_bandwidth_limit_mbps}, "
            f"save_bw_mbps={self._config.save_bandwidth_limit_mbps}, "
            f"max_pending_save_batches={self._config.max_pending_save_batches}, "
            f"batch_size={self._batch_size}, load_batch_size={self._load_batch_size})"
        )

    def _register_pools(self, addressing: PageAddressing) -> None:
        """Register the KV pools with Mooncake, one call per allocation.

        All or nothing: a failed piece unregisters the pieces before it.

        Registered once for the life of the worker, which is valid only while
        the pool memory stays mapped. KV pool rebalance would remap it, so
        `PyExecutor._can_pause_for_rebalance` refuses it under a connector.
        """
        ranges = addressing.registration_ranges()
        logger.info(
            f"mooncake-store rank {self._rank} registering {len(ranges)} range(s) "
            f"covering {sum(end - start for start, end in ranges) / _GIB:.1f} GiB"
        )
        if addressing.unresolved_ranges:
            logger.warning(
                f"mooncake-store rank {self._rank} could not ask the driver which "
                "cuMemCreate allocations back "
                f"{len(addressing.unresolved_ranges)} KV pool range(s), so they "
                "are registered whole. A range spanning several allocations "
                "fails registration below."
            )
        # The report queries the driver per range, so build it only when shown.
        if logger.is_debug_enabled():
            logger.debug(format_diagnosis(ranges, self._rank))
        for start, end in ranges:
            status = self._store.register_buffer(start, end - start)
            if status != 0:
                self._unregister_pools()
                # Collected only on failure, so the common path pays nothing.
                raise RuntimeError(
                    f"MooncakeDistributedStore.register_buffer failed with status "
                    f"{status} for [{start:#x}, {end:#x}). Without registration "
                    "the store cannot read or write these pages. Registering "
                    "device memory needs GPUDirect RDMA, and what that requires "
                    f"depends on {PEERMEM_ENV}. Unless it is 0, Mooncake calls "
                    "ibv_reg_mr, which needs the nvidia_peermem module and KV "
                    "pools allocated with gpuDirectRDMACapable=1; either missing "
                    "fails with EFAULT, as does a range crossing two allocations. "
                    f"With {PEERMEM_ENV}=0 it registers through dma-buf, which "
                    "needs neither and fails a crossing range with EINVAL. Set "
                    "stage_through_host to pass pages through pinned host memory "
                    "instead.\n"
                    f"{format_diagnosis(ranges, self._rank)}"
                )
            self._registered_ranges.append((start, end))

    def _unregister_pools(self) -> None:
        """Hand back every KV pool registration, latest first. Idempotent."""
        while self._registered_ranges:
            start, end = self._registered_ranges.pop()
            status = self._store.unregister_buffer(start)
            if status != 0:
                # The memory is the cache manager's, so there is nothing to
                # keep alive here. Log the leak.
                logger.error(
                    f"mooncake-store rank {self._rank}: unregister_buffer failed "
                    f"with status {status} for [{start:#x}, {end:#x})."
                )

    def _open_staging(self, addressing: PageAddressing) -> None:
        """Allocate and register the pinned slots pages will pass through.

        Only the directions this role drives get a pool, since each one costs
        a pinned allocation of its own.
        """
        max_bytes_per_page = max(
            addressing.bytes_per_page(layer_group_id)
            for layer_group_id in addressing.layer_group_ids
        )
        slot_bytes, num_slots = plan_slot_geometry(
            max_bytes_per_page,
            self._config.transfer_batch_size,
            MAX_STAGING_BUFFER_BYTES,
        )
        if self._config.role.loads:
            self._load_staging = HostStagingPool(
                slot_bytes=slot_bytes,
                num_slots=num_slots,
                store=self._store,
                label="load",
            )
        if self._config.role.saves and not self._config.eviction_only_save:
            self._save_staging = HostStagingPool(
                slot_bytes=slot_bytes,
                num_slots=num_slots,
                store=self._store,
                label="save",
            )
        self._batch_size = min(self._config.transfer_batch_size, num_slots)
        if self._batch_size < self._config.transfer_batch_size:
            logger.warning(
                f"mooncake-store rank {self._rank} reduced its transfer batch from "
                f"{self._config.transfer_batch_size} to {self._batch_size} pages: "
                f"staging {max_bytes_per_page} B pages within the "
                f"{MAX_STAGING_BUFFER_BYTES} B pinned-memory ceiling does not fit "
                f"more. Lower transfer_batch_size to make the reduction explicit."
            )

    def _namespace(self, rank: int, layer_group_id: int, bytes_per_page: int) -> KeyNamespace:
        return KeyNamespace(
            namespace=self._config.namespace,
            model_key=self._model_key,
            rank=rank,
            world_size=self._kv_shard_world_size,
            layer_group_id=layer_group_id,
            tokens_per_block=self._addressing.tokens_per_block,
            bytes_per_page=bytes_per_page,
        )

    # ---- leader-facing lookup ----

    @property
    def config(self) -> MooncakeStoreConnectorConfig:
        """The resolved connector configuration."""
        return self._config

    @property
    def is_registered(self) -> bool:
        """Whether a KV cache layout has been registered yet."""
        return self._addressing is not None

    def _keys_for_blocks(self, block_hashes: Sequence[bytes]) -> Tuple[List[str], int]:
        keys: List[str] = []
        for block_hash in block_hashes:
            for namespaces in self._peer_namespaces.values():
                keys.extend(namespace.key(block_hash) for namespace in namespaces)
        keys_per_block = len(keys) // len(block_hashes)
        return keys, keys_per_block

    def _probe_keys_exist(self, keys: List[str], *, lease_free: bool) -> List[int]:
        if lease_free and self._store_supports_probe_key is not False:
            probe_fn = getattr(self._store, "batch_probe_key", None)
            if probe_fn is not None:
                try:
                    present = probe_fn(keys, "none", 1)
                    self._store_supports_probe_key = True
                    return present
                except TypeError:
                    try:
                        present = probe_fn(keys)
                        self._store_supports_probe_key = True
                        return present
                    except Exception:
                        self._store_supports_probe_key = False
                except Exception:
                    self._store_supports_probe_key = False
            else:
                self._store_supports_probe_key = False
        return self._store.batch_is_exist(keys)

    def count_prefix_hit(
        self, block_hashes: Sequence[bytes], *, grant_lease: Optional[bool] = None
    ) -> int:
        """How many leading blocks of `block_hashes` are fully present.

        A block counts only when every layer group and every rank has its
        page, since a prefix is replayed as a whole. The scan stops at the
        first incomplete block, a later hit being unusable on its own.

        Args:
            block_hashes: Candidate hashes in block order.
            grant_lease: Override lease behavior. When False (or when None and
                `selective_lease=True`), probes via `batch_probe_key(..., "none")`
                if supported so unscheduled candidates do not hold Master leases.

        Returns:
            Length of the usable prefix, in blocks.
        """
        if not block_hashes or self._addressing is None:
            return 0

        keys, keys_per_block = self._keys_for_blocks(block_hashes)
        lease_free = (
            not grant_lease if grant_lease is not None else self._config.selective_lease
        )

        try:
            present = self._probe_keys_exist(keys, lease_free=lease_free)
        except Exception as exc:
            logger.warning(
                f"mooncake-store lookup failed; treating as a miss: "
                f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            )
            return 0

        if len(present) != len(keys):
            logger.warning(
                f"mooncake-store prefix probe returned {len(present)} results for "
                f"{len(keys)} keys; treating as a miss"
            )
            return 0

        hit_blocks = 0
        for index in range(len(block_hashes)):
            window = present[index * keys_per_block : (index + 1) * keys_per_block]
            # Mooncake reports 1 for present, 0 for absent and a negative value
            # for a failed probe. Anything but a definite 1 is treated as a miss.
            if not all(status == 1 for status in window):
                break
            hit_blocks += 1
        return hit_blocks

    def grant_prefix_lease(self, block_hashes: Sequence[bytes]) -> None:
        """Grant Master read leases on keys about to be loaded under `selective_lease`."""
        if (
            not block_hashes
            or self._addressing is None
            or not self._config.selective_lease
            or self._store_supports_probe_key is False
        ):
            return
        keys, _ = self._keys_for_blocks(block_hashes)
        try:
            self._store.batch_is_exist(keys)
        except Exception as exc:
            logger.debug(
                f"mooncake-store selective lease grant failed: {type(exc).__name__}: {exc}"
            )

    def submit_async_lookup(self, block_hashes: Sequence[bytes]):
        """Submit a non-blocking prefix hit count to the background lookup pool."""
        if not block_hashes or self._addressing is None:
            return None
        if self._lookup_executor is None:
            self._lookup_executor = ThreadPoolExecutor(
                max_workers=self._config.lookup_threads,
                thread_name_prefix=f"mooncake-store-lookup-{self._rank}",
            )
        hashes_snapshot = tuple(block_hashes)
        return self._lookup_executor.submit(
            self.count_prefix_hit,
            hashes_snapshot,
            grant_lease=not self._config.selective_lease,
        )

    def submit_async_lookup_for_chain(
        self,
        chain,
        tokens: Sequence[int],
        first_block: int,
        last_block: int,
    ):
        """Extend *chain* and probe Mooncake on the background lookup pool (0ms main-thread hashing)."""
        if first_block >= last_block or self._addressing is None:
            return None
        if self._lookup_executor is None:
            self._lookup_executor = ThreadPoolExecutor(
                max_workers=self._config.lookup_threads,
                thread_name_prefix=f"mooncake-store-lookup-{self._rank}",
            )
        tokens_snapshot = list(tokens)
        grant_lease = not self._config.selective_lease

        def _hash_and_probe() -> int:
            hashes = chain.extend(tokens_snapshot)
            candidates = tuple(hashes[first_block:last_block])
            if not candidates:
                return 0
            return self.count_prefix_hit(candidates, grant_lease=grant_lease)

        return self._lookup_executor.submit(_hash_and_probe)

    def _batch_get_into_multi_buffers(
        self,
        keys: List[str],
        addresses: List[List[int]],
        sizes: List[List[int]],
    ):
        """Invoke `batch_get_into_multi_buffers` with GEN bandwidth/concurrency guardrails."""
        if self._load_bucket is not None:
            batch_bytes = sum(sum(page_sizes) for page_sizes in sizes)
            self._load_bucket.consume(batch_bytes)
        sem_ctx = self._load_semaphore if self._load_semaphore is not None else contextlib.nullcontext()
        with sem_ctx:
            if self._config.group_by_target and self._store_supports_group_by_target is not False:
                try:
                    results = self._store.batch_get_into_multi_buffers(
                        keys, addresses, sizes, True
                    )
                    self._store_supports_group_by_target = True
                    return results
                except TypeError:
                    self._store_supports_group_by_target = False
            return self._store.batch_get_into_multi_buffers(keys, addresses, sizes)

    # ---- load path ----

    def bind_connector_meta(self, metadata) -> None:
        super().bind_connector_meta(metadata)
        self._capture_eviction_tags(metadata)

    def _capture_eviction_tags(self, metadata: Optional[MooncakeStoreMetadata]) -> None:
        if metadata is None or not self.eviction_only_save:
            return
        tags = getattr(metadata, "eviction_tags", None)
        if tags:
            pending = list(tags)
            if isinstance(tags, list):
                tags.clear()
            self.register_eviction_tags(pending)

    def start_load_kv(self, stream: torch.cuda.Stream):
        """Dispatch async prefix loads non-blockingly and execute any synchronous loads."""
        self._failed_load_requests.clear()
        metadata: Optional[MooncakeStoreMetadata] = self.get_connector_meta()
        if metadata is None:
            return
        self._capture_eviction_tags(metadata)

        async_loads = getattr(metadata, "async_loads", None)
        if async_loads:
            pending = list(async_loads)
            if isinstance(async_loads, list):
                async_loads.clear()
            self._submit_async_loads(pending)

        if not metadata.loads:
            return

        keys, addresses, sizes, page_req_ids, total_pages = self._resolve_with_request_ids(
            metadata.loads
        )
        if not keys:
            return

        if self._config.selective_lease and self._store_supports_probe_key is not False:
            try:
                self._store.batch_is_exist(keys)
            except Exception as exc:
                logger.debug(
                    f"mooncake-store sync load selective lease grant failed: "
                    f"{type(exc).__name__}: {exc}"
                )

        staging = self._load_staging
        handle = _stream_handle(stream) if staging is not None else 0
        if staging is None:
            # The previous pass may still write a recycled target page, e.g. the
            # last token of a request that stopped there. Only the loading
            # requests' pages are waited for, so a load into free pages still
            # overlaps that pass.
            fence = self.get_allocation_fence()
            if fence is None:
                raise RuntimeError(
                    "mooncake-store: a zero-copy load has no allocation fence to "
                    "wait on, so the NIC could write pages earlier GPU work still "
                    "owns. The KV cache manager must offer wait_allocation_fences; "
                    "KVCacheManagerV2 does."
                )
            fence({entry.request_id for entry in metadata.loads})

        for batch_keys, batch_addresses, batch_sizes, batch_req_ids in _batched_reads(
            keys,
            addresses,
            sizes,
            page_req_ids,
            self._load_batch_size,
            self._config.max_read_batch_bytes,
        ):
            if staging is None:
                target_addresses, target_sizes = list(batch_addresses), list(batch_sizes)
            else:
                target_addresses, target_sizes = describe_batch_for_get(staging, batch_sizes)
            results = self._batch_get_into_multi_buffers(
                list(batch_keys), target_addresses, target_sizes
            )
            if len(results) != len(batch_keys):
                failed_indices = list(range(len(batch_keys)))
            else:
                failed_indices = [
                    index
                    for index, result in enumerate(results)
                    if not isinstance(result, int) or result < 0
                ]
            if failed_indices:
                failed_keys = [batch_keys[index] for index in failed_indices]
                if not self.reports_failed_loads:
                    # The runtime already counted these tokens as computed, so a
                    # partial load would leave the forward pass reading
                    # uninitialized KV and silently producing wrong tokens.
                    raise RuntimeError(
                        f"mooncake-store failed to load {len(failed_keys)} of "
                        f"{len(batch_keys)} pages; the affected KV slots were already "
                        f"reported as computed. First failure: {failed_keys[:1]}"
                    )
                failed_reqs = {batch_req_ids[index] for index in failed_indices}
                self._failed_load_requests.update(failed_reqs)
                logger.warning(
                    f"mooncake-store rank {self._rank} failed to load {len(failed_keys)} of "
                    f"{len(batch_keys)} pages for requests {sorted(failed_reqs)}; "
                    f"reporting for local recompute fallback. First failure: {failed_keys[:1]}"
                )
                if staging is not None:
                    surviving = [
                        index
                        for index, req_id in enumerate(batch_req_ids)
                        if req_id not in self._failed_load_requests
                    ]
                    if surviving:
                        unstage_batch_after_get(
                            staging, batch_addresses, batch_sizes, handle, only=surviving
                        )
                        _sync_stream(handle)
                continue
            if staging is not None:
                # Only reached once every page in the batch landed, so no slot
                # holding a failed read is copied over a device page.
                unstage_batch_after_get(staging, batch_addresses, batch_sizes, handle)
                # The next batch reuses the slots and the forward pass reads
                # these pages, so the scatter has to complete before either.
                _sync_stream(handle)

        logger.debug(f"mooncake-store rank {self._rank} loaded {total_pages} pages")

    def _submit_async_loads(self, async_loads: Sequence[RequestTransfers]) -> None:
        """Queue asynchronous prefix loads on the background thread pool and return immediately."""
        staging = self._load_staging
        fence = self.get_allocation_fence() if staging is None else None
        if staging is None and fence is None and any(entry.pages for entry in async_loads):
            raise RuntimeError(
                "mooncake-store: an async zero-copy load has no allocation fence to "
                "wait on, so the NIC could write pages earlier GPU work still owns. "
                "The KV cache manager must offer wait_allocation_fences; "
                "KVCacheManagerV2 does."
            )
        if self._load_executor is None:
            self._load_executor = ThreadPoolExecutor(
                max_workers=self._config.load_threads,
                thread_name_prefix=f"mooncake-store-load-{self._rank}",
            )
        for entry in async_loads:
            if not entry.pages:
                with self._load_lock:
                    self._completed_async_loads.add(entry.request_id)
                continue
            keys, addresses, sizes, _ = self._resolve([entry])
            if not keys:
                with self._load_lock:
                    self._completed_async_loads.add(entry.request_id)
                continue
            with self._load_lock:
                self._inflight_async_loads.add(entry.request_id)
            self._load_executor.submit(
                self._execute_async_load,
                entry.request_id,
                keys,
                addresses,
                sizes,
                fence,
            )

    def _execute_async_load(
        self,
        request_id: int,
        keys: List[str],
        addresses: List[List[int]],
        sizes: List[List[int]],
        fence,
    ) -> None:
        """Pull one request's prefix pages on a background worker thread."""
        staging = self._load_staging
        failed_exc: Optional[BaseException] = None
        load_failed = False
        first_failed_key: Optional[str] = None
        try:
            if self._device_index is not None and torch.cuda.is_available():
                torch.cuda.set_device(self._device_index)
            if staging is None:
                fence({request_id})
            if self._config.selective_lease and self._store_supports_probe_key is not False:
                try:
                    self._store.batch_is_exist(keys)
                except Exception as exc:
                    logger.debug(
                        f"mooncake-store async load selective lease grant failed for "
                        f"request {request_id}: {type(exc).__name__}: {exc}"
                    )
            load_stream = (
                torch.cuda.Stream()
                if staging is not None and torch.cuda.is_available()
                else None
            )
            handle = _stream_handle(load_stream) if staging is not None else 0
            req_ids = [request_id] * len(keys)
            for batch_keys, batch_addresses, batch_sizes, _ in _batched_reads(
                keys,
                addresses,
                sizes,
                req_ids,
                self._load_batch_size,
                self._config.max_read_batch_bytes,
            ):
                if staging is None:
                    results = self._batch_get_into_multi_buffers(
                        list(batch_keys), list(batch_addresses), list(batch_sizes)
                    )
                    if len(results) != len(batch_keys):
                        load_failed = True
                        first_failed_key = batch_keys[0]
                        break
                    for idx, result in enumerate(results):
                        if not isinstance(result, int) or result < 0:
                            load_failed = True
                            first_failed_key = batch_keys[idx]
                            break
                    if load_failed:
                        break
                else:
                    with self._load_staging_lock:
                        target_addresses, target_sizes = describe_batch_for_get(
                            staging, batch_sizes
                        )
                        results = self._batch_get_into_multi_buffers(
                            list(batch_keys), target_addresses, target_sizes
                        )
                        if len(results) != len(batch_keys) or any(
                            not isinstance(r, int) or r < 0 for r in results
                        ):
                            load_failed = True
                            for idx, result in enumerate(results):
                                if not isinstance(result, int) or result < 0:
                                    first_failed_key = batch_keys[idx]
                                    break
                            if first_failed_key is None:
                                first_failed_key = batch_keys[0]
                            break
                        unstage_batch_after_get(staging, batch_addresses, batch_sizes, handle)
                        _sync_stream(handle)
        except Exception as exc:
            load_failed = True
            failed_exc = exc

        if load_failed:
            err_detail = (
                f"{type(failed_exc).__name__}: {failed_exc}"
                if failed_exc is not None
                else f"first failure key={first_failed_key}"
            )
            if self.reports_failed_loads:
                logger.warning(
                    f"mooncake-store rank {self._rank} async load failed for request "
                    f"{request_id} ({err_detail}); reporting for local recompute fallback"
                )
            else:
                logger.error(
                    f"mooncake-store rank {self._rank} async load failed for request "
                    f"{request_id} ({err_detail})"
                )

        with self._load_lock:
            self._inflight_async_loads.discard(request_id)
            if load_failed:
                if self.reports_failed_loads:
                    self._failed_async_loads.add(request_id)
                elif self._async_load_fatal_error is None:
                    self._async_load_fatal_error = (
                        failed_exc
                        if isinstance(failed_exc, RuntimeError)
                        else RuntimeError(
                            f"mooncake-store async load failed for request {request_id}: "
                            f"{first_failed_key or failed_exc}"
                        )
                    )
            self._completed_async_loads.add(request_id)

    def wait_for_layer_load(self, layer_idx: int, stream: torch.cuda.Stream):
        """No-op: loads complete in `start_load_kv`.

        Transfers are whole pages, so every layer of a group lands in one
        store call and nothing is outstanding when the first layer runs.
        """

    def save_kv_layer(self, layer_idx: int, stream: torch.cuda.Stream):
        """No-op: saves are submitted once per pass in `wait_for_save`.

        A page is only complete when every layer of its group has written its
        slice, so there is no correct per-layer submission point.
        """

    # ---- save path ----

    def wait_for_save(self, stream: torch.cuda.Stream):
        """Hand this pass's saves to the background thread, gated on an event."""
        metadata: Optional[MooncakeStoreMetadata] = self.get_connector_meta()
        self._capture_eviction_tags(metadata)
        if metadata is None or not metadata.saves or not self._config.role.saves or self._config.eviction_only_save:
            return

        if (
            self._config.max_pending_save_batches > 0
            and self._save_queue.qsize() >= self._config.max_pending_save_batches
        ):
            self._dropped_save_batches += 1
            logger.warning_once(
                f"mooncake-store rank {self._rank}: save queue backlog reached "
                f"max_pending_save_batches={self._config.max_pending_save_batches}; "
                "shedding best-effort save batch to prevent CTX GPU HBM pinning",
                key="mooncake-store-save-backpressure",
            )
            return

        # The pages are written by kernels still queued on this stream, so the
        # event is the handoff: the thread reads GPU memory only after the
        # pass retires, without the executor loop waiting for it.
        event = torch.cuda.Event()
        event.record(stream)

        with self._save_lock:
            for transfers in metadata.saves:
                self._outstanding_saves[transfers.request_id] += 1
        self._save_queue.put((event, list(metadata.saves)))

    def get_finished(
        self, finished_gen_req_ids: List[int], started_loading_req_ids: List[int]
    ) -> Tuple[List[int], List[int]]:
        """Report which requests' saves and asynchronous loads have landed."""
        with self._save_lock:
            self._closed_requests.update(finished_gen_req_ids)
            finished_saving = [
                request_id
                for request_id in self._closed_requests
                if self._outstanding_saves.get(request_id, 0) == 0
            ]
            for request_id in finished_saving:
                self._closed_requests.discard(request_id)
                self._outstanding_saves.pop(request_id, None)

        if not self._config.async_load:
            return finished_saving, list(started_loading_req_ids)

        with self._load_lock:
            if self._async_load_fatal_error is not None:
                exc, self._async_load_fatal_error = self._async_load_fatal_error, None
                raise exc
            self._known_async_loads.update(started_loading_req_ids)
            ready_loads = self._completed_async_loads & self._known_async_loads
            self._completed_async_loads -= ready_loads
            self._known_async_loads -= ready_loads
            failed_now = self._failed_async_loads & ready_loads
            self._failed_async_loads -= failed_now
            self._reported_failed_async_loads = set(failed_now)

        return finished_saving, sorted(ready_loads)

    def _drain_saves(self) -> None:
        try:
            # A new thread starts on device 0, so adopt the device captured on
            # the executor thread. Otherwise the stream below belongs to
            # device 0 while the KV pointers belong to the rank's device, and
            # the copy fails with cudaErrorInvalidValue on every rank but 0.
            if self._device_index is not None:
                torch.cuda.set_device(self._device_index)
            if self._save_staging is not None and torch.cuda.is_available():
                # Owned by this thread so the gather never queues behind the
                # executor's work.
                self._save_stream = torch.cuda.Stream()
        except Exception as exc:
            # Fatal, unlike a failure in the transfer loop below: a thread that
            # died here leaves every later save outstanding against nothing, so
            # the requests holding those pages never retire and the worker
            # looks merely slow.
            logger.error(
                f"mooncake-store save thread failed to start on rank {self._rank}: "
                f"{type(exc).__name__}: {exc}"
            )
            with self._save_lock:
                if self._save_startup_error is None:
                    self._save_startup_error = exc
            return
        finally:
            self._save_started.set()
        while True:
            item = self._save_queue.get()
            if item is None:
                return
            event, transfers = item
            try:
                event.synchronize()
                self._put(transfers)
            except Exception as exc:
                # Broad on purpose: this is the thread boundary. The batch is
                # dropped and the request retired by the `finally` below, the
                # same policy `_put` applies to a negative store status.
                logger.error(
                    f"mooncake-store dropped a save batch on rank {self._rank}: "
                    f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
                )
            finally:
                with self._save_done_cond:
                    for entry in transfers:
                        remaining = self._outstanding_saves.get(entry.request_id, 0) - 1
                        if remaining <= 0:
                            self._outstanding_saves.pop(entry.request_id, None)
                        else:
                            self._outstanding_saves[entry.request_id] = remaining
                    self._save_done_cond.notify_all()

    def _build_replicate_config(self):
        """Build a Mooncake ReplicateConfig when local-first placement is requested."""
        if not self._config.prefer_alloc_in_same_node and not self._config.preferred_segment:
            return None
        from mooncake.store import ReplicateConfig

        cfg = ReplicateConfig()
        cfg.replica_num = 1
        if self._config.prefer_alloc_in_same_node:
            cfg.prefer_alloc_in_same_node = True
        if self._config.preferred_segment:
            cfg.preferred_segment = self._config.preferred_segment
        return cfg

    def _put(self, transfers: Sequence[RequestTransfers]) -> None:
        keys, addresses, sizes, _ = self._resolve(transfers)
        if not keys:
            return

        staging = self._save_staging
        handle = _stream_handle(self._save_stream) if staging is not None else 0
        replicate_config = self._build_replicate_config()

        for batch in zip(
            _batched(keys, self._batch_size),
            _batched(addresses, self._batch_size),
            _batched(sizes, self._batch_size),
        ):
            batch_keys, batch_addresses, batch_sizes = batch
            # Skip pages another rank or another instance already wrote. The
            # scheduler holds no store handle, and the answer changes between
            # the time it builds metadata and now.
            present = self._store.batch_is_exist(list(batch_keys))
            pending = [
                index
                for index, status in enumerate(present)
                if status != 1  # absent, or a failed probe we retry as a write
            ]
            if not pending:
                continue
            source_addresses = [batch_addresses[i] for i in pending]
            source_sizes = [batch_sizes[i] for i in pending]
            if staging is not None:
                # Gathered after the existence filter, so a page already in the
                # pool costs no copy.
                source_addresses, source_sizes = stage_batch_for_put(
                    staging, source_addresses, source_sizes, handle
                )
                # The store reads the slots on this thread, so fill them first.
                _sync_stream(handle)
            pending_keys = [batch_keys[i] for i in pending]
            if self._save_bucket is not None:
                put_bytes = sum(sum(page_sizes) for page_sizes in source_sizes)
                self._save_bucket.consume(put_bytes)
            if replicate_config is not None:
                results = self._store.batch_put_from_multi_buffers(
                    pending_keys,
                    source_addresses,
                    source_sizes,
                    replicate_config,
                )
            else:
                results = self._store.batch_put_from_multi_buffers(
                    pending_keys,
                    source_addresses,
                    source_sizes,
                )
            failures = sum(1 for result in results if not isinstance(result, int) or result < 0)
            if failures:
                # A dropped write only costs a future cache miss, which is not
                # worth failing a request that already answered.
                logger.warning(
                    f"mooncake-store rank {self._rank} failed to save {failures} of "
                    f"{len(pending)} pages"
                )

    def _drain_eviction_ring(self) -> None:
        """Background consumer draining evicted Host L1 pages into Mooncake L2/L3."""
        ring = self._eviction_ring
        if ring is None:
            return
        pop_max = max(1, min(int(getattr(self._config, "eviction_batch_size", 256)), self._batch_size))
        while True:
            try:
                batch = ring.pop_batch(pop_max, 50)
            except Exception as exc:
                logger.error(
                    f"mooncake-store rank {self._rank}: eviction ring pop_batch failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                if self._stop_event.is_set() or getattr(ring, "is_closed", False):
                    return
                continue
            if not batch:
                self._maybe_log_eviction_stats()
                if self._stop_event.is_set() or getattr(ring, "is_closed", False):
                    return
                continue
            slot_indices = [int(item[0]) for item in batch]
            try:
                self._put_evicted_batch(ring, batch)
            except Exception as exc:
                logger.error(
                    f"mooncake-store rank {self._rank}: dropped Host-eviction offload batch: "
                    f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
                )
            finally:
                ring.release_slots(slot_indices)
            self._maybe_log_eviction_stats()

    def _put_evicted_batch(self, ring, batch) -> None:
        base_addr = int(ring.base_address)
        slot_stride = int(ring.slot_stride)
        keys: List[str] = []
        addresses: List[List[int]] = []
        sizes: List[List[int]] = []
        for slot_idx, lg_id, payload_bytes, block_hash in batch:
            namespace = self._namespaces.get(int(lg_id))
            if namespace is None:
                continue
            keys.append(namespace.key(bytes(block_hash)))
            addresses.append([base_addr + int(slot_idx) * slot_stride])
            sizes.append([int(payload_bytes)])
        if not keys:
            return

        present = self._store.batch_is_exist(list(keys))
        pending = [idx for idx, status in enumerate(present) if status != 1]
        dedup_count = len(keys) - len(pending)
        if dedup_count:
            with self._eviction_stats_lock:
                self._eviction_dedup_skipped += dedup_count
        if not pending:
            return

        pending_keys = [keys[i] for i in pending]
        pending_addrs = [addresses[i] for i in pending]
        pending_sizes = [sizes[i] for i in pending]
        put_bytes = sum(s[0] for s in pending_sizes)
        if self._save_bucket is not None:
            self._save_bucket.consume(put_bytes)

        replicate_config = self._build_replicate_config()
        if replicate_config is not None:
            results = self._store.batch_put_from_multi_buffers(
                pending_keys, pending_addrs, pending_sizes, replicate_config
            )
        else:
            results = self._store.batch_put_from_multi_buffers(
                pending_keys, pending_addrs, pending_sizes
            )
        failures = sum(1 for result in results if not isinstance(result, int) or result < 0)
        succeeded = len(pending) - failures
        succeeded_bytes = sum(
            pending_sizes[i][0]
            for i, result in enumerate(results)
            if isinstance(result, int) and result >= 0
        )
        with self._eviction_stats_lock:
            self._eviction_put_pages += succeeded
            self._eviction_put_bytes += succeeded_bytes
            if failures:
                self._eviction_put_failures += failures
        if failures:
            logger.warning(
                f"mooncake-store rank {self._rank} failed Host-eviction offload for "
                f"{failures} of {len(pending)} pages"
            )

    # ---- shared ----

    def _resolve(
        self, transfers: Sequence[RequestTransfers]
    ) -> Tuple[List[str], List[List[int]], List[List[int]], int]:
        """Expand per-request page transfers into parallel store call arguments."""
        keys, addresses, sizes, _, pages = self._resolve_with_request_ids(transfers)
        return keys, addresses, sizes, pages

    def _resolve_with_request_ids(
        self, transfers: Sequence[RequestTransfers]
    ) -> Tuple[List[str], List[List[int]], List[List[int]], List[int], int]:
        """Expand per-request page transfers into parallel store call arguments with owner IDs."""
        if self._addressing is None:
            raise RuntimeError("KV cache layout has not been registered")
        keys: List[str] = []
        addresses: List[List[int]] = []
        sizes: List[List[int]] = []
        request_ids: List[int] = []
        pages = 0
        for entry in transfers:
            for page in entry.pages:
                namespace = self._namespaces.get(page.layer_group_id)
                if namespace is None:
                    raise KeyError(
                        f"layer group {page.layer_group_id} is not in the registered "
                        "layout; the scheduler and worker disagree about the model"
                    )
                page_addresses, page_sizes = self._addressing.buffers(
                    page.layer_group_id, page.page_index
                )
                keys.append(namespace.key(page.block_hash))
                addresses.append(page_addresses)
                sizes.append(page_sizes)
                request_ids.append(entry.request_id)
                pages += 1
        return keys, addresses, sizes, request_ids, pages

    def shutdown(self) -> None:
        """Stop the background lookup, load and save threads, then release buffers. Idempotent."""
        self._stop_event.set()
        lookup_executor, self._lookup_executor = self._lookup_executor, None
        if lookup_executor is not None:
            lookup_executor.shutdown(wait=True, cancel_futures=True)
        load_executor, self._load_executor = self._load_executor, None
        if load_executor is not None:
            load_executor.shutdown(wait=True)
        thread = self._save_thread
        if thread is not None:
            self._save_queue.put(None)
            thread.join(timeout=SAVE_DRAIN_TIMEOUT)
            if thread.is_alive():
                # The thread reads the KV pools through the store handle and
                # the staging slots below, so releasing either takes the memory
                # out from under a transfer in flight. Leaking both is the safer
                # end: the process is going down anyway, the thread is a daemon
                # and does not hold it open, and a later call retries the join.
                logger.error(
                    f"mooncake-store rank {self._rank}: the save thread did not stop "
                    f"within {SAVE_DRAIN_TIMEOUT:g}s, so the store handle and its "
                    "staging buffers are left in place rather than freed under a "
                    "transfer still reading them."
                )
                return
            self._save_thread = None
        evict_ring = self._eviction_ring
        if evict_ring is not None:
            evict_ring.close()
        evict_threads = list(self._eviction_threads)
        if evict_threads:
            still_alive = []
            for evict_thread in evict_threads:
                evict_thread.join(timeout=SAVE_DRAIN_TIMEOUT)
                if evict_thread.is_alive():
                    still_alive.append(evict_thread)
            if still_alive:
                logger.error(
                    f"mooncake-store rank {self._rank}: {len(still_alive)} Host-eviction offload "
                    f"thread(s) did not stop within {SAVE_DRAIN_TIMEOUT:g}s; retaining ring "
                    "registration until exit."
                )
                return
            self._eviction_threads = []
        if evict_ring is not None:
            self._log_eviction_stats(final=True)
        if self._store is not None:
            if self._eviction_ring_registered_base is not None:
                ring_base, self._eviction_ring_registered_base = (
                    self._eviction_ring_registered_base,
                    None,
                )
                status = self._store.unregister_buffer(ring_base)
                if status != 0:
                    logger.error(
                        f"mooncake-store rank {self._rank}: unregister_buffer failed with "
                        f"status {status} for eviction ring {ring_base:#x}."
                    )
            # Before the store closes and the cache manager frees the pools,
            # so the fabric holds no registration over memory handed out again.
            self._unregister_pools()
        store, self._store = self._store, None
        if store is not None:
            try:
                store.close()
            except Exception as exc:
                logger.warning(
                    f"mooncake-store close failed: {type(exc).__name__}: {exc}\n"
                    f"{traceback.format_exc()}"
                )
        # Released only after the store is closed, since it holds registrations
        # against this memory.
        self._eviction_ring = None
        self._load_staging = None
        self._save_staging = None
        self._save_stream = None
        global _LOCAL_WORKER
        if _LOCAL_WORKER is self:
            _LOCAL_WORKER = None
            _LOCAL_WORKER_READY.clear()

    def __del__(self):
        try:
            self.shutdown()
        except Exception:  # noqa: S110 - interpreter teardown, nothing left to report to
            pass
