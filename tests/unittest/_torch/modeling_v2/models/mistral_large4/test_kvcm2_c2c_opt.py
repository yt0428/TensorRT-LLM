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

"""Functional invariants and 95%-reuse replay tests for KVCM2 GPU->Disk retained-copy bypass."""

from __future__ import annotations

import ctypes
import tempfile
import time
from pathlib import Path
from typing import cast

import pytest
import torch

from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    CacheLevel,
    CudaStream,
    DiskCacheTierConfig,
    DiskReadStatus,
    GpuCacheTierConfig,
    HostCacheTierConfig,
    KVCacheEventManager,
    KVCacheManager,
    KVCacheManagerConfig,
    KVCacheUpdatedData,
    LayerId,
    TokenId,
    TokenIdExt,
    _introspection,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")

_TOKENS_PER_BLOCK = 4
_SLOT_BYTES = (
    256 * 1024
)  # 256 KiB per block (clean 2 MiB slab multiple, 4 KiB-aligned for O_DIRECT)
_CUDA_MEMCPY_H2D = 1
_CUDA_MEMCPY_D2H = 2

_CUDART: ctypes.CDLL | None = None


def _cudart() -> ctypes.CDLL:
    global _CUDART
    if _CUDART is None:
        for lib in ("libcudart.so", "libcudart.so.13", "libcudart.so.12"):
            try:
                _CUDART = ctypes.CDLL(lib)
                break
            except OSError:
                continue
        if _CUDART is None:
            raise RuntimeError("Failed to load libcudart")
        _CUDART.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        _CUDART.cudaMemcpyAsync.restype = ctypes.c_int
        _CUDART.cudaMemsetAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        _CUDART.cudaMemsetAsync.restype = ctypes.c_int
    return _CUDART


def _make_manager(
    disk_dir: str,
    *,
    gpu_slots: int = 32,
    host_slots: int = 32,
    disk_slots: int = 256,
    slot_bytes: int = _SLOT_BYTES,
    keep_copy_after_restore: bool = True,
    write_through: bool = True,
    direct_io: bool = False,
    event_manager: KVCacheEventManager | None = None,
) -> KVCacheManager:
    config = KVCacheManagerConfig(
        tokens_per_block=_TOKENS_PER_BLOCK,
        cache_tiers=[
            GpuCacheTierConfig(quota=gpu_slots * slot_bytes),
            HostCacheTierConfig(quota=host_slots * slot_bytes),
            DiskCacheTierConfig(
                quota=disk_slots * slot_bytes,
                path=disk_dir,
                num_io_threads=4,
                keep_copy_after_restore=keep_copy_after_restore,
                write_through=write_through,
                direct_io=direct_io,
            ),
        ],
        layers=[
            AttentionLayerConfig(
                layer_id=LayerId(0),
                buffers=[BufferConfig(role="key", size=slot_bytes)],
            )
        ],
        enable_stats=True,
    )
    return KVCacheManager(config, event_manager)


def _stream_handle(stream: torch.cuda.Stream) -> CudaStream:
    return cast(CudaStream, int(stream.cuda_stream))


def _page_address(manager: KVCacheManager, slot_id: int) -> int:
    base = int(manager.get_mem_pool_base_address(LayerId(0), "key"))
    stride = int(manager.get_page_stride(LayerId(0), "key"))
    return base + slot_id * stride


def _fill_blocks(
    manager: KVCacheManager,
    slot_ids: list[int],
    seed_offset: int,
    stream: torch.cuda.Stream,
    slot_bytes: int = _SLOT_BYTES,
) -> None:
    rt = _cudart()
    for i, slot_id in enumerate(slot_ids):
        byte_val = (seed_offset + i) & 0xFF
        rc = rt.cudaMemsetAsync(
            ctypes.c_void_p(_page_address(manager, slot_id)),
            byte_val,
            slot_bytes,
            ctypes.c_void_p(int(stream.cuda_stream)),
        )
        assert rc == 0


def _verify_blocks(
    manager: KVCacheManager,
    slot_ids: list[int],
    seed_offset: int,
    stream: torch.cuda.Stream,
    slot_bytes: int = _SLOT_BYTES,
) -> int:
    rt = _cudart()
    host_buf = (ctypes.c_ubyte * slot_bytes)()
    mismatches = 0
    for i, slot_id in enumerate(slot_ids):
        rc = rt.cudaMemcpyAsync(
            ctypes.byref(host_buf),
            ctypes.c_void_p(_page_address(manager, slot_id)),
            slot_bytes,
            _CUDA_MEMCPY_D2H,
            ctypes.c_void_p(int(stream.cuda_stream)),
        )
        assert rc == 0
        stream.synchronize()
        expected = (seed_offset + i) & 0xFF
        raw = bytes(host_buf)
        if raw != bytes([expected]) * slot_bytes:
            mismatches += 1
    return mismatches


def _commit_sequence(
    manager: KVCacheManager,
    tokens: list[TokenIdExt],
    seed_offset: int,
    stream: torch.cuda.Stream,
    slot_bytes: int = _SLOT_BYTES,
) -> None:
    lg = manager.get_layer_group_id(LayerId(0))
    cache = manager.create_kv_cache()
    try:
        assert cache.resume(_stream_handle(stream))
        assert cache.resize(len(tokens), len(tokens))
        slot_ids = [int(x) for x in cache.get_base_page_indices(lg)]
        _fill_blocks(manager, slot_ids, seed_offset, stream, slot_bytes=slot_bytes)
        stream.synchronize()
        cache.commit(tokens)
        cache.stop_committing()
    finally:
        cache.close()


def _evict_gpu_with_uncommitted_filler(
    manager: KVCacheManager,
    stream: torch.cuda.Stream,
    num_blocks: int | None = None,
) -> None:
    total_gpu = manager.get_storage_statistics(CacheLevel(0))[0].total
    blocks = total_gpu if num_blocks is None else min(num_blocks, total_gpu)
    filler = manager.create_kv_cache()
    try:
        assert filler.resume(_stream_handle(stream))
        assert filler.resize(blocks * _TOKENS_PER_BLOCK)
        stream.synchronize()
    finally:
        filler.close()


def _push_tokens_to_disk(
    manager: KVCacheManager,
    prompt: list[TokenIdExt],
    stream: torch.cuda.Stream,
    next_token_id: list[int],
    slot_bytes: int = _SLOT_BYTES,
) -> None:
    total_gpu = manager.get_storage_statistics(CacheLevel(0))[0].total
    for _ in range(32):
        probe = manager.create_kv_cache(input_tokens=prompt)
        try:
            counts, _ = _introspection.active_page_stats(probe)
            if counts[0] == 0 and counts[1] == 0 and counts[2] > 0:
                stream.synchronize()
                return
        finally:
            probe.close()
        n_toks = max(1, total_gpu // 2) * _TOKENS_PER_BLOCK
        start = next_token_id[0]
        next_token_id[0] += n_toks
        filler = [TokenId(t) for t in range(start, start + n_toks)]
        _commit_sequence(manager, filler, seed_offset=1, stream=stream, slot_bytes=slot_bytes)
    raise AssertionError("Prefix never reached disk tier")


def _quiesce_disk_writes(manager: KVCacheManager, timeout_s: float = 5.0) -> tuple[int, int]:
    """Drain asynchronous background disk writes and return accumulated (write_bytes, write_ops)."""
    total_bytes = 0
    total_ops = 0
    idle_polls = 0
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        st = manager.get_and_reset_disk_io_stats()
        wb = int(st.write_bytes)
        wo = int(st.write_ops)
        total_bytes += wb
        total_ops += wo
        if wb == 0 and wo == 0:
            idle_polls += 1
            if idle_polls >= 3:
                break
        else:
            idle_polls = 0
        time.sleep(0.02)
    return total_bytes, total_ops


def _drain_gpu_and_quiesce_disk_writes(manager: KVCacheManager, stream: torch.cuda.Stream) -> None:
    _evict_gpu_with_uncommitted_filler(manager, stream)
    _quiesce_disk_writes(manager)


def _d2h_gpu_to_host_pages(manager: KVCacheManager) -> int:
    """Exact count of pages that entered Host via GPU->Host D2H (by Host tier mass balance)."""
    gpu = manager.get_storage_statistics(CacheLevel(0))[0]
    host = manager.get_storage_statistics(CacheLevel(1))[0]
    host_resident = host.total - host.free
    return int(host.evicted_blocks + host_resident + (gpu.restored_blocks - host.restored_blocks))


def test_invariant_1_and_2_bit_exact_bypass_zero_disk_writes(tmp_path: Path) -> None:
    """Invariants 1 & 2: restored prefix bypasses Host directly to Disk with 0 extra pwrite and bit-exact KV."""
    manager = _make_manager(str(tmp_path), gpu_slots=16, host_slots=16, disk_slots=128)
    stream = torch.cuda.Stream()
    next_tok = [100_000]
    try:
        num_blocks = 8
        prompt = [TokenId(1000 + i) for i in range(num_blocks * _TOKENS_PER_BLOCK)]
        _commit_sequence(manager, prompt, seed_offset=41, stream=stream)
        _push_tokens_to_disk(manager, prompt, stream, next_tok)
        _drain_gpu_and_quiesce_disk_writes(manager, stream)
        gpu_stats = manager.get_storage_statistics(CacheLevel(0))[0]
        assert gpu_stats.free == gpu_stats.total

        # Restore prefix Disk -> Host -> GPU (retains Disk copy, matching production PyExecutor).
        reader = manager.create_kv_cache(input_tokens=prompt)
        try:
            assert reader.num_committed_tokens == len(prompt)
            assert reader.prefetch(CacheLevel(1))
            assert reader.poll_disk_reads(True) == DiskReadStatus.OK
            assert reader.resume(_stream_handle(stream))
            stream.synchronize()
        finally:
            reader.close()

        counters_before = _introspection.disk_copy_counters(manager)
        assert counters_before["retained"] >= num_blocks
        d2h_before = _d2h_gpu_to_host_pages(manager)
        manager.get_and_reset_disk_io_stats()

        # Evict GPU using uncommitted filler (drops cleanly on close, so only prompt pages fall to Host/Disk).
        _evict_gpu_with_uncommitted_filler(manager, stream)
        io_after = manager.get_and_reset_disk_io_stats()
        counters_after = _introspection.disk_copy_counters(manager)
        d2h_after = _d2h_gpu_to_host_pages(manager)

        assert d2h_after == d2h_before, "Bypassed retained-copy pages must not migrate GPU->Host"
        assert io_after.write_bytes == 0 and io_after.write_ops == 0
        assert counters_after["reused"] >= counters_before["reused"] + num_blocks

        # Verify bit-exact KV on re-restore after GPU eviction.
        lg = manager.get_layer_group_id(LayerId(0))
        verifier = manager.create_kv_cache(input_tokens=prompt)
        try:
            assert verifier.num_committed_tokens == len(prompt)
            counts, _ = _introspection.active_page_stats(verifier)
            assert counts[2] == num_blocks
            assert verifier.resume(_stream_handle(stream))
            stream.synchronize()
            slot_ids = [int(x) for x in verifier.get_base_page_indices(lg)]
            assert _verify_blocks(manager, slot_ids, seed_offset=41, stream=stream) == 0
        finally:
            verifier.close()
    finally:
        manager.shutdown()


def test_invariant_3_inflight_write_through_falls_back_to_host(tmp_path: Path) -> None:
    """Invariant 3: pending write-through copy (kPending) falls back to GPU->Host without blocking."""
    manager = _make_manager(str(tmp_path), gpu_slots=16, host_slots=32, disk_slots=128)
    stream = torch.cuda.Stream()
    try:
        num_blocks = 8
        prompt = [TokenId(2000 + i) for i in range(num_blocks * _TOKENS_PER_BLOCK)]
        _commit_sequence(manager, prompt, seed_offset=73, stream=stream)

        _introspection.delay_background_disk_writes_for_testing(5.0)
        try:
            # Evict GPU -> Host to trigger delayed background write-through (kPending).
            _evict_gpu_with_uncommitted_filler(manager, stream)
            # Onboard back Host -> GPU while write-through is still pending.
            reader = manager.create_kv_cache(input_tokens=prompt)
            try:
                assert reader.resume(_stream_handle(stream))
                stream.synchronize()
            finally:
                reader.close()

            d2h_before = _d2h_gpu_to_host_pages(manager)
            _evict_gpu_with_uncommitted_filler(manager, stream)
            d2h_after = _d2h_gpu_to_host_pages(manager)
            assert d2h_after >= d2h_before + num_blocks

            probe = manager.create_kv_cache(input_tokens=prompt)
            try:
                counts, _ = _introspection.active_page_stats(probe)
                assert counts[1] == num_blocks
            finally:
                probe.close()
        finally:
            _introspection.delay_background_disk_writes_for_testing(0.0)

        # Confirm bit-exact bytes survive fallback.
        lg = manager.get_layer_group_id(LayerId(0))
        verifier = manager.create_kv_cache(input_tokens=prompt)
        try:
            assert verifier.resume(_stream_handle(stream))
            stream.synchronize()
            slot_ids = [int(x) for x in verifier.get_base_page_indices(lg)]
            assert _verify_blocks(manager, slot_ids, seed_offset=73, stream=stream) == 0
        finally:
            verifier.close()
    finally:
        manager.shutdown()


def test_invariant_4_failed_write_through_copy_is_not_bypassed(tmp_path: Path) -> None:
    """Invariant 4: failed write-through copy is invalidated and falls back to GPU->Host safely."""
    manager = _make_manager(str(tmp_path), gpu_slots=16, host_slots=32, disk_slots=128)
    stream = torch.cuda.Stream()
    try:
        num_blocks = 8
        prompt = [TokenId(3000 + i) for i in range(num_blocks * _TOKENS_PER_BLOCK)]
        _commit_sequence(manager, prompt, seed_offset=19, stream=stream)

        _introspection.inject_disk_write_failures_for_testing(1 << 30)
        try:
            _evict_gpu_with_uncommitted_filler(manager, stream)
        finally:
            _introspection.inject_disk_write_failures_for_testing(0)

        # Onboard back Host -> GPU, then evict GPU: failed retained copies must be reclaimed, not reused.
        reader = manager.create_kv_cache(input_tokens=prompt)
        try:
            assert reader.resume(_stream_handle(stream))
            stream.synchronize()
        finally:
            reader.close()

        reclaimed_before = _introspection.disk_copy_counters(manager)["reclaimed"]
        d2h_before = _d2h_gpu_to_host_pages(manager)
        _evict_gpu_with_uncommitted_filler(manager, stream)
        assert _d2h_gpu_to_host_pages(manager) >= d2h_before + num_blocks
        assert _introspection.disk_copy_counters(manager)["reclaimed"] >= reclaimed_before

        lg = manager.get_layer_group_id(LayerId(0))
        verifier = manager.create_kv_cache(input_tokens=prompt)
        try:
            assert verifier.resume(_stream_handle(stream))
            stream.synchronize()
            slot_ids = [int(x) for x in verifier.get_base_page_indices(lg)]
            assert _verify_blocks(manager, slot_ids, seed_offset=19, stream=stream) == 0
        finally:
            verifier.close()
    finally:
        manager.shutdown()


def test_invariant_5_held_pages_do_not_bypass_host(tmp_path: Path) -> None:
    """Invariant 5: HELD (suspended) pages with retained Disk copies must migrate GPU->Host, not bypass."""
    manager = _make_manager(str(tmp_path), gpu_slots=16, host_slots=32, disk_slots=128)
    stream = torch.cuda.Stream()
    next_tok = [200_000]
    try:
        num_blocks = 6
        prompt = [TokenId(4000 + i) for i in range(num_blocks * _TOKENS_PER_BLOCK)]
        _commit_sequence(manager, prompt, seed_offset=88, stream=stream)
        _push_tokens_to_disk(manager, prompt, stream, next_tok)

        holder = manager.create_kv_cache(input_tokens=prompt)
        try:
            assert holder.resume(_stream_handle(stream))
            stream.synchronize()
            holder.suspend()

            d2h_before = _d2h_gpu_to_host_pages(manager)
            _evict_gpu_with_uncommitted_filler(manager, stream)
            assert _d2h_gpu_to_host_pages(manager) >= d2h_before + num_blocks

            counts, _ = _introspection.active_page_stats(holder)
            assert counts[1] == num_blocks

            lg = manager.get_layer_group_id(LayerId(0))
            assert holder.resume(_stream_handle(stream))
            stream.synchronize()
            slot_ids = [int(x) for x in holder.get_base_page_indices(lg)]
            assert _verify_blocks(manager, slot_ids, seed_offset=88, stream=stream) == 0
        finally:
            holder.close()
    finally:
        manager.shutdown()


def test_invariant_6_full_disk_held_pressure_reclaims_bypassed_pages(tmp_path: Path) -> None:
    """Invariant 6: full-disk HELD pressure reclaims bypassed pages cleanly without OutOfPagesError."""
    slot_bytes = 256 * 1024
    manager = _make_manager(
        str(tmp_path),
        gpu_slots=64,
        host_slots=4,
        disk_slots=8,
        slot_bytes=slot_bytes,
        keep_copy_after_restore=True,
        write_through=False,
    )
    stream = torch.cuda.Stream()
    next_tok = [300_000]
    try:
        gpu_total = manager.get_storage_statistics(CacheLevel(0))[0].total
        host_total = manager.get_storage_statistics(CacheLevel(1))[0].total
        disk_total = manager.get_storage_statistics(CacheLevel(2))[0].total
        assert host_total >= 1 and disk_total >= 2
        assert gpu_total >= host_total + 2 * disk_total

        # Fill Disk completely with prompt while leaving GPU free so held.resize() does not
        # preemptively evict the retained Disk copies before the full-GPU HELD pressure eviction.
        prompt = [TokenId(5000 + i) for i in range(disk_total * _TOKENS_PER_BLOCK)]
        _commit_sequence(manager, prompt, seed_offset=11, stream=stream, slot_bytes=slot_bytes)
        _evict_gpu_with_uncommitted_filler(manager, stream)
        host_filler = [TokenId(next_tok[0] + i) for i in range(host_total * _TOKENS_PER_BLOCK)]
        next_tok[0] += len(host_filler)
        _commit_sequence(manager, host_filler, seed_offset=23, stream=stream, slot_bytes=slot_bytes)
        _evict_gpu_with_uncommitted_filler(manager, stream)

        probe = manager.create_kv_cache(input_tokens=prompt)
        try:
            counts, _ = _introspection.active_page_stats(probe)
            assert counts[0] == 0 and counts[1] == 0 and counts[2] == disk_total
        finally:
            probe.close()

        reader = manager.create_kv_cache(input_tokens=prompt)
        try:
            assert reader.resume(_stream_handle(stream))
            stream.synchronize()
        finally:
            reader.close()
        assert _introspection.disk_copy_counters(manager)["retained"] == disk_total

        # Hold (host_total + disk_total) pages in a suspended request and evict GPU completely.
        lg = manager.get_layer_group_id(LayerId(0))
        held_blocks = host_total + disk_total
        held = manager.create_kv_cache()
        try:
            assert held.resume(_stream_handle(stream))
            assert held.resize(held_blocks * _TOKENS_PER_BLOCK)
            slot_ids = [int(x) for x in held.get_base_page_indices(lg)]
            _fill_blocks(manager, slot_ids, seed_offset=131, stream=stream, slot_bytes=slot_bytes)
            stream.synchronize()
            held.suspend()

            assert _introspection.disk_copy_counters(manager)["retained"] == disk_total
            _evict_gpu_with_uncommitted_filler(manager, stream)
            assert _introspection.disk_copy_counters(manager)["retained"] == 0

            assert held.resume(_stream_handle(stream))
            stream.synchronize()
            resumed_ids = [int(x) for x in held.get_base_page_indices(lg)]
            assert (
                _verify_blocks(
                    manager, resumed_ids, seed_offset=131, stream=stream, slot_bytes=slot_bytes
                )
                == 0
            )
        finally:
            held.close()
    finally:
        manager.shutdown()


def test_invariant_7_event_sink_direct_transition_and_gpu_ready_event_ordering(
    tmp_path: Path,
) -> None:
    """Invariant 7: EventSink emits GPU(0)->Disk(2) and recycled GPU slot preserves readyEvent ordering."""
    events = KVCacheEventManager(max_kv_event_entries=256)
    manager = _make_manager(
        str(tmp_path),
        gpu_slots=16,
        host_slots=16,
        disk_slots=128,
        event_manager=events,
    )
    stream = torch.cuda.Stream()
    next_tok = [400_000]
    try:
        num_blocks = 8
        prompt = [TokenId(6000 + i) for i in range(num_blocks * _TOKENS_PER_BLOCK)]
        _commit_sequence(manager, prompt, seed_offset=55, stream=stream)
        _push_tokens_to_disk(manager, prompt, stream, next_tok)

        # Restore prefix to GPU and launch async GPU work on its stream before closing without host sync.
        lg = manager.get_layer_group_id(LayerId(0))
        reader = manager.create_kv_cache(input_tokens=prompt)
        try:
            assert reader.resume(_stream_handle(stream))
            # Enqueue dummy GPU compute on the same stream so close() attaches a live GPU readyEvent.
            with torch.cuda.stream(stream):
                work = torch.ones((1024, 1024), device="cuda", dtype=torch.float32)
                _ = work @ work
        finally:
            reader.close()

        events.flush_iteration_events()
        events.get_latest_events(0)

        # Evict GPU and immediately allocate all GPU slots on a separate stream to test readyEvent ordering.
        stream2 = torch.cuda.Stream()
        filler = manager.create_kv_cache()
        try:
            assert filler.resume(_stream_handle(stream2))
            total_gpu = manager.get_storage_statistics(CacheLevel(0))[0].total
            assert filler.resize(total_gpu * _TOKENS_PER_BLOCK)
            filler_ids = [int(x) for x in filler.get_base_page_indices(lg)]
            _fill_blocks(manager, filler_ids, seed_offset=201, stream=stream2)
            stream2.synchronize()
            assert _verify_blocks(manager, filler_ids, seed_offset=201, stream=stream2) == 0
        finally:
            filler.close()
        stream.synchronize()

        events.flush_iteration_events()
        updates = [
            ev.data
            for ev in events.get_latest_events(0)
            if isinstance(ev.data, KVCacheUpdatedData) and ev.data.cache_level is not None
        ]
        direct_gpu_to_disk = [
            upd
            for upd in updates
            if upd.cache_level is not None
            and upd.cache_level.old_value == 0
            and upd.cache_level.new_value == 2
        ]
        assert len(direct_gpu_to_disk) >= num_blocks
    finally:
        manager.shutdown()


def test_stop_gate_1_95pct_reuse_replay_d2h_drop_and_zero_extra_pwrite() -> None:
    """Stop-Gate 1 replay: 95%-reuse multi-request workload drops GPU->Host D2H >=85% with delta_pwrite==0."""
    stream = torch.cuda.Stream()
    slot_bytes = 256 * 1024  # 256 KiB per block (clean 2 MiB slab multiple)
    num_shared_prefixes = 6
    blocks_per_prefix = 20  # 120 shared blocks total
    gpu_slots = 48
    host_slots = 64
    disk_slots = 512

    def _run_replay(enable_retained: bool) -> dict[str, int | float]:
        with tempfile.TemporaryDirectory() as tmp_dir:
            manager = _make_manager(
                tmp_dir,
                gpu_slots=gpu_slots,
                host_slots=host_slots,
                disk_slots=disk_slots,
                slot_bytes=slot_bytes,
                keep_copy_after_restore=enable_retained,
                write_through=enable_retained,
            )
            try:
                lg = manager.get_layer_group_id(LayerId(0))
                prefixes: list[tuple[list[TokenIdExt], int]] = []
                # Phase 1: seed shared prefixes and push them down to Disk.
                for p in range(num_shared_prefixes):
                    base_tok = 700_000 + p * 1000
                    toks = [
                        TokenId(base_tok + i) for i in range(blocks_per_prefix * _TOKENS_PER_BLOCK)
                    ]
                    seed = 20 + p * 31
                    _commit_sequence(
                        manager, toks, seed_offset=seed, stream=stream, slot_bytes=slot_bytes
                    )
                    prefixes.append((toks, seed))
                # Push all seeded prefixes off GPU and Host onto Disk, then drain filler pages off GPU.
                next_tok = [900_000]
                for toks, _ in prefixes:
                    _push_tokens_to_disk(manager, toks, stream, next_tok, slot_bytes=slot_bytes)
                _drain_gpu_and_quiesce_disk_writes(manager, stream)

                # Phase 2: steady-state 95%-reuse replay (20 reused blocks + 1 new block per request x 24 reqs).
                manager.get_and_reset_disk_io_stats()
                d2h_start = _d2h_gpu_to_host_pages(manager)
                reused_start = _introspection.disk_copy_counters(manager)["reused"]
                mismatches = 0
                for step in range(24):
                    prefix_toks, seed = prefixes[step % num_shared_prefixes]
                    new_tok = [TokenId(1_200_000 + step * 16 + j) for j in range(_TOKENS_PER_BLOCK)]
                    full_toks = prefix_toks + new_tok
                    req = manager.create_kv_cache(input_tokens=full_toks)
                    try:
                        assert req.num_committed_tokens == len(prefix_toks)
                        assert req.prefetch(CacheLevel(1))
                        assert req.poll_disk_reads(True) == DiskReadStatus.OK
                        assert req.resume(_stream_handle(stream))
                        assert req.resize(len(full_toks), len(full_toks))
                        stream.synchronize()
                        slot_ids = [int(x) for x in req.get_base_page_indices(lg)]
                        mismatches += _verify_blocks(
                            manager,
                            slot_ids[:blocks_per_prefix],
                            seed_offset=seed,
                            stream=stream,
                            slot_bytes=slot_bytes,
                        )
                        _fill_blocks(
                            manager,
                            slot_ids[blocks_per_prefix:],
                            seed_offset=(step & 0xFF),
                            stream=stream,
                            slot_bytes=slot_bytes,
                        )
                        stream.synchronize()
                        req.commit(new_tok)
                        req.stop_committing()
                    finally:
                        req.close()

                # Flush remaining GPU pages to measure steady-state eviction of reused prefixes.
                _evict_gpu_with_uncommitted_filler(manager, stream)
                write_bytes, write_ops = _quiesce_disk_writes(manager)
                d2h_pages = _d2h_gpu_to_host_pages(manager) - d2h_start
                reused_delta = _introspection.disk_copy_counters(manager)["reused"] - reused_start
                return {
                    "d2h_pages": d2h_pages,
                    "write_bytes": write_bytes,
                    "write_ops": write_ops,
                    "reused_delta": int(reused_delta),
                    "mismatches": mismatches,
                }
            finally:
                manager.shutdown()

    control = _run_replay(enable_retained=False)
    candidate = _run_replay(enable_retained=True)

    assert control["mismatches"] == 0
    assert candidate["mismatches"] == 0
    assert control["d2h_pages"] > 0
    d2h_reduction = 1.0 - (float(candidate["d2h_pages"]) / float(control["d2h_pages"]))
    assert d2h_reduction >= 0.85, (
        f"Expected >=85% D2H drop, got {d2h_reduction:.3%} ({candidate=} vs {control=})"
    )
    assert candidate["reused_delta"] >= 200
    assert candidate["write_bytes"] <= 24 * slot_bytes, (
        f"Expected 0 extra disk writes for reused prefixes (<=24 new blocks), got {candidate=}"
    )
    assert candidate["write_bytes"] <= control["write_bytes"]
