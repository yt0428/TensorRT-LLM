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
"""CPU unit tests for MooncakeStoreConnector true asynchronous prefix loading (`async_load=True`)."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as kcc_mod
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
    KvCacheConnectorManager,
    RequestData,
    SchedulerOutput,
)
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import (
    KvCacheBufferRef,
    KvCacheLayerGroupLayout,
    KvCacheLayout,
    KvCacheRegion,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_mod
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import (
    MooncakeStoreConnectorConfig,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
    MooncakeStoreMetadata,
    PageTransfer,
    RequestTransfers,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import (
    MooncakeStoreConnectorScheduler,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import (
    MooncakeStoreConnectorWorker,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

pytestmark = pytest.mark.cpu_only

TOKENS_PER_BLOCK = 4


class FakeRequest:
    def __init__(self, request_id: int, tokens: list[int], *, load_failed: bool = False):
        self.request_id = request_id
        self.py_request_id = request_id
        self._tokens = list(tokens)
        self.py_connector_load_failed = load_failed
        self.py_num_connector_matched_tokens = 0
        self.lora_task_id = None
        self.py_multimodal_data = None
        self.multimodal_hashes = []
        self.multimodal_positions = []
        self.multimodal_lengths = []
        self.cache_salt = None
        self.state = LlmRequestState.CONTEXT_INIT
        self.is_finished = False
        self.is_dummy = False
        self.is_dummy_request = False
        self.is_attention_dp_dummy = False
        self.is_child = False
        self.child_requests = []
        self.context_current_position = 0
        self.context_remaining_length = len(tokens)
        self.context_chunk_size = len(tokens)

    @property
    def is_context_init_state(self) -> bool:
        return self.state == LlmRequestState.CONTEXT_INIT

    @property
    def is_generation_in_progress_state(self) -> bool:
        return self.state == LlmRequestState.GENERATION_IN_PROGRESS

    @property
    def is_last_context_chunk(self) -> bool:
        return self.context_remaining_length <= self.context_chunk_size

    @property
    def is_first_context_chunk(self) -> bool:
        return True

    def get_num_tokens(self, beam: int = 0) -> int:
        return len(self._tokens)

    def get_tokens(self, beam: int = 0) -> list[int]:
        return list(self._tokens)


class FakeStore:
    """In-memory Mooncake store stub supporting hooks for concurrency & failure injection."""

    def __init__(self, *, get_hook=None):
        self.registered = []
        self.unregistered = []
        self.closed = False
        self.exist_keys: set[str] = set()
        self.get_calls: list[tuple[list[str], list[list[int]], list[list[int]]]] = []
        self.put_calls: list[list[str]] = []
        self._lock = threading.Lock()
        self._get_hook = get_hook

    def register_buffer(self, addr, size):
        self.registered.append((addr, size))
        return 0

    def unregister_buffer(self, addr):
        self.unregistered.append(addr)
        return 0

    def close(self):
        self.closed = True
        return 0

    def batch_is_exist(self, keys):
        return [1 if k in self.exist_keys else 0 for k in keys]

    def batch_get_into_multi_buffers(self, keys, addrs, sizes):
        with self._lock:
            self.get_calls.append((list(keys), list(addrs), list(sizes)))
        if self._get_hook is not None:
            return self._get_hook(keys, addrs, sizes)
        return [sum(s) for s in sizes]

    def batch_put_from_multi_buffers(self, keys, addrs, sizes, *rest):
        with self._lock:
            self.put_calls.append(list(keys))
            self.exist_keys.update(keys)
        return [0 for _ in keys]


def _make_layout(*, page_bytes: int = 256, num_slots: int = 1024, num_groups: int = 1):
    groups = []
    base = 0x100000
    for gid in range(num_groups):
        region = KvCacheRegion(
            base=base + gid * page_bytes * num_slots,
            stride=page_bytes,
            size=page_bytes,
            num_slots=num_slots,
            buffers=(KvCacheBufferRef(layer_id=gid, role="key"),),
        )
        groups.append(
            KvCacheLayerGroupLayout(
                layer_group_id=gid,
                layer_ids=(gid,),
                window_size=None,
                regions=(region,),
            )
        )
    return KvCacheLayout(tokens_per_block=TOKENS_PER_BLOCK, groups=tuple(groups))


def _make_llm_args(*, enable_attention_dp: bool = True, tp_size: int = 4):
    return SimpleNamespace(
        model="ml4-test",
        tensor_parallel_size=tp_size,
        pipeline_parallel_size=1,
        context_parallel_size=1,
        enable_attention_dp=enable_attention_dp,
        sparse_attention_config=None,
        kv_connector_config=None,
        kv_cache_config=SimpleNamespace(tokens_per_block=TOKENS_PER_BLOCK),
    )


def _write_config(tmp_path, monkeypatch, **overrides):
    cfg = {
        "metadata_server": "P2PHANDSHAKE",
        "master_server_address": "10.0.0.1:50051",
        "protocol": "rdma",
        "device_name": "mlx5_30",
        "global_segment_size": 0,
        "local_buffer_size": "256MiB",
        "model_key": "ml4-nvfp4-track2",
        "role": "both",
        "stage_through_host": False,
        "async_load": True,
        "load_threads": 4,
        "transfer_batch_size": 256,
        "prefer_alloc_in_same_node": True,
    }
    cfg.update(overrides)
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "mooncake.json"
    path.write_text(json.dumps(cfg))
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(path))
    return path


def _build_worker_and_scheduler(
    tmp_path,
    monkeypatch,
    store: FakeStore,
    *,
    rank: int = 0,
    world_size: int = 4,
    enable_attention_dp: bool = True,
    layout=None,
    **cfg_overrides,
):
    _write_config(tmp_path, monkeypatch, **cfg_overrides)
    monkeypatch.setattr(worker_mod, "mpi_rank", lambda: rank)
    monkeypatch.setattr(worker_mod, "mpi_world_size", lambda: world_size)
    monkeypatch.setattr(worker_mod, "validate_node_budget", lambda _cfg: None)
    monkeypatch.setattr(worker_mod, "_open_store", lambda _cfg: (store, "10.0.0.1"))
    monkeypatch.setattr(worker_mod, "allocation_range", lambda _addr: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    llm_args = _make_llm_args(enable_attention_dp=enable_attention_dp, tp_size=world_size)
    w = MooncakeStoreConnectorWorker(llm_args)
    w.register_kv_cache_layout(layout if layout is not None else _make_layout())
    sched = MooncakeStoreConnectorScheduler(llm_args)
    sched.wait_for_initialization()
    return w, sched, llm_args


def test_config_async_load_and_load_threads_validation(tmp_path):
    cfg_path = tmp_path / "c.json"
    cfg_path.write_text(
        json.dumps(
            {
                "master_server_address": "127.0.0.1:50051",
                "async_load": True,
                "load_threads": 6,
                "transfer_batch_size": 256,
            }
        )
    )
    cfg = MooncakeStoreConnectorConfig.from_file(str(cfg_path))
    assert cfg.async_load is True
    assert cfg.load_threads == 6
    assert cfg.transfer_batch_size == 256

    with pytest.raises(ValueError, match="load_threads must be > 0"):
        MooncakeStoreConnectorConfig(master_server_address="127.0.0.1:50051", load_threads=0)


def test_async_load_is_truly_nonblocking_and_overlaps_forward(tmp_path, monkeypatch):
    """`start_load_kv` returns immediately while background RDMA is still blocked."""
    in_get = threading.Event()
    release_get = threading.Event()
    fenced_calls: list[set[int]] = []

    def blocking_get(keys, addrs, sizes):
        in_get.set()
        assert release_get.wait(timeout=5.0), "test timed out waiting to release RDMA"
        return [sum(s) for s in sizes]

    store = FakeStore(get_hook=blocking_get)
    w, sched, _ = _build_worker_and_scheduler(tmp_path, monkeypatch, store, async_load=True)
    try:
        req = FakeRequest(101, list(range(16)))
        chain = BlockHashChain(TOKENS_PER_BLOCK)
        chain.extend(req.get_tokens(0))
        ns = w._namespaces[0]
        for h in chain.hashes[:3]:
            store.exist_keys.add(ns.key(h))

        matched, load_async = sched.get_num_new_matched_tokens(req, 0)
        assert (matched, load_async) == (12, True)
        req.py_num_connector_matched_tokens = 12

        sched.update_state_after_alloc_by_layer_group(req, [[10, 11, 12, 13]])
        meta = sched.build_connector_meta(SchedulerOutput())
        assert len(meta.async_loads) == 1
        assert meta.async_loads[0].request_id == 101
        assert [p.page_index for p in meta.async_loads[0].pages] == [10, 11, 12]
        assert meta.loads == []

        w.bind_allocation_fence(lambda req_ids: fenced_calls.append(set(req_ids)))
        w.bind_connector_meta(meta)

        t0 = time.monotonic()
        w.start_load_kv(None)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.25, f"start_load_kv blocked for {elapsed:.3f}s!"
        assert in_get.wait(timeout=2.0), "background load thread never started"

        # While blocked in RDMA, get_finished must NOT report request 101 done!
        assert w.get_finished([], [101]) == ([], [])
        assert w.take_failed_async_load_requests() == set()

        # Release RDMA and wait for completion.
        release_get.set()
        deadline = time.monotonic() + 3.0
        finished_loading = []
        while time.monotonic() < deadline and not finished_loading:
            _, finished_loading = w.get_finished([], [])
            if not finished_loading:
                time.sleep(0.005)
        assert finished_loading == [101]
        assert w.take_failed_async_load_requests() == set()
        assert fenced_calls == [{101}]

        # Request 101 re-enters scheduler_output.new_requests to compute its tail block 3
        # (and a subsequent chunk adds block 4): must NOT emit duplicate loads, and MUST
        # save only newly computed blocks 3 and 4!
        sched_out = SchedulerOutput(
            new_requests=[
                RequestData(
                    request_id=101,
                    new_tokens=req.get_tokens(0),
                    computed_position=12,
                    num_scheduled_tokens=4,
                    new_block_ids=[10, 11, 12, 13],
                    new_block_ids_by_layer_group=[[10, 11, 12, 13]],
                )
            ]
        )
        meta2 = sched.build_connector_meta(sched_out)
        assert meta2.loads == []
        assert meta2.async_loads == []
        assert len(meta2.saves) == 1
        assert [p.page_index for p in meta2.saves[0].pages] == [13]

        sched_out2 = SchedulerOutput(
            cached_requests=[
                RequestData(
                    request_id=101,
                    new_tokens=[16, 17, 18, 19],
                    computed_position=16,
                    num_scheduled_tokens=4,
                    new_block_ids=[14],
                    new_block_ids_by_layer_group=[[14]],
                )
            ]
        )
        meta3 = sched.build_connector_meta(sched_out2)
        assert meta3.loads == []
        assert meta3.async_loads == []
        assert len(meta3.saves) == 1
        assert [p.page_index for p in meta3.saves[0].pages] == [14]
    finally:
        release_get.set()
        w.shutdown()


def test_concurrent_multi_request_async_loads_run_in_parallel(tmp_path, monkeypatch):
    """4 requests submitted in one step execute concurrently across `load_threads=4`."""
    barrier = threading.Barrier(4, timeout=5.0)
    active_threads: set[int] = set()
    lock = threading.Lock()

    def parallel_get(keys, addrs, sizes):
        with lock:
            active_threads.add(threading.get_ident())
        barrier.wait()
        return [sum(s) for s in sizes]

    store = FakeStore(get_hook=parallel_get)
    w, sched, _ = _build_worker_and_scheduler(
        tmp_path, monkeypatch, store, async_load=True, load_threads=4
    )
    try:
        ns = w._namespaces[0]
        for idx, req_id in enumerate([201, 202, 203, 204]):
            req = FakeRequest(req_id, [idx * 100 + t for t in range(12)])
            chain = BlockHashChain(TOKENS_PER_BLOCK)
            chain.extend(req.get_tokens(0))
            for h in chain.hashes[:2]:
                store.exist_keys.add(ns.key(h))
            assert sched.get_num_new_matched_tokens(req, 0) == (8, True)
            req.py_num_connector_matched_tokens = 8
            sched.update_state_after_alloc_by_layer_group(
                req, [[idx * 10 + 1, idx * 10 + 2, idx * 10 + 3]]
            )

        meta = sched.build_connector_meta(SchedulerOutput())
        assert [e.request_id for e in meta.async_loads] == [201, 202, 203, 204]

        w.bind_allocation_fence(lambda req_ids: None)
        w.bind_connector_meta(meta)
        w.start_load_kv(None)

        done: set[int] = set()
        started = [201, 202, 203, 204]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and len(done) < 4:
            _, finished = w.get_finished([], started)
            started = []
            done.update(finished)
            if len(done) < 4:
                time.sleep(0.005)

        assert done == {201, 202, 203, 204}
        assert len(active_threads) == 4
        assert w.take_failed_async_load_requests() == set()
    finally:
        w.shutdown()


def test_async_load_large_batching_256_pages(tmp_path, monkeypatch):
    """600 pages with `transfer_batch_size=256` produce `[256, 256, 88]` RPCs (not 10x64)."""
    batch_lens: list[int] = []

    def record_get(keys, addrs, sizes):
        batch_lens.append(len(keys))
        return [sum(s) for s in sizes]

    store = FakeStore(get_hook=record_get)
    w, _, _ = _build_worker_and_scheduler(
        tmp_path, monkeypatch, store, async_load=True, transfer_batch_size=256
    )
    try:
        pages = [
            PageTransfer(block_hash=i.to_bytes(32, "big"), layer_group_id=0, page_index=i)
            for i in range(600)
        ]
        meta = MooncakeStoreMetadata(async_loads=[RequestTransfers(request_id=301, pages=pages)])
        w.bind_allocation_fence(lambda req_ids: None)
        w.bind_connector_meta(meta)
        w.start_load_kv(None)

        finished = []
        started = [301]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not finished:
            _, finished = w.get_finished([], started)
            started = []
            if not finished:
                time.sleep(0.005)
        assert finished == [301]
        assert batch_lens == [256, 256, 88]
    finally:
        w.shutdown()


def test_async_load_short_honour_partial_and_zero_blocks_and_reset_cleanup(tmp_path, monkeypatch):
    """Short honour clamps pages; 0-block honour finishes without RDMA; reset drops unsent entry."""
    store = FakeStore()
    w, sched, _ = _build_worker_and_scheduler(tmp_path, monkeypatch, store, async_load=True)
    try:
        ns = w._namespaces[0]
        req_partial = FakeRequest(401, list(range(20)))
        req_zero = FakeRequest(402, list(range(100, 120)))
        req_reset = FakeRequest(403, list(range(200, 220)))
        for req in (req_partial, req_zero, req_reset):
            chain = BlockHashChain(TOKENS_PER_BLOCK)
            chain.extend(req.get_tokens(0))
            for h in chain.hashes[:4]:
                store.exist_keys.add(ns.key(h))
            assert sched.get_num_new_matched_tokens(req, 0) == (16, True)

        req_partial.py_num_connector_matched_tokens = 8
        sched.update_state_after_alloc_by_layer_group(req_partial, [[1, 2, 3, 4, 5]])

        req_zero.py_num_connector_matched_tokens = 0
        sched.update_state_after_alloc_by_layer_group(req_zero, [[20, 21, 22, 23, 24]])

        req_reset.py_num_connector_matched_tokens = 16
        sched.update_state_after_alloc_by_layer_group(req_reset, [[30, 31, 32, 33, 34]])
        sched.request_reset(req_reset)

        meta = sched.build_connector_meta(SchedulerOutput())
        by_id = {e.request_id: e for e in meta.async_loads}
        assert set(by_id) == {401, 402}
        assert [p.page_index for p in by_id[401].pages] == [1, 2]
        assert by_id[402].pages == []

        w.bind_allocation_fence(lambda req_ids: None)
        w.bind_connector_meta(meta)
        w.start_load_kv(None)

        done: set[int] = set()
        started = [401, 402]
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and len(done) < 2:
            _, finished = w.get_finished([], started)
            started = []
            done.update(finished)
            if len(done) < 2:
                time.sleep(0.005)
        assert done == {401, 402}
        assert len(store.get_calls) == 1
        assert len(store.get_calls[0][0]) == 2
    finally:
        w.shutdown()


def test_async_failed_load_recovery_reports_in_same_get_finished_tick(tmp_path, monkeypatch):
    """ADP (`reports_failed_loads=True`) reports failed async loads atomically with `get_finished`."""
    bad_hash = b"\xde\xad\xbe\xef" * 8
    good_hash = b"\x11\x22\x33\x44" * 8

    def flaky_get(keys, addrs, sizes):
        if any(bad_hash.hex()[:12] in k for k in keys):
            return [-1 for _ in keys]
        return [sum(s) for s in sizes]

    store = FakeStore(get_hook=flaky_get)
    w, _, _ = _build_worker_and_scheduler(
        tmp_path, monkeypatch, store, async_load=True, enable_attention_dp=True
    )
    try:
        assert w.reports_failed_loads is True
        meta = MooncakeStoreMetadata(
            async_loads=[
                RequestTransfers(501, [PageTransfer(bad_hash, 0, 10)]),
                RequestTransfers(502, [PageTransfer(good_hash, 0, 11)]),
            ]
        )
        w.bind_allocation_fence(lambda req_ids: None)
        w.bind_connector_meta(meta)
        w.start_load_kv(None)

        done: set[int] = set()
        failed_seen: set[int] = set()
        started = [501, 502]
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and len(done) < 2:
            _, finished = w.get_finished([], started)
            started = []
            failed = w.take_failed_async_load_requests()
            assert failed.issubset(set(finished))
            done.update(finished)
            failed_seen.update(failed)
            if len(done) < 2:
                time.sleep(0.005)

        assert done == {501, 502}
        assert failed_seen == {501}
        assert w.get_finished([], []) == ([], [])
        assert w.take_failed_async_load_requests() == set()
    finally:
        w.shutdown()


def test_async_failed_load_exception_in_adp_recovers_while_tp_raises(tmp_path, monkeypatch):
    """In ADP mode a store exception triggers failed-load recovery; in TP mode it raises."""
    def boom_get(keys, addrs, sizes):
        raise RuntimeError("simulated rdma disconnect")

    store_adp = FakeStore(get_hook=boom_get)
    w_adp, _, _ = _build_worker_and_scheduler(
        tmp_path / "adp",
        monkeypatch,
        store_adp,
        async_load=True,
        enable_attention_dp=True,
        world_size=4,
    )
    try:
        meta = MooncakeStoreMetadata(
            async_loads=[RequestTransfers(601, [PageTransfer((1).to_bytes(32, "big"), 0, 5)])]
        )
        w_adp.bind_allocation_fence(lambda req_ids: None)
        w_adp.bind_connector_meta(meta)
        w_adp.start_load_kv(None)

        finished = []
        started = [601]
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not finished:
            _, finished = w_adp.get_finished([], started)
            started = []
            if not finished:
                time.sleep(0.005)
        assert finished == [601]
        assert w_adp.take_failed_async_load_requests() == {601}
    finally:
        w_adp.shutdown()

    store_tp = FakeStore(get_hook=boom_get)
    w_tp, _, _ = _build_worker_and_scheduler(
        tmp_path / "tp",
        monkeypatch,
        store_tp,
        async_load=True,
        enable_attention_dp=False,
        world_size=2,
    )
    try:
        assert w_tp.reports_failed_loads is False
        meta = MooncakeStoreMetadata(
            async_loads=[RequestTransfers(602, [PageTransfer((2).to_bytes(32, "big"), 0, 6)])]
        )
        w_tp.bind_allocation_fence(lambda req_ids: None)
        w_tp.bind_connector_meta(meta)
        w_tp.start_load_kv(None)

        deadline = time.monotonic() + 3.0
        raised = False
        while time.monotonic() < deadline and not raised:
            try:
                w_tp.get_finished([], [602])
                time.sleep(0.005)
            except RuntimeError as exc:
                assert "simulated rdma disconnect" in str(exc)
                raised = True
        assert raised
    finally:
        w_tp.shutdown()


def test_shutdown_drains_inflight_async_loads_before_unregistering_buffers(tmp_path, monkeypatch):
    """`shutdown()` waits for background async loads to finish BEFORE calling `unregister_buffer`."""
    in_get = threading.Event()
    events: list[str] = []

    def slow_get(keys, addrs, sizes):
        in_get.set()
        time.sleep(0.1)
        events.append("get_done")
        return [sum(s) for s in sizes]

    store = FakeStore(get_hook=slow_get)
    orig_unreg = store.unregister_buffer

    def tracked_unreg(addr):
        events.append("unregister")
        return orig_unreg(addr)

    store.unregister_buffer = tracked_unreg
    w, _, _ = _build_worker_and_scheduler(tmp_path, monkeypatch, store, async_load=True)
    meta = MooncakeStoreMetadata(
        async_loads=[RequestTransfers(701, [PageTransfer((7).to_bytes(32, "big"), 0, 3)])]
    )
    w.bind_allocation_fence(lambda req_ids: None)
    w.bind_connector_meta(meta)
    w.start_load_kv(None)
    assert in_get.wait(timeout=2.0)

    w.shutdown()
    assert events == ["get_done", "unregister"]
    assert store.closed is True


def test_host_staged_async_loads_are_serialized_safely_on_staging_pool(tmp_path, monkeypatch):
    """With `stage_through_host=True` and `async_load=True`, concurrent loads never race on staging."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import staging as staging_mod

    in_staging = 0
    max_in_staging = 0
    guard = threading.Lock()
    unstaged_batches = 0

    def fake_unstage(staging, dst_addrs, sizes, handle):
        nonlocal unstaged_batches
        unstaged_batches += 1

    def staged_get(keys, addrs, sizes):
        nonlocal in_staging, max_in_staging
        with guard:
            in_staging += 1
            max_in_staging = max(max_in_staging, in_staging)
        time.sleep(0.02)
        with guard:
            in_staging -= 1
        return [sum(s) for s in sizes]

    class FakeStagingPool:
        def __init__(self, *, slot_bytes, num_slots, store, label):
            self.slot_bytes = slot_bytes
            self.num_slots = num_slots
            self.base = 0x2000_0000

        def close(self):
            pass

    monkeypatch.setattr(worker_mod, "HostStagingPool", FakeStagingPool)
    monkeypatch.setattr(
        worker_mod,
        "describe_batch_for_get",
        lambda pool, batch_sizes: ([[pool.base + i * pool.slot_bytes] for i in range(len(batch_sizes))], list(batch_sizes)),
    )
    monkeypatch.setattr(worker_mod, "unstage_batch_after_get", fake_unstage)
    monkeypatch.setattr(worker_mod, "_sync_stream", lambda handle: None)
    monkeypatch.setattr(worker_mod, "_stream_handle", lambda stream: 0)

    store = FakeStore(get_hook=staged_get)
    w, _, _ = _build_worker_and_scheduler(
        tmp_path, monkeypatch, store, async_load=True, stage_through_host=True, load_threads=4
    )
    try:
        meta = MooncakeStoreMetadata(
            async_loads=[
                RequestTransfers(801 + i, [PageTransfer((i + 1).to_bytes(32, "big"), 0, i)])
                for i in range(4)
            ]
        )
        w.bind_connector_meta(meta)
        w.start_load_kv(None)

        done: set[int] = set()
        started = [801, 802, 803, 804]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and len(done) < 4:
            _, finished = w.get_finished([], started)
            started = []
            done.update(finished)
            if len(done) < 4:
                time.sleep(0.005)
        assert done == {801, 802, 803, 804}
        assert max_in_staging == 1, "staging pool was entered concurrently!"
        assert unstaged_batches == 4
    finally:
        w.shutdown()


def test_kv_connector_manager_and_pyexecutor_end_to_end_adp_async_load_and_recovery(
    tmp_path, monkeypatch
):
    """End-to-end ADP integration with real `KvCacheConnectorManager` + `PyExecutor._kv_connector_start_batch`."""
    bad_hash_hex = None

    def selective_get(keys, addrs, sizes):
        time.sleep(0.02)
        if bad_hash_hex is not None and any(bad_hash_hex in k for k in keys):
            return [-1 for _ in keys]
        return [sum(s) for s in sizes]

    store = FakeStore(get_hook=selective_get)
    w, sched, llm_args = _build_worker_and_scheduler(
        tmp_path, monkeypatch, store, async_load=True, enable_attention_dp=True, world_size=4
    )
    monkeypatch.setattr(kcc_mod, "mpi_rank", lambda: 0)
    monkeypatch.setattr(kcc_mod, "mpi_world_size", lambda: 4)
    try:
        mgr = KvCacheConnectorManager(w, sched, enable_attention_dp=True)
        assert mgr.reports_failed_loads is True

        ns = w._namespaces[0]
        req_ok = FakeRequest(901, list(range(12)))
        req_fail = FakeRequest(902, list(range(100, 112)))
        c_ok = BlockHashChain(TOKENS_PER_BLOCK)
        c_ok.extend(req_ok.get_tokens(0))
        c_fail = BlockHashChain(TOKENS_PER_BLOCK)
        c_fail.extend(req_fail.get_tokens(0))
        bad_hash_hex = c_fail.hashes[0].hex()[:12]
        for h in (*c_ok.hashes[:2], *c_fail.hashes[:2]):
            store.exist_keys.add(ns.key(h))

        for req, pages in ((req_ok, [1, 2, 3]), (req_fail, [4, 5, 6])):
            n, is_async = mgr.query_num_new_matched_tokens(req, 0)
            assert (n, is_async) == (8, True)
            mgr.commit_new_matched_tokens(req, 8, True)
            req.context_current_position = 8
            req.context_remaining_length = 4
            req.context_chunk_size = 4
            mgr.update_state_after_alloc(req, pages, [pages])

        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [req_ok, req_fail]
        cache = MagicMock(spec=KVCacheManagerV2)
        cache.wait_allocation_fences = MagicMock()
        cache.get_page_indices_by_layer_group.side_effect = (
            lambda r: [[1, 2, 3]] if r.request_id == 901 else [[4, 5, 6]]
        )

        def drop_alloc(r):
            mgr.reset_request_state(r)
            r.state = LlmRequestState.CONTEXT_INIT

        cache.drop_context_allocation.side_effect = drop_alloc
        mgr.build_scheduler_output(batch, cache)
        mgr.handle_metadata()

        executor = object.__new__(PyExecutor)
        executor.enable_attention_dp = True
        executor._kv_connector_failed = False
        executor._kv_connector_config = SimpleNamespace(transfer_timeout_sec=30.0)
        executor._kv_connector_deadlines = {}
        executor.kv_connector_manager = mgr
        executor.kv_cache_manager = cache
        executor.kv_cache_transceiver = None
        executor.active_requests = [req_ok, req_fail]
        executor.expected_num_active_requests = 2
        executor.max_num_active_requests = 2  # No slot for ADP dummy -> exercises wait/recovery loop!
        executor._count_schedulable_active_requests = MagicMock(return_value=0)
        executor._should_skip_dummy_for_benchmark_disagg = MagicMock(return_value=False)
        executor._has_adp_dummy_kv_capacity = MagicMock(return_value=False)
        executor.resource_manager = MagicMock()
        executor.resource_manager.get_resource_manager.return_value = None
        executor.hang_detector = MagicMock()
        executor.canceled_req_ids = set()
        executor.is_shutdown = False
        executor._enable_remote_tail_adp = False
        executor._pending_response_terminations = {}
        executor.executor_request_queue = MagicMock()
        executor.executor_request_queue.active = True
        executor.executor_request_queue.pending_cancellation_ids.return_value = set()
        executor.dist = MagicMock()
        executor.dist.tp_size = 1
        executor.dist.tp_allgather.side_effect = lambda payload: [payload]
        executor._restarted_connector_load_req_ids = set()
        executor.execution_stream = MagicMock()

        with patch("torch.cuda.current_stream", return_value=None):
            can_queue, has_work = executor._kv_connector_start_batch(batch)

        assert (can_queue, has_work) == (True, True)
        # req_ok resumes into the batch; req_fail was dropped and restarted cleanly!
        assert batch.context_requests == [req_ok]
        assert req_ok.state == LlmRequestState.CONTEXT_INIT
        assert req_fail.state == LlmRequestState.CONTEXT_INIT
        assert getattr(req_fail, "py_connector_load_failed", False) is True
        assert not mgr.should_add_sequence(req_ok)
        assert mgr.should_add_sequence(req_fail)
        assert not mgr.has_pending_transfers(901)
        assert not mgr.has_pending_transfers(902)
        cache.drop_context_allocation.assert_called_once_with(req_fail)
        assert not executor._kv_connector_failed

        # Restarted req_fail must decline further external matches so it recomputes locally.
        assert mgr.query_num_new_matched_tokens(req_fail, 0) == (0, False)
    finally:
        w.shutdown()


# ---- P0-1 & P0-2 Phase 1 Tests ----


class FakeFourArgStore(FakeStore):
    """Store stub matching Mooncake 0.3.14 4-arg `batch_get_into_multi_buffers` + `batch_probe_key`."""

    def __init__(self, *, get_hook=None):
        super().__init__(get_hook=get_hook)
        self.group_by_target_args: list[bool] = []
        self.probe_calls: list[tuple[list[str], str, int]] = []
        self.exist_calls: list[list[str]] = []

    def batch_is_exist(self, keys):
        with self._lock:
            self.exist_calls.append(list(keys))
        return super().batch_is_exist(keys)

    def batch_probe_key(self, keys, policy="none", candidate_size=1):
        with self._lock:
            self.probe_calls.append((list(keys), policy, candidate_size))
        return [1 if k in self.exist_keys else 0 for k in keys]

    def batch_get_into_multi_buffers(self, keys, addrs, sizes, prefer_alloc_in_same_node=False):
        with self._lock:
            self.group_by_target_args.append(bool(prefer_alloc_in_same_node))
        return super().batch_get_into_multi_buffers(keys, addrs, sizes)


def test_config_parses_phase1_knobs_and_validates(tmp_path):
    cfg_path = tmp_path / "mooncake.json"
    cfg_path.write_text(
        json.dumps(
            {
                "master_server_address": "10.0.0.1:50051",
                "model_key": "ml4",
                "transfer_batch_size": 512,
                "async_load": True,
                "load_threads": 8,
                "group_by_target": True,
                "max_inflight_async_loads": 16,
                "async_load_kv_high_watermark": 0.85,
                "lookup_async": True,
                "lookup_threads": 4,
                "selective_lease": True,
            }
        )
    )
    cfg = MooncakeStoreConnectorConfig.from_file(str(cfg_path))
    assert cfg.transfer_batch_size == 512
    assert cfg.async_load is True
    assert cfg.load_threads == 8
    assert cfg.group_by_target is True
    assert cfg.max_inflight_async_loads == 16
    assert cfg.async_load_kv_high_watermark == pytest.approx(0.85)
    assert cfg.lookup_async is True
    assert cfg.lookup_threads == 4
    assert cfg.selective_lease is True

    with pytest.raises(ValueError, match="max_inflight_async_loads"):
        MooncakeStoreConnectorConfig(
            master_server_address="10.0.0.1:50051", max_inflight_async_loads=-1
        )
    with pytest.raises(ValueError, match="async_load_kv_high_watermark"):
        MooncakeStoreConnectorConfig(
            master_server_address="10.0.0.1:50051", async_load_kv_high_watermark=0.0
        )
    with pytest.raises(ValueError, match="async_load_kv_high_watermark"):
        MooncakeStoreConnectorConfig(
            master_server_address="10.0.0.1:50051", async_load_kv_high_watermark=1.5
        )
    with pytest.raises(ValueError, match="lookup_threads"):
        MooncakeStoreConnectorConfig(master_server_address="10.0.0.1:50051", lookup_threads=0)


def test_group_by_target_passed_to_batch_get_and_falls_back_on_3arg_store(tmp_path, monkeypatch):
    """P0-2: 4th arg `True` is passed to `batch_get_into_multi_buffers`, with 3-arg fallback."""
    store4 = FakeFourArgStore()
    w, _, _ = _build_worker_and_scheduler(
        tmp_path,
        monkeypatch,
        store4,
        async_load=True,
        group_by_target=True,
        transfer_batch_size=512,
    )
    try:
        assert w._load_batch_size == 512
        meta = MooncakeStoreMetadata(
            async_loads=[RequestTransfers(1001, [PageTransfer((1).to_bytes(32, "big"), 0, 1)])]
        )
        w.bind_allocation_fence(lambda req_ids: None)
        w.bind_connector_meta(meta)
        w.start_load_kv(None)
        deadline = time.monotonic() + 2.0
        done: list[int] = []
        started = [1001]
        while time.monotonic() < deadline and not done:
            _, done = w.get_finished([], started)
            started = []
            if not done:
                time.sleep(0.005)
        assert done == [1001]
        assert store4.group_by_target_args == [True]
    finally:
        w.shutdown()

    # Sync load path also passes group_by_target=True.
    store4_sync = FakeFourArgStore()
    w_sync, _, _ = _build_worker_and_scheduler(
        tmp_path, monkeypatch, store4_sync, async_load=False, group_by_target=True
    )
    try:
        meta = MooncakeStoreMetadata(
            loads=[RequestTransfers(1002, [PageTransfer((2).to_bytes(32, "big"), 0, 2)])]
        )
        w_sync.bind_allocation_fence(lambda req_ids: None)
        w_sync.bind_connector_meta(meta)
        w_sync.start_load_kv(None)
        assert store4_sync.group_by_target_args == [True]
    finally:
        w_sync.shutdown()

    # Legacy 3-arg store (FakeStore) transparently falls back without raising.
    store3 = FakeStore()
    w3, _, _ = _build_worker_and_scheduler(
        tmp_path, monkeypatch, store3, async_load=False, group_by_target=True
    )
    try:
        meta = MooncakeStoreMetadata(
            loads=[RequestTransfers(1003, [PageTransfer((3).to_bytes(32, "big"), 0, 3)])]
        )
        w3.bind_allocation_fence(lambda req_ids: None)
        w3.bind_connector_meta(meta)
        w3.start_load_kv(None)
        assert len(store3.get_calls) == 1
        assert w3._store_supports_group_by_target is False
    finally:
        w3.shutdown()


def test_selective_lease_uses_batch_probe_key_and_leases_only_loaded_keys(tmp_path, monkeypatch):
    """P0-1: `selective_lease=True` probes lease-free via `batch_probe_key` and leases on load."""
    store = FakeFourArgStore()
    w, sched, _ = _build_worker_and_scheduler(
        tmp_path,
        monkeypatch,
        store,
        async_load=True,
        selective_lease=True,
        lookup_async=False,
    )
    try:
        ns = w._namespaces[0]
        req = FakeRequest(1101, list(range(12)))
        chain = BlockHashChain(TOKENS_PER_BLOCK)
        chain.extend(req.get_tokens(0))
        for h in chain.hashes[:2]:
            store.exist_keys.add(ns.key(h))

        matched, is_async = sched.get_num_new_matched_tokens(req, 0)
        assert (matched, is_async) == (8, True)
        # Lookup used lease-free batch_probe_key, NOT batch_is_exist!
        assert len(store.probe_calls) == 1
        assert store.probe_calls[0][1] == "none"
        assert store.exist_calls == []

        # When the async load runs, it grants a lease on the loaded keys before GET.
        req.py_num_connector_matched_tokens = 8
        sched.update_state_after_alloc_by_layer_group(req, [[10, 11, 12]])
        meta = sched.take_pending_async_loads_metadata()
        assert meta is not None
        w.bind_allocation_fence(lambda req_ids: None)
        w.bind_connector_meta(meta)
        w.start_load_kv(None)

        deadline = time.monotonic() + 2.0
        done: list[int] = []
        started = [1101]
        while time.monotonic() < deadline and not done:
            _, done = w.get_finished([], started)
            started = []
            if not done:
                time.sleep(0.005)
        assert done == [1101]
        assert len(store.exist_calls) == 1
        assert len(store.exist_calls[0]) == 2
        assert store.group_by_target_args == [True]
    finally:
        w.shutdown()


def test_arrival_time_async_lookup_prefetch_caches_hit_and_cleans_up(tmp_path, monkeypatch):
    """P0-1: Arrival-time async lookup runs in background, caches hit, and clears on reset."""
    store = FakeFourArgStore()
    w, sched, _ = _build_worker_and_scheduler(
        tmp_path,
        monkeypatch,
        store,
        async_load=True,
        lookup_async=True,
        lookup_threads=2,
        selective_lease=True,
    )
    try:
        ns = w._namespaces[0]
        req1 = FakeRequest(1201, list(range(12)))
        req2 = FakeRequest(1202, list(range(50, 62)))
        for h in BlockHashChain(TOKENS_PER_BLOCK).extend(req1.get_tokens(0))[:2]:
            store.exist_keys.add(ns.key(h))

        sched.start_async_lookup(req1, 0)
        sched.start_async_lookup(req2, 0)

        deadline = time.monotonic() + 2.0
        r1 = r2 = None
        while time.monotonic() < deadline and (r1 is None or r2 is None):
            if r1 is None:
                r1 = sched.poll_async_lookup(req1, 0)
            if r2 is None:
                r2 = sched.poll_async_lookup(req2, 0)
            if r1 is None or r2 is None:
                time.sleep(0.005)

        assert r1 == 8
        assert r2 == 0
        probes_before_consume = len(store.probe_calls)

        # Consuming via get_num_new_matched_tokens uses the cached result (zero extra RPC).
        assert sched.get_num_new_matched_tokens(req1, 0) == (8, True)
        assert len(store.probe_calls) == probes_before_consume

        # Reset/finish cleans up cached lookup state.
        sched.request_reset(req2)
        assert 1202 not in sched._lookup_results
        assert 1202 not in sched._lookup_futures
    finally:
        w.shutdown()


def test_preadmit_parks_multiple_async_loads_with_cap_and_kv_watermark(tmp_path, monkeypatch):
    """P0-1: Zero-budget pre-admission concurrently parks up to `max_inflight_async_loads` and respects KV watermark."""
    release_get = threading.Event()
    in_get = 0
    max_in_get = 0
    get_guard = threading.Lock()

    def barrier_get(keys, addrs, sizes):
        nonlocal in_get, max_in_get
        with get_guard:
            in_get += 1
            max_in_get = max(max_in_get, in_get)
        release_get.wait(timeout=3.0)
        with get_guard:
            in_get -= 1
        return [sum(s) for s in sizes]

    store = FakeFourArgStore(get_hook=barrier_get)
    w, sched, _ = _build_worker_and_scheduler(
        tmp_path,
        monkeypatch,
        store,
        async_load=True,
        load_threads=4,
        max_inflight_async_loads=3,
        async_load_kv_high_watermark=0.80,
        lookup_async=True,
        lookup_threads=2,
        selective_lease=True,
        enable_attention_dp=True,
        world_size=4,
    )
    monkeypatch.setattr(kcc_mod, "mpi_rank", lambda: 0)
    monkeypatch.setattr(kcc_mod, "mpi_world_size", lambda: 4)
    try:
        mgr = KvCacheConnectorManager(w, sched, enable_attention_dp=True)
        ns = w._namespaces[0]

        reqs = [FakeRequest(1300 + i, list(range(i * 20, i * 20 + 12))) for i in range(5)]
        for r in reqs:
            r.prompt_len = len(r.get_tokens(0))
            r.py_connector_allocation_reported = False
            r.py_served_prefix_end = 0
            r.py_ctx_pre_resize_cap = None
            r.is_generation_only_request = False
            r.is_disagg_generation_init_state = False

            def _set_prepop(pos, tpb, _r=r):
                _r.context_current_position = pos
                _r.context_remaining_length = _r.prompt_len - pos

            r.set_prepopulated_prompt_len = _set_prepop
            chain = BlockHashChain(TOKENS_PER_BLOCK)
            chain.extend(r.get_tokens(0))
            for h in chain.hashes[:2]:
                store.exist_keys.add(ns.key(h))

        # Build a lightweight KVCacheManagerV2 harness binding the real pre-admission logic.
        kv_mgr = object.__new__(KVCacheManagerV2)
        kv_mgr.kv_connector_manager = mgr
        kv_mgr.is_draft = False
        kv_mgr.enable_block_reuse = False
        kv_mgr.tokens_per_block = TOKENS_PER_BLOCK
        kv_mgr.num_extra_kv_tokens = 0
        kv_mgr.kv_cache_map = {}
        kv_mgr._on_allocation_stream = set()
        kv_mgr._allocation_ready = {}
        kv_mgr._pending_py_connector_reuse = {}
        kv_mgr._stream = None
        kv_mgr._allocation_stream = None
        kv_mgr.wait_allocation_fences = MagicMock()

        used_blocks = [10]
        total_blocks = 100
        kv_mgr.get_primary_block_counts = lambda: (used_blocks[0], total_blocks)

        class FakeKVCache:
            def __init__(self):
                self.num_committed_tokens = 0
                self.capacity = 0
                self.history_length = 0
                self.cuda_stream = 0

            def resize(self, cap, history=None):
                self.capacity = cap
                if history is not None:
                    self.history_length = history
                used_blocks[0] += 10
                return True

        def fake_prepare_context(r):
            kv_mgr.kv_cache_map[r.py_request_id] = FakeKVCache()
            return True

        kv_mgr.prepare_context = fake_prepare_context
        kv_mgr.get_page_indices_by_layer_group = lambda r: [
            [r.py_request_id % 100 + 1, r.py_request_id % 100 + 2]
        ]
        kv_mgr.drop_context_allocation = lambda r: kv_mgr.kv_cache_map.pop(r.py_request_id, None)

        # Tick 1 triggers background async lookups; wait briefly until lookups complete.
        admitted_total = kv_mgr.preadmit_connector_async_loads(reqs)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and admitted_total < 3:
            admitted_total += kv_mgr.preadmit_connector_async_loads(reqs)
            if admitted_total < 3:
                time.sleep(0.005)
        assert admitted_total == 3
        assert [r.state for r in reqs[:3]] == [
            LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        ] * 3
        assert [r.state for r in reqs[3:]] == [LlmRequestState.CONTEXT_INIT] * 2
        assert mgr.num_pending_async_loads() == 3

        # Wait until all 3 background GET threads enter concurrently.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and max_in_get < 3:
            time.sleep(0.005)
        assert max_in_get == 3

        # Release the first 3 loads and drain them back to CONTEXT_INIT.
        release_get.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and mgr.num_pending_async_loads() > 0:
            mgr.get_finished()
            time.sleep(0.005)
        assert mgr.num_pending_async_loads() == 0
        assert all(r.state == LlmRequestState.CONTEXT_INIT for r in reqs[:3])
        assert all(r.py_served_prefix_end == 8 for r in reqs[:3])
        assert all(r.request_id in mgr.finished_async_loading_requests for r in reqs[:3])

        # Now raise primary KV utilization above the 0.80 watermark: remaining reqs must NOT pre-admit!
        used_blocks[0] = 85
        assert kv_mgr.preadmit_connector_async_loads(reqs) == 0
        assert [r.state for r in reqs[3:]] == [LlmRequestState.CONTEXT_INIT] * 2
    finally:
        release_get.set()
        w.shutdown()


def test_preadmit_zero_budget_multi_request_allows_ready_requests_to_fill_compute_budget(
    tmp_path, monkeypatch
):
    """P0-1: Pre-admitted async loads consume zero token budget; finished loads get scheduled first."""
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import (
        KVCacheV2Scheduler,
        ScheduleAction,
    )

    store = FakeFourArgStore()
    w, sched, _ = _build_worker_and_scheduler(
        tmp_path,
        monkeypatch,
        store,
        async_load=True,
        load_threads=4,
        max_inflight_async_loads=4,
        async_load_kv_high_watermark=0.90,
        lookup_async=False,
        selective_lease=True,
        enable_attention_dp=True,
        world_size=4,
    )
    monkeypatch.setattr(kcc_mod, "mpi_rank", lambda: 0)
    monkeypatch.setattr(kcc_mod, "mpi_world_size", lambda: 4)
    try:
        mgr = KvCacheConnectorManager(w, sched, enable_attention_dp=True)
        ns = w._namespaces[0]

        # req_hit_1 and req_hit_2 match in Mooncake; req_miss has no external match.
        req_hit_1 = FakeRequest(1401, list(range(0, 12)))
        req_hit_2 = FakeRequest(1402, list(range(100, 112)))
        req_miss = FakeRequest(1403, list(range(200, 212)))
        for r in (req_hit_1, req_hit_2, req_miss):
            r.prompt_len = len(r.get_tokens(0))
            r.py_connector_allocation_reported = False
            r.py_served_prefix_end = 0
            r.py_ctx_pre_resize_cap = None
            r.is_generation_only_request = False
            r.is_disagg_generation_init_state = False

            def _set_prepop(pos, tpb, _r=r):
                _r.context_current_position = pos
                _r.context_remaining_length = _r.prompt_len - pos

            r.set_prepopulated_prompt_len = _set_prepop

        for r in (req_hit_1, req_hit_2):
            for h in BlockHashChain(TOKENS_PER_BLOCK).extend(r.get_tokens(0))[:2]:
                store.exist_keys.add(ns.key(h))

        # Wire minimal KVCacheManagerV2 for pre-admission.
        kv_mgr = object.__new__(KVCacheManagerV2)
        kv_mgr.kv_connector_manager = mgr
        kv_mgr.is_draft = False
        kv_mgr.enable_block_reuse = False
        kv_mgr.tokens_per_block = TOKENS_PER_BLOCK
        kv_mgr.num_extra_kv_tokens = 0
        kv_mgr.kv_cache_map = {}
        kv_mgr._on_allocation_stream = set()
        kv_mgr._allocation_ready = {}
        kv_mgr._pending_py_connector_reuse = {}
        kv_mgr._stream = None
        kv_mgr._allocation_stream = None
        kv_mgr.wait_allocation_fences = MagicMock()
        kv_mgr.get_primary_block_counts = lambda: (0, 100)

        class FakeKVCache:
            def __init__(self):
                self.num_committed_tokens = 0
                self.capacity = 0
                self.history_length = 0
                self.cuda_stream = 0

            def resize(self, cap, history=None):
                self.capacity = cap
                if history is not None:
                    self.history_length = history
                return True

        kv_mgr.prepare_context = lambda r: (
            kv_mgr.kv_cache_map.__setitem__(r.py_request_id, FakeKVCache()) or True
        )
        kv_mgr.get_page_indices_by_layer_group = lambda r: [[1, 2]]
        kv_mgr.drop_context_allocation = lambda r: kv_mgr.kv_cache_map.pop(r.py_request_id, None)

        # Single pre-admit call parks BOTH external hits concurrently, leaves req_miss untouched!
        admitted = kv_mgr.preadmit_connector_async_loads([req_hit_1, req_hit_2, req_miss])
        assert admitted == 2
        assert req_hit_1.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        assert req_hit_2.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        assert req_miss.state == LlmRequestState.CONTEXT_INIT
        # req_miss cache was cleanly dropped after miss.
        assert req_miss.py_request_id not in kv_mgr.kv_cache_map

        # Wait for the 2 async loads to finish and transition back to CONTEXT_INIT.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and mgr.num_pending_async_loads() > 0:
            mgr.get_finished()
            time.sleep(0.005)
        assert mgr.num_pending_async_loads() == 0
        assert req_hit_1.state == LlmRequestState.CONTEXT_INIT
        assert req_hit_2.state == LlmRequestState.CONTEXT_INIT

        # Now verify KVCacheV2Scheduler prioritizes finished async loads (req_hit_1, req_hit_2)
        # ahead of fresh req_miss even if req_miss appears earlier in active_requests!
        v2_sched = object.__new__(KVCacheV2Scheduler)
        v2_sched.kv_cache_manager = kv_mgr
        v2_sched.max_num_requests = 8
        v2_sched.max_num_tokens = 12  # Only fits req_hit_1 (4) + req_hit_2 (4) = 8 < 12, or req_miss (12)
        v2_sched.chunking_enabled = False
        v2_sched.chunk_unit_size = 4
        v2_sched.peft_cache_manager = None
        v2_sched.remote_tail_phase = None
        v2_sched._prioritize_first_token_gen = False
        v2_sched._prefix_skip_enabled = False
        v2_sched._prev_first_chunk_contributors = {}
        v2_sched._context_init_state_value = LlmRequestState.CONTEXT_INIT.value
        v2_sched._encoder_init_state_value = LlmRequestState.ENCODER_INIT.value
        v2_sched._disagg_gen_init_state_value = LlmRequestState.DISAGG_GENERATION_INIT.value
        v2_sched._no_schedule_until_state_value = LlmRequestState.ENCODER_INIT.value
        v2_sched._no_schedule_after_state_value = LlmRequestState.GENERATION_COMPLETE.value
        v2_sched._collect_contributed_blocks = lambda *a, **kw: None
        v2_sched._detect_deadlock = lambda *a, **kw: None

        for r in (req_miss, req_hit_1, req_hit_2):
            r.state_value = r.state.value
            r.py_csa2_remote_tail_mode = None
            r.is_disagg_context_transmission_state = False
            r.is_disagg_generation_transmission_in_progress = False
            r.is_generation_complete_state = False
            r.py_kv_onboard_pending = False

        scheduled_order: list[int] = []

        def fake_try_ctx(req, budget, preempt_fn):
            rem = req.context_remaining_length
            if not budget.can_fit_tokens(rem):
                return ScheduleAction.SKIP, 0, False
            scheduled_order.append(req.py_request_id)
            return ScheduleAction.SCHEDULED, rem, False

        v2_sched._try_schedule_context = fake_try_ctx
        _, scheduled_ctx, _, _, _, _, _ = v2_sched._schedule_loop(
            [req_miss, req_hit_1, req_hit_2], set()
        )
        # Finished async loads (4 tokens each) were prioritized ahead of req_miss (12 tokens)!
        assert scheduled_order == [1401, 1402]
        assert [r.py_request_id for r in scheduled_ctx] == [1401, 1402]
    finally:
        w.shutdown()


def test_large_prefix_deferred_instead_of_truncated_and_admitted_when_kv_frees(
    tmp_path, monkeypatch
):
    """Trap 2 fix: Large external prefix hits wait for KV headroom instead of truncating to 1 chunk."""
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import (
        KVCacheV2Scheduler,
        ScheduleAction,
    )

    store = FakeFourArgStore()
    w, sched, _ = _build_worker_and_scheduler(
        tmp_path,
        monkeypatch,
        store,
        async_load=True,
        load_threads=4,
        max_inflight_async_loads=4,
        async_load_kv_high_watermark=0.60,
        lookup_async=True,
        lookup_threads=2,
        selective_lease=True,
        defer_large_prefix_truncation=True,
        enable_attention_dp=True,
        world_size=4,
    )
    monkeypatch.setattr(kcc_mod, "mpi_rank", lambda: 0)
    monkeypatch.setattr(kcc_mod, "mpi_world_size", lambda: 4)
    try:
        mgr = KvCacheConnectorManager(w, sched, enable_attention_dp=True)
        ns = w._namespaces[0]

        # Long request: 160 tokens (40 blocks = 40% of 100-block pool), 39 blocks cached in Mooncake.
        req_long = FakeRequest(1501, list(range(160)))
        # Short miss request: 12 tokens, no cache in Mooncake.
        req_short_miss = FakeRequest(1502, list(range(500, 512)))
        for r in (req_long, req_short_miss):
            r.prompt_len = len(r.get_tokens(0))
            r.py_connector_allocation_reported = False
            r.py_served_prefix_end = 0
            r.py_ctx_pre_resize_cap = None
            r.py_connector_prefix_deferred = False
            r.is_generation_only_request = False
            r.is_disagg_generation_init_state = False

            def _set_prepop(pos, tpb, _r=r):
                _r.context_current_position = pos
                _r.context_remaining_length = _r.prompt_len - pos

            r.set_prepopulated_prompt_len = _set_prepop

        chain = BlockHashChain(TOKENS_PER_BLOCK)
        chain.extend(req_long.get_tokens(0))
        for h in chain.hashes[:39]:
            store.exist_keys.add(ns.key(h))

        kv_mgr = object.__new__(KVCacheManagerV2)
        kv_mgr.kv_connector_manager = mgr
        kv_mgr.is_draft = False
        kv_mgr.enable_block_reuse = False
        kv_mgr.tokens_per_block = TOKENS_PER_BLOCK
        kv_mgr.num_extra_kv_tokens = 0
        kv_mgr.kv_cache_map = {}
        kv_mgr._on_allocation_stream = set()
        kv_mgr._allocation_ready = {}
        kv_mgr._pending_py_connector_reuse = {}
        kv_mgr._stream = None
        kv_mgr._allocation_stream = None
        kv_mgr.wait_allocation_fences = MagicMock()

        # Pool currently at 45% (45/100 blocks). Adding req_long (39 blocks -> 84%) exceeds 0.60 watermark!
        used_blocks = [45]
        total_blocks = 100
        kv_mgr.get_primary_block_counts = lambda: (used_blocks[0], total_blocks)

        class FakeKVCache:
            def __init__(self):
                self.num_committed_tokens = 0
                self.capacity = 0
                self.history_length = 0
                self.cuda_stream = 0

            def resize(self, cap, history=None):
                self.capacity = cap
                if history is not None:
                    self.history_length = history
                used_blocks[0] += (cap + TOKENS_PER_BLOCK - 1) // TOKENS_PER_BLOCK
                return True

        kv_mgr.prepare_context = lambda r: (
            kv_mgr.kv_cache_map.__setitem__(r.py_request_id, FakeKVCache()) or True
        )
        kv_mgr.get_page_indices_by_layer_group = lambda r: [list(range(1, 41))]
        kv_mgr.drop_context_allocation = lambda r: kv_mgr.kv_cache_map.pop(r.py_request_id, None)

        # Trigger async lookups and wait for both to finish.
        kv_mgr.preadmit_connector_async_loads([req_long, req_short_miss])
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if (
                sched.poll_async_lookup(req_long, 0) == 156
                and sched.poll_async_lookup(req_short_miss, 0) == 0
            ):
                break
            time.sleep(0.005)

        # Because prospective util 45+39=84% > 60% watermark, req_long is NOT pre-admitted AND
        # is marked deferred so normal scheduling skips it rather than truncating its 156-tok hit!
        admitted = kv_mgr.preadmit_connector_async_loads([req_long, req_short_miss])
        assert admitted == 0
        assert req_long.py_connector_prefix_deferred is True
        assert req_short_miss.py_connector_prefix_deferred is False

        # Verify KVCacheV2Scheduler skips req_long while admitting req_short_miss!
        v2_sched = object.__new__(KVCacheV2Scheduler)
        v2_sched.kv_cache_manager = kv_mgr
        v2_sched.max_num_requests = 8
        v2_sched.max_num_tokens = 16
        v2_sched.chunking_enabled = False
        v2_sched.chunk_unit_size = 4
        v2_sched.peft_cache_manager = None
        v2_sched.remote_tail_phase = None
        v2_sched._prioritize_first_token_gen = False
        v2_sched._prefix_skip_enabled = False
        v2_sched._prev_first_chunk_contributors = {}
        v2_sched._context_init_state_value = LlmRequestState.CONTEXT_INIT.value
        v2_sched._encoder_init_state_value = LlmRequestState.ENCODER_INIT.value
        v2_sched._disagg_gen_init_state_value = LlmRequestState.DISAGG_GENERATION_INIT.value
        v2_sched._no_schedule_until_state_value = LlmRequestState.ENCODER_INIT.value
        v2_sched._no_schedule_after_state_value = LlmRequestState.GENERATION_COMPLETE.value
        v2_sched._collect_contributed_blocks = lambda *a, **kw: None
        v2_sched._detect_deadlock = lambda *a, **kw: None
        v2_sched._has_pending_connector_load = lambda r: mgr.has_pending_load(r)

        for r in (req_long, req_short_miss):
            r.state_value = r.state.value
            r.py_csa2_remote_tail_mode = None
            r.is_disagg_context_transmission_state = False
            r.is_disagg_generation_transmission_in_progress = False
            r.is_generation_complete_state = False
            r.py_kv_onboard_pending = False

        v2_sched._try_schedule_context = lambda req, budget, p: (
            (ScheduleAction.SCHEDULED, req.context_remaining_length, False)
            if budget.can_fit_tokens(req.context_remaining_length)
            else (ScheduleAction.SKIP, 0, False)
        )
        _, scheduled_ctx, _, _, _, _, _ = v2_sched._schedule_loop(
            [req_long, req_short_miss], set()
        )
        assert [r.py_request_id for r in scheduled_ctx] == [1502]

        # Once active work drains and KV utilization drops to 15% (15+39=54% <= 60%),
        # req_long clears deferral and pre-admits with its FULL 156-token external prefix!
        used_blocks[0] = 15
        admitted = kv_mgr.preadmit_connector_async_loads([req_long])
        assert admitted == 1
        assert req_long.py_connector_prefix_deferred is False
        assert req_long.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        assert req_long.py_served_prefix_end == 156
    finally:
        w.shutdown()


def test_nvlink_protocol_config_and_registration_skip_rdma_peermem(tmp_path, monkeypatch):
    """Phase 2: `protocol='nvlink'` with empty `device_name` works without forcing RDMA peermem."""
    store = FakeFourArgStore()
    w, _, _ = _build_worker_and_scheduler(
        tmp_path,
        monkeypatch,
        store,
        protocol="nvlink",
        device_name="",
        async_load=True,
        max_inflight_async_loads=4,
        async_load_kv_high_watermark=0.60,
        defer_large_prefix_truncation=True,
    )
    try:
        assert w.config.protocol == "nvlink"
        assert w.config.device_name == ""
        assert w.config.async_load_kv_high_watermark == pytest.approx(0.60)
        assert w.config.defer_large_prefix_truncation is True
    finally:
        w.shutdown()



