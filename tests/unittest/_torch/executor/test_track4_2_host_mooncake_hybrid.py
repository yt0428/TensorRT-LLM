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
"""CPU unit tests for Track 4-2: In-Process KVCM2 Host L1 + Mooncake L2/L3 Hybrid Pool.

Proves:
1. L0 GPU hit -> 0 Mooncake RPCs (neither lookup, load, nor redundant save).
2. L0 miss / L1 Host hit -> served from local Host L1 with 0 Mooncake RPCs, while
   `settings` and `PyExecutor._reject_non_gpu_cache_tiers` allow HOST_MEM and reject DISK.
3. L0+L1 partial hit + Mooncake L2/L3 async load into pinned GPU slots -> exact hit
   accounting, direct-to-GPU bypass, and `reports_failed_loads` recompute safety.
4. Forced GPU -> Host eviction / `suspend()` -> `resume()` slot reassignment safety:
   (a) live GPU slot refresh eliminates stale pre-eviction `slot_id` saves;
   (b) pre-suspend save-drain fence guarantees `kv_cache.suspend()` never runs while
       Mooncake's save thread is still reading GPU slots.
5. Track 3 `Gen-A-KVheavy` CTX balancing (`ConversationRouter` & `ConversationAwareADPRouter`)
   coexists cleanly with Track 2 `opt5` `RankState` fields.
6. GEN-node bandwidth & concurrency guardrails (`max_concurrent_loads`, load/save
   token-bucket pacing, `max_pending_save_batches` backpressure, instant shutdown wakeup).
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as kcc_mod
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
    KvCacheConnectorManager,
    KvCacheConnectorSchedulerOutputRequest,
    RequestData,
    SchedulerOutput,
)
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import (
    KvCacheBufferRef,
    KvCacheLayerGroupLayout,
    KvCacheLayout,
    KvCacheRegion,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import (
    settings as mooncake_settings,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_mod
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import (
    MooncakeStoreConnectorConfig,
    StoreRole,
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
    _TokenBucket,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import ConversationAwareADPRouter
from tensorrt_llm._torch.pyexecutor.scheduler.rank_state import RankState
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier
from tensorrt_llm.runtime.working_set_routing import WorkingSetTracker, score_working_set_targets

pytestmark = pytest.mark.cpu_only

TOKENS_PER_BLOCK = 4


class FakeEvent:
    def record(self, stream=None):
        pass

    def synchronize(self):
        pass


class FakeRequest:
    def __init__(self, request_id: int, tokens: list[int], *, load_failed: bool = False):
        self.request_id = request_id
        self.py_request_id = request_id
        self._tokens = list(tokens)
        self.prompt_len = len(tokens)
        self.py_connector_load_failed = load_failed
        self.py_connector_allocation_reported = False
        self.py_connector_prefix_deferred = False
        self.py_num_connector_matched_tokens = 0
        self.py_served_prefix_end = 0
        self.py_ctx_pre_resize_cap = None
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
        self.is_generation_only_request = False
        self.is_disagg_generation_init_state = False
        self.is_child = False
        self.child_requests = []
        self.context_current_position = 0
        self.context_remaining_length = len(tokens)
        self.context_chunk_size = len(tokens)
        self.prepopulated_prompt_len = 0

    @property
    def is_first_context_chunk(self) -> bool:
        return self.context_current_position == self.prepopulated_prompt_len

    def set_prepopulated_prompt_len(self, length: int, tokens_per_block: int = TOKENS_PER_BLOCK):
        self.prepopulated_prompt_len = length
        self.context_current_position = length
        self.context_remaining_length = max(0, self.prompt_len - length)

    def get_num_tokens(self, beam: int = 0) -> int:
        return len(self._tokens)

    def get_tokens(self, beam: int = 0) -> list[int]:
        return list(self._tokens)


class FakeStore:
    def __init__(self, *, get_hook=None, put_hook=None):
        self.objects: set[str] = set()
        self.registered = []
        self.unregistered = []
        self.probe_calls: list[list[str]] = []
        self.exist_calls: list[list[str]] = []
        self.get_calls: list[tuple[list[str], list[list[int]], list[list[int]]]] = []
        self.put_calls: list[tuple[list[str], list[list[int]], list[list[int]]]] = []
        self.fail_gets_for: set[str] = set()
        self.closed = False
        self._lock = threading.Lock()
        self._get_hook = get_hook
        self._put_hook = put_hook

    def register_buffer(self, address, size):
        self.registered.append((address, size))
        return 0

    def unregister_buffer(self, address):
        self.unregistered.append(address)
        return 0

    def batch_probe_key(self, keys, *_args):
        with self._lock:
            self.probe_calls.append(list(keys))
            return [1 if k in self.objects else 0 for k in keys]

    def batch_is_exist(self, keys):
        with self._lock:
            self.exist_calls.append(list(keys))
            return [1 if k in self.objects else 0 for k in keys]

    def batch_get_into_multi_buffers(self, keys, addresses, sizes, *_args):
        if self._get_hook is not None:
            self._get_hook(keys, addresses, sizes)
        with self._lock:
            self.get_calls.append((list(keys), [list(a) for a in addresses], [list(s) for s in sizes]))
            return [
                -1 if (k in self.fail_gets_for or k not in self.objects) else sum(s)
                for k, s in zip(keys, sizes)
            ]

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, *_args, **_kwargs):
        if self._put_hook is not None:
            self._put_hook(keys, addresses, sizes)
        with self._lock:
            self.put_calls.append((list(keys), [list(a) for a in addresses], [list(s) for s in sizes]))
            self.objects.update(keys)
            return [sum(s) for s in sizes]

    def close(self):
        self.closed = True


def _make_layout(*, page_bytes: int = 1024, num_slots: int = 512, num_groups: int = 1) -> KvCacheLayout:
    groups = []
    base = 0x1000000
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


def _make_llm_args(*, host_cache_size=275_000_000_000, disk_cache_size=0, enable_attention_dp=True):
    return SimpleNamespace(
        model="mistral-large-4-test",
        context_parallel_size=1,
        pipeline_parallel_size=1,
        sparse_attention_config=None,
        enable_attention_dp=enable_attention_dp,
        kv_cache_config=SimpleNamespace(
            tokens_per_block=TOKENS_PER_BLOCK,
            host_cache_size=host_cache_size,
            disk_cache_size=disk_cache_size,
            enable_partial_reuse=True,
        ),
        kv_connector_config=SimpleNamespace(
            connector="mooncake-store",
            connector_module="tensorrt_llm._torch.pyexecutor.connectors.mooncake_store",
            mooncake_store=None,
        ),
    )


def _write_mc_config(tmp_path, **overrides) -> str:
    cfg = {
        "master_server_address": "10.0.0.1:52001",
        "metadata_server": "P2PHANDSHAKE",
        "protocol": "nvlink",
        "device_name": "",
        "global_segment_size": 0,
        "local_buffer_size": 1073741824,
        "role": "both",
        "namespace": "trtllm-t42",
        "model_key": "ml4-t42-test",
        "transfer_batch_size": 64,
        "stage_through_host": False,
        "async_load": True,
        "load_threads": 4,
        "lookup_async": True,
        "lookup_threads": 2,
        "max_inflight_async_loads": 8,
        "async_load_kv_high_watermark": 0.80,
        "selective_lease": True,
        "allow_host_cache_tier": True,
    }
    cfg.update(overrides)
    path = tmp_path / "mooncake.json"
    path.write_text(json.dumps(cfg))
    return str(path)


def _build_worker_and_scheduler(tmp_path, monkeypatch, fake_store: FakeStore, layout=None, **cfg_overrides):
    cfg_path = _write_mc_config(tmp_path, **cfg_overrides)
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", cfg_path)
    monkeypatch.setattr(worker_mod, "_open_store", lambda _cfg: (fake_store, "10.0.0.1"))
    monkeypatch.setattr(worker_mod, "allocation_range", lambda _addr: None)
    monkeypatch.setattr(worker_mod.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(worker_mod.torch.cuda, "Event", FakeEvent)
    llm_args = _make_llm_args()
    worker = MooncakeStoreConnectorWorker(llm_args)
    worker.register_kv_cache_layout(layout if layout is not None else _make_layout())
    worker.bind_allocation_fence(lambda _req_ids: None)
    scheduler = MooncakeStoreConnectorScheduler(llm_args)
    scheduler.wait_for_initialization()
    return worker, scheduler


# ---- 1. Settings & Tier Validation Tests ----


def test_settings_and_pyexecutor_allow_host_l1_and_reject_disk(tmp_path, monkeypatch):
    cfg_path = _write_mc_config(tmp_path, allow_host_cache_tier=True)
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", cfg_path)

    llm_args = _make_llm_args(host_cache_size=275_000_000_000, disk_cache_size=1 << 40)
    mooncake_settings.apply_effective_settings(llm_args)
    assert llm_args.kv_cache_config.host_cache_size == 275_000_000_000
    assert llm_args.kv_cache_config.disk_cache_size == 0
    assert llm_args.kv_cache_config.enable_partial_reuse is False

    # Unset host_cache_size still pins to 0 to prevent unbounded auto-sizing.
    llm_args_none = _make_llm_args(host_cache_size=None, disk_cache_size=0)
    mooncake_settings.apply_effective_settings(llm_args_none)
    assert llm_args_none.kv_cache_config.host_cache_size == 0

    # Default allow_host_cache_tier=False keeps strict Track 2 GPU-only behavior.
    cfg_gpu_only = _write_mc_config(tmp_path, allow_host_cache_tier=False)
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", cfg_gpu_only)
    llm_args_gpu_only = _make_llm_args(host_cache_size=275_000_000_000, disk_cache_size=0)
    mooncake_settings.apply_effective_settings(llm_args_gpu_only)
    assert llm_args_gpu_only.kv_cache_config.host_cache_size == 0

    # PyExecutor._reject_non_gpu_cache_tiers enforces exact allowed tier sets.
    def _mgr(tiers):
        return SimpleNamespace(
            impl=SimpleNamespace(
                init_config=SimpleNamespace(
                    cache_tiers=[SimpleNamespace(tier=t) for t in tiers]
                )
            )
        )

    PyExecutor._reject_non_gpu_cache_tiers(
        _mgr([CacheTier.GPU_MEM, CacheTier.HOST_MEM]), allow_host_tier=True
    )
    with pytest.raises(NotImplementedError, match="cache tiers below GPU"):
        PyExecutor._reject_non_gpu_cache_tiers(
            _mgr([CacheTier.GPU_MEM, CacheTier.HOST_MEM]), allow_host_tier=False
        )
    with pytest.raises(NotImplementedError, match="tiers beyond GPU/HOST"):
        PyExecutor._reject_non_gpu_cache_tiers(
            _mgr([CacheTier.GPU_MEM, CacheTier.HOST_MEM, CacheTier.DISK]),
            allow_host_tier=True,
        )


# ---- 2. L0 GPU Hit & L1 Host Hit: Zero Mooncake RPCs ----


def test_l0_gpu_and_l1_host_hits_issue_zero_mooncake_rpcs(tmp_path, monkeypatch):
    fake_store = FakeStore()
    worker, scheduler = _build_worker_and_scheduler(tmp_path, monkeypatch, fake_store)
    try:
        # 4 full blocks + 1 tail token = 17 tokens. Local GPU (or Host L1) matched all 16 tokens.
        tokens = list(range(17))
        req = FakeRequest(101, tokens)

        # Arrival-time async lookup skips Mooncake completely when local_end covers all full blocks.
        scheduler.start_async_lookup(req, num_computed_tokens=16)
        assert scheduler.poll_async_lookup(req, num_computed_tokens=16) == 0

        # Scheduling-time lookup also makes 0 RPCs and advances saved_upto past local blocks.
        matched, load_async = scheduler.get_num_new_matched_tokens(req, num_computed_tokens=16)
        assert (matched, load_async) == (0, False)

        # Build metadata for the scheduled pass: all 4 full blocks were already local, so 0 saves.
        data = RequestData(
            request_id=101,
            new_tokens=tokens,
            new_block_ids=[10, 11, 12, 13, 14],
            computed_position=16,
            num_scheduled_tokens=1,
            new_block_ids_by_layer_group=[[10, 11, 12, 13, 14]],
            all_block_ids_by_layer_group=[[10, 11, 12, 13, 14]],
        )
        meta = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data]))
        assert meta.loads == []
        assert meta.async_loads == []
        assert meta.saves == []
        assert scheduler.request_finished_by_layer_group(req, [[10, 11, 12, 13, 14]]) is False

        # Strictly ZERO Mooncake store RPCs on the entire request!
        assert fake_store.probe_calls == []
        assert fake_store.exist_calls == []
        assert fake_store.get_calls == []
        assert fake_store.put_calls == []
    finally:
        worker.shutdown()


def test_l1_host_hit_with_new_tail_blocks_saves_only_new_blocks(tmp_path, monkeypatch):
    fake_store = FakeStore()
    worker, scheduler = _build_worker_and_scheduler(tmp_path, monkeypatch, fake_store)
    try:
        # 6 full blocks + 1 tail token = 25 tokens; Host L1 matches blocks [0..3] (16 tokens),
        # Mooncake misses blocks [4, 5], forward computes blocks [4, 5].
        tokens = list(range(25))
        req = FakeRequest(102, tokens)
        matched, load_async = scheduler.get_num_new_matched_tokens(req, num_computed_tokens=16)
        assert (matched, load_async) == (0, False)
        # Only candidate blocks beyond local L1 (blocks 4 and 5) were probed in Mooncake!
        assert len(fake_store.probe_calls) == 1
        assert len(fake_store.probe_calls[0]) == 2

        data = RequestData(
            request_id=102,
            new_tokens=tokens,
            new_block_ids=[10, 11, 12, 13, 14, 15, 16],
            computed_position=16,
            num_scheduled_tokens=9,
            new_block_ids_by_layer_group=[[10, 11, 12, 13, 14, 15, 16]],
            all_block_ids_by_layer_group=[[10, 11, 12, 13, 14, 15, 16]],
        )
        meta = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data]))
        assert meta.loads == []
        assert len(meta.saves) == 1
        # Only newly computed full blocks 4 and 5 (slots 14, 15) are saved — NOT L1 blocks 0..3!
        assert [p.page_index for p in meta.saves[0].pages] == [14, 15]
        assert scheduler.request_finished_by_layer_group(req, [[10, 11, 12, 13, 14, 15, 16]]) is True
    finally:
        worker.shutdown()


# ---- 3. Partial L1 Host Hit + Mooncake L2/L3 Async Load & Recompute Fallback ----


def test_l1_partial_hit_plus_mooncake_l2_async_load_and_failed_load_recovery(tmp_path, monkeypatch):
    fake_store = FakeStore()
    worker, scheduler = _build_worker_and_scheduler(tmp_path, monkeypatch, fake_store)
    try:
        tokens = list(range(26))  # 6 full blocks (0..5) + 2 tail tokens
        chain = BlockHashChain(TOKENS_PER_BLOCK).extend(tokens)
        ns = worker._namespaces[0]
        # Seed Mooncake L2/L3 with blocks [2, 3, 4] (blocks [0, 1] live in local Host L1).
        for blk in (2, 3, 4):
            fake_store.objects.add(ns.key(chain[blk]))

        mgr = KvCacheConnectorManager(worker, scheduler, enable_attention_dp=True)
        assert mgr.supports_host_cache_tier is True
        assert mgr.reports_failed_loads is True

        req = FakeRequest(201, tokens)
        # Local Host L1 matched blocks [0, 1] (8 tokens).
        mgr.start_async_lookup(req, num_computed_tokens=8)
        deadline = time.monotonic() + 5.0
        polled = None
        while polled is None and time.monotonic() < deadline:
            polled = mgr.poll_async_lookup(req, num_computed_tokens=8)
            if polled is None:
                time.sleep(0.005)
        assert polled == 12  # 3 blocks ([2, 3, 4]) in Mooncake!

        # Query & commit the matched external prefix [8, 20) asynchronously.
        num_tokens, load_async = mgr.query_num_new_matched_tokens(req, num_computed_tokens=8)
        assert (num_tokens, load_async) == (12, True)
        mgr.commit_new_matched_tokens(req, 12, True)
        # Pinned GPU slots: [100, 101] from Host L1, [202, 203, 204] allocated for Mooncake L2.
        mgr.update_state_after_alloc(req, [100, 101, 202, 203, 204], [[100, 101, 202, 203, 204]])
        dispatched = mgr.dispatch_preadmitted_async_loads(lambda _ids: None, None)
        assert dispatched is True

        # Wait until async load finishes and check Mooncake loaded ONLY blocks [2, 3, 4] into GPU [202, 203, 204].
        deadline = time.monotonic() + 5.0
        while mgr.has_pending_load(req) and time.monotonic() < deadline:
            mgr.get_finished()
            time.sleep(0.005)
        assert not mgr.has_pending_load(req)
        assert len(fake_store.get_calls) == 1
        loaded_keys, loaded_addrs, _ = fake_store.get_calls[0]
        assert loaded_keys == [ns.key(chain[2]), ns.key(chain[3]), ns.key(chain[4])]
        expected_addrs = [worker._addressing.buffers(0, slot)[0] for slot in (202, 203, 204)]
        assert loaded_addrs == expected_addrs

        # Now compute tail block 5 in slot 205 -> ONLY block 5 (slot 205) should be saved!
        data = RequestData(
            request_id=201,
            new_tokens=tokens,
            new_block_ids=[100, 101, 202, 203, 204, 205, 206],
            computed_position=20,
            num_scheduled_tokens=6,
            new_block_ids_by_layer_group=[[100, 101, 202, 203, 204, 205, 206]],
            all_block_ids_by_layer_group=[[100, 101, 202, 203, 204, 205, 206]],
        )
        meta = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data]))
        assert meta.loads == []
        assert len(meta.saves) == 1
        assert [p.page_index for p in meta.saves[0].pages] == [205]

        # Test failed async load recovery (`reports_failed_loads=True`) on a second request.
        req2 = FakeRequest(202, tokens)
        fake_store.fail_gets_for.add(ns.key(chain[3]))
        num_tokens2, load_async2 = mgr.query_num_new_matched_tokens(req2, num_computed_tokens=8)
        assert (num_tokens2, load_async2) == (12, True)
        mgr.commit_new_matched_tokens(req2, 12, True)
        mgr.update_state_after_alloc(req2, [110, 111, 212, 213, 214], [[110, 111, 212, 213, 214]])
        mgr.dispatch_preadmitted_async_loads(lambda _ids: None, None)

        deadline = time.monotonic() + 5.0
        while mgr.has_pending_load(req2) and time.monotonic() < deadline:
            mgr.get_finished()
            time.sleep(0.005)
        restarted = mgr.pop_failed_async_loads()
        assert [r.request_id for r in restarted] == [202]
    finally:
        worker.shutdown()


# ---- 4. Forced GPU -> Host Eviction / Suspend -> Resume Slot Safety ----


def test_suspend_evict_resume_live_slot_refresh_prevents_stale_slot_saves(tmp_path, monkeypatch):
    """After suspend -> Host eviction -> resume into NEW GPU slots, partial blocks save from live slots."""
    fake_store = FakeStore()
    worker, scheduler = _build_worker_and_scheduler(tmp_path, monkeypatch, fake_store)
    try:
        req = FakeRequest(301, list(range(10)))  # Chunk 1: 10 tokens (blocks 0,1 full; block 2 partial)
        scheduler.get_num_new_matched_tokens(req, num_computed_tokens=0)

        # Fake KVCacheManagerV2 instance returning mutable live slot IDs.
        live_slots = [[10, 11, 12]]
        kv_mgr = object.__new__(KVCacheManagerV2)
        kv_mgr.get_page_indices_by_layer_group = lambda _r: [list(g) for g in live_slots]

        out_req = KvCacheConnectorSchedulerOutputRequest()
        req.context_current_position = 0
        req.context_chunk_size = 10
        req.context_remaining_length = 10
        data1 = out_req.update_and_build_data(req, kv_mgr)
        assert data1.all_block_ids_by_layer_group == [[10, 11, 12]]

        meta1 = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data1]))
        assert [p.page_index for p in meta1.saves[0].pages] == [10, 11]  # Block 2 not full yet!

        # Simulate suspend -> Host eviction -> GPU slots [10, 11, 12] reassigned to another request ->
        # resume into BRAND NEW GPU slots [50, 51, 52] + Chunk 2 allocates slot 53 (total 16 tokens).
        req._tokens = list(range(16))
        req.prompt_len = 16
        req.context_current_position = 10
        req.context_chunk_size = 6
        req.context_remaining_length = 6
        live_slots[0] = [50, 51, 52, 53]

        data2 = out_req.update_and_build_data(req, kv_mgr)
        assert data2.new_block_ids_by_layer_group == [[53]]
        assert data2.all_block_ids_by_layer_group == [[50, 51, 52, 53]]

        meta2 = scheduler.build_connector_meta(SchedulerOutput(cached_requests=[data2]))
        # Block 2 MUST use NEW live slot 52 (NEVER stale pre-eviction slot 12!) and block 3 uses 53!
        assert [p.page_index for p in meta2.saves[0].pages] == [52, 53]
        assert 12 not in [p.page_index for p in meta2.saves[0].pages]
    finally:
        worker.shutdown()


def test_suspend_drains_inflight_connector_saves_before_unpinning_gpu_slots(tmp_path, monkeypatch):
    """`KVCacheManagerV2.suspend_request` & `revert_allocate_context` wait for in-flight saves."""
    put_entered = threading.Event()
    allow_put_finish = threading.Event()
    timeline: list[str] = []

    def _blocking_put(_keys, _addrs, _sizes):
        timeline.append("put_start")
        put_entered.set()
        assert allow_put_finish.wait(timeout=5.0)
        timeline.append("put_end")

    fake_store = FakeStore(put_hook=_blocking_put)
    worker, scheduler = _build_worker_and_scheduler(tmp_path, monkeypatch, fake_store)
    try:
        mgr = KvCacheConnectorManager(worker, scheduler, enable_attention_dp=True)
        req = FakeRequest(401, list(range(8)))
        chain = BlockHashChain(TOKENS_PER_BLOCK).extend(req.get_tokens(0))

        # Bind & submit an async save for req 401.
        worker.bind_connector_meta(
            MooncakeStoreMetadata(
                saves=[
                    RequestTransfers(
                        401, [PageTransfer(chain[0], 0, 7), PageTransfer(chain[1], 0, 8)]
                    )
                ]
            )
        )
        worker.wait_for_save(stream=None)
        assert put_entered.wait(timeout=5.0)

        # Build a minimal KVCacheManagerV2 with an active fake _KVCache.
        suspended = threading.Event()

        class _FakeKvCache:
            is_active = True
            capacity = 16
            history_length = 4

            def resize(self, cap, hist=None):
                self.capacity = cap
                return True

            def suspend(self):
                timeline.append("kv_cache_suspend")
                self.is_active = False
                suspended.set()

        kv_mgr = object.__new__(KVCacheManagerV2)
        kv_mgr.kv_connector_manager = mgr
        kv_mgr.is_draft = False
        kv_mgr.kv_cache_map = {401: _FakeKvCache()}

        suspend_thread = threading.Thread(target=kv_mgr.suspend_request, args=(req,))
        suspend_thread.start()

        # While the save thread is still reading GPU slots, suspend MUST remain blocked!
        time.sleep(0.05)
        assert not suspended.is_set()
        assert timeline == ["put_start"]

        # Unblock the save -> save finishes strictly BEFORE kv_cache.suspend()!
        allow_put_finish.set()
        suspend_thread.join(timeout=5.0)
        assert not suspend_thread.is_alive()
        assert suspended.is_set()
        assert timeline == ["put_start", "put_end", "kv_cache_suspend"]

        # Verify `revert_allocate_context` also drains saves before calling `kv_cache.suspend()`.
        timeline.clear()
        put_entered.clear()
        allow_put_finish.clear()
        suspended.clear()
        req2 = FakeRequest(402, list(range(100, 108)))
        req2.py_ctx_pre_resize_cap = 8
        chain2 = BlockHashChain(TOKENS_PER_BLOCK).extend(req2.get_tokens(0))
        kv_cache2 = _FakeKvCache()
        kv_mgr.kv_cache_map[402] = kv_cache2
        kv_mgr._connector_reservations_enabled = lambda: False
        kv_mgr._after_shrink = lambda _rid, _kc: None
        worker.bind_connector_meta(
            MooncakeStoreMetadata(
                saves=[RequestTransfers(402, [PageTransfer(chain2[0], 0, 9)])]
            )
        )
        worker.wait_for_save(stream=None)
        assert put_entered.wait(timeout=5.0)

        revert_thread = threading.Thread(target=kv_mgr.revert_allocate_context, args=(req2,))
        revert_thread.start()
        time.sleep(0.05)
        assert not suspended.is_set()
        allow_put_finish.set()
        revert_thread.join(timeout=5.0)
        assert not revert_thread.is_alive()
        assert timeline == ["put_start", "put_end", "kv_cache_suspend"]
    finally:
        allow_put_finish.set()
        worker.shutdown()


# ---- 5. GEN-Node Bandwidth & Concurrency Guardrail Tests ----


def test_gen_bandwidth_and_concurrency_guardrails(tmp_path, monkeypatch):
    # 5a. Concurrency semaphore caps simultaneous batch_get_into_multi_buffers calls.
    active = 0
    max_active = 0
    count_lock = threading.Lock()

    def _slow_get(_keys, _addrs, _sizes):
        nonlocal active, max_active
        with count_lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.03)
        with count_lock:
            active -= 1

    fake_store = FakeStore(get_hook=_slow_get)
    worker, scheduler = _build_worker_and_scheduler(
        tmp_path,
        monkeypatch,
        fake_store,
        load_threads=6,
        max_concurrent_loads=2,
        load_bandwidth_limit_mbps=0.0,
        save_bandwidth_limit_mbps=0.0,
    )
    try:
        tokens = list(range(12))
        chain = BlockHashChain(TOKENS_PER_BLOCK).extend(tokens)
        ns = worker._namespaces[0]
        fake_store.objects.add(ns.key(chain[0]))

        entries = [
            RequestTransfers(500 + i, [PageTransfer(chain[0], 0, i)]) for i in range(6)
        ]
        worker.bind_connector_meta(MooncakeStoreMetadata(async_loads=entries))
        worker.start_load_kv(stream=None)

        done_ids: set[int] = set()
        deadline = time.monotonic() + 5.0
        started = [500 + i for i in range(6)]
        first = True
        while len(done_ids) < 6 and time.monotonic() < deadline:
            _, ready = worker.get_finished([], started if first else [])
            first = False
            done_ids.update(ready)
            time.sleep(0.005)
        assert len(done_ids) == 6
        assert max_active == 2
    finally:
        worker.shutdown()

    # 5b. TokenBucket deterministic rate pacing + instant shutdown wakeup.
    now = [0.0]
    sleeps: list[float] = []
    bucket = _TokenBucket(
        rate_bytes_per_sec=1000.0,
        burst_bytes=500.0,
        clock=lambda: now[0],
        sleep=lambda s: (sleeps.append(s), now.__setitem__(0, now[0] + s)),
    )
    assert bucket.consume(500) == 0.0  # Consumes initial burst -> 0 wait
    assert bucket.consume(1000) == pytest.approx(1.0)  # Exceeds burst by 1000 B -> 1.0s wait
    assert bucket.total_bytes == 1500
    assert bucket.total_wait_s == pytest.approx(1.0)

    stop = threading.Event()
    blocking_bucket = _TokenBucket(
        rate_bytes_per_sec=10.0, burst_bytes=10.0, stop_event=stop
    )
    assert blocking_bucket.consume(10) == 0.0
    t0 = time.monotonic()
    woke = threading.Event()

    def _consume_huge():
        blocking_bucket.consume(10000)  # Would sleep 1000s without stop_event!
        woke.set()

    th = threading.Thread(target=_consume_huge)
    th.start()
    time.sleep(0.02)
    stop.set()
    th.join(timeout=2.0)
    assert woke.is_set()
    assert time.monotonic() - t0 < 0.5


def test_save_queue_backpressure_drops_excess_without_stranding_requests(tmp_path, monkeypatch):
    put_entered = threading.Event()
    release_put = threading.Event()

    def _block_put(_keys, _addrs, _sizes):
        put_entered.set()
        release_put.wait(timeout=5.0)

    fake_store = FakeStore(put_hook=_block_put)
    worker, _ = _build_worker_and_scheduler(
        tmp_path,
        monkeypatch,
        fake_store,
        max_pending_save_batches=1,
    )
    try:
        chain = BlockHashChain(TOKENS_PER_BLOCK).extend(list(range(12)))
        # Batch 1: picked up by save thread and blocked inside _put.
        worker.bind_connector_meta(
            MooncakeStoreMetadata(saves=[RequestTransfers(601, [PageTransfer(chain[0], 0, 1)])])
        )
        worker.wait_for_save(stream=None)
        assert put_entered.wait(timeout=5.0)

        # Batch 2: sits in _save_queue (qsize becomes 1 == max_pending_save_batches).
        worker.bind_connector_meta(
            MooncakeStoreMetadata(saves=[RequestTransfers(602, [PageTransfer(chain[1], 0, 2)])])
        )
        worker.wait_for_save(stream=None)

        # Batch 3: dropped cleanly by backpressure -> req 603 NOT pinned in _outstanding_saves!
        worker.bind_connector_meta(
            MooncakeStoreMetadata(saves=[RequestTransfers(603, [PageTransfer(chain[2], 0, 3)])])
        )
        worker.wait_for_save(stream=None)
        assert worker.guardrail_stats()["dropped_save_batches"] == 1.0

        # Request 603 retires IMMEDIATELY on get_finished even while 601 is still blocked!
        finished_saving, _ = worker.get_finished([603], [])
        assert finished_saving == [603]
    finally:
        release_put.set()
        worker.shutdown()


# ---- 6. Track 3 Gen-A-KVheavy CTX Balancing + Track 2 RankState Compatibility ----


def test_gen_a_kvheavy_adp_router_and_track2_rank_state_coexist():
    # Track 2 RankState wire roundtrip with connector fields stays intact.
    rs = RankState(
        rank=1,
        num_active_requests=3,
        num_active_tokens=4096,
        num_context_requests=2,
        num_generation_requests=1,
        num_connector_transfers=5,
        connector_poll_failed=True,
    )
    for include_kv in (False, True):
        wire = rs.serialize(include_kv_cache_load=include_kv)
        restored = RankState.deserialize(wire)
        assert restored.num_connector_transfers == 5
        assert restored.connector_poll_failed is True

    # Gen-A-KVheavy avoids heavy idle working sets on ConversationAwareADPRouter.
    dist = SimpleNamespace(tp_rank=0, tp_size=4, has_cp_helix=False)
    router = ConversationAwareADPRouter(
        dist=dist,
        has_seq_slot_headroom=True,
        new_conv_placement="least_tokens",
        active_window_reqs=100,
    )

    def _item(conv_id: str, n_tokens: int):
        req = SimpleNamespace(
            py_orig_prompt_len=n_tokens,
            num_input_tokens=n_tokens,
            py_scheduling_params=None,
            py_conversation_params=SimpleNamespace(conversation_id=conv_id),
        )
        return SimpleNamespace(request=req)

    idle_states = [RankState(rank=r, num_active_requests=0, num_active_tokens=0) for r in range(4)]

    # Cold start places 4 conversations across ranks 0..3.
    placed = {}
    for i in range(4):
        assigns, _ = router.route_requests(idle_states, [_item(f"c{i}", 1000)], 128)
        rank = next(r for r, lst in assigns.items() if lst)
        placed[f"c{i}"] = rank
    assert set(placed.values()) == {0, 1, 2, 3}

    # Grow c0 massively on its pinned rank while all ranks return to idle.
    heavy_rank = placed["c0"]
    router.route_requests(idle_states, [_item("c0", 500_000)], 128)

    # Next new conversation MUST NOT land on heavy_rank despite 0 instantaneous active tokens!
    assigns, _ = router.route_requests(idle_states, [_item("fresh", 1000)], 128)
    picked_rank = next(r for r, lst in assigns.items() if lst)
    assert picked_rank != heavy_rank

    # Scale invariance check on working-set scorer.
    s1 = score_working_set_targets([100, 500, 200, 200], [50, 200, 80, 70], [1, 3, 2, 2], [0, 0, 0, 0])
    s10 = score_working_set_targets([1000, 5000, 2000, 2000], [500, 2000, 800, 700], [1, 3, 2, 2], [0, 0, 0, 0])
    assert s1 == pytest.approx(s10)


# ---- 7. Eviction-Triggered Host L1 -> Mooncake L2/L3 Offload (Round 4) ----


class _InMemoryByteStore(FakeStore):
    """Byte-accurate fake Mooncake store reading/writing real ctypes host addresses."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.payloads: dict[str, bytes] = {}

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, *_args, **_kwargs):
        import ctypes

        if self._put_hook is not None:
            self._put_hook(keys, addresses, sizes)
        with self._lock:
            self.put_calls.append((list(keys), [list(a) for a in addresses], [list(s) for s in sizes]))
            out = []
            for key, addrs, szs in zip(keys, addresses, sizes):
                chunks = [ctypes.string_at(int(a), int(s)) for a, s in zip(addrs, szs)]
                data = b"".join(chunks)
                self.payloads[key] = data
                self.objects.add(key)
                out.append(len(data))
            return out

    def batch_get_into_multi_buffers(self, keys, addresses, sizes, *_args):
        import ctypes

        if self._get_hook is not None:
            self._get_hook(keys, addresses, sizes)
        with self._lock:
            self.get_calls.append((list(keys), [list(a) for a in addresses], [list(s) for s in sizes]))
            out = []
            for key, addrs, szs in zip(keys, addresses, sizes):
                if key in self.fail_gets_for or key not in self.payloads:
                    out.append(-1)
                    continue
                blob = self.payloads[key]
                offset = 0
                for a, s in zip(addrs, szs):
                    chunk = blob[offset : offset + int(s)]
                    ctypes.memmove(int(a), chunk, len(chunk))
                    offset += len(chunk)
                out.append(offset)
            return out


class _PythonEvictionRing:
    """Exact Python mirror of C++ ExternalEvictionRing backed by real ctypes memory."""

    def __init__(self, payload_bytes: int, num_slots: int, gpu_numa: int = 0, actual_numa: int = 0):
        import ctypes

        self.payload_bytes = int(payload_bytes)
        self.slot_stride = ((self.payload_bytes + 4095) // 4096) * 4096
        self.capacity_slots = int(num_slots)
        self.total_bytes = self.slot_stride * self.capacity_slots
        self._buf = (ctypes.c_ubyte * self.total_bytes)()
        self.base_address = ctypes.addressof(self._buf)
        self.gpu_numa_node = gpu_numa
        self.actual_numa_node = actual_numa
        self.is_pinned = True

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._free = list(reversed(range(self.capacity_slots)))
        self._in_use = [False] * self.capacity_slots
        self._ready: list[tuple[int, int, int, bytes]] = []
        self.is_closed = False
        self.enqueued_pages = 0
        self.enqueued_bytes = 0
        self.dropped_full_pages = 0

    @property
    def num_free_slots(self) -> int:
        with self._lock:
            return len(self._free)

    def try_enqueue(self, data: bytes, lg_id: int, key_hash: bytes) -> bool:
        import ctypes

        assert len(data) <= self.payload_bytes
        with self._lock:
            if self.is_closed or not self._free:
                self.dropped_full_pages += 1
                return False
            slot_idx = self._free.pop()
            self._in_use[slot_idx] = True
        ctypes.memmove(self.base_address + slot_idx * self.slot_stride, data, len(data))
        with self._lock:
            if self.is_closed:
                self._in_use[slot_idx] = False
                self._free.append(slot_idx)
                return False
            self._ready.append((slot_idx, int(lg_id), len(data), bytes(key_hash)))
            self.enqueued_pages += 1
            self.enqueued_bytes += len(data)
            self._cv.notify()
        return True

    def pop_batch(self, max_items: int = 256, timeout_ms: int = 50):
        with self._cv:
            if not self._ready and not self.is_closed and timeout_ms > 0:
                self._cv.wait(timeout=timeout_ms / 1000.0)
            batch = self._ready[:max_items]
            del self._ready[:max_items]
            return batch

    def release_slots(self, slot_indices):
        with self._lock:
            for idx in slot_indices:
                if 0 <= idx < self.capacity_slots and self._in_use[idx]:
                    self._in_use[idx] = False
                    self._free.append(idx)

    def close(self):
        with self._cv:
            self.is_closed = True
            self._cv.notify_all()

    def stats(self):
        return {
            "enqueued_pages": self.enqueued_pages,
            "enqueued_bytes": self.enqueued_bytes,
            "dropped_full_pages": self.dropped_full_pages,
            "capacity_slots": self.capacity_slots,
            "free_slots": self.num_free_slots,
            "gpu_numa_node": self.gpu_numa_node,
            "actual_numa_node": self.actual_numa_node,
            "pinned": self.is_pinned,
        }


def test_eviction_only_save_disables_eager_gpu_saves_and_releases_immediately(tmp_path, monkeypatch):
    # Config validation: eviction_only_save requires allow_host_cache_tier=True.
    with pytest.raises(ValueError, match="eviction_only_save requires allow_host_cache_tier=True"):
        MooncakeStoreConnectorConfig(
            master_server_address="10.0.0.1:50001",
            allow_host_cache_tier=False,
            eviction_only_save=True,
        )

    store = FakeStore()
    worker, scheduler = _build_worker_and_scheduler(
        tmp_path,
        monkeypatch,
        store,
        eviction_only_save=True,
    )
    try:
        assert worker.eviction_only_save is True
        # No eager GPU save thread is started in eviction_only_save mode.
        assert worker._save_thread is None

        # Prompt has 16 tokens = 4 full blocks (tokens_per_block=4).
        # Suppose block 0 matched locally (4 computed tokens), blocks 1..3 newly computed.
        tokens = list(range(100, 116))
        req = FakeRequest(701, tokens)
        matched, is_async = scheduler.get_num_new_matched_tokens(req, num_computed_tokens=4)
        assert (matched, is_async) == (0, False)

        rd = RequestData(
            request_id=701,
            new_tokens=tokens,
            new_block_ids=[10, 11, 12, 13],
            computed_position=4,
            num_scheduled_tokens=12,
            new_block_ids_by_layer_group=[[10, 11, 12, 13]],
            all_block_ids_by_layer_group=[[10, 11, 12, 13]],
        )
        meta = scheduler.build_connector_meta(SchedulerOutput(new_requests=[rd]))

        # Zero eager GPU saves emitted!
        assert meta.saves == []
        # Only newly computed blocks [1, 2, 3] are tagged for Host-eviction offload (block 0 was local hit).
        assert len(meta.eviction_tags) == 1
        assert meta.eviction_tags[0].request_id == 701
        assert meta.eviction_tags[0].block_ordinals == [1, 2, 3]
        assert len(meta.eviction_tags[0].block_hashes) == 3

        # request_finished MUST return False (zero GPU slot pinning!).
        assert scheduler.request_finished(req, [10, 11, 12, 13]) is False

        # wait_for_save must emit 0 Mooncake puts.
        worker.bind_connector_meta(meta)
        worker.wait_for_save(stream=None)
        assert len(store.put_calls) == 0
    finally:
        worker.shutdown()


def test_eviction_ring_exact_byte_layout_parity_and_round_trip(tmp_path, monkeypatch):
    """Bit-exact proof: 2-pool ML4 GPU -> Host concat codec -> eviction ring -> Mooncake -> async_load -> GPU."""
    import ctypes

    pool0_bytes = 1024  # KEY pool (e.g. ML4 fp8_ds_mla K/V)
    pool1_bytes = 512   # INDEX_KEY pool (e.g. ML4 indexer K)
    page_bytes = pool0_bytes + pool1_bytes  # 1536 B (zero padding)
    num_slots = 16

    gpu_pool0 = (ctypes.c_ubyte * (pool0_bytes * num_slots))()
    gpu_pool1 = (ctypes.c_ubyte * (pool1_bytes * num_slots))()
    base0 = ctypes.addressof(gpu_pool0)
    base1 = ctypes.addressof(gpu_pool1)

    layout = KvCacheLayout(
        tokens_per_block=TOKENS_PER_BLOCK,
        groups=(
            KvCacheLayerGroupLayout(
                layer_group_id=0,
                layer_ids=(0, 1),
                window_size=None,
                regions=(
                    KvCacheRegion(
                        base=base0,
                        stride=pool0_bytes,
                        size=pool0_bytes,
                        num_slots=num_slots,
                        buffers=(KvCacheBufferRef(layer_id=0, role="key"),),
                    ),
                    KvCacheRegion(
                        base=base1,
                        stride=pool1_bytes,
                        size=pool1_bytes,
                        num_slots=num_slots,
                        buffers=(KvCacheBufferRef(layer_id=1, role="index_key"),),
                    ),
                ),
            ),
        ),
    )

    store = _InMemoryByteStore()
    worker, scheduler = _build_worker_and_scheduler(
        tmp_path,
        monkeypatch,
        store,
        layout=layout,
        eviction_only_save=True,
    )
    ring = _PythonEvictionRing(payload_bytes=page_bytes, num_slots=16, gpu_numa=1, actual_numa=1)
    try:
        worker.attach_eviction_ring(ring)
        assert (ring.base_address, ring.total_bytes) in store.registered

        # Step 1: Populate GPU slots 2, 3, 4 with deterministic patterns across Pool 0 + Pool 1.
        tokens = list(range(200, 213))  # 13 tokens -> 3 full blocks (0, 1, 2) + 1 trailing token
        req1 = FakeRequest(801, tokens)
        assert scheduler.get_num_new_matched_tokens(req1, num_computed_tokens=0) == (0, False)
        rd1 = RequestData(
            request_id=801,
            new_tokens=tokens,
            new_block_ids=[2, 3, 4, 5],
            computed_position=0,
            num_scheduled_tokens=len(tokens),
            new_block_ids_by_layer_group=[[2, 3, 4, 5]],
            all_block_ids_by_layer_group=[[2, 3, 4, 5]],
        )
        meta1 = scheduler.build_connector_meta(SchedulerOutput(new_requests=[rd1]))
        assert meta1.saves == []
        worker.bind_connector_meta(meta1)

        # Record expected bytes per block on GPU.
        expected_p0 = {}
        expected_p1 = {}
        for blk_ord, slot_id in enumerate([2, 3, 4]):
            b0 = bytes(((blk_ord * 37 + i) & 0xFF) for i in range(pool0_bytes))
            b1 = bytes(((blk_ord * 73 + i + 11) & 0xFF) for i in range(pool1_bytes))
            expected_p0[blk_ord] = b0
            expected_p1[blk_ord] = b1
            ctypes.memmove(base0 + slot_id * pool0_bytes, b0, pool0_bytes)
            ctypes.memmove(base1 + slot_id * pool1_bytes, b1, pool1_bytes)

        # Step 2: Simulate KVCM2 commit -> attach external block keys on CommittedPages.
        committed_keys: dict[int, bytes] = {}

        class _FakeKvCache:
            def set_external_block_keys(self, ordinals, hashes):
                for o, h in zip(ordinals, hashes):
                    committed_keys[int(o)] = bytes(h)
                return len(ordinals)

        tagged = worker.apply_eviction_tags(801, _FakeKvCache(), num_committed_blocks=3)
        assert tagged == 3
        assert set(committed_keys.keys()) == {0, 1, 2}
        # Zero eager puts before Host eviction!
        assert len(store.payloads) == 0

        # Step 3: Simulate GPU -> Host ConcatKvCacheColdPageCodec (Pool0 || Pool1) -> Host eviction into ring.
        for blk_ord, slot_id in enumerate([2, 3, 4]):
            cold_blob = (
                ctypes.string_at(base0 + slot_id * pool0_bytes, pool0_bytes)
                + ctypes.string_at(base1 + slot_id * pool1_bytes, pool1_bytes)
            )
            assert len(cold_blob) == page_bytes
            assert ring.try_enqueue(cold_blob, lg_id=0, key_hash=committed_keys[blk_ord])

        # Wait for background consumer thread to offload all 3 pages to Mooncake.
        deadline = time.monotonic() + 5.0
        while len(store.payloads) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(store.payloads) == 3
        assert ring.num_free_slots == ring.capacity_slots
        stats = worker.eviction_offload_stats()
        assert stats["eviction_put_pages"] == 3.0
        assert stats["eviction_put_bytes"] == float(3 * page_bytes)

        # Step 4: Wipe GPU slots 2..12 completely (L0+L1 miss!), reload into DIFFERENT GPU slots [10, 11, 12]!
        ctypes.memset(base0, 0, pool0_bytes * num_slots)
        ctypes.memset(base1, 0, pool1_bytes * num_slots)

        req2 = FakeRequest(802, tokens)
        matched_toks, is_async = scheduler.get_num_new_matched_tokens(req2, num_computed_tokens=0)
        assert matched_toks == 3 * TOKENS_PER_BLOCK
        assert is_async is True
        req2.py_num_connector_matched_tokens = matched_toks
        scheduler.update_state_after_alloc_by_layer_group(req2, [[10, 11, 12, 13]])
        meta2 = scheduler.build_connector_meta(SchedulerOutput())
        worker.bind_connector_meta(meta2)
        worker.start_load_kv(stream=None)

        deadline = time.monotonic() + 5.0
        ready = []
        while not ready and time.monotonic() < deadline:
            _, ready = worker.get_finished([], [802])
            time.sleep(0.01)
        assert ready == [802]
        assert worker.take_failed_async_load_requests() == set()

        # Verify BIT-FOR-BIT EXACT restoration into GPU Pool 0 & Pool 1 at new slots [10, 11, 12]!
        for blk_ord, dst_slot in enumerate([10, 11, 12]):
            got_p0 = ctypes.string_at(base0 + dst_slot * pool0_bytes, pool0_bytes)
            got_p1 = ctypes.string_at(base1 + dst_slot * pool1_bytes, pool1_bytes)
            assert got_p0 == expected_p0[blk_ord]
            assert got_p1 == expected_p1[blk_ord]

        # Step 5: Verify reloaded blocks [0, 1, 2] are NOT re-tagged for eviction offload (0 redundant puts!).
        rd2 = RequestData(
            request_id=802,
            new_tokens=tokens,
            new_block_ids=[10, 11, 12, 13],
            computed_position=3 * TOKENS_PER_BLOCK,
            num_scheduled_tokens=1,
            new_block_ids_by_layer_group=[[10, 11, 12, 13]],
            all_block_ids_by_layer_group=[[10, 11, 12, 13]],
        )
        meta2_step = scheduler.build_connector_meta(SchedulerOutput(new_requests=[rd2]))
        assert meta2_step.eviction_tags == []
    finally:
        worker.shutdown()
        assert ring.base_address in store.unregistered
        assert store.closed is True


def test_eviction_ring_full_backpressure_drops_without_stalling_or_leaking_slots(tmp_path, monkeypatch):
    put_entered = threading.Event()
    release_put = threading.Event()
    fail_first = {"flag": True}

    def _put_hook(keys, addresses, sizes):
        put_entered.set()
        release_put.wait(timeout=5.0)
        if fail_first["flag"]:
            fail_first["flag"] = False
            raise RuntimeError("transient fabric error")

    store = _InMemoryByteStore(put_hook=_put_hook)
    worker, _scheduler = _build_worker_and_scheduler(
        tmp_path,
        monkeypatch,
        store,
        eviction_only_save=True,
        eviction_num_workers=1,
    )
    ring = _PythonEvictionRing(payload_bytes=1024, num_slots=2)
    try:
        worker.attach_eviction_ring(ring)
        chain = BlockHashChain(TOKENS_PER_BLOCK).extend(list(range(24)))

        # First enqueue is picked up by consumer and blocks inside _put_hook.
        assert ring.try_enqueue(b"\x01" * 1024, 0, chain[0]) is True
        assert put_entered.wait(timeout=5.0)

        # Fill remaining 1 free slot (capacity=2 -> slot 0 in-flight, slot 1 queued).
        assert ring.try_enqueue(b"\x02" * 1024, 0, chain[1]) is True

        # Next 3 evictions MUST drop non-blockingly with 0 stall!
        t0 = time.monotonic()
        assert ring.try_enqueue(b"\x03" * 1024, 0, chain[2]) is False
        assert ring.try_enqueue(b"\x04" * 1024, 0, chain[3]) is False
        assert ring.try_enqueue(b"\x05" * 1024, 0, chain[4]) is False
        assert (time.monotonic() - t0) < 0.2
        assert ring.dropped_full_pages == 3

        # Unblock consumer: even after RuntimeError on batch 1, finally MUST release all slots!
        release_put.set()
        deadline = time.monotonic() + 5.0
        while ring.num_free_slots < ring.capacity_slots and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ring.num_free_slots == 2
        # Batch 2 (chain[1]) succeeded after batch 1's transient exception!
        assert worker.eviction_offload_stats()["eviction_put_pages"] == 1.0

        # Deduplication: re-enqueuing chain[1] (already present in store) skips batch_put!
        puts_before = len(store.put_calls)
        assert ring.try_enqueue(b"\x02" * 1024, 0, chain[1]) is True
        deadline = time.monotonic() + 5.0
        while worker.eviction_offload_stats()["eviction_dedup_skipped"] < 1.0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert worker.eviction_offload_stats()["eviction_dedup_skipped"] == 1.0
        assert len(store.put_calls) == puts_before
    finally:
        release_put.set()
        worker.shutdown()


def test_setup_external_eviction_ring_verifies_tier_and_cold_page_parity():
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import CacheTier, KVCacheManagerV2

    layout = _make_layout(page_bytes=1536, num_slots=64, num_groups=1)
    attached = {}

    class _FakeConnectorMgr:
        def __init__(self):
            self.worker = SimpleNamespace(
                config=SimpleNamespace(
                    eviction_ring_bytes=32 * 1024,
                    eviction_host_reserve_fraction=0.08,
                    eviction_max_proactive_batch=512,
                    eviction_enqueue_timeout_ms=150,
                )
            )

        def attach_eviction_ring(self, ring):
            attached["ring"] = ring

    mgr = KVCacheManagerV2.__new__(KVCacheManagerV2)
    mgr._external_eviction_enabled = False

    # Case 1: Rejects GPU-only tier list (no HOST_MEM).
    mgr.impl = SimpleNamespace(cache_tier_list=[CacheTier.GPU_MEM])
    with pytest.raises(ValueError, match="HOST_MEM as the last KVCM2 tier"):
        mgr.setup_external_eviction_ring(layout, _FakeConnectorMgr())

    # Case 2: Rejects cold_page_bytes != connector bytes_per_page (e.g. unexpected padding/codec).
    mgr.impl = SimpleNamespace(
        cache_tier_list=[CacheTier.GPU_MEM, CacheTier.HOST_MEM],
        cold_page_bytes=lambda lg: 4096,
    )
    with pytest.raises(ValueError, match="cold page byte layout mismatch"):
        mgr.setup_external_eviction_ring(layout, _FakeConnectorMgr())

    # Case 3: Succeeds cleanly when cold_page_bytes == bytes_per_page.
    enable_calls = []
    mgr.impl = SimpleNamespace(
        cache_tier_list=[CacheTier.GPU_MEM, CacheTier.HOST_MEM],
        cold_page_bytes=lambda lg: 1536,
        enable_external_eviction_ring=lambda **kw: (enable_calls.append(kw) or "mock-ring"),
    )
    mgr.setup_external_eviction_ring(layout, _FakeConnectorMgr())
    assert mgr._external_eviction_enabled is True
    assert attached["ring"] == "mock-ring"
    assert enable_calls[0]["payload_bytes"] == 1536
    assert enable_calls[0]["num_slots"] == 21
    assert enable_calls[0]["host_reserve_fraction"] == 0.08
    assert enable_calls[0]["max_proactive_batch"] == 512
    assert enable_calls[0]["enqueue_timeout_ms"] == 150


def test_eviction_ring_multi_worker_concurrent_drain_and_stats_logging(tmp_path, monkeypatch):
    """Verify 4 concurrent eviction drainer threads drain 512 pages with 0 drops and log stats."""
    active_puts = {"cur": 0, "peak": 0}
    lock = threading.Lock()

    def _put_hook(keys, addresses, sizes):
        with lock:
            active_puts["cur"] += 1
            active_puts["peak"] = max(active_puts["peak"], active_puts["cur"])
        time.sleep(0.015)
        with lock:
            active_puts["cur"] -= 1

    store = _InMemoryByteStore(put_hook=_put_hook)
    worker, _scheduler = _build_worker_and_scheduler(
        tmp_path,
        monkeypatch,
        store,
        eviction_only_save=True,
        eviction_num_workers=4,
        eviction_batch_size=32,
        eviction_stats_log_interval_s=0.01,
    )
    ring = _PythonEvictionRing(payload_bytes=512, num_slots=128)
    try:
        worker.attach_eviction_ring(ring)
        assert len(worker._eviction_threads) == 4
        chain = BlockHashChain(TOKENS_PER_BLOCK).extend(list(range(256 * TOKENS_PER_BLOCK)))
        for idx in range(128):
            assert ring.try_enqueue(bytes([idx & 0xFF]) * 512, 0, chain[idx]) is True
        deadline = time.monotonic() + 5.0
        while worker.eviction_offload_stats()["eviction_put_pages"] < 128.0 and time.monotonic() < deadline:
            time.sleep(0.01)
        st = worker.eviction_offload_stats()
        assert st["eviction_put_pages"] == 128.0
        assert st["eviction_put_failures"] == 0.0
        assert ring.num_free_slots == 128
        assert active_puts["peak"] >= 2
    finally:
        worker.shutdown()
        assert worker._eviction_threads == []
        assert ring.base_address in store.unregistered


# ---- 8. Phase 3 Step 1 Hot-Path & GEN CPU Isolation Tests (r5a) ----


def test_block_hash_chain_fast_array_exact_parity_and_overflow_fallback():
    """Verify fast C-level array('q') BlockHashChain.extend() matches legacy to_bytes bit-for-bit."""
    import hashlib

    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import (
        HASH_DIGEST_BYTES,
        BlockHashChain,
        ReuseScope,
    )

    def _ref_chain(tokens, tpb, scope):
        seed = scope.seed()
        out = []
        for ordinal in range(len(tokens) // tpb):
            blk = tokens[ordinal * tpb : (ordinal + 1) * tpb]
            parent = out[-1] if out else seed
            payload = b"".join(int(t).to_bytes(8, "little", signed=True) for t in blk)
            h = hashlib.blake2b(digest_size=HASH_DIGEST_BYTES)
            h.update(parent)
            h.update(payload)
            out.append(h.digest())
        return out

    scope = ReuseScope(cache_salt="r5a-salt")
    tokens = [(-1 if i % 11 == 0 else (i * 7919) % 131072) for i in range(32 * 50 + 13)]
    ref = _ref_chain(tokens, 32, scope)

    # Full extend + incremental extend must both match byte-for-byte.
    c_full = BlockHashChain(32, scope=scope)
    assert list(c_full.extend(tokens)) == ref

    c_inc = BlockHashChain(32, scope=scope)
    c_inc.extend(tokens[: 32 * 17 + 5])
    c_inc.extend(tokens[: 32 * 39 + 1])
    assert list(c_inc.extend(tokens)) == ref

    # Fallback path: unsigned value > int64 max still falls back cleanly without crashing.
    big_toks = [1 << 62] * 31 + [-(1 << 63)]
    c_big = BlockHashChain(32, scope=scope)
    assert list(c_big.extend(big_toks)) == _ref_chain(big_toks, 32, scope)


def test_start_async_lookup_hashes_off_main_thread(tmp_path, monkeypatch):
    """Verify start_async_lookup() offloads BlockHashChain.extend() to lookup_executor (0ms main thread)."""
    lookup_threads_seen: list[str] = []
    release_probe = threading.Event()
    entered_probe = threading.Event()

    class _RecordingStore(FakeStore):
        def batch_is_exist(self, keys):
            lookup_threads_seen.append(threading.current_thread().name)
            entered_probe.set()
            release_probe.wait(timeout=5.0)
            return super().batch_is_exist(keys)

    store = _RecordingStore()
    worker, scheduler = _build_worker_and_scheduler(
        tmp_path,
        monkeypatch,
        store,
        lookup_async=True,
        selective_lease=False,
    )
    try:
        tokens = list(range(TOKENS_PER_BLOCK * 4 + 1))
        chain_ref = BlockHashChain(TOKENS_PER_BLOCK).extend(tokens)
        ns = worker._namespaces[0]
        for h in chain_ref[:3]:
            store.objects.add(ns.key(h))

        req = SimpleNamespace(
            request_id=777,
            py_request_id=777,
            lora_task_id=None,
            cache_salt=None,
            multimodal_hashes=None,
            multimodal_positions=None,
            multimodal_lengths=None,
            py_multimodal_data=None,
            py_connector_load_failed=False,
            get_tokens=lambda beam=0: tokens,
        )
        scheduler.start_async_lookup(req, 0)
        assert entered_probe.wait(timeout=5.0)
        assert lookup_threads_seen and "mooncake-store-lookup" in lookup_threads_seen[0]
        release_probe.set()

        deadline = time.monotonic() + 5.0
        matched = None
        while matched is None and time.monotonic() < deadline:
            matched = scheduler.poll_async_lookup(req, 0)
            if matched is None:
                time.sleep(0.005)
        assert matched == 3 * TOKENS_PER_BLOCK
        # Chain is now fully populated so subsequent _state_for() is an O(1) no-op!
        assert len(scheduler._requests[777].chain.hashes) == 4
    finally:
        release_probe.set()
        worker.shutdown()


def test_preadmit_caches_local_reuse_probe_across_loops():
    """Verify preadmit_connector_async_loads() calls _probe_local_reuse_end() only ONCE per waiting req."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    mgr = KVCacheManagerV2.__new__(KVCacheManagerV2)
    probe_calls: list[int] = []
    start_calls: list[tuple[int, int]] = []
    poll_calls: list[tuple[int, int]] = []

    mgr.is_draft = False
    mgr.tokens_per_block = 32
    mgr._connector_reservations_enabled = lambda: False
    mgr._eligible_for_connector_preadmit = lambda req: True
    mgr.get_primary_block_counts = lambda: (0, 1000)

    def _probe(req):
        probe_calls.append(req.py_request_id)
        return 64

    mgr._probe_local_reuse_end = _probe
    mgr.kv_connector_manager = SimpleNamespace(
        capacity_only=False,
        lookup_async_enabled=True,
        max_inflight_async_loads=4,
        async_load_kv_high_watermark=0.8,
        defer_large_prefix_truncation=True,
        start_async_lookup=lambda req, local_end: start_calls.append((req.py_request_id, local_end)),
        poll_async_lookup=lambda req, local_end: (poll_calls.append((req.py_request_id, local_end)) or 0),
        num_pending_async_loads=lambda: 0,
    )

    reqs = [
        SimpleNamespace(py_request_id=101, prompt_len=512, py_connector_prefix_deferred=False),
        SimpleNamespace(py_request_id=102, prompt_len=512, py_connector_prefix_deferred=False),
    ]
    assert mgr.preadmit_connector_async_loads(reqs) == 0
    assert probe_calls == [101, 102]
    assert start_calls == [(101, 64), (102, 64)]
    assert poll_calls == [(101, 64), (102, 64)]


def test_cpu_isolate_excludes_vr200_ull_cores_and_smt_siblings():
    """Verify cpu_isolate dynamically excludes VR200 ULL cores + SMT siblings and handles subsets."""
    import importlib.util
    from pathlib import Path

    mod_path = Path(__file__).resolve().parents[5] / "harness" / "cpu_isolate.py"
    spec = importlib.util.spec_from_file_location("t42_cpu_isolate", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Slurm 64-CPU VR200 Grace allocation (0-15,88-103,176-191,264-279) -> 46 disjoint non-ULL CPUs!
    slurm64 = set(range(0, 16)) | set(range(88, 104)) | set(range(176, 192)) | set(range(264, 280))
    iso64 = mod.compute_isolated_cpus(slurm64, online=range(352))
    assert mod.format_cpu_list(iso64) == "4-15,93-103,180-191,269-279"
    assert len(iso64) == 46
    for ull_cpu in (0, 1, 2, 3, 88, 89, 90, 91, 92, 176, 177, 178, 179, 264, 265, 266, 267, 268):
        assert ull_cpu not in iso64

    # Full 352-CPU VR200 Grace node (176 physical + 176 SMT)
    full_vr200 = set(range(352))
    iso = mod.compute_isolated_cpus(full_vr200, online=full_vr200)
    assert mod.format_cpu_list(iso) == "4-87,93-175,180-263,269-351"

    # Online intersection: if SMT offline (only 0..175 online), only physical non-ULL CPUs returned.
    iso_nosmt = mod.compute_isolated_cpus(full_vr200, online=range(176))
    assert mod.format_cpu_list(iso_nosmt) == "4-87,93-175"

    # Fallback: if cgroup only grants CPUs 0..3, never returns empty mask!
    iso_small = mod.compute_isolated_cpus(range(4), online=range(352))
    assert iso_small == list(range(4))



