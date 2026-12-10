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
"""CPU unit tests for Track 2 Mooncake Store (DEP4 ADP, failed-load retry, RoCE, sub-batching, reuse stats)."""

import json
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as connector_module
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
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import (
    gpudirect as gpudirect_module,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import (
    staging as staging_module,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import (
    worker as worker_module,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import (
    DEFAULT_MAX_READ_BATCH_BYTES,
    MooncakeStoreConnectorConfig,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.master import (
    resolve_device_name,
)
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
    _batched_reads,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache_stats import (
    KVCacheV2IterationStatsReport,
    KVCacheV2LifeCycleIterationStats,
    append_kv_cache_iteration_stats,
)
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler.rank_state import (
    RankIterStatsPayload,
    RankState,
)
from tensorrt_llm.metrics.collector import MetricsCollector

pytestmark = pytest.mark.cpu_only

TOKENS_PER_BLOCK = 4


class FakeStore:
    def __init__(self):
        self.objects = set()
        self.registered = []
        self.unregistered = []
        self.put_calls = []
        self.get_calls = []
        self.exist_calls = []
        self.fail_gets_for = set()
        self.closed = False

    def register_buffer(self, address, size):
        self.registered.append((address, size))
        return 0

    def unregister_buffer(self, address):
        self.unregistered.append(address)
        return 0

    def batch_is_exist(self, keys):
        self.exist_calls.append(list(keys))
        return [1 if key in self.objects else 0 for key in keys]

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, *args, **kwargs):
        replicate_cfg = args[0] if args else kwargs.get("config")
        self.put_calls.append(
            (list(keys), [list(a) for a in addresses], [list(s) for s in sizes], replicate_cfg)
        )
        self.objects.update(keys)
        return [sum(size) for size in sizes]

    def batch_get_into_multi_buffers(self, keys, addresses, sizes):
        self.get_calls.append(
            (list(keys), [list(a) for a in addresses], [list(s) for s in sizes])
        )
        return [
            -1 if (key in self.fail_gets_for or key not in self.objects) else sum(size)
            for key, size in zip(keys, sizes)
        ]

    def close(self):
        self.closed = True


def _make_layout(*, page_bytes=256, num_slots=16, num_groups=1):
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


def _make_llm_args(*, enable_attention_dp=True, tp_size=4):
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
    }
    cfg.update(overrides)
    path = tmp_path / "mooncake.json"
    path.write_text(json.dumps(cfg))
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(path))
    return path


def _make_worker(
    tmp_path,
    monkeypatch,
    store,
    *,
    rank=0,
    world_size=4,
    enable_attention_dp=True,
    layout=None,
    **cfg_overrides,
):
    _write_config(tmp_path, monkeypatch, **cfg_overrides)
    monkeypatch.setattr(worker_module, "mpi_rank", lambda: rank)
    monkeypatch.setattr(worker_module, "mpi_world_size", lambda: world_size)
    monkeypatch.setattr(worker_module, "validate_node_budget", lambda _cfg: None)
    monkeypatch.setattr(worker_module, "_open_store", lambda _cfg: (store, "10.0.0.1"))
    monkeypatch.setattr(worker_module, "allocation_range", lambda _addr: None)
    llm_args = _make_llm_args(enable_attention_dp=enable_attention_dp, tp_size=world_size)
    w = MooncakeStoreConnectorWorker(llm_args)
    if layout is not None:
        w.register_kv_cache_layout(layout)
    return w


# ---- 1. DEP4 attention-TP key namespacing (w1r0 across all DP ranks & CTX instances) ----


def test_dep4_adp_keys_use_w1r0_across_all_ranks_and_ctx_instances(tmp_path, monkeypatch):
    store = FakeStore()
    layout = _make_layout(page_bytes=256)
    block_hash = b"\xab" * 16

    keys_by_rank = []
    for rank in range(4):
        w = _make_worker(
            tmp_path, monkeypatch, store, rank=rank, world_size=4, enable_attention_dp=True, layout=layout
        )
        try:
            key = w._namespaces[0].key(block_hash)
            assert "/w1r0/" in key
            assert len(w._peer_namespaces[0]) == 1
            assert w._peer_namespaces[0][0].key(block_hash) == key
            keys_by_rank.append(key)
        finally:
            w.shutdown()

    # All 4 DP ranks on CTX0 produce identical keys, and CTX1 (different rank/node) matches too.
    assert len(set(keys_by_rank)) == 1

    # Rank 0 writes a block; rank 3 (or CTX1 rank 2) gets a hit with a single key probe.
    w_ctx0 = _make_worker(
        tmp_path, monkeypatch, store, rank=0, world_size=4, enable_attention_dp=True, layout=layout
    )
    w_ctx1 = _make_worker(
        tmp_path, monkeypatch, store, rank=3, world_size=4, enable_attention_dp=True, layout=layout
    )
    try:
        store.objects.add(w_ctx0._namespaces[0].key(block_hash))
        assert w_ctx1.count_prefix_hit([block_hash]) == 1
        assert len(store.exist_calls[-1]) == 1
    finally:
        w_ctx1.shutdown()
        w_ctx0.shutdown()


def test_non_adp_tp_keeps_rank_and_world_size_keys(tmp_path, monkeypatch):
    store = FakeStore()
    layout = _make_layout(page_bytes=256)
    block_hash = b"\xcd" * 16
    w = _make_worker(
        tmp_path, monkeypatch, store, rank=2, world_size=4, enable_attention_dp=False, layout=layout
    )
    try:
        key = w._namespaces[0].key(block_hash)
        assert "/w4r2/" in key
        assert len(w._peer_namespaces[0]) == 4
    finally:
        w.shutdown()


# ---- 2. enable_attention_dp=True validation & manager collective bypass ----


def test_adp_validation_passes_and_skips_mpi_collectives(tmp_path, monkeypatch):
    store = FakeStore()
    layout = _make_layout()

    def _forbid_mpi(*_args, **_kwargs):
        raise AssertionError("ADP connector must not call MPI collectives")

    monkeypatch.setattr(connector_module, "mpi_broadcast", _forbid_mpi)
    monkeypatch.setattr(connector_module, "mpi_allgather", _forbid_mpi)
    monkeypatch.setattr(connector_module, "mpi_rank", lambda: 2)
    monkeypatch.setattr(connector_module, "mpi_world_size", lambda: 4)

    KvCacheConnectorManager.validate_attention_dp(
        MooncakeStoreConnectorWorker,
        MooncakeStoreConnectorScheduler,
        pp_size=1,
        cp_size=1,
    )

    w = _make_worker(
        tmp_path, monkeypatch, store, rank=2, world_size=4, enable_attention_dp=True, layout=layout
    )
    s = MooncakeStoreConnectorScheduler(_make_llm_args(enable_attention_dp=True, tp_size=4))
    s.wait_for_initialization()
    try:
        mgr = KvCacheConnectorManager(w, s, enable_attention_dp=True)
        assert mgr.enable_attention_dp is True
        assert mgr.reports_failed_loads is True
        mgr.configure_prefix_reservations(False)
        assert mgr.get_finished() == []
    finally:
        w.shutdown()


# ---- 3. reports_failed_loads retry/recompute fallback ----


def test_adp_failed_load_reports_request_instead_of_raising_and_drops_saves(tmp_path, monkeypatch):
    store = FakeStore()
    layout = _make_layout(page_bytes=256)
    w = _make_worker(
        tmp_path, monkeypatch, store, rank=1, world_size=4, enable_attention_dp=True, layout=layout
    )
    try:
        assert w.reports_failed_loads is True
        fenced = []
        w.bind_allocation_fence(lambda req_ids: fenced.append(set(req_ids)))

        h_fail = b"\x01" * 16
        h_ok = b"\x02" * 16
        key_fail = w._namespaces[0].key(h_fail)
        key_ok = w._namespaces[0].key(h_ok)
        store.objects.update({key_fail, key_ok})
        store.fail_gets_for.add(key_fail)

        meta = MooncakeStoreMetadata(
            loads=[
                RequestTransfers(7, [PageTransfer(h_fail, 0, 1)]),
                RequestTransfers(8, [PageTransfer(h_ok, 0, 2)]),
            ],
            saves=[
                RequestTransfers(7, [PageTransfer(b"\x03" * 16, 0, 3)]),
                RequestTransfers(8, [PageTransfer(b"\x04" * 16, 0, 4)]),
            ],
        )
        w.bind_connector_meta(meta)
        w.start_load_kv(None)

        assert fenced == [{7, 8}]
        assert w.take_failed_load_requests() == {7}
        assert w.take_failed_load_requests() == set()
        assert w.take_failed_async_load_requests() == set()

        w.drop_bound_saves([7, 999])
        assert [entry.request_id for entry in meta.saves] == [8]
    finally:
        w.shutdown()


def test_adp_staged_failed_load_only_scatters_surviving_request(tmp_path, monkeypatch):
    store = FakeStore()
    layout = _make_layout(page_bytes=256)
    copies = []
    monkeypatch.setattr(
        staging_module,
        "_memcpy_async",
        lambda dst, src, size, kind, stream: copies.append((int(dst), int(src), int(size))),
    )
    monkeypatch.setattr(staging_module, "sync_stream", lambda _stream: None)
    monkeypatch.setattr(worker_module, "_sync_stream", lambda _stream: None)

    w = _make_worker(
        tmp_path,
        monkeypatch,
        store,
        rank=0,
        world_size=4,
        enable_attention_dp=True,
        layout=layout,
        stage_through_host=True,
    )
    try:
        h_fail = b"\x11" * 16
        h_ok = b"\x22" * 16
        key_fail = w._namespaces[0].key(h_fail)
        key_ok = w._namespaces[0].key(h_ok)
        store.objects.update({key_fail, key_ok})
        store.fail_gets_for.add(key_fail)

        w.bind_connector_meta(
            MooncakeStoreMetadata(
                loads=[
                    RequestTransfers(10, [PageTransfer(h_fail, 0, 1)]),
                    RequestTransfers(11, [PageTransfer(h_ok, 0, 2)]),
                ]
            )
        )
        w.start_load_kv(None)
        assert w.take_failed_load_requests() == {10}
        # Only slot 1 (req 11, page 2) was scattered to device address 0x100000 + 2 * 256.
        assert len(copies) == 1
        assert copies[0][0] == 0x100000 + 2 * 256
    finally:
        w.shutdown()


def test_scheduler_declines_reads_after_py_connector_load_failed_but_keeps_save_state(
    tmp_path, monkeypatch
):
    store = FakeStore()
    layout = _make_layout(page_bytes=256)
    w = _make_worker(
        tmp_path, monkeypatch, store, rank=0, world_size=4, enable_attention_dp=True, layout=layout
    )
    s = MooncakeStoreConnectorScheduler(_make_llm_args(enable_attention_dp=True, tp_size=4))
    s.wait_for_initialization()
    try:
        tokens = list(range(10))
        req = SimpleNamespace(
            request_id=42,
            lora_task_id=None,
            multimodal_hashes=[],
            multimodal_positions=[],
            multimodal_lengths=[],
            cache_salt=None,
            py_connector_load_failed=False,
            get_tokens=lambda _beam: tokens,
        )
        # Pre-populate block 0 and block 1 in the store.
        s.get_num_new_matched_tokens(req, 0)
        hashes = list(s._requests[42].chain.hashes)
        for h in hashes:
            store.objects.add(w._namespaces[0].key(h))

        # Before failure: scheduler offers 2 blocks (8 tokens).
        matched, is_async = s.get_num_new_matched_tokens(req, 0)
        assert (matched, is_async) == (8, False)

        # Simulate failed load restart: request_reset + py_connector_load_failed=True.
        s.request_reset(req)
        req.py_connector_load_failed = True
        matched2, is_async2 = s.get_num_new_matched_tokens(req, 0)
        assert (matched2, is_async2) == (0, False)
        # Save state MUST still be initialized so recomputed blocks can be saved.
        assert 42 in s._requests
        out = SchedulerOutput(
            new_requests=[
                RequestData(
                    request_id=42,
                    new_tokens=tokens,
                    new_block_ids=[0, 1],
                    computed_position=0,
                    num_scheduled_tokens=len(tokens),
                    new_block_ids_by_layer_group=[[0, 1]],
                )
            ]
        )
        meta = s.build_connector_meta(out)
        assert meta.loads == []
        assert len(meta.saves) == 1
        assert len(meta.saves[0].pages) == 2
    finally:
        w.shutdown()


def test_py_executor_recover_failed_connector_loads_restarts_request():
    req_fail = SimpleNamespace(
        request_id=7,
        py_request_id=7,
        py_connector_load_failed=False,
    )
    req_ok = SimpleNamespace(
        request_id=8,
        py_request_id=8,
        py_connector_load_failed=False,
    )
    batch = SimpleNamespace(
        context_requests=[req_fail, req_ok],
        batch_size=2,
        reset_context_requests=lambda reqs: setattr(batch, "context_requests", list(reqs)),
    )
    dropped_saves = []
    dropped_allocs = []
    exec_obj = PyExecutor.__new__(PyExecutor)
    exec_obj.enable_attention_dp = True
    exec_obj.execution_stream = MagicMock()
    exec_obj.kv_connector_manager = MagicMock()
    exec_obj.kv_connector_manager.drop_bound_saves.side_effect = lambda reqs: dropped_saves.extend(
        r.request_id for r in reqs
    )
    exec_obj.kv_cache_manager = MagicMock()
    exec_obj.kv_cache_manager.drop_context_allocation.side_effect = (
        lambda r: dropped_allocs.append(r.request_id)
    )
    exec_obj.resource_manager = MagicMock()
    exec_obj.resource_manager.get_resource_manager.return_value = None
    exec_obj._pad_attention_dp_batch_emptied_by_connector = MagicMock()

    exec_obj._recover_failed_connector_loads(batch, {7})

    assert [r.request_id for r in batch.context_requests] == [8]
    assert req_fail.py_connector_load_failed is True
    assert req_ok.py_connector_load_failed is False
    assert dropped_saves == [7]
    assert dropped_allocs == [7]
    exec_obj.execution_stream.synchronize.assert_called_once()


# ---- 4. RoCE device_name acceptance & 1.25 GiB ClientBuffer read sub-batching ----


def test_roce_explicit_device_name_passes_through(tmp_path, monkeypatch):
    assert resolve_device_name("rdma", "mlx5_30", sysfs_root="/nonexistent") == "mlx5_30"
    path = _write_config(
        tmp_path,
        monkeypatch,
        protocol="rdma",
        device_name="mlx5_30",
        prefer_alloc_in_same_node=True,
        preferred_segment="10.0.0.1",
    )
    cfg = MooncakeStoreConnectorConfig.from_file(str(path))
    assert cfg.protocol == "rdma"
    assert cfg.device_name == "mlx5_30"
    assert cfg.prefer_alloc_in_same_node is True
    assert cfg.preferred_segment == "10.0.0.1"
    # Default read batch budget stays strictly below 1.1 GiB (< 1280 MiB * 0.9).
    assert DEFAULT_MAX_READ_BATCH_BYTES < int(1.1 * (1 << 30))


def test_read_sub_batching_respects_max_read_batch_bytes(tmp_path, monkeypatch):
    # Simulate ML4-like 1.5 MiB pages with a tight 4 MiB read budget -> max 2 pages per batch.
    page_bytes = 1536 * 1024  # 1.5 MiB
    budget = 4 * 1024 * 1024  # 4 MiB
    store = FakeStore()
    layout = _make_layout(page_bytes=page_bytes, num_slots=16)
    w = _make_worker(
        tmp_path,
        monkeypatch,
        store,
        rank=0,
        world_size=4,
        enable_attention_dp=True,
        layout=layout,
        transfer_batch_size=512,
        max_read_batch_bytes=budget,
    )
    try:
        assert w._load_batch_size == 2
        w.bind_allocation_fence(lambda _ids: None)
        pages = []
        for i in range(5):
            h = bytes([i + 1]) * 16
            store.objects.add(w._namespaces[0].key(h))
            pages.append(PageTransfer(h, 0, i))
        w.bind_connector_meta(MooncakeStoreMetadata(loads=[RequestTransfers(1, pages)]))
        w.start_load_kv(None)

        # 5 pages at 1.5 MiB each with 4 MiB budget -> batches of [2, 2, 1].
        assert [len(call[0]) for call in store.get_calls] == [2, 2, 1]
        for _keys, _addrs, batch_sizes in store.get_calls:
            assert sum(sum(s) for s in batch_sizes) <= budget
    finally:
        w.shutdown()


def test_local_first_replicate_config_passed_on_put(tmp_path, monkeypatch):
    class _FakeReplicateConfig:
        def __init__(self):
            self.replica_num = 1
            self.prefer_alloc_in_same_node = False
            self.preferred_segment = ""

    fake_mc_store = types.ModuleType("mooncake.store")
    fake_mc_store.ReplicateConfig = _FakeReplicateConfig
    fake_mc = types.ModuleType("mooncake")
    fake_mc.store = fake_mc_store
    monkeypatch.setitem(sys.modules, "mooncake", fake_mc)
    monkeypatch.setitem(sys.modules, "mooncake.store", fake_mc_store)

    store = FakeStore()
    layout = _make_layout(page_bytes=256)
    w = _make_worker(
        tmp_path,
        monkeypatch,
        store,
        rank=0,
        world_size=4,
        enable_attention_dp=True,
        layout=layout,
        prefer_alloc_in_same_node=True,
        preferred_segment="10.0.0.1",
    )
    try:
        w._put([RequestTransfers(1, [PageTransfer(b"\x55" * 16, 0, 0)])])
        assert len(store.put_calls) == 1
        rcfg = store.put_calls[0][3]
        assert isinstance(rcfg, _FakeReplicateConfig)
        assert rcfg.replica_num == 1
        assert rcfg.prefer_alloc_in_same_node is True
        assert rcfg.preferred_segment == "10.0.0.1"
    finally:
        w.shutdown()


# ---- 5. #20180 pure-Python connector-provided block reuse & cached_tokens stats ----


def test_python_connector_reuse_stats_accounting_and_prometheus():
    mgr = KVCacheManagerV2.__new__(KVCacheManagerV2)
    mgr.tokens_per_block = 64
    mgr.is_draft = False
    mgr.enable_stats = True
    mgr._request_stats_enabled_ids = set()
    mgr._pending_py_connector_reuse = {}
    mgr._iter_py_connector_cached_tokens = 0
    mgr._iter_py_connector_reused_blocks = 0
    mgr.kv_cache_map = {}
    mgr.impl = MagicMock()
    mgr.impl.get_dirty_stats_kv_cache_ids.return_value = set()

    req_ok = SimpleNamespace(py_request_id=101, is_dummy=False, return_perf_metrics=False)
    req_dropped = SimpleNamespace(py_request_id=102, is_dummy=False, return_perf_metrics=False)
    kv_stub = SimpleNamespace()  # No native record_connector_reuse -> pure Python fallback

    # 3 full blocks (192 tokens) for req_ok, 2 full blocks (128 tokens) for req_dropped.
    mgr._record_connector_reuse(req_ok, kv_stub, 0, 192)
    mgr._record_connector_reuse(req_dropped, kv_stub, 64, 192)
    # Simulate req_dropped failing load and being freed before forward.
    mgr._pending_py_connector_reuse.pop(req_dropped.py_request_id, None)

    batch = SimpleNamespace(all_requests=lambda: [req_ok])
    mgr.commit_scheduled_kv_cache_stats(batch)
    assert mgr._iter_py_connector_cached_tokens == 192
    assert mgr._iter_py_connector_reused_blocks == 3

    # Verify serialization & Prometheus exposure.
    reuse_stats = SimpleNamespace(
        primary_max_num_blocks=100,
        primary_free_num_blocks=90,
        primary_used_num_blocks=10,
        primary_evictable_num_blocks=0,
        primary_peak_free_num_blocks=90,
        primary_peak_used_num_blocks=10,
        primary_peak_evictable_num_blocks=0,
        secondary_max_num_blocks=0,
        secondary_free_num_blocks=0,
        secondary_used_num_blocks=0,
        secondary_evictable_num_blocks=0,
        secondary_peak_free_num_blocks=0,
        secondary_peak_used_num_blocks=0,
        secondary_peak_evictable_num_blocks=0,
        iter_alloc_total_blocks=4,
        iter_alloc_new_blocks=1,
        iter_reused_blocks=3,
        iter_full_reused_blocks=3,
        iter_partial_reused_blocks=0,
        iter_missed_blocks=1,
        iter_cache_hit_rate=0.75,
        iter_gen_alloc_blocks=0,
        iter_onboard_blocks=0,
        iter_onboard_bytes=0,
        iter_offload_blocks=0,
        iter_offload_bytes=0,
        iter_intra_device_copy_blocks=0,
        iter_intra_device_copy_bytes=0,
        iter_host_dropped_blocks=0,
        iter_host_dropped_bytes=0,
    )
    report = KVCacheV2IterationStatsReport(
        by_window_size={},
        by_pool_group={},
        by_life_cycle={
            0: KVCacheV2LifeCycleIterationStats(
                life_cycle_id=0,
                pool_group_id=0,
                window_size=None,
                kind="attention",
                stats=reuse_stats,
                connector_reused_blocks=3,
            )
        },
        cached_tokens_by_level=[0],
        cache_level_tiers=["gpu"],
        connector_cached_tokens=192,
    )
    stats_dict = {}
    append_kv_cache_iteration_stats(stats_dict, report)
    assert stats_dict["iterConnectorCachedTokens"] == 192
    assert stats_dict["kvCacheIterationStatsByLifecycle"]["0"]["iterConnectorReusedBlocks"] == 3

    collector = MetricsCollector({"model_name": "ml4", "engine_type": "pytorch"})
    collector.log_iteration_stats(stats_dict)
    conn_tok_sample = collector.counter_tokens_cached_prompt_by_tier.labels(
        model_name="ml4", engine_type="pytorch", cache_level="", cache_tier="connector"
    )._value.get()
    conn_blk_sample = collector.kv_cache_iter_connector_reused_blocks.labels(
        model_name="ml4", engine_type="pytorch"
    )._value.get()
    assert conn_tok_sample == 192
    assert conn_blk_sample == 3


# ---- 6. RankState wire format disambiguation (21 vs 24 vs legacy 19/22) ----


def test_rank_state_round_trip_with_connector_fields():
    payload = RankIterStatsPayload(
        has_iter_stats=1,
        iter_stats_iter=5,
        kv_used_blocks=100,
        kv_total_blocks=1000,
        kv_load_timestamp_ns=123456,
    )
    state = RankState(
        rank=2,
        num_active_requests=4,
        num_active_tokens=1024,
        num_retiring_requests=1,
        iter_stats=payload,
        num_context_requests=3,
        num_generation_requests=1,
        num_connector_transfers=7,
        connector_poll_failed=True,
    )
    compact = state.serialize(include_kv_cache_load=False)
    assert len(compact) == 21
    restored_compact = RankState.deserialize(compact)
    assert restored_compact.rank == 2
    assert restored_compact.num_context_requests == 3
    assert restored_compact.num_generation_requests == 1
    assert restored_compact.num_connector_transfers == 7
    assert restored_compact.connector_poll_failed is True
    assert restored_compact.iter_stats.kv_used_blocks == -1

    full = state.serialize(include_kv_cache_load=True)
    assert len(full) == 24
    restored_full = RankState.deserialize(full)
    assert restored_full.iter_stats.kv_used_blocks == 100
    assert restored_full.iter_stats.kv_total_blocks == 1000
    assert restored_full.num_connector_transfers == 7
    assert restored_full.connector_poll_failed is True

    # Legacy 19-field compact and 22-field full payloads still decode cleanly.
    legacy_compact = RankState.deserialize(compact[:-2])
    assert legacy_compact.num_connector_transfers == 0
    assert legacy_compact.connector_poll_failed is False
    legacy_full = RankState.deserialize(full[:-2])
    assert legacy_full.iter_stats.kv_used_blocks == 100
    assert legacy_full.num_connector_transfers == 0


def test_kvcm2_apply_connector_matched_prefix_blocks_reload_after_failure():
    mgr = KVCacheManagerV2.__new__(KVCacheManagerV2)
    mgr.is_draft = False
    mgr.tokens_per_block = 64
    mgr._pending_py_connector_reuse = {}
    mgr.kv_connector_manager = MagicMock()
    mgr.kv_connector_manager.capacity_only = False
    mgr.kv_connector_manager.query_num_new_matched_tokens.return_value = (128, False)
    mgr.kv_cache_map = {55: SimpleNamespace(num_committed_tokens=0)}

    req = SimpleNamespace(
        py_request_id=55,
        request_id=55,
        prompt_len=256,
        is_dummy=False,
        is_generation_only_request=False,
        is_disagg_generation_init_state=False,
        py_connector_allocation_reported=False,
        py_connector_load_failed=True,
    )
    assert mgr._apply_connector_matched_prefix(req) is False
    mgr.kv_connector_manager.commit_new_matched_tokens.assert_called_once_with(req, 0, False)
    assert mgr._pending_py_connector_reuse == {}
