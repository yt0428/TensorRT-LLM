# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Track 4B: ML4 partial-layer sparse KV offload + DSpark K=3 + Remote Tier."""

from __future__ import annotations

import pathlib
import re
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.offload import (
    SparseOffloadCacheMixin,
    SparseOffloadLayerDescriptor,
    SparseOffloadState,
)
from tensorrt_llm._torch.attention.backends.sparse.offload_kernels import (
    gather_sparse_write_slots,
    merge_verify_selections,
    offset_sparse_slots_inplace,
    remap_verify_slots,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    DEFAULT_ML4_HOST_OFFLOAD_LAYERS,
    TOKEN_BYTES,
    ml4_offload_selection_groups,
    select_ml4_offload_layers,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    HostMemoryLimits,
    KVCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.sparse_offload_memory import sparse_cache_cells
from tensorrt_llm.llmapi.llm_args import (
    KvCacheConfig,
    RemoteCacheConfig,
    RemoteDonorConfig,
    RemoteExpectedDonorsConfig,
    RemoteFabricTransportConfig,
    RemoteLevelConfig,
    SparseKvCacheOffloadConfig,
)
from tensorrt_llm.mapping import Mapping

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[6]
if not (_REPO_ROOT / "cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/config.h").exists():
    _REPO_ROOT = _REPO_ROOT / "src"
_GIB = 1 << 30


def _ml4_72layer_sources() -> list[int]:
    """72-layer Mistral Large 4 topology: 63 KV owners + 9 sharers pointing to Layer 35."""
    sources = list(range(72))
    # 9 layers sharing Layer 35's latent KV (total 63 owners, 9 sharers).
    for sharer in range(36, 45):
        sources[sharer] = 35
    return sources


class _QueryTableSplitSim:
    """Bit-exact Python model of the compact split QueryTable (uint32 key + uint16 slot) in sparseCacheKernels.cu."""

    KEY_EMPTY = 0xFFFFFFFF
    SLOT_EMPTY = 0xFFFF
    MAX_ORDINAL = (1 << 24) - 2
    MAX_SLOT = (1 << 16) - 2

    def __init__(self, table_size: int) -> None:
        assert table_size > 0 and (table_size & (table_size - 1)) == 0
        self.mask = table_size - 1
        self.keys = [self.KEY_EMPTY] * table_size
        self.slots = [self.SLOT_EMPTY] * table_size

    @staticmethod
    def table_size_for(required: int) -> int:
        target = required + (required // 2) + 1
        res = 1
        while res < target:
            res <<= 1
        return res

    @staticmethod
    def slot_of(key: int, mask: int) -> int:
        return ((key * 0x9E3779B1) & 0xFFFFFFFF) & mask

    def find(self, ordinal: int) -> tuple[bool, int]:
        pos = self.slot_of(ordinal, self.mask)
        cur = self.keys[pos]
        while cur != self.KEY_EMPTY and cur != ordinal:
            pos = (pos + 1) & self.mask
            cur = self.keys[pos]
        return cur == ordinal, pos

    def insert(self, ordinal: int) -> None:
        assert 0 <= ordinal <= self.MAX_ORDINAL
        pos = self.slot_of(ordinal, self.mask)
        while True:
            cur = self.keys[pos]
            if cur == self.KEY_EMPTY:
                self.keys[pos] = ordinal
                return
            if cur == ordinal:
                return
            pos = (pos + 1) & self.mask

    def publish(self, ordinal: int, slot: int) -> bool:
        assert 0 <= slot <= self.MAX_SLOT
        found, pos = self.find(ordinal)
        if not found:
            return False
        self.slots[pos] = slot
        return True

    def lookup(self, ordinal: int) -> int:
        found, pos = self.find(ordinal)
        if not found:
            return -1
        slot = self.slots[pos]
        return -1 if slot == self.SLOT_EMPTY else slot


def _align_up_16(n: int) -> int:
    return (n + 15) & ~15


def _sparse_resolve_smem_bytes(
    entries: int, width: int, max_in_flight: int, *, multi_chunk: bool
) -> int:
    """Exact mirror of smemLayout() in sparseCacheKernels.cu."""
    req = width + max_in_flight
    table_size = _QueryTableSplitSim.table_size_for(req)
    off = 0
    off = _align_up_16(off + 4 * table_size)  # uint32_t tableKey
    off = _align_up_16(off + 2 * table_size)  # uint16_t tableSlot
    off = _align_up_16(off + 4 * entries)  # uint32_t entryCache
    off = _align_up_16(off + 1 * entries)  # uint8_t flag
    if multi_chunk:
        off = _align_up_16(off + 1 * entries)  # uint8_t validCache
    off = _align_up_16(off + 4 * req)  # int32_t missOrd
    off = _align_up_16(off + 2 * req)  # uint16_t missIdx
    if multi_chunk:
        off = _align_up_16(off + 1 * req)  # uint8_t missMask
        off = _align_up_16(off + 4 * req)  # int32_t partOrd
        off = _align_up_16(off + 2 * req)  # uint16_t partSlot
        off = _align_up_16(off + 1 * req)  # uint8_t partNeed
    off = _align_up_16(off + 4 * 256)  # int32_t hist[256]
    return off


@pytest.mark.cpu_only
def test_query_table_64bit_1m_tokens_and_cpp_constants() -> None:
    """P0 #2: Verify compact split QueryTable (uint32 key + uint16 slot) 1M+ lookup & <= 227 KiB SMEM fit."""
    config_h = (
        _REPO_ROOT / "cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/config.h"
    ).read_text()
    kernels_h = (
        _REPO_ROOT / "cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/sparseCacheKernels.h"
    ).read_text()
    kernels_cu = (
        _REPO_ROOT / "cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/sparseCacheKernels.cu"
    ).read_text()

    m_bits = re.search(r"kProbeSlotBits\s*=\s*(\d+)", config_h)
    assert m_bits is not None and int(m_bits.group(1)) == 16
    assert "(1U << 24) - 2U" in config_h
    assert "int maxInputTokens = 1;" in config_h
    assert "uint32_t* key;" in kernels_cu
    assert "uint16_t* slot;" in kernels_cu
    assert "sparseResolveTableSize" in kernels_h
    assert "mergeVerifySelectionsKernel" in kernels_cu

    # Verify tableSize = 16384 handles worst-case full 8198 distinct 1M+ ordinals (load factor 0.5004).
    assert _QueryTableSplitSim.table_size_for(8192 + 6) == 16384
    assert _QueryTableSplitSim.table_size_for(2048 + 1) == 4096
    assert _QueryTableSplitSim.table_size_for(1) == 2

    tbl = _QueryTableSplitSim(table_size=16384)
    ordinals = [
        0,
        262_142,
        262_143,
        524_288,
        1_048_575,
        1_048_576,
        16_777_214,
        *[300_000 + i * 97 for i in range(8191)],
    ]
    assert len(ordinals) == 8198
    for ord_val in ordinals:
        tbl.insert(ord_val)
    # Publish resident subset using slots up to 65,534 (> old 16,382 limit).
    resident = {ord_val: (i * 7) % 65_534 for i, ord_val in enumerate(ordinals) if i % 2 == 0}
    for ord_val, slot in resident.items():
        assert tbl.publish(ord_val, slot) is True
    assert tbl.publish(9_999_999, 7) is False  # unkeyed ordinal rejected
    for ord_val in ordinals:
        expected = resident.get(ord_val, -1)
        assert tbl.lookup(ord_val) == expected

    # SM107 opt-in SMEM ceiling = 227 KiB (232,448 B).
    sm107_limit = 227 * 1024
    # ML4 DSpark K=3 (entries=12320, W=8192, maxInFlight=6, numChunks=1): MUST fit <= 227 KiB!
    ml4_smem = _sparse_resolve_smem_bytes(
        entries=12_320, width=8_192, max_in_flight=6, multi_chunk=False
    )
    assert ml4_smem == 210_128  # 205.20 KiB (down from 484,704 B / 473.34 KiB!)
    assert ml4_smem <= sm107_limit - 20 * 1024  # > 20 KiB safety margin below 227 KiB

    # Even gpu_cache_factor=2.0 (entries=16384, W=8192, maxInFlight=6, numChunks=1) fits <= 227 KiB.
    f2_smem = _sparse_resolve_smem_bytes(
        entries=16_384, width=8_192, max_in_flight=6, multi_chunk=False
    )
    assert f2_smem == 230_448
    assert f2_smem <= sm107_limit

    # Standard 1-token decode stays tiny.
    assert _sparse_resolve_smem_bytes(4096, 2048, 1, multi_chunk=False) < 64 * 1024

    # Multi-chunk configs at W=8192 exceed 227 KiB and cleanly fall back to resolveScratch.
    mc_smem = _sparse_resolve_smem_bytes(
        entries=12_320, width=8_192, max_in_flight=6, multi_chunk=True
    )
    assert mc_smem == 288_064 > sm107_limit

    # Linear O(Q * K) mergeVerifySelectionsKernel SMEM for W=8192 is 128 KiB <= 227 KiB.
    merge_table = _QueryTableSplitSim.table_size_for(8192)
    assert merge_table == 16384
    merge_smem = _align_up_16(4 * merge_table) + _align_up_16(4 * merge_table)
    assert merge_smem == 131_072 <= sm107_limit


@pytest.mark.cpu_only
def test_merge_verify_selections_and_remap_k3_1m() -> None:
    """Gap 2: Verify DSpark K=3 [B, 4, K] union, remap, and in-flight slot resolution at 1M."""
    batch, q_len, topk = 2, 4, 32
    width = q_len * topk
    # Req 0 near 1M tokens (history=1,000,000; 4 in-flight verify tokens 1,000,000..1,000,003).
    # Req 1 short sequence (history=120; 4 in-flight verify tokens 120..123).
    history_lengths = torch.tensor([1_000_000, 120], dtype=torch.int32)
    seq_lens = history_lengths + q_len
    topk_indices = torch.full((batch, q_len, topk), -1, dtype=torch.int32)

    # Req 0: heavy overlap across 4 verify tokens + high ordinals + in-flight tokens + padding.
    shared_hist_0 = [0, 500_000, 999_990, 999_999]
    for q in range(q_len):
        row = shared_hist_0 + [900_000 + q * 10 + j for j in range(6)] + [1_000_000 + q]
        topk_indices[0, q, : len(row)] = torch.tensor(row, dtype=torch.int32)
    # Inject an out-of-range ordinal (>= seq_len) and an intra-row duplicate.
    topk_indices[0, 2, 15] = 1_000_004  # out of range
    topk_indices[0, 1, 16] = 500_000  # duplicate of q=0

    # Req 1: mix of history and causal in-flight tokens.
    for q in range(q_len):
        row = [10, 20, 119] + [120 + u for u in range(q + 1)]
        topk_indices[1, q, : len(row)] = torch.tensor(row, dtype=torch.int32)

    selected = torch.full((batch, width), -1, dtype=torch.int32)
    units = torch.zeros((batch,), dtype=torch.int32)
    remap = torch.full((batch, q_len, topk), -1, dtype=torch.int32)
    merge_verify_selections(topk_indices, seq_lens, selected, units, remap, unit_tokens=1)

    assert units.tolist() == [1_000_004, 124]
    for b in range(batch):
        sel_vals = [int(v) for v in selected[b].tolist() if v >= 0]
        # Every valid ordinal appears exactly once in selected[b].
        assert len(sel_vals) == len(set(sel_vals))
        for q in range(q_len):
            for k in range(topk):
                orig = int(topk_indices[b, q, k].item())
                ridx = int(remap[b, q, k].item())
                if orig < 0 or orig >= int(units[b].item()):
                    assert ridx == -1
                else:
                    assert 0 <= ridx < width
                    assert int(selected[b, ridx].item()) == orig

    # Remap through fetched_slots (history) and in_flight_slots (4 verify tokens).
    # Reverse Batch row order (req 0 -> row 1, req 1 -> row 0) to verify indirection.
    batch_rows = torch.tensor([1, 0], dtype=torch.int32)
    hist_by_row = torch.tensor([120, 1_000_000], dtype=torch.int32)
    fetched_slots = torch.arange(2 * width, dtype=torch.int32).view(2, width) + 100
    in_flight_slots = torch.tensor(
        [[12_288, 12_289, 12_290, 12_291], [16_300, 16_301, 16_302, 16_303]],
        dtype=torch.int32,
    )
    out_slots = torch.full((batch * q_len, topk), -99, dtype=torch.int32)
    remap_verify_slots(
        fetched_slots,
        in_flight_slots,
        batch_rows,
        hist_by_row,
        topk_indices,
        remap,
        out_slots,
        unit_tokens=1,
    )

    for b in range(batch):
        row = int(batch_rows[b].item())
        h_u = int(hist_by_row[row].item())
        for q in range(q_len):
            for k in range(topk):
                orig = int(topk_indices[b, q, k].item())
                ridx = int(remap[b, q, k].item())
                got = int(out_slots[b * q_len + q, k].item())
                if orig < 0 or ridx < 0:
                    assert got == -1
                elif orig >= h_u:
                    assert got == int(in_flight_slots[row, orig - h_u].item())
                else:
                    assert got == int(fetched_slots[row, ridx].item())


@pytest.mark.cpu_only
def test_dspark_k3_accepted_only_flush_and_cell_sizing() -> None:
    """Gap 2: Only accepted verify tokens flush to host DRAM; rejected drafts rewind cleanly."""

    class _FakeCache:
        def __init__(self, history: int, capacity: int) -> None:
            self.history_length = history
            self.capacity = capacity
            self.is_active = True
            self.resize_calls: list[tuple[int, int]] = []

        def resize(self, new_cap: int, new_hist: int) -> bool:
            self.resize_calls.append((new_cap, new_hist))
            self.capacity = new_cap
            self.history_length = new_hist
            return True

    class _FakeBatch:
        def __init__(self, max_batch_size: int) -> None:
            self.max_batch_size = max_batch_size
            self.flushed_histories: list[list[int]] = []

        def wait_published(self) -> None:
            return

        def flush_sparse_units(self, histories: list[int]) -> None:
            self.flushed_histories.append(list(histories))

    class _Harness(SparseOffloadCacheMixin):
        def __init__(self) -> None:
            self._init_sparse_offload(enabled=True, topk=2048, max_input_tokens=4)
            self.kv_cache_map = {
                101: _FakeCache(history=500, capacity=504),  # 4 verify tokens reserved; 2 accepted
                102: _FakeCache(history=900, capacity=904),  # 4 verify tokens reserved; 4 accepted
                103: _FakeCache(history=300, capacity=304),  # 4 verify tokens reserved; 1 accepted
            }
            self._sparse_batch = _FakeBatch(max_batch_size=4)
            self._sparse_batch_members = {
                101: SimpleNamespace(row=0, cache=self.kv_cache_map[101]),
                102: SimpleNamespace(row=2, cache=self.kv_cache_map[102]),
                103: SimpleNamespace(row=1, cache=self.kv_cache_map[103]),
            }
            self._allocated_draft_lens = {101: 3, 102: 3, 103: 3}
            self._inflight_draft_lens = {101: [3], 102: [3], 103: [3]}

    h = _Harness()
    flushed = h.flush_accepted_sparse_units({101: 2, 102: 4, 103: 1})
    assert flushed == {101: (500, 502), 102: (900, 904), 103: (300, 301)}
    # Batch received exact per-row accepted histories (row 3 empty -> 0).
    assert h._sparse_batch.flushed_histories == [[502, 301, 904, 0]]
    # Rejected draft tokens were rewound (capacity == history_length).
    assert h.kv_cache_map[101].resize_calls == [(502, 502)]
    assert h.kv_cache_map[102].resize_calls == [(904, 904)]
    assert h.kv_cache_map[103].resize_calls == [(301, 301)]

    # Arena cell sizing for DSpark K=3 (W=8192, factor=1.5 -> 12288 + 4 in-flight -> 12320 <= 16384).
    cells = sparse_cache_cells(
        cache_factor=1.5, num_selected_units=8192, units_per_cell=32, max_in_flight_units=4
    )
    assert 12_288 < cells * 32 <= 16_384
    assert SparseOffloadState.device_bytes(
        max_batch_size=32, topk=8192, buffer_counts=[1], nvfp4_head_dim=None, max_in_flight_units=4
    ) > SparseOffloadState.device_bytes(
        max_batch_size=32, topk=8192, buffer_counts=[1], nvfp4_head_dim=None, max_in_flight_units=1
    )


@pytest.mark.cpu_only
def test_ml4_selective_30_33_and_25_38_offload_protects_layer35() -> None:
    """Gap 3: Verify ML4 partial-layer split keeps Layer 35 + its 9 KV sharers on GPU."""
    sources = _ml4_72layer_sources()
    assert DEFAULT_ML4_HOST_OFFLOAD_LAYERS == 33

    # Option A: 30 GPU / 33 Host (default).
    gpu_a, host_a, shared_a = select_ml4_offload_layers(sources, num_host_layers=33)
    assert shared_a == [35]
    assert len(gpu_a) == 30 and len(host_a) == 33
    assert set(gpu_a).isdisjoint(set(host_a))
    assert 35 in gpu_a and 35 not in host_a
    # None of Layer 35's 9 sharers (36..44) are in either owner list.
    assert all(s not in host_a and s not in gpu_a for s in range(36, 45))
    # Lossless fp8_ds_mla bytes/tok compression: 47,136 -> 25,488 B/tok (~1.85x raw).
    full_bpt = 63 * TOKEN_BYTES + 44 * 132
    opt_a_gpu_bpt = len(gpu_a) * TOKEN_BYTES + 44 * 132
    assert full_bpt == 47_136
    assert opt_a_gpu_bpt == 25_488
    assert full_bpt / opt_a_gpu_bpt == pytest.approx(1.8493, rel=1e-3)

    # Option B: 25 GPU / 38 Host (~2.12x raw -> ~2.18x effective with f=0.96).
    gpu_b, host_b, shared_b = select_ml4_offload_layers(sources, num_host_layers=38)
    assert shared_b == [35]
    assert len(gpu_b) == 25 and len(host_b) == 38
    assert 35 in gpu_b and 35 not in host_b

    # Reject attempting to offload shared KV source Layer 35 or any sharer layer.
    with pytest.raises(ValueError, match="shared KV source"):
        select_ml4_offload_layers(sources, explicit_layer_ids=[35, 50])
    with pytest.raises(ValueError, match="not a KV owner"):
        select_ml4_offload_layers(sources, explicit_layer_ids=[36, 50])


@pytest.mark.cpu_only
def test_coordinated_gen_dram_remote_donor_and_ctx_4tier_coexistence(tmp_path) -> None:
    """Gap 4: Verify GEN sparse offload + 16 GiB host + RemoteMemDonor & CTX 4-tier budgets."""
    vr200_limits = HostMemoryLimits(
        local_ranks=4,
        mem_available=1385 * _GIB,
        memlock_limit=1385 * _GIB,
    )
    mapping = Mapping(world_size=1, rank=0)
    dspark_spec = SimpleNamespace(
        spec_dec_mode=SimpleNamespace(is_dspark=lambda: True),
        max_draft_len=3,
    )
    other_spec = SimpleNamespace(
        spec_dec_mode=SimpleNamespace(is_dspark=lambda: False),
        max_draft_len=3,
    )

    with patch(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.get_host_memory_limits",
        return_value=vr200_limits,
    ):
        # 3P1D Option A (30/33): 134 GiB/r sparse + 16 GiB/r host + 140 GiB/r donor = 290 GiB/r <= 346.25 GiB/r.
        offload_a = SparseKvCacheOffloadConfig(gpu_cache_factor=1.5, host_history_size=134 * _GIB)
        gen_kv_a = KvCacheConfig(
            use_kv_cache_manager_v2=True,
            host_cache_size=16 * _GIB,
            remote_cache_config=RemoteCacheConfig(
                directory=str(tmp_path),
                transport=RemoteFabricTransportConfig(kind="fabric"),
                donor=RemoteDonorConfig(size=140 * _GIB),
            ),
        )
        KVCacheManagerV2._check_sparse_kv_offload_config(
            offload_a, gen_kv_a, mapping, spec_config=dspark_spec
        )

        # 3P1D Option B (25/38): 176 GiB/r sparse + 16 GiB/r host + 98 GiB/r donor = 290 GiB/r <= 346.25 GiB/r.
        offload_b = SparseKvCacheOffloadConfig(gpu_cache_factor=1.5, host_history_size=176 * _GIB)
        gen_kv_b = KvCacheConfig(
            use_kv_cache_manager_v2=True,
            host_cache_size=16 * _GIB,
            remote_cache_config=RemoteCacheConfig(
                directory=str(tmp_path),
                transport=RemoteFabricTransportConfig(kind="fabric"),
                donor=RemoteDonorConfig(size=98 * _GIB),
            ),
        )
        KVCacheManagerV2._check_sparse_kv_offload_config(
            offload_b, gen_kv_b, mapping, spec_config=dspark_spec
        )

        # Oversubscribed rank (180 + 16 + 160 = 356 GiB/r > 346.25 GiB/r) must fail fast!
        gen_kv_oom = KvCacheConfig(
            use_kv_cache_manager_v2=True,
            host_cache_size=16 * _GIB,
            remote_cache_config=RemoteCacheConfig(
                directory=str(tmp_path),
                transport=RemoteFabricTransportConfig(kind="fabric"),
                donor=RemoteDonorConfig(size=160 * _GIB),
            ),
        )
        with pytest.raises(ValueError, match="exceeds this rank's"):
            KVCacheManagerV2._check_sparse_kv_offload_config(
                SparseKvCacheOffloadConfig(host_history_size=180 * _GIB),
                gen_kv_oom,
                mapping,
                spec_config=dspark_spec,
            )

        # Non-DSpark speculative decoding remains rejected.
        with pytest.raises(ValueError, match="only with DSpark"):
            KVCacheManagerV2._check_sparse_kv_offload_config(
                offload_a, gen_kv_a, mapping, spec_config=other_spec
            )

    # CTX 4-tier config (GPU -> Host -> Remote -> Disk) accepted simultaneously!
    ctx_4tier = KvCacheConfig(
        use_kv_cache_manager_v2=True,
        dtype="fp8_ds_mla",
        host_cache_size=600 * _GIB,
        disk_cache_size=2048 * _GIB,
        disk_cache_path=str(tmp_path),
        remote_cache_config=RemoteCacheConfig(
            directory=str(tmp_path),
            transport=RemoteFabricTransportConfig(kind="fabric"),
            level=RemoteLevelConfig(
                size=140 * _GIB,
                expected=RemoteExpectedDonorsConfig(num_donors=8, claim_size=8 * 140 * _GIB),
            ),
        ),
    )
    assert ctx_4tier.disk_cache_size == 2048 * _GIB
    assert ctx_4tier.remote_cache_config.level.size == 140 * _GIB


@pytest.mark.cpu_only
def test_prepare_sparse_write_indices_passes_2d_contiguous_view_for_3d_out() -> None:
    """Verify 3D [B, F, max_in_flight] write_indices aliases as 2D [B, F] for C++ nanobind."""
    recorded: dict[str, object] = {}

    class _FakeBatch:
        def sparse_out_slots(self, buffers: list[object]) -> list[int]:
            return list(range(len(buffers)))

        def prepare_sparse_write_indices(
            self,
            *,
            buffers: tuple[object, ...],
            out: torch.Tensor,
            stream: int,
        ) -> None:
            recorded["buffers"] = buffers
            recorded["shape"] = tuple(out.shape)
            recorded["ndim"] = out.ndim
            recorded["is_contiguous"] = out.is_contiguous()
            recorded["data_ptr"] = out.data_ptr()
            recorded["stream"] = stream

    class _DummyCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            return None

    class _Harness(SparseOffloadCacheMixin):
        def __init__(self) -> None:
            self._init_sparse_offload(enabled=True, topk=2048, max_input_tokens=6)

    out_3d = torch.full((32, 1, 6), -1, dtype=torch.int32)
    state = SimpleNamespace(
        prepared=True,
        batch=_FakeBatch(),
        layers={3: SimpleNamespace(buffer_ids=("buf0",))},
        write_indices={1: out_3d},
        out_slots={},
        write_layer=None,
    )
    h = _Harness()
    with (
        patch("torch.cuda.device", return_value=_DummyCtx()),
        patch("torch.cuda.current_stream", return_value=SimpleNamespace(cuda_stream=1234)),
    ):
        ret = h.prepare_sparse_write_indices(state, 3)

    assert ret is out_3d
    assert recorded["ndim"] == 2
    assert recorded["shape"] == (32, 1)
    assert recorded["is_contiguous"] is True
    assert recorded["data_ptr"] == out_3d.data_ptr()
    assert recorded["stream"] == 1234


@pytest.mark.cpu_only
def test_sparse_batch_accepts_spec_decode_padding_dummy_ids() -> None:
    """CUDA-graph padding dummies for spec decode use CUDA_GRAPH_DUMMY_REQUEST_ID - draft_len."""
    from tensorrt_llm._torch.attention.backends.sparse.offload import (
        _is_cuda_graph_dummy_request_id,
    )
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
        _CUDA_GRAPH_DUMMY_RESERVED_WINDOW,
        CUDA_GRAPH_DUMMY_REQUEST_ID,
    )

    assert _is_cuda_graph_dummy_request_id(CUDA_GRAPH_DUMMY_REQUEST_ID)
    assert _is_cuda_graph_dummy_request_id(CUDA_GRAPH_DUMMY_REQUEST_ID - 3)
    assert _is_cuda_graph_dummy_request_id(CUDA_GRAPH_DUMMY_REQUEST_ID - 7)
    assert not _is_cuda_graph_dummy_request_id(
        CUDA_GRAPH_DUMMY_REQUEST_ID - _CUDA_GRAPH_DUMMY_RESERVED_WINDOW
    )
    assert not _is_cuda_graph_dummy_request_id(0)
    assert not _is_cuda_graph_dummy_request_id(12345)


@pytest.mark.cpu_only
def test_try_allocate_generation_resumed_sparse_cache_stays_within_inflight_bound() -> None:
    """Resuming a suspended sparse cache with capacity > history must not double-grow capacity."""

    class _FakeCache:
        def __init__(self, history: int, capacity: int, *, active: bool) -> None:
            self.history_length = history
            self.capacity = capacity
            self.is_active = active
            self.resumed = 0
            self.resize_calls: list[int] = []

        def resume(self, stream: int) -> bool:
            self.resumed += 1
            self.is_active = True
            return True

        def resize(self, new_cap: int) -> bool:
            if new_cap - self.history_length > 6:
                raise RuntimeError(
                    "capacity - history_length exceeds what the sparse cache can hold"
                )
            self.resize_calls.append(new_cap)
            self.capacity = new_cap
            return True

    class _Base:
        def try_allocate_generation(self, req: object) -> bool:
            raise AssertionError(
                "super().try_allocate_generation must not double-grow reserved cache"
            )

    class _Harness(SparseOffloadCacheMixin, _Base):
        def __init__(self, cache: _FakeCache, draft_slots: int) -> None:
            self._init_sparse_offload(enabled=True, topk=2048, max_input_tokens=6)
            self._stream = SimpleNamespace(cuda_stream=42)
            self.kv_cache_map = {7: cache}
            self._retained_generation_allocations: dict[int, int] = {}
            self._allocated_draft_lens: dict[int, int] = {}
            self._inflight_draft_lens: dict[int, list[int]] = {}
            self._draft_slots = draft_slots
            self.restored: list[int] = []

        def _restore_page_index_bufs(self, req_id: int, cache: object) -> None:
            self.restored.append(req_id)

        def _generation_draft_slots(self, req: object) -> int:
            return self._draft_slots

        def _ensure_generation_beam_width(self, req: object, cache: object) -> bool:
            return True

        def _fill_fresh_kv_pages(self, req_id: int) -> None:
            return None

        def _log_window_crossing(self, *args: object) -> None:
            return None

    req = SimpleNamespace(py_request_id=7)

    # Case 1: suspended with capacity = H + 4 (already enough for 1 + draft_slots=3).
    c1 = _FakeCache(history=1000, capacity=1004, active=False)
    h1 = _Harness(c1, draft_slots=3)
    assert h1.try_allocate_generation(req) is True
    assert c1.is_active is True
    assert c1.resumed == 1
    assert h1.restored == [7]
    assert c1.capacity == 1004
    assert c1.resize_calls == []

    # Case 2: suspended with capacity = H + 2 (disagg gen-init extra headroom); top up to H + 4, not H + 6.
    c2 = _FakeCache(history=1000, capacity=1002, active=False)
    h2 = _Harness(c2, draft_slots=3)
    assert h2.try_allocate_generation(req) is True
    assert c2.is_active is True
    assert c2.capacity == 1004
    assert c2.resize_calls == [1004]


def _ml4_real_routing_topology() -> tuple[list[int], list[str]]:
    """Exact 72-layer Mistral Large 4 routing.py topology."""
    sources = [35 if i > 35 and i % 4 == 3 else i for i in range(72)]
    index_sharing = ["full" if i < 17 or i % 4 in (0, 3) else "shared" for i in range(72)]
    return sources, index_sharing


@pytest.mark.cpu_only
def test_linear_smem_hash_merge_bit_exact_and_gather_offset_helpers() -> None:
    """P0 #1: Verify O(Q*K) SMEM hash merge algorithm is bit-exact with reference, plus gather/offset helpers."""
    import random

    def sim_merge_verify_cuda(
        topk: torch.Tensor,
        lengths: torch.Tensor,
        selected: torch.Tensor,
        units: torch.Tensor,
        remap: torch.Tensor,
        *,
        unit_tokens: int,
        reverse_thread_order: bool = False,
    ) -> None:
        """Exact bit-model of mergeVerifySelectionsKernel (SMEM Fibonacci hash + atomicMin)."""
        batch, q_len, k_width = topk.shape
        width = q_len * k_width
        table_size = _QueryTableSplitSim.table_size_for(width)
        mask = table_size - 1
        empty = 0xFFFFFFFF
        order = list(range(width - 1, -1, -1)) if reverse_thread_order else list(range(width))

        for req in range(batch):
            seq_len = int(lengths[req].item())
            max_u = (seq_len + unit_tokens - 1) // unit_tokens if seq_len > 0 else 0
            units[req] = max_u
            key = [empty] * table_size
            min_pos = [empty] * table_size

            # Pass 1: concurrent insert + atomicMin (simulated in arbitrary thread order).
            for pos in order:
                q, k = divmod(pos, k_width)
                val = int(topk[req, q, k].item())
                if val < 0 or val >= max_u:
                    continue
                slot = _QueryTableSplitSim.slot_of(val, mask)
                while key[slot] != empty and key[slot] != val:
                    slot = (slot + 1) & mask
                key[slot] = val
                if pos < min_pos[slot]:
                    min_pos[slot] = pos

            # Pass 2: emit selected & remap.
            for pos in range(width):
                q, k = divmod(pos, k_width)
                val = int(topk[req, q, k].item())
                if val < 0 or val >= max_u:
                    selected[req, pos] = -1
                    remap[req, q, k] = -1
                    continue
                slot = _QueryTableSplitSim.slot_of(val, mask)
                while key[slot] != val:
                    slot = (slot + 1) & mask
                first_pos = min_pos[slot]
                selected[req, pos] = val if pos == first_pos else -1
                remap[req, q, k] = first_pos

    rng = random.Random(20261207)
    batch, q_len, topk_w = 3, 4, 256
    width = q_len * topk_w
    seq_lens = torch.tensor([1_048_576, 512, 0], dtype=torch.int32)
    topk = torch.full((batch, q_len, topk_w), -1, dtype=torch.int32)
    # Req 0: 1M context with heavy overlap across verify queries + intra-row duplicates + OOB + padding.
    shared_pool = [rng.randint(0, 1_048_575) for _ in range(180)]
    for q in range(q_len):
        vals = list(shared_pool) + [rng.randint(0, 1_048_575) for _ in range(60)]
        vals[10] = shared_pool[0]  # intra-row duplicate
        vals[20] = 1_048_576  # out-of-range
        vals[30] = -1  # negative padding
        topk[0, q, : len(vals)] = torch.tensor(vals, dtype=torch.int32)
    # Req 1: short sequence with collisions modulo 16384.
    for q in range(q_len):
        vals = [((i * 17 + q * 3) % 520) for i in range(topk_w)]
        topk[1, q] = torch.tensor(vals, dtype=torch.int32)
    # Req 2: seq_len == 0 (all invalid).
    topk[2].fill_(0)

    # Test non-contiguous selected view (stride(0) > width, matching modeling.py q_len < verify_tokens).
    ref_sel_backing = torch.full((batch, width + 128), -7, dtype=torch.int32)
    sim_sel_backing = torch.full((batch, width + 128), -7, dtype=torch.int32)
    ref_sel = ref_sel_backing[:, :width]
    sim_sel = sim_sel_backing[:, :width]
    ref_units = torch.zeros(batch, dtype=torch.int32)
    sim_units = torch.zeros(batch, dtype=torch.int32)
    ref_remap = torch.zeros((batch, q_len, topk_w), dtype=torch.int32)
    sim_remap = torch.zeros((batch, q_len, topk_w), dtype=torch.int32)

    merge_verify_selections(topk, seq_lens, ref_sel, ref_units, ref_remap, unit_tokens=1)
    # Run simulator in REVERSE thread order to prove atomicMin determinism!
    sim_merge_verify_cuda(
        topk, seq_lens, sim_sel, sim_units, sim_remap, unit_tokens=1, reverse_thread_order=True
    )

    assert torch.equal(sim_units, ref_units)
    assert torch.equal(sim_sel, ref_sel)
    assert torch.equal(sim_remap, ref_remap)
    # Trailing slice outside width untouched.
    assert torch.equal(sim_sel_backing[:, width:], ref_sel_backing[:, width:])

    # Verify gather_sparse_write_slots matches the original 6-op PyTorch sequence bit-for-bit.
    in_flight = torch.arange(100, 100 + 6 * 6, dtype=torch.int32).view(6, 6)
    batch_rows = torch.tensor([4, -1, 0, 2], dtype=torch.int32)
    num_seqs = 4
    out_fast = torch.full((num_seqs * q_len,), -99, dtype=torch.int32)
    gather_sparse_write_slots(in_flight, batch_rows, out_fast, q_len=q_len)
    b_rows = batch_rows[:num_seqs].clamp_min(0).long()
    live_mask = batch_rows[:num_seqs] >= 0
    expected = torch.where(live_mask[:, None], in_flight.index_select(0, b_rows)[:, :q_len], -1)
    assert torch.equal(out_fast, expected.reshape(-1))

    # Verify offset_sparse_slots_inplace preserves -1 and shifts all >= 0 entries by exact delta.
    slots = torch.tensor([[-1, 0, 12319, -1], [500, -1, 1000, 12319]], dtype=torch.int32)
    offset_sparse_slots_inplace(slots, 12320)
    assert slots.tolist() == [[-1, 12320, 24639, -1], [12820, -1, 13320, 24639]]


@pytest.mark.cpu_only
def test_group_owner_offload_plan_and_no_cross_layer_aliasing() -> None:
    """P0 #1 + #3: Verify 12x owner / 21x follower plan, zero arena aliasing, and safety fallbacks."""
    from tensorrt_llm._torch.attention.backends.sparse.offload import (
        build_offload_layer_plan as _build_offload_layer_plan,
    )

    sources, index_sharing = _ml4_real_routing_topology()
    _, host_layers, _ = select_ml4_offload_layers(sources, num_host_layers=33)
    groups, split_leaders = ml4_offload_selection_groups(host_layers, index_sharing)
    assert len(groups) == 12
    assert split_leaders == [28]

    entries_per_sel = 12_320
    num_leases = 32
    cells_per_buf = entries_per_sel // 32
    cells_per_lease = len(host_layers) * cells_per_buf
    pool_base = 0x7F00_0000_0000
    owner_by_layer = {
        m: (owner if len(members) > 1 else None) for owner, members in groups for m in members
    }
    descriptors = {
        layer: SparseOffloadLayerDescriptor(
            buffer_ids=(f"L{layer}_KEY",),
            arena_base_addresses=(pool_base,),
            arena_row_counts=(num_leases * len(host_layers) * entries_per_sel,),
            data_buffer_index=0,
            scale_buffer_index=None,
            group_id=0,
            unit_tokens=1,
            selection_owner=owner_by_layer[layer],
            arena_slot_offset=pos * entries_per_sel,
            include_partial_units=False,
        )
        for pos, layer in enumerate(host_layers)
    }

    plan, max_group_size = _build_offload_layer_plan(descriptors)
    assert max_group_size == 3
    owners = sorted(layer for layer, p in plan.items() if p.is_group_owner)
    followers = sorted(layer for layer, p in plan.items() if not p.is_group_owner)
    assert owners == [29, 31, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68]
    assert len(owners) == 12
    assert len(followers) == 21
    assert plan[29].prefetch_followers == (30,)
    assert plan[31].prefetch_followers == ()
    assert plan[32].prefetch_followers == (33, 34)
    assert plan[68].prefetch_followers == (69, 70)

    # Prove exact arena-index parity with C++ sparseOutIndexKernel and ZERO cross-layer aliasing.
    pos_of = {layer: pos for pos, layer in enumerate(host_layers)}

    def cpp_out_index(lease: int, pos: int, slot: int) -> int:
        cell = lease * cells_per_lease + pos * cells_per_buf + slot // 32
        return cell * 32 + (slot % 32)

    seen_rows: set[int] = set()
    for lease in (0, 1, 15, 31):
        for slot in (0, 1, 31, 32, 8191, 12_319):
            for owner, members in groups:
                owner_row = cpp_out_index(lease, pos_of[owner], slot)
                running_row = owner_row
                assert owner_row not in seen_rows
                seen_rows.add(owner_row)
                for m in members[1:]:
                    p = plan[m]
                    assert not p.is_group_owner and p.can_shift_indices
                    running_row += p.offset_from_prev
                    expected_row = cpp_out_index(lease, pos_of[m], slot)
                    assert owner_row + p.offset_from_owner == expected_row
                    assert running_row == expected_row
                    assert expected_row not in seen_rows
                    seen_rows.add(expected_row)

    # Safety fallback: mismatched base address or include_partial_units disables index shifting.
    bad_desc = dict(descriptors)
    bad_desc[33] = SparseOffloadLayerDescriptor(
        buffer_ids=("L33_KEY",),
        arena_base_addresses=(pool_base + 0x1000,),
        arena_row_counts=(num_leases * len(host_layers) * entries_per_sel,),
        data_buffer_index=0,
        scale_buffer_index=None,
        group_id=0,
        unit_tokens=1,
        selection_owner=32,
        arena_slot_offset=pos_of[33] * entries_per_sel,
        include_partial_units=False,
    )
    bad_plan, _ = _build_offload_layer_plan(bad_desc)
    assert bad_plan[33].can_shift_indices is False
    assert 33 not in bad_plan[32].prefetch_followers
    assert bad_plan[32].prefetch_followers == (34,)
    assert bad_plan[34].offset_from_prev == (pos_of[34] - pos_of[32]) * entries_per_sel


@pytest.mark.cpu_only
def test_shallow_layer_sweep_0_12_18_24_30_33_group_alignment() -> None:
    """Sweep readiness: 0/12/18/24/30/33 offload protects Layer 35 and aligns cleanly to 3-layer groups."""
    sources, index_sharing = _ml4_real_routing_topology()
    sharers = {39, 43, 47, 51, 55, 59, 63, 67, 71}

    expected_specs = [
        # (num_host, expected_gpu, expected_groups, expected_followers, expected_splits)
        (0, 63, 0, 0, 0),
        (12, 51, 4, 8, 0),
        (18, 45, 6, 12, 0),
        (24, 39, 8, 16, 0),
        (30, 33, 10, 20, 0),
        (33, 30, 12, 21, 1),
    ]
    for num_host, exp_gpu, exp_groups, exp_followers, exp_splits in expected_specs:
        gpu_layers, host_layers, shared = select_ml4_offload_layers(
            sources, num_host_layers=num_host
        )
        assert shared == [35]
        assert len(gpu_layers) == exp_gpu
        assert len(host_layers) == num_host
        assert 35 in gpu_layers and 35 not in host_layers
        assert sharers.isdisjoint(set(host_layers))
        assert sharers.isdisjoint(set(gpu_layers))

        groups, splits = ml4_offload_selection_groups(host_layers, index_sharing)
        assert len(groups) == exp_groups
        assert sum(len(m) - 1 for _, m in groups) == exp_followers
        assert len(splits) == exp_splits
        if num_host in (12, 18, 24, 30):
            # Every group is a complete 3-layer shared-indexer group starting on a full indexer layer.
            assert all(len(m) == 3 and index_sharing[owner] == "full" for owner, m in groups)


@pytest.mark.cpu_only
def test_sparse_offload_peek_hit_miss_telemetry(monkeypatch) -> None:
    """P0 #3: Verify periodic non-stalling peek_hit_miss_counter telemetry & C2C GB/step math."""

    class _FakeBatch:
        def __init__(self) -> None:
            self.hits = 0
            self.misses = 0
            self.peek_calls = 0

        def peek_hit_miss_counter(self) -> tuple[int, int]:
            self.peek_calls += 1
            return (self.hits, self.misses)

    class _Harness(SparseOffloadCacheMixin):
        def __init__(self, batch: _FakeBatch) -> None:
            self._init_sparse_offload(enabled=True, topk=2048, max_input_tokens=6)
            self._sparse_batch = batch
            self.mapping = SimpleNamespace(rank=0)

        def _sparse_offload_stats_unit_bytes(self) -> int:
            return TOKEN_BYTES  # 656 B

        def _sparse_offload_layers_per_selection(self) -> float:
            return 3.0  # e.g. 12/18/24/30-layer 3-layer groups

    monkeypatch.setenv("TRTLLM_SPARSE_OFFLOAD_STATS_INTERVAL_S", "2.0")
    fake_time = [100.0]
    monkeypatch.setattr(
        "tensorrt_llm._torch.attention.backends.sparse.offload.time.monotonic",
        lambda: fake_time[0],
    )
    batch = _FakeBatch()
    h = _Harness(batch)

    # Steps before interval elapses must NOT call peek_hit_miss_counter (zero per-step overhead).
    batch.hits, batch.misses = 60_000, 40_000
    fake_time[0] = 100.5
    h._record_sparse_offload_step(16)
    fake_time[0] = 101.0
    h._record_sparse_offload_step(16)
    assert batch.peek_calls == 0

    # Once elapsed >= 2.0s, one peek runs and computes exact hit rate & C2C bytes/step.
    batch.hits, batch.misses = 150_000, 50_000
    fake_time[0] = 102.0
    h._record_sparse_offload_step(28)
    assert batch.peek_calls == 1
    snap = h.get_sparse_offload_stats()
    assert snap["window_steps"] == 3
    assert snap["avg_active_reqs"] == pytest.approx(20.0)
    assert snap["hit_rate"] == pytest.approx(0.75)
    assert snap["cumulative_hit_rate"] == pytest.approx(0.75)
    assert snap["misses_per_step"] == pytest.approx(50_000 / 3.0)
    # 50,000 misses * 3 layers/sel * 656 B = 98,400,000 B across 3 steps -> 0.0328 GB/step, 0.0492 GB/s
    assert snap["est_c2c_gb_per_step"] == pytest.approx(98_400_000 / (3 * 1e9))
    assert snap["est_c2c_gb_per_s"] == pytest.approx(98_400_000 / (2.0 * 1e9))

    # Next window reports clean deltas (not double-counted).
    batch.hits, batch.misses = 230_000, 70_000  # +80k hits, +20k misses -> 80% window hit rate
    fake_time[0] = 104.0
    h._record_sparse_offload_step(10)
    snap2 = h.get_sparse_offload_stats()
    assert snap2["window_hits"] == 80_000
    assert snap2["window_misses"] == 20_000
    assert snap2["hit_rate"] == pytest.approx(0.80)
    assert snap2["cumulative_hit_rate"] == pytest.approx(230_000 / 300_000)
