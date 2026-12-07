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
    SparseOffloadState,
)
from tensorrt_llm._torch.attention.backends.sparse.offload_kernels import (
    merge_verify_selections,
    remap_verify_slots,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    DEFAULT_ML4_HOST_OFFLOAD_LAYERS,
    TOKEN_BYTES,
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


class _QueryTable64Sim:
    """Bit-exact Python model of the 64-bit QueryTable in sparseCacheKernels.cu."""

    SLOT_BITS = 16
    SLOT_MASK = (1 << SLOT_BITS) - 1
    EMPTY = (1 << 64) - 1
    MAX_ORDINAL = (1 << 24) - 2
    MAX_SLOT = (1 << SLOT_BITS) - 2

    def __init__(self, table_size: int) -> None:
        assert table_size > 0 and (table_size & (table_size - 1)) == 0
        self.mask = table_size - 1
        self.words = [self.EMPTY] * table_size

    @staticmethod
    def slot_of(key: int, mask: int) -> int:
        return ((key * 0x9E3779B1) & 0xFFFFFFFF) & mask

    def find(self, ordinal: int) -> tuple[int, int]:
        pos = self.slot_of(ordinal, self.mask)
        cur = self.words[pos]
        while cur != self.EMPTY and (cur >> self.SLOT_BITS) != ordinal:
            pos = (pos + 1) & self.mask
            cur = self.words[pos]
        return cur, pos

    def insert(self, ordinal: int) -> None:
        assert 0 <= ordinal <= self.MAX_ORDINAL
        want = (ordinal << self.SLOT_BITS) | self.SLOT_MASK
        pos = self.slot_of(ordinal, self.mask)
        while True:
            cur = self.words[pos]
            if cur == self.EMPTY:
                self.words[pos] = want
                return
            if (cur >> self.SLOT_BITS) == ordinal:
                return
            pos = (pos + 1) & self.mask

    def publish(self, ordinal: int, slot: int) -> bool:
        assert 0 <= slot <= self.MAX_SLOT
        cur, pos = self.find(ordinal)
        if cur == self.EMPTY:
            return False
        self.words[pos] = (ordinal << self.SLOT_BITS) | slot
        return True

    def lookup(self, ordinal: int) -> int:
        cur, _ = self.find(ordinal)
        if cur == self.EMPTY:
            return -1
        slot = cur & self.SLOT_MASK
        return -1 if slot == self.SLOT_MASK else slot


@pytest.mark.cpu_only
def test_query_table_64bit_1m_tokens_and_cpp_constants() -> None:
    """Gap 1: Verify 64-bit QueryTable C++ constants and exact 1M+ ordinal lookup."""
    config_h = (
        _REPO_ROOT / "cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/config.h"
    ).read_text()
    kernels_cu = (
        _REPO_ROOT / "cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/sparseCacheKernels.cu"
    ).read_text()

    m_bits = re.search(r"kProbeSlotBits\s*=\s*(\d+)", config_h)
    assert m_bits is not None and int(m_bits.group(1)) == 16
    assert "(1U << 24) - 2U" in config_h
    assert "uint64_t* word;" in kernels_cu
    assert "int maxInputTokens = 1;" in config_h

    # Verify 1M+ ordinals (> old 262,142 limit) and cache slots > old 16,382 limit.
    tbl = _QueryTable64Sim(table_size=32768)
    ordinals = [
        0,
        262_142,
        262_143,
        524_288,
        1_048_575,
        1_048_576,
        16_777_214,
        *[300_000 + i * 97 for i in range(4096)],
    ]
    for ord_val in ordinals:
        tbl.insert(ord_val)
    # Publish resident subset using slots up to 20,000 (> 2^14 old limit).
    resident = {ord_val: (i * 5) % 20_000 for i, ord_val in enumerate(ordinals) if i % 2 == 0}
    for ord_val, slot in resident.items():
        assert tbl.publish(ord_val, slot) is True
    assert tbl.publish(9_999_999, 7) is False  # unkeyed ordinal rejected
    for ord_val in ordinals:
        expected = resident.get(ord_val, -1)
        assert tbl.lookup(ord_val) == expected

    # Verify SMEM vs L2 resolveScratch byte sizing math on Rubin (227 KiB SMEM limit).
    def smem_bytes(entries: int, width: int, max_in_flight: int) -> int:
        req = width + max_in_flight
        table_size = 1 << (2 * req - 1).bit_length()
        return (
            8 * table_size  # uint64_t QueryTable
            + 4 * entries  # entryCache
            + 2 * entries  # flag + validCache
            + 18 * req  # missIdx/Ord/Mask + partOrd/Slot/Need
            + 1024  # hist[256]
        )

    assert smem_bytes(entries=4096, width=2048, max_in_flight=1) < 227 * 1024
    # DSpark K=3 worst-case union (W=8192, entries=16384) cleanly triggers L2 resolveScratch.
    k3_bytes = smem_bytes(entries=16384, width=8192, max_in_flight=4)
    assert k3_bytes > 227 * 1024
    assert k3_bytes * 32 < 24 * (1 << 20)  # < 24 MiB total across B=32 (L2-resident)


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
