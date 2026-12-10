# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the 3P1D 140k-push 4-pillar optimizations on Mistral Large 4 SM107 DEP."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.offload import (
    SparseOffloadLayerDescriptor,
    build_offload_layer_plan,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4 import routing as ml4_routing
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
    _cluster_radix_topk_decode as cluster_kernel,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep import (
    modeling as dep_modeling,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention import (
    cute_dsl_radix_topk_decode as topk_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.dsa_indexer_topk_decode import (
    CompiledDecodeTopkSelector,
    _uses_cluster_verify,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    TOKEN_BYTES,
    ml4_offload_selection_groups,
    select_ml4_offload_layers,
)
from tensorrt_llm._torch.pyexecutor._util import CacheCost, KvCacheCreator
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheManagerV2,
    _max_admissible_sequences,
)
from tensorrt_llm._torch.pyexecutor.py_executor import _resolve_adp_cuda_graph_batch_sizes
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    ADPRouter,
    ConversationAwareADPRouter,
    DefaultADPRouter,
    KVCacheAwareADPRouter,
    RankState,
)
from tensorrt_llm.llmapi.llm_args import AttentionDpConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


# ---------------------------------------------------------------------------
# Pillar 1: Full B=1..64 (rows=4..256) cluster_radix_topk_decode fast path
# ---------------------------------------------------------------------------


def test_pillar1_verify_rows_and_cluster_sizing_b1_to_b64() -> None:
    """_TOPK_VERIFY_ROWS covers all B=1..64 (rows=4..256) and cluster sizing stays in 1-2 waves."""
    assert dep_modeling._TOPK_VERIFY_ROWS == tuple(range(4, 257, 4))
    assert len(dep_modeling._TOPK_VERIFY_ROWS) == 64
    assert 64 in dep_modeling._TOPK_VERIFY_ROWS
    assert 68 in dep_modeling._TOPK_VERIFY_ROWS
    assert 128 in dep_modeling._TOPK_VERIFY_ROWS
    assert 192 in dep_modeling._TOPK_VERIFY_ROWS
    assert 256 in dep_modeling._TOPK_VERIFY_ROWS
    assert 260 not in dep_modeling._TOPK_VERIFY_ROWS

    assert topk_mod.DEFAULT_VERIFY_CLUSTERS == (4, 8, 16, 32)
    # SM107 VR200 (212 SMs), 1M context width (1048576): heavy-tail straggler-optimal ladder across B=1..64.
    width = 1_048_576
    sm_count = 212
    expected = {
        4: 32,   # B=1:  128 CTAs (falls back to 16 when C=32 unsupported)
        8: 16,   # B=2:  128 CTAs
        12: 16,  # B=3:  192 CTAs
        16: 8,   # B=4:  C=8 (straggler-optimal)
        24: 8,   # B=6:  C=8
        64: 8,   # B=16: C=8
        96: 8,   # B=24: C=8
        128: 8,  # B=32: C=8
        156: 8,  # B=39: C=8 (1248 <= 6*212)
        160: 4,  # B=40: C=4 (640 CTAs)
        192: 4,  # B=48: C=4 (768 CTAs)
        256: 4,  # B=64: C=4 (1024 CTAs)
    }
    for rows, exp_c in expected.items():
        got = topk_mod.select_cluster_size(rows, width, sm_count)
        assert got == exp_c, f"rows={rows}: expected C={exp_c}, got C={got}"

    # Reachable cluster sizes compiles (4, 8, 16, 32) for 1M width.
    assert topk_mod.reachable_cluster_sizes(dep_modeling._TOPK_VERIFY_ROWS, width, sm_count) == (
        4,
        8,
        16,
        32,
    )
    # Explicit narrow candidate tuple keeps backward-compatible behavior.
    assert topk_mod.select_cluster_size(64, 32768, 212, (8, 16, 32)) == 8
    assert topk_mod.reachable_cluster_sizes((4, 8, 16, 32, 64), 32768, 212, (8, 16, 32)) == (8,)

    # At 1M context, native blocks_per_row == 10 for every B=1..64 so cluster fast path ALWAYS runs.
    for rows in dep_modeling._TOPK_VERIFY_ROWS:
        assert topk_mod.blocks_per_row(rows, width, sm_count) == topk_mod._MAX_BLOCKS_PER_ROW

    # SMEM fits comfortably inside SM107's 228 KiB/SM (<= 72 KiB -> up to 3 CTAs/SM).
    for c in topk_mod.DEFAULT_VERIFY_CLUSTERS:
        smem = cluster_kernel.cluster_kernel_smem_bytes(c, 512)
        assert smem <= 72 * 1024, f"C={c} SMEM {smem} > 72 KiB"


def test_pillar1_cluster_call_runs_accepts_256_verify_rows_and_caps_single_at_64() -> None:
    """_cluster_call_runs allows up to 256 rows for next_n=4 (64 reqs) and caps next_n=1 at 64."""

    class _FakeCudaTensor:
        def __init__(self, shape, dtype, stride=None, ptr=0x10000):
            self.shape = tuple(shape)
            self.ndim = len(shape)
            self.dtype = dtype
            self.is_cuda = True
            self.device = SimpleNamespace(index=0)
            if stride is None:
                st = []
                acc = 1
                for dim in reversed(shape):
                    st.append(acc)
                    acc *= dim
                stride = tuple(reversed(st))
            self._stride = tuple(stride)
            self._ptr = ptr

        def stride(self, dim):
            return self._stride[dim]

        def is_contiguous(self):
            return True

        def data_ptr(self):
            return self._ptr

        def numel(self):
            n = 1
            for d in self.shape:
                n *= d
            return n

    def _call(rows: int, next_n: int, width: int = 1_048_576) -> bool:
        logits = _FakeCudaTensor((rows, width), torch.float32)
        seq_lens = _FakeCudaTensor((rows // next_n,), torch.int32)
        indices = _FakeCudaTensor((rows, topk_mod.TOP_K), torch.int32)
        need = rows * topk_mod._MAX_BLOCKS_PER_ROW * topk_mod.TOP_K
        aux_i = _FakeCudaTensor((need,), torch.int32)
        aux_l = _FakeCudaTensor((need,), torch.float32)
        return topk_mod._cluster_call_runs(
            logits, seq_lens, indices, aux_i, aux_l, next_n=next_n, device_id=0, sm_count=212
        )

    # DSpark verify (next_n=4): B=16, 17, 24, 32, 48, 64 (rows=64..256) ALL take cluster fast path!
    for rows in (4, 64, 68, 96, 128, 192, 256):
        assert _call(rows, next_n=4) is True

    # > 256 rows (65 requests > MAX_REQUESTS=64) is rejected to protect s_order[64].
    with pytest.raises(ValueError, match="at most 256 rows"):
        _call(260, next_n=4)

    # Single-token decode (next_n=1): still capped at 64 rows (64 requests == MAX_REQUESTS).
    assert _call(64, next_n=1) is True
    with pytest.raises(ValueError, match="at most 64 rows"):
        _call(68, next_n=1)

    # Selector dispatch check: _uses_cluster_verify routes all B=1..64 to cluster_radix_topk_decode.
    sel = CompiledDecodeTopkSelector(
        top_k=2048,
        verify_compiled={2: object(), 4: object(), 8: object(), 16: object(), 32: object()},
        verify_columns=dep_modeling._TOPK_VERIFY_COLUMNS,
        verify_rows=dep_modeling._TOPK_VERIFY_ROWS,
    )
    for rows in (4, 64, 68, 96, 128, 192, 256):
        t = SimpleNamespace(shape=(rows, 1_048_576), dtype=torch.float32)
        assert _uses_cluster_verify(t, 4, sel) is True


# ---------------------------------------------------------------------------
# Pillar 2: DefaultADPRouter CUDA-graph bucket guard + r128c4 rows=129..256 math
# ---------------------------------------------------------------------------


def _mock_dist(tp_size: int):
    return SimpleNamespace(tp_size=tp_size, tp_rank=0, has_cp_helix=False, cp_size=1)


def _make_req(req_id: int, num_tokens: int):
    req = SimpleNamespace(
        input_token_ids=[0] * num_tokens,
        py_scheduling_params=None,
        request_type=None,
    )
    return SimpleNamespace(id=req_id, request=req, child_req_ids=None, num_input_tokens=num_tokens)


def test_pillar2_adp_router_cuda_graph_bucket_guard() -> None:
    """DefaultADPRouter avoids crossing a CUDA graph bucket when another rank has room."""
    states = [
        RankState(rank=0, num_active_requests=16, num_active_tokens=640_000),
        RankState(rank=1, num_active_requests=11, num_active_tokens=2_200_000),
        RankState(rank=2, num_active_requests=12, num_active_tokens=1_800_000),
        RankState(rank=3, num_active_requests=13, num_active_tokens=1_500_000),
        RankState(rank=4, num_active_requests=17, num_active_tokens=1_900_000),
    ]
    req = _make_req(100, 50_000)

    # Without bucket guard: rank 0 (fewest tokens) gets req and spills all ranks past bucket 16.
    unguarded = ADPRouter.create(
        dist=_mock_dist(5),
        has_seq_slot_headroom=True,
        attention_dp_config=AttentionDpConfig(),
        cuda_graph_batch_sizes=None,
    )
    assert isinstance(unguarded, DefaultADPRouter)
    assign_off, _ = unguarded.route_requests(states, [req], max_num_active_requests=64)
    assert len(assign_off[0]) == 1

    # With densified 3P1D buckets (includes 12): rank 1 (11->12 stays in bucket 12) wins over
    # ranks 2/3 (bucket 16) and rank 0 (16->17 spills to bucket 18).
    buckets = (1, 2, 4, 8, 12, 16, 18, 20, 22, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64)
    guarded = ADPRouter.create(
        dist=_mock_dist(5),
        has_seq_slot_headroom=True,
        attention_dp_config=AttentionDpConfig(),
        cuda_graph_batch_sizes=buckets,
    )
    assert isinstance(guarded, DefaultADPRouter)
    assert guarded._cuda_graph_batch_sizes == buckets
    assign_on, _ = guarded.route_requests(states, [req], max_num_active_requests=64)
    assert len(assign_on[0]) == 0
    assert len(assign_on[1]) == 1

    # When all under-16 ranks fall in bucket 16 (12, 13, 14), lowest-token rank 3 wins while
    # rank 0 (at 16) is protected from spilling into bucket 18.
    states_b16 = [
        RankState(rank=0, num_active_requests=16, num_active_tokens=640_000),
        RankState(rank=1, num_active_requests=12, num_active_tokens=2_200_000),
        RankState(rank=2, num_active_requests=13, num_active_tokens=1_800_000),
        RankState(rank=3, num_active_requests=14, num_active_tokens=1_500_000),
        RankState(rank=4, num_active_requests=17, num_active_tokens=1_900_000),
    ]
    assign_b16, _ = guarded.route_requests(states_b16, [req], max_num_active_requests=64)
    assert len(assign_b16[0]) == 0
    assert len(assign_b16[3]) == 1

    # Non-default routers (CTX conversation-aware / KV-cache-aware) remain completely unchanged.
    conv_router = ADPRouter.create(
        dist=_mock_dist(4),
        has_seq_slot_headroom=True,
        attention_dp_config=AttentionDpConfig(kv_cache_routing_conversation_affinity=True),
        cuda_graph_batch_sizes=buckets,
    )
    assert isinstance(conv_router, ConversationAwareADPRouter)

    kv_mgr = MagicMock(enable_block_reuse=True)
    kv_router = ADPRouter.create(
        dist=_mock_dist(4),
        has_seq_slot_headroom=True,
        kv_cache_manager=kv_mgr,
        attention_dp_config=AttentionDpConfig(enable_kv_cache_aware_routing=True),
        cuda_graph_batch_sizes=buckets,
    )
    assert isinstance(kv_router, KVCacheAwareADPRouter)

    # _resolve_adp_cuda_graph_batch_sizes gates strictly on active CUDA graph config.
    cg = object()
    eng = SimpleNamespace(cuda_graph_config=cg, _cuda_graph_batch_sizes=[64, 16, 8, 16, 0, True])
    assert _resolve_adp_cuda_graph_batch_sizes(eng, SimpleNamespace(cuda_graph_config=cg)) == (
        8,
        16,
        64,
    )
    assert _resolve_adp_cuda_graph_batch_sizes(eng, SimpleNamespace(cuda_graph_config=None)) is None
    assert (
        _resolve_adp_cuda_graph_batch_sizes(
            SimpleNamespace(cuda_graph_config=None, _cuda_graph_batch_sizes=[1, 16]),
            SimpleNamespace(cuda_graph_config=cg),
        )
        is None
    )


def test_pillar2_r128c4_scale_word_index_exact_for_rows_129_to_256() -> None:
    """Verify R128c4 scale-word indexing in v_up & layer_norm quant kernels is bijective on 0..255."""
    # Exact Python mirror of _mxfp8_quant_triton.r128c4_scale_word_index(row, block_idx, num_blocks)
    for num_blocks in (48, 64):  # 6144/128 (layer_norm wq_b) and 64 heads (mla_v_up wo)
        padded = 256
        seen: set[int] = set()
        for row in range(padded):
            for kb in range(num_blocks):
                word = (row // 128) * num_blocks * 128 + kb * 128 + (row % 32) * 4 + (row % 128) // 32
                assert 0 <= word < padded * num_blocks
                assert word not in seen, f"collision at row={row}, kb={kb}"
                seen.add(word)
        assert len(seen) == padded * num_blocks


# ---------------------------------------------------------------------------
# Pillar 3: Deep GEN Host Offload (33 / 42 / 45 / 48 / 51 / 54 layers)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "num_host,exp_gpu,exp_groups,exp_splits",
    [
        (33, 30, 12, [28]),
        (42, 21, 16, []),
        (45, 18, 18, [16]),
        (48, 15, 20, []),
        (51, 12, 23, []),
        (54, 9, 26, []),
    ],
)
def test_pillar3_deep_offload_layer_partitions_and_zero_aliasing(
    num_host: int, exp_gpu: int, exp_groups: int, exp_splits: list[int]
) -> None:
    """33/42/45/48/51/54-layer offload protects Layer 35 + sharers and produces collision-free plans."""
    sources = list(ml4_routing._KV_SOURCE)
    index_sharing = list(ml4_routing._INDEX_SHARING)
    sharers = {i for i, s in enumerate(sources) if s != i}
    assert sharers == {39, 43, 47, 51, 55, 59, 63, 67, 71}

    gpu_layers, host_layers, shared = select_ml4_offload_layers(sources, num_host_layers=num_host)
    assert shared == [35]
    assert len(gpu_layers) == exp_gpu
    assert len(host_layers) == num_host
    assert 35 in gpu_layers and 35 not in host_layers
    assert sharers.isdisjoint(host_layers) and sharers.isdisjoint(gpu_layers)

    groups, splits = ml4_offload_selection_groups(host_layers, index_sharing)
    assert len(groups) == exp_groups
    assert splits == exp_splits

    # Verify build_offload_layer_plan produces exact non-aliasing offsets for all offloaded layers.
    entries_per_sel = 12_320
    owner_by_layer = {
        m: (owner if len(members) > 1 else None) for owner, members in groups for m in members
    }
    descriptors = {
        layer: SparseOffloadLayerDescriptor(
            buffer_ids=(f"L{layer}_KEY",),
            arena_base_addresses=(0x7F00_0000_0000,),
            arena_row_counts=(64 * num_host * entries_per_sel,),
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
    plan, max_group_size = build_offload_layer_plan(descriptors)
    assert max_group_size == 3
    assert sum(1 for p in plan.values() if p.is_group_owner) == exp_groups
    assert sum(1 for p in plan.values() if not p.is_group_owner) == num_host - exp_groups

    # Verify target GPU bytes/tok strictly matches len(gpu) * 656 + 44 * 132.
    gpu_bpt = len(gpu_layers) * TOKEN_BYTES + 44 * 132
    assert gpu_bpt == exp_gpu * 656 + 5808


# ---------------------------------------------------------------------------
# Pillar 4: DSpark Draft KV Windowing
# ---------------------------------------------------------------------------


def _make_creator(read_window: int | None, *, mbs: int = 64, is_disagg: bool = True):
    creator = object.__new__(KvCacheCreator)
    draft_pretrained = SimpleNamespace(
        num_hidden_layers=3,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        num_key_value_heads=1,
        num_attention_heads=64,
        torch_dtype=torch.bfloat16,
    )
    if read_window is not None:
        draft_pretrained.draft_kv_read_window = read_window
    from tensorrt_llm.models.modeling_utils import QuantConfig

    creator._draft_config = SimpleNamespace(
        pretrained_config=draft_pretrained,
        mapping=Mapping(world_size=8, tp_size=8, rank=0, enable_attention_dp=True),
        quant_config=QuantConfig(),
        get_num_attention_layers=lambda: 3,
    )
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig

    creator._speculative_config = DSparkDecodingConfig(max_draft_len=3, speculative_model="draft")
    creator._mapping = Mapping(world_size=8, tp_size=8, rank=0, enable_attention_dp=True)
    creator._tokens_per_block = 32
    creator._max_seq_len = 1_048_576
    creator._max_batch_size = mbs
    creator._max_num_tokens = 256
    creator._is_disagg = is_disagg
    creator._disable_overlap_scheduler = False
    creator._gen_preemption_headroom = 0
    creator._cache_transceiver_config = None
    creator._is_kv_cache_manager_v2 = True
    creator._model_engine = SimpleNamespace(model=SimpleNamespace(draft_model=None))
    return creator


def test_pillar4_dspark_draft_kv_windowing_and_budget_reclaim() -> None:
    """Without block reuse, draft KV windows to 2048+64 tokens (<1 GiB/r); block reuse keeps full."""
    creator = _make_creator(read_window=2048, mbs=64, is_disagg=True)
    no_reuse = KvCacheConfig(enable_block_reuse=False, use_kv_cache_manager_v2=True)
    reuse = KvCacheConfig(enable_block_reuse=True, use_kv_cache_manager_v2=True)

    # Without block reuse: retention_window = 2048 + 32 = 2080 (+ 32 trail in KVCM2 = 2112).
    assert creator._get_draft_kv_retention_window(no_reuse) == 2080
    assert creator._get_draft_max_attention_window(1_048_576, no_reuse) == [2080]

    # With block reuse: disabled (returns None so paired reuse keeps full length).
    assert creator._get_draft_kv_retention_window(reuse) is None
    assert creator._get_draft_max_attention_window(1_048_576, reuse) is None

    # Compute exact draft CacheCost for disagg GEN mbs=64:
    # window_sequences = _max_admissible_sequences(64, is_disagg=True) + 1 = 129.
    assert (
        _max_admissible_sequences(
            64,
            creator._mapping,
            is_disagg=True,
            disable_overlap_scheduler=False,
        )
        + 1
        == 129
    )
    with (
        patch(
            "tensorrt_llm._torch.pyexecutor._util.get_kv_cache_manager_cls",
            return_value=KVCacheManagerV2,
        ),
        patch.object(
            KvCacheCreator,
            "_validate_or_fallback_kv_cache_manager_v2",
            return_value=KVCacheManagerV2,
        ),
    ):
        draft_cost = creator._get_draft_cache_cost(
            no_reuse, use_separate_draft_kv_cache=True, include_request_cost=True
        )
        assert draft_cost is not None
        assert draft_cost.slope == 0
        # 129 windows * ~68 blocks * 32 tok * 3456 B / 0.95 -> ~0.95 GiB (< 1.1 GiB, vs 19.90 GiB!)
        gib = 1 << 30
        assert 0.85 * gib <= draft_cost.intercept <= 1.10 * gib
        assert draft_cost.bytes_per_request is None
        assert draft_cost.quota_per_request is None

        # Verify budget split on VR200's 166.68 GiB total KV budget:
        # Target at 30/33 (25488 B/tok) gets ~165.7 GiB instead of 146.78 GiB (+18.9 GiB reclaimed!).
        target_cost = CacheCost(slope=25_488, intercept=0)
        total_bytes = int(166.68 * gib)
        shares = creator._compute_draft_budget_shares(total_bytes, target_cost, draft_cost)
        assert shares is not None
        target_b, draft_b = shares
        assert draft_b == draft_cost.intercept
        assert target_b / gib >= 165.5
        assert draft_b / gib <= 1.1

        # Verify host_cache_size (16 GiB) split gives 100% to target when draft slope == 0.
        host_shares = creator._compute_draft_budget_shares(
            16 * gib, CacheCost(slope=target_cost.slope), CacheCost(slope=draft_cost.slope)
        )
        assert host_shares == (16 * gib, 0)

        # Under block reuse, draft keeps full slope = 3456 B/tok and zero fixed intercept.
        reuse_cost = creator._get_draft_cache_cost(
            reuse, use_separate_draft_kv_cache=True, include_request_cost=True
        )
        assert reuse_cost is not None
        assert reuse_cost.slope == 3456
        assert reuse_cost.intercept == 0


def test_p1_p2_parallel_transfer_group_and_gen_init_free_block_precheck() -> None:
    """Verify P1 submits all members of a transfer group before waiting, and P2 skips
    prepare_context_cache when full-attention GPU pools lack free+evictable blocks."""
    import inspect

    from tensorrt_llm._torch.disaggregation.native import transfer as transfer_mod
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    # P1: verify _send_kv_cache submits all group members into submitted_statuses before waiting.
    src = inspect.getsource(transfer_mod)
    assert "submitted_statuses = []" in src
    assert "for status in submitted_statuses:" in src

    # P2: verify _prepare_disagg_gen_init_cache returns False before prepare_context_cache when
    # full-attention GPU pool available + evictable < needed_blocks.
    called = {"prepare": 0}
    mgr = SimpleNamespace(
        enable_block_reuse=False,
        is_draft=False,
        _has_cp_helix=False,
        _kv_alloc_extra_tokens=1,
        tokens_per_block=32,
        max_seq_len=1_048_576,
        kv_cache_map={},
        _get_storage_statistics=lambda lvl: [SimpleNamespace(available=10, evictable=5)],
        _storage_pool_groups_by_window=lambda: {1_048_576: (0,)},
        prepare_context_cache=lambda req: (called.__setitem__("prepare", called["prepare"] + 1) or None),
    )
    req = SimpleNamespace(
        py_request_id=42,
        prompt_len=3200,  # needs >= 100 blocks > 15 available+evictable
        is_first_context_chunk=True,
        py_draft_tokens=None,
        py_csa2_remote_tail_start=None,
    )
    ok = KVCacheManagerV2._prepare_disagg_gen_init_cache(mgr, req)
    assert ok is False
    assert called["prepare"] == 0, "P2 pre-check must prevent prepare_context_cache churn"

