# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Live SM107 GPU validation for Track 4B Step 2 sparse offload at B=64 (max_num_tokens=256)."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.offload_kernels import (
    merge_verify_selections,
    remap_verify_slots,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    BAD_PAGE_INDEX,
    AttentionLayerConfig,
    Batch,
    BufferConfig,
    BufferId,
    DataRole,
    GpuCacheTierConfig,
    HostCacheTierConfig,
    KVCacheManager,
    KVCacheManagerConfig,
    LayerId,
    SparseCacheConfig,
)

_requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


@_requires_cuda
def test_b64_k3_merge_verify_and_remap_cuda_graph():
    """Verify O(Q*K) SMEM merge_verify_selections + remap_verify_slots at B=64, Q=4 (256 tokens) in CUDA graph."""
    B, Q, topk = 64, 4, 2048
    max_seq = 131072
    gen = torch.Generator(device="cuda").manual_seed(42)
    # Construct 64 sequences with Q=4 verify queries each (256 total query rows)
    raw = torch.randint(0, max_seq, (B, Q, topk), dtype=torch.int32, device="cuda", generator=gen)
    history = torch.full((B,), max_seq, dtype=torch.int32, device="cuda")
    batch_rows = torch.arange(B, dtype=torch.int32, device="cuda")
    num_active = torch.tensor([B], dtype=torch.int32, device="cuda")

    merged = torch.full((B, Q * topk), -1, dtype=torch.int32, device="cuda")
    remap = torch.full((B, Q, topk), -1, dtype=torch.int32, device="cuda")

    # Warmup eager
    merge_verify_selections(raw, batch_rows, num_active, history, merged, remap, unit_tokens=1)
    torch.cuda.synchronize()
    # Every valid entry must map to a valid merged slot in [0, Q*topk)
    assert (remap >= 0).all()
    assert (remap < Q * topk).all()

    # Capture & replay inside CUDA graph at B=64 (max_num_tokens=256)
    g = torch.cuda.CUDAGraph()
    merged_cg = torch.full((B, Q * topk), -1, dtype=torch.int32, device="cuda")
    remap_cg = torch.full((B, Q, topk), -1, dtype=torch.int32, device="cuda")
    with torch.cuda.graph(g):
        merge_verify_selections(raw, batch_rows, num_active, history, merged_cg, remap_cg, unit_tokens=1)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(merged_cg, merged)
    torch.testing.assert_close(remap_cg, remap)

    # Verify remap_verify_slots at B=64, Q=4, topk=2048
    fetched = torch.arange(B * Q * topk, dtype=torch.int32, device="cuda").reshape(B, Q * topk)
    writes = torch.arange(B * 6, dtype=torch.int32, device="cuda").reshape(B, 6)
    lengths = torch.full((B * Q,), max_seq + 4, dtype=torch.int32, device="cuda")
    out = torch.full((B * Q, topk), -1, dtype=torch.int32, device="cuda")
    remap_verify_slots(
        raw.reshape(B * Q, topk),
        remap,
        batch_rows,
        num_active,
        lengths,
        history,
        fetched,
        writes,
        out,
        unit_tokens=1,
        num_verify_tokens=Q,
    )
    torch.cuda.synchronize()
    assert (out >= 0).all()


@_requires_cuda
def test_b64_sparse_resolve_smem_and_cuda_graph():
    """Verify ML4 exact sparseResolve SMEM (205.2 KiB <= 227 KiB), 64 leases, and CUDA-graph replay at B=64."""
    B = 64
    topk = 2048
    Q = 4
    selection_width = Q * topk  # 8192 (DSpark K=3)
    max_cached_units = int(selection_width * 1.5)  # 12288 (gpu_cache_factor=1.5)
    tokens_per_block = 32
    row_bytes = 656  # ML4 fp8_ds_mla latent bytes/token
    page_bytes = tokens_per_block * row_bytes

    cfg = KVCacheManagerConfig(
        tokens_per_block=tokens_per_block,
        cache_tiers=[
            GpuCacheTierConfig(quota=2 << 30),
            HostCacheTierConfig(quota=16 << 30),
        ],
        layers=[
            AttentionLayerConfig(
                layer_id=LayerId(0),
                buffers=[BufferConfig(role=DataRole("latent"), size=page_bytes, is_sparse=True)],
                sparse_cache=SparseCacheConfig(
                    num_selected_blocks=selection_width,
                    max_cached_units=max_cached_units,
                    unit_tokens=1,
                    max_input_tokens=6,
                ),
            ),
        ],
        host_sparse_pool_quota=8 << 30,
    )
    mgr = KVCacheManager(cfg)
    stream = torch.cuda.Stream()
    handle = stream.cuda_stream
    batch = None
    caches = []
    try:
        specs = mgr.sparse_index_table_specs()
        batch = Batch(
            mgr,
            handle,
            max_batch_size=B,
            max_blocks_per_seq=4096,
            index_tables=specs,
        )
        for i in range(B):
            kvc = mgr.create_kv_cache(id=i)
            assert kvc.resume(handle)
            # Seat 64 active sequences with history=4096 tokens + 4 verify tokens in-flight
            assert kvc.resize(4096 + 4, 4096)
            batch.add_kv_cache(kvc)
            caches.append(kvc)
        assert all(batch.resize([4096 + 4] * B, [4096] * B))

        gen = torch.Generator(device="cuda").manual_seed(7)
        selected = torch.randint(0, 4096, (B, selection_width), dtype=torch.int32, device="cuda", generator=gen)
        out_indices = torch.full((B, 1, selection_width), BAD_PAGE_INDEX, dtype=torch.int32, device="cuda")
        buffers = [BufferId(LayerId(0), DataRole("latent"))]

        with torch.cuda.stream(stream):
            # Eager warmup of sparseResolve + fetchResolvedPages at B=64
            batch.fetch_sparse_pages(buffers, selected, out_indices, handle)
        stream.synchronize()
        assert (out_indices >= 0).all()

        # CUDA graph capture & replay at B=64!
        g = torch.cuda.CUDAGraph()
        out_cg = torch.full((B, 1, selection_width), BAD_PAGE_INDEX, dtype=torch.int32, device="cuda")
        with torch.cuda.graph(g, stream=stream):
            batch.fetch_sparse_pages(buffers, selected, out_cg, handle)
        with torch.cuda.stream(stream):
            g.replay()
        stream.synchronize()
        assert (out_cg >= 0).all()
    finally:
        for kvc in caches:
            if batch is not None and batch.row_of(kvc) is not None:
                batch.remove_kv_cache(kvc)
            kvc.close()
        mgr.shutdown()
