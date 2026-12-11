# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runtime numerical tests for pure CuTe-DSL histogram-exchange ISS-8/16 & local bypass."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._hist_topk_decode_kernel import (
    MAX_SHARD,
    TOP_K,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dsa.cute_hist_topk import (
    ISS_DEFAULT_L_THRESH,
    build_local_hist_topk_workspace,
    canonical_rows,
    cute_hist_shard_meta,
    cute_hist_topk,
    should_use_iss,
)


def _is_sm10x() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 10


@pytest.mark.cpu_only
def test_should_use_iss_static_eligibility() -> None:
    assert should_use_iss(1_048_576, 1, 4, 8, 32, has_workspace=True)
    assert should_use_iss(1_048_584, 1, 4, 8, 32, has_workspace=True)
    assert should_use_iss(1_048_584, 4, 16, 8, 32, has_workspace=True)
    assert should_use_iss(1_048_584, 4, 16, 16, 32, has_workspace=True)
    assert not should_use_iss(1_048_576, 5, 20, 8, 32, has_workspace=True)
    assert not should_use_iss(1_048_576, 1, 4, 4, 32, has_workspace=True)
    assert not should_use_iss(1_048_576, 1, 4, 8, 32, has_workspace=True, skip_gen=True)
    assert not should_use_iss(1_048_576, 1, 4, 8, 32, has_workspace=False)


@pytest.mark.skipif(not _is_sm10x(), reason="requires SM100+ CUDA GPU")
def test_cute_hist_shard_meta_bypass_and_sharded() -> None:
    dev = torch.device("cuda")
    kv_lens = torch.tensor([32768, 131072, 355000, 1048584], dtype=torch.int32, device=dev)
    max_pages = (1048584 + 31) // 32
    bt = torch.arange(4 * max_pages, dtype=torch.int32, device=dev).view(4, max_pages)
    shard_ctx = torch.empty(4, dtype=torch.int32, device=dev)
    shard_bt = torch.empty((4, MAX_SHARD // 32), dtype=torch.int32, device=dev)

    for rank in (0, 3, 7):
        cute_hist_shard_meta(kv_lens, bt, shard_ctx, shard_bt, 8, rank, 32, ISS_DEFAULT_L_THRESH)
        ref_ctx, ref_bt = cute_hist_shard_meta.reference(
            kv_lens, bt, shard_ctx, shard_bt, 8, rank, 32, ISS_DEFAULT_L_THRESH
        )
        torch.testing.assert_close(shard_ctx, ref_ctx)
        torch.testing.assert_close(shard_bt, ref_bt)


@pytest.mark.skipif(not _is_sm10x(), reason="requires SM100+ CUDA GPU")
@pytest.mark.parametrize(
    ("kv_lens_list", "pattern"),
    [
        ([2048], "randn"),
        ([2051], "randn"),
        ([32768], "randn"),
        ([131072], "randn"),
        ([65536], "ties"),
        ([65536], "special"),
        ([131072], "saturated"),
        ([2049, 32768, 65536, 131072], "randn"),
        ([32768, 65536, 131072, 131072], "ties"),
        ([65536, 131072, 131072, 131072], "saturated"),
    ],
)
def test_cute_hist_topk_local_bypass_exactness(kv_lens_list: list[int], pattern: str) -> None:
    dev = torch.device("cuda")
    ws = build_local_hist_topk_workspace(torch.cuda.current_device(), next_n_variants=(4,))
    next_n = 4
    num_seqs = len(kv_lens_list)
    rows = num_seqs * next_n
    kv_lens = torch.tensor(kv_lens_list, dtype=torch.int32, device=dev)

    g = torch.Generator(device=dev)
    g.manual_seed(1234 + sum(kv_lens_list))
    logits = torch.randn((rows, MAX_SHARD), dtype=torch.float32, device=dev, generator=g)
    if pattern == "ties":
        logits = (logits * 4.0).round() / 4.0
    elif pattern == "special":
        logits[:, 0] = float("inf")
        logits[:, 1] = float("-inf")
        logits[:, 2] = 0.0
        logits[:, 3] = -0.0
        logits[:, 4] = float("nan")
        logits[:, 5] = -float("nan")
    elif pattern == "saturated":
        logits[:, :66000] = 1.0
        logits[:, 66000:131072] = 2.0

    out = torch.empty((rows, TOP_K), dtype=torch.int32, device=dev)
    cute_hist_topk(logits, kv_lens, out, ws, next_n=next_n, l_thresh=ISS_DEFAULT_L_THRESH)
    ref = cute_hist_topk.reference(
        [logits], kv_lens, out, next_n=next_n, group_size=1, l_thresh=ISS_DEFAULT_L_THRESH
    )
    torch.testing.assert_close(canonical_rows(out), ref)


@pytest.mark.skipif(not _is_sm10x(), reason="requires SM100+ CUDA GPU")
def test_cute_hist_topk_local_bypass_cuda_graph() -> None:
    dev = torch.device("cuda")
    ws = build_local_hist_topk_workspace(torch.cuda.current_device(), next_n_variants=(4,))
    next_n = 4
    rows = 8
    kv_lens = torch.tensor([32768, 131072], dtype=torch.int32, device=dev)
    logits = torch.randn((rows, MAX_SHARD), dtype=torch.float32, device=dev)
    out = torch.empty((rows, TOP_K), dtype=torch.int32, device=dev)

    cute_hist_topk(logits, kv_lens, out, ws, next_n=next_n, l_thresh=ISS_DEFAULT_L_THRESH)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cute_hist_topk(logits, kv_lens, out, ws, next_n=next_n, l_thresh=ISS_DEFAULT_L_THRESH)

    for lens in ([2048, 2051], [65536, 131072], [131072, 32768]):
        kv_lens.copy_(torch.tensor(lens, dtype=torch.int32, device=dev))
        logits.normal_()
        graph.replay()
        ref = cute_hist_topk.reference(
            [logits], kv_lens, out, next_n=next_n, group_size=1, l_thresh=ISS_DEFAULT_L_THRESH
        )
        torch.testing.assert_close(canonical_rows(out), ref)
