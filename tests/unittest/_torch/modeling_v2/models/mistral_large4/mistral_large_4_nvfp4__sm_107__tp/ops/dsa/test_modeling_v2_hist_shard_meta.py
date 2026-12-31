# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 GPU tests for ML4 ISS shard metadata and DSA CopyPlan page-table updates."""

from __future__ import annotations

import zlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import DSAtrtllmAttentionMetadata
from tensorrt_llm._torch.memory_buffer_utils import Buffers
from tensorrt_llm._torch.modeling_v2.models.mistral_large4 import runtime_hooks
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.dsa._hist_topk import (  # noqa: E501
    shard_size,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.dsa.hist_shard_meta import (  # noqa: E501
    hist_shard_meta as op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.dsa.paged_mqa_logits_schedule import (  # noqa: E501
    paged_mqa_logits_schedule as sched_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.dsa.tp4_iss import (  # noqa: E501
    tp4_iss_prepare,
)
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import CopySite
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107,
    reason="requires VR200/SM107",
)


def _make_dsa_metadata(
    manager: SimpleNamespace,
    *,
    batch: int,
    length: int,
    width: int,
    block_table: torch.Tensor,
    indexer_offsets: torch.Tensor,
    cuda_graph_buffers: Buffers | None = None,
) -> DSAtrtllmAttentionMetadata:
    """Minimal ``DSAtrtllmAttentionMetadata`` wired to the table producers and ``CopyPlan``."""
    md = object.__new__(DSAtrtllmAttentionMetadata)
    md.kv_cache_manager = manager
    md.cuda_graph_buffers = cuda_graph_buffers
    md.sparse_offload_state = None
    md.is_cuda_graph = cuda_graph_buffers is not None
    md._dsa_defer_decode_outputs = False
    md._num_contexts = 0
    md._num_generations = batch
    md.beam_width = 1
    md.enable_helix = False
    md.request_ids = list(range(batch))
    md._seq_lens = torch.full((batch,), 4, dtype=torch.int32, device="cpu")
    md._seq_lens_kv = None
    md.kv_cache_params = SimpleNamespace(
        num_cached_tokens_per_seq=[length - 4] * batch,
        num_extra_kv_tokens=0,
    )
    md.kv_lens = torch.full((batch,), length, dtype=torch.int32, device="cpu")
    md.kv_lens_cuda = md.kv_lens.cuda()
    md.host_indexer_k_cache_block_offsets = torch.full((batch, width), -3, dtype=torch.int32)
    md.block_table = block_table[:batch]
    md.indexer_k_cache_block_offsets = indexer_offsets[:batch]
    return md


@pytest.mark.parametrize(
    "other_misses,final_page,move_slot,spill",
    [
        (0, 17, False, False),
        (3, 17, False, False),
        (4, 17, False, False),
        (0, 23, False, False),
        (0, 17, True, False),
        (0, 17, False, True),
    ],
)
def test_tp4_steady_page_return(
    other_misses: int,
    final_page: int,
    move_slot: bool,
    spill: bool,
) -> None:
    """Eager A -> CopyPlan changed-span B -> eager A must restore both tables before shard prep."""
    # The final page of rank zero contains global IDs 8317..8319. Hold the
    # live width fixed and use a separate manager slot for the relocation control.
    batch, length, page_size, scale, column = 5, 32769, 32, 3, 259
    width = -(-length // page_size)
    slots = torch.arange(batch, dtype=torch.long, device="cpu")
    raw = torch.arange(100, 100 + (batch + 1) * width, dtype=torch.int32, device="cpu")
    raw = raw.view(batch + 1, width)
    raw[0, column] = 17
    manager = SimpleNamespace(
        get_pool_block_indices=lambda num_seqs, **_kw: raw[slots[:num_seqs]].clone(),
        indexer_k_cache_page_scale=scale,
        tokens_per_block=page_size,
    )
    pool_bt = torch.full((batch, width), -9, dtype=torch.int32, device="cuda")
    pool_ix = torch.full((batch, width), -4, dtype=torch.int32, device="cuda")
    md = _make_dsa_metadata(
        manager,
        batch=batch,
        length=length,
        width=width,
        block_table=pool_bt,
        indexer_offsets=pool_ix,
    )
    plan = runtime_hooks.build_ml4_copy_plan(
        use_cuda_graph=True, max_batch_size=batch, max_draft_len=3
    )
    copier = device_copy.DeviceCopier(plan, pool_bt.device)

    def check_tables() -> None:
        torch.cuda.synchronize()
        expected = raw[slots]
        assert torch.equal(md.block_table.cpu(), expected)
        assert torch.equal(md.host_indexer_k_cache_block_offsets, expected * scale)
        assert torch.equal(md.indexer_k_cache_block_offsets.cpu(), expected * scale)

    # Step A1: eager prepare outside an active copier.
    md.prepare_for_indexer_k_cache()
    check_tables()

    # Step B: CopyPlan merged path with changed_span tracking (and optional pack spill).
    with device_copy.active(copier):
        copier.begin()
        md.prepare_for_indexer_k_cache()
        copier.flush()
        check_tables()

        raw[0, column] = 23
        copier.begin()
        if spill:
            src = torch.ones(
                copier._pack.CAPACITY - copier._pack.data_start, dtype=torch.uint8, device="cpu"
            )
            dst = torch.empty_like(src, device="cuda")
            assert copier._pack.stage(CopySite.INPUT_IDS, dst, src)
        md.prepare_for_indexer_k_cache()
        staged_sizes = [nbytes for _, _, nbytes in copier._pack.h2d]
        copier.flush()
    if not spill:
        assert staged_sizes == [4, 4]
    check_tables()

    # Step A2: return to eager prepare after slot/request churn and page return.
    if move_slot:
        slots[0] = batch
    raw[slots[0], column] = final_page
    for i in range(1, other_misses + 1):
        md.request_ids[i] += batch
    md.prepare_for_indexer_k_cache()
    check_tables()

    ctx = torch.empty_like(md.kv_lens_cuda)
    table = torch.empty((batch, 261), dtype=torch.int32, device="cuda")
    tp4_iss_prepare(md.kv_lens_cuda, md.indexer_k_cache_block_offsets, ctx, table, 0, 4, page_size)
    assert torch.equal(table.cpu(), raw[slots, :261] * scale)
    assert ctx.tolist() == [8323] * batch


def test_tp4_steady_reserved_page_growth_and_bucket_fence() -> None:
    """Cover newly-visible reserved pages (F1) and G1 -> G2 shared-pool invalidation (F2) on the
    current ``DSAtrtllmAttentionMetadata`` + ``CopyPlan`` path."""
    batch, initial_len, next_len, page_size, scale = 4, 32768, 32769, 32, 3
    # Reserve one pre-allocated page past initial_len (column 1024).
    width = -(-initial_len // page_size) + 1
    slots = torch.arange(batch, dtype=torch.long, device="cpu")
    raw = torch.arange(100, 100 + batch * width, dtype=torch.int32, device="cpu").view(batch, width)
    raw[0, 1024] = 29
    manager = SimpleNamespace(
        get_pool_block_indices=lambda num_seqs, **_kw: raw[slots[:num_seqs]].clone(),
        indexer_k_cache_page_scale=scale,
        tokens_per_block=page_size,
    )
    pool = Buffers()
    pool_bt = torch.full((batch, width), -1, dtype=torch.int32, device="cuda")
    pool_ix = torch.full((batch, width), -1, dtype=torch.int32, device="cuda")

    g1 = _make_dsa_metadata(
        manager,
        batch=batch,
        length=initial_len,
        width=width,
        block_table=pool_bt,
        indexer_offsets=pool_ix,
        cuda_graph_buffers=pool,
    )
    plan = runtime_hooks.build_ml4_copy_plan(
        use_cuda_graph=True, max_batch_size=batch, max_draft_len=3
    )
    copier = device_copy.DeviceCopier(plan, pool_bt.device)

    with device_copy.active(copier):
        # Initial upload at L=32768 (1024 blocks used): col 1024 in block_table stays -1.
        copier.begin()
        g1.prepare_for_indexer_k_cache()
        copier.flush()
        torch.cuda.synchronize()
        assert int(g1.block_table[0, 1024].item()) == -1
        assert int(g1.indexer_k_cache_block_offsets[0, 1024].item()) == 29 * scale

        # F1: grow seq 0 from L=32768 -> 32769 without modifying raw[0, 1024] == 29.
        g1.kv_cache_params = SimpleNamespace(
            num_cached_tokens_per_seq=[next_len - 4] + [initial_len - 4] * (batch - 1),
            num_extra_kv_tokens=0,
        )
        copier.begin()
        g1.prepare_for_indexer_k_cache()
        copier.flush()
        torch.cuda.synchronize()
        assert int(g1.block_table[0, 1024].item()) == 29
        assert g1.block_table[1:, 1024].tolist() == [-1] * (batch - 1)
        assert int(g1.indexer_k_cache_block_offsets[0, 1024].item()) == 29 * scale

        # Verify rank-3 TP4 ISS shard includes the newly-visible column 1024.
        lens_cuda = torch.tensor(
            [next_len] + [initial_len] * (batch - 1), dtype=torch.int32, device="cuda"
        )
        ctx = torch.empty_like(lens_cuda)
        table = torch.empty((batch, width), dtype=torch.int32, device="cuda")
        tp4_iss_prepare(lens_cuda, g1.indexer_k_cache_block_offsets, ctx, table, 3, 4, page_size)
        # At L=32769, S=8320 (260 pages): rank 3 owns pages [780, 1025), last entry is col 1024.
        assert int(ctx[0].item()) == 32769 - 3 * 8320
        assert int(table[0, 244].item()) == 29 * scale

        # F2: second graph-bucket metadata sharing the same physical GPU pool via ``Buffers``
        # must share ``_DSACopyState`` and invalidate aliased wider views across bucket switches.
        g2 = _make_dsa_metadata(
            manager,
            batch=2,
            length=next_len,
            width=width,
            block_table=pool_bt,
            indexer_offsets=pool_ix,
            cuda_graph_buffers=pool,
        )
        assert g2._get_copy_state() is g1._get_copy_state()

        raw[0, 1024] = 31
        copier.begin()
        g2.prepare_for_indexer_k_cache()
        copier.flush()
        torch.cuda.synchronize()
        assert int(g2.block_table[0, 1024].item()) == 31
        assert int(g2.indexer_k_cache_block_offsets[0, 1024].item()) == 31 * scale
        assert int(g2.host_indexer_k_cache_block_offsets[0, 1024].item()) == 31 * scale

        # Returning to g1 with its prior value (29) must re-upload rather than hit a stale snapshot.
        raw[0, 1024] = 29
        copier.begin()
        g1.prepare_for_indexer_k_cache()
        assert len(copier._pack.h2d) > 0
        copier.flush()
        torch.cuda.synchronize()
        assert int(g1.block_table[0, 1024].item()) == 29
        assert int(g1.indexer_k_cache_block_offsets[0, 1024].item()) == 29 * scale


def _build(spec, seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    tpb = spec["tokens_per_block"]
    pages = -(-spec["kv_len"] // tpb) + 7
    row = torch.randperm(4 * pages, generator=gen)[:pages].to(torch.int32)
    width = -(-spec["capacity"] // tpb)
    return dict(
        kv_lens=torch.tensor([spec["kv_len"]], dtype=torch.int32, device="cuda"),
        block_table=row.cuda(),
        shard_ctx=torch.full((1,), -7, dtype=torch.int32, device="cuda"),
        shard_block_table=torch.full((1, width), -7, dtype=torch.int32, device="cuda"),
        group_size=spec["group_size"],
        rank=spec["rank"],
        tokens_per_block=tpb,
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    ref_ctx, ref_table = op.reference(**args)
    ctx, table = op(**args)
    torch.cuda.synchronize()
    assert ctx is args["shard_ctx"] and table is args["shard_block_table"]
    assert torch.equal(ctx, ref_ctx), (ctx.tolist(), ref_ctx.tolist())
    assert torch.equal(table, ref_table)


def test_shards_tile_request_and_guard_refusals() -> None:
    """All ranks' shards tile the full request page table; 2-D or narrow tables are refused."""
    for cell_idx in (0, 3):
        spec = op.CELLS[cell_idx].spec
        args = _build(spec, seed=61 + cell_idx)
        pages, keys = [], 0
        size = shard_size(spec["kv_len"], spec["group_size"])
        for rank in range(spec["group_size"]):
            ctx, table = op(**dict(args, rank=rank))
            held = min(max(spec["kv_len"] - rank * size, 0), size)
            assert int(ctx[0]) == max(held, 1)
            keys += held
            pages += table[0, : -(-held // spec["tokens_per_block"])].tolist()
        assert keys == spec["kv_len"]
        total_pages = -(-spec["kv_len"] // spec["tokens_per_block"])
        assert pages == args["block_table"][:total_pages].tolist()

    args = _build(op.CELLS[0].spec, seed=62)
    with validating(op):
        with pytest.raises(AssertionError, match="one-dimensional"):
            op(**dict(args, block_table=args["block_table"][None, :]))
        with pytest.raises(AssertionError, match="shard_block_table holds"):
            op(**dict(args, shard_block_table=args["shard_block_table"][:, :100].contiguous()))


@pytest.mark.parametrize("cell", sched_op.CELLS, ids=[c.why[:48] for c in sched_op.CELLS])
def test_paged_mqa_logits_schedule_cells(cell, certifying) -> None:  # noqa: F811
    certifying(sched_op)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    context_lens = torch.tensor(cell.spec["context_lens"], dtype=torch.int32, device="cuda")
    out = torch.full((sms + 1, 2), -7, dtype=torch.int32, device="cuda")
    got = sched_op(context_lens, cell.spec["block_kv"], sms, out)
    ref = sched_op.reference(context_lens, cell.spec["block_kv"], sms, out)
    torch.cuda.synchronize()
    assert got is out
    assert torch.equal(got, ref)
    # 2-D [B, 1] layout produces the identical schedule.
    out_2d = torch.full((sms + 1, 2), -7, dtype=torch.int32, device="cuda")
    got_2d = sched_op(context_lens.view(-1, 1), cell.spec["block_kv"], sms, out_2d)
    torch.cuda.synchronize()
    assert torch.equal(got_2d, ref)


def test_paged_mqa_logits_schedule_guard_refusals() -> None:
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    context_lens = torch.tensor([16_385], dtype=torch.int32, device="cuda")
    out = torch.empty((sms + 1, 2), dtype=torch.int32, device="cuda")
    with validating(sched_op):
        with pytest.raises(ValueError, match="block_kv"):
            sched_op(context_lens, 96, sms, out)
        with pytest.raises(ValueError, match="out must have shape"):
            sched_op(context_lens, 64, sms, out[:-1])
        with pytest.raises(ValueError, match="differs from device SM count"):
            sched_op(context_lens, 64, sms - 1, out[:-1])
