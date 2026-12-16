# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kernels shared by sparse attention models that offload KV history.

A decode step's selection names units of a request's history; the KV cache
manager fetches them into per-request arena rows. These kernels mask a
selection to the history the Batch published, and assemble the arena rows the
attention reads from the fetch output and the in-flight unit's write row.

Model inputs follow the requests' input positions, while the native Batch keeps
each request in a fixed row, its slot, for as long as the request is scheduled.
The kernels read input-ordered tensors by position and Batch-owned tensors by
row, through a per-step map from each request's position to its Batch row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

try:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        merge_verify_selections_cuda as _merge_verify_selections_cuda,
    )
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        merge_verify_selections_smem_bytes as _merge_verify_selections_smem_bytes,
    )
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        merge_verify_selections_smem_limit_bytes as _merge_verify_selections_smem_limit_bytes,
    )
except Exception:
    _merge_verify_selections_cuda = None
    _merge_verify_selections_smem_bytes = None
    _merge_verify_selections_smem_limit_bytes = None

_MERGE_VERIFY_CUDA_SMEM_LIMIT_CACHE: int | None = None

if TYPE_CHECKING:
    from .offload import SparseOffloadState

# Message of the opt-in device assertion on a merge's coverage flag.
SPARSE_ARENA_COVERAGE_MESSAGE = (
    "Sparse offload: a live selection of a fetched or in-flight unit has no arena row"
)


def check_sparse_offload_tensor(
    tensor: torch.Tensor, name: str, ndim: int, device: torch.device
) -> None:
    """Require a CUDA int32 tensor of ``ndim`` dimensions on ``device``."""
    if tensor.dtype != torch.int32 or tensor.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}D int32 tensor")
    if not tensor.is_cuda or tensor.device != device:
        raise ValueError(f"{name} must be on CUDA device {device}")


def check_sparse_arena_merge_inputs(
    topk_indices: torch.Tensor,
    unit_lengths: torch.Tensor,
    history_lengths: torch.Tensor,
    batch_rows: torch.Tensor,
    fetched_indices: torch.Tensor,
    write_indices: torch.Tensor,
    active_request_count: torch.Tensor,
    coverage: torch.Tensor | None,
) -> None:
    """Check the inputs every merge of fetched arena rows into a selection reads.

    Selections are [Q, K] in query order; the fetch output [B, K], write rows,
    history lengths and the Batch row map [B] are by Batch row; unit lengths
    cover the queries and fit the Batch; the active count and the coverage
    flag are [1].
    """
    device = fetched_indices.device
    for tensor, name, ndim in (
        (topk_indices, "topk_indices", 2),
        (unit_lengths, "unit_lengths", 1),
        (history_lengths, "history_lengths", 1),
        (batch_rows, "batch_rows", 1),
        (fetched_indices, "fetched_indices", 2),
        (write_indices, "write_indices", 1),
        (active_request_count, "active_request_count", 1),
    ):
        check_sparse_offload_tensor(tensor, name, ndim, device)
    num_rows, width = fetched_indices.shape
    num_queries, topk = topk_indices.shape
    if topk != width:
        raise ValueError("Selections and the fetch output must share the top-k width")
    if active_request_count.shape != (1,):
        raise ValueError("active_request_count must be [1]")
    if (
        history_lengths.shape != (num_rows,)
        or write_indices.shape != (num_rows,)
        or batch_rows.shape != (num_rows,)
    ):
        raise ValueError(
            "history_lengths, write_indices and batch_rows must cover the native Batch"
        )
    if not num_queries <= unit_lengths.numel() <= num_rows:
        raise ValueError("Query and unit-length rows must fit the native Batch capacity")
    if coverage is not None:
        check_sparse_offload_tensor(coverage, "coverage", 1, device)
        if coverage.shape != (1,):
            raise ValueError("coverage must be [1]")


@triton.jit
def sparse_arena_rows(
    unit,
    in_width,
    live,
    length,
    history_units,
    fetched_row_ptr,
    fetched_stride,
    lane,
    write,
    coverage_ptr,
    CHECK_COVERAGE: tl.constexpr,
):
    """Return the arena row each lane's selected unit is read from.

    ``unit`` holds a query's selected units in its lanes, -1 for none, and
    ``in_width`` the lanes that hold a selection. A unit below the request's
    ``history_units`` takes its fetched row, from ``fetched_row_ptr`` at
    ``lane``; the in-flight unit takes ``write``; padding queries (``live``
    false), invalid selections and units past ``length`` take -1.

    With ``CHECK_COVERAGE``, clears the int32 flag at ``coverage_ptr`` when a
    live, valid selection of a history or in-flight unit gets no row.
    """
    valid = live & (unit >= 0) & (unit < length)
    fetched = tl.load(
        fetched_row_ptr + lane * fetched_stride,
        mask=valid & in_width & (unit < history_units),
        other=-1,
    )
    rows = tl.where(valid & (unit == history_units), write, fetched)
    if CHECK_COVERAGE:
        required = valid & in_width & (unit <= history_units)
        covered = tl.min((~required | (rows >= 0)).to(tl.int32), axis=0)
        tl.atomic_and(coverage_ptr, covered, sem="relaxed")
    return rows


@triton.jit(do_not_specialize=["num_lengths"])
def _select_sparse_history_units_kernel(
    topk_ptr,
    request_indices_ptr,
    batch_rows_ptr,
    active_request_count_ptr,
    unit_lengths_ptr,
    history_lengths_ptr,
    out_ptr,
    topk_stride0,
    topk_stride1,
    request_indices_stride,
    batch_rows_stride,
    unit_lengths_stride,
    history_lengths_stride,
    out_stride0,
    out_stride1,
    masks_ptr,
    masks_out_ptr,
    masks_stride0,
    masks_stride1,
    masks_out_stride0,
    masks_out_stride1,
    NUM_ROWS: tl.constexpr,
    num_lengths,
    TOPK: tl.constexpr,
    UNIT_TOKENS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_MASKS: tl.constexpr,
):
    query = tl.program_id(0)
    active_count = tl.load(active_request_count_ptr)
    request = tl.load(request_indices_ptr + query * request_indices_stride)
    active = (query < active_count) & (request >= 0) & (request < active_count)
    active = active & (request < NUM_ROWS) & (request < num_lengths)
    row = tl.load(batch_rows_ptr + request * batch_rows_stride, active, other=-1)
    active = active & (row >= 0) & (row < NUM_ROWS)
    length = tl.load(unit_lengths_ptr + request * unit_lengths_stride, active, other=0)
    history = tl.load(history_lengths_ptr + row * history_lengths_stride, active, other=0)
    k = tl.arange(0, BLOCK_K)
    unit = tl.load(topk_ptr + query * topk_stride0 + k * topk_stride1, k < TOPK, other=-1)
    valid = (unit >= 0) & (unit < length) & (unit < history // UNIT_TOKENS)
    # Each live query owns a distinct Batch row. Keep top-k positions, including
    # holes left by in-flight units, so fetch output has the same slot meaning.
    tl.store(
        out_ptr + row * out_stride0 + k * out_stride1,
        tl.where(valid, unit, -1),
        mask=active & (k < TOPK),
    )
    if HAS_MASKS:
        # The chunks reading a unit travel with it, and a selection dropped here reads nothing.
        chunk_mask = tl.load(
            masks_ptr + query * masks_stride0 + k * masks_stride1, k < TOPK, other=0
        )
        tl.store(
            masks_out_ptr + row * masks_out_stride0 + k * masks_out_stride1,
            tl.where(valid, chunk_mask, 0),
            mask=active & (k < TOPK),
        )


def select_sparse_history_units(
    topk_indices: torch.Tensor,
    request_indices: torch.Tensor,
    batch_rows: torch.Tensor,
    active_request_count: torch.Tensor,
    unit_lengths: torch.Tensor,
    history_lengths: torch.Tensor,
    out: torch.Tensor,
    *,
    unit_tokens: int,
    masks: torch.Tensor | None = None,
    masks_out: torch.Tensor | None = None,
) -> None:
    """Mask non-history selections and scatter them into native Batch rows.

    All tensors are CUDA int32 on one device. ``topk_indices`` is [Q, K] in
    selection units, with distinct nonnegative selections per live row.
    ``request_indices`` [Q] gives each query's request by input position, one
    query per request. ``batch_rows`` [B] gives each request's native Batch row,
    or -1 for a position without a live request; live requests have distinct
    rows, in any order and with free rows between them. ``active_request_count``
    [1] excludes graph padding. ``unit_lengths`` [R] counts each request's
    selectable units by input position, and may cover fewer requests than the
    native Batch capacity B. ``history_lengths`` [B] is the Batch-owned,
    published history watermark in original tokens.

    ``out`` is caller-owned [B, K], disjoint from the inputs. Only ordinals below
    both the unit length and history_lengths // unit_tokens are fetched.
    Top-k order and padding positions are preserved; in-flight units and invalid
    selections become -1. Batch rows without a live query are overwritten with
    -1 on every call, including when a graph's Q is smaller than B. No tensor
    allocation, host read, or synchronization is performed.

    ``masks`` [Q, K] and ``masks_out`` [B, K], given together, carry each selected unit's
    chunk mask (the KV heads reading it) through the same scatter: a dropped selection gets
    mask 0, and rows without a live query are cleared like ``out``.
    """
    device = out.device
    for tensor, name, ndim in (
        (topk_indices, "topk_indices", 2),
        (request_indices, "request_indices", 1),
        (batch_rows, "batch_rows", 1),
        (active_request_count, "active_request_count", 1),
        (unit_lengths, "unit_lengths", 1),
        (history_lengths, "history_lengths", 1),
        (out, "out", 2),
    ):
        check_sparse_offload_tensor(tensor, name, ndim, device)
    num_rows, width = out.shape
    num_queries, topk = topk_indices.shape
    if (masks is None) != (masks_out is None):
        raise ValueError("masks and masks_out must be given together")
    if masks is not None:
        check_sparse_offload_tensor(masks, "masks", 2, device)
        check_sparse_offload_tensor(masks_out, "masks_out", 2, device)
        if masks.shape != topk_indices.shape or masks_out.shape != out.shape:
            raise ValueError("masks and masks_out must have the shapes of topk_indices and out")
    if unit_tokens <= 0:
        raise ValueError("unit_tokens must be positive")
    if topk != width:
        raise ValueError("top-k width must match the configured sparse selection width")
    if request_indices.shape != (num_queries,) or active_request_count.shape != (1,):
        raise ValueError("request_indices must be [Q] and active_request_count must be [1]")
    if history_lengths.shape != (num_rows,) or batch_rows.shape != (num_rows,):
        raise ValueError("history_lengths and batch_rows must cover the native Batch capacity")
    if not num_queries <= unit_lengths.numel() <= num_rows:
        raise ValueError("Query and unit-length rows must fit the native Batch capacity")

    with torch.cuda.device(device):
        # Clear separately: padded queries can carry stale or invalid request IDs,
        # and a smaller graph may leave native Batch rows without any query.
        out.fill_(-1)
        if masks_out is not None:
            masks_out.fill_(0)
        if num_queries == 0 or topk == 0:
            return
        _select_sparse_history_units_kernel[(num_queries,)](
            topk_indices,
            request_indices,
            batch_rows,
            active_request_count,
            unit_lengths,
            history_lengths,
            out,
            *topk_indices.stride(),
            request_indices.stride(0),
            batch_rows.stride(0),
            unit_lengths.stride(0),
            history_lengths.stride(0),
            *out.stride(),
            masks if masks is not None else out,
            masks_out if masks_out is not None else out,
            *(masks.stride() if masks is not None else (0, 0)),
            *(masks_out.stride() if masks_out is not None else (0, 0)),
            NUM_ROWS=num_rows,
            num_lengths=unit_lengths.numel(),
            TOPK=topk,
            UNIT_TOKENS=unit_tokens,
            BLOCK_K=triton.next_power_of_2(topk),
            HAS_MASKS=masks is not None,
        )


@triton.jit(do_not_specialize=["num_lengths"])
def _merge_sparse_arena_indices_kernel(
    topk_ptr,
    request_indices_ptr,
    batch_rows_ptr,
    active_request_count_ptr,
    unit_lengths_ptr,
    history_lengths_ptr,
    fetched_ptr,
    write_ptr,
    out_ptr,
    topk_stride0,
    topk_stride1,
    request_indices_stride,
    batch_rows_stride,
    unit_lengths_stride,
    history_lengths_stride,
    fetched_stride0,
    fetched_stride1,
    write_stride,
    out_stride0,
    out_stride1,
    coverage_ptr,
    NUM_ROWS: tl.constexpr,
    num_lengths,
    TOPK: tl.constexpr,
    UNIT_TOKENS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CHECK_COVERAGE: tl.constexpr,
):
    query = tl.program_id(0)
    active_count = tl.load(active_request_count_ptr)
    request = tl.load(request_indices_ptr + query * request_indices_stride)
    live = (query < active_count) & (request >= 0) & (request < active_count)
    live = live & (request < NUM_ROWS) & (request < num_lengths)
    row = tl.load(batch_rows_ptr + request * batch_rows_stride, live, other=-1)
    live = live & (row >= 0) & (row < NUM_ROWS)
    length = tl.load(unit_lengths_ptr + request * unit_lengths_stride, live, other=0)
    history_units = (
        tl.load(history_lengths_ptr + row * history_lengths_stride, live, other=0) // UNIT_TOKENS
    )
    k = tl.arange(0, BLOCK_K)
    in_width = k < TOPK
    unit = tl.load(topk_ptr + query * topk_stride0 + k * topk_stride1, in_width, other=-1)
    write = tl.load(write_ptr + row * write_stride, live, other=-1)
    rows = sparse_arena_rows(
        unit,
        in_width,
        live,
        length,
        history_units,
        fetched_ptr + row * fetched_stride0,
        fetched_stride1,
        k,
        write,
        coverage_ptr,
        CHECK_COVERAGE,
    )
    tl.store(out_ptr + query * out_stride0 + k * out_stride1, rows, mask=in_width)


def merge_sparse_arena_indices(
    topk_indices: torch.Tensor,
    request_indices: torch.Tensor,
    batch_rows: torch.Tensor,
    active_request_count: torch.Tensor,
    unit_lengths: torch.Tensor,
    history_lengths: torch.Tensor,
    fetched_indices: torch.Tensor,
    write_indices: torch.Tensor,
    out: torch.Tensor,
    *,
    unit_tokens: int,
    coverage: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return each query's selection as rows of one sparse buffer's arena.

    Inputs follow :func:`select_sparse_history_units`. ``fetched_indices`` is
    the fetch output of one buffer, [B, K] in Batch row order and top-k column
    order; ``write_indices`` [B] is that buffer's in-flight row by Batch row,
    written this step. Both may be strided views of the per-buffer outputs.

    ``out`` is [Q, K] in query order, assembled by :func:`sparse_arena_rows`.
    No tensor allocation, host read, or synchronization is performed. With
    ``coverage``, an int32 [1] diagnostic flag, the merge also resets the flag,
    clears it when a live selection gets no row, and asserts on it on the
    device. A failed assertion makes the CUDA context unusable, so pass it only
    for debugging.
    """
    device = out.device
    check_sparse_arena_merge_inputs(
        topk_indices,
        unit_lengths,
        history_lengths,
        batch_rows,
        fetched_indices,
        write_indices,
        active_request_count,
        coverage,
    )
    for tensor, name, ndim in ((request_indices, "request_indices", 1), (out, "out", 2)):
        check_sparse_offload_tensor(tensor, name, ndim, device)
    num_rows = fetched_indices.shape[0]
    num_queries, topk = topk_indices.shape
    if unit_tokens <= 0:
        raise ValueError("unit_tokens must be positive")
    if out.shape != (num_queries, topk) or request_indices.shape != (num_queries,):
        raise ValueError("out must be [Q, K] and request_indices [Q]")
    if num_queries == 0 or topk == 0:
        return out
    with torch.cuda.device(device):
        if coverage is not None:
            coverage.fill_(1)
        _merge_sparse_arena_indices_kernel[(num_queries,)](
            topk_indices,
            request_indices,
            batch_rows,
            active_request_count,
            unit_lengths,
            history_lengths,
            fetched_indices,
            write_indices,
            out,
            *topk_indices.stride(),
            request_indices.stride(0),
            batch_rows.stride(0),
            unit_lengths.stride(0),
            history_lengths.stride(0),
            *fetched_indices.stride(),
            write_indices.stride(0),
            *out.stride(),
            coverage if coverage is not None else out,
            NUM_ROWS=num_rows,
            num_lengths=unit_lengths.numel(),
            TOPK=topk,
            UNIT_TOKENS=unit_tokens,
            BLOCK_K=triton.next_power_of_2(topk),
            CHECK_COVERAGE=coverage is not None,
        )
        if coverage is not None:
            torch._assert_async(coverage, SPARSE_ARENA_COVERAGE_MESSAGE)
    return out


@triton.jit(do_not_specialize=["num_rows", "num_out"])
def _gather_sparse_batch_rows_kernel(
    values_ptr,
    batch_rows_ptr,
    out_ptr,
    values_stride,
    batch_rows_stride,
    out_stride,
    num_rows,
    num_out,
    BLOCK: tl.constexpr,
):
    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = position < num_out
    row = tl.load(batch_rows_ptr + position * batch_rows_stride, in_range, other=-1)
    valid = in_range & (row >= 0) & (row < num_rows)
    value = tl.load(values_ptr + row * values_stride, valid, other=-1)
    tl.store(out_ptr + position * out_stride, value, mask=in_range)


def gather_sparse_batch_rows(
    values: torch.Tensor,
    batch_rows: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Read a per-Batch-row value for each request, in input order.

    ``values`` [B] holds one int32 per native Batch row, such as one buffer's
    write rows; ``batch_rows`` [N] gives each request's Batch row, or -1 for a
    position without a live request, which reads -1. Both may be strided. ``out``
    [N] receives the result in place, also possibly strided, and is allocated
    when None. One kernel launch; no host read or synchronization.
    """
    device = values.device
    if out is None:
        out = torch.empty(batch_rows.shape, dtype=torch.int32, device=device)
    for tensor, name in ((values, "values"), (batch_rows, "batch_rows"), (out, "out")):
        check_sparse_offload_tensor(tensor, name, 1, device)
    if out.shape != batch_rows.shape:
        raise ValueError("out must have one entry per request")
    num_out = batch_rows.numel()
    if num_out == 0:
        return out
    block = 256
    with torch.cuda.device(device):
        _gather_sparse_batch_rows_kernel[(triton.cdiv(num_out, block),)](
            values,
            batch_rows,
            out,
            values.stride(0),
            batch_rows.stride(0),
            out.stride(0),
            values.numel(),
            num_out,
            BLOCK=block,
        )
    return out


@triton.jit(do_not_specialize=["stride_q", "stride_h", "stride_k"])
def _merge_head_selections_kernel(
    topk,
    lengths,
    selected,
    units,
    masks,
    stride_q,
    stride_h,
    stride_k,
    TOPK: tl.constexpr,
    WIDTH: tl.constexpr,
    UNIT_TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
    HEADS: tl.constexpr,
    HAS_MASKS: tl.constexpr,
):
    query = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    block = tl.load(
        topk + query * stride_q + (lane // TOPK) * stride_h + (lane % TOPK) * stride_k,
        lane < WIDTH,
        other=-1,
    )
    # Keep the first occurrence across heads; all heads still read the original
    # selection through the logical-block table filled after the fetch.
    duplicate = (
        tl.sum(
            ((block[:, None] == block[None, :]) & (lane[:, None] > lane[None, :])).to(tl.int32),
            axis=1,
        )
        > 0
    )
    tl.store(selected + query * WIDTH + lane, tl.where(duplicate, -1, block), lane < WIDTH)
    if HAS_MASKS:
        # The kept occurrence of a unit carries every head that selected it: a head reads a
        # unit through its own selection, so each of them needs its slice of the unit's cell.
        same = (block[:, None] == block[None, :]) & (block[None, :] >= 0)
        head = lane // TOPK
        chunk_mask = tl.zeros([BLOCK], dtype=tl.int32)
        for h in tl.static_range(HEADS):
            picked = tl.sum((same & (head[None, :] == h)).to(tl.int32), axis=1) > 0
            chunk_mask = chunk_mask | (picked.to(tl.int32) << h)
        tl.store(
            masks + query * WIDTH + lane,
            tl.where(duplicate | (block < 0), 0, chunk_mask),
            lane < WIDTH,
        )
    length = tl.load(lengths + query)
    tl.store(units + query, (length + UNIT_TOKENS - 1) // UNIT_TOKENS)


def merge_head_selections(
    kv_block_indexes: torch.Tensor,
    seq_lens: torch.Tensor,
    selected: torch.Tensor,
    units: torch.Tensor,
    *,
    unit_tokens: int,
    masks: torch.Tensor | None = None,
) -> None:
    """Deduplicate per-head selections into one fixed-width selection per query.

    All tensors are CUDA int32. ``kv_block_indexes`` [Q, H, K] holds each KV
    head's selected unit ordinals, -1 for none, for a model whose heads select
    independently. ``selected`` [>= Q, H * K] receives each query's union in
    head-major order, with later duplicates replaced by -1, and ``units`` [>= Q]
    each query's selectable unit count: ``seq_lens`` [>= Q] in tokens, rounded up
    to whole units. The kernel compiles once for every batch size.

    ``masks`` [>= Q, H * K] int32, when given, receives each kept unit's head mask: bit h is
    set when KV head h selected the unit, and 0 where ``selected`` is -1.
    """
    width = kv_block_indexes.shape[1] * kv_block_indexes.shape[2]
    if width != selected.shape[1] or kv_block_indexes.shape[0] > selected.shape[0]:
        raise ValueError("Per-head selections do not match the sparse cache selection width")
    if masks is not None and (
        masks.shape[1] != width
        or masks.shape[0] < kv_block_indexes.shape[0]
        or kv_block_indexes.shape[1] > 8
    ):
        raise ValueError("masks must match the selection width and cover at most 8 KV heads")
    _merge_head_selections_kernel[(kv_block_indexes.shape[0],)](
        kv_block_indexes,
        seq_lens,
        selected,
        units,
        masks if masks is not None else selected,
        *kv_block_indexes.stride(),
        kv_block_indexes.shape[2],
        width,
        unit_tokens,
        triton.next_power_of_2(width),
        kv_block_indexes.shape[1],
        masks is not None,
    )


@triton.jit
def _sparse_block_table_kernel(
    selected,
    rows,
    active,
    history,
    fetched,
    writes,
    table,
    WIDTH: tl.constexpr,
    FETCH_STRIDE: tl.constexpr,
    WRITE_STRIDE: tl.constexpr,
    SLOT: tl.constexpr,
    COLUMNS: tl.constexpr,
    UNIT_TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
    coverage,
    CHECK_COVERAGE: tl.constexpr,
):
    query = tl.program_id(0)
    row = tl.load(rows + query)
    live = (query < tl.load(active)) & (row >= 0)
    lane = tl.arange(0, BLOCK)
    in_width = lane < WIDTH
    unit = tl.load(selected + query * WIDTH + lane, in_width, other=-1)
    in_table = in_width & (unit >= 0) & (unit < COLUMNS)
    history_units = tl.load(history + row, live, other=0) // UNIT_TOKENS
    valid = live & in_table & (unit <= history_units)
    page = sparse_arena_rows(
        unit,
        in_width,
        live,
        tl.minimum(COLUMNS, history_units + 1),
        history_units,
        fetched + row * FETCH_STRIDE + SLOT * WIDTH,
        1,
        lane,
        tl.load(writes + row * WRITE_STRIDE + SLOT, live, other=-1),
        coverage,
        CHECK_COVERAGE,
    )
    # A CUDA-graph padding query is no Batch member, yet attention still reads the
    # units selected for it. Cell 0 keeps those reads inside the arena; the padded
    # outputs are discarded.
    padding = in_table & (live == 0)
    tl.store(table + query * COLUMNS + unit, tl.where(valid, page, 0), valid | padding)


def build_sparse_block_table(
    state: SparseOffloadState, layer_idx: int, selected: torch.Tensor, out: torch.Tensor
) -> None:
    """Publish the arena cells of each query's selected units by unit ordinal.

    Tensors are CUDA int32. ``selected`` [Q, W] holds each query's unit ordinals, -1 for none, as
    ``merge_head_selections`` produces them. ``out`` [>= Q, C] receives, at
    column ``unit``, the arena cell of the fetched history unit or of the unit
    being written this step; columns not selected keep their contents. Padding
    queries get cell 0 for their selected units, so a reader that does not mask
    them stays in bounds. Cells index the layer's data buffer arena.
    """
    descriptor = state.layers[layer_idx]
    count = len(descriptor.buffer_ids)
    fetched, writes = state.fetched_indices[count], state.write_indices[count]
    if state.coverage is not None:
        state.coverage.fill_(1)
    _sparse_block_table_kernel[(selected.shape[0],)](
        selected,
        state.batch_rows,
        state.active_request_count,
        state.history_lengths,
        fetched,
        writes,
        out,
        selected.shape[1],
        fetched.stride(0),
        writes.stride(0),
        state.out_slots[layer_idx][descriptor.data_buffer_index],
        out.shape[1],
        descriptor.unit_tokens,
        triton.next_power_of_2(selected.shape[1]),
        state.coverage if state.coverage is not None else out,
        CHECK_COVERAGE=state.coverage is not None,
    )
    if state.coverage is not None:
        torch._assert_async(state.coverage, SPARSE_ARENA_COVERAGE_MESSAGE)


@triton.jit(
    do_not_specialize=[
        "stride_b",
        "stride_q",
        "stride_k",
        "stride_sb",
        "stride_sk",
        "stride_rb",
        "stride_rq",
        "stride_rk",
    ]
)
def _merge_verify_selections_kernel(
    topk,
    lengths,
    selected,
    units,
    remap,
    stride_b,
    stride_q,
    stride_k,
    stride_sb,
    stride_sk,
    stride_rb,
    stride_rq,
    stride_rk,
    Q_LEN: tl.constexpr,
    TOPK: tl.constexpr,
    WIDTH: tl.constexpr,
    UNIT_TOKENS: tl.constexpr,
    TILE: tl.constexpr,
):
    req = tl.program_id(0)
    q = tl.program_id(1)
    tile = tl.program_id(2)

    k_offs = tile * TILE + tl.arange(0, TILE)
    in_k = k_offs < TOPK
    seq_len = tl.load(lengths + req)
    max_units = (seq_len + UNIT_TOKENS - 1) // UNIT_TOKENS
    if q == 0 and tile == 0:
        tl.store(units + req, max_units)

    vals = tl.load(topk + req * stride_b + q * stride_q + k_offs * stride_k, mask=in_k, other=-1)
    valid = in_k & (vals >= 0) & (vals < max_units)
    vals = tl.where(valid, vals, -1)

    self_pos = q * TOPK + k_offs
    first_pos = tl.where(valid, self_pos, -1)
    is_dup = tl.zeros([TILE], dtype=tl.int1)

    num_tiles = tl.cdiv(TOPK, TILE)
    for prev_q in range(0, Q_LEN):
        if prev_q <= q:
            for prev_t in range(0, num_tiles):
                if prev_q < q or prev_t <= tile:
                    pk_offs = prev_t * TILE + tl.arange(0, TILE)
                    p_in_k = pk_offs < TOPK
                    p_vals = tl.load(
                        topk + req * stride_b + prev_q * stride_q + pk_offs * stride_k,
                        mask=p_in_k,
                        other=-1,
                    )
                    p_valid = p_in_k & (p_vals >= 0) & (p_vals < max_units)
                    p_pos = prev_q * TOPK + pk_offs
                    earlier = (prev_q < q) | (p_pos[None, :] < self_pos[:, None])
                    eq = (
                        (vals[:, None] == p_vals[None, :])
                        & valid[:, None]
                        & p_valid[None, :]
                        & earlier
                    )
                    # Track the smallest canonical flat index across all earlier matches.
                    cand = tl.where(eq, p_pos[None, :], WIDTH)
                    tile_min = tl.min(cand, axis=1)
                    found = tile_min < WIDTH
                    first_pos = tl.where(
                        found & ((~is_dup) | (tile_min < first_pos)), tile_min, first_pos
                    )
                    is_dup = is_dup | found

    out_val = tl.where(valid & (~is_dup), vals, -1)
    tl.store(
        selected + req * stride_sb + self_pos * stride_sk,
        out_val,
        mask=in_k & (self_pos < WIDTH),
    )
    tl.store(
        remap + req * stride_rb + q * stride_rq + k_offs * stride_rk,
        tl.where(valid, first_pos, -1),
        mask=in_k,
    )


def _can_use_native_merge_verify(width: int, seq_lens: torch.Tensor, units: torch.Tensor) -> bool:
    """Return whether the native O(Q * K) CUDA SMEM hash merge kernel can handle this call."""
    global _MERGE_VERIFY_CUDA_SMEM_LIMIT_CACHE
    if (
        not callable(_merge_verify_selections_cuda)
        or not callable(_merge_verify_selections_smem_bytes)
        or not callable(_merge_verify_selections_smem_limit_bytes)
    ):
        return False
    if seq_lens.stride(0) != 1 or units.stride(0) != 1:
        return False
    if _MERGE_VERIFY_CUDA_SMEM_LIMIT_CACHE is None:
        try:
            _MERGE_VERIFY_CUDA_SMEM_LIMIT_CACHE = int(_merge_verify_selections_smem_limit_bytes())
        except Exception:
            return False
    return int(_merge_verify_selections_smem_bytes(width)) <= _MERGE_VERIFY_CUDA_SMEM_LIMIT_CACHE


def merge_verify_selections(
    topk_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    selected: torch.Tensor,
    units: torch.Tensor,
    remap: torch.Tensor,
    *,
    unit_tokens: int,
) -> None:
    """Deduplicate speculative verify selections ``[B, Q_len, K]`` into a per-request union.

    Every valid unit ordinal across a request's ``Q_len`` verify queries (e.g. ``Q_len = 4``
    for DSpark K=3, ``K = 2048``) is placed once in ``selected[b, :Q_len*K]`` at its earliest
    flat index, with duplicates set to ``-1``, and ``remap[b, q, k]`` stores that canonical
    flat index (or ``-1`` for padded / out-of-range slots). On CUDA, dispatches to the native
    linear O(Q * K) SMEM open-addressed hash kernel (CUDA-graph capture safe), falling back
    to Triton if the native binding is unavailable or exceeds device SMEM.
    """
    if topk_indices.ndim != 3:
        raise ValueError(f"Expected 3D topk_indices [B, Q_len, K], got {tuple(topk_indices.shape)}")
    batch, q_len, topk = topk_indices.shape
    width = q_len * topk
    if selected.shape[0] < batch or selected.shape[1] != width:
        raise ValueError(
            f"selected shape {tuple(selected.shape)} incompatible with [>={batch}, {width}]"
        )
    if remap.shape != topk_indices.shape:
        raise ValueError(f"remap shape {tuple(remap.shape)} must match {tuple(topk_indices.shape)}")
    if units.shape[0] < batch:
        raise ValueError(f"units shape {tuple(units.shape)} must hold at least {batch} entries")

    if topk_indices.device.type != "cuda":
        # Exact CPU reference path matching mergeVerifySelectionsKernel bit-for-bit.
        for b in range(batch):
            seq_len = int(seq_lens[b].item())
            max_u = (seq_len + unit_tokens - 1) // unit_tokens if seq_len > 0 else 0
            units[b] = max_u
            seen: dict[int, int] = {}
            for q in range(q_len):
                for k in range(topk):
                    pos = q * topk + k
                    val = int(topk_indices[b, q, k].item())
                    if val < 0 or val >= max_u:
                        selected[b, pos] = -1
                        remap[b, q, k] = -1
                    elif val in seen:
                        selected[b, pos] = -1
                        remap[b, q, k] = seen[val]
                    else:
                        seen[val] = pos
                        selected[b, pos] = val
                        remap[b, q, k] = pos
        return

    if _can_use_native_merge_verify(width, seq_lens, units):
        with torch.cuda.device(topk_indices.device):
            stream = int(torch.cuda.current_stream().cuda_stream)
            _merge_verify_selections_cuda(
                topk_indices.data_ptr(),
                seq_lens.data_ptr(),
                selected.data_ptr(),
                units.data_ptr(),
                remap.data_ptr(),
                batch,
                q_len,
                topk,
                unit_tokens,
                *topk_indices.stride(),
                *selected.stride(),
                *remap.stride(),
                stream,
            )
        return

    tile = 128 if topk >= 128 else triton.next_power_of_2(max(topk, 16))
    grid = (batch, q_len, triton.cdiv(topk, tile))
    _merge_verify_selections_kernel[grid](
        topk_indices,
        seq_lens,
        selected,
        units,
        remap,
        *topk_indices.stride(),
        *selected.stride(),
        *remap.stride(),
        Q_LEN=q_len,
        TOPK=topk,
        WIDTH=width,
        UNIT_TOKENS=unit_tokens,
        TILE=tile,
    )


@triton.jit(
    do_not_specialize=[
        "stride_fb",
        "stride_ib",
        "stride_tb",
        "stride_tq",
        "stride_tk",
        "stride_rb",
        "stride_rq",
        "stride_rk",
        "stride_oq",
        "stride_ok",
    ]
)
def _remap_verify_slots_kernel(
    fetched,
    in_flight,
    batch_rows,
    history_lengths,
    topk,
    remap,
    out_slots,
    stride_fb,
    stride_ib,
    stride_tb,
    stride_tq,
    stride_tk,
    stride_rb,
    stride_rq,
    stride_rk,
    stride_oq,
    stride_ok,
    Q_LEN: tl.constexpr,
    TOPK: tl.constexpr,
    MAX_IN_FLIGHT: tl.constexpr,
    UNIT_TOKENS: tl.constexpr,
    TILE: tl.constexpr,
):
    req = tl.program_id(0)
    q = tl.program_id(1)
    tile = tl.program_id(2)

    k_offs = tile * TILE + tl.arange(0, TILE)
    in_k = k_offs < TOPK
    row = tl.load(batch_rows + req)
    live = row >= 0
    hist_tokens = tl.load(history_lengths + row, mask=live, other=0)
    hist_units = hist_tokens // UNIT_TOKENS

    ord_val = tl.load(
        topk + req * stride_tb + q * stride_tq + k_offs * stride_tk, mask=in_k, other=-1
    )
    rem_idx = tl.load(
        remap + req * stride_rb + q * stride_rq + k_offs * stride_rk, mask=in_k, other=-1
    )

    valid = live & in_k & (ord_val >= 0) & (rem_idx >= 0)
    is_inflight = valid & (ord_val >= hist_units)
    inflight_off = ord_val - hist_units
    inflight_ok = is_inflight & (inflight_off < MAX_IN_FLIGHT)

    hist_slot = tl.load(
        fetched + row * stride_fb + rem_idx,
        mask=valid & (~is_inflight),
        other=-1,
    )
    inf_slot = tl.load(
        in_flight + row * stride_ib + inflight_off,
        mask=inflight_ok,
        other=-1,
    )
    slot = tl.where(
        is_inflight, tl.where(inflight_ok, inf_slot, -1), tl.where(valid, hist_slot, -1)
    )
    out_row = req * Q_LEN + q
    tl.store(out_slots + out_row * stride_oq + k_offs * stride_ok, slot, mask=in_k)


def remap_verify_slots(
    fetched_slots: torch.Tensor,
    in_flight_slots: torch.Tensor,
    batch_rows: torch.Tensor,
    history_lengths: torch.Tensor,
    topk_indices: torch.Tensor,
    remap: torch.Tensor,
    out_slots: torch.Tensor,
    *,
    unit_tokens: int,
) -> None:
    """Resolve ``[B, Q_len, K]`` verify selections to arena slots ``[B * Q_len, K]``.

    History ordinals (``ord < history_units``) read ``fetched_slots[row, remap[b, q, k]]``;
    in-flight verify ordinals (``ord >= history_units``) read
    ``in_flight_slots[row, ord - history_units]``. Padded or invalid entries receive ``-1``.
    Supports both CUDA (Triton, CUDA-graph safe) and CPU (unit-test reference path).
    """
    batch, q_len, topk = topk_indices.shape
    max_in_flight = in_flight_slots.shape[1]
    if out_slots.shape != (batch * q_len, topk):
        raise ValueError(
            f"out_slots shape {tuple(out_slots.shape)} must match {(batch * q_len, topk)}"
        )

    if topk_indices.device.type != "cuda":
        for b in range(batch):
            row = int(batch_rows[b].item())
            if row < 0:
                out_slots[b * q_len : (b + 1) * q_len, :] = -1
                continue
            hist_units = int(history_lengths[row].item()) // unit_tokens
            for q in range(q_len):
                for k in range(topk):
                    ord_val = int(topk_indices[b, q, k].item())
                    rem_idx = int(remap[b, q, k].item())
                    if ord_val < 0 or rem_idx < 0:
                        out_slots[b * q_len + q, k] = -1
                    elif ord_val >= hist_units:
                        off = ord_val - hist_units
                        out_slots[b * q_len + q, k] = (
                            int(in_flight_slots[row, off].item()) if off < max_in_flight else -1
                        )
                    else:
                        out_slots[b * q_len + q, k] = int(fetched_slots[row, rem_idx].item())
        return

    tile = 256 if topk >= 256 else triton.next_power_of_2(max(topk, 16))
    grid = (batch, q_len, triton.cdiv(topk, tile))
    _remap_verify_slots_kernel[grid](
        fetched_slots,
        in_flight_slots,
        batch_rows,
        history_lengths,
        topk_indices,
        remap,
        out_slots,
        fetched_slots.stride(0),
        in_flight_slots.stride(0),
        *topk_indices.stride(),
        *remap.stride(),
        *out_slots.stride(),
        Q_LEN=q_len,
        TOPK=topk,
        MAX_IN_FLIGHT=max_in_flight,
        UNIT_TOKENS=unit_tokens,
        TILE=tile,
    )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_rows",
        "stride_ib",
        "stride_iq",
        "stride_br",
        "stride_pos",
        "stride_hl",
    ]
)
def _gather_sparse_write_slots_kernel(
    in_flight_ptr,
    batch_rows_ptr,
    positions_ptr,
    history_lengths_ptr,
    out_ptr,
    stride_ib,
    stride_iq,
    stride_br,
    stride_pos,
    stride_hl,
    num_rows,
    num_tokens,
    Q_LEN: tl.constexpr,
    MAX_IN_FLIGHT: tl.constexpr,
    UNIT_TOKENS: tl.constexpr,
    USE_POS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tok = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = tok < num_tokens
    req = tok // Q_LEN
    q = tok - req * Q_LEN
    row = tl.load(batch_rows_ptr + req * stride_br, mask=in_range, other=-1)
    live = in_range & (row >= 0) & (row < num_rows)
    if USE_POS:
        pos_val = tl.load(positions_ptr + tok * stride_pos, mask=live, other=-1).to(tl.int32)
        hist_tokens = tl.load(history_lengths_ptr + row * stride_hl, mask=live, other=0)
        slot_off = (pos_val // UNIT_TOKENS) - (hist_tokens // UNIT_TOKENS)
        valid = live & (pos_val >= 0) & (slot_off >= 0) & (slot_off < MAX_IN_FLIGHT)
    else:
        slot_off = q
        valid = live & (slot_off < MAX_IN_FLIGHT)
    val = tl.load(in_flight_ptr + row * stride_ib + slot_off * stride_iq, mask=valid, other=-1)
    tl.store(out_ptr + tok, tl.where(valid, val, -1), mask=in_range)


def gather_sparse_write_slots(
    in_flight_data: torch.Tensor,
    batch_rows: torch.Tensor,
    out: torch.Tensor,
    *,
    q_len: int,
    positions: torch.Tensor | None = None,
    history_lengths: torch.Tensor | None = None,
    unit_tokens: int = 1,
) -> torch.Tensor:
    """Gather per-token in-flight arena write slots ``[num_seqs * q_len]`` in one kernel launch.

    When ``positions`` and ``history_lengths`` are supplied, each token selects
    ``in_flight_data[row, (pos // unit_tokens) - (history_lengths[row] // unit_tokens)]``,
    keeping concurrent overlap-scheduled speculative steps in disjoint in-flight slots.
    Otherwise falls back to ``in_flight_data[row, q]``.
    """
    if (positions is None) != (history_lengths is None):
        raise ValueError("positions and history_lengths must be passed together")
    if unit_tokens <= 0:
        raise ValueError(f"unit_tokens must be positive, got {unit_tokens}")
    num_rows, max_in_flight = in_flight_data.shape
    num_tokens = out.numel()
    if num_tokens == 0:
        return out
    use_pos = positions is not None and history_lengths is not None
    if in_flight_data.device.type != "cuda":
        num_seqs = num_tokens // q_len
        for req in range(num_seqs):
            row = int(batch_rows[req].item())
            hist_u = (
                int(history_lengths[row].item()) // unit_tokens
                if (use_pos and 0 <= row < num_rows)
                else 0
            )
            for q in range(q_len):
                tok = req * q_len + q
                if 0 <= row < num_rows:
                    if use_pos:
                        pos_val = int(positions[tok].item())
                        slot_off = (pos_val // unit_tokens) - hist_u if pos_val >= 0 else -1
                    else:
                        slot_off = q
                    if 0 <= slot_off < max_in_flight:
                        out[tok] = int(in_flight_data[row, slot_off].item())
                    else:
                        out[tok] = -1
                else:
                    out[tok] = -1
        return out

    pos_arg = positions if use_pos else batch_rows
    hl_arg = history_lengths if use_pos else batch_rows
    block = 128
    with torch.cuda.device(out.device):
        _gather_sparse_write_slots_kernel[(triton.cdiv(num_tokens, block),)](
            in_flight_data,
            batch_rows,
            pos_arg,
            hl_arg,
            out,
            in_flight_data.stride(0),
            in_flight_data.stride(1),
            batch_rows.stride(0),
            pos_arg.stride(0),
            hl_arg.stride(0),
            num_rows,
            num_tokens,
            Q_LEN=q_len,
            MAX_IN_FLIGHT=max_in_flight,
            UNIT_TOKENS=unit_tokens,
            USE_POS=use_pos,
            BLOCK=block,
        )
    return out


@triton.jit(do_not_specialize=["num_elements", "offset"])
def _offset_sparse_slots_inplace_kernel(
    slots_ptr,
    num_elements,
    offset,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = idx < num_elements
    val = tl.load(slots_ptr + idx, mask=in_range, other=-1)
    shifted = tl.where(val >= 0, val + offset, val)
    tl.store(slots_ptr + idx, shifted, mask=in_range)


def offset_sparse_slots_inplace(slots: torch.Tensor, offset: int) -> torch.Tensor:
    """Add ``offset`` in place to all non-negative arena row indices, leaving ``-1`` intact.

    Used by shared-indexer follower layers whose arena rows in the shared pool sit at a
    constant slot delta from the preceding member of the selection group.
    """
    num_elements = slots.numel()
    if offset == 0 or num_elements == 0:
        return slots
    if not slots.is_contiguous():
        raise ValueError("offset_sparse_slots_inplace requires a contiguous int32 tensor")
    if slots.device.type != "cuda":
        mask = slots >= 0
        slots[mask] = slots[mask] + int(offset)
        return slots

    block = 1024
    with torch.cuda.device(slots.device):
        _offset_sparse_slots_inplace_kernel[(triton.cdiv(num_elements, block),)](
            slots,
            num_elements,
            int(offset),
            BLOCK=block,
        )
    return slots
