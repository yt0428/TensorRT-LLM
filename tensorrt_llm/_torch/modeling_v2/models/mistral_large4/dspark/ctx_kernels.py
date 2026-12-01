# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for Mistral Large 4 DSpark context scatter and speculative tail bookkeeping.

All launch shapes depend only on host batch dimensions, so every kernel is CUDA-graph
capturable with zero host-device synchronization:

* :func:`scatter_context_latents` — single-launch unmasked single-latent context scatter
  through a page table across all drafter layers;
* :func:`compute_gen_ctx_positions` — single-launch pre-step context RoPE positions for
  asynchronous target-feature projection on a side stream;
* :func:`prepare_next_new_tokens` — single-launch ``[last_accepted | next_draft]`` assembly
  for the overlap scheduler.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = [
    "compute_gen_ctx_positions",
    "prepare_next_new_tokens",
    "scatter_context_latents",
]

_PREPARE_NEXT_BLOCK_B = 128


@triton.jit
def _ctx_scatter_table_kernel(
    latent_ptr,
    stride_latent_tok,
    stride_latent_layer,
    pool_ptrs_ptr,
    stride_pool_page,
    stride_pool_off,
    rows_ptr,
    pos_ptr,
    table_ptr,
    stride_table,
    page_size,
    head_dim,
    BLOCK_D: tl.constexpr,
):
    """Unmasked single-latent context scatter resolving pages via ``table``."""
    tok = tl.program_id(0)
    layer = tl.program_id(1)
    row = tl.load(rows_ptr + tok).to(tl.int64)
    pos = tl.load(pos_ptr + tok).to(tl.int64)
    page = tl.load(table_ptr + row * stride_table + pos // page_size).to(tl.int64)
    off = pos % page_size
    offs = tl.arange(0, BLOCK_D)
    dmask = offs < head_dim
    src = (
        latent_ptr + tok.to(tl.int64) * stride_latent_tok + layer.to(tl.int64) * stride_latent_layer
    )
    vals = tl.load(src + offs, mask=dmask, other=0.0)
    pool = tl.load(pool_ptrs_ptr + layer).to(tl.pointer_type(vals.dtype))
    dst_off = page * stride_pool_page + off * stride_pool_off
    tl.store(pool + dst_off + offs, vals, mask=dmask)


def scatter_context_latents(
    latent: torch.Tensor,
    pools: list[torch.Tensor],
    pool_ptrs: torch.Tensor,
    rows: torch.Tensor,
    positions: torch.Tensor,
    table: torch.Tensor,
    page_size: int,
) -> None:
    """Scatter single-latent context vectors into ``pools`` through ``table`` in one launch.

    Args:
        latent: ``[N, L, D]`` per-token, per-layer latents (unit inner stride).
        pools: the ``L`` per-layer ``[pages, 1, 1, page_size, D]`` pool views.
        pool_ptrs: ``[L]`` int64 base addresses of ``pools``.
        rows: ``[N]`` int64 table row index per token.
        positions: ``[N]`` int64 sequence position per token.
        table: ``[num_rows, max_blocks]`` int32 page table (unit inner stride).
        page_size: tokens per page.
    """
    num_tokens, num_layers, head_dim = latent.shape
    if num_tokens == 0:
        return
    pool0 = pools[0]
    assert latent.stride(-1) == 1 and pool0.stride(-1) == 1 and table.stride(-1) == 1
    assert all(p.stride() == pool0.stride() and p.dtype == latent.dtype for p in pools)
    _ctx_scatter_table_kernel[(num_tokens, num_layers)](
        latent,
        latent.stride(0),
        latent.stride(1),
        pool_ptrs,
        pool0.stride(0),
        pool0.stride(3),
        rows,
        positions,
        table,
        table.stride(0),
        page_size,
        head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        num_warps=4,
    )


@triton.jit(do_not_specialize=["num_gens"])
def _gen_ctx_positions_kernel(
    slots_ptr,
    ctx_len_ptr,
    out_ptr,
    num_gens,
    WIDTH: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    g = tl.arange(0, BLOCK_G)
    j = tl.arange(0, BLOCK_W)
    gm = g < num_gens
    slot = tl.load(slots_ptr + g, mask=gm, other=0).to(tl.int64)
    old = tl.load(ctx_len_ptr + slot, mask=gm, other=0).to(tl.int64)
    wmask = gm[:, None] & (j[None, :] < WIDTH)
    tl.store(out_ptr + g[:, None] * WIDTH + j[None, :], old[:, None] + j[None, :], mask=wmask)


def compute_gen_ctx_positions(
    slots: torch.Tensor, ctx_len: torch.Tensor, width: int
) -> torch.Tensor:
    """Compute ``(ctx_len[slots, None] + arange(width)).reshape(-1)`` in one launch."""
    num_gens = slots.shape[0]
    out = torch.empty((num_gens * width,), dtype=torch.int64, device=ctx_len.device)
    if num_gens == 0:
        return out
    _gen_ctx_positions_kernel[(1,)](
        slots,
        ctx_len,
        out,
        num_gens,
        WIDTH=width,
        BLOCK_G=triton.next_power_of_2(num_gens),
        BLOCK_W=triton.next_power_of_2(max(width, 1)),
        num_warps=4,
    )
    return out


@triton.jit(do_not_specialize=["batch_size", "stride_acc", "stride_draft"])
def _prepare_next_new_tokens_kernel(
    accepted_ptr,
    stride_acc,
    draft_ptr,
    stride_draft,
    num_accepted_ptr,
    out_ptr,
    batch_size,
    DRAFT_LEN: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    rmask = rows < batch_size
    nacc = tl.load(num_accepted_ptr + rows, mask=rmask, other=1).to(tl.int64)
    last_idx = tl.maximum(nacc - 1, 0)
    last_tok = tl.load(
        accepted_ptr + rows.to(tl.int64) * stride_acc + last_idx, mask=rmask, other=0
    ).to(tl.int32)
    width = DRAFT_LEN + 1
    tl.store(out_ptr + rows.to(tl.int64) * width, last_tok, mask=rmask)
    cols = tl.arange(0, BLOCK_K)
    cmask = rmask[:, None] & (cols[None, :] < DRAFT_LEN)
    draft = tl.load(
        draft_ptr + rows[:, None].to(tl.int64) * stride_draft + cols[None, :],
        mask=cmask,
        other=0,
    ).to(tl.int32)
    tl.store(out_ptr + rows[:, None].to(tl.int64) * width + 1 + cols[None, :], draft, mask=cmask)


def prepare_next_new_tokens(
    accepted_tokens: torch.Tensor,
    next_draft_tokens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    """Compute ``concat([accepted[i, num_accepted[i] - 1], next_draft[i]], dim=1)``."""
    draft_len = next_draft_tokens.shape[1]
    out = torch.empty((batch_size, draft_len + 1), dtype=torch.int32, device=accepted_tokens.device)
    if batch_size == 0:
        return out
    assert accepted_tokens.stride(-1) == 1 and next_draft_tokens.stride(-1) == 1
    block_b = _PREPARE_NEXT_BLOCK_B
    grid = (triton.cdiv(batch_size, block_b),)
    _prepare_next_new_tokens_kernel[grid](
        accepted_tokens,
        accepted_tokens.stride(0),
        next_draft_tokens,
        next_draft_tokens.stride(0),
        num_accepted_tokens,
        out,
        batch_size,
        DRAFT_LEN=draft_len,
        BLOCK_B=block_b,
        BLOCK_K=triton.next_power_of_2(max(draft_len, 1)),
        num_warps=4,
    )
    return out
