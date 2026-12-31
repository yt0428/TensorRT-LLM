# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-level TP sparse MLA context attention op selecting workspace prefill vs decode overflow."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.common import _CTX_DECODE_ROWS
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.convert_req_index_to_global import (  # noqa: E501
    convert_req_index_to_global,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_ds_mla_sparse_decode import (  # noqa: E501
    CompiledDsMlaSparseDecode,
    cute_dsl_ds_mla_sparse_decode,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ds_mla_dequant_gather_tiled import (  # noqa: E501
    ds_mla_dequant_gather_tiled,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.flash_mla_sparse_decode import (  # noqa: E501
    flash_mla_sparse_decode,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.flash_mla_sparse_prefill import (  # noqa: E501
    flash_mla_sparse_prefill,
)

_NOPE = 512
_TILE = 128
_ROW_BYTES = 656
# Small-context direct paged-FP8 MLA query-row crossover bounds on SM107 TP4.
CTX_SMALLQ_MLA_MAX_Q = 1024
CTX_SMALLQ_MLA_BASE_Q = 256
CTX_SMALLQ_MLA_KV_DIV = 1024


def ctx_smallq_mla_threshold(
    total_kv: int,
    *,
    max_q: int | None = None,
    base_q: int | None = None,
    kv_div: int | None = None,
) -> int:
    """Query-row crossover below which direct paged-FP8 decode beats workspace prefill."""
    max_q = CTX_SMALLQ_MLA_MAX_Q if max_q is None else max_q
    base_q = CTX_SMALLQ_MLA_BASE_Q if base_q is None else base_q
    kv_div = CTX_SMALLQ_MLA_KV_DIV if kv_div is None else kv_div
    if total_kv <= 0 or max_q <= 0 or kv_div <= 0:
        return 0
    return min(max_q, base_q + total_kv // kv_div)


def _run_direct_decode(
    fused_q: torch.Tensor,
    latent_kv: torch.Tensor,
    block_table: torch.Tensor,
    req_idx: torch.Tensor,
    sel: torch.Tensor,
    softmax_scale: float,
    lat_out: torch.Tensor,
    *,
    sub_batches: list[tuple[int, int]],
    pool_row: int,
    tokens_per_block: int,
    stride_factor: int,
    mla_decode: CompiledDsMlaSparseDecode,
) -> torch.Tensor:
    for lo, hi in sub_batches:
        assert hi - lo <= _CTX_DECODE_ROWS, (lo, hi)
        cute_dsl_ds_mla_sparse_decode(
            fused_q[lo:hi],
            latent_kv,
            sel[lo:hi],
            softmax_scale,
            lat_out[lo:hi],
            compiled=mla_decode,
            req_id=req_idx[lo:hi],
            block_table=block_table,
            block_size=tokens_per_block,
            stride_factor=stride_factor,
            layer_id=pool_row,
        )
    return lat_out


class FlashMlaSparseCtx(OpWrapper):
    """Sparse MLA context attention for one prefill step across SM103/SM107 TP targets.

    When total step KV fits in the held workspace (``ctx.ws_buf is not None``), selects direct
    paged-FP8 :data:`cute_dsl_ds_mla_sparse_decode` when ``allow_smallq_direct`` is enabled with
    a compiled ``mla_decode`` and ``0 < tc <= ctx_smallq_mla_threshold(total_kv)``; otherwise
    dequantizes (or reuses cached shared-source KV) via :data:`ds_mla_dequant_gather_tiled` and
    runs :data:`flash_mla_sparse_prefill`. When ``ctx.ws_buf is None`` (step KV exceeding
    ``ctx_workspace_rows`` or caller-selected decode), runs :data:`cute_dsl_ds_mla_sparse_decode`
    when ``mla_decode`` is provided and ``ctx.direct_decode`` is not ``False``, or maps indices
    via :data:`convert_req_index_to_global` and runs chunked :data:`flash_mla_sparse_decode`
    otherwise. Writes into ``lat_out`` and returns it.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="tp4 workspace context step (ds_mla_dequant_gather_tiled + flash_mla_sparse_prefill)",
            spec=dict(heads=16, contexts=((1000, 500), (500, 500)), held=4096),
        ),
        Cell(
            why="tp8 overflow context step exceeding workspace (convert_req_index_to_global + decode)",
            spec=dict(heads=8, contexts=((5000, 600),), held=4096),
        ),
        Cell(
            why="tp4 small context step routed to unpadded cute_dsl_ds_mla_sparse_decode",
            spec=dict(heads=16, contexts=((4096, 64), (2048, 64)), held=16384, direct_decode=True),
        ),
        Cell(
            why="tp16 overflow context step exceeding workspace (convert_req_index_to_global + decode)",
            spec=dict(heads=4, contexts=((5000, 600),), held=4096),
        ),
    )

    def __call__(
        self,
        fused_q: torch.Tensor,
        latent_pool: torch.Tensor,
        latent_kv: torch.Tensor,
        block_table: torch.Tensor,
        req_idx: torch.Tensor,
        sel: torch.Tensor,
        softmax_scale: float,
        lat_out: torch.Tensor,
        *,
        ctx: SimpleNamespace,
        kv_source: int,
        shared_source: bool,
        pool_row: int,
        tokens_per_block: int,
        stride_factor: int,
        idx_topk: int,
        mla_decode: CompiledDsMlaSparseDecode | None = None,
        allow_smallq_direct: bool = False,
    ) -> torch.Tensor:
        # MV2-EXCEPTION(op): companion KV dequant / index-mapping helpers and shape-boundary
        # decode routing (flash_mla_sparse_prefill when step KV fits workspace above the
        # small-context crossover; direct paged-FP8 cute_dsl_ds_mla_sparse_decode or chunked
        # flash_mla_sparse_decode otherwise).
        if ctx.ws_buf is None:
            if mla_decode is not None and getattr(ctx, "direct_decode", True):
                return _run_direct_decode(
                    fused_q,
                    latent_kv,
                    block_table,
                    req_idx,
                    sel,
                    softmax_scale,
                    lat_out,
                    sub_batches=ctx.sub_batches,
                    pool_row=pool_row,
                    tokens_per_block=tokens_per_block,
                    stride_factor=stride_factor,
                    mla_decode=mla_decode,
                )
            slots = convert_req_index_to_global(
                req_idx,
                block_table,
                sel,
                tokens_per_block,
                idx_topk,
                stride_factor,
                pool_row,
            )
            for lo, hi in ctx.sub_batches:
                assert hi - lo <= _CTX_DECODE_ROWS, (lo, hi)
                flash_mla_sparse_decode(
                    fused_q[lo:hi],
                    latent_kv,
                    slots[lo:hi],
                    ctx.sched[hi - lo],
                    softmax_scale,
                    lat_out[lo:hi],
                )
            return lat_out
        tc = fused_q.shape[0]
        total_kv = int(getattr(ctx, "total_kv", ctx.ws_buf.shape[0]))
        if (
            allow_smallq_direct
            and mla_decode is not None
            and tc > 0
            and total_kv > 0
            and tc <= ctx_smallq_mla_threshold(total_kv)
        ):
            sub_batches = getattr(ctx, "sub_batches", None)
            if sub_batches is None:
                sub_batches = [
                    (lo, min(lo + _CTX_DECODE_ROWS, tc)) for lo in range(0, tc, _CTX_DECODE_ROWS)
                ]
                ctx.sub_batches = sub_batches
            return _run_direct_decode(
                fused_q,
                latent_kv,
                block_table,
                req_idx,
                sel,
                softmax_scale,
                lat_out,
                sub_batches=sub_batches,
                pool_row=pool_row,
                tokens_per_block=tokens_per_block,
                stride_factor=stride_factor,
                mla_decode=mla_decode,
            )
        if ctx.kv_req is None:
            cu = ctx.cu_ctx_kv
            dev = cu.device
            ctx.kv_req = torch.repeat_interleave(
                torch.arange(ctx.n, dtype=torch.int32, device=dev),
                cu[1:] - cu[:-1],
                output_size=total_kv,
            )
            ctx.kv_pos = (torch.arange(total_kv, device=dev) - cu[:-1][ctx.kv_req]).to(torch.int32)
            ctx.ws_off = cu[:-1].to(torch.int32)
        ws = ctx.ws.get(kv_source)
        if ws is None:
            keep = shared_source and ctx.kept is not None
            ws = ds_mla_dequant_gather_tiled(
                latent_pool,
                pool_row,
                ctx.kv_req,
                ctx.kv_pos,
                block_table,
                ctx.kept if keep else ctx.ws_buf,
            )
            if keep:
                ctx.ws[kv_source] = ws
        idx = torch.where(sel >= 0, sel + ctx.ws_off[req_idx][:, None], sel)
        flash_mla_sparse_prefill(fused_q, ws, idx.to(torch.int32), softmax_scale, lat_out)
        return lat_out

    def reference(
        self,
        fused_q: torch.Tensor,
        latent_pool: torch.Tensor,
        latent_kv: torch.Tensor,
        block_table: torch.Tensor,
        req_idx: torch.Tensor,
        sel: torch.Tensor,
        softmax_scale: float,
        lat_out: torch.Tensor,
        *,
        ctx: SimpleNamespace,
        kv_source: int,
        shared_source: bool,
        pool_row: int,
        tokens_per_block: int,
        stride_factor: int,
        idx_topk: int,
        mla_decode: CompiledDsMlaSparseDecode | None = None,
        allow_smallq_direct: bool = False,
    ) -> torch.Tensor:
        del latent_kv, ctx, kv_source, shared_source, stride_factor, mla_decode, allow_smallq_direct
        rows, heads = lat_out.shape[:2]
        q_live = fused_q[:, :heads]
        sel_l = sel.long()
        req_l = req_idx.long()
        key = sel_l.clamp_min(0)
        raw = latent_pool[
            block_table[req_l[:, None], key // tokens_per_block].long(),
            pool_row,
            key % tokens_per_block,
        ].reshape(-1, _ROW_BYTES)
        codes = raw[:, :_NOPE].contiguous().view(torch.float8_e4m3fn).float()
        scale = raw[:, _NOPE : _NOPE + 16].contiguous().view(torch.float32)
        nope = (codes.view(-1, _NOPE // _TILE, _TILE) * scale[..., None]).view(-1, _NOPE)
        rope = raw[:, _NOPE + 16 :].contiguous().view(torch.bfloat16).float()
        k = torch.cat((nope.to(torch.bfloat16).float(), rope), dim=1).view(
            rows, idx_topk, q_live.shape[-1]
        )
        valid = sel_l >= 0
        k_safe = torch.where(valid[:, :, None], k, 0.0)
        with true_fp32_matmul():
            logits = (
                torch.matmul(q_live.float(), k_safe.transpose(1, 2)) * softmax_scale
            ).masked_fill(~valid[:, None, :], float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            probs = torch.where(valid.any(dim=-1)[:, None, None], probs, 0.0)
            out = torch.matmul(probs, k_safe[..., :_NOPE])
        return out.to(lat_out.dtype)

    def is_valid(
        self,
        fused_q: torch.Tensor,
        latent_pool: torch.Tensor,
        latent_kv: torch.Tensor,
        block_table: torch.Tensor,
        req_idx: torch.Tensor,
        sel: torch.Tensor,
        softmax_scale: float,
        lat_out: torch.Tensor,
        *,
        ctx: SimpleNamespace,
        kv_source: int,
        shared_source: bool,
        pool_row: int,
        tokens_per_block: int,
        stride_factor: int,
        idx_topk: int,
        mla_decode: CompiledDsMlaSparseDecode | None = None,
        allow_smallq_direct: bool = False,
    ) -> None:
        del (
            latent_kv,
            softmax_scale,
            ctx,
            kv_source,
            shared_source,
            stride_factor,
            mla_decode,
            allow_smallq_direct,
        )
        if fused_q.dim() != 3 or fused_q.dtype != torch.bfloat16:
            raise ValueError(f"flash_mla_sparse_ctx: fused_q must be 3-D bf16, got {fused_q.shape}")
        if (
            lat_out.dim() != 3
            or lat_out.shape[0] != fused_q.shape[0]
            or lat_out.shape[1] > fused_q.shape[1]
            or lat_out.shape[2] != _NOPE
        ):
            raise ValueError("flash_mla_sparse_ctx: lat_out must be [rows, heads, 512]")
        if sel.dtype != torch.int32 or tuple(sel.shape) != (fused_q.shape[0], idx_topk):
            raise ValueError("flash_mla_sparse_ctx: sel must be int32 [rows, idx_topk]")
        if req_idx.dtype != torch.int32 or req_idx.shape != (fused_q.shape[0],):
            raise ValueError("flash_mla_sparse_ctx: req_idx must be int32 [rows]")
        if pool_row < 0 or pool_row >= latent_pool.shape[1]:
            raise ValueError(f"flash_mla_sparse_ctx: pool_row {pool_row} out of bounds")
        if tokens_per_block <= 0 or block_table.dim() != 2:
            raise ValueError("flash_mla_sparse_ctx: invalid block_table or tokens_per_block")


flash_mla_sparse_ctx = FlashMlaSparseCtx()
