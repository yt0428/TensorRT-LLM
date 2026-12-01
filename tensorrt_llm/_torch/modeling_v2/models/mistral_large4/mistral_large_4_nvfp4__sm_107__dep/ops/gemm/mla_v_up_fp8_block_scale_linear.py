# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 absorbed-MLA output projection: the per-head V up-projection and the K128 FP8
quantization of its output in one Triton launch, then the Rubin MXFP8 GEMM of ``wo``. Each
head's 128 values are one 1x128 quantization block of ``wo``'s input, so a head's block is
quantized where it is computed."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_wait

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.cute_dsl_fp8_block_scale_linear import (  # noqa: E501
    cute_dsl_fp8_block_scale_linear,
)

from ._mxfp8_quant_triton import (
    SF_TILE_ROWS,
    quantize_k128_ue8m0,
    r128c4_scale_word_index,
    round_bf16,
)

#: Mistral Large 4 at dep: 64 heads, the 512-wide latent, v_head_dim 128, wo [6144, 8192].
HEADS = 64
KV_LORA = 512
V_DIM = 128
HIDDEN = 6144


@triton.jit
def _v_up_fp8_quantize_kernel(
    lat_ptr,  # bf16 [rows, heads, KV], unit stride over KV
    lat_st_m,
    lat_st_h,
    v_ptr,  # bf16 [heads, KV, V], any strides
    v_st_h,
    v_st_k,
    v_st_n,
    codes_ptr,  # e4m3 [rows, heads * V], contiguous
    scale_ptr,  # int32 words of the uint8 R128c4 scale, [ceil(rows / 128) * 128 * heads]
    rows,
    heads,
    KV: tl.constexpr,
    V: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    h = tl.program_id(0)
    m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    n = tl.arange(0, V)
    live = m < rows
    word = r128c4_scale_word_index(m, h, heads)
    if USE_PDL:
        gdc_wait()
    if tl.program_id(1) * BLOCK_M < rows:
        acc = tl.zeros([BLOCK_M, V], dtype=tl.float32)
        for k0 in range(0, KV, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            a = tl.load(
                lat_ptr + m[:, None].to(tl.int64) * lat_st_m + h * lat_st_h + k[None, :],
                mask=live[:, None],
                other=0.0,
            )
            b = tl.load(v_ptr + h * v_st_h + k[:, None] * v_st_k + n[None, :] * v_st_n)
            acc = tl.dot(a, b, acc)
        y = round_bf16(acc)
        codes, scale_word = quantize_k128_ue8m0(y, BLOCK_M)
        tl.store(
            codes_ptr + m[:, None].to(tl.int64) * (heads * V) + h * V + n[None, :],
            codes,
            mask=live[:, None],
        )
        tl.store(scale_ptr + word, tl.where(live, scale_word, 0))
    else:
        tl.store(scale_ptr + word, tl.zeros([BLOCK_M], tl.int32))


def _launch_config(rows: int) -> tuple[int, int, int, int]:
    """``(BLOCK_M, BLOCK_K, num_warps, num_stages)`` for ``rows``.

    Up to 96 rows, 16- or 32-row programs keep at most 192 live CTAs (one wave on 212 SMs) with
    128-wide K tiles; past 96 rows, 64-row programs with 8 warps and 64-wide K tiles stay within
    one wave.
    """
    if rows <= 32:
        return 16, 128, 4, 4
    if rows <= 96:
        return 32, 128, 4, 4
    return 64, 64, 8, 5


def v_up_fp8_quantize(lat: torch.Tensor, v_b_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``fp8_quantize_1x128_packed_ue8m0(bmm(lat, v_b_t) as [rows, heads * V])`` with the R128c4
    layout: e4m3 codes ``[rows, heads * V]`` and the uint8 R128c4 scale (each head's exponent in
    its four K32 slots, rows rounded up to 128, padding rows zero). ``lat`` is bf16
    ``[rows, heads, KV]`` (unit stride over KV), ``v_b_t`` bf16 ``[heads, KV, V]``."""
    rows, heads, kv = lat.shape
    v = v_b_t.shape[2]
    codes = torch.empty((rows, heads * v), dtype=torch.float8_e4m3fn, device=lat.device)
    padded = (rows + SF_TILE_ROWS - 1) // SF_TILE_ROWS * SF_TILE_ROWS
    scale = torch.empty((padded * heads * v // 32,), dtype=torch.uint8, device=lat.device)
    if rows:
        block_m, block_k, warps, stages = _launch_config(rows)
        _v_up_fp8_quantize_kernel[(heads, padded // block_m)](
            lat,
            lat.stride(0),
            lat.stride(1),
            v_b_t,
            v_b_t.stride(0),
            v_b_t.stride(1),
            v_b_t.stride(2),
            codes,
            scale.view(torch.int32),
            rows,
            heads,
            KV=kv,
            V=v,
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            USE_PDL=True,
            num_warps=warps,
            num_stages=stages,
            launch_pdl=True,
        )
    return codes, scale


class MlaVUpFp8BlockScaleLinear(OpWrapper):
    """``cute_dsl_fp8_block_scale_linear(attn, weight, weight_scale)`` of the absorbed MLA's
    output, ``attn[t, h * V:(h + 1) * V] = lat[t, h] @ v_b_t[h]`` rounded to bf16: the per-head V
    up-projection (fp32 accumulation, one bf16 rounding), each head's row quantized as its own
    1x128 block to e4m3 under a power-of-two scale, and the FP8 GEMM against the K128-scaled FP8
    ``weight``; bf16 ``[rows, N_out]`` out.

    ``lat`` is bf16 ``[rows, heads, KV]`` with unit stride over KV; ``v_b_t`` bf16
    ``[heads, KV, V]``, any strides; ``weight`` FP8 ``[N_out, heads * V]`` and ``weight_scale``
    its R128c4 K32 scale (``prepare_weight_scale``). Nothing is mutated.

    Fusion boundary: the V up-projection and activation quantization share one launch; the GEMM
    is ``cute_dsl_mxfp8_gemm_rubin``. The bf16 attention output is not written.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep decode graphs, rows 1/32/64/128: all three launch configs captured",
            spec=dict(rows=128, graph_rows=(1, 32, 64, 128)),
        ),
        Cell(
            why="dep decode eager rows crossing one 128-row scale tile boundary (1..129)",
            spec=dict(rows=129, sweep_rows=(1, 129)),
        ),
    )

    note = """
    Bits: the quantization follows the MXFP8 K128 rule on the rounded per-head product. Because
    accumulation order differs from cuBLAS batched GEMM, elements near a bf16 rounding boundary
    may differ by one e4m3 step while the GEMM output stays within the FP8 linear ULP band of
    ``reference``.

    Not certified: other than 64 heads of a 512-wide latent and V 128; more than 129 rows;
    NaN or infinite inputs.
    """

    def __call__(
        self,
        lat: torch.Tensor,
        v_b_t: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> torch.Tensor:
        codes, scale = v_up_fp8_quantize(lat, v_b_t)
        return torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
            codes, weight, scale, weight_scale, fine_grained_m=True
        )

    def reference(
        self,
        lat: torch.Tensor,
        v_b_t: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> torch.Tensor:
        """The per-head product in fp32 rounded once to bf16, then the FP8 linear's reference."""
        with true_fp32_matmul():
            attn = torch.bmm(lat.transpose(0, 1).float(), v_b_t.float()).transpose(0, 1)
        attn = attn.to(torch.bfloat16).reshape(lat.shape[0], -1)
        return cute_dsl_fp8_block_scale_linear.reference(attn, weight, weight_scale)

    def is_valid(
        self,
        lat: torch.Tensor,
        v_b_t: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> None:
        assert lat.dtype == torch.bfloat16 and lat.dim() == 3 and lat.stride(-1) == 1, (
            f"lat must be 3-D bf16 with unit stride over the latent; got {lat.dtype}, "
            f"{tuple(lat.shape)}, strides {tuple(lat.stride())}"
        )
        assert v_b_t.dtype == torch.bfloat16 and v_b_t.shape[:2] == lat.shape[1:], (
            f"v_b_t must be bf16 [heads, KV, V] matching lat; got {v_b_t.dtype}, "
            f"{tuple(v_b_t.shape)} against lat {tuple(lat.shape)}"
        )
        assert v_b_t.shape[2] == 128 and weight.shape[1] == lat.shape[1] * 128, (
            "each head's output must be one 128-wide quantization block of the weight's K; got "
            f"V {v_b_t.shape[2]}, weight {tuple(weight.shape)}"
        )


mla_v_up_fp8_block_scale_linear = MlaVUpFp8BlockScaleLinear()
