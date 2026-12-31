# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 FP8 block-scale linear on prequantized R128c4 UE8M0 activations."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.cute_dsl_fp8_block_scale_linear import (  # noqa: E501
    _weight_scales,
)

#: DEP FP8 projections fed prequantized R128c4 FP8 activations by SM107 DEP Targets.
DEP_PREQUANT_PROJECTIONS = (
    ("dep wq (q_proj, 64 heads x 128)", 8192, 6144),
    ("dep wo (o_proj, 64 heads x 128)", 6144, 8192),
    ("dep dense layer-0 gate_up (2 x 24576)", 49152, 6144),
    ("dep dense layer-0 down (24576)", 6144, 24576),
    ("dep shared-expert gate_up (2 x 6144)", 12288, 6144),
    ("dep shared-expert down (6144)", 6144, 6144),
)

_PREQUANT_ROWS = (1, 13, 64, 129, 512, 2048)
_LARGE_ROWS = (16, 129, 512)


class CuteDslFp8PrequantLinear(OpWrapper):
    """Apply FP8 weights with R128c4 UE8M0 scales to prequantized R128c4 FP8 activations.

    ``codes`` is contiguous 2-D ``float8_e4m3fn`` ``[M, K]`` and ``scale`` is the contiguous
    1-D ``uint8`` R128c4 UE8M0 scale buffer of length ``ceil(M / 128) * 128 * (K / 32)``
    emitted by ``fused_add_rmsnorm_*_quantize``, ``silu_and_mul_fp8_quantize``, or
    ``v_up_fp8_quantize_into``. ``weight`` is contiguous ``float8_e4m3fn`` ``[N, K]`` and
    ``weight_scale`` is its R128c4 ``uint8`` scale buffer from ``prepare_weight_scale``.
    Returns contiguous ``bfloat16`` ``[M, N]``.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = tuple(
        Cell(f"SM107 DEP prequant {name}, M={m}", dict(m=m, n=n, k=k))
        for name, n, k in DEP_PREQUANT_PROJECTIONS
        for m in (_LARGE_ROWS if (n >= 49152 or k >= 24576) else _PREQUANT_ROWS)
    )

    note = """
    Sourcing tier 1: ``torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin`` with ``fine_grained_m=True``.
    Both ``scale`` and ``weight_scale`` use the R128c4 swizzled uint8 UE8M0 layout with K32 scale
    columns (replicated across the four K32 slots of each K128 quantization group).
    """

    def __call__(
        self,
        codes: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> torch.Tensor:
        return torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
            codes, weight, scale, weight_scale, fine_grained_m=True
        )

    def reference(
        self,
        codes: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> torch.Tensor:
        m, k = codes.shape
        n = weight.shape[0]
        activation = codes.float() * _weight_scales(scale, m, k).repeat_interleave(32, dim=1)
        weights = weight.float() * _weight_scales(weight_scale, n, k).repeat_interleave(32, dim=1)
        with true_fp32_matmul():
            output = activation @ weights.t()
        return output.to(torch.bfloat16)

    def is_valid(
        self,
        codes: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> None:
        if codes.dim() != 2 or codes.dtype != torch.float8_e4m3fn or not codes.is_contiguous():
            raise ValueError(
                f"cute_dsl_fp8_prequant_linear: codes must be contiguous 2-D fp8_e4m3fn, "
                f"got {codes.dtype} {tuple(codes.shape)}"
            )
        if weight.dim() != 2 or weight.dtype != torch.float8_e4m3fn or not weight.is_contiguous():
            raise ValueError(
                f"cute_dsl_fp8_prequant_linear: weight must be contiguous 2-D fp8_e4m3fn, "
                f"got {weight.dtype} {tuple(weight.shape)}"
            )
        m, k = codes.shape
        n, k_w = weight.shape
        if m == 0 or k != k_w or k % 128 != 0 or n % 128 != 0:
            raise ValueError(
                f"cute_dsl_fp8_prequant_linear: incompatible shapes codes={tuple(codes.shape)}, "
                f"weight={tuple(weight.shape)} (requires M > 0, matching K, 128-aligned N, K)"
            )
        if scale.dtype != torch.uint8 or not scale.is_contiguous():
            raise ValueError(
                f"cute_dsl_fp8_prequant_linear: scale must be contiguous uint8 R128c4, "
                f"got {scale.dtype}"
            )
        expected_act_scale = ((m + 127) // 128 * 128) * (k // 32)
        if scale.numel() != expected_act_scale:
            raise ValueError(
                f"cute_dsl_fp8_prequant_linear: scale has {scale.numel()} elements, "
                f"expected {expected_act_scale} for codes {tuple(codes.shape)}"
            )
        if weight_scale.dtype != torch.uint8 or not weight_scale.is_contiguous():
            raise ValueError(
                f"cute_dsl_fp8_prequant_linear: weight_scale must be contiguous uint8 R128c4, "
                f"got {weight_scale.dtype}"
            )
        expected_w_scale = ((n + 127) // 128 * 128) * (k // 32)
        if weight_scale.numel() != expected_w_scale:
            raise ValueError(
                f"cute_dsl_fp8_prequant_linear: weight_scale has {weight_scale.numel()} elements, "
                f"expected {expected_w_scale} for weight {tuple(weight.shape)}"
            )


cute_dsl_fp8_prequant_linear = CuteDslFp8PrequantLinear()
