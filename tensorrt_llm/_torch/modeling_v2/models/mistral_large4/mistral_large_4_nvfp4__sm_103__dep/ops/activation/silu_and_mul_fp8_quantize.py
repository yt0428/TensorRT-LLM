# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused SwiGLU activation and dynamic 1x128 FP8 quantization with packed UE8M0 scales.

Emits DeepGEMM's MN-major packed ``int32`` UE8M0 scale layout (``use_r128c4_layout=False``),
replacing ``flashinfer_silu_and_mul`` + ``fp8_quantize_1x128_packed_ue8m0`` on the dense layer-0
and shared-expert down projections of the SM103 DEP target.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    fp8_quantize_1x128_packed_ue8m0,
)


class SiluAndMulFp8Quantize(OpWrapper):
    """Fused ``fp8_1x128(silu(x[:, :N]) * x[:, N:])`` into DeepGEMM's MN-major packed UE8M0 layout.

    ``x`` is contiguous bf16 ``[M, 2N]`` with ``N % 16 == 0`` (6144 for shared experts, 24576 for
    dense layer 0). Returns ``(codes, scale)`` where ``codes`` is e4m3 ``[M, N]`` and ``scale`` is
    int32 ``[M, ceil(ceil(N / 128) / 4)]`` with strides ``(1, align(M, 4))``.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep shared expert decode (N=6144, M=4, 128), captured",
            spec=dict(rows=(4, 128), inter=6144, graph=True),
        ),
        Cell(
            why="dep shared expert prefill (N=6144, M=1025), eager",
            spec=dict(rows=(1025,), inter=6144, graph=False),
        ),
        Cell(
            why="dep dense layer 0 decode (N=24576, M=4, 64), captured",
            spec=dict(rows=(4, 64), inter=24576, graph=True),
        ),
        Cell(
            why="dep dense layer 0 prefill (N=24576, M=513), eager",
            spec=dict(rows=(513,), inter=24576, graph=False),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.silu_and_mul_fp8_quantize_1x128_packed_ue8m0(x, None, False)`` for
    DeepGEMM ``fp8_prequantized_swap_ab_gemm`` consumption on SM103.
    """

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.trtllm.silu_and_mul_fp8_quantize_1x128_packed_ue8m0(x, None, False)

    def reference(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gate, up = x.float().chunk(2, dim=-1)
        act = (F.silu(gate) * up).to(torch.bfloat16)
        return fp8_quantize_1x128_packed_ue8m0.reference(act)

    def is_valid(self, x: torch.Tensor) -> None:
        if x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous():
            raise ValueError(
                f"silu_and_mul_fp8_quantize: x must be contiguous 2-D bf16, got {x.dtype} "
                f"{tuple(x.shape)} strides {x.stride()}"
            )
        if x.shape[1] % 32 != 0:
            raise ValueError(
                f"silu_and_mul_fp8_quantize: x.shape[1] must be divisible by 32, got {x.shape[1]}"
            )


silu_and_mul_fp8_quantize = SiluAndMulFp8Quantize()
