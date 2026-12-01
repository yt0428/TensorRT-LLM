# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake implementations for all native C++ Torch operators of the Mistral Large 4 SM107 TP target.

Covers both the key-sharded DSA histogram top-k ops (``glm_dsa_hist_topk``,
``glm_dsa_hist_shard_meta``) and the persistent whole-layer megakernel ops
(``ml4_megakernel_*``) compiled into ``libth_modeling_v2_mistral_large4.so``.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2._native import namespace_of

_NS = namespace_of(__name__)


def _host_query(qualname: str):
    """Setup queries have no tensors and must run outside tracing."""

    def fake(*args, **kwargs):
        raise NotImplementedError(f"{qualname} is a setup-time query; call it outside tracing")

    return torch.library.register_fake(qualname)(fake)


def register_fakes(namespace: str = _NS) -> None:
    """Register Torch fake kernels for all SM107 TP native ops in ``namespace``."""

    @torch.library.register_fake(f"{namespace}::glm_dsa_hist_topk")
    def _glm_dsa_hist_topk(
        logits: torch.Tensor,
        kv_lens: torch.Tensor,
        out: torch.Tensor,
        comm_buffer: torch.Tensor,
        state: torch.Tensor,
        next_n: int,
        group_size: int,
    ) -> None:
        return None

    @torch.library.register_fake(f"{namespace}::glm_dsa_hist_shard_meta")
    def _glm_dsa_hist_shard_meta(
        kv_lens: torch.Tensor,
        block_table: torch.Tensor,
        shard_ctx: torch.Tensor,
        shard_block_table: torch.Tensor,
        group_size: int,
        rank: int,
        tokens_per_block: int,
    ) -> None:
        return None

    _host_query(f"{namespace}::ml4_megakernel_info")

    @torch.library.register_fake(f"{namespace}::ml4_megakernel_indexer_tmap")
    def _ml4_megakernel_indexer_tmap(pool: torch.Tensor, rows: int, tokens_per_block: int):
        return torch.empty((128,), dtype=torch.uint8, device="cpu")

    @torch.library.register_fake(f"{namespace}::ml4_megakernel_weight_table")
    def _ml4_megakernel_weight_table(params: torch.Tensor, offset: int) -> None:
        return None

    @torch.library.register_fake(f"{namespace}::ml4_megakernel_sm_die_probe")
    def _ml4_megakernel_sm_die_probe(die0_buf: torch.Tensor, die1_buf: torch.Tensor):
        return torch.empty((212, 3), dtype=torch.int64, device=die0_buf.device)

    @torch.library.register_fake(f"{namespace}::ml4_megakernel")
    def _ml4_megakernel(
        params,
        x,
        residual,
        topk,
        block_table,
        kv_lens,
        positions,
        state,
        kv_cache,
        pdl,
        is_leader=False,
    ):
        return torch.empty_like(x), torch.empty_like(residual)


register_fakes()
