# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-level DSpark worker, vocab-parallel soft-cap RNN-Markov, and context kernels."""

from .ctx_kernels import compute_gen_ctx_positions, prepare_next_new_tokens, scatter_context_latents
from .vp_markov import (
    SoftcapVocabParallelHead,
    VocabShardedLogits,
    rnn_markov_chain_tokens,
    shard_argmax_softcap,
    tp_pair_exchange,
)
from .worker import MistralLarge4DSparkWorker

__all__ = [
    "MistralLarge4DSparkWorker",
    "SoftcapVocabParallelHead",
    "VocabShardedLogits",
    "compute_gen_ctx_positions",
    "prepare_next_new_tokens",
    "rnn_markov_chain_tokens",
    "scatter_context_latents",
    "shard_argmax_softcap",
    "tp_pair_exchange",
]
