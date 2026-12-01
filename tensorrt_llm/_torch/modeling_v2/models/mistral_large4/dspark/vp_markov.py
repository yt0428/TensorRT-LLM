# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Soft-capped vocab-parallel token selection and RNN-Markov block chain for Mistral Large 4.

Extends the shared :class:`VocabParallelHead` with:

* Exact fused tanh soft-capping (``cap * tanh(x / cap)``) inside local shard argmax and
  Gumbel-max sampling reductions, bit-identical to gathered soft-capped CUDA logits;
* :func:`rnn_markov_chain_tokens` — fused vocab-parallel greedy RNN-Markov block chain
  that keeps the rank-dimensional recurrence replicated across TP ranks while sharding
  ``draft_markov_output`` (``[V / tp, rank]``) and fusing soft-cap + bias add + local
  argmax on each shard.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

from tensorrt_llm._torch.distributed import allgather
from tensorrt_llm._torch.speculative.vocab_parallel import (
    _INT32_MAX,
    _LOCAL_BLOCK_V,
    _PAIR_LAYOUT_ARGS,
    _REDUCE_BLOCK_ROWS,
    VocabParallelHead,
    VocabShardedLogits,
    _global_index,
    _gumbel,
    _PairExchange,
    _reduce_pairs_kernel,
    _store_pair,
    argmax_combine,
    tp_pair_exchange,
)
from tensorrt_llm.logger import logger

__all__ = [
    "SoftcapVocabParallelHead",
    "VocabShardedLogits",
    "rnn_markov_chain_tokens",
    "shard_argmax_softcap",
    "tp_pair_exchange",
]


def _softcap_params(softcap: Optional[float]) -> tuple[bool, float, float]:
    """Return ``(has_softcap, inv_cap, cap)`` matching ``torch.tanh(x / cap) * cap``."""
    if softcap is None or softcap == 0.0:
        return False, 1.0, 1.0
    cap_f = float(softcap)
    inv_cap = float(np.float32(1.0) / np.float32(cap_f))
    return True, inv_cap, cap_f


@triton.jit
def _mul_rn_f32(a, b):
    """fp32 product rounded to nearest with subnormals kept, matching torch CUDA kernels."""
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _tanh_softcap_f32(x, inv_cap, cap):
    """Bit-identical to ``torch.tanh(x / cap) * cap`` on fp32 CUDA tensors.

    Triton links libdevice ``tanhf`` with flush-to-zero, so subnormal quotients
    (where ``tanhf`` is the identity) bypass ``libdevice.tanh``.
    """
    y = _mul_rn_f32(x, inv_cap)
    t = tl.where(tl.abs(y) < 1.1754943508222875e-38, y, libdevice.tanh(y))
    return _mul_rn_f32(t, cap)


@triton.jit(do_not_specialize=_PAIR_LAYOUT_ARGS)
def _local_argmax_softcap_kernel(
    x_ptr,
    stride_x,
    n_cols,
    col_base,
    chunk,
    inv_cap,
    cap,
    out_ptr,
    stride_out,
    slot0,
    zero_lo,
    zero_hi,
    HAS_SOFTCAP: tl.constexpr,
    ZERO_WIDTH: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    lo = split * chunk
    hi = tl.minimum(lo + chunk, n_cols)
    offs = tl.arange(0, BLOCK_V)
    x_row = x_ptr + row.to(tl.int64) * stride_x
    best_val = tl.full([BLOCK_V], float("-inf"), tl.float32)
    best_idx = tl.full([BLOCK_V], _INT32_MAX, tl.int32)
    for start in range(lo, hi, BLOCK_V):
        cols = start + offs
        mask = cols < hi
        vals = tl.load(x_row + cols, mask=mask, other=float("-inf")).to(tl.float32)
        if HAS_SOFTCAP:
            vals = tl.where(mask, _tanh_softcap_f32(vals, inv_cap, cap), float("-inf"))
        idx = tl.where(mask, cols, _INT32_MAX)
        best_val, best_idx = argmax_combine(best_val, best_idx, vals, idx)
    val, idx = tl.reduce((best_val, best_idx), 0, argmax_combine)
    _store_pair(
        out_ptr,
        row,
        stride_out,
        slot0 + split,
        val,
        _global_index(idx, col_base),
        zero_lo,
        zero_hi,
        split == 0,
        ZERO_WIDTH,
    )


@triton.jit(do_not_specialize=_PAIR_LAYOUT_ARGS)
def _local_sample_softcap_kernel(
    x_ptr,
    stride_x,
    n_cols,
    col_base,
    chunk,
    temp_ptr,
    seed_ptr,
    offset_ptr,
    greedy_threshold,
    inv_cap,
    cap,
    out_ptr,
    stride_out,
    slot0,
    zero_lo,
    zero_hi,
    HAS_SOFTCAP: tl.constexpr,
    ZERO_WIDTH: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    GROUPS: tl.constexpr = BLOCK_V // 4
    row = tl.program_id(0)
    split = tl.program_id(1)
    lo = split * chunk
    hi = tl.minimum(lo + chunk, n_cols)
    offs_g = tl.arange(0, GROUPS)
    offs_l = tl.arange(0, 4)
    x_row = x_ptr + row.to(tl.int64) * stride_x
    temperature = tl.load(temp_ptr + row).to(tl.float32)
    is_greedy = temperature <= greedy_threshold
    inv_t = 1.0 / tl.where(is_greedy, 1.0, temperature)
    seed = tl.load(seed_ptr + row).to(tl.int64)
    offset = tl.load(offset_ptr + row).to(tl.int64)
    c1 = tl.full([GROUPS], 0, tl.uint32) + (offset & 0xFFFFFFFF).to(tl.uint32)
    c2 = tl.full([GROUPS], 0, tl.uint32) + ((offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    c3 = tl.full([GROUPS], 0, tl.uint32)
    best_val = tl.full([GROUPS, 4], float("-inf"), tl.float32)
    best_idx = tl.full([GROUPS, 4], _INT32_MAX, tl.int32)
    for start in range(lo, hi, BLOCK_V):
        cols = start + offs_g[:, None] * 4 + offs_l[None, :]
        mask = cols < hi
        vals = tl.load(x_row + cols, mask=mask, other=float("-inf")).to(tl.float32)
        if HAS_SOFTCAP:
            vals = tl.where(mask, _tanh_softcap_f32(vals, inv_cap, cap), float("-inf"))
        if not is_greedy:
            counter = ((col_base + start) // 4 + offs_g).to(tl.uint32)
            r0, r1, r2, r3 = tl.philox(seed, counter, c1, c2, c3)
            noise = tl.join(
                tl.join(_gumbel(r0), _gumbel(r2)), tl.join(_gumbel(r1), _gumbel(r3))
            ).reshape([GROUPS, 4])
            vals = vals * inv_t + noise
        idx = tl.where(mask, cols, _INT32_MAX)
        best_val, best_idx = argmax_combine(best_val, best_idx, vals, idx)
    best_val, best_idx = tl.reduce((best_val, best_idx), 1, argmax_combine)
    val, idx = tl.reduce((best_val, best_idx), 0, argmax_combine)
    _store_pair(
        out_ptr,
        row,
        stride_out,
        slot0 + split,
        val,
        _global_index(idx, col_base),
        zero_lo,
        zero_hi,
        split == 0,
        ZERO_WIDTH,
    )


@triton.jit(do_not_specialize=["stride_pairs", "n_slots", "hid_s_row"])
def _rnn_markov_reduce_input_kernel(
    pairs_ptr,
    stride_pairs,
    n_slots,
    anchor_ptr,
    emb_ptr,
    vocab,
    state_ptr,
    hid_ptr,
    hid_s_row,
    out_ptr,
    tokens_ptr,
    stride_tokens,
    step,
    RANK: tl.constexpr,
    HIDDEN: tl.constexpr,
    HID_BLOCK: tl.constexpr,
    FROM_ANCHOR: tl.constexpr,
    HAS_STATE: tl.constexpr,
    BUILD_INPUT: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Fused pair reduction + RNN Markov joint input ``[state | emb(prev) | hidden]``."""
    req = tl.program_id(0).to(tl.int64)
    if FROM_ANCHOR:
        prev = tl.load(anchor_ptr + req).to(tl.int64)
    else:
        slots = tl.arange(0, BLOCK_SLOTS)
        smask = slots < n_slots
        ptrs = pairs_ptr + req * stride_pairs + slots * 2
        vals = tl.load(ptrs, mask=smask, other=float("-inf"))
        gidx = tl.load(ptrs + 1, mask=smask, other=0.0).to(tl.int32)
        gidx = tl.where(smask, gidx, _INT32_MAX)
        _, best = tl.reduce((vals, gidx), 0, argmax_combine)
        prev = best.to(tl.int64)
        tl.store(tokens_ptr + req * stride_tokens + step - 1, prev.to(tl.int32))
    if BUILD_INPUT:
        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < RANK
        valid = (prev >= 0) & (prev < vocab)
        idx = tl.where(valid, prev, 0)
        emb = tl.load(emb_ptr + idx * RANK + offs_r, mask=mask_r, other=0.0)
        emb = tl.where(valid, emb, tl.zeros_like(emb))
        out = out_ptr + req * (2 * RANK + HIDDEN)
        if HAS_STATE:
            state = tl.load(state_ptr + req * RANK + offs_r, mask=mask_r, other=0.0)
        else:
            state = tl.zeros_like(emb)
        tl.store(out + offs_r, state, mask=mask_r)
        tl.store(out + RANK + offs_r, emb, mask=mask_r)
        for c in tl.static_range(0, HIDDEN, HID_BLOCK):
            hd = c + tl.arange(0, HID_BLOCK)
            hmask = hd < HIDDEN
            tl.store(
                out + 2 * RANK + hd,
                tl.load(hid_ptr + req * hid_s_row + hd, mask=hmask, other=0.0),
                mask=hmask,
            )


@triton.jit(do_not_specialize=_PAIR_LAYOUT_ARGS)
def _rnn_markov_add_local_argmax_kernel(
    base_ptr,
    stride_base,
    n_cols,
    col_base,
    chunk,
    bias_ptr,
    stride_bias,
    biased_ptr,
    stride_biased,
    inv_cap,
    cap,
    out_ptr,
    stride_out,
    slot0,
    zero_lo,
    zero_hi,
    HAS_SOFTCAP: tl.constexpr,
    STORE_BIASED: tl.constexpr,
    ZERO_WIDTH: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Fused optional soft-cap + Markov bias add + local argmax reduction."""
    req = tl.program_id(0)
    split = tl.program_id(1)
    lo = split * chunk
    hi = tl.minimum(lo + chunk, n_cols)
    offs = tl.arange(0, BLOCK_V)
    base_row = base_ptr + req.to(tl.int64) * stride_base
    bias_row = bias_ptr + req.to(tl.int64) * stride_bias
    biased_row = biased_ptr + req.to(tl.int64) * stride_biased
    best_val = tl.full([BLOCK_V], float("-inf"), tl.float32)
    best_idx = tl.full([BLOCK_V], _INT32_MAX, tl.int32)
    for start in range(lo, hi, BLOCK_V):
        cols = start + offs
        mask = cols < hi
        base = tl.load(base_row + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            base = _tanh_softcap_f32(base, inv_cap, cap)
        bias = tl.load(bias_row + cols, mask=mask, other=0.0).to(tl.float32)
        summed = base + bias
        if STORE_BIASED:
            tl.store(biased_row + cols, summed, mask=mask)
        vals = tl.where(mask, summed, float("-inf"))
        idx = tl.where(mask, cols, _INT32_MAX)
        best_val, best_idx = argmax_combine(best_val, best_idx, vals, idx)
    val, idx = tl.reduce((best_val, best_idx), 0, argmax_combine)
    _store_pair(
        out_ptr,
        req,
        stride_out,
        slot0 + split,
        val,
        _global_index(idx, col_base),
        zero_lo,
        zero_hi,
        split == 0,
        ZERO_WIDTH,
    )


def _select_tokens_softcap(
    kernel,
    local: torch.Tensor,
    extra_args: tuple,
    col_base: int,
    exchange: _PairExchange,
    out_dtype: torch.dtype,
    softcap: Optional[float] = None,
) -> torch.Tensor:
    assert local.dim() == 2 and local.stride(-1) == 1
    rows, n_cols = local.shape
    has_softcap, inv_cap, cap = _softcap_params(softcap)
    layout = exchange.layout(rows, n_cols, local.device)
    if rows > 0:
        kernel[(rows, layout.splits)](
            local,
            local.stride(0),
            n_cols,
            col_base,
            layout.chunk,
            *extra_args,
            inv_cap,
            cap,
            layout.buffer,
            layout.buffer.stride(0),
            layout.slot0,
            layout.zero_lo,
            layout.zero_hi,
            HAS_SOFTCAP=has_softcap,
            ZERO_WIDTH=layout.zero_width,
            BLOCK_V=_LOCAL_BLOCK_V,
            num_warps=8,
            enable_fp_fusion=not has_softcap,
        )
    pairs, n_slots = exchange.exchange(layout)
    out = torch.empty((rows,), dtype=out_dtype, device=local.device)
    if rows > 0:
        _reduce_pairs_kernel[(triton.cdiv(rows, _REDUCE_BLOCK_ROWS),)](
            pairs,
            pairs.stride(0),
            rows,
            n_slots,
            out,
            BLOCK_ROWS=_REDUCE_BLOCK_ROWS,
            BLOCK_SLOTS=triton.next_power_of_2(n_slots),
            num_warps=4,
        )
    return out


def shard_argmax_softcap(
    local: torch.Tensor,
    col_base: int,
    exchange: _PairExchange,
    out_dtype: torch.dtype = torch.int64,
    softcap: Optional[float] = None,
) -> torch.Tensor:
    """Global argmax over vocab shard logits ``[rows, shard]`` with optional exact soft-cap."""
    return _select_tokens_softcap(
        _local_argmax_softcap_kernel,
        local,
        (),
        col_base,
        exchange,
        out_dtype,
        softcap=softcap,
    )


def _default_rnn_markov_gate(
    joint: torch.Tensor, state: Optional[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    gate, candidate, emitted = joint.chunk(3, dim=-1)
    if state is None:
        state = torch.zeros_like(gate)
    gate = torch.sigmoid(gate)
    return gate * state + (1 - gate) * torch.tanh(candidate), torch.tanh(emitted)


def _default_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
) -> torch.Tensor:
    return F.linear(x, weight, bias)


def rnn_markov_chain_tokens(
    block_logits: torch.Tensor,
    first_prev_tokens: torch.Tensor,
    hidden_states: torch.Tensor,
    markov_embedding: torch.Tensor,
    markov_joint: torch.Tensor,
    markov_joint_bias: torch.Tensor,
    markov_output_rows: torch.Tensor,
    col_base: int,
    exchange: _PairExchange,
    *,
    softcap: Optional[float] = None,
    biased_out: Optional[torch.Tensor] = None,
    need_final_tokens: bool = True,
    linear_fn: Optional[
        Callable[[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor]
    ] = None,
    gate_fn: Optional[
        Callable[[torch.Tensor, Optional[torch.Tensor]], tuple[torch.Tensor, torch.Tensor]]
    ] = None,
) -> torch.Tensor:
    """Vocab-parallel greedy RNN-Markov block chain over shard block logits.

    Args:
        block_logits: ``[B, K, n_cols]`` shard block logits (unit vocab stride), raw
            bf16 with ``softcap`` or pre-capped fp32 with ``softcap=None``.
        first_prev_tokens: ``[B]`` anchor token ids.
        hidden_states: ``[B, K, hidden]`` draft backbone hidden states.
        markov_embedding: ``[vocab, rank]`` contiguous token embedding table.
        markov_joint: ``[3 * rank, hidden + 2 * rank]`` recurrent joint weight.
        markov_joint_bias: ``[3 * rank]`` recurrent joint bias.
        markov_output_rows: ``[n_cols, rank]`` this rank's vocab rows of
            ``draft_markov_output``.
        col_base: global vocab id of column 0.
        exchange: the TP pair exchange.
        softcap: optional tanh soft-cap applied to ``block_logits`` before adding the
            Markov bias.
        biased_out: optional ``[B, K, n_cols]`` float32 destination for biased shard logits.
        need_final_tokens: when False (caller only consumes ``biased_out``), skips the
            final pair exchange and reduction after step ``K - 1``.
        linear_fn: optional ``(x, weight, bias) -> y`` linear callable.
        gate_fn: optional ``(joint, state) -> (new_state, emitted)`` callable.

    Returns:
        ``[B, K]`` int32 draft tokens (column ``K - 1`` is undefined when
        ``need_final_tokens=False``).
    """
    num_reqs, block_size, n_cols = block_logits.shape
    device = block_logits.device
    tokens = torch.empty((num_reqs, block_size), dtype=torch.int32, device=device)
    if num_reqs == 0 or block_size == 0:
        return tokens
    assert markov_embedding.is_contiguous() and block_logits.stride(-1) == 1
    vocab, rank = markov_embedding.shape
    hidden_dim = hidden_states.shape[-1]
    has_softcap, inv_cap, cap = _softcap_params(softcap)
    lin = _default_linear if linear_fn is None else linear_fn
    gate = _default_rnn_markov_gate if gate_fn is None else gate_fn

    joint_in = hidden_states.new_empty((num_reqs, 2 * rank + hidden_dim))
    layout = exchange.layout(num_reqs, n_cols, device)
    hid_block = min(2048, triton.next_power_of_2(hidden_dim))
    block_r = triton.next_power_of_2(rank)
    state: Optional[torch.Tensor] = None
    pairs: torch.Tensor = first_prev_tokens
    n_slots = 1
    total_steps = block_size + (1 if need_final_tokens else 0)
    for step in range(total_steps):
        build_input = step < block_size
        step_hidden = hidden_states[:, step] if build_input else hidden_states[:, 0]
        _rnn_markov_reduce_input_kernel[(num_reqs,)](
            pairs,
            pairs.stride(0) if step > 0 else 0,
            n_slots,
            first_prev_tokens,
            markov_embedding,
            vocab,
            state if state is not None else joint_in,
            step_hidden,
            step_hidden.stride(0),
            joint_in,
            tokens,
            tokens.stride(0),
            step,
            RANK=rank,
            HIDDEN=hidden_dim,
            HID_BLOCK=hid_block,
            FROM_ANCHOR=step == 0,
            HAS_STATE=state is not None,
            BUILD_INPUT=build_input,
            BLOCK_SLOTS=triton.next_power_of_2(n_slots),
            BLOCK_R=block_r,
            num_warps=4,
        )
        if not build_input:
            break
        joint = lin(joint_in, markov_joint, markov_joint_bias)
        state, emitted = gate(joint, state)
        local_bias = lin(emitted, markov_output_rows, None)
        step_logits = block_logits[:, step]
        step_biased = step_logits if biased_out is None else biased_out[:, step]
        _rnn_markov_add_local_argmax_kernel[(num_reqs, layout.splits)](
            step_logits,
            step_logits.stride(0),
            n_cols,
            col_base,
            layout.chunk,
            local_bias,
            local_bias.stride(0),
            step_biased,
            step_biased.stride(0),
            inv_cap,
            cap,
            layout.buffer,
            layout.buffer.stride(0),
            layout.slot0,
            layout.zero_lo,
            layout.zero_hi,
            HAS_SOFTCAP=has_softcap,
            STORE_BIASED=biased_out is not None,
            ZERO_WIDTH=layout.zero_width,
            BLOCK_V=_LOCAL_BLOCK_V,
            num_warps=8,
            enable_fp_fusion=not has_softcap,
        )
        if step + 1 < total_steps:
            pairs, n_slots = exchange.exchange(layout)
    return tokens


class SoftcapVocabParallelHead(VocabParallelHead):
    """``VocabParallelHead`` with exact fused tanh soft-capping and RNN-Markov drafting.

    Args:
        lm_head: an ``LMHead`` for which :meth:`VocabParallelHead.supports` holds.
        softcap: optional final-logit tanh soft-cap (``cap * tanh(x / cap)``) applied
            to logits before selection or gathering.
        gather_fn: optional ``(local: Tensor) -> Tensor`` override to materialize
            full-vocab float32 (already soft-capped) logits on fallback paths.
    """

    def __init__(
        self,
        lm_head: object,
        *,
        softcap: Optional[float] = None,
        gather_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        super().__init__(lm_head)
        self.softcap: Optional[float] = float(softcap) if softcap else None
        self._gather_fn = gather_fn
        self._last_local_hidden: Optional[torch.Tensor] = None
        if self.softcap is not None:
            logger.info(
                f"Softcap vocab-parallel LM-head token selection: "
                f"tp={lm_head.mapping.tp_size}, shard={self.shard_width}, "
                f"vocab={self.vocab_size}, softcap={self.softcap}"
            )

    @property
    def exchange(self) -> _PairExchange:
        """The TP pair exchange backing this vocab-parallel head."""
        return self._exchange

    def local_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's ``[rows, shard]`` logits; remembers ``hidden_states`` for RNN-Markov."""
        self._last_local_hidden = hidden_states
        return self.lm_head.apply_linear(hidden_states, self.lm_head.bias)

    def consume_last_local_hidden(self) -> Optional[torch.Tensor]:
        """Return and clear the hidden states passed to the preceding :meth:`local_logits` call."""
        hidden = self._last_local_hidden
        self._last_local_hidden = None
        return hidden

    def shard_logits(self, hidden_states: torch.Tensor) -> VocabShardedLogits:
        """This rank's target logits of ``hidden_states``, wrapped for a spec worker."""
        local = self.lm_head.apply_linear(hidden_states, self.lm_head.bias)
        return VocabShardedLogits(self, local)

    def gather_logits(self, local: torch.Tensor) -> torch.Tensor:
        """The gathered ``[rows, vocab]`` float32 (optionally soft-capped) logits."""
        if self._gather_fn is not None:
            return self._gather_fn(local)
        logits = allgather(local, self.lm_head.mapping, dim=-1).float()
        if self.softcap is not None:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        return logits

    def argmax(self, local: torch.Tensor, out_dtype: torch.dtype = torch.int64) -> torch.Tensor:
        """Global argmax over the vocab of shard logits ``[rows, shard]``."""
        if self.softcap is None:
            return super().argmax(local, out_dtype=out_dtype)
        return shard_argmax_softcap(
            local, self.col_base, self._exchange, out_dtype, softcap=self.softcap
        )

    def sample(
        self,
        local: torch.Tensor,
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        greedy_threshold: float,
    ) -> torch.Tensor:
        """One temperature-only draw per row of shard logits ``[rows, shard]``."""
        if self.softcap is None:
            return super().sample(local, temperatures, seeds, offsets, greedy_threshold)
        return _select_tokens_softcap(
            _local_sample_softcap_kernel,
            local,
            (temperatures, seeds, offsets, float(greedy_threshold)),
            self.col_base,
            self._exchange,
            torch.int64,
            softcap=self.softcap,
        )

    def rnn_markov_tokens(
        self,
        local_block: torch.Tensor,
        first_prev_tokens: torch.Tensor,
        hidden_states: torch.Tensor,
        markov_embedding: torch.Tensor,
        markov_joint: torch.Tensor,
        markov_joint_bias: torch.Tensor,
        markov_output: torch.Tensor,
        *,
        linear_fn: Optional[
            Callable[[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor]
        ] = None,
        gate_fn: Optional[
            Callable[[torch.Tensor, Optional[torch.Tensor]], tuple[torch.Tensor, torch.Tensor]]
        ] = None,
    ) -> torch.Tensor:
        """Greedy DSpark RNN-Markov block draft tokens from shard block logits."""
        w_out_rows = (
            markov_output
            if markov_output.shape[0] == self.shard_width
            else markov_output[self.col_base : self.col_base + self.shard_width]
        )
        return rnn_markov_chain_tokens(
            local_block,
            first_prev_tokens,
            hidden_states,
            markov_embedding,
            markov_joint,
            markov_joint_bias,
            w_out_rows,
            self.col_base,
            self._exchange,
            softcap=self.softcap,
            linear_fn=linear_fn,
            gate_fn=gate_fn,
        )
