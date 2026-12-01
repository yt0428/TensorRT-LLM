# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Behavioral tests for Mistral Large 4 DSpark vocab-parallel soft-cap/RNN-Markov and
context-scatter/tail kernels (`dspark/vp_markov.py`, `dspark/ctx_kernels.py`)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import triton

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.dspark import ctx_kernels, vp_markov
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dspark import draft_ops
from tensorrt_llm._torch.speculative import vocab_parallel as vp

_IS_SM107 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)
_requires_sm107 = pytest.mark.skipif(not _IS_SM107, reason="requires VR200/SM107")

VOCAB = 204800
SOFTCAP = 30.0
HIDDEN = 6144
MARKOV_RANK = 512


@pytest.mark.cpu_only
def test_softcap_vocab_parallel_head_cpu_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    """Softcap parameter math, local-hidden handoff, gather fallback, and RNN-Markov slicing."""
    assert vp_markov._softcap_params(None) == (False, 1.0, 1.0)
    assert vp_markov._softcap_params(0.0) == (False, 1.0, 1.0)
    has_sc, inv_cap, cap = vp_markov._softcap_params(SOFTCAP)
    assert has_sc and cap == SOFTCAP and inv_cap == pytest.approx(1.0 / SOFTCAP, rel=1e-6)

    head = object.__new__(vp_markov.SoftcapVocabParallelHead)
    head.softcap = SOFTCAP
    head.col_base = 8
    head.shard_width = 4
    head._exchange = object()
    head._last_local_hidden = None
    head._gather_fn = None
    head.lm_head = SimpleNamespace(
        bias=None,
        mapping=SimpleNamespace(tp_size=2),
        apply_linear=lambda x, bias: x[:, :4],
    )

    h = torch.randn(2, 6)
    local = head.local_logits(h)
    assert local.shape == (2, 4)
    assert head.consume_last_local_hidden() is h
    assert head.consume_last_local_hidden() is None

    monkeypatch.setattr(
        vp_markov, "allgather", lambda t, mapping, dim=-1: torch.cat([t, t], dim=dim)
    )
    gathered = head.gather_logits(local)
    expected = torch.tanh(torch.cat([local, local], dim=-1).float() / SOFTCAP) * SOFTCAP
    torch.testing.assert_close(gathered, expected)

    custom = torch.zeros(2, 8)
    head._gather_fn = lambda t: custom
    assert head.gather_logits(local) is custom

    seen = {}

    def fake_chain(block_logits, anchors, hidden, emb, joint, jbias, out_rows, col_base, ex, **kw):
        seen["out_rows"] = out_rows
        seen["col_base"] = col_base
        seen["softcap"] = kw["softcap"]
        return torch.zeros(2, 3, dtype=torch.int32)

    monkeypatch.setattr(vp_markov, "rnn_markov_chain_tokens", fake_chain)
    full_out_w = torch.arange(64).reshape(16, 4)
    tokens = head.rnn_markov_tokens(
        torch.zeros(2, 3, 4),
        torch.zeros(2, dtype=torch.int64),
        torch.zeros(2, 3, 6),
        torch.zeros(16, 4),
        torch.zeros(12, 14),
        torch.zeros(12),
        full_out_w,
    )
    assert tokens.shape == (2, 3)
    assert torch.equal(seen["out_rows"], full_out_w[8:12])
    assert seen["col_base"] == 8 and seen["softcap"] == SOFTCAP


@_requires_sm107
@pytest.mark.parametrize("tp_size", [4, 8, 16])
def test_vp_softcap_argmax_and_rnn_markov_gpu(tp_size: int) -> None:
    """Single-GPU TP-simulated bitwise verification of soft-cap argmax and RNN-Markov chain."""
    shard = VOCAB // tp_size
    rows = 4
    gen = torch.Generator(device="cuda").manual_seed(1000 + tp_size)
    full = (torch.randn(rows, VOCAB, device="cuda", generator=gen) * 8.0).to(torch.bfloat16)
    # Saturation tie across ranks on row 0: both cap to 30.0, lower global index must win.
    full[0, :] = 0.0
    full[0, 123] = 300.0
    full[0, VOCAB - 123] = 400.0

    has_sc, inv_cap, cap = vp_markov._softcap_params(SOFTCAP)
    bufs = []
    n_slots = 0
    for r in range(tp_size):
        ex = vp._PairExchange(None, tp_size, r)
        layout = ex.layout(rows, shard, full.device)
        local = full[:, r * shard : (r + 1) * shard].contiguous()
        vp_markov._local_argmax_softcap_kernel[(rows, layout.splits)](
            local,
            local.stride(0),
            shard,
            r * shard,
            layout.chunk,
            inv_cap,
            cap,
            layout.buffer,
            layout.buffer.stride(0),
            layout.slot0,
            layout.zero_lo,
            layout.zero_hi,
            HAS_SOFTCAP=has_sc,
            ZERO_WIDTH=layout.zero_width,
            BLOCK_V=vp._LOCAL_BLOCK_V,
            num_warps=8,
            enable_fp_fusion=False,
        )
        bufs.append(layout.buffer)
        n_slots = tp_size * layout.splits
    summed = torch.stack(bufs, dim=0).sum(dim=0)
    out = torch.empty((rows,), dtype=torch.int64, device="cuda")
    vp._reduce_pairs_kernel[(triton.cdiv(rows, vp._REDUCE_BLOCK_ROWS),)](
        summed,
        summed.stride(0),
        rows,
        n_slots,
        out,
        BLOCK_ROWS=vp._REDUCE_BLOCK_ROWS,
        BLOCK_SLOTS=triton.next_power_of_2(n_slots),
        num_warps=4,
    )
    expected = torch.argmax(torch.tanh(full.float() / SOFTCAP) * SOFTCAP, dim=-1)
    assert torch.equal(out, expected) and int(out[0]) == 123

    # Full-vocab (204800, rank=512) simulated TP RNN-Markov block chain matches unsharded reference.
    bsz, block_k = 2, 3
    raw_block = (torch.randn(bsz, block_k, VOCAB, device="cuda", generator=gen) * 3.0).to(
        torch.bfloat16
    )
    anchors = torch.tensor([42, -1], device="cuda", dtype=torch.int64)
    hidden = (torch.randn(bsz, block_k, HIDDEN, device="cuda", generator=gen) * 0.2).to(
        torch.bfloat16
    )
    emb_w = (torch.randn(VOCAB, MARKOV_RANK, device="cuda", generator=gen) * 0.1).to(torch.bfloat16)
    joint_w = (
        torch.randn(3 * MARKOV_RANK, HIDDEN + 2 * MARKOV_RANK, device="cuda", generator=gen) * 0.05
    ).to(torch.bfloat16)
    joint_b = (torch.randn(3 * MARKOV_RANK, device="cuda", generator=gen) * 0.05).to(torch.bfloat16)
    out_w = (torch.randn(VOCAB, MARKOV_RANK, device="cuda", generator=gen) * 0.1).to(torch.bfloat16)

    base_ref = torch.tanh(raw_block.float() / SOFTCAP) * SOFTCAP
    prev = anchors.clone()
    state = None
    ref_tokens = torch.empty((bsz, block_k), dtype=torch.int32, device="cuda")
    for step in range(block_k):
        jin = draft_ops.triton_markov_input(prev, emb_w, state, hidden[:, step])
        joint = F.linear(jin, joint_w, joint_b)
        state, emitted = draft_ops.triton_markov_gate(joint, state)
        bias = F.linear(emitted, out_w)
        prev = draft_ops.triton_markov_logits(base_ref[:, step], bias)
        ref_tokens[:, step] = prev.to(torch.int32)

    rank_states: list[torch.Tensor | None] = [None] * tp_size
    rank_tokens = [
        torch.empty((bsz, block_k), dtype=torch.int32, device="cuda") for _ in range(tp_size)
    ]
    rank_joint_in = [hidden.new_empty((bsz, 2 * MARKOV_RANK + HIDDEN)) for _ in range(tp_size)]
    rank_layouts = [
        vp._PairExchange(None, tp_size, r).layout(bsz, shard, hidden.device) for r in range(tp_size)
    ]
    pairs = anchors
    n_slots = 1
    for step in range(block_k + 1):
        build_input = step < block_k
        step_hid = hidden[:, step] if build_input else hidden[:, 0]
        round_bufs = []
        for r in range(tp_size):
            vp_markov._rnn_markov_reduce_input_kernel[(bsz,)](
                pairs,
                pairs.stride(0) if step > 0 else 0,
                n_slots,
                anchors,
                emb_w,
                VOCAB,
                rank_states[r] if rank_states[r] is not None else rank_joint_in[r],
                step_hid,
                step_hid.stride(0),
                rank_joint_in[r],
                rank_tokens[r],
                rank_tokens[r].stride(0),
                step,
                RANK=MARKOV_RANK,
                HIDDEN=HIDDEN,
                HID_BLOCK=2048,
                FROM_ANCHOR=step == 0,
                HAS_STATE=rank_states[r] is not None,
                BUILD_INPUT=build_input,
                BLOCK_SLOTS=triton.next_power_of_2(n_slots),
                BLOCK_R=MARKOV_RANK,
                num_warps=4,
            )
            if not build_input:
                continue
            joint = F.linear(rank_joint_in[r], joint_w, joint_b)
            rank_states[r], emitted = draft_ops.triton_markov_gate(joint, rank_states[r])
            local_bias = F.linear(emitted, out_w[r * shard : (r + 1) * shard].contiguous())
            step_logits = raw_block[:, step, r * shard : (r + 1) * shard].contiguous()
            layout = rank_layouts[r]
            vp_markov._rnn_markov_add_local_argmax_kernel[(bsz, layout.splits)](
                step_logits,
                step_logits.stride(0),
                shard,
                r * shard,
                layout.chunk,
                local_bias,
                local_bias.stride(0),
                step_logits,
                step_logits.stride(0),
                inv_cap,
                cap,
                layout.buffer,
                layout.buffer.stride(0),
                layout.slot0,
                layout.zero_lo,
                layout.zero_hi,
                HAS_SOFTCAP=has_sc,
                STORE_BIASED=False,
                ZERO_WIDTH=layout.zero_width,
                BLOCK_V=vp._LOCAL_BLOCK_V,
                num_warps=8,
                enable_fp_fusion=False,
            )
            round_bufs.append(layout.buffer)
        if build_input:
            pairs = torch.stack(round_bufs, dim=0).sum(dim=0)
            n_slots = tp_size * rank_layouts[0].splits
    for r in range(tp_size):
        assert torch.equal(rank_tokens[r], ref_tokens)


@_requires_sm107
def test_ctx_scatter_and_tail_kernels_gpu() -> None:
    """`scatter_context_latents`, `compute_gen_ctx_positions` and `prepare_next_new_tokens`
    match plain PyTorch bitwise, including CUDA-graph replay."""
    n_tok, n_layers, dim, page_size = 12, 3, 576, 64
    gen = torch.Generator(device="cuda").manual_seed(77)
    latent = torch.randn(n_tok, n_layers, dim, device="cuda", generator=gen).to(torch.bfloat16)
    pools = [
        torch.full((8, 1, 1, page_size, dim), float("nan"), dtype=torch.bfloat16, device="cuda")
        for _ in range(n_layers)
    ]
    ref_pools = [p.clone() for p in pools]
    pool_ptrs = torch.tensor([p.data_ptr() for p in pools], dtype=torch.int64, device="cuda")
    table = torch.tensor([[2, 5, 1, 0], [6, 3, 7, 4]], dtype=torch.int32, device="cuda")
    rows = torch.tensor([0] * 6 + [1] * 6, dtype=torch.int64, device="cuda")
    positions = torch.tensor(
        [0, 63, 64, 127, 128, 130, 5, 63, 64, 120, 128, 191], dtype=torch.int64, device="cuda"
    )
    ctx_kernels.scatter_context_latents(latent, pools, pool_ptrs, rows, positions, table, page_size)
    for t in range(n_tok):
        page = int(table[int(rows[t]), int(positions[t]) // page_size])
        off = int(positions[t]) % page_size
        for layer in range(n_layers):
            ref_pools[layer][page, 0, 0, off] = latent[t, layer]
    for got, want in zip(pools, ref_pools):
        torch.testing.assert_close(got, want, rtol=0.0, atol=0.0, equal_nan=True)

    slots = torch.tensor([2, 0, 3], dtype=torch.int64, device="cuda")
    ctx_len = torch.tensor([10, 20, 30, 40], dtype=torch.int64, device="cuda")
    got_pos = ctx_kernels.compute_gen_ctx_positions(slots, ctx_len, 4)
    want_pos = (ctx_len[slots, None] + torch.arange(4, device="cuda")).reshape(-1)
    assert torch.equal(got_pos, want_pos)

    accepted = torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23]], dtype=torch.int32, device="cuda")
    next_draft = torch.tensor([[100, 101, 102], [200, 201, 202]], dtype=torch.int32, device="cuda")
    num_acc = torch.tensor([1, 4], dtype=torch.int32, device="cuda")
    ctx_kernels.prepare_next_new_tokens(accepted, next_draft, num_acc, 2)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        nxt = ctx_kernels.prepare_next_new_tokens(accepted, next_draft, num_acc, 2)
    num_acc.copy_(torch.tensor([3, 2], dtype=torch.int32))
    graph.replay()
    expected_nxt = torch.tensor(
        [[12, 100, 101, 102], [21, 200, 201, 202]], dtype=torch.int32, device="cuda"
    )
    assert torch.equal(nxt, expected_nxt)
