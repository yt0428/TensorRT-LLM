# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU config/math tests and SM103 GPU tests for single-launch fused Indexer Q (`ml4_ix_q_fused`)."""

from __future__ import annotations

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__tp.ops.gemm.ml4_ix_q_fused import (  # noqa: E501
    DEFAULT_CONFIG,
    HEAD_DIM,
    HEADS,
    K_IN,
    N_OUT,
    N_TILES,
    ROPE_DIM,
    IxQFusedConfig,
    exact_log_bf16_host,
    get_config,
    ml4_ix_q_fused,
    serves,
    smem_bytes,
    tmem_cols,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__tp.ops.gemm.ml4_mx_gemv import (  # noqa: E501
    prepare_r128c4_weight_scale,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying  # noqa: E402,F401

_IS_SM103 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)
_requires_sm103 = pytest.mark.skipif(not _IS_SM103, reason="requires GB300/SM103")


@pytest.mark.cpu_only
def test_ix_q_fused_sm103_config_and_log_helper() -> None:
    """Default config fits in one GB300 wave (128 <= 152 SMs) and Cody-Waite log matches math.log."""
    cfg = get_config()
    assert cfg is not None and cfg == DEFAULT_CONFIG
    assert N_TILES * cfg.split <= 152
    assert smem_bytes(cfg) <= 220 * 1024
    assert tmem_cols(cfg.ring, 48 // cfg.split, cfg.a_tmem) <= 512
    for m in (1, 4):
        assert serves(m)
    assert not serves(5)
    assert serves(8, cfg=DEFAULT_CONFIG)
    assert not serves(9, cfg=DEFAULT_CONFIG)
    for pos in (0, 1, 7, 128, 2048, 65535, 1048575):
        got = exact_log_bf16_host(pos)
        ref = math.log(pos + 1.0)
        assert abs(got - ref) <= 1e-6 * max(1.0, abs(ref)), (pos, got, ref)


def _make_inputs(m: int, seed: int, *, rope: bool = True, max_pos: int = 65536):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((m, K_IN), dtype=torch.bfloat16, device="cuda", generator=gen).contiguous()
    ln_w = (
        torch.rand((K_IN,), dtype=torch.float32, device="cuda", generator=gen) * 0.25 + 0.88
    ).to(torch.bfloat16)
    ln_b = (torch.randn((K_IN,), dtype=torch.float32, device="cuda", generator=gen) * 0.05).to(
        torch.bfloat16
    )
    w_bf16 = torch.randn((N_OUT, K_IN), dtype=torch.bfloat16, device="cuda", generator=gen)
    w, ws_dg = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(w_bf16, False)
    ws = prepare_r128c4_weight_scale(ws_dg, K_IN)
    wp = (
        torch.randn((HEADS, K_IN), dtype=torch.bfloat16, device="cuda", generator=gen) * 0.02
    ).contiguous()
    pos = torch.randint(0, max_pos, (m,), dtype=torch.int32, device="cuda", generator=gen)
    pos[0] = max_pos - 1
    ssmax_s = (
        torch.rand((HEADS,), dtype=torch.float32, device="cuda", generator=gen) * 0.11 - 0.045
    ).to(torch.bfloat16)
    ssmax_b = (
        torch.rand((HEADS,), dtype=torch.float32, device="cuda", generator=gen) * 0.07 + 0.975
    ).to(torch.bfloat16)
    if rope:
        theta = torch.randn(
            (max_pos, ROPE_DIM // 2), dtype=torch.float32, device="cuda", generator=gen
        )
        cos_sin = torch.cat(
            [
                torch.cos(theta).to(torch.bfloat16).float(),
                torch.sin(theta).to(torch.bfloat16).float(),
            ],
            dim=-1,
        ).contiguous()
    else:
        cos_sin = torch.cat(
            [
                torch.ones((max_pos, ROPE_DIM // 2), dtype=torch.float32, device="cuda"),
                torch.zeros((max_pos, ROPE_DIM // 2), dtype=torch.float32, device="cuda"),
            ],
            dim=-1,
        ).contiguous()
    kw = torch.zeros((m, HEAD_DIM + HEADS), dtype=torch.bfloat16, device="cuda")
    kw[:, HEAD_DIM:] = (x.float() @ wp.float().t()).to(torch.bfloat16)
    return dict(
        x=x,
        ln_w=ln_w,
        ln_b=ln_b,
        w=w,
        ws=ws,
        ws_dg=ws_dg,
        wp=wp,
        kw_w=kw[:, HEAD_DIM:],
        pos=pos,
        ssmax_s=ssmax_s,
        ssmax_b=ssmax_b,
        cos_sin=cos_sin,
        eps=1e-6,
        weight_scale=1.0 / math.sqrt(HEAD_DIM),
    )


def _assert_parity(q_fp8, weights, ref_q_fp8, ref_weights) -> None:
    eff = q_fp8.float() * weights.unsqueeze(-1)
    ref_eff = ref_q_fp8.float() * ref_weights.unsqueeze(-1)
    rel_rms = (eff - ref_eff).pow(2).mean().sqrt() / (ref_eff.pow(2).mean().sqrt() + 1e-8)
    assert rel_rms.item() < 0.015, f"effective indexer Q rel_rms too high: {rel_rms.item():.6f}"
    w_rel = (weights - ref_weights).abs().max() / (ref_weights.abs().max() + 1e-8)
    assert w_rel.item() < 0.02, f"weights max rel diff too high: {w_rel.item():.6f}"


@_requires_sm103
@pytest.mark.parametrize(
    "cell", ml4_ix_q_fused.CELLS, ids=[c.why[:48] for c in ml4_ix_q_fused.CELLS]
)
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(ml4_ix_q_fused)
    m, rope = cell.spec["m"], cell.spec["rope"]
    inp = _make_inputs(m, seed=1200 + m * 7 + int(rope), rope=rope)
    q_out = torch.empty((m, HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device="cuda")
    w_out = torch.empty((m, HEADS), dtype=torch.float32, device="cuda")
    args = (
        inp["x"],
        inp["ln_w"],
        inp["ln_b"],
        inp["eps"],
        inp["w"],
        inp["ws"],
        inp["pos"],
        inp["ssmax_s"],
        inp["ssmax_b"],
        inp["cos_sin"],
        inp["weight_scale"],
        q_out,
        w_out,
    )
    ref_q, ref_w = ml4_ix_q_fused.reference(*args, wp=inp["wp"])
    assert ml4_ix_q_fused(*args, wp=inp["wp"], kw_w=inp["kw_w"], weight_scale_dg=inp["ws_dg"])
    _assert_parity(q_out, w_out, ref_q, ref_w)


@_requires_sm103
def test_external_kw_w_and_cuda_graph_replay() -> None:
    """External `kw_w` mode (default cluster & L2), explicit M=8 fused, and CUDA-graph replay."""
    inp = _make_inputs(4, seed=901, rope=True)
    q_out = torch.empty((4, HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device="cuda")
    w_out = torch.empty((4, HEADS), dtype=torch.float32, device="cuda")
    args = (
        inp["x"],
        inp["ln_w"],
        inp["ln_b"],
        inp["eps"],
        inp["w"],
        inp["ws"],
        inp["pos"],
        inp["ssmax_s"],
        inp["ssmax_b"],
        inp["cos_sin"],
        inp["weight_scale"],
        q_out,
        w_out,
    )
    l2_cfg = IxQFusedConfig("l2", 6, 4, False, True, False)
    ref_q, ref_w = ml4_ix_q_fused.reference(*args, kw_w=inp["kw_w"])
    assert ml4_ix_q_fused(*args, kw_w=inp["kw_w"], cfg=l2_cfg)
    _assert_parity(q_out, w_out, ref_q, ref_w)

    # Explicit max_m=8 fused kernel verification
    inp8 = _make_inputs(8, seed=908, rope=True)
    q8 = torch.empty((8, HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device="cuda")
    w8 = torch.empty((8, HEADS), dtype=torch.float32, device="cuda")
    args8 = (
        inp8["x"],
        inp8["ln_w"],
        inp8["ln_b"],
        inp8["eps"],
        inp8["w"],
        inp8["ws"],
        inp8["pos"],
        inp8["ssmax_s"],
        inp8["ssmax_b"],
        inp8["cos_sin"],
        inp8["weight_scale"],
        q8,
        w8,
    )
    ref_q8, ref_w8 = ml4_ix_q_fused.reference(*args8, kw_w=inp8["kw_w"])
    assert ml4_ix_q_fused(*args8, kw_w=inp8["kw_w"], cfg=DEFAULT_CONFIG)
    _assert_parity(q8, w8, ref_q8, ref_w8)

    assert ml4_ix_q_fused(*args, kw_w=inp["kw_w"])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert ml4_ix_q_fused(*args, kw_w=inp["kw_w"])
    for step in range(3):
        fresh = _make_inputs(4, seed=1000 + step, rope=True)
        inp["x"].copy_(fresh["x"])
        inp["pos"].copy_(fresh["pos"])
        inp["kw_w"].copy_(fresh["kw_w"])
        graph.replay()
        torch.cuda.synchronize()
        rq, rw = ml4_ix_q_fused.reference(*args, kw_w=inp["kw_w"])
        _assert_parity(q_out, w_out, rq, rw)
