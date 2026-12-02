# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU behavioral tests for the SM107 TP16 persistent megakernel (`ops/megakernel/ml4_megakernel.py`)."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.megakernel import (  # noqa: E501
    ml4_megakernel as mk,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.megakernel.ml4_megakernel import (  # noqa: E501
    ml4_megakernel_layer,
    select_megakernel_layers,
    simulate_megakernel_cta_claim,
)

pytestmark = pytest.mark.cpu_only

_FULL_INDEXER = [i < 17 or i % 4 in (0, 3) for i in range(72)]


@pytest.mark.parametrize(
    "cell",
    ml4_megakernel_layer.CELLS,
    ids=[c.why[:52] for c in ml4_megakernel_layer.CELLS],
)
def test_megakernel_layer_cells_roles_and_guard(cell) -> None:
    """Every `ml4_megakernel_layer.CELLS` configuration produces valid non-overlapping 212-CTA
    die-symmetric role tables, and `is_valid` accepts matching B1/M=4 steps while refusing bad ones."""
    spec = cell.spec
    roles, smem, issue = mk.build_roles(
        leader=spec["leader"], nope=spec["nope"], kv_owner=spec["kv_owner"]
    )
    assert tuple(roles.shape) == (mk._CTAS, mk._MAX_ROLES)
    counts: dict[int, set[int]] = {}
    unit_bytes = dict(mk._UNIT_BYTES_BASE)
    unit_bytes[mk._ST["Kb"]] = 16384 if spec["nope"] else 8192
    for cta in range(mk._CTAS):
        cta_stages: set[int] = set()
        for slot in range(mk._MAX_ROLES):
            packed = int(roles[cta, slot])
            if packed == 0:
                continue
            st, unit = packed >> 16, packed & 0xFFFF
            cta_stages.add(st)
            counts.setdefault(st, set()).add(unit)
            sz = unit_bytes.get(st, 0)
            if sz:
                off = int(smem[cta, slot])
                assert 0 <= off and off + sz <= mk._SMEM_MAIN and off % 1024 == 0
                assert int(issue[cta, slot]) >= -2
        assert (mk._ST["Moe"] in cta_stages) ^ (mk._ST["Owner"] in cta_stages)
    assert counts[mk._ST["Attn"]] == set(range(128))
    assert counts[mk._ST["Shared"]] == set(range(24))
    assert counts[mk._ST["Moe"]] == set(range(188))
    if spec["leader"]:
        assert mk._ST["Wq"] not in counts
    else:
        assert counts[mk._ST["Wq"]] == set(range(32))

    # Guard accepts the cell's B1 M=4 geometry and rejects unsupported batch / page size.
    h = torch.zeros((4, mk._HIDDEN), dtype=torch.bfloat16)
    res = torch.zeros_like(h)
    pos = torch.arange(4, dtype=torch.int32)
    topk = torch.zeros((4, mk._TOPK), dtype=torch.int32)
    layer = SimpleNamespace(shared=SimpleNamespace(max_keys=mk._MAX_KEYS))
    md = SimpleNamespace(kv_cache_manager=object(), max_seq_len=spec["kv_len"])
    step = dict(num_contexts=0, num_seqs=1, num_tokens=4, tokens_per_block=spec["tokens_per_block"])
    ml4_megakernel_layer.is_valid(h, res, pos, layer, step, md, topk)
    with pytest.raises(AssertionError, match="B1 M=4"):
        ml4_megakernel_layer.is_valid(h, res, pos, layer, dict(step, num_seqs=2), md, topk)
    with pytest.raises(AssertionError, match="tokens_per_block"):
        ml4_megakernel_layer.is_valid(
            h, res, pos, layer, dict(step, tokens_per_block=128), md, topk
        )


def test_megakernel_cta_claim_bijection_and_layer_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU regression for CUDA 719 bijective CTA slot claim under contended SM schedules, plus
    cyclic copy schedule, `select_megakernel_layers`, weight repacking and env switch parsing."""
    # MV2-EXCEPTION(unit-test): regression test for CUDA 719 lock-free bijective CTA claim under SM contention
    rng = random.Random(42)
    smids = list(range(mk._CTAS))
    rng.shuffle(smids)
    die0 = set(smids[: mk._DEFAULT_NDIE0])
    probe = [(sm, 700 if sm in die0 else 1100, 1100 if sm in die0 else 700) for sm in smids]
    res = mk.build_smid_bijection(probe)
    assert res is not None
    smid_map, n_die0 = res
    assert n_die0 == mk._DEFAULT_NDIE0 and sorted(smid_map) == list(range(mk._CTAS))

    # Idle, repeated-SM, single-SM, and out-of-range SM schedules must all yield strict bijections.
    assert simulate_megakernel_cta_claim(smid_map, list(range(mk._CTAS))) == smid_map
    for sched in (
        [0] * mk._CTAS,
        [sm % 180 for sm in range(mk._CTAS)],
        [smid_map[0], smid_map[0]] + list(range(2, mk._CTAS)),
        [-1] * mk._CTAS,
    ):
        claimed = simulate_megakernel_cta_claim(smid_map, sched)
        assert sorted(claimed) == list(range(mk._CTAS))

    # Layer selection covers all 71 MoE layers (1..71) in order; copy schedules never alias.
    assert select_megakernel_layers(_FULL_INDEXER, 1) == list(range(1, 72))
    for n in (1, 2, 3, 5, 43, 71):
        num_copies, sched = mk.compute_copy_schedule(n)
        assert num_copies >= 3 and len(sched) == n
        if n >= 3:
            assert all(len({p, c, nx}) == 3 for c, nx, p in sched)

    # Weight repacking involution and MMA equivalence.
    t128 = torch.randint(0, 256, (2, 128, 128), dtype=torch.uint8)
    assert torch.equal(mk.swizzle_128b(mk.swizzle_128b(t128)), t128)
    w_f8 = (torch.randn(128, 256) * 2.0).to(torch.float8_e4m3fn)
    exp_grid = torch.randint(124, 131, (1, 2), dtype=torch.uint8)
    swizzled = (
        exp_grid.repeat_interleave(128, dim=0)
        .repeat_interleave(4, dim=1)
        .reshape(1, 4, 32, 2, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(-1)
    )
    packed = mk.pack_mxf8_tiles(w_f8, swizzled)
    assert tuple(packed.shape) == (1, 2, mk._MXF8_PIECE_BYTES)
    unsw = mk.swizzle_128b(packed[:, :, :16384].reshape(1, 2, 128, 128))
    assert torch.equal(
        unsw.permute(0, 2, 1, 3).contiguous().reshape(128, 256), w_f8.view(torch.uint8)
    )

    # Opt-in switch off by default, rejects invalid strings.
    monkeypatch.delenv(mk.MEGAKERNEL_ENV, raising=False)
    assert mk.read_megakernel_enabled() is False
    monkeypatch.setenv(mk.MEGAKERNEL_ENV, "1")
    assert mk.read_megakernel_enabled() is True
    monkeypatch.setenv(mk.MEGAKERNEL_ENV, "invalid")
    with pytest.raises(ValueError, match=mk.MEGAKERNEL_ENV):
        mk.read_megakernel_enabled()
