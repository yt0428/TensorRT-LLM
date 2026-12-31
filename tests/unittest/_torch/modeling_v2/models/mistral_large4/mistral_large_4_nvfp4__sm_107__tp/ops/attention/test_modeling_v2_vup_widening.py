# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU dispatch tests for SM107 212-SM low/mid-row fused combine+V-up decode row caps.

GPU parity for the widened M=13 boundary is certified via the M=13 cell in
``CuteDslDsMlaSparseDecodeVUp.CELLS`` (``test_modeling_v2_cute_dsl_ds_mla_sparse_decode.py``).
"""

from __future__ import annotations

import pytest

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention import (
    cute_dsl_ds_mla_sparse_decode as mla_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_ds_mla_sparse_decode import (  # noqa: E501
    GLOBAL_MAX_ROWS,
    GLOBAL_SPLITS,
    CompiledDsMlaSparseDecode,
    supports_fused_vup,
)


def _fake_compiled(*, num_heads: int = 16, num_sms: int = 212) -> CompiledDsMlaSparseDecode:
    global_direct = {ns: (object(), object()) for ns in GLOBAL_SPLITS}
    vup_keys = {(ns, vb) for ns in GLOBAL_SPLITS for vb in mla_mod.VUP_BLOCKS_SUPPORTED}
    return CompiledDsMlaSparseDecode(
        device_index=0,
        num_heads=num_heads,
        num_sms=num_sms,
        fns={ns: object() for ns in mla_mod.SPLITS},
        global_fns=(object(), object()),
        global_direct_fns=global_direct,
        combine_vup_fns={k: object() for k in vup_keys},
        coop_direct_vup_fns={k: object() for k in mla_mod._coop_direct_vup_modes(num_heads)},
        direct_fns={ns: object() for ns in mla_mod.SPLITS},
        workspaces=None,
    )


@pytest.mark.cpu_only
def test_sm107_212sm_vup_widening_row_head_cap() -> None:
    """Verify SM107 212-SM fused combine+V-up eligibility across TP4 and TP8 row caps."""
    tp4 = _fake_compiled(num_heads=16, num_sms=212)
    tp8 = _fake_compiled(num_heads=8, num_sms=212)

    for rows in range(1, 15):
        assert supports_fused_vup(rows, tp4, direct=True) is True
    assert supports_fused_vup(15, tp4, direct=True) is False

    # TP8 (H=8) supports fused combine+V-up up to 28 rows (28 * 8 = 224).
    assert supports_fused_vup(28, tp8, direct=True) is True
    assert supports_fused_vup(29, tp8, direct=True) is False
    assert supports_fused_vup(GLOBAL_MAX_ROWS, tp4, direct=False) is True
    assert supports_fused_vup(GLOBAL_MAX_ROWS + 1, tp4, direct=False) is False
