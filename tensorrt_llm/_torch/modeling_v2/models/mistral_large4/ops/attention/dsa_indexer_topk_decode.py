# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-level decode indexer top-k op dispatching across radix, cluster-radix, and TRT-LLM kernels.

Fixes compiled launchers and shape boundaries once at load (via :func:`build_decode_topk_selector`),
then dispatches every decode / verification step inside :class:`DsaIndexerTopkDecode` by static
input shape (``next_n``, row count, column count, dtype) so ModelCore and Target modules carry no
kernel-selection branches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch

from tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling_host import (
    _device_profile_key,
    _unpack_device_profile,
    _varlen_launcher,
)
from tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling_host import (
    run_varlen as selfsampling_topk_run_varlen,
)
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.common import _TOPK_DECODE_COLUMNS
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._gvr_ragged_topk_decode import (
    MAX_REQS_PER_LAUNCH as GVR_RAGGED_MAX_REQS,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._gvr_ragged_topk_decode import (
    CompiledGvrRaggedTopk,
    build_gvr_ragged_topk,
    run_gvr_ragged_topk,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_radix_topk_decode import (  # noqa: E501
    DEFAULT_VERIFY_CLUSTERS,
    TOP_K,
    CompiledClusterRadixTopkDecode,
    CompiledRadixTopkDecode,
    cluster_radix_topk_decode,
    cute_dsl_radix_topk_decode,
    reachable_cluster_sizes,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_radix_topk_decode import (  # noqa: E501
    build as build_radix_topk_decode,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_radix_topk_decode import (  # noqa: E501
    build_cluster_variants as build_cluster_topk_verify,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.indexer_topk_decode import (
    indexer_topk_decode,
)

__all__ = [
    "CompiledDecodeTopkSelector",
    "DsaIndexerTopkDecode",
    "build_decode_topk_selector",
    "dsa_indexer_topk_decode",
]

_GVR_RAGGED_MAX_ROWS = GVR_RAGGED_MAX_REQS * 4


@dataclass(frozen=True)
class CompiledDecodeTopkSelector:
    """Load-time compiled launchers and fixed shape boundaries for :data:`dsa_indexer_topk_decode`."""

    top_k: int
    single_compiled: CompiledRadixTopkDecode | None = None
    verify_compiled: (
        CompiledClusterRadixTopkDecode | Mapping[int, CompiledClusterRadixTopkDecode] | None
    ) = None
    verify_columns: tuple[int, int] = (0, 0)
    verify_rows: tuple[int, ...] = ()
    gvr_ragged_compiled: CompiledGvrRaggedTopk | None = None
    gvr_workspace: torch.Tensor | None = None
    gvr_max_ctx_len: int = 0
    gvr_min_rows: int = 16
    gvr_use_pdl: bool = False


def _warm_gvr_varlen_decode(
    device_id: int,
    max_ctx_len: int,
    top_k: int,
    rows_to_warm: tuple[int, ...],
    *,
    use_pdl: bool,
) -> None:
    """Pre-compile GVR varlen launchers for ``rows > 128`` ahead of CUDA graph capture."""
    if not rows_to_warm or max_ctx_len <= 0:
        return
    num_sms, sm_version = _unpack_device_profile(_device_profile_key(device_id))
    aligned_npad = ((max_ctx_len + 255) // 256) * 256
    npads = {aligned_npad}
    if max_ctx_len % 4 == 0:
        npads.add(max_ctx_len)
    for npad in sorted(npads):
        n_env = min(max(max_ctx_len, 1), npad)
        for num_rows in rows_to_warm:
            _varlen_launcher(
                num_rows,
                npad,
                top_k,
                n_env,
                4,
                1,
                num_sms,
                sm_version,
                det=False,
                wide_cta_rows=True,
                pdl=use_pdl,
                r_cap=0,
            )


def build_decode_topk_selector(
    device_id: int,
    max_ctx_len: int,
    top_k: int,
    *,
    sm_count: int | None = None,
    use_pdl: bool = False,
    verify_columns: tuple[int, int] | None = None,
    verify_rows: tuple[int, ...] = (),
    gvr_workspace: torch.Tensor | None = None,
    gvr_min_rows: int = 16,
) -> CompiledDecodeTopkSelector:
    """Compile all reachable decode top-k launchers for ``max_ctx_len`` once before capture."""
    lo, hi = _TOPK_DECODE_COLUMNS
    single = build_radix_topk_decode(device_id, next_n=1) if lo <= max_ctx_len <= hi else None
    verify = None
    v_cols = (0, 0)
    v_rows: tuple[int, ...] = ()
    gvr_ragged = None
    gvr_ws = None
    gvr_max_ctx = 0
    if verify_columns is not None:
        v_lo, v_hi = verify_columns
        if v_lo <= max_ctx_len <= v_hi and top_k == TOP_K:
            sms = (
                sm_count
                if sm_count is not None
                else torch.cuda.get_device_properties(device_id).multi_processor_count
            )
            v_cols = (v_lo, v_hi)
            v_rows = tuple(verify_rows)
            if gvr_workspace is not None:
                gvr_ws = gvr_workspace
                gvr_max_ctx = int(max_ctx_len)
                ragged_rows = tuple(
                    r for r in v_rows if gvr_min_rows <= r <= _GVR_RAGGED_MAX_ROWS and r % 4 == 0
                )
                if ragged_rows:
                    gvr_ragged = build_gvr_ragged_topk(
                        device_id, next_n=4, top_k=top_k, use_pdl=use_pdl, sm_count=sms
                    )
                varlen_rows = tuple(r for r in v_rows if r > _GVR_RAGGED_MAX_ROWS and r % 4 == 0)
                _warm_gvr_varlen_decode(device_id, max_ctx_len, top_k, varlen_rows, use_pdl=use_pdl)
                cluster_rows = tuple(r for r in v_rows if r < gvr_min_rows or r % 4 != 0)
            else:
                cluster_rows = v_rows
            if cluster_rows:
                clusters = reachable_cluster_sizes(
                    cluster_rows, max_ctx_len, sms, DEFAULT_VERIFY_CLUSTERS
                )
                verify = build_cluster_topk_verify(
                    device_id, next_n=4, clusters=clusters, use_pdl=use_pdl
                )
    return CompiledDecodeTopkSelector(
        top_k=top_k,
        single_compiled=single,
        verify_compiled=verify,
        verify_columns=v_cols,
        verify_rows=v_rows,
        gvr_ragged_compiled=gvr_ragged,
        gvr_workspace=gvr_ws,
        gvr_max_ctx_len=gvr_max_ctx,
        gvr_min_rows=gvr_min_rows,
        gvr_use_pdl=use_pdl,
    )


def _uses_gvr_ragged(
    logits: torch.Tensor, next_n: int, selector: CompiledDecodeTopkSelector
) -> bool:
    if (
        selector.gvr_ragged_compiled is None
        or selector.gvr_workspace is None
        or next_n != 4
        or logits.dtype != torch.float32
    ):
        return False
    rows, cols = logits.shape
    v_lo, v_hi = selector.verify_columns
    return (
        selector.gvr_min_rows <= rows <= _GVR_RAGGED_MAX_ROWS
        and rows % 4 == 0
        and rows in selector.verify_rows
        and v_lo <= cols <= v_hi
    )


def _uses_gvr_varlen(
    logits: torch.Tensor, next_n: int, selector: CompiledDecodeTopkSelector
) -> bool:
    if (
        selector.gvr_workspace is None
        or selector.gvr_max_ctx_len <= 0
        or next_n != 4
        or logits.dtype != torch.float32
    ):
        return False
    rows, cols = logits.shape
    v_lo, v_hi = selector.verify_columns
    return (
        rows > _GVR_RAGGED_MAX_ROWS
        and rows % 4 == 0
        and rows in selector.verify_rows
        and v_lo <= cols <= v_hi
    )


def _uses_cluster_verify(
    logits: torch.Tensor, next_n: int, selector: CompiledDecodeTopkSelector
) -> bool:
    if selector.verify_compiled is None or next_n != 4 or logits.dtype != torch.float32:
        return False
    v_lo, v_hi = selector.verify_columns
    return logits.shape[0] in selector.verify_rows and v_lo <= logits.shape[1] <= v_hi


def _uses_single_radix(next_n: int, selector: CompiledDecodeTopkSelector) -> bool:
    return next_n == 1 and selector.single_compiled is not None


def _validate_gvr_decode(
    logits: torch.Tensor,
    kv_lens: torch.Tensor,
    indices: torch.Tensor,
    next_n: int,
    selector: CompiledDecodeTopkSelector,
) -> None:
    if logits.dtype != torch.float32 or not logits.is_cuda:
        raise ValueError(f"logits must be CUDA float32, got {logits.dtype} on {logits.device}")
    if logits.stride(1) != 1:
        raise ValueError(f"logits inner stride must be 1, got {logits.stride(1)}")
    rows, cols = logits.shape
    if rows % next_n != 0:
        raise ValueError(f"logits rows {rows} must be a multiple of next_n={next_n}")
    if kv_lens.dtype != torch.int32 or kv_lens.shape != (rows // next_n,):
        raise ValueError(
            f"seq_lens must be int32 [{rows // next_n}], got {tuple(kv_lens.shape)} {kv_lens.dtype}"
        )
    if (
        indices.dtype != torch.int32
        or indices.shape != (rows, selector.top_k)
        or not indices.is_contiguous()
    ):
        raise ValueError(
            f"indices must be contiguous int32 [{rows}, {selector.top_k}], "
            f"got {tuple(indices.shape)} {indices.dtype}"
        )
    if kv_lens.numel() and not torch.cuda.is_current_stream_capturing():
        if int(kv_lens.max()) > cols:
            raise ValueError(f"seq_lens max {int(kv_lens.max())} exceeds logits width {cols}")


class DsaIndexerTopkDecode(OpWrapper):
    """Select each decode / verification row's top-k indices using the compiled selector for its shape.

    Dispatches across:
    1. Dynamic ragged split-K GVR (``rows in [gvr_min_rows, 128]``) and single-pass GVR varlen
       (``rows > 128``) for DSpark verification (``next_n=4``) when a GVR workspace is bound;
    2. :data:`cluster_radix_topk_decode` for remaining DSpark verification rows (``next_n=4``)
       within the load-time compiled verify row/column envelope;
    3. :data:`cute_dsl_radix_topk_decode` for single-token decode (``next_n=1``) within
       ``_TOPK_DECODE_COLUMNS``;
    4. :data:`indexer_topk_decode` for all remaining decode/verify shapes.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="SM107 DSpark verify cluster radix path (next_n=4, batch=1, width=32768)",
            spec=dict(next_n=4, batch=1, width=32768, enable_verify=True),
        ),
        Cell(
            why="single-token CuTe DSL radix path (next_n=1, batch=8, width=32768)",
            spec=dict(next_n=1, batch=8, width=32768, enable_verify=True),
        ),
        Cell(
            why="short-context fallback to indexer_topk_decode (next_n=4, batch=2, width=8192)",
            spec=dict(next_n=4, batch=2, width=8192, enable_verify=True),
        ),
    )

    def __call__(
        self,
        logits: torch.Tensor,
        kv_lens: torch.Tensor,
        indices: torch.Tensor,
        next_n: int,
        aux_indices: torch.Tensor,
        aux_logits: torch.Tensor,
        *,
        selector: CompiledDecodeTopkSelector,
    ) -> torch.Tensor:
        if _uses_gvr_ragged(logits, next_n, selector):
            assert selector.gvr_ragged_compiled is not None
            assert selector.gvr_workspace is not None
            return run_gvr_ragged_topk(
                logits, kv_lens, indices, selector.gvr_workspace, selector.gvr_ragged_compiled
            )
        if _uses_gvr_varlen(logits, next_n, selector):
            assert selector.gvr_workspace is not None
            selfsampling_topk_run_varlen(
                logits,
                kv_lens,
                indices,
                next_n=next_n,
                compress_ratio=1,
                max_seq_len=selector.gvr_max_ctx_len,
                workspace=selector.gvr_workspace,
                wide_cta_rows=True,
                pdl=selector.gvr_use_pdl,
            )
            return indices
        if _uses_cluster_verify(logits, next_n, selector):
            assert selector.verify_compiled is not None
            return cluster_radix_topk_decode(
                logits, kv_lens, indices, aux_indices, aux_logits, compiled=selector.verify_compiled
            )
        if _uses_single_radix(next_n, selector):
            assert selector.single_compiled is not None
            return cute_dsl_radix_topk_decode(
                logits, kv_lens, indices, next_n=1, compiled=selector.single_compiled
            )
        return indexer_topk_decode(
            logits, kv_lens, indices, next_n, selector.top_k, 1, aux_indices, aux_logits
        )

    def reference(
        self,
        logits: torch.Tensor,
        kv_lens: torch.Tensor,
        indices: torch.Tensor,
        next_n: int,
        aux_indices: torch.Tensor,
        aux_logits: torch.Tensor,
        *,
        selector: CompiledDecodeTopkSelector,
    ) -> torch.Tensor:
        if _uses_gvr_ragged(logits, next_n, selector) or _uses_gvr_varlen(logits, next_n, selector):
            return indexer_topk_decode.reference(
                logits, kv_lens, indices, next_n, selector.top_k, 1, aux_indices, aux_logits
            )
        if _uses_cluster_verify(logits, next_n, selector):
            assert selector.verify_compiled is not None
            return cluster_radix_topk_decode.reference(
                logits, kv_lens, indices, aux_indices, aux_logits, compiled=selector.verify_compiled
            )
        if _uses_single_radix(next_n, selector):
            assert selector.single_compiled is not None
            return cute_dsl_radix_topk_decode.reference(
                logits, kv_lens, indices, next_n=1, compiled=selector.single_compiled
            )
        return indexer_topk_decode.reference(
            logits, kv_lens, indices, next_n, selector.top_k, 1, aux_indices, aux_logits
        )

    def is_valid(
        self,
        logits: torch.Tensor,
        kv_lens: torch.Tensor,
        indices: torch.Tensor,
        next_n: int,
        aux_indices: torch.Tensor,
        aux_logits: torch.Tensor,
        *,
        selector: CompiledDecodeTopkSelector,
    ) -> None:
        if _uses_gvr_ragged(logits, next_n, selector) or _uses_gvr_varlen(logits, next_n, selector):
            _validate_gvr_decode(logits, kv_lens, indices, next_n, selector)
            return
        if _uses_cluster_verify(logits, next_n, selector):
            assert selector.verify_compiled is not None
            cluster_radix_topk_decode.is_valid(
                logits, kv_lens, indices, aux_indices, aux_logits, compiled=selector.verify_compiled
            )
            return
        if _uses_single_radix(next_n, selector):
            assert selector.single_compiled is not None
            cute_dsl_radix_topk_decode.is_valid(
                logits, kv_lens, indices, next_n=1, compiled=selector.single_compiled
            )
            return
        indexer_topk_decode.is_valid(
            logits, kv_lens, indices, next_n, selector.top_k, 1, aux_indices, aux_logits
        )


dsa_indexer_topk_decode = DsaIndexerTopkDecode()
