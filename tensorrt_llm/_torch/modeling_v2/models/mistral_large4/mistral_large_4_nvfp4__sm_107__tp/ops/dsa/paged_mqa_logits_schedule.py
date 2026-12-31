# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-SM work partition of the SM107 TP indexer paged MQA logits (DeepGEMM paged metadata)."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

from ._hist_topk import DG_SCHEDULE_BLOCK_KV

#: Keys per unit of schedule work on SM100-family GPUs (two 128-key compute blocks).
SPLIT_KV = 256

__all__ = [
    "DG_SCHEDULE_BLOCK_KV",
    "SPLIT_KV",
    "PagedMqaLogitsSchedule",
    "paged_mqa_logits_schedule",
]


def _spec(context_lens: tuple[int, ...], block_kv: int = DG_SCHEDULE_BLOCK_KV) -> dict:
    return dict(context_lens=tuple(context_lens), block_kv=block_kv)


class PagedMqaLogitsSchedule(OpWrapper):
    """Write the persistent-CTA schedule into ``out`` (int32 ``[num_sms + 1, 2]``) and return it.

    Request ``r`` with ``context_lens[r]`` keys produces ``ceil(context_lens[r] / 256)`` units of
    work, one per 256-key split (two 128-key compute blocks). With ``total`` units, CTA ``s``
    (``0 <= s <= num_sms``) starts at unit ``w = s * (total // num_sms) + min(s, total % num_sms)``:
    ``out[s] = (r, w - first_unit_of_r)`` for the request ``r`` holding unit ``w``, and
    ``(num_requests, 0)`` past the last unit. CTA ``s`` covers ``[out[s], out[s + 1])``.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="tp4 iss single-request shard just above 64K bypass (16385 keys)",
            spec=_spec((16_385,)),
        ),
        Cell(
            why="tp4 iss empty shard floor (1 key)",
            spec=_spec((1,)),
        ),
        Cell(
            why="single 256-key split boundary",
            spec=_spec((256,)),
        ),
        Cell(
            why="tp4 iss batch 4 ragged shards (257 to 262144 keys)",
            spec=_spec((257, 16_384, 65_536, 262_144)),
        ),
        Cell(
            why="tp4 iss batch 16 mixed decode shards (max TP4 ISS batch)",
            spec=_spec(
                (
                    1,
                    129,
                    256,
                    2_048,
                    8_192,
                    16_385,
                    32_768,
                    65_536,
                    98_304,
                    131_072,
                    163_840,
                    196_608,
                    229_376,
                    262_144,
                    12_000,
                    4_096,
                )
            ),
        ),
        Cell(
            why="single-request 1M full context (1048576 keys, more splits than SMs)",
            spec=_spec((1_048_576,)),
        ),
    )

    note = """
    Called from ``Tp4IssWorkspace.prepare`` and ``MistralLarge4TpModelingV2._prepare_hist_iss``
    on every ISS step (both eager and CUDA-graph captured) to populate the persistent
    ``[num_sms + 1, 2]`` int32 schedule buffer consumed by ``cute_dsl_fp8_paged_mqa_logits``.
    ``context_lens`` is 1-D ``[B]`` or 2-D ``[B, 1]`` int32 shard lengths; ``block_kv`` is 64
    (32, 64, or 128 are accepted and do not alter the 256-key split on SM107).
    """

    def __call__(
        self, context_lens: torch.Tensor, block_kv: int, num_sms: int, out: torch.Tensor
    ) -> torch.Tensor:
        out.copy_(
            get_paged_mqa_logits_metadata(context_lens.view(-1, 1), block_kv, num_sms),
            non_blocking=True,
        )
        return out

    def reference(
        self, context_lens: torch.Tensor, block_kv: int, num_sms: int, out: torch.Tensor
    ) -> torch.Tensor:
        """Pure-PyTorch/Python integer partition matching DeepGEMM's persistent-CTA schedule."""
        del block_kv
        lens = context_lens.reshape(-1).tolist()
        prefix: list[int] = []
        total = 0
        for length in lens:
            total += -(-int(length) // SPLIT_KV)
            prefix.append(total)
        quota, rem = divmod(total, num_sms)
        num_requests = len(lens)
        rows: list[tuple[int, int]] = []
        for sm in range(num_sms + 1):
            w = sm * quota + min(sm, rem)
            lo, hi = 0, num_requests
            while lo < hi:
                mid = (lo + hi) // 2
                if prefix[mid] <= w:
                    lo = mid + 1
                else:
                    hi = mid
            if lo < num_requests:
                first = prefix[lo - 1] if lo else 0
                rows.append((lo, w - first))
            else:
                rows.append((num_requests, 0))
        return torch.tensor(rows, dtype=torch.int32, device=out.device)

    def is_valid(
        self, context_lens: torch.Tensor, block_kv: int, num_sms: int, out: torch.Tensor
    ) -> None:
        if context_lens.dtype != torch.int32 or not context_lens.is_contiguous():
            raise ValueError(
                f"paged_mqa_logits_schedule: context_lens must be contiguous int32, "
                f"got {context_lens.dtype}"
            )
        if not (context_lens.dim() == 1 or (context_lens.dim() == 2 and context_lens.size(1) == 1)):
            raise ValueError(
                f"paged_mqa_logits_schedule: context_lens must be [B] or [B, 1], "
                f"got {tuple(context_lens.shape)}"
            )
        if block_kv not in (32, 64, 128):
            raise ValueError(
                f"paged_mqa_logits_schedule: block_kv must be 32, 64, or 128, got {block_kv}"
            )
        if out.dtype != torch.int32 or not out.is_contiguous() or out.device != context_lens.device:
            raise ValueError(
                f"paged_mqa_logits_schedule: out must be contiguous int32 on {context_lens.device}"
            )
        if tuple(out.shape) != (num_sms + 1, 2):
            raise ValueError(
                f"paged_mqa_logits_schedule: out must have shape ({num_sms + 1}, 2), "
                f"got {tuple(out.shape)}"
            )
        if context_lens.is_cuda:
            dev = context_lens.device.index if context_lens.device.index is not None else 0
            sms = torch.cuda.get_device_properties(dev).multi_processor_count
            if num_sms != sms:
                raise ValueError(
                    f"paged_mqa_logits_schedule: num_sms={num_sms} differs from device SM count {sms}"
                )


paged_mqa_logits_schedule = PagedMqaLogitsSchedule()
