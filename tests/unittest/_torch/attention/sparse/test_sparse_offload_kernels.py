# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the kernels that assemble sparse offload arena rows."""

from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.offload_kernels import (
    SPARSE_ARENA_COVERAGE_MESSAGE,
    gather_sparse_batch_rows,
    gather_sparse_write_slots,
    merge_sparse_arena_indices,
    merge_verify_selections,
    offset_sparse_slots_inplace,
    select_sparse_history_units,
)

_requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _cuda_tensor(value, strided: bool = False) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.int32, device="cuda")
    if not strided:
        return tensor
    storage = torch.full(
        tuple(2 * n for n in tensor.shape), 12345, dtype=torch.int32, device="cuda"
    )
    view = storage[tuple(slice(None, None, 2) for _ in tensor.shape)]
    view.copy_(tensor)
    return view


def _merge_reference(
    topk, requests, batch_rows, active, lengths, history, fetched, writes, unit_tokens
):
    out = torch.full(topk.shape, -1, dtype=torch.int32)
    for query, request in enumerate(requests.tolist()):
        if query >= active or not 0 <= request < min(active, lengths.numel()):
            continue
        row = batch_rows[request].item()
        if not 0 <= row < history.numel():
            continue
        history_units = history[row].item() // unit_tokens
        for k, unit in enumerate(topk[query].tolist()):
            if not 0 <= unit < lengths[request].item():
                continue
            if unit < history_units:
                out[query, k] = fetched[row, k]
            elif unit == history_units:
                out[query, k] = writes[row]
    return out


@_requires_cuda
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("active", [0, 2, 3])
def test_merge_takes_fetched_history_and_the_write_row(strided, active):
    # One-token units: a decode step's kv length is its history plus the token
    # being written, and that token's ordinal equals the history. Batch rows are
    # slots: input positions 0, 1 and 2 sit in rows 2, 3 and 0, and row 1 is free.
    history = torch.tensor([7, 0, 12, 5], dtype=torch.int32)
    batch_rows = torch.tensor([2, 3, 0, -1], dtype=torch.int32)
    lengths = torch.tensor([13, 6, 8], dtype=torch.int32)
    requests = torch.tensor([2, 0, 1], dtype=torch.int32)
    topk = torch.tensor(
        [[7, 6, 0, 8, -1], [12, 0, -1, 11, 13], [0, 1, -1, -1, -1]], dtype=torch.int32
    )
    fetched = torch.arange(4 * 5, dtype=torch.int32).reshape(4, 5) + 100
    writes = torch.tensor([40, 41, 42, 43], dtype=torch.int32)
    out = torch.full((3, 5), 999, dtype=torch.int32, device="cuda")
    merge_sparse_arena_indices(
        _cuda_tensor(topk, strided),
        _cuda_tensor(requests, strided),
        _cuda_tensor(batch_rows, strided),
        _cuda_tensor([active]),
        _cuda_tensor(lengths, strided),
        _cuda_tensor(history, strided),
        _cuda_tensor(fetched, strided),
        _cuda_tensor(writes, strided),
        out,
        unit_tokens=1,
    )
    expected = _merge_reference(
        topk, requests, batch_rows, active, lengths, history, fetched, writes, 1
    )
    torch.testing.assert_close(out.cpu(), expected)
    if active == 3:
        # Query 0 is input position 2, in row 0 with history 7: ordinal 7 is the
        # token being written, and older ordinals come from row 0's fetch.
        assert out[0].tolist() == [40, 101, 102, -1, -1]
        # Query 1 is input position 0, in row 2 with history 12; 13 is past its length.
        assert out[1].tolist() == [42, 111, -1, 113, -1]


@_requires_cuda
@pytest.mark.parametrize("topk_size", [1, 7, 2048])
def test_merge_matches_selection_and_fetch_order(topk_size):
    generator = torch.Generator().manual_seed(7)
    # Rows 1 and 3 are free; positions 0, 1 and 2 sit in rows 4, 0 and 2.
    history = torch.tensor([41, 0, 1, 0, 3000], dtype=torch.int32)
    batch_rows = torch.tensor([4, 0, 2, -1, -1], dtype=torch.int32)
    lengths = torch.tensor([3001, 42, 2], dtype=torch.int32)
    requests = torch.tensor([1, 2, 0], dtype=torch.int32)
    topk = torch.stack(
        [torch.randperm(3001, generator=generator)[:topk_size] for _ in range(3)]
    ).to(torch.int32)
    topk[:, 2::7] = -1
    selected = torch.empty((5, topk_size), dtype=torch.int32, device="cuda")
    select_sparse_history_units(
        _cuda_tensor(topk),
        _cuda_tensor(requests),
        _cuda_tensor(batch_rows),
        _cuda_tensor([3]),
        _cuda_tensor(lengths),
        _cuda_tensor(history),
        selected,
        unit_tokens=1,
    )
    assert (selected[[1, 3]] == -1).all(), "Free rows select nothing"
    # A fetch returns an arena row for every selected history unit, in slot order.
    fetched = torch.where(selected >= 0, selected * 3 + 1, -1)
    writes = _cuda_tensor([5, 6, 7, 8, 9])
    out = torch.empty((3, topk_size), dtype=torch.int32, device="cuda")
    merge_sparse_arena_indices(
        _cuda_tensor(topk),
        _cuda_tensor(requests),
        _cuda_tensor(batch_rows),
        _cuda_tensor([3]),
        _cuda_tensor(lengths),
        _cuda_tensor(history),
        fetched,
        writes,
        out,
        unit_tokens=1,
    )
    expected = _merge_reference(
        topk, requests, batch_rows, 3, lengths, history, fetched.cpu(), writes.cpu(), 1
    )
    torch.testing.assert_close(out.cpu(), expected)


@_requires_cuda
def test_merge_replays_in_a_cuda_graph_with_new_watermarks_and_rows():
    topk = _cuda_tensor([[0, 1, 2, 3], [0, 1, -1, -1]])
    requests = _cuda_tensor([0, 1])
    batch_rows = _cuda_tensor([0, 1, -1])
    active = _cuda_tensor([2])
    history = _cuda_tensor([2, 1, 0])
    lengths = _cuda_tensor([3, 2])
    fetched = _cuda_tensor([[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]])
    writes = _cuda_tensor([7, 8, 9])
    out = torch.empty((2, 4), dtype=torch.int32, device="cuda")
    args = (topk, requests, batch_rows, active, lengths, history, fetched, writes, out)
    merge_sparse_arena_indices(*args, unit_tokens=1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        merge_sparse_arena_indices(*args, unit_tokens=1)
    for row0, hist0, length0, active_count, expected0 in (
        (0, 2, 3, 2, [10, 11, 7, -1]),
        (0, 3, 4, 2, [10, 11, 12, 7]),
        (0, 0, 1, 2, [7, -1, -1, -1]),
        (0, 3, 4, 0, [-1, -1, -1, -1]),
        # The request moved to row 2 between steps: the replay follows the map.
        (2, 1, 3, 2, [30, 9, -1, -1]),
        (-1, 1, 3, 2, [-1, -1, -1, -1]),
    ):
        batch_rows[0] = row0
        history[max(row0, 0)] = hist0
        lengths[0] = length0
        active[0] = active_count
        graph.replay()
        torch.testing.assert_close(out[0].cpu(), torch.tensor(expected0, dtype=torch.int32))


@_requires_cuda
@pytest.mark.parametrize("missing", [False, True], ids=["covered", "missing_fetch"])
def test_merge_coverage_flags_a_live_selection_without_a_row(missing: bool):
    # Request 0 holds two history units and writes its third; request 1's last
    # selection is past its length, so it needs no row.
    topk = _cuda_tensor([[0, 1, 2], [0, -1, 3]])
    requests = _cuda_tensor([0, 1])
    batch_rows = _cuda_tensor([0, 1])
    active = _cuda_tensor([2])
    history = _cuda_tensor([2, 1])
    lengths = _cuda_tensor([3, 2])
    fetched = _cuda_tensor([[10, -1 if missing else 11, -1], [20, -1, -1]])
    writes = _cuda_tensor([7, 8])
    out = torch.empty((2, 3), dtype=torch.int32, device="cuda")
    coverage = _cuda_tensor([0])

    # A failed device assertion would leave the CUDA context unusable, so read the flag.
    with patch.object(torch, "_assert_async") as assert_async:
        merge_sparse_arena_indices(
            topk,
            requests,
            batch_rows,
            active,
            lengths,
            history,
            fetched,
            writes,
            out,
            unit_tokens=1,
            coverage=coverage,
        )

    assert coverage.item() == (0 if missing else 1)
    assert_async.assert_called_once_with(coverage, SPARSE_ARENA_COVERAGE_MESSAGE)
    assert out.tolist() == [[10, -1 if missing else 11, 7], [20, -1, -1]]


@_requires_cuda
@pytest.mark.parametrize(
    "invalid", ["dtype", "width", "requests", "batch_rows", "writes", "lengths", "unit"]
)
def test_merge_rejects_invalid_layout(invalid):
    topk = _cuda_tensor([[0, 1], [1, 0]])
    requests, batch_rows, active, lengths, history = (
        _cuda_tensor([0, 1]),
        _cuda_tensor([0, 1, -1, -1]),
        _cuda_tensor([2]),
        _cuda_tensor([2, 2]),
        _cuda_tensor([1] * 4),
    )
    fetched = _cuda_tensor([[0, 0]] * 4)
    writes = _cuda_tensor([0] * 4)
    unit = 1
    if invalid == "dtype":
        topk = topk.to(torch.int64)
    elif invalid == "width":
        fetched = _cuda_tensor([[0]] * 4)
    elif invalid == "requests":
        requests = requests[:1]
    elif invalid == "batch_rows":
        batch_rows = batch_rows[:2]
    elif invalid == "writes":
        writes = writes[:2]
    elif invalid == "lengths":
        lengths = lengths[:1]
    else:
        unit = 0
    with pytest.raises(ValueError):
        merge_sparse_arena_indices(
            topk,
            requests,
            batch_rows,
            active,
            lengths,
            history,
            fetched,
            writes,
            torch.empty((2, 2), dtype=torch.int32, device="cuda"),
            unit_tokens=unit,
        )


@_requires_cuda
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("count", [1, 3, 300])
def test_gather_reads_each_request_from_its_batch_row(strided, count):
    generator = torch.Generator().manual_seed(count)
    num_rows = max(2 * count, 4)
    values = torch.randint(0, 1 << 20, (num_rows,), generator=generator, dtype=torch.int32)
    rows = torch.randperm(num_rows, generator=generator)[:count].to(torch.int32)
    rows[::3] = -1
    columns = _cuda_tensor(torch.stack((values + 1, values), dim=1), strided)
    out = _cuda_tensor(torch.full((count,), 999, dtype=torch.int32), strided)
    result = gather_sparse_batch_rows(columns[:, 1], _cuda_tensor(rows, strided), out)
    assert result is out
    expected = torch.where(rows >= 0, values[rows.clamp(min=0).long()], -1)
    torch.testing.assert_close(out.cpu(), expected)
    allocated = gather_sparse_batch_rows(columns[:, 1], _cuda_tensor(rows))
    assert allocated.is_contiguous() and allocated.dtype == torch.int32
    torch.testing.assert_close(allocated.cpu(), expected)


@_requires_cuda
def test_gather_replays_with_new_rows_and_ignores_rows_past_the_batch():
    values = _cuda_tensor([10, 11, 12])
    rows = _cuda_tensor([2, 0])
    out = torch.empty(2, dtype=torch.int32, device="cuda")
    gather_sparse_batch_rows(values, rows, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gather_sparse_batch_rows(values, rows, out)
    for new_rows, expected in (([2, 0], [12, 10]), ([1, -1], [11, -1]), ([3, 2], [-1, 12])):
        rows.copy_(_cuda_tensor(new_rows))
        graph.replay()
        assert out.tolist() == expected


@_requires_cuda
@pytest.mark.parametrize("invalid", ["dtype", "ndim", "out"])
def test_gather_rejects_invalid_layout(invalid):
    values, rows, out = _cuda_tensor([1, 2]), _cuda_tensor([0, 1]), None
    if invalid == "dtype":
        values = values.to(torch.int64)
    elif invalid == "ndim":
        values = values.view(1, 2)
    else:
        out = torch.empty(3, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError):
        gather_sparse_batch_rows(values, rows, out)


@_requires_cuda
def test_merge_verify_selections_cuda_matches_cpu_reference_and_cuda_graph():
    """Verify native O(Q*K) SMEM hash merge matches CPU reference bit-for-bit at 1M & in CUDA graph."""
    batch, q_len, topk_w = 4, 4, 2048
    width = q_len * topk_w
    gen = torch.Generator().manual_seed(42)
    seq_lens_cpu = torch.tensor([1_048_576, 112_000, 2048, 0], dtype=torch.int32)
    topk_cpu = torch.randint(0, 1_048_576, (batch, q_len, topk_w), generator=gen, dtype=torch.int32)
    # Inject shared history across verify queries, intra-row dupes, negative padding, and OOB ordinals.
    shared = torch.randint(0, 100_000, (1, 1, 1024), generator=gen, dtype=torch.int32)
    topk_cpu[:, :, :1024] = shared
    topk_cpu[1, :, 1024:] %= 112_000
    topk_cpu[2, :, :] %= 2048
    topk_cpu[:, :, 7::19] = -1
    topk_cpu[0, 2, 1500] = 1_048_576

    ref_sel = torch.full((batch, width), -1, dtype=torch.int32)
    ref_units = torch.zeros(batch, dtype=torch.int32)
    ref_remap = torch.full((batch, q_len, topk_w), -1, dtype=torch.int32)
    merge_verify_selections(topk_cpu, seq_lens_cpu, ref_sel, ref_units, ref_remap, unit_tokens=1)

    topk_gpu = topk_cpu.cuda()
    seq_lens_gpu = seq_lens_cpu.cuda()
    # Non-contiguous selected view (stride(0) > width) matching modeling.py decode scratch.
    sel_backing = torch.full((batch, width + 64), -9, dtype=torch.int32, device="cuda")
    sel_gpu = sel_backing[:, :width]
    units_gpu = torch.zeros(batch, dtype=torch.int32, device="cuda")
    remap_gpu = torch.full((batch, q_len, topk_w), -9, dtype=torch.int32, device="cuda")

    merge_verify_selections(topk_gpu, seq_lens_gpu, sel_gpu, units_gpu, remap_gpu, unit_tokens=1)
    torch.testing.assert_close(units_gpu.cpu(), ref_units)
    torch.testing.assert_close(sel_gpu.cpu(), ref_sel)
    torch.testing.assert_close(remap_gpu.cpu(), ref_remap)
    assert (sel_backing[:, width:].cpu() == -9).all()

    # Verify CUDA graph capture and replay produce bit-exact results.
    sel_gpu.fill_(-9)
    units_gpu.zero_()
    remap_gpu.fill_(-9)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        merge_verify_selections(
            topk_gpu, seq_lens_gpu, sel_gpu, units_gpu, remap_gpu, unit_tokens=1
        )
    graph.replay()
    torch.testing.assert_close(units_gpu.cpu(), ref_units)
    torch.testing.assert_close(sel_gpu.cpu(), ref_sel)
    torch.testing.assert_close(remap_gpu.cpu(), ref_remap)

    # Verify gather_sparse_write_slots & offset_sparse_slots_inplace on CUDA.
    in_flight = torch.arange(10, 10 + 8 * 6, dtype=torch.int32, device="cuda").view(8, 6)
    batch_rows = torch.tensor([5, -1, 2, 0], dtype=torch.int32, device="cuda")
    out_write = torch.empty(batch * q_len, dtype=torch.int32, device="cuda")
    gather_sparse_write_slots(in_flight, batch_rows, out_write, q_len=q_len)
    out_cpu = torch.empty(batch * q_len, dtype=torch.int32)
    gather_sparse_write_slots(in_flight.cpu(), batch_rows.cpu(), out_cpu, q_len=q_len)
    torch.testing.assert_close(out_write.cpu(), out_cpu)

    slots_gpu = torch.tensor([[-1, 0, 12319], [42, -1, 12319]], dtype=torch.int32, device="cuda")
    offset_sparse_slots_inplace(slots_gpu, 12320)
    assert slots_gpu.cpu().tolist() == [[-1, 12320, 24639], [12362, -1, 24639]]


@_requires_cuda
def test_sparse_resolve_smem_fits_ml4_dspark_k3_under_device_limit():
    """P0 #2: Verify live C++ sparse_resolve_shared_bytes for ML4 (12320, 8192, 6, False) <= device SMEM limit."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        merge_verify_selections_smem_bytes,
        merge_verify_selections_smem_limit_bytes,
        sparse_resolve_shared_bytes,
        sparse_resolve_shared_limit_bytes,
    )

    if sparse_resolve_shared_bytes is None:
        pytest.skip("Native sparse_resolve_shared_bytes binding not built")
    needed = sparse_resolve_shared_bytes(12320, 8192, 6, False)
    limit = sparse_resolve_shared_limit_bytes()
    assert needed == 210128
    # On Hopper/Blackwell/Rubin (>= 227 KiB opt-in SMEM), ML4 fits 100% in SMEM (zero resolveScratch spill).
    if limit >= 220 * 1024:
        assert needed <= limit
    merge_needed = merge_verify_selections_smem_bytes(8192)
    merge_limit = merge_verify_selections_smem_limit_bytes()
    assert merge_needed == 131072
    if merge_limit >= 131072:
        assert merge_needed <= merge_limit
