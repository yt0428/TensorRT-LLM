# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check SM107 TP4 decode dispatch without a model, device, or communication setup."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp import (  # noqa: E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.dsa import (  # noqa: E501
    _tp4_iss,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.dsa._tp4_iss import (  # noqa: E501
    supports_mapping,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.dsa.paged_mqa_logits_schedule import (  # noqa: E501
    SPLIT_KV,
    paged_mqa_logits_schedule,
)
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


def test_tp4_only(monkeypatch: pytest.MonkeyPatch) -> None:
    # Use the rank lists from Mapping without requiring a live CUDA DeviceMesh.
    monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)
    assert supports_mapping(Mapping(world_size=4, tp_size=4, gpus_per_node=4))
    assert not supports_mapping(Mapping(world_size=4, tp_size=4, gpus_per_node=2))
    assert not supports_mapping(Mapping(world_size=4, tp_size=4, moe_ep_size=4))
    assert not supports_mapping(Mapping(world_size=4, tp_size=4, enable_attention_dp=True))
    assert not supports_mapping(Mapping(world_size=8, tp_size=4, cp_size=2))


def _step(batch: int) -> dict:
    return dict(
        num_seqs=batch,
        tokens_per_block=32,
        max_seq_len=1_048_584,
        num_contexts=0,
        skip_gen=False,
        uniform_decode=True,
        sparse_offload_state=None,
        kv_lens_cuda=torch.ones(batch, dtype=torch.int32),
        indexer_k_cache_block_offsets=torch.zeros(batch, 4, dtype=torch.int32),
    )


def test_tp4_falls_back_before_sharding() -> None:
    workspace = Mock(bypass=32_768)
    core = SimpleNamespace(tp_size=4, _tp4_iss=workspace, _tp4_page_size=32)
    prepare = modeling.MistralLarge4TpModelingV2._prepare_iss_step
    assert prepare(core, _step(20), 80, False) is None
    assert prepare(core, _step(2), 6, False) is None
    for change in (
        dict(num_contexts=1),
        dict(uniform_decode=False),
        dict(skip_gen=True),
        dict(max_seq_len=32_768),
        dict(max_seq_len=1_048_585),
        dict(tokens_per_block=128),
        dict(sparse_offload_state=object()),
    ):
        step = _step(2) | change
        assert prepare(core, step, 8, step["skip_gen"]) is None
    workspace.bypass = 65_536
    assert prepare(core, _step(2) | dict(max_seq_len=65_536), 8, False) is None
    workspace.bypass = 32_768
    core._tp4_page_size = 0
    assert prepare(core, _step(1), 4, False) is None
    core._tp4_page_size = 32
    core._tp4_iss = None
    assert prepare(core, _step(1), 4, False) is None
    workspace.prepare.assert_not_called()


def test_tp4_unanimous_bypass_vote(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _unanimous rejects mismatched bypass thresholds across ranks on CPU."""
    orig_tensor = torch.tensor
    monkeypatch.setattr(
        _tp4_iss.torch,
        "tensor",
        lambda data, dtype=None, device=None: orig_tensor(data, dtype=dtype),
    )

    def _simulate_min(peer_vote: list[int]):
        def _all_reduce(t: torch.Tensor, op: object = None) -> None:
            t.copy_(torch.minimum(t, orig_tensor(peer_vote, dtype=t.dtype)))

        return _all_reduce

    monkeypatch.setattr(_tp4_iss.dist, "all_reduce", _simulate_min([1, 65_536, -65_536]))
    assert _tp4_iss._unanimous(True, bypass=65_536) is True

    monkeypatch.setattr(_tp4_iss.dist, "all_reduce", _simulate_min([1, 32_768, -32_768]))
    assert _tp4_iss._unanimous(True, bypass=65_536) is False

    monkeypatch.setattr(_tp4_iss.dist, "all_reduce", _simulate_min([-1, 65_536, -65_536]))
    with pytest.raises(RuntimeError, match="preflight failed"):
        _tp4_iss._unanimous(True, bypass=65_536)


@pytest.mark.parametrize("batch,n", [(1, 1), (8, 1), (9, 1), (2, 4), (3, 4), (16, 4)])
def test_tp4_batched_consumer(monkeypatch: pytest.MonkeyPatch, batch: int, n: int) -> None:
    rows = batch * n
    step = _step(batch)
    step["ix_pools"] = {0: object()}
    ws = Mock(rank=2, bypass=65_536)
    ws.prepare.return_value = dict(
        shard_ctx=torch.ones(batch, dtype=torch.int32),
        shard_block_table=torch.zeros(batch, 8200, dtype=torch.int32),
        schedule=object(),
        capacity=262400,
    )
    core = SimpleNamespace(
        tp_size=4,
        _tp4_iss=ws,
        _tp4_page_size=32,
        _use_pdl=False,
        _decode=SimpleNamespace(_moe_layers=dict.fromkeys(range(1, 9))),
        _decode_low_m=object(),
        _prefill=object(),
        idx_heads=32,
        idx_dim=128,
        idx_eps=1e-5,
        idx_weight_scale=1.0,
        _rope=SimpleNamespace(indexer=object()),
    )
    select_target = modeling.MistralLarge4TpModelingV2._select_target
    md = SimpleNamespace(num_contexts=0, num_tokens=rows)
    assert select_target(core, md) is (core._decode_low_m if rows <= 8 else core._decode)
    md.num_contexts = 1
    assert select_target(core, md) is core._prefill
    iss = modeling.MistralLarge4TpModelingV2._prepare_iss_step(core, step, rows, False)
    assert iss is ws.prepare.return_value
    assert ws.prepare.call_args.args[2:] == (n, 32)
    score, select = Mock(), Mock()
    monkeypatch.setattr(modeling, "ml4_ix_q_fused", Mock())
    monkeypatch.setattr(modeling, "cute_dsl_fp8_paged_mqa_logits", score)
    monkeypatch.setattr(modeling, "tp4_iss_select", select)
    layer = SimpleNamespace(index=0, indexer=Mock(rope=True))
    output = torch.empty((rows, 2048), dtype=torch.int32)
    modeling.DecodeTarget._indexer(
        SimpleNamespace(core=core),
        step,
        torch.empty(rows, 1),
        torch.arange(rows),
        layer,
        output,
        iss=iss,
        kw=torch.empty(rows, 160),
    )
    query, _, _, lens, pages, schedule, capacity = score.call_args.args
    assert query.shape == (batch, n, 32, 128)
    assert lens is iss["shard_ctx"] and pages is iss["shard_block_table"]
    assert schedule is iss["schedule"] and capacity == 262400
    logits, global_lens, out, buffer, state, local_bnd, rank, next_n, bypass = select.call_args.args
    assert logits is score.return_value and out is output
    assert global_lens.data_ptr() == step["kv_lens_cuda"].data_ptr()
    assert buffer is ws.buffer and state is ws.state and local_bnd is ws.local_bnd
    assert (rank, next_n, bypass) == (2, n, 65_536)


@pytest.mark.parametrize("force_fabric", ["0", "1"])
def test_tp4_setup_fabric_policy_convergence_and_comm_free(
    monkeypatch: pytest.MonkeyPatch, force_fabric: str
) -> None:
    """Verify setup honors use_mnnvl_fabric_handle, converges errors, and frees split comms."""
    monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)
    monkeypatch.setenv("TRTLLM_FORCE_MNNVL_AR", force_fabric)
    mapping = Mapping(world_size=4, rank=0, tp_size=4, gpus_per_node=4)
    split_comm = Mock()
    split_comm.Get_size.return_value = 4
    split_comm.Get_rank.return_value = 0

    monkeypatch.setattr(_tp4_iss.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(_tp4_iss.dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(_tp4_iss.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(_tp4_iss.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(_tp4_iss.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(_tp4_iss.torch.cuda, "get_device_capability", lambda dev: (10, 7))
    monkeypatch.setattr(_tp4_iss.torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(
        _tp4_iss.torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(multi_processor_count=212),
    )
    monkeypatch.setattr(_tp4_iss, "_mnnvl_device_index", lambda m: 0)
    monkeypatch.setattr(
        _tp4_iss, "_unanimous", lambda ready, error=None, bypass=32_768: bool(ready)
    )
    monkeypatch.setattr(_tp4_iss, "_get_mnnvl_workspace_comm", lambda m: split_comm)
    monkeypatch.setattr(_tp4_iss, "mpi_disabled", lambda: False)
    orig_zeros = torch.zeros
    orig_ones = torch.ones
    monkeypatch.setattr(_tp4_iss.torch, "empty", lambda *a, **k: orig_ones(1, dtype=torch.int32))
    monkeypatch.setattr(_tp4_iss.torch, "zeros", lambda *a, **k: orig_zeros(1, dtype=torch.int32))
    native = Mock()
    native.ml4_tp4_iss_capacity.return_value = 64
    monkeypatch.setattr(_tp4_iss, "load_dsa_native_ops", lambda: native)

    seen_fabric: list[bool] = []
    lifecycle_events: list[str] = []
    seen_ok: list[bool] = []

    class _TrackedHandle:
        def get_uc_buffer(self, *a, **k):
            return Mock()

        def __del__(self):
            lifecycle_events.append("handle_del")

    def make_buf(comm, nbytes, m, use_fabric_handle):
        seen_fabric.append(use_fabric_handle)
        return _TrackedHandle()

    def vote_seq(outcomes: list[bool]):
        it = iter(outcomes)

        def _vote(c, ok):
            seen_ok.append(bool(ok))
            return next(it)

        return _vote

    split_comm.Free.side_effect = lambda: lifecycle_events.append("comm_free")
    monkeypatch.setattr(_tp4_iss, "_make_mnnvl_mcast_buffer", make_buf)
    monkeypatch.setattr(_tp4_iss, "_mnnvl_workspace_all_succeeded", vote_seq([True, True, False]))
    assert _tp4_iss.build_tp4_iss(mapping, multicast_available=True) is None
    assert seen_fabric == [force_fabric == "1"]
    assert seen_ok == [True, True, True]
    assert lifecycle_events == ["handle_del", "comm_free"]
    split_comm.Free.assert_called_once()

    split_comm.Free.reset_mock()
    lifecycle_events.clear()
    seen_ok.clear()
    monkeypatch.setattr(_tp4_iss, "_mnnvl_workspace_all_succeeded", vote_seq([True, False]))
    with pytest.raises(RuntimeError, match="construction failed"):
        _tp4_iss.build_tp4_iss(mapping, multicast_available=True)
    assert seen_ok == [True, True]
    assert lifecycle_events == ["handle_del", "comm_free"]
    split_comm.Free.assert_called_once()

    split_comm.Free.reset_mock()
    lifecycle_events.clear()
    seen_ok.clear()
    monkeypatch.setattr(
        _tp4_iss, "_make_mnnvl_mcast_buffer", Mock(side_effect=RuntimeError("boom"))
    )
    monkeypatch.setattr(_tp4_iss, "_mnnvl_workspace_all_succeeded", vote_seq([True, False]))
    with pytest.raises(RuntimeError, match="construction failed"):
        _tp4_iss.build_tp4_iss(mapping, multicast_available=True)
    assert seen_ok == [True, False]
    assert lifecycle_events == ["comm_free"]
    split_comm.Free.assert_called_once()

    split_comm.Free.reset_mock()
    lifecycle_events.clear()
    seen_ok.clear()
    monkeypatch.setattr(_tp4_iss, "_make_mnnvl_mcast_buffer", make_buf)
    monkeypatch.setattr(_tp4_iss, "_mnnvl_workspace_all_succeeded", vote_seq([True, True, True]))
    ws = _tp4_iss.build_tp4_iss(mapping, multicast_available=True)
    assert ws is not None and ws.owns_comm
    assert ws.bypass == 32_768
    assert seen_ok == [True, True, True]
    split_comm.Free.assert_not_called()
    ws.close()
    assert ws.closed and ws.handle is None and ws.buffer is None and ws.comm is None
    assert lifecycle_events == ["handle_del", "comm_free"]
    split_comm.Free.assert_called_once()
    ws.close()
    split_comm.Free.assert_called_once()
    with pytest.raises(RuntimeError, match="closed"):
        ws.accepts_layout(SimpleNamespace(), [])
    with pytest.raises(RuntimeError, match="closed"):
        ws.converge_warmup(32)
    with pytest.raises(RuntimeError, match="closed"):
        ws.prepare(orig_ones(1, dtype=torch.int32), orig_zeros((1, 1), dtype=torch.int32), 1, 32)

    borrowed = Mock()
    borrowed.Get_size.return_value = 4
    borrowed.Get_rank.return_value = 0
    seen_ok.clear()
    monkeypatch.setattr(_tp4_iss, "_mnnvl_workspace_all_succeeded", vote_seq([True, True, True]))
    ws_borrowed = _tp4_iss.build_tp4_iss(mapping, multicast_available=True, comm=borrowed)
    assert ws_borrowed is not None and not ws_borrowed.owns_comm
    assert seen_ok == [True, True, True]
    ws_borrowed.close()
    assert ws_borrowed.closed and ws_borrowed.handle is None and ws_borrowed.buffer is None
    borrowed.Free.assert_not_called()


def test_paged_mqa_logits_schedule_reference_and_is_valid() -> None:
    """Verify PagedMqaLogitsSchedule CELLS reference partition and input guards on CPU."""
    num_sms = 212
    for cell in paged_mqa_logits_schedule.CELLS:
        lens_list = list(cell.spec["context_lens"])
        block_kv = cell.spec["block_kv"]
        lens_1d = torch.tensor(lens_list, dtype=torch.int32)
        out = torch.empty((num_sms + 1, 2), dtype=torch.int32)
        paged_mqa_logits_schedule.is_valid(lens_1d, block_kv, num_sms, out)
        paged_mqa_logits_schedule.is_valid(lens_1d.view(-1, 1), block_kv, num_sms, out)
        ref = paged_mqa_logits_schedule.reference(lens_1d, block_kv, num_sms, out)
        ref_2d = paged_mqa_logits_schedule.reference(lens_1d.view(-1, 1), block_kv, num_sms, out)
        assert torch.equal(ref, ref_2d)
        assert tuple(ref.shape) == (num_sms + 1, 2) and ref.dtype == torch.int32
        assert ref[0].tolist() == [0, 0]
        assert ref[-1].tolist() == [len(lens_list), 0]
        # Verify monotonic non-decreasing (request, split) boundaries summing to total 256-key splits.
        expected_splits = sum(-(-length // SPLIT_KV) for length in lens_list)
        covered = 0
        for sm in range(num_sms):
            r0, s0 = ref[sm].tolist()
            r1, s1 = ref[sm + 1].tolist()
            assert (r0, s0) <= (r1, s1)
            r, s = r0, s0
            while (r, s) < (r1, s1):
                req_splits = -(-lens_list[r] // SPLIT_KV)
                end_s = s1 if r == r1 else req_splits
                covered += end_s - s
                r, s = (r + 1, 0) if r < r1 else (r1, s1)
        assert covered == expected_splits

    lens = torch.tensor([16_385], dtype=torch.int32)
    out = torch.empty((num_sms + 1, 2), dtype=torch.int32)
    with pytest.raises(ValueError, match="contiguous int32"):
        paged_mqa_logits_schedule.is_valid(lens.to(torch.int64), 64, num_sms, out)
    with pytest.raises(ValueError, match=r"\[B\] or \[B, 1\]"):
        paged_mqa_logits_schedule.is_valid(torch.zeros((1, 2), dtype=torch.int32), 64, num_sms, out)
    with pytest.raises(ValueError, match="block_kv"):
        paged_mqa_logits_schedule.is_valid(lens, 48, num_sms, out)
    with pytest.raises(ValueError, match="out must have shape"):
        paged_mqa_logits_schedule.is_valid(lens, 64, num_sms, out[:-1])


def test_tp4_prepare_routes_through_paged_mqa_logits_schedule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both Tp4IssWorkspace.prepare and _prepare_hist_iss call paged_mqa_logits_schedule."""
    ws_calls: list[tuple[tuple[int, ...], int, int, torch.Tensor]] = []
    hist_calls: list[tuple[tuple[int, ...], int, int, torch.Tensor]] = []

    def _rec_ws(ctx_lens, block_kv, num_sms, out):
        ws_calls.append((tuple(ctx_lens.shape), block_kv, num_sms, out))
        return out

    def _rec_hist(ctx_lens, block_kv, num_sms, out):
        hist_calls.append((tuple(ctx_lens.shape), block_kv, num_sms, out))
        return out

    monkeypatch.setattr(_tp4_iss, "paged_mqa_logits_schedule", _rec_ws)
    monkeypatch.setattr(_tp4_iss, "tp4_iss_prepare", Mock())
    # Build minimal Tp4IssWorkspace without CUDA or MPI.
    ws = _tp4_iss.Tp4IssWorkspace.__new__(_tp4_iss.Tp4IssWorkspace)
    object.__setattr__(ws, "closed", False)
    object.__setattr__(ws, "handle", object())
    object.__setattr__(ws, "buffer", object())
    object.__setattr__(ws, "rank", 0)
    object.__setattr__(ws, "bypass", 65_536)
    object.__setattr__(ws, "contexts", torch.zeros((16,), dtype=torch.int32))
    object.__setattr__(
        ws, "pages", torch.zeros((16 * (_tp4_iss._CAPACITY // 32),), dtype=torch.int32)
    )
    object.__setattr__(ws, "schedule", torch.zeros((213, 2), dtype=torch.int32))
    res = ws.prepare(
        torch.tensor([80_000, 90_000], dtype=torch.int32),
        torch.zeros((2, 32), dtype=torch.int32),
        4,
        32,
    )
    assert len(ws_calls) == 1
    assert ws_calls[0][:3] == ((2,), 64, 212)
    assert ws_calls[0][3] is ws.schedule
    assert res["schedule"] is ws.schedule

    monkeypatch.setattr(modeling, "paged_mqa_logits_schedule", _rec_hist)
    monkeypatch.setattr(modeling, "hist_shard_meta", Mock())
    monkeypatch.setattr(modeling, "should_use_iss", lambda *a, **kw: True)
    monkeypatch.setattr(modeling.torch.cuda, "is_current_stream_capturing", lambda: False)
    buf_sched = torch.zeros((213, 2), dtype=torch.int32)
    bufs = dict(
        shard_ctx=torch.tensor([40_000], dtype=torch.int32),
        shard_block_table=torch.zeros((1, 16), dtype=torch.int32),
        schedule=buf_sched,
        sms=212,
    )
    core = SimpleNamespace(
        _tp4_iss=None,
        _hist_workspace=object(),
        _max_ctx_len=131_072,
        _iss_stats={"capture": 0, "eager_hit": 0, "eager_miss": 0},
        _iss_logged_capture=True,
        _iss_logged_eager_hit=True,
        tp_size=8,
        tp_rank=0,
        _ensure_hist_buffers=lambda cap, tpb, dev: bufs,
    )
    step = dict(
        num_seqs=1,
        num_contexts=0,
        tokens_per_block=32,
        max_seq_len=131_072,
        kv_lens_host=[131_072],
        kv_lens_cuda=torch.tensor([131_072], dtype=torch.int32),
        indexer_k_cache_block_offsets=torch.zeros((1, 64), dtype=torch.int32),
        sparse_offload_state=None,
    )
    out_bufs = modeling.MistralLarge4TpModelingV2._prepare_iss_step(core, step, 4, False)
    assert out_bufs is bufs
    assert len(hist_calls) == 1
    assert hist_calls[0][:3] == ((1,), 64, 212)
    assert hist_calls[0][3] is buf_sched
