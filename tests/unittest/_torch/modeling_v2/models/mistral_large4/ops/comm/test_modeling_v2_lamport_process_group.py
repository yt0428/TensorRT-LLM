# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for the Lamport process group's cross-node rendezvous."""

import os
import socket
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
import torch.distributed as dist

from tensorrt_llm import _utils as trtllm_utils
from tensorrt_llm._torch.disaggregation.native import utils as native_utils
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import _lamport

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def process_group(monkeypatch):
    for name in ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE"):
        monkeypatch.setenv(name, "")
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    initialize = Mock()
    monkeypatch.setattr(dist, "init_process_group", initialize)
    return initialize


def _mpi_comm(monkeypatch, rank, address=None, size=8):
    """The engine's communicator (`tensorrt_llm._utils.mpi_comm()`) as rank `rank` of `size`.
    `MPI.COMM_WORLD` is a larger world that nothing may use."""
    comm = Mock()
    comm.Get_size.return_value = size
    comm.Get_rank.return_value = rank
    comm.bcast.side_effect = lambda value, root: value if rank == root else address
    monkeypatch.setattr(trtllm_utils, "mpi_comm", lambda: comm)
    world = Mock(side_effect=AssertionError("COMM_WORLD is not the engine's communicator"))
    world.Get_size.side_effect = world.Get_rank.side_effect = world.bcast.side_effect = (
        AssertionError("COMM_WORLD is not the engine's communicator")
    )
    monkeypatch.setitem(
        sys.modules, "mpi4py", SimpleNamespace(MPI=SimpleNamespace(COMM_WORLD=world))
    )
    return comm


def test_mpi_root_broadcasts_routable_address_for_loopback_hostname(monkeypatch, process_group):
    comm = _mpi_comm(monkeypatch, rank=0)
    monkeypatch.setattr(socket, "gethostname", lambda: "rank-zero")
    monkeypatch.setattr(socket, "gethostbyname", lambda name: "127.0.1.1")
    listener = MagicMock()
    listener.__enter__.return_value = listener
    listener.getsockname.return_value = ("0.0.0.0", 23456)
    route = MagicMock()
    route.__enter__.return_value = route
    route.getsockname.return_value = ("10.20.30.40", 54321)
    monkeypatch.setattr(
        socket,
        "socket",
        lambda family=socket.AF_INET, kind=socket.SOCK_STREAM: (
            route if kind == socket.SOCK_DGRAM else listener
        ),
    )

    assert _lamport.ensure_process_group(rank=0, world=8) is True

    listener.bind.assert_called_once_with(("", 0))
    route.connect.assert_called_once_with(("10.255.255.255", 1))
    comm.bcast.assert_called_once_with(("10.20.30.40", 23456), root=0)
    assert os.environ["MASTER_ADDR"] == "10.20.30.40"
    assert os.environ["MASTER_PORT"] == "23456"
    process_group.assert_called_once_with(
        backend="nccl", rank=0, world_size=8, device_id=torch.device("cuda", 2)
    )


def test_explicit_rendezvous_environment_skips_discovery(monkeypatch, process_group):
    for name, value in {
        "MASTER_ADDR": "explicit-master.example",
        "MASTER_PORT": "34567",
        "RANK": "3",
        "WORLD_SIZE": "8",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setitem(sys.modules, "mpi4py", None)
    discover = Mock(side_effect=AssertionError("Explicit rendezvous must not discover an address"))
    monkeypatch.setattr(native_utils, "get_local_ip", discover)

    assert _lamport.ensure_process_group(rank=3, world=8) is True

    discover.assert_not_called()
    assert os.environ["MASTER_ADDR"] == "explicit-master.example"
    assert os.environ["MASTER_PORT"] == "34567"
    process_group.assert_called_once_with(
        backend="nccl", rank=3, world_size=8, device_id=torch.device("cuda", 2)
    )


def test_mpi_nonroot_uses_broadcast_address(monkeypatch, process_group):
    comm = _mpi_comm(monkeypatch, rank=5, address=("10.20.30.40", 23456))
    discover = Mock(side_effect=AssertionError("Only rank zero chooses the rendezvous address"))
    monkeypatch.setattr(native_utils, "get_local_ip", discover)
    open_socket = Mock(side_effect=AssertionError("Only rank zero chooses the rendezvous port"))
    monkeypatch.setattr(socket, "socket", open_socket)

    assert _lamport.ensure_process_group(rank=5, world=8) is True

    discover.assert_not_called()
    open_socket.assert_not_called()
    comm.bcast.assert_called_once_with(None, root=0)
    assert os.environ["MASTER_ADDR"] == "10.20.30.40"
    assert os.environ["MASTER_PORT"] == "23456"
    process_group.assert_called_once_with(
        backend="nccl", rank=5, world_size=8, device_id=torch.device("cuda", 2)
    )


def test_existing_group_and_disaggregated_communicator(monkeypatch, process_group):
    """Existing process group is reused; disaggregated ranks use their own MPI communicator
    and reject mismatched communicators."""
    # Disaggregated generation server (8 ranks inside a 12-rank MPI world).
    for name, value in {
        "MASTER_ADDR": "world-master.example",
        "MASTER_PORT": "29500",
        "RANK": "9",
        "WORLD_SIZE": "12",
    }.items():
        monkeypatch.setenv(name, value)
    comm = _mpi_comm(monkeypatch, rank=5, address=("10.20.30.40", 23456))
    assert _lamport.ensure_process_group(rank=5, world=8) is True
    comm.bcast.assert_called_once_with(None, root=0)
    assert os.environ["MASTER_ADDR"] == "10.20.30.40"
    assert os.environ["MASTER_PORT"] == "23456"

    # Mismatched communicator is refused before init_process_group.
    process_group.reset_mock()
    _mpi_comm(monkeypatch, rank=9, size=12)
    with pytest.raises(AssertionError, match="rank 9 of 12"):
        _lamport.ensure_process_group(rank=5, world=8)
    process_group.assert_not_called()

    # Already-initialized process group is returned as-is without reinitializing.
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(dist, "get_rank", lambda: 6)
    assert _lamport.ensure_process_group(rank=6, world=8) is False
    process_group.assert_not_called()


def test_build_workspace_sizes_ready_flags_by_four_row_blocks(monkeypatch):
    import torch.distributed._symmetric_memory as symm_mem

    allocations = []

    def fake_empty(shape, *, dtype, device):
        allocations.append((tuple(shape), dtype))
        return torch.empty(shape, dtype=dtype, device="cpu")

    class _FakeHandle:
        multicast_ptr = 0

        def __init__(self, tensor):
            self._tensor = tensor

        def get_buffer(self, peer, shape, dtype):
            assert tuple(shape) == tuple(self._tensor.shape)
            assert dtype == self._tensor.dtype
            return self._tensor

    monkeypatch.setattr(_lamport, "ensure_process_group", lambda rank, world: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    cap = [(10, 7)]
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: cap[0])
    monkeypatch.setattr(symm_mem, "empty", fake_empty)
    monkeypatch.setattr(symm_mem, "rendezvous", lambda tensor, group: _FakeHandle(tensor))
    monkeypatch.setattr(
        torch, "zeros", lambda size, dtype, device: torch.empty(size, dtype=dtype, device="cpu")
    )
    monkeypatch.setattr(
        torch, "tensor", lambda data, dtype, device: torch.as_tensor(data, dtype=dtype)
    )
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, op, group: None)
    recorded: dict[str, dict] = {}

    def _rec(name: str):
        def _fn(*_a, **kw):
            if kw.get("add_second_input"):
                key = f"{name}_add2"
            elif kw.get("skip_publish"):
                if (
                    name == "fused"
                    and f"{name}_skip_publish" in recorded
                    and kw.get("ctas_per_row") != _lamport._MID_CTAS_PER_ROW
                ):
                    key = f"{name}_skip_publish_moe"
                else:
                    key = f"{name}_skip_publish"
            else:
                key = name
            if kw.get("ctas_per_row") == _lamport._MID_CTAS_PER_ROW:
                key = f"{key}_mid"
            recorded[key] = dict(kw)
            return key

        return _fn

    monkeypatch.setattr(_lamport._ar, "compile_pure_for_rank", _rec("pure"))
    monkeypatch.setattr(_lamport._ar, "compile_fused_for_rank", _rec("fused"))
    monkeypatch.setattr(_lamport._ar, "compile_fused_out_quant_for_rank", _rec("quant"))
    monkeypatch.setattr(_lamport._ar, "compile_fused_twoshot_for_rank", _rec("twoshot"))
    monkeypatch.setattr(
        _lamport._ar, "compile_fused_twoshot_out_quant_for_rank", _rec("twoshot_quant")
    )

    ws = _lamport.build_workspace(
        hidden=8, eps=1e-5, max_rows=32768, rank=0, world=8, add_second_input=True
    )
    assert allocations == [
        ((3, 8, 32768 * 8), torch.bfloat16),
        ((3, 2, 8192), torch.int32),
    ]
    assert tuple(ws.flags.shape) == (3, 2, 8192)
    assert ws.flags.numel() * ws.flags.element_size() == 192 * 1024
    assert all(tuple(pf.shape) == (3, 2, 8192) for pf in ws.peer_flags)
    assert ws.fused_skip_publish is None
    assert recorded["pure"]["pure_elide_self_rank"] is True
    # SM107 leaves parallel_poll_peers unset so SM107 TP8/TP16 uses its tuned heuristic.
    for key in ("pure", "fused", "fused_add2", "quant", "twoshot"):
        assert "parallel_poll_peers" not in recorded[key]

    # SM103 (GB300) explicitly enables parallel_poll_peers on fused compiles; skip_publish
    # compiles only when multicast is available.
    cap[0] = (10, 3)
    recorded.clear()
    ws_no_mc = _lamport.build_workspace(
        hidden=8,
        eps=1e-5,
        max_rows=32768,
        rank=0,
        world=8,
        add_second_input=True,
        skip_publish=True,
    )
    assert ws_no_mc.fused_skip_publish is None
    assert ws_no_mc.fused_quant_skip_publish is None
    assert "parallel_poll_peers" not in recorded["pure"]
    assert "parallel_poll_peers" not in recorded["twoshot"]
    for key in ("fused", "fused_add2", "quant"):
        assert recorded[key]["parallel_poll_peers"] is True

    class _FakeMcHandle(_FakeHandle):
        multicast_ptr = 0x10000

    monkeypatch.setattr(symm_mem, "rendezvous", lambda tensor, group: _FakeMcHandle(tensor))
    recorded.clear()
    ws_mc = _lamport.build_workspace(
        hidden=8,
        eps=1e-5,
        max_rows=32768,
        rank=0,
        world=4,
        add_second_input=True,
        skip_publish=True,
        twoshot_quant=True,
    )
    assert ws_mc.fused_skip_publish == "fused_skip_publish"
    assert recorded["fused_skip_publish"]["skip_publish"] is True
    assert recorded["fused_skip_publish"]["multicast_publish"] is True
    assert recorded["fused_skip_publish"]["elide_self_rank"] is False
    assert recorded["fused_skip_publish"]["pdl_release_policy"] == "entry"
    assert ws_mc.fused_skip_publish_moe == ws_mc.fused_skip_publish
    assert ws_mc.fused_quant_skip_publish == "quant_skip_publish"
    assert recorded["quant_skip_publish"]["skip_publish"] is True
    assert recorded["quant_skip_publish"]["multicast_publish"] is True
    assert recorded["quant_skip_publish"]["elide_self_rank"] is False
    assert ws_mc.fused_twoshot_quant == "twoshot_quant"
    assert recorded["twoshot_quant"]["pdl_release_policy"] == "output_safe"
    # SM103 world=4 preserves HEAD two-shot defaults and TWOSHOT_ABOVE unchanged.
    assert "direct" not in recorded["twoshot"]
    assert "clear_mode" not in recorded["twoshot"]
    assert tuple(ws_mc.flags.shape) == (3, 2, 8192)
    assert ws_mc.twoshot_above == _lamport.TWOSHOT_ABOVE
    assert ws_no_mc.twoshot_above == _lamport.TWOSHOT_ABOVE
    assert "direct" not in recorded["pure"]
    assert ws.fused_twoshot_quant is None
    assert ws_mc.fused_mid is None

    # SM103 world=8 and world=16 with hidden=6144 compile dual-geometry mid-M kernels (c4_t256),
    # elide_self_rank on skip_publish for world>=16 only, and 152-SM NVLS two-shot (rows_per_cta=2, tpb=768).
    for world_sz, expect_low_tpb, expect_ts_above, expect_elide in (
        (8, None, 640, False),
        (16, 96, 384, True),
    ):
        recorded.clear()
        ws_w = _lamport.build_workspace(
            hidden=6144,
            eps=1e-5,
            max_rows=64,
            rank=0,
            world=world_sz,
            add_second_input=True,
            skip_publish=True,
        )
        assert ws_w.fused_mid == "fused_mid"
        assert ws_w.fused_quant_mid == "quant_mid"
        assert ws_w.fused_add2_mid == "fused_add2_mid"
        assert ws_w.fused_skip_publish_mid == "fused_skip_publish_mid"
        assert ws_w.fused_quant_skip_publish_mid == "quant_skip_publish_mid"
        assert ws_w.twoshot_above == expect_ts_above
        assert tuple(ws_w.flags.shape) == (3, 2, 32)
        assert recorded["twoshot"]["direct"] == 0
        assert recorded["twoshot"]["max_ctas"] == 152
        assert recorded["twoshot"]["consumer_ctas"] == 0
        assert recorded["twoshot"]["rows_per_cta"] == 2
        assert recorded["twoshot"]["threads_per_block"] == 768
        assert recorded["twoshot"]["clear_mode"] == 2
        assert recorded["twoshot"]["early_release_sum"] is True
        assert recorded["fused"].get("fused_threads_per_block") == expect_low_tpb
        assert recorded["quant"].get("threads_per_block") == expect_low_tpb
        assert recorded["fused_mid"]["ctas_per_row"] == 4
        assert recorded["fused_mid"]["fused_threads_per_block"] == 256
        assert recorded["quant_mid"]["ctas_per_row"] == 4
        assert recorded["quant_mid"]["threads_per_block"] == 256
        assert recorded["fused_skip_publish"]["elide_self_rank"] is expect_elide
        assert recorded["fused_skip_publish"]["pdl_release_policy"] == "entry"
        if expect_elide:
            assert ws_w.fused_skip_publish_moe == "fused_skip_publish_moe"
            assert recorded["fused_skip_publish_moe"]["elide_self_rank"] is False
            assert recorded["fused_skip_publish_moe"]["pdl_release_policy"] == "entry"
        else:
            assert ws_w.fused_skip_publish_moe == ws_w.fused_skip_publish
        assert recorded["fused_skip_publish_mid"]["elide_self_rank"] is expect_elide
        assert recorded["fused_skip_publish_mid"]["pdl_release_policy"] == "entry"
        assert recorded["quant_skip_publish_mid"]["elide_self_rank"] is expect_elide
        assert recorded["fused"]["pdl_release_policy"] == "entry"
        assert recorded["fused_mid"]["pdl_release_policy"] == "entry"

    # Other capabilities explicitly disable parallel_poll_peers on fused compiles.
    cap[0] = (10, 0)
    recorded.clear()
    _lamport.build_workspace(
        hidden=8, eps=1e-5, max_rows=32768, rank=0, world=8, add_second_input=True
    )
    for key in ("fused", "fused_add2", "quant"):
        assert recorded[key]["parallel_poll_peers"] is False

    allocations.clear()
    ws_odd = _lamport.build_workspace(hidden=8, eps=1e-5, max_rows=10, rank=0, world=4)
    assert allocations == [
        ((3, 4, 10 * 8), torch.bfloat16),
        ((3, 2, 3), torch.int32),
    ]
    assert tuple(ws_odd.flags.shape) == (3, 2, 3)


def test_cute_dsl_allreduce_add_rmsnorm_rejects_read_self_from_peer_at_mid_rows(monkeypatch):
    """`skip_publish=True, read_self_from_peer=True` must fail at `rows >= MID_ROWS_MIN`
    instead of falling through to `elide_self_rank=True` `fused_skip_publish_mid`."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm import (
        cute_dsl_allreduce_add_rmsnorm as ar_mod,
    )

    called: list[str] = []
    ws = SimpleNamespace(
        max_rows=64,
        twoshot_above=384,
        fused=lambda *a: called.append("fused"),
        fused_mid=lambda *a: called.append("fused_mid"),
        fused_twoshot=lambda *a: called.append("fused_twoshot"),
        fused_skip_publish=lambda *a: called.append("fused_skip_publish"),
        fused_skip_publish_moe=lambda *a: called.append("fused_skip_publish_moe"),
        fused_skip_publish_mid=lambda *a: called.append("fused_skip_publish_mid"),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(ar_mod, "tail", lambda _ws, fused=True: [])

    op = ar_mod.cute_dsl_allreduce_add_rmsnorm
    w = torch.empty(8, dtype=torch.bfloat16)

    for bad_rows in (_lamport.MID_ROWS_MIN, _lamport.MID_ROWS_MIN + 4):
        p = torch.empty((bad_rows, 8), dtype=torch.bfloat16)
        r = torch.empty_like(p)
        o = torch.empty_like(p)
        with pytest.raises(AssertionError, match="read_self_from_peer"):
            op.is_valid(p, r, w, o, ws, skip_publish=True, read_self_from_peer=True)
        with pytest.raises(ValueError, match="read_self_from_peer"):
            op(p, r, w, o, ws, skip_publish=True, read_self_from_peer=True)
    assert called == []

    # Below MID_ROWS_MIN, read_self_from_peer routes to fused_skip_publish_moe.
    low_rows = _lamport.MID_ROWS_MIN - 1
    p_low = torch.empty((low_rows, 8), dtype=torch.bfloat16)
    op.is_valid(p_low, p_low, w, p_low, ws, skip_publish=True, read_self_from_peer=True)
    op(p_low, p_low, w, p_low, ws, skip_publish=True, read_self_from_peer=True)
    assert called == ["fused_skip_publish_moe"]

    # At MID_ROWS_MIN without read_self_from_peer, skip_publish routes to fused_skip_publish_mid.
    called.clear()
    p_mid = torch.empty((_lamport.MID_ROWS_MIN, 8), dtype=torch.bfloat16)
    op.is_valid(p_mid, p_mid, w, p_mid, ws, skip_publish=True, read_self_from_peer=False)
    op(p_mid, p_mid, w, p_mid, ws, skip_publish=True, read_self_from_peer=False)
    assert called == ["fused_skip_publish_mid"]
