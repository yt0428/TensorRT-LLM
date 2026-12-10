# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for unified node/device topology planning (``execution/topology.py``)."""

from __future__ import annotations

import pytest

from agent_flow.workflows.perf_optimize_v2.execution import (
    NodeSlot,
    WorldSpec,
    build_world_specs,
    plan_world_layout,
)


def test_plan_world_layout_single_node_and_multinode_agg() -> None:
    """Verify single-node TP4 and multi-node TP8/DEP8/TP16 whole-node placement."""
    # Single-node TP4 on 4-GPU node
    nodes_tp4, layout_tp4 = plan_world_layout([("agg_server", "agg", 4)], gpus_per_node=4)
    assert nodes_tp4 == 1
    assert layout_tp4 == {"agg_server": NodeSlot(node=0, nodes=1, devices=(0, 1, 2, 3))}
    assert layout_tp4["agg_server"].ranks == 4
    assert layout_tp4["agg_server"].cuda_visible_devices == "0,1,2,3"

    # Multi-node TP8 / DEP8 (2N x 4G)
    nodes_tp8, layout_tp8 = plan_world_layout([("agg_server", "agg", 8)], gpus_per_node=4)
    assert nodes_tp8 == 2
    assert layout_tp8 == {"agg_server": NodeSlot(node=0, nodes=2, devices=(0, 1, 2, 3))}
    assert layout_tp8["agg_server"].ranks == 8

    # Multi-node TP16 (4N x 4G)
    nodes_tp16, layout_tp16 = plan_world_layout([("agg_server", "agg", 16)], gpus_per_node=4)
    assert nodes_tp16 == 4
    assert layout_tp16 == {"agg_server": NodeSlot(node=0, nodes=4, devices=(0, 1, 2, 3))}
    assert layout_tp16["agg_server"].ranks == 16

    # Empty worlds -> 0 nodes, empty layout
    assert plan_world_layout([], gpus_per_node=4) == (0, {})


def test_plan_world_layout_disagg_2p1d_4p2d_6p2d() -> None:
    """Verify Disagg 2P1D, 4P2D, and 6P2D multi-node whole-node layouts."""
    # 2P1D: 2x 1N(4G) CTX + 1x 2N(8G) GEN = 4 nodes
    worlds_2p1d = [("ctx_0", "ctx", 4), ("ctx_1", "ctx", 4), ("gen_0", "gen", 8)]
    nodes_2p1d, layout_2p1d = plan_world_layout(worlds_2p1d, gpus_per_node=4)
    assert nodes_2p1d == 4
    assert layout_2p1d == {
        "ctx_0": NodeSlot(node=0, nodes=1, devices=(0, 1, 2, 3)),
        "ctx_1": NodeSlot(node=1, nodes=1, devices=(0, 1, 2, 3)),
        "gen_0": NodeSlot(node=2, nodes=2, devices=(0, 1, 2, 3)),
    }

    # 4P2D: 4x 1N(4G) CTX + 2x 2N(8G) GEN = 8 nodes
    worlds_4p2d = [
        *((f"ctx_{i}", "ctx", 4) for i in range(4)),
        *((f"gen_{i}", "gen", 8) for i in range(2)),
    ]
    nodes_4p2d, layout_4p2d = plan_world_layout(worlds_4p2d, gpus_per_node=4)
    assert nodes_4p2d == 8
    assert [layout_4p2d[name].node for name, _, _ in worlds_4p2d] == [0, 1, 2, 3, 4, 6]
    assert [layout_4p2d[name].nodes for name, _, _ in worlds_4p2d] == [1, 1, 1, 1, 2, 2]

    # 6P2D: 6x 1N(4G) CTX + 2x 2N(8G) GEN = 10 nodes
    worlds_6p2d = [
        *((f"ctx_{i}", "ctx", 4) for i in range(6)),
        *((f"gen_{i}", "gen", 8) for i in range(2)),
    ]
    nodes_6p2d, layout_6p2d = plan_world_layout(worlds_6p2d, gpus_per_node=4)
    assert nodes_6p2d == 10
    assert [layout_6p2d[name].node for name, _, _ in worlds_6p2d] == [0, 1, 2, 3, 4, 5, 6, 8]
    assert [layout_6p2d[name].nodes for name, _, _ in worlds_6p2d] == [1, 1, 1, 1, 1, 1, 2, 2]


def test_plan_world_layout_subnode_gpu_packing_zero_waste() -> None:
    """Verify two TP2 worlds share one 4-GPU node with disjoint device masks (0,1) and (2,3)."""
    nodes_pack, layout_pack = plan_world_layout(
        [("ctx_0", "ctx", 2), ("gen_0", "gen", 2)],
        gpus_per_node=4,
    )
    assert nodes_pack == 1
    assert layout_pack["ctx_0"] == NodeSlot(node=0, nodes=1, devices=(0, 1))
    assert layout_pack["gen_0"] == NodeSlot(node=0, nodes=1, devices=(2, 3))

    # Mixed sub-node + multi-node: two TP2 pack onto node 0, then TP8 takes whole nodes 1..2.
    nodes_mix, layout_mix = plan_world_layout(
        [("ctx_0", "ctx", 2), ("ctx_1", "ctx", 2), ("gen_0", "gen", 8)],
        gpus_per_node=4,
    )
    assert nodes_mix == 3
    assert layout_mix["ctx_0"] == NodeSlot(node=0, nodes=1, devices=(0, 1))
    assert layout_mix["ctx_1"] == NodeSlot(node=0, nodes=1, devices=(2, 3))
    assert layout_mix["gen_0"] == NodeSlot(node=1, nodes=2, devices=(0, 1, 2, 3))

    # Sub-node overflow onto fresh node: TP3 + TP2 on 4-GPU node -> node 0 (0,1,2) & node 1 (0,1).
    nodes_ovf, layout_ovf = plan_world_layout(
        [("ctx_0", "ctx", 3), ("gen_0", "gen", 2)],
        gpus_per_node=4,
    )
    assert nodes_ovf == 2
    assert layout_ovf["ctx_0"] == NodeSlot(node=0, nodes=1, devices=(0, 1, 2))
    assert layout_ovf["gen_0"] == NodeSlot(node=1, nodes=1, devices=(0, 1))


def test_plan_world_layout_rejects_non_divisible_cross_node_and_invalid_inputs() -> None:
    """Illegal cross-node parallelism (e.g. TP6 on 4-GPU nodes) and bad inputs raise ValueError."""
    with pytest.raises(ValueError, match="multiple of 4"):
        plan_world_layout([("agg_server", "agg", 6)], gpus_per_node=4)

    with pytest.raises(ValueError, match="multiple of 4"):
        plan_world_layout([("ctx_0", "ctx", 4), ("gen_0", "gen", 10)], gpus_per_node=4)

    with pytest.raises(ValueError, match="duplicate world name"):
        plan_world_layout([("ctx_0", "ctx", 2), ("ctx_0", "ctx", 2)], gpus_per_node=4)

    with pytest.raises(ValueError, match="gpus_per_node"):
        plan_world_layout([("agg_server", "agg", 4)], gpus_per_node=0)

    with pytest.raises(ValueError, match="ranks"):
        plan_world_layout([("agg_server", "agg", 0)], gpus_per_node=4)


def test_build_world_specs_and_validation() -> None:
    """Verify WorldSpec construction, serialization, and invariant validation."""
    total_nodes, worlds = build_world_specs(
        [
            ("ctx_0", "ctx", 2, "/run/ctx.yaml", {"CUDA_DEVICE_MAX_CONNECTIONS": "32"}),
            ("gen_0", "gen", 2, "/run/gen.yaml", {"CUDA_DEVICE_MAX_CONNECTIONS": "8"}),
        ],
        gpus_per_node=4,
    )
    assert total_nodes == 1
    assert len(worlds) == 2
    assert worlds[0].slot == NodeSlot(node=0, nodes=1, devices=(0, 1))
    assert worlds[1].slot == NodeSlot(node=0, nodes=1, devices=(2, 3))
    assert worlds[0].cuda_visible_devices == "0,1"
    assert worlds[1].cuda_visible_devices == "2,3"
    assert worlds[0].to_dict()["config_path"] == "/run/ctx.yaml"
    assert worlds[1].to_dict()["env"] == {"CUDA_DEVICE_MAX_CONNECTIONS": "8"}

    with pytest.raises(ValueError, match="ranks"):
        WorldSpec(name="bad", role="agg", ranks=8, node=0, nodes=1, devices=(0, 1, 2, 3))
