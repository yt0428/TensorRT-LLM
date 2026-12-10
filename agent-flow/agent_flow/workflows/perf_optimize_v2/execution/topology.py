# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified node/device topology planning for Agg and Disagg worlds.

Provides :class:`NodeSlot`, :class:`WorldSpec`, and :func:`plan_world_layout` so
single-node, multi-node Agg, disaggregated ``xPyD``, and sub-node GPU-packed
deployments share one placement calculation without duplicate node-offset arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


def _validate_positive_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be an integer >= 1, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class NodeSlot:
    """Placement of one server world: starting node, node span, and per-node GPU indices."""

    node: int
    nodes: int
    devices: tuple[int, ...]

    def __post_init__(self) -> None:
        if isinstance(self.node, bool) or not isinstance(self.node, int) or self.node < 0:
            raise ValueError(f"NodeSlot.node must be an integer >= 0, got {self.node!r}")
        _validate_positive_int(self.nodes, label="NodeSlot.nodes")
        if not self.devices:
            raise ValueError("NodeSlot.devices must be non-empty")
        for dev in self.devices:
            if isinstance(dev, bool) or not isinstance(dev, int) or dev < 0:
                raise ValueError(f"NodeSlot.devices entries must be integers >= 0, got {dev!r}")
        if len(set(self.devices)) != len(self.devices):
            raise ValueError(f"NodeSlot.devices must be unique, got {self.devices!r}")

    @property
    def ranks(self) -> int:
        """Total GPU ranks occupied by this slot (``nodes * len(devices)``)."""
        return self.nodes * len(self.devices)

    @property
    def cuda_visible_devices(self) -> str:
        """Comma-separated ``CUDA_VISIBLE_DEVICES`` mask for each node in this slot."""
        return ",".join(str(d) for d in self.devices)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this slot to a JSON-compatible dictionary."""
        return {
            "node": self.node,
            "nodes": self.nodes,
            "devices": list(self.devices),
        }


@dataclass(frozen=True)
class WorldSpec:
    """Unified server world description across single-node, multi-node Agg, and Disagg layouts."""

    name: str
    role: str
    ranks: int
    node: int
    nodes: int
    devices: tuple[int, ...]
    config_path: str = ""
    env: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"WorldSpec.name must be a non-empty string, got {self.name!r}")
        if not isinstance(self.role, str) or not self.role.strip():
            raise ValueError(f"WorldSpec.role must be a non-empty string, got {self.role!r}")
        _validate_positive_int(self.ranks, label="WorldSpec.ranks")
        slot = NodeSlot(node=self.node, nodes=self.nodes, devices=tuple(self.devices))
        if slot.ranks != self.ranks:
            raise ValueError(
                f"WorldSpec `{self.name}` ranks ({self.ranks}) != "
                f"nodes ({self.nodes}) * len(devices) ({len(self.devices)})"
            )

    @property
    def slot(self) -> NodeSlot:
        """Return the underlying :class:`NodeSlot` for this world."""
        return NodeSlot(node=self.node, nodes=self.nodes, devices=self.devices)

    @property
    def gpus_per_node(self) -> int:
        """Number of GPUs occupied on each node of this world."""
        return len(self.devices)

    @property
    def cuda_visible_devices(self) -> str:
        """Comma-separated ``CUDA_VISIBLE_DEVICES`` mask for this world."""
        return ",".join(str(d) for d in self.devices)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this world specification to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "role": self.role,
            "ranks": self.ranks,
            "node": self.node,
            "nodes": self.nodes,
            "devices": list(self.devices),
            "config_path": self.config_path,
            "env": {str(k): str(v) for k, v in self.env.items()},
        }


def plan_world_layout(
    worlds: Sequence[tuple[str, str, int]],
    *,
    gpus_per_node: int,
) -> tuple[int, dict[str, NodeSlot]]:
    """Compute ``(total_nodes, {world_name: NodeSlot})`` for ``(name, role, ranks)`` worlds.

    Placement policy:
    - Sub-node worlds (``ranks <= gpus_per_node``) pack onto the current node while enough
      free devices remain, otherwise advance to a fresh node (e.g. two ``TP2`` worlds share
      one 4-GPU node as ``(0, 1)`` and ``(2, 3)`` with zero GPU waste).
    - Cross-node worlds (``ranks > gpus_per_node``) occupy whole nodes and require
      ``ranks % gpus_per_node == 0``; non-divisible cross-node parallelism (such as ``TP6``
      on 4-GPU nodes) raises :class:`ValueError`.
    """
    per_node = _validate_positive_int(gpus_per_node, label="gpus_per_node")
    if not worlds:
        return 0, {}

    node = 0
    used = 0
    layout: dict[str, NodeSlot] = {}

    for entry in worlds:
        if len(entry) != 3:
            raise ValueError(f"each world entry must be a (name, role, ranks) 3-tuple: {entry!r}")
        raw_name, raw_role, raw_ranks = entry
        name = str(raw_name).strip()
        role = str(raw_role).strip()
        if not name:
            raise ValueError("world name must be non-empty")
        if not role:
            raise ValueError(f"world `{name}` role must be non-empty")
        if name in layout:
            raise ValueError(f"duplicate world name: {name!r}")
        ranks = _validate_positive_int(raw_ranks, label=f"world `{name}` ranks")

        if used and ranks > per_node - used:
            node += 1
            used = 0

        if ranks <= per_node:
            layout[name] = NodeSlot(
                node=node,
                nodes=1,
                devices=tuple(range(used, used + ranks)),
            )
            used += ranks
        elif ranks % per_node != 0:
            raise ValueError(
                f"world `{name}` (role={role!r}) requires {ranks} ranks on "
                f"{per_node}-GPU nodes: a world wider than one node must take whole nodes "
                f"(a multiple of {per_node} ranks)"
            )
        else:
            whole = ranks // per_node
            layout[name] = NodeSlot(
                node=node,
                nodes=whole,
                devices=tuple(range(per_node)),
            )
            node = node + whole - 1
            used = per_node

        if used == per_node:
            node += 1
            used = 0

    total_nodes = node + (1 if used else 0)
    return total_nodes, layout


def build_world_specs(
    world_defs: Sequence[tuple[str, str, int, str, Mapping[str, str]]],
    *,
    gpus_per_node: int,
) -> tuple[int, tuple[WorldSpec, ...]]:
    """Plan layout and construct :class:`WorldSpec` instances in declaration order."""
    total_nodes, layout = plan_world_layout(
        [(name, role, ranks) for name, role, ranks, _cfg, _env in world_defs],
        gpus_per_node=gpus_per_node,
    )
    specs = tuple(
        WorldSpec(
            name=name,
            role=role,
            ranks=ranks,
            node=layout[name].node,
            nodes=layout[name].nodes,
            devices=layout[name].devices,
            config_path=config_path,
            env=dict(env),
        )
        for name, role, ranks, config_path, env in world_defs
    )
    return total_nodes, specs


__all__ = [
    "NodeSlot",
    "WorldSpec",
    "build_world_specs",
    "plan_world_layout",
]
