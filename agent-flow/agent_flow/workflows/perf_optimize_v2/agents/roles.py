# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit per-role agent routing for ``perf_optimize_v2``.

Every role (``planner``, ``analyst``, ``optimizer``, ``challenger``, and the reserved
infrastructure operations role ``executor``) resolves its backend, model, and
reasoning effort strictly from ``agents.defaults`` and ``agents.roles.<role>`` in the
merged task/site spec. Nothing is inferred from host environment variables so runs remain
reproducible across machines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..spec.site_schema import AGENT_BACKENDS, validate_agents_block

EXECUTOR_ROLE: str = "executor"
PLANNER_ROLES: frozenset[str] = frozenset({"planner"})
WORKER_ROLES: tuple[str, ...] = ("analyst", "optimizer", "challenger")
RESERVED_OPS_ROLES: frozenset[str] = frozenset({EXECUTOR_ROLE})
ROLES: tuple[str, ...] = ("planner", "analyst", "optimizer", "challenger", EXECUTOR_ROLE)
READ_ONLY_ROLES: frozenset[str] = frozenset({"analyst", "challenger"})
STATELESS_ROLES: frozenset[str] = frozenset({"challenger"})
AGENTS_FIELD = "agents"


class AgentConfigError(ValueError):
    """Raised when a role lacks an explicit backend or model in the spec."""


@dataclass(frozen=True)
class RoleAgentConfig:
    """Resolved runtime routing for one ``perf_optimize_v2`` role."""

    role: str
    backend: str
    model: str
    reasoning_effort: str | None = None
    extra_mcp_servers: dict[str, Any] | None = None
    stateless: bool = False
    read_only: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "role": self.role,
            "backend": self.backend,
            "model": self.model,
            "stateless": self.stateless,
            "read_only": self.read_only,
        }
        if self.reasoning_effort is not None:
            out["reasoning_effort"] = self.reasoning_effort
        if self.extra_mcp_servers:
            out["extra_mcp_servers"] = dict(self.extra_mcp_servers)
        return out


def resolve_role_agents(
    task_data: Mapping[str, Any],
    *,
    roles: Sequence[str] = ROLES,
) -> dict[str, RoleAgentConfig]:
    """Resolve explicit agent configs for ``roles`` without inheriting host defaults.

    If a role overrides ``backend`` to a backend different from ``agents.defaults.backend``,
    that role must also explicitly declare its own ``model`` (cross-backend model
    inheritance is rejected).
    """
    unknown_requested = [r for r in roles if r not in ROLES]
    if unknown_requested:
        raise AgentConfigError(
            f"unknown role(s) {unknown_requested}; valid roles are {list(ROLES)}"
        )

    agents = task_data.get(AGENTS_FIELD)
    if not isinstance(agents, Mapping):
        raise AgentConfigError(
            f"spec states no '{AGENTS_FIELD}' mapping for {', '.join(roles)}: "
            "declare `agents.defaults: {backend, model}` or per-role `agents.roles.<role>`"
        )

    validation_errors: list[str] = []
    validate_agents_block(agents, validation_errors, known_roles=ROLES)
    if validation_errors:
        raise AgentConfigError(
            "invalid 'agents' configuration:\n  - " + "\n  - ".join(validation_errors)
        )

    defaults = agents.get("defaults")
    defaults_map = defaults if isinstance(defaults, Mapping) else {}
    role_overrides = agents.get("roles")
    overrides_map = role_overrides if isinstance(role_overrides, Mapping) else {}

    resolved: dict[str, RoleAgentConfig] = {}
    problems: list[str] = []

    default_backend = defaults_map.get("backend")
    default_model = defaults_map.get("model")
    default_effort = defaults_map.get("reasoning_effort")
    default_mcp = defaults_map.get("extra_mcp_servers")

    for role in roles:
        override = overrides_map.get(role)
        override_map = override if isinstance(override, Mapping) else {}

        backend = override_map.get("backend", default_backend)
        if not isinstance(backend, str) or backend not in AGENT_BACKENDS:
            problems.append(
                f"role '{role}' has no explicit backend (expected one of {AGENT_BACKENDS})"
            )
            continue

        model = override_map.get("model")
        if model is None:
            if default_model is not None and backend == default_backend:
                model = default_model
            else:
                problems.append(
                    f"role '{role}' on backend '{backend}' has no explicit model "
                    "(set `agents.defaults.model` on the same backend or "
                    f"`agents.roles.{role}.model`)"
                )
                continue

        if not isinstance(model, str) or not model.strip():
            problems.append(f"role '{role}' model must be a non-empty string")
            continue

        effort = override_map.get("reasoning_effort", default_effort)
        servers = override_map.get("extra_mcp_servers", default_mcp)
        resolved[role] = RoleAgentConfig(
            role=role,
            backend=backend,
            model=model.strip(),
            reasoning_effort=effort.strip() if isinstance(effort, str) else None,
            extra_mcp_servers=dict(servers) if isinstance(servers, Mapping) else None,
            stateless=role in STATELESS_ROLES,
            read_only=role in READ_ONLY_ROLES,
        )

    if problems:
        raise AgentConfigError(
            "cannot resolve explicit role agent routing (no host defaults inherited):\n  - "
            + "\n  - ".join(problems)
        )
    return resolved


def resolve_role_agent(task_data: Mapping[str, Any], role: str) -> RoleAgentConfig:
    """Resolve one role's explicit agent routing."""
    return resolve_role_agents(task_data, roles=(role,))[role]


__all__ = [
    "AGENTS_FIELD",
    "AgentConfigError",
    "EXECUTOR_ROLE",
    "PLANNER_ROLES",
    "READ_ONLY_ROLES",
    "RESERVED_OPS_ROLES",
    "ROLES",
    "RoleAgentConfig",
    "STATELESS_ROLES",
    "WORKER_ROLES",
    "resolve_role_agent",
    "resolve_role_agents",
]
