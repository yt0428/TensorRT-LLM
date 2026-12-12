# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Role routing and closed-set turn decision protocol for ``perf_optimize_v2``."""

from .decisions import (
    DECISION_REMINDER,
    DECISIONS,
    DECISIONS_BY_ROLE,
    Decision,
    DecisionValidationError,
    decision_spec,
    finishing_decisions,
    load_decision_file,
    names,
    render_decision_list,
    render_ending_section,
    suspending_decisions,
    urgent_decisions,
    validate_decision_payload,
)
from .roles import (
    AGENTS_FIELD,
    READ_ONLY_ROLES,
    ROLES,
    STATELESS_ROLES,
    AgentConfigError,
    RoleAgentConfig,
    resolve_role_agent,
    resolve_role_agents,
)

__all__ = [
    "AGENTS_FIELD",
    "AgentConfigError",
    "DECISIONS",
    "DECISIONS_BY_ROLE",
    "DECISION_REMINDER",
    "Decision",
    "DecisionValidationError",
    "READ_ONLY_ROLES",
    "ROLES",
    "RoleAgentConfig",
    "STATELESS_ROLES",
    "decision_spec",
    "finishing_decisions",
    "load_decision_file",
    "names",
    "render_decision_list",
    "render_ending_section",
    "resolve_role_agent",
    "resolve_role_agents",
    "suspending_decisions",
    "urgent_decisions",
    "validate_decision_payload",
]
