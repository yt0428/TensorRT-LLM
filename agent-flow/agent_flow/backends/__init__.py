# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
from typing import Any

from ..config import BackendConfig
from .base import Backend, BackendClient, ResultEvent

__all__ = [
    "Backend",
    "BackendClient",
    "ResultEvent",
    "create_backend",
]

_LAZY_SUBMODULES = frozenset({"claude_code", "codex", "devin"})


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def create_backend(config: BackendConfig | str) -> Backend:
    kind = config.kind if isinstance(config, BackendConfig) else config
    effort = config.reasoning_effort if isinstance(config, BackendConfig) else None
    disabled_skills = config.disabled_skills if isinstance(config, BackendConfig) else ()

    if kind == "claude-code":
        from . import claude_code

        return claude_code.ClaudeCodeBackend(
            reasoning_effort=effort,
            disabled_skills=disabled_skills,
        )

    if kind == "codex":
        from . import codex

        return codex.CodexBackend(
            reasoning_effort=effort,
            disabled_skills=disabled_skills,
            writable_roots=config.writable_roots if isinstance(config, BackendConfig) else (),
            plugins=config.plugins if isinstance(config, BackendConfig) else True,
        )

    if kind == "devin":
        from . import devin

        return devin.DevinBackend(
            reasoning_effort=effort,
            disabled_skills=disabled_skills,
            writable_roots=config.writable_roots if isinstance(config, BackendConfig) else (),
            plugins=config.plugins if isinstance(config, BackendConfig) else True,
        )

    raise ValueError(f"Unknown backend: {kind!r}")
