# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict Jinja2 template rendering for ``perf_optimize_v2`` prompts."""

from __future__ import annotations

from jinja2 import Environment, PackageLoader, StrictUndefined

from ..decisions import render_ending_section

_ENVIRONMENT = Environment(
    loader=PackageLoader(__package__, "templates"),
    undefined=StrictUndefined,
    autoescape=False,
    keep_trailing_newline=True,
)
_ENVIRONMENT.globals["render_ending_section"] = render_ending_section


def render_template(template_name: str, **context: object) -> str:
    """Render a packaged Jinja2 prompt template under :class:`StrictUndefined`."""
    return _ENVIRONMENT.get_template(template_name).render(**context)


__all__ = ["render_template"]
