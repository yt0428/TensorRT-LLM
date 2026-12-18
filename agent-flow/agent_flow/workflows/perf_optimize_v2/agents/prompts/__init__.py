# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict Jinja2 role prompts, tag fragments, and context bundles for ``perf_optimize_v2``."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from ...execution.ops_memory import OPS_MEMORY_DIRNAME
from ...run.graph import MAX_ATTEMPTS, MAX_GOAL_CHARS, NOTIFY_MODES, OPTIMIZER_TAGS, TASK_KINDS
from ...spec.task_schema import TaskSpec
from ..roles import ROLES
from ._render import render_template
from .context_bundle import (
    ALL_TAGS,
    AnalysisContextBundle,
    build_analyst_context_bundle,
    build_analyst_prompt,
    build_challenger_prompt,
    build_executor_prompt,
    build_optimizer_prompt,
    build_planner_prompt,
    format_falsified_blacklist,
    format_frontier_summary,
    format_graph_summary,
    format_ledger_summary,
    render_tag_guidance,
    render_tag_section,
)


def _summarize_scenario(task_spec: TaskSpec) -> str:
    sc = task_spec.scenario
    mp = sc.metric_policy
    inv = sc.invariants
    return (
        f"harness=`{sc.harness}`, scenario_sha1=`{sc.scenario_sha1[:12]}`, "
        f"axes=({mp.x_axis} vs {mp.y_axis}, count_cached_tokens={mp.count_cached_tokens}), "
        f"invariants={inv}"
    )


def _summarize_objective(task_spec: TaskSpec) -> str:
    obj = task_spec.objective
    parts = [f"mode=`{obj.mode}`"]
    if obj.target_regimes:
        parts.append(f"target_regimes={list(obj.target_regimes)}")
    if obj.constraints:
        parts.append(f"constraints={obj.constraints}")
    return ", ".join(parts)


def _summarize_code_policy(task_spec: TaskSpec) -> str:
    cp = task_spec.search_space.code_policy
    return (
        f"auto_allowed={list(cp.auto_allowed_paths)}, "
        f"approval_required={list(cp.approval_required_paths)}, "
        f"denied={list(cp.denied_paths)}"
    )


def _describe_environment_for_role(role: str, task_spec: TaskSpec) -> str:
    """Return role-scoped environment guidance enforcing the single Executor execution plane."""
    env = task_spec.environment
    if env is None:
        return "Execution environment: local workstation (no remote execution pools declared)."
    if role == "executor":
        return env.describe()
    from ...spec.site_schema import normalize_autotuner_cache_path

    lines = [
        f"Execution environment kind: `{env.kind}` (python: `{env.python}`).",
    ]
    if env.container_image:
        lines.append(f"Container image: `{env.container_image}`.")
    if env.autotuner_cache_dir:
        lines.append(
            f"Persistent AutoTuner cache: `{normalize_autotuner_cache_path(env.autotuner_cache_dir)}`."
        )
    if env.triton_cache_dir:
        lines.append(f"Persistent Triton cache: `{env.triton_cache_dir}`.")
    if env.flashinfer_cache_dir:
        lines.append(f"Persistent FlashInfer cache: `{env.flashinfer_cache_dir}`.")
    lines.append(
        "Single Execution Plane: all remote GPU/compute jobs (compilation, unit tests, "
        "microbenchmarks, correctness gates, and formal benchmarks) are routed exclusively "
        "through the reserved `Executor` agent. Workers never call `spoolctl`, never hardcode "
        "site names or spool paths, and never manage Slurm leases directly; Optimizers submit "
        "cluster-agnostic `dev_job` requests via `decision: SUBMIT_JOB` (`request_path`)."
    )
    return "\n".join(lines)


def render_role_system_prompt(
    role: str,
    task_spec: TaskSpec,
    workspace: str | Path,
    *,
    tags: Sequence[str] = (),
    host_facts_path: str | Path | None = None,
    max_attempts: int = MAX_ATTEMPTS,
    autonomy: str | None = None,
) -> str:
    """Render the strict Jinja2 system prompt for one ``perf_optimize_v2`` role."""
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}; expected one of {list(ROLES)}")

    ws = Path(workspace).resolve()
    facts = Path(host_facts_path) if host_facts_path is not None else ws / "host_facts.md"
    env_desc = _describe_environment_for_role(role, task_spec)
    bans = ", ".join(task_spec.search_space.bans) if task_spec.search_space.bans else "none"
    eff_autonomy = str(autonomy or task_spec.autonomy).strip() or "unattended"

    common_ctx: dict[str, object] = {
        "role": role,
        "workspace": str(ws),
        "repo_path": task_spec.identity.trtllm_repo_path,
        "host_facts_path": str(facts),
        "environment_description": env_desc,
        "scenario_summary": _summarize_scenario(task_spec),
        "objective_summary": _summarize_objective(task_spec),
        "bans_summary": bans,
        "code_policy_summary": _summarize_code_policy(task_spec),
        "autonomy": eff_autonomy,
    }

    if role == "planner":
        common_ctx.update(
            {
                "task_kinds": TASK_KINDS,
                "notify_modes": NOTIFY_MODES,
                "max_goal_chars": MAX_GOAL_CHARS,
                "max_attempts": max_attempts,
                "optimizer_tags": OPTIMIZER_TAGS,
            }
        )
    elif role == "analyst":
        common_ctx["tag_guidance"] = render_tag_guidance(tags) if tags else ""
    elif role == "optimizer":
        common_ctx["tag_guidance"] = render_tag_guidance(tags) if tags else ""
        common_ctx["max_test_per_op"] = task_spec.gates.hygiene.max_test_per_op
    elif role == "challenger":
        common_ctx["max_test_per_op"] = task_spec.gates.hygiene.max_test_per_op
    elif role == "executor":
        common_ctx["ops_memory_dir"] = str((ws / OPS_MEMORY_DIRNAME).resolve())

    return render_template(f"{role}.md.j2", **common_ctx)


def build_system_prompts(
    task_spec: TaskSpec,
    workspace: str | Path,
    *,
    host_facts_path: str | Path | None = None,
    max_attempts: int = MAX_ATTEMPTS,
    autonomy: str | None = None,
) -> dict[str, str]:
    """Render system prompts for all ``perf_optimize_v2`` roles."""
    return {
        role: render_role_system_prompt(
            role,
            task_spec,
            workspace,
            host_facts_path=host_facts_path,
            max_attempts=max_attempts,
            autonomy=autonomy,
        )
        for role in ROLES
    }


__all__ = [
    "ALL_TAGS",
    "AnalysisContextBundle",
    "build_analyst_context_bundle",
    "build_analyst_prompt",
    "build_challenger_prompt",
    "build_executor_prompt",
    "build_optimizer_prompt",
    "build_planner_prompt",
    "build_system_prompts",
    "format_falsified_blacklist",
    "format_frontier_summary",
    "format_graph_summary",
    "format_ledger_summary",
    "render_role_system_prompt",
    "render_tag_guidance",
    "render_tag_section",
    "render_template",
]
