# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-source closed-set turn decision protocol for ``perf_optimize_v2``.

One table (:data:`DECISIONS`) drives all three consumers that must never drift:
1. Prompt rendering (:func:`render_ending_section`),
2. Strict closed-key YAML payload validation (:func:`validate_decision_payload`),
3. Orchestrator status and wakeup routing (:func:`decision_spec`,
   :func:`finishing_decisions`, :func:`suspending_decisions`,
   :func:`urgent_decisions`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from ..spec.site_schema import reject_unknown_keys

DECISION_REMINDER = "Before ending your turn, write your decision YAML to the path below."


class DecisionValidationError(ValueError):
    """Raised when an agent's decision payload violates the closed decision schema."""


@dataclass(frozen=True)
class Decision:
    """One closed-set turn decision belonging to one workflow role."""

    name: str
    when: str
    then: str
    #: ``True`` ends the task ``done``; ``False`` returns control to the planner
    #: (or suspends for ``WAITING_JOB``); ``None`` for planner turns.
    finishes: bool | None = None
    #: ``True`` releases the agent slot at 0 tokens while polling an async GPU job.
    suspends: bool = False
    #: ``True`` immediately wakes the planner (bypassing the event batching window).
    urgent: bool = False
    #: Extra keys required beside ``decision`` and ``summary``.
    required_keys: tuple[str, ...] = ()
    #: Extra optional keys permitted beside ``decision`` and ``summary``.
    optional_keys: tuple[str, ...] = ()


DECISIONS: dict[str, tuple[Decision, ...]] = {
    "optimizer": (
        Decision(
            name="CANDIDATE_READY",
            when=(
                "the candidate change is committed with `git commit -s` in the task worktree "
                "along with `candidate_overlay.yaml`, optional experimental artifact paths, and "
                "explicit evaluation target config (`deployment`, `serving_config` or "
                "`disagg_spec`, `concurrency`, `point_id`, `gpus`) so Python's `CheckRunner` "
                "benchmarks the intended configuration directly "
                "(do NOT self-sign or write `BenchReceipt` files; Python's `CheckRunner` "
                "independently benchmarks, gates, and signs HMAC receipts under `receipts/`)"
            ),
            then=(
                "the task completes and triggers Python `CheckRunner` verification, HMAC receipt "
                "signing, static hygiene, and serial rebase integration"
            ),
            finishes=True,
            urgent=False,
            optional_keys=(
                "commit_sha",
                "overlay_path",
                "bench_receipt_path",
                "note",
                "artifacts",
                "deployment",
                "serving_config",
                "disagg_spec",
                "concurrency",
                "point_id",
                "topology",
                "regime",
                "gpus",
            ),
        ),
        Decision(
            name="SUBMIT_JOB",
            when=(
                "you need remote GPU/compute execution (compilation, unit tests, microbenchmarks, "
                "or verification) and have written a cluster-agnostic `run_request.json` "
                "(`phase: dev_job`, `command`, `gpus`, optional `nodes`, `wall_s`, `disk_tier`, "
                "`env`, `out_dir`, `artifact_paths`) under your task directory without naming "
                "any site, spool, or lease; point to it via `request_path`"
            ),
            then=(
                "the orchestrator forwards `request_path` unchanged to the `Executor` agent "
                "(which exclusively handles site health routing, lease management, and submission), "
                "releases your slot at 0 tokens as `waiting_job`, and wakes you automatically "
                "with `rc`, `site_id`, `out_dir`, and `watch_path` once complete"
            ),
            finishes=False,
            suspends=True,
            urgent=False,
            required_keys=("request_path",),
            optional_keys=("fork_from", "resume_hint", "note"),
        ),
        Decision(
            name="WAITING_JOB",
            when=(
                "legacy compatibility fallback ONLY when resuming an already-submitted external "
                "job that has a pre-existing `job_id` (prefer `SUBMIT_JOB` with `run_request.json` "
                "for all new GPU work)"
            ),
            then=(
                "the worker releases its agent slot at 0 tokens, enters `waiting_job`, and the "
                "orchestrator wakes it once the job's completion marker appears"
            ),
            finishes=False,
            suspends=True,
            urgent=False,
            required_keys=("job_id",),
            optional_keys=("spool", "fork_from", "resume_hint", "note"),
        ),
        Decision(
            name="SPLIT_NEEDED",
            when=(
                "the optimization conflicts across regimes or cleanly decomposes into independent "
                "subtasks; describe the split in `summary` (and optional `subtasks` / `regimes`)"
            ),
            then="the planner is woken immediately (`urgent=True`) to reshape the task graph",
            finishes=False,
            urgent=True,
            optional_keys=("subtasks", "regimes", "evidence", "note"),
        ),
        Decision(
            name="HYPOTHESIS_FALSIFIED",
            when=(
                "measurement or profiling disproved the optimization hypothesis; cite concrete "
                "numbers or artifact paths in `evidence`"
            ),
            then=(
                "the finding is logged to `blackboard/falsified.jsonl` and the planner is woken "
                "immediately (`urgent=True`)"
            ),
            finishes=False,
            urgent=True,
            optional_keys=("hypothesis_id", "evidence", "metrics", "note"),
        ),
        Decision(
            name="BLOCKED",
            when=(
                "progress cannot continue in this turn: set `blocked_reason: environment` for "
                "transient infrastructure/session failures, or `approval_required` / `prerequisite` "
                "/ `knowledge_gap` otherwise"
            ),
            then=(
                "environment blocks re-queue automatically without burning retry budget; all other "
                "blocks wake the planner immediately (`urgent=True`)"
            ),
            finishes=False,
            urgent=True,
            optional_keys=("blocked_reason", "missing_dependency", "approval_paths", "note"),
        ),
    ),
    "analyst": (
        Decision(
            name="ANALYSIS_READY",
            when=(
                "the requested analysis, SOL consensus, sweep plan, or bottleneck frontier is "
                "written to disk with evidence paths"
            ),
            then=(
                "the task ends `done`, its artifacts are indexed on the blackboard, and the "
                "planner is woken immediately (`urgent=True`)"
            ),
            finishes=True,
            urgent=True,
            optional_keys=(
                "artifacts",
                "sweep_plan",
                "bottleneck_frontier",
                "recommended_actions",
                "note",
            ),
        ),
        Decision(
            name="IMPLEMENTATION_FIXABLE",
            when=(
                "a postmortem shows the underlying hypothesis remains sound but the candidate "
                "implementation has a concrete, fixable bug; name `root_cause` and `fix_proposal`"
            ),
            then="the planner is woken immediately (`urgent=True`) to schedule a targeted fix",
            finishes=False,
            urgent=True,
            optional_keys=("root_cause", "fix_proposal", "affected_files", "evidence", "note"),
        ),
        Decision(
            name="HYPOTHESIS_FALSIFIED",
            when=(
                "SOL / microarchitectural analysis falsifies the optimization hypothesis; record "
                "quantitative evidence"
            ),
            then=(
                "the hypothesis is appended to `blackboard/falsified.jsonl` and the planner is "
                "woken immediately (`urgent=True`)"
            ),
            finishes=False,
            urgent=True,
            optional_keys=("hypothesis_id", "evidence", "sol_gap", "note"),
        ),
        Decision(
            name="REGIME_SHIFTED",
            when=(
                "new profiling or frontier data shows the dominant bottleneck or optimal operating "
                "regime has shifted"
            ),
            then="the planner is woken immediately (`urgent=True`) to retarget the campaign",
            finishes=False,
            urgent=True,
            optional_keys=("new_regime", "bottleneck_frontier", "evidence", "note"),
        ),
        Decision(
            name="BLOCKED",
            when=(
                "analysis cannot proceed due to missing traces or environment failure; set "
                "`blocked_reason`"
            ),
            then=(
                "environment blocks re-queue without deducting retries; non-environment blocks "
                "wake the planner immediately (`urgent=True`)"
            ),
            finishes=False,
            urgent=True,
            optional_keys=("blocked_reason", "missing_artifact", "note"),
        ),
    ),
    "challenger": (
        Decision(
            name="OK",
            when=(
                "adversarial fresh-eyes review found no gate-weakening, accuracy risk, or "
                "unaddressed sibling-kernel bug"
            ),
            then="the review gate passes",
            finishes=True,
            urgent=False,
            optional_keys=("checks_passed", "sibling_audit", "note"),
        ),
        Decision(
            name="REVISE",
            when=(
                "actionable defects, measurement artifacts, or sibling-kernel issues must be "
                "resolved before promotion; list concrete items in `objections`"
            ),
            then="promotion is blocked and the planner is woken immediately (`urgent=True`)",
            finishes=False,
            urgent=True,
            required_keys=("objections",),
            optional_keys=("required_followups", "sibling_audit", "note"),
        ),
        Decision(
            name="REJECT",
            when=(
                "the change has an unacceptable defect or blast radius (broken public API, "
                "unisolated global behavior change, unsupported lossy risk, or gate weakening) "
                "and must be hard-rejected"
            ),
            then="promotion is rejected (`GATE_REJECTED`) and the planner is woken immediately (`urgent=True`)",
            finishes=False,
            urgent=True,
            optional_keys=("objections", "evidence", "note"),
        ),
        Decision(
            name="ESCALATE_HUMAN",
            when=(
                "the change requires a Human-on-the-Loop gate decision (Gate H2 shared-core blast "
                "radius, Gate H3 heavy low-ROI prune, or Gate H4 upstream merge)"
            ),
            then="the planner is woken immediately (`urgent=True`) to escalate to the operator",
            finishes=False,
            urgent=True,
            optional_keys=("gate", "objections", "evidence", "note"),
        ),
    ),
    "planner": (
        Decision(
            name="GRAPH_UPDATED",
            when=(
                "an updated task graph is written; `summary` states the revision rationale in one "
                "concise paragraph"
            ),
            then="the orchestrator validates and adopts the revision, or returns refusal reasons",
            finishes=None,
            urgent=False,
            optional_keys=("graph_path", "note"),
        ),
        Decision(
            name="ESCALATE",
            when=(
                "an explicit human gate (H1/H2/H3/H4) or unresolved blocker needs operator input; "
                "state the exact question and evidence"
            ),
            then=(
                "independent work continues until idle, then the run pauses as `escalated` "
                "awaiting `perf-opt-v2 feedback`"
            ),
            finishes=None,
            urgent=True,
            optional_keys=("gate", "question", "evidence", "note"),
        ),
        Decision(
            name="DONE",
            when=(
                "all campaign targets are satisfied, all provisional commits are reconciled at L2, "
                "and final verification is ready"
            ),
            then=(
                "the orchestrator checks `e2e_reconcile_owed == 0` and final verification; any "
                "outstanding debt vetoes `DONE` back to the planner"
            ),
            finishes=None,
            urgent=False,
            optional_keys=("final_report_path", "note"),
        ),
    ),
    "executor": (
        Decision(
            name="JOB_SUBMITTED",
            when=(
                "you have dispatched or queued the requested GPU workload from `run_request.json` "
                "(choosing a healthy site, reusing or provisioning any required lease, and writing "
                "`executor_job.json`) and are exiting immediately so Python can poll `watch_path` "
                "at 0 LLM tokens"
            ),
            then=(
                "the Executor releases its slot at 0 tokens while Python polls `watch_path` "
                "locally and performs zero-trust TCB verification upon completion"
            ),
            finishes=True,
            urgent=False,
            required_keys=("job_id", "watch_path"),
            optional_keys=(
                "site_id",
                "slurm_job_id",
                "out_dir",
                "spool",
                "token",
                "exec_recipe_id",
                "exec_recipe_sha1",
                "bad_nodes",
                "env_quirks",
                "site_cooldowns",
                "note",
                "artifacts",
            ),
        ),
        Decision(
            name="OPS_ACTION_APPLIED",
            when=(
                "concrete infrastructure actions were applied (quarantining faulty nodes in "
                "`bad_nodes`, recording `env_quirks`, applying `site_cooldowns` or "
                "`recipe_overrides`, cancelling wedged jobs, or requeuing unburned tasks)"
            ),
            then=(
                "the Python control plane persists updates into `ops_memory/`, refreshes active "
                "exclusions/site routing, and resumes affected tasks without deducting candidate "
                "attempts"
            ),
            finishes=True,
            urgent=False,
            optional_keys=(
                "bad_nodes",
                "env_quirks",
                "site_cooldowns",
                "recipe_overrides",
                "cancelled_jobs",
                "requeue_tasks",
                "rebound_jobs",
                "note",
                "artifacts",
            ),
        ),
        Decision(
            name="NEED_AB_SANITY",
            when=(
                "an execution recipe changed (`recipe_drifted=True`) or an unattributed startup "
                "failure / anomalous perf drop requires a short same-recipe baseline A/B sanity "
                "check before attributing deltas to candidate code"
            ),
            then=(
                "the orchestrator schedules a paired baseline-vs-candidate sanity run under the "
                "specified `site_id` / `recipe_id` without burning candidate attempts"
            ),
            finishes=True,
            urgent=False,
            optional_keys=("site_id", "recipe_id", "target_task_id", "note", "artifacts"),
        ),
        Decision(
            name="INFRA_RESOLVED",
            when=(
                "the reported cluster/environment incident cleared on verification with no "
                "further persistent exclusions or recipe mutations required"
            ),
            then="the incident closes cleanly and normal scheduling continues",
            finishes=True,
            urgent=False,
            optional_keys=("note", "artifacts"),
        ),
        Decision(
            name="INFRA_ESCALATE",
            when=(
                "cluster access, authentication, maintenance across all sites, or persistent "
                "hardware/storage failure cannot be recovered autonomously; describe the exact "
                "cause in `blocker`"
            ),
            then="the planner and operator are woken immediately (`urgent=True`) for intervention",
            finishes=True,
            urgent=True,
            optional_keys=("blocker", "note", "artifacts"),
        ),
    ),
}

DECISIONS_BY_ROLE: dict[str, tuple[str, ...]] = {
    role: tuple(item.name for item in entries) for role, entries in DECISIONS.items()
}

_DECISION_LOOKUP: dict[tuple[str, str], Decision] = {
    (role, item.name): item for role, entries in DECISIONS.items() for item in entries
}


def names(role: str) -> tuple[str, ...]:
    """Return the closed tuple of legal decision names for ``role``."""
    if role not in DECISIONS_BY_ROLE:
        raise KeyError(f"unknown role {role!r}; expected one of {sorted(DECISIONS_BY_ROLE)}")
    return DECISIONS_BY_ROLE[role]


def decision_spec(role: str, name: str) -> Decision:
    """Look up the :class:`Decision` descriptor for ``(role, name)``."""
    try:
        return _DECISION_LOOKUP[(role, name)]
    except KeyError as exc:
        valid = DECISIONS_BY_ROLE.get(role)
        if valid is None:
            raise KeyError(
                f"unknown role {role!r}; expected one of {sorted(DECISIONS_BY_ROLE)}"
            ) from exc
        raise KeyError(
            f"unknown decision {name!r} for role {role!r}; expected one of {list(valid)}"
        ) from exc


def finishing_decisions(role: str | None = None) -> frozenset[str]:
    """Decision names that mark a worker task ``done``."""
    tables = (DECISIONS[role],) if role is not None else tuple(DECISIONS.values())
    return frozenset(d.name for table in tables for d in table if d.finishes is True)


def suspending_decisions(role: str | None = None) -> frozenset[str]:
    """Decision names that suspend a task at 0 tokens (``WAITING_JOB``)."""
    tables = (DECISIONS[role],) if role is not None else tuple(DECISIONS.values())
    return frozenset(d.name for table in tables for d in table if d.suspends)


def urgent_decisions(role: str | None = None) -> frozenset[str]:
    """Decision names that wake the planner immediately."""
    tables = (DECISIONS[role],) if role is not None else tuple(DECISIONS.values())
    return frozenset(d.name for table in tables for d in table if d.urgent)


def render_decision_list(role: str) -> str:
    """Render ``role``'s closed decisions as a Markdown bullet list."""
    if role not in DECISIONS:
        raise KeyError(f"unknown role {role!r}; expected one of {sorted(DECISIONS)}")
    lines: list[str] = []
    for item in DECISIONS[role]:
        req = (
            f" Required keys: {', '.join(f'`{k}`' for k in item.required_keys)}."
            if item.required_keys
            else ""
        )
        lines.append(f"- `{item.name}`: {item.when}.{req} Then {item.then}.")
    return "\n".join(lines)


def render_ending_section(
    role: str,
    extra: str = "",
    *,
    heading: str = "Ending your turn",
) -> str:
    """Render the prompt's turn-ending protocol directly from :data:`DECISIONS`."""
    body = (
        f"## {heading}\n\n"
        f"{DECISION_REMINDER}\n\n"
        f"Your decision YAML must include `summary` and a `decision` from:\n\n"
        f"{render_decision_list(role)}"
    )
    return f"{body}\n\n{extra.strip()}" if extra.strip() else body


def validate_decision_payload(role: str, payload: Any) -> dict[str, Any]:
    """Strictly validate a parsed decision YAML mapping against :data:`DECISIONS`.

    Returns a normalized copy of the mapping, or raises :class:`DecisionValidationError`.
    """
    if role not in DECISIONS:
        raise DecisionValidationError(f"unknown role {role!r}; expected one of {sorted(DECISIONS)}")
    if not isinstance(payload, Mapping):
        raise DecisionValidationError("decision payload must be a YAML mapping")

    raw_decision = payload.get("decision")
    if not isinstance(raw_decision, str) or not raw_decision.strip():
        raise DecisionValidationError(
            f"missing or empty 'decision' for role {role!r}; "
            f"expected one of {list(DECISIONS_BY_ROLE[role])}"
        )
    decision_name = raw_decision.strip()
    if decision_name not in DECISIONS_BY_ROLE[role]:
        raise DecisionValidationError(
            f"illegal decision {decision_name!r} for role {role!r}; "
            f"expected one of {list(DECISIONS_BY_ROLE[role])}"
        )

    spec = decision_spec(role, decision_name)
    errors: list[str] = []

    allowed_keys = ("decision", "summary", *spec.required_keys, *spec.optional_keys)
    reject_unknown_keys(payload, allowed_keys, errors, where=f"{role}.{decision_name}")

    summary = payload.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        errors.append(
            f"'{role}.{decision_name}.summary' is required and must be a non-empty string"
        )

    for req_key in spec.required_keys:
        val = payload.get(req_key)
        if (
            val is None
            or (isinstance(val, str) and not val.strip())
            or (isinstance(val, (list, dict)) and not val)
        ):
            errors.append(f"'{role}.{decision_name}.{req_key}' is required and must be non-empty")

    if "job_id" in payload and payload["job_id"] is not None:
        if not isinstance(payload["job_id"], str) or not payload["job_id"].strip():
            errors.append(f"'{role}.{decision_name}.job_id' must be a non-empty string")

    if "objections" in payload and payload["objections"] is not None:
        objs = payload["objections"]
        if (
            not isinstance(objs, list)
            or not objs
            or not all(isinstance(item, str) and item.strip() for item in objs)
        ):
            errors.append(
                f"'{role}.{decision_name}.objections' must be a non-empty list of strings"
            )

    if "blocked_reason" in payload and payload["blocked_reason"] is not None:
        br = payload["blocked_reason"]
        if not isinstance(br, str) or not br.strip():
            errors.append(f"'{role}.{decision_name}.blocked_reason' must be a non-empty string")

    if "deployment" in payload and payload["deployment"] is not None:
        dep = payload["deployment"]
        if not isinstance(dep, str) or dep.strip().lower() not in ("agg", "disagg"):
            errors.append(f"'{role}.{decision_name}.deployment' must be 'agg' or 'disagg'")

    if "serving_config" in payload and payload["serving_config"] is not None:
        sc = payload["serving_config"]
        if isinstance(sc, Mapping):
            if not sc:
                errors.append(f"'{role}.{decision_name}.serving_config' mapping must be non-empty")
        elif not isinstance(sc, str) or not sc.strip():
            errors.append(
                f"'{role}.{decision_name}.serving_config' must be a non-empty mapping or path string"
            )

    if "disagg_spec" in payload and payload["disagg_spec"] is not None:
        ds = payload["disagg_spec"]
        if not isinstance(ds, Mapping) or not ds:
            errors.append(f"'{role}.{decision_name}.disagg_spec' must be a non-empty YAML mapping")

    for int_key in ("concurrency", "gpus"):
        if int_key in payload and payload[int_key] is not None:
            iv = payload[int_key]
            if isinstance(iv, bool) or not isinstance(iv, int) or iv <= 0:
                errors.append(f"'{role}.{decision_name}.{int_key}' must be a positive integer")

    for str_key in (
        "request_path",
        "point_id",
        "topology",
        "regime",
        "site_id",
        "recipe_id",
        "target_task_id",
        "blocker",
        "watch_path",
        "out_dir",
        "spool",
        "exec_recipe_id",
    ):
        if str_key in payload and payload[str_key] is not None:
            sv = payload[str_key]
            if not isinstance(sv, str) or not sv.strip():
                errors.append(f"'{role}.{decision_name}.{str_key}' must be a non-empty string")

    for opt_empty_str_key in ("token", "exec_recipe_sha1"):
        if opt_empty_str_key in payload and payload[opt_empty_str_key] is not None:
            if not isinstance(payload[opt_empty_str_key], str):
                errors.append(f"'{role}.{decision_name}.{opt_empty_str_key}' must be a string")

    if "slurm_job_id" in payload and payload["slurm_job_id"] is not None:
        sji = payload["slurm_job_id"]
        if isinstance(sji, bool) or not (
            isinstance(sji, str) or (isinstance(sji, int) and sji > 0)
        ):
            errors.append(
                f"'{role}.{decision_name}.slurm_job_id' must be a string or positive integer"
            )

    if "bad_nodes" in payload and payload["bad_nodes"] is not None:
        raw_nodes = payload["bad_nodes"]
        if not isinstance(raw_nodes, list):
            errors.append(f"'{role}.{decision_name}.bad_nodes' must be a list")
        else:
            for idx, item in enumerate(raw_nodes):
                if isinstance(item, str):
                    if not item.strip():
                        errors.append(
                            f"'{role}.{decision_name}.bad_nodes[{idx}]' must be a non-empty string"
                        )
                elif isinstance(item, Mapping):
                    if not item:
                        errors.append(
                            f"'{role}.{decision_name}.bad_nodes[{idx}]' mapping must be non-empty"
                        )
                    else:
                        node_val = item.get("node_name", item.get("node"))
                        if node_val is not None and (
                            not isinstance(node_val, str) or not node_val.strip()
                        ):
                            errors.append(
                                f"'{role}.{decision_name}.bad_nodes[{idx}].node_name' "
                                "must be a non-empty string"
                            )
                        ttl_val = item.get("ttl_s")
                        if ttl_val is not None and (
                            isinstance(ttl_val, bool)
                            or not isinstance(ttl_val, (int, float))
                            or float(ttl_val) <= 0.0
                        ):
                            errors.append(
                                f"'{role}.{decision_name}.bad_nodes[{idx}].ttl_s' "
                                "must be a positive number"
                            )
                else:
                    errors.append(
                        f"'{role}.{decision_name}.bad_nodes[{idx}]' "
                        "must be a non-empty string or mapping"
                    )

    if "env_quirks" in payload and payload["env_quirks"] is not None:
        raw_quirks = payload["env_quirks"]
        if not isinstance(raw_quirks, list) or not all(
            isinstance(item, Mapping) and bool(item) for item in raw_quirks
        ):
            errors.append(
                f"'{role}.{decision_name}.env_quirks' must be a list of non-empty mappings"
            )

    if "site_cooldowns" in payload and payload["site_cooldowns"] is not None:
        raw_cd = payload["site_cooldowns"]
        if not isinstance(raw_cd, Mapping):
            errors.append(f"'{role}.{decision_name}.site_cooldowns' must be a mapping")
        else:
            for site_key, cd_val in raw_cd.items():
                if not isinstance(site_key, str) or not site_key.strip():
                    errors.append(
                        f"'{role}.{decision_name}.site_cooldowns' keys must be non-empty strings"
                    )
                    continue
                if isinstance(cd_val, Mapping):
                    if not cd_val:
                        errors.append(
                            f"'{role}.{decision_name}.site_cooldowns.{site_key}' "
                            "mapping must be non-empty"
                        )
                    elif "ttl_s" in cd_val and (
                        isinstance(cd_val["ttl_s"], bool)
                        or not isinstance(cd_val["ttl_s"], (int, float))
                        or float(cd_val["ttl_s"]) <= 0.0
                    ):
                        errors.append(
                            f"'{role}.{decision_name}.site_cooldowns.{site_key}.ttl_s' "
                            "must be a positive number"
                        )
                elif (
                    isinstance(cd_val, bool)
                    or not isinstance(cd_val, (int, float))
                    or float(cd_val) <= 0.0
                ):
                    errors.append(
                        f"'{role}.{decision_name}.site_cooldowns.{site_key}' "
                        "must be a positive duration or non-empty mapping"
                    )

    if "recipe_overrides" in payload and payload["recipe_overrides"] is not None:
        if not isinstance(payload["recipe_overrides"], Mapping):
            errors.append(f"'{role}.{decision_name}.recipe_overrides' must be a mapping")

    for str_list_key in ("cancelled_jobs", "requeue_tasks"):
        if str_list_key in payload and payload[str_list_key] is not None:
            raw_list = payload[str_list_key]
            if not isinstance(raw_list, list) or not all(
                isinstance(item, str) and item.strip() for item in raw_list
            ):
                errors.append(
                    f"'{role}.{decision_name}.{str_list_key}' must be a list of non-empty strings"
                )

    if "rebound_jobs" in payload and payload["rebound_jobs"] is not None:
        raw_rebound = payload["rebound_jobs"]
        if not isinstance(raw_rebound, Mapping):
            errors.append(f"'{role}.{decision_name}.rebound_jobs' must be a mapping")
        else:
            for task_key, job_val in raw_rebound.items():
                if not isinstance(task_key, str) or not task_key.strip():
                    errors.append(
                        f"'{role}.{decision_name}.rebound_jobs' keys must be non-empty task IDs"
                    )
                    continue
                if not isinstance(job_val, Mapping):
                    errors.append(
                        f"'{role}.{decision_name}.rebound_jobs.{task_key}' must be a mapping"
                    )
                    continue
                for req_field in ("job_id", "watch_path"):
                    fv = job_val.get(req_field)
                    if not isinstance(fv, str) or not fv.strip():
                        errors.append(
                            f"'{role}.{decision_name}.rebound_jobs.{task_key}.{req_field}' "
                            "must be a non-empty string"
                        )

    if role == "executor" and "artifacts" in payload and payload["artifacts"] is not None:
        raw_arts = payload["artifacts"]
        if not isinstance(raw_arts, list) or not all(
            isinstance(item, str) and item.strip() for item in raw_arts
        ):
            errors.append(f"'{role}.{decision_name}.artifacts' must be a list of non-empty strings")

    if errors:
        raise DecisionValidationError(
            f"invalid decision payload for {role}/{decision_name}:\n  - " + "\n  - ".join(errors)
        )

    normalized = dict(payload)
    normalized["decision"] = decision_name
    normalized["summary"] = str(summary).strip()
    if "job_id" in normalized and isinstance(normalized["job_id"], str):
        normalized["job_id"] = normalized["job_id"].strip()
    if "blocked_reason" in normalized and isinstance(normalized["blocked_reason"], str):
        normalized["blocked_reason"] = normalized["blocked_reason"].strip()
    if "deployment" in normalized and isinstance(normalized["deployment"], str):
        normalized["deployment"] = normalized["deployment"].strip().lower()
    if "serving_config" in normalized:
        if isinstance(normalized["serving_config"], Mapping):
            normalized["serving_config"] = dict(normalized["serving_config"])
        elif isinstance(normalized["serving_config"], str):
            normalized["serving_config"] = normalized["serving_config"].strip()
    if "disagg_spec" in normalized and isinstance(normalized["disagg_spec"], Mapping):
        normalized["disagg_spec"] = dict(normalized["disagg_spec"])
    for str_key in (
        "request_path",
        "point_id",
        "topology",
        "regime",
        "site_id",
        "recipe_id",
        "target_task_id",
        "blocker",
        "watch_path",
        "out_dir",
        "spool",
        "token",
        "exec_recipe_id",
        "exec_recipe_sha1",
    ):
        if str_key in normalized and isinstance(normalized[str_key], str):
            normalized[str_key] = normalized[str_key].strip()
    if "slurm_job_id" in normalized and normalized["slurm_job_id"] is not None:
        normalized["slurm_job_id"] = str(normalized["slurm_job_id"]).strip()
    if "site_cooldowns" in normalized and isinstance(normalized["site_cooldowns"], Mapping):
        normalized["site_cooldowns"] = {
            str(k).strip(): (dict(v) if isinstance(v, Mapping) else v)
            for k, v in normalized["site_cooldowns"].items()
        }
    if "recipe_overrides" in normalized and isinstance(normalized["recipe_overrides"], Mapping):
        normalized["recipe_overrides"] = dict(normalized["recipe_overrides"])
    for str_list_key in ("cancelled_jobs", "requeue_tasks"):
        if str_list_key in normalized and isinstance(normalized[str_list_key], list):
            normalized[str_list_key] = [str(item).strip() for item in normalized[str_list_key]]
    if "rebound_jobs" in normalized and isinstance(normalized["rebound_jobs"], Mapping):
        normalized["rebound_jobs"] = {
            str(k).strip(): {
                str(ik).strip(): (
                    str(iv).strip()
                    if isinstance(iv, str) or (str(ik).strip() == "slurm_job_id" and iv is not None)
                    else iv
                )
                for ik, iv in v.items()
            }
            for k, v in normalized["rebound_jobs"].items()
            if isinstance(v, Mapping)
        }
    return normalized


def load_decision_file(path: str | Path, role: str) -> dict[str, Any]:
    """Read a YAML decision file from disk and validate it for ``role``."""
    file_path = Path(path)
    try:
        raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise DecisionValidationError(f"failed to read decision file '{file_path}': {exc}") from exc
    return validate_decision_payload(role, raw)


__all__ = [
    "DECISIONS",
    "DECISIONS_BY_ROLE",
    "DECISION_REMINDER",
    "Decision",
    "DecisionValidationError",
    "decision_spec",
    "finishing_decisions",
    "load_decision_file",
    "names",
    "render_decision_list",
    "render_ending_section",
    "suspending_decisions",
    "urgent_decisions",
    "validate_decision_payload",
]
