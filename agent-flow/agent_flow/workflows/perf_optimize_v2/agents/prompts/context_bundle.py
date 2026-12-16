# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Three-layer context assembly for ``perf_optimize_v2`` roles (RFC Section 3.1).

Provides structured prompt builders backed by disk state:
- :func:`build_planner_prompt`: pins operator inbox messages on top, attaches
  latest ``frontier.yaml``, ``ledger.yaml`` + ``e2e_reconcile_owed``, current
  ``graph.yaml``, round events, and live resource watermarks.
- :func:`build_analyst_context_bundle` / :class:`AnalysisContextBundle`:
  guarantees every analyst / postmortem turn receives **Why** (original
  hypothesis), **What** (diff + ``candidate_overlay.yaml``), **Evidence** (raw
  data/trace paths), and the **optimizer ``turns/`` deep-read pointer**.
- :func:`build_optimizer_prompt`: combines ``Task.goal``, dependency receipts,
  ``falsified.jsonl`` blacklist, ``blackboard/index.yaml`` pull guidance,
  ``WAITING_JOB`` async suspension rules, and ``resume_hint``.
- :func:`build_challenger_prompt`: stateless fresh-eyes adversarial review packet.
- :func:`build_executor_prompt`: operations incident & site-health bundle
  backed by ``ops_memory/`` and registered distilled Python execution recipes.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from ...execution.ops_memory import (
    DEFAULT_SUMMARY_MAX_CHARS,
    OPS_MEMORY_DIRNAME,
    DistilledRecipe,
    OpsMemoryStore,
)
from ...gates.ledger_roi import AttributionLedger
from ...run.blackboard import BlackboardStore, FrontierState
from ...run.graph import MAX_ATTEMPTS, PerfGraph, PerfTask, compute_blocker_summary, ready_tasks
from ...run.orchestrator import DEFAULT_MAX_PARALLEL_TASKS, PlannerTurn
from ..turns import TASKS_DIRNAME, TURNS_DIRNAME, decision_file_instruction
from ._render import render_template

#: All supported prompt tag fragments under ``templates/tags/``.
ALL_TAGS: tuple[str, ...] = ("config", "host", "kernel", "disagg", "cleanup", "postmortem")

_RECEIPT_SUFFIX = ".receipt.yaml"
_MAX_DIFF_CHARS = 8000
_MAX_OVERLAY_CHARS = 4000
_MAX_FALSIFIED_ENTRIES = 20
_MAX_FALSIFIED_SUMMARY_CHARS = 360
_TERMINAL_TASK_STATUSES: frozenset[str] = frozenset({"done", "failed", "abandoned"})
_MAX_INLINE_GRAPH_TASKS = 30
_MAX_INLINE_GRAPH_YAML_CHARS = 48_000
_MAX_SUMMARY_TERMINAL_ROWS = 40


def render_tag_section(tag: str) -> str:
    """Render one tag fragment from ``templates/tags/<tag>.md.j2``."""
    clean = tag.strip().lower()
    if clean not in ALL_TAGS:
        raise ValueError(f"unknown prompt tag {tag!r}; expected one of {list(ALL_TAGS)}")
    return render_template(f"tags/{clean}.md.j2").strip()


def render_tag_guidance(tags: Sequence[str]) -> str:
    """Render a deduplicated sequence of tag fragments in order."""
    seen: set[str] = set()
    sections: list[str] = []
    for raw in tags:
        key = raw.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        sections.append(render_tag_section(key))
    return "\n\n".join(sections)


def format_frontier_summary(frontier: FrontierState) -> str:
    """Render a compact Markdown summary of ``blackboard/frontier.yaml``."""
    lines = [
        f"- Version: `v{frontier.version}` | Commit: `{frontier.commit_sha or 'unanchored'}`",
        f"- Pareto front IDs: `{frontier.pareto_front_ids}`",
        f"- Active targets: `{frontier.active_targets}`",
    ]
    if not frontier.points:
        lines.append("- Operating points: *(none recorded yet)*")
        return "\n".join(lines)

    lines.append("")
    lines.append("| Point ID | Regime | Deploy | Topology | GPUs | Concurrency | X | Y | Status |")
    lines.append("|---|---|---|---|---:|---|---:|---:|---|")
    for pt in frontier.points:
        x_str = f"{pt.x_value:.2f}" if pt.x_value is not None else "-"
        y_str = f"{pt.y_value:.2f}" if pt.y_value is not None else "-"
        star = " *" if pt.id in frontier.pareto_front_ids else ""
        lines.append(
            f"| `{pt.id}`{star} | {pt.regime} | {pt.deployment} | {pt.topology} | "
            f"{pt.gpus} | {pt.concurrency} | {x_str} | {y_str} | `{pt.status}` |"
        )
    return "\n".join(lines)


def _ledger_to_dict(ledger: Mapping[str, Any] | AttributionLedger | None) -> dict[str, Any]:
    if ledger is None:
        return {"items": [], "milestones": []}
    if isinstance(ledger, AttributionLedger):
        return ledger.to_dict()
    return dict(ledger)


def format_ledger_summary(
    ledger: Mapping[str, Any] | AttributionLedger | None,
    *,
    e2e_reconcile_owed: int | None = None,
) -> str:
    """Render a compact Markdown summary of ``blackboard/ledger.yaml`` and provisional debt."""
    data = _ledger_to_dict(ledger)
    items = [item for item in data.get("items") or () if isinstance(item, Mapping)]
    milestones = [m for m in data.get("milestones") or () if isinstance(m, Mapping)]

    status_counts: dict[str, int] = {}
    owed_items: list[Mapping[str, Any]] = []
    suspect_roi: list[Mapping[str, Any]] = []
    net_loc = 0
    for item in items:
        st = str(item.get("land_status") or item.get("status") or "unknown")
        status_counts[st] = status_counts.get(st, 0) + 1
        if bool(item.get("e2e_reconcile_owed")) or st == "provisional":
            owed_items.append(item)
        if str(item.get("roi_status", "")).lower().startswith("suspect"):
            suspect_roi.append(item)
        net_loc += int(item.get("loc_added", 0) or 0) - int(item.get("loc_deleted", 0) or 0)

    owed_count = (
        len(owed_items)
        if e2e_reconcile_owed is None
        else max(int(e2e_reconcile_owed), len(owed_items))
    )
    lines = [
        f"- **`e2e_reconcile_owed`**: `{owed_count}`"
        + (" (blocks `DONE` until L2 `milestone_reconcile`)" if owed_count > 0 else " (clear)"),
        f"- Landed items: `{len(items)}` (breakdown: `{status_counts}`, net LOC delta: `{net_loc:+d}`)",
        f"- Completed milestones: `{len(milestones)}`",
    ]
    if owed_items:
        owed_desc = ", ".join(
            f"`{it.get('item_id', '?')}`@{str(it.get('commit_sha', ''))[:10]}"
            for it in owed_items[:12]
        )
        lines.append(f"- Provisional items owing L2 reconcile: {owed_desc}")
    if suspect_roi:
        roi_desc = ", ".join(str(it.get("item_id", "?")) for it in suspect_roi)
        lines.append(f"- Suspect low-ROI heavy items (Gate H3 candidates): `{roi_desc}`")
    return "\n".join(lines)


def _resolve_free_gpus(
    resources: Mapping[str, Any] | None,
    *,
    explicit_free_gpus: int | None = None,
) -> str:
    if explicit_free_gpus is not None:
        return str(max(0, int(explicit_free_gpus)))
    if not resources:
        return "unknown"
    direct = resources.get("free_gpus")
    if isinstance(direct, int) and not isinstance(direct, bool):
        return str(max(0, direct))
    pool_parts: list[tuple[str, int]] = []
    for key in sorted(resources):
        if key.endswith("_free_gpus"):
            val = resources[key]
            if isinstance(val, int) and not isinstance(val, bool):
                pool_parts.append((key.removesuffix("_free_gpus"), max(0, val)))
    if pool_parts:
        total = sum(v for _, v in pool_parts)
        detail = ", ".join(f"{name}={val}" for name, val in pool_parts)
        return f"{total} ({detail})"
    return "unknown"


def format_concurrency_telemetry(
    graph: PerfGraph,
    *,
    max_parallel: int = DEFAULT_MAX_PARALLEL_TASKS,
    free_gpus: str | int | None = None,
    top_n: int = 5,
) -> str:
    """Render concurrency saturation metrics and top hard-dependency blockers."""
    running_count = sum(1 for t in graph.tasks if t.status == "running")
    waiting_job_count = sum(1 for t in graph.tasks if t.status == "waiting_job")
    active_count = running_count + waiting_job_count
    ready_count = len(ready_tasks(graph))
    pending_count = sum(1 for t in graph.tasks if t.status == "pending")
    gpu_label = "unknown" if free_gpus is None else str(free_gpus)

    lines = [
        f"- Active (`running` + `waiting_job`): `{active_count}/{max_parallel}` "
        f"(running=`{running_count}`, waiting_job=`{waiting_job_count}`)",
        f"- Queue: `ready={ready_count}`, `pending={pending_count}` | "
        f"Available `free_gpus`: `{gpu_label}`",
    ]
    if ready_count == 0 and pending_count >= 2 and active_count < max_parallel:
        lines.append(
            f"- **WARNING (Concurrency Starvation)**: `ready=0` with `{pending_count}` pending "
            f"tasks while active slots are underutilized (`{active_count}/{max_parallel}`). "
            "Evaluate whether any hard `depends_on` edges below are non-essential serialization "
            "that can be removed or downgraded to `depends_on_soft`."
        )

    blockers = compute_blocker_summary(graph)[: max(0, int(top_n))]
    if blockers:
        lines.append("- Top blockers:")
        for blocker in blockers:
            direct_ids = blocker["direct_blocked"]
            direct_preview = ", ".join(f"`{tid}`" for tid in direct_ids[:6])
            if len(direct_ids) > 6:
                direct_preview += f", ... (+{len(direct_ids) - 6} more)"
            if not direct_preview:
                direct_preview = "*(transitive only)*"
            lines.append(
                f"  - `{blocker['blocker_id']}` ({blocker['status']}): "
                f"blocking {blocker['total_blocked']} pending task(s) -> [{direct_preview}]"
            )
    else:
        lines.append("- Top blockers: *(none — no pending tasks blocked by hard dependencies)*")
    return "\n".join(lines)


def format_graph_summary(
    graph: PerfGraph,
    *,
    max_terminal_rows: int | None = None,
) -> str:
    """Render current ``graph.yaml`` status counts and task table."""
    if not graph.tasks:
        return "*(Task graph is currently empty — emit the initial campaign graph.)*"
    counts: dict[str, int] = {}
    for task in graph.tasks:
        counts[task.status] = counts.get(task.status, 0) + 1
    lines = [
        f"- Revisions adopted: `{len(graph.revisions)}` | Tasks: `{len(graph.tasks)}` "
        f"| Statuses: `{counts}`",
        "",
        "| Task ID | Kind | Status | Priority | Pool/GPUs | Depends On | Tags |",
        "|---|---|---|---|---|---|---|",
    ]
    omitted_terminal = 0
    if max_terminal_rows is None:
        shown_tasks = list(graph.tasks)
    else:
        cap = max(0, int(max_terminal_rows))
        active_tasks = [t for t in graph.tasks if t.status not in _TERMINAL_TASK_STATUSES]
        terminal_tasks = [t for t in graph.tasks if t.status in _TERMINAL_TASK_STATUSES]
        omitted_terminal = max(0, len(terminal_tasks) - cap)
        kept_terminal = terminal_tasks[-cap:] if cap > 0 else []
        kept_ids = {t.id for t in active_tasks} | {t.id for t in kept_terminal}
        shown_tasks = [t for t in graph.tasks if t.id in kept_ids]
    for task in shown_tasks:
        deps = ", ".join(task.depends_on) if task.depends_on else "-"
        if task.depends_on_soft:
            soft = ", ".join(f"~{d}" for d in task.depends_on_soft)
            deps = f"{deps}; {soft}" if deps != "-" else soft
        tags = ", ".join(task.tags) if task.tags else "-"
        extra = f" (job={task.waiting_job_id})" if task.waiting_job_id else ""
        lines.append(
            f"| `{task.id}` | `{task.kind}` | `{task.status}`{extra} | `{task.priority}` | "
            f"`{task.pool}`/{task.gpus} | {deps} | {tags} |"
        )
    if omitted_terminal > 0:
        lines.append(
            f"\n*(Omitted {omitted_terminal} older terminal task(s) from this summary table; "
            "read full `graph.yaml` on disk if historical details are needed.)*"
        )
    return "\n".join(lines)


def _compact_task_dict_for_prompt(task: PerfTask) -> dict[str, Any]:
    """Strip bulky nested serving/disagg dicts when active YAML exceeds prompt budget."""
    data = task.as_dict()
    for key in ("serving_config", "disagg_spec"):
        val = data.get(key)
        if isinstance(val, dict) and len(yaml.safe_dump(val, sort_keys=False)) > 600:
            data[key] = f"<omitted {len(val)}-key dict; see graph.yaml>"
    return data


def _render_planner_graph_section(
    graph: PerfGraph,
    *,
    graph_path: Path,
    proposed_graph_path: Path,
    max_attempts: int,
) -> str:
    """Render ``## Current Task Graph`` with bounded prompt size on large graphs."""
    header = f"## Current Task Graph (`graph.yaml`, max_attempts={max_attempts})"
    if len(graph.tasks) <= _MAX_INLINE_GRAPH_TASKS:
        full_yaml = yaml.safe_dump(
            {"tasks": [t.as_dict() for t in graph.tasks]},
            sort_keys=False,
            allow_unicode=True,
        ).strip()
        if len(full_yaml) <= _MAX_INLINE_GRAPH_YAML_CHARS:
            return f"{header}\n\n{format_graph_summary(graph)}\n\n```yaml\n{full_yaml}\n```"

    summary_md = format_graph_summary(graph, max_terminal_rows=_MAX_SUMMARY_TERMINAL_ROWS)
    active_tasks = [t for t in graph.tasks if t.status not in _TERMINAL_TASK_STATUSES]
    terminal_count = len(graph.tasks) - len(active_tasks)
    active_yaml = yaml.safe_dump(
        {"tasks": [t.as_dict() for t in active_tasks]},
        sort_keys=False,
        allow_unicode=True,
    ).strip()
    compacted_note = ""
    if len(active_yaml) > _MAX_INLINE_GRAPH_YAML_CHARS:
        active_yaml = yaml.safe_dump(
            {"tasks": [_compact_task_dict_for_prompt(t) for t in active_tasks]},
            sort_keys=False,
            allow_unicode=True,
        ).strip()
        compacted_note = " (bulky nested `serving_config`/`disagg_spec` dicts summarized)"
    pointer_md = (
        f"- Full task graph on disk (`{len(graph.tasks)}` total tasks; "
        f"`{terminal_count}` terminal task(s) omitted from inline YAML): `{graph_path}`\n"
        f"- When emitting `GRAPH_UPDATED`, load and update `{graph_path}` directly "
        f"(e.g. via a Python YAML script writing `{proposed_graph_path}`) so historical "
        "terminal task IDs referenced by `depends_on` are preserved."
    )
    return (
        f"{header}\n\n"
        f"{summary_md}\n\n"
        f"{pointer_md}\n\n"
        f"Active (non-terminal) tasks YAML (`{len(active_tasks)}` task(s)){compacted_note}:\n\n"
        f"```yaml\n{active_yaml}\n```"
    )


def format_falsified_blacklist(
    entries: Sequence[Mapping[str, Any]],
    *,
    limit: int = _MAX_FALSIFIED_ENTRIES,
) -> str:
    """Render relevant ``blackboard/falsified.jsonl`` entries as a concise blacklist."""
    if not entries:
        return "*(No falsified hypotheses recorded yet.)*"
    shown = list(entries)[-limit:]
    lines: list[str] = []
    for entry in shown:
        hyp = entry.get("hypothesis_id") or entry.get("task_id") or "unknown"
        summary = str(entry.get("summary", "")).strip()
        if len(summary) > _MAX_FALSIFIED_SUMMARY_CHARS:
            summary = summary[: _MAX_FALSIFIED_SUMMARY_CHARS - 3].rstrip() + "..."
        evidence = entry.get("evidence")
        ev_str = (
            f" | evidence: `{json.dumps(evidence, sort_keys=True, ensure_ascii=False)[:240]}`"
            if evidence
            else ""
        )
        lines.append(f"- **`{hyp}`** (task `{entry.get('task_id', '')}`): {summary}{ev_str}")
    if len(entries) > limit:
        lines.append(
            f"- *(Showing latest {limit} of {len(entries)} entries in `falsified.jsonl`.)*"
        )
    return "\n".join(lines)


def _load_dependency_receipts(workspace: Path, task: PerfTask) -> list[dict[str, Any]]:
    tasks_dir = workspace / TASKS_DIRNAME
    receipts: list[dict[str, Any]] = []
    seen: set[str] = set()
    for dep_id in (*task.depends_on, *task.depends_on_soft):
        if dep_id in seen:
            continue
        seen.add(dep_id)
        path = tasks_dir / f"{dep_id}{_RECEIPT_SUFFIX}"
        if not path.is_file():
            continue
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(raw, dict):
            receipts.append(raw)
    return receipts


def _format_dependency_receipts(receipts: Sequence[Mapping[str, Any]]) -> str:
    if not receipts:
        return "*(No dependency receipts available.)*"
    blocks: list[str] = []
    for rec in receipts:
        tid = rec.get("task") or rec.get("task_id") or "unknown"
        kind = rec.get("kind") or ""
        decision = rec.get("decision") or ""
        summary = str(rec.get("summary") or "").strip()
        lines = [f"### `{tid}` ({kind}): `{decision}`"]
        if summary:
            lines.append(summary)
        for key in ("commit_sha", "overlay_path", "bench_receipt_path", "decision_file"):
            val = rec.get(key)
            if val:
                lines.append(f"- {key}: `{val}`")
        artifacts = rec.get("artifacts")
        if isinstance(artifacts, list) and artifacts:
            lines.append("- artifacts: " + ", ".join(f"`{a}`" for a in artifacts))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _git_diff_preview(worktree: Path, base_ref: str = "HEAD~1") -> tuple[str, tuple[str, ...]]:
    """Collect a bounded git diff and changed-file list from a candidate worktree."""
    if not worktree.is_dir():
        return "", ()
    names_proc = subprocess.run(
        ["git", "-C", str(worktree), "diff", "--name-only", base_ref],
        capture_output=True,
        text=True,
        check=False,
    )
    changed = (
        tuple(line.strip() for line in names_proc.stdout.splitlines() if line.strip())
        if names_proc.returncode == 0
        else ()
    )
    diff_proc = subprocess.run(
        ["git", "-C", str(worktree), "diff", "--stat", "-p", base_ref],
        capture_output=True,
        text=True,
        check=False,
    )
    if diff_proc.returncode != 0:
        return "", changed
    diff_text = diff_proc.stdout.strip()
    if len(diff_text) > _MAX_DIFF_CHARS:
        diff_text = diff_text[:_MAX_DIFF_CHARS].rstrip() + "\n... [diff truncated]"
    return diff_text, changed


def _discover_optimizer_turns(
    workspace: Path | None,
    source_task_id: str,
) -> tuple[str, tuple[str, ...]]:
    if workspace is None or not source_task_id:
        return "", ()
    turns_dir = (workspace / TASKS_DIRNAME / source_task_id / TURNS_DIRNAME).resolve()
    files: list[str] = []
    if turns_dir.is_dir():
        for turn_sub in sorted(p for p in turns_dir.iterdir() if p.is_dir()):
            for fname in ("request.json", "result.md", "outcome.json", "activity.log"):
                cand = turn_sub / fname
                if cand.is_file():
                    files.append(str(cand))
    return str(turns_dir), tuple(files)


# -------------------------------------------------------------- planner prompt


def build_planner_prompt(
    turn: PlannerTurn,
    *,
    workspace: str | Path,
    decision_path: str | Path,
    proposed_graph_path: str | Path,
    ledger: Mapping[str, Any] | AttributionLedger | None = None,
    inbox_messages: Sequence[str] = (),
    falsified: Sequence[Mapping[str, Any]] | None = None,
    host_facts_path: str | Path | None = None,
    blackboard_index_path: str | Path | None = None,
    max_attempts: int = MAX_ATTEMPTS,
    max_parallel: int | None = None,
    free_gpus: int | None = None,
    milestone_coverage_floor: Mapping[str, Any] | None = None,
) -> str:
    """Assemble a complete Planner turn prompt with pinned operator messages and live state."""
    ws = Path(workspace).resolve()
    bb = BlackboardStore(ws)
    if ledger is None:
        ledger = bb.load_ledger()
    if falsified is None:
        falsified = bb.load_falsified()
    index_path = Path(blackboard_index_path) if blackboard_index_path is not None else bb.index_path
    facts_path = Path(host_facts_path) if host_facts_path is not None else ws / "host_facts.md"

    operator_items: list[str] = [msg.strip() for msg in inbox_messages if str(msg).strip()]
    regular_events: list[str] = []
    for ev in turn.events:
        if ev.kind == "operator":
            if ev.text.strip() not in operator_items:
                operator_items.append(ev.text.strip())
        else:
            tag = "[URGENT] " if ev.urgent else ""
            regular_events.append(f"- {tag}({ev.kind}) {ev.text}")

    sections: list[str] = []

    # 1. Operator messages ALWAYS pinned at the very top.
    if operator_items:
        op_body = "\n".join(f"- {msg}" for msg in operator_items)
        sections.append(f"## Operator Messages (Pinned — Act on Every Message First)\n\n{op_body}")

    # 2. Previous graph refusals, if any.
    if turn.refusals:
        ref_body = "\n".join(f"- {ref}" for ref in turn.refusals)
        sections.append(
            "## Previous Graph Revision Refused\n\n"
            "Fix every refusal reason below before submitting the revised graph:\n\n"
            f"{ref_body}"
        )

    # 3. Accumulated events since last planner turn.
    events_body = "\n".join(regular_events) if regular_events else "- *(Initial planning turn.)*"
    sections.append(f"## Events Since Last Planner Turn\n\n{events_body}")

    # 4. Live resource watermark.
    if turn.resources:
        res_yaml = yaml.safe_dump(dict(turn.resources), sort_keys=True, allow_unicode=True).strip()
        sections.append(f"## Live Resource Watermark\n\n```yaml\n{res_yaml}\n```")
    else:
        sections.append("## Live Resource Watermark\n\n*(No live pool telemetry reported.)*")

    # 4b. Concurrency & bottleneck telemetry.
    raw_res_max_parallel = turn.resources.get("max_parallel") if turn.resources else None
    if max_parallel is not None:
        resolved_max_parallel = max(1, int(max_parallel))
    elif isinstance(raw_res_max_parallel, int) and not isinstance(raw_res_max_parallel, bool):
        resolved_max_parallel = max(1, raw_res_max_parallel)
    else:
        resolved_max_parallel = max(
            1, int(getattr(turn, "max_parallel", DEFAULT_MAX_PARALLEL_TASKS))
        )
    resolved_free_gpus = _resolve_free_gpus(
        turn.resources,
        explicit_free_gpus=free_gpus if free_gpus is not None else getattr(turn, "free_gpus", None),
    )
    telemetry_md = format_concurrency_telemetry(
        turn.graph,
        max_parallel=resolved_max_parallel,
        free_gpus=resolved_free_gpus,
    )
    sections.append(f"## Concurrency & Bottleneck Telemetry\n\n{telemetry_md}")

    # 5. Latest frontier.yaml summary.
    sections.append(
        f"## Latest Frontier (`blackboard/frontier.yaml`)\n\n{format_frontier_summary(turn.frontier)}"
    )

    # 6. Attribution ledger.yaml summary & provisional debt count.
    ledger_md = format_ledger_summary(ledger, e2e_reconcile_owed=turn.e2e_reconcile_owed)
    if isinstance(milestone_coverage_floor, Mapping) and any(
        milestone_coverage_floor.get(k)
        for k in ("require_agg", "require_disagg", "require_disk_tier")
    ):
        dims = [
            name
            for name, key in (
                ("Agg", "require_agg"),
                ("Disagg", "require_disagg"),
                ("Disk Tier", "require_disk_tier"),
            )
            if milestone_coverage_floor.get(key)
        ]
        floor_reasons = [
            str(r) for r in (milestone_coverage_floor.get("reasons") or ()) if str(r).strip()
        ]
        ledger_md += (
            "\n\n**Required L2 Milestone Coverage Floor (minimal representative set)**: "
            + ", ".join(dims)
            + (f" ({'; '.join(floor_reasons[:4])})" if floor_reasons else "")
        )
    sections.append(
        f"## Attribution Ledger & Provisional Debt (`blackboard/ledger.yaml`)\n\n{ledger_md}"
    )

    # 7. Current graph.yaml snapshot (bounded on large graphs).
    sections.append(
        _render_planner_graph_section(
            turn.graph,
            graph_path=ws / "graph.yaml",
            proposed_graph_path=Path(proposed_graph_path),
            max_attempts=max_attempts,
        )
    )

    # 8. Falsified hypotheses + Layer-1 blackboard pull pointers.
    sections.append(
        "## Falsified Hypotheses & Blackboard Pointers\n\n"
        f"{format_falsified_blacklist(falsified)}\n\n"
        f"- Layer-1 task archive index: `{index_path}`\n"
        f"- Host facts snapshot: `{facts_path}`\n"
        f"- Campaign pitfalls: `{bb.pitfalls_path}`"
    )

    # 9. Exact output paths.
    sections.append(
        "## Output Paths\n\n"
        f"- Write your proposed task graph YAML (when choosing `GRAPH_UPDATED`) to: "
        f"`{proposed_graph_path}`\n\n"
        f"{decision_file_instruction(decision_path)}"
    )
    return "\n\n".join(sections).strip() + "\n"


# ------------------------------------------------------- analyst context bundle


@dataclass(frozen=True)
class AnalysisContextBundle:
    """Mandatory 4-part context packet for ``analyst`` / ``postmortem`` turns (RFC §3.1).

    Guarantees that analysis and failure postmortems never lose context:
    1. ``why_hypothesis``: original optimization hypothesis / task goal;
    2. ``what_diff`` + ``candidate_overlay_path`` / ``candidate_overlay_content``;
    3. ``evidence_paths``: raw benchmark JSON, traces, receipts, and logs;
    4. ``optimizer_turns_dir``: deep-read pointer into ``tasks/<opt_id>/turns/``.
    """

    task_id: str
    task_kind: str
    why_hypothesis: str
    what_diff: str
    candidate_overlay_path: str
    candidate_overlay_content: str
    evidence_paths: tuple[str, ...]
    optimizer_turns_dir: str
    changed_files: tuple[str, ...] = ()
    optimizer_turn_files: tuple[str, ...] = ()
    evidence_summary: str = ""
    frontier_summary: str = ""
    falsified_summary: str = ""
    blackboard_index_path: str = ""
    tags: tuple[str, ...] = ()
    decision_path: str = ""
    extra_notes: tuple[str, ...] = ()

    def render(self) -> str:
        """Render the complete structured Markdown prompt for an analyst turn."""
        sections: list[str] = [
            f"# Analysis Context Bundle: `{self.task_id}` (`{self.task_kind}`)",
            f"## Why (Original Hypothesis & Motivation)\n\n{self.why_hypothesis}",
        ]

        # What: Diff + candidate_overlay.yaml
        what_lines: list[str] = []
        if self.changed_files:
            what_lines.append(
                "**Changed files**: " + ", ".join(f"`{p}`" for p in self.changed_files)
            )
        if self.what_diff.strip():
            what_lines.append(f"```diff\n{self.what_diff.strip()}\n```")
        else:
            what_lines.append("*(No code diff attached; config/analysis-only scope.)*")

        if self.candidate_overlay_path:
            what_lines.append(f"**`candidate_overlay.yaml` path**: `{self.candidate_overlay_path}`")
        else:
            what_lines.append("**`candidate_overlay.yaml` path**: *(none supplied)*")
        if self.candidate_overlay_content.strip():
            what_lines.append(f"```yaml\n{self.candidate_overlay_content.strip()}\n```")
        sections.append("## What (Diff & `candidate_overlay.yaml`)\n\n" + "\n\n".join(what_lines))

        # Evidence: raw data / traces / receipts
        ev_lines: list[str] = []
        if self.evidence_summary.strip():
            ev_lines.append(self.evidence_summary.strip())
        if self.evidence_paths:
            ev_lines.append("\n".join(f"- `{p}`" for p in self.evidence_paths))
        else:
            ev_lines.append("- *(No raw evidence artifacts attached yet.)*")
        sections.append("## Evidence (Raw Data, Traces & Receipts)\n\n" + "\n\n".join(ev_lines))

        # Optimizer turns/ deep-read pointer
        turn_lines = [
            f"- Optimizer `turns/` directory: `{self.optimizer_turns_dir or '(not available)'}`"
        ]
        if self.optimizer_turn_files:
            turn_lines.append("- Key turn archive files:")
            turn_lines.extend(f"  - `{p}`" for p in self.optimizer_turn_files[:16])
        if self.blackboard_index_path:
            turn_lines.append(f"- Blackboard Layer-1 index: `{self.blackboard_index_path}`")
        sections.append("## Optimizer Turn Archive (Deep-Read Pointer)\n\n" + "\n".join(turn_lines))

        if self.frontier_summary.strip():
            sections.append(f"## Current Frontier Snapshot\n\n{self.frontier_summary.strip()}")

        if self.falsified_summary.strip():
            sections.append(f"## Known Falsified Hypotheses\n\n{self.falsified_summary.strip()}")

        effective_tags = list(self.tags)
        if self.task_kind == "postmortem" and "postmortem" not in effective_tags:
            effective_tags.append("postmortem")
        if effective_tags:
            sections.append("## Task Tag Guidance\n\n" + render_tag_guidance(effective_tags))

        if self.extra_notes:
            sections.append(
                "## Additional Context\n\n" + "\n".join(f"- {n}" for n in self.extra_notes)
            )

        if self.decision_path:
            sections.append(decision_file_instruction(self.decision_path))

        return "\n\n".join(sections).strip() + "\n"


def build_analyst_context_bundle(
    *,
    task: PerfTask | None = None,
    task_id: str = "",
    task_kind: str = "profile_analyze",
    why_hypothesis: str = "",
    what_diff: str = "",
    changed_files: Sequence[str] = (),
    candidate_overlay_path: str | Path | None = None,
    candidate_overlay_content: str | None = None,
    evidence_paths: Sequence[str | Path] = (),
    evidence_summary: str = "",
    optimizer_turns_dir: str | Path | None = None,
    source_task_id: str = "",
    worktree_path: str | Path | None = None,
    diff_base_ref: str = "HEAD~1",
    workspace: str | Path | None = None,
    frontier: FrontierState | None = None,
    falsified: Sequence[Mapping[str, Any]] | None = None,
    tags: Sequence[str] | None = None,
    decision_path: str | Path | None = None,
    extra_notes: Sequence[str] = (),
) -> AnalysisContextBundle:
    """Construct an :class:`AnalysisContextBundle` enforcing all 4 context pillars."""
    resolved_task_id = task_id or (task.id if task is not None else "")
    resolved_kind = task.kind if task is not None else task_kind
    resolved_why = (why_hypothesis or (task.goal if task is not None else "")).strip()
    if not resolved_why:
        raise ValueError("AnalysisContextBundle requires non-empty 'why_hypothesis' (or task.goal)")

    ws = Path(workspace).resolve() if workspace is not None else None
    bb = BlackboardStore(ws) if ws is not None else None

    resolved_diff = what_diff
    resolved_changed = tuple(str(p) for p in changed_files)
    if worktree_path is not None and not resolved_diff:
        git_diff, git_files = _git_diff_preview(Path(worktree_path), base_ref=diff_base_ref)
        resolved_diff = git_diff
        if not resolved_changed:
            resolved_changed = git_files

    overlay_path_str = str(candidate_overlay_path) if candidate_overlay_path is not None else ""
    if not overlay_path_str and worktree_path is not None:
        default_overlay = Path(worktree_path) / "candidate_overlay.yaml"
        if default_overlay.is_file():
            overlay_path_str = str(default_overlay.resolve())

    overlay_text = candidate_overlay_content or ""
    if not overlay_text and overlay_path_str and Path(overlay_path_str).is_file():
        try:
            raw_ov = Path(overlay_path_str).read_text(encoding="utf-8")
            overlay_text = raw_ov[:_MAX_OVERLAY_CHARS]
        except OSError:
            overlay_text = ""

    resolved_source = source_task_id or (
        task.ref
        if task is not None and task.ref
        else (task.depends_on[0] if task is not None and task.depends_on else "")
    )
    resolved_turns_dir = str(optimizer_turns_dir) if optimizer_turns_dir is not None else ""
    discovered_turn_files: tuple[str, ...] = ()
    if not resolved_turns_dir and ws is not None and resolved_source:
        resolved_turns_dir, discovered_turn_files = _discover_optimizer_turns(ws, resolved_source)
    elif resolved_turns_dir and Path(resolved_turns_dir).is_dir():
        turn_root = Path(resolved_turns_dir)
        files: list[str] = []
        for sub in sorted(p for p in turn_root.iterdir() if p.is_dir()):
            for fname in ("request.json", "result.md", "outcome.json", "activity.log"):
                cand = sub / fname
                if cand.is_file():
                    files.append(str(cand))
        discovered_turn_files = tuple(files)

    resolved_frontier = frontier if frontier is not None else (bb.load_frontier() if bb else None)
    resolved_falsified = (
        list(falsified) if falsified is not None else (bb.load_falsified() if bb else [])
    )
    resolved_tags = tuple(tags if tags is not None else (task.tags if task is not None else ()))

    return AnalysisContextBundle(
        task_id=resolved_task_id or "analysis",
        task_kind=resolved_kind,
        why_hypothesis=resolved_why,
        what_diff=resolved_diff,
        changed_files=resolved_changed,
        candidate_overlay_path=overlay_path_str,
        candidate_overlay_content=overlay_text,
        evidence_paths=tuple(str(p) for p in evidence_paths),
        optimizer_turns_dir=resolved_turns_dir,
        optimizer_turn_files=discovered_turn_files,
        evidence_summary=evidence_summary,
        frontier_summary=(
            format_frontier_summary(resolved_frontier) if resolved_frontier is not None else ""
        ),
        falsified_summary=(
            format_falsified_blacklist(resolved_falsified) if resolved_falsified else ""
        ),
        blackboard_index_path=str(bb.index_path) if bb is not None else "",
        tags=resolved_tags,
        decision_path=str(decision_path) if decision_path is not None else "",
        extra_notes=tuple(str(n) for n in extra_notes if str(n).strip()),
    )


def build_analyst_prompt(**kwargs: Any) -> str:
    """Build and immediately render an :class:`AnalysisContextBundle` to Markdown."""
    return build_analyst_context_bundle(**kwargs).render()


# ------------------------------------------------------------- optimizer prompt


def resolve_optimizer_spool_context(
    *,
    spool_executor: Any = None,
    spool_dir: str | Path | None = None,
    enable_auto_lease: bool | None = None,
    resources: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve the active healthy spool, unavailable sites, and auto-lease flag for prompts."""
    resolved_spool = str(spool_dir).strip().rstrip("/") if spool_dir is not None else ""
    local_spool = ""
    healthy_site_id = ""
    unavailable_sites: list[tuple[str, str]] = []
    auto_lease: bool | None = bool(enable_auto_lease) if enable_auto_lease is not None else None

    if spool_executor is not None:
        router = getattr(spool_executor, "router", None)
        if router is not None and hasattr(router, "endpoints"):
            for ep in router.endpoints:
                snap = (
                    router.cached_snapshot(ep.site_id)
                    if hasattr(router, "cached_snapshot")
                    else None
                )
                is_unavail = bool(
                    hasattr(router, "is_site_unavailable")
                    and router.is_site_unavailable(ep.site_id)
                ) or bool(snap is not None and getattr(snap, "maintenance_blocked", False))
                if is_unavail:
                    unavailable_sites.append((str(ep.site_id), str(ep.resolve_spool_dir())))
            if auto_lease is None:
                auto_lease = any(
                    getattr(ep, "lease_spec", None) is not None
                    or getattr(ep, "broker_backend", None) is not None
                    for ep in router.endpoints
                )
        elif auto_lease is None:
            auto_lease = (
                getattr(spool_executor, "lease_spec", None) is not None
                or getattr(spool_executor, "broker_backend", None) is not None
            )

        pref_site_fn = getattr(spool_executor, "preferred_healthy_site", None)
        if callable(pref_site_fn):
            try:
                ep = pref_site_fn()
                healthy_site_id = str(getattr(ep, "site_id", "") or "").strip()
            except Exception:
                healthy_site_id = ""

        if not resolved_spool:
            pref_spool_fn = getattr(spool_executor, "preferred_healthy_spool_dir", None)
            if callable(pref_spool_fn):
                try:
                    resolved_spool = str(pref_spool_fn() or "").strip().rstrip("/")
                except Exception:
                    resolved_spool = ""
            if not resolved_spool:
                resolved_spool = (
                    str(getattr(spool_executor, "default_spool_dir", "") or "").strip().rstrip("/")
                )

        pref_spool_fn = getattr(spool_executor, "preferred_healthy_spool_dir", None)
        if callable(pref_spool_fn) and spool_dir is None:
            try:
                local_cand = str(pref_spool_fn(local=True) or "").strip().rstrip("/")
                if local_cand:
                    local_spool = local_cand
            except TypeError:
                pass
            except Exception:
                local_spool = ""
        if not local_spool and resolved_spool:
            to_local = getattr(spool_executor, "_to_local", None)
            if callable(to_local):
                try:
                    local_spool = str(to_local(resolved_spool)).strip().rstrip("/")
                except Exception:
                    local_spool = ""
        if resources is None and router is None:
            snap_fn = getattr(spool_executor, "resource_snapshot", None)
            if callable(snap_fn):
                try:
                    snap_res = snap_fn()
                    if isinstance(snap_res, Mapping):
                        resources = snap_res
                except Exception:
                    pass

    if isinstance(resources, Mapping):
        if auto_lease is None and "enable_auto_lease" in resources:
            auto_lease = bool(resources.get("enable_auto_lease"))
        sites_map = resources.get("sites")
        unavail_ids = {
            str(s).strip() for s in (resources.get("unavailable_sites") or ()) if str(s).strip()
        }
        if isinstance(sites_map, Mapping):
            existing_unavail = {sid for sid, _ in unavailable_sites}
            fallback_healthy_spool = ""
            fallback_healthy_site = ""
            for sid, info in sites_map.items():
                if not isinstance(info, Mapping):
                    continue
                site_spool = str(info.get("spool_dir") or "").strip().rstrip("/")
                snap = info.get("snapshot") if isinstance(info.get("snapshot"), Mapping) else None
                maint_blocked = (
                    bool(info.get("unavailable"))
                    or str(sid) in unavail_ids
                    or bool(snap is not None and snap.get("maintenance_blocked"))
                )
                if maint_blocked:
                    if str(sid) not in existing_unavail:
                        unavailable_sites.append((str(sid), site_spool))
                        existing_unavail.add(str(sid))
                elif not fallback_healthy_spool and site_spool:
                    if snap is None or snap.get("healthy", True):
                        fallback_healthy_spool = site_spool
                        fallback_healthy_site = str(sid)
            if not resolved_spool:
                pref_res_spool = (
                    str(resources.get("preferred_healthy_spool_dir") or "").strip().rstrip("/")
                )
                resolved_spool = (
                    pref_res_spool
                    or fallback_healthy_spool
                    or str(resources.get("default_spool_dir") or "").strip().rstrip("/")
                )
            if not healthy_site_id:
                healthy_site_id = (
                    str(resources.get("preferred_healthy_site") or "").strip()
                    or fallback_healthy_site
                )
        elif not resolved_spool:
            resolved_spool = str(resources.get("preferred_healthy_spool_dir") or "").strip().rstrip(
                "/"
            ) or str(resources.get("default_spool_dir") or "").strip().rstrip("/")

    cli_spool = local_spool or resolved_spool
    spoolctl_path = (
        f"{cli_spool}/_compute/spoolctl.py" if cli_spool else "<spool>/_compute/spoolctl.py"
    )
    return {
        "spool_dir": resolved_spool,
        "local_spool_dir": local_spool,
        "cli_spool_dir": cli_spool,
        "spoolctl_path": spoolctl_path,
        "healthy_site_id": healthy_site_id,
        "unavailable_sites": tuple(unavailable_sites),
        "enable_auto_lease": bool(auto_lease),
    }


def build_optimizer_prompt(
    task: PerfTask,
    *,
    workspace: str | Path,
    decision_path: str | Path,
    worktree_path: str | Path | None = None,
    branch_name: str = "",
    dependency_receipts: Sequence[Mapping[str, Any]] | None = None,
    falsified: Sequence[Mapping[str, Any]] | None = None,
    blackboard_index_path: str | Path | None = None,
    resume_context: Mapping[str, Any] | None = None,
    extra_notes: Sequence[str] = (),
    spool_executor: Any = None,
    spool_dir: str | Path | None = None,
    enable_auto_lease: bool | None = None,
    resources: Mapping[str, Any] | None = None,
) -> str:
    """Assemble an Optimizer turn prompt with receipts, blacklist, index pointer, and resume hint."""
    ws = Path(workspace).resolve()
    bb = BlackboardStore(ws)
    receipts = (
        list(dependency_receipts)
        if dependency_receipts is not None
        else _load_dependency_receipts(ws, task)
    )
    falsified_entries = list(falsified) if falsified is not None else bb.load_falsified()
    index_path = Path(blackboard_index_path) if blackboard_index_path is not None else bb.index_path
    # Keep legacy optional kwargs accepted for backward compatibility without leaking site/spool
    # routing details into Optimizer prompts (Executor owns the single execution plane).
    _ = (spool_executor, spool_dir, enable_auto_lease, resources)

    sections: list[str] = [
        f"# Optimization Task: `{task.id}` (attempt {task.attempts})\n\n"
        f"- Kind: `{task.kind}` | Priority: `{task.priority}` | Pool/GPUs: `{task.pool}` / `{task.gpus}`\n"
        f"- Tags: `{list(task.tags)}`\n"
        + (f"- Worktree: `{worktree_path}` (branch `{branch_name}`)\n" if worktree_path else "")
        + (
            f"- Expected touched paths (advisory, not locked): `{list(task.touches)}`\n"
            if task.touches
            else ""
        )
        + f"\n## Goal\n\n{task.goal.strip()}"
    ]

    if task.tags:
        sections.append("## Tag-Specific Engineering Rules\n\n" + render_tag_guidance(task.tags))

    # Resume context after rebase conflict, WAITING_JOB completion, or explicit resume_hint.
    conflict_files = (
        [str(p) for p in resume_context.get("conflicts") or () if str(p).strip()]
        if isinstance(resume_context, Mapping)
        else []
    )
    if conflict_files:
        conflict_lines = [
            f"- Integration target base commit: `{resume_context.get('base') or 'HEAD'}`",
            "- Conflicting files:",
            *(f"  - `{path}`" for path in conflict_files),
        ]
        if resume_context.get("detail"):
            conflict_lines.append(f"- Integrator detail: {resume_context['detail']}")
        sections.append(
            "## Rebase Conflict Resolution Required\n\n"
            "Your branch conflicted during serial rebase integration. Rebase onto the latest "
            "integration `HEAD`, resolve every conflicting file listed below cleanly, re-verify "
            "your tests, and commit with `git commit -s` before emitting `CANDIDATE_READY`:\n\n"
            + "\n".join(conflict_lines)
        )

    resume_lines: list[str] = []
    if resume_context:
        if resume_context.get("job_id"):
            job_bits = [f"rc=`{resume_context.get('rc')}`"]
            if resume_context.get("site_id"):
                job_bits.append(f"site=`{resume_context['site_id']}`")
            if resume_context.get("out_dir"):
                job_bits.append(f"out_dir=`{resume_context['out_dir']}`")
            if resume_context.get("watch_path"):
                job_bits.append(f"watch_path=`{resume_context['watch_path']}`")
            elif resume_context.get("spool"):
                job_bits.append(f"spool=`{resume_context['spool']}`")
            resume_lines.append(
                f"- Completed async GPU job: `{resume_context['job_id']}` ("
                + ", ".join(job_bits)
                + ")"
            )
        if resume_context.get("reason") and not conflict_files:
            resume_lines.append(f"- Job completion reason: `{resume_context['reason']}`")
        if resume_context.get("detail") and not conflict_files:
            resume_lines.append(f"- Job completion detail: {resume_context['detail']}")
        if resume_context.get("resume_hint"):
            resume_lines.append(f"- Saved `resume_hint`: {resume_context['resume_hint']}")
    elif task.resume_hint:
        resume_lines.append(f"- Saved `resume_hint`: {task.resume_hint}")
    if resume_lines:
        sections.append(
            "## Resumed Turn Context (`SUBMIT_JOB` / `WAITING_JOB` Completed)\n\n"
            "Your earlier async job finished; inspect its outputs under `out_dir` and continue "
            "from where you left off without repeating already completed work:\n\n"
            + "\n".join(resume_lines)
        )

    sections.append("## Dependency Task Receipts\n\n" + _format_dependency_receipts(receipts))

    sections.append(
        "## Falsified Hypotheses Blacklist (`blackboard/falsified.jsonl`)\n\n"
        "Do NOT repeat any disproved hypothesis below without genuinely new contradicting "
        "evidence:\n\n" + format_falsified_blacklist(falsified_entries)
    )

    sections.append(
        "## Layer-1 Blackboard Pull Guidance\n\n"
        f"- Task & artifact index: `{index_path}` — look up any prior task's `turns_dir`, "
        "`paths`, and `summary` before reading full logs.\n"
        f"- Current Pareto frontier: `{bb.frontier_path}`\n"
        f"- Campaign pitfalls: `{bb.pitfalls_path}`\n"
        f"- Peer full turn archives live read-only under `{ws / TASKS_DIRNAME}/<task_id>/turns/`."
    )

    dev_job_dir = ws / TASKS_DIRNAME / task.id / "dev_jobs" / "<slug>"
    dev_req_example = dev_job_dir / "run_request.json"
    dev_out_example = dev_job_dir / "out"
    default_gpus = task.gpus if task.gpus > 0 else 1
    sections.append(
        "## Remote GPU Execution via Executor (`SUBMIT_JOB` Protocol)\n\n"
        "**Single Execution Plane**: do **NOT** invoke `spoolctl`, hardcode any cluster site or "
        "spool path, or manage Slurm leases directly. All remote GPU/compute jobs (compilation, "
        "unit tests, microbenchmarks, stop-gate checks) go exclusively through the `Executor` "
        "agent, which handles site health/queue routing, lease management, and failover.\n\n"
        "1. Write a cluster-agnostic `run_request.json` under your task directory "
        f"(e.g., `{dev_req_example}`) declaring only your business command and resource needs "
        "(no `site`, `site_id`, or `spool` fields):\n\n"
        "```json\n"
        "{\n"
        '  "phase": "dev_job",\n'
        '  "job_name": "<short_slug>",\n'
        '  "command": "pytest -q tests/... && python3 bench.py --out $OUT_DIR/result.json",\n'
        f'  "gpus": {default_gpus},\n'
        '  "nodes": 1,\n'
        '  "wall_s": 2700,\n'
        '  "disk_tier": false,\n'
        '  "env": {},\n'
        f'  "out_dir": "{dev_out_example}",\n'
        '  "artifact_paths": ["result.json"]\n'
        "}\n"
        "```\n\n"
        "2. Immediately end your turn (do **NOT** sleep or poll) by writing your decision YAML:\n\n"
        "```yaml\n"
        "decision: SUBMIT_JOB\n"
        'summary: "Submit <description> via Executor dev_job"\n'
        f'request_path: "{dev_req_example}"\n'
        'resume_hint: "<exact artifact path under out_dir and next verification step when woken>"\n'
        "```\n\n"
        "Python forwards `request_path` unchanged to `Executor`, releases your slot at 0 tokens, "
        "monitors for stalls, and wakes you automatically with `rc`, `site_id`, `out_dir`, and "
        "`watch_path` once the job completes.\n\n"
        "Do **NOT** self-sign or write `bench_receipt.json` or anything under `<workspace>/receipts/`: "
        "submit committed code + `candidate_overlay.yaml` + optional `artifacts` paths, and let "
        "Python's independent `CheckRunner` measure and sign HMAC receipts."
    )

    if extra_notes:
        sections.append("## Additional Context\n\n" + "\n".join(f"- {n}" for n in extra_notes))

    sections.append(decision_file_instruction(decision_path))
    return "\n\n".join(sections).strip() + "\n"


# ------------------------------------------------------------ challenger prompt


def build_challenger_prompt(
    *,
    target_id: str,
    reason: str,
    workspace: str | Path,
    decision_path: str | Path,
    diff_text: str = "",
    changed_files: Sequence[str] = (),
    candidate_overlay_path: str | Path | None = None,
    receipt_summary: str = "",
    sibling_kernels: Sequence[str] = (),
    gate_trigger: str = "",
    autonomy: str = "",
) -> str:
    """Assemble a stateless fresh-eyes adversarial review prompt for ``challenger``."""
    ws = Path(workspace).resolve()
    bb = BlackboardStore(ws)
    eff_autonomy = str(autonomy or "").strip()
    sections: list[str] = [
        f"# Adversarial Fresh-Eyes Review: `{target_id}`\n\n"
        f"- Review trigger: {reason}\n"
        + (f"- Human gate context: `{gate_trigger}`\n" if gate_trigger else "")
        + (f"- Autonomy mode: `{eff_autonomy}`\n" if eff_autonomy else "")
        + (
            "- Changed files: " + ", ".join(f"`{p}`" for p in changed_files) + "\n"
            if changed_files
            else ""
        )
        + (
            f"- `candidate_overlay.yaml`: `{candidate_overlay_path}`\n"
            if candidate_overlay_path
            else ""
        )
        + f"- Blackboard index: `{bb.index_path}`"
    ]
    if diff_text.strip():
        sections.append(f"## Candidate Diff\n\n```diff\n{diff_text.strip()[:_MAX_DIFF_CHARS]}\n```")
    if receipt_summary.strip():
        sections.append(f"## Machine-Readable Receipt & Gate Summary\n\n{receipt_summary.strip()}")
    if sibling_kernels:
        sib_lines = "\n".join(f"- `{k}`" for k in sibling_kernels)
        sections.append(
            "## Sibling-Kernel Same-Class Bug Sweep List\n\n"
            "Inspect each sibling kernel below for the same bug class:\n\n"
            f"{sib_lines}"
        )
    sections.append(decision_file_instruction(decision_path))
    return "\n\n".join(sections).strip() + "\n"


# ------------------------------------------------------------- executor prompt


def _format_execution_incidents(incidents: Sequence[Mapping[str, Any] | str]) -> str:
    if not incidents:
        return "*(No active infrastructure incidents reported.)*"
    lines: list[str] = []
    for idx, item in enumerate(incidents, start=1):
        if isinstance(item, str):
            text = item.strip()
            if text:
                lines.append(f"{idx}. {text}")
            continue
        if not isinstance(item, Mapping):
            continue
        kind = str(item.get("blame") or item.get("kind") or "INFRA_FAULT").strip()
        site = str(item.get("site_id") or item.get("site") or "").strip()
        task_id = str(item.get("task_id") or "").strip()
        rc = item.get("rc")
        stage = str(item.get("stage_reached") or item.get("stage") or "").strip()
        reason = str(item.get("reason") or item.get("detail") or item.get("summary") or "").strip()
        meta_parts: list[str] = [f"`{kind}`"]
        if site:
            meta_parts.append(f"site=`{site}`")
        if task_id:
            meta_parts.append(f"task=`{task_id}`")
        if stage:
            meta_parts.append(f"stage=`{stage}`")
        if rc is not None:
            meta_parts.append(f"rc=`{rc}`")
        header = f"{idx}. " + " | ".join(meta_parts)
        if reason:
            header += f": {reason}"
        lines.append(header)
        stderr_tail = str(item.get("stderr_tail") or "").strip()
        if stderr_tail:
            lines.append(f"   - stderr_tail: `{stderr_tail[:300]}`")
        log_path = str(item.get("log_path") or "").strip()
        if log_path:
            lines.append(f"   - log_path: `{log_path}`")
    return "\n".join(lines) if lines else "*(No active infrastructure incidents reported.)*"


def _format_blocked_tasks_for_ops(blocked_tasks: Sequence[PerfTask | Mapping[str, Any]]) -> str:
    if not blocked_tasks:
        return "*(No tasks currently blocked on infrastructure.)*"
    lines = [
        "| Task ID | Kind | Status | Pool/GPUs | Reason / Ref |",
        "|---|---|---|---|---|",
    ]
    for item in blocked_tasks:
        if isinstance(item, PerfTask):
            tid = item.id
            kind = item.kind
            status = item.status
            pool_gpus = f"`{item.pool}`/{item.gpus}"
            detail = item.resume_hint or item.ref or item.goal[:80]
        elif isinstance(item, Mapping):
            tid = str(item.get("task_id") or item.get("id") or "unknown")
            kind = str(item.get("kind") or "-")
            status = str(item.get("status") or "blocked")
            pool = str(item.get("pool") or "-")
            gpus = item.get("gpus", "-")
            pool_gpus = f"`{pool}`/{gpus}"
            detail = str(item.get("reason") or item.get("detail") or item.get("goal") or "-")[:120]
        else:
            continue
        lines.append(f"| `{tid}` | `{kind}` | `{status}` | {pool_gpus} | {detail} |")
    return "\n".join(lines)


def _format_site_health_table(
    site_health: Mapping[str, Mapping[str, Any]],
    *,
    ops_store: OpsMemoryStore,
) -> str:
    if not site_health:
        return "*(No per-site health telemetry recorded yet.)*"
    lines = [
        "| Site | Status | Avg Queue (s) | Recent Failures | Active Excluded Nodes | Reason |",
        "|---|---|---:|---:|---|---|",
    ]
    for sid in sorted(site_health):
        info = site_health[sid]
        if not isinstance(info, Mapping):
            continue
        status = str(info.get("status") or "unknown")
        q = info.get("avg_queue_s")
        q_str = (
            f"{float(q):.1f}" if isinstance(q, (int, float)) and not isinstance(q, bool) else "-"
        )
        failures = int(info.get("recent_failures", 0) or 0)
        excluded = ops_store.active_excluded_nodes(sid)
        excl_str = ", ".join(f"`{n}`" for n in excluded) if excluded else "-"
        reason = str(info.get("reason") or "-")
        lines.append(f"| `{sid}` | `{status}` | {q_str} | {failures} | {excl_str} | {reason} |")
    return "\n".join(lines)


def _format_distilled_recipes_table(
    recipes: Sequence[DistilledRecipe | Mapping[str, Any]],
) -> str:
    if not recipes:
        return "*(No distilled execution recipes registered.)*"
    lines = [
        "| Recipe ID | Mode | Origin | SHA-1 | Supported Topologies | Description |",
        "|---|---|---|---|---|---|",
    ]
    for item in recipes:
        if isinstance(item, DistilledRecipe):
            rid = item.recipe_id
            mode = item.mode
            origin = "builtin" if item.builtin else "verified-custom"
            sha = item.recipe_sha1[:12]
            topos = ", ".join(item.supported_topologies[:4]) or "-"
            desc = item.description
        elif isinstance(item, Mapping):
            rid = str(item.get("recipe_id") or "unknown")
            mode = str(item.get("mode") or "-")
            origin = "builtin" if item.get("builtin", False) else "verified-custom"
            sha = str(item.get("recipe_sha1") or "")[:12] or "-"
            raw_topos = item.get("supported_topologies") or ()
            topos = ", ".join(str(t) for t in list(raw_topos)[:4]) or "-"
            desc = str(item.get("description") or "-")
        else:
            continue
        lines.append(f"| `{rid}` | `{mode}` | {origin} | `{sha}` | {topos} | {desc} |")
    return "\n".join(lines)


def _serialize_run_request_mapping(run_request: Any) -> dict[str, Any]:
    if run_request is None:
        return {}
    to_dict = getattr(run_request, "to_dict", None)
    if callable(to_dict):
        converted = to_dict()
        if isinstance(converted, Mapping):
            return dict(converted)
    if isinstance(run_request, Mapping):
        return dict(run_request)
    return {}


def build_executor_prompt(
    *,
    workspace: str | Path,
    decision_path: str | Path,
    mode: str = "incident",
    ops_memory: OpsMemoryStore | None = None,
    ops_memory_summary: str | None = None,
    incidents: Sequence[Mapping[str, Any] | str] = (),
    blocked_tasks: Sequence[PerfTask | Mapping[str, Any]] = (),
    site_health: Mapping[str, Mapping[str, Any]] | None = None,
    recipes: Sequence[DistilledRecipe | Mapping[str, Any]] | None = None,
    run_request: Any | None = None,
    run_request_path: str | Path | None = None,
    site_config_paths: Sequence[str | Path] = (),
    cluster_skills: Sequence[str] = (),
    reference_recipes_dir: str | Path | None = None,
    extra_notes: Sequence[str] = (),
    max_ops_summary_chars: int = DEFAULT_SUMMARY_MAX_CHARS,
) -> str:
    """Assemble an Executor prompt for ``mode='dispatch'`` or ``mode='incident'``."""
    clean_mode = str(mode or "incident").strip().lower()
    if clean_mode not in ("dispatch", "incident"):
        raise ValueError(
            f"unknown executor prompt mode {mode!r}; expected 'dispatch' or 'incident'"
        )

    ws = Path(workspace).resolve()
    store = ops_memory if ops_memory is not None else OpsMemoryStore(ws / OPS_MEMORY_DIRNAME)
    resolved_health = dict(site_health) if site_health is not None else store.all_site_health()
    resolved_recipes: Sequence[DistilledRecipe | Mapping[str, Any]] = (
        list(recipes) if recipes is not None else store.list_recipes(include_builtin=True)
    )
    resolved_summary = (
        ops_memory_summary
        if ops_memory_summary is not None
        else store.format_summary(max_chars=max_ops_summary_chars)
    )
    req_map = _serialize_run_request_mapping(run_request)

    resolved_sites = [str(p).strip() for p in site_config_paths if str(p).strip()]
    if not resolved_sites and isinstance(req_map.get("site_config_paths"), Sequence):
        resolved_sites = [
            str(p).strip()
            for p in req_map["site_config_paths"]
            if not isinstance(req_map["site_config_paths"], (str, bytes)) and str(p).strip()
        ]
    resolved_ref_dir = (
        str(reference_recipes_dir).strip()
        if reference_recipes_dir is not None and str(reference_recipes_dir).strip()
        else str(req_map.get("reference_recipes_dir") or "").strip()
    )
    resolved_skills = [str(s).strip() for s in cluster_skills if str(s).strip()]

    mode_label = (
        "dispatch (Normal Task Execution — submit & exit immediately with `JOB_SUBMITTED`)"
        if clean_mode == "dispatch"
        else "incident (Infrastructure Fault Diagnosis & Self-Healing)"
    )
    header_lines = [
        "# Executor Operations Turn",
        "",
        f"- Mode: `{mode_label}`",
        f"- Workspace: `{ws}`",
        f"- Persistent ops memory directory: `{store.ops_dir}`",
    ]
    if run_request_path is not None and str(run_request_path).strip():
        header_lines.append(f"- Frozen `run_request.json`: `{run_request_path}`")
    if req_map.get("executor_job_path"):
        header_lines.append(f"- Target `executor_job.json`: `{req_map['executor_job_path']}`")
    if resolved_sites:
        header_lines.append(
            "- Site configuration files: " + ", ".join(f"`{p}`" for p in resolved_sites)
        )
    if resolved_skills:
        header_lines.append(
            "- Available cluster skills: " + ", ".join(f"`{s}`" for s in resolved_skills)
        )
    if resolved_ref_dir:
        header_lines.append(f"- Local reference recipes directory: `{resolved_ref_dir}`")
    header_lines.append(
        "- Zero-Trust TCB reminder: do NOT alter target model code, "
        "`canonical_serving_config.yaml`, `Eval Harness`, `locked_env`, or "
        "`<workspace>/receipts/`."
    )
    sections: list[str] = ["\n".join(header_lines)]

    budget_line = (
        "1. **Strict Time Budget**: complete this `dispatch` turn in **< 2-3 minutes** "
        "(hard timeout **8m** / 480s; `incident` turns: < 3-4 minutes / hard timeout 10m).\n"
        if clean_mode == "dispatch"
        else "1. **Strict Time Budget**: complete this `incident` turn in **< 3-4 minutes** "
        "(hard timeout **10m** / 600s; `dispatch` turns: < 2-3 minutes / hard timeout 8m).\n"
    )
    sections.append(
        "## Fast-Turn Operational Discipline\n\n"
        + budget_line
        + "2. **Submit & Yield Immediately (Zero Polling)**: NEVER `sleep` or poll waiting "
        "for Slurm jobs to enter `RUNNING` or benchmarks to finish inside an Executor turn — "
        "write the spool/job script, ensure or submit at most one Slurm lease if needed, write "
        "`executor_job.json`, and **IMMEDIATELY write `JOB_SUBMITTED`** so the 0-token Python "
        "watcher takes over.\n"
        "3. **Zero Source-Tree Wandering**: NEVER grep or explore `agent-flow/` or target "
        "model source code during Executor turns — read ONLY `run_request.json`, "
        "`ops_memory/`, `site*.yaml`, and `reference_recipes/README.md` (use `README.md` "
        "first instead of reading large reference `.py` files line by line).\n"
        "4. **Batch Cluster Calls**: combine cluster status checks into a single shell call "
        "and respect cluster CLI rate limits (never call rate-limited helpers in a tight "
        "retry loop)."
    )

    if req_map:
        req_yaml = yaml.safe_dump(req_map, sort_keys=True, allow_unicode=True).strip()
        sections.append(
            f"## Structured RunRequest (Frozen TCB Contract)\n\n```yaml\n{req_yaml}\n```"
        )

    if clean_mode == "dispatch":
        exec_job_target = str(req_map.get("executor_job_path") or "<out_dir>/executor_job.json")
        out_dir_target = str(req_map.get("out_dir") or "<out_dir>")
        req_phase = str(req_map.get("phase") or "").strip().lower()
        if req_phase == "dev_job":
            sections.append(
                "## Dispatch Execution Protocol (`dev_job` — 0-Token Suspension)\n\n"
                "1. Select the best healthy site from the declared `site*.yaml` configs and "
                "`ops_memory/` (respecting `disk_tier`, quarantined `bad_nodes`, active "
                "`site_cooldowns`, queue depth, and `env_quirks`).\n"
                "2. Stage/sync the task worktree (`repo_path` / `commit_sha`), reuse or provision "
                "a compatible allocation/lease (`gpus`, `nodes`, `wall_s`), and launch the "
                "Optimizer's `command` verbatim with requested `env` and `OUT_DIR` pointed at "
                f"`{out_dir_target}`.\n"
                f"3. Write `{exec_job_target}` and **immediately end your turn** with "
                "`decision: JOB_SUBMITTED` (`job_id` and locally `stat`-able `watch_path`, plus "
                "`site_id`, `slurm_job_id`, `out_dir`, `spool`).\n"
                "4. **Do NOT sleep or poll** waiting for GPU completion: Python's "
                "`executor_bridge.py` polls `watch_path` locally at 0 LLM tokens and wakes the "
                "Optimizer automatically once finished."
            )
        else:
            sections.append(
                "## Dispatch Execution Protocol (0-Token Suspension)\n\n"
                "1. Select the best healthy site from the declared `site*.yaml` configs and "
                "`ops_memory/` (respecting quarantined `bad_nodes`, active `site_cooldowns`, and "
                "`env_quirks`).\n"
                "2. Reuse an existing compatible allocation/lease or provision one on demand; launch "
                "the workload using the frozen `canonical_serving_config_path` (and optional "
                "`disagg_spec_path`), propagating `run_spec` (`expected_commit_sha`, "
                "`expected_config_sha256`, `nonce`, `locked_env`, `expected_gpus`) so the job writes "
                f"`provenance.json` and outputs under `{out_dir_target}`.\n"
                f"3. Write `{exec_job_target}` and **immediately end your turn** with "
                "`decision: JOB_SUBMITTED` (`job_id` and locally `stat`-able `watch_path`, plus "
                "`site_id`, `slurm_job_id`, `exec_recipe_id`, `exec_recipe_sha1`).\n"
                "4. **Do NOT sleep or poll** waiting for GPU completion: Python's `executor_bridge.py` "
                "polls `watch_path` locally at 0 LLM tokens and runs deterministic TCB verification "
                "once finished."
            )
    else:
        sections.append(
            "## Infrastructure Incidents & Fault Events\n\n"
            + _format_execution_incidents(incidents)
        )
        has_stall_check = any(
            isinstance(inc, Mapping) and str(inc.get("kind") or "") == "WAITING_JOB_STALL_CHECK"
            for inc in incidents
        )
        if has_stall_check:
            sections.append(
                "## Stalled Waiting-Job Self-Healing Protocol (`WAITING_JOB_STALL_CHECK`)\n\n"
                "1. Inspect the job's queue state, active/pending leases, and log tail on the "
                "reported site (batch checks in one shell call).\n"
                "2. If the job is legitimately running and advancing, emit `INFRA_RESOLVED` with "
                "evidence so the 0-token watcher continues uninterrupted.\n"
                "3. If the job is queue-starved or wedged while a healthy peer site is available: "
                "cancel the wedged job/lease, record `site_cooldowns` / `bad_nodes` / `env_quirks` "
                "as needed, and EITHER:\n"
                "   - **Transparent failover**: re-dispatch `request_path` onto the healthy peer "
                "site and return `OPS_ACTION_APPLIED` with `rebound_jobs: {<task_id>: {job_id, "
                "watch_path, site_id, slurm_job_id, spool, out_dir, token}}` (include the new "
                "job's `token` from `executor_job.json`) so Python seamlessly "
                "switches `watch_path` without waking the worker, OR\n"
                "   - **Wake & requeue**: write `rc=75` (or pass `requeue_tasks: [<task_id>]` in "
                "`OPS_ACTION_APPLIED`) so the task retries cleanly without deducting attempts."
            )
        sections.append(
            "## Blocked / Impacted Tasks\n\n" + _format_blocked_tasks_for_ops(blocked_tasks)
        )

    sections.append(
        "## Site Health & Active Exclusions\n\n"
        + _format_site_health_table(resolved_health, ops_store=store)
    )

    sections.append(
        "## Available Distilled Python Execution Recipes\n\n"
        + _format_distilled_recipes_table(resolved_recipes)
    )

    sections.append(
        f"## Persistent Operations Memory (`ops_memory/`)\n\n{resolved_summary.strip()}"
    )

    if extra_notes:
        sections.append(
            "## Additional Operations Context\n\n" + "\n".join(f"- {n}" for n in extra_notes)
        )

    sections.append(decision_file_instruction(decision_path))
    return "\n\n".join(sections).strip() + "\n"


__all__ = [
    "ALL_TAGS",
    "AnalysisContextBundle",
    "build_analyst_context_bundle",
    "build_analyst_prompt",
    "build_challenger_prompt",
    "build_executor_prompt",
    "build_optimizer_prompt",
    "build_planner_prompt",
    "format_concurrency_telemetry",
    "format_falsified_blacklist",
    "format_frontier_summary",
    "format_graph_summary",
    "format_ledger_summary",
    "render_tag_guidance",
    "render_tag_section",
    "resolve_optimizer_spool_context",
]
