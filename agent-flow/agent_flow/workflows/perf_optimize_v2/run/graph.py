# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task graph model, validation, admission, and scheduling for ``perf_optimize_v2``.

Key differences from ``trtllm_modeling_v2``:
- Eight performance task primitives (:data:`TASK_KINDS`).
- Development-time file mutex locks on ``touches`` are REMOVED: parallel
  optimizers may edit the same file in isolated worktrees and serialize only at
  ``verify_and_land`` / rebase integration. Only ``exclusive=True`` serializes
  task execution.
- First-class ``waiting_job`` status for 0-token async GPU suspension and
  ``notify_planner`` modes (``auto | on_done | on_any | silent``).
"""

from __future__ import annotations

import copy
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import yaml

from .blackboard import write_text_atomic

TASK_KINDS: tuple[str, ...] = (
    "frontier_scout",
    "profile_capture",
    "profile_analyze",
    "prescreen",
    "optimize",
    "verify_and_land",
    "postmortem",
    "milestone_reconcile",
)
PYTHON_ONLY_KINDS: frozenset[str] = frozenset(
    {"profile_capture", "verify_and_land", "milestone_reconcile"}
)
NOTIFY_MODES: tuple[str, ...] = ("auto", "on_done", "on_any", "silent")
STATUSES: tuple[str, ...] = (
    "pending",
    "running",
    "waiting_job",
    "waiting_approval",
    "done",
    "failed",
    "abandoned",
)
TASK_STATUSES: tuple[str, ...] = STATUSES
ORCHESTRATOR_STATUSES: frozenset[str] = frozenset(
    {"running", "waiting_job", "waiting_approval", "done", "failed"}
)
PRIORITIES: tuple[str, ...] = ("required", "nice_to_have")
POOLS: tuple[str, ...] = ("bench", "dev", "any")
OPTIMIZER_TAGS: tuple[str, ...] = ("config", "host", "kernel", "disagg", "cleanup")
VALID_TAGS: tuple[str, ...] = (*OPTIMIZER_TAGS, "postmortem")

GRAPH_FILENAME = "graph.yaml"
MAX_ATTEMPTS = 3
MAX_GOAL_CHARS = 2000


def _flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "yes", "1")


def _prefix_matches(path: str, prefix: str) -> bool:
    clean_path = path.lstrip("./")
    clean_prefix = prefix.lstrip("./")
    if clean_prefix.endswith("/"):
        return clean_path.startswith(clean_prefix)
    return clean_path == clean_prefix or clean_path.startswith(clean_prefix + "/")


@dataclass
class PerfTask:
    """One node in a ``perf_optimize_v2`` task graph."""

    id: str
    kind: str
    goal: str
    depends_on: list[str] = field(default_factory=list)
    #: Non-blocking scheduling preference hints: tasks with fewer unmet soft deps rank first.
    depends_on_soft: list[str] = field(default_factory=list)
    #: Soft hint of files/dirs this task expects to edit (NOT a parallel lock).
    touches: list[str] = field(default_factory=list)
    gpus: int = 0
    pool: str = "dev"
    est_minutes: int = 30
    priority: str = "required"
    status: str = "pending"
    attempts: int = 1
    tags: list[str] = field(default_factory=list)
    ref: str = ""
    #: Only ``exclusive=True`` prevents concurrent tasks from running alongside.
    exclusive: bool = False
    #: Planner notification policy on task transitions: ``auto|on_done|on_any|silent``.
    notify_planner: str = "auto"
    #: Async job metadata populated while ``status == "waiting_job"``.
    waiting_job_id: str = ""
    waiting_spool: str = ""
    waiting_watch_path: str = ""
    waiting_site_id: str = ""
    waiting_since: str = ""
    #: Pending approval ticket ID populated while ``status == "waiting_approval"``.
    waiting_approval_id: str = ""
    fork_from: str = ""
    resume_hint: str = ""
    #: Optional structured evaluation target fields (first-class Agg or Disagg xPyD config).
    deployment: str = ""
    serving_config: dict[str, Any] | str | None = None
    disagg_spec: dict[str, Any] | None = None
    concurrency: int | None = None
    point_id: str = ""
    topology: str = ""
    regime: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PerfTask:
        resources = dict(data.get("resources") or {})
        raw_serving = data.get("serving_config")
        serving_config: dict[str, Any] | str | None
        if isinstance(raw_serving, Mapping):
            serving_config = copy.deepcopy(dict(raw_serving))
        elif isinstance(raw_serving, (str, Path)) and str(raw_serving).strip():
            serving_config = str(raw_serving).strip()
        else:
            serving_config = None

        raw_disagg = data.get("disagg_spec")
        disagg_spec: dict[str, Any] | None = (
            copy.deepcopy(dict(raw_disagg))
            if isinstance(raw_disagg, Mapping) and raw_disagg
            else None
        )

        raw_conc = data.get("concurrency")
        concurrency: int | None = None
        if isinstance(raw_conc, int) and not isinstance(raw_conc, bool):
            concurrency = raw_conc
        elif isinstance(raw_conc, str) and raw_conc.strip().lstrip("-").isdigit():
            concurrency = int(raw_conc.strip())

        return cls(
            id=str(data.get("id", "")),
            kind=str(data.get("kind", "")),
            goal=str(data.get("goal", "")),
            depends_on=[str(d) for d in data.get("depends_on") or ()],
            depends_on_soft=[str(d) for d in data.get("depends_on_soft") or ()],
            touches=[str(t) for t in data.get("touches") or ()],
            gpus=int(resources.get("gpus", data.get("gpus", 0)) or 0),
            pool=str(resources.get("pool", data.get("pool", "dev")) or "dev"),
            est_minutes=int(resources.get("est_minutes", data.get("est_minutes", 30)) or 30),
            priority=str(data.get("priority", "required")),
            status=str(data.get("status", "pending")),
            attempts=int(data.get("attempts", 1) or 1),
            tags=[str(tag) for tag in data.get("tags") or ()],
            ref=str(data.get("ref", "")),
            exclusive=_flag(data.get("exclusive", False)),
            notify_planner=str(data.get("notify_planner", "auto")),
            waiting_job_id=str(data.get("waiting_job_id", "")),
            waiting_spool=str(data.get("waiting_spool", "")),
            waiting_watch_path=str(data.get("waiting_watch_path", "")),
            waiting_site_id=str(data.get("waiting_site_id", "")),
            waiting_since=str(data.get("waiting_since", "")),
            waiting_approval_id=str(data.get("waiting_approval_id", "")),
            fork_from=str(data.get("fork_from", "")),
            resume_hint=str(data.get("resume_hint", "")),
            deployment=str(data.get("deployment") or "").strip().lower(),
            serving_config=serving_config,
            disagg_spec=disagg_spec,
            concurrency=concurrency,
            point_id=str(data.get("point_id") or "").strip(),
            topology=str(data.get("topology") or "").strip(),
            regime=str(data.get("regime") or "").strip(),
        )

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["resources"] = {
            "gpus": out.pop("gpus"),
            "pool": out.pop("pool"),
            "est_minutes": out.pop("est_minutes"),
        }
        for optional_key in (
            "tags",
            "ref",
            "waiting_job_id",
            "waiting_spool",
            "waiting_watch_path",
            "waiting_site_id",
            "waiting_since",
            "waiting_approval_id",
            "fork_from",
            "resume_hint",
            "deployment",
            "serving_config",
            "disagg_spec",
            "concurrency",
            "point_id",
            "topology",
            "regime",
        ):
            val = out[optional_key]
            if val is None or val == "" or val == [] or val == {}:
                del out[optional_key]
        return out


@dataclass
class GraphRevision:
    """One adopted planner revision record."""

    number: int
    reason: str


@dataclass
class PerfGraph:
    """The campaign's structured task graph, owned and persisted by Python."""

    tasks: list[PerfTask] = field(default_factory=list)
    revisions: list[GraphRevision] = field(default_factory=list)

    def by_id(self) -> dict[str, PerfTask]:
        return {t.id: t for t in self.tasks}

    @classmethod
    def load(cls, path: str | Path) -> PerfGraph:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(
            tasks=[PerfTask.from_dict(t) for t in raw.get("tasks") or ()],
            revisions=[GraphRevision(**r) for r in raw.get("revisions") or ()],
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        data = {
            "tasks": [t.as_dict() for t in self.tasks],
            "revisions": [asdict(r) for r in self.revisions],
        }
        write_text_atomic(target, yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
        return target


def tasks_conflict(a: PerfTask, b: PerfTask) -> bool:
    """Whether ``a`` and ``b`` cannot run concurrently.

    Only ``exclusive=True`` serializes execution; overlapping ``touches`` files
    are explicitly permitted during development because each optimizer works in
    its own worktree and serializes on rebase at integration time.
    """
    return bool(a.exclusive or b.exclusive)


def find_cycle(tasks: Mapping[str, PerfTask]) -> list[str]:
    """Return one dependency cycle over ``depends_on`` + ``depends_on_soft``, or ``[]``."""
    state: dict[str, int] = {}
    stack: list[str] = []

    def visit(tid: str) -> list[str]:
        state[tid] = 1
        stack.append(tid)
        for dep in (*tasks[tid].depends_on, *tasks[tid].depends_on_soft):
            if dep not in tasks:
                continue
            if state.get(dep) == 1:
                return stack[stack.index(dep) :] + [dep]
            if state.get(dep) is None:
                found = visit(dep)
                if found:
                    return found
        state[tid] = 2
        stack.pop()
        return []

    for tid in tasks:
        if state.get(tid) is None:
            found = visit(tid)
            if found:
                return found
    return []


def validate_graph(
    graph: PerfGraph,
    *,
    max_gpus: int | None = None,
    denied_paths: Sequence[str] = (),
) -> list[str]:
    """Return every admissibility error in ``graph`` (batched)."""
    errors: list[str] = []
    ids = [t.id for t in graph.tasks]
    for tid in sorted({i for i in ids if i and ids.count(i) > 1}):
        errors.append(f"task id {tid!r} is used more than once")

    tasks = graph.by_id()
    for task in graph.tasks:
        where = f"task {task.id!r}"
        if not task.id.strip():
            errors.append("a task has an empty id")
        if task.kind not in TASK_KINDS:
            errors.append(f"{where}: kind {task.kind!r} is not one of {list(TASK_KINDS)}")
        if task.priority not in PRIORITIES:
            errors.append(f"{where}: priority {task.priority!r} is not one of {list(PRIORITIES)}")
        if task.status not in STATUSES:
            errors.append(f"{where}: status {task.status!r} is not one of {list(STATUSES)}")
        if task.notify_planner not in NOTIFY_MODES:
            errors.append(
                f"{where}: notify_planner {task.notify_planner!r} is not one of "
                f"{list(NOTIFY_MODES)}"
            )
        if task.pool not in POOLS:
            errors.append(f"{where}: pool {task.pool!r} is not one of {list(POOLS)}")
        if not task.goal.strip():
            errors.append(f"{where}: goal must be non-empty")
        if task.gpus < 0:
            errors.append(f"{where}: gpus must be >= 0")
        if max_gpus is not None and task.gpus > max_gpus:
            errors.append(f"{where}: asks for {task.gpus} GPUs; site maximum is {max_gpus}")
        if task.deployment and task.deployment.strip().lower() not in ("agg", "disagg"):
            errors.append(f"{where}: deployment {task.deployment!r} must be 'agg' or 'disagg'")
        if task.concurrency is not None and (
            isinstance(task.concurrency, bool) or task.concurrency <= 0
        ):
            errors.append(f"{where}: concurrency must be a positive integer")
        if task.serving_config is not None and not isinstance(task.serving_config, (dict, str)):
            errors.append(f"{where}: serving_config must be a mapping or config path string")
        if task.disagg_spec is not None and not isinstance(task.disagg_spec, dict):
            errors.append(f"{where}: disagg_spec must be a YAML mapping")

        valid_tag_set = set(VALID_TAGS)
        for raw_tag in task.tags:
            clean_tag = str(raw_tag).strip().lower()
            if not clean_tag or clean_tag not in valid_tag_set:
                errors.append(f"{where}: tag {raw_tag!r} is not one of {list(VALID_TAGS)}")

        for dep in task.depends_on:
            if dep == task.id:
                errors.append(f"{where}: hard-depends on itself")
            elif dep not in tasks:
                errors.append(f"{where}: depends on unknown task {dep!r}")

        for dep in task.depends_on_soft:
            if dep == task.id:
                errors.append(f"{where}: soft-depends on itself")
            elif dep not in tasks:
                errors.append(f"{where}: soft-depends on unknown task {dep!r}")
            elif dep in task.depends_on:
                errors.append(
                    f"{where}: {dep!r} appears in both 'depends_on' and 'depends_on_soft'"
                )

        if denied_paths:
            for touched in task.touches:
                if any(_prefix_matches(touched, denied) for denied in denied_paths):
                    errors.append(f"{where}: touches denied path {touched!r}")

    cycle = find_cycle(tasks)
    if cycle:
        errors.append("dependency cycle: " + " -> ".join(cycle))
    return errors


def critical_path_minutes(graph: PerfGraph) -> dict[str, int]:
    """Longest remaining chain of estimated minutes from each task to a sink."""
    tasks = graph.by_id()
    dependents: dict[str, list[str]] = {tid: [] for tid in tasks}
    for task in graph.tasks:
        for dep in (*task.depends_on, *task.depends_on_soft):
            if dep in dependents:
                dependents[dep].append(task.id)
    memo: dict[str, int] = {}

    def length(tid: str) -> int:
        if tid not in memo:
            task = tasks[tid]
            own = 0 if task.status == "done" else task.est_minutes
            memo[tid] = own + max((length(child) for child in dependents[tid]), default=0)
        return memo[tid]

    return {tid: length(tid) for tid in tasks}


_UNMET_SOFT_STATUSES: frozenset[str] = frozenset(
    {"pending", "running", "waiting_job", "waiting_approval"}
)


def _unstarted_soft_deps_count(task: PerfTask, tasks: Mapping[str, PerfTask]) -> int:
    return sum(1 for dep in task.depends_on_soft if dep in tasks and tasks[dep].status == "pending")


def unmet_soft_deps_count(task: PerfTask, tasks: Mapping[str, PerfTask]) -> int:
    """Count soft dependencies in ``task.depends_on_soft`` that are not yet terminal."""
    return sum(
        1
        for dep in task.depends_on_soft
        if dep in tasks and tasks[dep].status in _UNMET_SOFT_STATUSES
    )


def ready_tasks(graph: PerfGraph) -> list[PerfTask]:
    """Pending tasks whose hard ``depends_on`` dependencies are all ``done``.

    ``depends_on_soft`` acts as a non-blocking scheduling priority hint: tasks
    with fewer unmet soft dependencies are ordered first, while all hard-ready
    tasks remain eligible for concurrent dispatch when slots are available.
    """
    tasks = graph.by_id()
    ready = [
        t
        for t in graph.tasks
        if t.status == "pending"
        and all(d in tasks and tasks[d].status == "done" for d in t.depends_on)
    ]
    return sorted(
        ready,
        key=lambda t: (
            _unstarted_soft_deps_count(t, tasks),
            unmet_soft_deps_count(t, tasks),
        ),
    )


def _id_order(tid: str) -> tuple[str | int, ...]:
    return tuple(int(part) if idx % 2 else part for idx, part in enumerate(re.split(r"(\d+)", tid)))


def compute_blocker_summary(graph: PerfGraph) -> list[dict[str, Any]]:
    """Rank non-done tasks by direct and transitive ``pending`` tasks they hard-block.

    Returns entries sorted by ``total_blocked`` descending (ties broken by
    direct blocked count descending, then natural task ID order):
    ``[{"blocker_id": str, "status": str, "direct_blocked": list[str], "total_blocked": int}]``.
    Only tasks blocking at least one ``pending`` downstream task are included.
    """
    tasks = graph.by_id()
    hard_dependents: dict[str, list[str]] = {tid: [] for tid in tasks}
    for task in graph.tasks:
        for dep in task.depends_on:
            if dep in hard_dependents and dep != task.id:
                hard_dependents[dep].append(task.id)

    summary: list[dict[str, Any]] = []
    for task in graph.tasks:
        if task.status == "done":
            continue
        direct = sorted(
            {
                child_id
                for child_id in hard_dependents.get(task.id, ())
                if tasks[child_id].status == "pending"
            },
            key=_id_order,
        )
        visited: set[str] = {task.id}
        stack: list[str] = list(hard_dependents.get(task.id, ()))
        blocked_pending: set[str] = set()
        while stack:
            curr = stack.pop()
            if curr in visited:
                continue
            visited.add(curr)
            curr_task = tasks[curr]
            if curr_task.status == "done":
                continue
            if curr_task.status == "pending":
                blocked_pending.add(curr)
            stack.extend(hard_dependents.get(curr, ()))

        if blocked_pending:
            summary.append(
                {
                    "blocker_id": task.id,
                    "status": task.status,
                    "direct_blocked": direct,
                    "total_blocked": len(blocked_pending),
                }
            )

    summary.sort(
        key=lambda item: (
            -int(item["total_blocked"]),
            -len(item["direct_blocked"]),
            _id_order(str(item["blocker_id"])),
        )
    )
    return summary


def next_to_start(
    graph: PerfGraph,
    free_gpus: int,
    *,
    resumed: Iterable[str] = (),
    held: Callable[[PerfTask], int] | None = None,
    held_back: Iterable[str] = (),
    waited: Mapping[str, float] | None = None,
) -> list[PerfTask]:
    """Select ready tasks to dispatch now given ``free_gpus`` available devices.

    Priority order: resumed tasks first, then ``required`` ahead of
    ``nice_to_have``, then fewer unmet ``depends_on_soft`` hints, then longest
    critical path plus waiting minutes, then natural ID order. Parallel tasks
    touching the same files are allowed; only ``exclusive=True`` tasks serialize
    execution.
    """
    first = set(resumed)
    waiting = set(held_back)
    tasks = graph.by_id()
    if find_cycle(tasks):
        return []

    path = critical_path_minutes(graph)
    aged = dict(waited or {})
    running = [t for t in graph.tasks if t.status == "running"]
    candidates = sorted(
        ready_tasks(graph),
        key=lambda t: (
            t.id not in first,
            t.priority != "required",
            _unstarted_soft_deps_count(t, tasks),
            unmet_soft_deps_count(t, tasks),
            -(path.get(t.id, 0) + aged.get(t.id, 0.0)),
            _id_order(t.id),
        ),
    )

    chosen: list[PerfTask] = []
    claimed: list[PerfTask] = []
    waiting_required = False

    for task in candidates:
        if task.id in waiting:
            continue
        if task.priority != "required" and waiting_required:
            continue
        if any(tasks_conflict(task, other) for other in running + chosen + claimed):
            if task.exclusive:
                # Hold lower-ranked tasks so active work drains for the exclusive task.
                break
            if task.id in first:
                claimed.append(task)
            continue
        need = task.gpus if held is None else held(task)
        if need > free_gpus:
            if task.id in first:
                claimed.append(task)
            if task.priority == "required":
                waiting_required = True
            continue
        free_gpus -= need
        chosen.append(task)
    return chosen


def apply_revision(
    current: PerfGraph,
    proposed: PerfGraph,
    reason: str,
    *,
    not_started_attempts: Mapping[str, Sequence[int]] | None = None,
    max_attempts: int = MAX_ATTEMPTS,
    **validation: Any,
) -> tuple[PerfGraph, list[str]]:
    """Validate and adopt a planner revision while protecting orchestrator-owned states.

    - ``running``, ``waiting_job``, ``done``, and ``failed`` are orchestrator-owned.
    - Active tasks (``running`` or ``waiting_job``) dropped by the proposal are
      preserved unchanged.
    - A ``failed`` task transitioned to ``pending`` by the planner counts as an
      explicit retry (incrementing ``attempts``) unless effective attempts
      (excluding ``not_started_attempts``) have already reached ``max_attempts``.
    - A newly added task carrying an orchestrator status is coerced to ``pending``.
    """
    if not reason.strip():
        return current, ["a graph revision must state a non-empty reason"]

    known = current.by_id()
    owned = {tid: t for tid, t in known.items() if t.status in ORCHESTRATOR_STATUSES}
    merged: list[PerfTask] = []
    refused: list[str] = []

    for raw_task in proposed.tasks:
        task = copy.deepcopy(raw_task)
        before = known.get(task.id)
        task.attempts = before.attempts if before is not None else 1

        if before is not None and before.status == "failed" and task.status == "pending":
            unstarted = set((not_started_attempts or {}).get(task.id, ()))
            effective_attempts = before.attempts - len(unstarted)
            if effective_attempts >= max_attempts:
                refused.append(
                    f"task {task.id!r} exhausted {max_attempts} attempt(s) "
                    f"(attempt {before.attempts}, {len(unstarted)} uncounted): "
                    "run postmortem, split, or reshape instead of retrying"
                )
            task.attempts += 1
        elif task.id in owned:
            prev = owned[task.id]
            task.status = prev.status
            if prev.status == "waiting_job":
                task.waiting_job_id = prev.waiting_job_id
                task.waiting_spool = prev.waiting_spool
                task.fork_from = prev.fork_from
                task.resume_hint = prev.resume_hint
            elif prev.status == "waiting_approval":
                task.waiting_approval_id = prev.waiting_approval_id
            for attr in (
                "deployment",
                "serving_config",
                "disagg_spec",
                "concurrency",
                "point_id",
                "topology",
                "regime",
            ):
                if not getattr(task, attr) and getattr(prev, attr):
                    setattr(task, attr, copy.deepcopy(getattr(prev, attr)))
        elif task.status in ORCHESTRATOR_STATUSES:
            task.status = "pending"

        merged.append(task)

    kept_ids = {t.id for t in merged}
    for tid, prev in owned.items():
        if prev.status in ("running", "waiting_job", "waiting_approval") and tid not in kept_ids:
            merged.append(copy.deepcopy(prev))

    candidate = PerfGraph(
        tasks=merged,
        revisions=[*current.revisions, GraphRevision(len(current.revisions) + 1, reason.strip())],
    )
    errors = refused + validate_graph(candidate, **validation)
    return (current, errors) if errors else (candidate, [])


def stalled(revisions_since_progress: int, cap: int) -> bool:
    """Return True when planner revisions without progress reached ``cap``."""
    return revisions_since_progress >= cap


__all__ = [
    "GRAPH_FILENAME",
    "GraphRevision",
    "MAX_ATTEMPTS",
    "MAX_GOAL_CHARS",
    "NOTIFY_MODES",
    "OPTIMIZER_TAGS",
    "ORCHESTRATOR_STATUSES",
    "POOLS",
    "PRIORITIES",
    "PYTHON_ONLY_KINDS",
    "PerfGraph",
    "PerfTask",
    "STATUSES",
    "TASK_KINDS",
    "TASK_STATUSES",
    "VALID_TAGS",
    "apply_revision",
    "compute_blocker_summary",
    "critical_path_minutes",
    "find_cycle",
    "next_to_start",
    "ready_tasks",
    "stalled",
    "tasks_conflict",
    "unmet_soft_deps_count",
    "validate_graph",
]
