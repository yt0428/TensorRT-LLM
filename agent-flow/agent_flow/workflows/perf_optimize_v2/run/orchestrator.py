# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Event-driven graph orchestrator for ``perf_optimize_v2``.

Single-threaded control plane invariants:
- Only the main loop thread mutates and atomically persists ``graph.yaml`` and
  ``planner_events.json`` (zero TTL event drops).
- Workers returning ``WAITING_JOB`` immediately release their agent slot at
  0 tokens, enter ``waiting_job``, and wake as soon as ``<spool>/done/<job>.rc``
  (or an injected ``poll_job`` hook) signals completion — forwarding
  ``fork_from`` and ``resume_hint``.
- ``notify_planner`` (``on_done`` / ``on_any``) and mid-task
  ``tasks/<id>/milestones.jsonl`` entries with ``wake_planner: true`` trigger
  immediate ``urgent=True`` planner wakeups bypassing ``event_window_s``.
- ``SPLIT_NEEDED``, ``HYPOTHESIS_FALSIFIED``, ``REGIME_SHIFTED``,
  ``IMPLEMENTATION_FIXABLE``, ``REVISE``, ``ESCALATE_HUMAN``, and non-environment
  ``BLOCKED`` always wake the planner urgently.
- ``BLOCKED(reason=environment)`` and ``EmptyResponse`` / transient transport
  errors auto-requeue without consuming task attempt budget.
- ``DONE`` is vetoed if ``e2e_reconcile_owed > 0``, required tasks remain open,
  or ``final_check`` fails.
- Real-time operator intervention via ``<workspace>/inbox/`` (compatible with
  ``trtllm_modeling_v2.run.inbox``) and lossless crash-restart recovery.
"""

from __future__ import annotations

import copy
import errno
import json
import os
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from ..agents import decisions as decision_mod
from . import graph as graph_mod
from .blackboard import (
    BlackboardStore,
    FalsifiedEntry,
    FrontierState,
    read_json,
    utc_now,
    write_json_atomic,
    write_text_atomic,
)

EVENTS_FILENAME = "planner_events.json"
TASKS_DIRNAME = "tasks"
MILESTONES_FILENAME = "milestones.jsonl"
DISPATCH_DIRNAME = "dispatch"
PAUSE_CONTROL_FILENAME = "control.pause"
STOP_CONTROL_FILENAME = "control.stop"
APPROVALS_DIRNAME = "approvals"
APPROVALS_PENDING_DIRNAME = "pending"
APPROVALS_DECISIONS_DIRNAME = "decisions"
APPROVALS_TAKEN_DIRNAME = "taken"
APPROVALS_RESOLVED_DIRNAME = "resolved"
INBOX_DIRNAME = "inbox"
INBOX_TAKEN_DIRNAME = "taken"
OPERATOR_PREFIX = "message from the operator"
URGENT_OPERATOR_PREFIX = f"{OPERATOR_PREFIX}, now"
INBOX_NOW_SUFFIX = ".now"
INBOX_MAX_CHARS = 1200

DONE = "DONE"
ESCALATE = "ESCALATE"
GRAPH_UPDATED = "GRAPH_UPDATED"

DEFAULT_MAX_PARALLEL_TASKS = 10
DEFAULT_EXECUTOR_COOLDOWN_S = 120.0
DEFAULT_REVISION_CAP = 5
DEFAULT_EVENT_WINDOW_S = 900.0
DEFAULT_POLL_S = 2.0
DEFAULT_HEARTBEAT_INTERVAL_S = 15.0
DEFAULT_LEASE_TICK_INTERVAL_S = 60.0
DEFAULT_STARVATION_WAKE_S = 180.0
DEFAULT_STARVATION_COOLDOWN_S = 600.0
CONCURRENCY_STARVATION_KIND = "CONCURRENCY_STARVATION"
DEFAULT_WAITING_JOB_STALL_S = 1800.0
DEFAULT_WAITING_JOB_STALL_COOLDOWN_S = 1800.0
WAITING_JOB_STALL_CHECK_KIND = "WAITING_JOB_STALL_CHECK"
MAX_REFUSALS = 3
MAX_PLANNER_FAILURES = 5
PLANNER_RETRY_S = 30.0
PLANNER_ENV_MAX_WAIT_S = 900.0
DEFAULT_ENVIRONMENT_RETRIES = 10
DEFAULT_INFRA_RETRIES = 1

STORAGE_FULL = frozenset({errno.EDQUOT, errno.ENOSPC})

ENVIRONMENT_FAILURE_RE = re.compile(
    r"EmptyResponse|TransportClosed|closed stdout|sqlite|state (?:db|runtime)|"
    r"serverOverloaded|overloaded|rate.?limit|\b(?:429|502|503|504)\b|"
    r"Connection(?:Error|ResetError| reset| refused| aborted)|ECONNRESET|Broken pipe|"
    r"not logged in|authenticat",
    re.IGNORECASE,
)
_BLOCKED_ENV_RE = re.compile(r"\bblocked_reason\s*[:=]?\s*environment\b", re.IGNORECASE)

FINISHING_DECISIONS: frozenset[str] = decision_mod.finishing_decisions() | {"DONE", "CHECKED"}
SUSPENDING_DECISIONS: frozenset[str] = decision_mod.suspending_decisions()
APPROVAL_WAITING_DECISIONS: frozenset[str] = frozenset({"WAITING_APPROVAL"})
URGENT_DECISIONS: frozenset[str] = decision_mod.urgent_decisions() | {
    "ANALYSIS_READY",
    "GATE_REJECTED",
    "NO_DECISION",
    "INTEGRATION_FAILED",
    "REBASE_CONFLICT",
}


def post_feedback(workspace: str | Path, text: str, *, now: bool = False) -> Path:
    """Write an operator message to ``<workspace>/inbox/`` (modeling_v2 compatible)."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("feedback message must be non-empty")
    inbox = Path(workspace) / INBOX_DIRNAME
    inbox.mkdir(parents=True, exist_ok=True)
    clock_ns = time.time_ns()
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(clock_ns / 1e9))
    suffix = INBOX_NOW_SUFFIX if now else ""
    path = inbox / f"{stamp}.{clock_ns % 10**9:09d}-{os.getpid()}{suffix}.md"
    partial = inbox / f".{path.name}.partial"
    with open(partial, "x", encoding="utf-8") as handle:
        handle.write(cleaned + "\n")
    os.replace(partial, path)
    return path


def take_feedback(
    workspace: str | Path,
    *,
    settle_s: float = 0.0,
    settle_max_s: float = 600.0,
    now_immediate: bool = True,
    now_epoch: float | None = None,
) -> list[tuple[str, bool]]:
    """Consume settled messages from ``<workspace>/inbox/`` into ``inbox/taken/``.

    Returns a list of ``(event_text, is_urgent)`` pairs in oldest-first order.
    """
    inbox = Path(workspace) / INBOX_DIRNAME
    if not inbox.is_dir():
        return []
    waiting = sorted(inbox.glob("*.md"))
    if not waiting:
        return []

    current = time.time() if now_epoch is None else now_epoch
    has_urgent = any(p.stem.endswith(INBOX_NOW_SUFFIX) for p in waiting)
    if settle_s > 0 and not (now_immediate and has_urgent):
        ages: list[float] = []
        for path in waiting:
            try:
                ages.append(current - path.stat().st_mtime)
            except OSError:
                continue
        if not ages or (min(ages) < settle_s and max(ages) < settle_max_s):
            return []

    taken = inbox / INBOX_TAKEN_DIRNAME
    messages: list[tuple[str, bool]] = []
    for path in waiting:
        try:
            text = path.read_text(encoding="utf-8").strip()
            taken.mkdir(exist_ok=True)
            os.replace(path, taken / path.name)
        except OSError:
            continue
        if not text:
            continue
        urgent = path.stem.endswith(INBOX_NOW_SUFFIX)
        name = path.stem[: -len(INBOX_NOW_SUFFIX)] if urgent else path.stem
        if len(text) > INBOX_MAX_CHARS:
            text = (
                f"{text[:INBOX_MAX_CHARS].rstrip()} ... [{len(text)} chars; full file: "
                f"{taken / path.name}]"
            )
        prefix = URGENT_OPERATOR_PREFIX if urgent else OPERATOR_PREFIX
        messages.append((f"{prefix} ({name}): {text}", urgent))
    return messages


def _validate_approval_id(approval_id: str) -> str:
    cleaned = str(approval_id).strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned or cleaned in (".",):
        raise ValueError(f"invalid approval_id {approval_id!r}")
    return cleaned


def append_campaign_milestone(
    workspace: str | Path,
    event: str,
    *,
    reason: str = "",
    task_id: str = "",
    approval_id: str = "",
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Append one structured JSONL event to ``<workspace>/milestones.jsonl``."""
    ws = Path(workspace)
    ws.mkdir(parents=True, exist_ok=True)
    path = ws / MILESTONES_FILENAME
    record: dict[str, Any] = {
        "at": utc_now(),
        "event": str(event).strip(),
    }
    if reason.strip():
        record["reason"] = reason.strip()
    if task_id.strip():
        record["task_id"] = task_id.strip()
    if approval_id.strip():
        record["approval_id"] = approval_id.strip()
    if isinstance(extra, Mapping):
        for key, val in extra.items():
            record[str(key)] = val
    line = json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
    return path


def request_pause(workspace: str | Path, reason: str = "") -> Path:
    """Atomically write ``<workspace>/dispatch/control.pause`` to pause new dispatches."""
    path = Path(workspace) / DISPATCH_DIRNAME / PAUSE_CONTROL_FILENAME
    write_json_atomic(
        path,
        {
            "at": utc_now(),
            "pid": os.getpid(),
            "reason": str(reason or "").strip(),
        },
    )
    return path


def request_resume(workspace: str | Path) -> bool:
    """Remove ``<workspace>/dispatch/control.pause``; returns True if it existed."""
    path = Path(workspace) / DISPATCH_DIRNAME / PAUSE_CONTROL_FILENAME
    if not path.exists():
        return False
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True


def is_paused(workspace: str | Path) -> tuple[bool, str]:
    """Return ``(paused, reason)`` from ``<workspace>/dispatch/control.pause``."""
    path = Path(workspace) / DISPATCH_DIRNAME / PAUSE_CONTROL_FILENAME
    if not path.is_file():
        return False, ""
    data = read_json(path)
    if data is not None:
        return True, str(data.get("reason") or "").strip()
    try:
        return True, path.read_text(encoding="utf-8").strip()
    except OSError:
        return True, ""


def request_stop(
    workspace: str | Path,
    *,
    force: bool = False,
    reason: str = "",
) -> Path:
    """Atomically write ``<workspace>/dispatch/control.stop`` to stop the orchestrator."""
    path = Path(workspace) / DISPATCH_DIRNAME / STOP_CONTROL_FILENAME
    write_json_atomic(
        path,
        {
            "at": utc_now(),
            "pid": os.getpid(),
            "force": bool(force),
            "reason": str(reason or "").strip(),
        },
    )
    return path


def is_stop_requested(workspace: str | Path) -> tuple[bool, bool, str]:
    """Return ``(requested, force, reason)`` from ``<workspace>/dispatch/control.stop``."""
    path = Path(workspace) / DISPATCH_DIRNAME / STOP_CONTROL_FILENAME
    if not path.is_file():
        return False, False, ""
    data = read_json(path)
    if data is not None:
        return True, bool(data.get("force", False)), str(data.get("reason") or "").strip()
    try:
        return True, False, path.read_text(encoding="utf-8").strip()
    except OSError:
        return True, False, ""


def write_pending_approval(
    workspace: str | Path,
    approval_id: str,
    payload: Mapping[str, Any],
) -> Path:
    """Atomically write ``<workspace>/approvals/pending/<approval_id>.json``."""
    clean_id = _validate_approval_id(approval_id)
    path = Path(workspace) / APPROVALS_DIRNAME / APPROVALS_PENDING_DIRNAME / f"{clean_id}.json"
    record: dict[str, Any] = {
        "approval_id": clean_id,
        "created_at": utc_now(),
        **copy.deepcopy(dict(payload)),
    }
    record["approval_id"] = clean_id
    write_json_atomic(path, record)
    return path


def list_pending_approvals(workspace: str | Path) -> list[dict[str, Any]]:
    """Return all pending approval payloads under ``<workspace>/approvals/pending/``."""
    pending_dir = Path(workspace) / APPROVALS_DIRNAME / APPROVALS_PENDING_DIRNAME
    if not pending_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(pending_dir.glob("*.json")):
        data = read_json(path)
        if data is None:
            continue
        data.setdefault("approval_id", path.stem)
        out.append(data)
    return out


def record_approval_decision(
    workspace: str | Path,
    approval_id: str,
    *,
    granted: bool,
    note: str = "",
) -> Path:
    """Atomically write an operator decision into ``<workspace>/approvals/decisions/``."""
    clean_id = _validate_approval_id(approval_id)
    ws = Path(workspace)
    pending_path = ws / APPROVALS_DIRNAME / APPROVALS_PENDING_DIRNAME / f"{clean_id}.json"
    pending_data = read_json(pending_path) if pending_path.is_file() else None

    decision_record: dict[str, Any] = {
        "approval_id": clean_id,
        "granted": bool(granted),
        "decision": "granted" if granted else "rejected",
        "note": str(note or "").strip(),
        "decided_at": utc_now(),
        "pid": os.getpid(),
    }
    if pending_data is not None:
        for key in ("task_id", "target_task_id", "approval_required_paths", "gate"):
            if key in pending_data and key not in decision_record:
                decision_record[key] = copy.deepcopy(pending_data[key])

    decision_path = ws / APPROVALS_DIRNAME / APPROVALS_DECISIONS_DIRNAME / f"{clean_id}.json"
    write_json_atomic(decision_path, decision_record)

    if pending_path.is_file():
        resolved_dir = ws / APPROVALS_DIRNAME / APPROVALS_RESOLVED_DIRNAME
        resolved_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(pending_path, resolved_dir / pending_path.name)
        except OSError:
            pending_path.unlink(missing_ok=True)
    return decision_path


def drain_approval_decisions(workspace: str | Path) -> list[dict[str, Any]]:
    """Consume pending decisions from ``<workspace>/approvals/decisions/`` atomically."""
    ws = Path(workspace)
    decisions_dir = ws / APPROVALS_DIRNAME / APPROVALS_DECISIONS_DIRNAME
    if not decisions_dir.is_dir():
        return []
    waiting = sorted(decisions_dir.glob("*.json"))
    if not waiting:
        return []

    taken_dir = decisions_dir / APPROVALS_TAKEN_DIRNAME
    pending_dir = ws / APPROVALS_DIRNAME / APPROVALS_PENDING_DIRNAME
    drained: list[dict[str, Any]] = []
    for path in waiting:
        data = read_json(path)
        try:
            taken_dir.mkdir(parents=True, exist_ok=True)
            os.replace(path, taken_dir / path.name)
        except OSError:
            continue
        if data is None:
            continue
        approval_id = str(data.get("approval_id") or path.stem).strip()
        data["approval_id"] = approval_id
        pending_file = pending_dir / f"{approval_id}.json"
        pending_file.unlink(missing_ok=True)
        drained.append(data)
    return drained


@dataclass(frozen=True)
class PerfEvent:
    """One structured planner event persisted across process restarts."""

    text: str
    urgent: bool = False
    kind: str = "info"
    task_id: str = ""
    attempt: int = 0
    report: bool = False
    quiet: bool = False
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "text": self.text,
            "urgent": self.urgent,
            "kind": self.kind,
            "task_id": self.task_id,
            "attempt": self.attempt,
            "report": self.report,
            "quiet": self.quiet,
        }
        if self.payload:
            out["payload"] = copy.deepcopy(self.payload)
        return out

    @classmethod
    def from_dict(cls, data: Any) -> PerfEvent:
        if isinstance(data, str):
            return cls(text=data, urgent=True)
        if not isinstance(data, Mapping):
            return cls(text=str(data), urgent=True)
        raw_payload = data.get("payload")
        payload = copy.deepcopy(dict(raw_payload)) if isinstance(raw_payload, Mapping) else {}
        return cls(
            text=str(data.get("text", "")),
            urgent=bool(data.get("urgent", False)),
            kind=str(data.get("kind", "info")),
            task_id=str(data.get("task_id", "")),
            attempt=int(data.get("attempt", 0) or 0),
            report=bool(data.get("report", False)),
            quiet=bool(data.get("quiet", False)),
            payload=payload,
        )


@dataclass
class WorkerOutcome:
    """Structured result returned by a task worker or 0-token Python executor."""

    decision: str
    summary: str = ""
    note: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    job_id: str = ""
    spool: str = ""
    fork_from: str = ""
    resume_hint: str = ""
    blocked_reason: str = ""
    landed: bool = False

    @classmethod
    def from_raw(cls, raw: WorkerOutcome | Mapping[str, Any] | str) -> WorkerOutcome:
        if isinstance(raw, WorkerOutcome):
            return raw
        if isinstance(raw, Mapping):
            decision = str(raw.get("decision", "")).strip()
            summary = str(raw.get("summary", "")).strip()
            note = str(raw.get("note", "")).strip()
            return cls(
                decision=decision,
                summary=summary,
                note=note,
                payload=dict(raw),
                job_id=str(raw.get("job_id", "")).strip(),
                spool=str(raw.get("spool", "")).strip(),
                fork_from=str(raw.get("fork_from", "")).strip(),
                resume_hint=str(raw.get("resume_hint", "")).strip(),
                blocked_reason=str(raw.get("blocked_reason", "")).strip(),
                landed=bool(raw.get("landed", False)),
            )
        head, _, tail = str(raw).partition("\n")
        return cls(decision=head.strip(), note=tail.strip())


@dataclass
class PlannerTurn:
    """Snapshot and accumulated events handed to one planner turn."""

    events: list[PerfEvent]
    graph: graph_mod.PerfGraph
    frontier: FrontierState
    refusals: list[str] = field(default_factory=list)
    resources: dict[str, Any] = field(default_factory=dict)
    e2e_reconcile_owed: int = 0
    max_parallel: int = DEFAULT_MAX_PARALLEL_TASKS
    free_gpus: int | None = None
    worker_slots: int | None = None
    planner_reserved: int = 1
    executor_reserved: int = 0

    @property
    def event_texts(self) -> list[str]:
        return [ev.text for ev in self.events]


@dataclass
class PlannerAnswer:
    """Result returned by one planner turn."""

    decision: str
    summary: str = ""
    graph: graph_mod.PerfGraph | None = None
    problem: str = ""


@dataclass(frozen=True)
class JobPollResult:
    """Status returned when polling a ``waiting_job`` task's async GPU job."""

    done: bool
    rc: int | None = None
    detail: str = ""


@dataclass(frozen=True)
class FinalCheckResult:
    """Result of the final reconciliation check evaluated before honoring ``DONE``."""

    passed: bool
    reasons: tuple[str, ...] = ()


@runtime_checkable
class PerfServices(Protocol):
    """Dependency-injection protocol enabling fast pure-CPU fakes and real backends."""

    def plan(self, turn: PlannerTurn) -> PlannerAnswer:
        """Run one planner turn and return its decision (and proposed graph)."""
        ...

    def run_task(
        self,
        task: graph_mod.PerfTask,
        *,
        resume_context: Mapping[str, Any] | None = None,
    ) -> WorkerOutcome | Mapping[str, Any] | str:
        """Execute one task turn or 0-token Python node and return its outcome."""
        ...

    def free_gpus(self) -> int:
        """Return currently available GPU count for scheduling."""
        ...


@dataclass
class CallbackPerfServices:
    """Callable-based :class:`PerfServices` adapter for tests and workflow wiring."""

    plan_fn: Callable[[PlannerTurn], PlannerAnswer]
    run_task_fn: Callable[
        [graph_mod.PerfTask, Mapping[str, Any] | None],
        WorkerOutcome | Mapping[str, Any] | str,
    ]
    free_gpus_fn: Callable[[], int] = lambda: 8
    poll_job_fn: (
        Callable[[graph_mod.PerfTask, str, str], JobPollResult | tuple[bool, int | None] | bool]
        | None
    ) = None
    probe_job_progress_fn: (
        Callable[[graph_mod.PerfTask, str, str], Mapping[str, Any] | None] | None
    ) = None
    final_check_fn: Callable[[], FinalCheckResult | Sequence[str]] | None = None
    resource_snapshot_fn: Callable[[], dict[str, Any]] | None = None
    stage_notes_fn: Callable[[], list[str]] | None = None
    on_task_finished_fn: Callable[[graph_mod.PerfTask, WorkerOutcome], None] | None = None
    log_fn: Callable[[str], None] = lambda msg: None
    checkpoint_fn: Callable[[], None] = lambda: None

    def plan(self, turn: PlannerTurn) -> PlannerAnswer:
        return self.plan_fn(turn)

    def run_task(
        self,
        task: graph_mod.PerfTask,
        *,
        resume_context: Mapping[str, Any] | None = None,
    ) -> WorkerOutcome | Mapping[str, Any] | str:
        return self.run_task_fn(task, resume_context)

    def free_gpus(self) -> int:
        return self.free_gpus_fn()

    def poll_job(
        self, task: graph_mod.PerfTask, job_id: str, spool: str
    ) -> JobPollResult | tuple[bool, int | None] | bool | None:
        if self.poll_job_fn is None:
            return None
        return self.poll_job_fn(task, job_id, spool)

    def probe_job_progress(
        self, task: graph_mod.PerfTask, job_id: str, spool: str
    ) -> Mapping[str, Any] | None:
        if self.probe_job_progress_fn is None:
            return None
        return self.probe_job_progress_fn(task, job_id, spool)

    def final_check(self) -> FinalCheckResult | Sequence[str] | None:
        if self.final_check_fn is None:
            return None
        return self.final_check_fn()

    def resource_snapshot(self) -> dict[str, Any]:
        return self.resource_snapshot_fn() if self.resource_snapshot_fn is not None else {}

    def stage_notes(self) -> list[str]:
        return self.stage_notes_fn() if self.stage_notes_fn is not None else []

    def on_task_finished(self, task: graph_mod.PerfTask, outcome: WorkerOutcome) -> None:
        if self.on_task_finished_fn is not None:
            self.on_task_finished_fn(task, outcome)

    def log(self, message: str) -> None:
        self.log_fn(message)

    def checkpoint(self) -> None:
        self.checkpoint_fn()


def _is_env_or_empty_response(outcome: WorkerOutcome) -> bool:
    decision = outcome.decision
    if decision in ("EMPTY_RESPONSE", "EmptyResponse"):
        return True
    if decision == "BLOCKED":
        reason = outcome.blocked_reason or str(outcome.payload.get("blocked_reason") or "")
        if reason.strip().lower() == "environment":
            return True
        if _BLOCKED_ENV_RE.search(outcome.note) or _BLOCKED_ENV_RE.search(outcome.summary):
            return True
    if decision.startswith("raised "):
        combined = f"{decision}\n{outcome.note}\n{outcome.summary}"
        return bool(ENVIRONMENT_FAILURE_RE.search(combined))
    return False


def _is_infra_failure(outcome: WorkerOutcome) -> bool:
    return outcome.decision.startswith("raised ") or outcome.decision == "INTEGRATION_FAILED"


def _parse_iso_epoch(raw: str) -> float | None:
    cleaned = str(raw or "").strip()
    if not cleaned:
        return None
    try:
        dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _poll_spool_rc_file(spool: str, job_id: str, *, watch_path: str = "") -> JobPollResult:
    rc_path: Path | None = None
    if watch_path:
        rc_path = Path(watch_path)
    elif spool and job_id:
        sp = Path(spool)
        rc_path = sp if sp.suffix in (".rc", ".json") else sp / "done" / f"{job_id}.rc"
    if rc_path is None or not rc_path.is_file():
        return JobPollResult(done=False)
    try:
        raw = rc_path.read_text(encoding="utf-8").strip()
        rc = int(raw.splitlines()[0].strip()) if raw else 0
    except (OSError, ValueError):
        rc = 0
    return JobPollResult(done=True, rc=rc, detail=f"rc file {rc_path}")


def _normalize_poll_result(
    raw: Any,
) -> JobPollResult:
    if raw is None:
        return JobPollResult(done=False)
    if isinstance(raw, JobPollResult):
        return raw
    if isinstance(raw, tuple) and len(raw) == 2:
        return JobPollResult(done=bool(raw[0]), rc=raw[1])
    if hasattr(raw, "done"):
        raw_rc = getattr(raw, "rc", None)
        eff_rc = int(raw_rc) if raw_rc is not None and not isinstance(raw_rc, bool) else None
        return JobPollResult(
            done=bool(getattr(raw, "done", False)),
            rc=eff_rc,
            detail=str(getattr(raw, "detail", "") or ""),
        )
    return JobPollResult(done=bool(raw), rc=0 if raw else None)


def _normalize_final_check(
    raw: FinalCheckResult | Sequence[str] | None,
) -> FinalCheckResult:
    if raw is None:
        return FinalCheckResult(passed=True)
    if isinstance(raw, FinalCheckResult):
        return raw
    reasons = tuple(str(r) for r in raw if str(r).strip())
    return FinalCheckResult(passed=not reasons, reasons=reasons)


class PerfGraphOrchestrator:
    """Single-threaded event-driven orchestrator for ``perf_optimize_v2``."""

    def __init__(
        self,
        services: PerfServices,
        workspace: str | Path,
        *,
        blackboard: BlackboardStore | None = None,
        revision_cap: int = DEFAULT_REVISION_CAP,
        max_attempts: int = graph_mod.MAX_ATTEMPTS,
        max_parallel: int = DEFAULT_MAX_PARALLEL_TASKS,
        poll_s: float = DEFAULT_POLL_S,
        event_window_s: float = DEFAULT_EVENT_WINDOW_S,
        max_gpus: int | None = None,
        max_gpu_hours: float | None = None,
        max_wall_hours: float | None = None,
        denied_paths: Sequence[str] = (),
        default_spool: str | Path | None = None,
        environment_retries: int = DEFAULT_ENVIRONMENT_RETRIES,
        infra_retries: int = DEFAULT_INFRA_RETRIES,
        planner_retry_s: float = PLANNER_RETRY_S,
        inbox_settle_s: float = 0.0,
        inbox_now_immediate: bool = True,
        on_heartbeat: Callable[[], None] | None = None,
        heartbeat_interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_S,
        on_lease_tick: Callable[[], Mapping[str, Any] | None] | None = None,
        lease_tick_interval_s: float = DEFAULT_LEASE_TICK_INTERVAL_S,
        on_executor_incident: Callable[[Sequence[Mapping[str, Any]]], Any] | None = None,
        executor_cooldown_s: float = DEFAULT_EXECUTOR_COOLDOWN_S,
        reserve_executor_slot: bool | None = None,
        starvation_wake_s: float = DEFAULT_STARVATION_WAKE_S,
        starvation_cooldown_s: float = DEFAULT_STARVATION_COOLDOWN_S,
        waiting_job_stall_s: float = DEFAULT_WAITING_JOB_STALL_S,
        waiting_job_stall_cooldown_s: float = DEFAULT_WAITING_JOB_STALL_COOLDOWN_S,
    ) -> None:
        self.s = services
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.blackboard = blackboard or BlackboardStore(self.workspace)

        self.revision_cap = max(1, int(revision_cap))
        self.max_attempts = max(1, int(max_attempts))
        self.max_parallel = max(1, int(max_parallel))
        self.poll_s = max(0.001, float(poll_s))
        self.event_window_s = max(0.0, float(event_window_s))
        self.max_gpus = max_gpus
        self.max_gpu_hours: float | None = (
            None if max_gpu_hours is None else max(0.0, float(max_gpu_hours))
        )
        self.max_wall_hours: float | None = (
            None if max_wall_hours is None else max(0.0, float(max_wall_hours))
        )
        self.denied_paths = tuple(denied_paths)
        self.default_spool = "" if default_spool is None else str(default_spool)
        self.environment_retries = max(0, int(environment_retries))
        self.infra_retries = max(0, int(infra_retries))
        self.planner_retry_s = max(0.0, float(planner_retry_s))
        self.inbox_settle_s = max(0.0, float(inbox_settle_s))
        self.inbox_now_immediate = inbox_now_immediate
        self._on_heartbeat = on_heartbeat
        self.heartbeat_interval_s = max(0.0, float(heartbeat_interval_s))
        self._last_heartbeat_at: float | None = None
        self._on_lease_tick = on_lease_tick
        self.lease_tick_interval_s = max(0.0, float(lease_tick_interval_s))
        self._last_lease_tick_at: float | None = None
        self._on_executor_incident = on_executor_incident
        self.executor_cooldown_s = max(0.0, float(executor_cooldown_s))
        self.reserve_executor_slot: bool = (
            bool(on_executor_incident is not None)
            if reserve_executor_slot is None
            else bool(reserve_executor_slot)
        )
        self._executor_lock = threading.RLock()
        self._pending_executor_incidents: list[dict[str, Any]] = []
        self._executor_future: Future[Any] | None = None
        self._last_executor_finished_at: float | None = None
        self.starvation_wake_s = float(starvation_wake_s)
        self.starvation_cooldown_s = max(0.0, float(starvation_cooldown_s))
        self._starvation_since: float | None = None
        self._last_starvation_wake_at: float | None = None
        self.waiting_job_stall_s = float(waiting_job_stall_s)
        self.waiting_job_stall_cooldown_s = max(0.0, float(waiting_job_stall_cooldown_s))
        self._waiting_job_seen_at: dict[str, tuple[str, float]] = {}
        self._waiting_job_stall_checked: dict[str, tuple[str, float]] = {}
        self._waiting_job_next_probe_at: dict[str, tuple[str, float]] = {}
        self._last_free_gpus: int | None = None

        self._graph_lock = threading.RLock()
        self._downstream_verify_ids: frozenset[str] = frozenset()
        self._unwritten: dict[str, Callable[[], None]] = {}
        self.graph_path = self.workspace / graph_mod.GRAPH_FILENAME
        self.events_path = self.workspace / EVENTS_FILENAME

        self.graph = (
            graph_mod.PerfGraph.load(self.graph_path)
            if self.graph_path.is_file()
            else graph_mod.PerfGraph()
        )
        # Crash recovery: tasks left "running" belong to a dead process -> priority re-queue;
        # tasks left "waiting_job" stay in "waiting_job" so we resume polling their spool jobs.
        restarted = [t for t in self.graph.tasks if t.status == "running"]
        for task in restarted:
            task.status = "pending"
        self._resumed: set[str] = {t.id for t in restarted}

        saved: dict[str, Any] = {}
        if self.events_path.is_file():
            try:
                loaded = json.loads(self.events_path.read_text(encoding="utf-8") or "{}")
                if isinstance(loaded, dict):
                    saved = loaded
            except (OSError, ValueError):
                saved = {}

        self.events: list[PerfEvent] = [
            PerfEvent.from_dict(item) for item in saved.get("events") or ()
        ]
        self.retries: dict[str, int] = {
            str(k): int(v) for k, v in (saved.get("retries") or {}).items()
        }
        self.env_requeues: dict[str, int] = {
            str(k): int(v) for k, v in (saved.get("env_requeues") or {}).items()
        }
        self.not_started_attempts: dict[str, list[int]] = {
            str(k): sorted({int(n) for n in v})
            for k, v in (saved.get("not_started_attempts") or {}).items()
        }
        self._milestone_offsets: dict[str, int] = {
            str(k): int(v) for k, v in (saved.get("milestone_offsets") or {}).items()
        }
        self._resume_contexts: dict[str, dict[str, Any]] = {
            str(k): dict(v)
            for k, v in (saved.get("resume_contexts") or {}).items()
            if isinstance(v, Mapping)
        }
        self._approval_contexts: dict[str, dict[str, Any]] = {
            str(k): dict(v)
            for k, v in (saved.get("approval_contexts") or {}).items()
            if isinstance(v, Mapping)
        }
        self._resumed |= {
            tid
            for tid in self._resume_contexts
            if tid in self.graph.by_id() and self.graph.by_id()[tid].status == "pending"
        }
        self.revisions_since_progress: int = int(saved.get("revisions_since_progress", 0) or 0)
        self._escalated: str = str(saved.get("escalated", ""))
        self._urgent: bool = any(ev.urgent for ev in self.events) or bool(
            saved.get("urgent", False)
        )
        self._first_event_at: float | None = time.monotonic() if self._loud() else None

        self.gpu_hours_used: float = float(saved.get("gpu_hours_used", 0.0) or 0.0)
        self.wall_hours_used: float = float(saved.get("wall_hours_used", 0.0) or 0.0)
        self._wall_base_hours: float = self.wall_hours_used
        self._loop_started_mono: float = time.monotonic()
        self._task_started_at: dict[str, tuple[float, int]] = {}
        self._budget_stop_logged: bool = False
        self._paused_state: str | None = None
        self._stop_logged: bool = False
        self._force_stopped: bool = False
        self._stop_event = threading.Event()

        self._planner: Future[PlannerAnswer] | None = None
        self._turn_events: int = 0
        self._turn_attempt: int = 0
        self._planner_failures: int = 0
        self._planner_env_failures: int = 0
        self._planner_retry_at: float = 0.0
        self._done_said: bool = False
        self._running: dict[str, Future[WorkerOutcome]] = {}
        self._ready_since: dict[str, float] = {}
        self._last_owed_count: int = self.blackboard.provisional_owed_count()
        self._refresh_downstream_verify_snapshot()

        if restarted:
            self._save_graph()
            self._log(
                "[resume] re-queued interrupted running task(s): "
                + ", ".join(t.id for t in restarted)
            )
        waiting_jobs = [t.id for t in self.graph.tasks if t.status == "waiting_job"]
        if waiting_jobs:
            self._log("[resume] polling persisted waiting_job task(s): " + ", ".join(waiting_jobs))
        waiting_approvals = [t.id for t in self.graph.tasks if t.status == "waiting_approval"]
        if waiting_approvals:
            self._log(
                "[resume] awaiting persisted waiting_approval task(s): "
                + ", ".join(waiting_approvals)
            )

    # ------------------------------------------------- main-thread graph & budget
    def _refresh_downstream_verify_snapshot(self) -> None:
        """Recompute the immutable set of task IDs covered by an active ``verify_and_land`` task.

        Called exclusively from the main orchestrator thread whenever ``self.graph`` changes so
        worker threads never iterate ``self.graph.tasks`` concurrently.
        """
        covered: set[str] = set()
        for other in self.graph.tasks:
            if other.kind != "verify_and_land":
                continue
            if other.status in ("done", "abandoned"):
                continue
            if other.ref.strip():
                covered.add(other.ref.strip())
            for dep in other.depends_on:
                if dep.strip():
                    covered.add(dep.strip())
        with self._graph_lock:
            self._downstream_verify_ids = frozenset(covered)

    @property
    def planner_reserved(self) -> int:
        """Number of concurrency slots reserved exclusively for the Planner."""
        return 1

    @property
    def executor_reserved(self) -> int:
        """Number of concurrency slots reserved exclusively for the event-driven Executor."""
        return 1 if self.reserve_executor_slot else 0

    @property
    def reserved_slots(self) -> int:
        """Total reserved control/ops slots (1 Planner + optional 1 Executor)."""
        return self.planner_reserved + self.executor_reserved

    @property
    def worker_slots(self) -> int:
        """Concurrent worker slots available after Planner and optional Executor reservations."""
        return max(1, self.max_parallel - self.reserved_slots)

    def slot_budget(self) -> dict[str, int]:
        """Return the active concurrency slot partition for telemetry and diagnostics."""
        return {
            "max_parallel": self.max_parallel,
            "worker_slots": self.worker_slots,
            "planner_reserved": self.planner_reserved,
            "executor_reserved": self.executor_reserved,
        }

    def queue_executor_incident(self, incident: Mapping[str, Any]) -> bool:
        """Thread-safely enqueue a structured infrastructure incident for the Executor slot.

        Returns ``True`` when accepted for async dispatch, or ``False`` when no
        ``on_executor_incident`` handler is configured or the payload is invalid.
        """
        if self._on_executor_incident is None or not isinstance(incident, Mapping):
            return False
        record = copy.deepcopy(dict(incident))
        if not record:
            return False
        record.setdefault("queued_at", utc_now())
        with self._executor_lock:
            self._pending_executor_incidents.append(record)
        return True

    def _has_pending_executor_incidents(self) -> bool:
        with self._executor_lock:
            return bool(self._pending_executor_incidents)

    def _executor_cooldown_remaining_s(self, now_mono: float | None = None) -> float:
        if self._last_executor_finished_at is None or self.executor_cooldown_s <= 0.0:
            return 0.0
        now = time.monotonic() if now_mono is None else now_mono
        return max(0.0, self._last_executor_finished_at + self.executor_cooldown_s - now)

    def _run_executor_thread(self, batch: tuple[dict[str, Any], ...]) -> Any:
        if self._stop_event.is_set() or self._on_executor_incident is None:
            return None
        return self._on_executor_incident(batch)

    def _maybe_dispatch_executor(self, executor_pool: ThreadPoolExecutor | None) -> bool:
        """Dispatch queued infra incidents in the reserved Executor slot when idle and cooled."""
        if (
            executor_pool is None
            or self._on_executor_incident is None
            or self._executor_future is not None
        ):
            return False
        if self._executor_cooldown_remaining_s() > 0.0:
            return False
        with self._executor_lock:
            if not self._pending_executor_incidents:
                return False
            batch = tuple(self._pending_executor_incidents)
            self._pending_executor_incidents.clear()
        self._log(
            f"[executor] dispatching reserved ops slot for {len(batch)} infrastructure incident(s)"
        )
        self._executor_future = executor_pool.submit(self._run_executor_thread, batch)
        return True

    def _executor_returned(self) -> None:
        if self._executor_future is None:
            return
        future, self._executor_future = self._executor_future, None
        self._last_executor_finished_at = time.monotonic()
        try:
            result = future.result()
        except Exception as exc:
            self._log(f"[executor] incident handler raised (ignored): {exc}")
            return
        if isinstance(result, Mapping):
            decision = str(result.get("decision") or "").strip().upper()
            summary = str(result.get("summary") or "").strip()
            if decision == "OPS_ACTION_APPLIED":
                self._apply_executor_returned_task_actions(result, summary=summary)
            if decision == "INFRA_ESCALATE":
                blocker = str(result.get("blocker") or summary or "unrecoverable infra fault")
                self._note(
                    f"executor INFRA_ESCALATE: {blocker}",
                    urgent=True,
                    kind="infra_escalate",
                    report=True,
                    payload=dict(result),
                )
                self._save_events()
            elif decision:
                self._log(
                    f"[executor] completed with {decision}" + (f": {summary}" if summary else "")
                )

    def _apply_executor_returned_task_actions(
        self,
        result: Mapping[str, Any],
        *,
        summary: str = "",
    ) -> None:
        """Apply Executor ``rebound_jobs`` and ``requeue_tasks`` safely on the main thread."""
        by_id = self.graph.by_id()
        graph_dirty = False
        events_dirty = False

        raw_rebound = result.get("rebound_jobs")
        if isinstance(raw_rebound, Mapping):
            for raw_tid, raw_job in raw_rebound.items():
                tid = str(raw_tid).strip()
                if not tid or not isinstance(raw_job, Mapping):
                    continue
                task = by_id.get(tid)
                if task is None or task.status != "waiting_job":
                    continue
                new_job_id = str(raw_job.get("job_id") or "").strip()
                new_watch = str(raw_job.get("watch_path") or "").strip()
                if not new_job_id or not new_watch:
                    continue
                old_job_id = task.waiting_job_id
                task.waiting_job_id = new_job_id
                task.waiting_watch_path = new_watch
                new_spool = str(raw_job.get("spool") or "").strip()
                task.waiting_spool = new_spool or str(Path(new_watch).parent)
                new_site = str(raw_job.get("site_id") or "").strip()
                if new_site:
                    task.waiting_site_id = new_site
                task.waiting_since = utc_now()
                self._waiting_job_seen_at[tid] = (new_job_id, time.time())
                self._waiting_job_stall_checked.pop(tid, None)
                self._waiting_job_next_probe_at.pop(tid, None)
                graph_dirty = True
                self._log(
                    f"[executor] rebound waiting_job for {tid}: {old_job_id} -> {new_job_id} "
                    f"(site={task.waiting_site_id or '-'}, watch={new_watch})"
                )

        raw_requeue = result.get("requeue_tasks")
        if isinstance(raw_requeue, Sequence) and not isinstance(raw_requeue, (str, bytes)):
            for raw_tid in raw_requeue:
                tid = str(raw_tid).strip()
                task = by_id.get(tid)
                if task is None or task.status != "waiting_job":
                    continue
                old_job_id = task.waiting_job_id
                self._resume_contexts[tid] = {
                    "job_id": old_job_id,
                    "spool": task.waiting_spool,
                    "watch_path": task.waiting_watch_path,
                    "site_id": task.waiting_site_id,
                    "rc": 75,
                    "detail": summary or "requeued by Executor after infra self-heal",
                    "requeued_by_executor": True,
                    "fork_from": task.fork_from,
                    "resume_hint": task.resume_hint,
                }
                task.status = "pending"
                task.waiting_job_id = ""
                task.waiting_spool = ""
                task.waiting_watch_path = ""
                task.waiting_site_id = ""
                task.waiting_since = ""
                self._waiting_job_seen_at.pop(tid, None)
                self._waiting_job_stall_checked.pop(tid, None)
                self._waiting_job_next_probe_at.pop(tid, None)
                self._resumed.add(tid)
                graph_dirty = True
                events_dirty = True
                self._log(
                    f"[executor] requeued waiting_job task {tid} (old_job={old_job_id}) "
                    "without deducting attempt budget"
                )

        if events_dirty:
            self._save_events()
        if graph_dirty:
            self._save_graph()

    @property
    def is_force_stopped(self) -> bool:
        """Whether a forced stop or crash teardown has been triggered."""
        return self._force_stopped or self._stop_event.is_set()

    @property
    def stop_event(self) -> threading.Event:
        """Thread-safe event set immediately on forced stop or crash teardown."""
        return self._stop_event

    def has_downstream_verify_task(self, task_id: str) -> bool:
        """Thread-safe check whether ``task_id`` has an active downstream ``verify_and_land``."""
        with self._graph_lock:
            return task_id in self._downstream_verify_ids

    def current_wall_hours(self) -> float:
        """Total cumulative wall-clock hours elapsed across this campaign."""
        return self._wall_base_hours + max(0.0, time.monotonic() - self._loop_started_mono) / 3600.0

    def current_gpu_hours(self) -> float:
        """Total cumulative GPU-hours consumed (completed + currently running tasks)."""
        now_mono = time.monotonic()
        active_gh = sum(
            max(0.0, now_mono - started) / 3600.0 * gpus
            for started, gpus in self._task_started_at.values()
            if gpus > 0
        )
        return self.gpu_hours_used + active_gh

    def _budget_exhausted_reason(self) -> str | None:
        """Return an exhaustion explanation if an explicit hard budget cap is reached, else None."""
        if self.max_gpu_hours is not None:
            used_gh = self.current_gpu_hours()
            if used_gh >= self.max_gpu_hours:
                return f"GPU-hour budget exhausted ({used_gh:.4f} >= {self.max_gpu_hours:g} GPU-h)"
        if self.max_wall_hours is not None:
            used_wh = self.current_wall_hours()
            if used_wh >= self.max_wall_hours:
                return f"wall-clock budget exhausted ({used_wh:.4f} >= {self.max_wall_hours:g} h)"
        return None

    # ------------------------------------------------------------ service utils
    def _log(self, message: str) -> None:
        fn = getattr(self.s, "log", None)
        if callable(fn):
            fn(message)

    def _checkpoint(self) -> None:
        fn = getattr(self.s, "checkpoint", None)
        if callable(fn):
            fn()

    def _maybe_heartbeat(self, *, force: bool = False) -> None:
        """Invoke ``on_heartbeat`` throttled by ``heartbeat_interval_s``."""
        if self._on_heartbeat is None:
            return
        now_mono = time.monotonic()
        if (
            not force
            and self._last_heartbeat_at is not None
            and (now_mono - self._last_heartbeat_at) < self.heartbeat_interval_s
        ):
            return
        try:
            self._on_heartbeat()
        except OSError as exc:
            if exc.errno not in STORAGE_FULL:
                raise
            self._log(f"[heartbeat] write skipped ({exc})")
            return
        self._last_heartbeat_at = now_mono

    def _has_in_flight_demand(self) -> bool:
        return bool(self._running) or self._has_waiting_jobs()

    @staticmethod
    def _normalize_lease_tick_result(raw: Any) -> dict[str, Any] | None:
        if raw is None:
            return None
        if isinstance(raw, Mapping):
            return dict(raw)
        to_dict = getattr(raw, "to_dict", None)
        if callable(to_dict):
            converted = to_dict()
            if isinstance(converted, Mapping):
                return dict(converted)
        if hasattr(raw, "action"):
            return {
                "action": getattr(raw, "action", ""),
                "job_id": getattr(raw, "job_id", ""),
                "nodes": getattr(raw, "nodes", None),
                "wall_time": getattr(raw, "wall_time", ""),
                "reason": getattr(raw, "reason", ""),
            }
        return None

    def _maybe_lease_tick(self) -> None:
        """Invoke ``on_lease_tick`` throttled by ``lease_tick_interval_s``."""
        if self._on_lease_tick is None:
            return
        now_mono = time.monotonic()
        if (
            self._last_lease_tick_at is not None
            and (now_mono - self._last_lease_tick_at) < self.lease_tick_interval_s
        ):
            return
        self._last_lease_tick_at = now_mono
        try:
            raw = self._on_lease_tick()
        except Exception as exc:
            self._log(f"[lease] on_lease_tick failed (ignored): {exc}")
            return

        result = self._normalize_lease_tick_result(raw)
        if not result:
            return
        action = str(result.get("action") or "").strip().upper()
        if action not in ("PROVISIONED", "EXCEEDS_MAX_WALL"):
            return

        reason = str(result.get("reason") or "").strip()
        job_id = str(result.get("job_id") or "").strip()
        nodes = result.get("nodes")
        wall_time = str(result.get("wall_time") or "").strip()
        extra: dict[str, Any] = {"action": action}
        for key, val in result.items():
            key_str = str(key)
            if key_str in ("event", "at", "reason"):
                continue
            if val is not None and val != "":
                extra[key_str] = val

        milestone_event = (
            "LEASE_PROVISIONED" if action == "PROVISIONED" else "LEASE_CAPACITY_WARNING"
        )
        default_reason = (
            f"provisioned lease job {job_id or 'unknown'}"
            if action == "PROVISIONED"
            else "pending job wall time exceeds maximum lease wall time"
        )
        milestone_reason = reason or default_reason
        self._log(
            f"[lease] {milestone_event} (job_id={job_id or '-'}, nodes={nodes}, "
            f"wall_time={wall_time or '-'}): {milestone_reason}"
        )
        try:
            append_campaign_milestone(
                self.workspace,
                milestone_event,
                reason=milestone_reason,
                extra=extra,
            )
        except OSError as exc:
            if exc.errno not in STORAGE_FULL:
                self._log(f"[lease] failed appending {milestone_event} milestone: {exc}")
            else:
                self._log(f"[lease] milestone write skipped ({exc})")

        if action == "EXCEEDS_MAX_WALL":
            specs_bits = [
                part
                for part in (
                    f"nodes={nodes}" if nodes is not None else "",
                    f"wall_time={wall_time}" if wall_time else "",
                    f"job_id={job_id}" if job_id else "",
                )
                if part
            ]
            meta_suffix = f" ({', '.join(specs_bits)})" if specs_bits else ""
            warning_text = (
                f"lease capacity warning (EXCEEDS_MAX_WALL){meta_suffix}: {milestone_reason}. "
                "Split sweep/benchmark points into smaller jobs or switch to a longer-wall-time QoS."
            )
            if not any(
                ev.kind == "lease_capacity" and ev.text == warning_text for ev in self.events
            ):
                self._note(
                    warning_text,
                    urgent=True,
                    kind="lease_capacity",
                    report=True,
                )
                self._save_events()

    def _stage_notes(self) -> list[str]:
        fn = getattr(self.s, "stage_notes", None)
        return list(fn()) if callable(fn) else []

    def _resource_snapshot(self) -> dict[str, Any]:
        fn = getattr(self.s, "resource_snapshot", None)
        snap = fn() if callable(fn) else {}
        return dict(snap) if isinstance(snap, Mapping) else {}

    def _on_task_finished(self, task: graph_mod.PerfTask, outcome: WorkerOutcome) -> None:
        fn = getattr(self.s, "on_task_finished", None)
        if callable(fn):
            fn(task, outcome)

    def _poll_job(self, task: graph_mod.PerfTask, job_id: str, spool: str) -> JobPollResult:
        fn = getattr(self.s, "poll_job", None)
        if callable(fn):
            custom = fn(task, job_id, spool)
            if custom is not None:
                return _normalize_poll_result(custom)
        return _poll_spool_rc_file(
            spool or self.default_spool,
            job_id,
            watch_path=task.waiting_watch_path,
        )

    def _probe_job_progress(
        self, task: graph_mod.PerfTask, job_id: str, spool: str
    ) -> dict[str, Any]:
        fn = getattr(self.s, "probe_job_progress", None)
        if callable(fn):
            try:
                custom = fn(task, job_id, spool)
            except Exception:
                custom = None
            if isinstance(custom, Mapping):
                return dict(custom)
        watch_path = task.waiting_watch_path or (
            str(Path(spool) / "done" / f"{job_id}.rc") if spool and job_id else ""
        )
        return {
            "state": "unknown",
            "latest_activity_epoch": None,
            "idle_for_s": None,
            "watch_path": watch_path,
            "out_dir": "",
            "site_id": task.waiting_site_id,
            "slurm_job_id": "",
            "request_path": "",
            "executor_job_path": "",
            "log_path": "",
        }

    def _final_check(self) -> FinalCheckResult:
        fn = getattr(self.s, "final_check", None)
        if callable(fn):
            return _normalize_final_check(fn())
        return FinalCheckResult(passed=True)

    # -------------------------------------------------------------- persistence
    def _persist(self, what: str, write_fn: Callable[[], None]) -> None:
        try:
            write_fn()
        except OSError as exc:
            if exc.errno not in STORAGE_FULL:
                raise
            if not self._unwritten:
                self._log(f"[storage] {what} write failed ({exc}): pausing new dispatches")
            self._unwritten[what] = write_fn
        else:
            self._unwritten.pop(what, None)

    def _flush_unwritten(self) -> bool:
        if not self._unwritten:
            return True
        for what, write_fn in list(self._unwritten.items()):
            self._persist(what, write_fn)
        return not self._unwritten

    def _write_events(self) -> None:
        state = {
            "events": [ev.to_dict() for ev in self.events],
            "urgent": self._urgent,
            "retries": self.retries,
            "env_requeues": self.env_requeues,
            "not_started_attempts": self.not_started_attempts,
            "milestone_offsets": self._milestone_offsets,
            "resume_contexts": self._resume_contexts,
            "approval_contexts": self._approval_contexts,
            "revisions_since_progress": self.revisions_since_progress,
            "escalated": self._escalated,
            "gpu_hours_used": round(self.gpu_hours_used, 6),
            "wall_hours_used": round(self.current_wall_hours(), 6),
        }
        write_text_atomic(self.events_path, json.dumps(state, indent=2, sort_keys=True) + "\n")

    def _save_events(self) -> None:
        self._persist(EVENTS_FILENAME, self._write_events)

    def _write_graph(self) -> None:
        self.graph.save(self.graph_path)

    def _save_graph(self) -> None:
        self._persist(graph_mod.GRAPH_FILENAME, self._write_graph)

    # ------------------------------------------------------------------ events
    def _note(
        self,
        text: str,
        *,
        urgent: bool = False,
        kind: str = "info",
        task_id: str = "",
        attempt: int = 0,
        report: bool = False,
        quiet: bool = False,
        payload: Mapping[str, Any] | None = None,
    ) -> None:
        self.events.append(
            PerfEvent(
                text=text,
                urgent=urgent,
                kind=kind,
                task_id=task_id,
                attempt=attempt,
                report=report,
                quiet=quiet,
                payload=copy.deepcopy(dict(payload)) if payload else {},
            )
        )
        if not quiet and self._first_event_at is None:
            self._first_event_at = time.monotonic()
        if urgent:
            self._urgent = True

    def _loud(self) -> bool:
        return any(not ev.quiet for ev in self.events)

    def _operator_waiting(self) -> bool:
        return any(ev.kind == "operator" for ev in self.events)

    def _events_due(self) -> bool:
        if not self._loud():
            return False
        if self._urgent or self._first_event_at is None:
            return True
        return (time.monotonic() - self._first_event_at) >= self.event_window_s

    # ----------------------------------------------- async hooks & polling
    def _milestones_path(self, task_id: str) -> Path:
        return self.workspace / TASKS_DIRNAME / task_id / MILESTONES_FILENAME

    def _poll_milestones_for(self, task: graph_mod.PerfTask) -> bool:
        path = self._milestones_path(task.id)
        if not path.is_file():
            return False
        try:
            raw_bytes = path.read_bytes()
        except OSError:
            return False
        offset = self._milestone_offsets.get(task.id, 0)
        if offset > len(raw_bytes):
            offset = 0
        chunk = raw_bytes[offset:]
        if not chunk:
            return False
        # Only consume complete newline-terminated lines so partial writes never corrupt JSON.
        last_nl = chunk.rfind(b"\n")
        if last_nl == -1:
            return False
        consumed = chunk[: last_nl + 1]
        self._milestone_offsets[task.id] = offset + len(consumed)

        changed = False
        for raw_line in consumed.decode("utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if not isinstance(entry, Mapping):
                continue
            wake = bool(entry.get("wake_planner", False))
            label = str(
                entry.get("event") or entry.get("summary") or entry.get("message") or "milestone"
            ).strip()
            metrics = entry.get("metrics")
            extra = f" | metrics={json.dumps(metrics, sort_keys=True)}" if metrics else ""
            self._note(
                f"milestone from task {task.id} ({task.kind}): {label}{extra}",
                urgent=wake,
                kind="milestone",
                task_id=task.id,
                attempt=task.attempts,
                report=True,
                quiet=False,
            )
            changed = True
        return changed

    def _poll_all_milestones(self) -> None:
        dirty = False
        for task in self.graph.tasks:
            if task.status in ("running", "waiting_job"):
                if self._poll_milestones_for(task):
                    dirty = True
        if dirty:
            self._save_events()

    def _poll_waiting_jobs(self) -> None:
        woken: list[str] = []
        for task in self.graph.tasks:
            if task.status != "waiting_job" or not task.waiting_job_id:
                continue
            res = self._poll_job(task, task.waiting_job_id, task.waiting_spool)
            if not res.done:
                continue
            job_id = task.waiting_job_id
            spool = task.waiting_spool or self.default_spool
            watch_path = task.waiting_watch_path
            site_id = task.waiting_site_id
            resume_ctx: dict[str, Any] = {
                "job_id": job_id,
                "spool": spool,
                "rc": res.rc,
                "detail": res.detail,
                "fork_from": task.fork_from,
                "resume_hint": task.resume_hint,
            }
            if watch_path:
                resume_ctx["watch_path"] = watch_path
            if site_id:
                resume_ctx["site_id"] = site_id
            self._resume_contexts[task.id] = resume_ctx
            task.status = "pending"
            task.waiting_job_id = ""
            task.waiting_spool = ""
            task.waiting_watch_path = ""
            task.waiting_site_id = ""
            task.waiting_since = ""
            self._waiting_job_seen_at.pop(task.id, None)
            self._waiting_job_stall_checked.pop(task.id, None)
            self._waiting_job_next_probe_at.pop(task.id, None)
            self._resumed.add(task.id)
            woken.append(task.id)
            self._log(
                f"[wake] task {task.id} job {job_id} finished (rc={res.rc}); "
                f"re-queued with fork_from={task.fork_from!r}"
            )
            if task.notify_planner == "on_any":
                self._note(
                    f"task {task.id} ({task.kind}) async job {job_id} completed (rc={res.rc}); "
                    "resuming worker",
                    urgent=True,
                    kind="task_woken",
                    task_id=task.id,
                    attempt=task.attempts,
                )
        if woken:
            self._save_events()
            self._save_graph()

    def _poll_inbox_and_notes(self) -> None:
        dirty = False
        for text, urgent in take_feedback(
            self.workspace,
            settle_s=self.inbox_settle_s,
            now_immediate=self.inbox_now_immediate,
        ):
            self._note(text, urgent=urgent, kind="operator", report=True)
            dirty = True
        for note in self._stage_notes():
            urgent = note.startswith(URGENT_OPERATOR_PREFIX) or not note.startswith(OPERATOR_PREFIX)
            self._note(note, urgent=urgent, kind="operator", report=True)
            dirty = True
        if dirty:
            self._save_events()

    def _poll_approval_decisions(self) -> bool:
        decisions = drain_approval_decisions(self.workspace)
        if not decisions:
            return False
        by_id = self.graph.by_id()
        for dec in decisions:
            approval_id = str(dec.get("approval_id") or "").strip()
            granted = bool(dec.get("granted", False))
            note = str(dec.get("note") or "").strip()
            ctx = self._approval_contexts.pop(approval_id, {})
            task_id = str(ctx.get("task_id") or dec.get("task_id") or "").strip()
            task = by_id.get(task_id) if task_id else None
            if task is None and approval_id:
                task = next(
                    (t for t in self.graph.tasks if t.waiting_approval_id == approval_id),
                    None,
                )
            approved_paths = [
                str(p)
                for p in (
                    ctx.get("approval_required_paths") or dec.get("approval_required_paths") or ()
                )
                if str(p).strip()
            ]
            append_campaign_milestone(
                self.workspace,
                "APPROVAL_DECIDED",
                reason=note or ("granted" if granted else "rejected"),
                task_id=task.id if task is not None else task_id,
                approval_id=approval_id,
                extra={"granted": granted, "approved_paths": approved_paths},
            )
            if task is None:
                self._note(
                    f"approval {approval_id!r} {'granted' if granted else 'rejected'}"
                    + (f": {note}" if note else ""),
                    urgent=True,
                    kind="approval",
                    report=True,
                )
                continue

            task.waiting_approval_id = ""
            if granted:
                self._resume_contexts[task.id] = {
                    "approval_id": approval_id,
                    "approval_granted": True,
                    "approved_paths": approved_paths,
                    "approval_note": note,
                    "target_task_id": str(ctx.get("target_task_id") or task.ref or task.id),
                }
                task.status = "pending"
                self._resumed.add(task.id)
                self._log(
                    f"[approval] granted {approval_id!r} for task {task.id}; "
                    f"re-queued with approved_paths={approved_paths}"
                )
                if task.notify_planner == "on_any":
                    self._note(
                        f"approval {approval_id!r} granted for task {task.id} ({task.kind}); "
                        "replaying integration",
                        urgent=True,
                        kind="approval",
                        task_id=task.id,
                        attempt=task.attempts,
                    )
            else:
                task.status = "abandoned" if task.priority == "nice_to_have" else "failed"
                self._resume_contexts.pop(task.id, None)
                reason_tail = f": {note}" if note else ""
                self._log(f"[approval] rejected {approval_id!r} for task {task.id}{reason_tail}")
                self._note(
                    f"approval {approval_id!r} REJECTED for task {task.id} "
                    f"({task.kind}){reason_tail}; re-plan an alternative compliant approach",
                    urgent=True,
                    kind="approval",
                    task_id=task.id,
                    attempt=task.attempts,
                    report=True,
                )
                self.blackboard.record_task_artifact(
                    task.id,
                    kind=task.kind,
                    status=task.status,
                    summary=f"approval {approval_id} rejected{reason_tail}",
                )
        self._refresh_downstream_verify_snapshot()
        self._save_events()
        self._save_graph()
        return True

    def _tasks_blocked_by_approval(self) -> tuple[set[str], set[str]]:
        approval_ids = {t.id for t in self.graph.tasks if t.status == "waiting_approval"}
        if not approval_ids:
            return set(), set()
        blocked: set[str] = set(approval_ids)
        changed = True
        while changed:
            changed = False
            for task in self.graph.tasks:
                if task.id in blocked:
                    continue
                if task.status == "pending" and any(dep in blocked for dep in task.depends_on):
                    blocked.add(task.id)
                    changed = True
        return approval_ids, blocked

    def _all_unfinished_blocked_by_approval(self) -> tuple[bool, list[str]]:
        approval_ids, blocked = self._tasks_blocked_by_approval()
        if not approval_ids:
            return False, []
        unfinished = [
            t
            for t in self.graph.tasks
            if t.status in ("pending", "running", "waiting_job", "waiting_approval")
        ]
        if not unfinished:
            return False, []
        return all(t.id in blocked for t in unfinished), sorted(approval_ids)

    # ------------------------------------------------------------ task runner
    def _run_task_thread(
        self,
        task_snapshot: graph_mod.PerfTask,
        resume_context: dict[str, Any] | None,
    ) -> WorkerOutcome:
        if self._stop_event.is_set():
            return WorkerOutcome(
                decision="STOPPED",
                summary=f"skipped task {task_snapshot.id}: orchestrator force-stopped",
            )
        try:
            raw = self.s.run_task(task_snapshot, resume_context=resume_context)
        except Exception as exc:
            return WorkerOutcome(
                decision=f"raised {type(exc).__name__}",
                note=str(exc),
            )
        return WorkerOutcome.from_raw(raw)

    def _handle_task_outcome(self, task: graph_mod.PerfTask, outcome: WorkerOutcome) -> None:
        # Drain any milestones emitted just before the worker returned.
        self._poll_milestones_for(task)
        decision = outcome.decision
        note_text = outcome.summary or outcome.note

        # 1. WAITING_JOB: 0-token async suspension releasing agent slot.
        if decision in SUSPENDING_DECISIONS:
            job_id = outcome.job_id or str(outcome.payload.get("job_id") or "").strip()
            if not job_id:
                task.status = "failed"
                self._note(
                    f"task {task.id} ({task.kind}) returned WAITING_JOB without job_id",
                    urgent=True,
                    kind="task_failed",
                    task_id=task.id,
                    attempt=task.attempts,
                )
            else:
                prev_job_id = task.waiting_job_id
                task.status = "waiting_job"
                task.waiting_job_id = job_id
                task.waiting_spool = (
                    outcome.spool or str(outcome.payload.get("spool") or "").strip()
                )
                task.waiting_watch_path = str(outcome.payload.get("watch_path") or "").strip()
                task.waiting_site_id = str(outcome.payload.get("site_id") or "").strip()
                if prev_job_id != job_id or not task.waiting_since:
                    task.waiting_since = utc_now()
                    self._waiting_job_seen_at[task.id] = (job_id, time.time())
                    self._waiting_job_stall_checked.pop(task.id, None)
                    self._waiting_job_next_probe_at.pop(task.id, None)
                task.fork_from = (
                    outcome.fork_from or str(outcome.payload.get("fork_from") or "").strip()
                )
                task.resume_hint = (
                    outcome.resume_hint or str(outcome.payload.get("resume_hint") or "").strip()
                )
                self._resume_contexts.pop(task.id, None)
                self._log(
                    f"[suspend] task {task.id} yielded slot at 0 tokens waiting on job {job_id}"
                )
                if task.notify_planner == "on_any":
                    self._note(
                        f"task {task.id} ({task.kind}) suspended on async job {job_id}",
                        urgent=True,
                        kind="task_waiting",
                        task_id=task.id,
                        attempt=task.attempts,
                    )
            self._save_events()
            self._save_graph()
            self._on_task_finished(task, outcome)
            return

        # 1b. WAITING_APPROVAL: 0-token suspension waiting for external approval decision.
        if decision in APPROVAL_WAITING_DECISIONS:
            approval_id = (
                str(outcome.payload.get("approval_id") or "").strip()
                or f"{task.id}-a{task.attempts}"
            )
            task.status = "waiting_approval"
            task.waiting_approval_id = approval_id
            self._approval_contexts[approval_id] = {
                "task_id": task.id,
                "target_task_id": str(outcome.payload.get("target_task_id") or task.ref or task.id),
                "approval_required_paths": [
                    str(p)
                    for p in (outcome.payload.get("approval_required_paths") or ())
                    if str(p).strip()
                ],
                "payload": copy.deepcopy(outcome.payload),
            }
            self._resume_contexts.pop(task.id, None)
            self._log(
                f"[approval] task {task.id} suspended at 0 tokens awaiting approval {approval_id!r}"
            )
            self.blackboard.record_task_artifact(
                task.id,
                kind=task.kind,
                status="waiting_approval",
                summary=note_text,
                extra={"approval_id": approval_id},
            )
            self._refresh_downstream_verify_snapshot()
            self._save_events()
            self._save_graph()
            self._on_task_finished(task, outcome)
            return

        # Clear resume context once the resumed execution produced a non-waiting outcome.
        self._resume_contexts.pop(task.id, None)

        # 2. Environment block or EmptyResponse -> auto-requeue without deducting retry budget.
        if decision not in FINISHING_DECISIONS and _is_env_or_empty_response(outcome):
            env_count = self.env_requeues.get(task.id, 0)
            if env_count < self.environment_retries:
                self.env_requeues[task.id] = env_count + 1
                task.status = "pending"
                self._resumed.add(task.id)
                self._log(
                    f"[env-retry] task {task.id} hit transient/environment failure "
                    f"({decision}: {note_text}); auto-requeued without deducting attempts "
                    f"({env_count + 1}/{self.environment_retries})"
                )
                if task.notify_planner == "on_any":
                    self._note(
                        f"task {task.id} ({task.kind}) hit environment/EmptyResponse "
                        f"({decision}); auto-requeued without deducting attempt budget",
                        urgent=True,
                        kind="info",
                        task_id=task.id,
                        attempt=task.attempts,
                    )
                self._save_events()
                self._save_graph()
                self._on_task_finished(task, outcome)
                return
            unstarted = self.not_started_attempts.setdefault(task.id, [])
            if task.attempts not in unstarted:
                unstarted.append(task.attempts)

        # 2b. Repairable rebase conflict -> pass exact conflict files into resume_context & re-queue.
        if (
            decision == "REBASE_CONFLICT"
            and bool(outcome.payload.get("repairable"))
            and not bool(outcome.payload.get("conflict_retries_exhausted"))
        ):
            conflicts = [str(p) for p in outcome.payload.get("conflicts") or () if str(p).strip()]
            base_sha = str(outcome.payload.get("base") or "")
            target_id = str(outcome.payload.get("target_task_id") or task.id).strip() or task.id
            conflict_ctx: dict[str, Any] = {
                "rebase_conflict": True,
                "conflicts": conflicts,
                "base": base_sha,
                "detail": note_text,
            }
            by_id = self.graph.by_id()
            if task.kind == "verify_and_land" and target_id in by_id and target_id != task.id:
                self._resume_contexts[target_id] = conflict_ctx
                if target_id in task.depends_on:
                    by_id[target_id].status = "pending"
                    self._resumed.add(target_id)
                    task.status = "pending"
                    self._log(
                        f"[rebase-conflict] {task.id} conflicted on {conflicts}; "
                        f"re-queued {target_id} with conflict context"
                    )
                    if task.notify_planner == "on_any":
                        self._note(
                            f"task {task.id} ({task.kind}) hit repairable rebase conflict on "
                            f"{conflicts}; re-queued {target_id} to resolve",
                            urgent=True,
                            kind="info",
                            task_id=task.id,
                            attempt=task.attempts,
                        )
                    self._refresh_downstream_verify_snapshot()
                    self._save_events()
                    self._save_graph()
                    self._on_task_finished(task, outcome)
                    return
            else:
                self._resume_contexts[task.id] = conflict_ctx
                task.status = "pending"
                self._resumed.add(task.id)
                self._log(
                    f"[rebase-conflict] task {task.id} conflicted on {conflicts}; "
                    "re-queued with conflict context"
                )
                if task.notify_planner == "on_any":
                    self._note(
                        f"task {task.id} ({task.kind}) hit repairable rebase conflict on "
                        f"{conflicts}; re-queued to resolve",
                        urgent=True,
                        kind="info",
                        task_id=task.id,
                        attempt=task.attempts,
                    )
                self._refresh_downstream_verify_snapshot()
                self._save_events()
                self._save_graph()
                self._on_task_finished(task, outcome)
                return

        # 3. Ordinary infrastructure exception retry (up to infra_retries per attempt).
        run_key = f"{task.id}@{task.attempts}"
        infra_done = self.retries.get(run_key, 0)
        if (
            decision not in FINISHING_DECISIONS
            and _is_infra_failure(outcome)
            and not _is_env_or_empty_response(outcome)
            and infra_done < self.infra_retries
        ):
            self.retries[run_key] = infra_done + 1
            task.status = "pending"
            self._resumed.add(task.id)
            self._note(
                f"task {task.id} ({task.kind}) hit infrastructure error ({decision}: {note_text}); "
                f"re-queued (retry {infra_done + 1}/{self.infra_retries})",
                urgent=task.notify_planner == "on_any",
                kind="info",
                task_id=task.id,
                attempt=task.attempts,
            )
            self._save_events()
            self._save_graph()
            self._on_task_finished(task, outcome)
            return

        # 4. Terminal finishing outcome (CANDIDATE_READY / ANALYSIS_READY / OK / DONE).
        if decision in FINISHING_DECISIONS:
            task.status = "done"
            self.revisions_since_progress = 0
            quiet = task.notify_planner == "silent"
            urgent = (not quiet) and (
                decision in URGENT_DECISIONS or task.notify_planner in ("on_done", "on_any")
            )
            summary_tail = f": {note_text}" if note_text else ""
            self._note(
                f"task {task.id} ({task.kind}) completed with {decision}{summary_tail}",
                urgent=urgent,
                kind="task_done",
                task_id=task.id,
                attempt=task.attempts,
                report=bool(note_text),
                quiet=quiet,
            )
            self.blackboard.record_task_artifact(
                task.id,
                kind=task.kind,
                status="done",
                summary=note_text,
            )
        else:
            # 5. Non-finishing strategic or failure decision.
            if decision == "HYPOTHESIS_FALSIFIED":
                hyp_id = str(outcome.payload.get("hypothesis_id") or task.ref or task.id)
                evidence = outcome.payload.get("evidence")
                self.blackboard.append_falsified(
                    FalsifiedEntry(
                        hypothesis_id=hyp_id,
                        task_id=task.id,
                        summary=note_text or f"{task.id} falsified hypothesis",
                        evidence=evidence if isinstance(evidence, dict) else {"detail": evidence},
                    )
                )

            task.status = "abandoned" if task.priority == "nice_to_have" else "failed"
            blocks_work = task.priority != "nice_to_have" and any(
                task.id in other.depends_on and other.status == "pending"
                for other in self.graph.tasks
            )
            effective_decision = decision or "NO_DECISION"
            strategic_urgent = effective_decision in URGENT_DECISIONS
            urgent = strategic_urgent or blocks_work or task.notify_planner == "on_any"
            summary_tail = f": {note_text}" if note_text else ""
            self._note(
                f"task {task.id} ({task.kind}) ended {effective_decision} "
                f"(status={task.status}){summary_tail}",
                urgent=urgent,
                kind="task_failed",
                task_id=task.id,
                attempt=task.attempts,
                report=bool(note_text),
                quiet=False,
            )
            self.blackboard.record_task_artifact(
                task.id,
                kind=task.kind,
                status=task.status,
                summary=note_text,
            )

        current_owed = self.blackboard.provisional_owed_count()
        if current_owed < self._last_owed_count:
            self.revisions_since_progress = 0
        self._last_owed_count = current_owed

        self._refresh_downstream_verify_snapshot()
        self._save_events()
        self._save_graph()
        self._persist("checkpoint", self._checkpoint)
        self._on_task_finished(task, outcome)

    # --------------------------------------------------------------- planner
    def _wake_planner(self, pool: ThreadPoolExecutor, refusals: Sequence[str] = ()) -> None:
        self._turn_attempt = self._turn_attempt + 1 if refusals else 1
        self._turn_events = len(self.events)
        self._urgent = False
        self._first_event_at = None
        resources = self._resource_snapshot()
        for key, val in self.slot_budget().items():
            resources.setdefault(key, val)
        turn = PlannerTurn(
            events=list(self.events),
            graph=copy.deepcopy(self.graph),
            frontier=self.blackboard.load_frontier(),
            refusals=list(refusals),
            resources=resources,
            e2e_reconcile_owed=self.blackboard.provisional_owed_count(),
            max_parallel=self.max_parallel,
            free_gpus=self._last_free_gpus,
            worker_slots=self.worker_slots,
            planner_reserved=self.planner_reserved,
            executor_reserved=self.executor_reserved,
        )
        self._planner = pool.submit(self.s.plan, turn)

    def _consume_turn_events(self) -> None:
        del self.events[: self._turn_events]
        self._turn_events = 0
        self._urgent = any(ev.urgent for ev in self.events)
        self._first_event_at = time.monotonic() if self._loud() else None
        self._save_events()

    def _planner_returned(self, pool: ThreadPoolExecutor) -> str | None:
        assert self._planner is not None
        future, self._planner = self._planner, None
        try:
            answer = future.result()
        except Exception as exc:
            return self._planner_raised(exc)

        self._planner_failures = 0
        self._planner_env_failures = 0
        self._done_said = answer.decision == DONE
        self._escalated = answer.summary if answer.decision == ESCALATE else ""

        if answer.decision in (DONE, ESCALATE):
            self._consume_turn_events()
            if answer.decision == ESCALATE:
                self._log(f"[planner] escalated: {answer.summary}")
                self._save_events()
            return None

        if answer.decision != GRAPH_UPDATED:
            refusals = [
                f"unknown planner decision {answer.decision!r}; "
                f"expected one of ({GRAPH_UPDATED!r}, {ESCALATE!r}, {DONE!r})"
            ]
        elif answer.graph is None:
            refusals = [answer.problem or "GRAPH_UPDATED returned without a graph"]
        else:
            adopted, refusals = graph_mod.apply_revision(
                self.graph,
                answer.graph,
                answer.summary,
                not_started_attempts=self.not_started_attempts,
                max_attempts=self.max_attempts,
                max_gpus=self.max_gpus,
                denied_paths=self.denied_paths,
            )
            if not refusals:
                self._consume_turn_events()
                self.graph = adopted
                self._starvation_since = None
                self._refresh_downstream_verify_snapshot()
                self.revisions_since_progress += 1
                self._save_graph()
                self._save_events()
                self._persist("checkpoint", self._checkpoint)
                return None

        self._log("[planner] graph refused: " + "; ".join(refusals))
        if self._turn_attempt >= MAX_REFUSALS:
            return "planner-refused"
        self._wake_planner(pool, refusals)
        return None

    def _planner_raised(self, exc: Exception) -> str | None:
        what = f"{type(exc).__name__}: {exc}"
        if ENVIRONMENT_FAILURE_RE.search(what):
            self._planner_env_failures += 1
            wait_s = min(
                self.planner_retry_s * (2 ** (self._planner_env_failures - 1)),
                PLANNER_ENV_MAX_WAIT_S,
            )
            self._planner_retry_at = time.monotonic() + wait_s
            self._log(
                f"[planner] transient/environment error ({self._planner_env_failures} in a row, "
                f"not counted against planner failure cap): {what}"
            )
            self._save_events()
            return None

        self._planner_failures += 1
        self._log(
            f"[planner] turn raised ({self._planner_failures}/{MAX_PLANNER_FAILURES}): {what}"
        )
        if self._planner_failures >= MAX_PLANNER_FAILURES:
            return f"planner-failed: {what}"
        wait_s = self.planner_retry_s * (2 ** (self._planner_failures - 1))
        self._planner_retry_at = time.monotonic() + wait_s
        self._note(
            f"previous planner turn raised {what}; retrying with preserved events",
            urgent=True,
            kind="info",
        )
        self._save_events()
        return None

    # ------------------------------------------------------------ DONE checks
    def _done_veto_reasons(self) -> list[str]:
        reasons: list[str] = []
        open_required = [
            t.id
            for t in self.graph.tasks
            if t.priority == "required"
            and t.status in ("pending", "running", "waiting_job", "waiting_approval")
        ]
        if open_required:
            reasons.append(f"required task(s) still open: {', '.join(open_required)}")

        owed = self.blackboard.provisional_owed_count()
        if owed > 0:
            reasons.append(
                f"e2e_reconcile_owed={owed} > 0: reconcile provisional commits at L2 "
                "(milestone_reconcile) before ending the campaign"
            )

        final_res = self._final_check()
        if not final_res.passed:
            reasons.extend(final_res.reasons or ("final verification check did not pass",))
        return reasons

    # -------------------------------------------------------------- main loop
    def _has_waiting_jobs(self) -> bool:
        return any(t.status == "waiting_job" for t in self.graph.tasks)

    def _waiting_job_start_epoch(self, task: graph_mod.PerfTask, now_epoch: float) -> float:
        job_id = task.waiting_job_id
        cached = self._waiting_job_seen_at.get(task.id)
        if cached is not None and cached[0] == job_id:
            return cached[1]
        parsed = _parse_iso_epoch(task.waiting_since)
        if parsed is None:
            async_path = self.workspace / TASKS_DIRNAME / task.id / "async_job.json"
            if async_path.is_file():
                saved = read_json(async_path)
                if isinstance(saved, Mapping) and str(saved.get("job_id") or "") == job_id:
                    parsed = _parse_iso_epoch(str(saved.get("submitted_at") or ""))
        start_epoch = parsed if parsed is not None else now_epoch
        self._waiting_job_seen_at[task.id] = (job_id, start_epoch)
        return start_epoch

    def _has_queued_stall_incident(self, task_id: str, job_id: str) -> bool:
        with self._executor_lock:
            return any(
                inc.get("kind") == WAITING_JOB_STALL_CHECK_KIND
                and str(inc.get("task_id") or "") == task_id
                and str(inc.get("job_id") or "") == job_id
                for inc in self._pending_executor_incidents
            )

    def _check_waiting_job_stalls(self) -> None:
        """Detect stalled or queue-starved ``waiting_job`` tasks and wake Executor with cooldown."""
        if (
            self.waiting_job_stall_s <= 0
            or self._on_executor_incident is None
            or self._paused_state is not None
            or self._force_stopped
            or self._stop_logged
        ):
            return

        active_waiting = {
            t.id: t.waiting_job_id
            for t in self.graph.tasks
            if t.status == "waiting_job" and t.waiting_job_id
        }
        for tid in list(self._waiting_job_seen_at):
            if active_waiting.get(tid) != self._waiting_job_seen_at[tid][0]:
                self._waiting_job_seen_at.pop(tid, None)
        for tid in list(self._waiting_job_stall_checked):
            if active_waiting.get(tid) != self._waiting_job_stall_checked[tid][0]:
                self._waiting_job_stall_checked.pop(tid, None)
        for tid in list(self._waiting_job_next_probe_at):
            if active_waiting.get(tid) != self._waiting_job_next_probe_at[tid][0]:
                self._waiting_job_next_probe_at.pop(tid, None)

        if not active_waiting:
            return

        now_epoch = time.time()
        now_mono = time.monotonic()
        for task in self.graph.tasks:
            if task.status != "waiting_job" or not task.waiting_job_id:
                continue
            job_id = task.waiting_job_id
            start_epoch = self._waiting_job_start_epoch(task, now_epoch)
            waited_s = max(0.0, now_epoch - start_epoch)
            if waited_s < self.waiting_job_stall_s:
                continue

            prev_check = self._waiting_job_stall_checked.get(task.id)
            if (
                prev_check is not None
                and prev_check[0] == job_id
                and (now_mono - prev_check[1]) < self.waiting_job_stall_cooldown_s
            ):
                continue
            next_probe = self._waiting_job_next_probe_at.get(task.id)
            if next_probe is not None and next_probe[0] == job_id and now_mono < next_probe[1]:
                continue
            if self._has_queued_stall_incident(task.id, job_id):
                continue

            spool = task.waiting_spool or self.default_spool
            probe = self._probe_job_progress(task, job_id, spool)
            raw_idle = probe.get("idle_for_s")
            idle_for_s = (
                float(raw_idle)
                if isinstance(raw_idle, (int, float)) and not isinstance(raw_idle, bool)
                else None
            )
            if idle_for_s is not None and idle_for_s < self.waiting_job_stall_s:
                remaining_s = max(0.0, self.waiting_job_stall_s - idle_for_s)
                self._waiting_job_next_probe_at[task.id] = (
                    job_id,
                    now_mono + min(remaining_s, 300.0),
                )
                continue

            state = str(probe.get("state") or "unknown").strip()
            site_id = str(probe.get("site_id") or task.waiting_site_id or "").strip()
            watch_path = str(probe.get("watch_path") or task.waiting_watch_path or "").strip()
            out_dir = str(probe.get("out_dir") or "").strip()
            slurm_job_id = str(probe.get("slurm_job_id") or "").strip()
            request_path = str(probe.get("request_path") or "").strip()
            executor_job_path = str(probe.get("executor_job_path") or "").strip()
            log_path = str(probe.get("log_path") or "").strip()
            idle_label = f"{idle_for_s:.0f}s" if idle_for_s is not None else "no_activity"
            detail = (
                f"waiting_job {job_id} for task {task.id} has waited {waited_s:.0f}s "
                f"(threshold={self.waiting_job_stall_s:.0f}s, state={state}, idle={idle_label}, "
                f"site={site_id or 'unknown'}) with no completion marker or recent progress"
            )
            incident: dict[str, Any] = {
                "kind": WAITING_JOB_STALL_CHECK_KIND,
                "blame": "INFRA_FAULT",
                "recommended_action": "inspect_queue_lease_or_failover",
                "task_id": task.id,
                "job_id": job_id,
                "spool": spool,
                "watch_path": watch_path,
                "out_dir": out_dir,
                "site_id": site_id,
                "slurm_job_id": slurm_job_id,
                "request_path": request_path,
                "executor_job_path": executor_job_path,
                "log_path": log_path,
                "state": state,
                "waited_s": round(waited_s, 1),
                "idle_for_s": round(idle_for_s, 1) if idle_for_s is not None else None,
                "detail": detail,
            }
            if self.queue_executor_incident(incident):
                self._waiting_job_stall_checked[task.id] = (job_id, now_mono)
                self._log(
                    f"[waiting-stall] task {task.id} job {job_id} stalled "
                    f"(waited={waited_s:.0f}s, state={state}, idle={idle_label}, "
                    f"site={site_id or '-'}); queued {WAITING_JOB_STALL_CHECK_KIND} for Executor"
                )
                try:
                    append_campaign_milestone(
                        self.workspace,
                        WAITING_JOB_STALL_CHECK_KIND,
                        reason=detail,
                        task_id=task.id,
                        extra={
                            "job_id": job_id,
                            "site_id": site_id,
                            "state": state,
                            "waited_s": round(waited_s, 1),
                            "idle_for_s": round(idle_for_s, 1) if idle_for_s is not None else None,
                        },
                    )
                except OSError:
                    pass

    def _check_concurrency_starvation(self) -> None:
        """Detect sustained concurrency starvation and wake Planner with cooldown."""
        if self.starvation_wake_s <= 0:
            self._starvation_since = None
            return
        if self._paused_state is not None or self._force_stopped or self._stop_logged:
            self._starvation_since = None
            return

        ready_count = len(graph_mod.ready_tasks(self.graph))
        pending_count = sum(1 for t in self.graph.tasks if t.status == "pending")
        running_count = sum(1 for t in self.graph.tasks if t.status == "running")
        waiting_job_count = sum(1 for t in self.graph.tasks if t.status == "waiting_job")
        active_count = running_count + waiting_job_count

        if ready_count > 0 or active_count >= self.worker_slots or pending_count < 2:
            self._starvation_since = None
            return

        if self._planner is not None:
            self._starvation_since = None
            return

        now_mono = time.monotonic()
        if self._starvation_since is None:
            self._starvation_since = now_mono
            return

        starved_for_s = now_mono - self._starvation_since
        if starved_for_s < self.starvation_wake_s:
            return

        if (
            self._last_starvation_wake_at is not None
            and (now_mono - self._last_starvation_wake_at) < self.starvation_cooldown_s
        ):
            return

        if any(ev.kind == CONCURRENCY_STARVATION_KIND for ev in self.events):
            return

        top_blockers = graph_mod.compute_blocker_summary(self.graph)[:5]
        blockers_str = (
            ", ".join(
                f"{b['blocker_id']}({b['status']}, blocks={b['total_blocked']})"
                for b in top_blockers
            )
            or "none"
        )
        self._log(
            f"[starvation] waking planner: active={active_count}/{self.max_parallel}, "
            f"ready=0, pending={pending_count}, top_blockers={blockers_str} "
            f"(worker_slots={self.worker_slots}, planner_reserved={self.planner_reserved}, "
            f"executor_reserved={self.executor_reserved})"
        )
        self._note(
            f"concurrency starvation sustained for {starved_for_s:.1f}s: "
            f"active={active_count}/{self.max_parallel} (worker_slots={self.worker_slots}, "
            f"planner_reserved={self.planner_reserved}, executor_reserved={self.executor_reserved}), "
            f"ready=0, pending={pending_count}, top_blockers={blockers_str}. "
            "Review pending tasks for unnecessary hard depends_on edges or expand parallel "
            "branches.",
            urgent=True,
            kind=CONCURRENCY_STARVATION_KIND,
            report=True,
            payload={
                "active_count": active_count,
                "max_parallel": self.max_parallel,
                "worker_slots": self.worker_slots,
                "planner_reserved": self.planner_reserved,
                "executor_reserved": self.executor_reserved,
                "pending_count": pending_count,
                "top_blockers": top_blockers,
            },
        )
        self._last_starvation_wake_at = now_mono
        self._starvation_since = None
        self._save_events()

    def _in_flight_futures(self) -> list[Future[Any]]:
        futures: list[Future[Any]] = list(self._running.values())
        if self._planner is not None:
            futures.append(self._planner)
        if self._executor_future is not None:
            futures.append(self._executor_future)
        return futures

    def _wait_timeout(self) -> float:
        timeout = self.poll_s
        if self._paused_state is None:
            if (
                self._loud()
                and self._planner is None
                and not self._urgent
                and self._first_event_at is not None
            ):
                left = self._first_event_at + self.event_window_s - time.monotonic()
                timeout = min(timeout, max(left, 0.0))
            if self._planner is None and self._planner_retry_at > time.monotonic():
                left = self._planner_retry_at - time.monotonic()
                timeout = min(timeout, max(left, 0.0))
            if (
                self._planner is None
                and self.starvation_wake_s > 0
                and self._starvation_since is not None
            ):
                wake_at = self._starvation_since + self.starvation_wake_s
                if self._last_starvation_wake_at is not None:
                    wake_at = max(
                        wake_at,
                        self._last_starvation_wake_at + self.starvation_cooldown_s,
                    )
                left = wake_at - time.monotonic()
                timeout = min(timeout, max(left, 0.0))
            if (
                self._on_executor_incident is not None
                and self._executor_future is None
                and self._has_pending_executor_incidents()
            ):
                cd_left = self._executor_cooldown_remaining_s()
                timeout = min(timeout, max(cd_left, 0.0))
        if self.max_wall_hours is not None:
            wall_left_s = (self.max_wall_hours - self.current_wall_hours()) * 3600.0
            timeout = min(timeout, max(wall_left_s, 0.0))
        if self._on_heartbeat is not None and self.heartbeat_interval_s > 0:
            if self._last_heartbeat_at is None:
                timeout = 0.0
            else:
                hb_left = self._last_heartbeat_at + self.heartbeat_interval_s - time.monotonic()
                timeout = min(timeout, max(hb_left, 0.0))
        if (
            self._on_lease_tick is not None
            and self.lease_tick_interval_s > 0
            and (self._paused_state is None or self._has_in_flight_demand())
        ):
            if self._last_lease_tick_at is None:
                timeout = 0.0
            else:
                lt_left = self._last_lease_tick_at + self.lease_tick_interval_s - time.monotonic()
                timeout = min(timeout, max(lt_left, 0.0))
        return max(timeout, 0.0)

    def _wait_step(self) -> None:
        futures = self._in_flight_futures()
        timeout = self._wait_timeout()
        if futures:
            wait(futures, timeout=timeout, return_when=FIRST_COMPLETED)
        elif timeout > 0:
            time.sleep(timeout)
        self._maybe_heartbeat()

    def _record_finished(self) -> None:
        for tid, future in list(self._running.items()):
            task = self.graph.by_id().get(tid)
            if task is None or not future.done():
                continue
            try:
                outcome = future.result()
            except Exception as exc:
                outcome = WorkerOutcome(decision=f"raised {type(exc).__name__}", note=str(exc))
            try:
                self._handle_task_outcome(task, outcome)
            except Exception as exc:
                self._log(f"[loop] failed recording outcome for {tid}: {exc}")

    def run(self) -> str:
        """Drive the optimization campaign to a terminal verdict.

        Returns one of ``"done"``, ``"escalated"``, ``"stopped"``, ``"budget_exhausted"``,
        ``"planner-stalled"``, ``"planner-refused"``, or ``"planner-failed: ..."``.
        """
        task_pool = ThreadPoolExecutor(
            max_workers=max(1, self.max_parallel), thread_name_prefix="perfv2-task"
        )
        planner_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="perfv2-planner")
        executor_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="perfv2-executor")
            if self._on_executor_incident is not None
            else None
        )
        crashed = False
        try:
            verdict = self._drive(task_pool, planner_pool, executor_pool=executor_pool)
            self._maybe_heartbeat()
            return verdict
        except (Exception, KeyboardInterrupt):
            crashed = True
            self._stop_event.set()
            self._record_finished()
            raise
        finally:
            cancel_now = crashed or self._force_stopped
            if cancel_now:
                self._stop_event.set()
                if executor_pool is not None:
                    executor_pool.shutdown(wait=False, cancel_futures=True)
                planner_pool.shutdown(wait=False, cancel_futures=True)
                task_pool.shutdown(wait=False, cancel_futures=True)
            else:
                if executor_pool is not None:
                    executor_pool.shutdown(wait=True, cancel_futures=False)
                planner_pool.shutdown(wait=True, cancel_futures=False)
                task_pool.shutdown(wait=True, cancel_futures=False)

    def _drive(
        self,
        task_pool: ThreadPoolExecutor,
        planner_pool: ThreadPoolExecutor,
        *,
        executor_pool: ThreadPoolExecutor | None = None,
    ) -> str:
        self._running = {}
        self._task_started_at = {}
        self._executor_future = None
        self._last_executor_finished_at = None
        self._loop_started_mono = time.monotonic()
        self._wall_base_hours = self.wall_hours_used
        self._paused_state = None
        self._stop_logged = False
        self._force_stopped = False
        self._stop_event.clear()
        self._last_heartbeat_at = None
        self._last_lease_tick_at = None
        self._starvation_since = None
        self._last_starvation_wake_at = None
        self._last_free_gpus = None
        self._refresh_downstream_verify_snapshot()
        self._maybe_heartbeat(force=True)

        if self._budget_exhausted_reason() is not None:
            self.wall_hours_used = self.current_wall_hours()
            self._save_events()
            return "budget_exhausted"

        stop_req, stop_force, stop_reason = is_stop_requested(self.workspace)
        if stop_req:
            if stop_force:
                self._force_stopped = True
                self._stop_event.set()
            self.wall_hours_used = self.current_wall_hours()
            self._save_events()
            self._save_graph()
            append_campaign_milestone(
                self.workspace,
                "STOPPED",
                reason=stop_reason or ("forced stop" if stop_force else "graceful stop"),
                extra={"force": stop_force},
            )
            return "stopped"

        init_paused, _ = is_paused(self.workspace)
        if not self.graph.tasks and not init_paused:
            self._wake_planner(planner_pool)

        while True:
            self._maybe_heartbeat()
            # 1. Reap completed worker futures and account GPU-hours.
            for tid, future in list(self._running.items()):
                if not future.done():
                    continue
                del self._running[tid]
                started_info = self._task_started_at.pop(tid, None)
                task = self.graph.by_id().get(tid)
                if task is None:
                    continue
                try:
                    outcome = future.result()
                except Exception as exc:
                    outcome = WorkerOutcome(decision=f"raised {type(exc).__name__}", note=str(exc))
                if started_info is not None:
                    started_mono, task_gpus = started_info
                    reported_gh = outcome.payload.get("gpu_hours")
                    if isinstance(reported_gh, (int, float)) and not isinstance(reported_gh, bool):
                        self.gpu_hours_used += max(0.0, float(reported_gh))
                    elif task_gpus > 0:
                        elapsed_h = max(0.0, time.monotonic() - started_mono) / 3600.0
                        self.gpu_hours_used += elapsed_h * task_gpus
                self._handle_task_outcome(task, outcome)

            # 2. Poll async waiting jobs, mid-task milestones, approval decisions, and operator inbox.
            self._poll_waiting_jobs()
            self._poll_all_milestones()
            approvals_changed = self._poll_approval_decisions()
            self._poll_inbox_and_notes()
            if approvals_changed and self._paused_state == "waiting_approval":
                still_blocked, _ = self._all_unfinished_blocked_by_approval()
                if not still_blocked:
                    self._paused_state = None
                    self._log("[control] resumed from waiting_approval pause")
                    append_campaign_milestone(
                        self.workspace,
                        "RESUMED",
                        reason="approval_resolved",
                    )

            # 3. Reap planner and executor turns if finished.
            if self._executor_future is not None and self._executor_future.done():
                self._executor_returned()
            if self._planner is not None and self._planner.done():
                verdict = self._planner_returned(planner_pool)
                if verdict is not None:
                    return verdict

            if not self._flush_unwritten():
                self._wait_step()
                continue

            # 3a. Control-plane stop request (graceful drain or immediate --force).
            stop_req, stop_force, stop_reason = is_stop_requested(self.workspace)
            if stop_req:
                if not self._stop_logged:
                    self._stop_logged = True
                    mode_lbl = "force" if stop_force else "graceful"
                    self._log(
                        f"[control] stop requested ({mode_lbl}): "
                        f"{stop_reason or 'operator requested stop'}"
                    )
                if stop_force or (
                    not self._running and self._planner is None and self._executor_future is None
                ):
                    if stop_force:
                        self._force_stopped = True
                        self._stop_event.set()
                        for future in list(self._running.values()):
                            future.cancel()
                        if self._planner is not None:
                            self._planner.cancel()
                        if self._executor_future is not None:
                            self._executor_future.cancel()
                        by_id_stop = self.graph.by_id()
                        for running_tid in list(self._running):
                            running_task = by_id_stop.get(running_tid)
                            if running_task is not None and running_task.status == "running":
                                running_task.status = "pending"
                    self.wall_hours_used = self.current_wall_hours()
                    self._save_events()
                    self._save_graph()
                    append_campaign_milestone(
                        self.workspace,
                        "STOPPED",
                        reason=stop_reason or ("forced stop" if stop_force else "graceful stop"),
                        extra={"force": stop_force},
                    )
                    return "stopped"
                self._wait_step()
                continue

            # 3b. Hard budget stop-loss (only active when max_gpu_hours or max_wall_hours is set).
            budget_reason = self._budget_exhausted_reason()
            if budget_reason is not None:
                if not self._budget_stop_logged:
                    self._budget_stop_logged = True
                    self._log(
                        f"[budget] {budget_reason}; stopping new dispatches and draining active work"
                    )
                if not self._running and self._planner is None and self._executor_future is None:
                    self.wall_hours_used = self.current_wall_hours()
                    self._save_events()
                    self._save_graph()
                    return "budget_exhausted"
                self._wait_step()
                continue

            # 3c. Control-plane manual pause (never kill in-flight work; 0-token sleep).
            manual_paused, manual_pause_reason = is_paused(self.workspace)
            if manual_paused:
                self._starvation_since = None
                if self._paused_state != "manual":
                    self._paused_state = "manual"
                    reason_text = manual_pause_reason or "manual pause"
                    self._log(f"[control] paused new dispatches: {reason_text}")
                    append_campaign_milestone(
                        self.workspace,
                        "PAUSED",
                        reason=reason_text,
                        extra={"source": "control.pause"},
                    )
                if self._has_in_flight_demand():
                    self._maybe_lease_tick()
                self._wait_step()
                continue
            if self._paused_state == "manual":
                self._paused_state = None
                self._log("[control] resumed from manual pause")
                append_campaign_milestone(
                    self.workspace,
                    "RESUMED",
                    reason="manual_resume",
                )

            # 4. Schedule ready tasks (reserving 1 Planner slot + optional 1 Executor slot).
            by_id = self.graph.by_id()
            reported_free_gpus = max(0, int(self.s.free_gpus()))
            allocated_gpus = sum(
                max(0, int(by_id[tid].gpus)) for tid in self._running if tid in by_id
            )
            free_gpus = max(0, reported_free_gpus - allocated_gpus)

            worker_cap = self.worker_slots
            active_agent_workers = sum(
                1
                for tid in self._running
                if (tid in by_id and by_id[tid].kind not in graph_mod.PYTHON_ONLY_KINDS)
            )
            slots_free = max(worker_cap - active_agent_workers, 0)

            self._resumed &= {t.id for t in self.graph.tasks if t.status == "pending"}
            ready_now = graph_mod.ready_tasks(self.graph)
            now_mono = time.monotonic()
            ready_ids = {t.id for t in ready_now}
            self._ready_since = {tid: self._ready_since.get(tid, now_mono) for tid in ready_ids}

            chosen = graph_mod.next_to_start(
                self.graph,
                free_gpus,
                resumed=self._resumed,
                waited={tid: (now_mono - since) / 60.0 for tid, since in self._ready_since.items()},
            )
            python_chosen = [t for t in chosen if t.kind in graph_mod.PYTHON_ONLY_KINDS]
            agent_chosen = [t for t in chosen if t.kind not in graph_mod.PYTHON_ONLY_KINDS][
                :slots_free
            ]
            started = python_chosen + agent_chosen

            for task in started:
                task.status = "running"
                self._resumed.discard(task.id)
                self._task_started_at[task.id] = (time.monotonic(), max(0, int(task.gpus)))
                resume_ctx = (
                    copy.deepcopy(self._resume_contexts[task.id])
                    if task.id in self._resume_contexts
                    else None
                )
                task_copy = copy.deepcopy(task)
                self._running[task.id] = task_pool.submit(
                    self._run_task_thread, task_copy, resume_ctx
                )
            self._last_free_gpus = free_gpus
            if started:
                self._starvation_since = None
                self._refresh_downstream_verify_snapshot()
                self._save_graph()

            # 5a. Periodic background lease supervision & event-driven reserved Executor slot.
            waiting_jobs = self._has_waiting_jobs()
            idle_closing = (
                not self._running
                and not waiting_jobs
                and self._planner is None
                and self._executor_future is None
                and self._done_said
            )
            if not idle_closing:
                self._maybe_lease_tick()
                self._check_waiting_job_stalls()
                self._maybe_dispatch_executor(executor_pool)

            # 5. Evaluate completion / natural approval PAUSED / DONE veto / planner wakeup.
            spent = (
                not self._running
                and not waiting_jobs
                and self._planner is None
                and self._executor_future is None
            )
            approval_blocked, waiting_approval_ids = self._all_unfinished_blocked_by_approval()
            has_actionable_wake = self._operator_waiting() or any(
                ev.urgent and ev.kind == "task_failed" for ev in self.events
            )
            if spent and approval_blocked and not has_actionable_wake:
                self._starvation_since = None
                if self._paused_state != "waiting_approval":
                    self._paused_state = "waiting_approval"
                    self._log(
                        "[control] naturally paused (reason=waiting_approval) at 0 tokens; "
                        f"awaiting approval on: {', '.join(waiting_approval_ids)}"
                    )
                    append_campaign_milestone(
                        self.workspace,
                        "PAUSED",
                        reason="waiting_approval",
                        extra={
                            "source": "waiting_approval",
                            "waiting_tasks": waiting_approval_ids,
                        },
                    )
                self._wait_step()
                continue
            if self._paused_state == "waiting_approval":
                self._paused_state = None
                if not approval_blocked:
                    self._log("[control] resumed from waiting_approval pause")
                    append_campaign_milestone(
                        self.workspace,
                        "RESUMED",
                        reason="approval_resolved",
                    )

            # 5b. Concurrency starvation check (lightweight scan with cooldown).
            self._check_concurrency_starvation()

            if spent:
                if self._done_said:
                    veto_reasons = self._done_veto_reasons()
                    if not veto_reasons and not self._operator_waiting():
                        return "done"
                    if veto_reasons:
                        self.revisions_since_progress += 1
                        self._note(
                            "planner said DONE, but campaign cannot close:\n"
                            + "\n".join(f"- {r}" for r in veto_reasons),
                            urgent=True,
                            kind="policy",
                        )
                        self._save_events()
                    self._done_said = False

                blocked_ready = graph_mod.ready_tasks(self.graph)
                if blocked_ready and not self._escalated:
                    desc = ", ".join(f"{t.id} ({t.gpus} GPUs)" for t in blocked_ready)
                    self._note(
                        f"ready tasks cannot start on {free_gpus} free GPU(s): {desc}",
                        urgent=True,
                        kind="info",
                    )
                    self.revisions_since_progress += 1
                    self._save_events()

            if self._planner is None:
                if self._escalated and spent and not self._loud():
                    return "escalated"
                if self._loud() and self._first_event_at is None:
                    self._first_event_at = time.monotonic()

                retry_due = time.monotonic() >= self._planner_retry_at
                if retry_due and (spent or self._events_due()):
                    if spent and graph_mod.stalled(
                        self.revisions_since_progress, self.revision_cap
                    ):
                        return "planner-stalled"
                    self._wake_planner(planner_pool)

            self._wait_step()


__all__ = [
    "APPROVALS_DECISIONS_DIRNAME",
    "APPROVALS_DIRNAME",
    "APPROVALS_PENDING_DIRNAME",
    "APPROVALS_RESOLVED_DIRNAME",
    "APPROVALS_TAKEN_DIRNAME",
    "APPROVAL_WAITING_DECISIONS",
    "CONCURRENCY_STARVATION_KIND",
    "CallbackPerfServices",
    "DEFAULT_ENVIRONMENT_RETRIES",
    "DEFAULT_EVENT_WINDOW_S",
    "DEFAULT_EXECUTOR_COOLDOWN_S",
    "DEFAULT_HEARTBEAT_INTERVAL_S",
    "DEFAULT_INFRA_RETRIES",
    "DEFAULT_LEASE_TICK_INTERVAL_S",
    "DEFAULT_MAX_PARALLEL_TASKS",
    "DEFAULT_POLL_S",
    "DEFAULT_REVISION_CAP",
    "DEFAULT_STARVATION_COOLDOWN_S",
    "DEFAULT_STARVATION_WAKE_S",
    "DEFAULT_WAITING_JOB_STALL_COOLDOWN_S",
    "DEFAULT_WAITING_JOB_STALL_S",
    "DISPATCH_DIRNAME",
    "DONE",
    "ENVIRONMENT_FAILURE_RE",
    "ESCALATE",
    "EVENTS_FILENAME",
    "FINISHING_DECISIONS",
    "FinalCheckResult",
    "GRAPH_UPDATED",
    "INBOX_DIRNAME",
    "INBOX_MAX_CHARS",
    "INBOX_NOW_SUFFIX",
    "INBOX_TAKEN_DIRNAME",
    "JobPollResult",
    "MAX_PLANNER_FAILURES",
    "MAX_REFUSALS",
    "MILESTONES_FILENAME",
    "OPERATOR_PREFIX",
    "PAUSE_CONTROL_FILENAME",
    "PerfEvent",
    "PerfGraphOrchestrator",
    "PerfServices",
    "PlannerAnswer",
    "PlannerTurn",
    "STOP_CONTROL_FILENAME",
    "SUSPENDING_DECISIONS",
    "TASKS_DIRNAME",
    "URGENT_DECISIONS",
    "URGENT_OPERATOR_PREFIX",
    "WAITING_JOB_STALL_CHECK_KIND",
    "WorkerOutcome",
    "append_campaign_milestone",
    "drain_approval_decisions",
    "is_paused",
    "is_stop_requested",
    "list_pending_approvals",
    "post_feedback",
    "record_approval_decision",
    "request_pause",
    "request_resume",
    "request_stop",
    "take_feedback",
    "write_pending_approval",
]
