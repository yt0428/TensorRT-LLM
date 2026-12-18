# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Backend-agnostic turn executor, decision-file protocol, and priority slots.

This module owns four core runtime mechanisms for ``perf_optimize_v2`` without
any top-level dependency on ``claude_code``, ``claude_agent_sdk``, or
``openai_codex``:

1. **4-level priority slot gating** (:class:`Priority`, :class:`AgentGate`):
   ``PLANNER=0`` (exclusive reserved slot) > ``CRITICAL=1`` > ``REQUIRED=2`` >
   ``SIDE=3``.
2. **Single-source decision-file protocol** (:func:`mark_decision_dispatch`,
   :func:`read_and_validate_decision`, :func:`adopt_answered`): atomic
   ``O_CREAT | O_EXCL`` ``.dispatched`` claim markers, same-filesystem ``mtime``
   anti-stale checks, strict validation via :mod:`.decisions`, and crash-restart
   adoption without re-running completed turns.
3. **Full read-only task turn archives** (:class:`TurnArchive`): atomic disk
   records under ``<workspace>/tasks/<task_id>/turns/<turn_id>/`` registered in
   ``blackboard/index.yaml`` for Layer-1 cross-agent pull inspection.
4. **Multi-backend turn execution** (:class:`InProcessTurnExecutor`): lazily
   instantiates ``devin``, ``claude-code``, or ``codex`` via
   ``agent_flow.backends.create_backend`` (or accepts an injected fake
   ``Backend``), handles timeouts, and gracefully degrades ``fork_from`` when a
   backend does not support ``session/fork``.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import enum
import itertools
import json
import os
import re
import socket
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import yaml

from ..run.blackboard import (
    BlackboardStore,
    read_json,
    utc_now,
    write_json_atomic,
    write_text_atomic,
)
from .decisions import DecisionValidationError, validate_decision_payload

#: Default turn timeout in seconds when neither caller nor role overrides it.
DEFAULT_TURN_TIMEOUT_S = 2 * 3600.0

#: Per-role default turn timeouts (seconds) for ``perf_optimize_v2``.
DEFAULT_ROLE_TURN_TIMEOUTS: dict[str, float] = {
    "planner": 15 * 60.0,
    "analyst": 60 * 60.0,
    "optimizer": 4 * 3600.0,
    "challenger": 30 * 60.0,
    "executor": 10 * 60.0,
}

TASKS_DIRNAME = "tasks"
TURNS_DIRNAME = "turns"
DECISIONS_SUBDIR = "decisions"
DISPATCH_SUFFIX = ".dispatched"
CONSUMED_SUFFIX = ".consumed"
ACTIVITY_ENTRY_LIMIT = 4000

_SIDE_POLL_S = 0.5
SIDE_MAX_WAIT_S = 20 * 60.0
_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9_.-]+")


class TurnExecutionError(RuntimeError):
    """Raised when a turn cannot be started or ends with a backend error."""


class TurnTimeout(TurnExecutionError):
    """Raised when a turn exceeds its configured deadline."""


# ---------------------------------------------------------------- priority gate


class Priority(enum.IntEnum):
    """Turn claim on an :class:`AgentGate` slot; lower value goes first."""

    PLANNER = 0
    CRITICAL = 1
    REQUIRED = 2
    SIDE = 3


_thread_priority = threading.local()


@contextlib.contextmanager
def turn_priority(priority: Priority) -> Iterator[None]:
    """Run turns started in this thread inside the block at ``priority``."""
    previous = getattr(_thread_priority, "priority", None)
    _thread_priority.priority = priority
    try:
        yield
    finally:
        _thread_priority.priority = previous


def current_priority() -> Priority:
    """Return this thread's active :class:`Priority` (default ``REQUIRED``)."""
    priority = getattr(_thread_priority, "priority", None)
    return Priority.REQUIRED if priority is None else priority


def run_at(priority: Priority, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke ``fn(*args, **kwargs)`` with this thread's turn priority set."""
    with turn_priority(priority):
        return fn(*args, **kwargs)


class AgentGate:
    """Bounded concurrency gate enforcing 4-level priority and a reserved planner slot.

    When ``capacity >= 2``, one slot is exclusively reserved for
    :attr:`Priority.PLANNER` so worker saturation can never starve the planner.
    """

    def __init__(
        self,
        capacity: int,
        *,
        side_limit: Callable[[], int] | None = None,
        side_max_wait_s: float = SIDE_MAX_WAIT_S,
        side_poll_s: float = _SIDE_POLL_S,
    ) -> None:
        self.capacity = max(1, int(capacity))
        self.reserve = min(1, self.capacity - 1)
        self.side_limit = side_limit
        self.side_max_wait_s = max(0.0, float(side_max_wait_s))
        self.side_poll_s = max(0.01, float(side_poll_s))
        self._active: dict[Priority, int] = {p: 0 for p in Priority}
        self._waiting: dict[Priority, int] = {p: 0 for p in Priority}
        self._cond = threading.Condition()

    @property
    def task_slots(self) -> int:
        """Maximum concurrent non-planner turns."""
        return self.capacity - self.reserve

    def active_counts(self) -> dict[Priority, int]:
        """Snapshot of currently active slots per :class:`Priority`."""
        with self._cond:
            return dict(self._active)

    def waiting_counts(self) -> dict[Priority, int]:
        """Snapshot of currently waiting callers per :class:`Priority`."""
        with self._cond:
            return dict(self._waiting)

    def _admissible(self, priority: Priority, waited_s: float = 0.0) -> bool:
        active_total = sum(self._active.values())
        if priority == Priority.PLANNER:
            return active_total < self.capacity
        planner_active = self._active[Priority.PLANNER]
        if active_total - min(planner_active, self.reserve) >= self.task_slots:
            return False
        if any(self._waiting[higher] > 0 for higher in Priority if higher < priority):
            return False
        if (
            priority == Priority.SIDE
            and self.side_limit is not None
            and waited_s < self.side_max_wait_s
        ):
            return self._active[Priority.SIDE] < max(0, int(self.side_limit()))
        return True

    @contextlib.contextmanager
    def slot(self, priority: Priority | None = None) -> Iterator[None]:
        """Acquire one turn slot at ``priority`` (or thread-local priority)."""
        effective = current_priority() if priority is None else priority
        poll = self.side_poll_s if effective == Priority.SIDE else None
        since = time.monotonic()
        with self._cond:
            self._waiting[effective] += 1
            try:
                while not self._admissible(effective, time.monotonic() - since):
                    self._cond.wait(timeout=poll)
            finally:
                self._waiting[effective] -= 1
            self._active[effective] += 1
            self._cond.notify_all()
        try:
            yield
        finally:
            with self._cond:
                self._active[effective] -= 1
                self._cond.notify_all()


# ------------------------------------------------------- decision-file protocol


def _safe_token(raw: str, fallback: str = "task") -> str:
    cleaned = _SAFE_TOKEN_RE.sub("_", str(raw or "").strip()).strip("_.")
    return cleaned or fallback


def decision_dispatch_path(decision_path: str | Path) -> Path:
    """Return the sibling ``.dispatched`` claim marker path on the same filesystem."""
    target = Path(decision_path)
    return target.with_name(f".{target.name}{DISPATCH_SUFFIX}")


def decision_consumed_path(decision_path: str | Path) -> Path:
    """Return the sibling ``.consumed`` marker path beside ``decision_path``."""
    target = Path(decision_path)
    return target.with_name(f".{target.name}{CONSUMED_SUFFIX}")


def mark_decision_dispatch(
    decision_path: str | Path,
    identity: Mapping[str, Any],
) -> Path:
    """Atomically stamp a ``.dispatched`` marker via ``O_CREAT | O_EXCL``.

    Records ``{task_id, attempt, role, turn_id}`` (and any extra fields supplied
    in ``identity``) on the same filesystem as ``decision_path``. Raises
    :class:`FileExistsError` if ``decision_path`` was already claimed.
    """
    dec = Path(decision_path)
    dispatch = decision_dispatch_path(dec)
    dispatch.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "task_id": str(identity.get("task_id", "")),
        "attempt": int(identity.get("attempt", 1) or 1),
        "role": str(identity.get("role", "")),
        "turn_id": str(identity.get("turn_id", "")),
        **{
            str(k): v
            for k, v in identity.items()
            if k not in ("task_id", "attempt", "role", "turn_id")
        },
        "decision_file": str(dec),
        "dispatched_at": utc_now(),
        "pid": os.getpid(),
        "host": socket.gethostname(),
    }
    payload = json.dumps(record, indent=2, sort_keys=True) + "\n"
    fd = os.open(dispatch, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
    except BaseException:
        dispatch.unlink(missing_ok=True)
        raise
    return dispatch


def allocate_decision_path(
    workspace: str | Path,
    task_id: str,
    role: str,
    *,
    attempt: int = 1,
    turn_id: str = "",
) -> tuple[Path, Path]:
    """Reserve a fresh unclaimed decision YAML path and its ``.dispatched`` marker."""
    decisions_dir = (
        Path(workspace) / TASKS_DIRNAME / _safe_token(task_id) / DECISIONS_SUBDIR
    ).resolve()
    decisions_dir.mkdir(parents=True, exist_ok=True)
    safe_role = _safe_token(role, "role")
    seq = 1
    while True:
        candidate = decisions_dir / f"{safe_role}-a{int(attempt)}-{seq:03d}.yaml"
        if not candidate.exists():
            try:
                dispatch = mark_decision_dispatch(
                    candidate,
                    {
                        "task_id": task_id,
                        "attempt": int(attempt),
                        "role": role,
                        "turn_id": turn_id,
                    },
                )
            except FileExistsError:
                pass
            else:
                return candidate, dispatch
        seq += 1


def read_dispatch_identity(dispatch_path: str | Path) -> dict[str, Any] | None:
    """Read the JSON identity payload stored in a ``.dispatched`` file."""
    return read_json(Path(dispatch_path))


def _predates_dispatch(decision_path: Path, dispatch_path: Path) -> bool:
    """Return True if ``decision_path`` has an older filesystem mtime than ``dispatch_path``."""
    if not decision_path.is_file() or not dispatch_path.is_file():
        return False
    return decision_path.stat().st_mtime_ns < dispatch_path.stat().st_mtime_ns


def read_and_validate_decision(
    role: str,
    decision_path: str | Path,
    dispatch_path: str | Path | None = None,
    *,
    strict: bool = True,
) -> dict[str, Any] | None:
    """Read and strictly validate a decision YAML written after ``dispatch_path``.

    Returns ``None`` when ``decision_path`` is missing or predates
    ``dispatch_path`` (same-filesystem ``mtime`` anti-stale protection). When
    ``strict=True`` (default), malformed YAML or schema violations raise
    :class:`DecisionValidationError`; when ``strict=False`` they return ``None``.
    """
    dec = Path(decision_path)
    disp = Path(dispatch_path) if dispatch_path is not None else decision_dispatch_path(dec)
    if not dec.is_file() or _predates_dispatch(dec, disp):
        return None
    try:
        raw = yaml.safe_load(dec.read_text(encoding="utf-8"))
        return validate_decision_payload(role, raw)
    except (OSError, yaml.YAMLError, DecisionValidationError) as exc:
        if strict:
            if isinstance(exc, DecisionValidationError):
                raise
            raise DecisionValidationError(
                f"failed to parse decision YAML at '{dec}': {exc}"
            ) from exc
        return None


def mark_decision_consumed(decision_path: str | Path) -> Path:
    """Stamp ``.consumed`` beside ``decision_path`` so later restarts skip adoption."""
    marker = decision_consumed_path(decision_path)
    write_json_atomic(
        marker,
        {
            "decision_file": str(decision_path),
            "consumed_at": utc_now(),
            "pid": os.getpid(),
            "host": socket.gethostname(),
        },
    )
    return marker


def is_decision_consumed(decision_path: str | Path) -> bool:
    """Return True when ``decision_path`` has already been marked consumed."""
    return decision_consumed_path(decision_path).is_file()


@dataclass(frozen=True)
class AdoptedDecision:
    """Valid decision recovered on crash restart without re-running the turn."""

    role: str
    decision: str
    summary: str
    payload: dict[str, Any]
    identity: dict[str, Any]
    decision_path: Path
    dispatch_path: Path
    turn_id: str = ""


def adopt_answered(
    role: str,
    decision_path: str | Path,
    dispatch_path: str | Path | None = None,
    *,
    expected_identity: Mapping[str, Any] | None = None,
) -> AdoptedDecision | None:
    """Adopt an unconsumed valid decision written for an earlier dispatched turn.

    Returns :class:`AdoptedDecision` if ``dispatch_path`` exists, has not been
    consumed, matches ``expected_identity`` (when given), and ``decision_path``
    holds a valid post-dispatch decision for ``role``; otherwise ``None``.
    """
    dec = Path(decision_path)
    disp = Path(dispatch_path) if dispatch_path is not None else decision_dispatch_path(dec)
    if not disp.is_file() or is_decision_consumed(dec):
        return None
    identity = read_dispatch_identity(disp)
    if identity is None:
        return None
    if expected_identity is not None:
        for key, expected_val in expected_identity.items():
            if identity.get(key) != expected_val:
                return None
    payload = read_and_validate_decision(role, dec, disp, strict=False)
    if payload is None:
        return None
    return AdoptedDecision(
        role=role,
        decision=str(payload["decision"]),
        summary=str(payload["summary"]),
        payload=payload,
        identity=identity,
        decision_path=dec,
        dispatch_path=disp,
        turn_id=str(identity.get("turn_id", "")),
    )


def find_adoptable_decision(
    workspace: str | Path,
    task_id: str,
    role: str,
    *,
    attempt: int = 1,
) -> AdoptedDecision | None:
    """Scan ``<workspace>/tasks/<task_id>/decisions/`` newest-first for an adoptable turn."""
    decisions_dir = Path(workspace) / TASKS_DIRNAME / _safe_token(task_id) / DECISIONS_SUBDIR
    if not decisions_dir.is_dir():
        return None
    safe_role = _safe_token(role, "role")
    prefix = f"{safe_role}-a{int(attempt)}-"
    candidates = sorted(
        (p for p in decisions_dir.glob(f"{prefix}*.yaml") if p.is_file()),
        reverse=True,
    )
    expected = {"task_id": task_id, "attempt": int(attempt), "role": role}
    for dec in candidates:
        adopted = adopt_answered(role, dec, expected_identity=expected)
        if adopted is not None:
            return adopted
    return None


def decision_file_instruction(path: str | Path) -> str:
    """Footer block telling the agent the exact decision YAML path to write."""
    return (
        "---\n\n"
        "**Write your decision YAML to exactly this path before ending your turn:**\n\n"
        f"`{path}`\n\n"
        "The control plane reads this file and ignores prose-only answers.\n"
    )


# --------------------------------------------------------- turn archive & index


@dataclass(frozen=True)
class TurnRequest:
    """Complete input specification for one agent turn."""

    role: str
    task_id: str
    what: str
    prompt: str
    system_prompt: str = ""
    backend: str = "devin"
    model: str = ""
    reasoning_effort: str | None = None
    extra_mcp_servers: dict[str, Any] | None = None
    cwd: Path | None = None
    decision_file: str | Path | None = None
    dispatch_file: str | Path | None = None
    fork_from: str | None = None
    #: Prompt sent instead of ``prompt`` if ``fork_from`` degrades to a fresh session.
    fallback_prompt: str | None = None
    allow_fork_fallback: bool = True
    attempt: int = 1
    task_kind: str = ""
    priority: Priority | None = None
    timeout_s: float | None = None
    tools: list[Any] | None = None
    hooks: dict[str, Any] | None = None
    disallowed_tools: list[str] | None = None
    writable_roots: tuple[str, ...] = ()
    disabled_skills: tuple[str, ...] = ()
    plugins: bool = True
    register_in_index: bool = True


@dataclass(frozen=True)
class TurnOutcome:
    """Structured result of executing one agent turn."""

    role: str
    task_id: str
    turn_id: str
    text: str
    status: str = "answered"
    session_id: str | None = None
    fork_from: str | None = None
    fork_degraded: bool = False
    usage: dict[str, Any] | None = None
    turn_dir: Path | None = None
    decision_file: Path | None = None
    decision_payload: dict[str, Any] | None = None
    error: str = ""
    elapsed_s: float = 0.0


def _now_hms() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S")


def _describe_event(event: Any) -> str:
    name = getattr(event, "name", None)
    payload = getattr(event, "input", None)
    if isinstance(name, str) and payload is not None:
        return f"{name} {json.dumps(payload, ensure_ascii=False, default=str)}"
    text = getattr(event, "text", None)
    if isinstance(text, str):
        return text
    if dataclasses.is_dataclass(event) and not isinstance(event, type):
        return json.dumps(dataclasses.asdict(event), ensure_ascii=False, default=str)
    return str(event)


def _event_kind(event: Any) -> str:
    cls_name = type(event).__name__
    mapping = {
        "SessionInitEvent": "session",
        "ThinkingEvent": "thinking",
        "AgentTextEvent": "text",
        "ToolCallEvent": "tool",
        "ServerToolCallEvent": "server_tool",
        "RateLimitWarningEvent": "rate_limit",
        "CompactBoundaryEvent": "compact",
        "ResultEvent": "result",
    }
    return mapping.get(cls_name, cls_name.lower())


def _usage_to_dict(usage: Any) -> dict[str, Any] | None:
    if usage is None:
        return None
    if isinstance(usage, Mapping):
        return dict(usage)
    if dataclasses.is_dataclass(usage) and not isinstance(usage, type):
        return {k: v for k, v in dataclasses.asdict(usage).items() if v is not None}
    return None


class TurnArchive:
    """Disk archive for one turn under ``<workspace>/tasks/<task_id>/turns/<turn_id>/``.

    Writes ``request.json``, ``system.md``, ``prompt.md``, ``activity.log``,
    ``result.md``, and ``outcome.json`` atomically (append-only for
    ``activity.log``). Filesystem errors during archival never abort the turn.
    """

    def __init__(self, turn_dir: Path, turn_id: str) -> None:
        self.turn_dir = Path(turn_dir).resolve()
        self.turn_id = turn_id
        self.request_file = self.turn_dir / "request.json"
        self.system_file = self.turn_dir / "system.md"
        self.prompt_file = self.turn_dir / "prompt.md"
        self.activity_file = self.turn_dir / "activity.log"
        self.result_file = self.turn_dir / "result.md"
        self.outcome_file = self.turn_dir / "outcome.json"
        self.started_at = time.time()
        self._lock = threading.Lock()
        self.sessions: list[dict[str, Any]] = []

    def begin(self, request: TurnRequest, timeout_s: float) -> None:
        """Persist request metadata, prompts, and initialize ``activity.log``."""
        try:
            self.turn_dir.mkdir(parents=True, exist_ok=True)
            write_text_atomic(self.system_file, request.system_prompt)
            write_text_atomic(self.prompt_file, request.prompt)
            self.activity_file.touch()
            write_json_atomic(
                self.request_file,
                {
                    "turn_id": self.turn_id,
                    "task_id": request.task_id,
                    "task_kind": request.task_kind,
                    "attempt": request.attempt,
                    "role": request.role,
                    "what": request.what,
                    "backend": request.backend,
                    "model": request.model,
                    "reasoning_effort": request.reasoning_effort,
                    "fork_from": request.fork_from,
                    "cwd": str(request.cwd) if request.cwd is not None else None,
                    "decision_file": (
                        str(request.decision_file) if request.decision_file is not None else None
                    ),
                    "dispatch_file": (
                        str(request.dispatch_file) if request.dispatch_file is not None else None
                    ),
                    "pid": os.getpid(),
                    "host": socket.gethostname(),
                    "started_at": self.started_at,
                    "started_utc": utc_now(),
                    "timeout_s": timeout_s,
                    "files": {
                        "request": str(self.request_file),
                        "system": str(self.system_file),
                        "prompt": str(self.prompt_file),
                        "activity": str(self.activity_file),
                        "result": str(self.result_file),
                        "outcome": str(self.outcome_file),
                    },
                },
            )
        except OSError:
            pass

    def note(self, kind: str, text: str) -> None:
        """Append one timestamped entry to ``activity.log``."""
        if len(text) > ACTIVITY_ENTRY_LIMIT:
            cut = len(text) - ACTIVITY_ENTRY_LIMIT
            text = f"{text[:ACTIVITY_ENTRY_LIMIT]} ... ({cut} more characters)"
        lines = text.splitlines() or [""]
        entry = "".join(
            [f"{_now_hms()} {kind}: {lines[0]}\n", *(f"    {line}\n" for line in lines[1:])]
        )
        with self._lock:
            try:
                with self.activity_file.open("a", encoding="utf-8") as handle:
                    handle.write(entry)
            except OSError:
                pass

    def record_event(self, event: Any) -> None:
        """Log one streamed backend event into ``activity.log``."""
        kind = _event_kind(event)
        if kind == "session" and dataclasses.is_dataclass(event) and not isinstance(event, type):
            with self._lock:
                self.sessions.append(dataclasses.asdict(event))
        label = getattr(event, "agent_label", None)
        tag = f"{kind} [{label}]" if label else kind
        self.note(tag, _describe_event(event))

    def finish(
        self,
        *,
        status: str,
        text: str,
        session_id: str | None = None,
        fork_from: str | None = None,
        fork_degraded: bool = False,
        usage: dict[str, Any] | None = None,
        decision_payload: Mapping[str, Any] | None = None,
        decision_file: Path | None = None,
        error: str = "",
        effective_prompt: str | None = None,
    ) -> float:
        """Atomically write ``result.md`` and ``outcome.json``; return elapsed seconds."""
        ended_at = time.time()
        elapsed_s = round(max(0.0, ended_at - self.started_at), 3)
        try:
            if effective_prompt is not None:
                write_text_atomic(self.prompt_file, effective_prompt)
            write_text_atomic(self.result_file, text)
            write_json_atomic(
                self.outcome_file,
                {
                    "turn_id": self.turn_id,
                    "status": status,
                    "session_id": session_id,
                    "fork_from": fork_from,
                    "fork_degraded": fork_degraded,
                    "decision": (
                        str(decision_payload.get("decision", ""))
                        if isinstance(decision_payload, Mapping)
                        else ""
                    ),
                    "decision_summary": (
                        str(decision_payload.get("summary", ""))
                        if isinstance(decision_payload, Mapping)
                        else ""
                    ),
                    "decision_file": str(decision_file) if decision_file is not None else None,
                    "usage": usage,
                    "error": error,
                    "started_at": self.started_at,
                    "ended_at": ended_at,
                    "ended_utc": utc_now(),
                    "elapsed_s": elapsed_s,
                    "sessions": self.sessions,
                },
            )
        except OSError:
            pass
        return elapsed_s


def register_turn_in_index(
    blackboard: BlackboardStore,
    *,
    task_id: str,
    task_kind: str,
    role: str,
    turn_id: str,
    turn_dir: Path,
    status: str,
    summary: str = "",
    session_id: str | None = None,
    artifact_paths: Sequence[str | Path] = (),
) -> Path:
    """Atomically merge a completed turn's archive and artifacts in ``blackboard/index.yaml``."""

    def _mutate(index: dict[str, Any]) -> None:
        tasks = dict(index.get("tasks") or {})
        raw_entry = tasks.get(task_id)
        entry: dict[str, Any] = dict(raw_entry) if isinstance(raw_entry, Mapping) else {}

        existing_paths: list[str] = []
        for p in entry.get("paths") or ():
            s = str(p).strip()
            if s and s not in existing_paths:
                existing_paths.append(s)
        extra_paths = [str(turn_dir / "outcome.json"), str(turn_dir / "result.md")]
        extra_paths.extend(str(p).strip() for p in artifact_paths if str(p).strip())
        for path_str in extra_paths:
            if path_str not in existing_paths:
                existing_paths.append(path_str)

        existing_artifacts: list[str] = []
        for a in entry.get("artifacts") or ():
            s = str(a).strip()
            if s and s not in existing_artifacts:
                existing_artifacts.append(s)
        for a in artifact_paths:
            s = str(a).strip()
            if s and s not in existing_artifacts:
                existing_artifacts.append(s)

        resolved_session = (
            session_id.strip()
            if isinstance(session_id, str) and session_id.strip()
            else str(entry.get("last_session_id") or "")
        )
        entry.update(
            {
                "kind": task_kind or str(entry.get("kind") or role),
                "role": role or str(entry.get("role") or ""),
                "status": status or str(entry.get("status") or ""),
                "summary": summary or str(entry.get("summary") or ""),
                "turns_dir": str(turn_dir.parent.resolve()),
                "last_turn_id": turn_id,
                "last_turn_dir": str(turn_dir.resolve()),
                "last_session_id": resolved_session,
                "paths": existing_paths,
                "updated_at": utc_now(),
            }
        )
        if existing_artifacts:
            entry["artifacts"] = existing_artifacts
        tasks[task_id] = entry
        index["tasks"] = tasks

    return blackboard.update_index(_mutate)


# -------------------------------------------------------- backend turn executor


def _seq_from_turn_dir(name: str) -> int:
    head = name.split("-", 1)[0]
    return int(head) if head.isdigit() else 0


def _default_backend_factory(request: TurnRequest) -> Any:
    """Lazily instantiate the configured backend via ``agent_flow.backends.create_backend``."""
    from agent_flow.backends import create_backend
    from agent_flow.config import BackendConfig

    cfg = BackendConfig(
        kind=request.backend,  # type: ignore[arg-type]
        model=request.model,
        reasoning_effort=request.reasoning_effort,
        disabled_skills=request.disabled_skills,
        plugins=request.plugins,
        tools=request.tools,
        hooks=request.hooks,
        extra_mcp_servers=request.extra_mcp_servers,
        cwd=request.cwd,
        writable_roots=request.writable_roots,
    )
    return create_backend(cfg)


BackendFactory = Callable[[TurnRequest], Any]


class InProcessTurnExecutor:
    """Backend-agnostic turn executor supporting Devin, Claude Code, Codex, and fakes.

    Every turn is:
    - Gated by an optional 4-level priority :class:`AgentGate`;
    - Bounded by its role timeout (raising :class:`TurnTimeout` on expiry);
    - Archived atomically under ``<workspace>/tasks/<task_id>/turns/<turn_id>/``;
    - Registered in ``blackboard/index.yaml`` upon completion.
    """

    def __init__(
        self,
        *,
        workspace: str | Path | None = None,
        blackboard: BlackboardStore | None = None,
        backend: Any | None = None,
        backend_factory: BackendFactory | None = None,
        gate: AgentGate | None = None,
        timeout_s: float | None = None,
        role_timeouts: Mapping[str, float] | None = None,
        on_event: Callable[[TurnRequest, Any], None] | None = None,
    ) -> None:
        self.workspace = Path(workspace).resolve() if workspace is not None else None
        self.blackboard = (
            blackboard
            if blackboard is not None
            else (BlackboardStore(self.workspace) if self.workspace is not None else None)
        )
        self._fixed_backend = backend
        self._backend_factory = backend_factory
        self.gate = gate
        self.timeout_s = DEFAULT_TURN_TIMEOUT_S if timeout_s is None else float(timeout_s)
        if role_timeouts is not None:
            self.role_timeouts = {str(k): float(v) for k, v in role_timeouts.items()}
        elif timeout_s is None:
            self.role_timeouts = dict(DEFAULT_ROLE_TURN_TIMEOUTS)
        else:
            self.role_timeouts = {}
        self._on_event = on_event
        self._seq_lock = threading.Lock()
        self._task_counters: dict[str, itertools.count[int]] = {}

    def timeout_for(self, request: TurnRequest) -> float:
        """Resolve the effective timeout (seconds) for ``request``."""
        if request.timeout_s is not None:
            return float(request.timeout_s)
        return float(self.role_timeouts.get(request.role, self.timeout_s))

    def _resolve_backend(self, request: TurnRequest) -> Any:
        if self._fixed_backend is not None:
            return self._fixed_backend
        if self._backend_factory is not None:
            return self._backend_factory(request)
        return _default_backend_factory(request)

    def _allocate_turn(self, request: TurnRequest) -> tuple[str, TurnArchive | None]:
        safe_task = _safe_token(request.task_id or request.role, "task")
        safe_role = _safe_token(request.role, "role")
        with self._seq_lock:
            counter = self._task_counters.get(safe_task)
            if counter is None:
                start = 1
                if self.workspace is not None:
                    turns_root = self.workspace / TASKS_DIRNAME / safe_task / TURNS_DIRNAME
                    if turns_root.is_dir():
                        seen = [_seq_from_turn_dir(p.name) for p in turns_root.iterdir()]
                        start = max(seen, default=0) + 1
                counter = itertools.count(start)
                self._task_counters[safe_task] = counter
            turn_id = f"{next(counter):03d}-{safe_role}"

        if self.workspace is None:
            return turn_id, None
        turn_dir = self.workspace / TASKS_DIRNAME / safe_task / TURNS_DIRNAME / turn_id
        return turn_id, TurnArchive(turn_dir, turn_id)

    def _effective_priority(self, request: TurnRequest) -> Priority:
        if request.priority is not None:
            return request.priority
        if request.role == "planner":
            return Priority.PLANNER
        return current_priority()

    async def _drive_client(
        self,
        client: Any,
        prompt: str,
        request: TurnRequest,
        archive: TurnArchive | None,
    ) -> tuple[str, str | None, dict[str, Any] | None]:
        text_chunks: list[str] = []
        session_id: str | None = getattr(client, "session_id", None)
        usage_dict: dict[str, Any] | None = None
        result_event: Any | None = None

        async for event in client.send_message(prompt):
            if archive is not None:
                archive.record_event(event)
            if self._on_event is not None:
                try:
                    self._on_event(request, event)
                except Exception:
                    pass
            ev_sid = getattr(event, "session_id", None)
            if isinstance(ev_sid, str) and ev_sid:
                session_id = ev_sid
            cls_name = type(event).__name__
            if cls_name == "AgentTextEvent":
                chunk = getattr(event, "text", "")
                if isinstance(chunk, str) and chunk:
                    text_chunks.append(chunk)
            elif cls_name == "ResultEvent":
                result_event = event
                usage_dict = _usage_to_dict(getattr(event, "usage", None))

        if result_event is None:
            if text_chunks:
                return "\n".join(text_chunks), session_id, usage_dict
            raise TurnExecutionError(
                "EmptyResponse: backend stream ended without ResultEvent or text output"
            )

        if getattr(result_event, "is_error", False):
            errs = list(getattr(result_event, "errors", ()) or ())
            detail = "; ".join(str(e) for e in errs if e) or str(
                getattr(result_event, "text", "") or "backend reported error"
            )
            raise TurnExecutionError(detail)

        final_text = str(getattr(result_event, "text", "") or "")
        if not final_text and text_chunks:
            final_text = "\n".join(text_chunks)
        return final_text, session_id, usage_dict

    async def _execute_async(
        self,
        backend: Any,
        request: TurnRequest,
        timeout_s: float,
        archive: TurnArchive | None,
    ) -> tuple[str, str | None, bool, dict[str, Any] | None, str]:
        client_kwargs: dict[str, Any] = {
            "system_prompt": request.system_prompt,
            "model": request.model,
            "cwd": request.cwd,
        }
        if request.extra_mcp_servers:
            client_kwargs["extra_mcp_servers"] = request.extra_mcp_servers
        if request.tools:
            client_kwargs["tools"] = request.tools
        if request.hooks:
            client_kwargs["hooks"] = request.hooks
        if request.disallowed_tools:
            client_kwargs["disallowed_tools"] = request.disallowed_tools

        async def _run_with_fork(
            fork_id: str | None,
        ) -> tuple[str, str | None, bool, dict[str, Any] | None, str]:
            async with backend.create_client(**client_kwargs, fork_from=fork_id) as client:
                degraded = bool(fork_id is not None and getattr(client, "fork_degraded", False))
                prompt_to_send = request.prompt
                if degraded:
                    if archive is not None:
                        archive.note(
                            "fork_degraded",
                            f"backend degraded fork_from={fork_id!r} to fresh session; "
                            "switching to fallback prompt",
                        )
                    if request.fallback_prompt is not None:
                        prompt_to_send = request.fallback_prompt
                text, sid, usage = await self._drive_client(
                    client, prompt_to_send, request, archive
                )
                return text, sid, degraded, usage, prompt_to_send

        async with asyncio.timeout(timeout_s):
            async with backend:
                if request.fork_from is not None:
                    try:
                        return await _run_with_fork(request.fork_from)
                    except NotImplementedError as exc:
                        if not request.allow_fork_fallback:
                            raise
                        if archive is not None:
                            archive.note(
                                "fork_degraded",
                                f"fork_from={request.fork_from!r} unsupported ({exc}); "
                                "retrying fresh session with fallback prompt",
                            )
                        async with backend.create_client(**client_kwargs, fork_from=None) as client:
                            prompt_to_send = (
                                request.fallback_prompt
                                if request.fallback_prompt is not None
                                else request.prompt
                            )
                            text, sid, usage = await self._drive_client(
                                client, prompt_to_send, request, archive
                            )
                            return text, sid, True, usage, prompt_to_send
                return await _run_with_fork(None)

    def run(self, request: TurnRequest) -> TurnOutcome:
        """Execute one turn synchronously, enforcing slot gating, timeout, and archival."""
        priority = self._effective_priority(request)
        slot_ctx = self.gate.slot(priority) if self.gate is not None else contextlib.nullcontext()
        with slot_ctx:
            return self._run_unlocked(request)

    def _run_unlocked(self, request: TurnRequest) -> TurnOutcome:
        timeout_s = self.timeout_for(request)
        turn_id, archive = self._allocate_turn(request)
        if archive is not None:
            archive.begin(request, timeout_s)

        backend = self._resolve_backend(request)
        status = "raised"
        text = ""
        session_id: str | None = None
        fork_degraded = False
        usage: dict[str, Any] | None = None
        effective_prompt: str | None = None
        error = ""
        decision_payload: dict[str, Any] | None = None
        decision_path = Path(request.decision_file) if request.decision_file is not None else None
        dispatch_path = (
            Path(request.dispatch_file)
            if request.dispatch_file is not None
            else (decision_dispatch_path(decision_path) if decision_path is not None else None)
        )

        try:
            text, session_id, fork_degraded, usage, effective_prompt = asyncio.run(
                self._execute_async(backend, request, timeout_s, archive)
            )
            status = "answered"
        except TimeoutError as exc:
            status = "timed_out"
            where = f" Activity: {archive.activity_file}" if archive is not None else ""
            error = (
                f"{turn_id}: no answer within {timeout_s:g}s ({request.role} turn timeout).{where}"
            )
            raise TurnTimeout(error) from exc
        except BaseException as exc:
            status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "raised"
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if decision_path is not None:
                decision_payload = read_and_validate_decision(
                    request.role, decision_path, dispatch_path, strict=False
                )
            elapsed_s = 0.0
            if archive is not None:
                elapsed_s = archive.finish(
                    status=status,
                    text=text,
                    session_id=session_id,
                    fork_from=request.fork_from,
                    fork_degraded=fork_degraded,
                    usage=usage,
                    decision_payload=decision_payload,
                    decision_file=decision_path,
                    error=error,
                    effective_prompt=(
                        effective_prompt if effective_prompt != request.prompt else None
                    ),
                )
                if request.register_in_index and self.blackboard is not None:
                    artifacts: list[str | Path] = []
                    if decision_path is not None and decision_path.is_file():
                        artifacts.append(decision_path)
                    if isinstance(decision_payload, Mapping):
                        for key in ("bench_receipt_path", "overlay_path", "final_report_path"):
                            val = decision_payload.get(key)
                            if isinstance(val, str) and val.strip():
                                artifacts.append(val.strip())
                        raw_arts = decision_payload.get("artifacts")
                        if isinstance(raw_arts, list):
                            artifacts.extend(str(a) for a in raw_arts if str(a).strip())
                    summary = (
                        str(decision_payload.get("summary", ""))
                        if isinstance(decision_payload, Mapping)
                        else (text.strip().splitlines()[0][:240] if text.strip() else error[:240])
                    )
                    register_turn_in_index(
                        self.blackboard,
                        task_id=request.task_id or request.role,
                        task_kind=request.task_kind or request.role,
                        role=request.role,
                        turn_id=turn_id,
                        turn_dir=archive.turn_dir,
                        status=status,
                        summary=summary,
                        session_id=session_id,
                        artifact_paths=artifacts,
                    )

        return TurnOutcome(
            role=request.role,
            task_id=request.task_id,
            turn_id=turn_id,
            text=text,
            status=status,
            session_id=session_id,
            fork_from=request.fork_from,
            fork_degraded=fork_degraded,
            usage=usage,
            turn_dir=archive.turn_dir if archive is not None else None,
            decision_file=decision_path,
            decision_payload=decision_payload,
            error=error,
            elapsed_s=elapsed_s,
        )


__all__ = [
    "ACTIVITY_ENTRY_LIMIT",
    "AdoptedDecision",
    "AgentGate",
    "BackendFactory",
    "CONSUMED_SUFFIX",
    "DECISIONS_SUBDIR",
    "DEFAULT_ROLE_TURN_TIMEOUTS",
    "DEFAULT_TURN_TIMEOUT_S",
    "DISPATCH_SUFFIX",
    "InProcessTurnExecutor",
    "Priority",
    "SIDE_MAX_WAIT_S",
    "TASKS_DIRNAME",
    "TURNS_DIRNAME",
    "TurnArchive",
    "TurnExecutionError",
    "TurnOutcome",
    "TurnRequest",
    "TurnTimeout",
    "adopt_answered",
    "allocate_decision_path",
    "current_priority",
    "decision_consumed_path",
    "decision_dispatch_path",
    "decision_file_instruction",
    "find_adoptable_decision",
    "is_decision_consumed",
    "mark_decision_consumed",
    "mark_decision_dispatch",
    "read_and_validate_decision",
    "read_dispatch_identity",
    "register_turn_in_index",
    "run_at",
    "turn_priority",
]
