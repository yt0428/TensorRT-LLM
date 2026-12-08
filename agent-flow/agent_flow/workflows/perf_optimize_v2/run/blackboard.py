# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structured disk-backed blackboard state for ``perf_optimize_v2``.

All shared campaign truth lives outside LLM context under
``<workspace>/blackboard/`` and is persisted with POSIX atomic writes:

- ``frontier.yaml``: dynamic Pareto operating points (:class:`FrontierState`)
- ``ledger.yaml``: landed attribution ledger and ``e2e_reconcile_owed`` count
- ``falsified.jsonl``: append-only log of disproved hypotheses
- ``index.yaml``: Layer-1 pull-based index of task artifacts and turn logs
- ``pitfalls.md``: concise run-wide engineering pitfalls
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import yaml

BLACKBOARD_DIRNAME = "blackboard"
FRONTIER_FILENAME = "frontier.yaml"
LEDGER_FILENAME = "ledger.yaml"
FALSIFIED_FILENAME = "falsified.jsonl"
INDEX_FILENAME = "index.yaml"
PITFALLS_FILENAME = "pitfalls.md"

POINT_STATUSES: tuple[str, ...] = (
    "baseline",
    "candidate",
    "provisional",
    "verified",
    "dominated",
    "rejected",
)


def utc_now() -> str:
    """Return current UTC ISO-8601 timestamp."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_text_atomic(path: Path, text: str, *, mode: int = 0o666) -> None:
    """Atomically replace ``path`` via unique sibling tempfile + ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
        os.replace(staging, target)
    finally:
        staging.unlink(missing_ok=True)


def write_json_atomic(path: Path, data: Mapping[str, Any]) -> None:
    """Atomically write deterministic JSON to ``path``."""
    write_text_atomic(Path(path), json.dumps(data, indent=2, sort_keys=True) + "\n")


def read_json(path: Path) -> dict[str, Any] | None:
    """Read a JSON object from ``path``, returning ``None`` if absent or invalid."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


@dataclass
class OperatingPoint:
    """One dynamically discovered operating point on the Pareto plane."""

    id: str
    regime: str
    deployment: str
    topology: str
    gpus: int
    concurrency: int | str
    config_hash: str
    status: str = "candidate"
    x_value: float | None = None
    y_value: float | None = None
    commit_sha: str = ""
    receipt_path: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OperatingPoint:
        x_raw = data.get("x_value")
        y_raw = data.get("y_value")
        raw_id = data.get("id")
        if raw_id is None or not str(raw_id).strip():
            raw_id = data.get("point_id")
        point_id = "" if raw_id is None else str(raw_id).strip()
        return cls(
            id=point_id,
            regime=str(data.get("regime", "")),
            deployment=str(data.get("deployment", "agg")),
            topology=str(data.get("topology", "")),
            gpus=int(data.get("gpus", 0) or 0),
            concurrency=data.get("concurrency", 1),
            config_hash=str(data.get("config_hash", "")),
            status=str(data.get("status", "candidate")),
            x_value=None if x_raw is None else float(x_raw),
            y_value=None if y_raw is None else float(y_raw),
            commit_sha=str(data.get("commit_sha", "")),
            receipt_path=str(data.get("receipt_path", "")),
            metrics=copy.deepcopy(dict(data.get("metrics") or {})),
            notes=str(data.get("notes", "")),
        )

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "regime": self.regime,
            "deployment": self.deployment,
            "topology": self.topology,
            "gpus": self.gpus,
            "concurrency": self.concurrency,
            "config_hash": self.config_hash,
            "status": self.status,
        }
        if self.x_value is not None:
            out["x_value"] = self.x_value
        if self.y_value is not None:
            out["y_value"] = self.y_value
        if self.commit_sha:
            out["commit_sha"] = self.commit_sha
        if self.receipt_path:
            out["receipt_path"] = self.receipt_path
        if self.metrics:
            out["metrics"] = copy.deepcopy(self.metrics)
        if self.notes:
            out["notes"] = self.notes
        return out


@dataclass
class FrontierState:
    """Dynamic campaign Pareto frontier replacing modeling_v2's static contract."""

    version: int = 1
    commit_sha: str = ""
    points: list[OperatingPoint] = field(default_factory=list)
    pareto_front_ids: list[str] = field(default_factory=list)
    active_targets: list[str] = field(default_factory=list)
    updated_at: str = ""

    def by_id(self) -> dict[str, OperatingPoint]:
        return {p.id: p for p in self.points}

    def upsert_point(self, point: OperatingPoint) -> None:
        """Insert or replace an operating point by ``point.id``."""
        for idx, existing in enumerate(self.points):
            if existing.id == point.id:
                self.points[idx] = point
                return
        self.points.append(point)

    def recompute_pareto_front(self) -> list[str]:
        """Compute non-dominated 2D Pareto frontier (maximizing both ``x_value`` and ``y_value``)."""
        eligible = [
            p
            for p in self.points
            if p.status != "rejected" and p.x_value is not None and p.y_value is not None
        ]
        # Sort by x descending, y descending; sweep to collect strictly non-dominated points.
        ordered = sorted(
            eligible,
            key=lambda p: (-float(p.x_value), -float(p.y_value), p.id),  # type: ignore[arg-type]
        )
        front: list[OperatingPoint] = []
        best_y = float("-inf")
        for point in ordered:
            py = float(point.y_value)  # type: ignore[arg-type]
            if py > best_y:
                front.append(point)
                best_y = py
            elif py == best_y and front and float(front[-1].x_value) == float(point.x_value):  # type: ignore[arg-type]
                front.append(point)
        front.sort(key=lambda p: (float(p.x_value), p.id))  # type: ignore[arg-type]
        self.pareto_front_ids = [p.id for p in front]
        return list(self.pareto_front_ids)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FrontierState:
        return cls(
            version=int(data.get("version", 1) or 1),
            commit_sha=str(data.get("commit_sha", "")),
            points=[OperatingPoint.from_dict(p) for p in data.get("points") or ()],
            pareto_front_ids=[str(pid) for pid in data.get("pareto_front_ids") or ()],
            active_targets=[str(t) for t in data.get("active_targets") or ()],
            updated_at=str(data.get("updated_at", "")),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "commit_sha": self.commit_sha,
            "points": [p.as_dict() for p in self.points],
            "pareto_front_ids": list(self.pareto_front_ids),
            "active_targets": list(self.active_targets),
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class FalsifiedEntry:
    """One append-only record in ``blackboard/falsified.jsonl``."""

    hypothesis_id: str
    task_id: str
    summary: str
    evidence: dict[str, Any] = field(default_factory=dict)
    recorded_at: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "task_id": self.task_id,
            "summary": self.summary,
            "evidence": copy.deepcopy(self.evidence),
            "recorded_at": self.recorded_at or utc_now(),
        }


class BlackboardStore:
    """Thread-safe atomic disk store for ``<workspace>/blackboard/`` artifacts."""

    def __init__(self, workspace: str | Path) -> None:
        self.workspace = Path(workspace)
        self.root = self.workspace / BLACKBOARD_DIRNAME
        self._lock = threading.RLock()

    @contextlib.contextmanager
    def locked(self) -> Iterator[None]:
        """Hold this store's re-entrant lock across multi-step read-modify-write ops."""
        with self._lock:
            yield

    @property
    def frontier_path(self) -> Path:
        return self.root / FRONTIER_FILENAME

    @property
    def ledger_path(self) -> Path:
        return self.root / LEDGER_FILENAME

    @property
    def falsified_path(self) -> Path:
        return self.root / FALSIFIED_FILENAME

    @property
    def index_path(self) -> Path:
        return self.root / INDEX_FILENAME

    @property
    def pitfalls_path(self) -> Path:
        return self.root / PITFALLS_FILENAME

    # -------------------------------------------------------------- frontier
    def load_frontier(self) -> FrontierState:
        """Load ``frontier.yaml``, or return an empty :class:`FrontierState`."""
        with self._lock:
            if not self.frontier_path.is_file():
                return FrontierState()
            raw = yaml.safe_load(self.frontier_path.read_text(encoding="utf-8")) or {}
            if not isinstance(raw, Mapping):
                return FrontierState()
            return FrontierState.from_dict(raw)

    def save_frontier(self, state: FrontierState, *, bump_version: bool = False) -> Path:
        """Atomically persist ``frontier.yaml``."""
        with self._lock:
            if bump_version:
                state.version += 1
            state.updated_at = utc_now()
            text = yaml.safe_dump(state.as_dict(), sort_keys=False, allow_unicode=True)
            write_text_atomic(self.frontier_path, text)
            return self.frontier_path

    def update_frontier(
        self,
        mutator: Callable[[FrontierState], None],
        *,
        bump_version: bool = False,
    ) -> Path:
        """Atomically load, mutate, and save ``frontier.yaml`` under ``self._lock``."""
        with self._lock:
            state = self.load_frontier()
            mutator(state)
            return self.save_frontier(state, bump_version=bump_version)

    def upsert_point(
        self,
        point: OperatingPoint,
        *,
        commit_sha: str | None = None,
        recompute: bool = True,
        bump_version: bool = True,
    ) -> Path:
        """Atomically upsert an operating point in ``frontier.yaml`` under ``self._lock``."""
        with self._lock:
            state = self.load_frontier()
            if commit_sha:
                state.commit_sha = commit_sha
            state.upsert_point(point)
            if recompute:
                state.recompute_pareto_front()
            return self.save_frontier(state, bump_version=bump_version)

    # ---------------------------------------------------------------- ledger
    def load_ledger(self) -> dict[str, Any]:
        """Load ``ledger.yaml`` (returns ``{"items": []}`` when absent)."""
        with self._lock:
            if not self.ledger_path.is_file():
                return {"items": []}
            raw = yaml.safe_load(self.ledger_path.read_text(encoding="utf-8")) or {}
            if not isinstance(raw, dict):
                return {"items": []}
            raw.setdefault("items", [])
            return raw

    def save_ledger(self, ledger: Mapping[str, Any]) -> Path:
        """Atomically persist ``ledger.yaml``."""
        with self._lock:
            payload = copy.deepcopy(dict(ledger))
            payload.setdefault("items", [])
            payload["updated_at"] = utc_now()
            text = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
            write_text_atomic(self.ledger_path, text)
            return self.ledger_path

    def update_ledger(self, mutator: Callable[[dict[str, Any]], None]) -> Path:
        """Atomically load, mutate, and save ``ledger.yaml`` under ``self._lock``."""
        with self._lock:
            ledger = self.load_ledger()
            mutator(ledger)
            return self.save_ledger(ledger)

    def provisional_owed_count(self) -> int:
        """Count ledger items still owing L2 end-to-end reconciliation."""
        with self._lock:
            ledger = self.load_ledger()
            explicit = ledger.get("e2e_reconcile_owed")
            items = ledger.get("items") or []
            item_count = sum(
                1
                for item in items
                if isinstance(item, Mapping)
                and (
                    bool(item.get("e2e_reconcile_owed"))
                    or str(item.get("land_status") or item.get("status") or "").strip()
                    == "provisional"
                )
            )
            if isinstance(explicit, int) and not isinstance(explicit, bool):
                return max(explicit, item_count)
            return item_count

    # ------------------------------------------------------------- falsified
    def append_falsified(self, entry: FalsifiedEntry | Mapping[str, Any]) -> Path:
        """Append one falsified hypothesis record to ``falsified.jsonl``."""
        record = (
            entry.as_dict()
            if isinstance(entry, FalsifiedEntry)
            else {**dict(entry), "recorded_at": str(entry.get("recorded_at") or utc_now())}
        )
        line = json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            with self.falsified_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
            return self.falsified_path

    def load_falsified(self) -> list[dict[str, Any]]:
        """Load every valid JSON line from ``falsified.jsonl``."""
        with self._lock:
            if not self.falsified_path.is_file():
                return []
            out: list[dict[str, Any]] = []
            for line in self.falsified_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if isinstance(item, dict):
                    out.append(item)
            return out

    # ----------------------------------------------------------------- index
    def load_index(self) -> dict[str, Any]:
        """Load Layer-1 cross-agent artifact index ``index.yaml``."""
        with self._lock:
            if not self.index_path.is_file():
                return {"tasks": {}}
            raw = yaml.safe_load(self.index_path.read_text(encoding="utf-8")) or {}
            if not isinstance(raw, dict):
                return {"tasks": {}}
            raw.setdefault("tasks", {})
            return raw

    def save_index(self, index: Mapping[str, Any]) -> Path:
        """Atomically persist ``index.yaml``."""
        with self._lock:
            payload = copy.deepcopy(dict(index))
            payload.setdefault("tasks", {})
            payload["updated_at"] = utc_now()
            text = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
            write_text_atomic(self.index_path, text)
            return self.index_path

    def update_index(self, mutator: Callable[[dict[str, Any]], None]) -> Path:
        """Atomically load, mutate, and save ``index.yaml`` under ``self._lock``."""
        with self._lock:
            index = self.load_index()
            mutator(index)
            return self.save_index(index)

    def record_task_artifact(
        self,
        task_id: str,
        *,
        kind: str = "",
        status: str = "",
        paths: Sequence[str] = (),
        summary: str = "",
        artifacts: Sequence[str] = (),
        extra: Mapping[str, Any] | None = None,
    ) -> Path:
        """Deep-merge one task's entry in ``index.yaml`` atomically without clobbering fields."""

        def _merge_unique(existing: Any, incoming: Sequence[str]) -> list[str]:
            out: list[str] = []
            if isinstance(existing, (list, tuple)):
                for item in existing:
                    s = str(item).strip()
                    if s and s not in out:
                        out.append(s)
            for item in incoming:
                s = str(item).strip()
                if s and s not in out:
                    out.append(s)
            return out

        with self._lock:
            index = self.load_index()
            tasks = dict(index.get("tasks") or {})
            raw_existing = tasks.get(task_id)
            entry: dict[str, Any] = (
                copy.deepcopy(dict(raw_existing)) if isinstance(raw_existing, Mapping) else {}
            )

            merged_paths = _merge_unique(entry.get("paths"), paths)
            merged_artifacts = _merge_unique(entry.get("artifacts"), artifacts)

            if kind:
                entry["kind"] = kind
            elif "kind" not in entry:
                entry["kind"] = ""
            if status:
                entry["status"] = status
            elif "status" not in entry:
                entry["status"] = ""
            entry["paths"] = merged_paths
            if merged_artifacts or "artifacts" in entry:
                entry["artifacts"] = merged_artifacts
            if summary:
                entry["summary"] = summary
            elif "summary" not in entry:
                entry["summary"] = ""
            if isinstance(extra, Mapping):
                for key, val in extra.items():
                    if val is None or (isinstance(val, str) and not val.strip()):
                        entry.setdefault(str(key), val)
                    elif isinstance(val, Mapping) and isinstance(entry.get(key), Mapping):
                        nested = dict(entry[key])
                        nested.update(copy.deepcopy(dict(val)))
                        entry[str(key)] = nested
                    else:
                        entry[str(key)] = copy.deepcopy(val)
            entry["updated_at"] = utc_now()
            tasks[task_id] = entry
            index["tasks"] = tasks
            return self.save_index(index)

    # -------------------------------------------------------------- pitfalls
    def read_pitfalls(self) -> str:
        """Read ``pitfalls.md`` (empty string when absent)."""
        with self._lock:
            if not self.pitfalls_path.is_file():
                return ""
            return self.pitfalls_path.read_text(encoding="utf-8")

    def append_pitfall(self, entry: str) -> Path:
        """Atomically append a pitfall note to ``pitfalls.md``."""
        note = entry.strip()
        if not note:
            raise ValueError("pitfall entry must be non-empty")
        with self._lock:
            existing = (
                self.pitfalls_path.read_text(encoding="utf-8").rstrip()
                if self.pitfalls_path.is_file()
                else "# Campaign Pitfalls"
            )
            updated = f"{existing}\n\n- [{utc_now()}] {note}\n"
            write_text_atomic(self.pitfalls_path, updated)
            return self.pitfalls_path


__all__ = [
    "BLACKBOARD_DIRNAME",
    "BlackboardStore",
    "FALSIFIED_FILENAME",
    "FRONTIER_FILENAME",
    "FalsifiedEntry",
    "FrontierState",
    "INDEX_FILENAME",
    "LEDGER_FILENAME",
    "OperatingPoint",
    "PITFALLS_FILENAME",
    "POINT_STATUSES",
    "read_json",
    "utc_now",
    "write_json_atomic",
    "write_text_atomic",
]
