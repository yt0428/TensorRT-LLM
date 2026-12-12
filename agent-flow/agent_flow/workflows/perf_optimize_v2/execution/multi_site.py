# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adaptive multi-cluster site routing and transparent multi-site spool facade.

Provides cluster-agnostic routing across heterogeneous or homogeneous compute sites:

- :class:`SiteQueueSnapshot`: point-in-time queue and watcher availability snapshot.
- :class:`SiteEndpoint`: per-site runtime handle, capacity bounds, probe cooldown, and
  optional interconnect classification for cross-site comparability checks.
- :class:`AdaptiveSiteRouter`: thread-safe, strictly on-demand router (zero background polling)
  with zero-network local watcher pre-scan, ``min_probe_interval_s`` (default 180s) queue probe
  throttling, exception-safe health degradation, and tiered site selection
  (``pinned`` -> ``instant_free_watcher`` -> ``fastest_queue`` -> ``fallback``).
- :func:`parse_sinfo_squeue_snapshot`: generic Slurm ``sinfo`` / ``squeue`` parser that counts
  schedulable idle nodes and excludes held or dependency-blocked pending jobs.
- :class:`MultiSiteSpoolExecutor`: drop-in facade for ``PerfOptimizeV2Workflow(spool_executor=...)``
  that routes freely across sites by default (``require_same_interconnect=None``), tags
  submissions and collected outputs with ``site_id`` and ``interconnect_class`` for auditability,
  supports crash-recovery site resolution from ``spool`` paths, reconciles orphaned pending jobs,
  and aggregates demand-driven lease provisioning across all configured sites.
"""

from __future__ import annotations

import inspect
import json
import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Collection, Literal, Mapping, Sequence

from ..run.orchestrator import JobPollResult
from .lease_bridge import (
    DEFAULT_MAINTENANCE_MAX_COOLDOWN_S,
    MAINTENANCE_BACKOFF_SCHEDULE_S,
    MAINTENANCE_BLOCKED_REASON,
    MAINTENANCE_REASON_TOKENS,
    PENDING_QUEUE_FAILOVER_REASON,
    RC_MAINTENANCE_BLOCKED,
    SITE_MAINTENANCE_FILENAME,
    _is_mount_unreachable_oserror,
    _merge_dynamic_exclude_nodes,
    clear_site_maintenance,
    compute_maintenance_backoff_s,
    failover_pending_jobs_for_maintenance,
    is_maintenance_reason,
    read_site_maintenance,
    write_site_maintenance,
)
from .lease_bridge import ensure_capacity_for_pending as lease_ensure_capacity_for_pending
from .lease_bridge import reclaim_idle_leases as lease_reclaim_idle_leases
from .remote_spool import (
    DEFAULT_SERVER_READY_TIMEOUT_S,
    DEFAULT_STANDARD_JOB_WALL_S,
    DEFAULT_WALL_HANDOVER_MARGIN_S,
    _infer_required_gpus,
    reconcile_orphaned_pending_jobs,
)
from .spool_adapter import DEFAULT_WATCHER_STALE_S, stage_compute_runtime

logger = logging.getLogger(__name__)

SiteSelectionTier = Literal["pinned", "instant_free_watcher", "fastest_queue", "fallback"]

DEFAULT_MIN_PROBE_INTERVAL_S: float = 180.0
DEFAULT_WATCHER_HANDOVER_MARGIN_S: float = float(DEFAULT_WALL_HANDOVER_MARGIN_S)
DEFAULT_UNHEALTHY_FAILURE_THRESHOLD: int = 2
DEFAULT_MAINTENANCE_UNAVAILABLE_TTL_S: float = 600.0
DEFAULT_PENDING_QUEUE_FAILOVER_COOLDOWN_S: float = 1800.0
DEFAULT_MOUNT_UNREACHABLE_TTL_S: float = 300.0

#: Slurm node states indicating maintenance, reservation, or unavailability.
MAINTENANCE_NODE_STATES: tuple[str, ...] = (
    "maint",
    "resv",
    "down",
    "drain",
    "drng",
    "reserved",
)

#: Slurm pending reasons excluded from schedulable queue depth counts.
NON_SCHEDULABLE_PENDING_REASONS: frozenset[str] = frozenset(
    {
        "jobhelduser",
        "jobheldadmin",
        "dependency",
        "dependencyneversatisfied",
        "begintime",
    }
)

_LEASE_ACTION_PRIORITY: dict[str, int] = {
    "PROVISIONED": 7,
    "EXCEEDS_MAX_WALL": 6,
    "MAINTENANCE_BLOCKED": 5,
    "QUEUE_FAILOVER": 4,
    "RECLAIMED": 3,
    "ALREADY_PENDING": 2,
    "SITE_UNREACHABLE": 1,
    "NOOP": 0,
}

_IDLE_SINFO_STATES: frozenset[str] = frozenset({"idle", "idle~", "idle#"})
_KNOWN_SINFO_STATE_PREFIXES: tuple[str, ...] = (
    "idle",
    "alloc",
    "mix",
    "drain",
    "drng",
    "down",
    "resv",
    "reserved",
    "maint",
    "comp",
    "plnd",
    "planned",
    "unk",
    "fail",
    "future",
    "perfctrs",
    "cloud",
    "power",
)
_UNAVAILABLE_AVAIL_TOKENS: frozenset[str] = frozenset({"down", "drain", "inact"})
_PENDING_JOB_STATES: frozenset[str] = frozenset({"PD", "PENDING"})
_KNOWN_SQUEUE_STATES: frozenset[str] = frozenset(
    {
        "PD",
        "PENDING",
        "R",
        "RUNNING",
        "CG",
        "COMPLETING",
        "CF",
        "CONFIGURING",
        "CD",
        "COMPLETED",
        "CA",
        "CANCELLED",
        "F",
        "FAILED",
        "TO",
        "TIMEOUT",
        "NF",
        "NODE_FAIL",
        "PR",
        "PREEMPTED",
        "OOM",
        "OUT_OF_MEMORY",
        "S",
        "SUSPENDED",
        "ST",
        "STOPPED",
        "BF",
        "BOOT_FAIL",
        "DL",
        "DEADLINE",
        "RQ",
        "REQUEUED",
        "RS",
        "RESIZING",
        "RV",
        "REVOKED",
        "SI",
        "SIGNALING",
        "SO",
        "STAGE_OUT",
    }
)
_AIOT_RE = re.compile(r"^(\d+)/(\d+)/(\d+)/(\d+)$")
_DURATION_UNIT_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)\s*([smhd])$", re.IGNORECASE)
_DURATION_HMS_RE = re.compile(r"^(?:(\d+)-)?(\d+):(\d{1,2})(?::(\d{1,2}))?$")
_LEADING_INT_RE = re.compile(r"^(\d+)")


def _norm_path(path: str | Path) -> str:
    text = str(path).strip()
    if not text:
        return ""
    normed = os.path.normpath(text)
    if normed != "/":
        normed = normed.rstrip("/")
    return normed


def _is_same_or_under(path: str, prefix: str) -> bool:
    norm_path = _norm_path(path)
    norm_prefix = _norm_path(prefix)
    if not norm_path or not norm_prefix:
        return False
    if norm_prefix == "/":
        return norm_path.startswith("/")
    return norm_path == norm_prefix or norm_path.startswith(norm_prefix + "/")


def _parse_positive_duration_s(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        secs = int(round(float(value)))
        return secs if secs > 0 else None
    text = str(value).strip()
    if not text:
        return None
    try:
        secs = int(round(float(text)))
    except ValueError:
        pass
    else:
        return secs if secs > 0 else None
    unit_match = _DURATION_UNIT_RE.match(text)
    if unit_match:
        qty = float(unit_match.group(1))
        mult = {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit_match.group(2).lower()]
        secs = int(round(qty * mult))
        return secs if secs > 0 else None
    hms_match = _DURATION_HMS_RE.match(text)
    if hms_match:
        days = int(hms_match.group(1) or 0)
        first = int(hms_match.group(2))
        second = int(hms_match.group(3))
        third = hms_match.group(4)
        if third is not None:
            secs = days * 86400 + first * 3600 + second * 60 + int(third)
        elif days > 0:
            secs = days * 86400 + first * 3600 + second * 60
        else:
            secs = first * 60 + second
        return secs if secs > 0 else None
    return None


def _parse_positive_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float):
        ival = int(round(value))
        return ival if ival > 0 else None
    text = str(value).strip()
    if not text:
        return None
    match = _LEADING_INT_RE.match(text)
    if not match:
        return None
    ival = int(match.group(1))
    return ival if ival > 0 else None


def _is_sinfo_state_token(token: str) -> bool:
    low = token.strip().lower()
    if not low:
        return False
    base = low.rstrip("*~#$@!+%-")
    return any(base == pref or base.startswith(pref) for pref in _KNOWN_SINFO_STATE_PREFIXES)


def _is_idle_sinfo_state(token: str) -> bool:
    return token.strip().lower() in _IDLE_SINFO_STATES


def _is_maintenance_node_state(token: str) -> bool:
    low = token.strip().lower()
    if not low:
        return False
    parts = [p.rstrip("*~#$@!+%-") for p in low.split("+") if p.strip()]
    return any(
        part == pref or part.startswith(pref) for part in parts for pref in MAINTENANCE_NODE_STATES
    )


def _parse_sinfo_idle_and_availability(sinfo_stdout: str) -> tuple[int, bool]:
    """Return ``(idle_nodes, all_nodes_unavailable)`` from Slurm ``sinfo`` output."""
    idle_nodes = 0
    parsed_node_rows = 0
    unavailable_node_rows = 0
    for raw_line in sinfo_stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "|" in line:
            parts = [p.strip() for p in line.split("|")]
            upper_parts = {p.upper() for p in parts}
            if upper_parts & {"PARTITION", "STATE", "NODES", "NODELIST", "AVAIL", "NODES(A/I/O/T)"}:
                continue
            aiot_matched = False
            for part in parts:
                aiot = _AIOT_RE.match(part)
                if aiot:
                    alloc_n = int(aiot.group(1))
                    idle_n = int(aiot.group(2))
                    other_n = int(aiot.group(3))
                    total_n = int(aiot.group(4))
                    if total_n > 0:
                        parsed_node_rows += 1
                        if any(p.lower() in _UNAVAILABLE_AVAIL_TOKENS for p in parts):
                            unavailable_node_rows += 1
                        else:
                            idle_nodes += idle_n
                            if alloc_n == 0 and idle_n == 0 and other_n > 0:
                                unavailable_node_rows += 1
                    aiot_matched = True
                    break
            if aiot_matched:
                continue
            if (
                len(parts) >= 5
                and parts[1].lower() in ("up", "down", "drain", "inact")
                and parts[3].isdigit()
                and _is_sinfo_state_token(parts[4])
            ):
                parsed_node_rows += 1
                if parts[1].lower() in _UNAVAILABLE_AVAIL_TOKENS:
                    unavailable_node_rows += 1
                elif _is_idle_sinfo_state(parts[4]):
                    idle_nodes += int(parts[3])
                elif _is_maintenance_node_state(parts[4]):
                    unavailable_node_rows += 1
                continue
            if any(p.lower() in _UNAVAILABLE_AVAIL_TOKENS for p in parts):
                # Distinguish partition AVAIL=down from node STATE=down by checking if another
                # token is an idle state (only skip when an explicit AVAIL token is unavailable).
                if any(_is_idle_sinfo_state(p) for p in parts):
                    parsed_node_rows += 1
                    unavailable_node_rows += 1
                    continue
            state_idx = next(
                (i for i, p in enumerate(parts) if _is_sinfo_state_token(p)),
                None,
            )
            if state_idx is None:
                continue
            parsed_node_rows += 1
            if any(
                i != state_idx and p.lower() in _UNAVAILABLE_AVAIL_TOKENS
                for i, p in enumerate(parts)
            ) or _is_maintenance_node_state(parts[state_idx]):
                unavailable_node_rows += 1
                continue
            if not _is_idle_sinfo_state(parts[state_idx]):
                continue
            count = next(
                (int(p) for i, p in enumerate(parts) if i != state_idx and p.isdigit()),
                1,
            )
            idle_nodes += count
            continue

        cols = line.split()
        if not cols:
            continue
        upper_cols = {c.upper() for c in cols}
        if "PARTITION" in upper_cols or ({"STATE", "NODES"} <= upper_cols):
            continue

        aiot_matched = False
        for col in cols:
            aiot = _AIOT_RE.match(col)
            if aiot:
                alloc_n = int(aiot.group(1))
                idle_n = int(aiot.group(2))
                other_n = int(aiot.group(3))
                total_n = int(aiot.group(4))
                if total_n > 0:
                    parsed_node_rows += 1
                    if any(c.lower() in _UNAVAILABLE_AVAIL_TOKENS for c in cols):
                        unavailable_node_rows += 1
                    else:
                        idle_nodes += idle_n
                        if alloc_n == 0 and idle_n == 0 and other_n > 0:
                            unavailable_node_rows += 1
                aiot_matched = True
                break
        if aiot_matched:
            continue

        # Standard tabular `sinfo`: PARTITION AVAIL TIMELIMIT NODES STATE [NODELIST]
        if (
            len(cols) >= 5
            and cols[1].lower() in ("up", "down", "drain", "inact")
            and cols[3].isdigit()
            and _is_sinfo_state_token(cols[4])
        ):
            parsed_node_rows += 1
            if cols[1].lower() in _UNAVAILABLE_AVAIL_TOKENS:
                unavailable_node_rows += 1
            elif _is_idle_sinfo_state(cols[4]):
                idle_nodes += int(cols[3])
            elif _is_maintenance_node_state(cols[4]):
                unavailable_node_rows += 1
            continue

        state_idx = next(
            (i for i, c in enumerate(cols) if _is_sinfo_state_token(c)),
            None,
        )
        if state_idx is None:
            continue
        parsed_node_rows += 1
        if any(
            i != state_idx and c.lower() in _UNAVAILABLE_AVAIL_TOKENS for i, c in enumerate(cols)
        ) or _is_maintenance_node_state(cols[state_idx]):
            unavailable_node_rows += 1
            continue
        if not _is_idle_sinfo_state(cols[state_idx]):
            continue
        count = next(
            (int(c) for i, c in enumerate(cols) if i != state_idx and c.isdigit()),
            1,
        )
        idle_nodes += count

    all_nodes_unavailable = (
        parsed_node_rows > 0 and unavailable_node_rows == parsed_node_rows and idle_nodes == 0
    )
    return idle_nodes, all_nodes_unavailable


def _parse_sinfo_idle_nodes(sinfo_stdout: str) -> int:
    """Count schedulable idle nodes from tabular, pipe-delimited, or node-level ``sinfo``."""
    return _parse_sinfo_idle_and_availability(sinfo_stdout)[0]


def _normalize_pending_reason(raw_reason: str) -> str:
    text = raw_reason.strip()
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()
    if not text:
        return ""
    head = re.split(r"[\s,:]+", text, maxsplit=1)[0].strip()
    return head.lower()


def _is_excluded_pending_reason(
    raw_reason: str,
    excluded_reasons: Collection[str],
) -> bool:
    norm = _normalize_pending_reason(raw_reason)
    if not norm:
        return False
    return norm in excluded_reasons


def _parse_squeue_pending_counts(
    squeue_stdout: str,
    *,
    excluded_reasons: Collection[str] = NON_SCHEDULABLE_PENDING_REASONS,
) -> tuple[int, int, int]:
    """Count ``(schedulable_pending_jobs, schedulable_pending_nodes, maint_pending_jobs)``."""
    excluded_norm = {str(r).strip().lower() for r in excluded_reasons if str(r).strip()}
    pending_jobs = 0
    pending_nodes = 0
    maint_pending_jobs = 0

    for raw_line in squeue_stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if "|" in line:
            parts = [p.strip() for p in line.split("|")]
            upper_parts = {p.upper() for p in parts}
            if upper_parts & {"JOBID", "STATE", "ST", "REASON", "NODELIST(REASON)"}:
                continue
            if len(parts) >= 8 and parts[4].upper() in _KNOWN_SQUEUE_STATES:
                state_idx: int | None = 4
            else:
                state_idx = next(
                    (i for i, p in enumerate(parts) if p.upper() in _KNOWN_SQUEUE_STATES),
                    None,
                )
            if state_idx is None:
                continue
            if parts[state_idx].upper() not in _PENDING_JOB_STATES:
                continue

            tail = parts[state_idx + 1 :]
            nodes = 1
            reason = ""
            if len(parts) >= 8 and state_idx == 4:
                # Full 8-column `squeue`: JOBID|PARTITION|NAME|USER|ST|TIME|NODES|REASON
                nodes = _parse_positive_int(parts[6]) or 1
                reason = "|".join(parts[7:])
            else:
                node_idx: int | None = None
                for rel_idx, tok in enumerate(tail):
                    parsed_n = _parse_positive_int(tok)
                    if parsed_n is not None and ":" not in tok:
                        nodes = parsed_n
                        node_idx = rel_idx
                        break
                if node_idx is not None and node_idx + 1 < len(tail):
                    reason = tail[-1]
                elif tail and node_idx is None:
                    reason = tail[-1]
            if is_maintenance_reason(reason):
                maint_pending_jobs += 1
                continue
            if _is_excluded_pending_reason(reason, excluded_norm):
                continue
            pending_jobs += 1
            pending_nodes += nodes
            continue

        cols = line.split()
        if not cols:
            continue
        upper_cols = {c.upper() for c in cols}
        if "JOBID" in upper_cols or ({"ST", "NODES"} <= upper_cols):
            continue

        if (
            len(cols) >= 7
            and cols[4].upper() in _KNOWN_SQUEUE_STATES
            and ":" in cols[5]
            and _parse_positive_int(cols[6]) is not None
        ):
            state_idx = 4
        else:
            state_idx = next(
                (i for i, c in enumerate(cols) if c.upper() in _KNOWN_SQUEUE_STATES),
                None,
            )
        if state_idx is None:
            continue
        if cols[state_idx].upper() not in _PENDING_JOB_STATES:
            continue

        nodes = 1
        reason = ""
        # Standard default `squeue`: JOBID PARTITION NAME USER ST TIME NODES NODELIST(REASON)
        if len(cols) >= 7 and state_idx >= 4 and ":" in cols[state_idx + 1]:
            nodes = _parse_positive_int(cols[state_idx + 2]) or 1
            if state_idx + 3 < len(cols):
                reason = " ".join(cols[state_idx + 3 :])
        else:
            tail = cols[state_idx + 1 :]
            node_idx = None
            for rel_idx, tok in enumerate(tail):
                if ":" in tok:
                    continue
                parsed_n = _parse_positive_int(tok)
                if parsed_n is not None:
                    nodes = parsed_n
                    node_idx = rel_idx
                    break
            if node_idx is not None and node_idx + 1 < len(tail):
                reason = " ".join(tail[node_idx + 1 :])
            elif tail and node_idx is None:
                reason = " ".join(tail)

        if is_maintenance_reason(reason):
            maint_pending_jobs += 1
            continue
        if _is_excluded_pending_reason(reason, excluded_norm):
            continue
        pending_jobs += 1
        pending_nodes += nodes

    return pending_jobs, pending_nodes, maint_pending_jobs


def _parse_squeue_schedulable_pending(
    squeue_stdout: str,
    *,
    excluded_reasons: Collection[str] = NON_SCHEDULABLE_PENDING_REASONS,
) -> tuple[int, int]:
    """Count ``(schedulable_pending_jobs, schedulable_pending_nodes)`` from ``squeue`` output."""
    pending_jobs, pending_nodes, _maint = _parse_squeue_pending_counts(
        squeue_stdout,
        excluded_reasons=excluded_reasons,
    )
    return pending_jobs, pending_nodes


@dataclass(frozen=True)
class SiteQueueSnapshot:
    """Point-in-time queue and watcher availability snapshot for one cluster site."""

    site_id: str
    healthy: bool = True
    idle_nodes: int = 0
    schedulable_pending_jobs: int = 0
    schedulable_pending_nodes: int = 0
    alive_watchers: int = 0
    alive_free_gpus: int = 0
    alive_max_remaining_s: float = 0.0
    fairshare: float = 0.5
    probed_at: float = 0.0
    detail: str = ""
    maintenance_blocked: bool = False
    in_handover: bool = False

    @property
    def pickable(self) -> bool:
        """Return True when this site is healthy, not maintenance-blocked, and not handing over."""
        return self.healthy and not self.maintenance_blocked and not self.in_handover

    def to_dict(self) -> dict[str, Any]:
        """Serialize this snapshot to a JSON-compatible dictionary."""
        return {
            "site_id": self.site_id,
            "healthy": self.healthy,
            "idle_nodes": self.idle_nodes,
            "schedulable_pending_jobs": self.schedulable_pending_jobs,
            "schedulable_pending_nodes": self.schedulable_pending_nodes,
            "alive_watchers": self.alive_watchers,
            "alive_free_gpus": self.alive_free_gpus,
            "alive_max_remaining_s": self.alive_max_remaining_s,
            "fairshare": self.fairshare,
            "probed_at": self.probed_at,
            "detail": self.detail,
            "maintenance_blocked": self.maintenance_blocked,
            "in_handover": self.in_handover,
            "pickable": self.pickable,
        }


def parse_sinfo_squeue_snapshot(
    site_id: str,
    sinfo_stdout: str,
    squeue_stdout: str,
    *,
    fairshare: float = 0.5,
    probed_at: float | None = None,
    detail: str = "",
    excluded_reasons: Collection[str] = NON_SCHEDULABLE_PENDING_REASONS,
) -> SiteQueueSnapshot:
    """Parse Slurm ``sinfo`` and ``squeue`` stdout into a :class:`SiteQueueSnapshot`.

    Counts truly idle nodes from ``sinfo_stdout`` and pending jobs/nodes from
    ``squeue_stdout`` after excluding non-schedulable reasons such as
    ``JobHeldUser`` and ``Dependency``. Marks ``healthy=False`` and
    ``maintenance_blocked=True`` when maintenance-blocked pending jobs dominate
    the queue or all parsed nodes are in maintenance/unavailable states.
    """
    cleaned_site = str(site_id).strip()
    if not cleaned_site:
        raise ValueError("site_id must be non-empty")
    idle_nodes, all_nodes_unavailable = _parse_sinfo_idle_and_availability(sinfo_stdout or "")
    pending_jobs, pending_nodes, maint_pending_jobs = _parse_squeue_pending_counts(
        squeue_stdout or "",
        excluded_reasons=excluded_reasons,
    )
    maint_blocked = (
        maint_pending_jobs > 0 and (maint_pending_jobs >= pending_jobs or maint_pending_jobs >= 2)
    ) or all_nodes_unavailable
    ts = time.time() if probed_at is None else float(probed_at)
    if maint_blocked:
        maint_summary = (
            f"maintenance blocked (maint_pending_jobs={maint_pending_jobs}, "
            f"schedulable_pending_jobs={pending_jobs}, idle_nodes={idle_nodes}, "
            f"all_nodes_unavailable={all_nodes_unavailable})"
        )
        summary = f"{maint_summary}; {detail.strip()}" if detail.strip() else maint_summary
    else:
        summary = detail.strip() or (
            f"idle_nodes={idle_nodes}, schedulable_pending_jobs={pending_jobs}, "
            f"schedulable_pending_nodes={pending_nodes}, fairshare={float(fairshare):.3f}"
        )
    return SiteQueueSnapshot(
        site_id=cleaned_site,
        healthy=not maint_blocked,
        idle_nodes=idle_nodes,
        schedulable_pending_jobs=pending_jobs,
        schedulable_pending_nodes=pending_nodes,
        fairshare=float(fairshare),
        probed_at=ts,
        detail=summary,
        maintenance_blocked=maint_blocked,
    )


@dataclass
class SiteEndpoint:
    """Runtime handles, capacity bounds, and probe configuration for one cluster site."""

    site_id: str
    spool_executor: Any
    lease_spec: Any | None = None
    broker_backend: Any | None = None
    session_entry_script: str = ""
    gpus_per_node: int = 4
    max_nodes: int = 8
    max_wall_s: int = 14400
    max_concurrent_leases: int = 4
    priority: int = 0
    min_probe_interval_s: float = DEFAULT_MIN_PROBE_INTERVAL_S
    interconnect_class: str = ""
    queue_probe_fn: Callable[[], SiteQueueSnapshot] | None = None
    lease_supervisor: Any | None = None

    def __post_init__(self) -> None:
        self.site_id = str(self.site_id).strip()
        if not self.site_id:
            raise ValueError("site_id must be non-empty")
        if int(self.gpus_per_node) < 1:
            raise ValueError(f"gpus_per_node must be >= 1, got {self.gpus_per_node}")
        if int(self.max_nodes) < 1:
            raise ValueError(f"max_nodes must be >= 1, got {self.max_nodes}")
        if int(self.max_wall_s) < 1:
            raise ValueError(f"max_wall_s must be >= 1, got {self.max_wall_s}")
        if int(self.max_concurrent_leases) < 1:
            raise ValueError(
                f"max_concurrent_leases must be >= 1, got {self.max_concurrent_leases}"
            )
        if float(self.min_probe_interval_s) < 0.0:
            raise ValueError(f"min_probe_interval_s must be >= 0, got {self.min_probe_interval_s}")
        self.gpus_per_node = int(self.gpus_per_node)
        self.max_nodes = int(self.max_nodes)
        self.max_wall_s = int(self.max_wall_s)
        self.max_concurrent_leases = int(self.max_concurrent_leases)
        self.priority = int(self.priority)
        self.min_probe_interval_s = float(self.min_probe_interval_s)
        self.interconnect_class = str(self.interconnect_class or "").strip()
        self.session_entry_script = str(self.session_entry_script or "").strip()

    @property
    def max_gpus(self) -> int:
        """Maximum GPUs allocatable on this site (``max_nodes * gpus_per_node``)."""
        return self.max_nodes * self.gpus_per_node

    def resolve_spool_dir(self) -> str:
        """Return the primary remote or shared spool directory configured for this site."""
        exec_spool = str(getattr(self.spool_executor, "default_spool_dir", "") or "").strip()
        if exec_spool:
            return exec_spool.rstrip("/")
        cfg = getattr(self.spool_executor, "config", None)
        if cfg is not None:
            cfg_spool = str(getattr(cfg, "spool_dir", "") or "").strip()
            if cfg_spool:
                return cfg_spool.rstrip("/")
            cfg_root = str(getattr(cfg, "remote_root", "") or "").strip()
            if cfg_root:
                return f"{cfg_root.rstrip('/')}/spools"
        if self.lease_spec is not None:
            lease_spool = str(getattr(self.lease_spec, "spool", "") or "").strip()
            if lease_spool:
                return lease_spool.rstrip("/")
        return ""

    def resolve_local_spool_dir(self) -> Path | None:
        """Resolve this site's spool directory to a local mounted ``Path`` when accessible."""
        spool_dir = self.resolve_spool_dir()
        if not spool_dir:
            return None
        to_local = getattr(self.spool_executor, "_to_local", None)
        if callable(to_local):
            try:
                return Path(to_local(spool_dir))
            except (OSError, ValueError):
                return None
        mapper = getattr(self.spool_executor, "mount_map", None)
        if mapper is not None and callable(getattr(mapper, "to_local", None)):
            try:
                return Path(mapper.to_local(spool_dir, strict=bool(mapper)))
            except (OSError, ValueError):
                return None
        candidate = Path(spool_dir)
        try:
            return candidate if candidate.exists() else None
        except OSError:
            return candidate

    @property
    def spool_local_dir(self) -> Path | None:
        """Resolved local mounted spool directory for this site, or ``None`` if unavailable."""
        return self.resolve_local_spool_dir()


@dataclass(frozen=True)
class SiteSelection:
    """Routing decision emitted by :class:`AdaptiveSiteRouter`."""

    site_id: str
    tier: SiteSelectionTier
    snapshot: SiteQueueSnapshot
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this routing selection to a JSON-compatible dictionary."""
        return {
            "site_id": self.site_id,
            "tier": self.tier,
            "snapshot": self.snapshot.to_dict(),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class _LocalAllocationView:
    idle_nodes: int
    free_gpus: int
    remaining_s: float
    in_handover: bool = False

    def is_pickable(
        self,
        *,
        req_gpus: int,
        req_nodes: int,
        min_remaining_s: float,
    ) -> bool:
        """Return True when this allocation is pickable for immediate Tier 1 dispatch.

        Mirrors ``placement.SpoolView.pickable``: allocations already inside a handover
        window (``in_handover=True``) are passed over so jobs prefer healthy sites/leases
        with full remaining lifetime.
        """
        if self.in_handover:
            return False
        if self.remaining_s < min_remaining_s:
            return False
        if req_nodes >= 2:
            return self.idle_nodes >= req_nodes and self.free_gpus >= req_gpus
        if req_gpus <= 0:
            return True
        return self.free_gpus >= req_gpus


@dataclass(frozen=True)
class _LocalWatcherSummary:
    found_records: bool
    alive_watchers: int
    alive_free_gpus: int
    alive_max_remaining_s: float
    allocations: tuple[tuple[int, float], ...] = ()
    gang_allocations: tuple[tuple[int, int, float], ...] = ()
    allocation_views: tuple[_LocalAllocationView, ...] = ()
    in_handover: bool = False


def _inspect_local_watchers(
    spool_local_dir: Path | None,
    *,
    now: float,
    stale_s: float,
    default_remaining_s: float,
) -> _LocalWatcherSummary:
    """Read ``<spool>/watchers/*.json`` with zero network cost."""
    if spool_local_dir is None or not spool_local_dir.is_dir():
        return _LocalWatcherSummary(False, 0, 0, 0.0)

    candidates: list[Path] = []
    watchers_dir = spool_local_dir / "watchers"
    if watchers_dir.is_dir():
        try:
            candidates.extend(sorted(watchers_dir.glob("*.json")))
        except OSError as exc:
            if not isinstance(exc, (FileNotFoundError, NotADirectoryError)):
                raise
    status_path = spool_local_dir / "status.json"
    if status_path.is_file():
        candidates.append(status_path)

    records_by_key: dict[str, dict[str, Any]] = {}
    for path in candidates:
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            if _is_mount_unreachable_oserror(exc):
                raise
            continue
        except ValueError:
            continue
        if not isinstance(loaded, dict) or "alive_epoch" not in loaded:
            continue
        if loaded.get("lead"):
            continue
        try:
            ts = float(loaded["alive_epoch"])
        except (TypeError, ValueError):
            continue
        wkey = str(loaded.get("watcher") or path.stem)
        held = records_by_key.get(wkey)
        if held is None or ts > float(held["alive_epoch"]):
            records_by_key[wkey] = loaded

    if not records_by_key:
        return _LocalWatcherSummary(False, 0, 0, 0.0)

    alive_watchers = 0
    grouped: dict[str, dict[str, Any]] = {}
    for wkey, rec in records_by_key.items():
        try:
            age = max(0.0, now - float(rec["alive_epoch"]))
        except (TypeError, ValueError):
            continue
        if age > stale_s:
            continue
        alive_watchers += 1

        rem_s: float | None = None
        if rec.get("ends_at_epoch") is not None:
            try:
                rem_s = max(0.0, float(rec["ends_at_epoch"]) - now)
            except (TypeError, ValueError):
                rem_s = None
        elif rec.get("remaining_s") is not None:
            try:
                rem_s = max(0.0, float(rec["remaining_s"]))
            except (TypeError, ValueError):
                rem_s = None

        quarantined = {str(d) for d in (rec.get("quarantined") or ())}
        devices = rec.get("devices")
        if isinstance(devices, list):
            w_total = sum(1 for d in devices if str(d) not in quarantined)
        elif isinstance(rec.get("gpus"), int) and not isinstance(rec.get("gpus"), bool):
            w_total = max(0, int(rec["gpus"]))
        else:
            w_total = 0

        raw_handover = rec.get("handover")
        handover = raw_handover if isinstance(raw_handover, Mapping) else {}
        w_in_handover = bool(handover) if isinstance(raw_handover, Mapping) else bool(raw_handover)
        if handover.get("successor"):
            # Dying watcher already has a live successor draining this spool.
            w_free = 0
        elif isinstance(rec.get("free"), list):
            w_free = sum(1 for d in rec["free"] if str(d) not in quarantined)
        elif isinstance(rec.get("free_gpus"), int) and not isinstance(rec.get("free_gpus"), bool):
            w_free = max(0, int(rec["free_gpus"]))
        elif isinstance(rec.get("devices"), list) and not rec.get("jobs"):
            w_free = sum(1 for d in rec["devices"] if str(d) not in quarantined)
        else:
            w_free = 0

        raw_running = rec.get("running")
        running_gpu = isinstance(raw_running, list) and any(
            isinstance(item, Mapping)
            and (
                bool(item.get("devices"))
                or (
                    isinstance(item.get("gpus"), int)
                    and not isinstance(item.get("gpus"), bool)
                    and int(item["gpus"]) > 0
                )
            )
            for item in raw_running
        )
        w_is_idle_node = w_free > 0 and not running_gpu and (w_total == 0 or w_free >= w_total)

        slurm_job = str(rec.get("slurm_job") or "").strip()
        group_key = slurm_job or wkey
        entry = grouped.get(group_key)
        if entry is None:
            grouped[group_key] = {
                "free_gpus": w_free,
                "idle_nodes": 1 if w_is_idle_node else 0,
                "remaining_s": rem_s,
                "in_handover": w_in_handover,
            }
        else:
            entry["free_gpus"] = int(entry["free_gpus"]) + w_free
            entry["idle_nodes"] = int(entry["idle_nodes"]) + (1 if w_is_idle_node else 0)
            entry["in_handover"] = bool(entry["in_handover"]) or w_in_handover
            if rem_s is not None:
                prev_rem = entry["remaining_s"]
                entry["remaining_s"] = rem_s if prev_rem is None else min(float(prev_rem), rem_s)

    if alive_watchers == 0:
        return _LocalWatcherSummary(True, 0, 0, 0.0)

    allocations: list[tuple[int, float]] = []
    gang_allocations: list[tuple[int, int, float]] = []
    allocation_views: list[_LocalAllocationView] = []
    for entry in grouped.values():
        eff_rem = (
            float(default_remaining_s)
            if entry["remaining_s"] is None
            else round(float(entry["remaining_s"]), 1)
        )
        free_gpus = int(entry["free_gpus"])
        idle_nodes = int(entry["idle_nodes"])
        alloc_handover = bool(entry["in_handover"])
        allocation_views.append(
            _LocalAllocationView(
                idle_nodes=idle_nodes,
                free_gpus=free_gpus,
                remaining_s=eff_rem,
                in_handover=alloc_handover,
            )
        )
        if not alloc_handover:
            allocations.append((free_gpus, eff_rem))
            gang_allocations.append((idle_nodes, free_gpus, eff_rem))

    pickable_free = [v for v in allocation_views if not v.in_handover and v.free_gpus > 0]
    if pickable_free:
        alive_free_gpus = max(v.free_gpus for v in pickable_free)
        alive_max_remaining_s = max(v.remaining_s for v in pickable_free)
        summary_in_handover = False
    else:
        alive_free_gpus = 0
        non_handover_views = [v for v in allocation_views if not v.in_handover]
        if non_handover_views:
            alive_max_remaining_s = max(v.remaining_s for v in non_handover_views)
            summary_in_handover = False
        else:
            alive_max_remaining_s = max((v.remaining_s for v in allocation_views), default=0.0)
            summary_in_handover = any(v.in_handover for v in allocation_views)

    return _LocalWatcherSummary(
        found_records=True,
        alive_watchers=alive_watchers,
        alive_free_gpus=alive_free_gpus,
        alive_max_remaining_s=alive_max_remaining_s,
        allocations=tuple(allocations),
        gang_allocations=tuple(gang_allocations),
        allocation_views=tuple(allocation_views),
        in_handover=summary_in_handover,
    )


@dataclass
class _SiteProbeState:
    queue_snapshot: SiteQueueSnapshot | None = None
    last_healthy_snapshot: SiteQueueSnapshot | None = None
    last_probe_at: float | None = None
    consecutive_failures: int = 0
    last_error: str = ""
    last_merged_snapshot: SiteQueueSnapshot | None = None
    last_local_allocations: tuple[tuple[int, float], ...] = ()
    last_local_gang_allocations: tuple[tuple[int, int, float], ...] = ()
    last_local_allocation_views: tuple[_LocalAllocationView, ...] = ()
    unavailable_until: float | None = None
    unavailable_reason: str = ""
    maintenance_streak: int = 0


def _same_unavailable_reason(existing: str, incoming: str) -> bool:
    norm_existing = str(existing or "").strip().lower()
    norm_incoming = str(incoming or "").strip().lower()
    if not norm_existing or not norm_incoming:
        return False
    if norm_existing.startswith("spool mount unreachable") and norm_incoming.startswith(
        "spool mount unreachable"
    ):
        return True
    return norm_existing == norm_incoming


class AdaptiveSiteRouter:
    """Thread-safe adaptive multi-cluster router with throttled queue probing."""

    def __init__(
        self,
        endpoints: Sequence[SiteEndpoint],
        *,
        watcher_stale_s: float = DEFAULT_WATCHER_STALE_S,
        handover_margin_s: float = DEFAULT_WATCHER_HANDOVER_MARGIN_S,
        unhealthy_after_failures: int = DEFAULT_UNHEALTHY_FAILURE_THRESHOLD,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not endpoints:
            raise ValueError("endpoints must be non-empty")
        seen: dict[str, SiteEndpoint] = {}
        for ep in endpoints:
            if ep.site_id in seen:
                raise ValueError(f"duplicate site_id in endpoints: {ep.site_id!r}")
            seen[ep.site_id] = ep
        self._endpoints: dict[str, SiteEndpoint] = seen
        self._endpoint_order: tuple[str, ...] = tuple(seen.keys())
        self.watcher_stale_s = max(1.0, float(watcher_stale_s))
        self.handover_margin_s = max(0.0, float(handover_margin_s))
        self.unhealthy_after_failures = max(1, int(unhealthy_after_failures))
        self._clock: Callable[[], float] = clock or time.time
        self._lock = threading.RLock()
        self._site_locks: dict[str, threading.Lock] = {
            site_id: threading.Lock() for site_id in self._endpoint_order
        }
        self._cache: dict[str, _SiteProbeState] = {
            site_id: _SiteProbeState() for site_id in self._endpoint_order
        }
        self._unavailable_listeners: list[Callable[[str], None]] = []
        self._load_persisted_maintenance_states()

    def _register_unavailable_listener(self, callback: Callable[[str], None]) -> None:
        with self._lock:
            if callback not in self._unavailable_listeners:
                self._unavailable_listeners.append(callback)

    def _notify_site_unavailable(self, site_id: str) -> None:
        with self._lock:
            listeners = tuple(self._unavailable_listeners)
        for callback in listeners:
            try:
                callback(site_id)
            except Exception:
                pass

    def _mark_mount_unreachable(
        self,
        site_id: str,
        exc: OSError,
        *,
        now: float | None = None,
    ) -> SiteQueueSnapshot:
        reason = f"spool mount unreachable ({exc})"
        return self.mark_site_unavailable(
            site_id,
            reason=reason,
            ttl_s=DEFAULT_MOUNT_UNREACHABLE_TTL_S,
            now=now,
            persist=False,
        )

    def _scan_local_watchers(
        self,
        endpoint: SiteEndpoint,
        now_ts: float,
    ) -> tuple[_LocalWatcherSummary, SiteQueueSnapshot | None]:
        """Scan local watcher files for ``endpoint`` with per-site ``OSError`` isolation."""
        try:
            local_spool = endpoint.resolve_local_spool_dir()
            summary = _inspect_local_watchers(
                local_spool,
                now=now_ts,
                stale_s=self.watcher_stale_s,
                default_remaining_s=float(endpoint.max_wall_s),
            )
            return summary, None
        except OSError as exc:
            unavail_snap = self._mark_mount_unreachable(endpoint.site_id, exc, now=now_ts)
            return _LocalWatcherSummary(False, 0, 0, 0.0), unavail_snap

    def _load_persisted_maintenance_states(self) -> None:
        now_ts = float(self._clock())
        for site_id in self._endpoint_order:
            ep = self._endpoints[site_id]
            try:
                local_spool = ep.resolve_local_spool_dir()
                if local_spool is None:
                    continue
                if not local_spool.is_dir():
                    continue
                maint_path = local_spool / SITE_MAINTENANCE_FILENAME
                if not maint_path.is_file():
                    continue
            except OSError as exc:
                self._mark_mount_unreachable(site_id, exc, now=now_ts)
                continue
            rec = read_site_maintenance(local_spool)
            if rec is None:
                continue
            streak = max(0, int(rec["streak"]))
            until_epoch = float(rec["until_epoch"])
            eff_reason = str(rec["reason"] or "").strip() or "site marked unavailable"
            with self._lock:
                state = self._cache[site_id]
                state.maintenance_streak = max(state.maintenance_streak, streak)
                if until_epoch > now_ts:
                    snap = SiteQueueSnapshot(
                        site_id=site_id,
                        healthy=False,
                        probed_at=now_ts,
                        detail=eff_reason,
                        maintenance_blocked=True,
                    )
                    state.unavailable_until = until_epoch
                    state.unavailable_reason = eff_reason
                    state.queue_snapshot = snap
                    state.last_merged_snapshot = snap
                    state.last_probe_at = now_ts
                    state.last_error = eff_reason
            if until_epoch > now_ts:
                logger.info(
                    "restored persisted maintenance circuit breaker for site %s "
                    "(streak=%d, %.0fs remaining): %s",
                    site_id,
                    streak,
                    until_epoch - now_ts,
                    eff_reason,
                )

    @property
    def endpoints(self) -> tuple[SiteEndpoint, ...]:
        """Configured endpoints in registration order."""
        return tuple(self._endpoints[sid] for sid in self._endpoint_order)

    @property
    def site_ids(self) -> tuple[str, ...]:
        """Configured site identifiers in registration order."""
        return self._endpoint_order

    def get_endpoint(self, site_id: str) -> SiteEndpoint:
        """Return the registered :class:`SiteEndpoint` for ``site_id``."""
        cleaned = str(site_id).strip()
        if cleaned not in self._endpoints:
            raise KeyError(f"unknown site_id: {site_id!r}")
        return self._endpoints[cleaned]

    def cached_snapshot(self, site_id: str) -> SiteQueueSnapshot | None:
        """Return the most recent cached snapshot for ``site_id``, if any."""
        cleaned = str(site_id).strip()
        with self._lock:
            state = self._cache.get(cleaned)
            return None if state is None else state.last_merged_snapshot

    def invalidate_cache(self, site_id: str | None = None) -> None:
        """Reset cached queue probe timestamps and circuit breakers for fresh probing."""
        targets = [str(site_id).strip()] if site_id is not None else list(self._endpoint_order)
        with self._lock:
            for sid in targets:
                state = self._cache.get(sid)
                if state is not None:
                    state.last_probe_at = None
                    state.unavailable_until = None
                    state.unavailable_reason = ""
                    state.maintenance_streak = 0
        for sid in targets:
            ep = self._endpoints.get(sid)
            if ep is not None:
                clear_site_maintenance(ep.resolve_local_spool_dir())

    def clear_site_unavailable(self, site_id: str) -> None:
        """Clear circuit breaker, reset maintenance streak, and remove persisted marker."""
        endpoint = self.get_endpoint(site_id)
        with self._lock:
            state = self._cache[endpoint.site_id]
            state.unavailable_until = None
            state.unavailable_reason = ""
            state.maintenance_streak = 0
            if state.queue_snapshot is not None and state.queue_snapshot.maintenance_blocked:
                state.queue_snapshot = None
                state.last_probe_at = None
            if (
                state.last_merged_snapshot is not None
                and state.last_merged_snapshot.maintenance_blocked
            ):
                state.last_merged_snapshot = None
        clear_site_maintenance(endpoint.resolve_local_spool_dir())

    def mark_site_unavailable(
        self,
        site_id: str,
        *,
        reason: str,
        ttl_s: float | None = None,
        now: float | None = None,
        persist: bool = True,
    ) -> SiteQueueSnapshot:
        """Trip a TTL-bounded circuit breaker with optional disk persistence and backoff.

        When ``ttl_s`` is omitted (``None``), applies exponential backoff across
        consecutive maintenance hits (``600s -> 1800s -> 3600s`` cap). When
        ``persist=True`` (default), persists the circuit breaker atomically to
        ``<spool>/.site_maintenance.json`` so hot restarts inherit active maintenance
        windows immediately; pass ``persist=False`` for in-memory-only isolation (such
        as a locally unreachable mount).
        """
        endpoint = self.get_endpoint(site_id)
        now_ts = float(self._clock()) if now is None else float(now)
        eff_reason = str(reason or "").strip() or "site marked unavailable"
        snap = SiteQueueSnapshot(
            site_id=endpoint.site_id,
            healthy=False,
            probed_at=now_ts,
            detail=eff_reason,
            maintenance_blocked=True,
        )
        with self._lock:
            state = self._cache[endpoint.site_id]
            already_unavailable = (
                state.unavailable_until is not None
                and now_ts < state.unavailable_until
                and (ttl_s is None or float(ttl_s) > 0.0)
                and _same_unavailable_reason(state.unavailable_reason, eff_reason)
            )
            if already_unavailable:
                active_snap = self._active_unavailable_locked(endpoint.site_id, now_ts)
                if active_snap is not None:
                    self._notify_site_unavailable(endpoint.site_id)
                    return active_snap
            if persist or ttl_s is None:
                state.maintenance_streak += 1
            streak = state.maintenance_streak
            if ttl_s is None:
                eff_ttl = compute_maintenance_backoff_s(
                    streak,
                    base_cooldown_s=DEFAULT_MAINTENANCE_UNAVAILABLE_TTL_S,
                    max_cooldown_s=DEFAULT_MAINTENANCE_MAX_COOLDOWN_S,
                )
            else:
                eff_ttl = max(0.0, float(ttl_s))
            until_epoch = now_ts + eff_ttl
            state.unavailable_until = until_epoch
            state.unavailable_reason = eff_reason
            state.queue_snapshot = snap
            state.last_merged_snapshot = snap
            state.last_probe_at = now_ts
            state.last_error = eff_reason
            state.last_local_allocations = ()
            state.last_local_gang_allocations = ()
            state.last_local_allocation_views = ()
        self._notify_site_unavailable(endpoint.site_id)
        if persist:
            if eff_ttl > 0.0:
                write_site_maintenance(
                    endpoint.resolve_local_spool_dir(),
                    site_id=endpoint.site_id,
                    reason=eff_reason,
                    until_epoch=until_epoch,
                    streak=streak,
                )
            else:
                clear_site_maintenance(endpoint.resolve_local_spool_dir())
        logger.warning(
            "marked site %s unavailable for %.0fs (streak=%d, persist=%s): %s",
            endpoint.site_id,
            eff_ttl,
            streak,
            persist,
            eff_reason,
        )
        return snap

    def _active_unavailable_locked(self, site_id: str, now_ts: float) -> SiteQueueSnapshot | None:
        state = self._cache[site_id]
        if state.unavailable_until is None:
            return None
        if now_ts < state.unavailable_until:
            snap = state.queue_snapshot
            if snap is not None and not snap.healthy and snap.maintenance_blocked:
                return snap
            return SiteQueueSnapshot(
                site_id=site_id,
                healthy=False,
                probed_at=state.last_probe_at or now_ts,
                detail=state.unavailable_reason or "site marked unavailable",
                maintenance_blocked=True,
            )
        state.unavailable_until = None
        state.unavailable_reason = ""
        state.queue_snapshot = None
        state.last_probe_at = None
        if (
            state.last_merged_snapshot is not None
            and state.last_merged_snapshot.maintenance_blocked
        ):
            state.last_merged_snapshot = None
        return None

    def _blocked_window_snapshot(
        self, endpoint: SiteEndpoint, now_ts: float
    ) -> SiteQueueSnapshot | None:
        with self._lock:
            unavail = self._active_unavailable_locked(endpoint.site_id, now_ts)
            if unavail is not None:
                return unavail
            state = self._cache[endpoint.site_id]
            if (
                state.queue_snapshot is not None
                and state.queue_snapshot.maintenance_blocked
                and state.last_probe_at is not None
                and (now_ts - state.last_probe_at) < endpoint.min_probe_interval_s
            ):
                return state.queue_snapshot
        return None

    def _unavailable_window_detail(
        self, site_id: str, *, now: float | None = None
    ) -> tuple[bool, str, float]:
        endpoint = self.get_endpoint(site_id)
        now_ts = float(self._clock()) if now is None else float(now)
        with self._lock:
            unavail = self._active_unavailable_locked(endpoint.site_id, now_ts)
            state = self._cache[endpoint.site_id]
            if unavail is not None:
                remaining_s = (
                    max(0.0, state.unavailable_until - now_ts)
                    if state.unavailable_until is not None
                    else 0.0
                )
                return True, state.unavailable_reason or unavail.detail, remaining_s
            if (
                state.queue_snapshot is not None
                and state.queue_snapshot.maintenance_blocked
                and state.last_probe_at is not None
                and (now_ts - state.last_probe_at) < endpoint.min_probe_interval_s
            ):
                remaining_s = max(
                    0.0, endpoint.min_probe_interval_s - (now_ts - state.last_probe_at)
                )
                return True, state.queue_snapshot.detail, remaining_s
        return False, "", 0.0

    def is_site_unavailable(self, site_id: str, *, now: float | None = None) -> bool:
        """Return True if ``site_id`` is currently inside a maintenance/unavailable window."""
        endpoint = self.get_endpoint(site_id)
        now_ts = float(self._clock()) if now is None else float(now)
        return self._blocked_window_snapshot(endpoint, now_ts) is not None

    def probe_site(
        self,
        site_id: str,
        *,
        force: bool = False,
        now: float | None = None,
    ) -> SiteQueueSnapshot:
        """Return a fresh or throttled :class:`SiteQueueSnapshot` for ``site_id``.

        Always refreshes zero-network local watcher state from ``<spool>/watchers/*.json``
        when a local spool mount is accessible. Invokes ``endpoint.queue_probe_fn()`` only
        when ``force=True`` or at least ``endpoint.min_probe_interval_s`` has elapsed since
        the previous probe attempt. Exceptions degrade safely and mark ``healthy=False``
        immediately on cold-start failures or after consecutive failures reach
        ``unhealthy_after_failures``.
        """
        endpoint = self.get_endpoint(site_id)
        now_ts = float(self._clock()) if now is None else float(now)

        with self._site_locks[endpoint.site_id]:
            with self._lock:
                state = self._cache[endpoint.site_id]
                if force:
                    state.unavailable_until = None
                    state.unavailable_reason = ""
                else:
                    unavail_snap = self._active_unavailable_locked(endpoint.site_id, now_ts)
                    if unavail_snap is not None:
                        state.last_merged_snapshot = unavail_snap
                        return unavail_snap
                prev_queue = state.queue_snapshot
                last_probe_at = state.last_probe_at

            local_summary, mount_unavail = self._scan_local_watchers(endpoint, now_ts)
            if mount_unavail is not None:
                return mount_unavail

            if endpoint.queue_probe_fn is None:
                base = SiteQueueSnapshot(
                    site_id=endpoint.site_id,
                    healthy=True,
                    probed_at=now_ts,
                    detail="local watcher probe only (no queue_probe_fn)",
                )
                should_clear_local_maint = False
                with self._lock:
                    state = self._cache[endpoint.site_id]
                    if state.maintenance_streak > 0 or state.unavailable_until is not None:
                        should_clear_local_maint = True
                    state.queue_snapshot = base
                    state.last_healthy_snapshot = base
                    state.last_probe_at = now_ts
                    state.consecutive_failures = 0
                    state.last_error = ""
                    state.unavailable_until = None
                    state.unavailable_reason = ""
                    state.maintenance_streak = 0
                if should_clear_local_maint:
                    clear_site_maintenance(endpoint.resolve_local_spool_dir())
            else:
                should_probe = (
                    force
                    or prev_queue is None
                    or last_probe_at is None
                    or (now_ts - last_probe_at) >= endpoint.min_probe_interval_s
                )
                if should_probe:
                    base = self._invoke_queue_probe(endpoint, now_ts)
                else:
                    base = prev_queue

            if local_summary.found_records:
                merged = replace(
                    base,
                    site_id=endpoint.site_id,
                    alive_watchers=local_summary.alive_watchers,
                    alive_free_gpus=local_summary.alive_free_gpus,
                    alive_max_remaining_s=local_summary.alive_max_remaining_s,
                    in_handover=local_summary.in_handover,
                    probed_at=base.probed_at or now_ts,
                )
                local_allocs = local_summary.allocations
                local_gang_allocs = local_summary.gang_allocations
                local_views = local_summary.allocation_views
            else:
                merged = replace(
                    base,
                    site_id=endpoint.site_id,
                    probed_at=base.probed_at or now_ts,
                )
                local_allocs = ()
                local_gang_allocs = ()
                local_views = ()

            with self._lock:
                state = self._cache[endpoint.site_id]
                state.last_merged_snapshot = merged
                state.last_local_allocations = local_allocs
                state.last_local_gang_allocations = local_gang_allocs
                state.last_local_allocation_views = local_views

            return merged

    def _invoke_queue_probe(self, endpoint: SiteEndpoint, now_ts: float) -> SiteQueueSnapshot:
        assert endpoint.queue_probe_fn is not None
        try:
            probed = endpoint.queue_probe_fn()
            if not isinstance(probed, SiteQueueSnapshot):
                raise TypeError(
                    f"queue_probe_fn for {endpoint.site_id!r} must return SiteQueueSnapshot, "
                    f"got {type(probed).__name__}"
                )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            logger.warning("queue probe failed for site %s: %s", endpoint.site_id, err_msg)
            with self._lock:
                state = self._cache[endpoint.site_id]
                state.consecutive_failures += 1
                state.last_error = err_msg
                state.last_probe_at = now_ts
                prev_healthy = state.last_healthy_snapshot
                degraded_healthy = (
                    prev_healthy is not None
                    and state.consecutive_failures < self.unhealthy_after_failures
                )
                detail = f"queue probe failed ({state.consecutive_failures} consecutive): {err_msg}"
                if prev_healthy is not None:
                    degraded = replace(
                        prev_healthy,
                        site_id=endpoint.site_id,
                        healthy=degraded_healthy,
                        probed_at=now_ts,
                        detail=detail,
                    )
                else:
                    degraded = SiteQueueSnapshot(
                        site_id=endpoint.site_id,
                        healthy=False,
                        probed_at=now_ts,
                        detail=detail,
                    )
                state.queue_snapshot = degraded
            if not degraded.healthy:
                self._notify_site_unavailable(endpoint.site_id)
            return degraded

        normalized = replace(
            probed,
            site_id=endpoint.site_id,
            healthy=False if probed.maintenance_blocked else probed.healthy,
            probed_at=now_ts if probed.probed_at <= 0.0 else probed.probed_at,
        )
        maint_persist: tuple[str, float, int] | None = None
        should_clear_maint = False
        with self._lock:
            state = self._cache[endpoint.site_id]
            state.last_probe_at = now_ts
            state.queue_snapshot = normalized
            if normalized.healthy:
                state.consecutive_failures = 0
                state.last_error = ""
                state.unavailable_until = None
                state.unavailable_reason = ""
                state.maintenance_streak = 0
                state.last_healthy_snapshot = normalized
                should_clear_maint = True
            else:
                state.consecutive_failures += 1
                state.last_error = normalized.detail or "queue probe reported unhealthy"
                if normalized.maintenance_blocked:
                    state.maintenance_streak += 1
                    backoff_s = compute_maintenance_backoff_s(
                        state.maintenance_streak,
                        base_cooldown_s=DEFAULT_MAINTENANCE_UNAVAILABLE_TTL_S,
                        max_cooldown_s=DEFAULT_MAINTENANCE_MAX_COOLDOWN_S,
                    )
                    eff_reason = normalized.detail or "site blocked by maintenance reservation"
                    state.unavailable_until = now_ts + backoff_s
                    state.unavailable_reason = eff_reason
                    maint_persist = (eff_reason, state.unavailable_until, state.maintenance_streak)
        if not normalized.healthy:
            self._notify_site_unavailable(endpoint.site_id)
        if should_clear_maint:
            clear_site_maintenance(endpoint.resolve_local_spool_dir())
        elif maint_persist is not None:
            write_site_maintenance(
                endpoint.resolve_local_spool_dir(),
                site_id=endpoint.site_id,
                reason=maint_persist[0],
                until_epoch=maint_persist[1],
                streak=maint_persist[2],
            )
        return normalized

    def probe_all(
        self,
        *,
        force: bool = False,
        now: float | None = None,
    ) -> dict[str, SiteQueueSnapshot]:
        """Probe every registered site (respecting per-site throttle unless ``force=True``)."""
        now_ts = float(self._clock()) if now is None else float(now)
        return {sid: self.probe_site(sid, force=force, now=now_ts) for sid in self._endpoint_order}

    def _check_endpoint_constraints(
        self,
        ep: SiteEndpoint,
        req_gpus: int,
        req_wall_s: int,
        req_interconnect: str,
    ) -> str | None:
        if ep.max_gpus < req_gpus:
            return f"max_gpus={ep.max_gpus} < req_gpus={req_gpus}"
        if ep.max_wall_s < req_wall_s:
            return f"max_wall_s={ep.max_wall_s} < req_wall_s={req_wall_s}"
        if req_interconnect and ep.interconnect_class.lower() != req_interconnect:
            return f"interconnect={ep.interconnect_class or '<unset>'} != {req_interconnect}"
        return None

    def _instant_watcher_remaining_s(
        self,
        site_id: str,
        snap: SiteQueueSnapshot,
        req_gpus: int,
        min_remaining_s: float,
    ) -> float | None:
        with self._lock:
            local_allocs = self._cache[site_id].last_local_allocations
            local_gang_allocs = self._cache[site_id].last_local_gang_allocations
            local_views = self._cache[site_id].last_local_allocation_views
        ep = self._endpoints[site_id]
        req_nodes = max(1, math.ceil(req_gpus / max(1, ep.gpus_per_node))) if req_gpus > 0 else 1

        if local_views:
            eligible_rems = [
                view.remaining_s
                for view in local_views
                if view.is_pickable(
                    req_gpus=req_gpus,
                    req_nodes=req_nodes,
                    min_remaining_s=min_remaining_s,
                )
            ]
            return max(eligible_rems) if eligible_rems else None

        if req_nodes >= 2 and local_gang_allocs:
            eligible_rems = [
                rem
                for idle_nodes, free_gpus, rem in local_gang_allocs
                if idle_nodes >= req_nodes and free_gpus >= req_gpus and rem >= min_remaining_s
            ]
            return max(eligible_rems) if eligible_rems else None

        if local_allocs:
            if req_gpus <= 0:
                eligible_rems = [rem for _free, rem in local_allocs if rem >= min_remaining_s]
            else:
                eligible_rems = [
                    rem
                    for free_gpus, rem in local_allocs
                    if free_gpus >= req_gpus and rem >= min_remaining_s
                ]
            return max(eligible_rems) if eligible_rems else None

        if not snap.pickable:
            return None
        has_watcher = snap.alive_watchers > 0 or (req_gpus > 0 and snap.alive_free_gpus > 0)
        if not has_watcher:
            return None
        if snap.alive_free_gpus < req_gpus:
            return None
        if snap.alive_max_remaining_s < min_remaining_s:
            return None
        return float(snap.alive_max_remaining_s)

    def _probe_local_only(
        self,
        endpoint: SiteEndpoint,
        now_ts: float,
    ) -> tuple[SiteQueueSnapshot, _LocalWatcherSummary]:
        """Refresh local ``<spool>/watchers/*.json`` state without calling ``queue_probe_fn``."""
        local_summary, mount_unavail = self._scan_local_watchers(endpoint, now_ts)
        if mount_unavail is not None:
            return mount_unavail, local_summary
        with self._lock:
            state = self._cache[endpoint.site_id]
            cached_queue = state.queue_snapshot

        base = cached_queue or SiteQueueSnapshot(
            site_id=endpoint.site_id,
            healthy=True,
            probed_at=now_ts,
            detail="local watcher scan (on-demand queue probe skipped)",
        )
        if local_summary.found_records:
            merged = replace(
                base,
                site_id=endpoint.site_id,
                alive_watchers=local_summary.alive_watchers,
                alive_free_gpus=local_summary.alive_free_gpus,
                alive_max_remaining_s=local_summary.alive_max_remaining_s,
                in_handover=local_summary.in_handover,
                probed_at=base.probed_at or now_ts,
            )
            local_allocs = local_summary.allocations
            local_gang_allocs = local_summary.gang_allocations
            local_views = local_summary.allocation_views
        else:
            merged = replace(
                base,
                site_id=endpoint.site_id,
                probed_at=base.probed_at or now_ts,
            )
            local_allocs = ()
            local_gang_allocs = ()
            local_views = ()

        with self._lock:
            state = self._cache[endpoint.site_id]
            state.last_merged_snapshot = merged
            state.last_local_allocations = local_allocs
            state.last_local_gang_allocations = local_gang_allocs
            state.last_local_allocation_views = local_views

        return merged, local_summary

    def select_site(
        self,
        req_gpus: int,
        req_wall_s: int,
        *,
        preferred_site: str | None = None,
        require_same_interconnect: str | None = None,
        now: float | None = None,
    ) -> SiteSelection:
        """Select the best cluster site on demand for a job needing ``(req_gpus, req_wall_s)``.

        Strictly on-demand with zero background polling: first scans local mounted
        ``<spool>/watchers/*.json`` with zero network cost; invokes ``queue_probe_fn``
        (throttled by ``min_probe_interval_s``) only if no immediately runnable local
        watcher satisfies ``(req_gpus, req_wall_s)``.

        Selection tiers:
        1. ``pinned``: explicit ``preferred_site`` when healthy and within constraints.
        2. ``instant_free_watcher``: healthy eligible site with an alive watcher providing
           ``>= req_gpus`` free GPUs and ``>= req_wall_s + handover_margin_s`` remaining.
        3. ``fastest_queue``: healthy eligible site minimizing expected Slurm wait time via
           idle nodes, schedulable pending depth, fairshare, and priority.
        4. ``fallback``: first configured site when no eligible healthy site exists.
        """
        eff_gpus = max(0, int(req_gpus))
        eff_wall_s = max(0, int(req_wall_s))
        now_ts = float(self._clock()) if now is None else float(now)
        pref = (preferred_site or "").strip()
        req_ic = (require_same_interconnect or "").strip().lower()
        min_remaining_s = float(eff_wall_s) + self.handover_margin_s

        snapshots: dict[str, SiteQueueSnapshot] = {}
        local_snapshots: dict[str, SiteQueueSnapshot] = {}
        skip_notes: list[str] = []
        failover_notes: list[str] = []
        failover_seen: set[str] = set()

        def _record_failover(sid: str, note: str) -> None:
            if sid not in failover_seen:
                failover_seen.add(sid)
                failover_notes.append(note)

        # Tier 0: explicit pinned site (e.g. same-cluster paired A/B comparison).
        if pref:
            pref_ep = self._endpoints.get(pref)
            if pref_ep is None:
                skip_notes.append(f"preferred_site={pref!r} not registered")
            else:
                constraint_err = self._check_endpoint_constraints(
                    pref_ep, eff_gpus, eff_wall_s, req_ic
                )
                if constraint_err is not None:
                    skip_notes.append(
                        f"preferred_site={pref_ep.site_id!r} skipped ({constraint_err})"
                    )
                else:
                    pref_blocked = self._blocked_window_snapshot(pref_ep, now_ts)
                    if pref_blocked is not None:
                        snapshots[pref_ep.site_id] = pref_blocked
                        block_detail = pref_blocked.detail or "site unavailable"
                        skip_notes.append(
                            f"preferred_site={pref_ep.site_id!r} skipped "
                            f"(maintenance blocked: {block_detail})"
                        )
                        _record_failover(
                            pref_ep.site_id,
                            f"{pref_ep.site_id}: maintenance blocked ({block_detail})",
                        )
                    else:
                        pref_local, pref_local_summary = self._probe_local_only(pref_ep, now_ts)
                        local_snapshots[pref_ep.site_id] = pref_local
                        if (
                            pref_local.healthy
                            and not pref_local.maintenance_blocked
                            and pref_local_summary.found_records
                            and self._instant_watcher_remaining_s(
                                pref_ep.site_id, pref_local, eff_gpus, min_remaining_s
                            )
                            is not None
                        ):
                            return SiteSelection(
                                site_id=pref_ep.site_id,
                                tier="pinned",
                                snapshot=pref_local,
                                reason=(
                                    f"pinned to preferred_site={pref_ep.site_id!r} "
                                    f"(local free watcher ready, req_gpus={eff_gpus}, "
                                    f"req_wall_s={eff_wall_s}s)"
                                ),
                            )
                        pref_snap = self.probe_site(pref_ep.site_id, now=now_ts)
                        snapshots[pref_ep.site_id] = pref_snap
                        if pref_snap.healthy and not pref_snap.maintenance_blocked:
                            return SiteSelection(
                                site_id=pref_ep.site_id,
                                tier="pinned",
                                snapshot=pref_snap,
                                reason=(
                                    f"pinned to preferred_site={pref_ep.site_id!r} "
                                    f"(healthy, req_gpus={eff_gpus}, req_wall_s={eff_wall_s}s)"
                                ),
                            )
                        pref_label = (
                            "maintenance blocked" if pref_snap.maintenance_blocked else "unhealthy"
                        )
                        pref_detail = pref_snap.detail or "probe failed"
                        skip_notes.append(
                            f"preferred_site={pref_ep.site_id!r} skipped "
                            f"({pref_label}: {pref_detail})"
                        )
                        _record_failover(
                            pref_ep.site_id,
                            f"{pref_ep.site_id}: {pref_label} ({pref_detail})",
                        )

        # Tier 1 (zero-network fast path): check local `<spool>/watchers/*.json` across all
        # statically-eligible sites BEFORE invoking any networked `queue_probe_fn`, skipping
        # sites currently in a maintenance/unavailable circuit-breaker window.
        constrained_eligible: list[tuple[int, SiteEndpoint]] = []
        rejection_reasons: list[str] = list(skip_notes)
        local_tier1: list[tuple[float, int, int, SiteEndpoint, SiteQueueSnapshot]] = []

        for idx, sid in enumerate(self._endpoint_order):
            ep = self._endpoints[sid]
            constraint_err = self._check_endpoint_constraints(ep, eff_gpus, eff_wall_s, req_ic)
            if constraint_err is not None:
                rejection_reasons.append(f"{sid}: {constraint_err}")
                continue
            blocked_snap = self._blocked_window_snapshot(ep, now_ts)
            if blocked_snap is not None:
                snapshots[sid] = blocked_snap
                msg = f"{sid}: maintenance blocked ({blocked_snap.detail or 'site unavailable'})"
                rejection_reasons.append(msg)
                _record_failover(sid, msg)
                continue
            local_snap = local_snapshots.get(sid)
            if local_snap is None:
                local_snap, local_summary = self._probe_local_only(ep, now_ts)
                local_snapshots[sid] = local_snap
                has_local = local_summary.found_records
            else:
                with self._lock:
                    has_local = bool(self._cache[sid].last_local_allocation_views)
            if local_snap.maintenance_blocked and self.is_site_unavailable(sid, now=now_ts):
                snapshots[sid] = local_snap
                msg = f"{sid}: unavailable ({local_snap.detail or 'site unavailable'})"
                rejection_reasons.append(msg)
                _record_failover(sid, msg)
                continue
            constrained_eligible.append((idx, ep))
            if local_snap.healthy and not local_snap.maintenance_blocked and has_local:
                rem_s = self._instant_watcher_remaining_s(
                    sid, local_snap, eff_gpus, min_remaining_s
                )
                if rem_s is not None:
                    local_tier1.append((rem_s, ep.priority, idx, ep, local_snap))

        if local_tier1:
            best_rem, _prio, _idx, best_ep, best_snap = min(
                local_tier1,
                key=lambda item: (-item[0], item[1], item[2]),
            )
            failover_suffix = (
                f"; failover excluding: {'; '.join(failover_notes)}" if failover_notes else ""
            )
            return SiteSelection(
                site_id=best_ep.site_id,
                tier="instant_free_watcher",
                snapshot=best_snap,
                reason=(
                    f"instant_free_watcher on {best_ep.site_id!r} "
                    f"(local watcher hit, queue probe skipped; "
                    f"alive_free_gpus={best_snap.alive_free_gpus} >= {eff_gpus}, "
                    f"remaining_s={best_rem:.0f}s >= {min_remaining_s:.0f}s, "
                    f"priority={best_ep.priority}){failover_suffix}"
                ),
            )

        # On-demand queue probing: only reached when no local free watcher can run the job now.
        eligible: list[tuple[int, SiteEndpoint, SiteQueueSnapshot]] = []
        for idx, ep in constrained_eligible:
            snap = snapshots.get(ep.site_id)
            if snap is None:
                snap = self.probe_site(ep.site_id, now=now_ts)
                snapshots[ep.site_id] = snap
            if not snap.healthy or snap.maintenance_blocked:
                status_label = "maintenance blocked" if snap.maintenance_blocked else "unhealthy"
                msg = f"{ep.site_id}: {status_label} ({snap.detail or 'probe failed'})"
                rejection_reasons.append(msg)
                _record_failover(ep.site_id, msg)
                continue
            eligible.append((idx, ep, snap))

        failover_suffix = (
            f"; failover excluding: {'; '.join(failover_notes)}" if failover_notes else ""
        )

        # Tier 1 (post-probe fallback for remote-only sites where watcher state comes from probe).
        tier1_candidates: list[tuple[float, int, int, SiteEndpoint, SiteQueueSnapshot]] = []
        for idx, ep, snap in eligible:
            rem_s = self._instant_watcher_remaining_s(ep.site_id, snap, eff_gpus, min_remaining_s)
            if rem_s is not None:
                tier1_candidates.append((rem_s, ep.priority, idx, ep, snap))

        if tier1_candidates:
            best_rem, _prio, _idx, best_ep, best_snap = min(
                tier1_candidates,
                key=lambda item: (-item[0], item[1], item[2]),
            )
            return SiteSelection(
                site_id=best_ep.site_id,
                tier="instant_free_watcher",
                snapshot=best_snap,
                reason=(
                    f"instant_free_watcher on {best_ep.site_id!r} "
                    f"(alive_free_gpus={best_snap.alive_free_gpus} >= {eff_gpus}, "
                    f"remaining_s={best_rem:.0f}s >= {min_remaining_s:.0f}s, "
                    f"priority={best_ep.priority}){failover_suffix}"
                ),
            )

        # Tier 2: fastest Slurm queue among healthy eligible sites.
        if eligible:

            def _queue_score(
                item: tuple[int, SiteEndpoint, SiteQueueSnapshot],
            ) -> tuple[int, int, int, float, int, int]:
                idx, ep, snap = item
                needed_nodes = (
                    1 if eff_gpus <= 0 else max(1, math.ceil(eff_gpus / max(1, ep.gpus_per_node)))
                )
                immediate_flag = (
                    1
                    if (snap.idle_nodes >= needed_nodes and snap.schedulable_pending_jobs == 0)
                    else 0
                )
                return (
                    immediate_flag,
                    snap.idle_nodes - snap.schedulable_pending_nodes,
                    -snap.schedulable_pending_jobs,
                    float(snap.fairshare),
                    -ep.priority,
                    -idx,
                )

            _idx, best_ep, best_snap = max(eligible, key=_queue_score)
            needed_nodes = (
                1 if eff_gpus <= 0 else max(1, math.ceil(eff_gpus / max(1, best_ep.gpus_per_node)))
            )
            return SiteSelection(
                site_id=best_ep.site_id,
                tier="fastest_queue",
                snapshot=best_snap,
                reason=(
                    f"fastest_queue on {best_ep.site_id!r} "
                    f"(idle_nodes={best_snap.idle_nodes}, needed_nodes={needed_nodes}, "
                    f"pending_jobs={best_snap.schedulable_pending_jobs}, "
                    f"pending_nodes={best_snap.schedulable_pending_nodes}, "
                    f"fairshare={best_snap.fairshare:.3f}, priority={best_ep.priority})"
                    f"{failover_suffix}"
                ),
            )

        # Tier 3: graceful fallback to first configured site.
        first_sid = self._endpoint_order[0]
        first_snap = snapshots.get(first_sid) or local_snapshots.get(first_sid)
        if first_snap is None:
            first_snap, _ = self._probe_local_only(self._endpoints[first_sid], now_ts)
        reason_detail = "; ".join(rejection_reasons) if rejection_reasons else "no eligible sites"
        return SiteSelection(
            site_id=first_sid,
            tier="fallback",
            snapshot=first_snap,
            reason=f"fallback to first configured site {first_sid!r}: {reason_detail}",
        )


def _call_filtered(fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Call ``fn`` passing only keyword arguments accepted by its signature."""
    sig = inspect.signature(fn)
    params = sig.parameters.values()
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return fn(*args, **kwargs)
    accepted = {
        p.name
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    filtered = {k: v for k, v in kwargs.items() if k in accepted}
    return fn(*args, **filtered)


def _is_queue_failover_unavailable_reason(reason: str) -> bool:
    low = str(reason or "").strip().lower()
    if not low:
        return False
    return (
        "pending lease(s) starved" in low
        or PENDING_QUEUE_FAILOVER_REASON in low
        or "queue failover" in low
    )


def _normalize_lease_decision(raw: Any, endpoint: SiteEndpoint) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        data = dict(raw)
    else:
        to_dict = getattr(raw, "to_dict", None)
        if callable(to_dict):
            converted = to_dict()
            data = dict(converted) if isinstance(converted, Mapping) else {}
        else:
            data = {
                "action": str(getattr(raw, "action", "NOOP") or "NOOP"),
                "job_id": str(getattr(raw, "job_id", "") or ""),
                "nodes": getattr(raw, "nodes", 0),
                "wall_time": str(getattr(raw, "wall_time", "") or ""),
                "reason": str(getattr(raw, "reason", "") or ""),
            }
    data.setdefault("action", "NOOP")
    data["site_id"] = endpoint.site_id
    data["interconnect_class"] = endpoint.interconnect_class
    return data


def _copy_bench_point_fields(source: Mapping[str, Any], target: dict[str, Any]) -> None:
    raw_conc = source.get("concurrency")
    if "concurrency" not in target and raw_conc is not None and not isinstance(raw_conc, bool):
        try:
            conc_val = int(raw_conc)
        except (TypeError, ValueError):
            conc_val = 0
        if conc_val > 0:
            target["concurrency"] = conc_val
    for key in ("point_id", "topology", "regime", "deployment", "execution_mode", "slurm_job_id"):
        if key in target and str(target.get(key) or "").strip():
            continue
        raw_val = source.get(key)
        if raw_val is not None and str(raw_val).strip():
            target[key] = str(raw_val).strip()
    for int_key in ("total_gpus", "gpus", "nodes"):
        if int_key in target and _parse_positive_int(target.get(int_key)) is not None:
            continue
        parsed_int = _parse_positive_int(source.get(int_key))
        if parsed_int is not None:
            target[int_key] = parsed_int
    if "total_gpus" not in target and _parse_positive_int(target.get("gpus")) is not None:
        target["total_gpus"] = int(target["gpus"])
    elif "gpus" not in target and _parse_positive_int(target.get("total_gpus")) is not None:
        target["gpus"] = int(target["total_gpus"])


def _extract_task_attr_or_key(task: Any, key: str) -> Any:
    if task is None:
        return None
    if isinstance(task, Mapping):
        if key in task and task[key] is not None:
            return task[key]
        for nested_name in ("resources", "payload", "metadata"):
            nested = task.get(nested_name)
            if isinstance(nested, Mapping) and nested.get(key) is not None:
                return nested[key]
        return None
    val = getattr(task, key, None)
    if val is not None:
        return val
    for nested_name in ("resources", "payload", "metadata"):
        nested = getattr(task, nested_name, None)
        if isinstance(nested, Mapping) and nested.get(key) is not None:
            return nested[key]
        if nested is not None:
            sub = getattr(nested, key, None)
            if sub is not None:
                return sub
    return None


class MultiSiteSpoolExecutor:
    """Multi-cluster execution facade compatible with ``PerfOptimizeV2Workflow(spool_executor=...)``.

    Routes each async or sync submission through :class:`AdaptiveSiteRouter`, stamps
    ``site_id`` and ``interconnect_class`` onto both submission metadata and collected
    results, supports crash-recovery routing via ``spool`` path reverse lookup when in-memory
    state is empty, reconciles orphaned pending scripts across all sites, and aggregates
    demand-driven lease provisioning with ``PROVISIONED`` prioritized for campaign milestones.
    """

    def __init__(
        self,
        router: AdaptiveSiteRouter,
        *,
        default_preferred_site: str | None = None,
        require_same_interconnect: str | None = None,
        default_gpus: int | None = None,
        default_wall_s: int = DEFAULT_STANDARD_JOB_WALL_S,
        lease_ensure_fn: Callable[..., Any] | None = None,
        exclude_nodes_fn: Callable[[str], Sequence[str]] | None = None,
    ) -> None:
        self.router = router
        self.default_preferred_site = (default_preferred_site or "").strip() or None
        self.require_same_interconnect = (require_same_interconnect or "").strip() or None
        self.default_gpus = int(default_gpus) if default_gpus is not None else None
        self.default_wall_s = max(1, int(default_wall_s))
        self._lease_ensure_fn = lease_ensure_fn or lease_ensure_capacity_for_pending
        self.exclude_nodes_fn: Callable[[str], Sequence[str]] | None = exclude_nodes_fn
        self._lock = threading.RLock()
        self._job_site_map: dict[str, str] = {}
        self._spool_site_map: dict[str, set[str]] = {}
        self._site_idle_since: dict[str, dict[str, float]] = {}
        self._site_pending_first_seen: dict[str, dict[str, float]] = {}
        self._queue_failover_sites: set[str] = set()
        self._compute_staged_sites: set[str] = set()
        self._compute_stage_locks: dict[str, threading.Lock] = {}
        register_listener = getattr(self.router, "_register_unavailable_listener", None)
        if callable(register_listener):
            register_listener(self._invalidate_site_compute_runtime)
        for ep in self.router.endpoints:
            if (
                ep.broker_backend is not None
                and hasattr(ep.spool_executor, "broker_backend")
                and getattr(ep.spool_executor, "broker_backend", None) is None
            ):
                ep.spool_executor.broker_backend = ep.broker_backend
            if (
                ep.lease_spec is not None
                and hasattr(ep.spool_executor, "lease_spec")
                and getattr(ep.spool_executor, "lease_spec", None) is None
            ):
                ep.spool_executor.lease_spec = ep.lease_spec
        if self.exclude_nodes_fn is not None:
            self.set_exclude_nodes_fn(self.exclude_nodes_fn)

    def set_exclude_nodes_fn(self, exclude_nodes_fn: Callable[[str], Sequence[str]] | None) -> None:
        """Bind a dynamic excluded-node provider (e.g. ``OpsMemoryStore.active_excluded_nodes``)."""
        self.exclude_nodes_fn = exclude_nodes_fn
        for ep in self.router.endpoints:
            sup = ep.lease_supervisor
            if sup is not None and hasattr(sup, "exclude_nodes_fn"):
                if exclude_nodes_fn is not None or getattr(sup, "exclude_nodes_fn", None) is None:
                    sup.exclude_nodes_fn = exclude_nodes_fn
                if hasattr(sup, "site_id") and not getattr(sup, "site_id", ""):
                    sup.site_id = ep.site_id

    def _invalidate_site_compute_runtime(self, site_id: str) -> None:
        cleaned = str(site_id or "").strip()
        if not cleaned:
            return
        with self._lock:
            self._compute_staged_sites.discard(cleaned)

    def _get_compute_stage_lock(self, site_id: str) -> threading.Lock:
        with self._lock:
            lock = self._compute_stage_locks.get(site_id)
            if lock is None:
                lock = threading.Lock()
                self._compute_stage_locks[site_id] = lock
            return lock

    def _ensure_site_compute_runtime_fresh(
        self,
        ep: SiteEndpoint,
        *,
        now: float | None = None,
    ) -> bool:
        """Ensure ``<spool>/_compute/`` is synced to the latest runtime on ``ep``.

        Returns ``True`` immediately (O(1) in-memory check) when ``ep.site_id`` is
        already synced in this process lifecycle. Automatically re-runs
        :func:`stage_compute_runtime` once on cold start or after ``ep`` recovers
        from an ``unavailable`` / ``maintenance_blocked`` / mount-unreachable state.
        Catches ``OSError`` safely so a single broken mount never crashes the loop.
        """
        site_id = ep.site_id
        if self.router.is_site_unavailable(site_id, now=now):
            self._invalidate_site_compute_runtime(site_id)
            return False
        snap = self.router.cached_snapshot(site_id)
        if snap is not None and snap.maintenance_blocked:
            self._invalidate_site_compute_runtime(site_id)
            return False
        with self._lock:
            if site_id in self._compute_staged_sites:
                return True

        site_lock = self._get_compute_stage_lock(site_id)
        with site_lock:
            if self.router.is_site_unavailable(site_id, now=now):
                self._invalidate_site_compute_runtime(site_id)
                return False
            snap = self.router.cached_snapshot(site_id)
            if snap is not None and snap.maintenance_blocked:
                self._invalidate_site_compute_runtime(site_id)
                return False
            with self._lock:
                if site_id in self._compute_staged_sites:
                    return True

            local_spool: Path | None = None
            try:
                raw_local = getattr(ep, "spool_local_dir", None)
                if raw_local is None:
                    resolve_fn = getattr(ep, "resolve_local_spool_dir", None)
                    raw_local = resolve_fn() if callable(resolve_fn) else None
                if raw_local is None or not str(raw_local).strip():
                    return False
                local_spool = Path(raw_local)
                if not local_spool.is_dir():
                    return False
                stage_compute_runtime(local_spool)
            except OSError as exc:
                self._invalidate_site_compute_runtime(site_id)
                if _is_mount_unreachable_oserror(exc):
                    self.router._mark_mount_unreachable(site_id, exc, now=now)
                else:
                    logger.warning(
                        "failed to refresh _compute runtime for site %s at %s: %s",
                        site_id,
                        local_spool if local_spool is not None else "<unresolved>",
                        exc,
                    )
                return False

            if self.router.is_site_unavailable(site_id, now=now):
                self._invalidate_site_compute_runtime(site_id)
                return False
            with self._lock:
                self._compute_staged_sites.add(site_id)
            logger.info(
                "refreshed _compute runtime for site %s at %s",
                site_id,
                local_spool,
            )
            return True

    def select_site(
        self,
        req_gpus: int,
        req_wall_s: int,
        *,
        preferred_site: str | None = None,
        require_same_interconnect: str | None = None,
        now: float | None = None,
    ) -> SiteSelection:
        """Select a healthy site via the router and ensure its ``_compute/`` runtime is fresh."""
        selection = self.router.select_site(
            req_gpus,
            req_wall_s,
            preferred_site=preferred_site,
            require_same_interconnect=require_same_interconnect,
            now=now,
        )
        endpoint = self.router.get_endpoint(selection.site_id)
        self._ensure_site_compute_runtime_fresh(endpoint, now=now)
        return selection

    def _is_mount_unreachable_in_cooldown(
        self,
        site_id: str,
        *,
        now: float | None = None,
    ) -> bool:
        is_unavail, unavail_reason, _rem = self.router._unavailable_window_detail(site_id, now=now)
        return is_unavail and unavail_reason.lower().startswith("spool mount unreachable")

    def preferred_healthy_site(self, *, now: float | None = None) -> SiteEndpoint:
        """Return the preferred healthy site endpoint, avoiding circuit-broken/maintenance sites."""
        now_ts = float(self.router._clock()) if now is None else float(now)
        healthy_candidates: list[tuple[tuple[int, int, int, int], SiteEndpoint]] = []
        non_maint_candidates: list[tuple[tuple[int, int, int, int], SiteEndpoint]] = []
        unavailable_sites: list[str] = []

        for idx, ep in enumerate(self.router.endpoints):
            if self.router.is_site_unavailable(ep.site_id, now=now_ts):
                _, unavail_reason, _rem = self.router._unavailable_window_detail(
                    ep.site_id, now=now_ts
                )
                unavailable_sites.append(
                    f"{ep.site_id} ({unavail_reason})" if unavail_reason else ep.site_id
                )
                continue
            snap = self.router.cached_snapshot(ep.site_id)
            if snap is not None and snap.maintenance_blocked:
                detail = snap.detail or "maintenance_blocked"
                unavailable_sites.append(f"{ep.site_id} ({detail})")
                continue
            if not ep.resolve_spool_dir():
                continue
            if snap is not None:
                try:
                    local_spool = ep.resolve_local_spool_dir()
                    if local_spool is not None:
                        local_spool.is_dir()
                except OSError as exc:
                    mount_unavail = self.router._mark_mount_unreachable(ep.site_id, exc, now=now_ts)
                    detail = mount_unavail.detail or "spool mount unreachable"
                    unavailable_sites.append(f"{ep.site_id} ({detail})")
                    continue
                has_live = 1 if (snap.alive_watchers > 0 and not snap.in_handover) else 0
            else:
                local_summary, mount_unavail = self.router._scan_local_watchers(ep, now_ts)
                if mount_unavail is not None:
                    detail = mount_unavail.detail or "spool mount unreachable"
                    unavailable_sites.append(f"{ep.site_id} ({detail})")
                    continue
                has_live = (
                    1 if (local_summary.alive_watchers > 0 and not local_summary.in_handover) else 0
                )
            is_pref = (
                1
                if (self.default_preferred_site and ep.site_id == self.default_preferred_site)
                else 0
            )
            rank = (has_live, is_pref, -ep.priority, -idx)
            non_maint_candidates.append((rank, ep))
            if snap is None or snap.healthy:
                healthy_candidates.append((rank, ep))

        if healthy_candidates:
            return max(healthy_candidates, key=lambda item: item[0])[1]
        if non_maint_candidates:
            return max(non_maint_candidates, key=lambda item: item[0])[1]
        fallback_ep = self.router.endpoints[0]
        if unavailable_sites:
            logger.warning(
                "all configured sites are unavailable (unavailable_sites=%s); "
                "falling back to primary site %s",
                unavailable_sites,
                fallback_ep.site_id,
            )
        return fallback_ep

    def preferred_healthy_spool_dir(
        self,
        *,
        now: float | None = None,
        local: bool = False,
    ) -> str:
        """Return the spool directory of a healthy non-maintenance site (fallback: primary site)."""
        endpoint = self.preferred_healthy_site(now=now)
        if local:
            local_path = endpoint.resolve_local_spool_dir()
            if local_path is not None:
                return str(local_path)
        return endpoint.resolve_spool_dir()

    @property
    def default_spool_dir(self) -> str:
        """Preferred healthy site's spool directory (used by workflow recovery and prompts)."""
        return self.preferred_healthy_spool_dir()

    def free_gpus(self) -> int:
        """Report aggregate schedulable GPU capacity summed across healthy sites."""
        healthy_total = 0
        non_maint_total = 0
        any_non_maint = False
        for ep in self.router.endpoints:
            ep_cap = max(1, int(ep.gpus_per_node)) * max(1, int(ep.max_nodes))
            fn = getattr(ep.spool_executor, "free_gpus", None)
            if callable(fn):
                try:
                    ep_cap = max(1, int(fn()))
                except Exception:
                    pass
            if self.router.is_site_unavailable(ep.site_id):
                continue
            snap = self.router.cached_snapshot(ep.site_id)
            if snap is not None and snap.maintenance_blocked:
                continue
            any_non_maint = True
            non_maint_total += ep_cap
            if snap is None or snap.healthy:
                healthy_total += ep_cap
        if not any_non_maint:
            return 0
        return max(1, healthy_total if healthy_total > 0 else non_maint_total)

    def resource_snapshot(self) -> dict[str, Any]:
        """Return a multi-site resource snapshot for ``PerfOptimizeV2Workflow``."""
        now_ts = float(self.router._clock())
        sites_info: dict[str, Any] = {}
        unavailable_sites: list[str] = []
        unavailable_details: dict[str, str] = {}
        for ep in self.router.endpoints:
            snap = self.router.cached_snapshot(ep.site_id)
            is_unavail_win, unavail_reason, _rem = self.router._unavailable_window_detail(
                ep.site_id, now=now_ts
            )
            is_unavail = is_unavail_win or bool(snap is not None and snap.maintenance_blocked)
            if is_unavail:
                unavailable_sites.append(ep.site_id)
                unavailable_details[ep.site_id] = (
                    unavail_reason or (snap.detail if snap is not None else "") or "unavailable"
                )
            sites_info[ep.site_id] = {
                "interconnect_class": ep.interconnect_class,
                "gpus_per_node": ep.gpus_per_node,
                "max_nodes": ep.max_nodes,
                "max_wall_s": ep.max_wall_s,
                "priority": ep.priority,
                "spool_dir": ep.resolve_spool_dir(),
                "unavailable": is_unavail,
                "snapshot": snap.to_dict() if snap is not None else None,
            }
        healthy_ep = self.preferred_healthy_site(now=now_ts)
        healthy_spool = healthy_ep.resolve_spool_dir()
        return {
            "executor": "multi_site_spool",
            "free_gpus": self.free_gpus(),
            "default_spool_dir": healthy_spool,
            "preferred_healthy_site": healthy_ep.site_id,
            "preferred_healthy_spool_dir": healthy_spool,
            "unavailable_sites": unavailable_sites,
            "unavailable_details": unavailable_details,
            "all_sites_unavailable": bool(self.router.endpoints)
            and len(unavailable_sites) == len(self.router.endpoints),
            "sites": sites_info,
        }

    def _to_local(self, remote_path: str) -> Path:
        """Resolve a remote path using the owning site's mount mapper when available."""
        matched_ids = self._resolve_sites_for_spool(remote_path)
        matched_set = set(matched_ids)
        ordered = [self.router.get_endpoint(sid) for sid in matched_ids] + [
            ep for ep in self.router.endpoints if ep.site_id not in matched_set
        ]
        for ep in ordered:
            to_local = getattr(ep.spool_executor, "_to_local", None)
            if callable(to_local):
                try:
                    return Path(to_local(remote_path))
                except (OSError, ValueError):
                    continue
        return Path(remote_path)

    def _infer_request_shape(
        self,
        task: Any,
        *,
        gpus: int | None = None,
        wall_s: int | float | str | None = None,
        sweep_points: Sequence[Mapping[str, Any]] | None = None,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        base_config_path: Path | str | None = None,
        preferred_site: str | None = None,
        require_same_interconnect: str | None = None,
    ) -> tuple[int, int, str | None, str | None]:
        del deployment
        if isinstance(gpus, int) and not isinstance(gpus, bool) and gpus == 0:
            req_gpus: int | None = 0
        else:
            req_gpus = _parse_positive_int(gpus)
        if req_gpus is None:
            base_cfg_yaml = ""
            if base_config_path is not None:
                cfg_p = Path(base_config_path)
                if cfg_p.is_file():
                    try:
                        base_cfg_yaml = cfg_p.read_text(encoding="utf-8")
                    except OSError:
                        base_cfg_yaml = ""
            fallback_gpn = self.router.endpoints[0].gpus_per_node
            fallback_gpus = self.default_gpus if self.default_gpus is not None else fallback_gpn
            req_gpus = _infer_required_gpus(
                task,
                sweep_points=sweep_points,
                base_config_yaml=base_cfg_yaml,
                disagg_spec=disagg_spec,
                default_gpus=fallback_gpus,
                gpus_per_node=fallback_gpn,
            )

        req_wall_s = _parse_positive_duration_s(wall_s)
        if req_wall_s is None:
            req_wall_s = _parse_positive_duration_s(_extract_task_attr_or_key(task, "wall_s"))
        if req_wall_s is None:
            est_min = _extract_task_attr_or_key(task, "est_minutes")
            if isinstance(est_min, (int, float)) and not isinstance(est_min, bool) and est_min > 0:
                req_wall_s = max(60, int(round(float(est_min) * 60.0)))
        if req_wall_s is None:
            req_wall_s = self.default_wall_s

        eff_pref = (preferred_site or "").strip() or None
        if eff_pref is None:
            raw_pref = _extract_task_attr_or_key(task, "preferred_site")
            if isinstance(raw_pref, str) and raw_pref.strip():
                eff_pref = raw_pref.strip()
        if eff_pref is None:
            eff_pref = self.default_preferred_site

        eff_ic = (require_same_interconnect or "").strip() or None
        if eff_ic is None:
            raw_ic = _extract_task_attr_or_key(task, "require_same_interconnect")
            if isinstance(raw_ic, str) and raw_ic.strip():
                eff_ic = raw_ic.strip()
        if eff_ic is None:
            eff_ic = self.require_same_interconnect

        return req_gpus, req_wall_s, eff_pref, eff_ic

    def _register_job_site(self, job_id: str, site_id: str, spool: str = "") -> None:
        cleaned_job = str(job_id).strip()
        cleaned_spool = _norm_path(spool)
        cache_spool = False
        if cleaned_spool:
            ep_matches = self._top_ranked_sites(self._match_endpoint_sites_for_spool(cleaned_spool))
            cache_spool = len(ep_matches) <= 1
        with self._lock:
            if cleaned_job:
                self._job_site_map[cleaned_job] = site_id
            if cache_spool:
                self._spool_site_map.setdefault(cleaned_spool, set()).add(site_id)

    def _match_endpoint_sites_for_spool(self, norm_spool: str) -> dict[str, tuple[int, int]]:
        # Match against configured spool/mount prefixes (longest prefix wins).
        best_rank_by_site: dict[str, tuple[int, int]] = {}

        def _consider(candidate_prefix: str, site_id: str, *, exact_bonus: int = 0) -> None:
            norm_pref = _norm_path(candidate_prefix)
            if not norm_pref or not _is_same_or_under(norm_spool, norm_pref):
                return
            is_exact = 1 if norm_spool == norm_pref else 0
            rank = (is_exact + exact_bonus, len(norm_pref))
            prev = best_rank_by_site.get(site_id)
            if prev is None or rank > prev:
                best_rank_by_site[site_id] = rank

        for ep in self.router.endpoints:
            ep_spool = ep.resolve_spool_dir()
            if ep_spool:
                _consider(ep_spool, ep.site_id, exact_bonus=1)
            try:
                local_spool = ep.resolve_local_spool_dir()
            except OSError:
                local_spool = None
            if local_spool is not None:
                _consider(str(local_spool), ep.site_id, exact_bonus=1)
            if ep.lease_spec is not None:
                lease_spool = str(getattr(ep.lease_spec, "spool", "") or "").strip()
                if lease_spool:
                    _consider(lease_spool, ep.site_id, exact_bonus=1)
            remote_root = str(getattr(ep.spool_executor, "remote_root", "") or "").strip()
            if remote_root:
                _consider(remote_root, ep.site_id, exact_bonus=0)
            mapper = getattr(ep.spool_executor, "mount_map", None)
            entries = getattr(mapper, "entries", None)
            if isinstance(entries, Sequence):
                for entry in entries:
                    if isinstance(entry, (tuple, list)) and len(entry) >= 2:
                        _consider(str(entry[0]), ep.site_id, exact_bonus=0)
                        _consider(str(entry[1]), ep.site_id, exact_bonus=0)

        return best_rank_by_site

    def _top_ranked_sites(self, best_rank_by_site: Mapping[str, tuple[int, int]]) -> list[str]:
        if not best_rank_by_site:
            return []
        top_rank = max(best_rank_by_site.values())
        return [
            ep.site_id
            for ep in self.router.endpoints
            if best_rank_by_site.get(ep.site_id) == top_rank
        ]

    def _resolve_sites_for_spool(self, spool: str) -> list[str]:
        norm_spool = _norm_path(spool)
        if not norm_spool:
            return []

        best_rank_by_site = self._match_endpoint_sites_for_spool(norm_spool)
        ep_top = self._top_ranked_sites(best_rank_by_site)
        if len(ep_top) >= 2:
            return ep_top

        with self._lock:
            cached_pairs = [(prefix, set(sids)) for prefix, sids in self._spool_site_map.items()]

        for prefix, sids in cached_pairs:
            norm_pref = _norm_path(prefix)
            if not norm_pref or not _is_same_or_under(norm_spool, norm_pref):
                continue
            is_exact = 1 if norm_spool == norm_pref else 0
            rank = (is_exact + 1, len(norm_pref))
            for sid in sids:
                if sid not in self.router.site_ids:
                    continue
                prev = best_rank_by_site.get(sid)
                if prev is None or rank > prev:
                    best_rank_by_site[sid] = rank

        return self._top_ranked_sites(best_rank_by_site)

    def _resolve_site_for_spool(self, spool: str) -> str | None:
        matches = self._resolve_sites_for_spool(spool)
        return matches[0] if len(matches) == 1 else None

    def _scan_sites_for_job_id(self, job_id: str, *, spool: str = "") -> str | None:
        cleaned = str(job_id).strip()
        if not cleaned:
            return None
        for ep in self.router.endpoints:
            submitted = getattr(ep.spool_executor, "_submitted_jobs", None)
            if isinstance(submitted, Mapping) and cleaned in submitted:
                return ep.site_id

        norm_spool = _norm_path(spool)
        site_spools: list[tuple[str, Path]] = []
        for ep in self.router.endpoints:
            if self._is_mount_unreachable_in_cooldown(ep.site_id):
                continue
            try:
                candidates: list[Path] = []
                local_spool = ep.resolve_local_spool_dir()
                if local_spool is not None:
                    candidates.append(local_spool)
                if norm_spool:
                    mapper = getattr(ep.spool_executor, "mount_map", None)
                    if mapper is not None and callable(getattr(mapper, "to_local", None)):
                        has_remote = getattr(mapper, "has_remote", None)
                        has_local = getattr(mapper, "has_local", None)
                        if (callable(has_remote) and has_remote(norm_spool)) or (
                            callable(has_local) and has_local(norm_spool)
                        ):
                            try:
                                mapped_local = Path(mapper.to_local(norm_spool, strict=True))
                            except (OSError, ValueError):
                                mapped_local = None
                            if mapped_local is not None and mapped_local not in candidates:
                                candidates.append(mapped_local)
                for candidate in candidates:
                    if candidate.is_dir():
                        site_spools.append((ep.site_id, candidate))
            except OSError as exc:
                self.router._mark_mount_unreachable(ep.site_id, exc)
                continue

        def _has_any(paths: Sequence[Path]) -> bool:
            for path in paths:
                try:
                    if path.exists():
                        return True
                except OSError:
                    continue
            return False

        for site_id, local_spool in site_spools:
            if _has_any(
                (
                    local_spool / "done" / f"{cleaned}.rc",
                    local_spool / "done" / f"{cleaned}.json",
                )
            ):
                return site_id

        for site_id, local_spool in site_spools:
            if _has_any(
                (
                    local_spool / "running" / f"{cleaned}.sh",
                    local_spool / "pending" / f"{cleaned}.sh",
                    local_spool / "logs" / f"{cleaned}.log",
                )
            ):
                return site_id

        return None

    def resolve_site_for_job(
        self,
        *,
        job_id: str = "",
        spool: str = "",
        meta: Mapping[str, Any] | None = None,
    ) -> SiteEndpoint:
        """Resolve which :class:`SiteEndpoint` owns a submitted job (crash-recovery safe)."""
        if isinstance(meta, Mapping):
            explicit_site = str(meta.get("site_id") or "").strip()
            if explicit_site and explicit_site in self.router.site_ids:
                return self.router.get_endpoint(explicit_site)
            if not job_id:
                job_id = str(meta.get("job_id") or "").strip()
            if not spool:
                spool = str(meta.get("spool") or meta.get("spool_dir") or "").strip()

        cleaned_job = str(job_id).strip()
        if cleaned_job:
            with self._lock:
                mapped = self._job_site_map.get(cleaned_job)
            if mapped is not None and mapped in self.router.site_ids:
                return self.router.get_endpoint(mapped)

        if cleaned_job:
            scanned = self._scan_sites_for_job_id(cleaned_job, spool=spool)
            if scanned is not None:
                self._register_job_site(cleaned_job, scanned, spool)
                return self.router.get_endpoint(scanned)

        if spool:
            spool_site = self._resolve_site_for_spool(spool)
            if spool_site is not None:
                if cleaned_job:
                    self._register_job_site(cleaned_job, spool_site, spool)
                return self.router.get_endpoint(spool_site)

        return self.router.endpoints[0]

    def _tag_submit_meta(
        self,
        raw_meta: Any,
        endpoint: SiteEndpoint,
        selection: SiteSelection,
    ) -> dict[str, Any]:
        meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        meta["site_id"] = endpoint.site_id
        meta["interconnect_class"] = endpoint.interconnect_class
        meta["selection_tier"] = selection.tier
        meta["selection_reason"] = selection.reason
        spool = str(meta.get("spool") or meta.get("spool_dir") or "").strip()
        if not spool:
            spool = endpoint.resolve_spool_dir()
            if spool:
                meta["spool"] = spool
                meta.setdefault("spool_dir", spool)
        job_id = str(meta.get("job_id") or "").strip()
        self._register_job_site(job_id, endpoint.site_id, spool)
        return meta

    def _tag_collect_result(
        self,
        raw_result: Any,
        endpoint: SiteEndpoint,
        *,
        selection: SiteSelection | None = None,
    ) -> dict[str, Any]:
        result = dict(raw_result) if isinstance(raw_result, Mapping) else {"result": raw_result}
        result["site_id"] = endpoint.site_id
        result["interconnect_class"] = endpoint.interconnect_class
        if selection is not None:
            result.setdefault("selection_tier", selection.tier)
            result.setdefault("selection_reason", selection.reason)
        raw_artifacts = result.get("artifacts")
        if isinstance(raw_artifacts, Mapping):
            artifacts = dict(raw_artifacts)
            artifacts["site_id"] = endpoint.site_id
            artifacts["interconnect_class"] = endpoint.interconnect_class
            result["artifacts"] = artifacts
        return result

    def _submit_via_router(
        self,
        method_name: str,
        task: Any,
        *,
        gpus: int | None = None,
        wall_s: int | float | str | None = None,
        sweep_points: Sequence[Mapping[str, Any]] | None = None,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        base_config_path: Path | str | None = None,
        preferred_site: str | None = None,
        require_same_interconnect: str | None = None,
        delegate_kwargs: Mapping[str, Any],
    ) -> dict[str, Any]:
        req_gpus, req_wall_s, eff_pref, eff_ic = self._infer_request_shape(
            task,
            gpus=gpus,
            wall_s=wall_s,
            sweep_points=sweep_points,
            deployment=deployment,
            disagg_spec=disagg_spec,
            base_config_path=base_config_path,
            preferred_site=preferred_site,
            require_same_interconnect=require_same_interconnect,
        )
        selection = self.select_site(
            req_gpus,
            req_wall_s,
            preferred_site=eff_pref,
            require_same_interconnect=eff_ic,
        )
        endpoint = self.router.get_endpoint(selection.site_id)
        delegate = getattr(endpoint.spool_executor, method_name)
        eff_delegate_kwargs = dict(delegate_kwargs)
        if deployment and str(deployment).strip():
            eff_delegate_kwargs["deployment"] = str(deployment).strip()
        if disagg_spec is not None:
            eff_delegate_kwargs["disagg_spec"] = disagg_spec
        if gpus is not None:
            eff_delegate_kwargs["gpus"] = gpus
        raw_meta = _call_filtered(delegate, task, **eff_delegate_kwargs)
        meta = self._tag_submit_meta(raw_meta, endpoint, selection)
        _copy_bench_point_fields(eff_delegate_kwargs, meta)
        if _parse_positive_int(meta.get("total_gpus")) is None:
            fallback_total = _parse_positive_int(meta.get("gpus")) or (
                req_gpus if req_gpus > 0 else None
            )
            if fallback_total is not None:
                meta["total_gpus"] = fallback_total
                meta.setdefault("gpus", fallback_total)
        return meta

    def _collect_via_site(
        self,
        method_name: str,
        meta: Mapping[str, Any],
        *,
        rc: int | None = None,
    ) -> dict[str, Any]:
        endpoint = self.resolve_site_for_job(meta=meta)
        delegate = getattr(endpoint.spool_executor, method_name)
        raw_result = _call_filtered(delegate, dict(meta), rc=rc)
        result = self._tag_collect_result(raw_result, endpoint)
        _copy_bench_point_fields(meta, result)
        return result

    def _run_via_router(
        self,
        run_method_name: str,
        submit_method_name: str,
        collect_method_name: str,
        task: Any,
        *,
        gpus: int | None = None,
        wall_s: int | float | str | None = None,
        sweep_points: Sequence[Mapping[str, Any]] | None = None,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        base_config_path: Path | str | None = None,
        preferred_site: str | None = None,
        require_same_interconnect: str | None = None,
        delegate_kwargs: Mapping[str, Any],
    ) -> dict[str, Any]:
        req_gpus, req_wall_s, eff_pref, eff_ic = self._infer_request_shape(
            task,
            gpus=gpus,
            wall_s=wall_s,
            sweep_points=sweep_points,
            deployment=deployment,
            disagg_spec=disagg_spec,
            base_config_path=base_config_path,
            preferred_site=preferred_site,
            require_same_interconnect=require_same_interconnect,
        )
        selection = self.select_site(
            req_gpus,
            req_wall_s,
            preferred_site=eff_pref,
            require_same_interconnect=eff_ic,
        )
        endpoint = self.router.get_endpoint(selection.site_id)
        eff_delegate_kwargs = dict(delegate_kwargs)
        if deployment and str(deployment).strip():
            eff_delegate_kwargs["deployment"] = str(deployment).strip()
        if disagg_spec is not None:
            eff_delegate_kwargs["disagg_spec"] = disagg_spec
        if gpus is not None:
            eff_delegate_kwargs["gpus"] = gpus
        run_fn = getattr(endpoint.spool_executor, run_method_name, None)
        if callable(run_fn):
            raw_result = _call_filtered(run_fn, task, **eff_delegate_kwargs)
            result = self._tag_collect_result(raw_result, endpoint, selection=selection)
            _copy_bench_point_fields(eff_delegate_kwargs, result)
            if _parse_positive_int(result.get("total_gpus")) is None:
                fallback_total = _parse_positive_int(result.get("gpus")) or (
                    req_gpus if req_gpus > 0 else None
                )
                if fallback_total is not None:
                    result["total_gpus"] = fallback_total
                    result.setdefault("gpus", fallback_total)
            return result

        submit_fn = getattr(endpoint.spool_executor, submit_method_name)
        raw_meta = _call_filtered(submit_fn, task, **eff_delegate_kwargs)
        meta = self._tag_submit_meta(raw_meta, endpoint, selection)
        _copy_bench_point_fields(eff_delegate_kwargs, meta)
        if _parse_positive_int(meta.get("total_gpus")) is None:
            fallback_total = _parse_positive_int(meta.get("gpus")) or (
                req_gpus if req_gpus > 0 else None
            )
            if fallback_total is not None:
                meta["total_gpus"] = fallback_total
                meta.setdefault("gpus", fallback_total)
        polled = self.wait_for_job(task, meta)
        rc = 124 if polled.rc is None else int(polled.rc)
        collect_fn = getattr(endpoint.spool_executor, collect_method_name)
        raw_result = _call_filtered(collect_fn, dict(meta), rc=rc)
        result = self._tag_collect_result(raw_result, endpoint, selection=selection)
        _copy_bench_point_fields(meta, result)
        return result

    # --------------------------------------------------------------- sweep plan
    def submit_sweep_plan(
        self,
        task: Any,
        *,
        sweep_points: Sequence[Mapping[str, Any]],
        runner_dir: Path,
        out_dir: Path,
        base_config_path: Path | str | None = None,
        ready_timeout_s: int = DEFAULT_SERVER_READY_TIMEOUT_S,
        wall_s: int | float | str | None = None,
        gpus: int | None = None,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        preferred_site: str | None = None,
        require_same_interconnect: str | None = None,
        commit_sha: str = "",
        repo_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Select the best site and submit a non-blocking frontier sweep plan."""
        delegate_kwargs: dict[str, Any] = {
            "sweep_points": sweep_points,
            "runner_dir": runner_dir,
            "out_dir": out_dir,
            "base_config_path": base_config_path,
            "ready_timeout_s": ready_timeout_s,
            "wall_s": wall_s,
        }
        if str(commit_sha or "").strip():
            delegate_kwargs["commit_sha"] = str(commit_sha).strip()
        if repo_path is not None:
            delegate_kwargs["repo_path"] = repo_path
        return self._submit_via_router(
            "submit_sweep_plan",
            task,
            gpus=gpus,
            wall_s=wall_s,
            sweep_points=sweep_points,
            deployment=deployment,
            disagg_spec=disagg_spec,
            base_config_path=base_config_path,
            preferred_site=preferred_site,
            require_same_interconnect=require_same_interconnect,
            delegate_kwargs=delegate_kwargs,
        )

    def collect_sweep_plan(
        self,
        meta: Mapping[str, Any],
        *,
        rc: int | None = None,
    ) -> dict[str, Any]:
        """Collect sweep plan outputs from the site that executed ``meta``."""
        return self._collect_via_site("collect_sweep_plan", meta, rc=rc)

    def run_sweep_plan(
        self,
        task: Any,
        *,
        sweep_points: Sequence[Mapping[str, Any]],
        runner_dir: Path,
        out_dir: Path,
        base_config_path: Path | str | None = None,
        ready_timeout_s: int = DEFAULT_SERVER_READY_TIMEOUT_S,
        wall_s: int | float | str | None = None,
        gpus: int | None = None,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        preferred_site: str | None = None,
        require_same_interconnect: str | None = None,
        commit_sha: str = "",
        repo_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Select the best site and synchronously run a frontier sweep plan."""
        delegate_kwargs: dict[str, Any] = {
            "sweep_points": sweep_points,
            "runner_dir": runner_dir,
            "out_dir": out_dir,
            "base_config_path": base_config_path,
            "ready_timeout_s": ready_timeout_s,
            "wall_s": wall_s,
        }
        if str(commit_sha or "").strip():
            delegate_kwargs["commit_sha"] = str(commit_sha).strip()
        if repo_path is not None:
            delegate_kwargs["repo_path"] = repo_path
        return self._run_via_router(
            "run_sweep_plan",
            "submit_sweep_plan",
            "collect_sweep_plan",
            task,
            gpus=gpus,
            wall_s=wall_s,
            sweep_points=sweep_points,
            deployment=deployment,
            disagg_spec=disagg_spec,
            base_config_path=base_config_path,
            preferred_site=preferred_site,
            require_same_interconnect=require_same_interconnect,
            delegate_kwargs=delegate_kwargs,
        )

    # ---------------------------------------------------------- bench candidate
    def submit_bench_candidate(
        self,
        task: Any,
        *,
        commit_sha: str,
        runner_dir: Path,
        overlay_path: Path | None = None,
        out_dir: Path,
        run_l1_logits: bool = True,
        base_config_path: Path | str | None = None,
        ready_timeout_s: int = DEFAULT_SERVER_READY_TIMEOUT_S,
        wall_s: int | float | str | None = None,
        gpus: int | None = None,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        preferred_site: str | None = None,
        require_same_interconnect: str | None = None,
        repo_path: Path | str | None = None,
        concurrency: int | None = None,
        point_id: str | None = None,
        topology: str | None = None,
        regime: str | None = None,
    ) -> dict[str, Any]:
        """Select the best site and submit a non-blocking candidate benchmark."""
        return self._submit_via_router(
            "submit_bench_candidate",
            task,
            gpus=gpus,
            wall_s=wall_s,
            deployment=deployment,
            disagg_spec=disagg_spec,
            base_config_path=base_config_path,
            preferred_site=preferred_site,
            require_same_interconnect=require_same_interconnect,
            delegate_kwargs={
                "commit_sha": commit_sha,
                "runner_dir": runner_dir,
                "overlay_path": overlay_path,
                "out_dir": out_dir,
                "run_l1_logits": run_l1_logits,
                "base_config_path": base_config_path,
                "ready_timeout_s": ready_timeout_s,
                "wall_s": wall_s,
                "repo_path": repo_path,
                "concurrency": concurrency,
                "point_id": point_id,
                "topology": topology,
                "regime": regime,
            },
        )

    def collect_bench_candidate(
        self,
        meta: Mapping[str, Any],
        *,
        rc: int | None = None,
    ) -> dict[str, Any]:
        """Collect candidate benchmark outputs from the site that executed ``meta``."""
        return self._collect_via_site("collect_bench_candidate", meta, rc=rc)

    def run_bench_candidate(
        self,
        task: Any,
        *,
        commit_sha: str,
        runner_dir: Path,
        overlay_path: Path | None = None,
        out_dir: Path,
        run_l1_logits: bool = True,
        base_config_path: Path | str | None = None,
        ready_timeout_s: int = DEFAULT_SERVER_READY_TIMEOUT_S,
        wall_s: int | float | str | None = None,
        gpus: int | None = None,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        preferred_site: str | None = None,
        require_same_interconnect: str | None = None,
        repo_path: Path | str | None = None,
        concurrency: int | None = None,
        point_id: str | None = None,
        topology: str | None = None,
        regime: str | None = None,
    ) -> dict[str, Any]:
        """Select the best site and synchronously run a candidate benchmark."""
        return self._run_via_router(
            "run_bench_candidate",
            "submit_bench_candidate",
            "collect_bench_candidate",
            task,
            gpus=gpus,
            wall_s=wall_s,
            deployment=deployment,
            disagg_spec=disagg_spec,
            base_config_path=base_config_path,
            preferred_site=preferred_site,
            require_same_interconnect=require_same_interconnect,
            delegate_kwargs={
                "commit_sha": commit_sha,
                "runner_dir": runner_dir,
                "overlay_path": overlay_path,
                "out_dir": out_dir,
                "run_l1_logits": run_l1_logits,
                "base_config_path": base_config_path,
                "ready_timeout_s": ready_timeout_s,
                "wall_s": wall_s,
                "repo_path": repo_path,
                "concurrency": concurrency,
                "point_id": point_id,
                "topology": topology,
                "regime": regime,
            },
        )

    # ---------------------------------------------------------- profile capture
    def submit_profile_capture(
        self,
        task: Any,
        *,
        runner_dir: Path,
        out_dir: Path,
        extra_env: Mapping[str, str] | None = None,
        base_config_path: Path | str | None = None,
        ready_timeout_s: int = DEFAULT_SERVER_READY_TIMEOUT_S,
        wall_s: int | float | str | None = None,
        gpus: int | None = None,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        preferred_site: str | None = None,
        require_same_interconnect: str | None = None,
        commit_sha: str = "",
        repo_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Select the best site and submit a non-blocking profiler capture job."""
        delegate_kwargs: dict[str, Any] = {
            "runner_dir": runner_dir,
            "out_dir": out_dir,
            "extra_env": extra_env,
            "base_config_path": base_config_path,
            "ready_timeout_s": ready_timeout_s,
            "wall_s": wall_s,
        }
        if str(commit_sha or "").strip():
            delegate_kwargs["commit_sha"] = str(commit_sha).strip()
        if repo_path is not None:
            delegate_kwargs["repo_path"] = repo_path
        return self._submit_via_router(
            "submit_profile_capture",
            task,
            gpus=gpus,
            wall_s=wall_s,
            deployment=deployment,
            disagg_spec=disagg_spec,
            base_config_path=base_config_path,
            preferred_site=preferred_site,
            require_same_interconnect=require_same_interconnect,
            delegate_kwargs=delegate_kwargs,
        )

    def collect_profile_capture(
        self,
        meta: Mapping[str, Any],
        *,
        rc: int | None = None,
    ) -> dict[str, Any]:
        """Collect profiler capture outputs from the site that executed ``meta``."""
        return self._collect_via_site("collect_profile_capture", meta, rc=rc)

    def run_profile_capture(
        self,
        task: Any,
        *,
        runner_dir: Path,
        out_dir: Path,
        extra_env: Mapping[str, str] | None = None,
        base_config_path: Path | str | None = None,
        ready_timeout_s: int = DEFAULT_SERVER_READY_TIMEOUT_S,
        wall_s: int | float | str | None = None,
        gpus: int | None = None,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        preferred_site: str | None = None,
        require_same_interconnect: str | None = None,
        commit_sha: str = "",
        repo_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Select the best site and synchronously run a profiler capture job."""
        delegate_kwargs: dict[str, Any] = {
            "runner_dir": runner_dir,
            "out_dir": out_dir,
            "extra_env": extra_env,
            "base_config_path": base_config_path,
            "ready_timeout_s": ready_timeout_s,
            "wall_s": wall_s,
        }
        if str(commit_sha or "").strip():
            delegate_kwargs["commit_sha"] = str(commit_sha).strip()
        if repo_path is not None:
            delegate_kwargs["repo_path"] = repo_path
        return self._run_via_router(
            "run_profile_capture",
            "submit_profile_capture",
            "collect_profile_capture",
            task,
            gpus=gpus,
            wall_s=wall_s,
            deployment=deployment,
            disagg_spec=disagg_spec,
            base_config_path=base_config_path,
            preferred_site=preferred_site,
            require_same_interconnect=require_same_interconnect,
            delegate_kwargs=delegate_kwargs,
        )

    # ------------------------------------------------------ milestone reconcile
    def submit_milestone_reconcile(
        self,
        task: Any,
        *,
        commit_sha: str,
        runner_dir: Path,
        out_dir: Path,
        overlay_path: Path | None = None,
        base_config_path: Path | str | None = None,
        ready_timeout_s: int = DEFAULT_SERVER_READY_TIMEOUT_S,
        wall_s: int | float | str | None = None,
        gpus: int | None = None,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        preferred_site: str | None = None,
        require_same_interconnect: str | None = None,
        repo_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Select the best site and submit a non-blocking L2 milestone reconcile job."""
        delegate_kwargs: dict[str, Any] = {
            "commit_sha": commit_sha,
            "runner_dir": runner_dir,
            "out_dir": out_dir,
            "base_config_path": base_config_path,
            "ready_timeout_s": ready_timeout_s,
            "wall_s": wall_s,
        }
        if overlay_path is not None:
            delegate_kwargs["overlay_path"] = overlay_path
        if repo_path is not None:
            delegate_kwargs["repo_path"] = repo_path
        return self._submit_via_router(
            "submit_milestone_reconcile",
            task,
            gpus=gpus,
            wall_s=wall_s,
            deployment=deployment,
            disagg_spec=disagg_spec,
            base_config_path=base_config_path,
            preferred_site=preferred_site,
            require_same_interconnect=require_same_interconnect,
            delegate_kwargs=delegate_kwargs,
        )

    def collect_milestone_reconcile(
        self,
        meta: Mapping[str, Any],
        *,
        rc: int | None = None,
    ) -> dict[str, Any]:
        """Collect L2 milestone reconcile outputs from the site that executed ``meta``."""
        return self._collect_via_site("collect_milestone_reconcile", meta, rc=rc)

    def run_milestone_reconcile(
        self,
        task: Any,
        *,
        commit_sha: str,
        runner_dir: Path,
        out_dir: Path,
        overlay_path: Path | None = None,
        base_config_path: Path | str | None = None,
        ready_timeout_s: int = DEFAULT_SERVER_READY_TIMEOUT_S,
        wall_s: int | float | str | None = None,
        gpus: int | None = None,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        preferred_site: str | None = None,
        require_same_interconnect: str | None = None,
        repo_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Select the best site and synchronously run an L2 milestone reconcile job."""
        delegate_kwargs: dict[str, Any] = {
            "commit_sha": commit_sha,
            "runner_dir": runner_dir,
            "out_dir": out_dir,
            "base_config_path": base_config_path,
            "ready_timeout_s": ready_timeout_s,
            "wall_s": wall_s,
        }
        if overlay_path is not None:
            delegate_kwargs["overlay_path"] = overlay_path
        if repo_path is not None:
            delegate_kwargs["repo_path"] = repo_path
        return self._run_via_router(
            "run_milestone_reconcile",
            "submit_milestone_reconcile",
            "collect_milestone_reconcile",
            task,
            gpus=gpus,
            wall_s=wall_s,
            deployment=deployment,
            disagg_spec=disagg_spec,
            base_config_path=base_config_path,
            preferred_site=preferred_site,
            require_same_interconnect=require_same_interconnect,
            delegate_kwargs=delegate_kwargs,
        )

    # ---------------------------------------------------- poll / wait / cleanup
    def poll_job(
        self,
        task: Any,
        job_id: str,
        spool: str = "",
    ) -> JobPollResult:
        """Route a non-blocking job poll to the owning site (survives process restart)."""
        endpoint = self.resolve_site_for_job(job_id=job_id, spool=spool)
        if self._is_mount_unreachable_in_cooldown(endpoint.site_id):
            _, unavail_reason, _rem = self.router._unavailable_window_detail(endpoint.site_id)
            return JobPollResult(
                done=False,
                rc=None,
                detail=f"mount unreachable: {unavail_reason}",
            )
        eff_spool = spool.strip() if spool and spool.strip() else endpoint.resolve_spool_dir()
        try:
            return endpoint.spool_executor.poll_job(task, job_id, eff_spool)
        except OSError as exc:
            self.router._mark_mount_unreachable(endpoint.site_id, exc)
            return JobPollResult(
                done=False,
                rc=None,
                detail=f"mount unreachable: {exc}",
            )

    def wait_for_job(
        self,
        task: Any,
        meta: Mapping[str, Any],
        *,
        timeout_s: float | None = None,
    ) -> JobPollResult:
        """Wait for a submitted job on the site resolved from ``meta``."""
        endpoint = self.resolve_site_for_job(meta=meta)
        wait_fn = getattr(endpoint.spool_executor, "wait_for_job", None)
        if callable(wait_fn):
            return _call_filtered(wait_fn, task, dict(meta), timeout_s=timeout_s)
        job_id = str(meta.get("job_id") or "").strip()
        spool = str(meta.get("spool") or meta.get("spool_dir") or endpoint.resolve_spool_dir())
        return endpoint.spool_executor.poll_job(task, job_id, spool)

    def reconcile_orphaned_pending(
        self,
        active_job_ids: Collection[str],
        *,
        spool: str | None = None,
        reason: str = "orphaned pending script not tracked by any active waiting_job",
    ) -> list[str]:
        """Cancel orphaned ``pending/*.sh`` scripts across all registered sites."""
        if spool and spool.strip():
            matched_site_ids = self._resolve_sites_for_spool(spool)
            targets = (
                [self.router.get_endpoint(sid) for sid in matched_site_ids]
                if matched_site_ids
                else [self.router.endpoints[0]]
            )
        else:
            targets = list(self.router.endpoints)

        cancelled: list[str] = []
        seen: set[str] = set()
        for ep in targets:
            if self._is_mount_unreachable_in_cooldown(ep.site_id):
                continue
            site_cancelled: list[str] = []
            reconcile_fn = getattr(ep.spool_executor, "reconcile_orphaned_pending", None)
            if callable(reconcile_fn):
                try:
                    res = _call_filtered(
                        reconcile_fn,
                        active_job_ids,
                        spool=spool,
                        reason=reason,
                    )
                    if isinstance(res, Sequence) and not isinstance(res, (str, bytes)):
                        site_cancelled = [str(item) for item in res]
                except OSError as exc:
                    self.router._mark_mount_unreachable(ep.site_id, exc)
                except Exception as exc:
                    logger.warning(
                        "reconcile_orphaned_pending failed on site %s (ignored): %s",
                        ep.site_id,
                        exc,
                    )
            else:
                try:
                    local_spool = ep.resolve_local_spool_dir()
                    if local_spool is not None and (local_spool / "pending").is_dir():
                        site_cancelled = reconcile_orphaned_pending_jobs(
                            local_spool,
                            active_job_ids,
                            reason=reason,
                        )
                except OSError as exc:
                    self.router._mark_mount_unreachable(ep.site_id, exc)
                except Exception as exc:
                    logger.warning(
                        "reconcile_orphaned_pending_jobs failed on site %s (ignored): %s",
                        ep.site_id,
                        exc,
                    )
            for jid in site_cancelled:
                if jid not in seen:
                    seen.add(jid)
                    cancelled.append(jid)
        return cancelled

    def _reclaim_idle_for_endpoint(
        self,
        ep: SiteEndpoint,
        *,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        reclaimed_events: list[dict[str, Any]] = []
        sup_reclaim = (
            getattr(ep.lease_supervisor, "reclaim_idle_leases", None)
            if ep.lease_supervisor is not None
            else None
        )
        if callable(sup_reclaim):
            try:
                raw_list = _call_filtered(sup_reclaim, now=now)
            except Exception as exc:
                logger.warning("reclaim_idle_leases failed on site %s: %s", ep.site_id, exc)
                return reclaimed_events
            if isinstance(raw_list, Sequence) and not isinstance(raw_list, (str, bytes)):
                for item in raw_list:
                    reclaimed_events.append(_normalize_lease_decision(item, ep))
            return reclaimed_events

        exec_reclaim = getattr(ep.spool_executor, "reclaim_idle_leases", None)
        if callable(exec_reclaim):
            try:
                raw_list = _call_filtered(exec_reclaim, now=now)
            except Exception as exc:
                logger.warning("reclaim_idle_leases failed on site %s: %s", ep.site_id, exc)
                return reclaimed_events
            if isinstance(raw_list, Sequence) and not isinstance(raw_list, (str, bytes)):
                for item in raw_list:
                    reclaimed_events.append(_normalize_lease_decision(item, ep))
            return reclaimed_events

        if ep.lease_spec is None:
            return reclaimed_events
        local_spool = ep.resolve_local_spool_dir()
        if local_spool is None:
            return reclaimed_events
        try:
            site_reclaimed = lease_reclaim_idle_leases(
                ep.lease_spec,
                local_spool,
                idle_since=self._site_idle_since.setdefault(ep.site_id, {}),
                broker_backend=ep.broker_backend,
                now=now,
            )
        except Exception as exc:
            logger.warning("reclaim_idle_leases failed on site %s: %s", ep.site_id, exc)
            return reclaimed_events
        for item in site_reclaimed:
            reclaimed_events.append(_normalize_lease_decision(item, ep))
        return reclaimed_events

    def reclaim_idle_leases(
        self,
        *,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        """Reclaim idle leases across all configured sites and return normalized events."""
        reclaimed_events: list[dict[str, Any]] = []
        for ep in self.router.endpoints:
            if self._is_mount_unreachable_in_cooldown(ep.site_id, now=now):
                continue
            reclaimed_events.extend(self._reclaim_idle_for_endpoint(ep, now=now))
        return reclaimed_events

    def _apply_lease_decision(
        self,
        ep: SiteEndpoint,
        raw: Any,
        *,
        now_ts: float,
    ) -> dict[str, Any]:
        normalized = _normalize_lease_decision(raw, ep)
        act_upper = str(normalized.get("action") or "").strip().upper()
        if act_upper == "MAINTENANCE_BLOCKED":
            with self._lock:
                self._queue_failover_sites.discard(ep.site_id)
            self.router.mark_site_unavailable(
                ep.site_id,
                reason=str(normalized.get("reason") or "site blocked by maintenance reservation"),
                now=now_ts,
            )
        elif act_upper == "QUEUE_FAILOVER":
            with self._lock:
                self._queue_failover_sites.add(ep.site_id)
            self.router.mark_site_unavailable(
                ep.site_id,
                reason=str(
                    normalized.get("reason")
                    or "pending lease(s) starved with healthy peer site available"
                ),
                ttl_s=DEFAULT_PENDING_QUEUE_FAILOVER_COOLDOWN_S,
                now=now_ts,
                persist=False,
            )
        elif act_upper == "SITE_UNREACHABLE":
            with self._lock:
                self._queue_failover_sites.discard(ep.site_id)
            self.router.mark_site_unavailable(
                ep.site_id,
                reason=str(normalized.get("reason") or "spool mount unreachable"),
                ttl_s=DEFAULT_MOUNT_UNREACHABLE_TTL_S,
                now=now_ts,
                persist=False,
            )
        elif act_upper in ("PROVISIONED", "ALREADY_PENDING"):
            with self._lock:
                self._queue_failover_sites.discard(ep.site_id)
            self.router.clear_site_unavailable(ep.site_id)
        return normalized

    def ensure_capacity_for_all_sites(
        self,
        *,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        """Invoke idle lease reclaim and demand-driven provisioning on every site."""
        decisions: list[dict[str, Any]] = []
        now_ts = float(self.router._clock()) if now is None else float(now)
        for ep in self.router.endpoints:
            try:
                if self.router.is_site_unavailable(ep.site_id, now=now_ts):
                    self._invalidate_site_compute_runtime(ep.site_id)
                    _, unavail_reason, remaining_s = self.router._unavailable_window_detail(
                        ep.site_id, now=now_ts
                    )
                    is_mount_unavail = unavail_reason.lower().startswith("spool mount unreachable")
                    if is_mount_unavail:
                        decisions.append(
                            {
                                "action": "SITE_UNREACHABLE",
                                "site_id": ep.site_id,
                                "interconnect_class": ep.interconnect_class,
                                "job_id": "",
                                "nodes": 0,
                                "wall_time": "",
                                "reason": (
                                    f"{unavail_reason}; cooldown active ({remaining_s:.0f}s remaining)"
                                ),
                                "pending_jobs": [],
                            }
                        )
                        continue
                    with self._lock:
                        is_queue_failover = (
                            ep.site_id in self._queue_failover_sites
                            or _is_queue_failover_unavailable_reason(unavail_reason)
                        )
                    reclaimed_events = self._reclaim_idle_for_endpoint(ep, now=now)
                    failed_over_ids: list[str] = []
                    preserve_pending_for_remaining = (
                        is_queue_failover and "preserved pending jobs" in unavail_reason.lower()
                    )
                    try:
                        local_spool = ep.resolve_local_spool_dir()
                        if local_spool is not None and not preserve_pending_for_remaining:
                            local_summary = _inspect_local_watchers(
                                local_spool,
                                now=now_ts,
                                stale_s=self.router.watcher_stale_s,
                                default_remaining_s=float(ep.max_wall_s),
                            )
                            if local_summary.alive_watchers == 0:
                                failed_over_ids = failover_pending_jobs_for_maintenance(
                                    local_spool,
                                    reason=(
                                        PENDING_QUEUE_FAILOVER_REASON
                                        if is_queue_failover
                                        else MAINTENANCE_BLOCKED_REASON
                                    ),
                                    detail=unavail_reason
                                    or (
                                        "pending queue failover cooldown active"
                                        if is_queue_failover
                                        else "site blocked by maintenance reservation"
                                    ),
                                )
                    except OSError as exc:
                        self.router._mark_mount_unreachable(ep.site_id, exc, now=now_ts)
                        unavail_dec: dict[str, Any] = {
                            "action": "SITE_UNREACHABLE",
                            "site_id": ep.site_id,
                            "interconnect_class": ep.interconnect_class,
                            "job_id": "",
                            "nodes": 0,
                            "wall_time": "",
                            "reason": (
                                f"spool mount unreachable ({exc}); "
                                f"cooldown active ({remaining_s:.0f}s remaining)"
                            ),
                            "pending_jobs": [],
                        }
                        if reclaimed_events:
                            unavail_dec["reclaimed"] = reclaimed_events
                        decisions.append(unavail_dec)
                        continue

                    cooldown_label = (
                        "queue failover cooldown active"
                        if is_queue_failover
                        else "maintenance cooldown active"
                    )
                    reason_parts = [
                        f"{cooldown_label} ({remaining_s:.0f}s remaining)",
                        "skipped lease provisioning",
                    ]
                    if unavail_reason:
                        reason_parts.append(unavail_reason)
                    if failed_over_ids:
                        reason_parts.append(
                            f"failed over {len(failed_over_ids)} pending job(s) "
                            f"(rc={RC_MAINTENANCE_BLOCKED}): {', '.join(failed_over_ids)}"
                        )
                    cooldown_decision: dict[str, Any] = {
                        "action": "QUEUE_FAILOVER" if is_queue_failover else "MAINTENANCE_BLOCKED",
                        "site_id": ep.site_id,
                        "interconnect_class": ep.interconnect_class,
                        "job_id": "",
                        "nodes": 0,
                        "wall_time": "",
                        "reason": "; ".join(reason_parts),
                        "pending_jobs": failed_over_ids,
                    }
                    if reclaimed_events:
                        cooldown_decision["reclaimed"] = reclaimed_events
                    decisions.append(cooldown_decision)
                    continue

                with self._lock:
                    self._queue_failover_sites.discard(ep.site_id)

                self._ensure_site_compute_runtime_fresh(ep, now=now_ts)
                if self.router.is_site_unavailable(ep.site_id, now=now_ts):
                    _, unavail_reason, _rem = self.router._unavailable_window_detail(
                        ep.site_id, now=now_ts
                    )
                    decisions.append(
                        {
                            "action": "SITE_UNREACHABLE",
                            "site_id": ep.site_id,
                            "interconnect_class": ep.interconnect_class,
                            "job_id": "",
                            "nodes": 0,
                            "wall_time": "",
                            "reason": unavail_reason or "spool mount unreachable",
                            "pending_jobs": [],
                        }
                    )
                    continue

                healthy_site_ids = [
                    other.site_id
                    for other in self.router.endpoints
                    if not self.router.is_site_unavailable(other.site_id, now=now_ts)
                    and not (
                        (other_snap := self.router.cached_snapshot(other.site_id)) is not None
                        and (other_snap.maintenance_blocked or not other_snap.healthy)
                    )
                ]
                has_healthy_peer = any(sid != ep.site_id for sid in healthy_site_ids)

                sup_ensure = (
                    getattr(ep.lease_supervisor, "ensure_capacity_for_pending", None)
                    if ep.lease_supervisor is not None
                    else None
                )
                if callable(sup_ensure):
                    try:
                        raw = _call_filtered(
                            sup_ensure,
                            max_wall_s=ep.max_wall_s,
                            max_nodes=ep.max_nodes,
                            max_concurrent_leases=ep.max_concurrent_leases,
                            now=now,
                            has_healthy_peer_site=has_healthy_peer,
                            exclude_nodes_fn=self.exclude_nodes_fn,
                            site_id=ep.site_id,
                        )
                        decisions.append(self._apply_lease_decision(ep, raw, now_ts=now_ts))
                    except OSError as exc:
                        self.router._mark_mount_unreachable(ep.site_id, exc, now=now_ts)
                        decisions.append(
                            {
                                "action": "SITE_UNREACHABLE",
                                "site_id": ep.site_id,
                                "interconnect_class": ep.interconnect_class,
                                "job_id": "",
                                "nodes": 0,
                                "wall_time": "",
                                "error": str(exc),
                                "reason": f"spool mount unreachable ({exc})",
                            }
                        )
                    except Exception as exc:
                        logger.warning(
                            "ensure_capacity_for_pending failed on site %s: %s", ep.site_id, exc
                        )
                        decisions.append(
                            {
                                "action": "NOOP",
                                "site_id": ep.site_id,
                                "interconnect_class": ep.interconnect_class,
                                "error": str(exc),
                                "reason": (
                                    f"ensure_capacity_for_pending failed on {ep.site_id}: {exc}"
                                ),
                            }
                        )
                    continue

                exec_ensure = getattr(ep.spool_executor, "ensure_capacity_for_pending", None)
                if callable(exec_ensure):
                    try:
                        raw = _call_filtered(
                            exec_ensure,
                            now=now,
                            has_healthy_peer_site=has_healthy_peer,
                            exclude_nodes_fn=self.exclude_nodes_fn,
                            site_id=ep.site_id,
                        )
                        decisions.append(self._apply_lease_decision(ep, raw, now_ts=now_ts))
                    except OSError as exc:
                        self.router._mark_mount_unreachable(ep.site_id, exc, now=now_ts)
                        decisions.append(
                            {
                                "action": "SITE_UNREACHABLE",
                                "site_id": ep.site_id,
                                "interconnect_class": ep.interconnect_class,
                                "job_id": "",
                                "nodes": 0,
                                "wall_time": "",
                                "error": str(exc),
                                "reason": f"spool mount unreachable ({exc})",
                            }
                        )
                    except Exception as exc:
                        logger.warning(
                            "ensure_capacity_for_pending failed on site %s: %s", ep.site_id, exc
                        )
                        decisions.append(
                            {
                                "action": "NOOP",
                                "site_id": ep.site_id,
                                "interconnect_class": ep.interconnect_class,
                                "error": str(exc),
                                "reason": (
                                    f"ensure_capacity_for_pending failed on {ep.site_id}: {exc}"
                                ),
                            }
                        )
                    continue

                if ep.lease_spec is None:
                    continue

                local_spool = ep.resolve_local_spool_dir()
                if local_spool is None:
                    decisions.append(
                        {
                            "action": "NOOP",
                            "site_id": ep.site_id,
                            "interconnect_class": ep.interconnect_class,
                            "reason": f"local spool mount unavailable for site {ep.site_id}",
                        }
                    )
                    continue

                remote_spool = ep.resolve_spool_dir()
                entry_script = ep.session_entry_script or (
                    f"{remote_spool}/session_entry.sh" if remote_spool else ""
                )
                eff_lease_spec = _merge_dynamic_exclude_nodes(
                    ep.lease_spec,
                    self.exclude_nodes_fn,
                    site_id=ep.site_id,
                )
                try:
                    raw = _call_filtered(
                        self._lease_ensure_fn,
                        eff_lease_spec,
                        local_spool,
                        broker_backend=ep.broker_backend,
                        session_entry_script=entry_script,
                        max_wall_s=ep.max_wall_s,
                        max_nodes=ep.max_nodes,
                        max_concurrent_leases=ep.max_concurrent_leases,
                        idle_since=self._site_idle_since.setdefault(ep.site_id, {}),
                        pending_first_seen=self._site_pending_first_seen.setdefault(ep.site_id, {}),
                        has_healthy_peer_site=has_healthy_peer,
                        now=now,
                        exclude_nodes_fn=self.exclude_nodes_fn,
                        site_id=ep.site_id,
                    )
                    decisions.append(self._apply_lease_decision(ep, raw, now_ts=now_ts))
                except OSError as exc:
                    self.router._mark_mount_unreachable(ep.site_id, exc, now=now_ts)
                    decisions.append(
                        {
                            "action": "SITE_UNREACHABLE",
                            "site_id": ep.site_id,
                            "interconnect_class": ep.interconnect_class,
                            "job_id": "",
                            "nodes": 0,
                            "wall_time": "",
                            "error": str(exc),
                            "reason": f"spool mount unreachable ({exc})",
                        }
                    )
                except Exception as exc:
                    logger.warning(
                        "ensure_capacity_for_pending failed on site %s: %s", ep.site_id, exc
                    )
                    decisions.append(
                        {
                            "action": "NOOP",
                            "site_id": ep.site_id,
                            "interconnect_class": ep.interconnect_class,
                            "error": str(exc),
                            "reason": f"ensure_capacity_for_pending failed on {ep.site_id}: {exc}",
                        }
                    )
            except OSError as exc:
                self.router._mark_mount_unreachable(ep.site_id, exc, now=now_ts)
                decisions.append(
                    {
                        "action": "SITE_UNREACHABLE",
                        "site_id": ep.site_id,
                        "interconnect_class": ep.interconnect_class,
                        "job_id": "",
                        "nodes": 0,
                        "wall_time": "",
                        "error": str(exc),
                        "reason": f"spool mount unreachable ({exc})",
                    }
                )
        return decisions

    def ensure_capacity_for_pending(
        self,
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Run lease reclaim and capacity checks across all sites and return the top event.

        Returns a dict directly compatible with ``PerfGraphOrchestrator`` ``on_lease_tick``
        (prioritizing ``PROVISIONED`` > ``EXCEEDS_MAX_WALL`` > ``MAINTENANCE_BLOCKED`` >
        ``RECLAIMED`` > ``ALREADY_PENDING`` > ``NOOP`` with ``site_id`` and
        ``interconnect_class`` attached for ``milestones.jsonl``), while preserving every
        site's decision under ``site_decisions``.
        """
        decisions = self.ensure_capacity_for_all_sites(now=now)
        if not decisions:
            return {
                "action": "NOOP",
                "site_id": "",
                "interconnect_class": "",
                "reason": "no site lease provisioner configured",
                "site_decisions": [],
            }

        def _priority_key(item: tuple[int, dict[str, Any]]) -> tuple[int, int]:
            idx, dec = item
            act = str(dec.get("action") or "NOOP").strip().upper()
            return (_LEASE_ACTION_PRIORITY.get(act, 0), -idx)

        _, winner = max(enumerate(decisions), key=_priority_key)
        summary = dict(winner)
        summary["site_decisions"] = decisions
        return summary


__all__ = [
    "DEFAULT_MAINTENANCE_MAX_COOLDOWN_S",
    "DEFAULT_MAINTENANCE_UNAVAILABLE_TTL_S",
    "DEFAULT_MIN_PROBE_INTERVAL_S",
    "DEFAULT_MOUNT_UNREACHABLE_TTL_S",
    "DEFAULT_PENDING_QUEUE_FAILOVER_COOLDOWN_S",
    "DEFAULT_UNHEALTHY_FAILURE_THRESHOLD",
    "DEFAULT_WATCHER_HANDOVER_MARGIN_S",
    "MAINTENANCE_BACKOFF_SCHEDULE_S",
    "MAINTENANCE_NODE_STATES",
    "MAINTENANCE_REASON_TOKENS",
    "NON_SCHEDULABLE_PENDING_REASONS",
    "SITE_MAINTENANCE_FILENAME",
    "AdaptiveSiteRouter",
    "MultiSiteSpoolExecutor",
    "SiteEndpoint",
    "SiteQueueSnapshot",
    "SiteSelection",
    "SiteSelectionTier",
    "is_maintenance_reason",
    "parse_sinfo_squeue_snapshot",
]
