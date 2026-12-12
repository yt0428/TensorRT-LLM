# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Outer Slurm lease bridge over inner ``session_spool`` schedulers.

Implements a two-layer Slurm compute orchestration model:

- :class:`LeaseSpec` / :class:`LeaseState`: explicit allocation contract and crash-safe
  ``lease_state.json`` ledger (persisting ``attempt_id`` before any ``sbatch`` mutation).
- :func:`render_slurm_lease_sbatch`: generates Pyxis/Enroot ``sbatch`` scripts with
  explicit ``--gres=gpu:<N>`` and ``--time``, optional mount validation for shared scratch
  storage (configured via ``LeaseSpec.scratch_mount`` or ``PERFOPT_SCRATCH_MOUNT``) and
  persistent AutoTuner/Triton/FlashInfer caches, ``session_entry.sh`` launch inside the
  container (plus optional multi-node ``session_lead.sh`` outside), inherited
  ``CUDA_VISIBLE_DEVICES`` preservation, and stop-marker graceful exit.
- :class:`LeaseSupervisor`: pure decision engine with injectable command runner (defaulting
  to an optional ``PERFOPT_SLURM_HELPER`` SSH wrapper or direct local Slurm commands) that
  inspects Slurm state + :func:`check_session_ending` and decides
  ``NOOP | SUBMIT_SUCCESSOR | RECOVER_STALE | RELEASE_EXPIRED``.
"""

from __future__ import annotations

import base64
import errno
import json
import logging
import math
import os
import re
import shlex
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

from ..spec.site_schema import (
    DEFAULT_IDLE_RELEASE_MULTINODE_S,
    DEFAULT_IDLE_RELEASE_SINGLENODE_S,
    DEFAULT_MAX_CONCURRENT_LEASES,
    MULTI_NODE_MODES,
    STORAGE_MODES,
    AccessSpec,
    MultiNodeMode,
    normalize_autotuner_cache_path,
)
from .spool_adapter import DEFAULT_WATCHER_STALE_S, SessionHealthStatus, check_session_ending

logger = logging.getLogger(__name__)

LeaseRole = Literal["bench", "dev", "any"]
LeaseAction = Literal["NOOP", "SUBMIT_SUCCESSOR", "RECOVER_STALE", "RELEASE_EXPIRED", "RECLAIMED"]
LeaseDemandAction = Literal[
    "NOOP",
    "PROVISIONED",
    "ALREADY_PENDING",
    "EXCEEDS_MAX_WALL",
    "RECLAIMED",
    "MAINTENANCE_BLOCKED",
    "QUEUE_FAILOVER",
    "SITE_UNREACHABLE",
]

MOUNT_UNREACHABLE_ERRNOS: frozenset[int] = frozenset(
    err
    for err in (
        getattr(errno, "EIO", None),
        getattr(errno, "ENOTCONN", None),
        getattr(errno, "ESTALE", None),
    )
    if err is not None
)


def _is_mount_unreachable_oserror(exc: OSError) -> bool:
    return exc.errno in MOUNT_UNREACHABLE_ERRNOS


#: Case-insensitive substrings in Slurm pending reasons indicating maintenance/partition outage.
MAINTENANCE_REASON_TOKENS: tuple[str, ...] = (
    "reserved for maintenance",
    "maintenance",
    "partitiondown",
    "partitioninactive",
)

_SHORT_SLURM_STATES: dict[str, str] = {
    "PD": "PENDING",
    "R": "RUNNING",
    "CF": "CONFIGURING",
    "CG": "COMPLETING",
    "CD": "COMPLETED",
    "CA": "CANCELLED",
    "F": "FAILED",
    "TO": "TIMEOUT",
    "NF": "NODE_FAIL",
    "PR": "PREEMPTED",
    "OOM": "OUT_OF_MEMORY",
    "DL": "DEADLINE",
    "BF": "BOOT_FAIL",
}


def is_maintenance_reason(raw_reason: str) -> bool:
    """Return True when a Slurm pending reason indicates a maintenance or partition outage."""
    low = str(raw_reason or "").strip().lower()
    if not low:
        return False
    return any(token in low for token in MAINTENANCE_REASON_TOKENS)


VALID_LEASE_ROLES: frozenset[str] = frozenset({"bench", "dev", "any"})
ACTIVE_SLURM_STATES: frozenset[str] = frozenset({"PENDING", "CONFIGURING", "RUNNING", "COMPLETING"})
QUEUED_SLURM_STATES: frozenset[str] = frozenset({"PENDING", "CONFIGURING"})
TERMINAL_SLURM_STATES: frozenset[str] = frozenset(
    {
        "COMPLETED",
        "TIMEOUT",
        "FAILED",
        "CANCELLED",
        "NODE_FAIL",
        "PREEMPTED",
        "OUT_OF_MEMORY",
        "DEADLINE",
        "BOOT_FAIL",
        "NOT_FOUND",
    }
)

ENV_SLURM_HELPER = "PERFOPT_SLURM_HELPER"
ENV_SLURM_HELPER_ARGS = "PERFOPT_SLURM_HELPER_ARGS"
ENV_SLURM_PYTHON = "PERFOPT_SLURM_PYTHON"
ENV_SCRATCH_MOUNT = "PERFOPT_SCRATCH_MOUNT"
ENV_BROKER_CLI = "PERFOPT_BROKER_CLI"
ENV_BROKER_ARGS = "PERFOPT_BROKER_ARGS"
ENV_BROKER_CLUSTER = "PERFOPT_BROKER_CLUSTER"
ENV_BROKER_HEAD_NODE_ENV = "PERFOPT_BROKER_HEAD_NODE_ENV"
DEFAULT_BROKER_CLI = "slurm-broker"
DEFAULT_HEAD_NODE_ENV = "PERFOPT_HEAD_NODE"
BROKER_BUSY_RC = 5
DEFAULT_BROKER_BUSY_RETRY_DELAYS_S: tuple[float, ...] = (2.0, 4.0, 6.0)
BROKER_INDETERMINATE_RC = 7
MIN_BROKER_STEPS = 2
MAX_BROKER_STEPS = 8
DEFAULT_SCRATCH_MOUNT = ""
DEFAULT_SLURM_TIMEOUT_S = 60
DEFAULT_DEMAND_HANDOVER_MARGIN_S = 120
DEFAULT_STALLED_IDLE_WITH_PENDING_S: float = 600.0
DEFAULT_PENDING_QUEUE_FAILOVER_S: float = 2700.0
DEFAULT_MAINTENANCE_COOLDOWN_S: float = 600.0
DEFAULT_MAINTENANCE_MAX_COOLDOWN_S: float = 3600.0
MAINTENANCE_BACKOFF_SCHEDULE_S: tuple[float, ...] = (600.0, 1800.0, 3600.0)
_MAINTENANCE_BACKOFF_MULTIPLIERS: tuple[float, ...] = (1.0, 3.0, 6.0)
SITE_MAINTENANCE_FILENAME: str = ".site_maintenance.json"
SUBMITTED_LEASES_FILENAME: str = ".submitted_leases.json"
RC_MAINTENANCE_BLOCKED: int = 75
MAINTENANCE_BLOCKED_REASON: str = "maintenance_blocked"
PENDING_QUEUE_FAILOVER_REASON: str = "pending_queue_failover"
SHORT_MULTINODE_WALL_THRESHOLD_S = 3600
SHORT_MULTINODE_LEASE_MIN_WALL_S = 3600
SHORT_MULTINODE_LEASE_BUFFER_S = 1800
LEASE_STATE_FILENAME = "lease_state.json"
_SPOOL_HEADER_SCAN_LINES = 64
_DEFAULT_IDLE_SINCE_BY_SPOOL: dict[str, dict[str, float]] = {}
_DEFAULT_ZERO_RUNNING_SINCE_BY_SPOOL: dict[str, dict[str, float]] = {}
_DEFAULT_PENDING_FIRST_SEEN_BY_SPOOL: dict[str, dict[str, float]] = {}
_LEASE_DURATION_UNIT_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)\s*([smhd])$", re.IGNORECASE)
_LEASE_DURATION_HMS_RE = re.compile(r"^(?:(\d+)-)?(\d+):(\d{1,2})(?::(\d{1,2}))?$")
_JOB_NAME_NODES_RE = re.compile(r"-(\d+)n(?:-|$)", re.IGNORECASE)
_NODELIST_EMPTY_TOKENS: frozenset[str] = frozenset(
    {"", "none", "n/a", "null", "(null)", "-", "unknown"}
)
_NODELIST_BRACKET_RE = re.compile(r"\[([^\[\]]*)\]")

_TRANSPORT_ERROR_PATTERNS: tuple[str, ...] = (
    "connection reset",
    "connection closed",
    "controlmaster",
    "broken pipe",
    "timed out",
    "permission denied",
    "could not resolve hostname",
    "no route to host",
    "kex_exchange_identification",
    "ssh:",
    "unable to contact slurm controller",
)

_BROKER_TRANSIENT_PATTERNS: tuple[str, ...] = (
    *_TRANSPORT_ERROR_PATTERNS,
    "disconnected",
    "tunnel",
    "rate_limit",
    "rate limit",
    "busy",
    "indeterminate",
    "slurm_timeout",
    "session unavailable",
)

_BROKER_ALLOWED_EXTRA_FLAGS: frozenset[str] = frozenset(
    {
        "--segment",
        "--nice",
        "--idle-exempt-mins",
        "--idle-exempt-reason",
    }
)
_BROKER_SUBMIT_STEPS_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--segment",
        "--idle-exempt-mins",
        "--idle-exempt-reason",
        "--dependency",
    }
)
_BROKER_SUBMIT_STEPS_BOOL_FLAGS: frozenset[str] = frozenset({"--exclusive"})
_SAFE_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_BROKER_JOB_ID_RE = re.compile(
    r"(?:job[_\s-]?id|submitted\s+batch\s+job)\s*[:=#]?\s*(\d+)", re.IGNORECASE
)
_BROKER_STATE_KV_RE = re.compile(r"\b(?:JobState|job_state|State|state)\s*[:=]\s*([A-Za-z_]+)")
_PYTHON_BIN_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?$", re.IGNORECASE)
_SECRET_VALUE_RE = re.compile(
    r"(?i)(\b(?:[A-Za-z0-9_]*_)?(?:bearer|token|password|passwd|secret|"
    r"api[_-]?key|authorization|cookie)\b\s*(?:[:=]\s*|\s+))([^\s,;\"']+)"
)
_JWT_RE = re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?:\.[A-Za-z0-9_-]*)?")


def split_helper_cmd(helper_cmd: Sequence[str]) -> tuple[str, str, tuple[str, ...]]:
    """Split a generic ``access.helper_cmd`` argv into ``(helper_python, helper_script, extra_args)``."""
    tokens = [str(tok).strip() for tok in helper_cmd if str(tok).strip()]
    if not tokens:
        return "", "", ()
    first_name = Path(tokens[0]).name
    if _PYTHON_BIN_RE.match(first_name) and len(tokens) >= 2:
        return tokens[0], tokens[1], tuple(tokens[2:])
    return "", tokens[0], tuple(tokens[1:])


def _sanitize_access_error(text: str, *, max_len: int = 240) -> str:
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return ""
    cleaned = _JWT_RE.sub("<redacted>", cleaned)
    cleaned = _SECRET_VALUE_RE.sub(r"\1<redacted>", cleaned)
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3] + "..."
    return cleaned


def default_slurm_helper() -> str:
    """Return the configured Slurm SSH helper script path from ``PERFOPT_SLURM_HELPER``."""
    return os.environ.get(ENV_SLURM_HELPER, "").strip()


def default_slurm_helper_args() -> tuple[str, ...]:
    """Return extra CLI arguments for ``PERFOPT_SLURM_HELPER`` from ``PERFOPT_SLURM_HELPER_ARGS``."""
    raw = os.environ.get(ENV_SLURM_HELPER_ARGS, "").strip()
    if not raw:
        return ()
    return tuple(shlex.split(raw))


def default_slurm_python() -> str:
    """Return the Python binary for ``PERFOPT_SLURM_HELPER`` (default ``python3``)."""
    return os.environ.get(ENV_SLURM_PYTHON, "").strip() or "python3"


def default_scratch_mount() -> str:
    """Return the default shared scratch mount from ``PERFOPT_SCRATCH_MOUNT`` (default empty)."""
    return os.environ.get(ENV_SCRATCH_MOUNT, "").strip()


def default_broker_cli() -> str:
    """Return the configured Slurm broker CLI command from ``PERFOPT_BROKER_CLI``."""
    return os.environ.get(ENV_BROKER_CLI, "").strip()


def default_broker_args() -> tuple[str, ...]:
    """Return extra prefix arguments for the Slurm broker CLI from ``PERFOPT_BROKER_ARGS``."""
    raw = os.environ.get(ENV_BROKER_ARGS, "").strip()
    if not raw:
        return ()
    return tuple(shlex.split(raw))


def default_broker_head_node_env() -> str:
    """Return the head-node rendezvous env var name (from ``PERFOPT_BROKER_HEAD_NODE_ENV``)."""
    raw = os.environ.get(ENV_BROKER_HEAD_NODE_ENV, "").strip()
    if not raw:
        return DEFAULT_HEAD_NODE_ENV
    if not _SAFE_ENV_NAME_RE.match(raw):
        raise ValueError(f"invalid {ENV_BROKER_HEAD_NODE_ENV} identifier: {raw!r}")
    return raw


def is_enroot_registry_uri(image: str) -> bool:
    """Return True if ``image`` is an Enroot/Pyxis registry URI rather than a host file path."""
    cleaned = image.strip()
    if not cleaned or cleaned.startswith("/"):
        return False
    if cleaned.startswith("docker://") or "#" in cleaned:
        return True
    if "/" in cleaned:
        first_seg = cleaned.split("/", 1)[0]
        if "." in first_seg or ":" in first_seg or first_seg == "localhost":
            return True
    return False


def normalize_enroot_image(image: str) -> str:
    """Idempotently normalize Enroot registry URIs (``docker://host/repo`` -> ``docker://host#repo``)."""
    cleaned = image.strip()
    if not cleaned or cleaned.startswith("/"):
        return cleaned
    if "#" in cleaned:
        return cleaned
    if cleaned.startswith("docker://"):
        rest = cleaned[len("docker://") :]
        if "/" in rest:
            host, path = rest.split("/", 1)
            return f"docker://{host}#{path}"
        return cleaned
    if "/" in cleaned:
        host, path = cleaned.split("/", 1)
        if "." in host or ":" in host or host == "localhost":
            return f"{host}#{path}"
    return cleaned


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _new_attempt_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"att-{stamp}-{uuid.uuid4().hex[:8]}"


def _write_text_atomic(path: Path, text: str, *, mode: int = 0o644) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(staging, mode)
        os.replace(staging, path)
    finally:
        try:
            staging.unlink(missing_ok=True)
        except OSError:
            pass
    return path


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    return _write_text_atomic(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _mount_covers(existing_mounts: Sequence[str], target_path: str) -> bool:
    norm_target = os.path.normpath(target_path)
    for spec in existing_mounts:
        src = spec.split(":", 1)[0].strip()
        if not src:
            continue
        norm_src = os.path.normpath(src)
        if norm_target == norm_src or norm_target.startswith(norm_src.rstrip("/") + "/"):
            return True
    return False


def _split_node_list_str(raw: str) -> list[str]:
    """Split a comma-separated Slurm node list while preserving commas inside ``[...]``."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in raw:
        if ch == "[":
            depth += 1
            buf.append(ch)
        elif ch == "]":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            token = "".join(buf).strip()
            if token:
                parts.append(token)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _normalize_exclude_nodes(raw: Any) -> tuple[str, ...]:
    """Normalize excluded node names from a string, comma-separated string, or sequence."""
    if raw is None:
        return ()
    tokens: list[str] = []
    if isinstance(raw, str):
        tokens.extend(_split_node_list_str(raw))
    elif isinstance(raw, (list, tuple, set, frozenset)):
        for item in raw:
            if item is None:
                continue
            tokens.extend(_split_node_list_str(str(item)))
    else:
        tokens.extend(_split_node_list_str(str(raw)))
    out: list[str] = []
    seen: set[str] = set()
    for node in tokens:
        if node and node not in seen:
            seen.add(node)
            out.append(node)
    return tuple(out)


def _merge_dynamic_exclude_nodes(
    spec: LeaseSpec,
    exclude_nodes_fn: Callable[[str], Sequence[str]] | None,
    *,
    site_id: str = "",
) -> LeaseSpec:
    """Return ``spec`` augmented with dynamic excluded nodes resolved for ``site_id``."""
    if exclude_nodes_fn is None:
        return spec
    target_site = str(site_id or spec.cluster or "").strip()
    try:
        dynamic_raw = exclude_nodes_fn(target_site)
    except Exception as exc:
        logger.warning(
            "exclude_nodes_fn(%r) failed (continuing with static exclude_nodes): %s",
            target_site,
            exc,
        )
        return spec
    dynamic_nodes = _normalize_exclude_nodes(dynamic_raw)
    if not dynamic_nodes:
        return spec
    merged = _normalize_exclude_nodes((*spec.exclude_nodes, *dynamic_nodes))
    if merged == spec.exclude_nodes:
        return spec
    return replace(spec, exclude_nodes=merged)


@dataclass(frozen=True)
class LeaseSpec:
    """Static allocation contract for an outer Slurm compute lease."""

    cluster: str = "slurm"
    role: LeaseRole = "bench"
    spool: str = ""
    nodes: int = 1
    gpus_per_node: int = 4
    partition: str = "general"
    account: str = ""
    qos: str = ""
    constraint: str = ""
    wall_time: str = "04:00:00"
    container_image: str = ""
    mounts: tuple[str, ...] = ()
    autotuner_cache_dir: str = ""
    triton_cache_dir: str = ""
    flashinfer_cache_dir: str = ""
    scratch_mount: str = DEFAULT_SCRATCH_MOUNT
    container_workdir: str = ""
    container_name: str = ""
    exclude_nodes: tuple[str, ...] = ()
    exclusive: bool | None = None
    cpus_per_task: int | None = None
    mem: str = ""
    extra_sbatch_args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    job_name: str = ""
    use_gres: bool = True
    segment: int | None = None
    use_segment: bool = False
    helper_extra_args: tuple[str, ...] = ()
    storage_mode: str = "node_local"
    multi_node_mode: MultiNodeMode = "auto"
    step_args: tuple[str, ...] = ()
    helper_cmd: tuple[str, ...] = ()
    helper_python: str = ""
    helper_script: str = ""
    max_concurrent_leases: int = DEFAULT_MAX_CONCURRENT_LEASES
    idle_release_multinode_s: float = DEFAULT_IDLE_RELEASE_MULTINODE_S
    idle_release_singlenode_s: float = DEFAULT_IDLE_RELEASE_SINGLENODE_S

    def __post_init__(self) -> None:
        object.__setattr__(self, "exclude_nodes", _normalize_exclude_nodes(self.exclude_nodes))
        if self.role not in VALID_LEASE_ROLES:
            raise ValueError(
                f"invalid lease role {self.role!r}; expected one of {sorted(VALID_LEASE_ROLES)}"
            )
        if self.nodes < 1:
            raise ValueError(f"nodes must be >= 1, got {self.nodes}")
        if self.gpus_per_node < 0:
            raise ValueError(f"gpus_per_node must be >= 0, got {self.gpus_per_node}")
        if not self.wall_time or not str(self.wall_time).strip():
            raise ValueError("wall_time must be explicitly specified (no implicit DefaultTime)")
        if self.storage_mode not in STORAGE_MODES:
            raise ValueError(
                f"invalid storage_mode {self.storage_mode!r}; expected one of {STORAGE_MODES}"
            )
        if (
            not isinstance(self.multi_node_mode, str)
            or self.multi_node_mode not in MULTI_NODE_MODES
        ):
            raise ValueError(
                f"invalid multi_node_mode {self.multi_node_mode!r}; "
                f"expected one of {MULTI_NODE_MODES}"
            )
        if self.segment is not None and (
            isinstance(self.segment, bool) or not isinstance(self.segment, int) or self.segment < 1
        ):
            raise ValueError(f"segment must be an integer >= 1, got {self.segment!r}")
        if not isinstance(self.use_segment, bool):
            raise ValueError(f"use_segment must be a bool, got {self.use_segment!r}")
        if (
            isinstance(self.max_concurrent_leases, bool)
            or not isinstance(self.max_concurrent_leases, int)
            or self.max_concurrent_leases < 1
        ):
            raise ValueError(
                f"max_concurrent_leases must be an integer >= 1, got {self.max_concurrent_leases!r}"
            )
        for field_name in ("idle_release_multinode_s", "idle_release_singlenode_s"):
            raw_idle = getattr(self, field_name)
            if (
                isinstance(raw_idle, bool)
                or not isinstance(raw_idle, (int, float))
                or not math.isfinite(float(raw_idle))
                or float(raw_idle) < 0.0
            ):
                raise ValueError(
                    f"{field_name} must be a non-negative finite number, got {raw_idle!r}"
                )

    def resolved_segment(self) -> int | None:
        """Return effective Slurm ``--segment`` node count (>= 2), or ``None`` if disabled."""
        if self.segment is not None:
            return int(self.segment) if self.segment >= 2 else None
        if self.use_segment and self.nodes >= 2:
            return int(self.nodes)
        return None

    def resolved_job_name(self) -> str:
        """Return the Slurm ``--job-name`` used for this lease."""
        return self.job_name.strip() if self.job_name.strip() else f"perfopt-{self.role}-lease"

    def resolved_mounts(self) -> tuple[str, ...]:
        """Return deduplicated ``src:dst`` mounts including scratch and persistent cache dirs."""
        out: list[str] = []
        seen: set[str] = set()

        def _add(entry: str) -> None:
            cleaned = entry.strip()
            if not cleaned or cleaned in seen:
                return
            seen.add(cleaned)
            out.append(cleaned)

        for entry in self.mounts:
            _add(entry)

        if self.scratch_mount.strip() and not _mount_covers(out, self.scratch_mount):
            s = self.scratch_mount.strip()
            _add(f"{s}:{s}")

        for cache_path in (
            self.autotuner_cache_dir,
            self.triton_cache_dir,
            self.flashinfer_cache_dir,
        ):
            cleaned = cache_path.strip()
            if not cleaned:
                continue
            mount_root = str(Path(cleaned).parent) if cleaned.endswith(".json") else cleaned
            if not _mount_covers(out, mount_root):
                _add(f"{mount_root}:{mount_root}")

        if self.spool.strip() and not _mount_covers(out, self.spool):
            sp = self.spool.strip()
            _add(f"{sp}:{sp}")

        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this lease spec to a JSON-compatible dictionary."""
        return {
            "cluster": self.cluster,
            "role": self.role,
            "spool": self.spool,
            "nodes": self.nodes,
            "gpus_per_node": self.gpus_per_node,
            "partition": self.partition,
            "account": self.account,
            "qos": self.qos,
            "constraint": self.constraint,
            "wall_time": self.wall_time,
            "container_image": self.container_image,
            "mounts": list(self.mounts),
            "autotuner_cache_dir": self.autotuner_cache_dir,
            "triton_cache_dir": self.triton_cache_dir,
            "flashinfer_cache_dir": self.flashinfer_cache_dir,
            "scratch_mount": self.scratch_mount,
            "container_workdir": self.container_workdir,
            "container_name": self.container_name,
            "exclude_nodes": list(self.exclude_nodes),
            "exclusive": self.exclusive,
            "cpus_per_task": self.cpus_per_task,
            "mem": self.mem,
            "extra_sbatch_args": list(self.extra_sbatch_args),
            "env": dict(self.env),
            "job_name": self.job_name,
            "use_gres": self.use_gres,
            "segment": self.segment,
            "use_segment": self.use_segment,
            "helper_extra_args": list(self.helper_extra_args),
            "storage_mode": self.storage_mode,
            "multi_node_mode": self.multi_node_mode,
            "step_args": list(self.step_args),
            "helper_cmd": list(self.helper_cmd),
            "helper_python": self.helper_python,
            "helper_script": self.helper_script,
            "max_concurrent_leases": self.max_concurrent_leases,
            "idle_release_multinode_s": float(self.idle_release_multinode_s),
            "idle_release_singlenode_s": float(self.idle_release_singlenode_s),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LeaseSpec:
        """Deserialize a :class:`LeaseSpec` from a plain dictionary."""
        raw_max_leases = data.get("max_concurrent_leases", DEFAULT_MAX_CONCURRENT_LEASES)
        if raw_max_leases is None:
            max_concurrent_leases = DEFAULT_MAX_CONCURRENT_LEASES
        elif isinstance(raw_max_leases, bool) or not isinstance(raw_max_leases, int):
            raise ValueError(
                f"max_concurrent_leases must be an integer >= 1, got {raw_max_leases!r}"
            )
        else:
            max_concurrent_leases = raw_max_leases
        raw_cpus = data.get("cpus_per_task")
        cpus_per_task = None if raw_cpus is None else int(raw_cpus)
        raw_excl = data.get("exclusive")
        exclusive = None if raw_excl is None else bool(raw_excl)
        raw_segment = data.get("segment")
        if raw_segment is None:
            segment: int | None = None
        elif isinstance(raw_segment, bool) or not isinstance(raw_segment, int):
            raise ValueError(f"segment must be an integer >= 1, got {raw_segment!r}")
        else:
            segment = raw_segment
        raw_use_segment = data.get("use_segment", False)
        if not isinstance(raw_use_segment, bool):
            raise ValueError(f"use_segment must be a bool, got {raw_use_segment!r}")
        raw_mn_mode = data.get("multi_node_mode", "auto")
        if raw_mn_mode is None:
            multi_node_mode: MultiNodeMode = "auto"
        elif not isinstance(raw_mn_mode, str) or raw_mn_mode.strip() not in MULTI_NODE_MODES:
            raise ValueError(
                f"invalid multi_node_mode {raw_mn_mode!r}; expected one of {MULTI_NODE_MODES}"
            )
        else:
            multi_node_mode = raw_mn_mode.strip()  # type: ignore[assignment]
        raw_idle_multi = data.get("idle_release_multinode_s", DEFAULT_IDLE_RELEASE_MULTINODE_S)
        if raw_idle_multi is None:
            idle_release_multinode_s = DEFAULT_IDLE_RELEASE_MULTINODE_S
        elif (
            isinstance(raw_idle_multi, bool)
            or not isinstance(raw_idle_multi, (int, float))
            or not math.isfinite(float(raw_idle_multi))
        ):
            raise ValueError(
                f"idle_release_multinode_s must be a non-negative finite number, "
                f"got {raw_idle_multi!r}"
            )
        else:
            idle_release_multinode_s = float(raw_idle_multi)
        raw_idle_single = data.get("idle_release_singlenode_s", DEFAULT_IDLE_RELEASE_SINGLENODE_S)
        if raw_idle_single is None:
            idle_release_singlenode_s = DEFAULT_IDLE_RELEASE_SINGLENODE_S
        elif (
            isinstance(raw_idle_single, bool)
            or not isinstance(raw_idle_single, (int, float))
            or not math.isfinite(float(raw_idle_single))
        ):
            raise ValueError(
                f"idle_release_singlenode_s must be a non-negative finite number, "
                f"got {raw_idle_single!r}"
            )
        else:
            idle_release_singlenode_s = float(raw_idle_single)
        return cls(
            cluster=str(data.get("cluster") or "slurm"),
            role=str(data.get("role") or "bench"),  # type: ignore[arg-type]
            spool=str(data.get("spool") or ""),
            nodes=int(data.get("nodes", 1)),
            gpus_per_node=int(data.get("gpus_per_node", 4)),
            partition=str(data.get("partition") or "general"),
            account=str(data.get("account") or ""),
            qos=str(data.get("qos") or ""),
            constraint=str(data.get("constraint") or ""),
            wall_time=str(data.get("wall_time") or "04:00:00"),
            container_image=str(data.get("container_image") or ""),
            mounts=tuple(str(m) for m in (data.get("mounts") or ())),
            autotuner_cache_dir=str(data.get("autotuner_cache_dir") or ""),
            triton_cache_dir=str(data.get("triton_cache_dir") or ""),
            flashinfer_cache_dir=str(data.get("flashinfer_cache_dir") or ""),
            scratch_mount=str(data.get("scratch_mount", DEFAULT_SCRATCH_MOUNT) or ""),
            container_workdir=str(data.get("container_workdir") or ""),
            container_name=str(data.get("container_name") or ""),
            exclude_nodes=_normalize_exclude_nodes(data.get("exclude_nodes")),
            exclusive=exclusive,
            cpus_per_task=cpus_per_task,
            mem=str(data.get("mem") or ""),
            extra_sbatch_args=tuple(str(a) for a in (data.get("extra_sbatch_args") or ())),
            env={str(k): str(v) for k, v in (data.get("env") or {}).items()},
            job_name=str(data.get("job_name") or ""),
            use_gres=bool(data.get("use_gres", True)),
            segment=segment,
            use_segment=raw_use_segment,
            helper_extra_args=tuple(str(a) for a in (data.get("helper_extra_args") or ())),
            storage_mode=str(data.get("storage_mode") or "node_local"),
            multi_node_mode=multi_node_mode,
            step_args=tuple(str(a) for a in (data.get("step_args") or ())),
            helper_cmd=tuple(str(a) for a in (data.get("helper_cmd") or ())),
            helper_python=str(data.get("helper_python") or ""),
            helper_script=str(data.get("helper_script") or ""),
            max_concurrent_leases=max_concurrent_leases,
            idle_release_multinode_s=idle_release_multinode_s,
            idle_release_singlenode_s=idle_release_singlenode_s,
        )

    @classmethod
    def from_task_spec(
        cls,
        task_spec: Any,
        *,
        session_name: str | None = None,
    ) -> LeaseSpec:
        """Build a :class:`LeaseSpec` from a validated ``TaskSpec`` (with merged ``site.yaml``).

        When container ``mounts`` target node-local storage (e.g., ``/raid/tmp/...`` on
        compute nodes that do not mount shared scratch storage), ``scratch_mount`` is left
        empty unless explicitly covered by ``mounts`` or configured via
        ``PERFOPT_SCRATCH_MOUNT`` with no conflicting node-local mount list.
        """
        raw = task_spec.to_dict() if hasattr(task_spec, "to_dict") else dict(task_spec)
        env_cfg = raw.get("environment") or {}
        lease_cfg = env_cfg.get("lease") or {}
        sessions = env_cfg.get("sessions") or ()

        chosen: Mapping[str, Any] = {}
        if session_name is not None:
            for item in sessions:
                if isinstance(item, Mapping) and str(item.get("name", "")) == session_name:
                    chosen = item
                    break
            if not chosen:
                raise ValueError(f"session {session_name!r} not found in environment.sessions")
        elif sessions:
            chosen = sessions[0] if isinstance(sessions[0], Mapping) else {}

        raw_pool = str(chosen.get("pool") or chosen.get("role") or "bench").strip().lower()
        role: LeaseRole = (
            "bench"
            if raw_pool in ("bench", "gates")
            else ("dev" if raw_pool in ("dev", "work") else "any")
        )
        mounts = tuple(str(m) for m in (env_cfg.get("mounts") or ()))
        env_scratch = default_scratch_mount()
        uses_node_local_only = bool(mounts) and (
            not env_scratch
            or not any(m.split(":", 1)[0].strip().startswith(env_scratch) for m in mounts)
        )
        raw_extra = [str(a).strip() for a in (lease_cfg.get("extra_args") or ()) if str(a).strip()]
        qos = ""
        constraint = ""
        exclude_nodes: list[str] = list(_normalize_exclude_nodes(lease_cfg.get("exclude_nodes")))
        cpus_per_task: int | None = None
        mem = ""
        parsed_job_name = ""
        parsed_exclusive: bool | None = None
        remaining_extra: list[str] = []
        idx = 0
        while idx < len(raw_extra):
            arg = raw_extra[idx]
            if arg.startswith("--qos="):
                qos = arg.split("=", 1)[1]
            elif arg.startswith("--constraint="):
                constraint = arg.split("=", 1)[1]
            elif arg.startswith("--exclude="):
                exclude_nodes.extend(_normalize_exclude_nodes(arg.split("=", 1)[1]))
            elif arg in ("--exclude", "-x") and idx + 1 < len(raw_extra):
                exclude_nodes.extend(_normalize_exclude_nodes(raw_extra[idx + 1]))
                idx += 1
            elif arg.startswith("--cpus-per-task="):
                cpus_per_task = int(arg.split("=", 1)[1])
            elif arg.startswith("--mem="):
                mem = arg.split("=", 1)[1]
            elif arg.startswith("--job-name="):
                parsed_job_name = arg.split("=", 1)[1].strip()
            elif arg in ("--job-name", "-J") and idx + 1 < len(raw_extra):
                parsed_job_name = raw_extra[idx + 1].strip()
                idx += 1
            elif arg.startswith("-J") and len(arg) > 2:
                parsed_job_name = arg[2:].lstrip("=").strip()
            elif arg == "--exclusive":
                parsed_exclusive = True
            else:
                remaining_extra.append(arg)
            idx += 1

        explicit_job_name = str(lease_cfg.get("job_name") or "").strip()
        job_name_prefix = str(lease_cfg.get("job_name_prefix") or "").strip()
        session_slug = str(chosen.get("name") or "")
        if explicit_job_name:
            resolved_job_name = explicit_job_name
        elif parsed_job_name:
            resolved_job_name = parsed_job_name
        elif job_name_prefix:
            suffix = session_slug or role
            sep = "" if job_name_prefix.endswith((".", "-", "_")) else "."
            resolved_job_name = f"{job_name_prefix}{sep}{suffix}"
        else:
            resolved_job_name = session_slug

        raw_step_args = [str(a).strip() for a in (env_cfg.get("step_args") or ()) if str(a).strip()]
        container_workdir = ""
        forwarded_step_args: list[str] = []
        sidx = 0
        while sidx < len(raw_step_args):
            sarg = raw_step_args[sidx]
            if sarg.startswith("--container-workdir="):
                container_workdir = sarg.split("=", 1)[1].strip()
            elif sarg == "--container-workdir" and sidx + 1 < len(raw_step_args):
                container_workdir = raw_step_args[sidx + 1].strip()
                sidx += 1
            else:
                forwarded_step_args.append(sarg)
            sidx += 1

        use_gres = bool(lease_cfg.get("use_gres", True))
        raw_segment = lease_cfg.get("segment")
        if raw_segment is None:
            segment: int | None = None
        elif isinstance(raw_segment, bool) or not isinstance(raw_segment, int):
            raise ValueError(f"segment must be an integer >= 1, got {raw_segment!r}")
        else:
            segment = raw_segment
        raw_use_segment = lease_cfg.get("use_segment", False)
        if not isinstance(raw_use_segment, bool):
            raise ValueError(f"use_segment must be a bool, got {raw_use_segment!r}")
        use_segment = raw_use_segment
        access_cfg = env_cfg.get("access") if isinstance(env_cfg.get("access"), Mapping) else {}
        helper_cmd = tuple(
            str(a).strip() for a in (access_cfg.get("helper_cmd") or ()) if str(a).strip()
        )
        helper_python, helper_script, helper_cmd_extra = split_helper_cmd(helper_cmd)
        lease_helper_extra = tuple(
            str(a).strip() for a in (lease_cfg.get("helper_extra_args") or ()) if str(a).strip()
        )
        storage_mode = str(
            lease_cfg.get("storage_mode") or env_cfg.get("storage_mode") or "node_local"
        )
        raw_mn_mode = lease_cfg.get("multi_node_mode", "auto")
        if raw_mn_mode is None:
            multi_node_mode: MultiNodeMode = "auto"
        elif not isinstance(raw_mn_mode, str) or raw_mn_mode.strip() not in MULTI_NODE_MODES:
            raise ValueError(
                f"invalid multi_node_mode {raw_mn_mode!r}; expected one of {MULTI_NODE_MODES}"
            )
        else:
            multi_node_mode = raw_mn_mode.strip()  # type: ignore[assignment]
        exclusive = (
            True
            if parsed_exclusive is True
            else (chosen.get("exclusive") if "exclusive" in chosen else (role == "bench"))
        )

        merged_env = {
            **{str(k): str(v) for k, v in (env_cfg.get("env") or {}).items()},
            **{str(k): str(v) for k, v in (chosen.get("env") or {}).items()},
        }
        provider = str(lease_cfg.get("provider") or "slurm")
        helper_extra_args = (
            lease_helper_extra
            if lease_helper_extra or provider == "slurm_broker"
            else helper_cmd_extra
        )
        raw_max_leases = lease_cfg.get("max_concurrent_leases")
        if raw_max_leases is None:
            max_concurrent_leases = DEFAULT_MAX_CONCURRENT_LEASES
        elif isinstance(raw_max_leases, bool) or not isinstance(raw_max_leases, int):
            raise ValueError(
                f"max_concurrent_leases must be an integer >= 1, got {raw_max_leases!r}"
            )
        else:
            max_concurrent_leases = raw_max_leases
        raw_idle_multi = lease_cfg.get("idle_release_multinode_s")
        if raw_idle_multi is None:
            idle_release_multinode_s = DEFAULT_IDLE_RELEASE_MULTINODE_S
        elif (
            isinstance(raw_idle_multi, bool)
            or not isinstance(raw_idle_multi, (int, float))
            or not math.isfinite(float(raw_idle_multi))
        ):
            raise ValueError(
                f"idle_release_multinode_s must be a non-negative finite number, "
                f"got {raw_idle_multi!r}"
            )
        else:
            idle_release_multinode_s = float(raw_idle_multi)
        raw_idle_single = lease_cfg.get("idle_release_singlenode_s")
        if raw_idle_single is None:
            idle_release_singlenode_s = DEFAULT_IDLE_RELEASE_SINGLENODE_S
        elif (
            isinstance(raw_idle_single, bool)
            or not isinstance(raw_idle_single, (int, float))
            or not math.isfinite(float(raw_idle_single))
        ):
            raise ValueError(
                f"idle_release_singlenode_s must be a non-negative finite number, "
                f"got {raw_idle_single!r}"
            )
        else:
            idle_release_singlenode_s = float(raw_idle_single)
        raw_image = str(env_cfg.get("container_image") or "").strip()
        resolved_image = (
            raw_image if provider == "slurm_broker" else normalize_enroot_image(raw_image)
        )
        return cls(
            cluster=provider,
            role=role,
            spool=str(chosen.get("spool") or env_cfg.get("spool") or ""),
            nodes=int(chosen.get("nodes") or lease_cfg.get("max_nodes") or 1),
            gpus_per_node=int(chosen.get("gpus_per_node") or env_cfg.get("gpus_per_node") or 4),
            partition=str(lease_cfg.get("partition") or "general"),
            account=str(lease_cfg.get("account") or ""),
            qos=qos,
            constraint=constraint,
            wall_time=str(chosen.get("time_limit") or lease_cfg.get("time_limit") or "04:00:00"),
            container_image=resolved_image,
            mounts=mounts,
            autotuner_cache_dir=str(env_cfg.get("autotuner_cache_dir") or ""),
            triton_cache_dir=str(env_cfg.get("triton_cache_dir") or ""),
            flashinfer_cache_dir=str(env_cfg.get("flashinfer_cache_dir") or ""),
            scratch_mount="" if uses_node_local_only else env_scratch,
            container_workdir=container_workdir,
            exclude_nodes=tuple(exclude_nodes),
            exclusive=exclusive,
            cpus_per_task=cpus_per_task,
            mem=mem,
            extra_sbatch_args=tuple(remaining_extra),
            env=merged_env,
            job_name=resolved_job_name,
            use_gres=use_gres,
            segment=segment,
            use_segment=use_segment,
            helper_extra_args=helper_extra_args,
            storage_mode=storage_mode,
            multi_node_mode=multi_node_mode,
            step_args=tuple(forwarded_step_args),
            helper_cmd=helper_cmd,
            helper_python=helper_python,
            helper_script=helper_script,
            max_concurrent_leases=max_concurrent_leases,
            idle_release_multinode_s=idle_release_multinode_s,
            idle_release_singlenode_s=idle_release_singlenode_s,
        )


@dataclass(frozen=True)
class LeaseState:
    """Durable state persisted atomically to ``lease_state.json``."""

    cluster: str
    job_id: str = ""
    role: LeaseRole = "bench"
    spool: str = ""
    nodes: int = 1
    gpus_per_node: int = 4
    partition: str = "general"
    account: str = ""
    qos: str = ""
    constraint: str = ""
    wall_time: str = "04:00:00"
    container_image: str = ""
    container_name: str = ""
    mounts: tuple[str, ...] = ()
    status: str = "IDLE"
    attempt_id: str = ""
    successor_job_id: str = ""
    successor_attempt_id: str = ""
    previous_job_ids: tuple[str, ...] = ()
    sbatch_path: str = ""
    updated_at: str = field(default_factory=_utc_now_iso)
    last_decision: str = ""
    last_reason: str = ""

    @classmethod
    def from_spec(
        cls,
        spec: LeaseSpec,
        *,
        job_id: str = "",
        status: str = "IDLE",
        attempt_id: str = "",
        container_name: str = "",
    ) -> LeaseState:
        """Initialize a :class:`LeaseState` from a :class:`LeaseSpec`."""
        return cls(
            cluster=spec.cluster,
            job_id=job_id,
            role=spec.role,
            spool=spec.spool,
            nodes=spec.nodes,
            gpus_per_node=spec.gpus_per_node,
            partition=spec.partition,
            account=spec.account,
            qos=spec.qos,
            constraint=spec.constraint,
            wall_time=spec.wall_time,
            container_image=spec.container_image,
            container_name=container_name or spec.container_name,
            mounts=spec.resolved_mounts(),
            status=status,
            attempt_id=attempt_id,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this lease state to a JSON-compatible dictionary."""
        return {
            "cluster": self.cluster,
            "job_id": self.job_id,
            "role": self.role,
            "spool": self.spool,
            "nodes": self.nodes,
            "gpus_per_node": self.gpus_per_node,
            "partition": self.partition,
            "account": self.account,
            "qos": self.qos,
            "constraint": self.constraint,
            "wall_time": self.wall_time,
            "container_image": self.container_image,
            "container_name": self.container_name,
            "mounts": list(self.mounts),
            "status": self.status,
            "attempt_id": self.attempt_id,
            "successor_job_id": self.successor_job_id,
            "successor_attempt_id": self.successor_attempt_id,
            "previous_job_ids": list(self.previous_job_ids),
            "sbatch_path": self.sbatch_path,
            "updated_at": self.updated_at,
            "last_decision": self.last_decision,
            "last_reason": self.last_reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LeaseState:
        """Deserialize a :class:`LeaseState` from a mapping."""
        role = str(data.get("role", "bench"))
        if role not in VALID_LEASE_ROLES:
            raise ValueError(f"invalid lease role in state: {role!r}")
        return cls(
            cluster=str(data.get("cluster", "slurm")),
            job_id=str(data.get("job_id", "")),
            role=role,  # type: ignore[arg-type]
            spool=str(data.get("spool", "")),
            nodes=int(data.get("nodes", 1)),
            gpus_per_node=int(data.get("gpus_per_node", 4)),
            partition=str(data.get("partition", "")),
            account=str(data.get("account", "")),
            qos=str(data.get("qos", "")),
            constraint=str(data.get("constraint", "")),
            wall_time=str(data.get("wall_time", "04:00:00")),
            container_image=str(data.get("container_image", "")),
            container_name=str(data.get("container_name", "")),
            mounts=tuple(str(m) for m in (data.get("mounts") or ())),
            status=str(data.get("status", "IDLE")),
            attempt_id=str(data.get("attempt_id", "")),
            successor_job_id=str(data.get("successor_job_id", "")),
            successor_attempt_id=str(data.get("successor_attempt_id", "")),
            previous_job_ids=tuple(str(j) for j in (data.get("previous_job_ids") or ())),
            sbatch_path=str(data.get("sbatch_path", "")),
            updated_at=str(data.get("updated_at", "")),
            last_decision=str(data.get("last_decision", "")),
            last_reason=str(data.get("last_reason", "")),
        )

    def save(self, path: str | Path) -> Path:
        """Atomically persist this lease state to ``lease_state.json``."""
        return _write_json_atomic(Path(path), self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> LeaseState:
        """Load a :class:`LeaseState` from JSON on disk."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"lease state file {path} must be a JSON object")
        return cls.from_dict(raw)


def render_slurm_lease_sbatch(
    spec: LeaseSpec,
    session_entry_script: str | Path,
    *,
    lead_script: str | Path | None = None,
) -> str:
    """Render a Pyxis/Enroot Slurm ``sbatch`` script hosting ``session_entry.sh``.

    Follows Slurm container lease best practices:
    - Explicit ``--gres=gpu:<N>`` and ``--time`` (avoids implicit exclusive mode and ``DefaultTime``).
    - Mounts optional shared scratch storage (when configured) and persistent
      AutoTuner/Triton/FlashInfer caches, with runtime host-path verification so missing
      compute-node mounts warn instead of aborting Pyxis after image unpack.
    - Preserves Slurm-assigned ``CUDA_VISIBLE_DEVICES`` (never overwrites with fixed index ``0``).
    - Launches ``session_entry.sh`` inside the container (and optional ``lead_script`` once on
      the batch host outside the container for multi-node leases).
    - Supports graceful shutdown via ``<spool>/lease.stop.<SLURM_JOB_ID>`` or
      ``<spool>/lease.stop``.
    """
    if not spec.spool.strip():
        raise ValueError("LeaseSpec.spool must be a non-empty shared spool path")

    entry_str = str(session_entry_script)
    lead_str = str(lead_script) if lead_script is not None else ""
    spool_str = spec.spool.strip()
    log_dir = f"{spool_str}/lease-logs"

    sbatch_lines = [
        "#!/usr/bin/env bash",
        "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
        "# SPDX-License-Identifier: Apache-2.0",
        f"#SBATCH --job-name={spec.resolved_job_name()}",
        f"#SBATCH --nodes={spec.nodes}",
        "#SBATCH --ntasks-per-node=1",
        f"#SBATCH --time={spec.wall_time}",
        f"#SBATCH --output={log_dir}/lease-%j.out",
        f"#SBATCH --error={log_dir}/lease-%j.err",
    ]
    if spec.use_gres and spec.gpus_per_node > 0:
        sbatch_lines.append(f"#SBATCH --gres=gpu:{spec.gpus_per_node}")
    if spec.partition:
        sbatch_lines.append(f"#SBATCH --partition={spec.partition}")
    if spec.account:
        sbatch_lines.append(f"#SBATCH --account={spec.account}")
    if spec.qos:
        sbatch_lines.append(f"#SBATCH --qos={spec.qos}")
    if spec.constraint:
        constraint_val = (
            f'"{spec.constraint}"'
            if any(ch in spec.constraint for ch in "()|& ")
            else spec.constraint
        )
        sbatch_lines.append(f"#SBATCH --constraint={constraint_val}")
    if spec.exclude_nodes:
        sbatch_lines.append(f"#SBATCH --exclude={','.join(spec.exclude_nodes)}")
    if spec.exclusive is True:
        sbatch_lines.append("#SBATCH --exclusive")
    if spec.cpus_per_task is not None and spec.cpus_per_task > 0:
        sbatch_lines.append(f"#SBATCH --cpus-per-task={spec.cpus_per_task}")
    if spec.mem:
        sbatch_lines.append(f"#SBATCH --mem={spec.mem}")
    eff_segment = spec.resolved_segment()
    if eff_segment is not None and eff_segment >= 2:
        sbatch_lines.append(f"#SBATCH --segment={eff_segment}")
    skip_next_extra = False
    for arg in spec.extra_sbatch_args:
        cleaned_arg = arg.strip()
        if skip_next_extra:
            skip_next_extra = False
            continue
        if not cleaned_arg:
            continue
        if cleaned_arg == "--exclusive" and spec.exclusive is True:
            continue
        if cleaned_arg.startswith("--job-name=") or cleaned_arg.startswith("-J"):
            continue
        if eff_segment is not None and eff_segment >= 2:
            if cleaned_arg == "--segment":
                skip_next_extra = True
                continue
            if cleaned_arg.startswith("--segment="):
                continue
        sbatch_lines.append(f"#SBATCH {cleaned_arg}")

    env_exports: list[str] = [
        f"export SPOOL={shlex.quote(spool_str)}",
        'export MV2FLOW_SPOOL="$SPOOL"',
        f"export LEASE_CLUSTER={shlex.quote(spec.cluster)}",
        f"export LEASE_ROLE={shlex.quote(spec.role)}",
    ]
    if spec.autotuner_cache_dir:
        at_raw = spec.autotuner_cache_dir.strip()
        at_dir = str(Path(at_raw).parent) if at_raw.endswith(".json") else at_raw
        at_path = normalize_autotuner_cache_path(at_raw)
        env_exports.append(f"export TLLM_AUTOTUNER_CACHE_DIR={shlex.quote(at_dir)}")
        env_exports.append(f"export TLLM_AUTOTUNER_CACHE_PATH={shlex.quote(at_path)}")
    if spec.triton_cache_dir:
        env_exports.append(f"export TRITON_CACHE_DIR={shlex.quote(spec.triton_cache_dir)}")
    if spec.flashinfer_cache_dir:
        env_exports.append(
            f"export FLASHINFER_WORKSPACE_DIR={shlex.quote(spec.flashinfer_cache_dir)}"
        )
        env_exports.append(
            f"export FLASHINFER_WORKSPACE_BASE={shlex.quote(spec.flashinfer_cache_dir)}"
        )
    for key, val in sorted(spec.env.items()):
        env_exports.append(f"export {key}={shlex.quote(str(val))}")

    mounts = spec.resolved_mounts()
    mounts_array = "\n".join(f"  {shlex.quote(m)}" for m in mounts)
    normalized_image = normalize_enroot_image(spec.container_image)
    extra_srun_lines: list[str] = []
    for sarg in spec.step_args:
        cleaned_sarg = sarg.strip()
        if not cleaned_sarg or cleaned_sarg == "--input=none":
            continue
        if cleaned_sarg == "--gres=none":
            raise ValueError("LeaseSpec.step_args must not contain --gres=none")
        if cleaned_sarg.startswith("--container-workdir="):
            continue
        extra_srun_lines.append(f"  {shlex.quote(cleaned_sarg)}")

    srun_gres_lines = (
        [
            'if [[ "$LEASE_GPUS_PER_NODE" -gt 0 ]]; then',
            '  SRUN_ARGS+=(--gres="gpu:${LEASE_GPUS_PER_NODE}")',
            "fi",
        ]
        if spec.use_gres
        else []
    )

    body = [
        *sbatch_lines,
        "",
        "set -euo pipefail",
        "",
        *env_exports,
        "",
        'JOB_ID="${SLURM_JOB_ID:-local}"',
        'LEASE_READY_FILE="$SPOOL/lease.ready.${JOB_ID}"',
        'LEASE_STOP_FILE="$SPOOL/lease.stop.${JOB_ID}"',
        'GLOBAL_STOP_FILE="$SPOOL/lease.stop"',
        f"SESSION_ENTRY={shlex.quote(entry_str)}",
        f"LEAD_ENTRY={shlex.quote(lead_str)}",
        f"CONTAINER_IMAGE={shlex.quote(normalized_image)}",
        f"CONTAINER_WORKDIR={shlex.quote(spec.container_workdir)}",
        f"CONTAINER_NAME={shlex.quote(spec.container_name)}",
        f"LEASE_NODES={spec.nodes}",
        f"LEASE_GPUS_PER_NODE={spec.gpus_per_node}",
        "",
        f'mkdir -p "$SPOOL" {shlex.quote(log_dir)}',
        "",
        "# Requested Pyxis/Enroot bind mounts (scratch + persistent AutoTuner/Triton caches).",
        "REQUESTED_MOUNTS=(",
        *(mounts_array.splitlines() if mounts_array else []),
        ")",
        "ACTIVE_MOUNTS=()",
        'for spec_mount in "${REQUESTED_MOUNTS[@]}"; do',
        '  host_src="${spec_mount%%:*}"',
        '  if [[ -e "$host_src" ]]; then',
        '    ACTIVE_MOUNTS+=("$spec_mount")',
        "  else",
        '    echo "[lease-bridge] WARN: mount source missing on $(hostname), skipping: $spec_mount" >&2',
        "  fi",
        "done",
        'CONTAINER_MOUNTS="$(IFS=,; echo "${ACTIVE_MOUNTS[*]}")"',
        "",
        "# Verify allocated GPUs while strictly preserving Slurm-inherited CUDA_VISIBLE_DEVICES.",
        'echo "[lease-bridge] host=$(hostname) job=$JOB_ID role=$LEASE_ROLE nodes=$LEASE_NODES '
        'gpus_per_node=$LEASE_GPUS_PER_NODE cuda_visible=${CUDA_VISIBLE_DEVICES:-<inherited>}"',
        "if command -v nvidia-smi >/dev/null 2>&1; then",
        "  nvidia-smi --query-gpu=index,pci.bus_id,name --format=csv,noheader || true",
        "fi",
        "",
        "SESSION_PID=''",
        "LEAD_PID=''",
        "cleanup() {",
        "  local rc=$?",
        "  trap - EXIT INT TERM",
        '  rm -f "$LEASE_READY_FILE"',
        '  if [[ -n "$LEAD_PID" ]] && kill -0 "$LEAD_PID" 2>/dev/null; then',
        '    kill -TERM "$LEAD_PID" 2>/dev/null || true',
        "  fi",
        '  if [[ -n "$SESSION_PID" ]] && kill -0 "$SESSION_PID" 2>/dev/null; then',
        '    kill -TERM "$SESSION_PID" 2>/dev/null || true',
        "    sleep 2",
        '    kill -KILL "$SESSION_PID" 2>/dev/null || true',
        "  fi",
        "  wait 2>/dev/null || true",
        '  exit "$rc"',
        "}",
        "trap cleanup EXIT INT TERM",
        "",
        "SRUN_ARGS=(",
        '  --nodes="$LEASE_NODES"',
        "  --ntasks-per-node=1",
        "  --input=none",
        *extra_srun_lines,
        ")",
        *srun_gres_lines,
        'if [[ -n "$CONTAINER_IMAGE" ]]; then',
        '  SRUN_ARGS+=(--container-image="$CONTAINER_IMAGE")',
        '  if [[ -n "$CONTAINER_MOUNTS" ]]; then',
        '    SRUN_ARGS+=(--container-mounts="$CONTAINER_MOUNTS")',
        "  fi",
        '  if [[ -n "$CONTAINER_WORKDIR" ]]; then',
        '    SRUN_ARGS+=(--container-workdir="$CONTAINER_WORKDIR")',
        "  fi",
        '  if [[ -n "$CONTAINER_NAME" ]]; then',
        '    SRUN_ARGS+=(--container-name="$CONTAINER_NAME")',
        "  fi",
        "fi",
        "",
        'echo "job_id=${JOB_ID} host=$(hostname) role=${LEASE_ROLE}" >"$LEASE_READY_FILE"',
        "",
        "# Launch inner session_entry.sh inside Pyxis/Enroot container across allocation nodes.",
        'srun "${SRUN_ARGS[@]}" bash "$SESSION_ENTRY" </dev/null &',
        "SESSION_PID=$!",
        "",
        "# Multi-node allocations also run session_lead.sh once on the batch host outside the container.",
        'if [[ -n "$LEAD_ENTRY" ]]; then',
        '  bash "$LEAD_ENTRY" </dev/null &',
        "  LEAD_PID=$!",
        "fi",
        "",
        "# Poll for graceful stop marker or natural session exit (e.g. post-handover drain).",
        'while kill -0 "$SESSION_PID" 2>/dev/null; do',
        '  if [[ -f "$LEASE_STOP_FILE" || -f "$GLOBAL_STOP_FILE" ]]; then',
        '    echo "[lease-bridge] stop marker detected; draining lease job=$JOB_ID gracefully"',
        '    rm -f "$LEASE_READY_FILE"',
        '    if [[ -n "$LEAD_PID" ]] && kill -0 "$LEAD_PID" 2>/dev/null; then',
        '      kill -TERM "$LEAD_PID" 2>/dev/null || true',
        "    fi",
        '    kill -TERM "$SESSION_PID" 2>/dev/null || true',
        '    wait "$SESSION_PID" 2>/dev/null || true',
        "    exit 0",
        "  fi",
        "  sleep 5",
        "done",
        "",
        'wait "$SESSION_PID"',
        "EXIT_RC=$?",
        'exit "$EXIT_RC"',
    ]
    return "\n".join(body) + "\n"


def _validate_optional_int(
    value: int | None,
    *,
    field_name: str,
    minimum: int,
) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(
            f"BrokerStepSpec.{field_name} must be an integer >= {minimum}, got {value!r}"
        )
    return value


@dataclass(frozen=True)
class BrokerStepSpec:
    """Single container step entry for broker ``job submit-steps`` and multi-step ``sbatch``."""

    command: tuple[str, ...]
    image: str
    container_name: str = ""
    mounts: tuple[str, ...] = ()
    container_workdir: str = ""
    overlap: bool = False
    relative: int | None = None
    nodes: int | None = None
    ntasks: int | None = None
    ntasks_per_node: int | None = None
    cpus_per_task: int | None = None
    gpus_per_node: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.command, (str, bytes)) or not isinstance(self.command, Sequence):
            raise ValueError(
                "BrokerStepSpec.command must be a non-empty sequence of command tokens"
            )
        cmd_tuple = tuple(str(tok) for tok in self.command)
        if not cmd_tuple or not cmd_tuple[0].strip():
            raise ValueError("BrokerStepSpec.command must be non-empty with a non-empty executable")
        img = str(self.image).strip()
        if not img:
            raise ValueError("BrokerStepSpec.image must be non-empty")
        if isinstance(self.mounts, (str, bytes)) or not isinstance(self.mounts, Sequence):
            raise ValueError("BrokerStepSpec.mounts must be a sequence of mount specs")
        mounts_tuple = tuple(str(m).strip() for m in self.mounts if str(m).strip())

        object.__setattr__(self, "command", cmd_tuple)
        object.__setattr__(self, "image", img)
        object.__setattr__(self, "container_name", str(self.container_name).strip())
        object.__setattr__(self, "mounts", mounts_tuple)
        object.__setattr__(self, "container_workdir", str(self.container_workdir).strip())
        object.__setattr__(self, "overlap", bool(self.overlap))
        object.__setattr__(
            self,
            "relative",
            _validate_optional_int(self.relative, field_name="relative", minimum=0),
        )
        object.__setattr__(
            self,
            "nodes",
            _validate_optional_int(self.nodes, field_name="nodes", minimum=1),
        )
        object.__setattr__(
            self,
            "ntasks",
            _validate_optional_int(self.ntasks, field_name="ntasks", minimum=1),
        )
        object.__setattr__(
            self,
            "ntasks_per_node",
            _validate_optional_int(self.ntasks_per_node, field_name="ntasks_per_node", minimum=1),
        )
        object.__setattr__(
            self,
            "cpus_per_task",
            _validate_optional_int(self.cpus_per_task, field_name="cpus_per_task", minimum=1),
        )
        object.__setattr__(
            self,
            "gpus_per_node",
            _validate_optional_int(self.gpus_per_node, field_name="gpus_per_node", minimum=0),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize only non-empty or explicitly configured fields for ``submit-steps`` JSON."""
        out: dict[str, Any] = {
            "command": list(self.command),
            "image": self.image,
        }
        if self.container_name:
            out["container_name"] = self.container_name
        if self.mounts:
            out["mounts"] = list(self.mounts)
        if self.container_workdir:
            out["container_workdir"] = self.container_workdir
        if self.overlap:
            out["overlap"] = True
        if self.relative is not None:
            out["relative"] = self.relative
        if self.nodes is not None:
            out["nodes"] = self.nodes
        if self.ntasks is not None:
            out["ntasks"] = self.ntasks
        if self.ntasks_per_node is not None:
            out["ntasks_per_node"] = self.ntasks_per_node
        if self.cpus_per_task is not None:
            out["cpus_per_task"] = self.cpus_per_task
        if self.gpus_per_node is not None:
            out["gpus_per_node"] = self.gpus_per_node
        return out

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> BrokerStepSpec:
        """Normalize a plain mapping into a validated :class:`BrokerStepSpec`."""
        raw_cmd = data.get("command")
        if isinstance(raw_cmd, (str, bytes)) or not isinstance(raw_cmd, Sequence):
            raise ValueError("step mapping requires 'command' as a sequence of strings")
        raw_mounts = data.get("mounts") or ()
        if isinstance(raw_mounts, (str, bytes)) or not isinstance(raw_mounts, Sequence):
            raise ValueError("step mapping 'mounts' must be a sequence of mount strings")
        return cls(
            command=tuple(str(tok) for tok in raw_cmd),
            image=str(data.get("image") or ""),
            container_name=str(data.get("container_name") or ""),
            mounts=tuple(str(m) for m in raw_mounts),
            container_workdir=str(data.get("container_workdir") or ""),
            overlap=bool(data.get("overlap", False)),
            relative=data.get("relative"),
            nodes=data.get("nodes"),
            ntasks=data.get("ntasks"),
            ntasks_per_node=data.get("ntasks_per_node"),
            cpus_per_task=data.get("cpus_per_task"),
            gpus_per_node=data.get("gpus_per_node"),
        )


def _normalize_broker_steps(
    steps: Sequence[BrokerStepSpec | Mapping[str, Any]],
    *,
    min_steps: int = MIN_BROKER_STEPS,
    max_steps: int | None = MAX_BROKER_STEPS,
) -> tuple[BrokerStepSpec, ...]:
    if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)):
        raise ValueError("steps must be a sequence of BrokerStepSpec or mapping objects")
    count = len(steps)
    if count < min_steps:
        raise ValueError(f"multi-step submission requires at least {min_steps} steps, got {count}")
    if max_steps is not None and count > max_steps:
        raise ValueError(f"multi-step submission supports at most {max_steps} steps, got {count}")
    normalized: list[BrokerStepSpec] = []
    seen_containers: set[str] = set()
    for idx, item in enumerate(steps):
        if isinstance(item, BrokerStepSpec):
            step = item
        elif isinstance(item, Mapping):
            step = BrokerStepSpec.from_mapping(item)
        else:
            raise TypeError(
                f"steps[{idx}] must be BrokerStepSpec or Mapping, got {type(item).__name__}"
            )
        if step.container_name:
            if step.container_name in seen_containers:
                raise ValueError(
                    f"duplicate container_name {step.container_name!r} across multi-step plan"
                )
            seen_containers.add(step.container_name)
        normalized.append(step)
    return tuple(normalized)


def render_multistep_sbatch(
    spec: LeaseSpec,
    steps: Sequence[BrokerStepSpec | Mapping[str, Any]],
    *,
    job_name: str = "",
    head_node_env: str = DEFAULT_HEAD_NODE_ENV,
    service_status_dir: str = "",
    service_step_names: Sequence[str] | None = None,
    done_rc_path: str = "",
    done_json_path: str = "",
    done_token: str = "",
) -> str:
    """Render a native multi-step Slurm ``sbatch`` script launching N-1 services + 1 main step.

    Resolves ``HEAD_NODE`` from ``SLURM_JOB_NODELIST``, exports it under ``HEAD_NODE`` and
    ``head_node_env``, starts the first ``N - 1`` service steps in the background via
    ``srun --mpi=pmix`` (recording their PIDs and optionally writing per-step exit codes into
    ``service_status_dir`` for fail-fast detection), runs the final main step in the foreground,
    and reaps all service steps in an ``EXIT`` trap while preserving the main step exit code.
    """
    normalized_steps = _normalize_broker_steps(steps, min_steps=MIN_BROKER_STEPS, max_steps=None)
    eff_head_env = str(head_node_env or "").strip()
    if not eff_head_env or not _SAFE_ENV_NAME_RE.match(eff_head_env):
        raise ValueError(f"head_node_env must be a valid shell identifier, got {head_node_env!r}")

    num_service_steps = len(normalized_steps) - 1
    svc_status_dir = str(service_status_dir or "").strip().rstrip("/")
    resolved_svc_names: list[str] = []
    if service_step_names is not None and len(service_step_names) > 0:
        if len(service_step_names) != num_service_steps:
            raise ValueError(
                f"service_step_names length ({len(service_step_names)}) must equal "
                f"number of service steps ({num_service_steps})"
            )
        for idx, raw_name in enumerate(service_step_names):
            cleaned_name = _sanitize_broker_name(str(raw_name).strip()) or f"step_{idx}"
            resolved_svc_names.append(cleaned_name)
    else:
        for idx, step in enumerate(normalized_steps[:-1]):
            cleaned_name = _sanitize_broker_name(step.container_name) or f"step_{idx}"
            resolved_svc_names.append(cleaned_name)

    resolved_done_rc = str(done_rc_path or "").strip()
    resolved_done_json = str(done_json_path or "").strip()
    resolved_done_token = str(done_token or "").strip()

    resolved_name = job_name.strip() if job_name.strip() else spec.resolved_job_name()
    safe_log_prefix = _sanitize_broker_name(resolved_name)
    spool_str = spec.spool.strip().rstrip("/")
    log_dir = f"{spool_str}/lease-logs" if spool_str else ""

    sbatch_lines = [
        "#!/usr/bin/env bash",
        "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
        "# SPDX-License-Identifier: Apache-2.0",
        f"#SBATCH --job-name={resolved_name}",
        f"#SBATCH --nodes={spec.nodes}",
        f"#SBATCH --time={spec.wall_time}",
    ]
    if log_dir:
        sbatch_lines.append(f"#SBATCH --output={log_dir}/{safe_log_prefix}-%j.out")
        sbatch_lines.append(f"#SBATCH --error={log_dir}/{safe_log_prefix}-%j.err")
    if spec.use_gres and spec.gpus_per_node > 0:
        sbatch_lines.append(f"#SBATCH --gres=gpu:{spec.gpus_per_node}")
    if spec.partition:
        sbatch_lines.append(f"#SBATCH --partition={spec.partition}")
    if spec.account:
        sbatch_lines.append(f"#SBATCH --account={spec.account}")
    if spec.qos:
        sbatch_lines.append(f"#SBATCH --qos={spec.qos}")
    if spec.constraint:
        constraint_val = (
            f'"{spec.constraint}"'
            if any(ch in spec.constraint for ch in "()|& ")
            else spec.constraint
        )
        sbatch_lines.append(f"#SBATCH --constraint={constraint_val}")
    if spec.exclude_nodes:
        sbatch_lines.append(f"#SBATCH --exclude={','.join(spec.exclude_nodes)}")
    if spec.exclusive is True:
        sbatch_lines.append("#SBATCH --exclusive")
    if spec.cpus_per_task is not None and spec.cpus_per_task > 0:
        sbatch_lines.append(f"#SBATCH --cpus-per-task={spec.cpus_per_task}")
    if spec.mem:
        sbatch_lines.append(f"#SBATCH --mem={spec.mem}")
    eff_segment = spec.resolved_segment()
    if eff_segment is not None and eff_segment >= 2:
        sbatch_lines.append(f"#SBATCH --segment={eff_segment}")
    skip_next_extra = False
    for arg in spec.extra_sbatch_args:
        cleaned_arg = arg.strip()
        if skip_next_extra:
            skip_next_extra = False
            continue
        if not cleaned_arg:
            continue
        if cleaned_arg == "--exclusive" and spec.exclusive is True:
            continue
        if cleaned_arg.startswith("--job-name=") or cleaned_arg.startswith("-J"):
            continue
        if eff_segment is not None and eff_segment >= 2:
            if cleaned_arg == "--segment":
                skip_next_extra = True
                continue
            if cleaned_arg.startswith("--segment="):
                continue
        sbatch_lines.append(f"#SBATCH {cleaned_arg}")

    env_exports: list[str] = []
    if spool_str:
        env_exports.append(f"export SPOOL={shlex.quote(spool_str)}")
    if spec.autotuner_cache_dir:
        at_raw = spec.autotuner_cache_dir.strip()
        at_dir = str(Path(at_raw).parent) if at_raw.endswith(".json") else at_raw
        at_path = normalize_autotuner_cache_path(at_raw)
        env_exports.append(f"export TLLM_AUTOTUNER_CACHE_DIR={shlex.quote(at_dir)}")
        env_exports.append(f"export TLLM_AUTOTUNER_CACHE_PATH={shlex.quote(at_path)}")
    if spec.triton_cache_dir:
        env_exports.append(f"export TRITON_CACHE_DIR={shlex.quote(spec.triton_cache_dir)}")
    if spec.flashinfer_cache_dir:
        env_exports.append(
            f"export FLASHINFER_WORKSPACE_DIR={shlex.quote(spec.flashinfer_cache_dir)}"
        )
        env_exports.append(
            f"export FLASHINFER_WORKSPACE_BASE={shlex.quote(spec.flashinfer_cache_dir)}"
        )
    for key, val in sorted(spec.env.items()):
        if not _SAFE_ENV_NAME_RE.match(str(key)):
            raise ValueError(f"invalid environment variable name in LeaseSpec.env: {key!r}")
        env_exports.append(f"export {key}={shlex.quote(str(val))}")

    extra_step_args: list[str] = []
    for sarg in spec.step_args:
        cleaned_sarg = sarg.strip()
        if not cleaned_sarg or cleaned_sarg == "--input=none":
            continue
        if cleaned_sarg == "--gres=none":
            raise ValueError("LeaseSpec.step_args must not contain --gres=none")
        if cleaned_sarg.startswith("--container-workdir=") or cleaned_sarg.startswith("--mpi="):
            continue
        extra_step_args.append(cleaned_sarg)

    default_mounts = spec.resolved_mounts()

    def _build_step_srun_tokens(step: BrokerStepSpec, *, is_service: bool) -> list[str]:
        tokens = ["srun"]
        if is_service or (step.ntasks is not None and step.ntasks > 1):
            tokens.append("--mpi=pmix")
        if is_service and not any(
            arg == "--kill-on-bad-exit" or arg.startswith("--kill-on-bad-exit=")
            for arg in extra_step_args
        ):
            tokens.append("--kill-on-bad-exit=1")
        tokens.append("--input=none")
        if step.nodes is not None:
            tokens.append(f"--nodes={step.nodes}")
        if step.ntasks is not None:
            tokens.append(f"--ntasks={step.ntasks}")
        if step.ntasks_per_node is not None:
            tokens.append(f"--ntasks-per-node={step.ntasks_per_node}")
        if step.cpus_per_task is not None:
            tokens.append(f"--cpus-per-task={step.cpus_per_task}")
        if step.relative is not None:
            tokens.append(f"--relative={step.relative}")
        if step.overlap:
            tokens.append("--overlap")
        if spec.use_gres and step.gpus_per_node is not None and step.gpus_per_node > 0:
            tokens.append(f"--gres=gpu:{step.gpus_per_node}")
        tokens.append(f"--container-image={normalize_enroot_image(step.image)}")
        step_mounts = step.mounts or default_mounts
        if step_mounts:
            tokens.append(f"--container-mounts={','.join(step_mounts)}")
        if step.container_workdir:
            tokens.append(f"--container-workdir={step.container_workdir}")
        if step.container_name:
            tokens.append(f"--container-name={step.container_name}")
        tokens.extend(extra_step_args)
        tokens.extend(step.command)
        return tokens

    body: list[str] = [
        *sbatch_lines,
        "",
        "set -euo pipefail",
        "",
        'HEAD_NODE="$(scontrol show hostnames "${SLURM_JOB_NODELIST:-}" 2>/dev/null | head -n1 || true)"',
        'if [[ -z "$HEAD_NODE" ]]; then',
        '  HEAD_NODE="$(hostname -f 2>/dev/null || hostname)"',
        "fi",
        "export HEAD_NODE",
        f'export {eff_head_env}="$HEAD_NODE"',
    ]
    if env_exports:
        body.append("")
        body.extend(env_exports)
    if log_dir:
        body.append("")
        body.append(f"mkdir -p {shlex.quote(log_dir)}")

    cleanup_lines: list[str] = [
        "",
        "SERVICE_PIDS=()",
        "_MAIN_DONE=0",
        "cleanup() {",
        "  local rc=$?",
        "  trap - EXIT INT TERM",
        '  if [[ "$rc" -eq 0 && "${_MAIN_DONE:-0}" -eq 0 ]]; then',
        "    rc=143",
        "  fi",
        '  for pid in "${SERVICE_PIDS[@]+"${SERVICE_PIDS[@]}"}"; do',
        '    if [[ -n "$pid" ]]; then',
        '      kill -TERM -- "-$pid" 2>/dev/null || true',
        '      if kill -0 "$pid" 2>/dev/null; then',
        '        kill -TERM "$pid" 2>/dev/null || true',
        "      fi",
        "    fi",
        "  done",
        "  if [[ ${#SERVICE_PIDS[@]} -gt 0 ]]; then",
        "    sleep 2",
        "  fi",
        '  for pid in "${SERVICE_PIDS[@]+"${SERVICE_PIDS[@]}"}"; do',
        '    if [[ -n "$pid" ]]; then',
        '      kill -KILL -- "-$pid" 2>/dev/null || true',
        '      if kill -0 "$pid" 2>/dev/null; then',
        '        kill -KILL "$pid" 2>/dev/null || true',
        "      fi",
        "    fi",
        "  done",
        "  wait 2>/dev/null || true",
    ]
    if resolved_done_rc:
        done_parent = str(Path(resolved_done_rc).parent)
        cleanup_lines.extend(
            [
                f"  if [[ ! -s {shlex.quote(resolved_done_rc)} ]]; then",
                f"    mkdir -p {shlex.quote(done_parent)} 2>/dev/null || true",
            ]
        )
        if resolved_done_json:
            cleanup_lines.extend(
                [
                    '    _done_reason="error"',
                    '    if [[ "$rc" -eq 0 ]]; then',
                    '      _done_reason="exit"',
                    '    elif [[ "$rc" -eq 124 ]]; then',
                    '      _done_reason="timeout"',
                    "    fi",
                    f"    _done_json_tmp={shlex.quote(resolved_done_json)}.sbatch.tmp.$$",
                    (
                        '    printf \'{"execution_mode": "multistep", "job_id": %s, '
                        '"rc": %d, "reason": "%s", "token": %s}\\n\' '
                        f'{shlex.quote(json.dumps(resolved_name))} "$rc" "$_done_reason" '
                        f"{shlex.quote(json.dumps(resolved_done_token))} "
                        '> "$_done_json_tmp" 2>/dev/null '
                        f'&& mv -f "$_done_json_tmp" {shlex.quote(resolved_done_json)} 2>/dev/null || true'
                    ),
                ]
            )
        cleanup_lines.extend(
            [
                f"    _done_rc_tmp={shlex.quote(resolved_done_rc)}.sbatch.tmp.$$",
                '    printf \'%s\\n\' "$rc" > "$_done_rc_tmp" 2>/dev/null '
                f'&& mv -f "$_done_rc_tmp" {shlex.quote(resolved_done_rc)} 2>/dev/null || true',
                "  fi",
            ]
        )
    cleanup_lines.extend(
        [
            '  exit "$rc"',
            "}",
            "trap cleanup EXIT INT TERM",
            "",
        ]
    )
    body.extend(cleanup_lines)

    if svc_status_dir:
        body.extend(
            [
                f"SERVICE_STATUS_DIR={shlex.quote(svc_status_dir)}",
                'rm -rf "$SERVICE_STATUS_DIR" && mkdir -p "$SERVICE_STATUS_DIR"',
                "",
            ]
        )

    body.append("set -m")
    body.append("")
    for idx, step in enumerate(normalized_steps[:-1]):
        step_cmd = " ".join(
            shlex.quote(tok) for tok in _build_step_srun_tokens(step, is_service=True)
        )
        step_name = resolved_svc_names[idx]
        if svc_status_dir:
            status_file = f"{svc_status_dir}/{step_name}.rc"
            body.extend(
                [
                    f"# Service step {idx} ({step_name})",
                    "(",
                    "  set +m",
                    '  _srun_pid=""',
                    "  _fwd_sig() {",
                    '    local _sig_rc="$1"',
                    "    trap - INT TERM",
                    '    if [[ -n "$_srun_pid" ]]; then',
                    '      kill -TERM -- "-$_srun_pid" 2>/dev/null || true',
                    '      if kill -0 "$_srun_pid" 2>/dev/null; then',
                    '        kill -TERM "$_srun_pid" 2>/dev/null || true',
                    "      fi",
                    '      wait "$_srun_pid" 2>/dev/null || true',
                    "    fi",
                    '    exit "$_sig_rc"',
                    "  }",
                    "  trap '_fwd_sig 130' INT",
                    "  trap '_fwd_sig 143' TERM",
                    "  _step_rc=0",
                    f"  {step_cmd} </dev/null &",
                    "  _srun_pid=$!",
                    '  wait "$_srun_pid" || _step_rc=$?',
                    f'  if [[ "$_step_rc" -ne 0 || ! -s {shlex.quote(status_file)} ]]; then',
                    '    mkdir -p "$SERVICE_STATUS_DIR" 2>/dev/null || true',
                    f"    _rc_tmp={shlex.quote(status_file)}.srun.tmp.$$",
                    '    printf \'%s\\n\' "$_step_rc" > "$_rc_tmp" 2>/dev/null '
                    f'&& mv -f "$_rc_tmp" {shlex.quote(status_file)} 2>/dev/null || true',
                    "  fi",
                    '  exit "$_step_rc"',
                    ") &",
                    "SERVICE_PIDS+=($!)",
                    "",
                ]
            )
        else:
            body.append(f"# Service step {idx}")
            body.append(f"{step_cmd} </dev/null &")
            body.append("SERVICE_PIDS+=($!)")
            body.append("")
    body.append("set +m")
    body.append("")

    if svc_status_dir:
        body.append("sleep 1")
        body.append("")

    main_step = normalized_steps[-1]
    main_cmd = " ".join(
        shlex.quote(tok) for tok in _build_step_srun_tokens(main_step, is_service=False)
    )
    body.extend(
        [
            f"# Main step {len(normalized_steps) - 1}",
            "MAIN_RC=0",
            f"{main_cmd} || MAIN_RC=$?",
            "_MAIN_DONE=1",
            'exit "$MAIN_RC"',
        ]
    )
    return "\n".join(body) + "\n"


@dataclass(frozen=True)
class CommandOutput:
    """Captured stdout/stderr/returncode returned by a :data:`LeaseCommandRunner`."""

    returncode: int
    stdout: str = ""
    stderr: str = ""


LeaseCommandRunner = Callable[[Sequence[str]], CommandOutput]


@dataclass(frozen=True)
class AccessPreflightResult:
    """Outcome of cluster mount and connectivity preflight checks."""

    ok: bool
    reconnected: bool
    checked_mounts: tuple[str, ...]
    detail: str
    skill: str = ""
    auth_hint_cmd: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this access preflight result to a JSON-compatible dictionary."""
        return {
            "ok": self.ok,
            "reconnected": self.reconnected,
            "checked_mounts": list(self.checked_mounts),
            "detail": self.detail,
            "skill": self.skill,
            "auth_hint_cmd": list(self.auth_hint_cmd),
        }


def _format_access_failure_detail(
    reason: str,
    *,
    skill: str,
    auth_hint_cmd: Sequence[str],
    output: CommandOutput | None = None,
) -> str:
    parts = [reason]
    if output is not None:
        snippet = _sanitize_access_error(output.stderr or output.stdout)
        if snippet:
            parts.append(f"output: {snippet}")
    if skill:
        parts.append(f"skill: {skill}")
    if auth_hint_cmd:
        parts.append(f"run manually: {shlex.join(str(tok) for tok in auth_hint_cmd)}")
    return "; ".join(parts)


def run_access_preflight(
    access_spec: AccessSpec | Mapping[str, Any] | None,
    *,
    command_runner: LeaseCommandRunner | None = None,
) -> AccessPreflightResult:
    """Verify configured local mount readability and cluster access connectivity.

    Execution order:
    1. When ``mount_map`` is configured, verify every mapped local mount directory exists and is
       readable (failing fast on stale or unmounted paths).
    2. When ``check_cmd`` is configured, run the liveness probe. On failure, if ``reconnect_cmd``
       is configured, attempt one non-interactive reconnect and re-run ``check_cmd``.
    3. On persistent failure, return ``ok=False`` with ``skill`` and ``auth_hint_cmd`` guidance
       while scrubbing any credential/token-like strings from command output.
    """
    if access_spec is None:
        return AccessPreflightResult(
            ok=True,
            reconnected=False,
            checked_mounts=(),
            detail="no access preflight configured",
        )
    spec = access_spec if isinstance(access_spec, AccessSpec) else AccessSpec.from_dict(access_spec)

    checked_mounts: list[str] = []
    if spec.mount_map:
        for _remote_prefix, local_prefix in sorted(spec.mount_map.items()):
            local_path = Path(local_prefix)
            readable = False
            try:
                if local_path.is_dir() and os.access(local_path, os.R_OK | os.X_OK):
                    with os.scandir(local_path) as it:
                        next(it, None)
                    readable = True
            except OSError:
                readable = False
            if not readable:
                detail = _format_access_failure_detail(
                    f"local mount path {str(local_path)!r} is missing or unreadable",
                    skill=spec.skill,
                    auth_hint_cmd=spec.auth_hint_cmd,
                )
                return AccessPreflightResult(
                    ok=False,
                    reconnected=False,
                    checked_mounts=tuple(checked_mounts),
                    detail=detail,
                    skill=spec.skill,
                    auth_hint_cmd=spec.auth_hint_cmd,
                )
            checked_mounts.append(str(local_path))

    checked_tuple = tuple(checked_mounts)
    if not spec.check_cmd:
        return AccessPreflightResult(
            ok=True,
            reconnected=False,
            checked_mounts=checked_tuple,
            detail=(
                f"access preflight passed ({len(checked_tuple)} mount(s) verified)"
                if checked_tuple
                else "access preflight passed (no checks configured)"
            ),
            skill=spec.skill,
            auth_hint_cmd=spec.auth_hint_cmd,
        )

    runner: LeaseCommandRunner = command_runner or _make_direct_broker_runner(
        timeout_seconds=DEFAULT_SLURM_TIMEOUT_S
    )
    probe_res = runner(spec.check_cmd)
    if probe_res.returncode == 0:
        return AccessPreflightResult(
            ok=True,
            reconnected=False,
            checked_mounts=checked_tuple,
            detail="access preflight check succeeded",
            skill=spec.skill,
            auth_hint_cmd=spec.auth_hint_cmd,
        )

    if spec.reconnect_cmd:
        recon_res = runner(spec.reconnect_cmd)
        if recon_res.returncode == 0:
            recheck_res = runner(spec.check_cmd)
            if recheck_res.returncode == 0:
                return AccessPreflightResult(
                    ok=True,
                    reconnected=True,
                    checked_mounts=checked_tuple,
                    detail="access preflight check succeeded after reconnect",
                    skill=spec.skill,
                    auth_hint_cmd=spec.auth_hint_cmd,
                )
            detail = _format_access_failure_detail(
                f"access check still failed after reconnect (rc={recheck_res.returncode})",
                skill=spec.skill,
                auth_hint_cmd=spec.auth_hint_cmd,
                output=recheck_res,
            )
            return AccessPreflightResult(
                ok=False,
                reconnected=False,
                checked_mounts=checked_tuple,
                detail=detail,
                skill=spec.skill,
                auth_hint_cmd=spec.auth_hint_cmd,
            )
        detail = _format_access_failure_detail(
            f"access check failed (rc={probe_res.returncode}) and reconnect failed "
            f"(rc={recon_res.returncode})",
            skill=spec.skill,
            auth_hint_cmd=spec.auth_hint_cmd,
            output=recon_res,
        )
        return AccessPreflightResult(
            ok=False,
            reconnected=False,
            checked_mounts=checked_tuple,
            detail=detail,
            skill=spec.skill,
            auth_hint_cmd=spec.auth_hint_cmd,
        )

    detail = _format_access_failure_detail(
        f"access check failed (rc={probe_res.returncode})",
        skill=spec.skill,
        auth_hint_cmd=spec.auth_hint_cmd,
        output=probe_res,
    )
    return AccessPreflightResult(
        ok=False,
        reconnected=False,
        checked_mounts=checked_tuple,
        detail=detail,
        skill=spec.skill,
        auth_hint_cmd=spec.auth_hint_cmd,
    )


def make_slurm_runner(
    *,
    helper_path: str | Path | None = None,
    python_bin: str | Path | None = None,
    target: str = "login",
    timeout_seconds: int = DEFAULT_SLURM_TIMEOUT_S,
    helper_extra_args: Sequence[str] | None = None,
    helper_cmd: Sequence[str] | None = None,
) -> LeaseCommandRunner:
    """Create a :data:`LeaseCommandRunner` via an optional SSH helper or local Slurm CLI.

    When ``helper_path`` (or ``PERFOPT_SLURM_HELPER`` or ``helper_cmd``) is configured,
    commands are delegated to ``<helper_prefix...> exec [helper_extra_args...] --target <target>
    --timeout-seconds <N> -- <argv...>``. Otherwise ``<argv...>`` runs directly on
    the local Slurm host.
    """
    explicit_helper = str(helper_path).strip() if helper_path is not None else ""
    env_helper = default_slurm_helper()
    extra = (
        tuple(str(a) for a in helper_extra_args if str(a).strip())
        if helper_extra_args is not None
        else default_slurm_helper_args()
    )

    helper_prefix: list[str] = []
    merged_extra: tuple[str, ...] = extra
    if explicit_helper or env_helper:
        helper = explicit_helper or env_helper
        py = str(python_bin).strip() if python_bin is not None else default_slurm_python()
        helper_prefix = [py, helper]
    elif helper_cmd:
        cmd_py, cmd_script, cmd_extra = split_helper_cmd(helper_cmd)
        if cmd_script:
            env_py = os.environ.get(ENV_SLURM_PYTHON, "").strip()
            eff_py = (
                str(python_bin).strip()
                if python_bin is not None and str(python_bin).strip()
                else (env_py or cmd_py or ("python3" if cmd_script.endswith(".py") else ""))
            )
            helper_prefix = [eff_py, cmd_script] if eff_py else [cmd_script]
            if cmd_extra and not extra:
                merged_extra = cmd_extra
            elif cmd_extra and extra != cmd_extra:
                merged_extra = (*cmd_extra, *extra)

    has_target_flag = any(a == "--target" or a.startswith("--target=") for a in merged_extra)

    def _run(remote_argv: Sequence[str]) -> CommandOutput:
        if helper_prefix:
            cmd = [
                *helper_prefix,
                "exec",
                *merged_extra,
                *([] if has_target_flag else ["--target", target]),
                "--timeout-seconds",
                str(int(timeout_seconds)),
                "--",
                *(str(a) for a in remote_argv),
            ]
        else:
            cmd = [str(a) for a in remote_argv]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=max(5, int(timeout_seconds) + 5),
                check=False,
            )
            return CommandOutput(
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        except subprocess.TimeoutExpired:
            return CommandOutput(returncode=124, stdout="", stderr="slurm command timed out")
        except OSError as exc:
            return CommandOutput(returncode=2, stdout="", stderr=str(exc))

    return _run


@dataclass(frozen=True)
class LeaseDecision:
    """Structured decision emitted by :meth:`LeaseSupervisor.inspect_lease_and_spool`."""

    action: LeaseAction
    reason: str
    state: LeaseState
    session_health: SessionHealthStatus
    slurm_job_state: str
    successor_slurm_state: str = ""
    successor_job_id: str = ""
    executed: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize this decision to a JSON-compatible dictionary."""
        return {
            "action": self.action,
            "reason": self.reason,
            "state": self.state.to_dict(),
            "session_health": self.session_health.to_dict(),
            "slurm_job_state": self.slurm_job_state,
            "successor_slurm_state": self.successor_slurm_state,
            "successor_job_id": self.successor_job_id,
            "executed": self.executed,
        }


@dataclass(frozen=True)
class LeaseDemandDecision:
    """Structured decision emitted by demand-driven pending-job lease provisioning."""

    action: LeaseDemandAction
    job_id: str = ""
    nodes: int = 0
    wall_time: str = ""
    reason: str = ""
    pending_jobs: tuple[str, ...] = ()
    reclaimed: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this demand decision to a JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "action": self.action,
            "job_id": self.job_id,
            "nodes": self.nodes,
            "wall_time": self.wall_time,
            "reason": self.reason,
            "pending_jobs": list(self.pending_jobs),
        }
        if self.reclaimed:
            out["reclaimed"] = [dict(item) for item in self.reclaimed]
        return out


def _parse_nonneg_duration_seconds_lease(value: int | float | str | None) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        val = int(round(float(value)))
        return val if val >= 0 else None
    text = str(value).strip()
    if not text:
        return None
    lower = text.lower()
    if lower in ("not_set", "unlimited", "infinite", "none", "n/a"):
        return None
    try:
        num = float(text)
    except ValueError:
        pass
    else:
        val = int(round(num))
        return val if val >= 0 else None
    unit_m = _LEASE_DURATION_UNIT_RE.match(text)
    if unit_m:
        qty = float(unit_m.group(1))
        unit = unit_m.group(2).lower()
        mult = {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]
        val = int(round(qty * mult))
        return val if val >= 0 else None
    hms_m = _LEASE_DURATION_HMS_RE.match(text)
    if hms_m:
        days = int(hms_m.group(1) or 0)
        first = int(hms_m.group(2))
        second = int(hms_m.group(3))
        third = hms_m.group(4)
        if third is not None:
            total = days * 86400 + first * 3600 + second * 60 + int(third)
        elif days > 0:
            total = days * 86400 + first * 3600 + second * 60
        else:
            total = first * 60 + second
        return total if total >= 0 else None
    return None


def _parse_positive_duration_seconds_lease(value: int | float | str | None) -> int | None:
    parsed = _parse_nonneg_duration_seconds_lease(value)
    if parsed is None or parsed <= 0:
        return None
    return parsed


def _format_slurm_wall_time(seconds: int) -> str:
    total = max(60, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def parse_pending_spool_demands(
    spool_local_dir: str | Path,
    *,
    default_gpus_per_node: int | None = None,
    gpus_per_node: int | None = None,
) -> list[dict[str, Any]]:
    """Parse ``#spool:`` headers from ``<spool>/pending/*.sh`` into pending demand records.

    Returns a list of dicts containing ``job_id``, ``gpus`` (``int`` or ``None`` for
    ``gpus=all`` when ``default_gpus_per_node`` / ``gpus_per_node`` is unset), ``wall_s``
    (integer seconds, ``0`` if unspecified), and ``nodes`` (integer >= 1, parsed from
    ``nodes=<K>`` or derived as ``ceil(gpus / gpus_per_node)`` when omitted).
    """
    eff_gpn = gpus_per_node if gpus_per_node is not None else default_gpus_per_node
    if eff_gpn is not None and (
        isinstance(eff_gpn, bool) or not isinstance(eff_gpn, int) or eff_gpn < 1
    ):
        raise ValueError(f"gpus_per_node must be an integer >= 1, got {eff_gpn!r}")
    root = Path(spool_local_dir)
    pending_dir = root / "pending"
    if not pending_dir.is_dir():
        return []
    cancel_dir = root / "cancel"

    demands: list[dict[str, Any]] = []
    for script_path in sorted(pending_dir.glob("*.sh")):
        if script_path.name.startswith(".") or not script_path.is_file():
            continue
        job_id = script_path.stem
        if (cancel_dir / job_id).exists():
            continue
        try:
            text = script_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            if _is_mount_unreachable_oserror(exc):
                raise
            continue

        header_kv: dict[str, str] = {}
        for line in text.splitlines()[:_SPOOL_HEADER_SCAN_LINES]:
            stripped = line.strip()
            if not stripped.startswith("#spool:"):
                continue
            for token in stripped[len("#spool:") :].split():
                key, sep, val = token.partition("=")
                if sep and key:
                    header_kv[key.strip().lower()] = val.strip()

        nodes = 1
        has_explicit_nodes = False
        if "nodes" in header_kv:
            try:
                parsed_nodes = int(header_kv["nodes"])
                if parsed_nodes >= 1:
                    nodes = parsed_nodes
                    has_explicit_nodes = True
            except ValueError:
                nodes = 1

        gpus: int | None
        raw_gpus = header_kv.get("gpus")
        if raw_gpus is None:
            if job_id.startswith("free-"):
                gpus = 0
            elif eff_gpn is not None:
                gpus = int(eff_gpn) * nodes
            else:
                gpus = None
        elif raw_gpus.lower() == "all":
            gpus = int(eff_gpn) * nodes if eff_gpn is not None else None
        else:
            try:
                gpus = max(0, int(raw_gpus))
            except ValueError:
                gpus = int(eff_gpn) * nodes if eff_gpn is not None else None

        if not has_explicit_nodes and gpus is not None and gpus > 0 and eff_gpn is not None:
            nodes = max(1, math.ceil(gpus / int(eff_gpn)))

        wall_s = _parse_nonneg_duration_seconds_lease(header_kv.get("wall")) or 0
        demands.append(
            {
                "job_id": job_id,
                "gpus": gpus,
                "wall_s": int(wall_s),
                "nodes": nodes,
            }
        )
    return demands


def _extract_spool_script_token(script_text: str) -> str:
    for line in script_text.splitlines()[:_SPOOL_HEADER_SCAN_LINES]:
        stripped = line.strip()
        if not stripped.startswith("#spool:"):
            continue
        for entry in stripped[len("#spool:") :].split():
            key, sep, val = entry.partition("=")
            if sep and key.strip().lower() == "token":
                return val.strip()
    return ""


def failover_pending_jobs_for_maintenance(
    spool_local_dir: str | Path,
    *,
    reason: str = MAINTENANCE_BLOCKED_REASON,
    detail: str = "",
    rc: int = RC_MAINTENANCE_BLOCKED,
) -> list[str]:
    """Fail over stranded ``pending/*.sh`` scripts on a maintenance-blocked spool.

    Removes each non-cancelled, non-running ``pending/<id>.sh`` script and atomically
    writes ``done/<id>.json`` followed by ``done/<id>.rc`` (``75`` / ``EX_TEMPFAIL`` by
    default) so ``WAITING_JOB`` pollers wake immediately and re-route to a healthy site.
    """
    root = Path(spool_local_dir)
    pending_dir = root / "pending"
    try:
        if not pending_dir.is_dir():
            return []
        script_paths = sorted(pending_dir.glob("*.sh"))
    except OSError as exc:
        logger.warning(
            "unable to scan pending dir %s for maintenance failover: %s", pending_dir, exc
        )
        return []

    cancel_dir = root / "cancel"
    running_dir = root / "running"
    done_dir = root / "done"
    eff_reason = str(reason or "").strip() or MAINTENANCE_BLOCKED_REASON
    eff_detail = str(detail or "").strip()
    eff_rc = int(rc)
    failed_over: list[str] = []

    for script_path in script_paths:
        try:
            if script_path.name.startswith(".") or not script_path.is_file():
                continue
            job_id = script_path.stem
            if (cancel_dir / job_id).exists() or (running_dir / f"{job_id}.sh").exists():
                continue
            script_text = script_path.read_text(encoding="utf-8", errors="replace")
            token = _extract_spool_script_token(script_text)
            script_path.unlink()
            payload: dict[str, Any] = {
                "name": job_id,
                "rc": eff_rc,
                "reason": eff_reason,
                "token": token,
                "ended": _utc_now_iso(),
            }
            if eff_detail:
                payload["detail"] = eff_detail
            _write_json_atomic(done_dir / f"{job_id}.json", payload)
            _write_text_atomic(done_dir / f"{job_id}.rc", f"{eff_rc}\n")
        except OSError as exc:
            logger.warning("maintenance failover I/O error on %s: %s", script_path, exc)
            continue
        failed_over.append(job_id)

    return failed_over


def compute_maintenance_backoff_s(
    streak: int,
    *,
    base_cooldown_s: float = DEFAULT_MAINTENANCE_COOLDOWN_S,
    max_cooldown_s: float = DEFAULT_MAINTENANCE_MAX_COOLDOWN_S,
) -> float:
    """Compute exponential maintenance cooldown duration (default 600s -> 1800s -> 3600s)."""
    base = float(base_cooldown_s)
    if not math.isfinite(base) or base <= 0.0:
        return 0.0
    step = min(max(1, int(streak)) - 1, len(_MAINTENANCE_BACKOFF_MULTIPLIERS) - 1)
    eff_max = max(float(max_cooldown_s), base)
    return min(base * _MAINTENANCE_BACKOFF_MULTIPLIERS[step], eff_max)


def read_site_maintenance(spool_local_dir: str | Path | None) -> dict[str, Any] | None:
    """Read ``<spool_local_dir>/.site_maintenance.json`` if present and valid."""
    if spool_local_dir is None:
        return None
    path = Path(spool_local_dir) / SITE_MAINTENANCE_FILENAME
    try:
        if not path.is_file():
            return None
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        logger.warning("unable to read site maintenance state %s: %s", path, exc)
        return None
    except ValueError:
        return None
    if not isinstance(loaded, Mapping):
        return None
    raw_until = loaded.get("until_epoch")
    if isinstance(raw_until, bool) or not isinstance(raw_until, (int, float)):
        return None
    until_epoch = float(raw_until)
    if not math.isfinite(until_epoch):
        return None
    raw_streak = loaded.get("streak", 1)
    if isinstance(raw_streak, bool) or not isinstance(raw_streak, (int, float)):
        streak = 1
    else:
        streak = max(1, int(raw_streak))
    return {
        "site_id": str(loaded.get("site_id") or "").strip(),
        "reason": str(loaded.get("reason") or "").strip(),
        "until_epoch": until_epoch,
        "streak": streak,
        "updated_at": str(loaded.get("updated_at") or "").strip(),
    }


def write_site_maintenance(
    spool_local_dir: str | Path | None,
    *,
    site_id: str,
    reason: str,
    until_epoch: float,
    streak: int,
    updated_at: str | None = None,
) -> Path | None:
    """Atomically persist ``.site_maintenance.json`` under an existing local spool directory."""
    if spool_local_dir is None:
        return None
    root = Path(spool_local_dir)
    try:
        if not root.is_dir():
            return None
    except OSError as exc:
        logger.warning("unable to access spool dir %s to write maintenance state: %s", root, exc)
        return None
    payload = {
        "site_id": str(site_id or "").strip(),
        "reason": str(reason or "").strip(),
        "until_epoch": float(until_epoch),
        "streak": max(1, int(streak)),
        "updated_at": (updated_at or "").strip() or _utc_now_iso(),
    }
    try:
        return _write_json_atomic(root / SITE_MAINTENANCE_FILENAME, payload)
    except OSError as exc:
        logger.warning("unable to write site maintenance state under %s: %s", root, exc)
        return None


def clear_site_maintenance(spool_local_dir: str | Path | None) -> bool:
    """Delete ``<spool_local_dir>/.site_maintenance.json`` if present."""
    if spool_local_dir is None:
        return False
    path = Path(spool_local_dir) / SITE_MAINTENANCE_FILENAME
    try:
        if path.is_file():
            path.unlink()
            return True
    except OSError as exc:
        logger.warning("unable to clear site maintenance state %s: %s", path, exc)
        return False
    return False


def _safe_nonneg_float(value: Any) -> float:
    if value is None or isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    try:
        return max(0.0, float(str(value).strip()))
    except ValueError:
        parsed = _parse_nonneg_duration_seconds_lease(value)
        return float(parsed) if parsed is not None else 0.0


def _inspect_alive_watcher_allocations(
    spool_local_dir: Path,
    *,
    now: float,
    stale_s: float,
) -> tuple[list[dict[str, Any]], set[str], set[str], float, int]:
    """Inspect ``<spool>/watchers/*.json`` and return running-aware alive allocation capacity."""
    records_by_key: dict[str, dict[str, Any]] = {}
    watchers_dir = spool_local_dir / "watchers"
    candidates: list[Path] = []
    if watchers_dir.is_dir():
        candidates.extend(sorted(watchers_dir.glob("*.json")))
    snapshot = spool_local_dir / "status.json"
    if snapshot.is_file():
        candidates.append(snapshot)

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
        wkey = str(loaded.get("watcher") or path.stem)
        held = records_by_key.get(wkey)
        try:
            ts = float(loaded["alive_epoch"])
        except (TypeError, ValueError):
            continue
        if held is None or ts > float(held["alive_epoch"]):
            records_by_key[wkey] = loaded

    alive_job_ids: set[str] = set()
    stale_job_ids: set[str] = set()
    grouped: dict[str, dict[str, Any]] = {}

    for wkey, rec in records_by_key.items():
        slurm_job = str(rec.get("slurm_job") or "").strip()
        try:
            age = max(0.0, now - float(rec["alive_epoch"]))
        except (TypeError, ValueError):
            continue
        if age > stale_s:
            if slurm_job:
                stale_job_ids.add(slurm_job)
            continue

        if slurm_job:
            alive_job_ids.add(slurm_job)

        rem_s: float | None = None
        if rec.get("ends_at_epoch") is not None:
            try:
                rem_s = max(0.0, float(rec["ends_at_epoch"]) - now)
            except (TypeError, ValueError):
                rem_s = None
        if rem_s is None and rec.get("remaining_s") is not None:
            try:
                rem_s = max(0.0, float(rec["remaining_s"]))
            except (TypeError, ValueError):
                rem_s = None

        quarantined = {str(d) for d in (rec.get("quarantined") or ())}
        devices = rec.get("devices")
        if isinstance(devices, list):
            w_gpus = sum(1 for d in devices if str(d) not in quarantined)
        elif isinstance(rec.get("gpus"), int) and not isinstance(rec.get("gpus"), bool):
            w_gpus = max(0, int(rec["gpus"]))
        else:
            w_gpus = 0

        raw_running = rec.get("running")
        running_items = (
            [item for item in raw_running if isinstance(item, Mapping)]
            if isinstance(raw_running, list)
            else []
        )
        w_running_rem_s = max(
            (
                max(
                    0.0,
                    _safe_nonneg_float(item.get("wall_s"))
                    - _safe_nonneg_float(item.get("elapsed_s")),
                )
                for item in running_items
            ),
            default=0.0,
        )

        raw_free = rec.get("free")
        if isinstance(raw_free, list):
            w_free_gpus = sum(1 for d in raw_free if str(d) not in quarantined)
        elif running_items:
            busy_gpus = 0
            for item in running_items:
                item_devs = item.get("devices")
                if isinstance(item_devs, list):
                    busy_gpus += len(item_devs)
                else:
                    item_gpus = item.get("gpus")
                    if isinstance(item_gpus, int) and not isinstance(item_gpus, bool):
                        busy_gpus += max(0, int(item_gpus))
            w_free_gpus = max(0, w_gpus - busy_gpus)
        else:
            w_free_gpus = w_gpus

        w_holds_gpu = any(
            bool(item.get("devices"))
            or (
                isinstance(item.get("gpus"), int)
                and not isinstance(item.get("gpus"), bool)
                and int(item["gpus"]) > 0
            )
            for item in running_items
        )
        w_is_idle_node = w_gpus > 0 and w_free_gpus >= w_gpus and not w_holds_gpu

        group_key = slurm_job or wkey
        entry = grouped.get(group_key)
        if entry is None:
            grouped[group_key] = {
                "key": group_key,
                "slurm_job": slurm_job,
                "nodes": 1,
                "idle_nodes": 1 if w_is_idle_node else 0,
                "node_total_gpus": [w_gpus],
                "node_free_gpus": [w_free_gpus],
                "node_idle": [w_is_idle_node],
                "gpus": w_gpus,
                "free_gpus": w_free_gpus,
                "remaining_s": rem_s,
                "running_rem_s": w_running_rem_s,
            }
        else:
            entry["nodes"] = int(entry["nodes"]) + 1
            entry["idle_nodes"] = int(entry["idle_nodes"]) + (1 if w_is_idle_node else 0)
            entry["node_total_gpus"].append(w_gpus)
            entry["node_free_gpus"].append(w_free_gpus)
            entry["node_idle"].append(w_is_idle_node)
            entry["gpus"] = int(entry["gpus"]) + w_gpus
            entry["free_gpus"] = int(entry["free_gpus"]) + w_free_gpus
            entry["running_rem_s"] = max(float(entry["running_rem_s"]), w_running_rem_s)
            if rem_s is not None:
                prev_rem = entry["remaining_s"]
                entry["remaining_s"] = rem_s if prev_rem is None else min(float(prev_rem), rem_s)

    allocations = list(grouped.values())
    for alloc in allocations:
        rem = alloc["remaining_s"]
        alloc["effective_after_running_s"] = (
            None if rem is None else max(0.0, float(rem) - float(alloc["running_rem_s"]))
        )
    max_alive_gpus = max((int(a["gpus"]) for a in allocations), default=0)
    known_rems = [float(a["remaining_s"]) for a in allocations if a["remaining_s"] is not None]
    if any(a["remaining_s"] is None for a in allocations):
        max_alive_rem = float("inf")
    else:
        max_alive_rem = max(known_rems, default=0.0)
    return allocations, alive_job_ids, stale_job_ids, max_alive_rem, max_alive_gpus


def _parse_squeue_active_jobs(stdout: str) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    known_states = ACTIVE_SLURM_STATES | TERMINAL_SLURM_STATES
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line or "|" not in line:
            continue
        parts = line.split("|", 6)
        if len(parts) < 5:
            continue
        job_id = parts[0].strip()
        if not job_id or job_id.upper() == "JOBID":
            continue
        col1_state = _SHORT_SLURM_STATES.get(parts[1].strip().upper(), parts[1].strip().upper())
        col2_state = _SHORT_SLURM_STATES.get(parts[2].strip().upper(), parts[2].strip().upper())
        if col1_state not in known_states and col2_state in known_states and len(parts) >= 6:
            # Support `%i|%j|%T|%D|%l|%M|%R` ordering in addition to `%i|%T|%D|%l|%L|%j|%R`.
            jobs.append(
                {
                    "job_id": job_id,
                    "job_name": parts[1].strip(),
                    "state": col2_state,
                    "nodes": parts[3].strip(),
                    "time_limit": parts[4].strip(),
                    "time_elapsed": parts[5].strip(),
                    "reason": parts[6].strip() if len(parts) > 6 else "",
                }
            )
            continue
        jobs.append(
            {
                "job_id": job_id,
                "state": col1_state if col1_state in known_states else parts[1].strip(),
                "nodes": parts[2].strip(),
                "time_limit": parts[3].strip(),
                "time_left": parts[4].strip(),
                "job_name": parts[5].strip() if len(parts) > 5 else "",
                "reason": parts[6].strip() if len(parts) > 6 else "",
            }
        )
    return jobs


def list_active_slurm_jobs(
    runner: LeaseCommandRunner,
    *,
    partition: str = "",
) -> list[dict[str, Any]]:
    """Query active Slurm jobs owned by the current user via ``squeue --me``.

    Requests ``%i|%T|%D|%l|%L|%j|%R`` so the trailing ``reason`` column preserves
    parentheses and commas verbatim (e.g. ``(ReqNodeNotAvail, Reserved for maintenance)``).
    Raises :class:`RuntimeError` on transport/auth failures so callers can hold
    conservatively without double-submitting leases.
    """
    argv = ["squeue", "-h", "--me", "-o", "%i|%T|%D|%l|%L|%j|%R"]
    if partition.strip():
        argv.extend(["-p", partition.strip()])
    sq_res = runner(argv)
    if _is_transport_or_auth_error(sq_res):
        raise RuntimeError(
            f"squeue query failed with transport/auth error (rc={sq_res.returncode})"
        )
    if sq_res.returncode != 0:
        return []
    return _parse_squeue_active_jobs(sq_res.stdout)


def _extract_entry_reason(entry: Mapping[str, Any]) -> str:
    for key in (
        "reason",
        "Reason",
        "state_reason",
        "StateReason",
        "pending_reason",
        "nodelist_reason",
        "NODELIST(REASON)",
    ):
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _extract_entry_int(entry: Mapping[str, Any], keys: Sequence[str]) -> int | None:
    for key in keys:
        val = entry.get(key)
        if val is None or isinstance(val, bool):
            continue
        if isinstance(val, (int, float)):
            ival = int(val)
            if ival > 0:
                return ival
        elif isinstance(val, str) and val.strip().isdigit():
            ival = int(val.strip())
            if ival > 0:
                return ival
    return None


def _extract_entry_duration_s(entry: Mapping[str, Any], keys: Sequence[str]) -> int | None:
    for key in keys:
        if key not in entry:
            continue
        parsed = _parse_nonneg_duration_seconds_lease(entry.get(key))
        if parsed is not None:
            return parsed
    return None


def _count_slurm_nodelist_nodes(node_list: Any) -> int | None:
    """Count nodes represented by a Slurm compressed nodelist expression.

    Supports single hosts (``node-T18`` -> 1), comma-separated hosts (``a,b,c`` -> 3),
    bracketed lists/ranges (``rack01-T[11,13-14]`` -> 3, ``host[01-04,07]`` -> 5), and
    multi-dimensional bracket expressions (``rack[01-02]-T[01-03]`` -> 6). Returns
    ``None`` for empty/placeholder or malformed expressions.
    """
    if not isinstance(node_list, str):
        return None
    raw = node_list.strip()
    if not raw or raw.lower() in _NODELIST_EMPTY_TOKENS:
        return None

    terms: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(raw):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth < 0:
                return None
        elif ch == "," and depth == 0:
            terms.append(raw[start:idx].strip())
            start = idx + 1
    if depth != 0:
        return None
    terms.append(raw[start:].strip())

    total = 0
    for term in terms:
        if not term:
            continue
        if any(c.isspace() for c in term):
            return None
        matches = list(_NODELIST_BRACKET_RE.finditer(term))
        stripped = _NODELIST_BRACKET_RE.sub("", term)
        if "[" in stripped or "]" in stripped:
            return None
        if not matches:
            total += 1
            continue
        term_count = 1
        for match in matches:
            body = match.group(1).strip()
            if not body:
                return None
            group_count = 0
            for part in body.split(","):
                tok = part.strip()
                if not tok:
                    return None
                if "-" in tok:
                    bounds = tok.split("-")
                    if len(bounds) != 2 or not bounds[0].isdigit() or not bounds[1].isdigit():
                        return None
                    lo, hi = int(bounds[0]), int(bounds[1])
                    if hi < lo:
                        return None
                    group_count += hi - lo + 1
                elif tok.isdigit():
                    group_count += 1
                else:
                    return None
            if group_count <= 0:
                return None
            term_count *= group_count
        total += term_count

    return total if total > 0 else None


def _read_submitted_leases(spool_root: Path) -> dict[str, dict[str, Any]]:
    """Load persisted self-submitted lease metadata from ``<spool>/.submitted_leases.json``."""
    path = spool_root / SUBMITTED_LEASES_FILENAME
    try:
        if not path.is_file():
            return {}
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(loaded, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for raw_jid, raw_meta in loaded.items():
        jid = str(raw_jid or "").strip()
        if not jid or not isinstance(raw_meta, Mapping):
            continue
        nodes = _extract_entry_int(raw_meta, ("nodes",))
        if nodes is None:
            continue
        wall_s = _extract_entry_duration_s(raw_meta, ("wall_s",))
        item: dict[str, Any] = {
            "nodes": nodes,
            "wall_s": int(wall_s) if wall_s is not None else 0,
        }
        raw_sub = raw_meta.get("submitted_at")
        if (
            isinstance(raw_sub, (int, float))
            and not isinstance(raw_sub, bool)
            and math.isfinite(float(raw_sub))
        ):
            item["submitted_at"] = float(raw_sub)
        out[jid] = item
    return out


def _write_submitted_leases(
    spool_root: Path,
    records: Mapping[str, Mapping[str, Any]],
) -> None:
    """Atomically persist self-submitted lease metadata under ``spool_root`` (best-effort)."""
    path = spool_root / SUBMITTED_LEASES_FILENAME
    payload: dict[str, dict[str, Any]] = {}
    for raw_jid, raw_meta in sorted(records.items()):
        jid = str(raw_jid or "").strip()
        if not jid or not isinstance(raw_meta, Mapping):
            continue
        nodes = _extract_entry_int(raw_meta, ("nodes",))
        if nodes is None:
            continue
        wall_s = _extract_entry_duration_s(raw_meta, ("wall_s",))
        item: dict[str, Any] = {
            "nodes": nodes,
            "wall_s": int(wall_s) if wall_s is not None else 0,
        }
        raw_sub = raw_meta.get("submitted_at")
        if (
            isinstance(raw_sub, (int, float))
            and not isinstance(raw_sub, bool)
            and math.isfinite(float(raw_sub))
        ):
            item["submitted_at"] = float(raw_sub)
        payload[jid] = item
    try:
        if not payload and not path.exists():
            return
        if not spool_root.is_dir():
            return
        _write_json_atomic(path, payload)
    except OSError as exc:
        logger.debug("unable to persist %s: %s", path, exc)


def _record_submitted_lease(
    spool_root: Path,
    submitted_leases: dict[str, dict[str, Any]],
    *,
    job_id: str,
    nodes: int,
    wall_s: int,
    submitted_at: float,
) -> None:
    """Record a newly submitted lease's ``(nodes, wall_s)`` in memory and on disk."""
    jid = str(job_id or "").strip()
    if not jid:
        return
    submitted_leases[jid] = {
        "nodes": max(1, int(nodes)),
        "wall_s": max(0, int(wall_s)),
        "submitted_at": float(submitted_at),
    }
    _write_submitted_leases(spool_root, submitted_leases)


def _collect_pool_active_leases(
    active_entries: Sequence[Mapping[str, Any]],
    *,
    spec: LeaseSpec,
    spool_local_dir: Path,
    spec_wall_s: int,
    gpn: int,
    alive_job_ids: set[str],
    stale_job_ids: set[str],
    allocations: Sequence[Mapping[str, Any]],
    enforce_name_prefix: bool = False,
    submitted_leases: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Filter active cluster jobs to leases belonging to this pool and classify their state."""
    known_watcher_job_ids = alive_job_ids | stale_job_ids
    allowed_spools = {os.path.normpath(str(spool_local_dir))}
    if spec.spool.strip():
        allowed_spools.add(os.path.normpath(spec.spool.strip()))

    explicit_job_name = spec.job_name.strip()
    resolved_name = spec.resolved_job_name()
    base_prefix = _sanitize_broker_name(resolved_name, max_len=40)
    limit_keys = ("wall_s", "wall_time", "time_limit", "TimeLimit", "timelimit", "time")
    rem_keys = ("remaining_s", "time_left", "TimeLeft", "remaining")

    active_leases: list[dict[str, Any]] = []
    seen_jids: set[str] = set()
    for entry in active_entries:
        jid = _extract_broker_job_id(entry)
        if not jid or jid in seen_jids:
            continue

        raw_state = ""
        for state_key in ("state", "job_state", "JobState", "status"):
            val = entry.get(state_key)
            if isinstance(val, str) and val.strip():
                raw_state = val
                break
        state = _normalize_slurm_state(raw_state)
        if state not in ("PENDING", "CONFIGURING", "RUNNING"):
            continue

        entry_name = _extract_broker_job_name(entry)
        is_alive_watcher = jid in alive_job_ids
        if not is_alive_watcher:
            entry_spool = str(entry.get("spool") or "").strip()
            if entry_spool and os.path.normpath(entry_spool) not in allowed_spools:
                continue

            entry_role = str(entry.get("role") or "").strip().lower()
            if entry_role and spec.role != "any" and entry_role != spec.role:
                continue

            if entry_name and (enforce_name_prefix or bool(explicit_job_name)):
                if not (
                    entry_name.startswith(resolved_name)
                    or entry_name.startswith(base_prefix)
                    or (explicit_job_name and entry_name.startswith(explicit_job_name))
                ):
                    continue

        submitted_meta = submitted_leases.get(jid) if submitted_leases else None
        entry_nodes = _extract_entry_int(
            entry, ("nodes", "num_nodes", "NumNodes", "nnodes", "NNodes", "node_count")
        )
        if entry_nodes is None and isinstance(submitted_meta, Mapping):
            entry_nodes = _extract_entry_int(submitted_meta, ("nodes",))
        if entry_nodes is None:
            raw_nodelist = (
                entry.get("node_list")
                or entry.get("nodelist")
                or entry.get("NodeList")
                or entry.get("NODELIST")
            )
            entry_nodes = _count_slurm_nodelist_nodes(raw_nodelist)
        if entry_nodes is None and entry_name:
            name_m = _JOB_NAME_NODES_RE.search(entry_name)
            if name_m:
                parsed_name_nodes = int(name_m.group(1))
                if parsed_name_nodes > 0:
                    entry_nodes = parsed_name_nodes
        if entry_nodes is None:
            entry_gpus = _extract_entry_int(entry, ("gpus", "num_gpus", "total_gpus"))
            entry_nodes = max(1, math.ceil(entry_gpus / gpn)) if entry_gpus is not None else 1

        submitted_wall_s = (
            _extract_entry_int(submitted_meta, ("wall_s",))
            if isinstance(submitted_meta, Mapping)
            else None
        )
        if state == "RUNNING":
            entry_wall_s = _extract_entry_duration_s(entry, rem_keys)
            if entry_wall_s is None:
                entry_wall_s = _extract_entry_duration_s(entry, limit_keys)
            if entry_wall_s is None and submitted_wall_s is not None:
                entry_wall_s = submitted_wall_s
        else:
            entry_wall_s = _extract_entry_duration_s(entry, limit_keys)
            if entry_wall_s is None and submitted_wall_s is not None:
                entry_wall_s = submitted_wall_s
            if entry_wall_s is None:
                rem_val = _extract_entry_duration_s(entry, rem_keys)
                if rem_val is not None and rem_val > 0:
                    entry_wall_s = rem_val
        if entry_wall_s is None:
            entry_wall_s = spec_wall_s

        is_pending = state in QUEUED_SLURM_STATES
        is_incoming = is_pending or (state == "RUNNING" and jid not in known_watcher_job_ids)
        entry_reason = _extract_entry_reason(entry)
        seen_jids.add(jid)
        active_leases.append(
            {
                "job_id": jid,
                "state": state,
                "nodes": entry_nodes,
                "wall_s": entry_wall_s,
                "is_pending": is_pending,
                "is_incoming": is_incoming,
                "reason": entry_reason,
            }
        )

    for alloc in allocations:
        alloc_jid = str(alloc.get("slurm_job") or "").strip()
        if alloc_jid and alloc_jid in seen_jids:
            continue
        rem = alloc.get("remaining_s")
        alloc_wall_s = int(round(float(rem))) if rem is not None else spec_wall_s
        alloc_nodes = max(1, int(alloc.get("nodes") or 1))
        if alloc_jid:
            seen_jids.add(alloc_jid)
        active_leases.append(
            {
                "job_id": alloc_jid or str(alloc.get("key") or ""),
                "state": "RUNNING",
                "nodes": alloc_nodes,
                "wall_s": alloc_wall_s,
                "is_pending": False,
                "is_incoming": False,
                "reason": "",
            }
        )
    return active_leases


def _lease_covers_job(
    lease: Mapping[str, Any],
    job: Mapping[str, Any],
    *,
    eff_max_nodes: int | None,
) -> bool:
    req_nodes = int(job["needed_nodes"])
    if eff_max_nodes is not None:
        req_nodes = min(eff_max_nodes, req_nodes)
    lease_nodes = int(lease["nodes"])
    if req_nodes >= 2:
        if lease_nodes != req_nodes:
            return False
    elif lease_nodes < req_nodes:
        return False
    req_wall_s = int(job["needed_wall_s"])
    if req_wall_s > 0 and int(lease["wall_s"]) < req_wall_s:
        return False
    return True


def _match_incoming_leases_to_jobs(
    blocked_pending: Sequence[Mapping[str, Any]],
    incoming_leases: Sequence[Mapping[str, Any]],
    *,
    eff_max_nodes: int | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Greedily match incoming leases 1-to-1 against blocked pending jobs (hardest job, best-fit lease)."""
    ordered_jobs = sorted(
        (dict(item) for item in blocked_pending),
        key=lambda j: (int(j["needed_nodes"]), int(j["needed_wall_s"]), int(j["gpus"])),
        reverse=True,
    )
    available = sorted(
        (dict(lease) for lease in incoming_leases),
        key=lambda item: (int(item["nodes"]), int(item["wall_s"])),
    )
    unmatched: list[dict[str, Any]] = []
    matched_lease_ids: list[str] = []
    for job in ordered_jobs:
        chosen_idx: int | None = None
        for idx, lease in enumerate(available):
            if _lease_covers_job(lease, job, eff_max_nodes=eff_max_nodes):
                chosen_idx = idx
                break
        if chosen_idx is not None:
            matched_lease = available.pop(chosen_idx)
            matched_lease_ids.append(str(matched_lease["job_id"]))
        else:
            unmatched.append(job)
    return unmatched, matched_lease_ids


def _submit_slurm_sbatch_script(
    spec: LeaseSpec,
    session_entry_script: str | Path,
    *,
    runner: LeaseCommandRunner,
    sbatch_dir: Path,
    attempt_id: str,
    lead_script: str | Path | None = None,
) -> tuple[str, Path]:
    script_text = render_slurm_lease_sbatch(
        spec,
        session_entry_script,
        lead_script=lead_script,
    )
    sbatch_path = sbatch_dir / f"lease-{attempt_id}.sbatch"
    log_dir = f"{spec.spool.strip().rstrip('/')}/lease-logs"
    wrote_local = False
    try:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        _write_text_atomic(sbatch_path, script_text, mode=0o755)
        wrote_local = True
    except OSError:
        if spec.storage_mode != "shared_fs":
            raise

    if spec.storage_mode == "shared_fs" and not wrote_local:
        encoded = base64.b64encode(script_text.encode("utf-8")).decode("ascii")
        submit_shell = (
            "set -euo pipefail; "
            f"mkdir -p {shlex.quote(log_dir)} {shlex.quote(str(sbatch_path.parent))}; "
            f"printf '%s' {shlex.quote(encoded)} | base64 -d > {shlex.quote(str(sbatch_path))}.tmp.$$; "
            f"chmod 0755 {shlex.quote(str(sbatch_path))}.tmp.$$; "
            f"mv -f {shlex.quote(str(sbatch_path))}.tmp.$$ {shlex.quote(str(sbatch_path))}; "
            f"sbatch --parsable {shlex.quote(str(sbatch_path))}"
        )
        res = runner(["bash", "-c", submit_shell])
    else:
        submit_shell = (
            f"mkdir -p {shlex.quote(log_dir)} && sbatch --parsable {shlex.quote(str(sbatch_path))}"
        )
        res = runner(["sh", "-c", submit_shell])
    if res.returncode != 0:
        raise RuntimeError(
            f"sbatch failed (rc={res.returncode}) for {sbatch_path}: "
            f"{res.stderr.strip() or res.stdout.strip()}"
        )
    new_job_id = _parse_sbatch_job_id(res.stdout)
    if not new_job_id:
        raise RuntimeError(f"sbatch succeeded but returned no parsable job id: {res.stdout!r}")
    return new_job_id, sbatch_path


_ALREADY_GONE_CANCEL_PATTERNS: tuple[str, ...] = (
    "invalid job id",
    "already finished",
    "already completed",
    "already cancelled",
    "already canceled",
    "already completing",
    "not found",
    "no matching job",
)


def _is_already_gone_cancel_error(output: CommandOutput) -> bool:
    if _is_transport_or_auth_error(output):
        return False
    combined = f"{output.stdout}\n{output.stderr}".lower()
    return any(pat in combined for pat in _ALREADY_GONE_CANCEL_PATTERNS)


def _normalize_pending_demands(
    demands: Sequence[Mapping[str, Any]],
    *,
    gpn: int,
    margin: int,
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in demands:
        req_nodes = max(1, int(item.get("nodes", 1)))
        req_gpus = gpn * req_nodes if item["gpus"] is None else max(0, int(item["gpus"]))
        req_wall_s = max(0, int(item.get("wall_s", 0)))
        req_needed_nodes = (
            max(1, req_nodes, math.ceil(req_gpus / gpn)) if req_gpus > 0 else req_nodes
        )
        normalized.append(
            {
                "job_id": str(item["job_id"]),
                "gpus": req_gpus,
                "wall_s": req_wall_s,
                "nodes": req_nodes,
                "needed_nodes": req_needed_nodes,
                "needed_wall_s": (req_wall_s + margin) if req_wall_s > 0 else 0,
            }
        )
    return normalized


def _scan_watcher_groups_for_reclaim(
    spool_root: Path,
    *,
    now: float,
    stale_s: float,
) -> dict[str, dict[str, Any]]:
    """Group alive ``<spool>/watchers/*.json`` records by ``slurm_job`` with idle status."""
    watchers_dir = spool_root / "watchers"
    if not watchers_dir.is_dir():
        return {}

    files_by_job: dict[str, list[Path]] = {}
    alive_gpu_by_job: dict[str, dict[str, dict[str, Any]]] = {}
    alive_lead_by_job: dict[str, dict[str, dict[str, Any]]] = {}
    all_alive_watcher_ids: set[str] = set()

    for path in sorted(watchers_dir.glob("*.json")):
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
        slurm_job = str(loaded.get("slurm_job") or "").strip()
        if not slurm_job or slurm_job.lower() in ("unknown", "local"):
            continue
        files_by_job.setdefault(slurm_job, []).append(path)
        try:
            age = max(0.0, now - float(loaded["alive_epoch"]))
        except (TypeError, ValueError):
            continue
        if age > stale_s:
            continue
        wkey = str(loaded.get("watcher") or path.stem)
        all_alive_watcher_ids.add(wkey)
        bucket = alive_lead_by_job if loaded.get("lead") else alive_gpu_by_job
        job_map = bucket.setdefault(slurm_job, {})
        prev = job_map.get(wkey)
        if prev is None or float(loaded["alive_epoch"]) > float(prev["alive_epoch"]):
            job_map[wkey] = loaded

    active_gang_jobs: set[str] = set()
    gangs_dir = spool_root / "gangs"
    if gangs_dir.is_dir():
        for gang_dir in gangs_dir.iterdir():
            if not gang_dir.is_dir():
                continue
            rec_path = gang_dir / "record.json"
            if not rec_path.is_file():
                continue
            try:
                grec = json.loads(rec_path.read_text(encoding="utf-8"))
            except OSError as exc:
                if _is_mount_unreachable_oserror(exc):
                    raise
                continue
            except ValueError:
                continue
            if not isinstance(grec, dict):
                continue
            alloc_id = str(grec.get("allocation") or "").strip()
            leader_id = str(grec.get("leader") or "").strip()
            if alloc_id and (not leader_id or leader_id in all_alive_watcher_ids):
                active_gang_jobs.add(alloc_id)

    active_running_jobs: set[str] = set()
    running_dir = spool_root / "running"
    if running_dir.is_dir():
        for rpath in running_dir.glob("*.json"):
            try:
                rmeta = json.loads(rpath.read_text(encoding="utf-8"))
            except OSError as exc:
                if _is_mount_unreachable_oserror(exc):
                    raise
                continue
            except ValueError:
                continue
            if not isinstance(rmeta, dict):
                continue
            rjob = str(rmeta.get("slurm_job") or "").strip()
            rwatcher = str(rmeta.get("watcher") or "").strip()
            if rjob and (not rwatcher or rwatcher in all_alive_watcher_ids):
                active_running_jobs.add(rjob)

    groups: dict[str, dict[str, Any]] = {}
    for job_id, gpu_map in alive_gpu_by_job.items():
        if not gpu_map:
            continue
        lead_map = alive_lead_by_job.get(job_id, {})
        gpu_records = list(gpu_map.values())
        all_records = [*gpu_records, *lead_map.values()]
        is_zero_running = job_id not in active_running_jobs
        is_idle = job_id not in active_gang_jobs and job_id not in active_running_jobs
        node_gpus: list[int] = []
        node_free_gpus: list[int] = []
        min_rem_s: float | None = None
        handing_over = False

        for rec in all_records:
            raw_running = rec.get("running")
            if isinstance(raw_running, list) and len(raw_running) > 0:
                is_idle = False
                is_zero_running = False

        for rec in gpu_records:
            raw_devs = rec.get("devices")
            raw_free = rec.get("free")
            quarantined = rec.get("quarantined") or ()
            if isinstance(raw_devs, list):
                dev_count = len(raw_devs)
            else:
                dev_count = 0
            if isinstance(raw_free, list):
                free_count = len(raw_free)
            else:
                free_count = -1
            if dev_count <= 0 or free_count != dev_count or bool(quarantined):
                is_idle = False
            if (
                dev_count > 0
                and free_count >= 0
                and free_count != dev_count
                and not bool(quarantined)
            ):
                is_zero_running = False
            node_gpus.append(max(0, dev_count))
            node_free_gpus.append(max(0, free_count))
            handover = rec.get("handover")
            if isinstance(handover, Mapping) and handover.get("successor"):
                handing_over = True
            rem_s: float | None = None
            if rec.get("ends_at_epoch") is not None:
                try:
                    rem_s = max(0.0, float(rec["ends_at_epoch"]) - now)
                except (TypeError, ValueError):
                    rem_s = None
            if rem_s is None and rec.get("remaining_s") is not None:
                try:
                    rem_s = max(0.0, float(rec["remaining_s"]))
                except (TypeError, ValueError):
                    rem_s = None
            if rem_s is not None:
                min_rem_s = rem_s if min_rem_s is None else min(min_rem_s, rem_s)

        groups[job_id] = {
            "job_id": job_id,
            "nodes": len(gpu_records),
            "node_gpus": node_gpus,
            "node_free_gpus": node_free_gpus,
            "total_gpus": sum(node_gpus),
            "remaining_s": min_rem_s,
            "is_completely_idle": is_idle,
            "is_zero_running": is_zero_running,
            "handing_over": handing_over,
            "all_files": list(files_by_job.get(job_id, ())),
        }
    return groups


def _lease_wall_fits(remaining_s: float | None, req_wall_s: int, margin: int) -> bool:
    if remaining_s is None:
        return True
    if req_wall_s > 0:
        return float(remaining_s) >= float(req_wall_s + margin)
    return float(remaining_s) > 0.0


def _lease_has_matching_pending(
    job_id: str,
    groups: Mapping[str, Mapping[str, Any]],
    normalized_demands: Sequence[Mapping[str, Any]],
    *,
    margin: int,
) -> bool:
    """Return True if any pending spool job matches and can run on lease ``job_id``."""
    if not normalized_demands:
        return False
    lease = groups[job_id]
    lease_nodes = int(lease["nodes"])
    lease_rem = lease["remaining_s"]
    max_node_gpus = max((int(g) for g in lease["node_gpus"]), default=0)
    total_gpus = int(lease["total_gpus"])

    has_matching_gang = False
    for job in normalized_demands:
        req_needed_nodes = int(job["needed_nodes"])
        req_gpus = int(job["gpus"])
        req_wall_s = int(job["wall_s"])
        if req_needed_nodes >= 2:
            if (
                lease_nodes == req_needed_nodes
                and total_gpus >= req_gpus
                and _lease_wall_fits(lease_rem, req_wall_s, margin)
            ):
                has_matching_gang = True
                break
    if has_matching_gang:
        return True

    # 0-GPU pending jobs match any 1N lease, or a multi-node lease if no eligible 1N lease exists.
    zero_gpu_jobs = [
        j
        for j in normalized_demands
        if int(j["needed_nodes"]) == 1
        and int(j["gpus"]) == 0
        and _lease_wall_fits(lease_rem, int(j["wall_s"]), margin)
    ]
    if zero_gpu_jobs:
        if lease_nodes == 1:
            return True
        has_other_1n = any(
            oid != job_id
            and int(other["nodes"]) == 1
            and not bool(other.get("handing_over"))
            and _lease_wall_fits(other["remaining_s"], int(zero_gpu_jobs[0]["wall_s"]), margin)
            for oid, other in groups.items()
        )
        if not has_other_1n:
            return True

    fitting_1n = [
        j
        for j in normalized_demands
        if int(j["needed_nodes"]) == 1
        and int(j["gpus"]) > 0
        and max_node_gpus >= int(j["gpus"])
        and _lease_wall_fits(lease_rem, int(j["wall_s"]), margin)
    ]
    if not fitting_1n:
        return False
    if lease_nodes == 1:
        return True

    # Multi-node lease: reject sub-node jobs (< full node) and require 100% full-node
    # occupancy (>= lease_nodes uncovered full-node 1N jobs) after subtracting idle 1N leases.
    fullnode_1n = [j for j in fitting_1n if max_node_gpus > 0 and int(j["gpus"]) >= max_node_gpus]
    if len(fullnode_1n) < lease_nodes:
        return False

    other_1n_free = [
        {
            "free": max((int(g) for g in other["node_free_gpus"]), default=0),
            "remaining_s": other["remaining_s"],
        }
        for oid, other in groups.items()
        if oid != job_id
        and int(other["nodes"]) == 1
        and not bool(other.get("handing_over"))
        and max((int(g) for g in other["node_free_gpus"]), default=0) > 0
    ]
    uncovered_1n_count = 0
    for job in fullnode_1n:
        req_gpus = int(job["gpus"])
        req_wall_s = int(job["wall_s"])
        assigned_1n = False
        for slot in other_1n_free:
            if int(slot["free"]) >= req_gpus and _lease_wall_fits(
                slot["remaining_s"], req_wall_s, margin
            ):
                slot["free"] = int(slot["free"]) - req_gpus
                assigned_1n = True
                break
        if not assigned_1n:
            uncovered_1n_count += 1
    return uncovered_1n_count >= lease_nodes


def _summarize_reclaimed_decisions(
    reclaimed: Sequence[LeaseDemandDecision],
) -> LeaseDemandDecision:
    if len(reclaimed) == 1:
        return reclaimed[0]
    return LeaseDemandDecision(
        action="RECLAIMED",
        job_id=",".join(r.job_id for r in reclaimed if r.job_id),
        nodes=sum(int(r.nodes) for r in reclaimed),
        reason="; ".join(r.reason for r in reclaimed if r.reason),
        reclaimed=tuple(r.to_dict() for r in reclaimed),
    )


def _remove_reclaimed_watcher_files(
    spool_root: Path,
    job_id: str,
    files: Sequence[Path],
) -> None:
    seen: set[Path] = set()
    for path in files:
        if path in seen:
            continue
        seen.add(path)
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
    status_path = spool_root / "status.json"
    try:
        status_exists = status_path.is_file()
    except OSError:
        status_exists = False
    if status_exists:
        try:
            snap = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            snap = None
        if isinstance(snap, dict) and str(snap.get("slurm_job") or "").strip() == job_id:
            try:
                status_path.unlink(missing_ok=True)
            except OSError:
                pass


def _normalize_stalled_idle_threshold(value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"stalled_idle_with_pending_s must be a finite number, got {value!r}")
    return float(value)


def _normalize_pending_queue_failover_threshold(value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"pending_queue_failover_s must be a finite number, got {value!r}")
    return float(value)


def _has_running_spool_jobs(spool_root: Path) -> bool:
    running_dir = spool_root / "running"
    try:
        if not running_dir.is_dir():
            return False
        for path in running_dir.glob("*.sh"):
            if not path.name.startswith(".") and path.is_file():
                return True
    except OSError as exc:
        if _is_mount_unreachable_oserror(exc):
            raise
        return False
    return False


def _oldest_pending_script_age_s(
    spool_root: Path,
    pending_job_ids: Sequence[str],
    *,
    now_ts: float,
) -> float:
    pending_dir = spool_root / "pending"
    oldest_age = 0.0
    for jid in pending_job_ids:
        script_path = pending_dir / f"{jid}.sh"
        try:
            st = script_path.stat()
        except OSError as exc:
            if _is_mount_unreachable_oserror(exc):
                raise
            continue
        age = now_ts - float(st.st_mtime)
        if age > oldest_age:
            oldest_age = age
    return oldest_age


def _reclaim_idle_leases_impl(
    spec: LeaseSpec,
    spool_local_dir: str | Path,
    *,
    idle_since: dict[str, float] | None = None,
    zero_running_since: dict[str, float] | None = None,
    broker_backend: BrokerLeaseBackend | None = None,
    runner: LeaseCommandRunner | None = None,
    now: float | None = None,
    stale_s: float = DEFAULT_WATCHER_STALE_S,
    handover_margin_s: int = DEFAULT_DEMAND_HANDOVER_MARGIN_S,
    stalled_idle_with_pending_s: float = DEFAULT_STALLED_IDLE_WITH_PENDING_S,
    propagate_mount_error: bool = False,
) -> list[LeaseDemandDecision]:
    stalled_threshold = _normalize_stalled_idle_threshold(stalled_idle_with_pending_s)
    spool_root = Path(spool_local_dir)
    try:
        spool_key = (
            str(spool_root.resolve()) if spool_root.exists() else os.path.normpath(str(spool_root))
        )
    except OSError as exc:
        if propagate_mount_error:
            raise
        logger.warning("spool mount unreachable in reclaim_idle_leases(%s): %s", spool_root, exc)
        return []
    tracker = (
        idle_since
        if idle_since is not None
        else _DEFAULT_IDLE_SINCE_BY_SPOOL.setdefault(spool_key, {})
    )
    zero_tracker = (
        zero_running_since
        if zero_running_since is not None
        else _DEFAULT_ZERO_RUNNING_SINCE_BY_SPOOL.setdefault(spool_key, {})
    )

    def _cleanup_default_trackers() -> None:
        if idle_since is None and not tracker:
            _DEFAULT_IDLE_SINCE_BY_SPOOL.pop(spool_key, None)
        if zero_running_since is None and not zero_tracker:
            _DEFAULT_ZERO_RUNNING_SINCE_BY_SPOOL.pop(spool_key, None)

    now_ts = time.time() if now is None else float(now)
    gpn = max(1, int(spec.gpus_per_node or 1))
    margin = max(0, int(handover_margin_s))

    try:
        groups = _scan_watcher_groups_for_reclaim(spool_root, now=now_ts, stale_s=float(stale_s))
    except OSError as exc:
        _cleanup_default_trackers()
        if propagate_mount_error:
            raise
        logger.warning("spool mount unreachable scanning watchers in %s: %s", spool_root, exc)
        return []
    for tracked_id in list(tracker):
        if tracked_id not in groups:
            tracker.pop(tracked_id, None)
    for tracked_id in list(zero_tracker):
        if tracked_id not in groups:
            zero_tracker.pop(tracked_id, None)

    if not groups:
        _cleanup_default_trackers()
        return []

    try:
        demands = parse_pending_spool_demands(spool_root, default_gpus_per_node=gpn)
    except OSError as exc:
        _cleanup_default_trackers()
        if propagate_mount_error:
            raise
        logger.warning("spool mount unreachable scanning pending jobs in %s: %s", spool_root, exc)
        return []
    normalized = _normalize_pending_demands(demands, gpn=gpn, margin=margin)

    candidates: list[tuple[str, int, float, float, list[Path], bool]] = []
    for job_id in sorted(groups):
        group = groups[job_id]
        lease_nodes = int(group["nodes"])
        is_zero_running = bool(group["is_zero_running"])
        if is_zero_running:
            zero_since = zero_tracker.setdefault(job_id, now_ts)
            zero_running_s = max(0.0, now_ts - zero_since)
        else:
            zero_tracker.pop(job_id, None)
            zero_running_s = 0.0

        has_matching_pending = _lease_has_matching_pending(
            job_id, groups, normalized, margin=margin
        )
        if has_matching_pending:
            tracker.pop(job_id, None)
            if stalled_threshold > 0.0 and is_zero_running and zero_running_s >= stalled_threshold:
                candidates.append(
                    (
                        job_id,
                        lease_nodes,
                        zero_running_s,
                        stalled_threshold,
                        list(group["all_files"]),
                        True,
                    )
                )
            continue

        threshold = float(
            spec.idle_release_multinode_s if lease_nodes >= 2 else spec.idle_release_singlenode_s
        )
        if threshold <= 0.0 or not bool(group["is_completely_idle"]):
            tracker.pop(job_id, None)
            continue
        since = tracker.setdefault(job_id, now_ts)
        idle_s = max(0.0, now_ts - since)
        if idle_s >= threshold:
            candidates.append(
                (job_id, lease_nodes, idle_s, threshold, list(group["all_files"]), False)
            )

    if not candidates:
        _cleanup_default_trackers()
        return []

    eff_broker: BrokerLeaseBackend | None = broker_backend
    eff_runner: LeaseCommandRunner | None = runner
    reclaimed: list[LeaseDemandDecision] = []

    for (
        job_id,
        _orig_nodes,
        idle_s,
        _orig_threshold,
        orig_files,
        stalled_with_pending,
    ) in candidates:
        # Pre-cancel double check against concurrent job arrival or startup.
        try:
            groups_recheck = _scan_watcher_groups_for_reclaim(
                spool_root, now=now_ts, stale_s=float(stale_s)
            )
            group2 = groups_recheck.get(job_id)
            if group2 is None:
                tracker.pop(job_id, None)
                zero_tracker.pop(job_id, None)
                continue
            demands_recheck = parse_pending_spool_demands(spool_root, default_gpus_per_node=gpn)
        except OSError as exc:
            if propagate_mount_error and not reclaimed:
                _cleanup_default_trackers()
                raise
            logger.warning(
                "spool mount unreachable during idle-reclaim recheck in %s: %s", spool_root, exc
            )
            break
        normalized_recheck = _normalize_pending_demands(demands_recheck, gpn=gpn, margin=margin)
        lease_nodes = int(group2["nodes"])
        has_pending_recheck = _lease_has_matching_pending(
            job_id, groups_recheck, normalized_recheck, margin=margin
        )
        if stalled_with_pending:
            if not bool(group2["is_zero_running"]):
                tracker.pop(job_id, None)
                zero_tracker.pop(job_id, None)
                continue
            if stalled_threshold <= 0.0 or idle_s < stalled_threshold or not has_pending_recheck:
                continue
            stop_msg = (
                f"stalled idle reclaim at {_utc_now_iso()} after {idle_s:.0f}s "
                "with 0 running jobs despite pending work\n"
            )
            decision_reason = (
                f"reclaimed stalled idle {lease_nodes}-node lease {job_id} "
                f"after {idle_s:.0f}s with 0 running jobs despite pending work"
            )
        else:
            threshold = float(
                spec.idle_release_multinode_s
                if lease_nodes >= 2
                else spec.idle_release_singlenode_s
            )
            if (
                threshold <= 0.0
                or idle_s < threshold
                or not bool(group2["is_completely_idle"])
                or has_pending_recheck
            ):
                tracker.pop(job_id, None)
                if not bool(group2["is_zero_running"]):
                    zero_tracker.pop(job_id, None)
                continue
            stop_msg = f"idle reclaim at {_utc_now_iso()} after {idle_s:.0f}s idle\n"
            decision_reason = (
                f"reclaimed idle {lease_nodes}-node lease {job_id} "
                f"after {idle_s:.0f}s idle (threshold={threshold:.0f}s)"
            )

        try:
            if spool_root.is_dir():
                _write_text_atomic(spool_root / f"lease.stop.{job_id}", stop_msg)
        except OSError:
            pass

        if eff_broker is None and spec.cluster == "slurm_broker":
            eff_broker = BrokerLeaseBackend(spec=spec, command_runner=eff_runner)
        if eff_broker is not None:
            cancel_res = eff_broker.cancel(job_id, spec=spec)
        else:
            if eff_runner is None:
                fallback_helper_cmd: tuple[str, ...] = spec.helper_cmd
                if not fallback_helper_cmd and spec.helper_script:
                    fallback_helper_cmd = (
                        (spec.helper_python, spec.helper_script)
                        if spec.helper_python
                        else (spec.helper_script,)
                    )
                eff_runner = make_slurm_runner(
                    helper_extra_args=spec.helper_extra_args or None,
                    helper_cmd=fallback_helper_cmd or None,
                )
            cancel_res = eff_runner(["scancel", str(job_id)])

        if cancel_res.returncode != 0 and not _is_already_gone_cancel_error(cancel_res):
            continue

        tracker.pop(job_id, None)
        zero_tracker.pop(job_id, None)
        _remove_reclaimed_watcher_files(
            spool_root,
            job_id,
            [*orig_files, *group2["all_files"]],
        )
        reclaimed.append(
            LeaseDemandDecision(
                action="RECLAIMED",
                job_id=job_id,
                nodes=lease_nodes,
                reason=decision_reason,
            )
        )

    _cleanup_default_trackers()
    return reclaimed


def reclaim_idle_leases(
    spec: LeaseSpec,
    spool_local_dir: str | Path,
    *,
    idle_since: dict[str, float] | None = None,
    zero_running_since: dict[str, float] | None = None,
    broker_backend: BrokerLeaseBackend | None = None,
    runner: LeaseCommandRunner | None = None,
    now: float | None = None,
    stale_s: float = DEFAULT_WATCHER_STALE_S,
    handover_margin_s: int = DEFAULT_DEMAND_HANDOVER_MARGIN_S,
    stalled_idle_with_pending_s: float = DEFAULT_STALLED_IDLE_WITH_PENDING_S,
) -> list[LeaseDemandDecision]:
    """Detect and cancel Slurm leases that have remained 100% idle past their threshold.

    Groups alive watchers in ``<spool_local_dir>/watchers/*.json`` by ``slurm_job``,
    tracks continuous all-idle duration in ``idle_since`` and continuous zero-running
    duration in ``zero_running_since``, re-verifies idle + pending state immediately
    before cancelling (to prevent cancel-vs-claim races), cancels via
    ``broker_backend.cancel(...)`` or ``runner(["scancel", job_id])``, and cleans up
    removed lease watcher files. Also reclaims stalled leases that remain at 0 running
    jobs for at least ``stalled_idle_with_pending_s`` despite matching pending work.
    """
    return _reclaim_idle_leases_impl(
        spec,
        spool_local_dir,
        idle_since=idle_since,
        zero_running_since=zero_running_since,
        broker_backend=broker_backend,
        runner=runner,
        now=now,
        stale_s=stale_s,
        handover_margin_s=handover_margin_s,
        stalled_idle_with_pending_s=stalled_idle_with_pending_s,
        propagate_mount_error=False,
    )


def ensure_capacity_for_pending(
    spec: LeaseSpec,
    spool_local_dir: str | Path,
    *,
    broker_backend: BrokerLeaseBackend | None = None,
    active_jobs_fn: Callable[[], Sequence[Mapping[str, Any]]] | None = None,
    session_entry_script: str | Path = "",
    max_wall_s: int | float | str | None = None,
    max_nodes: int | None = None,
    max_concurrent_leases: int | None = None,
    runner: LeaseCommandRunner | None = None,
    lead_script: str | Path | None = None,
    sbatch_dir: str | Path | None = None,
    now: float | None = None,
    stale_s: float = DEFAULT_WATCHER_STALE_S,
    handover_margin_s: int = DEFAULT_DEMAND_HANDOVER_MARGIN_S,
    idle_since: dict[str, float] | None = None,
    zero_running_since: dict[str, float] | None = None,
    stalled_idle_with_pending_s: float = DEFAULT_STALLED_IDLE_WITH_PENDING_S,
    submitted_leases: dict[str, dict[str, Any]] | None = None,
    pending_queue_failover_s: float = DEFAULT_PENDING_QUEUE_FAILOVER_S,
    has_healthy_peer_site: bool = False,
    pending_first_seen: dict[str, float] | None = None,
    exclude_nodes_fn: Callable[[str], Sequence[str]] | None = None,
    site_id: str = "",
) -> LeaseDemandDecision:
    """Ensure active or queued Slurm capacity can serve pending spool jobs elastically.

    Inspects ``<spool_local_dir>/pending/*.sh`` and ``<spool_local_dir>/watchers/*.json``:
    1. Computes running-aware watcher capacity (``free_gpus`` for immediate start and
       ``effective_after_running_s = max(0, remaining_s - running_rem_s)`` for post-job headroom).
       Returns ``NOOP`` if ``pending/`` is empty or every pending job is immediately runnable on
       existing idle watcher GPUs.
    2. Returns ``EXCEEDS_MAX_WALL`` (never submitting in a loop) if any blocked pending job's
       ``wall_s + handover_margin_s`` exceeds ``max_wall_s``.
    3. Queries active ``PENDING``/``RUNNING`` cluster jobs via ``active_jobs_fn``,
       ``broker_backend.list_jobs()``, or ``squeue`` and scales out (at most one new lease per
       tick) when either Criterion A (time/GPU overflow after running jobs finish with no covering
       pending lease) or Criterion B (``len(blocked_pending) > pending/incoming leases``) holds,
       strictly bounded by ``max_concurrent_leases`` and ``max_nodes``.
    4. Submits one uniquely named lease (via ``broker_backend.submit`` with ``rc == 7`` recovery
       or Slurm ``sbatch``) and returns ``PROVISIONED``; returns ``ALREADY_PENDING`` when queued
       capacity already covers demand or concurrency/node guardrails are reached.
    """
    if max_concurrent_leases is not None:
        if (
            isinstance(max_concurrent_leases, bool)
            or not isinstance(max_concurrent_leases, int)
            or max_concurrent_leases < 1
        ):
            raise ValueError(
                f"max_concurrent_leases must be an integer >= 1, got {max_concurrent_leases!r}"
            )
        eff_max_concurrent_leases = max_concurrent_leases
    else:
        eff_max_concurrent_leases = max(
            1, int(getattr(spec, "max_concurrent_leases", DEFAULT_MAX_CONCURRENT_LEASES))
        )

    raw_max_nodes = max_nodes if max_nodes is not None else getattr(spec, "max_nodes", None)
    eff_max_nodes: int | None = None
    if raw_max_nodes is not None:
        if (
            isinstance(raw_max_nodes, bool)
            or not isinstance(raw_max_nodes, int)
            or raw_max_nodes < 1
        ):
            raise ValueError(f"max_nodes must be an integer >= 1, got {raw_max_nodes!r}")
        eff_max_nodes = raw_max_nodes

    eff_pending_queue_failover_s = _normalize_pending_queue_failover_threshold(
        pending_queue_failover_s
    )

    spool_root = Path(spool_local_dir)
    gpn = max(1, int(spec.gpus_per_node or 1))
    now_ts = time.time() if now is None else float(now)
    margin = max(0, int(handover_margin_s))

    try:
        spool_root.is_dir()
        reclaimed_decisions = _reclaim_idle_leases_impl(
            spec,
            spool_root,
            idle_since=idle_since,
            zero_running_since=zero_running_since,
            broker_backend=broker_backend,
            runner=runner,
            now=now_ts,
            stale_s=float(stale_s),
            handover_margin_s=margin,
            stalled_idle_with_pending_s=stalled_idle_with_pending_s,
            propagate_mount_error=True,
        )
        reclaimed_payload = tuple(r.to_dict() for r in reclaimed_decisions)
        reclaimed_job_ids = {r.job_id for r in reclaimed_decisions if r.job_id}

        demands = parse_pending_spool_demands(spool_root, default_gpus_per_node=gpn)
        if not demands:
            if reclaimed_decisions:
                return _summarize_reclaimed_decisions(reclaimed_decisions)
            return LeaseDemandDecision(action="NOOP", reason="no pending spool jobs")

        all_pending_ids = tuple(str(d["job_id"]) for d in demands)

        allocations, alive_job_ids, stale_job_ids, _max_rem, max_alive_total_gpus = (
            _inspect_alive_watcher_allocations(spool_root, now=now_ts, stale_s=float(stale_s))
        )
    except OSError as exc:
        logger.warning(
            "spool mount unreachable in ensure_capacity_for_pending(%s): %s", spool_root, exc
        )
        return LeaseDemandDecision(
            action="SITE_UNREACHABLE",
            reason=f"spool mount unreachable ({exc})",
        )

    normalized_demands = _normalize_pending_demands(demands, gpn=gpn, margin=margin)

    virtual_node_free = [list(a["node_free_gpus"]) for a in allocations]
    virtual_node_idle = [list(a["node_idle"]) for a in allocations]
    blocked_ids_set: set[str] = set()
    # Pack multi-node Gang jobs before 1N jobs so a shared multi-node lease isn't fragmented.
    gang_jobs = sorted(
        (j for j in normalized_demands if int(j["needed_nodes"]) >= 2),
        key=lambda j: (int(j["needed_nodes"]), int(j["gpus"]), int(j["wall_s"])),
        reverse=True,
    )
    single_gpu_jobs = sorted(
        (j for j in normalized_demands if int(j["needed_nodes"]) == 1 and int(j["gpus"]) > 0),
        key=lambda j: (int(j["gpus"]), int(j["wall_s"])),
        reverse=True,
    )
    zero_gpu_jobs = [
        j for j in normalized_demands if int(j["needed_nodes"]) == 1 and int(j["gpus"]) == 0
    ]

    for job in gang_jobs:
        req_gpus = int(job["gpus"])
        req_needed_nodes = int(job["needed_nodes"])
        req_wall_s = int(job["wall_s"])

        best_alloc_idx: int | None = None
        best_idle_nodes: list[int] = []
        best_gang_key: tuple[int, int, float] | None = None
        for idx, alloc in enumerate(allocations):
            if int(alloc["nodes"]) != req_needed_nodes:
                continue
            alloc_rem = alloc["remaining_s"]
            if not _lease_wall_fits(alloc_rem, req_wall_s, margin):
                continue
            idle_node_idxs = sorted(
                (ni for ni, is_idle in enumerate(virtual_node_idle[idx]) if is_idle),
                key=lambda ni: virtual_node_free[idx][ni],
                reverse=True,
            )
            if len(idle_node_idxs) < req_needed_nodes:
                continue
            chosen_nodes = idle_node_idxs[:req_needed_nodes]
            if sum(virtual_node_free[idx][ni] for ni in chosen_nodes) < req_gpus:
                continue
            cand_gang_key = (
                len(idle_node_idxs),
                sum(virtual_node_free[idx]),
                float("inf") if alloc_rem is None else float(alloc_rem),
            )
            if best_gang_key is None or cand_gang_key < best_gang_key:
                best_gang_key = cand_gang_key
                best_alloc_idx = idx
                best_idle_nodes = chosen_nodes
        if best_alloc_idx is not None:
            for ni in best_idle_nodes:
                virtual_node_free[best_alloc_idx][ni] = 0
                virtual_node_idle[best_alloc_idx][ni] = False
        else:
            blocked_ids_set.add(str(job["job_id"]))

    # Pack 1N GPU jobs onto 1N leases first so multi-node leases stay free to reclaim.
    remaining_1n_gpu: list[dict[str, Any]] = []
    for job in single_gpu_jobs:
        req_gpus = int(job["gpus"])
        req_wall_s = int(job["wall_s"])
        best_1n: tuple[int, int] | None = None
        best_1n_key: tuple[int, float] | None = None
        for idx, alloc in enumerate(allocations):
            if int(alloc["nodes"]) != 1:
                continue
            alloc_rem = alloc["remaining_s"]
            if not _lease_wall_fits(alloc_rem, req_wall_s, margin):
                continue
            rem_key = float("inf") if alloc_rem is None else float(alloc_rem)
            for ni, node_free in enumerate(virtual_node_free[idx]):
                if node_free < req_gpus:
                    continue
                cand_1n_key = (node_free, rem_key)
                if best_1n_key is None or cand_1n_key < best_1n_key:
                    best_1n_key = cand_1n_key
                    best_1n = (idx, ni)
        if best_1n is not None:
            b_idx, b_ni = best_1n
            virtual_node_free[b_idx][b_ni] -= req_gpus
            virtual_node_idle[b_idx][b_ni] = False
        else:
            remaining_1n_gpu.append(job)

    # Multi-node leases reject sub-node jobs (req_gpus < node_total_gpus), immediately absorb
    # full-node 1N jobs when partially busy (0 < busy_nodes < alloc_nodes) to prevent idle-node
    # kills, and when completely idle only absorb full-node 1N jobs at 100% occupancy
    # (fittable_fullnode_1n >= alloc_nodes).
    eligible_multinode_1n_allocs: set[int] = set()
    unplaced_1n_gpu: list[dict[str, Any]] = list(remaining_1n_gpu)
    multinode_order = sorted(
        (idx for idx, alloc in enumerate(allocations) if int(alloc["nodes"]) >= 2),
        key=lambda idx: (
            float("inf")
            if allocations[idx]["remaining_s"] is None
            else float(allocations[idx]["remaining_s"]),
            idx,
        ),
    )
    for idx in multinode_order:
        alloc = allocations[idx]
        alloc_nodes = int(alloc["nodes"])
        alloc_rem = alloc["remaining_s"]
        node_totals = alloc["node_total_gpus"]
        busy_nodes = sum(1 for is_idle in virtual_node_idle[idx] if not is_idle)
        idle_fullnode_idxs = [
            ni
            for ni, is_idle in enumerate(virtual_node_idle[idx])
            if is_idle
            and int(node_totals[ni]) > 0
            and virtual_node_free[idx][ni] >= int(node_totals[ni])
        ]
        if not idle_fullnode_idxs:
            continue
        candidate_pairs: list[tuple[int, int]] = []
        used_idle_slots: set[int] = set()
        for j_pos, job in enumerate(unplaced_1n_gpu):
            req_gpus = int(job["gpus"])
            req_wall_s = int(job["wall_s"])
            if not _lease_wall_fits(alloc_rem, req_wall_s, margin):
                continue
            chosen_ni = next(
                (
                    ni
                    for ni in idle_fullnode_idxs
                    if ni not in used_idle_slots
                    and req_gpus >= int(node_totals[ni])
                    and virtual_node_free[idx][ni] >= req_gpus
                ),
                None,
            )
            if chosen_ni is not None:
                used_idle_slots.add(chosen_ni)
                candidate_pairs.append((j_pos, chosen_ni))
        if (busy_nodes > 0 and candidate_pairs) or (
            busy_nodes + len(candidate_pairs) >= alloc_nodes
        ):
            eligible_multinode_1n_allocs.add(idx)
            placed_positions: set[int] = set()
            for j_pos, chosen_ni in candidate_pairs:
                req_gpus = int(unplaced_1n_gpu[j_pos]["gpus"])
                virtual_node_free[idx][chosen_ni] -= req_gpus
                virtual_node_idle[idx][chosen_ni] = False
                placed_positions.add(j_pos)
            unplaced_1n_gpu = [
                job for pos, job in enumerate(unplaced_1n_gpu) if pos not in placed_positions
            ]

    for job in unplaced_1n_gpu:
        blocked_ids_set.add(str(job["job_id"]))

    for job in zero_gpu_jobs:
        req_wall_s = int(job["wall_s"])
        if not any(
            _lease_wall_fits(alloc["remaining_s"], req_wall_s, margin) for alloc in allocations
        ):
            blocked_ids_set.add(str(job["job_id"]))

    blocked_pending = [j for j in normalized_demands if str(j["job_id"]) in blocked_ids_set]

    if not blocked_pending:
        if reclaimed_decisions:
            return _summarize_reclaimed_decisions(reclaimed_decisions)
        return LeaseDemandDecision(
            action="NOOP",
            reason="all pending spool jobs are immediately runnable on active watcher(s)",
            pending_jobs=all_pending_ids,
        )

    blocked_ids = tuple(str(d["job_id"]) for d in blocked_pending)
    spec_wall_s = _parse_positive_duration_seconds_lease(spec.wall_time) or 7200
    parsed_max_wall = _parse_positive_duration_seconds_lease(max_wall_s)
    eff_max_wall_s = parsed_max_wall if parsed_max_wall is not None else spec_wall_s

    exceeding_wall = [
        d
        for d in blocked_pending
        if int(d["wall_s"]) > 0 and int(d["needed_wall_s"]) > eff_max_wall_s
    ]
    if exceeding_wall:
        exceed_ids = tuple(str(d["job_id"]) for d in exceeding_wall)
        max_ex_gpus = max(int(d["gpus"]) for d in exceeding_wall)
        max_ex_nodes = max(int(d["nodes"]) for d in exceeding_wall)
        max_ex_wall_s = max(int(d["wall_s"]) for d in exceeding_wall)
        ex_needed_nodes = max(1, max_ex_nodes, math.ceil(max_ex_gpus / gpn))
        if eff_max_nodes is not None:
            ex_needed_nodes = min(eff_max_nodes, ex_needed_nodes)
        ex_needed_wall_s = max_ex_wall_s + margin
        return LeaseDemandDecision(
            action="EXCEEDS_MAX_WALL",
            nodes=ex_needed_nodes,
            wall_time=_format_slurm_wall_time(ex_needed_wall_s),
            reason=(
                f"pending job(s) {list(exceed_ids)} require wall_s={max_ex_wall_s}s "
                f"(+{margin}s margin = {ex_needed_wall_s}s) exceeding max_wall_s={eff_max_wall_s}s; "
                "switch to a longer QoS/time_limit or split sweep points"
            ),
            pending_jobs=exceed_ids,
            reclaimed=reclaimed_payload,
        )

    eff_broker = broker_backend
    if eff_broker is None and spec.cluster == "slurm_broker":
        eff_broker = BrokerLeaseBackend(spec=spec, command_runner=runner)

    eff_runner = runner
    if eff_runner is None and eff_broker is None:
        fallback_helper_cmd: tuple[str, ...] = spec.helper_cmd
        if not fallback_helper_cmd and spec.helper_script:
            fallback_helper_cmd = (
                (spec.helper_python, spec.helper_script)
                if spec.helper_python
                else (spec.helper_script,)
            )
        eff_runner = make_slurm_runner(
            helper_extra_args=spec.helper_extra_args or None,
            helper_cmd=fallback_helper_cmd or None,
        )

    enforce_name_prefix = False
    active_entries: Sequence[Mapping[str, Any]]
    if active_jobs_fn is not None:
        try:
            active_entries = list(active_jobs_fn())
        except Exception as exc:
            return LeaseDemandDecision(
                action="NOOP",
                reason=f"unable to query active jobs (holding to avoid duplicate lease): {exc}",
                pending_jobs=blocked_ids,
            )
    elif eff_broker is not None:
        try:
            active_entries = eff_broker.list_jobs(spec=spec)
        except RuntimeError as exc:
            return LeaseDemandDecision(
                action="NOOP",
                reason=f"unable to list broker jobs (holding to avoid duplicate lease): {exc}",
                pending_jobs=blocked_ids,
            )
    else:
        assert eff_runner is not None
        try:
            active_entries = list_active_slurm_jobs(eff_runner)
        except RuntimeError as exc:
            return LeaseDemandDecision(
                action="NOOP",
                reason=f"{exc}; holding to avoid duplicate lease",
                pending_jobs=blocked_ids,
            )
        enforce_name_prefix = True

    if reclaimed_job_ids:
        active_entries = [
            entry
            for entry in active_entries
            if _extract_broker_job_id(entry) not in reclaimed_job_ids
        ]

    disk_submitted = _read_submitted_leases(spool_root)
    if submitted_leases is not None:
        for djid, dmeta in disk_submitted.items():
            submitted_leases.setdefault(djid, dmeta)
        eff_submitted = submitted_leases
    else:
        eff_submitted = disk_submitted

    active_entry_ids = {
        _extract_broker_job_id(entry) for entry in active_entries if _extract_broker_job_id(entry)
    } | alive_job_ids
    stale_submitted_ids = [jid for jid in list(eff_submitted) if jid not in active_entry_ids]
    if stale_submitted_ids:
        for stale_jid in stale_submitted_ids:
            eff_submitted.pop(stale_jid, None)
        _write_submitted_leases(spool_root, eff_submitted)

    active_leases = _collect_pool_active_leases(
        active_entries,
        spec=spec,
        spool_local_dir=spool_root,
        spec_wall_s=spec_wall_s,
        gpn=gpn,
        alive_job_ids=alive_job_ids,
        stale_job_ids=stale_job_ids,
        allocations=allocations,
        enforce_name_prefix=enforce_name_prefix,
        submitted_leases=eff_submitted,
    )

    running_leases_count = sum(1 for item in active_leases if item["state"] == "RUNNING")
    maint_blocked_leases = [
        item
        for item in active_leases
        if item["is_pending"] and is_maintenance_reason(str(item.get("reason") or ""))
    ]
    if maint_blocked_leases:
        cancelled_ids: list[str] = []
        cancel_failed_ids: list[str] = []
        blocked_details: list[str] = []
        for item in maint_blocked_leases:
            jid = str(item["job_id"]).strip()
            item_reason = str(item.get("reason") or "").strip()
            blocked_details.append(f"{jid} ({item_reason})" if item_reason else jid)
            if not jid:
                continue
            try:
                if eff_broker is not None:
                    cancel_res = eff_broker.cancel(jid, spec=spec)
                else:
                    assert eff_runner is not None
                    cancel_res = eff_runner(["scancel", jid])
            except (OSError, RuntimeError):
                cancel_failed_ids.append(jid)
                continue
            if cancel_res.returncode == 0 or _is_already_gone_cancel_error(cancel_res):
                cancelled_ids.append(jid)
            else:
                cancel_failed_ids.append(jid)

        failed_over_ids: list[str] = []
        if running_leases_count == 0:
            failover_detail = (
                f"site blocked by maintenance reservation ({', '.join(blocked_details)})"
                if blocked_details
                else "site blocked by maintenance reservation"
            )
            failed_over_ids = failover_pending_jobs_for_maintenance(
                spool_root,
                detail=failover_detail,
            )

        detail_suffix = ", ".join(blocked_details)
        if cancel_failed_ids:
            detail_suffix = f"{detail_suffix}; cancel failed for: {', '.join(cancel_failed_ids)}"
        if failed_over_ids:
            detail_suffix = (
                f"{detail_suffix}; failed over {len(failed_over_ids)} pending job(s) "
                f"(rc={RC_MAINTENANCE_BLOCKED}): {', '.join(failed_over_ids)}"
            )
        return LeaseDemandDecision(
            action="MAINTENANCE_BLOCKED",
            job_id=",".join(cancelled_ids),
            nodes=sum(int(item["nodes"]) for item in maint_blocked_leases),
            reason=(
                f"site blocked by maintenance reservation; "
                f"cancelled {len(cancelled_ids)} blocked pending lease(s): {detail_suffix}"
            ),
            pending_jobs=blocked_ids,
            reclaimed=reclaimed_payload,
        )

    try:
        spool_key = (
            str(spool_root.resolve()) if spool_root.exists() else os.path.normpath(str(spool_root))
        )
    except OSError as exc:
        if _is_mount_unreachable_oserror(exc):
            return LeaseDemandDecision(
                action="SITE_UNREACHABLE",
                reason=f"spool mount unreachable ({exc})",
                pending_jobs=blocked_ids,
                reclaimed=reclaimed_payload,
            )
        spool_key = os.path.normpath(str(spool_root))
    pending_tracker = (
        pending_first_seen
        if pending_first_seen is not None
        else _DEFAULT_PENDING_FIRST_SEEN_BY_SPOOL.setdefault(spool_key, {})
    )
    pending_pool_leases = [
        item
        for item in active_leases
        if item["state"] == "PENDING"
        and str(item.get("job_id") or "").strip()
        and not is_maintenance_reason(str(item.get("reason") or ""))
    ]
    current_pending_jids = {str(item["job_id"]).strip() for item in pending_pool_leases}
    for tracked_jid in list(pending_tracker):
        if tracked_jid not in current_pending_jids:
            pending_tracker.pop(tracked_jid, None)

    starved_pending_leases: list[tuple[dict[str, Any], float]] = []
    fresh_pending_leases: list[dict[str, Any]] = []
    for item in pending_pool_leases:
        jid = str(item["job_id"]).strip()
        sub_meta = eff_submitted.get(jid)
        raw_sub_at = sub_meta.get("submitted_at") if isinstance(sub_meta, Mapping) else None
        if (
            isinstance(raw_sub_at, (int, float))
            and not isinstance(raw_sub_at, bool)
            and math.isfinite(float(raw_sub_at))
        ):
            pending_since = float(raw_sub_at)
            pending_tracker.pop(jid, None)
        else:
            pending_since = pending_tracker.setdefault(jid, now_ts)
        wait_s = max(0.0, now_ts - pending_since)
        if eff_pending_queue_failover_s > 0.0 and wait_s >= eff_pending_queue_failover_s:
            starved_pending_leases.append((item, wait_s))
        else:
            fresh_pending_leases.append(item)

    if (
        has_healthy_peer_site
        and eff_pending_queue_failover_s > 0.0
        and running_leases_count == 0
        and not allocations
        and starved_pending_leases
    ):
        try:
            has_running_jobs = _has_running_spool_jobs(spool_root)
            oldest_pending_age_s = (
                _oldest_pending_script_age_s(spool_root, blocked_ids, now_ts=now_ts)
                if has_running_jobs
                else 0.0
            )
        except OSError as exc:
            logger.warning(
                "spool mount unreachable checking pending queue failover(%s): %s",
                spool_root,
                exc,
            )
            if pending_first_seen is None and not pending_tracker:
                _DEFAULT_PENDING_FIRST_SEEN_BY_SPOOL.pop(spool_key, None)
            return LeaseDemandDecision(
                action="SITE_UNREACHABLE",
                reason=f"spool mount unreachable ({exc})",
                pending_jobs=blocked_ids,
                reclaimed=reclaimed_payload,
            )
        if not has_running_jobs or oldest_pending_age_s >= eff_pending_queue_failover_s:
            cancelled_ids = []
            cancel_failed_ids = []
            submitted_dirty = False
            for item, _wait_s in starved_pending_leases:
                jid = str(item["job_id"]).strip()
                if not jid:
                    continue
                try:
                    if eff_broker is not None:
                        cancel_res = eff_broker.cancel(jid, spec=spec)
                    else:
                        assert eff_runner is not None
                        cancel_res = eff_runner(["scancel", jid])
                except (OSError, RuntimeError):
                    cancel_failed_ids.append(jid)
                    continue
                if cancel_res.returncode == 0 or _is_already_gone_cancel_error(cancel_res):
                    cancelled_ids.append(jid)
                    pending_tracker.pop(jid, None)
                    if jid in eff_submitted:
                        eff_submitted.pop(jid, None)
                        submitted_dirty = True
                else:
                    cancel_failed_ids.append(jid)
            if submitted_dirty:
                _write_submitted_leases(spool_root, eff_submitted)
            if pending_first_seen is None and not pending_tracker:
                _DEFAULT_PENDING_FIRST_SEEN_BY_SPOOL.pop(spool_key, None)
            if not cancelled_ids:
                if reclaimed_decisions:
                    return _summarize_reclaimed_decisions(reclaimed_decisions)
                return LeaseDemandDecision(
                    action="ALREADY_PENDING",
                    job_id=cancel_failed_ids[0] if cancel_failed_ids else "",
                    nodes=sum(int(item["nodes"]) for item, _ in starved_pending_leases),
                    reason=(
                        f"pending lease(s) starved >={int(eff_pending_queue_failover_s)}s "
                        f"but cancel failed for {', '.join(cancel_failed_ids)}; holding pending jobs"
                    ),
                    pending_jobs=blocked_ids,
                )
            configuring_leases_count = sum(
                1 for item in active_leases if item["state"] == "CONFIGURING"
            )
            remaining_pending_count = (
                len(fresh_pending_leases) + configuring_leases_count + len(cancel_failed_ids)
            )
            failed_over_ids = []
            if running_leases_count == 0 and remaining_pending_count == 0:
                failover_detail = (
                    f"pending lease(s) starved >={int(eff_pending_queue_failover_s)}s "
                    f"with healthy peer site available; cancelled {cancelled_ids}"
                )
                failed_over_ids = failover_pending_jobs_for_maintenance(
                    spool_root,
                    reason=PENDING_QUEUE_FAILOVER_REASON,
                    detail=failover_detail,
                )
                failover_reason = (
                    f"pending lease(s) starved >={int(eff_pending_queue_failover_s)}s "
                    f"with healthy peer site available; cancelled {cancelled_ids} "
                    "and failed over pending jobs"
                )
                if failed_over_ids:
                    failover_reason = (
                        f"{failover_reason} "
                        f"(rc={RC_MAINTENANCE_BLOCKED}: {', '.join(failed_over_ids)})"
                    )
            else:
                failover_reason = (
                    f"pending lease(s) starved >={int(eff_pending_queue_failover_s)}s "
                    f"with healthy peer site available; cancelled {cancelled_ids}; "
                    f"preserved pending jobs for {remaining_pending_count} remaining pending lease(s)"
                )
                if cancel_failed_ids:
                    failover_reason = (
                        f"{failover_reason}; cancel failed for: {', '.join(cancel_failed_ids)}"
                    )
            return LeaseDemandDecision(
                action="QUEUE_FAILOVER",
                job_id=",".join(cancelled_ids),
                nodes=sum(int(item["nodes"]) for item, _ in starved_pending_leases),
                reason=failover_reason,
                pending_jobs=blocked_ids,
                reclaimed=reclaimed_payload,
            )

    if pending_first_seen is None and not pending_tracker:
        _DEFAULT_PENDING_FIRST_SEEN_BY_SPOOL.pop(spool_key, None)

    pending_leases_count = sum(1 for item in active_leases if item["is_pending"])
    incoming_leases = [item for item in active_leases if item["is_incoming"]]
    incoming_leases_count = len(incoming_leases)
    total_active_leases = running_leases_count + pending_leases_count
    total_active_nodes = sum(int(item["nodes"]) for item in active_leases)

    if not allocations:
        max_effective_after_running_s = 0.0
    elif any(a["effective_after_running_s"] is None for a in allocations):
        max_effective_after_running_s = float("inf")
    else:
        max_effective_after_running_s = max(
            float(a["effective_after_running_s"]) for a in allocations
        )
    eff_after_str = (
        "unbounded"
        if math.isinf(max_effective_after_running_s)
        else f"{int(round(max_effective_after_running_s))}s"
    )

    overflow_jobs: list[dict[str, Any]] = []
    for job in blocked_pending:
        req_gpus = int(job["gpus"])
        req_nodes = int(job["needed_nodes"])
        req_wall_s = int(job["wall_s"])
        fits_after_running = False
        for idx, alloc in enumerate(allocations):
            alloc_nodes = int(alloc["nodes"])
            if req_nodes >= 2:
                if alloc_nodes != req_nodes or int(alloc["gpus"]) < req_gpus:
                    continue
            elif alloc_nodes < req_nodes or int(alloc["gpus"]) < req_gpus:
                continue
            if req_nodes == 1 and req_gpus > 0 and alloc_nodes >= 2:
                max_node_gpus = max((int(g) for g in alloc["node_total_gpus"]), default=gpn)
                if idx not in eligible_multinode_1n_allocs or (
                    max_node_gpus > 0 and req_gpus < max_node_gpus
                ):
                    continue
            eff_rem = alloc["effective_after_running_s"]
            if req_wall_s > 0:
                if eff_rem is not None and float(eff_rem) < req_wall_s + margin:
                    continue
            elif eff_rem is not None and float(eff_rem) <= 0.0:
                continue
            fits_after_running = True
            break
        if not fits_after_running:
            overflow_jobs.append(job)

    uncovered_overflow_jobs = [
        job
        for job in overflow_jobs
        if not any(
            _lease_covers_job(lease, job, eff_max_nodes=eff_max_nodes) for lease in incoming_leases
        )
    ]
    unmatched_blocked, matched_lease_ids = _match_incoming_leases_to_jobs(
        blocked_pending,
        incoming_leases,
        eff_max_nodes=eff_max_nodes,
    )

    criterion_a_triggered = bool(uncovered_overflow_jobs)
    criterion_b_triggered = bool(unmatched_blocked)

    target_pool = uncovered_overflow_jobs or unmatched_blocked or blocked_pending
    configured_wall_s = min(spec_wall_s, eff_max_wall_s)

    def _compute_lease_shape(pool: Sequence[Mapping[str, Any]]) -> tuple[int, int, str]:
        raw_req_nodes = max(int(d["needed_nodes"]) for d in pool)
        req_nodes = (
            min(eff_max_nodes, raw_req_nodes) if eff_max_nodes is not None else raw_req_nodes
        )

        if req_nodes >= 2:
            matching_jobs = [
                d
                for d in pool
                if (
                    min(eff_max_nodes, int(d["needed_nodes"]))
                    if eff_max_nodes is not None
                    else int(d["needed_nodes"])
                )
                == req_nodes
            ]
        else:
            matching_jobs = list(pool)

        if req_nodes >= 2 and matching_jobs and all(int(d["wall_s"]) > 0 for d in matching_jobs):
            max_multinode_wall_s = max(int(d["wall_s"]) for d in matching_jobs)
            if max_multinode_wall_s <= SHORT_MULTINODE_WALL_THRESHOLD_S:
                wall_s = min(
                    configured_wall_s,
                    max(
                        SHORT_MULTINODE_LEASE_MIN_WALL_S,
                        max_multinode_wall_s + max(SHORT_MULTINODE_LEASE_BUFFER_S, margin),
                    ),
                )
                return req_nodes, wall_s, _format_slurm_wall_time(wall_s)

        pool_max_wall_s = max(int(d["wall_s"]) for d in matching_jobs)
        wall_s = min(
            eff_max_wall_s,
            max(
                configured_wall_s,
                (pool_max_wall_s + max(margin, 600)) if pool_max_wall_s > 0 else 0,
            ),
        )
        return req_nodes, wall_s, _format_slurm_wall_time(wall_s)

    needed_nodes, target_wall_s, target_wall_str = _compute_lease_shape(target_pool)

    covering_job_id = (
        matched_lease_ids[0]
        if matched_lease_ids
        else (
            str(incoming_leases[0]["job_id"])
            if incoming_leases
            else (str(active_leases[0]["job_id"]) if active_leases else "")
        )
    )

    if not criterion_a_triggered and not criterion_b_triggered:
        if reclaimed_decisions:
            return _summarize_reclaimed_decisions(reclaimed_decisions)
        return LeaseDemandDecision(
            action="ALREADY_PENDING",
            job_id=covering_job_id,
            nodes=needed_nodes,
            wall_time=target_wall_str,
            reason=(
                f"queued/incoming lease(s) already cover {len(blocked_pending)} blocked pending "
                f"job(s) (active_leases={total_active_leases}, running={running_leases_count}, "
                f"pending={pending_leases_count}, incoming={incoming_leases_count}, "
                f"effective_after_running_s={eff_after_str}, covering_job_id={covering_job_id})"
            ),
            pending_jobs=blocked_ids,
        )

    if total_active_leases >= eff_max_concurrent_leases:
        if reclaimed_decisions:
            return _summarize_reclaimed_decisions(reclaimed_decisions)
        return LeaseDemandDecision(
            action="ALREADY_PENDING",
            job_id=covering_job_id,
            nodes=needed_nodes,
            wall_time=target_wall_str,
            reason=(
                f"parallel cap reached: max_concurrent_leases={eff_max_concurrent_leases} "
                f"(active_leases={total_active_leases}, running={running_leases_count}, "
                f"pending={pending_leases_count}, active_nodes={total_active_nodes}, "
                f"blocked_pending={len(blocked_pending)}, "
                f"effective_after_running_s={eff_after_str})"
            ),
            pending_jobs=blocked_ids,
        )

    hol_fit_budget: int | None = None
    if eff_max_nodes is not None and total_active_nodes + needed_nodes > eff_max_nodes:
        remaining_budget = max(0, eff_max_nodes - total_active_nodes)
        fitting_pool: list[dict[str, Any]] = []
        if remaining_budget >= 1:
            fitting_pool = [d for d in target_pool if int(d["needed_nodes"]) <= remaining_budget]
            if not fitting_pool and criterion_b_triggered and unmatched_blocked:
                fitting_pool = [
                    d for d in unmatched_blocked if int(d["needed_nodes"]) <= remaining_budget
                ]
        if fitting_pool:
            target_pool = fitting_pool
            needed_nodes, target_wall_s, target_wall_str = _compute_lease_shape(target_pool)
            hol_fit_budget = remaining_budget
        else:
            if reclaimed_decisions:
                return _summarize_reclaimed_decisions(reclaimed_decisions)
            return LeaseDemandDecision(
                action="ALREADY_PENDING",
                job_id=covering_job_id,
                nodes=needed_nodes,
                wall_time=target_wall_str,
                reason=(
                    f"node budget cap reached: max_nodes={eff_max_nodes} "
                    f"(active_nodes={total_active_nodes} + needed_nodes={needed_nodes} > "
                    f"{eff_max_nodes}, active_leases={total_active_leases}, "
                    f"running={running_leases_count}, pending={pending_leases_count}, "
                    f"blocked_pending={len(blocked_pending)}, "
                    f"effective_after_running_s={eff_after_str})"
                ),
                pending_jobs=blocked_ids,
            )

    scale_reasons: list[str] = []
    if criterion_a_triggered:
        scale_reasons.append(
            f"overflow(effective_after_running_s={eff_after_str},max_gpus={max_alive_total_gpus})"
        )
    if criterion_b_triggered:
        scale_reasons.append(
            f"parallel_scaleout(blocked_pending={len(blocked_pending)}>incoming={incoming_leases_count})"
            if len(blocked_pending) > incoming_leases_count
            else (
                f"parallel_scaleout(unmatched_blocked={len(unmatched_blocked)},"
                f"matched_incoming={len(matched_lease_ids)})"
            )
        )
    if hol_fit_budget is not None:
        scale_reasons.append(f"hol_fit(budget={hol_fit_budget})")
    scale_reason_str = "+".join(scale_reasons)

    attempt_id = _new_attempt_id()
    base_name = _sanitize_broker_name(spec.resolved_job_name(), max_len=40)
    unique_job_name = _sanitize_broker_name(f"{base_name}-{needed_nodes}n-{attempt_id[-8:]}")
    container_base = _sanitize_broker_name(spec.container_name.strip() or base_name, max_len=40)
    unique_container_name = _sanitize_broker_name(
        f"{container_base}-{needed_nodes}n-{attempt_id[-8:]}"
    )
    eff_use_segment = needed_nodes >= 2
    eff_segment = (
        needed_nodes
        if (needed_nodes >= 2 and spec.segment is not None and spec.segment != needed_nodes)
        else (None if needed_nodes < 2 else spec.segment)
    )
    provision_spec = _merge_dynamic_exclude_nodes(
        replace(
            spec,
            nodes=needed_nodes,
            wall_time=target_wall_str,
            job_name=unique_job_name,
            container_name=unique_container_name,
            use_segment=eff_use_segment,
            segment=eff_segment,
        ),
        exclude_nodes_fn,
        site_id=site_id,
    )
    entry_str = str(session_entry_script).strip()
    if not entry_str:
        entry_str = (
            f"{spec.spool.strip().rstrip('/')}/session_entry.sh"
            if spec.spool.strip()
            else str(spool_root / "session_entry.sh")
        )

    if eff_broker is not None:
        sub = eff_broker.submit(
            provision_spec,
            entry_str,
            attempt_id=attempt_id,
            job_name=unique_job_name,
            container_name=unique_container_name,
        )
        _record_submitted_lease(
            spool_root,
            eff_submitted,
            job_id=sub.job_id,
            nodes=needed_nodes,
            wall_s=target_wall_s,
            submitted_at=now_ts,
        )
        recovered_note = ", recovered from rc=7" if sub.recovered else ""
        return LeaseDemandDecision(
            action="PROVISIONED",
            job_id=sub.job_id,
            nodes=needed_nodes,
            wall_time=target_wall_str,
            reason=(
                f"provisioned {needed_nodes}-node lease {sub.job_id} "
                f"(wall={target_wall_str}, job_name={sub.job_name}{recovered_note}; "
                f"active_leases={total_active_leases}->{total_active_leases + 1}, "
                f"blocked_pending={len(blocked_pending)}, "
                f"effective_after_running_s={eff_after_str}, "
                f"trigger={scale_reason_str}) "
                f"for {len(blocked_ids)} pending job(s)"
            ),
            pending_jobs=blocked_ids,
            reclaimed=reclaimed_payload,
        )

    assert eff_runner is not None
    eff_sbatch_dir = Path(sbatch_dir) if sbatch_dir is not None else spool_root / "lease-scripts"
    try:
        new_job_id, _sbatch_path = _submit_slurm_sbatch_script(
            provision_spec,
            entry_str,
            runner=eff_runner,
            sbatch_dir=eff_sbatch_dir,
            attempt_id=attempt_id,
            lead_script=lead_script,
        )
    except OSError as exc:
        logger.warning(
            "spool mount unreachable writing sbatch script under %s: %s", eff_sbatch_dir, exc
        )
        return LeaseDemandDecision(
            action="SITE_UNREACHABLE",
            reason=f"spool mount unreachable ({exc})",
            pending_jobs=blocked_ids,
            reclaimed=reclaimed_payload,
        )
    _record_submitted_lease(
        spool_root,
        eff_submitted,
        job_id=new_job_id,
        nodes=needed_nodes,
        wall_s=target_wall_s,
        submitted_at=now_ts,
    )
    return LeaseDemandDecision(
        action="PROVISIONED",
        job_id=new_job_id,
        nodes=needed_nodes,
        wall_time=target_wall_str,
        reason=(
            f"provisioned {needed_nodes}-node Slurm lease {new_job_id} "
            f"(wall={target_wall_str}, job_name={unique_job_name}; "
            f"active_leases={total_active_leases}->{total_active_leases + 1}, "
            f"blocked_pending={len(blocked_pending)}, "
            f"effective_after_running_s={eff_after_str}, "
            f"trigger={scale_reason_str}) "
            f"for {len(blocked_ids)} pending job(s)"
        ),
        pending_jobs=blocked_ids,
        reclaimed=reclaimed_payload,
    )


def _parse_sbatch_job_id(stdout: str) -> str:
    first_line = stdout.strip().splitlines()[0].strip() if stdout.strip() else ""
    if not first_line:
        return ""
    # `sbatch --parsable` yields `<jobid>` or `<jobid>;<cluster>`.
    candidate = first_line.split(";", 1)[0].strip()
    if candidate.isdigit():
        return candidate
    # Fallback for non-parsable "Submitted batch job 123456"
    parts = first_line.split()
    if parts and parts[-1].isdigit():
        return parts[-1]
    return candidate


def _is_transport_or_auth_error(output: CommandOutput) -> bool:
    """Return True when ``output`` reflects transport/SSH/MFA/timeout failure rather than Slurm state."""
    if output.returncode not in (0, 1):
        return True
    combined = f"{output.stderr}\n{output.stdout}".lower()
    return any(pat in combined for pat in _TRANSPORT_ERROR_PATTERNS)


def _normalize_slurm_state(raw: str) -> str:
    token = raw.strip().splitlines()[0].strip() if raw.strip() else ""
    if not token:
        return "NOT_FOUND"
    # sacct may return "CANCELLED by 162234" or "COMPLETED|..."
    first = token.split("|", 1)[0].split()[0].rstrip("+").upper()
    return first or "NOT_FOUND"


def _parse_broker_helper_args(raw_args: Sequence[str]) -> tuple[str, tuple[str, ...]]:
    cluster = ""
    prefix: list[str] = []
    items = [str(a).strip() for a in raw_args if str(a).strip()]
    idx = 0
    while idx < len(items):
        tok = items[idx]
        if tok == "--cluster" and idx + 1 < len(items):
            cluster = items[idx + 1]
            idx += 2
        elif tok.startswith("--cluster="):
            cluster = tok.split("=", 1)[1].strip()
            idx += 1
        else:
            prefix.append(tok)
            idx += 1
    return cluster, tuple(prefix)


def _sanitize_broker_name(name: str, *, max_len: int = 63) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-.")
    if not cleaned:
        cleaned = f"perfopt-{uuid.uuid4().hex[:8]}"
    return cleaned[:max_len].rstrip("-.")


def _extract_broker_job_id(entry: Mapping[str, Any]) -> str:
    for key in ("job_id", "jobId", "JobId", "JobID", "id"):
        val = entry.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def _extract_broker_job_name(entry: Mapping[str, Any]) -> str:
    for key in ("job_name", "jobName", "JobName", "name"):
        val = entry.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def _parse_broker_job_id(stdout: str) -> str:
    text = stdout.strip()
    if not text:
        return ""
    if text.startswith("{"):
        try:
            loaded = json.loads(text)
        except ValueError:
            loaded = None
        if isinstance(loaded, Mapping):
            jid = _extract_broker_job_id(loaded)
            if jid:
                return jid
    match = _BROKER_JOB_ID_RE.search(text)
    if match:
        return match.group(1)
    return _parse_sbatch_job_id(text)


def _parse_broker_job_list(stdout: str) -> list[dict[str, Any]]:
    text = stdout.strip()
    if not text:
        return []
    try:
        loaded = json.loads(text)
    except ValueError:
        loaded = None
    if isinstance(loaded, list):
        return [dict(item) for item in loaded if isinstance(item, Mapping)]
    if isinstance(loaded, Mapping):
        for list_key in ("jobs", "items", "results"):
            nested = loaded.get(list_key)
            if isinstance(nested, list):
                return [dict(item) for item in nested if isinstance(item, Mapping)]
        return [dict(loaded)]

    entries: list[dict[str, Any]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or "=" not in stripped:
            continue
        parsed: dict[str, Any] = {}
        for token in stripped.split():
            key, sep, val = token.partition("=")
            if sep and key:
                parsed[key] = val
        if parsed:
            entries.append(parsed)
    return entries


def _parse_broker_status(output: CommandOutput) -> str:
    """Normalize a broker ``job status`` response; transport/broker errors yield ``UNKNOWN``."""
    combined = f"{output.stderr}\n{output.stdout}".lower()
    if output.returncode != 0:
        if (
            output.returncode in (1, 6)
            and any(pat in combined for pat in ("invalid job id", "job not found", "no such job"))
            and not any(pat in combined for pat in _BROKER_TRANSIENT_PATTERNS)
        ):
            return "NOT_FOUND"
        return "UNKNOWN"

    text = output.stdout.strip()
    if not text:
        return "UNKNOWN"

    if text.startswith("{"):
        try:
            loaded = json.loads(text)
        except ValueError:
            loaded = None
        if isinstance(loaded, Mapping):
            candidates: list[Mapping[str, Any]] = [loaded]
            nested_job = loaded.get("job")
            if isinstance(nested_job, Mapping):
                candidates.append(nested_job)
            for mapping in candidates:
                for key in ("state", "job_state", "JobState", "status"):
                    val = mapping.get(key)
                    if isinstance(val, str) and val.strip():
                        norm = _normalize_slurm_state(val)
                        return (
                            norm
                            if norm != "NOT_FOUND" or val.strip().upper() == "NOT_FOUND"
                            else "UNKNOWN"
                        )
            return "UNKNOWN"

    match = _BROKER_STATE_KV_RE.search(text)
    if match:
        return _normalize_slurm_state(match.group(1))

    norm_first = _normalize_slurm_state(text)
    if (
        norm_first in ACTIVE_SLURM_STATES
        or norm_first in TERMINAL_SLURM_STATES
        or norm_first == "UNKNOWN"
    ):
        return norm_first
    return "UNKNOWN"


def _make_direct_broker_runner(
    *, timeout_seconds: int = DEFAULT_SLURM_TIMEOUT_S
) -> LeaseCommandRunner:
    def _run(argv: Sequence[str]) -> CommandOutput:
        cmd = [str(a) for a in argv]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=max(5, int(timeout_seconds) + 5),
                check=False,
            )
            return CommandOutput(
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        except subprocess.TimeoutExpired:
            return CommandOutput(returncode=124, stdout="", stderr="broker command timed out")
        except OSError as exc:
            return CommandOutput(returncode=2, stdout="", stderr=str(exc))

    return _run


def _append_broker_extra_args(
    cmd: list[str],
    extra_sbatch_args: Sequence[str],
    *,
    allowed_value_flags: frozenset[str] = _BROKER_ALLOWED_EXTRA_FLAGS,
    allowed_bool_flags: frozenset[str] = frozenset(),
) -> None:
    extra_list = [str(a).strip() for a in extra_sbatch_args if str(a).strip()]
    idx = 0
    while idx < len(extra_list):
        tok = extra_list[idx]
        if "=" in tok:
            flag, val = tok.split("=", 1)
            if flag in allowed_value_flags and val.strip():
                cmd.extend([flag, val.strip()])
            idx += 1
        elif tok in allowed_bool_flags:
            cmd.append(tok)
            idx += 1
        elif tok in allowed_value_flags:
            if idx + 1 < len(extra_list) and not extra_list[idx + 1].startswith("-"):
                cmd.extend([tok, extra_list[idx + 1]])
                idx += 2
            else:
                idx += 1
        else:
            if (
                tok.startswith("-")
                and idx + 1 < len(extra_list)
                and not extra_list[idx + 1].startswith("-")
            ):
                idx += 2
            else:
                idx += 1


def _is_broker_busy_error(output: CommandOutput) -> bool:
    """Return True when broker returned ``rc == 5`` indicating a retryable busy conflict."""
    if output.returncode != BROKER_BUSY_RC:
        return False
    combined = f"{output.stderr}\n{output.stdout}".lower()
    return "busy" in combined or "retry" in combined


@dataclass(frozen=True)
class BrokerSubmitResult:
    """Structured result returned by :meth:`BrokerLeaseBackend.submit` and :meth:`BrokerLeaseBackend.submit_steps`."""

    job_id: str
    job_name: str
    container_name: str
    recovered: bool = False
    argv: tuple[str, ...] = ()
    raw_stdout: str = ""


class BrokerLeaseBackend:
    """Generic Slurm broker CLI backend supporting idempotent ``rc == 7`` submit recovery.

    Configured via ``PERFOPT_BROKER_CLI`` / ``PERFOPT_BROKER_ARGS`` / ``PERFOPT_BROKER_CLUSTER``
    or :class:`LeaseSpec` (``helper_extra_args``), with an injectable ``command_runner`` for
    deterministic pure-CPU unit testing.
    """

    def __init__(
        self,
        *,
        spec: LeaseSpec | None = None,
        broker_cli: str | Sequence[str] | None = None,
        cluster: str = "",
        broker_args: Sequence[str] | None = None,
        command_runner: LeaseCommandRunner | None = None,
        timeout_seconds: int = DEFAULT_SLURM_TIMEOUT_S,
        indeterminate_poll_attempts: int = 2,
        indeterminate_poll_delay_s: float = 0.0,
        busy_retry_delays_s: Sequence[float] = DEFAULT_BROKER_BUSY_RETRY_DELAYS_S,
        sleep_fn: Callable[[float], Any] | None = None,
    ) -> None:
        self.default_spec = spec
        if broker_cli is None:
            cli_str = default_broker_cli()
            if cli_str:
                self._cli_tokens: tuple[str, ...] = tuple(shlex.split(cli_str))
            elif spec is not None and spec.helper_cmd:
                self._cli_tokens = tuple(spec.helper_cmd)
            elif spec is not None and spec.helper_script:
                self._cli_tokens = (
                    (spec.helper_python, spec.helper_script)
                    if spec.helper_python
                    else (spec.helper_script,)
                )
            else:
                self._cli_tokens = tuple(shlex.split(DEFAULT_BROKER_CLI))
        elif isinstance(broker_cli, str):
            tokens = tuple(shlex.split(broker_cli.strip()))
            if not tokens:
                raise ValueError("broker_cli must be non-empty")
            self._cli_tokens = tokens
        else:
            tokens = tuple(str(t).strip() for t in broker_cli if str(t).strip())
            if not tokens:
                raise ValueError("broker_cli must be non-empty")
            self._cli_tokens = tokens

        self._cluster_override = cluster.strip()
        self._broker_args_override: tuple[str, ...] | None = (
            tuple(str(a).strip() for a in broker_args if str(a).strip())
            if broker_args is not None
            else None
        )
        self.command_runner: LeaseCommandRunner = command_runner or _make_direct_broker_runner(
            timeout_seconds=timeout_seconds
        )
        self.indeterminate_poll_attempts = max(1, int(indeterminate_poll_attempts))
        self.indeterminate_poll_delay_s = max(0.0, float(indeterminate_poll_delay_s))
        self.busy_retry_delays_s: tuple[float, ...] = tuple(
            max(0.0, float(delay)) for delay in busy_retry_delays_s
        )
        self._sleep_fn: Callable[[float], Any] = sleep_fn if sleep_fn is not None else time.sleep

    def _run_broker(self, cmd: Sequence[str]) -> CommandOutput:
        """Invoke the broker command with bounded backoff retries on ``rc == 5`` busy errors."""
        res = self.command_runner(cmd)
        if not _is_broker_busy_error(res):
            return res
        max_retries = len(self.busy_retry_delays_s)
        for attempt_idx, delay_s in enumerate(self.busy_retry_delays_s, start=1):
            logger.warning(
                "broker command returned rc=%d busy (%s); retry %d/%d after %.1fs",
                res.returncode,
                _sanitize_access_error(res.stderr or res.stdout),
                attempt_idx,
                max_retries,
                delay_s,
            )
            if delay_s > 0.0:
                self._sleep_fn(delay_s)
            res = self.command_runner(cmd)
            if not _is_broker_busy_error(res):
                return res
        return res

    def _resolve_prefix_and_cluster(
        self,
        spec: LeaseSpec | None = None,
        *,
        cluster: str = "",
    ) -> tuple[list[str], str]:
        eff_spec = spec if spec is not None else self.default_spec
        spec_cluster, spec_prefix = (
            _parse_broker_helper_args(eff_spec.helper_extra_args)
            if eff_spec is not None
            else ("", ())
        )
        prefix_args = (
            self._broker_args_override
            if self._broker_args_override is not None
            else (spec_prefix if spec_prefix else default_broker_args())
        )
        resolved_cluster = (
            cluster.strip()
            or self._cluster_override
            or spec_cluster
            or os.environ.get(ENV_BROKER_CLUSTER, "").strip()
            or (
                eff_spec.cluster.strip()
                if eff_spec is not None and eff_spec.cluster.strip() != "slurm_broker"
                else ""
            )
        )
        if not resolved_cluster:
            raise ValueError(
                "BrokerLeaseBackend requires a cluster target (pass cluster=..., "
                "--cluster in LeaseSpec.helper_extra_args, or PERFOPT_BROKER_CLUSTER)"
            )
        return [*self._cli_tokens, *prefix_args], resolved_cluster

    def build_submit_argv(
        self,
        spec: LeaseSpec,
        session_entry_script: str | Path,
        *,
        job_name: str,
        container_name: str,
        cluster: str = "",
    ) -> list[str]:
        """Build the broker ``job submit`` argv without ``--gres``, ``--cpus-per-task``, or ``--mem``."""
        prefix, resolved_cluster = self._resolve_prefix_and_cluster(spec, cluster=cluster)
        cmd = [*prefix, "job", "submit", resolved_cluster]
        if spec.account.strip():
            cmd.extend(["--account", spec.account.strip()])
        if spec.partition.strip():
            cmd.extend(["--partition", spec.partition.strip()])
        if spec.qos.strip():
            cmd.extend(["--qos", spec.qos.strip()])
        cmd.extend(["--nodes", str(int(spec.nodes)), "--ntasks-per-node", "1"])
        if spec.gpus_per_node > 0:
            cmd.extend(["--gpus-per-node", str(int(spec.gpus_per_node))])
        cmd.extend(["--time-limit", spec.wall_time.strip()])

        raw_image = spec.container_image.strip()
        if raw_image:
            cmd.extend(["--image", raw_image])
        for mount in spec.resolved_mounts():
            cmd.extend(["--mounts", mount])
        if spec.container_workdir.strip():
            cmd.extend(["--workdir", spec.container_workdir.strip()])

        cmd.extend(["--job-name", job_name, "--container-name", container_name])
        eff_segment = spec.resolved_segment()
        if eff_segment is not None and eff_segment >= 2:
            cmd.extend(["--segment", str(eff_segment)])
            allowed_extra = _BROKER_ALLOWED_EXTRA_FLAGS - {"--segment"}
        else:
            allowed_extra = _BROKER_ALLOWED_EXTRA_FLAGS
        if spec.exclude_nodes:
            logger.warning(
                "BrokerLeaseBackend job submit does not support --exclude; "
                "skipping exclude_nodes=%s for job %s",
                ",".join(spec.exclude_nodes),
                job_name,
            )
        _append_broker_extra_args(
            cmd,
            spec.extra_sbatch_args,
            allowed_value_flags=allowed_extra,
        )
        cmd.extend(["--", "bash", str(session_entry_script)])
        return cmd

    def build_submit_steps_argv(
        self,
        spec: LeaseSpec,
        steps_file: str | Path,
        *,
        job_name: str,
        cluster: str = "",
    ) -> list[str]:
        """Build the broker ``job submit-steps`` argv with job-level allocation options."""
        prefix, resolved_cluster = self._resolve_prefix_and_cluster(spec, cluster=cluster)
        cmd = [
            *prefix,
            "job",
            "submit-steps",
            resolved_cluster,
            "--steps",
            str(steps_file),
        ]
        if spec.partition.strip():
            cmd.extend(["--partition", spec.partition.strip()])
        if spec.account.strip():
            cmd.extend(["--account", spec.account.strip()])
        cmd.extend(["--nodes", str(int(spec.nodes))])
        if spec.gpus_per_node > 0:
            cmd.extend(["--gpus-per-node", str(int(spec.gpus_per_node))])
        cmd.extend(["--time-limit", spec.wall_time.strip(), "--job-name", job_name])
        if spec.qos.strip():
            cmd.extend(["--qos", spec.qos.strip()])
        if spec.container_workdir.strip():
            cmd.extend(["--workdir", spec.container_workdir.strip()])
        eff_segment = spec.resolved_segment()
        if eff_segment is not None and eff_segment >= 2:
            cmd.extend(["--segment", str(eff_segment)])
            allowed_steps_flags = _BROKER_SUBMIT_STEPS_VALUE_FLAGS - {"--segment"}
        else:
            allowed_steps_flags = _BROKER_SUBMIT_STEPS_VALUE_FLAGS
        if spec.exclude_nodes:
            logger.warning(
                "BrokerLeaseBackend job submit-steps does not support --exclude; "
                "skipping exclude_nodes=%s for job %s",
                ",".join(spec.exclude_nodes),
                job_name,
            )
        _append_broker_extra_args(
            cmd,
            spec.extra_sbatch_args,
            allowed_value_flags=allowed_steps_flags,
            allowed_bool_flags=_BROKER_SUBMIT_STEPS_BOOL_FLAGS,
        )
        return cmd

    def _execute_broker_submit(
        self,
        cmd: list[str],
        *,
        spec: LeaseSpec,
        resolved_job_name: str,
        resolved_container_name: str,
        cluster: str = "",
        action_label: str = "submit",
    ) -> BrokerSubmitResult:
        res = self._run_broker(cmd)
        if res.returncode == 0:
            job_id = _parse_broker_job_id(res.stdout)
            if not job_id:
                raise RuntimeError(
                    f"broker {action_label} succeeded but returned no parsable job id: "
                    f"{res.stdout!r}"
                )
            return BrokerSubmitResult(
                job_id=job_id,
                job_name=resolved_job_name,
                container_name=resolved_container_name,
                recovered=False,
                argv=tuple(cmd),
                raw_stdout=res.stdout,
            )

        if res.returncode == BROKER_INDETERMINATE_RC:
            last_list_error = ""
            for attempt in range(self.indeterminate_poll_attempts):
                if attempt > 0 and self.indeterminate_poll_delay_s > 0:
                    self._sleep_fn(self.indeterminate_poll_delay_s)
                try:
                    jobs = self.list_jobs(spec=spec, cluster=cluster)
                except RuntimeError as exc:
                    last_list_error = str(exc)
                    continue
                for entry in jobs:
                    if _extract_broker_job_name(entry) == resolved_job_name:
                        matched_id = _extract_broker_job_id(entry)
                        if matched_id:
                            return BrokerSubmitResult(
                                job_id=matched_id,
                                job_name=resolved_job_name,
                                container_name=resolved_container_name,
                                recovered=True,
                                argv=tuple(cmd),
                                raw_stdout=res.stdout,
                            )
            err_detail = res.stderr.strip() or res.stdout.strip()
            extra = f" (list_jobs error: {last_list_error})" if last_list_error else ""
            raise RuntimeError(
                f"broker {action_label} returned rc={BROKER_INDETERMINATE_RC} (INDETERMINATE) for "
                f"job_name={resolved_job_name!r} and no matching job was found in list_jobs(); "
                f"refusing blind resubmission: {err_detail}{extra}"
            )

        raise RuntimeError(
            f"broker {action_label} failed (rc={res.returncode}) for "
            f"job_name={resolved_job_name!r}: {res.stderr.strip() or res.stdout.strip()}"
        )

    def submit(
        self,
        spec: LeaseSpec,
        session_entry_script: str | Path,
        *,
        attempt_id: str = "",
        job_name: str = "",
        container_name: str = "",
        cluster: str = "",
    ) -> BrokerSubmitResult:
        """Submit a detached container lease via broker CLI with ``rc == 7`` recovery.

        When the broker exits with ``rc == 7`` (INDETERMINATE), this method never blindly
        resubmits: it queries :meth:`list_jobs` for the unique ``job_name`` and reuses the
        recovered ``job_id`` if the allocation already entered Slurm.
        """
        tag = attempt_id.strip() or uuid.uuid4().hex[:8]
        if job_name.strip():
            resolved_job_name = _sanitize_broker_name(job_name)
        else:
            base = _sanitize_broker_name(spec.resolved_job_name(), max_len=48)
            resolved_job_name = _sanitize_broker_name(f"{base}-{tag}")

        if container_name.strip():
            resolved_container_name = _sanitize_broker_name(container_name)
        elif spec.container_name.strip():
            cbase = _sanitize_broker_name(spec.container_name, max_len=48)
            resolved_container_name = _sanitize_broker_name(f"{cbase}-{tag}")
        else:
            resolved_container_name = resolved_job_name

        cmd = self.build_submit_argv(
            spec,
            session_entry_script,
            job_name=resolved_job_name,
            container_name=resolved_container_name,
            cluster=cluster,
        )
        return self._execute_broker_submit(
            cmd,
            spec=spec,
            resolved_job_name=resolved_job_name,
            resolved_container_name=resolved_container_name,
            cluster=cluster,
            action_label="submit",
        )

    def submit_steps(
        self,
        spec: LeaseSpec,
        steps: Sequence[BrokerStepSpec | Mapping[str, Any]],
        *,
        steps_file: str | Path | None = None,
        attempt_id: str = "",
        job_name: str = "",
        cluster: str = "",
    ) -> BrokerSubmitResult:
        """Submit a multi-step container batch job via broker ``job submit-steps``.

        Validates that ``2 <= len(steps) <= 8`` (broker hard cap), writes the serialized
        step array to ``steps_file`` (or a secure temporary JSON file), and applies the
        same idempotent ``rc == 7`` ``job_name`` lookup recovery as :meth:`submit`.
        """
        normalized_steps = _normalize_broker_steps(
            steps,
            min_steps=MIN_BROKER_STEPS,
            max_steps=MAX_BROKER_STEPS,
        )
        tag = attempt_id.strip() or uuid.uuid4().hex[:8]
        if job_name.strip():
            resolved_job_name = _sanitize_broker_name(job_name)
        else:
            base = _sanitize_broker_name(spec.resolved_job_name(), max_len=48)
            resolved_job_name = _sanitize_broker_name(f"{base}-{tag}")

        resolved_container_name = next(
            (s.container_name for s in reversed(normalized_steps) if s.container_name),
            resolved_job_name,
        )
        steps_payload = json.dumps([step.to_dict() for step in normalized_steps], indent=2) + "\n"

        temp_path: Path | None = None
        if steps_file is not None:
            steps_json_path = Path(steps_file)
            _write_text_atomic(steps_json_path, steps_payload, mode=0o600)
        else:
            fd, raw_tmp = tempfile.mkstemp(
                prefix=f"perfopt-steps-{resolved_job_name}-",
                suffix=".json",
            )
            temp_path = Path(raw_tmp)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(steps_payload)
                os.chmod(temp_path, 0o600)
            except Exception:
                temp_path.unlink(missing_ok=True)
                raise
            steps_json_path = temp_path

        try:
            cmd = self.build_submit_steps_argv(
                spec,
                steps_json_path,
                job_name=resolved_job_name,
                cluster=cluster,
            )
            return self._execute_broker_submit(
                cmd,
                spec=spec,
                resolved_job_name=resolved_job_name,
                resolved_container_name=resolved_container_name,
                cluster=cluster,
                action_label="submit-steps",
            )
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    def list_jobs(
        self,
        *,
        spec: LeaseSpec | None = None,
        cluster: str = "",
    ) -> list[dict[str, Any]]:
        """List active broker jobs for the configured cluster."""
        prefix, resolved_cluster = self._resolve_prefix_and_cluster(spec, cluster=cluster)
        res = self._run_broker([*prefix, "job", "list", resolved_cluster])
        if res.returncode != 0:
            raise RuntimeError(
                f"broker job list failed (rc={res.returncode}): "
                f"{res.stderr.strip() or res.stdout.strip()}"
            )
        return _parse_broker_job_list(res.stdout)

    def status(
        self,
        job_id: str,
        *,
        spec: LeaseSpec | None = None,
        cluster: str = "",
    ) -> str:
        """Query Slurm job state via broker ``job status``; non-terminal errors return ``UNKNOWN``."""
        cleaned = str(job_id).strip()
        if not cleaned:
            return "NOT_FOUND"
        prefix, resolved_cluster = self._resolve_prefix_and_cluster(spec, cluster=cluster)
        res = self._run_broker([*prefix, "job", "status", resolved_cluster, cleaned])
        return _parse_broker_status(res)

    def cancel(
        self,
        job_id: str,
        *,
        spec: LeaseSpec | None = None,
        cluster: str = "",
    ) -> CommandOutput:
        """Cancel a broker-managed lease job."""
        cleaned = str(job_id).strip()
        if not cleaned:
            return CommandOutput(returncode=0, stdout="", stderr="")
        prefix, resolved_cluster = self._resolve_prefix_and_cluster(spec, cluster=cluster)
        return self._run_broker([*prefix, "job", "cancel", resolved_cluster, cleaned])


class LeaseSupervisor:
    """Supervises one outer Slurm lease paired with an inner ``session_spool`` directory."""

    def __init__(
        self,
        spec: LeaseSpec,
        session_entry_script: str | Path,
        *,
        lead_script: str | Path | None = None,
        state_path: str | Path | None = None,
        sbatch_dir: str | Path | None = None,
        local_spool: str | Path | None = None,
        runner: LeaseCommandRunner | None = None,
        backend: BrokerLeaseBackend | None = None,
        stale_s: float = DEFAULT_WATCHER_STALE_S,
        ending_threshold_s: float | None = None,
        timeout_seconds: int = DEFAULT_SLURM_TIMEOUT_S,
        maintenance_cooldown_s: float = DEFAULT_MAINTENANCE_COOLDOWN_S,
        stalled_idle_with_pending_s: float = DEFAULT_STALLED_IDLE_WITH_PENDING_S,
        pending_queue_failover_s: float = DEFAULT_PENDING_QUEUE_FAILOVER_S,
        clock: Callable[[], float] | None = None,
        exclude_nodes_fn: Callable[[str], Sequence[str]] | None = None,
        site_id: str = "",
    ) -> None:
        if (
            isinstance(maintenance_cooldown_s, bool)
            or not isinstance(maintenance_cooldown_s, (int, float))
            or not math.isfinite(float(maintenance_cooldown_s))
            or float(maintenance_cooldown_s) < 0.0
        ):
            raise ValueError(
                "maintenance_cooldown_s must be a non-negative finite number, "
                f"got {maintenance_cooldown_s!r}"
            )
        self.stalled_idle_with_pending_s: float = _normalize_stalled_idle_threshold(
            stalled_idle_with_pending_s
        )
        self.pending_queue_failover_s: float = _normalize_pending_queue_failover_threshold(
            pending_queue_failover_s
        )
        self.spec = spec
        self.session_entry_script = str(session_entry_script)
        self.lead_script = str(lead_script) if lead_script is not None else None
        self.local_spool = Path(local_spool) if local_spool is not None else Path(spec.spool)
        self.state_path = (
            Path(state_path) if state_path is not None else self.local_spool / LEASE_STATE_FILENAME
        )
        self.sbatch_dir = (
            Path(sbatch_dir) if sbatch_dir is not None else self.local_spool / "lease-scripts"
        )
        self.backend: BrokerLeaseBackend | None = backend
        if self.backend is None and spec.cluster == "slurm_broker":
            self.backend = BrokerLeaseBackend(
                spec=spec,
                command_runner=runner,
                timeout_seconds=timeout_seconds,
            )
        fallback_helper_cmd: tuple[str, ...] = spec.helper_cmd
        if not fallback_helper_cmd and spec.helper_script:
            fallback_helper_cmd = (
                (spec.helper_python, spec.helper_script)
                if spec.helper_python
                else (spec.helper_script,)
            )
        self.runner: LeaseCommandRunner = runner or make_slurm_runner(
            timeout_seconds=timeout_seconds,
            helper_extra_args=spec.helper_extra_args or None,
            helper_cmd=fallback_helper_cmd or None,
        )
        self.stale_s = float(stale_s)
        self.ending_threshold_s = ending_threshold_s
        self.maintenance_cooldown_s: float = float(maintenance_cooldown_s)
        self._clock: Callable[[], float] = clock or time.time
        self.exclude_nodes_fn: Callable[[str], Sequence[str]] | None = exclude_nodes_fn
        self.site_id: str = str(site_id or "").strip() or spec.cluster
        self._maintenance_blocked_until: float = 0.0
        self._maintenance_blocked_reason: str = ""
        self._maintenance_streak: int = 0
        self._maintenance_had_running_leases: bool = False
        self._lease_idle_since: dict[str, float] = {}
        self._lease_zero_running_since: dict[str, float] = {}
        self._pending_first_seen: dict[str, float] = {}
        self._submitted_leases: dict[str, dict[str, Any]] = _read_submitted_leases(self.local_spool)
        self._sync_maintenance_from_disk(float(self._clock()))

    def _sync_maintenance_from_disk(self, now_ts: float) -> None:
        rec = read_site_maintenance(self.local_spool)
        if rec is None:
            return
        streak = max(0, int(rec["streak"]))
        if streak > self._maintenance_streak:
            self._maintenance_streak = streak
        until_epoch = float(rec["until_epoch"])
        if until_epoch > now_ts and until_epoch > self._maintenance_blocked_until:
            self._maintenance_blocked_until = until_epoch
            self._maintenance_blocked_reason = str(rec["reason"] or "")

    def load_state(self) -> LeaseState:
        """Load persisted :class:`LeaseState` or create a fresh ``IDLE`` state from spec."""
        if self.state_path.is_file():
            return LeaseState.load(self.state_path)
        return LeaseState.from_spec(self.spec)

    def save_state(self, state: LeaseState) -> Path:
        """Atomically persist ``state`` to ``lease_state.json``."""
        stamped = replace(state, updated_at=_utc_now_iso())
        return stamped.save(self.state_path)

    def query_slurm_job_states(self, job_ids: Sequence[str]) -> dict[str, str]:
        """Coalesced query of job states via broker backend or ``squeue`` + ``sacct``.

        Any non-(0, 1) exit code (e.g. ``rc=2``, ``rc=3`` MFA expiry, ``rc=124`` timeout,
        ``rc=255`` SSH reset) or transport/authentication error returns ``"UNKNOWN"`` so
        healthy running leases are never misclassified as ``"NOT_FOUND"``.
        """
        unique_ids: list[str] = []
        for jid in job_ids:
            cleaned = str(jid).strip()
            if cleaned and cleaned not in unique_ids:
                unique_ids.append(cleaned)
        if not unique_ids:
            return {}

        if self.backend is not None:
            return {jid: self.backend.status(jid, spec=self.spec) for jid in unique_ids}

        quoted_ids = " ".join(shlex.quote(jid) for jid in unique_ids)
        query_script = (
            f"for jid in {quoted_ids}; do\n"
            "  sq_err_file=$(mktemp /tmp/perfopt_sq.XXXXXX 2>/dev/null || echo /tmp/perfopt_sq.$$)\n"
            '  sq_out=$(squeue -h -j "$jid" -o \'%T\' 2>"$sq_err_file"); sq_rc=$?\n'
            '  sq_err=$(cat "$sq_err_file" 2>/dev/null || true); rm -f "$sq_err_file"\n'
            '  if [ "$sq_rc" -eq 0 ] && [ -n "$sq_out" ]; then\n'
            '    printf \'JOB_STATE:%s:SQUEUE:%s\\n\' "$jid" "$(printf \'%s\\n\' "$sq_out" | head -n 1)"\n'
            "  else\n"
            "    sa_out=$(sacct -nP -j \"$jid\" -o 'JobIDRaw,State' 2>/dev/null); sa_rc=$?\n"
            '    if [ "$sa_rc" -eq 0 ] && [ -n "$sa_out" ]; then\n'
            "      sa_state=$(printf '%s\\n' \"$sa_out\" | awk -F'|' -v id=\"$jid\" '$1==id {print $2; exit}')\n"
            '      if [ -z "$sa_state" ]; then\n'
            "        sa_state=$(printf '%s\\n' \"$sa_out\" | head -n 1 | cut -d'|' -f2)\n"
            "      fi\n"
            '      printf \'JOB_STATE:%s:SACCT:%s\\n\' "$jid" "$sa_state"\n'
            '    elif [ "$sq_rc" -eq 0 ] || [ "$sa_rc" -eq 0 ]; then\n'
            "      printf 'JOB_STATE:%s:NONE:NOT_FOUND\\n' \"$jid\"\n"
            '    elif printf \'%s\' "$sq_err" | grep -qi "invalid job id"; then\n'
            "      printf 'JOB_STATE:%s:NONE:NOT_FOUND\\n' \"$jid\"\n"
            "    else\n"
            "      printf 'JOB_STATE:%s:ERR:UNKNOWN\\n' \"$jid\"\n"
            "    fi\n"
            "  fi\n"
            "done"
        )
        res = self.runner(["sh", "-c", query_script])
        if _is_transport_or_auth_error(res):
            return {jid: "UNKNOWN" for jid in unique_ids}

        parsed: dict[str, str] = {}
        for line in res.stdout.splitlines():
            stripped = line.strip()
            if not stripped.startswith("JOB_STATE:"):
                continue
            parts = stripped.split(":", 3)
            if len(parts) != 4:
                continue
            _, jid, source, raw_state = parts
            if source == "ERR":
                parsed[jid] = "UNKNOWN"
            elif source == "NONE":
                parsed[jid] = "NOT_FOUND"
            else:
                parsed[jid] = _normalize_slurm_state(raw_state)

        if res.returncode != 0 and not parsed:
            return {jid: "UNKNOWN" for jid in unique_ids}

        return {jid: parsed.get(jid, "UNKNOWN") for jid in unique_ids}

    def query_slurm_job_state(self, job_id: str) -> str:
        """Query Slurm state for ``job_id`` via coalesced ``squeue`` + ``sacct``."""
        cleaned = str(job_id).strip()
        if not cleaned:
            return "NOT_FOUND"
        return self.query_slurm_job_states([cleaned]).get(cleaned, "UNKNOWN")

    def _write_stop_marker(self, job_id: str) -> Path:
        spool = self.local_spool
        marker = spool / f"lease.stop.{job_id}" if job_id else spool / "lease.stop"
        if self.backend is not None:
            spool.mkdir(parents=True, exist_ok=True)
            return _write_text_atomic(marker, f"stop requested at {_utc_now_iso()}\n")
        if self.spec.storage_mode == "shared_fs" and not spool.exists():
            cmd = (
                f"mkdir -p {shlex.quote(str(spool))} && "
                f"printf '%s\\n' {shlex.quote(f'stop requested at {_utc_now_iso()}')} > "
                f"{shlex.quote(str(marker))}"
            )
            self.runner(["sh", "-c", cmd])
            return marker
        spool.mkdir(parents=True, exist_ok=True)
        return _write_text_atomic(marker, f"stop requested at {_utc_now_iso()}\n")

    def _write_handover_ack(
        self,
        predecessor_job_id: str,
        successor_job_id: str,
        attempt_id: str,
    ) -> Path | None:
        if not predecessor_job_id:
            return None
        spool = self.local_spool
        ack_path = spool / "handover" / "acks" / f"{predecessor_job_id}.json"
        payload = {
            "predecessor_job_id": predecessor_job_id,
            "successor_job_id": successor_job_id,
            "attempt_id": attempt_id,
            "cluster": self.spec.cluster,
            "submitted_at": _utc_now_iso(),
        }
        if self.backend is not None:
            return _write_json_atomic(ack_path, payload)
        if self.spec.storage_mode == "shared_fs" and not spool.exists():
            encoded = base64.b64encode(
                (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
            ).decode("ascii")
            cmd = (
                f"mkdir -p {shlex.quote(str(ack_path.parent))} && "
                f"printf '%s' {shlex.quote(encoded)} | base64 -d > {shlex.quote(str(ack_path))}.tmp.$$ && "
                f"mv -f {shlex.quote(str(ack_path))}.tmp.$$ {shlex.quote(str(ack_path))}"
            )
            self.runner(["sh", "-c", cmd])
            return ack_path
        return _write_json_atomic(ack_path, payload)

    def _effective_spec(self, *, site_id: str = "") -> LeaseSpec:
        return _merge_dynamic_exclude_nodes(
            self.spec,
            self.exclude_nodes_fn,
            site_id=site_id or self.site_id,
        )

    def _submit_for_attempt(self, attempt_id: str) -> tuple[str, str, str]:
        eff_spec = self._effective_spec()
        wall_s = _parse_positive_duration_seconds_lease(eff_spec.wall_time) or 0
        if self.backend is not None:
            sub = self.backend.submit(
                eff_spec,
                self.session_entry_script,
                attempt_id=attempt_id,
            )
            _record_submitted_lease(
                self.local_spool,
                self._submitted_leases,
                job_id=sub.job_id,
                nodes=eff_spec.nodes,
                wall_s=wall_s,
                submitted_at=float(self._clock()),
            )
            return sub.job_id, "", sub.container_name
        job_id, sbatch_path = self._submit_sbatch_for_attempt(attempt_id, spec=eff_spec)
        _record_submitted_lease(
            self.local_spool,
            self._submitted_leases,
            job_id=job_id,
            nodes=eff_spec.nodes,
            wall_s=wall_s,
            submitted_at=float(self._clock()),
        )
        return job_id, str(sbatch_path), eff_spec.container_name

    def _submit_sbatch_for_attempt(
        self, attempt_id: str, *, spec: LeaseSpec | None = None
    ) -> tuple[str, Path]:
        eff_spec = spec if spec is not None else self._effective_spec()
        return _submit_slurm_sbatch_script(
            eff_spec,
            self.session_entry_script,
            runner=self.runner,
            sbatch_dir=self.sbatch_dir,
            attempt_id=attempt_id,
            lead_script=self.lead_script,
        )

    def _cancel_job(self, job_id: str) -> None:
        if not job_id:
            return
        self._write_stop_marker(job_id)
        if self.backend is not None:
            self.backend.cancel(job_id, spec=self.spec)
            return
        self.runner(["scancel", str(job_id)])

    def inspect_lease_and_spool(
        self,
        *,
        now: float | None = None,
        execute: bool = False,
    ) -> LeaseDecision:
        """Inspect Slurm + spool watcher state, decide next action, and atomically save state.

        Possible actions:
        - ``NOOP``: healthy lease, allocation still queued, or handover already covered.
        - ``SUBMIT_SUCCESSOR``: ``check_session_ending(spool)`` raised ``SESSION_ENDING`` /
          ``needs_successor`` and no successor lease is queued yet.
        - ``RECOVER_STALE``: lease missing, dead, or watcher heartbeat stale with no successor.
        - ``RELEASE_EXPIRED``: expired/drained lease (or superseded predecessor) still holding
          nodes and requiring stop-marker + ``scancel`` release.
        """
        try:
            state = self.load_state()
            health = check_session_ending(
                self.local_spool,
                now=now,
                stale_s=self.stale_s,
                ending_threshold_s=self.ending_threshold_s,
            )
        except OSError as exc:
            reason = f"spool mount unreachable ({exc})"
            logger.warning("inspect_lease_and_spool(%s): %s", self.local_spool, reason)
            return LeaseDecision(
                action="NOOP",
                reason=reason,
                state=LeaseState.from_spec(self.spec),
                session_health=SessionHealthStatus(
                    spool=str(self.local_spool),
                    state="UNREACHABLE",
                    alert=None,
                    in_handover=False,
                    needs_successor=False,
                    detail=reason,
                ),
                slurm_job_state="UNKNOWN",
                executed=False,
            )
        succ_id = state.successor_job_id or (health.acked_successor_job or "")
        to_query = [jid for jid in (state.job_id, succ_id) if jid]
        queried_states = self.query_slurm_job_states(to_query) if to_query else {}
        slurm_state = queried_states.get(state.job_id, "NOT_FOUND") if state.job_id else "NOT_FOUND"
        succ_state = queried_states.get(succ_id, "") if succ_id else ""

        action: LeaseAction
        reason: str
        next_state = state
        executed = False
        new_succ_id = state.successor_job_id

        # 1. If a tracked successor is already running and owns the spool watcher:
        if (
            state.successor_job_id
            and state.job_id
            and health.slurm_job == state.successor_job_id
            and health.state in ("HEALTHY", "HANDOVER_IN_PROGRESS")
        ):
            if slurm_state in ACTIVE_SLURM_STATES:
                action = "RELEASE_EXPIRED"
                reason = (
                    f"successor job {state.successor_job_id} is active on spool; "
                    f"releasing superseded predecessor job {state.job_id} ({slurm_state})"
                )
                if execute:
                    self._cancel_job(state.job_id)
                    executed = True
                    next_state = replace(
                        state,
                        job_id=state.successor_job_id,
                        attempt_id=state.successor_attempt_id or state.attempt_id,
                        successor_job_id="",
                        successor_attempt_id="",
                        previous_job_ids=(*state.previous_job_ids, state.job_id),
                        status="RUNNING",
                    )
                    new_succ_id = ""
            else:
                action = "NOOP"
                reason = (
                    f"promoted active successor job {state.successor_job_id}; "
                    f"predecessor {state.job_id} already {slurm_state}"
                )
                next_state = replace(
                    state,
                    job_id=state.successor_job_id,
                    attempt_id=state.successor_attempt_id or state.attempt_id,
                    successor_job_id="",
                    successor_attempt_id="",
                    previous_job_ids=(*state.previous_job_ids, state.job_id),
                    status="RUNNING",
                )
                new_succ_id = ""

        # 2. Explicitly expired lease (or remaining_s <= 0) still active in Slurm:
        elif (
            state.job_id
            and slurm_state in ACTIVE_SLURM_STATES
            and (
                state.status == "EXPIRED"
                or (
                    health.remaining_s is not None
                    and health.remaining_s <= 0.0
                    and health.slurm_job == state.job_id
                )
            )
        ):
            action = "RELEASE_EXPIRED"
            reason = (
                f"lease job {state.job_id} is expired (remaining_s={health.remaining_s}, "
                f"slurm={slurm_state}); releasing allocation"
            )
            if execute:
                self._cancel_job(state.job_id)
                executed = True
                if state.successor_job_id and succ_state in ACTIVE_SLURM_STATES:
                    next_state = replace(
                        state,
                        job_id=state.successor_job_id,
                        attempt_id=state.successor_attempt_id or state.attempt_id,
                        successor_job_id="",
                        successor_attempt_id="",
                        previous_job_ids=(*state.previous_job_ids, state.job_id),
                        status=succ_state,
                    )
                    new_succ_id = ""
                else:
                    next_state = replace(
                        state,
                        previous_job_ids=(*state.previous_job_ids, state.job_id),
                        job_id="",
                        status="RELEASED",
                    )

        # 3. Query timeout or transport/auth error (UNKNOWN) -> conservative NOOP, never double-submit:
        elif slurm_state == "UNKNOWN" or (succ_id and succ_state == "UNKNOWN"):
            action = "NOOP"
            reason = (
                f"Slurm query returned UNKNOWN (job={state.job_id}:{slurm_state}, "
                f"successor={succ_id or '<none>'}:{succ_state or '<none>'}); "
                "holding without mutation"
            )

        # 4. Primary job still waiting in queue -> NOOP (never double-queue):
        elif state.job_id and slurm_state in QUEUED_SLURM_STATES:
            action = "NOOP"
            reason = f"lease job {state.job_id} is {slurm_state} in Slurm; waiting"
            next_state = replace(state, status=slurm_state)

        # 5. Primary job dead/absent, or watcher heartbeat stale -> check successor or RECOVER_STALE:
        elif (
            not state.job_id
            or slurm_state in TERMINAL_SLURM_STATES
            or health.state == "SESSION_STALE"
        ):
            if succ_id and succ_state in ACTIVE_SLURM_STATES:
                action = "NOOP"
                reason = (
                    f"primary job {state.job_id or '<none>'} is {slurm_state}, but successor "
                    f"job {succ_id} is already {succ_state}"
                )
                prev = (
                    (*state.previous_job_ids, state.job_id)
                    if state.job_id and state.job_id != succ_id
                    else state.previous_job_ids
                )
                next_state = replace(
                    state,
                    job_id=succ_id,
                    attempt_id=state.successor_attempt_id or state.attempt_id,
                    successor_job_id="",
                    successor_attempt_id="",
                    previous_job_ids=prev,
                    status=succ_state,
                )
                new_succ_id = ""
            else:
                action = "RECOVER_STALE"
                reason = (
                    f"lease requires recovery (job={state.job_id or '<none>'}, "
                    f"slurm={slurm_state}, spool={health.state}: {health.detail})"
                )
                if execute:
                    if state.job_id and slurm_state in ACTIVE_SLURM_STATES:
                        self._cancel_job(state.job_id)
                    attempt_id = _new_attempt_id()
                    prev = (
                        (*state.previous_job_ids, state.job_id)
                        if state.job_id
                        else state.previous_job_ids
                    )
                    # Persist attempt_id BEFORE submitting sbatch (crash-recovery invariant).
                    pre_state = replace(
                        state,
                        attempt_id=attempt_id,
                        previous_job_ids=prev,
                        status="STALE",
                        last_decision=action,
                        last_reason=reason,
                    )
                    self.save_state(pre_state)
                    new_job_id, sbatch_path, container_name = self._submit_for_attempt(attempt_id)
                    executed = True
                    next_state = replace(
                        pre_state,
                        job_id=new_job_id,
                        container_name=container_name,
                        successor_job_id="",
                        successor_attempt_id="",
                        sbatch_path=sbatch_path,
                        status="PENDING",
                    )
                else:
                    next_state = replace(state, status="STALE")

        # 6. Active lease in SESSION_ENDING / handover needing a successor:
        elif health.needs_successor:
            if succ_id and succ_state in ACTIVE_SLURM_STATES:
                action = "NOOP"
                reason = f"SESSION_ENDING already covered by successor job {succ_id} ({succ_state})"
                next_state = replace(
                    state,
                    successor_job_id=succ_id,
                    status="HANDOVER",
                )
                new_succ_id = succ_id
            else:
                action = "SUBMIT_SUCCESSOR"
                reason = health.detail or (
                    f"SESSION_ENDING on job {state.job_id}; submitting successor lease for spool"
                )
                if execute:
                    succ_attempt = _new_attempt_id()
                    pre_state = replace(
                        state,
                        successor_attempt_id=succ_attempt,
                        status="HANDOVER",
                        last_decision=action,
                        last_reason=reason,
                    )
                    self.save_state(pre_state)
                    submitted_id, sbatch_path, _succ_container = self._submit_for_attempt(
                        succ_attempt
                    )
                    self._write_handover_ack(state.job_id, submitted_id, succ_attempt)
                    executed = True
                    new_succ_id = submitted_id
                    next_state = replace(
                        pre_state,
                        successor_job_id=submitted_id,
                        sbatch_path=sbatch_path,
                        status="HANDOVER",
                    )
                else:
                    next_state = replace(state, status="HANDOVER")

        # 7. Healthy running lease:
        else:
            action = "NOOP"
            reason = f"lease job {state.job_id} is {slurm_state}; spool is {health.state}"
            next_state = replace(
                state,
                status="HANDOVER" if health.in_handover else "RUNNING",
            )

        final_state = replace(
            next_state,
            updated_at=_utc_now_iso(),
            last_decision=action,
            last_reason=reason,
        )
        self.save_state(final_state)
        return LeaseDecision(
            action=action,
            reason=reason,
            state=final_state,
            session_health=health,
            slurm_job_state=slurm_state,
            successor_slurm_state=succ_state,
            successor_job_id=new_succ_id,
            executed=executed,
        )

    def reconcile(self, *, now: float | None = None) -> LeaseDecision:
        """Inspect and execute the decided lease transition atomically."""
        return self.inspect_lease_and_spool(now=now, execute=True)

    def _sync_reclaimed_state(
        self,
        reclaimed_items: Sequence[Mapping[str, Any] | LeaseDemandDecision],
        *,
        decision_label: str = "RECLAIMED",
    ) -> None:
        if not reclaimed_items:
            return
        try:
            if not self.state_path.is_file():
                return
            state = self.load_state()
        except OSError as exc:
            logger.warning("unable to load lease state %s: %s", self.state_path, exc)
            return
        changed = False
        for item in reclaimed_items:
            jid = (
                item.job_id
                if isinstance(item, LeaseDemandDecision)
                else str(item.get("job_id") or "").strip()
            )
            reason = (
                item.reason
                if isinstance(item, LeaseDemandDecision)
                else str(item.get("reason") or "").strip()
            )
            if not jid:
                continue
            if jid == state.job_id:
                prev = (
                    (*state.previous_job_ids, jid)
                    if jid not in state.previous_job_ids
                    else state.previous_job_ids
                )
                state = replace(
                    state,
                    job_id="",
                    previous_job_ids=prev,
                    status="RELEASED",
                    last_decision=decision_label,
                    last_reason=reason,
                )
                changed = True
            elif jid == state.successor_job_id:
                prev = (
                    (*state.previous_job_ids, jid)
                    if jid not in state.previous_job_ids
                    else state.previous_job_ids
                )
                state = replace(
                    state,
                    successor_job_id="",
                    successor_attempt_id="",
                    previous_job_ids=prev,
                    last_decision=decision_label,
                    last_reason=reason,
                )
                changed = True
        if changed:
            try:
                self.save_state(state)
            except OSError as exc:
                logger.warning("unable to save lease state %s: %s", self.state_path, exc)

    def reclaim_idle_leases(
        self,
        *,
        now: float | None = None,
        handover_margin_s: int = DEFAULT_DEMAND_HANDOVER_MARGIN_S,
        stalled_idle_with_pending_s: float | None = None,
    ) -> list[LeaseDemandDecision]:
        """Reclaim Slurm leases on this spool that have been 100% idle past their threshold."""
        eff_stalled_s = (
            self.stalled_idle_with_pending_s
            if stalled_idle_with_pending_s is None
            else _normalize_stalled_idle_threshold(stalled_idle_with_pending_s)
        )
        reclaimed = reclaim_idle_leases(
            self.spec,
            self.local_spool,
            idle_since=self._lease_idle_since,
            zero_running_since=self._lease_zero_running_since,
            broker_backend=self.backend,
            runner=self.runner,
            now=now,
            stale_s=self.stale_s,
            handover_margin_s=handover_margin_s,
            stalled_idle_with_pending_s=eff_stalled_s,
        )
        self._sync_reclaimed_state(reclaimed)
        return reclaimed

    def ensure_capacity_for_pending(
        self,
        *,
        active_jobs_fn: Callable[[], Sequence[Mapping[str, Any]]] | None = None,
        max_wall_s: int | float | str | None = None,
        max_nodes: int | None = None,
        max_concurrent_leases: int | None = None,
        now: float | None = None,
        handover_margin_s: int = DEFAULT_DEMAND_HANDOVER_MARGIN_S,
        stalled_idle_with_pending_s: float | None = None,
        pending_queue_failover_s: float | None = None,
        has_healthy_peer_site: bool = False,
        exclude_nodes_fn: Callable[[str], Sequence[str]] | None = None,
        site_id: str | None = None,
    ) -> LeaseDemandDecision:
        """Reclaim idle leases and provision capacity when pending spool jobs need it."""
        now_ts = float(self._clock()) if now is None else float(now)
        eff_stalled_s = (
            self.stalled_idle_with_pending_s
            if stalled_idle_with_pending_s is None
            else _normalize_stalled_idle_threshold(stalled_idle_with_pending_s)
        )
        eff_pending_queue_failover_s = (
            self.pending_queue_failover_s
            if pending_queue_failover_s is None
            else _normalize_pending_queue_failover_threshold(pending_queue_failover_s)
        )
        self._sync_maintenance_from_disk(now_ts)
        if self._maintenance_blocked_until > 0.0 and now_ts < self._maintenance_blocked_until:
            remaining_s = max(0.0, self._maintenance_blocked_until - now_ts)
            reclaimed = self.reclaim_idle_leases(
                now=now_ts,
                handover_margin_s=handover_margin_s,
                stalled_idle_with_pending_s=eff_stalled_s,
            )
            reclaimed_payload = tuple(r.to_dict() for r in reclaimed)
            failed_over_ids: list[str] = []
            if not self._maintenance_had_running_leases:
                try:
                    allocations, _, _, _, _ = _inspect_alive_watcher_allocations(
                        self.local_spool,
                        now=now_ts,
                        stale_s=self.stale_s,
                    )
                except OSError as exc:
                    logger.warning(
                        "spool mount unreachable during maintenance cooldown(%s): %s",
                        self.local_spool,
                        exc,
                    )
                    return LeaseDemandDecision(
                        action="SITE_UNREACHABLE",
                        reason=f"spool mount unreachable ({exc})",
                        reclaimed=reclaimed_payload,
                    )
                if not allocations:
                    failed_over_ids = failover_pending_jobs_for_maintenance(
                        self.local_spool,
                        detail=(
                            self._maintenance_blocked_reason
                            or "site blocked by maintenance reservation"
                        ),
                    )
            reason_parts = [f"maintenance cooldown active ({remaining_s:.0f}s remaining)"]
            if self._maintenance_blocked_reason:
                reason_parts.append(self._maintenance_blocked_reason)
            if failed_over_ids:
                reason_parts.append(
                    f"failed over {len(failed_over_ids)} pending job(s) "
                    f"(rc={RC_MAINTENANCE_BLOCKED}): {', '.join(failed_over_ids)}"
                )
            return LeaseDemandDecision(
                action="MAINTENANCE_BLOCKED",
                reason="; ".join(reason_parts),
                pending_jobs=tuple(failed_over_ids),
                reclaimed=reclaimed_payload,
            )

        decision = ensure_capacity_for_pending(
            self.spec,
            self.local_spool,
            broker_backend=self.backend,
            active_jobs_fn=active_jobs_fn,
            session_entry_script=self.session_entry_script,
            max_wall_s=max_wall_s,
            max_nodes=max_nodes,
            max_concurrent_leases=max_concurrent_leases,
            runner=self.runner,
            lead_script=self.lead_script,
            sbatch_dir=self.sbatch_dir,
            now=now_ts,
            stale_s=self.stale_s,
            handover_margin_s=handover_margin_s,
            idle_since=self._lease_idle_since,
            zero_running_since=self._lease_zero_running_since,
            stalled_idle_with_pending_s=eff_stalled_s,
            submitted_leases=self._submitted_leases,
            pending_queue_failover_s=eff_pending_queue_failover_s,
            has_healthy_peer_site=has_healthy_peer_site,
            pending_first_seen=self._pending_first_seen,
            exclude_nodes_fn=(
                exclude_nodes_fn if exclude_nodes_fn is not None else self.exclude_nodes_fn
            ),
            site_id=self.site_id if site_id is None else str(site_id).strip(),
        )
        if decision.reclaimed:
            self._sync_reclaimed_state(decision.reclaimed)
        elif decision.action == "RECLAIMED":
            self._sync_reclaimed_state([decision])
        if decision.action == "SITE_UNREACHABLE":
            return decision
        if decision.action == "MAINTENANCE_BLOCKED":
            self._maintenance_streak += 1
            backoff_s = compute_maintenance_backoff_s(
                self._maintenance_streak,
                base_cooldown_s=self.maintenance_cooldown_s,
            )
            if backoff_s > 0.0:
                self._maintenance_blocked_until = now_ts + backoff_s
                write_site_maintenance(
                    self.local_spool,
                    site_id=self.spec.cluster,
                    reason=decision.reason,
                    until_epoch=self._maintenance_blocked_until,
                    streak=self._maintenance_streak,
                )
            else:
                self._maintenance_blocked_until = 0.0
                clear_site_maintenance(self.local_spool)
            self._maintenance_blocked_reason = decision.reason
            try:
                allocations_after, _, _, _, _ = _inspect_alive_watcher_allocations(
                    self.local_spool,
                    now=now_ts,
                    stale_s=self.stale_s,
                )
            except OSError:
                allocations_after = []
            self._maintenance_had_running_leases = bool(allocations_after)
            if decision.job_id:
                cancelled_items = [
                    {"job_id": jid.strip(), "reason": decision.reason}
                    for jid in decision.job_id.split(",")
                    if jid.strip()
                ]
                if cancelled_items:
                    self._sync_reclaimed_state(
                        cancelled_items, decision_label="MAINTENANCE_BLOCKED"
                    )
        elif decision.action == "QUEUE_FAILOVER":
            self._maintenance_blocked_until = 0.0
            self._maintenance_blocked_reason = ""
            self._maintenance_had_running_leases = False
            if decision.job_id:
                cancelled_items = [
                    {"job_id": jid.strip(), "reason": decision.reason}
                    for jid in decision.job_id.split(",")
                    if jid.strip()
                ]
                if cancelled_items:
                    self._sync_reclaimed_state(cancelled_items, decision_label="QUEUE_FAILOVER")
        else:
            self._maintenance_blocked_until = 0.0
            self._maintenance_blocked_reason = ""
            self._maintenance_had_running_leases = False
            if decision.action in ("PROVISIONED", "ALREADY_PENDING") or (
                decision.action == "NOOP" and "active watcher" in decision.reason.lower()
            ):
                self._maintenance_streak = 0
                clear_site_maintenance(self.local_spool)
        if decision.action == "PROVISIONED" and decision.job_id:
            try:
                state = self.load_state()
                if not state.job_id:
                    self.save_state(
                        replace(
                            state,
                            job_id=decision.job_id,
                            nodes=decision.nodes or state.nodes,
                            wall_time=decision.wall_time or state.wall_time,
                            status="PENDING",
                            last_decision="PROVISIONED",
                            last_reason=decision.reason,
                        )
                    )
                elif not state.successor_job_id and state.job_id != decision.job_id:
                    self.save_state(
                        replace(
                            state,
                            successor_job_id=decision.job_id,
                            last_decision="PROVISIONED",
                            last_reason=decision.reason,
                        )
                    )
                    self._write_handover_ack(state.job_id, decision.job_id, _new_attempt_id())
            except OSError as exc:
                logger.warning(
                    "unable to persist provisioned lease state for %s: %s", decision.job_id, exc
                )
        return decision

    def release_lease(
        self,
        job_id: str | None = None,
        *,
        reason: str = "operator requested lease release",
    ) -> LeaseState:
        """Write stop marker, cancel ``job_id`` via runner, and persist ``RELEASED``."""
        state = self.load_state()
        target_job = job_id or state.job_id
        if target_job:
            self._cancel_job(target_job)
        prev = (
            (*state.previous_job_ids, target_job)
            if target_job and target_job not in state.previous_job_ids
            else state.previous_job_ids
        )
        updated = replace(
            state,
            job_id="" if target_job == state.job_id else state.job_id,
            previous_job_ids=prev,
            status="RELEASED",
            updated_at=_utc_now_iso(),
            last_decision="RELEASE_EXPIRED",
            last_reason=reason,
        )
        self.save_state(updated)
        return updated


__all__ = [
    "ACTIVE_SLURM_STATES",
    "BROKER_BUSY_RC",
    "BROKER_INDETERMINATE_RC",
    "DEFAULT_BROKER_BUSY_RETRY_DELAYS_S",
    "DEFAULT_BROKER_CLI",
    "DEFAULT_DEMAND_HANDOVER_MARGIN_S",
    "DEFAULT_HEAD_NODE_ENV",
    "DEFAULT_IDLE_RELEASE_MULTINODE_S",
    "DEFAULT_IDLE_RELEASE_SINGLENODE_S",
    "DEFAULT_MAINTENANCE_COOLDOWN_S",
    "DEFAULT_MAINTENANCE_MAX_COOLDOWN_S",
    "DEFAULT_MAX_CONCURRENT_LEASES",
    "DEFAULT_PENDING_QUEUE_FAILOVER_S",
    "DEFAULT_SCRATCH_MOUNT",
    "DEFAULT_SLURM_TIMEOUT_S",
    "DEFAULT_STALLED_IDLE_WITH_PENDING_S",
    "ENV_BROKER_ARGS",
    "ENV_BROKER_CLI",
    "ENV_BROKER_CLUSTER",
    "ENV_BROKER_HEAD_NODE_ENV",
    "ENV_SCRATCH_MOUNT",
    "ENV_SLURM_HELPER",
    "ENV_SLURM_HELPER_ARGS",
    "ENV_SLURM_PYTHON",
    "LEASE_STATE_FILENAME",
    "MAINTENANCE_BACKOFF_SCHEDULE_S",
    "MAINTENANCE_BLOCKED_REASON",
    "MAINTENANCE_REASON_TOKENS",
    "MAX_BROKER_STEPS",
    "MIN_BROKER_STEPS",
    "MOUNT_UNREACHABLE_ERRNOS",
    "PENDING_QUEUE_FAILOVER_REASON",
    "QUEUED_SLURM_STATES",
    "RC_MAINTENANCE_BLOCKED",
    "SHORT_MULTINODE_LEASE_BUFFER_S",
    "SHORT_MULTINODE_LEASE_MIN_WALL_S",
    "SHORT_MULTINODE_WALL_THRESHOLD_S",
    "SITE_MAINTENANCE_FILENAME",
    "SUBMITTED_LEASES_FILENAME",
    "TERMINAL_SLURM_STATES",
    "VALID_LEASE_ROLES",
    "AccessPreflightResult",
    "BrokerLeaseBackend",
    "BrokerStepSpec",
    "BrokerSubmitResult",
    "CommandOutput",
    "LeaseAction",
    "LeaseCommandRunner",
    "LeaseDecision",
    "LeaseDemandAction",
    "LeaseDemandDecision",
    "LeaseRole",
    "LeaseSpec",
    "LeaseState",
    "LeaseSupervisor",
    "clear_site_maintenance",
    "compute_maintenance_backoff_s",
    "default_broker_args",
    "default_broker_cli",
    "default_broker_head_node_env",
    "default_scratch_mount",
    "default_slurm_helper",
    "default_slurm_helper_args",
    "default_slurm_python",
    "ensure_capacity_for_pending",
    "failover_pending_jobs_for_maintenance",
    "is_enroot_registry_uri",
    "is_maintenance_reason",
    "list_active_slurm_jobs",
    "make_slurm_runner",
    "normalize_enroot_image",
    "parse_pending_spool_demands",
    "read_site_maintenance",
    "reclaim_idle_leases",
    "render_multistep_sbatch",
    "render_slurm_lease_sbatch",
    "run_access_preflight",
    "split_helper_cmd",
    "write_site_maintenance",
]
