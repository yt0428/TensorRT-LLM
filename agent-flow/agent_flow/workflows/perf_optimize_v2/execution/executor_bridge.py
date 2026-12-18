# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Thin Executor-First bridge connecting ``PerfOptimizeV2Workflow`` to the ``Executor`` agent.

Provides six cluster-agnostic primitives:
:class:`MountPathMapper`, :class:`RunRequest`, :class:`ExecutorJobHandle`,
:class:`ExecutorPollResult` / :func:`poll_watch_path`, :func:`inspect_collected_outputs`,
and :class:`AgentDrivenExecutor`.
"""

from __future__ import annotations

import copy
import hmac
import json
import os
import posixpath
import re
import shlex
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import yaml

from .common_runtime import derive_parallel_sizes_from_config, merge_serving_config_and_overlay
from .ops_memory import BUILTIN_DISTILLED_RECIPES, OpsMemoryStore
from .tcb import (
    VALID_DEPLOYMENTS,
    RunSpec,
    TcbVerificationResult,
    build_run_spec,
    compute_config_sha256,
    verify_run_provenance,
)

ENV_MOUNT_MAP = "PERFOPT_MOUNT_MAP"
RUN_REQUEST_FILENAME = "run_request.json"
EXECUTOR_JOB_FILENAME = "executor_job.json"
CANONICAL_CONFIG_FILENAME = "canonical_serving_config.yaml"
BASELINE_CONFIG_FILENAME = "baseline_serving_config.yaml"
CONTROL_PROVENANCE_FILENAME = "control_provenance.json"
DISAGG_SPEC_FILENAME = "disagg_spec.yaml"
DEFAULT_WATCH_POLL_INTERVAL_S: float = 15.0
DEFAULT_EXEC_RECIPE_ID = "agent_executor_dispatch"
VALID_RUN_PHASES: tuple[str, ...] = (
    "bench",
    "sweep",
    "profile",
    "milestone",
    "ab_sanity",
    "dev_job",
)
_FORBIDDEN_DEV_JOB_INFRA_KEYS: tuple[str, ...] = (
    "site",
    "site_id",
    "spool",
    "spool_dir",
    "slurm_job_id",
    "partition",
    "account",
    "qos",
)

_NON_BENCH_SUMMARY_JSON_NAMES: frozenset[str] = frozenset(
    {
        "bench_meta.json",
        "control_provenance.json",
        "done.json",
        "executor_job.json",
        "l1_logits_check.json",
        "l2_accuracy_results.json",
        "logits_result.json",
        "provenance.json",
        "run_request.json",
    }
)
_UNAVAILABLE_HEALTH_STATUSES: frozenset[str] = frozenset(
    {"maintenance_blocked", "cooldown", "unreachable", "unhealthy"}
)


class InvalidRunRequestError(ValueError):
    """Raised when an Optimizer-authored ``dev_job`` ``run_request.json`` fails validation."""


class ExecutorDispatchError(RuntimeError):
    """Raised when the ``Executor`` dispatch layer fails to submit or return a valid handle."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _norm_posix(path: str) -> str:
    cleaned = posixpath.normpath(str(path).strip())
    return "/" if cleaned == "//" else cleaned


def _under_prefix(path: str, prefix: str) -> bool:
    return (
        path.startswith("/")
        if prefix == "/"
        else (path == prefix or path.startswith(prefix.rstrip("/") + "/"))
    )


def _write_text_atomic(path: Path, text: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
        os.replace(staging, target)
    finally:
        staging.unlink(missing_ok=True)
    return target


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    return _write_text_atomic(
        path, json.dumps(dict(payload), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return dict(raw) if isinstance(raw, Mapping) else None


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = int(value)
    except (TypeError, ValueError):
        return None
    return num if num > 0 else None


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)


@dataclass(frozen=True)
class MountPathMapper:
    """Bidirectional prefix mapper between remote shared-FS paths and local mount points."""

    entries: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        norm: list[tuple[str, str]] = []
        for raw_r, raw_l in self.entries:
            r, loc = _norm_posix(str(raw_r)), _norm_posix(str(raw_l))
            if not r.startswith("/") or not loc.startswith("/"):
                raise ValueError(
                    f"MountPathMapper prefixes must be absolute POSIX paths, got ({raw_r!r}, {raw_l!r})"
                )
            norm.append((r, loc))
        object.__setattr__(self, "entries", tuple(norm))

    @classmethod
    def parse(cls, spec: str) -> MountPathMapper:
        """Parse ``'<remote_prefix>=<local_prefix>[,...]'`` into a :class:`MountPathMapper`."""
        pairs: list[tuple[str, str]] = []
        for raw_item in spec.strip().split(","):
            item = raw_item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(
                    f"invalid mount mapping entry {item!r}; expected '<remote>=<local>'"
                )
            remote, local = (part.strip() for part in item.split("=", 1))
            if not remote or not local:
                raise ValueError(f"mount mapping entry {item!r} must have non-empty prefixes")
            pairs.append((remote, local))
        return cls(tuple(pairs))

    @classmethod
    def from_env(cls, env_var: str = ENV_MOUNT_MAP) -> MountPathMapper:
        """Construct a :class:`MountPathMapper` from ``PERFOPT_MOUNT_MAP``."""
        return cls.parse(os.environ.get(env_var, ""))

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, str]) -> MountPathMapper:
        """Construct a :class:`MountPathMapper` from a ``{remote_prefix: local_prefix}`` mapping."""
        return cls(
            tuple(
                (str(r).strip(), str(loc).strip())
                for r, loc in mapping.items()
                if str(r).strip() and str(loc).strip()
            )
        )

    def __bool__(self) -> bool:
        return bool(self.entries)

    def has_remote(self, path: str | Path) -> bool:
        """Return True if ``path`` falls under any configured remote prefix."""
        norm = _norm_posix(str(path))
        return any(_under_prefix(norm, r) for r, _ in self.entries)

    def has_local(self, path: str | Path) -> bool:
        """Return True if ``path`` falls under any configured local prefix."""
        norm = _norm_posix(str(path))
        return any(_under_prefix(norm, loc) for _, loc in self.entries)

    def _remap(self, norm: str, *, pairs: Sequence[tuple[str, str]]) -> str | None:
        for src, dst in sorted(pairs, key=lambda p: len(p[0]), reverse=True):
            if _under_prefix(norm, src):
                return (
                    dst if norm == src else f"{dst.rstrip('/')}/{norm[len(src.rstrip('/')) + 1 :]}"
                )
        return None

    def to_local(self, remote_path: str | Path, *, strict: bool = True) -> Path:
        """Translate a remote shared-FS path to its local mounted :class:`Path`."""
        norm = _norm_posix(str(remote_path))
        if self.has_local(norm):
            return Path(norm)
        mapped = self._remap(norm, pairs=self.entries)
        if mapped is not None:
            return Path(mapped)
        if strict:
            raise ValueError(f"no mount mapping covers remote path {str(remote_path)!r}")
        return Path(norm)

    def to_remote(self, local_path: str | Path, *, strict: bool = True) -> str:
        """Translate a local mounted path back to its canonical remote POSIX path."""
        norm = _norm_posix(str(local_path))
        mapped = self._remap(norm, pairs=[(loc, r) for r, loc in self.entries])
        if mapped is not None:
            return mapped
        if strict:
            raise ValueError(f"no mount mapping covers local path {str(local_path)!r}")
        return norm


def _coerce_mount_mapper(
    mount_map: MountPathMapper | Mapping[str, str] | str | None,
) -> MountPathMapper:
    if mount_map is None:
        return MountPathMapper()
    if isinstance(mount_map, MountPathMapper):
        return mount_map
    if isinstance(mount_map, str):
        return MountPathMapper.parse(mount_map)
    if isinstance(mount_map, Mapping):
        return MountPathMapper.from_mapping(mount_map)
    raise TypeError(f"unsupported mount_map type: {type(mount_map).__name__}")


@dataclass(frozen=True)
class RunRequest:
    """Immutable declarative dispatch contract handed from Python TCB to the ``Executor`` agent."""

    request_id: str
    task_id: str
    phase: str
    commit_sha: str
    repo_path: str
    canonical_serving_config_path: str = ""
    disagg_spec_path: str = ""
    overlay_path: str = ""
    deployment: str = "agg"
    gpus: int = 1
    concurrency: int | None = None
    point_id: str = ""
    topology: str = ""
    regime: str = ""
    run_l1_logits: bool = True
    runner_dir: str = ""
    out_dir: str = ""
    run_spec: RunSpec | None = None
    sweep_points: tuple[dict[str, Any], ...] = ()
    site_config_paths: tuple[str, ...] = ()
    reference_recipes_dir: str = ""
    executor_job_path: str = ""
    created_at: str = ""
    baseline_commit_sha: str = ""
    baseline_repo_path: str = ""
    baseline_serving_config_path: str = ""
    paired_ab_rounds: int = 0
    command: str = ""
    nodes: int | None = None
    wall_s: int | None = None
    disk_tier: bool = False
    env: dict[str, str] = field(default_factory=dict)
    artifact_paths: tuple[str, ...] = ()
    job_name: str = ""

    def __post_init__(self) -> None:
        req_id, tid = str(self.request_id).strip(), str(self.task_id).strip()
        phase = str(self.phase).strip().lower()
        deployment = str(self.deployment).strip().lower() or "agg"
        if not req_id or not tid:
            raise ValueError("RunRequest.request_id and task_id must be non-empty")
        if phase not in VALID_RUN_PHASES:
            raise ValueError(f"RunRequest.phase must be one of {VALID_RUN_PHASES}; got {phase!r}")
        if deployment not in VALID_DEPLOYMENTS:
            raise ValueError(
                f"RunRequest.deployment must be one of {VALID_DEPLOYMENTS}; got {deployment!r}"
            )
        if isinstance(self.gpus, bool) or not isinstance(self.gpus, int) or self.gpus < 0:
            raise ValueError(f"RunRequest.gpus must be a non-negative integer; got {self.gpus!r}")
        if (
            isinstance(self.paired_ab_rounds, bool)
            or not isinstance(self.paired_ab_rounds, int)
            or self.paired_ab_rounds < 0
        ):
            raise ValueError(
                f"RunRequest.paired_ab_rounds must be a non-negative integer; got {self.paired_ab_rounds!r}"
            )
        if self.concurrency is not None and (
            isinstance(self.concurrency, bool)
            or not isinstance(self.concurrency, int)
            or self.concurrency <= 0
        ):
            raise ValueError(
                f"RunRequest.concurrency must be positive or None; got {self.concurrency!r}"
            )
        if self.nodes is not None and (
            isinstance(self.nodes, bool) or not isinstance(self.nodes, int) or self.nodes <= 0
        ):
            raise ValueError(f"RunRequest.nodes must be positive or None; got {self.nodes!r}")
        if self.wall_s is not None and (
            isinstance(self.wall_s, bool) or not isinstance(self.wall_s, int) or self.wall_s <= 0
        ):
            raise ValueError(f"RunRequest.wall_s must be positive or None; got {self.wall_s!r}")
        command = str(self.command).strip()
        if phase == "dev_job" and not command:
            raise ValueError("RunRequest.command must be non-empty when phase='dev_job'")
        if self.env is not None and not isinstance(self.env, Mapping):
            raise ValueError("RunRequest.env must be a mapping of environment variables")
        if not isinstance(self.run_spec, RunSpec):
            raise ValueError("RunRequest.run_spec must be a tcb.RunSpec instance")

        out_dir_str = str(self.out_dir).strip()
        exec_job = str(self.executor_job_path).strip() or (
            str(Path(out_dir_str) / EXECUTOR_JOB_FILENAME) if out_dir_str else ""
        )
        updates: dict[str, Any] = {
            "request_id": req_id,
            "task_id": tid,
            "phase": phase,
            "deployment": deployment,
            "out_dir": out_dir_str,
            "executor_job_path": exec_job,
            "created_at": str(self.created_at).strip() or _utc_now_iso(),
            "run_l1_logits": bool(self.run_l1_logits),
            "command": command,
            "disk_tier": bool(self.disk_tier),
            "env": {str(k).strip(): str(v) for k, v in (self.env or {}).items() if str(k).strip()},
            "artifact_paths": tuple(
                str(p).strip() for p in (self.artifact_paths or ()) if str(p).strip()
            ),
            "job_name": str(self.job_name).strip(),
            "sweep_points": tuple(
                copy.deepcopy(dict(pt))
                for pt in (self.sweep_points or ())
                if isinstance(pt, Mapping)
            ),
            "site_config_paths": tuple(
                str(p).strip() for p in (self.site_config_paths or ()) if str(p).strip()
            ),
        }
        for key in (
            "commit_sha",
            "repo_path",
            "canonical_serving_config_path",
            "disagg_spec_path",
            "overlay_path",
            "point_id",
            "topology",
            "regime",
            "runner_dir",
            "reference_recipes_dir",
            "baseline_commit_sha",
            "baseline_repo_path",
            "baseline_serving_config_path",
        ):
            updates[key] = str(getattr(self, key)).strip()
        for key, val in updates.items():
            object.__setattr__(self, key, val)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this request to a JSON/YAML-safe dictionary."""
        assert self.run_spec is not None
        data = asdict(self)
        data["run_spec"] = self.run_spec.to_dict()
        data["sweep_points"] = [copy.deepcopy(pt) for pt in self.sweep_points]
        data["site_config_paths"] = list(self.site_config_paths)
        data["env"] = dict(self.env)
        data["artifact_paths"] = list(self.artifact_paths)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunRequest:
        """Deserialize a :class:`RunRequest` from a plain mapping."""
        if not isinstance(data, Mapping):
            raise ValueError("RunRequest payload must be a mapping")
        raw_spec = data.get("run_spec")
        spec = raw_spec if isinstance(raw_spec, RunSpec) else RunSpec.from_dict(raw_spec)  # type: ignore[arg-type]
        raw_conc = data.get("concurrency")
        raw_ab_rounds = data.get("paired_ab_rounds", 0)
        raw_nodes = data.get("nodes")
        raw_wall_s = data.get("wall_s")
        raw_env = data.get("env")
        return cls(
            request_id=str(data["request_id"]),
            task_id=str(data["task_id"]),
            phase=str(data["phase"]),
            commit_sha=str(data.get("commit_sha", "")),
            repo_path=str(data.get("repo_path", "")),
            canonical_serving_config_path=str(data.get("canonical_serving_config_path", "")),
            disagg_spec_path=str(data.get("disagg_spec_path", "")),
            overlay_path=str(data.get("overlay_path", "")),
            deployment=str(data.get("deployment", "agg")),
            gpus=int(data.get("gpus", 1)),
            concurrency=None if raw_conc is None else int(raw_conc),
            point_id=str(data.get("point_id", "")),
            topology=str(data.get("topology", "")),
            regime=str(data.get("regime", "")),
            run_l1_logits=bool(data.get("run_l1_logits", True)),
            runner_dir=str(data.get("runner_dir", "")),
            out_dir=str(data.get("out_dir", "")),
            run_spec=spec,
            sweep_points=tuple(data.get("sweep_points") or ()),
            site_config_paths=tuple(data.get("site_config_paths") or ()),
            reference_recipes_dir=str(data.get("reference_recipes_dir", "")),
            executor_job_path=str(data.get("executor_job_path", "")),
            created_at=str(data.get("created_at", "")),
            baseline_commit_sha=str(data.get("baseline_commit_sha", "")),
            baseline_repo_path=str(data.get("baseline_repo_path", "")),
            baseline_serving_config_path=str(data.get("baseline_serving_config_path", "")),
            paired_ab_rounds=0 if raw_ab_rounds is None else int(raw_ab_rounds),
            command=str(data.get("command", "")),
            nodes=None if raw_nodes is None else int(raw_nodes),
            wall_s=None if raw_wall_s is None else int(raw_wall_s),
            disk_tier=bool(data.get("disk_tier", False)),
            env=dict(raw_env) if isinstance(raw_env, Mapping) else {},
            artifact_paths=tuple(data.get("artifact_paths") or ()),
            job_name=str(data.get("job_name", "")),
        )

    def write_json(self, path: str | Path | None = None) -> Path:
        """Atomically persist this request to ``path`` (default: ``<out_dir>/run_request.json``)."""
        if path is None and not self.out_dir:
            raise ValueError("path is required when RunRequest.out_dir is empty")
        return _write_json_atomic(
            Path(path) if path is not None else Path(self.out_dir) / RUN_REQUEST_FILENAME,
            self.to_dict(),
        )

    @classmethod
    def read_json(cls, path: str | Path) -> RunRequest:
        """Load and validate a :class:`RunRequest` JSON file from disk."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class ExecutorJobHandle:
    """Submission receipt written by ``Executor`` for 0-token watch polling."""

    job_id: str
    watch_path: str
    out_dir: str = ""
    site_id: str = ""
    slurm_job_id: str = ""
    exec_recipe_id: str = ""
    exec_recipe_sha1: str = ""
    token: str = ""
    spool: str = ""
    submitted_at: str = ""

    def __post_init__(self) -> None:
        jid, wpath = str(self.job_id).strip(), str(self.watch_path).strip()
        if not jid or not wpath:
            raise ValueError("ExecutorJobHandle.job_id and watch_path must be non-empty")
        for key in ("out_dir", "site_id", "slurm_job_id", "exec_recipe_id", "token", "spool"):
            object.__setattr__(self, key, str(getattr(self, key)).strip())
        object.__setattr__(self, "job_id", jid)
        object.__setattr__(self, "watch_path", wpath)
        object.__setattr__(self, "exec_recipe_sha1", str(self.exec_recipe_sha1).strip().lower())
        object.__setattr__(self, "submitted_at", str(self.submitted_at).strip() or _utc_now_iso())

    def to_dict(self) -> dict[str, Any]:
        """Serialize this job handle to a JSON-safe dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutorJobHandle:
        """Deserialize an :class:`ExecutorJobHandle` from a plain mapping."""
        if not isinstance(data, Mapping):
            raise ValueError("ExecutorJobHandle payload must be a mapping")
        return cls(
            job_id=str(data["job_id"]),
            watch_path=str(data["watch_path"]),
            **{
                k: str(data.get(k) or "")
                for k in (
                    "out_dir",
                    "site_id",
                    "slurm_job_id",
                    "exec_recipe_id",
                    "exec_recipe_sha1",
                    "token",
                    "spool",
                    "submitted_at",
                )
            },
        )

    def write_json(self, path: str | Path) -> Path:
        """Atomically persist this handle to ``path``."""
        return _write_json_atomic(Path(path), self.to_dict())

    @classmethod
    def read_json(cls, path: str | Path) -> ExecutorJobHandle:
        """Load and validate an :class:`ExecutorJobHandle` JSON file from disk."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class ExecutorPollResult:
    """Result of one local, 0-token completion poll against ``watch_path``."""

    done: bool
    rc: int | None = None
    reason: str = ""
    detail: str = ""
    watch_path: str = ""
    out_dir: str = ""

    def __bool__(self) -> bool:
        return self.done

    def to_dict(self) -> dict[str, Any]:
        """Serialize this poll result to a plain dictionary."""
        return asdict(self)


_SPOOL_HEADER_TOKEN_RE = re.compile(r"\btoken=([^\s]+)")


def discover_job_token(
    job_id: str,
    *,
    watch_paths: Sequence[str | Path] = (),
    executor_job_path: str | Path = "",
    ignore_token: str = "",
) -> str:
    """Best-effort local lookup of a rebound job's token from ``executor_job.json`` or spool metadata."""
    cleaned_job = str(job_id or "").strip()
    if not cleaned_job:
        return ""
    ignored = str(ignore_token or "").strip()

    def _accept(candidate: str) -> str:
        tok = str(candidate or "").strip()
        if tok and (not ignored or not hmac.compare_digest(tok, ignored)):
            return tok
        return ""

    ej_raw = str(executor_job_path or "").strip()
    if ej_raw:
        ej = _read_json_safe(Path(ej_raw))
        if isinstance(ej, Mapping) and str(ej.get("job_id") or "").strip() == cleaned_job:
            tok = _accept(str(ej.get("token") or ""))
            if tok:
                return tok

    seen_spools: set[str] = set()
    for raw_wp in watch_paths:
        wp_str = str(raw_wp or "").strip()
        if not wp_str:
            continue
        wp = Path(wp_str)
        spool_dir = (
            wp.parent.parent if wp.parent.name in ("done", "running", "pending") else wp.parent
        )
        spool_key = str(spool_dir)
        if spool_key in seen_spools:
            continue
        seen_spools.add(spool_key)

        for sub in ("pending", "running", "done"):
            sh_path = spool_dir / sub / f"{cleaned_job}.sh"
            try:
                if sh_path.is_file():
                    with sh_path.open("r", encoding="utf-8", errors="ignore") as fh:
                        head = fh.read(2048)
                    for line in head.splitlines():
                        if line.startswith("#spool:"):
                            m = _SPOOL_HEADER_TOKEN_RE.search(line)
                            if m:
                                tok = _accept(m.group(1))
                                if tok:
                                    return tok
            except OSError:
                pass

        json_candidates: list[Path] = [
            spool_dir / "pending" / f"{cleaned_job}.json",
            spool_dir / "running" / f"{cleaned_job}.json",
            spool_dir / "done" / f"{cleaned_job}.json",
        ]
        sidecar = wp if wp.suffix.lower() == ".json" else wp.with_suffix(".json")
        if sidecar not in json_candidates:
            json_candidates.append(sidecar)
        for jp in json_candidates:
            rec = _read_json_safe(jp)
            if not isinstance(rec, Mapping):
                continue
            rec_name = str(rec.get("name") or rec.get("job_id") or "").strip()
            if rec_name and rec_name != cleaned_job:
                continue
            tok = _accept(str(rec.get("token") or ""))
            if tok:
                return tok
    return ""


def poll_watch_path(
    watch_path: str | Path,
    *,
    token: str = "",
    done_json_path: str | Path | None = None,
    out_dir: str = "",
) -> ExecutorPollResult:
    """Perform a pure local ``stat()``/read check on ``watch_path`` (0 LLM tokens, ``OSError``-safe)."""
    wp_str = str(watch_path or "").strip()

    def _pending(reason: str, detail: str) -> ExecutorPollResult:
        return ExecutorPollResult(
            done=False, rc=None, reason=reason, detail=detail, watch_path=wp_str, out_dir=out_dir
        )

    if not wp_str:
        return _pending("missing_watch_path", "watch_path is empty")
    wp = Path(wp_str)
    try:
        wp.stat()
        if not wp.is_file():
            return _pending("pending", f"watch_path is not a regular file yet: {wp}")
        raw_text = wp.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return _pending("pending", f"waiting for completion marker {wp}")
    except OSError as exc:
        return _pending("os_error", f"transient OSError polling {wp}: {exc}")

    record: dict[str, Any] = {}
    rc: int | None = None
    if wp.suffix.lower() == ".json":
        try:
            parsed = json.loads(raw_text) if raw_text else None
        except ValueError:
            parsed = None
        if isinstance(parsed, Mapping):
            record = dict(parsed)
    else:
        if raw_text:
            try:
                rc = int(raw_text.splitlines()[0].strip())
            except ValueError:
                rc = None
        sidecar = Path(done_json_path) if done_json_path is not None else wp.with_suffix(".json")
        if sidecar != wp:
            record = _read_json_safe(sidecar) or {}

    expected_token = str(token or "").strip()
    observed_token = str(record.get("token") or "").strip()
    if (
        expected_token
        and observed_token
        and not hmac.compare_digest(observed_token, expected_token)
    ):
        return _pending("stale_token", f"stale completion receipt at {wp}: token mismatch")

    if rc is None and "rc" in record and not isinstance(record["rc"], bool):
        try:
            rc = int(record["rc"])
        except (TypeError, ValueError):
            rc = None
    if rc is None:
        return _pending(
            "unreadable_rc", f"completion marker {wp} exists but exit code is unreadable"
        )

    reason = str(record.get("reason") or "exit").strip() or "exit"
    rec_detail = str(record.get("detail") or "").strip()
    detail = f"rc={rc} reason={reason} ({wp})" + (f": {rec_detail}" if rec_detail else "")
    return ExecutorPollResult(
        done=True, rc=rc, reason=reason, detail=detail, watch_path=wp_str, out_dir=out_dir
    )


def _is_l2_accuracy_path(path: Path) -> bool:
    name = path.name.lower()
    return (
        name == "l2_accuracy_results.json"
        or (name.startswith("l2_accuracy_results") and name.endswith(".json"))
        or (name.startswith("results_") and name.endswith(".json") and "l2" in path.parts)
    )


def _is_valid_bench_summary_json(path: Path) -> bool:
    name = path.name.lower()
    return (
        path.suffix.lower() == ".json"
        and "timeslice" not in name
        and not name.startswith("provenance")
        and name not in _NON_BENCH_SUMMARY_JSON_NAMES
        and "l1" not in path.parts
        and not _is_l2_accuracy_path(path)
    )


def _summary_priority(path: Path) -> int:
    name = path.name.lower()
    if name == "profile_export_aiperf.json":
        return 0
    if name.startswith("bench_result") and name.endswith(".json"):
        return 1
    return 2 if (name.startswith("profile_export") and name.endswith(".json")) else 3


_NON_LOCKED_INFRA_ENV_KEYS = frozenset(
    {
        "TRITON_CACHE_DIR",
        "TLLM_AUTOTUNER_CACHE_DIR",
        "TLLM_AUTOTUNER_CACHE_PATH",
        "FLASHINFER_WORKSPACE_DIR",
        "FLASHINFER_WORKSPACE_BASE",
        "PIP_CACHE_DIR",
        "UV_CACHE_DIR",
        "CCACHE_DIR",
        "PYTHONPYCACHEPREFIX",
        "TMPDIR",
        "CUDA_DEVICE_MAX_CONNECTIONS",
        "NSYS_TRACE",
        "L2_ALLOW_TOPOLOGY_SCOPED_DISAGG",
    }
)
_NON_LOCKED_INFRA_ENV_PREFIXES = ("UCX_", "OMPI_", "PMIX_", "NCCL_")


def _is_non_locked_infra_env_key(key: str) -> bool:
    cleaned = str(key or "").strip()
    return cleaned in _NON_LOCKED_INFRA_ENV_KEYS or cleaned.startswith(
        _NON_LOCKED_INFRA_ENV_PREFIXES
    )


def _read_sibling_compute_env(
    out_root: Path,
    *,
    watch_path: Path | None = None,
) -> dict[str, str] | None:
    """Parse real compute-node ``../config/gang_common_env.sh`` or archived ``done/<job>.sh`` exports."""
    candidates: list[Path] = [out_root.parent / "config" / "gang_common_env.sh"]
    if watch_path is not None and str(watch_path).strip():
        candidates.append(watch_path.with_suffix(".sh"))
    observed: dict[str, str] = {}
    for env_sh in candidates:
        try:
            if not env_sh.is_file():
                continue
            text = env_sh.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped.startswith("export "):
                continue
            body = stripped[7:]
            if "=" not in body:
                continue
            key, raw_val = body.split("=", 1)
            key = key.strip()
            if not key or not key.replace("_", "").isalnum():
                continue
            try:
                toks = shlex.split(raw_val)
                val = toks[0] if len(toks) == 1 else raw_val
            except ValueError:
                val = raw_val.strip("\"'")
            observed.setdefault(key, val)
        if observed:
            return observed
    return None


def _classify_ab_arm(rel_path: str) -> str:
    """Classify a relative artifact path as paired-A/B ``control`` or ``candidate`` (or ``""``)."""
    dir_parts = [p.lower() for p in Path(rel_path).parts[:-1]]
    for part in dir_parts:
        if part in ("control", "baseline", "arm_a") or part.startswith(
            ("control_", "control-", "baseline_", "baseline-", "arm_a_", "arm_a-")
        ):
            return "control"
        if part in ("candidate", "treatment", "arm_b") or part.startswith(
            ("candidate_", "candidate-", "treatment_", "treatment-", "arm_b_", "arm_b-")
        ):
            return "candidate"
    return ""


def _sha_prefix_match(expected: str, observed: str) -> bool:
    exp = str(expected or "").strip().lower()
    obs = str(observed or "").strip().lower()
    if not exp:
        return True
    if not obs:
        return False
    return obs.startswith(exp) or exp.startswith(obs)


_KNOWN_OUTPUT_SUBDIRS: tuple[str, ...] = (
    "candidate",
    "control",
    "bench",
    "l1",
    "l2",
    "profile",
    "sweep",
)
_CONTROL_ARTIFACT_NAMES: frozenset[str] = frozenset(
    {
        RUN_REQUEST_FILENAME,
        EXECUTOR_JOB_FILENAME,
        CANONICAL_CONFIG_FILENAME,
        BASELINE_CONFIG_FILENAME,
        DISAGG_SPEC_FILENAME,
        "provenance.json",
        CONTROL_PROVENANCE_FILENAME,
    }
)


def inspect_collected_outputs(
    out_dir: str | Path,
    *,
    run_spec: RunSpec | None = None,
    baseline_recipe_sha1: str = "",
    expected_baseline_commit_sha: str = "",
    exclude_paths: Sequence[str | Path] = (),
    watch_path: str | Path | None = None,
) -> dict[str, Any]:
    """Filter benchmark summary JSONs, locate L1/L2 outputs, and verify provenance via TCB."""
    root = Path(out_dir)
    excluded = {Path(p).resolve() for p in exclude_paths if p is not None and str(p).strip()}
    artifacts: dict[str, str] = {}
    control_prioritized: list[tuple[int, str]] = []
    candidate_prioritized: list[tuple[int, str]] = []
    untagged_prioritized: list[tuple[int, str]] = []
    logits_path: str | None = None
    l2_path: str | None = None
    l2_extra_summary_path: str | None = None
    runtime_coverage_path: str | None = None
    prov_paths: list[Path] = []
    control_prov_paths: list[Path] = []

    if root.is_dir():
        discovered_files: set[Path] = set()
        for path in root.rglob("*"):
            if path.is_file():
                discovered_files.add(path)
        # Direct-stat standard output subdirs so stale FUSE/SSHFS readdir(root) caches
        # cannot hide newly created directories (e.g. candidate/ or l1/).
        for subdir_name in _KNOWN_OUTPUT_SUBDIRS:
            sub = root / subdir_name
            try:
                if sub.is_dir():
                    for path in sub.rglob("*"):
                        if path.is_file():
                            discovered_files.add(path)
            except OSError:
                continue
        for path in sorted(discovered_files):
            rel = str(path.relative_to(root))
            if rel.startswith(".stage/"):
                continue
            artifacts[rel] = str(path)
            if path.resolve() in excluded:
                continue
            name_l = path.name.lower()
            arm = _classify_ab_arm(rel)
            if name_l == CONTROL_PROVENANCE_FILENAME:
                control_prov_paths.append(path)
            elif name_l == "provenance.json":
                if arm == "control":
                    control_prov_paths.append(path)
                else:
                    prov_paths.append(path)
            elif name_l in ("l1_logits_check.json", "logits_result.json"):
                if logits_path is None or name_l == "l1_logits_check.json":
                    logits_path = str(path)
            elif name_l == "l2_extra_suites_summary.json":
                l2_extra_summary_path = str(path)
            elif name_l == "runtime_coverage.json":
                runtime_coverage_path = str(path)
            elif _is_l2_accuracy_path(path):
                if l2_path is None or name_l == "l2_accuracy_results.json":
                    l2_path = str(path)
                untagged_prioritized.append((4, str(path)))
            elif _is_valid_bench_summary_json(path) and not path.with_suffix(".rc").is_file():
                entry = (_summary_priority(path), str(path))
                if arm == "control":
                    control_prioritized.append(entry)
                elif arm == "candidate":
                    candidate_prioritized.append(entry)
                else:
                    untagged_prioritized.append(entry)
            elif name_l.endswith((".nsys-rep", ".sqlite", ".ncu-rep")):
                untagged_prioritized.append((5, str(path)))

    control_prioritized.sort(key=lambda item: (item[0], item[1]))
    candidate_prioritized.sort(key=lambda item: (item[0], item[1]))
    untagged_prioritized.sort(key=lambda item: (item[0], item[1]))

    control_output_paths = [p for _, p in control_prioritized]
    if control_output_paths:
        cand_items = candidate_prioritized if candidate_prioritized else untagged_prioritized
        candidate_output_paths = [p for _, p in cand_items]
        raw_result_paths = list(candidate_output_paths)
    else:
        candidate_output_paths = [p for _, p in candidate_prioritized]
        combined = sorted(
            [*candidate_prioritized, *untagged_prioritized], key=lambda item: (item[0], item[1])
        )
        raw_result_paths = [p for _, p in combined]

    prov_file = (
        (root / "provenance.json")
        if (root / "provenance.json").is_file()
        else (prov_paths[0] if prov_paths else None)
    )
    prov_data = _read_json_safe(prov_file) if prov_file is not None else None
    control_prov_file = (
        (root / CONTROL_PROVENANCE_FILENAME)
        if (root / CONTROL_PROVENANCE_FILENAME).is_file()
        else (control_prov_paths[0] if control_prov_paths else None)
    )
    control_prov_data = (
        _read_json_safe(control_prov_file) if control_prov_file is not None else None
    )

    if run_spec is not None:
        if prov_data is None:
            tcb_res = TcbVerificationResult(
                ok=False,
                violations=("missing or unreadable provenance.json",),
                recipe_drifted=False,
                provenance_ok=False,
                recommended_action="reject_provenance_violation",
            )
        else:
            prov_norm = dict(prov_data)
            if (
                not str(prov_norm.get("commit_sha") or "").strip()
                and str(prov_norm.get("staged_commit_sha") or "").strip()
            ):
                prov_norm["commit_sha"] = str(prov_norm["staged_commit_sha"]).strip()
            sibling_env = _read_sibling_compute_env(
                root,
                watch_path=(
                    Path(watch_path)
                    if (watch_path is not None and str(watch_path).strip())
                    else None
                ),
            )
            if sibling_env is not None:
                existing_env = (
                    dict(prov_norm["env"]) if isinstance(prov_norm.get("env"), Mapping) else {}
                )
                prov_norm["env"] = {**sibling_env, **existing_env}
            eff_run_spec = run_spec
            if run_spec.locked_env and any(
                _is_non_locked_infra_env_key(k) for k, _ in run_spec.locked_env
            ):
                filtered_locked = tuple(
                    (k, v) for k, v in run_spec.locked_env if not _is_non_locked_infra_env_key(k)
                )
                eff_run_spec = replace(run_spec, locked_env=filtered_locked)
            tcb_res = verify_run_provenance(
                eff_run_spec, prov_norm, baseline_recipe_sha1=baseline_recipe_sha1
            )
            if prov_data.get("ok") is False:
                tcb_res = TcbVerificationResult(
                    ok=False,
                    violations=(*tcb_res.violations, "provenance.json reported ok=False"),
                    recipe_drifted=tcb_res.recipe_drifted,
                    provenance_ok=False,
                    recommended_action="reject_provenance_violation",
                )
        extra_ctrl_violations: list[str] = []
        exp_base_sha = str(expected_baseline_commit_sha or "").strip()
        if control_output_paths and exp_base_sha:
            if control_prov_data is None:
                extra_ctrl_violations.append(
                    "missing or unreadable control_provenance.json for paired A/B control arm"
                )
            else:
                if control_prov_data.get("ok") is False:
                    extra_ctrl_violations.append("control_provenance.json reported ok=False")
                obs_ctrl_sha = str(
                    control_prov_data.get("commit_sha")
                    or control_prov_data.get("staged_commit_sha")
                    or ""
                ).strip()
                if not _sha_prefix_match(exp_base_sha, obs_ctrl_sha):
                    extra_ctrl_violations.append(
                        f"control_provenance commit mismatch: expected {exp_base_sha[:12]!r}, "
                        f"got {obs_ctrl_sha[:12]!r}"
                    )
        if extra_ctrl_violations:
            tcb_res = TcbVerificationResult(
                ok=False,
                violations=(*tcb_res.violations, *extra_ctrl_violations),
                recipe_drifted=tcb_res.recipe_drifted,
                provenance_ok=False,
                recommended_action="reject_provenance_violation",
            )
        tcb_dict = tcb_res.to_dict()
    else:
        ok_flag = bool(prov_data is not None and prov_data.get("ok", False))
        tcb_dict = {
            "ok": ok_flag,
            "violations": [] if ok_flag else ["missing or failing provenance.json"],
            "recipe_drifted": False,
            "provenance_ok": ok_flag,
            "recommended_action": "accept" if ok_flag else "reject_provenance_violation",
        }

    return {
        "provenance_ok": bool(tcb_dict["provenance_ok"]),
        "recipe_drifted": bool(tcb_dict["recipe_drifted"]),
        "tcb_ok": bool(tcb_dict["ok"]),
        "tcb_verification": tcb_dict,
        "violations": list(tcb_dict["violations"]),
        "raw_result_paths": raw_result_paths,
        "control_output_paths": control_output_paths,
        "candidate_output_paths": candidate_output_paths,
        "logits_result_path": logits_path,
        "l2_accuracy_path": l2_path,
        "l2_extra_summary_path": l2_extra_summary_path,
        "runtime_coverage_path": runtime_coverage_path,
        "artifacts": artifacts,
        "provenance": prov_data or {},
        "control_provenance": control_prov_data or {},
    }


def _extract_site_info(site_id: str, spec: Any) -> dict[str, Any]:
    env = _field(spec, "environment")
    dev = _field(spec, "device")
    lease = _field(env, "lease")
    access = _field(env, "access")
    sessions = tuple(_field(env, "sessions", ()) or ())
    chosen = next(
        (
            s
            for s in sessions
            if str(_field(s, "pool", "") or "").strip().lower() in ("bench", "gates")
            and str(_field(s, "spool", "") or "").strip()
        ),
        None,
    ) or next((s for s in sessions if str(_field(s, "spool", "") or "").strip()), None)
    spool_dir = (
        str(_field(chosen, "spool") or _field(env, "spool") or _field(spec, "spool_dir") or "")
        .strip()
        .rstrip("/")
    )
    gpn = (
        _positive_int(_field(chosen, "gpus_per_node"))
        or _positive_int(_field(env, "gpus_per_node"))
        or _positive_int(_field(dev, "gpus_per_node"))
        or _positive_int(_field(spec, "gpus_per_node"))
        or 8
    )
    max_nodes = (
        _positive_int(_field(lease, "max_nodes"))
        or _positive_int(_field(chosen, "nodes"))
        or _positive_int(_field(spec, "max_nodes"))
        or 1
    )
    return {
        "site_id": site_id,
        "gpus_per_node": gpn,
        "max_nodes": max_nodes,
        "spool_dir": spool_dir,
        "interconnect_class": str(_field(dev, "interconnect", "") or "").strip(),
        "mount_map": _field(access, "mount_map"),
    }


def _normalize_site_specs(
    site_specs: Mapping[str, Any] | Sequence[Any],
) -> dict[str, dict[str, Any]]:
    if isinstance(site_specs, Mapping):
        return {
            str(sid).strip(): _extract_site_info(str(sid).strip(), s)
            for sid, s in site_specs.items()
            if str(sid).strip()
        }
    out: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(site_specs or ()):
        sid, spec = (
            (str(item[0]).strip() or f"site-{idx}", item[1])
            if (isinstance(item, tuple) and len(item) == 2)
            else (str(getattr(item, "site_id", "") or f"site-{idx}").strip(), item)
        )
        out[sid] = _extract_site_info(sid, spec)
    return out


class AgentDrivenExecutor:
    """Thin Executor-First runtime bridge delegating job submission to ``dispatch_fn(RunRequest)``."""

    def __init__(
        self,
        workspace: str | Path,
        ops_memory: OpsMemoryStore,
        dispatch_fn: Callable[[RunRequest], ExecutorJobHandle],
        *,
        task_spec: Any | None = None,
        site_specs: Mapping[str, Any] | Sequence[Any] = (),
        site_config_paths: Sequence[str | Path] = (),
        reference_recipes_dir: str | Path | None = None,
        mount_map: MountPathMapper | Mapping[str, str] | str | None = None,
        capacity_gpus: int | None = None,
        baseline_recipe_sha1: str = "",
        exclude_nodes_fn: Callable[[str], Sequence[str]] | None = None,
        output_settle_timeout_s: float = 25.0,
        output_settle_poll_s: float = 2.0,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.ops_memory = ops_memory
        self.dispatch_fn = dispatch_fn
        self.task_spec = task_spec
        self._sites = _normalize_site_specs(site_specs)
        self.site_config_paths = tuple(
            str(Path(p).resolve()) for p in site_config_paths if str(p).strip()
        )
        self.reference_recipes_dir = (
            str(Path(reference_recipes_dir).resolve())
            if reference_recipes_dir is not None and str(reference_recipes_dir).strip()
            else ""
        )
        entries = list(_coerce_mount_mapper(mount_map).entries)
        self._site_mappers: dict[str, MountPathMapper] = {}
        for sid, info in self._sites.items():
            if info.get("mount_map"):
                site_mapper = _coerce_mount_mapper(info["mount_map"])
                self._site_mappers[sid] = site_mapper
                for pair in site_mapper.entries:
                    if pair not in entries:
                        entries.append(pair)
        self.mount_map = MountPathMapper(
            tuple(entries) if entries else MountPathMapper.from_env().entries
        )
        self.capacity_gpus = _positive_int(capacity_gpus)
        self.baseline_recipe_sha1 = str(baseline_recipe_sha1 or "").strip().lower()
        self._baseline_recipe_by_id: dict[str, str] = {}
        self.exclude_nodes_fn = exclude_nodes_fn
        self.output_settle_timeout_s = max(0.0, float(output_settle_timeout_s))
        self.output_settle_poll_s = max(0.01, float(output_settle_poll_s))
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def set_exclude_nodes_fn(self, fn: Callable[[str], Sequence[str]] | None) -> None:
        """Bind a dynamic bad-node lookup callback (typically ``ops_memory.active_excluded_nodes``)."""
        self.exclude_nodes_fn = fn

    def _is_site_unavailable(self, site_id: str, health: Mapping[str, Mapping[str, Any]]) -> bool:
        info = health.get(site_id)
        return (
            isinstance(info, Mapping)
            and str(info.get("status") or "").strip().lower() in _UNAVAILABLE_HEALTH_STATUSES
        )

    def preferred_healthy_spool_dir(self, *, local: bool = False) -> str:
        """Return the spool directory of the highest-priority healthy site."""
        health = self.ops_memory.all_site_health()
        fallback = ""
        fallback_sid = ""
        for sid, info in self._sites.items():
            spool = str(info.get("spool_dir") or "").strip()
            if not spool:
                continue
            if not fallback:
                fallback = spool
                fallback_sid = sid
            if not self._is_site_unavailable(sid, health):
                mapper = self._site_mappers.get(sid, self.mount_map)
                return str(mapper.to_local(spool, strict=False)) if local else spool
        mapper = self._site_mappers.get(fallback_sid, self.mount_map)
        return str(mapper.to_local(fallback, strict=False)) if (local and fallback) else fallback

    @property
    def default_spool_dir(self) -> str:
        """Preferred healthy site's spool directory."""
        return self.preferred_healthy_spool_dir(local=False)

    def free_gpus(self) -> int:
        """Report aggregate GPU capacity across healthy declared sites."""
        if self.capacity_gpus is not None:
            return self.capacity_gpus
        if not self._sites:
            return (
                _positive_int(_field(_field(self.task_spec, "environment"), "gpus_per_node"))
                or _positive_int(_field(_field(self.task_spec, "device"), "gpus_per_node"))
                or 8
            )
        health = self.ops_memory.all_site_health()
        return sum(
            int(info["gpus_per_node"]) * int(info["max_nodes"])
            for sid, info in self._sites.items()
            if not self._is_site_unavailable(sid, health)
        )

    def resource_snapshot(self) -> dict[str, Any]:
        """Return a structured multi-site resource and health snapshot."""
        health = self.ops_memory.all_site_health()
        sites_info: dict[str, Any] = {}
        unavailable: list[str] = []
        unavailable_details: dict[str, str] = {}
        pref_site = pref_spool = ""
        for sid, info in self._sites.items():
            h_rec = health.get(sid) or {}
            unavail = self._is_site_unavailable(sid, health)
            if unavail:
                unavailable.append(sid)
                unavailable_details[sid] = str(
                    h_rec.get("reason") or h_rec.get("status") or "unavailable"
                ).strip()
            elif not pref_site:
                pref_site, pref_spool = sid, str(info.get("spool_dir") or "")
            sites_info[sid] = {
                "gpus_per_node": info["gpus_per_node"],
                "max_nodes": info["max_nodes"],
                "interconnect_class": info["interconnect_class"],
                "spool_dir": info["spool_dir"],
                "unavailable": unavail,
                "status": str(h_rec.get("status") or "healthy"),
                "excluded_nodes": self.ops_memory.active_excluded_nodes(sid),
            }
        if not pref_site and self._sites:
            pref_site = next(iter(self._sites))
            pref_spool = str(self._sites[pref_site].get("spool_dir") or "")
        return {
            "executor": "agent_driven",
            "free_gpus": self.free_gpus(),
            "default_spool_dir": pref_spool,
            "preferred_healthy_site": pref_site,
            "preferred_healthy_spool_dir": pref_spool,
            "unavailable_sites": unavailable,
            "unavailable_details": unavailable_details,
            "all_sites_unavailable": bool(self._sites) and len(unavailable) == len(self._sites),
            "sites": sites_info,
        }

    def _default_recipe(self, gpus: int, deployment: str) -> tuple[str, str]:
        gpn_values = [
            int(info["gpus_per_node"])
            for info in self._sites.values()
            if int(info.get("gpus_per_node") or 0) > 0
        ]
        single_node_max_gpus = min(gpn_values) if gpn_values else 8
        target = (
            "distilled_nvl72_gang_py_rsh"
            if (deployment == "disagg" or gpus > single_node_max_gpus)
            else "distilled_single_node_spool"
        )
        recipe = self.ops_memory.get_recipe(target) or (
            BUILTIN_DISTILLED_RECIPES[0] if BUILTIN_DISTILLED_RECIPES else None
        )
        return (
            (recipe.recipe_id, recipe.recipe_sha1)
            if recipe is not None
            else (DEFAULT_EXEC_RECIPE_ID, "")
        )

    def _prepare_and_submit(
        self,
        task: Any,
        *,
        phase: str,
        out_dir: Path | str,
        runner_dir: Path | str = "",
        commit_sha: str = "",
        repo_path: Path | str | None = None,
        overlay_path: Path | str | None = None,
        base_config_path: Path | str | None = None,
        serving_config: Mapping[str, Any] | None = None,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        gpus: int | None = None,
        concurrency: int | None = None,
        point_id: str | None = None,
        topology: str | None = None,
        regime: str | None = None,
        run_l1_logits: bool = True,
        sweep_points: Sequence[Mapping[str, Any]] = (),
        extra_env: Mapping[str, str] | None = None,
        unset_forced_al: bool = False,
        baseline_commit_sha: str = "",
        baseline_repo_path: Path | str | None = None,
        paired_ab_rounds: int | None = None,
    ) -> dict[str, Any]:
        task_id = str(_field(task, "id") or phase)
        out_path = Path(out_dir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)

        base_input: Path | Mapping[str, Any] | None = None
        if base_config_path is not None and str(base_config_path).strip():
            base_input = Path(base_config_path)
        elif isinstance(serving_config, Mapping) and serving_config:
            base_input = serving_config
        elif sweep_points:
            for key in ("base_config_path", "base_config", "seed_config"):
                cand = sweep_points[0].get(key)
                if isinstance(cand, Mapping) and cand:
                    base_input = cand
                    break
                if isinstance(cand, (str, Path)) and str(cand).strip():
                    base_input = Path(str(cand))
                    break
        if base_input is None and str(deployment or "").strip().lower() != "disagg":
            search_space = _field(self.task_spec, "search_space")
            seeds = _field(search_space, "seed_configs") or _field(self.task_spec, "seed_configs")
            if isinstance(seeds, Sequence) and not isinstance(seeds, (str, bytes)):
                want_g = _positive_int(gpus) or _positive_int(_field(task, "gpus")) or 4
                fallback_seed: dict[str, Any] | None = None
                for sc in seeds:
                    if not isinstance(sc, Mapping) or sc.get("deployment") == "disagg":
                        continue
                    cleaned_sc = {str(k): v for k, v in sc.items() if str(k) != "name"}
                    if fallback_seed is None:
                        fallback_seed = cleaned_sc
                    tp_s = int(cleaned_sc.get("tensor_parallel_size") or 1)
                    pp_s = int(cleaned_sc.get("pipeline_parallel_size") or 1)
                    if tp_s * pp_s == want_g:
                        fallback_seed = cleaned_sc
                        break
                if fallback_seed:
                    base_input = fallback_seed

        ov_input = (
            Path(overlay_path) if (overlay_path is not None and str(overlay_path).strip()) else None
        )
        scenario = _field(self.task_spec, "scenario")
        invariants = _field(scenario, "invariants")
        locked_inv = invariants if isinstance(invariants, Mapping) else {}
        merged_cfg, overlay_env, _ = merge_serving_config_and_overlay(
            base_input,
            ov_input,
            locked_invariants=locked_inv,
        )
        canonical_cfg_path = _write_text_atomic(
            out_path / CANONICAL_CONFIG_FILENAME,
            yaml.safe_dump(merged_cfg, sort_keys=True, allow_unicode=True),
        )
        baseline_cfg_path_str = ""
        eff_baseline_sha = ""
        eff_baseline_repo = ""
        eff_ab_rounds = 0
        if phase == "ab_sanity":
            baseline_cfg, _, _ = merge_serving_config_and_overlay(
                base_input,
                None,
                locked_invariants=locked_inv,
            )
            baseline_cfg_path_str = str(
                _write_text_atomic(
                    out_path / BASELINE_CONFIG_FILENAME,
                    yaml.safe_dump(baseline_cfg, sort_keys=True, allow_unicode=True),
                )
            )
            eff_baseline_sha = str(baseline_commit_sha or "").strip()
            eff_baseline_repo = (
                str(baseline_repo_path or "").strip()
                or str(
                    _field(_field(self.task_spec, "identity"), "trtllm_repo_path", "") or ""
                ).strip()
            )
            explicit_rounds = _positive_int(paired_ab_rounds)
            if explicit_rounds is not None:
                eff_ab_rounds = explicit_rounds
            else:
                dur_raw = _field(scenario, "duration_s")
                try:
                    dur_s = float(dur_raw) if dur_raw is not None else 0.0
                except (TypeError, ValueError):
                    dur_s = 0.0
                eff_ab_rounds = 1 if dur_s >= 1800.0 else 2
        disagg_path_str = ""
        if isinstance(disagg_spec, Mapping) and disagg_spec:
            disagg_path_str = str(
                _write_text_atomic(
                    out_path / DISAGG_SPEC_FILENAME,
                    yaml.safe_dump(dict(disagg_spec), sort_keys=True, allow_unicode=True),
                )
            )

        eff_deployment = str(deployment).strip().lower() or ("disagg" if disagg_path_str else "agg")
        eff_gpus = _positive_int(gpus) or _positive_int(_field(task, "gpus"))
        if eff_gpus is None:
            tp, _ep, pp = derive_parallel_sizes_from_config(merged_cfg, default_tp=1, default_pp=1)
            eff_gpus = max(1, tp * pp)

        locked_env: dict[str, str] = {}
        env_spec = _field(self.task_spec, "environment")
        if callable(getattr(env_spec, "effective_env", None)):
            for k, v in env_spec.effective_env().items():
                if not _is_non_locked_infra_env_key(str(k)):
                    locked_env[str(k)] = str(v)
        locked_env.update(overlay_env)
        if extra_env:
            locked_env.update(
                {
                    str(k): str(v)
                    for k, v in extra_env.items()
                    if str(k).strip() and not _is_non_locked_infra_env_key(str(k))
                }
            )
        if unset_forced_al:
            locked_env.pop("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", None)

        cfg_payload: Mapping[str, Any] = (
            dict(disagg_spec)
            if (eff_deployment == "disagg" and isinstance(disagg_spec, Mapping) and not merged_cfg)
            else (
                {"serving_config": merged_cfg, "disagg_spec": dict(disagg_spec)}
                if (eff_deployment == "disagg" and isinstance(disagg_spec, Mapping))
                else merged_cfg
            )
        )
        recipe_id, recipe_sha1 = self._default_recipe(eff_gpus, eff_deployment)
        request_id = f"{phase}-{task_id}-{uuid.uuid4().hex[:8]}"
        run_spec = build_run_spec(
            run_id=request_id,
            task_id=task_id,
            expected_commit_sha=commit_sha,
            expected_config_sha256=compute_config_sha256(cfg_payload),
            scenario_sha1=str(_field(scenario, "scenario_sha1", "") or "").strip(),
            exec_recipe_id=recipe_id,
            exec_recipe_sha1=recipe_sha1,
            expected_gpus=eff_gpus,
            deployment=eff_deployment,
            locked_env=locked_env,
        )

        eff_repo = (
            str(repo_path or "").strip()
            or str(_field(_field(self.task_spec, "identity"), "trtllm_repo_path", "") or "").strip()
        )
        exec_job_path = out_path / EXECUTOR_JOB_FILENAME
        request = RunRequest(
            request_id=request_id,
            task_id=task_id,
            phase=phase,
            commit_sha=commit_sha,
            repo_path=eff_repo,
            canonical_serving_config_path=str(canonical_cfg_path),
            disagg_spec_path=disagg_path_str,
            overlay_path=str(ov_input.resolve()) if ov_input is not None else "",
            deployment=eff_deployment,
            gpus=eff_gpus,
            concurrency=_positive_int(concurrency),
            point_id=str(point_id or "").strip(),
            topology=str(topology or "").strip(),
            regime=str(regime or "").strip(),
            run_l1_logits=bool(run_l1_logits),
            runner_dir=str(Path(runner_dir).resolve()) if str(runner_dir).strip() else "",
            out_dir=str(out_path),
            run_spec=run_spec,
            sweep_points=tuple(dict(pt) for pt in sweep_points),
            site_config_paths=self.site_config_paths,
            reference_recipes_dir=self.reference_recipes_dir,
            executor_job_path=str(exec_job_path),
            baseline_commit_sha=eff_baseline_sha,
            baseline_repo_path=eff_baseline_repo or eff_repo if phase == "ab_sanity" else "",
            baseline_serving_config_path=baseline_cfg_path_str,
            paired_ab_rounds=eff_ab_rounds,
        )
        exec_job_path.unlink(missing_ok=True)
        request_path = request.write_json(out_path / RUN_REQUEST_FILENAME)

        raw_handle = self.dispatch_fn(request)
        if raw_handle is None and exec_job_path.is_file():
            handle = ExecutorJobHandle.read_json(exec_job_path)
        elif isinstance(raw_handle, ExecutorJobHandle):
            handle = raw_handle
        elif isinstance(raw_handle, Mapping):
            handle = ExecutorJobHandle.from_dict(raw_handle)
        else:
            raise TypeError(
                f"dispatch_fn must return ExecutorJobHandle or mapping, got {type(raw_handle).__name__}"
            )

        if not handle.out_dir:
            handle = replace(handle, out_dir=str(out_path))
        handle.write_json(exec_job_path)

        eff_recipe_id = handle.exec_recipe_id or run_spec.exec_recipe_id
        eff_recipe_sha1 = handle.exec_recipe_sha1 or run_spec.exec_recipe_sha1
        eff_run_spec = replace(
            run_spec, exec_recipe_id=eff_recipe_id, exec_recipe_sha1=eff_recipe_sha1
        )
        if eff_recipe_id and eff_recipe_sha1:
            with self._lock:
                self._baseline_recipe_by_id.setdefault(eff_recipe_id, eff_recipe_sha1)

        meta: dict[str, Any] = {
            "job_id": handle.job_id,
            "watch_path": handle.watch_path,
            "spool": handle.spool or str(Path(handle.watch_path).parent),
            "out_dir": handle.out_dir,
            "request_id": request.request_id,
            "request_path": str(request_path),
            "executor_job_path": str(exec_job_path),
            "phase": phase,
            "commit_sha": commit_sha,
            "deployment": eff_deployment,
            "gpus": eff_gpus,
            "total_gpus": eff_gpus,
            "site_id": handle.site_id,
            "slurm_job_id": handle.slurm_job_id,
            "exec_recipe_id": eff_recipe_id,
            "exec_recipe_sha1": eff_recipe_sha1,
            "token": handle.token,
            "run_spec": eff_run_spec.to_dict(),
        }
        if request.baseline_commit_sha:
            meta["baseline_commit_sha"] = request.baseline_commit_sha
        if request.paired_ab_rounds > 0:
            meta["paired_ab_rounds"] = request.paired_ab_rounds
        if request.concurrency is not None:
            meta["concurrency"] = request.concurrency
        for k in ("point_id", "topology", "regime"):
            if getattr(request, k):
                meta[k] = getattr(request, k)
        with self._lock:
            self._jobs[handle.job_id] = dict(meta)
        return meta

    def submit_bench_candidate(
        self,
        task: Any,
        *,
        commit_sha: str,
        runner_dir: Path | str,
        out_dir: Path | str,
        overlay_path: Path | str | None = None,
        run_l1_logits: bool = True,
        base_config_path: Path | str | None = None,
        serving_config: Mapping[str, Any] | None = None,
        repo_path: Path | str | None = None,
        concurrency: int | None = None,
        point_id: str | None = None,
        topology: str | None = None,
        regime: str | None = None,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        gpus: int | None = None,
        paired_ab: bool = False,
        baseline_commit_sha: str = "",
        baseline_repo_path: Path | str | None = None,
        paired_ab_rounds: int | None = None,
        extra_env: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Freeze a candidate benchmark ``RunRequest`` and dispatch it via ``Executor``."""
        return self._prepare_and_submit(
            task,
            phase="ab_sanity" if paired_ab else "bench",
            commit_sha=commit_sha,
            runner_dir=runner_dir,
            out_dir=out_dir,
            overlay_path=overlay_path,
            run_l1_logits=run_l1_logits,
            base_config_path=base_config_path,
            serving_config=serving_config,
            repo_path=repo_path,
            concurrency=concurrency,
            point_id=point_id,
            topology=topology,
            regime=regime,
            deployment=deployment,
            disagg_spec=disagg_spec,
            gpus=gpus,
            baseline_commit_sha=baseline_commit_sha,
            baseline_repo_path=baseline_repo_path,
            paired_ab_rounds=paired_ab_rounds,
            extra_env=extra_env,
        )

    def submit_sweep_plan(
        self,
        task: Any,
        *,
        sweep_points: Sequence[Mapping[str, Any]],
        runner_dir: Path | str,
        out_dir: Path | str,
        base_config_path: Path | str | None = None,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        gpus: int | None = None,
        commit_sha: str = "",
        repo_path: Path | str | None = None,
        extra_env: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Freeze a frontier sweep ``RunRequest`` and dispatch it via ``Executor``."""
        if not sweep_points:
            raise ValueError("sweep_points must be non-empty")
        return self._prepare_and_submit(
            task,
            phase="sweep",
            sweep_points=sweep_points,
            runner_dir=runner_dir,
            out_dir=out_dir,
            base_config_path=base_config_path,
            deployment=deployment,
            disagg_spec=disagg_spec,
            gpus=gpus,
            commit_sha=commit_sha,
            repo_path=repo_path,
            run_l1_logits=False,
            extra_env=extra_env,
        )

    def submit_profile_capture(
        self,
        task: Any,
        *,
        runner_dir: Path | str,
        out_dir: Path | str,
        extra_env: Mapping[str, str] | None = None,
        base_config_path: Path | str | None = None,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        gpus: int | None = None,
        commit_sha: str = "",
        repo_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Freeze a profiler capture ``RunRequest`` and dispatch it via ``Executor``."""
        return self._prepare_and_submit(
            task,
            phase="profile",
            runner_dir=runner_dir,
            out_dir=out_dir,
            extra_env=extra_env,
            base_config_path=base_config_path,
            deployment=deployment,
            disagg_spec=disagg_spec,
            gpus=gpus,
            commit_sha=commit_sha,
            repo_path=repo_path,
            run_l1_logits=False,
        )

    def submit_milestone_reconcile(
        self,
        task: Any,
        *,
        commit_sha: str,
        runner_dir: Path | str,
        out_dir: Path | str,
        overlay_path: Path | str | None = None,
        base_config_path: Path | str | None = None,
        serving_config: Mapping[str, Any] | None = None,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        gpus: int | None = None,
        point_id: str | None = None,
        topology: str | None = None,
        regime: str | None = None,
        repo_path: Path | str | None = None,
        extra_env: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Freeze an uncontaminated L2 milestone ``RunRequest`` and dispatch it via ``Executor``."""
        return self._prepare_and_submit(
            task,
            phase="milestone",
            commit_sha=commit_sha,
            runner_dir=runner_dir,
            out_dir=out_dir,
            overlay_path=overlay_path,
            base_config_path=base_config_path,
            serving_config=serving_config,
            deployment=deployment,
            disagg_spec=disagg_spec,
            gpus=gpus,
            point_id=point_id,
            topology=topology,
            regime=regime,
            repo_path=repo_path,
            run_l1_logits=False,
            unset_forced_al=True,
            extra_env=extra_env,
        )

    def submit_dev_job(
        self,
        task: Any,
        request_path: Path | str,
        *,
        repo_path: Path | str | None = None,
        commit_sha: str = "",
        default_out_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        """Thin 0-token pass-through for an Optimizer-authored ``dev_job`` ``run_request.json``.

        Reads Optimizer's cluster-agnostic ``run_request.json``, enriches control-plane
        fields (``request_id``, ``task_id``, ``run_spec``, ``site_config_paths``,
        ``executor_job_path``) without altering Optimizer's ``command`` or resource intent,
        and dispatches exclusively through the ``Executor`` agent.
        """
        req_path = Path(request_path).resolve()
        if not req_path.is_file():
            raise FileNotFoundError(f"dev_job run_request file does not exist: {req_path}")
        raw_text = req_path.read_text(encoding="utf-8")
        try:
            raw = json.loads(raw_text)
        except ValueError:
            try:
                raw = yaml.safe_load(raw_text)
            except yaml.YAMLError as exc:
                raise InvalidRunRequestError(
                    f"dev_job run_request at {req_path} is not valid JSON or YAML: {exc}"
                ) from exc
        if not isinstance(raw, Mapping):
            raise InvalidRunRequestError(
                f"dev_job run_request at {req_path} must be a JSON/YAML mapping"
            )

        forbidden = [
            key
            for key in _FORBIDDEN_DEV_JOB_INFRA_KEYS
            if raw.get(key) is not None and str(raw.get(key)).strip()
        ]
        if forbidden:
            raise InvalidRunRequestError(
                f"dev_job run_request at {req_path} must be cluster-agnostic; "
                f"forbidden infra field(s) {forbidden} belong exclusively to Executor"
            )

        raw_phase = str(raw.get("phase") or "dev_job").strip().lower()
        if raw_phase != "dev_job":
            raise InvalidRunRequestError(
                f"SUBMIT_JOB expects phase='dev_job' in {req_path}; got {raw_phase!r}"
            )

        command = str(raw.get("command") or "").strip()
        if not command:
            raise InvalidRunRequestError(
                f"dev_job run_request at {req_path} must define a non-empty 'command'"
            )

        raw_gpus = raw.get("gpus")
        if raw_gpus is None:
            eff_gpus = _positive_int(_field(task, "gpus")) or 1
        elif isinstance(raw_gpus, bool) or not isinstance(raw_gpus, int) or raw_gpus < 0:
            raise InvalidRunRequestError(
                f"dev_job run_request.gpus must be a non-negative int; got {raw_gpus!r}"
            )
        else:
            eff_gpus = int(raw_gpus)

        raw_nodes = raw.get("nodes")
        if raw_nodes is None:
            eff_nodes: int | None = None
        else:
            eff_nodes = _positive_int(raw_nodes)
            if eff_nodes is None:
                raise InvalidRunRequestError(
                    f"dev_job run_request.nodes must be positive; got {raw_nodes!r}"
                )

        raw_wall = raw.get("wall_s")
        if raw_wall is None:
            eff_wall: int | None = None
        else:
            eff_wall = _positive_int(raw_wall)
            if eff_wall is None:
                raise InvalidRunRequestError(
                    f"dev_job run_request.wall_s must be positive; got {raw_wall!r}"
                )

        raw_env = raw.get("env")
        if raw_env is None:
            env_map: dict[str, str] = {}
        elif isinstance(raw_env, Mapping):
            env_map = {str(k).strip(): str(v) for k, v in raw_env.items() if str(k).strip()}
        else:
            raise InvalidRunRequestError("dev_job run_request.env must be a mapping")

        raw_artifacts = raw.get("artifact_paths")
        if raw_artifacts is None:
            artifact_paths: tuple[str, ...] = ()
        elif isinstance(raw_artifacts, (list, tuple)):
            artifact_paths = tuple(str(p).strip() for p in raw_artifacts if str(p).strip())
        else:
            raise InvalidRunRequestError(
                "dev_job run_request.artifact_paths must be a list of paths"
            )

        task_id = str(_field(task, "id") or raw.get("task_id") or "dev_job").strip()
        raw_out = str(raw.get("out_dir") or "").strip()
        if raw_out:
            out_p = Path(raw_out)
            out_path = (
                out_p.resolve() if out_p.is_absolute() else (req_path.parent / out_p).resolve()
            )
        elif default_out_dir is not None and str(default_out_dir).strip():
            out_path = Path(default_out_dir).resolve()
        else:
            out_path = (req_path.parent / "out").resolve()
        out_path.mkdir(parents=True, exist_ok=True)

        eff_repo = (
            str(raw.get("repo_path") or raw.get("worktree") or "").strip()
            or str(repo_path or "").strip()
            or str(_field(_field(self.task_spec, "identity"), "trtllm_repo_path", "") or "").strip()
        )
        eff_commit = str(raw.get("commit_sha") or commit_sha or "").strip()
        disk_tier = bool(raw.get("disk_tier", False))
        job_name = str(raw.get("job_name") or "").strip()
        request_id = str(raw.get("request_id") or "").strip() or (
            f"dev_job-{task_id}-{uuid.uuid4().hex[:8]}"
        )
        recipe_id, recipe_sha1 = self._default_recipe(max(1, eff_gpus), "agg")
        scenario = _field(self.task_spec, "scenario")
        cfg_digest = compute_config_sha256(
            {
                "command": command,
                "env": env_map,
                "gpus": eff_gpus,
                "nodes": eff_nodes,
                "wall_s": eff_wall,
                "disk_tier": disk_tier,
            }
        )
        run_spec = build_run_spec(
            run_id=request_id,
            task_id=task_id,
            expected_commit_sha=eff_commit,
            expected_config_sha256=cfg_digest,
            scenario_sha1=str(_field(scenario, "scenario_sha1", "") or "").strip(),
            exec_recipe_id=recipe_id,
            exec_recipe_sha1=recipe_sha1,
            expected_gpus=eff_gpus,
            deployment="agg",
            locked_env=env_map,
        )
        exec_job_path = out_path / EXECUTOR_JOB_FILENAME
        request = RunRequest(
            request_id=request_id,
            task_id=task_id,
            phase="dev_job",
            commit_sha=eff_commit,
            repo_path=eff_repo,
            deployment="agg",
            gpus=eff_gpus,
            run_l1_logits=False,
            out_dir=str(out_path),
            run_spec=run_spec,
            site_config_paths=self.site_config_paths,
            reference_recipes_dir=self.reference_recipes_dir,
            executor_job_path=str(exec_job_path),
            command=command,
            nodes=eff_nodes,
            wall_s=eff_wall,
            disk_tier=disk_tier,
            env=env_map,
            artifact_paths=artifact_paths,
            job_name=job_name,
        )
        exec_job_path.unlink(missing_ok=True)
        request.write_json(req_path)
        out_req_path = out_path / RUN_REQUEST_FILENAME
        if out_req_path.resolve() != req_path:
            request.write_json(out_req_path)

        try:
            raw_handle = self.dispatch_fn(request)
            if raw_handle is None and exec_job_path.is_file():
                handle = ExecutorJobHandle.read_json(exec_job_path)
            elif isinstance(raw_handle, ExecutorJobHandle):
                handle = raw_handle
            elif isinstance(raw_handle, Mapping):
                handle = ExecutorJobHandle.from_dict(raw_handle)
            else:
                raise TypeError(
                    f"dispatch_fn must return ExecutorJobHandle or mapping, "
                    f"got {type(raw_handle).__name__}"
                )
            if not handle.out_dir:
                handle = replace(handle, out_dir=str(out_path))
            handle.write_json(exec_job_path)
        except ExecutorDispatchError:
            raise
        except Exception as exc:
            raise ExecutorDispatchError(
                f"Executor dispatch failed for {request.request_id}: {exc}"
            ) from exc

        eff_recipe_id = handle.exec_recipe_id or run_spec.exec_recipe_id
        eff_recipe_sha1 = handle.exec_recipe_sha1 or run_spec.exec_recipe_sha1
        eff_run_spec = replace(
            run_spec, exec_recipe_id=eff_recipe_id, exec_recipe_sha1=eff_recipe_sha1
        )
        meta: dict[str, Any] = {
            "job_id": handle.job_id,
            "watch_path": handle.watch_path,
            "spool": handle.spool or str(Path(handle.watch_path).parent),
            "out_dir": handle.out_dir,
            "request_id": request.request_id,
            "request_path": str(req_path),
            "executor_job_path": str(exec_job_path),
            "phase": "dev_job",
            "commit_sha": eff_commit,
            "deployment": "agg",
            "gpus": eff_gpus,
            "total_gpus": eff_gpus,
            "nodes": eff_nodes,
            "wall_s": eff_wall,
            "disk_tier": disk_tier,
            "command": command,
            "artifact_paths": list(artifact_paths),
            "job_name": job_name,
            "site_id": handle.site_id,
            "slurm_job_id": handle.slurm_job_id,
            "exec_recipe_id": eff_recipe_id,
            "exec_recipe_sha1": eff_recipe_sha1,
            "token": handle.token,
            "submitted_at": handle.submitted_at,
            "run_spec": eff_run_spec.to_dict(),
        }
        with self._lock:
            self._jobs[handle.job_id] = dict(meta)
        return meta

    def rebind_job(
        self,
        old_job_id: str,
        new_meta: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Update in-memory watch tracking when Executor re-dispatches a stalled job."""
        new_job_id = str(new_meta.get("job_id") or "").strip()
        if not new_job_id:
            raise ValueError("rebind_job requires a non-empty 'job_id'")
        with self._lock:
            prev = dict(self._jobs.get(old_job_id) or {})
            merged = {**prev, **{k: v for k, v in new_meta.items() if v is not None and v != ""}}
            merged["job_id"] = new_job_id
            old_watch = str(prev.get("watch_path") or "").strip()
            new_watch = str(new_meta.get("watch_path") or "").strip()
            job_changed = bool(
                (old_job_id and old_job_id != new_job_id)
                or (old_watch and new_watch and old_watch != new_watch)
            )
            explicit_token = str(new_meta.get("token") or "").strip()
            if explicit_token:
                merged["token"] = explicit_token
            elif job_changed:
                watch_candidates = self._candidate_local_paths(
                    new_watch, site_id=str(merged.get("site_id") or "")
                )
                merged["token"] = discover_job_token(
                    new_job_id,
                    watch_paths=watch_candidates,
                    executor_job_path=str(merged.get("executor_job_path") or ""),
                    ignore_token=str(prev.get("token") or ""),
                )
            elif "token" in new_meta and new_meta.get("token") == "":
                merged["token"] = ""
            if old_job_id and old_job_id != new_job_id:
                self._jobs.pop(old_job_id, None)
            self._jobs[new_job_id] = merged
        return dict(merged)

    def _candidate_local_paths(self, raw_path: str, *, site_id: str = "") -> list[Path]:
        cleaned = str(raw_path or "").strip()
        if not cleaned:
            return []
        candidates: list[Path] = []
        seen: set[str] = set()

        def _add(p: Path) -> None:
            key = str(p)
            if key not in seen:
                seen.add(key)
                candidates.append(p)

        if site_id and site_id in self._site_mappers:
            _add(self._site_mappers[site_id].to_local(cleaned, strict=False))
        for sid, mapper in self._site_mappers.items():
            if sid != site_id:
                _add(mapper.to_local(cleaned, strict=False))
        _add(self.mount_map.to_local(cleaned, strict=False))
        _add(Path(cleaned))
        return candidates

    def _resolve_watch_context(
        self, task: Any, job_id: str, spool: str
    ) -> tuple[str, str, str, str]:
        with self._lock:
            rec = self._jobs.get(job_id)
        if rec is not None:
            return (
                str(rec.get("watch_path") or ""),
                str(rec.get("token") or ""),
                str(rec.get("out_dir") or ""),
                str(rec.get("site_id") or ""),
            )
        task_id = str(getattr(task, "id", "") or "").strip()
        if task_id:
            saved = _read_json_safe(self.workspace / "tasks" / task_id / "async_job.json")
            meta = saved.get("meta") if isinstance(saved, Mapping) else None
            if isinstance(meta, Mapping) and str(meta.get("job_id") or "").strip() == job_id:
                wp = str(meta.get("watch_path") or "").strip()
                if not wp:
                    meta_spool = str(meta.get("spool") or spool or "").strip()
                    if meta_spool:
                        sp = Path(meta_spool)
                        wp = (
                            str(sp)
                            if sp.suffix in (".rc", ".json")
                            else str(sp / "done" / f"{job_id}.rc")
                        )
                return (
                    wp,
                    str(meta.get("token") or ""),
                    str(meta.get("out_dir") or meta.get("local_out_dir") or ""),
                    str(meta.get("site_id") or getattr(task, "waiting_site_id", "") or ""),
                )
        task_watch = str(getattr(task, "waiting_watch_path", "") or "").strip()
        task_site = str(getattr(task, "waiting_site_id", "") or "").strip()
        if task_watch:
            return task_watch, "", "", task_site
        cleaned = str(spool or "").strip()
        if cleaned and job_id:
            sp = Path(cleaned)
            return (
                (str(sp) if sp.suffix in (".rc", ".json") else str(sp / "done" / f"{job_id}.rc")),
                "",
                "",
                task_site,
            )
        return "", "", "", task_site

    def probe_job_progress(self, task: Any, job_id: str, spool: str = "") -> dict[str, Any]:
        """Pure-local, cluster-agnostic 0-token progress probe for stall/queue-starvation checks."""
        watch_path, _token, out_dir, site_id = self._resolve_watch_context(task, job_id, spool)
        slurm_job_id = ""
        request_path = ""
        executor_job_path = ""
        with self._lock:
            rec = dict(self._jobs.get(job_id) or {})
        if not rec:
            task_id = str(getattr(task, "id", "") or "").strip()
            if task_id:
                saved = _read_json_safe(self.workspace / "tasks" / task_id / "async_job.json")
                meta = saved.get("meta") if isinstance(saved, Mapping) else None
                if isinstance(meta, Mapping) and str(meta.get("job_id") or "").strip() == job_id:
                    rec = dict(meta)
        slurm_job_id = str(rec.get("slurm_job_id") or "").strip()
        request_path = str(rec.get("request_path") or "").strip()
        executor_job_path = str(rec.get("executor_job_path") or "").strip()

        state = "unknown"
        latest_activity: float | None = None
        log_path = ""

        def _bump_mtime(p: Path) -> None:
            nonlocal latest_activity
            try:
                mt = p.stat().st_mtime
            except OSError:
                return
            if latest_activity is None or mt > latest_activity:
                latest_activity = mt

        for cand in self._candidate_local_paths(watch_path, site_id=site_id):
            if cand.parent.name != "done":
                continue
            spool_root = cand.parent.parent
            running_json = spool_root / "running" / f"{job_id}.json"
            running_sh = spool_root / "running" / f"{job_id}.sh"
            pending_sh = spool_root / "pending" / f"{job_id}.sh"
            try:
                if running_json.is_file() or running_sh.is_file():
                    state = "running"
                    if running_json.is_file():
                        _bump_mtime(running_json)
                    elif running_sh.is_file():
                        _bump_mtime(running_sh)
                elif pending_sh.is_file() and state == "unknown":
                    state = "pending"
            except OSError:
                pass
            logs_dir = spool_root / "logs"
            try:
                if logs_dir.is_dir():
                    primary_log = logs_dir / f"{job_id}.log"
                    if primary_log.is_file():
                        if not log_path:
                            log_path = str(primary_log)
                        _bump_mtime(primary_log)
                    for entry in logs_dir.glob(f"{job_id}.*"):
                        if entry.is_file() and entry.suffix in (".log", ".out", ".err", ".jsonl"):
                            if not log_path:
                                log_path = str(entry)
                            _bump_mtime(entry)
            except OSError:
                pass
            if state != "unknown" or log_path:
                break

        if out_dir:
            for out_cand in self._candidate_local_paths(out_dir, site_id=site_id):
                try:
                    if not out_cand.is_dir():
                        continue
                    for child in out_cand.iterdir():
                        if child.name in (RUN_REQUEST_FILENAME, EXECUTOR_JOB_FILENAME):
                            continue
                        if child.is_file():
                            _bump_mtime(child)
                        elif child.is_dir():
                            _bump_mtime(child)
                            try:
                                for grand in child.iterdir():
                                    if grand.is_file():
                                        _bump_mtime(grand)
                            except OSError:
                                pass
                    break
                except OSError:
                    continue

        now_epoch = time.time()
        idle_for_s = max(0.0, now_epoch - latest_activity) if latest_activity is not None else None
        return {
            "state": state,
            "latest_activity_epoch": latest_activity,
            "idle_for_s": idle_for_s,
            "watch_path": watch_path,
            "out_dir": out_dir,
            "site_id": site_id,
            "slurm_job_id": slurm_job_id,
            "request_path": request_path,
            "executor_job_path": executor_job_path,
            "log_path": log_path,
        }

    def poll_job(self, task: Any, job_id: str, spool: str = "") -> ExecutorPollResult:
        """Pure local 0-token completion poll for ``job_id`` across all configured site mounts."""
        watch_path, token, out_dir, site_id = self._resolve_watch_context(task, job_id, spool)
        if not watch_path:
            return ExecutorPollResult(
                done=False,
                rc=None,
                reason="missing_watch_path",
                detail=f"no watch_path for {job_id!r}",
                out_dir=out_dir,
            )
        candidates = self._candidate_local_paths(watch_path, site_id=site_id)
        last_res: ExecutorPollResult | None = None
        for cand in candidates:
            res = poll_watch_path(cand, token=token, out_dir=out_dir)
            if res.done:
                return res
            if last_res is None:
                last_res = res
        return last_res or ExecutorPollResult(
            done=False, rc=None, reason="pending", detail="", watch_path=watch_path, out_dir=out_dir
        )

    def _collect_run(
        self, meta: Mapping[str, Any], *, rc: int | None = None, default_phase: str = ""
    ) -> dict[str, Any]:
        job_id = str(meta.get("job_id") or "").strip()
        site_id = str(meta.get("site_id") or "").strip()
        out_raw = str(meta.get("out_dir") or meta.get("local_out_dir") or "").strip()
        remote_out_raw = str(meta.get("remote_out_dir") or "").strip()
        local_out = Path(out_raw) if out_raw else Path(".")
        for cand in self._candidate_local_paths(out_raw, site_id=site_id):
            try:
                if cand.is_dir():
                    local_out = cand
                    break
            except OSError:
                continue

        def _sync_remote_out() -> None:
            if not remote_out_raw:
                return
            for remote_cand in self._candidate_local_paths(remote_out_raw, site_id=site_id):
                try:
                    if remote_cand.is_dir() and remote_cand.resolve() != local_out.resolve():
                        shutil.copytree(remote_cand, local_out, dirs_exist_ok=True)
                        break
                except OSError:
                    continue

        _sync_remote_out()
        watch_raw = str(meta.get("watch_path") or "").strip()
        if not watch_raw and job_id and meta.get("spool"):
            watch_raw = str(Path(str(meta["spool"])) / "done" / f"{job_id}.rc")
        watch_candidates = self._candidate_local_paths(watch_raw, site_id=site_id)
        local_watch = watch_candidates[0] if watch_candidates else Path("")
        done_record: dict[str, Any] = {}
        if rc is None:
            polled: ExecutorPollResult | None = None
            for cand in watch_candidates:
                res = poll_watch_path(
                    cand, token=str(meta.get("token") or ""), out_dir=str(local_out)
                )
                if res.done:
                    polled = res
                    local_watch = cand
                    break
                if polled is None:
                    polled = res
            polled = polled or ExecutorPollResult(
                done=False, rc=None, reason="pending", detail="", out_dir=str(local_out)
            )
            done, eff_rc, detail = (
                polled.done,
                (124 if polled.rc is None else int(polled.rc)),
                polled.detail,
            )
        else:
            done, eff_rc, detail = True, int(rc), f"job {job_id!r} completed with rc={int(rc)}"

        if watch_candidates:
            for cand in (local_watch, *watch_candidates):
                if not str(cand):
                    continue
                sidecar = cand if cand.suffix.lower() == ".json" else cand.with_suffix(".json")
                loaded_done = _read_json_safe(sidecar)
                if isinstance(loaded_done, Mapping) and loaded_done:
                    done_record = dict(loaded_done)
                    local_watch = cand
                    break
            rec_detail = str(done_record.get("detail") or "").strip()
            if rec_detail and rec_detail not in detail:
                detail = f"{detail}: {rec_detail}" if detail else rec_detail

        raw_spec = meta.get("run_spec")
        run_spec: RunSpec | None = (
            raw_spec
            if isinstance(raw_spec, RunSpec)
            else (RunSpec.from_dict(raw_spec) if isinstance(raw_spec, Mapping) else None)
        )
        loaded_request: RunRequest | None = None
        req_p = Path(
            str(meta.get("request_path") or "").strip() or (local_out / RUN_REQUEST_FILENAME)
        )
        if req_p.is_file():
            try:
                loaded_request = RunRequest.read_json(req_p)
            except (OSError, ValueError, KeyError):
                loaded_request = None
        if run_spec is None and loaded_request is not None:
            run_spec = loaded_request.run_spec

        recipe_id_for_baseline = (
            run_spec.exec_recipe_id
            if run_spec is not None
            else str(meta.get("exec_recipe_id") or "")
        )
        with self._lock:
            per_recipe_baseline = self._baseline_recipe_by_id.get(recipe_id_for_baseline, "")
        eff_baseline_recipe_sha1 = str(
            meta.get("baseline_recipe_sha1")
            or self.baseline_recipe_sha1
            or per_recipe_baseline
            or ""
        )
        expected_baseline_sha = str(
            meta.get("baseline_commit_sha")
            or (loaded_request.baseline_commit_sha if loaded_request is not None else "")
            or ""
        ).strip()
        phase = (
            str(
                meta.get("phase")
                or (loaded_request.phase if loaded_request is not None else "")
                or default_phase
            )
            .strip()
            .lower()
        )
        is_paired_ab = (
            phase == "ab_sanity"
            or bool(expected_baseline_sha)
            or bool(meta.get("paired_ab_rounds"))
            or (loaded_request is not None and loaded_request.paired_ab_rounds > 0)
        )
        exclude_paths = [local_watch, local_watch.with_suffix(".json")] if watch_raw else ()

        def _inspect_once() -> dict[str, Any]:
            return inspect_collected_outputs(
                local_out,
                run_spec=run_spec,
                baseline_recipe_sha1=eff_baseline_recipe_sha1,
                expected_baseline_commit_sha=expected_baseline_sha,
                exclude_paths=exclude_paths,
                watch_path=local_watch if watch_raw else None,
            )

        def _missing_expected_outputs(insp: Mapping[str, Any]) -> str:
            if is_paired_ab or insp["control_output_paths"]:
                if not insp["candidate_output_paths"]:
                    return "paired A/B run exited rc=0 without candidate benchmark outputs"
                if is_paired_ab and not insp["control_output_paths"]:
                    return "paired A/B run exited rc=0 without control benchmark outputs"
            elif phase in ("bench", "ab_sanity", "sweep", "milestone"):
                if not insp["raw_result_paths"]:
                    return f"{phase} run exited rc=0 without benchmark output files"
            return ""

        def _needs_settle(insp: Mapping[str, Any]) -> bool:
            if not (done and eff_rc == 0):
                return False
            if _missing_expected_outputs(insp):
                return True
            if run_spec is not None and insp["provenance"] is None:
                return True
            if phase == "profile" and not insp["raw_result_paths"]:
                has_non_control = any(
                    Path(rel).name.lower() not in _CONTROL_ARTIFACT_NAMES
                    for rel in insp["artifacts"]
                )
                if not has_non_control:
                    return True
            return False

        inspected = _inspect_once()
        if _needs_settle(inspected) and self.output_settle_timeout_s > 0.0:
            deadline = time.monotonic() + self.output_settle_timeout_s
            step_s = self.output_settle_poll_s
            while _needs_settle(inspected) and time.monotonic() < deadline:
                sleep_for = min(step_s, max(0.0, deadline - time.monotonic()))
                if sleep_for > 0.0:
                    time.sleep(sleep_for)
                step_s = min(step_s * 1.5, 5.0)
                _sync_remote_out()
                inspected = _inspect_once()

        artifacts = dict(inspected["artifacts"])
        artifacts.setdefault("job_id", job_id)
        artifacts.setdefault("out_dir", str(local_out))
        if watch_raw:
            artifacts.setdefault("watch_path", watch_raw)

        stderr_tail = str(done_record.get("stderr_tail") or "").strip()
        rec_log_path = str(done_record.get("log_path") or "").strip()
        if rec_log_path:
            artifacts.setdefault("log_path", rec_log_path)
        if eff_rc != 0 and not stderr_tail:
            for log_name in ("stderr.log", "job.log", f"{job_id}.log"):
                cand = local_out / log_name
                if cand.is_file():
                    try:
                        stderr_tail = cand.read_text(encoding="utf-8", errors="replace")[
                            -1600:
                        ].strip()
                    except OSError:
                        pass
                    if stderr_tail:
                        artifacts.setdefault("log_path", str(cand))
                        break

        crashed_empty = (
            eff_rc != 0 and not inspected["provenance"] and not inspected["raw_result_paths"]
        )
        provenance_ok: bool | None = None if crashed_empty else bool(inspected["provenance_ok"])
        violations = [] if crashed_empty else list(inspected["violations"])
        if violations:
            detail = (
                f"{detail}; TCB violations: {'; '.join(violations)}"
                if detail
                else "; ".join(violations)
            )
        missing_output_reason = (
            _missing_expected_outputs(inspected) if (done and eff_rc == 0) else ""
        )
        if missing_output_reason:
            detail = f"{detail}; {missing_output_reason}" if detail else missing_output_reason

        result: dict[str, Any] = {
            "ok": done and eff_rc == 0 and provenance_ok is True and not missing_output_reason,
            "rc": eff_rc,
            "provenance_ok": provenance_ok,
            "recipe_drifted": bool(inspected["recipe_drifted"]),
            "tcb_verification": inspected["tcb_verification"],
            "raw_result_paths": inspected["raw_result_paths"],
            "logits_result_path": inspected["logits_result_path"],
            "l2_accuracy_path": inspected["l2_accuracy_path"],
            "l2_extra_summary_path": inspected["l2_extra_summary_path"],
            "runtime_coverage_path": inspected["runtime_coverage_path"],
            "artifacts": artifacts,
            "detail": detail,
            "job_id": job_id,
        }
        if inspected["control_output_paths"]:
            result["control_output_paths"] = inspected["control_output_paths"]
        if inspected["candidate_output_paths"]:
            result["candidate_output_paths"] = inspected["candidate_output_paths"]
        if stderr_tail:
            result["stderr_tail"] = stderr_tail
        if "log_path" in artifacts:
            result["log_path"] = artifacts["log_path"]
        for key in (
            "site_id",
            "slurm_job_id",
            "exec_recipe_id",
            "exec_recipe_sha1",
            "point_id",
            "topology",
            "regime",
            "deployment",
        ):
            if meta.get(key) is not None and str(meta.get(key)).strip():
                result[key] = str(meta[key]).strip()
        if (conc := _positive_int(meta.get("concurrency"))) is not None:
            result["concurrency"] = conc
        if (
            gpus := _positive_int(meta.get("total_gpus")) or _positive_int(meta.get("gpus"))
        ) is not None:
            result["gpus"] = result["total_gpus"] = gpus
        with self._lock:
            self._jobs.pop(job_id, None)
        return result

    def collect_bench_candidate(
        self, meta: Mapping[str, Any], *, rc: int | None = None
    ) -> dict[str, Any]:
        """Verify provenance and inspect collected outputs for a candidate benchmark."""
        return self._collect_run(meta, rc=rc, default_phase="bench")

    def collect_sweep_plan(
        self, meta: Mapping[str, Any], *, rc: int | None = None
    ) -> dict[str, Any]:
        """Verify provenance and inspect collected outputs for a frontier sweep plan."""
        return self._collect_run(meta, rc=rc, default_phase="sweep")

    def collect_profile_capture(
        self, meta: Mapping[str, Any], *, rc: int | None = None
    ) -> dict[str, Any]:
        """Verify provenance and inspect collected outputs for a profile capture."""
        return self._collect_run(meta, rc=rc, default_phase="profile")

    def collect_milestone_reconcile(
        self, meta: Mapping[str, Any], *, rc: int | None = None
    ) -> dict[str, Any]:
        """Verify provenance and inspect collected outputs for an L2 milestone reconcile."""
        return self._collect_run(meta, rc=rc, default_phase="milestone")


__all__ = [
    "BASELINE_CONFIG_FILENAME",
    "CANONICAL_CONFIG_FILENAME",
    "CONTROL_PROVENANCE_FILENAME",
    "DEFAULT_EXEC_RECIPE_ID",
    "DEFAULT_WATCH_POLL_INTERVAL_S",
    "DISAGG_SPEC_FILENAME",
    "ENV_MOUNT_MAP",
    "EXECUTOR_JOB_FILENAME",
    "RUN_REQUEST_FILENAME",
    "VALID_RUN_PHASES",
    "AgentDrivenExecutor",
    "ExecutorDispatchError",
    "ExecutorJobHandle",
    "ExecutorPollResult",
    "InvalidRunRequestError",
    "MountPathMapper",
    "RunRequest",
    "discover_job_token",
    "inspect_collected_outputs",
    "poll_watch_path",
]
