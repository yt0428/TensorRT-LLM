# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lazy thin adapter bridging ``perf_optimize_v2`` onto ``trtllm_modeling_v2`` ``session_spool``.

This module keeps top-level imports strictly free of ``trtllm_modeling_v2`` and external agent
SDKs so pure-CPU preflight and unit tests avoid the 39-module package import fan-out. Compute
helpers (``sessions``, ``scheduler``, ``spoolctl``, ``provenance``, ``steps``) are imported
lazily inside functions while preserving the ``MV2FLOW_*`` wire protocol verbatim.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import os
import shlex
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from ..run.orchestrator import JobPollResult
from ..spec.site_schema import normalize_autotuner_cache_path

#: Pool-role mapping from perf_optimize_v2 (``bench``/``dev``/``any``) to modeling_v2 ``sessions``.
POOL_TO_SPOOL_ROLE: dict[str, str] = {
    "bench": "gates",
    "dev": "work",
    "any": "any",
    "gates": "gates",
    "work": "work",
}

#: Reverse role mapping from modeling_v2 ``sessions`` back to perf_optimize_v2 pool semantics.
SPOOL_TO_POOL_ROLE: dict[str, str] = {
    "gates": "bench",
    "work": "dev",
    "any": "any",
}

#: Persistent cross-job cache keys mapped to TensorRT-LLM / kernel runtime env vars.
CACHE_ENV_MAPPING: dict[str, str] = {
    "autotuner_cache_dir": "TLLM_AUTOTUNER_CACHE_PATH",
    "triton_cache_dir": "TRITON_CACHE_DIR",
    "flashinfer_cache_dir": "FLASHINFER_WORKSPACE_DIR",
}

#: Default watcher heartbeat staleness threshold (matches ``scheduler.WATCHER_STALE_S``).
DEFAULT_WATCHER_STALE_S: float = 180.0

#: Verdict reasons indicating session loss rather than job failure.
SESSION_LOSS_REASONS: frozenset[str] = frozenset(
    {"orphaned", "node_lost", "orphaned_running_lease_lost"}
)

#: Subdirectory staged inside each spool holding the stdlib-only scheduler runtime.
COMPUTE_RUNTIME_DIRNAME: str = "_compute"

#: Standard spool subdirectories pre-created when staging or installing a spool.
SPOOL_STANDARD_SUBDIRS: tuple[str, ...] = (
    "pending",
    "running",
    "done",
    "cancel",
    "logs",
    "watchers",
    "gangs",
    "history",
    "lease-logs",
    "_stage",
    "_compute",
)

#: Environment variable controlling container-side defense-in-depth idle self-exit.
ENV_IDLE_EXIT_S: str = "PERFOPT_IDLE_EXIT_S"
DEFAULT_IDLE_EXIT_MULTINODE_S: float = 420.0
DEFAULT_IDLE_EXIT_SINGLENODE_S: float = 720.0

#: Environment variable enabling elastic multi-lease pool handover semantics (default ``1``).
ENV_ELASTIC_POOL: str = "PERFOPT_ELASTIC_POOL"

#: Environment variable enabling cold-spool ``spoolctl launch`` queuing for auto-lease pools.
ENV_ALLOW_COLD_SPOOL: str = "PERFOPT_ALLOW_COLD_SPOOL"

#: Environment variable disabling idle in-place ``os.execv`` scheduler hot-reload.
ENV_DISABLE_SELF_RELOAD: str = "PERFOPT_DISABLE_SELF_RELOAD"

#: Environment variable opting back into running smaller multi-node gangs on larger leases.
ENV_ALLOW_UNDERSIZED_GANG: str = "PERFOPT_ALLOW_UNDERSIZED_GANG"

_COMPUTE_RUNTIME_FILES: tuple[tuple[str, int], ...] = (
    ("provenance.py", 0o644),
    ("rebuild.py", 0o755),
    ("steps.py", 0o644),
)

_PERFOPT_SCHEDULER_WRAPPER = r'''#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Self-contained perf_optimize_v2 spool scheduler wrapper over ``_base_scheduler``.

Adds seven multi-lease pool guards on top of the stdlib compute scheduler:
1. Elastic multi-lease handover guard (``PERFOPT_ELASTIC_POOL``, default ``1``): disables
   peer-triggered ``handover.successor`` preemption/self-exit when parallel leases share one
   spool, only setting ``handover={"since": ...}`` (without ``successor``) once this lease is
   within ``handover_lead_s`` of ``ends_at`` so short jobs can still finish. Set
   ``PERFOPT_ELASTIC_POOL=0`` to use single-lease successor handover.
2. Per-lease gang isolation and exact-size matching (under ``PERFOPT_ELASTIC_POOL=1``):
   scopes ``gangs/`` mutual exclusion and simultaneous-formation tie-breaking to the
   watcher's own ``slurm_job`` (plus member/live-watcher fallback), skips gangs already
   claimed by another live lease, and requires exact multi-node gang sizing
   (``spec.nodes == lease_nodes``) unless ``PERFOPT_ALLOW_UNDERSIZED_GANG=1`` so a larger
   lease never runs a smaller gang with idle nodes that trigger cluster idle-node kills.
3. Multi-node 1N admission guard: rejects sub-node GPU jobs (``req_gpus < gpus_per_node``)
   on multi-node leases (``lease_nodes >= 2``); when a multi-node lease already has partial
   running nodes (``0 < running_nodes < lease_nodes``), immediately admits full-node 1N jobs
   to fill remaining idle nodes; when completely idle (``running_nodes == 0``), yields
   full-node 1N jobs to idle 1N leases for one poll cycle, reserves for exact-matching
   pending gang work, and enforces 100% full-node occupancy (``eligible_pending_1n_jobs >=
   lease_nodes``).
4. Container-side idle self-exit guard (``PERFOPT_IDLE_EXIT_S``, default 420s for
   multi-node leases / 720s for single-node leases): when all watchers of a Slurm
   lease remain 100% idle with an empty pending queue, the coordinator writes
   ``lease.stop.<SLURM_JOB_ID>`` and all idle watchers exit cleanly.
5. Idle in-place hot-reload (``PERFOPT_DISABLE_SELF_RELOAD=1`` to disable): computes a
   startup SHA-256 fingerprint over ``scheduler.py`` and sibling ``_base_scheduler.py``;
   after each ``tick()`` in ``serve()``, when idle (``not self.jobs`` and
   ``not self._reserved_for``) and updated disk files pass Python syntax validation,
   re-executes in place via ``os.execv(sys.executable, [sys.executable, *sys.argv])``.
6. Per-lease orphan recovery isolation (under ``PERFOPT_ELASTIC_POOL=1``): scopes
   ``_recover_orphans()`` strictly to the watcher's own ``slurm_job`` (skipping other leases'
   running jobs and missing metadata), protects jobs with fresh logs (``< 600s``) or
   unreadable/fresh owner watcher snapshots (``max(alive_epoch, file_mtime)`` within
   ``WATCHER_STALE_S``), and delegates to ``_base_scheduler`` only when
   ``PERFOPT_ELASTIC_POOL=0``.
7. Duplicate-job admission guard: refuses to admit or launch any 1N or multi-node gang job
   whose name (or ``<name>.node*`` gang member) is already running on a live watcher.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import signal
import sys
import time
from pathlib import Path
from typing import Any, Mapping

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import _base_scheduler  # noqa: E402
from _base_scheduler import *  # noqa: E402, F403
from _base_scheduler import (  # noqa: E402
    FULL_FILESYSTEM_ERRNOS,
    GANG_GO,
    GANG_READY,
    GANG_RECORD,
    HANDOVER_MARGIN_S,
    POLL_S,
    WATCHER_STALE_S,
    Hold,
    JobSpec,
    config_from_args,
    parse_duration,
    read_json,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)

ENV_IDLE_EXIT_S = "PERFOPT_IDLE_EXIT_S"
ENV_ELASTIC_POOL = "PERFOPT_ELASTIC_POOL"
ENV_DISABLE_SELF_RELOAD = "PERFOPT_DISABLE_SELF_RELOAD"
ENV_ALLOW_UNDERSIZED_GANG = "PERFOPT_ALLOW_UNDERSIZED_GANG"
DEFAULT_IDLE_EXIT_MULTINODE_S = 420.0
DEFAULT_IDLE_EXIT_SINGLENODE_S = 720.0
ORPHAN_LIVE_LOG_S = 600.0
_IDLE_EXIT_DISABLE_TOKENS = frozenset({"0", "0s", "off", "false", "no", "none", "disabled"})
_ELASTIC_POOL_DISABLE_TOKENS = frozenset({"0", "off", "false", "no", "none", "disabled"})
_SELF_RELOAD_DISABLE_TOKENS = frozenset({"1", "true", "yes", "on", "y"})
_ALLOW_UNDERSIZED_GANG_TRUE_TOKENS = frozenset({"1", "true", "yes", "on", "y"})


def _normalize_slurm_job(value: object) -> str:
    text = str(value or "").strip()
    return "" if text in ("", "unknown") else text


def _running_entry_matches_job(running_name: str, job_name: str) -> bool:
    if not running_name or not job_name:
        return False
    if running_name == job_name:
        return True
    gang_prefix = f"{job_name}.node"
    return running_name.startswith(gang_prefix) and running_name[len(gang_prefix) :].isdigit()


def _has_deferred_stage_artifact(tree_path: Path) -> bool:
    """Return True when ``tree_path`` has a sibling deferred stage archive awaiting compute unpack."""
    parent = tree_path.parent
    name = tree_path.name
    if not name or not parent.is_dir():
        return False
    return (
        (parent / f"delta-{name}.json").is_file()
        or (parent / f"src-{name}.manifest.json").is_file()
        or (parent / f"src-{name}.tar.gz").is_file()
    )


def _scheduler_code_paths(self_path: Path | None = None) -> tuple[Path, Path]:
    wrapper_path = Path(__file__).resolve() if self_path is None else Path(self_path).resolve()
    return wrapper_path, wrapper_path.parent / "_base_scheduler.py"


def _compute_scheduler_code_sha(self_path: Path | None = None) -> str:
    hasher = hashlib.sha256()
    for path in _scheduler_code_paths(self_path):
        try:
            data = path.read_bytes()
        except OSError:
            return ""
        hasher.update(path.name.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(len(data)).encode("ascii"))
        hasher.update(b"\x00")
        hasher.update(data)
    return hasher.hexdigest()


def _inspect_disk_code_for_reload(
    self_path: Path | None = None,
) -> tuple[str, bool, str]:
    hasher = hashlib.sha256()
    blobs: list[tuple[Path, bytes]] = []
    for path in _scheduler_code_paths(self_path):
        try:
            data = path.read_bytes()
        except OSError as exc:
            return "", False, f"unable to read {path.name}: {exc}"
        hasher.update(path.name.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(len(data)).encode("ascii"))
        hasher.update(b"\x00")
        hasher.update(data)
        blobs.append((path, data))
    current_sha = hasher.hexdigest()
    if not _STARTUP_CODE_SHA or current_sha == _STARTUP_CODE_SHA:
        return current_sha, True, ""
    for path, data in blobs:
        if not data.strip():
            return current_sha, False, f"{path.name} is empty"
        try:
            source = data.decode("utf-8")
            compile(source, str(path), "exec")
        except (UnicodeDecodeError, SyntaxError, ValueError) as exc:
            return current_sha, False, f"{path.name}: {exc}"
    return current_sha, True, ""


_STARTUP_CODE_SHA: str = _compute_scheduler_code_sha()


def __getattr__(name: str) -> Any:
    return getattr(_base_scheduler, name)


class PerfOptScheduler(_base_scheduler.Scheduler):
    """Spool scheduler with elastic pool handover, multi-node 1N guard, and idle self-exit."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._current_pending: list[JobSpec] = []
        self._live_watchers_cache: list[dict[str, Any]] = []
        self._yielded_1n: set[str] = set()
        self._yielded_gang: set[str] = set()
        self._all_idle_since: float | None = None
        self._should_idle_exit: bool = False
        self._idle_exit_reason: str = ""
        self._last_invalid_code_sha: str = ""

    def _classify(self, spec: JobSpec) -> JobSpec:
        classified = super()._classify(spec)
        if classified.tree and not Path(classified.tree).is_dir():
            tree_path = Path(classified.tree)
            if _has_deferred_stage_artifact(tree_path):
                missing_msg = f"tree {classified.tree} is not a directory this watcher can see"
                classified.errors = [err for err in classified.errors if err != missing_msg]
        return classified

    def _launch(
        self,
        spec: JobSpec,
        running: Path,
        devices: tuple[str, ...],
        now: float,
        *,
        gang: dict[str, Any] | None = None,
    ) -> None:
        if not (
            spec.tree
            and not Path(spec.tree).is_dir()
            and _has_deferred_stage_artifact(Path(spec.tree))
        ):
            super()._launch(spec, running, devices, now, gang=gang)
            return

        log_path = self.paths.log(spec.name)
        env = self._job_environment(spec, devices)
        if gang is not None:
            env.update(
                {
                    "MV2FLOW_JOB_NODES": str(gang["nodes"]),
                    "MV2FLOW_JOB_NODE_RANK": str(gang["rank"]),
                    "MV2FLOW_JOB_HOSTS": ",".join(gang["hosts"]),
                    "MV2FLOW_JOB_MASTER": gang["hosts"][0],
                }
            )
        header = (
            f"=== start {utc_iso(now)} on {self.host} job={spec.name} "
            f"gpus={spec.describe_gpus()} devices={','.join(devices) or '-'} "
            f"wall={int(spec.wall_s or 0)}s watcher={self.watcher_id} ===\n"
        )
        if gang is not None:
            header += (
                f"=== node {gang['rank']} of {gang['nodes']} of {gang['name']}: "
                f"{','.join(gang['hosts'])} ===\n"
            )
        if spec.tree:
            header += (
                f"=== tree {spec.tree} (deferred compute-node unpack; "
                "working directory and first PYTHONPATH entry) ===\n"
            )
        parent_dir = Path(spec.tree).parent
        launch_cwd = str(parent_dir) if parent_dir.is_dir() else None
        try:
            with log_path.open("w", encoding="utf-8") as log:
                log.write(header + "\n")
            log_handle = log_path.open("ab")
            try:
                proc = _base_scheduler.subprocess.Popen(
                    ["bash", str(running)],
                    stdin=_base_scheduler.subprocess.DEVNULL,
                    stdout=log_handle,
                    stderr=_base_scheduler.subprocess.STDOUT,
                    cwd=launch_cwd,
                    env=env,
                    start_new_session=True,
                    preexec_fn=_base_scheduler._disable_core_dumps,
                )
            finally:
                log_handle.close()
        except OSError as exc:
            self._finalize_unstarted(
                spec, _base_scheduler.RC_LAUNCH_FAILED, "launch_failed", str(exc)
            )
            return
        job = _base_scheduler.RunningJob(
            spec=spec, proc=proc, devices=devices, started=now, log_path=log_path, gang=gang
        )
        job.log_size = len(header.encode("utf-8")) + 1
        job.last_progress = now
        self.jobs[spec.name] = job
        if gang is not None and gang["rank"] > 0:
            return
        _base_scheduler.write_json_atomic(
            self.paths.running / f"{spec.name}.json",
            {
                "name": spec.name,
                "watcher": self.watcher_id,
                "host": self.host,
                "pid": proc.pid,
                "devices": list(devices),
                "gpus": spec.describe_gpus(),
                "started": utc_iso(now),
                "started_epoch": now,
                "wall_s": job.wall_s,
                "owner": spec.owner,
                "token": spec.token,
                "slurm_job": self.slurm_job,
                "restart": self.restart,
                "session": self.config.session,
            },
        )

    def _env_lease_nodes(self) -> int:
        for key in ("SLURM_JOB_NUM_NODES", "SLURM_NNODES"):
            raw = str(self.environ.get(key) or "").strip()
            if raw.isdigit() and int(raw) >= 1:
                return int(raw)
        return 1

    def _scan_live_watchers(self, now: float) -> list[dict[str, Any]] | None:
        try:
            if not self.paths.watchers.is_dir():
                return []
            paths = sorted(self.paths.watchers.glob("*.json"))
        except OSError:
            return None
        out: list[dict[str, Any]] = []
        for path in paths:
            if path.name.startswith("."):
                continue
            record = read_json(path)
            if not isinstance(record, dict):
                continue
            raw_alive = record.get("alive_epoch")
            if raw_alive is None or isinstance(raw_alive, bool):
                continue
            try:
                alive_epoch = float(raw_alive)
            except (TypeError, ValueError):
                continue
            if math.isfinite(alive_epoch) and (now - alive_epoch) <= WATCHER_STALE_S:
                out.append(record)
        return out

    def _live_watchers_with_self(self, now: float) -> list[dict[str, Any]]:
        scanned = self._scan_live_watchers(now)
        records = [
            w for w in (scanned or []) if str(w.get("watcher") or "") != self.watcher_id
        ]
        records.append(self.snapshot(now))
        return records

    def _owner_watcher_alive(self, owner: str, now: float) -> bool:
        if not owner or "/" in owner or "\\" in owner or owner in (".", ".."):
            return False
        wpath = self.paths.watchers / f"{owner}.json"
        try:
            wstat = wpath.stat()
        except FileNotFoundError:
            return False
        except OSError:
            return True
        try:
            loaded = json.loads(wpath.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return True
        if not isinstance(loaded, dict):
            return True
        timestamps: list[float] = []
        raw_mtime = float(wstat.st_mtime)
        if math.isfinite(raw_mtime):
            timestamps.append(raw_mtime)
        raw_alive = loaded.get("alive_epoch")
        if raw_alive is not None and not isinstance(raw_alive, bool):
            try:
                alive_epoch = float(raw_alive)
            except (TypeError, ValueError):
                alive_epoch = float("nan")
            if math.isfinite(alive_epoch):
                timestamps.append(alive_epoch)
        if not timestamps:
            return True
        return (now - max(timestamps)) <= WATCHER_STALE_S

    def _has_live_log(self, name: str, now: float) -> bool:
        log_paths: list[Path] = [self.paths.log(name)]
        node_prefix = f"{name}.node"
        try:
            if self.paths.logs.is_dir():
                for candidate in sorted(self.paths.logs.glob(f"{node_prefix}*.log")):
                    suffix = candidate.name[len(node_prefix) : -len(".log")]
                    if suffix.isdigit():
                        log_paths.append(candidate)
        except OSError:
            return True
        for log_path in log_paths:
            try:
                lstat = log_path.stat()
            except FileNotFoundError:
                continue
            except OSError:
                return True
            log_mtime = float(lstat.st_mtime)
            if math.isfinite(log_mtime) and (now - log_mtime) < ORPHAN_LIVE_LOG_S:
                return True
        return False

    def _find_live_watcher_running_job(
        self,
        job_name: str,
        now: float,
        *,
        live_watchers: list[dict[str, Any]] | None = None,
    ) -> str | None:
        for local_name, local_job in self.jobs.items():
            if _running_entry_matches_job(local_name, job_name):
                return self.watcher_id
            if local_job.gang and str(local_job.gang.get("name") or "") == job_name:
                return self.watcher_id
        watchers = (
            self._live_watchers_with_self(now) if live_watchers is None else live_watchers
        )
        for watcher in watchers:
            wid = str(watcher.get("watcher") or "").strip()
            raw_running = watcher.get("running")
            if not isinstance(raw_running, list):
                continue
            for item in raw_running:
                if isinstance(item, Mapping):
                    rname = str(item.get("name") or item.get("job_id") or "").strip()
                elif isinstance(item, str):
                    rname = item.strip()
                else:
                    rname = ""
                if rname and _running_entry_matches_job(rname, job_name):
                    return wid or "unknown"
        return None

    def _running_on_live_watcher_hold(
        self,
        spec: JobSpec,
        now: float,
        *,
        live_watchers: list[dict[str, Any]] | None = None,
    ) -> Hold | None:
        owner_wid = self._find_live_watcher_running_job(
            spec.name,
            now,
            live_watchers=live_watchers,
        )
        if owner_wid is None:
            return None
        if owner_wid == self.watcher_id:
            return Hold(f"job {spec.name} is already running on live watcher {owner_wid}")
        return Hold(f"job {spec.name} is already running on another live watcher ({owner_wid})")

    def _recover_orphans(self, now: float, table: Mapping[int, Any]) -> None:
        if not self._is_elastic_pool_enabled():
            super()._recover_orphans(now, table)
            return

        scanned_watchers = self._scan_live_watchers(now)
        if scanned_watchers is None:
            return
        live_watchers = [
            w for w in scanned_watchers if str(w.get("watcher") or "") != self.watcher_id
        ]
        live_watchers.append(self.snapshot(now))
        fresh = {str(w.get("watcher") or "") for w in live_watchers if w.get("watcher")}
        fresh.add(self.watcher_id)

        try:
            if not self.paths.running.is_dir():
                return
            scripts = sorted(self.paths.running.glob("*.sh"))
        except OSError:
            return

        self_job = _normalize_slurm_job(self.slurm_job)
        for script in scripts:
            if script.name.startswith("."):
                continue
            name = script.name[: -len(".sh")]
            if name in self.jobs or any(
                job.gang and str(job.gang.get("name") or "") == name
                for job in self.jobs.values()
            ):
                continue

            meta = read_json(self.paths.running / f"{name}.json")
            if meta is None:
                continue

            owner_job = _normalize_slurm_job(meta.get("slurm_job"))
            if self_job:
                if owner_job != self_job:
                    continue
            elif owner_job:
                continue

            owner = str(meta.get("watcher") or "").strip()
            requeued = self._earlier_start(meta)
            if not requeued and (owner in fresh or self._owner_watcher_alive(owner, now)):
                continue

            closed = read_json(self.paths.record(name))
            try:
                has_receipt = self.paths.receipt(name).exists()
            except OSError:
                continue
            if closed and closed.get("watcher") == owner and has_receipt:
                meta_token = str(meta.get("token") or "").strip()
                closed_token = str(closed.get("token") or "").strip()
                if not meta_token or not closed_token or meta_token == closed_token:
                    try:
                        os.replace(script, self.paths.done / f"{name}.sh")
                        (self.paths.running / f"{name}.json").unlink(missing_ok=True)
                    except OSError:
                        pass
                    continue

            if self._has_live_log(name, now):
                continue

            if (
                self._find_live_watcher_running_job(name, now, live_watchers=live_watchers)
                is not None
            ):
                continue

            alive = (
                _base_scheduler.processes_with_marker(table, str(self.paths.root), name, owner)
                if owner
                else []
            )
            if alive:
                detail = (
                    f"watcher {owner} stopped heart-beating; the job it started at "
                    f"{meta.get('started')} still runs here, unattended "
                    f"(pid {', '.join(map(str, alive))})"
                )
                self._orphan(name, script, meta, detail)
                continue
            self._lost(name, script, meta, requeued or self._gone(meta), now)

    def _running_watchers_for_job(self, slurm_job: str, live_ids: set[str]) -> set[str]:
        busy: set[str] = set()
        if not self.paths.running.is_dir():
            return busy
        for rpath in self.paths.running.glob("*.json"):
            meta = read_json(rpath)
            if not isinstance(meta, dict):
                continue
            if str(meta.get("slurm_job") or "").strip() != slurm_job:
                continue
            watcher = str(meta.get("watcher") or "").strip()
            if not watcher or watcher in live_ids:
                busy.add(watcher or rpath.stem)
        return busy

    def _resolve_gang_slurm_job(
        self,
        record: Mapping[str, Any],
        live_by_id: Mapping[str, Mapping[str, Any]],
    ) -> tuple[str, bool]:
        saw_non_slurm = False
        for key in ("slurm_job", "allocation"):
            raw = str(record.get(key) or "").strip()
            norm = _normalize_slurm_job(raw)
            if norm:
                return norm, False
            if raw == "unknown":
                saw_non_slurm = True
        leader = str(record.get("leader") or "").strip()
        members = [str(m).strip() for m in (record.get("members") or []) if str(m).strip()]
        for wid in ([leader] if leader else []) + members:
            watcher = live_by_id.get(wid)
            if watcher is None:
                continue
            raw = str(watcher.get("slurm_job") or "").strip()
            norm = _normalize_slurm_job(raw)
            if norm:
                return norm, False
            if raw == "unknown":
                saw_non_slurm = True
        return "", saw_non_slurm

    def _gang_conflicts_with_lease(
        self,
        record: Mapping[str, Any],
        live_by_id: Mapping[str, Mapping[str, Any]],
    ) -> bool:
        leader = str(record.get("leader") or "").strip()
        members = [str(m).strip() for m in (record.get("members") or []) if str(m).strip()]
        participants = ([leader] if leader else []) + members
        if self.watcher_id in participants:
            return True
        self_job = _normalize_slurm_job(self.slurm_job)
        if self_job:
            for wid in participants:
                watcher = live_by_id.get(wid)
                if (
                    watcher is not None
                    and _normalize_slurm_job(watcher.get("slurm_job")) == self_job
                ):
                    return True
        other_job, other_is_non_slurm = self._resolve_gang_slurm_job(record, live_by_id)
        if self_job:
            if other_job:
                return other_job == self_job
            return not other_is_non_slurm
        return not other_job

    def _gang_claimed_by_other_lease_hold(
        self,
        spec: JobSpec,
        now: float,
        *,
        live_watchers: list[dict[str, Any]] | None = None,
    ) -> Hold | None:
        if not spec.gang:
            return None
        record = read_json(self.paths.gangs / spec.name / GANG_RECORD)
        if not isinstance(record, dict):
            return None
        leader = str(record.get("leader") or "").strip()
        if not leader or leader == self.watcher_id:
            return None
        watchers = self._live_watchers_with_self(now) if live_watchers is None else live_watchers
        live_by_id = {
            str(w.get("watcher") or ""): w for w in watchers if str(w.get("watcher") or "")
        }
        if leader not in live_by_id:
            return None
        if self._gang_conflicts_with_lease(record, live_by_id):
            return None
        other_job, _ = self._resolve_gang_slurm_job(record, live_by_id)
        lease_desc = f"lease {other_job} ({leader})" if other_job else leader
        return Hold(f"multi-node job {spec.name} is formed by {lease_desc}")

    def _smaller_gang_hold(
        self,
        spec: JobSpec,
        now: float,
        *,
        own_gpu_nodes: int,
        live_watchers: list[dict[str, Any]],
        live_by_id: Mapping[str, Mapping[str, Any]],
        live_ids: set[str],
    ) -> Hold | None:
        self_job = _normalize_slurm_job(self.slurm_job)
        if not self_job or int(spec.nodes) >= own_gpu_nodes:
            return None

        pending_specs = self._current_pending or self._scan_pending()
        for other in pending_specs:
            if other.name == spec.name or not other.gang:
                continue
            if bool(other.lead) != bool(self.config.lead):
                continue
            if not (int(spec.nodes) < int(other.nodes) <= own_gpu_nodes):
                continue
            if (
                other.errors
                or (self.paths.cancel / other.name).exists()
                or (self.paths.running / f"{other.name}.sh").exists()
            ):
                continue
            if self._admission_hold(other, now) is not None:
                continue
            return Hold(
                f"deferring {spec.nodes}-node gang {spec.name} for larger fitting gang "
                f"{other.name} ({other.nodes} nodes)"
            )

        if spec.name in self._yielded_gang:
            return None

        by_job_gpu: dict[str, list[dict[str, Any]]] = {}
        jobs_with_lead: set[str] = set()
        for watcher in live_watchers:
            jid = _normalize_slurm_job(watcher.get("slurm_job"))
            if not jid or jid == self_job:
                continue
            if watcher.get("lead"):
                jobs_with_lead.add(jid)
            else:
                by_job_gpu.setdefault(jid, []).append(watcher)

        for other_job, other_gpu in sorted(by_job_gpu.items()):
            other_nodes = len(other_gpu)
            if not (int(spec.nodes) <= other_nodes < own_gpu_nodes):
                continue
            if spec.lead and other_job not in jobs_with_lead:
                continue
            if (self.paths.root / f"lease.stop.{other_job}").is_file():
                continue
            if self._active_gang_for_job(other_job, live_ids, live_by_id):
                continue
            if self._running_watchers_for_job(other_job, live_ids):
                continue
            all_ready = True
            for ow in other_gpu:
                handover = ow.get("handover")
                if isinstance(handover, dict) and handover.get("successor"):
                    all_ready = False
                    break
                if spec.wall_s and float(spec.wall_s) > 0.0:
                    ends = ow.get("ends_at_epoch")
                    if ends is not None:
                        try:
                            if float(ends) - now < float(spec.wall_s) + HANDOVER_MARGIN_S:
                                all_ready = False
                                break
                        except (TypeError, ValueError):
                            pass
                devs = ow.get("devices") or []
                free = ow.get("free") or []
                if ow.get("running") or ow.get("quarantined") or not devs or len(free) != len(devs):
                    all_ready = False
                    break
            if all_ready:
                self._yielded_gang.add(spec.name)
                return Hold(
                    f"yielding {spec.nodes}-node gang {spec.name} to idle "
                    f"{other_nodes}-node lease {other_job}"
                )
        return None

    def _active_gang_for_job(
        self,
        slurm_job: str,
        live_ids: set[str],
        live_by_id: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> bool:
        if not self.paths.gangs.is_dir():
            return False
        target_job = _normalize_slurm_job(slurm_job)
        if not target_job:
            return False
        lookup = live_by_id or {}
        for gang_dir in self.paths.gangs.iterdir():
            if not gang_dir.is_dir():
                continue
            record = read_json(gang_dir / GANG_RECORD)
            if not isinstance(record, dict):
                continue
            leader = str(record.get("leader") or "").strip()
            if leader and leader not in live_ids:
                continue
            other_job, _ = self._resolve_gang_slurm_job(record, lookup)
            if other_job == target_job:
                return True
        return False

    def _allow_undersized_gang(self) -> bool:
        if not self._is_elastic_pool_enabled():
            return True
        raw = str(self.environ.get(ENV_ALLOW_UNDERSIZED_GANG, "")).strip().lower()
        return raw in _ALLOW_UNDERSIZED_GANG_TRUE_TOKENS

    def _lease_nodes_for_self(self, live_watchers: list[dict[str, Any]]) -> int:
        env_nodes = self._env_lease_nodes()
        self_job = _normalize_slurm_job(self.slurm_job)
        if not self_job:
            return env_nodes
        own_gpu = [
            w
            for w in live_watchers
            if _normalize_slurm_job(w.get("slurm_job")) == self_job and not w.get("lead")
        ]
        return max(len(own_gpu), env_nodes)

    def _gang_fits_lease(self, spec_nodes: int, lease_nodes: int) -> bool:
        if int(spec_nodes) < 2 or int(lease_nodes) < 2:
            return False
        if self._allow_undersized_gang():
            return int(spec_nodes) <= int(lease_nodes)
        return int(spec_nodes) == int(lease_nodes)

    def _exact_size_gang_hold(
        self,
        spec: JobSpec,
        now: float,
        *,
        live_watchers: list[dict[str, Any]] | None = None,
    ) -> Hold | None:
        if not spec.gang or not self._is_elastic_pool_enabled():
            return None
        watchers = self._live_watchers_with_self(now) if live_watchers is None else live_watchers
        lease_nodes = self._lease_nodes_for_self(watchers)
        if lease_nodes < 2 or int(spec.nodes) == lease_nodes:
            return None
        if int(spec.nodes) < lease_nodes:
            if self._allow_undersized_gang():
                return None
            return Hold(
                f"exact-size gang match required: {lease_nodes}-node lease skips "
                f"{spec.nodes}-node gang {spec.name} to prevent idle-node kill"
            )
        return Hold(
            f"asks for {spec.nodes} nodes; allocation {self.slurm_job} has "
            f"{lease_nodes} live on this spool"
        )

    def _gang_step(self, spec: JobSpec, now: float) -> Hold | None:
        if not self._is_elastic_pool_enabled():
            return super()._gang_step(spec, now)

        once = self.config.lead
        others_needed = spec.nodes - (0 if once else 1)
        root = self.paths.gangs / spec.name
        record = read_json(root / GANG_RECORD)
        live_watchers = self._live_watchers_with_self(now)
        live_by_id = {
            str(w.get("watcher") or ""): w for w in live_watchers if str(w.get("watcher") or "")
        }
        live = set(live_by_id) | {self.watcher_id}

        if record is not None and record.get("leader") not in live:
            shutil.rmtree(root, ignore_errors=True)
            record = None
        elif record is None and root.is_dir():
            try:
                empty_age = time.time() - root.stat().st_mtime
            except OSError:
                empty_age = 0.0
            if empty_age >= WATCHER_STALE_S:
                shutil.rmtree(root, ignore_errors=True)
            else:
                return Hold("another watcher is forming it")

        if record is None:
            exact_hold = self._exact_size_gang_hold(spec, now, live_watchers=live_watchers)
            if exact_hold is not None:
                return exact_hold
            others: list[str] = []
            for other in sorted(p for p in self.paths.gangs.iterdir() if p.is_dir()):
                if other.name == spec.name:
                    continue
                formed = read_json(other / GANG_RECORD)
                if formed is not None and formed.get("leader") not in live:
                    shutil.rmtree(other, ignore_errors=True)
                    continue
                if formed is None:
                    try:
                        empty_age = time.time() - other.stat().st_mtime
                    except OSError:
                        empty_age = 0.0
                    if empty_age >= WATCHER_STALE_S:
                        shutil.rmtree(other, ignore_errors=True)
                        continue
                    others.append(other.name)
                    continue
                if self._gang_conflicts_with_lease(formed, live_by_id):
                    others.append(other.name)
            if others:
                return Hold(f"the multi-node job {others[0]} holds this lease's nodes")

            all_peers = sorted(
                (
                    w
                    for w in live_watchers
                    if str(w.get("slurm_job") or "") == str(self.slurm_job or "")
                    and str(w.get("watcher") or "") != self.watcher_id
                    and not w.get("lead")
                    and (once or w.get("host") != self.host)
                ),
                key=lambda w: (str(w.get("host")), str(w.get("watcher"))),
            )
            peers = all_peers[:others_needed]
            if len(peers) < others_needed:
                return Hold(
                    f"asks for {spec.nodes} nodes; allocation {self.slurm_job} has "
                    f"{spec.nodes - others_needed + len(peers)} live on this spool"
                )
            own_gpu_nodes = max(len(all_peers) + (0 if once else 1), self._env_lease_nodes())
            if int(spec.nodes) < own_gpu_nodes and not self._allow_undersized_gang():
                return Hold(
                    f"exact-size gang match required: {own_gpu_nodes}-node lease skips "
                    f"{spec.nodes}-node gang {spec.name} to prevent idle-node kill"
                )
            smaller_hold = self._smaller_gang_hold(
                spec,
                now,
                own_gpu_nodes=own_gpu_nodes,
                live_watchers=live_watchers,
                live_by_id=live_by_id,
                live_ids=live,
            )
            if smaller_hold is not None:
                return smaller_hold
            try:
                root.mkdir(parents=False, exist_ok=False)
            except FileExistsError:
                existing = read_json(root / GANG_RECORD)
                if existing is not None:
                    return Hold(f"its nodes are formed by {existing.get('leader')}")
                return Hold("another watcher is forming it")

            record = {
                "name": spec.name,
                "leader": self.watcher_id,
                "allocation": self.slurm_job,
                "slurm_job": self.slurm_job,
                "members": [self.watcher_id, *(str(w["watcher"]) for w in peers)],
                "hosts": [self.host, *(str(w.get("host")) for w in peers)],
                "formed": utc_iso(now),
                "once": once,
            }
            try:
                write_json_atomic(root / GANG_RECORD, record)
            except OSError:
                shutil.rmtree(root, ignore_errors=True)
                raise

            for other in sorted(p for p in self.paths.gangs.iterdir() if p.is_dir()):
                if other.name == spec.name:
                    continue
                formed = read_json(other / GANG_RECORD)
                if formed is not None and formed.get("leader") not in live:
                    continue
                if formed is None or self._gang_conflicts_with_lease(formed, live_by_id):
                    shutil.rmtree(root, ignore_errors=True)
                    return Hold(f"{other.name} was formed in the same moment")

        if record.get("leader") != self.watcher_id:
            return Hold(f"its nodes are formed by {record.get('leader')}")
        members, hosts = list(record["members"]), list(record["hosts"])
        lost = [h for m, h in zip(members[1:], hosts[1:]) if m not in live]
        if lost:
            shutil.rmtree(root, ignore_errors=True)
            return Hold(f"{', '.join(lost)} stopped heart-beating; its nodes are formed again")
        placed = self._place(spec, now)
        if isinstance(placed, Hold):
            return Hold(f"this node: {placed.reason}")
        waiting = [
            h for m, h in zip(members[1:], hosts[1:]) if not (root / GANG_READY / m).exists()
        ]
        if waiting:
            return Hold(f"waiting for {', '.join(waiting)} to drain for it")
        dup_hold = self._running_on_live_watcher_hold(spec, now, live_watchers=live_watchers)
        if dup_hold is not None:
            if not (root / GANG_GO).exists():
                shutil.rmtree(root, ignore_errors=True)
            return dup_hold
        pending = self.paths.pending / f"{spec.name}.sh"
        running = self.paths.running / f"{spec.name}.sh"
        try:
            os.rename(pending, running)
        except OSError:
            return None
        self._spec_cache.pop(spec.name, None)
        self.paths.archive(spec.name)
        write_json_atomic(root / GANG_GO, {"hosts": hosts, "started": utc_iso(now)})
        if once:
            members, hosts = members[:1], hosts[1:]
        gang = {"name": spec.name, "rank": 0, "nodes": len(hosts), "hosts": hosts}
        self._launch(spec, running, placed, now, gang={**gang, "members": members})
        if once and spec.name not in self.jobs:
            shutil.rmtree(root, ignore_errors=True)
        return None

    def _admit(self, now: float) -> None:
        self._current_pending = self._scan_pending()
        self._live_watchers_cache = self._live_watchers_with_self(now)
        active_names = {spec.name for spec in self._current_pending}
        self._yielded_1n &= active_names
        self._yielded_gang &= active_names
        try:
            super()._admit(now)
        finally:
            self._live_watchers_cache = []

    def _admission_hold(self, spec: JobSpec, now: float) -> Hold | None:
        if (
            self.slurm_job not in ("", "unknown")
            and (self.paths.root / f"lease.stop.{self.slurm_job}").is_file()
        ):
            return Hold(f"lease {self.slurm_job} is stopping")
        live_watchers = self._live_watchers_cache or None
        dup_hold = self._running_on_live_watcher_hold(spec, now, live_watchers=live_watchers)
        if dup_hold is not None:
            return dup_hold
        base_hold = super()._admission_hold(spec, now)
        if base_hold is not None:
            return base_hold
        if self._is_elastic_pool_enabled() and spec.gang:
            other_gang_hold = self._gang_claimed_by_other_lease_hold(
                spec,
                now,
                live_watchers=live_watchers,
            )
            if other_gang_hold is not None:
                return other_gang_hold
            if not self._leads(spec.name):
                exact_gang_hold = self._exact_size_gang_hold(
                    spec,
                    now,
                    live_watchers=live_watchers,
                )
                if exact_gang_hold is not None:
                    return exact_gang_hold
        return self._multinode_1n_hold(spec, now)

    def _multinode_1n_hold(self, spec: JobSpec, now: float) -> Hold | None:
        if (
            self.config.lead
            or spec.gang
            or not spec.holds_gpus
            or self.slurm_job in ("", "unknown")
        ):
            return None

        live_watchers = self._live_watchers_cache or self._live_watchers_with_self(now)
        by_job: dict[str, list[dict[str, Any]]] = {}
        for watcher in live_watchers:
            if watcher.get("lead"):
                continue
            jid = str(watcher.get("slurm_job") or "").strip()
            if not jid or jid == "unknown":
                continue
            by_job.setdefault(jid, []).append(watcher)

        own_gpu = by_job.get(self.slurm_job, [])
        lease_nodes = max(len(own_gpu), self._env_lease_nodes())
        if lease_nodes < 2:
            return None

        gpus_per_node = len(self.config.devices)
        req_gpus = gpus_per_node if spec.whole else int(spec.gpus or 0)
        if gpus_per_node > 0 and req_gpus < gpus_per_node:
            return Hold(
                f"multi-node {lease_nodes}-node lease rejects sub-node job {spec.name} "
                f"(req_gpus={req_gpus} < gpus_per_node={gpus_per_node})"
            )

        live_ids = {str(w.get("watcher") or "") for w in live_watchers}
        busy_watchers = self._running_watchers_for_job(self.slurm_job, live_ids)
        for watcher in own_gpu:
            if watcher.get("running") or len(watcher.get("free") or []) < len(
                watcher.get("devices") or []
            ):
                wid = str(watcher.get("watcher") or "")
                if wid:
                    busy_watchers.add(wid)
        if any(job.spec.holds_gpus for job in self.jobs.values()):
            busy_watchers.add(self.watcher_id)

        running_nodes = len(busy_watchers)
        if 0 < running_nodes < lease_nodes:
            return None

        for other_job, other_watchers in sorted(by_job.items()):
            if other_job == self.slurm_job or len(other_watchers) != 1:
                continue
            ow = other_watchers[0]
            handover = ow.get("handover")
            if isinstance(handover, dict) and handover.get("successor"):
                continue
            if spec.wall_s and float(spec.wall_s) > 0.0:
                ends = ow.get("ends_at_epoch")
                if ends is not None:
                    try:
                        if float(ends) - now < float(spec.wall_s) + HANDOVER_MARGIN_S:
                            continue
                    except (TypeError, ValueError):
                        pass
            other_free = len(ow.get("free") or [])
            other_devs = len(ow.get("devices") or [])
            other_running = ow.get("running") or []
            if spec.whole:
                can_fit = (
                    not other_running
                    and other_devs > 0
                    and other_free == other_devs
                    and other_free >= req_gpus
                )
            else:
                has_whole_running = any(
                    isinstance(r, dict) and r.get("gpus") == _base_scheduler.ALL_GPUS
                    for r in other_running
                )
                can_fit = not has_whole_running and other_free >= req_gpus
            if can_fit and spec.name not in self._yielded_1n:
                self._yielded_1n.add(spec.name)
                return Hold(f"yielding 1N job {spec.name} to idle 1N lease {other_job}")

        remaining_s: float | None = (
            max(0.0, float(self.config.ends_at) - now)
            if self.config.ends_at is not None
            else None
        )
        eligible_pending_1n_jobs = 0
        fitting_gang_nodes = 0
        for s in self._current_pending:
            if (
                s.errors
                or (self.paths.cancel / s.name).exists()
                or (self.paths.running / f"{s.name}.sh").exists()
                or self._running_on_live_watcher_hold(s, now, live_watchers=live_watchers)
                is not None
            ):
                continue
            if (
                remaining_s is not None
                and s.wall_s
                and float(s.wall_s) > 0.0
                and remaining_s < float(s.wall_s) + HANDOVER_MARGIN_S
            ):
                continue
            if s.gang:
                if (
                    self._is_elastic_pool_enabled()
                    and self._gang_claimed_by_other_lease_hold(
                        s, now, live_watchers=live_watchers
                    )
                    is not None
                ):
                    continue
                if self._gang_fits_lease(int(s.nodes), lease_nodes):
                    fitting_gang_nodes += int(s.nodes)
                continue
            if not s.holds_gpus:
                continue
            s_req_gpus = gpus_per_node if s.whole else int(s.gpus or 0)
            if gpus_per_node > 0 and s_req_gpus < gpus_per_node:
                continue
            eligible_pending_1n_jobs += 1

        idle_nodes = max(0, lease_nodes - running_nodes)
        if idle_nodes > 0 and fitting_gang_nodes >= idle_nodes:
            return Hold(
                f"multi-node {lease_nodes}-node lease reserved for pending gang work "
                f"(fitting_gang_nodes={fitting_gang_nodes} >= idle_nodes={idle_nodes})"
            )
        if running_nodes + fitting_gang_nodes + eligible_pending_1n_jobs < lease_nodes:
            return Hold(
                f"multi-node {lease_nodes}-node lease defers 1N job {spec.name} "
                f"(running_nodes={running_nodes} + eligible_pending_1n={eligible_pending_1n_jobs}"
                + (
                    f" + fitting_gang_nodes={fitting_gang_nodes}"
                    if fitting_gang_nodes > 0
                    else ""
                )
                + f" < required_nodes={lease_nodes})"
            )
        return None

    def _resolve_idle_exit_s(self, lease_nodes: int) -> float | None:
        raw = str(self.environ.get(ENV_IDLE_EXIT_S, "")).strip()
        if raw:
            if raw.lower() in _IDLE_EXIT_DISABLE_TOKENS:
                return None
            try:
                parsed = float(parse_duration(raw))
            except ValueError:
                parsed = -1.0
            if parsed > 0.0:
                return parsed
            if parsed == 0.0:
                return None
        if self.slurm_job in ("", "unknown"):
            return None
        return (
            DEFAULT_IDLE_EXIT_MULTINODE_S
            if lease_nodes >= 2
            else DEFAULT_IDLE_EXIT_SINGLENODE_S
        )

    def _has_noncancelled_pending(self) -> bool:
        if not self.paths.pending.is_dir():
            return False
        for path in self.paths.pending.glob("*.sh"):
            if path.name.startswith(".") or not path.is_file():
                continue
            name = path.name[: -len(".sh")]
            if (self.paths.cancel / name).exists():
                continue
            return True
        return False

    def _is_idle_exit_coordinator(
        self,
        own_all: list[dict[str, Any]],
        own_gpu: list[dict[str, Any]],
    ) -> bool:
        if self.config.lead:
            return True
        if any(bool(w.get("lead")) for w in own_all):
            return False
        node_id = str(self.environ.get("SLURM_NODEID", "")).strip()
        if node_id.isdigit():
            return int(node_id) == 0
        ids = sorted(str(w.get("watcher") or "") for w in own_gpu if w.get("watcher"))
        return not ids or self.watcher_id == ids[0]

    def _check_idle_self_exit(self, now: float) -> None:
        if self.jobs:
            self._all_idle_since = None
            return
        if (
            self.slurm_job not in ("", "unknown")
            and (self.paths.root / f"lease.stop.{self.slurm_job}").is_file()
        ):
            self._should_idle_exit = True
            self._idle_exit_reason = f"lease stop marker lease.stop.{self.slurm_job} detected"
            return

        live = self._live_watchers_with_self(now)
        own_all = [w for w in live if str(w.get("slurm_job") or "") == self.slurm_job]
        own_gpu = [w for w in own_all if not w.get("lead")]
        lease_nodes = max(len(own_gpu), self._env_lease_nodes())
        threshold = self._resolve_idle_exit_s(lease_nodes)
        if threshold is None:
            self._all_idle_since = None
            return

        if self._has_noncancelled_pending():
            self._all_idle_since = None
            return

        live_by_id = {
            str(w.get("watcher") or ""): w for w in live if str(w.get("watcher") or "")
        }
        live_ids = set(live_by_id)
        if self.slurm_job not in ("", "unknown"):
            if self._active_gang_for_job(self.slurm_job, live_ids, live_by_id):
                self._all_idle_since = None
                return
            if self._running_watchers_for_job(self.slurm_job, live_ids):
                self._all_idle_since = None
                return

        for watcher in own_all:
            if watcher.get("running"):
                self._all_idle_since = None
                return
        for watcher in own_gpu:
            devs = watcher.get("devices") or []
            free = watcher.get("free") or []
            if not devs or len(free) != len(devs) or watcher.get("quarantined"):
                self._all_idle_since = None
                return

        if self._all_idle_since is None:
            self._all_idle_since = now
            return
        idle_s = max(0.0, now - self._all_idle_since)
        if idle_s < threshold:
            return

        if self.jobs or self._has_noncancelled_pending():
            self._all_idle_since = None
            return

        if self._is_idle_exit_coordinator(own_all, own_gpu):
            if self.slurm_job not in ("", "unknown"):
                write_text_atomic(
                    self.paths.root / f"lease.stop.{self.slurm_job}",
                    f"idle self-exit at {utc_iso(now)} after {idle_s:.0f}s idle\n",
                )
            self._should_idle_exit = True
            self._idle_exit_reason = (
                f"idle self-exit for {lease_nodes}-node lease {self.slurm_job} "
                f"after {idle_s:.0f}s idle (threshold={threshold:.0f}s)"
            )

    def _is_elastic_pool_enabled(self) -> bool:
        raw = str(self.environ.get(ENV_ELASTIC_POOL, "")).strip().lower()
        return raw not in _ELASTIC_POOL_DISABLE_TOKENS

    def _plan_handover(self, now: float) -> None:
        if not self._is_elastic_pool_enabled():
            super()._plan_handover(now)
            return
        ends_at = self.config.ends_at
        if ends_at is None or (ends_at - now) > self.config.handover_lead_s:
            if self.handover:
                self.handover = {}
                self._append_status(f"watcher: out of hand-over at {utc_iso(now)}")
            return
        if not self.handover or "since" not in self.handover:
            self.handover = {"since": utc_iso(now)}
            self._append_status(f"watcher: allocation ends {utc_iso(ends_at)}; in hand-over")
        elif "successor" in self.handover or len(self.handover) != 1:
            self.handover = {"since": self.handover["since"]}

    def _cleanup_own_watcher_files(self) -> None:
        (self.paths.watchers / f"{self.watcher_id}.json").unlink(missing_ok=True)
        snap = read_json(self.paths.snapshot)
        if isinstance(snap, dict) and snap.get("watcher") == self.watcher_id:
            self.paths.snapshot.unlink(missing_ok=True)

    def _is_self_reload_disabled(self) -> bool:
        raw = str(self.environ.get(ENV_DISABLE_SELF_RELOAD, "")).strip().lower()
        return raw in _SELF_RELOAD_DISABLE_TOKENS

    def _maybe_hot_reload(self) -> bool:
        if self._is_self_reload_disabled():
            return False
        if self.jobs or self._reserved_for:
            return False
        if not _STARTUP_CODE_SHA:
            return False
        current_sha, is_valid, err = _inspect_disk_code_for_reload()
        if not current_sha or current_sha == _STARTUP_CODE_SHA:
            self._last_invalid_code_sha = ""
            return False
        if not is_valid:
            if current_sha != self._last_invalid_code_sha:
                self._last_invalid_code_sha = current_sha
                print(
                    f"watcher: skipping hot-reload for invalid scheduler code on disk "
                    f"({err}) at {utc_iso()}",
                    file=sys.stderr,
                    flush=True,
                )
            return False
        self._last_invalid_code_sha = ""
        reload_msg = (
            "watcher: detected updated scheduler.py on disk while idle; "
            "hot-reloading in place via execv"
        )
        try:
            self._append_status(reload_msg)
        except OSError:
            print(reload_msg, file=sys.stderr, flush=True)
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except OSError:
            pass
        try:
            os.execv(sys.executable, [sys.executable, *sys.argv])
        except OSError as exc:
            print(
                f"watcher: hot-reload execv failed ({exc}) at {utc_iso()}; "
                "continuing with current code",
                file=sys.stderr,
                flush=True,
            )
            return False
        return True

    def tick(self) -> None:
        super().tick()
        self._check_idle_self_exit(self.clock())

    def serve(self) -> int:
        while True:
            try:
                self.tick()
            except OSError as exc:
                if exc.errno not in FULL_FILESYSTEM_ERRNOS:
                    raise
                print(
                    f"watcher: {exc.strerror} at {utc_iso()}; retrying next tick",
                    file=sys.stderr,
                    flush=True,
                )
            if (
                not self._is_elastic_pool_enabled()
                and self.handover.get("successor")
                and not self.jobs
            ):
                self._append_status(
                    f"watcher: handed over to {self.handover['successor']}, exiting at {utc_iso()}"
                )
                self._cleanup_own_watcher_files()
                return 0
            if self._should_idle_exit and not self.jobs:
                self._append_status(
                    f"watcher: {self._idle_exit_reason or 'idle self-exit'} at {utc_iso()}"
                )
                self._cleanup_own_watcher_files()
                return 0
            self._maybe_hot_reload()
            time.sleep(POLL_S)


Scheduler = PerfOptScheduler


def main(argv: list[str] | None = None) -> int:
    args = _base_scheduler.build_parser().parse_args(argv)
    scheduler = PerfOptScheduler(args.spool, config_from_args(args, os.environ))

    def _terminated(signum: int, frame: object) -> None:
        del frame
        scheduler._append_status(f"watcher: signal {signum} at {utc_iso()}, exiting")
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _terminated)
    scheduler.announce()
    return scheduler.serve()


if __name__ == "__main__":
    sys.exit(main())
'''

_PERFOPT_SPOOLCTL_WRAPPER = r'''#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Self-contained perf_optimize_v2 ``spoolctl`` wrapper over ``_base_spoolctl``.

Supports cold-spool asynchronous submission when ``PERFOPT_ALLOW_COLD_SPOOL=1`` (or CLI flag
``--allow-cold``) is set, allowing ``spoolctl launch`` to enqueue ``<spool>/pending/<job>.sh``
even when 0 live watchers exist so an external ``LeaseSupervisor`` can provision a fresh Slurm
lease on demand instead of failing with ``exit 70``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Mapping

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import _base_spoolctl  # noqa: E402
from _base_spoolctl import *  # noqa: E402, F403
from _base_spoolctl import (  # noqa: E402
    EXIT_NO_SESSION,
    EXIT_REFUSED,
    WATCHER_STALE_S,
    SpoolError,
    cancel_job,
    format_status,
    job_header,
    render_job,
    status,
)

ENV_ALLOW_COLD_SPOOL = "PERFOPT_ALLOW_COLD_SPOOL"
_ALLOW_COLD_TRUE_TOKENS = frozenset({"1", "true", "yes", "on", "y"})


def __getattr__(name: str) -> Any:
    return getattr(_base_spoolctl, name)


def _allow_cold_from_env(environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    raw = str(env.get(ENV_ALLOW_COLD_SPOOL, "")).strip().lower()
    return raw in _ALLOW_COLD_TRUE_TOKENS


def _has_deferred_stage_artifact(tree_path: Path) -> bool:
    parent = tree_path.parent
    name = tree_path.name
    if not name or not parent.is_dir():
        return False
    return (
        (parent / f"delta-{name}.json").is_file()
        or (parent / f"src-{name}.manifest.json").is_file()
        or (parent / f"src-{name}.tar.gz").is_file()
    )


def build_parser() -> argparse.ArgumentParser:
    parser = _base_spoolctl.build_parser()
    parser.add_argument(
        "--allow-cold",
        action="store_true",
        default=False,
        help="Allow queueing into a cold spool with 0 live watchers (or set PERFOPT_ALLOW_COLD_SPOOL=1).",
    )
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for sub_name in ("launch", "submit"):
                sub_parser = action.choices.get(sub_name)
                if sub_parser is not None:
                    sub_parser.add_argument(
                        "--allow-cold",
                        action="store_true",
                        default=argparse.SUPPRESS,
                        help="Allow queueing into a cold spool with 0 live watchers.",
                    )
    return parser


def queue_job(
    spool: str | Path,
    name: str,
    script: str,
    *,
    owner: str | None = None,
    require_watcher: bool | None = None,
) -> None:
    eff_require = (
        not _allow_cold_from_env() if require_watcher is None else bool(require_watcher)
    )
    _base_spoolctl.queue_job(
        spool,
        name,
        script,
        owner=owner,
        require_watcher=eff_require,
    )


def _submit(args: argparse.Namespace, *, wait: bool) -> int:
    allow_cold = bool(getattr(args, "allow_cold", False)) or _allow_cold_from_env()
    if not allow_cold:
        return _base_spoolctl._submit(args, wait=wait)

    spool = _base_spoolctl._spool_from(args)
    command = " ".join(arg for arg in args.command if arg != "--").strip()
    if not command:
        raise SpoolError("nothing to run: give a command after the job name")
    owner = args.owner or os.environ.get("MV2FLOW_JOB_PREFIX") or None
    token = uuid.uuid4().hex
    if (
        args.tree
        and not os.path.isdir(args.tree)
        and not _has_deferred_stage_artifact(Path(args.tree))
    ):
        raise SpoolError(f"--tree {args.tree} is not a directory")
    cwd = (
        (os.path.abspath(args.tree) if args.tree else None)
        or os.environ.get("MV2FLOW_REPO")
        or os.getcwd()
    )
    script = render_job(command, header=job_header(args, owner, token), cwd=cwd)
    _base_spoolctl.queue_job(spool, args.name, script, owner=owner, require_watcher=False)
    paths = _base_spoolctl._sched.SpoolPaths(spool)
    if not wait:
        print(
            f"queued {args.name}; log at {paths.log(args.name)}, rc at {paths.receipt(args.name)}"
        )
        return 0
    record = _base_spoolctl._wait(spool, args.name, token, None, args.session_wait)
    log = paths.log(args.name)
    if log.exists():
        sys.stdout.write(log.read_text(encoding="utf-8", errors="replace"))
    rc = int(record.get("rc", 1))
    reason = record.get("reason", "exit")
    detail = f" ({record['detail']})" if record.get("detail") else ""
    reruns = f" after {record['reruns']} re-run(s)" if record.get("reruns") else ""
    print(f"--- {args.name} rc={rc} reason={reason}{detail}{reruns}")
    return rc if 0 <= rc <= 255 else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.action in ("submit", "launch"):
            return _submit(args, wait=args.action == "submit")
        spool = _base_spoolctl._spool_from(args)
        if args.action == "wait":
            record = _base_spoolctl._wait(
                spool, args.name, args.token, args.timeout, args.session_wait
            )
            print(json.dumps(record, indent=2, sort_keys=True))
            return int(record.get("rc", 1)) if 0 <= int(record.get("rc", 1)) <= 255 else 1
        if args.action == "status":
            data = status(spool)
            print(json.dumps(data, indent=2, sort_keys=True) if args.json else format_status(data))
            return 0
        cancel_job(spool, args.name)
        print(f"cancel requested for {args.name}; the scheduler stops it under the safe-kill rule")
        return 0
    except SpoolError as exc:
        print(f"spoolctl: {exc}", file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":
    sys.exit(main())
'''

_SPOOL_SESSION_KEYS: tuple[str, ...] = (
    "name",
    "spool",
    "role",
    "nodes",
    "gpus_per_node",
    "time_limit",
    "handover_lead",
    "env",
    "setup",
    "scheduler",
)

_SYSTEM_BIN_DIRS: frozenset[str] = frozenset({"/", "/bin", "/usr/bin", "/sbin", "/usr/sbin"})


def _prepend_python_bin_to_path(env_map: dict[str, str], python_bin: str) -> None:
    """Prepend an isolated absolute ``environment.python`` bin dir to ``env_map['PATH']``."""
    cleaned = python_bin.strip()
    if not cleaned or not cleaned.startswith("/"):
        return
    parent = str(Path(cleaned).parent)
    if not parent or parent in _SYSTEM_BIN_DIRS:
        return
    existing = env_map.get("PATH", "").strip()
    if not existing:
        env_map["PATH"] = parent
        return
    parts = [p for p in existing.split(":") if p]
    if parent not in parts:
        env_map["PATH"] = f"{parent}:{existing}"


def _load_compute_module(subname: str | None = None) -> Any:
    """Lazily import ``trtllm_modeling_v2.infra.compute`` or one of its submodules."""
    base = "agent_flow.workflows.trtllm_modeling_v2.infra.compute"
    target = f"{base}.{subname}" if subname else base
    return importlib.import_module(target)


def default_spoolctl_path() -> Path:
    """Resolve ``spoolctl.py`` on disk without importing ``trtllm_modeling_v2``."""
    return (
        Path(__file__).resolve().parents[2]
        / "trtllm_modeling_v2"
        / "infra"
        / "compute"
        / "spoolctl.py"
    )


def _write_bytes_atomic(path: Path, payload: bytes, *, mode: int = 0o644) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.chmod(staging, mode)
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)
    return path


def _write_executable_atomic(path: Path, text: str) -> Path:
    return _write_bytes_atomic(path, text.encode("utf-8"), mode=0o755)


def ensure_spool_subdirs(spool_local_dir: str | Path) -> Path:
    """Create ``spool_local_dir`` and all :data:`SPOOL_STANDARD_SUBDIRS` idempotently."""
    root = Path(spool_local_dir)
    root.mkdir(parents=True, exist_ok=True)
    for subdir in SPOOL_STANDARD_SUBDIRS:
        (root / subdir).mkdir(parents=True, exist_ok=True)
    return root


def stage_compute_runtime(spool_local_dir: str | Path) -> Path:
    """Copy the stdlib-only compute runtime into ``<spool_local_dir>/_compute/``.

    Stages ``scheduler.py``, ``spoolctl.py``, ``provenance.py``, ``rebuild.py``,
    ``steps.py``, ``files.py``, ``py_rsh.py``, ``harness_driver.py``, and
    ``resolvehook/`` atomically without importing ``trtllm_modeling_v2``, so
    compute nodes on any shared filesystem can launch ``session_entry.sh``,
    cross-node ``py_rsh``, and the stdlib Python ``harness_driver`` with zero
    control-host path dependencies. Also ensures all :data:`SPOOL_STANDARD_SUBDIRS`
    exist under ``spool_local_dir``.
    """
    infra_dir = Path(__file__).resolve().parents[2] / "trtllm_modeling_v2" / "infra"
    compute_src = infra_dir / "compute"
    spool_root = ensure_spool_subdirs(spool_local_dir)
    target_dir = spool_root / COMPUTE_RUNTIME_DIRNAME

    files_src = infra_dir / "files.py"
    if not files_src.is_file():
        raise FileNotFoundError(f"missing compute runtime helper: {files_src}")
    _write_bytes_atomic(target_dir / "files.py", files_src.read_bytes(), mode=0o644)

    base_scheduler_src = compute_src / "scheduler.py"
    if not base_scheduler_src.is_file():
        raise FileNotFoundError(f"missing compute runtime module: {base_scheduler_src}")
    _write_bytes_atomic(
        target_dir / "_base_scheduler.py", base_scheduler_src.read_bytes(), mode=0o644
    )
    _write_executable_atomic(target_dir / "scheduler.py", _PERFOPT_SCHEDULER_WRAPPER)

    base_spoolctl_src = compute_src / "spoolctl.py"
    if not base_spoolctl_src.is_file():
        raise FileNotFoundError(f"missing compute runtime module: {base_spoolctl_src}")
    _write_bytes_atomic(
        target_dir / "_base_spoolctl.py", base_spoolctl_src.read_bytes(), mode=0o644
    )
    _write_executable_atomic(target_dir / "spoolctl.py", _PERFOPT_SPOOLCTL_WRAPPER)

    for rel_name, mode in _COMPUTE_RUNTIME_FILES:
        src = compute_src / rel_name
        if not src.is_file():
            raise FileNotFoundError(f"missing compute runtime module: {src}")
        _write_bytes_atomic(target_dir / rel_name, src.read_bytes(), mode=mode)

    for local_name in ("py_rsh.py", "harness_driver.py"):
        local_src = Path(__file__).resolve().parent / local_name
        if not local_src.is_file():
            raise FileNotFoundError(f"missing compute runtime module: {local_src}")
        _write_bytes_atomic(target_dir / local_name, local_src.read_bytes(), mode=0o755)

    hook_src_dir = compute_src / "resolvehook"
    hook_dst_dir = target_dir / "resolvehook"
    hook_dst_dir.mkdir(parents=True, exist_ok=True)
    if hook_src_dir.is_dir():
        for item in sorted(hook_src_dir.iterdir()):
            if item.is_file() and item.suffix == ".py":
                _write_bytes_atomic(hook_dst_dir / item.name, item.read_bytes(), mode=0o644)

    return target_dir


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


def map_pool_role(role: str) -> str:
    """Map ``bench`` -> ``gates``, ``dev`` -> ``work``, ``any`` -> ``any``."""
    key = str(role).strip().lower()
    if key not in POOL_TO_SPOOL_ROLE:
        raise ValueError(
            f"unknown session pool/role {role!r}; expected one of {sorted(POOL_TO_SPOOL_ROLE)}"
        )
    return POOL_TO_SPOOL_ROLE[key]


def unmap_spool_role(role: str) -> str:
    """Map ``gates`` -> ``bench``, ``work`` -> ``dev``, ``any`` -> ``any``."""
    key = str(role).strip().lower()
    if key in SPOOL_TO_POOL_ROLE:
        return SPOOL_TO_POOL_ROLE[key]
    if key in ("bench", "dev", "any"):
        return key
    raise ValueError(f"unknown spool role {role!r}; expected one of {sorted(SPOOL_TO_POOL_ROLE)}")


def _as_plain_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, Mapping):
        return copy.deepcopy(dict(obj))
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        result = to_dict()
        if isinstance(result, Mapping):
            return copy.deepcopy(dict(result))
    raise TypeError(f"expected mapping or spec with to_dict(), got {type(obj).__name__}")


def _extract_env_and_repo(site_or_task: Any) -> tuple[dict[str, Any], str | None]:
    raw = _as_plain_dict(site_or_task)
    repo: str | None = None
    if isinstance(raw.get("trtllm_repo_path"), str) and raw["trtllm_repo_path"].strip():
        repo = raw["trtllm_repo_path"].strip()
    elif isinstance(raw.get("identity"), Mapping):
        id_repo = raw["identity"].get("trtllm_repo_path")
        if isinstance(id_repo, str) and id_repo.strip():
            repo = id_repo.strip()

    if isinstance(raw.get("environment"), Mapping):
        env_block = copy.deepcopy(dict(raw["environment"]))
    elif any(k in raw for k in ("kind", "sessions", "spool", "autotuner_cache_dir")):
        env_block = raw
    else:
        env_block = {}
    return env_block, repo


def _apply_cache_keys(target: dict[str, str], cfg: Mapping[str, Any]) -> None:
    for cfg_key, env_var in CACHE_ENV_MAPPING.items():
        val = cfg.get(cfg_key)
        if not isinstance(val, str) or not val.strip():
            continue
        cleaned = val.strip()
        if cfg_key == "autotuner_cache_dir":
            target[env_var] = normalize_autotuner_cache_path(cleaned)
            target["TLLM_AUTOTUNER_CACHE_DIR"] = (
                str(Path(cleaned).parent) if cleaned.endswith(".json") else cleaned
            )
        elif cfg_key == "flashinfer_cache_dir":
            target[env_var] = cleaned
            target["FLASHINFER_WORKSPACE_BASE"] = cleaned
        else:
            target[env_var] = cleaned


def build_cache_env(
    env_cfg: Mapping[str, Any],
    *,
    session_cfg: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Build cross-job cache env vars (AutoTuner, Triton, FlashInfer) for ``SessionSpec.env``."""
    merged: dict[str, str] = {}
    _apply_cache_keys(merged, env_cfg)
    raw_env = env_cfg.get("env")
    if isinstance(raw_env, Mapping):
        for k, v in raw_env.items():
            merged[str(k)] = str(v)

    if session_cfg:
        _apply_cache_keys(merged, session_cfg)
        sess_env = session_cfg.get("env")
        if isinstance(sess_env, Mapping):
            for k, v in sess_env.items():
                merged[str(k)] = str(v)
    return merged


def build_nvme_cache_setup(
    persistent_path: str,
    nvme_dir: str,
    *,
    env_var: str = "TLLM_AUTOTUNER_CACHE_PATH",
    write_back: bool = True,
) -> tuple[str, ...]:
    """Generate shell setup lines to warm a persistent cache onto local NVMe and sync it back."""
    persist = persistent_path.strip()
    local_root = nvme_dir.strip().rstrip("/")
    if not persist or not local_root:
        return ()

    is_file_target = persist.endswith(".json")
    if is_file_target:
        persist_dir = str(Path(persist).parent)
        filename = Path(persist).name
        local_target = f"{local_root}/{filename}"
        lines = [
            f"mkdir -p {shlex.quote(persist_dir)} {shlex.quote(local_root)}",
            (
                f"if [ -f {shlex.quote(persist)} ] && [ ! -f {shlex.quote(local_target)} ]; then "
                f"cp -n {shlex.quote(persist)} {shlex.quote(local_target)} 2>/dev/null || true; fi"
            ),
            f"export {env_var}={shlex.quote(local_target)}",
        ]
        if write_back:
            lines.append(
                f"_perfopt_sync_nvme_cache() {{ [ -f {shlex.quote(local_target)} ] && "
                f"cp -f {shlex.quote(local_target)} {shlex.quote(persist)}.tmp.$$ 2>/dev/null && "
                f"mv -f {shlex.quote(persist)}.tmp.$$ {shlex.quote(persist)} 2>/dev/null || true; }}"
            )
            lines.append("trap _perfopt_sync_nvme_cache EXIT")
        return tuple(lines)

    lines = [
        f"mkdir -p {shlex.quote(persist)} {shlex.quote(local_root)}",
        (
            f"if [ -d {shlex.quote(persist)} ]; then "
            f"cp -rn {shlex.quote(persist)}/. {shlex.quote(local_root)}/ 2>/dev/null || true; fi"
        ),
        f"export {env_var}={shlex.quote(local_root)}",
    ]
    if write_back:
        lines.append(
            f"_perfopt_sync_nvme_cache() {{ [ -d {shlex.quote(local_root)} ] && "
            f"cp -rn {shlex.quote(local_root)}/. {shlex.quote(persist)}/ 2>/dev/null || true; }}"
        )
        lines.append("trap _perfopt_sync_nvme_cache EXIT")
    return tuple(lines)


def project_to_modeling_v2_task(
    site_or_task: Any,
    *,
    nvme_cache_dir: str | None = None,
    sync_nvme_back: bool = False,
) -> dict[str, Any]:
    """Project a ``perf_optimize_v2`` site/task spec into a ``sessions.py``-compatible mapping.

    - Translates ``bench`` -> ``gates``, ``dev`` -> ``work``, ``any`` -> ``any``.
    - Translates ``kind: slurm_lease_spool`` -> ``session_spool``.
    - Injects ``TLLM_AUTOTUNER_CACHE_PATH``, ``TRITON_CACHE_DIR``, and
      ``FLASHINFER_WORKSPACE_DIR`` into both environment and per-session ``env``.
    - Strips keys unknown to ``trtllm_modeling_v2.infra.compute.sessions``.
    """
    env_block, repo = _extract_env_and_repo(site_or_task)
    python_bin = str(env_block.get("python") or "python3")
    base_cache_env = build_cache_env(env_block)
    _prepend_python_bin_to_path(base_cache_env, python_bin)
    base_setup = [str(line) for line in env_block.get("setup") or ()]

    raw_nvme = nvme_cache_dir or env_block.get("nvme_cache_dir")
    nvme_setup: list[str] = []
    if isinstance(raw_nvme, str) and raw_nvme.strip():
        autotuner = base_cache_env.get("TLLM_AUTOTUNER_CACHE_PATH")
        if autotuner:
            nvme_setup.extend(
                build_nvme_cache_setup(
                    autotuner,
                    raw_nvme.strip(),
                    env_var="TLLM_AUTOTUNER_CACHE_PATH",
                    write_back=sync_nvme_back,
                )
            )

    projected_kind = str(env_block.get("kind") or "session_spool")
    if projected_kind == "slurm_lease_spool":
        projected_kind = "session_spool"

    projected_sessions: list[dict[str, Any]] = []
    for raw_sess in env_block.get("sessions") or ():
        if not isinstance(raw_sess, Mapping):
            continue
        raw_role = raw_sess.get("role")
        raw_pool = raw_sess.get("pool")
        pool_token = str(raw_role if raw_role is not None else (raw_pool or "any"))
        mapped_role = map_pool_role(pool_token)
        sess_env = build_cache_env(env_block, session_cfg=raw_sess)
        _prepend_python_bin_to_path(sess_env, python_bin)

        sess_setup: list[str] = []
        sess_nvme = raw_sess.get("nvme_cache_dir")
        if isinstance(sess_nvme, str) and sess_nvme.strip():
            autotuner = sess_env.get("TLLM_AUTOTUNER_CACHE_PATH")
            if autotuner:
                sess_setup.extend(
                    build_nvme_cache_setup(
                        autotuner,
                        sess_nvme.strip(),
                        env_var="TLLM_AUTOTUNER_CACHE_PATH",
                        write_back=sync_nvme_back,
                    )
                )
        else:
            sess_setup.extend(nvme_setup)
        sess_setup.extend(base_setup)
        sess_setup.extend(str(line) for line in raw_sess.get("setup") or ())

        entry: dict[str, Any] = {
            "name": str(raw_sess["name"]),
            "spool": str(raw_sess["spool"]),
            "role": mapped_role,
            "nodes": int(raw_sess.get("nodes") or 1),
            "env": sess_env,
        }
        if raw_sess.get("gpus_per_node") is not None:
            entry["gpus_per_node"] = int(raw_sess["gpus_per_node"])
        if raw_sess.get("time_limit") is not None:
            entry["time_limit"] = str(raw_sess["time_limit"])
        if raw_sess.get("handover_lead") is not None:
            entry["handover_lead"] = str(raw_sess["handover_lead"])
        if sess_setup:
            entry["setup"] = sess_setup
        if raw_sess.get("scheduler"):
            entry["scheduler"] = dict(raw_sess["scheduler"])
        projected_sessions.append({k: v for k, v in entry.items() if k in _SPOOL_SESSION_KEYS})

    projected_env: dict[str, Any] = {
        "kind": projected_kind,
        "python": str(env_block.get("python") or "python3"),
        "env": base_cache_env,
    }
    if env_block.get("spool"):
        projected_env["spool"] = str(env_block["spool"])
    if env_block.get("gpus_per_node") is not None:
        projected_env["gpus_per_node"] = int(env_block["gpus_per_node"])
    if env_block.get("session_wait") is not None:
        projected_env["session_wait"] = str(env_block["session_wait"])
    if env_block.get("step_args"):
        projected_env["step_args"] = [str(a) for a in env_block["step_args"]]
    if projected_sessions:
        projected_env["sessions"] = projected_sessions

    out: dict[str, Any] = {"environment": projected_env}
    if repo:
        out["trtllm_repo_path"] = repo
    return out


def to_modeling_v2_session_specs(
    site_or_task: Any,
    *,
    nvme_cache_dir: str | None = None,
    sync_nvme_back: bool = False,
) -> tuple[Any, ...]:
    """Return ``trtllm_modeling_v2`` ``SessionSpec`` objects with mapped roles and cache env."""
    sessions_mod = _load_compute_module("sessions")
    projected = project_to_modeling_v2_task(
        site_or_task,
        nvme_cache_dir=nvme_cache_dir,
        sync_nvme_back=sync_nvme_back,
    )
    return tuple(sessions_mod.sessions_from_task(projected))


@dataclass(frozen=True)
class RenderedSessionScripts:
    """Rendered ``session_entry.sh``, ``session_env.sh``, and optional ``session_lead.sh``."""

    session_name: str
    pool_role: str
    spool_role: str
    spool: str
    nodes: int
    entry_script: str
    env_script: str
    lead_script: str | None
    env: dict[str, str] = field(default_factory=dict)


def render_session_scripts(
    site_or_task: Any,
    session_name: str,
    *,
    source: str = "task.yaml",
    nvme_cache_dir: str | None = None,
    sync_nvme_back: bool = False,
    include_lead: bool | None = None,
    self_contained_spool: bool = True,
) -> RenderedSessionScripts:
    """Project ``site_or_task`` and render ``session_entry.sh`` / ``session_env.sh`` / lead."""
    sessions_mod = _load_compute_module("sessions")
    projected = project_to_modeling_v2_task(
        site_or_task,
        nvme_cache_dir=nvme_cache_dir,
        sync_nvme_back=sync_nvme_back,
    )
    session = sessions_mod.session_by_name(projected, session_name)
    entry_script = sessions_mod.render_session_entry(projected, session_name, source=source)
    env_script = sessions_mod.render_session_env(projected, session_name)
    need_lead = session.nodes > 1 if include_lead is None else bool(include_lead)
    lead_script = (
        sessions_mod.render_lead_entry(projected, session_name, source=source)
        if need_lead
        else None
    )
    if self_contained_spool:
        quoted_sched = shlex.quote(str(sessions_mod.SCHEDULER_PATH))
        self_contained_sched = f'"$SPOOL/{COMPUTE_RUNTIME_DIRNAME}/scheduler.py"'
        entry_script = entry_script.replace(quoted_sched, self_contained_sched)
        if lead_script is not None:
            lead_script = lead_script.replace(quoted_sched, self_contained_sched)
    return RenderedSessionScripts(
        session_name=session.name,
        pool_role=unmap_spool_role(session.role),
        spool_role=session.role,
        spool=session.spool,
        nodes=session.nodes,
        entry_script=entry_script,
        env_script=env_script,
        lead_script=lead_script,
        env=dict(session.env),
    )


def install_session_scripts(
    site_or_task: Any,
    session_name: str,
    *,
    out_dir: str | Path | None = None,
    source: str = "task.yaml",
    nvme_cache_dir: str | None = None,
    sync_nvme_back: bool = False,
    include_lead: bool | None = None,
    self_contained_spool: bool = True,
) -> dict[str, Path]:
    """Render and atomically write executable session scripts (including ``session_env.sh``)."""
    rendered = render_session_scripts(
        site_or_task,
        session_name,
        source=source,
        nvme_cache_dir=nvme_cache_dir,
        sync_nvme_back=sync_nvme_back,
        include_lead=include_lead,
        self_contained_spool=self_contained_spool,
    )
    target_dir = Path(out_dir) if out_dir is not None else Path(rendered.spool)
    ensure_spool_subdirs(target_dir)
    written: dict[str, Path] = {
        "entry": _write_executable_atomic(target_dir / "session_entry.sh", rendered.entry_script),
        "env": _write_executable_atomic(target_dir / "session_env.sh", rendered.env_script),
    }
    if rendered.lead_script is not None:
        written["lead"] = _write_executable_atomic(
            target_dir / "session_lead.sh", rendered.lead_script
        )
    if self_contained_spool:
        stage_compute_runtime(target_dir)
    return written


def describe_compute_environment(
    env_cfg: Any,
    *,
    spoolctl_path: str | Path | None = None,
    enable_auto_lease: bool | None = None,
    preferred_spool: str | Path | None = None,
) -> str:
    """Format the System Prompt environment section for ``perf_optimize_v2`` agents.

    Explicitly separates exclusive ``bench`` pools from concurrent ``dev`` pools, states the only
    legal ``spoolctl`` submission workflow, lists persistent AutoTuner/Triton/FlashInfer cache
    paths, and forbids manual ``sbatch`` or ``CUDA_VISIBLE_DEVICES`` overrides.
    """
    env_block, _ = _extract_env_and_repo(env_cfg)
    kind = str(env_block.get("kind") or "local")
    python = str(env_block.get("python") or "python3")
    container = env_block.get("container_image")
    cache_env = build_cache_env(env_block)
    spoolctl = str(spoolctl_path or default_spoolctl_path())
    sessions = [s for s in env_block.get("sessions") or () if isinstance(s, Mapping)]
    auto_lease = (
        bool(enable_auto_lease)
        if enable_auto_lease is not None
        else bool(isinstance(env_block.get("lease"), Mapping))
    )

    lines = [
        "## Compute Environment & GPU Submission Protocol",
        "",
        f"- Environment kind: `{kind}` (Python: `{python}`).",
    ]
    if container:
        lines.append(f"- Container image: `{container}`.")

    if cache_env:
        lines.append("- Persistent cross-job caches (inherited via `session_env.sh`):")
        for var in (
            "TLLM_AUTOTUNER_CACHE_PATH",
            "TLLM_AUTOTUNER_CACHE_DIR",
            "TRITON_CACHE_DIR",
            "FLASHINFER_WORKSPACE_DIR",
            "FLASHINFER_WORKSPACE_BASE",
        ):
            if var in cache_env:
                lines.append(f"  - `{var}={cache_env[var]}`")

    if kind == "local" and not sessions and not env_block.get("spool"):
        lines.extend(
            [
                "",
                "Running in `local` mode on pre-claimed host GPUs.",
                "- **Never** call `sbatch`, `salloc`, or override `CUDA_VISIBLE_DEVICES` manually.",
            ]
        )
        return "\n".join(lines) + "\n"

    lines.extend(["", "### Compute Session Pools (`bench` vs `dev`)", ""])
    if sessions:
        for sess in sessions:
            raw_role = sess.get("role")
            raw_pool = sess.get("pool")
            pool = unmap_spool_role(
                map_pool_role(str(raw_role if raw_role is not None else (raw_pool or "any")))
            )
            spool_role = map_pool_role(pool)
            exclusive = bool(sess.get("exclusive", pool == "bench"))
            mode_desc = (
                "exclusive whole-node benchmarking & L2 milestone verification"
                if pool == "bench" or exclusive
                else (
                    "concurrent development, microbenchmarks, profiling, and unit tests"
                    if pool == "dev"
                    else "general workloads"
                )
            )
            nodes = int(sess.get("nodes") or 1)
            gpn = sess.get("gpus_per_node", env_block.get("gpus_per_node"))
            gpu_desc = f", gpus_per_node={gpn}" if gpn is not None else ""
            lines.append(
                f"- `{sess['name']}` (`pool={pool}` / `spool_role={spool_role}`, "
                f"{'exclusive' if exclusive else 'concurrent'}, nodes={nodes}{gpu_desc}): "
                f"{mode_desc}. `SPOOL={sess['spool']}`"
            )
    elif env_block.get("spool"):
        lines.append(f"- `default` (`pool=any`): `SPOOL={env_block['spool']}`")

    example_spool = (
        str(preferred_spool).strip().rstrip("/")
        if preferred_spool is not None and str(preferred_spool).strip()
        else (str(sessions[0]["spool"]) if sessions else str(env_block.get("spool") or "<spool>"))
    )
    launch_prefix = f"{ENV_ALLOW_COLD_SPOOL}=1 " if auto_lease else ""
    staged_spoolctl = (
        f"{example_spool}/{COMPUTE_RUNTIME_DIRNAME}/spoolctl.py"
        if auto_lease and spoolctl_path is None and example_spool != "<spool>"
        else spoolctl
    )
    allow_cold_flag = " --allow-cold" if auto_lease else ""
    lines.extend(
        [
            "",
            "### Legal `spoolctl` Usage",
            "",
            "All GPU work MUST go through `spoolctl launch` against the appropriate pool spool:",
            "",
            "```bash",
            "# 0-token asynchronous launch (bench/profile/eval/tests; then return WAITING_JOB):",
            f"{launch_prefix}SPOOL={example_spool} python3 {staged_spoolctl} launch{allow_cold_flag} "
            "--gpus <N|all> --wall 2h --tree <worktree> <job_name> '<command>'",
            "",
            "# Inspect spool state, wait on a launched job when needed, or cancel it:",
            f"SPOOL={example_spool} python3 {staged_spoolctl} status",
            f"SPOOL={example_spool} python3 {staged_spoolctl} wait <job_name>",
            f"SPOOL={example_spool} python3 {staged_spoolctl} cancel <job_name>",
            "```",
            *(
                [
                    "",
                    f"- Auto-lease cold spools: set `{ENV_ALLOW_COLD_SPOOL}=1` (or pass "
                    f"`--allow-cold`) with `<spool>/{COMPUTE_RUNTIME_DIRNAME}/spoolctl.py` so "
                    "queuing onto a cold spool with 0 live watchers succeeds with exit `0` and "
                    "triggers automatic lease provisioning instead of failing with `exit 70`.",
                ]
                if auto_lease
                else []
            ),
            "",
            "### Hard Rules",
            "",
            "- Use `bench` exclusively for clean performance benchmarks and L2 milestones "
            "(`--gpus all`); never run noisy dev experiments on the `bench` pool.",
            "- Use `dev` for concurrent kernel microbenchmarks, `nsys`/`ncu` profiling, and tests.",
            "- **Forbidden**: never invoke `sbatch`, `salloc`, or raw `srun` directly; never set "
            "or override `CUDA_VISIBLE_DEVICES` yourself (the spool scheduler assigns GPUs).",
            "- Never `kill`/`pkill` GPU jobs directly — always stop jobs via `spoolctl cancel`.",
            "- Preserve `MV2FLOW_*` environment variables so `resolvehook` provenance stays valid.",
        ]
    )
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class SpoolSubmission:
    """Metadata returned by 0-token asynchronous :func:`submit_spool_job`."""

    job_id: str
    spool: str
    token: str
    script_path: str
    log_path: str
    rc_path: str
    record_path: str
    resolve_log_path: str


def submit_spool_job(
    spool: str | Path,
    name: str,
    command: str,
    *,
    gpus: int | str | None = "all",
    nodes: int = 1,
    lead: bool = False,
    wall_s: float | str | None = None,
    priority: int = 0,
    tree: str | Path | None = None,
    owner: str | None = None,
    cwd: str | None = None,
    extra_env: Mapping[str, str] | None = None,
    require_watcher: bool = False,
) -> SpoolSubmission:
    """Queue a job asynchronously into ``<spool>/pending/<name>.sh`` (0-token launch)."""
    sched = _load_compute_module("scheduler")
    spoolctl = _load_compute_module("spoolctl")

    spool_root = Path(spool)
    spool_root.mkdir(parents=True, exist_ok=True)
    paths = sched.SpoolPaths(spool_root)
    paths.ensure()

    token = uuid.uuid4().hex
    header: dict[str, object] = {"token": token}
    if gpus is not None:
        header["gpus"] = str(gpus)
    if nodes > 1:
        header["nodes"] = int(nodes)
    if lead and nodes > 1:
        header["lead"] = 1
    if wall_s is not None:
        header["wall"] = int(sched.parse_duration(str(wall_s)))
    if priority:
        header["priority"] = int(priority)
    if owner:
        header["owner"] = str(owner)
    if tree is not None:
        header["tree"] = os.path.abspath(str(tree))

    job_cwd = cwd or (os.path.abspath(str(tree)) if tree is not None else None)
    script = spoolctl.render_job(command, header=header, cwd=job_cwd, env=extra_env)
    spoolctl.queue_job(spool_root, name, script, owner=owner, require_watcher=require_watcher)
    return SpoolSubmission(
        job_id=name,
        spool=str(spool_root),
        token=token,
        script_path=str(paths.pending / f"{name}.sh"),
        log_path=str(paths.log(name)),
        rc_path=str(paths.receipt(name)),
        record_path=str(paths.record(name)),
        resolve_log_path=str(paths.resolve_log(name)),
    )


@dataclass(frozen=True)
class SpoolJobPollResult(JobPollResult):
    """Non-blocking spool job poll result compatible with :class:`JobPollResult`."""

    job_id: str = ""
    spool: str = ""
    reason: str = ""
    timed_out: bool = False
    session_lost: bool = False
    log_path: str = ""
    record: dict[str, Any] = field(default_factory=dict)


def poll_spool_job(
    spool: str | Path,
    job_id: str,
    *,
    token: str | None = None,
) -> SpoolJobPollResult:
    """Non-blocking check of ``<spool>/done/<job_id>.{rc,json}`` for ``WAITING_JOB`` wakeups."""
    root = Path(spool)
    rc_path = root / "done" / f"{job_id}.rc"
    record_path = root / "done" / f"{job_id}.json"
    log_path = root / "logs" / f"{job_id}.log"

    if not rc_path.is_file():
        if (root / "running" / f"{job_id}.sh").is_file():
            state = "running"
        elif (root / "pending" / f"{job_id}.sh").is_file():
            state = "pending"
        else:
            state = "unknown"
        return SpoolJobPollResult(
            done=False,
            rc=None,
            detail=f"job {job_id!r} not finished ({state})",
            job_id=job_id,
            spool=str(root),
            reason=state,
            log_path=str(log_path),
        )

    record = _read_json_safe(record_path) or {}
    if token and record.get("token") and str(record["token"]) != token:
        return SpoolJobPollResult(
            done=False,
            rc=None,
            detail=f"job {job_id!r} receipt belongs to earlier token {record.get('token')!r}",
            job_id=job_id,
            spool=str(root),
            reason="stale_token",
            log_path=str(log_path),
            record=record,
        )

    rc: int | None = None
    try:
        raw_rc = rc_path.read_text(encoding="utf-8").strip()
        if raw_rc:
            rc = int(raw_rc.splitlines()[0].strip())
    except (OSError, ValueError):
        rc = None
    if rc is None and "rc" in record:
        try:
            rc = int(record["rc"])
        except (TypeError, ValueError):
            rc = 1
    if rc is None:
        return SpoolJobPollResult(
            done=False,
            rc=None,
            detail=f"job {job_id!r} rc file exists but is not yet readable",
            job_id=job_id,
            spool=str(root),
            reason="unreadable_rc",
            log_path=str(log_path),
        )

    reason = str(record.get("reason") or "exit")
    rec_detail = str(record.get("detail") or "").strip()
    detail = f"rc={rc} reason={reason}" + (f" ({rec_detail})" if rec_detail else "")
    return SpoolJobPollResult(
        done=True,
        rc=rc,
        detail=detail,
        job_id=job_id,
        spool=str(root),
        reason=reason,
        timed_out=bool(record.get("timed_out", False)) or reason in ("wall_limit", "stalled"),
        session_lost=reason in SESSION_LOSS_REASONS,
        log_path=str(log_path),
        record=record,
    )


@dataclass(frozen=True)
class SpoolProvenanceResult:
    """Result of verifying ``resolvehook`` import provenance across all ranks of a spool job."""

    ok: bool
    job_id: str
    expected_tree: str
    record_count: int
    resolve_log_path: str
    message: str = ""

    def __bool__(self) -> bool:
        return self.ok


def verify_spool_provenance(
    spool: str | Path,
    job_id: str,
    expected_tree: str | Path | None = None,
    *,
    require_records: bool = True,
) -> SpoolProvenanceResult:
    """Verify ``<spool>/logs/<job_id>.resolve.jsonl*`` by ``(st_dev, st_ino)`` via ``provenance``."""
    provenance_mod = _load_compute_module("provenance")
    sched_mod = _load_compute_module("scheduler")

    resolve_path = sched_mod.SpoolPaths(spool).resolve_log(job_id)
    records = provenance_mod.read_records(resolve_path)
    tree_str = os.path.abspath(str(expected_tree)) if expected_tree else None

    if require_records and not records:
        return SpoolProvenanceResult(
            ok=False,
            job_id=job_id,
            expected_tree=tree_str or "",
            record_count=0,
            resolve_log_path=str(resolve_path),
            message=f"no resolvehook provenance records found at {resolve_path}",
        )

    verdict = provenance_mod.check(records, tree=tree_str)
    return SpoolProvenanceResult(
        ok=bool(verdict.ok),
        job_id=job_id,
        expected_tree=tree_str or "",
        record_count=len(records),
        resolve_log_path=str(resolve_path),
        message=verdict.message or "all processes imported watched modules from expected checkout",
    )


@dataclass(frozen=True)
class SessionHealthStatus:
    """Snapshot of a spool's watcher liveness, handover state, and ``SESSION_ENDING`` alert."""

    spool: str
    state: str
    alert: str | None
    in_handover: bool
    needs_successor: bool
    session_name: str = ""
    watcher_id: str = ""
    slurm_job: str | None = None
    successor: str | None = None
    acked_successor_job: str | None = None
    heartbeat_age_s: float | None = None
    remaining_s: float | None = None
    free_gpus: int = 0
    total_gpus: int = 0
    quarantined_devices: tuple[str, ...] = ()
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize this health status to a plain mapping."""
        return {
            "spool": self.spool,
            "state": self.state,
            "alert": self.alert,
            "in_handover": self.in_handover,
            "needs_successor": self.needs_successor,
            "session_name": self.session_name,
            "watcher_id": self.watcher_id,
            "slurm_job": self.slurm_job,
            "successor": self.successor,
            "acked_successor_job": self.acked_successor_job,
            "heartbeat_age_s": self.heartbeat_age_s,
            "remaining_s": self.remaining_s,
            "free_gpus": self.free_gpus,
            "total_gpus": self.total_gpus,
            "quarantined_devices": list(self.quarantined_devices),
            "detail": self.detail,
        }


def _read_watcher_records_direct(spool: Path) -> list[dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    watchers_dir = spool / "watchers"
    candidates: list[Path] = []
    if watchers_dir.is_dir():
        candidates.extend(sorted(watchers_dir.glob("*.json")))
    snapshot = spool / "status.json"
    if snapshot.is_file():
        candidates.append(snapshot)
    for path in candidates:
        record = _read_json_safe(path)
        if not record or "alive_epoch" not in record:
            continue
        key = str(record.get("watcher") or path.stem)
        held = found.get(key)
        if held is None or float(record["alive_epoch"]) > float(held["alive_epoch"]):
            found[key] = record
    return list(found.values())


def _read_handover_ack(spool: Path, allocation: str | None) -> str | None:
    if not allocation:
        return None
    ack = _read_json_safe(spool / "handover" / "acks" / f"{allocation}.json")
    if not ack:
        return None
    for key in ("successor_job_id", "successor_job", "job_id", "successor"):
        val = ack.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return None


def check_session_ending(
    spool: str | Path,
    *,
    now: float | None = None,
    stale_s: float = DEFAULT_WATCHER_STALE_S,
    ending_threshold_s: float | None = None,
) -> SessionHealthStatus:
    """Inspect ``<spool>/watchers/*.json`` for ``in_handover`` / ``SESSION_ENDING`` / stale state."""
    root = Path(spool)
    now_ts = time.time() if now is None else float(now)
    records = _read_watcher_records_direct(root)
    if not records:
        return SessionHealthStatus(
            spool=str(root),
            state="NO_WATCHER",
            alert=None,
            in_handover=False,
            needs_successor=False,
            detail=f"no watcher heartbeat found in {root}",
        )

    gpu_records = [r for r in records if not r.get("lead")]
    pool = gpu_records or records
    newest = max(pool, key=lambda r: float(r["alive_epoch"]))
    age = max(0.0, now_ts - float(newest["alive_epoch"]))
    session_name = str(newest.get("session") or "")
    watcher_id = str(newest.get("watcher") or "")
    slurm_job = str(newest["slurm_job"]) if newest.get("slurm_job") not in (None, "") else None
    devices = newest.get("devices") or []
    free = newest.get("free") or []
    quarantined = tuple(str(d) for d in (newest.get("quarantined") or ()))

    remaining_s: float | None = None
    if newest.get("ends_at_epoch") is not None:
        try:
            remaining_s = round(float(newest["ends_at_epoch"]) - now_ts, 1)
        except (TypeError, ValueError):
            remaining_s = None
    elif newest.get("remaining_s") is not None:
        try:
            remaining_s = round(float(newest["remaining_s"]), 1)
        except (TypeError, ValueError):
            remaining_s = None

    if age > stale_s:
        return SessionHealthStatus(
            spool=str(root),
            state="SESSION_STALE",
            alert="SESSION_STALE",
            in_handover=False,
            needs_successor=True,
            session_name=session_name,
            watcher_id=watcher_id,
            slurm_job=slurm_job,
            heartbeat_age_s=round(age, 1),
            remaining_s=remaining_s,
            free_gpus=len(free),
            total_gpus=len(devices),
            quarantined_devices=quarantined,
            detail=f"watcher {watcher_id} heartbeat is {age:.0f}s stale (> {stale_s:g}s)",
        )

    handover = newest.get("handover") if isinstance(newest.get("handover"), Mapping) else {}
    in_handover = bool(handover)
    successor = str(handover["successor"]) if handover.get("successor") else None
    acked_job = _read_handover_ack(root, slurm_job)

    near_end = (
        ending_threshold_s is not None
        and remaining_s is not None
        and remaining_s <= float(ending_threshold_s)
    )

    if (in_handover or near_end) and not successor:
        left_desc = f"{remaining_s / 60:.1f} min" if remaining_s is not None else "unknown time"
        return SessionHealthStatus(
            spool=str(root),
            state="SESSION_ENDING",
            alert="SESSION_ENDING",
            in_handover=in_handover or near_end,
            needs_successor=True,
            session_name=session_name,
            watcher_id=watcher_id,
            slurm_job=slurm_job,
            successor=None,
            acked_successor_job=acked_job,
            heartbeat_age_s=round(age, 1),
            remaining_s=remaining_s,
            free_gpus=len(free),
            total_gpus=len(devices),
            quarantined_devices=quarantined,
            detail=(
                f"SESSION_ENDING: session {session_name or watcher_id} (job {slurm_job or '?'}) "
                f"is in handover with {left_desc} remaining and no live successor yet"
            ),
        )

    if in_handover and successor:
        return SessionHealthStatus(
            spool=str(root),
            state="HANDOVER_IN_PROGRESS",
            alert=None,
            in_handover=True,
            needs_successor=False,
            session_name=session_name,
            watcher_id=watcher_id,
            slurm_job=slurm_job,
            successor=successor,
            acked_successor_job=acked_job,
            heartbeat_age_s=round(age, 1),
            remaining_s=remaining_s,
            free_gpus=len(free),
            total_gpus=len(devices),
            quarantined_devices=quarantined,
            detail=f"session {session_name or watcher_id} handing over to live successor {successor}",
        )

    if quarantined:
        return SessionHealthStatus(
            spool=str(root),
            state="SESSION_QUARANTINED",
            alert="SESSION_QUARANTINED",
            in_handover=False,
            needs_successor=False,
            session_name=session_name,
            watcher_id=watcher_id,
            slurm_job=slurm_job,
            acked_successor_job=acked_job,
            heartbeat_age_s=round(age, 1),
            remaining_s=remaining_s,
            free_gpus=len(free),
            total_gpus=len(devices),
            quarantined_devices=quarantined,
            detail=f"session {session_name or watcher_id} has quarantined devices: {','.join(quarantined)}",
        )

    return SessionHealthStatus(
        spool=str(root),
        state="HEALTHY",
        alert=None,
        in_handover=False,
        needs_successor=False,
        session_name=session_name,
        watcher_id=watcher_id,
        slurm_job=slurm_job,
        acked_successor_job=acked_job,
        heartbeat_age_s=round(age, 1),
        remaining_s=remaining_s,
        free_gpus=len(free),
        total_gpus=len(devices),
        quarantined_devices=(),
        detail=f"session {session_name or watcher_id} healthy (free {len(free)}/{len(devices)} GPUs)",
    )


def _load_spec_for_session_cli(
    task_path: Path | None,
    site_path: Path | None,
) -> tuple[Any, str]:
    from ..spec.site_schema import load_and_validate_site_yaml
    from ..spec.task_schema import load_and_validate_task_yaml

    if task_path is not None:
        spec = load_and_validate_task_yaml(task_path, site_path=site_path)
        source = f"{task_path} (+ {site_path})" if site_path is not None else str(task_path)
        return spec, source
    if site_path is not None:
        return load_and_validate_site_yaml(site_path), str(site_path)
    raise ValueError("either --task or --site must be specified")


def _build_session_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="perf-opt-v2 session",
        description="Render and inspect perf_optimize_v2 compute sessions (site + task aware).",
    )
    sub = parser.add_subparsers(dest="action", required=True)

    render = sub.add_parser(
        "render",
        help="Render session_entry.sh, session_env.sh, and optional session_lead.sh.",
    )
    render.add_argument("--task", type=Path, default=None, help="Path to campaign task.yaml.")
    render.add_argument(
        "--site",
        type=Path,
        default=None,
        help="Optional cluster site.yaml merged beneath task.yaml.",
    )
    render.add_argument(
        "--name", required=True, help="Session name declared in environment.sessions."
    )
    render.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (or entry .sh path); defaults to the session's spool directory.",
    )
    render.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for session_entry.sh and session_env.sh.",
    )
    render.add_argument(
        "--stdout",
        action="store_true",
        help="Print rendered session_entry.sh to stdout without writing files.",
    )
    render.add_argument(
        "--nvme-cache-dir",
        default=None,
        help="Optional node-local NVMe cache warmup directory.",
    )
    render.add_argument(
        "--sync-nvme-back",
        action="store_true",
        help="Sync NVMe cache back to persistent storage on session exit.",
    )
    render.add_argument(
        "--no-self-contained-spool",
        action="store_true",
        help="Keep the control-host scheduler.py path instead of staging <spool>/_compute/.",
    )

    list_cmd = sub.add_parser("list", help="List declared session pools from task/site YAML.")
    list_cmd.add_argument("--task", type=Path, default=None, help="Path to campaign task.yaml.")
    list_cmd.add_argument("--site", type=Path, default=None, help="Optional cluster site.yaml.")
    list_cmd.add_argument("--json", action="store_true", help="Emit JSON output.")

    status_cmd = sub.add_parser(
        "status", help="Inspect local watcher health for declared sessions."
    )
    status_cmd.add_argument("--task", type=Path, default=None, help="Path to campaign task.yaml.")
    status_cmd.add_argument("--site", type=Path, default=None, help="Optional cluster site.yaml.")
    status_cmd.add_argument("--json", action="store_true", help="Emit JSON output.")

    return parser


def session_cli_main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``perf-opt-v2 session`` supporting ``--task`` and ``--site``."""
    from ..spec.site_schema import SiteSchemaError
    from ..spec.task_schema import TaskSchemaError

    parser = _build_session_cli_parser()
    args = parser.parse_args(argv)
    try:
        spec, source = _load_spec_for_session_cli(args.task, args.site)
    except (SiteSchemaError, TaskSchemaError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.action == "render":
        self_contained = not bool(args.no_self_contained_spool)
        try:
            rendered = render_session_scripts(
                spec,
                args.name,
                source=source,
                nvme_cache_dir=args.nvme_cache_dir,
                sync_nvme_back=bool(args.sync_nvme_back),
                self_contained_spool=self_contained,
            )
        except (ValueError, KeyError, TypeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        if args.stdout:
            sys.stdout.write(rendered.entry_script)
            return 0

        out_arg = args.out_dir or args.out
        if out_arg is not None and out_arg.suffix == ".sh":
            entry_path = _write_executable_atomic(out_arg, rendered.entry_script)
            env_path = _write_executable_atomic(
                out_arg.parent / "session_env.sh", rendered.env_script
            )
            written: dict[str, Path] = {"entry": entry_path, "env": env_path}
            if rendered.lead_script is not None:
                written["lead"] = _write_executable_atomic(
                    out_arg.parent / "session_lead.sh", rendered.lead_script
                )
            if self_contained:
                stage_compute_runtime(out_arg.parent)
        else:
            written = install_session_scripts(
                spec,
                args.name,
                out_dir=out_arg,
                source=source,
                nvme_cache_dir=args.nvme_cache_dir,
                sync_nvme_back=bool(args.sync_nvme_back),
                self_contained_spool=self_contained,
            )

        for key in ("entry", "env", "lead"):
            if key in written:
                print(written[key])
        return 0

    env_block, _ = _extract_env_and_repo(spec)
    sessions = [s for s in env_block.get("sessions") or () if isinstance(s, Mapping)]
    if args.action == "list":
        items = [
            {
                "name": str(s.get("name") or ""),
                "pool": str(s.get("pool") or s.get("role") or "any"),
                "spool": str(s.get("spool") or ""),
                "nodes": int(s.get("nodes") or 1),
                "gpus_per_node": s.get("gpus_per_node", env_block.get("gpus_per_node")),
            }
            for s in sessions
        ]
        if args.json:
            print(json.dumps(items, indent=2, sort_keys=True))
        else:
            for item in items:
                print(
                    f"{item['name']}\tpool={item['pool']}\tnodes={item['nodes']}\t"
                    f"spool={item['spool']}"
                )
        return 0

    if args.action == "status":
        statuses = [
            check_session_ending(str(s["spool"])).to_dict() for s in sessions if s.get("spool")
        ]
        if args.json:
            print(json.dumps(statuses, indent=2, sort_keys=True))
        else:
            for st in statuses:
                print(f"{st['spool']}\tstate={st['state']}\t{st['detail']}")
        return 0

    return 2


__all__ = [
    "CACHE_ENV_MAPPING",
    "COMPUTE_RUNTIME_DIRNAME",
    "DEFAULT_IDLE_EXIT_MULTINODE_S",
    "DEFAULT_IDLE_EXIT_SINGLENODE_S",
    "DEFAULT_WATCHER_STALE_S",
    "ENV_ALLOW_COLD_SPOOL",
    "ENV_ALLOW_UNDERSIZED_GANG",
    "ENV_DISABLE_SELF_RELOAD",
    "ENV_ELASTIC_POOL",
    "ENV_IDLE_EXIT_S",
    "POOL_TO_SPOOL_ROLE",
    "SESSION_LOSS_REASONS",
    "SPOOL_STANDARD_SUBDIRS",
    "SPOOL_TO_POOL_ROLE",
    "RenderedSessionScripts",
    "SessionHealthStatus",
    "SpoolJobPollResult",
    "SpoolProvenanceResult",
    "SpoolSubmission",
    "build_cache_env",
    "build_nvme_cache_setup",
    "check_session_ending",
    "default_spoolctl_path",
    "describe_compute_environment",
    "ensure_spool_subdirs",
    "install_session_scripts",
    "map_pool_role",
    "poll_spool_job",
    "project_to_modeling_v2_task",
    "render_session_scripts",
    "session_cli_main",
    "stage_compute_runtime",
    "submit_spool_job",
    "to_modeling_v2_session_specs",
    "unmap_spool_role",
    "verify_spool_provenance",
]
