# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Remote Slurm node-local spool & staging bridge.

On clusters where compute nodes do not share the control host's NFS volumes,
:class:`SlurmRemoteSpoolExecutor` bridges the control host to node-local storage
(e.g. ``/raid/tmp/perf-opt-v2``) via an optional SSH helper (``PERFOPT_SLURM_HELPER``)
or local Slurm CLI, ``sbcast``, and ``srun --jobid=<lease_id> --overlap --gres=gpu:<N>``
while enforcing key Slurm container invariants:

- Rejects any configured forbidden compute-node mount prefixes.
- Never passes ``--gres=none`` (which hides GPUs under ``ConstrainDevices=yes``).
- Preserves Slurm-inherited ``CUDA_VISIBLE_DEVICES`` and supports optional site
  ``LD_PRELOAD`` overrides via config or ``PERFOPT_NCCL_LD_PRELOAD``.
- Never deletes or overwrites protected node-local paths (such as cached model weights
  and pre-staged container images).
- Compatible with ``PerfOptimizeV2Workflow(spool_executor=...)`` via
  :meth:`SlurmRemoteSpoolExecutor.poll_job` returning :class:`JobPollResult`.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import inspect
import io
import json
import logging
import math
import os
import posixpath
import re
import secrets
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Collection, Iterator, Literal, Mapping, Sequence

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

import yaml

from ..run.orchestrator import JobPollResult
from ..spec.site_schema import (
    DEFAULT_ACCESS_POLL_INTERVAL_S,
    DEFAULT_ACCESS_TRANSIENT_RETRIES,
    DEFAULT_CONTAINER_REPO_PATH,
    MULTI_NODE_MODES,
    STORAGE_MODES,
    MultiNodeMode,
    StorageMode,
    normalize_autotuner_cache_path,
)
from .common_runtime import (
    SEED_METADATA_KEYS,
    derive_parallel_sizes_from_config,
    format_serve_parallel_flags,
    merge_serving_config_and_overlay,
    render_py_rsh_gang_bootstrap_lines,
    render_strip_outer_scheduler_env_lines,
    render_triton_local_cache_lines,
    render_unified_autotuner_cache_lines,
    render_venv_path_lines,
)
from .lease_bridge import (
    DEFAULT_HEAD_NODE_ENV,
    MAX_BROKER_STEPS,
    MIN_BROKER_STEPS,
    BrokerLeaseBackend,
    BrokerStepSpec,
    CommandOutput,
    LeaseCommandRunner,
    LeaseSpec,
    _extract_spool_script_token,
    _format_slurm_wall_time,
    _is_mount_unreachable_oserror,
    _parse_sbatch_job_id,
    _sanitize_broker_name,
    default_broker_head_node_env,
    default_slurm_helper,
    default_slurm_helper_args,
    default_slurm_python,
    is_enroot_registry_uri,
    make_slurm_runner,
    normalize_enroot_image,
    render_multistep_sbatch,
    split_helper_cmd,
)
from .overlay import CandidateOverlay, load_and_validate_overlay
from .py_rsh import DEFAULT_PY_RSH_PORT, generate_auth_token, write_token_file
from .spool_adapter import (
    COMPUTE_RUNTIME_DIRNAME,
    SpoolJobPollResult,
    check_session_ending,
    poll_spool_job,
    stage_compute_runtime,
)
from .topology import WorldSpec, plan_world_layout

logger = logging.getLogger(__name__)

ENV_REMOTE_ROOT = "PERFOPT_REMOTE_ROOT"
ENV_MOUNT_MAP = "PERFOPT_MOUNT_MAP"
ENV_CONTAINER_IMAGE = "PERFOPT_CONTAINER_IMAGE"
ENV_GOLDEN_SQSH_NFS = "PERFOPT_GOLDEN_SQSH_NFS"
ENV_GOLDEN_SQSH_SHA256 = "PERFOPT_GOLDEN_SQSH_SHA256"
ENV_MODELS_DIR_REMOTE = "PERFOPT_MODELS_DIR_REMOTE"
ENV_OFFICIAL_METADATA_NFS = "PERFOPT_OFFICIAL_METADATA_NFS"
ENV_CPM_CACHE_NFS = "PERFOPT_CPM_CACHE_NFS"
ENV_CPM_CACHE_MD5 = "PERFOPT_CPM_CACHE_MD5"
ENV_WARM_CACHE_NFS = "PERFOPT_WARM_CACHE_NFS"
ENV_NCCL_LD_PRELOAD = "PERFOPT_NCCL_LD_PRELOAD"
ENV_FORBIDDEN_COMPUTE_MOUNTS = "PERFOPT_FORBIDDEN_COMPUTE_MOUNTS"
ENV_FORBIDDEN_STAGE_PREFIXES = "PERFOPT_FORBIDDEN_STAGE_PREFIXES"

DEFAULT_REMOTE_ROOT = "/raid/tmp/perf-opt-v2"
DEFAULT_CHECKPOINT_MOUNT = "/mnt/checkpoint"
DEFAULT_CONTAINER_IMAGE = ""
DEFAULT_GOLDEN_SQSH_NFS = ""
DEFAULT_GOLDEN_SQSH_SHA256 = ""
DEFAULT_MODELS_DIR_REMOTE = ""
DEFAULT_OFFICIAL_METADATA_NFS = ""
DEFAULT_CPM_CACHE_NFS = ""
DEFAULT_CPM_CACHE_MD5 = ""
DEFAULT_WARM_CACHE_NFS = ""
DEFAULT_NCCL_LD_PRELOAD = ""
DEFAULT_OMPI_TCP_IF_EXCLUDE: str = (
    "lo,docker0,virbr0,cilium_host,cilium_net,cni0,flannel.1,kube-ipvs0,dummy0,br-,veth,ib"
)
DEFAULT_REMOTE_WORKDIR = "/workspace/TensorRT-LLM"
DEFAULT_GPUS_PER_NODE = 4
DEFAULT_EXPECTED_MODEL_SHARDS = 0
DEFAULT_POLL_INTERVAL_S: float = DEFAULT_ACCESS_POLL_INTERVAL_S
DEFAULT_TRANSIENT_RETRIES: int = DEFAULT_ACCESS_TRANSIENT_RETRIES
DEFAULT_RETRY_BASE_DELAY_S: float = 2.0
DEFAULT_SERVER_READY_TIMEOUT_S: int = 1800
DEFAULT_MULTISTEP_SERVER_PORT: int = 8000
DEFAULT_DISAGG_CTX_BASE_PORT: int = 8100
DEFAULT_DISAGG_GEN_BASE_PORT: int = 8200
DEFAULT_DISAGG_SUBAGENT_HEADER: str = "X-Dynamo-Parent-Session-ID"
DEFAULT_DISAGG_KEEP_ALIVE_TIMEOUT_S: int = 3600
DEFAULT_DISAGG_SERVER_START_TIMEOUT_S: int = 7200
DEFAULT_DISAGG_REQUEST_TIMEOUT_S: int = 7200
DEFAULT_STANDARD_JOB_WALL_S: int = 1500
DEFAULT_MAX_JOB_WALL_S: int = 13500
MAX_EXPLICIT_JOB_WALL_S: int = 21600
DEFAULT_HANDOVER_LEAD_S: int = 900
DEFAULT_JOB_TIMEOUT_S: float = 14400.0
DEFAULT_JOB_TIMEOUT_BUFFER_S: float = 900.0
DEFAULT_ORPHAN_RUNNING_GRACE_S: float = 900.0
DEFAULT_ORPHAN_WATCHER_STALE_S: float = 900.0
DEFAULT_ORPHAN_REAP_MIN_STRIKES: int = 3
DEFAULT_ORPHAN_MISSING_GRACE_S: float = 300.0
DEFAULT_ORPHAN_MISSING_MIN_STRIKES: int = 5
RC_ORPHANED_RUNNING_LEASE_LOST: int = 137
ORPHANED_RUNNING_LEASE_LOST_REASON: str = "orphaned_running_lease_lost"
JOB_DISAPPEARED_FROM_SPOOL_REASON: str = "job_disappeared_from_spool"
LONG_BENCH_DURATION_THRESHOLD_S: int = 600
LONG_BENCH_POINT_BUFFER_S: int = 1200
LONG_BENCH_STARTUP_BUFFER_S: int = 1800
MIN_SAFE_BENCH_POINT_BUFFER_S: int = 900
MIN_SAFE_BENCH_STARTUP_BUFFER_S: int = 600
_HEAVY_BENCH_DURATION_THRESHOLD_S: int = 3600
_HEAVY_BENCH_CONCURRENCY_THRESHOLD: int = 32
_HEAVY_BENCH_POINT_BUFFER_S: int = 2400
_HEAVY_BENCH_STARTUP_BUFFER_S: int = 3600
_HEAVY_MIN_SAFE_BENCH_POINT_BUFFER_S: int = 1800
_HEAVY_MIN_SAFE_BENCH_STARTUP_BUFFER_S: int = 1800
_DEFAULT_FALLBACK_MULTISTEP_WALL_S: int = 14400
_FALLBACK_MULTISTEP_WALL_BUFFER_S: int = 1800
DEFAULT_WALL_HANDOVER_MARGIN_S: int = 180
_SEED_METADATA_KEYS: frozenset[str] = SEED_METADATA_KEYS
_PY_RSH_PORT_SPAN: int = 5000
_DURATION_UNIT_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)\s*([smhd])$", re.IGNORECASE)
_DURATION_HMS_RE = re.compile(r"^(?:(\d+)-)?(\d+):(\d{1,2})(?::(\d{1,2}))?$")
DEFAULT_REQUIRED_BUILD_ARTIFACTS: tuple[str, ...] = (
    "tensorrt_llm/libs/libtensorrt_llm.so",
    "tensorrt_llm/libs/libth_common.so",
)

FORBIDDEN_COMPUTE_MOUNT_PREFIXES: tuple[str, ...] = ()
PROTECTED_REMOTE_PATHS: tuple[str, ...] = ()

_PREAUTH_TRANSIENT_PATTERNS: tuple[str, ...] = (
    "kex_exchange_identification",
    "ssh_exchange_identification",
    "banner exchange",
)
_TRANSIENT_TRANSPORT_PATTERNS: tuple[str, ...] = (
    *_PREAUTH_TRANSIENT_PATTERNS,
    "connection closed",
    "connection reset",
    "broken pipe",
    "mux_client_request_session",
)

_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DEFAULT_STEP_ARGS: tuple[str, ...] = (
    "--gpu-bind=none",
    "--cpu-bind=none",
    "--kill-on-bad-exit=1",
    "--input=none",
)

RemoteCommandRunner = Callable[..., CommandOutput]


def _env_str(name: str, default: str = "") -> str:
    return os.environ.get(name, "").strip() or default


def _env_prefix_tuple(name: str) -> tuple[str, ...]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return ()
    return tuple(p.strip() for p in raw.split(":") if p.strip())


def _normalize_cuda_arch(arch: str) -> str:
    cleaned = arch.strip()
    if cleaned.lower().startswith("sm_"):
        return cleaned[3:]
    return cleaned


def default_remote_env(
    remote_root: str = DEFAULT_REMOTE_ROOT,
    *,
    checkpoint_mount: str = DEFAULT_CHECKPOINT_MOUNT,
    ld_preload: str = "",
) -> dict[str, str]:
    """Return the default node-local container environment for remote Slurm steps."""
    cache_root = f"{remote_root.rstrip('/')}/cache"
    models_root = posixpath.dirname(checkpoint_mount.rstrip("/")) or "/mnt"
    resolved_preload = ld_preload.strip() or _env_str(ENV_NCCL_LD_PRELOAD, DEFAULT_NCCL_LD_PRELOAD)
    env: dict[str, str] = {
        "TRTLLM_CACHE_DIR": cache_root,
        "TRTLLM_DG_CACHE_DIR": f"{cache_root}/deepgemm",
        "FLASHINFER_WORKSPACE_BASE": f"{cache_root}/flashinfer",
        "FLASHINFER_WORKSPACE_DIR": f"{cache_root}/flashinfer",
        "TLLM_AUTOTUNER_CACHE_DIR": f"{cache_root}/autotuner",
        "TLLM_AUTOTUNER_CACHE_PATH": f"{cache_root}/autotuner/cache.json",
        "TRITON_CACHE_DIR": f"{cache_root}/triton",
        "PYTHONPYCACHEPREFIX": f"{cache_root}/pycache",
        "LLM_MODELS_ROOT": models_root,
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "OMPI_ALLOW_RUN_AS_ROOT": "1",
        "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": "8",
        "AIPERF_HTTP_KEEPALIVE_TIMEOUT": "4",
        "UCX_TLS": "cuda_ipc,cuda_copy,sm,self,tcp",
        "UCX_TCP_AF_PRIO": "inet",
    }
    if resolved_preload:
        env["LD_PRELOAD"] = resolved_preload
    return env


def _default_remote_mounts(
    remote_root: str = DEFAULT_REMOTE_ROOT,
    models_dir_remote: str = "",
    checkpoint_mount: str = DEFAULT_CHECKPOINT_MOUNT,
) -> tuple[str, ...]:
    root = remote_root.rstrip("/")
    mounts: list[str] = []
    if models_dir_remote.strip():
        mounts.append(f"{models_dir_remote.rstrip('/')}:{checkpoint_mount.rstrip('/')}:ro")
    mounts.extend(
        [
            f"{root}/src:{DEFAULT_REMOTE_WORKDIR}",
            f"{root}/cache:{root}/cache",
            f"{root}/spools:{root}/spools",
            f"{root}/runs:{root}/runs",
            f"{root}/stage:{root}/stage",
            f"{root}/build:{root}/build",
        ]
    )
    return tuple(mounts)


DEFAULT_REMOTE_MOUNTS: tuple[str, ...] = _default_remote_mounts()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _new_attempt_tag() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


def _norm_posix(path: str) -> str:
    return posixpath.normpath(path.strip())


def _is_under_prefix(path: str, prefix: str) -> bool:
    norm_path = _norm_posix(path)
    norm_prefix = _norm_posix(prefix)
    return norm_path == norm_prefix or norm_path.startswith(norm_prefix.rstrip("/") + "/")


def _validate_compute_host_path(
    path: str,
    *,
    label: str,
    forbidden_prefixes: Sequence[str] = (),
) -> None:
    cleaned = path.strip()
    if not cleaned or not cleaned.startswith("/"):
        raise ValueError(f"{label} must be an absolute node-local path, got {path!r}")
    for prefix in forbidden_prefixes:
        pref = prefix.strip()
        if not pref:
            continue
        if _is_under_prefix(cleaned, pref) or cleaned.startswith(pref):
            raise ValueError(
                f"{label} references {cleaned!r}, which matches forbidden compute-node "
                f"mount prefix {pref!r}"
            )


def _validate_mount_spec(mount: str, *, forbidden_prefixes: Sequence[str] = ()) -> str:
    cleaned = mount.strip()
    if not cleaned:
        raise ValueError("container mount entry must be non-empty")
    parts = cleaned.split(":")
    host_src = parts[0].strip()
    if not host_src or not host_src.startswith("/"):
        raise ValueError(f"container mount host path must be absolute: {mount!r}")
    for prefix in forbidden_prefixes:
        pref = prefix.strip()
        if not pref:
            continue
        if _is_under_prefix(host_src, pref) or host_src.startswith(pref):
            raise ValueError(
                f"forbidden compute-node container mount {mount!r}: "
                f"matches forbidden prefix {pref!r}"
            )
    return cleaned


def _validate_nfs_stage_dir(
    nfs_stage_dir: str | Path,
    *,
    forbidden_prefixes: Sequence[str] = (),
) -> Path:
    path = Path(nfs_stage_dir)
    norm = os.path.normpath(str(path))
    for prefix in forbidden_prefixes:
        pref = prefix.strip()
        if not pref:
            continue
        norm_pref = os.path.normpath(pref)
        if norm == norm_pref or norm.startswith(norm_pref.rstrip("/") + "/"):
            raise ValueError(
                f"nfs_stage_dir {norm!r} must not be under forbidden staging prefix {norm_pref!r}"
            )
    return path


def _validate_job_id(job_id: str) -> str:
    cleaned = job_id.strip()
    if not _SAFE_JOB_ID_RE.match(cleaned):
        raise ValueError(
            f"invalid job_id {job_id!r}; expected alphanumerics plus [._-], max 128 chars"
        )
    return cleaned


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _paths_overlap_protected(target: str, protected_paths: Sequence[str]) -> str | None:
    norm_target = _norm_posix(target)
    for raw_prot in protected_paths:
        if not raw_prot.strip():
            continue
        norm_prot = _norm_posix(raw_prot)
        if (
            norm_target == norm_prot
            or norm_target.startswith(norm_prot.rstrip("/") + "/")
            or norm_prot.startswith(norm_target.rstrip("/") + "/")
        ):
            return norm_prot
    return None


def _load_official_model_files(metadata_path: str) -> tuple[tuple[str, int | None], ...]:
    """Read expected ``(rfilename, size)`` pairs from an HF/model metadata JSON if present."""
    if not metadata_path:
        return ()
    path = Path(metadata_path)
    if not path.is_file():
        return ()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    raw_items: Any = None
    if isinstance(payload, Mapping):
        raw_items = payload.get("siblings")
        if not isinstance(raw_items, list):
            raw_items = payload.get("files")
    elif isinstance(payload, list):
        raw_items = payload
    if not isinstance(raw_items, list):
        return ()
    entries: list[tuple[str, int | None]] = []
    seen: set[str] = set()
    for item in raw_items:
        if isinstance(item, str):
            name = item.strip()
            size: int | None = None
        elif isinstance(item, Mapping):
            name = str(item.get("rfilename") or item.get("path") or item.get("name") or "").strip()
            raw_size = item.get("size")
            if raw_size is None and isinstance(item.get("lfs"), Mapping):
                raw_size = item["lfs"].get("size")
            size = (
                int(raw_size)
                if isinstance(raw_size, int) and not isinstance(raw_size, bool) and raw_size >= 0
                else None
            )
        else:
            continue
        if not name or name in seen:
            continue
        seen.add(name)
        entries.append((name, size))
    return tuple(entries)


def _serialize_seed_config_yaml(seed: Any) -> str:
    """Serialize a ``seed_configs`` entry (mapping or YAML file path) to serving YAML text."""
    if seed is None:
        return ""
    if isinstance(seed, (str, Path)):
        path = Path(seed)
        if path.is_file():
            try:
                raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError):
                return ""
            if isinstance(raw, Mapping):
                cleaned = {k: v for k, v in raw.items() if str(k) not in _SEED_METADATA_KEYS}
                return yaml.safe_dump(cleaned, sort_keys=True)
        return ""
    if isinstance(seed, Mapping):
        cleaned = {k: v for k, v in seed.items() if str(k) not in _SEED_METADATA_KEYS}
        return yaml.safe_dump(cleaned, sort_keys=True)
    return ""


def _parse_nonneg_duration_seconds(value: int | float | str | None) -> int | None:
    """Parse a non-negative duration (seconds, ``90m``, ``4h``, ``HH:MM:SS``, ``D-HH:MM:SS``)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        val = int(round(float(value)))
        return val if val >= 0 else None
    text = str(value).strip()
    if not text:
        return None
    try:
        num = float(text)
    except ValueError:
        pass
    else:
        val = int(round(num))
        return val if val >= 0 else None
    unit_m = _DURATION_UNIT_RE.match(text)
    if unit_m:
        qty = float(unit_m.group(1))
        unit = unit_m.group(2).lower()
        mult = {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]
        val = int(round(qty * mult))
        return val if val >= 0 else None
    hms_m = _DURATION_HMS_RE.match(text)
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


def _parse_duration_seconds(value: int | float | str | None) -> int | None:
    """Parse a positive duration into integer seconds, returning ``None`` if absent or invalid."""
    parsed = _parse_nonneg_duration_seconds(value)
    if parsed is None or parsed <= 0:
        return None
    return parsed


def _normalize_wall_s(wall_s: int | float | str) -> int | str:
    """Normalize numeric wall times to integer seconds while preserving duration strings."""
    if isinstance(wall_s, bool):
        raise ValueError("wall_s must be a positive duration, not bool")
    if isinstance(wall_s, (int, float)):
        val = int(round(float(wall_s)))
        if val <= 0:
            raise ValueError(f"wall_s must be positive, got {wall_s!r}")
        return val
    text = str(wall_s).strip()
    if not text:
        raise ValueError("wall_s must be non-empty")
    if text.isdigit():
        val = int(text)
        if val <= 0:
            raise ValueError(f"wall_s must be positive, got {wall_s!r}")
        return val
    return text


def _extract_scenario_wall_context(
    task: Any,
    config: RemoteSpoolConfig | None,
    scenario: Any,
) -> tuple[str, int]:
    """Extract ``(harness, duration_s)`` from scenario, task, or config."""
    harness = ""
    duration_s = 0

    def _inspect_scenario_obj(obj: Any) -> None:
        nonlocal harness, duration_s
        if obj is None:
            return
        if isinstance(obj, Mapping):
            if not harness:
                harness = str(obj.get("harness") or "").strip()
            hcfg = obj.get("harness_config")
            if duration_s <= 0:
                if isinstance(hcfg, Mapping):
                    duration_s = _parse_duration_seconds(hcfg.get("duration_s")) or 0
                if duration_s <= 0:
                    duration_s = _parse_duration_seconds(obj.get("duration_s")) or 0
            return
        if not harness:
            harness = str(getattr(obj, "harness", "") or "").strip()
        hcfg = getattr(obj, "harness_config", None)
        if duration_s <= 0 and hcfg is not None:
            if isinstance(hcfg, Mapping):
                duration_s = _parse_duration_seconds(hcfg.get("duration_s")) or 0
            else:
                duration_s = _parse_duration_seconds(getattr(hcfg, "duration_s", None)) or 0
        if duration_s <= 0:
            duration_s = _parse_duration_seconds(getattr(obj, "duration_s", None)) or 0

    _inspect_scenario_obj(scenario)
    if isinstance(task, Mapping):
        _inspect_scenario_obj(task.get("scenario"))
        _inspect_scenario_obj(task)
    elif task is not None:
        _inspect_scenario_obj(getattr(task, "scenario", None))
        _inspect_scenario_obj(task)
    if config is not None:
        if not harness and config.scenario_harness.strip():
            harness = config.scenario_harness.strip()
        if duration_s <= 0 and config.scenario_duration_s > 0:
            duration_s = int(config.scenario_duration_s)
    return harness.lower(), max(0, int(duration_s))


def _extract_session_wall_cap_s(
    task: Any,
    config: RemoteSpoolConfig | None,
    session_time_limit_s: int | float | str | None,
    handover_lead_s: int | float | str | None,
) -> int | None:
    """Resolve maximum automatic wall time from ``session.time_limit - handover_lead``."""
    tl_s = _parse_duration_seconds(session_time_limit_s)
    hl_s = _parse_nonneg_duration_seconds(handover_lead_s)

    def _inspect_block(block: Any) -> None:
        nonlocal tl_s, hl_s
        if not isinstance(block, Mapping):
            return
        if tl_s is None:
            tl_s = _parse_duration_seconds(block.get("time_limit"))
        if hl_s is None:
            hl_s = _parse_nonneg_duration_seconds(block.get("handover_lead"))

    if isinstance(task, Mapping):
        _inspect_block(task.get("session"))
        env_block = task.get("environment")
        if isinstance(env_block, Mapping):
            sessions = [s for s in (env_block.get("sessions") or ()) if isinstance(s, Mapping)]
            bench_sess = next(
                (
                    s
                    for s in sessions
                    if str(s.get("pool") or s.get("role") or "").strip().lower()
                    in ("bench", "gates")
                ),
                None,
            )
            chosen_sess = bench_sess or (sessions[0] if sessions else None)
            _inspect_block(chosen_sess)
            _inspect_block(env_block.get("lease"))
    elif task is not None:
        _inspect_block(getattr(task, "session", None))
        env_obj = getattr(task, "environment", None)
        if env_obj is not None:
            env_dict = env_obj.to_dict() if hasattr(env_obj, "to_dict") else None
            if isinstance(env_dict, Mapping):
                sessions = [s for s in (env_dict.get("sessions") or ()) if isinstance(s, Mapping)]
                chosen_sess = sessions[0] if sessions else None
                _inspect_block(chosen_sess)
                _inspect_block(env_dict.get("lease"))

    if config is not None:
        if tl_s is None and config.session_time_limit_s is not None:
            tl_s = _parse_duration_seconds(config.session_time_limit_s)
        if hl_s is None and config.session_handover_lead_s is not None:
            hl_s = _parse_nonneg_duration_seconds(config.session_handover_lead_s)

    if tl_s is None:
        return None
    lead = DEFAULT_HANDOVER_LEAD_S if hl_s is None else hl_s
    return max(600, tl_s - lead) if tl_s > lead else max(600, tl_s)


def _extract_max_lease_wall_s(
    task: Any,
    config: RemoteSpoolConfig | None,
    session_time_limit_s: int | float | str | None = None,
) -> int | None:
    """Resolve raw lease ``time_limit`` in seconds from task/session/lease/config."""
    tl_s = _parse_duration_seconds(session_time_limit_s)

    def _inspect_block(block: Any) -> None:
        nonlocal tl_s
        if not isinstance(block, Mapping):
            return
        if tl_s is None:
            tl_s = _parse_duration_seconds(block.get("time_limit"))

    if isinstance(task, Mapping):
        _inspect_block(task.get("session"))
        env_block = task.get("environment")
        if isinstance(env_block, Mapping):
            sessions = [s for s in (env_block.get("sessions") or ()) if isinstance(s, Mapping)]
            bench_sess = next(
                (
                    s
                    for s in sessions
                    if str(s.get("pool") or s.get("role") or "").strip().lower()
                    in ("bench", "gates")
                ),
                None,
            )
            chosen_sess = bench_sess or (sessions[0] if sessions else None)
            _inspect_block(chosen_sess)
            _inspect_block(env_block.get("lease"))
    elif task is not None:
        _inspect_block(getattr(task, "session", None))
        env_obj = getattr(task, "environment", None)
        if env_obj is not None:
            env_dict = env_obj.to_dict() if hasattr(env_obj, "to_dict") else None
            if isinstance(env_dict, Mapping):
                sessions = [s for s in (env_dict.get("sessions") or ()) if isinstance(s, Mapping)]
                bench_sess = next(
                    (
                        s
                        for s in sessions
                        if str(s.get("pool") or s.get("role") or "").strip().lower()
                        in ("bench", "gates")
                    ),
                    None,
                )
                chosen_sess = bench_sess or (sessions[0] if sessions else None)
                _inspect_block(chosen_sess)
                _inspect_block(env_dict.get("lease"))

    if config is not None and tl_s is None and config.session_time_limit_s is not None:
        tl_s = _parse_duration_seconds(config.session_time_limit_s)

    return tl_s


def assess_wall_time_budget(
    wall_s: int,
    lease_remaining_s: float | None,
    *,
    num_points: int = 1,
    single_point_wall_s: int | None = None,
    wall_for_points: Callable[[int], int] | None = None,
) -> dict[str, Any]:
    """Assess whether ``wall_s`` fits inside ``lease_remaining_s`` without truncating."""
    pts = max(1, int(num_points))
    if lease_remaining_s is None:
        return {
            "fits": True,
            "wall_s": int(wall_s),
            "lease_remaining_s": None,
            "recommended_points_per_job": pts,
            "should_split": False,
            "warning": "",
        }
    rem = float(lease_remaining_s)
    if wall_s <= rem:
        return {
            "fits": True,
            "wall_s": int(wall_s),
            "lease_remaining_s": rem,
            "recommended_points_per_job": pts,
            "should_split": False,
            "warning": "",
        }

    if pts > 1:
        best_fit = 0
        if wall_for_points is not None:
            for k in range(pts - 1, 0, -1):
                if wall_for_points(k) <= rem:
                    best_fit = k
                    break
        elif single_point_wall_s is not None and single_point_wall_s <= rem:
            best_fit = 1
        if best_fit >= 1:
            return {
                "fits": False,
                "wall_s": int(wall_s),
                "lease_remaining_s": rem,
                "recommended_points_per_job": best_fit,
                "should_split": True,
                "warning": (
                    f"requested wall_s={int(wall_s)}s for {pts} points exceeds "
                    f"lease_remaining_s={int(rem)}s; splitting into batches of "
                    f"{best_fit} point(s) per job instead of truncating"
                ),
            }

    return {
        "fits": False,
        "wall_s": int(wall_s),
        "lease_remaining_s": rem,
        "recommended_points_per_job": 1,
        "should_split": False,
        "warning": (
            f"requested wall_s={int(wall_s)}s exceeds lease_remaining_s={int(rem)}s; "
            f"preserving full wall_s={int(wall_s)}s (renew or hand over lease before running)"
        ),
    }


def _extract_max_concurrency(
    sweep_points: Sequence[Mapping[str, Any]] | None,
) -> int | None:
    """Return the maximum positive integer concurrency across ``sweep_points``, or ``None``."""
    if not sweep_points:
        return None
    best: int | None = None
    for pt in sweep_points:
        if not isinstance(pt, Mapping):
            continue
        raw = pt.get("concurrency")
        if raw is None or isinstance(raw, bool):
            continue
        try:
            val = int(raw)
        except (TypeError, ValueError):
            continue
        if val > 0 and (best is None or val > best):
            best = val
    return best


def _resolve_job_wall_bounds(
    task: Any,
    *,
    duration_s: int | float | None = None,
    num_points: int = 1,
    remaining_s: float | None = None,
    max_lease_wall_s: int | float | None = None,
    handover_margin_s: int = DEFAULT_WALL_HANDOVER_MARGIN_S,
    config: RemoteSpoolConfig | None = None,
    scenario: Any = None,
    default_wall_s: int = DEFAULT_STANDARD_JOB_WALL_S,
    session_time_limit_s: int | float | str | None = None,
    handover_lead_s: int | float | str | None = None,
    apply_bench_duration_floor: bool = True,
    est_minutes_scale: float = 1.0,
    deployment: str = "",
    max_concurrency: int | None = None,
) -> tuple[int, int, int, str]:
    """Compute ``(chosen_wall_s, preferred_wall_s, min_safe_wall_s, advisory)``.

    Adapts ``chosen_wall_s`` to ``int(remaining_s - handover_margin_s)`` when the live
    lease has ``min_safe_wall_s + handover_margin_s <= remaining_s < preferred_wall_s +
    handover_margin_s``. When ``remaining_s`` falls below the safe floor, preserves
    ``preferred_wall_s`` for a successor lease instead of truncating.
    """
    pts = max(1, int(num_points or 1))
    margin = max(0, int(handover_margin_s))

    est_min: Any = None
    if isinstance(task, Mapping):
        res_block = task.get("resources")
        if isinstance(res_block, Mapping) and res_block.get("est_minutes") is not None:
            est_min = res_block.get("est_minutes")
        elif task.get("est_minutes") is not None:
            est_min = task.get("est_minutes")
    elif task is not None and hasattr(task, "est_minutes"):
        est_min = getattr(task, "est_minutes", None)

    est_s: int | None = None
    if isinstance(est_min, (int, float)) and not isinstance(est_min, bool) and est_min > 0:
        scale = max(0.05, float(est_minutes_scale))
        est_s = max(600, int(round(float(est_min) * 60.0 * scale)))

    harness, extracted_duration_s = _extract_scenario_wall_context(task, config, scenario)
    if duration_s is not None and not isinstance(duration_s, bool):
        eff_duration_s = max(0, int(round(float(duration_s))))
    else:
        eff_duration_s = extracted_duration_s

    eff_deployment = str(deployment or "").strip().lower()
    if not eff_deployment and task is not None:
        eff_deployment = str(_extract_attr_or_key(task, "deployment") or "").strip().lower()
        if not eff_deployment and isinstance(_extract_attr_or_key(task, "disagg_spec"), Mapping):
            eff_deployment = "disagg"

    eff_max_conc: int | None = None
    if max_concurrency is not None and not isinstance(max_concurrency, bool):
        try:
            conc_val = int(max_concurrency)
        except (TypeError, ValueError):
            conc_val = 0
        if conc_val > 0:
            eff_max_conc = conc_val

    is_heavy_long_bench = (
        apply_bench_duration_floor
        and eff_duration_s >= _HEAVY_BENCH_DURATION_THRESHOLD_S
        and (
            eff_deployment == "disagg"
            or (eff_max_conc is not None and eff_max_conc >= _HEAVY_BENCH_CONCURRENCY_THRESHOLD)
        )
    )

    is_long_bench = apply_bench_duration_floor and (
        harness == "aiperf_agentx" or eff_duration_s >= LONG_BENCH_DURATION_THRESHOLD_S
    )
    bench_floor_s = 0
    if is_long_bench:
        floor_dur = eff_duration_s if eff_duration_s > 0 else 180
        bench_floor_s = int(
            pts * (floor_dur + LONG_BENCH_POINT_BUFFER_S) + LONG_BENCH_STARTUP_BUFFER_S
        )
    if is_heavy_long_bench:
        heavy_preferred_floor_s = int(
            pts * (eff_duration_s + _HEAVY_BENCH_POINT_BUFFER_S) + _HEAVY_BENCH_STARTUP_BUFFER_S
        )
        bench_floor_s = max(bench_floor_s, heavy_preferred_floor_s)

    session_cap_s = _extract_session_wall_cap_s(task, config, session_time_limit_s, handover_lead_s)
    auto_cap_s = session_cap_s if session_cap_s is not None else DEFAULT_MAX_JOB_WALL_S
    base_wall_s = est_s if est_s is not None else int(default_wall_s)
    capped_base_s = min(base_wall_s, auto_cap_s)
    preferred_wall_s = max(capped_base_s, bench_floor_s)

    if apply_bench_duration_floor and eff_duration_s >= LONG_BENCH_DURATION_THRESHOLD_S:
        min_safe_wall_s = int(
            pts * (eff_duration_s + MIN_SAFE_BENCH_POINT_BUFFER_S) + MIN_SAFE_BENCH_STARTUP_BUFFER_S
        )
        if is_heavy_long_bench:
            heavy_min_safe_floor_s = int(
                pts * (eff_duration_s + _HEAVY_MIN_SAFE_BENCH_POINT_BUFFER_S)
                + _HEAVY_MIN_SAFE_BENCH_STARTUP_BUFFER_S
            )
            min_safe_wall_s = max(min_safe_wall_s, heavy_min_safe_floor_s)
        if preferred_wall_s < min_safe_wall_s:
            preferred_wall_s = min_safe_wall_s
    else:
        min_safe_wall_s = min(preferred_wall_s, max(300, int(preferred_wall_s * 0.7)))

    advisories: list[str] = []
    chosen_wall_s = preferred_wall_s

    if remaining_s is not None and not isinstance(remaining_s, bool):
        rem = float(remaining_s)
        if rem >= preferred_wall_s + margin:
            chosen_wall_s = preferred_wall_s
        elif rem >= min_safe_wall_s + margin:
            chosen_wall_s = int(rem - margin)
            advisories.append(
                f"adapted wall_s from preferred {preferred_wall_s}s to {chosen_wall_s}s "
                f"to fit lease remaining_s={int(rem)}s "
                f"(min_safe={min_safe_wall_s}s, margin={margin}s)"
            )
        else:
            chosen_wall_s = preferred_wall_s
            advisories.append(
                f"lease remaining_s={int(rem)}s is below min_safe_wall_s + handover_margin_s "
                f"({min_safe_wall_s}s + {margin}s = {min_safe_wall_s + margin}s); "
                f"preserving full wall_s={preferred_wall_s}s for successor lease"
            )

    eff_max_lease_s = (
        int(round(float(max_lease_wall_s)))
        if max_lease_wall_s is not None and not isinstance(max_lease_wall_s, bool)
        else _extract_max_lease_wall_s(task, config, session_time_limit_s)
    )
    if eff_max_lease_s is not None and eff_max_lease_s > 0:
        min_needed_lease_s = min_safe_wall_s + margin
        if min_needed_lease_s > eff_max_lease_s:
            advisories.append(
                f"min_safe_wall_s + handover_margin_s ({min_needed_lease_s}s) exceeds "
                f"max_lease_wall_s ({eff_max_lease_s}s); switch to a longer QoS/lease "
                f"time_limit or split sweep points"
            )

    return chosen_wall_s, preferred_wall_s, min_safe_wall_s, "; ".join(advisories)


def _resolve_job_wall_s(
    task: Any,
    explicit_wall_s: int | float | str | None,
    *,
    default_wall_s: int = DEFAULT_STANDARD_JOB_WALL_S,
    config: RemoteSpoolConfig | None = None,
    scenario: Any = None,
    num_points: int | None = None,
    session_time_limit_s: int | float | str | None = None,
    handover_lead_s: int | float | str | None = None,
    lease_remaining_s: int | float | None = None,
    apply_bench_duration_floor: bool = True,
    est_minutes_scale: float = 1.0,
    deployment: str = "",
    max_concurrency: int | None = None,
) -> int | str:
    """Resolve an explicit ``wall_s`` supporting long AgentX runs and session limits."""
    session_cap_s = _extract_session_wall_cap_s(task, config, session_time_limit_s, handover_lead_s)

    raw_explicit = explicit_wall_s
    if raw_explicit is None:
        if isinstance(task, Mapping):
            res_block = task.get("resources")
            if isinstance(res_block, Mapping) and res_block.get("wall_s") is not None:
                raw_explicit = res_block.get("wall_s")
            elif task.get("wall_s") is not None:
                raw_explicit = task.get("wall_s")
        elif hasattr(task, "wall_s") and getattr(task, "wall_s", None) is not None:
            raw_explicit = getattr(task, "wall_s")

    if raw_explicit is not None:
        normalized = _normalize_wall_s(raw_explicit)
        if isinstance(normalized, int):
            explicit_cap = max(MAX_EXPLICIT_JOB_WALL_S, session_cap_s or 0)
            resolved_explicit = min(normalized, explicit_cap)
            if lease_remaining_s is not None and resolved_explicit > float(lease_remaining_s):
                logger.warning(
                    "explicit wall_s=%ss exceeds lease_remaining_s=%ss; preserving full wall_s",
                    resolved_explicit,
                    int(lease_remaining_s),
                )
            return resolved_explicit
        return normalized

    points = num_points
    if points is None and isinstance(task, Mapping):
        raw_pts = task.get("num_points")
        if isinstance(raw_pts, int) and not isinstance(raw_pts, bool) and raw_pts > 0:
            points = raw_pts
        elif isinstance(task.get("sweep_points"), (list, tuple)) and task["sweep_points"]:
            points = len(task["sweep_points"])
    eff_points = max(1, int(points or 1))

    chosen_wall_s, _preferred_wall_s, _min_safe_wall_s, advisory = _resolve_job_wall_bounds(
        task,
        duration_s=None,
        num_points=eff_points,
        remaining_s=float(lease_remaining_s) if lease_remaining_s is not None else None,
        max_lease_wall_s=_extract_max_lease_wall_s(task, config, session_time_limit_s),
        config=config,
        scenario=scenario,
        default_wall_s=default_wall_s,
        session_time_limit_s=session_time_limit_s,
        handover_lead_s=handover_lead_s,
        apply_bench_duration_floor=apply_bench_duration_floor,
        est_minutes_scale=est_minutes_scale,
        deployment=deployment,
        max_concurrency=max_concurrency,
    )
    if advisory:
        logger.warning("%s", advisory)
    return chosen_wall_s


def _derive_src_remote_dir(mounts: Sequence[str], container_repo_path: str) -> str:
    """Return the host source directory mapped to ``container_repo_path`` in ``mounts``."""
    norm_repo = _norm_posix(container_repo_path or DEFAULT_REMOTE_WORKDIR)
    for mount in mounts:
        if not isinstance(mount, str) or not mount.strip():
            continue
        parts = mount.strip().split(":")
        src = _norm_posix(parts[0])
        dst = _norm_posix(parts[1]) if len(parts) >= 2 and parts[1].strip() else src
        if dst == norm_repo and src.startswith("/"):
            return src
    return ""


def _is_preauth_transport_error(result: RemoteCommandResult) -> bool:
    if result.returncode == 0:
        return False
    combined = f"{result.stderr}\n{result.stdout}".lower()
    return any(pat in combined for pat in _PREAUTH_TRANSIENT_PATTERNS)


def _is_transient_transport_error(result: RemoteCommandResult) -> bool:
    if result.returncode == 0:
        return False
    combined = f"{result.stderr}\n{result.stdout}".lower()
    return any(pat in combined for pat in _TRANSIENT_TRANSPORT_PATTERNS)


def _render_env_exports(env: Mapping[str, str]) -> list[str]:
    lines: list[str] = []
    for key, val in sorted(env.items()):
        name = str(key).strip()
        if not name:
            continue
        if not _SAFE_ENV_KEY_RE.match(name):
            raise ValueError(f"invalid environment variable name: {key!r}")
        if name == "CUDA_VISIBLE_DEVICES":
            raise ValueError(
                "refusing to hardcode CUDA_VISIBLE_DEVICES; preserve Slurm-assigned GPU indices"
            )
        lines.append(f"export {name}={shlex.quote(str(val))}")
    return lines


def _render_env_exports_with_pythonpath(
    env: Mapping[str, str],
    *,
    prepend_pythonpath: str = "",
) -> list[str]:
    """Render env exports while ensuring ``prepend_pythonpath`` leads ``PYTHONPATH``."""
    mutable = dict(env)
    existing_pp = str(mutable.pop("PYTHONPATH", "") or "").strip()
    lines = _render_env_exports(mutable)
    lead = prepend_pythonpath.strip()
    if lead:
        parts: list[str] = [lead]
        for entry in existing_pp.split(":"):
            cleaned = entry.strip()
            if cleaned and cleaned not in parts:
                parts.append(cleaned)
        joined = ":".join(parts)
        lines.append(f'export PYTHONPATH={shlex.quote(joined)}"${{PYTHONPATH:+:$PYTHONPATH}}"')
    elif existing_pp:
        lines.append(f'export PYTHONPATH={shlex.quote(existing_pp)}"${{PYTHONPATH:+:$PYTHONPATH}}"')
    return lines


def _safe_extract_tar_gz(archive_path: Path, dest_dir: Path) -> list[Path]:
    """Extract a ``.tar.gz`` archive into ``dest_dir`` rejecting path traversal entries."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with tarfile.open(archive_path, "r:gz") as tf:
        members = tf.getmembers()
        for member in members:
            name = member.name
            if name in ("", "."):
                continue
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError(f"unsafe archive member path rejected: {name!r}")
            target = (dest_root / name).resolve()
            if target != dest_root and dest_root not in target.parents:
                raise ValueError(f"archive member escapes destination directory: {name!r}")
            if member.issym() or member.islnk():
                link_target = Path(member.linkname)
                if link_target.is_absolute():
                    raise ValueError(f"unsafe absolute link in archive rejected: {name!r}")
                resolved_link = (target.parent / link_target).resolve()
                if resolved_link != dest_root and dest_root not in resolved_link.parents:
                    raise ValueError(f"archive link escapes destination directory: {name!r}")
        for member in members:
            if member.name in ("", "."):
                continue
            if hasattr(tarfile, "data_filter"):
                tf.extract(member, path=dest_root, set_attrs=False, filter="data")
            else:
                tf.extract(member, path=dest_root, set_attrs=False)
            if member.isfile():
                extracted.append(dest_root / member.name)
    return extracted


def _runner_accepts_param(runner: RemoteCommandRunner, param_name: str) -> bool:
    try:
        sig = inspect.signature(runner)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == param_name:
            return True
    return False


def _runner_accepts_timeout(runner: RemoteCommandRunner) -> bool:
    return _runner_accepts_param(runner, "timeout_s")


def make_slurm_remote_runner(
    *,
    helper_path: str | Path | None = None,
    python_bin: str | Path | None = None,
    target: str = "login",
    default_timeout_s: int = 120,
    helper_extra_args: Sequence[str] | None = None,
    helper_cmd: Sequence[str] | None = None,
) -> RemoteCommandRunner:
    """Create a timeout-aware runner via an optional SSH helper or local Slurm CLI.

    When ``helper_path`` (or ``PERFOPT_SLURM_HELPER`` or ``helper_cmd``) is configured,
    remote commands are executed via ``<helper_prefix...> exec [helper_extra_args...]
    --target <target> --timeout-seconds <N> -- ...``. Otherwise commands are invoked
    directly on the local Slurm host.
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
            env_py = _env_str("PERFOPT_SLURM_PYTHON", "")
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

    def _run(
        remote_argv: Sequence[str],
        *,
        timeout_s: int | None = None,
        stdin_bytes: bytes | None = None,
    ) -> CommandOutput:
        eff_timeout = max(5, int(default_timeout_s if timeout_s is None else timeout_s))
        if helper_prefix:
            cmd = [
                *helper_prefix,
                "exec",
                *merged_extra,
                *([] if has_target_flag else ["--target", target]),
                "--timeout-seconds",
                str(eff_timeout),
                "--",
                *(str(arg) for arg in remote_argv),
            ]
        else:
            cmd = [str(arg) for arg in remote_argv]
        try:
            if stdin_bytes is not None:
                proc_bin = subprocess.run(
                    cmd,
                    input=stdin_bytes,
                    capture_output=True,
                    timeout=eff_timeout + 10,
                    check=False,
                )
                return CommandOutput(
                    returncode=proc_bin.returncode,
                    stdout=proc_bin.stdout.decode("utf-8", errors="replace"),
                    stderr=proc_bin.stderr.decode("utf-8", errors="replace"),
                )
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=eff_timeout + 10,
                check=False,
            )
            return CommandOutput(
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        except subprocess.TimeoutExpired:
            return CommandOutput(
                returncode=124,
                stdout="",
                stderr="remote slurm command timed out",
            )
        except OSError as exc:
            return CommandOutput(returncode=2, stdout="", stderr=str(exc))

    return _run


def _mounts_cover_writable(entries: Sequence[str], path: str) -> bool:
    """Return True if an existing writable ``src:dst`` mount covers ``path`` at the same path."""
    norm_target = _norm_posix(path)
    for spec in entries:
        parts = spec.strip().split(":")
        if not parts or not parts[0].strip():
            continue
        opts = parts[2].strip().split(",") if len(parts) >= 3 else []
        if "ro" in opts:
            continue
        src = _norm_posix(parts[0])
        dst = _norm_posix(parts[1]) if len(parts) >= 2 and parts[1].strip() else src
        if src == dst and _is_under_prefix(norm_target, src):
            return True
    return False


def _mounts_cover_writable_any_target(entries: Sequence[str], path: str) -> bool:
    """Return True if any writable ``src[:dst[:opts]]`` mount covers ``path``."""
    norm_target = _norm_posix(path)
    for spec in entries:
        parts = spec.strip().split(":")
        if not parts or not parts[0].strip():
            continue
        opts = parts[2].strip().split(",") if len(parts) >= 3 else []
        if "ro" in opts:
            continue
        src = _norm_posix(parts[0])
        if _is_under_prefix(norm_target, src):
            return True
    return False


_NETWORK_OR_FUSE_FSTYPES: frozenset[str] = frozenset(
    {
        "9p",
        "ceph",
        "cifs",
        "fuse.ceph",
        "fuse.gcsfuse",
        "fuse.glusterfs",
        "fuse.rclone",
        "fuse.s3fs",
        "fuse.sshfs",
        "glusterfs",
        "gpfs",
        "lustre",
        "nfs",
        "nfs4",
        "smb3",
        "smbfs",
        "sshfs",
    }
)


def _mount_fstype_for_path(path: Path) -> str:
    """Return the lowercased filesystem type for ``path`` from ``/proc/mounts`` (or ``""``)."""
    try:
        resolved = str(path.resolve())
        proc_mounts = Path("/proc/mounts")
        if not proc_mounts.is_file():
            return ""
        best_len = -1
        best_fstype = ""
        for raw_line in proc_mounts.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = raw_line.split()
            if len(parts) < 3:
                continue
            mnt = parts[1].replace("\\040", " ")
            fstype = parts[2].lower()
            if _is_under_prefix(resolved, mnt) and len(mnt) > best_len:
                best_len = len(mnt)
                best_fstype = fstype
        return best_fstype
    except OSError:
        return ""


def _is_sshfs_path(path: Path) -> bool:
    """Return True when ``path`` resides on an ``sshfs`` FUSE mount according to ``/proc/mounts``."""
    return "sshfs" in _mount_fstype_for_path(path)


def _is_network_or_fuse_mount(path: Path) -> bool:
    """Return True when ``path`` resides on a FUSE or network/shared filesystem mount."""
    fstype = _mount_fstype_for_path(path)
    if not fstype:
        return False
    return fstype in _NETWORK_OR_FUSE_FSTYPES or fstype.startswith("fuse.") or "sshfs" in fstype


_BASELINE_COMPILED_ARTIFACT_DIRS: tuple[str, ...] = (
    "tensorrt_llm/libs",
    "tensorrt_llm/bin",
    "tensorrt_llm/include",
    "tensorrt_llm/bindings",
    "tensorrt_llm/flash_mla",
    "tensorrt_llm/deep_gemm",
    "tensorrt_llm/deep_ep",
    "3rdparty/fmha_sm100",
    "3rdparty/nccl_extensions",
    "cpp/build",
)

_DELTA_MAX_CHANGED_FILES: int = 200
_STALE_STAGE_TMP_MAX_AGE_S: float = 600.0
_STAGE_LOCKS_GUARD = threading.Lock()
_STAGE_LOCKS: dict[str, threading.Lock] = {}
_STAGE_TMP_ENTRY_RE = re.compile(r"^\.(?:(?:src|delta|old)-)?([0-9a-fA-F]{7,40})\..+")


def _get_stage_lock(stage_dir: Path, short_sha: str) -> threading.Lock:
    """Return the process-wide threading lock keyed by ``(realpath(stage_dir), short_sha)``."""
    try:
        root_key = os.path.realpath(str(stage_dir))
    except OSError:
        root_key = os.path.abspath(str(stage_dir))
    key = f"{root_key}:{short_sha}"
    with _STAGE_LOCKS_GUARD:
        lock = _STAGE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _STAGE_LOCKS[key] = lock
        return lock


@contextmanager
def _acquire_stage_commit_lock(local_stage_dir: Path, short_sha: str) -> Iterator[None]:
    """Acquire both in-process and cross-process locks for ``(local_stage_dir, short_sha)``."""
    thread_lock = _get_stage_lock(local_stage_dir, short_sha)
    with thread_lock:
        local_stage_dir.mkdir(parents=True, exist_ok=True)
        if fcntl is None:
            yield
            return
        lock_file = local_stage_dir / f".lock-{short_sha}"
        fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _cleanup_stale_stage_tmp_entries(
    local_stage_dir: Path,
    *,
    short_sha: str | None = None,
    max_age_s: float = _STALE_STAGE_TMP_MAX_AGE_S,
    holding_lock_for_sha: str | None = None,
    now: float | None = None,
) -> list[Path]:
    """Safely remove stale temporary staging entries when their per-commit lock is not held."""
    if not local_stage_dir.is_dir():
        return []
    now_ts = time.time() if now is None else float(now)
    removed: list[Path] = []
    try:
        entries = list(local_stage_dir.iterdir())
    except OSError:
        return []

    for entry in entries:
        name = entry.name
        if not name.startswith(".") or name.startswith(".lock-") or name.startswith(".unpack-"):
            continue
        match = _STAGE_TMP_ENTRY_RE.match(name)
        if not match:
            continue
        entry_sha = match.group(1)
        if short_sha is not None and entry_sha != short_sha:
            continue
        if not (name.endswith(".tmp") or name.startswith(".old-")):
            continue
        try:
            age = now_ts - entry.stat(follow_symlinks=False).st_mtime
        except OSError:
            continue
        if age < max_age_s:
            continue

        lock_fd: int | None = None
        if holding_lock_for_sha != entry_sha and fcntl is not None:
            lock_file = local_stage_dir / f".lock-{entry_sha}"
            try:
                lock_fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o644)
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                if lock_fd is not None:
                    try:
                        os.close(lock_fd)
                    except OSError:
                        pass
                continue
        try:
            if entry.is_symlink() or entry.is_file():
                entry.unlink(missing_ok=True)
            elif entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            if not entry.exists() and not entry.is_symlink():
                removed.append(entry)
        except OSError:
            pass
        finally:
            if lock_fd is not None:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    os.close(lock_fd)
                except OSError:
                    pass
    return removed


def _read_local_base_commit_sha(base_local: Path) -> str:
    """Read a baseline commit SHA from ``.staged_commit_sha`` or ``.git/HEAD`` using tiny reads."""
    marker = base_local / ".staged_commit_sha"
    try:
        if marker.is_file():
            val = marker.read_text(encoding="utf-8", errors="replace").strip()
            if val:
                return val
    except OSError:
        pass
    git_head = base_local / ".git" / "HEAD"
    try:
        if git_head.is_file():
            head_text = git_head.read_text(encoding="utf-8", errors="replace").strip()
            if head_text.startswith("ref: "):
                ref_rel = head_text[len("ref: ") :].strip()
                ref_file = base_local / ".git" / ref_rel
                if ref_file.is_file():
                    ref_val = ref_file.read_text(encoding="utf-8", errors="replace").strip()
                    if re.fullmatch(r"[0-9a-fA-F]{40}", ref_val):
                        return ref_val
            elif re.fullmatch(r"[0-9a-fA-F]{40}", head_text):
                return head_text
    except OSError:
        pass
    return ""


def _copy_file_atomic_stream(src: Path, dst: Path, *, chunk_size: int = 1 << 20) -> None:
    """Stream-copy ``src`` into ``dst`` via an atomic temp file in ``dst.parent``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with src.open("rb") as src_h, tmp.open("wb") as dst_h:
            while True:
                buf = src_h.read(chunk_size)
                if not buf:
                    break
                dst_h.write(buf)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def _compute_git_delta_files(
    repo: Path,
    base_sha: str,
    full_sha: str,
    *,
    max_changed_files: int = _DELTA_MAX_CHANGED_FILES,
) -> tuple[list[str], list[str]] | None:
    """Return ``(changed_files, deleted_files)`` if ``base_sha`` is a valid ancestor with small diff."""
    clean_base = base_sha.strip()
    if not clean_base:
        return None
    ancestor_proc = subprocess.run(
        [
            "git",
            "--no-optional-locks",
            "-C",
            str(repo),
            "merge-base",
            "--is-ancestor",
            clean_base,
            full_sha,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if ancestor_proc.returncode != 0:
        return None

    diff_proc = subprocess.run(
        [
            "git",
            "--no-optional-locks",
            "-C",
            str(repo),
            "diff",
            "--name-status",
            "--no-renames",
            "-z",
            clean_base,
            full_sha,
        ],
        capture_output=True,
        check=False,
    )
    if diff_proc.returncode != 0:
        return None

    raw_tokens = [tok for tok in diff_proc.stdout.split(b"\x00") if tok]
    if len(raw_tokens) % 2 != 0:
        return None

    changed_files: list[str] = []
    deleted_files: list[str] = []
    for idx in range(0, len(raw_tokens), 2):
        status = raw_tokens[idx].decode("utf-8", errors="replace").strip()
        rel_path = raw_tokens[idx + 1].decode("utf-8", errors="replace").strip()
        if not rel_path or rel_path.startswith("/") or ".." in Path(rel_path).parts:
            return None
        if status == "D":
            deleted_files.append(rel_path)
        elif status in ("A", "M", "T"):
            changed_files.append(rel_path)
        else:
            return None

    if len(changed_files) + len(deleted_files) > max_changed_files:
        return None
    return changed_files, deleted_files


_COMPUTE_STAGE_UNPACK_PY = """\
import fcntl, hashlib, json, os, shutil, socket, subprocess, sys, tarfile, uuid
from pathlib import Path

stage_dir = Path(sys.argv[1])
target_dir = Path(sys.argv[2])
commit_sha = sys.argv[3].strip()
default_base_dir = sys.argv[4].strip()
link_baseline = sys.argv[5] == "1"
baseline_dirs = [d for d in sys.argv[6].split(",") if d]
short_sha = commit_sha[:12] if commit_sha else target_dir.name


def _marker_matches(path: Path) -> bool:
    marker = path / ".staged_commit_sha"
    if not marker.is_file():
        return False
    try:
        val = marker.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return False
    if not commit_sha:
        return bool(val)
    return val == commit_sha or val.startswith(commit_sha) or commit_sha.startswith(val)


if target_dir.is_dir() and _marker_matches(target_dir):
    sys.exit(0)

stage_dir.mkdir(parents=True, exist_ok=True)
lock_path = stage_dir / f".unpack-{short_sha}.lock"
lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
try:
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    if target_dir.is_dir() and _marker_matches(target_dir):
        sys.exit(0)

    def _sha256_file(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def _safe_extract(archive: Path, dest: Path, *, use_tar_cli: bool = False) -> None:
        if use_tar_cli:
            try:
                proc = subprocess.run(
                    ["tar", "-xzf", str(archive), "-C", str(dest)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode == 0:
                    return
            except FileNotFoundError:
                pass
        dest_real = dest.resolve()
        with tarfile.open(archive, "r:gz") as tf:
            for m in tf.getmembers():
                name = m.name[2:] if m.name.startswith("./") else m.name
                if not name or name == ".":
                    continue
                rel_p = Path(name)
                if rel_p.is_absolute() or ".." in rel_p.parts:
                    raise RuntimeError(f"unsafe archive member path: {m.name!r}")
                out_p = dest / rel_p
                if not m.isdir() and (out_p.exists() or out_p.is_symlink()):
                    if out_p.is_dir() and not out_p.is_symlink():
                        shutil.rmtree(out_p)
                    else:
                        out_p.unlink()
                if m.isdir():
                    out_p.mkdir(parents=True, exist_ok=True)
                elif m.issym():
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    os.symlink(m.linkname, out_p)
                elif m.islnk():
                    lnk_name = m.linkname[2:] if m.linkname.startswith("./") else m.linkname
                    target_lnk = (dest / Path(lnk_name)).resolve()
                    if target_lnk != dest_real and dest_real not in target_lnk.parents:
                        raise RuntimeError(f"unsafe hardlink in archive: {m.linkname!r}")
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    os.link(target_lnk, out_p)
                elif m.isfile():
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    src_f = tf.extractfile(m)
                    if src_f is not None:
                        with src_f, out_p.open("wb") as dst_f:
                            shutil.copyfileobj(src_f, dst_f)
                        os.chmod(out_p, m.mode & 0o777)

    def _link_artifacts(dst_root: Path, base_root: Path) -> None:
        if not link_baseline or not base_root.is_dir():
            return
        try:
            if base_root.resolve() == dst_root.resolve():
                return
        except OSError:
            pass

        def _ensure_link(rel_posix: str) -> None:
            dst = dst_root / rel_posix
            if dst.exists() or dst.is_symlink():
                return
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(str(base_root / rel_posix), dst)

        def _merge_dir(rel_dir: str) -> None:
            sdir = base_root / rel_dir
            if not (sdir.exists() or sdir.is_symlink()):
                return
            ddir = dst_root / rel_dir
            if not (ddir.exists() or ddir.is_symlink()):
                _ensure_link(rel_dir)
                return
            if not sdir.is_dir() or not ddir.is_dir() or ddir.is_symlink():
                return
            for entry in sorted(sdir.iterdir(), key=lambda p: p.name):
                en = entry.name
                if en in ("__pycache__", ".git") or en.endswith((".pyc", ".pyo")):
                    continue
                child_rel = f"{rel_dir}/{en}"
                child_dst = dst_root / child_rel
                if not (child_dst.exists() or child_dst.is_symlink()):
                    _ensure_link(child_rel)
                elif (
                    entry.is_dir()
                    and not entry.is_symlink()
                    and child_dst.is_dir()
                    and not child_dst.is_symlink()
                ):
                    _merge_dir(child_rel)

        for rdir in baseline_dirs:
            _merge_dir(rdir)
        bpkg = base_root / "tensorrt_llm"
        if bpkg.is_dir():
            for entry in sorted(bpkg.iterdir(), key=lambda p: p.name):
                en = entry.name
                if entry.is_dir() and not entry.is_symlink():
                    continue
                if en.endswith((".so", ".pyi")) or ".so." in en:
                    _ensure_link(f"tensorrt_llm/{en}")

    host_tag = (
        "".join(c if c.isalnum() or c in ".-_" else "_" for c in socket.gethostname())[:32]
        or "node"
    )
    tmp_dir = stage_dir / f".{short_sha}.tmp.{host_tag}.{os.getpid()}.{uuid.uuid4().hex[:6]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    published = False
    try:
        delta_meta_path = stage_dir / f"delta-{short_sha}.json"
        delta_tar_path = stage_dir / f"delta-{short_sha}.tar.gz"
        full_meta_path = stage_dir / f"src-{short_sha}.manifest.json"
        full_tar_path = stage_dir / f"src-{short_sha}.tar.gz"

        delta_meta = None
        if delta_meta_path.is_file() and delta_tar_path.is_file():
            try:
                loaded = json.loads(delta_meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    m_sha = str(loaded.get("commit_sha") or "").strip()
                    if (
                        not commit_sha
                        or m_sha == commit_sha
                        or m_sha.startswith(commit_sha)
                        or commit_sha.startswith(m_sha)
                    ):
                        delta_meta = loaded
            except (OSError, ValueError):
                delta_meta = None

        delta_base_str = (
            str(delta_meta.get("base_container_dir") or "").strip()
            if delta_meta is not None
            else ""
        ) or default_base_dir
        delta_base = Path(delta_base_str) if delta_base_str else None

        if delta_meta is not None and delta_base is not None and delta_base.is_dir():
            exp_hash = str(delta_meta.get("archive_sha256") or "").strip()
            if exp_hash and _sha256_file(delta_tar_path) != exp_hash:
                raise RuntimeError(f"sha256 mismatch for {delta_tar_path}")
            changed = [
                str(p).strip().lstrip("./")
                for p in (delta_meta.get("changed_files") or ())
                if str(p).strip()
            ]
            deleted = [
                str(p).strip().lstrip("./")
                for p in (delta_meta.get("deleted_files") or ())
                if str(p).strip()
            ]
            changed_set = set(changed)
            deleted_set = set(deleted) - changed_set
            materialize = {""}
            if (delta_base / "tensorrt_llm").is_dir():
                materialize.add("tensorrt_llm")
            for rel in changed_set | deleted_set:
                parts = [p for p in rel.split("/") if p]
                for idx in range(1, len(parts)):
                    materialize.add("/".join(parts[:idx]))
            for rel_dir in sorted(
                materialize, key=lambda s: (s.count("/") + (1 if s else 0), s)
            ):
                dst_d = tmp_dir if not rel_dir else (tmp_dir / rel_dir)
                dst_d.mkdir(parents=True, exist_ok=True)
                src_d = delta_base if not rel_dir else (delta_base / rel_dir)
                if not src_d.is_dir():
                    continue
                for entry in sorted(src_d.iterdir(), key=lambda p: p.name):
                    en = entry.name
                    if en in (".git", "__pycache__", ".staged_commit_sha") or en.endswith(
                        (".pyc", ".pyo")
                    ):
                        continue
                    child_rel = en if not rel_dir else f"{rel_dir}/{en}"
                    if child_rel in deleted_set or child_rel in changed_set:
                        continue
                    if child_rel in materialize:
                        (tmp_dir / child_rel).mkdir(parents=True, exist_ok=True)
                        continue
                    dst_child = tmp_dir / child_rel
                    if dst_child.exists() or dst_child.is_symlink():
                        continue
                    if child_rel == "tensorrt_llm/__init__.py" and entry.is_file():
                        shutil.copy2(entry, dst_child)
                    else:
                        os.symlink(str(entry), dst_child)
            _safe_extract(delta_tar_path, tmp_dir, use_tar_cli=False)
            for del_rel in deleted_set:
                dp = tmp_dir / del_rel
                if dp.is_symlink() or dp.is_file():
                    dp.unlink(missing_ok=True)
                elif dp.is_dir():
                    shutil.rmtree(dp, ignore_errors=True)
                parent = dp.parent
                while parent != tmp_dir:
                    try:
                        parent.rmdir()
                    except OSError:
                        break
                    parent = parent.parent
            _link_artifacts(tmp_dir, delta_base)
            eff_sha = str(delta_meta.get("commit_sha") or commit_sha).strip()
        elif full_tar_path.is_file():
            full_meta = {}
            if full_meta_path.is_file():
                try:
                    loaded_f = json.loads(full_meta_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_f, dict):
                        full_meta = loaded_f
                except (OSError, ValueError):
                    full_meta = {}
            exp_hash = str(full_meta.get("archive_sha256") or "").strip()
            if exp_hash and _sha256_file(full_tar_path) != exp_hash:
                raise RuntimeError(f"sha256 mismatch for {full_tar_path}")
            _safe_extract(full_tar_path, tmp_dir, use_tar_cli=True)
            base_str = (
                str(full_meta.get("base_container_dir") or "").strip() or default_base_dir
            )
            if base_str:
                _link_artifacts(tmp_dir, Path(base_str))
            eff_sha = str(full_meta.get("commit_sha") or commit_sha).strip()
        else:
            raise RuntimeError(
                f"no unpackable stage archive found in {stage_dir} for {short_sha} "
                f"(delta_base={delta_base_str!r})"
            )

        (tmp_dir / ".staged_commit_sha").write_text(f"{eff_sha}\\n", encoding="utf-8")
        if target_dir.is_dir() and _marker_matches(target_dir):
            sys.exit(0)
        old_dir = None
        if target_dir.exists() or target_dir.is_symlink():
            old_dir = stage_dir / f".old-{short_sha}.{os.getpid()}.{uuid.uuid4().hex[:6]}"
            os.rename(target_dir, old_dir)
        os.rename(tmp_dir, target_dir)
        published = True
        if old_dir is not None:
            if old_dir.is_symlink() or old_dir.is_file():
                old_dir.unlink(missing_ok=True)
            else:
                shutil.rmtree(old_dir, ignore_errors=True)
    finally:
        if not published and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
finally:
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
    finally:
        os.close(lock_fd)
"""


def _render_compute_stage_unpack_lines(
    *,
    stage_dir: str,
    target_dir: str,
    commit_sha: str,
    base_container_dir: str = DEFAULT_REMOTE_WORKDIR,
    python_bin: str = "python3",
    link_baseline_artifacts: bool = True,
) -> list[str]:
    """Render idempotent, flock-protected compute-node stage unpack lines run before ``cd``."""
    clean_stage = stage_dir.rstrip("/")
    clean_target = target_dir.rstrip("/")
    clean_sha = commit_sha.strip()
    clean_base = base_container_dir.strip() or DEFAULT_REMOTE_WORKDIR
    clean_py = python_bin.strip() or "python3"
    link_flag = "1" if link_baseline_artifacts else "0"
    baseline_dirs_csv = ",".join(_BASELINE_COMPILED_ARTIFACT_DIRS)
    marker_path = f"{clean_target}/.staged_commit_sha"

    if clean_sha:
        check_cond = f'[ -z "$_PERFOPT_STAGED_SHA" ] || [ "$_PERFOPT_STAGED_SHA" != {shlex.quote(clean_sha)} ]'
    else:
        check_cond = '[ -z "$_PERFOPT_STAGED_SHA" ]'

    return [
        f"_PERFOPT_STAGE_MARKER={shlex.quote(marker_path)}",
        '_PERFOPT_STAGED_SHA=""',
        'if [ -f "$_PERFOPT_STAGE_MARKER" ]; then',
        '  _PERFOPT_STAGED_SHA="$(cat "$_PERFOPT_STAGE_MARKER" 2>/dev/null | tr -d \'[:space:]\' || true)"',
        "fi",
        f"if {check_cond}; then",
        f"  _PERFOPT_UNPACK_PY={shlex.quote(clean_py)}",
        '  command -v "$_PERFOPT_UNPACK_PY" >/dev/null 2>&1 || _PERFOPT_UNPACK_PY=python3',
        (
            f'  "$_PERFOPT_UNPACK_PY" -c {shlex.quote(_COMPUTE_STAGE_UNPACK_PY)} '
            f"{shlex.quote(clean_stage)} {shlex.quote(clean_target)} {shlex.quote(clean_sha)} "
            f"{shlex.quote(clean_base)} {shlex.quote(link_flag)} {shlex.quote(baseline_dirs_csv)}"
        ),
        "fi",
    ]


def _root_from_subdir_path(path: str, markers: Sequence[str]) -> str:
    norm = _norm_posix(path)
    if not norm.startswith("/"):
        return ""
    parts = [p for p in norm.split("/") if p]
    for marker in markers:
        if marker in parts:
            idx = parts.index(marker)
            if idx > 0:
                return "/" + "/".join(parts[:idx])
    parent = posixpath.dirname(norm)
    return parent if parent and parent != "/" else ""


def _derive_remote_root_and_build(
    env_cfg: Mapping[str, Any],
    *,
    checkpoint_mount: str,
    container_repo_path: str,
) -> tuple[str, str, str]:
    """Derive ``(remote_root, build_root, models_dir_remote)`` from ``environment`` config."""
    candidates: list[str] = []
    build_root = ""
    models_dir = ""

    sessions = env_cfg.get("sessions") or ()
    for item in sessions:
        if (
            isinstance(item, Mapping)
            and isinstance(item.get("spool"), str)
            and item["spool"].strip()
        ):
            derived = _root_from_subdir_path(item["spool"], ("spools", "spool"))
            if derived:
                candidates.append(derived)
            break

    raw_spool = env_cfg.get("spool")
    if isinstance(raw_spool, str) and raw_spool.strip():
        derived = _root_from_subdir_path(raw_spool, ("spools", "spool"))
        if derived:
            candidates.append(derived)

    raw_mounts = env_cfg.get("mounts") or ()
    norm_ckpt = _norm_posix(checkpoint_mount)
    norm_repo = _norm_posix(container_repo_path)
    for mount in raw_mounts:
        if not isinstance(mount, str) or not mount.strip():
            continue
        parts = mount.strip().split(":")
        src = _norm_posix(parts[0])
        dst = _norm_posix(parts[1]) if len(parts) >= 2 and parts[1].strip() else src
        opts = parts[2].strip().split(",") if len(parts) >= 3 else []
        if dst == norm_ckpt and not models_dir:
            models_dir = src
            continue
        if "ro" in opts:
            continue
        base_name = posixpath.basename(src)
        if dst == norm_repo and base_name == "src":
            parent = posixpath.dirname(src)
            if parent and parent != "/":
                candidates.append(parent)
        elif base_name == "build":
            build_root = src
            parent = posixpath.dirname(src)
            if parent and parent != "/":
                candidates.append(parent)
        elif base_name in ("spools", "spool", "cache", "runs", "stage"):
            parent = posixpath.dirname(src)
            if parent and parent != "/":
                candidates.append(parent)

    for cache_key in ("autotuner_cache_dir", "triton_cache_dir", "flashinfer_cache_dir"):
        cval = env_cfg.get(cache_key)
        if isinstance(cval, str) and cval.strip():
            derived = _root_from_subdir_path(cval, ("cache", "caches"))
            if derived:
                candidates.append(derived)

    resolved_root = next((c for c in candidates if c and c != "/"), DEFAULT_REMOTE_ROOT)
    resolved_build = build_root or f"{resolved_root.rstrip('/')}/build"
    return resolved_root, resolved_build, models_dir


@dataclass(frozen=True)
class RemoteSpoolConfig:
    """Configuration for bridging a Slurm lease to node-local spool paths."""

    lease_job_id: str
    remote_root: str = DEFAULT_REMOTE_ROOT
    container_image: str = DEFAULT_CONTAINER_IMAGE
    golden_sqsh_nfs: str = DEFAULT_GOLDEN_SQSH_NFS
    models_dir_remote: str = DEFAULT_MODELS_DIR_REMOTE
    checkpoint_mount: str = DEFAULT_CHECKPOINT_MOUNT
    official_metadata_nfs: str = DEFAULT_OFFICIAL_METADATA_NFS
    cpm_cache_nfs: str = DEFAULT_CPM_CACHE_NFS
    warm_cache_nfs: str = DEFAULT_WARM_CACHE_NFS
    mounts: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=default_remote_env)
    ld_preload: str = DEFAULT_NCCL_LD_PRELOAD
    golden_sqsh_sha256: str = DEFAULT_GOLDEN_SQSH_SHA256
    cpm_cache_md5: str = DEFAULT_CPM_CACHE_MD5
    gpus_per_node: int = DEFAULT_GPUS_PER_NODE
    max_nodes: int = 1
    expected_model_shards: int = DEFAULT_EXPECTED_MODEL_SHARDS
    python: str = "/usr/bin/python3"
    step_args: tuple[str, ...] = _DEFAULT_STEP_ARGS
    protected_remote_paths: tuple[str, ...] = PROTECTED_REMOTE_PATHS
    forbidden_compute_mount_prefixes: tuple[str, ...] = FORBIDDEN_COMPUTE_MOUNT_PREFIXES
    forbidden_stage_prefixes: tuple[str, ...] = ()
    cuda_architectures: str = ""
    required_build_artifacts: tuple[str, ...] = DEFAULT_REQUIRED_BUILD_ARTIFACTS
    use_gres: bool = True
    segment: int | None = None
    use_segment: bool = False
    helper_extra_args: tuple[str, ...] = ()
    storage_mode: StorageMode = "node_local"
    multi_node_mode: MultiNodeMode = "auto"
    extra_build_args: tuple[str, ...] = ()
    build_root: str = ""
    container_repo_path: str = DEFAULT_CONTAINER_REPO_PATH
    remote_spoolctl_path: str = ""
    spool_dir: str = ""
    setup: tuple[str, ...] = ()
    helper_cmd: tuple[str, ...] = ()
    mount_map: dict[str, str] = field(default_factory=dict)
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S
    transient_retries: int = DEFAULT_TRANSIENT_RETRIES
    active_src_remote_dir: str = ""
    base_serving_config_yaml: str = ""
    scenario_harness: str = ""
    scenario_duration_s: int = 0
    session_time_limit_s: int | None = None
    session_handover_lead_s: int | None = None

    def __post_init__(self) -> None:
        if not str(self.lease_job_id).strip():
            raise ValueError("lease_job_id must be a non-empty Slurm job ID")
        if self.gpus_per_node < 1:
            raise ValueError(f"gpus_per_node must be >= 1, got {self.gpus_per_node}")
        if self.expected_model_shards < 0:
            raise ValueError(
                f"expected_model_shards must be >= 0, got {self.expected_model_shards}"
            )
        if self.poll_interval_s < 0:
            raise ValueError(f"poll_interval_s must be >= 0, got {self.poll_interval_s}")
        if self.transient_retries < 0:
            raise ValueError(f"transient_retries must be >= 0, got {self.transient_retries}")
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
        _validate_compute_host_path(
            self.remote_root,
            label="remote_root",
            forbidden_prefixes=self.forbidden_compute_mount_prefixes,
        )
        if self.build_root.strip():
            _validate_compute_host_path(
                self.build_root,
                label="build_root",
                forbidden_prefixes=self.forbidden_compute_mount_prefixes,
            )
        if self.spool_dir.strip():
            _validate_compute_host_path(
                self.spool_dir,
                label="spool_dir",
                forbidden_prefixes=self.forbidden_compute_mount_prefixes,
            )
        if self.active_src_remote_dir.strip():
            _validate_compute_host_path(
                self.active_src_remote_dir,
                label="active_src_remote_dir",
                forbidden_prefixes=self.forbidden_compute_mount_prefixes,
            )
        if self.container_image.strip() and not is_enroot_registry_uri(self.container_image):
            _validate_compute_host_path(
                self.container_image,
                label="container_image",
                forbidden_prefixes=self.forbidden_compute_mount_prefixes,
            )
        if self.models_dir_remote.strip():
            _validate_compute_host_path(
                self.models_dir_remote,
                label="models_dir_remote",
                forbidden_prefixes=self.forbidden_compute_mount_prefixes,
            )
        for prefix in self.forbidden_stage_prefixes:
            pref = prefix.strip()
            if pref and _is_under_prefix(self.remote_root, pref):
                raise ValueError(
                    f"remote_root {self.remote_root!r} must not live under "
                    f"forbidden prefix {pref!r}"
                )
        overlap = _paths_overlap_protected(self.remote_root, self.protected_paths())
        if overlap is not None:
            raise ValueError(
                f"remote_root {self.remote_root!r} must stay disjoint from protected path "
                f"{overlap!r}"
            )
        for mount in self.mounts:
            _validate_mount_spec(mount, forbidden_prefixes=self.forbidden_compute_mount_prefixes)
        if "CUDA_VISIBLE_DEVICES" in self.env:
            raise ValueError(
                "RemoteSpoolConfig.env must not hardcode CUDA_VISIBLE_DEVICES "
                "(preserve Slurm-assigned GPU indices)"
            )

    @property
    def resolved_build_root(self) -> str:
        """Normalized host path storing persistent incremental C++/CUDA build outputs."""
        if self.build_root.strip():
            return self.build_root.strip().rstrip("/")
        return f"{self.remote_root.rstrip('/')}/build"

    def protected_paths(self) -> tuple[str, ...]:
        """Return node-local paths that must never be deleted or overwritten in place."""
        seen: list[str] = []
        image_path = (
            self.container_image
            if self.container_image.strip() and not is_enroot_registry_uri(self.container_image)
            else ""
        )
        for candidate in (
            *self.protected_remote_paths,
            self.models_dir_remote,
            image_path,
        ):
            if not candidate or not candidate.strip():
                continue
            cleaned = _norm_posix(candidate)
            if cleaned and cleaned not in seen:
                seen.append(cleaned)
        return tuple(seen)

    def effective_env(self, extra_env: Mapping[str, str] | None = None) -> dict[str, str]:
        """Return merged container environment preserving configured ``LD_PRELOAD``."""
        merged = {str(k): str(v) for k, v in self.env.items()}
        preload = self.ld_preload.strip() or _env_str(ENV_NCCL_LD_PRELOAD, DEFAULT_NCCL_LD_PRELOAD)
        if preload and not merged.get("LD_PRELOAD", "").strip():
            merged["LD_PRELOAD"] = preload
        if extra_env:
            for key, val in extra_env.items():
                merged[str(key)] = str(val)
        if "CUDA_VISIBLE_DEVICES" in merged:
            raise ValueError(
                "refusing to hardcode CUDA_VISIBLE_DEVICES; preserve Slurm-assigned GPU indices"
            )
        return merged

    def resolved_mounts(
        self,
        *,
        src_remote_dir: str | None = None,
        extra_mounts: Sequence[str] = (),
    ) -> tuple[str, ...]:
        """Return validated, deduplicated ``--container-mounts`` covering build/stage/spools/runs."""
        entries: list[str] = []
        target_map: dict[str, int] = {}

        def _upsert(raw: str) -> None:
            cleaned = _validate_mount_spec(
                raw, forbidden_prefixes=self.forbidden_compute_mount_prefixes
            )
            parts = cleaned.split(":")
            dst = _norm_posix(parts[1]) if len(parts) >= 2 else _norm_posix(parts[0])
            if dst in target_map:
                entries[target_map[dst]] = cleaned
            else:
                target_map[dst] = len(entries)
                entries.append(cleaned)

        base_mounts = self.mounts or _default_remote_mounts(
            self.remote_root,
            self.models_dir_remote,
            self.checkpoint_mount,
        )
        for item in base_mounts:
            _upsert(item)

        root = self.remote_root.rstrip("/")
        for required_dir in (
            self.resolved_build_root,
            f"{root}/stage",
            f"{root}/spools",
            f"{root}/runs",
        ):
            if not _mounts_cover_writable(entries, required_dir):
                _upsert(f"{required_dir}:{required_dir}")

        if src_remote_dir is not None and src_remote_dir.strip():
            _validate_compute_host_path(
                src_remote_dir,
                label="src_remote_dir",
                forbidden_prefixes=self.forbidden_compute_mount_prefixes,
            )
            repo_dst = self.container_repo_path.strip() or DEFAULT_REMOTE_WORKDIR
            _upsert(f"{src_remote_dir.rstrip('/')}:{repo_dst}")
        for item in extra_mounts:
            _upsert(item)
        return tuple(entries)

    @classmethod
    def from_task_spec(
        cls,
        task_spec: Any,
        lease_job_id: str,
        *,
        remote_root: str | None = None,
        build_root: str | None = None,
        golden_sqsh_nfs: str | None = None,
        golden_sqsh_sha256: str | None = None,
        models_dir_remote: str | None = None,
        official_metadata_nfs: str | None = None,
        cpm_cache_nfs: str | None = None,
        cpm_cache_md5: str | None = None,
        warm_cache_nfs: str | None = None,
        forbidden_compute_mount_prefixes: Sequence[str] | None = None,
        forbidden_stage_prefixes: Sequence[str] | None = None,
        protected_remote_paths: Sequence[str] = (),
        expected_model_shards: int = DEFAULT_EXPECTED_MODEL_SHARDS,
        required_build_artifacts: Sequence[str] | None = None,
        extra_build_args: Sequence[str] = (),
        storage_mode: StorageMode | None = None,
        use_gres: bool | None = None,
        helper_extra_args: Sequence[str] | None = None,
    ) -> RemoteSpoolConfig:
        """Build a :class:`RemoteSpoolConfig` from a validated ``TaskSpec`` (+ ``site.yaml``)."""
        raw = task_spec.to_dict() if hasattr(task_spec, "to_dict") else dict(task_spec)
        env_cfg = raw.get("environment") or {}
        lease_cfg = env_cfg.get("lease") or {}
        dev_cfg = raw.get("device") or {}
        ident_cfg = raw.get("identity") or {}

        ckpt_path = str(ident_cfg.get("checkpoint_path") or "").strip()
        checkpoint_mount = ckpt_path if ckpt_path.startswith("/") else DEFAULT_CHECKPOINT_MOUNT
        container_repo_path = (
            str(env_cfg.get("container_repo_path") or DEFAULT_CONTAINER_REPO_PATH).strip()
            or DEFAULT_CONTAINER_REPO_PATH
        )

        derived_root, derived_build, derived_models = _derive_remote_root_and_build(
            env_cfg,
            checkpoint_mount=checkpoint_mount,
            container_repo_path=container_repo_path,
        )
        env_root_override = _env_str(ENV_REMOTE_ROOT, "")
        if remote_root is not None and remote_root.strip():
            resolved_root = remote_root.strip().rstrip("/")
        elif env_root_override:
            resolved_root = env_root_override.rstrip("/")
        else:
            resolved_root = derived_root.rstrip("/")

        resolved_build = (
            build_root.strip().rstrip("/")
            if build_root is not None and build_root.strip()
            else (
                derived_build
                if resolved_root == derived_root.rstrip("/")
                else f"{resolved_root}/build"
            )
        )

        raw_image = str(
            env_cfg.get("container_image") or _env_str(ENV_CONTAINER_IMAGE, DEFAULT_CONTAINER_IMAGE)
        ).strip()
        is_broker = str(lease_cfg.get("provider") or "").strip() == "slurm_broker"
        normalized_image = raw_image if is_broker else normalize_enroot_image(raw_image)
        if (
            remote_root is None
            and not env_root_override
            and normalized_image
            and not is_enroot_registry_uri(normalized_image)
            and _paths_overlap_protected(resolved_root, (normalized_image,)) is not None
        ):
            resolved_root = f"{resolved_root}/work"
            if build_root is None:
                resolved_build = f"{resolved_root}/build"

        if models_dir_remote is not None:
            resolved_models = models_dir_remote.strip()
        else:
            env_models = _env_str(ENV_MODELS_DIR_REMOTE, "")
            if env_models:
                resolved_models = env_models
            elif (
                derived_models
                and _paths_overlap_protected(resolved_root, (derived_models,)) is None
            ):
                resolved_models = derived_models
            else:
                resolved_models = ""

        raw_mounts = tuple(str(m) for m in (env_cfg.get("mounts") or ()))
        mounts = raw_mounts or _default_remote_mounts(
            resolved_root, resolved_models, checkpoint_mount
        )

        env_vars = env_cfg.get("env") or {}
        site_ld_preload = str(env_vars.get("LD_PRELOAD") or "").strip()
        resolved_ld_preload = site_ld_preload or _env_str(
            ENV_NCCL_LD_PRELOAD, DEFAULT_NCCL_LD_PRELOAD
        )
        env = default_remote_env(
            resolved_root,
            checkpoint_mount=checkpoint_mount,
            ld_preload=resolved_ld_preload,
        )
        at_cache = env_cfg.get("autotuner_cache_dir")
        if isinstance(at_cache, str) and at_cache.strip():
            at_raw = at_cache.strip()
            env["TLLM_AUTOTUNER_CACHE_DIR"] = (
                str(Path(at_raw).parent) if at_raw.endswith(".json") else at_raw
            )
            env["TLLM_AUTOTUNER_CACHE_PATH"] = normalize_autotuner_cache_path(at_raw)
        triton_cache = env_cfg.get("triton_cache_dir")
        if isinstance(triton_cache, str) and triton_cache.strip():
            env["TRITON_CACHE_DIR"] = triton_cache.strip()
        fi_cache = env_cfg.get("flashinfer_cache_dir")
        if isinstance(fi_cache, str) and fi_cache.strip():
            env["FLASHINFER_WORKSPACE_DIR"] = fi_cache.strip()
            env["FLASHINFER_WORKSPACE_BASE"] = fi_cache.strip()
        for key, val in env_vars.items():
            env[str(key)] = str(val)

        raw_step_args = tuple(
            str(a).strip()
            for a in (env_cfg.get("step_args") or ())
            if str(a).strip() and not str(a).strip().startswith("--container-workdir")
        )
        raw_arch = str(dev_cfg.get("arch") or ident_cfg.get("arch") or "").strip()
        cuda_arch = _normalize_cuda_arch(raw_arch) if raw_arch else ""

        forb_mounts = (
            tuple(forbidden_compute_mount_prefixes)
            if forbidden_compute_mount_prefixes is not None
            else _env_prefix_tuple(ENV_FORBIDDEN_COMPUTE_MOUNTS)
        )
        forb_stage = (
            tuple(forbidden_stage_prefixes)
            if forbidden_stage_prefixes is not None
            else _env_prefix_tuple(ENV_FORBIDDEN_STAGE_PREFIXES)
        )
        resolved_use_gres = (
            bool(use_gres) if use_gres is not None else bool(lease_cfg.get("use_gres", True))
        )
        raw_segment = lease_cfg.get("segment")
        resolved_segment = (
            int(raw_segment)
            if isinstance(raw_segment, int)
            and not isinstance(raw_segment, bool)
            and raw_segment >= 1
            else None
        )
        raw_use_segment = lease_cfg.get("use_segment", False)
        resolved_use_segment = bool(raw_use_segment) if isinstance(raw_use_segment, bool) else False
        access_cfg = env_cfg.get("access") if isinstance(env_cfg.get("access"), Mapping) else {}
        access_helper_cmd = tuple(
            str(a).strip() for a in (access_cfg.get("helper_cmd") or ()) if str(a).strip()
        )
        _, _, access_helper_extra = split_helper_cmd(access_helper_cmd)
        access_mount_map: dict[str, str] = {}
        if isinstance(access_cfg.get("mount_map"), Mapping):
            for rk, rv in access_cfg["mount_map"].items():
                ks = str(rk).strip()
                vs = str(rv).strip()
                if ks and vs:
                    access_mount_map[ks] = vs
        raw_poll_interval = access_cfg.get("poll_interval_s")
        resolved_poll_interval = (
            float(raw_poll_interval)
            if isinstance(raw_poll_interval, (int, float))
            and not isinstance(raw_poll_interval, bool)
            and float(raw_poll_interval) > 0
            else DEFAULT_POLL_INTERVAL_S
        )
        raw_transient_retries = access_cfg.get("transient_retries")
        resolved_transient_retries = (
            int(raw_transient_retries)
            if isinstance(raw_transient_retries, int)
            and not isinstance(raw_transient_retries, bool)
            and int(raw_transient_retries) >= 0
            else DEFAULT_TRANSIENT_RETRIES
        )
        lease_helper_extra = tuple(
            str(a).strip() for a in (lease_cfg.get("helper_extra_args") or ()) if str(a).strip()
        )
        resolved_helper_extra = (
            tuple(str(a).strip() for a in helper_extra_args if str(a).strip())
            if helper_extra_args is not None
            else (lease_helper_extra if lease_helper_extra or is_broker else access_helper_extra)
        )
        resolved_storage_mode: StorageMode = (
            storage_mode
            if storage_mode is not None
            else (lease_cfg.get("storage_mode") or env_cfg.get("storage_mode") or "node_local")
        )
        raw_mn_mode = lease_cfg.get("multi_node_mode", "auto")
        if raw_mn_mode is None:
            resolved_multi_node_mode: MultiNodeMode = "auto"
        elif not isinstance(raw_mn_mode, str) or raw_mn_mode.strip() not in MULTI_NODE_MODES:
            raise ValueError(
                f"invalid multi_node_mode {raw_mn_mode!r}; expected one of {MULTI_NODE_MODES}"
            )
        else:
            resolved_multi_node_mode = raw_mn_mode.strip()  # type: ignore[assignment]
        sessions = [s for s in (env_cfg.get("sessions") or ()) if isinstance(s, Mapping)]
        bench_sess = next(
            (
                s
                for s in sessions
                if str(s.get("pool") or s.get("role") or "").strip().lower() in ("bench", "gates")
                and str(s.get("spool") or "").strip()
            ),
            None,
        )
        chosen_sess = bench_sess or (sessions[0] if sessions else None)
        resolved_spool = str(env_cfg.get("spool") or "").strip()
        if not resolved_spool and chosen_sess is not None:
            resolved_spool = str(chosen_sess.get("spool") or "").strip()

        setup_lines: list[str] = []
        for raw_line in env_cfg.get("setup") or ():
            cleaned_line = str(raw_line).strip()
            if cleaned_line and cleaned_line not in setup_lines:
                setup_lines.append(cleaned_line)
        if chosen_sess is not None:
            for raw_line in chosen_sess.get("setup") or ():
                cleaned_line = str(raw_line).strip()
                if cleaned_line and cleaned_line not in setup_lines:
                    setup_lines.append(cleaned_line)

        derived_src_dir = _derive_src_remote_dir(raw_mounts, container_repo_path)
        search_space = (
            raw.get("search_space") if isinstance(raw.get("search_space"), Mapping) else {}
        )
        seed_configs = search_space.get("seed_configs") or ()
        base_serving_config_yaml = (
            _serialize_seed_config_yaml(seed_configs[0]) if seed_configs else ""
        )
        scenario = raw.get("scenario") if isinstance(raw.get("scenario"), Mapping) else {}
        scenario_harness = str(scenario.get("harness") or "").strip()
        hcfg = (
            scenario.get("harness_config")
            if isinstance(scenario.get("harness_config"), Mapping)
            else {}
        )
        scenario_duration_s = _parse_duration_seconds(hcfg.get("duration_s")) or 0
        raw_time_limit = (
            chosen_sess.get("time_limit") if chosen_sess is not None else None
        ) or lease_cfg.get("time_limit")
        raw_handover_lead = (
            chosen_sess.get("handover_lead")
            if chosen_sess is not None and chosen_sess.get("handover_lead") is not None
            else lease_cfg.get("handover_lead")
        )
        session_time_limit_s = _parse_duration_seconds(raw_time_limit)
        session_handover_lead_s = _parse_nonneg_duration_seconds(raw_handover_lead)

        raw_max_nodes = lease_cfg.get("max_nodes")
        if not (
            isinstance(raw_max_nodes, int)
            and not isinstance(raw_max_nodes, bool)
            and raw_max_nodes > 0
        ):
            raw_max_nodes = chosen_sess.get("nodes") if chosen_sess is not None else 1
        resolved_max_nodes = (
            int(raw_max_nodes)
            if isinstance(raw_max_nodes, int)
            and not isinstance(raw_max_nodes, bool)
            and raw_max_nodes > 0
            else 1
        )
        return cls(
            lease_job_id=str(lease_job_id),
            remote_root=resolved_root,
            container_image=normalized_image,
            golden_sqsh_nfs=(
                golden_sqsh_nfs
                if golden_sqsh_nfs is not None
                else _env_str(ENV_GOLDEN_SQSH_NFS, DEFAULT_GOLDEN_SQSH_NFS)
            ),
            golden_sqsh_sha256=(
                golden_sqsh_sha256
                if golden_sqsh_sha256 is not None
                else _env_str(ENV_GOLDEN_SQSH_SHA256, DEFAULT_GOLDEN_SQSH_SHA256)
            ),
            models_dir_remote=resolved_models,
            checkpoint_mount=checkpoint_mount,
            official_metadata_nfs=(
                official_metadata_nfs
                if official_metadata_nfs is not None
                else _env_str(ENV_OFFICIAL_METADATA_NFS, DEFAULT_OFFICIAL_METADATA_NFS)
            ),
            cpm_cache_nfs=(
                cpm_cache_nfs
                if cpm_cache_nfs is not None
                else _env_str(ENV_CPM_CACHE_NFS, DEFAULT_CPM_CACHE_NFS)
            ),
            cpm_cache_md5=(
                cpm_cache_md5
                if cpm_cache_md5 is not None
                else _env_str(ENV_CPM_CACHE_MD5, DEFAULT_CPM_CACHE_MD5)
            ),
            warm_cache_nfs=(
                warm_cache_nfs
                if warm_cache_nfs is not None
                else _env_str(ENV_WARM_CACHE_NFS, DEFAULT_WARM_CACHE_NFS)
            ),
            mounts=mounts,
            env=env,
            ld_preload=resolved_ld_preload,
            gpus_per_node=int(
                env_cfg.get("gpus_per_node")
                or dev_cfg.get("gpus_per_node")
                or DEFAULT_GPUS_PER_NODE
            ),
            max_nodes=resolved_max_nodes,
            expected_model_shards=expected_model_shards,
            python=str(env_cfg.get("python") or "/usr/bin/python3"),
            step_args=raw_step_args or _DEFAULT_STEP_ARGS,
            protected_remote_paths=tuple(protected_remote_paths),
            forbidden_compute_mount_prefixes=forb_mounts,
            forbidden_stage_prefixes=forb_stage,
            cuda_architectures=cuda_arch,
            required_build_artifacts=(
                tuple(required_build_artifacts)
                if required_build_artifacts is not None
                else DEFAULT_REQUIRED_BUILD_ARTIFACTS
            ),
            use_gres=resolved_use_gres,
            segment=resolved_segment,
            use_segment=resolved_use_segment,
            helper_extra_args=resolved_helper_extra,
            storage_mode=resolved_storage_mode,
            multi_node_mode=resolved_multi_node_mode,
            extra_build_args=tuple(str(a) for a in extra_build_args if str(a).strip()),
            build_root=resolved_build,
            container_repo_path=container_repo_path,
            spool_dir=resolved_spool,
            setup=tuple(setup_lines),
            helper_cmd=access_helper_cmd,
            mount_map=access_mount_map,
            poll_interval_s=resolved_poll_interval,
            transient_retries=resolved_transient_retries,
            active_src_remote_dir=derived_src_dir,
            base_serving_config_yaml=base_serving_config_yaml,
            scenario_harness=scenario_harness,
            scenario_duration_s=scenario_duration_s,
            session_time_limit_s=session_time_limit_s,
            session_handover_lead_s=session_handover_lead_s,
        )


@dataclass(frozen=True)
class RemoteCommandResult:
    """Structured outcome of a remote command executed on a Slurm cluster."""

    argv: tuple[str, ...]
    returncode: int
    stdout: str = ""
    stderr: str = ""
    duration_s: float = 0.0
    detail: str = ""
    artifacts: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """Return True when the remote command exited with status 0."""
        return self.returncode == 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize this command result to a JSON-compatible dictionary."""
        return {
            "argv": list(self.argv),
            "returncode": self.returncode,
            "ok": self.ok,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_s": self.duration_s,
            "detail": self.detail,
            "artifacts": dict(self.artifacts),
        }


@dataclass(frozen=True)
class NodePreflightReport:
    """Structured preflight report collected from a Slurm compute node."""

    ok: bool
    lease_job_id: str
    hostname: str
    gpu_count: int
    gpu_lines: tuple[str, ...] = ()
    models_dir: str = DEFAULT_MODELS_DIR_REMOTE
    model_shards_present: int = 0
    model_shards_expected: int = DEFAULT_EXPECTED_MODEL_SHARDS
    missing_model_files: tuple[str, ...] = ()
    container_image: str = DEFAULT_CONTAINER_IMAGE
    container_image_present: bool = False
    container_image_staged: bool = False
    warm_cache_staged_path: str = ""
    cpm_cache_staged_path: str = ""
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this preflight report to a JSON-compatible dictionary."""
        return {
            "ok": self.ok,
            "lease_job_id": self.lease_job_id,
            "hostname": self.hostname,
            "gpu_count": self.gpu_count,
            "gpu_lines": list(self.gpu_lines),
            "models_dir": self.models_dir,
            "model_shards_present": self.model_shards_present,
            "model_shards_expected": self.model_shards_expected,
            "missing_model_files": list(self.missing_model_files),
            "container_image": self.container_image,
            "container_image_present": self.container_image_present,
            "container_image_staged": self.container_image_staged,
            "warm_cache_staged_path": self.warm_cache_staged_path,
            "cpm_cache_staged_path": self.cpm_cache_staged_path,
            "errors": list(self.errors),
        }


@dataclass(frozen=True)
class RemoteJobHandle:
    """Metadata handle returned by :meth:`SlurmRemoteSpoolExecutor.submit_job`."""

    job_id: str
    lease_job_id: str
    gpus: int
    workdir: str
    script_path: str
    log_path: str
    rc_path: str
    spool_dir: str
    launch_command: tuple[str, ...] = ()
    submitted_at: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this job handle to a JSON-compatible dictionary."""
        return {
            "job_id": self.job_id,
            "lease_job_id": self.lease_job_id,
            "gpus": self.gpus,
            "workdir": self.workdir,
            "script_path": self.script_path,
            "log_path": self.log_path,
            "rc_path": self.rc_path,
            "spool_dir": self.spool_dir,
            "launch_command": list(self.launch_command),
            "submitted_at": self.submitted_at,
        }


def _write_bytes_atomic_local(path: Path, payload: bytes, *, mode: int = 0o644) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.chmod(staging, mode)
        os.replace(staging, path)
    finally:
        try:
            staging.unlink(missing_ok=True)
        except OSError:
            pass
    return path


def reconcile_orphaned_pending_jobs(
    spool_local_dir: str | Path,
    active_job_ids: Collection[str],
    *,
    reason: str = "orphaned pending script not tracked by any active waiting_job",
) -> list[str]:
    """Atomically move orphaned ``<spool>/pending/*.sh`` scripts into ``<spool>/cancel/``.

    Scans ``<spool_local_dir>/pending/*.sh`` and atomically moves any script whose filename
    stem is not present in ``active_job_ids`` into ``<spool_local_dir>/cancel/<job_id>.sh``,
    recording a JSON reason file alongside it. Returns the sorted list of cleaned job IDs.
    """
    root = Path(spool_local_dir)
    pending_dir = root / "pending"
    try:
        if not pending_dir.is_dir():
            return []
        script_paths = sorted(pending_dir.glob("*.sh"))
    except OSError as exc:
        logger.warning(
            "unable to scan pending dir %s for orphaned pending cleanup: %s", pending_dir, exc
        )
        return []

    active = {str(jid).strip() for jid in active_job_ids if str(jid).strip()}
    cancel_dir = root / "cancel"
    cleaned: list[str] = []

    for script_path in script_paths:
        try:
            if script_path.name.startswith(".") or not script_path.is_file():
                continue
            job_id = script_path.stem
            if job_id in active:
                continue
            cancel_dir.mkdir(parents=True, exist_ok=True)
            dst_script = cancel_dir / script_path.name
            os.replace(script_path, dst_script)
            reason_payload = {
                "job_id": job_id,
                "reason": reason,
                "moved_from": str(script_path),
                "moved_to": str(dst_script),
                "cleaned_at": _utc_now_iso(),
            }
            _write_bytes_atomic_local(
                cancel_dir / f"{job_id}.reason.json",
                (json.dumps(reason_payload, indent=2, sort_keys=True) + "\n").encode("utf-8"),
            )
        except FileNotFoundError:
            continue
        except OSError as exc:
            logger.warning("orphaned pending cleanup I/O error on %s: %s", script_path, exc)
            if _is_mount_unreachable_oserror(exc):
                break
            continue
        logger.info(
            "cleaned orphaned pending spool script %s -> %s (%s)",
            script_path,
            dst_script,
            reason,
        )
        cleaned.append(job_id)

    return cleaned


def reap_orphaned_running_job(
    spool_local_dir: str | Path,
    job_id: str,
    *,
    token: str | None = None,
    orphan_running_grace_s: float = DEFAULT_ORPHAN_RUNNING_GRACE_S,
    watcher_stale_s: float = DEFAULT_ORPHAN_WATCHER_STALE_S,
    now: float | None = None,
    dry_run: bool = False,
) -> SpoolJobPollResult | None:
    """Reap an orphaned ``running/<job_id>.{sh,json}`` left behind by a lost lease/node.

    Only triggers when ``done/<job_id>.rc`` has not appeared (or belongs to a stale earlier
    token while ``running/`` holds the active attempt), ``pending/<job_id>.sh`` is absent,
    ``running/<job_id>.{sh,json}`` has aged beyond ``orphan_running_grace_s``,
    ``logs/<job_id>.log`` has not been modified within ``watcher_stale_s``, and no live
    watcher (``max(alive_epoch, file.st_mtime)`` within ``watcher_stale_s`` via both
    directory scan and direct ``watchers/<owner_watcher>.json`` lookup) claims the job or
    owns ``running/<job_id>.json``. Any ``OSError`` or ``ValueError`` while reading running
    metadata, log mtime, or watcher snapshots returns ``None`` conservatively.

    When ``dry_run=False`` (default), atomically writes ``done/<job_id>.json`` then
    ``done/<job_id>.rc`` (``137``), removes the zombie ``running/<job_id>.{sh,json}`` files,
    and returns a completed :class:`SpoolJobPollResult` with
    ``reason="orphaned_running_lease_lost"``. When ``dry_run=True``, evaluates all checks
    without mutating the spool and returns the candidate result if orphaned.
    """
    safe_id = _validate_job_id(job_id)
    root = Path(spool_local_dir)
    now_ts = time.time() if now is None else float(now)

    rc_path = root / "done" / f"{safe_id}.rc"
    done_json_path = root / "done" / f"{safe_id}.json"
    pending_sh = root / "pending" / f"{safe_id}.sh"
    running_sh = root / "running" / f"{safe_id}.sh"
    running_json = root / "running" / f"{safe_id}.json"
    log_path = root / "logs" / f"{safe_id}.log"

    try:
        if pending_sh.is_file() or (not running_sh.is_file() and not running_json.is_file()):
            return None
    except OSError:
        return None

    eff_stale_s = max(0.0, float(watcher_stale_s))
    try:
        if log_path.is_file():
            log_mtime = float(log_path.stat().st_mtime)
            if math.isfinite(log_mtime) and (now_ts - log_mtime) <= eff_stale_s:
                return None
    except OSError:
        return None

    running_meta: dict[str, Any] = {}
    try:
        if running_json.is_file():
            loaded_meta = json.loads(running_json.read_text(encoding="utf-8"))
            if not isinstance(loaded_meta, dict):
                return None
            running_meta = loaded_meta
    except (OSError, ValueError):
        return None

    running_token = str(running_meta.get("token") or "").strip()
    if not running_token:
        try:
            if running_sh.is_file():
                running_token = _extract_spool_script_token(
                    running_sh.read_text(encoding="utf-8", errors="replace")
                )
        except OSError:
            return None
    expected_token = str(token or "").strip()
    resolved_token = running_token or expected_token

    allow_stale_overwrite = False
    try:
        rc_exists = rc_path.is_file()
    except OSError:
        return None
    if rc_exists:
        try:
            done_json_exists = done_json_path.is_file()
        except OSError:
            return None
        if (
            expected_token
            and running_token
            and running_token == expected_token
            and done_json_exists
        ):
            try:
                done_rec = json.loads(done_json_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            if (
                isinstance(done_rec, Mapping)
                and done_rec.get("token")
                and str(done_rec["token"]) != expected_token
            ):
                allow_stale_overwrite = True
        if not allow_stale_overwrite:
            return None

    timestamps: list[float] = []
    for path in (running_sh, running_json):
        try:
            if path.is_file():
                timestamps.append(float(path.stat().st_mtime))
        except OSError:
            return None
    raw_started = running_meta.get("started_epoch")
    if (
        raw_started is not None
        and not isinstance(raw_started, bool)
        and isinstance(raw_started, (int, float))
        and math.isfinite(float(raw_started))
    ):
        timestamps.append(float(raw_started))
    if not timestamps:
        return None

    eff_grace_s = max(0.0, float(orphan_running_grace_s))
    age_s = now_ts - max(timestamps)
    if age_s < eff_grace_s:
        return None

    owner_watcher = str(running_meta.get("watcher") or "").strip()
    watchers_dir = root / "watchers"
    owner_watcher_path: Path | None = None
    if (
        owner_watcher
        and "/" not in owner_watcher
        and "\\" not in owner_watcher
        and owner_watcher not in (".", "..")
    ):
        owner_watcher_path = watchers_dir / f"{owner_watcher}.json"

    candidate_files: list[Path] = []
    seen_candidates: set[Path] = set()
    try:
        if watchers_dir.is_dir():
            for wpath in sorted(watchers_dir.glob("*.json")):
                if wpath.name.startswith("."):
                    continue
                candidate_files.append(wpath)
                seen_candidates.add(wpath)
        elif watchers_dir.exists():
            return None
        if owner_watcher_path is not None and owner_watcher_path not in seen_candidates:
            if owner_watcher_path.is_file():
                candidate_files.append(owner_watcher_path)
                seen_candidates.add(owner_watcher_path)
        status_path = root / "status.json"
        if status_path.is_file() and status_path not in seen_candidates:
            candidate_files.append(status_path)
            seen_candidates.add(status_path)
    except OSError:
        return None

    records_by_key: dict[str, tuple[float, dict[str, Any]]] = {}
    for wpath in candidate_files:
        try:
            wstat = wpath.stat()
            loaded = json.loads(wpath.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(loaded, dict):
            return None
        raw_mtime = float(wstat.st_mtime)
        mtime_ts = raw_mtime if math.isfinite(raw_mtime) else None
        raw_alive = loaded.get("alive_epoch")
        alive_ts: float | None = None
        if (
            raw_alive is not None
            and not isinstance(raw_alive, bool)
            and isinstance(raw_alive, (int, float))
            and math.isfinite(float(raw_alive))
        ):
            alive_ts = float(raw_alive)
        if alive_ts is None:
            if (
                owner_watcher_path is not None
                and wpath == owner_watcher_path
                and mtime_ts is not None
            ):
                effective_alive_ts = mtime_ts
            else:
                continue
        elif mtime_ts is not None:
            effective_alive_ts = max(alive_ts, mtime_ts)
        else:
            effective_alive_ts = alive_ts
        wkey = str(loaded.get("watcher") or wpath.stem).strip()
        if not wkey:
            continue
        prev = records_by_key.get(wkey)
        if prev is None or effective_alive_ts > prev[0]:
            records_by_key[wkey] = (effective_alive_ts, loaded)

    live_watcher_ids: set[str] = set()
    live_running_names: set[str] = set()
    for wkey, (effective_alive_ts, rec) in records_by_key.items():
        if (now_ts - effective_alive_ts) > eff_stale_s:
            continue
        live_watcher_ids.add(wkey)
        raw_running = rec.get("running")
        if isinstance(raw_running, list):
            for item in raw_running:
                if isinstance(item, Mapping):
                    rname = str(item.get("name") or item.get("job_id") or "").strip()
                elif isinstance(item, str):
                    rname = item.strip()
                else:
                    rname = ""
                if rname:
                    live_running_names.add(rname)

    if owner_watcher and owner_watcher in live_watcher_ids:
        return None
    gang_prefix = f"{safe_id}.node"
    if safe_id in live_running_names or any(
        rname.startswith(gang_prefix) and rname[len(gang_prefix) :].isdigit()
        for rname in live_running_names
    ):
        return None

    try:
        if pending_sh.is_file() or (not running_sh.is_file() and not running_json.is_file()):
            return None
        if rc_path.is_file() and not allow_stale_overwrite:
            return None
        if log_path.is_file():
            log_mtime = float(log_path.stat().st_mtime)
            if math.isfinite(log_mtime) and (now_ts - log_mtime) <= eff_stale_s:
                return None
    except OSError:
        return None

    host = str(running_meta.get("host") or "").strip()
    slurm_job = str(running_meta.get("slurm_job") or "").strip()
    detail_parts = [
        f"orphaned running job {safe_id!r} reaped after {age_s:.0f}s "
        f"(no live watcher running it within {eff_stale_s:.0f}s)"
    ]
    if owner_watcher:
        detail_parts.append(f"last_watcher={owner_watcher}")
    if host:
        detail_parts.append(f"host={host}")
    if slurm_job:
        detail_parts.append(f"slurm_job={slurm_job}")
    detail_text = "; ".join(detail_parts)

    payload: dict[str, Any] = {
        "name": safe_id,
        "rc": RC_ORPHANED_RUNNING_LEASE_LOST,
        "reason": ORPHANED_RUNNING_LEASE_LOST_REASON,
        "token": resolved_token,
        "detail": detail_text,
        "ended": _utc_now_iso(),
    }
    if owner_watcher:
        payload["watcher"] = owner_watcher
    if host:
        payload["host"] = host
    if slurm_job:
        payload["slurm_job"] = slurm_job

    result = SpoolJobPollResult(
        done=True,
        rc=RC_ORPHANED_RUNNING_LEASE_LOST,
        detail=(
            f"rc={RC_ORPHANED_RUNNING_LEASE_LOST} "
            f"reason={ORPHANED_RUNNING_LEASE_LOST_REASON} ({detail_text})"
        ),
        job_id=safe_id,
        spool=str(root),
        reason=ORPHANED_RUNNING_LEASE_LOST_REASON,
        timed_out=False,
        session_lost=True,
        log_path=str(log_path),
        record=payload,
    )
    if dry_run:
        return result

    try:
        _write_bytes_atomic_local(
            done_json_path,
            (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        )
        _write_bytes_atomic_local(
            rc_path,
            f"{RC_ORPHANED_RUNNING_LEASE_LOST}\n".encode("utf-8"),
        )
    except OSError as exc:
        logger.warning(
            "mount unreachable writing orphaned-job receipt for %s under %s: %s",
            safe_id,
            root,
            exc,
        )
        return None
    for stale_path in (running_sh, running_json):
        try:
            stale_path.unlink(missing_ok=True)
        except OSError:
            pass

    logger.warning(
        "reaped orphaned running job %s under %s: %s",
        safe_id,
        root,
        detail_text,
    )
    return result


def _live_watchers_claim_job(
    spool_local_dir: Path,
    job_id: str,
    *,
    now_ts: float,
    watcher_stale_s: float,
) -> bool | None:
    """Return True if any live watcher claims ``job_id`` in ``running`` or ``pending``.

    Returns ``False`` when all watcher snapshots are readable and no live watcher claims
    ``job_id`` (or a gang node member ``<job_id>.node<N>``), or ``None`` conservatively if
    any watcher file contains invalid JSON. Lets ``OSError`` propagate so mount failures
    clear strike state cleanly.
    """
    watchers_dir = spool_local_dir / "watchers"
    candidate_files: list[Path] = []
    seen_candidates: set[Path] = set()
    if watchers_dir.is_dir():
        for wpath in sorted(watchers_dir.glob("*.json")):
            if wpath.name.startswith("."):
                continue
            candidate_files.append(wpath)
            seen_candidates.add(wpath)
    elif watchers_dir.exists():
        return None
    status_path = spool_local_dir / "status.json"
    if status_path.is_file() and status_path not in seen_candidates:
        candidate_files.append(status_path)
        seen_candidates.add(status_path)

    eff_stale_s = max(0.0, float(watcher_stale_s))
    records_by_key: dict[str, tuple[float, dict[str, Any]]] = {}
    for wpath in candidate_files:
        wstat = wpath.stat()
        try:
            loaded = json.loads(wpath.read_text(encoding="utf-8"))
        except ValueError:
            return None
        if not isinstance(loaded, dict):
            return None
        raw_mtime = float(wstat.st_mtime)
        mtime_ts = raw_mtime if math.isfinite(raw_mtime) else None
        raw_alive = loaded.get("alive_epoch")
        alive_ts: float | None = None
        if (
            raw_alive is not None
            and not isinstance(raw_alive, bool)
            and isinstance(raw_alive, (int, float))
            and math.isfinite(float(raw_alive))
        ):
            alive_ts = float(raw_alive)
        if alive_ts is None:
            if mtime_ts is None:
                continue
            effective_alive_ts = mtime_ts
        elif mtime_ts is not None:
            effective_alive_ts = max(alive_ts, mtime_ts)
        else:
            effective_alive_ts = alive_ts
        wkey = str(loaded.get("watcher") or wpath.stem).strip()
        if not wkey:
            continue
        prev = records_by_key.get(wkey)
        if prev is None or effective_alive_ts > prev[0]:
            records_by_key[wkey] = (effective_alive_ts, loaded)

    gang_prefix = f"{job_id}.node"
    for _wkey, (effective_alive_ts, rec) in records_by_key.items():
        if (now_ts - effective_alive_ts) > eff_stale_s:
            continue
        for list_field in ("running", "pending"):
            raw_entries = rec.get(list_field)
            if not isinstance(raw_entries, list):
                continue
            for item in raw_entries:
                if isinstance(item, Mapping):
                    ename = str(item.get("name") or item.get("job_id") or "").strip()
                elif isinstance(item, str):
                    ename = item.strip()
                else:
                    ename = ""
                if not ename:
                    continue
                if ename == job_id or (
                    ename.startswith(gang_prefix) and ename[len(gang_prefix) :].isdigit()
                ):
                    return True
    return False


@dataclass(frozen=True)
class MountPathMapper:
    """Bidirectional prefix mapper between remote shared-FS paths and local mount points.

    Parses ``PERFOPT_MOUNT_MAP="<remote_prefix>=<local_prefix>[,...]"`` and matches the
    longest normalized path prefix respecting POSIX directory boundaries.
    """

    entries: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        normalized: list[tuple[str, str]] = []
        for raw_remote, raw_local in self.entries:
            remote = _norm_posix(str(raw_remote))
            local = _norm_posix(str(raw_local))
            if not remote.startswith("/") or not local.startswith("/"):
                raise ValueError(
                    "MountPathMapper prefixes must be absolute POSIX paths, "
                    f"got ({raw_remote!r}, {raw_local!r})"
                )
            normalized.append((remote, local))
        object.__setattr__(self, "entries", tuple(normalized))

    @classmethod
    def parse(cls, spec: str) -> MountPathMapper:
        """Parse ``"<remote_prefix>=<local_prefix>[,...]"`` into a :class:`MountPathMapper`."""
        cleaned = spec.strip()
        if not cleaned:
            return cls(())
        pairs: list[tuple[str, str]] = []
        for raw_item in cleaned.split(","):
            item = raw_item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(
                    f"invalid mount mapping entry {item!r}; expected '<remote_prefix>=<local_prefix>'"
                )
            remote, local = item.split("=", 1)
            remote = remote.strip()
            local = local.strip()
            if not remote or not local:
                raise ValueError(
                    f"mount mapping entry {item!r} must have non-empty remote and local prefixes"
                )
            pairs.append((remote, local))
        return cls(tuple(pairs))

    @classmethod
    def from_env(cls, env_var: str = ENV_MOUNT_MAP) -> MountPathMapper:
        """Construct a :class:`MountPathMapper` from environment variable ``PERFOPT_MOUNT_MAP``."""
        return cls.parse(os.environ.get(env_var, ""))

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, str]) -> MountPathMapper:
        """Construct a :class:`MountPathMapper` from a ``{remote_prefix: local_prefix}`` mapping."""
        pairs = [
            (str(remote).strip(), str(local).strip())
            for remote, local in mapping.items()
            if str(remote).strip() and str(local).strip()
        ]
        return cls(tuple(pairs))

    def __bool__(self) -> bool:
        return bool(self.entries)

    def has_remote(self, remote_path: str | Path) -> bool:
        """Return True if ``remote_path`` is covered by any configured remote prefix."""
        norm = _norm_posix(str(remote_path))
        return any(_is_under_prefix(norm, r_pref) for r_pref, _ in self.entries)

    def has_local(self, local_path: str | Path) -> bool:
        """Return True if ``local_path`` is covered by any configured local prefix."""
        norm = _norm_posix(str(local_path))
        return any(_is_under_prefix(norm, l_pref) for _, l_pref in self.entries)

    def to_local(self, remote_path: str | Path, *, strict: bool = True) -> Path:
        """Translate a canonical remote shared-FS path to its local mounted :class:`Path`.

        If ``remote_path`` is already under a configured local mount prefix (e.g. a worker
        persisted the local SSHFS mount path in ``waiting_spool`` while another mapping has
        ``/home/user -> /home/user/mnt/cluster/home``), return it unchanged without
        double-mapping.
        """
        norm = _norm_posix(str(remote_path))
        if self.has_local(norm):
            return Path(norm)
        ordered = sorted(self.entries, key=lambda pair: len(pair[0]), reverse=True)
        for remote_prefix, local_prefix in ordered:
            if not _is_under_prefix(norm, remote_prefix):
                continue
            if norm == remote_prefix:
                return Path(local_prefix)
            rel = norm[len(remote_prefix.rstrip("/")) + 1 :]
            return Path(local_prefix) / rel
        if strict:
            prefixes = [r for r, _ in self.entries]
            raise ValueError(
                f"no mount mapping covers remote path {str(remote_path)!r} "
                f"(configured remote prefixes: {prefixes})"
            )
        return Path(norm)

    def to_remote(self, local_path: str | Path, *, strict: bool = True) -> str:
        """Translate a local mounted path back to its canonical remote shared-FS POSIX path."""
        norm = _norm_posix(str(local_path))
        ordered = sorted(self.entries, key=lambda pair: len(pair[1]), reverse=True)
        for remote_prefix, local_prefix in ordered:
            if not _is_under_prefix(norm, local_prefix):
                continue
            if norm == local_prefix:
                return remote_prefix
            rel = norm[len(local_prefix.rstrip("/")) + 1 :]
            return f"{remote_prefix.rstrip('/')}/{rel}"
        if strict:
            prefixes = [loc for _, loc in self.entries]
            raise ValueError(
                f"no mount mapping covers local path {str(local_path)!r} "
                f"(configured local prefixes: {prefixes})"
            )
        return norm


def _parse_preflight_output(
    stdout: str,
    *,
    default_expected_shards: int,
) -> tuple[str, list[str], int, int, int, list[str], bool]:
    hostname = ""
    gpu_lines: list[str] = []
    gpu_count = 0
    shards_present = 0
    expected_shards = default_expected_shards
    missing_files: list[str] = []
    image_present = False
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if line.startswith("HOSTNAME="):
            hostname = line.split("=", 1)[1].strip()
        elif line.startswith("GPU_LINE="):
            gpu_lines.append(line.split("=", 1)[1].strip())
        elif line.startswith("GPU_COUNT="):
            val = line.split("=", 1)[1].strip()
            if val.isdigit():
                gpu_count = int(val)
        elif line.startswith("MODEL_SHARDS_PRESENT="):
            val = line.split("=", 1)[1].strip()
            if val.isdigit():
                shards_present = int(val)
        elif line.startswith("MODEL_SHARDS_EXPECTED="):
            val = line.split("=", 1)[1].strip()
            if val.isdigit():
                expected_shards = int(val)
        elif line.startswith("MODEL_MISSING="):
            missing = line.split("=", 1)[1].strip()
            if missing:
                missing_files.append(missing)
        elif line.startswith("CONTAINER_IMAGE_PRESENT="):
            image_present = line.split("=", 1)[1].strip() == "1"
    if gpu_count == 0 and gpu_lines:
        gpu_count = len(gpu_lines)
    return (
        hostname,
        gpu_lines,
        gpu_count,
        shards_present,
        expected_shards,
        missing_files,
        image_present,
    )


def _positive_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float):
        ival = int(round(value))
        return ival if ival > 0 else None
    text = str(value).strip()
    if text.isdigit():
        ival = int(text)
        return ival if ival > 0 else None
    return None


def _extract_attr_or_key(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        if key in obj:
            return obj[key]
        resources = obj.get("resources")
        if isinstance(resources, Mapping) and key in resources:
            return resources[key]
        return None
    val = getattr(obj, key, None)
    if val is not None:
        return val
    resources = getattr(obj, "resources", None)
    if isinstance(resources, Mapping) and key in resources:
        return resources[key]
    if resources is not None:
        return getattr(resources, key, None)
    return None


def _load_yaml_mapping(raw: Any) -> dict[str, Any]:
    """Load a serving YAML mapping from a dict, YAML string, or file path, stripping metadata."""
    if raw is None:
        return {}
    loaded: Any = None
    if isinstance(raw, Mapping):
        loaded = dict(raw)
    elif isinstance(raw, Path):
        if raw.is_file():
            try:
                loaded = yaml.safe_load(raw.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError):
                return {}
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        if "\n" not in text and len(text) < 512:
            candidate_path = Path(text)
            if candidate_path.is_file():
                try:
                    loaded = yaml.safe_load(candidate_path.read_text(encoding="utf-8"))
                except (OSError, yaml.YAMLError):
                    return {}
        if loaded is None:
            try:
                loaded = yaml.safe_load(text)
            except yaml.YAMLError:
                return {}
    if not isinstance(loaded, Mapping):
        return {}
    return {
        str(k): copy.deepcopy(v) for k, v in loaded.items() if str(k) not in _SEED_METADATA_KEYS
    }


def _gpus_from_serving_config(cfg: Mapping[str, Any]) -> int | None:
    for key in ("total_gpus", "num_gpus", "gpus", "world_size"):
        val = _positive_int(cfg.get(key))
        if val is not None:
            return val
    ctx_g = _positive_int(cfg.get("num_ctx_gpus") or cfg.get("ctx_gpus")) or 0
    gen_g = _positive_int(cfg.get("num_gen_gpus") or cfg.get("gen_gpus")) or 0
    if ctx_g + gen_g > 0:
        return ctx_g + gen_g
    tp = _positive_int(cfg.get("tensor_parallel_size") or cfg.get("tp_size") or cfg.get("tp"))
    pp = (
        _positive_int(cfg.get("pipeline_parallel_size") or cfg.get("pp_size") or cfg.get("pp")) or 1
    )
    cp = _positive_int(cfg.get("context_parallel_size") or cfg.get("cp_size") or cfg.get("cp")) or 1
    if tp is not None:
        return tp * pp * cp
    ep = _positive_int(cfg.get("moe_expert_parallel_size") or cfg.get("ep_size") or cfg.get("ep"))
    if ep is not None:
        return ep * pp * cp
    return None


def _render_python_bin_path_lines(python_bin: str) -> list[str]:
    """Delegate venv ``PATH`` precedence lines to :func:`common_runtime.render_venv_path_lines`."""
    return render_venv_path_lines(python_bin)


def _derive_parallel_sizes(
    cfg: Mapping[str, Any],
    fallback_gpus: int,
) -> tuple[int, int | None, int]:
    """Derive ``(tp_size, ep_size, pp_size)`` via :func:`common_runtime.derive_parallel_sizes_from_config`."""
    pp_hint = (
        _positive_int(cfg.get("pipeline_parallel_size") or cfg.get("pp_size") or cfg.get("pp")) or 1
    )
    default_tp = max(1, int(fallback_gpus) // max(1, pp_hint))
    return derive_parallel_sizes_from_config(cfg, default_tp=default_tp, default_pp=1)


def _format_serve_parallel_flags(tp_size: int, ep_size: int | None, pp_size: int) -> str:
    """Delegate parallel CLI flag formatting to :func:`common_runtime.format_serve_parallel_flags`."""
    return format_serve_parallel_flags(tp_size, ep_size, pp_size)


def _parse_disagg_role_instances(
    disagg_spec: Mapping[str, Any],
    *,
    role: Literal["ctx", "gen"],
    gpus_per_node: int,
) -> tuple[tuple[int, ...], tuple[int, ...], dict[str, Any], dict[str, str]]:
    """Return ``(nodes_per_inst, gpus_per_inst, merged_cfg, role_env)`` for ``ctx`` or ``gen``."""
    long_name = "context" if role == "ctx" else "generation"
    alt_prefix = "prefill" if role == "ctx" else "decode"
    servers_key = "context_servers" if role == "ctx" else "generation_servers"
    pools_key = f"{role}_pools"
    role_block = disagg_spec.get(role)
    if not isinstance(role_block, Mapping):
        role_block = disagg_spec.get(long_name)
    if not isinstance(role_block, Mapping):
        role_block = disagg_spec.get(alt_prefix)
    if not isinstance(role_block, Mapping):
        role_block = disagg_spec.get(servers_key)
    role_map: Mapping[str, Any] = role_block if isinstance(role_block, Mapping) else {}

    raw_cfg: Any = None
    for cfg_key in (
        f"{role}_config",
        f"{role}_config_yaml",
        f"{role}_config_path",
        f"{role}_seed_config",
        f"{role}_seed",
        f"{alt_prefix}_config",
        f"{alt_prefix}_config_yaml",
        f"{alt_prefix}_config_path",
        f"{alt_prefix}_seed_config",
    ):
        if disagg_spec.get(cfg_key) is not None:
            raw_cfg = disagg_spec.get(cfg_key)
            break
    if raw_cfg is None:
        raw_cfg = (
            role_map.get("config")
            if role_map.get("config") is not None
            else role_map.get("config_path")
        )
    role_cfg = _load_yaml_mapping(raw_cfg)
    if not role_cfg and role_map:
        cfg_candidate = {
            k: v
            for k, v in role_map.items()
            if k not in ("num_instances", "instances", "nodes", "gpus", "env", "router", "urls")
        }
        role_cfg = _load_yaml_mapping(cfg_candidate)

    raw_env = (
        disagg_spec.get(f"{role}_env")
        or disagg_spec.get(f"{alt_prefix}_env")
        or role_map.get("env")
        or {}
    )
    role_env = {str(k): str(v) for k, v in raw_env.items()} if isinstance(raw_env, Mapping) else {}

    pools = disagg_spec.get(pools_key)
    if isinstance(pools, Sequence) and not isinstance(pools, (str, bytes)) and len(pools) > 0:
        nodes_list: list[int] = []
        gpus_list: list[int] = []
        for idx, pool in enumerate(pools):
            if not isinstance(pool, Mapping):
                raise ValueError(f"{pools_key}[{idx}] must be a mapping")
            p_cfg = _load_yaml_mapping(pool.get("config") or pool)
            if not role_cfg and p_cfg:
                role_cfg = p_cfg
            p_gpn = _positive_int(pool.get("gpus_per_node")) or gpus_per_node
            p_nodes = _positive_int(pool.get("nodes"))
            p_gpus = _positive_int(pool.get("gpus") or pool.get("num_gpus"))
            if p_gpus is None and p_cfg:
                p_gpus = _gpus_from_serving_config(p_cfg)
            if p_nodes is None and p_gpus is not None:
                p_nodes = max(1, math.ceil(p_gpus / p_gpn))
            elif p_nodes is not None and p_gpus is None:
                p_gpus = p_nodes * p_gpn
            elif p_nodes is None and p_gpus is None:
                p_nodes = 1
                p_gpus = p_gpn
            assert p_nodes is not None and p_gpus is not None
            nodes_list.append(p_nodes)
            gpus_list.append(p_gpus)
        return tuple(nodes_list), tuple(gpus_list), role_cfg, role_env

    raw_nodes: Any = None
    for nodes_key in (
        f"{role}_nodes",
        f"{role}_nodes_per_instance",
        f"{alt_prefix}_nodes",
        f"{alt_prefix}_nodes_per_instance",
    ):
        if disagg_spec.get(nodes_key) is not None:
            raw_nodes = disagg_spec.get(nodes_key)
            break
    if raw_nodes is None:
        raw_nodes = role_map.get("nodes")

    raw_gpus: Any = None
    for gpus_key in (
        f"{role}_gpus",
        f"{role}_gpus_per_instance",
        f"{role}_world_size",
        f"{alt_prefix}_gpus",
        f"{alt_prefix}_gpus_per_instance",
        f"{alt_prefix}_world_size",
    ):
        if disagg_spec.get(gpus_key) is not None:
            raw_gpus = disagg_spec.get(gpus_key)
            break
    if raw_gpus is None:
        raw_gpus = role_map.get("gpus")

    if isinstance(raw_nodes, Sequence) and not isinstance(raw_nodes, (str, bytes)):
        parsed_nodes = [_positive_int(n) for n in raw_nodes]
        if not parsed_nodes or any(n is None for n in parsed_nodes):
            raise ValueError(f"{role}_nodes list must contain positive integers: {raw_nodes!r}")
        nodes_tuple = tuple(int(n) for n in parsed_nodes if n is not None)
        if isinstance(raw_gpus, Sequence) and not isinstance(raw_gpus, (str, bytes)):
            if len(raw_gpus) != len(nodes_tuple):
                raise ValueError(
                    f"{role}_gpus length ({len(raw_gpus)}) != {role}_nodes length ({len(nodes_tuple)})"
                )
            parsed_gpus = [_positive_int(g) for g in raw_gpus]
            if any(g is None for g in parsed_gpus):
                raise ValueError(f"{role}_gpus list must contain positive integers: {raw_gpus!r}")
            gpus_tuple = tuple(int(g) for g in parsed_gpus if g is not None)
        else:
            per_inst_gpu = _positive_int(raw_gpus)
            gpus_tuple = tuple(
                per_inst_gpu if per_inst_gpu is not None else (n * gpus_per_node)
                for n in nodes_tuple
            )
        return nodes_tuple, gpus_tuple, role_cfg, role_env

    short_count_key = "p" if role == "ctx" else "d"
    upper_count_key = "P" if role == "ctx" else "D"
    count = (
        _positive_int(disagg_spec.get(f"{role}_instances"))
        or _positive_int(disagg_spec.get(f"num_{role}_instances"))
        or _positive_int(disagg_spec.get(f"num_{role}_servers"))
        or _positive_int(disagg_spec.get(f"{role}_replicas"))
        or _positive_int(disagg_spec.get(f"{role}_count"))
        or _positive_int(disagg_spec.get(f"{role}_workers"))
        or _positive_int(disagg_spec.get(f"{alt_prefix}_instances"))
        or _positive_int(disagg_spec.get(f"num_{alt_prefix}_instances"))
        or _positive_int(disagg_spec.get(short_count_key))
        or _positive_int(disagg_spec.get(upper_count_key))
        or _positive_int(role_map.get("num_instances"))
        or _positive_int(role_map.get("instances"))
        or 1
    )

    inst_nodes = _positive_int(raw_nodes)
    inst_gpus = _positive_int(raw_gpus)
    if inst_gpus is None and role_cfg:
        inst_gpus = _gpus_from_serving_config(role_cfg)
    if inst_nodes is None and inst_gpus is not None:
        inst_nodes = max(1, math.ceil(inst_gpus / gpus_per_node))
    elif inst_nodes is not None and inst_gpus is None:
        inst_gpus = inst_nodes * gpus_per_node
    elif inst_nodes is None and inst_gpus is None:
        inst_nodes = 1
        inst_gpus = gpus_per_node

    assert inst_nodes is not None and inst_gpus is not None
    return (inst_nodes,) * count, (inst_gpus,) * count, role_cfg, role_env


def _infer_required_gpus(
    task: Any,
    *,
    sweep_points: Sequence[Mapping[str, Any]] | None = None,
    base_config_yaml: str = "",
    disagg_spec: Mapping[str, Any] | None = None,
    default_gpus: int = DEFAULT_GPUS_PER_NODE,
    gpus_per_node: int | None = None,
) -> int:
    """Infer true GPU requirement for Agg (single/multi-node) or Disagg ``xPyD`` workloads."""
    fallback = _positive_int(default_gpus) or DEFAULT_GPUS_PER_NODE
    gpn = _positive_int(gpus_per_node) or fallback

    eff_disagg: Mapping[str, Any] | None = disagg_spec if isinstance(disagg_spec, Mapping) else None
    if eff_disagg is None and sweep_points:
        first_pt = sweep_points[0]
        if isinstance(first_pt, Mapping) and isinstance(first_pt.get("disagg_spec"), Mapping):
            eff_disagg = first_pt["disagg_spec"]
    if eff_disagg is None:
        task_disagg = _extract_attr_or_key(task, "disagg_spec")
        if isinstance(task_disagg, Mapping):
            eff_disagg = task_disagg

    if eff_disagg is not None:
        disagg_gpn = _positive_int(eff_disagg.get("gpus_per_node")) or gpn
        has_pool_spec = any(
            eff_disagg.get(k) is not None
            for k in (
                "ctx_instances",
                "gen_instances",
                "num_ctx_instances",
                "num_gen_instances",
                "num_ctx_servers",
                "num_gen_servers",
                "ctx_replicas",
                "gen_replicas",
                "prefill_instances",
                "decode_instances",
                "ctx_nodes",
                "gen_nodes",
                "ctx_nodes_per_instance",
                "gen_nodes_per_instance",
                "ctx_gpus",
                "gen_gpus",
                "ctx_gpus_per_instance",
                "gen_gpus_per_instance",
                "ctx_world_size",
                "gen_world_size",
                "ctx_pools",
                "gen_pools",
                "ctx_config",
                "gen_config",
                "ctx_seed_config",
                "gen_seed_config",
                "prefill_config",
                "decode_config",
                "context_servers",
                "generation_servers",
                "ctx",
                "gen",
                "prefill",
                "decode",
                "p",
                "d",
                "P",
                "D",
            )
        )
        if has_pool_spec:
            _, ctx_gpus, _, _ = _parse_disagg_role_instances(
                eff_disagg, role="ctx", gpus_per_node=disagg_gpn
            )
            _, gen_gpus, _, _ = _parse_disagg_role_instances(
                eff_disagg, role="gen", gpus_per_node=disagg_gpn
            )
            total = sum(ctx_gpus) + sum(gen_gpus)
            if total > 0:
                return total
        fallback_disagg = _gpus_from_serving_config(eff_disagg)
        if fallback_disagg is not None:
            return fallback_disagg

    if sweep_points:
        inferred_pts: list[int] = []
        for pt in sweep_points:
            if not isinstance(pt, Mapping):
                continue
            direct = _gpus_from_serving_config(pt)
            if direct is not None:
                inferred_pts.append(direct)
                continue
            for cfg_key in ("seed_config", "base_config", "base_config_path", "config"):
                if pt.get(cfg_key) is not None:
                    cfg_map = _load_yaml_mapping(pt.get(cfg_key))
                    cfg_gpus = _gpus_from_serving_config(cfg_map)
                    if cfg_gpus is not None:
                        inferred_pts.append(cfg_gpus)
                        break
        if inferred_pts:
            return max(inferred_pts)

    if base_config_yaml and base_config_yaml.strip():
        base_map = _load_yaml_mapping(base_config_yaml)
        base_gpus = _gpus_from_serving_config(base_map)
        if base_gpus is not None:
            return base_gpus

    for key in ("total_gpus", "num_gpus", "gpus", "world_size"):
        val = _positive_int(_extract_attr_or_key(task, key))
        if val is not None:
            return val
    for cfg_key in ("seed_config", "base_config", "config"):
        raw_cfg = _extract_attr_or_key(task, cfg_key)
        if raw_cfg is not None:
            cfg_gpus = _gpus_from_serving_config(_load_yaml_mapping(raw_cfg))
            if cfg_gpus is not None:
                return cfg_gpus

    return fallback


_SLURM_FIRST_HOST_PY = (
    "import re, sys; "
    "s = sys.argv[1].strip(); "
    "d = 0; end = len(s)\n"
    "for i, ch in enumerate(s):\n"
    "  if ch == '[': d += 1\n"
    "  elif ch == ']': d = max(0, d - 1)\n"
    "  elif ch == ',' and d == 0: end = i; break\n"
    "seg = s[:end]; "
    "m = re.match(r'^([^\\[\\]]+)\\[([^\\]]+)\\](.*)$', seg); "
    'print(f\'{m.group(1)}{m.group(2).split(",", 1)[0].split("-", 1)[0]}{m.group(3)}\' if m else seg)'
)

_HEALTH_CHECK_PY = "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=3)"

_DONE_RECEIPT_PY = (
    "import json, os, sys, time; from pathlib import Path; "
    "jp, rp, rc_s, jid, tok, dep, ns, gs = sys.argv[1:9]; "
    "mode = sys.argv[9] if len(sys.argv) > 9 and sys.argv[9] else 'multistep'; "
    "rc_i = int(rc_s); "
    "reason = 'exit' if rc_i == 0 else ('timeout' if rc_i == 124 else 'error'); "
    "payload = {'job_id': jid, 'rc': rc_i, 'reason': reason, 'token': tok, "
    "'execution_mode': mode, 'deployment': dep, 'nodes': int(ns), "
    "'total_gpus': int(gs), 'finished_at': time.time()}; "
    "Path(jp).parent.mkdir(parents=True, exist_ok=True); "
    "tj = f'{jp}.tmp.{os.getpid()}'; tr = f'{rp}.tmp.{os.getpid()}'; "
    "Path(tj).write_text(json.dumps(payload, indent=2, sort_keys=True) + '\\n', encoding='utf-8'); "
    "os.replace(tj, jp); "
    "Path(tr).write_text(f'{rc_i}\\n', encoding='utf-8'); "
    "os.replace(tr, rp)"
)

_DISAGG_CONFIG_RENDER_PY = (
    "import json, os, sys, yaml; from pathlib import Path\n"
    "cfg_path, out_copy, head_node, port_s, spec_json = sys.argv[1:6]\n"
    "spec = json.loads(spec_json)\n"
    "ctx_urls = [Path(p).read_text(encoding='utf-8').strip() for p in spec['ctx_files']]\n"
    "gen_urls = [Path(p).read_text(encoding='utf-8').strip() for p in spec['gen_files']]\n"
    "doc = {\n"
    "    'hostname': head_node,\n"
    "    'port': int(port_s),\n"
    "    'backend': 'pytorch',\n"
    "    'context_servers': {\n"
    "        'num_instances': len(ctx_urls),\n"
    "        'urls': ctx_urls,\n"
    "        'router': spec['ctx_router_config'],\n"
    "    },\n"
    "    'generation_servers': {\n"
    "        'num_instances': len(gen_urls),\n"
    "        'urls': gen_urls,\n"
    "        'router': spec['gen_router_config'],\n"
    "    },\n"
    "    'gen_strip_message_history': bool(spec['gen_strip_message_history']),\n"
    "    'gen_tokids_ctxbytes': bool(spec['gen_tokids_ctxbytes']),\n"
    "    'server_keep_alive_timeout': int(spec['server_keep_alive_timeout']),\n"
    "}\n"
    "hdr = spec.get('conversation_affinity_header_for_subagents') or ''\n"
    "if hdr:\n"
    "    doc['conversation_affinity_header_for_subagents'] = hdr\n"
    "auth = spec.get('internal_request_auth_key') or ''\n"
    "if auth:\n"
    "    doc['internal_request_auth_key'] = auth\n"
    "text = yaml.safe_dump(doc, sort_keys=False)\n"
    "for target in (cfg_path, out_copy):\n"
    "    Path(target).parent.mkdir(parents=True, exist_ok=True)\n"
    "    tmp = f'{target}.tmp.{os.getpid()}'\n"
    "    Path(tmp).write_text(text, encoding='utf-8')\n"
    "    os.replace(tmp, target)\n"
)


def _render_head_node_lines(
    head_node_env: str,
    *,
    python_bin: str,
    endpoint_file: str = "",
) -> list[str]:
    lines = [
        f"_PERFOPT_HEAD_ENV={shlex.quote(head_node_env)}",
        'HEAD_NODE="${!_PERFOPT_HEAD_ENV:-${PERFOPT_HEAD_NODE:-${HEAD_NODE:-}}}"',
    ]
    if endpoint_file:
        lines.extend(
            [
                f'if [[ -z "$HEAD_NODE" && -s {shlex.quote(endpoint_file)} ]]; then',
                f'  _ep_raw="$(cat {shlex.quote(endpoint_file)})"',
                '  HEAD_NODE="${_ep_raw%%:*}"',
                "fi",
            ]
        )
    lines.extend(
        [
            'if [[ -z "$HEAD_NODE" ]] && command -v scontrol >/dev/null 2>&1 '
            '&& [[ -n "${SLURM_JOB_NODELIST:-}" ]]; then',
            '  HEAD_NODE="$(scontrol show hostnames "$SLURM_JOB_NODELIST" 2>/dev/null | head -n1 || true)"',
            "fi",
            'if [[ -z "$HEAD_NODE" && -n "${SLURM_JOB_NODELIST:-${SLURM_NODELIST:-}}" ]]; then',
            f'  HEAD_NODE="$({shlex.quote(python_bin)} -c {shlex.quote(_SLURM_FIRST_HOST_PY)} '
            '"${SLURM_JOB_NODELIST:-${SLURM_NODELIST:-}}" 2>/dev/null || true)"',
            "fi",
            'if [[ -z "$HEAD_NODE" ]]; then',
            '  HEAD_NODE="$(hostname -f 2>/dev/null || hostname)"',
            "fi",
            "export HEAD_NODE",
            f'export {head_node_env}="$HEAD_NODE"',
        ]
    )
    return lines


def _render_autotuner_rank_lines(subdir: str = "") -> list[str]:
    """Delegate per-rank AutoTuner warm-seeding to :func:`common_runtime.render_unified_autotuner_cache_lines`."""
    del subdir
    return render_unified_autotuner_cache_lines()


def _render_provenance_probe_cmd(
    python_bin: str,
    out_file: str,
    *,
    repo_dir: str,
    commit_sha: str = "",
) -> str:
    probe_py = (
        "import importlib.util, json, os, sys; from pathlib import Path; "
        "out_path, repo_dir, exp_sha = sys.argv[1:4]; "
        "spec = importlib.util.find_spec('tensorrt_llm'); "
        "origin = os.path.realpath(spec.origin) if (spec and spec.origin) else ''; "
        "sha_file = Path(repo_dir) / '.staged_commit_sha'; "
        "staged = sha_file.read_text(encoding='utf-8').strip() if sha_file.is_file() else ''; "
        "origin_ok = bool(origin and origin.startswith(os.path.realpath(repo_dir))); "
        "sha_ok = (not exp_sha) or (not staged) or staged.startswith(exp_sha) or exp_sha.startswith(staged); "
        "payload = {'ok': bool(origin_ok and sha_ok), 'origin': origin, 'repo_dir': repo_dir, "
        "'expected_commit_sha': exp_sha, 'staged_commit_sha': staged}; "
        "Path(out_path).parent.mkdir(parents=True, exist_ok=True); "
        "Path(out_path).write_text(json.dumps(payload, indent=2, sort_keys=True) + '\\n', encoding='utf-8')"
    )
    return (
        f"{shlex.quote(python_bin)} -c {shlex.quote(probe_py)} "
        f"{shlex.quote(out_file)} {shlex.quote(repo_dir)} {shlex.quote(commit_sha)}"
    )


def _render_triton_rank_cache_lines(step_tag: str) -> list[str]:
    """Delegate node-local Triton cache isolation to :func:`common_runtime.render_triton_local_cache_lines`."""
    return render_triton_local_cache_lines(step_tag)


def _render_service_status_trap_lines(
    *,
    service_status_dir: str,
    step_name: str,
) -> list[str]:
    status_file = f"{service_status_dir.rstrip('/')}/{step_name}.rc"
    return [
        f"_PERFOPT_SVC_STATUS_DIR={shlex.quote(service_status_dir.rstrip('/'))}",
        f"_PERFOPT_SVC_RC_FILE={shlex.quote(status_file)}",
        'mkdir -p "$_PERFOPT_SVC_STATUS_DIR"',
        '_PERFOPT_SVC_PID=""',
        '_PERFOPT_TRITON_LOCAL_DIR=""',
        "_PERFOPT_SVC_RECORDED=0",
        "_write_service_rc() {",
        '  local _rc="${1:-$?}"',
        '  if [[ "$_PERFOPT_SVC_RECORDED" -eq 0 ]]; then',
        "    _PERFOPT_SVC_RECORDED=1",
        '    mkdir -p "$_PERFOPT_SVC_STATUS_DIR" 2>/dev/null || true',
        '    if [[ "$_rc" -ne 0 || ! -s "$_PERFOPT_SVC_RC_FILE" ]]; then',
        '      local _tmp="${_PERFOPT_SVC_RC_FILE}.tmp.${SLURM_PROCID:-0}.$$"',
        '      printf \'%s\\n\' "$_rc" > "$_tmp" 2>/dev/null '
        '&& mv -f "$_tmp" "$_PERFOPT_SVC_RC_FILE" 2>/dev/null || true',
        "    fi",
        "  fi",
        "}",
        "_cleanup_service() {",
        '  local _rc="${1:-$?}"',
        "  trap - EXIT INT TERM",
        '  if [[ -n "${_PERFOPT_SVC_PID:-}" ]]; then',
        '    kill -TERM -- "-${_PERFOPT_SVC_PID}" 2>/dev/null || true',
        '    if kill -0 "${_PERFOPT_SVC_PID}" 2>/dev/null; then',
        '      kill -TERM "${_PERFOPT_SVC_PID}" 2>/dev/null || true',
        "    fi",
        "    for _ in 1 2 3 4 5; do",
        '      kill -0 "${_PERFOPT_SVC_PID}" 2>/dev/null || break',
        "      sleep 1",
        "    done",
        '    kill -KILL -- "-${_PERFOPT_SVC_PID}" 2>/dev/null || true',
        '    kill -KILL "${_PERFOPT_SVC_PID}" 2>/dev/null || true',
        '    wait "${_PERFOPT_SVC_PID}" 2>/dev/null || true',
        "  fi",
        '  if [[ -n "${_PERFOPT_TRITON_LOCAL_DIR:-}" ]]; then',
        '    rm -rf "$_PERFOPT_TRITON_LOCAL_DIR" 2>/dev/null || true',
        "  fi",
        '  _write_service_rc "$_rc"',
        '  exit "$_rc"',
        "}",
        "trap '_cleanup_service \"$?\"' EXIT",
        "trap '_cleanup_service 130' INT",
        "trap '_cleanup_service 143' TERM",
    ]


def _render_service_launch_lines(launch_cmd: str) -> list[str]:
    return [
        "set +e",
        "set -m",
        f"{launch_cmd} &",
        "_PERFOPT_SVC_PID=$!",
        "set +m",
        'wait "$_PERFOPT_SVC_PID"',
        "_PERFOPT_SVC_EXIT=$?",
        '_PERFOPT_SVC_PID=""',
        'exit "$_PERFOPT_SVC_EXIT"',
    ]


def _render_service_status_check_lines(service_status_dir: str) -> list[str]:
    return [
        f"SERVICE_STATUS_DIR={shlex.quote(service_status_dir.rstrip('/'))}",
        'mkdir -p "$SERVICE_STATUS_DIR"',
        "_check_service_failures() {",
        "  local _rc_file _svc_name _svc_rc",
        '  for _rc_file in "$SERVICE_STATUS_DIR"/*.rc; do',
        '    [[ -e "$_rc_file" ]] || continue',
        '    if [[ -s "$_rc_file" ]]; then',
        '      _svc_name="$(basename "$_rc_file" .rc)"',
        '      _svc_rc="$(head -n 1 "$_rc_file" | tr -d \'[:space:]\')"',
        '      echo "multistep: service step ${_svc_name} exited prematurely '
        '(rc=${_svc_rc:-unknown}, status_file=${_rc_file})" >&2',
        '      if [[ "$_svc_rc" =~ ^[1-9][0-9]*$ && "$_svc_rc" -le 255 ]]; then',
        '        exit "$_svc_rc"',
        "      fi",
        "      exit 1",
        "    fi",
        "  done",
        "}",
    ]


def _render_health_wait_lines(
    url_var: str,
    *,
    python_bin: str,
    ready_timeout_s: int,
    pid_var: str = "",
    log_hint: str = "",
    check_service_failures: bool = False,
    endpoint_file: str = "",
    endpoint_host_var: str = "",
    endpoint_port: int | None = None,
) -> list[str]:
    lines = [
        f"READY_TIMEOUT={max(1, int(ready_timeout_s))}",
        "START_TS=$(date +%s)",
        "while true; do",
    ]
    if check_service_failures:
        lines.append("  _check_service_failures")
    if pid_var:
        lines.extend(
            [
                f'  if [[ -n "${{{pid_var}:-}}" ]] && ! kill -0 "${{{pid_var}}}" 2>/dev/null; then',
                f'    echo "multistep: process {pid_var} exited prematurely ({log_hint})" >&2',
                "    exit 1",
                "  fi",
            ]
        )
    if endpoint_file and endpoint_host_var and endpoint_port is not None:
        lines.extend(
            [
                f"  if [[ -s {shlex.quote(endpoint_file)} ]]; then",
                f'    _ep_raw="$(cat {shlex.quote(endpoint_file)})"',
                '    _ep_host="${_ep_raw%%:*}"',
                '    if [[ -n "$_ep_host" ]]; then',
                f'      {endpoint_host_var}="$_ep_host"',
                f"      export {endpoint_host_var}",
                f'      {url_var}="http://${{{endpoint_host_var}}}:{int(endpoint_port)}/health"',
                "    fi",
                "  fi",
            ]
        )
    py_health = f"{shlex.quote(python_bin)} -c {shlex.quote(_HEALTH_CHECK_PY)}"
    lines.extend(
        [
            "  if command -v curl >/dev/null 2>&1; then",
            f'    if curl -sf --max-time 3 "${{{url_var}}}" >/dev/null 2>&1; then break; fi',
            "  else",
            f'    if {py_health} "${{{url_var}}}" >/dev/null 2>&1; then break; fi',
            "  fi",
            "  NOW_TS=$(date +%s)",
            "  if (( NOW_TS - START_TS >= READY_TIMEOUT )); then",
            f'    echo "multistep: timed out after ${{READY_TIMEOUT}}s waiting for ${{{url_var}}}" >&2',
            "    exit 124",
            "  fi",
            "  sleep 2",
            "done",
        ]
    )
    return lines


def _render_write_done_receipt_fn_lines(
    *,
    python_bin: str,
    job_id: str,
    token: str,
    deployment: str,
    nodes: int,
    total_gpus: int,
    execution_mode: str = "multistep",
    rank0_only: bool = False,
) -> list[str]:
    guard = (
        '  if [[ "$NODE_RANK" != "0" || "${_DONE_RECEIPT_WRITTEN:-0}" -ne 0 ]]; then'
        if rank0_only
        else '  if [[ "${_DONE_RECEIPT_WRITTEN:-0}" -ne 0 ]]; then'
    )
    return [
        "write_done_receipt() {",
        '  local _receipt_rc="${1:-0}"',
        guard,
        "    return 0",
        "  fi",
        "  _DONE_RECEIPT_WRITTEN=1",
        '  mkdir -p "$DONE_DIR" 2>/dev/null || true',
        (
            f"  {shlex.quote(python_bin)} -c {shlex.quote(_DONE_RECEIPT_PY)} "
            '"$DONE_JSON" "$DONE_RC" "$_receipt_rc" '
            f"{shlex.quote(job_id)} {shlex.quote(token)} {shlex.quote(deployment)} "
            f"{int(nodes)} {int(total_gpus)} {shlex.quote(execution_mode)} || {{"
        ),
        '    printf \'%s\\n\' "$_receipt_rc" > "${DONE_RC}.tmp.$$" && mv -f "${DONE_RC}.tmp.$$" "$DONE_RC" || true',
        "  }",
        "}",
    ]


def _render_done_receipt_trap_lines(
    *,
    python_bin: str,
    spool_dir: str,
    job_id: str,
    token: str,
    deployment: str,
    nodes: int,
    total_gpus: int,
    proxy_pid_var: str = "",
    execution_mode: str = "multistep",
) -> list[str]:
    done_dir = f"{spool_dir.rstrip('/')}/done"
    done_json = f"{done_dir}/{job_id}.json"
    done_rc = f"{done_dir}/{job_id}.rc"
    lines = [
        f"DONE_DIR={shlex.quote(done_dir)}",
        f"DONE_JSON={shlex.quote(done_json)}",
        f"DONE_RC={shlex.quote(done_rc)}",
        'mkdir -p "$DONE_DIR"',
        "_DONE_RECEIPT_WRITTEN=0",
        "BENCH_OK=0",
        *_render_write_done_receipt_fn_lines(
            python_bin=python_bin,
            job_id=job_id,
            token=token,
            deployment=deployment,
            nodes=nodes,
            total_gpus=total_gpus,
            execution_mode=execution_mode,
        ),
        "cleanup_main() {",
        '  local rc="${1:-$?}"',
        "  trap - EXIT INT TERM",
        '  if [[ "$rc" -eq 0 && "${BENCH_OK:-0}" -ne 1 ]]; then',
        "    rc=143",
        "  fi",
    ]
    if proxy_pid_var:
        lines.extend(
            [
                f'  if [[ -n "${{{proxy_pid_var}:-}}" ]] && kill -0 "${{{proxy_pid_var}}}" 2>/dev/null; then',
                f'    kill -TERM -- "-${{{proxy_pid_var}}}" 2>/dev/null || true',
                f'    kill -TERM "${{{proxy_pid_var}}}" 2>/dev/null || true',
                "    sleep 2",
                f'    kill -KILL -- "-${{{proxy_pid_var}}}" 2>/dev/null || true',
                f'    kill -KILL "${{{proxy_pid_var}}}" 2>/dev/null || true',
                f'    wait "${{{proxy_pid_var}}}" 2>/dev/null || true',
                "  fi",
            ]
        )
    lines.extend(
        [
            '  write_done_receipt "$rc"',
            '  exit "$rc"',
            "}",
            "trap 'cleanup_main \"$?\"' EXIT",
            "trap 'exit 130' INT",
            "trap 'exit 143' TERM",
        ]
    )
    return lines


def _render_harness_driver_dispatch_lines(
    *,
    python_bin: str,
    driver_path: str,
    spec_path: str,
    mode: Literal["agg", "disagg"],
    host_var: str = "",
    port_var: str = "",
    server_pid_var: str = "",
    indent: str = "",
    exec_driver: bool = False,
    require_driver: bool = False,
) -> list[str]:
    cmd_parts = [
        shlex.quote(python_bin),
        '"$_HARNESS_DRIVER"',
        "--mode",
        shlex.quote(mode),
        "--spec-json",
        '"$_HARNESS_SPEC"',
    ]
    if mode == "agg":
        if host_var:
            cmd_parts.extend(["--server-host", f'"${{{host_var}:-}}"'])
    else:
        if host_var:
            cmd_parts.extend(["--proxy-host", f'"${{{host_var}:-}}"'])
        if port_var:
            cmd_parts.extend(["--proxy-port", f'"${{{port_var}:-0}}"'])
    if server_pid_var:
        cmd_parts.extend(["--server-pid", f'"${{{server_pid_var}:-0}}"'])
    cmd_str = " ".join(cmd_parts)
    if exec_driver:
        return [
            f"{indent}_HARNESS_DRIVER={shlex.quote(driver_path)}",
            f"{indent}_HARNESS_SPEC={shlex.quote(spec_path)}",
            f"{indent}exec {cmd_str}",
        ]
    if require_driver:
        return [
            f"{indent}_HARNESS_DRIVER={shlex.quote(driver_path)}",
            f"{indent}_HARNESS_SPEC={shlex.quote(spec_path)}",
            f"{indent}_DRV_RC=0",
            f"{indent}{cmd_str} || _DRV_RC=$?",
            f'{indent}if [[ "$_DRV_RC" -eq 0 ]]; then',
            f"{indent}  BENCH_OK=1",
            f"{indent}fi",
            f'{indent}if [[ -s "$DONE_RC" ]]; then',
            f"{indent}  _DONE_RECEIPT_WRITTEN=1",
            f"{indent}fi",
            f'{indent}exit "$_DRV_RC"',
        ]
    return [
        f"{indent}_HARNESS_DRIVER={shlex.quote(driver_path)}",
        f"{indent}_HARNESS_SPEC={shlex.quote(spec_path)}",
        f'{indent}if [[ -f "$_HARNESS_DRIVER" && -f "$_HARNESS_SPEC" ]]; then',
        f"{indent}  _DRV_RC=0",
        f"{indent}  {cmd_str} || _DRV_RC=$?",
        f'{indent}  if [[ "$_DRV_RC" -eq 0 ]]; then',
        f"{indent}    BENCH_OK=1",
        f"{indent}  fi",
        f'{indent}  if [[ -s "$DONE_RC" ]]; then',
        f"{indent}    _DONE_RECEIPT_WRITTEN=1",
        f"{indent}  fi",
        f'{indent}  exit "$_DRV_RC"',
        f"{indent}fi",
    ]


def _render_subnode_cuda_visible_devices_lines(devices: Sequence[int]) -> list[str]:
    """Slice inherited ``CUDA_VISIBLE_DEVICES`` to the subset of indices in ``devices``."""
    indices = " ".join(str(int(d)) for d in devices)
    fallback = ",".join(str(int(d)) for d in devices)
    return [
        'if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then',
        '  IFS="," read -r -a _PERFOPT_NODE_DEVS <<< "$CUDA_VISIBLE_DEVICES"',
        '  _PERFOPT_SLICE=""',
        f"  for _di in {indices}; do",
        '    _dev="${_PERFOPT_NODE_DEVS[$_di]:-$_di}"',
        '    _PERFOPT_SLICE="${_PERFOPT_SLICE:+${_PERFOPT_SLICE},}${_dev}"',
        "  done",
        '  export CUDA_VISIBLE_DEVICES="$_PERFOPT_SLICE"',
        "  unset _PERFOPT_NODE_DEVS _PERFOPT_SLICE _di _dev",
        "else",
        f"  export CUDA_VISIBLE_DEVICES={shlex.quote(fallback)}",
        "fi",
    ]


@dataclass(frozen=True)
class MultiStepTopologyPlan:
    """Resolved multi-node Agg or disaggregated ``xPyD`` container-step execution plan."""

    deployment: Literal["agg", "disagg"]
    topology_label: str
    nodes: int
    gpus_per_node: int
    total_gpus: int
    steps: tuple[BrokerStepSpec, ...]
    ctx_instances: int = 0
    gen_instances: int = 0
    ctx_nodes_per_instance: tuple[int, ...] = ()
    gen_nodes_per_instance: tuple[int, ...] = ()
    ctx_gpus_per_instance: tuple[int, ...] = ()
    gen_gpus_per_instance: tuple[int, ...] = ()
    proxy_port: int = DEFAULT_MULTISTEP_SERVER_PORT
    server_port: int = DEFAULT_MULTISTEP_SERVER_PORT
    head_node_env: str = DEFAULT_HEAD_NODE_ENV
    service_status_dir: str = ""
    service_step_names: tuple[str, ...] = ()
    worlds: tuple[WorldSpec, ...] = ()
    staged_files: dict[str, bytes] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this topology plan to a JSON-compatible dictionary."""
        return {
            "deployment": self.deployment,
            "topology_label": self.topology_label,
            "nodes": self.nodes,
            "gpus_per_node": self.gpus_per_node,
            "total_gpus": self.total_gpus,
            "num_steps": len(self.steps),
            "steps": [step.to_dict() for step in self.steps],
            "ctx_instances": self.ctx_instances,
            "gen_instances": self.gen_instances,
            "ctx_nodes_per_instance": list(self.ctx_nodes_per_instance),
            "gen_nodes_per_instance": list(self.gen_nodes_per_instance),
            "ctx_gpus_per_instance": list(self.ctx_gpus_per_instance),
            "gen_gpus_per_instance": list(self.gen_gpus_per_instance),
            "proxy_port": self.proxy_port,
            "server_port": self.server_port,
            "head_node_env": self.head_node_env,
            "service_status_dir": self.service_status_dir,
            "service_step_names": list(self.service_step_names),
            "worlds": [world.to_dict() for world in self.worlds],
        }


def build_multinode_or_disagg_steps(
    *,
    job_id: str,
    container_image: str,
    mounts: Sequence[str],
    container_workdir: str,
    container_run_dir: str,
    container_out_dir: str,
    container_spool_dir: str,
    checkpoint_path: str = DEFAULT_CHECKPOINT_MOUNT,
    deployment: str = "agg",
    total_gpus: int | None = None,
    gpus_per_node: int = DEFAULT_GPUS_PER_NODE,
    base_config_yaml: str = "",
    overlay_mapping: Mapping[str, Any] | Path | CandidateOverlay | None = None,
    locked_invariants: Mapping[str, Any] | Sequence[tuple[str, Any]] = (),
    disagg_spec: Mapping[str, Any] | None = None,
    bench_commands: Sequence[str] | None = None,
    concurrency: int | None = None,
    run_l1_logits: bool = False,
    ready_timeout_s: int = DEFAULT_SERVER_READY_TIMEOUT_S,
    server_port: int = DEFAULT_MULTISTEP_SERVER_PORT,
    env: Mapping[str, str] | None = None,
    python_bin: str = "/usr/bin/python3",
    commit_sha: str = "",
    token: str = "",
    head_node_env: str | None = None,
    unset_forced_al: bool = False,
    profile_mode: bool = False,
    setup: Sequence[str] = (),
    stage_unpack_lines: Sequence[str] = (),
    step_container_workdir: str | None = None,
    use_harness_driver: bool | None = None,
) -> MultiStepTopologyPlan:
    """Build a multi-step container plan for multi-node Agg (2..4N) or Disagg ``xPyD`` (3..8N).

    Mode A (Multi-Node Agg): emits 2 steps — Step 0 launches ``trtllm-llmapi-launch trtllm-serve``
    across ``N`` nodes using Slurm PMIx ranks (``SLURM_PROCID``/``SLURM_LOCALID``, per-rank
    AutoTuner cache isolation, and provenance probe — zero single-node ``mpirun`` or loopback
    ``127.0.0.1``); Step 1 (main, ``overlap=True, relative=0``) waits for ``/health``, executes
    benchmark/accuracy commands against ``http://${HEAD_NODE}:${PORT}``, and atomically writes
    ``<spool>/done/<job_id>.{json,rc}``.

    Mode B (Disaggregated ``xPyD``): validates ``P + D + 1 <= 8`` steps, launches ``P`` CTX
    service steps (``CUDA_DEVICE_MAX_CONNECTIONS=32``, ``unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS``,
    ``ctx_<p>.endpoint``), ``D`` GEN service steps (``CUDA_DEVICE_MAX_CONNECTIONS=8``, preserving
    forced acceptance length, ``gen_<d>.endpoint``), and 1 final main step that renders
    ``disagg_server_config.yaml``, starts ``trtllm-serve disaggregated``, exports
    ``AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true``, runs the benchmark, and
    atomically writes ``<spool>/done/<job_id>.{json,rc}``.
    """
    safe_id = _validate_job_id(job_id)
    img = str(container_image).strip()
    if not img:
        raise ValueError("build_multinode_or_disagg_steps requires a non-empty container_image")
    gpn = _positive_int(gpus_per_node)
    if gpn is None:
        raise ValueError(f"gpus_per_node must be >= 1, got {gpus_per_node!r}")
    eff_head_env = (
        str(head_node_env).strip()
        if head_node_env is not None and str(head_node_env).strip()
        else default_broker_head_node_env()
    )
    if not _SAFE_ENV_KEY_RE.match(eff_head_env):
        raise ValueError(f"head_node_env must be a valid identifier, got {eff_head_env!r}")

    mounts_tuple = tuple(str(m).strip() for m in mounts if str(m).strip())
    run_dir = container_run_dir.rstrip("/")
    out_dir = container_out_dir.rstrip("/")
    spool_dir = container_spool_dir.rstrip("/")
    workdir = container_workdir.strip() or DEFAULT_REMOTE_WORKDIR
    unpack_lines = [str(line) for line in stage_unpack_lines if str(line).strip()]
    eff_step_workdir = (
        step_container_workdir.strip()
        if step_container_workdir and step_container_workdir.strip()
        else (DEFAULT_REMOTE_WORKDIR if unpack_lines else workdir)
    )
    ckpt = checkpoint_path.strip() or DEFAULT_CHECKPOINT_MOUNT
    setup_lines = [str(line) for line in setup if str(line).strip()]
    base_env: dict[str, str] = {str(k): str(v) for k, v in (env or {}).items()}
    if "CUDA_VISIBLE_DEVICES" in base_env:
        raise ValueError("refusing to hardcode CUDA_VISIBLE_DEVICES in multi-step environment")

    eff_deployment = str(deployment or "").strip().lower()
    if disagg_spec is not None:
        eff_deployment = "disagg"
    elif not eff_deployment:
        eff_deployment = "agg"
    if eff_deployment not in ("agg", "disagg"):
        raise ValueError(f"unsupported deployment {deployment!r}; expected 'agg' or 'disagg'")

    def _default_bench_cmds(base_url_expr: str) -> list[str]:
        if bench_commands:
            return [
                cmd.replace("__BASE_URL__", base_url_expr)
                .replace("__REMOTE_RUN_DIR__", run_dir)
                .replace("__REMOTE_OUT_DIR__", out_dir)
                for cmd in bench_commands
            ]
        conc_flag = (
            f" --concurrency {int(concurrency)}"
            if concurrency is not None
            and not isinstance(concurrency, bool)
            and int(concurrency) > 0
            else ""
        )
        cmds = [
            f'bash "{run_dir}/runner/run_bench.sh" '
            f'--base-url "{base_url_expr}" '
            f'--out-dir "{out_dir}/bench"{conc_flag}'
        ]
        if run_l1_logits:
            cmds.append(
                f'bash "{run_dir}/runner/run_accuracy.sh" '
                f'--mode l1 --base-url "{base_url_expr}" '
                f'--out-dir "{out_dir}/l1"'
            )
        return cmds

    staged_files: dict[str, bytes] = {}
    service_status_dir = f"{run_dir}/service_status"
    harness_driver_path = f"{spool_dir}/{COMPUTE_RUNTIME_DIRNAME}/harness_driver.py"
    harness_spec_path = f"{run_dir}/config/harness_driver_spec.json"
    python_path_lines = _render_python_bin_path_lines(python_bin)

    if eff_deployment == "agg":
        base_cfg, agg_overlay_env, agg_pre_launch_hooks = merge_serving_config_and_overlay(
            base_config_yaml,
            overlay_mapping,
            locked_invariants=locked_invariants,
        )
        merged_yaml = yaml.safe_dump(base_cfg, sort_keys=True)
        staged_files["config/merged_serving_config.yaml"] = merged_yaml.encode("utf-8")

        inferred_gpus = _positive_int(total_gpus) or _gpus_from_serving_config(base_cfg)
        if inferred_gpus is None:
            raise ValueError(
                "multi-node Agg plan requires total_gpus or tensor_parallel_size in base config"
            )
        nodes, agg_layout = plan_world_layout(
            [("agg_server", "agg", inferred_gpus)],
            gpus_per_node=gpn,
        )
        if nodes < 2:
            raise ValueError(
                f"multi-node Agg plan requires nodes >= 2 (total_gpus={inferred_gpus}, "
                f"gpus_per_node={gpn} yields nodes={nodes})"
            )
        agg_slot = agg_layout["agg_server"]

        tp_size, ep_size, pp_size = _derive_parallel_sizes(base_cfg, inferred_gpus)
        parallel_flags = _format_serve_parallel_flags(tp_size, ep_size, pp_size)
        if bool(base_cfg.get("enable_attention_dp")):
            topology_label = f"dep{inferred_gpus}"
        elif pp_size > 1:
            topology_label = f"tp{tp_size}pp{pp_size}"
        else:
            topology_label = f"tp{tp_size}"

        merged_cfg_path = f"{run_dir}/config/merged_serving_config.yaml"
        agg_ep_file = f"{run_dir}/endpoints/agg_server.endpoint"
        port = int(server_port)
        agg_world = WorldSpec(
            name="agg_server",
            role="agg",
            ranks=inferred_gpus,
            node=agg_slot.node,
            nodes=agg_slot.nodes,
            devices=agg_slot.devices,
            config_path=merged_cfg_path,
            env=dict(agg_overlay_env),
        )

        agg_base_env = dict(base_env)
        if unset_forced_al:
            agg_base_env.pop("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", None)
            agg_overlay_env.pop("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", None)
        agg_base_env_lines = _render_env_exports_with_pythonpath(
            agg_base_env, prepend_pythonpath=""
        )
        agg_role_env_lines = _render_env_exports_with_pythonpath(
            agg_overlay_env, prepend_pythonpath=workdir
        )
        serve_args = (
            f"trtllm-llmapi-launch trtllm-serve {shlex.quote(ckpt)} "
            f'--host "$STEP_HOST" --port {port} '
            f"{parallel_flags} "
            f"--extra_llm_api_options {shlex.quote(merged_cfg_path)}"
        )
        if profile_mode:
            launch_cmd = (
                f"bash {shlex.quote(run_dir + '/runner/run_profile.sh')} "
                f'--out-dir "{out_dir}/profile/rank-${{SLURM_PROCID:-0}}" -- '
                f"{serve_args}"
            )
        else:
            launch_cmd = serve_args

        srv_lines: list[str] = [
            "set -euo pipefail",
            *_render_service_status_trap_lines(
                service_status_dir=service_status_dir,
                step_name="agg_server",
            ),
            *unpack_lines,
            f"cd {shlex.quote(workdir)} || exit 1",
            *agg_base_env_lines,
            *setup_lines,
            *agg_role_env_lines,
            *python_path_lines,
            *(
                ["unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS || true"]
                if unset_forced_al
                else []
            ),
            '_RANK="${SLURM_PROCID:-0}"',
            '_LOCAL_RANK="${SLURM_LOCALID:-0}"',
            f'_WORLD_SIZE="${{SLURM_NTASKS:-{inferred_gpus}}}"',
            'export RANK="$_RANK" LOCAL_RANK="$_LOCAL_RANK" WORLD_SIZE="$_WORLD_SIZE"',
            *_render_autotuner_rank_lines(),
            *_render_triton_rank_cache_lines("agg"),
            *_render_head_node_lines(eff_head_env, python_bin=python_bin),
            'STEP_HOST="$(hostname -f 2>/dev/null || hostname)"',
            'if [[ -z "$STEP_HOST" ]]; then STEP_HOST="$HEAD_NODE"; fi',
            'if [[ "$_RANK" == "0" ]]; then',
            f"  mkdir -p {shlex.quote(out_dir + '/server')} {shlex.quote(run_dir + '/endpoints')}",
            "  "
            + _render_provenance_probe_cmd(
                python_bin,
                f"{out_dir}/provenance.json",
                repo_dir=workdir,
                commit_sha=commit_sha,
            ),
            f"  printf '%s:%s\\n' \"$STEP_HOST\" {port} > {shlex.quote(agg_ep_file)}.tmp.$$",
            f"  mv -f {shlex.quote(agg_ep_file)}.tmp.$$ {shlex.quote(agg_ep_file)}",
            "fi",
            *agg_pre_launch_hooks,
            *_render_service_launch_lines(launch_cmd),
        ]
        srv_script = "\n".join(srv_lines) + "\n"
        staged_files["steps/step_0_agg_server.sh"] = srv_script.encode("utf-8")

        agg_driver_spec = {
            "mode": "agg",
            "job_id": safe_id,
            "token": token,
            "execution_mode": "multistep",
            "nodes": nodes,
            "total_gpus": inferred_gpus,
            "spool_dir": spool_dir,
            "run_dir": run_dir,
            "out_dir": out_dir,
            "service_status_dir": service_status_dir,
            "endpoint_file": agg_ep_file,
            "server_port": port,
            "ready_timeout_s": int(ready_timeout_s),
            "bench_commands": _default_bench_cmds("__BASE_URL__"),
        }
        staged_files["config/harness_driver_spec.json"] = (
            json.dumps(agg_driver_spec, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")

        base_url_expr = f"http://${{HEAD_NODE}}:{port}"
        if use_harness_driver is True:
            main_lines = [
                "set -euo pipefail",
                *unpack_lines,
                f"cd {shlex.quote(workdir)} || exit 1",
                *agg_base_env_lines,
                *setup_lines,
                *agg_role_env_lines,
                *python_path_lines,
                *(
                    ["unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS || true"]
                    if unset_forced_al
                    else []
                ),
                f"mkdir -p {shlex.quote(out_dir)}",
                *_render_head_node_lines(
                    eff_head_env,
                    python_bin=python_bin,
                    endpoint_file=agg_ep_file,
                ),
                *_render_harness_driver_dispatch_lines(
                    python_bin=python_bin,
                    driver_path=harness_driver_path,
                    spec_path=harness_spec_path,
                    mode="agg",
                    host_var="HEAD_NODE",
                    exec_driver=True,
                ),
            ]
        else:
            main_lines = [
                "set -euo pipefail",
                *unpack_lines,
                f"cd {shlex.quote(workdir)} || exit 1",
                *agg_base_env_lines,
                *setup_lines,
                *agg_role_env_lines,
                *python_path_lines,
                *(
                    ["unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS || true"]
                    if unset_forced_al
                    else []
                ),
                *_render_done_receipt_trap_lines(
                    python_bin=python_bin,
                    spool_dir=spool_dir,
                    job_id=safe_id,
                    token=token,
                    deployment="agg",
                    nodes=nodes,
                    total_gpus=inferred_gpus,
                ),
                *_render_service_status_check_lines(service_status_dir),
                f"mkdir -p {shlex.quote(out_dir)}",
                *_render_head_node_lines(
                    eff_head_env,
                    python_bin=python_bin,
                    endpoint_file=agg_ep_file,
                ),
                *(
                    _render_harness_driver_dispatch_lines(
                        python_bin=python_bin,
                        driver_path=harness_driver_path,
                        spec_path=harness_spec_path,
                        mode="agg",
                        host_var="HEAD_NODE",
                    )
                    if use_harness_driver is None
                    else []
                ),
                f'HEALTH_URL="{base_url_expr}/health"',
                *_render_health_wait_lines(
                    "HEALTH_URL",
                    python_bin=python_bin,
                    ready_timeout_s=ready_timeout_s,
                    check_service_failures=True,
                    endpoint_file=agg_ep_file,
                    endpoint_host_var="HEAD_NODE",
                    endpoint_port=port,
                ),
                *_default_bench_cmds(base_url_expr),
                "BENCH_OK=1",
                "write_done_receipt 0",
            ]
        main_script = "\n".join(main_lines) + "\n"
        staged_files["steps/step_1_agg_main.sh"] = main_script.encode("utf-8")

        step0 = BrokerStepSpec(
            command=("bash", "-c", srv_script),
            image=img,
            container_name=_sanitize_broker_name(f"{safe_id}-agg-srv"),
            mounts=mounts_tuple,
            container_workdir=eff_step_workdir,
            overlap=False,
            relative=agg_slot.node,
            nodes=agg_slot.nodes,
            ntasks=agg_slot.ranks,
            ntasks_per_node=len(agg_slot.devices),
            gpus_per_node=len(agg_slot.devices),
        )
        step1 = BrokerStepSpec(
            command=("bash", "-c", main_script),
            image=img,
            container_name=_sanitize_broker_name(f"{safe_id}-agg-main"),
            mounts=mounts_tuple,
            container_workdir=eff_step_workdir,
            overlap=True,
            relative=0,
            nodes=1,
            ntasks=1,
            ntasks_per_node=1,
        )
        return MultiStepTopologyPlan(
            deployment="agg",
            topology_label=topology_label,
            nodes=nodes,
            gpus_per_node=gpn,
            total_gpus=inferred_gpus,
            steps=(step0, step1),
            server_port=port,
            proxy_port=port,
            head_node_env=eff_head_env,
            service_status_dir=service_status_dir,
            service_step_names=("agg_server",),
            worlds=(agg_world,),
            staged_files=staged_files,
        )

    # Mode B: Disaggregated xPyD (P CTX + D GEN + 1 Proxy/Bench <= 8 steps).
    if not isinstance(disagg_spec, Mapping):
        raise ValueError("disagg deployment requires a disagg_spec mapping")

    _, ctx_gpus_tuple, ctx_cfg, ctx_env_extra = _parse_disagg_role_instances(
        disagg_spec, role="ctx", gpus_per_node=gpn
    )
    _, gen_gpus_tuple, gen_cfg, gen_env_extra = _parse_disagg_role_instances(
        disagg_spec, role="gen", gpus_per_node=gpn
    )
    num_ctx = len(ctx_gpus_tuple)
    num_gen = len(gen_gpus_tuple)
    total_steps = num_ctx + num_gen + 1
    if total_steps < MIN_BROKER_STEPS or total_steps > MAX_BROKER_STEPS:
        raise ValueError(
            f"disagg topology {num_ctx}P{num_gen}D requires {total_steps} steps "
            f"({num_ctx} ctx + {num_gen} gen + 1 proxy/main), which violates broker bounds "
            f"[{MIN_BROKER_STEPS}, {MAX_BROKER_STEPS}]"
        )

    disagg_world_entries: list[tuple[str, str, int]] = [
        *((f"ctx_{p_idx}", "ctx", int(ctx_gpus_tuple[p_idx])) for p_idx in range(num_ctx)),
        *((f"gen_{d_idx}", "gen", int(gen_gpus_tuple[d_idx])) for d_idx in range(num_gen)),
    ]
    total_nodes, disagg_layout = plan_world_layout(disagg_world_entries, gpus_per_node=gpn)
    ctx_nodes_tuple = tuple(disagg_layout[f"ctx_{p_idx}"].nodes for p_idx in range(num_ctx))
    gen_nodes_tuple = tuple(disagg_layout[f"gen_{d_idx}"].nodes for d_idx in range(num_gen))
    node_world_counts: dict[int, int] = {}
    for slot in disagg_layout.values():
        node_world_counts[slot.node] = node_world_counts.get(slot.node, 0) + 1
    resolved_total_gpus = sum(ctx_gpus_tuple) + sum(gen_gpus_tuple)
    topology_label = f"{num_ctx}P{num_gen}D"

    overlay_role = str(disagg_spec.get("overlay_role") or "gen").strip().lower()
    ctx_pre_launch_hooks: list[str] = []
    gen_pre_launch_hooks: list[str] = []
    if overlay_mapping is not None and overlay_role in ("gen", "both"):
        gen_cfg, gen_ov_env, gen_pre_launch_hooks = merge_serving_config_and_overlay(
            gen_cfg,
            overlay_mapping,
            locked_invariants=locked_invariants,
        )
        gen_env_extra.update(gen_ov_env)
    else:
        gen_cfg, _, _ = merge_serving_config_and_overlay(
            gen_cfg, None, locked_invariants=locked_invariants
        )
    if overlay_mapping is not None and overlay_role in ("ctx", "both"):
        ctx_cfg, ctx_ov_env, ctx_pre_launch_hooks = merge_serving_config_and_overlay(
            ctx_cfg,
            overlay_mapping,
            locked_invariants=locked_invariants,
        )
        ctx_env_extra.update(ctx_ov_env)
    else:
        ctx_cfg, _, _ = merge_serving_config_and_overlay(
            ctx_cfg, None, locked_invariants=locked_invariants
        )

    ctx_router_cfg = copy.deepcopy(
        dict(disagg_spec.get("ctx_router_config") or {"type": "conversation"})
    )
    gen_router_cfg = copy.deepcopy(
        dict(disagg_spec.get("gen_router_config") or {"type": "load_balancing"})
    )
    gen_strip_msg = bool(disagg_spec.get("gen_strip_message_history", True))
    gen_tokids_ctxbytes = bool(disagg_spec.get("gen_tokids_ctxbytes", True))
    subagent_header = str(
        disagg_spec.get(
            "conversation_affinity_header_for_subagents",
            DEFAULT_DISAGG_SUBAGENT_HEADER,
        )
        or ""
    ).strip()
    keep_alive_timeout = int(
        disagg_spec.get("server_keep_alive_timeout", DEFAULT_DISAGG_KEEP_ALIVE_TIMEOUT_S)
    )
    raw_start_timeout = disagg_spec.get("server_start_timeout")
    if raw_start_timeout is not None:
        server_start_timeout = max(1, int(raw_start_timeout))
    else:
        server_start_timeout = max(DEFAULT_DISAGG_SERVER_START_TIMEOUT_S, int(ready_timeout_s))
    raw_req_timeout = disagg_spec.get("request_timeout")
    if raw_req_timeout is not None:
        request_timeout = max(1, int(raw_req_timeout))
    else:
        request_timeout = DEFAULT_DISAGG_REQUEST_TIMEOUT_S
    proxy_port = int(disagg_spec.get("proxy_port", server_port))
    ctx_base_port = int(disagg_spec.get("ctx_base_port", DEFAULT_DISAGG_CTX_BASE_PORT))
    gen_base_port = int(disagg_spec.get("gen_base_port", DEFAULT_DISAGG_GEN_BASE_PORT))

    auth_key = str(
        disagg_spec.get("internal_request_auth_key")
        or ctx_cfg.get("internal_request_auth_key")
        or gen_cfg.get("internal_request_auth_key")
        or ""
    ).strip()
    if subagent_header and not auth_key:
        auth_key = secrets.token_hex(24)
    if auth_key:
        ctx_cfg["internal_request_auth_key"] = auth_key
        gen_cfg["internal_request_auth_key"] = auth_key

    staged_files["config/ctx_serving_config.yaml"] = yaml.safe_dump(ctx_cfg, sort_keys=True).encode(
        "utf-8"
    )
    staged_files["config/gen_serving_config.yaml"] = yaml.safe_dump(gen_cfg, sort_keys=True).encode(
        "utf-8"
    )

    ctx_cfg_path = f"{run_dir}/config/ctx_serving_config.yaml"
    gen_cfg_path = f"{run_dir}/config/gen_serving_config.yaml"
    disagg_cfg_path = f"{run_dir}/config/disagg_server_config.yaml"
    endpoints_dir = f"{run_dir}/endpoints"

    steps_list: list[BrokerStepSpec] = []
    worlds_list: list[WorldSpec] = []
    service_step_names: list[str] = []
    ctx_endpoint_files: list[str] = []
    gen_endpoint_files: list[str] = []

    for p_idx in range(num_ctx):
        ctx_step_name = f"ctx_{p_idx}"
        slot = disagg_layout[ctx_step_name]
        p_nodes = slot.nodes
        p_gpus = slot.ranks
        p_gpn = len(slot.devices)
        p_port = ctx_base_port + p_idx
        ep_file = f"{endpoints_dir}/ctx_{p_idx}.endpoint"
        ctx_endpoint_files.append(ep_file)
        service_step_names.append(ctx_step_name)

        ctx_base_env = dict(base_env)
        ctx_base_env.pop("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", None)
        ctx_role_env = dict(ctx_env_extra)
        ctx_role_env.pop("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", None)
        ctx_role_env["CUDA_DEVICE_MAX_CONNECTIONS"] = "32"
        worlds_list.append(
            WorldSpec(
                name=ctx_step_name,
                role="ctx",
                ranks=p_gpus,
                node=slot.node,
                nodes=slot.nodes,
                devices=slot.devices,
                config_path=ctx_cfg_path,
                env=dict(ctx_role_env),
            )
        )
        ctx_base_env_lines = _render_env_exports_with_pythonpath(
            ctx_base_env, prepend_pythonpath=""
        )
        ctx_role_env_lines = _render_env_exports_with_pythonpath(
            ctx_role_env, prepend_pythonpath=workdir
        )

        ctx_tp, ctx_ep, ctx_pp = _derive_parallel_sizes(ctx_cfg, p_gpus)
        ctx_parallel_flags = _format_serve_parallel_flags(ctx_tp, ctx_ep, ctx_pp)
        ctx_serve_cmd = (
            f"trtllm-llmapi-launch trtllm-serve {shlex.quote(ckpt)} "
            f'--host "$STEP_HOST" --port {p_port} '
            f"{ctx_parallel_flags} "
            f"--extra_llm_api_options {shlex.quote(ctx_cfg_path)}"
        )
        ctx_lines: list[str] = [
            "set -euo pipefail",
            *_render_service_status_trap_lines(
                service_status_dir=service_status_dir,
                step_name=ctx_step_name,
            ),
            *unpack_lines,
            f"cd {shlex.quote(workdir)} || exit 1",
            *ctx_base_env_lines,
            *setup_lines,
            *ctx_role_env_lines,
            *python_path_lines,
            "unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS || true",
            '_RANK="${SLURM_PROCID:-0}"',
            '_LOCAL_RANK="${SLURM_LOCALID:-0}"',
            f'_WORLD_SIZE="${{SLURM_NTASKS:-{p_gpus}}}"',
            'export RANK="$_RANK" LOCAL_RANK="$_LOCAL_RANK" WORLD_SIZE="$_WORLD_SIZE"',
            *_render_autotuner_rank_lines(f"ctx-{p_idx}"),
            *_render_triton_rank_cache_lines(f"ctx-{p_idx}"),
            'STEP_HOST="$(hostname -f 2>/dev/null || hostname)"',
            'if [[ "$_RANK" == "0" ]]; then',
            f"  mkdir -p {shlex.quote(out_dir + '/server')} {shlex.quote(endpoints_dir)}",
            "  "
            + _render_provenance_probe_cmd(
                python_bin,
                f"{out_dir}/provenance_ctx_{p_idx}.json",
                repo_dir=workdir,
                commit_sha=commit_sha,
            ),
            *(
                [
                    "  "
                    + _render_provenance_probe_cmd(
                        python_bin,
                        f"{out_dir}/provenance.json",
                        repo_dir=workdir,
                        commit_sha=commit_sha,
                    )
                ]
                if p_idx == 0
                else []
            ),
            f"  printf '%s:%s\\n' \"$STEP_HOST\" {p_port} > {shlex.quote(ep_file)}.tmp.$$",
            f"  mv -f {shlex.quote(ep_file)}.tmp.$$ {shlex.quote(ep_file)}",
            "fi",
            *ctx_pre_launch_hooks,
            *_render_service_launch_lines(ctx_serve_cmd),
        ]
        ctx_script = "\n".join(ctx_lines) + "\n"
        staged_files[f"steps/step_{len(steps_list)}_ctx_{p_idx}.sh"] = ctx_script.encode("utf-8")
        steps_list.append(
            BrokerStepSpec(
                command=("bash", "-c", ctx_script),
                image=img,
                container_name=_sanitize_broker_name(f"{safe_id}-ctx-{p_idx}"),
                mounts=mounts_tuple,
                container_workdir=eff_step_workdir,
                overlap=node_world_counts.get(slot.node, 1) > 1,
                relative=slot.node,
                nodes=p_nodes,
                ntasks=p_gpus,
                ntasks_per_node=p_gpn,
                gpus_per_node=p_gpn,
            )
        )

    forced_al = disagg_spec.get("forced_acceptance_length")
    for d_idx in range(num_gen):
        gen_step_name = f"gen_{d_idx}"
        slot = disagg_layout[gen_step_name]
        d_nodes = slot.nodes
        d_gpus = slot.ranks
        d_gpn = len(slot.devices)
        d_port = gen_base_port + d_idx
        ep_file = f"{endpoints_dir}/gen_{d_idx}.endpoint"
        gen_endpoint_files.append(ep_file)
        service_step_names.append(gen_step_name)

        gen_base_env = dict(base_env)
        gen_role_env = dict(gen_env_extra)
        gen_max_conn = (
            str(
                gen_role_env.get("CUDA_DEVICE_MAX_CONNECTIONS")
                or gen_base_env.get("CUDA_DEVICE_MAX_CONNECTIONS")
                or "8"
            ).strip()
            or "8"
        )
        gen_role_env["CUDA_DEVICE_MAX_CONNECTIONS"] = gen_max_conn
        if (
            forced_al is not None
            and str(forced_al).strip()
            and "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS" not in gen_role_env
            and "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS" not in gen_base_env
            and not unset_forced_al
        ):
            gen_role_env["TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS"] = str(forced_al).strip()
        if unset_forced_al:
            gen_base_env.pop("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", None)
            gen_role_env.pop("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", None)
        worlds_list.append(
            WorldSpec(
                name=gen_step_name,
                role="gen",
                ranks=d_gpus,
                node=slot.node,
                nodes=slot.nodes,
                devices=slot.devices,
                config_path=gen_cfg_path,
                env=dict(gen_role_env),
            )
        )
        gen_base_env_lines = _render_env_exports_with_pythonpath(
            gen_base_env, prepend_pythonpath=""
        )
        gen_role_env_lines = _render_env_exports_with_pythonpath(
            gen_role_env, prepend_pythonpath=workdir
        )

        gen_tp, gen_ep, gen_pp = _derive_parallel_sizes(gen_cfg, d_gpus)
        gen_parallel_flags = _format_serve_parallel_flags(gen_tp, gen_ep, gen_pp)
        gen_serve_cmd = (
            f"trtllm-llmapi-launch trtllm-serve {shlex.quote(ckpt)} "
            f'--host "$STEP_HOST" --port {d_port} '
            f"{gen_parallel_flags} "
            f"--extra_llm_api_options {shlex.quote(gen_cfg_path)}"
        )
        if profile_mode:
            gen_launch_cmd = (
                f"bash {shlex.quote(run_dir + '/runner/run_profile.sh')} "
                f'--out-dir "{out_dir}/profile/gen-{d_idx}-rank-${{SLURM_PROCID:-0}}" -- '
                f"{gen_serve_cmd}"
            )
        else:
            gen_launch_cmd = gen_serve_cmd

        gen_lines: list[str] = [
            "set -euo pipefail",
            *_render_service_status_trap_lines(
                service_status_dir=service_status_dir,
                step_name=gen_step_name,
            ),
            *unpack_lines,
            f"cd {shlex.quote(workdir)} || exit 1",
            *gen_base_env_lines,
            *setup_lines,
            *gen_role_env_lines,
            *python_path_lines,
            *(
                ["unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS || true"]
                if unset_forced_al
                else []
            ),
            '_RANK="${SLURM_PROCID:-0}"',
            '_LOCAL_RANK="${SLURM_LOCALID:-0}"',
            f'_WORLD_SIZE="${{SLURM_NTASKS:-{d_gpus}}}"',
            'export RANK="$_RANK" LOCAL_RANK="$_LOCAL_RANK" WORLD_SIZE="$_WORLD_SIZE"',
            *_render_autotuner_rank_lines(f"gen-{d_idx}"),
            *_render_triton_rank_cache_lines(f"gen-{d_idx}"),
            'STEP_HOST="$(hostname -f 2>/dev/null || hostname)"',
            'if [[ "$_RANK" == "0" ]]; then',
            f"  mkdir -p {shlex.quote(out_dir + '/server')} {shlex.quote(endpoints_dir)}",
            "  "
            + _render_provenance_probe_cmd(
                python_bin,
                f"{out_dir}/provenance_gen_{d_idx}.json",
                repo_dir=workdir,
                commit_sha=commit_sha,
            ),
            f"  printf '%s:%s\\n' \"$STEP_HOST\" {d_port} > {shlex.quote(ep_file)}.tmp.$$",
            f"  mv -f {shlex.quote(ep_file)}.tmp.$$ {shlex.quote(ep_file)}",
            "fi",
            *gen_pre_launch_hooks,
            *_render_service_launch_lines(gen_launch_cmd),
        ]
        gen_script = "\n".join(gen_lines) + "\n"
        staged_files[f"steps/step_{len(steps_list)}_gen_{d_idx}.sh"] = gen_script.encode("utf-8")
        steps_list.append(
            BrokerStepSpec(
                command=("bash", "-c", gen_script),
                image=img,
                container_name=_sanitize_broker_name(f"{safe_id}-gen-{d_idx}"),
                mounts=mounts_tuple,
                container_workdir=eff_step_workdir,
                overlap=node_world_counts.get(slot.node, 1) > 1,
                relative=slot.node,
                nodes=d_nodes,
                ntasks=d_gpus,
                ntasks_per_node=d_gpn,
                gpus_per_node=d_gpn,
            )
        )

    proxy_base_env = dict(base_env)
    proxy_role_env: dict[str, str] = {}
    raw_proxy_env = disagg_spec.get("proxy_env")
    if isinstance(raw_proxy_env, Mapping):
        for rk, rv in raw_proxy_env.items():
            proxy_role_env[str(rk)] = str(rv)
    if unset_forced_al:
        proxy_base_env.pop("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", None)
        proxy_role_env.pop("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", None)
    proxy_base_env_lines = _render_env_exports_with_pythonpath(
        proxy_base_env, prepend_pythonpath=""
    )
    proxy_role_env_lines = _render_env_exports_with_pythonpath(
        proxy_role_env, prepend_pythonpath=workdir
    )

    disagg_render_spec = {
        "ctx_files": ctx_endpoint_files,
        "gen_files": gen_endpoint_files,
        "ctx_router_config": ctx_router_cfg,
        "gen_router_config": gen_router_cfg,
        "gen_strip_message_history": gen_strip_msg,
        "gen_tokids_ctxbytes": gen_tokids_ctxbytes,
        "conversation_affinity_header_for_subagents": subagent_header,
        "server_keep_alive_timeout": keep_alive_timeout,
        "internal_request_auth_key": auth_key,
    }
    all_ep_quoted = " ".join(shlex.quote(p) for p in (*ctx_endpoint_files, *gen_endpoint_files))
    proxy_base_url = "http://${PROXY_HOST}:${PROXY_PORT}"
    proxy_log = f"{out_dir}/disagg_proxy.log"

    disagg_driver_spec = {
        "mode": "disagg",
        "job_id": safe_id,
        "token": token,
        "execution_mode": "multistep",
        "nodes": total_nodes,
        "total_gpus": resolved_total_gpus,
        "spool_dir": spool_dir,
        "run_dir": run_dir,
        "out_dir": out_dir,
        "service_status_dir": service_status_dir,
        "ctx_endpoint_files": ctx_endpoint_files,
        "gen_endpoint_files": gen_endpoint_files,
        "disagg_config_path": disagg_cfg_path,
        "disagg_config_copy_path": f"{out_dir}/disagg_server_config.yaml",
        "proxy_log": proxy_log,
        "proxy_port": proxy_port,
        "proxy_env": proxy_role_env,
        "ctx_router_config": ctx_router_cfg,
        "gen_router_config": gen_router_cfg,
        "gen_strip_message_history": gen_strip_msg,
        "gen_tokids_ctxbytes": gen_tokids_ctxbytes,
        "conversation_affinity_header_for_subagents": subagent_header,
        "server_keep_alive_timeout": keep_alive_timeout,
        "internal_request_auth_key": auth_key,
        "server_start_timeout": server_start_timeout,
        "request_timeout": request_timeout,
        "ready_timeout_s": int(ready_timeout_s),
        "bench_commands": _default_bench_cmds("__BASE_URL__"),
    }
    staged_files["config/harness_driver_spec.json"] = (
        json.dumps(disagg_driver_spec, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")

    if use_harness_driver is True:
        main_lines = [
            "set -euo pipefail",
            *unpack_lines,
            f"cd {shlex.quote(workdir)} || exit 1",
            *proxy_base_env_lines,
            *setup_lines,
            *proxy_role_env_lines,
            *python_path_lines,
            *(
                ["unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS || true"]
                if unset_forced_al
                else []
            ),
            f"mkdir -p {shlex.quote(out_dir)} {shlex.quote(endpoints_dir)}",
            *_render_head_node_lines(eff_head_env, python_bin=python_bin),
            'PROXY_HOST="$(hostname -f 2>/dev/null || hostname)"',
            'if [[ -z "$PROXY_HOST" ]]; then PROXY_HOST="$HEAD_NODE"; fi',
            "export PROXY_HOST",
            f"PROXY_PORT={proxy_port}",
            *_render_harness_driver_dispatch_lines(
                python_bin=python_bin,
                driver_path=harness_driver_path,
                spec_path=harness_spec_path,
                mode="disagg",
                host_var="PROXY_HOST",
                port_var="PROXY_PORT",
                exec_driver=True,
            ),
        ]
    else:
        main_lines = [
            "set -euo pipefail",
            *unpack_lines,
            f"cd {shlex.quote(workdir)} || exit 1",
            *proxy_base_env_lines,
            *setup_lines,
            *proxy_role_env_lines,
            *python_path_lines,
            *(
                ["unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS || true"]
                if unset_forced_al
                else []
            ),
            'PROXY_PID=""',
            *_render_done_receipt_trap_lines(
                python_bin=python_bin,
                spool_dir=spool_dir,
                job_id=safe_id,
                token=token,
                deployment="disagg",
                nodes=total_nodes,
                total_gpus=resolved_total_gpus,
                proxy_pid_var="PROXY_PID",
            ),
            *_render_service_status_check_lines(service_status_dir),
            f"mkdir -p {shlex.quote(out_dir)} {shlex.quote(endpoints_dir)}",
            *_render_head_node_lines(eff_head_env, python_bin=python_bin),
            'PROXY_HOST="$(hostname -f 2>/dev/null || hostname)"',
            'if [[ -z "$PROXY_HOST" ]]; then PROXY_HOST="$HEAD_NODE"; fi',
            "export PROXY_HOST",
            f"PROXY_PORT={proxy_port}",
            *(
                _render_harness_driver_dispatch_lines(
                    python_bin=python_bin,
                    driver_path=harness_driver_path,
                    spec_path=harness_spec_path,
                    mode="disagg",
                    host_var="PROXY_HOST",
                    port_var="PROXY_PORT",
                )
                if use_harness_driver is None
                else []
            ),
            f"EP_WAIT_TIMEOUT={max(1, int(ready_timeout_s))}",
            "EP_START_TS=$(date +%s)",
            f"REQUIRED_ENDPOINTS=({all_ep_quoted})",
            "while true; do",
            "  _check_service_failures",
            "  _all_ready=1",
            '  for _ep in "${REQUIRED_ENDPOINTS[@]}"; do',
            '    if [[ ! -s "$_ep" ]]; then _all_ready=0; break; fi',
            "  done",
            '  if [[ "$_all_ready" -eq 1 ]]; then break; fi',
            "  if (( $(date +%s) - EP_START_TS >= EP_WAIT_TIMEOUT )); then",
            '    echo "multistep: timed out waiting for disagg worker endpoints" >&2',
            "    exit 124",
            "  fi",
            "  sleep 2",
            "done",
            "_check_service_failures",
            (
                f"{shlex.quote(python_bin)} -c {shlex.quote(_DISAGG_CONFIG_RENDER_PY)} "
                f"{shlex.quote(disagg_cfg_path)} {shlex.quote(out_dir + '/disagg_server_config.yaml')} "
                '"$PROXY_HOST" "$PROXY_PORT" '
                f"{shlex.quote(json.dumps(disagg_render_spec, sort_keys=True))}"
            ),
            "set -m",
            (
                f"trtllm-serve disaggregated -c {shlex.quote(disagg_cfg_path)} "
                f"--server_start_timeout {server_start_timeout} "
                f"--request_timeout {request_timeout} "
                f">{shlex.quote(proxy_log)} 2>&1 &"
            ),
            "PROXY_PID=$!",
            "set +m",
            f'HEALTH_URL="{proxy_base_url}/health"',
            *_render_health_wait_lines(
                "HEALTH_URL",
                python_bin=python_bin,
                ready_timeout_s=ready_timeout_s,
                pid_var="PROXY_PID",
                log_hint=proxy_log,
                check_service_failures=True,
            ),
            "export AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true",
            *_default_bench_cmds(proxy_base_url),
            "BENCH_OK=1",
            "write_done_receipt 0",
        ]
    main_script = "\n".join(main_lines) + "\n"
    staged_files[f"steps/step_{len(steps_list)}_disagg_main.sh"] = main_script.encode("utf-8")
    steps_list.append(
        BrokerStepSpec(
            command=("bash", "-c", main_script),
            image=img,
            container_name=_sanitize_broker_name(f"{safe_id}-disagg-main"),
            mounts=mounts_tuple,
            container_workdir=eff_step_workdir,
            overlap=True,
            relative=0,
            nodes=1,
            ntasks=1,
            ntasks_per_node=1,
        )
    )

    return MultiStepTopologyPlan(
        deployment="disagg",
        topology_label=topology_label,
        nodes=total_nodes,
        gpus_per_node=gpn,
        total_gpus=resolved_total_gpus,
        steps=tuple(steps_list),
        ctx_instances=num_ctx,
        gen_instances=num_gen,
        ctx_nodes_per_instance=ctx_nodes_tuple,
        gen_nodes_per_instance=gen_nodes_tuple,
        ctx_gpus_per_instance=ctx_gpus_tuple,
        gen_gpus_per_instance=gen_gpus_tuple,
        proxy_port=proxy_port,
        server_port=proxy_port,
        head_node_env=eff_head_env,
        service_status_dir=service_status_dir,
        service_step_names=tuple(service_step_names),
        worlds=tuple(worlds_list),
        staged_files=staged_files,
    )


_PY_RSH_TOKEN_GEN_PY = (
    "import os, secrets, sys; from pathlib import Path; "
    "p = Path(sys.argv[1]); p.parent.mkdir(parents=True, exist_ok=True); "
    "tmp = p.with_name(f'.{p.name}.{os.getpid()}.tmp'); "
    "fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600); "
    "os.write(fd, (secrets.token_hex(32) + '\\n').encode('ascii')); os.close(fd); "
    "os.chmod(tmp, 0o600); os.replace(tmp, p)"
)


def _select_py_rsh_port(job_id: str) -> int:
    """Deterministically hash ``job_id`` into ``py_rsh`` port range ``22225..27224``."""
    digest = hashlib.sha256(job_id.encode("utf-8")).digest()
    offset = int.from_bytes(digest[:4], "big") % _PY_RSH_PORT_SPAN
    return DEFAULT_PY_RSH_PORT + offset


_GANG_PROPAGATED_ENV_PATTERNS: str = (
    "UCX_*|NCCL_*|TLLM_*|TRTLLM_*|CUDA_*|CUDNN_*|HF_*|HUGGINGFACE_*|"
    "TRITON_*|FLASHINFER_*|TORCH_*|PYTHON*|LD_PRELOAD|LD_LIBRARY_PATH|"
    "OMPI_MCA_*|FI_*|GLOO_*|VLLM_*|AIPERF_*"
)
_GANG_EXCLUDED_COMMON_ENV_VARS: frozenset[str] = frozenset(
    {
        "CUDA_VISIBLE_DEVICES",
        "TRITON_CACHE_DIR",
        "PATH",
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
    }
)


def _render_gang_common_env_dump_lines(
    common_env_file: str,
    *,
    extra_keys: Collection[str] = (),
) -> list[str]:
    """Render node-0 lines atomically exporting resolved base/setup env to ``common_env_file``."""
    cleaned_path = common_env_file.strip()
    if not cleaned_path:
        return []
    parent_dir = posixpath.dirname(cleaned_path) or "."
    extra_valid = sorted(
        {
            str(k).strip()
            for k in extra_keys
            if str(k).strip()
            and _SAFE_ENV_KEY_RE.match(str(k).strip())
            and str(k).strip() not in _GANG_EXCLUDED_COMMON_ENV_VARS
        }
    )
    match_pattern = (
        f"{_GANG_PROPAGATED_ENV_PATTERNS}|{'|'.join(extra_valid)}"
        if extra_valid
        else _GANG_PROPAGATED_ENV_PATTERNS
    )
    excluded_pattern = "|".join(sorted(_GANG_EXCLUDED_COMMON_ENV_VARS))
    return [
        'if [[ "$NODE_RANK" == "0" ]]; then',
        f"  mkdir -p {shlex.quote(parent_dir)} 2>/dev/null || true",
        f'  _gang_env_tmp={shlex.quote(cleaned_path)}".tmp.$$"',
        '  : > "$_gang_env_tmp"',
        "  while IFS= read -r _ev; do",
        '    [[ "$_ev" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue',
        '    [[ -v "$_ev" ]] || continue',
        '    case "$_ev" in',
        f"      {excluded_pattern})",
        "        continue ;;",
        f"      {match_pattern})",
        '        printf \'export %s=%q\\n\' "$_ev" "${!_ev}" >> "$_gang_env_tmp" ;;',
        "    esac",
        '  done <<< "$(compgen -e)"',
        f'  mv -f "$_gang_env_tmp" {shlex.quote(cleaned_path)}',
        "fi",
    ]


_OMPI_RESOLVE_IPV4_PY: str = (
    "import socket, sys\n"
    "try:\n"
    "    print(socket.gethostbyname(sys.argv[1]))\n"
    "except OSError:\n"
    "    pass\n"
)

_OMPI_PRIMARY_IF_FALLBACK_PY: str = (
    "import fcntl, socket, struct, sys\n"
    "peer = sys.argv[1]\n"
    'local_ip = ""\n'
    "try:\n"
    "    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
    "    try:\n"
    "        s.connect((peer, 9))\n"
    "        local_ip = s.getsockname()[0]\n"
    "    finally:\n"
    "        s.close()\n"
    "except OSError:\n"
    "    sys.exit(0)\n"
    'if not local_ip or local_ip == peer or local_ip.startswith("127."):\n'
    "    sys.exit(0)\n"
    "try:\n"
    "    s2 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
    "    try:\n"
    "        for _, name in socket.if_nameindex():\n"
    '            if not name or name == "lo":\n'
    "                continue\n"
    "            try:\n"
    '                req = struct.pack("256s", name.encode("utf-8")[:15])\n'
    "                addr = socket.inet_ntoa(fcntl.ioctl(s2.fileno(), 0x8915, req)[20:24])\n"
    "            except OSError:\n"
    "                continue\n"
    "            if addr == local_ip:\n"
    "                print(name)\n"
    "                sys.exit(0)\n"
    "    finally:\n"
    "        s2.close()\n"
    "except OSError:\n"
    "    pass\n"
    "try:\n"
    '    dst = struct.unpack("=I", socket.inet_aton(peer))[0]\n'
    "    best = None\n"
    '    with open("/proc/net/route", encoding="utf-8") as fh:\n'
    "        next(fh, None)\n"
    "        for line in fh:\n"
    "            cols = line.split()\n"
    "            if len(cols) < 8:\n"
    "                continue\n"
    "            iface = cols[0]\n"
    '            if not iface or iface == "lo":\n'
    "                continue\n"
    "            flags = int(cols[3], 16)\n"
    "            if not (flags & 1):\n"
    "                continue\n"
    "            dest = int(cols[1], 16)\n"
    "            mask = int(cols[7], 16)\n"
    "            metric = int(cols[6], 10)\n"
    "            if (dst & mask) == (dest & mask):\n"
    '                cand = (bin(mask).count("1"), -metric, iface)\n'
    "                if best is None or cand > best:\n"
    "                    best = cand\n"
    "    if best is not None:\n"
    "        print(best[2])\n"
    "        sys.exit(0)\n"
    "except (OSError, ValueError):\n"
    "    pass\n"
    'print(f"{local_ip}/32")\n'
)


def _render_ompi_tcp_if_lines() -> list[str]:
    """Render default OpenMPI/PMIx TCP interface exclusions while honoring explicit ``*_if_include``."""
    return [
        'if [[ -n "${OMPI_MCA_btl_tcp_if_include:-}" ]]; then',
        "  unset OMPI_MCA_btl_tcp_if_exclude",
        "else",
        f'  export OMPI_MCA_btl_tcp_if_exclude="${{OMPI_MCA_btl_tcp_if_exclude:-{DEFAULT_OMPI_TCP_IF_EXCLUDE}}}"',
        "fi",
        'if [[ -n "${OMPI_MCA_oob_tcp_if_include:-}" ]]; then',
        "  unset OMPI_MCA_oob_tcp_if_exclude",
        "else",
        f'  export OMPI_MCA_oob_tcp_if_exclude="${{OMPI_MCA_oob_tcp_if_exclude:-{DEFAULT_OMPI_TCP_IF_EXCLUDE}}}"',
        "fi",
        'if [[ -n "${PMIX_MCA_ptl_base_if_include:-}" ]]; then',
        "  unset PMIX_MCA_ptl_base_if_exclude",
        "else",
        f'  export PMIX_MCA_ptl_base_if_exclude="${{PMIX_MCA_ptl_base_if_exclude:-{DEFAULT_OMPI_TCP_IF_EXCLUDE}}}"',
        "fi",
    ]


def _render_ompi_primary_if_detect_lines(*, is_rank_shim: bool = False) -> list[str]:
    """Render dynamic kernel-route OpenMPI/PMIx TCP interface whitelist detection lines."""
    fallback_lines = [f"    {line}" for line in _render_ompi_tcp_if_lines()]
    explicit_oob_pmix_lines = [
        '  if [[ -n "${OMPI_MCA_oob_tcp_if_include:-}" ]]; then',
        "    unset OMPI_MCA_oob_tcp_if_exclude",
        "  else",
        f'    export OMPI_MCA_oob_tcp_if_exclude="${{OMPI_MCA_oob_tcp_if_exclude:-{DEFAULT_OMPI_TCP_IF_EXCLUDE}}}"',
        "  fi",
        '  if [[ -n "${PMIX_MCA_ptl_base_if_include:-}" ]]; then',
        "    unset PMIX_MCA_ptl_base_if_exclude",
        "  else",
        f'    export PMIX_MCA_ptl_base_if_exclude="${{PMIX_MCA_ptl_base_if_exclude:-{DEFAULT_OMPI_TCP_IF_EXCLUDE}}}"',
        "  fi",
    ]
    hosts_expr = "${PERFOPT_INST_HOSTS:-${INST_HOSTS:-}}" if is_rank_shim else "${INST_HOSTS:-}"

    if is_rank_shim:
        cand_build_lines = [
            '  _perfopt_master_cand=""',
            '  if [[ -n "$_perfopt_master" && "$_perfopt_master" != "127.0.0.1" '
            '&& "$_perfopt_master" != "localhost" && "$_perfopt_master" != "::1" ]]; then',
            "    _perfopt_is_self=0",
            '    if [[ "$_perfopt_master" == "$_perfopt_self_h" '
            '|| "$_perfopt_master" == "$_perfopt_self_short" ]]; then',
            "      _perfopt_is_self=1",
            '    elif [[ ! "$_perfopt_master" =~ ^([0-9]{1,3}\\.){3}[0-9]{1,3}$ '
            '&& -n "$_perfopt_self_short" '
            '&& "${_perfopt_master%%.*}" == "$_perfopt_self_short" ]]; then',
            "      _perfopt_is_self=1",
            "    fi",
            '    if [[ "$_perfopt_is_self" -eq 0 ]]; then',
            '      _perfopt_master_cand="$_perfopt_master"',
            "    fi",
            "  fi",
            "  _perfopt_other_cands=()",
            f'  _perfopt_hosts_raw="{hosts_expr}"',
            '  if [[ -n "$_perfopt_hosts_raw" ]]; then',
            '    IFS="," read -r -a _perfopt_host_arr <<< "$_perfopt_hosts_raw" || true',
            '    for _perfopt_entry in "${_perfopt_host_arr[@]}"; do',
            '      _perfopt_h="${_perfopt_entry%%:*}"',
            '      _perfopt_h="${_perfopt_h//[[:space:]]/}"',
            '      if [[ -z "$_perfopt_h" || "$_perfopt_h" == "127.0.0.1" '
            '|| "$_perfopt_h" == "localhost" || "$_perfopt_h" == "::1" ]]; then continue; fi',
            '      if [[ "$_perfopt_h" == "$_perfopt_master" ]]; then continue; fi',
            '      if [[ "$_perfopt_h" == "$_perfopt_self_h" '
            '|| "$_perfopt_h" == "$_perfopt_self_short" ]]; then continue; fi',
            '      if [[ ! "$_perfopt_h" =~ ^([0-9]{1,3}\\.){3}[0-9]{1,3}$ '
            '&& -n "$_perfopt_self_short" '
            '&& "${_perfopt_h%%.*}" == "$_perfopt_self_short" ]]; then continue; fi',
            '      _perfopt_other_cands+=("$_perfopt_h")',
            "    done",
            "  fi",
            "  _perfopt_peer_cands=()",
            '  _perfopt_rank_num="${_RANK:-0}"',
            '  if ! [[ "$_perfopt_rank_num" =~ ^[0-9]+$ ]]; then _perfopt_rank_num=0; fi',
            "  if (( _perfopt_rank_num >= ${_GPN:-1} )); then",
            '    if [[ -n "$_perfopt_master_cand" ]]; then '
            '_perfopt_peer_cands+=("$_perfopt_master_cand"); fi',
            "    if (( ${#_perfopt_other_cands[@]} > 0 )); then",
            '      _perfopt_peer_cands+=("${_perfopt_other_cands[@]}")',
            "    fi",
            "  else",
            "    if (( ${#_perfopt_other_cands[@]} > 0 )); then",
            '      _perfopt_peer_cands+=("${_perfopt_other_cands[@]}")',
            "    fi",
            '    if [[ -n "$_perfopt_master_cand" ]]; then '
            '_perfopt_peer_cands+=("$_perfopt_master_cand"); fi',
            "  fi",
        ]
    else:
        cand_build_lines = [
            "  _perfopt_peer_cands=()",
            f'  _perfopt_hosts_raw="{hosts_expr}"',
            '  _perfopt_master_short="${_perfopt_master%%.*}"',
            '  _perfopt_self_env="${SELF_HOST:-}"',
            '  _perfopt_self_env_short="${_perfopt_self_env%%.*}"',
            '  if [[ -n "$_perfopt_hosts_raw" ]]; then',
            '    IFS="," read -r -a _perfopt_host_arr <<< "$_perfopt_hosts_raw" || true',
            '    for _perfopt_entry in "${_perfopt_host_arr[@]}"; do',
            '      _perfopt_h="${_perfopt_entry%%:*}"',
            '      _perfopt_h="${_perfopt_h//[[:space:]]/}"',
            '      if [[ -z "$_perfopt_h" || "$_perfopt_h" == "127.0.0.1" '
            '|| "$_perfopt_h" == "localhost" || "$_perfopt_h" == "::1" ]]; then continue; fi',
            '      if [[ "$_perfopt_h" == "$_perfopt_self_h" '
            '|| "$_perfopt_h" == "$_perfopt_self_short" '
            '|| "$_perfopt_h" == "$_perfopt_master" '
            '|| "$_perfopt_h" == "$_perfopt_self_env" ]]; then continue; fi',
            '      if [[ ! "$_perfopt_h" =~ ^([0-9]{1,3}\\.){3}[0-9]{1,3}$ ]]; then',
            '        _perfopt_hs="${_perfopt_h%%.*}"',
            '        if [[ -n "$_perfopt_self_short" '
            '&& "$_perfopt_hs" == "$_perfopt_self_short" ]]; then continue; fi',
            '        if [[ -n "$_perfopt_master_short" '
            '&& ! "$_perfopt_master" =~ ^([0-9]{1,3}\\.){3}[0-9]{1,3}$ '
            '&& "$_perfopt_hs" == "$_perfopt_master_short" ]]; then continue; fi',
            '        if [[ -n "$_perfopt_self_env_short" '
            '&& ! "$_perfopt_self_env" =~ ^([0-9]{1,3}\\.){3}[0-9]{1,3}$ '
            '&& "$_perfopt_hs" == "$_perfopt_self_env_short" ]]; then continue; fi',
            "      fi",
            '      _perfopt_peer_cands+=("$_perfopt_h")',
            "    done",
            "  fi",
        ]

    lines = [
        'if [[ -n "${OMPI_MCA_btl_tcp_if_include:-}" && "${_PERFOPT_OMPI_IF_AUTO:-0}" != "1" ]]; then',
        "  export OMPI_MCA_btl_tcp_if_include",
        "  unset OMPI_MCA_btl_tcp_if_exclude _PERFOPT_OMPI_IF_AUTO",
        *explicit_oob_pmix_lines,
        "else",
        '  _PERFOPT_PRIMARY_IF=""',
        '  _PERFOPT_PEER_HOST=""',
        '  _PERFOPT_PEER_IP=""',
        '  _perfopt_nccl_if=""',
        '  _perfopt_nccl_raw="${NCCL_SOCKET_IFNAME:-}"',
        '  _perfopt_nccl_raw="${_perfopt_nccl_raw#=}"',
        '  if [[ -n "$_perfopt_nccl_raw" && "$_perfopt_nccl_raw" != "^"* '
        '&& "$_perfopt_nccl_raw" != *,* && "$_perfopt_nccl_raw" != "lo" ]]; then',
        '    if [[ "$_perfopt_nccl_raw" =~ ^[A-Za-z0-9._-]+$ ]]; then',
        '      _perfopt_nccl_if="$_perfopt_nccl_raw"',
        "    fi",
        "  fi",
        '  _perfopt_self_h="$(hostname 2>/dev/null || true)"',
        '  _perfopt_self_short="${_perfopt_self_h%%.*}"',
        '  _perfopt_master="${PERFOPT_MASTER_ADDR:-${INST_MASTER_ADDR:-}}"',
        '  _perfopt_py=""',
        "  if command -v python3 >/dev/null 2>&1; then",
        '    _perfopt_py="python3"',
        "  elif command -v python >/dev/null 2>&1; then",
        '    _perfopt_py="python"',
        "  fi",
        *cand_build_lines,
        "  if (( ${#_perfopt_peer_cands[@]} > 0 )); then",
        '    for _perfopt_cand in "${_perfopt_peer_cands[@]}"; do',
        '      if [[ -z "$_perfopt_cand" ]]; then continue; fi',
        '      _PERFOPT_PEER_HOST="$_perfopt_cand"',
        '      _PERFOPT_PEER_IP=""',
        '      if [[ "$_PERFOPT_PEER_HOST" =~ ^([0-9]{1,3}\\.){3}[0-9]{1,3}$ ]]; then',
        '        _PERFOPT_PEER_IP="$_PERFOPT_PEER_HOST"',
        "      else",
        "        if command -v getent >/dev/null 2>&1; then",
        "          read -r _PERFOPT_PEER_IP _ <<< "
        '"$(getent ahostsv4 "$_PERFOPT_PEER_HOST" 2>/dev/null || true)" || true',
        "        fi",
        '        if [[ -z "$_PERFOPT_PEER_IP" && -n "$_perfopt_py" ]]; then',
        f'          _PERFOPT_PEER_IP="$("$_perfopt_py" -c {shlex.quote(_OMPI_RESOLVE_IPV4_PY)} '
        '"$_PERFOPT_PEER_HOST" 2>/dev/null || true)"',
        "        fi",
        "      fi",
        '      if [[ ! "$_PERFOPT_PEER_IP" =~ ^([0-9]{1,3}\\.){3}[0-9]{1,3}$ '
        '|| "$_PERFOPT_PEER_IP" == 127.* ]]; then',
        "        continue",
        "      fi",
        '      _perfopt_cand_if=""',
        '      _perfopt_route_out=""',
        '      _perfopt_ip_bin=""',
        "      if command -v ip >/dev/null 2>&1; then",
        '        _perfopt_ip_bin="$(command -v ip)"',
        "      elif [[ -x /sbin/ip ]]; then",
        '        _perfopt_ip_bin="/sbin/ip"',
        "      elif [[ -x /usr/sbin/ip ]]; then",
        '        _perfopt_ip_bin="/usr/sbin/ip"',
        "      fi",
        '      if [[ -n "$_perfopt_ip_bin" ]]; then',
        '        _perfopt_route_out="$("$_perfopt_ip_bin" -o route get "$_PERFOPT_PEER_IP" 2>/dev/null || true)"',
        '        if [[ "$_perfopt_route_out" == "local "* ]]; then',
        "          continue",
        "        fi",
        '        if [[ "$_perfopt_route_out" =~ (^|[[:space:]])dev[[:space:]]+([^[:space:]]+) ]]; then',
        '          _perfopt_cand_if="${BASH_REMATCH[2]%%@*}"',
        "        fi",
        "      fi",
        '      if [[ -z "$_perfopt_cand_if" && -n "$_perfopt_py" ]]; then',
        f'        _perfopt_cand_if="$("$_perfopt_py" -c {shlex.quote(_OMPI_PRIMARY_IF_FALLBACK_PY)} '
        '"$_PERFOPT_PEER_IP" 2>/dev/null || true)"',
        "      fi",
        '      if [[ -n "$_perfopt_cand_if" && "$_perfopt_cand_if" != "lo" ]]; then',
        '        _PERFOPT_PRIMARY_IF="$_perfopt_cand_if"',
        "        break",
        "      fi",
        "    done",
        "  fi",
        '  if [[ -z "$_PERFOPT_PRIMARY_IF" && -n "$_perfopt_nccl_if" ]]; then',
        '    if [[ ! -d /sys/class/net || -e "/sys/class/net/${_perfopt_nccl_if}" ]]; then',
        '      _PERFOPT_PRIMARY_IF="$_perfopt_nccl_if"',
        "    fi",
        "  fi",
        '  if [[ -n "$_PERFOPT_PRIMARY_IF" && "$_PERFOPT_PRIMARY_IF" != "lo" ]]; then',
        '    export OMPI_MCA_btl_tcp_if_include="$_PERFOPT_PRIMARY_IF"',
        '    export OMPI_MCA_oob_tcp_if_include="$_PERFOPT_PRIMARY_IF"',
        '    export PMIX_MCA_ptl_base_if_include="$_PERFOPT_PRIMARY_IF"',
        "    unset OMPI_MCA_btl_tcp_if_exclude OMPI_MCA_oob_tcp_if_exclude PMIX_MCA_ptl_base_if_exclude",
        "    export _PERFOPT_OMPI_IF_AUTO=1",
        '  elif [[ "${_PERFOPT_OMPI_IF_AUTO:-0}" == "1" && -n "${OMPI_MCA_btl_tcp_if_include:-}" '
        '&& "${OMPI_MCA_btl_tcp_if_include:-}" != */* ]]; then',
        "    export OMPI_MCA_btl_tcp_if_include",
        '    export OMPI_MCA_oob_tcp_if_include="${OMPI_MCA_oob_tcp_if_include:-$OMPI_MCA_btl_tcp_if_include}"',
        '    export PMIX_MCA_ptl_base_if_include="${PMIX_MCA_ptl_base_if_include:-$OMPI_MCA_btl_tcp_if_include}"',
        "    unset OMPI_MCA_btl_tcp_if_exclude OMPI_MCA_oob_tcp_if_exclude PMIX_MCA_ptl_base_if_exclude",
        "  else",
        '    if [[ "${_PERFOPT_OMPI_IF_AUTO:-0}" == "1" ]]; then',
        "      unset OMPI_MCA_btl_tcp_if_include OMPI_MCA_oob_tcp_if_include "
        "PMIX_MCA_ptl_base_if_include _PERFOPT_OMPI_IF_AUTO",
        "    fi",
        *fallback_lines,
        "  fi",
        "  unset _PERFOPT_PRIMARY_IF _PERFOPT_PEER_HOST _PERFOPT_PEER_IP "
        "_perfopt_nccl_raw _perfopt_nccl_if _perfopt_self_h _perfopt_self_short "
        "_perfopt_master _perfopt_master_short _perfopt_self_env _perfopt_self_env_short "
        "_perfopt_master_cand _perfopt_is_self _perfopt_other_cands _perfopt_peer_cands "
        "_perfopt_hosts_raw _perfopt_host_arr _perfopt_entry _perfopt_h _perfopt_hs "
        "_perfopt_rank_num _perfopt_py _perfopt_ip_bin _perfopt_cand _perfopt_cand_if _perfopt_route_out",
        "fi",
    ]
    if is_rank_shim:
        lines.append("unset _PERFOPT_OMPI_IF_AUTO")
    return lines


def _render_gang_rank_cache_shim(
    *,
    triton_tag: str,
    gpus_per_node: int,
    role_env_lines: Sequence[str] = (),
    common_env_file: str = "",
    multi_node: bool = False,
) -> str:
    """Render per-MPI-rank bash wrapper setting RANK/LOCAL_RANK/WORLD_SIZE, env, and caches."""
    default_gpn = max(1, int(gpus_per_node))
    lines: list[str] = [
        '_RANK="${OMPI_COMM_WORLD_RANK:-${PMIX_RANK:-${SLURM_PROCID:-0}}}"',
        '_WS="${OMPI_COMM_WORLD_SIZE:-${PMIX_SIZE:-${PERFOPT_WORLD_SIZE:-1}}}"',
        f'_GPN="${{PERFOPT_GPUS_PER_NODE:-${{GPUS_PER_NODE:-{default_gpn}}}}}"',
        'if ! [[ "$_GPN" =~ ^[1-9][0-9]*$ ]]; then _GPN=1; fi',
        '_LOCAL_RANK="${OMPI_COMM_WORLD_LOCAL_RANK:-${SLURM_LOCALID:-${PMI_LOCAL_RANK:-}}}"',
        'if [[ -z "$_LOCAL_RANK" ]]; then _LOCAL_RANK=$(( _RANK % _GPN )); fi',
    ]
    if common_env_file.strip():
        quoted_common = shlex.quote(common_env_file.strip())
        lines.append(f"if [[ -f {quoted_common} ]]; then source {quoted_common}; fi")
    ompi_if_lines = (
        _render_ompi_primary_if_detect_lines(is_rank_shim=True)
        if multi_node
        else _render_ompi_tcp_if_lines()
    )
    lines.extend(
        [
            *role_env_lines,
            *ompi_if_lines,
            'export MASTER_ADDR="${PERFOPT_MASTER_ADDR:-127.0.0.1}"',
            'export MASTER_PORT="${PERFOPT_MASTER_PORT:-29500}"',
            'export RANK="$_RANK"',
            'export LOCAL_RANK="$_LOCAL_RANK"',
            'export WORLD_SIZE="$_WS"',
            *render_unified_autotuner_cache_lines(rank_expr="$_RANK"),
            *render_triton_local_cache_lines(triton_tag, rank_expr="$_RANK"),
            'exec "$@"',
        ]
    )
    return "\n".join(lines)


def _render_gang_instance_launch_subshell(
    *,
    inst_name: str,
    inst_nodes: int,
    inst_gpus: int,
    gpus_per_node: int,
    master_port: int,
    serve_cmd: str,
    triton_tag: str,
    service_status_dir: str,
    gang_done_file: str,
    pre_launch_hooks: Sequence[str] = (),
    devices: Sequence[int] | None = None,
    role_env_lines: Sequence[str] = (),
    common_env_file: str = "",
) -> str:
    """Render the ``setsid bash -c`` command launching one Agg or Disagg instance via ``mpirun``."""
    is_multi_node = int(inst_nodes) > 1
    rank_shim = _render_gang_rank_cache_shim(
        triton_tag=triton_tag,
        gpus_per_node=gpus_per_node,
        role_env_lines=role_env_lines,
        common_env_file=common_env_file,
        multi_node=is_multi_node,
    )
    status_file = f"{service_status_dir.rstrip('/')}/{inst_name}.rc"
    device_lines = (
        _render_subnode_cuda_visible_devices_lines(devices)
        if devices is not None and 0 < len(devices) < max(1, int(gpus_per_node))
        else []
    )
    ompi_if_lines = (
        _render_ompi_primary_if_detect_lines(is_rank_shim=False)
        if is_multi_node
        else _render_ompi_tcp_if_lines()
    )
    lines: list[str] = [
        "set -uo pipefail",
        '_PERFOPT_SAVED_PMIX_PTL_INC="${PMIX_MCA_ptl_base_if_include:-}"',
        '_PERFOPT_SAVED_PMIX_PTL_EXC="${PMIX_MCA_ptl_base_if_exclude:-}"',
        *render_strip_outer_scheduler_env_lines(),
        'if [[ -n "$_PERFOPT_SAVED_PMIX_PTL_INC" ]]; then',
        '  export PMIX_MCA_ptl_base_if_include="$_PERFOPT_SAVED_PMIX_PTL_INC"',
        "fi",
        'if [[ -n "$_PERFOPT_SAVED_PMIX_PTL_EXC" ]]; then',
        '  export PMIX_MCA_ptl_base_if_exclude="$_PERFOPT_SAVED_PMIX_PTL_EXC"',
        "fi",
        "unset _PERFOPT_SAVED_PMIX_PTL_INC _PERFOPT_SAVED_PMIX_PTL_EXC",
        *role_env_lines,
        *device_lines,
        *pre_launch_hooks,
        'export PERFOPT_MASTER_ADDR="${INST_MASTER_ADDR:-127.0.0.1}"',
        f"export PERFOPT_MASTER_PORT={int(master_port)}",
        f"export PERFOPT_WORLD_SIZE={int(inst_gpus)}",
        f"export PERFOPT_GPUS_PER_NODE={max(1, int(gpus_per_node))}",
        *(['export PERFOPT_INST_HOSTS="${INST_HOSTS:-}"'] if is_multi_node else []),
        'export OMPI_MCA_pml="${OMPI_MCA_pml:-ob1}"',
        *ompi_if_lines,
        "set +e",
    ]
    if not is_multi_node:
        lines.append(
            f"mpirun --allow-run-as-root --oversubscribe -np {int(inst_gpus)} "
            f"bash -c {shlex.quote(rank_shim)} _ {serve_cmd}"
        )
    else:
        per_node_ranks = max(1, (int(inst_gpus) + int(inst_nodes) - 1) // int(inst_nodes))
        lines.extend(
            [
                f"_PER_NODE_RANKS={per_node_ranks}",
                'INST_HOSTS_SLOTS=""',
                'IFS="," read -r -a _inst_host_arr <<< "${INST_HOSTS:-}"',
                'for _ih in "${_inst_host_arr[@]}"; do',
                '  [[ -z "$_ih" ]] && continue',
                '  _ih_host="${_ih%%:*}"',
                '  _ih_slots="${_ih#*:}"',
                '  if [[ "$_ih_host" == "$_ih" || ! "$_ih_slots" =~ ^[1-9][0-9]*$ ]]; then',
                '    _ih_slots="$_PER_NODE_RANKS"',
                "  fi",
                '  INST_HOSTS_SLOTS="${INST_HOSTS_SLOTS:+${INST_HOSTS_SLOTS},}${_ih_host}:${_ih_slots}"',
                "done",
                "_MPIRUN_X_ARGS=("
                "-x PATH -x PYTHONPATH -x PERFOPT_MASTER_ADDR -x PERFOPT_MASTER_PORT "
                "-x PERFOPT_WORLD_SIZE -x PERFOPT_GPUS_PER_NODE -x PERFOPT_INST_HOSTS)",
                'if [[ -n "${_PERFOPT_OMPI_IF_AUTO:-}" ]]; then',
                "  _MPIRUN_X_ARGS+=(-x _PERFOPT_OMPI_IF_AUTO)",
                "fi",
                'if [[ -n "${OMPI_MCA_btl_tcp_if_include:-}" ]]; then',
                "  _MPIRUN_X_ARGS+=(-x OMPI_MCA_btl_tcp_if_include)",
                'elif [[ -n "${OMPI_MCA_btl_tcp_if_exclude:-}" ]]; then',
                "  _MPIRUN_X_ARGS+=(-x OMPI_MCA_btl_tcp_if_exclude)",
                "fi",
                'if [[ -n "${OMPI_MCA_oob_tcp_if_include:-}" ]]; then',
                "  _MPIRUN_X_ARGS+=(-x OMPI_MCA_oob_tcp_if_include)",
                'elif [[ -n "${OMPI_MCA_oob_tcp_if_exclude:-}" ]]; then',
                "  _MPIRUN_X_ARGS+=(-x OMPI_MCA_oob_tcp_if_exclude)",
                "fi",
                'if [[ -n "${PMIX_MCA_ptl_base_if_include:-}" ]]; then',
                "  _MPIRUN_X_ARGS+=(-x PMIX_MCA_ptl_base_if_include)",
                'elif [[ -n "${PMIX_MCA_ptl_base_if_exclude:-}" ]]; then',
                "  _MPIRUN_X_ARGS+=(-x PMIX_MCA_ptl_base_if_exclude)",
                "fi",
                "while IFS= read -r _ev; do",
                '  [[ "$_ev" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue',
                '  [[ -v "$_ev" ]] || continue',
                '  case "$_ev" in',
                "    CUDA_VISIBLE_DEVICES|TRITON_CACHE_DIR|PATH|PYTHONPATH|"
                "PERFOPT_MASTER_ADDR|PERFOPT_MASTER_PORT|PERFOPT_WORLD_SIZE|"
                "PERFOPT_GPUS_PER_NODE|PERFOPT_INST_HOSTS|_PERFOPT_OMPI_IF_AUTO|"
                "OMPI_MCA_btl_tcp_if_include|OMPI_MCA_btl_tcp_if_exclude|"
                "OMPI_MCA_oob_tcp_if_include|OMPI_MCA_oob_tcp_if_exclude|"
                "PMIX_MCA_ptl_base_if_include|PMIX_MCA_ptl_base_if_exclude)",
                "      continue ;;",
                f"    {_GANG_PROPAGATED_ENV_PATTERNS})",
                '      _MPIRUN_X_ARGS+=(-x "$_ev") ;;',
                "  esac",
                'done <<< "$(compgen -e)"',
                f'mpirun --allow-run-as-root -H "$INST_HOSTS_SLOTS" '
                f"--map-by ppr:{per_node_ranks}:node --bind-to none -np {int(inst_gpus)} "
                '"${_MPIRUN_X_ARGS[@]}" '
                f"bash -c {shlex.quote(rank_shim)} _ {serve_cmd}",
            ]
        )
    lines.extend(
        [
            "_inst_rc=$?",
            f"if [[ ! -f {shlex.quote(gang_done_file)} ]]; then",
            f"  mkdir -p {shlex.quote(service_status_dir.rstrip('/'))} 2>/dev/null || true",
            '  _rec_rc="$_inst_rc"',
            '  if [[ "$_rec_rc" -eq 0 ]]; then _rec_rc=1; fi',
            f'  _rc_tmp="{status_file}.tmp.$$"',
            f'  printf \'%s\\n\' "$_rec_rc" > "$_rc_tmp" 2>/dev/null '
            f'&& mv -f "$_rc_tmp" {shlex.quote(status_file)} 2>/dev/null || true',
            "fi",
            'exit "$_inst_rc"',
        ]
    )
    return "\n".join(lines)


@dataclass(frozen=True)
class GangTopologyPlan:
    """Resolved single-script NVL72 Gang plan for multi-node Agg or arbitrary Disagg ``xPyD``."""

    deployment: Literal["agg", "disagg"]
    topology_label: str
    nodes: int
    gpus_per_node: int
    total_gpus: int
    script: str
    py_rsh_port: int
    py_rsh_token: str
    py_rsh_token_file: str
    ctx_instances: int = 0
    gen_instances: int = 0
    ctx_nodes_per_instance: tuple[int, ...] = ()
    gen_nodes_per_instance: tuple[int, ...] = ()
    ctx_gpus_per_instance: tuple[int, ...] = ()
    gen_gpus_per_instance: tuple[int, ...] = ()
    proxy_port: int = DEFAULT_MULTISTEP_SERVER_PORT
    server_port: int = DEFAULT_MULTISTEP_SERVER_PORT
    service_status_dir: str = ""
    service_instance_names: tuple[str, ...] = ()
    worlds: tuple[WorldSpec, ...] = ()
    staged_files: dict[str, bytes] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this gang topology plan to a JSON-compatible dictionary (redacting auth token)."""
        return {
            "execution_mode": "gang",
            "deployment": self.deployment,
            "topology_label": self.topology_label,
            "nodes": self.nodes,
            "gpus_per_node": self.gpus_per_node,
            "total_gpus": self.total_gpus,
            "py_rsh_port": self.py_rsh_port,
            "py_rsh_token_file": self.py_rsh_token_file,
            "ctx_instances": self.ctx_instances,
            "gen_instances": self.gen_instances,
            "ctx_nodes_per_instance": list(self.ctx_nodes_per_instance),
            "gen_nodes_per_instance": list(self.gen_nodes_per_instance),
            "ctx_gpus_per_instance": list(self.ctx_gpus_per_instance),
            "gen_gpus_per_instance": list(self.gen_gpus_per_instance),
            "proxy_port": self.proxy_port,
            "server_port": self.server_port,
            "service_status_dir": self.service_status_dir,
            "service_instance_names": list(self.service_instance_names),
            "worlds": [world.to_dict() for world in self.worlds],
        }


def build_gang_job_script(
    *,
    job_id: str,
    container_workdir: str,
    container_run_dir: str,
    container_out_dir: str,
    container_spool_dir: str,
    checkpoint_path: str = DEFAULT_CHECKPOINT_MOUNT,
    deployment: str = "agg",
    total_gpus: int | None = None,
    gpus_per_node: int = DEFAULT_GPUS_PER_NODE,
    base_config_yaml: str = "",
    overlay_mapping: Mapping[str, Any] | Path | CandidateOverlay | None = None,
    locked_invariants: Mapping[str, Any] | Sequence[tuple[str, Any]] = (),
    disagg_spec: Mapping[str, Any] | None = None,
    bench_commands: Sequence[str] | None = None,
    concurrency: int | None = None,
    run_l1_logits: bool = False,
    ready_timeout_s: int = DEFAULT_SERVER_READY_TIMEOUT_S,
    server_port: int = DEFAULT_MULTISTEP_SERVER_PORT,
    env: Mapping[str, str] | None = None,
    python_bin: str = "/usr/bin/python3",
    commit_sha: str = "",
    token: str = "",
    wall_s: int | float | str | None = None,
    priority: int = 0,
    tree: str = "",
    unset_forced_al: bool = False,
    profile_mode: bool = False,
    setup: Sequence[str] = (),
    py_rsh_port: int | None = None,
    py_rsh_token: str | None = None,
    stage_unpack_lines: Sequence[str] = (),
    use_harness_driver: bool | None = None,
) -> GangTopologyPlan:
    """Build a unified NVL72 Gang spool script for multi-node Agg (2..8N) or arbitrary Disagg ``xPyD``.

    Emits a single ``#spool: gpus=all nodes=<K> ...`` script executed concurrently across all ``K``
    nodes allocated by ``_compute/scheduler.py::_gang_step`` inside one ``--segment=N`` container
    lease (zero broker 8-step cap, zero outer Slurm PMIx contention):

    - Every node runs base env -> ``setup`` -> role env -> venv ``PATH`` -> node-local ``/tmp``
      Triton cache -> unified AutoTuner warm-seeding (``rank>=4`` copies ``rank-0..3`` seeds) ->
      ``py_rsh`` bootstrap with per-job hashed port (``22225..27224``) and 256-bit ``0o600`` token ->
      ``gang_ready`` all-node barrier.
    - Agg ``K``-node: ``NODE_RANK == 0`` strips outer scheduler env, launches ``mpirun -H`` across
      all ``K`` nodes via the ``PATH`` ``ssh`` shim, waits for ``/health``, runs all
      ``bench_commands`` sequentially against one live server, writes ``gang_done``, and records
      ``<spool>/done/<job_id>.{rc,json}`` under ``BENCH_OK=0/1`` guard; peers wait for ``gang_done``.
    - Disagg ``xPyD`` (arbitrary ``P`` CTX + ``D`` GEN, mixing 1N local and 2N+ cross-node instances):
      statically partitions node rank ranges; each instance lead launches an isolated local or
      cross-node ``mpirun`` world, publishes ``endpoints/{ctx,gen}_*.endpoint``, and writes
      ``service_status/<inst>.rc`` on premature exit; ``NODE_RANK == 0`` runs ``ctx_0`` alongside
      the Disagg proxy (``--server_start_timeout 7200 --request_timeout 7200``) + benchmark client
      with 5s fail-fast, ``gang_done`` coordination, and full process-group + ``/tmp`` cleanup.
    """
    safe_id = _validate_job_id(job_id)
    gpn = _positive_int(gpus_per_node)
    if gpn is None:
        raise ValueError(f"gpus_per_node must be >= 1, got {gpus_per_node!r}")

    run_dir = container_run_dir.rstrip("/")
    out_dir = container_out_dir.rstrip("/")
    spool_dir = container_spool_dir.rstrip("/")
    workdir = container_workdir.strip() or DEFAULT_REMOTE_WORKDIR
    staged_tree = tree.strip() or workdir
    unpack_lines = [str(line) for line in stage_unpack_lines if str(line).strip()]
    ckpt = checkpoint_path.strip() or DEFAULT_CHECKPOINT_MOUNT
    setup_lines = [str(line) for line in setup if str(line).strip()]
    base_env: dict[str, str] = {str(k): str(v) for k, v in (env or {}).items()}
    if "CUDA_VISIBLE_DEVICES" in base_env:
        raise ValueError("refusing to hardcode CUDA_VISIBLE_DEVICES in gang environment")

    eff_deployment = str(deployment or "").strip().lower()
    if disagg_spec is not None:
        eff_deployment = "disagg"
    elif not eff_deployment:
        eff_deployment = "agg"
    if eff_deployment not in ("agg", "disagg"):
        raise ValueError(f"unsupported deployment {deployment!r}; expected 'agg' or 'disagg'")

    eff_token = str(token or "").strip() or uuid.uuid4().hex
    resolved_port = int(py_rsh_port) if py_rsh_port is not None else _select_py_rsh_port(safe_id)
    if not (0 < resolved_port <= 65535):
        raise ValueError(f"py_rsh_port must be in 1..65535, got {resolved_port!r}")
    resolved_rsh_token = (
        str(py_rsh_token).strip()
        if py_rsh_token is not None and str(py_rsh_token).strip()
        else generate_auth_token()
    )

    def _default_bench_cmds(base_url_expr: str) -> list[str]:
        if bench_commands:
            return [
                cmd.replace("__BASE_URL__", base_url_expr)
                .replace("__REMOTE_RUN_DIR__", run_dir)
                .replace("__REMOTE_OUT_DIR__", out_dir)
                for cmd in bench_commands
            ]
        conc_flag = (
            f" --concurrency {int(concurrency)}"
            if concurrency is not None
            and not isinstance(concurrency, bool)
            and int(concurrency) > 0
            else ""
        )
        cmds = [
            f'bash "{run_dir}/runner/run_bench.sh" '
            f'--base-url "{base_url_expr}" '
            f'--out-dir "{out_dir}/bench"{conc_flag}'
        ]
        if run_l1_logits:
            cmds.append(
                f'bash "{run_dir}/runner/run_accuracy.sh" '
                f'--mode l1 --base-url "{base_url_expr}" '
                f'--out-dir "{out_dir}/l1"'
            )
        return cmds

    py_rsh_path = f"{spool_dir}/{COMPUTE_RUNTIME_DIRNAME}/py_rsh.py"
    harness_driver_path = f"{spool_dir}/{COMPUTE_RUNTIME_DIRNAME}/harness_driver.py"
    harness_spec_path = f"{run_dir}/config/harness_driver_spec.json"
    gang_common_env_file = f"{run_dir}/config/gang_common_env.sh"
    py_rsh_token_file = f"{run_dir}/py_rsh.token"
    gang_ready_dir = f"{run_dir}/gang_ready"
    gang_done_file = f"{run_dir}/gang_done"
    service_status_dir = f"{run_dir}/service_status"
    endpoints_dir = f"{run_dir}/endpoints"
    done_dir = f"{spool_dir}/done"
    done_json = f"{done_dir}/{safe_id}.json"
    done_rc = f"{done_dir}/{safe_id}.rc"
    triton_job_tag = f"gang-{safe_id}"
    safe_triton_glob_tag = re.sub(r"[^A-Za-z0-9._-]+", "-", triton_job_tag).strip("-") or "gang"
    shim_dir_expr = f"${{TMPDIR:-/tmp}}/perfopt-gang-shim-{safe_triton_glob_tag}-n${{NODE_RANK}}-$$"
    python_path_lines = _render_python_bin_path_lines(python_bin)

    staged_files: dict[str, bytes] = {
        "py_rsh.token": f"{resolved_rsh_token}\n".encode("utf-8"),
    }

    def _build_spool_header(num_nodes: int) -> str:
        header_tokens = [
            "gpus=all",
            f"nodes={int(num_nodes)}",
            f"token={eff_token}",
            f"tree={staged_tree}",
        ]
        if wall_s is not None:
            header_tokens.append(f"wall={_normalize_wall_s(wall_s)}")
        if priority:
            header_tokens.append(f"priority={int(priority)}")
        return "#spool: " + " ".join(header_tokens)

    def _build_common_preamble(
        *,
        num_nodes: int,
        dep: str,
        resolved_gpus: int,
    ) -> list[str]:
        barrier_timeout = min(300, max(30, int(ready_timeout_s)))
        return [
            "#!/usr/bin/env bash",
            "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
            "# SPDX-License-Identifier: Apache-2.0",
            _build_spool_header(num_nodes),
            "set -euo pipefail",
            *unpack_lines,
            f"cd {shlex.quote(workdir)} || exit 1",
            "",
            'NODE_RANK="${MV2FLOW_JOB_NODE_RANK:-0}"',
            f"JOB_NODES={int(num_nodes)}",
            'JOB_HOSTS_RAW="${MV2FLOW_JOB_HOSTS:-$(hostname -f 2>/dev/null || hostname)}"',
            'IFS="," read -r -a GANG_HOSTS <<< "$JOB_HOSTS_RAW"',
            'SELF_HOST="${GANG_HOSTS[$NODE_RANK]:-$(hostname -f 2>/dev/null || hostname)}"',
            'MASTER_HOST="${MV2FLOW_JOB_MASTER:-${GANG_HOSTS[0]:-$SELF_HOST}}"',
            "export NODE_RANK SELF_HOST MASTER_HOST",
            "",
            f"GANG_READY_DIR={shlex.quote(gang_ready_dir)}",
            f"GANG_DONE_FILE={shlex.quote(gang_done_file)}",
            f"PY_RSH_TOKEN_FILE={shlex.quote(py_rsh_token_file)}",
            f"DONE_DIR={shlex.quote(done_dir)}",
            f"DONE_JSON={shlex.quote(done_json)}",
            f"DONE_RC={shlex.quote(done_rc)}",
            f"GANG_BARRIER_TIMEOUT={barrier_timeout}",
            '_PERFOPT_TRITON_LOCAL_DIR=""',
            '_PERFOPT_PY_RSH_SHIM_DIR=""',
            '_PERFOPT_PY_RSH_STATE_DIR=""',
            '_PERFOPT_PY_RSH_LOG_FILE=""',
            '_PERFOPT_PY_RSH_PID_FILE=""',
            '_PERFOPT_PY_RSH_READY_FILE=""',
            "_DONE_RECEIPT_WRITTEN=0",
            "BENCH_OK=0",
            'SERVER_PID=""',
            'SERVER_PGID=""',
            'CTX0_PID=""',
            'CTX0_PGID=""',
            'PROXY_PID=""',
            'PROXY_PGID=""',
            "EXTRA_SVC_PIDS=()",
            "EXTRA_SVC_PGIDS=()",
            "",
            *_render_write_done_receipt_fn_lines(
                python_bin=python_bin,
                job_id=safe_id,
                token=eff_token,
                deployment=dep,
                nodes=num_nodes,
                total_gpus=resolved_gpus,
                execution_mode="gang",
                rank0_only=True,
            ),
            "",
            "_kill_pgid() {",
            '  local _pid="${1:-}"',
            '  local _pgid="${2:-}"',
            '  if [[ -n "$_pgid" ]]; then',
            '    kill -TERM -- "-$_pgid" 2>/dev/null || true',
            "  fi",
            '  if [[ -n "$_pid" ]] && kill -0 "$_pid" 2>/dev/null; then',
            '    kill -TERM "$_pid" 2>/dev/null || true',
            "  fi",
            '  if [[ -n "$_pid" ]]; then',
            "    for _ in 1 2 3 4 5 6; do",
            '      kill -0 "$_pid" 2>/dev/null || break',
            "      sleep 0.5",
            "    done",
            "  fi",
            '  if [[ -n "$_pgid" ]]; then',
            '    kill -KILL -- "-$_pgid" 2>/dev/null || true',
            "  fi",
            '  if [[ -n "$_pid" ]] && kill -0 "$_pid" 2>/dev/null; then',
            '    kill -KILL "$_pid" 2>/dev/null || true',
            "  fi",
            '  if [[ -n "$_pid" ]]; then',
            '    wait "$_pid" 2>/dev/null || true',
            "  fi",
            "}",
            "",
            "_launch_bg_cmd() {",
            '  local _cmd="$1"',
            '  local _log="$2"',
            '  mkdir -p "$(dirname "$_log")" 2>/dev/null || true',
            "  if command -v setsid >/dev/null 2>&1; then",
            '    setsid bash -c "$_cmd" _ >"$_log" 2>&1 &',
            "    _BG_PID=$!",
            "    _BG_PGID=$_BG_PID",
            "  else",
            "    set -m",
            '    bash -c "$_cmd" _ >"$_log" 2>&1 &',
            "    _BG_PID=$!",
            "    _BG_PGID=$_BG_PID",
            "    set +m",
            "  fi",
            "}",
            "",
            "cleanup_gang() {",
            '  local _rc="${1:-$?}"',
            "  trap - EXIT INT TERM",
            '  if [[ "$NODE_RANK" == "0" ]]; then',
            '    if [[ "$_rc" -eq 0 && "${BENCH_OK:-0}" -ne 1 ]]; then',
            "      _rc=143",
            "    fi",
            '    mkdir -p "$(dirname "$GANG_DONE_FILE")" 2>/dev/null || true',
            '    printf \'%s\\n\' "$_rc" > "${GANG_DONE_FILE}.tmp.$$" 2>/dev/null '
            '&& mv -f "${GANG_DONE_FILE}.tmp.$$" "$GANG_DONE_FILE" 2>/dev/null || true',
            "  fi",
            '  _kill_pgid "${PROXY_PID:-}" "${PROXY_PGID:-}"',
            '  _kill_pgid "${SERVER_PID:-}" "${SERVER_PGID:-}"',
            '  _kill_pgid "${CTX0_PID:-}" "${CTX0_PGID:-}"',
            '  for _eidx in "${!EXTRA_SVC_PIDS[@]}"; do',
            '    _kill_pgid "${EXTRA_SVC_PIDS[$_eidx]:-}" "${EXTRA_SVC_PGIDS[$_eidx]:-}"',
            "  done",
            "  if declare -F cleanup_py_rsh >/dev/null 2>&1; then",
            "    cleanup_py_rsh",
            "  fi",
            '  if [[ -n "${_PERFOPT_TRITON_LOCAL_DIR:-}" ]]; then',
            '    rm -rf "$_PERFOPT_TRITON_LOCAL_DIR" 2>/dev/null || true',
            "  fi",
            f'  rm -rf "${{TMPDIR:-/tmp}}"/perfopt-triton-*-{safe_triton_glob_tag}-* 2>/dev/null || true',
            '  if [[ -n "${_PERFOPT_PY_RSH_SHIM_DIR:-}" ]]; then',
            '    rm -rf "$_PERFOPT_PY_RSH_SHIM_DIR" 2>/dev/null || true',
            "  fi",
            '  rm -f "${_PERFOPT_PY_RSH_LOG_FILE:-}" "${_PERFOPT_PY_RSH_PID_FILE:-}" '
            '"${_PERFOPT_PY_RSH_READY_FILE:-}" 2>/dev/null || true',
            '  if [[ -n "${_PERFOPT_PY_RSH_STATE_DIR:-}" ]]; then',
            '    rmdir "$_PERFOPT_PY_RSH_STATE_DIR" 2>/dev/null || true',
            "  fi",
            '  write_done_receipt "$_rc"',
            '  exit "$_rc"',
            "}",
            "trap 'cleanup_gang \"$?\"' EXIT",
            "trap 'exit 130' INT",
            "trap 'exit 143' TERM",
            "",
        ]

    def _build_py_rsh_and_barrier(num_nodes: int) -> list[str]:
        return [
            f"mkdir -p {shlex.quote(out_dir)} {shlex.quote(endpoints_dir)} "
            f'{shlex.quote(service_status_dir)} "$GANG_READY_DIR" "$DONE_DIR"',
            'if [[ "$NODE_RANK" == "0" && ! -s "$PY_RSH_TOKEN_FILE" ]]; then',
            f'  {shlex.quote(python_bin)} -c {shlex.quote(_PY_RSH_TOKEN_GEN_PY)} "$PY_RSH_TOKEN_FILE"',
            "fi",
            *render_py_rsh_gang_bootstrap_lines(
                py_rsh_path=py_rsh_path,
                python_bin=python_bin,
                port=resolved_port,
                token_file=py_rsh_token_file,
                shim_dir=shim_dir_expr,
            ),
            'printf \'%s\\n\' "$SELF_HOST" > "${GANG_READY_DIR}/node_${NODE_RANK}.ready.tmp.$$"',
            'mv -f "${GANG_READY_DIR}/node_${NODE_RANK}.ready.tmp.$$" '
            '"${GANG_READY_DIR}/node_${NODE_RANK}.ready"',
            "_barrier_start=$(date +%s)",
            "while true; do",
            '  if [[ -f "$GANG_DONE_FILE" ]]; then',
            '    if [[ "$NODE_RANK" == "0" ]]; then exit 1; else exit 0; fi',
            "  fi",
            "  _ready_count=0",
            f"  for (( _ri=0; _ri<{int(num_nodes)}; _ri++ )); do",
            '    if [[ -s "${GANG_READY_DIR}/node_${_ri}.ready" ]]; then',
            "      _ready_count=$(( _ready_count + 1 ))",
            "    fi",
            "  done",
            f"  if (( _ready_count >= {int(num_nodes)} )); then break; fi",
            "  if (( $(date +%s) - _barrier_start >= GANG_BARRIER_TIMEOUT )); then",
            '    echo "gang: timed out waiting for all nodes ready '
            f'(${{_ready_count}}/{int(num_nodes)})" >&2',
            "    exit 124",
            "  fi",
            "  sleep 0.5",
            "done",
            "",
        ]

    if eff_deployment == "agg":
        base_cfg, agg_overlay_env, agg_pre_launch_hooks = merge_serving_config_and_overlay(
            base_config_yaml,
            overlay_mapping,
            locked_invariants=locked_invariants,
        )
        merged_yaml = yaml.safe_dump(base_cfg, sort_keys=True)
        staged_files["config/merged_serving_config.yaml"] = merged_yaml.encode("utf-8")

        inferred_gpus = _positive_int(total_gpus) or _gpus_from_serving_config(base_cfg)
        if inferred_gpus is None:
            raise ValueError(
                "gang Agg plan requires total_gpus or tensor_parallel_size in base config"
            )
        nodes, agg_layout = plan_world_layout(
            [("agg_server", "agg", inferred_gpus)],
            gpus_per_node=gpn,
        )
        if nodes < 2:
            raise ValueError(
                f"gang Agg plan requires nodes >= 2 (total_gpus={inferred_gpus}, "
                f"gpus_per_node={gpn} yields nodes={nodes})"
            )
        agg_slot = agg_layout["agg_server"]

        tp_size, ep_size, pp_size = _derive_parallel_sizes(base_cfg, inferred_gpus)
        parallel_flags = _format_serve_parallel_flags(tp_size, ep_size, pp_size)
        if bool(base_cfg.get("enable_attention_dp")):
            topology_label = f"dep{inferred_gpus}"
        elif pp_size > 1:
            topology_label = f"tp{tp_size}pp{pp_size}"
        else:
            topology_label = f"tp{tp_size}"

        merged_cfg_path = f"{run_dir}/config/merged_serving_config.yaml"
        agg_ep_file = f"{endpoints_dir}/agg_server.endpoint"
        agg_log = f"{out_dir}/server/agg_server.log"
        port = int(server_port)
        agg_world = WorldSpec(
            name="agg_server",
            role="agg",
            ranks=inferred_gpus,
            node=agg_slot.node,
            nodes=agg_slot.nodes,
            devices=agg_slot.devices,
            config_path=merged_cfg_path,
            env=dict(agg_overlay_env),
        )

        agg_base_env = dict(base_env)
        if unset_forced_al:
            agg_base_env.pop("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", None)
            agg_overlay_env.pop("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", None)
        agg_base_env_lines = _render_env_exports_with_pythonpath(
            agg_base_env, prepend_pythonpath=""
        )
        agg_role_env_lines = _render_env_exports_with_pythonpath(
            agg_overlay_env, prepend_pythonpath=workdir
        )

        serve_args = (
            f"trtllm-llmapi-launch trtllm-serve {shlex.quote(ckpt)} "
            f'--host "$SELF_HOST" --port {port} '
            f"{parallel_flags} "
            f"--extra_llm_api_options {shlex.quote(merged_cfg_path)}"
        )
        if profile_mode:
            launch_serve_cmd = (
                f"bash {shlex.quote(run_dir + '/runner/run_profile.sh')} "
                f'--out-dir "{out_dir}/profile/rank-${{_RANK}}" -- '
                f"{serve_args}"
            )
        else:
            launch_serve_cmd = serve_args

        agg_inst_env_lines = [
            *agg_role_env_lines,
            *(
                ["unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS || true"]
                if unset_forced_al
                else []
            ),
        ]
        agg_subshell_cmd = _render_gang_instance_launch_subshell(
            inst_name="agg_server",
            inst_nodes=nodes,
            inst_gpus=inferred_gpus,
            gpus_per_node=gpn,
            master_port=29500,
            serve_cmd=launch_serve_cmd,
            triton_tag=f"{triton_job_tag}-agg",
            service_status_dir=service_status_dir,
            gang_done_file=gang_done_file,
            pre_launch_hooks=agg_pre_launch_hooks,
            role_env_lines=agg_inst_env_lines,
            common_env_file=gang_common_env_file,
        )
        agg_driver_spec = {
            "mode": "agg",
            "job_id": safe_id,
            "token": eff_token,
            "execution_mode": "gang",
            "nodes": nodes,
            "total_gpus": inferred_gpus,
            "spool_dir": spool_dir,
            "run_dir": run_dir,
            "out_dir": out_dir,
            "service_status_dir": service_status_dir,
            "endpoint_file": agg_ep_file,
            "server_port": port,
            "ready_timeout_s": int(ready_timeout_s),
            "gang_done_file": gang_done_file,
            "bench_commands": _default_bench_cmds("__BASE_URL__"),
        }
        staged_files["config/harness_driver_spec.json"] = (
            json.dumps(agg_driver_spec, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")

        base_url_expr = f"http://${{SELF_HOST}}:{port}"
        if use_harness_driver is True:
            agg_rank0_driver_lines = _render_harness_driver_dispatch_lines(
                python_bin=python_bin,
                driver_path=harness_driver_path,
                spec_path=harness_spec_path,
                mode="agg",
                host_var="SELF_HOST",
                server_pid_var="SERVER_PID",
                indent="  ",
                require_driver=True,
            )
            agg_rank0_fallback_lines: list[str] = []
        else:
            agg_rank0_driver_lines = (
                _render_harness_driver_dispatch_lines(
                    python_bin=python_bin,
                    driver_path=harness_driver_path,
                    spec_path=harness_spec_path,
                    mode="agg",
                    host_var="SELF_HOST",
                    server_pid_var="SERVER_PID",
                    indent="  ",
                )
                if use_harness_driver is None
                else []
            )
            agg_rank0_fallback_lines = [
                f'  HEALTH_URL="{base_url_expr}/health"',
                *(
                    f"  {line}"
                    for line in _render_health_wait_lines(
                        "HEALTH_URL",
                        python_bin=python_bin,
                        ready_timeout_s=ready_timeout_s,
                        pid_var="SERVER_PID",
                        log_hint=agg_log,
                        check_service_failures=True,
                    )
                ),
                *(f"  {cmd}" for cmd in _default_bench_cmds(base_url_expr)),
                "  BENCH_OK=1",
                "  write_done_receipt 0",
            ]

        lines: list[str] = [
            *_build_common_preamble(num_nodes=nodes, dep="agg", resolved_gpus=inferred_gpus),
            *agg_base_env_lines,
            *setup_lines,
            *_render_gang_common_env_dump_lines(
                gang_common_env_file, extra_keys=agg_base_env.keys()
            ),
            *agg_role_env_lines,
            *(
                ["unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS || true"]
                if unset_forced_al
                else []
            ),
            *python_path_lines,
            *render_triton_local_cache_lines(triton_job_tag, rank_expr="$NODE_RANK"),
            *render_unified_autotuner_cache_lines(rank_expr="$NODE_RANK"),
            *_build_py_rsh_and_barrier(nodes),
            *_render_service_status_check_lines(service_status_dir),
            'if [[ "$NODE_RANK" == "0" ]]; then',
            f"  mkdir -p {shlex.quote(out_dir + '/server')}",
            "  "
            + _render_provenance_probe_cmd(
                python_bin,
                f"{out_dir}/provenance.json",
                repo_dir=workdir,
                commit_sha=commit_sha,
            ),
            f"  printf '%s:%s\\n' \"$SELF_HOST\" {port} > {shlex.quote(agg_ep_file)}.tmp.$$",
            f"  mv -f {shlex.quote(agg_ep_file)}.tmp.$$ {shlex.quote(agg_ep_file)}",
            f"  _rem_slots={int(inferred_gpus)}",
            '  INST_HOSTS=""',
            f"  for (( _ni=0; _ni<{int(nodes)}; _ni++ )); do",
            '    _h="${GANG_HOSTS[$_ni]:-$SELF_HOST}"',
            f"    _slots=$(( _rem_slots < {int(gpn)} ? _rem_slots : {int(gpn)} ))",
            "    if (( _slots <= 0 )); then _slots=1; fi",
            "    _rem_slots=$(( _rem_slots - _slots ))",
            '    INST_HOSTS="${INST_HOSTS:+${INST_HOSTS},}${_h}:${_slots}"',
            "  done",
            '  export INST_HOSTS INST_MASTER_ADDR="$SELF_HOST" SELF_HOST',
            f"  _launch_bg_cmd {shlex.quote(agg_subshell_cmd)} {shlex.quote(agg_log)}",
            '  SERVER_PID="$_BG_PID"',
            '  SERVER_PGID="$_BG_PGID"',
            *agg_rank0_driver_lines,
            *agg_rank0_fallback_lines,
            "else",
            '  while [[ ! -f "$GANG_DONE_FILE" ]]; do',
            '    if [[ -n "${_PERFOPT_PY_RSH_PID:-}" ]] && ! kill -0 "$_PERFOPT_PY_RSH_PID" 2>/dev/null; then',
            '      echo "gang: py_rsh daemon exited prematurely on node rank $NODE_RANK" >&2',
            "      exit 1",
            "    fi",
            "    sleep 1",
            "  done",
            "fi",
        ]
        script_text = "\n".join(lines) + "\n"
        return GangTopologyPlan(
            deployment="agg",
            topology_label=topology_label,
            nodes=nodes,
            gpus_per_node=gpn,
            total_gpus=inferred_gpus,
            script=script_text,
            py_rsh_port=resolved_port,
            py_rsh_token=resolved_rsh_token,
            py_rsh_token_file=py_rsh_token_file,
            server_port=port,
            proxy_port=port,
            service_status_dir=service_status_dir,
            service_instance_names=("agg_server",),
            worlds=(agg_world,),
            staged_files=staged_files,
        )

    # Disaggregated xPyD (arbitrary P CTX + D GEN, zero broker 8-step cap).
    if not isinstance(disagg_spec, Mapping):
        raise ValueError("disagg gang deployment requires a disagg_spec mapping")

    _, ctx_gpus_tuple, ctx_cfg, ctx_env_extra = _parse_disagg_role_instances(
        disagg_spec, role="ctx", gpus_per_node=gpn
    )
    _, gen_gpus_tuple, gen_cfg, gen_env_extra = _parse_disagg_role_instances(
        disagg_spec, role="gen", gpus_per_node=gpn
    )
    num_ctx = len(ctx_gpus_tuple)
    num_gen = len(gen_gpus_tuple)
    disagg_world_entries: list[tuple[str, str, int]] = [
        *((f"ctx_{p_idx}", "ctx", int(ctx_gpus_tuple[p_idx])) for p_idx in range(num_ctx)),
        *((f"gen_{d_idx}", "gen", int(gen_gpus_tuple[d_idx])) for d_idx in range(num_gen)),
    ]
    total_nodes, disagg_layout = plan_world_layout(disagg_world_entries, gpus_per_node=gpn)
    ctx_nodes_tuple = tuple(disagg_layout[f"ctx_{p_idx}"].nodes for p_idx in range(num_ctx))
    gen_nodes_tuple = tuple(disagg_layout[f"gen_{d_idx}"].nodes for d_idx in range(num_gen))
    has_subnode_packing = any(
        slot.nodes == 1 and len(slot.devices) < gpn for slot in disagg_layout.values()
    )
    ctx_total_nodes = sum(ctx_nodes_tuple)
    resolved_total_gpus = sum(ctx_gpus_tuple) + sum(gen_gpus_tuple)
    topology_label = f"{num_ctx}P{num_gen}D"

    overlay_role = str(disagg_spec.get("overlay_role") or "gen").strip().lower()
    ctx_pre_launch_hooks: list[str] = []
    gen_pre_launch_hooks: list[str] = []
    if overlay_mapping is not None and overlay_role in ("gen", "both"):
        gen_cfg, gen_ov_env, gen_pre_launch_hooks = merge_serving_config_and_overlay(
            gen_cfg,
            overlay_mapping,
            locked_invariants=locked_invariants,
        )
        gen_env_extra.update(gen_ov_env)
    else:
        gen_cfg, _, _ = merge_serving_config_and_overlay(
            gen_cfg, None, locked_invariants=locked_invariants
        )
    if overlay_mapping is not None and overlay_role in ("ctx", "both"):
        ctx_cfg, ctx_ov_env, ctx_pre_launch_hooks = merge_serving_config_and_overlay(
            ctx_cfg,
            overlay_mapping,
            locked_invariants=locked_invariants,
        )
        ctx_env_extra.update(ctx_ov_env)
    else:
        ctx_cfg, _, _ = merge_serving_config_and_overlay(
            ctx_cfg, None, locked_invariants=locked_invariants
        )

    ctx_router_cfg = copy.deepcopy(
        dict(disagg_spec.get("ctx_router_config") or {"type": "conversation"})
    )
    gen_router_cfg = copy.deepcopy(
        dict(disagg_spec.get("gen_router_config") or {"type": "load_balancing"})
    )
    gen_strip_msg = bool(disagg_spec.get("gen_strip_message_history", True))
    gen_tokids_ctxbytes = bool(disagg_spec.get("gen_tokids_ctxbytes", True))
    subagent_header = str(
        disagg_spec.get(
            "conversation_affinity_header_for_subagents",
            DEFAULT_DISAGG_SUBAGENT_HEADER,
        )
        or ""
    ).strip()
    keep_alive_timeout = int(
        disagg_spec.get("server_keep_alive_timeout", DEFAULT_DISAGG_KEEP_ALIVE_TIMEOUT_S)
    )
    raw_start_timeout = disagg_spec.get("server_start_timeout")
    if raw_start_timeout is not None:
        server_start_timeout = max(1, int(raw_start_timeout))
    else:
        server_start_timeout = max(DEFAULT_DISAGG_SERVER_START_TIMEOUT_S, int(ready_timeout_s))
    raw_req_timeout = disagg_spec.get("request_timeout")
    if raw_req_timeout is not None:
        request_timeout = max(1, int(raw_req_timeout))
    else:
        request_timeout = DEFAULT_DISAGG_REQUEST_TIMEOUT_S
    proxy_port = int(disagg_spec.get("proxy_port", server_port))
    ctx_base_port = int(disagg_spec.get("ctx_base_port", DEFAULT_DISAGG_CTX_BASE_PORT))
    gen_base_port = int(disagg_spec.get("gen_base_port", DEFAULT_DISAGG_GEN_BASE_PORT))

    auth_key = str(
        disagg_spec.get("internal_request_auth_key")
        or ctx_cfg.get("internal_request_auth_key")
        or gen_cfg.get("internal_request_auth_key")
        or ""
    ).strip()
    if subagent_header and not auth_key:
        auth_key = secrets.token_hex(24)
    if auth_key:
        ctx_cfg["internal_request_auth_key"] = auth_key
        gen_cfg["internal_request_auth_key"] = auth_key

    staged_files["config/ctx_serving_config.yaml"] = yaml.safe_dump(ctx_cfg, sort_keys=True).encode(
        "utf-8"
    )
    staged_files["config/gen_serving_config.yaml"] = yaml.safe_dump(gen_cfg, sort_keys=True).encode(
        "utf-8"
    )

    ctx_cfg_path = f"{run_dir}/config/ctx_serving_config.yaml"
    gen_cfg_path = f"{run_dir}/config/gen_serving_config.yaml"
    disagg_cfg_path = f"{run_dir}/config/disagg_server_config.yaml"

    disagg_base_env = dict(base_env)
    if unset_forced_al:
        disagg_base_env.pop("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", None)
    disagg_base_env_lines = _render_env_exports_with_pythonpath(
        disagg_base_env, prepend_pythonpath=""
    )

    ctx_role_env = dict(ctx_env_extra)
    ctx_role_env.pop("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", None)
    ctx_role_env["CUDA_DEVICE_MAX_CONNECTIONS"] = "32"
    ctx_role_env_lines = _render_env_exports_with_pythonpath(
        ctx_role_env, prepend_pythonpath=workdir
    )

    gen_role_env = dict(gen_env_extra)
    gen_max_conn = (
        str(
            gen_role_env.get("CUDA_DEVICE_MAX_CONNECTIONS")
            or base_env.get("CUDA_DEVICE_MAX_CONNECTIONS")
            or "8"
        ).strip()
        or "8"
    )
    gen_role_env["CUDA_DEVICE_MAX_CONNECTIONS"] = gen_max_conn
    forced_al = disagg_spec.get("forced_acceptance_length")
    if (
        forced_al is not None
        and str(forced_al).strip()
        and "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS" not in gen_role_env
        and "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS" not in base_env
        and not unset_forced_al
    ):
        gen_role_env["TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS"] = str(forced_al).strip()
    if unset_forced_al:
        gen_role_env.pop("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", None)
    gen_role_env_lines = _render_env_exports_with_pythonpath(
        gen_role_env, prepend_pythonpath=workdir
    )

    proxy_role_env: dict[str, str] = {}
    raw_proxy_env = disagg_spec.get("proxy_env")
    if isinstance(raw_proxy_env, Mapping):
        for rk, rv in raw_proxy_env.items():
            proxy_role_env[str(rk)] = str(rv)
    if unset_forced_al:
        proxy_role_env.pop("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", None)
    proxy_role_env_lines = _render_env_exports_with_pythonpath(
        proxy_role_env, prepend_pythonpath=workdir
    )

    instance_specs: list[dict[str, Any]] = []
    worlds_list: list[WorldSpec] = []
    service_instance_names: list[str] = []
    ctx_endpoint_files: list[str] = []
    gen_endpoint_files: list[str] = []
    master_port_cursor = 29500

    ctx_subshell_env_lines = [
        *ctx_role_env_lines,
        "unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS || true",
    ]
    gen_subshell_env_lines = [
        *gen_role_env_lines,
        *(["unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS || true"] if unset_forced_al else []),
    ]

    for p_idx in range(num_ctx):
        inst_name = f"ctx_{p_idx}"
        slot = disagg_layout[inst_name]
        p_nodes = slot.nodes
        p_gpus = slot.ranks
        p_port = ctx_base_port + p_idx
        ep_file = f"{endpoints_dir}/{inst_name}.endpoint"
        ctx_endpoint_files.append(ep_file)
        service_instance_names.append(inst_name)
        worlds_list.append(
            WorldSpec(
                name=inst_name,
                role="ctx",
                ranks=p_gpus,
                node=slot.node,
                nodes=slot.nodes,
                devices=slot.devices,
                config_path=ctx_cfg_path,
                env=dict(ctx_role_env),
            )
        )
        ctx_tp, ctx_ep, ctx_pp = _derive_parallel_sizes(ctx_cfg, p_gpus)
        ctx_parallel_flags = _format_serve_parallel_flags(ctx_tp, ctx_ep, ctx_pp)
        ctx_serve_cmd = (
            f"trtllm-llmapi-launch trtllm-serve {shlex.quote(ckpt)} "
            f'--host "$SELF_HOST" --port {p_port} '
            f"{ctx_parallel_flags} "
            f"--extra_llm_api_options {shlex.quote(ctx_cfg_path)}"
        )
        instance_specs.append(
            {
                "name": inst_name,
                "role": "ctx",
                "idx": p_idx,
                "start_rank": slot.node,
                "nodes": p_nodes,
                "gpus": p_gpus,
                "devices": slot.devices,
                "port": p_port,
                "master_port": master_port_cursor,
                "ep_file": ep_file,
                "prov_file": f"{out_dir}/provenance_{inst_name}.json",
                "write_main_prov": p_idx == 0,
                "log_file": f"{out_dir}/server/{inst_name}.log",
                "subshell_cmd": _render_gang_instance_launch_subshell(
                    inst_name=inst_name,
                    inst_nodes=p_nodes,
                    inst_gpus=p_gpus,
                    gpus_per_node=gpn,
                    master_port=master_port_cursor,
                    serve_cmd=ctx_serve_cmd,
                    triton_tag=f"{triton_job_tag}-{inst_name}",
                    service_status_dir=service_status_dir,
                    gang_done_file=gang_done_file,
                    pre_launch_hooks=ctx_pre_launch_hooks,
                    devices=slot.devices,
                    role_env_lines=ctx_subshell_env_lines,
                    common_env_file=gang_common_env_file,
                ),
            }
        )
        master_port_cursor += 1

    for d_idx in range(num_gen):
        inst_name = f"gen_{d_idx}"
        slot = disagg_layout[inst_name]
        d_nodes = slot.nodes
        d_gpus = slot.ranks
        d_port = gen_base_port + d_idx
        ep_file = f"{endpoints_dir}/{inst_name}.endpoint"
        gen_endpoint_files.append(ep_file)
        service_instance_names.append(inst_name)
        worlds_list.append(
            WorldSpec(
                name=inst_name,
                role="gen",
                ranks=d_gpus,
                node=slot.node,
                nodes=slot.nodes,
                devices=slot.devices,
                config_path=gen_cfg_path,
                env=dict(gen_role_env),
            )
        )
        gen_tp, gen_ep, gen_pp = _derive_parallel_sizes(gen_cfg, d_gpus)
        gen_parallel_flags = _format_serve_parallel_flags(gen_tp, gen_ep, gen_pp)
        gen_serve_cmd = (
            f"trtllm-llmapi-launch trtllm-serve {shlex.quote(ckpt)} "
            f'--host "$SELF_HOST" --port {d_port} '
            f"{gen_parallel_flags} "
            f"--extra_llm_api_options {shlex.quote(gen_cfg_path)}"
        )
        if profile_mode:
            gen_launch_cmd = (
                f"bash {shlex.quote(run_dir + '/runner/run_profile.sh')} "
                f'--out-dir "{out_dir}/profile/{inst_name}-rank-${{_RANK}}" -- '
                f"{gen_serve_cmd}"
            )
        else:
            gen_launch_cmd = gen_serve_cmd
        instance_specs.append(
            {
                "name": inst_name,
                "role": "gen",
                "idx": d_idx,
                "start_rank": slot.node,
                "nodes": d_nodes,
                "gpus": d_gpus,
                "devices": slot.devices,
                "port": d_port,
                "master_port": master_port_cursor,
                "ep_file": ep_file,
                "prov_file": f"{out_dir}/provenance_{inst_name}.json",
                "write_main_prov": False,
                "log_file": f"{out_dir}/server/{inst_name}.log",
                "subshell_cmd": _render_gang_instance_launch_subshell(
                    inst_name=inst_name,
                    inst_nodes=d_nodes,
                    inst_gpus=d_gpus,
                    gpus_per_node=gpn,
                    master_port=master_port_cursor,
                    serve_cmd=gen_launch_cmd,
                    triton_tag=f"{triton_job_tag}-{inst_name}",
                    service_status_dir=service_status_dir,
                    gang_done_file=gang_done_file,
                    pre_launch_hooks=gen_pre_launch_hooks,
                    devices=slot.devices,
                    role_env_lines=gen_subshell_env_lines,
                    common_env_file=gang_common_env_file,
                ),
            }
        )
        master_port_cursor += 1

    def _render_start_instance_lines(
        inst: Mapping[str, Any], *, pid_var: str, pgid_var: str, indent: str
    ) -> list[str]:
        i_start = int(inst["start_rank"])
        i_nodes = int(inst["nodes"])
        i_gpus = int(inst["gpus"])
        i_port = int(inst["port"])
        ep_f = str(inst["ep_file"])
        prov_f = str(inst["prov_file"])
        log_f = str(inst["log_file"])
        out_lines = [
            f"{indent}mkdir -p {shlex.quote(out_dir + '/server')} {shlex.quote(endpoints_dir)}",
            f"{indent}"
            + _render_provenance_probe_cmd(
                python_bin, prov_f, repo_dir=workdir, commit_sha=commit_sha
            ),
        ]
        if inst["write_main_prov"]:
            out_lines.append(
                f"{indent}"
                + _render_provenance_probe_cmd(
                    python_bin,
                    f"{out_dir}/provenance.json",
                    repo_dir=workdir,
                    commit_sha=commit_sha,
                )
            )
        out_lines.extend(
            [
                f"{indent}printf '%s:%s\\n' \"$SELF_HOST\" {i_port} > {shlex.quote(ep_f)}.tmp.$$",
                f"{indent}mv -f {shlex.quote(ep_f)}.tmp.$$ {shlex.quote(ep_f)}",
            ]
        )
        if i_nodes <= 1:
            out_lines.append(f'{indent}export INST_MASTER_ADDR="127.0.0.1" INST_HOSTS="" SELF_HOST')
        else:
            out_lines.extend(
                [
                    f"{indent}_rem_slots={i_gpus}",
                    f'{indent}INST_HOSTS=""',
                    f"{indent}for (( _ni=0; _ni<{i_nodes}; _ni++ )); do",
                    f"{indent}  _ridx=$(( {i_start} + _ni ))",
                    f'{indent}  _h="${{GANG_HOSTS[$_ridx]:-$SELF_HOST}}"',
                    f"{indent}  _slots=$(( _rem_slots < {int(gpn)} ? _rem_slots : {int(gpn)} ))",
                    f"{indent}  if (( _slots <= 0 )); then _slots=1; fi",
                    f"{indent}  _rem_slots=$(( _rem_slots - _slots ))",
                    f'{indent}  INST_HOSTS="${{INST_HOSTS:+${{INST_HOSTS}},}}${{_h}}:${{_slots}}"',
                    f"{indent}done",
                    f'{indent}export INST_MASTER_ADDR="$SELF_HOST" INST_HOSTS SELF_HOST',
                ]
            )
        out_lines.extend(
            [
                f"{indent}_launch_bg_cmd {shlex.quote(str(inst['subshell_cmd']))} {shlex.quote(log_f)}",
                f'{indent}{pid_var}="$_BG_PID"',
                f'{indent}{pgid_var}="$_BG_PGID"',
            ]
        )
        return out_lines

    disagg_render_spec = {
        "ctx_files": ctx_endpoint_files,
        "gen_files": gen_endpoint_files,
        "ctx_router_config": ctx_router_cfg,
        "gen_router_config": gen_router_cfg,
        "gen_strip_message_history": gen_strip_msg,
        "gen_tokids_ctxbytes": gen_tokids_ctxbytes,
        "conversation_affinity_header_for_subagents": subagent_header,
        "server_keep_alive_timeout": keep_alive_timeout,
        "internal_request_auth_key": auth_key,
    }
    all_ep_quoted = " ".join(shlex.quote(p) for p in (*ctx_endpoint_files, *gen_endpoint_files))
    proxy_base_url = "http://${PROXY_HOST}:${PROXY_PORT}"
    proxy_log = f"{out_dir}/disagg_proxy.log"

    disagg_driver_spec = {
        "mode": "disagg",
        "job_id": safe_id,
        "token": eff_token,
        "execution_mode": "gang",
        "nodes": total_nodes,
        "total_gpus": resolved_total_gpus,
        "spool_dir": spool_dir,
        "run_dir": run_dir,
        "out_dir": out_dir,
        "service_status_dir": service_status_dir,
        "ctx_endpoint_files": ctx_endpoint_files,
        "gen_endpoint_files": gen_endpoint_files,
        "disagg_config_path": disagg_cfg_path,
        "disagg_config_copy_path": f"{out_dir}/disagg_server_config.yaml",
        "proxy_log": proxy_log,
        "proxy_port": proxy_port,
        "proxy_env": proxy_role_env,
        "ctx_router_config": ctx_router_cfg,
        "gen_router_config": gen_router_cfg,
        "gen_strip_message_history": gen_strip_msg,
        "gen_tokids_ctxbytes": gen_tokids_ctxbytes,
        "conversation_affinity_header_for_subagents": subagent_header,
        "server_keep_alive_timeout": keep_alive_timeout,
        "internal_request_auth_key": auth_key,
        "server_start_timeout": server_start_timeout,
        "request_timeout": request_timeout,
        "ready_timeout_s": int(ready_timeout_s),
        "gang_done_file": gang_done_file,
        "bench_commands": _default_bench_cmds("__BASE_URL__"),
    }
    staged_files["config/harness_driver_spec.json"] = (
        json.dumps(disagg_driver_spec, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")

    specs_by_node: dict[int, list[dict[str, Any]]] = {}
    for inst in instance_specs:
        specs_by_node.setdefault(int(inst["start_rank"]), []).append(inst)

    rank0_specs = specs_by_node.get(0, [])
    rank0_inst = rank0_specs[0]
    rank0_extra_specs = rank0_specs[1:]
    peer_nodes_ordered = sorted(r for r in specs_by_node if r > 0)

    def _render_extra_instance_lines(inst: Mapping[str, Any], *, indent: str) -> list[str]:
        return [
            *_render_start_instance_lines(
                inst, pid_var="_EXTRA_PID", pgid_var="_EXTRA_PGID", indent=indent
            ),
            f'{indent}EXTRA_SVC_PIDS+=("$_EXTRA_PID")',
            f'{indent}EXTRA_SVC_PGIDS+=("$_EXTRA_PGID")',
        ]

    if use_harness_driver is True:
        disagg_rank0_driver_lines = _render_harness_driver_dispatch_lines(
            python_bin=python_bin,
            driver_path=harness_driver_path,
            spec_path=harness_spec_path,
            mode="disagg",
            host_var="PROXY_HOST",
            port_var="PROXY_PORT",
            server_pid_var="CTX0_PID",
            indent="    ",
            require_driver=True,
        )
        disagg_rank0_fallback_lines: list[str] = []
    else:
        disagg_rank0_driver_lines = (
            _render_harness_driver_dispatch_lines(
                python_bin=python_bin,
                driver_path=harness_driver_path,
                spec_path=harness_spec_path,
                mode="disagg",
                host_var="PROXY_HOST",
                port_var="PROXY_PORT",
                server_pid_var="CTX0_PID",
                indent="    ",
            )
            if use_harness_driver is None
            else []
        )
        disagg_rank0_fallback_lines = [
            f"    EP_WAIT_TIMEOUT={max(1, int(ready_timeout_s))}",
            "    EP_START_TS=$(date +%s)",
            f"    REQUIRED_ENDPOINTS=({all_ep_quoted})",
            "    while true; do",
            "      _check_service_failures",
            "      _all_ready=1",
            '      for _ep in "${REQUIRED_ENDPOINTS[@]}"; do',
            '        if [[ ! -s "$_ep" ]]; then _all_ready=0; break; fi',
            "      done",
            '      if [[ "$_all_ready" -eq 1 ]]; then break; fi',
            "      if (( $(date +%s) - EP_START_TS >= EP_WAIT_TIMEOUT )); then",
            '        echo "gang: timed out waiting for disagg worker endpoints" >&2',
            "        exit 124",
            "      fi",
            "      sleep 2",
            "    done",
            "    _check_service_failures",
            (
                f"    {shlex.quote(python_bin)} -c {shlex.quote(_DISAGG_CONFIG_RENDER_PY)} "
                f"{shlex.quote(disagg_cfg_path)} {shlex.quote(out_dir + '/disagg_server_config.yaml')} "
                '"$PROXY_HOST" "$PROXY_PORT" '
                f"{shlex.quote(json.dumps(disagg_render_spec, sort_keys=True))}"
            ),
            "    if command -v setsid >/dev/null 2>&1; then",
            (
                f"      setsid trtllm-serve disaggregated -c {shlex.quote(disagg_cfg_path)} "
                f"--server_start_timeout {server_start_timeout} "
                f"--request_timeout {request_timeout} "
                f">{shlex.quote(proxy_log)} 2>&1 &"
            ),
            "      PROXY_PID=$!",
            "      PROXY_PGID=$PROXY_PID",
            "    else",
            "      set -m",
            (
                f"      trtllm-serve disaggregated -c {shlex.quote(disagg_cfg_path)} "
                f"--server_start_timeout {server_start_timeout} "
                f"--request_timeout {request_timeout} "
                f">{shlex.quote(proxy_log)} 2>&1 &"
            ),
            "      PROXY_PID=$!",
            "      PROXY_PGID=$PROXY_PID",
            "      set +m",
            "    fi",
            f'    HEALTH_URL="{proxy_base_url}/health"',
            *(
                f"    {line}"
                for line in _render_health_wait_lines(
                    "HEALTH_URL",
                    python_bin=python_bin,
                    ready_timeout_s=ready_timeout_s,
                    pid_var="PROXY_PID",
                    log_hint=proxy_log,
                    check_service_failures=True,
                )
            ),
            "    export AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true",
            *(f"    {cmd}" for cmd in _default_bench_cmds(proxy_base_url)),
            "    BENCH_OK=1",
            "    write_done_receipt 0",
        ]

    role_env_branch_lines: list[str] = (
        []
        if has_subnode_packing
        else [
            f"if (( NODE_RANK < {int(ctx_total_nodes)} )); then",
            *(f"  {line}" for line in ctx_role_env_lines),
            "  unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS || true",
            "else",
            *(f"  {line}" for line in gen_role_env_lines),
            *(
                ["  unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS || true"]
                if unset_forced_al
                else []
            ),
            "fi",
        ]
    )

    lines = [
        *_build_common_preamble(
            num_nodes=total_nodes, dep="disagg", resolved_gpus=resolved_total_gpus
        ),
        *disagg_base_env_lines,
        *setup_lines,
        *_render_gang_common_env_dump_lines(
            gang_common_env_file, extra_keys=disagg_base_env.keys()
        ),
        *role_env_branch_lines,
        *python_path_lines,
        *render_triton_local_cache_lines(triton_job_tag, rank_expr="$NODE_RANK"),
        *render_unified_autotuner_cache_lines(rank_expr="$NODE_RANK"),
        *_build_py_rsh_and_barrier(total_nodes),
        *_render_service_status_check_lines(service_status_dir),
        'case "$NODE_RANK" in',
        "  0)",
        *_render_start_instance_lines(
            rank0_inst, pid_var="CTX0_PID", pgid_var="CTX0_PGID", indent="    "
        ),
        *(
            line
            for extra_inst in rank0_extra_specs
            for line in _render_extra_instance_lines(extra_inst, indent="    ")
        ),
        *(f"    {line}" for line in proxy_role_env_lines),
        *(
            ["    unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS || true"]
            if unset_forced_al
            else []
        ),
        '    PROXY_HOST="$SELF_HOST"',
        "    export PROXY_HOST",
        f"    PROXY_PORT={proxy_port}",
        *disagg_rank0_driver_lines,
        *disagg_rank0_fallback_lines,
        "    ;;",
    ]

    for peer_rank in peer_nodes_ordered:
        peer_list = specs_by_node[peer_rank]
        primary_peer = peer_list[0]
        extra_peers = peer_list[1:]
        lines.extend(
            [
                f"  {peer_rank})",
                *_render_start_instance_lines(
                    primary_peer, pid_var="SERVER_PID", pgid_var="SERVER_PGID", indent="    "
                ),
                *(
                    line
                    for extra_inst in extra_peers
                    for line in _render_extra_instance_lines(extra_inst, indent="    ")
                ),
                '    while [[ ! -f "$GANG_DONE_FILE" ]]; do',
                '      if ! kill -0 "$SERVER_PID" 2>/dev/null; then',
                "        set +e",
                '        wait "$SERVER_PID"',
                "        _peer_rc=$?",
                "        set -e",
                '        SERVER_PID=""',
                '        SERVER_PGID=""',
                "        for _ in $(seq 1 15); do",
                '          [[ -f "$GANG_DONE_FILE" ]] && break',
                "          sleep 1",
                "        done",
                '        if [[ -f "$GANG_DONE_FILE" ]]; then exit 0; fi',
                '        exit "${_peer_rc:-1}"',
                "      fi",
                "      sleep 1",
                "    done",
                "    ;;",
            ]
        )

    lines.extend(
        [
            "  *)",
            '    while [[ ! -f "$GANG_DONE_FILE" ]]; do',
            '      if [[ -n "${_PERFOPT_PY_RSH_PID:-}" ]] && ! kill -0 "$_PERFOPT_PY_RSH_PID" 2>/dev/null; then',
            '        echo "gang: py_rsh daemon exited prematurely on node rank $NODE_RANK" >&2',
            "        exit 1",
            "      fi",
            "      sleep 1",
            "    done",
            "    ;;",
            "esac",
        ]
    )

    script_text = "\n".join(lines) + "\n"
    return GangTopologyPlan(
        deployment="disagg",
        topology_label=topology_label,
        nodes=total_nodes,
        gpus_per_node=gpn,
        total_gpus=resolved_total_gpus,
        script=script_text,
        py_rsh_port=resolved_port,
        py_rsh_token=resolved_rsh_token,
        py_rsh_token_file=py_rsh_token_file,
        ctx_instances=num_ctx,
        gen_instances=num_gen,
        ctx_nodes_per_instance=ctx_nodes_tuple,
        gen_nodes_per_instance=gen_nodes_tuple,
        ctx_gpus_per_instance=ctx_gpus_tuple,
        gen_gpus_per_instance=gen_gpus_tuple,
        proxy_port=proxy_port,
        server_port=proxy_port,
        service_status_dir=service_status_dir,
        service_instance_names=tuple(service_instance_names),
        worlds=tuple(worlds_list),
        staged_files=staged_files,
    )


class _BaseRemoteSpoolExecutor:
    """Shared workflow execution contract for remote Slurm and mounted shared-FS executors."""

    config: RemoteSpoolConfig
    poll_interval_s: float
    job_timeout_s: float
    active_container_image: str
    active_src_remote_dir: str
    _submitted_jobs: dict[str, RemoteJobHandle]
    lease_spec: LeaseSpec | None = None
    broker_backend: BrokerLeaseBackend | None = None
    slurm_runner: LeaseCommandRunner | None = None

    @property
    def remote_root(self) -> str:
        """Normalized remote root directory."""
        return self.config.remote_root.rstrip("/")

    @property
    def default_spool_dir(self) -> str:
        """Default remote spool directory."""
        if self.config.spool_dir.strip():
            return self.config.spool_dir.strip().rstrip("/")
        return f"{self.remote_root}/spools"

    def free_gpus(self) -> int:
        """Report elastic pool GPU capacity for ``PerfOptimizeV2Workflow`` scheduling."""
        per_node = max(1, int(self.config.gpus_per_node))
        node_cap = max(1, int(self.config.max_nodes))
        return per_node * node_cap

    def _assert_not_protected(self, target_path: str) -> None:
        overlap = _paths_overlap_protected(target_path, self.config.protected_paths())
        if overlap is not None:
            raise ValueError(
                f"refusing to modify protected compute-node path {target_path!r} "
                f"(overlaps {overlap!r})"
            )

    def _resolve_container_path(self, remote_path: str) -> str:
        return remote_path

    def _resolve_container_repo_workdir(self, src_remote_dir: str | None) -> str:
        del src_remote_dir
        return self.config.container_repo_path.strip() or DEFAULT_REMOTE_WORKDIR

    def _render_preflight_script(
        self,
        manifest_entries: Sequence[tuple[str, int | None]],
        expected_shards: int,
        *,
        in_container: bool = False,
    ) -> str:
        root = self._resolve_container_path(self.remote_root) if in_container else self.remote_root
        raw_models = self.config.models_dir_remote.strip()
        models_dir = (
            self._resolve_container_path(raw_models)
            if (in_container and raw_models)
            else raw_models
        )
        image = self.config.container_image.strip()
        lines = [
            "set -euo pipefail",
            (
                f"mkdir -p {shlex.quote(root + '/stage')} {shlex.quote(root + '/src')} "
                f"{shlex.quote(root + '/build')} {shlex.quote(root + '/cache/autotuner')} "
                f"{shlex.quote(root + '/cache/triton')} {shlex.quote(root + '/cache/deepgemm')} "
                f"{shlex.quote(root + '/cache/flashinfer')} {shlex.quote(root + '/cache/pycache')} "
                f"{shlex.quote(root + '/spools/jobs')} {shlex.quote(root + '/spools/running')} "
                f"{shlex.quote(root + '/spools/done')} {shlex.quote(root + '/spools/logs')} "
                f"{shlex.quote(root + '/runs')}"
            ),
            'echo "HOSTNAME=$(hostname)"',
            (
                "gpu_out=$(nvidia-smi --query-gpu=index,name,memory.total,pci.bus_id "
                "--format=csv,noheader)"
            ),
            'gpu_count=0; while IFS= read -r gline; do [ -z "$gline" ] && continue; '
            'gpu_count=$((gpu_count + 1)); echo "GPU_LINE=$gline"; done <<< "$gpu_out"',
            'echo "GPU_COUNT=$gpu_count"',
            f'echo "MODEL_SHARDS_EXPECTED={int(expected_shards)}"',
        ]
        if manifest_entries and models_dir:
            lines.append("present=0")
            for rel_name, expected_size in manifest_entries:
                shard_path = f"{models_dir.rstrip('/')}/{rel_name}"
                if expected_size is not None:
                    lines.append(
                        f"if [ -f {shlex.quote(shard_path)} ] && "
                        f'[ "$(stat -L -c %s {shlex.quote(shard_path)})" -eq {expected_size} ]; '
                        f"then present=$((present + 1)); "
                        f'else echo "MODEL_MISSING="{shlex.quote(rel_name)}; fi'
                    )
                else:
                    lines.append(
                        f"if [ -f {shlex.quote(shard_path)} ]; then present=$((present + 1)); "
                        f'else echo "MODEL_MISSING="{shlex.quote(rel_name)}; fi'
                    )
            lines.append('echo "MODEL_SHARDS_PRESENT=$present"')
        elif models_dir:
            lines.append(
                f"if [ -d {shlex.quote(models_dir)} ]; then "
                f"present=$(find -L {shlex.quote(models_dir)} -mindepth 1 "
                f"-not -path '*/.git/*' -not -path '*/.cache/*' -not -path '*/.huggingface/*' "
                f'-type f | wc -l | tr -d " "); '
                "else present=0; fi"
            )
            lines.append('echo "MODEL_SHARDS_PRESENT=$present"')
        else:
            lines.append('echo "MODEL_SHARDS_PRESENT=0"')
        if in_container:
            lines.append("echo CONTAINER_IMAGE_PRESENT=1")
        elif image:
            if is_enroot_registry_uri(image):
                lines.append("echo CONTAINER_IMAGE_PRESENT=1")
            else:
                lines.append(
                    f"if [ -s {shlex.quote(image)} ]; then echo CONTAINER_IMAGE_PRESENT=1; "
                    "else echo CONTAINER_IMAGE_PRESENT=0; fi"
                )
        else:
            lines.append("echo CONTAINER_IMAGE_PRESENT=0")
        return "\n".join(lines)

    def _task_slug(self, task: Any, prefix: str) -> str:
        raw_id = ""
        if isinstance(task, Mapping):
            raw_id = str(task.get("id") or task.get("task_id") or "")
        else:
            raw_id = str(getattr(task, "id", "") or getattr(task, "task_id", "") or "")
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", raw_id.strip()).strip("-.")
        tag = f"{prefix}-{cleaned or 'task'}-{uuid.uuid4().hex[:6]}"
        return _validate_job_id(tag[:120])

    def _collect_runner_files(
        self,
        runner_dir: Path,
        *,
        overlay_path: Path | None = None,
        extra_files: Mapping[str, bytes] | None = None,
    ) -> dict[str, bytes]:
        rdir = Path(runner_dir)
        if not rdir.is_dir():
            raise ValueError(f"runner_dir does not exist or is not a directory: {rdir}")
        bundle: dict[str, bytes] = {}
        for item in sorted(rdir.iterdir()):
            if item.is_file():
                bundle[f"runner/{item.name}"] = item.read_bytes()
        if overlay_path is not None:
            ov = Path(overlay_path)
            if not ov.is_file():
                raise ValueError(f"overlay_path does not exist: {ov}")
            bundle["overlay/candidate_overlay.yaml"] = ov.read_bytes()
        if extra_files:
            for rel, data in extra_files.items():
                bundle[rel] = data
        return bundle

    def _provenance_probe_command(
        self,
        remote_out_dir: str,
        *,
        commit_sha: str = "",
        repo_dir: str = "",
    ) -> str:
        resolved_repo_dir = (
            repo_dir.strip() or self.config.container_repo_path.strip() or DEFAULT_REMOTE_WORKDIR
        )
        probe_py = (
            "import importlib.util, json, os, sys; from pathlib import Path; "
            "out_path, repo_dir, exp_sha = sys.argv[1:4]; "
            "spec = importlib.util.find_spec('tensorrt_llm'); "
            "origin = os.path.realpath(spec.origin) if (spec and spec.origin) else ''; "
            "sha_file = Path(repo_dir) / '.staged_commit_sha'; "
            "staged = sha_file.read_text(encoding='utf-8').strip() if sha_file.is_file() else ''; "
            "origin_ok = bool(origin and origin.startswith(os.path.realpath(repo_dir))); "
            "sha_ok = (not exp_sha) or (not staged) or staged.startswith(exp_sha) or exp_sha.startswith(staged); "
            "payload = {'ok': bool(origin_ok and sha_ok), 'origin': origin, 'repo_dir': repo_dir, "
            "'expected_commit_sha': exp_sha, 'staged_commit_sha': staged}; "
            "Path(out_path).parent.mkdir(parents=True, exist_ok=True); "
            "Path(out_path).write_text(json.dumps(payload, indent=2, sort_keys=True) + '\\n', encoding='utf-8')"
        )
        return (
            f"{shlex.quote(self.config.python)} -c {shlex.quote(probe_py)} "
            f"{shlex.quote(remote_out_dir + '/provenance.json')} "
            f"{shlex.quote(resolved_repo_dir)} {shlex.quote(commit_sha)}"
        )

    def _stage_bundle_to_remote(
        self,
        files: Mapping[str, bytes],
        remote_dir: str,
        *,
        executable_names: frozenset[str] = frozenset(),
    ) -> None:
        raise NotImplementedError

    def stage_source_commit(
        self,
        local_repo: Path | str,
        commit_sha: str,
        *,
        nfs_stage_dir: Path | None = None,
    ) -> str:
        raise NotImplementedError

    def submit_job(
        self,
        job_id: str,
        command: str,
        *,
        gpus: int = 4,
        workdir: str = DEFAULT_REMOTE_WORKDIR,
        extra_env: Mapping[str, str] | None = None,
        src_remote_dir: str | None = None,
        spool: str | None = None,
        extra_mounts: Sequence[str] = (),
        wall_s: float | int | str | None = None,
    ) -> RemoteJobHandle:
        raise NotImplementedError

    orphan_running_grace_s: float = DEFAULT_ORPHAN_RUNNING_GRACE_S
    orphan_watcher_stale_s: float = DEFAULT_ORPHAN_WATCHER_STALE_S
    orphan_reap_min_strikes: int = DEFAULT_ORPHAN_REAP_MIN_STRIKES
    orphan_missing_grace_s: float = DEFAULT_ORPHAN_MISSING_GRACE_S
    orphan_missing_min_strikes: int = DEFAULT_ORPHAN_MISSING_MIN_STRIKES

    def _reap_orphaned_running_job_local(
        self,
        local_spool: Path,
        job_id: str,
        *,
        token: str | None = None,
        now: float | None = None,
        dry_run: bool = False,
    ) -> SpoolJobPollResult | None:
        return reap_orphaned_running_job(
            local_spool,
            job_id,
            token=token,
            orphan_running_grace_s=self.orphan_running_grace_s,
            watcher_stale_s=self.orphan_watcher_stale_s,
            now=now,
            dry_run=dry_run,
        )

    def poll_job(
        self,
        task: Any,
        job_id: str,
        spool: str = "",
    ) -> JobPollResult:
        raise NotImplementedError

    def fetch_artifacts(
        self,
        remote_dir: str,
        local_dir: Path,
        *,
        nfs_stage_dir: Path | None = None,
        timeout_s: int = 600,
        keep_archive: bool = False,
    ) -> Path:
        raise NotImplementedError

    def _wait_for_handle(
        self,
        task: Any,
        handle: RemoteJobHandle,
        *,
        timeout_s: float | None = None,
    ) -> JobPollResult:
        eff_timeout = self.job_timeout_s if timeout_s is None else max(0.01, float(timeout_s))
        deadline = time.monotonic() + eff_timeout
        while True:
            polled = self.poll_job(task, handle.job_id, handle.spool_dir)
            if polled.done:
                return polled
            if time.monotonic() >= deadline:
                return JobPollResult(
                    done=False,
                    rc=124,
                    detail=f"timed out after {eff_timeout:g}s waiting for remote job {handle.job_id!r}",
                )
            if self.poll_interval_s > 0:
                time.sleep(self.poll_interval_s)

    def _inspect_fetched_outputs(
        self,
        out_dir: Path,
        *,
        expected_commit: str = "",
    ) -> tuple[bool, list[str], str | None, dict[str, str]]:
        provenance_ok = False
        prov_candidates = sorted(out_dir.rglob("provenance.json"))
        if prov_candidates:
            try:
                prov = json.loads(prov_candidates[0].read_text(encoding="utf-8"))
                if isinstance(prov, Mapping):
                    ok_flag = bool(prov.get("ok", False))
                    staged_sha = str(prov.get("staged_commit_sha") or "").strip()
                    sha_ok = (
                        not expected_commit
                        or not staged_sha
                        or staged_sha.startswith(expected_commit)
                        or expected_commit.startswith(staged_sha)
                    )
                    provenance_ok = ok_flag and sha_ok
            except (OSError, ValueError):
                provenance_ok = False

        prioritized_results: list[tuple[int, str]] = []
        logits_result_path: str | None = None
        artifacts: dict[str, str] = {}
        for path in sorted(out_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = str(path.relative_to(out_dir))
            if rel.startswith(".stage/"):
                continue
            artifacts[rel] = str(path)
            name = path.name
            if name == "l1_logits_check.json" and logits_result_path is None:
                logits_result_path = str(path)
            elif name == "profile_export_aiperf.json":
                prioritized_results.append((0, str(path)))
            elif name.startswith("bench_result") and name.endswith(".json"):
                prioritized_results.append((1, str(path)))
            elif (
                name.startswith("profile_export")
                and name.endswith(".json")
                and "timeslice" not in name.lower()
            ):
                prioritized_results.append((2, str(path)))
            elif (
                name == "l2_accuracy_results.json"
                or (name.startswith("l2_accuracy_results") and name.endswith(".json"))
                or (
                    name.startswith("results_")
                    and name.endswith(".json")
                    and any(part in ("l2", "l2_accuracy_results.json") for part in path.parts)
                )
            ):
                prioritized_results.append((3, str(path)))
            elif name.endswith((".nsys-rep", ".sqlite", ".ncu-rep")):
                prioritized_results.append((4, str(path)))
        prioritized_results.sort(key=lambda item: (item[0], item[1]))
        raw_results = [p for _, p in prioritized_results]
        return provenance_ok, raw_results, logits_result_path, artifacts

    def _resolve_base_config_bytes(
        self,
        *,
        base_config_path: Path | str | None = None,
        sweep_points: Sequence[Mapping[str, Any]] | None = None,
    ) -> bytes:
        if base_config_path is not None:
            path = Path(base_config_path)
            if not path.is_file():
                raise ValueError(f"base_config_path does not exist: {path}")
            return path.read_bytes()
        if sweep_points:
            first = sweep_points[0]
            for key in ("base_config_path", "base_config", "seed_config"):
                if key in first and first[key] is not None:
                    serialized = _serialize_seed_config_yaml(first[key])
                    if serialized:
                        return serialized.encode("utf-8")
        if self.config.base_serving_config_yaml.strip():
            return self.config.base_serving_config_yaml.encode("utf-8")
        return b"{}\n"

    def _probe_lease_remaining_s(self, spool: str | None = None) -> float | None:
        del spool
        return None

    def _resolve_lease_remaining_s(self, task: Any, spool: str | None = None) -> float | None:
        raw: Any = None
        if isinstance(task, Mapping):
            raw = task.get("lease_remaining_s")
            if raw is None and isinstance(task.get("resources"), Mapping):
                raw = task["resources"].get("lease_remaining_s")
        elif task is not None:
            raw = getattr(task, "lease_remaining_s", None)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return float(raw)
        return self._probe_lease_remaining_s(spool)

    def _resolve_effective_wall_s(
        self,
        task: Any,
        wall_s: int | float | str | None,
        *,
        num_points: int = 1,
        apply_bench_duration_floor: bool = True,
        est_minutes_scale: float = 1.0,
        deployment: str = "",
        max_concurrency: int | None = None,
    ) -> tuple[int | str, int | None, int | None, str]:
        lease_rem = self._resolve_lease_remaining_s(task)
        has_explicit_wall = wall_s is not None
        if not has_explicit_wall:
            if isinstance(task, Mapping):
                res_block = task.get("resources")
                if isinstance(res_block, Mapping) and res_block.get("wall_s") is not None:
                    has_explicit_wall = True
                elif task.get("wall_s") is not None:
                    has_explicit_wall = True
            elif task is not None and getattr(task, "wall_s", None) is not None:
                has_explicit_wall = True

        preferred_wall_s: int | None = None
        min_safe_wall_s: int | None = None
        wall_advisory = ""
        if has_explicit_wall:
            resolved_wall_s: int | str = _resolve_job_wall_s(
                task,
                wall_s,
                config=self.config,
                num_points=num_points,
                lease_remaining_s=lease_rem,
                apply_bench_duration_floor=apply_bench_duration_floor,
                est_minutes_scale=est_minutes_scale,
                deployment=deployment,
                max_concurrency=max_concurrency,
            )
            wall_seconds = _parse_duration_seconds(resolved_wall_s)
            preferred_wall_s = wall_seconds
            if wall_seconds is not None and lease_rem is not None and wall_seconds > lease_rem:
                budget = assess_wall_time_budget(
                    wall_seconds,
                    lease_rem,
                    num_points=num_points,
                )
                wall_advisory = str(budget["warning"])
                if wall_advisory:
                    logger.warning("%s", wall_advisory)
        else:
            chosen_wall_s, preferred_wall_s, min_safe_wall_s, wall_advisory = (
                _resolve_job_wall_bounds(
                    task,
                    duration_s=None,
                    num_points=num_points,
                    remaining_s=lease_rem,
                    max_lease_wall_s=_extract_max_lease_wall_s(task, self.config),
                    config=self.config,
                    apply_bench_duration_floor=apply_bench_duration_floor,
                    est_minutes_scale=est_minutes_scale,
                    deployment=deployment,
                    max_concurrency=max_concurrency,
                )
            )
            resolved_wall_s = chosen_wall_s
            if wall_advisory:
                logger.warning("%s", wall_advisory)
        return resolved_wall_s, preferred_wall_s, min_safe_wall_s, wall_advisory

    def _resolve_deployment_and_gpus(
        self,
        task: Any,
        *,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        gpus: int | None = None,
        sweep_points: Sequence[Mapping[str, Any]] | None = None,
        base_config_yaml: str = "",
    ) -> tuple[str, Mapping[str, Any] | None, int]:
        eff_disagg: Mapping[str, Any] | None = (
            disagg_spec if isinstance(disagg_spec, Mapping) else None
        )
        if eff_disagg is None and sweep_points:
            first_pt = sweep_points[0]
            if isinstance(first_pt, Mapping) and isinstance(first_pt.get("disagg_spec"), Mapping):
                eff_disagg = first_pt["disagg_spec"]
        if eff_disagg is None:
            task_disagg = _extract_attr_or_key(task, "disagg_spec")
            if isinstance(task_disagg, Mapping):
                eff_disagg = task_disagg

        eff_deployment = str(deployment or "").strip().lower()
        if not eff_deployment and sweep_points:
            first_pt = sweep_points[0]
            if isinstance(first_pt, Mapping):
                eff_deployment = str(first_pt.get("deployment") or "").strip().lower()
        if not eff_deployment:
            eff_deployment = str(_extract_attr_or_key(task, "deployment") or "").strip().lower()
        if eff_disagg is not None:
            eff_deployment = "disagg"

        if gpus is not None and not isinstance(gpus, bool):
            req_gpus = int(gpus)
        else:
            req_gpus = _infer_required_gpus(
                task,
                sweep_points=sweep_points,
                base_config_yaml=base_config_yaml,
                disagg_spec=eff_disagg,
                default_gpus=self.config.gpus_per_node,
                gpus_per_node=self.config.gpus_per_node,
            )
        return eff_deployment, eff_disagg, req_gpus

    def _should_use_multistep(
        self,
        req_gpus: int,
        *,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
    ) -> bool:
        return (
            int(req_gpus) > int(self.config.gpus_per_node)
            or str(deployment or "").strip().lower() == "disagg"
            or disagg_spec is not None
        )

    def _resolve_multi_node_mode(self) -> MultiNodeMode:
        if self.lease_spec is not None and self.lease_spec.multi_node_mode != "auto":
            return self.lease_spec.multi_node_mode
        return self.config.multi_node_mode

    def _has_gang_pool_runtime(self, spool_dir: str | None = None) -> bool:
        if not isinstance(self, MountedSharedSpoolExecutor):
            return False
        if self.config.storage_mode != "shared_fs":
            return False
        eff_spool = (
            spool_dir.strip() if spool_dir and spool_dir.strip() else self.default_spool_dir
        ).rstrip("/")
        if not eff_spool:
            return False
        try:
            local_spool = self._to_local(eff_spool)
        except (OSError, ValueError):
            return False
        return (local_spool / COMPUTE_RUNTIME_DIRNAME / "py_rsh.py").is_file()

    def _estimate_required_nodes(
        self,
        req_gpus: int,
        *,
        disagg_spec: Mapping[str, Any] | None = None,
    ) -> int:
        gpn = max(1, int(self.config.gpus_per_node))
        if isinstance(disagg_spec, Mapping):
            disagg_gpn = _positive_int(disagg_spec.get("gpus_per_node")) or gpn
            _, ctx_gpus, _, _ = _parse_disagg_role_instances(
                disagg_spec, role="ctx", gpus_per_node=disagg_gpn
            )
            _, gen_gpus, _, _ = _parse_disagg_role_instances(
                disagg_spec, role="gen", gpus_per_node=disagg_gpn
            )
            world_entries = [
                *((f"ctx_{idx}", "ctx", int(gpus)) for idx, gpus in enumerate(ctx_gpus)),
                *((f"gen_{idx}", "gen", int(gpus)) for idx, gpus in enumerate(gen_gpus)),
            ]
            total_nodes, _ = plan_world_layout(world_entries, gpus_per_node=disagg_gpn)
            return max(1, total_nodes)
        return max(1, math.ceil(max(1, int(req_gpus)) / gpn))

    def _resolve_multi_node_route(
        self,
        req_gpus: int,
        *,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
    ) -> Literal["spool", "gang", "multistep"]:
        if not self._should_use_multistep(req_gpus, deployment=deployment, disagg_spec=disagg_spec):
            return "spool"
        mode = self._resolve_multi_node_mode()
        if mode == "multistep":
            return "multistep"
        if mode == "gang":
            if not isinstance(self, MountedSharedSpoolExecutor) or (
                self.config.storage_mode != "shared_fs"
            ):
                raise ValueError(
                    "multi_node_mode='gang' requires MountedSharedSpoolExecutor with "
                    "storage_mode='shared_fs'"
                )
            return "gang"
        # mode == "auto": prefer Gang pool when shared_fs + staged gang runtime + within max_nodes.
        req_nodes = self._estimate_required_nodes(req_gpus, disagg_spec=disagg_spec)
        eff_max_nodes = max(
            1,
            int(self.config.max_nodes),
            int(getattr(self.lease_spec, "nodes", 1) or 1),
        )
        if req_nodes <= eff_max_nodes and self._has_gang_pool_runtime():
            return "gang"
        return "multistep"

    @staticmethod
    def _extract_locked_invariants(task: Any) -> dict[str, Any]:
        scenario = _extract_attr_or_key(task, "scenario")
        if scenario is None:
            return {}
        invariants = _extract_attr_or_key(scenario, "invariants")
        if isinstance(invariants, Mapping):
            return {str(k): v for k, v in invariants.items()}
        return {}

    def _submit_gang_remote_job(
        self,
        task: Any,
        *,
        phase: str,
        job_prefix: str,
        bench_commands: Sequence[str],
        runner_dir: Path,
        out_dir: Path,
        deployment: str = "agg",
        disagg_spec: Mapping[str, Any] | None = None,
        total_gpus: int | None = None,
        overlay_path: Path | None = None,
        base_config_path: Path | str | None = None,
        base_config_bytes: bytes | None = None,
        extra_files: Mapping[str, bytes] | None = None,
        extra_env: Mapping[str, str] | None = None,
        commit_sha: str = "",
        src_remote_dir: str | None = None,
        wall_s: int | float | str | None = None,
        ready_timeout_s: int = DEFAULT_SERVER_READY_TIMEOUT_S,
        concurrency: int | None = None,
        max_concurrency: int | None = None,
        run_l1_logits: bool = False,
        num_points: int = 1,
        apply_bench_duration_floor: bool = True,
        est_minutes_scale: float = 1.0,
        unset_forced_al: bool = False,
        profile_mode: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(self, MountedSharedSpoolExecutor):
            raise ValueError(
                "gang execution requires MountedSharedSpoolExecutor with mounted shared_fs spool"
            )
        safe_id = self._task_slug(task, job_prefix)
        local_out = Path(out_dir)
        local_out.mkdir(parents=True, exist_ok=True)
        remote_run_dir = f"{self.remote_root}/runs/{safe_id}"
        remote_out_dir = f"{remote_run_dir}/out"
        spool_dir = self.default_spool_dir

        resolved_base_bytes = (
            base_config_bytes
            if base_config_bytes is not None
            else self._resolve_base_config_bytes(base_config_path=base_config_path)
        )
        _write_bytes_atomic_local(local_out / "base_serving_config.yaml", resolved_base_bytes)

        effective_src_remote_dir = (
            src_remote_dir.strip()
            if src_remote_dir and src_remote_dir.strip()
            else (
                self.active_src_remote_dir
                or _derive_src_remote_dir(self.config.mounts, self.config.container_repo_path)
                or (f"{self.remote_root}/src/{commit_sha[:10]}" if commit_sha.strip() else None)
            )
        )
        repo_workdir = self._resolve_container_repo_workdir(effective_src_remote_dir)
        container_run_dir = self._resolve_container_path(remote_run_dir)
        container_out_dir = self._resolve_container_path(remote_out_dir)
        container_spool_dir = self._resolve_container_path(spool_dir)

        locked_invariants = self._extract_locked_invariants(task)
        overlay_obj: CandidateOverlay | None = None
        if overlay_path is not None:
            ov_path = Path(overlay_path)
            if not ov_path.is_file():
                raise ValueError(f"overlay_path does not exist: {ov_path}")
            overlay_obj = load_and_validate_overlay(ov_path, locked_invariants=locked_invariants)

        merged_env = self.config.effective_env(extra_env)
        token = uuid.uuid4().hex
        resolved_wall_s, preferred_wall_s, min_safe_wall_s, wall_advisory = (
            self._resolve_effective_wall_s(
                task,
                wall_s,
                num_points=num_points,
                apply_bench_duration_floor=apply_bench_duration_floor,
                est_minutes_scale=est_minutes_scale,
                deployment=deployment,
                max_concurrency=max_concurrency if max_concurrency is not None else concurrency,
            )
        )

        stage_unpack_lines = self._compute_stage_unpack_lines_for(
            effective_src_remote_dir,
            commit_sha=commit_sha,
        )
        plan = build_gang_job_script(
            job_id=safe_id,
            container_workdir=repo_workdir,
            container_run_dir=container_run_dir,
            container_out_dir=container_out_dir,
            container_spool_dir=container_spool_dir,
            checkpoint_path=self.config.checkpoint_mount,
            deployment=deployment,
            total_gpus=total_gpus,
            gpus_per_node=self.config.gpus_per_node,
            base_config_yaml=resolved_base_bytes.decode("utf-8", errors="replace"),
            overlay_mapping=overlay_obj,
            locked_invariants=locked_invariants,
            disagg_spec=disagg_spec,
            bench_commands=bench_commands,
            concurrency=concurrency,
            run_l1_logits=run_l1_logits,
            ready_timeout_s=ready_timeout_s,
            env=merged_env,
            python_bin=self.config.python,
            commit_sha=commit_sha,
            token=token,
            wall_s=resolved_wall_s,
            tree=repo_workdir,
            unset_forced_al=unset_forced_al,
            profile_mode=profile_mode,
            setup=self.config.setup,
            stage_unpack_lines=stage_unpack_lines,
        )

        merged_extra_files: dict[str, bytes] = dict(extra_files or {})
        merged_extra_files["config/base_serving_config.yaml"] = resolved_base_bytes
        for rel_name, payload in plan.staged_files.items():
            merged_extra_files[rel_name] = payload
        merged_extra_files["gang_plan.json"] = (
            json.dumps(plan.to_dict(), indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")

        bundle = self._collect_runner_files(
            runner_dir,
            overlay_path=overlay_path,
            extra_files=merged_extra_files,
        )
        self._stage_bundle_to_remote(bundle, remote_run_dir)
        local_run = self._to_local(remote_run_dir)
        write_token_file(local_run / "py_rsh.token", plan.py_rsh_token)

        local_spool = self._to_local(spool_dir)
        for subdir in ("pending", "running", "done", "logs", "cancel", "gangs"):
            (local_spool / subdir).mkdir(parents=True, exist_ok=True)
        compute_dir = local_spool / COMPUTE_RUNTIME_DIRNAME
        if (
            not (compute_dir / "py_rsh.py").is_file()
            or not (compute_dir / "harness_driver.py").is_file()
        ):
            stage_compute_runtime(local_spool)
        (local_spool / "done" / f"{safe_id}.rc").unlink(missing_ok=True)
        (local_spool / "done" / f"{safe_id}.json").unlink(missing_ok=True)
        (local_spool / "cancel" / safe_id).unlink(missing_ok=True)
        local_svc_status = local_run / "service_status"
        if local_svc_status.is_dir():
            for stale_rc in local_svc_status.glob("*.rc"):
                stale_rc.unlink(missing_ok=True)

        local_pending = local_spool / "pending" / f"{safe_id}.sh"
        _write_bytes_atomic_local(local_pending, plan.script.encode("utf-8"), mode=0o755)
        remote_pending = f"{spool_dir}/pending/{safe_id}.sh"

        handle = RemoteJobHandle(
            job_id=safe_id,
            lease_job_id=self.config.lease_job_id,
            gpus=plan.total_gpus,
            workdir=repo_workdir,
            script_path=remote_pending,
            log_path=f"{spool_dir}/logs/{safe_id}.log",
            rc_path=f"{spool_dir}/done/{safe_id}.rc",
            spool_dir=spool_dir,
            launch_command=("mounted-spool-gang", f"nodes={plan.nodes}", remote_pending),
        )
        self._submitted_jobs[safe_id] = handle
        self._job_tokens[safe_id] = token

        meta: dict[str, Any] = {
            "phase": phase,
            "job_id": safe_id,
            "spool": spool_dir,
            "spool_dir": spool_dir,
            "out_dir": str(local_out),
            "remote_out_dir": remote_out_dir,
            "remote_run_dir": remote_run_dir,
            "log_path": handle.log_path,
            "rc_path": handle.rc_path,
            "script_path": remote_pending,
            "wall_s": resolved_wall_s,
            "preferred_wall_s": preferred_wall_s,
            "min_safe_wall_s": min_safe_wall_s,
            "wall_time_advisory": wall_advisory,
            "commit_sha": commit_sha,
            "lease_job_id": self.config.lease_job_id,
            "execution_mode": "gang",
            "deployment": plan.deployment,
            "topology": plan.topology_label,
            "nodes": plan.nodes,
            "gpus": plan.total_gpus,
            "total_gpus": plan.total_gpus,
            "py_rsh_port": plan.py_rsh_port,
            "workdir": repo_workdir,
            "submitted_at": handle.submitted_at,
            "token": token,
        }
        if effective_src_remote_dir:
            meta["src_remote_dir"] = effective_src_remote_dir
        return meta

    def _submit_multinode_or_gang_remote_job(
        self,
        route: Literal["gang", "multistep"],
        task: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if route == "gang":
            return self._submit_gang_remote_job(task, **kwargs)
        return self._submit_multistep_remote_job(task, **kwargs)

    def _resolve_multistep_lease_spec(
        self,
        task: Any,
        *,
        nodes: int,
        gpus_per_node: int,
        wall_s: int | float | str,
        job_name: str,
        mounts: Sequence[str],
        container_image: str,
        workdir: str,
    ) -> LeaseSpec:
        wall_secs = _parse_duration_seconds(wall_s) or DEFAULT_STANDARD_JOB_WALL_S
        spool_dir = self.default_spool_dir

        base: LeaseSpec | None = None
        if self.lease_spec is not None:
            base = self.lease_spec
        elif isinstance(task, Mapping) and isinstance(task.get("environment"), Mapping):
            env_block = task["environment"]
            if isinstance(env_block.get("lease"), Mapping):
                base = LeaseSpec.from_task_spec(task)
        elif task is not None and getattr(task, "environment", None) is not None:
            env_obj = getattr(task, "environment", None)
            if getattr(env_obj, "lease", None) is not None:
                base = LeaseSpec.from_task_spec(task)

        if base is not None:
            configured_wall_s = _parse_duration_seconds(base.wall_time)
            eff_wall_s = (
                max(configured_wall_s, wall_secs)
                if configured_wall_s is not None
                else max(
                    wall_secs + _FALLBACK_MULTISTEP_WALL_BUFFER_S,
                    _DEFAULT_FALLBACK_MULTISTEP_WALL_S,
                )
            )
            return replace(
                base,
                nodes=int(nodes),
                gpus_per_node=int(gpus_per_node),
                wall_time=_format_slurm_wall_time(eff_wall_s),
                job_name=job_name,
                spool=base.spool or spool_dir,
            )

        configured_wall_s = _extract_max_lease_wall_s(task, self.config)
        eff_wall_s = (
            max(configured_wall_s, wall_secs)
            if configured_wall_s is not None
            else max(
                wall_secs + _FALLBACK_MULTISTEP_WALL_BUFFER_S,
                _DEFAULT_FALLBACK_MULTISTEP_WALL_S,
            )
        )

        return LeaseSpec(
            spool=spool_dir,
            nodes=int(nodes),
            gpus_per_node=int(gpus_per_node),
            wall_time=_format_slurm_wall_time(eff_wall_s),
            container_image=container_image,
            mounts=tuple(mounts),
            container_workdir=workdir,
            job_name=job_name,
            use_gres=self.config.use_gres,
            segment=self.config.segment,
            use_segment=self.config.use_segment,
            helper_extra_args=self.config.helper_extra_args,
            storage_mode=self.config.storage_mode,
            step_args=self.config.step_args,
            helper_cmd=self.config.helper_cmd,
        )

    def _resolve_multistep_slurm_runner(self, spec: LeaseSpec) -> LeaseCommandRunner:
        if self.slurm_runner is not None:
            return self.slurm_runner
        cmd_runner = getattr(self, "command_runner", None)
        if callable(cmd_runner):
            return cmd_runner
        return make_slurm_runner(
            helper_cmd=spec.helper_cmd or self.config.helper_cmd or None,
            helper_extra_args=spec.helper_extra_args or self.config.helper_extra_args or None,
        )

    def _submit_multistep_remote_job(
        self,
        task: Any,
        *,
        phase: str,
        job_prefix: str,
        bench_commands: Sequence[str],
        runner_dir: Path,
        out_dir: Path,
        deployment: str = "agg",
        disagg_spec: Mapping[str, Any] | None = None,
        total_gpus: int | None = None,
        overlay_path: Path | None = None,
        base_config_path: Path | str | None = None,
        base_config_bytes: bytes | None = None,
        extra_files: Mapping[str, bytes] | None = None,
        extra_env: Mapping[str, str] | None = None,
        commit_sha: str = "",
        src_remote_dir: str | None = None,
        wall_s: int | float | str | None = None,
        ready_timeout_s: int = DEFAULT_SERVER_READY_TIMEOUT_S,
        concurrency: int | None = None,
        max_concurrency: int | None = None,
        run_l1_logits: bool = False,
        num_points: int = 1,
        apply_bench_duration_floor: bool = True,
        est_minutes_scale: float = 1.0,
        unset_forced_al: bool = False,
        profile_mode: bool = False,
    ) -> dict[str, Any]:
        safe_id = self._task_slug(task, job_prefix)
        local_out = Path(out_dir)
        local_out.mkdir(parents=True, exist_ok=True)
        remote_run_dir = f"{self.remote_root}/runs/{safe_id}"
        remote_out_dir = f"{remote_run_dir}/out"
        spool_dir = self.default_spool_dir

        resolved_base_bytes = (
            base_config_bytes
            if base_config_bytes is not None
            else self._resolve_base_config_bytes(base_config_path=base_config_path)
        )
        _write_bytes_atomic_local(local_out / "base_serving_config.yaml", resolved_base_bytes)

        effective_src_remote_dir = (
            src_remote_dir.strip()
            if src_remote_dir and src_remote_dir.strip()
            else (
                self.active_src_remote_dir
                or _derive_src_remote_dir(self.config.mounts, self.config.container_repo_path)
                or (f"{self.remote_root}/src/{commit_sha[:10]}" if commit_sha.strip() else None)
            )
        )
        repo_workdir = self._resolve_container_repo_workdir(effective_src_remote_dir)
        container_run_dir = self._resolve_container_path(remote_run_dir)
        container_out_dir = self._resolve_container_path(remote_out_dir)
        container_spool_dir = self._resolve_container_path(spool_dir)

        locked_invariants = self._extract_locked_invariants(task)
        overlay_mapping: CandidateOverlay | None = None
        if overlay_path is not None:
            ov_path = Path(overlay_path)
            if not ov_path.is_file():
                raise ValueError(f"overlay_path does not exist: {ov_path}")
            overlay_mapping = load_and_validate_overlay(
                ov_path, locked_invariants=locked_invariants
            )

        container_image = (
            self.active_container_image.strip()
            or self.config.container_image.strip()
            or (self.lease_spec.container_image.strip() if self.lease_spec is not None else "")
        )
        if not container_image:
            raise ValueError(
                "multi-step execution requires container_image in RemoteSpoolConfig or LeaseSpec"
            )

        stage_unpack_lines: list[str] = (
            self._compute_stage_unpack_lines_for(
                effective_src_remote_dir,
                commit_sha=commit_sha,
            )
            if isinstance(self, MountedSharedSpoolExecutor)
            else []
        )
        container_repo_path = self.config.container_repo_path.strip() or DEFAULT_REMOTE_WORKDIR
        mount_src_dir = effective_src_remote_dir
        extra_step_mounts: list[str] = []
        if (
            isinstance(self, MountedSharedSpoolExecutor)
            and effective_src_remote_dir
            and _norm_posix(repo_workdir) != _norm_posix(container_repo_path)
        ):
            # Keep the container repo mount pointed at the compiled baseline tree so
            # symlinks inside staged commits (e.g. tensorrt_llm/libs -> /workspace/TensorRT-LLM/...)
            # resolve cleanly instead of creating an ELOOP self-reference.
            baseline_src_dir = self.active_src_remote_dir.strip() or _derive_src_remote_dir(
                self.config.mounts, container_repo_path
            )
            mount_src_dir = baseline_src_dir or None
            if not _mounts_cover_writable_any_target(self.config.mounts, effective_src_remote_dir):
                if stage_unpack_lines:
                    parent_remote = posixpath.dirname(effective_src_remote_dir.rstrip("/"))
                    parent_container = posixpath.dirname(repo_workdir.rstrip("/"))
                    extra_step_mounts.append(f"{parent_remote}:{parent_container}")
                else:
                    extra_step_mounts.append(
                        f"{effective_src_remote_dir.rstrip('/')}:{repo_workdir.rstrip('/')}"
                    )

        step_mounts = self.config.resolved_mounts(
            src_remote_dir=mount_src_dir,
            extra_mounts=tuple(extra_step_mounts),
        )
        merged_env = self.config.effective_env(extra_env)
        token = uuid.uuid4().hex
        step_container_workdir = container_repo_path if stage_unpack_lines else repo_workdir

        plan = build_multinode_or_disagg_steps(
            job_id=safe_id,
            container_image=container_image,
            mounts=step_mounts,
            container_workdir=repo_workdir,
            container_run_dir=container_run_dir,
            container_out_dir=container_out_dir,
            container_spool_dir=container_spool_dir,
            checkpoint_path=self.config.checkpoint_mount,
            deployment=deployment,
            total_gpus=total_gpus,
            gpus_per_node=self.config.gpus_per_node,
            base_config_yaml=resolved_base_bytes.decode("utf-8", errors="replace"),
            overlay_mapping=overlay_mapping,
            locked_invariants=locked_invariants,
            disagg_spec=disagg_spec,
            bench_commands=bench_commands,
            concurrency=concurrency,
            run_l1_logits=run_l1_logits,
            ready_timeout_s=ready_timeout_s,
            env=merged_env,
            python_bin=self.config.python,
            commit_sha=commit_sha,
            token=token,
            unset_forced_al=unset_forced_al,
            profile_mode=profile_mode,
            setup=self.config.setup,
            stage_unpack_lines=stage_unpack_lines,
            step_container_workdir=step_container_workdir,
        )

        merged_extra_files: dict[str, bytes] = dict(extra_files or {})
        merged_extra_files["config/base_serving_config.yaml"] = resolved_base_bytes
        for rel_name, payload in plan.staged_files.items():
            merged_extra_files[rel_name] = payload
        steps_json_bytes = (
            json.dumps([step.to_dict() for step in plan.steps], indent=2) + "\n"
        ).encode("utf-8")
        merged_extra_files["steps.json"] = steps_json_bytes
        merged_extra_files["multistep_plan.json"] = (
            json.dumps(plan.to_dict(), indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")

        resolved_wall_s, preferred_wall_s, min_safe_wall_s, wall_advisory = (
            self._resolve_effective_wall_s(
                task,
                wall_s,
                num_points=num_points,
                apply_bench_duration_floor=apply_bench_duration_floor,
                est_minutes_scale=est_minutes_scale,
                deployment=deployment,
                max_concurrency=max_concurrency if max_concurrency is not None else concurrency,
            )
        )
        eff_lease_spec = self._resolve_multistep_lease_spec(
            task,
            nodes=plan.nodes,
            gpus_per_node=plan.gpus_per_node,
            wall_s=resolved_wall_s,
            job_name=safe_id,
            mounts=step_mounts,
            container_image=container_image,
            workdir=repo_workdir,
        )

        sbatch_text = ""
        if self.broker_backend is None:
            sbatch_text = render_multistep_sbatch(
                eff_lease_spec,
                plan.steps,
                job_name=safe_id,
                head_node_env=plan.head_node_env,
                service_status_dir=f"{remote_run_dir}/service_status",
                service_step_names=plan.service_step_names,
                done_rc_path=f"{spool_dir}/done/{safe_id}.rc",
                done_json_path=f"{spool_dir}/done/{safe_id}.json",
                done_token=token,
            )
            merged_extra_files["multistep.sbatch"] = sbatch_text.encode("utf-8")

        bundle = self._collect_runner_files(
            runner_dir,
            overlay_path=overlay_path,
            extra_files=merged_extra_files,
        )
        self._stage_bundle_to_remote(
            bundle,
            remote_run_dir,
            executable_names=frozenset({"multistep.sbatch"}),
        )

        to_local = getattr(self, "_to_local", None)
        if callable(to_local):
            local_spool = Path(to_local(spool_dir))
            for subdir in ("done", "logs", "lease-logs"):
                (local_spool / subdir).mkdir(parents=True, exist_ok=True)
            driver_dst = local_spool / COMPUTE_RUNTIME_DIRNAME / "harness_driver.py"
            if not driver_dst.is_file():
                driver_src = Path(__file__).resolve().parent / "harness_driver.py"
                if driver_src.is_file():
                    _write_bytes_atomic_local(driver_dst, driver_src.read_bytes(), mode=0o755)
            (local_spool / "done" / f"{safe_id}.rc").unlink(missing_ok=True)
            (local_spool / "done" / f"{safe_id}.json").unlink(missing_ok=True)
            local_svc_status = Path(to_local(f"{remote_run_dir}/service_status"))
            if local_svc_status.is_dir():
                for stale_rc in local_svc_status.glob("*.rc"):
                    stale_rc.unlink(missing_ok=True)

        if self.broker_backend is not None:
            local_steps_file = local_out / "steps.json"
            sub = self.broker_backend.submit_steps(
                eff_lease_spec,
                plan.steps,
                steps_file=local_steps_file,
                attempt_id=token[:8],
                job_name=safe_id,
            )
            slurm_job_id = sub.job_id
            script_path = f"{remote_run_dir}/steps.json"
            launch_cmd = sub.argv
        else:
            remote_sbatch_path = f"{remote_run_dir}/multistep.sbatch"
            _write_bytes_atomic_local(
                local_out / "multistep.sbatch",
                sbatch_text.encode("utf-8"),
                mode=0o755,
            )
            runner = self._resolve_multistep_slurm_runner(eff_lease_spec)
            res = runner(["sbatch", "--parsable", remote_sbatch_path])
            if res.returncode != 0:
                raise RuntimeError(
                    f"multi-step sbatch failed (rc={res.returncode}) for {remote_sbatch_path}: "
                    f"{res.stderr.strip() or res.stdout.strip()}"
                )
            slurm_job_id = _parse_sbatch_job_id(res.stdout)
            if not slurm_job_id:
                raise RuntimeError(f"multi-step sbatch returned no parsable job id: {res.stdout!r}")
            script_path = remote_sbatch_path
            launch_cmd = ("sbatch", "--parsable", remote_sbatch_path)

        handle = RemoteJobHandle(
            job_id=safe_id,
            lease_job_id=slurm_job_id,
            gpus=plan.total_gpus,
            workdir=repo_workdir,
            script_path=script_path,
            log_path=f"{spool_dir}/logs/{safe_id}.log",
            rc_path=f"{spool_dir}/done/{safe_id}.rc",
            spool_dir=spool_dir,
            launch_command=launch_cmd,
        )
        self._submitted_jobs[safe_id] = handle
        job_tokens = getattr(self, "_job_tokens", None)
        if isinstance(job_tokens, dict):
            job_tokens[safe_id] = token

        meta: dict[str, Any] = {
            "phase": phase,
            "job_id": safe_id,
            "spool": spool_dir,
            "spool_dir": spool_dir,
            "out_dir": str(local_out),
            "remote_out_dir": remote_out_dir,
            "remote_run_dir": remote_run_dir,
            "log_path": handle.log_path,
            "rc_path": handle.rc_path,
            "script_path": script_path,
            "wall_s": resolved_wall_s,
            "preferred_wall_s": preferred_wall_s,
            "min_safe_wall_s": min_safe_wall_s,
            "wall_time_advisory": wall_advisory,
            "commit_sha": commit_sha,
            "lease_job_id": slurm_job_id,
            "slurm_job_id": slurm_job_id,
            "execution_mode": "multistep",
            "deployment": plan.deployment,
            "topology": plan.topology_label,
            "nodes": plan.nodes,
            "gpus": plan.total_gpus,
            "total_gpus": plan.total_gpus,
            "num_steps": len(plan.steps),
            "workdir": repo_workdir,
            "submitted_at": handle.submitted_at,
            "token": token,
        }
        if effective_src_remote_dir:
            meta["src_remote_dir"] = effective_src_remote_dir
        return meta

    def _submit_standard_remote_job(
        self,
        task: Any,
        *,
        phase: str,
        job_prefix: str,
        command: str,
        runner_dir: Path,
        out_dir: Path,
        overlay_path: Path | None = None,
        base_config_path: Path | str | None = None,
        base_config_bytes: bytes | None = None,
        extra_files: Mapping[str, bytes] | None = None,
        extra_env: Mapping[str, str] | None = None,
        commit_sha: str = "",
        src_remote_dir: str | None = None,
        gpus: int | None = None,
        wall_s: int | float | str | None = None,
        num_points: int = 1,
        apply_bench_duration_floor: bool = True,
        est_minutes_scale: float = 1.0,
        deployment: str = "",
        max_concurrency: int | None = None,
    ) -> dict[str, Any]:
        safe_id = self._task_slug(task, job_prefix)
        local_out = Path(out_dir)
        local_out.mkdir(parents=True, exist_ok=True)
        remote_run_dir = f"{self.remote_root}/runs/{safe_id}"
        remote_out_dir = f"{remote_run_dir}/out"

        resolved_base_bytes = (
            base_config_bytes
            if base_config_bytes is not None
            else self._resolve_base_config_bytes(base_config_path=base_config_path)
        )
        _write_bytes_atomic_local(local_out / "base_serving_config.yaml", resolved_base_bytes)

        merged_extra_files: dict[str, bytes] = dict(extra_files or {})
        merged_extra_files["config/base_serving_config.yaml"] = resolved_base_bytes

        bundle = self._collect_runner_files(
            runner_dir,
            overlay_path=overlay_path,
            extra_files=merged_extra_files,
        )
        self._stage_bundle_to_remote(bundle, remote_run_dir)

        effective_src_remote_dir = (
            src_remote_dir.strip()
            if src_remote_dir and src_remote_dir.strip()
            else (
                self.active_src_remote_dir
                or _derive_src_remote_dir(self.config.mounts, self.config.container_repo_path)
                or (f"{self.remote_root}/src/{commit_sha[:10]}" if commit_sha.strip() else None)
            )
        )
        repo_workdir = self._resolve_container_repo_workdir(effective_src_remote_dir)
        container_run_dir = self._resolve_container_path(remote_run_dir)
        container_out_dir = self._resolve_container_path(remote_out_dir)
        full_command = "\n".join(
            [
                f"mkdir -p {shlex.quote(container_out_dir)}",
                self._provenance_probe_command(
                    container_out_dir,
                    commit_sha=commit_sha,
                    repo_dir=repo_workdir,
                ),
                command.replace("__REMOTE_RUN_DIR__", container_run_dir).replace(
                    "__REMOTE_OUT_DIR__", container_out_dir
                ),
            ]
        )

        resolved_wall_s, preferred_wall_s, min_safe_wall_s, wall_advisory = (
            self._resolve_effective_wall_s(
                task,
                wall_s,
                num_points=num_points,
                apply_bench_duration_floor=apply_bench_duration_floor,
                est_minutes_scale=est_minutes_scale,
                deployment=deployment,
                max_concurrency=max_concurrency,
            )
        )

        submit_extra_kwargs: dict[str, Any] = {}
        if isinstance(self, MountedSharedSpoolExecutor):
            stage_unpack_lines = self._compute_stage_unpack_lines_for(
                effective_src_remote_dir,
                commit_sha=commit_sha,
            )
            if stage_unpack_lines:
                submit_extra_kwargs["pre_cd_lines"] = stage_unpack_lines
            if commit_sha.strip():
                submit_extra_kwargs["commit_sha"] = commit_sha.strip()

        handle = self.submit_job(
            safe_id,
            full_command,
            gpus=self.config.gpus_per_node if gpus is None else gpus,
            workdir=repo_workdir,
            extra_env=extra_env,
            src_remote_dir=effective_src_remote_dir,
            wall_s=resolved_wall_s,
            **submit_extra_kwargs,
        )
        token = ""
        job_tokens = getattr(self, "_job_tokens", None)
        if isinstance(job_tokens, Mapping):
            token = str(job_tokens.get(handle.job_id, ""))
        meta: dict[str, Any] = {
            "phase": phase,
            "job_id": handle.job_id,
            "spool": handle.spool_dir,
            "spool_dir": handle.spool_dir,
            "out_dir": str(local_out),
            "remote_out_dir": remote_out_dir,
            "remote_run_dir": remote_run_dir,
            "log_path": handle.log_path,
            "rc_path": handle.rc_path,
            "script_path": handle.script_path,
            "wall_s": resolved_wall_s,
            "preferred_wall_s": preferred_wall_s,
            "min_safe_wall_s": min_safe_wall_s,
            "wall_time_advisory": wall_advisory,
            "commit_sha": commit_sha,
            "lease_job_id": handle.lease_job_id,
            "gpus": int(handle.gpus),
            "total_gpus": int(handle.gpus),
            "nodes": 1,
            "deployment": "agg",
            "execution_mode": "spool",
            "workdir": handle.workdir,
            "submitted_at": handle.submitted_at,
            "token": token,
        }
        if effective_src_remote_dir:
            meta["src_remote_dir"] = effective_src_remote_dir
        return meta

    def wait_for_job(
        self,
        task: Any,
        meta: Mapping[str, Any],
        *,
        timeout_s: float | None = None,
    ) -> JobPollResult:
        """Block until the submitted remote job described by ``meta`` completes or times out."""
        job_id = str(meta["job_id"])
        spool_dir = str(meta.get("spool") or meta.get("spool_dir") or self.default_spool_dir)
        handle = self._submitted_jobs.get(job_id)
        if handle is None:
            handle = RemoteJobHandle(
                job_id=job_id,
                lease_job_id=str(meta.get("lease_job_id") or self.config.lease_job_id),
                gpus=int(meta.get("gpus") or self.config.gpus_per_node),
                workdir=str(
                    meta.get("workdir") or self.config.container_repo_path or DEFAULT_REMOTE_WORKDIR
                ),
                script_path=str(meta.get("script_path") or ""),
                log_path=str(meta.get("log_path") or f"{spool_dir}/logs/{job_id}.log"),
                rc_path=str(meta.get("rc_path") or f"{spool_dir}/done/{job_id}.rc"),
                spool_dir=spool_dir,
            )
        if timeout_s is None:
            wall_seconds = _parse_duration_seconds(meta.get("wall_s"))
            timeout_s = (
                max(self.job_timeout_s, float(wall_seconds) + DEFAULT_JOB_TIMEOUT_BUFFER_S)
                if wall_seconds is not None
                else self.job_timeout_s
            )
        polled = self._wait_for_handle(task, handle, timeout_s=timeout_s)
        last_polls = getattr(self, "_last_poll_results", None)
        if isinstance(last_polls, dict):
            last_polls[job_id] = polled
        return polled

    def _collect_standard_remote_job(
        self,
        meta: Mapping[str, Any],
        *,
        rc: int | None = None,
    ) -> dict[str, Any]:
        job_id = str(meta["job_id"])
        spool_dir = str(meta.get("spool") or meta.get("spool_dir") or self.default_spool_dir)
        local_out = Path(str(meta["out_dir"]))
        local_out.mkdir(parents=True, exist_ok=True)
        remote_out_dir = str(meta.get("remote_out_dir") or "")
        log_path = str(meta.get("log_path") or f"{spool_dir}/logs/{job_id}.log")
        commit_sha = str(meta.get("commit_sha") or "")
        wall_advisory = str(meta.get("wall_time_advisory") or "")

        last_polls = getattr(self, "_last_poll_results", None)
        last_polled = last_polls.pop(job_id, None) if isinstance(last_polls, dict) else None

        if rc is None:
            token = str(meta.get("token") or "")
            job_tokens = getattr(self, "_job_tokens", None)
            if token and isinstance(job_tokens, dict):
                job_tokens.setdefault(job_id, token)
            polled = self.poll_job(None, job_id, spool_dir)
            done = polled.done
            eff_rc = 124 if polled.rc is None else int(polled.rc)
            detail = polled.detail
        else:
            eff_rc = int(rc)
            if (
                last_polled is not None
                and (124 if last_polled.rc is None else int(last_polled.rc)) == eff_rc
            ):
                done = last_polled.done
                detail = last_polled.detail
            else:
                done = True
                detail = f"remote job {job_id!r} finished rc={eff_rc} (log={log_path})"

        fetch_error = ""
        if remote_out_dir:
            try:
                self.fetch_artifacts(
                    remote_out_dir,
                    local_out,
                    nfs_stage_dir=(
                        None if self.config.storage_mode == "shared_fs" else (local_out / ".stage")
                    ),
                )
            except Exception as exc:
                fetch_error = str(exc)

        provenance_ok, raw_results, logits_path, artifacts = self._inspect_fetched_outputs(
            local_out,
            expected_commit=commit_sha,
        )
        artifacts.setdefault("job_id", job_id)
        artifacts.setdefault("spool_dir", spool_dir)
        artifacts.setdefault("log_path", log_path)
        artifacts.setdefault("out_dir", str(local_out))
        if remote_out_dir:
            artifacts.setdefault("remote_out_dir", remote_out_dir)
        if wall_advisory:
            artifacts["wall_time_advisory"] = wall_advisory

        ok = done and eff_rc == 0 and not fetch_error
        if wall_advisory:
            detail = f"{detail}; {wall_advisory}" if detail else wall_advisory
        if fetch_error:
            detail = f"{detail}; artifact fetch failed: {fetch_error}" if detail else fetch_error

        result: dict[str, Any] = {
            "ok": ok,
            "rc": eff_rc,
            "provenance_ok": provenance_ok,
            "raw_result_paths": raw_results,
            "logits_result_path": logits_path,
            "artifacts": artifacts,
            "detail": detail,
        }
        raw_conc = meta.get("concurrency")
        if raw_conc is not None and not isinstance(raw_conc, bool):
            try:
                conc_val = int(raw_conc)
            except (TypeError, ValueError):
                conc_val = 0
            if conc_val > 0:
                result["concurrency"] = conc_val
        for meta_key in (
            "point_id",
            "topology",
            "regime",
            "deployment",
            "execution_mode",
            "slurm_job_id",
        ):
            raw_val = meta.get(meta_key)
            if raw_val is not None and str(raw_val).strip():
                result[meta_key] = str(raw_val).strip()
        raw_gpus = _positive_int(meta.get("total_gpus")) or _positive_int(meta.get("gpus"))
        if raw_gpus is not None:
            result["gpus"] = raw_gpus
            result["total_gpus"] = raw_gpus
        raw_nodes = _positive_int(meta.get("nodes"))
        if raw_nodes is not None:
            result["nodes"] = raw_nodes
        return result

    def _execute_standard_remote_job(
        self,
        task: Any,
        *,
        job_prefix: str,
        command: str,
        runner_dir: Path,
        out_dir: Path,
        overlay_path: Path | None = None,
        base_config_path: Path | str | None = None,
        base_config_bytes: bytes | None = None,
        extra_files: Mapping[str, bytes] | None = None,
        extra_env: Mapping[str, str] | None = None,
        commit_sha: str = "",
        gpus: int | None = None,
        wall_s: int | float | str | None = None,
        num_points: int = 1,
        apply_bench_duration_floor: bool = True,
        est_minutes_scale: float = 1.0,
    ) -> dict[str, Any]:
        meta = self._submit_standard_remote_job(
            task,
            phase=job_prefix,
            job_prefix=job_prefix,
            command=command,
            runner_dir=runner_dir,
            out_dir=out_dir,
            overlay_path=overlay_path,
            base_config_path=base_config_path,
            base_config_bytes=base_config_bytes,
            extra_files=extra_files,
            extra_env=extra_env,
            commit_sha=commit_sha,
            gpus=gpus,
            wall_s=wall_s,
            num_points=num_points,
            apply_bench_duration_floor=apply_bench_duration_floor,
            est_minutes_scale=est_minutes_scale,
        )
        polled = self.wait_for_job(task, meta)
        rc = 124 if polled.rc is None else int(polled.rc)
        return self._collect_standard_remote_job(meta, rc=rc)

    def _maybe_stage_source_commit(
        self,
        *,
        repo_path: Path | str | None,
        commit_sha: str,
        out_dir: Path,
    ) -> str | None:
        """Stage ``commit_sha`` from ``repo_path`` unless the active baseline already matches."""
        ref = str(commit_sha or "").strip()
        if repo_path is None or not str(repo_path).strip() or not ref:
            return None
        repo_dir = Path(repo_path)
        if isinstance(self, MountedSharedSpoolExecutor):
            base_remote = self.active_src_remote_dir.strip() or _derive_src_remote_dir(
                self.config.mounts, self.config.container_repo_path
            )
            if base_remote:
                try:
                    base_local = self._to_local(base_remote)
                    sha_marker = base_local / ".staged_commit_sha"
                    if sha_marker.is_file():
                        base_sha = sha_marker.read_text(encoding="utf-8", errors="replace").strip()
                        if base_sha:
                            resolved_ref = ref
                            if repo_dir.is_dir():
                                rev_proc = subprocess.run(
                                    [
                                        "git",
                                        "--no-optional-locks",
                                        "-C",
                                        str(repo_dir),
                                        "rev-parse",
                                        "--verify",
                                        f"{ref}^{{commit}}",
                                    ],
                                    capture_output=True,
                                    text=True,
                                    check=False,
                                )
                                if rev_proc.returncode == 0 and rev_proc.stdout.strip():
                                    resolved_ref = rev_proc.stdout.strip()
                            if (
                                base_sha == resolved_ref
                                or base_sha.startswith(resolved_ref)
                                or resolved_ref.startswith(base_sha)
                            ):
                                return base_remote
                except (OSError, ValueError):
                    pass
            return self.stage_source_commit(repo_dir, ref)
        if self.config.storage_mode == "node_local":
            return self.stage_source_commit(
                repo_dir,
                ref,
                nfs_stage_dir=Path(out_dir) / ".stage",
            )
        return self.stage_source_commit(repo_dir, ref)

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
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        gpus: int | None = None,
        commit_sha: str = "",
        repo_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Non-blocking submit for ``run_profile.sh`` wrapping ``launch_server.sh``."""
        staged_src_remote_dir = self._maybe_stage_source_commit(
            repo_path=repo_path,
            commit_sha=commit_sha,
            out_dir=out_dir,
        )
        base_cfg_bytes = self._resolve_base_config_bytes(base_config_path=base_config_path)
        eff_deployment, eff_disagg, req_gpus = self._resolve_deployment_and_gpus(
            task,
            deployment=deployment,
            disagg_spec=disagg_spec,
            gpus=gpus,
            base_config_yaml=base_cfg_bytes.decode("utf-8", errors="replace"),
        )
        route = self._resolve_multi_node_route(
            req_gpus, deployment=eff_deployment, disagg_spec=eff_disagg
        )
        if route != "spool":
            bench_cmds = [
                'bash "__REMOTE_RUN_DIR__/runner/run_bench.sh" '
                '--base-url "__BASE_URL__" --out-dir "__REMOTE_OUT_DIR__/bench"'
            ]
            return self._submit_multinode_or_gang_remote_job(
                route,
                task,
                phase="profile_capture",
                job_prefix="profile",
                bench_commands=bench_cmds,
                runner_dir=runner_dir,
                out_dir=out_dir,
                deployment=eff_deployment or "agg",
                disagg_spec=eff_disagg,
                total_gpus=req_gpus,
                base_config_bytes=base_cfg_bytes,
                extra_env=extra_env,
                commit_sha=commit_sha,
                src_remote_dir=staged_src_remote_dir,
                wall_s=wall_s,
                ready_timeout_s=ready_timeout_s,
                profile_mode=True,
            )

        wait_cmd = (
            'bash "__REMOTE_RUN_DIR__/runner/run_bench.sh" --out-dir "__REMOTE_OUT_DIR__/bench"'
        )
        profile_cmd = (
            'bash "__REMOTE_RUN_DIR__/runner/run_profile.sh" '
            '--out-dir "__REMOTE_OUT_DIR__/profile" -- '
            'bash "__REMOTE_RUN_DIR__/runner/launch_server.sh" '
            '--base-config "__REMOTE_RUN_DIR__/config/base_serving_config.yaml" '
            f"--ready-timeout {int(ready_timeout_s)} "
            '--out-dir "__REMOTE_OUT_DIR__/server" '
            f"--wait-cmd {shlex.quote(wait_cmd)}"
        )
        return self._submit_standard_remote_job(
            task,
            phase="profile_capture",
            job_prefix="profile",
            command=profile_cmd,
            runner_dir=runner_dir,
            out_dir=out_dir,
            base_config_bytes=base_cfg_bytes,
            extra_env=extra_env,
            commit_sha=commit_sha,
            src_remote_dir=staged_src_remote_dir,
            gpus=req_gpus,
            wall_s=wall_s,
            deployment=eff_deployment or "agg",
        )

    def collect_profile_capture(
        self,
        meta: Mapping[str, Any],
        *,
        rc: int | None = None,
    ) -> dict[str, Any]:
        """Fetch and inspect artifacts for a previously submitted profile capture job."""
        return self._collect_standard_remote_job(meta, rc=rc)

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
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        gpus: int | None = None,
        commit_sha: str = "",
        repo_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Execute ``run_profile.sh`` wrapping ``launch_server.sh`` and collect server-side traces."""
        meta = self.submit_profile_capture(
            task,
            runner_dir=runner_dir,
            out_dir=out_dir,
            extra_env=extra_env,
            base_config_path=base_config_path,
            ready_timeout_s=ready_timeout_s,
            wall_s=wall_s,
            deployment=deployment,
            disagg_spec=disagg_spec,
            gpus=gpus,
            commit_sha=commit_sha,
            repo_path=repo_path,
        )
        polled = self.wait_for_job(task, meta)
        rc = 124 if polled.rc is None else int(polled.rc)
        return self.collect_profile_capture(meta, rc=rc)

    def _submit_sweep_batch(
        self,
        task: Any,
        *,
        sweep_points: Sequence[Mapping[str, Any]],
        runner_dir: Path,
        out_dir: Path,
        base_config_path: Path | str | None = None,
        ready_timeout_s: int = DEFAULT_SERVER_READY_TIMEOUT_S,
        wall_s: int | float | str | None = None,
        job_prefix: str = "sweep",
        est_minutes_scale: float = 1.0,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        gpus: int | None = None,
        commit_sha: str = "",
        repo_path: Path | str | None = None,
    ) -> dict[str, Any]:
        if not sweep_points:
            raise ValueError("sweep_points must be non-empty")
        staged_src_remote_dir = self._maybe_stage_source_commit(
            repo_path=repo_path,
            commit_sha=commit_sha,
            out_dir=out_dir,
        )
        serialized_plan = json.dumps([dict(pt) for pt in sweep_points], indent=2, sort_keys=True)
        base_cfg_bytes = self._resolve_base_config_bytes(
            base_config_path=base_config_path,
            sweep_points=sweep_points,
        )
        eff_deployment, eff_disagg, req_gpus = self._resolve_deployment_and_gpus(
            task,
            deployment=deployment,
            disagg_spec=disagg_spec,
            gpus=gpus,
            sweep_points=sweep_points,
            base_config_yaml=base_cfg_bytes.decode("utf-8", errors="replace"),
        )
        sweep_max_conc = _extract_max_concurrency(sweep_points)
        route = self._resolve_multi_node_route(
            req_gpus, deployment=eff_deployment, disagg_spec=eff_disagg
        )
        if route != "spool":
            multistep_point_cmds: list[str] = []
            for idx, pt in enumerate(sweep_points):
                raw_pid = str(pt.get("point_id") or pt.get("name") or f"pt_{idx}")
                safe_pid = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_pid).strip("_") or f"pt_{idx}"
                conc = pt.get("concurrency")
                conc_flag = f" --concurrency {shlex.quote(str(conc))}" if conc is not None else ""
                multistep_point_cmds.append(
                    f'bash "__REMOTE_RUN_DIR__/runner/run_bench.sh" '
                    f'--base-url "__BASE_URL__" '
                    f'--out-dir "__REMOTE_OUT_DIR__/points/{safe_pid}"{conc_flag}'
                )
            return self._submit_multinode_or_gang_remote_job(
                route,
                task,
                phase="sweep_plan",
                job_prefix=job_prefix,
                bench_commands=multistep_point_cmds,
                runner_dir=runner_dir,
                out_dir=out_dir,
                deployment=eff_deployment or "agg",
                disagg_spec=eff_disagg,
                total_gpus=req_gpus,
                base_config_bytes=base_cfg_bytes,
                extra_files={"sweep_plan.json": (serialized_plan + "\n").encode("utf-8")},
                commit_sha=commit_sha,
                src_remote_dir=staged_src_remote_dir,
                wall_s=wall_s,
                ready_timeout_s=ready_timeout_s,
                max_concurrency=sweep_max_conc,
                num_points=len(sweep_points),
                est_minutes_scale=est_minutes_scale,
            )

        point_cmds: list[str] = []
        for idx, pt in enumerate(sweep_points):
            raw_pid = str(pt.get("point_id") or pt.get("name") or f"pt_{idx}")
            safe_pid = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_pid).strip("_") or f"pt_{idx}"
            conc = pt.get("concurrency")
            conc_flag = f" --concurrency {shlex.quote(str(conc))}" if conc is not None else ""
            point_cmds.append(
                f'bash "__REMOTE_RUN_DIR__/runner/run_bench.sh" '
                f'--out-dir "__REMOTE_OUT_DIR__/points/{safe_pid}"{conc_flag}'
            )
        wait_script = " && ".join(point_cmds)
        sweep_cmd = (
            'bash "__REMOTE_RUN_DIR__/runner/launch_server.sh" '
            '--base-config "__REMOTE_RUN_DIR__/config/base_serving_config.yaml" '
            f"--ready-timeout {int(ready_timeout_s)} "
            '--out-dir "__REMOTE_OUT_DIR__/server" '
            f"--wait-cmd {shlex.quote(wait_script)}"
        )
        return self._submit_standard_remote_job(
            task,
            phase="sweep_plan",
            job_prefix=job_prefix,
            command=sweep_cmd,
            runner_dir=runner_dir,
            out_dir=out_dir,
            base_config_bytes=base_cfg_bytes,
            extra_files={"sweep_plan.json": (serialized_plan + "\n").encode("utf-8")},
            commit_sha=commit_sha,
            src_remote_dir=staged_src_remote_dir,
            gpus=req_gpus,
            wall_s=wall_s,
            num_points=len(sweep_points),
            est_minutes_scale=est_minutes_scale,
            deployment=eff_deployment or "agg",
            max_concurrency=sweep_max_conc,
        )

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
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        gpus: int | None = None,
        commit_sha: str = "",
        repo_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Non-blocking submit for a frontier sweep plan across ``sweep_points``."""
        return self._submit_sweep_batch(
            task,
            sweep_points=sweep_points,
            runner_dir=runner_dir,
            out_dir=out_dir,
            base_config_path=base_config_path,
            ready_timeout_s=ready_timeout_s,
            wall_s=wall_s,
            job_prefix="sweep",
            deployment=deployment,
            disagg_spec=disagg_spec,
            gpus=gpus,
            commit_sha=commit_sha,
            repo_path=repo_path,
        )

    def collect_sweep_plan(
        self,
        meta: Mapping[str, Any],
        *,
        rc: int | None = None,
    ) -> dict[str, Any]:
        """Fetch and inspect artifacts for a previously submitted sweep plan job."""
        return self._collect_standard_remote_job(meta, rc=rc)

    def _run_sweep_batch(
        self,
        task: Any,
        *,
        sweep_points: Sequence[Mapping[str, Any]],
        runner_dir: Path,
        out_dir: Path,
        base_config_path: Path | str | None = None,
        ready_timeout_s: int = DEFAULT_SERVER_READY_TIMEOUT_S,
        wall_s: int | float | str | None = None,
        job_prefix: str = "sweep",
        est_minutes_scale: float = 1.0,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        gpus: int | None = None,
        commit_sha: str = "",
        repo_path: Path | str | None = None,
    ) -> dict[str, Any]:
        meta = self._submit_sweep_batch(
            task,
            sweep_points=sweep_points,
            runner_dir=runner_dir,
            out_dir=out_dir,
            base_config_path=base_config_path,
            ready_timeout_s=ready_timeout_s,
            wall_s=wall_s,
            job_prefix=job_prefix,
            est_minutes_scale=est_minutes_scale,
            deployment=deployment,
            disagg_spec=disagg_spec,
            gpus=gpus,
            commit_sha=commit_sha,
            repo_path=repo_path,
        )
        polled = self.wait_for_job(task, meta)
        rc = 124 if polled.rc is None else int(polled.rc)
        return self.collect_sweep_plan(meta, rc=rc)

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
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        gpus: int | None = None,
        commit_sha: str = "",
        repo_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Execute a frontier sweep plan remotely across ``sweep_points`` and collect results."""
        if not sweep_points:
            raise ValueError("sweep_points must be non-empty")

        lease_rem = self._resolve_lease_remaining_s(task)
        total_pts = len(sweep_points)
        if total_pts > 1 and lease_rem is not None:
            sweep_eff_dep, _, _ = self._resolve_deployment_and_gpus(
                task,
                deployment=deployment,
                disagg_spec=disagg_spec,
                gpus=gpus,
                sweep_points=sweep_points,
            )
            sweep_max_conc = _extract_max_concurrency(sweep_points)
            full_wall = _resolve_job_wall_s(
                task,
                wall_s,
                config=self.config,
                num_points=total_pts,
                lease_remaining_s=lease_rem,
                deployment=sweep_eff_dep,
                max_concurrency=sweep_max_conc,
            )
            single_wall = _resolve_job_wall_s(
                task,
                wall_s,
                config=self.config,
                num_points=1,
                lease_remaining_s=lease_rem,
                est_minutes_scale=1.0 / total_pts,
                deployment=sweep_eff_dep,
                max_concurrency=sweep_max_conc,
            )
            full_s = _parse_duration_seconds(full_wall)
            single_s = _parse_duration_seconds(single_wall)
            if full_s is not None:
                budget = assess_wall_time_budget(
                    full_s,
                    lease_rem,
                    num_points=total_pts,
                    single_point_wall_s=single_s,
                    wall_for_points=lambda k: (
                        _parse_duration_seconds(
                            _resolve_job_wall_s(
                                task,
                                wall_s,
                                config=self.config,
                                num_points=k,
                                lease_remaining_s=lease_rem,
                                est_minutes_scale=k / total_pts,
                                deployment=sweep_eff_dep,
                                max_concurrency=sweep_max_conc,
                            )
                        )
                        or full_s
                    ),
                )
                if budget["should_split"]:
                    batch_size = max(1, int(budget["recommended_points_per_job"]))
                    warning = str(budget["warning"])
                    logger.warning("%s", warning)
                    chunks = [
                        list(sweep_points[i : i + batch_size])
                        for i in range(0, total_pts, batch_size)
                    ]
                    merged_raw: list[str] = []
                    merged_artifacts: dict[str, str] = {
                        "wall_time_advisory": warning,
                        "split_batches": str(len(chunks)),
                        "out_dir": str(Path(out_dir)),
                    }
                    details: list[str] = [warning]
                    all_ok = True
                    all_prov = True
                    first_rc = 0
                    logits_path: str | None = None
                    for b_idx, chunk in enumerate(chunks):
                        res = self._run_sweep_batch(
                            task,
                            sweep_points=chunk,
                            runner_dir=runner_dir,
                            out_dir=Path(out_dir) / f"batch_{b_idx}",
                            base_config_path=base_config_path,
                            ready_timeout_s=ready_timeout_s,
                            wall_s=wall_s,
                            job_prefix=f"sweep-b{b_idx}",
                            est_minutes_scale=len(chunk) / total_pts,
                            deployment=deployment,
                            disagg_spec=disagg_spec,
                            gpus=gpus,
                            commit_sha=commit_sha,
                            repo_path=repo_path,
                        )
                        merged_raw.extend(res.get("raw_result_paths") or ())
                        if logits_path is None and res.get("logits_result_path"):
                            logits_path = str(res["logits_result_path"])
                        for k, v in (res.get("artifacts") or {}).items():
                            merged_artifacts[f"batch_{b_idx}/{k}"] = str(v)
                        if res.get("detail"):
                            details.append(str(res["detail"]))
                        all_prov = all_prov and bool(res.get("provenance_ok", False))
                        if not res.get("ok", False):
                            all_ok = False
                            if first_rc == 0:
                                first_rc = int(res.get("rc", 1))
                            break
                    return {
                        "ok": all_ok,
                        "rc": first_rc,
                        "provenance_ok": all_prov,
                        "raw_result_paths": merged_raw,
                        "logits_result_path": logits_path,
                        "artifacts": merged_artifacts,
                        "detail": "; ".join(d for d in details if d),
                    }

        meta = self.submit_sweep_plan(
            task,
            sweep_points=sweep_points,
            runner_dir=runner_dir,
            out_dir=out_dir,
            base_config_path=base_config_path,
            ready_timeout_s=ready_timeout_s,
            wall_s=wall_s,
            deployment=deployment,
            disagg_spec=disagg_spec,
            gpus=gpus,
            commit_sha=commit_sha,
            repo_path=repo_path,
        )
        polled = self.wait_for_job(task, meta)
        rc = 124 if polled.rc is None else int(polled.rc)
        return self.collect_sweep_plan(meta, rc=rc)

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
        repo_path: Path | str | None = None,
        concurrency: int | None = None,
        point_id: str | None = None,
        topology: str | None = None,
        regime: str | None = None,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        gpus: int | None = None,
    ) -> dict[str, Any]:
        """Non-blocking submit for a candidate benchmark (+ optional L1 logits check)."""
        staged_src_remote_dir: str | None = None
        if repo_path is not None and str(repo_path).strip() and commit_sha.strip():
            repo_dir = Path(repo_path)
            if self.config.storage_mode == "node_local" and not isinstance(
                self, MountedSharedSpoolExecutor
            ):
                staged_src_remote_dir = self.stage_source_commit(
                    repo_dir,
                    commit_sha,
                    nfs_stage_dir=Path(out_dir) / ".stage",
                )
            else:
                staged_src_remote_dir = self.stage_source_commit(repo_dir, commit_sha)

        resolved_concurrency: int | None = None
        if concurrency is not None and not isinstance(concurrency, bool):
            conc_int = int(concurrency)
            if conc_int > 0:
                resolved_concurrency = conc_int

        base_cfg_bytes = self._resolve_base_config_bytes(base_config_path=base_config_path)
        eff_deployment, eff_disagg, req_gpus = self._resolve_deployment_and_gpus(
            task,
            deployment=deployment,
            disagg_spec=disagg_spec,
            gpus=gpus,
            base_config_yaml=base_cfg_bytes.decode("utf-8", errors="replace"),
        )
        conc_flag = (
            f" --concurrency {resolved_concurrency}" if resolved_concurrency is not None else ""
        )

        route = self._resolve_multi_node_route(
            req_gpus, deployment=eff_deployment, disagg_spec=eff_disagg
        )
        if route != "spool":
            multistep_cmds = [
                f'bash "__REMOTE_RUN_DIR__/runner/run_bench.sh" '
                f'--base-url "__BASE_URL__" '
                f'--out-dir "__REMOTE_OUT_DIR__/bench"{conc_flag}'
            ]
            if run_l1_logits:
                multistep_cmds.append(
                    'bash "__REMOTE_RUN_DIR__/runner/run_accuracy.sh" '
                    '--mode l1 --base-url "__BASE_URL__" '
                    '--out-dir "__REMOTE_OUT_DIR__/l1"'
                )
            meta = self._submit_multinode_or_gang_remote_job(
                route,
                task,
                phase="bench_candidate",
                job_prefix="bench",
                bench_commands=multistep_cmds,
                runner_dir=runner_dir,
                out_dir=out_dir,
                deployment=eff_deployment or "agg",
                disagg_spec=eff_disagg,
                total_gpus=req_gpus,
                overlay_path=overlay_path,
                base_config_bytes=base_cfg_bytes,
                commit_sha=commit_sha,
                src_remote_dir=staged_src_remote_dir,
                wall_s=wall_s,
                ready_timeout_s=ready_timeout_s,
                concurrency=resolved_concurrency,
                max_concurrency=resolved_concurrency,
                run_l1_logits=run_l1_logits,
            )
        else:
            overlay_flag = (
                ' --overlay "__REMOTE_RUN_DIR__/overlay/candidate_overlay.yaml"'
                if overlay_path is not None
                else ""
            )
            wait_steps = [
                f'bash "__REMOTE_RUN_DIR__/runner/run_bench.sh" '
                f'--out-dir "__REMOTE_OUT_DIR__/bench"{conc_flag}'
            ]
            if run_l1_logits:
                wait_steps.append(
                    'bash "__REMOTE_RUN_DIR__/runner/run_accuracy.sh" '
                    '--mode l1 --out-dir "__REMOTE_OUT_DIR__/l1"'
                )
            wait_cmd = " && ".join(wait_steps)
            bench_cmd = (
                f'bash "__REMOTE_RUN_DIR__/runner/launch_server.sh"'
                ' --base-config "__REMOTE_RUN_DIR__/config/base_serving_config.yaml"'
                f" --ready-timeout {int(ready_timeout_s)}"
                f"{overlay_flag} "
                '--out-dir "__REMOTE_OUT_DIR__/server" '
                f"--wait-cmd {shlex.quote(wait_cmd)}"
            )
            meta = self._submit_standard_remote_job(
                task,
                phase="bench_candidate",
                job_prefix="bench",
                command=bench_cmd,
                runner_dir=runner_dir,
                out_dir=out_dir,
                overlay_path=overlay_path,
                base_config_bytes=base_cfg_bytes,
                commit_sha=commit_sha,
                src_remote_dir=staged_src_remote_dir,
                gpus=req_gpus,
                wall_s=wall_s,
                deployment=eff_deployment or "agg",
                max_concurrency=resolved_concurrency,
            )
        if resolved_concurrency is not None:
            meta["concurrency"] = resolved_concurrency
        if point_id is not None and str(point_id).strip():
            meta["point_id"] = str(point_id).strip()
        if topology is not None and str(topology).strip():
            meta["topology"] = str(topology).strip()
        if regime is not None and str(regime).strip():
            meta["regime"] = str(regime).strip()
        return meta

    def collect_bench_candidate(
        self,
        meta: Mapping[str, Any],
        *,
        rc: int | None = None,
    ) -> dict[str, Any]:
        """Fetch and inspect artifacts for a previously submitted candidate benchmark job."""
        return self._collect_standard_remote_job(meta, rc=rc)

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
        repo_path: Path | str | None = None,
        concurrency: int | None = None,
        point_id: str | None = None,
        topology: str | None = None,
        regime: str | None = None,
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        gpus: int | None = None,
    ) -> dict[str, Any]:
        """Run a candidate benchmark (+ optional L1 logits/greedy check) remotely and collect outputs."""
        meta = self.submit_bench_candidate(
            task,
            commit_sha=commit_sha,
            runner_dir=runner_dir,
            overlay_path=overlay_path,
            out_dir=out_dir,
            run_l1_logits=run_l1_logits,
            base_config_path=base_config_path,
            ready_timeout_s=ready_timeout_s,
            wall_s=wall_s,
            repo_path=repo_path,
            concurrency=concurrency,
            point_id=point_id,
            topology=topology,
            regime=regime,
            deployment=deployment,
            disagg_spec=disagg_spec,
            gpus=gpus,
        )
        polled = self.wait_for_job(task, meta)
        rc = 124 if polled.rc is None else int(polled.rc)
        return self.collect_bench_candidate(meta, rc=rc)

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
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        gpus: int | None = None,
        repo_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Non-blocking submit for an uncontaminated L2 accuracy + E2E milestone reconciliation."""
        staged_src_remote_dir = self._maybe_stage_source_commit(
            repo_path=repo_path,
            commit_sha=commit_sha,
            out_dir=out_dir,
        )
        base_cfg_bytes = self._resolve_base_config_bytes(base_config_path=base_config_path)
        eff_deployment, eff_disagg, req_gpus = self._resolve_deployment_and_gpus(
            task,
            deployment=deployment,
            disagg_spec=disagg_spec,
            gpus=gpus,
            base_config_yaml=base_cfg_bytes.decode("utf-8", errors="replace"),
        )
        route = self._resolve_multi_node_route(
            req_gpus, deployment=eff_deployment, disagg_spec=eff_disagg
        )
        if route != "spool":
            l2_cmds = [
                'bash "__REMOTE_RUN_DIR__/runner/run_accuracy.sh" '
                '--mode l2 --base-url "__BASE_URL__" --out-dir "__REMOTE_OUT_DIR__/l2"'
            ]
            return self._submit_multinode_or_gang_remote_job(
                route,
                task,
                phase="milestone_reconcile",
                job_prefix="milestone",
                bench_commands=l2_cmds,
                runner_dir=runner_dir,
                out_dir=out_dir,
                deployment=eff_deployment or "agg",
                disagg_spec=eff_disagg,
                total_gpus=req_gpus,
                overlay_path=overlay_path,
                base_config_bytes=base_cfg_bytes,
                commit_sha=commit_sha,
                src_remote_dir=staged_src_remote_dir,
                wall_s=wall_s,
                ready_timeout_s=ready_timeout_s,
                apply_bench_duration_floor=False,
                unset_forced_al=True,
            )

        overlay_flag = (
            ' --overlay "__REMOTE_RUN_DIR__/overlay/candidate_overlay.yaml"'
            if overlay_path is not None
            else ""
        )
        wait_cmd = (
            'bash "__REMOTE_RUN_DIR__/runner/run_accuracy.sh" '
            '--mode l2 --out-dir "__REMOTE_OUT_DIR__/l2"'
        )
        reconcile_cmd = (
            "env -u TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS "
            'bash "__REMOTE_RUN_DIR__/runner/launch_server.sh" '
            "--unset-forced-al "
            '--base-config "__REMOTE_RUN_DIR__/config/base_serving_config.yaml" '
            f"--ready-timeout {int(ready_timeout_s)}"
            f"{overlay_flag} "
            '--out-dir "__REMOTE_OUT_DIR__/server" '
            f"--wait-cmd {shlex.quote(wait_cmd)}"
        )
        return self._submit_standard_remote_job(
            task,
            phase="milestone_reconcile",
            job_prefix="milestone",
            command=reconcile_cmd,
            runner_dir=runner_dir,
            out_dir=out_dir,
            overlay_path=overlay_path,
            base_config_bytes=base_cfg_bytes,
            commit_sha=commit_sha,
            src_remote_dir=staged_src_remote_dir,
            gpus=req_gpus,
            wall_s=wall_s,
            apply_bench_duration_floor=False,
        )

    def collect_milestone_reconcile(
        self,
        meta: Mapping[str, Any],
        *,
        rc: int | None = None,
    ) -> dict[str, Any]:
        """Fetch and inspect artifacts for a previously submitted milestone reconciliation job."""
        return self._collect_standard_remote_job(meta, rc=rc)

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
        deployment: str = "",
        disagg_spec: Mapping[str, Any] | None = None,
        gpus: int | None = None,
        repo_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Run an uncontaminated L2 accuracy + E2E milestone reconciliation remotely."""
        meta = self.submit_milestone_reconcile(
            task,
            commit_sha=commit_sha,
            runner_dir=runner_dir,
            out_dir=out_dir,
            overlay_path=overlay_path,
            base_config_path=base_config_path,
            ready_timeout_s=ready_timeout_s,
            wall_s=wall_s,
            deployment=deployment,
            disagg_spec=disagg_spec,
            gpus=gpus,
            repo_path=repo_path,
        )
        polled = self.wait_for_job(task, meta)
        rc = 124 if polled.rc is None else int(polled.rc)
        return self.collect_milestone_reconcile(meta, rc=rc)


class SlurmRemoteSpoolExecutor(_BaseRemoteSpoolExecutor):
    """Bridges ``perf_optimize_v2`` onto node-local or shared-FS Slurm storage."""

    def __init__(
        self,
        config: RemoteSpoolConfig,
        *,
        command_runner: RemoteCommandRunner | None = None,
        poll_interval_s: float | None = None,
        job_timeout_s: float = DEFAULT_JOB_TIMEOUT_S,
        transient_retries: int | None = None,
        retry_base_delay_s: float = DEFAULT_RETRY_BASE_DELAY_S,
        lease_spec: LeaseSpec | None = None,
        broker_backend: BrokerLeaseBackend | None = None,
        slurm_runner: LeaseCommandRunner | None = None,
    ) -> None:
        self.config = config
        self.command_runner: RemoteCommandRunner = (
            command_runner
            if command_runner is not None
            else make_slurm_remote_runner(
                helper_cmd=config.helper_cmd or None,
                helper_extra_args=config.helper_extra_args or None,
            )
        )
        self._runner_has_timeout = _runner_accepts_timeout(self.command_runner)
        self._runner_has_stdin = _runner_accepts_param(self.command_runner, "stdin_bytes")
        self.poll_interval_s = max(
            0.0,
            float(config.poll_interval_s if poll_interval_s is None else poll_interval_s),
        )
        self.job_timeout_s = max(1.0, float(job_timeout_s))
        self.transient_retries = max(
            0,
            int(config.transient_retries if transient_retries is None else transient_retries),
        )
        self.retry_base_delay_s = max(0.0, float(retry_base_delay_s))
        self.active_container_image: str = normalize_enroot_image(config.container_image)
        self.active_src_remote_dir: str = (
            config.active_src_remote_dir.strip()
            or _derive_src_remote_dir(config.mounts, config.container_repo_path)
        )
        self.lease_spec = lease_spec
        self.broker_backend = broker_backend
        self.slurm_runner = slurm_runner
        self._submitted_jobs: dict[str, RemoteJobHandle] = {}
        self._job_tokens: dict[str, str] = {}
        self._last_poll_results: dict[str, JobPollResult] = {}

    def resource_snapshot(self) -> dict[str, Any]:
        """Return a snapshot compatible with ``PerfOptimizeV2Workflow._resource_snapshot``."""
        return {
            "free_gpus": self.free_gpus(),
            "lease_job_id": self.config.lease_job_id,
            "remote_root": self.remote_root,
            "build_root": self.config.resolved_build_root,
            "storage_mode": self.config.storage_mode,
            "use_gres": self.config.use_gres,
            "container_image": self.active_container_image,
            "active_src_remote_dir": self.active_src_remote_dir,
            "environment_kind": "slurm_lease_spool",
        }

    def _run_remote(
        self,
        argv: Sequence[str],
        *,
        timeout_s: int = 120,
        stdin_bytes: bytes | None = None,
        idempotent: bool = True,
        retries: int | None = None,
    ) -> RemoteCommandResult:
        cmd_tuple = tuple(str(arg) for arg in argv)
        if "--gres=none" in cmd_tuple:
            raise ValueError("forbidden --gres=none detected in remote srun command")
        max_retries = self.transient_retries if retries is None else max(0, int(retries))
        kwargs: dict[str, Any] = {}
        if self._runner_has_timeout:
            kwargs["timeout_s"] = timeout_s
        if stdin_bytes is not None and self._runner_has_stdin:
            kwargs["stdin_bytes"] = stdin_bytes

        last_res: RemoteCommandResult | None = None
        for attempt in range(max_retries + 1):
            start = time.monotonic()
            out = self.command_runner(cmd_tuple, **kwargs)
            elapsed = round(time.monotonic() - start, 3)
            res = RemoteCommandResult(
                argv=cmd_tuple,
                returncode=int(out.returncode),
                stdout=out.stdout or "",
                stderr=out.stderr or "",
                duration_s=elapsed,
            )
            if res.ok:
                return res
            last_res = res
            retryable = (
                _is_transient_transport_error(res)
                if idempotent
                else _is_preauth_transport_error(res)
            )
            if not retryable or attempt >= max_retries:
                return res
            delay = min(30.0, self.retry_base_delay_s * (2**attempt))
            if delay > 0:
                time.sleep(delay)
        assert last_res is not None
        return last_res

    def build_srun_prefix(
        self,
        *,
        gpus: int | None = None,
        container: bool = False,
        workdir: str | None = None,
        src_remote_dir: str | None = None,
        extra_mounts: Sequence[str] = (),
        container_image: str | None = None,
    ) -> list[str]:
        """Build an ``srun --jobid=<lease_id> --overlap`` command prefix.

        Never emits ``--gres=none`` or any forbidden compute-node container mount.
        When ``config.use_gres`` is ``False`` (whole-node exclusive clusters), omits
        ``--gres=gpu:...``.
        """
        cmd = [
            "srun",
            f"--jobid={self.config.lease_job_id}",
            "--overlap",
            "--nodes=1",
            "--ntasks=1",
        ]
        if gpus is not None:
            if gpus < 1:
                raise ValueError(
                    f"gpus must be >= 1 for GPU/container steps (never use --gres=none), got {gpus}"
                )
            if self.config.use_gres:
                cmd.append(f"--gres=gpu:{gpus}")

        if container:
            image = normalize_enroot_image((container_image or self.active_container_image).strip())
            if not image:
                raise ValueError("container_image must be configured for container srun steps")
            if not is_enroot_registry_uri(image):
                _validate_compute_host_path(
                    image,
                    label="container_image",
                    forbidden_prefixes=self.config.forbidden_compute_mount_prefixes,
                )
            mounts = self.config.resolved_mounts(
                src_remote_dir=src_remote_dir,
                extra_mounts=extra_mounts,
            )
            cmd.append(f"--container-image={image}")
            if mounts:
                cmd.append(f"--container-mounts={','.join(mounts)}")
            if workdir:
                cmd.append(f"--container-workdir={workdir}")
            for arg in self.config.step_args:
                if arg == "--gres=none":
                    raise ValueError("step_args must not contain --gres=none")
                if arg not in cmd:
                    cmd.append(arg)
            if "--input=none" not in cmd:
                cmd.append("--input=none")
        else:
            cmd.extend(["--input=none", "--chdir=/tmp"])
        return cmd

    def build_sbcast_command(
        self,
        src_nfs: str | Path,
        dst_remote: str,
        *,
        force: bool = False,
        timeout_s: int = 600,
        large: bool = False,
    ) -> list[str]:
        """Build an ``sbcast --jobid=<lease_id>`` transfer command."""
        _validate_compute_host_path(
            dst_remote,
            label="sbcast destination",
            forbidden_prefixes=self.config.forbidden_compute_mount_prefixes,
        )
        if force:
            self._assert_not_protected(dst_remote)
        cmd = [
            "sbcast",
            f"--jobid={self.config.lease_job_id}",
            "--compress=none",
            "--send-libs=no",
            f"--timeout={int(timeout_s)}",
        ]
        if force:
            cmd.append("--force")
        if large:
            cmd.append("--size=16777216")
        cmd.extend([str(src_nfs), dst_remote])
        return cmd

    # ------------------------------------------------------------------ 1. preflight_node
    def preflight_node(
        self,
        *,
        gpus: int | None = None,
        stage_caches: bool = True,
    ) -> NodePreflightReport:
        """Probe compute node GPUs, checkpoint shards, and container image; stage caches."""
        target_gpus = self.config.gpus_per_node if gpus is None else int(gpus)
        if target_gpus < 1:
            raise ValueError(f"preflight gpus must be >= 1, got {target_gpus}")

        manifest_entries = _load_official_model_files(self.config.official_metadata_nfs)
        expected_shards = (
            len(manifest_entries) if manifest_entries else self.config.expected_model_shards
        )

        probe_script = self._render_preflight_script(manifest_entries, expected_shards)
        probe_cmd = self.build_srun_prefix(gpus=target_gpus, container=False) + [
            "bash",
            "-c",
            probe_script,
        ]
        probe_res = self._run_remote(probe_cmd, timeout_s=120)

        hostname = ""
        gpu_lines: list[str] = []
        gpu_count = 0
        shards_present = 0
        missing_files: list[str] = []
        image_present = False
        errors: list[str] = []

        if not probe_res.ok:
            errors.append(
                f"node preflight probe failed (rc={probe_res.returncode}): "
                f"{probe_res.stderr.strip() or probe_res.stdout.strip()}"
            )
        else:
            for raw_line in probe_res.stdout.splitlines():
                line = raw_line.strip()
                if line.startswith("HOSTNAME="):
                    hostname = line.split("=", 1)[1].strip()
                elif line.startswith("GPU_LINE="):
                    gpu_lines.append(line.split("=", 1)[1].strip())
                elif line.startswith("GPU_COUNT="):
                    val = line.split("=", 1)[1].strip()
                    if val.isdigit():
                        gpu_count = int(val)
                elif line.startswith("MODEL_SHARDS_PRESENT="):
                    val = line.split("=", 1)[1].strip()
                    if val.isdigit():
                        shards_present = int(val)
                elif line.startswith("MODEL_SHARDS_EXPECTED="):
                    val = line.split("=", 1)[1].strip()
                    if val.isdigit():
                        expected_shards = int(val)
                elif line.startswith("MODEL_MISSING="):
                    missing = line.split("=", 1)[1].strip()
                    if missing:
                        missing_files.append(missing)
                elif line.startswith("CONTAINER_IMAGE_PRESENT="):
                    image_present = line.split("=", 1)[1].strip() == "1"

            if gpu_count == 0 and gpu_lines:
                gpu_count = len(gpu_lines)
            if gpu_count < target_gpus:
                errors.append(
                    f"expected at least {target_gpus} GPUs from nvidia-smi, found {gpu_count}"
                )
            if expected_shards > 0 and (shards_present < expected_shards or missing_files):
                errors.append(
                    f"incomplete model checkpoint in {self.config.models_dir_remote}: "
                    f"{shards_present}/{expected_shards} shards present"
                )

        image_staged = False
        resolved_image = self.config.container_image
        needs_image = bool(
            self.config.container_image.strip() or self.config.golden_sqsh_nfs.strip()
        )
        if probe_res.ok and needs_image and not image_present:
            if not self.config.golden_sqsh_nfs.strip():
                errors.append(
                    f"container image {self.config.container_image!r} missing on compute node "
                    "and golden_sqsh_nfs is not configured"
                )
            else:
                # Stage runtime.sqsh to a fresh attempt directory to avoid corrupting partial casts
                # and never overwrite an existing protected runtime image.
                attempt = _new_attempt_tag()
                fresh_dir = f"{self.remote_root}/stage/sqsh-{attempt}"
                staged_sqsh = f"{fresh_dir}/runtime.sqsh"
                self._assert_not_protected(staged_sqsh)
                mk_res = self._run_remote(
                    self.build_srun_prefix(container=False)
                    + ["bash", "-c", f"mkdir -p {shlex.quote(fresh_dir)}"],
                    timeout_s=60,
                )
                if not mk_res.ok:
                    errors.append(f"failed to create sqsh staging dir {fresh_dir}: {mk_res.stderr}")
                else:
                    cast_res = self._run_remote(
                        self.build_sbcast_command(
                            self.config.golden_sqsh_nfs,
                            staged_sqsh,
                            force=False,
                            timeout_s=900,
                            large=True,
                        ),
                        timeout_s=960,
                    )
                    if not cast_res.ok:
                        errors.append(
                            f"sbcast runtime.sqsh failed (rc={cast_res.returncode}): "
                            f"{cast_res.stderr.strip() or cast_res.stdout.strip()}"
                        )
                    else:
                        verify_cmd = self._render_sqsh_verify_script(staged_sqsh)
                        verify_res = self._run_remote(
                            self.build_srun_prefix(container=False) + ["bash", "-c", verify_cmd],
                            timeout_s=300,
                        )
                        if not verify_res.ok:
                            errors.append(
                                f"staged runtime.sqsh verification failed: "
                                f"{verify_res.stderr.strip() or verify_res.stdout.strip()}"
                            )
                        else:
                            image_present = True
                            image_staged = True
                            resolved_image = staged_sqsh
                            self.active_container_image = staged_sqsh
        elif image_present:
            self.active_container_image = self.config.container_image

        warm_staged = ""
        cpm_staged = ""
        if probe_res.ok and stage_caches:
            stage_dir = f"{self.remote_root}/stage"
            if self.config.warm_cache_nfs.strip():
                warm_dst = f"{stage_dir}/{posixpath.basename(self.config.warm_cache_nfs)}"
                if self.config.storage_mode == "shared_fs":
                    warm_cmd = [
                        "bash",
                        "-c",
                        f"mkdir -p {shlex.quote(stage_dir)} && "
                        f"cp -f {shlex.quote(self.config.warm_cache_nfs)} {shlex.quote(warm_dst)}",
                    ]
                else:
                    warm_cmd = self.build_sbcast_command(
                        self.config.warm_cache_nfs,
                        warm_dst,
                        force=True,
                        timeout_s=300,
                    )
                warm_res = self._run_remote(warm_cmd, timeout_s=360)
                if warm_res.ok:
                    warm_staged = warm_dst
                else:
                    errors.append(
                        f"stage warm cache failed (rc={warm_res.returncode}): "
                        f"{warm_res.stderr.strip() or warm_res.stdout.strip()}"
                    )
            if self.config.cpm_cache_nfs.strip():
                cpm_dst = f"{stage_dir}/{posixpath.basename(self.config.cpm_cache_nfs)}"
                if self.config.storage_mode == "shared_fs":
                    cpm_cmd = [
                        "bash",
                        "-c",
                        f"mkdir -p {shlex.quote(stage_dir)} && "
                        f"cp -f {shlex.quote(self.config.cpm_cache_nfs)} {shlex.quote(cpm_dst)}",
                    ]
                else:
                    cpm_cmd = self.build_sbcast_command(
                        self.config.cpm_cache_nfs,
                        cpm_dst,
                        force=True,
                        timeout_s=180,
                    )
                cpm_res = self._run_remote(cpm_cmd, timeout_s=240)
                if cpm_res.ok:
                    cpm_staged = cpm_dst
                else:
                    errors.append(
                        f"stage CPM cache failed (rc={cpm_res.returncode}): "
                        f"{cpm_res.stderr.strip() or cpm_res.stdout.strip()}"
                    )

        ok = (
            not errors
            and probe_res.ok
            and gpu_count >= target_gpus
            and (expected_shards == 0 or (shards_present >= expected_shards and not missing_files))
            and (not needs_image or image_present)
        )
        return NodePreflightReport(
            ok=ok,
            lease_job_id=self.config.lease_job_id,
            hostname=hostname,
            gpu_count=gpu_count,
            gpu_lines=tuple(gpu_lines),
            models_dir=self.config.models_dir_remote,
            model_shards_present=shards_present,
            model_shards_expected=expected_shards,
            missing_model_files=tuple(missing_files),
            container_image=resolved_image,
            container_image_present=image_present,
            container_image_staged=image_staged,
            warm_cache_staged_path=warm_staged,
            cpm_cache_staged_path=cpm_staged,
            errors=tuple(errors),
        )

    def _render_sqsh_verify_script(self, staged_sqsh: str) -> str:
        lines = [
            "set -euo pipefail",
            f"test -s {shlex.quote(staged_sqsh)}",
        ]
        if self.config.golden_sqsh_sha256.strip():
            expected = self.config.golden_sqsh_sha256.strip()
            lines.append(f"echo {shlex.quote(f'{expected}  {staged_sqsh}')} | sha256sum -c")
        return "\n".join(lines)

    # ------------------------------------------------------------ 2. stage_source_commit
    def stage_source_commit(
        self,
        local_repo: Path | str,
        commit_sha: str,
        *,
        nfs_stage_dir: Path | None = None,
    ) -> str:
        """Archive ``commit_sha`` locally and stage to ``<remote_root>/src/<short_sha>``.

        - In ``shared_fs`` mode: streams ``tar.gz`` over stdin directly into the shared
          filesystem on the login node (zero ``sbcast``, zero VM-shared NFS needed).
        - In ``node_local`` mode: writes archive under ``nfs_stage_dir`` and ``sbcast --force``
          transfers it to compute node local storage with SHA-256 verification.
        """
        repo = Path(local_repo)
        if not repo.is_dir():
            raise ValueError(f"local_repo does not exist or is not a directory: {repo}")
        ref = commit_sha.strip()
        if not ref:
            raise ValueError("commit_sha must be non-empty")

        rev_proc = subprocess.run(
            [
                "git",
                "--no-optional-locks",
                "-C",
                str(repo),
                "rev-parse",
                "--verify",
                f"{ref}^{{commit}}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if rev_proc.returncode != 0 or not rev_proc.stdout.strip():
            raise RuntimeError(
                f"failed to resolve commit {commit_sha!r} in {repo}: {rev_proc.stderr.strip()}"
            )
        full_sha = rev_proc.stdout.strip()
        short_sha = full_sha[:10]
        remote_src_dir = f"{self.remote_root}/src/{short_sha}"
        self._assert_not_protected(remote_src_dir)

        if self.config.storage_mode == "shared_fs":
            arc_bin = subprocess.run(
                [
                    "git",
                    "--no-optional-locks",
                    "-C",
                    str(repo),
                    "archive",
                    "--format=tar.gz",
                    full_sha,
                ],
                capture_output=True,
                check=False,
            )
            if arc_bin.returncode != 0 or not arc_bin.stdout:
                err_txt = arc_bin.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"git archive failed for {full_sha} in {repo}: {err_txt}")
            tar_bytes = arc_bin.stdout
            if self._runner_has_stdin:
                unpack_cmd = (
                    "set -euo pipefail; "
                    f"rm -rf {shlex.quote(remote_src_dir)}; "
                    f"mkdir -p {shlex.quote(remote_src_dir)}; "
                    f"tar -xzf - -C {shlex.quote(remote_src_dir)}; "
                    f"printf '%s\\n' {shlex.quote(full_sha)} > "
                    f"{shlex.quote(remote_src_dir + '/.staged_commit_sha')}"
                )
                stream_res = self._run_remote(
                    ["bash", "-c", unpack_cmd],
                    timeout_s=600,
                    stdin_bytes=tar_bytes,
                )
            else:
                encoded = base64.b64encode(tar_bytes).decode("ascii")
                unpack_cmd = (
                    "set -euo pipefail; "
                    f"rm -rf {shlex.quote(remote_src_dir)}; "
                    f"mkdir -p {shlex.quote(remote_src_dir)}; "
                    f"printf '%s' {shlex.quote(encoded)} | base64 -d | "
                    f"tar -xzf - -C {shlex.quote(remote_src_dir)}; "
                    f"printf '%s\\n' {shlex.quote(full_sha)} > "
                    f"{shlex.quote(remote_src_dir + '/.staged_commit_sha')}"
                )
                stream_res = self._run_remote(["bash", "-c", unpack_cmd], timeout_s=600)
            if not stream_res.ok:
                raise RuntimeError(
                    f"failed to stream commit {short_sha} to shared_fs {remote_src_dir} "
                    f"(rc={stream_res.returncode}): "
                    f"{stream_res.stderr.strip() or stream_res.stdout.strip()}"
                )
            self.active_src_remote_dir = remote_src_dir
            return remote_src_dir

        if nfs_stage_dir is None:
            raise ValueError("nfs_stage_dir is required in node_local storage_mode")
        stage_dir = _validate_nfs_stage_dir(
            nfs_stage_dir,
            forbidden_prefixes=self.config.forbidden_stage_prefixes,
        )
        stage_dir.mkdir(parents=True, exist_ok=True)

        tar_path = stage_dir / f"src-{short_sha}.tar.gz"
        tmp_tar = stage_dir / f".src-{short_sha}.{uuid.uuid4().hex[:8]}.tar.gz.tmp"
        try:
            arc_proc = subprocess.run(
                [
                    "git",
                    "--no-optional-locks",
                    "-C",
                    str(repo),
                    "archive",
                    "--format=tar.gz",
                    "-o",
                    str(tmp_tar),
                    full_sha,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if arc_proc.returncode != 0 or not tmp_tar.is_file() or tmp_tar.stat().st_size == 0:
                raise RuntimeError(
                    f"git archive failed for {full_sha} in {repo}: {arc_proc.stderr.strip()}"
                )
            os.replace(tmp_tar, tar_path)
        finally:
            tmp_tar.unlink(missing_ok=True)

        tar_sha256 = _sha256_file(tar_path)
        remote_stage_dir = f"{self.remote_root}/stage"
        remote_tar = f"{remote_stage_dir}/src-{short_sha}.tar.gz"
        self._assert_not_protected(remote_stage_dir)
        self._assert_not_protected(remote_tar)

        prep_res = self._run_remote(
            self.build_srun_prefix(container=False)
            + ["bash", "-c", f"mkdir -p {shlex.quote(remote_stage_dir)}"],
            timeout_s=60,
        )
        if not prep_res.ok:
            raise RuntimeError(
                f"failed to prepare remote stage dir {remote_stage_dir}: "
                f"{prep_res.stderr.strip() or prep_res.stdout.strip()}"
            )

        cast_res = self._run_remote(
            self.build_sbcast_command(tar_path, remote_tar, force=True, timeout_s=600),
            timeout_s=660,
        )
        if not cast_res.ok:
            raise RuntimeError(
                f"sbcast failed for {tar_path} -> {remote_tar} (rc={cast_res.returncode}): "
                f"{cast_res.stderr.strip() or cast_res.stdout.strip()}"
            )

        unpack_script = "\n".join(
            [
                "set -euo pipefail",
                f"echo {shlex.quote(f'{tar_sha256}  {remote_tar}')} | sha256sum -c",
                f"rm -rf {shlex.quote(remote_src_dir)}",
                f"mkdir -p {shlex.quote(remote_src_dir)}",
                f"tar -xzf {shlex.quote(remote_tar)} -C {shlex.quote(remote_src_dir)}",
                f"printf '%s\\n' {shlex.quote(full_sha)} > "
                f"{shlex.quote(remote_src_dir + '/.staged_commit_sha')}",
            ]
        )
        unpack_res = self._run_remote(
            self.build_srun_prefix(container=False) + ["bash", "-c", unpack_script],
            timeout_s=300,
        )
        if not unpack_res.ok:
            raise RuntimeError(
                f"failed to unpack {remote_tar} -> {remote_src_dir} (rc={unpack_res.returncode}): "
                f"{unpack_res.stderr.strip() or unpack_res.stdout.strip()}"
            )

        self.active_src_remote_dir = remote_src_dir
        return remote_src_dir

    # ------------------------------------------------------------------ 3. build_release
    def build_release(
        self,
        src_remote_dir: str,
        *,
        cuda_architectures: str | None = None,
        gpus: int = 1,
        timeout_s: int = 2400,
        job_count: int = 120,
        editable_install: bool = False,
        required_artifacts: Sequence[str] | None = None,
        extra_build_args: Sequence[str] | None = None,
    ) -> RemoteCommandResult:
        """Run an incremental ``-O3`` Release build inside the compute container.

        Always enforces ``gpus >= 1`` (never ``--gres=none``), enforces
        ``FAST_BUILD=OFF`` and ``-O3``, optionally mounts a pre-staged CPM cmake cache,
        reuses ``config.resolved_build_root``, forwards ``extra_build_args``, and verifies
        required shared libraries plus source import resolution.
        """
        if gpus < 1:
            raise ValueError(f"build_release requires gpus >= 1 (never --gres=none), got {gpus}")
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s}")
        if job_count < 1:
            raise ValueError(f"job_count must be >= 1, got {job_count}")
        _validate_compute_host_path(
            src_remote_dir,
            label="src_remote_dir",
            forbidden_prefixes=self.config.forbidden_compute_mount_prefixes,
        )
        self._assert_not_protected(src_remote_dir)

        raw_arch = (
            cuda_architectures if cuda_architectures is not None else self.config.cuda_architectures
        )
        arch = _normalize_cuda_arch(raw_arch) if raw_arch.strip() else ""
        build_tag = f"sm{arch}-release" if arch else "release"
        build_root = f"{self.config.resolved_build_root}/{build_tag}"
        self._assert_not_protected(build_root)

        env_lines = _render_env_exports(self.config.effective_env())
        build_args = [
            self.config.python,
            "scripts/build_wheel.py",
            "--no-venv",
            "--yes",
            "--build_type",
            "Release",
        ]
        if arch:
            build_args.extend(["--cuda_architectures", arch])
        build_args.extend(
            [
                "--skip_building_wheel",
                "--skip-stubs",
                "--build_root",
                build_root,
                "--job_count",
                str(int(job_count)),
                "--extra-cmake-vars",
                "FAST_BUILD=OFF",
                "--extra-cmake-vars",
                "CMAKE_CXX_FLAGS_RELEASE=-O3",
            ]
        )
        combined_extra_build = [
            *self.config.extra_build_args,
            *(str(a) for a in (extra_build_args or ()) if str(a).strip()),
        ]
        build_args.extend(combined_extra_build)
        if editable_install:
            build_args.append("--install")

        repo_workdir = self.config.container_repo_path.strip() or DEFAULT_REMOTE_WORKDIR
        import_probe = (
            "import os, tensorrt_llm; "
            "p = os.path.realpath(tensorrt_llm.__file__); "
            f"assert p.startswith({(repo_workdir + '/tensorrt_llm')!r}), "
            "f'unexpected import: {p}'; "
            "print('EDITABLE_IMPORT_OK=' + p)"
        )
        cmake_cache = f"{build_root}/cpp-build/CMakeCache.txt"
        artifacts_to_check = tuple(
            required_artifacts
            if required_artifacts is not None
            else self.config.required_build_artifacts
        )

        script_lines = [
            "set -euo pipefail",
            *env_lines,
            f"mkdir -p {shlex.quote(build_root)}",
        ]
        extra_mounts: list[str] = []
        if self.config.cpm_cache_nfs.strip():
            cpm_name = posixpath.basename(self.config.cpm_cache_nfs)
            cpm_staged = f"{self.remote_root}/stage/{cpm_name}"
            cpm_container_mount = f"/mnt/cpm/{cpm_name}"
            cpm_dst = f"{build_root}/cpp-build/ucxx/build/cmake/{cpm_name}"
            extra_mounts.append(f"{cpm_staged}:{cpm_container_mount}:ro")
            script_lines.extend(
                [
                    f"mkdir -p {shlex.quote(posixpath.dirname(cpm_dst))}",
                    (
                        f"if [ -f {shlex.quote(cpm_container_mount)} ]; then "
                        f"cp -p {shlex.quote(cpm_container_mount)} {shlex.quote(cpm_dst)}; "
                        f"elif [ -f {shlex.quote(cpm_staged)} ]; then "
                        f"cp -p {shlex.quote(cpm_staged)} {shlex.quote(cpm_dst)}; fi"
                    ),
                ]
            )
            if self.config.cpm_cache_md5.strip():
                md5 = self.config.cpm_cache_md5.strip()
                script_lines.append(
                    f"if [ -f {shlex.quote(cpm_dst)} ]; then "
                    f"echo {shlex.quote(f'{md5}  {cpm_dst}')} | md5sum -c; fi"
                )

        script_lines.extend(
            [
                f"cd {shlex.quote(repo_workdir)}",
                shlex.join(build_args),
                (
                    f"if [ -f {shlex.quote(cmake_cache)} ] && "
                    f'grep -q "^FAST_BUILD:BOOL=ON" {shlex.quote(cmake_cache)}; then '
                    'echo "ERROR: FAST_BUILD must be OFF for Release build" >&2; exit 1; fi'
                ),
            ]
        )
        result_artifacts: dict[str, str] = {
            "src_remote_dir": src_remote_dir,
            "build_root": build_root,
        }
        for rel_art in artifacts_to_check:
            rel_clean = rel_art.lstrip("/")
            container_art = f"{repo_workdir}/{rel_clean}"
            script_lines.append(f"test -s {shlex.quote(container_art)}")
            key = Path(rel_clean).stem
            result_artifacts[key] = f"{src_remote_dir.rstrip('/')}/{rel_clean}"
        script_lines.append(
            f"PYTHONPATH={shlex.quote(repo_workdir)} "
            f"{shlex.quote(self.config.python)} -c {shlex.quote(import_probe)}"
        )
        if artifacts_to_check:
            first_art = f"{repo_workdir}/{artifacts_to_check[0].lstrip('/')}"
            script_lines.append(f"echo BUILD_VERIFIED_SO={shlex.quote(first_art)}")

        cmd = self.build_srun_prefix(
            gpus=gpus,
            container=True,
            workdir=repo_workdir,
            src_remote_dir=src_remote_dir,
            extra_mounts=tuple(extra_mounts),
        ) + ["bash", "-c", "\n".join(script_lines)]

        res = self._run_remote(cmd, timeout_s=timeout_s, idempotent=False)
        detail = (
            f"Release build ({build_tag}) succeeded for {src_remote_dir}"
            if res.ok
            else f"Release build ({build_tag}) failed (rc={res.returncode}): "
            f"{res.stderr.strip() or res.stdout.strip()[:400]}"
        )
        return RemoteCommandResult(
            argv=res.argv,
            returncode=res.returncode,
            stdout=res.stdout,
            stderr=res.stderr,
            duration_s=res.duration_s,
            detail=detail,
            artifacts=result_artifacts,
        )

    # ------------------------------------------------------- 4. submit_job & poll_job
    def submit_job(
        self,
        job_id: str,
        command: str,
        *,
        gpus: int = 4,
        workdir: str = DEFAULT_REMOTE_WORKDIR,
        extra_env: Mapping[str, str] | None = None,
        src_remote_dir: str | None = None,
        spool: str | None = None,
        extra_mounts: Sequence[str] = (),
        wall_s: float | int | str | None = None,
    ) -> RemoteJobHandle:
        """Queue/launch a remote GPU job.

        - In ``shared_fs`` mode: writes/reads the shared spool directly via the login
          node (no ``srun --overlap`` for staging) and, if a live ``session_spool``
          watcher exists on ``spool_dir``, dispatches via ``spoolctl launch`` (or
          atomic ``pending/<job_id>.sh`` enqueue) for GPU mutual exclusion and
          ``resolvehook`` provenance; otherwise falls back to detached container ``srun``.
        - In ``node_local`` mode: stages ``<spool>/jobs/<job_id>.sh`` via ``srun``
          and launches detached inside the container with guaranteed spool bind mount.
        """
        safe_id = _validate_job_id(job_id)
        if not command or not command.strip():
            raise ValueError("command must be non-empty")
        if gpus < 1:
            raise ValueError(f"submit_job requires gpus >= 1 (never --gres=none), got {gpus}")

        spool_dir = (spool.strip() if spool and spool.strip() else self.default_spool_dir).rstrip(
            "/"
        )
        _validate_compute_host_path(
            spool_dir,
            label="spool_dir",
            forbidden_prefixes=self.config.forbidden_compute_mount_prefixes,
        )
        self._assert_not_protected(spool_dir)

        script_path = f"{spool_dir}/jobs/{safe_id}.sh"
        log_path = f"{spool_dir}/logs/{safe_id}.log"
        rc_path = f"{spool_dir}/done/{safe_id}.rc"
        pid_path = f"{spool_dir}/running/{safe_id}.pid"
        self._assert_not_protected(script_path)

        effective_src = (
            src_remote_dir.strip()
            if src_remote_dir and src_remote_dir.strip()
            else self.active_src_remote_dir
        ) or None
        merged_env = self.config.effective_env(extra_env)
        env_lines = _render_env_exports_with_pythonpath(
            merged_env,
            prepend_pythonpath=workdir,
        )
        setup_lines = [line for line in self.config.setup if line.strip()]
        wall_token = str(_normalize_wall_s(wall_s)) if wall_s is not None else ""

        if self.config.storage_mode == "shared_fs":
            token = uuid.uuid4().hex
            spool_tree = effective_src or workdir
            header_tokens = [f"gpus={int(gpus)}", f"token={token}", f"tree={spool_tree}"]
            if wall_token:
                header_tokens.append(f"wall={wall_token}")
            spool_job_lines = [
                "#!/bin/bash",
                "set -u",
                "#spool: " + " ".join(header_tokens),
                f"cd {shlex.quote(workdir)} || exit 1",
                *env_lines,
                *setup_lines,
                command.rstrip(),
            ]
            spool_job_encoded = base64.b64encode(
                ("\n".join(spool_job_lines) + "\n").encode("utf-8")
            ).decode("ascii")
            pending_path = f"{spool_dir}/pending/{safe_id}.sh"
            spoolctl_bin = self.config.remote_spoolctl_path.strip()

            watcher_probe_lines = [
                "set -euo pipefail",
                "has_watcher=0",
                f"if [ -d {shlex.quote(spool_dir + '/watchers')} ] && "
                f"ls {shlex.quote(spool_dir + '/watchers')}/*.json >/dev/null 2>&1; then has_watcher=1; "
                f"elif [ -f {shlex.quote(spool_dir + '/status.json')} ]; then has_watcher=1; fi",
                'if [ "$has_watcher" -eq 1 ]; then',
            ]
            if spoolctl_bin:
                spoolctl_argv = [
                    "env",
                    f"SPOOL={spool_dir}",
                    self.config.python,
                    spoolctl_bin,
                    "launch",
                    "--gpus",
                    str(int(gpus)),
                    "--tree",
                    spool_tree,
                ]
                if wall_token:
                    spoolctl_argv.extend(["--wall", wall_token])
                spoolctl_cmd_body = (
                    "\n".join([*setup_lines, command.rstrip()]) if setup_lines else command.rstrip()
                )
                spoolctl_argv.extend([safe_id, spoolctl_cmd_body])
                launch_cmd_str = shlex.join(spoolctl_argv)
                watcher_probe_lines.extend(
                    [
                        f"  if [ -f {shlex.quote(spoolctl_bin)} ]; then",
                        f"    {launch_cmd_str}",
                        '    echo "DISPATCH=SPOOLCTL"',
                        "    exit 0",
                        "  fi",
                    ]
                )
            watcher_probe_lines.extend(
                [
                    (
                        f"  mkdir -p {shlex.quote(spool_dir + '/pending')} "
                        f"{shlex.quote(spool_dir + '/running')} "
                        f"{shlex.quote(spool_dir + '/done')} "
                        f"{shlex.quote(spool_dir + '/logs')}"
                    ),
                    f"  rm -f {shlex.quote(rc_path)} {shlex.quote(pid_path)}",
                    f"  tmp_sh={shlex.quote(pending_path)}.tmp.$$",
                    f"  printf '%s' {shlex.quote(spool_job_encoded)} | base64 -d > \"$tmp_sh\"",
                    '  chmod 0755 "$tmp_sh"',
                    f'  mv -f "$tmp_sh" {shlex.quote(pending_path)}',
                    '  echo "DISPATCH=PENDING"',
                    "else",
                    '  echo "DISPATCH=NO_WATCHER"',
                    "fi",
                ]
            )
            dispatch_res = self._run_remote(
                ["bash", "-c", "\n".join(watcher_probe_lines)],
                timeout_s=60,
            )
            if not dispatch_res.ok:
                raise RuntimeError(
                    f"failed to dispatch shared_fs job {safe_id} (rc={dispatch_res.returncode}): "
                    f"{dispatch_res.stderr.strip() or dispatch_res.stdout.strip()}"
                )
            dispatched_via_watcher = any(
                line.strip() in ("DISPATCH=SPOOLCTL", "DISPATCH=PENDING")
                for line in dispatch_res.stdout.splitlines()
            )
            if dispatched_via_watcher:
                launch_tuple = (
                    (
                        "spoolctl",
                        "launch",
                        "--spool",
                        spool_dir,
                        "--gpus",
                        str(int(gpus)),
                        "--tree",
                        spool_tree,
                        safe_id,
                    )
                    if any(
                        line.strip() == "DISPATCH=SPOOLCTL"
                        for line in dispatch_res.stdout.splitlines()
                    )
                    else ("spoolctl", "launch", "--spool", spool_dir, safe_id)
                )
                handle = RemoteJobHandle(
                    job_id=safe_id,
                    lease_job_id=self.config.lease_job_id,
                    gpus=gpus,
                    workdir=workdir,
                    script_path=pending_path,
                    log_path=log_path,
                    rc_path=rc_path,
                    spool_dir=spool_dir,
                    launch_command=launch_tuple,
                )
                self._submitted_jobs[safe_id] = handle
                return handle

        wrapper_lines = [
            "#!/usr/bin/env bash",
            "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
            "# SPDX-License-Identifier: Apache-2.0",
            "set -uo pipefail",
            *env_lines,
            *setup_lines,
            (
                f"mkdir -p {shlex.quote(spool_dir + '/jobs')} "
                f"{shlex.quote(spool_dir + '/running')} "
                f"{shlex.quote(spool_dir + '/done')} "
                f"{shlex.quote(spool_dir + '/logs')}"
            ),
            f"RC_PATH={shlex.quote(rc_path)}",
            f"PID_PATH={shlex.quote(pid_path)}",
            f"LOG_PATH={shlex.quote(log_path)}",
            'echo "$$" > "$PID_PATH"',
            "_write_rc_atomic() {",
            '  local code="$1"',
            '  local tmp="${RC_PATH}.tmp.$$"',
            '  printf "%s\\n" "$code" > "$tmp"',
            '  mv -f "$tmp" "$RC_PATH"',
            '  rm -f "$PID_PATH"',
            "}",
            '_on_exit() { local code=$?; [ -f "$RC_PATH" ] || _write_rc_atomic "$code"; }',
            "trap _on_exit EXIT",
            f"cd {shlex.quote(workdir)}",
            "_job_rc=0",
            "(",
            "  set -euo pipefail",
            command.rstrip(),
            ') > "$LOG_PATH" 2>&1 || _job_rc=$?',
            '_write_rc_atomic "$_job_rc"',
            'exit "$_job_rc"',
        ]
        wrapper_text = "\n".join(wrapper_lines) + "\n"
        encoded = base64.b64encode(wrapper_text.encode("utf-8")).decode("ascii")

        write_script = "\n".join(
            [
                "set -euo pipefail",
                (
                    f"mkdir -p {shlex.quote(spool_dir + '/jobs')} "
                    f"{shlex.quote(spool_dir + '/running')} "
                    f"{shlex.quote(spool_dir + '/done')} "
                    f"{shlex.quote(spool_dir + '/logs')}"
                ),
                f"rm -f {shlex.quote(rc_path)} {shlex.quote(pid_path)}",
                f"tmp_sh={shlex.quote(script_path)}.tmp.$$",
                f"printf '%s' {shlex.quote(encoded)} | base64 -d > \"$tmp_sh\"",
                'chmod 0755 "$tmp_sh"',
                f'mv -f "$tmp_sh" {shlex.quote(script_path)}',
            ]
        )
        if self.config.storage_mode == "shared_fs":
            stage_res = self._run_remote(["bash", "-c", write_script], timeout_s=60)
        else:
            stage_res = self._run_remote(
                self.build_srun_prefix(container=False) + ["bash", "-c", write_script],
                timeout_s=60,
            )
        if not stage_res.ok:
            raise RuntimeError(
                f"failed to write remote job script {script_path} (rc={stage_res.returncode}): "
                f"{stage_res.stderr.strip() or stage_res.stdout.strip()}"
            )

        all_extra_mounts = list(extra_mounts)
        existing_mounts = self.config.resolved_mounts(
            src_remote_dir=effective_src,
            extra_mounts=tuple(all_extra_mounts),
        )
        if not _mounts_cover_writable(existing_mounts, spool_dir):
            all_extra_mounts.append(f"{spool_dir}:{spool_dir}")

        container_srun = self.build_srun_prefix(
            gpus=gpus,
            container=True,
            workdir=workdir,
            src_remote_dir=effective_src,
            extra_mounts=tuple(all_extra_mounts),
        ) + ["bash", script_path]

        if self.config.storage_mode == "shared_fs":
            fallback_rc_cmd = [
                "bash",
                "-c",
                (
                    f"if [ ! -f {shlex.quote(rc_path)} ]; then "
                    f"mkdir -p {shlex.quote(spool_dir + '/done')}; "
                    f'printf "%s\\n" "$1" > {shlex.quote(rc_path)}.tmp.$$; '
                    f"mv -f {shlex.quote(rc_path)}.tmp.$$ {shlex.quote(rc_path)}; "
                    f"rm -f {shlex.quote(pid_path)}; fi"
                ),
                "_",
                "$srun_rc",
            ]
        else:
            fallback_rc_cmd = self.build_srun_prefix(container=False) + [
                "bash",
                "-c",
                (
                    f"if [ ! -f {shlex.quote(rc_path)} ]; then "
                    f"mkdir -p {shlex.quote(spool_dir + '/done')}; "
                    f'printf "%s\\n" "$1" > {shlex.quote(rc_path)}.tmp.$$; '
                    f"mv -f {shlex.quote(rc_path)}.tmp.$$ {shlex.quote(rc_path)}; "
                    f"rm -f {shlex.quote(pid_path)}; fi"
                ),
                "_",
                "$srun_rc",
            ]
        detached_inner = (
            f"{shlex.join(container_srun)}; srun_rc=$?; "
            f'if [ "$srun_rc" -ne 0 ]; then '
            f'{shlex.join(fallback_rc_cmd[:-1])} "$srun_rc" || true; fi'
        )
        launch_shell = (
            "if command -v setsid >/dev/null 2>&1; then "
            f"setsid nohup bash -c {shlex.quote(detached_inner)} </dev/null >/dev/null 2>&1 & echo $!; "
            "else "
            f"nohup bash -c {shlex.quote(detached_inner)} </dev/null >/dev/null 2>&1 & echo $!; "
            "fi"
        )
        launch_res = self._run_remote(
            ["bash", "-c", launch_shell],
            timeout_s=60,
            idempotent=False,
        )
        if not launch_res.ok:
            raise RuntimeError(
                f"failed to launch detached remote job {safe_id} (rc={launch_res.returncode}): "
                f"{launch_res.stderr.strip() or launch_res.stdout.strip()}"
            )

        handle = RemoteJobHandle(
            job_id=safe_id,
            lease_job_id=self.config.lease_job_id,
            gpus=gpus,
            workdir=workdir,
            script_path=script_path,
            log_path=log_path,
            rc_path=rc_path,
            spool_dir=spool_dir,
            launch_command=tuple(container_srun),
        )
        self._submitted_jobs[safe_id] = handle
        return handle

    def poll_job(
        self,
        task: Any,
        job_id: str,
        spool: str = "",
    ) -> JobPollResult:
        """Non-blocking remote poll compatible with ``PerfOptimizeV2Workflow(spool_executor=...)``."""
        del task  # Accepted for PerfOptimizeV2Workflow._poll_job protocol compatibility.
        safe_id = _validate_job_id(job_id)
        if spool and spool.strip():
            spool_dir = spool.strip().rstrip("/")
        elif safe_id in self._submitted_jobs:
            spool_dir = self._submitted_jobs[safe_id].spool_dir
        else:
            spool_dir = self.default_spool_dir

        rc_path = f"{spool_dir}/done/{safe_id}.rc"
        pid_path = f"{spool_dir}/running/{safe_id}.pid"
        running_sh = f"{spool_dir}/running/{safe_id}.sh"
        pending_sh = f"{spool_dir}/pending/{safe_id}.sh"
        script_path = f"{spool_dir}/jobs/{safe_id}.sh"
        log_path = f"{spool_dir}/logs/{safe_id}.log"

        probe_script = "\n".join(
            [
                "set -euo pipefail",
                f"if [ -f {shlex.quote(rc_path)} ]; then",
                f'  rc_val=$(head -n 1 {shlex.quote(rc_path)} | tr -d "[:space:]")',
                '  if [ -n "$rc_val" ]; then',
                '    echo "STATE=DONE"',
                '    echo "RC=$rc_val"',
                "  else",
                '    echo "STATE=WRITING_RC"',
                "  fi",
                f"elif [ -f {shlex.quote(pid_path)} ] || [ -f {shlex.quote(running_sh)} ]; then",
                '  echo "STATE=RUNNING"',
                f"elif [ -f {shlex.quote(pending_sh)} ] || [ -f {shlex.quote(script_path)} ]; then",
                '  echo "STATE=PENDING"',
                "else",
                '  echo "STATE=UNKNOWN"',
                "fi",
            ]
        )
        try:
            if self.config.storage_mode == "shared_fs":
                res = self._run_remote(["bash", "-c", probe_script], timeout_s=60, idempotent=True)
            else:
                res = self._run_remote(
                    self.build_srun_prefix(container=False) + ["bash", "-c", probe_script],
                    timeout_s=60,
                    idempotent=True,
                )
        except OSError as exc:
            logger.warning(
                "mount unreachable while polling remote job %s under %s: %s",
                safe_id,
                spool_dir,
                exc,
            )
            return JobPollResult(
                done=False,
                rc=None,
                detail=f"mount unreachable: {exc}",
            )
        if not res.ok:
            return JobPollResult(
                done=False,
                rc=None,
                detail=(
                    f"transient poll error for remote job {safe_id!r} (rc={res.returncode}): "
                    f"{res.stderr.strip() or res.stdout.strip()}"
                ),
            )

        state = "UNKNOWN"
        rc_token = ""
        for raw_line in res.stdout.splitlines():
            line = raw_line.strip()
            if line.startswith("STATE="):
                state = line.split("=", 1)[1].strip()
            elif line.startswith("RC="):
                rc_token = line.split("=", 1)[1].strip()

        if state == "DONE":
            try:
                parsed_rc = int(rc_token)
            except ValueError:
                return JobPollResult(
                    done=False,
                    rc=None,
                    detail=f"remote job {safe_id!r} rc file unreadable ({rc_token!r})",
                )
            return JobPollResult(
                done=True,
                rc=parsed_rc,
                detail=f"remote job {safe_id!r} finished rc={parsed_rc} (log={log_path})",
            )

        return JobPollResult(
            done=False,
            rc=None,
            detail=f"remote job {safe_id!r} not finished ({state.lower()}; log={log_path})",
        )

    # ------------------------------------------------------------------ 5. fetch_artifacts
    def fetch_artifacts(
        self,
        remote_dir: str,
        local_dir: Path,
        *,
        nfs_stage_dir: Path | None = None,
        timeout_s: int = 600,
        keep_archive: bool = False,
    ) -> Path:
        """Fetch ``remote_dir`` artifacts into ``local_dir`` with safe extraction.

        - In ``shared_fs`` mode: packs ``remote_dir`` directly on the login node and
          streams the tarball over stdout (base64-encoded for text-safe SSH helpers),
          requiring neither ``srun`` nor VM-shared NFS.
        - In ``node_local`` mode: packs ``remote_dir`` via single-node ``srun tar``
          into ``nfs_stage_dir`` and extracts locally.
        """
        _validate_compute_host_path(
            remote_dir,
            label="remote_dir",
            forbidden_prefixes=self.config.forbidden_compute_mount_prefixes,
        )
        dest_dir = Path(local_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        if self.config.storage_mode == "shared_fs":
            pack_cmd = (
                "set -euo pipefail; "
                f"test -d {shlex.quote(remote_dir)}; "
                f'test -n "$(find {shlex.quote(remote_dir)} -mindepth 1 -type f -size +0c -print -quit)"; '
                f"tar -C {shlex.quote(remote_dir)} -czf - . | base64"
            )
            res = self._run_remote(["bash", "-c", pack_cmd], timeout_s=timeout_s, idempotent=True)
            if not res.ok:
                raise RuntimeError(
                    f"failed to stream artifacts from shared_fs {remote_dir} "
                    f"(rc={res.returncode}): {res.stderr.strip() or res.stdout.strip()}"
                )
            b64_payload = "".join(res.stdout.split())
            if not b64_payload:
                raise RuntimeError(f"streamed artifact archive from {remote_dir} was empty")
            try:
                raw_tar_bytes = base64.b64decode(b64_payload, validate=True)
            except ValueError as exc:
                raise RuntimeError(
                    f"invalid base64 artifact stream from {remote_dir}: {exc}"
                ) from exc
            with tempfile.NamedTemporaryFile(
                prefix="perfopt-artifacts-",
                suffix=".tar.gz",
                dir=str(dest_dir),
                delete=False,
            ) as tmp_f:
                tmp_tar_path = Path(tmp_f.name)
                tmp_f.write(raw_tar_bytes)
            try:
                extracted = _safe_extract_tar_gz(tmp_tar_path, dest_dir)
            finally:
                if not keep_archive:
                    tmp_tar_path.unlink(missing_ok=True)
            non_empty = [p for p in extracted if p.is_file() and p.stat().st_size > 0]
            if not non_empty:
                raise RuntimeError(
                    f"fetched artifact archive from {remote_dir} contained no non-empty files"
                )
            return dest_dir

        if nfs_stage_dir is None:
            raise ValueError("nfs_stage_dir is required in node_local storage_mode")
        stage_dir = _validate_nfs_stage_dir(
            nfs_stage_dir,
            forbidden_prefixes=self.config.forbidden_stage_prefixes,
        )
        stage_dir.mkdir(parents=True, exist_ok=True)

        attempt = _new_attempt_tag()
        stage_tar = stage_dir / f"artifacts-{attempt}.tar.gz"
        stage_tar_tmp = stage_dir / f".artifacts-{attempt}.tar.gz.tmp"

        srun_tar = self.build_srun_prefix(container=False) + [
            "bash",
            "-c",
            (
                'set -euo pipefail; test -d "$1"; '
                'test -n "$(find "$1" -mindepth 1 -type f -size +0c -print -quit)"; '
                'tar -C "$1" -czf - .'
            ),
            "_",
            remote_dir,
        ]
        login_shell = (
            "set -euo pipefail; "
            f"mkdir -p {shlex.quote(str(stage_dir))}; "
            f"{shlex.join(srun_tar)} > {shlex.quote(str(stage_tar_tmp))}; "
            f"test -s {shlex.quote(str(stage_tar_tmp))}; "
            f"mv -f {shlex.quote(str(stage_tar_tmp))} {shlex.quote(str(stage_tar))}"
        )
        res = self._run_remote(["bash", "-c", login_shell], timeout_s=timeout_s, idempotent=True)
        if not res.ok:
            stage_tar_tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"failed to fetch artifacts from {remote_dir} (rc={res.returncode}): "
                f"{res.stderr.strip() or res.stdout.strip()}"
            )

        if not stage_tar.is_file() or stage_tar.stat().st_size == 0:
            raise RuntimeError(f"fetched artifact archive is missing or empty at {stage_tar}")

        try:
            extracted = _safe_extract_tar_gz(stage_tar, dest_dir)
        finally:
            if not keep_archive:
                stage_tar.unlink(missing_ok=True)

        non_empty = [p for p in extracted if p.is_file() and p.stat().st_size > 0]
        if not non_empty:
            raise RuntimeError(
                f"fetched artifact archive from {remote_dir} contained no non-empty files"
            )
        return dest_dir

    # ---------------------------------------------- 6. Standard Workflow Execution Methods
    def _stage_bundle_to_remote(
        self,
        files: Mapping[str, bytes],
        remote_dir: str,
        *,
        executable_names: frozenset[str] = frozenset(),
    ) -> None:
        self._assert_not_protected(remote_dir)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for rel_name, payload in sorted(files.items()):
                info = tarfile.TarInfo(name=rel_name)
                info.size = len(payload)
                info.mode = (
                    0o755 if (rel_name in executable_names or rel_name.endswith(".sh")) else 0o644
                )
                tf.addfile(info, io.BytesIO(payload))
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        unpack = (
            "set -euo pipefail; "
            f"mkdir -p {shlex.quote(remote_dir)}; "
            f"printf '%s' {shlex.quote(encoded)} | base64 -d | "
            f"tar -xzf - -C {shlex.quote(remote_dir)}"
        )
        if self.config.storage_mode == "shared_fs":
            res = self._run_remote(["bash", "-c", unpack], timeout_s=120, idempotent=True)
        else:
            res = self._run_remote(
                self.build_srun_prefix(container=False) + ["bash", "-c", unpack],
                timeout_s=120,
                idempotent=True,
            )
        if not res.ok:
            raise RuntimeError(
                f"failed to stage runner bundle into {remote_dir} (rc={res.returncode}): "
                f"{res.stderr.strip() or res.stdout.strip()}"
            )


class MountedSharedSpoolExecutor(_BaseRemoteSpoolExecutor):
    """Mounted shared-FS spool executor driven by ``PERFOPT_MOUNT_MAP``.

    Executes all campaign steps through the container-resident ``session_spool`` protocol
    by reading/writing the shared spool directory over a local POSIX/SSHFS mount:

    - Zero login-node ``sh -c`` calls.
    - Zero ``srun --overlap`` or ``sbcast`` invocations.
    - Zero broker ``job exec`` timeouts or stdout truncation.
    - Stages ``git archive`` tarballs into the mounted directory and unpacks them via a
      lightweight compute-node spool job to avoid SSHFS small-file storms.
    """

    def __init__(
        self,
        config: RemoteSpoolConfig,
        *,
        mount_map: MountPathMapper | str | Mapping[str, str] | None = None,
        spool_dir: str | None = None,
        poll_interval_s: float | None = None,
        job_timeout_s: float = DEFAULT_JOB_TIMEOUT_S,
        lease_spec: LeaseSpec | None = None,
        broker_backend: BrokerLeaseBackend | None = None,
        slurm_runner: LeaseCommandRunner | None = None,
        remote_unpack_on_fuse: bool = True,
        defer_unpack_to_compute: bool | None = None,
        orphan_running_grace_s: float = DEFAULT_ORPHAN_RUNNING_GRACE_S,
        orphan_watcher_stale_s: float = DEFAULT_ORPHAN_WATCHER_STALE_S,
        orphan_reap_min_strikes: int = DEFAULT_ORPHAN_REAP_MIN_STRIKES,
        orphan_missing_grace_s: float = DEFAULT_ORPHAN_MISSING_GRACE_S,
        orphan_missing_min_strikes: int = DEFAULT_ORPHAN_MISSING_MIN_STRIKES,
    ) -> None:
        for attr_name, raw_val in (
            ("orphan_running_grace_s", orphan_running_grace_s),
            ("orphan_watcher_stale_s", orphan_watcher_stale_s),
            ("orphan_missing_grace_s", orphan_missing_grace_s),
        ):
            if (
                isinstance(raw_val, bool)
                or not isinstance(raw_val, (int, float))
                or not math.isfinite(float(raw_val))
                or float(raw_val) < 0.0
            ):
                raise ValueError(
                    f"{attr_name} must be a non-negative finite number, got {raw_val!r}"
                )
        for strike_attr, raw_strikes in (
            ("orphan_reap_min_strikes", orphan_reap_min_strikes),
            ("orphan_missing_min_strikes", orphan_missing_min_strikes),
        ):
            if isinstance(raw_strikes, bool) or not isinstance(raw_strikes, int) or raw_strikes < 1:
                raise ValueError(f"{strike_attr} must be an integer >= 1, got {raw_strikes!r}")
        self.config = config
        if isinstance(mount_map, MountPathMapper):
            self.mount_map = (
                mount_map
                if mount_map
                else (
                    MountPathMapper.from_mapping(config.mount_map)
                    if config.mount_map
                    else mount_map
                )
            )
        elif isinstance(mount_map, str):
            self.mount_map = MountPathMapper.parse(mount_map)
        elif isinstance(mount_map, Mapping):
            self.mount_map = MountPathMapper.from_mapping(mount_map)
        else:
            env_mapper = MountPathMapper.from_env()
            self.mount_map = (
                env_mapper
                if env_mapper
                else (
                    MountPathMapper.from_mapping(config.mount_map)
                    if config.mount_map
                    else env_mapper
                )
            )
        self._spool_dir_override = (spool_dir or "").strip().rstrip("/")
        self.poll_interval_s = max(
            0.0,
            float(config.poll_interval_s if poll_interval_s is None else poll_interval_s),
        )
        self.job_timeout_s = max(1.0, float(job_timeout_s))
        self.active_container_image: str = config.container_image.strip()
        self.active_src_remote_dir: str = (
            config.active_src_remote_dir.strip()
            or _derive_src_remote_dir(config.mounts, config.container_repo_path)
        )
        self.lease_spec = lease_spec
        self.broker_backend = broker_backend
        self.slurm_runner = slurm_runner
        self.remote_unpack_on_fuse = bool(remote_unpack_on_fuse)
        self._defer_unpack_to_compute = (
            bool(defer_unpack_to_compute) if defer_unpack_to_compute is not None else None
        )
        self.orphan_running_grace_s = float(orphan_running_grace_s)
        self.orphan_watcher_stale_s = float(orphan_watcher_stale_s)
        self.orphan_reap_min_strikes = int(orphan_reap_min_strikes)
        self.orphan_missing_grace_s = float(orphan_missing_grace_s)
        self.orphan_missing_min_strikes = int(orphan_missing_min_strikes)
        self._orphan_strike_lock = threading.Lock()
        self._orphan_reap_strikes: dict[tuple[str, str], int] = {}
        self._orphan_missing_strikes: dict[tuple[str, str, str], tuple[int, float]] = {}
        self._deferred_staged_commits: dict[str, dict[str, Any]] = {}
        self._submitted_jobs: dict[str, RemoteJobHandle] = {}
        self._job_tokens: dict[str, str] = {}
        self._last_poll_results: dict[str, JobPollResult] = {}

    @property
    def default_spool_dir(self) -> str:
        """Default remote spool directory watched by the compute container."""
        if self._spool_dir_override:
            return self._spool_dir_override
        return super().default_spool_dir

    def _to_local(self, remote_path: str) -> Path:
        return self.mount_map.to_local(remote_path, strict=bool(self.mount_map))

    def _probe_lease_remaining_s(self, spool: str | None = None) -> float | None:
        spool_dir = (spool.strip() if spool and spool.strip() else self.default_spool_dir).rstrip(
            "/"
        )
        try:
            local_spool = self._to_local(spool_dir)
        except Exception:
            return None
        if not local_spool.is_dir():
            return None
        try:
            health = check_session_ending(local_spool)
        except Exception:
            return None
        if health.state in ("NO_WATCHER", "SESSION_STALE"):
            return None
        return health.remaining_s

    def _resolve_container_path(self, remote_path: str) -> str:
        norm_target = _norm_posix(remote_path)
        matches: list[tuple[int, str, str]] = []
        for raw_mount in self.config.mounts:
            parts = raw_mount.strip().split(":")
            if not parts or not parts[0].strip():
                continue
            src = _norm_posix(parts[0])
            dst = _norm_posix(parts[1]) if len(parts) >= 2 and parts[1].strip() else src
            if _is_under_prefix(norm_target, src):
                matches.append((len(src), src, dst))
        if not matches:
            return norm_target
        _, src, dst = max(matches, key=lambda item: item[0])
        if norm_target == src:
            return dst
        rel = norm_target[len(src.rstrip("/")) + 1 :]
        return f"{dst.rstrip('/')}/{rel}"

    def _resolve_deferred_stage_meta(
        self,
        src_remote_dir: str | None,
        *,
        commit_sha: str = "",
    ) -> dict[str, Any] | None:
        if not src_remote_dir or not src_remote_dir.strip():
            return None
        norm_remote = _norm_posix(src_remote_dir)
        cached = self._deferred_staged_commits.get(norm_remote)
        if isinstance(cached, Mapping):
            return dict(cached)
        try:
            local_src = self._to_local(norm_remote)
        except (OSError, ValueError):
            return None
        stage_dir = local_src.parent
        short_sha = local_src.name
        if not short_sha or not stage_dir.is_dir():
            return None
        remote_stage_dir = posixpath.dirname(norm_remote)
        default_base_remote = self.active_src_remote_dir.strip() or _derive_src_remote_dir(
            self.config.mounts, self.config.container_repo_path
        )
        default_base_container = (
            self._resolve_container_path(default_base_remote)
            if default_base_remote
            else (self.config.container_repo_path.strip() or DEFAULT_REMOTE_WORKDIR)
        )

        for manifest_name, archive_name, mode in (
            (f"delta-{short_sha}.json", f"delta-{short_sha}.tar.gz", "delta"),
            (f"src-{short_sha}.manifest.json", f"src-{short_sha}.tar.gz", "full"),
        ):
            mpath = stage_dir / manifest_name
            apath = stage_dir / archive_name
            if mpath.is_file() and apath.is_file():
                try:
                    loaded = json.loads(mpath.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if isinstance(loaded, dict):
                    loaded.setdefault("mode", mode)
                    loaded.setdefault("stage_remote_dir", remote_stage_dir)
                    loaded.setdefault("target_remote_dir", norm_remote)
                    loaded.setdefault("base_container_dir", default_base_container)
                    loaded.setdefault("link_baseline_artifacts", True)
                    return loaded

        raw_tar = stage_dir / f"src-{short_sha}.tar.gz"
        if raw_tar.is_file() and not local_src.is_dir():
            return {
                "mode": "full",
                "commit_sha": commit_sha.strip(),
                "short_sha": short_sha,
                "stage_remote_dir": remote_stage_dir,
                "target_remote_dir": norm_remote,
                "base_container_dir": default_base_container,
                "link_baseline_artifacts": True,
            }
        return None

    def _compute_stage_unpack_lines_for(
        self,
        src_remote_dir: str | None,
        *,
        commit_sha: str = "",
    ) -> list[str]:
        meta = self._resolve_deferred_stage_meta(src_remote_dir, commit_sha=commit_sha)
        if meta is None or not src_remote_dir:
            return []
        norm_remote = _norm_posix(src_remote_dir)
        remote_stage_dir = str(meta.get("stage_remote_dir") or posixpath.dirname(norm_remote))
        container_stage_dir = self._resolve_container_path(remote_stage_dir)
        container_target_dir = self._resolve_container_path(norm_remote)
        eff_sha = str(meta.get("commit_sha") or commit_sha or "").strip()
        base_container_dir = str(meta.get("base_container_dir") or "").strip()
        if not base_container_dir:
            base_remote = self.active_src_remote_dir.strip() or _derive_src_remote_dir(
                self.config.mounts, self.config.container_repo_path
            )
            base_container_dir = (
                self._resolve_container_path(base_remote)
                if base_remote
                else (self.config.container_repo_path.strip() or DEFAULT_REMOTE_WORKDIR)
            )
        return _render_compute_stage_unpack_lines(
            stage_dir=container_stage_dir,
            target_dir=container_target_dir,
            commit_sha=eff_sha,
            base_container_dir=base_container_dir,
            python_bin=self.config.python,
            link_baseline_artifacts=bool(meta.get("link_baseline_artifacts", True)),
        )

    def _resolve_container_repo_workdir(self, src_remote_dir: str | None) -> str:
        if src_remote_dir and src_remote_dir.strip():
            local_src = self._to_local(src_remote_dir)
            if local_src.is_dir() or self._resolve_deferred_stage_meta(src_remote_dir) is not None:
                return self._resolve_container_path(src_remote_dir)
        return self.config.container_repo_path.strip() or DEFAULT_REMOTE_WORKDIR

    def _resolve_stage_remote_dir(self) -> str:
        candidate = f"{self.remote_root}/stage"
        if not self.config.mounts or _mounts_cover_writable_any_target(
            self.config.mounts, candidate
        ):
            return candidate
        return f"{self.default_spool_dir}/_stage"

    def _has_alive_watcher(self) -> bool:
        try:
            local_spool = self._to_local(self.default_spool_dir)
        except (OSError, ValueError):
            return False
        if not local_spool.is_dir():
            return False
        try:
            health = check_session_ending(local_spool)
        except Exception:
            return False
        return health.state not in ("NO_WATCHER", "SESSION_STALE")

    def _link_baseline_compiled_artifacts(
        self,
        local_staged_dir: Path,
        *,
        remote_staged_dir: str = "",
    ) -> list[str]:
        """Symlink missing pre-built C++/CUDA artifacts from baseline into ``local_staged_dir``."""
        base_remote = self.active_src_remote_dir.strip() or _derive_src_remote_dir(
            self.config.mounts, self.config.container_repo_path
        )
        if not base_remote:
            return []
        if remote_staged_dir and _norm_posix(base_remote) == _norm_posix(remote_staged_dir):
            return []
        try:
            base_local = self._to_local(base_remote)
        except (OSError, ValueError):
            return []
        if not base_local.is_dir():
            return []
        try:
            if base_local.resolve() == local_staged_dir.resolve():
                return []
        except OSError:
            pass

        linked: list[str] = []
        base_prefix = base_remote.rstrip("/")

        def _ensure_symlink(rel_posix: str) -> None:
            dst_local = local_staged_dir / rel_posix
            if dst_local.exists() or dst_local.is_symlink():
                return
            dst_local.parent.mkdir(parents=True, exist_ok=True)
            link_target = self._resolve_container_path(f"{base_prefix}/{rel_posix}")
            os.symlink(link_target, dst_local)
            linked.append(rel_posix)

        def _merge_or_symlink_dir(rel_dir: str) -> None:
            src_dir = base_local / rel_dir
            if not (src_dir.exists() or src_dir.is_symlink()):
                return
            dst_dir = local_staged_dir / rel_dir
            if not (dst_dir.exists() or dst_dir.is_symlink()):
                _ensure_symlink(rel_dir)
                return
            if not src_dir.is_dir() or not dst_dir.is_dir() or dst_dir.is_symlink():
                return
            for entry in sorted(src_dir.iterdir(), key=lambda p: p.name):
                ename = entry.name
                if ename in ("__pycache__", ".git") or ename.endswith((".pyc", ".pyo")):
                    continue
                child_rel = f"{rel_dir}/{ename}"
                child_dst = local_staged_dir / child_rel
                if not (child_dst.exists() or child_dst.is_symlink()):
                    _ensure_symlink(child_rel)
                elif (
                    entry.is_dir()
                    and not entry.is_symlink()
                    and child_dst.is_dir()
                    and not child_dst.is_symlink()
                ):
                    _merge_or_symlink_dir(child_rel)

        for rel_dir in _BASELINE_COMPILED_ARTIFACT_DIRS:
            _merge_or_symlink_dir(rel_dir)

        base_pkg = base_local / "tensorrt_llm"
        if base_pkg.is_dir():
            for entry in sorted(base_pkg.iterdir(), key=lambda p: p.name):
                ename = entry.name
                if entry.is_dir() and not entry.is_symlink():
                    continue
                if ename.endswith((".so", ".pyi")) or ".so." in ename:
                    _ensure_symlink(f"tensorrt_llm/{ename}")

        return linked

    def resource_snapshot(self) -> dict[str, Any]:
        """Return a snapshot compatible with ``PerfOptimizeV2Workflow._resource_snapshot``."""
        return {
            "free_gpus": self.free_gpus(),
            "lease_job_id": self.config.lease_job_id,
            "remote_root": self.remote_root,
            "build_root": self.config.resolved_build_root,
            "spool_dir": self.default_spool_dir,
            "storage_mode": "shared_fs",
            "use_gres": self.config.use_gres,
            "container_image": self.active_container_image,
            "active_src_remote_dir": self.active_src_remote_dir,
            "mount_map": [list(pair) for pair in self.mount_map.entries],
            "executor": "mounted_shared_spool",
            "environment_kind": "slurm_lease_spool",
        }

    def _read_job_log(self, handle: RemoteJobHandle) -> str:
        try:
            log_path = self._to_local(handle.log_path)
            if log_path.is_file():
                return log_path.read_text(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass
        return ""

    def preflight_node(
        self,
        *,
        gpus: int | None = None,
        stage_caches: bool = True,
    ) -> NodePreflightReport:
        """Probe compute node GPUs, checkpoint shards, and image via a spool job."""
        target_gpus = self.config.gpus_per_node if gpus is None else int(gpus)
        if target_gpus < 1:
            raise ValueError(f"preflight gpus must be >= 1, got {target_gpus}")

        manifest_entries = _load_official_model_files(self.config.official_metadata_nfs)
        expected_shards = (
            len(manifest_entries) if manifest_entries else self.config.expected_model_shards
        )

        raw_models_dir = self.config.models_dir_remote.strip()
        container_models_dir = (
            self._resolve_container_path(raw_models_dir) if raw_models_dir else ""
        )
        probe_script = self._render_preflight_script(
            manifest_entries,
            expected_shards,
            in_container=True,
        )
        job_id = _validate_job_id(f"preflight-{uuid.uuid4().hex[:8]}")
        handle = self.submit_job(
            job_id,
            probe_script,
            gpus=target_gpus,
            workdir="",
            wall_s=180,
        )
        polled = self._wait_for_handle(None, handle, timeout_s=min(self.job_timeout_s, 120.0))
        probe_ok = polled.done and polled.rc == 0
        stdout = self._read_job_log(handle)

        hostname = ""
        gpu_lines: list[str] = []
        gpu_count = 0
        shards_present = 0
        missing_files: list[str] = []
        image_present = False
        errors: list[str] = []

        if not probe_ok:
            errors.append(
                f"node preflight spool job failed (rc={polled.rc}): {polled.detail or stdout[:400]}"
            )
        else:
            (
                hostname,
                gpu_lines,
                gpu_count,
                shards_present,
                expected_shards,
                missing_files,
                image_present,
            ) = _parse_preflight_output(stdout, default_expected_shards=expected_shards)
            image_present = True
            if gpu_count < target_gpus:
                errors.append(
                    f"expected at least {target_gpus} GPUs from nvidia-smi, found {gpu_count}"
                )
            if expected_shards > 0 and (shards_present < expected_shards or missing_files):
                errors.append(
                    f"incomplete model checkpoint in {container_models_dir or raw_models_dir}: "
                    f"{shards_present}/{expected_shards} shards present"
                )

        warm_staged = ""
        cpm_staged = ""
        if probe_ok and stage_caches:
            stage_remote = self._resolve_stage_remote_dir()
            stage_local = self._to_local(stage_remote)
            if self.config.warm_cache_nfs.strip():
                src_warm = Path(self.config.warm_cache_nfs)
                warm_dst_remote = f"{stage_remote}/{src_warm.name}"
                try:
                    stage_local.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_warm, stage_local / src_warm.name)
                    warm_staged = warm_dst_remote
                except OSError as exc:
                    errors.append(f"stage warm cache failed: {exc}")
            if self.config.cpm_cache_nfs.strip():
                src_cpm = Path(self.config.cpm_cache_nfs)
                cpm_dst_remote = f"{stage_remote}/{src_cpm.name}"
                try:
                    stage_local.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_cpm, stage_local / src_cpm.name)
                    cpm_staged = cpm_dst_remote
                except OSError as exc:
                    errors.append(f"stage CPM cache failed: {exc}")

        ok = (
            not errors
            and probe_ok
            and gpu_count >= target_gpus
            and (expected_shards == 0 or (shards_present >= expected_shards and not missing_files))
        )
        return NodePreflightReport(
            ok=ok,
            lease_job_id=self.config.lease_job_id,
            hostname=hostname,
            gpu_count=gpu_count,
            gpu_lines=tuple(gpu_lines),
            models_dir=container_models_dir or raw_models_dir,
            model_shards_present=shards_present,
            model_shards_expected=expected_shards,
            missing_model_files=tuple(missing_files),
            container_image=self.config.container_image,
            container_image_present=image_present,
            container_image_staged=False,
            warm_cache_staged_path=warm_staged,
            cpm_cache_staged_path=cpm_staged,
            errors=tuple(errors),
        )

    def stage_source_commit(
        self,
        local_repo: Path | str,
        commit_sha: str,
        *,
        nfs_stage_dir: Path | None = None,
        unpack_timeout_s: float | None = None,
        unpack_via_spool: bool | None = None,
        link_baseline_artifacts: bool = True,
        defer_unpack_to_compute: bool | None = None,
        defer_unpack: bool | None = None,
        base_commit_sha: str | None = None,
    ) -> str:
        """Archive ``commit_sha`` into ``<stage_remote_dir>/<sha12>`` with locking and deferred unpack.

        Uses both in-process and cross-process ``flock`` locking keyed by ``(stage_root, sha12)``
        to eliminate concurrent duplicate staging. On FUSE / network mounts (or when
        ``defer_unpack_to_compute=True``), writes only a single compact delta overlay archive (or
        single full ``.tar.gz``) from the control host and defers fast unpacking to the compute
        node via :func:`_render_compute_stage_unpack_lines`.
        """
        del nfs_stage_dir
        repo = Path(local_repo)
        if not repo.is_dir():
            raise ValueError(f"local_repo does not exist or is not a directory: {repo}")
        ref = commit_sha.strip()
        if not ref:
            raise ValueError("commit_sha must be non-empty")

        rev_proc = subprocess.run(
            [
                "git",
                "--no-optional-locks",
                "-C",
                str(repo),
                "rev-parse",
                "--verify",
                f"{ref}^{{commit}}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if rev_proc.returncode != 0 or not rev_proc.stdout.strip():
            raise RuntimeError(
                f"failed to resolve commit {commit_sha!r} in {repo}: {rev_proc.stderr.strip()}"
            )
        full_sha = rev_proc.stdout.strip()
        short_sha = full_sha[:12]
        remote_stage_dir = self._resolve_stage_remote_dir()
        remote_staged_dir = f"{remote_stage_dir}/{short_sha}"
        remote_tar = f"{remote_stage_dir}/src-{short_sha}.tar.gz"
        self._assert_not_protected(remote_staged_dir)
        self._assert_not_protected(remote_stage_dir)
        self._assert_not_protected(remote_tar)

        local_stage_dir = self._to_local(remote_stage_dir)
        local_staged_dir = self._to_local(remote_staged_dir)
        local_stage_dir.mkdir(parents=True, exist_ok=True)

        explicit_defer = (
            defer_unpack_to_compute if defer_unpack_to_compute is not None else defer_unpack
        )
        if unpack_via_spool is True:
            should_defer = False
        elif explicit_defer is not None:
            should_defer = bool(explicit_defer)
        elif self._defer_unpack_to_compute is not None:
            should_defer = bool(self._defer_unpack_to_compute)
        else:
            should_defer = bool(
                self.remote_unpack_on_fuse and _is_network_or_fuse_mount(local_stage_dir)
            )

        use_spool_unpack = bool(unpack_via_spool is True)

        with _acquire_stage_commit_lock(local_stage_dir, short_sha):
            _cleanup_stale_stage_tmp_entries(
                local_stage_dir,
                short_sha=short_sha,
                holding_lock_for_sha=short_sha,
            )

            sha_marker = local_staged_dir / ".staged_commit_sha"
            if (
                unpack_via_spool is not True
                and local_staged_dir.is_dir()
                and sha_marker.is_file()
                and sha_marker.read_text(encoding="utf-8", errors="replace").strip() == full_sha
            ):
                if link_baseline_artifacts and not should_defer:
                    self._link_baseline_compiled_artifacts(
                        local_staged_dir,
                        remote_staged_dir=remote_staged_dir,
                    )
                return remote_staged_dir

            if should_defer:
                norm_staged = _norm_posix(remote_staged_dir)
                for manifest_name, archive_name, mode in (
                    (f"delta-{short_sha}.json", f"delta-{short_sha}.tar.gz", "delta"),
                    (f"src-{short_sha}.manifest.json", f"src-{short_sha}.tar.gz", "full"),
                ):
                    mpath = local_stage_dir / manifest_name
                    apath = local_stage_dir / archive_name
                    if mpath.is_file() and apath.is_file() and apath.stat().st_size > 0:
                        try:
                            existing_meta = json.loads(mpath.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            existing_meta = None
                        if (
                            isinstance(existing_meta, dict)
                            and str(existing_meta.get("commit_sha") or "").strip() == full_sha
                        ):
                            existing_meta.setdefault("mode", mode)
                            existing_meta.setdefault("stage_remote_dir", remote_stage_dir)
                            existing_meta.setdefault("target_remote_dir", norm_staged)
                            existing_meta.setdefault(
                                "link_baseline_artifacts", bool(link_baseline_artifacts)
                            )
                            self._deferred_staged_commits[norm_staged] = existing_meta
                            return remote_staged_dir

                base_remote = self.active_src_remote_dir.strip() or _derive_src_remote_dir(
                    self.config.mounts, self.config.container_repo_path
                )
                base_container_dir = (
                    self._resolve_container_path(base_remote)
                    if base_remote
                    else (self.config.container_repo_path.strip() or DEFAULT_REMOTE_WORKDIR)
                )
                resolved_base_sha = (base_commit_sha or "").strip()
                if not resolved_base_sha and base_remote:
                    try:
                        base_local = self._to_local(base_remote)
                        if base_local.is_dir():
                            resolved_base_sha = _read_local_base_commit_sha(base_local)
                    except (OSError, ValueError):
                        resolved_base_sha = ""

                delta_spec: tuple[list[str], list[str]] | None = None
                if resolved_base_sha and base_remote and _norm_posix(base_remote) != norm_staged:
                    delta_spec = _compute_git_delta_files(
                        repo,
                        resolved_base_sha,
                        full_sha,
                        max_changed_files=_DELTA_MAX_CHANGED_FILES,
                    )

                with tempfile.TemporaryDirectory(
                    prefix=f"perfopt-stage-{short_sha}-"
                ) as local_tmp_str:
                    local_tmp_dir = Path(local_tmp_str)
                    if delta_spec is not None:
                        changed_files, deleted_files = delta_spec
                        local_delta_tar = local_tmp_dir / f"delta-{short_sha}.tar.gz"
                        delta_ok = False
                        if changed_files:
                            arc_delta = subprocess.run(
                                [
                                    "git",
                                    "--no-optional-locks",
                                    "-C",
                                    str(repo),
                                    "archive",
                                    "--format=tar.gz",
                                    "-o",
                                    str(local_delta_tar),
                                    full_sha,
                                    "--",
                                    *changed_files,
                                ],
                                capture_output=True,
                                text=True,
                                check=False,
                            )
                            delta_ok = (
                                arc_delta.returncode == 0
                                and local_delta_tar.is_file()
                                and local_delta_tar.stat().st_size > 0
                            )
                        else:
                            with tarfile.open(local_delta_tar, "w:gz"):
                                pass
                            delta_ok = (
                                local_delta_tar.is_file() and local_delta_tar.stat().st_size > 0
                            )

                        if delta_ok:
                            delta_sha256 = _sha256_file(local_delta_tar)
                            remote_delta_tar = local_stage_dir / f"delta-{short_sha}.tar.gz"
                            _copy_file_atomic_stream(local_delta_tar, remote_delta_tar)
                            delta_manifest: dict[str, Any] = {
                                "mode": "delta",
                                "commit_sha": full_sha,
                                "short_sha": short_sha,
                                "base_commit_sha": resolved_base_sha,
                                "base_container_dir": base_container_dir,
                                "stage_remote_dir": remote_stage_dir,
                                "target_remote_dir": norm_staged,
                                "archive_name": f"delta-{short_sha}.tar.gz",
                                "archive_sha256": delta_sha256,
                                "changed_files": changed_files,
                                "deleted_files": deleted_files,
                                "link_baseline_artifacts": bool(link_baseline_artifacts),
                            }
                            _write_bytes_atomic_local(
                                local_stage_dir / f"delta-{short_sha}.json",
                                (
                                    json.dumps(delta_manifest, indent=2, sort_keys=True) + "\n"
                                ).encode("utf-8"),
                            )
                            self._deferred_staged_commits[norm_staged] = delta_manifest
                            return remote_staged_dir

                    local_full_tar = local_tmp_dir / f"src-{short_sha}.tar.gz"
                    arc_full = subprocess.run(
                        [
                            "git",
                            "--no-optional-locks",
                            "-C",
                            str(repo),
                            "archive",
                            "--format=tar.gz",
                            "-o",
                            str(local_full_tar),
                            full_sha,
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if (
                        arc_full.returncode != 0
                        or not local_full_tar.is_file()
                        or local_full_tar.stat().st_size == 0
                    ):
                        raise RuntimeError(
                            f"git archive failed for {full_sha} in {repo}: {arc_full.stderr.strip()}"
                        )
                    full_sha256 = _sha256_file(local_full_tar)
                    local_tar_dst = self._to_local(remote_tar)
                    _copy_file_atomic_stream(local_full_tar, local_tar_dst)
                    full_manifest: dict[str, Any] = {
                        "mode": "full",
                        "commit_sha": full_sha,
                        "short_sha": short_sha,
                        "base_container_dir": base_container_dir,
                        "stage_remote_dir": remote_stage_dir,
                        "target_remote_dir": norm_staged,
                        "archive_name": f"src-{short_sha}.tar.gz",
                        "archive_sha256": full_sha256,
                        "link_baseline_artifacts": bool(link_baseline_artifacts),
                    }
                    _write_bytes_atomic_local(
                        local_stage_dir / f"src-{short_sha}.manifest.json",
                        (json.dumps(full_manifest, indent=2, sort_keys=True) + "\n").encode(
                            "utf-8"
                        ),
                    )
                    self._deferred_staged_commits[norm_staged] = full_manifest
                    return remote_staged_dir

            tmp_tar = local_stage_dir / f".src-{short_sha}.{uuid.uuid4().hex[:8]}.tar.gz.tmp"
            tmp_unpack_dir: Path | None = None
            try:
                arc_proc = subprocess.run(
                    [
                        "git",
                        "--no-optional-locks",
                        "-C",
                        str(repo),
                        "archive",
                        "--format=tar.gz",
                        "-o",
                        str(tmp_tar),
                        full_sha,
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if arc_proc.returncode != 0 or not tmp_tar.is_file() or tmp_tar.stat().st_size == 0:
                    raise RuntimeError(
                        f"git archive failed for {full_sha} in {repo}: {arc_proc.stderr.strip()}"
                    )

                if use_spool_unpack:
                    local_tar = self._to_local(remote_tar)
                    os.replace(tmp_tar, local_tar)
                    tar_sha256 = _sha256_file(local_tar)
                    container_tar = self._resolve_container_path(remote_tar)
                    container_staged_dir = self._resolve_container_path(remote_staged_dir)
                    unpack_script = "\n".join(
                        [
                            "set -euo pipefail",
                            f"echo {shlex.quote(f'{tar_sha256}  {container_tar}')} | sha256sum -c",
                            f"rm -rf {shlex.quote(container_staged_dir)}",
                            f"mkdir -p {shlex.quote(container_staged_dir)}",
                            f"tar -xzf {shlex.quote(container_tar)} -C {shlex.quote(container_staged_dir)}",
                            f"printf '%s\\n' {shlex.quote(full_sha)} > "
                            f"{shlex.quote(container_staged_dir + '/.staged_commit_sha')}",
                        ]
                    )
                    unpack_job_id = _validate_job_id(
                        f"free-stage-{short_sha}-{uuid.uuid4().hex[:6]}"
                    )
                    eff_timeout = (
                        min(self.job_timeout_s, 600.0)
                        if unpack_timeout_s is None
                        else float(unpack_timeout_s)
                    )
                    handle = self.submit_job(
                        unpack_job_id,
                        unpack_script,
                        gpus=0,
                        workdir="",
                        wall_s=max(60, int(round(eff_timeout))),
                    )
                    polled = self._wait_for_handle(None, handle, timeout_s=eff_timeout)
                    if not polled.done or polled.rc != 0:
                        log_tail = self._read_job_log(handle)[-400:]
                        raise RuntimeError(
                            f"failed to unpack {remote_tar} -> {remote_staged_dir} via spool job "
                            f"{unpack_job_id} (rc={polled.rc}): {polled.detail}; {log_tail}"
                        )
                    if link_baseline_artifacts:
                        self._link_baseline_compiled_artifacts(
                            local_staged_dir,
                            remote_staged_dir=remote_staged_dir,
                        )
                else:
                    tmp_unpack_dir = local_stage_dir / f".{short_sha}.{uuid.uuid4().hex[:8]}.tmp"
                    tmp_unpack_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        tar_proc = subprocess.run(
                            ["tar", "-xzf", str(tmp_tar), "-C", str(tmp_unpack_dir)],
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        if tar_proc.returncode != 0:
                            raise RuntimeError(
                                f"tar extraction failed for {full_sha}: {tar_proc.stderr.strip()}"
                            )
                    except FileNotFoundError:
                        _safe_extract_tar_gz(tmp_tar, tmp_unpack_dir)
                    _write_bytes_atomic_local(
                        tmp_unpack_dir / ".staged_commit_sha",
                        f"{full_sha}\n".encode("utf-8"),
                    )
                    if link_baseline_artifacts:
                        self._link_baseline_compiled_artifacts(
                            tmp_unpack_dir,
                            remote_staged_dir=remote_staged_dir,
                        )
                    backup_dir: Path | None = None
                    if local_staged_dir.exists() or local_staged_dir.is_symlink():
                        backup_dir = local_stage_dir / f".old-{short_sha}.{uuid.uuid4().hex[:8]}"
                        os.replace(local_staged_dir, backup_dir)
                    os.replace(tmp_unpack_dir, local_staged_dir)
                    tmp_unpack_dir = None
                    if backup_dir is not None:
                        if backup_dir.is_symlink() or backup_dir.is_file():
                            backup_dir.unlink(missing_ok=True)
                        else:
                            shutil.rmtree(backup_dir, ignore_errors=True)
            finally:
                tmp_tar.unlink(missing_ok=True)
                if tmp_unpack_dir is not None and tmp_unpack_dir.exists():
                    shutil.rmtree(tmp_unpack_dir, ignore_errors=True)

        return remote_staged_dir

    def build_release(
        self,
        src_remote_dir: str,
        *,
        cuda_architectures: str | None = None,
        gpus: int = 1,
        timeout_s: int = 2400,
        job_count: int = 120,
        editable_install: bool = False,
        required_artifacts: Sequence[str] | None = None,
        extra_build_args: Sequence[str] | None = None,
    ) -> RemoteCommandResult:
        """Run an incremental ``-O3`` Release build via a compute-node spool job."""
        if gpus < 1:
            raise ValueError(f"build_release requires gpus >= 1, got {gpus}")
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s}")
        if job_count < 1:
            raise ValueError(f"job_count must be >= 1, got {job_count}")
        _validate_compute_host_path(
            src_remote_dir,
            label="src_remote_dir",
            forbidden_prefixes=self.config.forbidden_compute_mount_prefixes,
        )
        self._assert_not_protected(src_remote_dir)

        raw_arch = (
            cuda_architectures if cuda_architectures is not None else self.config.cuda_architectures
        )
        arch = _normalize_cuda_arch(raw_arch) if raw_arch.strip() else ""
        build_tag = f"sm{arch}-release" if arch else "release"
        build_root = f"{self.config.resolved_build_root}/{build_tag}"
        self._assert_not_protected(build_root)

        container_build_root = self._resolve_container_path(build_root)
        repo_workdir = self._resolve_container_path(src_remote_dir)

        build_args = [
            self.config.python,
            "scripts/build_wheel.py",
            "--no-venv",
            "--yes",
            "--build_type",
            "Release",
        ]
        if arch:
            build_args.extend(["--cuda_architectures", arch])
        build_args.extend(
            [
                "--skip_building_wheel",
                "--skip-stubs",
                "--build_root",
                container_build_root,
                "--job_count",
                str(int(job_count)),
                "--extra-cmake-vars",
                "FAST_BUILD=OFF",
                "--extra-cmake-vars",
                "CMAKE_CXX_FLAGS_RELEASE=-O3",
            ]
        )
        build_args.extend(self.config.extra_build_args)
        build_args.extend(str(a) for a in (extra_build_args or ()) if str(a).strip())
        if editable_install:
            build_args.append("--install")

        import_probe = (
            "import os, tensorrt_llm; "
            "p = os.path.realpath(tensorrt_llm.__file__); "
            f"assert p.startswith({(repo_workdir + '/tensorrt_llm')!r}), "
            "f'unexpected import: {p}'; "
            "print('EDITABLE_IMPORT_OK=' + p)"
        )
        cmake_cache = f"{container_build_root}/cpp-build/CMakeCache.txt"
        artifacts_to_check = tuple(
            required_artifacts
            if required_artifacts is not None
            else self.config.required_build_artifacts
        )

        script_lines = [
            "set -euo pipefail",
            f"mkdir -p {shlex.quote(container_build_root)}",
            f"cd {shlex.quote(repo_workdir)}",
            shlex.join(build_args),
            (
                f"if [ -f {shlex.quote(cmake_cache)} ] && "
                f'grep -q "^FAST_BUILD:BOOL=ON" {shlex.quote(cmake_cache)}; then '
                'echo "ERROR: FAST_BUILD must be OFF for Release build" >&2; exit 1; fi'
            ),
        ]
        result_artifacts: dict[str, str] = {
            "src_remote_dir": src_remote_dir,
            "build_root": build_root,
        }
        for rel_art in artifacts_to_check:
            rel_clean = rel_art.lstrip("/")
            container_art = f"{repo_workdir}/{rel_clean}"
            script_lines.append(f"test -s {shlex.quote(container_art)}")
            key = Path(rel_clean).stem
            result_artifacts[key] = f"{src_remote_dir.rstrip('/')}/{rel_clean}"
        script_lines.append(
            f"PYTHONPATH={shlex.quote(repo_workdir)} "
            f"{shlex.quote(self.config.python)} -c {shlex.quote(import_probe)}"
        )
        if artifacts_to_check:
            first_art = f"{repo_workdir}/{artifacts_to_check[0].lstrip('/')}"
            script_lines.append(f"echo BUILD_VERIFIED_SO={shlex.quote(first_art)}")

        start = time.monotonic()
        build_job_id = _validate_job_id(f"build-{build_tag}-{uuid.uuid4().hex[:6]}")
        handle = self.submit_job(
            build_job_id,
            "\n".join(script_lines),
            gpus=gpus,
            workdir=repo_workdir,
            src_remote_dir=src_remote_dir,
            wall_s=timeout_s,
        )
        polled = self._wait_for_handle(
            None, handle, timeout_s=min(self.job_timeout_s, float(timeout_s))
        )
        elapsed = round(time.monotonic() - start, 3)
        rc = 124 if polled.rc is None else int(polled.rc)
        ok = polled.done and rc == 0
        stdout = self._read_job_log(handle)
        detail = (
            f"Release build ({build_tag}) succeeded for {src_remote_dir}"
            if ok
            else f"Release build ({build_tag}) failed (rc={rc}): {polled.detail or stdout[:400]}"
        )
        return RemoteCommandResult(
            argv=handle.launch_command,
            returncode=rc,
            stdout=stdout,
            stderr="" if ok else polled.detail,
            duration_s=elapsed,
            detail=detail,
            artifacts=result_artifacts,
        )

    def submit_job(
        self,
        job_id: str,
        command: str,
        *,
        gpus: int = 4,
        workdir: str = DEFAULT_REMOTE_WORKDIR,
        extra_env: Mapping[str, str] | None = None,
        src_remote_dir: str | None = None,
        spool: str | None = None,
        extra_mounts: Sequence[str] = (),
        wall_s: float | str | None = None,
        priority: int = 0,
        pre_cd_lines: Sequence[str] = (),
        commit_sha: str = "",
    ) -> RemoteJobHandle:
        """Atomically enqueue ``<local_spool>/pending/<job_id>.sh`` via local POSIX mount."""
        del extra_mounts
        safe_id = _validate_job_id(job_id)
        if not command or not command.strip():
            raise ValueError("command must be non-empty")
        if gpus < 0:
            raise ValueError(f"submit_job requires gpus >= 0, got {gpus}")

        spool_dir = (spool.strip() if spool and spool.strip() else self.default_spool_dir).rstrip(
            "/"
        )
        _validate_compute_host_path(
            spool_dir,
            label="spool_dir",
            forbidden_prefixes=self.config.forbidden_compute_mount_prefixes,
        )
        self._assert_not_protected(spool_dir)

        local_spool = self._to_local(spool_dir)
        for subdir in ("pending", "running", "done", "logs", "cancel"):
            (local_spool / subdir).mkdir(parents=True, exist_ok=True)
        (local_spool / "done" / f"{safe_id}.rc").unlink(missing_ok=True)
        (local_spool / "done" / f"{safe_id}.json").unlink(missing_ok=True)
        (local_spool / "cancel" / safe_id).unlink(missing_ok=True)

        effective_src = (
            src_remote_dir.strip()
            if src_remote_dir and src_remote_dir.strip()
            else self.active_src_remote_dir
        ) or None
        resolved_pre_cd = [str(line) for line in pre_cd_lines if str(line).strip()]
        if not resolved_pre_cd and effective_src:
            resolved_pre_cd = self._compute_stage_unpack_lines_for(
                effective_src,
                commit_sha=commit_sha,
            )
        merged_env = self.config.effective_env(extra_env)
        env_lines = _render_env_exports_with_pythonpath(
            merged_env,
            prepend_pythonpath=workdir.strip(),
        )
        setup_lines = [line for line in self.config.setup if line.strip()]

        token = uuid.uuid4().hex
        header_tokens = [f"gpus={int(gpus)}", f"token={token}"]
        if effective_src:
            header_tokens.append(f"tree={self._resolve_container_path(effective_src)}")
        elif workdir.strip():
            header_tokens.append(f"tree={workdir.strip()}")
        if wall_s is not None:
            header_tokens.append(f"wall={_normalize_wall_s(wall_s)}")
        if priority:
            header_tokens.append(f"priority={int(priority)}")

        script_lines = [
            "#!/bin/bash",
            "set -u",
            "#spool: " + " ".join(header_tokens),
        ]
        if resolved_pre_cd:
            script_lines.extend(resolved_pre_cd)
        if workdir.strip():
            script_lines.append(f"cd {shlex.quote(workdir.strip())} || exit 1")
        script_lines.extend(env_lines)
        script_lines.extend(setup_lines)
        script_lines.append(command.rstrip())
        script_text = "\n".join(script_lines) + "\n"

        local_pending = local_spool / "pending" / f"{safe_id}.sh"
        _write_bytes_atomic_local(local_pending, script_text.encode("utf-8"), mode=0o755)

        remote_pending = f"{spool_dir}/pending/{safe_id}.sh"
        remote_log = f"{spool_dir}/logs/{safe_id}.log"
        remote_rc = f"{spool_dir}/done/{safe_id}.rc"
        handle = RemoteJobHandle(
            job_id=safe_id,
            lease_job_id=self.config.lease_job_id,
            gpus=gpus,
            workdir=workdir,
            script_path=remote_pending,
            log_path=remote_log,
            rc_path=remote_rc,
            spool_dir=spool_dir,
            launch_command=("mounted-spool", "pending", remote_pending),
        )
        self._submitted_jobs[safe_id] = handle
        self._job_tokens[safe_id] = token
        return handle

    def _clear_orphan_strikes(self, job_id: str) -> None:
        with self._orphan_strike_lock:
            for key in [k for k in self._orphan_reap_strikes if k[0] == job_id]:
                self._orphan_reap_strikes.pop(key, None)

    def _record_orphan_strike(self, job_id: str, token: str) -> int:
        strike_key = (job_id, token)
        with self._orphan_strike_lock:
            for key in [k for k in self._orphan_reap_strikes if k[0] == job_id and k != strike_key]:
                self._orphan_reap_strikes.pop(key, None)
            strikes = self._orphan_reap_strikes.get(strike_key, 0) + 1
            self._orphan_reap_strikes[strike_key] = strikes
            return strikes

    def _clear_orphan_missing(self, job_id: str, spool_key: str | None = None) -> None:
        with self._orphan_strike_lock:
            for key in [
                k
                for k in self._orphan_missing_strikes
                if k[1] == job_id and (spool_key is None or k[0] == spool_key)
            ]:
                self._orphan_missing_strikes.pop(key, None)

    def _record_orphan_missing(
        self,
        spool_key: str,
        job_id: str,
        token: str,
        now_ts: float,
    ) -> tuple[int, float]:
        missing_key = (spool_key, job_id, token)
        with self._orphan_strike_lock:
            for key in [
                k
                for k in self._orphan_missing_strikes
                if k[0] == spool_key and k[1] == job_id and k != missing_key
            ]:
                self._orphan_missing_strikes.pop(key, None)
            prev = self._orphan_missing_strikes.get(missing_key)
            if prev is None:
                strikes = 1
                first_seen_ts = now_ts
            else:
                strikes = prev[0] + 1
                first_seen_ts = min(prev[1], now_ts)
            self._orphan_missing_strikes[missing_key] = (strikes, first_seen_ts)
            return strikes, first_seen_ts

    def poll_job(
        self,
        task: Any,
        job_id: str,
        spool: str = "",
        *,
        now: float | None = None,
    ) -> JobPollResult:
        """Non-blocking poll of ``<local_spool>/done/<job_id>.{rc,json}`` via mount map."""
        del task
        safe_id = _validate_job_id(job_id)
        if spool and spool.strip():
            spool_dir = spool.strip().rstrip("/")
        elif safe_id in self._submitted_jobs:
            spool_dir = self._submitted_jobs[safe_id].spool_dir
        else:
            spool_dir = self.default_spool_dir

        spool_key: str | None = None
        try:
            local_spool = self._to_local(spool_dir)
            spool_key = str(local_spool)
            expected_token = self._job_tokens.get(safe_id)
            token_key = str(expected_token or "").strip()
            now_ts = time.time() if now is None else float(now)
            polled = poll_spool_job(local_spool, safe_id, token=expected_token)
            if polled.done:
                self._clear_orphan_strikes(safe_id)
                self._clear_orphan_missing(safe_id, spool_key)
                return polled

            rc_path = local_spool / "done" / f"{safe_id}.rc"
            running_sh = local_spool / "running" / f"{safe_id}.sh"
            running_json = local_spool / "running" / f"{safe_id}.json"
            pending_sh = local_spool / "pending" / f"{safe_id}.sh"
            in_any_spool_dir = (
                rc_path.is_file()
                or running_sh.is_file()
                or running_json.is_file()
                or pending_sh.is_file()
            )
            if not in_any_spool_dir:
                self._clear_orphan_strikes(safe_id)
                spool_dirs_ready = (
                    (local_spool / "pending").is_dir()
                    and (local_spool / "running").is_dir()
                    and (local_spool / "done").is_dir()
                )
                if not spool_dirs_ready:
                    self._clear_orphan_missing(safe_id, spool_key)
                    return polled
                watcher_claims = _live_watchers_claim_job(
                    local_spool,
                    safe_id,
                    now_ts=now_ts,
                    watcher_stale_s=self.orphan_watcher_stale_s,
                )
                if watcher_claims is not False:
                    self._clear_orphan_missing(safe_id, spool_key)
                    return polled
                if (
                    rc_path.is_file()
                    or running_sh.is_file()
                    or running_json.is_file()
                    or pending_sh.is_file()
                ):
                    self._clear_orphan_missing(safe_id, spool_key)
                    return polled
                missing_strikes, first_missing_ts = self._record_orphan_missing(
                    spool_key, safe_id, token_key, now_ts
                )
                elapsed_s = max(0.0, now_ts - first_missing_ts)
                min_missing_strikes = max(1, int(self.orphan_missing_min_strikes))
                missing_grace_s = max(0.0, float(self.orphan_missing_grace_s))
                if missing_strikes < min_missing_strikes or elapsed_s < missing_grace_s:
                    if missing_strikes == 1 or missing_strikes == min_missing_strikes:
                        logger.info(
                            "spool job %s absent from pending/running/done under %s "
                            "(strike %d/%d, %.0fs/%.0fs; deferring disappearance)",
                            safe_id,
                            local_spool,
                            missing_strikes,
                            min_missing_strikes,
                            elapsed_s,
                            missing_grace_s,
                        )
                    return polled
                self._clear_orphan_missing(safe_id, spool_key)
                detail_text = (
                    f"job {safe_id!r} absent from pending/, running/, done/, and live watchers "
                    f"for {missing_strikes} consecutive polls over {elapsed_s:.0f}s"
                )
                logger.warning(
                    "job %s disappeared from spool %s: %s",
                    safe_id,
                    local_spool,
                    detail_text,
                )
                return SpoolJobPollResult(
                    done=True,
                    rc=RC_ORPHANED_RUNNING_LEASE_LOST,
                    detail=(
                        f"rc={RC_ORPHANED_RUNNING_LEASE_LOST} "
                        f"reason={JOB_DISAPPEARED_FROM_SPOOL_REASON} ({detail_text})"
                    ),
                    job_id=safe_id,
                    spool=str(local_spool),
                    reason=JOB_DISAPPEARED_FROM_SPOOL_REASON,
                    timed_out=False,
                    session_lost=True,
                    log_path=str(local_spool / "logs" / f"{safe_id}.log"),
                    record={
                        "name": safe_id,
                        "rc": RC_ORPHANED_RUNNING_LEASE_LOST,
                        "reason": JOB_DISAPPEARED_FROM_SPOOL_REASON,
                        "token": token_key,
                        "detail": detail_text,
                        "strikes": missing_strikes,
                        "missing_duration_s": round(elapsed_s, 3),
                    },
                )

            self._clear_orphan_missing(safe_id, spool_key)
            min_strikes = max(1, int(self.orphan_reap_min_strikes))
            if min_strikes == 1:
                reaped = self._reap_orphaned_running_job_local(
                    local_spool,
                    safe_id,
                    token=expected_token,
                    now=now,
                    dry_run=False,
                )
                self._clear_orphan_strikes(safe_id)
                return reaped if reaped is not None else polled
            candidate = self._reap_orphaned_running_job_local(
                local_spool,
                safe_id,
                token=expected_token,
                now=now,
                dry_run=True,
            )
            if candidate is None:
                self._clear_orphan_strikes(safe_id)
                return polled
            cand_token = str((candidate.record or {}).get("token") or expected_token or "").strip()
            strikes = self._record_orphan_strike(safe_id, cand_token)
            if strikes < min_strikes:
                logger.info(
                    "orphaned running job candidate %s under %s (strike %d/%d; deferring reap)",
                    safe_id,
                    local_spool,
                    strikes,
                    min_strikes,
                )
                return polled
            reaped = self._reap_orphaned_running_job_local(
                local_spool,
                safe_id,
                token=expected_token,
                now=now,
                dry_run=False,
            )
            self._clear_orphan_strikes(safe_id)
            return reaped if reaped is not None else polled
        except OSError as exc:
            self._clear_orphan_strikes(safe_id)
            self._clear_orphan_missing(safe_id, spool_key)
            logger.warning(
                "mount unreachable while polling job %s under %s: %s",
                safe_id,
                spool_dir,
                exc,
            )
            return JobPollResult(
                done=False,
                rc=None,
                detail=f"mount unreachable: {exc}",
            )

    def reconcile_orphaned_pending(
        self,
        active_job_ids: Collection[str],
        *,
        spool: str | None = None,
        reason: str = "orphaned pending script not tracked by any active waiting_job",
    ) -> list[str]:
        """Atomically move orphaned ``pending/*.sh`` scripts on the mounted spool into ``cancel/``."""
        spool_dir = (spool.strip() if spool and spool.strip() else self.default_spool_dir).rstrip(
            "/"
        )
        local_spool = self._to_local(spool_dir)
        return reconcile_orphaned_pending_jobs(local_spool, active_job_ids, reason=reason)

    def fetch_artifacts(
        self,
        remote_dir: str,
        local_dir: Path,
        *,
        nfs_stage_dir: Path | None = None,
        timeout_s: int = 600,
        keep_archive: bool = False,
    ) -> Path:
        """Copy artifacts directly from the mounted shared directory into ``local_dir``."""
        del nfs_stage_dir, timeout_s, keep_archive
        _validate_compute_host_path(
            remote_dir,
            label="remote_dir",
            forbidden_prefixes=self.config.forbidden_compute_mount_prefixes,
        )
        src_root = self._to_local(remote_dir).resolve()
        if not src_root.is_dir():
            raise RuntimeError(f"mounted remote artifact directory does not exist: {src_root}")
        dest_root = Path(local_dir).resolve()
        dest_root.mkdir(parents=True, exist_ok=True)

        copied_non_empty = 0
        same_dir = src_root == dest_root
        for path in sorted(src_root.rglob("*")):
            if path.is_symlink():
                resolved = path.resolve()
                if resolved != src_root and src_root not in resolved.parents:
                    raise ValueError(f"unsafe symlink escaping remote artifact dir: {path}")
            if not path.is_file():
                continue
            rel = path.relative_to(src_root)
            target = dest_root / rel
            if not same_dir:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
            if target.stat().st_size > 0:
                copied_non_empty += 1

        if copied_non_empty == 0:
            raise RuntimeError(
                f"fetched artifacts from {remote_dir} ({src_root}) contained no non-empty files"
            )
        return Path(local_dir)

    def _stage_bundle_to_remote(
        self,
        files: Mapping[str, bytes],
        remote_dir: str,
        *,
        executable_names: frozenset[str] = frozenset(),
    ) -> None:
        self._assert_not_protected(remote_dir)
        local_root = self._to_local(remote_dir).resolve()
        local_root.mkdir(parents=True, exist_ok=True)
        for rel_name, payload in sorted(files.items()):
            rel_path = Path(rel_name)
            if rel_path.is_absolute() or ".." in rel_path.parts:
                raise ValueError(f"unsafe bundle member path rejected: {rel_name!r}")
            dst = (local_root / rel_path).resolve()
            if dst != local_root and local_root not in dst.parents:
                raise ValueError(f"bundle member escapes target directory: {rel_name!r}")
            mode = (
                0o600
                if (rel_name == "py_rsh.token" or rel_name.endswith("/py_rsh.token"))
                else (
                    0o755 if (rel_name in executable_names or rel_name.endswith(".sh")) else 0o644
                )
            )
            _write_bytes_atomic_local(dst, payload, mode=mode)


__all__ = [
    "DEFAULT_CHECKPOINT_MOUNT",
    "DEFAULT_CONTAINER_IMAGE",
    "DEFAULT_CPM_CACHE_MD5",
    "DEFAULT_CPM_CACHE_NFS",
    "DEFAULT_DISAGG_CTX_BASE_PORT",
    "DEFAULT_DISAGG_GEN_BASE_PORT",
    "DEFAULT_DISAGG_KEEP_ALIVE_TIMEOUT_S",
    "DEFAULT_DISAGG_SUBAGENT_HEADER",
    "DEFAULT_EXPECTED_MODEL_SHARDS",
    "DEFAULT_GOLDEN_SQSH_NFS",
    "DEFAULT_GOLDEN_SQSH_SHA256",
    "DEFAULT_GPUS_PER_NODE",
    "DEFAULT_HANDOVER_LEAD_S",
    "DEFAULT_JOB_TIMEOUT_BUFFER_S",
    "DEFAULT_JOB_TIMEOUT_S",
    "DEFAULT_MAX_JOB_WALL_S",
    "DEFAULT_MODELS_DIR_REMOTE",
    "DEFAULT_MULTISTEP_SERVER_PORT",
    "DEFAULT_NCCL_LD_PRELOAD",
    "DEFAULT_OFFICIAL_METADATA_NFS",
    "DEFAULT_OMPI_TCP_IF_EXCLUDE",
    "DEFAULT_ORPHAN_MISSING_GRACE_S",
    "DEFAULT_ORPHAN_MISSING_MIN_STRIKES",
    "DEFAULT_ORPHAN_REAP_MIN_STRIKES",
    "DEFAULT_ORPHAN_RUNNING_GRACE_S",
    "DEFAULT_ORPHAN_WATCHER_STALE_S",
    "DEFAULT_POLL_INTERVAL_S",
    "DEFAULT_REMOTE_MOUNTS",
    "DEFAULT_REMOTE_ROOT",
    "DEFAULT_REMOTE_WORKDIR",
    "DEFAULT_REQUIRED_BUILD_ARTIFACTS",
    "DEFAULT_RETRY_BASE_DELAY_S",
    "DEFAULT_SERVER_READY_TIMEOUT_S",
    "DEFAULT_STANDARD_JOB_WALL_S",
    "DEFAULT_TRANSIENT_RETRIES",
    "DEFAULT_WALL_HANDOVER_MARGIN_S",
    "DEFAULT_WARM_CACHE_NFS",
    "ENV_CONTAINER_IMAGE",
    "ENV_CPM_CACHE_MD5",
    "ENV_CPM_CACHE_NFS",
    "ENV_FORBIDDEN_COMPUTE_MOUNTS",
    "ENV_FORBIDDEN_STAGE_PREFIXES",
    "ENV_GOLDEN_SQSH_NFS",
    "ENV_GOLDEN_SQSH_SHA256",
    "ENV_MODELS_DIR_REMOTE",
    "ENV_MOUNT_MAP",
    "ENV_NCCL_LD_PRELOAD",
    "ENV_OFFICIAL_METADATA_NFS",
    "ENV_REMOTE_ROOT",
    "ENV_WARM_CACHE_NFS",
    "FORBIDDEN_COMPUTE_MOUNT_PREFIXES",
    "JOB_DISAPPEARED_FROM_SPOOL_REASON",
    "LONG_BENCH_DURATION_THRESHOLD_S",
    "LONG_BENCH_POINT_BUFFER_S",
    "LONG_BENCH_STARTUP_BUFFER_S",
    "MAX_EXPLICIT_JOB_WALL_S",
    "MIN_SAFE_BENCH_POINT_BUFFER_S",
    "MIN_SAFE_BENCH_STARTUP_BUFFER_S",
    "ORPHANED_RUNNING_LEASE_LOST_REASON",
    "PROTECTED_REMOTE_PATHS",
    "RC_ORPHANED_RUNNING_LEASE_LOST",
    "GangTopologyPlan",
    "MountPathMapper",
    "MountedSharedSpoolExecutor",
    "MultiStepTopologyPlan",
    "NodePreflightReport",
    "RemoteCommandResult",
    "RemoteCommandRunner",
    "RemoteJobHandle",
    "RemoteSpoolConfig",
    "SlurmRemoteSpoolExecutor",
    "assess_wall_time_budget",
    "build_gang_job_script",
    "build_multinode_or_disagg_steps",
    "default_remote_env",
    "make_slurm_remote_runner",
    "reap_orphaned_running_job",
    "reconcile_orphaned_pending_jobs",
]
