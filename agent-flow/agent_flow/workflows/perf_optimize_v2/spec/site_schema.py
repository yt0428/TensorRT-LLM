# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Closed-key site profile schema (``site.yaml``) and task-merging helpers.

A site profile describes one cluster or workstation once: its GPU hardware
(:class:`DeviceSpec`), execution environment (:class:`EnvironmentSpec`),
exclusive ``bench`` vs concurrent ``dev`` compute session pools
(:class:`SessionPoolSpec`), optional Slurm lease provisioner (:class:`LeaseSpec`),
and default agent routing. :func:`merge_site_into_task` overlays these defaults
under a campaign's ``task.yaml`` without overriding explicit campaign fields.
"""

from __future__ import annotations

import copy
import difflib
import math
import re
import shlex
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import yaml

ENVIRONMENT_KINDS: tuple[str, ...] = ("local", "session_spool", "slurm_lease_spool")
POOL_ROLES: tuple[str, ...] = ("bench", "dev", "any")
STORAGE_MODES: tuple[str, ...] = ("node_local", "shared_fs")
StorageMode = Literal["node_local", "shared_fs"]
MULTI_NODE_MODES: tuple[str, ...] = ("auto", "gang", "multistep")
MultiNodeMode = Literal["auto", "gang", "multistep"]
DEFAULT_CONTAINER_REPO_PATH: str = "/workspace/TensorRT-LLM"
DEFAULT_ACCESS_POLL_INTERVAL_S: float = 15.0
DEFAULT_ACCESS_TRANSIENT_RETRIES: int = 3
DEFAULT_MAX_CONCURRENT_LEASES: int = 4
DEFAULT_IDLE_RELEASE_MULTINODE_S: float = 300.0
DEFAULT_IDLE_RELEASE_SINGLENODE_S: float = 600.0
LEASE_PROVIDERS: tuple[str, ...] = ("native_slurm", "slurm_ssh", "custom")
LEASE_PROVIDER_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
AGENT_BACKENDS: tuple[str, ...] = ("devin", "claude-code", "codex")

ARCH_PATTERN = re.compile(r"^sm_\d+$")
SESSION_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
DURATION_PATTERN = re.compile(r"^(\d+(?:\.\d+)?[smhd]?|\d{1,3}:\d{2}:\d{2})$", re.IGNORECASE)

SITE_TOP_LEVEL_KEYS: tuple[str, ...] = (
    "trtllm_repo_path",
    "device",
    "environment",
    "agents",
)
DEVICE_KEYS: tuple[str, ...] = (
    "arch",
    "gpu_name",
    "gpu_memory_gib",
    "gpus_per_node",
    "interconnect",
)
ENVIRONMENT_KEYS: tuple[str, ...] = (
    "kind",
    "python",
    "container_image",
    "container_repo_path",
    "mounts",
    "step_args",
    "autotuner_cache_dir",
    "triton_cache_dir",
    "flashinfer_cache_dir",
    "storage_mode",
    "env",
    "setup",
    "spool",
    "sessions",
    "lease",
    "access",
    "gpus_per_node",
    "session_wait",
)
ACCESS_KEYS: tuple[str, ...] = (
    "skill",
    "helper_cmd",
    "check_cmd",
    "reconnect_cmd",
    "auth_hint_cmd",
    "mount_map",
    "poll_interval_s",
    "transient_retries",
)
SESSION_POOL_KEYS: tuple[str, ...] = (
    "name",
    "spool",
    "pool",
    "role",
    "nodes",
    "gpus_per_node",
    "exclusive",
    "time_limit",
    "handover_lead",
    "env",
    "setup",
    "scheduler",
)
LEASE_KEYS: tuple[str, ...] = (
    "provider",
    "partition",
    "account",
    "max_nodes",
    "max_concurrent_leases",
    "time_limit",
    "handover_lead",
    "extra_args",
    "use_gres",
    "segment",
    "use_segment",
    "job_name",
    "job_name_prefix",
    "helper_extra_args",
    "storage_mode",
    "multi_node_mode",
    "idle_release_multinode_s",
    "idle_release_singlenode_s",
)
AGENTS_TOP_KEYS: tuple[str, ...] = ("defaults", "roles")
AGENT_ENTRY_KEYS: tuple[str, ...] = (
    "backend",
    "model",
    "reasoning_effort",
    "extra_mcp_servers",
)

_POOL_ALIASES: dict[str, str] = {
    "bench": "bench",
    "dev": "dev",
    "any": "any",
    "gates": "bench",
    "work": "dev",
}


class SiteSchemaError(ValueError):
    """Raised when ``site.yaml`` fails closed-key or structural validation."""


def reject_unknown_keys(
    block: Mapping[str, Any],
    known: Sequence[str],
    errors: list[str],
    *,
    where: str = "",
) -> None:
    """Append an error for any key in ``block`` not listed in ``known``.

    Every schema block is closed so misspelled keys fail fast with the nearest
    legal key suggested instead of silently falling back to defaults.
    """
    prefix = f"{where}." if where else ""
    known_list = sorted(str(k) for k in known)
    for key in sorted(set(block) - set(known)):
        close = difflib.get_close_matches(str(key), known_list, n=1, cutoff=0.6)
        hint = f" — did you mean '{prefix}{close[0]}'?" if close else ""
        errors.append(f"unknown key '{prefix}{key}'{hint} Known keys here: {known_list}")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _check_duration(value: Any, where: str, errors: list[str]) -> None:
    if _is_number(value) and float(value) > 0:
        return
    if isinstance(value, str) and DURATION_PATTERN.match(value.strip()):
        return
    errors.append(f"'{where}' must be a positive duration (seconds, 90m, 2h, or HH:MM:SS)")


def _check_env_mapping(value: Any, where: str, errors: list[str]) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        errors.append(f"'{where}' must be a mapping of string/scalar values")
        return {}
    out: dict[str, str] = {}
    for k, v in value.items():
        if not _is_non_empty_str(k):
            errors.append(f"'{where}' contains an empty or non-string env var name")
            continue
        if isinstance(v, bool) or not isinstance(v, (str, int, float)):
            errors.append(f"'{where}.{k}' must be a string or number")
            continue
        out[str(k)] = str(v)
    return out


def _check_str_list(value: Any, where: str, errors: list[str]) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        errors.append(f"'{where}' must be a list of strings")
        return ()
    return tuple(value)


@dataclass(frozen=True)
class DeviceSpec:
    """Cluster GPU hardware description."""

    arch: str
    gpu_name: str = ""
    gpu_memory_gib: float | None = None
    gpus_per_node: int = 8
    interconnect: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "arch": self.arch,
            "gpus_per_node": self.gpus_per_node,
        }
        if self.gpu_name:
            out["gpu_name"] = self.gpu_name
        if self.gpu_memory_gib is not None:
            out["gpu_memory_gib"] = self.gpu_memory_gib
        if self.interconnect:
            out["interconnect"] = self.interconnect
        return out


@dataclass(frozen=True)
class SessionPoolSpec:
    """One compute session pool (exclusive ``bench`` or concurrent ``dev``)."""

    name: str
    spool: str
    pool: str = "dev"
    exclusive: bool = False
    nodes: int = 1
    gpus_per_node: int | None = None
    time_limit: str | None = None
    handover_lead: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    setup: tuple[str, ...] = ()
    scheduler: dict[str, Any] = field(default_factory=dict)

    def to_modeling_v2_role(self) -> str:
        """Map ``bench``/``dev``/``any`` to ``trtllm_modeling_v2`` session roles."""
        if self.pool == "bench":
            return "gates"
        if self.pool == "dev":
            return "work"
        return "any"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "spool": self.spool,
            "pool": self.pool,
            "exclusive": self.exclusive,
            "nodes": self.nodes,
        }
        if self.gpus_per_node is not None:
            out["gpus_per_node"] = self.gpus_per_node
        if self.time_limit is not None:
            out["time_limit"] = self.time_limit
        if self.handover_lead is not None:
            out["handover_lead"] = self.handover_lead
        if self.env:
            out["env"] = dict(self.env)
        if self.setup:
            out["setup"] = list(self.setup)
        if self.scheduler:
            out["scheduler"] = dict(self.scheduler)
        return out


def normalize_autotuner_cache_path(path: str) -> str:
    """Return a JSON file path suitable for ``TLLM_AUTOTUNER_CACHE_PATH``."""
    cleaned = path.strip()
    if not cleaned:
        return ""
    if cleaned.endswith(".json"):
        return cleaned
    return f"{cleaned.rstrip('/')}/cache.json"


def _is_valid_container_image(value: Any) -> bool:
    """Return True for absolute image paths or Enroot registry URIs (e.g. ``docker://...``, ``host#repo``)."""
    if not _is_non_empty_str(value):
        return False
    cleaned = str(value).strip()
    if any(ch.isspace() for ch in cleaned):
        return False
    return True


@dataclass(frozen=True)
class LeaseSpec:
    """Outer Slurm lease provisioner configuration."""

    provider: str
    partition: str = ""
    account: str = ""
    max_nodes: int = 1
    max_concurrent_leases: int = DEFAULT_MAX_CONCURRENT_LEASES
    time_limit: str | None = None
    handover_lead: str | None = None
    extra_args: tuple[str, ...] = ()
    use_gres: bool = True
    segment: int | None = None
    use_segment: bool = False
    job_name: str = ""
    job_name_prefix: str = ""
    helper_extra_args: tuple[str, ...] = ()
    storage_mode: StorageMode = "node_local"
    multi_node_mode: MultiNodeMode = "auto"
    idle_release_multinode_s: float = DEFAULT_IDLE_RELEASE_MULTINODE_S
    idle_release_singlenode_s: float = DEFAULT_IDLE_RELEASE_SINGLENODE_S

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "provider": self.provider,
            "max_nodes": self.max_nodes,
            "max_concurrent_leases": self.max_concurrent_leases,
            "use_gres": self.use_gres,
            "storage_mode": self.storage_mode,
            "multi_node_mode": self.multi_node_mode,
            "idle_release_multinode_s": self.idle_release_multinode_s,
            "idle_release_singlenode_s": self.idle_release_singlenode_s,
        }
        if self.partition:
            out["partition"] = self.partition
        if self.account:
            out["account"] = self.account
        if self.time_limit is not None:
            out["time_limit"] = self.time_limit
        if self.handover_lead is not None:
            out["handover_lead"] = self.handover_lead
        if self.extra_args:
            out["extra_args"] = list(self.extra_args)
        if self.segment is not None:
            out["segment"] = self.segment
        if self.use_segment:
            out["use_segment"] = self.use_segment
        if self.job_name:
            out["job_name"] = self.job_name
        if self.job_name_prefix:
            out["job_name_prefix"] = self.job_name_prefix
        if self.helper_extra_args:
            out["helper_extra_args"] = list(self.helper_extra_args)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LeaseSpec:
        """Validate and construct a :class:`LeaseSpec` from a plain mapping."""
        errors: list[str] = []
        parsed = _validate_lease(data, errors, where="lease")
        if errors or parsed is None:
            bullet_list = "\n  - ".join(errors or ["'lease' must be a mapping"])
            raise SiteSchemaError(f"invalid lease spec:\n  - {bullet_list}")
        return parsed


@dataclass(frozen=True)
class AccessSpec:
    """Cluster connectivity, helper CLI, mount mapping, and polling/retry policy."""

    skill: str = ""
    helper_cmd: tuple[str, ...] = ()
    check_cmd: tuple[str, ...] = ()
    reconnect_cmd: tuple[str, ...] = ()
    auth_hint_cmd: tuple[str, ...] = ()
    mount_map: dict[str, str] = field(default_factory=dict)
    poll_interval_s: float = DEFAULT_ACCESS_POLL_INTERVAL_S
    transient_retries: int = DEFAULT_ACCESS_TRANSIENT_RETRIES

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "poll_interval_s": self.poll_interval_s,
            "transient_retries": self.transient_retries,
        }
        if self.skill:
            out["skill"] = self.skill
        if self.helper_cmd:
            out["helper_cmd"] = list(self.helper_cmd)
        if self.check_cmd:
            out["check_cmd"] = list(self.check_cmd)
        if self.reconnect_cmd:
            out["reconnect_cmd"] = list(self.reconnect_cmd)
        if self.auth_hint_cmd:
            out["auth_hint_cmd"] = list(self.auth_hint_cmd)
        if self.mount_map:
            out["mount_map"] = dict(self.mount_map)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AccessSpec:
        """Validate and construct an :class:`AccessSpec` from a plain mapping."""
        errors: list[str] = []
        parsed = validate_access_block(data, errors, where="access")
        if errors or parsed is None:
            bullet_list = "\n  - ".join(errors or ["'access' must be a mapping"])
            raise SiteSchemaError(f"invalid access spec:\n  - {bullet_list}")
        return parsed


@dataclass(frozen=True)
class EnvironmentSpec:
    """Cluster runtime environment, persistent caches, pools, and optional lease."""

    kind: str
    python: str = "python3"
    container_image: str | None = None
    container_repo_path: str = DEFAULT_CONTAINER_REPO_PATH
    mounts: tuple[str, ...] = ()
    step_args: tuple[str, ...] = ()
    autotuner_cache_dir: str | None = None
    triton_cache_dir: str | None = None
    flashinfer_cache_dir: str | None = None
    storage_mode: StorageMode = "node_local"
    env: dict[str, str] = field(default_factory=dict)
    setup: tuple[str, ...] = ()
    spool: str | None = None
    sessions: tuple[SessionPoolSpec, ...] = ()
    lease: LeaseSpec | None = None
    gpus_per_node: int | None = None
    session_wait: str | None = None
    access: AccessSpec | None = None

    def bench_sessions(self) -> tuple[SessionPoolSpec, ...]:
        """Sessions eligible for exclusive benchmark / L2 milestone runs."""
        return tuple(s for s in self.sessions if s.pool in ("bench", "any"))

    def dev_sessions(self) -> tuple[SessionPoolSpec, ...]:
        """Sessions eligible for concurrent profiling / development jobs."""
        return tuple(s for s in self.sessions if s.pool in ("dev", "any"))

    def effective_env(self) -> dict[str, str]:
        """Environment variables including persistent AutoTuner/Triton/FlashInfer cache paths."""
        merged: dict[str, str] = {}
        if self.autotuner_cache_dir:
            at_raw = self.autotuner_cache_dir.strip()
            at_dir = str(Path(at_raw).parent) if at_raw.endswith(".json") else at_raw
            merged["TLLM_AUTOTUNER_CACHE_DIR"] = at_dir
            merged["TLLM_AUTOTUNER_CACHE_PATH"] = normalize_autotuner_cache_path(at_raw)
        if self.triton_cache_dir:
            merged["TRITON_CACHE_DIR"] = self.triton_cache_dir.strip()
        if self.flashinfer_cache_dir:
            fi_dir = self.flashinfer_cache_dir.strip()
            merged["FLASHINFER_WORKSPACE_DIR"] = fi_dir
            merged["FLASHINFER_WORKSPACE_BASE"] = fi_dir
        merged.update(self.env)
        return merged

    def describe(self) -> str:
        """Prompt-ready description of the only legal GPU submission paths."""
        lines = [
            f"Execution environment kind: `{self.kind}` (python: `{self.python}`).",
        ]
        if self.container_image:
            lines.append(f"Container image: `{self.container_image}`.")
        if self.autotuner_cache_dir:
            lines.append(
                f"Persistent AutoTuner cache: `{normalize_autotuner_cache_path(self.autotuner_cache_dir)}`."
            )
        if self.triton_cache_dir:
            lines.append(f"Persistent Triton cache: `{self.triton_cache_dir}`.")
        if self.flashinfer_cache_dir:
            lines.append(f"Persistent FlashInfer cache: `{self.flashinfer_cache_dir}`.")
        if self.sessions:
            lines.append(
                "Submit GPU work exclusively via `spoolctl launch` (async) or `spoolctl submit` "
                "(sync) to declared pools:"
            )
            for session in self.sessions:
                excl = "exclusive" if session.exclusive else "shared"
                lines.append(
                    f"- `{session.name}` (pool={session.pool}, {excl}, "
                    f"nodes={session.nodes}, spool=`{session.spool}`)"
                )
            lines.append(
                "Do not invoke `sbatch` directly or override `CUDA_VISIBLE_DEVICES` manually."
            )
        elif self.spool:
            lines.append(
                f"Submit GPU work via `spoolctl launch --spool {self.spool}` (or `spoolctl submit`); "
                "do not invoke `sbatch` or override `CUDA_VISIBLE_DEVICES`."
            )
        if self.lease is not None:
            lines.append(
                f"Outer lease provisioner: provider=`{self.lease.provider}`, "
                f"max_nodes={self.lease.max_nodes}, "
                f"max_concurrent_leases={self.lease.max_concurrent_leases}, "
                f"storage_mode=`{self.lease.storage_mode}`."
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "python": self.python,
            "container_repo_path": self.container_repo_path,
            "storage_mode": self.storage_mode,
        }
        if self.container_image is not None:
            out["container_image"] = self.container_image
        if self.mounts:
            out["mounts"] = list(self.mounts)
        if self.step_args:
            out["step_args"] = list(self.step_args)
        if self.autotuner_cache_dir is not None:
            out["autotuner_cache_dir"] = self.autotuner_cache_dir
        if self.triton_cache_dir is not None:
            out["triton_cache_dir"] = self.triton_cache_dir
        if self.flashinfer_cache_dir is not None:
            out["flashinfer_cache_dir"] = self.flashinfer_cache_dir
        if self.env:
            out["env"] = dict(self.env)
        if self.setup:
            out["setup"] = list(self.setup)
        if self.spool is not None:
            out["spool"] = self.spool
        if self.sessions:
            out["sessions"] = [s.to_dict() for s in self.sessions]
        if self.lease is not None:
            out["lease"] = self.lease.to_dict()
        if self.access is not None:
            out["access"] = self.access.to_dict()
        if self.gpus_per_node is not None:
            out["gpus_per_node"] = self.gpus_per_node
        if self.session_wait is not None:
            out["session_wait"] = self.session_wait
        return out


@dataclass(frozen=True)
class SiteSpec:
    """Validated cluster profile parsed from ``site.yaml``."""

    trtllm_repo_path: str | None = None
    device: DeviceSpec | None = None
    environment: EnvironmentSpec | None = None
    agents: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.trtllm_repo_path is not None:
            out["trtllm_repo_path"] = self.trtllm_repo_path
        if self.device is not None:
            out["device"] = self.device.to_dict()
        if self.environment is not None:
            out["environment"] = self.environment.to_dict()
        if self.agents:
            out["agents"] = copy.deepcopy(self.agents)
        return out


def validate_device_block(
    block: Any, errors: list[str], *, where: str = "device"
) -> DeviceSpec | None:
    """Validate a ``device`` mapping and return a :class:`DeviceSpec`."""
    if block is None:
        return None
    if not isinstance(block, Mapping):
        errors.append(f"'{where}' must be a mapping")
        return None
    reject_unknown_keys(block, DEVICE_KEYS, errors, where=where)

    arch = block.get("arch")
    if not isinstance(arch, str) or not ARCH_PATTERN.match(arch.strip()):
        errors.append(f"'{where}.arch' is required and must match {ARCH_PATTERN.pattern}")
        arch_str = ""
    else:
        arch_str = arch.strip()

    gpu_name = block.get("gpu_name", "")
    if gpu_name is None:
        gpu_name = ""
    elif not isinstance(gpu_name, str):
        errors.append(f"'{where}.gpu_name' must be a string")
        gpu_name = ""

    mem = block.get("gpu_memory_gib")
    mem_val: float | None = None
    if mem is not None:
        if not _is_number(mem) or float(mem) <= 0:
            errors.append(f"'{where}.gpu_memory_gib' must be a positive number")
        else:
            mem_val = float(mem)

    gpn = block.get("gpus_per_node", 8)
    if not _is_int(gpn) or gpn < 1:
        errors.append(f"'{where}.gpus_per_node' must be an integer >= 1")
        gpn_val = 8
    else:
        gpn_val = int(gpn)

    interconnect = block.get("interconnect", "")
    if interconnect is None:
        interconnect = ""
    elif not isinstance(interconnect, str):
        errors.append(f"'{where}.interconnect' must be a string")
        interconnect = ""

    if not arch_str:
        return None
    return DeviceSpec(
        arch=arch_str,
        gpu_name=gpu_name.strip(),
        gpu_memory_gib=mem_val,
        gpus_per_node=gpn_val,
        interconnect=interconnect.strip(),
    )


def _validate_session_pool(
    raw: Any,
    index: int,
    seen_names: set[str],
    seen_spools: set[str],
    errors: list[str],
    *,
    where: str,
) -> SessionPoolSpec | None:
    at = f"{where}.sessions[{index}]"
    if not isinstance(raw, Mapping):
        errors.append(f"'{at}' must be a mapping")
        return None
    reject_unknown_keys(raw, SESSION_POOL_KEYS, errors, where=at)

    name = raw.get("name")
    if not isinstance(name, str) or not SESSION_NAME_PATTERN.match(name):
        errors.append(f"'{at}.name' must match {SESSION_NAME_PATTERN.pattern}")
        name_str = ""
    elif name in seen_names:
        errors.append(f"'{at}.name' {name!r} is declared more than once")
        name_str = name
    else:
        seen_names.add(name)
        name_str = name

    spool = raw.get("spool")
    if not isinstance(spool, str) or not spool.startswith("/"):
        errors.append(f"'{at}.spool' must be an absolute path on shared storage")
        spool_str = ""
    elif spool in seen_spools:
        errors.append(f"'{at}.spool' {spool!r} is used by two sessions")
        spool_str = spool
    else:
        seen_spools.add(spool)
        spool_str = spool

    raw_pool = raw.get("pool")
    raw_role = raw.get("role")
    if raw_pool is not None and raw_role is not None:
        errors.append(f"'{at}' cannot specify both 'pool' and 'role'; use 'pool'")
    pool_token = raw_pool if raw_pool is not None else (raw_role if raw_role is not None else "dev")
    if not isinstance(pool_token, str) or pool_token not in _POOL_ALIASES:
        errors.append(f"'{at}.pool' must be one of {POOL_ROLES}; got {pool_token!r}")
        pool_val = "dev"
    else:
        pool_val = _POOL_ALIASES[pool_token]

    raw_exclusive = raw.get("exclusive")
    if raw_exclusive is None:
        exclusive = pool_val == "bench"
    elif isinstance(raw_exclusive, bool):
        exclusive = raw_exclusive
    else:
        errors.append(f"'{at}.exclusive' must be true or false")
        exclusive = pool_val == "bench"

    nodes = raw.get("nodes", 1)
    if not _is_int(nodes) or nodes < 1:
        errors.append(f"'{at}.nodes' must be an integer >= 1")
        nodes_val = 1
    else:
        nodes_val = int(nodes)

    gpn = raw.get("gpus_per_node")
    gpn_val: int | None = None
    if gpn is not None:
        if not _is_int(gpn) or gpn < 0:
            errors.append(f"'{at}.gpus_per_node' must be an integer >= 0")
        else:
            gpn_val = int(gpn)

    time_limit = raw.get("time_limit")
    if time_limit is not None:
        _check_duration(time_limit, f"{at}.time_limit", errors)
    handover_lead = raw.get("handover_lead")
    if handover_lead is not None:
        _check_duration(handover_lead, f"{at}.handover_lead", errors)

    env = _check_env_mapping(raw.get("env"), f"{at}.env", errors)
    setup = _check_str_list(raw.get("setup"), f"{at}.setup", errors)

    scheduler = raw.get("scheduler")
    sched_dict: dict[str, Any] = {}
    if scheduler is not None:
        if not isinstance(scheduler, Mapping):
            errors.append(f"'{at}.scheduler' must be a mapping")
        else:
            sched_dict = dict(scheduler)

    if not name_str or not spool_str:
        return None
    return SessionPoolSpec(
        name=name_str,
        spool=spool_str,
        pool=pool_val,
        exclusive=exclusive,
        nodes=nodes_val,
        gpus_per_node=gpn_val,
        time_limit=None if time_limit is None else str(time_limit),
        handover_lead=None if handover_lead is None else str(handover_lead),
        env=env,
        setup=setup,
        scheduler=sched_dict,
    )


def _validate_lease(block: Any, errors: list[str], *, where: str) -> LeaseSpec | None:
    if block is None:
        return None
    if not isinstance(block, Mapping):
        errors.append(f"'{where}' must be a mapping")
        return None
    reject_unknown_keys(block, LEASE_KEYS, errors, where=where)

    provider = block.get("provider")
    if not isinstance(provider, str) or not LEASE_PROVIDER_PATTERN.match(provider.strip()):
        errors.append(
            f"'{where}.provider' must be a non-empty slug matching "
            f"{LEASE_PROVIDER_PATTERN.pattern} (standard values: {LEASE_PROVIDERS}); "
            f"got {provider!r}"
        )
        provider_str = ""
    else:
        provider_str = provider.strip()

    partition = block.get("partition", "")
    if partition is None:
        partition = ""
    elif not isinstance(partition, str):
        errors.append(f"'{where}.partition' must be a string")
        partition = ""

    account = block.get("account", "")
    if account is None:
        account = ""
    elif not isinstance(account, str):
        errors.append(f"'{where}.account' must be a string")
        account = ""

    max_nodes = block.get("max_nodes", 1)
    if not _is_int(max_nodes) or max_nodes < 1:
        errors.append(f"'{where}.max_nodes' must be an integer >= 1")
        max_nodes_val = 1
    else:
        max_nodes_val = int(max_nodes)

    raw_max_leases = block.get("max_concurrent_leases", DEFAULT_MAX_CONCURRENT_LEASES)
    if raw_max_leases is None:
        max_concurrent_leases_val = DEFAULT_MAX_CONCURRENT_LEASES
    elif not _is_int(raw_max_leases) or raw_max_leases < 1:
        errors.append(f"'{where}.max_concurrent_leases' must be an integer >= 1")
        max_concurrent_leases_val = DEFAULT_MAX_CONCURRENT_LEASES
    else:
        max_concurrent_leases_val = int(raw_max_leases)

    time_limit = block.get("time_limit")
    if time_limit is not None:
        _check_duration(time_limit, f"{where}.time_limit", errors)
    handover_lead = block.get("handover_lead")
    if handover_lead is not None:
        _check_duration(handover_lead, f"{where}.handover_lead", errors)
    extra_args = _check_str_list(block.get("extra_args"), f"{where}.extra_args", errors)

    raw_use_gres = block.get("use_gres", True)
    if not isinstance(raw_use_gres, bool):
        errors.append(f"'{where}.use_gres' must be true or false")
        use_gres = True
    else:
        use_gres = raw_use_gres

    raw_segment = block.get("segment")
    segment_val: int | None = None
    if raw_segment is not None:
        if not _is_int(raw_segment) or raw_segment < 1:
            errors.append(f"'{where}.segment' must be an integer >= 1")
        else:
            segment_val = int(raw_segment)

    raw_use_segment = block.get("use_segment", False)
    if not isinstance(raw_use_segment, bool):
        errors.append(f"'{where}.use_segment' must be true or false")
        use_segment = False
    else:
        use_segment = raw_use_segment

    job_name = block.get("job_name", "")
    if job_name is None:
        job_name = ""
    elif not isinstance(job_name, str):
        errors.append(f"'{where}.job_name' must be a string")
        job_name = ""

    job_name_prefix = block.get("job_name_prefix", "")
    if job_name_prefix is None:
        job_name_prefix = ""
    elif not isinstance(job_name_prefix, str):
        errors.append(f"'{where}.job_name_prefix' must be a string")
        job_name_prefix = ""

    helper_extra_args = _check_str_list(
        block.get("helper_extra_args"), f"{where}.helper_extra_args", errors
    )

    raw_storage_mode = block.get("storage_mode", "node_local")
    if raw_storage_mode is None:
        storage_mode: StorageMode = "node_local"
    elif not isinstance(raw_storage_mode, str) or raw_storage_mode not in STORAGE_MODES:
        errors.append(
            f"'{where}.storage_mode' must be one of {STORAGE_MODES}; got {raw_storage_mode!r}"
        )
        storage_mode = "node_local"
    else:
        storage_mode = raw_storage_mode  # type: ignore[assignment]

    raw_multi_node_mode = block.get("multi_node_mode", "auto")
    if raw_multi_node_mode is None:
        multi_node_mode: MultiNodeMode = "auto"
    elif (
        not isinstance(raw_multi_node_mode, str)
        or raw_multi_node_mode.strip() not in MULTI_NODE_MODES
    ):
        errors.append(
            f"'{where}.multi_node_mode' must be one of {MULTI_NODE_MODES}; "
            f"got {raw_multi_node_mode!r}"
        )
        multi_node_mode = "auto"
    else:
        multi_node_mode = raw_multi_node_mode.strip()  # type: ignore[assignment]

    raw_idle_multi = block.get("idle_release_multinode_s", DEFAULT_IDLE_RELEASE_MULTINODE_S)
    if raw_idle_multi is None:
        idle_release_multinode_s = DEFAULT_IDLE_RELEASE_MULTINODE_S
    elif (
        not _is_number(raw_idle_multi)
        or not math.isfinite(float(raw_idle_multi))
        or float(raw_idle_multi) < 0.0
    ):
        errors.append(
            f"'{where}.idle_release_multinode_s' must be a non-negative finite number "
            "(0 disables idle release)"
        )
        idle_release_multinode_s = DEFAULT_IDLE_RELEASE_MULTINODE_S
    else:
        idle_release_multinode_s = float(raw_idle_multi)

    raw_idle_single = block.get("idle_release_singlenode_s", DEFAULT_IDLE_RELEASE_SINGLENODE_S)
    if raw_idle_single is None:
        idle_release_singlenode_s = DEFAULT_IDLE_RELEASE_SINGLENODE_S
    elif (
        not _is_number(raw_idle_single)
        or not math.isfinite(float(raw_idle_single))
        or float(raw_idle_single) < 0.0
    ):
        errors.append(
            f"'{where}.idle_release_singlenode_s' must be a non-negative finite number "
            "(0 disables idle release)"
        )
        idle_release_singlenode_s = DEFAULT_IDLE_RELEASE_SINGLENODE_S
    else:
        idle_release_singlenode_s = float(raw_idle_single)

    if not provider_str:
        return None
    return LeaseSpec(
        provider=provider_str,
        partition=partition.strip(),
        account=account.strip(),
        max_nodes=max_nodes_val,
        max_concurrent_leases=max_concurrent_leases_val,
        time_limit=None if time_limit is None else str(time_limit),
        handover_lead=None if handover_lead is None else str(handover_lead),
        extra_args=extra_args,
        use_gres=use_gres,
        segment=segment_val,
        use_segment=use_segment,
        job_name=job_name.strip(),
        job_name_prefix=job_name_prefix.strip(),
        helper_extra_args=helper_extra_args,
        storage_mode=storage_mode,
        multi_node_mode=multi_node_mode,
        idle_release_multinode_s=idle_release_multinode_s,
        idle_release_singlenode_s=idle_release_singlenode_s,
    )


def _check_cmd_list(value: Any, where: str, errors: list[str]) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return ()
        try:
            tokens = shlex.split(cleaned)
        except ValueError as exc:
            errors.append(f"'{where}' has invalid shell quoting: {exc}")
            return ()
        return tuple(tokens)
    if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) for item in value):
        errors.append(f"'{where}' must be a command string or list of command argument strings")
        return ()
    if value and not value[0].strip():
        errors.append(f"'{where}[0]' must be a non-empty executable or command token")
        return ()
    return tuple(value)


def validate_access_block(
    block: Any, errors: list[str], *, where: str = "environment.access"
) -> AccessSpec | None:
    """Validate an ``environment.access`` mapping and return an :class:`AccessSpec`."""
    if block is None:
        return None
    if not isinstance(block, Mapping):
        errors.append(f"'{where}' must be a mapping")
        return None
    reject_unknown_keys(block, ACCESS_KEYS, errors, where=where)

    raw_skill = block.get("skill", "")
    if raw_skill is None:
        skill = ""
    elif not isinstance(raw_skill, str):
        errors.append(f"'{where}.skill' must be a string")
        skill = ""
    else:
        skill = raw_skill.strip()

    helper_cmd = _check_cmd_list(block.get("helper_cmd"), f"{where}.helper_cmd", errors)
    check_cmd = _check_cmd_list(block.get("check_cmd"), f"{where}.check_cmd", errors)
    reconnect_cmd = _check_cmd_list(block.get("reconnect_cmd"), f"{where}.reconnect_cmd", errors)
    auth_hint_cmd = _check_cmd_list(block.get("auth_hint_cmd"), f"{where}.auth_hint_cmd", errors)

    mount_map: dict[str, str] = {}
    raw_mount_map = block.get("mount_map")
    if raw_mount_map is not None:
        if not isinstance(raw_mount_map, Mapping):
            errors.append(f"'{where}.mount_map' must be a mapping of absolute POSIX paths")
        else:
            for rk, rv in raw_mount_map.items():
                if not isinstance(rk, str) or not rk.strip().startswith("/"):
                    errors.append(
                        f"'{where}.mount_map' key {rk!r} must be an absolute remote POSIX path"
                    )
                    continue
                if not isinstance(rv, str) or not rv.strip().startswith("/"):
                    errors.append(
                        f"'{where}.mount_map[{rk!r}]' must be an absolute local POSIX path"
                    )
                    continue
                mount_map[rk.strip()] = rv.strip()

    raw_poll = block.get("poll_interval_s", DEFAULT_ACCESS_POLL_INTERVAL_S)
    if raw_poll is None:
        poll_interval_s = DEFAULT_ACCESS_POLL_INTERVAL_S
    elif not _is_number(raw_poll) or float(raw_poll) <= 0:
        errors.append(f"'{where}.poll_interval_s' must be a positive number")
        poll_interval_s = DEFAULT_ACCESS_POLL_INTERVAL_S
    else:
        poll_interval_s = float(raw_poll)

    raw_retries = block.get("transient_retries", DEFAULT_ACCESS_TRANSIENT_RETRIES)
    if raw_retries is None:
        transient_retries = DEFAULT_ACCESS_TRANSIENT_RETRIES
    elif not _is_int(raw_retries) or int(raw_retries) < 0:
        errors.append(f"'{where}.transient_retries' must be an integer >= 0")
        transient_retries = DEFAULT_ACCESS_TRANSIENT_RETRIES
    else:
        transient_retries = int(raw_retries)

    return AccessSpec(
        skill=skill,
        helper_cmd=helper_cmd,
        check_cmd=check_cmd,
        reconnect_cmd=reconnect_cmd,
        auth_hint_cmd=auth_hint_cmd,
        mount_map=mount_map,
        poll_interval_s=poll_interval_s,
        transient_retries=transient_retries,
    )


def validate_environment_block(
    block: Any, errors: list[str], *, where: str = "environment"
) -> EnvironmentSpec | None:
    """Validate an ``environment`` mapping and return an :class:`EnvironmentSpec`."""
    if block is None:
        return None
    if not isinstance(block, Mapping):
        errors.append(f"'{where}' must be a mapping")
        return None
    reject_unknown_keys(block, ENVIRONMENT_KEYS, errors, where=where)

    kind = block.get("kind")
    if not isinstance(kind, str) or kind not in ENVIRONMENT_KINDS:
        errors.append(f"'{where}.kind' must be one of {ENVIRONMENT_KINDS}; got {kind!r}")
        kind_str = ""
    else:
        kind_str = kind

    python = block.get("python", "python3")
    if not _is_non_empty_str(python):
        errors.append(f"'{where}.python' must be a non-empty string")
        python = "python3"

    container_image = block.get("container_image")
    if container_image is not None and not _is_valid_container_image(container_image):
        errors.append(
            f"'{where}.container_image' must be a non-empty path or Enroot registry URI "
            "(without whitespace)"
        )
        container_image = None

    container_repo_path = block.get("container_repo_path", DEFAULT_CONTAINER_REPO_PATH)
    if container_repo_path is None:
        container_repo_path = DEFAULT_CONTAINER_REPO_PATH
    elif not isinstance(container_repo_path, str) or not container_repo_path.strip().startswith(
        "/"
    ):
        errors.append(f"'{where}.container_repo_path' must be an absolute container path")
        container_repo_path = DEFAULT_CONTAINER_REPO_PATH
    else:
        container_repo_path = container_repo_path.strip()

    mounts = _check_str_list(block.get("mounts"), f"{where}.mounts", errors)
    step_args = _check_str_list(block.get("step_args"), f"{where}.step_args", errors)

    autotuner_cache_dir = block.get("autotuner_cache_dir")
    if autotuner_cache_dir is not None and not _is_non_empty_str(autotuner_cache_dir):
        errors.append(f"'{where}.autotuner_cache_dir' must be a non-empty path string")
        autotuner_cache_dir = None

    triton_cache_dir = block.get("triton_cache_dir")
    if triton_cache_dir is not None and not _is_non_empty_str(triton_cache_dir):
        errors.append(f"'{where}.triton_cache_dir' must be a non-empty path string")
        triton_cache_dir = None

    flashinfer_cache_dir = block.get("flashinfer_cache_dir")
    if flashinfer_cache_dir is not None and not _is_non_empty_str(flashinfer_cache_dir):
        errors.append(f"'{where}.flashinfer_cache_dir' must be a non-empty path string")
        flashinfer_cache_dir = None

    raw_env_storage_mode = block.get("storage_mode")
    env_storage_mode_explicit = raw_env_storage_mode is not None
    env_storage_mode: StorageMode = "node_local"
    if env_storage_mode_explicit:
        if not isinstance(raw_env_storage_mode, str) or raw_env_storage_mode not in STORAGE_MODES:
            errors.append(
                f"'{where}.storage_mode' must be one of {STORAGE_MODES}; "
                f"got {raw_env_storage_mode!r}"
            )
        else:
            env_storage_mode = raw_env_storage_mode  # type: ignore[assignment]

    env = _check_env_mapping(block.get("env"), f"{where}.env", errors)
    setup = _check_str_list(block.get("setup"), f"{where}.setup", errors)

    spool = block.get("spool")
    if spool is not None and (not isinstance(spool, str) or not spool.startswith("/")):
        errors.append(f"'{where}.spool' must be an absolute path")
        spool = None

    gpn = block.get("gpus_per_node")
    gpn_val: int | None = None
    if gpn is not None:
        if not _is_int(gpn) or gpn < 1:
            errors.append(f"'{where}.gpus_per_node' must be an integer >= 1")
        else:
            gpn_val = int(gpn)

    session_wait = block.get("session_wait")
    if session_wait is not None:
        _check_duration(session_wait, f"{where}.session_wait", errors)

    raw_sessions = block.get("sessions")
    sessions: list[SessionPoolSpec] = []
    if raw_sessions is not None:
        if not isinstance(raw_sessions, list) or not raw_sessions:
            errors.append(f"'{where}.sessions' must be a non-empty list of session pool blocks")
        else:
            seen_names: set[str] = set()
            seen_spools: set[str] = set()
            for idx, item in enumerate(raw_sessions):
                parsed = _validate_session_pool(
                    item, idx, seen_names, seen_spools, errors, where=where
                )
                if parsed is not None:
                    sessions.append(parsed)

    raw_lease = block.get("lease")
    lease = _validate_lease(raw_lease, errors, where=f"{where}.lease")
    access = validate_access_block(block.get("access"), errors, where=f"{where}.access")
    if lease is not None:
        lease_sm_explicit = (
            isinstance(raw_lease, Mapping) and raw_lease.get("storage_mode") is not None
        )
        if not env_storage_mode_explicit:
            env_storage_mode = lease.storage_mode
        elif not lease_sm_explicit:
            lease = replace(lease, storage_mode=env_storage_mode)
        elif lease.storage_mode != env_storage_mode:
            errors.append(
                f"'{where}.storage_mode' ({env_storage_mode!r}) conflicts with "
                f"'{where}.lease.storage_mode' ({lease.storage_mode!r})"
            )

    if kind_str == "session_spool" and not sessions and not spool:
        errors.append(
            f"'{where}' with kind='session_spool' requires 'sessions' or an absolute 'spool' path"
        )
    if kind_str == "slurm_lease_spool":
        if lease is None:
            errors.append(f"'{where}' with kind='slurm_lease_spool' requires a 'lease' block")
        if not sessions and not spool:
            errors.append(f"'{where}' with kind='slurm_lease_spool' requires 'sessions' or 'spool'")

    if not kind_str:
        return None
    return EnvironmentSpec(
        kind=kind_str,
        python=str(python).strip(),
        container_image=None if container_image is None else str(container_image).strip(),
        container_repo_path=container_repo_path,
        mounts=mounts,
        step_args=step_args,
        autotuner_cache_dir=(
            None if autotuner_cache_dir is None else str(autotuner_cache_dir).strip()
        ),
        triton_cache_dir=None if triton_cache_dir is None else str(triton_cache_dir).strip(),
        flashinfer_cache_dir=(
            None if flashinfer_cache_dir is None else str(flashinfer_cache_dir).strip()
        ),
        storage_mode=env_storage_mode,
        env=env,
        setup=setup,
        spool=spool,
        sessions=tuple(sessions),
        lease=lease,
        gpus_per_node=gpn_val,
        session_wait=None if session_wait is None else str(session_wait),
        access=access,
    )


def validate_agents_block(
    block: Any,
    errors: list[str],
    *,
    known_roles: Sequence[str] = ("planner", "analyst", "optimizer", "challenger", "executor"),
    where: str = "agents",
) -> dict[str, Any]:
    """Validate an ``agents`` block (closed keys, explicit backend names)."""
    if block is None:
        return {}
    if not isinstance(block, Mapping):
        errors.append(f"'{where}' must be a mapping")
        return {}
    reject_unknown_keys(block, AGENTS_TOP_KEYS, errors, where=where)

    def _check_entry(entry: Any, entry_where: str) -> None:
        if entry is None:
            return
        if not isinstance(entry, Mapping):
            errors.append(f"'{entry_where}' must be a mapping")
            return
        reject_unknown_keys(entry, AGENT_ENTRY_KEYS, errors, where=entry_where)
        backend = entry.get("backend")
        if backend is not None and (not isinstance(backend, str) or backend not in AGENT_BACKENDS):
            errors.append(
                f"'{entry_where}.backend' must be one of {AGENT_BACKENDS}; got {backend!r}"
            )
        for key in ("model", "reasoning_effort"):
            val = entry.get(key)
            if val is not None and not _is_non_empty_str(val):
                errors.append(f"'{entry_where}.{key}' must be a non-empty string")
        servers = entry.get("extra_mcp_servers")
        if servers is not None and not isinstance(servers, Mapping):
            errors.append(f"'{entry_where}.extra_mcp_servers' must be a mapping")

    if "defaults" in block:
        _check_entry(block["defaults"], f"{where}.defaults")
    roles_block = block.get("roles")
    if roles_block is not None:
        if not isinstance(roles_block, Mapping):
            errors.append(f"'{where}.roles' must be a mapping")
        else:
            reject_unknown_keys(roles_block, known_roles, errors, where=f"{where}.roles")
            for role, cfg in roles_block.items():
                if role in known_roles:
                    _check_entry(cfg, f"{where}.roles.{role}")
    return copy.deepcopy(dict(block))


def validate_site_dict(data: Mapping[str, Any]) -> tuple[SiteSpec | None, list[str]]:
    """Validate a raw ``site.yaml`` mapping; returns ``(SiteSpec | None, errors)``."""
    if not isinstance(data, Mapping):
        return None, ["site.yaml root must be a YAML mapping"]
    errors: list[str] = []
    reject_unknown_keys(data, SITE_TOP_LEVEL_KEYS, errors)

    repo = data.get("trtllm_repo_path")
    if repo is not None and not _is_non_empty_str(repo):
        errors.append("'trtllm_repo_path' must be a non-empty string")
        repo = None

    device = validate_device_block(data.get("device"), errors)
    environment = validate_environment_block(data.get("environment"), errors)
    agents = validate_agents_block(data.get("agents"), errors)

    if errors:
        return None, errors
    return (
        SiteSpec(
            trtllm_repo_path=None if repo is None else str(repo).strip(),
            device=device,
            environment=environment,
            agents=agents,
            raw=copy.deepcopy(dict(data)),
        ),
        [],
    )


def load_and_validate_site_yaml(path: str | Path) -> SiteSpec:
    """Load and strictly validate a ``site.yaml`` file."""
    file_path = Path(path)
    try:
        raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise SiteSchemaError(f"failed to read site YAML '{file_path}': {exc}") from exc
    if raw is None:
        raw = {}
    spec, errors = validate_site_dict(raw)
    if errors or spec is None:
        bullet_list = "\n  - ".join(errors)
        raise SiteSchemaError(f"invalid site YAML '{file_path}':\n  - {bullet_list}")
    return spec


def merge_site_into_task(
    site: SiteSpec | Mapping[str, Any],
    task_data: Mapping[str, Any],
) -> dict[str, Any]:
    """Overlay ``site`` defaults underneath ``task_data`` without overwriting task values.

    - ``identity.trtllm_repo_path`` inherits ``site.trtllm_repo_path`` when omitted.
    - ``identity.arch`` is intentionally NOT inferred from ``site.device.arch`` so
      ``task.yaml`` always locks its target architecture explicitly.
    - ``device`` and ``environment`` merge key-by-key (with ``environment.env``
      deep-merged and task keys winning).
    - ``agents.defaults`` and ``agents.roles.<role>`` merge with task overrides winning.
    """
    site_dict = site.to_dict() if isinstance(site, SiteSpec) else copy.deepcopy(dict(site))
    merged = copy.deepcopy(dict(task_data))

    if site_dict.get("trtllm_repo_path"):
        identity = merged.get("identity")
        if isinstance(identity, dict) and not identity.get("trtllm_repo_path"):
            identity["trtllm_repo_path"] = site_dict["trtllm_repo_path"]

    if "device" in site_dict:
        task_device = merged.get("device")
        if task_device is None:
            merged["device"] = copy.deepcopy(site_dict["device"])
        elif isinstance(task_device, dict) and isinstance(site_dict["device"], Mapping):
            merged["device"] = {**copy.deepcopy(dict(site_dict["device"])), **task_device}

    if "environment" in site_dict:
        task_env = merged.get("environment")
        if task_env is None:
            merged["environment"] = copy.deepcopy(site_dict["environment"])
        elif isinstance(task_env, dict) and isinstance(site_dict["environment"], Mapping):
            base_env = copy.deepcopy(dict(site_dict["environment"]))
            combined_env_vars = {
                **(base_env.get("env") or {}),
                **(task_env.get("env") or {}),
            }
            combined = {**base_env, **task_env}
            if isinstance(base_env.get("lease"), Mapping) and isinstance(
                task_env.get("lease"), Mapping
            ):
                combined["lease"] = {**dict(base_env["lease"]), **dict(task_env["lease"])}
            if isinstance(base_env.get("access"), Mapping) and isinstance(
                task_env.get("access"), Mapping
            ):
                merged_access = {**dict(base_env["access"]), **dict(task_env["access"])}
                if isinstance(base_env["access"].get("mount_map"), Mapping) and isinstance(
                    task_env["access"].get("mount_map"), Mapping
                ):
                    merged_access["mount_map"] = {
                        **dict(base_env["access"]["mount_map"]),
                        **dict(task_env["access"]["mount_map"]),
                    }
                combined["access"] = merged_access
            if (
                "storage_mode" in task_env
                and isinstance(combined.get("lease"), dict)
                and not (
                    isinstance(task_env.get("lease"), Mapping)
                    and "storage_mode" in task_env["lease"]
                )
            ):
                combined["lease"]["storage_mode"] = task_env["storage_mode"]
            if combined_env_vars:
                combined["env"] = combined_env_vars
            merged["environment"] = combined

    if "agents" in site_dict and isinstance(site_dict["agents"], Mapping):
        site_agents = copy.deepcopy(dict(site_dict["agents"]))
        task_agents = merged.get("agents")
        if task_agents is None:
            merged["agents"] = site_agents
        elif isinstance(task_agents, dict):
            combined_agents: dict[str, Any] = {}
            if "defaults" in site_agents or "defaults" in task_agents:
                combined_agents["defaults"] = {
                    **(site_agents.get("defaults") or {}),
                    **(task_agents.get("defaults") or {}),
                }
            if "roles" in site_agents or "roles" in task_agents:
                site_roles = site_agents.get("roles") or {}
                task_roles = task_agents.get("roles") or {}
                roles_out: dict[str, Any] = {}
                for role_name in set(site_roles) | set(task_roles):
                    roles_out[role_name] = {
                        **(site_roles.get(role_name) or {}),
                        **(task_roles.get(role_name) or {}),
                    }
                combined_agents["roles"] = roles_out
            for extra_key in set(task_agents) - {"defaults", "roles"}:
                combined_agents[extra_key] = task_agents[extra_key]
            merged["agents"] = combined_agents

    return merged


__all__ = [
    "ACCESS_KEYS",
    "AGENT_BACKENDS",
    "AGENT_ENTRY_KEYS",
    "AGENTS_TOP_KEYS",
    "ARCH_PATTERN",
    "AccessSpec",
    "DEFAULT_ACCESS_POLL_INTERVAL_S",
    "DEFAULT_ACCESS_TRANSIENT_RETRIES",
    "DEFAULT_CONTAINER_REPO_PATH",
    "DEFAULT_IDLE_RELEASE_MULTINODE_S",
    "DEFAULT_IDLE_RELEASE_SINGLENODE_S",
    "DEFAULT_MAX_CONCURRENT_LEASES",
    "DEVICE_KEYS",
    "DeviceSpec",
    "ENVIRONMENT_KEYS",
    "ENVIRONMENT_KINDS",
    "EnvironmentSpec",
    "LEASE_KEYS",
    "LEASE_PROVIDER_PATTERN",
    "LEASE_PROVIDERS",
    "LeaseSpec",
    "MULTI_NODE_MODES",
    "MultiNodeMode",
    "POOL_ROLES",
    "SESSION_NAME_PATTERN",
    "SESSION_POOL_KEYS",
    "SITE_TOP_LEVEL_KEYS",
    "STORAGE_MODES",
    "SessionPoolSpec",
    "SiteSchemaError",
    "SiteSpec",
    "StorageMode",
    "load_and_validate_site_yaml",
    "merge_site_into_task",
    "normalize_autotuner_cache_path",
    "reject_unknown_keys",
    "validate_access_block",
    "validate_agents_block",
    "validate_device_block",
    "validate_environment_block",
    "validate_site_dict",
]
