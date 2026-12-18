# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Structured persistent operations blackboard and distilled Python execution recipes.

Persists cluster operational knowledge under ``<workspace>/ops_memory/`` with POSIX atomic
writes and cross-thread / cross-process advisory file locking:

- ``recipes.yaml``: Executor verified recipe revisions layered on top of
  :data:`BUILTIN_DISTILLED_RECIPES` (deduplicated by ``recipe_sha1``).
- ``bad_nodes.yaml``: TTL-expiring faulty GPU/node quarantine list feeding ``--exclude``.
- ``env_quirks.yaml``: Cluster-specific symptoms, mitigations, and env patches deduplicated
  by ``(site_id, key)`` with hit counters.
- ``cluster_health.yaml``: Rolling per-site health, queue latency, and failure statistics.
"""

from __future__ import annotations

import contextlib
import copy
import fcntl
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import yaml

from .tcb import compute_exec_recipe_sha1

OPS_MEMORY_DIRNAME = "ops_memory"
RECIPES_FILENAME = "recipes.yaml"
BAD_NODES_FILENAME = "bad_nodes.yaml"
ENV_QUIRKS_FILENAME = "env_quirks.yaml"
CLUSTER_HEALTH_FILENAME = "cluster_health.yaml"
LOCK_FILENAME = ".ops_memory.lock"

DEFAULT_BAD_NODE_TTL_S: float = 14400.0
DEFAULT_SUMMARY_MAX_CHARS: int = 4000
MAX_QUEUE_SAMPLES_PER_SITE: int = 32


def _epoch_to_iso(ts: float) -> str:
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat(timespec="seconds")


def _write_text_atomic(path: Path, text: str, *, mode: int = 0o666) -> None:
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


def _dump_yaml_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    text = yaml.safe_dump(dict(payload), sort_keys=True, allow_unicode=True)
    _write_text_atomic(path, text)


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return dict(raw) if isinstance(raw, Mapping) else {}


@dataclass(frozen=True)
class DistilledRecipe:
    """First-class execution recipe describing a battle-tested Python launch pathway."""

    recipe_id: str
    mode: str
    description: str
    supported_topologies: tuple[str, ...]
    guarantees: tuple[str, ...]
    recipe_sha1: str
    parameters: dict[str, Any] = field(default_factory=dict)
    builtin: bool = True
    verified_sites: tuple[str, ...] = ()
    recorded_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize this recipe to a YAML/JSON-safe dictionary."""
        out: dict[str, Any] = {
            "recipe_id": self.recipe_id,
            "mode": self.mode,
            "description": self.description,
            "supported_topologies": list(self.supported_topologies),
            "guarantees": list(self.guarantees),
            "recipe_sha1": self.recipe_sha1,
            "builtin": self.builtin,
        }
        if self.parameters:
            out["parameters"] = copy.deepcopy(self.parameters)
        if self.verified_sites:
            out["verified_sites"] = list(self.verified_sites)
        if self.recorded_at:
            out["recorded_at"] = self.recorded_at
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DistilledRecipe:
        """Deserialize a :class:`DistilledRecipe` from a plain mapping."""
        if not isinstance(data, Mapping):
            raise ValueError("DistilledRecipe payload must be a mapping")
        recipe_id = str(data["recipe_id"]).strip()
        mode = str(data["mode"]).strip()
        description = str(data.get("description") or "").strip()
        topologies = tuple(
            str(item).strip()
            for item in (data.get("supported_topologies") or ())
            if str(item).strip()
        )
        guarantees = tuple(
            str(item).strip() for item in (data.get("guarantees") or ()) if str(item).strip()
        )
        raw_params = data.get("parameters")
        params = copy.deepcopy(dict(raw_params)) if isinstance(raw_params, Mapping) else {}
        sha1 = str(data.get("recipe_sha1") or "").strip().lower()
        if not sha1:
            sha1 = compute_exec_recipe_sha1(
                _recipe_digest_payload(
                    recipe_id=recipe_id,
                    mode=mode,
                    supported_topologies=topologies,
                    guarantees=guarantees,
                    parameters=params,
                )
            )
        verified = tuple(
            str(s).strip() for s in (data.get("verified_sites") or ()) if str(s).strip()
        )
        return cls(
            recipe_id=recipe_id,
            mode=mode,
            description=description,
            supported_topologies=topologies,
            guarantees=guarantees,
            recipe_sha1=sha1,
            parameters=params,
            builtin=bool(data.get("builtin", False)),
            verified_sites=verified,
            recorded_at=str(data.get("recorded_at") or ""),
        )


def _recipe_digest_payload(
    *,
    recipe_id: str,
    mode: str,
    supported_topologies: Sequence[str],
    guarantees: Sequence[str],
    parameters: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "recipe_id": recipe_id.strip(),
        "mode": mode.strip(),
        "supported_topologies": sorted(
            str(t).strip() for t in supported_topologies if str(t).strip()
        ),
        "guarantees": sorted(str(g).strip() for g in guarantees if str(g).strip()),
        "parameters": copy.deepcopy(dict(parameters or {})),
    }


def _make_builtin_recipe(
    *,
    recipe_id: str,
    mode: str,
    description: str,
    supported_topologies: tuple[str, ...],
    guarantees: tuple[str, ...],
    parameters: dict[str, Any],
) -> DistilledRecipe:
    sha1 = compute_exec_recipe_sha1(
        _recipe_digest_payload(
            recipe_id=recipe_id,
            mode=mode,
            supported_topologies=supported_topologies,
            guarantees=guarantees,
            parameters=parameters,
        )
    )
    return DistilledRecipe(
        recipe_id=recipe_id,
        mode=mode,
        description=description,
        supported_topologies=supported_topologies,
        guarantees=guarantees,
        recipe_sha1=sha1,
        parameters=parameters,
        builtin=True,
    )


BUILTIN_DISTILLED_RECIPES: tuple[DistilledRecipe, ...] = (
    _make_builtin_recipe(
        recipe_id="distilled_single_node_spool",
        mode="single_node_spool",
        description=(
            "Single-node (1N) shared spool reuse with 10m idle lease release, "
            "AIPERF_HTTP_KEEPALIVE_TIMEOUT=4, and LM_EVAL num_concurrent=32."
        ),
        supported_topologies=("1N_agg", "1N_dev", "1N_bench"),
        guarantees=(
            "1N shared spool reuse across consecutive jobs",
            "10m idle lease release (idle_release_singlenode_s=600)",
            "AIPERF_HTTP_KEEPALIVE_TIMEOUT=4",
            "LM_EVAL num_concurrent=32",
            "per-lease orphan recovery isolation and duplicate-job admission guard",
        ),
        parameters={
            "nodes": 1,
            "idle_release_s": 600,
            "env": {
                "AIPERF_HTTP_KEEPALIVE_TIMEOUT": "4",
                "LM_EVAL_NUM_CONCURRENT": "32",
            },
        },
    ),
    _make_builtin_recipe(
        recipe_id="distilled_nvl72_gang_py_rsh",
        mode="gang_py_rsh",
        description=(
            "Multi-node (2N..8N) NVL72 --segment=N exact-size Gang lease with py_rsh PATH "
            "ssh-shim, kernel-route dynamic OMPI_MCA_btl_tcp_if_include, node-local /tmp "
            "Triton cache, unified AutoTuner cache, and 5m idle lease release."
        ),
        supported_topologies=(
            "2N_agg",
            "4N_agg",
            "8N_agg",
            "2N_disagg",
            "4N_disagg",
            "8N_disagg",
            "2N_to_8N_nvl72_gang",
        ),
        guarantees=(
            "exact-size 2N..8N NVL72 --segment=N Gang matching",
            "py_rsh PATH ssh-shim for intra-allocation remote launch",
            "kernel-route dynamic OMPI_MCA_btl_tcp_if_include detection",
            "node-local /tmp Triton cache isolation",
            "unified shared AutoTuner cache across ranks",
            "5m idle lease release (idle_release_multinode_s=300)",
        ),
        parameters={
            "min_nodes": 2,
            "max_nodes": 8,
            "use_segment": True,
            "exact_size_gang": True,
            "rsh_transport": "py_rsh_path_shim",
            "ompi_nic_detection": "kernel_route_dynamic_btl_tcp_if_include",
            "triton_cache_scope": "node_local_tmp",
            "autotuner_cache_scope": "unified_shared",
            "idle_release_s": 300,
        },
    ),
    _make_builtin_recipe(
        recipe_id="distilled_multistep_broker",
        mode="multistep_broker",
        description=(
            "2..8 step containerized broker submit-steps fallback with 7200s disaggregated "
            "wall timeout and 5s early-crash fail-fast monitoring."
        ),
        supported_topologies=(
            "2step_disagg",
            "4step_disagg",
            "8step_disagg",
            "2_to_8_step_broker_fallback",
        ),
        guarantees=(
            "containerized broker submit-steps fallback (2..8 steps)",
            "7200s Disagg execution timeout",
            "5s early-crash fail-fast step supervision",
        ),
        parameters={
            "min_steps": 2,
            "max_steps": 8,
            "submission_api": "broker_submit_steps",
            "disagg_timeout_s": 7200,
            "early_crash_fail_fast_s": 5,
        },
    ),
    _make_builtin_recipe(
        recipe_id="distilled_multistep_slurm",
        mode="multistep_slurm",
        description=(
            "Native Slurm multi-step sbatch execution with --kill-on-bad-exit=1 and "
            "set -m process-group cleanup."
        ),
        supported_topologies=("multinode_native_slurm", "disagg_native_slurm"),
        guarantees=(
            "native Slurm multi-step sbatch orchestration",
            "--kill-on-bad-exit=1 step fault teardown",
            "set -m process-group cleanup on exit/failure",
        ),
        parameters={
            "submission_api": "native_slurm_sbatch",
            "srun_flags": ["--kill-on-bad-exit=1"],
            "shell_job_control": "set -m",
            "process_group_cleanup": True,
        },
    ),
)

BUILTIN_DISTILLED_RECIPES_BY_ID: dict[str, DistilledRecipe] = {
    recipe.recipe_id: recipe for recipe in BUILTIN_DISTILLED_RECIPES
}


class OpsMemoryStore:
    """Thread- and process-safe disk-backed operational memory under ``<workspace>/ops_memory/``."""

    def __init__(self, ops_dir: str | Path) -> None:
        self.ops_dir = Path(ops_dir).resolve()
        self.recipes_path = self.ops_dir / RECIPES_FILENAME
        self.bad_nodes_path = self.ops_dir / BAD_NODES_FILENAME
        self.env_quirks_path = self.ops_dir / ENV_QUIRKS_FILENAME
        self.cluster_health_path = self.ops_dir / CLUSTER_HEALTH_FILENAME
        self._lock_path = self.ops_dir / LOCK_FILENAME
        self._thread_lock = threading.RLock()

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        self.ops_dir.mkdir(parents=True, exist_ok=True)
        with self._thread_lock:
            fd = os.open(self._lock_path, os.O_CREAT | os.O_RDWR, 0o666)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    # --------------------------------------------------------------- recipes

    def _read_custom_recipes_unlocked(self) -> list[DistilledRecipe]:
        data = _load_yaml_dict(self.recipes_path)
        raw_items = data.get("recipes")
        if not isinstance(raw_items, list):
            return []
        out: list[DistilledRecipe] = []
        for entry in raw_items:
            if not isinstance(entry, Mapping):
                continue
            try:
                out.append(DistilledRecipe.from_dict(entry))
            except (KeyError, TypeError, ValueError):
                continue
        return out

    def list_recipes(self, *, include_builtin: bool = True) -> list[DistilledRecipe]:
        """Return registered execution recipes (built-in distilled recipes plus verified revisions)."""
        with self._locked():
            custom = self._read_custom_recipes_unlocked()
        if not include_builtin:
            return custom
        seen_sha1: set[str] = set()
        merged: list[DistilledRecipe] = []
        for recipe in (*BUILTIN_DISTILLED_RECIPES, *custom):
            if recipe.recipe_sha1 in seen_sha1:
                continue
            seen_sha1.add(recipe.recipe_sha1)
            merged.append(recipe)
        return merged

    def get_recipe(self, recipe_id: str) -> DistilledRecipe | None:
        """Look up the latest registered recipe matching ``recipe_id``."""
        target = str(recipe_id).strip()
        if not target:
            return None
        with self._locked():
            custom = self._read_custom_recipes_unlocked()
        for recipe in reversed(custom):
            if recipe.recipe_id == target:
                return recipe
        return BUILTIN_DISTILLED_RECIPES_BY_ID.get(target)

    def get_recipe_by_sha1(self, recipe_sha1: str) -> DistilledRecipe | None:
        """Look up a built-in or recorded recipe by exact ``recipe_sha1``."""
        target = str(recipe_sha1).strip().lower()
        if not target:
            return None
        for recipe in self.list_recipes(include_builtin=True):
            if recipe.recipe_sha1 == target:
                return recipe
        return None

    def record_recipe(
        self,
        recipe_id: str,
        *,
        mode: str,
        description: str,
        supported_topologies: Sequence[str] = (),
        guarantees: Sequence[str] = (),
        parameters: Mapping[str, Any] | None = None,
        verified_site: str = "",
        recipe_sha1: str = "",
        now: float | None = None,
    ) -> DistilledRecipe:
        """Persist a verified execution recipe version, deduplicated by ``recipe_sha1``."""
        clean_id = str(recipe_id).strip()
        clean_mode = str(mode).strip()
        if not clean_id:
            raise ValueError("recipe_id must be a non-empty string")
        if not clean_mode:
            raise ValueError("mode must be a non-empty string")

        topologies = tuple(str(t).strip() for t in supported_topologies if str(t).strip())
        clean_guarantees = tuple(str(g).strip() for g in guarantees if str(g).strip())
        params = copy.deepcopy(dict(parameters or {}))
        sha1 = str(recipe_sha1).strip().lower() or compute_exec_recipe_sha1(
            _recipe_digest_payload(
                recipe_id=clean_id,
                mode=clean_mode,
                supported_topologies=topologies,
                guarantees=clean_guarantees,
                parameters=params,
            )
        )
        site = str(verified_site).strip()
        ts = time.time() if now is None else float(now)

        with self._locked():
            for builtin in BUILTIN_DISTILLED_RECIPES:
                if builtin.recipe_sha1 == sha1:
                    return builtin

            existing = self._read_custom_recipes_unlocked()
            for idx, item in enumerate(existing):
                if item.recipe_sha1 == sha1:
                    sites = list(item.verified_sites)
                    if site and site not in sites:
                        sites.append(site)
                    updated = DistilledRecipe(
                        recipe_id=item.recipe_id,
                        mode=item.mode,
                        description=item.description or description.strip(),
                        supported_topologies=item.supported_topologies,
                        guarantees=item.guarantees,
                        recipe_sha1=item.recipe_sha1,
                        parameters=item.parameters,
                        builtin=False,
                        verified_sites=tuple(sites),
                        recorded_at=item.recorded_at or _epoch_to_iso(ts),
                    )
                    existing[idx] = updated
                    _dump_yaml_atomic(
                        self.recipes_path,
                        {"recipes": [r.to_dict() for r in existing]},
                    )
                    return updated

            created = DistilledRecipe(
                recipe_id=clean_id,
                mode=clean_mode,
                description=description.strip(),
                supported_topologies=topologies,
                guarantees=clean_guarantees,
                recipe_sha1=sha1,
                parameters=params,
                builtin=False,
                verified_sites=(site,) if site else (),
                recorded_at=_epoch_to_iso(ts),
            )
            existing.append(created)
            _dump_yaml_atomic(
                self.recipes_path,
                {"recipes": [r.to_dict() for r in existing]},
            )
            return created

    # ------------------------------------------------------------- bad_nodes

    def _read_bad_nodes_unlocked(self) -> list[dict[str, Any]]:
        data = _load_yaml_dict(self.bad_nodes_path)
        entries = data.get("bad_nodes")
        if not isinstance(entries, list):
            return []
        return [dict(item) for item in entries if isinstance(item, Mapping)]

    def quarantine_node(
        self,
        site_id: str,
        node_name: str,
        *,
        reason: str,
        ttl_s: float = DEFAULT_BAD_NODE_TTL_S,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Quarantine a faulty compute node with TTL expiration."""
        clean_site = str(site_id).strip()
        clean_node = str(node_name).strip()
        if not clean_site:
            raise ValueError("site_id must be a non-empty string")
        if not clean_node:
            raise ValueError("node_name must be a non-empty string")
        if isinstance(ttl_s, bool) or float(ttl_s) <= 0.0:
            raise ValueError(f"ttl_s must be positive; got {ttl_s!r}")

        ts = time.time() if now is None else float(now)
        expires_at = ts + float(ttl_s)
        clean_reason = str(reason).strip()

        with self._locked():
            entries = self._read_bad_nodes_unlocked()
            updated_entry: dict[str, Any] | None = None
            for idx, entry in enumerate(entries):
                if (
                    str(entry.get("site_id", "")).strip() == clean_site
                    and str(entry.get("node_name", "")).strip() == clean_node
                ):
                    hits = int(entry.get("hits", 1) or 1) + 1
                    updated_entry = {
                        "site_id": clean_site,
                        "node_name": clean_node,
                        "reason": clean_reason,
                        "ttl_s": float(ttl_s),
                        "quarantined_at": ts,
                        "quarantined_at_iso": _epoch_to_iso(ts),
                        "expires_at": expires_at,
                        "expires_at_iso": _epoch_to_iso(expires_at),
                        "hits": hits,
                    }
                    entries[idx] = updated_entry
                    break
            if updated_entry is None:
                updated_entry = {
                    "site_id": clean_site,
                    "node_name": clean_node,
                    "reason": clean_reason,
                    "ttl_s": float(ttl_s),
                    "quarantined_at": ts,
                    "quarantined_at_iso": _epoch_to_iso(ts),
                    "expires_at": expires_at,
                    "expires_at_iso": _epoch_to_iso(expires_at),
                    "hits": 1,
                }
                entries.append(updated_entry)
            entries.sort(key=lambda e: (str(e.get("site_id", "")), str(e.get("node_name", ""))))
            _dump_yaml_atomic(self.bad_nodes_path, {"bad_nodes": entries})
            return copy.deepcopy(updated_entry)

    def active_excluded_nodes(self, site_id: str, *, now: float | None = None) -> list[str]:
        """Return sorted non-expired quarantined node names for ``site_id``."""
        clean_site = str(site_id).strip()
        if not clean_site:
            return []
        ts = time.time() if now is None else float(now)
        with self._locked():
            entries = self._read_bad_nodes_unlocked()
        active: set[str] = set()
        for entry in entries:
            if str(entry.get("site_id", "")).strip() != clean_site:
                continue
            try:
                expires_at = float(entry.get("expires_at", 0.0))
            except (TypeError, ValueError):
                continue
            if expires_at > ts:
                node = str(entry.get("node_name", "")).strip()
                if node:
                    active.add(node)
        return sorted(active)

    def all_active_bad_nodes(self, *, now: float | None = None) -> list[dict[str, Any]]:
        """Return all non-expired quarantined node records across all sites."""
        ts = time.time() if now is None else float(now)
        with self._locked():
            entries = self._read_bad_nodes_unlocked()
        active: list[dict[str, Any]] = []
        for entry in entries:
            try:
                expires_at = float(entry.get("expires_at", 0.0))
            except (TypeError, ValueError):
                continue
            if expires_at > ts:
                item = copy.deepcopy(entry)
                item["remaining_s"] = round(expires_at - ts, 1)
                active.append(item)
        active.sort(key=lambda e: (str(e.get("site_id", "")), str(e.get("node_name", ""))))
        return active

    def clear_expired(self, now: float | None = None) -> int:
        """Remove expired quarantine entries from ``bad_nodes.yaml`` and return count removed."""
        ts = time.time() if now is None else float(now)
        with self._locked():
            entries = self._read_bad_nodes_unlocked()
            kept: list[dict[str, Any]] = []
            removed = 0
            for entry in entries:
                try:
                    expires_at = float(entry.get("expires_at", 0.0))
                except (TypeError, ValueError):
                    removed += 1
                    continue
                if expires_at > ts:
                    kept.append(entry)
                else:
                    removed += 1
            if removed > 0:
                _dump_yaml_atomic(self.bad_nodes_path, {"bad_nodes": kept})
            return removed

    # ------------------------------------------------------------ env_quirks

    def _read_quirks_unlocked(self) -> list[dict[str, Any]]:
        data = _load_yaml_dict(self.env_quirks_path)
        entries = data.get("env_quirks")
        if not isinstance(entries, list):
            return []
        return [dict(item) for item in entries if isinstance(item, Mapping)]

    def record_quirk(
        self,
        site_id: str,
        key: str,
        *,
        symptom: str,
        mitigation: str,
        env_patch: Mapping[str, str] | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Record a cluster quirk deduplicated by ``(site_id, key)``, incrementing ``hits``."""
        clean_site = str(site_id).strip()
        clean_key = str(key).strip()
        if not clean_site:
            raise ValueError("site_id must be a non-empty string")
        if not clean_key:
            raise ValueError("key must be a non-empty string")

        ts = time.time() if now is None else float(now)
        patch = (
            {str(k).strip(): str(v) for k, v in env_patch.items() if str(k).strip()}
            if env_patch
            else {}
        )

        with self._locked():
            entries = self._read_quirks_unlocked()
            updated_entry: dict[str, Any] | None = None
            for idx, entry in enumerate(entries):
                if (
                    str(entry.get("site_id", "")).strip() == clean_site
                    and str(entry.get("key", "")).strip() == clean_key
                ):
                    existing_patch = entry.get("env_patch")
                    merged_patch = (
                        dict(existing_patch) if isinstance(existing_patch, Mapping) else {}
                    )
                    merged_patch.update(patch)
                    hits = int(entry.get("hits", 1) or 1) + 1
                    updated_entry = {
                        "site_id": clean_site,
                        "key": clean_key,
                        "symptom": str(symptom).strip(),
                        "mitigation": str(mitigation).strip(),
                        "env_patch": merged_patch,
                        "hits": hits,
                        "first_seen_at": float(entry.get("first_seen_at", ts)),
                        "first_seen_at_iso": str(
                            entry.get("first_seen_at_iso") or _epoch_to_iso(ts)
                        ),
                        "last_seen_at": ts,
                        "last_seen_at_iso": _epoch_to_iso(ts),
                    }
                    entries[idx] = updated_entry
                    break
            if updated_entry is None:
                updated_entry = {
                    "site_id": clean_site,
                    "key": clean_key,
                    "symptom": str(symptom).strip(),
                    "mitigation": str(mitigation).strip(),
                    "env_patch": patch,
                    "hits": 1,
                    "first_seen_at": ts,
                    "first_seen_at_iso": _epoch_to_iso(ts),
                    "last_seen_at": ts,
                    "last_seen_at_iso": _epoch_to_iso(ts),
                }
                entries.append(updated_entry)
            entries.sort(
                key=lambda e: (
                    str(e.get("site_id", "")),
                    -int(e.get("hits", 0) or 0),
                    str(e.get("key", "")),
                )
            )
            _dump_yaml_atomic(self.env_quirks_path, {"env_quirks": entries})
            return copy.deepcopy(updated_entry)

    def quirks_for_site(self, site_id: str) -> list[dict[str, Any]]:
        """Return recorded environment quirks for ``site_id`` ordered by frequency."""
        clean_site = str(site_id).strip()
        if not clean_site:
            return []
        with self._locked():
            entries = self._read_quirks_unlocked()
        matched = [
            copy.deepcopy(entry)
            for entry in entries
            if str(entry.get("site_id", "")).strip() == clean_site
        ]
        matched.sort(key=lambda e: (-int(e.get("hits", 0) or 0), str(e.get("key", ""))))
        return matched

    def all_quirks(self) -> list[dict[str, Any]]:
        """Return all recorded environment quirks across all sites."""
        with self._locked():
            entries = self._read_quirks_unlocked()
        out = [copy.deepcopy(entry) for entry in entries]
        out.sort(
            key=lambda e: (
                str(e.get("site_id", "")),
                -int(e.get("hits", 0) or 0),
                str(e.get("key", "")),
            )
        )
        return out

    # -------------------------------------------------------- cluster_health

    def _read_health_unlocked(self) -> dict[str, dict[str, Any]]:
        data = _load_yaml_dict(self.cluster_health_path)
        sites = data.get("sites")
        if not isinstance(sites, Mapping):
            return {}
        return {
            str(sid): dict(info)
            for sid, info in sites.items()
            if str(sid).strip() and isinstance(info, Mapping)
        }

    def update_site_health(
        self,
        site_id: str,
        *,
        status: str,
        reason: str = "",
        avg_queue_s: float | None = None,
        recent_failures: int = 0,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Update per-site health status and rolling queue/failure statistics."""
        clean_site = str(site_id).strip()
        clean_status = str(status).strip().lower()
        if not clean_site:
            raise ValueError("site_id must be a non-empty string")
        if not clean_status:
            raise ValueError("status must be a non-empty string")
        if isinstance(recent_failures, bool) or int(recent_failures) < 0:
            raise ValueError(f"recent_failures must be a non-negative int; got {recent_failures!r}")

        ts = time.time() if now is None else float(now)
        failures = int(recent_failures)
        queue_val = None if avg_queue_s is None else float(avg_queue_s)

        with self._locked():
            sites = self._read_health_unlocked()
            prev = sites.get(clean_site, {})
            prev_samples = [
                float(v)
                for v in (prev.get("queue_samples") or ())
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            ]
            if queue_val is not None:
                prev_samples.append(queue_val)
                prev_samples = prev_samples[-MAX_QUEUE_SAMPLES_PER_SITE:]

            rolling_avg = round(sum(prev_samples) / len(prev_samples), 2) if prev_samples else None
            total_updates = int(prev.get("total_updates", 0) or 0) + 1
            cumulative_failures = int(prev.get("cumulative_failures", 0) or 0) + failures

            record: dict[str, Any] = {
                "site_id": clean_site,
                "status": clean_status,
                "reason": str(reason).strip(),
                "avg_queue_s": queue_val,
                "rolling_avg_queue_s": rolling_avg,
                "recent_failures": failures,
                "cumulative_failures": cumulative_failures,
                "total_updates": total_updates,
                "queue_samples": prev_samples,
                "updated_at": ts,
                "updated_at_iso": _epoch_to_iso(ts),
            }
            sites[clean_site] = record
            _dump_yaml_atomic(self.cluster_health_path, {"sites": sites})
            return copy.deepcopy(record)

    def get_site_health(self, site_id: str) -> dict[str, Any] | None:
        """Return latest persisted health record for ``site_id``."""
        clean_site = str(site_id).strip()
        if not clean_site:
            return None
        with self._locked():
            sites = self._read_health_unlocked()
        entry = sites.get(clean_site)
        return copy.deepcopy(entry) if entry is not None else None

    def all_site_health(self) -> dict[str, dict[str, Any]]:
        """Return all persisted site health records keyed by ``site_id``."""
        with self._locked():
            sites = self._read_health_unlocked()
        return {sid: copy.deepcopy(sites[sid]) for sid in sorted(sites)}

    # ------------------------------------------ context summary & export

    def format_summary(
        self,
        *,
        max_chars: int = DEFAULT_SUMMARY_MAX_CHARS,
        now: float | None = None,
    ) -> str:
        """Render a compact Markdown summary for injection into Executor prompts."""
        ts = time.time() if now is None else float(now)
        recipes = self.list_recipes(include_builtin=True)
        bad_nodes = self.all_active_bad_nodes(now=ts)
        health = self.all_site_health()
        quirks = self.all_quirks()

        sections: list[str] = []

        recipe_lines = ["### Registered Execution Recipes"]
        for r in recipes:
            tag = "builtin" if r.builtin else "verified-custom"
            topo = ", ".join(r.supported_topologies[:4]) or "-"
            recipe_lines.append(
                f"- `{r.recipe_id}` (`{r.mode}`, {tag}, sha1=`{r.recipe_sha1[:12]}`): "
                f"topologies=[{topo}]"
            )
        sections.append("\n".join(recipe_lines))

        bad_lines = ["### Active Quarantined Bad Nodes"]
        if bad_nodes:
            for item in bad_nodes:
                bad_lines.append(
                    f"- `{item['site_id']}` / `{item['node_name']}` "
                    f"(remaining={item.get('remaining_s', 0)}s, hits={item.get('hits', 1)}): "
                    f"{item.get('reason', '')}"
                )
        else:
            bad_lines.append("- *(none)*")
        sections.append("\n".join(bad_lines))

        health_lines = ["### Cluster Site Health"]
        if health:
            for sid, info in health.items():
                q = info.get("avg_queue_s")
                q_str = f"{q:.1f}s" if isinstance(q, (int, float)) else "-"
                reason = f" — {info['reason']}" if info.get("reason") else ""
                health_lines.append(
                    f"- `{sid}`: status=`{info.get('status', 'unknown')}`, "
                    f"avg_queue={q_str}, recent_failures={info.get('recent_failures', 0)}{reason}"
                )
        else:
            health_lines.append("- *(no site health telemetry recorded yet)*")
        sections.append("\n".join(health_lines))

        quirk_lines = ["### Known Cluster Environment Quirks"]
        if quirks:
            for q in quirks:
                patch = q.get("env_patch") or {}
                patch_str = f" | env_patch={patch}" if patch else ""
                quirk_lines.append(
                    f"- `{q['site_id']}`.`{q['key']}` (hits={q.get('hits', 1)}): "
                    f"symptom={q.get('symptom', '')} | mitigation={q.get('mitigation', '')}"
                    f"{patch_str}"
                )
        else:
            quirk_lines.append("- *(none recorded)*")
        sections.append("\n".join(quirk_lines))

        body = "\n\n".join(sections).strip()
        cap = max(64, int(max_chars))
        if len(body) > cap:
            suffix = "\n... [truncated]"
            body = body[: max(0, cap - len(suffix))].rstrip() + suffix
        return body

    def export_retrospective_md(
        self,
        out_path: str | Path,
        *,
        now: float | None = None,
    ) -> Path:
        """Export a structured post-campaign operational retrospective Markdown report."""
        ts = time.time() if now is None else float(now)
        recipes = self.list_recipes(include_builtin=True)
        active_bad = self.all_active_bad_nodes(now=ts)
        with self._locked():
            all_bad = self._read_bad_nodes_unlocked()
        health = self.all_site_health()
        quirks = self.all_quirks()

        lines: list[str] = [
            "# Operations Memory Retrospective",
            "",
            f"- Generated at: `{_epoch_to_iso(ts)}`",
            f"- Ops memory directory: `{self.ops_dir}`",
            f"- Registered recipes: `{len(recipes)}` "
            f"(built-in={sum(1 for r in recipes if r.builtin)}, "
            f"custom={sum(1 for r in recipes if not r.builtin)})",
            f"- Active quarantined nodes: `{len(active_bad)}` (total tracked: `{len(all_bad)}`)",
            f"- Tracked sites: `{len(health)}` | Recorded environment quirks: `{len(quirks)}`",
            "",
            "## Distilled & Verified Execution Recipes",
            "",
            "| Recipe ID | Mode | Origin | SHA-1 | Supported Topologies | Key Guarantees |",
            "|---|---|---|---|---|---|",
        ]
        for r in recipes:
            origin = "builtin" if r.builtin else "verified-custom"
            topos = ", ".join(r.supported_topologies) or "-"
            guarantees = "; ".join(r.guarantees) or "-"
            lines.append(
                f"| `{r.recipe_id}` | `{r.mode}` | {origin} | `{r.recipe_sha1[:12]}` | "
                f"{topos} | {guarantees} |"
            )

        lines.extend(["", "## Cluster Site Health Summary", ""])
        if health:
            lines.extend(
                [
                    "| Site | Status | Latest Queue (s) | Rolling Avg Queue (s) | "
                    "Recent Failures | Cumulative Failures | Reason |",
                    "|---|---|---:|---:|---:|---:|---|",
                ]
            )
            for sid, info in health.items():
                latest_q = (
                    f"{info['avg_queue_s']:.1f}"
                    if isinstance(info.get("avg_queue_s"), (int, float))
                    else "-"
                )
                roll_q = (
                    f"{info['rolling_avg_queue_s']:.1f}"
                    if isinstance(info.get("rolling_avg_queue_s"), (int, float))
                    else "-"
                )
                lines.append(
                    f"| `{sid}` | `{info.get('status', 'unknown')}` | {latest_q} | {roll_q} | "
                    f"{info.get('recent_failures', 0)} | "
                    f"{info.get('cumulative_failures', 0)} | {info.get('reason', '') or '-'} |"
                )
        else:
            lines.append("*(No site health telemetry recorded.)*")

        lines.extend(["", "## Quarantined Bad Nodes", ""])
        if all_bad:
            lines.extend(
                [
                    "| Site | Node | State | Hits | Expires At | Reason |",
                    "|---|---|---|---:|---|---|",
                ]
            )
            for entry in sorted(
                all_bad, key=lambda e: (str(e.get("site_id", "")), str(e.get("node_name", "")))
            ):
                try:
                    exp = float(entry.get("expires_at", 0.0))
                except (TypeError, ValueError):
                    exp = 0.0
                state = "active" if exp > ts else "expired"
                lines.append(
                    f"| `{entry.get('site_id', '')}` | `{entry.get('node_name', '')}` | "
                    f"`{state}` | {entry.get('hits', 1)} | "
                    f"`{entry.get('expires_at_iso') or _epoch_to_iso(exp)}` | "
                    f"{entry.get('reason', '') or '-'} |"
                )
        else:
            lines.append("*(No bad nodes quarantined.)*")

        lines.extend(["", "## Discovered Cluster Environment Quirks", ""])
        if quirks:
            for q in quirks:
                patch = q.get("env_patch") or {}
                lines.append(f"### `{q['site_id']}` / `{q['key']}` (hits={q.get('hits', 1)})")
                lines.append(f"- **Symptom**: {q.get('symptom', '')}")
                lines.append(f"- **Mitigation**: {q.get('mitigation', '')}")
                if patch:
                    lines.append(f"- **Env Patch**: `{patch}`")
                lines.append("")
        else:
            lines.append("*(No environment quirks recorded.)*")

        target = Path(out_path).resolve()
        _write_text_atomic(target, "\n".join(lines).rstrip() + "\n")
        return target


__all__ = [
    "BAD_NODES_FILENAME",
    "BUILTIN_DISTILLED_RECIPES",
    "BUILTIN_DISTILLED_RECIPES_BY_ID",
    "CLUSTER_HEALTH_FILENAME",
    "DEFAULT_BAD_NODE_TTL_S",
    "DEFAULT_SUMMARY_MAX_CHARS",
    "DistilledRecipe",
    "ENV_QUIRKS_FILENAME",
    "LOCK_FILENAME",
    "MAX_QUEUE_SAMPLES_PER_SITE",
    "OPS_MEMORY_DIRNAME",
    "OpsMemoryStore",
    "RECIPES_FILENAME",
]
