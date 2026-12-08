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
import hashlib
import inspect
import json
import os
import posixpath
import re
import shlex
import subprocess
import tarfile
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..run.orchestrator import JobPollResult
from .lease_bridge import CommandOutput, default_slurm_helper, default_slurm_python

ENV_REMOTE_ROOT = "PERFOPT_REMOTE_ROOT"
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
DEFAULT_REMOTE_WORKDIR = "/workspace/TensorRT-LLM"
DEFAULT_GPUS_PER_NODE = 4
DEFAULT_EXPECTED_MODEL_SHARDS = 0
DEFAULT_REQUIRED_BUILD_ARTIFACTS: tuple[str, ...] = (
    "tensorrt_llm/libs/libtensorrt_llm.so",
    "tensorrt_llm/libs/libth_common.so",
)

FORBIDDEN_COMPUTE_MOUNT_PREFIXES: tuple[str, ...] = ()
PROTECTED_REMOTE_PATHS: tuple[str, ...] = ()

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
        "TLLM_AUTOTUNER_CACHE_DIR": f"{cache_root}/autotuner",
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


def _load_official_model_files(metadata_path: str) -> tuple[tuple[str, int], ...]:
    """Read expected ``(rfilename, size)`` pairs from an HF metadata JSON if present."""
    if not metadata_path:
        return ()
    path = Path(metadata_path)
    if not path.is_file():
        return ()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    siblings = payload.get("siblings") if isinstance(payload, Mapping) else None
    if not isinstance(siblings, list):
        return ()
    entries: list[tuple[str, int]] = []
    for item in siblings:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("rfilename") or "").strip()
        if not name:
            continue
        raw_size = item.get("size")
        size = int(raw_size) if isinstance(raw_size, int) and raw_size >= 0 else 0
        entries.append((name, size))
    return tuple(entries)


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


def _runner_accepts_timeout(runner: RemoteCommandRunner) -> bool:
    try:
        sig = inspect.signature(runner)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == "timeout_s":
            return True
    return False


def make_slurm_remote_runner(
    *,
    helper_path: str | Path | None = None,
    python_bin: str | Path | None = None,
    target: str = "login",
    default_timeout_s: int = 120,
) -> RemoteCommandRunner:
    """Create a timeout-aware runner via an optional SSH helper or local Slurm CLI.

    When ``helper_path`` (or ``PERFOPT_SLURM_HELPER``) is configured, remote commands
    are executed via ``<python> <helper> exec --target <target> --timeout-seconds <N> -- ...``.
    Otherwise commands are invoked directly on the local Slurm host.
    """
    helper = str(helper_path).strip() if helper_path is not None else default_slurm_helper()
    py = str(python_bin).strip() if python_bin is not None else default_slurm_python()

    def _run(remote_argv: Sequence[str], *, timeout_s: int | None = None) -> CommandOutput:
        eff_timeout = max(5, int(default_timeout_s if timeout_s is None else timeout_s))
        if helper:
            cmd = [
                py,
                helper,
                "exec",
                "--target",
                target,
                "--timeout-seconds",
                str(eff_timeout),
                "--",
                *(str(arg) for arg in remote_argv),
            ]
        else:
            cmd = [str(arg) for arg in remote_argv]
        try:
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
    expected_model_shards: int = DEFAULT_EXPECTED_MODEL_SHARDS
    python: str = "/usr/bin/python3"
    step_args: tuple[str, ...] = _DEFAULT_STEP_ARGS
    protected_remote_paths: tuple[str, ...] = PROTECTED_REMOTE_PATHS
    forbidden_compute_mount_prefixes: tuple[str, ...] = FORBIDDEN_COMPUTE_MOUNT_PREFIXES
    forbidden_stage_prefixes: tuple[str, ...] = ()
    cuda_architectures: str = ""
    required_build_artifacts: tuple[str, ...] = DEFAULT_REQUIRED_BUILD_ARTIFACTS

    def __post_init__(self) -> None:
        if not str(self.lease_job_id).strip():
            raise ValueError("lease_job_id must be a non-empty Slurm job ID")
        if self.gpus_per_node < 1:
            raise ValueError(f"gpus_per_node must be >= 1, got {self.gpus_per_node}")
        if self.expected_model_shards < 0:
            raise ValueError(
                f"expected_model_shards must be >= 0, got {self.expected_model_shards}"
            )
        _validate_compute_host_path(
            self.remote_root,
            label="remote_root",
            forbidden_prefixes=self.forbidden_compute_mount_prefixes,
        )
        if self.container_image.strip():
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

    def protected_paths(self) -> tuple[str, ...]:
        """Return node-local paths that must never be deleted or overwritten in place."""
        seen: list[str] = []
        for candidate in (
            *self.protected_remote_paths,
            self.models_dir_remote,
            self.container_image,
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
        """Return validated, deduplicated ``--container-mounts`` entries."""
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
        if src_remote_dir is not None and src_remote_dir.strip():
            _validate_compute_host_path(
                src_remote_dir,
                label="src_remote_dir",
                forbidden_prefixes=self.forbidden_compute_mount_prefixes,
            )
            _upsert(f"{src_remote_dir.rstrip('/')}:{DEFAULT_REMOTE_WORKDIR}")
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
    ) -> RemoteSpoolConfig:
        """Build a :class:`RemoteSpoolConfig` from a validated ``TaskSpec`` (+ ``site.yaml``)."""
        raw = task_spec.to_dict() if hasattr(task_spec, "to_dict") else dict(task_spec)
        env_cfg = raw.get("environment") or {}
        dev_cfg = raw.get("device") or {}
        ident_cfg = raw.get("identity") or {}

        resolved_root = (
            remote_root.strip()
            if remote_root is not None and remote_root.strip()
            else _env_str(ENV_REMOTE_ROOT, DEFAULT_REMOTE_ROOT)
        )
        resolved_models = (
            models_dir_remote.strip()
            if models_dir_remote is not None
            else _env_str(ENV_MODELS_DIR_REMOTE, DEFAULT_MODELS_DIR_REMOTE)
        )
        ckpt_path = str(ident_cfg.get("checkpoint_path") or "").strip()
        checkpoint_mount = ckpt_path if ckpt_path.startswith("/") else DEFAULT_CHECKPOINT_MOUNT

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
        return cls(
            lease_job_id=str(lease_job_id),
            remote_root=resolved_root,
            container_image=str(
                env_cfg.get("container_image")
                or _env_str(ENV_CONTAINER_IMAGE, DEFAULT_CONTAINER_IMAGE)
            ),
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


class SlurmRemoteSpoolExecutor:
    """Bridges ``perf_optimize_v2`` onto node-local Slurm storage via ``srun``/``sbcast``."""

    def __init__(
        self,
        config: RemoteSpoolConfig,
        *,
        command_runner: RemoteCommandRunner | None = None,
    ) -> None:
        self.config = config
        self.command_runner: RemoteCommandRunner = (
            command_runner if command_runner is not None else make_slurm_remote_runner()
        )
        self._runner_has_timeout = _runner_accepts_timeout(self.command_runner)
        self.active_container_image: str = config.container_image
        self.active_src_remote_dir: str = ""
        self._submitted_jobs: dict[str, RemoteJobHandle] = {}

    @property
    def remote_root(self) -> str:
        """Normalized node-local root directory."""
        return self.config.remote_root.rstrip("/")

    @property
    def default_spool_dir(self) -> str:
        """Default node-local spool directory."""
        return f"{self.remote_root}/spools"

    def free_gpus(self) -> int:
        """Report node GPU capacity for ``PerfOptimizeV2Workflow`` scheduling."""
        return self.config.gpus_per_node

    def resource_snapshot(self) -> dict[str, Any]:
        """Return a snapshot compatible with ``PerfOptimizeV2Workflow._resource_snapshot``."""
        return {
            "free_gpus": self.free_gpus(),
            "lease_job_id": self.config.lease_job_id,
            "remote_root": self.remote_root,
            "container_image": self.active_container_image,
            "active_src_remote_dir": self.active_src_remote_dir,
            "environment_kind": "slurm_lease_spool",
        }

    def _assert_not_protected(self, target_path: str) -> None:
        overlap = _paths_overlap_protected(target_path, self.config.protected_paths())
        if overlap is not None:
            raise ValueError(
                f"refusing to modify protected compute-node path {target_path!r} "
                f"(overlaps {overlap!r})"
            )

    def _run_remote(
        self,
        argv: Sequence[str],
        *,
        timeout_s: int = 120,
    ) -> RemoteCommandResult:
        cmd_tuple = tuple(str(arg) for arg in argv)
        if "--gres=none" in cmd_tuple:
            raise ValueError("forbidden --gres=none detected in remote srun command")
        start = time.monotonic()
        if self._runner_has_timeout:
            out = self.command_runner(cmd_tuple, timeout_s=timeout_s)
        else:
            out = self.command_runner(cmd_tuple)
        elapsed = round(time.monotonic() - start, 3)
        return RemoteCommandResult(
            argv=cmd_tuple,
            returncode=int(out.returncode),
            stdout=out.stdout or "",
            stderr=out.stderr or "",
            duration_s=elapsed,
        )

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
            cmd.append(f"--gres=gpu:{gpus}")

        if container:
            image = (container_image or self.active_container_image).strip()
            if not image:
                raise ValueError("container_image must be configured for container srun steps")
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
                warm_res = self._run_remote(
                    self.build_sbcast_command(
                        self.config.warm_cache_nfs,
                        warm_dst,
                        force=True,
                        timeout_s=300,
                    ),
                    timeout_s=360,
                )
                if warm_res.ok:
                    warm_staged = warm_dst
                else:
                    errors.append(
                        f"sbcast warm cache failed (rc={warm_res.returncode}): "
                        f"{warm_res.stderr.strip() or warm_res.stdout.strip()}"
                    )
            if self.config.cpm_cache_nfs.strip():
                cpm_dst = f"{stage_dir}/{posixpath.basename(self.config.cpm_cache_nfs)}"
                cpm_res = self._run_remote(
                    self.build_sbcast_command(
                        self.config.cpm_cache_nfs,
                        cpm_dst,
                        force=True,
                        timeout_s=180,
                    ),
                    timeout_s=240,
                )
                if cpm_res.ok:
                    cpm_staged = cpm_dst
                else:
                    errors.append(
                        f"sbcast CPM cache failed (rc={cpm_res.returncode}): "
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

    def _render_preflight_script(
        self,
        manifest_entries: Sequence[tuple[str, int]],
        expected_shards: int,
    ) -> str:
        root = self.remote_root
        models_dir = self.config.models_dir_remote.strip()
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
                if expected_size > 0:
                    lines.append(
                        f"if [ -f {shlex.quote(shard_path)} ] && "
                        f'[ "$(stat -c %s {shlex.quote(shard_path)})" -eq {expected_size} ]; '
                        f"then present=$((present + 1)); "
                        f'else echo "MODEL_MISSING="{shlex.quote(rel_name)}; fi'
                    )
                else:
                    lines.append(
                        f"if [ -s {shlex.quote(shard_path)} ]; then present=$((present + 1)); "
                        f'else echo "MODEL_MISSING="{shlex.quote(rel_name)}; fi'
                    )
            lines.append('echo "MODEL_SHARDS_PRESENT=$present"')
        elif models_dir:
            lines.append(
                f"if [ -d {shlex.quote(models_dir)} ]; then "
                f'present=$(find {shlex.quote(models_dir)} -maxdepth 1 -type f | wc -l | tr -d " "); '
                "else present=0; fi"
            )
            lines.append('echo "MODEL_SHARDS_PRESENT=$present"')
        else:
            lines.append('echo "MODEL_SHARDS_PRESENT=0"')
        if image:
            lines.append(
                f"if [ -s {shlex.quote(image)} ]; then echo CONTAINER_IMAGE_PRESENT=1; "
                "else echo CONTAINER_IMAGE_PRESENT=0; fi"
            )
        else:
            lines.append("echo CONTAINER_IMAGE_PRESENT=0")
        return "\n".join(lines)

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
        local_repo: Path,
        commit_sha: str,
        *,
        nfs_stage_dir: Path,
    ) -> str:
        """Archive ``commit_sha`` locally, ``sbcast --force`` to node, and unpack under ``src/``."""
        repo = Path(local_repo)
        if not repo.is_dir():
            raise ValueError(f"local_repo does not exist or is not a directory: {repo}")
        ref = commit_sha.strip()
        if not ref:
            raise ValueError("commit_sha must be non-empty")
        stage_dir = _validate_nfs_stage_dir(
            nfs_stage_dir,
            forbidden_prefixes=self.config.forbidden_stage_prefixes,
        )
        stage_dir.mkdir(parents=True, exist_ok=True)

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
        remote_src_dir = f"{self.remote_root}/src/{short_sha}"
        self._assert_not_protected(remote_stage_dir)
        self._assert_not_protected(remote_tar)
        self._assert_not_protected(remote_src_dir)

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
    ) -> RemoteCommandResult:
        """Run an incremental ``-O3`` Release build inside the compute container.

        Always passes ``--gres=gpu:<gpus>`` (never ``--gres=none``), enforces
        ``FAST_BUILD=OFF`` and ``-O3``, optionally mounts a pre-staged CPM cmake cache,
        reuses ``<remote_root>/build/``, and verifies required shared libraries plus
        source import resolution.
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
        build_root = f"{self.remote_root}/build/{build_tag}"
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
        if editable_install:
            build_args.append("--install")

        import_probe = (
            "import os, tensorrt_llm; "
            "p = os.path.realpath(tensorrt_llm.__file__); "
            f"assert p.startswith({(DEFAULT_REMOTE_WORKDIR + '/tensorrt_llm')!r}), "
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
                f"cd {shlex.quote(DEFAULT_REMOTE_WORKDIR)}",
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
            container_art = f"{DEFAULT_REMOTE_WORKDIR}/{rel_clean}"
            script_lines.append(f"test -s {shlex.quote(container_art)}")
            key = Path(rel_clean).stem
            result_artifacts[key] = f"{src_remote_dir.rstrip('/')}/{rel_clean}"
        script_lines.append(
            f"PYTHONPATH={shlex.quote(DEFAULT_REMOTE_WORKDIR)} "
            f"{shlex.quote(self.config.python)} -c {shlex.quote(import_probe)}"
        )
        if artifacts_to_check:
            first_art = f"{DEFAULT_REMOTE_WORKDIR}/{artifacts_to_check[0].lstrip('/')}"
            script_lines.append(f"echo BUILD_VERIFIED_SO={shlex.quote(first_art)}")

        cmd = self.build_srun_prefix(
            gpus=gpus,
            container=True,
            workdir=DEFAULT_REMOTE_WORKDIR,
            src_remote_dir=src_remote_dir,
            extra_mounts=tuple(extra_mounts),
        ) + ["bash", "-c", "\n".join(script_lines)]

        res = self._run_remote(cmd, timeout_s=timeout_s)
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
    ) -> RemoteJobHandle:
        """Write ``<spool>/jobs/<job_id>.sh`` on node and launch detached inside container."""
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
        merged_env.setdefault("PYTHONPATH", workdir)
        env_lines = _render_env_exports(merged_env)

        wrapper_lines = [
            "#!/usr/bin/env bash",
            "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
            "# SPDX-License-Identifier: Apache-2.0",
            "set -uo pipefail",
            *env_lines,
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
        if spool_dir != self.default_spool_dir:
            all_extra_mounts.append(f"{spool_dir}:{spool_dir}")

        container_srun = self.build_srun_prefix(
            gpus=gpus,
            container=True,
            workdir=workdir,
            src_remote_dir=effective_src,
            extra_mounts=tuple(all_extra_mounts),
        ) + ["bash", script_path]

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
            f"nohup sh -c {shlex.quote(detached_inner)} </dev/null >/dev/null 2>&1 & echo $!"
        )
        launch_res = self._run_remote(["sh", "-c", launch_shell], timeout_s=60)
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
                f"elif [ -f {shlex.quote(pid_path)} ]; then",
                '  echo "STATE=RUNNING"',
                f"elif [ -f {shlex.quote(script_path)} ]; then",
                '  echo "STATE=PENDING"',
                "else",
                '  echo "STATE=UNKNOWN"',
                "fi",
            ]
        )
        res = self._run_remote(
            self.build_srun_prefix(container=False) + ["bash", "-c", probe_script],
            timeout_s=60,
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
        nfs_stage_dir: Path,
        timeout_s: int = 600,
        keep_archive: bool = False,
    ) -> Path:
        """Pack ``remote_dir`` via single-node ``srun tar`` to NFS staging and extract locally."""
        _validate_compute_host_path(
            remote_dir,
            label="remote_dir",
            forbidden_prefixes=self.config.forbidden_compute_mount_prefixes,
        )
        stage_dir = _validate_nfs_stage_dir(
            nfs_stage_dir,
            forbidden_prefixes=self.config.forbidden_stage_prefixes,
        )
        stage_dir.mkdir(parents=True, exist_ok=True)
        dest_dir = Path(local_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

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
        res = self._run_remote(["sh", "-c", login_shell], timeout_s=timeout_s)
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


__all__ = [
    "DEFAULT_CHECKPOINT_MOUNT",
    "DEFAULT_CONTAINER_IMAGE",
    "DEFAULT_CPM_CACHE_MD5",
    "DEFAULT_CPM_CACHE_NFS",
    "DEFAULT_EXPECTED_MODEL_SHARDS",
    "DEFAULT_GOLDEN_SQSH_NFS",
    "DEFAULT_GOLDEN_SQSH_SHA256",
    "DEFAULT_GPUS_PER_NODE",
    "DEFAULT_MODELS_DIR_REMOTE",
    "DEFAULT_NCCL_LD_PRELOAD",
    "DEFAULT_OFFICIAL_METADATA_NFS",
    "DEFAULT_REMOTE_MOUNTS",
    "DEFAULT_REMOTE_ROOT",
    "DEFAULT_REMOTE_WORKDIR",
    "DEFAULT_REQUIRED_BUILD_ARTIFACTS",
    "DEFAULT_WARM_CACHE_NFS",
    "ENV_CONTAINER_IMAGE",
    "ENV_CPM_CACHE_MD5",
    "ENV_CPM_CACHE_NFS",
    "ENV_FORBIDDEN_COMPUTE_MOUNTS",
    "ENV_FORBIDDEN_STAGE_PREFIXES",
    "ENV_GOLDEN_SQSH_NFS",
    "ENV_GOLDEN_SQSH_SHA256",
    "ENV_MODELS_DIR_REMOTE",
    "ENV_NCCL_LD_PRELOAD",
    "ENV_OFFICIAL_METADATA_NFS",
    "ENV_REMOTE_ROOT",
    "ENV_WARM_CACHE_NFS",
    "FORBIDDEN_COMPUTE_MOUNT_PREFIXES",
    "PROTECTED_REMOTE_PATHS",
    "NodePreflightReport",
    "RemoteCommandResult",
    "RemoteCommandRunner",
    "RemoteJobHandle",
    "RemoteSpoolConfig",
    "SlurmRemoteSpoolExecutor",
    "default_remote_env",
    "make_slurm_remote_runner",
]
