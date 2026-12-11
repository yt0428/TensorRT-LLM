# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for perf_optimize_v2.execution.remote_spool."""

from __future__ import annotations

import base64
import errno
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import pytest
import yaml

from agent_flow.workflows.perf_optimize_v2.cli import ENV_LEASE_JOB_ID, run_cli
from agent_flow.workflows.perf_optimize_v2.execution import (
    DEFAULT_CHECKPOINT_MOUNT,
    DEFAULT_REMOTE_ROOT,
    ENV_MOUNT_MAP,
    ENV_NCCL_LD_PRELOAD,
    ENV_SLURM_HELPER,
    ENV_SLURM_PYTHON,
    BrokerLeaseBackend,
    BrokerStepSpec,
    CommandOutput,
    GangTopologyPlan,
    LeaseSpec,
    MountedSharedSpoolExecutor,
    MountPathMapper,
    MultiStepTopologyPlan,
    NodePreflightReport,
    OverlayValidationError,
    RemoteCommandResult,
    RemoteJobHandle,
    RemoteSpoolConfig,
    SlurmRemoteSpoolExecutor,
    build_gang_job_script,
    build_multinode_or_disagg_steps,
    make_slurm_remote_runner,
    reconcile_orphaned_pending_jobs,
    stage_compute_runtime,
)
from agent_flow.workflows.perf_optimize_v2.execution.remote_spool import (
    _DISAGG_CONFIG_RENDER_PY,
    _DONE_RECEIPT_PY,
    _SLURM_FIRST_HOST_PY,
    DEFAULT_JOB_TIMEOUT_S,
    DEFAULT_OMPI_TCP_IF_EXCLUDE,
    DEFAULT_ORPHAN_MISSING_GRACE_S,
    DEFAULT_ORPHAN_MISSING_MIN_STRIKES,
    DEFAULT_ORPHAN_REAP_MIN_STRIKES,
    DEFAULT_ORPHAN_RUNNING_GRACE_S,
    DEFAULT_ORPHAN_WATCHER_STALE_S,
    JOB_DISAPPEARED_FROM_SPOOL_REASON,
    _infer_required_gpus,
    _render_env_exports_with_pythonpath,
    _render_gang_instance_launch_subshell,
    _render_ompi_primary_if_detect_lines,
    _resolve_job_wall_bounds,
    _resolve_job_wall_s,
    assess_wall_time_budget,
    default_remote_env,
    reap_orphaned_running_job,
)
from agent_flow.workflows.perf_optimize_v2.run.orchestrator import JobPollResult
from agent_flow.workflows.perf_optimize_v2.run.workflow import (
    PerfOptimizeV2Workflow,
    WorkflowResult,
)
from agent_flow.workflows.perf_optimize_v2.spec.task_schema import load_and_validate_task_yaml

_SAMPLE_IMAGE = "/raid/tmp/shared-cache/runtime.sqsh"
_SAMPLE_GOLDEN_SQSH_NFS = "/nfs/shared/images/runtime.sqsh"
_SAMPLE_MODELS_DIR = "/raid/tmp/shared-cache/models"
_SAMPLE_CPM_CACHE_NFS = "/nfs/shared/stage/CPM_0.40.0.cmake"
_SAMPLE_WARM_CACHE_NFS = "/nfs/shared/stage/warm-cache.tar.gz"
_SAMPLE_LD_PRELOAD = "/opt/nccl/lib/libnccl.so.2"
_SAMPLE_FORBIDDEN_COMPUTE = ("/nfs/unmounted",)
_SAMPLE_FORBIDDEN_STAGE = ("/home/quota-limited",)


def _check_shell_syntax(script: str, tmp_path: Path, name: str, *, shell: str = "bash") -> None:
    path = tmp_path / name
    path.write_text(script, encoding="utf-8")
    done = subprocess.run([shell, "-n", str(path)], capture_output=True, text=True, check=False)
    assert done.returncode == 0, f"{shell} -n failed for {name}: {done.stderr}\n---\n{script}"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _init_git_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Perf Tester")
    _git(repo, "config", "user.email", "perf@example.com")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "README.md").write_text("remote spool smoke\n", encoding="utf-8")
    (repo / "tensorrt_llm").mkdir(exist_ok=True)
    (repo / "tensorrt_llm" / "__init__.py").write_text(
        "__version__ = '0.0.test'\n", encoding="utf-8"
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-s", "-m", "initial commit")
    return _git(repo, "rev-parse", "HEAD")


def _make_tar_gz(path: Path, files: dict[str, bytes]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


def _make_config(
    *,
    lease_job_id: str = "3529001",
    official_metadata_nfs: str = "",
    expected_model_shards: int = 44,
    cuda_architectures: str = "100",
) -> RemoteSpoolConfig:
    return RemoteSpoolConfig(
        lease_job_id=lease_job_id,
        remote_root=DEFAULT_REMOTE_ROOT,
        container_image=_SAMPLE_IMAGE,
        golden_sqsh_nfs=_SAMPLE_GOLDEN_SQSH_NFS,
        golden_sqsh_sha256="a" * 64,
        models_dir_remote=_SAMPLE_MODELS_DIR,
        official_metadata_nfs=official_metadata_nfs,
        cpm_cache_nfs=_SAMPLE_CPM_CACHE_NFS,
        cpm_cache_md5="b" * 32,
        warm_cache_nfs=_SAMPLE_WARM_CACHE_NFS,
        ld_preload=_SAMPLE_LD_PRELOAD,
        expected_model_shards=expected_model_shards,
        protected_remote_paths=(_SAMPLE_MODELS_DIR, _SAMPLE_IMAGE),
        forbidden_compute_mount_prefixes=_SAMPLE_FORBIDDEN_COMPUTE,
        forbidden_stage_prefixes=_SAMPLE_FORBIDDEN_STAGE,
        cuda_architectures=cuda_architectures,
    )


def test_no_eager_import_of_modeling_v2_or_claude_sdk() -> None:
    """Importing remote_spool must not eagerly import trtllm_modeling_v2 or agent SDKs."""
    code = (
        "import sys; "
        "import agent_flow.workflows.perf_optimize_v2.execution as ex; "
        "import agent_flow.workflows.perf_optimize_v2.execution.remote_spool as rs; "
        "bad = [m for m in sys.modules if 'trtllm_modeling_v2' in m "
        "or 'claude_agent_sdk' in m or 'openai_codex' in m]; "
        "assert not bad, f'unexpected eager imports: {bad}'; "
        "assert hasattr(ex, 'SlurmRemoteSpoolExecutor') and hasattr(rs, 'RemoteSpoolConfig')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_config_defaults_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_NCCL_LD_PRELOAD, raising=False)
    bare = RemoteSpoolConfig(lease_job_id="3529100")
    assert bare.remote_root == DEFAULT_REMOTE_ROOT
    assert bare.container_image == ""
    assert bare.golden_sqsh_nfs == ""
    assert bare.models_dir_remote == ""
    assert bare.checkpoint_mount == DEFAULT_CHECKPOINT_MOUNT
    assert "LD_PRELOAD" not in bare.env

    # effective_env preserves configured LD_PRELOAD even if custom env omits it.
    minimal = RemoteSpoolConfig(
        lease_job_id="3529100",
        env={"FOO": "1"},
        ld_preload=_SAMPLE_LD_PRELOAD,
    )
    eff = minimal.effective_env({"BAR": "2"})
    assert eff["LD_PRELOAD"] == _SAMPLE_LD_PRELOAD
    assert eff["FOO"] == "1"
    assert eff["BAR"] == "2"

    # Rejects blank lease_job_id.
    with pytest.raises(ValueError, match="lease_job_id"):
        RemoteSpoolConfig(lease_job_id="   ")

    # Rejects forbidden compute-node mount prefix.
    with pytest.raises(ValueError, match="/nfs/unmounted"):
        RemoteSpoolConfig(
            lease_job_id="3529100",
            mounts=("/nfs/unmounted/code:/workspace/code",),
            forbidden_compute_mount_prefixes=_SAMPLE_FORBIDDEN_COMPUTE,
        )

    # Rejects forbidden compute-node container_image or remote_root.
    with pytest.raises(ValueError, match="/nfs/unmounted"):
        RemoteSpoolConfig(
            lease_job_id="3529100",
            container_image="/nfs/unmounted/runtime.sqsh",
            forbidden_compute_mount_prefixes=_SAMPLE_FORBIDDEN_COMPUTE,
        )
    with pytest.raises(ValueError, match="/nfs/unmounted"):
        RemoteSpoolConfig(
            lease_job_id="3529100",
            remote_root="/nfs/unmounted/tmp",
            forbidden_compute_mount_prefixes=_SAMPLE_FORBIDDEN_COMPUTE,
        )

    # Rejects overlapping protected node-local paths.
    with pytest.raises(ValueError, match="protected"):
        RemoteSpoolConfig(
            lease_job_id="3529100",
            remote_root="/raid/tmp/shared-cache",
            models_dir_remote=_SAMPLE_MODELS_DIR,
            container_image=_SAMPLE_IMAGE,
        )
    with pytest.raises(ValueError, match="protected"):
        RemoteSpoolConfig(
            lease_job_id="3529100",
            remote_root=_SAMPLE_MODELS_DIR,
            models_dir_remote=_SAMPLE_MODELS_DIR,
        )

    # Rejects hardcoded CUDA_VISIBLE_DEVICES.
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        RemoteSpoolConfig(lease_job_id="3529100", env={"CUDA_VISIBLE_DEVICES": "0"})

    # Rejects forbidden staging prefix as remote_root.
    with pytest.raises(ValueError, match="/home/quota-limited"):
        RemoteSpoolConfig(
            lease_job_id="3529100",
            remote_root="/home/quota-limited/perf-opt-v2",
            forbidden_stage_prefixes=_SAMPLE_FORBIDDEN_STAGE,
        )

    # from_task_spec maps site.yaml fields cleanly.
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    site_path = tmp_path / "site.yaml"
    site_path.write_text(
        yaml.safe_dump(
            {
                "trtllm_repo_path": str(repo),
                "device": {"arch": "sm_100", "gpu_name": "B200", "gpus_per_node": 4},
                "environment": {
                    "kind": "slurm_lease_spool",
                    "python": "/usr/bin/python3",
                    "container_image": _SAMPLE_IMAGE,
                    "mounts": [
                        f"{_SAMPLE_MODELS_DIR}:/mnt/checkpoint:ro",
                        f"{DEFAULT_REMOTE_ROOT}/cache:{DEFAULT_REMOTE_ROOT}/cache",
                    ],
                    "env": {"LD_PRELOAD": _SAMPLE_LD_PRELOAD, "TRTLLM_MODELING_V2": "require"},
                    "gpus_per_node": 4,
                    "spool": f"{DEFAULT_REMOTE_ROOT}/spools/bench",
                    "lease": {
                        "provider": "cluster-a",
                        "partition": "gpu-part",
                        "account": "perf-acct",
                        "max_nodes": 1,
                        "time_limit": "02:00:00",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    task_path = tmp_path / "task.yaml"
    task_path.write_text(
        yaml.safe_dump(
            {
                "identity": {
                    "checkpoint_path": "/mnt/checkpoint",
                    "arch": "sm_100",
                    "trtllm_repo_path": str(repo),
                    "base_ref": "HEAD",
                },
                "scenario": {
                    "harness": "trtllm_bench",
                    "harness_config": {"isl": 8192, "osl": 1024, "num_requests": 8},
                    "metric_policy": {
                        "x_axis": "interactivity_tok_s_user",
                        "y_axis": "throughput_tok_s_gpu",
                        "count_cached_tokens": False,
                    },
                    "invariants": {"max_seq_len": 1048576},
                },
                "objective": {"mode": "full_pareto"},
                "search_space": {
                    "deployments": ["agg"],
                    "approaches": ["config"],
                    "bans": ["no_lossy_quant"],
                    "code_policy": {"auto_allowed_paths": ["tensorrt_llm/"]},
                },
                "gates": {
                    "noise": {"rule": "3se", "min_rel_pct": 1.0, "gray_zone_pct": 2.5},
                    "accuracy": {
                        "l1_fast": {"logits_kl_max": 0.05},
                        "l2_milestone": {"benchmark": "gsm8k", "reference": 91.9},
                    },
                    "hygiene": {"static_debt": True},
                },
                "budget": {"max_gpu_hours": 8.0, "low_roi_action": "notify"},
            }
        ),
        encoding="utf-8",
    )
    spec = load_and_validate_task_yaml(task_path, site_path=site_path)
    from_spec = RemoteSpoolConfig.from_task_spec(
        spec,
        lease_job_id="3529111",
        models_dir_remote=_SAMPLE_MODELS_DIR,
        forbidden_compute_mount_prefixes=_SAMPLE_FORBIDDEN_COMPUTE,
    )
    assert from_spec.lease_job_id == "3529111"
    assert from_spec.gpus_per_node == 4
    assert from_spec.cuda_architectures == "100"
    assert from_spec.env["LD_PRELOAD"] == _SAMPLE_LD_PRELOAD
    assert all("/nfs/unmounted" not in m for m in from_spec.resolved_mounts())


def test_command_builders_enforce_gres_and_protected_paths() -> None:
    executor = SlurmRemoteSpoolExecutor(
        _make_config(lease_job_id="3529002"),
        command_runner=lambda argv: CommandOutput(0),
    )

    prefix = executor.build_srun_prefix(
        gpus=4,
        container=True,
        workdir="/workspace/TensorRT-LLM",
        src_remote_dir="/raid/tmp/perf-opt-v2/src/12e427e9b0",
    )
    assert prefix[:4] == ["srun", "--jobid=3529002", "--overlap", "--nodes=1"]
    assert "--gres=gpu:4" in prefix
    assert "--gres=none" not in prefix
    assert f"--container-image={_SAMPLE_IMAGE}" in prefix
    assert "--container-workdir=/workspace/TensorRT-LLM" in prefix
    assert "--input=none" in prefix
    mount_arg = next(a for a in prefix if a.startswith("--container-mounts="))
    assert "/nfs/unmounted" not in mount_arg
    assert "/raid/tmp/perf-opt-v2/src/12e427e9b0:/workspace/TensorRT-LLM" in mount_arg
    assert f"{_SAMPLE_MODELS_DIR}:/mnt/checkpoint:ro" in mount_arg

    with pytest.raises(ValueError, match="gpus must be >= 1"):
        executor.build_srun_prefix(gpus=0, container=True)

    # sbcast --force must refuse overwriting protected node-local paths.
    with pytest.raises(ValueError, match="protected"):
        executor.build_sbcast_command("/tmp/a", _SAMPLE_IMAGE, force=True)
    with pytest.raises(ValueError, match="protected"):
        executor.build_sbcast_command("/tmp/a", f"{_SAMPLE_MODELS_DIR}/x", force=True)


def test_preflight_node_cached_image_and_warm_caches(tmp_path: Path) -> None:
    meta_path = tmp_path / "official-hf-metadata.json"
    siblings = [{"rfilename": f"shard-{i:02d}.safetensors", "size": 1024} for i in range(44)]
    meta_path.write_text(json.dumps({"siblings": siblings}), encoding="utf-8")

    calls: list[tuple[tuple[str, ...], int | None]] = []

    def _runner(argv: Sequence[str], *, timeout_s: int | None = None) -> CommandOutput:
        cmd = tuple(argv)
        calls.append((cmd, timeout_s))
        if cmd[0] == "srun":
            stdout = "\n".join(
                [
                    "HOSTNAME=node-01",
                    "GPU_LINE=0, NVIDIA B200, 196608 MiB, 0000:01:00.0",
                    "GPU_LINE=1, NVIDIA B200, 196608 MiB, 0000:02:00.0",
                    "GPU_LINE=2, NVIDIA B200, 196608 MiB, 0000:03:00.0",
                    "GPU_LINE=3, NVIDIA B200, 196608 MiB, 0000:04:00.0",
                    "GPU_COUNT=4",
                    "MODEL_SHARDS_EXPECTED=44",
                    "MODEL_SHARDS_PRESENT=44",
                    "CONTAINER_IMAGE_PRESENT=1",
                ]
            )
            return CommandOutput(0, stdout=stdout)
        if cmd[0] == "sbcast":
            return CommandOutput(0, stdout="ok")
        raise AssertionError(f"unexpected command: {cmd}")

    executor = SlurmRemoteSpoolExecutor(
        _make_config(lease_job_id="3529010", official_metadata_nfs=str(meta_path)),
        command_runner=_runner,
    )
    report = executor.preflight_node()

    assert isinstance(report, NodePreflightReport)
    assert report.ok is True
    assert report.hostname == "node-01"
    assert report.gpu_count == 4
    assert len(report.gpu_lines) == 4
    assert report.model_shards_present == 44
    assert report.model_shards_expected == 44
    assert report.container_image == _SAMPLE_IMAGE
    assert report.container_image_present is True
    assert report.container_image_staged is False
    assert report.warm_cache_staged_path == f"{DEFAULT_REMOTE_ROOT}/stage/warm-cache.tar.gz"
    assert report.cpm_cache_staged_path == f"{DEFAULT_REMOTE_ROOT}/stage/CPM_0.40.0.cmake"
    assert report.errors == ()

    # Verify exact commands: 1 probe srun with --gres=gpu:4 + 2 sbcasts (warm cache & CPM).
    assert len(calls) == 3
    probe_cmd = calls[0][0]
    assert "--jobid=3529010" in probe_cmd
    assert "--overlap" in probe_cmd
    assert "--gres=gpu:4" in probe_cmd
    assert "--gres=none" not in probe_cmd
    _check_shell_syntax(probe_cmd[-1], tmp_path, "preflight_probe.sh")
    assert "nvidia-smi" in probe_cmd[-1]
    assert "shard-43.safetensors" in probe_cmd[-1]

    sbcast_cmds = [c[0] for c in calls[1:]]
    assert all(cmd[0] == "sbcast" and "--jobid=3529010" in cmd for cmd in sbcast_cmds)
    assert sbcast_cmds[0][-2:] == (
        _SAMPLE_WARM_CACHE_NFS,
        f"{DEFAULT_REMOTE_ROOT}/stage/warm-cache.tar.gz",
    )
    assert sbcast_cmds[1][-2:] == (
        _SAMPLE_CPM_CACHE_NFS,
        f"{DEFAULT_REMOTE_ROOT}/stage/CPM_0.40.0.cmake",
    )


def test_preflight_node_stages_missing_sqsh_and_flags_missing_shards(tmp_path: Path) -> None:
    calls: list[tuple[str, ...]] = []

    def _runner_missing_sqsh(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(argv)
        calls.append(cmd)
        if cmd[0] == "srun" and "--gres=gpu:4" in cmd:
            return CommandOutput(
                0,
                stdout="\n".join(
                    [
                        "HOSTNAME=node-02",
                        "GPU_COUNT=4",
                        "MODEL_SHARDS_EXPECTED=44",
                        "MODEL_SHARDS_PRESENT=44",
                        "CONTAINER_IMAGE_PRESENT=0",
                    ]
                ),
            )
        return CommandOutput(0, stdout="ok")

    executor = SlurmRemoteSpoolExecutor(
        _make_config(lease_job_id="3529020"),
        command_runner=_runner_missing_sqsh,
    )
    report = executor.preflight_node()

    assert report.ok is True
    assert report.container_image_present is True
    assert report.container_image_staged is True
    assert report.container_image.startswith(f"{DEFAULT_REMOTE_ROOT}/stage/sqsh-")
    assert report.container_image.endswith("/runtime.sqsh")
    assert executor.active_container_image == report.container_image

    # Ensure sqsh sbcast did NOT use --force and did NOT overwrite the protected image.
    sqsh_cast = next(c for c in calls if c[0] == "sbcast" and _SAMPLE_GOLDEN_SQSH_NFS in c)
    assert "--force" not in sqsh_cast
    assert "--size=16777216" in sqsh_cast
    assert sqsh_cast[-1] != _SAMPLE_IMAGE
    assert all("--gres=none" not in c for c in calls)

    # Missing shards case fails preflight cleanly.
    def _runner_incomplete(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(argv)
        if cmd[0] == "srun" and "--gres=gpu:4" in cmd:
            return CommandOutput(
                0,
                stdout="\n".join(
                    [
                        "HOSTNAME=node-03",
                        "GPU_COUNT=4",
                        "MODEL_SHARDS_EXPECTED=44",
                        "MODEL_SHARDS_PRESENT=42",
                        "MODEL_MISSING=consolidated-00031-of-00032.safetensors",
                        "MODEL_MISSING=consolidated-00032-of-00032.safetensors",
                        "CONTAINER_IMAGE_PRESENT=1",
                    ]
                ),
            )
        return CommandOutput(0)

    bad_exec = SlurmRemoteSpoolExecutor(
        _make_config(lease_job_id="3529021"),
        command_runner=_runner_incomplete,
    )
    bad_report = bad_exec.preflight_node(stage_caches=False)
    assert bad_report.ok is False
    assert bad_report.model_shards_present == 42
    assert len(bad_report.missing_model_files) == 2
    assert any("incomplete model checkpoint" in err for err in bad_report.errors)


def test_stage_source_commit_archives_sbcasts_and_protects_caches(tmp_path: Path) -> None:
    repo = tmp_path / "sample-exp"
    full_sha = _init_git_repo(repo)
    short_sha = full_sha[:10]
    nfs_stage = tmp_path / "nfs-stage"

    calls: list[tuple[str, ...]] = []

    def _runner(argv: Sequence[str]) -> CommandOutput:
        calls.append(tuple(argv))
        return CommandOutput(0, stdout="ok")

    executor = SlurmRemoteSpoolExecutor(
        _make_config(lease_job_id="3529030"),
        command_runner=_runner,
    )
    remote_src = executor.stage_source_commit(repo, full_sha, nfs_stage_dir=nfs_stage)

    assert remote_src == f"{DEFAULT_REMOTE_ROOT}/src/{short_sha}"
    assert executor.active_src_remote_dir == remote_src

    local_tar = nfs_stage / f"src-{short_sha}.tar.gz"
    assert local_tar.is_file() and local_tar.stat().st_size > 0
    with tarfile.open(local_tar, "r:gz") as tf:
        names = set(tf.getnames())
    assert "README.md" in names
    assert "tensorrt_llm/__init__.py" in names

    # Inspect remote calls: mkdir stage -> sbcast --force -> sha256sum + unpack.
    assert len(calls) == 3
    sbcast_cmd = calls[1]
    assert sbcast_cmd[0] == "sbcast"
    assert "--jobid=3529030" in sbcast_cmd
    assert "--force" in sbcast_cmd
    assert sbcast_cmd[-2:] == (
        str(local_tar),
        f"{DEFAULT_REMOTE_ROOT}/stage/src-{short_sha}.tar.gz",
    )

    unpack_script = calls[2][-1]
    _check_shell_syntax(unpack_script, tmp_path, "unpack_src.sh")
    assert "sha256sum -c" in unpack_script
    assert f"tar -xzf {DEFAULT_REMOTE_ROOT}/stage/src-{short_sha}.tar.gz -C {remote_src}" in (
        unpack_script
    )
    assert "shared-cache" not in unpack_script
    assert all("--gres=none" not in c for c in calls)

    # Rejects staging under forbidden staging prefix.
    with pytest.raises(ValueError, match="/home/quota-limited"):
        executor.stage_source_commit(
            repo, full_sha, nfs_stage_dir=Path("/home/quota-limited/bad-stage")
        )


def test_build_release_flags_mounts_and_artifact_checks(tmp_path: Path) -> None:
    calls: list[tuple[tuple[str, ...], int | None]] = []

    def _runner(argv: Sequence[str], *, timeout_s: int | None = None) -> CommandOutput:
        calls.append((tuple(argv), timeout_s))
        return CommandOutput(
            0,
            stdout=(
                "EDITABLE_IMPORT_OK=/workspace/TensorRT-LLM/tensorrt_llm/__init__.py\n"
                "BUILD_VERIFIED_SO=/workspace/TensorRT-LLM/tensorrt_llm/libs/libtensorrt_llm.so\n"
            ),
        )

    executor = SlurmRemoteSpoolExecutor(
        _make_config(lease_job_id="3529040", cuda_architectures="100"),
        command_runner=_runner,
    )
    src_dir = f"{DEFAULT_REMOTE_ROOT}/src/12e427e9b0"
    res = executor.build_release(src_dir, gpus=1, timeout_s=2400)

    assert isinstance(res, RemoteCommandResult)
    assert res.ok is True
    assert res.artifacts["build_root"] == f"{DEFAULT_REMOTE_ROOT}/build/sm100-release"
    assert res.artifacts["libtensorrt_llm"].endswith("tensorrt_llm/libs/libtensorrt_llm.so")
    assert res.artifacts["libth_common"].endswith("tensorrt_llm/libs/libth_common.so")

    cmd, passed_timeout = calls[0]
    assert passed_timeout == 2400
    assert cmd[0] == "srun"
    assert "--jobid=3529040" in cmd
    assert "--overlap" in cmd
    assert "--gres=gpu:1" in cmd
    assert "--gres=none" not in cmd
    assert f"--container-image={_SAMPLE_IMAGE}" in cmd
    assert "--container-workdir=/workspace/TensorRT-LLM" in cmd

    mount_arg = next(a for a in cmd if a.startswith("--container-mounts="))
    assert "/nfs/unmounted" not in mount_arg
    assert f"{src_dir}:/workspace/TensorRT-LLM" in mount_arg
    assert f"{DEFAULT_REMOTE_ROOT}/stage/CPM_0.40.0.cmake:/mnt/cpm/CPM_0.40.0.cmake:ro" in mount_arg
    assert f"{DEFAULT_REMOTE_ROOT}/build:{DEFAULT_REMOTE_ROOT}/build" in mount_arg

    build_script = cmd[-1]
    _check_shell_syntax(build_script, tmp_path, "build_release.sh")
    assert f"export LD_PRELOAD={_SAMPLE_LD_PRELOAD}" in build_script
    assert "CUDA_VISIBLE_DEVICES=" not in build_script
    assert "--build_type Release" in build_script
    assert "--cuda_architectures 100" in build_script
    assert "FAST_BUILD=OFF" in build_script
    assert "CMAKE_CXX_FLAGS_RELEASE=-O3" in build_script
    assert "--fast_build" not in build_script
    assert f"--build_root {DEFAULT_REMOTE_ROOT}/build/sm100-release" in build_script
    assert "CPM_0.40.0.cmake" in build_script
    assert "libtensorrt_llm.so" in build_script
    assert "EDITABLE_IMPORT_OK=" in build_script

    with pytest.raises(ValueError, match="gpus >= 1"):
        executor.build_release(src_dir, gpus=0)

    # Non-zero build exit returns ok=False without swallowing error details.
    fail_exec = SlurmRemoteSpoolExecutor(
        _make_config(lease_job_id="3529041"),
        command_runner=lambda argv: CommandOutput(2, stderr="nvcc error"),
    )
    fail_res = fail_exec.build_release(src_dir)
    assert fail_res.ok is False
    assert fail_res.returncode == 2
    assert "nvcc error" in fail_res.detail


def test_submit_job_poll_job_and_workflow_spool_executor_compat(tmp_path: Path) -> None:
    calls: list[tuple[str, ...]] = []
    poll_responses = iter(
        [
            CommandOutput(0, stdout="STATE=PENDING\n"),
            CommandOutput(0, stdout="STATE=RUNNING\n"),
            CommandOutput(124, stderr="ssh timeout"),
            CommandOutput(0, stdout="STATE=DONE\nRC=0\n"),
            CommandOutput(0, stdout="STATE=DONE\nRC=137\n"),
        ]
    )

    def _runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(argv)
        calls.append(cmd)
        if cmd[0] == "srun" and "STATE=DONE" in cmd[-1]:
            return next(poll_responses)
        if cmd[0] == "bash":
            return CommandOutput(0, stdout="98765\n")
        return CommandOutput(0, stdout="ok")

    executor = SlurmRemoteSpoolExecutor(
        _make_config(lease_job_id="3529050"),
        command_runner=_runner,
    )
    executor.active_src_remote_dir = f"{DEFAULT_REMOTE_ROOT}/src/12e427e9b0"

    handle = executor.submit_job(
        "bench-sample-c16",
        "bash /workspace/TensorRT-LLM/run_bench.sh --concurrency 16",
        gpus=4,
        workdir="/workspace/TensorRT-LLM",
        extra_env={"TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS": "1.772"},
    )
    assert isinstance(handle, RemoteJobHandle)
    assert handle.job_id == "bench-sample-c16"
    assert handle.script_path == f"{DEFAULT_REMOTE_ROOT}/spools/jobs/bench-sample-c16.sh"
    assert handle.log_path == f"{DEFAULT_REMOTE_ROOT}/spools/logs/bench-sample-c16.log"
    assert handle.rc_path == f"{DEFAULT_REMOTE_ROOT}/spools/done/bench-sample-c16.rc"
    assert "--gres=gpu:4" in handle.launch_command
    assert "--gres=none" not in handle.launch_command
    assert f"--container-image={_SAMPLE_IMAGE}" in handle.launch_command

    # Decode and syntax-check the node-local wrapper script.
    stage_script = calls[0][-1]
    _check_shell_syntax(stage_script, tmp_path, "stage_job_wrapper.sh")
    match = re.search(r"printf '%s' ([A-Za-z0-9+/=]+) \| base64 -d", stage_script)
    assert match is not None
    wrapper = base64.b64decode(match.group(1)).decode("utf-8")
    _check_shell_syntax(wrapper, tmp_path, "job_wrapper.sh")
    assert f"export LD_PRELOAD={_SAMPLE_LD_PRELOAD}" in wrapper
    assert "export TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1.772" in wrapper
    assert "CUDA_VISIBLE_DEVICES=" not in wrapper
    assert 'mv -f "$tmp" "$RC_PATH"' in wrapper
    assert f"RC_PATH={handle.rc_path}" in wrapper
    assert f"LOG_PATH={handle.log_path}" in wrapper

    # Verify detached SSH launcher uses bash + setsid + nohup and passes container flags.
    launch_cmd = calls[1]
    assert launch_cmd[0] == "bash"
    _check_shell_syntax(launch_cmd[-1], tmp_path, "launch_detached.sh", shell="bash")
    assert "setsid" in launch_cmd[-1]
    assert "nohup bash -c" in launch_cmd[-1]
    assert "</dev/null >/dev/null 2>&1 & echo $!" in launch_cmd[-1]
    assert "--gres=gpu:4" in launch_cmd[-1]
    assert "--gres=none" not in launch_cmd[-1]
    assert "/nfs/unmounted" not in launch_cmd[-1]

    # Poll lifecycle transitions.
    r1 = executor.poll_job(None, "bench-sample-c16")
    assert isinstance(r1, JobPollResult) and r1.done is False and "pending" in r1.detail
    r2 = executor.poll_job(None, "bench-sample-c16")
    assert r2.done is False and "running" in r2.detail
    r3 = executor.poll_job(None, "bench-sample-c16")
    assert r3.done is False and "transient" in r3.detail

    # Directly verify compatibility with PerfOptimizeV2Workflow(spool_executor=executor).
    repo = tmp_path / "wf-repo"
    _init_git_repo(repo)
    task_path = tmp_path / "wf-task.yaml"
    task_path.write_text(
        yaml.safe_dump(
            {
                "identity": {
                    "checkpoint_path": "/mnt/checkpoint",
                    "arch": "sm_100",
                    "trtllm_repo_path": str(repo),
                    "base_ref": "HEAD",
                },
                "scenario": {
                    "harness": "trtllm_bench",
                    "harness_config": {"isl": 8192, "osl": 1024, "num_requests": 8},
                    "metric_policy": {
                        "x_axis": "interactivity_tok_s_user",
                        "y_axis": "throughput_tok_s_gpu",
                        "count_cached_tokens": False,
                    },
                    "invariants": {"max_seq_len": 1048576},
                },
                "objective": {"mode": "full_pareto"},
                "search_space": {
                    "deployments": ["agg"],
                    "approaches": ["config"],
                    "bans": ["no_lossy_quant"],
                    "code_policy": {"auto_allowed_paths": ["tensorrt_llm/"]},
                },
                "gates": {
                    "noise": {"rule": "3se", "min_rel_pct": 1.0, "gray_zone_pct": 2.5},
                    "accuracy": {
                        "l1_fast": {"logits_kl_max": 0.05},
                        "l2_milestone": {"benchmark": "gsm8k", "reference": 91.9},
                    },
                    "hygiene": {"static_debt": True},
                },
                "budget": {"max_gpu_hours": 8.0, "low_roi_action": "notify"},
                "agents": {
                    "defaults": {
                        "backend": "devin",
                        "model": "gemini-4-neon-xhigh",
                        "reasoning_effort": "high",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    spec = load_and_validate_task_yaml(task_path)
    wf = PerfOptimizeV2Workflow(spec, tmp_path / "ws", spool_executor=executor)
    assert wf._free_gpus() == 4
    snap = wf._resource_snapshot()
    assert snap["lease_job_id"] == "3529050"

    r4 = wf._poll_job(None, "bench-sample-c16", "")  # type: ignore[arg-type]
    assert isinstance(r4, JobPollResult)
    assert r4.done is True and r4.rc == 0

    r5 = wf._poll_job(None, "bench-sample-c16", "")  # type: ignore[arg-type]
    assert isinstance(r5, JobPollResult)
    assert r5.done is True and r5.rc == 137

    with pytest.raises(ValueError, match="invalid job_id"):
        executor.submit_job("../evil", "echo hi")


def test_fetch_artifacts_safe_extraction_and_validation(tmp_path: Path) -> None:
    nfs_stage = tmp_path / "nfs-stage"
    local_out = tmp_path / "fetched"
    recorded: list[tuple[str, ...]] = []

    def _runner_ok(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(argv)
        recorded.append(cmd)
        match = re.search(r"mv -f \S+ (\S+)$", cmd[-1])
        assert match is not None
        stage_tar = Path(match.group(1))
        _make_tar_gz(
            stage_tar,
            {
                "bench_result.json": b'{"throughput_tok_s_gpu": 12345.6}\n',
                "sub/metrics.txt": b"ok\n",
            },
        )
        return CommandOutput(0)

    executor = SlurmRemoteSpoolExecutor(
        _make_config(lease_job_id="3529060"),
        command_runner=_runner_ok,
    )
    dest = executor.fetch_artifacts(
        f"{DEFAULT_REMOTE_ROOT}/runs/run-1",
        local_out,
        nfs_stage_dir=nfs_stage,
    )

    assert dest == local_out
    assert (local_out / "bench_result.json").read_text(encoding="utf-8").strip().startswith("{")
    assert (local_out / "sub" / "metrics.txt").read_text(encoding="utf-8") == "ok\n"
    # Temporary staging tarball cleaned up by default.
    assert list(nfs_stage.glob("artifacts-*.tar.gz")) == []

    assert recorded[0][0] == "bash"
    login_shell = recorded[0][-1]
    _check_shell_syntax(login_shell, tmp_path, "fetch_artifacts.sh", shell="bash")
    assert "--jobid=3529060" in login_shell
    assert "--nodes=1 --ntasks=1" in login_shell
    assert "--gres=none" not in login_shell

    # Rejects archive containing only empty files.
    def _runner_empty_files(argv: Sequence[str]) -> CommandOutput:
        match = re.search(r"mv -f \S+ (\S+)$", argv[-1])
        assert match is not None
        _make_tar_gz(Path(match.group(1)), {"empty.txt": b""})
        return CommandOutput(0)

    empty_exec = SlurmRemoteSpoolExecutor(
        _make_config(lease_job_id="3529061"),
        command_runner=_runner_empty_files,
    )
    with pytest.raises(RuntimeError, match="no non-empty files"):
        empty_exec.fetch_artifacts(
            f"{DEFAULT_REMOTE_ROOT}/runs/empty",
            tmp_path / "out-empty",
            nfs_stage_dir=nfs_stage,
        )

    # Rejects path-traversal archive member.
    def _runner_traversal(argv: Sequence[str]) -> CommandOutput:
        match = re.search(r"mv -f \S+ (\S+)$", argv[-1])
        assert match is not None
        _make_tar_gz(Path(match.group(1)), {"../escape.txt": b"bad"})
        return CommandOutput(0)

    trav_exec = SlurmRemoteSpoolExecutor(
        _make_config(lease_job_id="3529062"),
        command_runner=_runner_traversal,
    )
    with pytest.raises(ValueError, match="unsafe archive member"):
        trav_exec.fetch_artifacts(
            f"{DEFAULT_REMOTE_ROOT}/runs/trav",
            tmp_path / "out-trav",
            nfs_stage_dir=nfs_stage,
        )

    # Rejects forbidden staging prefix.
    with pytest.raises(ValueError, match="/home/quota-limited"):
        executor.fetch_artifacts(
            f"{DEFAULT_REMOTE_ROOT}/runs/run-1",
            local_out,
            nfs_stage_dir=Path("/home/quota-limited/stage"),
        )


def test_make_slurm_remote_runner_command_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append({"cmd": cmd, "kwargs": kwargs})
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.delenv(ENV_SLURM_HELPER, raising=False)
    monkeypatch.delenv(ENV_SLURM_PYTHON, raising=False)

    # Native Slurm execution when no helper is configured.
    native_runner = make_slurm_remote_runner(default_timeout_s=90)
    assert native_runner(["squeue", "--me"], timeout_s=30) == CommandOutput(
        0, stdout="ok\n", stderr=""
    )
    assert seen[-1]["cmd"] == ["squeue", "--me"]
    assert seen[-1]["kwargs"]["timeout"] == 40

    # SSH helper execution when helper_path or PERFOPT_SLURM_HELPER is provided.
    runner = make_slurm_remote_runner(
        helper_path="/opt/slurm_helper.py",
        python_bin="/usr/bin/python3",
        target="login",
        default_timeout_s=90,
    )
    out = runner(["squeue", "--me"], timeout_s=2400)
    assert out == CommandOutput(0, stdout="ok\n", stderr="")
    assert seen[-1]["cmd"] == [
        "/usr/bin/python3",
        "/opt/slurm_helper.py",
        "exec",
        "--target",
        "login",
        "--timeout-seconds",
        "2400",
        "--",
        "squeue",
        "--me",
    ]
    assert seen[-1]["kwargs"]["timeout"] == 2410

    def _fake_timeout(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", _fake_timeout)
    timed_out = runner(["srun", "sleep", "999"], timeout_s=10)
    assert timed_out.returncode == 124
    assert "timed out" in timed_out.stderr


def test_remote_spool_from_task_spec_derives_roots_mounts_enroot_uri_and_use_gres(
    tmp_path: Path,
) -> None:
    """Verify automatic remote_root/build_root derivation, mount coverage, G1/G5/G7."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    site_path = tmp_path / "site.yaml"
    site_path.write_text(
        yaml.safe_dump(
            {
                "trtllm_repo_path": str(repo),
                "device": {"arch": "sm_107", "gpu_name": "GPUX", "gpus_per_node": 4},
                "environment": {
                    "kind": "slurm_lease_spool",
                    "python": "/usr/bin/python3",
                    "container_image": "docker://nvcr.io/nvidia/tensorrt-llm/release:latest",
                    "container_repo_path": "/workspace/TensorRT-LLM",
                    "mounts": [
                        "/raid/tmp/userx/models:/mnt/checkpoint:ro",
                        "/raid/tmp/userx/perf-opt-v2/src:/workspace/TensorRT-LLM",
                        "/raid/tmp/userx/perf-opt-v2/cache:/raid/tmp/userx/perf-opt-v2/cache",
                    ],
                    "autotuner_cache_dir": "/raid/tmp/userx/perf-opt-v2/cache/autotuner",
                    "flashinfer_cache_dir": "/raid/tmp/userx/perf-opt-v2/cache/flashinfer",
                    "gpus_per_node": 4,
                    "sessions": [
                        {
                            "name": "bench-1n",
                            "spool": "/raid/tmp/userx/perf-opt-v2/spools/bench",
                            "pool": "bench",
                            "exclusive": True,
                            "nodes": 1,
                            "gpus_per_node": 4,
                        }
                    ],
                    "lease": {
                        "provider": "cluster-x",
                        "partition": "batch",
                        "account": "acct-a",
                        "max_nodes": 1,
                        "use_gres": False,
                        "helper_extra_args": ["--cluster", "cluster-x"],
                        "storage_mode": "shared_fs",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    task_path = tmp_path / "task.yaml"
    task_path.write_text(
        yaml.safe_dump(
            {
                "identity": {
                    "checkpoint_path": "/mnt/checkpoint",
                    "arch": "sm_107",
                    "base_ref": "HEAD",
                },
                "scenario": {
                    "harness": "trtllm_bench",
                    "harness_config": {"isl": 1024, "osl": 256, "num_requests": 8},
                    "metric_policy": {
                        "x_axis": "interactivity_tok_s_user",
                        "y_axis": "throughput_tok_s_gpu",
                        "count_cached_tokens": False,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    spec = load_and_validate_task_yaml(task_path, site_path=site_path)
    cfg = RemoteSpoolConfig.from_task_spec(
        spec,
        lease_job_id="77001",
        extra_build_args=("--nvrtc_dynamic_linking",),
    )
    assert cfg.remote_root == "/raid/tmp/userx/perf-opt-v2"
    assert cfg.resolved_build_root == "/raid/tmp/userx/perf-opt-v2/build"
    assert cfg.models_dir_remote == "/raid/tmp/userx/models"
    assert cfg.container_image == "docker://nvcr.io#nvidia/tensorrt-llm/release:latest"
    assert cfg.use_gres is False
    assert cfg.helper_extra_args == ("--cluster", "cluster-x")
    assert cfg.storage_mode == "shared_fs"
    assert (
        cfg.env["TLLM_AUTOTUNER_CACHE_PATH"]
        == "/raid/tmp/userx/perf-opt-v2/cache/autotuner/cache.json"
    )
    assert cfg.env["FLASHINFER_WORKSPACE_BASE"] == "/raid/tmp/userx/perf-opt-v2/cache/flashinfer"

    mounts = cfg.resolved_mounts()
    assert "/raid/tmp/userx/perf-opt-v2/build:/raid/tmp/userx/perf-opt-v2/build" in mounts
    assert "/raid/tmp/userx/perf-opt-v2/stage:/raid/tmp/userx/perf-opt-v2/stage" in mounts
    assert "/raid/tmp/userx/perf-opt-v2/spools:/raid/tmp/userx/perf-opt-v2/spools" in mounts
    assert "/raid/tmp/userx/perf-opt-v2/runs:/raid/tmp/userx/perf-opt-v2/runs" in mounts

    # use_gres=False omits --gres from srun prefix; Enroot URI passes container check; -real & extra_build_args work.
    build_calls: list[tuple[str, ...]] = []
    executor = SlurmRemoteSpoolExecutor(
        cfg,
        command_runner=lambda argv: (
            build_calls.append(tuple(argv)) or CommandOutput(0, stdout="ok\n")
        ),
    )
    prefix = executor.build_srun_prefix(gpus=4, container=True, workdir="/workspace/TensorRT-LLM")
    assert all(not a.startswith("--gres=") for a in prefix)
    assert "--container-image=docker://nvcr.io#nvidia/tensorrt-llm/release:latest" in prefix

    res = executor.build_release(
        "/raid/tmp/userx/perf-opt-v2/src/deadbeef",
        cuda_architectures="sm_107-real",
        gpus=1,
    )
    assert res.ok is True
    assert "--cuda_architectures 107-real" in build_calls[-1][-1]
    assert "--nvrtc_dynamic_linking" in build_calls[-1][-1]


def test_shared_fs_mode_stdin_tar_watcher_dispatch_poll_and_stdout_fetch(tmp_path: Path) -> None:
    """Verify G4 shared_fs mode: zero sbcast, login-node spoolctl/watcher dispatch & poll, stdout tar fetch."""
    repo = tmp_path / "repo"
    full_sha = _init_git_repo(repo)
    short_sha = full_sha[:10]

    cfg = RemoteSpoolConfig(
        lease_job_id="88001",
        remote_root="/shared/fs/perf-opt-v2",
        container_image="docker://nvcr.io#nvidia/tensorrt-llm/release:latest",
        use_gres=False,
        storage_mode="shared_fs",
        remote_spoolctl_path="/shared/fs/tools/spoolctl.py",
    )

    recorded: list[tuple[tuple[str, ...], bytes | None]] = []
    artifact_tar_buf = io.BytesIO()
    with tarfile.open(fileobj=artifact_tar_buf, mode="w:gz") as tf:
        data = b'{"output_throughput": 9000.0, "mean_tpot_ms": 5.0}\n'
        info = tarfile.TarInfo(name="bench_result.json")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    artifact_b64 = base64.b64encode(artifact_tar_buf.getvalue()).decode("ascii")

    def _runner(
        argv: Sequence[str],
        *,
        timeout_s: int | None = None,
        stdin_bytes: bytes | None = None,
    ) -> CommandOutput:
        del timeout_s
        cmd = tuple(argv)
        recorded.append((cmd, stdin_bytes))
        script = cmd[-1]
        if "DISPATCH=SPOOLCTL" in script:
            return CommandOutput(0, stdout="DISPATCH=SPOOLCTL\n")
        if "STATE=DONE" in script:
            return CommandOutput(0, stdout="STATE=DONE\nRC=0\n")
        if "| base64" in script:
            return CommandOutput(0, stdout=artifact_b64 + "\n")
        return CommandOutput(0, stdout="ok\n")

    executor = SlurmRemoteSpoolExecutor(cfg, command_runner=_runner)

    # 1. stage_source_commit streams raw tar over stdin (zero sbcast, no nfs_stage_dir!).
    staged_dir = executor.stage_source_commit(repo, full_sha)
    assert staged_dir == f"/shared/fs/perf-opt-v2/src/{short_sha}"
    stage_cmd, stage_stdin = recorded[-1]
    assert stage_cmd[0] == "bash"
    assert "sbcast" not in stage_cmd[-1]
    assert "tar -xzf - -C" in stage_cmd[-1]
    assert stage_stdin is not None and len(stage_stdin) > 0

    # 2. submit_job dispatches via login-node spoolctl launch when watcher exists (zero srun!).
    handle = executor.submit_job("shared-job-1", "echo bench", gpus=4)
    assert handle.script_path == "/shared/fs/perf-opt-v2/spools/pending/shared-job-1.sh"
    assert "spoolctl" in handle.launch_command
    assert "launch" in handle.launch_command
    submit_cmd, _ = recorded[-1]
    assert submit_cmd[0] == "bash"
    assert "srun" not in submit_cmd[0]

    # 3. poll_job queries login node directly (zero srun --overlap!).
    polled = executor.poll_job(None, "shared-job-1")
    assert polled.done is True and polled.rc == 0
    poll_cmd, _ = recorded[-1]
    assert poll_cmd[0] == "bash"

    # 4. fetch_artifacts streams base64 tar over stdout directly from login node (zero srun, zero NFS!).
    local_dest = tmp_path / "shared_artifacts"
    fetched = executor.fetch_artifacts("/shared/fs/perf-opt-v2/runs/r1", local_dest)
    assert fetched == local_dest
    assert (local_dest / "bench_result.json").is_file()
    fetch_cmd, _ = recorded[-1]
    assert fetch_cmd[0] == "bash"
    assert "srun" not in fetch_cmd[-1]


def test_standard_workflow_execution_methods_mocked_e2e(tmp_path: Path) -> None:
    """Verify all 4 standard workflow methods on SlurmRemoteSpoolExecutor via mocked runner."""
    runner_dir = tmp_path / "runner"
    runner_dir.mkdir()
    for name in ("launch_server.sh", "run_bench.sh", "run_profile.sh", "run_accuracy.sh"):
        p = runner_dir / name
        p.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
        p.chmod(0o755)
    overlay_path = tmp_path / "candidate_overlay.yaml"
    overlay_path.write_text("serving_config_patch:\n  max_batch_size: 32\n", encoding="utf-8")

    cfg = RemoteSpoolConfig(
        lease_job_id="99001",
        remote_root="/shared/fs/perf-opt-v2",
        container_image="docker://nvcr.io#nvidia/tensorrt-llm/release:latest",
        storage_mode="shared_fs",
        use_gres=False,
    )

    def _pack_b64(files: dict[str, bytes]) -> str:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for fname, content in files.items():
                info = tarfile.TarInfo(name=fname)
                info.size = len(content)
                tf.addfile(info, io.BytesIO(content))
        return base64.b64encode(buf.getvalue()).decode("ascii")

    staged_payloads: dict[str, str] = {
        "profile": _pack_b64(
            {
                "provenance.json": json.dumps({"ok": True}).encode("utf-8"),
                "profile/profile.nsys-rep": b"NSYS-BINARY",
            }
        ),
        "sweep": _pack_b64(
            {
                "provenance.json": json.dumps({"ok": True}).encode("utf-8"),
                "points/c1/bench_result.json": b'{"output_throughput": 4000.0}\n',
                "points/c16/bench_result.json": b'{"output_throughput": 16000.0}\n',
            }
        ),
        "bench": _pack_b64(
            {
                "provenance.json": json.dumps(
                    {"ok": True, "staged_commit_sha": "abcdef123456"}
                ).encode("utf-8"),
                "bench/bench_result.json": b'{"output_throughput": 18000.0}\n',
                "l1/l1_logits_check.json": b'{"passed": true, "mean_kl": 0.0}\n',
            }
        ),
        "milestone": _pack_b64(
            {
                "provenance.json": json.dumps(
                    {"ok": True, "staged_commit_sha": "abcdef123456"}
                ).encode("utf-8"),
                "l2/l2_accuracy_results.json": b'{"gsm8k": 92.1}\n',
            }
        ),
    }
    submitted_commands: list[str] = []

    def _mock_runner(argv: Sequence[str], *, timeout_s: int | None = None) -> CommandOutput:
        del timeout_s
        script = argv[-1]
        if "DISPATCH=PENDING" in script:
            m = re.search(r"printf '%s' ([A-Za-z0-9+/=]+) \| base64 -d", script)
            if m:
                submitted_commands.append(base64.b64decode(m.group(1)).decode("utf-8"))
            return CommandOutput(0, stdout="DISPATCH=PENDING\n")
        if "STATE=DONE" in script:
            return CommandOutput(0, stdout="STATE=DONE\nRC=0\n")
        if "| base64" in script:
            for key, b64 in staged_payloads.items():
                if f"/{key}-" in script:
                    return CommandOutput(0, stdout=b64 + "\n")
            return CommandOutput(0, stdout=staged_payloads["bench"] + "\n")
        return CommandOutput(0, stdout="ok\n")

    executor = SlurmRemoteSpoolExecutor(cfg, command_runner=_mock_runner, poll_interval_s=0.0)
    required_keys = {
        "ok",
        "rc",
        "provenance_ok",
        "raw_result_paths",
        "logits_result_path",
        "artifacts",
        "detail",
    }

    # 1. run_profile_capture
    prof_res = executor.run_profile_capture(
        {"id": "prof-1"},
        runner_dir=runner_dir,
        out_dir=tmp_path / "out_prof",
        extra_env={"NSYS_TRACE": "cuda-sw,nvtx"},
    )
    assert required_keys <= set(prof_res)
    assert prof_res["ok"] is True
    assert prof_res["rc"] == 0
    assert prof_res["provenance_ok"] is True
    assert any(p.endswith("profile.nsys-rep") for p in prof_res["raw_result_paths"])
    assert prof_res["logits_result_path"] is None

    # 2. run_sweep_plan
    sweep_res = executor.run_sweep_plan(
        {"id": "sweep-1"},
        sweep_points=[{"point_id": "c1", "concurrency": 1}, {"point_id": "c16", "concurrency": 16}],
        runner_dir=runner_dir,
        out_dir=tmp_path / "out_sweep",
    )
    assert required_keys <= set(sweep_res)
    assert sweep_res["ok"] is True
    assert sweep_res["provenance_ok"] is True
    assert len(sweep_res["raw_result_paths"]) == 2

    # 3. run_bench_candidate
    bench_res = executor.run_bench_candidate(
        {"id": "opt-1"},
        commit_sha="abcdef123456",
        runner_dir=runner_dir,
        overlay_path=overlay_path,
        out_dir=tmp_path / "out_bench",
        run_l1_logits=True,
    )
    assert required_keys <= set(bench_res)
    assert bench_res["ok"] is True
    assert bench_res["provenance_ok"] is True
    assert any(p.endswith("bench_result.json") for p in bench_res["raw_result_paths"])
    assert bench_res["logits_result_path"] is not None
    assert bench_res["logits_result_path"].endswith("l1_logits_check.json")

    # 4. run_milestone_reconcile (must unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS!)
    mile_res = executor.run_milestone_reconcile(
        {"id": "ms-1"},
        commit_sha="abcdef123456",
        runner_dir=runner_dir,
        out_dir=tmp_path / "out_mile",
    )
    assert required_keys <= set(mile_res)
    assert mile_res["ok"] is True
    assert mile_res["provenance_ok"] is True
    assert any(p.endswith("l2_accuracy_results.json") for p in mile_res["raw_result_paths"])
    assert any("env -u TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS" in c for c in submitted_commands)


def test_mount_path_mapper_bidirectional_and_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify B3 MountPathMapper parsing, longest-prefix precedence, and strict boundaries."""
    spec = "/shared/root=/mnt/local/root, /shared/root/sub=/mnt/local/sub"
    mapper = MountPathMapper.parse(spec)
    assert bool(mapper) is True
    assert mapper.has_remote("/shared/root/spools/bench")
    assert mapper.has_local("/mnt/local/sub/file.txt")

    # Longest prefix wins in both directions.
    assert mapper.to_local("/shared/root/sub/a/b") == Path("/mnt/local/sub/a/b")
    assert mapper.to_local("/shared/root/spools/bench") == Path("/mnt/local/root/spools/bench")
    assert mapper.to_local("/shared/root") == Path("/mnt/local/root")
    assert mapper.to_remote("/mnt/local/sub/a/b") == "/shared/root/sub/a/b"
    assert mapper.to_remote("/mnt/local/root/spools/bench") == "/shared/root/spools/bench"
    assert mapper.to_remote("/mnt/local/root") == "/shared/root"

    # Strict directory boundary check (no false prefix match on sibling directories).
    with pytest.raises(ValueError, match="no mount mapping covers remote path"):
        mapper.to_local("/shared/root2/spools/bench")
    with pytest.raises(ValueError, match="no mount mapping covers local path"):
        mapper.to_remote("/mnt/local/root2/spools/bench")

    # Non-strict mode passes through unmapped paths unchanged.
    assert mapper.to_local("/unmapped/x", strict=False) == Path("/unmapped/x")
    assert mapper.to_remote("/unmapped/y", strict=False) == "/unmapped/y"

    # Environment variable loading and malformed spec rejection.
    monkeypatch.setenv(ENV_MOUNT_MAP, "/cluster/scratch=/mnt/cluster")
    env_mapper = MountPathMapper.from_env()
    assert env_mapper.to_local("/cluster/scratch/runs/r1") == Path("/mnt/cluster/runs/r1")

    with pytest.raises(ValueError, match="expected '<remote_prefix>=<local_prefix>'"):
        MountPathMapper.parse("/cluster/scratch")
    with pytest.raises(ValueError, match="absolute POSIX paths"):
        MountPathMapper.parse("relative/path=/mnt/cluster")


def test_mounted_shared_spool_executor_submit_poll_stage_fetch_and_bench(tmp_path: Path) -> None:
    """Verify B3 MountedSharedSpoolExecutor end-to-end over local POSIX mount (zero SSH/srun)."""
    local_mount = tmp_path / "local_mount"
    local_mount.mkdir()
    remote_prefix = "/cluster/shared/user-a"
    remote_root = f"{remote_prefix}/perf-opt-v2"
    remote_spool = f"{remote_root}/spools/bench"
    mapper = MountPathMapper(((remote_prefix, str(local_mount)),))

    cfg = RemoteSpoolConfig(
        lease_job_id="1700888",
        remote_root=remote_root,
        spool_dir=remote_spool,
        container_image="/cluster/shared/images/trtllm.sqsh",
        storage_mode="shared_fs",
        use_gres=False,
        gpus_per_node=4,
    )
    executor = MountedSharedSpoolExecutor(
        cfg,
        mount_map=mapper,
        poll_interval_s=0.01,
        job_timeout_s=10.0,
    )
    snap = executor.resource_snapshot()
    assert snap["executor"] == "mounted_shared_spool"
    assert snap["spool_dir"] == remote_spool

    # 1. submit_job + poll_job atomic POSIX pending -> running -> stale-token -> done lifecycle.
    handle = executor.submit_job("bench-test-1", "echo hello-mounted", gpus=4, workdir="/tmp")
    assert handle.script_path == f"{remote_spool}/pending/bench-test-1.sh"
    local_spool = mapper.to_local(remote_spool)
    pending_file = local_spool / "pending" / "bench-test-1.sh"
    assert pending_file.is_file()
    pending_text = pending_file.read_text(encoding="utf-8")
    assert "#spool: gpus=4 token=" in pending_text
    assert "echo hello-mounted" in pending_text

    polled_pending = executor.poll_job(None, "bench-test-1")
    assert polled_pending.done is False

    # Stale receipt token is ignored.
    (local_spool / "done" / "bench-test-1.json").write_text(
        json.dumps({"rc": 1, "token": "old-token", "reason": "exit"}),
        encoding="utf-8",
    )
    (local_spool / "done" / "bench-test-1.rc").write_text("1\n", encoding="utf-8")
    assert executor.poll_job(None, "bench-test-1").done is False

    # Matching receipt token marks job done with rc=0.
    token_match = re.search(r"token=([0-9a-f]+)", pending_text)
    assert token_match is not None
    (local_spool / "done" / "bench-test-1.json").write_text(
        json.dumps({"rc": 0, "token": token_match.group(1), "reason": "exit"}),
        encoding="utf-8",
    )
    (local_spool / "done" / "bench-test-1.rc").write_text("0\n", encoding="utf-8")
    polled_done = executor.poll_job(None, "bench-test-1")
    assert polled_done.done is True
    assert polled_done.rc == 0

    # 2. stage_source_commit unpacks into <stage_remote_dir>/<sha12> and also supports spool unpack.
    repo = tmp_path / "src_repo"
    full_sha = _init_git_repo(repo)
    short_sha = full_sha[:12]

    stop_worker = threading.Event()
    executed_scripts: list[str] = []

    def _fake_compute_watcher() -> None:
        pdir = local_spool / "pending"
        ddir = local_spool / "done"
        ldir = local_spool / "logs"
        while not stop_worker.is_set():
            if pdir.is_dir():
                for script_path in sorted(pdir.glob("*.sh")):
                    jname = script_path.stem
                    if jname == "bench-test-1":
                        continue
                    txt = script_path.read_text(encoding="utf-8")
                    executed_scripts.append(txt)
                    m_tok = re.search(r"token=([0-9a-f]+)", txt)
                    tok = m_tok.group(1) if m_tok else ""
                    script_path.unlink(missing_ok=True)
                    ldir.mkdir(parents=True, exist_ok=True)
                    ddir.mkdir(parents=True, exist_ok=True)
                    if jname.startswith("free-stage-"):
                        # Translate remote_prefix -> local_mount and execute real sha256 + tar unpack!
                        local_txt = txt.replace(remote_prefix, str(local_mount))
                        proc = subprocess.run(
                            ["bash", "-c", local_txt],
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        (ldir / f"{jname}.log").write_text(
                            proc.stdout + proc.stderr, encoding="utf-8"
                        )
                        rc = proc.returncode
                    elif jname.startswith(("bench-", "profile-", "sweep-", "milestone-")):
                        m_out = re.search(r"mkdir -p '?([^\s']+)'?", txt)
                        assert m_out is not None, f"missing mkdir -p in script:\n{txt}"
                        local_out = mapper.to_local(m_out.group(1))
                        local_out.mkdir(parents=True, exist_ok=True)
                        (local_out / "provenance.json").write_text(
                            json.dumps({"ok": True, "staged_commit_sha": full_sha}),
                            encoding="utf-8",
                        )
                        if jname.startswith("bench-"):
                            (local_out / "bench").mkdir(parents=True, exist_ok=True)
                            (local_out / "l1").mkdir(parents=True, exist_ok=True)
                            (local_out / "bench" / "bench_result.json").write_text(
                                json.dumps({"output_throughput": 1234.5, "mean_tpot_ms": 6.2})
                                + "\n",
                                encoding="utf-8",
                            )
                            (local_out / "l1" / "l1_logits_check.json").write_text(
                                json.dumps({"passed": True, "mean_kl": 0.001}) + "\n",
                                encoding="utf-8",
                            )
                        elif jname.startswith("profile-"):
                            (local_out / "profile").mkdir(parents=True, exist_ok=True)
                            (local_out / "profile" / "trace.nsys-rep").write_bytes(b"NSYS-TRACE")
                        elif jname.startswith("sweep-"):
                            (local_out / "points" / "c1").mkdir(parents=True, exist_ok=True)
                            (local_out / "points" / "c1" / "bench_result.json").write_text(
                                json.dumps({"output_throughput": 900.0}) + "\n",
                                encoding="utf-8",
                            )
                        elif jname.startswith("milestone-"):
                            (local_out / "l2").mkdir(parents=True, exist_ok=True)
                            (local_out / "l2" / "l2_accuracy_results.json").write_text(
                                json.dumps({"gsm8k": 92.3}) + "\n",
                                encoding="utf-8",
                            )
                        (ldir / f"{jname}.log").write_text(f"{jname} ok\n", encoding="utf-8")
                        rc = 0
                    elif jname.startswith("build-"):
                        (ldir / f"{jname}.log").write_text(
                            "BUILD_VERIFIED_SO=/workspace/TensorRT-LLM/tensorrt_llm/libs/libtensorrt_llm.so\n",
                            encoding="utf-8",
                        )
                        rc = 0
                    elif jname.startswith("preflight-"):
                        (ldir / f"{jname}.log").write_text(
                            "HOSTNAME=gpu-node-01\n"
                            "GPU_LINE=0, GPU-X, 280000 MiB, 0000:01:00.0\n"
                            "GPU_LINE=1, GPU-X, 280000 MiB, 0000:02:00.0\n"
                            "GPU_LINE=2, GPU-X, 280000 MiB, 0000:03:00.0\n"
                            "GPU_LINE=3, GPU-X, 280000 MiB, 0000:04:00.0\n"
                            "GPU_COUNT=4\n"
                            "MODEL_SHARDS_EXPECTED=0\n"
                            "MODEL_SHARDS_PRESENT=0\n"
                            "CONTAINER_IMAGE_PRESENT=1\n",
                            encoding="utf-8",
                        )
                        rc = 0
                    else:
                        (ldir / f"{jname}.log").write_text("ok\n", encoding="utf-8")
                        rc = 0
                    (ddir / f"{jname}.json").write_text(
                        json.dumps({"rc": rc, "token": tok, "reason": "exit"}),
                        encoding="utf-8",
                    )
                    (ddir / f"{jname}.rc").write_text(f"{rc}\n", encoding="utf-8")
            time.sleep(0.01)

    worker = threading.Thread(target=_fake_compute_watcher, daemon=True)
    worker.start()
    try:
        # Preflight via spool job.
        pf = executor.preflight_node(gpus=4, stage_caches=False)
        assert pf.ok is True
        assert pf.hostname == "gpu-node-01"
        assert pf.gpu_count == 4

        # Stage source commit: unpacks cleanly into <stage_remote_dir>/<sha12>.
        staged_remote = executor.stage_source_commit(repo, full_sha)
        assert staged_remote == f"{remote_root}/stage/{short_sha}"
        local_unpacked = mapper.to_local(staged_remote)
        assert (local_unpacked / "README.md").read_text(encoding="utf-8") == "remote spool smoke\n"
        assert (local_unpacked / ".staged_commit_sha").read_text(
            encoding="utf-8"
        ).strip() == full_sha

        # Explicit unpack_via_spool=True still supports lightweight gpus=0 spool job unpack.
        staged_via_spool = executor.stage_source_commit(repo, full_sha, unpack_via_spool=True)
        assert staged_via_spool == f"{remote_root}/stage/{short_sha}"
        assert any("#spool: gpus=0 " in s for s in executed_scripts)

        # fetch_artifacts copies directly from local mount.
        remote_art_dir = f"{remote_root}/runs/manual-art"
        local_art_src = mapper.to_local(remote_art_dir)
        local_art_src.mkdir(parents=True, exist_ok=True)
        (local_art_src / "metrics.json").write_text('{"tok_s": 500.0}\n', encoding="utf-8")
        fetched_dest = tmp_path / "fetched_local"
        assert executor.fetch_artifacts(remote_art_dir, fetched_dest) == fetched_dest
        assert (fetched_dest / "metrics.json").is_file()

        # run_bench_candidate end-to-end over mounted shared FS.
        runner_dir = tmp_path / "runner"
        runner_dir.mkdir()
        for name in ("launch_server.sh", "run_bench.sh", "run_profile.sh", "run_accuracy.sh"):
            p = runner_dir / name
            p.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
            p.chmod(0o755)
        overlay = tmp_path / "overlay.yaml"
        overlay.write_text("serving_config_patch:\n  max_batch_size: 16\n", encoding="utf-8")

        bench_out = tmp_path / "bench_out"
        bench_res = executor.run_bench_candidate(
            {"id": "cand-1"},
            commit_sha=full_sha,
            runner_dir=runner_dir,
            overlay_path=overlay,
            out_dir=bench_out,
            run_l1_logits=True,
        )
        assert bench_res["ok"] is True
        assert bench_res["rc"] == 0
        assert bench_res["provenance_ok"] is True
        assert any(p.endswith("bench_result.json") for p in bench_res["raw_result_paths"])
        assert bench_res["logits_result_path"] is not None
        assert bench_res["logits_result_path"].endswith("l1_logits_check.json")

        # build_release, run_profile_capture, run_sweep_plan, run_milestone_reconcile.
        build_res = executor.build_release(staged_remote, cuda_architectures="sm_103-real", gpus=1)
        assert build_res.ok is True
        assert "FAST_BUILD=OFF" in executed_scripts[-1]
        assert "--cuda_architectures 103-real" in executed_scripts[-1]

        prof_res = executor.run_profile_capture(
            {"id": "prof-1"},
            runner_dir=runner_dir,
            out_dir=tmp_path / "prof_out",
            extra_env={"NSYS_TRACE": "cuda,nvtx"},
        )
        assert prof_res["ok"] is True
        assert any(p.endswith("trace.nsys-rep") for p in prof_res["raw_result_paths"])

        sweep_res = executor.run_sweep_plan(
            {"id": "sweep-1"},
            sweep_points=[{"point_id": "c1", "concurrency": 1}],
            runner_dir=runner_dir,
            out_dir=tmp_path / "sweep_out",
        )
        assert sweep_res["ok"] is True
        assert any(p.endswith("bench_result.json") for p in sweep_res["raw_result_paths"])

        mile_res = executor.run_milestone_reconcile(
            {"id": "ms-1"},
            commit_sha=full_sha,
            runner_dir=runner_dir,
            out_dir=tmp_path / "mile_out",
        )
        assert mile_res["ok"] is True
        assert any(p.endswith("l2_accuracy_results.json") for p in mile_res["raw_result_paths"])
        assert any(
            "env -u TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS" in s for s in executed_scripts
        )
    finally:
        stop_worker.set()
        worker.join(timeout=2.0)


def test_cli_auto_dispatches_mounted_shared_spool_executor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify B4: cli.py selects MountedSharedSpoolExecutor on PERFOPT_MOUNT_MAP or slurm_broker."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    local_mnt = tmp_path / "mnt"
    local_mnt.mkdir()

    def _write_configs(provider: str, tag: str) -> tuple[Path, Path]:
        site = tmp_path / f"site_{tag}.yaml"
        site.write_text(
            yaml.safe_dump(
                {
                    "trtllm_repo_path": str(repo),
                    "device": {"arch": "sm_103", "gpu_name": "GPU-X", "gpus_per_node": 4},
                    "environment": {
                        "kind": "slurm_lease_spool",
                        "storage_mode": "shared_fs",
                        "python": "/usr/bin/python3",
                        "container_image": "docker://nvcr.io/nvidia/pytorch:26.07-py3",
                        "gpus_per_node": 4,
                        "sessions": [
                            {
                                "name": f"bench-{tag}",
                                "spool": "/cluster/shared/perf-opt-v2/spools/bench",
                                "pool": "bench",
                                "exclusive": True,
                                "nodes": 1,
                                "gpus_per_node": 4,
                            }
                        ],
                        "lease": {
                            "provider": provider,
                            "partition": "gpu-part",
                            "account": "perf-acct",
                            "max_nodes": 1,
                            "time_limit": "02:00:00",
                            "use_gres": False,
                            "storage_mode": "shared_fs",
                        },
                    },
                    "agents": {
                        "defaults": {
                            "backend": "devin",
                            "model": "gemini-4-neon-xhigh",
                            "reasoning_effort": "high",
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        task = tmp_path / f"task_{tag}.yaml"
        task.write_text(
            yaml.safe_dump(
                {
                    "identity": {
                        "checkpoint_path": "/mnt/checkpoint",
                        "arch": "sm_103",
                        "trtllm_repo_path": str(repo),
                        "base_ref": "HEAD",
                    },
                    "scenario": {
                        "harness": "trtllm_bench",
                        "harness_config": {"isl": 512, "osl": 128, "num_requests": 8},
                        "metric_policy": {
                            "x_axis": "interactivity_tok_s_user",
                            "y_axis": "throughput_tok_s_gpu",
                            "count_cached_tokens": False,
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        return site, task

    captured: list[Any] = []

    def _capture_run(self: PerfOptimizeV2Workflow) -> WorkflowResult:
        pf = self.preflight()
        captured.append(self.spool_executor)
        report = self.deliver("done")
        return WorkflowResult(
            verdict="done",
            workspace=self.workspace,
            report_path=report,
            preflight=pf,
            frontier_version=1,
            e2e_reconcile_owed=0,
        )

    monkeypatch.setattr(PerfOptimizeV2Workflow, "run", _capture_run)

    # 1. PERFOPT_MOUNT_MAP set on non-broker cluster -> MountedSharedSpoolExecutor.
    site_ssh, task_ssh = _write_configs("slurm_ssh", "sshfs")
    monkeypatch.setenv(ENV_LEASE_JOB_ID, "22001")
    monkeypatch.setenv(ENV_MOUNT_MAP, f"/cluster/shared={local_mnt}")
    rc1 = run_cli(
        [
            "--task",
            str(task_ssh),
            "--site",
            str(site_ssh),
            "--workspace",
            str(tmp_path / "ws1"),
            "--skip-commit-check",
        ]
    )
    assert rc1 == 0
    assert isinstance(captured[-1], MountedSharedSpoolExecutor)
    assert captured[-1].mount_map.to_local("/cluster/shared/a") == local_mnt / "a"
    assert captured[-1].config.lease_job_id == "22001"

    # 2. lease.provider == "slurm_broker" (even without PERFOPT_MOUNT_MAP) -> MountedSharedSpoolExecutor.
    site_br, task_br = _write_configs("slurm_broker", "broker")
    monkeypatch.delenv(ENV_MOUNT_MAP, raising=False)
    monkeypatch.delenv(ENV_LEASE_JOB_ID, raising=False)
    rc2 = run_cli(
        [
            "--task",
            str(task_br),
            "--site",
            str(site_br),
            "--workspace",
            str(tmp_path / "ws2"),
            "--skip-commit-check",
        ]
    )
    assert rc2 == 0
    assert isinstance(captured[-1], MountedSharedSpoolExecutor)
    assert captured[-1].config.container_image == "docker://nvcr.io/nvidia/pytorch:26.07-py3"

    # 3. Standard slurm_ssh without PERFOPT_MOUNT_MAP -> original SlurmRemoteSpoolExecutor unchanged.
    monkeypatch.setenv(ENV_LEASE_JOB_ID, "22002")
    rc3 = run_cli(
        [
            "--task",
            str(task_ssh),
            "--site",
            str(site_ssh),
            "--workspace",
            str(tmp_path / "ws3"),
            "--skip-commit-check",
        ]
    )
    assert rc3 == 0
    assert isinstance(captured[-1], SlurmRemoteSpoolExecutor)
    assert captured[-1].config.lease_job_id == "22002"


def test_remote_spool_base_config_server_nsys_wall_s_setup_and_active_src(tmp_path: Path) -> None:
    """Verify --base-config, --ready-timeout 1800, server-side nsys, wall_s, setup, and active_src."""
    repo = tmp_path / "repo"
    full_sha = _init_git_repo(repo)
    local_mount = tmp_path / "local_mount"
    local_mount.mkdir()
    remote_prefix = "/cluster/shared/acct"
    remote_root = f"{remote_prefix}/perf-opt-v2"
    remote_spool = f"{remote_root}/spools/bench"

    site_path = tmp_path / "site.yaml"
    site_path.write_text(
        yaml.safe_dump(
            {
                "trtllm_repo_path": str(repo),
                "device": {"arch": "sm_100", "gpu_name": "GPU-X", "gpus_per_node": 4},
                "environment": {
                    "kind": "slurm_lease_spool",
                    "storage_mode": "shared_fs",
                    "python": "/opt/venv/bin/python",
                    "container_image": f"{remote_root}/runtime.sqsh",
                    "mounts": [
                        f"{remote_prefix}/models:/mnt/checkpoint:ro",
                        f"{remote_root}/src:/workspace/TensorRT-LLM",
                        f"{remote_root}/work:{remote_root}/work",
                    ],
                    "setup": [
                        "ulimit -s 65536",
                        "unset UCX_CUDA_IPC_ENABLE_MNNVL",
                    ],
                    "gpus_per_node": 4,
                    "sessions": [
                        {
                            "name": "bench-1n",
                            "spool": remote_spool,
                            "pool": "bench",
                            "exclusive": True,
                            "nodes": 1,
                            "gpus_per_node": 4,
                        }
                    ],
                    "lease": {
                        "provider": "slurm_broker",
                        "partition": "gpu-part",
                        "account": "perf-acct",
                        "storage_mode": "shared_fs",
                    },
                    "access": {
                        "helper_cmd": ["/opt/bin/slurm-broker", "--agent", "runner"],
                        "mount_map": {remote_prefix: str(local_mount)},
                        "poll_interval_s": 22.0,
                        "transient_retries": 4,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    task_path = tmp_path / "task.yaml"
    task_path.write_text(
        yaml.safe_dump(
            {
                "identity": {
                    "checkpoint_path": "/mnt/checkpoint",
                    "arch": "sm_100",
                    "trtllm_repo_path": str(repo),
                    "base_ref": "HEAD",
                },
                "scenario": {
                    "harness": "trtllm_bench",
                    "harness_config": {"isl": 4096, "osl": 512, "num_requests": 8},
                    "metric_policy": {
                        "x_axis": "interactivity_tok_s_user",
                        "y_axis": "throughput_tok_s_gpu",
                        "count_cached_tokens": False,
                    },
                },
                "search_space": {
                    "deployments": ["agg"],
                    "approaches": ["config"],
                    "seed_configs": [
                        {
                            "name": "agg_tp4_seed",
                            "checkpoint_format": "custom",
                            "modeling_v2": "require",
                            "max_batch_size": 20,
                            "kv_cache_config": {"dtype": "fp8", "enable_block_reuse": False},
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    spec = load_and_validate_task_yaml(task_path, site_path=site_path)
    cfg = RemoteSpoolConfig.from_task_spec(spec, lease_job_id="778899")

    # Verify access block, active_src_remote_dir aligned to mounts, and seed_config materialization.
    assert cfg.helper_cmd == ("/opt/bin/slurm-broker", "--agent", "runner")
    assert cfg.mount_map == {remote_prefix: str(local_mount)}
    assert cfg.poll_interval_s == 22.0
    assert cfg.transient_retries == 4
    assert cfg.active_src_remote_dir == f"{remote_root}/src"
    assert cfg.setup == ("ulimit -s 65536", "unset UCX_CUDA_IPC_ENABLE_MNNVL")
    parsed_seed = yaml.safe_load(cfg.base_serving_config_yaml)
    assert "name" not in parsed_seed
    assert parsed_seed["checkpoint_format"] == "custom"
    assert parsed_seed["max_batch_size"] == 20

    # MountedSharedSpoolExecutor auto-adopts config.mount_map, poll_interval_s, and active_src_remote_dir!
    default_exec = MountedSharedSpoolExecutor(cfg)
    assert default_exec.poll_interval_s == 22.0
    assert default_exec.active_src_remote_dir == f"{remote_root}/src"
    assert default_exec.mount_map.to_local(remote_spool) == local_mount / "perf-opt-v2/spools/bench"

    executor = MountedSharedSpoolExecutor(cfg, poll_interval_s=0.01, job_timeout_s=10.0)
    local_spool = executor.mount_map.to_local(remote_spool)
    runner_dir = tmp_path / "runner"
    runner_dir.mkdir()
    for name in ("launch_server.sh", "run_bench.sh", "run_profile.sh", "run_accuracy.sh"):
        p = runner_dir / name
        p.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
        p.chmod(0o755)

    captured_scripts: dict[str, str] = {}
    stop_ev = threading.Event()

    def _watcher() -> None:
        pdir = local_spool / "pending"
        ddir = local_spool / "done"
        ldir = local_spool / "logs"
        while not stop_ev.is_set():
            if pdir.is_dir():
                for sp in sorted(pdir.glob("*.sh")):
                    jname = sp.stem
                    txt = sp.read_text(encoding="utf-8")
                    prefix = jname.split("-", 1)[0]
                    captured_scripts[prefix] = txt
                    tok_m = re.search(r"token=([0-9a-f]+)", txt)
                    tok = tok_m.group(1) if tok_m else ""
                    sp.unlink(missing_ok=True)
                    m_out = re.search(r"mkdir -p '?([^\s']+)'?", txt)
                    assert m_out is not None
                    l_out = executor.mount_map.to_local(m_out.group(1))
                    l_out.mkdir(parents=True, exist_ok=True)
                    (l_out / "provenance.json").write_text(
                        json.dumps({"ok": True}), encoding="utf-8"
                    )
                    (l_out / "bench_result.json").write_text(
                        '{"output_throughput": 100.0}\n', encoding="utf-8"
                    )
                    ldir.mkdir(parents=True, exist_ok=True)
                    ddir.mkdir(parents=True, exist_ok=True)
                    (ldir / f"{jname}.log").write_text("ok\n", encoding="utf-8")
                    (ddir / f"{jname}.json").write_text(
                        json.dumps({"rc": 0, "token": tok, "reason": "exit"}), encoding="utf-8"
                    )
                    (ddir / f"{jname}.rc").write_text("0\n", encoding="utf-8")
            time.sleep(0.01)

    t = threading.Thread(target=_watcher, daemon=True)
    t.start()
    try:
        # 1. run_profile_capture: server-side nsys wrapping launch_server.sh, --base-config, wall=1500.
        prof = executor.run_profile_capture(
            {"id": "p1"},
            runner_dir=runner_dir,
            out_dir=tmp_path / "out_prof",
        )
        assert prof["ok"] is True
        prof_sh = captured_scripts["profile"]
        assert "#spool:" in prof_sh and "wall=1500" in prof_sh
        assert "ulimit -s 65536" in prof_sh
        assert "unset UCX_CUDA_IPC_ENABLE_MNNVL" in prof_sh
        assert "--base-config" in prof_sh and "config/base_serving_config.yaml" in prof_sh
        assert "--ready-timeout 1800" in prof_sh
        # Server-side profiling invariant: run_profile.sh wraps launch_server.sh (not run_bench.sh).
        idx_prof = prof_sh.index("runner/run_profile.sh")
        idx_srv = prof_sh.index("runner/launch_server.sh")
        idx_bench = prof_sh.index("runner/run_bench.sh")
        assert idx_prof < idx_srv < idx_bench
        assert "--wait-cmd" in prof_sh[idx_srv:idx_bench]
        staged_base = yaml.safe_load(
            (tmp_path / "out_prof" / "base_serving_config.yaml").read_text()
        )
        assert staged_base["checkpoint_format"] == "custom"
        assert "name" not in staged_base

        # 2. run_bench_candidate with explicit base_config_path, ready_timeout_s=1200, wall_s=900.
        custom_cfg = tmp_path / "custom_base.yaml"
        custom_cfg.write_text("max_batch_size: 64\n", encoding="utf-8")
        bench = executor.run_bench_candidate(
            {"id": "b1"},
            commit_sha=full_sha,
            runner_dir=runner_dir,
            overlay_path=None,
            out_dir=tmp_path / "out_bench",
            base_config_path=custom_cfg,
            ready_timeout_s=1200,
            wall_s=900,
        )
        assert bench["ok"] is True
        bench_sh = captured_scripts["bench"]
        assert "wall=900" in bench_sh
        assert "--ready-timeout 1200" in bench_sh
        assert "--base-config" in bench_sh
        # Source mount aligns with configured /workspace/TensorRT-LLM rather than fabricated src/<sha10>.
        assert f"src/{full_sha[:10]}" not in bench_sh
        assert yaml.safe_load(
            (tmp_path / "out_bench" / "base_serving_config.yaml").read_text()
        ) == {"max_batch_size": 64}

        # 3. run_sweep_plan & run_milestone_reconcile both pass --base-config, --ready-timeout, and wall=<N>.
        sweep = executor.run_sweep_plan(
            {"id": "s1", "est_minutes": 20},
            sweep_points=[{"point_id": "c1", "concurrency": 1}],
            runner_dir=runner_dir,
            out_dir=tmp_path / "out_sweep",
        )
        assert sweep["ok"] is True
        assert "wall=1200" in captured_scripts["sweep"]
        assert "--base-config" in captured_scripts["sweep"]
        assert "--ready-timeout 1800" in captured_scripts["sweep"]

        mile = executor.run_milestone_reconcile(
            {"id": "m1"},
            commit_sha=full_sha,
            runner_dir=runner_dir,
            out_dir=tmp_path / "out_mile",
        )
        assert mile["ok"] is True
        assert "wall=1500" in captured_scripts["milestone"]
        assert "--base-config" in captured_scripts["milestone"]
        assert "--ready-timeout 1800" in captured_scripts["milestone"]
    finally:
        stop_ev.set()
        t.join(timeout=2.0)


def test_remote_spool_transient_retries_exponential_backoff_and_poll_interval_15s(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify default poll_interval_s=15.0 and exponential backoff on transient SSH drops."""
    cfg = RemoteSpoolConfig(
        lease_job_id="3529999",
        remote_root=DEFAULT_REMOTE_ROOT,
        storage_mode="shared_fs",
    )
    assert cfg.poll_interval_s == 15.0
    assert cfg.transient_retries == 3

    sleep_delays: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda s: sleep_delays.append(float(s)))

    # 1. _run_remote retries kex_exchange_identification / Connection closed / Broken pipe up to 3x.
    attempts = [0]
    transient_errs = [
        CommandOutput(255, stderr="kex_exchange_identification: Connection closed by remote host"),
        CommandOutput(255, stderr="Connection reset by peer"),
        CommandOutput(255, stderr="Write failed: Broken pipe"),
        CommandOutput(0, stdout="STATE=DONE\nRC=0\n"),
    ]

    def _flaky_poll_runner(argv: Sequence[str], *, timeout_s: int | None = None) -> CommandOutput:
        del argv, timeout_s
        idx = attempts[0]
        attempts[0] += 1
        return transient_errs[idx]

    executor = SlurmRemoteSpoolExecutor(cfg, command_runner=_flaky_poll_runner)
    assert executor.poll_interval_s == 15.0
    assert executor.transient_retries == 3

    polled = executor.poll_job(None, "job-flaky")
    assert polled.done is True
    assert polled.rc == 0
    assert attempts[0] == 4
    assert sleep_delays == [2.0, 4.0, 8.0]

    # 2. fetch_artifacts uses bash -c and retries transient kex drop transparently.
    sleep_delays.clear()
    fetch_calls: list[tuple[str, ...]] = []
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
        payload = b'{"ok": true}\n'
        info = tarfile.TarInfo(name="metrics.json")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    tar_b64 = base64.b64encode(tar_buf.getvalue()).decode("ascii")

    def _flaky_fetch_runner(argv: Sequence[str], *, timeout_s: int | None = None) -> CommandOutput:
        del timeout_s
        fetch_calls.append(tuple(argv))
        if len(fetch_calls) < 3:
            return CommandOutput(255, stderr="kex_exchange_identification: banner exchange")
        return CommandOutput(0, stdout=tar_b64 + "\n")

    fetch_exec = SlurmRemoteSpoolExecutor(cfg, command_runner=_flaky_fetch_runner)
    fetched = fetch_exec.fetch_artifacts(f"{DEFAULT_REMOTE_ROOT}/runs/r-kex", tmp_path / "fetched")
    assert (fetched / "metrics.json").is_file()
    assert len(fetch_calls) == 3
    assert all(cmd[0] == "bash" for cmd in fetch_calls)
    assert sleep_delays == [2.0, 4.0]

    # 3. Non-idempotent submit_job detached launch retries pre-auth kex drop, NOT post-auth Broken pipe.
    sleep_delays.clear()
    launch_attempts = [0]

    def _kex_then_ok_launch(argv: Sequence[str], *, timeout_s: int | None = None) -> CommandOutput:
        del timeout_s
        if "setsid" in argv[-1]:
            launch_attempts[0] += 1
            if launch_attempts[0] == 1:
                return CommandOutput(255, stderr="kex_exchange_identification: Connection closed")
            return CommandOutput(0, stdout="12345\n")
        return CommandOutput(0, stdout="ok\n")

    nl_cfg = RemoteSpoolConfig(
        lease_job_id="3529998",
        remote_root=DEFAULT_REMOTE_ROOT,
        container_image=_SAMPLE_IMAGE,
        storage_mode="node_local",
        setup=("ulimit -s 65536",),
    )
    nl_exec = SlurmRemoteSpoolExecutor(nl_cfg, command_runner=_kex_then_ok_launch)
    handle = nl_exec.submit_job("job-kex-launch", "echo ok", gpus=4)
    assert handle.job_id == "job-kex-launch"
    assert launch_attempts[0] == 2
    assert sleep_delays == [2.0]

    sleep_delays.clear()
    postauth_attempts = [0]

    def _postauth_fail_launch(
        argv: Sequence[str], *, timeout_s: int | None = None
    ) -> CommandOutput:
        del timeout_s
        if "setsid" in argv[-1]:
            postauth_attempts[0] += 1
            return CommandOutput(255, stderr="Write failed: Broken pipe")
        return CommandOutput(0, stdout="ok\n")

    nl_exec2 = SlurmRemoteSpoolExecutor(nl_cfg, command_runner=_postauth_fail_launch)
    with pytest.raises(RuntimeError, match="Broken pipe"):
        nl_exec2.submit_job("job-postauth", "echo ok", gpus=4)
    assert postauth_attempts[0] == 1
    assert sleep_delays == []


def test_mounted_preflight_container_paths_skip_sqsh_and_official_metadata_44_files(
    tmp_path: Path,
) -> None:
    """Verify container mount resolution, host .sqsh skip, and 44-file metadata verification."""
    local_mount = tmp_path / "mnt"
    local_mount.mkdir()
    remote_prefix = "/cluster/shared/acct"
    remote_root = f"{remote_prefix}/perf-opt-v2"
    remote_spool = f"{remote_root}/spools/bench"
    host_models_dir = f"{remote_prefix}/models"
    host_sqsh = f"{remote_prefix}/images/runtime.sqsh"

    # 44 official files: 41 normal, 1 lfs.size, 1 nested subdir file, 1 zero-byte file.
    meta_path = tmp_path / "official_metadata.json"
    siblings: list[dict[str, Any]] = [
        {"rfilename": f"shard-{i:02d}.safetensors", "size": 100} for i in range(41)
    ]
    siblings.append({"rfilename": "tokenizer.model", "lfs": {"size": 256}})
    siblings.append({"rfilename": "draft/model.safetensors", "size": 512})
    siblings.append({"rfilename": ".gitattributes", "size": 0})
    assert len(siblings) == 44
    meta_path.write_text(json.dumps({"siblings": siblings}), encoding="utf-8")

    cfg = RemoteSpoolConfig(
        lease_job_id="1700999",
        remote_root=remote_root,
        spool_dir=remote_spool,
        container_image=host_sqsh,
        models_dir_remote=host_models_dir,
        checkpoint_mount="/mnt/checkpoint",
        official_metadata_nfs=str(meta_path),
        mounts=(
            f"{host_models_dir}:/mnt/checkpoint:ro",
            f"{remote_root}:{remote_root}",
        ),
        storage_mode="shared_fs",
        use_gres=False,
        gpus_per_node=4,
    )
    executor = MountedSharedSpoolExecutor(
        cfg,
        mount_map={remote_prefix: str(local_mount)},
        poll_interval_s=0.01,
        job_timeout_s=10.0,
    )
    local_spool = executor.mount_map.to_local(remote_spool)
    seen_probe_script: list[str] = []
    stop_ev = threading.Event()

    def _watcher() -> None:
        pdir = local_spool / "pending"
        ddir = local_spool / "done"
        ldir = local_spool / "logs"
        while not stop_ev.is_set():
            if pdir.is_dir():
                for sp in sorted(pdir.glob("preflight-*.sh")):
                    txt = sp.read_text(encoding="utf-8")
                    seen_probe_script.append(txt)
                    tok_m = re.search(r"token=([0-9a-f]+)", txt)
                    tok = tok_m.group(1) if tok_m else ""
                    jname = sp.stem
                    sp.unlink(missing_ok=True)
                    ldir.mkdir(parents=True, exist_ok=True)
                    ddir.mkdir(parents=True, exist_ok=True)
                    (ldir / f"{jname}.log").write_text(
                        "HOSTNAME=ctr-node-01\n"
                        "GPU_COUNT=4\n"
                        "MODEL_SHARDS_EXPECTED=44\n"
                        "MODEL_SHARDS_PRESENT=44\n"
                        "CONTAINER_IMAGE_PRESENT=1\n",
                        encoding="utf-8",
                    )
                    (ddir / f"{jname}.json").write_text(
                        json.dumps({"rc": 0, "token": tok, "reason": "exit"}), encoding="utf-8"
                    )
                    (ddir / f"{jname}.rc").write_text("0\n", encoding="utf-8")
            time.sleep(0.01)

    t = threading.Thread(target=_watcher, daemon=True)
    t.start()
    try:
        report = executor.preflight_node(gpus=4, stage_caches=False)
    finally:
        stop_ev.set()
        t.join(timeout=2.0)

    assert report.ok is True
    assert report.models_dir == "/mnt/checkpoint"
    assert report.model_shards_expected == 44
    assert report.model_shards_present == 44
    assert report.container_image_present is True
    assert seen_probe_script
    probe_txt = seen_probe_script[0]
    assert "wall=180" in probe_txt
    assert "/mnt/checkpoint/draft/model.safetensors" in probe_txt
    assert "/mnt/checkpoint/.gitattributes" in probe_txt
    assert "stat -L -c %s" in probe_txt
    assert host_models_dir not in probe_txt
    assert f"[ -s {host_sqsh}" not in probe_txt
    assert "CONTAINER_IMAGE_PRESENT=1" in probe_txt

    # Behaviorally verify the fallback find -L counter counts all 44 files (root + subdir + symlink)
    # while ignoring .git/ and .cache/.
    ckpt_dir = tmp_path / "ckpt_44"
    ckpt_dir.mkdir()
    for i in range(42):
        (ckpt_dir / f"w-{i:02d}.safetensors").write_text("x", encoding="utf-8")
    (ckpt_dir / "draft").mkdir()
    (ckpt_dir / "draft" / "model.safetensors").write_text("y", encoding="utf-8")
    ext_tok = tmp_path / "tokenizer.json"
    ext_tok.write_text("{}", encoding="utf-8")
    (ckpt_dir / "tokenizer.json").symlink_to(ext_tok)
    (ckpt_dir / ".git").mkdir()
    (ckpt_dir / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (ckpt_dir / ".cache").mkdir()
    (ckpt_dir / ".cache" / "tmp.lock").write_text("lock", encoding="utf-8")

    fallback_cfg = RemoteSpoolConfig(
        lease_job_id="1701000",
        remote_root=str(tmp_path / "rroot"),
        models_dir_remote=str(ckpt_dir),
    )
    fallback_exec = SlurmRemoteSpoolExecutor(
        fallback_cfg, command_runner=lambda _: CommandOutput(0)
    )
    fallback_script = fallback_exec._render_preflight_script((), 0)
    # Extract just the model counting lines and run in real bash!
    count_lines = [
        line
        for line in fallback_script.splitlines()
        if "find -L" in line or "MODEL_SHARDS_PRESENT=" in line
    ]
    run_cnt = subprocess.run(
        ["bash", "-c", "\n".join(["set -euo pipefail", *count_lines])],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_cnt.returncode == 0, run_cnt.stderr
    assert "MODEL_SHARDS_PRESENT=44" in run_cnt.stdout


def test_resolve_job_wall_s_long_agentx_session_cap_explicit_and_lease_budget() -> None:
    """Verify 3600s AgentX wall_s floor, removal of 2700s cap, session cap, and lease budget."""
    # 1. 2700s hard cap is gone: est_minutes=90 resolves to 5400s.
    assert _resolve_job_wall_s({"id": "t1", "est_minutes": 90}, None) == 5400
    assert _resolve_job_wall_s({"id": "t1", "resources": {"est_minutes": 160}}, None) == 9600

    # 2. 3600s AgentX floor: 1 point >= 6600s, 2 points >= 11400s (even if est_minutes=90 or absent).
    agentx_scenario = {"harness": "aiperf_agentx", "harness_config": {"duration_s": 3600}}
    assert (
        _resolve_job_wall_s(
            {"id": "a1", "est_minutes": 90}, None, scenario=agentx_scenario, num_points=1
        )
        == 6600
    )
    assert (
        _resolve_job_wall_s(
            {"id": "a2", "est_minutes": 90}, None, scenario=agentx_scenario, num_points=2
        )
        == 11400
    )
    assert (
        _resolve_job_wall_s({"id": "a3", "scenario": agentx_scenario}, None, num_points=1) == 6600
    )
    assert (
        _resolve_job_wall_s({"id": "a4", "scenario": agentx_scenario}, None, num_points=2) == 11400
    )

    # 3. Non-AgentX long benchmark (duration_s >= 600) also gets setup + per-point buffer floor.
    long_bench = {"harness": "trtllm_bench", "harness_config": {"duration_s": 600}}
    assert _resolve_job_wall_s({"id": "l1"}, None, scenario=long_bench, num_points=1) == 3600

    # 4. Unconfigured session cap defaults to 13500s (3.75h); configured session.time_limit - handover_lead respected.
    assert _resolve_job_wall_s({"id": "big", "est_minutes": 300}, None) == 13500
    assert (
        _resolve_job_wall_s(
            {"id": "big6h", "est_minutes": 300},
            None,
            session_time_limit_s="06:00:00",
            handover_lead_s="15m",
        )
        == 18000
    )
    assert (
        _resolve_job_wall_s(
            {"id": "big6h_cap", "est_minutes": 400},
            None,
            session_time_limit_s="06:00:00",
            handover_lead_s="15m",
        )
        == 20700
    )

    # 5. Explicit wall_s supported up to 21600s (6h).
    assert _resolve_job_wall_s({"id": "exp6h"}, 21600) == 21600
    assert _resolve_job_wall_s({"id": "exp_task", "resources": {"wall_s": 18000}}, None) == 18000

    # 6. lease_remaining_s never truncates 3600s AgentX down to 2700s; assess_wall_time_budget splits or warns.
    assert (
        _resolve_job_wall_s(
            {"id": "tight"},
            None,
            scenario=agentx_scenario,
            num_points=1,
            lease_remaining_s=3000,
        )
        == 6600
    )
    split_budget = assess_wall_time_budget(
        11400,
        7200,
        num_points=2,
        single_point_wall_s=6600,
    )
    assert split_budget["fits"] is False
    assert split_budget["should_split"] is True
    assert split_budget["recommended_points_per_job"] == 1
    assert split_budget["wall_s"] == 11400
    assert "splitting" in split_budget["warning"]

    warn_budget = assess_wall_time_budget(6600, 3000, num_points=1, single_point_wall_s=6600)
    assert warn_budget["fits"] is False
    assert warn_budget["should_split"] is False
    assert warn_budget["wall_s"] == 6600
    assert "preserving full wall_s=6600s" in warn_budget["warning"]


def test_remote_spool_default_job_timeout_14400_dynamic_wait_and_sweep_split(
    tmp_path: Path,
) -> None:
    """Verify 14400s default job_timeout_s, dynamic wait_timeout_s >= wall_s+900, and sweep splitting."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    local_mount = tmp_path / "mnt"
    local_mount.mkdir()
    remote_prefix = "/cluster/shared/acct"
    remote_root = f"{remote_prefix}/perf-opt-v2"
    remote_spool = f"{remote_root}/spools/bench"

    site_path = tmp_path / "site.yaml"
    site_path.write_text(
        yaml.safe_dump(
            {
                "trtllm_repo_path": str(repo),
                "device": {"arch": "sm_103", "gpu_name": "GPU-X", "gpus_per_node": 4},
                "environment": {
                    "kind": "slurm_lease_spool",
                    "storage_mode": "shared_fs",
                    "python": "/opt/venv/bin/python",
                    "container_image": f"{remote_root}/runtime.sqsh",
                    "mounts": [
                        f"{remote_prefix}/models:/mnt/checkpoint:ro",
                        f"{remote_root}/src:/workspace/TensorRT-LLM",
                    ],
                    "gpus_per_node": 4,
                    "sessions": [
                        {
                            "name": "bench-1n",
                            "spool": remote_spool,
                            "pool": "bench",
                            "exclusive": True,
                            "nodes": 1,
                            "gpus_per_node": 4,
                            "time_limit": "04:00:00",
                            "handover_lead": "15m",
                        }
                    ],
                    "lease": {
                        "provider": "slurm_broker",
                        "partition": "gpu-part",
                        "account": "perf-acct",
                        "storage_mode": "shared_fs",
                        "time_limit": "04:00:00",
                        "handover_lead": "15m",
                    },
                    "access": {
                        "helper_cmd": ["/opt/bin/slurm-broker"],
                        "mount_map": {remote_prefix: str(local_mount)},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "agentx_preset.yaml").write_text(
        "benchmark:\n  duration_s: 3600\n", encoding="utf-8"
    )
    task_path = tmp_path / "task.yaml"
    task_path.write_text(
        yaml.safe_dump(
            {
                "identity": {
                    "checkpoint_path": "/mnt/checkpoint",
                    "arch": "sm_103",
                    "trtllm_repo_path": str(repo),
                    "base_ref": "HEAD",
                },
                "scenario": {
                    "harness": "aiperf_agentx",
                    "harness_config": {"duration_s": 3600, "config_file": "./agentx_preset.yaml"},
                    "metric_policy": {
                        "x_axis": "interactivity_tok_s_user",
                        "y_axis": "throughput_tok_s_gpu",
                        "count_cached_tokens": True,
                    },
                },
                "search_space": {
                    "deployments": ["agg"],
                    "approaches": ["config"],
                    "seed_configs": [
                        {
                            "name": "agg_tp4_seed",
                            "role": "agg",
                            "max_batch_size": 20,
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    spec = load_and_validate_task_yaml(task_path, site_path=site_path)
    cfg = RemoteSpoolConfig.from_task_spec(spec, lease_job_id="889900")
    assert cfg.scenario_harness == "aiperf_agentx"
    assert cfg.scenario_duration_s == 3600
    assert cfg.session_time_limit_s == 14400
    assert cfg.session_handover_lead_s == 900
    parsed_seed = yaml.safe_load(cfg.base_serving_config_yaml)
    assert "name" not in parsed_seed
    assert "role" not in parsed_seed
    assert parsed_seed["max_batch_size"] == 20

    # Default job_timeout_s upgraded to 14400s on both executors.
    default_mounted = MountedSharedSpoolExecutor(cfg)
    default_slurm = SlurmRemoteSpoolExecutor(cfg, command_runner=lambda _: CommandOutput(0))
    assert default_mounted.job_timeout_s == DEFAULT_JOB_TIMEOUT_S == 14400.0
    assert default_slurm.job_timeout_s == DEFAULT_JOB_TIMEOUT_S == 14400.0

    # Spy on _wait_for_handle timeout_s and captured #spool wall= for 2-point 3600s sweep.
    executor = MountedSharedSpoolExecutor(cfg, poll_interval_s=0.01, job_timeout_s=3600.0)
    local_spool = executor.mount_map.to_local(remote_spool)
    runner_dir = tmp_path / "runner"
    runner_dir.mkdir()
    for name in ("launch_server.sh", "run_bench.sh", "run_profile.sh", "run_accuracy.sh"):
        p = runner_dir / name
        p.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
        p.chmod(0o755)

    recorded_wait_timeouts: list[float | None] = []
    orig_wait = executor._wait_for_handle

    def _spy_wait(
        task: Any, handle: RemoteJobHandle, *, timeout_s: float | None = None
    ) -> JobPollResult:
        recorded_wait_timeouts.append(timeout_s)
        return orig_wait(task, handle, timeout_s=timeout_s)

    executor._wait_for_handle = _spy_wait  # type: ignore[method-assign]

    captured_scripts: list[str] = []
    stop_ev = threading.Event()

    def _watcher() -> None:
        pdir = local_spool / "pending"
        ddir = local_spool / "done"
        ldir = local_spool / "logs"
        while not stop_ev.is_set():
            if pdir.is_dir():
                for sp in sorted(pdir.glob("*.sh")):
                    jname = sp.stem
                    txt = sp.read_text(encoding="utf-8")
                    captured_scripts.append(txt)
                    tok_m = re.search(r"token=([0-9a-f]+)", txt)
                    tok = tok_m.group(1) if tok_m else ""
                    sp.unlink(missing_ok=True)
                    m_out = re.search(r"mkdir -p '?([^\s']+)'?", txt)
                    assert m_out is not None
                    l_out = executor.mount_map.to_local(m_out.group(1))
                    l_out.mkdir(parents=True, exist_ok=True)
                    (l_out / "provenance.json").write_text(
                        json.dumps({"ok": True}), encoding="utf-8"
                    )
                    (l_out / "profile_export_aiperf.json").write_text(
                        '{"x_value": 120.0, "y_value": 50000.0}\n', encoding="utf-8"
                    )
                    ldir.mkdir(parents=True, exist_ok=True)
                    ddir.mkdir(parents=True, exist_ok=True)
                    (ldir / f"{jname}.log").write_text("ok\n", encoding="utf-8")
                    (ddir / f"{jname}.json").write_text(
                        json.dumps({"rc": 0, "token": tok, "reason": "exit"}), encoding="utf-8"
                    )
                    (ddir / f"{jname}.rc").write_text("0\n", encoding="utf-8")
            time.sleep(0.01)

    t = threading.Thread(target=_watcher, daemon=True)
    t.start()
    try:
        # 1. Full 2-point 3600s AgentX sweep -> wall=11400, dynamic wait timeout == 11400 + 900 == 12300.0!
        res2 = executor.run_sweep_plan(
            {"id": "agentx-2pt", "est_minutes": 90},
            sweep_points=[
                {"point_id": "c4", "concurrency": 4},
                {"point_id": "c16", "concurrency": 16},
            ],
            runner_dir=runner_dir,
            out_dir=tmp_path / "out_2pt",
        )
        assert res2["ok"] is True
        assert "wall=11400" in captured_scripts[-1]
        assert recorded_wait_timeouts[-1] == pytest.approx(12300.0)

        # 2. When watcher reports remaining_s=7200 (< 11400 for 2pts, >= 6600 for 1pt),
        #    run_sweep_plan smartly splits into 2 single-point batches each with wall=6600!
        captured_scripts.clear()
        recorded_wait_timeouts.clear()
        wdir = local_spool / "watchers"
        wdir.mkdir(parents=True, exist_ok=True)
        (wdir / "w0.json").write_text(
            json.dumps(
                {
                    "watcher": "w0",
                    "alive_epoch": time.time(),
                    "remaining_s": 7200.0,
                    "devices": [0, 1, 2, 3],
                    "free": [0, 1, 2, 3],
                }
            ),
            encoding="utf-8",
        )
        res_split = executor.run_sweep_plan(
            {"id": "agentx-split", "est_minutes": 180},
            sweep_points=[
                {"point_id": "c4", "concurrency": 4},
                {"point_id": "c16", "concurrency": 16},
            ],
            runner_dir=runner_dir,
            out_dir=tmp_path / "out_split",
        )
        assert res_split["ok"] is True
        assert res_split["artifacts"]["split_batches"] == "2"
        assert "splitting" in res_split["artifacts"]["wall_time_advisory"]
        assert len(captured_scripts) == 2
        assert all("wall=6600" in sc for sc in captured_scripts)
        assert all(wt == pytest.approx(7500.0) for wt in recorded_wait_timeouts)
        assert len(res_split["raw_result_paths"]) == 2

        # 3. When remaining_s=3000 (< 6600 even for 1 point), preserves wall=6600 (never 2700) + emits advisory!
        captured_scripts.clear()
        (wdir / "w0.json").write_text(
            json.dumps(
                {
                    "watcher": "w0",
                    "alive_epoch": time.time(),
                    "remaining_s": 3000.0,
                    "devices": [0, 1, 2, 3],
                    "free": [0, 1, 2, 3],
                }
            ),
            encoding="utf-8",
        )
        res_tight = executor.run_sweep_plan(
            {"id": "agentx-1pt-tight"},
            sweep_points=[{"point_id": "c4", "concurrency": 4}],
            runner_dir=runner_dir,
            out_dir=tmp_path / "out_tight",
        )
        assert res_tight["ok"] is True
        assert "wall=6600" in captured_scripts[-1]
        assert "preserving full wall_s=6600s" in res_tight["artifacts"]["wall_time_advisory"]
    finally:
        stop_ev.set()
        t.join(timeout=2.0)


def test_mount_path_mapper_avoids_double_mapping_local_mount_under_remote_home(
    tmp_path: Path,
) -> None:
    """Already-local mounted paths must not be re-mapped by an overlapping /home/<user> prefix."""
    local_home = tmp_path / "home" / "alice"
    local_scratch_mnt = local_home / "mnt" / "cluster-a" / "scratch"
    local_home_mnt = local_home / "mnt" / "cluster-a" / "home"
    spool_done = local_scratch_mnt / "perf-opt-v2" / "spools" / "main" / "done"
    spool_done.mkdir(parents=True)
    (spool_done / "job-1.rc").write_text("2\n", encoding="utf-8")

    mapper = MountPathMapper(
        (
            ("/scratch/projects/perf/users/alice", str(local_scratch_mnt)),
            (str(local_home), str(local_home_mnt)),
        )
    )
    local_spool = local_scratch_mnt / "perf-opt-v2" / "spools" / "main"
    # Already-local path stays unchanged instead of becoming .../mnt/cluster-a/home/mnt/cluster-a/scratch/...
    assert mapper.to_local(str(local_spool)) == local_spool
    # Genuine remote paths under both prefixes still translate cleanly.
    assert (
        mapper.to_local("/scratch/projects/perf/users/alice/perf-opt-v2/spools/main") == local_spool
    )
    assert mapper.to_local(str(local_home / "slurm-123.out")) == local_home_mnt / "slurm-123.out"

    cfg = RemoteSpoolConfig(
        lease_job_id="12345",
        remote_root="/scratch/projects/perf/users/alice/perf-opt-v2",
        storage_mode="shared_fs",
    )
    executor = MountedSharedSpoolExecutor(cfg, mount_map=mapper)
    res = executor.poll_job(None, "job-1", spool=str(local_spool))
    assert res.done is True
    assert res.rc == 2


def test_resolve_job_wall_bounds_adaptive_fit_successor_preserve_and_max_lease(
    tmp_path: Path,
) -> None:
    """Verify adaptive wall_s fitting at remaining_s=6660s, preservation at 4500s, and max_lease advisory."""
    # 1. remaining_s=6660s with preferred=6600s / min_safe=5100s / margin=180s -> adapts to 6480s!
    chosen, preferred, min_safe, advisory = _resolve_job_wall_bounds(
        {"id": "agentx-1pt"},
        duration_s=3600,
        num_points=1,
        remaining_s=6660,
        max_lease_wall_s=7200,
        handover_margin_s=180,
    )
    assert preferred == 6600
    assert min_safe == 5100
    assert chosen == 6480
    assert "6480" in advisory and "6600" in advisory

    # Exact lower and upper adaptation boundaries.
    chosen_lo, _, _, _ = _resolve_job_wall_bounds(
        {"id": "edge-lo"},
        duration_s=3600,
        num_points=1,
        remaining_s=5280,
        max_lease_wall_s=7200,
        handover_margin_s=180,
    )
    assert chosen_lo == 5100

    chosen_hi, _, _, advisory_hi = _resolve_job_wall_bounds(
        {"id": "edge-hi"},
        duration_s=3600,
        num_points=1,
        remaining_s=6780,
        max_lease_wall_s=7200,
        handover_margin_s=180,
    )
    assert chosen_hi == 6600
    assert advisory_hi == ""

    # 2. remaining_s=4500s (< 5100 + 180 = 5280) -> keeps preferred 6600s for successor lease.
    chosen_succ, pref_succ, safe_succ, adv_succ = _resolve_job_wall_bounds(
        {"id": "agentx-wait-succ"},
        duration_s=3600,
        num_points=1,
        remaining_s=4500,
        max_lease_wall_s=7200,
        handover_margin_s=180,
    )
    assert (chosen_succ, pref_succ, safe_succ) == (6600, 6600, 5100)
    assert "preserving full wall_s=6600s" in adv_succ
    assert "successor" in adv_succ

    # 3. 2 points on a 2h max_lease_wall_s=7200 -> min_safe(9600)+180 > 7200 advises QoS/split.
    chosen_2pt, pref_2pt, safe_2pt, adv_2pt = _resolve_job_wall_bounds(
        {"id": "agentx-2pt"},
        duration_s=3600,
        num_points=2,
        remaining_s=7000,
        max_lease_wall_s=7200,
        handover_margin_s=180,
    )
    assert (chosen_2pt, pref_2pt, safe_2pt) == (11400, 11400, 9600)
    assert "max_lease_wall_s" in adv_2pt
    assert "QoS" in adv_2pt or "split" in adv_2pt

    # 4. Short benchmark (duration_s < 600) uses max(300, int(preferred * 0.7)).
    chosen_short, pref_short, safe_short, _ = _resolve_job_wall_bounds(
        {"id": "short-1"},
        duration_s=120,
        num_points=1,
        remaining_s=1400,
        max_lease_wall_s=7200,
        handover_margin_s=180,
    )
    assert pref_short == 1500
    assert safe_short == 1050
    assert chosen_short == 1220

    # 5. MountedSharedSpoolExecutor.submit_sweep_plan honors live watcher remaining_s=6660 vs 4500
    #    and ignores stale watchers!
    local_mount = tmp_path / "mnt"
    local_mount.mkdir()
    remote_prefix = "/cluster/shared/acct"
    remote_root = f"{remote_prefix}/perf-opt-v2"
    remote_spool = f"{remote_root}/spools/bench"
    cfg = RemoteSpoolConfig(
        lease_job_id="770001",
        remote_root=remote_root,
        spool_dir=remote_spool,
        storage_mode="shared_fs",
        gpus_per_node=4,
        scenario_harness="aiperf_agentx",
        scenario_duration_s=3600,
        session_time_limit_s=7200,
        session_handover_lead_s=900,
    )
    executor = MountedSharedSpoolExecutor(
        cfg,
        mount_map={remote_prefix: str(local_mount)},
        poll_interval_s=0.01,
    )
    runner_dir = tmp_path / "runner"
    runner_dir.mkdir()
    for name in ("launch_server.sh", "run_bench.sh", "run_profile.sh", "run_accuracy.sh"):
        p = runner_dir / name
        p.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
        p.chmod(0o755)

    local_spool = executor.mount_map.to_local(remote_spool)
    wdir = local_spool / "watchers"
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / "w0.json").write_text(
        json.dumps(
            {
                "watcher": "w0",
                "alive_epoch": time.time(),
                "remaining_s": 6660.0,
                "devices": ["0", "1", "2", "3"],
                "free": ["0", "1", "2", "3"],
            }
        ),
        encoding="utf-8",
    )
    meta_fit = executor.submit_sweep_plan(
        {"id": "fit-6660"},
        sweep_points=[{"point_id": "c4", "concurrency": 4}],
        runner_dir=runner_dir,
        out_dir=tmp_path / "out_fit",
    )
    assert meta_fit["wall_s"] == 6480
    assert meta_fit["preferred_wall_s"] == 6600
    assert meta_fit["min_safe_wall_s"] == 5100
    pending_fit = (local_spool / "pending" / f"{meta_fit['job_id']}.sh").read_text(encoding="utf-8")
    assert "wall=6480" in pending_fit

    # remaining_s=4500 -> preserves wall=6600 for successor lease.
    (wdir / "w0.json").write_text(
        json.dumps(
            {
                "watcher": "w0",
                "alive_epoch": time.time(),
                "remaining_s": 4500.0,
                "devices": ["0", "1", "2", "3"],
                "free": ["0", "1", "2", "3"],
            }
        ),
        encoding="utf-8",
    )
    meta_succ = executor.submit_sweep_plan(
        {"id": "wait-4500"},
        sweep_points=[{"point_id": "c4", "concurrency": 4}],
        runner_dir=runner_dir,
        out_dir=tmp_path / "out_succ",
    )
    assert meta_succ["wall_s"] == 6600
    pending_succ = (local_spool / "pending" / f"{meta_succ['job_id']}.sh").read_text(
        encoding="utf-8"
    )
    assert "wall=6600" in pending_succ

    # Stale watcher with remaining_s=6660 must be ignored -> keeps preferred wall=6600.
    (wdir / "w0.json").write_text(
        json.dumps(
            {
                "watcher": "w0",
                "alive_epoch": time.time() - 600.0,
                "remaining_s": 6660.0,
                "devices": ["0", "1", "2", "3"],
                "free": ["0", "1", "2", "3"],
            }
        ),
        encoding="utf-8",
    )
    meta_stale = executor.submit_sweep_plan(
        {"id": "stale-watcher"},
        sweep_points=[{"point_id": "c4", "concurrency": 4}],
        runner_dir=runner_dir,
        out_dir=tmp_path / "out_stale",
    )
    assert meta_stale["wall_s"] == 6600


def test_nonblocking_submit_and_collect_four_methods_with_json_restart(tmp_path: Path) -> None:
    """Verify submit_* returns immediately with JSON meta and collect_* harvests cleanly across restarts."""
    local_mount = tmp_path / "mnt"
    local_mount.mkdir()
    remote_prefix = "/cluster/shared/acct"
    remote_root = f"{remote_prefix}/perf-opt-v2"
    remote_spool = f"{remote_root}/spools/bench"

    cfg = RemoteSpoolConfig(
        lease_job_id="770002",
        remote_root=remote_root,
        spool_dir=remote_spool,
        storage_mode="shared_fs",
        gpus_per_node=4,
    )
    executor = MountedSharedSpoolExecutor(
        cfg,
        mount_map={remote_prefix: str(local_mount)},
        poll_interval_s=0.01,
    )
    local_spool = executor.mount_map.to_local(remote_spool)
    runner_dir = tmp_path / "runner"
    runner_dir.mkdir()
    for name in ("launch_server.sh", "run_bench.sh", "run_profile.sh", "run_accuracy.sh"):
        p = runner_dir / name
        p.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
        p.chmod(0o755)
    overlay_path = tmp_path / "overlay.yaml"
    overlay_path.write_text("env:\n  TRTLLM_SAMPLE: '1'\n", encoding="utf-8")

    # Helper simulating compute-node watcher completion of a queued pending script.
    def _complete_pending_job(
        meta: dict[str, Any],
        *,
        rc: int = 0,
        result_files: dict[str, str],
        commit_sha: str = "",
    ) -> None:
        jid = meta["job_id"]
        pending_sh = local_spool / "pending" / f"{jid}.sh"
        assert pending_sh.is_file()
        txt = pending_sh.read_text(encoding="utf-8")
        tok_m = re.search(r"token=([0-9a-f]+)", txt)
        tok = tok_m.group(1) if tok_m else ""
        pending_sh.unlink()
        remote_out_local = executor.mount_map.to_local(meta["remote_out_dir"])
        remote_out_local.mkdir(parents=True, exist_ok=True)
        (remote_out_local / "provenance.json").write_text(
            json.dumps({"ok": True, "staged_commit_sha": commit_sha}),
            encoding="utf-8",
        )
        for rel, content in result_files.items():
            fp = remote_out_local / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")
        (local_spool / "logs").mkdir(parents=True, exist_ok=True)
        (local_spool / "done").mkdir(parents=True, exist_ok=True)
        (local_spool / "logs" / f"{jid}.log").write_text("completed\n", encoding="utf-8")
        (local_spool / "done" / f"{jid}.json").write_text(
            json.dumps({"rc": rc, "token": tok, "reason": "exit"}),
            encoding="utf-8",
        )
        (local_spool / "done" / f"{jid}.rc").write_text(f"{rc}\n", encoding="utf-8")

    # 1. submit_sweep_plan returns immediately (no watcher running!) with JSON-serializable meta.
    sweep_meta = executor.submit_sweep_plan(
        {"id": "async-sweep"},
        sweep_points=[{"point_id": "c4", "concurrency": 4}],
        runner_dir=runner_dir,
        out_dir=tmp_path / "sweep_out",
    )
    assert sweep_meta["phase"] == "sweep_plan"
    assert sweep_meta["spool"] == remote_spool
    assert sweep_meta["out_dir"] == str(tmp_path / "sweep_out")
    assert isinstance(sweep_meta["wall_s"], int)
    assert (local_spool / "pending" / f"{sweep_meta['job_id']}.sh").is_file()
    reloaded_sweep_meta = json.loads(json.dumps(sweep_meta))
    assert reloaded_sweep_meta == sweep_meta

    _complete_pending_job(
        sweep_meta,
        rc=0,
        result_files={"points/c4/bench_result.json": '{"x": 100.0, "y": 40000.0}\n'},
    )
    # Collect from a brand-new executor instance (simulating orchestrator restart).
    fresh_executor = MountedSharedSpoolExecutor(
        cfg,
        mount_map={remote_prefix: str(local_mount)},
        poll_interval_s=0.01,
    )
    sweep_res = fresh_executor.collect_sweep_plan(reloaded_sweep_meta, rc=0)
    assert sweep_res["ok"] is True
    assert sweep_res["rc"] == 0
    assert sweep_res["provenance_ok"] is True
    assert any(p.endswith("bench_result.json") for p in sweep_res["raw_result_paths"])
    assert sweep_res["artifacts"]["job_id"] == sweep_meta["job_id"]

    # 2. submit_bench_candidate + collect_bench_candidate with rc=None (auto-polls spool).
    bench_meta = executor.submit_bench_candidate(
        {"id": "async-bench"},
        commit_sha="abc1234567",
        runner_dir=runner_dir,
        overlay_path=overlay_path,
        out_dir=tmp_path / "bench_out",
        run_l1_logits=True,
    )
    assert bench_meta["phase"] == "bench_candidate"
    reloaded_bench_meta = json.loads(json.dumps(bench_meta))
    _complete_pending_job(
        bench_meta,
        rc=0,
        commit_sha="abc1234567",
        result_files={
            "bench/bench_result.json": '{"x": 115.0, "y": 45000.0}\n',
            "l1/l1_logits_check.json": '{"kl_max": 0.01}\n',
        },
    )
    bench_res = fresh_executor.collect_bench_candidate(reloaded_bench_meta)
    assert bench_res["ok"] is True
    assert bench_res["rc"] == 0
    assert bench_res["provenance_ok"] is True
    assert bench_res["logits_result_path"] is not None
    assert bench_res["logits_result_path"].endswith("l1_logits_check.json")

    # 3. submit_profile_capture + collect_profile_capture (also check nonzero rc propagation).
    prof_meta = executor.submit_profile_capture(
        {"id": "async-prof"},
        runner_dir=runner_dir,
        out_dir=tmp_path / "prof_out",
        extra_env={"NSYS_CAPTURE": "1"},
    )
    assert prof_meta["phase"] == "profile_capture"
    _complete_pending_job(
        prof_meta,
        rc=1,
        result_files={"profile/profile_export.nsys-rep": "trace-bytes"},
    )
    prof_res = fresh_executor.collect_profile_capture(json.loads(json.dumps(prof_meta)), rc=1)
    assert prof_res["ok"] is False
    assert prof_res["rc"] == 1
    assert any(p.endswith(".nsys-rep") for p in prof_res["raw_result_paths"])

    # 4. submit_milestone_reconcile + collect_milestone_reconcile.
    ms_meta = executor.submit_milestone_reconcile(
        {"id": "async-ms"},
        commit_sha="def7890123",
        runner_dir=runner_dir,
        out_dir=tmp_path / "ms_out",
    )
    assert ms_meta["phase"] == "milestone_reconcile"
    _complete_pending_job(
        ms_meta,
        rc=0,
        commit_sha="def7890123",
        result_files={"l2/l2_accuracy_results.json": '{"gsm8k": 92.5}\n'},
    )
    ms_res = fresh_executor.collect_milestone_reconcile(json.loads(json.dumps(ms_meta)), rc=0)
    assert ms_res["ok"] is True
    assert ms_res["provenance_ok"] is True
    assert any(p.endswith("l2_accuracy_results.json") for p in ms_res["raw_result_paths"])

    # 5. SlurmRemoteSpoolExecutor also supports non-blocking submit_sweep_plan + collect_sweep_plan.
    slurm_calls: list[tuple[str, ...]] = []
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
        for fname, body in (
            ("provenance.json", b'{"ok": true}\n'),
            ("points/c4/bench_result.json", b'{"x": 99.0, "y": 42000.0}\n'),
        ):
            info = tarfile.TarInfo(name=fname)
            info.size = len(body)
            tf.addfile(info, io.BytesIO(body))
    tar_b64 = base64.b64encode(tar_buf.getvalue()).decode("ascii")

    def _slurm_runner(argv: Sequence[str], *, timeout_s: int | None = None) -> CommandOutput:
        del timeout_s
        cmd = tuple(argv)
        slurm_calls.append(cmd)
        script = cmd[-1] if cmd else ""
        if "DISPATCH=PENDING" in script:
            return CommandOutput(0, stdout="DISPATCH=PENDING\n")
        if "tar -C" in script and "base64" in script:
            return CommandOutput(0, stdout=tar_b64 + "\n")
        return CommandOutput(0, stdout="ok\n")

    slurm_exec = SlurmRemoteSpoolExecutor(cfg, command_runner=_slurm_runner)
    slurm_meta = slurm_exec.submit_sweep_plan(
        {"id": "slurm-async"},
        sweep_points=[{"point_id": "c4", "concurrency": 4}],
        runner_dir=runner_dir,
        out_dir=tmp_path / "slurm_sweep_out",
    )
    assert slurm_meta["phase"] == "sweep_plan"
    assert slurm_meta["job_id"].startswith("sweep-slurm-async-")
    # Non-blocking submit must NOT poll or wait.
    assert all("STATE=DONE" not in c[-1] for c in slurm_calls)
    slurm_res = slurm_exec.collect_sweep_plan(json.loads(json.dumps(slurm_meta)), rc=0)
    assert slurm_res["ok"] is True
    assert slurm_res["provenance_ok"] is True
    assert any(p.endswith("bench_result.json") for p in slurm_res["raw_result_paths"])


def test_reconcile_orphaned_pending_jobs_moves_orphans_and_preserves_active(
    tmp_path: Path,
) -> None:
    """Orphaned pending/*.sh scripts move atomically to cancel/ without touching active waiting_jobs."""
    local_mount = tmp_path / "mnt"
    remote_prefix = "/cluster/shared/acct"
    remote_root = f"{remote_prefix}/perf-opt-v2"
    remote_spool = f"{remote_root}/spools/bench"
    local_spool = local_mount / "perf-opt-v2" / "spools" / "bench"
    pending_dir = local_spool / "pending"
    pending_dir.mkdir(parents=True)

    (pending_dir / "sweep-active-1.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=6480\necho active\n", encoding="utf-8"
    )
    (pending_dir / "bench-orphan-a.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=6600\necho orphan-a\n", encoding="utf-8"
    )
    (pending_dir / "profile-orphan-b.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=1500\necho orphan-b\n", encoding="utf-8"
    )

    cleaned = reconcile_orphaned_pending_jobs(local_spool, active_job_ids={"sweep-active-1"})
    assert cleaned == ["bench-orphan-a", "profile-orphan-b"]

    # Active waiting_job script MUST remain untouched in pending/.
    assert (pending_dir / "sweep-active-1.sh").is_file()
    assert not (pending_dir / "bench-orphan-a.sh").exists()
    assert not (pending_dir / "profile-orphan-b.sh").exists()

    # Orphaned scripts moved atomically to cancel/ with audit reason files.
    cancel_dir = local_spool / "cancel"
    assert (cancel_dir / "bench-orphan-a.sh").is_file()
    assert (cancel_dir / "profile-orphan-b.sh").is_file()
    reason_a = json.loads((cancel_dir / "bench-orphan-a.reason.json").read_text(encoding="utf-8"))
    assert reason_a["job_id"] == "bench-orphan-a"
    assert "orphan" in reason_a["reason"]

    # Idempotent second pass cleans nothing.
    assert reconcile_orphaned_pending_jobs(local_spool, active_job_ids={"sweep-active-1"}) == []

    # MountedSharedSpoolExecutor.reconcile_orphaned_pending delegates cleanly via mount_map.
    (pending_dir / "stale-via-exec.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=1500\necho stale\n", encoding="utf-8"
    )
    cfg = RemoteSpoolConfig(
        lease_job_id="770003",
        remote_root=remote_root,
        spool_dir=remote_spool,
        storage_mode="shared_fs",
    )
    executor = MountedSharedSpoolExecutor(cfg, mount_map={remote_prefix: str(local_mount)})
    assert executor.reconcile_orphaned_pending(["sweep-active-1"]) == ["stale-via-exec"]
    assert (pending_dir / "sweep-active-1.sh").is_file()
    assert (cancel_dir / "stale-via-exec.sh").is_file()

    # Missing spool dir returns empty list without raising.
    assert reconcile_orphaned_pending_jobs(tmp_path / "does-not-exist", []) == []


def test_inspect_fetched_outputs_strictly_filters_and_prioritizes_summary_json(
    tmp_path: Path,
) -> None:
    """P0-2: raw_results strictly excludes jsonl/csv/txt/timeslices/bench_meta and prioritizes summary JSON."""
    cfg = RemoteSpoolConfig(
        lease_job_id="770010",
        remote_root="/cluster/shared/acct/perf-opt-v2",
        spool_dir="/cluster/shared/acct/perf-opt-v2/spools/bench",
        storage_mode="shared_fs",
    )
    executor = MountedSharedSpoolExecutor(cfg)

    out_dir = tmp_path / "agentx_out"
    bench_dir = out_dir / "bench"
    bench_dir.mkdir(parents=True)
    (out_dir / "provenance.json").write_text(
        json.dumps({"ok": True, "staged_commit_sha": "abcdef1234567890"}),
        encoding="utf-8",
    )
    excluded_files = {
        "profile_export.jsonl": '{"req": 1}\n{"req": 2}\n',
        "profile_export_aiperf.csv": "metric,value\ntok_s,100\n",
        "profile_export_aiperf_timeslices.json": '{"timeslices": []}\n',
        "profile_export_TIMESLICE_0.json": '{"timeslice": 0}\n',
        "profile_export_console.txt": "summary text\n",
        "bench_meta.json": '{"concurrency": 4}\n',
    }
    for fname, body in excluded_files.items():
        (bench_dir / fname).write_text(body, encoding="utf-8")
    summary_json = bench_dir / "profile_export_aiperf.json"
    summary_json.write_text('{"output_token_throughput": {"avg": 1234.5}}\n', encoding="utf-8")

    prov_ok, raw_results, logits_path, artifacts = executor._inspect_fetched_outputs(
        out_dir,
        expected_commit="abcdef1234567890",
    )
    assert prov_ok is True
    assert logits_path is None
    assert raw_results == [str(summary_json)]
    for fname in excluded_files:
        assert f"bench/{fname}" in artifacts
    assert "bench/profile_export_aiperf.json" in artifacts

    # Verify ordering when multiple valid summary & profiler artifacts coexist.
    (out_dir / "profile").mkdir(parents=True)
    (out_dir / "l2").mkdir(parents=True)
    bench_json = bench_dir / "bench_result.json"
    bench_json.write_text('{"output_throughput": 900.0}\n', encoding="utf-8")
    extra_prof_json = bench_dir / "profile_export_custom.json"
    extra_prof_json.write_text('{"custom": 1}\n', encoding="utf-8")
    l2_json = out_dir / "l2" / "l2_accuracy_results.json"
    l2_json.write_text('{"gsm8k": 92.5}\n', encoding="utf-8")
    nsys_rep = out_dir / "profile" / "a_trace.nsys-rep"
    nsys_rep.write_bytes(b"NSYS")
    sqlite_rep = out_dir / "profile" / "b_trace.sqlite"
    sqlite_rep.write_bytes(b"SQLITE")
    ncu_rep = out_dir / "profile" / "c_kernel.ncu-rep"
    ncu_rep.write_bytes(b"NCU")

    _, ordered_raw, _, _ = executor._inspect_fetched_outputs(out_dir)
    assert ordered_raw == [
        str(summary_json),
        str(bench_json),
        str(extra_prof_json),
        str(l2_json),
        str(nsys_rep),
        str(sqlite_rep),
        str(ncu_rep),
    ]


def test_mounted_stage_source_commit_links_compiled_artifacts_and_submit_bench_candidate(
    tmp_path: Path,
) -> None:
    """P0-1 & P0-3: stage_source_commit links C++ artifacts and submit_bench_candidate stages + passes --concurrency."""
    local_mount = tmp_path / "mnt"
    remote_prefix = "/cluster/shared/acct"
    remote_root = f"{remote_prefix}/perf-opt-v2"
    remote_spool = f"{remote_root}/spools/bench"
    remote_base_src = f"{remote_prefix}/TensorRT-LLM"
    remote_stage = f"{remote_root}/stage"

    # Build a fake compiled baseline tree on the mounted shared FS.
    local_base_src = local_mount / "TensorRT-LLM"
    (local_base_src / "tensorrt_llm" / "libs").mkdir(parents=True)
    (local_base_src / "tensorrt_llm" / "__init__.py").write_text(
        'SOURCE_TAG = "baseline"\n', encoding="utf-8"
    )
    (local_base_src / "tensorrt_llm" / "libs" / "libtensorrt_llm.so").write_bytes(b"ELF-LIB")
    (local_base_src / "tensorrt_llm" / "bindings.cpython-312-x86_64-linux-gnu.so").write_bytes(
        b"ELF-BIND"
    )
    (
        local_base_src / "tensorrt_llm" / "deep_gemm_cpp_tllm.cpython-312-x86_64-linux-gnu.so"
    ).write_bytes(b"ELF-DG")
    (local_base_src / "tensorrt_llm" / "bindings").mkdir(parents=True)
    (local_base_src / "tensorrt_llm" / "bindings" / "internal.so").write_bytes(b"ELF-INT")
    (local_base_src / "tensorrt_llm" / "bindings" / "executor.pyi").write_text(
        "class Executor: ...\n", encoding="utf-8"
    )
    (local_base_src / "tensorrt_llm" / "flash_mla").mkdir(parents=True)
    (local_base_src / "tensorrt_llm" / "flash_mla" / "__init__.py").write_text(
        "FLASH_MLA_READY = True\n", encoding="utf-8"
    )
    (local_base_src / "tensorrt_llm" / "flash_mla" / "flash_mla_cuda.so").write_bytes(b"ELF-FMLA")
    (local_base_src / "tensorrt_llm" / "deep_gemm").mkdir(parents=True)
    (local_base_src / "tensorrt_llm" / "deep_gemm" / "deep_gemm_ext.so").write_bytes(b"ELF-DGEXT")
    (local_base_src / "tensorrt_llm" / "deep_ep").mkdir(parents=True)
    (local_base_src / "tensorrt_llm" / "deep_ep" / "deep_ep_ext.so").write_bytes(b"ELF-DEPEXT")
    (local_base_src / "tensorrt_llm" / "include").mkdir(parents=True)
    (local_base_src / "tensorrt_llm" / "include" / "trtllm.h").write_text(
        "// hdr\n", encoding="utf-8"
    )
    (local_base_src / "3rdparty" / "fmha_sm100").mkdir(parents=True)
    (local_base_src / "3rdparty" / "fmha_sm100" / "kernel.cubin").write_bytes(b"CUBIN")
    (local_base_src / "cpp" / "build").mkdir(parents=True)
    (local_base_src / "cpp" / "build" / "CMakeCache.txt").write_text("OK=1\n", encoding="utf-8")

    # Create a candidate git worktree with Python edits (including inside tensorrt_llm/flash_mla/).
    cand_repo = tmp_path / "cand_worktree"
    _init_git_repo(cand_repo)
    (cand_repo / "tensorrt_llm" / "__init__.py").write_text(
        'SOURCE_TAG = "candidate_v1"\n', encoding="utf-8"
    )
    (cand_repo / "tensorrt_llm" / "flash_mla").mkdir(parents=True, exist_ok=True)
    (cand_repo / "tensorrt_llm" / "flash_mla" / "candidate_py.py").write_text(
        "CANDIDATE_PATCH = True\n", encoding="utf-8"
    )
    subprocess.run(["git", "-C", str(cand_repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(cand_repo), "commit", "-q", "-m", "cand1"], check=True)
    cand_sha_1 = subprocess.run(
        ["git", "-C", str(cand_repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    (cand_repo / "tensorrt_llm" / "__init__.py").write_text(
        'SOURCE_TAG = "candidate_v2"\n', encoding="utf-8"
    )
    subprocess.run(["git", "-C", str(cand_repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(cand_repo), "commit", "-q", "-m", "cand2"], check=True)
    cand_sha_2 = subprocess.run(
        ["git", "-C", str(cand_repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    # 1. Container mount mapping: baseline -> /workspace/TensorRT-LLM, stage -> /mnt/stage.
    cfg = RemoteSpoolConfig(
        lease_job_id="770011",
        remote_root=remote_root,
        spool_dir=remote_spool,
        storage_mode="shared_fs",
        mounts=(
            f"{remote_base_src}:/workspace/TensorRT-LLM",
            f"{remote_stage}:/mnt/stage",
            f"{remote_spool}:{remote_spool}",
            f"{remote_root}/runs:{remote_root}/runs",
        ),
        env={
            **default_remote_env(remote_root),
            "PYTHONPATH": "/workspace/TensorRT-LLM",
        },
        active_src_remote_dir=remote_base_src,
        mount_map={remote_prefix: str(local_mount)},
    )
    executor = MountedSharedSpoolExecutor(cfg)

    staged_1 = executor.stage_source_commit(cand_repo, cand_sha_1)
    assert staged_1 == f"{remote_stage}/{cand_sha_1[:12]}"
    # Staging a candidate must NOT clobber baseline active_src_remote_dir.
    assert executor.active_src_remote_dir == remote_base_src

    local_staged_1 = executor._to_local(staged_1)
    assert (local_staged_1 / ".staged_commit_sha").read_text(encoding="utf-8").strip() == cand_sha_1
    assert 'SOURCE_TAG = "candidate_v1"' in (
        local_staged_1 / "tensorrt_llm" / "__init__.py"
    ).read_text(encoding="utf-8")

    # Symlinks point to container baseline paths (/workspace/TensorRT-LLM/...).
    assert os.readlink(local_staged_1 / "tensorrt_llm" / "libs") == (
        "/workspace/TensorRT-LLM/tensorrt_llm/libs"
    )
    assert (
        os.readlink(local_staged_1 / "tensorrt_llm" / "bindings.cpython-312-x86_64-linux-gnu.so")
        == "/workspace/TensorRT-LLM/tensorrt_llm/bindings.cpython-312-x86_64-linux-gnu.so"
    )
    assert (
        os.readlink(
            local_staged_1 / "tensorrt_llm" / "deep_gemm_cpp_tllm.cpython-312-x86_64-linux-gnu.so"
        )
        == "/workspace/TensorRT-LLM/tensorrt_llm/deep_gemm_cpp_tllm.cpython-312-x86_64-linux-gnu.so"
    )
    assert os.readlink(local_staged_1 / "tensorrt_llm" / "bindings") == (
        "/workspace/TensorRT-LLM/tensorrt_llm/bindings"
    )
    assert os.readlink(local_staged_1 / "tensorrt_llm" / "deep_gemm") == (
        "/workspace/TensorRT-LLM/tensorrt_llm/deep_gemm"
    )
    assert os.readlink(local_staged_1 / "tensorrt_llm" / "deep_ep") == (
        "/workspace/TensorRT-LLM/tensorrt_llm/deep_ep"
    )
    assert os.readlink(local_staged_1 / "tensorrt_llm" / "include") == (
        "/workspace/TensorRT-LLM/tensorrt_llm/include"
    )
    assert os.readlink(local_staged_1 / "3rdparty" / "fmha_sm100") == (
        "/workspace/TensorRT-LLM/3rdparty/fmha_sm100"
    )
    assert os.readlink(local_staged_1 / "cpp" / "build") == "/workspace/TensorRT-LLM/cpp/build"
    # Existing flash_mla dir preserves candidate Python file and links missing compiled artifacts.
    assert not (local_staged_1 / "tensorrt_llm" / "flash_mla").is_symlink()
    assert not (local_staged_1 / "tensorrt_llm" / "flash_mla" / "candidate_py.py").is_symlink()
    assert os.readlink(local_staged_1 / "tensorrt_llm" / "flash_mla" / "__init__.py") == (
        "/workspace/TensorRT-LLM/tensorrt_llm/flash_mla/__init__.py"
    )
    assert os.readlink(local_staged_1 / "tensorrt_llm" / "flash_mla" / "flash_mla_cuda.so") == (
        "/workspace/TensorRT-LLM/tensorrt_llm/flash_mla/flash_mla_cuda.so"
    )

    # 2. submit_bench_candidate auto-stages candidate 2, sets PYTHONPATH/workdir/provenance, and passes --concurrency 4.
    runner_dir = tmp_path / "runner"
    runner_dir.mkdir()
    for name in ("launch_server.sh", "run_bench.sh", "run_accuracy.sh", "run_profile.sh"):
        p = runner_dir / name
        p.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        p.chmod(0o755)

    meta = executor.submit_bench_candidate(
        {"id": "cand-v2"},
        commit_sha=cand_sha_2,
        runner_dir=runner_dir,
        out_dir=tmp_path / "bench_out_v2",
        repo_path=cand_repo,
        concurrency=4,
        point_id="agg_tp4_c4",
        topology="tp4",
        regime="steady",
    )
    expected_container_staged_2 = f"/mnt/stage/{cand_sha_2[:12]}"
    assert meta["workdir"] == expected_container_staged_2
    assert meta["src_remote_dir"] == f"{remote_stage}/{cand_sha_2[:12]}"
    assert meta["concurrency"] == 4
    assert meta["point_id"] == "agg_tp4_c4"
    assert meta["topology"] == "tp4"
    assert meta["regime"] == "steady"

    local_staged_2 = executor._to_local(meta["src_remote_dir"])
    assert (local_staged_2 / ".staged_commit_sha").read_text(encoding="utf-8").strip() == cand_sha_2
    assert os.readlink(local_staged_2 / "tensorrt_llm" / "libs") == (
        "/workspace/TensorRT-LLM/tensorrt_llm/libs"
    )

    pending_script = (
        executor._to_local(remote_spool) / "pending" / f"{meta['job_id']}.sh"
    ).read_text(encoding="utf-8")
    _check_shell_syntax(pending_script, tmp_path, "bench_cand_v2.sh")
    assert f"tree={expected_container_staged_2}" in pending_script
    assert f"cd {expected_container_staged_2} || exit 1" in pending_script
    assert (
        f"export PYTHONPATH={expected_container_staged_2}:/workspace/TensorRT-LLM"
        '"${PYTHONPATH:+:$PYTHONPATH}"'
    ) in pending_script
    assert f"{expected_container_staged_2} {cand_sha_2}" in pending_script
    assert "--concurrency 4" in pending_script

    # Complete remote outputs with noisy AgentX siblings and verify collect propagates point metadata.
    local_remote_out = executor._to_local(meta["remote_out_dir"])
    (local_remote_out / "bench").mkdir(parents=True, exist_ok=True)
    (local_remote_out / "provenance.json").write_text(
        json.dumps({"ok": True, "staged_commit_sha": cand_sha_2}),
        encoding="utf-8",
    )
    (local_remote_out / "bench" / "profile_export.jsonl").write_text("{}\n{}\n", encoding="utf-8")
    (local_remote_out / "bench" / "profile_export_aiperf.json").write_text(
        '{"output_token_throughput": {"avg": 2000.0}}\n', encoding="utf-8"
    )
    collected = executor.collect_bench_candidate(meta, rc=0)
    assert collected["ok"] is True
    assert collected["provenance_ok"] is True
    assert collected["concurrency"] == 4
    assert collected["point_id"] == "agg_tp4_c4"
    assert collected["topology"] == "tp4"
    assert collected["regime"] == "steady"
    assert len(collected["raw_result_paths"]) == 1
    assert collected["raw_result_paths"][0].endswith("profile_export_aiperf.json")

    # 3. When mounts do not cover <remote_root>/stage, staging falls back to <default_spool_dir>/_stage.
    cfg_spool_stage = RemoteSpoolConfig(
        lease_job_id="770012",
        remote_root=remote_root,
        spool_dir=remote_spool,
        storage_mode="shared_fs",
        mounts=(
            f"{remote_base_src}:/workspace/TensorRT-LLM",
            f"{remote_spool}:/mnt/spool",
        ),
        active_src_remote_dir=remote_base_src,
        mount_map={remote_prefix: str(local_mount)},
    )
    exec_spool_stage = MountedSharedSpoolExecutor(cfg_spool_stage)
    staged_in_spool = exec_spool_stage.stage_source_commit(cand_repo, cand_sha_1)
    assert staged_in_spool == f"{remote_spool}/_stage/{cand_sha_1[:12]}"
    assert (
        exec_spool_stage._resolve_container_repo_workdir(staged_in_spool)
        == f"/mnt/spool/_stage/{cand_sha_1[:12]}"
    )

    # 4. Without container mount remapping, symlinks fall back to host absolute paths and
    #    real Python provenance + tensorrt_llm import succeeds with ok=True and live .so access.
    host_root = tmp_path / "host_direct"
    host_base_src = host_root / "baseline_trtllm"
    (host_base_src / "tensorrt_llm" / "libs").mkdir(parents=True)
    (host_base_src / "tensorrt_llm" / "__init__.py").write_text(
        'SOURCE_TAG = "host_baseline"\n', encoding="utf-8"
    )
    (host_base_src / "tensorrt_llm" / "libs" / "libtensorrt_llm.so").write_bytes(b"ELF-HOST")

    cfg_host = RemoteSpoolConfig(
        lease_job_id="770013",
        remote_root=str(host_root / "work"),
        spool_dir=str(host_root / "work" / "spools"),
        storage_mode="shared_fs",
        python=sys.executable,
        active_src_remote_dir=str(host_base_src),
    )
    exec_host = MountedSharedSpoolExecutor(cfg_host)
    staged_host = exec_host.stage_source_commit(cand_repo, cand_sha_2)
    assert os.readlink(Path(staged_host) / "tensorrt_llm" / "libs") == str(
        host_base_src / "tensorrt_llm" / "libs"
    )

    probe_out = tmp_path / "real_probe_out"
    probe_cmd = exec_host._provenance_probe_command(
        str(probe_out),
        commit_sha=cand_sha_2,
        repo_dir=staged_host,
    )
    env_exports = "\n".join(
        _render_env_exports_with_pythonpath(
            {"PYTHONPATH": str(host_base_src)},
            prepend_pythonpath=staged_host,
        )
    )
    verify_py = (
        "import os, pathlib, tensorrt_llm; "
        "assert tensorrt_llm.SOURCE_TAG == 'candidate_v2'; "
        f"assert os.path.realpath(tensorrt_llm.__file__).startswith(os.path.realpath({staged_host!r})); "
        "so = pathlib.Path(tensorrt_llm.__file__).parent / 'libs' / 'libtensorrt_llm.so'; "
        "assert so.read_bytes() == b'ELF-HOST'"
    )
    run_proc = subprocess.run(
        [
            "bash",
            "-c",
            f"set -euo pipefail\n{env_exports}\n{probe_cmd}\n"
            f"{shlex.quote(sys.executable)} -c {shlex.quote(verify_py)}",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_proc.returncode == 0, f"stderr:\n{run_proc.stderr}\nstdout:\n{run_proc.stdout}"
    prov_payload = json.loads((probe_out / "provenance.json").read_text(encoding="utf-8"))
    assert prov_payload["ok"] is True
    assert prov_payload["staged_commit_sha"] == cand_sha_2
    assert prov_payload["origin"].startswith(os.path.realpath(staged_host))


def test_infer_required_gpus_agg_and_disagg() -> None:
    """Verify accurate GPU inference across Agg TP4/DEP4/TP8/DEP8/TP16 and Disagg xPyD."""
    # Agg from base_config_yaml (TP * PP)
    assert (
        _infer_required_gpus(
            {}, base_config_yaml="tensor_parallel_size: 8\npipeline_parallel_size: 1\n"
        )
        == 8
    )
    assert _infer_required_gpus({}, base_config_yaml="tensor_parallel_size: 16\n") == 16
    assert (
        _infer_required_gpus(
            {},
            base_config_yaml=(
                "tensor_parallel_size: 8\nmoe_expert_parallel_size: 8\nenable_attention_dp: true\n"
            ),
        )
        == 8
    )
    assert (
        _infer_required_gpus(
            {}, base_config_yaml="tensor_parallel_size: 4\npipeline_parallel_size: 2\n"
        )
        == 8
    )
    assert _infer_required_gpus({}, base_config_yaml="tensor_parallel_size: 4\n") == 4

    # Agg from sweep_points[0] seed_config and task.resources.gpus
    assert (
        _infer_required_gpus(
            {},
            sweep_points=[{"point_id": "p0", "seed_config": {"tensor_parallel_size": 16}}],
        )
        == 16
    )
    assert _infer_required_gpus({"resources": {"gpus": 8}}) == 8
    assert _infer_required_gpus({}, default_gpus=4) == 4

    # Disagg from nodes*gpn, instances*gpus, list of nodes, and nested configs
    assert (
        _infer_required_gpus(
            {},
            disagg_spec={"ctx_instances": 2, "ctx_nodes": 1, "gen_instances": 1, "gen_nodes": 2},
            default_gpus=4,
        )
        == 16
    )
    assert (
        _infer_required_gpus(
            {},
            disagg_spec={"ctx_instances": 1, "ctx_gpus": 4, "gen_instances": 1, "gen_gpus": 8},
            default_gpus=4,
        )
        == 12
    )
    assert (
        _infer_required_gpus(
            {},
            disagg_spec={"ctx_nodes": [1, 1, 1, 1], "gen_nodes": [2, 2]},
            default_gpus=4,
        )
        == 32
    )
    assert (
        _infer_required_gpus(
            {},
            disagg_spec={
                "ctx_instances": 2,
                "ctx_config": {"tensor_parallel_size": 4, "enable_attention_dp": True},
                "gen_instances": 1,
                "gen_config": {"tensor_parallel_size": 8, "enable_attention_dp": True},
            },
            default_gpus=4,
        )
        == 16
    )
    assert (
        _infer_required_gpus(
            {},
            disagg_spec={
                "num_ctx_instances": 3,
                "ctx_seed_config": {"tensor_parallel_size": 4},
                "gen_replicas": 1,
                "gen_world_size": 8,
            },
            default_gpus=4,
        )
        == 20
    )


def _make_mounted_multistep_setup(
    tmp_path: Path,
    *,
    tag: str,
    broker_backend: BrokerLeaseBackend | None = None,
    slurm_runner: Any = None,
    extra_env: dict[str, str] | None = None,
) -> tuple[MountedSharedSpoolExecutor, Path, Path, Path]:
    local_root = tmp_path / f"mnt-{tag}"
    remote_root = f"/shared/{tag}/perf-opt-v2"
    remote_spool = f"{remote_root}/spools/main"
    local_spool = local_root / "spools" / "main"
    for sub in ("pending", "running", "done", "logs", "cancel", "watchers"):
        (local_spool / sub).mkdir(parents=True, exist_ok=True)
    (local_root / "runs").mkdir(parents=True, exist_ok=True)

    runner_dir = tmp_path / f"runner-{tag}"
    runner_dir.mkdir(parents=True, exist_ok=True)
    for name in ("launch_server.sh", "run_bench.sh", "run_accuracy.sh", "run_profile.sh"):
        p = runner_dir / name
        p.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        p.chmod(0o755)

    env = default_remote_env(remote_root)
    if extra_env:
        env.update(extra_env)
    cfg = RemoteSpoolConfig(
        lease_job_id="880001",
        remote_root=remote_root,
        spool_dir=remote_spool,
        container_image="/shared/images/trtllm-runtime.sqsh",
        gpus_per_node=4,
        max_nodes=8,
        storage_mode="shared_fs",
        use_gres=False,
        mounts=(
            f"{remote_root}:{remote_root}",
            "/shared/models/ckpt:/mnt/checkpoint:ro",
        ),
        env=env,
        mount_map={remote_root: str(local_root)},
    )
    lease_spec = LeaseSpec(
        cluster="slurm_broker" if broker_backend is not None else "site-a",
        role="bench",
        spool=remote_spool,
        nodes=1,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        qos="normal",
        wall_time="04:00:00",
        container_image=cfg.container_image,
        mounts=cfg.mounts,
        helper_extra_args=("--cluster", "site-a"),
        use_gres=False,
        storage_mode="shared_fs",
    )
    executor = MountedSharedSpoolExecutor(
        cfg,
        mount_map=MountPathMapper(((remote_root, str(local_root)),)),
        spool_dir=remote_spool,
        lease_spec=lease_spec,
        broker_backend=broker_backend,
        slurm_runner=slurm_runner,
    )
    return executor, local_spool, runner_dir, local_root


def test_multinode_agg_tp8_and_tp16_multistep_routing_broker_and_sbatch(tmp_path: Path) -> None:
    """Verify Agg TP8 (2N/8G) and TP16 (4N/16G) auto-route to multi-step with SLURM_PROCID & no 127.0.0.1."""
    broker_calls: list[tuple[tuple[str, ...], list[dict[str, Any]]]] = []

    def _broker_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if "submit-steps" in cmd:
            steps_json = Path(cmd[cmd.index("--steps") + 1])
            payload = json.loads(steps_json.read_text(encoding="utf-8"))
            broker_calls.append((cmd, payload))
            return CommandOutput(0, stdout=json.dumps({"job_id": f"5100{len(broker_calls)}"}))
        return CommandOutput(1, stderr=f"unexpected broker cmd: {cmd}")

    broker = BrokerLeaseBackend(broker_cli="/opt/bin/slurm-broker", command_runner=_broker_runner)
    executor, local_spool, runner_dir, _ = _make_mounted_multistep_setup(
        tmp_path,
        tag="agg-broker",
        broker_backend=broker,
    )

    # 1. Agg TP8 (2N, 8 GPUs) via submit_bench_candidate.
    tp8_cfg = tmp_path / "agg_tp8.yaml"
    tp8_cfg.write_text(
        yaml.safe_dump({"name": "agg_tp8", "tensor_parallel_size": 8, "pipeline_parallel_size": 1}),
        encoding="utf-8",
    )
    meta_tp8 = executor.submit_bench_candidate(
        {"id": "cand-tp8"},
        commit_sha="deadbeef1234",
        runner_dir=runner_dir,
        out_dir=tmp_path / "out-tp8",
        base_config_path=tp8_cfg,
        concurrency=16,
        run_l1_logits=True,
    )
    assert meta_tp8["execution_mode"] == "multistep"
    assert meta_tp8["deployment"] == "agg"
    assert meta_tp8["nodes"] == 2
    assert meta_tp8["gpus"] == 8
    assert meta_tp8["total_gpus"] == 8
    assert meta_tp8["slurm_job_id"] == "51001"
    assert meta_tp8["num_steps"] == 2
    # Must NOT enqueue into single-node pending/ spool!
    assert list((local_spool / "pending").glob("*.sh")) == []

    cmd_tp8, steps_tp8 = broker_calls[0]
    assert cmd_tp8[cmd_tp8.index("--nodes") + 1] == "2"
    assert cmd_tp8[cmd_tp8.index("--gpus-per-node") + 1] == "4"
    assert len(steps_tp8) == 2

    srv_step, main_step = steps_tp8
    assert srv_step["nodes"] == 2
    assert srv_step["ntasks"] == 8
    assert srv_step["ntasks_per_node"] == 4
    assert srv_step["gpus_per_node"] == 4
    assert srv_step["relative"] == 0
    srv_script = srv_step["command"][-1]
    _check_shell_syntax(srv_script, tmp_path, "tp8_step0.sh")
    assert "SLURM_PROCID" in srv_script
    assert "SLURM_LOCALID" in srv_script
    assert "trtllm-llmapi-launch trtllm-serve" in srv_script
    assert "--tp_size 8" in srv_script
    assert "TLLM_AUTOTUNER_CACHE_PATH" in srv_script
    assert "rank-${_PERFOPT_AT_RANK}.json" in srv_script
    assert "provenance.json" in srv_script
    assert "mpirun" not in srv_script
    assert "127.0.0.1" not in srv_script

    assert main_step["nodes"] == 1
    assert main_step["ntasks"] == 1
    assert main_step["overlap"] is True
    assert main_step["relative"] == 0
    main_script = main_step["command"][-1]
    _check_shell_syntax(main_script, tmp_path, "tp8_step1.sh")
    assert "/health" in main_script
    assert "READY_TIMEOUT=1800" in main_script
    assert "run_bench.sh" in main_script
    assert "--base-url" in main_script
    assert "--concurrency 16" in main_script
    assert "run_accuracy.sh" in main_script
    assert "127.0.0.1" not in main_script
    assert f"done/{meta_tp8['job_id']}.rc" in main_script
    assert f"done/{meta_tp8['job_id']}.json" in main_script

    # Poll + collect reuses standard done/<job_id>.{rc,json} + _collect_standard_remote_job with gpus=8!
    assert executor.poll_job(None, meta_tp8["job_id"]).done is False
    local_remote_out = executor._to_local(meta_tp8["remote_out_dir"])
    (local_remote_out / "bench").mkdir(parents=True, exist_ok=True)
    (local_remote_out / "provenance.json").write_text(
        json.dumps({"ok": True, "staged_commit_sha": "deadbeef1234"}),
        encoding="utf-8",
    )
    (local_remote_out / "bench" / "profile_export_aiperf.json").write_text(
        '{"output_token_throughput": {"avg": 4200.0}}\n',
        encoding="utf-8",
    )
    (local_spool / "done" / f"{meta_tp8['job_id']}.json").write_text(
        json.dumps({"rc": 0, "token": meta_tp8["token"], "execution_mode": "multistep"}),
        encoding="utf-8",
    )
    (local_spool / "done" / f"{meta_tp8['job_id']}.rc").write_text("0\n", encoding="utf-8")

    polled = executor.poll_job(None, meta_tp8["job_id"])
    assert polled.done is True
    assert polled.rc == 0
    collected = executor.collect_bench_candidate(meta_tp8)
    assert collected["ok"] is True
    assert collected["provenance_ok"] is True
    assert collected["gpus"] == 8
    assert collected["total_gpus"] == 8
    assert collected["nodes"] == 2
    assert collected["execution_mode"] == "multistep"
    assert collected["raw_result_paths"][0].endswith("profile_export_aiperf.json")

    # 2. Agg TP16 (4N, 16 GPUs) via submit_sweep_plan with native sbatch fallback (no broker).
    sbatch_calls: list[tuple[str, ...]] = []

    def _sbatch_runner(argv: Sequence[str]) -> CommandOutput:
        c = tuple(str(a) for a in argv)
        sbatch_calls.append(c)
        if c[0] == "sbatch":
            return CommandOutput(0, stdout="620099;site-a\n")
        return CommandOutput(1, stderr=f"unexpected: {c}")

    sbatch_exec, sbatch_spool, sbatch_runner_dir, _ = _make_mounted_multistep_setup(
        tmp_path,
        tag="agg-sbatch",
        broker_backend=None,
        slurm_runner=_sbatch_runner,
    )
    meta_tp16 = sbatch_exec.submit_sweep_plan(
        {"id": "sweep-tp16"},
        sweep_points=[
            {
                "point_id": "tp16_c32",
                "concurrency": 32,
                "seed_config": {"tensor_parallel_size": 16, "pipeline_parallel_size": 1},
            }
        ],
        runner_dir=sbatch_runner_dir,
        out_dir=tmp_path / "out-tp16",
    )
    assert meta_tp16["execution_mode"] == "multistep"
    assert meta_tp16["nodes"] == 4
    assert meta_tp16["total_gpus"] == 16
    assert meta_tp16["gpus"] == 16
    assert meta_tp16["slurm_job_id"] == "620099"
    assert list((sbatch_spool / "pending").glob("*.sh")) == []
    assert len(sbatch_calls) == 1
    assert sbatch_calls[0][0] == "sbatch"
    rendered_sbatch = (tmp_path / "out-tp16" / "multistep.sbatch").read_text(encoding="utf-8")
    assert "#SBATCH --nodes=4" in rendered_sbatch
    assert "--ntasks=16" in rendered_sbatch
    _check_shell_syntax(rendered_sbatch, tmp_path, "tp16_multistep.sbatch")


def test_disagg_2p1d_multistep_routing_and_step_bounds(tmp_path: Path) -> None:
    """Verify Disagg 2P1D (4N, 4 steps), dynamic proxy YAML, 4P2D (7 steps), and 6P3D (>8) error."""
    broker_calls: list[tuple[tuple[str, ...], list[dict[str, Any]]]] = []

    def _broker_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if "submit-steps" in cmd:
            steps_json = Path(cmd[cmd.index("--steps") + 1])
            broker_calls.append((cmd, json.loads(steps_json.read_text(encoding="utf-8"))))
            return CommandOutput(0, stdout=json.dumps({"job_id": f"7100{len(broker_calls)}"}))
        return CommandOutput(1, stderr=f"unexpected: {cmd}")

    broker = BrokerLeaseBackend(broker_cli="/opt/bin/slurm-broker", command_runner=_broker_runner)
    executor, local_spool, runner_dir, _ = _make_mounted_multistep_setup(
        tmp_path,
        tag="disagg-broker",
        broker_backend=broker,
        extra_env={"TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS": "1.772"},
    )

    disagg_2p1d = {
        "ctx_instances": 2,
        "gen_instances": 1,
        "ctx_nodes": 1,
        "gen_nodes": 2,
        "ctx_config": {
            "name": "disagg_ctx_dep4",
            "role": "context",
            "tensor_parallel_size": 4,
            "moe_expert_parallel_size": 4,
            "enable_attention_dp": True,
        },
        "gen_config": {
            "name": "disagg_gen_dep8",
            "role": "generation",
            "tensor_parallel_size": 8,
            "moe_expert_parallel_size": 8,
            "enable_attention_dp": True,
        },
    }
    meta = executor.submit_sweep_plan(
        {"id": "disagg-2p1d"},
        sweep_points=[{"point_id": "2p1d_c64", "concurrency": 64}],
        runner_dir=runner_dir,
        out_dir=tmp_path / "out-2p1d",
        deployment="disagg",
        disagg_spec=disagg_2p1d,
    )
    assert meta["execution_mode"] == "multistep"
    assert meta["deployment"] == "disagg"
    assert meta["topology"] == "2P1D"
    assert meta["nodes"] == 4
    assert meta["gpus"] == 16
    assert meta["total_gpus"] == 16
    assert meta["num_steps"] == 4
    assert meta["slurm_job_id"] == "71001"
    assert list((local_spool / "pending").glob("*.sh")) == []

    cmd, steps = broker_calls[0]
    assert cmd[cmd.index("--nodes") + 1] == "4"
    assert len(steps) == 4

    # CTX steps (0, 1): relative=0,1; 1N/4G; CDMC=32; unset forced AL; ctx_<p>.endpoint.
    for p_idx in range(2):
        ctx_step = steps[p_idx]
        assert ctx_step["relative"] == p_idx
        assert ctx_step["nodes"] == 1
        assert ctx_step["ntasks"] == 4
        assert ctx_step["ntasks_per_node"] == 4
        assert ctx_step["gpus_per_node"] == 4
        script = ctx_step["command"][-1]
        _check_shell_syntax(script, tmp_path, f"disagg_ctx_{p_idx}.sh")
        assert "export CUDA_DEVICE_MAX_CONNECTIONS=32" in script
        assert "unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS" in script
        assert "export TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=" not in script
        assert f"endpoints/ctx_{p_idx}.endpoint" in script
        assert "ctx_serving_config.yaml" in script
        assert "trtllm-llmapi-launch trtllm-serve" in script

    # GEN step (2): relative=2; 2N/8G; CDMC=8; preserves forced AL 1.772; gen_0.endpoint.
    gen_step = steps[2]
    assert gen_step["relative"] == 2
    assert gen_step["nodes"] == 2
    assert gen_step["ntasks"] == 8
    assert gen_step["ntasks_per_node"] == 4
    assert gen_step["gpus_per_node"] == 4
    gen_script = gen_step["command"][-1]
    _check_shell_syntax(gen_script, tmp_path, "disagg_gen_0.sh")
    assert "export CUDA_DEVICE_MAX_CONNECTIONS=8" in gen_script
    assert "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1.772" in gen_script
    assert "unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS" not in gen_script
    assert "endpoints/gen_0.endpoint" in gen_script
    assert "gen_serving_config.yaml" in gen_script

    # Final main step (3): overlap=True, relative=0, dynamic disagg_server_config.yaml + proxy + bench.
    main_step = steps[3]
    assert main_step["nodes"] == 1
    assert main_step["ntasks"] == 1
    assert main_step["overlap"] is True
    assert main_step["relative"] == 0
    main_script = main_step["command"][-1]
    _check_shell_syntax(main_script, tmp_path, "disagg_main.sh")
    assert "disagg_server_config.yaml" in main_script
    assert "trtllm-serve disaggregated -c" in main_script
    assert "--server_start_timeout 7200" in main_script
    assert "--request_timeout 7200" in main_script
    assert "X-Dynamo-Parent-Session-ID" in main_script
    assert "AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true" in main_script
    assert "run_bench.sh" in main_script
    assert "--concurrency 64" in main_script

    # Verify staged ctx/gen configs stripped metadata keys and share internal_request_auth_key.
    local_run = executor._to_local(meta["remote_run_dir"])
    staged_ctx = yaml.safe_load((local_run / "config" / "ctx_serving_config.yaml").read_text())
    staged_gen = yaml.safe_load((local_run / "config" / "gen_serving_config.yaml").read_text())
    assert "name" not in staged_ctx and "role" not in staged_ctx
    assert "name" not in staged_gen and "role" not in staged_gen
    assert staged_ctx["internal_request_auth_key"] == staged_gen["internal_request_auth_key"]
    assert len(staged_ctx["internal_request_auth_key"]) >= 16

    # Execute the actual _DISAGG_CONFIG_RENDER_PY snippet to validate generated disagg_server_config.yaml!
    ep_dir = tmp_path / "sim_ep"
    ep_dir.mkdir()
    (ep_dir / "ctx_0.endpoint").write_text("node-01:8100\n", encoding="utf-8")
    (ep_dir / "ctx_1.endpoint").write_text("node-02:8101\n", encoding="utf-8")
    (ep_dir / "gen_0.endpoint").write_text("node-03:8200\n", encoding="utf-8")
    rendered_cfg_path = tmp_path / "sim_disagg_server_config.yaml"
    rendered_copy_path = tmp_path / "sim_disagg_server_config_copy.yaml"
    render_spec = {
        "ctx_files": [str(ep_dir / "ctx_0.endpoint"), str(ep_dir / "ctx_1.endpoint")],
        "gen_files": [str(ep_dir / "gen_0.endpoint")],
        "ctx_router_config": {"type": "conversation"},
        "gen_router_config": {"type": "load_balancing"},
        "gen_strip_message_history": True,
        "gen_tokids_ctxbytes": True,
        "conversation_affinity_header_for_subagents": "X-Dynamo-Parent-Session-ID",
        "server_keep_alive_timeout": 3600,
        "internal_request_auth_key": staged_ctx["internal_request_auth_key"],
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _DISAGG_CONFIG_RENDER_PY,
            str(rendered_cfg_path),
            str(rendered_copy_path),
            "node-01",
            "8000",
            json.dumps(render_spec),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    rendered_doc = yaml.safe_load(rendered_cfg_path.read_text(encoding="utf-8"))
    assert rendered_doc["hostname"] == "node-01"
    assert rendered_doc["port"] == 8000
    assert rendered_doc["context_servers"] == {
        "num_instances": 2,
        "urls": ["node-01:8100", "node-02:8101"],
        "router": {"type": "conversation"},
    }
    assert rendered_doc["generation_servers"] == {
        "num_instances": 1,
        "urls": ["node-03:8200"],
        "router": {"type": "load_balancing"},
    }
    assert rendered_doc["gen_strip_message_history"] is True
    assert rendered_doc["gen_tokids_ctxbytes"] is True
    assert (
        rendered_doc["conversation_affinity_header_for_subagents"] == "X-Dynamo-Parent-Session-ID"
    )
    assert rendered_doc["server_keep_alive_timeout"] == 3600
    assert rendered_doc["internal_request_auth_key"] == staged_ctx["internal_request_auth_key"]

    # Step bounds: 4P2D (4 + 2 + 1 = 7 <= 8 steps) passes; 6P3D (6 + 3 + 1 = 10 > 8) fails!
    plan_4p2d = build_multinode_or_disagg_steps(
        job_id="disagg-4p2d",
        container_image="/shared/images/runtime.sqsh",
        mounts=("/shared:/shared",),
        container_workdir="/workspace/TensorRT-LLM",
        container_run_dir="/shared/runs/disagg-4p2d",
        container_out_dir="/shared/runs/disagg-4p2d/out",
        container_spool_dir="/shared/spools/main",
        deployment="disagg",
        gpus_per_node=4,
        disagg_spec={"ctx_instances": 4, "ctx_nodes": 1, "gen_instances": 2, "gen_nodes": 2},
    )
    assert isinstance(plan_4p2d, MultiStepTopologyPlan)
    assert all(isinstance(s, BrokerStepSpec) for s in plan_4p2d.steps)
    assert len(plan_4p2d.steps) == 7
    assert plan_4p2d.nodes == 8
    assert plan_4p2d.total_gpus == 32
    assert [s.relative for s in plan_4p2d.steps[:-1]] == [0, 1, 2, 3, 4, 6]

    with pytest.raises(ValueError, match="10 steps"):
        build_multinode_or_disagg_steps(
            job_id="disagg-6p3d",
            container_image="/shared/images/runtime.sqsh",
            mounts=("/shared:/shared",),
            container_workdir="/workspace/TensorRT-LLM",
            container_run_dir="/shared/runs/disagg-6p3d",
            container_out_dir="/shared/runs/disagg-6p3d/out",
            container_spool_dir="/shared/spools/main",
            deployment="disagg",
            gpus_per_node=4,
            disagg_spec={"ctx_instances": 6, "ctx_nodes": 1, "gen_instances": 3, "gen_nodes": 1},
        )


def test_single_node_agg_tp4_dep4_stays_on_shared_spool_path(tmp_path: Path) -> None:
    """Verify 4-GPU Agg TP4/DEP4 stays 100% on the existing single-node shared spool path."""
    broker_calls: list[tuple[str, ...]] = []
    broker = BrokerLeaseBackend(
        broker_cli="/opt/bin/slurm-broker",
        command_runner=lambda argv: (
            broker_calls.append(tuple(str(a) for a in argv)) or CommandOutput(0, stdout="999")
        ),
    )
    executor, local_spool, runner_dir, _ = _make_mounted_multistep_setup(
        tmp_path,
        tag="single-node-agg",
        broker_backend=broker,
    )

    tp4_cfg = tmp_path / "agg_tp4.yaml"
    tp4_cfg.write_text(yaml.safe_dump({"tensor_parallel_size": 4, "pipeline_parallel_size": 1}))
    dep4_cfg = tmp_path / "agg_dep4.yaml"
    dep4_cfg.write_text(
        yaml.safe_dump(
            {
                "tensor_parallel_size": 4,
                "moe_expert_parallel_size": 4,
                "enable_attention_dp": True,
            }
        )
    )

    meta_tp4 = executor.submit_bench_candidate(
        {"id": "cand-tp4"},
        commit_sha="abcd1234",
        runner_dir=runner_dir,
        out_dir=tmp_path / "out-tp4",
        base_config_path=tp4_cfg,
    )
    meta_dep4 = executor.submit_sweep_plan(
        {"id": "sweep-dep4"},
        sweep_points=[{"point_id": "dep4_c8", "concurrency": 8}],
        runner_dir=runner_dir,
        out_dir=tmp_path / "out-dep4",
        base_config_path=dep4_cfg,
    )

    # Zero broker submit-steps calls; both enqueued in local_spool/pending/*.sh with gpus=4!
    assert broker_calls == []
    assert meta_tp4["execution_mode"] == "spool"
    assert meta_tp4["gpus"] == 4
    assert meta_tp4["total_gpus"] == 4
    assert meta_tp4["nodes"] == 1
    assert (local_spool / "pending" / f"{meta_tp4['job_id']}.sh").is_file()
    assert "#spool: gpus=4 " in (local_spool / "pending" / f"{meta_tp4['job_id']}.sh").read_text()

    assert meta_dep4["execution_mode"] == "spool"
    assert meta_dep4["gpus"] == 4
    assert meta_dep4["total_gpus"] == 4
    assert (local_spool / "pending" / f"{meta_dep4['job_id']}.sh").is_file()
    assert "#spool: gpus=4 " in (local_spool / "pending" / f"{meta_dep4['job_id']}.sh").read_text()


def test_multistep_inline_helpers_nodelist_and_atomic_done_receipt(tmp_path: Path) -> None:
    """Execute inline Python snippets for Slurm nodelist expansion and atomic done receipt."""
    for nodelist, expected_first in (
        ("node-01", "node-01"),
        ("node-[03-08]", "node-03"),
        ("rack1-n[02,05-07],rack2-n[01-04]", "rack1-n02"),
        ("n[01-02]-ib", "n01-ib"),
    ):
        proc = subprocess.run(
            [sys.executable, "-c", _SLURM_FIRST_HOST_PY, nodelist],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == expected_first

    done_json = tmp_path / "done" / "job-ms-1.json"
    done_rc = tmp_path / "done" / "job-ms-1.rc"
    proc_done = subprocess.run(
        [
            sys.executable,
            "-c",
            _DONE_RECEIPT_PY,
            str(done_json),
            str(done_rc),
            "0",
            "job-ms-1",
            "tok-abc",
            "disagg",
            "4",
            "16",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_done.returncode == 0, proc_done.stderr
    assert done_rc.read_text(encoding="utf-8").strip() == "0"
    payload = json.loads(done_json.read_text(encoding="utf-8"))
    assert payload["job_id"] == "job-ms-1"
    assert payload["rc"] == 0
    assert payload["token"] == "tok-abc"
    assert payload["execution_mode"] == "multistep"
    assert payload["deployment"] == "disagg"
    assert payload["nodes"] == 4
    assert payload["total_gpus"] == 16


def test_multistep_venv_path_cli_flags_proxy_host_and_bash_syntax(tmp_path: Path) -> None:
    """Verify every multistep script exports venv bin PATH, uses --extra_llm_api_options, and passes bash -n."""
    venv_bin = "/opt/custom-venv/bin"
    python_bin = f"{venv_bin}/python"
    expected_path_export = f'export PATH="{venv_bin}${{PATH:+:${{PATH}}}}"'

    # 1. Multi-node Agg DEP8 without explicit moe_expert_parallel_size must NOT clobber with --ep_size 1.
    agg_plan = build_multinode_or_disagg_steps(
        job_id="agg-dep8-venv",
        container_image="/shared/images/runtime.sqsh",
        mounts=("/shared:/shared",),
        container_workdir="/workspace/TensorRT-LLM",
        container_run_dir="/shared/runs/agg-dep8-venv",
        container_out_dir="/shared/runs/agg-dep8-venv/out",
        container_spool_dir="/shared/spools/main",
        deployment="agg",
        gpus_per_node=4,
        base_config_yaml=yaml.safe_dump(
            {
                "tensor_parallel_size": 8,
                "pipeline_parallel_size": 1,
                "enable_attention_dp": True,
                "moe_tensor_parallel_size": 1,
            }
        ),
        python_bin=python_bin,
    )
    assert len(agg_plan.steps) == 2
    assert agg_plan.service_step_names == ("agg_server",)
    assert agg_plan.service_status_dir == "/shared/runs/agg-dep8-venv/service_status"

    agg_srv_script = agg_plan.steps[0].command[-1]
    agg_main_script = agg_plan.steps[1].command[-1]
    _check_shell_syntax(agg_srv_script, tmp_path, "agg_dep8_srv.sh")
    _check_shell_syntax(agg_main_script, tmp_path, "agg_dep8_main.sh")
    assert expected_path_export in agg_srv_script
    assert expected_path_export in agg_main_script
    assert "--extra_llm_api_options " in agg_srv_script
    assert "--config " not in agg_srv_script
    assert "--tp_size 8 --ep_size 8 --pp_size 1" in agg_srv_script
    assert "--ep_size 1" not in agg_srv_script

    # Also verify DEP8 omitting both moe_expert_parallel_size and moe_tensor_parallel_size omits --ep_size.
    agg_no_ep_plan = build_multinode_or_disagg_steps(
        job_id="agg-dep8-no-ep",
        container_image="/shared/images/runtime.sqsh",
        mounts=("/shared:/shared",),
        container_workdir="/workspace/TensorRT-LLM",
        container_run_dir="/shared/runs/agg-dep8-no-ep",
        container_out_dir="/shared/runs/agg-dep8-no-ep/out",
        container_spool_dir="/shared/spools/main",
        deployment="agg",
        gpus_per_node=4,
        base_config_yaml=yaml.safe_dump(
            {"tensor_parallel_size": 8, "pipeline_parallel_size": 1, "enable_attention_dp": True}
        ),
        python_bin=python_bin,
    )
    assert "--ep_size" not in agg_no_ep_plan.steps[0].command[-1]

    # 2. Disagg 1P2D: every CTX, GEN, and Proxy/Main script exports venv PATH and avoids --config on workers.
    disagg_plan = build_multinode_or_disagg_steps(
        job_id="disagg-1p2d-venv",
        container_image="/shared/images/runtime.sqsh",
        mounts=("/shared:/shared",),
        container_workdir="/workspace/TensorRT-LLM",
        container_run_dir="/shared/runs/disagg-1p2d-venv",
        container_out_dir="/shared/runs/disagg-1p2d-venv/out",
        container_spool_dir="/shared/spools/main",
        deployment="disagg",
        gpus_per_node=4,
        disagg_spec={
            "ctx_instances": 1,
            "gen_instances": 2,
            "ctx_config": {
                "tensor_parallel_size": 4,
                "moe_expert_parallel_size": 4,
                "enable_attention_dp": True,
            },
            "gen_config": {
                "tensor_parallel_size": 4,
                "moe_expert_parallel_size": 1,
                "moe_tensor_parallel_size": 4,
            },
        },
        python_bin=python_bin,
    )
    assert len(disagg_plan.steps) == 4
    assert disagg_plan.service_step_names == ("ctx_0", "gen_0", "gen_1")
    for idx, step in enumerate(disagg_plan.steps):
        script = step.command[-1]
        _check_shell_syntax(script, tmp_path, f"disagg_1p2d_step_{idx}.sh")
        assert expected_path_export in script
        assert "--config " not in script
        if idx < 3:
            assert "--extra_llm_api_options " in script
    assert "--tp_size 4 --ep_size 4 --pp_size 1" in disagg_plan.steps[0].command[-1]
    assert "--tp_size 4 --ep_size 1 --pp_size 1" in disagg_plan.steps[1].command[-1]
    proxy_script = disagg_plan.steps[3].command[-1]
    assert "trtllm-serve disaggregated -c " in proxy_script
    assert 'PROXY_HOST="$(hostname -f 2>/dev/null || hostname)"' in proxy_script
    assert '"$PROXY_HOST" "$PROXY_PORT"' in proxy_script
    assert 'HEALTH_URL="http://${PROXY_HOST}:${PROXY_PORT}/health"' in proxy_script


def test_multistep_service_fail_fast_and_sigterm_receipt(tmp_path: Path) -> None:
    """Verify early service-step crash fails main step within seconds and SIGTERM writes non-zero rc."""
    import signal
    import time as _time

    workdir = tmp_path / "repo"
    workdir.mkdir()
    spool_dir = tmp_path / "spool"
    (spool_dir / "done").mkdir(parents=True)

    # 1. Agg server step exits 127 (missing trtllm-llmapi-launch) -> writes service_status/agg_server.rc,
    #    and Agg main step (with ready_timeout_s=1800) fails fast in <5s instead of waiting 1800s!
    agg_run = tmp_path / "run-agg"
    agg_out = agg_run / "out"
    agg_plan = build_multinode_or_disagg_steps(
        job_id="agg-failfast-1",
        container_image="/shared/images/runtime.sqsh",
        mounts=(),
        container_workdir=str(workdir),
        container_run_dir=str(agg_run),
        container_out_dir=str(agg_out),
        container_spool_dir=str(spool_dir),
        deployment="agg",
        total_gpus=8,
        gpus_per_node=4,
        base_config_yaml=yaml.safe_dump({"tensor_parallel_size": 8, "pipeline_parallel_size": 1}),
        ready_timeout_s=1800,
        python_bin=sys.executable,
        token="tok-agg-ff",
        env={},
    )
    clean_env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    srv_proc = subprocess.run(
        ["bash", "-c", agg_plan.steps[0].command[-1]],
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert srv_proc.returncode == 127
    svc_rc_file = agg_run / "service_status" / "agg_server.rc"
    assert svc_rc_file.is_file()
    assert svc_rc_file.read_text(encoding="utf-8").strip() == "127"

    t0 = _time.monotonic()
    main_proc = subprocess.run(
        ["bash", "-c", agg_plan.steps[1].command[-1]],
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    elapsed = _time.monotonic() - t0
    assert main_proc.returncode == 127
    assert elapsed < 5.0, f"expected fail-fast <5s, took {elapsed:.2f}s"
    assert "service step agg_server exited prematurely" in main_proc.stderr
    assert (spool_dir / "done" / "agg-failfast-1.rc").read_text(encoding="utf-8").strip() == "127"
    agg_done = json.loads((spool_dir / "done" / "agg-failfast-1.json").read_text(encoding="utf-8"))
    assert agg_done["rc"] == 127
    assert agg_done["reason"] == "error"
    assert agg_done["token"] == "tok-agg-ff"

    # 2a. Disagg main fails fast in <5s when a service step crashes BEFORE endpoints appear.
    disagg_run_a = tmp_path / "run-disagg-a"
    disagg_plan_a = build_multinode_or_disagg_steps(
        job_id="disagg-failfast-a",
        container_image="/shared/images/runtime.sqsh",
        mounts=(),
        container_workdir=str(workdir),
        container_run_dir=str(disagg_run_a),
        container_out_dir=str(disagg_run_a / "out"),
        container_spool_dir=str(spool_dir),
        deployment="disagg",
        gpus_per_node=4,
        disagg_spec={"ctx_instances": 1, "gen_instances": 1},
        ready_timeout_s=1800,
        python_bin=sys.executable,
        token="tok-disagg-a",
        env={},
    )
    (disagg_run_a / "service_status").mkdir(parents=True, exist_ok=True)
    (disagg_run_a / "service_status" / "ctx_0.rc").write_text("1\n", encoding="utf-8")
    t0 = _time.monotonic()
    disagg_proc_a = subprocess.run(
        ["bash", "-c", disagg_plan_a.steps[-1].command[-1]],
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert disagg_proc_a.returncode == 1
    assert _time.monotonic() - t0 < 5.0
    assert "service step ctx_0 exited prematurely" in disagg_proc_a.stderr
    assert (spool_dir / "done" / "disagg-failfast-a.rc").read_text(encoding="utf-8").strip() == "1"

    # 2b. Disagg main also fails fast when endpoints exist but a GEN worker already exited 137.
    disagg_run_b = tmp_path / "run-disagg-b"
    disagg_plan_b = build_multinode_or_disagg_steps(
        job_id="disagg-failfast-b",
        container_image="/shared/images/runtime.sqsh",
        mounts=(),
        container_workdir=str(workdir),
        container_run_dir=str(disagg_run_b),
        container_out_dir=str(disagg_run_b / "out"),
        container_spool_dir=str(spool_dir),
        deployment="disagg",
        gpus_per_node=4,
        disagg_spec={"ctx_instances": 1, "gen_instances": 1},
        ready_timeout_s=1800,
        python_bin=sys.executable,
        token="tok-disagg-b",
        env={},
    )
    (disagg_run_b / "endpoints").mkdir(parents=True, exist_ok=True)
    (disagg_run_b / "endpoints" / "ctx_0.endpoint").write_text("node-01:8100\n", encoding="utf-8")
    (disagg_run_b / "endpoints" / "gen_0.endpoint").write_text("node-02:8200\n", encoding="utf-8")
    (disagg_run_b / "service_status").mkdir(parents=True, exist_ok=True)
    (disagg_run_b / "service_status" / "gen_0.rc").write_text("137\n", encoding="utf-8")
    t0 = _time.monotonic()
    disagg_proc_b = subprocess.run(
        ["bash", "-c", disagg_plan_b.steps[-1].command[-1]],
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert disagg_proc_b.returncode == 137
    assert _time.monotonic() - t0 < 5.0
    assert "service step gen_0 exited prematurely" in disagg_proc_b.stderr
    assert (spool_dir / "done" / "disagg-failfast-b.rc").read_text(
        encoding="utf-8"
    ).strip() == "137"

    # 3. SIGTERM to a waiting main step MUST write rc=143 (reason=error), NEVER rc=0 (reason=exit).
    sig_run = tmp_path / "run-sigterm"
    sig_plan = build_multinode_or_disagg_steps(
        job_id="agg-sigterm-1",
        container_image="/shared/images/runtime.sqsh",
        mounts=(),
        container_workdir=str(workdir),
        container_run_dir=str(sig_run),
        container_out_dir=str(sig_run / "out"),
        container_spool_dir=str(spool_dir),
        deployment="agg",
        total_gpus=8,
        gpus_per_node=4,
        server_port=1,
        base_config_yaml=yaml.safe_dump({"tensor_parallel_size": 8, "pipeline_parallel_size": 1}),
        ready_timeout_s=1800,
        python_bin=sys.executable,
        token="tok-sigterm",
        env={},
    )
    proc = subprocess.Popen(
        ["bash", "-c", sig_plan.steps[1].command[-1]],
        env={**clean_env, "PERFOPT_HEAD_NODE": "127.0.0.1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _time.sleep(0.5)
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    assert proc.returncode == 143
    assert (spool_dir / "done" / "agg-sigterm-1.rc").read_text(encoding="utf-8").strip() == "143"
    sig_done = json.loads((spool_dir / "done" / "agg-sigterm-1.json").read_text(encoding="utf-8"))
    assert sig_done["rc"] == 143
    assert sig_done["reason"] == "error"

    # 4. BENCH_OK=0/1 guard & explicit TERM/INT traps present in both Agg and Disagg main steps.
    for script_text in (sig_plan.steps[1].command[-1], disagg_plan_a.steps[-1].command[-1]):
        assert "BENCH_OK=0" in script_text
        assert "BENCH_OK=1" in script_text
        assert "trap 'exit 130' INT" in script_text
        assert "trap 'exit 143' TERM" in script_text
        assert 'if [[ "$rc" -eq 0 && "${BENCH_OK:-0}" -ne 1 ]]; then' in script_text

    # 5. Premature `exit 0` before BENCH_OK=1 MUST NOT write rc=0 (forces rc=143, reason=error).
    early_run = tmp_path / "run-early-exit"
    early_plan = build_multinode_or_disagg_steps(
        job_id="agg-early-exit0",
        container_image="/shared/images/runtime.sqsh",
        mounts=(),
        container_workdir=str(workdir),
        container_run_dir=str(early_run),
        container_out_dir=str(early_run / "out"),
        container_spool_dir=str(spool_dir),
        deployment="agg",
        total_gpus=8,
        gpus_per_node=4,
        base_config_yaml=yaml.safe_dump({"tensor_parallel_size": 8, "pipeline_parallel_size": 1}),
        ready_timeout_s=1800,
        python_bin=sys.executable,
        token="tok-early0",
        env={},
    )
    early_script = (
        early_plan.steps[1]
        .command[-1]
        .replace(
            "while true; do",
            "exit 0\nwhile true; do",
            1,
        )
    )
    early_proc = subprocess.run(
        ["bash", "-c", early_script],
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert early_proc.returncode == 143
    assert (spool_dir / "done" / "agg-early-exit0.rc").read_text(encoding="utf-8").strip() == "143"
    early_done = json.loads(
        (spool_dir / "done" / "agg-early-exit0.json").read_text(encoding="utf-8")
    )
    assert early_done["rc"] == 143
    assert early_done["reason"] == "error"

    # 6. Only real completion reaching BENCH_OK=1 writes rc=0 (reason=exit).
    ok_run = tmp_path / "run-bench-ok"
    ok_plan = build_multinode_or_disagg_steps(
        job_id="agg-bench-ok",
        container_image="/shared/images/runtime.sqsh",
        mounts=(),
        container_workdir=str(workdir),
        container_run_dir=str(ok_run),
        container_out_dir=str(ok_run / "out"),
        container_spool_dir=str(spool_dir),
        deployment="agg",
        total_gpus=8,
        gpus_per_node=4,
        base_config_yaml=yaml.safe_dump({"tensor_parallel_size": 8, "pipeline_parallel_size": 1}),
        bench_commands=["true"],
        ready_timeout_s=30,
        python_bin=sys.executable,
        token="tok-bench-ok",
        env={},
    )
    ok_script = (
        ok_plan.steps[1]
        .command[-1]
        .replace(
            "while true; do",
            "while true; do\n  break",
            1,
        )
    )
    ok_proc = subprocess.run(
        ["bash", "-c", ok_script],
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert ok_proc.returncode == 0
    assert (spool_dir / "done" / "agg-bench-ok.rc").read_text(encoding="utf-8").strip() == "0"
    ok_done = json.loads((spool_dir / "done" / "agg-bench-ok.json").read_text(encoding="utf-8"))
    assert ok_done["rc"] == 0
    assert ok_done["reason"] == "exit"


def test_submit_sweep_plan_stages_head_commit_without_eloop_mounts(tmp_path: Path) -> None:
    """Verify multistep submit_sweep_plan stages HEAD commit, links .so, and avoids ELOOP mounts."""
    repo = tmp_path / "trtllm-repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")
    (repo / "tensorrt_llm").mkdir()
    (repo / "tensorrt_llm" / "__init__.py").write_text('VERSION = "base"\n', encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base commit")
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "tensorrt_llm" / "__init__.py").write_text('VERSION = "head_v2"\n', encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "head optimization commit")
    head_sha = _git(repo, "rev-parse", "HEAD")

    local_root = tmp_path / "mnt-site"
    remote_root = "/shared/site/perf-opt-v2"
    remote_spool = f"{remote_root}/spools/main"
    remote_base_src = f"{remote_root}/src/base-src"
    local_base_src = local_root / "src" / "base-src"
    (local_base_src / "tensorrt_llm" / "libs").mkdir(parents=True)
    (local_base_src / "tensorrt_llm" / "libs" / "libtensorrt_llm.so").write_bytes(b"ELF")
    (local_base_src / ".staged_commit_sha").write_text(f"{base_sha}\n", encoding="utf-8")
    for sub in ("pending", "running", "done", "logs", "cancel", "watchers", "lease-logs"):
        (local_root / "spools" / "main" / sub).mkdir(parents=True, exist_ok=True)
    (local_root / "runs").mkdir(parents=True, exist_ok=True)

    runner_dir = tmp_path / "runner"
    runner_dir.mkdir()
    for name in ("launch_server.sh", "run_bench.sh", "run_accuracy.sh", "run_profile.sh"):
        p = runner_dir / name
        p.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        p.chmod(0o755)

    sbatch_calls: list[tuple[str, ...]] = []

    def _sbatch_runner(argv: Sequence[str]) -> CommandOutput:
        sbatch_calls.append(tuple(str(a) for a in argv))
        return CommandOutput(0, stdout="910001\n")

    cfg = RemoteSpoolConfig(
        lease_job_id="880001",
        remote_root=remote_root,
        spool_dir=remote_spool,
        container_image="/shared/images/trtllm.sqsh",
        gpus_per_node=4,
        max_nodes=8,
        storage_mode="shared_fs",
        use_gres=False,
        python="/opt/formal-venv/bin/python",
        active_src_remote_dir=remote_base_src,
        mounts=(
            f"{remote_base_src}:/workspace/TensorRT-LLM",
            f"{remote_root}/spools:{remote_root}/spools:rw",
            f"{remote_root}/runs:{remote_root}/runs:rw",
            "/shared/models/ckpt:/mnt/checkpoint:ro",
        ),
        mount_map={remote_root: str(local_root)},
    )
    lease_spec = LeaseSpec(
        cluster="site-a",
        role="bench",
        spool=remote_spool,
        nodes=1,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="04:00:00",
        container_image=cfg.container_image,
        mounts=cfg.mounts,
        use_gres=False,
        storage_mode="shared_fs",
    )
    executor = MountedSharedSpoolExecutor(
        cfg,
        mount_map=MountPathMapper(((remote_root, str(local_root)),)),
        spool_dir=remote_spool,
        lease_spec=lease_spec,
        slurm_runner=_sbatch_runner,
    )

    # 1. Passing HEAD ahead of baseline auto-stages HEAD into _stage/<head_sha[:12]>,
    #    symlinks compiled libs -> /workspace/TensorRT-LLM/..., and keeps /workspace/TensorRT-LLM
    #    mounted to remote_base_src (preventing ELOOP!).
    meta_head = executor.submit_sweep_plan(
        {"id": "scout-disagg-head"},
        sweep_points=[{"point_id": "1p2d_c64", "concurrency": 64}],
        runner_dir=runner_dir,
        out_dir=tmp_path / "out-head",
        deployment="disagg",
        disagg_spec={"ctx_instances": 1, "gen_instances": 2},
        commit_sha=head_sha,
        repo_path=repo,
    )
    expected_staged = f"{remote_spool}/_stage/{head_sha[:12]}"
    assert meta_head["execution_mode"] == "multistep"
    assert meta_head["commit_sha"] == head_sha
    assert meta_head["src_remote_dir"] == expected_staged
    assert meta_head["workdir"] == expected_staged

    local_staged = executor._to_local(expected_staged)
    assert (local_staged / ".staged_commit_sha").read_text(encoding="utf-8").strip() == head_sha
    assert os.readlink(local_staged / "tensorrt_llm" / "libs") == (
        "/workspace/TensorRT-LLM/tensorrt_llm/libs"
    )

    plan_json = json.loads(
        (executor._to_local(meta_head["remote_run_dir"]) / "multistep_plan.json").read_text(
            encoding="utf-8"
        )
    )
    step0_mounts = plan_json["steps"][0]["mounts"]
    assert f"{remote_base_src}:/workspace/TensorRT-LLM" in step0_mounts
    assert f"{expected_staged}:/workspace/TensorRT-LLM" not in step0_mounts
    assert f"{remote_root}/spools:{remote_root}/spools:rw" in step0_mounts
    step0_script = plan_json["steps"][0]["command"][-1]
    assert f"cd {expected_staged} || exit 1" in step0_script
    assert 'export PATH="/opt/formal-venv/bin${PATH:+:${PATH}}"' in step0_script
    assert head_sha in step0_script

    sbatch_text = (tmp_path / "out-head" / "multistep.sbatch").read_text(encoding="utf-8")
    assert "SERVICE_STATUS_DIR=" in sbatch_text
    assert "ctx_0.rc" in sbatch_text
    assert "gen_0.rc" in sbatch_text
    assert "gen_1.rc" in sbatch_text
    _check_shell_syntax(sbatch_text, tmp_path, "disagg_head_multistep.sbatch")

    # 2. Passing base_sha matching baseline .staged_commit_sha reuses baseline without extra staging.
    meta_base = executor.submit_sweep_plan(
        {"id": "scout-disagg-base"},
        sweep_points=[{"point_id": "1p2d_c64", "concurrency": 64}],
        runner_dir=runner_dir,
        out_dir=tmp_path / "out-base",
        deployment="disagg",
        disagg_spec={"ctx_instances": 1, "gen_instances": 2},
        commit_sha=base_sha,
        repo_path=repo,
    )
    assert meta_base["src_remote_dir"] == remote_base_src
    assert meta_base["workdir"] == "/workspace/TensorRT-LLM"
    assert not (local_root / "spools" / "main" / "_stage" / base_sha[:12]).exists()


def test_disagg_proxy_timeouts_and_multistep_triton_cache_isolation(tmp_path: Path) -> None:
    """Verify disagg proxy --server_start_timeout/--request_timeout and node-local TRITON_CACHE_DIR isolation."""
    # 1. Default disagg timeouts: --server_start_timeout 7200, --request_timeout 7200, keep_alive 3600.
    default_plan = build_multinode_or_disagg_steps(
        job_id="disagg-timeouts-default",
        container_image="/shared/images/runtime.sqsh",
        mounts=("/shared:/shared",),
        container_workdir="/workspace/TensorRT-LLM",
        container_run_dir="/shared/runs/disagg-timeouts-default",
        container_out_dir="/shared/runs/disagg-timeouts-default/out",
        container_spool_dir="/shared/spools/main",
        deployment="disagg",
        gpus_per_node=4,
        disagg_spec={"ctx_instances": 1, "gen_instances": 2},
        env={"TRITON_CACHE_DIR": "/shared/cache/triton"},
    )
    proxy_default = default_plan.steps[-1].command[-1]
    _check_shell_syntax(proxy_default, tmp_path, "disagg_proxy_default.sh")
    assert "--server_start_timeout 7200 --request_timeout 7200" in proxy_default
    assert '"server_keep_alive_timeout": 3600' in proxy_default

    # 2. Explicit overrides in disagg_spec are honored, and ready_timeout_s > 7200 raises start timeout.
    custom_plan = build_multinode_or_disagg_steps(
        job_id="disagg-timeouts-custom",
        container_image="/shared/images/runtime.sqsh",
        mounts=("/shared:/shared",),
        container_workdir="/workspace/TensorRT-LLM",
        container_run_dir="/shared/runs/disagg-timeouts-custom",
        container_out_dir="/shared/runs/disagg-timeouts-custom/out",
        container_spool_dir="/shared/spools/main",
        deployment="disagg",
        gpus_per_node=4,
        disagg_spec={
            "ctx_instances": 1,
            "gen_instances": 1,
            "server_start_timeout": 5400,
            "request_timeout": 9000,
            "server_keep_alive_timeout": 4200,
        },
    )
    proxy_custom = custom_plan.steps[-1].command[-1]
    _check_shell_syntax(proxy_custom, tmp_path, "disagg_proxy_custom.sh")
    assert "--server_start_timeout 5400 --request_timeout 9000" in proxy_custom
    assert '"server_keep_alive_timeout": 4200' in proxy_custom

    scaled_plan = build_multinode_or_disagg_steps(
        job_id="disagg-timeouts-scaled",
        container_image="/shared/images/runtime.sqsh",
        mounts=("/shared:/shared",),
        container_workdir="/workspace/TensorRT-LLM",
        container_run_dir="/shared/runs/disagg-timeouts-scaled",
        container_out_dir="/shared/runs/disagg-timeouts-scaled/out",
        container_spool_dir="/shared/spools/main",
        deployment="disagg",
        gpus_per_node=4,
        ready_timeout_s=8400,
        disagg_spec={"ctx_instances": 1, "gen_instances": 1},
    )
    assert "--server_start_timeout 8400 --request_timeout 7200" in scaled_plan.steps[-1].command[-1]

    # 3. Every multistep worker step (Agg, Disagg CTX, Disagg GEN) isolates TRITON_CACHE_DIR per
    #    job/step/rank under node-local ${TMPDIR:-/tmp} to prevent distributed-FS Errno 521 races.
    for tag, step in (
        ("ctx-0", default_plan.steps[0]),
        ("gen-0", default_plan.steps[1]),
        ("gen-1", default_plan.steps[2]),
    ):
        script = step.command[-1]
        _check_shell_syntax(script, tmp_path, f"triton_{tag}.sh")
        expected_triton = (
            'export _PERFOPT_TRITON_LOCAL_DIR="'
            f"${{TMPDIR:-/tmp}}/perfopt-triton-${{SLURM_JOB_ID:-$$}}-{tag}"
            '-rank-${SLURM_PROCID:-${OMPI_COMM_WORLD_RANK:-0}}"'
        )
        assert expected_triton in script
        assert 'export TRITON_CACHE_DIR="$_PERFOPT_TRITON_LOCAL_DIR"' in script
        assert 'rm -rf "$_PERFOPT_TRITON_LOCAL_DIR"' in script

    # Real bash execution: two Agg ranks under a shared TRITON_CACHE_DIR receive disjoint node-local
    # TRITON_CACHE_DIR paths under TMPDIR and clean them up cleanly on exit.
    workdir = tmp_path / "repo"
    workdir.mkdir()
    agg_run = tmp_path / "run-agg-triton"
    fake_bin = tmp_path / "fake-venv" / "bin"
    fake_bin.mkdir(parents=True)
    record_file = tmp_path / "triton_dirs.txt"
    fake_launcher = fake_bin / "trtllm-llmapi-launch"
    fake_launcher.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s:%s\\n" "${{SLURM_PROCID:-0}}" "${{TRITON_CACHE_DIR:-}}" >> {shlex.quote(str(record_file))}\n'
        'test -d "${TRITON_CACHE_DIR}"\n'
        "exit 0\n",
        encoding="utf-8",
    )
    fake_launcher.chmod(0o755)
    local_tmp = tmp_path / "node-tmp"
    local_tmp.mkdir()

    agg_plan = build_multinode_or_disagg_steps(
        job_id="agg-triton-iso",
        container_image="/shared/images/runtime.sqsh",
        mounts=(),
        container_workdir=str(workdir),
        container_run_dir=str(agg_run),
        container_out_dir=str(agg_run / "out"),
        container_spool_dir=str(tmp_path / "spool"),
        deployment="agg",
        total_gpus=8,
        gpus_per_node=4,
        base_config_yaml=yaml.safe_dump({"tensor_parallel_size": 8, "pipeline_parallel_size": 1}),
        python_bin=sys.executable,
        env={"TRITON_CACHE_DIR": str(tmp_path / "shared-triton")},
    )
    agg_srv_script = agg_plan.steps[0].command[-1]
    expected_agg_triton = (
        'export _PERFOPT_TRITON_LOCAL_DIR="'
        "${TMPDIR:-/tmp}/perfopt-triton-${SLURM_JOB_ID:-$$}-agg"
        '-rank-${SLURM_PROCID:-${OMPI_COMM_WORLD_RANK:-0}}"'
    )
    assert expected_agg_triton in agg_srv_script
    for rank in ("0", "3"):
        res = subprocess.run(
            ["bash", "-c", agg_srv_script],
            env={
                "PATH": f"{fake_bin}:/usr/bin:/bin",
                "HOME": str(tmp_path),
                "TMPDIR": str(local_tmp),
                "SLURM_JOB_ID": "991234",
                "SLURM_PROCID": rank,
                "SLURM_LOCALID": rank,
                "SLURM_NTASKS": "8",
            },
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert res.returncode == 0, res.stderr

    recorded = dict(
        line.split(":", 1) for line in record_file.read_text(encoding="utf-8").strip().splitlines()
    )
    assert recorded["0"] == str(local_tmp / "perfopt-triton-991234-agg-rank-0")
    assert recorded["3"] == str(local_tmp / "perfopt-triton-991234-agg-rank-3")
    assert recorded["0"] != recorded["3"]
    assert not Path(recorded["0"]).exists()
    assert not Path(recorded["3"]).exists()


def test_default_remote_env_includes_aiperf_keepalive_timeout() -> None:
    """Verify default_remote_env exports AIPERF_HTTP_KEEPALIVE_TIMEOUT=4 for frozen runners."""
    env = default_remote_env("/raid/tmp/perf-opt-v2")
    assert env["AIPERF_HTTP_KEEPALIVE_TIMEOUT"] == "4"


def test_multistep_setup_runs_before_role_and_overlay_env(tmp_path: Path) -> None:
    """Verify setup_lines run after base env and strictly before role/overlay env, venv PATH, and rank caches."""
    venv_bin = tmp_path / "fake-venv" / "bin"
    venv_bin.mkdir(parents=True)
    python_bin = str(venv_bin / "python3")
    workdir = tmp_path / "repo"
    workdir.mkdir()
    setup_cmd = "unset UCX_TLS"

    # 1. Disagg 1P1D: setup's `unset UCX_TLS` must NOT wipe ctx_env/gen_env/proxy_env UCX_TLS.
    disagg_run = tmp_path / "run-disagg-order"
    disagg_plan = build_multinode_or_disagg_steps(
        job_id="disagg-setup-order",
        container_image="/shared/images/runtime.sqsh",
        mounts=("/shared:/shared",),
        container_workdir=str(workdir),
        container_run_dir=str(disagg_run),
        container_out_dir=str(disagg_run / "out"),
        container_spool_dir=str(tmp_path / "spool"),
        deployment="disagg",
        gpus_per_node=4,
        disagg_spec={
            "ctx_instances": 1,
            "gen_instances": 1,
            "ctx_env": {"UCX_TLS": "rc,cuda_copy", "CTX_ROLE_VAR": "ctx_ok"},
            "gen_env": {"UCX_TLS": "rc,cuda_copy,sm", "GEN_ROLE_VAR": "gen_ok"},
            "proxy_env": {"UCX_TLS": "tcp,sm", "PROXY_ROLE_VAR": "proxy_ok"},
        },
        env={"UCX_TLS": "cuda_ipc,cuda_copy,sm,self,tcp", "TLLM_AUTOTUNER_CACHE_DIR": "/tmp/at"},
        setup=(setup_cmd,),
        python_bin=python_bin,
    )
    ctx_script = disagg_plan.steps[0].command[-1]
    gen_script = disagg_plan.steps[1].command[-1]
    main_script = disagg_plan.steps[2].command[-1]
    for name, script in (("ctx", ctx_script), ("gen", gen_script), ("main", main_script)):
        _check_shell_syntax(script, tmp_path, f"order_{name}.sh")

    for script, role_export in (
        (ctx_script, "export CTX_ROLE_VAR=ctx_ok"),
        (gen_script, "export GEN_ROLE_VAR=gen_ok"),
        (main_script, "export PROXY_ROLE_VAR=proxy_ok"),
    ):
        base_idx = script.index("export UCX_TLS=cuda_ipc,cuda_copy,sm,self,tcp")
        setup_idx = script.index(setup_cmd)
        role_idx = script.index(role_export)
        path_idx = script.index(f'export PATH="{venv_bin}${{PATH:+:${{PATH}}}}"')
        assert base_idx < setup_idx < role_idx < path_idx
    assert ctx_script.index(setup_cmd) < ctx_script.index("export UCX_TLS=rc,cuda_copy")
    assert gen_script.index(setup_cmd) < gen_script.index("export UCX_TLS=rc,cuda_copy,sm")
    assert main_script.index(setup_cmd) < main_script.index("export UCX_TLS=tcp,sm")
    assert ctx_script.index("export CTX_ROLE_VAR=ctx_ok") < ctx_script.index(
        'export TRITON_CACHE_DIR="$_PERFOPT_TRITON_LOCAL_DIR"'
    )
    assert gen_script.index("export GEN_ROLE_VAR=gen_ok") < gen_script.index(
        'export TLLM_AUTOTUNER_CACHE_PATH="$_PERFOPT_AT_FILE"'
    )

    # 2. Agg multi-node with overlay env: setup runs after base env and before overlay env + venv PATH.
    agg_run = tmp_path / "run-agg-order"
    agg_plan = build_multinode_or_disagg_steps(
        job_id="agg-setup-order",
        container_image="/shared/images/runtime.sqsh",
        mounts=(),
        container_workdir=str(workdir),
        container_run_dir=str(agg_run),
        container_out_dir=str(agg_run / "out"),
        container_spool_dir=str(tmp_path / "spool"),
        deployment="agg",
        total_gpus=8,
        gpus_per_node=4,
        base_config_yaml=yaml.safe_dump({"tensor_parallel_size": 8, "pipeline_parallel_size": 1}),
        overlay_mapping={"env": {"UCX_TLS": "rc,ud", "AGG_OVERLAY_VAR": "ov_ok"}},
        env={"UCX_TLS": "cuda_ipc,cuda_copy,sm,self,tcp"},
        setup=(setup_cmd, "export PATH=/usr/bin:/bin"),
        python_bin=python_bin,
    )
    agg_srv = agg_plan.steps[0].command[-1]
    agg_main = agg_plan.steps[1].command[-1]
    for name, script in (("agg_srv", agg_srv), ("agg_main", agg_main)):
        _check_shell_syntax(script, tmp_path, f"order_{name}.sh")
        assert (
            script.index("export UCX_TLS=cuda_ipc,cuda_copy,sm,self,tcp")
            < script.index(setup_cmd)
            < script.index("export UCX_TLS=rc,ud")
            < script.index(f'export PATH="{venv_bin}${{PATH:+:${{PATH}}}}"')
        )

    # 3. Real bash run: CTX worker keeps role UCX_TLS and venv PATH after setup `unset UCX_TLS`.
    dump_file = tmp_path / "worker_env_dump.json"
    fake_launcher = venv_bin / "trtllm-llmapi-launch"
    fake_launcher.write_text(
        f"#!{sys.executable}\n"
        "import json, os\n"
        "from pathlib import Path\n"
        f"Path({str(dump_file)!r}).write_text(json.dumps({{"
        "'UCX_TLS': os.environ.get('UCX_TLS'), "
        "'CTX_ROLE_VAR': os.environ.get('CTX_ROLE_VAR'), "
        "'PATH': os.environ.get('PATH', '')"
        "}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    fake_launcher.chmod(0o755)
    # Symlink real python3 into fake venv so provenance probe succeeds.
    (venv_bin / "python3").symlink_to(sys.executable)

    exec_plan = build_multinode_or_disagg_steps(
        job_id="disagg-setup-exec",
        container_image="/shared/images/runtime.sqsh",
        mounts=(),
        container_workdir=str(workdir),
        container_run_dir=str(tmp_path / "run-exec"),
        container_out_dir=str(tmp_path / "run-exec" / "out"),
        container_spool_dir=str(tmp_path / "spool"),
        deployment="disagg",
        gpus_per_node=4,
        disagg_spec={
            "ctx_instances": 1,
            "gen_instances": 1,
            "ctx_env": {"UCX_TLS": "rc,cuda_copy", "CTX_ROLE_VAR": "ctx_survived"},
        },
        env={"UCX_TLS": "cuda_ipc,cuda_copy,sm,self,tcp"},
        setup=("unset UCX_TLS", "export PATH=/usr/bin:/bin"),
        python_bin=python_bin,
    )
    res = subprocess.run(
        ["bash", "-c", exec_plan.steps[0].command[-1]],
        env={
            "PATH": "/usr/bin:/bin",
            "HOME": str(tmp_path),
            "TMPDIR": str(tmp_path),
            "SLURM_JOB_ID": "881234",
            "SLURM_PROCID": "0",
            "SLURM_LOCALID": "0",
            "SLURM_NTASKS": "4",
        },
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    dumped = json.loads(dump_file.read_text(encoding="utf-8"))
    assert dumped["UCX_TLS"] == "rc,cuda_copy"
    assert dumped["CTX_ROLE_VAR"] == "ctx_survived"
    assert dumped["PATH"].startswith(f"{venv_bin}:")


def test_submit_milestone_reconcile_overlay_and_multistep_segment(tmp_path: Path) -> None:
    """Verify submit_milestone_reconcile forwards overlay_path (single-node, multistep, multi-site) and segment."""
    from agent_flow.workflows.perf_optimize_v2.execution.lease_bridge import BrokerLeaseBackend
    from agent_flow.workflows.perf_optimize_v2.execution.multi_site import (
        AdaptiveSiteRouter,
        MultiSiteSpoolExecutor,
        SiteEndpoint,
    )

    local_root = tmp_path / "shared"
    remote_root = "/remote/shared"
    runner_dir = tmp_path / "runner"
    runner_dir.mkdir()
    for name in ("launch_server.sh", "run_bench.sh", "run_profile.sh", "run_accuracy.sh"):
        p = runner_dir / name
        p.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        p.chmod(0o755)
    (local_root / "src").mkdir(parents=True)

    overlay_file = tmp_path / "candidate_overlay.yaml"
    overlay_file.write_text(
        yaml.safe_dump(
            {
                "serving_config_patch": {"kv_cache_config": {"free_gpu_memory_fraction": 0.9}},
                "env": {"TLLM_ENABLE_PDL": "1"},
            }
        ),
        encoding="utf-8",
    )

    # 1. Single-node submit_milestone_reconcile with overlay_path passes --overlay and stages file.
    cfg_1n = RemoteSpoolConfig.from_task_spec(
        {
            "environment": {
                "kind": "slurm_lease_spool",
                "storage_mode": "shared_fs",
                "gpus_per_node": 4,
                "container_image": "/shared/images/runtime.sqsh",
                "mounts": [f"{remote_root}/src:/workspace/TensorRT-LLM"],
                "sessions": [
                    {
                        "name": "bench-1n",
                        "pool": "bench",
                        "spool": f"{remote_root}/spools/main",
                        "nodes": 1,
                    }
                ],
                "lease": {
                    "provider": "native_slurm",
                    "max_nodes": 3,
                    "use_gres": False,
                    "use_segment": True,
                    "storage_mode": "shared_fs",
                },
                "access": {"mount_map": {remote_root: str(local_root)}},
            }
        },
        lease_job_id="555001",
    )
    assert cfg_1n.use_segment is True

    exec_1n = MountedSharedSpoolExecutor(cfg_1n)
    meta_ov = exec_1n.submit_milestone_reconcile(
        {"id": "ms-ov-1"},
        commit_sha="abc1234",
        runner_dir=runner_dir,
        out_dir=tmp_path / "ms_ov_out",
        overlay_path=overlay_file,
        gpus=4,
    )
    staged_run = local_root / "runs" / meta_ov["job_id"]
    assert (staged_run / "overlay" / "candidate_overlay.yaml").is_file()
    pending_job = next((local_root / "spools" / "main" / "pending").glob("*.sh"))
    pending_text = pending_job.read_text(encoding="utf-8")
    assert '--overlay "' in pending_text
    assert "candidate_overlay.yaml" in pending_text
    assert "--unset-forced-al" in pending_text

    # 2. Multistep 3-node disagg milestone reconcile merges overlay_path AND passes --segment 3 to broker!
    broker_cmds: list[tuple[str, ...]] = []

    def _broker_runner(argv: Sequence[str]) -> CommandOutput:
        broker_cmds.append(tuple(str(a) for a in argv))
        return CommandOutput(returncode=0, stdout='{"job_id": "777001"}\n')

    broker = BrokerLeaseBackend(
        broker_cli="/opt/bin/slurm-broker",
        cluster="site-seg",
        command_runner=_broker_runner,
    )
    exec_ms = MountedSharedSpoolExecutor(cfg_1n, broker_backend=broker)
    meta_ms = exec_ms.submit_milestone_reconcile(
        {"id": "ms-disagg-ov"},
        commit_sha="abc1234",
        runner_dir=runner_dir,
        out_dir=tmp_path / "ms_disagg_out",
        overlay_path=overlay_file,
        deployment="disagg",
        disagg_spec={"ctx_instances": 1, "gen_instances": 2},
    )
    assert meta_ms["execution_mode"] == "multistep"
    assert meta_ms["nodes"] == 3
    gen_cfg_staged = yaml.safe_load(
        (local_root / "runs" / meta_ms["job_id"] / "config" / "gen_serving_config.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert gen_cfg_staged["kv_cache_config"]["free_gpu_memory_fraction"] == 0.9
    submit_cmd = broker_cmds[-1]
    assert submit_cmd.count("--segment") == 1
    assert submit_cmd[submit_cmd.index("--segment") + 1] == "3"

    # 3. MultiSiteSpoolExecutor forwards overlay_path through submit_milestone_reconcile.
    seen_multi: list[dict[str, Any]] = []

    class _RecordingSiteExec:
        default_spool_dir = str(tmp_path / "ms_spool")

        def submit_milestone_reconcile(self, task: Any, **kwargs: Any) -> dict[str, Any]:
            seen_multi.append(dict(kwargs))
            return {
                "job_id": "ms-multi-1",
                "spool": self.default_spool_dir,
                "phase": "milestone_reconcile",
            }

    multi = MultiSiteSpoolExecutor(
        AdaptiveSiteRouter(
            [SiteEndpoint(site_id="site-a", spool_executor=_RecordingSiteExec(), gpus_per_node=4)]
        )
    )
    multi.submit_milestone_reconcile(
        {"id": "ms-multi"},
        commit_sha="abc1234",
        runner_dir=runner_dir,
        out_dir=tmp_path / "ms_multi_out",
        overlay_path=overlay_file,
    )
    assert seen_multi[-1]["overlay_path"] == overlay_file


def test_build_gang_job_script_agg_and_disagg_including_4p2d_and_6p2d(tmp_path: Path) -> None:
    """Verify build_gang_job_script for 2N Agg TP8, 3N 1P2D, 8N 4P2D, and 10N 6P2D (>8-step cap)."""
    venv_bin = "/opt/formal-venv/bin"
    python_bin = f"{venv_bin}/python"

    # 1. 2N Agg TP8 with multi-point sweep commands reusing one server boot.
    agg_plan = build_gang_job_script(
        job_id="gang-agg-tp8",
        container_workdir="/workspace/TensorRT-LLM",
        container_run_dir="/shared/runs/gang-agg-tp8",
        container_out_dir="/shared/runs/gang-agg-tp8/out",
        container_spool_dir="/shared/spools/main",
        deployment="agg",
        total_gpus=8,
        gpus_per_node=4,
        base_config_yaml=yaml.safe_dump(
            {
                "name": "agg_tp8",
                "tensor_parallel_size": 8,
                "pipeline_parallel_size": 1,
                "enable_attention_dp": True,
                "moe_tensor_parallel_size": 1,
            }
        ),
        overlay_mapping={
            "serving_config_patch": {"kv_cache_config": {"free_gpu_memory_fraction": 0.9}},
            "env": {"UCX_TLS": "rc,cuda_copy"},
        },
        bench_commands=[
            (
                'bash "__REMOTE_RUN_DIR__/runner/run_bench.sh" '
                '--base-url "__BASE_URL__" --out-dir "__REMOTE_OUT_DIR__/points/c4" --concurrency 4'
            ),
            (
                'bash "__REMOTE_RUN_DIR__/runner/run_bench.sh" '
                '--base-url "__BASE_URL__" --out-dir "__REMOTE_OUT_DIR__/points/c32" '
                "--concurrency 32"
            ),
        ],
        env={"UCX_TLS": "cuda_ipc,cuda_copy,sm,self,tcp", "TLLM_AUTOTUNER_CACHE_DIR": "/shared/at"},
        setup=("unset UCX_TLS",),
        python_bin=python_bin,
        wall_s=3600,
        token="tok-gang-agg",
    )
    assert isinstance(agg_plan, GangTopologyPlan)
    assert agg_plan.deployment == "agg"
    assert agg_plan.topology_label == "dep8"
    assert agg_plan.nodes == 2
    assert agg_plan.total_gpus == 8
    assert 22225 <= agg_plan.py_rsh_port <= 27224
    assert len(agg_plan.py_rsh_token) == 64
    assert "py_rsh_token" not in agg_plan.to_dict()
    assert agg_plan.staged_files["py_rsh.token"].decode("utf-8").strip() == agg_plan.py_rsh_token
    merged_agg_cfg = yaml.safe_load(
        agg_plan.staged_files["config/merged_serving_config.yaml"].decode("utf-8")
    )
    assert "name" not in merged_agg_cfg
    assert merged_agg_cfg["kv_cache_config"]["free_gpu_memory_fraction"] == 0.9

    _check_shell_syntax(agg_plan.script, tmp_path, "gang_agg_tp8.sh")
    assert (
        "#spool: gpus=all nodes=2 token=tok-gang-agg tree=/workspace/TensorRT-LLM wall=3600"
        in agg_plan.script
    )
    assert "/shared/spools/main/_compute/py_rsh.py" in agg_plan.script
    assert f"_PERFOPT_PY_RSH_PORT={agg_plan.py_rsh_port}" in agg_plan.script
    assert "/shared/runs/gang-agg-tp8/py_rsh.token" in agg_plan.script
    assert "node_${NODE_RANK}.ready" in agg_plan.script
    assert "SLURM_ PMIX_ PMI_ SRUN_" in agg_plan.script
    assert (
        'mpirun --allow-run-as-root -H "$INST_HOSTS_SLOTS" --map-by ppr:4:node --bind-to none -np 8'
    ) in agg_plan.script
    assert "--oversubscribe" not in agg_plan.script
    assert "--tp_size 8 --ep_size 8 --pp_size 1" in agg_plan.script
    assert "--extra_llm_api_options " in agg_plan.script
    assert "perfopt-triton-" in agg_plan.script
    assert "_PERFOPT_AT_RANK >= 4" in agg_plan.script
    assert "_check_service_failures" in agg_plan.script
    assert "BENCH_OK=0" in agg_plan.script and "BENCH_OK=1" in agg_plan.script
    assert "cleanup_py_rsh" in agg_plan.script
    assert "_kill_pgid" in agg_plan.script
    assert "--concurrency 4" in agg_plan.script and "--concurrency 32" in agg_plan.script
    # setup runs after base env and strictly before role/overlay env and venv PATH.
    assert (
        agg_plan.script.index("export UCX_TLS=cuda_ipc,cuda_copy,sm,self,tcp")
        < agg_plan.script.index("unset UCX_TLS")
        < agg_plan.script.index("export UCX_TLS=rc,cuda_copy")
        < agg_plan.script.index(f'export PATH="{venv_bin}${{PATH:+:${{PATH}}}}"')
    )

    # 2. 3N Disagg 1P2D (1x1N CTX + 2x1N GEN): CDMC=32/8, forced AL unset on CTX / preserved on GEN, 7200s timeouts.
    disagg_1p2d = build_gang_job_script(
        job_id="gang-disagg-1p2d",
        container_workdir="/workspace/TensorRT-LLM",
        container_run_dir="/shared/runs/gang-disagg-1p2d",
        container_out_dir="/shared/runs/gang-disagg-1p2d/out",
        container_spool_dir="/shared/spools/main",
        deployment="disagg",
        gpus_per_node=4,
        disagg_spec={
            "ctx_instances": 1,
            "gen_instances": 2,
            "ctx_nodes": 1,
            "gen_nodes": 1,
            "ctx_config": {"tensor_parallel_size": 4, "moe_expert_parallel_size": 4},
            "gen_config": {"tensor_parallel_size": 4, "moe_expert_parallel_size": 4},
        },
        env={"TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS": "1.772"},
        python_bin=python_bin,
        wall_s=5400,
    )
    assert disagg_1p2d.nodes == 3
    assert disagg_1p2d.total_gpus == 12
    assert disagg_1p2d.topology_label == "1P2D"
    assert disagg_1p2d.service_instance_names == ("ctx_0", "gen_0", "gen_1")
    _check_shell_syntax(disagg_1p2d.script, tmp_path, "gang_disagg_1p2d.sh")
    assert "#spool: gpus=all nodes=3 " in disagg_1p2d.script
    assert "export CUDA_DEVICE_MAX_CONNECTIONS=32" in disagg_1p2d.script
    assert "export CUDA_DEVICE_MAX_CONNECTIONS=8" in disagg_1p2d.script
    assert "unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS" in disagg_1p2d.script
    assert "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1.772" in disagg_1p2d.script
    assert "--server_start_timeout 7200 --request_timeout 7200" in disagg_1p2d.script
    assert '"server_keep_alive_timeout": 3600' in disagg_1p2d.script
    assert "AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true" in disagg_1p2d.script

    # 3. 8N Disagg 4P2D (4x1N CTX + 2x2N DEP8 GEN): mixes 1N local mpirun and 2N cross-node mpirun -H!
    disagg_4p2d = build_gang_job_script(
        job_id="gang-disagg-4p2d",
        container_workdir="/workspace/TensorRT-LLM",
        container_run_dir="/shared/runs/gang-disagg-4p2d",
        container_out_dir="/shared/runs/gang-disagg-4p2d/out",
        container_spool_dir="/shared/spools/main",
        deployment="disagg",
        gpus_per_node=4,
        disagg_spec={
            "ctx_instances": 4,
            "ctx_nodes": 1,
            "gen_instances": 2,
            "gen_nodes": 2,
            "ctx_config": {
                "tensor_parallel_size": 4,
                "moe_expert_parallel_size": 4,
                "enable_attention_dp": True,
            },
            "gen_config": {
                "tensor_parallel_size": 8,
                "moe_expert_parallel_size": 8,
                "enable_attention_dp": True,
            },
        },
        python_bin=python_bin,
        wall_s=7200,
    )
    assert disagg_4p2d.nodes == 8
    assert disagg_4p2d.total_gpus == 32
    assert disagg_4p2d.topology_label == "4P2D"
    assert disagg_4p2d.ctx_nodes_per_instance == (1, 1, 1, 1)
    assert disagg_4p2d.gen_nodes_per_instance == (2, 2)
    assert disagg_4p2d.service_instance_names == (
        "ctx_0",
        "ctx_1",
        "ctx_2",
        "ctx_3",
        "gen_0",
        "gen_1",
    )
    _check_shell_syntax(disagg_4p2d.script, tmp_path, "gang_disagg_4p2d.sh")
    assert "#spool: gpus=all nodes=8 " in disagg_4p2d.script
    assert "if (( NODE_RANK < 4 )); then" in disagg_4p2d.script
    # Leads at ranks 0, 1, 2, 3 (1N local CTX), 4 (2N GEN0), 6 (2N GEN1); workers 5, 7 hit default `*` branch.
    for lead_rank in ("0)", "1)", "2)", "3)", "4)", "6)"):
        assert f"  {lead_rank}" in disagg_4p2d.script
    assert "  5)" not in disagg_4p2d.script
    assert "  7)" not in disagg_4p2d.script
    assert 'export INST_MASTER_ADDR="127.0.0.1" INST_HOSTS="" SELF_HOST' in disagg_4p2d.script
    assert "mpirun --allow-run-as-root --oversubscribe -np 4" in disagg_4p2d.script
    assert (
        'mpirun --allow-run-as-root -H "$INST_HOSTS_SLOTS" --map-by ppr:4:node --bind-to none -np 8'
    ) in disagg_4p2d.script
    assert "--oversubscribe -H" not in disagg_4p2d.script

    # 4. 10N Disagg 6P2D (6x1N CTX + 2x2N DEP8 GEN = 8 instances, breaks broker 8-step cap in 1 script!).
    disagg_6p2d = build_gang_job_script(
        job_id="gang-disagg-6p2d",
        container_workdir="/workspace/TensorRT-LLM",
        container_run_dir="/shared/runs/gang-disagg-6p2d",
        container_out_dir="/shared/runs/gang-disagg-6p2d/out",
        container_spool_dir="/shared/spools/main",
        deployment="disagg",
        gpus_per_node=4,
        disagg_spec={
            "ctx_instances": 6,
            "ctx_nodes": 1,
            "gen_instances": 2,
            "gen_nodes": 2,
            "ctx_config": {"tensor_parallel_size": 4, "moe_expert_parallel_size": 4},
            "gen_config": {"tensor_parallel_size": 8, "moe_expert_parallel_size": 8},
        },
        python_bin=python_bin,
        wall_s=7200,
    )
    assert disagg_6p2d.nodes == 10
    assert disagg_6p2d.total_gpus == 40
    assert disagg_6p2d.topology_label == "6P2D"
    assert len(disagg_6p2d.service_instance_names) == 8
    _check_shell_syntax(disagg_6p2d.script, tmp_path, "gang_disagg_6p2d.sh")
    assert "#spool: gpus=all nodes=10 " in disagg_6p2d.script
    assert "endpoints/ctx_5.endpoint" in disagg_6p2d.script
    assert "endpoints/gen_1.endpoint" in disagg_6p2d.script

    # 5. Overlay validation enforces common_runtime security policies (forbidden env / locked invariant).
    with pytest.raises(OverlayValidationError, match="CUDA_VISIBLE_DEVICES"):
        build_gang_job_script(
            job_id="gang-bad-ov",
            container_workdir="/workspace/TensorRT-LLM",
            container_run_dir="/shared/runs/gang-bad-ov",
            container_out_dir="/shared/runs/gang-bad-ov/out",
            container_spool_dir="/shared/spools/main",
            deployment="agg",
            total_gpus=8,
            gpus_per_node=4,
            base_config_yaml=yaml.safe_dump({"tensor_parallel_size": 8}),
            overlay_mapping={"env": {"CUDA_VISIBLE_DEVICES": "0"}},
        )


def test_gang_script_real_bash_failfast_cleanup_and_routing_modes(tmp_path: Path) -> None:
    """Verify Gang real bash fail-fast (<5s), cleanup, and multi_node_mode=gang/auto/multistep routing."""
    import socket

    # 1. Real bash execution of a 2N Agg Gang script on rank 0 with staged py_rsh.py:
    #    fake mpirun fails immediately -> <5s fail-fast, done receipt has execution_mode='gang',
    #    py_rsh + /tmp/perfopt-triton-* are cleaned up completely.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        free_port = int(s.getsockname()[1])

    spool_dir = tmp_path / "spool"
    stage_compute_runtime(spool_dir)
    run_dir = tmp_path / "run-gang-ff"
    out_dir = run_dir / "out"
    workdir = tmp_path / "repo"
    workdir.mkdir()
    local_tmp = tmp_path / "node-tmp"
    local_tmp.mkdir()
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    at_dir = tmp_path / "at-cache"
    at_dir.mkdir()
    (at_dir / "rank-0.json").write_text('{"seed": "from-rank0"}\n', encoding="utf-8")

    # Fake mpirun verifies SLURM_*/PMIX_* were stripped, runs the rank shim with rank=4 to prove
    # AutoTuner warm-seeding (rank-0.json -> rank-4.json), then exits 42 to trigger fail-fast!
    stripped_dump = tmp_path / "mpirun_env.json"
    (fake_bin / "mpirun").write_text(
        f"#!{sys.executable}\n"
        "import json, os, subprocess, sys\n"
        "from pathlib import Path\n"
        "bad = [k for k in os.environ if k.startswith(('SLURM_', 'PMIX_', 'PMI_', 'SRUN_')) "
        "and k not in ('PMIX_MCA_ptl_base_if_exclude', 'PMIX_MCA_ptl_base_if_include')]\n"
        f"Path({str(stripped_dump)!r}).write_text(json.dumps({{'bad': bad}}), encoding='utf-8')\n"
        "idx = sys.argv.index('bash')\n"
        "shim_cmd = sys.argv[idx : idx + 4]\n"
        "env = {**os.environ, 'OMPI_COMM_WORLD_RANK': '4', 'OMPI_COMM_WORLD_SIZE': '8'}\n"
        "subprocess.run(shim_cmd + ['true'], env=env, check=True)\n"
        "sys.exit(42)\n",
        encoding="utf-8",
    )
    (fake_bin / "mpirun").chmod(0o755)

    ff_plan = build_gang_job_script(
        job_id="gang-ff-test",
        container_workdir=str(workdir),
        container_run_dir=str(run_dir),
        container_out_dir=str(out_dir),
        container_spool_dir=str(spool_dir),
        deployment="agg",
        total_gpus=8,
        gpus_per_node=4,
        base_config_yaml=yaml.safe_dump({"tensor_parallel_size": 8, "pipeline_parallel_size": 1}),
        ready_timeout_s=1800,
        python_bin=sys.executable,
        token="tok-gang-ff",
        env={"TLLM_AUTOTUNER_CACHE_DIR": str(at_dir), "TRITON_CACHE_DIR": "/shared/forbidden"},
        py_rsh_port=free_port,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    tok_file = run_dir / "py_rsh.token"
    tok_file.write_text(ff_plan.py_rsh_token + "\n", encoding="utf-8")
    tok_file.chmod(0o600)
    # Pre-seed node_1.ready so rank 0 passes the 2-node barrier immediately.
    (run_dir / "gang_ready").mkdir(parents=True, exist_ok=True)
    (run_dir / "gang_ready" / "node_1.ready").write_text("127.0.0.1\n", encoding="utf-8")

    t0 = time.monotonic()
    res = subprocess.run(
        ["bash", "-c", ff_plan.script],
        env={
            "PATH": f"{fake_bin}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "TMPDIR": str(local_tmp),
            "SLURM_JOB_ID": "777001",
            "SLURM_PROCID": "0",
            "PMIX_RANK": "0",
            "MV2FLOW_JOB_NODE_RANK": "0",
            "MV2FLOW_JOB_NODES": "2",
            "MV2FLOW_JOB_HOSTS": "127.0.0.1,127.0.0.1",
            "MV2FLOW_JOB_MASTER": "127.0.0.1",
        },
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    elapsed = time.monotonic() - t0
    assert res.returncode == 42, res.stderr
    assert elapsed < 8.0, f"expected fast gang fail-fast, took {elapsed:.2f}s"
    assert json.loads(stripped_dump.read_text(encoding="utf-8"))["bad"] == []
    assert json.loads((at_dir / "rank-4.json").read_text(encoding="utf-8")) == {
        "seed": "from-rank0"
    }
    assert (run_dir / "gang_done").is_file()
    assert (spool_dir / "done" / "gang-ff-test.rc").read_text(encoding="utf-8").strip() == "42"
    done_meta = json.loads((spool_dir / "done" / "gang-ff-test.json").read_text(encoding="utf-8"))
    assert done_meta["execution_mode"] == "gang"
    assert done_meta["rc"] == 42
    assert done_meta["token"] == "tok-gang-ff"
    # Node-local /tmp triton dirs & gang shim dirs must be completely cleaned up!
    assert list(local_tmp.glob("perfopt-triton-*")) == []
    assert list(local_tmp.glob("perfopt-gang-shim-*")) == []

    # 2. Routing modes: multi_node_mode="gang" -> <spool>/pending/, "auto" with staged runtime -> gang,
    #    "multistep" -> submit-steps/sbatch even when _compute/py_rsh.py is staged!
    broker_calls: list[tuple[str, ...]] = []

    def _broker_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        broker_calls.append(cmd)
        return CommandOutput(0, stdout='{"job_id": "880099"}\n')

    broker = BrokerLeaseBackend(broker_cli="/opt/bin/slurm-broker", command_runner=_broker_runner)
    executor, local_spool, runner_dir, _ = _make_mounted_multistep_setup(
        tmp_path,
        tag="gang-route",
        broker_backend=broker,
    )
    tp8_cfg = tmp_path / "tp8.yaml"
    tp8_cfg.write_text(yaml.safe_dump({"tensor_parallel_size": 8, "pipeline_parallel_size": 1}))

    # 2a. Explicit multi_node_mode="gang" writes #spool: gpus=all nodes=2 to pending/ with 0 broker calls.
    executor.lease_spec = LeaseSpec(
        **{**executor.lease_spec.to_dict(), "multi_node_mode": "gang"}  # type: ignore[union-attr]
    )
    meta_gang = executor.submit_bench_candidate(
        {"id": "cand-gang-tp8"},
        commit_sha="deadbeef1234",
        runner_dir=runner_dir,
        out_dir=tmp_path / "out-gang-tp8",
        base_config_path=tp8_cfg,
    )
    assert broker_calls == []
    assert meta_gang["execution_mode"] == "gang"
    assert meta_gang["nodes"] == 2
    assert meta_gang["total_gpus"] == 8
    pending_script = local_spool / "pending" / f"{meta_gang['job_id']}.sh"
    assert pending_script.is_file()
    pending_text = pending_script.read_text(encoding="utf-8")
    assert "#spool: gpus=all nodes=2 " in pending_text
    assert (local_spool / "_compute" / "py_rsh.py").is_file()
    local_token = executor._to_local(meta_gang["remote_run_dir"]) / "py_rsh.token"
    assert local_token.is_file()
    assert (local_token.stat().st_mode & 0o777) == 0o600
    _check_shell_syntax(pending_text, tmp_path, "submitted_gang_tp8.sh")

    # 2b. multi_node_mode="auto" with _compute/py_rsh.py staged routes <= max_nodes (8N 4P2D) to gang!
    executor.lease_spec = LeaseSpec(**{**executor.lease_spec.to_dict(), "multi_node_mode": "auto"})
    meta_auto_gang = executor.submit_sweep_plan(
        {"id": "sweep-auto-4p2d"},
        sweep_points=[{"point_id": "c64", "concurrency": 64}],
        runner_dir=runner_dir,
        out_dir=tmp_path / "out-auto-4p2d",
        deployment="disagg",
        disagg_spec={"ctx_instances": 4, "ctx_nodes": 1, "gen_instances": 2, "gen_nodes": 2},
    )
    assert broker_calls == []
    assert meta_auto_gang["execution_mode"] == "gang"
    assert meta_auto_gang["nodes"] == 8
    assert (local_spool / "pending" / f"{meta_auto_gang['job_id']}.sh").is_file()

    # 2c. multi_node_mode="multistep" ALWAYS routes to submit-steps even though _compute/py_rsh.py exists!
    executor.lease_spec = LeaseSpec(
        **{**executor.lease_spec.to_dict(), "multi_node_mode": "multistep"}
    )
    meta_ms = executor.submit_bench_candidate(
        {"id": "cand-ms-tp8"},
        commit_sha="deadbeef1234",
        runner_dir=runner_dir,
        out_dir=tmp_path / "out-ms-tp8",
        base_config_path=tp8_cfg,
    )
    assert meta_ms["execution_mode"] == "multistep"
    assert len(broker_calls) == 1
    assert "submit-steps" in broker_calls[0]
    assert not (local_spool / "pending" / f"{meta_ms['job_id']}.sh").exists()


def test_resolve_multistep_lease_spec_preserves_configured_wall_time(tmp_path: Path) -> None:
    """Verify _resolve_multistep_lease_spec never shrinks Slurm wall_time below configured lease limit."""
    sbatch_calls: list[tuple[str, ...]] = []

    def _sbatch_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        sbatch_calls.append(cmd)
        if cmd[0] == "sbatch":
            return CommandOutput(0, stdout="730011\n")
        return CommandOutput(1, stderr=f"unexpected cmd: {cmd}")

    executor, _, runner_dir, _ = _make_mounted_multistep_setup(
        tmp_path,
        tag="ms-wall-preserve",
        broker_backend=None,
        slurm_runner=_sbatch_runner,
    )

    # 1. Lease configured with 04:00:00 and estimated wall_s=7200 must keep 04:00:00 (never 02:00:00).
    assert executor.lease_spec is not None
    assert executor.lease_spec.wall_time == "04:00:00"
    spec_4h = executor._resolve_multistep_lease_spec(
        {"id": "disagg-3n"},
        nodes=3,
        gpus_per_node=4,
        wall_s=7200,
        job_name="disagg-3n-job",
        mounts=(),
        container_image="/shared/images/runtime.sqsh",
        workdir="/workspace/TensorRT-LLM",
    )
    assert spec_4h.wall_time == "04:00:00"
    assert spec_4h.nodes == 3

    # 2. When requested wall_s exceeds configured lease wall_time, expand up to max(configured, wall_s).
    executor.lease_spec = LeaseSpec(**{**executor.lease_spec.to_dict(), "wall_time": "02:00:00"})
    spec_expanded = executor._resolve_multistep_lease_spec(
        {"id": "disagg-expand"},
        nodes=3,
        gpus_per_node=4,
        wall_s=9600,
        job_name="disagg-expand-job",
        mounts=(),
        container_image="/shared/images/runtime.sqsh",
        workdir="/workspace/TensorRT-LLM",
    )
    assert spec_expanded.wall_time == "02:40:00"

    # 3. Task-derived LeaseSpec (self.lease_spec is None) preserves task environment.lease time_limit.
    executor.lease_spec = None
    task_with_lease = {
        "id": "task-lease-4h",
        "environment": {
            "container_image": "/shared/images/runtime.sqsh",
            "gpus_per_node": 4,
            "lease": {
                "provider": "slurm",
                "partition": "gpu-part",
                "account": "perf-acct",
                "time_limit": "04:00:00",
                "storage_mode": "shared_fs",
            },
        },
    }
    spec_from_task = executor._resolve_multistep_lease_spec(
        task_with_lease,
        nodes=3,
        gpus_per_node=4,
        wall_s=7200,
        job_name="task-lease-job",
        mounts=(),
        container_image="/shared/images/runtime.sqsh",
        workdir="/workspace/TensorRT-LLM",
    )
    assert spec_from_task.wall_time == "04:00:00"

    # 4. Fallback with no lease_spec and no site time_limit uses max(wall_s + 1800, 14400).
    spec_fallback = executor._resolve_multistep_lease_spec(
        {"id": "no-lease"},
        nodes=3,
        gpus_per_node=4,
        wall_s=7200,
        job_name="no-lease-job",
        mounts=(),
        container_image="/shared/images/runtime.sqsh",
        workdir="/workspace/TensorRT-LLM",
    )
    assert spec_fallback.wall_time == "04:00:00"

    spec_fallback_long = executor._resolve_multistep_lease_spec(
        {"id": "no-lease-long"},
        nodes=3,
        gpus_per_node=4,
        wall_s=15000,
        job_name="no-lease-long-job",
        mounts=(),
        container_image="/shared/images/runtime.sqsh",
        workdir="/workspace/TensorRT-LLM",
    )
    assert spec_fallback_long.wall_time == "04:40:00"

    # 5. End-to-end 3N Disagg 1P2D 3600s c=64 multistep sbatch keeps #SBATCH --time=04:00:00
    #    and computes heavy preferred/min_safe bounds (9600s / 7200s).
    from dataclasses import replace as dc_replace

    executor2, _, runner_dir2, _ = _make_mounted_multistep_setup(
        tmp_path,
        tag="ms-e2e-disagg",
        broker_backend=None,
        slurm_runner=_sbatch_runner,
    )
    executor2.config = dc_replace(
        executor2.config,
        scenario_harness="aiperf_agentx",
        scenario_duration_s=3600,
        session_time_limit_s=14400,
        session_handover_lead_s=900,
    )
    meta_disagg = executor2.submit_sweep_plan(
        {"id": "disagg-1p2d-3600"},
        sweep_points=[{"point_id": "c64", "concurrency": 64}],
        runner_dir=runner_dir2,
        out_dir=tmp_path / "out-disagg-4h",
        deployment="disagg",
        disagg_spec={"ctx_instances": 1, "gen_instances": 2},
    )
    assert meta_disagg["execution_mode"] == "multistep"
    assert meta_disagg["preferred_wall_s"] == 9600
    assert meta_disagg["min_safe_wall_s"] == 7200
    assert meta_disagg["wall_s"] == 9600
    sbatch_text = (tmp_path / "out-disagg-4h" / "multistep.sbatch").read_text(encoding="utf-8")
    assert "#SBATCH --time=04:00:00" in sbatch_text
    assert "#SBATCH --time=02:00:00" not in sbatch_text
    _check_shell_syntax(sbatch_text, tmp_path, "disagg_4h_multistep.sbatch")


def test_resolve_job_wall_bounds_heavy_disagg_and_high_concurrency(tmp_path: Path) -> None:
    """Verify 3600s Disagg and c>=32 get 9600s/7200s bounds while low-concurrency Agg stays 6600s/5100s."""
    # 1. 1-point 3600s Disagg -> preferred >= 9600s, min_safe >= 7200s.
    chosen_d, pref_d, safe_d, adv_d = _resolve_job_wall_bounds(
        {"id": "disagg-1pt"},
        duration_s=3600,
        num_points=1,
        deployment="disagg",
    )
    assert (chosen_d, pref_d, safe_d) == (9600, 9600, 7200)
    assert adv_d == ""

    # 2. 1-point 3600s high-concurrency (c=64 and threshold c=32) -> preferred=9600s, min_safe=7200s.
    for conc in (32, 64):
        chosen_hi, pref_hi, safe_hi, _ = _resolve_job_wall_bounds(
            {"id": f"agg-c{conc}"},
            duration_s=3600,
            num_points=1,
            deployment="agg",
            max_concurrency=conc,
        )
        assert pref_hi >= 9600
        assert safe_hi >= 7200
        assert (chosen_hi, pref_hi, safe_hi) == (9600, 9600, 7200)

    # 3. 2-point 3600s Disagg scales linearly: 2*(3600+2400)+3600=15600, 2*(3600+1800)+1800=12600.
    chosen_2d, pref_2d, safe_2d, _ = _resolve_job_wall_bounds(
        {"id": "disagg-2pt"},
        duration_s=3600,
        num_points=2,
        deployment="disagg",
        max_concurrency=64,
    )
    assert (chosen_2d, pref_2d, safe_2d) == (15600, 15600, 12600)

    # 4. Low-concurrency Agg (c=4, c=16, or omitted) keeps original 6600s / 5100s bounds.
    for conc_lo in (4, 16, None):
        chosen_lo, pref_lo, safe_lo, _ = _resolve_job_wall_bounds(
            {"id": f"agg-lo-{conc_lo}"},
            duration_s=3600,
            num_points=1,
            deployment="agg",
            max_concurrency=conc_lo,
        )
        assert (chosen_lo, pref_lo, safe_lo) == (6600, 6600, 5100)

    # 5. Threading through submit_sweep_plan & submit_bench_candidate on MountedSharedSpoolExecutor.
    local_mount = tmp_path / "mnt"
    local_mount.mkdir()
    remote_prefix = "/cluster/shared/acct"
    remote_root = f"{remote_prefix}/perf-opt-v2"
    remote_spool = f"{remote_root}/spools/bench"
    cfg = RemoteSpoolConfig(
        lease_job_id="770099",
        remote_root=remote_root,
        spool_dir=remote_spool,
        storage_mode="shared_fs",
        gpus_per_node=4,
        scenario_harness="aiperf_agentx",
        scenario_duration_s=3600,
        session_time_limit_s=14400,
        session_handover_lead_s=900,
    )
    executor = MountedSharedSpoolExecutor(
        cfg,
        mount_map={remote_prefix: str(local_mount)},
        poll_interval_s=0.01,
    )
    runner_dir = tmp_path / "runner"
    runner_dir.mkdir()
    for name in ("launch_server.sh", "run_bench.sh", "run_profile.sh", "run_accuracy.sh"):
        p = runner_dir / name
        p.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
        p.chmod(0o755)

    meta_sweep_hi = executor.submit_sweep_plan(
        {"id": "sweep-c64"},
        sweep_points=[{"point_id": "c64", "concurrency": 64}],
        runner_dir=runner_dir,
        out_dir=tmp_path / "out_sweep_c64",
    )
    assert meta_sweep_hi["preferred_wall_s"] == 9600
    assert meta_sweep_hi["min_safe_wall_s"] == 7200
    assert meta_sweep_hi["wall_s"] == 9600

    meta_sweep_lo = executor.submit_sweep_plan(
        {"id": "sweep-c4"},
        sweep_points=[{"point_id": "c4", "concurrency": 4}],
        runner_dir=runner_dir,
        out_dir=tmp_path / "out_sweep_c4",
    )
    assert meta_sweep_lo["preferred_wall_s"] == 6600
    assert meta_sweep_lo["min_safe_wall_s"] == 5100
    assert meta_sweep_lo["wall_s"] == 6600

    meta_cand_hi = executor.submit_bench_candidate(
        {"id": "cand-c64"},
        commit_sha="deadbeef1234",
        runner_dir=runner_dir,
        out_dir=tmp_path / "out_cand_c64",
        concurrency=64,
    )
    assert meta_cand_hi["preferred_wall_s"] == 9600
    assert meta_cand_hi["min_safe_wall_s"] == 7200
    assert meta_cand_hi["wall_s"] == 9600

    meta_cand_lo = executor.submit_bench_candidate(
        {"id": "cand-c4"},
        commit_sha="deadbeef1234",
        runner_dir=runner_dir,
        out_dir=tmp_path / "out_cand_c4",
        concurrency=4,
    )
    assert meta_cand_lo["preferred_wall_s"] == 6600
    assert meta_cand_lo["min_safe_wall_s"] == 5100
    assert meta_cand_lo["wall_s"] == 6600


def test_done_receipt_written_on_bench_ok_survives_teardown_sigterm(tmp_path: Path) -> None:
    """Verify BENCH_OK=1 writes done receipt immediately and teardown SIGTERM cannot clobber rc=0."""
    import signal
    import socket

    spool_dir = tmp_path / "spool"
    spool_dir.mkdir(parents=True)
    workdir = tmp_path / "repo"
    workdir.mkdir()
    clean_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp_path)}

    def _wait_for_file(path: Path, timeout_s: float = 8.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if path.is_file():
                return
            time.sleep(0.05)
        raise AssertionError(f"timed out waiting for marker file {path}")

    # 1. Agg Main & Disagg Main & Gang Main all define write_done_receipt and invoke it on BENCH_OK=1.
    agg_plan = build_multinode_or_disagg_steps(
        job_id="agg-teardown-sigterm",
        container_image="/shared/images/runtime.sqsh",
        mounts=(),
        container_workdir=str(workdir),
        container_run_dir=str(tmp_path / "run-agg"),
        container_out_dir=str(tmp_path / "run-agg" / "out"),
        container_spool_dir=str(spool_dir),
        deployment="agg",
        total_gpus=8,
        gpus_per_node=4,
        base_config_yaml=yaml.safe_dump({"tensor_parallel_size": 8, "pipeline_parallel_size": 1}),
        bench_commands=["true"],
        ready_timeout_s=30,
        python_bin=sys.executable,
        token="tok-agg-td",
        env={},
    )
    disagg_plan = build_multinode_or_disagg_steps(
        job_id="disagg-teardown-sigterm",
        container_image="/shared/images/runtime.sqsh",
        mounts=(),
        container_workdir=str(workdir),
        container_run_dir=str(tmp_path / "run-disagg"),
        container_out_dir=str(tmp_path / "run-disagg" / "out"),
        container_spool_dir=str(spool_dir),
        deployment="disagg",
        gpus_per_node=4,
        disagg_spec={"ctx_instances": 1, "gen_instances": 2},
        bench_commands=["true"],
        ready_timeout_s=30,
        python_bin=sys.executable,
        token="tok-disagg-td",
        env={},
    )
    for label, script_text in (
        ("agg_main.sh", agg_plan.steps[1].command[-1]),
        ("disagg_main.sh", disagg_plan.steps[-1].command[-1]),
    ):
        _check_shell_syntax(script_text, tmp_path, label)
        assert "_DONE_RECEIPT_WRITTEN=0" in script_text
        assert "write_done_receipt()" in script_text
        assert "BENCH_OK=1\nwrite_done_receipt 0" in script_text

    # 2. Real bash execution: SIGTERM during post-BENCH_OK teardown MUST keep done rc=0, reason=exit.
    td_marker = tmp_path / "teardown_entered.flag"
    td_script = (
        agg_plan.steps[1]
        .command[-1]
        .replace("while true; do", "while true; do\n  break", 1)
        .replace(
            "BENCH_OK=1\nwrite_done_receipt 0",
            (
                "BENCH_OK=1\n"
                "write_done_receipt 0\n"
                f"touch {shlex.quote(str(td_marker))}\n"
                "sleep 10 &\n"
                "_TD_PID=$!\n"
                'wait "$_TD_PID" || true'
            ),
            1,
        )
    )
    proc = subprocess.Popen(
        ["bash", "-c", td_script],
        env={**clean_env, "PERFOPT_HEAD_NODE": "127.0.0.1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        _wait_for_file(td_marker)
        # Receipt must already exist with rc=0 BEFORE teardown completes!
        assert (spool_dir / "done" / "agg-teardown-sigterm.rc").read_text(
            encoding="utf-8"
        ).strip() == "0"
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    assert (spool_dir / "done" / "agg-teardown-sigterm.rc").read_text(
        encoding="utf-8"
    ).strip() == "0"
    td_done = json.loads(
        (spool_dir / "done" / "agg-teardown-sigterm.json").read_text(encoding="utf-8")
    )
    assert td_done["rc"] == 0
    assert td_done["reason"] == "exit"

    # 2b. Real bash execution on Disagg Main: SIGTERM while cleanup_main stops PROXY_PID
    #     still preserves rc=0, reason=exit (already written upon BENCH_OK=1).
    disagg_run = tmp_path / "run-disagg"
    (disagg_run / "endpoints").mkdir(parents=True, exist_ok=True)
    for ep_name in ("ctx_0.endpoint", "gen_0.endpoint", "gen_1.endpoint"):
        (disagg_run / "endpoints" / ep_name).write_text("127.0.0.1:8100\n", encoding="utf-8")
    disagg_fake_bin = tmp_path / "disagg-fake-bin"
    disagg_fake_bin.mkdir()
    (disagg_fake_bin / "trtllm-serve").write_text(
        "#!/usr/bin/env bash\ntrap '' TERM\nsleep 30\n", encoding="utf-8"
    )
    (disagg_fake_bin / "trtllm-serve").chmod(0o755)
    disagg_td_marker = tmp_path / "disagg_cleanup_entered.flag"
    disagg_td_script = (
        disagg_plan.steps[-1]
        .command[-1]
        .replace(
            "START_TS=$(date +%s)\nwhile true; do",
            "START_TS=$(date +%s)\nwhile true; do\n  break",
            1,
        )
        .replace(
            '  if [[ -n "${PROXY_PID:-}" ]] && kill -0 "${PROXY_PID}" 2>/dev/null; then',
            (
                '  if [[ -n "${PROXY_PID:-}" ]] && kill -0 "${PROXY_PID}" 2>/dev/null; then\n'
                f"    touch {shlex.quote(str(disagg_td_marker))}"
            ),
            1,
        )
    )
    assert str(disagg_td_marker) in disagg_td_script
    disagg_proc = subprocess.Popen(
        ["bash", "-c", disagg_td_script],
        env={
            "PATH": f"{disagg_fake_bin}:{clean_env['PATH']}",
            "HOME": str(tmp_path),
            "PERFOPT_HEAD_NODE": "127.0.0.1",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        _wait_for_file(disagg_td_marker)
        assert (spool_dir / "done" / "disagg-teardown-sigterm.rc").read_text(
            encoding="utf-8"
        ).strip() == "0"
        disagg_proc.send_signal(signal.SIGTERM)
        disagg_proc.wait(timeout=10)
    finally:
        if disagg_proc.poll() is None:
            os.killpg(disagg_proc.pid, signal.SIGKILL)
            disagg_proc.wait(timeout=5)
        else:
            try:
                os.killpg(disagg_proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    assert (spool_dir / "done" / "disagg-teardown-sigterm.rc").read_text(
        encoding="utf-8"
    ).strip() == "0"
    disagg_td_done = json.loads(
        (spool_dir / "done" / "disagg-teardown-sigterm.json").read_text(encoding="utf-8")
    )
    assert disagg_td_done["rc"] == 0
    assert disagg_td_done["reason"] == "exit"
    assert disagg_td_done["deployment"] == "disagg"

    # 3. Real bash execution: SIGTERM BEFORE bench_commands completes MUST still record rc=143, reason=error.
    pre_marker = tmp_path / "pre_bench.flag"
    pre_plan = build_multinode_or_disagg_steps(
        job_id="agg-prebench-sigterm",
        container_image="/shared/images/runtime.sqsh",
        mounts=(),
        container_workdir=str(workdir),
        container_run_dir=str(tmp_path / "run-pre"),
        container_out_dir=str(tmp_path / "run-pre" / "out"),
        container_spool_dir=str(spool_dir),
        deployment="agg",
        total_gpus=8,
        gpus_per_node=4,
        base_config_yaml=yaml.safe_dump({"tensor_parallel_size": 8, "pipeline_parallel_size": 1}),
        bench_commands=[f'touch {shlex.quote(str(pre_marker))}; sleep 10 & _W=$!; wait "$_W"'],
        ready_timeout_s=30,
        python_bin=sys.executable,
        token="tok-pre-sigterm",
        env={},
    )
    pre_script = (
        pre_plan.steps[1].command[-1].replace("while true; do", "while true; do\n  break", 1)
    )
    pre_proc = subprocess.Popen(
        ["bash", "-c", pre_script],
        env={**clean_env, "PERFOPT_HEAD_NODE": "127.0.0.1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        _wait_for_file(pre_marker)
        assert not (spool_dir / "done" / "agg-prebench-sigterm.rc").exists()
        pre_proc.send_signal(signal.SIGTERM)
        pre_proc.wait(timeout=10)
    finally:
        if pre_proc.poll() is None:
            os.killpg(pre_proc.pid, signal.SIGKILL)
            pre_proc.wait(timeout=5)
        else:
            try:
                os.killpg(pre_proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    assert pre_proc.returncode == 143
    assert (spool_dir / "done" / "agg-prebench-sigterm.rc").read_text(
        encoding="utf-8"
    ).strip() == "143"
    pre_done = json.loads(
        (spool_dir / "done" / "agg-prebench-sigterm.json").read_text(encoding="utf-8")
    )
    assert pre_done["rc"] == 143
    assert pre_done["reason"] == "error"

    # 4. Real bash execution on Gang Main: SIGTERM after BENCH_OK=1 keeps done rc=0, reason=exit.
    stage_compute_runtime(spool_dir)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        free_port = int(s.getsockname()[1])
    gang_run = tmp_path / "run-gang-td"
    gang_local_tmp = tmp_path / "gang-tmp"
    gang_local_tmp.mkdir()
    gang_fake_bin = tmp_path / "gang-fake-bin"
    gang_fake_bin.mkdir()
    (gang_fake_bin / "mpirun").write_text("#!/usr/bin/env bash\nsleep 30\n", encoding="utf-8")
    (gang_fake_bin / "mpirun").chmod(0o755)
    gang_plan = build_gang_job_script(
        job_id="gang-teardown-sigterm",
        container_workdir=str(workdir),
        container_run_dir=str(gang_run),
        container_out_dir=str(gang_run / "out"),
        container_spool_dir=str(spool_dir),
        deployment="agg",
        total_gpus=8,
        gpus_per_node=4,
        base_config_yaml=yaml.safe_dump({"tensor_parallel_size": 8, "pipeline_parallel_size": 1}),
        bench_commands=["true"],
        ready_timeout_s=30,
        python_bin=sys.executable,
        token="tok-gang-td",
        env={},
        py_rsh_port=free_port,
    )
    _check_shell_syntax(gang_plan.script, tmp_path, "gang_teardown_sigterm.sh")
    assert "  BENCH_OK=1\n  write_done_receipt 0" in gang_plan.script
    gang_run.mkdir(parents=True, exist_ok=True)
    tok_file = gang_run / "py_rsh.token"
    tok_file.write_text(gang_plan.py_rsh_token + "\n", encoding="utf-8")
    tok_file.chmod(0o600)
    (gang_run / "gang_ready").mkdir(parents=True, exist_ok=True)
    (gang_run / "gang_ready" / "node_1.ready").write_text("127.0.0.1\n", encoding="utf-8")

    gang_td_marker = tmp_path / "gang_teardown.flag"
    gang_td_script = gang_plan.script.replace(
        "  while true; do\n    _check_service_failures",
        "  while true; do\n    break\n    _check_service_failures",
        1,
    ).replace(
        "  BENCH_OK=1\n  write_done_receipt 0",
        (
            "  BENCH_OK=1\n"
            "  write_done_receipt 0\n"
            f"  touch {shlex.quote(str(gang_td_marker))}\n"
            "  sleep 10 &\n"
            "  _GTD_PID=$!\n"
            '  wait "$_GTD_PID" || true'
        ),
        1,
    )
    gang_proc = subprocess.Popen(
        ["bash", "-c", gang_td_script],
        env={
            "PATH": f"{gang_fake_bin}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "TMPDIR": str(gang_local_tmp),
            "MV2FLOW_JOB_NODE_RANK": "0",
            "MV2FLOW_JOB_NODES": "2",
            "MV2FLOW_JOB_HOSTS": "127.0.0.1,127.0.0.1",
            "MV2FLOW_JOB_MASTER": "127.0.0.1",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        _wait_for_file(gang_td_marker)
        assert (spool_dir / "done" / "gang-teardown-sigterm.rc").read_text(
            encoding="utf-8"
        ).strip() == "0"
        gang_proc.send_signal(signal.SIGTERM)
        gang_proc.wait(timeout=15)
    finally:
        if gang_proc.poll() is None:
            os.killpg(gang_proc.pid, signal.SIGKILL)
            gang_proc.wait(timeout=5)
        else:
            try:
                os.killpg(gang_proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    assert (spool_dir / "done" / "gang-teardown-sigterm.rc").read_text(
        encoding="utf-8"
    ).strip() == "0"
    gang_done = json.loads(
        (spool_dir / "done" / "gang-teardown-sigterm.json").read_text(encoding="utf-8")
    )
    assert gang_done["rc"] == 0
    assert gang_done["reason"] == "exit"
    assert gang_done["execution_mode"] == "gang"


def test_stage_source_commit_concurrent_dedup_and_stale_tmp_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """4 concurrent threads staging the same commit trigger exactly 1 git archive and 0 duplicates."""
    from agent_flow.workflows.perf_optimize_v2.execution import remote_spool as rs_mod

    repo = tmp_path / "repo"
    _init_git_repo(repo)
    base_sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    (repo / "tensorrt_llm" / "feature.py").write_text("VALUE = 42\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "feat"], check=True)
    cand_sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    short_sha = cand_sha[:12]

    local_mount = tmp_path / "mnt"
    remote_prefix = "/cluster/shared/acct"
    remote_root = f"{remote_prefix}/perf-opt-v2"
    remote_spool = f"{remote_root}/spools/bench"
    remote_base = f"{remote_prefix}/TensorRT-LLM"
    remote_stage = f"{remote_root}/stage"

    local_base = local_mount / "TensorRT-LLM"
    (local_base / "tensorrt_llm").mkdir(parents=True)
    (local_base / ".staged_commit_sha").write_text(f"{base_sha}\n", encoding="utf-8")

    local_stage = local_mount / "perf-opt-v2" / "stage"
    local_stage.mkdir(parents=True)

    # Plant one stale (>600s old) tmp dir and one fresh tmp dir for cand_sha.
    stale_tmp = local_stage / f".src-{short_sha}.stale001.tmp"
    stale_tmp.mkdir()
    (stale_tmp / "junk.txt").write_text("stale\n", encoding="utf-8")
    old_ts = time.time() - 3600.0
    os.utime(stale_tmp, (old_ts, old_ts))

    fresh_tmp = local_stage / f".src-{short_sha}.fresh001.tmp"
    fresh_tmp.mkdir()

    cfg = RemoteSpoolConfig(
        lease_job_id="770091",
        remote_root=remote_root,
        spool_dir=remote_spool,
        storage_mode="shared_fs",
        mounts=(
            f"{remote_base}:/workspace/TensorRT-LLM",
            f"{remote_stage}:/mnt/stage",
            f"{remote_spool}:{remote_spool}",
        ),
        active_src_remote_dir=remote_base,
        mount_map={remote_prefix: str(local_mount)},
    )
    executor = MountedSharedSpoolExecutor(cfg)

    archive_calls = 0
    tar_calls = 0
    count_lock = threading.Lock()
    real_run = subprocess.run

    def _counting_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal archive_calls, tar_calls
        if isinstance(cmd, (list, tuple)) and cmd:
            if str(cmd[0]) == "git" and "archive" in [str(x) for x in cmd]:
                with count_lock:
                    archive_calls += 1
                time.sleep(0.05)
            elif str(cmd[0]) == "tar":
                with count_lock:
                    tar_calls += 1
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(rs_mod.subprocess, "run", _counting_run)

    # 1. Concurrent 4-thread deferred staging: exactly 1 git archive, 0 tar -xzf, stale tmp removed.
    barrier = threading.Barrier(4)
    results: list[str] = []
    errors: list[BaseException] = []

    def _worker_deferred() -> None:
        try:
            barrier.wait(timeout=5.0)
            res = executor.stage_source_commit(repo, cand_sha, defer_unpack_to_compute=True)
            results.append(res)
        except BaseException as exc:  # pragma: no cover - diagnostic capture
            errors.append(exc)

    threads = [threading.Thread(target=_worker_deferred) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)

    assert not errors
    assert len(results) == 4
    assert set(results) == {f"{remote_stage}/{short_sha}"}
    assert archive_calls == 1
    assert tar_calls == 0
    assert not (local_stage / short_sha).exists()
    assert (local_stage / f"delta-{short_sha}.tar.gz").is_file()
    assert (local_stage / f"delta-{short_sha}.json").is_file()
    assert not stale_tmp.exists()
    assert fresh_tmp.exists()

    # 2. Concurrent 4-thread immediate local unpack on a fresh commit: exactly 1 archive + 1 tar.
    (repo / "tensorrt_llm" / "feature2.py").write_text("VALUE = 99\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "feat2"], check=True)
    cand_sha_2 = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    archive_calls = 0
    tar_calls = 0
    results_local: list[str] = []
    barrier2 = threading.Barrier(4)

    def _worker_local() -> None:
        try:
            barrier2.wait(timeout=5.0)
            res = executor.stage_source_commit(repo, cand_sha_2, defer_unpack_to_compute=False)
            results_local.append(res)
        except BaseException as exc:  # pragma: no cover - diagnostic capture
            errors.append(exc)

    threads2 = [threading.Thread(target=_worker_local) for _ in range(4)]
    for t in threads2:
        t.start()
    for t in threads2:
        t.join(timeout=15.0)

    assert not errors
    assert len(results_local) == 4
    assert set(results_local) == {f"{remote_stage}/{cand_sha_2[:12]}"}
    assert archive_calls == 1
    assert tar_calls <= 1
    assert (local_stage / cand_sha_2[:12] / ".staged_commit_sha").read_text(
        encoding="utf-8"
    ).strip() == cand_sha_2


def test_stage_source_commit_deferred_delta_and_full_compute_node_unpack(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify deferred delta overlay + full archive VM staging and real compute-node unpack + provenance."""
    from agent_flow.workflows.perf_optimize_v2.execution import remote_spool as rs_mod

    # 1. Build a local git repo with baseline commit + candidate commit (add, modify, delete).
    repo = tmp_path / "cand_repo"
    _init_git_repo(repo)
    (repo / "tensorrt_llm" / "__init__.py").write_text(
        'SOURCE_TAG = "baseline_init"\n', encoding="utf-8"
    )
    (repo / "tensorrt_llm" / "keep_mod.py").write_text("VAL = 'base'\n", encoding="utf-8")
    (repo / "tensorrt_llm" / "obsolete_mod.py").write_text("LEGACY = True\n", encoding="utf-8")
    (repo / "tensorrt_llm" / "untouched.py").write_text("UNTOUCHED = 123\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "baseline"], check=True)
    base_sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    # Candidate edits keep_mod.py, adds new_pkg/fast_op.py, deletes obsolete_mod.py,
    # while leaving tensorrt_llm/__init__.py untouched!
    (repo / "tensorrt_llm" / "keep_mod.py").write_text("VAL = 'optimized'\n", encoding="utf-8")
    (repo / "tensorrt_llm" / "new_pkg").mkdir(parents=True)
    (repo / "tensorrt_llm" / "new_pkg" / "fast_op.py").write_text("FAST = 7\n", encoding="utf-8")
    (repo / "tensorrt_llm" / "obsolete_mod.py").unlink()
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "candidate"], check=True)
    cand_sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    short_sha = cand_sha[:12]

    # 2. Build a realistic compiled baseline directory matching base_sha (host-direct for real execution).
    host_root = tmp_path / "cluster_root"
    base_dir = host_root / "TensorRT-LLM"
    (base_dir / "tensorrt_llm" / "libs").mkdir(parents=True)
    (base_dir / "tensorrt_llm" / "__init__.py").write_text(
        'SOURCE_TAG = "baseline_init"\n', encoding="utf-8"
    )
    (base_dir / "tensorrt_llm" / "keep_mod.py").write_text("VAL = 'base'\n", encoding="utf-8")
    (base_dir / "tensorrt_llm" / "obsolete_mod.py").write_text("LEGACY = True\n", encoding="utf-8")
    (base_dir / "tensorrt_llm" / "untouched.py").write_text("UNTOUCHED = 123\n", encoding="utf-8")
    (base_dir / "tensorrt_llm" / "libs" / "libtensorrt_llm.so").write_bytes(b"ELF-LIB-DELTA")
    (base_dir / "tensorrt_llm" / "bindings.cpython-312-x86_64-linux-gnu.so").write_bytes(
        b"ELF-BIND-DELTA"
    )
    (base_dir / ".staged_commit_sha").write_text(f"{base_sha}\n", encoding="utf-8")

    work_root = host_root / "perf-opt-v2"
    spool_dir = work_root / "spools" / "bench"
    stage_dir = work_root / "stage"

    cfg = RemoteSpoolConfig(
        lease_job_id="770092",
        remote_root=str(work_root),
        spool_dir=str(spool_dir),
        storage_mode="shared_fs",
        python=sys.executable,
        container_image="docker://nvcr.io/nvidia/tensorrt-llm/release:latest",
        active_src_remote_dir=str(base_dir),
        mounts=(),
    )
    executor = MountedSharedSpoolExecutor(cfg)

    # Simulate FUSE/SSHFS mount detection with 0 watchers -> must auto-defer without VM tar -xzf!
    monkeypatch.setattr(rs_mod, "_is_network_or_fuse_mount", lambda _p: True)

    staged_dir = executor.stage_source_commit(repo, cand_sha)
    assert staged_dir == str(stage_dir / short_sha)
    target_path = Path(staged_dir)
    assert not target_path.exists()  # Never unpacked on VM!
    assert (stage_dir / f"delta-{short_sha}.tar.gz").is_file()
    assert not (stage_dir / f"src-{short_sha}.tar.gz").exists()
    delta_meta = json.loads((stage_dir / f"delta-{short_sha}.json").read_text(encoding="utf-8"))
    assert delta_meta["mode"] == "delta"
    assert delta_meta["commit_sha"] == cand_sha
    assert delta_meta["base_commit_sha"] == base_sha
    assert sorted(delta_meta["changed_files"]) == [
        "tensorrt_llm/keep_mod.py",
        "tensorrt_llm/new_pkg/fast_op.py",
    ]
    assert delta_meta["deleted_files"] == ["tensorrt_llm/obsolete_mod.py"]
    assert executor._resolve_container_repo_workdir(staged_dir) == staged_dir

    # Verify standard, gang, and multistep scripts inject compute-node unpack BEFORE `cd <target>`.
    runner_dir = tmp_path / "runner"
    runner_dir.mkdir()
    for name in ("launch_server.sh", "run_bench.sh", "run_accuracy.sh", "run_profile.sh"):
        p = runner_dir / name
        p.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        p.chmod(0o755)
    base_cfg_file = tmp_path / "base_cfg.yaml"
    base_cfg_file.write_text("tensor_parallel_size: 4\n", encoding="utf-8")

    std_meta = executor.submit_bench_candidate(
        {"id": "delta-std"},
        commit_sha=cand_sha,
        runner_dir=runner_dir,
        base_config_path=base_cfg_file,
        out_dir=tmp_path / "std_out",
        repo_path=repo,
    )
    std_script = (spool_dir / "pending" / f"{std_meta['job_id']}.sh").read_text(encoding="utf-8")
    _check_shell_syntax(std_script, tmp_path, "deferred_std.sh")
    assert "_PERFOPT_STAGE_MARKER=" in std_script
    assert std_script.index("_PERFOPT_STAGE_MARKER=") < std_script.index(
        f"cd {shlex.quote(staged_dir)} || exit 1"
    )

    unpack_lines = executor._compute_stage_unpack_lines_for(staged_dir, commit_sha=cand_sha)
    assert unpack_lines
    gang_plan = build_gang_job_script(
        job_id="delta-gang",
        container_workdir=staged_dir,
        container_run_dir=str(work_root / "runs" / "delta-gang"),
        container_out_dir=str(work_root / "runs" / "delta-gang" / "out"),
        container_spool_dir=str(spool_dir),
        deployment="agg",
        total_gpus=8,
        gpus_per_node=4,
        base_config_yaml="tensor_parallel_size: 8\n",
        python_bin=sys.executable,
        commit_sha=cand_sha,
        stage_unpack_lines=unpack_lines,
    )
    _check_shell_syntax(gang_plan.script, tmp_path, "deferred_gang.sh")
    assert gang_plan.script.index("_PERFOPT_STAGE_MARKER=") < gang_plan.script.index(
        f"cd {shlex.quote(staged_dir)} || exit 1"
    )

    ms_plan = build_multinode_or_disagg_steps(
        job_id="delta-ms",
        container_image="docker://nvcr.io/nvidia/tensorrt-llm/release:latest",
        mounts=(),
        container_workdir=staged_dir,
        container_run_dir=str(work_root / "runs" / "delta-ms"),
        container_out_dir=str(work_root / "runs" / "delta-ms" / "out"),
        container_spool_dir=str(spool_dir),
        deployment="agg",
        total_gpus=8,
        gpus_per_node=4,
        base_config_yaml="tensor_parallel_size: 8\n",
        python_bin=sys.executable,
        commit_sha=cand_sha,
        stage_unpack_lines=unpack_lines,
        step_container_workdir=str(base_dir),
    )
    for step in ms_plan.steps:
        assert step.container_workdir == str(base_dir)
        step_script = step.command[2]
        assert step_script.index("_PERFOPT_STAGE_MARKER=") < step_script.index(
            f"cd {shlex.quote(staged_dir)} || exit 1"
        )

    # 3. Execute _render_compute_stage_unpack_lines() + provenance probe in a real bash subprocess!
    probe_out = tmp_path / "delta_probe_out"
    probe_cmd = executor._provenance_probe_command(
        str(probe_out),
        commit_sha=cand_sha,
        repo_dir=staged_dir,
    )
    env_exports = _render_env_exports_with_pythonpath(
        {"PYTHONPATH": str(base_dir)},
        prepend_pythonpath=staged_dir,
    )
    verify_py = (
        "import os, pathlib, tensorrt_llm; "
        "import tensorrt_llm.keep_mod as km; "
        "import tensorrt_llm.new_pkg.fast_op as fast_mod; "
        "import tensorrt_llm.untouched as ut; "
        "assert km.VAL == 'optimized'; "
        "assert fast_mod.FAST == 7; "
        "assert ut.UNTOUCHED == 123; "
        f"assert os.path.realpath(tensorrt_llm.__file__).startswith(os.path.realpath({staged_dir!r})); "
        "so = pathlib.Path(tensorrt_llm.__file__).parent / 'libs' / 'libtensorrt_llm.so'; "
        "assert so.read_bytes() == b'ELF-LIB-DELTA'; "
        "bind = pathlib.Path(tensorrt_llm.__file__).parent / 'bindings.cpython-312-x86_64-linux-gnu.so'; "
        "assert bind.read_bytes() == b'ELF-BIND-DELTA'"
    )
    compute_script = "\n".join(
        [
            "set -euo pipefail",
            *unpack_lines,
            f"cd {shlex.quote(staged_dir)} || exit 1",
            *env_exports,
            probe_cmd,
            f"{shlex.quote(sys.executable)} -c {shlex.quote(verify_py)}",
        ]
    )
    run_proc = subprocess.run(
        ["bash", "-c", compute_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_proc.returncode == 0, f"delta compute unpack failed: {run_proc.stderr}"

    assert target_path.is_dir()
    assert (target_path / ".staged_commit_sha").read_text(encoding="utf-8").strip() == cand_sha
    assert not (target_path / "tensorrt_llm" / "obsolete_mod.py").exists()
    assert not (target_path / "tensorrt_llm" / "__init__.py").is_symlink()
    assert (target_path / "tensorrt_llm" / "libs").is_symlink()
    assert (target_path / "tensorrt_llm" / "untouched.py").is_symlink()
    prov = json.loads((probe_out / "provenance.json").read_text(encoding="utf-8"))
    assert prov["ok"] is True
    assert prov["staged_commit_sha"] == cand_sha
    assert prov["origin"].startswith(os.path.realpath(staged_dir))

    # Idempotent 0s skip: deleting delta tar and re-running unpack lines still exits 0!
    (stage_dir / f"delta-{short_sha}.tar.gz").unlink()
    recheck = subprocess.run(
        ["bash", "-c", "\n".join(["set -euo pipefail", *unpack_lines])],
        capture_output=True,
        text=True,
        check=False,
    )
    assert recheck.returncode == 0, recheck.stderr

    # 4. Full single-file archive fallback (when baseline commit is unknown).
    (base_dir / ".staged_commit_sha").unlink()
    (repo / "tensorrt_llm" / "keep_mod.py").write_text("VAL = 'full_tarball'\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "cand_full"], check=True)
    full_cand_sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    full_short = full_cand_sha[:12]

    staged_full = executor.stage_source_commit(repo, full_cand_sha, defer_unpack_to_compute=True)
    assert staged_full == str(stage_dir / full_short)
    assert not Path(staged_full).exists()
    assert (stage_dir / f"src-{full_short}.tar.gz").is_file()
    assert (stage_dir / f"src-{full_short}.manifest.json").is_file()
    assert not (stage_dir / f"delta-{full_short}.tar.gz").exists()

    full_unpack_lines = executor._compute_stage_unpack_lines_for(
        staged_full,
        commit_sha=full_cand_sha,
    )
    full_probe_out = tmp_path / "full_probe_out"
    full_compute_script = "\n".join(
        [
            "set -euo pipefail",
            *full_unpack_lines,
            f"cd {shlex.quote(staged_full)} || exit 1",
            *_render_env_exports_with_pythonpath(
                {"PYTHONPATH": str(base_dir)},
                prepend_pythonpath=staged_full,
            ),
            executor._provenance_probe_command(
                str(full_probe_out),
                commit_sha=full_cand_sha,
                repo_dir=staged_full,
            ),
        ]
    )
    full_proc = subprocess.run(
        ["bash", "-c", full_compute_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert full_proc.returncode == 0, f"full compute unpack failed: {full_proc.stderr}"
    assert (Path(staged_full) / ".staged_commit_sha").read_text(
        encoding="utf-8"
    ).strip() == full_cand_sha
    assert "full_tarball" in (Path(staged_full) / "tensorrt_llm" / "keep_mod.py").read_text(
        encoding="utf-8"
    )
    assert (Path(staged_full) / "tensorrt_llm" / "libs").is_symlink()
    full_prov = json.loads((full_probe_out / "provenance.json").read_text(encoding="utf-8"))
    assert full_prov["ok"] is True
    assert full_prov["staged_commit_sha"] == full_cand_sha


def test_topology_worlds_subnode_packing_and_harness_driver_integration(tmp_path: Path) -> None:
    """Verify plan_world_layout integration, sub-node GPU packing, and harness_driver.py dispatch."""
    # 1. MultiStep sub-node packing: 2x TP2 Disagg on a single 4-GPU node -> nodes=1, overlap=True!
    ms_packed = build_multinode_or_disagg_steps(
        job_id="ms-subnode-pack",
        container_image="/shared/images/runtime.sqsh",
        mounts=("/shared:/shared",),
        container_workdir="/workspace/TensorRT-LLM",
        container_run_dir="/shared/runs/ms-subnode-pack",
        container_out_dir="/shared/runs/ms-subnode-pack/out",
        container_spool_dir="/shared/spools/main",
        deployment="disagg",
        gpus_per_node=4,
        disagg_spec={"ctx_instances": 1, "ctx_gpus": 2, "gen_instances": 1, "gen_gpus": 2},
        use_harness_driver=True,
    )
    assert ms_packed.nodes == 1
    assert ms_packed.total_gpus == 4
    assert len(ms_packed.worlds) == 2
    assert ms_packed.worlds[0].node == 0 and ms_packed.worlds[0].devices == (0, 1)
    assert ms_packed.worlds[1].node == 0 and ms_packed.worlds[1].devices == (2, 3)
    assert ms_packed.steps[0].relative == 0 and ms_packed.steps[0].overlap is True
    assert ms_packed.steps[1].relative == 0 and ms_packed.steps[1].overlap is True
    assert "config/harness_driver_spec.json" in ms_packed.staged_files
    ms_main = ms_packed.steps[-1].command[-1]
    _check_shell_syntax(ms_main, tmp_path, "ms_packed_driver_main.sh")
    assert "_compute/harness_driver.py" in ms_main
    assert "--mode disagg" in ms_main
    assert "exec " in ms_main

    # 2. Gang sub-node packing: 2x TP2 on 1x 4-GPU node slices CUDA_VISIBLE_DEVICES disjointly.
    gang_packed = build_gang_job_script(
        job_id="gang-subnode-pack",
        container_workdir="/workspace/TensorRT-LLM",
        container_run_dir="/shared/runs/gang-subnode-pack",
        container_out_dir="/shared/runs/gang-subnode-pack/out",
        container_spool_dir="/shared/spools/main",
        deployment="disagg",
        gpus_per_node=4,
        disagg_spec={"ctx_instances": 1, "ctx_gpus": 2, "gen_instances": 1, "gen_gpus": 2},
        use_harness_driver=True,
    )
    assert gang_packed.nodes == 1
    assert gang_packed.total_gpus == 4
    assert len(gang_packed.worlds) == 2
    assert gang_packed.worlds[0].devices == (0, 1)
    assert gang_packed.worlds[1].devices == (2, 3)
    assert "config/harness_driver_spec.json" in gang_packed.staged_files
    _check_shell_syntax(gang_packed.script, tmp_path, "gang_packed_driver.sh")
    assert "EXTRA_SVC_PIDS" in gang_packed.script
    assert "_compute/harness_driver.py" in gang_packed.script

    # 3. Illegal cross-node TP6 on 4-GPU node raises ValueError in both MultiStep and Gang.
    with pytest.raises(ValueError, match="multiple of 4"):
        build_multinode_or_disagg_steps(
            job_id="ms-bad-tp6",
            container_image="/shared/images/runtime.sqsh",
            mounts=(),
            container_workdir="/workspace/TensorRT-LLM",
            container_run_dir="/shared/runs/ms-bad-tp6",
            container_out_dir="/shared/runs/ms-bad-tp6/out",
            container_spool_dir="/shared/spools/main",
            deployment="agg",
            total_gpus=6,
            gpus_per_node=4,
        )

    # 4. Runtime auto-prefer dispatch: when _compute/harness_driver.py & harness_driver_spec.json
    #    are both staged on disk, default (use_harness_driver=None) executes harness_driver.py!
    import http.server
    import threading

    spool_dir = tmp_path / "spool"
    stage_compute_runtime(spool_dir)
    workdir = tmp_path / "repo"
    workdir.mkdir()
    run_dir = tmp_path / "run-auto-drv"
    out_dir = run_dir / "out"

    class _HealthHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002
            del fmt, args

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HealthHandler)
    port = int(srv.server_address[1])
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    try:
        auto_plan = build_multinode_or_disagg_steps(
            job_id="agg-auto-drv",
            container_image="/shared/images/runtime.sqsh",
            mounts=(),
            container_workdir=str(workdir),
            container_run_dir=str(run_dir),
            container_out_dir=str(out_dir),
            container_spool_dir=str(spool_dir),
            deployment="agg",
            total_gpus=8,
            gpus_per_node=4,
            server_port=port,
            base_config_yaml=yaml.safe_dump(
                {"tensor_parallel_size": 8, "pipeline_parallel_size": 1}
            ),
            bench_commands=["true"],
            ready_timeout_s=30,
            python_bin=sys.executable,
            token="tok-auto-drv",
            env={},
        )
        # Stage harness_driver_spec.json and endpoint file (as _submit_multistep_remote_job does).
        spec_dst = run_dir / "config" / "harness_driver_spec.json"
        spec_dst.parent.mkdir(parents=True, exist_ok=True)
        spec_dst.write_bytes(auto_plan.staged_files["config/harness_driver_spec.json"])
        ep_dst = run_dir / "endpoints" / "agg_server.endpoint"
        ep_dst.parent.mkdir(parents=True, exist_ok=True)
        ep_dst.write_text(f"127.0.0.1:{port}\n", encoding="utf-8")

        res = subprocess.run(
            ["bash", "-c", auto_plan.steps[1].command[-1]],
            env={
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(tmp_path),
                "PERFOPT_HEAD_NODE": "127.0.0.1",
            },
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        assert "PERFOPT_HARNESS_DRIVER" in res.stdout
        assert (spool_dir / "done" / "agg-auto-drv.rc").read_text(encoding="utf-8").strip() == "0"
    finally:
        srv.shutdown()
        srv.server_close()


def test_mounted_spool_poll_job_reaps_orphaned_running_and_preserves_live_watcher_jobs(
    tmp_path: Path,
) -> None:
    """poll_job reaps stale running/<id>.{sh,json} with dead watchers (rc=137) but never kills live jobs."""
    local_root = tmp_path / "mnt-site"
    remote_root = "/shared/site-a/perf-opt"
    remote_spool = f"{remote_root}/spools/bench"
    local_spool = local_root / "spools" / "bench"
    for sub in ("pending", "running", "done", "logs", "watchers"):
        (local_spool / sub).mkdir(parents=True, exist_ok=True)

    cfg = RemoteSpoolConfig(
        lease_job_id="44001",
        remote_root=remote_root,
        spool_dir=remote_spool,
        gpus_per_node=4,
        storage_mode="shared_fs",
        mount_map={remote_root: str(local_root)},
    )
    mapper = MountPathMapper(((remote_root, str(local_root)),))
    with pytest.raises(ValueError, match="orphan_running_grace_s"):
        MountedSharedSpoolExecutor(cfg, mount_map=mapper, orphan_running_grace_s=-1.0)
    with pytest.raises(ValueError, match="orphan_reap_min_strikes"):
        MountedSharedSpoolExecutor(cfg, mount_map=mapper, orphan_reap_min_strikes=0)

    executor = MountedSharedSpoolExecutor(cfg, mount_map=mapper, spool_dir=remote_spool)
    assert executor.orphan_running_grace_s == pytest.approx(900.0)
    assert executor.orphan_watcher_stale_s == pytest.approx(900.0)
    assert executor.orphan_reap_min_strikes == 3

    now = 500_000.0

    # 1. Orphaned running job whose watcher heartbeat & mtime expired >900s ago AND running mtime >900s ago
    #    -> auto-reaped after 3 consecutive strikes with done=True, rc=137, reason="orphaned_running_lease_lost"!
    orphan_sh = local_spool / "running" / "orphan-job.sh"
    orphan_json = local_spool / "running" / "orphan-job.json"
    orphan_sh.write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-orphan-1 wall=1800\necho orphan\n",
        encoding="utf-8",
    )
    orphan_json.write_text(
        json.dumps(
            {
                "name": "orphan-job",
                "watcher": "dead-node-9001",
                "host": "node-09",
                "slurm_job": "9001",
                "started_epoch": now - 1500.0,
                "token": "tok-orphan-1",
            }
        ),
        encoding="utf-8",
    )
    os.utime(orphan_sh, (now - 1200.0, now - 1200.0))
    os.utime(orphan_json, (now - 1200.0, now - 1200.0))

    # Dead watcher (stale heartbeat AND mtime > 900s ago) still mentioning orphan-job in its stale snapshot.
    dead_watcher = local_spool / "watchers" / "dead-node-9001.json"
    dead_watcher.write_text(
        json.dumps(
            {
                "watcher": "dead-node-9001",
                "slurm_job": "9001",
                "alive_epoch": now - 1200.0,
                "devices": ["0", "1", "2", "3"],
                "free": [],
                "running": [{"name": "orphan-job", "gpus": 4, "devices": ["0", "1", "2", "3"]}],
            }
        ),
        encoding="utf-8",
    )
    os.utime(dead_watcher, (now - 1200.0, now - 1200.0))

    # Young running job (< 900s grace) must NOT be reaped even with dead watcher across 4 polls!
    young_sh = local_spool / "running" / "young-job.sh"
    young_json = local_spool / "running" / "young-job.json"
    young_sh.write_text("#!/bin/bash\necho young\n", encoding="utf-8")
    young_json.write_text(
        json.dumps(
            {"name": "young-job", "watcher": "dead-node-9001", "started_epoch": now - 450.0}
        ),
        encoding="utf-8",
    )
    os.utime(young_sh, (now - 450.0, now - 450.0))
    os.utime(young_json, (now - 450.0, now - 450.0))
    for i in range(4):
        young_polled = executor.poll_job(None, "young-job", now=now + i)
        assert young_polled.done is False
    assert young_sh.is_file()
    assert not (local_spool / "done" / "young-job.rc").exists()

    # Poll orphan-job: strikes 1 and 2 defer reaping; strike 3 reaps cleanly!
    strike1 = executor.poll_job(None, "orphan-job", now=now)
    assert strike1.done is False
    assert orphan_sh.is_file()
    assert not (local_spool / "done" / "orphan-job.rc").exists()
    strike2 = executor.poll_job(None, "orphan-job", now=now + 1.0)
    assert strike2.done is False
    assert orphan_sh.is_file()
    assert not (local_spool / "done" / "orphan-job.rc").exists()

    orphan_polled = executor.poll_job(None, "orphan-job", now=now + 2.0)
    assert isinstance(orphan_polled, JobPollResult)
    assert orphan_polled.done is True
    assert orphan_polled.rc == 137
    assert getattr(orphan_polled, "reason", "") == "orphaned_running_lease_lost"
    assert getattr(orphan_polled, "session_lost", False) is True
    assert not orphan_sh.exists()
    assert not orphan_json.exists()
    assert (local_spool / "done" / "orphan-job.rc").read_text(encoding="utf-8").strip() == "137"
    done_rec = json.loads((local_spool / "done" / "orphan-job.json").read_text(encoding="utf-8"))
    assert done_rec["name"] == "orphan-job"
    assert done_rec["rc"] == 137
    assert done_rec["reason"] == "orphaned_running_lease_lost"
    assert done_rec["token"] == "tok-orphan-1"

    # Subsequent poll reads persisted done/ receipt cleanly with identical verdict.
    orphan_repoll = executor.poll_job(None, "orphan-job", now=now + 10.0)
    assert orphan_repoll.done is True
    assert orphan_repoll.rc == 137
    assert getattr(orphan_repoll, "reason", "") == "orphaned_running_lease_lost"

    # 2. Control case (anti-false-kill): live watcher heartbeating & running live-job for 1800s
    #    MUST strictly return done=False and NEVER touch running/ or write done/.
    live_sh = local_spool / "running" / "live-job.sh"
    live_json = local_spool / "running" / "live-job.json"
    live_sh.write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-live wall=7200\nsleep 3600\n", encoding="utf-8"
    )
    live_json.write_text(
        json.dumps(
            {
                "name": "live-job",
                "watcher": "live-node-9002",
                "host": "node-02",
                "slurm_job": "9002",
                "started_epoch": now - 1800.0,
                "token": "tok-live",
            }
        ),
        encoding="utf-8",
    )
    os.utime(live_sh, (now - 1800.0, now - 1800.0))
    os.utime(live_json, (now - 1800.0, now - 1800.0))
    live_watcher = local_spool / "watchers" / "live-node-9002.json"
    live_watcher.write_text(
        json.dumps(
            {
                "watcher": "live-node-9002",
                "slurm_job": "9002",
                "alive_epoch": now - 15.0,
                "devices": ["0", "1", "2", "3"],
                "free": [],
                "running": [{"name": "live-job", "gpus": 4, "devices": ["0", "1", "2", "3"]}],
            }
        ),
        encoding="utf-8",
    )
    os.utime(live_watcher, (now - 15.0, now - 15.0))

    for i in range(4):
        live_polled = executor.poll_job(None, "live-job", now=now + i)
        assert live_polled.done is False
    assert live_sh.is_file()
    assert live_json.is_file()
    assert not (local_spool / "done" / "live-job.rc").exists()

    # 3. Gang job member (.node1) active on a live peer watcher also protects running/live-gang.{sh,json}!
    gang_sh = local_spool / "running" / "live-gang.sh"
    gang_json = local_spool / "running" / "live-gang.json"
    gang_sh.write_text("#!/bin/bash\necho gang\n", encoding="utf-8")
    gang_json.write_text(
        json.dumps({"name": "live-gang", "watcher": "lead-gone", "started_epoch": now - 1800.0}),
        encoding="utf-8",
    )
    os.utime(gang_sh, (now - 1800.0, now - 1800.0))
    os.utime(gang_json, (now - 1800.0, now - 1800.0))
    gang_watcher = local_spool / "watchers" / "live-node-9003.json"
    gang_watcher.write_text(
        json.dumps(
            {
                "watcher": "live-node-9003",
                "slurm_job": "9003",
                "alive_epoch": now - 20.0,
                "devices": ["0", "1", "2", "3"],
                "free": [],
                "running": [{"name": "live-gang.node1", "gpus": 4}],
            }
        ),
        encoding="utf-8",
    )
    os.utime(gang_watcher, (now - 20.0, now - 20.0))
    for i in range(4):
        gang_polled = executor.poll_job(None, "live-gang", now=now + i)
        assert gang_polled.done is False
    assert gang_sh.is_file()
    assert not (local_spool / "done" / "live-gang.rc").exists()


def test_poll_job_and_reap_orphaned_running_job_handle_mount_eio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """poll_job, reap_orphaned_running_job, and reconcile_orphaned_pending handle EIO safely."""
    local_root = tmp_path / "mnt-eio"
    remote_root = "/shared/eio/perf-opt"
    remote_spool = f"{remote_root}/spools/bench"
    local_spool = local_root / "spools" / "bench"
    for sub in ("pending", "running", "done", "logs", "cancel", "watchers"):
        (local_spool / sub).mkdir(parents=True, exist_ok=True)

    mapper = MountPathMapper(((remote_root, str(local_root)),))
    cfg = RemoteSpoolConfig(
        lease_job_id="10099",
        remote_root=remote_root,
        spool_dir=remote_spool,
        gpus_per_node=4,
        storage_mode="shared_fs",
        mount_map={remote_root: str(local_root)},
    )
    executor = MountedSharedSpoolExecutor(cfg, mount_map=mapper, spool_dir=remote_spool)
    now = 600_000.0

    # Stage an aged running job + watcher so we also verify EIO on watcher read never false-reaps!
    run_sh = local_spool / "running" / "job-eio.sh"
    run_json = local_spool / "running" / "job-eio.json"
    watcher_file = local_spool / "watchers" / "node-01.json"
    run_sh.write_text("#!/bin/bash\nsleep 60\n", encoding="utf-8")
    run_json.write_text(
        json.dumps({"name": "job-eio", "watcher": "node-01", "started_epoch": now - 1200.0}),
        encoding="utf-8",
    )
    watcher_file.write_text(
        json.dumps(
            {
                "watcher": "node-01",
                "slurm_job": "10099",
                "alive_epoch": now - 5.0,
                "running": [{"name": "job-eio", "gpus": 4}],
            }
        ),
        encoding="utf-8",
    )
    os.utime(run_sh, (now - 1200.0, now - 1200.0))
    os.utime(run_json, (now - 1200.0, now - 1200.0))
    os.utime(watcher_file, (now - 5.0, now - 5.0))

    # 1. EIO during watcher read_text inside reap_orphaned_running_job must return None (never reap!).
    orig_read_text = Path.read_text

    def _eio_watcher_read(self: Path, *args: Any, **kwargs: Any) -> str:
        if self == watcher_file:
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return orig_read_text(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "read_text", _eio_watcher_read)
        assert reap_orphaned_running_job(local_spool, "job-eio", now=now) is None
        res = executor.poll_job(None, "job-eio", now=now)
        assert res.done is False
        assert run_sh.is_file()
        assert not (local_spool / "done" / "job-eio.rc").exists()

    # 2. Full mount EIO on Path.stat -> poll_job returns done=False ("mount unreachable: ..."),
    #    reconcile_orphaned_pending returns [], never raising OSError!
    spool_prefix = str(local_spool)
    orig_stat = Path.stat

    def _eio_stat(self: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        if str(self) == spool_prefix or str(self).startswith(spool_prefix + os.sep):
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return orig_stat(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "stat", _eio_stat)
        polled = executor.poll_job(None, "job-eio", now=now)
        assert isinstance(polled, JobPollResult)
        assert polled.done is False
        assert polled.rc is None
        assert "mount unreachable" in polled.detail
        assert "Input/output error" in polled.detail
        assert reap_orphaned_running_job(local_spool, "job-eio", now=now) is None
        assert executor.reconcile_orphaned_pending([]) == []
        assert reconcile_orphaned_pending_jobs(local_spool, []) == []


def test_reap_orphaned_running_job_five_layer_anti_false_kill_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify all 5 anti-false-kill guards: active log, read/parse errors, owner+mtime, 900s default, 3 strikes."""
    assert DEFAULT_ORPHAN_RUNNING_GRACE_S == pytest.approx(900.0)
    assert DEFAULT_ORPHAN_WATCHER_STALE_S == pytest.approx(900.0)
    assert DEFAULT_ORPHAN_REAP_MIN_STRIKES == 3

    local_root = tmp_path / "mnt-safe"
    remote_root = "/shared/safe/perf-opt"
    remote_spool = f"{remote_root}/spools/bench"
    local_spool = local_root / "spools" / "bench"
    for sub in ("pending", "running", "done", "logs", "watchers"):
        (local_spool / sub).mkdir(parents=True, exist_ok=True)

    mapper = MountPathMapper(((remote_root, str(local_root)),))
    cfg = RemoteSpoolConfig(
        lease_job_id="55001",
        remote_root=remote_root,
        spool_dir=remote_spool,
        gpus_per_node=4,
        storage_mode="shared_fs",
        mount_map={remote_root: str(local_root)},
    )
    executor = MountedSharedSpoolExecutor(cfg, mount_map=mapper, spool_dir=remote_spool)
    now = 700_000.0

    # Stage a long-running job (3200s elapsed) whose watcher snapshot appears stale (>900s).
    job_id = "bench-long-active"
    run_sh = local_spool / "running" / f"{job_id}.sh"
    run_json = local_spool / "running" / f"{job_id}.json"
    log_file = local_spool / "logs" / f"{job_id}.log"
    owner_watcher_file = local_spool / "watchers" / "worker-node-01.json"

    run_sh.write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-safe-1 wall=7200\necho running\n",
        encoding="utf-8",
    )
    run_json.write_text(
        json.dumps(
            {
                "name": job_id,
                "watcher": "worker-node-01",
                "host": "node-01",
                "slurm_job": "55001",
                "started_epoch": now - 3200.0,
                "token": "tok-safe-1",
            }
        ),
        encoding="utf-8",
    )
    os.utime(run_sh, (now - 3200.0, now - 3200.0))
    os.utime(run_json, (now - 3200.0, now - 3200.0))

    def _write_dead_owner() -> None:
        owner_watcher_file.write_text(
            json.dumps(
                {
                    "watcher": "worker-node-01",
                    "slurm_job": "55001",
                    "alive_epoch": now - 1500.0,
                    "running": [{"name": job_id, "gpus": 4}],
                }
            ),
            encoding="utf-8",
        )
        os.utime(owner_watcher_file, (now - 1500.0, now - 1500.0))

    _write_dead_owner()

    # Guard 1: Active logs/<job_id>.log mtime within watcher_stale_s HARD-BLOCKS reaping!
    log_file.write_text("warmup progress 43/707\n", encoding="utf-8")
    os.utime(log_file, (now - 30.0, now - 30.0))
    assert reap_orphaned_running_job(local_spool, job_id, now=now) is None
    for i in range(4):
        assert executor.poll_job(None, job_id, now=now + i).done is False
    assert run_sh.is_file()
    assert not (local_spool / "done" / f"{job_id}.rc").exists()

    # Age log past 900s so subsequent guards are exercised independently.
    os.utime(log_file, (now - 1500.0, now - 1500.0))

    # Guard 2: Corrupted/truncated watchers/<owner>.json (ValueError) or transient OSError
    #          returns None conservatively and never kills the job!
    owner_watcher_file.write_text("{truncated json during sshfs rename", encoding="utf-8")
    os.utime(owner_watcher_file, (now - 1500.0, now - 1500.0))
    assert reap_orphaned_running_job(local_spool, job_id, now=now) is None
    for i in range(4):
        assert executor.poll_job(None, job_id, now=now + i).done is False
    assert run_sh.is_file()
    assert not (local_spool / "done" / f"{job_id}.rc").exists()

    _write_dead_owner()
    orig_read_text = Path.read_text

    def _stale_owner_read(self: Path, *args: Any, **kwargs: Any) -> str:
        if self == owner_watcher_file:
            raise OSError(errno.ESTALE, os.strerror(errno.ESTALE))
        return orig_read_text(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "read_text", _stale_owner_read)
        assert reap_orphaned_running_job(local_spool, job_id, now=now) is None
        assert executor.poll_job(None, job_id, now=now).done is False

    # Guard 3a: mtime fallback — stale alive_epoch (clock skew) + fresh file mtime -> stays ALIVE!
    _write_dead_owner()
    os.utime(owner_watcher_file, (now - 20.0, now - 20.0))
    assert reap_orphaned_running_job(local_spool, job_id, now=now) is None
    for i in range(4):
        assert executor.poll_job(None, job_id, now=now + i).done is False

    # Guard 3b: Direct watchers/<owner>.json lookup protects job even if SSHFS glob() misses it!
    orig_glob = Path.glob

    def _empty_watcher_glob(self: Path, pattern: str) -> Any:
        if self == local_spool / "watchers":
            return iter(())
        return orig_glob(self, pattern)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "glob", _empty_watcher_glob)
        assert reap_orphaned_running_job(local_spool, job_id, now=now) is None

    # Guard 4: Explicit small threshold works when passed, while default 900s protects 600s jobs.
    mid_sh = local_spool / "running" / "mid-age-job.sh"
    mid_json = local_spool / "running" / "mid-age-job.json"
    mid_sh.write_text("#!/bin/bash\necho mid\n", encoding="utf-8")
    mid_json.write_text(
        json.dumps(
            {"name": "mid-age-job", "watcher": "worker-node-01", "started_epoch": now - 600.0}
        ),
        encoding="utf-8",
    )
    os.utime(mid_sh, (now - 600.0, now - 600.0))
    os.utime(mid_json, (now - 600.0, now - 600.0))
    _write_dead_owner()
    assert reap_orphaned_running_job(local_spool, "mid-age-job", now=now) is None
    assert (
        reap_orphaned_running_job(
            local_spool,
            "mid-age-job",
            orphan_running_grace_s=300.0,
            watcher_stale_s=300.0,
            now=now,
            dry_run=True,
        )
        is not None
    )

    # Guard 5: Consecutive 3-strike confirmation with immediate reset on recovery or read error!
    _write_dead_owner()
    os.utime(log_file, (now - 1500.0, now - 1500.0))

    # Strikes 1 and 2 must NOT reap.
    assert executor.poll_job(None, job_id, now=now).done is False
    assert executor.poll_job(None, job_id, now=now + 1.0).done is False
    assert run_sh.is_file()
    assert not (local_spool / "done" / f"{job_id}.rc").exists()

    # Recovery via active log write resets strikes to 0!
    os.utime(log_file, (now - 5.0, now - 5.0))
    assert executor.poll_job(None, job_id, now=now + 2.0).done is False
    assert executor._orphan_reap_strikes == {}

    # Log goes stale again -> requires a fresh 3 strikes (strikes 1 & 2 still defer!).
    os.utime(log_file, (now - 1500.0, now - 1500.0))
    assert executor.poll_job(None, job_id, now=now + 3.0).done is False
    assert executor.poll_job(None, job_id, now=now + 4.0).done is False
    assert run_sh.is_file()

    # Transient corrupted watcher JSON resets strikes back to 0!
    owner_watcher_file.write_text("{corrupt", encoding="utf-8")
    os.utime(owner_watcher_file, (now - 1500.0, now - 1500.0))
    assert executor.poll_job(None, job_id, now=now + 5.0).done is False
    assert executor._orphan_reap_strikes == {}

    # Finally, 3 consecutive clean orphan polls -> reaped on the 3rd strike!
    _write_dead_owner()
    assert executor.poll_job(None, job_id, now=now + 6.0).done is False
    assert executor.poll_job(None, job_id, now=now + 7.0).done is False
    assert run_sh.is_file()
    final_polled = executor.poll_job(None, job_id, now=now + 8.0)
    assert final_polled.done is True
    assert final_polled.rc == 137
    assert getattr(final_polled, "reason", "") == "orphaned_running_lease_lost"
    assert not run_sh.exists()
    assert not run_json.exists()
    assert (local_spool / "done" / f"{job_id}.rc").read_text(encoding="utf-8").strip() == "137"
    assert executor._orphan_reap_strikes == {}


def test_gang_multinode_mpirun_rank_mapping_and_cross_node_env_propagation(
    tmp_path: Path,
) -> None:
    """Verify >=2N gang scripts map ppr:<gpn>:node without --oversubscribe and propagate env to all ranks."""
    import socket

    # 1. Agg TP8 2N: strict --map-by ppr:4:node, --bind-to none, INST_HOSTS_SLOTS, zero --oversubscribe,
    #    and gang_common_env.sh + role_env_lines inside rank_shim.
    agg_plan = build_gang_job_script(
        job_id="gang-agg-tp8-map",
        container_workdir="/workspace/TensorRT-LLM",
        container_run_dir="/shared/runs/gang-agg-tp8-map",
        container_out_dir="/shared/runs/gang-agg-tp8-map/out",
        container_spool_dir="/shared/spools/main",
        deployment="agg",
        total_gpus=8,
        gpus_per_node=4,
        base_config_yaml=yaml.safe_dump({"tensor_parallel_size": 8, "pipeline_parallel_size": 1}),
        overlay_mapping={
            "env": {
                "UCX_TLS": "rc,cuda_copy",
                "CUDA_DEVICE_MAX_CONNECTIONS": "8",
            }
        },
        env={
            "HF_HOME": "/shared/hf-cache",
            "NCCL_IB_DISABLE": "0",
            "TLLM_AUTOTUNER_CACHE_DIR": "/shared/at-cache",
            "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS": "2.25",
            "FLASHINFER_WORKSPACE_BASE": "/shared/flashinfer",
        },
        python_bin="/opt/venv/bin/python",
        wall_s=3600,
    )
    _check_shell_syntax(agg_plan.script, tmp_path, "gang_agg_tp8_map.sh")
    assert (
        'mpirun --allow-run-as-root -H "$INST_HOSTS_SLOTS" --map-by ppr:4:node --bind-to none -np 8'
    ) in agg_plan.script
    assert "--oversubscribe" not in agg_plan.script
    assert (
        'INST_HOSTS_SLOTS="${INST_HOSTS_SLOTS:+${INST_HOSTS_SLOTS},}${_ih_host}:${_ih_slots}"'
        in agg_plan.script
    )
    assert "/shared/runs/gang-agg-tp8-map/config/gang_common_env.sh" in agg_plan.script

    # 2. Disagg 1P1D TEP4 (1N ctx_0) -> TP8 (2N gen_0) = 3N:
    #    gen_0 uses --map-by ppr:4:node --bind-to none -H "$INST_HOSTS_SLOTS" without --oversubscribe,
    #    and rank_shim embeds role_env_lines for both ctx_0 (CDMC=32, unset forced AL) and gen_0 (CDMC=8, forced AL).
    disagg_1p1d = build_gang_job_script(
        job_id="gang-disagg-1p1d-tep4-tp8",
        container_workdir="/workspace/TensorRT-LLM",
        container_run_dir="/shared/runs/gang-disagg-1p1d",
        container_out_dir="/shared/runs/gang-disagg-1p1d/out",
        container_spool_dir="/shared/spools/main",
        deployment="disagg",
        gpus_per_node=4,
        disagg_spec={
            "ctx_instances": 1,
            "ctx_nodes": 1,
            "gen_instances": 1,
            "gen_nodes": 2,
            "ctx_config": {
                "tensor_parallel_size": 4,
                "moe_expert_parallel_size": 4,
                "enable_attention_dp": True,
            },
            "gen_config": {
                "tensor_parallel_size": 8,
                "moe_expert_parallel_size": 8,
            },
            "forced_acceptance_length": "1.772",
        },
        overlay_mapping={"env": {"UCX_TLS": "rc,cuda_copy"}},
        env={
            "HF_HOME": "/shared/hf-cache",
            "NCCL_DEBUG": "WARN",
            "TLLM_AUTOTUNER_CACHE_DIR": "/shared/at-cache",
        },
        python_bin="/opt/venv/bin/python",
        wall_s=3600,
    )
    assert disagg_1p1d.nodes == 3
    assert disagg_1p1d.total_gpus == 12
    assert disagg_1p1d.topology_label == "1P1D"
    _check_shell_syntax(disagg_1p1d.script, tmp_path, "gang_disagg_1p1d.sh")
    assert (
        'mpirun --allow-run-as-root -H "$INST_HOSTS_SLOTS" --map-by ppr:4:node --bind-to none -np 8'
    ) in disagg_1p1d.script
    assert "--oversubscribe -H" not in disagg_1p1d.script
    assert "/shared/runs/gang-disagg-1p1d/config/gang_common_env.sh" in disagg_1p1d.script

    # Direct subshell inspection: verify plain INST_HOSTS="host0,host1" expands to host0:4,host1:4
    # and rank_shim includes role_env_lines and common_env_file.
    direct_subshell = _render_gang_instance_launch_subshell(
        inst_name="gen_0",
        inst_nodes=2,
        inst_gpus=8,
        gpus_per_node=4,
        master_port=29501,
        serve_cmd="echo serve",
        triton_tag="gang-gen0",
        service_status_dir=str(tmp_path / "svc-status"),
        gang_done_file=str(tmp_path / "gang_done"),
        role_env_lines=(
            "export CUDA_DEVICE_MAX_CONNECTIONS=8",
            "export TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1.772",
            "export UCX_TLS=rc,cuda_copy",
        ),
        common_env_file=str(tmp_path / "common_env.sh"),
    )
    assert "--oversubscribe" not in direct_subshell
    assert (
        'mpirun --allow-run-as-root -H "$INST_HOSTS_SLOTS" --map-by ppr:4:node --bind-to none -np 8'
    ) in direct_subshell
    # Extract the bash -c '<rank_shim>' portion after mpirun to verify role_env_lines live inside rank_shim.
    mpirun_part = direct_subshell.split("mpirun --allow-run-as-root", 1)[1]
    assert "export CUDA_DEVICE_MAX_CONNECTIONS=8" in mpirun_part
    assert "export TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1.772" in mpirun_part
    assert "export UCX_TLS=rc,cuda_copy" in mpirun_part
    assert "common_env.sh" in mpirun_part

    fake_bin_direct = tmp_path / "fake-bin-direct"
    fake_bin_direct.mkdir()
    direct_capture = tmp_path / "direct_mpirun_capture.json"
    (fake_bin_direct / "mpirun").write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        f"Path({str(direct_capture)!r}).write_text(json.dumps({{'argv': sys.argv[1:]}}), encoding='utf-8')\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    (fake_bin_direct / "mpirun").chmod(0o755)
    (tmp_path / "gang_done").write_text("0\n", encoding="utf-8")
    direct_res = subprocess.run(
        ["bash", "-c", direct_subshell],
        env={
            "PATH": f"{fake_bin_direct}:/usr/bin:/bin",
            "INST_HOSTS": "host0,host1",
            "INST_MASTER_ADDR": "host0",
            "HF_HOME": "/shared/hf-direct",
        },
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert direct_res.returncode == 0, direct_res.stderr
    direct_argv = json.loads(direct_capture.read_text(encoding="utf-8"))["argv"]
    assert direct_argv[direct_argv.index("-H") + 1] == "host0:4,host1:4"
    assert direct_argv[direct_argv.index("--map-by") + 1] == "ppr:4:node"
    assert direct_argv[direct_argv.index("--bind-to") + 1] == "none"
    assert direct_argv[direct_argv.index("-np") + 1] == "8"
    assert "--oversubscribe" not in direct_argv

    # 3. Real bash end-to-end execution of 2N Agg TP8 gang script:
    #    fake mpirun verifies argv AND executes rank_shim in a stripped remote-node environment
    #    (simulating node 1 launched via py_rsh) to prove remote rank 4 gets identical env vars!
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        free_port = int(s.getsockname()[1])

    spool_dir = tmp_path / "spool-env"
    stage_compute_runtime(spool_dir)
    run_dir = tmp_path / "run-gang-env"
    out_dir = run_dir / "out"
    workdir = tmp_path / "repo-env"
    workdir.mkdir()
    local_tmp = tmp_path / "tmp-env"
    local_tmp.mkdir()
    at_dir = tmp_path / "at-env"
    at_dir.mkdir()
    fake_bin = tmp_path / "fake-bin-env"
    fake_bin.mkdir()
    mpirun_capture = tmp_path / "mpirun_env_capture.json"
    remote_rank_capture = tmp_path / "remote_rank_env.json"

    probe_py = (
        "import json, os; "
        f"open({str(remote_rank_capture)!r}, 'w', encoding='utf-8').write(json.dumps({{"
        "k: os.environ.get(k) for k in ("
        "'RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'UCX_TLS', 'NCCL_IB_DISABLE', 'HF_HOME', "
        "'TLLM_AUTOTUNER_CACHE_DIR', 'CUDA_DEVICE_MAX_CONNECTIONS', "
        "'TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS', 'FLASHINFER_WORKSPACE_BASE', "
        "'TRITON_CACHE_DIR', 'CUSTOM_SITE_TOKEN', 'CUDA_VISIBLE_DEVICES'"
        ")}))"
    )
    (fake_bin / "mpirun").write_text(
        f"#!{sys.executable}\n"
        "import json, os, subprocess, sys\n"
        "from pathlib import Path\n"
        "argv = sys.argv[1:]\n"
        "x_vars = [argv[i + 1] for i, a in enumerate(argv) if a == '-x' and i + 1 < len(argv)]\n"
        f"Path({str(mpirun_capture)!r}).write_text(json.dumps({{'argv': argv, 'x_vars': x_vars}}), encoding='utf-8')\n"
        "idx = argv.index('bash')\n"
        "shim_cmd = argv[idx : idx + 4]\n"
        "# Launch rank 4 with a stripped env simulating a clean remote node spawned via py_rsh.\n"
        "remote_env = {\n"
        "    'PATH': os.environ['PATH'],\n"
        "    'HOME': os.environ['HOME'],\n"
        "    'TMPDIR': os.environ['TMPDIR'],\n"
        "    'OMPI_COMM_WORLD_RANK': '4',\n"
        "    'OMPI_COMM_WORLD_LOCAL_RANK': '0',\n"
        "    'OMPI_COMM_WORLD_SIZE': '8',\n"
        "    'PERFOPT_MASTER_ADDR': os.environ['PERFOPT_MASTER_ADDR'],\n"
        "    'PERFOPT_MASTER_PORT': os.environ['PERFOPT_MASTER_PORT'],\n"
        "    'PERFOPT_WORLD_SIZE': os.environ['PERFOPT_WORLD_SIZE'],\n"
        "    'PERFOPT_GPUS_PER_NODE': os.environ['PERFOPT_GPUS_PER_NODE'],\n"
        "}\n"
        f"subprocess.run(shim_cmd + [{sys.executable!r}, '-c', {probe_py!r}], env=remote_env, check=True)\n"
        "sys.exit(42)\n",
        encoding="utf-8",
    )
    (fake_bin / "mpirun").chmod(0o755)

    real_plan = build_gang_job_script(
        job_id="gang-env-e2e",
        container_workdir=str(workdir),
        container_run_dir=str(run_dir),
        container_out_dir=str(out_dir),
        container_spool_dir=str(spool_dir),
        deployment="agg",
        total_gpus=8,
        gpus_per_node=4,
        base_config_yaml=yaml.safe_dump({"tensor_parallel_size": 8, "pipeline_parallel_size": 1}),
        overlay_mapping={
            "env": {
                "UCX_TLS": "rc,cuda_copy",
                "CUDA_DEVICE_MAX_CONNECTIONS": "8",
            }
        },
        env={
            "UCX_TLS": "stale_base_tls",
            "HF_HOME": "/shared/hf-e2e",
            "NCCL_IB_DISABLE": "0",
            "TLLM_AUTOTUNER_CACHE_DIR": str(at_dir),
            "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS": "2.25",
            "FLASHINFER_WORKSPACE_BASE": "/shared/flashinfer-e2e",
            "TRITON_CACHE_DIR": "/shared/forbidden-triton",
            "CUSTOM_SITE_TOKEN": "site-custom-ok",
        },
        setup=("unset UCX_TLS",),
        ready_timeout_s=1800,
        python_bin=sys.executable,
        token="tok-gang-env-e2e",
        py_rsh_port=free_port,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    tok_file = run_dir / "py_rsh.token"
    tok_file.write_text(real_plan.py_rsh_token + "\n", encoding="utf-8")
    tok_file.chmod(0o600)
    (run_dir / "gang_ready").mkdir(parents=True, exist_ok=True)
    (run_dir / "gang_ready" / "node_1.ready").write_text("node-peer-1\n", encoding="utf-8")

    res = subprocess.run(
        ["bash", "-c", real_plan.script],
        env={
            "PATH": f"{fake_bin}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "TMPDIR": str(local_tmp),
            "MV2FLOW_JOB_NODE_RANK": "0",
            "MV2FLOW_JOB_NODES": "2",
            "MV2FLOW_JOB_HOSTS": "node-lead-0,node-peer-1",
            "MV2FLOW_JOB_MASTER": "node-lead-0",
        },
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert res.returncode == 42, res.stderr
    captured = json.loads(mpirun_capture.read_text(encoding="utf-8"))
    argv = captured["argv"]
    x_vars = set(captured["x_vars"])
    assert argv[argv.index("-H") + 1] == "node-lead-0:4,node-peer-1:4"
    assert argv[argv.index("--map-by") + 1] == "ppr:4:node"
    assert argv[argv.index("--bind-to") + 1] == "none"
    assert argv[argv.index("-np") + 1] == "8"
    assert "--oversubscribe" not in argv
    assert {
        "PATH",
        "PYTHONPATH",
        "UCX_TLS",
        "NCCL_IB_DISABLE",
        "HF_HOME",
        "TLLM_AUTOTUNER_CACHE_DIR",
        "CUDA_DEVICE_MAX_CONNECTIONS",
        "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS",
        "FLASHINFER_WORKSPACE_BASE",
    } <= x_vars
    assert "CUDA_VISIBLE_DEVICES" not in x_vars
    assert "TRITON_CACHE_DIR" not in x_vars

    remote_env_seen = json.loads(remote_rank_capture.read_text(encoding="utf-8"))
    assert remote_env_seen["RANK"] == "4"
    assert remote_env_seen["LOCAL_RANK"] == "0"
    assert remote_env_seen["WORLD_SIZE"] == "8"
    assert remote_env_seen["UCX_TLS"] == "rc,cuda_copy"
    assert remote_env_seen["NCCL_IB_DISABLE"] == "0"
    assert remote_env_seen["HF_HOME"] == "/shared/hf-e2e"
    assert remote_env_seen["TLLM_AUTOTUNER_CACHE_DIR"] == str(at_dir)
    assert remote_env_seen["CUDA_DEVICE_MAX_CONNECTIONS"] == "8"
    assert remote_env_seen["TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS"] == "2.25"
    assert remote_env_seen["FLASHINFER_WORKSPACE_BASE"] == "/shared/flashinfer-e2e"
    assert remote_env_seen["CUSTOM_SITE_TOKEN"] == "site-custom-ok"
    assert remote_env_seen["CUDA_VISIBLE_DEVICES"] is None
    assert str(remote_env_seen["TRITON_CACHE_DIR"]).startswith(str(local_tmp))


def test_mounted_spool_poll_job_missing_from_all_three_dirs_self_heals_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """poll_job self-heals ghost jobs missing from pending/running/done only after >=5 strikes and >=300s."""
    assert DEFAULT_ORPHAN_MISSING_MIN_STRIKES == 5
    assert DEFAULT_ORPHAN_MISSING_GRACE_S == pytest.approx(300.0)
    assert JOB_DISAPPEARED_FROM_SPOOL_REASON == "job_disappeared_from_spool"

    local_root = tmp_path / "mnt-ghost"
    remote_root = "/shared/site-ghost/perf-opt"
    remote_spool = f"{remote_root}/spools/bench"
    local_spool = local_root / "spools" / "bench"
    for sub in ("pending", "running", "done", "logs", "watchers"):
        (local_spool / sub).mkdir(parents=True, exist_ok=True)

    mapper = MountPathMapper(((remote_root, str(local_root)),))
    cfg = RemoteSpoolConfig(
        lease_job_id="66001",
        remote_root=remote_root,
        spool_dir=remote_spool,
        gpus_per_node=4,
        storage_mode="shared_fs",
        mount_map={remote_root: str(local_root)},
    )

    with pytest.raises(ValueError, match="orphan_missing_grace_s"):
        MountedSharedSpoolExecutor(cfg, mount_map=mapper, orphan_missing_grace_s=-1.0)
    with pytest.raises(ValueError, match="orphan_missing_grace_s"):
        MountedSharedSpoolExecutor(cfg, mount_map=mapper, orphan_missing_grace_s=True)
    with pytest.raises(ValueError, match="orphan_missing_min_strikes"):
        MountedSharedSpoolExecutor(cfg, mount_map=mapper, orphan_missing_min_strikes=0)
    with pytest.raises(ValueError, match="orphan_missing_min_strikes"):
        MountedSharedSpoolExecutor(cfg, mount_map=mapper, orphan_missing_min_strikes=False)

    executor = MountedSharedSpoolExecutor(cfg, mount_map=mapper, spool_dir=remote_spool)
    assert executor.orphan_missing_grace_s == pytest.approx(300.0)
    assert executor.orphan_missing_min_strikes == 5

    job_id = "ghost-job-1"
    executor._job_tokens[job_id] = "tok-ghost-1"
    t0 = 800_000.0

    # 1. Fast polling (10 strikes within 120s < 300s) MUST NOT kill newly submitted / SSHFS-lagging jobs!
    for i in range(10):
        res = executor.poll_job(None, job_id, now=t0 + i * 12.0)
        assert res.done is False

    # 2. Recovery in pending/ resets counter & timer immediately!
    pending_sh = local_spool / "pending" / f"{job_id}.sh"
    pending_sh.write_text("#!/bin/bash\necho alive\n", encoding="utf-8")
    assert executor.poll_job(None, job_id, now=t0 + 200.0).done is False
    assert executor._orphan_missing_strikes == {}
    pending_sh.unlink()

    # 3. Slow polling (4 strikes over 500s, < 5 strikes) MUST NOT declare disappeared yet!
    t1 = t0 + 1000.0
    for offset in (0.0, 150.0, 300.0, 500.0):
        res = executor.poll_job(None, job_id, now=t1 + offset)
        assert res.done is False

    # 4. 5th consecutive missing strike at elapsed >= 300s triggers self-healing rc=137!
    healed = executor.poll_job(None, job_id, now=t1 + 515.0)
    assert healed.done is True
    assert healed.rc == 137
    assert getattr(healed, "reason", "") == "job_disappeared_from_spool"
    assert getattr(healed, "session_lost", False) is True
    assert not (local_spool / "done" / f"{job_id}.rc").exists()
    assert executor._orphan_missing_strikes == {}

    # 5. Live watcher claiming job in pending or running (or gang member .node1) resets strikes and blocks!
    live_watcher = local_spool / "watchers" / "worker-live-01.json"
    t2 = t0 + 5000.0
    for i in range(4):
        assert executor.poll_job(None, job_id, now=t2 + i * 100.0).done is False
    live_watcher.write_text(
        json.dumps(
            {
                "watcher": "worker-live-01",
                "alive_epoch": t2 + 390.0,
                "pending": [{"name": job_id}],
            }
        ),
        encoding="utf-8",
    )
    os.utime(live_watcher, (t2 + 390.0, t2 + 390.0))
    assert executor.poll_job(None, job_id, now=t2 + 400.0).done is False
    assert executor._orphan_missing_strikes == {}

    # Live watcher claiming gang member <job_id>.node1 in running also blocks!
    live_watcher.write_text(
        json.dumps(
            {
                "watcher": "worker-live-01",
                "alive_epoch": t2 + 410.0,
                "running": [{"name": f"{job_id}.node1"}],
            }
        ),
        encoding="utf-8",
    )
    os.utime(live_watcher, (t2 + 410.0, t2 + 410.0))
    for i in range(6):
        assert executor.poll_job(None, job_id, now=t2 + 415.0 + i * 70.0).done is False
    assert executor._orphan_missing_strikes == {}

    # Corrupted watcher JSON resets strikes conservatively!
    live_watcher.write_text("{corrupt", encoding="utf-8")
    os.utime(live_watcher, (t2 + 900.0, t2 + 900.0))
    for i in range(6):
        assert executor.poll_job(None, job_id, now=t2 + 910.0 + i * 70.0).done is False
    assert executor._orphan_missing_strikes == {}

    # Dead watcher (both alive_epoch and mtime stale > 900s) does NOT protect a disappeared job!
    t3 = t0 + 10_000.0
    live_watcher.write_text(
        json.dumps(
            {
                "watcher": "worker-live-01",
                "alive_epoch": t3 - 2000.0,
                "running": [{"name": job_id}],
            }
        ),
        encoding="utf-8",
    )
    os.utime(live_watcher, (t3 - 2000.0, t3 - 2000.0))
    for i in range(4):
        assert executor.poll_job(None, job_id, now=t3 + i * 80.0).done is False

    # 6. OSError (EIO) mid-window clears missing strikes back to 0!
    orig_stat = Path.stat

    def _eio_stat(self: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        if str(self).startswith(str(local_spool)):
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return orig_stat(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "stat", _eio_stat)
        err_res = executor.poll_job(None, job_id, now=t3 + 400.0)
        assert err_res.done is False
        assert "mount unreachable" in err_res.detail
    assert executor._orphan_missing_strikes == {}

    # 7. After EIO clears state, fresh 5 strikes + 300s are required before self-healing!
    t4 = t3 + 1000.0
    for i in range(4):
        assert executor.poll_job(None, job_id, now=t4 + i * 80.0).done is False
    healed_after_eio = executor.poll_job(None, job_id, now=t4 + 320.0)
    assert healed_after_eio.done is True
    assert healed_after_eio.rc == 137
    assert getattr(healed_after_eio, "reason", "") == "job_disappeared_from_spool"

    # 8. Unmounted empty mountpoint (pending/running/done subdirs absent) never triggers disappearance!
    empty_spool = tmp_path / "mnt-empty-unmounted" / "spools" / "bench"
    empty_spool.mkdir(parents=True, exist_ok=True)
    empty_mapper = MountPathMapper((("/shared/empty", str(tmp_path / "mnt-empty-unmounted")),))
    empty_exec = MountedSharedSpoolExecutor(
        cfg,
        mount_map=empty_mapper,
        spool_dir="/shared/empty/spools/bench",
        orphan_missing_min_strikes=1,
        orphan_missing_grace_s=0.0,
    )
    for i in range(6):
        assert empty_exec.poll_job(None, job_id, now=t4 + 2000.0 + i * 100.0).done is False
    assert empty_exec._orphan_missing_strikes == {}


def test_gang_multinode_mpirun_excludes_virtual_bridges_and_honors_if_include(
    tmp_path: Path,
) -> None:
    """Verify >=2N Gang Agg/Disagg mpirun excludes host virtual bridges and respects *_if_include."""
    import socket

    assert (
        DEFAULT_OMPI_TCP_IF_EXCLUDE
        == "lo,docker0,virbr0,cilium_host,cilium_net,cni0,flannel.1,kube-ipvs0,dummy0,br-,veth,ib"
    )

    # 1. Static script & bash syntax checks for >=2N Agg TP8 and >=2N Disagg 1P1D (1N CTX + 2N GEN).
    agg_plan = build_gang_job_script(
        job_id="gang-agg-tp8-if-excl",
        container_workdir="/workspace/TensorRT-LLM",
        container_run_dir="/shared/runs/gang-agg-tp8-if-excl",
        container_out_dir="/shared/runs/gang-agg-tp8-if-excl/out",
        container_spool_dir="/shared/spools/main",
        deployment="agg",
        total_gpus=8,
        gpus_per_node=4,
        base_config_yaml=yaml.safe_dump({"tensor_parallel_size": 8, "pipeline_parallel_size": 1}),
        python_bin="/opt/venv/bin/python",
        wall_s=3600,
    )
    disagg_1p1d = build_gang_job_script(
        job_id="gang-disagg-1p1d-if-excl",
        container_workdir="/workspace/TensorRT-LLM",
        container_run_dir="/shared/runs/gang-disagg-1p1d-if-excl",
        container_out_dir="/shared/runs/gang-disagg-1p1d-if-excl/out",
        container_spool_dir="/shared/spools/main",
        deployment="disagg",
        gpus_per_node=4,
        disagg_spec={
            "ctx_instances": 1,
            "ctx_nodes": 1,
            "gen_instances": 1,
            "gen_nodes": 2,
            "ctx_config": {"tensor_parallel_size": 4, "enable_attention_dp": True},
            "gen_config": {"tensor_parallel_size": 8, "enable_attention_dp": True},
        },
        python_bin="/opt/venv/bin/python",
        wall_s=3600,
    )
    _check_shell_syntax(agg_plan.script, tmp_path, "gang_agg_if_excl.sh")
    _check_shell_syntax(disagg_1p1d.script, tmp_path, "gang_disagg_1p1d_if_excl.sh")

    for script_text in (agg_plan.script, disagg_1p1d.script):
        for var_name in (
            "OMPI_MCA_btl_tcp_if_exclude",
            "OMPI_MCA_oob_tcp_if_exclude",
            "PMIX_MCA_ptl_base_if_exclude",
        ):
            assert f'{var_name}="${{{var_name}:-{DEFAULT_OMPI_TCP_IF_EXCLUDE}}}"' in script_text
            assert f"-x {var_name}" in script_text
        assert "-x OMPI_MCA_btl_tcp_if_include" in script_text
        assert "-x OMPI_MCA_oob_tcp_if_include" in script_text
        assert "-x PMIX_MCA_ptl_base_if_include" in script_text

    # Direct subshell inspection: verify both subshell body AND embedded rank_shim include the exports.
    direct_subshell = _render_gang_instance_launch_subshell(
        inst_name="gen_0",
        inst_nodes=2,
        inst_gpus=8,
        gpus_per_node=4,
        master_port=29501,
        serve_cmd="echo serve",
        triton_tag="gang-if-excl",
        service_status_dir=str(tmp_path / "svc-status"),
        gang_done_file=str(tmp_path / "gang_done"),
        common_env_file=str(tmp_path / "common_env.sh"),
    )
    mpirun_part = direct_subshell.split("mpirun --allow-run-as-root", 1)[1]
    assert "OMPI_MCA_btl_tcp_if_exclude" in mpirun_part
    assert "OMPI_MCA_oob_tcp_if_exclude" in mpirun_part
    assert "PMIX_MCA_ptl_base_if_exclude" in mpirun_part
    assert DEFAULT_OMPI_TCP_IF_EXCLUDE in mpirun_part

    def _run_e2e_gang(
        tag: str,
        *,
        site_env: dict[str, str],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            free_port = int(s.getsockname()[1])

        spool_dir = tmp_path / f"spool-{tag}"
        stage_compute_runtime(spool_dir)
        run_dir = tmp_path / f"run-{tag}"
        out_dir = run_dir / "out"
        workdir = tmp_path / f"repo-{tag}"
        workdir.mkdir()
        local_tmp = tmp_path / f"tmp-{tag}"
        local_tmp.mkdir()
        fake_bin = tmp_path / f"fake-bin-{tag}"
        fake_bin.mkdir()
        mpirun_capture = tmp_path / f"mpirun-{tag}.json"
        rank_capture = tmp_path / f"rank-{tag}.json"

        keys = (
            "OMPI_MCA_pml",
            "OMPI_MCA_btl_tcp_if_exclude",
            "OMPI_MCA_btl_tcp_if_include",
            "OMPI_MCA_oob_tcp_if_exclude",
            "OMPI_MCA_oob_tcp_if_include",
            "PMIX_MCA_ptl_base_if_exclude",
            "PMIX_MCA_ptl_base_if_include",
            "PMIX_RANK",
            "SLURM_JOB_ID",
        )
        probe_py = (
            "import json, os; "
            f"open({str(rank_capture)!r}, 'w', encoding='utf-8').write("
            f"json.dumps({{k: os.environ.get(k) for k in {keys!r}}}))"
        )
        (fake_bin / "mpirun").write_text(
            f"#!{sys.executable}\n"
            "import json, os, subprocess, sys\n"
            "from pathlib import Path\n"
            "argv = sys.argv[1:]\n"
            "x_vars = [argv[i + 1] for i, a in enumerate(argv) if a == '-x' and i + 1 < len(argv)]\n"
            f"env_snap = {{k: os.environ.get(k) for k in {keys!r}}}\n"
            f"Path({str(mpirun_capture)!r}).write_text("
            "json.dumps({'argv': argv, 'x_vars': x_vars, 'env': env_snap}), encoding='utf-8')\n"
            "idx = argv.index('bash')\n"
            "shim_cmd = argv[idx : idx + 4]\n"
            "remote_env = {\n"
            "    'PATH': os.environ['PATH'],\n"
            "    'HOME': os.environ['HOME'],\n"
            "    'TMPDIR': os.environ['TMPDIR'],\n"
            "    'OMPI_COMM_WORLD_RANK': '4',\n"
            "    'OMPI_COMM_WORLD_LOCAL_RANK': '0',\n"
            "    'OMPI_COMM_WORLD_SIZE': '8',\n"
            "    'PERFOPT_MASTER_ADDR': os.environ['PERFOPT_MASTER_ADDR'],\n"
            "    'PERFOPT_MASTER_PORT': os.environ['PERFOPT_MASTER_PORT'],\n"
            "    'PERFOPT_WORLD_SIZE': os.environ['PERFOPT_WORLD_SIZE'],\n"
            "    'PERFOPT_GPUS_PER_NODE': os.environ['PERFOPT_GPUS_PER_NODE'],\n"
            "}\n"
            "for xv in x_vars:\n"
            "    if xv in os.environ:\n"
            "        remote_env[xv] = os.environ[xv]\n"
            f"subprocess.run(shim_cmd + [{sys.executable!r}, '-c', {probe_py!r}], env=remote_env, check=True)\n"
            "sys.exit(42)\n",
            encoding="utf-8",
        )
        (fake_bin / "mpirun").chmod(0o755)

        plan = build_gang_job_script(
            job_id=f"gang-{tag}",
            container_workdir=str(workdir),
            container_run_dir=str(run_dir),
            container_out_dir=str(out_dir),
            container_spool_dir=str(spool_dir),
            deployment="agg",
            total_gpus=8,
            gpus_per_node=4,
            base_config_yaml=yaml.safe_dump(
                {"tensor_parallel_size": 8, "pipeline_parallel_size": 1}
            ),
            env=site_env,
            ready_timeout_s=1800,
            python_bin=sys.executable,
            token=f"tok-{tag}",
            py_rsh_port=free_port,
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        tok_file = run_dir / "py_rsh.token"
        tok_file.write_text(plan.py_rsh_token + "\n", encoding="utf-8")
        tok_file.chmod(0o600)
        (run_dir / "gang_ready").mkdir(parents=True, exist_ok=True)
        (run_dir / "gang_ready" / "node_1.ready").write_text("node-peer-1\n", encoding="utf-8")

        res = subprocess.run(
            ["bash", "-c", plan.script],
            env={
                "PATH": f"{fake_bin}:/usr/bin:/bin",
                "HOME": str(tmp_path),
                "TMPDIR": str(local_tmp),
                "SLURM_JOB_ID": "990001",
                "PMIX_RANK": "0",
                "MV2FLOW_JOB_NODE_RANK": "0",
                "MV2FLOW_JOB_NODES": "2",
                "MV2FLOW_JOB_HOSTS": "node-lead-0,node-peer-1",
                "MV2FLOW_JOB_MASTER": "node-lead-0",
            },
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert res.returncode == 42, res.stderr
        return (
            json.loads(mpirun_capture.read_text(encoding="utf-8")),
            json.loads(rank_capture.read_text(encoding="utf-8")),
        )

    # 2. Default E2E: virtual bridges excluded across mpirun + -x + remote rank_shim, outer PMIX_RANK stripped.
    mp_default, rank_default = _run_e2e_gang("default-excl", site_env={})
    for env_dict in (mp_default["env"], rank_default):
        assert env_dict["OMPI_MCA_pml"] == "ob1"
        assert env_dict["OMPI_MCA_btl_tcp_if_exclude"] == DEFAULT_OMPI_TCP_IF_EXCLUDE
        assert env_dict["OMPI_MCA_oob_tcp_if_exclude"] == DEFAULT_OMPI_TCP_IF_EXCLUDE
        assert env_dict["PMIX_MCA_ptl_base_if_exclude"] == DEFAULT_OMPI_TCP_IF_EXCLUDE
        assert env_dict["OMPI_MCA_btl_tcp_if_include"] is None
        assert env_dict["PMIX_RANK"] is None
        assert env_dict["SLURM_JOB_ID"] is None
    x_default = mp_default["x_vars"]
    assert x_default.count("OMPI_MCA_btl_tcp_if_exclude") == 1
    assert x_default.count("OMPI_MCA_oob_tcp_if_exclude") == 1
    assert x_default.count("PMIX_MCA_ptl_base_if_exclude") == 1
    assert "OMPI_MCA_btl_tcp_if_include" not in x_default

    # 3. Explicit OMPI_MCA_btl_tcp_if_include & custom excludes from site.yaml MUST NOT conflict or be overwritten.
    mp_inc, rank_inc = _run_e2e_gang(
        "explicit-inc",
        site_env={
            "OMPI_MCA_btl_tcp_if_include": "eth0",
            "OMPI_MCA_oob_tcp_if_exclude": "lo,docker0,custom_br0",
            "PMIX_MCA_ptl_base_if_include": "eth0",
        },
    )
    for env_dict in (mp_inc["env"], rank_inc):
        assert env_dict["OMPI_MCA_btl_tcp_if_include"] == "eth0"
        assert env_dict["OMPI_MCA_btl_tcp_if_exclude"] is None
        assert env_dict["OMPI_MCA_oob_tcp_if_exclude"] == "lo,docker0,custom_br0"
        assert env_dict["PMIX_MCA_ptl_base_if_include"] == "eth0"
        assert env_dict["PMIX_MCA_ptl_base_if_exclude"] is None
        assert env_dict["PMIX_RANK"] is None
        assert env_dict["SLURM_JOB_ID"] is None
    x_inc = mp_inc["x_vars"]
    assert x_inc.count("OMPI_MCA_btl_tcp_if_include") == 1
    assert "OMPI_MCA_btl_tcp_if_exclude" not in x_inc
    assert x_inc.count("OMPI_MCA_oob_tcp_if_exclude") == 1
    assert x_inc.count("PMIX_MCA_ptl_base_if_include") == 1
    assert "PMIX_MCA_ptl_base_if_exclude" not in x_inc

    # 4. Direct 2N Disagg GEN subshell with only OMPI_MCA_btl_tcp_if_include set:
    #    passes -x OMPI_MCA_btl_tcp_if_include while defaulting OOB and PMIx excludes without conflict.
    fake_bin_gen = tmp_path / "fake-bin-gen"
    fake_bin_gen.mkdir()
    gen_capture = tmp_path / "gen_mpirun_capture.json"
    (fake_bin_gen / "mpirun").write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "argv = sys.argv[1:]\n"
        "x_vars = [argv[i + 1] for i, a in enumerate(argv) if a == '-x' and i + 1 < len(argv)]\n"
        "Path("
        f"{str(gen_capture)!r}"
        ").write_text(json.dumps({'x_vars': x_vars, 'env': {"
        "'btl_inc': os.environ.get('OMPI_MCA_btl_tcp_if_include'), "
        "'btl_exc': os.environ.get('OMPI_MCA_btl_tcp_if_exclude'), "
        "'oob_exc': os.environ.get('OMPI_MCA_oob_tcp_if_exclude'), "
        "'pmix_exc': os.environ.get('PMIX_MCA_ptl_base_if_exclude')}}), encoding='utf-8')\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    (fake_bin_gen / "mpirun").chmod(0o755)
    (tmp_path / "gang_done").write_text("0\n", encoding="utf-8")
    gen_res = subprocess.run(
        ["bash", "-c", direct_subshell],
        env={
            "PATH": f"{fake_bin_gen}:/usr/bin:/bin",
            "INST_HOSTS": "host0,host1",
            "INST_MASTER_ADDR": "host0",
            "OMPI_MCA_btl_tcp_if_include": "ib0",
        },
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert gen_res.returncode == 0, gen_res.stderr
    gen_seen = json.loads(gen_capture.read_text(encoding="utf-8"))
    assert gen_seen["env"]["btl_inc"] == "ib0"
    assert gen_seen["env"]["btl_exc"] is None
    assert gen_seen["env"]["oob_exc"] == DEFAULT_OMPI_TCP_IF_EXCLUDE
    assert gen_seen["env"]["pmix_exc"] == DEFAULT_OMPI_TCP_IF_EXCLUDE
    assert "OMPI_MCA_btl_tcp_if_include" in gen_seen["x_vars"]
    assert "OMPI_MCA_btl_tcp_if_exclude" not in gen_seen["x_vars"]
    assert "OMPI_MCA_oob_tcp_if_exclude" in gen_seen["x_vars"]
    assert "PMIX_MCA_ptl_base_if_exclude" in gen_seen["x_vars"]


def test_gang_multinode_ompi_dynamic_kernel_route_whitelist(tmp_path: Path) -> None:
    """Verify dynamic kernel-route OpenMPI/PMIx interface whitelist detection, fallbacks, and E2E propagation."""
    import socket

    detect_subshell_script = "\n".join(
        ["#!/usr/bin/env bash", "set -euo pipefail", *_render_ompi_primary_if_detect_lines()]
    )
    detect_shim_script = "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            *_render_ompi_primary_if_detect_lines(is_rank_shim=True),
        ]
    )
    _check_shell_syntax(detect_subshell_script, tmp_path, "ompi_if_detect_subshell.sh")
    _check_shell_syntax(detect_shim_script, tmp_path, "ompi_if_detect_rank_shim.sh")

    probe_keys = (
        "OMPI_MCA_btl_tcp_if_include",
        "OMPI_MCA_btl_tcp_if_exclude",
        "OMPI_MCA_oob_tcp_if_include",
        "OMPI_MCA_oob_tcp_if_exclude",
        "PMIX_MCA_ptl_base_if_include",
        "PMIX_MCA_ptl_base_if_exclude",
        "_PERFOPT_OMPI_IF_AUTO",
    )

    def _run_detect_snippet(
        script_body: str,
        *,
        env: dict[str, str],
    ) -> dict[str, str | None]:
        out_file = tmp_path / f"probe-{len(list(tmp_path.glob('probe-*.json')))}.json"
        dump_cmd = (
            f"{shlex.quote(sys.executable)} -c "
            + shlex.quote(
                "import json, os, sys; "
                f"keys = {probe_keys!r}; "
                "open(sys.argv[1], 'w', encoding='utf-8').write("
                "json.dumps({k: os.environ.get(k) for k in keys}))"
            )
            + f" {shlex.quote(str(out_file))}"
        )
        full_script = f"{script_body}\n{dump_cmd}\n"
        proc = subprocess.run(
            ["bash", "-c", full_script],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
        return json.loads(out_file.read_text(encoding="utf-8"))

    # 1. Mock `ip -o route get` returning bond0 -> sets all three *_if_include=bond0,
    #    unsets all pre-existing *_if_exclude, and takes precedence over stale NCCL_SOCKET_IFNAME.
    fake_bin_bond = tmp_path / "fake-bin-bond"
    fake_bin_bond.mkdir()
    ip_log = tmp_path / "ip_calls_bond.log"
    (fake_bin_bond / "ip").write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$*" >> {shlex.quote(str(ip_log))}\n'
        'if [[ "$1" == "-o" && "$2" == "route" && "$3" == "get" && "$4" == "10.20.30.40" ]]; then\n'
        '  echo "10.20.30.40 via 10.20.30.1 dev bond0 src 10.20.30.11 uid 0"\n'
        "  exit 0\n"
        "fi\n"
        "exit 1\n",
        encoding="utf-8",
    )
    (fake_bin_bond / "ip").chmod(0o755)

    seen_bond = _run_detect_snippet(
        detect_subshell_script,
        env={
            "PATH": f"{fake_bin_bond}:/usr/bin:/bin",
            "INST_HOSTS": "10.20.30.11:4,10.20.30.40:4",
            "INST_MASTER_ADDR": "10.20.30.11",
            "PERFOPT_MASTER_ADDR": "10.20.30.11",
            "OMPI_MCA_btl_tcp_if_exclude": "lo,docker0",
            "OMPI_MCA_oob_tcp_if_exclude": "lo,docker0",
            "PMIX_MCA_ptl_base_if_exclude": "lo,docker0",
            "NCCL_SOCKET_IFNAME": "eth0",
        },
    )
    assert seen_bond["OMPI_MCA_btl_tcp_if_include"] == "bond0"
    assert seen_bond["OMPI_MCA_oob_tcp_if_include"] == "bond0"
    assert seen_bond["PMIX_MCA_ptl_base_if_include"] == "bond0"
    assert seen_bond["OMPI_MCA_btl_tcp_if_exclude"] is None
    assert seen_bond["OMPI_MCA_oob_tcp_if_exclude"] is None
    assert seen_bond["PMIX_MCA_ptl_base_if_exclude"] is None
    assert seen_bond["_PERFOPT_OMPI_IF_AUTO"] == "1"
    assert ip_log.read_text(encoding="utf-8").strip() == "-o route get 10.20.30.40"

    # 2. When `ip` returns empty / is unavailable AND Python fallback produces empty,
    #    gracefully falls back to expanded DEFAULT_OMPI_TCP_IF_EXCLUDE (including cni0, dummy0, ib).
    fake_bin_empty = tmp_path / "fake-bin-empty"
    fake_bin_empty.mkdir()
    (fake_bin_empty / "ip").write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    (fake_bin_empty / "ip").chmod(0o755)
    (fake_bin_empty / "python3").write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    (fake_bin_empty / "python3").chmod(0o755)
    (fake_bin_empty / "python").write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    (fake_bin_empty / "python").chmod(0o755)

    seen_fallback = _run_detect_snippet(
        detect_subshell_script,
        env={
            "PATH": f"{fake_bin_empty}:/usr/bin:/bin",
            "INST_HOSTS": "10.20.30.11:4,10.20.30.40:4",
            "INST_MASTER_ADDR": "10.20.30.11",
            "PERFOPT_MASTER_ADDR": "10.20.30.11",
            "NCCL_SOCKET_IFNAME": "^lo,docker0",
        },
    )
    assert seen_fallback["OMPI_MCA_btl_tcp_if_include"] is None
    assert seen_fallback["OMPI_MCA_oob_tcp_if_include"] is None
    assert seen_fallback["PMIX_MCA_ptl_base_if_include"] is None
    for exc_key in (
        "OMPI_MCA_btl_tcp_if_exclude",
        "OMPI_MCA_oob_tcp_if_exclude",
        "PMIX_MCA_ptl_base_if_exclude",
    ):
        assert seen_fallback[exc_key] == DEFAULT_OMPI_TCP_IF_EXCLUDE
        for tok in ("docker0", "cni0", "flannel.1", "kube-ipvs0", "dummy0", "ib"):
            assert tok in (seen_fallback[exc_key] or "").split(",")

    # 2b. When `ip` fails but Python UDP/route fallback is available on a host with a non-loopback route,
    #     pure-Python fallback detects a non-loopback interface name or /32 CIDR without `ip`.
    can_udp_route = False
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe_sock:
            probe_sock.connect(("192.0.2.1", 9))
            local_addr = probe_sock.getsockname()[0]
            can_udp_route = bool(local_addr) and not local_addr.startswith("127.")
    except OSError:
        can_udp_route = False

    if can_udp_route:
        fake_bin_no_ip = tmp_path / "fake-bin-no-ip"
        fake_bin_no_ip.mkdir()
        (fake_bin_no_ip / "ip").write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
        (fake_bin_no_ip / "ip").chmod(0o755)
        (fake_bin_no_ip / "python3").symlink_to(sys.executable)

        seen_py_fallback = _run_detect_snippet(
            detect_subshell_script,
            env={
                "PATH": f"{fake_bin_no_ip}:/usr/bin:/bin",
                "INST_HOSTS": "10.20.30.11:4,192.0.2.1:4",
                "INST_MASTER_ADDR": "10.20.30.11",
                "PERFOPT_MASTER_ADDR": "10.20.30.11",
            },
        )
        detected = seen_py_fallback["OMPI_MCA_btl_tcp_if_include"]
        assert detected and detected != "lo"
        assert seen_py_fallback["OMPI_MCA_oob_tcp_if_include"] == detected
        assert seen_py_fallback["PMIX_MCA_ptl_base_if_include"] == detected
        assert seen_py_fallback["OMPI_MCA_btl_tcp_if_exclude"] is None
        assert seen_py_fallback["OMPI_MCA_oob_tcp_if_exclude"] is None
        assert seen_py_fallback["PMIX_MCA_ptl_base_if_exclude"] is None

    # 2c. When route probes fail, a verified single-interface NCCL_SOCKET_IFNAME is used as fallback
    #     while multi-interface comma lists are ignored.
    seen_nccl_multi = _run_detect_snippet(
        detect_subshell_script,
        env={
            "PATH": f"{fake_bin_empty}:/usr/bin:/bin",
            "INST_HOSTS": "10.20.30.11:4,10.20.30.40:4",
            "INST_MASTER_ADDR": "10.20.30.11",
            "PERFOPT_MASTER_ADDR": "10.20.30.11",
            "NCCL_SOCKET_IFNAME": "eth0,eth1",
        },
    )
    assert seen_nccl_multi["OMPI_MCA_btl_tcp_if_include"] is None
    assert seen_nccl_multi["OMPI_MCA_btl_tcp_if_exclude"] == DEFAULT_OMPI_TCP_IF_EXCLUDE

    sys_net = Path("/sys/class/net")
    real_non_lo = (
        sorted(p.name for p in sys_net.iterdir() if p.name != "lo") if sys_net.is_dir() else []
    )
    if real_non_lo:
        chosen_if = real_non_lo[0]
        seen_nccl_single = _run_detect_snippet(
            detect_subshell_script,
            env={
                "PATH": f"{fake_bin_empty}:/usr/bin:/bin",
                "INST_HOSTS": "10.20.30.11:4,10.20.30.40:4",
                "INST_MASTER_ADDR": "10.20.30.11",
                "PERFOPT_MASTER_ADDR": "10.20.30.11",
                "NCCL_SOCKET_IFNAME": f"={chosen_if}",
            },
        )
        assert seen_nccl_single["OMPI_MCA_btl_tcp_if_include"] == chosen_if
        assert seen_nccl_single["OMPI_MCA_oob_tcp_if_include"] == chosen_if
        assert seen_nccl_single["PMIX_MCA_ptl_base_if_include"] == chosen_if
        assert seen_nccl_single["OMPI_MCA_btl_tcp_if_exclude"] is None

    # 3. Explicit user OMPI_MCA_btl_tcp_if_include=eth9 is strictly preserved,
    #    OMPI_MCA_btl_tcp_if_exclude is unset, and `ip` is not invoked.
    ip_log_explicit = tmp_path / "ip_calls_explicit.log"
    fake_bin_explicit = tmp_path / "fake-bin-explicit"
    fake_bin_explicit.mkdir()
    (fake_bin_explicit / "ip").write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$*" >> {shlex.quote(str(ip_log_explicit))}\n'
        'echo "10.20.30.40 via 10.20.30.1 dev bond0 src 10.20.30.11 uid 0"\n',
        encoding="utf-8",
    )
    (fake_bin_explicit / "ip").chmod(0o755)

    seen_explicit = _run_detect_snippet(
        detect_subshell_script,
        env={
            "PATH": f"{fake_bin_explicit}:/usr/bin:/bin",
            "INST_HOSTS": "10.20.30.11:4,10.20.30.40:4",
            "INST_MASTER_ADDR": "10.20.30.11",
            "PERFOPT_MASTER_ADDR": "10.20.30.11",
            "OMPI_MCA_btl_tcp_if_include": "eth9",
            "OMPI_MCA_btl_tcp_if_exclude": "lo,docker0",
        },
    )
    assert seen_explicit["OMPI_MCA_btl_tcp_if_include"] == "eth9"
    assert seen_explicit["OMPI_MCA_btl_tcp_if_exclude"] is None
    assert not ip_log_explicit.exists()

    # 4. Full E2E 2N Gang script with fake `getent` + fake `ip`:
    #    - Node 0 detects `bond0` toward node-peer-1, wipes stale container exclude, and passes ONLY
    #      `-x *_if_include` (zero `*_if_exclude`) to mpirun.
    #    - Remote Node 1 rank_shim (rank 4) re-probes toward PERFOPT_MASTER_ADDR (node-lead-0) after
    #      sourcing gang_common_env.sh (containing stale exclude) and resolves its own interface `ens1f0`.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        free_port = int(s.getsockname()[1])

    spool_dir = tmp_path / "spool-dyn-e2e"
    stage_compute_runtime(spool_dir)
    run_dir = tmp_path / "run-dyn-e2e"
    out_dir = run_dir / "out"
    workdir = tmp_path / "repo-dyn-e2e"
    workdir.mkdir()
    local_tmp = tmp_path / "tmp-dyn-e2e"
    local_tmp.mkdir()
    fake_bin_e2e = tmp_path / "fake-bin-dyn-e2e"
    fake_bin_e2e.mkdir()
    mpirun_capture = tmp_path / "mpirun-dyn-e2e.json"
    rank0_capture = tmp_path / "rank0-dyn-e2e.json"
    rank_capture = tmp_path / "rank-dyn-e2e.json"

    (fake_bin_e2e / "getent").write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == "ahostsv4" && "$2" == "node-peer-1" ]]; then\n'
        '  echo "10.20.30.40     STREAM node-peer-1"\n'
        "  exit 0\n"
        "fi\n"
        'if [[ "$1" == "ahostsv4" && "$2" == "node-lead-0" ]]; then\n'
        '  echo "10.20.30.11     STREAM node-lead-0"\n'
        "  exit 0\n"
        "fi\n"
        "exit 2\n",
        encoding="utf-8",
    )
    (fake_bin_e2e / "getent").chmod(0o755)
    (fake_bin_e2e / "ip").write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == "-o" && "$2" == "route" && "$3" == "get" ]]; then\n'
        '  if [[ "$4" == "10.20.30.40" ]]; then\n'
        '    echo "10.20.30.40 via 10.20.30.1 dev bond0 src 10.20.30.11 uid 0"\n'
        "    exit 0\n"
        '  elif [[ "$4" == "10.20.30.11" ]]; then\n'
        '    echo "10.20.30.11 via 10.20.30.1 dev ens1f0 src 10.20.30.40 uid 0"\n'
        "    exit 0\n"
        "  fi\n"
        "fi\n"
        "exit 1\n",
        encoding="utf-8",
    )
    (fake_bin_e2e / "ip").chmod(0o755)

    e2e_keys = (
        *probe_keys,
        "PERFOPT_INST_HOSTS",
        "PMIX_RANK",
        "SLURM_JOB_ID",
    )
    e2e_probe_py = (
        "import json, os, sys; "
        "open(sys.argv[1], 'w', encoding='utf-8').write("
        f"json.dumps({{k: os.environ.get(k) for k in {e2e_keys!r}}}))"
    )
    (fake_bin_e2e / "mpirun").write_text(
        f"#!{sys.executable}\n"
        "import json, os, subprocess, sys\n"
        "from pathlib import Path\n"
        "argv = sys.argv[1:]\n"
        "x_vars = [argv[i + 1] for i, a in enumerate(argv) if a == '-x' and i + 1 < len(argv)]\n"
        f"env_snap = {{k: os.environ.get(k) for k in {e2e_keys!r}}}\n"
        f"Path({str(mpirun_capture)!r}).write_text("
        "json.dumps({'argv': argv, 'x_vars': x_vars, 'env': env_snap}), encoding='utf-8')\n"
        "idx = argv.index('bash')\n"
        "shim_cmd = argv[idx : idx + 4]\n"
        "base_rank_env = {\n"
        "    'PATH': os.environ['PATH'],\n"
        "    'HOME': os.environ['HOME'],\n"
        "    'TMPDIR': os.environ['TMPDIR'],\n"
        "    'OMPI_COMM_WORLD_LOCAL_RANK': '0',\n"
        "    'OMPI_COMM_WORLD_SIZE': '8',\n"
        "    'PERFOPT_MASTER_ADDR': os.environ['PERFOPT_MASTER_ADDR'],\n"
        "    'PERFOPT_MASTER_PORT': os.environ['PERFOPT_MASTER_PORT'],\n"
        "    'PERFOPT_WORLD_SIZE': os.environ['PERFOPT_WORLD_SIZE'],\n"
        "    'PERFOPT_GPUS_PER_NODE': os.environ['PERFOPT_GPUS_PER_NODE'],\n"
        "}\n"
        "for xv in x_vars:\n"
        "    if xv in os.environ:\n"
        "        base_rank_env[xv] = os.environ[xv]\n"
        f"subprocess.run(shim_cmd + [{sys.executable!r}, '-c', {e2e_probe_py!r}, {str(rank0_capture)!r}], "
        "env={**base_rank_env, 'OMPI_COMM_WORLD_RANK': '0'}, check=True)\n"
        f"subprocess.run(shim_cmd + [{sys.executable!r}, '-c', {e2e_probe_py!r}, {str(rank_capture)!r}], "
        "env={**base_rank_env, 'OMPI_COMM_WORLD_RANK': '4'}, check=True)\n"
        "sys.exit(42)\n",
        encoding="utf-8",
    )
    (fake_bin_e2e / "mpirun").chmod(0o755)

    e2e_plan = build_gang_job_script(
        job_id="gang-dyn-whitelist",
        container_workdir=str(workdir),
        container_run_dir=str(run_dir),
        container_out_dir=str(out_dir),
        container_spool_dir=str(spool_dir),
        deployment="agg",
        total_gpus=8,
        gpus_per_node=4,
        base_config_yaml=yaml.safe_dump({"tensor_parallel_size": 8, "pipeline_parallel_size": 1}),
        env={"OMPI_MCA_btl_tcp_if_exclude": "lo,docker0"},
        ready_timeout_s=1800,
        python_bin=sys.executable,
        token="tok-dyn-whitelist",
        py_rsh_port=free_port,
    )
    _check_shell_syntax(e2e_plan.script, tmp_path, "gang_dyn_whitelist.sh")
    run_dir.mkdir(parents=True, exist_ok=True)
    tok_file = run_dir / "py_rsh.token"
    tok_file.write_text(e2e_plan.py_rsh_token + "\n", encoding="utf-8")
    tok_file.chmod(0o600)
    (run_dir / "gang_ready").mkdir(parents=True, exist_ok=True)
    (run_dir / "gang_ready" / "node_1.ready").write_text("node-peer-1\n", encoding="utf-8")

    e2e_res = subprocess.run(
        ["bash", "-c", e2e_plan.script],
        env={
            "PATH": f"{fake_bin_e2e}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "TMPDIR": str(local_tmp),
            "SLURM_JOB_ID": "990002",
            "PMIX_RANK": "0",
            "MV2FLOW_JOB_NODE_RANK": "0",
            "MV2FLOW_JOB_NODES": "2",
            "MV2FLOW_JOB_HOSTS": "node-lead-0,node-peer-1",
            "MV2FLOW_JOB_MASTER": "node-lead-0",
        },
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert e2e_res.returncode == 42, e2e_res.stderr
    mp_dyn = json.loads(mpirun_capture.read_text(encoding="utf-8"))
    rank0_dyn = json.loads(rank0_capture.read_text(encoding="utf-8"))
    rank_dyn = json.loads(rank_capture.read_text(encoding="utf-8"))

    assert mp_dyn["env"]["OMPI_MCA_btl_tcp_if_include"] == "bond0"
    assert mp_dyn["env"]["OMPI_MCA_oob_tcp_if_include"] == "bond0"
    assert mp_dyn["env"]["PMIX_MCA_ptl_base_if_include"] == "bond0"
    assert mp_dyn["env"]["OMPI_MCA_btl_tcp_if_exclude"] is None
    assert mp_dyn["env"]["OMPI_MCA_oob_tcp_if_exclude"] is None
    assert mp_dyn["env"]["PMIX_MCA_ptl_base_if_exclude"] is None
    assert mp_dyn["env"]["PMIX_RANK"] is None
    assert mp_dyn["env"]["SLURM_JOB_ID"] is None
    assert mp_dyn["x_vars"].count("OMPI_MCA_btl_tcp_if_include") == 1
    assert mp_dyn["x_vars"].count("OMPI_MCA_oob_tcp_if_include") == 1
    assert mp_dyn["x_vars"].count("PMIX_MCA_ptl_base_if_include") == 1
    assert "OMPI_MCA_btl_tcp_if_exclude" not in mp_dyn["x_vars"]
    assert "OMPI_MCA_oob_tcp_if_exclude" not in mp_dyn["x_vars"]
    assert "PMIX_MCA_ptl_base_if_exclude" not in mp_dyn["x_vars"]
    assert "PERFOPT_INST_HOSTS" in mp_dyn["x_vars"]
    assert "_PERFOPT_OMPI_IF_AUTO" in mp_dyn["x_vars"]

    # Local node 0 rank_shim (rank 0) selects peer node-peer-1 -> bond0 and wipes stale exclude.
    assert rank0_dyn["OMPI_MCA_btl_tcp_if_include"] == "bond0"
    assert rank0_dyn["OMPI_MCA_oob_tcp_if_include"] == "bond0"
    assert rank0_dyn["PMIX_MCA_ptl_base_if_include"] == "bond0"
    assert rank0_dyn["OMPI_MCA_btl_tcp_if_exclude"] is None
    assert rank0_dyn["OMPI_MCA_oob_tcp_if_exclude"] is None
    assert rank0_dyn["PMIX_MCA_ptl_base_if_exclude"] is None
    assert rank0_dyn["_PERFOPT_OMPI_IF_AUTO"] is None

    # Remote node 1 rank_shim (rank 4) selects master node-lead-0 -> ens1f0 and wipes stale exclude.
    assert rank_dyn["OMPI_MCA_btl_tcp_if_include"] == "ens1f0"
    assert rank_dyn["OMPI_MCA_oob_tcp_if_include"] == "ens1f0"
    assert rank_dyn["PMIX_MCA_ptl_base_if_include"] == "ens1f0"
    assert rank_dyn["OMPI_MCA_btl_tcp_if_exclude"] is None
    assert rank_dyn["OMPI_MCA_oob_tcp_if_exclude"] is None
    assert rank_dyn["PMIX_MCA_ptl_base_if_exclude"] is None
    assert rank_dyn["_PERFOPT_OMPI_IF_AUTO"] is None
    assert rank_dyn["PMIX_RANK"] is None
    assert rank_dyn["SLURM_JOB_ID"] is None
