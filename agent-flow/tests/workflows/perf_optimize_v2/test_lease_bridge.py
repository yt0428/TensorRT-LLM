# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for perf_optimize_v2.execution.lease_bridge."""

from __future__ import annotations

import errno
import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

import pytest

from agent_flow.workflows.perf_optimize_v2.execution import BrokerStepSpec as ExportedBrokerStepSpec
from agent_flow.workflows.perf_optimize_v2.execution import (
    LeaseDemandDecision as ExportedLeaseDemandDecision,
)
from agent_flow.workflows.perf_optimize_v2.execution import (
    ensure_capacity_for_pending as exported_ensure_capacity_for_pending,
)
from agent_flow.workflows.perf_optimize_v2.execution import (
    parse_pending_spool_demands as exported_parse_pending_spool_demands,
)
from agent_flow.workflows.perf_optimize_v2.execution import (
    reconcile_orphaned_pending_jobs as exported_reconcile_orphaned_pending_jobs,
)
from agent_flow.workflows.perf_optimize_v2.execution import (
    render_multistep_sbatch as exported_render_multistep_sbatch,
)
from agent_flow.workflows.perf_optimize_v2.execution.lease_bridge import (
    BROKER_BUSY_RC,
    BROKER_INDETERMINATE_RC,
    DEFAULT_BROKER_BUSY_RETRY_DELAYS_S,
    DEFAULT_HEAD_NODE_ENV,
    DEFAULT_PENDING_QUEUE_FAILOVER_S,
    DEFAULT_SLURM_TIMEOUT_S,
    DEFAULT_STALLED_IDLE_WITH_PENDING_S,
    ENV_BROKER_CLI,
    ENV_BROKER_HEAD_NODE_ENV,
    ENV_SCRATCH_MOUNT,
    ENV_SLURM_HELPER,
    ENV_SLURM_HELPER_ARGS,
    ENV_SLURM_PYTHON,
    MAINTENANCE_REASON_TOKENS,
    PENDING_QUEUE_FAILOVER_REASON,
    SITE_MAINTENANCE_FILENAME,
    SUBMITTED_LEASES_FILENAME,
    AccessPreflightResult,
    BrokerLeaseBackend,
    BrokerStepSpec,
    CommandOutput,
    LeaseDemandDecision,
    LeaseSpec,
    LeaseState,
    LeaseSupervisor,
    clear_site_maintenance,
    default_broker_cli,
    default_broker_head_node_env,
    default_scratch_mount,
    ensure_capacity_for_pending,
    is_enroot_registry_uri,
    is_maintenance_reason,
    list_active_slurm_jobs,
    make_slurm_runner,
    normalize_enroot_image,
    parse_pending_spool_demands,
    read_site_maintenance,
    reclaim_idle_leases,
    render_multistep_sbatch,
    render_slurm_lease_sbatch,
    run_access_preflight,
    write_site_maintenance,
)
from agent_flow.workflows.perf_optimize_v2.spec.site_schema import (
    AccessSpec,
    SiteSchemaError,
    merge_site_into_task,
    validate_site_dict,
)


def _sample_lease_spec(tmp_path: Path, *, nodes: int = 1, role: str = "bench") -> LeaseSpec:
    spool = tmp_path / f"spool-{role}"
    return LeaseSpec(
        cluster="cluster-a",
        role=role,  # type: ignore[arg-type]
        spool=str(spool),
        nodes=nodes,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        qos="perf-qos",
        constraint="gpu-4x",
        wall_time="04:00:00",
        container_image="/raid/images/trtllm.sqsh",
        mounts=("/data/models/sample:/mnt/checkpoint:ro",),
        scratch_mount="/shared/scratch",
        autotuner_cache_dir="/shared/scratch/caches/autotuner/cache.json",
        triton_cache_dir="/shared/scratch/caches/triton",
        flashinfer_cache_dir="/shared/scratch/caches/flashinfer",
        exclude_nodes=("node-01",),
        exclusive=(role == "bench"),
    )


def _write_watcher(
    spool: Path,
    *,
    watcher: str,
    slurm_job: str,
    alive_epoch: float,
    ends_at_epoch: float | None,
    handover: dict | None = None,
    devices: list[str] | None = None,
    free: list[str] | None = None,
    running: list[dict[str, Any]] | None = None,
    remaining_s: float | None = None,
) -> Path:
    wdir = spool / "watchers"
    wdir.mkdir(parents=True, exist_ok=True)
    path = wdir / f"{watcher}.json"
    dev_list = ["0", "1", "2", "3"] if devices is None else list(devices)
    free_list = list(dev_list) if free is None else list(free)
    payload: dict[str, Any] = {
        "watcher": watcher,
        "session": "bench-pool",
        "slurm_job": slurm_job,
        "alive_epoch": alive_epoch,
        "ends_at_epoch": ends_at_epoch,
        "devices": dev_list,
        "free": free_list,
        "handover": handover,
    }
    if running is not None:
        payload["running"] = list(running)
    if remaining_s is not None:
        payload["remaining_s"] = remaining_s
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_render_slurm_lease_sbatch_and_bash_syntax(tmp_path: Path) -> None:
    spec = _sample_lease_spec(tmp_path, nodes=2, role="bench")
    entry = tmp_path / "spool-bench" / "session_entry.sh"
    lead = tmp_path / "spool-bench" / "session_lead.sh"

    sbatch = render_slurm_lease_sbatch(spec, entry, lead_script=lead)

    # Required SLURM directives for Pyxis/Enroot container leases.
    assert "#SBATCH --nodes=2" in sbatch
    assert "#SBATCH --ntasks-per-node=1" in sbatch
    assert "#SBATCH --gres=gpu:4" in sbatch
    assert "#SBATCH --time=04:00:00" in sbatch
    assert "#SBATCH --partition=gpu-part" in sbatch
    assert "#SBATCH --account=perf-acct" in sbatch
    assert "#SBATCH --qos=perf-qos" in sbatch
    assert "#SBATCH --constraint=gpu-4x" in sbatch
    assert "#SBATCH --exclude=node-01" in sbatch
    assert "#SBATCH --exclusive" in sbatch

    # Pyxis/Enroot image + scratch mount + AutoTuner cache + session_entry & lead + stop marker.
    assert "--container-image=" in sbatch
    assert "/raid/images/trtllm.sqsh" in sbatch
    assert "/shared/scratch:/shared/scratch" in sbatch
    assert "/data/models/sample:/mnt/checkpoint:ro" in sbatch
    assert "TLLM_AUTOTUNER_CACHE_PATH=" in sbatch
    assert "/shared/scratch/caches/autotuner/cache.json" in sbatch
    assert str(entry) in sbatch
    assert str(lead) in sbatch
    assert "lease.stop" in sbatch
    # Must NEVER hardcode CUDA_VISIBLE_DEVICES=0 (preserve Slurm-assigned GPU indices).
    assert "CUDA_VISIBLE_DEVICES=0" not in sbatch

    # Rendered sbatch passes `bash -n` syntax validation.
    sbatch_file = tmp_path / "lease.sbatch"
    sbatch_file.write_text(sbatch, encoding="utf-8")
    syntax = subprocess.run(
        ["bash", "-n", str(sbatch_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax.returncode == 0, syntax.stderr


def test_lease_spec_defaults_and_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_SCRATCH_MOUNT, raising=False)
    monkeypatch.delenv(ENV_SLURM_HELPER, raising=False)
    monkeypatch.delenv(ENV_SLURM_PYTHON, raising=False)

    spec = LeaseSpec(spool="/raid/tmp/perf-opt-v2/spools/bench")
    assert spec.cluster == "slurm"
    assert spec.scratch_mount == ""
    assert default_scratch_mount() == ""
    assert spec.resolved_mounts() == (
        "/raid/tmp/perf-opt-v2/spools/bench:/raid/tmp/perf-opt-v2/spools/bench",
    )

    monkeypatch.setenv(ENV_SCRATCH_MOUNT, "/shared/scratch")
    assert default_scratch_mount() == "/shared/scratch"

    # make_slurm_runner uses helper when PERFOPT_SLURM_HELPER is set, else runs directly.
    seen: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        del kwargs
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    native_runner = make_slurm_runner()
    assert native_runner(["squeue", "--me"]).returncode == 0
    assert seen[-1] == ["squeue", "--me"]

    monkeypatch.setenv(ENV_SLURM_HELPER, "/opt/slurm_helper.py")
    monkeypatch.setenv(ENV_SLURM_PYTHON, "/opt/venv/bin/python")
    helper_runner = make_slurm_runner(target="login", timeout_seconds=45)
    assert helper_runner(["squeue", "--me"]).returncode == 0
    assert seen[-1] == [
        "/opt/venv/bin/python",
        "/opt/slurm_helper.py",
        "exec",
        "--target",
        "login",
        "--timeout-seconds",
        "45",
        "--",
        "squeue",
        "--me",
    ]


def test_lease_state_serialization_and_validation(tmp_path: Path) -> None:
    spec = _sample_lease_spec(tmp_path, role="dev")
    state = LeaseState.from_spec(spec, job_id="77001", status="RUNNING", attempt_id="att-1")
    path = tmp_path / "lease_state.json"
    state.save(path)
    loaded = LeaseState.load(path)
    assert loaded == state
    assert loaded.role == "dev"
    assert loaded.job_id == "77001"

    with pytest.raises(ValueError, match="invalid lease role"):
        LeaseSpec(role="invalid", spool=str(tmp_path))  # type: ignore[arg-type]


class _FakeSlurmCluster:
    """In-memory fake Slurm cluster for deterministic LeaseSupervisor tests."""

    def __init__(self, start_job_id: int = 9001) -> None:
        self.next_id = start_job_id
        self.jobs: dict[str, str] = {}
        self.calls: list[tuple[str, ...]] = []
        self.query_timeout_jobs: set[str] = set()
        self.next_query_error: CommandOutput | None = None

    def _is_sbatch_call(self, cmd: tuple[str, ...]) -> bool:
        return cmd[0] == "sbatch" or (
            cmd[0] in ("sh", "bash") and len(cmd) >= 3 and "sbatch --parsable" in cmd[2]
        )

    def sbatch_count(self) -> int:
        return sum(1 for c in self.calls if self._is_sbatch_call(c))

    def runner(self, argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        self.calls.append(cmd)
        prog = cmd[0]
        if prog in ("sh", "bash") and len(cmd) >= 3 and cmd[1] == "-c":
            script = cmd[2]
            if "JOB_STATE:" in script:
                if self.next_query_error is not None:
                    err = self.next_query_error
                    self.next_query_error = None
                    return err
                m = re.search(r"for jid in ([^;]+);", script)
                raw_ids = m.group(1).split() if m else []
                jids = [j.strip("'\"") for j in raw_ids]
                if any(j in self.query_timeout_jobs for j in jids):
                    return CommandOutput(returncode=124, stderr="timed out")
                lines: list[str] = []
                for jid in jids:
                    st = self.jobs.get(jid, "")
                    if st in ("PENDING", "CONFIGURING", "RUNNING", "COMPLETING"):
                        lines.append(f"JOB_STATE:{jid}:SQUEUE:{st}")
                    elif st:
                        lines.append(f"JOB_STATE:{jid}:SACCT:{st}")
                    else:
                        lines.append(f"JOB_STATE:{jid}:NONE:NOT_FOUND")
                return CommandOutput(returncode=0, stdout="\n".join(lines) + "\n")
            if "sbatch --parsable" in script:
                jid = str(self.next_id)
                self.next_id += 1
                self.jobs[jid] = "PENDING"
                return CommandOutput(returncode=0, stdout=f"{jid};cluster-a\n")
        if prog == "sbatch":
            jid = str(self.next_id)
            self.next_id += 1
            self.jobs[jid] = "PENDING"
            return CommandOutput(returncode=0, stdout=f"{jid};cluster-a\n")
        if prog == "scancel":
            jid = cmd[1]
            self.jobs[jid] = "CANCELLED"
            return CommandOutput(returncode=0, stdout="")
        return CommandOutput(returncode=1, stderr=f"unexpected command: {cmd}")


def test_lease_supervisor_full_handover_lifecycle(tmp_path: Path) -> None:
    """Test IDLE -> RECOVER_STALE -> PENDING -> RUNNING -> SUBMIT_SUCCESSOR -> RELEASE_EXPIRED."""
    spec = _sample_lease_spec(tmp_path, nodes=1, role="bench")
    spool = Path(spec.spool)
    spool.mkdir(parents=True)
    entry = spool / "session_entry.sh"
    entry.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")

    fake = _FakeSlurmCluster(start_job_id=9001)
    sup = LeaseSupervisor(spec, entry, runner=fake.runner)
    now = time.time()

    # 1. Dry inspect on IDLE -> RECOVER_STALE without submitting.
    dry = sup.inspect_lease_and_spool(now=now, execute=False)
    assert dry.action == "RECOVER_STALE"
    assert dry.executed is False
    assert fake.sbatch_count() == 0

    # 2. Execute recovery -> submits initial lease job 9001, creates lease-logs, persists state.
    d1 = sup.reconcile(now=now)
    assert d1.action == "RECOVER_STALE"
    assert d1.executed is True
    assert d1.state.job_id == "9001"
    assert d1.state.status == "PENDING"
    assert d1.state.attempt_id.startswith("att-")
    assert Path(d1.state.sbatch_path).is_file()
    assert (spool / "lease-logs").is_dir()
    persisted = LeaseState.load(sup.state_path)
    assert persisted.job_id == "9001"

    # 3. While job 9001 is PENDING -> NOOP (no duplicate sbatch).
    sbatch_count_before = fake.sbatch_count()
    d2 = sup.reconcile(now=now + 10)
    assert d2.action == "NOOP"
    assert d2.state.status == "PENDING"
    assert fake.sbatch_count() == sbatch_count_before

    # 4. Job 9001 transitions to RUNNING with healthy watcher -> NOOP.
    fake.jobs["9001"] = "RUNNING"
    _write_watcher(
        spool,
        watcher="node0-100",
        slurm_job="9001",
        alive_epoch=now + 30,
        ends_at_epoch=now + 14400,
    )
    d3 = sup.reconcile(now=now + 35)
    assert d3.action == "NOOP"
    assert d3.state.status == "RUNNING"
    assert d3.session_health.state == "HEALTHY"

    # 5. Watcher enters handover (SESSION_ENDING) -> SUBMIT_SUCCESSOR spawns 9002 on SAME spool!
    _write_watcher(
        spool,
        watcher="node0-100",
        slurm_job="9001",
        alive_epoch=now + 12000,
        ends_at_epoch=now + 13200,
        handover={"since": "2026-12-07T03:20:00Z"},
    )
    d4 = sup.reconcile(now=now + 12005)
    assert d4.action == "SUBMIT_SUCCESSOR"
    assert d4.executed is True
    assert d4.successor_job_id == "9002"
    assert d4.state.job_id == "9001"
    assert d4.state.successor_job_id == "9002"
    assert d4.state.status == "HANDOVER"
    assert fake.jobs["9002"] == "PENDING"
    ack_file = spool / "handover" / "acks" / "9001.json"
    assert ack_file.is_file()
    ack = json.loads(ack_file.read_text(encoding="utf-8"))
    assert ack["successor_job_id"] == "9002"

    # 6. Next poll while 9002 is still PENDING -> coalesced single query + NOOP (no double successor!).
    calls_before_coalesced = len(fake.calls)
    sbatch_count_after_succ = fake.sbatch_count()
    d5 = sup.reconcile(now=now + 12020)
    assert d5.action == "NOOP"
    assert d5.state.status == "HANDOVER"
    assert d5.state.successor_job_id == "9002"
    assert fake.sbatch_count() == sbatch_count_after_succ
    assert len(fake.calls) - calls_before_coalesced == 1  # Coalesced primary+successor query!

    # 7. Successor 9002 becomes live watcher while 9001 is still RUNNING -> RELEASE_EXPIRED!
    fake.jobs["9002"] = "RUNNING"
    _write_watcher(
        spool,
        watcher="node1-200",
        slurm_job="9002",
        alive_epoch=now + 12100,
        ends_at_epoch=now + 26500,
    )
    d6 = sup.reconcile(now=now + 12105)
    assert d6.action == "RELEASE_EXPIRED"
    assert d6.executed is True
    assert d6.state.job_id == "9002"
    assert d6.state.successor_job_id == ""
    assert d6.state.status == "RUNNING"
    assert "9001" in d6.state.previous_job_ids
    assert fake.jobs["9001"] == "CANCELLED"
    assert (spool / "lease.stop.9001").is_file()

    # Final persisted lease_state.json reflects promoted successor cleanly.
    final_persisted = LeaseState.load(sup.state_path)
    assert final_persisted.job_id == "9002"
    assert final_persisted.status == "RUNNING"


def test_lease_bridge_multicluster_g1_g2_g3_g5_g10_and_unknown_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify G1 use_gres=False, G2 dedup, G3 UNKNOWN->NOOP, G5 Enroot URI, and G10 step_args."""
    # G5: Enroot image URI normalization (idempotent).
    assert normalize_enroot_image("/raid/images/runtime.sqsh") == "/raid/images/runtime.sqsh"
    assert not is_enroot_registry_uri("/raid/images/runtime.sqsh")
    assert (
        normalize_enroot_image("docker://nvcr.io/nvidia/tensorrt-llm/release:latest")
        == "docker://nvcr.io#nvidia/tensorrt-llm/release:latest"
    )
    assert (
        normalize_enroot_image("docker://nvcr.io#nvidia/tensorrt-llm/release:latest")
        == "docker://nvcr.io#nvidia/tensorrt-llm/release:latest"
    )
    assert is_enroot_registry_uri("docker://nvcr.io#nvidia/tensorrt-llm/release:latest")
    assert (
        normalize_enroot_image("nvcr.io/nvidia/tensorrt-llm:latest")
        == "nvcr.io#nvidia/tensorrt-llm:latest"
    )

    # G1 + G2 + G3 + G4 + G10 via from_task_spec()
    spool_dir = tmp_path / "lustre-spool"
    task_dict = {
        "environment": {
            "kind": "slurm_lease_spool",
            "container_image": "docker://nvcr.io/nvidia/tensorrt-llm/release:latest",
            "step_args": ["--container-workdir=/tmp", "--mpi=pmix", "--kill-on-bad-exit=1"],
            "autotuner_cache_dir": "/shared/cache/autotuner",
            "flashinfer_cache_dir": "/shared/cache/flashinfer",
            "gpus_per_node": 4,
            "sessions": [
                {
                    "name": "bench-1n",
                    "spool": str(spool_dir),
                    "pool": "bench",
                    "exclusive": True,
                    "nodes": 1,
                    "gpus_per_node": 4,
                    "time_limit": "02:00:00",
                }
            ],
            "lease": {
                "provider": "cluster-x",
                "partition": "batch-part",
                "account": "acct-a",
                "max_nodes": 1,
                "time_limit": "02:00:00",
                "use_gres": False,
                "helper_extra_args": ["--cluster", "cluster-x"],
                "storage_mode": "shared_fs",
                "extra_args": [
                    "--job-name=acct-a-perfopt.smoke-1n",
                    "--exclusive",
                    "--no-requeue",
                ],
            },
        }
    }
    lease_spec = LeaseSpec.from_task_spec(task_dict, session_name="bench-1n")
    assert lease_spec.use_gres is False
    assert lease_spec.job_name == "acct-a-perfopt.smoke-1n"
    assert lease_spec.exclusive is True
    assert lease_spec.extra_sbatch_args == ("--no-requeue",)
    assert lease_spec.helper_extra_args == ("--cluster", "cluster-x")
    assert lease_spec.storage_mode == "shared_fs"
    assert lease_spec.container_workdir == "/tmp"
    assert lease_spec.step_args == ("--mpi=pmix", "--kill-on-bad-exit=1")
    assert lease_spec.container_image == "docker://nvcr.io#nvidia/tensorrt-llm/release:latest"

    # Render sbatch: NO --gres anywhere, NO duplicate --job-name or --exclusive, step_args forwarded!
    sbatch = render_slurm_lease_sbatch(lease_spec, f"{spool_dir}/session_entry.sh")
    assert "#SBATCH --gres=" not in sbatch
    assert "SRUN_ARGS+=(--gres=" not in sbatch
    assert sbatch.count("#SBATCH --job-name=") == 1
    assert "#SBATCH --job-name=acct-a-perfopt.smoke-1n" in sbatch
    assert sbatch.count("#SBATCH --exclusive") == 1
    assert "--mpi=pmix" in sbatch
    assert "--kill-on-bad-exit=1" in sbatch
    assert "CONTAINER_WORKDIR=/tmp" in sbatch
    assert "docker://nvcr.io#nvidia/tensorrt-llm/release:latest" in sbatch
    sbatch_file = tmp_path / "no_gres.sbatch"
    sbatch_file.write_text(sbatch, encoding="utf-8")
    syntax = subprocess.run(["bash", "-n", str(sbatch_file)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    # G3: make_slurm_runner defaults to 60s timeout and passes helper_extra_args.
    seen_cmds: list[list[str]] = []
    monkeypatch.setenv(ENV_SLURM_HELPER, "/opt/helper.py")
    monkeypatch.setenv(ENV_SLURM_PYTHON, "/usr/bin/python3")
    monkeypatch.setenv(ENV_SLURM_HELPER_ARGS, "--cluster cluster-x")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: (
            seen_cmds.append(list(cmd)) or subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        ),
    )
    runner = make_slurm_runner()
    runner(["squeue", "--me"])
    assert seen_cmds[-1] == [
        "/usr/bin/python3",
        "/opt/helper.py",
        "exec",
        "--cluster",
        "cluster-x",
        "--target",
        "login",
        "--timeout-seconds",
        str(DEFAULT_SLURM_TIMEOUT_S),
        "--",
        "squeue",
        "--me",
    ]
    assert DEFAULT_SLURM_TIMEOUT_S == 60

    # G3 CRITICAL SAFETY: rc=3 (MFA expired), rc=255 (SSH reset), rc=124 (timeout), rc=2,
    # or rc=1 with Connection reset stderr MUST return UNKNOWN -> NOOP (NEVER RECOVER_STALE!).
    spool_dir.mkdir(parents=True, exist_ok=True)
    entry = spool_dir / "session_entry.sh"
    entry.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    fake = _FakeSlurmCluster(start_job_id=5001)
    sup = LeaseSupervisor(lease_spec, entry, runner=fake.runner)
    now = time.time()
    fake.jobs["5000"] = "RUNNING"
    LeaseState.from_spec(lease_spec, job_id="5000", status="RUNNING", attempt_id="att-live").save(
        sup.state_path
    )
    _write_watcher(
        spool_dir,
        watcher="node0-5000",
        slurm_job="5000",
        alive_epoch=now - 5.0,
        ends_at_epoch=now + 3600.0,
    )

    for transport_err in (
        CommandOutput(returncode=3, stderr="ControlMaster expired; re-authenticate"),
        CommandOutput(returncode=255, stderr="Connection reset by peer"),
        CommandOutput(returncode=124, stderr="slurm command timed out"),
        CommandOutput(returncode=2, stderr="error: required --cluster"),
        CommandOutput(returncode=1, stderr="ssh: Connection closed by remote host"),
    ):
        fake.next_query_error = transport_err
        dec = sup.reconcile(now=now)
        assert dec.slurm_job_state == "UNKNOWN", f"failed for {transport_err}"
        assert dec.action == "NOOP", f"must NOOP for {transport_err}, got {dec.action}"
        assert fake.jobs["5000"] == "RUNNING"
        assert fake.sbatch_count() == 0


def test_lease_supervisor_stale_recovery_expired_release_and_timeout_safety(tmp_path: Path) -> None:
    spec = _sample_lease_spec(tmp_path, nodes=1, role="dev")
    spool = Path(spec.spool)
    spool.mkdir(parents=True)
    entry = spool / "session_entry.sh"
    entry.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")

    fake = _FakeSlurmCluster(start_job_id=8001)
    sup = LeaseSupervisor(spec, entry, runner=fake.runner, stale_s=180.0)
    now = time.time()

    # Seed an active job 8000 with a stale watcher (> 180s).
    fake.jobs["8000"] = "RUNNING"
    LeaseState.from_spec(spec, job_id="8000", status="RUNNING", attempt_id="att-old").save(
        sup.state_path
    )
    _write_watcher(
        spool,
        watcher="node0-8000",
        slurm_job="8000",
        alive_epoch=now - 500.0,
        ends_at_epoch=now + 3600.0,
    )

    # Transient squeue timeout -> conservative NOOP (never double-submit!).
    fake.query_timeout_jobs.add("8000")
    d_timeout = sup.reconcile(now=now)
    assert d_timeout.action == "NOOP"
    assert d_timeout.slurm_job_state == "UNKNOWN"
    fake.query_timeout_jobs.clear()

    # Clear timeout -> detects SESSION_STALE, cancels stuck 8000, submits replacement 8001.
    d_rec = sup.reconcile(now=now)
    assert d_rec.action == "RECOVER_STALE"
    assert d_rec.executed is True
    assert fake.jobs["8000"] == "CANCELLED"
    assert d_rec.state.job_id == "8001"
    assert d_rec.state.status == "PENDING"

    # Expired lease (remaining_s <= 0) still RUNNING -> RELEASE_EXPIRED.
    fake.jobs["8001"] = "RUNNING"
    _write_watcher(
        spool,
        watcher="node1-8001",
        slurm_job="8001",
        alive_epoch=now + 10.0,
        ends_at_epoch=now + 5.0,
    )
    d_exp = sup.reconcile(now=now + 12.0)
    assert d_exp.action == "RELEASE_EXPIRED"
    assert d_exp.executed is True
    assert fake.jobs["8001"] == "CANCELLED"
    assert d_exp.state.status == "RELEASED"
    assert (spool / "lease.stop.8001").is_file()


def test_lease_state_container_name_persistence_and_backward_compat(tmp_path: Path) -> None:
    """Verify LeaseState.container_name persists and old JSON without it still loads."""
    spec = _sample_lease_spec(tmp_path, role="bench")
    state = LeaseState.from_spec(
        spec,
        job_id="44001",
        status="RUNNING",
        attempt_id="att-44",
        container_name="perfopt-bench-ctr-44",
    )
    path = tmp_path / "lease_state.json"
    state.save(path)
    loaded = LeaseState.load(path)
    assert loaded.container_name == "perfopt-bench-ctr-44"
    assert loaded.to_dict()["container_name"] == "perfopt-bench-ctr-44"

    # Legacy JSON lacking container_name remains 100% compatible.
    legacy = state.to_dict()
    legacy.pop("container_name")
    legacy_path = tmp_path / "legacy_state.json"
    legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
    loaded_legacy = LeaseState.load(legacy_path)
    assert loaded_legacy.container_name == ""
    assert loaded_legacy.job_id == "44001"


def test_broker_lease_backend_submit_flags_docker_uri_and_rc7_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify B1: broker submit flags, raw docker:// preservation, rc=7 recovery, and UNKNOWN safety."""
    monkeypatch.setenv(ENV_BROKER_CLI, "/opt/bin/slurm-broker")
    assert default_broker_cli() == "/opt/bin/slurm-broker"

    task_dict = {
        "environment": {
            "kind": "slurm_lease_spool",
            "container_image": "docker://nvcr.io/nvidia/pytorch:26.07-py3",
            "mounts": ["/shared/data:/mnt/data:ro"],
            "gpus_per_node": 4,
            "sessions": [
                {
                    "name": "broker-bench-1n",
                    "spool": "/shared/perf-opt-v2/spools/bench",
                    "pool": "bench",
                    "exclusive": True,
                    "nodes": 1,
                    "gpus_per_node": 4,
                    "time_limit": "02:00:00",
                }
            ],
            "lease": {
                "provider": "slurm_broker",
                "partition": "gpu-part",
                "account": "perf-acct",
                "max_nodes": 1,
                "time_limit": "02:00:00",
                "use_gres": False,
                "storage_mode": "shared_fs",
                "job_name_prefix": "perfopt-gpu",
                "helper_extra_args": ["--agent", "runner", "--cluster", "cluster-a"],
                "extra_args": [
                    "--qos=short",
                    "--cpus-per-task=64",
                    "--mem=0",
                    "--gres=gpu:4",
                    "--segment=4",
                ],
            },
        }
    }
    spec = LeaseSpec.from_task_spec(task_dict, session_name="broker-bench-1n")
    # Broker specs MUST NOT rewrite docker://host/repo to docker://host#repo!
    assert spec.container_image == "docker://nvcr.io/nvidia/pytorch:26.07-py3"
    assert spec.cluster == "slurm_broker"

    recorded: list[tuple[str, ...]] = []

    def _ok_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        recorded.append(cmd)
        if "submit" in cmd:
            return CommandOutput(returncode=0, stdout='{"job_id": "1700101"}\n')
        if "list" in cmd:
            return CommandOutput(
                returncode=0,
                stdout=json.dumps([{"job_id": "1700101", "job_name": "n", "state": "RUNNING"}]),
            )
        if "status" in cmd:
            return CommandOutput(returncode=0, stdout="JobId=1700101 JobState=RUNNING\n")
        if "cancel" in cmd:
            return CommandOutput(returncode=0, stdout="cancelled\n")
        return CommandOutput(returncode=1, stderr="unexpected")

    backend = BrokerLeaseBackend(spec=spec, command_runner=_ok_runner)
    sub = backend.submit(
        spec,
        "/shared/perf-opt-v2/spools/bench/session_entry.sh",
        attempt_id="att-001",
    )
    assert sub.job_id == "1700101"
    assert sub.recovered is False
    assert sub.job_name.endswith("att-001")
    assert sub.container_name == sub.job_name

    submit_cmd = recorded[0]
    assert submit_cmd[:6] == (
        "/opt/bin/slurm-broker",
        "--agent",
        "runner",
        "job",
        "submit",
        "cluster-a",
    )
    assert "--gpus-per-node" in submit_cmd
    assert submit_cmd[submit_cmd.index("--gpus-per-node") + 1] == "4"
    assert "--image" in submit_cmd
    assert (
        submit_cmd[submit_cmd.index("--image") + 1] == "docker://nvcr.io/nvidia/pytorch:26.07-py3"
    )
    assert "--qos" in submit_cmd and submit_cmd[submit_cmd.index("--qos") + 1] == "short"
    assert "--segment" in submit_cmd and submit_cmd[submit_cmd.index("--segment") + 1] == "4"
    # Forbidden flags MUST NOT be passed to broker submit.
    for forbidden in ("--gres", "--cpus-per-task", "--mem", "--gpus"):
        assert all(not tok.startswith(forbidden) for tok in submit_cmd if tok != "--gpus-per-node")
    assert submit_cmd[-3:] == ("--", "bash", "/shared/perf-opt-v2/spools/bench/session_entry.sh")

    # status(), list_jobs(), cancel() happy paths.
    assert backend.status("1700101") == "RUNNING"
    assert len(backend.list_jobs()) == 1
    assert backend.cancel("1700101").returncode == 0

    # Strict rc == 7 (INDETERMINATE) recovery: must query list_jobs() and NEVER blindly resubmit!
    rc7_calls: list[tuple[str, ...]] = []
    submitted_name_box: dict[str, str] = {}

    def _rc7_recover_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        rc7_calls.append(cmd)
        if "submit" in cmd:
            jname = cmd[cmd.index("--job-name") + 1]
            submitted_name_box["job_name"] = jname
            return CommandOutput(returncode=BROKER_INDETERMINATE_RC, stderr="slurm_timeout")
        if "list" in cmd:
            return CommandOutput(
                returncode=0,
                stdout=json.dumps(
                    [
                        {"job_id": "1700099", "job_name": "unrelated-job", "state": "RUNNING"},
                        {
                            "job_id": "1700202",
                            "job_name": submitted_name_box["job_name"],
                            "state": "PENDING",
                        },
                    ]
                ),
            )
        return CommandOutput(returncode=1, stderr="unexpected")

    recover_backend = BrokerLeaseBackend(spec=spec, command_runner=_rc7_recover_runner)
    recovered = recover_backend.submit(
        spec,
        "/shared/perf-opt-v2/spools/bench/session_entry.sh",
        attempt_id="att-rc7",
    )
    assert recovered.job_id == "1700202"
    assert recovered.recovered is True
    assert sum(1 for c in rc7_calls if "submit" in c) == 1
    assert sum(1 for c in rc7_calls if "list" in c) == 1

    # When rc == 7 and job is NOT in list_jobs(), refuse blind resubmission and raise!
    rc7_missing_calls: list[tuple[str, ...]] = []

    def _rc7_missing_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        rc7_missing_calls.append(cmd)
        if "submit" in cmd:
            return CommandOutput(returncode=BROKER_INDETERMINATE_RC, stderr="transport drop")
        if "list" in cmd:
            return CommandOutput(returncode=0, stdout="[]\n")
        return CommandOutput(returncode=1, stderr="unexpected")

    missing_backend = BrokerLeaseBackend(
        spec=spec,
        command_runner=_rc7_missing_runner,
        indeterminate_poll_attempts=2,
        indeterminate_poll_delay_s=0.0,
    )
    with pytest.raises(RuntimeError, match="INDETERMINATE"):
        missing_backend.submit(
            spec,
            "/shared/perf-opt-v2/spools/bench/session_entry.sh",
            attempt_id="att-rc7-miss",
        )
    assert sum(1 for c in rc7_missing_calls if "submit" in c) == 1
    assert sum(1 for c in rc7_missing_calls if "list" in c) == 2

    # Transport / auth / rate-limit / indeterminate errors MUST return UNKNOWN (never kill healthy leases!).
    for err_out in (
        CommandOutput(returncode=3, stderr="session setup refused"),
        CommandOutput(returncode=4, stderr="mint/transport/auth failure"),
        CommandOutput(returncode=5, stderr="disconnected"),
        CommandOutput(returncode=6, stderr="rate_limited backpressure"),
        CommandOutput(returncode=7, stderr="slurm_timeout indeterminate"),
        CommandOutput(returncode=124, stderr="broker command timed out"),
        CommandOutput(returncode=255, stderr="Connection reset by peer"),
        CommandOutput(returncode=0, stdout=""),
    ):
        err_backend = BrokerLeaseBackend(spec=spec, command_runner=lambda _argv, o=err_out: o)
        assert err_backend.status("1700101") == "UNKNOWN", f"expected UNKNOWN for {err_out}"

    # Explicit broker determinate "not found" returns NOT_FOUND.
    nf_backend = BrokerLeaseBackend(
        spec=spec,
        command_runner=lambda _argv: CommandOutput(returncode=6, stderr="Invalid job id specified"),
    )
    assert nf_backend.status("999999") == "NOT_FOUND"

    # LeaseSupervisor auto-wires BrokerLeaseBackend and persists container_name on local_spool.
    local_spool = tmp_path / "mounted-spool"
    local_spool.mkdir()
    broker_jobs: dict[str, str] = {}
    next_bid = [55001]

    def _sup_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if "submit" in cmd:
            jid = str(next_bid[0])
            next_bid[0] += 1
            broker_jobs[jid] = "PENDING"
            return CommandOutput(returncode=0, stdout=f"{jid}\n")
        if "status" in cmd:
            jid = cmd[-1]
            st = broker_jobs.get(jid)
            if st:
                return CommandOutput(returncode=0, stdout=json.dumps({"job_id": jid, "state": st}))
            return CommandOutput(returncode=6, stderr="Invalid job id specified")
        if "cancel" in cmd:
            broker_jobs[cmd[-1]] = "CANCELLED"
            return CommandOutput(returncode=0, stdout="ok\n")
        return CommandOutput(returncode=1, stderr=f"unexpected: {cmd}")

    sup = LeaseSupervisor(
        spec,
        "/shared/perf-opt-v2/spools/bench/session_entry.sh",
        local_spool=local_spool,
        runner=_sup_runner,
    )
    assert sup.backend is not None
    d1 = sup.reconcile(now=time.time())
    assert d1.action == "RECOVER_STALE"
    assert d1.state.job_id == "55001"
    assert d1.state.container_name != ""
    assert LeaseState.load(sup.state_path).container_name == d1.state.container_name
    released = sup.release_lease(reason="done")
    assert released.status == "RELEASED"
    assert broker_jobs["55001"] == "CANCELLED"
    assert (local_spool / "lease.stop.55001").is_file()


def test_access_spec_schema_validation_roundtrip_and_site_merge() -> None:
    """Verify environment.access closed-key validation, to_dict/from_dict, and backward compat."""
    raw_access = {
        "skill": "cluster-access-workflow",
        "helper_cmd": ["/opt/venv/bin/python", "/opt/cluster_helper.py"],
        "check_cmd": ["/opt/venv/bin/python", "/opt/cluster_helper.py", "check"],
        "reconnect_cmd": ["/opt/venv/bin/python", "/opt/cluster_helper.py", "reconnect"],
        "auth_hint_cmd": ["/opt/venv/bin/python", "/opt/cluster_helper.py", "login", "--mfa"],
        "mount_map": {"/remote/shared": "/mnt/local-shared"},
        "poll_interval_s": 20.0,
        "transient_retries": 4,
    }
    parsed = AccessSpec.from_dict(raw_access)
    assert parsed.skill == "cluster-access-workflow"
    assert parsed.helper_cmd == ("/opt/venv/bin/python", "/opt/cluster_helper.py")
    assert parsed.mount_map == {"/remote/shared": "/mnt/local-shared"}
    assert parsed.poll_interval_s == 20.0
    assert parsed.transient_retries == 4
    assert AccessSpec.from_dict(parsed.to_dict()) == parsed

    # Site validation + round-trip + merge_site_into_task deep-merges access & mount_map.
    site_dict = {
        "environment": {
            "kind": "slurm_lease_spool",
            "spool": "/remote/shared/spools/bench",
            "lease": {"provider": "cluster-a", "partition": "gpu-part"},
            "access": raw_access,
        }
    }
    site_spec, errors = validate_site_dict(site_dict)
    assert errors == []
    assert site_spec is not None and site_spec.environment is not None
    assert site_spec.environment.access == parsed
    re_spec, re_errors = validate_site_dict(site_spec.to_dict())
    assert re_errors == []
    assert re_spec is not None and re_spec.environment is not None
    assert re_spec.environment.access == parsed

    merged = merge_site_into_task(
        site_spec,
        {
            "environment": {
                "access": {
                    "poll_interval_s": 30.0,
                    "mount_map": {"/remote/models": "/mnt/local-models"},
                }
            }
        },
    )
    assert merged["environment"]["access"]["poll_interval_s"] == 30.0
    assert merged["environment"]["access"]["skill"] == "cluster-access-workflow"
    assert merged["environment"]["access"]["mount_map"] == {
        "/remote/shared": "/mnt/local-shared",
        "/remote/models": "/mnt/local-models",
    }

    # Backward compatibility: omitting access leaves access=None and omits 'access' key in to_dict().
    legacy_site, legacy_errors = validate_site_dict(
        {
            "environment": {
                "kind": "session_spool",
                "spool": "/shared/spools/bench",
            }
        }
    )
    assert legacy_errors == []
    assert legacy_site is not None and legacy_site.environment is not None
    assert legacy_site.environment.access is None
    assert "access" not in legacy_site.to_dict()["environment"]

    # Closed-key and strict field validation failures.
    with pytest.raises(SiteSchemaError, match="unknown key 'access.poll_intervl_s'"):
        AccessSpec.from_dict({"poll_intervl_s": 10.0})
    with pytest.raises(SiteSchemaError, match="positive number"):
        AccessSpec.from_dict({"poll_interval_s": 0})
    with pytest.raises(SiteSchemaError, match="integer >= 0"):
        AccessSpec.from_dict({"transient_retries": -1})
    with pytest.raises(SiteSchemaError, match="absolute local POSIX path"):
        AccessSpec.from_dict({"mount_map": {"/remote/a": "relative/local"}})
    parsed_str_cmd = AccessSpec.from_dict({"check_cmd": "ssh host true"})
    assert parsed_str_cmd.check_cmd == ("ssh", "host", "true")
    with pytest.raises(SiteSchemaError, match="command string or list of command argument strings"):
        AccessSpec.from_dict({"check_cmd": 12345})


def test_run_access_preflight_mounts_check_reconnect_fail_fast_and_secret_scrub(
    tmp_path: Path,
) -> None:
    """Verify run_access_preflight ordering: mounts -> check -> 1x reconnect -> recheck -> fail-fast."""
    # 0. None spec -> no-op ok.
    none_res = run_access_preflight(None)
    assert isinstance(none_res, AccessPreflightResult)
    assert none_res.ok is True and none_res.reconnected is False

    mounted_dir = tmp_path / "mounted_shared"
    mounted_dir.mkdir()
    missing_dir = tmp_path / "unmounted_shared"

    # 1. Healthy mount + check_cmd succeeds on first attempt.
    calls: list[tuple[str, ...]] = []

    def _ok_runner(argv: Sequence[str]) -> CommandOutput:
        calls.append(tuple(argv))
        return CommandOutput(0, stdout="connected\n")

    spec_ok = AccessSpec(
        skill="cluster-connect",
        check_cmd=("/opt/helper", "check"),
        reconnect_cmd=("/opt/helper", "reconnect"),
        auth_hint_cmd=("/opt/helper", "login", "--mfa"),
        mount_map={"/remote/shared": str(mounted_dir)},
    )
    res_ok = run_access_preflight(spec_ok, command_runner=_ok_runner)
    assert res_ok.ok is True
    assert res_ok.reconnected is False
    assert res_ok.checked_mounts == (str(mounted_dir),)
    assert calls == [("/opt/helper", "check")]

    # 2. Missing mount fails fast BEFORE running check_cmd and attaches skill + auth_hint_cmd.
    calls.clear()
    spec_missing_mount = AccessSpec(
        skill="cluster-connect",
        check_cmd=("/opt/helper", "check"),
        auth_hint_cmd=("/opt/helper", "mount"),
        mount_map={"/remote/shared": str(missing_dir)},
    )
    res_mount_fail = run_access_preflight(spec_missing_mount, command_runner=_ok_runner)
    assert res_mount_fail.ok is False
    assert res_mount_fail.reconnected is False
    assert calls == []
    assert res_mount_fail.skill == "cluster-connect"
    assert res_mount_fail.auth_hint_cmd == ("/opt/helper", "mount")
    assert "cluster-connect" in res_mount_fail.detail
    assert "/opt/helper mount" in res_mount_fail.detail

    # 3. check_cmd fails -> 1x reconnect_cmd succeeds -> second check_cmd succeeds -> reconnected=True.
    recon_calls: list[tuple[str, ...]] = []
    check_attempts = [0]

    def _reconnect_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(argv)
        recon_calls.append(cmd)
        if cmd[-1] == "check":
            check_attempts[0] += 1
            return CommandOutput(0 if check_attempts[0] >= 2 else 3, stderr="session expired")
        if cmd[-1] == "reconnect":
            return CommandOutput(0, stdout="reconnected\n")
        return CommandOutput(1, stderr="unexpected")

    res_recon = run_access_preflight(spec_ok, command_runner=_reconnect_runner)
    assert res_recon.ok is True
    assert res_recon.reconnected is True
    assert recon_calls == [
        ("/opt/helper", "check"),
        ("/opt/helper", "reconnect"),
        ("/opt/helper", "check"),
    ]

    # 4. Persistent failure scrubs tokens/secrets while exposing skill & auth_hint_cmd guidance.
    def _fail_with_secret_runner(argv: Sequence[str]) -> CommandOutput:
        del argv
        return CommandOutput(
            3,
            stderr=(
                "MFA expired; Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0In0.sig "
                "HF_TOKEN=hf_supersecret999"
            ),
        )

    res_fail = run_access_preflight(spec_ok, command_runner=_fail_with_secret_runner)
    assert res_fail.ok is False
    assert res_fail.reconnected is False
    assert res_fail.skill == "cluster-connect"
    assert res_fail.auth_hint_cmd == ("/opt/helper", "login", "--mfa")
    assert "cluster-connect" in res_fail.detail
    assert "/opt/helper login --mfa" in res_fail.detail
    assert "hf_supersecret999" not in res_fail.detail
    assert "eyJhbGciOiJIUzI1NiJ9" not in res_fail.detail


def test_lease_spec_from_task_spec_reads_access_helper_cmd_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify LeaseSpec, LeaseSupervisor, and BrokerLeaseBackend consume environment.access.helper_cmd."""
    monkeypatch.delenv(ENV_SLURM_HELPER, raising=False)
    monkeypatch.delenv(ENV_SLURM_PYTHON, raising=False)
    monkeypatch.delenv(ENV_SLURM_HELPER_ARGS, raising=False)
    monkeypatch.delenv(ENV_BROKER_CLI, raising=False)

    # 1. SSH helper_cmd -> helper_python + helper_script fallback.
    ssh_task = {
        "environment": {
            "kind": "slurm_lease_spool",
            "spool": str(tmp_path / "spool-ssh"),
            "lease": {
                "provider": "cluster-a",
                "partition": "gpu-part",
                "account": "perf-acct",
            },
            "access": {
                "helper_cmd": [
                    "/opt/venv/bin/python",
                    "/opt/slurm_helper.py",
                    "--target",
                    "login-01",
                ],
            },
        }
    }
    ssh_spec = LeaseSpec.from_task_spec(ssh_task)
    assert ssh_spec.helper_cmd == (
        "/opt/venv/bin/python",
        "/opt/slurm_helper.py",
        "--target",
        "login-01",
    )
    assert ssh_spec.helper_python == "/opt/venv/bin/python"
    assert ssh_spec.helper_script == "/opt/slurm_helper.py"
    assert ssh_spec.helper_extra_args == ("--target", "login-01")

    seen_cmds: list[list[str]] = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: (
            seen_cmds.append(list(cmd))
            or subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")
        ),
    )
    sup = LeaseSupervisor(ssh_spec, str(tmp_path / "spool-ssh" / "session_entry.sh"))
    sup.runner(["squeue", "--me"])
    assert seen_cmds[-1] == [
        "/opt/venv/bin/python",
        "/opt/slurm_helper.py",
        "exec",
        "--target",
        "login-01",
        "--timeout-seconds",
        str(DEFAULT_SLURM_TIMEOUT_S),
        "--",
        "squeue",
        "--me",
    ]

    # 2. Broker helper_cmd fallback when PERFOPT_BROKER_CLI is unset.
    broker_task = {
        "environment": {
            "kind": "slurm_lease_spool",
            "spool": str(tmp_path / "spool-broker"),
            "lease": {
                "provider": "slurm_broker",
                "partition": "batch",
                "helper_extra_args": ["--cluster", "cluster-b"],
            },
            "access": {
                "helper_cmd": ["/opt/bin/custom-broker", "--agent", "worker"],
            },
        }
    }
    broker_spec = LeaseSpec.from_task_spec(broker_task)
    assert broker_spec.helper_script == "/opt/bin/custom-broker"
    broker_backend = BrokerLeaseBackend(
        spec=broker_spec,
        command_runner=lambda argv: CommandOutput(0, stdout='{"job_id": "9901"}\n'),
    )
    argv = broker_backend.build_submit_argv(
        broker_spec,
        "/shared/spools/bench/session_entry.sh",
        job_name="job-1",
        container_name="ctr-1",
    )
    assert argv[:6] == ["/opt/bin/custom-broker", "--agent", "worker", "job", "submit", "cluster-b"]


def test_parse_pending_spool_demands_and_package_exports(tmp_path: Path) -> None:
    """Verify #spool header parsing (gpus/wall/nodes/units) and execution/__init__.py exports."""
    assert ExportedLeaseDemandDecision is LeaseDemandDecision
    assert exported_parse_pending_spool_demands is parse_pending_spool_demands
    assert exported_ensure_capacity_for_pending is ensure_capacity_for_pending
    assert callable(exported_reconcile_orphaned_pending_jobs)

    spool = tmp_path / "spool"
    pdir = spool / "pending"
    cdir = spool / "cancel"
    pdir.mkdir(parents=True)
    cdir.mkdir(parents=True)

    (pdir / "a-sweep.sh").write_text(
        "#!/bin/bash\nset -u\n#spool: gpus=4 wall=6600 token=abc\necho sweep\n",
        encoding="utf-8",
    )
    (pdir / "b-wide.sh").write_text(
        "#!/bin/bash\n#spool: gpus=8 wall=2h\necho wide\n",
        encoding="utf-8",
    )
    (pdir / "c-gang.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=2 wall=01:30:00\necho gang\n",
        encoding="utf-8",
    )
    (pdir / "free-stage.sh").write_text(
        "#!/bin/bash\n#spool: gpus=0 wall=3m\necho stage\n",
        encoding="utf-8",
    )
    (pdir / "z-cancelled.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=6600\necho cancelled\n",
        encoding="utf-8",
    )
    (cdir / "z-cancelled").write_text("cancel\n", encoding="utf-8")

    demands = parse_pending_spool_demands(spool)
    assert demands == [
        {"job_id": "a-sweep", "gpus": 4, "wall_s": 6600, "nodes": 1},
        {"job_id": "b-wide", "gpus": 8, "wall_s": 7200, "nodes": 1},
        {"job_id": "c-gang", "gpus": None, "wall_s": 5400, "nodes": 2},
        {"job_id": "free-stage", "gpus": 0, "wall_s": 180, "nodes": 1},
    ]


def test_ensure_capacity_for_pending_all_four_branches_and_rc7_idempotency(
    tmp_path: Path,
) -> None:
    """Verify NOOP, EXCEEDS_MAX_WALL, ALREADY_PENDING, PROVISIONED (incl. rc=7 & multi-node)."""
    spool = tmp_path / "spool-bench"
    pdir = spool / "pending"
    pdir.mkdir(parents=True)

    spec = LeaseSpec(
        cluster="slurm_broker",
        role="bench",
        spool=str(spool),
        nodes=1,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="02:00:00",
        container_image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
        use_gres=False,
        storage_mode="shared_fs",
        helper_extra_args=("--cluster", "cluster-a"),
    )
    now = time.time()

    # 1. NOOP when pending/ is empty.
    calls: list[tuple[str, ...]] = []
    broker_jobs: list[dict[str, Any]] = []
    next_id = [8001]
    inject_rc7 = [False]

    def _broker_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        calls.append(cmd)
        if "list" in cmd:
            return CommandOutput(0, stdout=json.dumps(broker_jobs))
        if "submit" in cmd:
            jname = cmd[cmd.index("--job-name") + 1]
            nodes_v = int(cmd[cmd.index("--nodes") + 1])
            tl_v = cmd[cmd.index("--time-limit") + 1]
            jid = str(next_id[0])
            next_id[0] += 1
            broker_jobs.append(
                {
                    "job_id": jid,
                    "job_name": jname,
                    "state": "PENDING",
                    "nodes": nodes_v,
                    "time_limit": tl_v,
                }
            )
            if inject_rc7[0]:
                inject_rc7[0] = False
                return CommandOutput(BROKER_INDETERMINATE_RC, stderr="slurm_timeout")
            return CommandOutput(0, stdout=json.dumps({"job_id": jid}))
        return CommandOutput(1, stderr=f"unexpected: {cmd}")

    backend = BrokerLeaseBackend(
        spec=spec,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=_broker_runner,
    )

    d_empty = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        max_wall_s=7200,
        now=now,
    )
    assert d_empty.action == "NOOP"
    assert calls == []

    # 2. NOOP when pending job fits on active watcher (6480 + 120 <= 6660 and 4 <= 4).
    (pdir / "sweep-fit.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=6480\necho ok\n", encoding="utf-8"
    )
    _write_watcher(
        spool,
        watcher="w-1001",
        slurm_job="1001",
        alive_epoch=now - 5.0,
        ends_at_epoch=now + 6660.0,
    )
    d_fits = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        max_wall_s=7200,
        now=now,
    )
    assert d_fits.action == "NOOP"
    assert d_fits.pending_jobs == ("sweep-fit",)
    assert calls == []

    # 3. EXCEEDS_MAX_WALL when pending job wall + 120 > max_wall_s (never submits in a loop!).
    (pdir / "sweep-fit.sh").unlink()
    (pdir / "sweep-too-long.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=11400\necho long\n", encoding="utf-8"
    )
    d_exceeds = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        max_wall_s=7200,
        now=now,
    )
    assert d_exceeds.action == "EXCEEDS_MAX_WALL"
    assert d_exceeds.nodes == 1
    assert d_exceeds.pending_jobs == ("sweep-too-long",)
    assert "QoS" in d_exceeds.reason or "split" in d_exceeds.reason
    assert calls == []

    # 4. ALREADY_PENDING when matching PENDING successor exists on cluster.
    (pdir / "sweep-too-long.sh").unlink()
    (pdir / "sweep-6600.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=6600\necho need-successor\n", encoding="utf-8"
    )
    # Active watcher 1001 only has 4500s left (< 6600 + 120 = 6720s).
    _write_watcher(
        spool,
        watcher="w-1001",
        slurm_job="1001",
        alive_epoch=now - 5.0,
        ends_at_epoch=now + 4500.0,
    )
    broker_jobs[:] = [
        {
            "job_id": "1001",
            "job_name": "old-lease",
            "state": "RUNNING",
            "nodes": 1,
            "time_limit": "02:00:00",
        },
        {
            "job_id": "1002",
            "job_name": "next-lease",
            "state": "PENDING",
            "nodes": 1,
            "time_limit": "02:00:00",
        },
    ]
    d_already = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        max_wall_s=7200,
        now=now,
    )
    assert d_already.action == "ALREADY_PENDING"
    assert d_already.job_id == "1002"
    assert d_already.nodes == 1
    assert d_already.pending_jobs == ("sweep-6600",)
    assert sum(1 for c in calls if "submit" in c) == 0

    # Also verify active_jobs_fn override works cleanly.
    d_already_fn = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        active_jobs_fn=lambda: [
            {"job_id": "1001", "state": "RUNNING", "nodes": 1, "time_limit": "02:00:00"},
            {"job_id": "2002", "state": "PENDING", "nodes": 1, "wall_time": "02:00:00"},
        ],
        max_wall_s=7200,
        now=now,
    )
    assert d_already_fn.action == "ALREADY_PENDING"
    assert d_already_fn.job_id == "2002"

    # 5. PROVISIONED when only the inadequate RUNNING watcher 1001 exists (MUST NOT match 1001!).
    calls.clear()
    broker_jobs[:] = [
        {
            "job_id": "1001",
            "job_name": "old-lease",
            "state": "RUNNING",
            "nodes": 1,
            "time_limit": "02:00:00",
        },
    ]
    d_prov = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        session_entry_script=f"{spool}/session_entry.sh",
        max_wall_s=7200,
        now=now,
    )
    assert d_prov.action == "PROVISIONED"
    assert d_prov.job_id == "8001"
    assert d_prov.nodes == 1
    assert d_prov.wall_time == "02:00:00"
    assert d_prov.pending_jobs == ("sweep-6600",)
    assert sum(1 for c in calls if "submit" in c) == 1

    # Immediate second call sees newly queued 8001 -> ALREADY_PENDING (zero duplicate submits!).
    d_dedup = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        session_entry_script=f"{spool}/session_entry.sh",
        max_wall_s=7200,
        now=now,
    )
    assert d_dedup.action == "ALREADY_PENDING"
    assert d_dedup.job_id == "8001"
    assert sum(1 for c in calls if "submit" in c) == 1

    # 6. PROVISIONED with rc == 7 recovery + multi-node GPU gap (gpus=8 on 4-GPU watcher -> nodes=2).
    # First confirm total-node guardrail: active_nodes=2 (1001+8001) + needed_nodes=2 > max_nodes=2
    # must hold with ALREADY_PENDING rather than exceeding the pool's total max_nodes budget.
    calls.clear()
    (pdir / "sweep-2n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=8 wall=3600\necho two-nodes\n", encoding="utf-8"
    )
    d_capped_2n = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        session_entry_script=f"{spool}/session_entry.sh",
        max_wall_s=7200,
        max_nodes=2,
        now=now,
    )
    assert d_capped_2n.action == "ALREADY_PENDING"
    assert "max_nodes=2" in d_capped_2n.reason
    assert sum(1 for c in calls if "submit" in c) == 0

    calls.clear()
    inject_rc7[0] = True
    # With max_nodes=4 (room for 1n + 1n + 2n = 4), existing 1-node PENDING job 8001 cannot cover
    # 8-GPU (2-node) demand -> provisions 2-node job 8002 with rc=7 recovery!
    d_rc7_2n = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        session_entry_script=f"{spool}/session_entry.sh",
        max_wall_s=7200,
        max_nodes=4,
        now=now,
    )
    assert d_rc7_2n.action == "PROVISIONED"
    assert d_rc7_2n.job_id == "8002"
    assert d_rc7_2n.nodes == 2
    assert "rc=7" in d_rc7_2n.reason
    assert sum(1 for c in calls if "submit" in c) == 1

    # 7. LeaseSupervisor.ensure_capacity_for_pending persists successor_job_id & handover ack
    #    on Slurm sbatch path so reconcile() won't double-submit.
    slurm_case_dir = tmp_path / "slurm-case"
    slurm_case_dir.mkdir()
    slurm_spec = _sample_lease_spec(slurm_case_dir, nodes=1, role="bench")
    slurm_spool = Path(slurm_spec.spool)
    (slurm_spool / "pending").mkdir(parents=True)
    entry = slurm_spool / "session_entry.sh"
    entry.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    (slurm_spool / "pending" / "bench-1.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=6600\necho bench\n", encoding="utf-8"
    )
    fake = _FakeSlurmCluster(start_job_id=9501)
    fake.jobs["9500"] = "RUNNING"
    sup = LeaseSupervisor(slurm_spec, entry, runner=fake.runner)
    LeaseState.from_spec(slurm_spec, job_id="9500", status="RUNNING", attempt_id="att-9500").save(
        sup.state_path
    )
    _write_watcher(
        slurm_spool,
        watcher="node0-9500",
        slurm_job="9500",
        alive_epoch=now - 5.0,
        ends_at_epoch=now + 4000.0,
    )
    d_sup = sup.ensure_capacity_for_pending(
        active_jobs_fn=lambda: [
            {"job_id": "9500", "state": "RUNNING", "nodes": 1, "time_limit": "04:00:00"}
        ],
        max_wall_s=14400,
        now=now,
    )
    assert d_sup.action == "PROVISIONED"
    assert d_sup.job_id == "9501"
    assert fake.sbatch_count() == 1
    persisted = LeaseState.load(sup.state_path)
    assert persisted.successor_job_id == "9501"
    assert (slurm_spool / "handover" / "acks" / "9500.json").is_file()


def test_ensure_capacity_for_pending_running_aware_multi_lease_elastic_scaleout(
    tmp_path: Path,
) -> None:
    """Verify running-aware deduction, multi-lease scaleout, guardrails, and idle NOOP."""
    # 0. LeaseSpec max_concurrent_leases defaults, validation, and serialization round-trip.
    base_spec = LeaseSpec(spool=str(tmp_path / "spool-check"))
    assert base_spec.max_concurrent_leases == 4
    assert LeaseSpec.from_dict(base_spec.to_dict()) == base_spec
    legacy_dict = base_spec.to_dict()
    legacy_dict.pop("max_concurrent_leases")
    assert LeaseSpec.from_dict(legacy_dict).max_concurrent_leases == 4

    with pytest.raises(ValueError, match="max_concurrent_leases"):
        LeaseSpec(spool=str(tmp_path / "spool-bad"), max_concurrent_leases=0)
    with pytest.raises(ValueError, match="max_concurrent_leases"):
        LeaseSpec(spool=str(tmp_path / "spool-bad"), max_concurrent_leases=True)  # type: ignore[arg-type]

    task_with_cap = {
        "environment": {
            "kind": "slurm_lease_spool",
            "spool": str(tmp_path / "spool-from-task"),
            "lease": {
                "provider": "slurm_broker",
                "partition": "gpu-part",
                "max_nodes": 4,
                "max_concurrent_leases": 3,
                "job_name_prefix": "camp-demo",
            },
        }
    }
    parsed_spec = LeaseSpec.from_task_spec(task_with_cap)
    assert parsed_spec.max_concurrent_leases == 3
    assert parsed_spec.job_name == "camp-demo.bench"

    # 1. Busy 4-GPU watcher (remaining_s=7166s, running wall=6600s, elapsed=1678s ->
    #    effective_after_running_s=2244s) + 3 backlogged 4-GPU pending jobs -> scales out
    #    1 lease per tick until pending_leases == blocked_pending (or cap reached).
    spool = tmp_path / "spool-elastic"
    pdir = spool / "pending"
    pdir.mkdir(parents=True)
    for idx in range(1, 4):
        (pdir / f"job-{idx}.sh").write_text(
            f"#!/bin/bash\n#spool: gpus=4 wall=6600\necho job-{idx}\n",
            encoding="utf-8",
        )

    now = time.time()
    _write_watcher(
        spool,
        watcher="node0-busy",
        slurm_job="3001",
        alive_epoch=now - 5.0,
        ends_at_epoch=now + 7166.0,
        devices=["0", "1", "2", "3"],
        free=[],
        running=[
            {
                "name": "active-agentx",
                "devices": ["0", "1", "2", "3"],
                "gpus": 4,
                "wall_s": 6600,
                "elapsed_s": 1678,
            }
        ],
    )

    spec = LeaseSpec(
        cluster="slurm_broker",
        role="bench",
        spool=str(spool),
        nodes=1,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="02:00:00",
        container_image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
        use_gres=False,
        storage_mode="shared_fs",
        job_name="camp-demo.bench",
        helper_extra_args=("--cluster", "cluster-a"),
        max_concurrent_leases=4,
    )

    broker_jobs: list[dict[str, Any]] = [
        {
            "job_id": "3001",
            "job_name": "camp-demo.bench-initial",
            "state": "RUNNING",
            "nodes": 1,
            "time_limit": "02:00:00",
        },
        # Unrelated job from another campaign must be ignored by prefix filter!
        {
            "job_id": "9999",
            "job_name": "other-project-train",
            "state": "PENDING",
            "nodes": 4,
            "time_limit": "04:00:00",
        },
    ]
    submitted_meta: list[tuple[str, str]] = []
    next_id = [8101]

    def _broker_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if "list" in cmd:
            return CommandOutput(0, stdout=json.dumps(broker_jobs))
        if "submit" in cmd:
            jname = cmd[cmd.index("--job-name") + 1]
            cname = cmd[cmd.index("--container-name") + 1]
            nodes_v = int(cmd[cmd.index("--nodes") + 1])
            tl_v = cmd[cmd.index("--time-limit") + 1]
            jid = str(next_id[0])
            next_id[0] += 1
            submitted_meta.append((jname, cname))
            broker_jobs.append(
                {
                    "job_id": jid,
                    "job_name": jname,
                    "state": "PENDING",
                    "nodes": nodes_v,
                    "time_limit": tl_v,
                }
            )
            return CommandOutput(0, stdout=json.dumps({"job_id": jid}))
        return CommandOutput(1, stderr=f"unexpected: {cmd}")

    backend = BrokerLeaseBackend(
        spec=spec,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=_broker_runner,
    )

    # Tick 1: 1 RUNNING + 0 PENDING -> PROVISIONED lease #2 (8101).
    d1 = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        session_entry_script=f"{spool}/session_entry.sh",
        max_wall_s=7200,
        max_nodes=4,
        max_concurrent_leases=4,
        now=now,
    )
    assert d1.action == "PROVISIONED"
    assert d1.job_id == "8101"
    assert d1.nodes == 1
    assert "effective_after_running_s=2244s" in d1.reason
    assert "active_leases=1->2" in d1.reason
    assert "blocked_pending=3" in d1.reason

    # Tick 2: 1 RUNNING + 1 PENDING (< 3 blocked_pending) -> PROVISIONED lease #3 (8102).
    d2 = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        session_entry_script=f"{spool}/session_entry.sh",
        max_wall_s=7200,
        max_nodes=4,
        max_concurrent_leases=4,
        now=now,
    )
    assert d2.action == "PROVISIONED"
    assert d2.job_id == "8102"
    assert "active_leases=2->3" in d2.reason

    # Tick 3: 1 RUNNING + 2 PENDING (< 3 blocked_pending) -> PROVISIONED lease #4 (8103).
    d3 = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        session_entry_script=f"{spool}/session_entry.sh",
        max_wall_s=7200,
        max_nodes=4,
        max_concurrent_leases=4,
        now=now,
    )
    assert d3.action == "PROVISIONED"
    assert d3.job_id == "8103"
    assert "active_leases=3->4" in d3.reason

    # All submitted leases received unique job_name and container_name.
    assert len(submitted_meta) == 3
    assert len({m[0] for m in submitted_meta}) == 3
    assert len({m[1] for m in submitted_meta}) == 3

    # Tick 4: pending_leases=3 == blocked_pending=3 -> ALREADY_PENDING (no extra submit!).
    d4 = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        session_entry_script=f"{spool}/session_entry.sh",
        max_wall_s=7200,
        max_nodes=4,
        max_concurrent_leases=4,
        now=now,
    )
    assert d4.action == "ALREADY_PENDING"
    assert len(submitted_meta) == 3

    # 2. Enforce max_concurrent_leases=2 cap even when max_nodes=8 allows more nodes.
    broker_jobs[:] = [broker_jobs[0], broker_jobs[1]]  # 3001 RUNNING + unrelated 9999
    submitted_meta.clear()
    d_cap_l1 = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        max_wall_s=7200,
        max_nodes=8,
        max_concurrent_leases=2,
        now=now,
    )
    assert d_cap_l1.action == "PROVISIONED"
    d_cap_l2 = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        max_wall_s=7200,
        max_nodes=8,
        max_concurrent_leases=2,
        now=now,
    )
    assert d_cap_l2.action == "ALREADY_PENDING"
    assert "max_concurrent_leases=2" in d_cap_l2.reason
    assert len(submitted_meta) == 1

    # 3. Enforce max_nodes=2 cap even when max_concurrent_leases=4 allows more leases.
    broker_jobs[:] = [broker_jobs[0]]  # 3001 RUNNING (1n)
    submitted_meta.clear()
    d_cap_n1 = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        max_wall_s=7200,
        max_nodes=2,
        max_concurrent_leases=4,
        now=now,
    )
    assert d_cap_n1.action == "PROVISIONED"
    d_cap_n2 = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        max_wall_s=7200,
        max_nodes=2,
        max_concurrent_leases=4,
        now=now,
    )
    assert d_cap_n2.action == "ALREADY_PENDING"
    assert "max_nodes=2" in d_cap_n2.reason
    assert len(submitted_meta) == 1

    # 4. Criterion B parallel speedup: even when 1 short pending job fits after current running
    #    job finishes (1800+120=1920 <= effective_after_running_s=2244), scale out 1 parallel
    #    lease rather than blocking behind the busy node; once that lease starts booting
    #    (RUNNING without watcher yet), treat it as incoming and do NOT double-submit!
    for f in pdir.glob("*.sh"):
        f.unlink()
    (pdir / "job-short.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=1800\necho short\n",
        encoding="utf-8",
    )
    broker_jobs[:] = [broker_jobs[0]]  # 3001 RUNNING (1n, busy)
    submitted_meta.clear()
    d_par = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        max_wall_s=7200,
        max_nodes=4,
        max_concurrent_leases=4,
        now=now,
    )
    assert d_par.action == "PROVISIONED"
    assert "parallel_scaleout" in d_par.reason
    assert "overflow(" not in d_par.reason
    # Simulate newly provisioned lease entering RUNNING while its container is still booting
    # (no watcher JSON yet) -> must be recognized as incoming -> ALREADY_PENDING!
    broker_jobs[-1]["state"] = "RUNNING"
    d_booting = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        max_wall_s=7200,
        max_nodes=4,
        max_concurrent_leases=4,
        now=now,
    )
    assert d_booting.action == "ALREADY_PENDING"
    assert d_booting.job_id == d_par.job_id
    assert len(submitted_meta) == 1

    # 5. Idle watcher directly fits pending job (free_gpus=4, remaining_s=7000, wall=2400) ->
    #    strict NOOP with zero broker calls!
    (pdir / "job-short.sh").unlink()
    (pdir / "job-idle-fit.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=2400\necho fit\n",
        encoding="utf-8",
    )
    _write_watcher(
        spool,
        watcher="node0-busy",
        slurm_job="3001",
        alive_epoch=now - 5.0,
        ends_at_epoch=now + 7000.0,
        devices=["0", "1", "2", "3"],
        free=["0", "1", "2", "3"],
        running=[],
    )
    idle_calls: list[tuple[str, ...]] = []
    idle_backend = BrokerLeaseBackend(
        spec=spec,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=lambda argv: (
            idle_calls.append(tuple(str(a) for a in argv)) or CommandOutput(0, stdout="[]")
        ),
    )
    d_idle_noop = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=idle_backend,
        max_wall_s=7200,
        max_nodes=4,
        max_concurrent_leases=4,
        now=now,
    )
    assert d_idle_noop.action == "NOOP"
    assert d_idle_noop.pending_jobs == ("job-idle-fit",)
    assert idle_calls == []


def test_broker_step_spec_serialization_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify BrokerStepSpec minimal JSON serialization, round-trip, and field validation."""
    assert ExportedBrokerStepSpec is BrokerStepSpec
    assert exported_render_multistep_sbatch is render_multistep_sbatch

    minimal = BrokerStepSpec(
        command=("bash", "-c", "echo ready"),
        image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
    )
    assert minimal.to_dict() == {
        "command": ["bash", "-c", "echo ready"],
        "image": "docker://nvcr.io/nvidia/pytorch:26.07-py3",
    }

    full = BrokerStepSpec(
        command=("bash", "-c", "trtllm-serve"),
        image="/shared/images/runtime.sqsh",
        container_name="step-srv-0",
        mounts=("/shared/data:/mnt/data:ro", "/shared/runs:/shared/runs"),
        container_workdir="/workspace/TensorRT-LLM",
        overlap=True,
        relative=0,
        nodes=2,
        ntasks=8,
        ntasks_per_node=4,
        cpus_per_task=16,
        gpus_per_node=4,
    )
    serialized = full.to_dict()
    assert serialized == {
        "command": ["bash", "-c", "trtllm-serve"],
        "image": "/shared/images/runtime.sqsh",
        "container_name": "step-srv-0",
        "mounts": ["/shared/data:/mnt/data:ro", "/shared/runs:/shared/runs"],
        "container_workdir": "/workspace/TensorRT-LLM",
        "overlap": True,
        "relative": 0,
        "nodes": 2,
        "ntasks": 8,
        "ntasks_per_node": 4,
        "cpus_per_task": 16,
        "gpus_per_node": 4,
    }
    assert BrokerStepSpec.from_mapping(serialized) == full

    with pytest.raises(ValueError, match="command"):
        BrokerStepSpec(command=(), image="/img.sqsh")
    with pytest.raises(ValueError, match="image"):
        BrokerStepSpec(command=("bash",), image="   ")
    with pytest.raises(ValueError, match="relative"):
        BrokerStepSpec(command=("bash",), image="/img.sqsh", relative=-1)
    with pytest.raises(ValueError, match="nodes"):
        BrokerStepSpec(command=("bash",), image="/img.sqsh", nodes=0)
    with pytest.raises(ValueError, match="ntasks"):
        BrokerStepSpec(command=("bash",), image="/img.sqsh", ntasks=True)  # type: ignore[arg-type]

    monkeypatch.delenv(ENV_BROKER_HEAD_NODE_ENV, raising=False)
    assert default_broker_head_node_env() == DEFAULT_HEAD_NODE_ENV
    monkeypatch.setenv(ENV_BROKER_HEAD_NODE_ENV, "CUSTOM_HEAD_NODE")
    assert default_broker_head_node_env() == "CUSTOM_HEAD_NODE"
    monkeypatch.setenv(ENV_BROKER_HEAD_NODE_ENV, "bad-env-name")
    with pytest.raises(ValueError, match=ENV_BROKER_HEAD_NODE_ENV):
        default_broker_head_node_env()


def test_broker_lease_backend_submit_steps_bounds_argv_and_rc7_recovery(tmp_path: Path) -> None:
    """Verify submit_steps() 2..8 step bounds, CLI argv, temp-file cleanup, and rc==7 recovery."""
    spec = LeaseSpec(
        cluster="slurm_broker",
        role="bench",
        spool=str(tmp_path / "spool"),
        nodes=2,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        qos="normal",
        wall_time="02:00:00",
        container_image="/shared/images/runtime.sqsh",
        helper_extra_args=("--agent", "runner", "--cluster", "site-a"),
        extra_sbatch_args=(
            "--segment=4",
            "--idle-exempt-mins=60",
            "--idle-exempt-reason=inference_server",
            "--gres=gpu:4",
            "--cpus-per-task=64",
            "--mem=0",
            "--nice=100",
        ),
        use_gres=False,
        storage_mode="shared_fs",
    )
    step0 = BrokerStepSpec(
        command=("bash", "-c", "echo serve"),
        image="/shared/images/runtime.sqsh",
        container_name="job-srv",
        nodes=2,
        ntasks=8,
        ntasks_per_node=4,
        gpus_per_node=4,
        relative=0,
    )
    step1 = BrokerStepSpec(
        command=("bash", "-c", "echo bench"),
        image="/shared/images/runtime.sqsh",
        container_name="job-main",
        nodes=1,
        ntasks=1,
        overlap=True,
        relative=0,
    )

    recorded_cmds: list[tuple[str, ...]] = []
    seen_payloads: list[Any] = []

    def _ok_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        recorded_cmds.append(cmd)
        if "submit-steps" in cmd:
            steps_path = Path(cmd[cmd.index("--steps") + 1])
            assert steps_path.is_file()
            seen_payloads.append(json.loads(steps_path.read_text(encoding="utf-8")))
            return CommandOutput(returncode=0, stdout='{"job_id": "2900501"}\n')
        return CommandOutput(returncode=1, stderr="unexpected")

    backend = BrokerLeaseBackend(
        spec=spec,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=_ok_runner,
    )

    # Bounds validation: <2 or >8 steps and duplicate container_name are rejected before calling runner.
    with pytest.raises(ValueError, match="at least 2 steps"):
        backend.submit_steps(spec, [step0])
    with pytest.raises(ValueError, match="at most 8 steps"):
        many = [
            BrokerStepSpec(
                command=("bash", "-c", f"echo {i}"),
                image="/shared/images/runtime.sqsh",
                container_name=f"c-{i}",
            )
            for i in range(9)
        ]
        backend.submit_steps(spec, many)
    with pytest.raises(ValueError, match="duplicate container_name"):
        dup = BrokerStepSpec(
            command=("bash", "-c", "echo dup"),
            image="/shared/images/runtime.sqsh",
            container_name="job-srv",
        )
        backend.submit_steps(spec, [step0, dup])
    assert recorded_cmds == []

    # Explicit steps_file path + full argv verification.
    steps_file = tmp_path / "custom_steps.json"
    res = backend.submit_steps(
        spec,
        [step0, step1.to_dict()],
        steps_file=steps_file,
        attempt_id="att-ms1",
        job_name="agg-tp8-run",
    )
    assert res.job_id == "2900501"
    assert res.recovered is False
    assert res.job_name == "agg-tp8-run"
    assert res.container_name == "job-main"
    assert steps_file.is_file()
    assert len(seen_payloads[0]) == 2
    assert seen_payloads[0][0]["nodes"] == 2
    assert seen_payloads[0][1]["overlap"] is True

    cmd = recorded_cmds[0]
    assert cmd[:8] == (
        "/opt/bin/slurm-broker",
        "--agent",
        "runner",
        "job",
        "submit-steps",
        "site-a",
        "--steps",
        str(steps_file),
    )
    assert cmd[cmd.index("--partition") + 1] == "gpu-part"
    assert cmd[cmd.index("--account") + 1] == "perf-acct"
    assert cmd[cmd.index("--nodes") + 1] == "2"
    assert cmd[cmd.index("--gpus-per-node") + 1] == "4"
    assert cmd[cmd.index("--time-limit") + 1] == "02:00:00"
    assert cmd[cmd.index("--job-name") + 1] == "agg-tp8-run"
    assert cmd[cmd.index("--qos") + 1] == "normal"
    assert cmd[cmd.index("--segment") + 1] == "4"
    assert cmd[cmd.index("--idle-exempt-mins") + 1] == "60"
    assert cmd[cmd.index("--idle-exempt-reason") + 1] == "inference_server"
    for forbidden in ("--gres", "--cpus-per-task", "--mem", "--nice"):
        assert all(not tok.startswith(forbidden) for tok in cmd)

    # steps_file=None creates a temporary file and removes it in finally.
    res_tmp = backend.submit_steps(spec, [step0, step1], attempt_id="att-tmp")
    assert res_tmp.job_id == "2900501"
    tmp_cmd = recorded_cmds[1]
    tmp_steps_path = Path(tmp_cmd[tmp_cmd.index("--steps") + 1])
    assert not tmp_steps_path.exists()

    # Strict rc == 7 (INDETERMINATE) idempotent recovery via list_jobs() by job_name.
    rc7_calls: list[tuple[str, ...]] = []
    submitted_name_box: dict[str, str] = {}

    def _rc7_runner(argv: Sequence[str]) -> CommandOutput:
        c = tuple(str(a) for a in argv)
        rc7_calls.append(c)
        if "submit-steps" in c:
            submitted_name_box["job_name"] = c[c.index("--job-name") + 1]
            return CommandOutput(returncode=BROKER_INDETERMINATE_RC, stderr="slurm_timeout")
        if "list" in c:
            return CommandOutput(
                returncode=0,
                stdout=json.dumps(
                    [
                        {"job_id": "2900600", "job_name": "other-job", "state": "RUNNING"},
                        {
                            "job_id": "2900601",
                            "job_name": submitted_name_box["job_name"],
                            "state": "PENDING",
                        },
                    ]
                ),
            )
        return CommandOutput(returncode=1, stderr="unexpected")

    recover_backend = BrokerLeaseBackend(
        spec=spec,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=_rc7_runner,
    )
    recovered = recover_backend.submit_steps(
        spec,
        [step0, step1],
        attempt_id="att-rc7",
        job_name="disagg-2p1d-rc7",
    )
    assert recovered.job_id == "2900601"
    assert recovered.recovered is True
    assert sum(1 for c in rc7_calls if "submit-steps" in c) == 1
    assert sum(1 for c in rc7_calls if "list" in c) == 1

    # When rc == 7 and job_name is absent from list_jobs(), refuse blind resubmission and raise.
    miss_calls: list[tuple[str, ...]] = []

    def _rc7_miss_runner(argv: Sequence[str]) -> CommandOutput:
        c = tuple(str(a) for a in argv)
        miss_calls.append(c)
        if "submit-steps" in c:
            return CommandOutput(returncode=BROKER_INDETERMINATE_RC, stderr="transport drop")
        if "list" in c:
            return CommandOutput(returncode=0, stdout="[]\n")
        return CommandOutput(returncode=1, stderr="unexpected")

    miss_backend = BrokerLeaseBackend(
        spec=spec,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=_rc7_miss_runner,
        indeterminate_poll_attempts=2,
        indeterminate_poll_delay_s=0.0,
    )
    with pytest.raises(RuntimeError, match="INDETERMINATE"):
        miss_backend.submit_steps(spec, [step0, step1], job_name="disagg-miss")
    assert sum(1 for c in miss_calls if "submit-steps" in c) == 1
    assert sum(1 for c in miss_calls if "list" in c) == 2


def test_render_multistep_sbatch_pmix_cleanup_and_bash_syntax(tmp_path: Path) -> None:
    """Verify render_multistep_sbatch() produces valid bash -n PMIx multi-step Slurm scripts."""
    spec = _sample_lease_spec(tmp_path, nodes=4, role="bench")
    steps = [
        BrokerStepSpec(
            command=("bash", "-c", "echo ctx-0"),
            image="docker://nvcr.io/nvidia/tensorrt-llm/release:latest",
            container_name="ctx-0",
            mounts=("/shared/models:/mnt/checkpoint:ro", "/shared/runs:/shared/runs"),
            container_workdir="/workspace/TensorRT-LLM",
            nodes=1,
            ntasks=4,
            ntasks_per_node=4,
            gpus_per_node=4,
            relative=0,
        ),
        BrokerStepSpec(
            command=("bash", "-c", "echo gen-0"),
            image="/raid/images/trtllm.sqsh",
            container_name="gen-0",
            mounts=("/shared/models:/mnt/checkpoint:ro", "/shared/runs:/shared/runs"),
            container_workdir="/workspace/TensorRT-LLM",
            nodes=2,
            ntasks=8,
            ntasks_per_node=4,
            gpus_per_node=4,
            relative=1,
        ),
        BrokerStepSpec(
            command=("bash", "-c", "echo bench-main"),
            image="/raid/images/trtllm.sqsh",
            container_name="bench-main",
            mounts=("/shared/runs:/shared/runs",),
            container_workdir="/workspace/TensorRT-LLM",
            overlap=True,
            nodes=1,
            ntasks=1,
            ntasks_per_node=1,
            relative=0,
        ),
    ]

    sbatch = render_multistep_sbatch(
        spec,
        steps,
        job_name="disagg-1p1d-test",
        head_node_env="CUSTOM_HEAD_NODE",
    )
    assert sbatch.startswith("#!/usr/bin/env bash\n")
    assert "#SBATCH --job-name=disagg-1p1d-test" in sbatch
    assert "#SBATCH --nodes=4" in sbatch
    assert "#SBATCH --gres=gpu:4" in sbatch
    assert "#SBATCH --time=04:00:00" in sbatch
    assert 'scontrol show hostnames "${SLURM_JOB_NODELIST:-}"' in sbatch
    assert "export HEAD_NODE" in sbatch
    assert 'export CUSTOM_HEAD_NODE="$HEAD_NODE"' in sbatch
    # Service steps launch in background with PMIx, --relative, and Enroot-normalized images.
    assert "--mpi=pmix" in sbatch
    assert "--relative=0" in sbatch
    assert "--relative=1" in sbatch
    assert "--nodes=2" in sbatch
    assert "--ntasks=8" in sbatch
    assert "--ntasks-per-node=4" in sbatch
    assert "--container-image=docker://nvcr.io#nvidia/tensorrt-llm/release:latest" in sbatch
    assert (
        "--container-mounts=/shared/models:/mnt/checkpoint:ro,/shared/runs:/shared/runs" in sbatch
    )
    assert sbatch.count("SERVICE_PIDS+=($!)") == 2
    # Main step runs in foreground with --overlap and preserves exact exit code through EXIT trap.
    assert "--overlap" in sbatch
    assert "MAIN_RC=0" in sbatch
    assert "|| MAIN_RC=$?" in sbatch
    assert 'exit "$MAIN_RC"' in sbatch
    assert "trap cleanup EXIT INT TERM" in sbatch

    sbatch_file = tmp_path / "multistep.sbatch"
    sbatch_file.write_text(sbatch, encoding="utf-8")
    syntax = subprocess.run(["bash", "-n", str(sbatch_file)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    # use_gres=False omits --gres directives.
    no_gres_spec = LeaseSpec(
        spool=str(tmp_path / "spool-nogres"),
        nodes=2,
        gpus_per_node=4,
        wall_time="01:00:00",
        use_gres=False,
    )
    sbatch_no_gres = render_multistep_sbatch(no_gres_spec, steps[:2], job_name="no-gres-ms")
    assert "--gres=" not in sbatch_no_gres
    assert f'export {DEFAULT_HEAD_NODE_ENV}="$HEAD_NODE"' in sbatch_no_gres

    with pytest.raises(ValueError, match="at least 2 steps"):
        render_multistep_sbatch(spec, [steps[0]], job_name="too-few")
    with pytest.raises(ValueError, match="head_node_env"):
        render_multistep_sbatch(spec, steps, job_name="bad-env", head_node_env="123-bad")


def test_render_multistep_sbatch_service_status_and_fallback_done(tmp_path: Path) -> None:
    """Verify service_status_dir rc recording and fallback done receipt in render_multistep_sbatch."""
    spec = _sample_lease_spec(tmp_path, nodes=3, role="bench")
    steps = [
        BrokerStepSpec(
            command=("bash", "-c", "exit 127"),
            image="/raid/images/trtllm.sqsh",
            container_name="ctx-0",
            nodes=1,
            ntasks=4,
            ntasks_per_node=4,
            gpus_per_node=4,
            relative=0,
        ),
        BrokerStepSpec(
            command=("bash", "-c", "exit 1"),
            image="/raid/images/trtllm.sqsh",
            container_name="gen-0",
            nodes=1,
            ntasks=4,
            ntasks_per_node=4,
            gpus_per_node=4,
            relative=1,
        ),
        BrokerStepSpec(
            command=("bash", "-c", "exit 1"),
            image="/raid/images/trtllm.sqsh",
            container_name="disagg-main",
            overlap=True,
            nodes=1,
            ntasks=1,
            ntasks_per_node=1,
            relative=0,
        ),
    ]
    svc_status_dir = tmp_path / "run" / "service_status"
    done_rc = tmp_path / "spool" / "done" / "job-ms-ff.rc"
    done_json = tmp_path / "spool" / "done" / "job-ms-ff.json"

    sbatch = render_multistep_sbatch(
        spec,
        steps,
        job_name="job-ms-ff",
        service_status_dir=str(svc_status_dir),
        service_step_names=("ctx_0", "gen_0"),
        done_rc_path=str(done_rc),
        done_json_path=str(done_json),
        done_token="tok-sbatch-1",
    )
    assert f"SERVICE_STATUS_DIR={svc_status_dir}" in sbatch
    assert "ctx_0.rc" in sbatch
    assert "gen_0.rc" in sbatch
    assert sbatch.count("SERVICE_PIDS+=($!)") == 2
    assert "trap cleanup EXIT INT TERM" in sbatch
    assert "_MAIN_DONE=1" in sbatch

    sbatch_file = tmp_path / "multistep_ff.sbatch"
    sbatch_file.write_text(sbatch, encoding="utf-8")
    syntax = subprocess.run(["bash", "-n", str(sbatch_file)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    # Execute sbatch with a fake srun on PATH that fails service steps with 127 and main step with 127.
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    fake_srun = fake_bin / "srun"
    fake_srun.write_text("#!/usr/bin/env bash\nexit 127\n", encoding="utf-8")
    fake_srun.chmod(0o755)
    run_res = subprocess.run(
        ["bash", str(sbatch_file)],
        env={"PATH": f"{fake_bin}:/usr/bin:/bin", "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert run_res.returncode == 127
    assert (svc_status_dir / "ctx_0.rc").read_text(encoding="utf-8").strip() == "127"
    assert (svc_status_dir / "gen_0.rc").read_text(encoding="utf-8").strip() == "127"
    assert done_rc.read_text(encoding="utf-8").strip() == "127"
    done_payload = json.loads(done_json.read_text(encoding="utf-8"))
    assert done_payload["job_id"] == "job-ms-ff"
    assert done_payload["rc"] == 127
    assert done_payload["reason"] == "error"
    assert done_payload["token"] == "tok-sbatch-1"
    assert done_payload["execution_mode"] == "multistep"

    with pytest.raises(ValueError, match="service_step_names length"):
        render_multistep_sbatch(
            spec,
            steps,
            job_name="bad-svc-names",
            service_status_dir=str(svc_status_dir),
            service_step_names=("only_one",),
        )


def test_lease_segment_and_use_segment_in_sbatch_and_broker(tmp_path: Path) -> None:
    """Verify segment / use_segment emit #SBATCH --segment=<N> and broker --segment <N> without duplicates."""
    steps = [
        BrokerStepSpec(
            command=("bash", "-c", "echo ctx"),
            image="/shared/images/runtime.sqsh",
            container_name="seg-ctx",
            nodes=1,
            ntasks=4,
            ntasks_per_node=4,
            gpus_per_node=4,
            relative=0,
        ),
        BrokerStepSpec(
            command=("bash", "-c", "echo main"),
            image="/shared/images/runtime.sqsh",
            container_name="seg-main",
            overlap=True,
            nodes=1,
            ntasks=1,
            ntasks_per_node=1,
            relative=0,
        ),
    ]

    # 1. use_segment=True + nodes=3 automatically resolves segment=3.
    spec_auto = LeaseSpec(
        cluster="slurm_broker",
        role="bench",
        spool=str(tmp_path / "spool"),
        nodes=3,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="02:00:00",
        container_image="/shared/images/runtime.sqsh",
        helper_extra_args=("--agent", "runner", "--cluster", "site-seg"),
        use_segment=True,
        use_gres=False,
        storage_mode="shared_fs",
    )
    assert spec_auto.resolved_segment() == 3
    assert LeaseSpec.from_dict(spec_auto.to_dict()) == spec_auto

    sbatch_auto = render_multistep_sbatch(spec_auto, steps, job_name="seg-auto-3n")
    assert "#SBATCH --segment=3" in sbatch_auto
    sbatch_file = tmp_path / "seg_auto.sbatch"
    sbatch_file.write_text(sbatch_auto, encoding="utf-8")
    syntax = subprocess.run(["bash", "-n", str(sbatch_file)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    lease_sbatch_auto = render_slurm_lease_sbatch(
        spec_auto, str(tmp_path / "spool" / "session_entry.sh")
    )
    assert "#SBATCH --segment=3" in lease_sbatch_auto

    recorded_cmds: list[tuple[str, ...]] = []

    def _ok_runner(argv: Sequence[str]) -> CommandOutput:
        recorded_cmds.append(tuple(str(a) for a in argv))
        return CommandOutput(returncode=0, stdout='{"job_id": "3100101"}\n')

    backend = BrokerLeaseBackend(
        spec=spec_auto,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=_ok_runner,
    )
    backend.submit_steps(
        spec_auto,
        steps,
        steps_file=tmp_path / "steps_auto.json",
        job_name="seg-auto-steps",
    )
    steps_cmd = recorded_cmds[-1]
    assert steps_cmd.count("--segment") == 1
    assert steps_cmd[steps_cmd.index("--segment") + 1] == "3"

    backend.submit(
        spec_auto,
        str(tmp_path / "spool" / "session_entry.sh"),
        attempt_id="att-seg1",
    )
    submit_cmd = recorded_cmds[-1]
    assert submit_cmd.count("--segment") == 1
    assert submit_cmd[submit_cmd.index("--segment") + 1] == "3"

    # 2. use_segment=True + nodes=1 does NOT emit --segment.
    spec_1n = LeaseSpec.from_task_spec(
        {
            "environment": {
                "storage_mode": "shared_fs",
                "gpus_per_node": 4,
                "container_image": "/shared/images/runtime.sqsh",
                "sessions": [
                    {
                        "name": "bench-1n",
                        "pool": "bench",
                        "spool": str(tmp_path / "spool"),
                        "nodes": 1,
                    }
                ],
                "lease": {
                    "provider": "slurm_broker",
                    "partition": "gpu-part",
                    "account": "perf-acct",
                    "max_nodes": 1,
                    "time_limit": "01:00:00",
                    "use_gres": False,
                    "use_segment": True,
                    "storage_mode": "shared_fs",
                    "helper_extra_args": ["--cluster", "site-seg"],
                },
            }
        }
    )
    assert spec_1n.use_segment is True
    assert spec_1n.resolved_segment() is None
    assert "--segment" not in render_multistep_sbatch(spec_1n, steps, job_name="seg-1n")
    assert "--segment" not in backend.build_submit_steps_argv(
        spec_1n, tmp_path / "steps_1n.json", job_name="seg-1n"
    )
    assert "--segment" not in backend.build_submit_argv(
        spec_1n,
        str(tmp_path / "spool" / "session_entry.sh"),
        job_name="seg-1n",
        container_name="seg-1n",
    )

    # 3. Explicit segment=3 overrides and deduplicates any stale --segment in extra_sbatch_args.
    spec_explicit = LeaseSpec(
        cluster="slurm_broker",
        role="bench",
        spool=str(tmp_path / "spool"),
        nodes=2,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="02:00:00",
        container_image="/shared/images/runtime.sqsh",
        helper_extra_args=("--cluster", "site-seg"),
        segment=3,
        extra_sbatch_args=("--segment=8", "--segment", "6", "--nice=10"),
        use_gres=False,
        storage_mode="shared_fs",
    )
    sbatch_exp = render_multistep_sbatch(spec_explicit, steps, job_name="seg-exp")
    assert sbatch_exp.count("#SBATCH --segment=") == 1
    assert "#SBATCH --segment=3" in sbatch_exp
    assert "#SBATCH 6" not in sbatch_exp
    assert "#SBATCH --nice=10" in sbatch_exp

    cmd_exp = backend.build_submit_steps_argv(
        spec_explicit, tmp_path / "steps_exp.json", job_name="seg-exp"
    )
    assert cmd_exp.count("--segment") == 1
    assert cmd_exp[cmd_exp.index("--segment") + 1] == "3"

    with pytest.raises(ValueError, match="segment must be an integer >= 1"):
        LeaseSpec(spool=str(tmp_path / "spool"), segment=0)
    with pytest.raises(ValueError, match="use_segment must be a bool"):
        LeaseSpec(spool=str(tmp_path / "spool"), use_segment="yes")  # type: ignore[arg-type]


def test_parse_pending_spool_demands_nodes_and_ceil_fallback(tmp_path: Path) -> None:
    """Verify parse_pending_spool_demands parses explicit nodes=4 and derives ceil(gpus/gpn)."""
    spool = tmp_path / "spool-nodes"
    pdir = spool / "pending"
    pdir.mkdir(parents=True)

    (pdir / "a-gang-4n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=4 wall=02:00:00\necho 4n\n",
        encoding="utf-8",
    )
    (pdir / "b-implicit-2n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=8 wall=3600\necho 8g\n",
        encoding="utf-8",
    )
    (pdir / "c-single-1n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=1800\necho 4g\n",
        encoding="utf-8",
    )

    demands_with_gpn = parse_pending_spool_demands(spool, default_gpus_per_node=4)
    assert demands_with_gpn == [
        {"job_id": "a-gang-4n", "gpus": 16, "wall_s": 7200, "nodes": 4},
        {"job_id": "b-implicit-2n", "gpus": 8, "wall_s": 3600, "nodes": 2},
        {"job_id": "c-single-1n", "gpus": 4, "wall_s": 1800, "nodes": 1},
    ]
    # Also supports gpus_per_node keyword alias.
    assert parse_pending_spool_demands(spool, gpus_per_node=4) == demands_with_gpn


def test_ensure_capacity_for_pending_nvl72_gang_pool_same_lease_segment_and_reuse(
    tmp_path: Path,
) -> None:
    """Verify NVL72 Gang same-lease check, auto --segment=K provisioning, and 4N<->4x1N reuse."""
    # 0. LeaseSpec.multi_node_mode defaults, serialization, from_task_spec, and validation.
    default_spec = LeaseSpec(spool=str(tmp_path / "spool-def"))
    assert default_spec.multi_node_mode == "auto"
    assert LeaseSpec.from_dict(default_spec.to_dict()) == default_spec
    legacy_dict = default_spec.to_dict()
    legacy_dict.pop("multi_node_mode")
    assert LeaseSpec.from_dict(legacy_dict).multi_node_mode == "auto"
    for valid_mode in ("auto", "gang", "multistep"):
        s_mode = LeaseSpec.from_task_spec(
            {
                "environment": {
                    "storage_mode": "shared_fs",
                    "spool": str(tmp_path / "spool-m"),
                    "lease": {
                        "provider": "slurm_broker",
                        "multi_node_mode": valid_mode,
                        "max_nodes": 8,
                    },
                }
            }
        )
        assert s_mode.multi_node_mode == valid_mode
    with pytest.raises(ValueError, match="multi_node_mode"):
        LeaseSpec(spool=str(tmp_path / "spool-bad"), multi_node_mode="invalid")  # type: ignore[arg-type]

    # 1. Two independent 1N leases (slurm_job=1001 and slurm_job=1002) CANNOT satisfy a nodes=3
    #    Gang job -> must provision 1 new 3-node Lease with --nodes 3 --ntasks-per-node 1
    #    --gpus-per-node 4 --segment 3!
    spool = tmp_path / "spool-gang-pool"
    pdir = spool / "pending"
    pdir.mkdir(parents=True)
    (pdir / "gang-3n-disagg.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=3 wall=3600\necho disagg-1p2d\n",
        encoding="utf-8",
    )

    now = time.time()
    _write_watcher(
        spool,
        watcher="w-node-a",
        slurm_job="1001",
        alive_epoch=now - 5.0,
        ends_at_epoch=now + 7000.0,
        devices=["0", "1", "2", "3"],
        free=["0", "1", "2", "3"],
    )
    _write_watcher(
        spool,
        watcher="w-node-b",
        slurm_job="1002",
        alive_epoch=now - 5.0,
        ends_at_epoch=now + 7000.0,
        devices=["0", "1", "2", "3"],
        free=["0", "1", "2", "3"],
    )

    spec = LeaseSpec(
        cluster="slurm_broker",
        role="bench",
        spool=str(spool),
        nodes=1,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="02:00:00",
        container_image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
        use_gres=False,
        storage_mode="shared_fs",
        multi_node_mode="gang",
        helper_extra_args=("--cluster", "site-nvl72"),
        max_concurrent_leases=4,
    )

    submitted_cmds: list[tuple[str, ...]] = []
    broker_jobs: list[dict[str, Any]] = [
        {
            "job_id": "1001",
            "job_name": "perfopt-bench-lease-1",
            "state": "RUNNING",
            "nodes": 1,
            "time_limit": "02:00:00",
        },
        {
            "job_id": "1002",
            "job_name": "perfopt-bench-lease-2",
            "state": "RUNNING",
            "nodes": 1,
            "time_limit": "02:00:00",
        },
    ]

    def _broker_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if "list" in cmd:
            return CommandOutput(0, stdout=json.dumps(broker_jobs))
        if "submit" in cmd:
            submitted_cmds.append(cmd)
            jid = f"900{len(submitted_cmds)}"
            broker_jobs.append(
                {
                    "job_id": jid,
                    "job_name": cmd[cmd.index("--job-name") + 1],
                    "state": "PENDING",
                    "nodes": int(cmd[cmd.index("--nodes") + 1]),
                    "time_limit": cmd[cmd.index("--time-limit") + 1],
                }
            )
            return CommandOutput(0, stdout=json.dumps({"job_id": jid}))
        return CommandOutput(1, stderr=f"unexpected: {cmd}")

    backend = BrokerLeaseBackend(
        spec=spec, broker_cli="/opt/bin/slurm-broker", command_runner=_broker_runner
    )

    d_gang = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        session_entry_script=f"{spool}/session_entry.sh",
        max_wall_s=7200,
        max_nodes=8,
        max_concurrent_leases=4,
        now=now,
    )
    assert d_gang.action == "PROVISIONED"
    assert d_gang.nodes == 3
    assert len(submitted_cmds) == 1
    cmd_3n = submitted_cmds[0]
    assert cmd_3n[cmd_3n.index("--nodes") + 1] == "3"
    assert cmd_3n[cmd_3n.index("--ntasks-per-node") + 1] == "1"
    assert cmd_3n[cmd_3n.index("--gpus-per-node") + 1] == "4"
    assert cmd_3n[cmd_3n.index("--segment") + 1] == "3"
    assert cmd_3n[-3:] == ("--", "bash", f"{spool}/session_entry.sh")

    # Second tick sees queued 3N lease -> ALREADY_PENDING (zero duplicate submits!).
    d_gang_dup = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        session_entry_script=f"{spool}/session_entry.sh",
        max_wall_s=7200,
        max_nodes=8,
        max_concurrent_leases=4,
        now=now,
    )
    assert d_gang_dup.action == "ALREADY_PENDING"
    assert d_gang_dup.job_id == d_gang.job_id
    assert len(submitted_cmds) == 1

    # Also verify two separate 1N leases do NOT satisfy even a 2N Gang job (different Slurm jobs!).
    (pdir / "gang-3n-disagg.sh").unlink()
    (pdir / "gang-2n-agg.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=2 wall=3600\necho agg-tp8\n",
        encoding="utf-8",
    )
    broker_jobs[:] = broker_jobs[:2]  # back to only 1001 + 1002
    submitted_cmds.clear()
    d_2n = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        session_entry_script=f"{spool}/session_entry.sh",
        max_wall_s=7200,
        max_nodes=8,
        max_concurrent_leases=4,
        now=now,
    )
    assert d_2n.action == "PROVISIONED"
    assert d_2n.nodes == 2
    assert submitted_cmds[0][submitted_cmds[0].index("--segment") + 1] == "2"

    # 2. One active 4N Lease (slurm_job=5001 with 4 idle watchers) returns NOOP for:
    #    (a) a 4N Gang job, (b) four concurrent 1N jobs, and (c) 1x2N Gang + 2x1N jobs!
    spool_4n = tmp_path / "spool-4n-reuse"
    pdir_4n = spool_4n / "pending"
    pdir_4n.mkdir(parents=True)
    for idx in range(4):
        _write_watcher(
            spool_4n,
            watcher=f"w-5001-n{idx}",
            slurm_job="5001",
            alive_epoch=now - 5.0,
            ends_at_epoch=now + 7000.0,
            devices=["0", "1", "2", "3"],
            free=["0", "1", "2", "3"],
        )

    strict_calls: list[tuple[str, ...]] = []
    strict_backend = BrokerLeaseBackend(
        spec=spec,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=lambda argv: (
            strict_calls.append(tuple(str(a) for a in argv)) or CommandOutput(0, stdout="[]")
        ),
    )

    # 2a. 4N Gang job -> NOOP!
    (pdir_4n / "gang-4n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=4 wall=3600\necho 4n\n", encoding="utf-8"
    )
    d_4n_gang = ensure_capacity_for_pending(
        spec, spool_4n, broker_backend=strict_backend, max_wall_s=7200, max_nodes=8, now=now
    )
    assert d_4n_gang.action == "NOOP"
    assert strict_calls == []

    # 2b. Four concurrent 1N jobs served by the single 4N lease -> NOOP!
    (pdir_4n / "gang-4n.sh").unlink()
    for j in range(4):
        (pdir_4n / f"job-1n-{j}.sh").write_text(
            f"#!/bin/bash\n#spool: gpus=4 wall=3600\necho j{j}\n", encoding="utf-8"
        )
    d_4x1n = ensure_capacity_for_pending(
        spec, spool_4n, broker_backend=strict_backend, max_wall_s=7200, max_nodes=8, now=now
    )
    assert d_4x1n.action == "NOOP"
    assert strict_calls == []

    # 2c. 1x2N Gang job + 2x1N jobs on an active 4N lease MUST NOT reuse the 4N lease
    #     (exact-size gang match required to prevent idle-node kills) -> provisions exact 2N!
    (pdir_4n / "job-1n-2.sh").unlink()
    (pdir_4n / "job-1n-3.sh").unlink()
    (pdir_4n / "gang-2n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=2 wall=3600\necho 2n\n", encoding="utf-8"
    )
    mixed_cmds: list[tuple[str, ...]] = []
    mixed_backend = BrokerLeaseBackend(
        spec=spec,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=lambda argv: (
            CommandOutput(
                0,
                stdout=json.dumps(
                    [
                        {
                            "job_id": "5001",
                            "job_name": "perfopt-bench-lease-4n",
                            "state": "RUNNING",
                            "nodes": 4,
                            "time_limit": "02:00:00",
                        }
                    ]
                ),
            )
            if "list" in argv
            else (
                mixed_cmds.append(tuple(str(a) for a in argv))
                or CommandOutput(0, stdout='{"job_id": "9051"}\n')
            )
        ),
    )
    d_mixed = ensure_capacity_for_pending(
        spec, spool_4n, broker_backend=mixed_backend, max_wall_s=7200, max_nodes=8, now=now
    )
    assert d_mixed.action == "PROVISIONED"
    assert d_mixed.nodes == 2
    assert len(mixed_cmds) == 1
    assert mixed_cmds[0][mixed_cmds[0].index("--nodes") + 1] == "2"
    assert mixed_cmds[0][mixed_cmds[0].index("--segment") + 1] == "2"

    # 2d. Fragmented 4N lease (2 nodes half-busy with 3 free GPUs each, 2 idle nodes -> 14 free GPUs
    #     total) MUST NOT falsely satisfy a 3N Gang job!
    for f in pdir_4n.glob("*.sh"):
        f.unlink()
    (pdir_4n / "gang-3n-need.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=3 wall=3600\necho 3n\n", encoding="utf-8"
    )
    for idx in (0, 1):
        _write_watcher(
            spool_4n,
            watcher=f"w-5001-n{idx}",
            slurm_job="5001",
            alive_epoch=now - 5.0,
            ends_at_epoch=now + 7000.0,
            devices=["0", "1", "2", "3"],
            free=["1", "2", "3"],
            running=[
                {"name": "busy-1g", "devices": ["0"], "gpus": 1, "wall_s": 3600, "elapsed_s": 100}
            ],
        )
    frag_cmds: list[tuple[str, ...]] = []
    frag_backend = BrokerLeaseBackend(
        spec=spec,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=lambda argv: (
            CommandOutput(
                0,
                stdout=json.dumps(
                    [
                        {
                            "job_id": "5001",
                            "job_name": "perfopt-bench-lease-4n",
                            "state": "RUNNING",
                            "nodes": 4,
                            "time_limit": "02:00:00",
                        }
                    ]
                ),
            )
            if "list" in argv
            else (
                frag_cmds.append(tuple(str(a) for a in argv))
                or CommandOutput(0, stdout='{"job_id": "9101"}\n')
            )
        ),
    )
    d_frag = ensure_capacity_for_pending(
        spec, spool_4n, broker_backend=frag_backend, max_wall_s=7200, max_nodes=8, now=now
    )
    assert d_frag.action == "PROVISIONED"
    assert d_frag.nodes == 3
    assert frag_cmds[0][frag_cmds[0].index("--segment") + 1] == "3"


def test_reclaim_idle_leases_multinode_singlenode_busy_protection_and_race_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify idle lease reclaim thresholds (300s/600s), busy protection, race re-check, and 1N scaling."""
    from dataclasses import replace

    from agent_flow.workflows.perf_optimize_v2.execution import lease_bridge as lb_mod

    # 0. LeaseSpec idle release fields default to 300s / 600s and round-trip cleanly.
    default_spec = LeaseSpec(spool=str(tmp_path / "spool-def"))
    assert default_spec.idle_release_multinode_s == 300.0
    assert default_spec.idle_release_singlenode_s == 600.0
    assert LeaseSpec.from_dict(default_spec.to_dict()) == default_spec
    legacy = default_spec.to_dict()
    legacy.pop("idle_release_multinode_s")
    legacy.pop("idle_release_singlenode_s")
    restored = LeaseSpec.from_dict(legacy)
    assert restored.idle_release_multinode_s == 300.0
    assert restored.idle_release_singlenode_s == 600.0
    with pytest.raises(ValueError, match="idle_release_multinode_s"):
        LeaseSpec(spool=str(tmp_path / "spool-bad"), idle_release_multinode_s=-1.0)
    with pytest.raises(ValueError, match="idle_release_singlenode_s"):
        LeaseSpec(spool=str(tmp_path / "spool-bad"), idle_release_singlenode_s=True)  # type: ignore[arg-type]

    # 1. 4N idle lease on broker with pending=[] -> RECLAIMED at 300s, broker cancel called,
    #    watcher files + matching status.json removed, and no duplicate cancel on next tick.
    spool_4n = tmp_path / "spool-idle-4n"
    (spool_4n / "pending").mkdir(parents=True)
    t0 = 10_000.0

    def _refresh_4n_watchers(
        ts: float,
        *,
        busy_node0: bool = False,
        job_id: str = "894985",
    ) -> None:
        for idx in range(4):
            is_busy = busy_node0 and idx == 0
            _write_watcher(
                spool_4n,
                watcher=f"node{idx}-{job_id}",
                slurm_job=job_id,
                alive_epoch=ts - 5.0,
                ends_at_epoch=ts + 10_000.0,
                devices=["0", "1", "2", "3"],
                free=[] if is_busy else ["0", "1", "2", "3"],
                running=(
                    [
                        {
                            "name": "active-1n",
                            "devices": ["0", "1", "2", "3"],
                            "gpus": 4,
                            "wall_s": 1800,
                            "elapsed_s": 50,
                        }
                    ]
                    if is_busy
                    else []
                ),
            )
        (spool_4n / "status.json").write_text(
            json.dumps(
                {
                    "watcher": f"node0-{job_id}",
                    "slurm_job": job_id,
                    "alive_epoch": ts - 5.0,
                    "devices": ["0", "1", "2", "3"],
                    "free": ["0", "1", "2", "3"],
                    "running": [],
                }
            ),
            encoding="utf-8",
        )

    broker_spec = LeaseSpec(
        cluster="slurm_broker",
        role="bench",
        spool=str(spool_4n),
        nodes=4,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="04:00:00",
        container_image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
        storage_mode="shared_fs",
        helper_extra_args=("--cluster", "site-alpha"),
    )
    cancel_cmds: list[tuple[str, ...]] = []
    broker_backend = BrokerLeaseBackend(
        spec=broker_spec,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=lambda argv: (
            cancel_cmds.append(tuple(str(a) for a in argv)) or CommandOutput(0, stdout="ok\n")
        ),
    )
    sup_4n = LeaseSupervisor(
        broker_spec,
        spool_4n / "session_entry.sh",
        backend=broker_backend,
    )

    # Tick at t0 and t0 + 299s: still below 300s threshold -> NOOP, zero cancels.
    _refresh_4n_watchers(t0)
    d0 = sup_4n.ensure_capacity_for_pending(now=t0)
    assert d0.action == "NOOP"
    assert sup_4n._lease_idle_since == {"894985": t0}
    assert cancel_cmds == []

    _refresh_4n_watchers(t0 + 299.0)
    d299 = sup_4n.ensure_capacity_for_pending(now=t0 + 299.0)
    assert d299.action == "NOOP"
    assert cancel_cmds == []

    # Tick at t0 + 300s: triggers RECLAIMED, cancels via broker, removes watchers & status.json.
    _refresh_4n_watchers(t0 + 300.0)
    d300 = sup_4n.ensure_capacity_for_pending(now=t0 + 300.0)
    assert d300.action == "RECLAIMED"
    assert d300.job_id == "894985"
    assert d300.nodes == 4
    assert "300s idle" in d300.reason
    assert cancel_cmds == [("/opt/bin/slurm-broker", "job", "cancel", "site-alpha", "894985")]
    assert "894985" not in sup_4n._lease_idle_since
    assert list((spool_4n / "watchers").glob("*.json")) == []
    assert not (spool_4n / "status.json").exists()

    # Next tick after cleanup: NOOP, no duplicate cancel.
    d360 = sup_4n.ensure_capacity_for_pending(now=t0 + 360.0)
    assert d360.action == "NOOP"
    assert len(cancel_cmds) == 1

    # 2. 4N lease with 1 busy node MUST NEVER be reclaimed and clears _lease_idle_since!
    cancel_cmds.clear()
    t1 = 20_000.0
    _refresh_4n_watchers(t1, busy_node0=False, job_id="895574")
    assert sup_4n.ensure_capacity_for_pending(now=t1).action == "NOOP"
    assert sup_4n._lease_idle_since["895574"] == t1

    _refresh_4n_watchers(t1 + 250.0, busy_node0=True, job_id="895574")
    assert sup_4n.ensure_capacity_for_pending(now=t1 + 250.0).action == "NOOP"
    assert "895574" not in sup_4n._lease_idle_since

    _refresh_4n_watchers(t1 + 600.0, busy_node0=True, job_id="895574")
    assert sup_4n.ensure_capacity_for_pending(now=t1 + 600.0).action == "NOOP"
    assert cancel_cmds == []

    # After busy node finishes at t1+700, timer starts fresh -> not reclaimed at t1+900, reclaimed at t1+1000.
    _refresh_4n_watchers(t1 + 700.0, busy_node0=False, job_id="895574")
    assert sup_4n.ensure_capacity_for_pending(now=t1 + 700.0).action == "NOOP"
    assert sup_4n._lease_idle_since["895574"] == t1 + 700.0
    _refresh_4n_watchers(t1 + 900.0, busy_node0=False, job_id="895574")
    assert sup_4n.ensure_capacity_for_pending(now=t1 + 900.0).action == "NOOP"
    assert cancel_cmds == []
    _refresh_4n_watchers(t1 + 1000.0, busy_node0=False, job_id="895574")
    d_after_busy = sup_4n.ensure_capacity_for_pending(now=t1 + 1000.0)
    assert d_after_busy.action == "RECLAIMED"
    assert d_after_busy.job_id == "895574"
    assert len(cancel_cmds) == 1

    # 3. 1N idle lease on native Slurm: NOT reclaimed at 300s, RECLAIMED at 600s via scancel!
    spool_1n = tmp_path / "spool-idle-1n"
    (spool_1n / "pending").mkdir(parents=True)
    slurm_spec = _sample_lease_spec(tmp_path / "slurm-1n-case", nodes=1, role="bench")
    slurm_spec = replace(slurm_spec, spool=str(spool_1n))
    fake_slurm = _FakeSlurmCluster(start_job_id=77001)
    fake_slurm.jobs["77001"] = "RUNNING"
    sup_1n = LeaseSupervisor(slurm_spec, spool_1n / "session_entry.sh", runner=fake_slurm.runner)
    LeaseState.from_spec(slurm_spec, job_id="77001", status="RUNNING", attempt_id="att-77001").save(
        sup_1n.state_path
    )

    t2 = 30_000.0
    for offset in (0.0, 300.0, 599.0):
        _write_watcher(
            spool_1n,
            watcher="node0-77001",
            slurm_job="77001",
            alive_epoch=t2 + offset - 5.0,
            ends_at_epoch=t2 + offset + 5000.0,
            devices=["0", "1", "2", "3"],
            free=["0", "1", "2", "3"],
            running=[],
        )
        res = sup_1n.ensure_capacity_for_pending(now=t2 + offset)
        assert res.action == "NOOP"
        assert [c for c in fake_slurm.calls if c[0] == "scancel"] == []

    _write_watcher(
        spool_1n,
        watcher="node0-77001",
        slurm_job="77001",
        alive_epoch=t2 + 600.0 - 5.0,
        ends_at_epoch=t2 + 600.0 + 5000.0,
        devices=["0", "1", "2", "3"],
        free=["0", "1", "2", "3"],
        running=[],
    )
    d_1n = sup_1n.ensure_capacity_for_pending(now=t2 + 600.0)
    assert d_1n.action == "RECLAIMED"
    assert d_1n.job_id == "77001"
    assert d_1n.nodes == 1
    assert [c for c in fake_slurm.calls if c[0] == "scancel"] == [("scancel", "77001")]
    assert list((spool_1n / "watchers").glob("*.json")) == []
    updated_state = LeaseState.load(sup_1n.state_path)
    assert updated_state.job_id == ""
    assert updated_state.status == "RELEASED"
    assert "77001" in updated_state.previous_job_ids

    # 4. Pre-cancel double-check aborts reclaim if a matching job arrives concurrently!
    cancel_cmds.clear()
    t3 = 40_000.0
    _refresh_4n_watchers(t3, busy_node0=False, job_id="899001")
    assert sup_4n.reclaim_idle_leases(now=t3) == []
    _refresh_4n_watchers(t3 + 310.0, busy_node0=False, job_id="899001")
    orig_parse = lb_mod.parse_pending_spool_demands
    parse_calls = [0]

    def _racy_parse(root: Path, **kw: Any) -> list[dict[str, Any]]:
        parse_calls[0] += 1
        if parse_calls[0] == 1:
            return []
        return [{"job_id": "late-gang-4n", "gpus": 16, "wall_s": 1800, "nodes": 4}]

    monkeypatch.setattr(lb_mod, "parse_pending_spool_demands", _racy_parse)
    try:
        assert sup_4n.reclaim_idle_leases(now=t3 + 310.0) == []
    finally:
        monkeypatch.setattr(lb_mod, "parse_pending_spool_demands", orig_parse)
    assert cancel_cmds == []
    assert "899001" not in sup_4n._lease_idle_since

    # 5. Single sporadic 1N pending job beside an idle 4N lease provisions a 1N lease immediately
    #    (rather than locking the 4N lease) and reclaims the idle 4N lease after 300s!
    spool_sporadic = tmp_path / "spool-sporadic"
    (spool_sporadic / "pending").mkdir(parents=True)
    (spool_sporadic / "pending" / "single-1n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=1800\necho sporadic\n",
        encoding="utf-8",
    )
    t4 = 50_000.0
    for idx in range(4):
        _write_watcher(
            spool_sporadic,
            watcher=f"n{idx}-6001",
            slurm_job="6001",
            alive_epoch=t4 - 5.0,
            ends_at_epoch=t4 + 8000.0,
            devices=["0", "1", "2", "3"],
            free=["0", "1", "2", "3"],
            running=[],
        )
    sp_spec = replace(broker_spec, spool=str(spool_sporadic), max_concurrent_leases=4)
    sp_submits: list[tuple[str, ...]] = []
    sp_cancels: list[tuple[str, ...]] = []
    sp_jobs: list[dict[str, Any]] = [
        {
            "job_id": "6001",
            "job_name": "perfopt-bench-lease-4n",
            "state": "RUNNING",
            "nodes": 4,
            "time_limit": "04:00:00",
        }
    ]

    def _sp_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if "list" in cmd:
            return CommandOutput(0, stdout=json.dumps(sp_jobs))
        if "submit" in cmd:
            sp_submits.append(cmd)
            jid = f"610{len(sp_submits)}"
            sp_jobs.append(
                {
                    "job_id": jid,
                    "job_name": cmd[cmd.index("--job-name") + 1],
                    "state": "PENDING",
                    "nodes": int(cmd[cmd.index("--nodes") + 1]),
                    "time_limit": cmd[cmd.index("--time-limit") + 1],
                }
            )
            return CommandOutput(0, stdout=json.dumps({"job_id": jid}))
        if "cancel" in cmd:
            sp_cancels.append(cmd)
            return CommandOutput(0, stdout="ok\n")
        return CommandOutput(1, stderr=f"unexpected: {cmd}")

    sp_backend = BrokerLeaseBackend(
        spec=sp_spec, broker_cli="/opt/bin/slurm-broker", command_runner=_sp_runner
    )
    sp_sup = LeaseSupervisor(sp_spec, spool_sporadic / "session_entry.sh", backend=sp_backend)

    # Tick at t4: provisions a 1N lease for single-1n AND starts idle timer for 4N lease 6001!
    d_sp1 = sp_sup.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t4)
    assert d_sp1.action == "PROVISIONED"
    assert d_sp1.nodes == 1
    assert sp_submits[0][sp_submits[0].index("--nodes") + 1] == "1"
    assert sp_sup._lease_idle_since["6001"] == t4

    # Tick at t4 + 300s (single-1n covered by queued 1N lease): 4N lease 6001 is RECLAIMED!
    for idx in range(4):
        _write_watcher(
            spool_sporadic,
            watcher=f"n{idx}-6001",
            slurm_job="6001",
            alive_epoch=t4 + 295.0,
            ends_at_epoch=t4 + 8000.0,
            devices=["0", "1", "2", "3"],
            free=["0", "1", "2", "3"],
            running=[],
        )
    d_sp2 = sp_sup.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t4 + 300.0)
    assert d_sp2.action == "RECLAIMED"
    assert d_sp2.job_id == "6001"
    assert d_sp2.nodes == 4
    assert len(sp_cancels) == 1
    assert sp_cancels[0][-1] == "6001"


def test_short_multinode_verification_wall_cap_and_long_benchmark_preservation(
    tmp_path: Path,
) -> None:
    """Short multi-node verification jobs cap wall_time; long >=5400s benchmarks keep 04:00:00."""
    spool = tmp_path / "spool-wall-cap"
    pdir = spool / "pending"
    pdir.mkdir(parents=True)

    spec = LeaseSpec(
        cluster="slurm_broker",
        role="bench",
        spool=str(spool),
        nodes=1,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="04:00:00",
        container_image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
        use_gres=False,
        storage_mode="shared_fs",
        multi_node_mode="gang",
        helper_extra_args=("--cluster", "site-alpha"),
        max_concurrent_leases=4,
    )
    now = 60_000.0
    submitted: list[tuple[str, ...]] = []

    def _runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if "list" in cmd:
            return CommandOutput(0, stdout="[]")
        if "submit" in cmd:
            submitted.append(cmd)
            return CommandOutput(0, stdout=json.dumps({"job_id": f"920{len(submitted)}"}))
        return CommandOutput(1, stderr=f"unexpected: {cmd}")

    backend = BrokerLeaseBackend(
        spec=spec, broker_cli="/opt/bin/slurm-broker", command_runner=_runner
    )

    # 1. Short 4N verification job (wall=2400s) -> 01:10:00 (4200s = 2400 + 1800) instead of 04:00:00.
    (pdir / "tp16-verify.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=4 wall=2400\necho verify\n",
        encoding="utf-8",
    )
    d_short = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        max_wall_s=14400,
        max_nodes=8,
        now=now,
    )
    assert d_short.action == "PROVISIONED"
    assert d_short.nodes == 4
    assert d_short.wall_time == "01:10:00"
    assert submitted[-1][submitted[-1].index("--time-limit") + 1] == "01:10:00"

    # 2. Very short 2N smoke job (wall=600s) -> minimum floor 01:00:00 (3600s).
    (pdir / "tp16-verify.sh").unlink()
    (pdir / "tp8-smoke.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=2 wall=600\necho smoke\n",
        encoding="utf-8",
    )
    d_smoke = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        max_wall_s=14400,
        max_nodes=8,
        now=now,
    )
    assert d_smoke.action == "PROVISIONED"
    assert d_smoke.nodes == 2
    assert d_smoke.wall_time == "01:00:00"
    assert submitted[-1][submitted[-1].index("--time-limit") + 1] == "01:00:00"

    # 3. Long 3N benchmark (wall=9600s) -> preserves full 04:00:00 wall limit!
    (pdir / "tp8-smoke.sh").unlink()
    (pdir / "disagg-3n-long.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=3 wall=9600\necho long\n",
        encoding="utf-8",
    )
    d_long = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        max_wall_s=14400,
        max_nodes=8,
        now=now,
    )
    assert d_long.action == "PROVISIONED"
    assert d_long.nodes == 3
    assert d_long.wall_time == "04:00:00"
    assert submitted[-1][submitted[-1].index("--time-limit") + 1] == "04:00:00"

    # 4. 5400s multi-node benchmark (> 3600s) -> also preserves full 04:00:00 wall limit!
    (pdir / "disagg-3n-long.sh").unlink()
    (pdir / "agg-3n-5400.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=3 wall=5400\necho bench\n",
        encoding="utf-8",
    )
    d_5400 = ensure_capacity_for_pending(
        spec,
        spool,
        broker_backend=backend,
        max_wall_s=14400,
        max_nodes=8,
        now=now,
    )
    assert d_5400.action == "PROVISIONED"
    assert d_5400.nodes == 3
    assert d_5400.wall_time == "04:00:00"


def test_list_active_slurm_jobs_preserves_maintenance_reason_with_commas() -> None:
    """list_active_slurm_jobs preserves full trailing %R reason containing commas/parentheses."""
    assert "reserved for maintenance" in MAINTENANCE_REASON_TOKENS
    assert is_maintenance_reason("(ReqNodeNotAvail, Reserved for maintenance)") is True
    assert is_maintenance_reason("ReqNodeNotAvail, Reserved for maintenance") is True
    assert is_maintenance_reason("(PartitionDown)") is True
    assert is_maintenance_reason("(PartitionInactive)") is True
    assert is_maintenance_reason("(Resources)") is False

    seen_argvs: list[list[str]] = []

    def _runner(argv: Sequence[str]) -> CommandOutput:
        cmd = [str(a) for a in argv]
        seen_argvs.append(cmd)
        return CommandOutput(
            0,
            stdout="\n".join(
                [
                    "9101|PENDING|4|4:00:00|4:00:00|perfopt-bench-lease-4n-aaaa1111|"
                    "(ReqNodeNotAvail, Reserved for maintenance)",
                    "9102|PENDING|2|4:00:00|4:00:00|perfopt-bench-lease-2n-bbbb2222|"
                    "ReqNodeNotAvail, Reserved for maintenance",
                    "9103|RUNNING|1|4:00:00|3:20:00|perfopt-bench-lease-1n-cccc3333|node01",
                ]
            )
            + "\n",
        )

    jobs = list_active_slurm_jobs(_runner, partition="gpu-part")
    assert seen_argvs == [
        ["squeue", "-h", "--me", "-o", "%i|%T|%D|%l|%L|%j|%R", "-p", "gpu-part"],
    ]
    assert len(jobs) == 3
    assert jobs[0]["job_id"] == "9101"
    assert jobs[0]["state"] == "PENDING"
    assert jobs[0]["nodes"] == "4"
    assert jobs[0]["job_name"] == "perfopt-bench-lease-4n-aaaa1111"
    assert jobs[0]["reason"] == "(ReqNodeNotAvail, Reserved for maintenance)"
    assert jobs[1]["reason"] == "ReqNodeNotAvail, Reserved for maintenance"
    assert jobs[2]["state"] == "RUNNING"
    assert jobs[2]["reason"] == "node01"

    # Transport/auth failure raises RuntimeError so callers conservatively hold.
    with pytest.raises(RuntimeError, match="transport/auth error"):
        list_active_slurm_jobs(lambda _argv: CommandOutput(124, stderr="timed out"))


def test_ensure_capacity_for_pending_cancels_maintenance_blocked_pending_leases(
    tmp_path: Path,
) -> None:
    """Own PENDING leases stuck on Reserved for maintenance are cancelled without resubmitting."""
    # 1. Native Slurm (squeue + scancel) via LeaseSupervisor.ensure_capacity_for_pending().
    spool = tmp_path / "spool-maint-native"
    pdir = spool / "pending"
    pdir.mkdir(parents=True)
    (pdir / "bench-1.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=1800\necho bench\n",
        encoding="utf-8",
    )
    entry = spool / "session_entry.sh"
    entry.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")

    spec = LeaseSpec(
        cluster="site-b",
        role="bench",
        spool=str(spool),
        nodes=1,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="04:00:00",
        container_image="/raid/images/trtllm.sqsh",
        storage_mode="shared_fs",
        max_concurrent_leases=4,
    )

    now = 80_000.0
    # One busy RUNNING lease 9100 on the pool (cannot run bench-1 immediately).
    _write_watcher(
        spool,
        watcher="n0-9100",
        slurm_job="9100",
        alive_epoch=now - 5.0,
        ends_at_epoch=now + 1200.0,
        devices=["0", "1", "2", "3"],
        free=[],
        running=[{"id": "other-job", "devices": ["0", "1", "2", "3"], "wall_s": 1200}],
    )

    cancelled: list[str] = []
    sbatch_calls: list[tuple[str, ...]] = []

    def _native_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if cmd[0] == "squeue":
            return CommandOutput(
                0,
                stdout="\n".join(
                    [
                        "9100|RUNNING|1|4:00:00|0:20:00|perfopt-bench-lease-1n-run00001|node01",
                        "9101|PENDING|1|4:00:00|4:00:00|perfopt-bench-lease-1n-blk00001|"
                        "(ReqNodeNotAvail, Reserved for maintenance)",
                        "9102|PENDING|2|4:00:00|4:00:00|perfopt-bench-lease-2n-blk00002|"
                        "(ReqNodeNotAvail, Reserved for maintenance)",
                        "9999|PENDING|4|4:00:00|4:00:00|unrelated-training-job|"
                        "(ReqNodeNotAvail, Reserved for maintenance)",
                    ]
                )
                + "\n",
            )
        if cmd[0] == "scancel":
            cancelled.append(cmd[1])
            return CommandOutput(0, stdout="")
        if cmd[0] == "sbatch" or (cmd[0] in ("sh", "bash") and "sbatch" in " ".join(cmd)):
            sbatch_calls.append(cmd)
            return CommandOutput(0, stdout="9998;site-b\n")
        return CommandOutput(1, stderr=f"unexpected command: {cmd}")

    from dataclasses import replace

    sup = LeaseSupervisor(spec, entry, runner=_native_runner)
    sup.save_state(
        replace(
            LeaseState.from_spec(
                spec,
                job_id="9100",
                status="HANDOVER",
                attempt_id="att-maint-test",
            ),
            successor_job_id="9101",
        )
    )

    decision = sup.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=now)
    assert decision.action == "MAINTENANCE_BLOCKED"
    assert decision.job_id == "9101,9102"
    assert decision.nodes == 3
    assert "site blocked by maintenance reservation" in decision.reason
    assert "cancelled 2 blocked pending lease(s)" in decision.reason
    assert cancelled == ["9101", "9102"]  # Only own blocked PENDING leases cancelled!
    assert sbatch_calls == []  # Zero new leases submitted into maintenance window!
    persisted = LeaseState.load(sup.state_path)
    assert persisted.job_id == "9100"
    assert persisted.successor_job_id == ""
    assert "9101" in persisted.previous_job_ids
    assert persisted.last_decision == "MAINTENANCE_BLOCKED"
    # Active RUNNING lease 9100 exists -> pending script is preserved for it.
    assert (pdir / "bench-1.sh").is_file()
    assert not (spool / "done" / "bench-1.rc").exists()

    # 2. BrokerLeaseBackend path also cancels maintenance-blocked PENDING leases via broker.cancel.
    spool_b = tmp_path / "spool-maint-broker"
    (spool_b / "pending").mkdir(parents=True)
    (spool_b / "pending" / "bench-2.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-b2 wall=1800\necho bench\n",
        encoding="utf-8",
    )
    broker_spec = LeaseSpec(
        cluster="slurm_broker",
        role="bench",
        spool=str(spool_b),
        nodes=1,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="04:00:00",
        container_image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
        use_gres=False,
        storage_mode="shared_fs",
        helper_extra_args=("--cluster", "cluster-b"),
        max_concurrent_leases=4,
    )
    broker_cancels: list[tuple[str, ...]] = []
    broker_submits: list[tuple[str, ...]] = []

    def _broker_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if "list" in cmd:
            return CommandOutput(
                0,
                stdout=json.dumps(
                    [
                        {
                            "job_id": "7701",
                            "job_name": "perfopt-bench-lease-1n-dead01",
                            "state": "PENDING",
                            "nodes": 1,
                            "time_limit": "04:00:00",
                            "reason": "(ReqNodeNotAvail, Reserved for maintenance)",
                        }
                    ]
                ),
            )
        if "cancel" in cmd:
            broker_cancels.append(cmd)
            return CommandOutput(0, stdout="ok\n")
        if "submit" in cmd:
            broker_submits.append(cmd)
            return CommandOutput(0, stdout=json.dumps({"job_id": "7799"}))
        return CommandOutput(1, stderr=f"unexpected: {cmd}")

    backend = BrokerLeaseBackend(
        spec=broker_spec,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=_broker_runner,
    )
    d_broker = ensure_capacity_for_pending(
        broker_spec,
        spool_b,
        broker_backend=backend,
        max_wall_s=14400,
        max_nodes=8,
        now=now,
    )
    assert d_broker.action == "MAINTENANCE_BLOCKED"
    assert d_broker.job_id == "7701"
    assert broker_cancels == [("/opt/bin/slurm-broker", "job", "cancel", "cluster-b", "7701")]
    assert broker_submits == []
    # Zero RUNNING leases on broker spool -> stranded pending job fails over with EX_TEMPFAIL (75).
    assert not (spool_b / "pending" / "bench-2.sh").exists()
    assert (spool_b / "done" / "bench-2.rc").read_text(encoding="utf-8").strip() == "75"
    rec_b2 = json.loads((spool_b / "done" / "bench-2.json").read_text(encoding="utf-8"))
    assert rec_b2["name"] == "bench-2"
    assert rec_b2["rc"] == 75
    assert rec_b2["reason"] == "maintenance_blocked"
    assert rec_b2["token"] == "tok-b2"


def test_lease_supervisor_maintenance_cooldown_stops_resubmit_loop_and_fails_over_pending(
    tmp_path: Path,
) -> None:
    """3x 60s maintenance ticks: Tick 1 cancels + fails over (rc=75) + 600s cooldown; Tick 2/3 do 0 submits."""
    from agent_flow.workflows.perf_optimize_v2.execution.spool_adapter import poll_spool_job

    spool = tmp_path / "spool-maint-cooldown"
    pdir = spool / "pending"
    pdir.mkdir(parents=True)
    entry = spool / "session_entry.sh"
    entry.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")

    spec = LeaseSpec(
        cluster="site-b",
        role="bench",
        spool=str(spool),
        nodes=1,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="04:00:00",
        container_image="/raid/images/trtllm.sqsh",
        storage_mode="shared_fs",
        max_concurrent_leases=4,
    )

    with pytest.raises(ValueError, match="maintenance_cooldown_s"):
        LeaseSupervisor(spec, entry, maintenance_cooldown_s=-1.0)
    with pytest.raises(ValueError, match="maintenance_cooldown_s"):
        LeaseSupervisor(spec, entry, maintenance_cooldown_s=True)  # type: ignore[arg-type]

    state: dict[str, Any] = {
        "in_maint": True,
        "jobs": [
            {
                "job_id": "8101",
                "job_name": "perfopt-bench-lease-1n-init01",
                "state": "PENDING",
                "nodes": 1,
                "reason": "(ReqNodeNotAvail, Reserved for maintenance)",
            }
        ],
        "squeue_calls": 0,
        "sbatch_calls": 0,
        "cancelled": [],
        "next_id": 8102,
    }

    def _runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if cmd[0] == "squeue":
            state["squeue_calls"] += 1
            lines = [
                f"{j['job_id']}|{j['state']}|{j['nodes']}|4:00:00|4:00:00|{j['job_name']}|{j['reason']}"
                for j in state["jobs"]
            ]
            return CommandOutput(0, stdout="\n".join(lines) + ("\n" if lines else ""))
        if cmd[0] == "scancel":
            jid = cmd[1]
            state["cancelled"].append(jid)
            state["jobs"] = [j for j in state["jobs"] if j["job_id"] != jid]
            return CommandOutput(0, stdout="")
        if cmd[0] == "sbatch" or (cmd[0] in ("sh", "bash") and "sbatch" in " ".join(cmd)):
            state["sbatch_calls"] += 1
            jid = str(state["next_id"])
            state["next_id"] += 1
            state["jobs"].append(
                {
                    "job_id": jid,
                    "job_name": f"perfopt-bench-lease-1n-j{jid}",
                    "state": "PENDING",
                    "nodes": 1,
                    "reason": "(ReqNodeNotAvail, Reserved for maintenance)"
                    if state["in_maint"]
                    else "(Resources)",
                }
            )
            return CommandOutput(0, stdout=f"{jid};site-b\n")
        return CommandOutput(1, stderr=f"unexpected command: {cmd}")

    sup = LeaseSupervisor(spec, entry, runner=_runner)
    assert sup.maintenance_cooldown_s == pytest.approx(600.0)
    assert sup._maintenance_blocked_until == 0.0

    (pdir / "job-stranded-1.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-maint-01 wall=1800\necho stranded\n",
        encoding="utf-8",
    )

    t0 = 90_000.0
    # Tick 1 (t0): cancels blocked lease 8101, fails over pending job (rc=75), trips 600s cooldown.
    d1 = sup.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t0)
    assert d1.action == "MAINTENANCE_BLOCKED"
    assert d1.job_id == "8101"
    assert state["cancelled"] == ["8101"]
    assert state["sbatch_calls"] == 0
    assert state["squeue_calls"] == 1
    assert sup._maintenance_blocked_until == pytest.approx(t0 + 600.0)
    assert not (pdir / "job-stranded-1.sh").exists()
    assert (spool / "done" / "job-stranded-1.rc").read_text(encoding="utf-8").strip() == "75"
    rec1 = json.loads((spool / "done" / "job-stranded-1.json").read_text(encoding="utf-8"))
    assert rec1["name"] == "job-stranded-1"
    assert rec1["rc"] == 75
    assert rec1["reason"] == "maintenance_blocked"
    assert rec1["token"] == "tok-maint-01"
    polled1 = poll_spool_job(spool, "job-stranded-1", token="tok-maint-01")
    assert polled1.done is True
    assert polled1.rc == 75
    assert polled1.reason == "maintenance_blocked"

    # Tick 2 (t0 + 60s) & Tick 3 (t0 + 120s): even with a newly arrived pending script,
    # 0 sbatch submits AND 0 squeue calls during the 600s maintenance cooldown!
    (pdir / "job-late-2.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-maint-02 wall=1800\necho late\n",
        encoding="utf-8",
    )
    d2 = sup.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t0 + 60.0)
    assert d2.action == "MAINTENANCE_BLOCKED"
    assert "maintenance cooldown active" in d2.reason
    assert state["sbatch_calls"] == 0
    assert state["squeue_calls"] == 1
    assert not (pdir / "job-late-2.sh").exists()
    polled2 = poll_spool_job(spool, "job-late-2", token="tok-maint-02")
    assert polled2.done is True
    assert polled2.rc == 75
    assert polled2.reason == "maintenance_blocked"

    d3 = sup.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t0 + 120.0)
    assert d3.action == "MAINTENANCE_BLOCKED"
    assert "maintenance cooldown active" in d3.reason
    assert state["sbatch_calls"] == 0
    assert state["squeue_calls"] == 1

    # After 600s cooldown expires (t0 + 600s) and maintenance ends -> normal provisioning resumes!
    state["in_maint"] = False
    (pdir / "job-recovered-3.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-ok-03 wall=1800\necho ok\n",
        encoding="utf-8",
    )
    d4 = sup.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t0 + 600.0)
    assert d4.action == "PROVISIONED"
    assert d4.job_id == "8102"
    assert state["sbatch_calls"] == 1
    assert sup._maintenance_blocked_until == 0.0


def test_multinode_lease_100pct_full_node_utilization_and_subnode_rejection(
    tmp_path: Path,
) -> None:
    """Multi-node leases reject sub-node (gpus<gpn) jobs and require 100% full-node occupancy."""
    now = 95_000.0

    def _make_setup(
        case_name: str,
        lease_nodes: int,
        *,
        busy_nodes: int = 0,
    ) -> tuple[Path, LeaseSpec, BrokerLeaseBackend, list[tuple[str, ...]], list[tuple[str, ...]]]:
        spool = tmp_path / case_name
        (spool / "pending").mkdir(parents=True)
        for idx in range(lease_nodes):
            is_busy = idx < busy_nodes
            _write_watcher(
                spool,
                watcher=f"n{idx}-5001",
                slurm_job="5001",
                alive_epoch=now - 5.0,
                ends_at_epoch=now + 8000.0,
                devices=["0", "1", "2", "3"],
                free=[] if is_busy else ["0", "1", "2", "3"],
                running=(
                    [{"name": f"busy-{idx}", "devices": ["0", "1", "2", "3"], "gpus": 4}]
                    if is_busy
                    else []
                ),
            )
        spec = LeaseSpec(
            cluster="slurm_broker",
            role="bench",
            spool=str(spool),
            nodes=1,
            gpus_per_node=4,
            partition="gpu-part",
            account="perf-acct",
            wall_time="04:00:00",
            container_image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
            use_gres=False,
            storage_mode="shared_fs",
            helper_extra_args=("--cluster", "cluster-a"),
            max_concurrent_leases=4,
        )
        submits: list[tuple[str, ...]] = []
        cancels: list[tuple[str, ...]] = []
        active: list[dict[str, Any]] = [
            {
                "job_id": "5001",
                "job_name": f"perfopt-bench-lease-{lease_nodes}n",
                "state": "RUNNING",
                "nodes": lease_nodes,
                "time_limit": "04:00:00",
            }
        ]

        def _runner(argv: Sequence[str]) -> CommandOutput:
            cmd = tuple(str(a) for a in argv)
            if "list" in cmd:
                return CommandOutput(0, stdout=json.dumps(active))
            if "submit" in cmd:
                submits.append(cmd)
                return CommandOutput(0, stdout=json.dumps({"job_id": f"620{len(submits)}"}))
            if "cancel" in cmd:
                cancels.append(cmd)
                return CommandOutput(0, stdout="ok\n")
            return CommandOutput(1, stderr=f"unexpected: {cmd}")

        backend = BrokerLeaseBackend(
            spec=spec, broker_cli="/opt/bin/slurm-broker", command_runner=_runner
        )
        return spool, spec, backend, submits, cancels

    # 1. 4N lease with 4x sub-node (gpus=1) jobs -> rejected from 4N, provisions 1N lease!
    spool_sub, spec_sub, be_sub, sub_sub, _ = _make_setup("mn-4n-subnode", 4)
    for i in range(4):
        (spool_sub / "pending" / f"sub-{i}.sh").write_text(
            "#!/bin/bash\n#spool: gpus=1 wall=1800\necho sub\n", encoding="utf-8"
        )
    d_sub = ensure_capacity_for_pending(
        spec_sub, spool_sub, broker_backend=be_sub, max_wall_s=14400, max_nodes=8, now=now
    )
    assert d_sub.action == "PROVISIONED"
    assert d_sub.nodes == 1
    assert len(sub_sub) == 1

    # 2. 4N lease with 2x 1N (gpus=4) jobs (50%) -> rejected from 4N, provisions 1N & reclaims idle 4N!
    spool_half, spec_half, be_half, sub_half, can_half = _make_setup("mn-4n-half", 4)
    for i in range(2):
        (spool_half / "pending" / f"full-{i}.sh").write_text(
            "#!/bin/bash\n#spool: gpus=4 wall=1800\necho full\n", encoding="utf-8"
        )
    sup_half = LeaseSupervisor(spec_half, spool_half / "session_entry.sh", backend=be_half)
    d_half = sup_half.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=now)
    assert d_half.action == "PROVISIONED"
    assert d_half.nodes == 1
    assert len(sub_half) == 1
    assert sup_half._lease_idle_since["5001"] == now
    # After 300s idle with only 2x 1N pending, idle 4N lease is reclaimed cleanly!
    for idx in range(4):
        _write_watcher(
            spool_half,
            watcher=f"n{idx}-5001",
            slurm_job="5001",
            alive_epoch=now + 295.0,
            ends_at_epoch=now + 8000.0,
        )
    reclaimed = sup_half.reclaim_idle_leases(now=now + 300.0)
    assert len(reclaimed) == 1
    assert reclaimed[0].job_id == "5001"
    assert len(can_half) == 1

    # 3. 4N lease with 3x 1N (gpus=4) + 1x (gpus=1) -> NOT 100% full -> provisions 1N lease!
    spool_3n, spec_3n, be_3n, sub_3n, _ = _make_setup("mn-4n-three", 4)
    for i in range(3):
        (spool_3n / "pending" / f"full-{i}.sh").write_text(
            "#!/bin/bash\n#spool: gpus=4 wall=1800\necho full\n", encoding="utf-8"
        )
    (spool_3n / "pending" / "sub-1g.sh").write_text(
        "#!/bin/bash\n#spool: gpus=1 wall=1800\necho sub\n", encoding="utf-8"
    )
    d_3n = ensure_capacity_for_pending(
        spec_3n, spool_3n, broker_backend=be_3n, max_wall_s=14400, max_nodes=8, now=now
    )
    assert d_3n.action == "PROVISIONED"
    assert d_3n.nodes == 1
    assert len(sub_3n) == 1

    # 4. 4N lease with 4x 1N (gpus=4) (100% full!) -> NOOP (0 submits, 0 reclaims)!
    spool_full, spec_full, be_full, sub_full, can_full = _make_setup("mn-4n-full", 4)
    for i in range(4):
        (spool_full / "pending" / f"full-{i}.sh").write_text(
            "#!/bin/bash\n#spool: gpus=4 wall=1800\necho full\n", encoding="utf-8"
        )
    sup_full = LeaseSupervisor(spec_full, spool_full / "session_entry.sh", backend=be_full)
    d_full = sup_full.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=now)
    assert d_full.action == "NOOP"
    assert sub_full == []
    assert "5001" not in sup_full._lease_idle_since
    assert can_full == []

    # 5. 4N lease with 2 busy nodes + 2x 1N (gpus=4) (2+2=4 -> 100% full!) -> NOOP!
    spool_part, spec_part, be_part, sub_part, _ = _make_setup("mn-4n-2busy", 4, busy_nodes=2)
    for i in range(2):
        (spool_part / "pending" / f"full-{i}.sh").write_text(
            "#!/bin/bash\n#spool: gpus=4 wall=1800\necho full\n", encoding="utf-8"
        )
    d_part = ensure_capacity_for_pending(
        spec_part, spool_part, broker_backend=be_part, max_wall_s=14400, max_nodes=8, now=now
    )
    assert d_part.action == "NOOP"
    assert sub_part == []

    # 6. 2N lease: 1x 1N (50%) -> provisions 1N; 2x 1N (100% full) -> NOOP!
    spool_2n, spec_2n, be_2n, sub_2n, _ = _make_setup("mn-2n-exact", 2)
    (spool_2n / "pending" / "full-0.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=1800\necho full\n", encoding="utf-8"
    )
    d_2n_one = ensure_capacity_for_pending(
        spec_2n, spool_2n, broker_backend=be_2n, max_wall_s=14400, max_nodes=8, now=now
    )
    assert d_2n_one.action == "PROVISIONED"
    assert d_2n_one.nodes == 1
    assert len(sub_2n) == 1

    (spool_2n / "pending" / "full-1.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=1800\necho full\n", encoding="utf-8"
    )
    sub_2n.clear()
    d_2n_two = ensure_capacity_for_pending(
        spec_2n, spool_2n, broker_backend=be_2n, max_wall_s=14400, max_nodes=8, now=now
    )
    assert d_2n_two.action == "NOOP"
    assert sub_2n == []


def test_render_multistep_sbatch_kill_on_bad_exit_and_pgid_cleanup(tmp_path: Path) -> None:
    """Service srun steps default to --kill-on-bad-exit=1 and reap entire process groups via set -m."""
    spec = _sample_lease_spec(tmp_path, nodes=3, role="bench")
    steps = [
        BrokerStepSpec(
            command=("bash", "-c", "echo ctx-0"),
            image="/raid/images/trtllm.sqsh",
            container_name="ctx-0",
            nodes=1,
            ntasks=4,
            ntasks_per_node=4,
            gpus_per_node=4,
            relative=0,
        ),
        BrokerStepSpec(
            command=("bash", "-c", "echo gen-0"),
            image="/raid/images/trtllm.sqsh",
            container_name="gen-0",
            nodes=1,
            ntasks=4,
            ntasks_per_node=4,
            gpus_per_node=4,
            relative=1,
        ),
        BrokerStepSpec(
            command=("bash", "-c", "echo main"),
            image="/raid/images/trtllm.sqsh",
            container_name="main",
            overlap=True,
            nodes=1,
            ntasks=1,
            ntasks_per_node=1,
            relative=0,
        ),
    ]
    sbatch = render_multistep_sbatch(
        spec,
        steps,
        job_name="ms-kobe-pgid",
        service_status_dir=str(tmp_path / "svc_status"),
        service_step_names=("ctx_0", "gen_0"),
    )
    assert sbatch.count("--kill-on-bad-exit=1") == 2
    assert "\nset -m\n" in sbatch
    assert "\nset +m\n" in sbatch
    assert 'kill -TERM -- "-$pid"' in sbatch
    assert 'kill -KILL -- "-$pid"' in sbatch

    # Deduplication when LeaseSpec.step_args already specifies --kill-on-bad-exit=1.
    spec_with_kobe = LeaseSpec(
        **{**spec.to_dict(), "step_args": ("--kill-on-bad-exit=1",)}  # type: ignore[arg-type]
    )
    sbatch_dedup = render_multistep_sbatch(spec_with_kobe, steps, job_name="ms-kobe-dedup")
    for line in sbatch_dedup.splitlines():
        if "srun" in line:
            assert line.count("--kill-on-bad-exit=1") == 1

    # Real bash execution: fake service srun spawns a grandchild sleeper; cleanup MUST reap it!
    grandchild_pid_file = tmp_path / "svc_grandchild.pid"
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    fake_srun = fake_bin / "srun"
    fake_srun.write_text(
        "#!/usr/bin/env bash\n"
        'for arg in "$@"; do\n'
        '  if [[ "$arg" == *"--overlap"* ]]; then\n'
        "    sleep 0.3\n"
        "    exit 0\n"
        "  fi\n"
        "done\n"
        "sleep 60 &\n"
        f'echo "$!" >> {shlex.quote(str(grandchild_pid_file))}\n'
        "wait\n",
        encoding="utf-8",
    )
    fake_srun.chmod(0o755)

    sbatch_file = tmp_path / "kobe_pgid.sbatch"
    sbatch_file.write_text(sbatch, encoding="utf-8")
    run_res = subprocess.run(
        ["bash", str(sbatch_file)],
        env={"PATH": f"{fake_bin}:/usr/bin:/bin", "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert run_res.returncode == 0, run_res.stderr
    gc_pids = [
        int(line.strip())
        for line in grandchild_pid_file.read_text(encoding="utf-8").splitlines()
        if line.strip().isdigit()
    ]
    assert len(gc_pids) >= 1
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        alive = []
        for pid in gc_pids:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                continue
            alive.append(pid)
        if not alive:
            break
        time.sleep(0.05)
    for pid in gc_pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_lease_supervisor_persists_maintenance_across_restart_and_exponential_backoff(
    tmp_path: Path,
) -> None:
    """LeaseSupervisor persists .site_maintenance.json across restart with 600->1800->3600s backoff."""
    spool = tmp_path / "spool-maint-persist"
    pdir = spool / "pending"
    pdir.mkdir(parents=True)
    entry = spool / "session_entry.sh"
    entry.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")

    spec = LeaseSpec(
        cluster="site-b",
        role="bench",
        spool=str(spool),
        nodes=1,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="04:00:00",
        container_image="/raid/images/trtllm.sqsh",
        storage_mode="shared_fs",
        max_concurrent_leases=4,
    )

    state: dict[str, Any] = {
        "in_maint": True,
        "jobs": [
            {
                "job_id": "9101",
                "job_name": "perfopt-bench-lease-1n-init",
                "state": "PENDING",
                "nodes": 1,
                "reason": "(ReqNodeNotAvail, Reserved for maintenance)",
            }
        ],
        "squeue_calls": 0,
        "sbatch_calls": 0,
        "next_id": 9102,
    }

    def _runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if cmd[0] == "squeue":
            state["squeue_calls"] += 1
            lines = [
                f"{j['job_id']}|{j['state']}|{j['nodes']}|4:00:00|4:00:00|{j['job_name']}|{j['reason']}"
                for j in state["jobs"]
            ]
            return CommandOutput(0, stdout="\n".join(lines) + ("\n" if lines else ""))
        if cmd[0] == "scancel":
            jid = cmd[1]
            state["jobs"] = [j for j in state["jobs"] if j["job_id"] != jid]
            return CommandOutput(0, stdout="")
        if cmd[0] == "sbatch" or (cmd[0] in ("sh", "bash") and "sbatch" in " ".join(cmd)):
            state["sbatch_calls"] += 1
            jid = str(state["next_id"])
            state["next_id"] += 1
            state["jobs"].append(
                {
                    "job_id": jid,
                    "job_name": f"perfopt-bench-lease-1n-j{jid}",
                    "state": "PENDING",
                    "nodes": 1,
                    "reason": "(ReqNodeNotAvail, Reserved for maintenance)"
                    if state["in_maint"]
                    else "(Resources)",
                }
            )
            return CommandOutput(0, stdout=f"{jid};site-b\n")
        return CommandOutput(1, stderr=f"unexpected command: {cmd}")

    clock_now = [200_000.0]
    t0 = clock_now[0]
    sup1 = LeaseSupervisor(spec, entry, runner=_runner, clock=lambda: clock_now[0])

    (pdir / "job-h1.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-h1 wall=1800\necho h1\n", encoding="utf-8"
    )
    # Hit #1 -> 600s cooldown persisted to .site_maintenance.json.
    d1 = sup1.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t0)
    assert d1.action == "MAINTENANCE_BLOCKED"
    assert sup1._maintenance_blocked_until == pytest.approx(t0 + 600.0)
    maint_file = spool / SITE_MAINTENANCE_FILENAME
    assert maint_file.is_file()
    disk1 = json.loads(maint_file.read_text(encoding="utf-8"))
    assert disk1["streak"] == 1
    assert disk1["until_epoch"] == pytest.approx(t0 + 600.0)

    # Simulate hot restart at t0 + 45s with brand-new LeaseSupervisor!
    clock_now[0] = t0 + 45.0
    sup2 = LeaseSupervisor(spec, entry, runner=_runner, clock=lambda: clock_now[0])
    assert sup2._maintenance_blocked_until == pytest.approx(t0 + 600.0)
    assert sup2._maintenance_streak == 1

    # Inside inherited cooldown: 0 squeue / 0 sbatch calls, immediately returns MAINTENANCE_BLOCKED!
    (pdir / "job-during-restart.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-r1 wall=1800\necho r1\n", encoding="utf-8"
    )
    squeue_before = state["squeue_calls"]
    d_restarted = sup2.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=clock_now[0])
    assert d_restarted.action == "MAINTENANCE_BLOCKED"
    assert "maintenance cooldown active" in d_restarted.reason
    assert state["squeue_calls"] == squeue_before
    assert state["sbatch_calls"] == 0
    assert not (pdir / "job-during-restart.sh").exists()

    # Hit #2 after 600s expires: Slurm still reports maintenance -> backoff escalates to 1800s!
    t1 = t0 + 600.0
    clock_now[0] = t1
    state["jobs"].append(
        {
            "job_id": "9150",
            "job_name": "perfopt-bench-lease-1n-m2",
            "state": "PENDING",
            "nodes": 1,
            "reason": "(ReqNodeNotAvail, Reserved for maintenance)",
        }
    )
    (pdir / "job-h2.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-h2 wall=1800\necho h2\n", encoding="utf-8"
    )
    d2 = sup2.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t1)
    assert d2.action == "MAINTENANCE_BLOCKED"
    assert sup2._maintenance_blocked_until == pytest.approx(t1 + 1800.0)
    disk2 = json.loads(maint_file.read_text(encoding="utf-8"))
    assert disk2["streak"] == 2
    assert disk2["until_epoch"] == pytest.approx(t1 + 1800.0)

    # Hit #3 after 1800s expires: escalates to 3600s cap!
    t2 = t1 + 1800.0
    clock_now[0] = t2
    state["jobs"].append(
        {
            "job_id": "9151",
            "job_name": "perfopt-bench-lease-1n-m3",
            "state": "PENDING",
            "nodes": 1,
            "reason": "(ReqNodeNotAvail, Reserved for maintenance)",
        }
    )
    (pdir / "job-h3.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-h3 wall=1800\necho h3\n", encoding="utf-8"
    )
    d3 = sup2.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t2)
    assert d3.action == "MAINTENANCE_BLOCKED"
    assert sup2._maintenance_blocked_until == pytest.approx(t2 + 3600.0)
    disk3 = json.loads(maint_file.read_text(encoding="utf-8"))
    assert disk3["streak"] == 3
    assert disk3["until_epoch"] == pytest.approx(t2 + 3600.0)

    # Hit #4 after 3600s expires: stays capped at 3600s!
    t3 = t2 + 3600.0
    clock_now[0] = t3
    state["jobs"].append(
        {
            "job_id": "9152",
            "job_name": "perfopt-bench-lease-1n-m4",
            "state": "PENDING",
            "nodes": 1,
            "reason": "(ReqNodeNotAvail, Reserved for maintenance)",
        }
    )
    (pdir / "job-h4.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-h4 wall=1800\necho h4\n", encoding="utf-8"
    )
    d4 = sup2.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t3)
    assert d4.action == "MAINTENANCE_BLOCKED"
    assert sup2._maintenance_blocked_until == pytest.approx(t3 + 3600.0)
    disk4 = json.loads(maint_file.read_text(encoding="utf-8"))
    assert disk4["streak"] == 4
    assert disk4["until_epoch"] == pytest.approx(t3 + 3600.0)

    # After maintenance ends & TTL expires -> PROVISIONED clears streak=0 and deletes .site_maintenance.json!
    state["in_maint"] = False
    t4 = t3 + 3600.0
    clock_now[0] = t4
    (pdir / "job-recovered.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-ok wall=1800\necho ok\n", encoding="utf-8"
    )
    d_ok = sup2.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t4)
    assert d_ok.action == "PROVISIONED"
    assert sup2._maintenance_blocked_until == 0.0
    assert sup2._maintenance_streak == 0
    assert not maint_file.exists()


def test_spool_mount_eio_isolation_in_maintenance_reclaim_and_ensure_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disconnected SSHFS (EIO/ENOTCONN/ESTALE) returns SITE_UNREACHABLE instead of crashing."""
    spec = _sample_lease_spec(tmp_path, nodes=1, role="bench")
    spool = Path(spec.spool)
    spool.mkdir(parents=True, exist_ok=True)
    entry = spool / "session_entry.sh"
    entry.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")

    target_prefix = str(spool)
    active_errno = [errno.EIO]
    orig_stat = Path.stat

    def _flaky_stat(self: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        if str(self) == target_prefix or str(self).startswith(target_prefix + os.sep):
            raise OSError(active_errno[0], os.strerror(active_errno[0]))
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", _flaky_stat)

    # Maintenance state helpers must never crash on mount EIO.
    assert read_site_maintenance(spool) is None
    assert (
        write_site_maintenance(
            spool, site_id="cluster-a", reason="maint", until_epoch=200_000.0, streak=1
        )
        is None
    )
    assert clear_site_maintenance(spool) is False

    runner_calls: list[tuple[str, ...]] = []

    def _never_called_runner(argv: Sequence[str]) -> CommandOutput:
        runner_calls.append(tuple(str(a) for a in argv))
        return CommandOutput(0, stdout="")

    # reclaim_idle_leases degrades cleanly to [] without touching Slurm.
    assert reclaim_idle_leases(spec, spool, runner=_never_called_runner, now=100_000.0) == []

    # ensure_capacity_for_pending returns SITE_UNREACHABLE across EIO, ENOTCONN, ESTALE.
    for err_code in (errno.EIO, errno.ENOTCONN, errno.ESTALE):
        active_errno[0] = err_code
        decision = ensure_capacity_for_pending(
            spec,
            spool,
            runner=_never_called_runner,
            now=100_000.0,
        )
        assert decision.action == "SITE_UNREACHABLE"
        assert "spool mount unreachable" in decision.reason
        assert os.strerror(err_code) in decision.reason

    # LeaseSupervisor preserves maintenance cooldown state and never crashes on EIO.
    active_errno[0] = errno.EIO
    sup = LeaseSupervisor(spec, entry, runner=_never_called_runner, clock=lambda: 100_000.0)
    sup._maintenance_blocked_until = 100_600.0
    sup._maintenance_streak = 2
    sup_dec = sup.ensure_capacity_for_pending(now=100_010.0)
    assert sup_dec.action == "SITE_UNREACHABLE"
    assert "spool mount unreachable" in sup_dec.reason
    assert sup._maintenance_blocked_until == pytest.approx(100_600.0)
    assert sup._maintenance_streak == 2

    # Even outside cooldown, LeaseSupervisor.ensure_capacity_for_pending and inspect_lease_and_spool
    # degrade safely without raising OSError.
    sup._maintenance_blocked_until = 0.0
    sup_dec2 = sup.ensure_capacity_for_pending(now=100_020.0)
    assert sup_dec2.action == "SITE_UNREACHABLE"
    assert sup._maintenance_streak == 2

    inspected = sup.inspect_lease_and_spool(now=100_020.0, execute=False)
    assert inspected.action == "NOOP"
    assert "spool mount unreachable" in inspected.reason
    assert runner_calls == []


def test_broker_lease_backend_rc5_busy_backoff_retry_and_rc7_preserved(tmp_path: Path) -> None:
    """Broker rc=5 busy conflicts retry up to 3 times with injectable sleep_fn; rc=7 stays idempotent."""
    assert BROKER_BUSY_RC == 5
    assert DEFAULT_BROKER_BUSY_RETRY_DELAYS_S == (2.0, 4.0, 6.0)

    spec = LeaseSpec(
        cluster="slurm_broker",
        role="bench",
        spool=str(tmp_path / "spool"),
        nodes=1,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="02:00:00",
        container_image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
        helper_extra_args=("--cluster", "cluster-a"),
    )
    busy_out = CommandOutput(
        returncode=5,
        stderr="cluster-a is busy (another operation is running) - retry",
    )

    # 1. submit(): 2x rc=5 busy -> 3rd call succeeds with [2.0, 4.0] backoff sleeps.
    submit_sleeps: list[float] = []
    submit_attempts = [0]

    def _submit_runner(argv: Sequence[str]) -> CommandOutput:
        submit_attempts[0] += 1
        if submit_attempts[0] <= 2:
            return busy_out
        return CommandOutput(returncode=0, stdout='{"job_id": "1800101"}\n')

    backend = BrokerLeaseBackend(
        spec=spec,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=_submit_runner,
        sleep_fn=submit_sleeps.append,
    )
    sub = backend.submit(spec, "/shared/spool/session_entry.sh", attempt_id="att-busy-1")
    assert sub.job_id == "1800101"
    assert sub.recovered is False
    assert submit_attempts[0] == 3
    assert submit_sleeps == [2.0, 4.0]

    # 2. list_jobs(): 2x rc=5 busy -> 3rd call succeeds with [2.0, 4.0] backoff sleeps.
    list_sleeps: list[float] = []
    list_attempts = [0]

    def _list_runner(argv: Sequence[str]) -> CommandOutput:
        list_attempts[0] += 1
        if list_attempts[0] <= 2:
            return CommandOutput(returncode=5, stdout="cluster-a IS BUSY - RETRY")
        return CommandOutput(
            returncode=0,
            stdout=json.dumps([{"job_id": "1800101", "job_name": "lease-1", "state": "RUNNING"}]),
        )

    list_backend = BrokerLeaseBackend(
        spec=spec,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=_list_runner,
        sleep_fn=list_sleeps.append,
    )
    jobs = list_backend.list_jobs()
    assert len(jobs) == 1
    assert jobs[0]["job_id"] == "1800101"
    assert list_attempts[0] == 3
    assert list_sleeps == [2.0, 4.0]

    # 3. status(), cancel(), and submit_steps() also retry on rc=5 busy.
    misc_sleeps: list[float] = []
    misc_counts: dict[str, int] = {"status": 0, "cancel": 0, "submit-steps": 0}

    def _misc_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        for op in ("status", "cancel", "submit-steps"):
            if op in cmd:
                misc_counts[op] += 1
                if misc_counts[op] == 1:
                    return busy_out
                if op == "status":
                    return CommandOutput(returncode=0, stdout="JobState=RUNNING\n")
                if op == "cancel":
                    return CommandOutput(returncode=0, stdout="cancelled\n")
                return CommandOutput(returncode=0, stdout='{"job_id": "1800202"}\n')
        return CommandOutput(returncode=1, stderr="unexpected")

    misc_backend = BrokerLeaseBackend(
        spec=spec,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=_misc_runner,
        sleep_fn=misc_sleeps.append,
    )
    assert misc_backend.status("1800101") == "RUNNING"
    assert misc_backend.cancel("1800101").returncode == 0
    steps_res = misc_backend.submit_steps(
        spec,
        [
            BrokerStepSpec(
                container_name="srv",
                nodes=1,
                gpus_per_node=4,
                image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
                command=("bash", "-c", "echo srv"),
            ),
            BrokerStepSpec(
                container_name="bench",
                nodes=1,
                gpus_per_node=4,
                image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
                command=("bash", "-c", "echo bench"),
            ),
        ],
        attempt_id="att-steps-busy",
    )
    assert steps_res.job_id == "1800202"
    assert misc_counts == {"status": 2, "cancel": 2, "submit-steps": 2}
    assert misc_sleeps == [2.0, 2.0, 2.0]

    # 4. Exhaustion after 3 retries (4 total attempts) raises RuntimeError with [2.0, 4.0, 6.0].
    exhaust_sleeps: list[float] = []
    exhaust_calls = [0]

    def _always_busy(_argv: Sequence[str]) -> CommandOutput:
        exhaust_calls[0] += 1
        return busy_out

    exhaust_backend = BrokerLeaseBackend(
        spec=spec,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=_always_busy,
        sleep_fn=exhaust_sleeps.append,
    )
    with pytest.raises(RuntimeError, match="rc=5"):
        exhaust_backend.submit(spec, "/shared/spool/session_entry.sh", attempt_id="att-exhaust")
    assert exhaust_calls[0] == 4
    assert exhaust_sleeps == [2.0, 4.0, 6.0]

    # 5. Non-busy rc=5 (e.g. disconnected) does NOT retry.
    non_busy_sleeps: list[float] = []
    non_busy_calls = [0]

    def _disconnected(_argv: Sequence[str]) -> CommandOutput:
        non_busy_calls[0] += 1
        return CommandOutput(returncode=5, stderr="disconnected")

    non_busy_backend = BrokerLeaseBackend(
        spec=spec,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=_disconnected,
        sleep_fn=non_busy_sleeps.append,
    )
    assert non_busy_backend.status("1800101") == "UNKNOWN"
    assert non_busy_calls[0] == 1
    assert non_busy_sleeps == []

    # 6. rc=7 INDETERMINATE recovery remains untouched (and recovers even if list_jobs hits rc=5 busy).
    rc7_sleeps: list[float] = []
    rc7_state = {"submit_calls": 0, "list_calls": 0, "job_name": ""}

    def _rc7_with_busy_list(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if "submit" in cmd:
            rc7_state["submit_calls"] += 1
            rc7_state["job_name"] = cmd[cmd.index("--job-name") + 1]
            return CommandOutput(returncode=BROKER_INDETERMINATE_RC, stderr="slurm_timeout")
        if "list" in cmd:
            rc7_state["list_calls"] += 1
            if rc7_state["list_calls"] == 1:
                return busy_out
            return CommandOutput(
                returncode=0,
                stdout=json.dumps(
                    [{"job_id": "1800303", "job_name": rc7_state["job_name"], "state": "PENDING"}]
                ),
            )
        return CommandOutput(returncode=1, stderr="unexpected")

    rc7_backend = BrokerLeaseBackend(
        spec=spec,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=_rc7_with_busy_list,
        sleep_fn=rc7_sleeps.append,
    )
    recovered = rc7_backend.submit(spec, "/shared/spool/session_entry.sh", attempt_id="att-rc7-b5")
    assert recovered.job_id == "1800303"
    assert recovered.recovered is True
    assert rc7_state["submit_calls"] == 1
    assert rc7_state["list_calls"] == 2
    assert rc7_sleeps == [2.0]


def test_reclaim_stalled_idle_lease_with_matching_pending_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reclaim a 3N lease stuck at 0 running jobs >= 600s despite matching pending work."""
    from dataclasses import replace

    from agent_flow.workflows.perf_optimize_v2.execution import lease_bridge as lb_mod

    assert DEFAULT_STALLED_IDLE_WITH_PENDING_S == 600.0

    spool = tmp_path / "spool-stalled-3n"
    (spool / "pending").mkdir(parents=True)
    (spool / "pending" / "gang-3n.sh").write_text(
        "#!/bin/bash\n#spool: nodes=3 gpus=12 wall=1800\necho gang\n",
        encoding="utf-8",
    )

    spec = LeaseSpec(
        cluster="slurm_broker",
        role="bench",
        spool=str(spool),
        nodes=3,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="04:00:00",
        container_image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
        storage_mode="shared_fs",
        helper_extra_args=("--cluster", "site-alpha"),
        max_concurrent_leases=1,
    )

    with pytest.raises(ValueError, match="stalled_idle_with_pending_s"):
        LeaseSupervisor(spec, spool / "session_entry.sh", stalled_idle_with_pending_s=True)  # type: ignore[arg-type]

    def _refresh_3n_watchers(
        target_spool: Path,
        ts: float,
        *,
        job_id: str,
        busy_node0: bool = False,
    ) -> None:
        for idx in range(3):
            is_busy = busy_node0 and idx == 0
            _write_watcher(
                target_spool,
                watcher=f"node{idx}-{job_id}",
                slurm_job=job_id,
                alive_epoch=ts - 5.0,
                ends_at_epoch=ts + 10_000.0,
                devices=["0", "1", "2", "3"],
                free=[] if is_busy else ["0", "1", "2", "3"],
                running=(
                    [
                        {
                            "name": "active-work",
                            "devices": ["0", "1", "2", "3"],
                            "gpus": 4,
                            "wall_s": 1800,
                            "elapsed_s": 20,
                        }
                    ]
                    if is_busy
                    else []
                ),
            )
        (target_spool / "status.json").write_text(
            json.dumps(
                {
                    "watcher": f"node0-{job_id}",
                    "slurm_job": job_id,
                    "alive_epoch": ts - 5.0,
                    "devices": ["0", "1", "2", "3"],
                    "free": [] if busy_node0 else ["0", "1", "2", "3"],
                    "running": [{"name": "active-work"}] if busy_node0 else [],
                }
            ),
            encoding="utf-8",
        )

    # 1. 3N lease with matching 3N pending job: NOT reclaimed at 350s or 599s,
    #    RECLAIMED at 601s with exact reason, broker cancel, stop marker, and watcher cleanup.
    cancels: list[tuple[str, ...]] = []
    backend = BrokerLeaseBackend(
        spec=spec,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=lambda argv: (
            cancels.append(tuple(str(a) for a in argv)) or CommandOutput(0, stdout="ok\n")
        ),
    )
    sup = LeaseSupervisor(spec, spool / "session_entry.sh", backend=backend)

    t0 = 10_000.0
    _refresh_3n_watchers(spool, t0, job_id="710001")
    assert sup.reclaim_idle_leases(now=t0) == []
    assert sup._lease_idle_since == {}
    assert sup._lease_zero_running_since == {"710001": t0}

    _refresh_3n_watchers(spool, t0 + 350.0, job_id="710001")
    assert sup.reclaim_idle_leases(now=t0 + 350.0) == []
    assert cancels == []
    assert len(list((spool / "watchers").glob("*.json"))) == 3

    _refresh_3n_watchers(spool, t0 + 599.0, job_id="710001")
    assert sup.reclaim_idle_leases(now=t0 + 599.0) == []
    assert cancels == []

    _refresh_3n_watchers(spool, t0 + 601.0, job_id="710001")
    reclaimed = sup.reclaim_idle_leases(now=t0 + 601.0)
    assert len(reclaimed) == 1
    assert reclaimed[0].action == "RECLAIMED"
    assert reclaimed[0].job_id == "710001"
    assert reclaimed[0].nodes == 3
    assert reclaimed[0].reason == (
        "reclaimed stalled idle 3-node lease 710001 after 601s with 0 running jobs "
        "despite pending work"
    )
    assert cancels == [("/opt/bin/slurm-broker", "job", "cancel", "site-alpha", "710001")]
    assert (spool / "lease.stop.710001").is_file()
    assert list((spool / "watchers").glob("*.json")) == []
    assert not (spool / "status.json").exists()
    assert "710001" not in sup._lease_zero_running_since

    # 2. Any running watcher immediately clears _lease_zero_running_since and restarts the timer.
    cancels.clear()
    t1 = 20_000.0
    _refresh_3n_watchers(spool, t1, job_id="710002")
    assert sup.reclaim_idle_leases(now=t1) == []
    assert sup._lease_zero_running_since["710002"] == t1

    _refresh_3n_watchers(spool, t1 + 500.0, job_id="710002", busy_node0=True)
    assert sup.reclaim_idle_leases(now=t1 + 500.0) == []
    assert "710002" not in sup._lease_zero_running_since

    _refresh_3n_watchers(spool, t1 + 550.0, job_id="710002", busy_node0=False)
    assert sup.reclaim_idle_leases(now=t1 + 550.0) == []
    assert sup._lease_zero_running_since["710002"] == t1 + 550.0

    _refresh_3n_watchers(spool, t1 + 900.0, job_id="710002", busy_node0=False)
    assert sup.reclaim_idle_leases(now=t1 + 900.0) == []
    assert cancels == []

    # 3. stalled_idle_with_pending_s <= 0 disables stalled-with-pending reclaim.
    _refresh_3n_watchers(spool, t1 + 1300.0, job_id="710002", busy_node0=False)
    assert sup.reclaim_idle_leases(now=t1 + 1300.0, stalled_idle_with_pending_s=0.0) == []
    assert cancels == []

    # 4. Pre-cancel double check aborts stalled reclaim if a watcher starts running concurrently.
    orig_scan = lb_mod._scan_watcher_groups_for_reclaim
    scan_calls = [0]

    def _racy_scan(root: Path, **kw: Any) -> dict[str, dict[str, Any]]:
        scan_calls[0] += 1
        groups = orig_scan(root, **kw)
        if scan_calls[0] == 2 and "710002" in groups:
            groups["710002"] = {
                **groups["710002"],
                "is_completely_idle": False,
                "is_zero_running": False,
            }
        return groups

    monkeypatch.setattr(lb_mod, "_scan_watcher_groups_for_reclaim", _racy_scan)
    try:
        assert sup.reclaim_idle_leases(now=t1 + 1300.0) == []
    finally:
        monkeypatch.setattr(lb_mod, "_scan_watcher_groups_for_reclaim", orig_scan)
    assert cancels == []
    assert "710002" not in sup._lease_zero_running_since

    # 5. End-to-end via ensure_capacity_for_pending: reclaiming a stalled 3N lease frees the
    #    max_concurrent_leases=1 slot and immediately provisions a replacement 3N lease.
    spool_e2e = tmp_path / "spool-stalled-e2e"
    (spool_e2e / "pending").mkdir(parents=True)
    e2e_spec = replace(spec, spool=str(spool_e2e), max_concurrent_leases=1)
    active_jobs = [
        {
            "job_id": "710003",
            "job_name": "perfopt-bench-lease-3n",
            "state": "RUNNING",
            "nodes": 3,
            "time_limit": "04:00:00",
        }
    ]
    e2e_cancels: list[tuple[str, ...]] = []
    e2e_submits: list[tuple[str, ...]] = []

    def _e2e_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if "list" in cmd:
            return CommandOutput(0, stdout=json.dumps(active_jobs))
        if "cancel" in cmd:
            e2e_cancels.append(cmd)
            return CommandOutput(0, stdout="ok\n")
        if "submit" in cmd:
            e2e_submits.append(cmd)
            return CommandOutput(0, stdout=json.dumps({"job_id": "710099"}))
        return CommandOutput(1, stderr=f"unexpected: {cmd}")

    e2e_backend = BrokerLeaseBackend(
        spec=e2e_spec, broker_cli="/opt/bin/slurm-broker", command_runner=_e2e_runner
    )
    e2e_sup = LeaseSupervisor(e2e_spec, spool_e2e / "session_entry.sh", backend=e2e_backend)

    # Zero-running timer starts even while pending/ is initially empty, then persists when pending arrives.
    t2 = 30_000.0
    _refresh_3n_watchers(spool_e2e, t2, job_id="710003")
    assert (
        e2e_sup.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=6, now=t2).action == "NOOP"
    )
    assert e2e_sup._lease_zero_running_since == {"710003": t2}

    (spool_e2e / "pending" / "gang-3n.sh").write_text(
        "#!/bin/bash\n#spool: nodes=3 gpus=12 wall=1800\necho gang\n",
        encoding="utf-8",
    )
    _refresh_3n_watchers(spool_e2e, t2 + 350.0, job_id="710003")
    d350 = e2e_sup.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=6, now=t2 + 350.0)
    assert d350.action == "NOOP"
    assert e2e_cancels == []
    assert e2e_submits == []

    _refresh_3n_watchers(spool_e2e, t2 + 601.0, job_id="710003")
    d601 = e2e_sup.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=6, now=t2 + 601.0)
    assert d601.action == "PROVISIONED"
    assert d601.job_id == "710099"
    assert d601.nodes == 3
    assert len(d601.reclaimed) == 1
    assert d601.reclaimed[0]["action"] == "RECLAIMED"
    assert d601.reclaimed[0]["job_id"] == "710003"
    assert "reclaimed stalled idle 3-node lease 710003 after 601s" in d601.reclaimed[0]["reason"]
    assert len(e2e_cancels) == 1
    assert e2e_cancels[0][-1] == "710003"
    assert len(e2e_submits) == 1
    assert list((spool_e2e / "watchers").glob("*.json")) == []


def test_broker_missing_nodes_nodelist_parser_and_no_3n_lease_storm(
    tmp_path: Path,
) -> None:
    """Prevent 3N lease storms when broker list_jobs omits nodes/gpus/job_name fields."""
    from agent_flow.workflows.perf_optimize_v2.execution.lease_bridge import (
        _collect_pool_active_leases,
        _count_slurm_nodelist_nodes,
    )

    assert SUBMITTED_LEASES_FILENAME == ".submitted_leases.json"

    # 1. Slurm nodelist parser covers compressed ranges, lists, multi-dim brackets, and empties.
    assert _count_slurm_nodelist_nodes("rack01-T[11,13-14]") == 3
    assert _count_slurm_nodelist_nodes("host[01-04,07]") == 5
    assert _count_slurm_nodelist_nodes("host[01-04]") == 4
    assert _count_slurm_nodelist_nodes("nodeA,nodeB") == 2
    assert _count_slurm_nodelist_nodes("a,b,c") == 3
    assert _count_slurm_nodelist_nodes("node-T18") == 1
    assert _count_slurm_nodelist_nodes("rack[01-02]-T[11,13-14]") == 6
    assert _count_slurm_nodelist_nodes("rack01-T[11,13-14],rack02-T[01-02]") == 5
    assert _count_slurm_nodelist_nodes("") is None
    assert _count_slurm_nodelist_nodes("   ") is None
    assert _count_slurm_nodelist_nodes("None") is None
    assert _count_slurm_nodelist_nodes("(null)") is None
    assert _count_slurm_nodelist_nodes("N/A") is None
    assert _count_slurm_nodelist_nodes("rack01-T[14-11]") is None
    assert _count_slurm_nodelist_nodes("rack01-T[11") is None
    assert _count_slurm_nodelist_nodes(None) is None

    # 2. Simulate realistic broker JSON lacking nodes/gpus/job_name across PENDING -> RUNNING.
    spool = tmp_path / "spool-broker-3n-storm"
    (spool / "pending").mkdir(parents=True)
    (spool / "pending" / "gang-3n.sh").write_text(
        "#!/bin/bash\n#spool: nodes=3 gpus=12 wall=1800\necho gang\n",
        encoding="utf-8",
    )

    spec = LeaseSpec(
        cluster="slurm_broker",
        role="bench",
        spool=str(spool),
        nodes=3,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="04:00:00",
        container_image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
        storage_mode="shared_fs",
        helper_extra_args=("--cluster", "site-alpha"),
        max_concurrent_leases=4,
    )

    broker_jobs: list[dict[str, Any]] = []
    submits: list[tuple[str, ...]] = []

    def _broker_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if "list" in cmd:
            return CommandOutput(0, stdout=json.dumps(broker_jobs))
        if "submit" in cmd:
            submits.append(cmd)
            jid = f"82000{len(submits)}"
            broker_jobs.append(
                {
                    "job_id": jid,
                    "state": "PENDING",
                    "node_list": "",
                    "time_left": "",
                    "partition": "gpu-part",
                    "reason": "Priority",
                    "user": "acct",
                    "start_time": "N/A",
                    "end_time": "N/A",
                }
            )
            return CommandOutput(0, stdout=json.dumps({"job_id": jid}))
        return CommandOutput(1, stderr=f"unexpected: {cmd}")

    backend = BrokerLeaseBackend(
        spec=spec, broker_cli="/opt/bin/slurm-broker", command_runner=_broker_runner
    )
    sup = LeaseSupervisor(spec, spool / "session_entry.sh", backend=backend)

    # Tick 1: submits exactly one 3N lease (820001) and persists .submitted_leases.json.
    t0 = 10_000.0
    d1 = sup.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=12, now=t0)
    assert d1.action == "PROVISIONED"
    assert d1.job_id == "820001"
    assert d1.nodes == 3
    assert len(submits) == 1
    assert sup._submitted_leases["820001"]["nodes"] == 3
    assert sup._submitted_leases["820001"]["wall_s"] == 3600
    assert sup._submitted_leases["820001"]["submitted_at"] == t0
    persisted_path = spool / SUBMITTED_LEASES_FILENAME
    assert persisted_path.is_file()
    persisted = json.loads(persisted_path.read_text(encoding="utf-8"))
    assert persisted["820001"]["nodes"] == 3
    assert persisted["820001"]["wall_s"] == 3600

    # Tick 2 (60s later): job 820001 still PENDING with node_list="" and NO nodes field ->
    # recognized via submitted_leases as nodes=3 incoming -> ALREADY_PENDING, 0 duplicate submits!
    d2 = sup.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=12, now=t0 + 60.0)
    assert d2.action == "ALREADY_PENDING"
    assert d2.job_id == "820001"
    assert len(submits) == 1

    # Fresh LeaseSupervisor after process restart loads .submitted_leases.json -> still ALREADY_PENDING!
    sup_restarted = LeaseSupervisor(spec, spool / "session_entry.sh", backend=backend)
    assert sup_restarted._submitted_leases["820001"]["nodes"] == 3
    d2_restart = sup_restarted.ensure_capacity_for_pending(
        max_wall_s=14400, max_nodes=12, now=t0 + 90.0
    )
    assert d2_restart.action == "ALREADY_PENDING"
    assert d2_restart.job_id == "820001"
    assert len(submits) == 1

    # Tick 3 (120s later): job 820001 enters RUNNING with node_list="rack01-T[11,13-14]" (no watcher yet).
    broker_jobs[0].update(
        {
            "state": "RUNNING",
            "node_list": "rack01-T[11,13-14]",
            "time_left": "00:58:00",
            "reason": "None",
        }
    )
    d3 = sup.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=12, now=t0 + 120.0)
    assert d3.action == "ALREADY_PENDING"
    assert d3.job_id == "820001"
    assert len(submits) == 1

    # Cold restart WITHOUT .submitted_leases.json still infers nodes=3 from node_list!
    persisted_path.unlink()
    sup_cold = LeaseSupervisor(spec, spool / "session_entry.sh", backend=backend)
    assert sup_cold._submitted_leases == {}
    d3_cold = sup_cold.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=12, now=t0 + 150.0)
    assert d3_cold.action == "ALREADY_PENDING"
    assert d3_cold.job_id == "820001"
    assert len(submits) == 1

    # 3. Stale entries absent from active_jobs are automatically pruned from memory & disk.
    sup._submitted_leases["819999"] = {"nodes": 4, "wall_s": 7200, "submitted_at": t0 - 500.0}
    sup.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=12, now=t0 + 180.0)
    assert "819999" not in sup._submitted_leases
    assert "820001" in sup._submitted_leases
    pruned_disk = json.loads(persisted_path.read_text(encoding="utf-8"))
    assert "819999" not in pruned_disk
    assert "820001" in pruned_disk

    # 4. Priority order in _collect_pool_active_leases:
    #    explicit nodes > submitted_leases > node_list > job_name (-Nn-) > gpus/gpn > fallback 1.
    collected = _collect_pool_active_leases(
        [
            {
                "job_id": "901",
                "state": "RUNNING",
                "nodes": 5,
                "node_list": "rack01-T[11,13-14]",
                "job_name": "perfopt-bench-lease-2n-aaaa1111",
                "gpus": 4,
            },
            {
                "job_id": "902",
                "state": "PENDING",
                "node_list": "rack01-T[11,13-14]",
                "job_name": "perfopt-bench-lease-2n-bbbb2222",
                "gpus": 4,
            },
            {
                "job_id": "903",
                "state": "RUNNING",
                "node_list": "rack01-T[11,13-14]",
                "job_name": "perfopt-bench-lease-2n-cccc3333",
                "gpus": 4,
            },
            {
                "job_id": "904",
                "state": "PENDING",
                "node_list": "",
                "job_name": "perfopt-bench-lease-2n-dddd4444",
                "gpus": 4,
            },
            {
                "job_id": "905",
                "state": "PENDING",
                "node_list": "",
                "gpus": 12,
            },
            {
                "job_id": "906",
                "state": "PENDING",
                "node_list": "",
            },
        ],
        spec=spec,
        spool_local_dir=spool,
        spec_wall_s=14400,
        gpn=4,
        alive_job_ids=set(),
        stale_job_ids=set(),
        allocations=(),
        submitted_leases={"901": {"nodes": 4}, "902": {"nodes": 4}},
    )
    nodes_by_id = {item["job_id"]: item["nodes"] for item in collected}
    assert nodes_by_id == {
        "901": 5,  # explicit nodes
        "902": 4,  # submitted_leases
        "903": 3,  # node_list
        "904": 2,  # job_name -2n-
        "905": 3,  # gpus (12 / 4)
        "906": 1,  # fallback 1
    }


def test_ensure_capacity_hol_skips_oversized_job_to_provision_fitting_job(
    tmp_path: Path,
) -> None:
    """Oversized pending jobs must not HoL-block smaller jobs that fit remaining node budget."""
    now = 80_000.0

    def _make_setup(
        name: str,
        active_leases: list[dict[str, Any]],
    ) -> tuple[
        Path,
        LeaseSpec,
        BrokerLeaseBackend,
        list[dict[str, Any]],
        list[tuple[str, ...]],
    ]:
        spool = tmp_path / name
        (spool / "pending").mkdir(parents=True)
        spec = LeaseSpec(
            cluster="slurm_broker",
            role="bench",
            spool=str(spool),
            nodes=4,
            gpus_per_node=4,
            partition="gpu-part",
            account="perf-acct",
            wall_time="04:00:00",
            container_image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
            use_gres=False,
            storage_mode="shared_fs",
            multi_node_mode="gang",
            helper_extra_args=("--cluster", "site-alpha"),
            max_concurrent_leases=4,
        )
        broker_jobs: list[dict[str, Any]] = [dict(item) for item in active_leases]
        submitted: list[tuple[str, ...]] = []

        def _runner(argv: Sequence[str]) -> CommandOutput:
            cmd = tuple(str(a) for a in argv)
            if "list" in cmd:
                return CommandOutput(0, stdout=json.dumps(broker_jobs))
            if "submit" in cmd:
                submitted.append(cmd)
                jid = f"940{len(submitted)}"
                broker_jobs.append(
                    {
                        "job_id": jid,
                        "job_name": cmd[cmd.index("--job-name") + 1],
                        "state": "PENDING",
                        "nodes": int(cmd[cmd.index("--nodes") + 1]),
                        "time_limit": cmd[cmd.index("--time-limit") + 1],
                    }
                )
                return CommandOutput(0, stdout=json.dumps({"job_id": jid}))
            return CommandOutput(1, stderr=f"unexpected: {cmd}")

        backend = BrokerLeaseBackend(
            spec=spec, broker_cli="/opt/bin/slurm-broker", command_runner=_runner
        )
        return spool, spec, backend, broker_jobs, submitted

    # 1. max_nodes=8, 6 active nodes (4N + 2N busy, low remaining time -> remaining budget = 2).
    #    pending/ has 4N (long wall=9600s) + 2N short verify (wall=2400s).
    #    Must skip 4N and provision nodes=2, wall=01:10:00 with hol_fit(budget=2).
    spool_fit, spec_fit, backend_fit, _jobs_fit, sub_fit = _make_setup(
        "spool-hol-fit",
        [
            {
                "job_id": "9301",
                "job_name": "perfopt-bench-lease-4n-aaaa1111",
                "state": "RUNNING",
                "nodes": 4,
                "time_limit": "04:00:00",
            },
            {
                "job_id": "9302",
                "job_name": "perfopt-bench-lease-2n-bbbb2222",
                "state": "RUNNING",
                "nodes": 2,
                "time_limit": "04:00:00",
            },
        ],
    )
    for idx in range(4):
        _write_watcher(
            spool_fit,
            watcher=f"node-a{idx}-9301",
            slurm_job="9301",
            alive_epoch=now - 5.0,
            ends_at_epoch=now + 1200.0,
            free=[],
            running=[{"job_id": "busy-4n", "remaining_s": 1000}],
        )
    for idx in range(2):
        _write_watcher(
            spool_fit,
            watcher=f"node-b{idx}-9302",
            slurm_job="9302",
            alive_epoch=now - 5.0,
            ends_at_epoch=now + 1200.0,
            free=[],
            running=[{"job_id": "busy-2n", "remaining_s": 1000}],
        )
    (spool_fit / "pending" / "job-4n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=4 wall=9600\necho bench-4n\n",
        encoding="utf-8",
    )
    (spool_fit / "pending" / "job-2n-verify.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=2 wall=2400\necho verify-2n\n",
        encoding="utf-8",
    )

    d_fit = ensure_capacity_for_pending(
        spec_fit,
        spool_fit,
        broker_backend=backend_fit,
        max_wall_s=14400,
        max_nodes=8,
        now=now,
    )
    assert d_fit.action == "PROVISIONED"
    assert d_fit.nodes == 2
    assert d_fit.wall_time == "01:10:00"
    assert "hol_fit(budget=2)" in d_fit.reason
    assert len(sub_fit) == 1
    assert sub_fit[0][sub_fit[0].index("--nodes") + 1] == "2"
    assert sub_fit[0][sub_fit[0].index("--time-limit") + 1] == "01:10:00"

    # Follow-up tick with 8/8 nodes now active (remaining_budget=0) must hold without extra submits.
    d_full = ensure_capacity_for_pending(
        spec_fit,
        spool_fit,
        broker_backend=backend_fit,
        max_wall_s=14400,
        max_nodes=8,
        now=now + 10.0,
    )
    assert d_full.action == "ALREADY_PENDING"
    assert "node budget cap reached" in d_full.reason
    assert "max_nodes=8" in d_full.reason
    assert len(sub_fit) == 1

    # 1b. Two busy 3N leases with long remaining time (6/8 active): 4N is in uncovered_overflow_jobs
    #     while 2N verify only appears in unmatched_blocked under Criterion B -> still provisions 2N.
    spool_b, spec_b, backend_b, _jobs_b, sub_b = _make_setup(
        "spool-hol-fit-criterion-b",
        [
            {
                "job_id": "9311",
                "job_name": "perfopt-bench-lease-3n-cccc1111",
                "state": "RUNNING",
                "nodes": 3,
                "time_limit": "04:00:00",
            },
            {
                "job_id": "9312",
                "job_name": "perfopt-bench-lease-3n-dddd2222",
                "state": "RUNNING",
                "nodes": 3,
                "time_limit": "04:00:00",
            },
        ],
    )
    for jid, prefix in (("9311", "c"), ("9312", "d")):
        for idx in range(3):
            _write_watcher(
                spool_b,
                watcher=f"node-{prefix}{idx}-{jid}",
                slurm_job=jid,
                alive_epoch=now - 5.0,
                ends_at_epoch=now + 12000.0,
                free=[],
                running=[{"job_id": f"busy-{jid}", "remaining_s": 1200}],
            )
    (spool_b / "pending" / "job-4n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=4 wall=9600\necho bench-4n\n",
        encoding="utf-8",
    )
    (spool_b / "pending" / "job-2n-verify.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=2 wall=2400\necho verify-2n\n",
        encoding="utf-8",
    )

    d_fit_b = ensure_capacity_for_pending(
        spec_b,
        spool_b,
        broker_backend=backend_b,
        max_wall_s=14400,
        max_nodes=8,
        now=now,
    )
    assert d_fit_b.action == "PROVISIONED"
    assert d_fit_b.nodes == 2
    assert d_fit_b.wall_time == "01:10:00"
    assert "hol_fit(budget=2)" in d_fit_b.reason
    assert len(sub_b) == 1
    assert sub_b[0][sub_b[0].index("--nodes") + 1] == "2"
    assert sub_b[0][sub_b[0].index("--time-limit") + 1] == "01:10:00"

    # 2. Control: max_nodes=8, 6 active nodes, pending/ has ONLY 4N and 3N (both > 2) ->
    #    strictly returns ALREADY_PENDING (node budget cap reached) with zero submits.
    spool_cap, spec_cap, backend_cap, _jobs_cap, sub_cap = _make_setup(
        "spool-hol-cap",
        [
            {
                "job_id": "9321",
                "job_name": "perfopt-bench-lease-4n-eeee1111",
                "state": "RUNNING",
                "nodes": 4,
                "time_limit": "04:00:00",
            },
            {
                "job_id": "9322",
                "job_name": "perfopt-bench-lease-2n-ffff2222",
                "state": "RUNNING",
                "nodes": 2,
                "time_limit": "04:00:00",
            },
        ],
    )
    for idx in range(4):
        _write_watcher(
            spool_cap,
            watcher=f"node-e{idx}-9321",
            slurm_job="9321",
            alive_epoch=now - 5.0,
            ends_at_epoch=now + 1200.0,
            free=[],
            running=[{"job_id": "busy-4n", "remaining_s": 1000}],
        )
    for idx in range(2):
        _write_watcher(
            spool_cap,
            watcher=f"node-f{idx}-9322",
            slurm_job="9322",
            alive_epoch=now - 5.0,
            ends_at_epoch=now + 1200.0,
            free=[],
            running=[{"job_id": "busy-2n", "remaining_s": 1000}],
        )
    (spool_cap / "pending" / "job-4n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=4 wall=9600\necho bench-4n\n",
        encoding="utf-8",
    )
    (spool_cap / "pending" / "job-3n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=3 wall=2400\necho verify-3n\n",
        encoding="utf-8",
    )

    d_cap = ensure_capacity_for_pending(
        spec_cap,
        spool_cap,
        broker_backend=backend_cap,
        max_wall_s=14400,
        max_nodes=8,
        now=now,
    )
    assert d_cap.action == "ALREADY_PENDING"
    assert "node budget cap reached" in d_cap.reason
    assert "max_nodes=8" in d_cap.reason
    assert "hol_fit" not in d_cap.reason
    assert len(sub_cap) == 0

    # 3. Anti-duplicate control: 4N RUNNING + 2N PENDING (6/8 active, remaining_budget=2) with
    #    pending 4N + 2N verify -> 2N is already covered by the PENDING lease, so must NOT submit
    #    a duplicate 2N lease.
    spool_dup, spec_dup, backend_dup, _jobs_dup, sub_dup = _make_setup(
        "spool-hol-no-dup",
        [
            {
                "job_id": "9331",
                "job_name": "perfopt-bench-lease-4n-1111aaaa",
                "state": "RUNNING",
                "nodes": 4,
                "time_limit": "04:00:00",
            },
            {
                "job_id": "9332",
                "job_name": "perfopt-bench-lease-2n-2222bbbb",
                "state": "PENDING",
                "nodes": 2,
                "time_limit": "01:10:00",
            },
        ],
    )
    for idx in range(4):
        _write_watcher(
            spool_dup,
            watcher=f"node-g{idx}-9331",
            slurm_job="9331",
            alive_epoch=now - 5.0,
            ends_at_epoch=now + 1200.0,
            free=[],
            running=[{"job_id": "busy-4n", "remaining_s": 1000}],
        )
    (spool_dup / "pending" / "job-4n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=4 wall=9600\necho bench-4n\n",
        encoding="utf-8",
    )
    (spool_dup / "pending" / "job-2n-verify.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=2 wall=2400\necho verify-2n\n",
        encoding="utf-8",
    )

    d_dup = ensure_capacity_for_pending(
        spec_dup,
        spool_dup,
        broker_backend=backend_dup,
        max_wall_s=14400,
        max_nodes=8,
        now=now,
    )
    assert d_dup.action == "ALREADY_PENDING"
    assert "node budget cap reached" in d_dup.reason
    assert "max_nodes=8" in d_dup.reason
    assert "hol_fit" not in d_dup.reason
    assert len(sub_dup) == 0


def test_pending_queue_failover_cancels_starved_leases_and_fails_over_pending(
    tmp_path: Path,
) -> None:
    """Starved PENDING (Priority/Resources) leases with a healthy peer trigger safe QUEUE_FAILOVER."""
    from dataclasses import replace

    from agent_flow.workflows.perf_optimize_v2.execution.spool_adapter import poll_spool_job

    assert DEFAULT_PENDING_QUEUE_FAILOVER_S == pytest.approx(2700.0)
    assert PENDING_QUEUE_FAILOVER_REASON == "pending_queue_failover"

    spool = tmp_path / "spool-queue-failover"
    pdir = spool / "pending"
    pdir.mkdir(parents=True)
    entry = spool / "session_entry.sh"
    entry.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")

    spec = LeaseSpec(
        cluster="site-a",
        role="bench",
        spool=str(spool),
        nodes=1,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="04:00:00",
        container_image="/raid/images/trtllm.sqsh",
        storage_mode="shared_fs",
        max_concurrent_leases=4,
    )

    with pytest.raises(ValueError, match="pending_queue_failover_s"):
        LeaseSupervisor(spec, entry, pending_queue_failover_s=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pending_queue_failover_s"):
        LeaseSupervisor(spec, entry, pending_queue_failover_s=float("nan"))

    t0 = 100_000.0
    (spool / SUBMITTED_LEASES_FILENAME).write_text(
        json.dumps(
            {
                "8101": {"nodes": 1, "wall_s": 14400, "submitted_at": t0},
                "8102": {"nodes": 2, "wall_s": 14400, "submitted_at": t0 + 100.0},
            }
        ),
        encoding="utf-8",
    )
    (pdir / "job-a.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-qf-a wall=1800\necho a\n",
        encoding="utf-8",
    )
    (pdir / "job-b.sh").write_text(
        "#!/bin/bash\n#spool: gpus=8 nodes=2 token=tok-qf-b wall=1800\necho b\n",
        encoding="utf-8",
    )

    state: dict[str, Any] = {
        "jobs": [
            {
                "job_id": "8101",
                "job_name": "perfopt-bench-lease-1n-p001",
                "state": "PENDING",
                "nodes": 1,
                "reason": "(Priority)",
            },
            {
                "job_id": "8102",
                "job_name": "perfopt-bench-lease-2n-p002",
                "state": "PENDING",
                "nodes": 2,
                "reason": "(Priority)",
            },
        ],
        "cancelled": [],
        "submits": [],
    }

    def _runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if cmd[0] == "squeue":
            lines = [
                f"{j['job_id']}|{j['state']}|{j['nodes']}|4:00:00|4:00:00|{j['job_name']}|{j['reason']}"
                for j in state["jobs"]
            ]
            return CommandOutput(0, stdout="\n".join(lines) + ("\n" if lines else ""))
        if cmd[0] == "scancel":
            jid = cmd[1]
            state["cancelled"].append(jid)
            state["jobs"] = [j for j in state["jobs"] if j["job_id"] != jid]
            return CommandOutput(0, stdout="")
        if cmd[0] == "sbatch" or (cmd[0] in ("sh", "bash") and "sbatch" in " ".join(cmd)):
            state["submits"].append(cmd)
            return CommandOutput(0, stdout="8999;site-a\n")
        return CommandOutput(1, stderr=f"unexpected command: {cmd}")

    sup = LeaseSupervisor(spec, entry, runner=_runner)
    sup.save_state(
        replace(
            LeaseState.from_spec(spec, job_id="8101", status="PENDING", attempt_id="att-qf-1"),
            successor_job_id="8102",
        )
    )

    # 1. Below threshold (1200s < 2700s): returns ALREADY_PENDING, zero cancels!
    d_early = sup.ensure_capacity_for_pending(
        max_wall_s=14400,
        max_nodes=8,
        now=t0 + 1200.0,
        has_healthy_peer_site=True,
    )
    assert d_early.action == "ALREADY_PENDING"
    assert state["cancelled"] == []
    assert state["submits"] == []
    assert (pdir / "job-a.sh").is_file()
    assert (pdir / "job-b.sh").is_file()

    # 2. Explicitly disabled (pending_queue_failover_s <= 0): never cancels even past 4000s.
    d_disabled = sup.ensure_capacity_for_pending(
        max_wall_s=14400,
        max_nodes=8,
        now=t0 + 4000.0,
        pending_queue_failover_s=0.0,
        has_healthy_peer_site=True,
    )
    assert d_disabled.action == "ALREADY_PENDING"
    assert state["cancelled"] == []

    # 3. Past threshold (both >= 2700s) with healthy peer & running == 0 -> QUEUE_FAILOVER!
    d_failover = sup.ensure_capacity_for_pending(
        max_wall_s=14400,
        max_nodes=8,
        now=t0 + 2800.0,
        has_healthy_peer_site=True,
    )
    assert d_failover.action == "QUEUE_FAILOVER"
    assert d_failover.job_id == "8101,8102"
    assert d_failover.nodes == 3
    assert "pending lease(s) starved >=2700s with healthy peer site available" in d_failover.reason
    assert "cancelled ['8101', '8102'] and failed over pending jobs" in d_failover.reason
    assert state["cancelled"] == ["8101", "8102"]
    assert state["submits"] == []
    assert not (spool / SITE_MAINTENANCE_FILENAME).exists()
    assert sup._maintenance_blocked_until == 0.0

    for jid, tok in (("job-a", "tok-qf-a"), ("job-b", "tok-qf-b")):
        assert not (pdir / f"{jid}.sh").exists()
        assert (spool / "done" / f"{jid}.rc").read_text(encoding="utf-8").strip() == "75"
        rec = json.loads((spool / "done" / f"{jid}.json").read_text(encoding="utf-8"))
        assert rec["name"] == jid
        assert rec["rc"] == 75
        assert rec["reason"] == "pending_queue_failover"
        assert rec["token"] == tok
        polled = poll_spool_job(spool, jid, token=tok)
        assert polled.done is True
        assert polled.rc == 75
        assert polled.reason == "pending_queue_failover"

    persisted = LeaseState.load(sup.state_path)
    assert persisted.job_id == ""
    assert persisted.successor_job_id == ""
    assert persisted.status == "RELEASED"
    assert persisted.last_decision == "QUEUE_FAILOVER"
    assert "8101" in persisted.previous_job_ids
    assert "8102" in persisted.previous_job_ids

    # 4. Pre-restart legacy PENDING lease (missing from .submitted_leases.json): tracked via
    #    _pending_first_seen and cleaned up automatically once no longer PENDING.
    spool_legacy = tmp_path / "spool-legacy-pending"
    (spool_legacy / "pending").mkdir(parents=True)
    (spool_legacy / "pending" / "legacy-job.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-leg wall=1800\necho legacy\n",
        encoding="utf-8",
    )
    entry_leg = spool_legacy / "session_entry.sh"
    entry_leg.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    spec_leg = replace(spec, spool=str(spool_legacy))
    leg_state: dict[str, Any] = {
        "jobs": [
            {
                "job_id": "8201",
                "job_name": "perfopt-bench-lease-1n-old1",
                "state": "PENDING",
                "nodes": 1,
                "reason": "(Resources)",
            },
            {
                "job_id": "8202",
                "job_name": "perfopt-bench-lease-1n-old2",
                "state": "PENDING",
                "nodes": 1,
                "reason": "(Priority)",
            },
        ],
        "cancelled": [],
    }

    def _leg_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if cmd[0] == "squeue":
            lines = [
                f"{j['job_id']}|{j['state']}|{j['nodes']}|4:00:00|4:00:00|{j['job_name']}|{j['reason']}"
                for j in leg_state["jobs"]
            ]
            return CommandOutput(0, stdout="\n".join(lines) + ("\n" if lines else ""))
        if cmd[0] == "scancel":
            jid = cmd[1]
            leg_state["cancelled"].append(jid)
            leg_state["jobs"] = [j for j in leg_state["jobs"] if j["job_id"] != jid]
            return CommandOutput(0, stdout="")
        return CommandOutput(1, stderr=f"unexpected command: {cmd}")

    sup_leg = LeaseSupervisor(spec_leg, entry_leg, runner=_leg_runner)
    t1 = 200_000.0
    d_l1 = sup_leg.ensure_capacity_for_pending(
        max_wall_s=14400, max_nodes=8, now=t1, has_healthy_peer_site=True
    )
    assert d_l1.action == "ALREADY_PENDING"
    assert sup_leg._pending_first_seen == {"8201": t1, "8202": t1}

    # Lease 8202 leaves PENDING (cancelled externally) -> auto-pruned from _pending_first_seen.
    leg_state["jobs"] = [j for j in leg_state["jobs"] if j["job_id"] != "8202"]
    d_l2 = sup_leg.ensure_capacity_for_pending(
        max_wall_s=14400, max_nodes=8, now=t1 + 1200.0, has_healthy_peer_site=True
    )
    assert d_l2.action == "ALREADY_PENDING"
    assert sup_leg._pending_first_seen == {"8201": t1}
    assert leg_state["cancelled"] == []

    # At t1 + 2700s -> 8201 crosses threshold and triggers QUEUE_FAILOVER!
    d_l3 = sup_leg.ensure_capacity_for_pending(
        max_wall_s=14400, max_nodes=8, now=t1 + 2700.0, has_healthy_peer_site=True
    )
    assert d_l3.action == "QUEUE_FAILOVER"
    assert d_l3.job_id == "8201"
    assert leg_state["cancelled"] == ["8201"]
    assert sup_leg._pending_first_seen == {}
    assert not (spool_legacy / "pending" / "legacy-job.sh").exists()
    rec_leg = json.loads((spool_legacy / "done" / "legacy-job.json").read_text(encoding="utf-8"))
    assert rec_leg["rc"] == 75
    assert rec_leg["reason"] == "pending_queue_failover"
    assert rec_leg["token"] == "tok-leg"


def test_pending_queue_failover_safety_controls_no_peer_running_lease_and_partial_pending(
    tmp_path: Path,
) -> None:
    """Enforce queue failover safety gates: peer required, running leases untouched, partial pending preserved."""
    t0 = 300_000.0

    def _make_case(
        name: str,
        jobs: list[dict[str, Any]],
        submitted: dict[str, dict[str, Any]],
    ) -> tuple[Path, LeaseSupervisor, dict[str, Any]]:
        spool = tmp_path / name
        (spool / "pending").mkdir(parents=True)
        (spool / "pending" / "bench-1.sh").write_text(
            "#!/bin/bash\n#spool: gpus=4 token=tok-safe wall=1800\necho bench\n",
            encoding="utf-8",
        )
        entry = spool / "session_entry.sh"
        entry.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
        if submitted:
            (spool / SUBMITTED_LEASES_FILENAME).write_text(
                json.dumps(submitted),
                encoding="utf-8",
            )
        spec = LeaseSpec(
            cluster="site-a",
            role="bench",
            spool=str(spool),
            nodes=1,
            gpus_per_node=4,
            partition="gpu-part",
            account="perf-acct",
            wall_time="04:00:00",
            container_image="/raid/images/trtllm.sqsh",
            storage_mode="shared_fs",
            max_concurrent_leases=4,
        )
        st: dict[str, Any] = {"jobs": list(jobs), "cancelled": [], "submits": []}

        def _runner(argv: Sequence[str]) -> CommandOutput:
            cmd = tuple(str(a) for a in argv)
            if cmd[0] == "squeue":
                lines = [
                    f"{j['job_id']}|{j['state']}|{j['nodes']}|4:00:00|4:00:00|{j['job_name']}|{j['reason']}"
                    for j in st["jobs"]
                ]
                return CommandOutput(0, stdout="\n".join(lines) + ("\n" if lines else ""))
            if cmd[0] == "scancel":
                jid = cmd[1]
                st["cancelled"].append(jid)
                st["jobs"] = [j for j in st["jobs"] if j["job_id"] != jid]
                return CommandOutput(0, stdout="")
            if cmd[0] == "sbatch" or (cmd[0] in ("sh", "bash") and "sbatch" in " ".join(cmd)):
                st["submits"].append(cmd)
                return CommandOutput(0, stdout="9999;site-a\n")
            return CommandOutput(1, stderr=f"unexpected command: {cmd}")

        return spool, LeaseSupervisor(spec, entry, runner=_runner), st

    # Safety Control A: has_healthy_peer_site=False -> NEVER cancel even after 4000s!
    spool_a, sup_a, st_a = _make_case(
        "case-no-peer",
        jobs=[
            {
                "job_id": "9001",
                "job_name": "perfopt-bench-lease-1n-np1",
                "state": "PENDING",
                "nodes": 1,
                "reason": "(Priority)",
            }
        ],
        submitted={"9001": {"nodes": 1, "wall_s": 14400, "submitted_at": t0}},
    )
    d_a = sup_a.ensure_capacity_for_pending(
        max_wall_s=14400,
        max_nodes=8,
        now=t0 + 4000.0,
        has_healthy_peer_site=False,
    )
    assert d_a.action == "ALREADY_PENDING"
    assert st_a["cancelled"] == []
    assert (spool_a / "pending" / "bench-1.sh").is_file()
    assert not (spool_a / "done" / "bench-1.rc").exists()

    # Safety Control B: 1 RUNNING lease + 1 PENDING lease waiting 4000s -> NEVER cancel either!
    spool_b, sup_b, st_b = _make_case(
        "case-running-present",
        jobs=[
            {
                "job_id": "9100",
                "job_name": "perfopt-bench-lease-1n-run1",
                "state": "RUNNING",
                "nodes": 1,
                "reason": "node01",
            },
            {
                "job_id": "9101",
                "job_name": "perfopt-bench-lease-1n-pd1",
                "state": "PENDING",
                "nodes": 1,
                "reason": "(Priority)",
            },
        ],
        submitted={"9101": {"nodes": 1, "wall_s": 14400, "submitted_at": t0}},
    )
    _write_watcher(
        spool_b,
        watcher="n0-9100",
        slurm_job="9100",
        alive_epoch=t0 + 3995.0,
        ends_at_epoch=t0 + 5200.0,
        devices=["0", "1", "2", "3"],
        free=[],
        running=[{"id": "active-job", "devices": ["0", "1", "2", "3"], "wall_s": 1200}],
    )
    d_b = sup_b.ensure_capacity_for_pending(
        max_wall_s=14400,
        max_nodes=8,
        now=t0 + 4000.0,
        has_healthy_peer_site=True,
    )
    assert d_b.action == "ALREADY_PENDING"
    assert st_b["cancelled"] == []
    assert (spool_b / "pending" / "bench-1.sh").is_file()
    assert not (spool_b / "done" / "bench-1.rc").exists()

    # Safety Control C: 1 starved PENDING (4000s) + 1 fresh PENDING (500s) -> cancel ONLY starved
    # lease and preserve pending/*.sh for the remaining fresh PENDING lease.
    spool_c, sup_c, st_c = _make_case(
        "case-partial-starved",
        jobs=[
            {
                "job_id": "9201",
                "job_name": "perfopt-bench-lease-1n-old",
                "state": "PENDING",
                "nodes": 1,
                "reason": "(Priority)",
            },
            {
                "job_id": "9202",
                "job_name": "perfopt-bench-lease-1n-new",
                "state": "PENDING",
                "nodes": 1,
                "reason": "(Resources)",
            },
        ],
        submitted={
            "9201": {"nodes": 1, "wall_s": 14400, "submitted_at": t0},
            "9202": {"nodes": 1, "wall_s": 14400, "submitted_at": t0 + 3500.0},
        },
    )
    d_c = sup_c.ensure_capacity_for_pending(
        max_wall_s=14400,
        max_nodes=8,
        now=t0 + 4000.0,
        has_healthy_peer_site=True,
    )
    assert d_c.action == "QUEUE_FAILOVER"
    assert d_c.job_id == "9201"
    assert st_c["cancelled"] == ["9201"]
    assert "preserved pending jobs for 1 remaining pending lease(s)" in d_c.reason
    assert (spool_c / "pending" / "bench-1.sh").is_file()
    assert not (spool_c / "done" / "bench-1.rc").exists()

    # Safety Control D: maintenance-blocked PENDING lease takes precedence over QUEUE_FAILOVER.
    _spool_d, sup_d, st_d = _make_case(
        "case-maint-precedence",
        jobs=[
            {
                "job_id": "9301",
                "job_name": "perfopt-bench-lease-1n-m1",
                "state": "PENDING",
                "nodes": 1,
                "reason": "(ReqNodeNotAvail, Reserved for maintenance)",
            }
        ],
        submitted={"9301": {"nodes": 1, "wall_s": 14400, "submitted_at": t0}},
    )
    d_d = sup_d.ensure_capacity_for_pending(
        max_wall_s=14400,
        max_nodes=8,
        now=t0 + 4000.0,
        has_healthy_peer_site=True,
    )
    assert d_d.action == "MAINTENANCE_BLOCKED"
    assert st_d["cancelled"] == ["9301"]

    # Safety Control E: running/*.sh exists -> only triggers once oldest pending script age >= threshold.
    spool_e, sup_e, st_e = _make_case(
        "case-running-file-age",
        jobs=[
            {
                "job_id": "9401",
                "job_name": "perfopt-bench-lease-1n-r1",
                "state": "PENDING",
                "nodes": 1,
                "reason": "(Priority)",
            }
        ],
        submitted={"9401": {"nodes": 1, "wall_s": 14400, "submitted_at": t0}},
    )
    (spool_e / "running").mkdir(parents=True)
    (spool_e / "running" / "in-flight.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    pending_script_e = spool_e / "pending" / "bench-1.sh"
    os.utime(pending_script_e, (t0 + 3500.0, t0 + 3500.0))
    d_e_hold = sup_e.ensure_capacity_for_pending(
        max_wall_s=14400,
        max_nodes=8,
        now=t0 + 4000.0,
        has_healthy_peer_site=True,
    )
    assert d_e_hold.action == "ALREADY_PENDING"
    assert st_e["cancelled"] == []

    os.utime(pending_script_e, (t0, t0))
    d_e_go = sup_e.ensure_capacity_for_pending(
        max_wall_s=14400,
        max_nodes=8,
        now=t0 + 4000.0,
        has_healthy_peer_site=True,
    )
    assert d_e_go.action == "QUEUE_FAILOVER"
    assert st_e["cancelled"] == ["9401"]
    assert not pending_script_e.exists()
    assert (spool_e / "done" / "bench-1.rc").read_text(encoding="utf-8").strip() == "75"


def test_exact_size_multinode_gang_provisioning_reclaim_and_hol_budget(tmp_path: Path) -> None:
    """Multi-node Gang jobs require exact-size leases; mismatched idle leases reclaim at 300s."""
    t0 = 120_000.0

    def _make_broker_case(
        case_name: str,
        *,
        initial_jobs: list[dict[str, Any]],
        segment: int | None = None,
    ) -> tuple[
        Path,
        LeaseSpec,
        LeaseSupervisor,
        list[dict[str, Any]],
        list[tuple[str, ...]],
        list[tuple[str, ...]],
    ]:
        spool = tmp_path / case_name
        (spool / "pending").mkdir(parents=True)
        spec = LeaseSpec(
            cluster="slurm_broker",
            role="bench",
            spool=str(spool),
            nodes=4,
            gpus_per_node=4,
            partition="gpu-part",
            account="perf-acct",
            wall_time="04:00:00",
            container_image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
            use_gres=False,
            storage_mode="shared_fs",
            multi_node_mode="gang",
            segment=segment,
            helper_extra_args=("--cluster", "site-alpha"),
            max_concurrent_leases=4,
        )
        jobs: list[dict[str, Any]] = [dict(j) for j in initial_jobs]
        submits: list[tuple[str, ...]] = []
        cancels: list[tuple[str, ...]] = []

        def _runner(argv: Sequence[str]) -> CommandOutput:
            cmd = tuple(str(a) for a in argv)
            if "list" in cmd:
                return CommandOutput(0, stdout=json.dumps(jobs))
            if "submit" in cmd:
                submits.append(cmd)
                jid = f"960{len(submits)}"
                jobs.append(
                    {
                        "job_id": jid,
                        "job_name": cmd[cmd.index("--job-name") + 1],
                        "state": "PENDING",
                        "nodes": int(cmd[cmd.index("--nodes") + 1]),
                        "time_limit": cmd[cmd.index("--time-limit") + 1],
                    }
                )
                return CommandOutput(0, stdout=json.dumps({"job_id": jid}))
            if "cancel" in cmd:
                cancels.append(cmd)
                target_jid = cmd[-1]
                jobs[:] = [j for j in jobs if str(j.get("job_id")) != target_jid]
                return CommandOutput(0, stdout="ok\n")
            return CommandOutput(1, stderr=f"unexpected: {cmd}")

        backend = BrokerLeaseBackend(
            spec=spec, broker_cli="/opt/bin/slurm-broker", command_runner=_runner
        )
        sup = LeaseSupervisor(spec, spool / "session_entry.sh", backend=backend)
        return spool, spec, sup, jobs, submits, cancels

    # 1. Idle 4N lease online + pending/ has ONLY 1x 3N Gang (max_nodes=8):
    #    4N does NOT cover 3N -> immediately provisions exact 3N (--nodes 3 --segment 3, 4+3=7<=8),
    #    starts idle timer on 4N lease, and auto-reclaims the idle 4N lease at 300s!
    spool_1, _spec_1, sup_1, _jobs_1, sub_1, can_1 = _make_broker_case(
        "exact-4n-idle-3n-gang",
        initial_jobs=[
            {
                "job_id": "5001",
                "job_name": "perfopt-bench-lease-4n-1111aaaa",
                "state": "RUNNING",
                "nodes": 4,
                "time_limit": "04:00:00",
            }
        ],
    )
    (spool_1 / "pending" / "gang-3n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=3 wall=5400\necho gang-3n\n", encoding="utf-8"
    )

    def _refresh_idle_4n(ts: float) -> None:
        for idx in range(4):
            _write_watcher(
                spool_1,
                watcher=f"n{idx}-5001",
                slurm_job="5001",
                alive_epoch=ts - 2.0,
                ends_at_epoch=ts + 10_000.0,
                devices=["0", "1", "2", "3"],
                free=["0", "1", "2", "3"],
                running=[],
            )

    _refresh_idle_4n(t0)
    d1 = sup_1.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t0)
    assert d1.action == "PROVISIONED"
    assert d1.nodes == 3
    assert len(sub_1) == 1
    assert sub_1[0][sub_1[0].index("--nodes") + 1] == "3"
    assert sub_1[0][sub_1[0].index("--segment") + 1] == "3"
    assert sup_1._lease_idle_since == {"5001": t0}
    assert can_1 == []

    # Second tick at t0 + 60s sees queued 3N lease -> ALREADY_PENDING (no duplicate submit!).
    _refresh_idle_4n(t0 + 60.0)
    d2 = sup_1.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t0 + 60.0)
    assert d2.action == "ALREADY_PENDING"
    assert d2.job_id == d1.job_id
    assert len(sub_1) == 1
    assert can_1 == []

    # At t0 + 300s, idle 4N lease is automatically reclaimed cleanly while 3N lease stays queued!
    _refresh_idle_4n(t0 + 300.0)
    d3 = sup_1.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t0 + 300.0)
    assert d3.action == "RECLAIMED"
    assert d3.job_id == "5001"
    assert d3.nodes == 4
    assert len(can_1) == 1
    assert can_1[0][-1] == "5001"
    assert list((spool_1 / "watchers").glob("*.json")) == []

    # 2. Mixed pending Gang sizes (4N short + 3N long, max_nodes=8, 0 active):
    #    Tick 1 provisions exact 4N (01:10:00); Tick 2 sees 4N does NOT cover 3N and provisions
    #    exact 3N (04:00:00, 4+3=7<=8); Tick 3 returns ALREADY_PENDING.
    spool_2, _spec_2, sup_2, _jobs_2, sub_2, _can_2 = _make_broker_case(
        "exact-mixed-4n-3n",
        initial_jobs=[],
        segment=4,
    )
    (spool_2 / "pending" / "gang-4n-short.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=4 wall=2400\necho 4n-short\n", encoding="utf-8"
    )
    (spool_2 / "pending" / "gang-3n-long.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=3 wall=9600\necho 3n-long\n", encoding="utf-8"
    )
    m1 = sup_2.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t0)
    assert m1.action == "PROVISIONED"
    assert m1.nodes == 4
    assert m1.wall_time == "01:10:00"
    assert sub_2[0][sub_2[0].index("--segment") + 1] == "4"

    m2 = sup_2.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t0 + 10.0)
    assert m2.action == "PROVISIONED"
    assert m2.nodes == 3
    assert m2.wall_time == "04:00:00"
    assert sub_2[1][sub_2[1].index("--nodes") + 1] == "3"
    assert sub_2[1][sub_2[1].index("--segment") + 1] == "3"

    m3 = sup_2.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t0 + 20.0)
    assert m3.action == "ALREADY_PENDING"
    assert len(sub_2) == 2

    # 3. Mixed 3N + 2N Gang jobs (max_nodes=8): never pooled into one 4N/5N lease;
    #    Tick 1 provisions exact 3N, Tick 2 provisions exact 2N, Tick 3 returns ALREADY_PENDING.
    spool_3, _spec_3, sup_3, _jobs_3, sub_3, _can_3 = _make_broker_case(
        "exact-mixed-3n-2n",
        initial_jobs=[],
    )
    (spool_3 / "pending" / "gang-3n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=3 wall=5400\necho 3n\n", encoding="utf-8"
    )
    (spool_3 / "pending" / "gang-2n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=2 wall=2400\necho 2n\n", encoding="utf-8"
    )
    p1 = sup_3.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t0)
    assert p1.action == "PROVISIONED"
    assert p1.nodes == 3
    assert sub_3[0][sub_3[0].index("--segment") + 1] == "3"

    p2 = sup_3.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t0 + 10.0)
    assert p2.action == "PROVISIONED"
    assert p2.nodes == 2
    assert p2.wall_time == "01:10:00"
    assert sub_3[1][sub_3[1].index("--segment") + 1] == "2"

    p3 = sup_3.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t0 + 20.0)
    assert p3.action == "ALREADY_PENDING"
    assert len(sub_3) == 2

    # 4. HoL budget with remaining_budget=3 (max_nodes=8, 5 active nodes) and pending 4N + 3N:
    #    skips 4N and directly provisions exact 3N (--nodes 3 --segment 3) with hol_fit(budget=3).
    spool_4, _spec_4, sup_4, _jobs_4, sub_4, _can_4 = _make_broker_case(
        "exact-hol-budget-3",
        initial_jobs=[
            {
                "job_id": "5101",
                "job_name": "perfopt-bench-lease-3n-aaaa",
                "state": "RUNNING",
                "nodes": 3,
                "time_limit": "04:00:00",
            },
            {
                "job_id": "5102",
                "job_name": "perfopt-bench-lease-2n-bbbb",
                "state": "RUNNING",
                "nodes": 2,
                "time_limit": "04:00:00",
            },
        ],
        segment=4,
    )
    for jid, count in (("5101", 3), ("5102", 2)):
        for idx in range(count):
            _write_watcher(
                spool_4,
                watcher=f"n{idx}-{jid}",
                slurm_job=jid,
                alive_epoch=t0 - 2.0,
                ends_at_epoch=t0 + 1200.0,
                free=[],
                running=[{"name": f"busy-{jid}", "wall_s": 1200, "elapsed_s": 200}],
            )
    (spool_4 / "pending" / "gang-4n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=4 wall=9600\necho 4n\n", encoding="utf-8"
    )
    (spool_4 / "pending" / "gang-3n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=3 wall=2400\necho 3n\n", encoding="utf-8"
    )
    d_hol = sup_4.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t0)
    assert d_hol.action == "PROVISIONED"
    assert d_hol.nodes == 3
    assert d_hol.wall_time == "01:10:00"
    assert "hol_fit(budget=3)" in d_hol.reason
    assert sub_4[0][sub_4[0].index("--nodes") + 1] == "3"
    assert sub_4[0][sub_4[0].index("--segment") + 1] == "3"

    # 5. Mismatched incoming 4N PENDING lease beside a busy 3N lease (long remaining_s) MUST NOT
    #    falsely cover a blocked 3N Gang job -> Criterion B provisions an exact 3N lease!
    spool_5, _spec_5, sup_5, _jobs_5, sub_5, _can_5 = _make_broker_case(
        "exact-mismatched-incoming-4n",
        initial_jobs=[
            {
                "job_id": "5201",
                "job_name": "perfopt-bench-lease-3n-busy",
                "state": "RUNNING",
                "nodes": 3,
                "time_limit": "04:00:00",
            },
            {
                "job_id": "5202",
                "job_name": "perfopt-bench-lease-4n-other",
                "state": "PENDING",
                "nodes": 4,
                "time_limit": "04:00:00",
            },
        ],
    )
    for idx in range(3):
        _write_watcher(
            spool_5,
            watcher=f"n{idx}-5201",
            slurm_job="5201",
            alive_epoch=t0 - 2.0,
            ends_at_epoch=t0 + 12_000.0,
            free=[],
            running=[{"name": "busy-3n", "wall_s": 1200, "elapsed_s": 200}],
        )
    (spool_5 / "pending" / "gang-3n-wait.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all nodes=3 wall=3600\necho 3n\n", encoding="utf-8"
    )
    d_mis = sup_5.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=12, now=t0)
    assert d_mis.action == "PROVISIONED"
    assert d_mis.nodes == 3
    assert sub_5[0][sub_5[0].index("--nodes") + 1] == "3"
    assert sub_5[0][sub_5[0].index("--segment") + 1] == "3"

    # 6. Partial-running 4N lease (3 busy nodes, 1 idle node) + 1x pending full-node 1N job ->
    #    NOOP (aligns with scheduler defense-in-depth immediate fill).
    spool_6, _spec_6, sup_6, _jobs_6, sub_6, _can_6 = _make_broker_case(
        "exact-partial-3of4-1n-fill",
        initial_jobs=[
            {
                "job_id": "5301",
                "job_name": "perfopt-bench-lease-4n-part",
                "state": "RUNNING",
                "nodes": 4,
                "time_limit": "04:00:00",
            }
        ],
    )
    for idx in range(4):
        is_busy = idx < 3
        _write_watcher(
            spool_6,
            watcher=f"n{idx}-5301",
            slurm_job="5301",
            alive_epoch=t0 - 2.0,
            ends_at_epoch=t0 + 10_000.0,
            devices=["0", "1", "2", "3"],
            free=[] if is_busy else ["0", "1", "2", "3"],
            running=[{"name": f"busy-{idx}", "gpus": 4}] if is_busy else [],
        )
    (spool_6 / "pending" / "fill-1n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=1800\necho fill\n", encoding="utf-8"
    )
    d_part = sup_6.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=8, now=t0)
    assert d_part.action == "NOOP"
    assert sub_6 == []


def test_exclude_nodes_sbatch_broker_and_ops_memory_dynamic_wiring(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """exclude_nodes renders #SBATCH --exclude, omits illegal broker flag, and reads ops_memory."""
    from agent_flow.workflows.perf_optimize_v2.execution.multi_site import (
        AdaptiveSiteRouter,
        MultiSiteSpoolExecutor,
        SiteEndpoint,
    )
    from agent_flow.workflows.perf_optimize_v2.execution.ops_memory import OpsMemoryStore

    # 1. LeaseSpec normalizes list/tuple/comma-separated string & bracketed Slurm nodelists.
    spec_csv = LeaseSpec(
        spool="/shared/spool",
        exclude_nodes="node-bad-01, node-bad-02, node-bad-01",  # type: ignore[arg-type]
    )
    assert spec_csv.exclude_nodes == ("node-bad-01", "node-bad-02")
    spec_bracket = LeaseSpec.from_dict(
        {"spool": "/shared/spool", "exclude_nodes": "gpu[01,03], node-bad-09"}
    )
    assert spec_bracket.exclude_nodes == ("gpu[01,03]", "node-bad-09")

    # 2. Native Slurm render_slurm_lease_sbatch & render_multistep_sbatch emit #SBATCH --exclude.
    sbatch_text = render_slurm_lease_sbatch(spec_csv, "/shared/spool/session_entry.sh")
    assert "#SBATCH --exclude=node-bad-01,node-bad-02" in sbatch_text

    multistep_text = render_multistep_sbatch(
        spec_csv,
        [
            BrokerStepSpec(
                command=("echo", "svc"),
                image="/images/trtllm.sqsh",
                container_name="svc",
                nodes=1,
            ),
            BrokerStepSpec(
                command=("echo", "main"),
                image="/images/trtllm.sqsh",
                container_name="main",
                nodes=1,
            ),
        ],
    )
    assert "#SBATCH --exclude=node-bad-01,node-bad-02" in multistep_text

    # 3. BrokerLeaseBackend does NOT pass illegal --exclude flag and logs a warning instead.
    broker_spec = LeaseSpec(
        cluster="slurm_broker",
        spool="/shared/spool",
        container_image="/images/trtllm.sqsh",
        exclude_nodes=("node-bad-01", "node-bad-02"),
        helper_extra_args=("--cluster", "demo-cluster"),
    )
    broker = BrokerLeaseBackend(spec=broker_spec, broker_cli=["slurm-broker"])
    with caplog.at_level("WARNING"):
        submit_argv = broker.build_submit_argv(
            broker_spec,
            "/shared/spool/session_entry.sh",
            job_name="lease-test",
            container_name="lease-ctr",
        )
        steps_argv = broker.build_submit_steps_argv(
            broker_spec,
            "/shared/spool/steps.json",
            job_name="steps-test",
        )
    assert not any(tok.startswith("--exclude") for tok in submit_argv)
    assert not any(tok.startswith("--exclude") for tok in steps_argv)
    assert any("does not support --exclude" in rec.message for rec in caplog.records)

    # 4. Dynamic exclude_nodes_fn bound to OpsMemoryStore.active_excluded_nodes injects live
    #    unexpired bad nodes into native Slurm sbatch submissions (and skips expired ones).
    ops_store = OpsMemoryStore(tmp_path / "ops_memory")
    ops_store.quarantine_node("site-alpha", "node-bad-01", reason="Xid 79", ttl_s=3600.0)
    ops_store.quarantine_node("site-alpha", "node-bad-02", reason="NCCL err", ttl_s=3600.0)
    ops_store.quarantine_node("site-alpha", "node-expired", reason="old", ttl_s=1.0, now=1.0)

    spool = tmp_path / "spool_alpha"
    (spool / "pending").mkdir(parents=True)
    (spool / "watchers").mkdir(parents=True)
    (spool / "pending" / "job-1.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=1800\necho run\n",
        encoding="utf-8",
    )

    submitted_scripts: list[str] = []

    def _slurm_runner(argv: Sequence[str]) -> CommandOutput:
        cmd_str = " ".join(str(a) for a in argv)
        if "squeue" in cmd_str:
            return CommandOutput(returncode=0, stdout="", stderr="")
        if "sbatch" in cmd_str:
            for p in sorted((spool / "lease-scripts").glob("*.sbatch")):
                submitted_scripts.append(p.read_text(encoding="utf-8"))
            return CommandOutput(returncode=0, stdout="778899\n", stderr="")
        return CommandOutput(returncode=0, stdout="", stderr="")

    base_spec = LeaseSpec(
        cluster="site-alpha",
        spool=str(spool),
        nodes=1,
        gpus_per_node=4,
        partition="gpu-part",
        wall_time="02:00:00",
    )
    sup = LeaseSupervisor(
        base_spec,
        str(spool / "session_entry.sh"),
        local_spool=spool,
        runner=_slurm_runner,
        exclude_nodes_fn=ops_store.active_excluded_nodes,
        site_id="site-alpha",
    )
    dec = sup.ensure_capacity_for_pending(max_wall_s=14400, max_nodes=4)
    assert dec.action == "PROVISIONED"
    assert len(submitted_scripts) == 1
    assert "#SBATCH --exclude=node-bad-01,node-bad-02" in submitted_scripts[0]
    assert "node-expired" not in submitted_scripts[0]

    # 5. MultiSiteSpoolExecutor forwards exclude_nodes_fn to per-site provisioning.
    seen_specs: list[LeaseSpec] = []

    def _capture_ensure(spec: LeaseSpec, _local_spool: Path, **_kw: Any) -> dict[str, Any]:
        seen_specs.append(spec)
        return {"action": "NOOP", "reason": "captured"}

    class _DummyExec:
        default_spool_dir = str(spool)

    multi = MultiSiteSpoolExecutor(
        AdaptiveSiteRouter(
            [
                SiteEndpoint(
                    site_id="site-alpha",
                    spool_executor=_DummyExec(),
                    lease_spec=base_spec,
                )
            ]
        ),
        lease_ensure_fn=_capture_ensure,
        exclude_nodes_fn=ops_store.active_excluded_nodes,
    )
    multi.ensure_capacity_for_pending()
    assert len(seen_specs) == 1
    assert seen_specs[0].exclude_nodes == ("node-bad-01", "node-bad-02")
