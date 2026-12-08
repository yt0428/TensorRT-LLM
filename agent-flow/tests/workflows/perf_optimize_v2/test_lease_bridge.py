# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for perf_optimize_v2.execution.lease_bridge."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

import pytest

from agent_flow.workflows.perf_optimize_v2.execution.lease_bridge import (
    ENV_SCRATCH_MOUNT,
    ENV_SLURM_HELPER,
    ENV_SLURM_PYTHON,
    CommandOutput,
    LeaseSpec,
    LeaseState,
    LeaseSupervisor,
    default_scratch_mount,
    make_slurm_runner,
    render_slurm_lease_sbatch,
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
    ends_at_epoch: float,
    handover: dict | None = None,
) -> Path:
    wdir = spool / "watchers"
    wdir.mkdir(parents=True, exist_ok=True)
    path = wdir / f"{watcher}.json"
    path.write_text(
        json.dumps(
            {
                "watcher": watcher,
                "session": "bench-pool",
                "slurm_job": slurm_job,
                "alive_epoch": alive_epoch,
                "ends_at_epoch": ends_at_epoch,
                "devices": ["0", "1", "2", "3"],
                "free": ["0", "1", "2", "3"],
                "handover": handover,
            }
        ),
        encoding="utf-8",
    )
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

    def runner(self, argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        self.calls.append(cmd)
        prog = cmd[0]
        if prog == "squeue":
            jid = cmd[cmd.index("-j") + 1]
            if jid in self.query_timeout_jobs:
                return CommandOutput(returncode=124, stderr="timed out")
            st = self.jobs.get(jid, "")
            if st in ("PENDING", "CONFIGURING", "RUNNING", "COMPLETING"):
                return CommandOutput(returncode=0, stdout=f"{st}\n")
            return CommandOutput(returncode=0, stdout="")
        if prog == "sacct":
            jid = cmd[cmd.index("-j") + 1]
            st = self.jobs.get(jid, "")
            if st:
                return CommandOutput(returncode=0, stdout=f"{jid}|{st}\n")
            return CommandOutput(returncode=0, stdout="")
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
    assert not any(c[0] == "sbatch" for c in fake.calls)

    # 2. Execute recovery -> submits initial lease job 9001, persists lease_state.json.
    d1 = sup.reconcile(now=now)
    assert d1.action == "RECOVER_STALE"
    assert d1.executed is True
    assert d1.state.job_id == "9001"
    assert d1.state.status == "PENDING"
    assert d1.state.attempt_id.startswith("att-")
    assert Path(d1.state.sbatch_path).is_file()
    persisted = LeaseState.load(sup.state_path)
    assert persisted.job_id == "9001"

    # 3. While job 9001 is PENDING -> NOOP (no duplicate sbatch).
    sbatch_count_before = sum(1 for c in fake.calls if c[0] == "sbatch")
    d2 = sup.reconcile(now=now + 10)
    assert d2.action == "NOOP"
    assert d2.state.status == "PENDING"
    assert sum(1 for c in fake.calls if c[0] == "sbatch") == sbatch_count_before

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

    # 6. Next poll while 9002 is still PENDING -> NOOP (idempotent, no double successor!).
    sbatch_count_after_succ = sum(1 for c in fake.calls if c[0] == "sbatch")
    d5 = sup.reconcile(now=now + 12020)
    assert d5.action == "NOOP"
    assert d5.state.status == "HANDOVER"
    assert d5.state.successor_job_id == "9002"
    assert sum(1 for c in fake.calls if c[0] == "sbatch") == sbatch_count_after_succ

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
