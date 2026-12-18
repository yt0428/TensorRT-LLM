# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU unit and workflow tests for Executor-First ``execution/executor_bridge.py``."""

from __future__ import annotations

import dataclasses
import json
import os
import re
import subprocess
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Mapping

import pytest
import yaml

from agent_flow.backends.base import BackendClient, ResultEvent
from agent_flow.backends.devin import DevinBackend
from agent_flow.types import AgentTextEvent, SessionInitEvent
from agent_flow.workflows.perf_optimize_v2.execution import (
    CANONICAL_CONFIG_FILENAME,
    DISAGG_SPEC_FILENAME,
    ENV_MOUNT_MAP,
    EXECUTOR_JOB_FILENAME,
    RUN_REQUEST_FILENAME,
    AgentDrivenExecutor,
    ExecutorJobHandle,
    ExecutorPollResult,
    MountPathMapper,
    OpsMemoryStore,
    OverlayValidationError,
    RunRequest,
    build_run_spec,
    compute_config_sha256,
    inspect_collected_outputs,
    poll_watch_path,
)
from agent_flow.workflows.perf_optimize_v2.gates.logits_check import (
    LogitsSample,
    save_logits_samples,
)
from agent_flow.workflows.perf_optimize_v2.gates.receipt import (
    BenchReceipt,
    read_receipt_json,
    verify_receipt_digest,
)
from agent_flow.workflows.perf_optimize_v2.run.blackboard import FrontierState, OperatingPoint
from agent_flow.workflows.perf_optimize_v2.run.graph import PerfGraph, PerfTask
from agent_flow.workflows.perf_optimize_v2.run.workflow import PerfOptimizeV2Workflow
from agent_flow.workflows.perf_optimize_v2.spec.task_schema import load_and_validate_task_yaml

COMMIT_A = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2"
COMMIT_B = "b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3"
SCENARIO_SHA1 = "0123456789abcdef0123456789abcdef01234567"


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _make_signed_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "trtllm_repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test Engineer")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "models").mkdir()
    (repo / "models" / "fast_op.py").write_text(
        "def run_op(x):\n    return x * 2\n", encoding="utf-8"
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-s", "-m", "initial commit")
    return repo


def _write_site_and_task(
    tmp_path: Path,
    repo: Path,
    *,
    spool_a: Path,
    spool_b: Path | None = None,
) -> tuple[Path, Path | None, Path]:
    site_a_path = tmp_path / "site_alpha.yaml"
    site_a_path.write_text(
        yaml.safe_dump(
            {
                "trtllm_repo_path": str(repo),
                "device": {
                    "arch": "sm_103",
                    "gpu_name": "B200",
                    "gpus_per_node": 4,
                    "interconnect": "nvlink",
                },
                "environment": {
                    "kind": "slurm_lease_spool",
                    "storage_mode": "shared_fs",
                    "env": {"TRTLLM_LOCKED_MODE": "strict"},
                    "sessions": [
                        {
                            "name": "bench-a",
                            "spool": str(spool_a),
                            "pool": "bench",
                            "nodes": 2,
                            "gpus_per_node": 4,
                        }
                    ],
                    "lease": {
                        "provider": "native_slurm",
                        "partition": "gpu",
                        "account": "perf",
                        "max_nodes": 2,
                        "storage_mode": "shared_fs",
                    },
                    "access": {
                        "skill": "cluster-alpha-skill",
                    },
                },
                "agents": {
                    "defaults": {
                        "backend": "devin",
                        "model": "test-model",
                        "reasoning_effort": "medium",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    site_b_path: Path | None = None
    if spool_b is not None:
        site_b_path = tmp_path / "site_beta.yaml"
        site_b_path.write_text(
            yaml.safe_dump(
                {
                    "trtllm_repo_path": str(repo),
                    "device": {
                        "arch": "sm_103",
                        "gpu_name": "B200",
                        "gpus_per_node": 4,
                        "interconnect": "roce",
                    },
                    "environment": {
                        "kind": "slurm_lease_spool",
                        "storage_mode": "shared_fs",
                        "sessions": [
                            {
                                "name": "bench-b",
                                "spool": str(spool_b),
                                "pool": "bench",
                                "nodes": 4,
                                "gpus_per_node": 4,
                            }
                        ],
                        "lease": {
                            "provider": "native_slurm",
                            "partition": "gpu-b",
                            "account": "perf",
                            "max_nodes": 4,
                            "storage_mode": "shared_fs",
                        },
                        "access": {
                            "skill": "cluster-beta-skill",
                        },
                    },
                }
            ),
            encoding="utf-8",
        )

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir(exist_ok=True)
    (ckpt / "config.json").write_text(
        json.dumps({"model_type": "mistral", "architectures": ["MistralForCausalLM"]}),
        encoding="utf-8",
    )
    preset = tmp_path / "agentx_preset.yaml"
    preset.write_text("profile: agentx_v2\nduration_s: 3600\n", encoding="utf-8")

    task_path = tmp_path / "task.yaml"
    task_path.write_text(
        yaml.safe_dump(
            {
                "identity": {
                    "checkpoint_path": str(ckpt),
                    "arch": "sm_103",
                    "trtllm_repo_path": str(repo),
                    "base_ref": "HEAD",
                },
                "scenario": {
                    "harness": "aiperf_agentx",
                    "harness_config": {"config_file": str(preset), "duration_s": 3600},
                    "invariants": {"precision": "fp8", "max_seq_len": 1048576},
                    "metric_policy": {
                        "x_axis": "interactivity_tok_s_user",
                        "y_axis": "throughput_tok_s_gpu",
                        "count_cached_tokens": True,
                    },
                },
                "objective": {
                    "mode": "full_pareto",
                },
                "search_space": {
                    "deployments": ["agg", "disagg"],
                    "approaches": ["config", "code", "kernel"],
                    "code_policy": {
                        "auto_allowed_paths": ["models/", "tests/", "candidate_overlay.yaml"],
                        "approval_required_paths": ["cpp/"],
                        "denied_paths": ["scripts/ci/"],
                    },
                    "bans": ["no_lossy_quant"],
                    "seed_configs": [
                        {
                            "name": "agg_tp4",
                            "tensor_parallel_size": 4,
                            "pipeline_parallel_size": 1,
                            "max_batch_size": 32,
                        }
                    ],
                },
                "gates": {
                    "accuracy": {
                        "l1_fast": {"enabled": True, "logits_kl_max": 0.05},
                    },
                    "noise": {"rule": "3se", "min_rel_pct": 1.0, "gray_zone_pct": 2.5},
                    "hygiene": {"static_debt": True, "max_test_per_op": 3.0},
                },
            }
        ),
        encoding="utf-8",
    )
    return site_a_path, site_b_path, task_path


def _write_aiperf_summary(path: Path, *, x_value: float, y_value: float, num_gpus: int = 4) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "active_decode_throughput_per_user": x_value,
        "throughput_tok_s_gpu": y_value,
        "num_gpus": num_gpus,
        "failed_requests": 0,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


class _FakeDevinClient(BackendClient):
    def __init__(self, *, session_id: str, callback: Callable[[str], str]) -> None:
        self.session_id = session_id
        self._callback = callback

    async def send_message(self, message: str) -> AsyncIterator[Any]:
        yield SessionInitEvent(backend="devin", model="test-model", session_id=self.session_id)
        reply = self._callback(message)
        yield AgentTextEvent(text=reply)
        yield ResultEvent(text=reply, session_id=self.session_id)


class _FakeDevinBackend(DevinBackend):
    """Minimal pure-CPU fake backend exercising real ``InProcessTurnExecutor`` turns."""

    def __init__(self, handler: Callable[[dict[str, Any], str], str]) -> None:
        super().__init__(reasoning_effort="medium")
        self._handler = handler
        self._seq = 0

    @asynccontextmanager
    async def create_client(
        self,
        system_prompt: str,
        model: str,
        tools: list | None = None,
        hooks: dict | None = None,
        disallowed_tools: list[str] | None = None,
        extra_mcp_servers: dict[str, Any] | None = None,
        cwd: Path | None = None,
        fork_from: str | None = None,
    ) -> AsyncIterator[BackendClient]:
        del tools, hooks, disallowed_tools
        self._seq += 1
        sid = f"fake-sess-{self._seq}"
        meta = {
            "cwd": str(cwd or ""),
            "system_prompt": system_prompt or "",
            "model": model or "",
            "extra_mcp_servers": dict(extra_mcp_servers or {}),
            "fork_from": fork_from,
            "role": _infer_role(system_prompt or ""),
        }
        yield _FakeDevinClient(
            session_id=sid,
            callback=lambda prompt: self._handler(meta, prompt),
        )


def _infer_role(system_prompt: str) -> str:
    if "You are the **Executor**" in system_prompt:
        return "executor"
    if "You are the **Planner**" in system_prompt:
        return "planner"
    if "You are an **Optimizer**" in system_prompt or "Optimizer" in system_prompt[:200]:
        return "optimizer"
    if "You are the **Challenger**" in system_prompt or "Challenger" in system_prompt[:200]:
        return "challenger"
    return "analyst"


def _extract_backtick_path(prompt: str, pattern: str) -> Path:
    match = re.search(pattern, prompt)
    assert match is not None, f"pattern {pattern!r} not found in prompt:\n{prompt}"
    return Path(match.group(1).strip())


# --------------------------------------------------------------- unit tests


def test_mount_path_mapper_bidirectional_longest_prefix_and_idempotence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MountPathMapper maps remote<->local cleanly with longest-prefix match and no double-map."""
    mapper = MountPathMapper.parse("/shared=/mnt/shared, /shared/fast=/mnt/nvme-fast")
    assert bool(mapper) is True
    assert mapper.has_remote("/shared/fast/spools/bench") is True
    assert mapper.has_local("/mnt/nvme-fast/spools/bench") is True
    assert mapper.to_local("/shared/fast/spools/bench") == Path("/mnt/nvme-fast/spools/bench")
    assert mapper.to_local("/shared/spools/bench") == Path("/mnt/shared/spools/bench")
    assert mapper.to_local("/mnt/nvme-fast/spools/bench") == Path("/mnt/nvme-fast/spools/bench")
    assert mapper.to_remote("/mnt/nvme-fast/spools/bench") == "/shared/fast/spools/bench"
    assert mapper.to_remote("/mnt/shared") == "/shared"
    assert mapper.to_local("/unmapped/path", strict=False) == Path("/unmapped/path")
    assert mapper.to_remote("/unmapped/path", strict=False) == "/unmapped/path"

    with pytest.raises(ValueError, match="no mount mapping covers remote path"):
        mapper.to_local("/unmapped/path", strict=True)
    with pytest.raises(ValueError, match="absolute POSIX paths"):
        MountPathMapper((("relative/path", "/mnt/x"),))

    monkeypatch.setenv(ENV_MOUNT_MAP, "/cluster=/local/mnt")
    env_mapper = MountPathMapper.from_env()
    assert env_mapper.to_local("/cluster/runs/1") == Path("/local/mnt/runs/1")


def test_run_request_and_job_handle_immutability_and_atomic_roundtrip(tmp_path: Path) -> None:
    """RunRequest and ExecutorJobHandle are frozen, validated, and round-trip atomically."""
    spec = build_run_spec(
        run_id="req-01",
        task_id="opt-moe",
        expected_commit_sha=COMMIT_A,
        config_payload={"tensor_parallel_size": 4, "max_batch_size": 32},
        scenario_sha1=SCENARIO_SHA1,
        exec_recipe_id="distilled_single_node_spool",
        expected_gpus=4,
        deployment="agg",
        locked_env={"TRTLLM_LOCKED_MODE": "strict"},
    )
    out_dir = tmp_path / "out"
    req = RunRequest(
        request_id="req-01",
        task_id="opt-moe",
        phase="bench",
        commit_sha=COMMIT_A,
        repo_path=str(tmp_path / "repo"),
        canonical_serving_config_path=str(out_dir / CANONICAL_CONFIG_FILENAME),
        deployment="agg",
        gpus=4,
        concurrency=64,
        point_id="agg_tp4_c64",
        topology="tp4",
        regime="mid_knee",
        run_l1_logits=True,
        runner_dir=str(tmp_path / "runner"),
        out_dir=str(out_dir),
        run_spec=spec,
        site_config_paths=(str(tmp_path / "site_a.yaml"),),
        reference_recipes_dir=str(tmp_path / "ref_recipes"),
    )
    assert req.executor_job_path == str(out_dir / EXECUTOR_JOB_FILENAME)
    assert req.created_at

    with pytest.raises(dataclasses.FrozenInstanceError):
        req.gpus = 8  # type: ignore[misc]

    written = req.write_json()
    assert written == out_dir / RUN_REQUEST_FILENAME
    assert RunRequest.read_json(written) == req

    with pytest.raises(ValueError, match="RunRequest.phase"):
        RunRequest(
            request_id="req-bad",
            task_id="t1",
            phase="invalid_phase",
            commit_sha=COMMIT_A,
            repo_path="/repo",
            run_spec=spec,
        )

    handle = ExecutorJobHandle(
        job_id="job-42",
        watch_path=str(out_dir / "done.rc"),
        out_dir=str(out_dir),
        site_id="site-alpha",
        slurm_job_id="554433",
        exec_recipe_id="distilled_single_node_spool",
        exec_recipe_sha1=spec.exec_recipe_sha1,
        token="tok-abc",
        spool=str(tmp_path / "spool"),
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        handle.job_id = "tampered"  # type: ignore[misc]

    hj_path = handle.write_json(req.executor_job_path)
    assert ExecutorJobHandle.read_json(hj_path) == handle


def test_poll_watch_path_zero_token_oserror_safe_and_token_guarded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """poll_watch_path safely handles missing files, OSError, stale tokens, and rc/json receipts."""
    rc_path = tmp_path / "done" / "job-1.rc"
    sidecar = tmp_path / "done" / "job-1.json"

    # 1. Missing marker -> done=False (pending).
    pending = poll_watch_path(rc_path, token="tok-new")
    assert pending.done is False
    assert bool(pending) is False
    assert pending.reason == "pending"

    # 2. Half-written empty file -> done=False (unreadable_rc).
    rc_path.parent.mkdir(parents=True)
    rc_path.write_text("", encoding="utf-8")
    unreadable = poll_watch_path(rc_path, token="tok-new")
    assert unreadable.done is False
    assert unreadable.reason == "unreadable_rc"

    # 3. Stale token in adjacent JSON -> rejected (done=False, reason="stale_token").
    rc_path.write_text("0\n", encoding="utf-8")
    sidecar.write_text(json.dumps({"rc": 0, "token": "tok-old"}), encoding="utf-8")
    stale = poll_watch_path(rc_path, token="tok-new")
    assert stale.done is False
    assert stale.reason == "stale_token"

    # 4. Matching token -> done=True with exact integer rc.
    sidecar.write_text(
        json.dumps({"rc": 137, "token": "tok-new", "reason": "oom_killed"}), encoding="utf-8"
    )
    rc_path.write_text("137\n", encoding="utf-8")
    done_res = poll_watch_path(rc_path, token="tok-new", out_dir=str(tmp_path))
    assert done_res.done is True
    assert bool(done_res) is True
    assert done_res.rc == 137
    assert done_res.reason == "oom_killed"
    assert done_res.out_dir == str(tmp_path)

    # 5. JSON watch_path directly supported.
    json_marker = tmp_path / "done" / "job-2.json"
    json_marker.write_text(json.dumps({"rc": 0, "token": "tok-j2"}), encoding="utf-8")
    json_res = poll_watch_path(json_marker, token="tok-j2")
    assert json_res.done is True
    assert json_res.rc == 0

    # 6. Transient OSError (e.g. Errno 521 / EIO on SSHFS) never crashes polling!
    orig_stat = Path.stat

    def _flaky_stat(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == rc_path:
            raise OSError(521, "Stale remote file handle")
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", _flaky_stat)
    os_err_res = poll_watch_path(rc_path, token="tok-new")
    assert os_err_res.done is False
    assert os_err_res.rc is None
    assert os_err_res.reason == "os_error"
    assert "521" in os_err_res.detail


def test_inspect_collected_outputs_filters_summary_json_and_blocks_tcb_tampering(
    tmp_path: Path,
) -> None:
    """inspect_collected_outputs filters non-summary files and catches every TCB violation."""
    out_dir = tmp_path / "run_out"
    out_dir.mkdir()

    cfg = {"tensor_parallel_size": 4, "max_batch_size": 32}
    spec = build_run_spec(
        run_id="run-tcb-1",
        task_id="opt-1",
        expected_commit_sha=COMMIT_A,
        config_payload=cfg,
        scenario_sha1=SCENARIO_SHA1,
        exec_recipe_id="distilled_single_node_spool",
        expected_gpus=4,
        deployment="agg",
        locked_env={"TRTLLM_LOCKED_MODE": "strict"},
    )

    # Write valid summary JSON + distracting auxiliary files that must be excluded.
    aiperf = _write_aiperf_summary(
        out_dir / "bench" / "profile_export_aiperf.json", x_value=140.0, y_value=2400.0
    )
    (out_dir / "bench" / "profile_export_aiperf_timeslices.json").write_text("{}", encoding="utf-8")
    (out_dir / "bench" / "profile_export_aiperf.jsonl").write_text("{}\n", encoding="utf-8")
    (out_dir / "bench" / "profile_export_aiperf.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (out_dir / "bench" / "bench_meta.json").write_text('{"meta": true}', encoding="utf-8")
    (out_dir / RUN_REQUEST_FILENAME).write_text("{}", encoding="utf-8")
    (out_dir / EXECUTOR_JOB_FILENAME).write_text("{}", encoding="utf-8")
    logits_file = out_dir / "l1" / "l1_logits_check.json"
    logits_file.parent.mkdir(parents=True)
    logits_file.write_text(json.dumps({"passed": True, "mean_kl": 0.001}), encoding="utf-8")
    l2_file = out_dir / "l2" / "l2_accuracy_results.json"
    l2_file.parent.mkdir(parents=True)
    l2_file.write_text(json.dumps({"gsm8k": 94.0}), encoding="utf-8")

    valid_prov = {
        "ok": True,
        "commit_sha": COMMIT_A,
        "config_sha256": spec.expected_config_sha256,
        "nonce": spec.nonce,
        "actual_gpus": 4,
        "exec_recipe_sha1": spec.exec_recipe_sha1,
        "env": {"TRTLLM_LOCKED_MODE": "strict"},
    }
    prov_path = out_dir / "provenance.json"
    prov_path.write_text(json.dumps(valid_prov), encoding="utf-8")

    clean = inspect_collected_outputs(
        out_dir,
        run_spec=spec,
        baseline_recipe_sha1=spec.exec_recipe_sha1,
    )
    assert clean["provenance_ok"] is True
    assert clean["tcb_ok"] is True
    assert clean["recipe_drifted"] is False
    assert clean["raw_result_paths"][0] == str(aiperf)
    assert all("timeslice" not in p for p in clean["raw_result_paths"])
    assert all(
        not p.endswith((".jsonl", ".csv", "bench_meta.json")) for p in clean["raw_result_paths"]
    )
    assert all(
        Path(p).name not in (RUN_REQUEST_FILENAME, EXECUTOR_JOB_FILENAME, "provenance.json")
        for p in clean["raw_result_paths"]
    )
    assert clean["logits_result_path"] == str(logits_file)
    assert clean["l2_accuracy_path"] == str(l2_file)

    # Tampered config_sha256 -> rejected.
    prov_path.write_text(
        json.dumps({**valid_prov, "config_sha256": "0" * 64}),
        encoding="utf-8",
    )
    bad_cfg = inspect_collected_outputs(out_dir, run_spec=spec)
    assert bad_cfg["provenance_ok"] is False
    assert any("config_sha256" in v for v in bad_cfg["violations"])

    # Tampered nonce -> rejected.
    prov_path.write_text(
        json.dumps({**valid_prov, "nonce": "replayed-nonce"}),
        encoding="utf-8",
    )
    bad_nonce = inspect_collected_outputs(out_dir, run_spec=spec)
    assert bad_nonce["provenance_ok"] is False
    assert any("nonce" in v for v in bad_nonce["violations"])

    # Tampered locked_env -> rejected.
    prov_path.write_text(
        json.dumps({**valid_prov, "env": {"TRTLLM_LOCKED_MODE": "relaxed"}}),
        encoding="utf-8",
    )
    bad_env = inspect_collected_outputs(out_dir, run_spec=spec)
    assert bad_env["provenance_ok"] is False
    assert any("locked_env" in v for v in bad_env["violations"])

    # Recipe drift vs baseline -> flagged NEED_AB_SANITY.
    prov_path.write_text(json.dumps(valid_prov), encoding="utf-8")
    drifted = inspect_collected_outputs(
        out_dir,
        run_spec=spec,
        baseline_recipe_sha1="f" * 40,
    )
    assert drifted["provenance_ok"] is True
    assert drifted["recipe_drifted"] is True
    assert drifted["tcb_verification"]["recommended_action"] == "NEED_AB_SANITY"


def test_agent_driven_executor_full_lifecycle_and_overlay_tcb_guard(tmp_path: Path) -> None:
    """AgentDrivenExecutor freezes config+RunSpec, dispatches, polls at 0 tokens, and verifies TCB."""
    ws = tmp_path / "ws"
    ops = OpsMemoryStore(ws / "ops_memory")
    repo = _make_signed_repo(tmp_path)
    spool_a = tmp_path / "spool_a"
    spool_b = tmp_path / "spool_b"
    site_a_path, site_b_path, task_path = _write_site_and_task(
        tmp_path, repo, spool_a=spool_a, spool_b=spool_b
    )
    spec_a = load_and_validate_task_yaml(task_path, site_path=site_a_path)
    spec_b = load_and_validate_task_yaml(task_path, site_path=site_b_path)

    dispatched: list[RunRequest] = []

    def _fake_dispatch(request: RunRequest) -> ExecutorJobHandle:
        dispatched.append(request)
        watch_file = Path(request.out_dir) / "done.rc"
        return ExecutorJobHandle(
            job_id=f"exec-{len(dispatched)}",
            watch_path=str(watch_file),
            out_dir=request.out_dir,
            site_id="site_alpha",
            slurm_job_id="7001",
            exec_recipe_id=request.run_spec.exec_recipe_id if request.run_spec else "",
            exec_recipe_sha1=request.run_spec.exec_recipe_sha1 if request.run_spec else "",
            token=f"tok-{len(dispatched)}",
            spool=str(spool_a),
        )

    executor = AgentDrivenExecutor(
        workspace=ws,
        ops_memory=ops,
        dispatch_fn=_fake_dispatch,
        task_spec=spec_a,
        site_specs={"site_alpha": spec_a, "site_beta": spec_b},
        site_config_paths=[site_a_path, site_b_path],  # type: ignore[list-item]
        reference_recipes_dir=tmp_path / "local_refs",
    )

    # Health & capacity reflect both sites (2*4 + 4*4 = 24 GPUs), then react to maintenance block.
    assert executor.free_gpus() == 24
    assert executor.preferred_healthy_spool_dir() == str(spool_a)
    ops.update_site_health("site_alpha", status="maintenance_blocked", reason="scheduled maint")
    assert executor.free_gpus() == 16
    assert executor.preferred_healthy_spool_dir() == str(spool_b)
    snap = executor.resource_snapshot()
    assert snap["executor"] == "agent_driven"
    assert snap["preferred_healthy_site"] == "site_beta"
    assert snap["unavailable_sites"] == ["site_alpha"]

    # Overlay violating locked invariant fails fast BEFORE invoking dispatch_fn!
    bad_overlay = tmp_path / "bad_overlay.yaml"
    bad_overlay.write_text(
        yaml.safe_dump({"serving_config_patch": {"precision": "int4"}}), encoding="utf-8"
    )
    with pytest.raises(OverlayValidationError):
        executor.submit_bench_candidate(
            PerfTask(id="opt-bad", kind="verify_and_land", goal="bad"),
            commit_sha=COMMIT_A,
            runner_dir=ws / "runner",
            overlay_path=bad_overlay,
            out_dir=ws / "tasks" / "opt-bad" / "bench",
            serving_config={"tensor_parallel_size": 4},
        )
    assert dispatched == []

    # Valid submit -> canonical config + run_request.json + executor_job.json -> 0-token poll -> TCB collect.
    good_overlay = tmp_path / "good_overlay.yaml"
    good_overlay.write_text(
        yaml.safe_dump(
            {"serving_config_patch": {"max_batch_size": 64}, "env": {"TRTLLM_OPT_A": "1"}}
        ),
        encoding="utf-8",
    )
    out_dir = ws / "tasks" / "opt-good" / "bench"
    meta = executor.submit_bench_candidate(
        PerfTask(id="opt-good", kind="verify_and_land", goal="good"),
        commit_sha=COMMIT_A,
        runner_dir=ws / "runner",
        overlay_path=good_overlay,
        out_dir=out_dir,
        serving_config={"tensor_parallel_size": 4, "max_batch_size": 32},
        concurrency=64,
        point_id="agg_tp4_c64",
        gpus=4,
    )
    assert len(dispatched) == 1
    req = dispatched[0]
    assert req.phase == "bench"
    assert req.run_spec is not None
    assert Path(req.canonical_serving_config_path).is_file()
    canonical = yaml.safe_load(Path(req.canonical_serving_config_path).read_text(encoding="utf-8"))
    assert canonical == {"tensor_parallel_size": 4, "max_batch_size": 64}
    assert req.run_spec.expected_config_sha256 == compute_config_sha256(canonical)
    assert dict(req.run_spec.locked_env)["TRTLLM_OPT_A"] == "1"
    assert dict(req.run_spec.locked_env)["TRTLLM_LOCKED_MODE"] == "strict"
    assert (out_dir / RUN_REQUEST_FILENAME).is_file()
    assert (out_dir / EXECUTOR_JOB_FILENAME).is_file()

    # Poll before completion -> done=False (0 tokens, no dispatch_fn calls).
    p1 = executor.poll_job(
        PerfTask(id="opt-good", kind="verify_and_land", goal="good"), meta["job_id"]
    )
    assert isinstance(p1, ExecutorPollResult)
    assert p1.done is False

    # Write outputs + valid TCB provenance + completion marker.
    _write_aiperf_summary(
        out_dir / "bench" / "profile_export_aiperf.json", x_value=150.0, y_value=2600.0
    )
    (out_dir / "provenance.json").write_text(
        json.dumps(
            {
                "ok": True,
                "commit_sha": COMMIT_A,
                "config_sha256": req.run_spec.expected_config_sha256,
                "nonce": req.run_spec.nonce,
                "actual_gpus": 4,
                "exec_recipe_sha1": req.run_spec.exec_recipe_sha1,
                "env": dict(req.run_spec.locked_env),
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "done.json").write_text(json.dumps({"rc": 0, "token": "tok-1"}), encoding="utf-8")
    (out_dir / "done.rc").write_text("0\n", encoding="utf-8")

    p2 = executor.poll_job(
        PerfTask(id="opt-good", kind="verify_and_land", goal="good"), meta["job_id"]
    )
    assert p2.done is True and p2.rc == 0

    collected = executor.collect_bench_candidate(meta, rc=0)
    assert collected["ok"] is True
    assert collected["provenance_ok"] is True
    assert collected["site_id"] == "site_alpha"
    assert collected["slurm_job_id"] == "7001"
    assert collected["concurrency"] == 64
    assert len(collected["raw_result_paths"]) == 1

    # Milestone reconcile strips forced accepted-length env var and supports Disagg spec freeze.
    ms_out = ws / "milestones" / "ms-1"
    ms_meta = executor.submit_milestone_reconcile(
        PerfTask(id="ms-1", kind="milestone_reconcile", goal="l2"),
        commit_sha=COMMIT_A,
        runner_dir=ws / "runner",
        out_dir=ms_out,
        deployment="disagg",
        disagg_spec={"ctx_instances": 1, "gen_instances": 1},
        gpus=8,
        extra_env={"TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS": "3", "SAFE_FLAG": "1"},
    )
    ms_req = dispatched[-1]
    assert ms_req.phase == "milestone"
    assert ms_req.disagg_spec_path == str(ms_out / DISAGG_SPEC_FILENAME)
    assert Path(ms_req.disagg_spec_path).is_file()
    assert ms_req.run_spec is not None
    assert "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS" not in dict(ms_req.run_spec.locked_env)
    assert dict(ms_req.run_spec.locked_env)["SAFE_FLAG"] == "1"
    assert ms_meta["deployment"] == "disagg"


def test_workflow_executor_first_e2e_dispatch_zero_token_poll_and_infra_self_heal(
    tmp_path: Path,
) -> None:
    """Full workflow auto-wires AgentDrivenExecutor: Executor dispatches JOB_SUBMITTED & heals INFRA_FAULT."""
    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_exec_first"
    spool_a = tmp_path / "spool_a"
    spool_a.mkdir()
    ref_dir = tmp_path / "reference_recipes"
    ref_dir.mkdir()
    (ref_dir / "sample_recipe.sh").write_text("#!/bin/bash\n", encoding="utf-8")

    site_a_path, _, task_path = _write_site_and_task(tmp_path, repo, spool_a=spool_a)
    spec = load_and_validate_task_yaml(task_path, site_path=site_a_path)

    logits_sample = LogitsSample(
        prompt_id="p0", tokens=("a",), top_logprobs=({"a": -0.1, "b": -2.5},)
    )

    state: dict[str, Any] = {
        "planner_turns": 0,
        "executor_dispatch_turns": 0,
        "executor_incident_turns": 0,
        "dispatch_prompts": [],
        "incident_prompts": [],
        "bg_threads": [],
    }

    def _finish_job_async(req: RunRequest, *, job_id: str, token: str, fail_with_xid: bool) -> None:
        out_dir = Path(req.out_dir)
        time.sleep(0.03)
        assert req.run_spec is not None
        if fail_with_xid:
            (out_dir / "stderr.log").write_text(
                "NVRM: Xid 79: GPU has fallen off the bus\n", encoding="utf-8"
            )
            (out_dir / f"{job_id}.json").write_text(
                json.dumps({"rc": 137, "token": token, "reason": "xid_79"}), encoding="utf-8"
            )
            (out_dir / f"{job_id}.rc").write_text("137\n", encoding="utf-8")
            return

        if req.phase in ("bench", "ab_sanity"):
            _write_aiperf_summary(
                out_dir / "bench" / "profile_export_aiperf.json",
                x_value=145.0,
                y_value=2800.0,
                num_gpus=req.gpus,
            )
            l1_dir = out_dir / "l1"
            l1_dir.mkdir(parents=True, exist_ok=True)
            save_logits_samples(l1_dir / "ctrl.json", [logits_sample])
            save_logits_samples(l1_dir / "cand.json", [logits_sample])
            (l1_dir / "l1_logits_check.json").write_text(
                json.dumps({"passed": True, "mean_kl": 0.001, "top1_match_rate": 1.0}),
                encoding="utf-8",
            )
        elif req.phase == "milestone":
            l2_dir = out_dir / "l2"
            l2_dir.mkdir(parents=True, exist_ok=True)
            (l2_dir / "l2_accuracy_results.json").write_text(
                json.dumps({"results": {"gsm8k": {"exact_match,strict-match": 95.0}}}),
                encoding="utf-8",
            )

        (out_dir / "provenance.json").write_text(
            json.dumps(
                {
                    "ok": True,
                    "commit_sha": req.run_spec.expected_commit_sha,
                    "config_sha256": req.run_spec.expected_config_sha256,
                    "nonce": req.run_spec.nonce,
                    "actual_gpus": req.run_spec.expected_gpus,
                    "exec_recipe_sha1": req.run_spec.exec_recipe_sha1,
                    "env": dict(req.run_spec.locked_env),
                }
            ),
            encoding="utf-8",
        )
        (out_dir / f"{job_id}.json").write_text(
            json.dumps({"rc": 0, "token": token}), encoding="utf-8"
        )
        (out_dir / f"{job_id}.rc").write_text("0\n", encoding="utf-8")

    def _agent(meta: dict[str, Any], prompt: str) -> str:
        role = meta["role"]
        dec_path = _extract_backtick_path(
            prompt,
            r"Write your decision YAML to exactly this path before ending your turn:\*\*\s*\n\s*`([^`]+)`",
        )

        if role == "planner":
            state["planner_turns"] += 1
            if state["planner_turns"] == 1:
                gp = _extract_backtick_path(
                    prompt,
                    r"proposed task graph YAML \(when choosing `GRAPH_UPDATED`\) to:\s*`([^`]+)`",
                )
                gp.parent.mkdir(parents=True, exist_ok=True)
                gp.write_text(
                    yaml.safe_dump(
                        {
                            "tasks": [
                                {
                                    "id": "opt-ef",
                                    "kind": "optimize",
                                    "goal": "Speed up models/fast_op.py",
                                },
                                {
                                    "id": "land-ef",
                                    "kind": "verify_and_land",
                                    "goal": "Verify and land opt-ef",
                                    "depends_on": ["opt-ef"],
                                    "ref": "opt-ef",
                                },
                                {
                                    "id": "ms-ef",
                                    "kind": "milestone_reconcile",
                                    "goal": "Reconcile L2 milestone",
                                    "depends_on": ["land-ef"],
                                },
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
                dec_path.write_text(
                    yaml.safe_dump(
                        {
                            "decision": "GRAPH_UPDATED",
                            "summary": "dispatch optimize -> verify_and_land -> milestone",
                            "graph_path": str(gp),
                        }
                    ),
                    encoding="utf-8",
                )
                return "planned"
            dec_path.write_text(
                yaml.safe_dump({"decision": "DONE", "summary": "all executor-first gates green"}),
                encoding="utf-8",
            )
            return "done"

        if role == "optimizer":
            wt = Path(meta["cwd"])
            (wt / "models" / "fast_op.py").write_text(
                "def run_op(x):\n    return x * 4\n", encoding="utf-8"
            )
            (wt / "tests").mkdir(exist_ok=True)
            (wt / "tests" / "test_fast_op.py").write_text(
                "from models.fast_op import run_op\n\ndef test_run_op():\n    assert run_op(2) == 8\n",
                encoding="utf-8",
            )
            _git(wt, "add", "-A")
            _git(wt, "commit", "-s", "-m", "optimize fast_op")
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "CANDIDATE_READY",
                        "summary": "fast_op optimized",
                        "deployment": "agg",
                        "gpus": 4,
                        "concurrency": 64,
                        "point_id": "agg_tp4_c64",
                    }
                ),
                encoding="utf-8",
            )
            return "optimized"

        if role == "challenger":
            dec_path.write_text(
                yaml.safe_dump({"decision": "OK", "summary": "looks clean"}),
                encoding="utf-8",
            )
            return "ok"

        if role == "executor":
            if "Mode: `dispatch" in prompt:
                state["executor_dispatch_turns"] += 1
                state["dispatch_prompts"].append(prompt)
                req_path = _extract_backtick_path(
                    prompt, r"Frozen `run_request\.json`:\s*`([^`]+)`"
                )
                req = RunRequest.read_json(req_path)
                job_id = f"ef-job-{state['executor_dispatch_turns']}"
                token = f"tok-{job_id}"
                watch_path = Path(req.out_dir) / f"{job_id}.rc"

                # First bench attempt hits Xid 79 INFRA_FAULT; second bench + milestone succeed!
                fail_first_bench = req.phase == "bench" and state["executor_dispatch_turns"] == 1
                t = threading.Thread(
                    target=_finish_job_async,
                    args=(req,),
                    kwargs={"job_id": job_id, "token": token, "fail_with_xid": fail_first_bench},
                    daemon=True,
                )
                t.start()
                state["bg_threads"].append(t)

                dec_path.write_text(
                    yaml.safe_dump(
                        {
                            "decision": "JOB_SUBMITTED",
                            "summary": f"submitted {req.phase} job {job_id} on site_alpha",
                            "job_id": job_id,
                            "watch_path": str(watch_path),
                            "token": token,
                            "site_id": "site_alpha",
                            "slurm_job_id": 88000 + state["executor_dispatch_turns"],
                            "exec_recipe_id": req.run_spec.exec_recipe_id if req.run_spec else "",
                            "exec_recipe_sha1": req.run_spec.exec_recipe_sha1
                            if req.run_spec
                            else "",
                            "env_quirks": [
                                {
                                    "site_id": "site_alpha",
                                    "key": "keepalive_timeout",
                                    "symptom": "idle socket reset",
                                    "mitigation": "set AIPERF_HTTP_KEEPALIVE_TIMEOUT=4",
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                return "submitted"

            # Incident self-healing turn triggered by TCB INFRA_FAULT attribution!
            state["executor_incident_turns"] += 1
            state["incident_prompts"].append(prompt)
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "OPS_ACTION_APPLIED",
                        "summary": "Quarantined Xid-79 node on site_alpha",
                        "bad_nodes": [
                            {
                                "site_id": "site_alpha",
                                "node_name": "gpu-node-09",
                                "reason": "Xid 79",
                                "ttl_s": 7200,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            return "healed"

        raise AssertionError(f"unexpected role {role!r}")

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=_FakeDevinBackend(_agent),
        site_specs={"site_alpha": spec},
        site_config_paths=[site_a_path],
        reference_recipes_dir=ref_dir,
        skip_access_check=True,
        enable_challenger=True,
        executor_cooldown_s=0.0,
        poll_s=0.01,
        event_window_s=0.0,
        planner_retry_s=0.01,
    )
    # Workflow auto-assembled AgentDrivenExecutor when spool_executor was omitted!
    assert isinstance(wf.spool_executor, AgentDrivenExecutor)

    # Seed baseline operating point on frontier so single-arm bench beats cached baseline cleanly.
    wf.blackboard.save_frontier(
        FrontierState(
            version=1,
            commit_sha=_git(repo, "rev-parse", "HEAD"),
            points=[
                OperatingPoint(
                    id="agg_tp4_c64",
                    regime="mid_knee",
                    deployment="agg",
                    topology="agg_tp4",
                    gpus=4,
                    concurrency=64,
                    config_hash="baseline01",
                    x_value=110.0,
                    y_value=2200.0,
                    status="verified",
                )
            ],
            pareto_front_ids=["agg_tp4_c64"],
        )
    )

    result = wf.run()
    for bg in state["bg_threads"]:
        bg.join(timeout=5.0)

    assert result.verdict == "done"
    # 3 Executor dispatch turns: bench #1 (Xid 79) + bench #2 (pass) + milestone (pass).
    # Zero extra Executor turns needed for successful TCB verification & HMAC receipt signing!
    assert state["executor_dispatch_turns"] == 3
    assert state["executor_incident_turns"] >= 1
    assert any("cluster-alpha-skill" in p and str(ref_dir) in p for p in state["dispatch_prompts"])
    assert any("INFRA_FAULT" in p and "Xid" in p for p in state["incident_prompts"])

    # OpsMemory captured both JOB_SUBMITTED env_quirks and INFRA_FAULT bad_nodes quarantine!
    assert wf.ops_memory.active_excluded_nodes("site_alpha") == ["gpu-node-09"]
    assert any(q["key"] == "keepalive_timeout" for q in wf.ops_memory.quirks_for_site("site_alpha"))

    # TCB signed a valid HMAC BenchReceipt for opt-ef!
    receipt_path = ws / "receipts" / "opt-ef.json"
    assert receipt_path.is_file()
    receipt = read_receipt_json(receipt_path)
    assert isinstance(receipt, BenchReceipt)
    assert receipt.provenance_ok is True
    assert wf._receipt_hmac_key is not None
    assert verify_receipt_digest(receipt, hmac_key=wf._receipt_hmac_key) is True

    # Optimizer attempts were NOT deducted by the INFRA_FAULT failure!
    final_graph = PerfGraph.load(ws / "graph.yaml")
    assert final_graph.by_id()["opt-ef"].attempts == 1
    assert final_graph.by_id()["land-ef"].status == "done"
    assert final_graph.by_id()["ms-ef"].status == "done"
    assert os.path.isfile(ws / "optimization_report.md")


def test_inspect_collected_outputs_reads_sibling_compute_env_and_skips_infra_keys(
    tmp_path: Path,
) -> None:
    """Compute-node sibling config/gang_common_env.sh supplies real runtime env; infra cache keys are not locked."""
    run_dir = tmp_path / "run_gang_1"
    out_dir = run_dir / "out"
    cfg_dir = run_dir / "config"
    out_dir.mkdir(parents=True)
    cfg_dir.mkdir(parents=True)

    _write_aiperf_summary(
        out_dir / "points" / "pt1" / "profile_export_aiperf.json", x_value=94.0, y_value=84300.0
    )
    # Per-instance provenance_*.json must NOT pollute raw_result_paths.
    (out_dir / "provenance_ctx_0.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    (out_dir / "provenance.json").write_text(
        json.dumps(
            {
                "ok": True,
                "expected_commit_sha": COMMIT_A,
                "staged_commit_sha": COMMIT_A,
                "origin": "/stage/tensorrt_llm/__init__.py",
                "repo_dir": "/stage",
            }
        ),
        encoding="utf-8",
    )
    (cfg_dir / "gang_common_env.sh").write_text(
        "export TRTLLM_MODELING_V2=require\nexport TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1.772\n",
        encoding="utf-8",
    )

    spec = build_run_spec(
        run_id="req-gang-1",
        task_id="scout-gang",
        expected_commit_sha=COMMIT_A,
        config_payload={"tensor_parallel_size": 8},
        scenario_sha1=SCENARIO_SHA1,
        exec_recipe_id="distilled_nvl72_gang_py_rsh",
        expected_gpus=16,
        deployment="disagg",
        locked_env={
            "TRTLLM_MODELING_V2": "require",
            "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS": "1.772",
            "TRITON_CACHE_DIR": "/shared/cache/triton",
            "UCX_TLS": "cuda_ipc,cuda_copy,sm,self,tcp",
            "CUDA_DEVICE_MAX_CONNECTIONS": "8",
        },
    )
    res = inspect_collected_outputs(out_dir, run_spec=spec)
    assert res["provenance_ok"] is True
    assert res["tcb_ok"] is True
    assert res["violations"] == []
    assert len(res["raw_result_paths"]) == 1
    assert res["raw_result_paths"][0].endswith("profile_export_aiperf.json")

    # Partial inline provenance["env"] (e.g. outer shell missing gang_common_env.sh vars)
    # fills ONLY missing keys from gang_common_env.sh without overriding tampered inline keys!
    (cfg_dir / "gang_common_env.sh").write_text(
        "export TRTLLM_MODELING_V2=require\nexport TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1.772\n",
        encoding="utf-8",
    )
    (out_dir / "provenance.json").write_text(
        json.dumps(
            {
                "ok": True,
                "commit_sha": COMMIT_A,
                "env": {"TRTLLM_MODELING_V2": "require"},
            }
        ),
        encoding="utf-8",
    )
    partial_ok = inspect_collected_outputs(out_dir, run_spec=spec)
    assert partial_ok["provenance_ok"] is True
    assert partial_ok["tcb_ok"] is True
    assert partial_ok["violations"] == []

    # Inline tampered key STILL fails even if gang_common_env.sh has the expected value!
    (out_dir / "provenance.json").write_text(
        json.dumps(
            {
                "ok": True,
                "commit_sha": COMMIT_A,
                "env": {"TRTLLM_MODELING_V2": "off"},
            }
        ),
        encoding="utf-8",
    )
    tampered_inline = inspect_collected_outputs(out_dir, run_spec=spec)
    assert tampered_inline["provenance_ok"] is False
    assert any("TRTLLM_MODELING_V2" in v for v in tampered_inline["violations"])

    # Tampered fairness env key in gang_common_env.sh MUST still be rejected!
    (out_dir / "provenance.json").write_text(
        json.dumps({"ok": True, "staged_commit_sha": COMMIT_A}),
        encoding="utf-8",
    )
    (cfg_dir / "gang_common_env.sh").write_text(
        "export TRTLLM_MODELING_V2=require\nexport TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=9.999\n",
        encoding="utf-8",
    )
    bad = inspect_collected_outputs(out_dir, run_spec=spec)
    assert bad["provenance_ok"] is False
    assert any("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS" in v for v in bad["violations"])


def test_per_recipe_id_baseline_no_cross_deployment_drift_and_done_sh_env_fallback(
    tmp_path: Path,
) -> None:
    """Disagg followed by Agg must not trip recipe_drifted, and 1N done/<job>.sh supplies compute env."""
    ws = tmp_path / "ws_recipe"
    ops = OpsMemoryStore(ws / "ops_memory")
    spool = tmp_path / "spool"
    (spool / "done").mkdir(parents=True)

    dispatched: list[RunRequest] = []

    def _dispatch(req: RunRequest) -> ExecutorJobHandle:
        dispatched.append(req)
        jid = req.request_id
        return ExecutorJobHandle(
            job_id=jid,
            watch_path=str(spool / "done" / f"{jid}.rc"),
            out_dir=req.out_dir,
            site_id="site_a",
            exec_recipe_id=req.run_spec.exec_recipe_id if req.run_spec else "",
            exec_recipe_sha1=req.run_spec.exec_recipe_sha1 if req.run_spec else "",
        )

    exec_bridge = AgentDrivenExecutor(
        workspace=ws,
        ops_memory=ops,
        dispatch_fn=_dispatch,
        site_specs={"site_a": {"gpus_per_node": 4, "max_nodes": 8, "spool_dir": str(spool)}},
    )
    runner_dir = tmp_path / "runner"
    runner_dir.mkdir()
    base_cfg = tmp_path / "base.yaml"
    base_cfg.write_text("tensor_parallel_size: 4\n", encoding="utf-8")

    # 1. First submit a 16-GPU Disagg run -> latches distilled_nvl72_gang_py_rsh baseline.
    disagg_out = ws / "disagg_out"
    d_meta = exec_bridge.submit_sweep_plan(
        PerfTask(id="scout-disagg", kind="frontier_scout", goal="disagg"),
        sweep_points=[{"point_id": "p_disagg", "concurrency": 280, "gpus": 16}],
        runner_dir=runner_dir,
        out_dir=disagg_out,
        base_config_path=base_cfg,
        deployment="disagg",
        disagg_spec={"ctx_instances": 2, "gen_instances": 1},
        gpus=16,
        commit_sha=COMMIT_A,
    )
    assert d_meta["exec_recipe_id"] == "distilled_nvl72_gang_py_rsh"

    # 2. Next submit a 4-GPU 1N Agg run -> uses distilled_single_node_spool (distinct recipe_id!).
    agg_out = ws / "agg_out"
    a_meta = exec_bridge.submit_sweep_plan(
        PerfTask(id="scout-agg-4g", kind="frontier_scout", goal="agg"),
        sweep_points=[{"point_id": "p_agg", "concurrency": 12, "gpus": 4}],
        runner_dir=runner_dir,
        out_dir=agg_out,
        base_config_path=base_cfg,
        deployment="agg",
        gpus=4,
        commit_sha=COMMIT_A,
        extra_env={"TRTLLM_MODELING_V2": "require"},
    )
    assert a_meta["exec_recipe_id"] == "distilled_single_node_spool"

    # 3. 8-GPU 2N Agg on 4-GPU/node site cleanly maps to multi-node Gang recipe!
    agg8_out = ws / "agg8_out"
    a8_meta = exec_bridge.submit_sweep_plan(
        PerfTask(id="scout-agg-8g", kind="frontier_scout", goal="agg8"),
        sweep_points=[{"point_id": "p_agg8", "concurrency": 4, "gpus": 8}],
        runner_dir=runner_dir,
        out_dir=agg8_out,
        base_config_path=base_cfg,
        deployment="agg",
        gpus=8,
        commit_sha=COMMIT_A,
    )
    assert a8_meta["exec_recipe_id"] == "distilled_nvl72_gang_py_rsh"

    # 4. Complete the 4G Agg run with 5-key provenance.json + archived done/<job>.sh ->
    #    passes TCB with ZERO cross-deployment recipe_drifted false positive!
    _write_aiperf_summary(agg_out / "profile_export_aiperf.json", x_value=181.9, y_value=15463.4)
    (agg_out / "provenance.json").write_text(
        json.dumps({"ok": True, "staged_commit_sha": COMMIT_A}),
        encoding="utf-8",
    )
    (spool / "done" / f"{a_meta['job_id']}.sh").write_text(
        "#!/bin/bash\nexport TRTLLM_MODELING_V2=require\n",
        encoding="utf-8",
    )
    (spool / "done" / f"{a_meta['job_id']}.rc").write_text("0\n", encoding="utf-8")

    collected = exec_bridge.collect_sweep_plan(a_meta, rc=0)
    assert collected["provenance_ok"] is True
    assert collected["ok"] is True
    assert collected["tcb_verification"]["ok"] is True
    assert collected["recipe_drifted"] is False
    assert collected["tcb_verification"]["violations"] == []


def test_paired_ab_run_request_arm_partitioning_and_control_provenance_tcb(
    tmp_path: Path,
) -> None:
    """paired_ab freezes baseline+candidate configs, partitions arm outputs, and enforces control provenance."""
    ws = tmp_path / "ws_ab"
    ops = OpsMemoryStore(ws / "ops_memory")
    spool = tmp_path / "spool"
    (spool / "done").mkdir(parents=True)

    dispatched: list[RunRequest] = []

    def _dispatch(req: RunRequest) -> ExecutorJobHandle:
        dispatched.append(req)
        jid = req.request_id
        return ExecutorJobHandle(
            job_id=jid,
            watch_path=str(spool / "done" / f"{jid}.rc"),
            out_dir=req.out_dir,
            site_id="site_a",
            exec_recipe_id=req.run_spec.exec_recipe_id if req.run_spec else "",
            exec_recipe_sha1=req.run_spec.exec_recipe_sha1 if req.run_spec else "",
        )

    exec_bridge = AgentDrivenExecutor(
        workspace=ws,
        ops_memory=ops,
        dispatch_fn=_dispatch,
        site_specs={"site_a": {"gpus_per_node": 4, "max_nodes": 8, "spool_dir": str(spool)}},
    )
    runner_dir = tmp_path / "runner"
    runner_dir.mkdir()
    base_cfg = tmp_path / "base.yaml"
    base_cfg.write_text("tensor_parallel_size: 8\nmax_batch_size: 8\n", encoding="utf-8")
    overlay_cfg = tmp_path / "candidate_overlay.yaml"
    overlay_cfg.write_text(
        yaml.safe_dump(
            {
                "serving_config_patch": {"max_batch_size": 16},
                "env": {"TRTLLM_TEST_CAND": "1"},
            }
        ),
        encoding="utf-8",
    )

    ab_out = ws / "ab_out"
    meta = exec_bridge.submit_bench_candidate(
        PerfTask(id="opt-ab", kind="verify_and_land", goal="paired ab"),
        commit_sha=COMMIT_A,
        runner_dir=runner_dir,
        out_dir=ab_out,
        overlay_path=overlay_cfg,
        base_config_path=base_cfg,
        repo_path=tmp_path / "cand_wt",
        baseline_commit_sha=COMMIT_B,
        baseline_repo_path=tmp_path / "main_repo",
        paired_ab=True,
        paired_ab_rounds=1,
        gpus=8,
        concurrency=4,
        point_id="agg_tp8_c4",
        regime="ull_low_conc",
    )
    assert len(dispatched) == 1
    req = dispatched[0]
    assert req.phase == "ab_sanity"
    assert req.baseline_commit_sha == COMMIT_B
    assert req.baseline_repo_path == str(tmp_path / "main_repo")
    assert req.paired_ab_rounds == 1
    assert req.baseline_serving_config_path
    assert Path(req.baseline_serving_config_path).is_file()
    assert RunRequest.read_json(ab_out / RUN_REQUEST_FILENAME) == req

    # Baseline config MUST NOT contain candidate's overlay patch; canonical config MUST!
    base_written = yaml.safe_load(
        Path(req.baseline_serving_config_path).read_text(encoding="utf-8")
    )
    cand_written = yaml.safe_load(
        Path(req.canonical_serving_config_path).read_text(encoding="utf-8")
    )
    assert base_written["max_batch_size"] == 8
    assert cand_written["max_batch_size"] == 16

    # Populate paired A/B arm outputs + valid candidate & control provenance.
    ctrl_json = _write_aiperf_summary(
        ab_out / "control" / "round_0" / "bench" / "profile_export_aiperf.json",
        x_value=425.0,
        y_value=4500.0,
    )
    cand_json = _write_aiperf_summary(
        ab_out / "candidate" / "round_0" / "bench" / "profile_export_aiperf.json",
        x_value=436.0,
        y_value=4495.0,
    )
    assert req.run_spec is not None
    (ab_out / "provenance.json").write_text(
        json.dumps(
            {
                "ok": True,
                "commit_sha": COMMIT_A,
                "config_sha256": req.run_spec.expected_config_sha256,
                "nonce": req.run_spec.nonce,
                "exec_recipe_sha1": req.run_spec.exec_recipe_sha1,
                "actual_gpus": 8,
                "env": {"TRTLLM_TEST_CAND": "1"},
            }
        ),
        encoding="utf-8",
    )
    (ab_out / "control_provenance.json").write_text(
        json.dumps({"ok": True, "commit_sha": COMMIT_B}),
        encoding="utf-8",
    )
    (spool / "done" / f"{meta['job_id']}.rc").write_text("0\n", encoding="utf-8")

    collected = exec_bridge.collect_bench_candidate(meta, rc=0)
    assert collected["ok"] is True
    assert collected["provenance_ok"] is True
    assert collected["control_output_paths"] == [str(ctrl_json)]
    assert collected["candidate_output_paths"] == [str(cand_json)]
    # raw_result_paths must contain ONLY candidate outputs (never control)!
    assert collected["raw_result_paths"] == [str(cand_json)]

    # Tampered control provenance (e.g. running candidate commit as control!) MUST be rejected!
    (ab_out / "control_provenance.json").write_text(
        json.dumps({"ok": True, "commit_sha": COMMIT_A}),
        encoding="utf-8",
    )
    bad_ctrl = inspect_collected_outputs(
        ab_out, run_spec=req.run_spec, expected_baseline_commit_sha=COMMIT_B
    )
    assert bad_ctrl["tcb_ok"] is False
    assert bad_ctrl["provenance_ok"] is False
    assert any("control_provenance commit mismatch" in v for v in bad_ctrl["violations"])

    # Missing control_provenance.json when control outputs exist MUST also be rejected!
    (ab_out / "control_provenance.json").unlink()
    missing_ctrl = inspect_collected_outputs(
        ab_out, run_spec=req.run_spec, expected_baseline_commit_sha=COMMIT_B
    )
    assert missing_ctrl["tcb_ok"] is False
    assert any("control_provenance.json" in v for v in missing_ctrl["violations"])


def test_workflow_async_paired_ab_passes_baseline_sha_and_upgrades_legacy_single_arm(
    tmp_path: Path,
) -> None:
    """Async gray-zone escalates with baseline_commit_sha and upgrades legacy single-arm ab_sanity once."""
    from agent_flow.workflows.perf_optimize_v2.run.workflow import PerfOptimizeV2Workflow

    repo = _make_signed_repo(tmp_path)
    base_head = _git(repo, "rev-parse", "HEAD")
    spool = tmp_path / "spool_ab_wf"
    (spool / "done").mkdir(parents=True)
    ws = tmp_path / "ws_ab_wf"
    site_yaml, _, task_yaml = _write_site_and_task(tmp_path, repo, spool_a=spool)
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    submitted: list[dict[str, Any]] = []

    def _submit_bench(**kwargs: Any) -> dict[str, Any]:
        idx = len(submitted) + 1
        jid = f"ab-job-{idx}"
        rec = {
            "job_id": jid,
            "spool": str(spool),
            "paired_ab": bool(kwargs.get("paired_ab")),
            "baseline_commit_sha": str(kwargs.get("baseline_commit_sha") or ""),
            "baseline_repo_path": str(kwargs.get("baseline_repo_path") or ""),
        }
        submitted.append(rec)
        (spool / "done" / f"{jid}.rc").write_text("0\n", encoding="utf-8")
        return {"job_id": jid, "spool": str(spool)}

    single_json = _write_aiperf_summary(tmp_path / "single.json", x_value=433.5, y_value=4495.0)
    ctrl_json = _write_aiperf_summary(tmp_path / "ctrl.json", x_value=425.0, y_value=4500.0)
    cand_json = _write_aiperf_summary(tmp_path / "cand.json", x_value=435.5, y_value=4498.0)

    def _collect_bench(meta: Mapping[str, Any], *, rc: int | None = None) -> dict[str, Any]:
        jid = str(meta.get("job_id") or "")
        if jid in ("ab-job-1", "legacy-ab-0"):
            return {
                "ok": True,
                "rc": 0,
                "provenance_ok": True,
                "raw_result_paths": [str(single_json)],
                "point_id": "agg_tp8_c4",
                "regime": "ull_low_conc",
                "gpus": 8,
                "concurrency": 4,
                "logits_check_ok": True,
            }
        return {
            "ok": True,
            "rc": 0,
            "provenance_ok": True,
            "control_output_paths": [str(ctrl_json)],
            "candidate_output_paths": [str(cand_json)],
            "raw_result_paths": [str(cand_json)],
            "point_id": "agg_tp8_c4",
            "regime": "ull_low_conc",
            "gpus": 8,
            "concurrency": 4,
            "logits_check_ok": True,
        }

    from types import SimpleNamespace

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=_FakeDevinBackend(lambda _m, _p: "ok"),
        spool_executor=SimpleNamespace(
            submit_bench_candidate=_submit_bench,
            collect_bench_candidate=_collect_bench,
        ),
        enable_challenger=False,
    )
    wf.preflight()
    wf.blackboard.save_frontier(
        FrontierState(
            version=1,
            commit_sha=base_head,
            points=[
                OperatingPoint(
                    id="agg_tp8_c4",
                    regime="ull_low_conc",
                    deployment="agg",
                    topology="agg_tp8",
                    gpus=8,
                    concurrency=4,
                    config_hash="base01",
                    x_value=425.0,
                    y_value=4500.0,
                    status="verified",
                )
            ],
            pareto_front_ids=["agg_tp8_c4"],
        )
    )
    assert wf.integrator is not None
    wt = wf.integrator.open("opt-x-win")
    (wt / "models" / "fast_op.py").write_text(
        "def run_op(x):\n    return x * 5\n", encoding="utf-8"
    )
    _git(wt, "add", "models/fast_op.py")
    _git(wt, "commit", "-s", "-m", "x interactivity win")
    tip_sha = _git(wt, "rev-parse", "HEAD")

    # Simulate legacy in-flight single-arm paired_ab job finishing in gray zone -> upgrades ONCE!
    legacy_task = PerfTask(
        id="land-x-win", kind="verify_and_land", goal="land", ref="opt-x-win", gpus=8
    )
    (spool / "done" / "legacy-ab-0.rc").write_text("0\n", encoding="utf-8")
    wf._suspend_async_job(
        legacy_task,
        phase="verify_and_land",
        meta={"job_id": "legacy-ab-0", "spool": str(spool)},
        raw_submit={"job_id": "legacy-ab-0", "spool": str(spool)},
        context={
            "target_task_id": "opt-x-win",
            "branch": wf.integrator.branch("opt-x-win"),
            "commit_sha": tip_sha,
            "stage": "paired_ab",
        },
        summary_prefix="legacy single-arm ab_sanity",
    )
    saved_legacy = wf._read_async_job(legacy_task.id)
    assert saved_legacy is not None
    waiting, receipt1, _ = wf._collect_async_bench_candidate(
        legacy_task, saved_legacy, job_rc=0, poll_verified=True
    )
    assert waiting is not None and waiting.decision == "WAITING_JOB"
    assert receipt1 is None
    assert len(submitted) == 1
    assert submitted[0]["paired_ab"] is True
    assert submitted[0]["baseline_commit_sha"] == base_head
    assert submitted[0]["baseline_repo_path"] == str(repo)

    # Now collect the real paired A/B job -> 2D Pareto WIN on +2.47% x / -0.04% y!
    wf._suspend_async_job(
        legacy_task,
        phase="verify_and_land",
        meta={"job_id": "real-ab-2", "spool": str(spool)},
        raw_submit={"job_id": "real-ab-2", "spool": str(spool)},
        context={
            "target_task_id": "opt-x-win",
            "branch": wf.integrator.branch("opt-x-win"),
            "commit_sha": tip_sha,
            "stage": "paired_ab",
            "paired_ab_with_control": True,
        },
        summary_prefix="real paired-ab",
    )
    (spool / "done" / "real-ab-2.rc").write_text("0\n", encoding="utf-8")
    saved_real = wf._read_async_job(legacy_task.id)
    assert saved_real is not None
    waiting2, receipt2, _ = wf._collect_async_bench_candidate(
        legacy_task, saved_real, job_rc=0, poll_verified=True
    )
    assert waiting2 is None
    assert receipt2 is not None
    assert receipt2.evidence_kind == "paired_ab"
    assert receipt2.verdict == "WIN"
    assert receipt2.provenance_ok is True

    # Guard against infinite re-dispatch: once paired_ab_with_control=True, empty control does NOT loop!
    wf._suspend_async_job(
        legacy_task,
        phase="verify_and_land",
        meta={"job_id": "legacy-ab-0", "spool": str(spool)},
        raw_submit={"job_id": "legacy-ab-0", "spool": str(spool)},
        context={
            "target_task_id": "opt-x-win",
            "branch": wf.integrator.branch("opt-x-win"),
            "commit_sha": tip_sha,
            "stage": "paired_ab",
            "paired_ab_with_control": True,
        },
        summary_prefix="paired-ab guard check",
    )
    saved_guard = wf._read_async_job(legacy_task.id)
    assert saved_guard is not None
    waiting3, receipt3, _ = wf._collect_async_bench_candidate(
        legacy_task, saved_guard, job_rc=0, poll_verified=True
    )
    assert waiting3 is None
    assert len(submitted) == 1
    assert receipt3 is not None and receipt3.verdict == "NEED_PAIRED_AB"


def test_dev_job_run_request_validation_and_agent_driven_submit(tmp_path: Path) -> None:
    """submit_dev_job rejects site leaks and passes cluster-agnostic dev_job RunRequests to dispatch_fn."""
    ws = tmp_path / "ws_dev_job"
    wt = tmp_path / "worktree"
    wt.mkdir(parents=True)
    req_dir = ws / "tasks" / "opt-dev" / "dev_jobs" / "ut"
    req_dir.mkdir(parents=True)
    req_path = req_dir / "run_request.json"
    out_dir = req_dir / "out"
    spool_b = tmp_path / "spool_b"
    spool_b.mkdir()
    watch_file = spool_b / "done" / "dev-opt-dev-123456.rc"

    dispatched: list[RunRequest] = []

    def _dispatch(req: RunRequest) -> ExecutorJobHandle:
        dispatched.append(req)
        return ExecutorJobHandle(
            job_id="dev-opt-dev-123456",
            watch_path=str(watch_file),
            site_id="site-b",
            slurm_job_id="998877",
            spool=str(spool_b),
            out_dir=req.out_dir,
        )

    ops = OpsMemoryStore(ws / "ops_memory")
    agent_exec = AgentDrivenExecutor(
        workspace=ws,
        ops_memory=ops,
        dispatch_fn=_dispatch,
        site_config_paths=(str(tmp_path / "site-a.yaml"),),
    )
    task = PerfTask(id="opt-dev", kind="optimize", goal="verify kernel", gpus=1)

    # 1. Valid cluster-agnostic dev_job request dispatches cleanly and returns normalized metadata.
    req_path.write_text(
        json.dumps(
            {
                "phase": "dev_job",
                "job_name": "ut-fast-op",
                "command": "pytest -q tests/test_fast_op.py",
                "gpus": 2,
                "nodes": 1,
                "wall_s": 1800,
                "disk_tier": True,
                "env": {"TORCH_COMPILE_DEBUG": "0"},
                "out_dir": str(out_dir),
                "artifact_paths": ["report.json"],
            }
        ),
        encoding="utf-8",
    )
    res = agent_exec.submit_dev_job(
        task,
        req_path,
        repo_path=wt,
        commit_sha="deadbeef1234",
    )
    assert len(dispatched) == 1
    req = dispatched[0]
    assert req.phase == "dev_job"
    assert req.task_id == "opt-dev"
    assert req.command == "pytest -q tests/test_fast_op.py"
    assert req.gpus == 2
    assert req.nodes == 1
    assert req.wall_s == 1800
    assert req.disk_tier is True
    assert req.repo_path == str(wt)
    assert req.commit_sha == "deadbeef1234"
    assert req.out_dir == str(out_dir.resolve())
    assert req.env == {"TORCH_COMPILE_DEBUG": "0"}
    assert req.artifact_paths == ("report.json",)
    assert req.executor_job_path == str((out_dir / "executor_job.json").resolve())
    assert res["job_id"] == "dev-opt-dev-123456"
    assert res["watch_path"] == str(watch_file)
    assert res["site_id"] == "site-b"
    assert res["slurm_job_id"] == "998877"
    assert res["spool"] == str(spool_b)
    assert res["out_dir"] == str(out_dir.resolve())
    assert res["request_path"] == str(req_path.resolve())

    # 2. Cluster-specific infra keys are strictly forbidden in Optimizer dev_job requests.
    for forbidden_key, forbidden_val in (
        ("site", "site-a"),
        ("site_id", "site-a"),
        ("spool", "/mnt/site-a/spools/main"),
        ("spool_dir", "/mnt/site-a/spools/main"),
        ("slurm_job_id", "12345"),
        ("partition", "batch"),
    ):
        bad_path = req_dir / f"bad_{forbidden_key}.json"
        bad_path.write_text(
            json.dumps(
                {
                    "phase": "dev_job",
                    "command": "echo hi",
                    "gpus": 1,
                    forbidden_key: forbidden_val,
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="cluster-agnostic"):
            agent_exec.submit_dev_job(task, bad_path, repo_path=wt)

    # 3. Missing/empty command or wrong phase fails validation without invoking dispatch_fn.
    empty_cmd = req_dir / "empty_cmd.json"
    empty_cmd.write_text(
        json.dumps({"phase": "dev_job", "command": "   ", "gpus": 1}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="command"):
        agent_exec.submit_dev_job(task, empty_cmd, repo_path=wt)

    wrong_phase = req_dir / "wrong_phase.json"
    wrong_phase.write_text(
        json.dumps({"phase": "bench", "command": "echo hi", "gpus": 1}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="dev_job"):
        agent_exec.submit_dev_job(task, wrong_phase, repo_path=wt)
    assert len(dispatched) == 1

    # 4. rebind_job updates in-memory tracking cleanly.
    new_watch = spool_b / "done" / "dev-opt-dev-999999.rc"
    rebound = agent_exec.rebind_job(
        "dev-opt-dev-123456",
        {"job_id": "dev-opt-dev-999999", "watch_path": str(new_watch), "site_id": "site-c"},
    )
    assert rebound["job_id"] == "dev-opt-dev-999999"
    assert rebound["watch_path"] == str(new_watch)
    assert rebound["site_id"] == "site-c"

    # 5. Errors raised inside dispatch_fn (even ValueError/FileNotFoundError) wrap as
    # ExecutorDispatchError (not InvalidRunRequestError / ValueError).
    from agent_flow.workflows.perf_optimize_v2.execution.executor_bridge import (
        ExecutorDispatchError,
        InvalidRunRequestError,
    )

    with pytest.raises(InvalidRunRequestError):
        agent_exec.submit_dev_job(task, wrong_phase, repo_path=wt)

    def _failing_dispatch(_req: RunRequest) -> ExecutorJobHandle:
        raise ValueError("simulated executor decision validation error")

    failing_exec = AgentDrivenExecutor(
        workspace=ws,
        ops_memory=ops,
        dispatch_fn=_failing_dispatch,
    )
    with pytest.raises(ExecutorDispatchError, match="simulated executor decision validation error"):
        failing_exec.submit_dev_job(task, req_path, repo_path=wt, commit_sha="deadbeef1234")


def test_probe_job_progress_pending_running_done_and_activity_mtime(tmp_path: Path) -> None:
    """AgentDrivenExecutor.probe_job_progress tracks pending/running states and latest log/output mtime."""
    import os

    ws = tmp_path / "ws_probe"
    ws.mkdir()
    spool = tmp_path / "spool"
    for sub in ("pending", "running", "done", "logs"):
        (spool / sub).mkdir(parents=True)
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    job_id = "dev-opt-1-abcdef"
    watch = spool / "done" / f"{job_id}.rc"
    task = PerfTask(
        id="opt-1",
        kind="optimize",
        goal="probe progress",
        waiting_job_id=job_id,
        waiting_spool=str(spool),
        waiting_watch_path=str(watch),
        waiting_site_id="site-a",
    )
    ops = OpsMemoryStore(ws / "ops_memory")
    agent_exec = AgentDrivenExecutor(
        workspace=ws,
        ops_memory=ops,
        dispatch_fn=lambda req: ExecutorJobHandle(job_id=job_id, watch_path=str(watch)),
    )
    agent_exec.rebind_job(
        job_id,
        {
            "job_id": job_id,
            "watch_path": str(watch),
            "spool": str(spool),
            "out_dir": str(out_dir),
            "site_id": "site-a",
        },
    )

    # Unknown before any spool files exist.
    snap0 = agent_exec.probe_job_progress(task, job_id, str(spool))
    assert snap0["state"] == "unknown"
    assert snap0["latest_activity_epoch"] is None

    # Pending script present -> pending with no activity yet.
    pend_script = spool / "pending" / f"{job_id}.sh"
    pend_script.write_text("#!/bin/bash\n", encoding="utf-8")
    snap1 = agent_exec.probe_job_progress(task, job_id, str(spool))
    assert snap1["state"] == "pending"
    assert snap1["idle_for_s"] is None

    # Running script + log file + newer out_dir artifact -> running, latest_activity_epoch tracks newest.
    pend_script.unlink()
    run_script = spool / "running" / f"{job_id}.sh"
    run_script.write_text("#!/bin/bash\n", encoding="utf-8")
    log_file = spool / "logs" / f"{job_id}.log"
    log_file.write_text("step 1\n", encoding="utf-8")
    out_file = out_dir / "progress.json"
    out_file.write_text('{"step": 2}\n', encoding="utf-8")
    now_ts = time.time()
    os.utime(run_script, (now_ts - 120, now_ts - 120))
    os.utime(log_file, (now_ts - 50, now_ts - 50))
    os.utime(out_file, (now_ts - 5, now_ts - 5))

    snap2 = agent_exec.probe_job_progress(task, job_id, str(spool))
    assert snap2["state"] == "running"
    assert snap2["log_path"] == str(log_file)
    assert snap2["latest_activity_epoch"] is not None
    assert abs(float(snap2["latest_activity_epoch"]) - (now_ts - 5)) < 2.0
    assert snap2["idle_for_s"] is not None and float(snap2["idle_for_s"]) < 10.0

    # Stale running script + stale log + stale out file -> large idle_for_s triggers stall checks.
    os.utime(out_file, (now_ts - 300, now_ts - 300))
    os.utime(log_file, (now_ts - 300, now_ts - 300))
    os.utime(run_script, (now_ts - 300, now_ts - 300))
    snap3 = agent_exec.probe_job_progress(task, job_id, str(spool))
    assert snap3["state"] == "running"
    assert snap3["idle_for_s"] is not None and float(snap3["idle_for_s"]) >= 290.0


def test_inspect_collected_outputs_direct_stats_known_subdirs_bypassing_stale_rglob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct-stat of standard subdirs recovers candidate/ and l1/ even when root rglob is stale."""
    out_dir = tmp_path / "ab_out"
    ctrl_json = _write_aiperf_summary(
        out_dir / "control" / "profile_export_aiperf.json", x_value=103.1, y_value=113907.4
    )
    cand_json = _write_aiperf_summary(
        out_dir / "candidate" / "profile_export_aiperf.json", x_value=106.5, y_value=109217.9
    )
    l1_json = out_dir / "l1" / "l1_logits_check.json"
    l1_json.parent.mkdir(parents=True, exist_ok=True)
    l1_json.write_text(json.dumps({"ok": True}), encoding="utf-8")
    (out_dir / "provenance.json").write_text(
        json.dumps({"ok": True, "commit_sha": COMMIT_A}), encoding="utf-8"
    )
    (out_dir / "control_provenance.json").write_text(
        json.dumps({"ok": True, "commit_sha": COMMIT_B}), encoding="utf-8"
    )

    real_rglob = Path.rglob

    def _stale_root_rglob(self: Path, pattern: str):
        # Simulate stale SSHFS readdir(out/) that only returns control/ + control_provenance.json
        # and misses newly created candidate/ and l1/ directories.
        if self == out_dir:
            return iter([ctrl_json, out_dir / "control_provenance.json"])
        return real_rglob(self, pattern)

    monkeypatch.setattr(Path, "rglob", _stale_root_rglob)

    inspected = inspect_collected_outputs(out_dir, expected_baseline_commit_sha=COMMIT_B)
    assert inspected["provenance_ok"] is True
    assert inspected["control_output_paths"] == [str(ctrl_json)]
    assert inspected["candidate_output_paths"] == [str(cand_json)]
    assert inspected["raw_result_paths"] == [str(cand_json)]
    assert inspected["logits_result_path"] == str(l1_json)


def test_collect_run_settles_delayed_outputs_and_marks_empty_rc0_not_ok(tmp_path: Path) -> None:
    """_collect_run retries while FUSE/SSHFS outputs settle and never returns ok=True on empty rc=0."""
    import threading

    ws = tmp_path / "ws_settle"
    ops = OpsMemoryStore(ws / "ops_memory")
    spool = tmp_path / "spool"
    (spool / "done").mkdir(parents=True)

    def _dispatch(req: RunRequest) -> ExecutorJobHandle:
        jid = req.request_id
        return ExecutorJobHandle(
            job_id=jid,
            watch_path=str(spool / "done" / f"{jid}.rc"),
            out_dir=req.out_dir,
            site_id="site_a",
            exec_recipe_id=req.run_spec.exec_recipe_id if req.run_spec else "",
            exec_recipe_sha1=req.run_spec.exec_recipe_sha1 if req.run_spec else "",
        )

    exec_bridge = AgentDrivenExecutor(
        workspace=ws,
        ops_memory=ops,
        dispatch_fn=_dispatch,
        output_settle_timeout_s=1.0,
        output_settle_poll_s=0.02,
    )

    # 1. Delayed paired A/B candidate arm appears during settle window -> collected cleanly with ok=True.
    ab_out = ws / "tasks" / "opt-settle" / "bench" / "paired_ab"
    meta = exec_bridge.submit_bench_candidate(
        PerfTask(id="opt-settle", kind="verify_and_land", goal="settle"),
        commit_sha=COMMIT_A,
        baseline_commit_sha=COMMIT_B,
        paired_ab=True,
        runner_dir=ws / "runner",
        out_dir=ab_out,
        gpus=8,
    )
    req = RunRequest.read_json(Path(meta["request_path"]))
    assert req.run_spec is not None
    ctrl_json = _write_aiperf_summary(
        ab_out / "control" / "profile_export_aiperf.json", x_value=103.1, y_value=113907.4
    )
    (ab_out / "control_provenance.json").write_text(
        json.dumps({"ok": True, "commit_sha": COMMIT_B}), encoding="utf-8"
    )
    (ab_out / "provenance.json").write_text(
        json.dumps(
            {
                "ok": True,
                "commit_sha": COMMIT_A,
                "config_sha256": req.run_spec.expected_config_sha256,
                "nonce": req.run_spec.nonce,
                "exec_recipe_sha1": req.run_spec.exec_recipe_sha1,
                "actual_gpus": 8,
                "env": dict(req.run_spec.locked_env),
            }
        ),
        encoding="utf-8",
    )
    (spool / "done" / f"{meta['job_id']}.rc").write_text("0\n", encoding="utf-8")

    cand_target = ab_out / "candidate" / "profile_export_aiperf.json"

    def _delayed_write() -> None:
        time.sleep(0.08)
        _write_aiperf_summary(cand_target, x_value=106.5, y_value=115000.0)

    writer = threading.Thread(target=_delayed_write, daemon=True)
    writer.start()
    collected = exec_bridge.collect_bench_candidate(meta, rc=0)
    writer.join(timeout=2.0)

    assert collected["ok"] is True
    assert collected["provenance_ok"] is True
    assert collected["control_output_paths"] == [str(ctrl_json)]
    assert collected["candidate_output_paths"] == [str(cand_target)]
    assert collected["raw_result_paths"] == [str(cand_target)]

    # 2. Permanently missing candidate arm on paired A/B rc=0 -> ok=False (provenance_ok stays True).
    fast_exec = AgentDrivenExecutor(
        workspace=ws,
        ops_memory=ops,
        dispatch_fn=_dispatch,
        output_settle_timeout_s=0.05,
        output_settle_poll_s=0.02,
    )
    ab_out_miss = ws / "tasks" / "opt-miss" / "bench" / "paired_ab"
    meta_miss = fast_exec.submit_bench_candidate(
        PerfTask(id="opt-miss", kind="verify_and_land", goal="miss"),
        commit_sha=COMMIT_A,
        baseline_commit_sha=COMMIT_B,
        paired_ab=True,
        runner_dir=ws / "runner",
        out_dir=ab_out_miss,
        gpus=8,
    )
    req_miss = RunRequest.read_json(Path(meta_miss["request_path"]))
    assert req_miss.run_spec is not None
    _write_aiperf_summary(
        ab_out_miss / "control" / "profile_export_aiperf.json", x_value=103.1, y_value=113907.4
    )
    (ab_out_miss / "control_provenance.json").write_text(
        json.dumps({"ok": True, "commit_sha": COMMIT_B}), encoding="utf-8"
    )
    (ab_out_miss / "provenance.json").write_text(
        json.dumps(
            {
                "ok": True,
                "commit_sha": COMMIT_A,
                "config_sha256": req_miss.run_spec.expected_config_sha256,
                "nonce": req_miss.run_spec.nonce,
                "exec_recipe_sha1": req_miss.run_spec.exec_recipe_sha1,
                "actual_gpus": 8,
                "env": dict(req_miss.run_spec.locked_env),
            }
        ),
        encoding="utf-8",
    )
    collected_miss = fast_exec.collect_bench_candidate(meta_miss, rc=0)
    assert collected_miss["ok"] is False
    assert collected_miss["provenance_ok"] is True
    assert collected_miss["raw_result_paths"] == []
    assert "without candidate benchmark outputs" in collected_miss["detail"]

    # 3. Single-arm bench rc=0 with zero output files -> ok=False.
    bench_out_empty = ws / "tasks" / "opt-empty" / "bench"
    meta_empty = fast_exec.submit_bench_candidate(
        PerfTask(id="opt-empty", kind="verify_and_land", goal="empty"),
        commit_sha=COMMIT_A,
        runner_dir=ws / "runner",
        out_dir=bench_out_empty,
        gpus=4,
    )
    req_empty = RunRequest.read_json(Path(meta_empty["request_path"]))
    assert req_empty.run_spec is not None
    (bench_out_empty / "provenance.json").write_text(
        json.dumps(
            {
                "ok": True,
                "commit_sha": COMMIT_A,
                "config_sha256": req_empty.run_spec.expected_config_sha256,
                "nonce": req_empty.run_spec.nonce,
                "exec_recipe_sha1": req_empty.run_spec.exec_recipe_sha1,
                "actual_gpus": 4,
                "env": dict(req_empty.run_spec.locked_env),
            }
        ),
        encoding="utf-8",
    )
    collected_empty = fast_exec.collect_bench_candidate(meta_empty, rc=0)
    assert collected_empty["ok"] is False
    assert collected_empty["provenance_ok"] is True
    assert "without benchmark output files" in collected_empty["detail"]


def test_collect_run_reads_done_json_detail_and_stderr_tail_when_rc_is_passed(
    tmp_path: Path,
) -> None:
    """_collect_run reads detail, stderr_tail, and log_path from done/<job>.json even with rc!=None."""
    ws = tmp_path / "ws_done_json"
    spool = tmp_path / "spool"
    (spool / "done").mkdir(parents=True, exist_ok=True)
    ops = OpsMemoryStore(ws / "ops_memory")
    job_id = "ab-cand-oom-1"
    watch_rc = spool / "done" / f"{job_id}.rc"
    watch_json = spool / "done" / f"{job_id}.json"
    watch_rc.write_text("1\n", encoding="utf-8")
    watch_json.write_text(
        json.dumps(
            {
                "job_id": job_id,
                "rc": 1,
                "reason": "error",
                "detail": "paired_ab failed in candidate_r0 (rc=1, node4=worker-04): cuDevicePrimaryCtxRetain failed",
                "stderr_tail": (
                    "[ctx_0.log] cuDevicePrimaryCtxRetain: CUDA_ERROR_OUT_OF_MEMORY\n"
                    "[node4.log] Daemon exit status: 1"
                ),
                "log_path": str(spool / "logs" / f"{job_id}_node4.log"),
            }
        ),
        encoding="utf-8",
    )

    def _dispatch(req: RunRequest) -> dict[str, Any]:
        return {
            "job_id": job_id,
            "site_id": "site-a",
            "watch_path": str(watch_rc),
            "spool": str(spool),
            "out_dir": req.out_dir,
        }

    agent_exec = AgentDrivenExecutor(
        workspace=ws,
        ops_memory=ops,
        dispatch_fn=_dispatch,
        output_settle_timeout_s=0.0,
    )
    out_dir = ws / "tasks" / "opt-oom" / "bench" / "paired_ab"
    meta = agent_exec.submit_bench_candidate(
        PerfTask(id="opt-oom", kind="verify_and_land", goal="paired ab oom"),
        commit_sha=COMMIT_A,
        baseline_commit_sha=COMMIT_B,
        paired_ab=True,
        runner_dir=ws / "runner",
        out_dir=out_dir,
        gpus=32,
    )
    collected = agent_exec.collect_bench_candidate(meta, rc=1)
    assert collected["ok"] is False
    assert collected["rc"] == 1
    assert "cuDevicePrimaryCtxRetain failed" in collected["detail"]
    assert "CUDA_ERROR_OUT_OF_MEMORY" in collected["stderr_tail"]
    assert "Daemon exit status: 1" in collected["stderr_tail"]
    assert collected["log_path"] == str(spool / "logs" / f"{job_id}_node4.log")


def test_rebind_job_clears_or_recovers_token_on_job_change(tmp_path: Path) -> None:
    """Rebinding to a new job_id must never retain the previous job's stale token."""
    ws = tmp_path / "ws_rebind_tok"
    ws.mkdir()
    spool_a = tmp_path / "spool_a"
    spool_b = tmp_path / "spool_b"
    for sp in (spool_a, spool_b):
        for sub in ("pending", "running", "done"):
            (sp / sub).mkdir(parents=True)

    ops = OpsMemoryStore(ws / "ops_memory")
    agent_exec = AgentDrivenExecutor(
        workspace=ws,
        ops_memory=ops,
        dispatch_fn=lambda req: ExecutorJobHandle(
            job_id="old-job-1",
            watch_path=str(spool_a / "done" / "old-job-1.rc"),
            token="old_tok_aaaa",
            site_id="site-a",
            spool=str(spool_a),
        ),
    )

    # Seed old job with old_tok_aaaa.
    agent_exec.rebind_job(
        "old-job-1",
        {
            "job_id": "old-job-1",
            "watch_path": str(spool_a / "done" / "old-job-1.rc"),
            "token": "old_tok_aaaa",
            "site_id": "site-a",
            "spool": str(spool_a),
        },
    )

    # 1. Same job_id + same watch_path without token -> preserves existing token.
    same = agent_exec.rebind_job(
        "old-job-1",
        {
            "job_id": "old-job-1",
            "watch_path": str(spool_a / "done" / "old-job-1.rc"),
            "slurm_job_id": "999",
        },
    )
    assert same["token"] == "old_tok_aaaa"

    # 2. Rebind to new job_id with omitted token and no sidecar -> clears token to ""
    #    so poll_job accepts completion instead of deadlocking on stale_token.
    watch_2 = spool_b / "done" / "new-job-2.rc"
    rebound_clear = agent_exec.rebind_job(
        "old-job-1",
        {
            "job_id": "new-job-2",
            "watch_path": str(watch_2),
            "site_id": "site-b",
            "spool": str(spool_b),
        },
    )
    assert rebound_clear["token"] == ""
    watch_2.write_text("0\n", encoding="utf-8")
    (spool_b / "done" / "new-job-2.json").write_text(
        json.dumps({"name": "new-job-2", "rc": 0, "token": "real_tok_2222"}),
        encoding="utf-8",
    )
    task = PerfTask(
        id="opt-t",
        kind="optimize",
        goal="rebind token test",
        waiting_job_id="new-job-2",
        waiting_watch_path=str(watch_2),
        waiting_site_id="site-b",
    )
    poll_res = agent_exec.poll_job(task, "new-job-2", str(spool_b))
    assert poll_res.done is True
    assert poll_res.rc == 0

    # 3. Rebind to new job_id with omitted token when pending .sh has #spool token -> recovers real token.
    (spool_b / "pending" / "new-job-3.sh").write_text(
        "#!/bin/bash\n#spool: gpus=1 token=real_tok_3333 wall=600\necho ok\n",
        encoding="utf-8",
    )
    watch_3 = spool_b / "done" / "new-job-3.rc"
    agent_exec.rebind_job(
        "new-job-2",
        {
            "job_id": "new-job-2",
            "watch_path": str(watch_2),
            "token": "stale_tok_2222",
        },
    )
    rebound_disc = agent_exec.rebind_job(
        "new-job-2",
        {
            "job_id": "new-job-3",
            "watch_path": str(watch_3),
            "site_id": "site-b",
            "spool": str(spool_b),
        },
    )
    assert rebound_disc["token"] == "real_tok_3333"

    # 4. Explicit new token takes precedence.
    watch_4 = spool_b / "done" / "new-job-4.rc"
    rebound_explicit = agent_exec.rebind_job(
        "new-job-3",
        {
            "job_id": "new-job-4",
            "watch_path": str(watch_4),
            "site_id": "site-b",
            "spool": str(spool_b),
            "token": "explicit_tok_4444",
        },
    )
    assert rebound_explicit["token"] == "explicit_tok_4444"


def test_l2_allow_topology_scoped_disagg_exempt_from_locked_env_and_provenance(
    tmp_path: Path,
) -> None:
    """L2_ALLOW_TOPOLOGY_SCOPED_DISAGG is a harness-only flag exempt from TCB locked_env checks."""
    out_dir = tmp_path / "ms_out"
    out_dir.mkdir(parents=True)
    l2_file = out_dir / "l2" / "l2_accuracy.json"
    l2_file.parent.mkdir(parents=True, exist_ok=True)
    l2_file.write_text(json.dumps({"passed": True, "gsm8k": 0.925}), encoding="utf-8")

    cfg = {"tensor_parallel_size": 8, "max_batch_size": 8}
    spec = build_run_spec(
        run_id="milestone-agg-tp8-1",
        task_id="milestone-agg-tp8",
        expected_commit_sha=COMMIT_A,
        config_payload=cfg,
        scenario_sha1=SCENARIO_SHA1,
        exec_recipe_id="distilled_nvl72_gang_py_rsh",
        expected_gpus=8,
        deployment="agg",
        locked_env={
            "TRTLLM_LOCKED_MODE": "strict",
            "L2_ALLOW_TOPOLOGY_SCOPED_DISAGG": "1",
        },
    )
    # Compute-node provenance.json captures server env (TRTLLM_LOCKED_MODE) but omits
    # the inline run_accuracy.sh flag L2_ALLOW_TOPOLOGY_SCOPED_DISAGG.
    prov_path = out_dir / "provenance.json"
    prov_path.write_text(
        json.dumps(
            {
                "ok": True,
                "commit_sha": COMMIT_A,
                "config_sha256": spec.expected_config_sha256,
                "nonce": spec.nonce,
                "actual_gpus": 8,
                "exec_recipe_sha1": spec.exec_recipe_sha1,
                "env": {"TRTLLM_LOCKED_MODE": "strict"},
            }
        ),
        encoding="utf-8",
    )
    clean = inspect_collected_outputs(
        out_dir, run_spec=spec, baseline_recipe_sha1=spec.exec_recipe_sha1
    )
    assert clean["provenance_ok"] is True
    assert clean["tcb_ok"] is True
    assert clean["violations"] == []

    # A real locked server env mismatch must still fail closed.
    prov_path.write_text(
        json.dumps(
            {
                "ok": True,
                "commit_sha": COMMIT_A,
                "config_sha256": spec.expected_config_sha256,
                "nonce": spec.nonce,
                "actual_gpus": 8,
                "exec_recipe_sha1": spec.exec_recipe_sha1,
                "env": {"TRTLLM_LOCKED_MODE": "drifted"},
            }
        ),
        encoding="utf-8",
    )
    bad = inspect_collected_outputs(
        out_dir, run_spec=spec, baseline_recipe_sha1=spec.exec_recipe_sha1
    )
    assert bad["provenance_ok"] is False
    assert any("TRTLLM_LOCKED_MODE" in v for v in bad["violations"])

    # submit_milestone_reconcile must also omit L2_ALLOW_TOPOLOGY_SCOPED_DISAGG from locked_env.
    ws = tmp_path / "ws"
    ops = OpsMemoryStore(ws / "ops_memory")
    repo = _make_signed_repo(tmp_path)
    spool_a = tmp_path / "spool_a"
    spool_a.mkdir()
    site_yaml, _, task_yaml = _write_site_and_task(tmp_path, repo, spool_a=spool_a)
    task_spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)
    dispatched: list[RunRequest] = []

    def _dispatch(req: RunRequest) -> ExecutorJobHandle:
        dispatched.append(req)
        return ExecutorJobHandle(
            job_id=req.request_id,
            watch_path=str(Path(req.out_dir) / "done.rc"),
            site_id="site_alpha",
            spool=str(spool_a),
            token="tok-ms",
        )

    agent_exec = AgentDrivenExecutor(
        task_spec=task_spec,
        workspace=ws,
        ops_memory=ops,
        dispatch_fn=_dispatch,
        site_config_paths=(site_yaml,),
    )
    agent_exec.submit_milestone_reconcile(
        PerfTask(id="ms-agg", kind="milestone_reconcile", goal="l2 agg"),
        commit_sha=COMMIT_A,
        runner_dir=ws / "runner",
        out_dir=ws / "milestones" / "ms-agg",
        deployment="agg",
        gpus=8,
        extra_env={
            "L2_ALLOW_TOPOLOGY_SCOPED_DISAGG": "1",
            "SAFE_FLAG": "1",
        },
    )
    ms_req = dispatched[-1]
    assert ms_req.run_spec is not None
    locked = dict(ms_req.run_spec.locked_env)
    assert "L2_ALLOW_TOPOLOGY_SCOPED_DISAGG" not in locked
    assert locked["SAFE_FLAG"] == "1"
