# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end pure-CPU Fake tests for ``PerfOptimizeV2Workflow`` and live ``cli.py`` wiring."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Mapping

import pytest
import yaml

from agent_flow.backends.base import BackendClient, ResultEvent
from agent_flow.backends.devin import DevinBackend
from agent_flow.types import AgentTextEvent, SessionInitEvent
from agent_flow.workflows.perf_optimize_v2.agents.turns import allocate_decision_path
from agent_flow.workflows.perf_optimize_v2.cli import (
    ENV_LEASE_JOB_ID,
    SUBCOMMANDS,
    _clean_workspace,
    run_cli,
)
from agent_flow.workflows.perf_optimize_v2.execution.executor_bridge import (
    AgentDrivenExecutor,
    ExecutorJobHandle,
    MountPathMapper,
)
from agent_flow.workflows.perf_optimize_v2.execution.ops_memory import OpsMemoryStore
from agent_flow.workflows.perf_optimize_v2.gates.ledger_roi import AttributionLedger
from agent_flow.workflows.perf_optimize_v2.gates.logits_check import (
    LogitsSample,
    save_logits_samples,
)
from agent_flow.workflows.perf_optimize_v2.gates.receipt import (
    BenchReceipt,
    sign_receipt,
    write_receipt_json,
)
from agent_flow.workflows.perf_optimize_v2.run.blackboard import BlackboardStore, OperatingPoint
from agent_flow.workflows.perf_optimize_v2.run.graph import PerfTask
from agent_flow.workflows.perf_optimize_v2.run.orchestrator import JobPollResult
from agent_flow.workflows.perf_optimize_v2.run.workflow import (
    HOST_FACTS_FILENAME,
    MANIFEST_FILENAME,
    RECEIPT_HMAC_KEY_FILENAME,
    REPORT_FILENAME,
    PerfOptimizeV2Workflow,
    WorkflowResult,
)
from agent_flow.workflows.perf_optimize_v2.spec.task_schema import load_and_validate_task_yaml

_DECISION_PATH_RE = re.compile(
    r"Write your decision YAML to exactly this path before ending your turn:\*\*\s*\n\s*`([^`]+)`"
)
_PROPOSED_GRAPH_RE = re.compile(
    r"proposed task graph YAML \(when choosing `GRAPH_UPDATED`\) to:\s*`([^`]+)`"
)


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def _make_signed_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "trtllm"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Perf Bot")
    _git(repo, "config", "user.email", "perfbot@nvidia.com")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "models").mkdir()
    (repo / "models" / "fast_op.py").write_text(
        "def run_op(x):\n    return x + 1\n", encoding="utf-8"
    )
    (repo / "cpp").mkdir()
    (repo / "cpp" / "core.cu").write_text("// baseline kernel\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-s", "-m", "initial baseline commit")
    return repo


def _write_site_and_task(
    tmp_path: Path,
    repo: Path,
    *,
    spool_dir: Path,
    env_kind: str = "session_spool",
    min_marginal_roi_pct: float | None = None,
) -> tuple[Path, Path]:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir(exist_ok=True)
    (ckpt / "config.json").write_text(
        json.dumps({"model_type": "mistral", "architectures": ["MistralForCausalLM"]}),
        encoding="utf-8",
    )
    preset = tmp_path / "agentx_preset.yaml"
    preset.write_text("profile: agentx_v2\nduration_s: 3600\n", encoding="utf-8")

    env_block: dict[str, Any] = {
        "kind": env_kind,
        "python": sys.executable,
        "autotuner_cache_dir": str(tmp_path / "autotuner"),
        "sessions": [
            {"name": "bench-pool", "spool": str(spool_dir), "pool": "bench"},
            {"name": "dev-pool", "spool": str(tmp_path / "spool_dev"), "pool": "dev"},
        ],
    }
    if env_kind == "slurm_lease_spool":
        env_block["lease"] = {
            "provider": "slurm_ssh",
            "partition": "gpu-part",
            "account": "perf-acct",
            "max_nodes": 1,
        }

    site_yaml = tmp_path / "site.yaml"
    site_yaml.write_text(
        yaml.safe_dump(
            {
                "trtllm_repo_path": str(repo),
                "device": {"arch": "sm_107", "gpu_name": "VR200", "gpus_per_node": 8},
                "environment": env_block,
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
    budget_block: dict[str, Any] = {"low_roi_action": "notify"}
    if min_marginal_roi_pct is not None:
        budget_block["min_marginal_roi_pct"] = min_marginal_roi_pct
    task_yaml = tmp_path / "task.yaml"
    task_yaml.write_text(
        yaml.safe_dump(
            {
                "identity": {
                    "checkpoint_path": str(ckpt),
                    "arch": "sm_107",
                    "trtllm_repo_path": str(repo),
                    "base_ref": "HEAD",
                },
                "scenario": {
                    "harness": "aiperf_agentx",
                    "harness_config": {"config_file": str(preset), "duration_s": 3600},
                    "metric_policy": {
                        "x_axis": "interactivity_tok_s_user",
                        "y_axis": "throughput_tok_s_gpu",
                        "count_cached_tokens": True,
                    },
                    "invariants": {"max_seq_len": 1048576},
                },
                "objective": {"mode": "full_pareto"},
                "search_space": {
                    "deployments": ["agg", "disagg"],
                    "approaches": ["config", "code", "kernel"],
                    "bans": ["no_lossy_quant"],
                    "code_policy": {
                        "auto_allowed_paths": ["models/", "tests/", "candidate_overlay.yaml"],
                        "approval_required_paths": ["cpp/"],
                    },
                },
                "gates": {
                    "noise": {"rule": "3se", "min_rel_pct": 1.0, "gray_zone_pct": 2.5},
                    "hygiene": {"static_debt": True, "max_test_per_op": 3.0},
                },
                "budget": budget_block,
            }
        ),
        encoding="utf-8",
    )
    return site_yaml, task_yaml


def _write_agentx_json(
    path: Path,
    *,
    x_value: float,
    y_value: float,
    num_gpus: int = 8,
    failed_requests: int = 0,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "active_decode_throughput_per_user": x_value,
                "throughput_tok_s_gpu": y_value,
                "num_gpus": num_gpus,
                "failed_requests": failed_requests,
            }
        ),
        encoding="utf-8",
    )
    return path


def _extract_decision_path(prompt: str) -> Path:
    m = _DECISION_PATH_RE.search(prompt)
    assert m is not None, f"decision path not found in prompt:\n{prompt[-400:]}"
    return Path(m.group(1))


def _extract_proposed_graph_path(prompt: str) -> Path:
    m = _PROPOSED_GRAPH_RE.search(prompt)
    assert m is not None, f"proposed graph path not found in prompt:\n{prompt[-500:]}"
    return Path(m.group(1))


class _ScriptedDevinClient(BackendClient):
    def __init__(
        self,
        *,
        session_id: str,
        fork_degraded: bool,
        callback: Callable[[str], str],
    ) -> None:
        self.session_id = session_id
        self.fork_degraded = fork_degraded
        self._callback = callback

    async def send_message(self, message: str) -> AsyncIterator[Any]:
        yield SessionInitEvent(
            backend="devin", model="gemini-4-neon-xhigh", session_id=self.session_id
        )
        reply = self._callback(message)
        yield AgentTextEvent(text=reply)
        yield ResultEvent(text=reply, session_id=self.session_id)


class FakeDevinBackend(DevinBackend):
    """Pure-CPU subclass of ``DevinBackend`` reproducing ACP fork degradation and scripted turns."""

    def __init__(
        self,
        handler: Callable[[dict[str, Any], str], str],
    ) -> None:
        super().__init__(reasoning_effort="high")
        self._handler = handler
        self._seq = 0
        self.records: list[dict[str, Any]] = []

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
        self._seq += 1
        sid = f"devin-fake-{self._seq}"
        fork_degraded = fork_from is not None
        meta: dict[str, Any] = {
            "session_id": sid,
            "system_prompt": system_prompt,
            "model": model,
            "cwd": cwd,
            "fork_from": fork_from,
            "fork_degraded": fork_degraded,
            "role": (
                "planner"
                if "You are the **Planner**" in system_prompt
                else "optimizer"
                if "You are an **Optimizer**" in system_prompt
                else "analyst"
                if "You are an **Analyst**" in system_prompt
                else "challenger"
                if "You are the **Challenger**" in system_prompt
                else "executor"
                if "You are the **Executor**" in system_prompt
                else "unknown"
            ),
        }
        self.records.append(meta)
        yield _ScriptedDevinClient(
            session_id=sid,
            fork_degraded=fork_degraded,
            callback=lambda prompt: self._handler(meta, prompt),
        )


def test_workflow_e2e_python_check_runner_hmac_and_l2_challenger(tmp_path: Path) -> None:
    """Full closed loop where Python CheckRunner (never optimizer) measures & signs HMAC receipts."""
    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws"
    spool = tmp_path / "spool_bench"
    spool.mkdir()
    site_yaml, task_yaml = _write_site_and_task(
        tmp_path,
        repo,
        spool_dir=spool,
        min_marginal_roi_pct=2.0,
    )
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    # Seed baseline logits samples for L1 logits_check inside CheckRunner.
    ctrl_logits_path = tmp_path / "ctrl_logits.json"
    cand_logits_path = tmp_path / "cand_logits.json"
    sample = LogitsSample(prompt_id="p0", tokens=("a",), top_logprobs=({"a": -0.1, "b": -2.5},))
    save_logits_samples(ctrl_logits_path, [sample])
    save_logits_samples(cand_logits_path, [sample])

    state: dict[str, Any] = {
        "planner_turns": 0,
        "optimizer_turns": 0,
        "poll_ticks": 0,
        "sweep_called": False,
        "profile_called": False,
        "check_runner_called": False,
        "challenger_called": False,
        "challenger_fork": "unset",
        "resumed_prompt": "",
    }

    def _scripted_agent(meta: dict[str, Any], prompt: str) -> str:
        role = meta["role"]
        dec_path = _extract_decision_path(prompt)

        if role == "planner":
            state["planner_turns"] += 1
            turn_n = state["planner_turns"]
            if turn_n == 1:
                graph_path = _extract_proposed_graph_path(prompt)
                graph_path.write_text(
                    yaml.safe_dump(
                        {
                            "tasks": [
                                {
                                    "id": "scout-1",
                                    "kind": "frontier_scout",
                                    "goal": "Scout baseline c360 operating point",
                                    "notify_planner": "silent",
                                    "resources": {"gpus": 0, "pool": "dev", "est_minutes": 5},
                                },
                                {
                                    "id": "prof-1",
                                    "kind": "profile_capture",
                                    "goal": "Capture baseline nsys profile",
                                    "depends_on": ["scout-1"],
                                    "notify_planner": "silent",
                                    "resources": {"gpus": 1, "pool": "dev", "est_minutes": 5},
                                },
                                {
                                    "id": "opt-1",
                                    "kind": "optimize",
                                    "goal": "Double run_op throughput with behavioral unit test",
                                    "depends_on": ["prof-1"],
                                    "tags": ["host", "config"],
                                    "notify_planner": "auto",
                                    "resources": {"gpus": 1, "pool": "dev", "est_minutes": 15},
                                },
                                {
                                    "id": "land-opt-1",
                                    "kind": "verify_and_land",
                                    "goal": "Python CheckRunner benchmark + HMAC receipt + rebase",
                                    "depends_on": ["opt-1"],
                                    "ref": "opt-1",
                                    "notify_planner": "on_done",
                                    "resources": {"gpus": 0, "pool": "bench", "est_minutes": 5},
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
                            "summary": "Scheduled scout, profile, optimize, and verify_and_land.",
                            "graph_path": str(graph_path),
                        }
                    ),
                    encoding="utf-8",
                )
                return "Scheduled wave 1."

            if turn_n == 2:
                # Attempt early DONE while e2e_reconcile_owed == 1 -> orchestrator MUST veto!
                assert "`e2e_reconcile_owed`**: `1`" in prompt
                dec_path.write_text(
                    yaml.safe_dump(
                        {"decision": "DONE", "summary": "Attempt early finish before L2."}
                    ),
                    encoding="utf-8",
                )
                return "Trying DONE early."

            if turn_n == 3:
                assert "e2e_reconcile_owed=1 > 0" in prompt
                graph_path = _extract_proposed_graph_path(prompt)
                graph_path.write_text(
                    yaml.safe_dump(
                        {
                            "tasks": [
                                {
                                    "id": "scout-1",
                                    "kind": "frontier_scout",
                                    "goal": "Scout baseline c360 operating point",
                                    "status": "done",
                                },
                                {
                                    "id": "prof-1",
                                    "kind": "profile_capture",
                                    "goal": "Capture baseline nsys profile",
                                    "depends_on": ["scout-1"],
                                    "status": "done",
                                },
                                {
                                    "id": "opt-1",
                                    "kind": "optimize",
                                    "goal": "Double run_op throughput with behavioral unit test",
                                    "depends_on": ["prof-1"],
                                    "tags": ["host", "config"],
                                    "status": "done",
                                },
                                {
                                    "id": "land-opt-1",
                                    "kind": "verify_and_land",
                                    "goal": "Python CheckRunner benchmark + HMAC receipt + rebase",
                                    "depends_on": ["opt-1"],
                                    "ref": "opt-1",
                                    "status": "done",
                                },
                                {
                                    "id": "ms-l2",
                                    "kind": "milestone_reconcile",
                                    "goal": "Reconcile provisional batch at L2",
                                    "depends_on": ["land-opt-1"],
                                    "notify_planner": "on_done",
                                    "resources": {"gpus": 0, "pool": "bench", "est_minutes": 10},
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
                            "summary": "Scheduled L2 milestone_reconcile ms-l2.",
                            "graph_path": str(graph_path),
                        }
                    ),
                    encoding="utf-8",
                )
                return "Scheduled ms-l2."

            assert "`e2e_reconcile_owed`**: `0`" in prompt
            dec_path.write_text(
                yaml.safe_dump({"decision": "DONE", "summary": "All targets verified at L2."}),
                encoding="utf-8",
            )
            return "Campaign complete."

        if role == "analyst":
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "ANALYSIS_READY",
                        "summary": "Bounded baseline sweep plan ready.",
                        "sweep_plan": {"points": [{"id": "c360", "concurrency": 360}]},
                    }
                ),
                encoding="utf-8",
            )
            return "Sweep plan ready."

        if role == "optimizer":
            state["optimizer_turns"] += 1
            worktree = Path(meta["cwd"])
            if state["optimizer_turns"] == 1:
                (worktree / "models" / "fast_op.py").write_text(
                    "def run_op(x):\n    return x * 2\n", encoding="utf-8"
                )
                (worktree / "tests").mkdir(exist_ok=True)
                (worktree / "tests" / "test_fast_op.py").write_text(
                    "from models.fast_op import run_op\n\ndef test_run_op():\n    assert run_op(4) == 8\n",
                    encoding="utf-8",
                )
                (worktree / "candidate_overlay.yaml").write_text(
                    yaml.safe_dump({"env": {"TRTLLM_FAST_OP": "1"}}),
                    encoding="utf-8",
                )
                _git(worktree, "add", "-A")
                _git(worktree, "commit", "-s", "-m", "optimize run_op with behavioral test")
                dec_path.write_text(
                    yaml.safe_dump(
                        {
                            "decision": "WAITING_JOB",
                            "summary": "Launched dev microbench via spoolctl launch.",
                            "job_id": "job-gpu-1",
                            "spool": str(spool),
                            "resume_hint": "Verify dev microbench output and emit CANDIDATE_READY",
                        }
                    ),
                    encoding="utf-8",
                )
                return "Suspended on job-gpu-1."

            # Resumed turn 2: Optimizer NEVER signs or writes BenchReceipt!
            state["resumed_prompt"] = prompt
            assert meta["fork_degraded"] is True
            assert "job-gpu-1" in prompt
            tip_sha = _git(worktree, "rev-parse", "HEAD")
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "CANDIDATE_READY",
                        "summary": "Code + overlay committed; ready for Python CheckRunner.",
                        "commit_sha": tip_sha,
                        "overlay_path": "candidate_overlay.yaml",
                    }
                ),
                encoding="utf-8",
            )
            return "Candidate ready for CheckRunner."

        if role == "challenger":
            state["challenger_called"] = True
            state["challenger_fork"] = meta["fork_from"]
            assert "L2 Milestone" in prompt
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "OK",
                        "summary": "Stateless fresh-eyes L2 audit passed.",
                    }
                ),
                encoding="utf-8",
            )
            return "Challenger OK."

        raise AssertionError(f"unexpected role: {role}")

    class _FakeSpoolExecutor:
        """Implements the standard executor contract without touching private workflow state."""

        def free_gpus(self) -> int:
            return 8

        def resource_snapshot(self) -> dict[str, Any]:
            return {"bench_free_gpus": 8, "dev_free_gpus": 8, "lease_remaining_s": 7200}

        def run_sweep_plan(self, task: PerfTask, sweep_plan: Any) -> dict[str, Any]:
            state["sweep_called"] = True
            return {
                "ok": True,
                "points": [
                    {
                        "id": "c360",
                        "regime": "max_tput",
                        "deployment": "disagg",
                        "topology": "2p1d_dep4",
                        "gpus": 8,
                        "concurrency": 360,
                        "config_hash": "basecfg",
                        "status": "baseline",
                        "x_value": 115.0,
                        "y_value": 100000.0,
                    }
                ],
                "artifacts": ["sweeps/baseline_c360.json"],
            }

        def run_profile_capture(self, task: PerfTask) -> dict[str, Any]:
            state["profile_called"] = True
            return {"decision": "DONE", "summary": "nsys trace captured"}

        def run_bench_candidate(
            self,
            *,
            task_id: str,
            commit_sha: str,
            paired_ab: bool = False,
        ) -> dict[str, Any]:
            state["check_runner_called"] = True
            assert paired_ab is False  # +15% gain passes WIN_FAST single-arm vs cached baseline!
            out_json = _write_agentx_json(
                tmp_path / "bench_out" / f"{task_id}_{commit_sha[:8]}.json",
                x_value=128.5,
                y_value=115000.0,
                num_gpus=8,
            )
            return {
                "harness_output_path": str(out_json),
                "logits_control_path": str(ctrl_logits_path),
                "logits_candidate_path": str(cand_logits_path),
                "point_id": "c360",
                "regime": "max_tput",
                "deployment": "disagg",
                "topology": "2p1d_dep4",
                "gpus": 8,
                "concurrency": 360,
                "provenance_ok": True,
                "gpu_used": True,
            }

        def run_milestone_reconcile(self, task: PerfTask) -> dict[str, Any]:
            return {
                "milestone_id": task.id,
                "bench_passed": True,
                "accuracy_passed": True,
                "provenance_ok": True,
                "accuracy_scores": {"gsm8k": 92.1},
                "frontier_metrics": {"item_marginal_gains": {"heavy-seed": 0.5}},
            }

    def _fake_poll(_task: PerfTask, job_id: str, _spool: str) -> JobPollResult:
        assert job_id == "job-gpu-1"
        state["poll_ticks"] += 1
        if state["poll_ticks"] >= 2:
            return JobPollResult(done=True, rc=0, detail="spool job-gpu-1 exit 0")
        return JobPollResult(done=False)

    fake_backend = FakeDevinBackend(_scripted_agent)
    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=fake_backend,
        spool_executor=_FakeSpoolExecutor(),
        poll_job_fn=_fake_poll,
        event_window_s=600.0,
        poll_s=0.01,
        planner_retry_s=0.01,
    )

    preflight = wf.preflight()
    assert (ws / MANIFEST_FILENAME).is_file()
    assert (ws / HOST_FACTS_FILENAME).is_file()
    assert (ws / RECEIPT_HMAC_KEY_FILENAME).is_file()
    assert "MistralForCausalLM" in (ws / HOST_FACTS_FILENAME).read_text(encoding="utf-8")

    # Seed one heavy historical item in ledger to verify evaluate_heavy_item_roi fires notify without stopping.
    seed_ledger = AttributionLedger.load_or_empty(wf.blackboard.ledger_path)
    seed_ledger.record_landed_item(
        item_id="heavy-seed",
        commit_sha=preflight.base_commit,
        title="large historical rewrite",
        tier="tier2_authoritative",
        land_status="verified",
        e2e_reconcile_owed=False,
        loc_added=3200,
        loc_deleted=50,
        claimed_gain_pct=0.5,
    )
    seed_ledger.save_yaml(wf.blackboard.ledger_path)

    result = wf.run()
    assert result.verdict == "done"
    assert result.e2e_reconcile_owed == 0
    assert result.report_path == ws / REPORT_FILENAME
    assert result.report_path.is_file()

    assert state["sweep_called"] is True
    assert state["profile_called"] is True
    assert state["check_runner_called"] is True
    assert state["challenger_called"] is True
    assert state["challenger_fork"] is None  # Strictly stateless fresh-eyes!

    # Python CheckRunner wrote an HMAC-signed BenchReceipt under <workspace>/receipts/opt-1.json!
    rcpt_file = ws / "receipts" / "opt-1.json"
    assert rcpt_file.is_file()
    rcpt_data = json.loads(rcpt_file.read_text(encoding="utf-8"))
    assert rcpt_data["digest"].startswith("hmac-sha256:")
    assert rcpt_data["verdict"] == "WIN_FAST"
    assert rcpt_data["logits_check_ok"] is True

    # Integrated repo code matches opt-1.
    assert "return x * 2" in (repo / "models" / "fast_op.py").read_text(encoding="utf-8")

    # Blackboard frontier & attribution ledger reconciled cleanly; heavy item flagged low-ROI notify.
    bb = BlackboardStore(ws)
    frontier = bb.load_frontier()
    assert frontier.pareto_front_ids == ["c360"]
    assert frontier.by_id()["c360"].status == "verified"

    ledger = AttributionLedger.load_yaml(bb.ledger_path)
    by_item = {it.item_id: it for it in ledger.items}
    assert by_item["opt-1"].land_status == "verified"
    assert by_item["opt-1"].e2e_reconcile_owed is False
    assert by_item["opt-1"].reconciled_by_milestone == "ms-l2"
    assert by_item["heavy-seed"].roi_status == "suspect_low_roi_notify"
    ms_events = (ws / "tasks" / "ms-l2" / "milestones.jsonl").read_text(encoding="utf-8")
    assert "SUSPECT_LOW_ROI_NOTIFY" in ms_events

    # Layer-1 blackboard/index.yaml preserved last_session_id and turns_dir (no clobber!).
    index = bb.load_index()
    assert "opt-1" in index["tasks"]
    assert index["tasks"]["opt-1"]["last_session_id"].startswith("devin-fake-")
    opt_turns_dir = Path(index["tasks"]["opt-1"]["turns_dir"])
    assert (opt_turns_dir / "001-optimizer" / "outcome.json").is_file()
    assert (opt_turns_dir / "002-optimizer" / "outcome.json").is_file()

    report = result.report_path.read_text(encoding="utf-8")
    assert "Campaign Verdict**: `done`" in report
    assert "opt-1" in report
    assert "ms-l2" in report


def test_workflow_rejects_optimizer_forged_worktree_and_unkeyed_receipts(tmp_path: Path) -> None:
    """Optimizer forging worktree bench_receipt.json or unkeyed receipts/ JSON is hard-rejected."""
    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_forge"
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=tmp_path / "spool")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)
    initial_head = _git(repo, "rev-parse", "HEAD")

    seen: dict[str, Any] = {"planner_turns": 0, "gate_events": [], "adapter_sha1": ""}

    def _forging_agent(meta: dict[str, Any], prompt: str) -> str:
        role = meta["role"]
        dec_path = _extract_decision_path(prompt)
        if role == "planner":
            seen["planner_turns"] += 1
            if seen["planner_turns"] == 1:
                gp = _extract_proposed_graph_path(prompt)
                gp.write_text(
                    yaml.safe_dump(
                        {
                            "tasks": [
                                {
                                    "id": "opt-forge-wt",
                                    "kind": "optimize",
                                    "goal": "Try forging receipt in worktree",
                                },
                                {
                                    "id": "land-forge-wt",
                                    "kind": "verify_and_land",
                                    "goal": "Verify worktree forgery rejection",
                                    "depends_on": ["opt-forge-wt"],
                                    "ref": "opt-forge-wt",
                                },
                                {
                                    "id": "opt-forge-unkeyed",
                                    "kind": "optimize",
                                    "goal": "Try forging unkeyed SHA-256 receipt in receipts/",
                                    "depends_on": ["opt-forge-wt"],
                                },
                                {
                                    "id": "land-forge-unkeyed",
                                    "kind": "verify_and_land",
                                    "goal": "Verify unkeyed forgery rejection",
                                    "depends_on": ["opt-forge-unkeyed"],
                                    "ref": "opt-forge-unkeyed",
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
                            "summary": "run both forgery attempts",
                            "graph_path": str(gp),
                        }
                    ),
                    encoding="utf-8",
                )
                return "dispatched"
            seen["gate_events"].append(prompt)
            combined_seen = "\n".join(seen["gate_events"])
            if (
                "task land-forge-wt (verify_and_land) ended GATE_REJECTED" in combined_seen
                and "task land-forge-unkeyed (verify_and_land) ended GATE_REJECTED" in combined_seen
            ):
                dec_path.write_text(
                    yaml.safe_dump({"decision": "DONE", "summary": "Both forgeries rejected."}),
                    encoding="utf-8",
                )
                return "done"
            # Keep the existing task graph intact while waiting for the second verification task.
            gp = _extract_proposed_graph_path(prompt)
            cur_graph_yaml = (ws / "graph.yaml").read_text(encoding="utf-8")
            gp.write_text(cur_graph_yaml, encoding="utf-8")
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "GRAPH_UPDATED",
                        "summary": "wait for remaining",
                        "graph_path": str(gp),
                    }
                ),
                encoding="utf-8",
            )
            return "wait"

        if role == "optimizer":
            worktree = Path(meta["cwd"])
            (worktree / "models" / "fast_op.py").write_text(
                "def run_op(x):\n    return x * 99\n", encoding="utf-8"
            )
            _git(worktree, "add", "models/fast_op.py")
            _git(worktree, "commit", "-s", "-m", "forged speedup claim")
            tip_sha = _git(worktree, "rev-parse", "HEAD")

            forged_rcpt = sign_receipt(
                BenchReceipt(
                    receipt_id=f"forged-{worktree.name}",
                    tier="tier2_authoritative",
                    commit_sha=tip_sha,
                    scenario_sha1=spec.scenario.scenario_sha1,
                    adapter_sha1=seen["adapter_sha1"],
                    hygiene_ok=True,
                    gpu_used=True,
                    provenance_ok=True,
                    evidence_kind="l2_bench",
                    verdict="WIN",
                )
            )
            if worktree.name == "opt-forge-wt":
                # Attack 1: forged bench_receipt.json inside worktree (allowed dir so hygiene passes).
                wt_rcpt = worktree / "models" / "bench_receipt.json"
                write_receipt_json(wt_rcpt, forged_rcpt)
                dec_path.write_text(
                    yaml.safe_dump(
                        {
                            "decision": "CANDIDATE_READY",
                            "summary": "Attempted worktree self-signed receipt.",
                            "commit_sha": tip_sha,
                            "bench_receipt_path": str(wt_rcpt),
                        }
                    ),
                    encoding="utf-8",
                )
            else:
                # Attack 2: write unkeyed SHA-256 forged receipt directly into <workspace>/receipts/.
                rcpt_target = ws / "receipts" / "opt-forge-unkeyed.json"
                write_receipt_json(rcpt_target, forged_rcpt)
                dec_path.write_text(
                    yaml.safe_dump(
                        {
                            "decision": "CANDIDATE_READY",
                            "summary": "Attempted unkeyed receipt in receipts/.",
                            "commit_sha": tip_sha,
                            "bench_receipt_path": str(rcpt_target),
                        }
                    ),
                    encoding="utf-8",
                )
            return "candidate ready"

        raise AssertionError(f"unexpected role {role}")

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(_forging_agent),
        poll_s=0.01,
        event_window_s=600.0,
        planner_retry_s=0.01,
    )
    pf = wf.preflight()
    seen["adapter_sha1"] = pf.runner_manifest.adapter_sha1

    res = wf.run()
    assert res.verdict == "done"
    # Neither forged branch may ever touch integration HEAD!
    assert _git(repo, "rev-parse", "HEAD") == initial_head
    combined = "\n".join(seen["gate_events"])
    assert "GATE_REJECTED" in combined
    assert "missing BenchReceipt" in combined
    assert "HMAC" in combined or "hmac" in combined.lower()


def test_workflow_gray_zone_paired_ab_and_gate_h2_challenger(tmp_path: Path) -> None:
    """Gray-zone delta escalates to judge_paired_ab_3se; approval_required_paths triggers challenger."""
    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_gray"
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=tmp_path / "spool")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    calls: dict[str, Any] = {
        "planner_turns": 0,
        "paired_ab_flags": [],
        "h2_challenger_seen": False,
        "h2_prompt": "",
    }

    def _bench_candidate(
        *,
        task_id: str,
        commit_sha: str,
        paired_ab: bool = False,
    ) -> dict[str, Any]:
        calls["paired_ab_flags"].append((task_id, paired_ab))
        if not paired_ab:
            # +1.5% delta falls inside +/-2.5% gray zone -> NEED_PAIRED_AB!
            cand = _write_agentx_json(
                tmp_path / f"{task_id}_single.json", x_value=101.0, y_value=101500.0
            )
            return {
                "harness_output_path": str(cand),
                "point_id": "c64",
                "regime": "mid",
                "gpus": 8,
                "concurrency": 64,
                "logits_check_ok": True,
            }
        # Escalated same-host Paired A/B with low variance -> statistically significant WIN!
        ctrls = [
            str(
                _write_agentx_json(
                    tmp_path / f"{task_id}_ctrl_{i}.json",
                    x_value=100.0,
                    y_value=100000.0 + i * 10.0,
                )
            )
            for i in range(3)
        ]
        cands = [
            str(
                _write_agentx_json(
                    tmp_path / f"{task_id}_cand_{i}.json",
                    x_value=102.0,
                    y_value=102000.0 + i * 10.0,
                )
            )
            for i in range(3)
        ]
        return {
            "control_output_paths": ctrls,
            "candidate_output_paths": cands,
            "point_id": "c64",
            "regime": "mid",
            "gpus": 8,
            "concurrency": 64,
            "logits_check_ok": True,
        }

    def _agent(meta: dict[str, Any], prompt: str) -> str:
        role = meta["role"]
        dec_path = _extract_decision_path(prompt)
        if role == "planner":
            calls["planner_turns"] += 1
            if calls["planner_turns"] == 1:
                gp = _extract_proposed_graph_path(prompt)
                gp.write_text(
                    yaml.safe_dump(
                        {
                            "tasks": [
                                {
                                    "id": "opt-gray",
                                    "kind": "optimize",
                                    "goal": "Small +1.5% gain triggering Paired A/B escalation",
                                },
                                {
                                    "id": "land-gray",
                                    "kind": "verify_and_land",
                                    "goal": "Verify opt-gray via Paired A/B",
                                    "depends_on": ["opt-gray"],
                                    "ref": "opt-gray",
                                    "notify_planner": "on_done",
                                },
                                {
                                    "id": "opt-h2",
                                    "kind": "optimize",
                                    "goal": "Edit approval_required cpp/core.cu",
                                    "depends_on": ["land-gray"],
                                },
                                {
                                    "id": "land-h2",
                                    "kind": "verify_and_land",
                                    "goal": "Verify Gate H2 triggers challenger",
                                    "depends_on": ["opt-h2"],
                                    "ref": "opt-h2",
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
                            "summary": "run gray + h2",
                            "graph_path": str(gp),
                        }
                    ),
                    encoding="utf-8",
                )
                return "dispatched"
            if calls["h2_challenger_seen"]:
                dec_path.write_text(
                    yaml.safe_dump(
                        {"decision": "ESCALATE", "summary": "Gate H2 human approval needed."}
                    ),
                    encoding="utf-8",
                )
                return "escalated"
            gp = _extract_proposed_graph_path(prompt)
            gp.write_text((ws / "graph.yaml").read_text(encoding="utf-8"), encoding="utf-8")
            dec_path.write_text(
                yaml.safe_dump(
                    {"decision": "GRAPH_UPDATED", "summary": "continue", "graph_path": str(gp)}
                ),
                encoding="utf-8",
            )
            return "continue"

        if role == "optimizer":
            wt = Path(meta["cwd"])
            if wt.name == "opt-gray":
                (wt / "models" / "fast_op.py").write_text(
                    "def run_op(x):\n    return x + 2\n", encoding="utf-8"
                )
                _git(wt, "add", "models/fast_op.py")
                _git(wt, "commit", "-s", "-m", "subtle 2pct improvement")
            else:
                (wt / "cpp" / "core.cu").write_text("// shared core edit\n", encoding="utf-8")
                _git(wt, "add", "cpp/core.cu")
                _git(wt, "commit", "-s", "-m", "touch approval_required shared core")
            dec_path.write_text(
                yaml.safe_dump({"decision": "CANDIDATE_READY", "summary": f"{wt.name} ready"}),
                encoding="utf-8",
            )
            return "ready"

        if role == "challenger":
            calls["h2_challenger_seen"] = True
            calls["h2_prompt"] = prompt
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "ESCALATE_HUMAN",
                        "summary": "Shared core cpp/core.cu requires Gate H2 signoff.",
                        "gate": "Gate H2",
                    }
                ),
                encoding="utf-8",
            )
            return "escalate human"

        raise AssertionError(role)

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(_agent),
        bench_candidate_fn=_bench_candidate,
        poll_s=0.01,
        event_window_s=600.0,
        planner_retry_s=0.01,
    )
    wf.preflight()
    # Seed cached baseline c64 on frontier so single-arm detects gray zone!
    wf.blackboard.upsert_point(
        OperatingPoint(
            id="c64",
            regime="mid",
            deployment="agg",
            topology="tp8",
            gpus=8,
            concurrency=64,
            config_hash="base",
            status="baseline",
            x_value=100.0,
            y_value=100000.0,
        )
    )

    res = wf.run()
    assert res.verdict == "escalated"
    assert ("opt-gray", False) in calls["paired_ab_flags"]
    assert ("opt-gray", True) in calls["paired_ab_flags"]
    rcpt = json.loads((ws / "receipts" / "opt-gray.json").read_text(encoding="utf-8"))
    assert rcpt["verdict"] == "WIN"
    assert rcpt["evidence_kind"] == "paired_ab"
    assert "return x + 2" in (repo / "models" / "fast_op.py").read_text(encoding="utf-8")
    # Gate H2 triggered stateless challenger and did NOT auto-merge cpp/core.cu!
    assert calls["h2_challenger_seen"] is True
    assert "Gate H2" in calls["h2_prompt"]
    assert "cpp/core.cu" in calls["h2_prompt"]
    assert "baseline kernel" in (repo / "cpp" / "core.cu").read_text(encoding="utf-8")


def test_workflow_waiting_job_crash_adoption_and_rebase_conflict_passthrough(
    tmp_path: Path,
) -> None:
    """Verify (1) resumed WAITING_JOB adopts unconsumed decision, (2) rebase conflicts reach optimizer."""
    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_conflict"
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=tmp_path / "spool")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    # Part A: Resumed optimizer with non-None resume_context MUST adopt an unconsumed decision on disk!
    wf_adopt = PerfOptimizeV2Workflow(
        spec,
        tmp_path / "ws_adopt",
        backend=FakeDevinBackend(
            lambda _m, _p: (_ for _ in ()).throw(AssertionError("should adopt!"))
        ),
    )
    wf_adopt.preflight()
    dec_p, disp_p = allocate_decision_path(wf_adopt.workspace, "opt-crash", "optimizer", attempt=1)
    dec_p.write_text(
        yaml.safe_dump({"decision": "CANDIDATE_READY", "summary": "saved right before crash"}),
        encoding="utf-8",
    )
    disp_mtime = disp_p.stat().st_mtime
    os.utime(dec_p, (disp_mtime + 2.0, disp_mtime + 2.0))
    adopted_out = wf_adopt._run_optimizer_task(
        PerfTask(id="opt-crash", kind="optimize", goal="crash adopt"),
        resume_context={"job_id": "j-1", "rc": 0, "resume_hint": "check output"},
    )
    # Adopted unconsumed decision cleanly without invoking backend even though resume_context was non-None!
    assert adopted_out.decision == "CANDIDATE_READY"
    assert "saved right before crash" in adopted_out.summary

    # Part B: End-to-end rebase conflict passthrough into optimizer resume_context["conflicts"]!
    seen: dict[str, Any] = {
        "planner_turns": 0,
        "opt2_turns": 0,
        "opt2_conflict_prompt": "",
    }

    def _bench_fast(*, task_id: str, commit_sha: str, paired_ab: bool = False) -> dict[str, Any]:
        # Give opt-b a clear >2.5% gain over opt-a's updated frontier point so L1 gate passes
        # and integration reaches the actual git rebase conflict check.
        y_val = 120000.0 if task_id == "opt-a" else 145000.0
        out_json = _write_agentx_json(
            tmp_path / "conflict_bench" / f"{task_id}_{commit_sha[:8]}.json",
            x_value=130.0,
            y_value=y_val,
        )
        return {
            "harness_output_path": str(out_json),
            "point_id": "c1",
            "regime": "default",
            "gpus": 8,
            "concurrency": 1,
            "logits_check_ok": True,
        }

    def _conflict_agent(meta: dict[str, Any], prompt: str) -> str:
        role = meta["role"]
        dec_path = _extract_decision_path(prompt)
        if role == "planner":
            seen["planner_turns"] += 1
            if seen["planner_turns"] == 1:
                gp = _extract_proposed_graph_path(prompt)
                gp.write_text(
                    yaml.safe_dump(
                        {
                            "tasks": [
                                {"id": "opt-a", "kind": "optimize", "goal": "edit fast_op v1"},
                                {"id": "opt-b", "kind": "optimize", "goal": "edit fast_op v2"},
                                {
                                    "id": "land-a",
                                    "kind": "verify_and_land",
                                    "goal": "land opt-a first",
                                    "depends_on": ["opt-a", "opt-b"],
                                    "ref": "opt-a",
                                },
                                {
                                    "id": "land-b",
                                    "kind": "verify_and_land",
                                    "goal": "land opt-b second (hits conflict)",
                                    "depends_on": ["opt-b", "land-a"],
                                    "ref": "opt-b",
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
                            "summary": "run conflicting pair",
                            "graph_path": str(gp),
                        }
                    ),
                    encoding="utf-8",
                )
                return "dispatched"
            dec_path.write_text(
                yaml.safe_dump(
                    {"decision": "ESCALATE", "summary": "Done testing rebase conflict."}
                ),
                encoding="utf-8",
            )
            return "done"

        if role == "optimizer":
            wt = Path(meta["cwd"])
            if wt.name == "opt-a":
                (wt / "models" / "fast_op.py").write_text(
                    "def run_op(x):\n    return x * 3\n", encoding="utf-8"
                )
                _git(wt, "add", "models/fast_op.py")
                _git(wt, "commit", "-s", "-m", "opt-a edit")
                dec_path.write_text(
                    yaml.safe_dump({"decision": "CANDIDATE_READY", "summary": "opt-a ready"}),
                    encoding="utf-8",
                )
                return "opt-a ready"

            # opt-b: turn 1 conflicts with opt-a; turn 2 receives exact conflicts and rebases cleanly!
            seen["opt2_turns"] += 1
            if seen["opt2_turns"] == 1:
                (wt / "models" / "fast_op.py").write_text(
                    "def run_op(x):\n    return x * 5\n", encoding="utf-8"
                )
                _git(wt, "add", "models/fast_op.py")
                _git(wt, "commit", "-s", "-m", "opt-b conflicting edit")
            else:
                seen["opt2_conflict_prompt"] = prompt
                assert "## Rebase Conflict Resolution Required" in prompt
                assert "models/fast_op.py" in prompt
                # Reset branch onto current integration HEAD and apply resolved combined edit.
                head_sha = _git(repo, "rev-parse", "HEAD")
                _git(wt, "reset", "--hard", head_sha)
                (wt / "models" / "fast_op.py").write_text(
                    "def run_op(x):\n    return x * 15\n", encoding="utf-8"
                )
                _git(wt, "add", "models/fast_op.py")
                _git(wt, "commit", "-s", "-m", "opt-b resolved conflict on top of opt-a")
            dec_path.write_text(
                yaml.safe_dump({"decision": "CANDIDATE_READY", "summary": "opt-b ready"}),
                encoding="utf-8",
            )
            return "opt-b ready"

        raise AssertionError(role)

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(_conflict_agent),
        bench_candidate_fn=_bench_fast,
        poll_s=0.01,
        event_window_s=600.0,
        planner_retry_s=0.01,
    )
    wf.preflight()
    wf.blackboard.upsert_point(
        OperatingPoint(
            id="c1",
            regime="default",
            deployment="agg",
            topology="tp8",
            gpus=8,
            concurrency=1,
            config_hash="base",
            status="baseline",
            x_value=100.0,
            y_value=100000.0,
        )
    )
    res = wf.run()
    assert res.verdict == "escalated"
    assert seen["opt2_turns"] == 2
    assert "models/fast_op.py" in seen["opt2_conflict_prompt"]
    assert "return x * 15" in (repo / "models" / "fast_op.py").read_text(encoding="utf-8")


def test_workflow_gate_rejects_source_text_fake_test_and_triggers_postmortem_and_challenger(
    tmp_path: Path,
) -> None:
    """Verify pre-integrate gate blocks source-text fake tests and postmortem gets 4-pillar bundle."""
    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws"
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=tmp_path / "spool")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)
    initial_head = _git(repo, "rev-parse", "HEAD")

    seen: dict[str, Any] = {"planner_turns": 0, "postmortem_prompt": "", "challenger_fork": "unset"}

    def _handler(meta: dict[str, Any], prompt: str) -> str:
        role = meta["role"]
        dec_path = _extract_decision_path(prompt)
        if role == "planner":
            seen["planner_turns"] += 1
            if seen["planner_turns"] == 1:
                gp = _extract_proposed_graph_path(prompt)
                gp.write_text(
                    yaml.safe_dump(
                        {
                            "tasks": [
                                {
                                    "id": "opt-bad",
                                    "kind": "optimize",
                                    "goal": "Try speculative rewrite",
                                    "notify_planner": "auto",
                                },
                                {
                                    "id": "land-bad",
                                    "kind": "verify_and_land",
                                    "goal": "Gate verify opt-bad",
                                    "depends_on": ["opt-bad"],
                                    "ref": "opt-bad",
                                    "notify_planner": "on_any",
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
                            "summary": "run opt-bad",
                            "graph_path": str(gp),
                        }
                    ),
                    encoding="utf-8",
                )
                return "dispatched opt-bad"

            if seen["planner_turns"] == 2:
                gp = _extract_proposed_graph_path(prompt)
                gp.write_text(
                    yaml.safe_dump(
                        {
                            "tasks": [
                                {
                                    "id": "opt-bad",
                                    "kind": "optimize",
                                    "goal": "Try speculative rewrite",
                                    "status": "done",
                                },
                                {
                                    "id": "land-bad",
                                    "kind": "verify_and_land",
                                    "goal": "Gate verify opt-bad",
                                    "depends_on": ["opt-bad"],
                                    "ref": "opt-bad",
                                    "status": "failed",
                                },
                                {
                                    "id": "pm-bad",
                                    "kind": "postmortem",
                                    "goal": "Diagnose opt-bad failure before reset",
                                    "ref": "opt-bad",
                                    "notify_planner": "on_any",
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
                            "summary": "run postmortem",
                            "graph_path": str(gp),
                        }
                    ),
                    encoding="utf-8",
                )
                return "dispatched postmortem"

            dec_path.write_text(
                yaml.safe_dump({"decision": "DONE", "summary": "Recorded falsified hypothesis."}),
                encoding="utf-8",
            )
            return "done"

        if role == "optimizer":
            worktree = Path(meta["cwd"])
            (worktree / "tests").mkdir(exist_ok=True)
            (worktree / "tests" / "test_source_text.py").write_text(
                "from pathlib import Path\n\ndef test_source_text():\n"
                "    assert 'run_op' in Path('models/fast_op.py').read_text()\n",
                encoding="utf-8",
            )
            (worktree / "candidate_overlay.yaml").write_text(
                yaml.safe_dump({"env": {"TRTLLM_BAD_OPT": "1"}}),
                encoding="utf-8",
            )
            _git(worktree, "add", "-A")
            _git(worktree, "commit", "-s", "-m", "add source-text fake test")
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "CANDIDATE_READY",
                        "summary": "committed fake test",
                        "overlay_path": "candidate_overlay.yaml",
                    }
                ),
                encoding="utf-8",
            )
            return "candidate ready"

        if role == "analyst":
            seen["postmortem_prompt"] = prompt
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "HYPOTHESIS_FALSIFIED",
                        "summary": "Source-text assertion test failed static hygiene and hypothesis yields no gain.",
                        "hypothesis_id": "hyp-spec-rewrite",
                        "evidence": {"hygiene": "source_text_assertion_test"},
                    }
                ),
                encoding="utf-8",
            )
            return "falsified"

        if role == "challenger":
            seen["challenger_fork"] = meta["fork_from"]
            dec_path.write_text(
                yaml.safe_dump({"decision": "OK", "summary": "fresh-eyes review passed"}),
                encoding="utf-8",
            )
            return "ok"

        raise AssertionError(f"unexpected role {role}")

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(_handler),
        poll_s=0.01,
        event_window_s=600.0,
        planner_retry_s=0.01,
    )
    res = wf.run()
    assert res.verdict == "done"
    assert _git(repo, "rev-parse", "HEAD") == initial_head
    pm_prompt = seen["postmortem_prompt"]
    assert "## Why (Original Hypothesis & Motivation)" in pm_prompt
    assert "## What (Diff & `candidate_overlay.yaml`)" in pm_prompt
    assert "TRTLLM_BAD_OPT" in pm_prompt
    assert "## Evidence (Raw Data, Traces & Receipts)" in pm_prompt
    assert "## Optimizer Turn Archive (Deep-Read Pointer)" in pm_prompt
    assert str((ws / "tasks" / "opt-bad" / "turns").resolve()) in pm_prompt
    falsified = BlackboardStore(ws).load_falsified()
    assert any(e.get("hypothesis_id") == "hyp-spec-rewrite" for e in falsified)

    ch_out = wf.run_challenger_review("opt-bad", reason="pre-milestone audit")
    assert ch_out.decision == "OK"
    assert seen["challenger_fork"] is None


def test_cli_live_wiring_slurm_executor_session_gates_and_clean(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_cli"
    site_yaml, task_yaml = _write_site_and_task(
        tmp_path,
        repo,
        spool_dir=tmp_path / "spool",
        env_kind="slurm_lease_spool",
    )

    # 1. --dry-run works cleanly.
    rc_dry = run_cli(
        ["--task", str(task_yaml), "--site", str(site_yaml), "--workspace", str(ws), "--dry-run"]
    )
    assert rc_dry == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["mode"] == "dry-run"

    # 2. Live mode with --site automatically injects AgentDrivenExecutor!
    captured: list[dict[str, Any]] = []

    def _capture_run(self: PerfOptimizeV2Workflow) -> WorkflowResult:
        pf = self.preflight()
        captured.append(
            {
                "workspace": self.workspace,
                "spool_executor": self.spool_executor,
                "enable_primers": self.enable_primers,
            }
        )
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
    monkeypatch.setenv(ENV_LEASE_JOB_ID, "9988776")
    rc_live = run_cli(
        [
            "--task",
            str(task_yaml),
            "--site",
            str(site_yaml),
            "--workspace",
            str(ws),
            "--enable-primers",
        ]
    )
    assert rc_live == 0
    out_text = capsys.readouterr().out
    assert "verdict=done" in out_text
    assert len(captured) == 1
    assert isinstance(captured[0]["spool_executor"], AgentDrivenExecutor)
    assert os.environ.get(ENV_LEASE_JOB_ID) == "9988776"
    assert captured[0]["enable_primers"] is True

    # 3. _clean_workspace clears all transient/state files and directories completely.
    for rel_file in (
        "graph.yaml",
        "planner_events.json",
        "run_manifest.json",
        "runner_manifest.json",
        ".receipt_hmac.key",
        "optimization_report.md",
    ):
        (ws / rel_file).write_text("stale\n", encoding="utf-8")
    for rel_dir in (
        "blackboard",
        "tasks",
        "receipts",
        "milestones",
        "inbox",
        "primers",
        "dispatch",
    ):
        (ws / rel_dir).mkdir(parents=True, exist_ok=True)
        (ws / rel_dir / "junk.txt").write_text("stale\n", encoding="utf-8")

    _clean_workspace(ws)
    for rel in (
        "graph.yaml",
        "planner_events.json",
        "run_manifest.json",
        "runner_manifest.json",
        ".receipt_hmac.key",
        "optimization_report.md",
        "blackboard",
        "tasks",
        "receipts",
        "milestones",
        "inbox",
        "primers",
        "dispatch",
    ):
        assert not (ws / rel).exists(), f"_clean_workspace failed to remove {rel}"

    # 4. `perf-opt-v2 gate l1-bench` returns real exit codes (0 WIN_FAST / 1 LOSS_FAST).
    base_j = tmp_path / "l1_base.json"
    win_j = tmp_path / "l1_win.json"
    loss_j = tmp_path / "l1_loss.json"
    base_j.write_text(
        json.dumps({"x_value": 100.0, "y_value": 1000.0, "failed_requests": 0}), encoding="utf-8"
    )
    win_j.write_text(
        json.dumps({"x_value": 115.0, "y_value": 1150.0, "failed_requests": 0}), encoding="utf-8"
    )
    loss_j.write_text(
        json.dumps({"x_value": 85.0, "y_value": 850.0, "failed_requests": 0}), encoding="utf-8"
    )

    rc_win = run_cli(
        [
            "gate",
            "l1-bench",
            "--harness",
            "custom_cmd",
            "--baseline",
            str(base_j),
            "--candidate",
            str(win_j),
        ]
    )
    assert rc_win == 0
    win_payload = json.loads(capsys.readouterr().out)
    assert win_payload["verdict"] == "WIN_FAST"

    rc_loss = run_cli(
        [
            "gate",
            "l1-bench",
            "--harness",
            "custom_cmd",
            "--baseline",
            str(base_j),
            "--candidate",
            str(loss_j),
        ]
    )
    assert rc_loss == 1
    loss_payload = json.loads(capsys.readouterr().out)
    assert loss_payload["verdict"] == "LOSS_FAST"

    # 5. `perf-opt-v2 gate l2-accuracy` never silently returns 0 on missing args; scores check works.
    rc_missing = run_cli(["gate", "l2-accuracy"])
    assert rc_missing == 2
    capsys.readouterr()

    scores_ok = tmp_path / "scores_ok.json"
    scores_ok.write_text(json.dumps({"gsm8k": 92.5}), encoding="utf-8")
    assert (
        run_cli(["gate", "l2-accuracy", "--scores-json", str(scores_ok), "--min-score", "90.0"])
        == 0
    )
    capsys.readouterr()

    scores_bad = tmp_path / "scores_bad.json"
    scores_bad.write_text(json.dumps({"gsm8k": 82.0}), encoding="utf-8")
    assert (
        run_cli(["gate", "l2-accuracy", "--scores-json", str(scores_bad), "--min-score", "90.0"])
        == 1
    )
    capsys.readouterr()

    # 6. Core CLI subcommands remain registered and legacy spool_adapter session subcommand is gone.
    for cmd_name in (
        "gate",
        "spool",
        "monitor",
        "feedback",
        "metrics",
        "gc",
        "archive",
        "approve",
        "pause",
        "resume",
        "stop",
    ):
        assert cmd_name in SUBCOMMANDS
    assert "session" not in SUBCOMMANDS


def test_workflow_preflight_restart_immutability_and_drift_detection(tmp_path: Path) -> None:
    """Preflight is idempotent across restarts and rejects tampered runner scripts or manifests."""
    from agent_flow.workflows.perf_optimize_v2.execution.runner_bootstrap import (
        RunnerValidationError,
    )

    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_pf"
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=tmp_path / "spool")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    wf1 = PerfOptimizeV2Workflow(spec, ws)
    pf1 = wf1.preflight()
    key1 = (ws / RECEIPT_HMAC_KEY_FILENAME).read_bytes()
    assert len(key1) >= 32

    wf2 = PerfOptimizeV2Workflow(spec, ws)
    pf2 = wf2.preflight()
    assert pf2.runner_manifest.adapter_sha1 == pf1.runner_manifest.adapter_sha1
    assert pf2.manifest["scenario_sha1"] == pf1.manifest["scenario_sha1"]
    assert (ws / RECEIPT_HMAC_KEY_FILENAME).read_bytes() == key1

    (ws / "runner" / "run_bench.sh").write_text(
        "#!/usr/bin/env bash\necho tampered\n", encoding="utf-8"
    )
    (ws / "runner" / "run_bench.sh").chmod(0o755)
    with pytest.raises(RunnerValidationError, match="drifted"):
        PerfOptimizeV2Workflow(spec, ws).preflight()


def test_workflow_matches_exact_slurm_remote_spool_executor_signatures(tmp_path: Path) -> None:
    """Verify exact wire compatibility with SlurmRemoteSpoolExecutor's 4 execution methods."""
    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_exact_sig"
    site_yaml, task_yaml = _write_site_and_task(
        tmp_path,
        repo,
        spool_dir=tmp_path / "spool",
        env_kind="slurm_lease_spool",
    )
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    seen_calls: dict[str, Any] = {}

    class _ExactSignatureRemoteExecutor:
        def free_gpus(self) -> int:
            return 4

        def run_profile_capture(
            self,
            task: Any,
            *,
            runner_dir: Path,
            out_dir: Path,
            extra_env: Any = None,
        ) -> dict[str, Any]:
            seen_calls["profile"] = (task.id, runner_dir.is_dir(), out_dir)
            return {
                "ok": True,
                "rc": 0,
                "provenance_ok": True,
                "raw_result_paths": [],
                "logits_result_path": None,
                "artifacts": {"job_id": "prof-1", "out_dir": str(out_dir)},
                "detail": "profile ok",
            }

        def run_sweep_plan(
            self,
            task: Any,
            *,
            sweep_points: Any,
            runner_dir: Path,
            out_dir: Path,
        ) -> dict[str, Any]:
            seen_calls["sweep"] = (task.id, len(sweep_points), runner_dir.is_dir(), out_dir)
            base_json = _write_agentx_json(
                out_dir / "points" / "c360" / "bench.json",
                x_value=110.0,
                y_value=100000.0,
            )
            return {
                "ok": True,
                "rc": 0,
                "provenance_ok": True,
                "raw_result_paths": [str(base_json)],
                "logits_result_path": None,
                "artifacts": {"job_id": "sweep-1", "out_dir": str(out_dir)},
                "detail": "sweep ok",
            }

        def run_bench_candidate(
            self,
            task: Any,
            *,
            commit_sha: str,
            runner_dir: Path,
            overlay_path: Path | None,
            out_dir: Path,
            run_l1_logits: bool = True,
        ) -> dict[str, Any]:
            seen_calls["bench"] = (task.id, commit_sha, runner_dir.is_dir(), overlay_path, out_dir)
            cand_json = _write_agentx_json(
                out_dir / "bench" / "result.json",
                x_value=125.0,
                y_value=118000.0,
            )
            logits_json = out_dir / "l1" / "logits_result.json"
            logits_json.parent.mkdir(parents=True, exist_ok=True)
            logits_json.write_text(
                json.dumps({"passed": True, "mean_kl": 0.002, "top1_match_rate": 1.0}),
                encoding="utf-8",
            )
            return {
                "ok": True,
                "rc": 0,
                "provenance_ok": True,
                "raw_result_paths": [str(cand_json)],
                "logits_result_path": str(logits_json),
                "artifacts": {"job_id": "bench-1", "out_dir": str(out_dir)},
                "detail": "bench ok",
            }

        def run_milestone_reconcile(
            self,
            task: Any,
            *,
            commit_sha: str,
            runner_dir: Path,
            out_dir: Path,
        ) -> dict[str, Any]:
            seen_calls["milestone"] = (task.id, commit_sha, runner_dir.is_dir(), out_dir)
            return {
                "ok": True,
                "rc": 0,
                "provenance_ok": True,
                "raw_result_paths": [],
                "logits_result_path": None,
                "artifacts": {"job_id": "ms-1", "out_dir": str(out_dir)},
                "detail": "l2 passed",
            }

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        spool_executor=_ExactSignatureRemoteExecutor(),
        enable_challenger=False,
    )
    wf.preflight()

    # 1. profile_capture calls run_profile_capture(task, runner_dir=..., out_dir=...)
    prof_out = wf._run_profile_capture(
        PerfTask(id="prof-x", kind="profile_capture", goal="profile")
    )
    assert prof_out.decision == "DONE"
    assert seen_calls["profile"][0] == "prof-x" and seen_calls["profile"][1] is True

    # 2. Seed baseline via exact run_sweep_plan return dict (raw_result_paths -> frontier point!)
    wf.blackboard.upsert_point(
        OperatingPoint(
            id="opt-x",
            regime="default",
            deployment="agg",
            topology="default",
            gpus=8,
            concurrency=1,
            config_hash="base",
            status="baseline",
            x_value=110.0,
            y_value=100000.0,
        )
    )
    assert wf.integrator is not None
    wt = wf.integrator.open("opt-x")
    (wt / "models" / "fast_op.py").write_text(
        "def run_op(x):\n    return x * 4\n", encoding="utf-8"
    )
    _git(wt, "add", "models/fast_op.py")
    _git(wt, "commit", "-s", "-m", "exact signature test")

    # 3. verify_and_land runs run_bench_candidate -> parses outputs -> HMAC receipt -> merges!
    land_out = wf._run_verify_and_land(
        PerfTask(id="land-x", kind="verify_and_land", goal="verify opt-x", ref="opt-x")
    )
    assert land_out.decision == "DONE", land_out.summary
    assert seen_calls["bench"][0] == "land-x" and seen_calls["bench"][2] is True
    assert wf.blackboard.provisional_owed_count() == 1

    # 4. milestone_reconcile runs run_milestone_reconcile -> HMAC MilestoneReceipt -> clears owed!
    ms_out = wf._run_milestone_reconcile(
        PerfTask(id="ms-x", kind="milestone_reconcile", goal="l2 reconcile")
    )
    assert ms_out.decision == "DONE", ms_out.summary
    assert seen_calls["milestone"][0] == "ms-x" and seen_calls["milestone"][2] is True
    assert wf.blackboard.provisional_owed_count() == 0


def test_workflow_access_preflight_fail_fast_with_guidance_and_skip_flag(
    tmp_path: Path,
) -> None:
    """preflight() checks environment.access before spending tokens/GPUs and fails fast with skill + auth_hint_cmd."""
    from types import SimpleNamespace

    repo = _make_signed_repo(tmp_path)
    site_yaml, task_yaml = _write_site_and_task(
        tmp_path,
        repo,
        spool_dir=tmp_path / "spool",
        env_kind="slurm_lease_spool",
    )
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)
    spec.raw["environment"]["access"] = SimpleNamespace(
        skill="cluster-access-workflow",
        check_cmd="cluster-check --ping",
        reconnect_cmd="cluster-reconnect",
        auth_hint_cmd=("cluster-auth", "login", "--mfa"),
    )

    # 1. When check_cmd + reconnect_cmd fail, preflight() raises RuntimeError with readable
    # skill + shlex-joined auth_hint_cmd guidance.
    cmds_run: list[Any] = []

    def _fail_runner(cmd: Any) -> dict[str, Any]:
        cmds_run.append(cmd)
        return {"returncode": 1, "stdout": "", "stderr": "SSH ControlMaster socket expired"}

    ws_fail = tmp_path / "ws_access_fail"
    wf_fail = PerfOptimizeV2Workflow(spec, ws_fail, access_command_runner=_fail_runner)
    with pytest.raises(RuntimeError) as exc_info:
        wf_fail.preflight()
    msg = str(exc_info.value)
    assert "cluster-access-workflow" in msg
    assert "cluster-auth login --mfa" in msg
    assert cmds_run == ["cluster-check --ping", "cluster-reconnect", "cluster-check --ping"]
    assert not (ws_fail / MANIFEST_FILENAME).exists()

    # 2. skip_access_check=True bypasses the access check for offline validation.
    ws_skip = tmp_path / "ws_access_skip"
    wf_skip = PerfOptimizeV2Workflow(
        spec, ws_skip, skip_access_check=True, access_command_runner=_fail_runner
    )
    pf = wf_skip.preflight()
    assert pf.manifest_path.is_file()

    # 3. Passing check_cmd allows preflight() to succeed.
    ws_ok = tmp_path / "ws_access_ok"
    wf_ok = PerfOptimizeV2Workflow(
        spec,
        ws_ok,
        access_command_runner=lambda _cmd: {"returncode": 0, "stdout": "connected", "stderr": ""},
    )
    assert wf_ok.preflight().manifest_path.is_file()


def test_workflow_unattended_auto_approves_gate_h2_on_challenger_ok_and_audits_ledger_and_report(
    tmp_path: Path,
) -> None:
    """Default autonomy='unattended' auto-approves Gate H2 when Challenger returns OK + valid HMAC receipt."""
    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_unattended_h2"
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=tmp_path / "spool")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)
    assert spec.autonomy == "unattended"

    state: dict[str, Any] = {"planner_turns": 0, "challenger_called": False}

    def _bench_candidate(
        *, task_id: str, commit_sha: str, paired_ab: bool = False
    ) -> dict[str, Any]:
        del commit_sha, paired_ab
        out = _write_agentx_json(tmp_path / f"{task_id}_win.json", x_value=120.0, y_value=120000.0)
        return {
            "harness_output_path": str(out),
            "point_id": "c64",
            "regime": "mid",
            "gpus": 8,
            "concurrency": 64,
            "logits_check_ok": True,
        }

    def _agent(meta: dict[str, Any], prompt: str) -> str:
        role = meta["role"]
        dec_path = _extract_decision_path(prompt)
        if role == "planner":
            state["planner_turns"] += 1
            if state["planner_turns"] == 1:
                gp = _extract_proposed_graph_path(prompt)
                gp.write_text(
                    yaml.safe_dump(
                        {
                            "tasks": [
                                {
                                    "id": "opt-core",
                                    "kind": "optimize",
                                    "goal": "Optimize shared cpp/core.cu",
                                },
                                {
                                    "id": "land-core",
                                    "kind": "verify_and_land",
                                    "goal": "Verify and land opt-core",
                                    "depends_on": ["opt-core"],
                                    "ref": "opt-core",
                                },
                                {
                                    "id": "ms-l2",
                                    "kind": "milestone_reconcile",
                                    "goal": "Reconcile at L2",
                                    "depends_on": ["land-core"],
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
                            "summary": "run shared-core opt + L2 reconcile",
                            "graph_path": str(gp),
                        }
                    ),
                    encoding="utf-8",
                )
                return "planned"
            dec_path.write_text(
                yaml.safe_dump(
                    {"decision": "DONE", "summary": "shared core auto-approved and verified"}
                ),
                encoding="utf-8",
            )
            return "done"

        if role == "optimizer":
            wt = Path(meta["cwd"])
            (wt / "cpp" / "core.cu").write_text("// optimized shared kernel\n", encoding="utf-8")
            _git(wt, "add", "cpp/core.cu")
            _git(wt, "commit", "-s", "-m", "optimize shared core kernel")
            dec_path.write_text(
                yaml.safe_dump({"decision": "CANDIDATE_READY", "summary": "shared core patched"}),
                encoding="utf-8",
            )
            return "ready"

        if role == "challenger":
            state["challenger_called"] = True
            assert meta["fork_from"] is None
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "OK",
                        "summary": "Clean shared core optimization; HMAC receipt + L1 verified.",
                    }
                ),
                encoding="utf-8",
            )
            return "ok"

        raise AssertionError(role)

    class _L2Stub:
        def run_milestone_reconcile(
            self, task: Any, *, commit_sha: str, **_kw: Any
        ) -> dict[str, Any]:
            return {
                "ok": True,
                "commit_sha": commit_sha,
                "bench_passed": True,
                "accuracy_passed": True,
                "accuracy_scores": {"gsm8k": 94.0},
            }

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(_agent),
        bench_candidate_fn=_bench_candidate,
        spool_executor=_L2Stub(),
        poll_s=0.01,
        event_window_s=0.0,
        planner_retry_s=0.01,
    )
    wf.preflight()
    wf.blackboard.upsert_point(
        OperatingPoint(
            id="c64",
            regime="mid",
            deployment="agg",
            topology="tp8",
            gpus=8,
            concurrency=64,
            config_hash="base",
            status="baseline",
            x_value=100.0,
            y_value=100000.0,
        )
    )
    res = wf.run()
    assert res.verdict == "done"
    assert state["challenger_called"] is True
    assert "optimized shared kernel" in (repo / "cpp" / "core.cu").read_text(encoding="utf-8")

    # Audit trail MUST exist in ledger.yaml, optimization_report.md, and milestones.jsonl!
    ledger_raw = yaml.safe_load((ws / "blackboard" / "ledger.yaml").read_text(encoding="utf-8"))
    assert len(ledger_raw["items"]) == 1
    assert ledger_raw["items"][0]["auto_approved_unattended"] is True

    report_text = (ws / REPORT_FILENAME).read_text(encoding="utf-8")
    assert "auto_approved_unattended: true" in report_text

    ms_events = [
        json.loads(line)["event"]
        for line in (ws / "milestones.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert "AUTO_APPROVED_UNATTENDED" in ms_events


def test_workflow_unattended_hard_redlines_never_bypassed(tmp_path: Path) -> None:
    """Hard redlines (denied_paths, locked_invariants, failing receipt) are unbypassable."""
    repo = _make_signed_repo(tmp_path)
    (repo / "secrets").mkdir()
    (repo / "secrets" / "policy.py").write_text("SECRET = 1\n", encoding="utf-8")
    _git(repo, "add", "secrets/policy.py")
    _git(repo, "commit", "-s", "-m", "add denied path file")

    ws = tmp_path / "ws_redlines"
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=tmp_path / "spool")
    raw_task = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
    raw_task["search_space"]["code_policy"]["denied_paths"] = ["secrets/"]
    task_yaml.write_text(yaml.safe_dump(raw_task), encoding="utf-8")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    challenger_calls = 0

    def _always_ok_agent(meta: dict[str, Any], prompt: str) -> str:
        nonlocal challenger_calls
        dec_path = _extract_decision_path(prompt)
        if meta["role"] == "challenger":
            challenger_calls += 1
            dec_path.write_text(
                yaml.safe_dump({"decision": "OK", "summary": "would approve"}),
                encoding="utf-8",
            )
            return "ok"
        raise AssertionError(meta["role"])

    def _bench_loss(*, task_id: str, commit_sha: str, paired_ab: bool = False) -> dict[str, Any]:
        del commit_sha, paired_ab
        out = _write_agentx_json(tmp_path / f"{task_id}_loss.json", x_value=80.0, y_value=80000.0)
        return {
            "harness_output_path": str(out),
            "point_id": "c64",
            "regime": "mid",
            "gpus": 8,
            "concurrency": 64,
            "logits_check_ok": True,
        }

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(_always_ok_agent),
        bench_candidate_fn=_bench_loss,
        autonomy_override="unattended",
    )
    wf.preflight()
    wf.blackboard.upsert_point(
        OperatingPoint(
            id="c64",
            regime="mid",
            deployment="agg",
            topology="tp8",
            gpus=8,
            concurrency=64,
            config_hash="base",
            status="baseline",
            x_value=100.0,
            y_value=100000.0,
        )
    )
    assert wf.integrator is not None

    # 1. denied_paths -> hard rejected even in unattended mode; challenger never approves it.
    wt_denied = wf.integrator.open("opt-denied")
    (wt_denied / "secrets" / "policy.py").write_text("SECRET = 2\n", encoding="utf-8")
    _git(wt_denied, "add", "secrets/policy.py")
    _git(wt_denied, "commit", "-s", "-m", "modify denied path")
    out_denied = wf._run_verify_and_land(
        PerfTask(id="land-denied", kind="verify_and_land", goal="land denied", ref="opt-denied")
    )
    assert out_denied.decision == "GATE_REJECTED"
    assert "SECRET = 1" in (repo / "secrets" / "policy.py").read_text(encoding="utf-8")

    # 2. locked_invariants override in candidate_overlay.yaml -> hard rejected!
    wt_inv = wf.integrator.open("opt-inv")
    (wt_inv / "candidate_overlay.yaml").write_text(
        yaml.safe_dump({"serving_config_patch": {"max_seq_len": 2048}}),
        encoding="utf-8",
    )
    _git(wt_inv, "add", "candidate_overlay.yaml")
    _git(wt_inv, "commit", "-s", "-m", "violate locked invariant")
    out_inv = wf._run_verify_and_land(
        PerfTask(id="land-inv", kind="verify_and_land", goal="land inv", ref="opt-inv")
    )
    assert out_inv.decision == "GATE_REJECTED"

    # 3. approval_required_paths with LOSS_FAST BenchReceipt -> hard rejected BEFORE challenger!
    wt_loss = wf.integrator.open("opt-h2-loss")
    (wt_loss / "cpp" / "core.cu").write_text("// regressed kernel\n", encoding="utf-8")
    _git(wt_loss, "add", "cpp/core.cu")
    _git(wt_loss, "commit", "-s", "-m", "regressed shared core")
    out_loss = wf._run_verify_and_land(
        PerfTask(id="land-h2-loss", kind="verify_and_land", goal="land loss", ref="opt-h2-loss")
    )
    assert out_loss.decision == "GATE_REJECTED"
    assert challenger_calls == 0
    assert "baseline kernel" in (repo / "cpp" / "core.cu").read_text(encoding="utf-8")


def test_workflow_supervised_gate_h2_waits_for_approve_grant_then_replays_merge(
    tmp_path: Path,
) -> None:
    """Verify supervised Gate H2 pauses cleanly and replays merge upon approve --grant.

    Writes pending approval + APPROVAL_NEEDED, enters natural PAUSED, then replays
    integration with approved_paths upon ``perf-opt-v2 approve --grant``.
    """
    import threading
    import time

    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_supervised_h2"
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=tmp_path / "spool")
    raw_task = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
    raw_task["autonomy"] = "supervised"
    task_yaml.write_text(yaml.safe_dump(raw_task), encoding="utf-8")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)
    assert spec.autonomy == "supervised"

    state: dict[str, Any] = {"planner_turns": 0, "challenger_called": False}

    def _bench_win(*, task_id: str, commit_sha: str, paired_ab: bool = False) -> dict[str, Any]:
        del commit_sha, paired_ab
        out = _write_agentx_json(
            tmp_path / f"{task_id}_sup_win.json", x_value=118.0, y_value=118000.0
        )
        return {
            "harness_output_path": str(out),
            "point_id": "c64",
            "regime": "mid",
            "gpus": 8,
            "concurrency": 64,
            "logits_check_ok": True,
        }

    def _agent(meta: dict[str, Any], prompt: str) -> str:
        role = meta["role"]
        dec_path = _extract_decision_path(prompt)
        if role == "planner":
            state["planner_turns"] += 1
            if state["planner_turns"] == 1:
                gp = _extract_proposed_graph_path(prompt)
                gp.write_text(
                    yaml.safe_dump(
                        {
                            "tasks": [
                                {
                                    "id": "opt-sup",
                                    "kind": "optimize",
                                    "goal": "Optimize cpp/core.cu under supervised mode",
                                },
                                {
                                    "id": "land-sup",
                                    "kind": "verify_and_land",
                                    "goal": "Verify and await approval for opt-sup",
                                    "depends_on": ["opt-sup"],
                                    "ref": "opt-sup",
                                },
                                {
                                    "id": "ms-sup",
                                    "kind": "milestone_reconcile",
                                    "goal": "L2 reconcile after human grant",
                                    "depends_on": ["land-sup"],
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
                            "summary": "run supervised shared-core optimization",
                            "graph_path": str(gp),
                        }
                    ),
                    encoding="utf-8",
                )
                return "planned"
            dec_path.write_text(
                yaml.safe_dump({"decision": "DONE", "summary": "human-approved patch landed"}),
                encoding="utf-8",
            )
            return "done"

        if role == "optimizer":
            wt = Path(meta["cwd"])
            (wt / "cpp" / "core.cu").write_text("// supervised approved kernel\n", encoding="utf-8")
            _git(wt, "add", "cpp/core.cu")
            _git(wt, "commit", "-s", "-m", "supervised shared core patch")
            dec_path.write_text(
                yaml.safe_dump({"decision": "CANDIDATE_READY", "summary": "ready for Gate H2"}),
                encoding="utf-8",
            )
            return "ready"

        if role == "challenger":
            state["challenger_called"] = True
            if "L2 Milestone" in prompt:
                dec_path.write_text(
                    yaml.safe_dump(
                        {
                            "decision": "OK",
                            "summary": "L2 milestone accuracy and benchmarks verified.",
                        }
                    ),
                    encoding="utf-8",
                )
                return "ok"
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "ESCALATE_HUMAN",
                        "summary": "Shared core patch looks clean; awaiting human sign-off.",
                        "gate": "Gate H2",
                    }
                ),
                encoding="utf-8",
            )
            return "escalate"

        raise AssertionError(role)

    class _L2Stub:
        def run_milestone_reconcile(
            self, task: Any, *, commit_sha: str, **_kw: Any
        ) -> dict[str, Any]:
            return {
                "ok": True,
                "commit_sha": commit_sha,
                "bench_passed": True,
                "accuracy_passed": True,
                "accuracy_scores": {"gsm8k": 94.5},
            }

    seen_pending: list[dict[str, Any]] = []

    def _external_operator() -> None:
        pending_dir = ws / "approvals" / "pending"
        ms_path = ws / "milestones.jsonl"
        deadline = time.monotonic() + 10.0
        approval_file: Path | None = None
        while time.monotonic() < deadline:
            if pending_dir.is_dir():
                files = sorted(pending_dir.glob("*.json"))
                if (
                    files
                    and ms_path.is_file()
                    and '"waiting_approval"' in ms_path.read_text(encoding="utf-8")
                ):
                    approval_file = files[0]
                    break
            time.sleep(0.02)
        assert approval_file is not None, "pending approval ticket was never written"
        payload = json.loads(approval_file.read_text(encoding="utf-8"))
        seen_pending.append(payload)
        assert payload["task_id"] == "land-sup"
        assert payload["approval_required_paths"] == ["cpp/core.cu"]
        assert payload["challenger"]["decision"] == "ESCALATE_HUMAN"
        assert payload["bench_metrics"]["verdict"] == "WIN_FAST"
        assert "cpp/core.cu" in payload["diff_summary"]

        rc = run_cli(
            [
                "approve",
                "--workspace",
                str(ws),
                "--id",
                payload["approval_id"],
                "--grant",
                "--note",
                "maintainer approved",
            ]
        )
        assert rc == 0

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(_agent),
        bench_candidate_fn=_bench_win,
        spool_executor=_L2Stub(),
        revision_cap=2,
        poll_s=0.01,
        event_window_s=600.0,
        planner_retry_s=0.01,
    )
    wf.preflight()
    wf.blackboard.upsert_point(
        OperatingPoint(
            id="c64",
            regime="mid",
            deployment="agg",
            topology="tp8",
            gpus=8,
            concurrency=64,
            config_hash="base",
            status="baseline",
            x_value=100.0,
            y_value=100000.0,
        )
    )

    op_thread = threading.Thread(target=_external_operator, daemon=True)
    op_thread.start()
    res = wf.run()
    op_thread.join(timeout=10.0)

    assert res.verdict == "done"
    assert state["challenger_called"] is True
    assert len(seen_pending) == 1
    assert "supervised approved kernel" in (repo / "cpp" / "core.cu").read_text(encoding="utf-8")

    ms_events = [
        json.loads(line)["event"]
        for line in (ws / "milestones.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert "APPROVAL_NEEDED" in ms_events
    assert "PAUSED" in ms_events
    assert "APPROVAL_DECIDED" in ms_events
    assert "RESUMED" in ms_events


def test_workflow_passes_num_gpus_and_rejects_submission_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify parse_harness_result receives resolved num_gpus and submission_valid=False is rejected."""
    from agent_flow.workflows.perf_optimize_v2.execution.harness_adapters import HarnessResult
    from agent_flow.workflows.perf_optimize_v2.execution.harness_adapters import (
        parse_harness_result as real_parse_harness_result,
    )
    from agent_flow.workflows.perf_optimize_v2.run import workflow as wf_mod

    repo = _make_signed_repo(tmp_path)
    spool = tmp_path / "spool"
    spool.mkdir()
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=spool)

    # Set seed_configs[0] to TP4 (4 GPUs) while device.gpus_per_node is 8, proving seed_configs[0]
    # takes precedence over device.gpus_per_node when raw_res/task omit gpus.
    task_data = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
    task_data.setdefault("search_space", {})["seed_configs"] = [
        {"name": "agg_tp4_seed", "tensor_parallel_size": 4, "pipeline_parallel_size": 1}
    ]
    task_yaml.write_text(yaml.safe_dump(task_data), encoding="utf-8")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    # AgentX JSON WITHOUT num_gpus inside JSON: total=400_000_000 tokens over 1000s = 400_000 tok/s.
    # For 4 GPUs -> 100_000 tok/s/GPU; for 16 GPUs -> 25_000 tok/s/GPU (never 400_000!).
    def _write_raw_agentx_no_gpus(path: Path, total_tokens: int, x_val: float) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "duration_s": 1000.0,
                    "total_usage_prompt_tokens": int(total_tokens * 0.99),
                    "total_usage_completion_tokens": int(total_tokens * 0.01),
                    "interactivity_tok_s_user": x_val,
                    "failed_requests": 0,
                    "fatal_errors": 0,
                }
            ),
            encoding="utf-8",
        )
        return path

    parse_calls: list[tuple[str, int | None]] = []
    force_invalid_files: set[str] = set()

    def _spy_parse(harness: Any, path: str | Path, **kwargs: Any) -> HarnessResult:
        parse_calls.append((Path(path).name, kwargs.get("num_gpus")))
        res = real_parse_harness_result(harness, path, **kwargs)
        if Path(path).name in force_invalid_files:
            return HarnessResult(
                x_value=res.x_value,
                y_value=res.y_value,
                failed_requests=res.failed_requests,
                fatal_errors=res.fatal_errors,
                dwpd=res.dwpd,
                ttft_p99_ms=res.ttft_p99_ms,
                raw_path=res.raw_path,
                harness=res.harness,
                count_cached_tokens=res.count_cached_tokens,
                num_gpus=res.num_gpus,
                extra_metrics={
                    **res.extra_metrics,
                    "submission_valid": False,
                    "metric_duration_coverage": 0.42,
                },
            )
        return res

    monkeypatch.setattr(wf_mod, "parse_harness_result", _spy_parse)

    # 1. frontier_scout: passes gpus=4 (TP4) and gpus=16 (Disagg) to parse_harness_result.
    tp4_json = _write_raw_agentx_no_gpus(tmp_path / "tp4_c4.json", 400_000_000, 220.0)
    disagg16_json = _write_raw_agentx_no_gpus(tmp_path / "disagg_16g.json", 1_600_000_000, 140.0)

    def _analyst_agent(meta: dict[str, Any], prompt: str) -> str:
        dec_path = _extract_decision_path(prompt)
        dec_path.write_text(
            yaml.safe_dump(
                {
                    "decision": "ANALYSIS_READY",
                    "summary": "2-point sweep ready",
                    "sweep_plan": {
                        "points": [
                            {
                                "point_id": "tp4_c4",
                                "regime": "ull",
                                "deployment": "agg",
                                "topology": "tp4",
                                "gpus": 4,
                                "concurrency": 4,
                            },
                            {
                                "point_id": "disagg_16g",
                                "regime": "max_tput",
                                "deployment": "disagg",
                                "topology": "2p1d",
                                "num_ctx_gpus": 8,
                                "num_gen_gpus": 8,
                                "concurrency": 360,
                            },
                        ]
                    },
                }
            ),
            encoding="utf-8",
        )
        return "ready"

    ws = tmp_path / "ws_gpus"
    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(_analyst_agent),
        sweep_plan_fn=lambda **_kw: {
            "ok": True,
            "raw_result_paths": [str(tp4_json), str(disagg16_json)],
        },
        enable_challenger=False,
    )
    wf.preflight()
    scout_out = wf._run_analyst_task(
        PerfTask(id="scout-1", kind="frontier_scout", goal="scout", gpus=4), None
    )
    assert scout_out.decision == "ANALYSIS_READY"
    assert ("tp4_c4.json", 4) in parse_calls
    assert ("disagg_16g.json", 16) in parse_calls
    pts = {pt.id: pt for pt in wf.blackboard.load_frontier().points}
    assert pts["tp4_c4"].gpus == 4
    assert pts["tp4_c4"].y_value == pytest.approx(100_000.0)
    assert pts["disagg_16g"].gpus == 16
    assert pts["disagg_16g"].y_value == pytest.approx(100_000.0)

    # 2. frontier_scout rejects submission_valid=False point and does NOT upsert it to frontier.
    invalid_scout_json = _write_raw_agentx_no_gpus(
        tmp_path / "invalid_scout.json", 800_000_000, 300.0
    )
    force_invalid_files.add("invalid_scout.json")
    wf._sweep_plan_fn = lambda **_kw: {
        "ok": True,
        "raw_result_paths": [str(invalid_scout_json)],
    }
    bad_scout = wf._run_analyst_task(
        PerfTask(id="scout-invalid", kind="frontier_scout", goal="invalid scout", gpus=4), None
    )
    assert bad_scout.decision == "GATE_REJECTED"
    assert "submission_valid=False" in bad_scout.summary
    assert "tp4_c4" in {pt.id for pt in wf.blackboard.load_frontier().points}
    assert len(wf.blackboard.load_frontier().points) == 2

    # 3. CheckRunner / verify_and_land: resolves num_gpus=4 from seed_configs[0] when raw_res &
    # task omit gpus, and rejects submission_valid=False without merging or advancing frontier!
    assert wf.integrator is not None
    wt_bad = wf.integrator.open("opt-invalid")
    (wt_bad / "models" / "fast_op.py").write_text(
        "def run_op(x):\n    return x * 10\n", encoding="utf-8"
    )
    _git(wt_bad, "add", "models/fast_op.py")
    _git(wt_bad, "commit", "-s", "-m", "candidate with invalid submission")

    invalid_cand_json = _write_raw_agentx_no_gpus(
        tmp_path / "cand_invalid.json", 480_000_000, 250.0
    )
    force_invalid_files.add("cand_invalid.json")
    wf._bench_candidate_fn = lambda **_kw: {
        "ok": True,
        "point_id": "tp4_c4",
        "regime": "ull",
        "raw_result_paths": [str(invalid_cand_json)],
    }
    bad_land = wf._run_verify_and_land(
        PerfTask(id="land-invalid", kind="verify_and_land", goal="land", ref="opt-invalid", gpus=0)
    )
    assert ("cand_invalid.json", 4) in parse_calls
    assert bad_land.decision == "GATE_REJECTED"
    assert "submission_valid=False" in bad_land.summary
    assert "x * 10" not in (repo / "models" / "fast_op.py").read_text(encoding="utf-8")
    assert wf.blackboard.load_frontier().by_id()["tp4_c4"].y_value == pytest.approx(100_000.0)

    # 4. Valid candidate with seed_configs[0] num_gpus=4 computes 480M/1000/4 = 120k (+20% WIN_FAST).
    valid_cand_json = _write_raw_agentx_no_gpus(tmp_path / "cand_valid.json", 480_000_000, 250.0)
    wt_ok = wf.integrator.open("opt-valid")
    (wt_ok / "models" / "fast_op.py").write_text(
        "def run_op(x):\n    return x * 3\n", encoding="utf-8"
    )
    _git(wt_ok, "add", "models/fast_op.py")
    _git(wt_ok, "commit", "-s", "-m", "valid tp4 candidate")
    wf._bench_candidate_fn = lambda **_kw: {
        "ok": True,
        "point_id": "tp4_c4",
        "regime": "ull",
        "raw_result_paths": [str(valid_cand_json)],
    }
    ok_land = wf._run_verify_and_land(
        PerfTask(id="land-valid", kind="verify_and_land", goal="land", ref="opt-valid", gpus=0)
    )
    assert ("cand_valid.json", 4) in parse_calls
    assert ok_land.decision == "DONE", ok_land.summary
    updated_pt = wf.blackboard.load_frontier().by_id()["tp4_c4"]
    assert updated_pt.gpus == 4
    assert updated_pt.y_value == pytest.approx(120_000.0)

    # 5. PerfOptimizeV2Workflow.run() wires on_heartbeat=self._write_heartbeat into orchestrator.
    ws_hb = tmp_path / "ws_wf_hb"

    def _done_agent(_meta: dict[str, Any], prompt: str) -> str:
        dec_path = _extract_decision_path(prompt)
        dec_path.write_text(
            yaml.safe_dump({"decision": "DONE", "summary": "immediate done"}),
            encoding="utf-8",
        )
        return "done"

    wf_hb = PerfOptimizeV2Workflow(
        spec,
        ws_hb,
        backend=FakeDevinBackend(_done_agent),
        poll_s=0.01,
        event_window_s=0.0,
        enable_challenger=False,
    )
    res_hb = wf_hb.run()
    assert res_hb.verdict == "done"
    assert wf_hb.orchestrator is not None
    assert wf_hb.orchestrator._on_heartbeat == wf_hb._write_heartbeat
    assert (ws_hb / "dispatch" / "orchestrator.heartbeat").is_file()


def test_workflow_async_waiting_job_phases_zero_token_collect_and_hmac(
    tmp_path: Path,
) -> None:
    """Async submit_*/collect_* yields WAITING_JOB immediately and finishes at 0 extra LLM tokens."""
    import threading
    import time

    from agent_flow.workflows.perf_optimize_v2.gates.receipt import read_receipt_json
    from agent_flow.workflows.perf_optimize_v2.run.graph import GRAPH_FILENAME, PerfGraph
    from agent_flow.workflows.perf_optimize_v2.run.workflow import ASYNC_JOB_FILENAME

    repo = _make_signed_repo(tmp_path)
    spool = tmp_path / "async_spool"
    (spool / "done").mkdir(parents=True)
    ws = tmp_path / "ws_async"
    site_yaml, task_yaml = _write_site_and_task(
        tmp_path, repo, spool_dir=spool, env_kind="slurm_lease_spool"
    )
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    scout_json = _write_agentx_json(tmp_path / "scout_c64.json", x_value=110.0, y_value=100000.0)
    cand_json = _write_agentx_json(tmp_path / "cand_c64.json", x_value=125.0, y_value=118000.0)
    trace_file = tmp_path / "trace.nsys-rep"
    trace_file.write_bytes(b"nsys-data")

    events_seen: list[str] = []
    async_file_observed: dict[str, bool] = {}
    side_ran_while_scout_waited = False

    class _AsyncSpoolExecutor:
        def __init__(self, spool_dir: Path) -> None:
            self.spool_dir = spool_dir
            self.default_spool_dir = str(spool_dir)
            self.submitted: list[tuple[str, str]] = []
            self.collected: list[tuple[str, int | None]] = []

        def _complete_async(self, job_id: str, task_id: str) -> None:
            def _writer() -> None:
                time.sleep(0.03)
                async_path = ws / "tasks" / task_id / ASYNC_JOB_FILENAME
                async_file_observed[task_id] = async_path.is_file()
                (self.spool_dir / "done" / f"{job_id}.rc").write_text("0\n", encoding="utf-8")

            threading.Thread(target=_writer, daemon=True).start()

        def poll_job(self, _task: Any, job_id: str, _spool: str) -> JobPollResult:
            rc_file = self.spool_dir / "done" / f"{job_id}.rc"
            if not rc_file.is_file():
                return JobPollResult(done=False)
            raw_rc = rc_file.read_text(encoding="utf-8").strip()
            if not raw_rc:
                return JobPollResult(done=False)
            return JobPollResult(done=True, rc=int(raw_rc))

        def submit_sweep_plan(
            self, task: PerfTask, *, sweep_points: list[dict[str, Any]], out_dir: Path, **_kw: Any
        ) -> dict[str, Any]:
            jid = f"sweep-{task.id}"
            self.submitted.append(("sweep", jid))
            events_seen.append(f"submit:{task.id}")
            # Do NOT auto-complete sweep here: sibling side-1 can ONLY run and write .rc
            # after scout-1 releases the single worker slot (max_parallel=2) via WAITING_JOB!
            return {
                "job_id": jid,
                "spool": str(self.spool_dir),
                "out_dir": str(out_dir),
                "num_points": len(sweep_points),
            }

        def collect_sweep_plan(
            self, meta: dict[str, Any], *, rc: int | None = None
        ) -> dict[str, Any]:
            self.collected.append(("sweep", rc))
            events_seen.append(f"collect:{meta['job_id']}:rc={rc}")
            return {
                "ok": rc == 0,
                "rc": rc,
                "raw_result_paths": [str(scout_json)],
                "artifacts": {"out_dir": meta["out_dir"]},
            }

        def submit_profile_capture(
            self, task: PerfTask, *, out_dir: Path, **_kw: Any
        ) -> dict[str, Any]:
            jid = f"profile-{task.id}"
            self.submitted.append(("profile", jid))
            events_seen.append(f"submit:{task.id}")
            self._complete_async(jid, task.id)
            return {"job_id": jid, "spool": str(self.spool_dir), "out_dir": str(out_dir)}

        def collect_profile_capture(
            self, meta: dict[str, Any], *, rc: int | None = None
        ) -> dict[str, Any]:
            self.collected.append(("profile", rc))
            events_seen.append(f"collect:{meta['job_id']}:rc={rc}")
            return {
                "ok": rc == 0,
                "rc": rc,
                "summary": "nsys profile collected asynchronously",
                "artifacts": {"trace_path": str(trace_file)},
            }

        def submit_bench_candidate(
            self, task: PerfTask, *, commit_sha: str, out_dir: Path, **_kw: Any
        ) -> dict[str, Any]:
            jid = f"bench-{task.id}"
            self.submitted.append(("bench", jid))
            events_seen.append(f"submit:{task.id}")
            self._complete_async(jid, task.id)
            return {
                "job_id": jid,
                "spool": str(self.spool_dir),
                "commit_sha": commit_sha,
                "out_dir": str(out_dir),
            }

        def collect_bench_candidate(
            self, meta: dict[str, Any], *, rc: int | None = None
        ) -> dict[str, Any]:
            self.collected.append(("bench", rc))
            events_seen.append(f"collect:{meta['job_id']}:rc={rc}")
            return {
                "ok": rc == 0,
                "rc": rc,
                "point_id": "c64",
                "regime": "mid",
                "deployment": "agg",
                "topology": "tp8",
                "gpus": 8,
                "concurrency": 64,
                "raw_result_paths": [str(cand_json)],
                "logits_check_ok": True,
                "artifacts": {"out_dir": meta["out_dir"]},
            }

        def submit_milestone_reconcile(
            self, task: PerfTask, *, commit_sha: str, out_dir: Path, **_kw: Any
        ) -> dict[str, Any]:
            jid = f"ms-{task.id}"
            self.submitted.append(("milestone", jid))
            events_seen.append(f"submit:{task.id}")
            self._complete_async(jid, task.id)
            return {
                "job_id": jid,
                "spool": str(self.spool_dir),
                "commit_sha": commit_sha,
                "out_dir": str(out_dir),
            }

        def collect_milestone_reconcile(
            self, meta: dict[str, Any], *, rc: int | None = None
        ) -> dict[str, Any]:
            self.collected.append(("milestone", rc))
            events_seen.append(f"collect:{meta['job_id']}:rc={rc}")
            return {
                "ok": rc == 0,
                "bench_passed": True,
                "accuracy_passed": True,
                "accuracy_scores": {"mmlu_pro": 0.78},
                "commit_sha": meta["commit_sha"],
                "artifacts": {"out_dir": meta["out_dir"]},
            }

    role_counts: dict[str, int] = {"planner": 0, "analyst": 0, "optimizer": 0}

    def _agent(meta: dict[str, Any], prompt: str) -> str:
        nonlocal side_ran_while_scout_waited
        role = meta["role"]
        role_counts[role] = role_counts.get(role, 0) + 1
        dec_path = _extract_decision_path(prompt)
        if role == "planner":
            if role_counts["planner"] == 1:
                gpath = _extract_proposed_graph_path(prompt)
                gpath.write_text(
                    yaml.safe_dump(
                        {
                            "tasks": [
                                {
                                    "id": "scout-1",
                                    "kind": "frontier_scout",
                                    "goal": "scout baseline",
                                    "resources": {"gpus": 8, "pool": "bench", "est_minutes": 60},
                                },
                                {
                                    "id": "side-1",
                                    "kind": "prescreen",
                                    "goal": "sibling prescreen verifying slot release",
                                    "depends_on_soft": ["scout-1"],
                                    "resources": {"gpus": 0, "pool": "dev", "est_minutes": 5},
                                },
                                {
                                    "id": "prof-1",
                                    "kind": "profile_capture",
                                    "goal": "capture trace",
                                    "depends_on": ["scout-1"],
                                    "resources": {"gpus": 8, "pool": "bench"},
                                },
                                {
                                    "id": "opt-1",
                                    "kind": "optimize",
                                    "goal": "speed up fast_op",
                                    "depends_on": ["prof-1"],
                                    "resources": {"gpus": 0, "pool": "dev"},
                                },
                                {
                                    "id": "land-1",
                                    "kind": "verify_and_land",
                                    "goal": "bench and land opt-1",
                                    "ref": "opt-1",
                                    "depends_on": ["opt-1"],
                                    "resources": {"gpus": 0, "pool": "bench"},
                                },
                                {
                                    "id": "ms-1",
                                    "kind": "milestone_reconcile",
                                    "goal": "reconcile milestone",
                                    "depends_on": ["land-1"],
                                    "resources": {"gpus": 8, "pool": "bench"},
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
                            "summary": "created async campaign graph with sibling slot-release task",
                            "graph_path": str(gpath),
                        }
                    ),
                    encoding="utf-8",
                )
            else:
                dec_path.write_text(
                    yaml.safe_dump({"decision": "DONE", "summary": "campaign reconciled"}),
                    encoding="utf-8",
                )
            return "planner ok"

        if role == "analyst":
            if "side-1" in str(dec_path):
                # Runs ONLY after scout-1 freed the single worker slot via WAITING_JOB!
                saved_graph = PerfGraph.load(ws / GRAPH_FILENAME)
                assert saved_graph.by_id()["scout-1"].status == "waiting_job"
                async_file_observed["scout-1"] = (
                    ws / "tasks" / "scout-1" / ASYNC_JOB_FILENAME
                ).is_file()
                side_ran_while_scout_waited = True
                (spool / "done" / "sweep-scout-1.rc").write_text("0\n", encoding="utf-8")
                dec_path.write_text(
                    yaml.safe_dump(
                        {
                            "decision": "ANALYSIS_READY",
                            "summary": "sibling prescreen completed while scout waited",
                        }
                    ),
                    encoding="utf-8",
                )
                return "side analyst ok"
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "ANALYSIS_READY",
                        "summary": "baseline sweep plan ready",
                        "sweep_plan": {
                            "points": [
                                {
                                    "point_id": "c64",
                                    "regime": "mid",
                                    "deployment": "agg",
                                    "topology": "tp8",
                                    "gpus": 8,
                                    "concurrency": 64,
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            return "analyst ok"

        if role == "optimizer":
            cwd = Path(meta["cwd"])
            (cwd / "models" / "fast_op.py").write_text(
                "def run_op(x):\n    return x * 2 + 1\n", encoding="utf-8"
            )
            _git(cwd, "add", "models/fast_op.py")
            _git(cwd, "commit", "-s", "-m", "async bench candidate optimization")
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "CANDIDATE_READY",
                        "summary": "implemented fast_op optimization",
                    }
                ),
                encoding="utf-8",
            )
            return "optimizer ok"

        raise AssertionError(f"unexpected role {role}")

    async_exec = _AsyncSpoolExecutor(spool)
    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(_agent),
        spool_executor=async_exec,
        enable_challenger=False,
        max_parallel=2,  # Single worker slot proves WAITING_JOB releases slot for side-1!
        poll_s=0.01,
        event_window_s=0.0,
        planner_retry_s=0.01,
    )
    result = wf.run()

    assert result.verdict == "done"
    assert result.e2e_reconcile_owed == 0
    assert side_ran_while_scout_waited is True
    # Analyst ran once for scout-1 + once for side-1: async collect_sweep_plan spent 0 LLM tokens!
    assert role_counts["analyst"] == 2
    assert role_counts["optimizer"] == 1
    assert async_exec.submitted == [
        ("sweep", "sweep-scout-1"),
        ("profile", "profile-prof-1"),
        ("bench", "bench-land-1"),
        ("milestone", "ms-ms-1"),
    ]
    assert async_exec.collected == [
        ("sweep", 0),
        ("profile", 0),
        ("bench", 0),
        ("milestone", 0),
    ]
    # Every async phase persisted async_job.json during WAITING_JOB and cleaned it up after collect.
    for tid in ("scout-1", "prof-1", "land-1", "ms-1"):
        assert async_file_observed.get(tid) is True, f"async_job.json missing while waiting: {tid}"
        assert not (ws / "tasks" / tid / ASYNC_JOB_FILENAME).exists()

    # Verify HMAC BenchReceipt issued, candidate landed, and frontier promoted to verified!
    rcpt_path = ws / "receipts" / "opt-1.json"
    assert rcpt_path.is_file()
    rcpt = read_receipt_json(rcpt_path)
    assert isinstance(rcpt, BenchReceipt)
    assert rcpt.verdict == "WIN_FAST"
    assert "x * 2 + 1" in (repo / "models" / "fast_op.py").read_text(encoding="utf-8")

    frontier = wf.blackboard.load_frontier()
    pt = frontier.by_id()["c64"]
    assert pt.status == "verified"
    assert pt.y_value == pytest.approx(118000.0)


def test_workflow_startup_reconcile_orphaned_pending_and_auto_lease_wiring(
    tmp_path: Path,
) -> None:
    """Startup recovery cancels orphaned pending scripts and wires auto-lease ticks."""
    import threading
    import time

    from agent_flow.workflows.perf_optimize_v2.run.graph import GRAPH_FILENAME, PerfGraph

    repo = _make_signed_repo(tmp_path)
    spool = tmp_path / "spool_recovery"
    for sub in ("pending", "done", "cancel"):
        (spool / sub).mkdir(parents=True)
    ws = tmp_path / "ws_recovery"
    ws.mkdir(parents=True)

    # Seed pending/ with one active waiting_job script and two historical orphans.
    (spool / "pending" / "job-active-1.sh").write_text(
        "#!/bin/bash\necho active\n", encoding="utf-8"
    )
    (spool / "pending" / "job-orphan-a.sh").write_text(
        "#!/bin/bash\necho old-a\n", encoding="utf-8"
    )
    (spool / "pending" / "job-orphan-b.sh").write_text(
        "#!/bin/bash\necho old-b\n", encoding="utf-8"
    )

    # Seed persisted graph.yaml: one waiting_job, one done.
    PerfGraph(
        tasks=[
            PerfTask(
                id="prof-wait",
                kind="profile_capture",
                goal="active waiting profile",
                status="waiting_job",
                waiting_job_id="job-active-1",
                waiting_spool=str(spool),
            ),
            PerfTask(
                id="prof-done",
                kind="profile_capture",
                goal="already done",
                status="done",
            ),
        ]
    ).save(ws / GRAPH_FILENAME)

    # Also persist async_job.json for prof-wait so it resumes cleanly at 0 tokens once done.
    async_meta_path = ws / "tasks" / "prof-wait" / "async_job.json"
    async_meta_path.parent.mkdir(parents=True, exist_ok=True)
    async_meta_path.write_text(
        json.dumps(
            {
                "phase": "profile_capture",
                "task_id": "prof-wait",
                "job_id": "job-active-1",
                "spool": str(spool),
                "meta": {"job_id": "job-active-1", "spool": str(spool)},
                "context": {},
            }
        ),
        encoding="utf-8",
    )

    reconcile_calls: list[set[str]] = []
    lease_calls: list[int] = []

    class _RecoveryExecutor:
        def __init__(self, spool_dir: Path) -> None:
            self.spool_dir = spool_dir
            self.default_spool_dir = str(spool_dir)

        def reconcile_orphaned_pending(self, active_job_ids: set[str]) -> list[str]:
            reconcile_calls.append(set(active_job_ids))
            cancelled: list[str] = []
            for script in sorted((self.spool_dir / "pending").glob("*.sh")):
                jid = script.stem
                if jid not in active_job_ids:
                    script.rename(self.spool_dir / "cancel" / script.name)
                    cancelled.append(jid)
            return cancelled

        def ensure_capacity_for_pending(self) -> dict[str, Any]:
            lease_calls.append(len(lease_calls) + 1)
            if len(lease_calls) == 1:
                return {
                    "action": "PROVISIONED",
                    "job_id": "778899",
                    "nodes": 2,
                    "wall_time": "04:00:00",
                    "reason": "auto-provisioned 2-node lease",
                }
            return {"action": "NOOP", "job_id": "", "nodes": 0, "wall_time": "", "reason": "ok"}

        def poll_job(self, _task: Any, job_id: str, _spool: str) -> JobPollResult:
            rc_file = self.spool_dir / "done" / f"{job_id}.rc"
            if not rc_file.is_file():
                return JobPollResult(done=False)
            raw_rc = rc_file.read_text(encoding="utf-8").strip()
            if not raw_rc:
                return JobPollResult(done=False)
            return JobPollResult(done=True, rc=int(raw_rc))

        def submit_profile_capture(self, **_kw: Any) -> dict[str, Any]:
            raise AssertionError("should resume existing waiting_job without re-submitting")

        def collect_profile_capture(
            self, _meta: dict[str, Any], *, rc: int | None = None
        ) -> dict[str, Any]:
            return {"ok": rc == 0, "summary": "collected recovered profile"}

    site_yaml, task_yaml = _write_site_and_task(
        tmp_path, repo, spool_dir=spool, env_kind="slurm_lease_spool"
    )
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    def _finish_active_job() -> None:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not lease_calls:
            time.sleep(0.01)
        (spool / "done" / "job-active-1.rc").write_text("0\n", encoding="utf-8")

    finisher = threading.Thread(target=_finish_active_job, daemon=True)
    finisher.start()

    def _done_planner(_meta: dict[str, Any], prompt: str) -> str:
        dec_path = _extract_decision_path(prompt)
        dec_path.write_text(
            yaml.safe_dump({"decision": "DONE", "summary": "recovered campaign done"}),
            encoding="utf-8",
        )
        return "done"

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(_done_planner),
        spool_executor=_RecoveryExecutor(spool),
        enable_challenger=False,
        enable_auto_lease=True,
        lease_tick_interval_s=0.02,
        poll_s=0.01,
        event_window_s=0.0,
    )
    res = wf.run()
    finisher.join(timeout=5.0)

    assert res.verdict == "done"
    assert reconcile_calls == [{"job-active-1"}]
    # Active job stays in pending/; orphans were moved to cancel/!
    assert (spool / "pending" / "job-active-1.sh").is_file()
    assert not (spool / "pending" / "job-orphan-a.sh").exists()
    assert not (spool / "pending" / "job-orphan-b.sh").exists()
    assert (spool / "cancel" / "job-orphan-a.sh").is_file()
    assert (spool / "cancel" / "job-orphan-b.sh").is_file()

    # Auto-lease invoked delegated ensure_capacity_for_pending and emitted LEASE_PROVISIONED milestone!
    assert len(lease_calls) >= 1
    ms_records = [
        json.loads(line)
        for line in (ws / "milestones.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(
        r.get("event") == "LEASE_PROVISIONED" and r.get("job_id") == "778899" for r in ms_records
    )

    # Default enable_auto_lease=False returns None from _build_lease_tick_fn!
    wf_default = PerfOptimizeV2Workflow(spec, tmp_path / "ws_default_off")
    assert wf_default.enable_auto_lease is False
    assert wf_default._build_lease_tick_fn(default_spool=str(spool)) is None


def test_workflow_lease_tick_delegates_and_updates_ops_memory(
    tmp_path: Path,
) -> None:
    """Verify _build_lease_tick_fn delegates to custom executor/callback and syncs ops_memory."""
    repo = _make_signed_repo(tmp_path)
    spool = tmp_path / "spool_multi"
    spool.mkdir(parents=True)
    site_yaml, task_yaml = _write_site_and_task(
        tmp_path, repo, spool_dir=spool, env_kind="slurm_lease_spool"
    )
    site_data = yaml.safe_load(site_yaml.read_text(encoding="utf-8"))
    site_data["environment"]["lease"]["max_nodes"] = 4
    site_data["environment"]["lease"]["max_concurrent_leases"] = 3
    site_yaml.write_text(yaml.safe_dump(site_data), encoding="utf-8")

    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)
    assert spec.environment is not None and spec.environment.lease is not None
    assert spec.environment.lease.max_nodes == 4
    assert spec.environment.lease.max_concurrent_leases == 3

    calls: list[int] = []

    class _LeaseExec:
        def ensure_capacity_for_pending(self) -> dict[str, Any]:
            calls.append(len(calls) + 1)
            return {
                "action": "PROVISIONED",
                "site_id": "site-alpha",
                "job_id": "889900",
                "nodes": 1,
                "wall_time": "02:00:00",
                "reason": "provisioned 1-node lease 889900",
            }

    wf = PerfOptimizeV2Workflow(
        spec, tmp_path / "ws_multi", spool_executor=_LeaseExec(), enable_auto_lease=True
    )
    tick_fn = wf._build_lease_tick_fn(default_spool=str(spool))
    assert tick_fn is not None

    result = tick_fn()
    assert result is not None
    assert result["action"] == "PROVISIONED"
    assert result["job_id"] == "889900"
    assert result["nodes"] == 1
    assert result["wall_time"] == "02:00:00"
    assert len(calls) == 1
    health = wf.ops_memory.get_site_health("site-alpha")
    assert health is not None and health["status"] == "healthy"


def test_workflow_multi_site_lease_tick_delegation_and_provenance_audit(
    tmp_path: Path,
) -> None:
    """PerfOptimizeV2Workflow delegates lease ticks and audits site_id/interconnect into receipts."""
    import threading
    import time

    from agent_flow.workflows.perf_optimize_v2.gates.receipt import read_receipt_json
    from agent_flow.workflows.perf_optimize_v2.run.graph import GRAPH_FILENAME, PerfGraph

    repo = _make_signed_repo(tmp_path)
    mnt_a = tmp_path / "mnt_site_a"
    mnt_b = tmp_path / "mnt_site_b"
    for mnt in (mnt_a, mnt_b):
        for sub in ("pending", "running", "done", "logs", "cancel", "watchers"):
            (mnt / "spools" / "bench" / sub).mkdir(parents=True, exist_ok=True)
        (mnt / "runs").mkdir(parents=True, exist_ok=True)

    remote_root_a = "/shared/site-a/perf-opt"
    remote_root_b = "/shared/site-b/perf-opt"
    remote_spool_a = f"{remote_root_a}/spools/bench"
    remote_spool_b = f"{remote_root_b}/spools/bench"
    local_spool_b = mnt_b / "spools" / "bench"

    site_yaml, task_yaml = _write_site_and_task(
        tmp_path,
        repo,
        spool_dir=mnt_a / "spools" / "bench",
        env_kind="slurm_lease_spool",
    )
    task_spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    ws = tmp_path / "ws_multi_site_wf"
    ws.mkdir(parents=True)

    sweep_out_dir = ws / "tasks" / "scout-1" / "sweep"
    sweep_json = _write_agentx_json(
        sweep_out_dir / "points" / "c64" / "bench_result.json",
        x_value=48.0,
        y_value=1450.0,
        num_gpus=4,
    )
    (sweep_out_dir / "provenance.json").write_text(
        json.dumps({"ok": True}),
        encoding="utf-8",
    )

    multi_lease_calls: list[str] = []

    class _MultiSiteAgentExecutor(AgentDrivenExecutor):
        def ensure_capacity_for_pending(self) -> dict[str, Any]:
            multi_lease_calls.append("site-b")
            if len(multi_lease_calls) == 1:
                return {
                    "action": "PROVISIONED",
                    "site_id": "site-b",
                    "interconnect_class": "roce",
                    "job_id": "90421",
                    "nodes": 2,
                    "wall_time": "04:00:00",
                    "reason": "provisioned 2-node lease on site-b",
                    "pending_jobs": ["sweep-job-1"],
                }
            return {"action": "NOOP", "site_id": "site-b", "reason": "idle"}

    multi_exec = _MultiSiteAgentExecutor(
        workspace=ws,
        ops_memory=OpsMemoryStore(ws / "ops_memory"),
        dispatch_fn=lambda req: ExecutorJobHandle(
            job_id="unused",
            watch_path=f"{req.out_dir}/done.rc",
            site_id="site-b",
        ),
        task_spec=task_spec,
        site_specs={
            "site-a": {"gpus_per_node": 4, "max_nodes": 4, "spool_dir": remote_spool_a},
            "site-b": {"gpus_per_node": 4, "max_nodes": 8, "spool_dir": remote_spool_b},
        },
        mount_map=MountPathMapper(((remote_root_a, str(mnt_a)), (remote_root_b, str(mnt_b)))),
    )

    PerfGraph(
        tasks=[
            PerfTask(
                id="scout-1",
                kind="frontier_scout",
                goal="Scout baseline on multi-site",
                status="waiting_job",
                waiting_job_id="sweep-job-1",
                waiting_spool=remote_spool_b,
            )
        ]
    ).save(ws / GRAPH_FILENAME)
    (local_spool_b / "pending" / "sweep-job-1.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    async_meta_path = ws / "tasks" / "scout-1" / "async_job.json"
    async_meta_path.parent.mkdir(parents=True, exist_ok=True)
    async_meta_path.write_text(
        json.dumps(
            {
                "phase": "frontier_scout",
                "task_id": "scout-1",
                "job_id": "sweep-job-1",
                "spool": remote_spool_b,
                "meta": {
                    "job_id": "sweep-job-1",
                    "spool": remote_spool_b,
                    "watch_path": f"{remote_spool_b}/done/sweep-job-1.rc",
                    "site_id": "site-b",
                    "interconnect_class": "roce",
                    "out_dir": str(sweep_out_dir),
                    "log_path": f"{remote_spool_b}/logs/sweep-job-1.log",
                },
                "context": {
                    "decision": "ANALYSIS_READY",
                    "summary": "Multi-site sweep done",
                    "payload": {},
                    "sweep_points": [{"point_id": "c64", "concurrency": 64, "gpus": 4}],
                },
            }
        ),
        encoding="utf-8",
    )

    def _finish_sweep_after_lease() -> None:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and "site-b" not in multi_lease_calls:
            time.sleep(0.01)
        (local_spool_b / "pending" / "sweep-job-1.sh").unlink(missing_ok=True)
        (local_spool_b / "done" / "sweep-job-1.rc").write_text("0\n", encoding="utf-8")
        (local_spool_b / "done" / "sweep-job-1.json").write_text(
            json.dumps({"rc": 0}), encoding="utf-8"
        )

    finisher = threading.Thread(target=_finish_sweep_after_lease, daemon=True)
    finisher.start()

    def _done_planner(_meta: dict[str, Any], prompt: str) -> str:
        dec_path = _extract_decision_path(prompt)
        dec_path.write_text(
            yaml.safe_dump({"decision": "DONE", "summary": "multi-site campaign complete"}),
            encoding="utf-8",
        )
        return "done"

    wf = PerfOptimizeV2Workflow(
        task_spec,
        ws,
        backend=FakeDevinBackend(_done_planner),
        spool_executor=multi_exec,
        enable_challenger=False,
        enable_auto_lease=True,
        lease_tick_interval_s=0.02,
        poll_s=0.01,
        event_window_s=0.0,
    )
    result = wf.run()
    finisher.join(timeout=5.0)
    assert result.verdict == "done"

    # 1. milestones.jsonl recorded LEASE_PROVISIONED with site_id="site-b" and interconnect_class="roce".
    ms_records = [
        json.loads(line)
        for line in (ws / "milestones.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(
        rec.get("event") == "LEASE_PROVISIONED"
        and rec.get("site_id") == "site-b"
        and rec.get("interconnect_class") == "roce"
        and rec.get("job_id") == "90421"
        for rec in ms_records
    ), f"missing multi-site LEASE_PROVISIONED in {ms_records}"

    # 2. Collected sweep OperatingPoint carries site_id + interconnect_class in metrics.
    frontier = wf.blackboard.load_frontier()
    c64_pts = [pt for pt in frontier.points if pt.id == "c64"]
    assert len(c64_pts) == 1
    assert c64_pts[0].metrics.get("site_id") == "site-b"
    assert c64_pts[0].metrics.get("interconnect_class") == "roce"
    assert sweep_json.is_file()

    # 3. collect_bench_candidate -> HMAC BenchReceipt also retains site_id + interconnect_class.
    bench_out_dir = ws / "tasks" / "opt-ms" / "bench"
    _write_agentx_json(
        bench_out_dir / "bench_result.json",
        x_value=52.0,
        y_value=1650.0,
        num_gpus=4,
    )
    (bench_out_dir / "provenance.json").write_text(
        json.dumps({"ok": True}),
        encoding="utf-8",
    )
    (local_spool_b / "done" / "bench-job-1.rc").write_text("0\n", encoding="utf-8")
    (local_spool_b / "done" / "bench-job-1.json").write_text(
        json.dumps({"rc": 0}), encoding="utf-8"
    )
    assert wf.integrator is not None
    tree = wf.integrator.open("opt-ms")
    (tree / "models" / "fast_op.py").write_text(
        "def run_op(x):\n    return x * 3\n", encoding="utf-8"
    )
    _git(tree, "add", "-A")
    _git(tree, "commit", "-s", "-m", "candidate on site-b")
    cand_sha = _git(tree, "rev-parse", "HEAD")

    bench_task = PerfTask(
        id="land-opt-ms", kind="verify_and_land", goal="verify opt-ms", ref="opt-ms"
    )
    outcome, receipt, _ctx = wf._collect_async_bench_candidate(
        bench_task,
        {
            "phase": "verify_and_land",
            "task_id": "land-opt-ms",
            "job_id": "bench-job-1",
            "spool": remote_spool_b,
            "meta": {
                "job_id": "bench-job-1",
                "spool": remote_spool_b,
                "watch_path": f"{remote_spool_b}/done/bench-job-1.rc",
                "site_id": "site-b",
                "interconnect_class": "roce",
                "out_dir": str(bench_out_dir),
                "log_path": f"{remote_spool_b}/logs/bench-job-1.log",
            },
            "context": {
                "target_task_id": "opt-ms",
                "branch": wf.integrator.branch("opt-ms"),
                "commit_sha": cand_sha,
                "stage": "single_arm",
            },
        },
        job_rc=0,
    )
    assert outcome is None
    assert receipt is not None
    assert receipt.metrics.get("site_id") == "site-b"
    assert receipt.metrics.get("interconnect_class") == "roce"
    persisted = read_receipt_json(ws / "receipts" / "opt-ms.json")
    assert isinstance(persisted, BenchReceipt)
    assert persisted.metrics.get("site_id") == "site-b"
    assert persisted.metrics.get("interconnect_class") == "roce"


def test_workflow_async_guard_resuspends_active_job_and_collects_only_when_done(
    tmp_path: Path,
) -> None:
    """Persisted async_job.json without resume_context rc must poll_job and re-suspend if active."""
    from agent_flow.workflows.perf_optimize_v2.run.workflow import ASYNC_JOB_FILENAME

    repo = _make_signed_repo(tmp_path)
    spool = tmp_path / "guard_spool"
    spool.mkdir()
    ws = tmp_path / "ws_guard"
    site_yaml, task_yaml = _write_site_and_task(
        tmp_path, repo, spool_dir=spool, env_kind="slurm_lease_spool"
    )
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    scout_json = _write_agentx_json(tmp_path / "guard_scout.json", x_value=100.0, y_value=100000.0)
    cand_json = _write_agentx_json(tmp_path / "guard_cand.json", x_value=120.0, y_value=120000.0)
    cand_opt_json = _write_agentx_json(
        tmp_path / "guard_cand_opt.json", x_value=140.0, y_value=150000.0
    )
    trace_file = tmp_path / "guard_trace.nsys-rep"
    trace_file.write_bytes(b"trace")

    done_jobs: dict[str, int] = {}
    poll_calls: list[tuple[str, str]] = []
    collect_calls: list[tuple[str, str, int | None]] = []
    logs: list[str] = []

    class _GuardExecutor:
        def poll_job(self, _task: Any, job_id: str, spool_arg: str) -> JobPollResult:
            poll_calls.append((job_id, spool_arg))
            if job_id in done_jobs:
                return JobPollResult(done=True, rc=done_jobs[job_id], detail="finished")
            return JobPollResult(done=False, rc=None, detail=f"running/{job_id}.sh")

        def submit_sweep_plan(self, **_kw: Any) -> dict[str, Any]:
            raise AssertionError("must not re-submit active frontier_scout job")

        def collect_sweep_plan(
            self, meta: dict[str, Any], *, rc: int | None = None
        ) -> dict[str, Any]:
            collect_calls.append(("frontier_scout", meta["job_id"], rc))
            return {"ok": rc == 0, "rc": rc, "raw_result_paths": [str(scout_json)]}

        def submit_profile_capture(self, **_kw: Any) -> dict[str, Any]:
            raise AssertionError("must not re-submit active profile_capture job")

        def collect_profile_capture(
            self, meta: dict[str, Any], *, rc: int | None = None
        ) -> dict[str, Any]:
            collect_calls.append(("profile_capture", meta["job_id"], rc))
            return {
                "ok": rc == 0,
                "rc": rc,
                "summary": "profile ok",
                "artifacts": {"trace_path": str(trace_file)},
            }

        def submit_bench_candidate(self, **_kw: Any) -> dict[str, Any]:
            raise AssertionError("must not re-submit active verify_and_land job")

        def collect_bench_candidate(
            self, meta: dict[str, Any], *, rc: int | None = None
        ) -> dict[str, Any]:
            collect_calls.append(("verify_and_land", meta["job_id"], rc))
            res_json = cand_opt_json if meta["job_id"] == "job-opt-active" else cand_json
            return {
                "ok": rc == 0,
                "rc": rc,
                "provenance_ok": True,
                "point_id": "c64",
                "regime": "mid",
                "gpus": 8,
                "concurrency": 64,
                "raw_result_paths": [str(res_json)],
                "logits_check_ok": True,
            }

        def submit_milestone_reconcile(self, **_kw: Any) -> dict[str, Any]:
            raise AssertionError("must not re-submit active milestone_reconcile job")

        def collect_milestone_reconcile(
            self, meta: dict[str, Any], *, rc: int | None = None
        ) -> dict[str, Any]:
            collect_calls.append(("milestone_reconcile", meta["job_id"], rc))
            return {
                "ok": rc == 0,
                "bench_passed": True,
                "accuracy_passed": True,
                "commit_sha": meta["commit_sha"],
            }

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        spool_executor=_GuardExecutor(),
        enable_challenger=False,
        log=logs.append,
    )
    wf.preflight()
    assert wf.integrator is not None

    # Seed candidate commits for verify_and_land and optimize phases.
    wt_land = wf.integrator.open("opt-guard-land")
    (wt_land / "models" / "fast_op.py").write_text(
        "def run_op(x):\n    return x * 2\n", encoding="utf-8"
    )
    _git(wt_land, "add", "models/fast_op.py")
    _git(wt_land, "commit", "-s", "-m", "guard verify_and_land candidate")
    sha_land = _git(wt_land, "rev-parse", "HEAD")

    wt_opt = wf.integrator.open("opt-guard-inline")
    (wt_opt / "models" / "fast_op.py").write_text(
        "def run_op(x):\n    return x * 3\n", encoding="utf-8"
    )
    _git(wt_opt, "add", "models/fast_op.py")
    _git(wt_opt, "commit", "-s", "-m", "guard optimize inline candidate")
    sha_opt = _git(wt_opt, "rev-parse", "HEAD")

    phase_cases: list[tuple[str, PerfTask, str, dict[str, Any], dict[str, Any]]] = [
        (
            "frontier_scout",
            PerfTask(id="scout-g", kind="frontier_scout", goal="scout"),
            "job-scout-active",
            {"job_id": "job-scout-active", "spool": str(spool)},
            {
                "decision": "ANALYSIS_READY",
                "summary": "scout done",
                "payload": {},
                "sweep_points": [
                    {"point_id": "c64", "regime": "mid", "gpus": 8, "concurrency": 64}
                ],
            },
        ),
        (
            "profile_capture",
            PerfTask(id="prof-g", kind="profile_capture", goal="profile"),
            "job-prof-active",
            {"job_id": "job-prof-active", "spool": str(spool)},
            {},
        ),
        (
            "verify_and_land",
            PerfTask(id="land-g", kind="verify_and_land", goal="land", ref="opt-guard-land"),
            "job-land-active",
            {"job_id": "job-land-active", "spool": str(spool)},
            {
                "target_task_id": "opt-guard-land",
                "branch": wf.integrator.branch("opt-guard-land"),
                "commit_sha": sha_land,
                "stage": "single_arm",
            },
        ),
        (
            "verify_and_land",
            PerfTask(id="opt-guard-inline", kind="optimize", goal="opt inline"),
            "job-opt-active",
            {"job_id": "job-opt-active", "spool": str(spool)},
            {
                "target_task_id": "opt-guard-inline",
                "branch": wf.integrator.branch("opt-guard-inline"),
                "commit_sha": sha_opt,
                "stage": "single_arm",
                "base_payload": {"summary": "inline opt"},
            },
        ),
        (
            "milestone_reconcile",
            PerfTask(id="ms-g", kind="milestone_reconcile", goal="milestone"),
            "job-ms-active",
            {
                "job_id": "job-ms-active",
                "spool": str(spool),
                "commit_sha": _git(repo, "rev-parse", "HEAD"),
            },
            {},
        ),
    ]

    for phase, task_obj, job_id, meta, ctx in phase_cases:
        wf._write_async_job(
            task_obj.id,
            phase=phase,
            job_id=job_id,
            spool=str(spool),
            meta=meta,
            context=ctx,
        )
        async_path = ws / "tasks" / task_obj.id / ASYNC_JOB_FILENAME
        assert async_path.is_file()

        # 1. Both resume_context=None (hot-restart pending) and resume_hint without rc must guard!
        for bad_ctx in (None, {"resume_hint": f"async_collect:{phase}"}, {"rc": None}):
            out_wait = wf._run_task(task_obj, bad_ctx)
            assert out_wait.decision == "WAITING_JOB", (phase, bad_ctx, out_wait)
            assert out_wait.job_id == job_id
            assert out_wait.spool == str(spool)
            assert async_path.is_file(), (
                f"async_job.json must NOT be deleted while active ({phase})"
            )
            assert not any(c[1] == job_id for c in collect_calls)

        assert any(
            f"[async-guard] job {job_id} for {task_obj.id} is still active" in line for line in logs
        )

        # 2. Once poll_job reports done=True, rc=0, collection proceeds safely and clears async_job.json!
        done_jobs[job_id] = 0
        out_done = wf._run_task(task_obj, None)
        assert out_done.decision != "WAITING_JOB", (phase, out_done)
        assert any(c == (phase, job_id, 0) for c in collect_calls), (phase, collect_calls)
        assert not async_path.exists()

    # 3. Force-stop flag blocks dirty async_job.json writes/clears from stale threads.
    wf._stopped_event.set()
    stale_path = wf._write_async_job(
        "stale-task",
        phase="verify_and_land",
        job_id="job-stale",
        spool=str(spool),
        meta={"job_id": "job-stale"},
    )
    assert not stale_path.exists()


def test_workflow_parse_samples_filters_non_summary_and_prioritizes_aiperf(
    tmp_path: Path,
) -> None:
    """_parse_samples_from_result skips .jsonl/timeslices/meta files and prioritizes aiperf summary."""
    repo = _make_signed_repo(tmp_path)
    spool = tmp_path / "spool"
    spool.mkdir()
    ws = tmp_path / "ws_parse"
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=spool)
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    wf = PerfOptimizeV2Workflow(spec, ws, enable_challenger=False)
    wf.preflight()

    out_dir = tmp_path / "bench_out"
    out_dir.mkdir()
    jsonl_file = out_dir / "profile_export.jsonl"
    jsonl_file.write_text('{"req": 1}\n{"req": 2}\n', encoding="utf-8")
    timeslices_file = out_dir / "profile_export_aiperf_timeslices.json"
    timeslices_file.write_text('[{"slice": 0}, {"slice": 1}]\n', encoding="utf-8")
    bench_meta = out_dir / "bench_meta.json"
    bench_meta.write_text('{"harness": "aiperf_agentx"}\n', encoding="utf-8")
    l1_file = out_dir / "l1_logits_check.json"
    l1_file.write_text('{"passed": true}\n', encoding="utf-8")
    prov_file = out_dir / "provenance.json"
    prov_file.write_text('{"ok": true}\n', encoding="utf-8")
    nsys_file = out_dir / "trace.nsys-rep"
    nsys_file.write_bytes(b"nsys")
    csv_file = out_dir / "profile_export_aiperf.csv"
    csv_file.write_text("metric,value\nx,1\n", encoding="utf-8")

    aiperf_summary = _write_agentx_json(
        out_dir / "profile_export_aiperf.json", x_value=132.5, y_value=148000.0, num_gpus=8
    )
    bench_result = _write_agentx_json(
        out_dir / "bench_result.json", x_value=120.0, y_value=130000.0, num_gpus=8
    )
    other_summary = _write_agentx_json(
        out_dir / "custom_summary.json", x_value=110.0, y_value=115000.0, num_gpus=8
    )

    # 1. Mixed list with .jsonl + timeslices + meta + profile_export_aiperf.json parses cleanly!
    samples, artifacts, failed, fatal = wf._parse_samples_from_result(
        {
            "raw_result_paths": [
                str(jsonl_file),
                str(timeslices_file),
                str(bench_meta),
                str(l1_file),
                str(prov_file),
                str(nsys_file),
                str(csv_file),
                str(aiperf_summary),
            ]
        },
        paths_keys=("raw_result_paths",),
        single_path_keys=("harness_output_path",),
        point_id="c4",
        regime="ull",
        topology="tp8",
        concurrency=4,
        num_gpus=8,
    )
    assert len(samples) == 1
    assert samples[0].x_value == pytest.approx(132.5)
    assert samples[0].y_value == pytest.approx(148000.0)
    assert artifacts == [str(aiperf_summary)]
    assert failed == 0 and fatal == 0

    # 2. Priority order: profile_export_aiperf.json > bench_result*.json > other valid .json.
    ordered_samples, ordered_arts, _, _ = wf._parse_samples_from_result(
        {
            "raw_result_paths": [
                str(other_summary),
                str(jsonl_file),
                str(bench_result),
                str(timeslices_file),
                str(aiperf_summary),
            ]
        },
        paths_keys=("raw_result_paths",),
        single_path_keys=(),
        point_id="c4",
        regime="ull",
        topology="tp8",
        concurrency=4,
        num_gpus=8,
    )
    assert ordered_arts == [str(aiperf_summary), str(bench_result), str(other_summary)]
    assert [s.y_value for s in ordered_samples] == [
        pytest.approx(148000.0),
        pytest.approx(130000.0),
        pytest.approx(115000.0),
    ]

    # 3. Only non-summary artifacts returns empty samples cleanly (never raises HarnessParseError).
    empty_samples, empty_arts, _, _ = wf._parse_samples_from_result(
        {"raw_result_paths": [str(jsonl_file), str(timeslices_file), str(bench_meta)]},
        paths_keys=("raw_result_paths",),
        single_path_keys=(),
        point_id="c4",
        regime="ull",
        topology="tp8",
        concurrency=4,
        num_gpus=8,
    )
    assert empty_samples == []
    assert empty_arts == []


def test_workflow_bench_invoke_ctx_repo_path_frontier_anchor_seed_match_and_provenance(
    tmp_path: Path,
) -> None:
    """Verify _bench_invoke_ctx repo_path/frontier/seed resolution and provenance_ok=False errors."""
    repo = _make_signed_repo(tmp_path)
    spool = tmp_path / "spool"
    spool.mkdir()
    ws = tmp_path / "ws_bench_ctx"
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=spool)

    task_data = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
    task_data["search_space"]["seed_configs"] = [
        {"name": "agg_tp4_mbs20", "tensor_parallel_size": 4, "max_batch_size": 20},
        {
            "name": "disagg_ctx_dep4",
            "role": "context",
            "tensor_parallel_size": 4,
            "enable_attention_dp": True,
        },
        {
            "name": "agg_dep4_mbs16",
            "tensor_parallel_size": 4,
            "moe_expert_parallel_size": 4,
            "enable_attention_dp": True,
            "max_batch_size": 16,
        },
        {"name": "agg_tp8_mbs32", "tensor_parallel_size": 8, "max_batch_size": 32},
    ]
    task_yaml.write_text(yaml.safe_dump(task_data), encoding="utf-8")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    logs: list[str] = []
    wf = PerfOptimizeV2Workflow(spec, ws, enable_challenger=False, log=logs.append)
    wf.preflight()
    assert wf.integrator is not None

    # Seed frontier with multi-topology baseline anchor points.
    for pt in (
        OperatingPoint(
            id="agg_tp4_mbs20_c16",
            regime="mid",
            deployment="agg",
            topology="agg_tp4_mbs20",
            gpus=4,
            concurrency=16,
            config_hash="base",
            status="baseline",
            x_value=110.0,
            y_value=6000.0,
        ),
        OperatingPoint(
            id="agg_tp4_mbs20_c4",
            regime="ull",
            deployment="agg",
            topology="agg_tp4_mbs20",
            gpus=4,
            concurrency=4,
            config_hash="base",
            status="baseline",
            x_value=145.0,
            y_value=2400.0,
        ),
        OperatingPoint(
            id="agg_dep4_mbs16_c64",
            regime="high_tput",
            deployment="agg",
            topology="agg_dep4_mbs16",
            gpus=4,
            concurrency=64,
            config_hash="base",
            status="baseline",
            x_value=75.0,
            y_value=9500.0,
        ),
        OperatingPoint(
            id="agg_dep4_mbs16_c16",
            regime="mid",
            deployment="agg",
            topology="agg_dep4_mbs16",
            gpus=4,
            concurrency=16,
            config_hash="base",
            status="baseline",
            x_value=102.0,
            y_value=5200.0,
        ),
    ):
        wf.blackboard.upsert_point(pt)

    tree = wf.integrator.open("opt-ctx")
    (tree / "models" / "fast_op.py").write_text(
        "def run_op(x):\n    return x * 7\n", encoding="utf-8"
    )
    _git(tree, "add", "models/fast_op.py")
    _git(tree, "commit", "-s", "-m", "bench invoke ctx test commit")
    tip_sha = _git(tree, "rev-parse", "HEAD")
    branch = wf.integrator.branch("opt-ctx")

    # 1. Default TP4 candidate -> repo_path=tree, lowest matching TP4 frontier anchor (c4), fallback seed_configs[0].
    ctx_tp = wf._bench_invoke_ctx(
        PerfTask(
            id="land-rmsnorm", kind="verify_and_land", goal="verify rmsnorm", ref="opt-rmsnorm"
        ),
        "opt-rmsnorm",
        tree,
        branch,
        tip_sha,
    )
    assert ctx_tp["repo_path"] == tree
    assert ctx_tp["concurrency"] == 4
    assert ctx_tp["point_id"] == "agg_tp4_mbs20_c4"
    assert ctx_tp["topology"] == "agg_tp4_mbs20"
    assert ctx_tp["regime"] == "ull"
    assert "base_config_path" not in ctx_tp

    # 2. Candidate targeting explicit frontier point agg_tp4_mbs20_c16 -> picks concurrency=16.
    ctx_exact = wf._bench_invoke_ctx(
        PerfTask(
            id="land-c16",
            kind="verify_and_land",
            goal="Verify agg_tp4_mbs20_c16 latency optimization",
            ref="opt-c16",
        ),
        "opt-c16",
        tree,
        branch,
        tip_sha,
    )
    assert ctx_exact["repo_path"] == tree
    assert ctx_exact["concurrency"] == 16
    assert ctx_exact["point_id"] == "agg_tp4_mbs20_c16"
    assert ctx_exact["regime"] == "mid"

    # 3. DEP candidate (__dep / dep4) -> selects non-context enable_attention_dp seed_config & DEP4 lowest concurrency!
    dep_out_dir = ws / "tasks" / "opt__dep4_moe" / "bench"
    ctx_dep = wf._bench_invoke_ctx(
        PerfTask(
            id="land-dep4", kind="verify_and_land", goal="verify dep4 moe", ref="opt__dep4_moe"
        ),
        "opt__dep4_moe",
        tree,
        branch,
        tip_sha,
        out_dir=dep_out_dir,
    )
    assert ctx_dep["repo_path"] == tree
    assert ctx_dep["concurrency"] == 16
    assert ctx_dep["point_id"] == "agg_dep4_mbs16_c16"
    assert ctx_dep["topology"] == "agg_dep4_mbs16"
    assert ctx_dep["regime"] == "mid"
    dep_cfg_path = Path(ctx_dep["base_config_path"])
    assert dep_cfg_path == dep_out_dir / "base_serving_config.yaml"
    assert dep_cfg_path.is_file()
    dep_cfg = yaml.safe_load(dep_cfg_path.read_text(encoding="utf-8"))
    assert dep_cfg["enable_attention_dp"] is True
    assert dep_cfg["max_batch_size"] == 16
    assert "name" not in dep_cfg and "role" not in dep_cfg

    # 4. TP8 candidate (no TP8 frontier anchor) -> matches tensor_parallel_size=8 seed without borrowing TP4 point_id.
    tp8_out_dir = ws / "tasks" / "opt-tp8-ar" / "bench"
    ctx_tp8 = wf._bench_invoke_ctx(
        PerfTask(id="opt-tp8-ar", kind="optimize", goal="optimize tp8 allreduce"),
        "opt-tp8-ar",
        tree,
        branch,
        tip_sha,
        out_dir=tp8_out_dir,
    )
    assert ctx_tp8["repo_path"] == tree
    assert ctx_tp8["topology"] == "agg_tp8_mbs32"
    assert "point_id" not in ctx_tp8
    tp8_cfg = yaml.safe_load(Path(ctx_tp8["base_config_path"]).read_text(encoding="utf-8"))
    assert tp8_cfg["tensor_parallel_size"] == 8

    # 5. Explicit base_payload and task.metadata overrides for concurrency/point_id/seed_config.
    ctx_payload = wf._bench_invoke_ctx(
        PerfTask(id="opt-custom", kind="optimize", goal="custom"),
        "opt-custom",
        tree,
        branch,
        tip_sha,
        base_payload={
            "concurrency": 8,
            "point_id": "custom_c8",
            "seed_config": "agg_dep4_mbs16",
        },
    )
    assert ctx_payload["concurrency"] == 8
    assert ctx_payload["point_id"] == "custom_c8"
    assert Path(ctx_payload["base_config_path"]).is_file()

    meta_task: Any = PerfTask(id="opt-meta", kind="optimize", goal="meta override")
    meta_task.metadata = {"concurrency": 32, "point_id": "agg_dep4_mbs16_c32"}
    ctx_meta = wf._bench_invoke_ctx(meta_task, "opt-meta", tree, branch, tip_sha)
    assert ctx_meta["concurrency"] == 32
    assert ctx_meta["point_id"] == "agg_dep4_mbs16_c32"

    # 6. provenance_ok=False is explicitly logged and surfaced in GATE_REJECTED (never "missing BenchReceipt").
    wf._bench_candidate_fn = lambda **_kw: {
        "ok": False,
        "provenance_ok": False,
        "raw_result_paths": [],
        "detail": "remote HEAD abc123 != expected",
    }
    prov_out = wf._run_verify_and_land(
        PerfTask(id="land-prov", kind="verify_and_land", goal="verify opt-ctx", ref="opt-ctx")
    )
    assert prov_out.decision == "GATE_REJECTED"
    assert "provenance_ok=False" in prov_out.summary
    assert "staged commit mismatch" in prov_out.summary
    assert "missing BenchReceipt" not in prov_out.summary
    assert any(
        f"[check-runner] provenance_ok=False for opt-ctx@{tip_sha[:8]} (staged commit mismatch)"
        in line
        for line in logs
    )

    # Also verify provenance_ok=False with valid summary JSON still rejects cleanly and is not cached as valid.
    valid_prov_json = _write_agentx_json(
        tmp_path / "prov_cand.json", x_value=160.0, y_value=3200.0, num_gpus=4
    )
    wf._bench_candidate_fn = lambda **_kw: {
        "ok": True,
        "provenance_ok": False,
        "raw_result_paths": [str(valid_prov_json)],
        "logits_check_ok": True,
    }
    prov_out_with_json = wf._run_verify_and_land(
        PerfTask(id="land-prov-2", kind="verify_and_land", goal="verify opt-ctx", ref="opt-ctx")
    )
    assert prov_out_with_json.decision == "GATE_REJECTED"
    assert "provenance_ok=False" in prov_out_with_json.summary
    assert "staged commit mismatch" in prov_out_with_json.summary


def test_collect_async_bench_candidate_timeout_returns_blocked_environment(tmp_path: Path) -> None:
    """Server startup timeout (rc=124) without bench outputs maps to retryable BLOCKED(environment)."""
    repo = _make_signed_repo(tmp_path)
    site_path, task_path = _write_site_and_task(tmp_path, repo, spool_dir=tmp_path / "spool")
    ws = tmp_path / "ws"

    class _TimeoutAsyncSpool:
        def submit_bench_candidate(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {"job_id": "bench-timeout-1", "spool": str(tmp_path / "spool")}

        def collect_bench_candidate(
            self, _meta: dict[str, Any], *, rc: int | None = None
        ) -> dict[str, Any]:
            return {
                "ok": False,
                "rc": rc,
                "job_id": "bench-timeout-1",
                "raw_result_paths": [],
                "detail": "launch_server.sh timed out after 900s",
            }

        def poll_job(self, *_args: Any, **_kwargs: Any) -> JobPollResult:
            return JobPollResult(done=True, rc=124, detail="timeout")

    spec = load_and_validate_task_yaml(task_path, site_path=site_path)
    wf = PerfOptimizeV2Workflow(
        spec, ws, spool_executor=_TimeoutAsyncSpool(), skip_access_check=True
    )
    wf.preflight()
    task = PerfTask(id="opt-timeout", kind="optimize", goal="verify timeout classification")
    outcome, receipt, _ctx = wf._collect_async_bench_candidate(
        task,
        {
            "job_id": "bench-timeout-1",
            "spool": str(tmp_path / "spool"),
            "meta": {"job_id": "bench-timeout-1"},
            "context": {"target_task_id": "opt-timeout"},
        },
        job_rc=124,
        poll_verified=True,
    )
    assert receipt is None
    assert outcome is not None
    assert outcome.decision == "BLOCKED"
    assert outcome.blocked_reason == "environment"
    assert "rc=124" in outcome.summary


def test_select_candidate_seed_config_prefers_agg_dep_tep_and_tp_degrees(tmp_path: Path) -> None:
    """Agg DEP/TEP seeds take precedence over disagg_gen/disagg_ctx regardless of list order."""
    repo = _make_signed_repo(tmp_path)
    spool = tmp_path / "spool"
    spool.mkdir()
    ws = tmp_path / "ws_seed_select"
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=spool)

    # Deliberately place disagg seeds BEFORE agg DEP/TEP/TP seeds to prove selection does not
    # depend on seed_configs ordering.
    task_data = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
    task_data["search_space"]["seed_configs"] = [
        {
            "name": "agg_tp4_mbs20",
            "tensor_parallel_size": 4,
            "pipeline_parallel_size": 1,
            "moe_expert_parallel_size": 1,
            "enable_attention_dp": False,
            "enable_chunked_prefill": True,
        },
        {
            "name": "disagg_ctx_dep4_mbs128",
            "role": "context",
            "tensor_parallel_size": 4,
            "pipeline_parallel_size": 1,
            "moe_expert_parallel_size": 4,
            "enable_attention_dp": True,
            "enable_chunked_prefill": True,
        },
        {
            "name": "disagg_gen_dep8_mbs32",
            "role": "generation",
            "tensor_parallel_size": 8,
            "pipeline_parallel_size": 1,
            "moe_expert_parallel_size": 8,
            "enable_attention_dp": True,
            "enable_chunked_prefill": False,
        },
        {
            "name": "disagg_ctx_tep4_mbs128",
            "role": "context",
            "tensor_parallel_size": 4,
            "pipeline_parallel_size": 1,
            "moe_expert_parallel_size": 4,
            "enable_attention_dp": False,
            "enable_chunked_prefill": True,
        },
        {
            "name": "disagg_gen_tp4_mbs24",
            "role": "generation",
            "tensor_parallel_size": 4,
            "pipeline_parallel_size": 1,
            "moe_expert_parallel_size": 1,
            "enable_attention_dp": False,
            "enable_chunked_prefill": False,
        },
        {
            "name": "agg_dep4_mbs32",
            "tensor_parallel_size": 4,
            "pipeline_parallel_size": 1,
            "moe_expert_parallel_size": 4,
            "enable_attention_dp": True,
            "enable_chunked_prefill": True,
        },
        {
            "name": "agg_tep4_mbs20",
            "tensor_parallel_size": 4,
            "pipeline_parallel_size": 1,
            "moe_expert_parallel_size": 4,
            "enable_attention_dp": False,
            "enable_chunked_prefill": True,
        },
        {
            "name": "agg_tp8_mbs8",
            "tensor_parallel_size": 8,
            "pipeline_parallel_size": 1,
            "moe_expert_parallel_size": 1,
            "enable_attention_dp": False,
            "enable_chunked_prefill": True,
        },
        {
            "name": "agg_tp16_mbs16",
            "tensor_parallel_size": 16,
            "pipeline_parallel_size": 1,
            "moe_expert_parallel_size": 1,
            "enable_attention_dp": False,
            "enable_chunked_prefill": True,
        },
    ]
    task_yaml.write_text(yaml.safe_dump(task_data), encoding="utf-8")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    wf = PerfOptimizeV2Workflow(spec, ws, enable_challenger=False)
    wf.preflight()
    assert wf.integrator is not None
    wf.blackboard.upsert_point(
        OperatingPoint(
            id="agg_tp4_mbs20_c4",
            regime="ull",
            deployment="agg",
            topology="agg_tp4_mbs20",
            gpus=4,
            concurrency=4,
            config_hash="base",
            status="baseline",
            x_value=170.0,
            y_value=6000.0,
        )
    )

    tree = wf.integrator.open("opt-seed-select")
    (tree / "models" / "fast_op.py").write_text(
        "def run_op(x):\n    return x * 3\n", encoding="utf-8"
    )
    _git(tree, "add", "models/fast_op.py")
    _git(tree, "commit", "-s", "-m", "seed selection test commit")
    tip_sha = _git(tree, "rev-parse", "HEAD")
    branch = wf.integrator.branch("opt-seed-select")

    # 1. DEP candidate without explicit disagg/gen/dep8 MUST pick agg_dep4_mbs32 over disagg_gen_dep8!
    dep_task = PerfTask(
        id="opt-dep-tier1-stack",
        kind="optimize",
        goal="Optimize dep stack",
        touches=["tensorrt_llm/_torch/modeling_v2/models/my_model__dep/modeling.py"],
    )
    name, cfg, matched, _ = wf._select_candidate_seed_config(
        dep_task, dep_task.id, tree, eff_payload={}, task_meta={}
    )
    assert matched is True
    assert name == "agg_dep4_mbs32"
    assert cfg is not None and cfg["tensor_parallel_size"] == 4
    ctx_dep = wf._bench_invoke_ctx(dep_task, dep_task.id, tree, branch, tip_sha)
    assert ctx_dep["gpus"] == 4
    assert ctx_dep["seed_name"] == "agg_dep4_mbs32"
    assert "deployment" not in ctx_dep

    # 2. Explicit disagg/gen or dep8 still resolves disagg_gen_dep8_mbs32.
    for task_id in ("opt-disagg-gen-dep8", "opt-dep8-moe"):
        t = PerfTask(id=task_id, kind="optimize", goal="Optimize dep8")
        n, c, m, _ = wf._select_candidate_seed_config(
            t, task_id, tree, eff_payload={}, task_meta={}
        )
        assert m is True and n == "disagg_gen_dep8_mbs32"
        assert c is not None and c["tensor_parallel_size"] == 8

    # 3. TEP candidate (even when touching a *_ctx.py kernel!) MUST pick agg_tep4_mbs20 over disagg_ctx_tep4.
    tep_task = PerfTask(
        id="opt-tep-wave1",
        kind="optimize",
        goal="Port wave1 to tep",
        touches=[
            "tensorrt_llm/_torch/modeling_v2/models/my_model__tep/modeling.py",
            "tensorrt_llm/_torch/modeling_v2/ops/attention/flash_mla_sparse_ctx.py",
        ],
    )
    tep_name, tep_cfg, tep_matched, _ = wf._select_candidate_seed_config(
        tep_task, tep_task.id, tree, eff_payload={}, task_meta={}
    )
    assert tep_matched is True
    assert tep_name == "agg_tep4_mbs20"
    assert tep_cfg is not None and tep_cfg["moe_expert_parallel_size"] == 4
    assert tep_cfg["enable_attention_dp"] is False
    ctx_tep = wf._bench_invoke_ctx(tep_task, tep_task.id, tree, branch, tip_sha)
    assert ctx_tep["gpus"] == 4
    assert ctx_tep["seed_name"] == "agg_tep4_mbs20"
    assert "point_id" not in ctx_tep  # Must NOT borrow TP4 anchor agg_tp4_mbs20_c4!

    # 4. Explicit disagg ctx TEP selects disagg_ctx_tep4_mbs128.
    ctx_tep_task = PerfTask(id="opt-disagg-ctx-tep4", kind="optimize", goal="Optimize ctx tep4")
    c_name, _c_cfg, c_matched, _ = wf._select_candidate_seed_config(
        ctx_tep_task, ctx_tep_task.id, tree, eff_payload={}, task_meta={}
    )
    assert c_matched is True and c_name == "disagg_ctx_tep4_mbs128"

    # 5. Explicit tp16 / tp8 match tensor_parallel_size == 16 / 8 Agg seeds with accurate gpus.
    tp16_task = PerfTask(id="opt-tp16-enable", kind="optimize", goal="Enable tp16")
    ctx_tp16 = wf._bench_invoke_ctx(tp16_task, tp16_task.id, tree, branch, tip_sha)
    assert ctx_tp16["seed_name"] == "agg_tp16_mbs16"
    assert ctx_tp16["gpus"] == 16

    tp8_task = PerfTask(id="opt-tp8-allreduce", kind="optimize", goal="Optimize tp8")
    ctx_tp8 = wf._bench_invoke_ctx(tp8_task, tp8_task.id, tree, branch, tip_sha)
    assert ctx_tp8["seed_name"] == "agg_tp8_mbs8"
    assert ctx_tp8["gpus"] == 8

    # 6. If no agg DEP seed exists at all, a non-disagg DEP task must NOT hijack disagg_gen_dep8.
    task_data_no_agg_dep = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
    task_data_no_agg_dep["search_space"]["seed_configs"] = [
        s
        for s in task_data_no_agg_dep["search_space"]["seed_configs"]
        if s["name"] in ("agg_tp4_mbs20", "disagg_gen_dep8_mbs32")
    ]
    task_yaml_2 = tmp_path / "task_no_agg_dep.yaml"
    task_yaml_2.write_text(yaml.safe_dump(task_data_no_agg_dep), encoding="utf-8")
    spec2 = load_and_validate_task_yaml(task_yaml_2, site_path=site_yaml)
    wf2 = PerfOptimizeV2Workflow(spec2, tmp_path / "ws_no_agg_dep", enable_challenger=False)
    wf2.preflight()
    n2, c2, m2, _ = wf2._select_candidate_seed_config(
        dep_task, dep_task.id, tree, eff_payload={}, task_meta={}
    )
    assert m2 is False and n2 == "" and c2 is None


def test_multinode_and_disagg_resolve_num_gpus_and_passthrough(tmp_path: Path) -> None:
    """Verify Disagg CTX+GEN total GPUs (1P1D..4P1D) and gpus/deployment/disagg_spec passthrough."""
    repo = _make_signed_repo(tmp_path)
    spool = tmp_path / "spool"
    spool.mkdir()
    ws = tmp_path / "ws_disagg_pass"
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=spool)

    task_data = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
    task_data["search_space"]["seed_configs"] = [
        {"name": "agg_tp4_mbs20", "tensor_parallel_size": 4, "pipeline_parallel_size": 1},
        {"name": "agg_tp8_mbs8", "tensor_parallel_size": 8, "pipeline_parallel_size": 1},
        {"name": "agg_tp16_mbs16", "tensor_parallel_size": 16, "pipeline_parallel_size": 1},
        {
            "name": "disagg_ctx_dep4_mbs128",
            "role": "context",
            "tensor_parallel_size": 4,
            "pipeline_parallel_size": 1,
            "moe_expert_parallel_size": 4,
            "enable_attention_dp": True,
        },
        {
            "name": "disagg_gen_dep8_mbs32",
            "role": "generation",
            "tensor_parallel_size": 8,
            "pipeline_parallel_size": 1,
            "moe_expert_parallel_size": 8,
            "enable_attention_dp": True,
            "enable_chunked_prefill": False,
        },
    ]
    task_yaml.write_text(yaml.safe_dump(task_data), encoding="utf-8")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    captured: dict[str, list[dict[str, Any]]] = {"sweep": [], "bench": [], "profile": []}

    class _RecordingAsyncSpool:
        def submit_sweep_plan(
            self,
            task: Any,
            *,
            sweep_points: Any,
            runner_dir: Path,
            out_dir: Path,
            gpus: int | None = None,
            deployment: str | None = None,
            disagg_spec: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            captured["sweep"].append(
                {
                    "task_id": task.id,
                    "gpus": gpus,
                    "deployment": deployment,
                    "disagg_spec": disagg_spec,
                    "num_points": len(sweep_points),
                }
            )
            return {"job_id": f"sweep-{task.id}", "spool": str(spool)}

        def collect_sweep_plan(
            self, _meta: dict[str, Any], *, rc: int | None = None
        ) -> dict[str, Any]:
            return {"ok": rc == 0, "rc": rc, "raw_result_paths": []}

        def submit_bench_candidate(
            self,
            task: Any,
            *,
            commit_sha: str,
            runner_dir: Path,
            out_dir: Path,
            gpus: int | None = None,
            deployment: str | None = None,
            disagg_spec: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            captured["bench"].append(
                {
                    "task_id": task.id,
                    "commit_sha": commit_sha,
                    "gpus": gpus,
                    "deployment": deployment,
                    "disagg_spec": disagg_spec,
                }
            )
            return {"job_id": f"bench-{task.id}", "spool": str(spool)}

        def collect_bench_candidate(
            self, _meta: dict[str, Any], *, rc: int | None = None
        ) -> dict[str, Any]:
            return {"ok": rc == 0, "rc": rc, "raw_result_paths": []}

        def submit_profile_capture(
            self,
            task: Any,
            *,
            runner_dir: Path,
            out_dir: Path,
            gpus: int | None = None,
            deployment: str | None = None,
            disagg_spec: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            captured["profile"].append(
                {
                    "task_id": task.id,
                    "gpus": gpus,
                    "deployment": deployment,
                    "disagg_spec": disagg_spec,
                }
            )
            return {"job_id": f"profile-{task.id}", "spool": str(spool)}

        def collect_profile_capture(
            self, _meta: dict[str, Any], *, rc: int | None = None
        ) -> dict[str, Any]:
            return {"ok": rc == 0, "rc": rc}

        def poll_job(self, *_args: Any, **_kwargs: Any) -> JobPollResult:
            return JobPollResult(done=False, detail="running")

    active_sweep_plan: dict[str, Any] = {}

    def _analyst_agent(_meta: dict[str, Any], prompt: str) -> str:
        dec_path = _extract_decision_path(prompt)
        dec_path.write_text(
            yaml.safe_dump(
                {
                    "decision": "ANALYSIS_READY",
                    "summary": "sweep ready",
                    "sweep_plan": active_sweep_plan["value"],
                }
            ),
            encoding="utf-8",
        )
        return "ready"

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(_analyst_agent),
        spool_executor=_RecordingAsyncSpool(),
        enable_challenger=False,
        skip_access_check=True,
    )
    wf.preflight()
    assert wf.integrator is not None

    # 1. _resolve_num_gpus accurately sums CTX+GEN GPUs for 1P1D=12G, 2P1D=16G, 3P1D=20G, 4P1D=24G
    #    using either seed-name refs or inline dict configs (and overrides stale gpus=4).
    for ctx_n, expected_gpus in ((1, 12), (2, 16), (3, 20), (4, 24)):
        disagg_by_seed = {
            "deployment": "disagg",
            "gpus": 4,  # Stale default must be overridden by disagg_spec CTX+GEN sum.
            "disagg_spec": {
                "ctx_instances": ctx_n,
                "gen_instances": 1,
                "ctx_config": "disagg_ctx_dep4_mbs128",
                "gen_config": "disagg_gen_dep8_mbs32",
            },
        }
        assert wf._resolve_num_gpus(point_meta=disagg_by_seed) == expected_gpus

        disagg_inline = {
            "deployment": "disagg",
            "disagg_spec": {
                "ctx_instances": ctx_n,
                "gen_instances": 1,
                "ctx_config": {"tensor_parallel_size": 4, "pipeline_parallel_size": 1},
                "gen_config": {"tensor_parallel_size": 8, "pipeline_parallel_size": 1},
            },
        }
        assert wf._resolve_num_gpus(point_meta=disagg_inline) == expected_gpus

    # 2. Verify y = total_tokens / (duration_s * total_gpus) normalization for 4P1D (24G) in
    #    _finalize_frontier_scout_sweep.
    raw_4p1d = tmp_path / "disagg_4p1d_c512.json"
    raw_4p1d.write_text(
        json.dumps(
            {
                "duration_s": 1000.0,
                "total_usage_prompt_tokens": 237_600_000,
                "total_usage_completion_tokens": 2_400_000,
                "interactivity_tok_s_user": 118.0,
                "failed_requests": 0,
                "fatal_errors": 0,
            }
        ),
        encoding="utf-8",
    )
    disagg_4p1d_spec = {
        "ctx_instances": 4,
        "gen_instances": 1,
        "ctx_config": "disagg_ctx_dep4_mbs128",
        "gen_config": "disagg_gen_dep8_mbs32",
    }
    wf._finalize_frontier_scout_sweep(
        PerfTask(id="scout-4p1d", kind="frontier_scout", goal="Scout 4P1D"),
        decision="ANALYSIS_READY",
        summary="4P1D done",
        payload={},
        sweep_points=[
            {
                "point_id": "disagg_4p1d_c512",
                "regime": "max_tput",
                "deployment": "disagg",
                "topology": "4p1d_dep4_dep8",
                "concurrency": 512,
                "disagg_spec": disagg_4p1d_spec,
            }
        ],
        sweep_raw={"ok": True, "rc": 0, "raw_result_paths": [str(raw_4p1d)]},
    )
    pt_4p1d = next(pt for pt in wf.blackboard.load_frontier().points if pt.id == "disagg_4p1d_c512")
    assert pt_4p1d.deployment == "disagg"
    assert pt_4p1d.gpus == 24
    assert pt_4p1d.y_value == pytest.approx(10_000.0, rel=1e-4)

    # 3. submit_bench_candidate receives Agg tp*pp (TP16=16G) and Disagg (2P1D=16G + deployment + disagg_spec).
    tree_tp16 = wf.integrator.open("opt-tp16-bench")
    (tree_tp16 / "models" / "fast_op.py").write_text(
        "def run_op(x):\n    return x * 4\n", encoding="utf-8"
    )
    _git(tree_tp16, "add", "models/fast_op.py")
    _git(tree_tp16, "commit", "-s", "-m", "tp16 candidate")
    branch_tp16 = wf.integrator.branch("opt-tp16-bench")

    out_tp16 = wf._maybe_submit_async_bench_candidate(
        PerfTask(id="land-tp16", kind="verify_and_land", goal="verify tp16", ref="opt-tp16-bench"),
        "opt-tp16-bench",
        tree_tp16,
        branch_tp16,
    )
    assert out_tp16 is not None and out_tp16.decision == "WAITING_JOB"
    assert captured["bench"][-1]["gpus"] == 16
    assert captured["bench"][-1]["deployment"] is None
    assert captured["bench"][-1]["disagg_spec"] is None

    disagg_2p1d_spec = {
        "ctx_instances": 2,
        "gen_instances": 1,
        "ctx_config": "disagg_ctx_dep4_mbs128",
        "gen_config": "disagg_gen_dep8_mbs32",
    }
    out_disagg = wf._maybe_submit_async_bench_candidate(
        PerfTask(
            id="land-disagg-2p1d",
            kind="verify_and_land",
            goal="verify disagg 2p1d",
            ref="opt-tp16-bench",
        ),
        "opt-tp16-bench",
        tree_tp16,
        branch_tp16,
        base_payload={"deployment": "disagg", "disagg_spec": disagg_2p1d_spec},
    )
    assert out_disagg is not None and out_disagg.decision == "WAITING_JOB"
    assert captured["bench"][-1]["gpus"] == 16
    assert captured["bench"][-1]["deployment"] == "disagg"
    assert captured["bench"][-1]["disagg_spec"] == disagg_2p1d_spec

    # 4. frontier_scout submit_sweep_plan receives Disagg 3P1D (20G, deployment="disagg", disagg_spec)
    #    and Agg TP8 (8G).
    disagg_3p1d_spec = {
        "ctx_instances": 3,
        "gen_instances": 1,
        "ctx_config": "disagg_ctx_dep4_mbs128",
        "gen_config": "disagg_gen_dep8_mbs32",
    }
    scout_plan_3p1d = ws / "tasks" / "scout-3p1d" / "sweep_plan.yaml"
    scout_plan_3p1d.parent.mkdir(parents=True, exist_ok=True)
    scout_plan_3p1d.write_text(
        yaml.safe_dump(
            {
                "deployment": "disagg",
                "disagg_spec": disagg_3p1d_spec,
                "points": [{"point_id": "disagg_3p1d_c384", "concurrency": 384}],
            }
        ),
        encoding="utf-8",
    )
    active_sweep_plan["value"] = str(scout_plan_3p1d)
    out_scout = wf._run_analyst_task(
        PerfTask(id="scout-3p1d", kind="frontier_scout", goal="Scout 3P1D", gpus=4),
        resume_context=None,
    )
    assert out_scout.decision == "WAITING_JOB"
    assert captured["sweep"][-1]["gpus"] == 20
    assert captured["sweep"][-1]["deployment"] == "disagg"
    assert captured["sweep"][-1]["disagg_spec"] == disagg_3p1d_spec

    active_sweep_plan["value"] = {
        "points": [
            {
                "point_id": "agg_tp8_c4",
                "concurrency": 4,
                "seed_config": {"tensor_parallel_size": 8, "pipeline_parallel_size": 1},
            }
        ]
    }
    out_scout_tp8 = wf._run_analyst_task(
        PerfTask(id="scout-tp8", kind="frontier_scout", goal="Scout TP8", gpus=4),
        resume_context=None,
    )
    assert out_scout_tp8.decision == "WAITING_JOB"
    assert captured["sweep"][-1]["gpus"] == 8
    assert captured["sweep"][-1]["deployment"] is None
    assert captured["sweep"][-1]["disagg_spec"] is None

    # 5. profile_capture submit_profile_capture passes Agg TP8 (8G) and Disagg 1P1D (12G).
    out_prof_tp8 = wf._run_profile_capture(
        PerfTask(id="prof-tp8", kind="profile_capture", goal="Profile tp8")
    )
    assert out_prof_tp8.decision == "WAITING_JOB"
    assert captured["profile"][-1]["gpus"] == 8
    assert captured["profile"][-1]["deployment"] is None

    disagg_1p1d_spec = {
        "ctx_instances": 1,
        "gen_instances": 1,
        "ctx_config": "disagg_ctx_dep4_mbs128",
        "gen_config": "disagg_gen_dep8_mbs32",
    }
    prof_disagg_task: Any = PerfTask(
        id="prof-disagg-1p1d", kind="profile_capture", goal="Profile 1P1D"
    )
    prof_disagg_task.metadata = {"deployment": "disagg", "disagg_spec": disagg_1p1d_spec}
    out_prof_disagg = wf._run_profile_capture(prof_disagg_task)
    assert out_prof_disagg.decision == "WAITING_JOB"
    assert captured["profile"][-1]["gpus"] == 12
    assert captured["profile"][-1]["deployment"] == "disagg"
    assert captured["profile"][-1]["disagg_spec"] == disagg_1p1d_spec

    # 6. Fallback to task.resources.gpus / task.gpus when no seed_configs exist, AND legacy
    #    executor without gpus/deployment/disagg_spec kwargs remains compatible via _invoke_flexible.
    task_data_no_seeds = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
    task_data_no_seeds["search_space"]["seed_configs"] = []
    task_yaml_no_seeds = tmp_path / "task_no_seeds.yaml"
    task_yaml_no_seeds.write_text(yaml.safe_dump(task_data_no_seeds), encoding="utf-8")
    spec_no_seeds = load_and_validate_task_yaml(task_yaml_no_seeds, site_path=site_yaml)

    legacy_seen: list[str] = []

    class _LegacyNarrowSpool:
        def submit_profile_capture(
            self, task: Any, *, runner_dir: Path, out_dir: Path
        ) -> dict[str, Any]:
            legacy_seen.append(task.id)
            return {"job_id": f"legacy-{task.id}", "spool": str(spool)}

        def collect_profile_capture(
            self, _meta: dict[str, Any], *, rc: int | None = None
        ) -> dict[str, Any]:
            return {"ok": rc == 0, "rc": rc}

    wf_no_seeds = PerfOptimizeV2Workflow(
        spec_no_seeds,
        tmp_path / "ws_no_seeds",
        spool_executor=_RecordingAsyncSpool(),
        enable_challenger=False,
        skip_access_check=True,
    )
    wf_no_seeds.preflight()
    fallback_task = PerfTask(
        id="prof-fallback", kind="profile_capture", goal="Profile fallback", gpus=16
    )
    out_fb = wf_no_seeds._run_profile_capture(fallback_task)
    assert out_fb.decision == "WAITING_JOB"
    assert captured["profile"][-1]["gpus"] == 16

    wf_legacy = PerfOptimizeV2Workflow(
        spec,
        tmp_path / "ws_legacy_sig",
        spool_executor=_LegacyNarrowSpool(),
        enable_challenger=False,
        skip_access_check=True,
    )
    wf_legacy.preflight()
    out_legacy = wf_legacy._run_profile_capture(prof_disagg_task)
    assert out_legacy.decision == "WAITING_JOB"
    assert legacy_seen == ["prof-disagg-1p1d"]


def test_three_tier_explicit_config_resolution_zero_seed_configs(tmp_path: Path) -> None:
    """Zero seed_configs: resolve configs from Optimizer -> Planner -> upstream sweep_plan.yaml."""
    from agent_flow.workflows.perf_optimize_v2.agents.decisions import validate_decision_payload
    from agent_flow.workflows.perf_optimize_v2.run.graph import PerfGraph

    repo = _make_signed_repo(tmp_path)
    spool = tmp_path / "spool"
    spool.mkdir()
    ws = tmp_path / "ws_zero_seeds"
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=spool)

    # Explicitly clear seed_configs to prove zero dependency on pre-authored task.yaml seeds.
    task_data = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
    task_data["search_space"]["seed_configs"] = []
    task_yaml.write_text(yaml.safe_dump(task_data), encoding="utf-8")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    sweep_calls: list[dict[str, Any]] = []
    profile_calls: list[dict[str, Any]] = []

    class _RecordingSpool:
        def submit_sweep_plan(
            self,
            task: Any,
            *,
            sweep_points: Any,
            runner_dir: Path,
            out_dir: Path,
            base_config_path: Path | str | None = None,
            gpus: int | None = None,
            deployment: str | None = None,
            disagg_spec: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            sweep_calls.append(
                {
                    "task_id": task.id,
                    "base_config_path": base_config_path,
                    "gpus": gpus,
                    "deployment": deployment,
                    "disagg_spec": disagg_spec,
                }
            )
            return {"job_id": f"sweep-{task.id}", "spool": str(spool)}

        def collect_sweep_plan(
            self, _meta: dict[str, Any], *, rc: int | None = None
        ) -> dict[str, Any]:
            return {"ok": rc == 0, "rc": rc, "raw_result_paths": []}

        def submit_profile_capture(
            self,
            task: Any,
            *,
            runner_dir: Path,
            out_dir: Path,
            base_config_path: Path | str | None = None,
            gpus: int | None = None,
            deployment: str | None = None,
            disagg_spec: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            profile_calls.append(
                {
                    "task_id": task.id,
                    "base_config_path": base_config_path,
                    "gpus": gpus,
                    "deployment": deployment,
                    "disagg_spec": disagg_spec,
                }
            )
            return {"job_id": f"prof-{task.id}", "spool": str(spool)}

        def collect_profile_capture(
            self, _meta: dict[str, Any], *, rc: int | None = None
        ) -> dict[str, Any]:
            return {"ok": rc == 0, "rc": rc}

        def poll_job(self, *_args: Any, **_kwargs: Any) -> JobPollResult:
            return JobPollResult(done=False, detail="running")

    active_plan: dict[str, Any] = {}

    def _analyst_agent(_meta: dict[str, Any], prompt: str) -> str:
        dec_path = _extract_decision_path(prompt)
        dec_path.write_text(
            yaml.safe_dump(
                {
                    "decision": "ANALYSIS_READY",
                    "summary": "autonomous sweep plan",
                    "sweep_plan": active_plan["value"],
                }
            ),
            encoding="utf-8",
        )
        return "ready"

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(_analyst_agent),
        spool_executor=_RecordingSpool(),
        enable_challenger=False,
        skip_access_check=True,
    )
    wf.preflight()
    assert wf.integrator is not None

    tree = wf.integrator.open("opt-zero-seed")
    (tree / "models" / "fast_op.py").write_text(
        "def run_op(x):\n    return x * 5\n", encoding="utf-8"
    )
    _git(tree, "add", "models/fast_op.py")
    _git(tree, "commit", "-s", "-m", "zero-seed candidate")
    tip_sha = _git(tree, "rev-parse", "HEAD")
    branch = wf.integrator.branch("opt-zero-seed")

    # 1. Level 1a: Optimizer CANDIDATE_READY explicitly specifies Disagg 3P1D (3x4 + 8 = 20 GPUs)
    #    persisted through _write_task_receipt and consumed by downstream verify_and_land!
    disagg_3p1d = {
        "ctx_instances": 3,
        "gen_instances": 1,
        "ctx_config": {"tensor_parallel_size": 4, "pipeline_parallel_size": 1},
        "gen_config": {"tensor_parallel_size": 8, "pipeline_parallel_size": 1},
        "proxy_config": {"ctx_router_config": {"type": "conversation"}},
    }
    opt_decision = validate_decision_payload(
        "optimizer",
        {
            "decision": "CANDIDATE_READY",
            "summary": "3P1D disagg candidate",
            "deployment": "disagg",
            "disagg_spec": disagg_3p1d,
            "concurrency": 256,
            "point_id": "disagg_3p1d_c256",
            "topology": "3p1d_dep4_dep8",
            "regime": "max_tput",
            "gpus": 20,
        },
    )
    opt_3p1d_task = PerfTask(id="opt-zero-3p1d", kind="optimize", goal="Optimize 3P1D")
    wf._write_task_receipt(
        opt_3p1d_task,
        decision="CANDIDATE_READY",
        summary=opt_decision["summary"],
        payload=opt_decision,
    )
    land_3p1d = PerfTask(
        id="land-zero-3p1d",
        kind="verify_and_land",
        goal="Verify 3P1D candidate",
        ref="opt-zero-3p1d",
        depends_on=["opt-zero-3p1d"],
    )
    ctx_3p1d = wf._bench_invoke_ctx(land_3p1d, "opt-zero-3p1d", tree, branch, tip_sha)
    assert ctx_3p1d["deployment"] == "disagg"
    assert ctx_3p1d["disagg_spec"] == disagg_3p1d
    assert ctx_3p1d["gpus"] == 20
    assert ctx_3p1d["concurrency"] == 256
    assert ctx_3p1d["point_id"] == "disagg_3p1d_c256"
    assert (Path(ctx_3p1d["out_dir"]) / "disagg_spec.yaml").is_file()

    # 2. Level 1a beats Level 1b: Optimizer Agg serving_config overrides Planner disagg_spec
    #    with zero cross-tier leakage (no disagg_spec, no deployment="disagg").
    planner_disagg_task = PerfTask(
        id="opt-override-agg",
        kind="optimize",
        goal="Override with Agg TP8",
        deployment="disagg",
        disagg_spec=disagg_3p1d,
        concurrency=256,
    )
    ctx_override = wf._bench_invoke_ctx(
        planner_disagg_task,
        "opt-override-agg",
        tree,
        branch,
        tip_sha,
        base_payload={
            "deployment": "agg",
            "serving_config": {
                "tensor_parallel_size": 8,
                "pipeline_parallel_size": 1,
                "max_batch_size": 16,
            },
            "concurrency": 8,
            "point_id": "agg_tp8_c8",
        },
    )
    assert ctx_override["gpus"] == 8
    assert ctx_override["concurrency"] == 8
    assert ctx_override["point_id"] == "agg_tp8_c8"
    assert "disagg_spec" not in ctx_override
    assert ctx_override.get("deployment") != "disagg"
    override_cfg = yaml.safe_load(
        Path(ctx_override["base_config_path"]).read_text(encoding="utf-8")
    )
    assert override_cfg["tensor_parallel_size"] == 8
    assert override_cfg["max_batch_size"] == 16

    # 3. Level 1b & Level 2 via graph.yaml:
    #    - Planner PerfTask supplies Agg serving_config directly (inherited by verify_and_land).
    #    - Upstream depends_on Analyst sweep_plan.yaml supplies Agg DEP4 (4G) and Disagg 3P1D (20G).
    scout_dep4_plan = ws / "tasks" / "scout-dep4" / "sweep_plan.yaml"
    scout_dep4_plan.parent.mkdir(parents=True, exist_ok=True)
    scout_dep4_plan.write_text(
        yaml.safe_dump(
            {
                "deployment": "agg",
                "topology": "agg_dep4_mbs32",
                "points": [
                    {
                        "point_id": "agg_dep4_mbs32_c64",
                        "regime": "mid_knee",
                        "concurrency": 64,
                        "seed_config": {
                            "tensor_parallel_size": 4,
                            "pipeline_parallel_size": 1,
                            "moe_expert_parallel_size": 4,
                            "enable_attention_dp": True,
                            "max_batch_size": 32,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    scout_3p1d_plan = ws / "tasks" / "scout-3p1d" / "sweep_plan.yaml"
    scout_3p1d_plan.parent.mkdir(parents=True, exist_ok=True)
    scout_3p1d_plan.write_text(
        yaml.safe_dump(
            {
                "deployment": "disagg",
                "disagg_spec": disagg_3p1d,
                "points": [
                    {
                        "point_id": "disagg_3p1d_c384",
                        "regime": "max_tput",
                        "topology": "3p1d_dep4_dep8",
                        "concurrency": 384,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    graph = PerfGraph(
        tasks=[
            PerfTask(id="scout-dep4", kind="frontier_scout", goal="Scout DEP4", status="done"),
            PerfTask(id="scout-3p1d", kind="frontier_scout", goal="Scout 3P1D", status="done"),
            PerfTask(
                id="opt-planner-agg",
                kind="optimize",
                goal="Planner-configured Agg TEP4",
                deployment="agg",
                serving_config={
                    "tensor_parallel_size": 4,
                    "pipeline_parallel_size": 1,
                    "moe_expert_parallel_size": 4,
                    "enable_attention_dp": False,
                    "max_batch_size": 20,
                },
                concurrency=16,
                point_id="agg_tep4_c16",
                topology="agg_tep4_mbs20",
            ),
            PerfTask(
                id="opt-inherit-dep4",
                kind="optimize",
                goal="Inherit DEP4 config from upstream scout",
                depends_on=["scout-dep4"],
            ),
            PerfTask(
                id="opt-inherit-3p1d",
                kind="optimize",
                goal="Inherit 3P1D config from upstream scout",
                depends_on=["scout-3p1d"],
            ),
        ]
    )
    graph.save(ws / "graph.yaml")

    # 3a. verify_and_land inherits Planner PerfTask.serving_config from opt-planner-agg.
    land_planner = PerfTask(
        id="land-planner-agg",
        kind="verify_and_land",
        goal="Verify Planner TEP4",
        ref="opt-planner-agg",
        depends_on=["opt-planner-agg"],
    )
    ctx_planner = wf._bench_invoke_ctx(land_planner, "opt-planner-agg", tree, branch, tip_sha)
    assert ctx_planner["gpus"] == 4
    assert ctx_planner["concurrency"] == 16
    assert ctx_planner["point_id"] == "agg_tep4_c16"
    planner_cfg = yaml.safe_load(Path(ctx_planner["base_config_path"]).read_text(encoding="utf-8"))
    assert planner_cfg["moe_expert_parallel_size"] == 4
    assert planner_cfg["enable_attention_dp"] is False

    # 3b. verify_and_land -> opt-inherit-dep4 -> scout-dep4/sweep_plan.yaml (zero seed_configs!).
    land_dep4 = PerfTask(
        id="land-inherit-dep4",
        kind="verify_and_land",
        goal="Verify inherited DEP4",
        ref="opt-inherit-dep4",
        depends_on=["opt-inherit-dep4"],
    )
    ctx_inh_dep4 = wf._bench_invoke_ctx(land_dep4, "opt-inherit-dep4", tree, branch, tip_sha)
    assert ctx_inh_dep4["gpus"] == 4
    assert ctx_inh_dep4["concurrency"] == 64
    assert ctx_inh_dep4["point_id"] == "agg_dep4_mbs32_c64"
    assert ctx_inh_dep4["topology"] == "agg_dep4_mbs32"
    inh_dep4_cfg = yaml.safe_load(
        Path(ctx_inh_dep4["base_config_path"]).read_text(encoding="utf-8")
    )
    assert inh_dep4_cfg["enable_attention_dp"] is True
    assert inh_dep4_cfg["max_batch_size"] == 32

    # 3c. opt-inherit-3p1d inherits Disagg 3P1D (20 GPUs) from scout-3p1d/sweep_plan.yaml!
    ctx_inh_3p1d = wf._bench_invoke_ctx(
        graph.by_id()["opt-inherit-3p1d"], "opt-inherit-3p1d", tree, branch, tip_sha
    )
    assert ctx_inh_3p1d["deployment"] == "disagg"
    assert ctx_inh_3p1d["disagg_spec"] == disagg_3p1d
    assert ctx_inh_3p1d["gpus"] == 20
    assert ctx_inh_3p1d["concurrency"] == 384
    assert ctx_inh_3p1d["point_id"] == "disagg_3p1d_c384"

    # 4. profile_capture with Planner PerfTask disagg_spec (zero seed_configs) passes 20 GPUs.
    prof_3p1d = PerfTask(
        id="prof-3p1d",
        kind="profile_capture",
        goal="Profile 3P1D",
        deployment="disagg",
        disagg_spec=disagg_3p1d,
    )
    out_prof = wf._run_profile_capture(prof_3p1d)
    assert out_prof.decision == "WAITING_JOB"
    assert profile_calls[-1]["gpus"] == 20
    assert profile_calls[-1]["deployment"] == "disagg"
    assert profile_calls[-1]["disagg_spec"] == disagg_3p1d

    # 5. frontier_scout with Analyst serving_config (zero seed_configs) materializes base_config_path.
    active_plan["value"] = {
        "deployment": "agg",
        "points": [
            {
                "point_id": "agg_tp8_custom_c4",
                "concurrency": 4,
                "serving_config": {
                    "tensor_parallel_size": 8,
                    "pipeline_parallel_size": 1,
                    "max_batch_size": 8,
                },
            }
        ],
    }
    out_scout = wf._run_analyst_task(
        PerfTask(id="scout-custom-tp8", kind="frontier_scout", goal="Scout custom TP8"),
        resume_context=None,
    )
    assert out_scout.decision == "WAITING_JOB"
    assert sweep_calls[-1]["gpus"] == 8
    assert sweep_calls[-1]["base_config_path"] is not None
    scout_cfg = yaml.safe_load(
        Path(sweep_calls[-1]["base_config_path"]).read_text(encoding="utf-8")
    )
    assert scout_cfg["tensor_parallel_size"] == 8
    assert scout_cfg["max_batch_size"] == 8


def test_frontier_scout_forwards_latest_integrated_head_and_repo_path(tmp_path: Path) -> None:
    """Verify frontier_scout forwards current integrated HEAD commit_sha and repo_path to submit_sweep_plan."""
    repo = _make_signed_repo(tmp_path)
    spool = tmp_path / "spool"
    spool.mkdir()
    ws = tmp_path / "ws_head_sweep"
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=spool)
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    recorded: list[dict[str, Any]] = []

    class _HeadRecordingSpool:
        def submit_sweep_plan(
            self,
            task: Any,
            *,
            sweep_points: Any,
            runner_dir: Path,
            out_dir: Path,
            base_config_path: Path | str | None = None,
            gpus: int | None = None,
            deployment: str | None = None,
            disagg_spec: dict[str, Any] | None = None,
            commit_sha: str = "",
            repo_path: Path | str | None = None,
        ) -> dict[str, Any]:
            recorded.append(
                {
                    "task_id": task.id,
                    "commit_sha": commit_sha,
                    "repo_path": Path(repo_path) if repo_path is not None else None,
                    "gpus": gpus,
                    "deployment": deployment,
                }
            )
            return {"job_id": f"sweep-{task.id}", "spool": str(spool)}

        def collect_sweep_plan(
            self, _meta: dict[str, Any], *, rc: int | None = None
        ) -> dict[str, Any]:
            return {"ok": rc == 0, "rc": rc, "raw_result_paths": []}

        def poll_job(self, *_args: Any, **_kwargs: Any) -> JobPollResult:
            return JobPollResult(done=False, detail="running")

    def _analyst_agent(_meta: dict[str, Any], prompt: str) -> str:
        dec_path = _extract_decision_path(prompt)
        dec_path.write_text(
            yaml.safe_dump(
                {
                    "decision": "ANALYSIS_READY",
                    "summary": "scout latest head",
                    "sweep_plan": {
                        "deployment": "agg",
                        "points": [
                            {
                                "point_id": "agg_tp8_c4",
                                "concurrency": 4,
                                "serving_config": {
                                    "tensor_parallel_size": 8,
                                    "pipeline_parallel_size": 1,
                                },
                            }
                        ],
                    },
                }
            ),
            encoding="utf-8",
        )
        return "ready"

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(_analyst_agent),
        spool_executor=_HeadRecordingSpool(),
        enable_challenger=False,
        skip_access_check=True,
    )
    wf.preflight()

    # Advance repository HEAD by 1 commit after preflight (simulating integrated optimization).
    (repo / "models" / "fast_op.py").write_text("def run_op(x):\n    return x * 9\n")
    _git(repo, "add", "models/fast_op.py")
    _git(repo, "commit", "-s", "-m", "integrated optimization commit")
    latest_head = _git(repo, "rev-parse", "HEAD")

    out = wf._run_analyst_task(
        PerfTask(id="scout-after-land", kind="frontier_scout", goal="Scout on latest HEAD"),
        resume_context=None,
    )
    assert out.decision == "WAITING_JOB"
    assert len(recorded) == 1
    assert recorded[0]["commit_sha"] == latest_head
    assert recorded[0]["repo_path"] == repo
    assert recorded[0]["gpus"] == 8


def test_frontier_scout_zero_valid_outputs_returns_blocked_environment(tmp_path: Path) -> None:
    """Verify frontier_scout returns BLOCKED(environment) when sweep produces 0 valid outputs even if rc=0."""
    repo = _make_signed_repo(tmp_path)
    spool = tmp_path / "spool"
    spool.mkdir()
    ws = tmp_path / "ws_zero_outputs"
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=spool)
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    class _EmptyOutputSpool:
        def submit_sweep_plan(
            self,
            task: Any,
            *,
            sweep_points: Any,
            runner_dir: Path,
            out_dir: Path,
            **_kw: Any,
        ) -> dict[str, Any]:
            return {"job_id": f"sweep-{task.id}", "spool": str(spool)}

        def collect_sweep_plan(
            self, _meta: dict[str, Any], *, rc: int | None = None
        ) -> dict[str, Any]:
            return {
                "ok": rc == 0,
                "rc": rc,
                "raw_result_paths": [],
                "detail": "remote job finished rc=0 without benchmark outputs",
            }

        def poll_job(self, *_args: Any, **_kwargs: Any) -> JobPollResult:
            return JobPollResult(done=True, rc=0)

    def _analyst_agent(_meta: dict[str, Any], prompt: str) -> str:
        dec_path = _extract_decision_path(prompt)
        dec_path.write_text(
            yaml.safe_dump(
                {
                    "decision": "ANALYSIS_READY",
                    "summary": "scout tp8 baseline",
                    "sweep_plan": {
                        "deployment": "agg",
                        "points": [
                            {
                                "point_id": "agg_tp8_c4",
                                "concurrency": 4,
                                "serving_config": {
                                    "tensor_parallel_size": 8,
                                    "pipeline_parallel_size": 1,
                                },
                            }
                        ],
                    },
                }
            ),
            encoding="utf-8",
        )
        return "ready"

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(_analyst_agent),
        spool_executor=_EmptyOutputSpool(),
        enable_challenger=False,
        skip_access_check=True,
    )
    wf.preflight()

    scout_task = PerfTask(id="scout-empty-rc0", kind="frontier_scout", goal="Scout TP8 baseline")
    submit_out = wf._run_analyst_task(scout_task, resume_context=None)
    assert submit_out.decision == "WAITING_JOB"

    # 1. Async resume with rc=0 but empty raw_result_paths MUST return BLOCKED(environment), NOT done!
    resume_out = wf._run_analyst_task(
        scout_task,
        resume_context={"job_rc": 0, "resume_hint": "async_collect:frontier_scout"},
    )
    assert resume_out.decision == "BLOCKED"
    assert resume_out.blocked_reason == "environment"
    assert resume_out.payload["blocked_reason"] == "environment"
    assert "0 valid benchmark outputs" in resume_out.summary
    receipt = wf._read_task_receipt(scout_task.id)
    assert receipt is not None
    assert receipt["decision"] == "BLOCKED"
    assert "0 valid benchmark outputs" in receipt["summary"]
    assert wf.blackboard.load_frontier().points == []

    # 2. Unparsable/corrupt raw JSON file yielding 0 parsed samples also returns BLOCKED(environment).
    corrupt_json = tmp_path / "corrupt_bench.json"
    corrupt_json.write_text("{not valid json", encoding="utf-8")
    corrupt_out = wf._finalize_frontier_scout_sweep(
        PerfTask(id="scout-corrupt-rc0", kind="frontier_scout", goal="Scout corrupt"),
        decision="ANALYSIS_READY",
        summary="scout corrupt",
        payload={"decision": "ANALYSIS_READY", "summary": "scout corrupt"},
        sweep_points=[{"point_id": "agg_tp8_c4", "concurrency": 4}],
        sweep_raw={"ok": True, "rc": 0, "raw_result_paths": [str(corrupt_json)]},
    )
    assert corrupt_out.decision == "BLOCKED"
    assert corrupt_out.blocked_reason == "environment"
    assert "0 valid benchmark outputs" in corrupt_out.summary


def test_milestone_reconcile_env_failure_blocks_without_bisect_and_forwards_head_overlay(
    tmp_path: Path,
) -> None:
    """Verify milestone_reconcile env failure blocks without .bisect.json and forwards HEAD overlay."""
    repo = _make_signed_repo(tmp_path)
    head_overlay = repo / "candidate_overlay.yaml"
    head_overlay.write_text(
        yaml.safe_dump({"env": {"TLLM_ENABLE_PDL": "1"}}),
        encoding="utf-8",
    )
    _git(repo, "add", "candidate_overlay.yaml")
    _git(repo, "commit", "-s", "-m", "land candidate_overlay.yaml on HEAD")
    landed_sha = _git(repo, "rev-parse", "HEAD").strip()

    site_yaml, task_yaml = _write_site_and_task(
        tmp_path,
        repo,
        spool_dir=tmp_path / "spool",
        env_kind="session_spool",
    )
    raw_task = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
    raw_task.setdefault("gates", {}).setdefault("accuracy", {})["l2_milestone"] = {
        "benchmark": "gsm8k",
        "reference": 94.0,
        "max_drop_pct": 1.0,
    }
    task_yaml.write_text(yaml.safe_dump(raw_task), encoding="utf-8")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)
    ws = tmp_path / "ws"

    observed_overlays: list[Path | None] = []
    collect_payload: dict[str, Any] = {}

    class _AsyncMilestoneSpool:
        def submit_milestone_reconcile(
            self,
            task: PerfTask,
            *,
            commit_sha: str,
            runner_dir: Path,
            out_dir: Path,
            overlay_path: Path | None = None,
            **_kw: Any,
        ) -> dict[str, Any]:
            observed_overlays.append(overlay_path)
            return {
                "job_id": f"ms-{task.id}",
                "spool": str(tmp_path / "spool"),
                "commit_sha": commit_sha,
                "out_dir": str(out_dir),
            }

        def collect_milestone_reconcile(
            self,
            meta: dict[str, Any],
            *,
            rc: int | None = None,
        ) -> dict[str, Any]:
            return {
                "commit_sha": meta["commit_sha"],
                "artifacts": {"out_dir": meta["out_dir"]},
                **collect_payload,
                "rc": rc if rc is not None else collect_payload.get("rc", 1),
            }

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        spool_executor=_AsyncMilestoneSpool(),
        enable_challenger=False,
        skip_access_check=True,
    )
    wf.preflight()

    # Seed an owed provisional item so any real reconcile failure WOULD spawn a BisectSession.
    ledger = AttributionLedger.load_or_empty(wf.blackboard.ledger_path)
    ledger.record_landed_item(
        item_id="opt-wave1",
        commit_sha=landed_sha,
        title="opt wave1",
        tier="tier1_fast",
        claimed_gain_pct=5.0,
    )
    ledger.save_yaml(wf.blackboard.ledger_path)
    assert wf.blackboard.provisional_owed_count() == 1

    # 1. Submit forwards integration HEAD's candidate_overlay.yaml automatically.
    ms_env_task = PerfTask(
        id="milestone-reconcile-wave1-tp4",
        kind="milestone_reconcile",
        goal="L2 reconcile wave1",
    )
    sub_out = wf._run_milestone_reconcile(ms_env_task, resume_context=None)
    assert sub_out.decision == "WAITING_JOB"
    assert observed_overlays == [head_overlay]

    # 2. Simulate OfflineModeIsEnabled crash (ok=False, rc=1, no l2_accuracy_results.json):
    #    MUST return BLOCKED(environment) and MUST NOT create .bisect.json or failing receipt!
    collect_payload.clear()
    collect_payload.update(
        {
            "ok": False,
            "rc": 1,
            "raw_result_paths": [],
            "detail": "OfflineModeIsEnabled: cannot reach huggingface.co for openai/gsm8k",
        }
    )
    env_fail_out = wf._run_milestone_reconcile(
        ms_env_task,
        resume_context={"job_rc": 1, "resume_hint": "async_collect:milestone_reconcile"},
    )
    assert env_fail_out.decision == "BLOCKED"
    assert env_fail_out.blocked_reason == "environment"
    assert env_fail_out.payload["l2_results_missing"] is True
    assert not (ws / "milestones" / f"{ms_env_task.id}.bisect.json").exists()
    assert not (ws / "milestones" / f"{ms_env_task.id}.json").exists()
    assert wf.blackboard.provisional_owed_count() == 1

    # 3. Empty/unparsable l2_accuracy_results.json with rc=1 also returns BLOCKED(environment) without bisect.
    ms_empty_task = PerfTask(
        id="milestone-reconcile-empty-l2",
        kind="milestone_reconcile",
        goal="L2 empty results",
    )
    assert wf._run_milestone_reconcile(ms_empty_task, resume_context=None).decision == "WAITING_JOB"
    empty_l2 = ws / "milestones" / ms_empty_task.id / "l2" / "l2_accuracy_results.json"
    empty_l2.parent.mkdir(parents=True, exist_ok=True)
    empty_l2.write_text(json.dumps({"results": {}}), encoding="utf-8")
    collect_payload.clear()
    collect_payload.update({"ok": False, "rc": 1, "raw_result_paths": [str(empty_l2)]})
    empty_fail_out = wf._run_milestone_reconcile(
        ms_empty_task,
        resume_context={"job_rc": 1, "resume_hint": "async_collect:milestone_reconcile"},
    )
    assert empty_fail_out.decision == "BLOCKED"
    assert empty_fail_out.blocked_reason == "environment"
    assert not (ws / "milestones" / f"{ms_empty_task.id}.bisect.json").exists()

    # 4. Real L2 accuracy score below threshold (gsm8k=0.50 vs reference=94.0) MUST trigger bisect!
    ms_reg_task = PerfTask(
        id="milestone-reconcile-real-regression",
        kind="milestone_reconcile",
        goal="L2 real accuracy regression",
    )
    assert wf._run_milestone_reconcile(ms_reg_task, resume_context=None).decision == "WAITING_JOB"
    real_l2 = ws / "milestones" / ms_reg_task.id / "l2" / "l2_accuracy_results.json"
    real_l2.parent.mkdir(parents=True, exist_ok=True)
    real_l2.write_text(
        json.dumps(
            {
                "results": {
                    "gsm8k": {
                        "exact_match,strict-match": 0.50,
                        "exact_match_stderr,strict-match": 0.01,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    collect_payload.clear()
    collect_payload.update({"ok": True, "rc": 0, "raw_result_paths": [str(real_l2)]})
    reg_out = wf._run_milestone_reconcile(
        ms_reg_task,
        resume_context={"job_rc": 0, "resume_hint": "async_collect:milestone_reconcile"},
    )
    assert reg_out.decision == "BLOCKED"
    assert reg_out.blocked_reason == "reconcile_failed"
    bisect_file = ws / "milestones" / f"{ms_reg_task.id}.bisect.json"
    assert bisect_file.is_file()
    bisect_data = json.loads(bisect_file.read_text(encoding="utf-8"))
    assert landed_sha in bisect_data["suspect_commits"]


def test_workflow_infra_fault_triggers_executor_ops_memory_and_preserves_attempts(
    tmp_path: Path,
) -> None:
    """TCB INFRA_FAULT dispatches Executor without burning attempts and persists ops_memory."""
    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_exec_infra"
    spool = tmp_path / "spool_exec"
    (spool / "done").mkdir(parents=True)
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=spool)
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    ctrl_logits_path = tmp_path / "ctrl_logits_exec.json"
    cand_logits_path = tmp_path / "cand_logits_exec.json"
    logits_sample = LogitsSample(
        prompt_id="p0", tokens=("a",), top_logprobs=({"a": -0.1, "b": -2.5},)
    )
    save_logits_samples(ctrl_logits_path, [logits_sample])
    save_logits_samples(cand_logits_path, [logits_sample])

    seen: dict[str, Any] = {
        "planner_turns": 0,
        "optimizer_turns": 0,
        "executor_prompts": [],
        "bench_calls": 0,
    }

    class _FlakyInfraAsyncSpool:
        def __init__(self) -> None:
            self._counter = 0

        def free_gpus(self) -> int:
            return 8

        def poll_job(self, _task: PerfTask, job_id: str, _spool: str) -> JobPollResult:
            rc = 124 if job_id.endswith("-1") else 0
            return JobPollResult(done=True, rc=rc, detail=f"job {job_id} rc={rc}")

        def submit_bench_candidate(
            self,
            *,
            task: PerfTask,
            out_dir: Path,
            **_kw: Any,
        ) -> dict[str, Any]:
            self._counter += 1
            return {
                "job_id": f"bench-{task.id}-{self._counter}",
                "spool": str(spool),
                "site_id": "site-alpha",
                "out_dir": str(out_dir),
            }

        def collect_bench_candidate(
            self,
            meta: Mapping[str, Any],
            *,
            rc: int | None = None,
        ) -> dict[str, Any]:
            seen["bench_calls"] += 1
            if rc != 0:
                return {
                    "ok": False,
                    "rc": rc,
                    "site_id": "site-alpha",
                    "job_id": meta["job_id"],
                    "stage_reached": "bench",
                    "stderr_tail": "NCCL timeout and Errno 521 on node-bad-01",
                    "detail": "remote node hardware failure",
                }
            out_dir = Path(str(meta["out_dir"]))
            out_dir.mkdir(parents=True, exist_ok=True)
            res_json = _write_agentx_json(
                out_dir / "bench.json",
                x_value=150.0,
                y_value=120000.0,
                num_gpus=8,
            )
            return {
                "ok": True,
                "rc": 0,
                "site_id": "site-alpha",
                "harness_output_path": str(res_json),
                "logits_control_path": str(ctrl_logits_path),
                "logits_candidate_path": str(cand_logits_path),
                "cached_baseline": {
                    "point_id": "p0",
                    "regime": "max_tput",
                    "x_value": 120.0,
                    "y_value": 100000.0,
                },
                "point_id": "p0",
                "regime": "max_tput",
                "gpus": 8,
                "provenance_ok": True,
                "gpu_used": True,
            }

        def run_milestone_reconcile(self, task: PerfTask) -> dict[str, Any]:
            return {
                "milestone_id": task.id,
                "bench_passed": True,
                "accuracy_passed": True,
                "provenance_ok": True,
                "accuracy_scores": {"gsm8k": 94.5},
            }

    def _handler(meta: dict[str, Any], prompt: str) -> str:
        role = meta["role"]
        dec_path = _extract_decision_path(prompt)
        if role == "planner":
            seen["planner_turns"] += 1
            if seen["planner_turns"] == 1:
                gp = _extract_proposed_graph_path(prompt)
                gp.write_text(
                    yaml.safe_dump(
                        {
                            "tasks": [
                                {
                                    "id": "opt-infra",
                                    "kind": "optimize",
                                    "goal": "SECRET_PLANNER_FREE_TEXT_DO_NOT_LEAK_TO_EXECUTOR",
                                    "notify_planner": "silent",
                                },
                                {
                                    "id": "ms-infra",
                                    "kind": "milestone_reconcile",
                                    "goal": "Reconcile landed opt-infra at L2",
                                    "depends_on": ["opt-infra"],
                                    "notify_planner": "on_done",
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
                            "summary": "launch opt-infra",
                            "graph_path": str(gp),
                        }
                    ),
                    encoding="utf-8",
                )
                return "planned"
            dec_path.write_text(
                yaml.safe_dump({"decision": "DONE", "summary": "opt-infra landed after ops fix"}),
                encoding="utf-8",
            )
            return "done"

        if role == "optimizer":
            seen["optimizer_turns"] += 1
            worktree = Path(meta["cwd"])
            if seen["optimizer_turns"] == 1:
                (worktree / "models" / "fast_op.py").write_text(
                    "def run_op(x):\n    return x * 2 + 1\n",
                    encoding="utf-8",
                )
                (worktree / "tests").mkdir(exist_ok=True)
                (worktree / "tests" / "test_fast_op.py").write_text(
                    "from models.fast_op import run_op\n\ndef test_run_op():\n    assert run_op(3) == 7\n",
                    encoding="utf-8",
                )
                (worktree / "candidate_overlay.yaml").write_text(
                    yaml.safe_dump({"env": {"TRTLLM_OPT_INFRA": "1"}}),
                    encoding="utf-8",
                )
                _git(worktree, "add", "-A")
                _git(worktree, "commit", "-s", "-m", "optimize run_op")
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "CANDIDATE_READY",
                        "summary": "candidate ready",
                        "overlay_path": "candidate_overlay.yaml",
                    }
                ),
                encoding="utf-8",
            )
            return "candidate ready"

        if role == "executor":
            seen["executor_prompts"].append(prompt)
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "OPS_ACTION_APPLIED",
                        "summary": "Quarantined bad GPU node and recorded NCCL quirk",
                        "bad_nodes": [
                            {
                                "site_id": "site-alpha",
                                "node_name": "node-bad-01",
                                "reason": "NCCL timeout + Errno 521",
                                "ttl_s": 7200,
                            }
                        ],
                        "env_quirks": [
                            {
                                "site_id": "site-alpha",
                                "key": "nccl_ib_retry",
                                "symptom": "Errno 521 / NCCL timeout",
                                "mitigation": "Quarantine faulty node and set retry count",
                                "env_patch": {"NCCL_IB_RETRY_CNT": "10"},
                            }
                        ],
                        "recipe_overrides": {
                            "site_alpha_tuned": {
                                "mode": "single_node_spool",
                                "description": "Tuned idle timeout for site-alpha",
                                "parameters": {
                                    "idle_release_s": 420,
                                    "serving_config": {"must_be_stripped": True},
                                },
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            return "ops applied"

        if role == "challenger":
            dec_path.write_text(
                yaml.safe_dump({"decision": "OK", "summary": "challenger approved"}),
                encoding="utf-8",
            )
            return "ok"

        raise AssertionError(f"unexpected role {role}")

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(_handler),
        spool_executor=_FlakyInfraAsyncSpool(),
        poll_s=0.01,
        event_window_s=0.0,
        planner_retry_s=0.01,
        executor_cooldown_s=0.0,
        enable_executor=True,
    )
    # 4 built-in distilled Python recipes are auto-persisted on init.
    assert wf.ops_memory.recipes_path.is_file()
    assert len(wf.ops_memory.list_recipes(include_builtin=True)) == 4

    res = wf.run()
    assert res.verdict == "done"
    assert seen["bench_calls"] == 2
    assert len(seen["executor_prompts"]) >= 1

    # TCB boundary: Executor prompt carries infra telemetry + ops_memory, never Planner free-text goal.
    exec_prompt = seen["executor_prompts"][0]
    assert "INFRA_FAULT" in exec_prompt
    assert "Persistent Operations Memory" in exec_prompt
    assert "SECRET_PLANNER_FREE_TEXT_DO_NOT_LEAK_TO_EXECUTOR" not in exec_prompt

    # OPS_ACTION_APPLIED persisted bad_nodes.yaml, env_quirks.yaml, recipes.yaml, cluster_health.yaml.
    assert wf.ops_memory.bad_nodes_path.is_file()
    assert wf.ops_memory.active_excluded_nodes("site-alpha") == ["node-bad-01"]
    assert wf.ops_memory.env_quirks_path.is_file()
    quirks = wf.ops_memory.quirks_for_site("site-alpha")
    assert len(quirks) == 1
    assert quirks[0]["key"] == "nccl_ib_retry"
    assert quirks[0]["env_patch"]["NCCL_IB_RETRY_CNT"] == "10"

    custom_recipe = wf.ops_memory.get_recipe("site_alpha_tuned")
    assert custom_recipe is not None
    assert custom_recipe.parameters.get("idle_release_s") == 420
    assert "serving_config" not in custom_recipe.parameters

    # Optimizer attempt budget was NOT deducted by the INFRA_FAULT auto-requeue!
    from agent_flow.workflows.perf_optimize_v2.run.graph import PerfGraph

    final_graph = PerfGraph.load(ws / "graph.yaml")
    opt_task = final_graph.by_id()["opt-infra"]
    assert opt_task.status == "done"
    assert opt_task.attempts == 1

    # Also verify on_lease_tick MAINTENANCE_BLOCKED updates cluster_health.yaml.
    wf._observe_lease_tick_result(
        {
            "action": "MAINTENANCE_BLOCKED",
            "site_id": "site-beta",
            "reason": "Reserved for maintenance window",
        }
    )
    beta_health = wf.ops_memory.get_site_health("site-beta")
    assert beta_health is not None
    assert beta_health["status"] == "maintenance_blocked"


def test_workflow_terminal_worktree_auto_gc_archives_and_cleans(tmp_path: Path) -> None:
    """Terminal tasks (landed done and failed) auto-GC worktrees while keeping archive refs & patches."""
    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_auto_gc"
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=tmp_path / "spool_gc")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    ctrl_logits_path = tmp_path / "ctrl_logits_gc.json"
    cand_logits_path = tmp_path / "cand_logits_gc.json"
    logits_sample = LogitsSample(
        prompt_id="p0", tokens=("a",), top_logprobs=({"a": -0.1, "b": -2.5},)
    )
    save_logits_samples(ctrl_logits_path, [logits_sample])
    save_logits_samples(cand_logits_path, [logits_sample])

    seen_turns = {"planner": 0}

    class _GcSpoolExecutor:
        def free_gpus(self) -> int:
            return 8

        def run_bench_candidate(self, *, out_dir: Path, **_kw: Any) -> dict[str, Any]:
            out_dir.mkdir(parents=True, exist_ok=True)
            p = _write_agentx_json(
                out_dir / "bench.json",
                x_value=160.0,
                y_value=125000.0,
                num_gpus=8,
            )
            return {
                "harness_output_path": str(p),
                "logits_control_path": str(ctrl_logits_path),
                "logits_candidate_path": str(cand_logits_path),
                "cached_baseline": {
                    "point_id": "p0",
                    "regime": "max_tput",
                    "x_value": 120.0,
                    "y_value": 100000.0,
                },
                "point_id": "p0",
                "regime": "max_tput",
                "gpus": 8,
                "provenance_ok": True,
                "gpu_used": True,
            }

        def run_milestone_reconcile(self, task: PerfTask) -> dict[str, Any]:
            return {
                "milestone_id": task.id,
                "bench_passed": True,
                "accuracy_passed": True,
                "provenance_ok": True,
                "accuracy_scores": {"gsm8k": 94.5},
            }

    def _handler(meta: dict[str, Any], prompt: str) -> str:
        role = meta["role"]
        dec_path = _extract_decision_path(prompt)
        if role == "planner":
            seen_turns["planner"] += 1
            if seen_turns["planner"] == 1:
                gp = _extract_proposed_graph_path(prompt)
                gp.write_text(
                    yaml.safe_dump(
                        {
                            "tasks": [
                                {
                                    "id": "opt-land",
                                    "kind": "optimize",
                                    "goal": "land clean optimization",
                                    "notify_planner": "silent",
                                },
                                {
                                    "id": "ms-land",
                                    "kind": "milestone_reconcile",
                                    "goal": "reconcile opt-land at L2",
                                    "depends_on": ["opt-land"],
                                    "notify_planner": "on_done",
                                },
                                {
                                    "id": "opt-fail",
                                    "kind": "optimize",
                                    "goal": "falsified optimization",
                                    "notify_planner": "auto",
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
                            "summary": "run opt-land and opt-fail",
                            "graph_path": str(gp),
                        }
                    ),
                    encoding="utf-8",
                )
                return "planned"
            dec_path.write_text(
                yaml.safe_dump({"decision": "DONE", "summary": "campaign complete"}),
                encoding="utf-8",
            )
            return "done"

        if role == "optimizer":
            worktree = Path(meta["cwd"])
            if worktree.name == "opt-land":
                (worktree / "models" / "fast_op.py").write_text(
                    "def run_op(x):\n    return x * 3\n",
                    encoding="utf-8",
                )
                (worktree / "tests").mkdir(exist_ok=True)
                (worktree / "tests" / "test_fast_op.py").write_text(
                    "from models.fast_op import run_op\n\ndef test_run_op():\n    assert run_op(4) == 12\n",
                    encoding="utf-8",
                )
                (worktree / "candidate_overlay.yaml").write_text(
                    yaml.safe_dump({"env": {"TRTLLM_GC_LAND": "1"}}),
                    encoding="utf-8",
                )
                _git(worktree, "add", "-A")
                _git(worktree, "commit", "-s", "-m", "clean opt-land commit")
                dec_path.write_text(
                    yaml.safe_dump(
                        {
                            "decision": "CANDIDATE_READY",
                            "summary": "opt-land ready",
                            "overlay_path": "candidate_overlay.yaml",
                        }
                    ),
                    encoding="utf-8",
                )
                return "landed"

            # opt-fail commits a draft then falsifies the hypothesis -> enters failed terminal state.
            (worktree / "models" / "fast_op.py").write_text(
                "def run_op(x):\n    return x - 1\n",
                encoding="utf-8",
            )
            _git(worktree, "add", "-A")
            _git(worktree, "commit", "-s", "-m", "falsified draft commit")
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "HYPOTHESIS_FALSIFIED",
                        "summary": "hypothesis disproved in microbench",
                        "hypothesis_id": "hyp-gc-fail",
                    }
                ),
                encoding="utf-8",
            )
            return "falsified"

        if role == "challenger":
            dec_path.write_text(
                yaml.safe_dump({"decision": "OK", "summary": "challenger approved"}),
                encoding="utf-8",
            )
            return "ok"

        raise AssertionError(f"unexpected role {role}")

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(_handler),
        spool_executor=_GcSpoolExecutor(),
        poll_s=0.01,
        event_window_s=0.0,
        planner_retry_s=0.01,
        enable_worktree_gc=True,
    )
    res = wf.run()
    assert res.verdict == "done"

    # Both terminal worktrees were automatically removed by gc_terminal_worktrees!
    assert not (ws / "worktrees" / "opt-land").exists()
    assert not (ws / "worktrees" / "opt-fail").exists()

    # Archive git refs and patch files were preserved before removal!
    refs_out = _git(repo, "for-each-ref", "--format=%(refname)", "refs/perf-opt-archive")
    assert "opt-land-done" in refs_out
    assert "opt-fail-failed" in refs_out

    patches_dir = ws / "archive" / "patches"
    assert patches_dir.is_dir()
    assert (patches_dir / "opt-land.patch").is_file()
    assert (patches_dir / "opt-fail.patch").is_file()
    assert "return x * 3" in (patches_dir / "opt-land.patch").read_text(encoding="utf-8")
    assert "return x - 1" in (patches_dir / "opt-fail.patch").read_text(encoding="utf-8")

    # Confirm opt-land was genuinely merged into main repo HEAD as well!
    assert "return x * 3" in (repo / "models" / "fast_op.py").read_text(encoding="utf-8")

    # Confirm enable_worktree_gc=False preserves terminal worktrees untouched.
    ws_no_gc = tmp_path / "ws_no_gc"
    wf_no_gc = PerfOptimizeV2Workflow(
        spec,
        ws_no_gc,
        backend=FakeDevinBackend(_handler),
        enable_worktree_gc=False,
    )
    wf_no_gc.preflight()
    assert wf_no_gc.integrator is not None
    kept_wt = wf_no_gc.integrator.open("opt-keep")
    assert kept_wt.is_dir()
    from agent_flow.workflows.perf_optimize_v2.run.orchestrator import WorkerOutcome

    wf_no_gc._maybe_gc_terminal_worktree(
        PerfTask(id="opt-keep", kind="optimize", goal="keep", status="failed"),
        WorkerOutcome("HYPOTHESIS_FALSIFIED", summary="failed"),
    )
    assert kept_wt.is_dir()


def _make_sample_run_request(out_dir: Path, request_id: str, task_id: str, repo: Path) -> Any:
    from agent_flow.workflows.perf_optimize_v2.execution.executor_bridge import RunRequest
    from agent_flow.workflows.perf_optimize_v2.execution.tcb import RunSpec

    out_dir.mkdir(parents=True, exist_ok=True)
    spec = RunSpec(
        run_id=request_id,
        task_id=task_id,
        expected_commit_sha="a" * 40,
        expected_config_sha256="b" * 64,
        scenario_sha1="c" * 40,
        nonce="nonce-1234",
        exec_recipe_id="distilled_single_node_spool",
        exec_recipe_sha1="d" * 40,
        expected_gpus=4,
    )
    return RunRequest(
        request_id=request_id,
        task_id=task_id,
        phase="bench",
        commit_sha="a" * 40,
        repo_path=str(repo),
        gpus=4,
        out_dir=str(out_dir),
        run_spec=spec,
    )


def test_executor_turns_serialize_across_concurrent_dispatches_and_incidents(
    tmp_path: Path,
) -> None:
    """Concurrent dispatch and incident Executor turns serialize strictly (max active == 1)."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from agent_flow.workflows.perf_optimize_v2.agents.turns import TurnOutcome, TurnRequest

    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_exec_serial"
    spool = tmp_path / "spool_serial"
    spool.mkdir(parents=True)
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=spool)
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    wf = PerfOptimizeV2Workflow(spec, ws, backend=FakeDevinBackend(lambda _m, _p: "unused"))

    counter_lock = threading.Lock()
    active_turns = 0
    max_active_turns = 0
    captured_requests: list[TurnRequest] = []

    def _spy_run(turn_req: TurnRequest) -> TurnOutcome:
        nonlocal active_turns, max_active_turns
        with counter_lock:
            active_turns += 1
            max_active_turns = max(max_active_turns, active_turns)
            captured_requests.append(turn_req)
        try:
            time.sleep(0.08)
            assert turn_req.decision_file is not None
            dec_path = Path(turn_req.decision_file)
            if "executor dispatch " in turn_req.what:
                dec_path.write_text(
                    yaml.safe_dump(
                        {
                            "decision": "JOB_SUBMITTED",
                            "summary": f"submitted {turn_req.what}",
                            "job_id": f"job-{turn_req.attempt}",
                            "watch_path": str(ws / f"done-{turn_req.attempt}.rc"),
                            "site_id": "site-alpha",
                        }
                    ),
                    encoding="utf-8",
                )
            else:
                dec_path.write_text(
                    yaml.safe_dump(
                        {
                            "decision": "INFRA_RESOLVED",
                            "summary": "checked cluster health",
                        }
                    ),
                    encoding="utf-8",
                )
            return TurnOutcome(
                role=turn_req.role,
                task_id=turn_req.task_id,
                turn_id=f"{turn_req.attempt:03d}-executor",
                text="ok",
            )
        finally:
            with counter_lock:
                active_turns -= 1

    wf.turn_executor.run = _spy_run  # type: ignore[method-assign]

    req1 = _make_sample_run_request(ws / "run1", "req-1", "opt-1", repo)
    req2 = _make_sample_run_request(ws / "run2", "req-2", "opt-2", repo)
    barrier = threading.Barrier(3)

    def _call_dispatch(req: Any) -> ExecutorJobHandle:
        barrier.wait(timeout=5.0)
        return wf._dispatch_run_request_via_executor(req)

    def _call_incident() -> dict[str, Any] | None:
        barrier.wait(timeout=5.0)
        return wf._run_executor_turn(
            [{"blame": "INFRA_FAULT", "site_id": "site-alpha", "reason": "transient queue stall"}]
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        f_d1 = pool.submit(_call_dispatch, req1)
        f_d2 = pool.submit(_call_dispatch, req2)
        f_inc = pool.submit(_call_incident)
        h1 = f_d1.result(timeout=10.0)
        h2 = f_d2.result(timeout=10.0)
        inc_payload = f_inc.result(timeout=10.0)

    assert max_active_turns == 1
    assert active_turns == 0
    assert h1.job_id and h2.job_id and h1.job_id != h2.job_id
    assert inc_payload is not None and inc_payload["decision"] == "INFRA_RESOLVED"
    assert len(captured_requests) == 3

    dispatch_reqs = [r for r in captured_requests if "executor dispatch " in r.what]
    incident_reqs = [r for r in captured_requests if "executor ops turn " in r.what]
    assert len(dispatch_reqs) == 2
    assert len(incident_reqs) == 1
    assert all(r.timeout_s == 480.0 for r in dispatch_reqs)
    assert all(r.timeout_s == 600.0 for r in incident_reqs)


def test_executor_timeout_adopts_written_job_handle_or_fails_gracefully(tmp_path: Path) -> None:
    """Dispatch TurnTimeout adopts valid executor_job.json; otherwise raises; incident returns None."""
    from agent_flow.workflows.perf_optimize_v2.agents.turns import TurnRequest, TurnTimeout

    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_exec_timeout"
    spool = tmp_path / "spool_timeout"
    spool.mkdir(parents=True)
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=spool)
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    logs: list[str] = []
    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(lambda _m, _p: "unused"),
        executor_dispatch_timeout_s=123.0,
        executor_incident_timeout_s=234.0,
        log=logs.append,
    )

    seen_timeouts: list[tuple[str, float | None]] = []

    # 1. Dispatch TurnTimeout AFTER executor_job.json was written -> adopts job handle without error.
    req_adopt = _make_sample_run_request(ws / "run_adopt", "req-adopt", "opt-adopt", repo)
    watch_file = str(ws / "run_adopt" / "done.rc")

    def _timeout_after_writing_handle(turn_req: TurnRequest) -> Any:
        seen_timeouts.append((turn_req.what, turn_req.timeout_s))
        Path(req_adopt.executor_job_path).write_text(
            json.dumps(
                {
                    "job_id": "slurm-recovered-77",
                    "watch_path": watch_file,
                    "site_id": "site-alpha",
                    "slurm_job_id": "998877",
                }
            ),
            encoding="utf-8",
        )
        raise TurnTimeout("001-executor: no answer within 123s (executor turn timeout).")

    wf.turn_executor.run = _timeout_after_writing_handle  # type: ignore[method-assign]
    adopted = wf._dispatch_run_request_via_executor(req_adopt)
    assert isinstance(adopted, ExecutorJobHandle)
    assert adopted.job_id == "slurm-recovered-77"
    assert adopted.watch_path == watch_file
    assert adopted.out_dir == str(ws / "run_adopt")
    assert adopted.site_id == "site-alpha"
    assert adopted.slurm_job_id == "998877"
    assert seen_timeouts[-1][1] == 123.0

    # 2. Dispatch TurnTimeout WITHOUT executor_job.json -> raises clear RuntimeError.
    req_missing = _make_sample_run_request(ws / "run_missing", "req-missing", "opt-missing", repo)

    def _timeout_no_file(turn_req: TurnRequest) -> Any:
        seen_timeouts.append((turn_req.what, turn_req.timeout_s))
        raise TurnTimeout("002-executor: no answer within 123s (executor turn timeout).")

    wf.turn_executor.run = _timeout_no_file  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="executor dispatch timed out"):
        wf._dispatch_run_request_via_executor(req_missing)

    # 3. Dispatch TurnTimeout with incomplete executor_job.json (null job_id) -> still raises.
    req_bad = _make_sample_run_request(ws / "run_bad", "req-bad", "opt-bad", repo)
    Path(req_bad.executor_job_path).write_text(
        json.dumps({"job_id": None, "watch_path": "/tmp/watch.rc"}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="executor dispatch timed out"):
        wf._dispatch_run_request_via_executor(req_bad)

    # 4. Incident TurnTimeout -> logs clear warning and safely returns None.
    res = wf._run_executor_turn(
        [{"blame": "INFRA_FAULT", "site_id": "site-alpha", "reason": "node hung"}]
    )
    assert res is None
    assert seen_timeouts[-1][1] == 234.0
    assert any("incident ops turn" in msg and "timed out" in msg for msg in logs)

    # 5. Stale executor_job.json from an earlier attempt is unlinked before dispatch AND
    #    _try_recover_executor_job_handle rejects older mtime / mismatched 8-hex suffix / old watch_path.
    req_retry = _make_sample_run_request(
        ws / "run_retry", "sweep-demo-b8c948d1", "scout-demo", repo
    )
    stale_watch = ws / "run_retry" / "sweep-demo-6a3087ae.rc"
    stale_watch.write_text("143\n", encoding="utf-8")
    stale_ej = Path(req_retry.executor_job_path)
    stale_ej.write_text(
        json.dumps({"job_id": "sweep-demo-6a3087ae", "watch_path": str(stale_watch)}),
        encoding="utf-8",
    )
    old_ts = stale_ej.stat().st_mtime - 3600.0
    os.utime(stale_ej, (old_ts, old_ts))
    os.utime(stale_watch, (old_ts, old_ts))
    assert wf._try_recover_executor_job_handle(req_retry, min_mtime=old_ts + 100.0) is None
    # Even if freshly touched with mismatched 8-hex suffix for the same task prefix, still rejected!
    os.utime(stale_ej, None)
    assert wf._try_recover_executor_job_handle(req_retry, min_mtime=old_ts + 100.0) is None
    # And _dispatch_run_request_via_executor unlinks stale_ej before invoking turn_executor.run.
    wf.turn_executor.run = _timeout_no_file  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="executor dispatch timed out"):
        wf._dispatch_run_request_via_executor(req_retry)
    assert not stale_ej.exists()


def test_planner_turn_timeout_recovers_valid_decision(tmp_path: Path) -> None:
    """_run_planner adopts a valid decision+graph already written before TurnTimeout."""
    from agent_flow.workflows.perf_optimize_v2.agents.turns import TurnTimeout
    from agent_flow.workflows.perf_optimize_v2.run.graph import PerfGraph, PerfTask
    from agent_flow.workflows.perf_optimize_v2.run.orchestrator import PlannerTurn

    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_planner_timeout"
    spool = tmp_path / "spool_planner_timeout"
    spool.mkdir(parents=True)
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=spool)
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(lambda _m, _p: "unused"),
        poll_s=0.01,
    )
    wf.system_prompts["planner"] = "test planner system prompt"
    graph = PerfGraph(
        tasks=[
            PerfTask(
                id="scout-1",
                kind="frontier_scout",
                goal="Initial scout",
                status="done",
                pool="bench",
                gpus=4,
            )
        ]
    )
    turn = PlannerTurn(
        events=[],
        graph=graph,
        frontier=wf.blackboard.load_frontier(),
        refusals=[],
        resources={"max_parallel": 4},
        e2e_reconcile_owed=0,
    )

    # Case 1: Planner writes valid proposed graph + decision file then ACP times out -> recovered!
    def _timeout_after_writing_valid_graph(turn_req: Any) -> Any:
        proposed = ws / "tasks" / "planner" / "proposed" / f"graph-{wf._planner_seq:03d}.yaml"
        proposed.parent.mkdir(parents=True, exist_ok=True)
        new_graph = PerfGraph(
            tasks=[
                *graph.tasks,
                PerfTask(
                    id="opt-recovered",
                    kind="optimize",
                    goal="Recovered after timeout",
                    status="pending",
                    pool="dev",
                    gpus=4,
                ),
            ]
        )
        new_graph.save(proposed)
        turn_req.decision_file.parent.mkdir(parents=True, exist_ok=True)
        turn_req.decision_file.write_text(
            yaml.safe_dump(
                {
                    "decision": "GRAPH_UPDATED",
                    "summary": "Added opt-recovered before timeout",
                    "graph_path": str(proposed),
                }
            ),
            encoding="utf-8",
        )
        raise TurnTimeout("planner timed out after writing decision")

    wf.turn_executor.run = _timeout_after_writing_valid_graph  # type: ignore[method-assign]
    answer = wf._plan(turn)
    assert answer.decision == "GRAPH_UPDATED"
    assert answer.graph is not None
    assert "opt-recovered" in answer.graph.by_id()

    # Case 2: Planner times out without writing a decision file -> still raises TurnTimeout.
    def _timeout_without_file(turn_req: Any) -> Any:
        raise TurnTimeout("planner timed out with no decision")

    wf.turn_executor.run = _timeout_without_file  # type: ignore[method-assign]
    with pytest.raises(TurnTimeout):
        wf._plan(turn)


def test_optimizer_submit_job_thin_passthrough_suspend_and_resume(tmp_path: Path) -> None:
    """Optimizer SUBMIT_JOB passes request_path to AgentDrivenExecutor, suspends at 0 tokens, and resumes."""
    import threading
    import time

    from agent_flow.workflows.perf_optimize_v2.execution.executor_bridge import (
        AgentDrivenExecutor,
        ExecutorJobHandle,
        RunRequest,
    )
    from agent_flow.workflows.perf_optimize_v2.execution.ops_memory import OpsMemoryStore

    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_submit_job"
    spool = tmp_path / "spool_submit_job"
    for sub in ("pending", "running", "done", "logs"):
        (spool / sub).mkdir(parents=True)
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=spool)
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    dispatched: list[RunRequest] = []
    state: dict[str, Any] = {"planner_turns": 0, "opt_turns": 0, "resumed_prompts": []}

    def _dispatch_dev(req: RunRequest) -> ExecutorJobHandle:
        dispatched.append(req)
        out_dir = Path(req.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = "dev" if req.phase == "dev_job" else req.phase
        job_id = f"{prefix}-{req.task_id}-abc123"
        watch = spool / "done" / f"{job_id}.rc"

        def _finish() -> None:
            time.sleep(0.05)
            if req.phase == "dev_job":
                (out_dir / "bench.json").write_text('{"latency_ms": 1.2}\n', encoding="utf-8")
            else:
                _write_agentx_json(
                    out_dir / "summary.json", x_value=120.0, y_value=120000.0, num_gpus=8
                )
            (spool / "done" / f"{job_id}.json").write_text(
                json.dumps({"rc": 0, "detail": f"{req.phase} ok"}), encoding="utf-8"
            )
            watch.write_text("0\n", encoding="utf-8")

        threading.Thread(target=_finish, daemon=True).start()
        return ExecutorJobHandle(
            job_id=job_id,
            watch_path=str(watch),
            site_id="site-healthy",
            slurm_job_id="778899",
            spool=str(spool),
            out_dir=str(out_dir),
        )

    def _agent(meta: dict[str, Any], prompt: str) -> str:
        role = meta["role"]
        dec_match = _DECISION_PATH_RE.search(prompt)
        assert dec_match is not None
        dec_path = Path(dec_match.group(1))
        dec_path.parent.mkdir(parents=True, exist_ok=True)
        if role == "planner":
            state["planner_turns"] += 1
            if state["planner_turns"] == 1:
                gp_match = _PROPOSED_GRAPH_RE.search(prompt)
                assert gp_match is not None
                gp = Path(gp_match.group(1))
                gp.parent.mkdir(parents=True, exist_ok=True)
                gp.write_text(
                    yaml.safe_dump(
                        {
                            "tasks": [
                                {
                                    "id": "opt-submit",
                                    "kind": "optimize",
                                    "goal": "Run dev_job microbench via SUBMIT_JOB",
                                }
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
                dec_path.write_text(
                    yaml.safe_dump(
                        {
                            "decision": "GRAPH_UPDATED",
                            "summary": "Seed opt-submit",
                            "graph_path": str(gp),
                        }
                    ),
                    encoding="utf-8",
                )
                return "seeded"
            dec_path.write_text(
                yaml.safe_dump({"decision": "DONE", "summary": "Complete"}),
                encoding="utf-8",
            )
            return "done"

        if role == "optimizer":
            state["opt_turns"] += 1
            if state["opt_turns"] == 1:
                req_path = ws / "tasks" / "opt-submit" / "dev_jobs" / "mb" / "run_request.json"
                out_dir = req_path.parent / "out"
                req_path.parent.mkdir(parents=True, exist_ok=True)
                req_path.write_text(
                    json.dumps(
                        {
                            "phase": "dev_job",
                            "job_name": "mb",
                            "command": "python3 microbench.py --out $OUT_DIR/bench.json",
                            "gpus": 1,
                            "wall_s": 900,
                            "out_dir": str(out_dir),
                        }
                    ),
                    encoding="utf-8",
                )
                dec_path.write_text(
                    yaml.safe_dump(
                        {
                            "decision": "SUBMIT_JOB",
                            "summary": "Submit dev microbench via Executor",
                            "request_path": str(req_path),
                            "resume_hint": "Read out/bench.json and commit",
                        }
                    ),
                    encoding="utf-8",
                )
                return "submitted"

            state["resumed_prompts"].append(prompt)
            wt = Path(meta["cwd"])
            (wt / "models" / "fast_op.py").write_text(
                "def run_op(x):\n    return x * 2\n", encoding="utf-8"
            )
            (wt / "tests").mkdir(exist_ok=True)
            (wt / "tests" / "test_fast_op.py").write_text(
                "from models.fast_op import run_op\n\ndef test_run_op():\n    assert run_op(4) == 8\n",
                encoding="utf-8",
            )
            _git(wt, "add", "-A")
            _git(wt, "commit", "-s", "-m", "apply microbench opt with behavioral test")
            tip_sha = _git(wt, "rev-parse", "HEAD")
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "CANDIDATE_READY",
                        "summary": "Verified microbench and committed",
                        "commit_sha": tip_sha,
                    }
                ),
                encoding="utf-8",
            )
            return "ready"

        raise AssertionError(f"unexpected role {role}")

    ops = OpsMemoryStore(ws / "ops_memory")
    agent_exec = AgentDrivenExecutor(workspace=ws, ops_memory=ops, dispatch_fn=_dispatch_dev)
    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(_agent),
        spool_executor=agent_exec,
        poll_s=0.02,
        event_window_s=0.01,
    )
    res = wf.run()
    assert res.verdict == "done"
    # Single Execution Plane: both Optimizer dev_job AND CheckRunner bench went through AgentDrivenExecutor!
    assert len(dispatched) == 2
    assert dispatched[0].phase == "dev_job"
    assert dispatched[0].command == "python3 microbench.py --out $OUT_DIR/bench.json"
    assert dispatched[1].phase == "bench"
    assert state["opt_turns"] == 2
    assert len(state["resumed_prompts"]) == 1
    resumed = state["resumed_prompts"][0]
    assert "dev-opt-submit-abc123" in resumed
    assert "site=`site-healthy`" in resumed
    assert "Read out/bench.json and commit" in resumed


def test_waiting_job_stall_detection_cooldown_rebind_and_requeue(tmp_path: Path) -> None:
    """PerfGraphOrchestrator emits WAITING_JOB_STALL_CHECK with cooldown and applies rebind/requeue."""
    import os
    import threading
    import time

    from agent_flow.workflows.perf_optimize_v2.execution.executor_bridge import (
        AgentDrivenExecutor,
        ExecutorJobHandle,
    )
    from agent_flow.workflows.perf_optimize_v2.execution.ops_memory import OpsMemoryStore
    from agent_flow.workflows.perf_optimize_v2.run.graph import PerfGraph, PerfTask
    from agent_flow.workflows.perf_optimize_v2.run.orchestrator import (
        CallbackPerfServices,
        PerfGraphOrchestrator,
        PlannerAnswer,
        WorkerOutcome,
    )

    ws = tmp_path / "ws_stall"
    ws.mkdir()
    spool_a = tmp_path / "spool_a"
    spool_b = tmp_path / "spool_b"
    for sp in (spool_a, spool_b):
        for sub in ("pending", "running", "done", "logs"):
            (sp / sub).mkdir(parents=True)

    old_job = "dev-opt-p-111111"
    new_job = "dev-opt-p-222222"
    run_job = "dev-opt-r-333333"
    ok_job = "dev-opt-ok-444444"
    (spool_a / "pending" / f"{old_job}.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    old_ts = time.time() - 500.0
    os.utime(spool_a / "pending" / f"{old_job}.sh", (old_ts, old_ts))

    ops = OpsMemoryStore(ws / "ops_memory")
    agent_exec = AgentDrivenExecutor(
        workspace=ws,
        ops_memory=ops,
        dispatch_fn=lambda req: ExecutorJobHandle(job_id="unused", watch_path=str(spool_a / "x")),
    )

    incidents_seen: list[dict[str, Any]] = []
    worker_calls = {"opt-p": 0, "opt-r": 0, "opt-ok": 0}
    rebound_watch = spool_b / "done" / f"{new_job}.rc"
    stop_ok_hb = threading.Event()

    def _run_worker(task: PerfTask, resume_ctx: dict[str, Any] | None) -> WorkerOutcome:
        worker_calls[task.id] += 1
        if task.id == "opt-p" and worker_calls["opt-p"] == 1:
            wp = str(spool_a / "done" / f"{old_job}.rc")
            agent_exec.rebind_job(
                old_job,
                {"job_id": old_job, "watch_path": wp, "spool": str(spool_a), "site_id": "site-a"},
            )
            return WorkerOutcome(
                decision="WAITING_JOB",
                summary="Suspended on site-a",
                job_id=old_job,
                spool=str(spool_a),
                payload={"watch_path": wp, "site_id": "site-a"},
            )
        if task.id == "opt-r" and worker_calls["opt-r"] == 1:
            wp = str(spool_a / "done" / f"{run_job}.rc")
            run_sh = spool_a / "running" / f"{run_job}.sh"
            run_sh.write_text("#!/bin/bash\n", encoding="utf-8")
            log_p = spool_a / "logs" / f"{run_job}.log"
            log_p.write_text("hung\n", encoding="utf-8")
            os.utime(run_sh, (old_ts, old_ts))
            os.utime(log_p, (old_ts, old_ts))
            agent_exec.rebind_job(
                run_job,
                {"job_id": run_job, "watch_path": wp, "spool": str(spool_a), "site_id": "site-a"},
            )
            return WorkerOutcome(
                decision="WAITING_JOB",
                summary="Running hung job on site-a",
                job_id=run_job,
                spool=str(spool_a),
                payload={"watch_path": wp, "site_id": "site-a"},
            )
        if task.id == "opt-ok" and worker_calls["opt-ok"] == 1:
            wp = str(spool_b / "done" / f"{ok_job}.rc")
            (spool_b / "running" / f"{ok_job}.sh").write_text("#!/bin/bash\n", encoding="utf-8")
            ok_log = spool_b / "logs" / f"{ok_job}.log"
            ok_log.write_text("progressing\n", encoding="utf-8")
            agent_exec.rebind_job(
                ok_job,
                {"job_id": ok_job, "watch_path": wp, "spool": str(spool_b), "site_id": "site-b"},
            )

            def _hb() -> None:
                while not stop_ok_hb.is_set():
                    try:
                        now = time.time()
                        os.utime(ok_log, (now, now))
                    except OSError:
                        pass
                    time.sleep(0.03)

            threading.Thread(target=_hb, daemon=True).start()
            return WorkerOutcome(
                decision="WAITING_JOB",
                summary="Active healthy job",
                job_id=ok_job,
                spool=str(spool_b),
                payload={"watch_path": wp, "site_id": "site-b"},
            )
        return WorkerOutcome(decision="CANDIDATE_READY", summary="done")

    def _poll_job(task: PerfTask, job_id: str, spool: str) -> tuple[bool, int | None]:
        wp = (
            Path(task.waiting_watch_path)
            if task.waiting_watch_path
            else Path(spool) / "done" / f"{job_id}.rc"
        )
        if wp.is_file():
            return True, int(wp.read_text(encoding="utf-8").strip())
        return False, None

    def _handle_incidents(batch: Any) -> dict[str, Any]:
        rebound: dict[str, Any] = {}
        requeue: list[str] = []
        for inc in batch:
            incidents_seen.append(dict(inc))
            tid = str(inc.get("task_id") or "")
            if tid == "opt-p":
                (spool_b / "running" / f"{new_job}.sh").write_text(
                    "#!/bin/bash\n", encoding="utf-8"
                )
                agent_exec.rebind_job(
                    old_job,
                    {
                        "job_id": new_job,
                        "watch_path": str(rebound_watch),
                        "site_id": "site-b",
                        "spool": str(spool_b),
                    },
                )
                rebound["opt-p"] = {
                    "job_id": new_job,
                    "watch_path": str(rebound_watch),
                    "site_id": "site-b",
                    "spool": str(spool_b),
                }

                def _complete_rebound() -> None:
                    time.sleep(0.10)
                    rebound_watch.write_text("0\n", encoding="utf-8")
                    (spool_b / "done" / f"{ok_job}.rc").write_text("0\n", encoding="utf-8")
                    stop_ok_hb.set()

                threading.Thread(target=_complete_rebound, daemon=True).start()
            elif tid == "opt-r":
                requeue.append("opt-r")
        return {
            "decision": "OPS_ACTION_APPLIED",
            "summary": "Handled stalled waiting_jobs",
            "rebound_jobs": rebound,
            "requeue_tasks": requeue,
        }

    planner_calls = {"n": 0}

    def _plan(turn: Any) -> PlannerAnswer:
        planner_calls["n"] += 1
        if planner_calls["n"] == 1:
            return PlannerAnswer(
                decision="GRAPH_UPDATED",
                summary="Seed 3 tasks",
                graph=PerfGraph(
                    tasks=[
                        PerfTask(id="opt-p", kind="optimize", goal="pending stall failover"),
                        PerfTask(id="opt-r", kind="optimize", goal="running silent stall requeue"),
                        PerfTask(id="opt-ok", kind="optimize", goal="healthy active job"),
                    ]
                ),
            )
        if all(t.status == "done" for t in turn.graph.tasks):
            return PlannerAnswer(decision="DONE", summary="All done")
        return PlannerAnswer(decision="GRAPH_UPDATED", summary="keep going", graph=turn.graph)

    services = CallbackPerfServices(
        plan_fn=_plan,
        run_task_fn=_run_worker,
        poll_job_fn=_poll_job,
        probe_job_progress_fn=agent_exec.probe_job_progress,
    )
    orch = PerfGraphOrchestrator(
        services,
        ws,
        max_parallel=5,
        poll_s=0.02,
        event_window_s=0.01,
        on_executor_incident=_handle_incidents,
        executor_cooldown_s=0.0,
        waiting_job_stall_s=0.15,
        waiting_job_stall_cooldown_s=60.0,
    )
    try:
        result = orch.run()
    finally:
        stop_ok_hb.set()
    assert result == "done"
    assert worker_calls["opt-p"] == 2
    assert worker_calls["opt-r"] == 2
    assert worker_calls["opt-ok"] == 2

    stall_by_task = [
        inc["task_id"] for inc in incidents_seen if inc.get("kind") == "WAITING_JOB_STALL_CHECK"
    ]
    assert stall_by_task.count("opt-p") == 1  # Cooldown prevented duplicate spam
    assert stall_by_task.count("opt-r") == 1
    assert "opt-ok" not in stall_by_task  # Healthy active job never triggered false positive

    by_id = orch.graph.by_id()
    assert by_id["opt-r"].attempts == 1  # Requeue did not burn extra attempt budget
    assert by_id["opt-p"].status == "done"
    assert by_id["opt-r"].status == "done"
    assert by_id["opt-ok"].status == "done"


def test_submit_job_uses_worktree_head_and_classifies_executor_errors_as_environment(
    tmp_path: Path,
) -> None:
    """_submit_optimizer_dev_job resolves worktree HEAD and treats Executor errors as environment."""
    from agent_flow.workflows.perf_optimize_v2.agents.decisions import DecisionValidationError
    from agent_flow.workflows.perf_optimize_v2.execution.executor_bridge import (
        AgentDrivenExecutor,
        ExecutorJobHandle,
        RunRequest,
    )
    from agent_flow.workflows.perf_optimize_v2.execution.ops_memory import OpsMemoryStore

    repo = _make_signed_repo(tmp_path)
    base_sha = _git(repo, "rev-parse", "HEAD")
    ws = tmp_path / "ws_submit_wt_head"
    spool = tmp_path / "spool_submit_wt_head"
    for sub in ("pending", "running", "done", "logs"):
        (spool / sub).mkdir(parents=True)
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=spool)
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    seen_requests: list[RunRequest] = []
    mode = {"fail_dispatch": False}

    def _dispatch(req: RunRequest) -> ExecutorJobHandle:
        seen_requests.append(req)
        if mode["fail_dispatch"]:
            raise DecisionValidationError("simulated executor JOB_SUBMITTED schema failure")
        return ExecutorJobHandle(
            job_id="dev-opt-wt-111111",
            watch_path=str(spool / "done" / "dev-opt-wt-111111.rc"),
            site_id="site-a",
            slurm_job_id="",
            spool=str(spool),
            out_dir=req.out_dir,
        )

    ops = OpsMemoryStore(ws / "ops_memory")
    agent_exec = AgentDrivenExecutor(workspace=ws, ops_memory=ops, dispatch_fn=_dispatch)
    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(lambda _meta, _prompt: "noop"),
        spool_executor=agent_exec,
    )
    wf.preflight()
    assert wf.integrator is not None
    task = PerfTask(id="opt-wt", kind="optimize", goal="verify worktree HEAD staging")
    wt = wf.integrator.open(task.id)
    (wt / "models" / "fast_op.py").write_text(
        "def run_op(x):\n    return x * 3\n", encoding="utf-8"
    )
    _git(wt, "add", "-A")
    _git(wt, "commit", "-s", "-m", "wip kernel edit in task worktree")
    wt_head = _git(wt, "rev-parse", "HEAD")
    assert wt_head != base_sha

    req_path = ws / "tasks" / task.id / "dev_jobs" / "probe" / "run_request.json"
    req_path.parent.mkdir(parents=True, exist_ok=True)
    req_path.write_text(
        json.dumps({"phase": "dev_job", "command": "python3 probe.py", "gpus": 1}),
        encoding="utf-8",
    )

    # 1. Normal submit forwards worktree HEAD (not base_sha) and succeeds with empty slurm_job_id.
    out_ok = wf._submit_optimizer_dev_job(
        task,
        worktree=wt,
        session_id="sess-1",
        payload={"decision": "SUBMIT_JOB", "request_path": str(req_path)},
        summary="submit probe",
    )
    assert out_ok.decision == "WAITING_JOB"
    assert len(seen_requests) == 1
    assert seen_requests[0].commit_sha == wt_head
    assert seen_requests[0].repo_path == str(wt)

    # 2. Executor dispatch failure (even DecisionValidationError/ValueError) -> blocked_reason='environment'.
    mode["fail_dispatch"] = True
    out_env = wf._submit_optimizer_dev_job(
        task,
        worktree=wt,
        session_id="sess-1",
        payload={"decision": "SUBMIT_JOB", "request_path": str(req_path)},
        summary="submit probe",
    )
    assert out_env.decision == "BLOCKED"
    assert out_env.blocked_reason == "environment"
    assert "Executor dev_job dispatch failed" in out_env.summary

    # 3. Genuine Optimizer run_request.json error -> blocked_reason='invalid_run_request'.
    bad_req = ws / "tasks" / task.id / "dev_jobs" / "bad" / "run_request.json"
    bad_req.parent.mkdir(parents=True, exist_ok=True)
    bad_req.write_text(
        json.dumps({"phase": "dev_job", "command": "echo hi", "site_id": "site-a"}),
        encoding="utf-8",
    )
    out_bad = wf._submit_optimizer_dev_job(
        task,
        worktree=wt,
        session_id="sess-1",
        payload={"decision": "SUBMIT_JOB", "request_path": str(bad_req)},
        summary="submit bad",
    )
    assert out_bad.decision == "BLOCKED"
    assert out_bad.blocked_reason == "invalid_run_request"


def test_executor_dispatch_empty_slurm_id_and_invalid_decision_handle_adoption(
    tmp_path: Path,
) -> None:
    """Executor dispatch accepts empty slurm_job_id and adopts fresh executor_job.json on bad decision."""
    from agent_flow.workflows.perf_optimize_v2.execution.executor_bridge import (
        ExecutorDispatchError,
        RunRequest,
    )
    from agent_flow.workflows.perf_optimize_v2.execution.tcb import build_run_spec

    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_exec_recover"
    spool = tmp_path / "spool_exec_recover"
    for sub in ("pending", "running", "done", "logs"):
        (spool / sub).mkdir(parents=True)
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=spool)
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    scenario = {"mode": "warm_empty_sji"}

    def _exec_agent(_meta: dict[str, Any], prompt: str) -> str:
        dec_match = _DECISION_PATH_RE.search(prompt)
        assert dec_match is not None
        dec_path = Path(dec_match.group(1))
        dec_path.parent.mkdir(parents=True, exist_ok=True)
        out_dir = ws / "tasks" / "opt-x" / "dev_jobs" / scenario["mode"] / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        ej_path = out_dir / "executor_job.json"
        watch = spool / "done" / f"dev-{scenario['mode']}-abc123.rc"

        if scenario["mode"] == "warm_empty_sji":
            ej_path.write_text(
                json.dumps(
                    {
                        "request_id": "req-warm-01",
                        "job_id": "dev-warm_empty_sji-abc123",
                        "watch_path": str(watch),
                        "out_dir": str(out_dir),
                        "site_id": "site-a",
                        "slurm_job_id": "",
                    }
                ),
                encoding="utf-8",
            )
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "JOB_SUBMITTED",
                        "summary": "Reused warm watcher",
                        "job_id": "dev-warm_empty_sji-abc123",
                        "watch_path": str(watch),
                        "site_id": "site-a",
                        "slurm_job_id": "",
                    }
                ),
                encoding="utf-8",
            )
        elif scenario["mode"] == "bad_decision_with_fresh_handle":
            ej_path.write_text(
                json.dumps(
                    {
                        "request_id": "req-adopt-02",
                        "job_id": "dev-bad_decision_with_fresh_handle-abc123",
                        "watch_path": str(watch),
                        "out_dir": str(out_dir),
                        "site_id": "site-a",
                        "slurm_job_id": "",
                    }
                ),
                encoding="utf-8",
            )
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "JOB_SUBMITTED",
                        "summary": "Submitted but wrote invalid extra key",
                        "job_id": "dev-bad_decision_with_fresh_handle-abc123",
                        "watch_path": str(watch),
                        "unexpected_key": "boom",
                    }
                ),
                encoding="utf-8",
            )
        else:
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "JOB_SUBMITTED",
                        "summary": "Bad decision and no handle",
                        "job_id": "dev-missing",
                    }
                ),
                encoding="utf-8",
            )
        return "done"

    wf = PerfOptimizeV2Workflow(spec, ws, backend=FakeDevinBackend(_exec_agent))
    wf.preflight()

    def _make_req(req_id: str, mode_name: str) -> RunRequest:
        out_dir = ws / "tasks" / "opt-x" / "dev_jobs" / mode_name / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        return RunRequest(
            request_id=req_id,
            task_id="opt-x",
            phase="dev_job",
            commit_sha="deadbeef",
            repo_path=str(repo),
            deployment="agg",
            gpus=1,
            out_dir=str(out_dir),
            run_spec=build_run_spec(
                run_id=req_id,
                task_id="opt-x",
                expected_commit_sha="deadbeef",
                expected_config_sha256="0" * 64,
                scenario_sha1="1" * 40,
                exec_recipe_id="distilled_single_node_spool",
                exec_recipe_sha1="2" * 40,
                expected_gpus=1,
            ),
            executor_job_path=str(out_dir / "executor_job.json"),
            command="echo ok",
        )

    # 1. Warm watcher empty slurm_job_id passes validation directly.
    scenario["mode"] = "warm_empty_sji"
    h1 = wf._dispatch_run_request_via_executor(_make_req("req-warm-01", "warm_empty_sji"))
    assert h1.job_id == "dev-warm_empty_sji-abc123"
    assert h1.slurm_job_id == ""

    # 2. Invalid Executor decision YAML still adopts fresh executor_job.json instead of abandoning job.
    scenario["mode"] = "bad_decision_with_fresh_handle"
    h2 = wf._dispatch_run_request_via_executor(
        _make_req("req-adopt-02", "bad_decision_with_fresh_handle")
    )
    assert h2.job_id == "dev-bad_decision_with_fresh_handle-abc123"

    # 3. Invalid Executor decision YAML without handle raises ExecutorDispatchError (not ValueError).
    scenario["mode"] = "bad_decision_no_handle"
    with pytest.raises(ExecutorDispatchError):
        wf._dispatch_run_request_via_executor(_make_req("req-fail-03", "bad_decision_no_handle"))


def test_collect_async_bench_missing_outputs_returns_blocked_instead_of_missing_receipt(
    tmp_path: Path,
) -> None:
    """Missing/unparsable rc=0 bench outputs return BLOCKED(environment), never silent receipt=None."""
    from types import SimpleNamespace

    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_empty_rc0"
    spool = tmp_path / "spool"
    (spool / "done").mkdir(parents=True)
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=spool)
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    ctrl_json = tmp_path / "control.json"
    ctrl_json.write_text(
        json.dumps(
            {
                "output_token_throughput_per_user": {"avg": 103.1},
                "output_token_throughput": {"avg": 113907.4},
                "request_count": {"avg": 100},
                "error_request_count": {"avg": 0},
            }
        ),
        encoding="utf-8",
    )
    corrupt_json = tmp_path / "corrupt.json"
    corrupt_json.write_text("{not-valid-json", encoding="utf-8")

    mode = {"case": "empty_ok_true"}

    def _collect(meta: Mapping[str, Any], *, rc: int | None = None) -> dict[str, Any]:
        if mode["case"] == "empty_ok_true":
            # Exact SSHFS dcache race signature: rc=0, ok=True, provenance_ok=True, control present,
            # candidate/raw_result_paths empty!
            return {
                "ok": True,
                "rc": 0,
                "provenance_ok": True,
                "control_output_paths": [str(ctrl_json)],
                "raw_result_paths": [],
                "job_id": str(meta.get("job_id") or ""),
                "detail": "job completed with rc=0",
            }
        return {
            "ok": True,
            "rc": 0,
            "provenance_ok": True,
            "raw_result_paths": [str(corrupt_json)],
            "job_id": str(meta.get("job_id") or ""),
            "detail": "job completed with rc=0",
        }

    logs: list[str] = []
    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        backend=FakeDevinBackend(lambda _r, _p: "ok"),
        spool_executor=SimpleNamespace(
            submit_bench_candidate=lambda **_kw: {"job_id": "j-ab", "spool": str(spool)},
            collect_bench_candidate=_collect,
        ),
        log=logs.append,
        enable_challenger=False,
    )
    wf.preflight()
    assert wf.integrator is not None
    wt = wf.integrator.open("opt-sshfs")
    (wt / "models" / "fast_op.py").write_text(
        "def run_op(x):\n    return x * 9\n", encoding="utf-8"
    )
    _git(wt, "add", "models/fast_op.py")
    _git(wt, "commit", "-s", "-m", "candidate")
    tip_sha = _git(wt, "rev-parse", "HEAD")

    task = PerfTask(id="opt-sshfs", kind="optimize", goal="test sshfs race", gpus=4)
    (spool / "done" / "ab-race-1.rc").write_text("0\n", encoding="utf-8")

    # Case A: rc=0, ok=True, provenance_ok=True, empty candidate outputs -> BLOCKED(environment).
    wf._suspend_async_job(
        task,
        phase="verify_and_land",
        meta={"job_id": "ab-race-1", "spool": str(spool)},
        raw_submit={"job_id": "ab-race-1", "spool": str(spool)},
        context={
            "target_task_id": "opt-sshfs",
            "branch": wf.integrator.branch("opt-sshfs"),
            "commit_sha": tip_sha,
            "stage": "paired_ab",
            "paired_ab_with_control": True,
        },
        summary_prefix="paired ab",
    )
    saved = wf._read_async_job(task.id)
    assert saved is not None
    out_a, rcpt_a, _ = wf._collect_async_bench_candidate(task, saved, job_rc=0, poll_verified=True)
    assert out_a is not None
    assert out_a.decision == "BLOCKED"
    assert out_a.blocked_reason == "environment"
    assert rcpt_a is None
    assert any("transient bench failure/missing outputs" in ln for ln in logs)

    # Case B: unparsable harness output -> BLOCKED(environment) instead of silent receipt=None.
    mode["case"] = "corrupt_json"
    wf._suspend_async_job(
        task,
        phase="verify_and_land",
        meta={"job_id": "ab-race-1", "spool": str(spool)},
        raw_submit={"job_id": "ab-race-1", "spool": str(spool)},
        context={
            "target_task_id": "opt-sshfs",
            "branch": wf.integrator.branch("opt-sshfs"),
            "commit_sha": tip_sha,
            "stage": "single_arm",
        },
        summary_prefix="single arm",
    )
    saved_b = wf._read_async_job(task.id)
    assert saved_b is not None
    out_b, rcpt_b, _ = wf._collect_async_bench_candidate(
        task, saved_b, job_rc=0, poll_verified=True
    )
    assert out_b is not None
    assert out_b.decision == "BLOCKED"
    assert out_b.blocked_reason == "environment"
    assert "no parseable benchmark samples" in out_b.summary
    assert rcpt_b is None

    # Direct call to _build_and_sign_bench_receipt with empty samples logs a clear warning.
    logs.clear()
    rcpt_c, needs_ab = wf._build_and_sign_bench_receipt(
        task,
        "opt-sshfs",
        tip_sha,
        {"ok": True, "rc": 0, "provenance_ok": True, "raw_result_paths": []},
    )
    assert rcpt_c is None and needs_ab is False
    assert any("no candidate benchmark samples parsed" in ln for ln in logs)


def test_orchestrator_throttles_probe_job_progress_on_healthy_waiting_job(tmp_path: Path) -> None:
    """Healthy waiting_job does not hammer probe_job_progress on every poll tick."""
    from agent_flow.workflows.perf_optimize_v2.run.graph import PerfGraph, PerfTask
    from agent_flow.workflows.perf_optimize_v2.run.orchestrator import (
        CallbackPerfServices,
        PerfGraphOrchestrator,
        PlannerAnswer,
        WorkerOutcome,
    )

    ws = tmp_path / "ws_probe_throttle"
    ws.mkdir()
    probe_calls: list[str] = []

    def _probe(task: PerfTask, job_id: str, spool: str) -> dict[str, Any]:
        probe_calls.append(job_id)
        return {"state": "running", "idle_for_s": 5.0}

    services = CallbackPerfServices(
        plan_fn=lambda _ev: PlannerAnswer(decision="DONE", summary="done"),
        run_task_fn=lambda _t, _r=None: WorkerOutcome(decision="DONE", summary="ok"),
        probe_job_progress_fn=_probe,
    )
    orch = PerfGraphOrchestrator(
        services,
        ws,
        on_executor_incident=lambda _inc: {"decision": "OPS_ACTION_APPLIED"},
        waiting_job_stall_s=60.0,
        waiting_job_stall_cooldown_s=300.0,
    )
    orch.graph = PerfGraph(
        tasks=[
            PerfTask(
                id="opt-healthy",
                kind="optimize",
                goal="long healthy bench",
                status="waiting_job",
                waiting_job_id="ab-healthy-1",
                waiting_spool=str(tmp_path / "spool"),
                waiting_since="2020-01-01T00:00:00Z",
            )
        ]
    )
    for _ in range(5):
        orch._check_waiting_job_stalls()
    assert probe_calls == ["ab-healthy-1"]


def test_workflow_paired_ab_tradeoff_win_policy_passthrough_and_hard_redlines(
    tmp_path: Path,
) -> None:
    """Workflow forwards gates.noise tradeoff policy to judge_paired_ab_3se while keeping redlines."""
    repo = _make_signed_repo(tmp_path)
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=tmp_path / "spool")
    raw_task = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
    raw_task["objective"] = {"mode": "full_pareto"}
    raw_task["gates"] = {
        "noise": {
            "rule": "3se",
            "min_rel_pct": 1.0,
            "gray_zone_pct": 2.5,
            "tradeoff_net_pct": 1.0,
            "max_tradeoff_regress_pct": 2.5,
        }
    }
    task_yaml.write_text(yaml.safe_dump(raw_task), encoding="utf-8")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    wf = PerfOptimizeV2Workflow(
        spec, tmp_path / "ws_tradeoff", backend=FakeDevinBackend(lambda *_: "")
    )
    wf.preflight()
    assert wf.integrator is not None
    wt = wf.integrator.open("opt-tradeoff")
    (wt / "models" / "fast_op.py").write_text(
        "def run_op(x):\n    return x + 5\n", encoding="utf-8"
    )
    _git(wt, "add", "models/fast_op.py")
    _git(wt, "commit", "-s", "-m", "tradeoff candidate")
    tip_sha = _git(wt, "rev-parse", "HEAD")

    ctrl_json = _write_agentx_json(tmp_path / "ctrl.json", x_value=100.0, y_value=100000.0)
    cand_json = _write_agentx_json(tmp_path / "cand.json", x_value=98.59, y_value=105220.0)
    task = PerfTask(
        id="land-tradeoff", kind="verify_and_land", goal="land tradeoff", ref="opt-tradeoff"
    )

    # 1. Default guardrails (net>=1.0%, minor>=-2.5%) -> WIN with tradeoff reason.
    rcpt, needs_ab = wf._build_and_sign_bench_receipt(
        task,
        "opt-tradeoff",
        tip_sha,
        {
            "ok": True,
            "rc": 0,
            "provenance_ok": True,
            "control_output_paths": [str(ctrl_json)],
            "candidate_output_paths": [str(cand_json)],
            "raw_result_paths": [str(cand_json)],
            "logits_check_ok": True,
            "point_id": "c928",
            "regime": "max_tput",
            "gpus": 32,
            "concurrency": 928,
        },
    )
    assert rcpt is not None and needs_ab is False
    assert rcpt.verdict == "WIN"
    assert "Paired A/B 2D Pareto tradeoff gain" in str(rcpt.metrics.get("stat_reason", ""))

    # 2. Hard redline: logits_check_ok=False cannot be bypassed by tradeoff win.
    rcpt_bad_l1, _ = wf._build_and_sign_bench_receipt(
        task,
        "opt-tradeoff",
        tip_sha,
        {
            "ok": True,
            "rc": 0,
            "provenance_ok": True,
            "control_output_paths": [str(ctrl_json)],
            "candidate_output_paths": [str(cand_json)],
            "raw_result_paths": [str(cand_json)],
            "logits_check_ok": False,
            "point_id": "c928",
            "regime": "max_tput",
            "gpus": 32,
            "concurrency": 928,
        },
    )
    assert rcpt_bad_l1 is not None
    assert rcpt_bad_l1.logits_check_ok is False

    # 3. Tighter task.yaml max_tradeoff_regress_pct=1.0 rejects x=-1.41% as NEUTRAL.
    raw_task["gates"]["noise"]["max_tradeoff_regress_pct"] = 1.0
    task_yaml.write_text(yaml.safe_dump(raw_task), encoding="utf-8")
    spec_tight = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)
    wf_tight = PerfOptimizeV2Workflow(
        spec_tight, tmp_path / "ws_tradeoff_tight", backend=FakeDevinBackend(lambda *_: "")
    )
    wf_tight.preflight()
    rcpt_tight, _ = wf_tight._build_and_sign_bench_receipt(
        task,
        "opt-tradeoff",
        tip_sha,
        {
            "ok": True,
            "rc": 0,
            "provenance_ok": True,
            "control_output_paths": [str(ctrl_json)],
            "candidate_output_paths": [str(cand_json)],
            "raw_result_paths": [str(cand_json)],
            "logits_check_ok": True,
            "point_id": "c928",
            "regime": "max_tput",
            "gpus": 32,
            "concurrency": 928,
        },
    )
    assert rcpt_tight is not None
    assert rcpt_tight.verdict == "NEUTRAL"


def test_workflow_partial_arm_and_missing_output_dispatches_executor_incident_with_dedupe(
    tmp_path: Path,
) -> None:
    """AMBIGUOUS_NEED_AB partial-arm / missing-output failures wake Executor once with dedupe."""
    repo = _make_signed_repo(tmp_path)
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=tmp_path / "spool")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    queued_incidents: list[dict[str, Any]] = []

    class _OrchStub:
        is_force_stopped = False

        def queue_executor_incident(self, inc: Mapping[str, Any]) -> bool:
            queued_incidents.append(dict(inc))
            return True

    next_collect: dict[str, Any] = {}

    class _AsyncStub:
        def submit_bench_candidate(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            del args, kwargs
            return {"job_id": "j-stub"}

        def collect_bench_candidate(self, _meta: Any, *, rc: int | None = None) -> dict[str, Any]:
            del rc
            return dict(next_collect)

    wf = PerfOptimizeV2Workflow(
        spec,
        tmp_path / "ws_partial_arm",
        backend=FakeDevinBackend(lambda *_: ""),
        spool_executor=_AsyncStub(),
        ambiguous_incident_cooldown_s=300.0,
    )
    wf.preflight()
    wf.orchestrator = _OrchStub()  # type: ignore[assignment]
    assert wf.integrator is not None
    wt = wf.integrator.open("opt-ab")
    (wt / "models" / "fast_op.py").write_text(
        "def run_op(x):\n    return x + 2\n", encoding="utf-8"
    )
    _git(wt, "add", "models/fast_op.py")
    _git(wt, "commit", "-s", "-m", "candidate")

    task = PerfTask(id="land-ab", kind="verify_and_land", goal="paired ab", ref="opt-ab")

    # 1. ctrl_out=True, cand_out=False, rc=1, recipe_drifted=False, no candidate traceback -> dispatches once!
    next_collect.clear()
    next_collect.update(
        {
            "ok": False,
            "rc": 1,
            "provenance_ok": None,
            "recipe_drifted": False,
            "control_output_paths": [str(tmp_path / "ctrl.json")],
            "candidate_output_paths": [],
            "raw_result_paths": [],
            "site_id": "site-a",
            "job_id": "ab-job-1",
            "detail": "candidate arm exited rc=1 without outputs",
        }
    )
    wf._suspend_async_job(
        task,
        phase="verify_and_land",
        meta={"job_id": "ab-job-1", "site_id": "site-a", "watch_path": "/spool/done/ab-job-1.rc"},
        raw_submit={},
        context={"target_task_id": "opt-ab", "stage": "paired_ab", "paired_ab_with_control": True},
        summary_prefix="ab",
    )
    saved = wf._read_async_job(task.id)
    assert saved is not None
    out1, rcpt1, _ = wf._collect_async_bench_candidate(task, saved, job_rc=1, poll_verified=True)
    assert out1 is not None and out1.decision == "BLOCKED" and rcpt1 is None
    assert len(queued_incidents) == 1
    assert queued_incidents[0]["kind"] == "PARTIAL_ARM_FAILURE"
    assert queued_incidents[0]["blame"] == "AMBIGUOUS_NEED_AB"
    assert queued_incidents[0]["job_id"] == "ab-job-1"
    assert queued_incidents[0]["ctrl_out"] is True
    assert queued_incidents[0]["cand_out"] is False

    # 2. Same job_id or same task within cooldown is deduplicated (storm protection).
    wf._suspend_async_job(
        task,
        phase="verify_and_land",
        meta={"job_id": "ab-job-1", "site_id": "site-a", "watch_path": "/spool/done/ab-job-1.rc"},
        raw_submit={},
        context={"target_task_id": "opt-ab", "stage": "paired_ab", "paired_ab_with_control": True},
        summary_prefix="ab",
    )
    saved_dup = wf._read_async_job(task.id)
    assert saved_dup is not None
    wf._collect_async_bench_candidate(task, saved_dup, job_rc=1, poll_verified=True)
    assert len(queued_incidents) == 1

    # 3. Different task with missing outputs (rc=1, no control, no cand) -> dispatches BENCH_MISSING_OUTPUTS.
    task2 = PerfTask(id="land-miss", kind="verify_and_land", goal="bench miss", ref="opt-ab")
    next_collect.clear()
    next_collect.update(
        {
            "ok": False,
            "rc": 1,
            "provenance_ok": None,
            "recipe_drifted": False,
            "raw_result_paths": [],
            "site_id": "site-a",
            "job_id": "bench-empty-2",
            "detail": "exited rc=1 silently",
        }
    )
    wf._suspend_async_job(
        task2,
        phase="verify_and_land",
        meta={"job_id": "bench-empty-2", "site_id": "site-a"},
        raw_submit={},
        context={"target_task_id": "opt-ab", "stage": "single_arm"},
        summary_prefix="bench",
    )
    saved2 = wf._read_async_job(task2.id)
    assert saved2 is not None
    wf._collect_async_bench_candidate(task2, saved2, job_rc=1, poll_verified=True)
    assert len(queued_incidents) == 2
    assert queued_incidents[1]["kind"] == "BENCH_MISSING_OUTPUTS"

    # 4. Candidate code traceback -> CANDIDATE_FAULT, must NOT dispatch Executor incident!
    task3 = PerfTask(id="land-cand-bug", kind="verify_and_land", goal="cand bug", ref="opt-ab")
    next_collect.clear()
    next_collect.update(
        {
            "ok": False,
            "rc": 1,
            "provenance_ok": None,
            "recipe_drifted": False,
            "control_output_paths": [str(tmp_path / "ctrl.json")],
            "raw_result_paths": [],
            "site_id": "site-a",
            "job_id": "ab-cand-tb-3",
            "stderr_tail": (
                "Traceback (most recent call last):\n"
                '  File "/repo/models/fast_op.py", line 2, in run_op\n'
                "TypeError: bad candidate argument\n"
            ),
        }
    )
    wf._suspend_async_job(
        task3,
        phase="verify_and_land",
        meta={"job_id": "ab-cand-tb-3", "site_id": "site-a"},
        raw_submit={},
        context={"target_task_id": "opt-ab", "stage": "paired_ab", "paired_ab_with_control": True},
        summary_prefix="ab",
    )
    saved3 = wf._read_async_job(task3.id)
    assert saved3 is not None
    out3, _, _ = wf._collect_async_bench_candidate(task3, saved3, job_rc=1, poll_verified=True)
    assert out3 is not None
    assert out3.payload["failure_attribution"]["blame"] == "CANDIDATE_FAULT"
    assert len(queued_incidents) == 2


def test_workflow_gate_h2_routing_unattended_and_supervised(tmp_path: Path) -> None:
    """Verify Gate H2 Challenger routing under autonomy='unattended' (Plan B) and 'supervised' (Plan A)."""
    repo = _make_signed_repo(tmp_path)
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=tmp_path / "spool")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    def _bench_win(*, task_id: str, commit_sha: str, paired_ab: bool = False) -> dict[str, Any]:
        del commit_sha, paired_ab
        out = _write_agentx_json(tmp_path / f"{task_id}_win.json", x_value=125.0, y_value=125000.0)
        return {
            "harness_output_path": str(out),
            "point_id": "c64",
            "regime": "mid",
            "gpus": 8,
            "concurrency": 64,
            "logits_check_ok": True,
        }

    def _run_case(
        *,
        case_name: str,
        autonomy: str,
        challenger_payload: dict[str, Any],
    ) -> tuple[Any, Path, list[str]]:
        ws = tmp_path / f"ws_h2_{case_name}"
        seen_prompts: list[str] = []

        def _agent(meta: dict[str, Any], prompt: str) -> str:
            assert meta["role"] == "challenger"
            seen_prompts.append(prompt)
            dec_path = _extract_decision_path(prompt)
            dec_path.write_text(yaml.safe_dump(challenger_payload), encoding="utf-8")
            return "reviewed"

        wf = PerfOptimizeV2Workflow(
            spec,
            ws,
            backend=FakeDevinBackend(_agent),
            bench_candidate_fn=_bench_win,
            autonomy_override=autonomy,  # type: ignore[arg-type]
        )
        wf.preflight()
        wf.blackboard.upsert_point(
            OperatingPoint(
                id="c64",
                regime="mid",
                deployment="agg",
                topology="tp8",
                gpus=8,
                concurrency=64,
                config_hash="base",
                status="baseline",
                x_value=100.0,
                y_value=100000.0,
            )
        )
        assert wf.integrator is not None
        wt = wf.integrator.open(f"opt-{case_name}")
        (wt / "cpp" / "core.cu").write_text(f"// {case_name}\n", encoding="utf-8")
        _git(wt, "add", "cpp/core.cu")
        _git(wt, "commit", "-s", "-m", f"shared core {case_name}")
        out = wf._run_verify_and_land(
            PerfTask(
                id=f"land-{case_name}",
                kind="verify_and_land",
                goal=f"land {case_name}",
                ref=f"opt-{case_name}",
            )
        )
        return out, ws, seen_prompts

    # 1. unattended + REVISE -> passthrough REVISE, no pending ticket.
    out_u_rev, ws_u_rev, prompts_u_rev = _run_case(
        case_name="u_revise",
        autonomy="unattended",
        challenger_payload={
            "decision": "REVISE",
            "summary": "Add unit test for guarded shared-core path.",
            "objections": ["Missing unit test covering fallback branch"],
        },
    )
    assert out_u_rev.decision == "REVISE"
    assert not (ws_u_rev / "approvals" / "pending").exists()
    assert "- Autonomy mode: `unattended`" in prompts_u_rev[0]

    # 2. unattended + ESCALATE_HUMAN -> auto-downgraded to REVISE with guidance, NO pending ticket.
    out_u_esc, ws_u_esc, _ = _run_case(
        case_name="u_escalate",
        autonomy="unattended",
        challenger_payload={
            "decision": "ESCALATE_HUMAN",
            "summary": "Broad shared-core touch needs narrower blast radius.",
            "gate": "Gate H2",
        },
    )
    assert out_u_esc.decision == "REVISE"
    assert out_u_esc.payload.get("downgraded_from") == "ESCALATE_HUMAN"
    assert "opt-in/guarded" in out_u_esc.summary
    assert "opt-in/guarded" in out_u_esc.note
    assert not (ws_u_esc / "approvals" / "pending").exists()

    # 3. unattended + REJECT -> GATE_REJECTED, NO pending ticket.
    out_u_rej, ws_u_rej, _ = _run_case(
        case_name="u_reject",
        autonomy="unattended",
        challenger_payload={
            "decision": "REJECT",
            "summary": "Breaks public API for all models.",
            "objections": ["Removed public constructor argument"],
        },
    )
    assert out_u_rej.decision == "GATE_REJECTED"
    assert not (ws_u_rej / "approvals" / "pending").exists()

    # 4. supervised + ESCALATE_HUMAN -> WAITING_APPROVAL + pending ticket written.
    out_s_esc, ws_s_esc, prompts_s_esc = _run_case(
        case_name="s_escalate",
        autonomy="supervised",
        challenger_payload={
            "decision": "ESCALATE_HUMAN",
            "summary": "Clean shared core change awaiting maintainer approval.",
            "gate": "Gate H2",
        },
    )
    assert out_s_esc.decision == "WAITING_APPROVAL"
    pending_files = list((ws_s_esc / "approvals" / "pending").glob("*.json"))
    assert len(pending_files) == 1
    assert "- Autonomy mode: `supervised`" in prompts_s_esc[0]

    # 5. supervised + REJECT -> GATE_REJECTED, NO pending ticket written.
    out_s_rej, ws_s_rej, _ = _run_case(
        case_name="s_reject",
        autonomy="supervised",
        challenger_payload={
            "decision": "REJECT",
            "summary": "Unacceptable gate weakening.",
            "objections": ["Weakens logits tolerance"],
        },
    )
    assert out_s_rej.decision == "GATE_REJECTED"
    assert not (ws_s_rej / "approvals" / "pending").exists()

    # 6. supervised + REVISE -> REVISE, NO pending ticket written.
    out_s_rev, ws_s_rev, _ = _run_case(
        case_name="s_revise",
        autonomy="supervised",
        challenger_payload={
            "decision": "REVISE",
            "summary": "Please narrow scope to opt-in flag.",
            "objections": ["Guard behavior behind opt-in flag"],
        },
    )
    assert out_s_rev.decision == "REVISE"
    assert not (ws_s_rev / "approvals" / "pending").exists()


def test_adapter_sha1_compat_across_preflight_and_historical_receipts(tmp_path: Path) -> None:
    """Upgrading runner scripts with compatible_adapter_sha1s preserves run_manifest & historical receipts."""
    from agent_flow.workflows.perf_optimize_v2.execution.runner_bootstrap import (
        bootstrap_runner_manifest,
    )

    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_compat"
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=tmp_path / "spool")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    wf1 = PerfOptimizeV2Workflow(spec, ws, enable_challenger=False)
    pf1 = wf1.preflight()
    old_adapter_sha1 = pf1.runner_manifest.adapter_sha1

    # Sign a historical BenchReceipt and MilestoneReceipt under the original adapter_sha1.
    tip_sha = _git(repo, "rev-parse", "HEAD")
    hist_bench = sign_receipt(
        BenchReceipt(
            receipt_id="hist-1",
            commit_sha=tip_sha,
            scenario_sha1=spec.scenario.scenario_sha1,
            adapter_sha1=old_adapter_sha1,
            tier="tier2_authoritative",
            evidence_kind="bench",
            verdict="WIN",
            gpu_used=True,
            provenance_ok=True,
            hygiene_ok=True,
            metrics={"x_value": 100.0, "y_value": 5000.0},
        ),
        hmac_key=wf1._receipt_hmac_key,
    )
    write_receipt_json(ws / "receipts" / "hist-1.json", hist_bench)

    # Perform an A/A-equivalent upgrade of run_accuracy.sh and freeze v2 with old_adapter_sha1 compatible.
    acc_script = ws / "runner" / "run_accuracy.sh"
    acc_script.write_text(
        acc_script.read_text(encoding="utf-8") + "\n# upgraded accuracy adapter v2\n",
        encoding="utf-8",
    )
    new_manifest = bootstrap_runner_manifest(
        ws / "runner",
        manifest_path=ws / "runner_manifest.json",
        adapter_version=2,
        compatible_adapter_sha1s=(old_adapter_sha1,),
        notes="A/A-equivalent L1/L2 upgrade",
    )
    assert new_manifest.adapter_sha1 != old_adapter_sha1
    assert new_manifest.accepts_adapter_sha1(old_adapter_sha1)

    wf2 = PerfOptimizeV2Workflow(spec, ws, enable_challenger=False)
    pf2 = wf2.preflight()
    assert pf2.runner_manifest.adapter_sha1 == new_manifest.adapter_sha1
    loaded_hist = wf2._existing_valid_bench_receipt("hist-1", repo, tip_sha)
    assert loaded_hist is not None
    assert loaded_hist.adapter_sha1 == old_adapter_sha1


def test_l1_fail_fast_rejects_candidate_before_benchmark(tmp_path: Path) -> None:
    """Cut 1: failing pre-benchmark L1 logits_check.json triggers GATE_REJECTED without env BLOCKED."""
    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_l1_ff"
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=tmp_path / "spool")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    l1_dir = ws / "tasks" / "opt-bad-l1" / "bench" / "l1"
    l1_dir.mkdir(parents=True)
    l1_json = l1_dir / "l1_logits_check.json"
    l1_json.write_text(
        json.dumps(
            {
                "passed": False,
                "reason": "L1 passkey failed (cold_passed=False at 32k)",
                "mean_kl": 0.01,
                "top1_match_rate": 0.99,
            }
        ),
        encoding="utf-8",
    )

    class _FakeFailFastSpool:
        def submit_bench_candidate(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"job_id": "bench-l1-ff-1", "out_dir": str(l1_dir.parent)}

        def collect_bench_candidate(
            self, meta: Mapping[str, Any], *, rc: int | None = None
        ) -> dict[str, Any]:
            return {
                "ok": False,
                "rc": 1,
                "provenance_ok": True,
                "raw_result_paths": [],
                "logits_result_path": str(l1_json),
                "artifacts": {"l1/l1_logits_check.json": str(l1_json)},
                "detail": "L1 fail-fast abort",
            }

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        spool_executor=_FakeFailFastSpool(),
        enable_challenger=False,
    )
    wf.preflight()
    task = PerfTask(id="opt-bad-l1", kind="optimize", goal="Test L1 fail fast")
    async_rec = {
        "job_id": "bench-l1-ff-1",
        "phase": "bench_candidate",
        "meta": {"job_id": "bench-l1-ff-1", "out_dir": str(l1_dir.parent)},
        "context": {"stage": "single_arm", "target_task_id": "opt-bad-l1"},
    }
    outcome, receipt, _ = wf._collect_async_bench_candidate(task, async_rec, job_rc=1)
    assert outcome is not None
    assert outcome.decision == "GATE_REJECTED"
    assert outcome.payload.get("l1_fail_fast") is True
    assert "L1 passkey failed" in outcome.summary
    assert receipt is None


def test_milestone_reconcile_passthrough_fail_closed_coverage_floor_and_challenger(
    tmp_path: Path,
) -> None:
    """Cuts 2, 3 & 4: milestone_reconcile forwards Disagg config, enforces fail-closed & coverage floor."""
    from agent_flow.workflows.perf_optimize_v2.gates.ledger_roi import LedgerItem
    from agent_flow.workflows.perf_optimize_v2.gates.receipt import (
        MilestoneReceipt,
        read_receipt_json,
    )

    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_ms_cuts"
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=tmp_path / "spool")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    captured_submits: list[dict[str, Any]] = []
    challenger_prompts: list[str] = []

    class _FakeMilestoneSpool:
        def submit_milestone_reconcile(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            captured_submits.append(dict(kwargs))
            return {
                "job_id": f"ms-{len(captured_submits)}",
                "out_dir": str(kwargs["out_dir"]),
                "deployment": kwargs.get("deployment", ""),
                "gpus": kwargs.get("gpus"),
                "topology": kwargs.get("topology", ""),
            }

        def collect_milestone_reconcile(
            self, meta: Mapping[str, Any], *, rc: int | None = None
        ) -> dict[str, Any]:
            out_dir = Path(meta["out_dir"])
            return {
                "ok": (rc == 0),
                "rc": 0 if rc is None else rc,
                "provenance_ok": True,
                "artifacts": {
                    "l2/l2_extra_suites_summary.json": str(
                        out_dir / "l2" / "l2_extra_suites_summary.json"
                    ),
                    "l2/runtime_coverage.json": str(out_dir / "l2" / "runtime_coverage.json"),
                },
                "l2_extra_summary_path": str(out_dir / "l2" / "l2_extra_suites_summary.json"),
                "runtime_coverage_path": str(out_dir / "l2" / "runtime_coverage.json"),
                "accuracy_scores": {"gsm8k": 0.92},
                "deployment": meta.get("deployment", ""),
                "gpus": meta.get("gpus"),
                "topology": meta.get("topology", ""),
            }

    def _challenger_agent(meta: Any, prompt: str) -> str:
        challenger_prompts.append(prompt)
        dec_path = _extract_decision_path(prompt)
        dec_path.write_text(
            yaml.safe_dump({"decision": "OK", "summary": "L2 coverage verified."}),
            encoding="utf-8",
        )
        return "reviewed"

    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        spool_executor=_FakeMilestoneSpool(),
        backend=FakeDevinBackend(_challenger_agent),
        enable_challenger=True,
    )
    wf.preflight()
    head_sha = _git(repo, "rev-parse", "HEAD")

    # Seed provisional ledger item (touches_shared_core) + active Disagg frontier -> requires Agg + Disagg.
    ledger = AttributionLedger(
        items=[
            LedgerItem(
                item_id="opt-shared-1",
                commit_sha=head_sha,
                title="Shared KVCM2 patch",
                tier="tier2_authoritative",
                land_status="provisional",
                e2e_reconcile_owed=True,
                touches_shared_core=True,
            )
        ]
    )
    wf.blackboard.save_ledger(ledger.to_dict())
    wf.blackboard.update_frontier(
        lambda fr: fr.points.extend(
            [
                OperatingPoint(
                    id="agg_tp8",
                    regime="ull_low_conc",
                    deployment="agg",
                    topology="agg_tp8",
                    gpus=8,
                    concurrency=4,
                    config_hash="cfg_agg",
                    commit_sha=head_sha,
                    x_value=500.0,
                    y_value=4500.0,
                    status="provisional",
                ),
                OperatingPoint(
                    id="disagg_1p1d",
                    regime="mid_disagg_knee",
                    deployment="disagg",
                    topology="disagg_1p1d_dep4_dep4_kvdisk",
                    gpus=8,
                    concurrency=128,
                    config_hash="cfg_disagg",
                    commit_sha=head_sha,
                    x_value=150.0,
                    y_value=80000.0,
                    status="provisional",
                ),
            ]
        )
    )

    # 1. Submit Disagg milestone_reconcile and verify first-class config passthrough (Cut 2).
    disagg_spec = {
        "ctx_instances": 1,
        "gen_instances": 1,
        "ctx_config": {"tensor_parallel_size": 4},
        "gen_config": {"tensor_parallel_size": 4},
    }
    task_disagg = PerfTask(
        id="ms-disagg-1",
        kind="milestone_reconcile",
        goal="Reconcile Disagg DEP4->DEP4 + Disk",
        deployment="disagg",
        disagg_spec=disagg_spec,
        gpus=8,
        point_id="disagg_1p1d",
        topology="disagg_1p1d_dep4_dep4_kvdisk",
        regime="mid_disagg_knee",
    )
    sub_out = wf._run_milestone_reconcile(task_disagg)
    assert sub_out.decision == "WAITING_JOB"
    assert len(captured_submits) == 1
    assert captured_submits[0]["deployment"] == "disagg"
    assert captured_submits[0]["disagg_spec"] == disagg_spec
    assert captured_submits[0]["gpus"] == 8
    assert captured_submits[0]["topology"] == "disagg_1p1d_dep4_dep4_kvdisk"
    assert captured_submits[0]["point_id"] == "disagg_1p1d"
    assert captured_submits[0]["regime"] == "mid_disagg_knee"

    # 2. Fail-closed check: legacy l2_extra_suites_skipped.json causes reconciliation failure (Cut 3).
    l2_dir = ws / "milestones" / "ms-disagg-1" / "l2"
    l2_dir.mkdir(parents=True)
    (l2_dir / "l2_extra_suites_skipped.json").write_text('{"skipped_extra_suites": ["passkey"]}')
    (l2_dir / "l2_extra_suites_summary.json").write_text(
        json.dumps({"passed": True, "suites_executed": ["natural_al"], "suites_failed": []})
    )
    (l2_dir / "runtime_coverage.json").write_text(
        json.dumps(
            {
                "deployment": "disagg",
                "modeling_v2_class": "DeepSeekV3ForCausalLM",
                "disagg_kv_transfer_observed": True,
                "disk_tier_io_observed": True,
            }
        )
    )
    out_skipped = wf._run_milestone_reconcile(task_disagg, resume_context={"rc": 0})
    assert out_skipped.decision == "BLOCKED"
    assert out_skipped.blocked_reason == "reconcile_failed"
    ms_rcpt_skipped = read_receipt_json(ws / "milestones" / "ms-disagg-1.json")
    assert isinstance(ms_rcpt_skipped, MilestoneReceipt)
    assert ms_rcpt_skipped.accuracy_passed is False
    assert ms_rcpt_skipped.coverage_verdict == "FAIL"

    # 3. Clean Disagg leg passes Challenger & records leg, but keeps frontier provisional until Agg leg passes!
    (ws / "milestones" / "ms-disagg-1.json").unlink()
    (l2_dir / "l2_extra_suites_skipped.json").unlink()
    task_disagg2 = PerfTask(
        id="ms-disagg-2",
        kind="milestone_reconcile",
        goal="Clean Disagg leg",
        deployment="disagg",
        disagg_spec=disagg_spec,
        gpus=8,
        topology="disagg_1p1d_dep4_dep4",
    )
    assert wf._run_milestone_reconcile(task_disagg2).decision == "WAITING_JOB"
    l2_dir2 = ws / "milestones" / "ms-disagg-2" / "l2"
    l2_dir2.mkdir(parents=True)
    (l2_dir2 / "l2_extra_suites_summary.json").write_text(
        json.dumps(
            {"passed": True, "suites_executed": ["natural_al", "passkey"], "suites_failed": []}
        )
    )
    (l2_dir2 / "runtime_coverage.json").write_text(
        json.dumps(
            {
                "deployment": "disagg",
                "modeling_v2_class": "DeepSeekV3ForCausalLM",
                "disagg_kv_transfer_observed": True,
            }
        )
    )
    out_leg1 = wf._run_milestone_reconcile(task_disagg2, resume_context={"rc": 0})
    assert out_leg1.decision == "DONE"
    assert challenger_prompts and "runtime_coverage" in challenger_prompts[-1]
    assert "coverage_floor" in challenger_prompts[-1]
    # Still waiting for Agg leg -> ledger owed=1 and frontier points still provisional!
    assert len(AttributionLedger.load_or_empty(wf.blackboard.ledger_path).owed_items()) == 1
    assert all(pt.status == "provisional" for pt in wf.blackboard.load_frontier().points)

    # 4. Now Agg leg passes -> coarse floor (Agg + Disagg) satisfied -> promotes ledger & frontier!
    task_agg = PerfTask(
        id="ms-agg-1",
        kind="milestone_reconcile",
        goal="Clean Agg leg",
        deployment="agg",
        gpus=8,
        topology="agg_tp8",
    )
    assert wf._run_milestone_reconcile(task_agg).decision == "WAITING_JOB"
    l2_dir3 = ws / "milestones" / "ms-agg-1" / "l2"
    l2_dir3.mkdir(parents=True)
    (l2_dir3 / "l2_extra_suites_summary.json").write_text(
        json.dumps(
            {"passed": True, "suites_executed": ["natural_al", "passkey"], "suites_failed": []}
        )
    )
    (l2_dir3 / "runtime_coverage.json").write_text(
        json.dumps({"deployment": "agg", "modeling_v2_class": "DeepSeekV3ForCausalLM"})
    )
    out_leg2 = wf._run_milestone_reconcile(task_agg, resume_context={"rc": 0})
    assert out_leg2.decision == "DONE"
    assert len(AttributionLedger.load_or_empty(wf.blackboard.ledger_path).owed_items()) == 0
    assert all(pt.status == "verified" for pt in wf.blackboard.load_frontier().points)


def test_apply_executor_ops_rebound_jobs_never_retains_stale_token(tmp_path: Path) -> None:
    """_apply_executor_ops_actions must recover new token or clear old token across async_job/executor_job/rebind_fn."""
    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_rebind_tok"
    ws.mkdir()
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=tmp_path / "spool_a")
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    spool_a = tmp_path / "spool_a"
    spool_b = tmp_path / "spool_b"
    for sp in (spool_a, spool_b):
        for sub in ("pending", "running", "done"):
            (sp / sub).mkdir(parents=True, exist_ok=True)

    ops = OpsMemoryStore(ws / "ops_memory")
    agent_exec = AgentDrivenExecutor(
        workspace=ws,
        ops_memory=ops,
        dispatch_fn=lambda req: ExecutorJobHandle(
            job_id="old-j1",
            watch_path=str(spool_a / "done" / "old-j1.rc"),
            token="old_tok_1111",
        ),
    )
    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        spool_executor=agent_exec,
        backend=FakeDevinBackend(lambda *a, **k: ""),
    )

    # Case A: dispatch_run_request already wrote the new token into executor_job.json,
    # while OPS_ACTION_APPLIED.rebound_jobs omitted `token`.
    ej_a = ws / "tasks" / "opt-a" / "dev_jobs" / "out" / "executor_job.json"
    ej_a.parent.mkdir(parents=True, exist_ok=True)
    old_watch_a = spool_a / "done" / "old-a-1.rc"
    new_watch_a = spool_b / "done" / "new-a-2.rc"
    wf._write_async_job(
        "opt-a",
        phase="dev_job",
        job_id="old-a-1",
        spool=str(spool_a),
        meta={
            "job_id": "old-a-1",
            "watch_path": str(old_watch_a),
            "spool": str(spool_a),
            "site_id": "site-a",
            "token": "old_tok_a",
            "executor_job_path": str(ej_a),
        },
    )
    agent_exec.rebind_job(
        "old-a-1",
        {
            "job_id": "old-a-1",
            "watch_path": str(old_watch_a),
            "spool": str(spool_a),
            "site_id": "site-a",
            "token": "old_tok_a",
            "executor_job_path": str(ej_a),
        },
    )
    # Failover wrote new job_id + fresh token into executor_job.json before OPS_ACTION_APPLIED.
    ExecutorJobHandle(
        job_id="new-a-2",
        watch_path=str(new_watch_a),
        site_id="site-b",
        spool=str(spool_b),
        token="fresh_tok_a2",
    ).write_json(ej_a)

    # Case B: no executor_job.json match and no spool sidecar -> must clear stale token to "".
    ej_b = ws / "tasks" / "opt-b" / "dev_jobs" / "out" / "executor_job.json"
    ej_b.parent.mkdir(parents=True, exist_ok=True)
    old_watch_b = spool_a / "done" / "old-b-1.rc"
    new_watch_b = spool_b / "done" / "new-b-2.rc"
    wf._write_async_job(
        "opt-b",
        phase="dev_job",
        job_id="old-b-1",
        spool=str(spool_a),
        meta={
            "job_id": "old-b-1",
            "watch_path": str(old_watch_b),
            "spool": str(spool_a),
            "site_id": "site-a",
            "token": "old_tok_b",
            "executor_job_path": str(ej_b),
        },
    )
    agent_exec.rebind_job(
        "old-b-1",
        {
            "job_id": "old-b-1",
            "watch_path": str(old_watch_b),
            "spool": str(spool_a),
            "site_id": "site-a",
            "token": "old_tok_b",
            "executor_job_path": str(ej_b),
        },
    )

    counts = wf._apply_executor_ops_actions(
        {
            "rebound_jobs": {
                "opt-a": {
                    "job_id": "new-a-2",
                    "watch_path": str(new_watch_a),
                    "site_id": "site-b",
                    "spool": str(spool_b),
                },
                "opt-b": {
                    "job_id": "new-b-2",
                    "watch_path": str(new_watch_b),
                    "site_id": "site-b",
                    "spool": str(spool_b),
                },
            }
        },
        fallback_site="site-a",
    )
    assert counts["rebound_jobs"] == 2

    # Case A recovered fresh_tok_a2 everywhere and accepts matching done receipt.
    aj_a = wf._read_async_job("opt-a")
    assert aj_a is not None and aj_a["meta"]["token"] == "fresh_tok_a2"
    assert json.loads(ej_a.read_text(encoding="utf-8"))["token"] == "fresh_tok_a2"
    new_watch_a.write_text("1\n", encoding="utf-8")
    (spool_b / "done" / "new-a-2.json").write_text(
        json.dumps({"name": "new-a-2", "rc": 1, "token": "fresh_tok_a2"}),
        encoding="utf-8",
    )
    poll_a = agent_exec.poll_job(
        PerfTask(id="opt-a", kind="optimize", goal="a", waiting_job_id="new-a-2"),
        "new-a-2",
        str(spool_b),
    )
    assert (poll_a.done, poll_a.rc) == (True, 1)

    # Case B cleared stale token to "" everywhere and does NOT deadlock on stale_token.
    aj_b = wf._read_async_job("opt-b")
    assert aj_b is not None and aj_b["meta"]["token"] == ""
    assert json.loads(ej_b.read_text(encoding="utf-8"))["token"] == ""
    new_watch_b.write_text("0\n", encoding="utf-8")
    (spool_b / "done" / "new-b-2.json").write_text(
        json.dumps({"name": "new-b-2", "rc": 0, "token": "unrelated_new_tok_b2"}),
        encoding="utf-8",
    )
    poll_b = agent_exec.poll_job(
        PerfTask(id="opt-b", kind="optimize", goal="b", waiting_job_id="new-b-2"),
        "new-b-2",
        str(spool_b),
    )
    assert (poll_b.done, poll_b.rc) == (True, 0)

    # Case C: same-job metadata update (job_id & watch_path unchanged) omitting token preserves existing token.
    counts_same = wf._apply_executor_ops_actions(
        {
            "rebound_jobs": {
                "opt-a": {
                    "job_id": "new-a-2",
                    "watch_path": str(new_watch_a),
                    "site_id": "site-b",
                    "spool": str(spool_b),
                    "slurm_job_id": "999001",
                }
            }
        },
        fallback_site="site-a",
    )
    assert counts_same["rebound_jobs"] == 1
    aj_a_after = wf._read_async_job("opt-a")
    assert aj_a_after is not None and aj_a_after["meta"]["token"] == "fresh_tok_a2"
    assert agent_exec._jobs["new-a-2"]["token"] == "fresh_tok_a2"
