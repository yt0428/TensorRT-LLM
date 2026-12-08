# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end pure-CPU Fake tests for ``PerfOptimizeV2Workflow`` and live ``cli.py`` wiring."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import pytest
import yaml

from agent_flow.backends.base import BackendClient, ResultEvent
from agent_flow.backends.devin import DevinBackend
from agent_flow.types import AgentTextEvent, SessionInitEvent
from agent_flow.workflows.perf_optimize_v2.cli import run_cli
from agent_flow.workflows.perf_optimize_v2.gates.ledger_roi import AttributionLedger
from agent_flow.workflows.perf_optimize_v2.gates.receipt import (
    BenchReceipt,
    MilestoneReceipt,
    sign_receipt,
    write_receipt_json,
)
from agent_flow.workflows.perf_optimize_v2.run.blackboard import BlackboardStore
from agent_flow.workflows.perf_optimize_v2.run.graph import PerfTask
from agent_flow.workflows.perf_optimize_v2.run.orchestrator import JobPollResult
from agent_flow.workflows.perf_optimize_v2.run.workflow import (
    HOST_FACTS_FILENAME,
    MANIFEST_FILENAME,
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
    _git(repo, "add", "-A")
    _git(repo, "commit", "-s", "-m", "initial baseline commit")
    return repo


def _write_site_and_task(
    tmp_path: Path,
    repo: Path,
    *,
    spool_dir: Path,
) -> tuple[Path, Path]:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir(exist_ok=True)
    (ckpt / "config.json").write_text(
        json.dumps({"model_type": "mistral", "architectures": ["MistralForCausalLM"]}),
        encoding="utf-8",
    )
    preset = tmp_path / "agentx_preset.yaml"
    preset.write_text("profile: agentx_v2\nduration_s: 3600\n", encoding="utf-8")

    site_yaml = tmp_path / "site.yaml"
    site_yaml.write_text(
        yaml.safe_dump(
            {
                "trtllm_repo_path": str(repo),
                "device": {"arch": "sm_107", "gpu_name": "VR200", "gpus_per_node": 8},
                "environment": {
                    "kind": "session_spool",
                    "python": sys.executable,
                    "autotuner_cache_dir": str(tmp_path / "autotuner"),
                    "sessions": [
                        {"name": "bench-pool", "spool": str(spool_dir), "pool": "bench"},
                        {"name": "dev-pool", "spool": str(tmp_path / "spool_dev"), "pool": "dev"},
                    ],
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
                "budget": {"low_roi_action": "notify"},
            }
        ),
        encoding="utf-8",
    )
    return site_yaml, task_yaml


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
        # Mirror Probe 1: Devin ACP currently degrades session/fork to a fresh session.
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
                else "unknown"
            ),
        }
        self.records.append(meta)
        yield _ScriptedDevinClient(
            session_id=sid,
            fork_degraded=fork_degraded,
            callback=lambda prompt: self._handler(meta, prompt),
        )


def test_workflow_e2e_fake_devin_full_loop_and_report(tmp_path: Path) -> None:
    """Drive full loop: preflight -> planner -> optimizer -> gate -> L2 reconcile -> deliver."""
    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws"
    spool = tmp_path / "spool_bench"
    spool.mkdir()
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=spool)
    spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)

    state: dict[str, Any] = {
        "planner_turns": 0,
        "optimizer_turns": 0,
        "poll_ticks": 0,
        "resumed_prompt": "",
        "adapter_sha1": "",
        "scenario_sha1": spec.scenario.scenario_sha1,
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
                                    "id": "opt-1",
                                    "kind": "optimize",
                                    "goal": "Double run_op throughput with behavioral unit test",
                                    "tags": ["host", "config"],
                                    "notify_planner": "auto",
                                    "resources": {"gpus": 1, "pool": "dev", "est_minutes": 15},
                                },
                                {
                                    "id": "land-opt-1",
                                    "kind": "verify_and_land",
                                    "goal": "Gate-verify and integrate opt-1",
                                    "depends_on": ["opt-1"],
                                    "ref": "opt-1",
                                    "notify_planner": "on_done",
                                    "resources": {"gpus": 0, "pool": "dev", "est_minutes": 5},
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
                            "summary": "Scheduled opt-1 and verify_and_land.",
                            "graph_path": str(graph_path),
                        }
                    ),
                    encoding="utf-8",
                )
                return "Scheduled opt-1."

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
                # Veto arrived -> schedule milestone_reconcile!
                assert "e2e_reconcile_owed=1 > 0" in prompt
                graph_path = _extract_proposed_graph_path(prompt)
                graph_path.write_text(
                    yaml.safe_dump(
                        {
                            "tasks": [
                                {
                                    "id": "opt-1",
                                    "kind": "optimize",
                                    "goal": "Double run_op throughput with behavioral unit test",
                                    "tags": ["host", "config"],
                                    "status": "done",
                                    "notify_planner": "on_done",
                                    "resources": {"gpus": 1, "pool": "dev", "est_minutes": 15},
                                },
                                {
                                    "id": "land-opt-1",
                                    "kind": "verify_and_land",
                                    "goal": "Gate-verify and integrate opt-1",
                                    "depends_on": ["opt-1"],
                                    "ref": "opt-1",
                                    "status": "done",
                                    "notify_planner": "on_done",
                                    "resources": {"gpus": 0, "pool": "dev", "est_minutes": 5},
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

            # Turn 4: provisional debt cleared -> DONE succeeds.
            assert "`e2e_reconcile_owed`**: `0`" in prompt
            dec_path.write_text(
                yaml.safe_dump({"decision": "DONE", "summary": "All targets verified at L2."}),
                encoding="utf-8",
            )
            return "Campaign complete."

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
                            "summary": "Submitted async Tier-1 microbench job.",
                            "job_id": "job-gpu-1",
                            "spool": str(spool),
                            "resume_hint": "Sign BenchReceipt after job-gpu-1 finishes",
                        }
                    ),
                    encoding="utf-8",
                )
                return "Suspended on job-gpu-1."

            # Resumed turn 2 after WAITING_JOB completed!
            state["resumed_prompt"] = prompt
            assert meta["fork_degraded"] is True  # Devin degraded fork_from gracefully!
            assert "job-gpu-1" in prompt
            assert "Sign BenchReceipt after job-gpu-1 finishes" in prompt
            tip_sha = _git(worktree, "rev-parse", "HEAD")
            receipt = sign_receipt(
                BenchReceipt(
                    receipt_id="rcpt-opt-1",
                    tier="tier1_fast",
                    commit_sha=tip_sha,
                    scenario_sha1=state["scenario_sha1"],
                    adapter_sha1=state["adapter_sha1"],
                    hygiene_ok=True,
                    gpu_used=True,
                    provenance_ok=True,
                    evidence_kind="microbench",
                    verdict="PASS",
                    logits_check_ok=True,
                    metrics={
                        "point_id": "c360",
                        "regime": "max_tput",
                        "deployment": "disagg",
                        "topology": "2p1d_dep4",
                        "gpus": 12,
                        "concurrency": 360,
                        "x_value": 128.5,
                        "y_value": 115000.0,
                        "claimed_gain_pct": 12.5,
                    },
                )
            )
            rcpt_path = ws / "receipts" / "opt-1.json"
            write_receipt_json(rcpt_path, receipt)
            dec_path.write_text(
                yaml.safe_dump(
                    {
                        "decision": "CANDIDATE_READY",
                        "summary": "Tier-1 microbench passed (+12.5%), ready to integrate.",
                        "commit_sha": tip_sha,
                        "overlay_path": "candidate_overlay.yaml",
                        "bench_receipt_path": str(rcpt_path),
                    }
                ),
                encoding="utf-8",
            )
            return "Candidate ready."

        raise AssertionError(f"unexpected role: {role}")

    class _FakeSpoolExecutor:
        """Simulates Track [M] spool_adapter hook writing signed L2 MilestoneReceipt."""

        def free_gpus(self) -> int:
            return 8

        def resource_snapshot(self) -> dict[str, Any]:
            return {"bench_free_gpus": 8, "dev_free_gpus": 8, "lease_remaining_s": 7200}

        def run_milestone_reconcile(
            self, task: PerfTask, wf: PerfOptimizeV2Workflow
        ) -> dict[str, Any]:
            head = _git(repo, "rev-parse", "HEAD")
            assert wf.preflight_result is not None
            ms = sign_receipt(
                MilestoneReceipt(
                    milestone_id=task.id,
                    commit_sha=head,
                    scenario_sha1=wf.task_spec.scenario.scenario_sha1,
                    adapter_sha1=wf.preflight_result.runner_manifest.adapter_sha1,
                    hygiene_ok=True,
                    provenance_ok=True,
                    bench_passed=True,
                    accuracy_passed=True,
                    reconciled_commits=(head,),
                )
            )
            ms_path = wf.workspace / "milestones" / f"{task.id}.json"
            write_receipt_json(ms_path, ms)
            # Delegate back to workflow's real built-in MilestoneReceipt verification & reconcile!
            saved_spool = wf.spool_executor
            wf.spool_executor = None
            try:
                out = wf._run_milestone_reconcile(task)
            finally:
                wf.spool_executor = saved_spool
            return {"decision": out.decision, "summary": out.summary}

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
    )

    preflight = wf.preflight()
    state["adapter_sha1"] = preflight.runner_manifest.adapter_sha1
    assert (ws / MANIFEST_FILENAME).is_file()
    assert (ws / HOST_FACTS_FILENAME).is_file()
    assert "MistralForCausalLM" in (ws / HOST_FACTS_FILENAME).read_text(encoding="utf-8")

    result = wf.run()
    assert result.verdict == "done"
    assert result.e2e_reconcile_owed == 0
    assert result.report_path == ws / REPORT_FILENAME
    assert result.report_path.is_file()

    # Check integrated repo commit and code.
    assert "return x * 2" in (repo / "models" / "fast_op.py").read_text(encoding="utf-8")

    # Check blackboard frontier & attribution ledger reconciled to verified.
    bb = BlackboardStore(ws)
    frontier = bb.load_frontier()
    assert frontier.pareto_front_ids == ["c360"]
    assert frontier.by_id()["c360"].status == "verified"

    ledger = AttributionLedger.load_yaml(bb.ledger_path)
    assert len(ledger.items) == 1
    assert ledger.items[0].item_id == "opt-1"
    assert ledger.items[0].land_status == "verified"
    assert ledger.items[0].e2e_reconcile_owed is False
    assert ledger.items[0].reconciled_by_milestone == "ms-l2"

    # Check Layer-1 turn archive & index.yaml registration.
    index = bb.load_index()
    assert "opt-1" in index["tasks"]
    opt_turns_dir = Path(index["tasks"]["opt-1"]["turns_dir"])
    assert (opt_turns_dir / "001-optimizer" / "outcome.json").is_file()
    assert (opt_turns_dir / "002-optimizer" / "outcome.json").is_file()

    # Check optimization_report.md content.
    report = result.report_path.read_text(encoding="utf-8")
    assert "Campaign Verdict**: `done`" in report
    assert "c360" in report
    assert "opt-1" in report
    assert "ms-l2" in report
    assert state["planner_turns"] == 4
    assert state["optimizer_turns"] == 2


def test_workflow_gate_rejects_d27_fake_test_and_triggers_postmortem_and_challenger(
    tmp_path: Path,
) -> None:
    """Verify pre-integrate gate blocks D27 fake tests and analyst postmortem receives 4-pillar bundle."""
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
            # D27 fake source-text test -> MUST be blocked by 30s static hygiene gate!
            (worktree / "tests" / "test_d27.py").write_text(
                "from pathlib import Path\n\ndef test_d27():\n"
                "    assert 'run_op' in Path('models/fast_op.py').read_text()\n",
                encoding="utf-8",
            )
            (worktree / "candidate_overlay.yaml").write_text(
                yaml.safe_dump({"env": {"TRTLLM_BAD_OPT": "1"}}),
                encoding="utf-8",
            )
            _git(worktree, "add", "-A")
            _git(worktree, "commit", "-s", "-m", "add d27 fake test")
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
                        "summary": "D27 test failed static hygiene and hypothesis yields no gain.",
                        "hypothesis_id": "hyp-spec-rewrite",
                        "evidence": {"hygiene": "d27_source_text_test"},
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
    )
    res = wf.run()
    assert res.verdict == "done"
    # Repo HEAD must remain completely untouched because hygiene gate rejected opt-bad!
    assert _git(repo, "rev-parse", "HEAD") == initial_head
    # Analyst postmortem received all 4 mandatory Context Bundle pillars.
    pm_prompt = seen["postmortem_prompt"]
    assert "## Why (Original Hypothesis & Motivation)" in pm_prompt
    assert "## What (Diff & `candidate_overlay.yaml`)" in pm_prompt
    assert "TRTLLM_BAD_OPT" in pm_prompt
    assert "## Evidence (Raw Data, Traces & Receipts)" in pm_prompt
    assert "## Optimizer Turn Archive (Deep-Read Pointer)" in pm_prompt
    assert str((ws / "tasks" / "opt-bad" / "turns").resolve()) in pm_prompt
    # Falsified hypothesis logged on blackboard.
    falsified = BlackboardStore(ws).load_falsified()
    assert any(e.get("hypothesis_id") == "hyp-spec-rewrite" for e in falsified)

    # Stateless fresh-eyes challenger review executes with fork_from=None.
    ch_out = wf.run_challenger_review("opt-bad", reason="pre-milestone audit")
    assert ch_out.decision == "OK"
    assert seen["challenger_fork"] is None


def test_cli_live_mode_wires_workflow_and_preserves_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws_cli"
    site_yaml, task_yaml = _write_site_and_task(tmp_path, repo, spool_dir=tmp_path / "spool")

    # 1. --dry-run still works cleanly without invoking live workflow.
    rc_dry = run_cli(
        ["--task", str(task_yaml), "--site", str(site_yaml), "--workspace", str(ws), "--dry-run"]
    )
    assert rc_dry == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["mode"] == "dry-run"

    # 2. Live mode calls PerfOptimizeV2Workflow.run() and returns 0 on verdict=='done'.
    invoked: list[Path] = []

    def _fake_run(self: PerfOptimizeV2Workflow) -> WorkflowResult:
        pf = self.preflight()
        invoked.append(self.workspace)
        report = self.deliver("done")
        return WorkflowResult(
            verdict="done",
            workspace=self.workspace,
            report_path=report,
            preflight=pf,
            frontier_version=1,
            e2e_reconcile_owed=0,
        )

    monkeypatch.setattr(PerfOptimizeV2Workflow, "run", _fake_run)
    rc_live = run_cli(["--task", str(task_yaml), "--site", str(site_yaml), "--workspace", str(ws)])
    assert rc_live == 0
    out_text = capsys.readouterr().out
    assert "verdict=done" in out_text
    assert REPORT_FILENAME in out_text
    assert invoked == [ws.resolve()]
    assert (ws / REPORT_FILENAME).is_file()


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

    # Clean restart succeeds with identical frozen manifest and adapter_sha1.
    wf2 = PerfOptimizeV2Workflow(spec, ws)
    pf2 = wf2.preflight()
    assert pf2.runner_manifest.adapter_sha1 == pf1.runner_manifest.adapter_sha1
    assert pf2.manifest["scenario_sha1"] == pf1.manifest["scenario_sha1"]

    # Mutating a frozen runner script fails preflight immediately on restart.
    (ws / "runner" / "run_bench.sh").write_text(
        "#!/usr/bin/env bash\necho tampered\n", encoding="utf-8"
    )
    (ws / "runner" / "run_bench.sh").chmod(0o755)
    with pytest.raises(RunnerValidationError, match="drifted"):
        PerfOptimizeV2Workflow(spec, ws).preflight()
