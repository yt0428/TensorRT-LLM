# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end Phase 1 integration tests for perf_optimize_v2."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from agent_flow.backends import create_backend
from agent_flow.backends.base import ResultEvent
from agent_flow.config import BackendConfig
from agent_flow.workflows.perf_optimize_v2.agents.decisions import validate_decision_payload
from agent_flow.workflows.perf_optimize_v2.cli import run_cli
from agent_flow.workflows.perf_optimize_v2.execution import (
    bootstrap_runner_manifest,
    load_and_validate_overlay,
    merge_server_runtime,
    parse_aiperf_agentx_json,
)
from agent_flow.workflows.perf_optimize_v2.gates import (
    AttributionLedger,
    BenchReceipt,
    BenchSample,
    BisectSession,
    MilestoneReceipt,
    NoisePolicy,
    classify_multi_point_outcome,
    evaluate_heavy_item_roi,
    judge_paired_ab_3se,
    judge_single_arm_vs_cache,
    reconcile_provisional_batch,
    sign_receipt,
    write_receipt_json,
)
from agent_flow.workflows.perf_optimize_v2.run.blackboard import BlackboardStore, OperatingPoint
from agent_flow.workflows.perf_optimize_v2.run.graph import PerfGraph, PerfTask
from agent_flow.workflows.perf_optimize_v2.run.integration import (
    PerfIntegration,
    make_default_pre_integrate_gate,
)
from agent_flow.workflows.perf_optimize_v2.run.orchestrator import (
    CallbackPerfServices,
    JobPollResult,
    PerfGraphOrchestrator,
    PlannerAnswer,
    PlannerTurn,
)
from agent_flow.workflows.perf_optimize_v2.spec.task_schema import load_and_validate_task_yaml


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
    _git(repo, "config", "user.name", "Perf Tester")
    _git(repo, "config", "user.email", "perf@example.com")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "models").mkdir()
    (repo / "models" / "fast_op.py").write_text(
        "def run_op(x):\n    return x + 1\n", encoding="utf-8"
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-s", "-m", "initial commit")
    return repo


def _make_runner_dir(workspace: Path) -> Path:
    runner_dir = workspace / "runner"
    runner_dir.mkdir(parents=True, exist_ok=True)
    for name in ("launch_server.sh", "run_bench.sh", "run_profile.sh", "run_accuracy.sh"):
        script = runner_dir / name
        script.write_text("#!/usr/bin/env bash\nset -euo pipefail\necho ok\n", encoding="utf-8")
        script.chmod(0o755)
    return runner_dir


def test_phase1_e2e_cli_gates_integration_and_ledger(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_signed_repo(tmp_path)
    ws = tmp_path / "ws"
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    preset = tmp_path / "agentx_preset.yaml"
    preset.write_text("profile: agentx_v2\nmax_concurrency: 360\n", encoding="utf-8")

    site_yaml = tmp_path / "site.yaml"
    site_yaml.write_text(
        yaml.safe_dump(
            {
                "trtllm_repo_path": str(repo),
                "device": {"arch": "sm_107", "gpu_name": "VR200", "gpus_per_node": 4},
                "environment": {
                    "kind": "local",
                    "python": sys.executable,
                    "autotuner_cache_dir": str(tmp_path / "autotuner"),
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
                        "auto_allowed_paths": ["models/", "tests/"],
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

    # 1. CLI --dry-run validates site+task union schema, Devin role routing, DCO trial commit.
    rc = run_cli(
        ["--task", str(task_yaml), "--site", str(site_yaml), "--workspace", str(ws), "--dry-run"]
    )
    assert rc == 0
    dry_preview = json.loads(capsys.readouterr().out)
    scenario_sha1 = dry_preview["scenario_sha1"]
    assert dry_preview["roles"]["planner"]["backend"] == "devin"

    task_spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)
    assert task_spec.scenario.scenario_sha1 == scenario_sha1

    # 2. Freeze runner adapter_sha1 + validate candidate overlay.
    runner_manifest = bootstrap_runner_manifest(
        _make_runner_dir(ws), manifest_path=ws / "runner_manifest.json"
    )
    adapter_sha1 = runner_manifest.adapter_sha1

    overlay_path = tmp_path / "candidate_overlay.yaml"
    overlay_path.write_text(
        yaml.safe_dump(
            {
                "serving_config_patch": {"kv_cache_config": {"enable_block_reuse": True}},
                "env": {"TRTLLM_SAMPLE_FAST_PATH": "1"},
            }
        ),
        encoding="utf-8",
    )
    overlay = load_and_validate_overlay(overlay_path, locked_invariants={"max_seq_len": 1048576})
    merged = merge_server_runtime(
        {"max_seq_len": 1048576}, {}, overlay, locked_invariants={"max_seq_len": 1048576}
    )
    assert merged.env["TRTLLM_SAMPLE_FAST_PATH"] == "1"

    # 3. Wire PerfIntegration with the default hygiene + BenchReceipt gate.
    receipt_dir = ws / "receipts"
    receipt_dir.mkdir(parents=True, exist_ok=True)
    integrator = PerfIntegration(
        repo,
        ws,
        code_policy=task_spec.search_space.code_policy,
        pre_integrate_gate=make_default_pre_integrate_gate(
            expected_scenario_sha1=scenario_sha1,
            expected_adapter_sha1=adapter_sha1,
            receipt_locator=lambda tid, _tree: receipt_dir / f"{tid}.json",
            code_policy=task_spec.search_space.code_policy,
        ),
    )

    # 3a. Tier-0 / missing receipt is hard rejected.
    tree_bad = integrator.open("opt-no-evidence")
    (tree_bad / "models" / "fast_op.py").write_text(
        "def run_op(x):\n    return x + 2\n", encoding="utf-8"
    )
    _git(tree_bad, "add", "-A")
    _git(tree_bad, "commit", "-s", "-m", "unverified change")
    outcome_no_receipt = integrator.integrate("opt-no-evidence")
    assert not outcome_no_receipt.merged
    assert outcome_no_receipt.gate_rejected
    assert "BenchReceipt" in outcome_no_receipt.detail

    # 3b. Source-text-inspection fake test is blocked by 30s hygiene gate before merge.
    tree_src_test = integrator.open("opt-src-test")
    (tree_src_test / "tests").mkdir(exist_ok=True)
    (tree_src_test / "tests" / "test_fast_op.py").write_text(
        "from pathlib import Path\n\ndef test_source_text():\n"
        "    src = Path('models/fast_op.py').read_text()\n"
        "    assert 'run_op' in src\n",
        encoding="utf-8",
    )
    _git(tree_src_test, "add", "-A")
    _git(tree_src_test, "commit", "-s", "-m", "add source-text fake test")
    outcome_src_test = integrator.integrate("opt-src-test")
    assert not outcome_src_test.merged
    assert "hygiene" in outcome_src_test.detail.lower()

    # 3c. Valid code + real behavioral test + signed Tier-1 receipt merges as provisional!
    tree_ok = integrator.open("opt-valid-1")
    (tree_ok / "models" / "fast_op.py").write_text(
        "def run_op(x):\n    return x * 2\n", encoding="utf-8"
    )
    (tree_ok / "tests").mkdir(exist_ok=True)
    (tree_ok / "tests" / "test_fast_op.py").write_text(
        "from models.fast_op import run_op\n\ndef test_run_op():\n    assert run_op(3) == 6\n",
        encoding="utf-8",
    )
    _git(tree_ok, "add", "-A")
    _git(tree_ok, "commit", "-s", "-m", "speed up run_op")
    tip_sha = _git(tree_ok, "rev-parse", "HEAD")

    agentx_json = ws / "agentx_c360.json"
    agentx_json.write_text(
        json.dumps(
            {
                "active_decode_throughput_per_user": 126.75,
                "total_usage_prompt_tokens": 2_000_000,
                "total_usage_prompt_cache_read_tokens": 1_500_000,
                "total_usage_completion_tokens": 200_000,
                "benchmark_duration": 2.5,
                "num_gpus": 8,
                "failed_requests": 0,
            }
        ),
        encoding="utf-8",
    )
    parsed = parse_aiperf_agentx_json(agentx_json)
    assert parsed.y_value == pytest.approx(110_000.0)

    baseline_sample = BenchSample("c360", "max_tput", x_value=110.0, y_value=100_000.0)
    cand_sample = parsed.to_bench_sample("c360", "max_tput")
    fast_verdict = judge_single_arm_vs_cache(cand_sample, baseline_sample, NoisePolicy())
    assert fast_verdict.verdict == "WIN_FAST"

    # Also exercise gray-zone escalation -> Paired A/B 3-SE + inert/split classification.
    gray_verdict = judge_single_arm_vs_cache(
        BenchSample("c360", "max_tput", x_value=111.0, y_value=101_200.0),
        baseline_sample,
        NoisePolicy(min_rel_pct=1.0, gray_zone_pct=2.5),
    )
    assert gray_verdict.verdict == "NEED_PAIRED_AB"
    ab_verdict = judge_paired_ab_3se(
        [
            BenchSample("c360", "max_tput", 110.0, 100_000.0),
            BenchSample("c360", "max_tput", 110.2, 100_100.0),
        ],
        [
            BenchSample("c360", "max_tput", 112.0, 103_500.0),
            BenchSample("c360", "max_tput", 112.1, 103_600.0),
        ],
        NoisePolicy(),
    )
    assert ab_verdict.verdict == "WIN"
    mp = classify_multi_point_outcome([ab_verdict])
    assert mp.outcome == "KEEP"

    receipt = sign_receipt(
        BenchReceipt(
            receipt_id="rcpt-opt-valid-1",
            tier="tier1_fast",
            commit_sha=tip_sha,
            scenario_sha1=scenario_sha1,
            adapter_sha1=adapter_sha1,
            hygiene_ok=True,
            gpu_used=True,
            provenance_ok=True,
            evidence_kind="microbench",
            verdict="PASS",
            logits_check_ok=True,
        )
    )
    write_receipt_json(receipt_dir / "opt-valid-1.json", receipt)

    # Verify CLI `gate hygiene` and `gate receipt` both succeed on the valid branch.
    assert (
        run_cli(["gate", "hygiene", "--repo", str(tree_ok), "--base-ref", "HEAD~1", "--json"]) == 0
    )
    capsys.readouterr()
    assert (
        run_cli(
            [
                "gate",
                "receipt",
                "--receipt",
                str(receipt_dir / "opt-valid-1.json"),
                "--commit-sha",
                tip_sha,
                "--scenario-sha1",
                scenario_sha1,
                "--adapter-sha1",
                adapter_sha1,
            ]
        )
        == 0
    )
    capsys.readouterr()

    outcome_ok = integrator.integrate("opt-valid-1")
    assert outcome_ok.merged

    # 4. Record in AttributionLedger, test L2 reconcile + bisect + heavy-code LOO ROI notify.
    ledger_path = ws / "blackboard" / "ledger.yaml"
    ledger = AttributionLedger.load_or_empty(ledger_path)
    ledger.record_landed_item(
        item_id="opt-valid-1",
        commit_sha=outcome_ok.head,
        loc_added=10,
        loc_deleted=1,
        land_status="provisional",
        e2e_reconcile_owed=True,
        claimed_gain_pct=10.0,
    )
    heavy = ledger.record_landed_item(
        item_id="opt-heavy-mk",
        commit_sha="deadbeef0001",
        loc_added=10714,
        loc_deleted=120,
        land_status="verified",
        e2e_reconcile_owed=False,
        claimed_gain_pct=9.5,
    )
    ledger.save_yaml(ledger_path)

    # Confirm BlackboardStore sees the exact provisional debt written by AttributionLedger!
    bb = BlackboardStore(ws)
    assert bb.provisional_owed_count() == 1
    frontier = bb.load_frontier()
    frontier.points.append(
        OperatingPoint(
            id="c360",
            regime="max_tput",
            deployment="disagg",
            topology="2p1d_dep4",
            gpus=12,
            concurrency=360,
            config_hash="cfg1",
            status="provisional",
            x_value=126.75,
            y_value=110_000.0,
            commit_sha=outcome_ok.head,
        )
    )
    bb.save_frontier(frontier, bump_version=True)

    # Reconcile provisional batch at L2 milestone.
    ms = sign_receipt(
        MilestoneReceipt(
            milestone_id="ms-v1",
            commit_sha=outcome_ok.head,
            scenario_sha1=scenario_sha1,
            adapter_sha1=adapter_sha1,
            hygiene_ok=True,
            provenance_ok=True,
            bench_passed=True,
            accuracy_passed=True,
            reconciled_commits=(outcome_ok.head,),
        )
    )
    rec = reconcile_provisional_batch(ledger, ms, passed=True)
    assert rec.promoted_commits == (outcome_ok.head,)
    assert len(ledger.owed_items()) == 0
    ledger.save_yaml(ledger_path)
    assert bb.provisional_owed_count() == 0

    # Bisect session pinpoints bad commit cleanly.
    bisect = BisectSession(["c1", "c2", "c3", "c4"])
    step1 = bisect.next_step()
    assert step1.next_commit == "c2"
    step2 = bisect.record_outcome("c2", "bad")
    assert step2.next_commit == "c1"
    done_step = bisect.record_outcome("c1", "good")
    assert done_step.culprit_commit == "c2"

    # Heavy-code LOO ROI flags low marginal gain without stopping campaign.
    roi = evaluate_heavy_item_roi(
        heavy, remaining_marginal_gain_pct=0.73, min_marginal_roi_pct=1.0, low_roi_action="notify"
    )
    assert roi.verdict == "SUSPECT_LOW_ROI_NOTIFY"
    assert not roi.stop_campaign

    # 5. Orchestrator roundtrip verifying WAITING_JOB + notify_planner + DONE blocked until owed==0.
    orch_ws = ws / "orch_ws"
    orch_bb = BlackboardStore(orch_ws)
    orch_ledger_path = orch_ws / "blackboard" / "ledger.yaml"
    orch_ledger = AttributionLedger.load_or_empty(orch_ledger_path)
    orch_ledger.record_landed_item(
        item_id="opt-pending-reconcile",
        commit_sha=outcome_ok.head,
        loc_added=10,
        loc_deleted=1,
        land_status="provisional",
        e2e_reconcile_owed=True,
        claimed_gain_pct=8.0,
    )
    orch_ledger.save_yaml(orch_ledger_path)

    plan_calls: list[PlannerTurn] = []

    def fake_plan(turn: PlannerTurn) -> PlannerAnswer:
        plan_calls.append(turn)
        if len(plan_calls) == 1:
            g = PerfGraph(
                tasks=[
                    PerfTask(
                        id="t-opt",
                        kind="optimize",
                        goal="apply fast_op",
                        notify_planner="on_done",
                    )
                ],
            )
            return PlannerAnswer(decision="GRAPH_UPDATED", summary="dispatch opt", graph=g)
        if len(plan_calls) == 2:
            # Attempt DONE while provisional debt > 0 -> orchestrator must refuse!
            return PlannerAnswer(decision="DONE", summary="try early done")
        reconcile_provisional_batch(orch_ledger, ms, passed=True)
        orch_ledger.save_yaml(orch_ledger_path)
        return PlannerAnswer(decision="DONE", summary="all reconciled")

    work_runs = [0]

    def fake_work(task: PerfTask, _resume_ctx: object) -> dict[str, object]:
        work_runs[0] += 1
        if work_runs[0] == 1:
            payload = {
                "decision": "WAITING_JOB",
                "summary": "submitted microbench",
                "spool": "/tmp/spool-dev",
                "job_id": "job-1",
                "resume_hint": "check microbench",
            }
            validate_decision_payload("optimizer", payload)
            return payload
        payload = {
            "decision": "CANDIDATE_READY",
            "summary": "microbench passed",
            "bench_receipt_path": "receipts/opt-valid-1.json",
            "commit_sha": tip_sha,
        }
        validate_decision_payload("optimizer", payload)
        return payload

    poll_ticks = [0]

    def fake_poll(_task: PerfTask, _job_id: str, _spool: str) -> JobPollResult:
        poll_ticks[0] += 1
        if poll_ticks[0] >= 2:
            return JobPollResult(done=True, rc=0, detail="finished")
        return JobPollResult(done=False)

    orch = PerfGraphOrchestrator(
        CallbackPerfServices(
            plan_fn=fake_plan,
            run_task_fn=fake_work,
            poll_job_fn=fake_poll,
        ),
        orch_ws,
        blackboard=orch_bb,
        event_window_s=600.0,
        poll_s=0.01,
    )
    verdict = orch.run()
    assert verdict == "done"
    assert work_runs[0] == 2
    assert len(plan_calls) == 3


@pytest.mark.asyncio
async def test_devin_backend_drives_decision_file_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify DevinBackend integrates cleanly with file-based decision YAML."""
    decision_file = tmp_path / "decision.yaml"
    fake_acp = tmp_path / "fake_acp.py"
    fake_acp.write_text(
        f"""
import json, sys
from pathlib import Path

for raw in sys.stdin:
    req = json.loads(raw)
    mid, method = req.get("id"), req.get("method")
    if method == "initialize":
        resp = {{
            "jsonrpc": "2.0",
            "id": mid,
            "result": {{
                "protocolVersion": 1,
                "agentCapabilities": {{"loadSession": False, "sessionCapabilities": {{}}}},
            }},
        }}
    elif method == "session/new":
        resp = {{
            "jsonrpc": "2.0",
            "id": mid,
            "result": {{
                "sessionId": "sess-e2e-1",
                "configOptions": [
                    {{"id": "mode", "currentValue": "bypass", "options": [{{"value": "bypass"}}]}},
                    {{
                        "id": "thought_level",
                        "currentValue": "high",
                        "options": [{{"value": "high"}}],
                    }},
                ],
            }},
        }}
    elif method == "session/set_config_option":
        cfg_opt = {{"id": req["params"]["configId"], "currentValue": req["params"]["value"]}}
        resp = {{"jsonrpc": "2.0", "id": mid, "result": {{"configOptions": [cfg_opt]}}}}
    elif method == "session/prompt":
        Path({str(decision_file)!r}).write_text(
            "decision: CANDIDATE_READY\\nbench_receipt_path: r.json\\nsummary: done\\n",
            encoding="utf-8",
        )
        note = {{
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {{
                "sessionId": "sess-e2e-1",
                "update": {{
                    "sessionUpdate": "agent_message_chunk",
                    "content": {{"type": "text", "text": "wrote decision.yaml"}},
                }},
            }},
        }}
        sys.stdout.write(json.dumps(note) + "\\n")
        sys.stdout.flush()
        resp = {{"jsonrpc": "2.0", "id": mid, "result": {{"stopReason": "end_turn"}}}}
    else:
        resp = {{"jsonrpc": "2.0", "id": mid, "result": {{}}}}
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
""".strip()
        + "\n",
        encoding="utf-8",
    )
    wrapper = tmp_path / "fake_devin_cli.sh"
    wrapper.write_text(
        f'#!/usr/bin/env bash\nexec "{sys.executable}" "{fake_acp}" "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    monkeypatch.setenv("AGENT_FLOW_DEVIN_CLI", str(wrapper))

    backend = create_backend(BackendConfig(kind="devin", model="gemini-4-neon-xhigh"))
    events = []
    async with backend:
        async with backend.create_client(
            system_prompt="You are optimizer.",
            model="gemini-4-neon-xhigh",
            cwd=tmp_path,
        ) as client:
            async for ev in client.send_message("Implement fast_op and write decision.yaml"):
                events.append(ev)

    results = [e for e in events if isinstance(e, ResultEvent)]
    assert len(results) == 1
    assert not results[0].is_error
    assert results[0].session_id == "sess-e2e-1"
    payload = yaml.safe_load(decision_file.read_text(encoding="utf-8"))
    validate_decision_payload("optimizer", payload)
