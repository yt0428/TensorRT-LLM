# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU unit tests for ``agents/prompts/`` Jinja2 rendering and 3-layer context bundles."""

from __future__ import annotations

import subprocess
from pathlib import Path

import jinja2
import pytest
import yaml

from agent_flow.workflows.perf_optimize_v2.agents.decisions import DECISIONS_BY_ROLE
from agent_flow.workflows.perf_optimize_v2.agents.prompts import (
    ALL_TAGS,
    build_analyst_context_bundle,
    build_challenger_prompt,
    build_executor_prompt,
    build_optimizer_prompt,
    build_planner_prompt,
    build_system_prompts,
    render_role_system_prompt,
    render_tag_guidance,
    render_tag_section,
    render_template,
)
from agent_flow.workflows.perf_optimize_v2.agents.roles import ROLES
from agent_flow.workflows.perf_optimize_v2.gates.ledger_roi import AttributionLedger
from agent_flow.workflows.perf_optimize_v2.run.blackboard import (
    BlackboardStore,
    FalsifiedEntry,
    FrontierState,
    OperatingPoint,
)
from agent_flow.workflows.perf_optimize_v2.run.graph import PerfGraph, PerfTask
from agent_flow.workflows.perf_optimize_v2.run.orchestrator import PerfEvent, PlannerTurn
from agent_flow.workflows.perf_optimize_v2.spec.task_schema import TaskSpec, validate_task_dict


def _make_task_spec(repo: Path) -> TaskSpec:
    raw = {
        "identity": {
            "checkpoint_path": "/data/models/sample",
            "arch": "sm_107",
            "trtllm_repo_path": str(repo),
            "base_ref": "upstream/main",
        },
        "scenario": {
            "harness": "aiperf_agentx",
            "harness_config": {"preset": "agentx_v2", "duration_s": 3600},
            "metric_policy": {
                "x_axis": "interactivity_tok_s_user",
                "y_axis": "throughput_tok_s_gpu",
                "count_cached_tokens": True,
            },
            "invariants": {"max_seq_len": 1048576},
        },
        "search_space": {
            "deployments": ["agg", "disagg"],
            "approaches": ["config", "code", "kernel"],
            "bans": ["no_lossy_quant"],
            "code_policy": {
                "auto_allowed_paths": ["tensorrt_llm/_torch/models/"],
                "approval_required_paths": ["tensorrt_llm/_torch/pyexecutor/"],
                "denied_paths": ["tensorrt_llm/usage/"],
            },
        },
        "environment": {
            "kind": "slurm_lease_spool",
            "python": "/opt/venv/bin/python",
            "autotuner_cache_dir": "/shared/cache/autotuner",
            "sessions": [
                {"name": "bench-pool", "spool": "/shared/spools/bench", "pool": "bench"},
                {"name": "dev-pool", "spool": "/shared/spools/dev", "pool": "dev"},
            ],
            "lease": {
                "provider": "slurm_ssh",
                "partition": "gpu-part",
                "account": "perf-acct",
                "max_nodes": 4,
            },
        },
        "agents": {
            "defaults": {"backend": "devin", "model": "gemini-4-neon-xhigh"},
        },
    }
    spec, errors = validate_task_dict(raw)
    assert errors == [] and spec is not None
    return spec


def test_strict_undefined_and_four_role_templates_single_source_decisions(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    ws = tmp_path / "ws"
    spec = _make_task_spec(repo)

    # StrictUndefined fails loudly when a required template variable is missing.
    with pytest.raises(jinja2.UndefinedError):
        render_template("common/decision_file.md.j2")

    # All 5 role system prompts render and carry exact closed-set decisions from decisions.py.
    prompts = build_system_prompts(spec, ws)
    assert set(prompts) == set(ROLES)
    for role, text in prompts.items():
        assert "## Evidence Discipline" in text
        assert "## Citation Discipline" in text
        assert "## Ending your turn" in text
        assert "spoolctl submit --async" not in text
        assert "no_lossy_quant" in text
        for decision_name in DECISIONS_BY_ROLE[role]:
            assert f"`{decision_name}`" in text

    # Executor retains full raw environment/spool details; Optimizer uses Single Execution Plane SUBMIT_JOB.
    assert "spoolctl" in prompts["executor"]
    assert "Single Execution Plane" in prompts["optimizer"]
    assert "SUBMIT_JOB" in prompts["optimizer"]
    assert "dev_job" in prompts["optimizer"]
    assert "spoolctl launch" not in prompts["optimizer"]
    assert "Never Self-Sign `BenchReceipt`" in prompts["optimizer"]
    assert "CheckRunner" in prompts["optimizer"]

    # Read-only roles explicitly forbid editing repo files and writing receipts/.
    for ro_role in ("analyst", "challenger"):
        assert "read-only" in prompts[ro_role].lower()
        assert "receipts/" in prompts[ro_role]

    # Prompts explain hygiene rules, simulations, and invariants in plain, general terms.
    for role, text in prompts.items():
        assert "D27" not in text, f"opaque rule label in {role} prompt"
    assert "ADP balance" not in prompts["analyst"]
    assert "workload analysis" in prompts["analyst"]
    assert "config specifications such as `max_seq_len`" in prompts["challenger"]
    assert "source-text-inspection tests" in prompts["challenger"]
    assert "source-text-inspection tests" in prompts["optimizer"]

    # ANALYSIS_READY wakes planner urgently in decisions table.
    from agent_flow.workflows.perf_optimize_v2.agents.decisions import (
        decision_spec,
        urgent_decisions,
    )

    assert decision_spec("analyst", "ANALYSIS_READY").urgent is True
    assert "ANALYSIS_READY" in urgent_decisions()

    # Unknown role fails explicitly.
    with pytest.raises(ValueError, match="unknown role"):
        render_role_system_prompt("unknown_role", spec, ws)


def test_all_six_tag_templates_render_strictly(tmp_path: Path) -> None:
    assert ALL_TAGS == ("config", "host", "kernel", "disagg", "cleanup", "postmortem")
    for tag in ALL_TAGS:
        rendered = render_tag_section(tag)
        assert f"`{tag}`" in rendered
        assert "D27" not in rendered
        assert len(rendered.splitlines()) >= 3
    assert "source-text-inspection tests" in render_tag_section("kernel")
    assert "config specifications such as `max_seq_len`" in render_tag_section("config")

    combined = render_tag_guidance(["host", "kernel", "host", "disagg"])
    assert combined.count("### Tag Guidance: `host`") == 1
    assert "### Tag Guidance: `kernel`" in combined
    assert "### Tag Guidance: `disagg`" in combined

    with pytest.raises(ValueError, match="unknown prompt tag"):
        render_tag_section("nonexistent_tag")

    # Optimizer system prompt accepts tags seamlessly.
    spec = _make_task_spec(tmp_path / "repo")
    opt_sys = render_role_system_prompt("optimizer", spec, tmp_path / "ws", tags=("kernel", "host"))
    assert "### Tag Guidance: `kernel`" in opt_sys
    assert "### Tag Guidance: `host`" in opt_sys


def test_build_planner_prompt_pins_operator_inbox_and_renders_full_state(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    bb = BlackboardStore(ws)
    frontier = FrontierState(
        version=3,
        commit_sha="deadbeef1234",
        points=[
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
                y_value=110000.0,
                commit_sha="deadbeef1234",
            )
        ],
        pareto_front_ids=["c360"],
        active_targets=["max_tput"],
    )
    ledger = AttributionLedger()
    ledger.record_landed_item(
        item_id="opt-fused-norm",
        commit_sha="deadbeef1234",
        loc_added=45,
        loc_deleted=10,
        tier="tier1_fast",
        land_status="provisional",
        e2e_reconcile_owed=True,
        claimed_gain_pct=6.5,
    )
    bb.append_falsified(
        FalsifiedEntry(
            hypothesis_id="hyp-bad-split",
            task_id="opt-0",
            summary="split-K regressed decode latency by 8%",
            evidence={"delta_pct": -8.0},
        )
    )
    graph = PerfGraph(
        tasks=[
            PerfTask(id="opt-1", kind="optimize", goal="reduce host gap", status="done"),
            PerfTask(id="ms-1", kind="milestone_reconcile", goal="L2 check", status="pending"),
        ]
    )
    turn = PlannerTurn(
        events=[
            PerfEvent(
                text="task opt-1 completed with CANDIDATE_READY", urgent=True, kind="task_done"
            ),
            PerfEvent(
                text="message from the operator, now: prioritize ULL c=1",
                urgent=True,
                kind="operator",
            ),
        ],
        graph=graph,
        frontier=frontier,
        refusals=["task 'bad-1' depends on unknown task 'missing'"],
        resources={"bench_free_gpus": 8, "dev_free_gpus": 4, "lease_remaining_s": 5400},
        e2e_reconcile_owed=1,
    )

    prompt = build_planner_prompt(
        turn,
        workspace=ws,
        decision_path=ws / "tasks" / "planner" / "decisions" / "planner-a1-001.yaml",
        proposed_graph_path=ws / "tasks" / "planner" / "proposed" / "graph-001.yaml",
        ledger=ledger,
        inbox_messages=["keep max_seq_len locked"],
    )

    # Operator messages MUST be pinned above refusals, events, telemetry, frontier, ledger, and graph!
    op_idx = prompt.index("## Operator Messages")
    ref_idx = prompt.index("## Previous Graph Revision Refused")
    ev_idx = prompt.index("## Events Since Last Planner Turn")
    res_idx = prompt.index("## Live Resource Watermark")
    conc_idx = prompt.index("## Concurrency & Bottleneck Telemetry")
    fr_idx = prompt.index("## Latest Frontier")
    led_idx = prompt.index("## Attribution Ledger")
    gr_idx = prompt.index("## Current Task Graph")
    assert op_idx < ref_idx < ev_idx < res_idx < conc_idx < fr_idx < led_idx < gr_idx

    assert "keep max_seq_len locked" in prompt
    assert "prioritize ULL c=1" in prompt
    assert "`e2e_reconcile_owed`**: `1`" in prompt
    assert "opt-fused-norm" in prompt
    assert "c360" in prompt
    assert "lease_remaining_s: 5400" in prompt
    assert "hyp-bad-split" in prompt
    assert "graph-001.yaml" in prompt
    assert "planner-a1-001.yaml" in prompt


def test_build_analyst_context_bundle_enforces_four_pillars(tmp_path: Path) -> None:
    # Missing why_hypothesis fails loudly.
    with pytest.raises(ValueError, match="why_hypothesis"):
        build_analyst_context_bundle(task_id="pm-empty", why_hypothesis="   ")

    # Build a real git worktree with a diff, candidate_overlay.yaml, and optimizer turns archive.
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Tester"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "commit.gpgsign", "false"], check=True)
    (repo / "op.py").write_text("def f(x):\n    return x + 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-s", "-m", "base"], check=True)
    (repo / "op.py").write_text("def f(x):\n    return x * 3\n", encoding="utf-8")
    (repo / "candidate_overlay.yaml").write_text(
        yaml.safe_dump({"env": {"TRTLLM_FAST_OP": "1"}}),
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-s", "-m", "candidate"], check=True)

    ws = tmp_path / "ws"
    turn_dir = ws / "tasks" / "opt-42" / "turns" / "001-optimizer"
    turn_dir.mkdir(parents=True)
    (turn_dir / "result.md").write_text("Tried multiplying by 3.\n", encoding="utf-8")
    (turn_dir / "outcome.json").write_text('{"status": "answered"}\n', encoding="utf-8")

    pm_task = PerfTask(
        id="pm-opt-42",
        kind="postmortem",
        goal="Investigate why opt-42 regressed TTFT despite lower kernel time",
        ref="opt-42",
        depends_on=["opt-42"],
    )
    bundle = build_analyst_context_bundle(
        task=pm_task,
        worktree_path=repo,
        evidence_paths=[ws / "traces" / "opt-42.nsys-rep", ws / "receipts" / "opt-42.json"],
        evidence_summary="TTFT regressed +4.2% at c=64.",
        workspace=ws,
        decision_path=ws / "tasks" / "pm-opt-42" / "decisions" / "analyst-a1-001.yaml",
    )

    assert "regressed TTFT" in bundle.why_hypothesis
    assert "op.py" in bundle.changed_files
    assert "return x * 3" in bundle.what_diff
    assert bundle.candidate_overlay_path.endswith("candidate_overlay.yaml")
    assert "TRTLLM_FAST_OP" in bundle.candidate_overlay_content
    assert str(ws / "traces" / "opt-42.nsys-rep") in bundle.evidence_paths
    assert bundle.optimizer_turns_dir == str((ws / "tasks" / "opt-42" / "turns").resolve())
    assert any(p.endswith("result.md") for p in bundle.optimizer_turn_files)

    rendered = bundle.render()
    assert "## Why (Original Hypothesis & Motivation)" in rendered
    assert "## What (Diff & `candidate_overlay.yaml`)" in rendered
    assert "## Evidence (Raw Data, Traces & Receipts)" in rendered
    assert "## Optimizer Turn Archive (Deep-Read Pointer)" in rendered
    assert "### Tag Guidance: `postmortem`" in rendered
    assert "analyst-a1-001.yaml" in rendered


def test_build_optimizer_and_challenger_prompts(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    bb = BlackboardStore(ws)
    bb.append_falsified(
        FalsifiedEntry(
            hypothesis_id="hyp-cuda-graph-pad",
            task_id="opt-old",
            summary="padding to 512 wasted HBM bandwidth",
        )
    )
    dep_receipt = ws / "tasks" / "an-profile.receipt.yaml"
    dep_receipt.parent.mkdir(parents=True, exist_ok=True)
    dep_receipt.write_text(
        yaml.safe_dump(
            {
                "task": "an-profile",
                "kind": "profile_analyze",
                "decision": "ANALYSIS_READY",
                "summary": "MoE dispatch takes 34% of decode step.",
                "artifacts": ["artifacts/bottleneck_frontier.yaml"],
            }
        ),
        encoding="utf-8",
    )

    task = PerfTask(
        id="opt-moe",
        kind="optimize",
        goal="Fuse MoE topk routing and eliminate host sync",
        depends_on=["an-profile"],
        tags=["kernel", "host"],
        touches=["tensorrt_llm/_torch/moe/"],
    )
    opt_prompt = build_optimizer_prompt(
        task,
        workspace=ws,
        decision_path=ws / "tasks" / "opt-moe" / "decisions" / "optimizer-a1-002.yaml",
        worktree_path=ws / "worktrees" / "opt-moe",
        branch_name="perf-opt-v2/opt-moe",
        resume_context={
            "job_id": "dev-job-7",
            "site_id": "site-a",
            "out_dir": str(ws / "tasks" / "opt-moe" / "dev_jobs" / "bench" / "out"),
            "watch_path": "/shared/spools/dev/done/dev-job-7.rc",
            "rc": 0,
            "detail": "microbench finished",
            "resume_hint": "read microbench.json and sign BenchReceipt",
        },
    )
    assert "Fuse MoE topk routing" in opt_prompt
    assert "### Tag Guidance: `kernel`" in opt_prompt
    assert "### Tag Guidance: `host`" in opt_prompt
    assert "dev-job-7" in opt_prompt
    assert "site=`site-a`" in opt_prompt
    assert "read microbench.json and sign BenchReceipt" in opt_prompt
    assert "MoE dispatch takes 34% of decode step." in opt_prompt
    assert "hyp-cuda-graph-pad" in opt_prompt
    assert str(bb.index_path) in opt_prompt
    assert "decision: SUBMIT_JOB" in opt_prompt
    assert '"phase": "dev_job"' in opt_prompt
    assert "request_path:" in opt_prompt
    assert "spoolctl launch" not in opt_prompt
    assert "spoolctl submit --async" not in opt_prompt
    assert "CheckRunner" in opt_prompt
    assert "optimizer-a1-002.yaml" in opt_prompt

    # Rebase conflict resume_context renders exact conflicting files.
    conflict_prompt = build_optimizer_prompt(
        task,
        workspace=ws,
        decision_path=ws / "tasks" / "opt-moe" / "decisions" / "optimizer-a1-003.yaml",
        resume_context={
            "rebase_conflict": True,
            "base": "deadbeef1234",
            "conflicts": ["tensorrt_llm/_torch/moe/router.py", "tests/test_router.py"],
            "detail": "conflict 1/2",
        },
    )
    assert "## Rebase Conflict Resolution Required" in conflict_prompt
    assert "tensorrt_llm/_torch/moe/router.py" in conflict_prompt
    assert "tests/test_router.py" in conflict_prompt
    assert "deadbeef1234" in conflict_prompt

    ch_prompt = build_challenger_prompt(
        target_id="opt-moe",
        reason="shared-core pyexecutor edit before L2 milestone",
        workspace=ws,
        decision_path=ws / "tasks" / "challenger-opt-moe" / "decisions" / "challenger-a1-001.yaml",
        diff_text="+ def fast_step(): pass",
        changed_files=("tensorrt_llm/_torch/pyexecutor/model_engine.py",),
        candidate_overlay_path=ws / "worktrees" / "opt-moe" / "candidate_overlay.yaml",
        receipt_summary="BenchReceipt tier1_fast PASS",
        sibling_kernels=("moe_fp8_kernel.cu", "moe_nvfp4_kernel.cu"),
        gate_trigger="Gate H2",
    )
    assert "Gate H2" in ch_prompt
    assert "moe_fp8_kernel.cu" in ch_prompt
    assert "BenchReceipt tier1_fast PASS" in ch_prompt
    assert "challenger-a1-001.yaml" in ch_prompt


def test_planner_concurrency_telemetry_top_blockers_and_hard_causality_policy(
    tmp_path: Path,
) -> None:
    """build_planner_prompt surfaces concurrency telemetry + top blockers; planner.md.j2 states 3 causality rules."""
    repo = tmp_path / "repo"
    repo.mkdir()
    ws = tmp_path / "ws"
    spec = _make_task_spec(repo)

    # 1. Planner system prompt defines the 3 strict hard-causality criteria and parallel defaults.
    planner_sys = render_role_system_prompt("planner", spec, ws)
    assert "## Dependency & Parallelism Policy" in planner_sys
    assert "Code / API dependency" in planner_sys
    assert "Artifact read dependency" in planner_sys
    assert "Logical / strategic causality gate" in planner_sys
    assert "depends_on: []" in planner_sys
    assert "frontier_scout" in planner_sys
    assert "`depends_on_soft` is non-blocking" in planner_sys
    assert "active + ready" in planner_sys

    # 2. Starved graph renders telemetry, top blockers, and explicit starvation warning.
    starved_graph = PerfGraph(
        tasks=[
            PerfTask(id="scout-1", kind="frontier_scout", goal="map baseline", status="running"),
            PerfTask(id="opt-1", kind="optimize", goal="opt 1", depends_on=["scout-1"]),
            PerfTask(id="opt-2", kind="optimize", goal="opt 2", depends_on=["scout-1"]),
            PerfTask(
                id="land-1",
                kind="verify_and_land",
                goal="land opt-1",
                depends_on=["opt-1"],
            ),
        ]
    )
    starved_turn = PlannerTurn(
        events=[],
        graph=starved_graph,
        frontier=FrontierState(),
        resources={"free_gpus": 8},
        max_parallel=6,
        free_gpus=8,
    )
    starved_prompt = build_planner_prompt(
        starved_turn,
        workspace=ws,
        decision_path=ws / "tasks" / "planner" / "decisions" / "planner-a1-001.yaml",
        proposed_graph_path=ws / "tasks" / "planner" / "proposed" / "graph-001.yaml",
    )
    assert "## Concurrency & Bottleneck Telemetry" in starved_prompt
    assert "`1/6`" in starved_prompt
    assert "`ready=0`, `pending=3`" in starved_prompt
    assert "Available `free_gpus`: `8`" in starved_prompt
    assert "WARNING (Concurrency Starvation)" in starved_prompt
    assert "`scout-1` (running): blocking 3 pending task(s) -> [`opt-1`, `opt-2`]" in starved_prompt
    assert "`opt-1` (pending): blocking 1 pending task(s) -> [`land-1`]" in starved_prompt

    # 3. Non-starved graph (ready > 0) omits the starvation warning.
    healthy_graph = PerfGraph(
        tasks=[
            PerfTask(id="scout-a", kind="frontier_scout", goal="agg", status="running"),
            PerfTask(id="scout-b", kind="frontier_scout", goal="disagg", status="pending"),
            PerfTask(id="opt-a", kind="optimize", goal="independent opt", status="pending"),
        ]
    )
    healthy_turn = PlannerTurn(
        events=[],
        graph=healthy_graph,
        frontier=FrontierState(),
        resources={"free_gpus": 8},
        max_parallel=6,
        free_gpus=8,
    )
    healthy_prompt = build_planner_prompt(
        healthy_turn,
        workspace=ws,
        decision_path=ws / "tasks" / "planner" / "decisions" / "planner-a1-002.yaml",
        proposed_graph_path=ws / "tasks" / "planner" / "proposed" / "graph-002.yaml",
    )
    assert "## Concurrency & Bottleneck Telemetry" in healthy_prompt
    assert "`ready=2`, `pending=2`" in healthy_prompt
    assert "WARNING (Concurrency Starvation)" not in healthy_prompt


def test_build_optimizer_prompt_enforces_single_execution_plane_without_leaking_sites(
    tmp_path: Path,
) -> None:
    """Optimizer prompt routes via SUBMIT_JOB/dev_job without leaking site names or spoolctl paths."""
    from agent_flow.workflows.perf_optimize_v2.agents.prompts.context_bundle import (
        resolve_optimizer_spool_context,
    )
    from agent_flow.workflows.perf_optimize_v2.execution.executor_bridge import (
        AgentDrivenExecutor,
        ExecutorJobHandle,
    )
    from agent_flow.workflows.perf_optimize_v2.execution.ops_memory import OpsMemoryStore

    ws = tmp_path / "ws"
    ws.mkdir()
    task = PerfTask(
        id="opt-cold-spool",
        kind="optimize",
        goal="Verify kernel speedup on healthy cluster site",
        tags=["kernel"],
    )

    local_a = tmp_path / "mnt-a"
    local_b = tmp_path / "mnt-b"
    remote_a = "/shared/site-a/perf-opt-v2/spools/bench"
    remote_b = "/shared/site-b/perf-opt-v2/spools/bench"
    (local_a / "perf-opt-v2" / "spools" / "bench").mkdir(parents=True)
    (local_b / "perf-opt-v2" / "spools" / "bench").mkdir(parents=True)

    ops = OpsMemoryStore(ws / "ops_memory")
    ops.update_site_health(
        "site-b", status="maintenance_blocked", reason="Reserved for maintenance"
    )

    agent_exec = AgentDrivenExecutor(
        workspace=ws,
        ops_memory=ops,
        dispatch_fn=lambda req: ExecutorJobHandle(
            job_id="unused", watch_path=f"{req.out_dir}/done.rc"
        ),
        site_specs={
            "site-b": {
                "gpus_per_node": 4,
                "max_nodes": 2,
                "spool_dir": remote_b,
                "environment": {"access": {"mount_map": {"/shared/site-b": str(local_b)}}},
            },
            "site-a": {
                "gpus_per_node": 4,
                "max_nodes": 2,
                "spool_dir": remote_a,
                "environment": {"access": {"mount_map": {"/shared/site-a": str(local_a)}}},
            },
        },
    )

    # Spool-context resolver still works for Executor/legacy callers.
    ctx = resolve_optimizer_spool_context(spool_executor=agent_exec, enable_auto_lease=True)
    assert ctx["healthy_site_id"] == "site-a"
    assert ctx["spool_dir"] == remote_a
    assert ("site-b", remote_b) in ctx["unavailable_sites"]

    # Optimizer prompt itself never leaks site names, spool paths, or spoolctl launch commands.
    for extra_kwargs in (
        {"spool_executor": agent_exec, "enable_auto_lease": True},
        {"resources": agent_exec.resource_snapshot(), "enable_auto_lease": True},
    ):
        prompt = build_optimizer_prompt(
            task,
            workspace=ws,
            decision_path=ws / "tasks" / "opt-cold-spool" / "decisions" / "optimizer-a1-001.yaml",
            **extra_kwargs,
        )
        assert "decision: SUBMIT_JOB" in prompt
        assert '"phase": "dev_job"' in prompt
        assert "Single Execution Plane" in prompt
        assert remote_a not in prompt
        assert remote_b not in prompt
        assert "`site-a`" not in prompt
        assert "`site-b`" not in prompt
        assert "_compute/spoolctl.py" not in prompt
        assert "spoolctl launch" not in prompt


def test_executor_prompt_renders_dev_job_dispatch_and_stall_check_incident(
    tmp_path: Path,
) -> None:
    """Executor prompt adapts cleanly for dev_job dispatch and WAITING_JOB_STALL_CHECK incidents."""
    from agent_flow.workflows.perf_optimize_v2.agents.prompts.context_bundle import (
        build_executor_prompt,
    )
    from agent_flow.workflows.perf_optimize_v2.execution.executor_bridge import RunRequest
    from agent_flow.workflows.perf_optimize_v2.execution.ops_memory import OpsMemoryStore
    from agent_flow.workflows.perf_optimize_v2.execution.tcb import build_run_spec

    ws = tmp_path / "ws"
    ws.mkdir()
    ops = OpsMemoryStore(ws / "ops_memory")

    dev_req = RunRequest(
        request_id="req-dev-1",
        task_id="opt-kern",
        phase="dev_job",
        commit_sha="deadbeef1234",
        repo_path=str(tmp_path / "wt"),
        out_dir=str(ws / "tasks" / "opt-kern" / "dev_jobs" / "ut" / "out"),
        gpus=2,
        nodes=1,
        command="pytest -q tests/test_moe.py",
        job_name="ut-moe",
        wall_s=1800,
        disk_tier=False,
        run_spec=build_run_spec(
            run_id="req-dev-1",
            task_id="opt-kern",
            expected_commit_sha="deadbeef1234",
            expected_config_sha256="a" * 64,
            scenario_sha1="b" * 40,
            exec_recipe_id="distilled_single_node_spool",
            exec_recipe_sha1="c" * 40,
            expected_gpus=2,
            deployment="agg",
        ),
    )
    dispatch_prompt = build_executor_prompt(
        workspace=ws,
        decision_path=ws / "tasks" / "executor" / "decisions" / "d1.yaml",
        mode="dispatch",
        ops_memory=ops,
        run_request=dev_req,
        run_request_path=ws / "tasks" / "opt-kern" / "dev_jobs" / "ut" / "run_request.json",
    )
    assert "Dispatch Execution Protocol (`dev_job` — 0-Token Suspension)" in dispatch_prompt
    assert "pytest -q tests/test_moe.py" in dispatch_prompt
    assert "decision: JOB_SUBMITTED" in dispatch_prompt

    stall_prompt = build_executor_prompt(
        workspace=ws,
        decision_path=ws / "tasks" / "executor" / "decisions" / "i1.yaml",
        mode="incident",
        ops_memory=ops,
        incidents=[
            {
                "kind": "WAITING_JOB_STALL_CHECK",
                "task_id": "opt-kern",
                "job_id": "dev-opt-kern-a1b2c3",
                "site_id": "site-a",
                "stall_reason": "pending_queue_starved",
                "elapsed_s": 1200,
            }
        ],
    )
    assert "WAITING_JOB_STALL_CHECK" in stall_prompt
    assert "Stalled Waiting-Job Self-Healing Protocol" in stall_prompt
    assert "rebound_jobs" in stall_prompt
    assert "requeue_tasks" in stall_prompt


def test_executor_system_prompt_and_turn_prompt_bundle(tmp_path: Path) -> None:
    """Executor renders strict TCB red lines and builds an ops_memory-backed turn prompt."""
    from agent_flow.workflows.perf_optimize_v2.execution.ops_memory import OpsMemoryStore

    repo = tmp_path / "repo"
    repo.mkdir()
    ws = tmp_path / "ws"
    ws.mkdir()
    spec = _make_task_spec(repo)

    sys_prompt = render_role_system_prompt("executor", spec, ws)
    assert "You are the **Executor**" in sys_prompt
    assert "Four-Branch Separation of Powers" in sys_prompt
    assert "Zero-Trust TCB" in sys_prompt
    assert "canonical_serving_config.yaml" in sys_prompt
    assert "Eval Harness" in sys_prompt
    assert "BenchReceipt" in sys_prompt
    assert "NEED_AB_SANITY" in sys_prompt
    assert "JOB_SUBMITTED" in sys_prompt
    assert "OPS_ACTION_APPLIED" in sys_prompt
    assert "INFRA_RESOLVED" in sys_prompt
    assert "INFRA_ESCALATE" in sys_prompt
    assert "distilled_single_node_spool" in sys_prompt
    assert "distilled_nvl72_gang_py_rsh" in sys_prompt
    assert "distilled_multistep_broker" in sys_prompt
    assert "distilled_multistep_slurm" in sys_prompt
    assert str((ws / "ops_memory").resolve()) in sys_prompt
    assert "## Fast-Turn Operational Discipline" in sys_prompt
    assert "Strict Time Budget" in sys_prompt
    assert "8m" in sys_prompt and "10m" in sys_prompt
    assert "NEVER `sleep` or poll" in sys_prompt
    assert "NEVER grep or explore `agent-flow/`" in sys_prompt
    assert "reference_recipes/README.md" in sys_prompt
    assert "Batch Cluster Calls" in sys_prompt

    ops_store = OpsMemoryStore(ws / "ops_memory")
    ops_store.quarantine_node("site-a", "gpu-node-04", reason="Xid 79", ttl_s=7200.0)
    ops_store.record_quirk(
        "site-a",
        "triton_local_tmp",
        symptom="Errno 521 on shared cache",
        mitigation="Pin TRITON_CACHE_DIR under /tmp",
        env_patch={"TRITON_CACHE_DIR": "/tmp/triton"},
    )
    ops_store.update_site_health(
        "site-a",
        status="degraded",
        reason="1 quarantined node",
        avg_queue_s=45.0,
        recent_failures=1,
    )

    blocked = PerfTask(
        id="opt-moe-1",
        kind="optimize",
        goal="Optimize MoE dispatch overlap",
        status="pending",
        pool="bench",
        gpus=8,
    )
    turn_prompt = build_executor_prompt(
        workspace=ws,
        decision_path=ws / "tasks" / "ops-001" / "decisions" / "executor-a1-001.yaml",
        ops_memory=ops_store,
        incidents=[
            {
                "blame": "INFRA_FAULT",
                "site_id": "site-a",
                "task_id": "opt-moe-1",
                "stage_reached": "startup",
                "rc": 137,
                "reason": "GPU Xid 79 during NCCL init",
                "stderr_tail": "NVRM: Xid 79, GPU has fallen off the bus",
                "log_path": "/shared/logs/job-99.log",
            }
        ],
        blocked_tasks=[blocked],
        run_request={
            "run_id": "run-99",
            "task_id": "opt-moe-1",
            "exec_recipe_id": "distilled_nvl72_gang_py_rsh",
            "expected_gpus": 8,
        },
        extra_notes=["Verify peer site queue depth before failover."],
    )

    assert "# Executor Operations Turn" in turn_prompt
    assert "## Structured RunRequest (Frozen TCB Contract)" in turn_prompt
    assert "run_id: run-99" in turn_prompt
    assert "## Infrastructure Incidents & Fault Events" in turn_prompt
    assert "GPU Xid 79 during NCCL init" in turn_prompt
    assert "## Blocked / Impacted Tasks" in turn_prompt
    assert "`opt-moe-1`" in turn_prompt
    assert "## Site Health & Active Exclusions" in turn_prompt
    assert "`gpu-node-04`" in turn_prompt
    assert "## Available Distilled Python Execution Recipes" in turn_prompt
    assert "distilled_single_node_spool" in turn_prompt
    assert "distilled_nvl72_gang_py_rsh" in turn_prompt
    assert "distilled_multistep_broker" in turn_prompt
    assert "distilled_multistep_slurm" in turn_prompt
    assert "## Persistent Operations Memory (`ops_memory/`)" in turn_prompt
    assert "triton_local_tmp" in turn_prompt
    assert "executor-a1-001.yaml" in turn_prompt
    assert "## Fast-Turn Operational Discipline" in turn_prompt
    assert "Strict Time Budget" in turn_prompt
    assert "NEVER `sleep` or poll" in turn_prompt
    assert "NEVER grep or explore `agent-flow/`" in turn_prompt
    assert "reference_recipes/README.md" in turn_prompt
    assert "Batch Cluster Calls" in turn_prompt

    # Dispatch mode renders RunRequest, site configs, cluster skills, reference_recipes_dir, and JOB_SUBMITTED rules.
    dispatch_prompt = build_executor_prompt(
        workspace=ws,
        decision_path=ws / "tasks" / "executor" / "decisions" / "executor-a1-002.yaml",
        mode="dispatch",
        ops_memory=ops_store,
        run_request={
            "request_id": "bench-opt-moe-1",
            "task_id": "opt-moe-1",
            "phase": "bench",
            "out_dir": str(ws / "tasks" / "opt-moe-1" / "bench"),
            "executor_job_path": str(ws / "tasks" / "opt-moe-1" / "bench" / "executor_job.json"),
        },
        run_request_path=ws / "tasks" / "opt-moe-1" / "bench" / "run_request.json",
        site_config_paths=[tmp_path / "site_a.yaml"],
        cluster_skills=["cluster-a-workflow"],
        reference_recipes_dir=tmp_path / "reference_recipes",
    )
    assert "Mode: `dispatch" in dispatch_prompt
    assert "## Fast-Turn Operational Discipline" in dispatch_prompt
    assert "Strict Time Budget" in dispatch_prompt
    assert "8m" in dispatch_prompt and "480s" in dispatch_prompt
    assert "NEVER `sleep` or poll" in dispatch_prompt
    assert "NEVER grep or explore `agent-flow/`" in dispatch_prompt
    assert "reference_recipes/README.md" in dispatch_prompt
    assert "Batch Cluster Calls" in dispatch_prompt
    assert "## Dispatch Execution Protocol (0-Token Suspension)" in dispatch_prompt
    assert "JOB_SUBMITTED" in dispatch_prompt
    assert "run_request.json" in dispatch_prompt
    assert "executor_job.json" in dispatch_prompt
    assert "site_a.yaml" in dispatch_prompt
    assert "cluster-a-workflow" in dispatch_prompt
    assert "reference_recipes" in dispatch_prompt


def test_build_planner_prompt_bounds_large_graph_and_falsified(tmp_path: Path) -> None:
    """Large graphs compress terminal tasks in planner prompts while keeping active tasks inline."""
    ws = tmp_path / "ws"
    ws.mkdir()
    BlackboardStore(ws)

    tasks: list[PerfTask] = []
    for i in range(60):
        tasks.append(
            PerfTask(
                id=f"scout-old-{i:03d}",
                kind="frontier_scout",
                goal=f"Historical scout {i} " + ("x" * 180),
                status="done",
                pool="bench",
                gpus=4,
            )
        )
    tasks.append(
        PerfTask(
            id="opt-active-001",
            kind="optimize",
            goal="Active optimization task that must remain inline in full YAML",
            status="waiting_job",
            waiting_job_id="ab-opt-active-001-abcdef",
            pool="bench",
            gpus=8,
            priority="required",
        )
    )
    tasks.append(
        PerfTask(
            id="opt-pending-002",
            kind="optimize",
            goal="Pending optimization task",
            status="pending",
            depends_on=["scout-old-059"],
            pool="dev",
            gpus=4,
        )
    )
    graph = PerfGraph(tasks=tasks)
    turn = PlannerTurn(
        events=[],
        graph=graph,
        frontier=FrontierState(version=5, points=[]),
        refusals=[],
        resources={"max_parallel": 10},
        e2e_reconcile_owed=0,
    )
    long_falsified = [
        {
            "hypothesis_id": f"hyp-{i}",
            "task_id": f"opt-fail-{i}",
            "summary": f"Long failure explanation {i}: " + ("detail " * 200),
            "evidence": {"delta": -0.05},
        }
        for i in range(5)
    ]

    prompt = build_planner_prompt(
        turn,
        workspace=ws,
        decision_path=ws / "tasks" / "planner" / "decisions" / "planner-a1-001.yaml",
        proposed_graph_path=ws / "tasks" / "planner" / "proposed" / "graph-001.yaml",
        ledger=AttributionLedger(),
        falsified=long_falsified,
    )

    assert "Active (non-terminal) tasks YAML (`2` task(s))" in prompt
    assert "opt-active-001" in prompt
    assert "opt-pending-002" in prompt
    assert "ab-opt-active-001-abcdef" in prompt
    assert f"`{ws / 'graph.yaml'}`" in prompt
    assert "Omitted 20 older terminal task(s)" in prompt
    # Old terminal task goals must NOT be dumped verbatim in the YAML block.
    assert "Historical scout 000" not in prompt
    assert "Historical scout 0 " not in prompt
    # Falsified summaries are truncated cleanly.
    assert len(prompt) < 25_000


def test_gate_h2_optimizer_and_challenger_prompts_and_autonomy_passthrough(tmp_path: Path) -> None:
    """Optimizer forbids duplicating shared code; Challenger receives effective autonomy & calibration."""
    repo = tmp_path / "repo"
    repo.mkdir()
    ws = tmp_path / "ws"
    spec = _make_task_spec(repo)

    prompts_unatt = build_system_prompts(spec, ws, autonomy="unattended")
    opt_prompt = prompts_unatt["optimizer"]
    assert "never duplicate shared code or apply brittle monkey-patches" in opt_prompt
    assert "approval_required_paths" in opt_prompt
    assert "opt-in/guarded" in opt_prompt

    ch_unatt = prompts_unatt["challenger"]
    assert "Autonomy mode: `unattended`" in ch_unatt
    assert "never emit `ESCALATE_HUMAN` reflexively" in ch_unatt
    assert "`REJECT`" in ch_unatt
    assert "`REVISE`" in ch_unatt

    ch_sup = render_role_system_prompt("challenger", spec, ws, autonomy="supervised")
    assert "Autonomy mode: `supervised`" in ch_sup

    turn_prompt = build_challenger_prompt(
        target_id="opt-shared",
        reason="Candidate touches approval_required_paths (Gate H2): tensorrt_llm/_torch/pyexecutor/x.py",
        workspace=ws,
        decision_path=ws / "dec.yaml",
        gate_trigger="Gate H2",
        autonomy="unattended",
    )
    assert "- Autonomy mode: `unattended`" in turn_prompt
    assert "- Human gate context: `Gate H2`" in turn_prompt


def test_planner_and_challenger_prompts_for_l2_milestone_coverage_floor(tmp_path: Path) -> None:
    """Cut 2 & 4: Planner receives coarse coverage floor & config guidance; Challenger reviews semantics."""
    repo = tmp_path / "repo"
    repo.mkdir()
    ws = tmp_path / "ws"
    spec = _make_task_spec(repo)

    prompts = build_system_prompts(spec, ws, autonomy="unattended")
    assert "serving_config" in prompts["planner"]
    assert "disagg_spec" in prompts["planner"]
    assert "minimal set" in prompts["planner"]
    assert "runtime_coverage" in prompts["challenger"]
    assert "INCONCLUSIVE" in prompts["challenger"]

    turn = PlannerTurn(
        events=[],
        graph=PerfGraph(tasks=[]),
        frontier=FrontierState(),
        resources={"free_gpus": 16},
        e2e_reconcile_owed=2,
        max_parallel=4,
        free_gpus=16,
    )
    planner_turn = build_planner_prompt(
        turn,
        workspace=ws,
        decision_path=ws / "dec.yaml",
        proposed_graph_path=ws / "graph.yaml",
        milestone_coverage_floor={
            "require_agg": True,
            "require_disagg": True,
            "require_disk_tier": True,
            "required_legs": ["agg", "disagg", "disk_tier"],
            "reasons": ["provisional batch touches shared core and active frontier has Disagg"],
        },
    )
    assert "Required L2 Milestone Coverage Floor" in planner_turn
    assert "Agg" in planner_turn and "Disagg" in planner_turn and "Disk Tier" in planner_turn
    assert "minimal representative set" in planner_turn
