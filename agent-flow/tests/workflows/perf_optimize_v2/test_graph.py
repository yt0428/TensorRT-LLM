# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU unit tests for perf_optimize_v2 graph, blackboard, and serial integration."""

from __future__ import annotations

import subprocess
from pathlib import Path

from agent_flow.workflows.perf_optimize_v2.run.blackboard import (
    BlackboardStore,
    FalsifiedEntry,
    FrontierState,
    OperatingPoint,
)
from agent_flow.workflows.perf_optimize_v2.run.graph import (
    PerfGraph,
    PerfTask,
    apply_revision,
    find_cycle,
    next_to_start,
    ready_tasks,
    tasks_conflict,
    validate_graph,
)
from agent_flow.workflows.perf_optimize_v2.run.integration import (
    PerfIntegration,
    PreIntegrateGateResult,
)
from agent_flow.workflows.perf_optimize_v2.spec.task_schema import CodePolicySpec


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def _init_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q")
    _git(path, "config", "user.name", "Test Engineer")
    _git(path, "config", "user.email", "test@nvidia.com")
    _git(path, "config", "commit.gpgsign", "false")
    (path / "tensorrt_llm").mkdir()
    (path / "tensorrt_llm" / "kernel.py").write_text("line1\nline2\n", encoding="utf-8")
    (path / "tensorrt_llm" / "other.py").write_text("x = 1\n", encoding="utf-8")
    _git(path, "add", "-A")
    _git(path, "commit", "-s", "-m", "initial commit")
    return path


# --------------------------------------------------------------- graph tests
def test_parallel_tasks_touching_same_file_do_not_conflict() -> None:
    t1 = PerfTask(
        id="opt-a",
        kind="optimize",
        goal="fuse epilogue",
        touches=["tensorrt_llm/_torch/modules/fused_moe.py"],
        gpus=1,
    )
    t2 = PerfTask(
        id="opt-b",
        kind="optimize",
        goal="reduce host sync",
        touches=["tensorrt_llm/_torch/modules/fused_moe.py"],
        gpus=1,
    )
    assert tasks_conflict(t1, t2) is False

    graph = PerfGraph(tasks=[t1, t2])
    assert validate_graph(graph) == []
    chosen = next_to_start(graph, free_gpus=4)
    assert [t.id for t in chosen] == ["opt-a", "opt-b"]


def test_exclusive_task_serializes_execution_and_drains_queue() -> None:
    running = PerfTask(id="t-run", kind="optimize", goal="work", status="running", gpus=1)
    excl = PerfTask(
        id="t-rebuild",
        kind="optimize",
        goal="native C++ rebuild",
        exclusive=True,
        est_minutes=120,
        gpus=1,
    )
    other = PerfTask(id="t-other", kind="optimize", goal="small tweak", est_minutes=10, gpus=1)
    graph = PerfGraph(tasks=[running, excl, other])

    # Because t-rebuild has longer critical path and is exclusive, it blocks t-other until t-run finishes.
    assert tasks_conflict(running, excl) is True
    assert next_to_start(graph, free_gpus=8) == []

    # Once t-run finishes, t-rebuild runs alone (t-other must wait).
    running.status = "done"
    chosen = next_to_start(graph, free_gpus=8)
    assert [t.id for t in chosen] == ["t-rebuild"]


def test_hard_soft_dependencies_and_cycle_detection(tmp_path: Path) -> None:
    scout = PerfTask(
        id="scout", kind="frontier_scout", goal="map frontier", notify_planner="on_done"
    )
    opt = PerfTask(id="opt1", kind="optimize", goal="opt", depends_on=["scout"])
    soft = PerfTask(id="opt2", kind="optimize", goal="opt2", depends_on_soft=["opt1"])
    graph = PerfGraph(tasks=[scout, opt, soft])

    assert validate_graph(graph) == []
    assert [t.id for t in ready_tasks(graph)] == ["scout"]

    scout.status = "done"
    assert [t.id for t in ready_tasks(graph)] == ["opt1"]

    # Soft dependent starts as soon as opt1 enters running or waiting_job.
    opt.status = "waiting_job"
    opt.waiting_job_id = "j-1"
    assert [t.id for t in ready_tasks(graph)] == ["opt2"]

    # Round-trip save/load preserves waiting_job metadata and notify_planner.
    saved = graph.save(tmp_path / "graph.yaml")
    reloaded = PerfGraph.load(saved)
    assert reloaded.by_id()["scout"].notify_planner == "on_done"
    assert reloaded.by_id()["opt1"].status == "waiting_job"
    assert reloaded.by_id()["opt1"].waiting_job_id == "j-1"

    # Cycle across hard + soft dependencies is rejected.
    cyclic = PerfGraph(
        tasks=[
            PerfTask(id="a", kind="optimize", goal="a", depends_on=["b"]),
            PerfTask(id="b", kind="optimize", goal="b", depends_on_soft=["a"]),
        ]
    )
    assert find_cycle(cyclic.by_id()) != []
    errors = validate_graph(cyclic)
    assert any("dependency cycle" in e for e in errors)


def test_apply_revision_protects_running_waiting_job_and_attempt_cap() -> None:
    current = PerfGraph(
        tasks=[
            PerfTask(id="t-run", kind="optimize", goal="in flight", status="running"),
            PerfTask(
                id="t-wait",
                kind="optimize",
                goal="waiting gpu job",
                status="waiting_job",
                waiting_job_id="job-99",
                waiting_spool="/tmp/spool",
                fork_from="sess-99",
                resume_hint="read metrics.json",
            ),
            PerfTask(
                id="t-fail", kind="optimize", goal="failed twice", status="failed", attempts=2
            ),
        ]
    )

    # Proposal omits t-run and tries to overwrite t-wait -> pending, plus retries t-fail and adds t-new marked done.
    proposed = PerfGraph(
        tasks=[
            PerfTask(id="t-wait", kind="optimize", goal="waiting gpu job", status="pending"),
            PerfTask(id="t-fail", kind="optimize", goal="retry", status="pending"),
            PerfTask(id="t-new", kind="prescreen", goal="sim", status="done"),
        ]
    )
    adopted, errors = apply_revision(current, proposed, "retry failed and add sim", max_attempts=3)
    assert errors == []
    by_id = adopted.by_id()
    # Dropped running task is preserved.
    assert "t-run" in by_id and by_id["t-run"].status == "running"
    # Waiting job status & async metadata are preserved.
    assert by_id["t-wait"].status == "waiting_job"
    assert by_id["t-wait"].waiting_job_id == "job-99"
    assert by_id["t-wait"].fork_from == "sess-99"
    # Failed -> pending retry increments attempts to 3.
    assert by_id["t-fail"].status == "pending"
    assert by_id["t-fail"].attempts == 3
    # New task cannot be injected as 'done'.
    assert by_id["t-new"].status == "pending"

    # Once t-fail fails at attempt 3 (with 0 unstarted attempts), further retry is refused!
    by_id["t-fail"].status = "failed"
    retry_over = PerfGraph(
        tasks=[PerfTask(id="t-fail", kind="optimize", goal="retry again", status="pending")]
    )
    unchanged, refuse_errors = apply_revision(adopted, retry_over, "retry 4th time", max_attempts=3)
    assert unchanged is adopted
    assert any("exhausted 3 attempt" in e for e in refuse_errors)

    # If attempt 2 was an uncounted environment failure (not_started_attempts), retry IS allowed!
    allowed, ok_errors = apply_revision(
        adopted,
        retry_over,
        "retry with unstarted credit",
        not_started_attempts={"t-fail": [2]},
        max_attempts=3,
    )
    assert ok_errors == []
    assert allowed.by_id()["t-fail"].attempts == 4


# ----------------------------------------------------------- blackboard tests
def test_blackboard_store_atomic_io_and_pareto_frontier(tmp_path: Path) -> None:
    store = BlackboardStore(tmp_path)
    frontier = FrontierState(commit_sha="abc123")
    frontier.upsert_point(
        OperatingPoint(
            id="p1",
            regime="ULL",
            deployment="agg",
            topology="tp8",
            gpus=8,
            concurrency=1,
            config_hash="h1",
            x_value=500.0,
            y_value=100.0,
            status="verified",
        )
    )
    frontier.upsert_point(
        OperatingPoint(
            id="p2",
            regime="mid",
            deployment="agg",
            topology="tp8",
            gpus=8,
            concurrency=32,
            config_hash="h2",
            x_value=200.0,
            y_value=400.0,
            status="verified",
        )
    )
    # Dominated by p2 (both lower x and lower y).
    frontier.upsert_point(
        OperatingPoint(
            id="p3",
            regime="mid",
            deployment="agg",
            topology="tp8",
            gpus=8,
            concurrency=16,
            config_hash="h3",
            x_value=180.0,
            y_value=300.0,
            status="candidate",
        )
    )
    front_ids = frontier.recompute_pareto_front()
    assert front_ids == ["p2", "p1"]

    store.save_frontier(frontier, bump_version=True)
    reloaded = store.load_frontier()
    assert reloaded.version == 2
    assert reloaded.pareto_front_ids == ["p2", "p1"]

    store.save_ledger(
        {
            "items": [
                {"id": "opt1", "status": "provisional", "e2e_reconcile_owed": True},
                {"id": "opt2", "status": "verified", "e2e_reconcile_owed": False},
            ]
        }
    )
    assert store.provisional_owed_count() == 1

    store.append_falsified(
        FalsifiedEntry(hypothesis_id="h-cuda-graph", task_id="opt-bad", summary="regressed ITL")
    )
    assert len(store.load_falsified()) == 1
    store.record_task_artifact("opt1", kind="optimize", status="done", paths=["a.json"])
    assert "opt1" in store.load_index()["tasks"]
    store.append_pitfall("Avoid os.environ inside decode step")
    assert "os.environ" in store.read_pitfalls()


# ---------------------------------------------------------- integration tests
def test_perf_integration_enforces_gate_dco_rebase_and_conflict_cap(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    ws = tmp_path / "ws"
    policy = CodePolicySpec(
        auto_allowed_paths=("tensorrt_llm/",),
        approval_required_paths=("tensorrt_llm/core/",),
        denied_paths=("tensorrt_llm/secret/",),
    )

    # 1. Zero-evidence merge is refused when require_gate=True and no gate callback is supplied.
    no_gate = PerfIntegration(
        repo, ws, code_policy=policy, pre_integrate_gate=None, require_gate=True
    )
    tree_a = no_gate.open("task-a")
    (tree_a / "tensorrt_llm" / "other.py").write_text("x = 2\n", encoding="utf-8")
    _git(tree_a, "add", "tensorrt_llm/other.py")
    _git(tree_a, "commit", "-s", "-m", "update other")
    refused = no_gate.integrate("task-a")
    assert refused.merged is False
    assert refused.gate_rejected is True
    assert "0-evidence" in refused.detail

    # 2. Gate callback returning pass integrates cleanly via rebase --ff-only.
    gate_calls: list[str] = []

    def pass_gate(task_id: str, tree: Path, base: str, branch: str) -> PreIntegrateGateResult:
        gate_calls.append(task_id)
        return PreIntegrateGateResult(passed=True, evidence_tier="tier1", receipt_id="r-1")

    integrator = PerfIntegration(
        repo, ws, code_policy=policy, pre_integrate_gate=pass_gate, max_rebase_retries=2
    )
    ok = integrator.integrate("task-a")
    assert ok.merged is True
    assert ok.commits == 1
    assert gate_calls == ["task-a"]
    assert (repo / "tensorrt_llm" / "other.py").read_text(encoding="utf-8") == "x = 2\n"

    # Idempotent re-integration returns merged=True with 0 commits.
    again = integrator.integrate("task-a")
    assert again.merged is True and again.commits == 0

    # 3. Missing DCO Signed-off-by is rejected.
    tree_nodco = integrator.open("task-nodco")
    (tree_nodco / "tensorrt_llm" / "nodco.py").write_text("y = 1\n", encoding="utf-8")
    _git(tree_nodco, "add", "tensorrt_llm/nodco.py")
    _git(tree_nodco, "commit", "-m", "unsigned commit")
    nodco_res = integrator.integrate("task-nodco")
    assert nodco_res.merged is False
    assert nodco_res.gate_rejected is True
    assert "Signed-off-by" in nodco_res.detail

    # 4. Rebase conflict increments conflict counter and exhausts past max_rebase_retries=2.
    tree_c1 = integrator.open("task-c1")
    tree_c2 = integrator.open("task-c2")
    (tree_c1 / "tensorrt_llm" / "kernel.py").write_text("from c1\nline2\n", encoding="utf-8")
    _git(tree_c1, "add", "tensorrt_llm/kernel.py")
    _git(tree_c1, "commit", "-s", "-m", "c1 edit")
    assert integrator.integrate("task-c1").merged is True

    (tree_c2 / "tensorrt_llm" / "kernel.py").write_text("from c2\nline2\n", encoding="utf-8")
    _git(tree_c2, "add", "tensorrt_llm/kernel.py")
    _git(tree_c2, "commit", "-s", "-m", "c2 conflicting edit")

    res1 = integrator.integrate("task-c2")
    assert res1.merged is False
    assert "tensorrt_llm/kernel.py" in res1.conflicts
    assert res1.repairable is True and res1.conflict_retries_exhausted is False

    res2 = integrator.integrate("task-c2")
    assert res2.conflict_retries_exhausted is False

    res3 = integrator.integrate("task-c2")
    assert res3.conflict_retries_exhausted is True
    assert res3.repairable is False
    assert integrator.conflict_count("task-c2") == 3
