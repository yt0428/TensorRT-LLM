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
    compute_blocker_summary,
    find_cycle,
    next_to_start,
    ready_tasks,
    tasks_conflict,
    unmet_soft_deps_count,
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
    # Hard dep blocks opt1 while scout is pending; depends_on_soft does NOT block opt2,
    # and scout (0 unmet soft deps) ranks ahead of opt2 (1 unmet soft dep).
    assert [t.id for t in ready_tasks(graph)] == ["scout", "opt2"]

    scout.status = "done"
    # Once scout is done, opt1 (0 unmet soft deps) ranks ahead of opt2 (1 unmet soft dep).
    assert [t.id for t in ready_tasks(graph)] == ["opt1", "opt2"]

    # Once opt1 starts (waiting_job), opt2 remains ready.
    opt.status = "waiting_job"
    opt.waiting_job_id = "j-1"
    assert [t.id for t in ready_tasks(graph)] == ["opt2"]

    # Round-trip save/load preserves waiting_job metadata and notify_planner.
    saved = graph.save(tmp_path / "graph.yaml")
    reloaded = PerfGraph.load(saved)
    assert reloaded.by_id()["scout"].notify_planner == "on_done"
    assert reloaded.by_id()["opt1"].status == "waiting_job"
    assert reloaded.by_id()["opt1"].waiting_job_id == "j-1"

    # Cycle across hard + soft dependencies is rejected, as is hard+soft overlap or unknown soft dep.
    cyclic = PerfGraph(
        tasks=[
            PerfTask(id="a", kind="optimize", goal="a", depends_on=["b"]),
            PerfTask(id="b", kind="optimize", goal="b", depends_on_soft=["a"]),
        ]
    )
    assert find_cycle(cyclic.by_id()) != []
    errors = validate_graph(cyclic)
    assert any("dependency cycle" in e for e in errors)

    overlap = PerfGraph(
        tasks=[
            PerfTask(id="a", kind="optimize", goal="a"),
            PerfTask(
                id="b",
                kind="optimize",
                goal="b",
                depends_on=["a"],
                depends_on_soft=["a", "missing"],
            ),
        ]
    )
    overlap_errors = validate_graph(overlap)
    assert any("both 'depends_on' and 'depends_on_soft'" in e for e in overlap_errors)
    assert any("unknown task 'missing'" in e for e in overlap_errors)


def test_depends_on_soft_nonblocking_priority_and_parallel_dispatch() -> None:
    """depends_on_soft never blocks pending tasks, ranks fewer unmet soft deps first, and dispatches in parallel."""
    root = PerfTask(id="root", kind="frontier_scout", goal="root", status="running", gpus=1)
    blocked_parent = PerfTask(
        id="parent", kind="optimize", goal="hard blocked", depends_on=["root"], gpus=1
    )
    # Listed first with much larger est_minutes, yet has 1 unmet pending soft dep.
    soft_heavy = PerfTask(
        id="soft-heavy",
        kind="optimize",
        goal="prefers parent",
        depends_on_soft=["parent"],
        est_minutes=120,
        gpus=1,
    )
    soft_running = PerfTask(
        id="soft-running",
        kind="optimize",
        goal="prefers running root",
        depends_on_soft=["root"],
        est_minutes=90,
        gpus=1,
    )
    indep_light = PerfTask(
        id="indep-light",
        kind="optimize",
        goal="independent work",
        est_minutes=10,
        gpus=1,
    )
    graph = PerfGraph(tasks=[root, blocked_parent, soft_heavy, soft_running, indep_light])
    tasks_by_id = graph.by_id()

    assert unmet_soft_deps_count(indep_light, tasks_by_id) == 0
    assert unmet_soft_deps_count(soft_running, tasks_by_id) == 1
    assert unmet_soft_deps_count(soft_heavy, tasks_by_id) == 1

    # All three hard-ready tasks are eligible; ordering favors 0 unmet -> started soft dep -> pending soft dep.
    assert [t.id for t in ready_tasks(graph)] == ["indep-light", "soft-running", "soft-heavy"]

    # Tight capacity (1 free GPU): independent task with 0 unmet soft deps runs first.
    assert [t.id for t in next_to_start(graph, free_gpus=1)] == ["indep-light"]

    # Ample capacity (3 free GPUs): all three dispatch concurrently in priority order.
    assert [t.id for t in next_to_start(graph, free_gpus=3)] == [
        "indep-light",
        "soft-running",
        "soft-heavy",
    ]

    # Once root finishes, parent unblocks (path=150) and soft-running drops to 0 unmet soft deps
    # (est_minutes=90), both outranking indep-light (est_minutes=10).
    root.status = "done"
    assert unmet_soft_deps_count(soft_running, graph.by_id()) == 0
    assert [t.id for t in next_to_start(graph, free_gpus=2)] == ["parent", "soft-running"]

    # Once parent finishes too, soft-heavy drops to 0 unmet soft deps and ranks first (est_minutes=120).
    blocked_parent.status = "done"
    assert unmet_soft_deps_count(soft_heavy, graph.by_id()) == 0
    assert [t.id for t in next_to_start(graph, free_gpus=1)] == ["soft-heavy"]


def test_compute_blocker_summary_counts_direct_transitive_diamond_and_ignores_soft() -> None:
    """compute_blocker_summary accurately counts unique direct + transitive pending dependents."""
    graph = PerfGraph(
        tasks=[
            PerfTask(id="done-base", kind="frontier_scout", goal="done", status="done"),
            PerfTask(
                id="blocker-root",
                kind="profile_capture",
                goal="active root",
                status="running",
                depends_on=["done-base"],
            ),
            PerfTask(id="solo-active", kind="optimize", goal="no dependents", status="running"),
            PerfTask(
                id="mid-a",
                kind="optimize",
                goal="mid a",
                depends_on=["blocker-root"],
            ),
            PerfTask(
                id="mid-b",
                kind="optimize",
                goal="mid b",
                depends_on=["blocker-root"],
            ),
            PerfTask(
                id="diamond-leaf",
                kind="verify_and_land",
                goal="joins mid-a and mid-b",
                depends_on=["mid-a", "mid-b"],
            ),
            PerfTask(
                id="tail-a",
                kind="postmortem",
                goal="follows mid-a",
                depends_on=["mid-a"],
            ),
            PerfTask(
                id="soft-only",
                kind="optimize",
                goal="non-blocking soft dependent",
                depends_on_soft=["blocker-root"],
            ),
        ]
    )

    summary = compute_blocker_summary(graph)
    assert summary == [
        {
            "blocker_id": "blocker-root",
            "status": "running",
            "direct_blocked": ["mid-a", "mid-b"],
            "total_blocked": 4,
        },
        {
            "blocker_id": "mid-a",
            "status": "pending",
            "direct_blocked": ["diamond-leaf", "tail-a"],
            "total_blocked": 2,
        },
        {
            "blocker_id": "mid-b",
            "status": "pending",
            "direct_blocked": ["diamond-leaf"],
            "total_blocked": 1,
        },
    ]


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

    # Conflict count persists across a fresh PerfIntegration instance.
    integrator_restarted = PerfIntegration(
        repo, ws, code_policy=policy, pre_integrate_gate=pass_gate, max_rebase_retries=2
    )
    assert integrator_restarted.conflict_count("task-c2") == 3


def test_validate_graph_rejects_unknown_task_tags() -> None:
    from agent_flow.workflows.perf_optimize_v2.run.graph import VALID_TAGS

    ok_graph = PerfGraph(
        tasks=[
            PerfTask(id="opt-ok", kind="optimize", goal="tune host", tags=["host", "kernel"]),
            PerfTask(id="pm-ok", kind="postmortem", goal="analyze fail", tags=["postmortem"]),
        ]
    )
    assert validate_graph(ok_graph) == []

    bad_graph = PerfGraph(
        tasks=[
            PerfTask(
                id="opt-bad-tag",
                kind="optimize",
                goal="unknown tag should be rejected at graph admission",
                tags=["host_runtime", "kernel"],
            )
        ]
    )
    errors = validate_graph(bad_graph)
    assert len(errors) == 1
    assert "host_runtime" in errors[0]
    for valid_tag in VALID_TAGS:
        assert valid_tag in errors[0]


def test_blackboard_deep_merge_index_land_status_and_thread_safety(tmp_path: Path) -> None:
    import threading

    store = BlackboardStore(tmp_path)

    # 1. provisional_owed_count honors land_status="provisional" even when e2e_reconcile_owed omitted.
    store.save_ledger({"items": [{"item_id": "i1", "land_status": "provisional"}]})
    assert store.provisional_owed_count() == 1

    # 2. record_task_artifact deep-merges existing fields without clobbering last_session_id/turns_dir.
    store.save_index(
        {
            "tasks": {
                "opt-1": {
                    "kind": "optimize",
                    "status": "answered",
                    "turns_dir": "/ws/tasks/opt-1/turns",
                    "last_session_id": "devin-sess-99",
                    "paths": ["turn1/outcome.json", "turn1/result.md"],
                    "artifacts": ["art1.json"],
                }
            }
        }
    )
    store.record_task_artifact(
        "opt-1",
        kind="optimize",
        status="done",
        paths=["turn1/result.md", "receipts/opt-1.json"],
        artifacts=["art2.json"],
        summary="verified win",
    )
    entry = store.load_index()["tasks"]["opt-1"]
    assert entry["last_session_id"] == "devin-sess-99"
    assert entry["turns_dir"] == "/ws/tasks/opt-1/turns"
    assert entry["status"] == "done"
    assert entry["summary"] == "verified win"
    assert entry["paths"] == ["turn1/outcome.json", "turn1/result.md", "receipts/opt-1.json"]
    assert entry["artifacts"] == ["art1.json", "art2.json"]

    # 3. Concurrent writes from multiple threads suffer zero lost updates.
    errors: list[Exception] = []

    def _worker(idx: int) -> None:
        try:
            store.record_task_artifact(
                f"t-{idx}",
                kind="optimize",
                status="done",
                paths=[f"p-{idx}.json"],
                summary=f"done-{idx}",
            )
            store.upsert_point(
                OperatingPoint(
                    id=f"pt-{idx}",
                    regime="mid",
                    deployment="agg",
                    topology="tp4",
                    gpus=4,
                    concurrency=idx + 1,
                    config_hash=f"h-{idx}",
                    x_value=float(100 + idx),
                    y_value=float(1000 + idx),
                    status="verified",
                ),
                bump_version=True,
            )
            store.append_falsified(
                FalsifiedEntry(hypothesis_id=f"hyp-{idx}", task_id=f"t-{idx}", summary="nope")
            )
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert errors == []
    idx_tasks = store.load_index()["tasks"]
    for i in range(16):
        assert f"t-{i}" in idx_tasks
    frontier = store.load_frontier()
    assert len(frontier.points) == 16
    assert len(store.load_falsified()) == 16


def test_default_pre_integrate_gate_rejects_worktree_and_forged_receipt_and_accepts_hmac(
    tmp_path: Path,
) -> None:
    from agent_flow.workflows.perf_optimize_v2.gates.receipt import (
        BenchReceipt,
        load_or_create_receipt_key,
        sign_receipt,
        write_receipt_json,
    )
    from agent_flow.workflows.perf_optimize_v2.run.integration import (
        make_default_pre_integrate_gate,
    )

    repo = _init_repo(tmp_path / "repo")
    ws = tmp_path / "ws"
    receipts_dir = ws / "receipts"
    receipts_dir.mkdir(parents=True)
    hmac_key = load_or_create_receipt_key(ws)
    policy = CodePolicySpec(auto_allowed_paths=("tensorrt_llm/",))

    # Branch reads a site-declared env var + standard RANK env var (must not false-positive).
    base_integrator = PerfIntegration(repo, ws, code_policy=policy, require_gate=False)
    tree = base_integrator.open("opt-hmac")
    (tree / "tensorrt_llm" / "other.py").write_text(
        "import os\n\n"
        '__all__ = ["get_cfg"]\n\n'
        "def get_cfg():\n"
        "    return os.environ.get('RANK'), os.environ.get('SITE_CUSTOM_FLAG')\n",
        encoding="utf-8",
    )
    _git(tree, "add", "tensorrt_llm/other.py")
    _git(tree, "commit", "-s", "-m", "read site and distributed env vars")
    tip_sha = _git(tree, "rev-parse", "HEAD")

    raw_receipt = BenchReceipt(
        receipt_id="rcpt-opt-hmac",
        tier="tier1_fast",
        commit_sha=tip_sha,
        scenario_sha1="scen-1",
        adapter_sha1="adap-1",
        hygiene_ok=True,
        gpu_used=True,
        provenance_ok=True,
        evidence_kind="single_arm_bench",
        verdict="WIN_FAST",
        logits_check_ok=True,
    )

    # 1. Receipt inside worker worktree (even inside auto_allowed_paths & HMAC-signed) MUST be rejected!
    wt_receipt = tree / "tensorrt_llm" / "bench_receipt.json"
    write_receipt_json(wt_receipt, sign_receipt(raw_receipt, hmac_key=hmac_key))
    wt_gate = make_default_pre_integrate_gate(
        expected_scenario_sha1="scen-1",
        expected_adapter_sha1="adap-1",
        receipt_locator=lambda _tid, t: t / "tensorrt_llm" / "bench_receipt.json",
        code_policy=policy,
        hmac_key=hmac_key,
        require_hmac=True,
        trusted_receipts_dir=receipts_dir,
        site_env_vars=("SITE_CUSTOM_FLAG",),
    )
    res_wt = PerfIntegration(repo, ws, code_policy=policy, pre_integrate_gate=wt_gate).integrate(
        "opt-hmac"
    )
    assert res_wt.merged is False
    assert "worktree" in res_wt.detail.lower() or "trusted" in res_wt.detail.lower()
    wt_receipt.unlink()

    # 2. Unkeyed (agent-forged) SHA-256 receipt inside receipts/ MUST be rejected under require_hmac=True!
    trusted_receipt = receipts_dir / "opt-hmac.json"
    write_receipt_json(trusted_receipt, sign_receipt(raw_receipt))
    trusted_gate = make_default_pre_integrate_gate(
        expected_scenario_sha1="scen-1",
        expected_adapter_sha1="adap-1",
        receipt_locator=lambda tid, _t: receipts_dir / f"{tid}.json",
        code_policy=policy,
        hmac_key=hmac_key,
        require_hmac=True,
        trusted_receipts_dir=receipts_dir,
        site_env_vars=("SITE_CUSTOM_FLAG",),
    )
    res_forged = PerfIntegration(
        repo, ws, code_policy=policy, pre_integrate_gate=trusted_gate
    ).integrate("opt-hmac")
    assert res_forged.merged is False
    assert "receipt" in res_forged.detail.lower()

    # 3. Genuine Python HMAC-signed receipt inside trusted_receipts_dir succeeds!
    write_receipt_json(trusted_receipt, sign_receipt(raw_receipt, hmac_key=hmac_key))
    res_ok = PerfIntegration(
        repo, ws, code_policy=policy, pre_integrate_gate=trusted_gate
    ).integrate("opt-hmac")
    assert res_ok.merged is True, res_ok.detail


def test_operating_point_from_dict_accepts_point_id_and_preserves_multiple_points() -> None:
    """O#7: OperatingPoint.from_dict() prefers 'id' and falls back to 'point_id' without clobbering."""
    p_explicit = OperatingPoint.from_dict(
        {"id": "explicit-pt", "point_id": "ignored-pt", "x_value": 100.0, "y_value": 50.0}
    )
    assert p_explicit.id == "explicit-pt"

    p_empty_id = OperatingPoint.from_dict(
        {"id": "", "point_id": "agg_tp4_c1", "x_value": 392.4, "y_value": 87.7}
    )
    assert p_empty_id.id == "agg_tp4_c1"

    frontier = FrontierState()
    for raw in (
        {
            "point_id": "agg_tp4_c1",
            "regime": "low_c",
            "gpus": 4,
            "concurrency": 1,
            "x_value": 392.4,
            "y_value": 87.7,
        },
        {
            "point_id": "agg_tp4_c4",
            "regime": "mid_c",
            "gpus": 4,
            "concurrency": 4,
            "x_value": 283.5,
            "y_value": 224.0,
        },
        {
            "point_id": "agg_tp4_c16",
            "regime": "high_c",
            "gpus": 4,
            "concurrency": 16,
            "x_value": 145.3,
            "y_value": 411.0,
        },
    ):
        frontier.upsert_point(OperatingPoint.from_dict(raw))

    assert [p.id for p in frontier.points] == ["agg_tp4_c1", "agg_tp4_c4", "agg_tp4_c16"]
    assert frontier.recompute_pareto_front() == ["agg_tp4_c16", "agg_tp4_c4", "agg_tp4_c1"]


def test_waiting_approval_status_roundtrip_and_apply_revision_protection(tmp_path: Path) -> None:
    from agent_flow.workflows.perf_optimize_v2.run.graph import STATUSES, TASK_STATUSES

    assert "waiting_approval" in STATUSES
    assert "waiting_approval" in TASK_STATUSES

    current = PerfGraph(
        tasks=[
            PerfTask(
                id="land-h2",
                kind="verify_and_land",
                goal="verify shared core patch",
                status="waiting_approval",
                waiting_approval_id="h2-land-h2-a1",
            ),
            PerfTask(
                id="land-h2-b",
                kind="verify_and_land",
                goal="second pending approval",
                status="waiting_approval",
                waiting_approval_id="h2-land-h2-b-a1",
            ),
            PerfTask(
                id="after-h2",
                kind="optimize",
                goal="follow up",
                depends_on=["land-h2"],
            ),
        ]
    )
    assert validate_graph(current) == []
    assert ready_tasks(current) == []

    # Round-trip save/load preserves waiting_approval and waiting_approval_id.
    saved = current.save(tmp_path / "graph.yaml")
    reloaded = PerfGraph.load(saved)
    assert reloaded.by_id()["land-h2"].status == "waiting_approval"
    assert reloaded.by_id()["land-h2"].waiting_approval_id == "h2-land-h2-a1"

    # Planner proposal trying to overwrite land-h2 -> pending, drop land-h2-b, and inject new
    # task with waiting_approval must be sanitized/protected by apply_revision!
    proposed = PerfGraph(
        tasks=[
            PerfTask(
                id="land-h2",
                kind="verify_and_land",
                goal="verify shared core patch",
                status="pending",
            ),
            PerfTask(
                id="new-task",
                kind="optimize",
                goal="new independent work",
                status="waiting_approval",
            ),
        ]
    )
    adopted, errors = apply_revision(current, proposed, "add independent task")
    assert errors == []
    by_id = adopted.by_id()
    assert by_id["land-h2"].status == "waiting_approval"
    assert by_id["land-h2"].waiting_approval_id == "h2-land-h2-a1"
    assert "land-h2-b" in by_id and by_id["land-h2-b"].status == "waiting_approval"
    assert by_id["land-h2-b"].waiting_approval_id == "h2-land-h2-b-a1"
    assert by_id["new-task"].status == "pending"


def test_perf_task_eval_target_fields_roundtrip_validation_and_revision_preservation(
    tmp_path: Path,
) -> None:
    """Planner PerfTask eval-target fields round-trip cleanly, validate, and survive revisions."""
    agg_task = PerfTask(
        id="opt-agg-dep4",
        kind="optimize",
        goal="Optimize Agg DEP4 MoE path",
        gpus=4,
        deployment="agg",
        serving_config={
            "tensor_parallel_size": 4,
            "pipeline_parallel_size": 1,
            "moe_expert_parallel_size": 4,
            "enable_attention_dp": True,
            "max_batch_size": 32,
        },
        concurrency=64,
        point_id="agg_dep4_c64",
        topology="agg_dep4_mbs32",
        regime="mid_knee",
    )
    disagg_spec = {
        "ctx_instances": 3,
        "gen_instances": 1,
        "ctx_config": {"tensor_parallel_size": 4, "pipeline_parallel_size": 1},
        "gen_config": {"tensor_parallel_size": 8, "pipeline_parallel_size": 1},
        "proxy_config": {"ctx_router_config": {"type": "conversation"}},
    }
    disagg_task = PerfTask(
        id="opt-disagg-3p1d",
        kind="optimize",
        goal="Tune 3P1D KV transfer overlap",
        status="waiting_job",
        waiting_job_id="job-3p1d",
        gpus=20,
        deployment="disagg",
        disagg_spec=disagg_spec,
        concurrency=256,
        point_id="disagg_3p1d_c256",
        topology="3p1d_dep4_dep8",
        regime="max_tput",
    )
    plain_task = PerfTask(id="opt-plain", kind="optimize", goal="Minimal task")

    graph = PerfGraph(tasks=[agg_task, disagg_task, plain_task])
    assert validate_graph(graph) == []

    # Default empty eval fields are omitted from as_dict() for backward-compatible YAML.
    plain_dict = plain_task.as_dict()
    for field_name in (
        "deployment",
        "serving_config",
        "disagg_spec",
        "concurrency",
        "point_id",
        "topology",
        "regime",
    ):
        assert field_name not in plain_dict

    saved = graph.save(tmp_path / "graph.yaml")
    reloaded = PerfGraph.load(saved).by_id()
    assert reloaded["opt-agg-dep4"].deployment == "agg"
    assert reloaded["opt-agg-dep4"].serving_config == agg_task.serving_config
    assert reloaded["opt-agg-dep4"].concurrency == 64
    assert reloaded["opt-agg-dep4"].point_id == "agg_dep4_c64"
    assert reloaded["opt-agg-dep4"].topology == "agg_dep4_mbs32"
    assert reloaded["opt-agg-dep4"].regime == "mid_knee"
    assert reloaded["opt-disagg-3p1d"].deployment == "disagg"
    assert reloaded["opt-disagg-3p1d"].disagg_spec == disagg_spec
    assert reloaded["opt-disagg-3p1d"].concurrency == 256

    # Revision omitting eval-target fields on an in-flight waiting_job task preserves them.
    proposed = PerfGraph(
        tasks=[
            PerfTask(id="opt-disagg-3p1d", kind="optimize", goal="Tune 3P1D KV transfer overlap"),
            PerfTask(id="opt-plain", kind="optimize", goal="Minimal task"),
        ]
    )
    adopted, errors = apply_revision(graph, proposed, "keep running task")
    assert errors == []
    kept = adopted.by_id()["opt-disagg-3p1d"]
    assert kept.status == "waiting_job"
    assert kept.deployment == "disagg"
    assert kept.disagg_spec == disagg_spec
    assert kept.concurrency == 256

    # Invalid eval-target values are caught at graph validation time.
    bad_graph = PerfGraph(
        tasks=[
            PerfTask(
                id="opt-bad",
                kind="optimize",
                goal="Invalid eval target",
                deployment="invalid_mode",
                concurrency=0,
            )
        ]
    )
    bad_errors = validate_graph(bad_graph)
    assert any("deployment" in e for e in bad_errors)
    assert any("concurrency" in e for e in bad_errors)
