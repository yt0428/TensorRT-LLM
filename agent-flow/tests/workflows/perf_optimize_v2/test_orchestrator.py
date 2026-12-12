# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU millisecond Fake closed-loop tests for PerfGraphOrchestrator."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

from agent_flow.workflows.perf_optimize_v2.run.blackboard import BlackboardStore
from agent_flow.workflows.perf_optimize_v2.run.graph import GRAPH_FILENAME, PerfGraph, PerfTask
from agent_flow.workflows.perf_optimize_v2.run.orchestrator import (
    CallbackPerfServices,
    FinalCheckResult,
    JobPollResult,
    PerfGraphOrchestrator,
    PlannerAnswer,
    PlannerTurn,
    WorkerOutcome,
    post_feedback,
)


class _SimulatedCrash(RuntimeError):
    """Sentinel exception raised to simulate an abrupt process crash."""


def test_e2e_closed_loop_with_waiting_job_zero_token_suspend_and_resume(tmp_path: Path) -> None:
    """frontier_scout -> profile_capture -> optimize(WAITING_JOB + resume) -> verify_and_land -> DONE."""
    spool = tmp_path / "spool"
    (spool / "done").mkdir(parents=True)

    resume_seen: list[dict[str, Any]] = []
    opt_calls = 0
    turns: list[PlannerTurn] = []

    def plan(turn: PlannerTurn) -> PlannerAnswer:
        turns.append(turn)
        if len(turns) == 1:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "initial campaign plan",
                PerfGraph(
                    tasks=[
                        PerfTask(id="scout", kind="frontier_scout", goal="scout Pareto", gpus=1),
                        PerfTask(
                            id="prof",
                            kind="profile_capture",
                            goal="capture nsys",
                            depends_on=["scout"],
                            gpus=1,
                        ),
                        PerfTask(
                            id="opt1",
                            kind="optimize",
                            goal="fuse norm+quant",
                            depends_on=["prof"],
                            gpus=1,
                        ),
                        PerfTask(
                            id="land1",
                            kind="verify_and_land",
                            goal="hygiene + rebase",
                            depends_on=["opt1"],
                            gpus=0,
                        ),
                    ]
                ),
            )
        return PlannerAnswer("DONE", "all tasks verified")

    def run_task(task: PerfTask, resume_context: Mapping[str, Any] | None) -> WorkerOutcome:
        nonlocal opt_calls
        if task.id == "scout":
            return WorkerOutcome("ANALYSIS_READY", summary="baseline frontier mapped")
        if task.id == "prof":
            return WorkerOutcome("DONE", summary="nsys captured")
        if task.id == "opt1":
            opt_calls += 1
            if opt_calls == 1:
                assert resume_context is None

                # Simulate async GPU job finishing shortly after worker yields slot.
                def _finish_job() -> None:
                    time.sleep(0.03)
                    (spool / "done" / "job-opt1.rc").write_text("0\n", encoding="utf-8")

                threading.Thread(target=_finish_job, daemon=True).start()
                return WorkerOutcome(
                    "WAITING_JOB",
                    summary="waiting for async microbench",
                    job_id="job-opt1",
                    spool=str(spool),
                    fork_from="sess-opt1-turn1",
                    resume_hint="inspect bench_result.json and commit",
                )
            assert resume_context is not None
            resume_seen.append(dict(resume_context))
            return WorkerOutcome("CANDIDATE_READY", summary="committed +8.5% kernel")
        if task.id == "land1":
            return WorkerOutcome("DONE", summary="rebased and landed")
        raise AssertionError(f"unexpected task {task.id}")

    services = CallbackPerfServices(plan_fn=plan, run_task_fn=run_task, free_gpus_fn=lambda: 4)
    orch = PerfGraphOrchestrator(services, tmp_path / "ws", poll_s=0.01, event_window_s=0.0)
    assert orch.run() == "done"

    assert opt_calls == 2
    assert len(resume_seen) == 1
    assert resume_seen[0]["job_id"] == "job-opt1"
    assert resume_seen[0]["rc"] == 0
    assert resume_seen[0]["fork_from"] == "sess-opt1-turn1"
    assert resume_seen[0]["resume_hint"] == "inspect bench_result.json and commit"

    saved = PerfGraph.load(tmp_path / "ws" / GRAPH_FILENAME)
    assert {t.id: t.status for t in saved.tasks} == {
        "scout": "done",
        "prof": "done",
        "opt1": "done",
        "land1": "done",
    }
    # WAITING_JOB did NOT burn an attempt!
    assert saved.by_id()["opt1"].attempts == 1


def test_waiting_job_releases_agent_slot_for_sibling_task(tmp_path: Path) -> None:
    """With only 1 worker slot (max_parallel=2), WAITING_JOB frees the slot so task B runs."""
    spool = tmp_path / "spool"
    (spool / "done").mkdir(parents=True)
    b_finished = threading.Event()
    a_calls = 0

    def plan(turn: PlannerTurn) -> PlannerAnswer:
        if not turn.graph.tasks:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "two tasks, one worker slot",
                PerfGraph(
                    tasks=[
                        PerfTask(id="a", kind="optimize", goal="task a", est_minutes=100, gpus=1),
                        PerfTask(id="b", kind="optimize", goal="task b", est_minutes=10, gpus=1),
                    ]
                ),
            )
        return PlannerAnswer("DONE", "done")

    def run_task(task: PerfTask, resume_context: Mapping[str, Any] | None) -> WorkerOutcome:
        nonlocal a_calls
        if task.id == "a":
            a_calls += 1
            if a_calls == 1:
                return WorkerOutcome(
                    "WAITING_JOB",
                    job_id="job-a",
                    spool=str(spool),
                    fork_from="sess-a",
                    resume_hint="continue a",
                )
            assert b_finished.is_set()
            return WorkerOutcome("CANDIDATE_READY", summary="a done after b")
        if task.id == "b":
            # Task B runs while Task A is suspended in waiting_job, then completes A's spool job!
            b_finished.set()
            (spool / "done" / "job-a.rc").write_text("0\n", encoding="utf-8")
            return WorkerOutcome("CANDIDATE_READY", summary="b done while a suspended")
        raise AssertionError(task.id)

    services = CallbackPerfServices(plan_fn=plan, run_task_fn=run_task, free_gpus_fn=lambda: 2)
    orch = PerfGraphOrchestrator(
        services, tmp_path / "ws", max_parallel=2, poll_s=0.01, event_window_s=0.0
    )
    assert orch.run() == "done"
    assert b_finished.is_set()
    assert a_calls == 2


def test_notify_planner_on_done_wakes_planner_immediately_bypassing_event_window(
    tmp_path: Path,
) -> None:
    """notify_planner='on_done' wakes Planner right away even with event_window_s=900 and busy sibling."""
    release_slow = threading.Event()
    woke_mid_run = threading.Event()
    turns: list[PlannerTurn] = []

    def plan(turn: PlannerTurn) -> PlannerAnswer:
        turns.append(turn)
        if len(turns) == 1:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "fast on_done + slow sibling",
                PerfGraph(
                    tasks=[
                        PerfTask(
                            id="fast",
                            kind="frontier_scout",
                            goal="fast check",
                            notify_planner="on_done",
                        ),
                        PerfTask(id="slow", kind="optimize", goal="long job"),
                    ]
                ),
            )
        if len(turns) == 2:
            # Planner MUST wake while 'slow' is still running (bypassing 900s window)!
            assert any("task fast" in e for e in turn.event_texts)
            assert turn.graph.by_id()["slow"].status == "running"
            woke_mid_run.set()
            release_slow.set()
            return PlannerAnswer("GRAPH_UPDATED", "ack fast", turn.graph)
        return PlannerAnswer("DONE", "all done")

    def run_task(task: PerfTask, resume_context: Mapping[str, Any] | None) -> WorkerOutcome:
        if task.id == "fast":
            return WorkerOutcome("ANALYSIS_READY", summary="fast done")
        assert release_slow.wait(timeout=5.0), "planner did not wake immediately on on_done!"
        return WorkerOutcome("CANDIDATE_READY", summary="slow done")

    services = CallbackPerfServices(plan_fn=plan, run_task_fn=run_task)
    orch = PerfGraphOrchestrator(services, tmp_path / "ws", poll_s=0.01, event_window_s=900.0)
    assert orch.run() == "done"
    assert woke_mid_run.is_set()


def test_milestones_jsonl_wakes_planner_mid_task(tmp_path: Path) -> None:
    """Writing wake_planner=true to tasks/<id>/milestones.jsonl wakes Planner while task runs."""
    ws = tmp_path / "ws"
    planner_saw_milestone = threading.Event()
    turns: list[PlannerTurn] = []

    def plan(turn: PlannerTurn) -> PlannerAnswer:
        turns.append(turn)
        if len(turns) == 1:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "launch frontier scout",
                PerfGraph(tasks=[PerfTask(id="scout1", kind="frontier_scout", goal="sweep grid")]),
            )
        if any("C400A inflection" in e for e in turn.event_texts):
            assert turn.graph.by_id()["scout1"].status == "running"
            planner_saw_milestone.set()
            return PlannerAnswer("GRAPH_UPDATED", "early-stop plan noted", turn.graph)
        return PlannerAnswer("DONE", "done")

    def run_task(task: PerfTask, resume_context: Mapping[str, Any] | None) -> WorkerOutcome:
        mpath = ws / "tasks" / task.id / "milestones.jsonl"
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(
            json.dumps(
                {
                    "event": "C400A inflection reached",
                    "wake_planner": True,
                    "metrics": {"x90": 120.65, "y": 109950},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        assert planner_saw_milestone.wait(timeout=5.0), "milestones.jsonl did not wake planner!"
        return WorkerOutcome("ANALYSIS_READY", summary="sweep complete")

    services = CallbackPerfServices(plan_fn=plan, run_task_fn=run_task)
    orch = PerfGraphOrchestrator(services, ws, poll_s=0.01, event_window_s=900.0)
    assert orch.run() == "done"
    assert planner_saw_milestone.is_set()
    # Milestone should have been delivered exactly once across turns.
    milestone_turns = [t for t in turns if any("C400A inflection" in e for e in t.event_texts)]
    assert len(milestone_turns) == 1


def test_split_needed_hypothesis_falsified_and_non_env_blocked_wake_urgently(
    tmp_path: Path,
) -> None:
    """SPLIT_NEEDED, HYPOTHESIS_FALSIFIED, and non-env BLOCKED wake Planner urgently + log falsified."""
    ws = tmp_path / "ws"
    release_bg = threading.Event()
    urgent_events_seen: list[str] = []
    turns: list[PlannerTurn] = []

    def plan(turn: PlannerTurn) -> PlannerAnswer:
        turns.append(turn)
        if len(turns) == 1:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "run three tasks + background",
                PerfGraph(
                    tasks=[
                        PerfTask(id="t-split", kind="optimize", goal="split me"),
                        PerfTask(id="t-false", kind="postmortem", goal="check hyp"),
                        PerfTask(id="t-block", kind="optimize", goal="needs h2"),
                        PerfTask(id="t-bg", kind="optimize", goal="bg work"),
                    ]
                ),
            )
        urgent_events_seen.extend(turn.event_texts)
        if all(
            any(tag in e for e in urgent_events_seen)
            for tag in ("SPLIT_NEEDED", "HYPOTHESIS_FALSIFIED", "BLOCKED")
        ):
            release_bg.set()
            # Drop/abandon failed tasks by finishing cleanly after t-bg ends.
            if turn.graph.by_id()["t-bg"].status == "done":
                return PlannerAnswer("DONE", "campaign concluded after learning")
        return PlannerAnswer("GRAPH_UPDATED", "ack urgent events", turn.graph)

    def run_task(task: PerfTask, resume_context: Mapping[str, Any] | None) -> WorkerOutcome:
        if task.id == "t-split":
            return WorkerOutcome("SPLIT_NEEDED", summary="ULL and Max-Tput diverge")
        if task.id == "t-false":
            return WorkerOutcome(
                "HYPOTHESIS_FALSIFIED",
                summary="GEMM is already 94% SOL",
                payload={"hypothesis_id": "hyp-gemm-1", "evidence": {"sol_pct": 94.0}},
            )
        if task.id == "t-block":
            return WorkerOutcome(
                "BLOCKED",
                summary="requires Gate H2 for pyexecutor",
                blocked_reason="approval_required",
            )
        assert release_bg.wait(timeout=5.0), "urgent events did not wake planner mid-run!"
        return WorkerOutcome("CANDIDATE_READY", summary="bg done")

    services = CallbackPerfServices(plan_fn=plan, run_task_fn=run_task)
    orch = PerfGraphOrchestrator(services, ws, poll_s=0.01, event_window_s=900.0)
    assert orch.run() == "done"

    falsified = BlackboardStore(ws).load_falsified()
    assert len(falsified) == 1
    assert falsified[0]["hypothesis_id"] == "hyp-gemm-1"
    assert falsified[0]["task_id"] == "t-false"


def test_environment_block_and_empty_response_do_not_deduct_retries(tmp_path: Path) -> None:
    """BLOCKED(environment) and EmptyResponse auto-requeue without burning task.attempts or planner cap."""
    worker_calls = 0
    planner_calls = 0

    def plan(turn: PlannerTurn) -> PlannerAnswer:
        nonlocal planner_calls
        planner_calls += 1
        if planner_calls <= 2:
            raise RuntimeError("EmptyResponse from provider")
        if not turn.graph.tasks:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "run opt",
                PerfGraph(tasks=[PerfTask(id="opt", kind="optimize", goal="tune kernel")]),
            )
        return PlannerAnswer("DONE", "done")

    def run_task(task: PerfTask, resume_context: Mapping[str, Any] | None) -> WorkerOutcome:
        nonlocal worker_calls
        worker_calls += 1
        if worker_calls <= 2:
            return WorkerOutcome(
                "BLOCKED",
                summary="spool node restarting",
                blocked_reason="environment",
            )
        if worker_calls <= 4:
            raise RuntimeError("EmptyResponse: transient empty payload")
        return WorkerOutcome("CANDIDATE_READY", summary="succeeded after transient faults")

    services = CallbackPerfServices(plan_fn=plan, run_task_fn=run_task)
    orch = PerfGraphOrchestrator(
        services,
        tmp_path / "ws",
        max_attempts=2,
        poll_s=0.005,
        planner_retry_s=0.005,
        event_window_s=0.0,
    )
    assert orch.run() == "done"
    assert worker_calls == 5
    assert planner_calls == 4  # 2 EmptyResponse + 1 GRAPH_UPDATED + 1 DONE
    saved = PerfGraph.load(tmp_path / "ws" / GRAPH_FILENAME)
    assert saved.by_id()["opt"].status == "done"
    # Attempt count stayed at 1 despite 4 transient environment/EmptyResponse faults!
    assert saved.by_id()["opt"].attempts == 1


def test_provisional_e2e_reconcile_owed_and_final_check_veto_done(tmp_path: Path) -> None:
    """DONE is vetoed while e2e_reconcile_owed > 0 or final_check fails, until milestone_reconcile clears it."""
    ws = tmp_path / "ws"
    store = BlackboardStore(ws)
    store.save_ledger(
        {"items": [{"id": "opt1", "status": "provisional", "e2e_reconcile_owed": True}]}
    )
    final_ok = False
    turns: list[PlannerTurn] = []

    def plan(turn: PlannerTurn) -> PlannerAnswer:
        turns.append(turn)
        if len(turns) == 1:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "initial opt",
                PerfGraph(tasks=[PerfTask(id="opt1", kind="optimize", goal="fast win")]),
            )
        if len(turns) == 2:
            # Prematurely tries DONE while provisional debt is unpaid!
            return PlannerAnswer("DONE", "premature done")
        if len(turns) == 3:
            assert any("e2e_reconcile_owed=1" in e for e in turn.event_texts)
            assert any("L2 accuracy not yet verified" in e for e in turn.event_texts)
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "run L2 reconciliation",
                PerfGraph(
                    tasks=[
                        *turn.graph.tasks,
                        PerfTask(id="l2", kind="milestone_reconcile", goal="L2 full reconcile"),
                    ]
                ),
            )
        return PlannerAnswer("DONE", "reconciled and verified")

    def run_task(task: PerfTask, resume_context: Mapping[str, Any] | None) -> WorkerOutcome:
        nonlocal final_ok
        if task.id == "opt1":
            return WorkerOutcome("CANDIDATE_READY", summary="provisional land")
        if task.id == "l2":
            store.save_ledger(
                {"items": [{"id": "opt1", "status": "verified", "e2e_reconcile_owed": False}]}
            )
            final_ok = True
            return WorkerOutcome("DONE", summary="L2 accuracy + paired A/B green")
        raise AssertionError(task.id)

    def final_check() -> FinalCheckResult:
        return (
            FinalCheckResult(passed=True)
            if final_ok
            else FinalCheckResult(passed=False, reasons=("L2 accuracy not yet verified",))
        )

    services = CallbackPerfServices(plan_fn=plan, run_task_fn=run_task, final_check_fn=final_check)
    orch = PerfGraphOrchestrator(services, ws, poll_s=0.01, event_window_s=0.0)
    assert orch.run() == "done"
    assert len(turns) == 4


def test_realtime_operator_feedback_wakes_planner_and_moves_to_taken(tmp_path: Path) -> None:
    """Operator feedback posted with --now wakes Planner immediately while work is in flight."""
    ws = tmp_path / "ws"
    release_worker = threading.Event()
    saw_feedback = threading.Event()
    turns: list[PlannerTurn] = []

    def plan(turn: PlannerTurn) -> PlannerAnswer:
        turns.append(turn)
        if len(turns) == 1:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "start long task",
                PerfGraph(tasks=[PerfTask(id="work1", kind="optimize", goal="long tune")]),
            )
        if any("pivot to disagg" in e for e in turn.event_texts):
            saw_feedback.set()
            release_worker.set()
            return PlannerAnswer("GRAPH_UPDATED", "operator steer received", turn.graph)
        return PlannerAnswer("DONE", "complete")

    def run_task(task: PerfTask, resume_context: Mapping[str, Any] | None) -> WorkerOutcome:
        post_feedback(ws, "pivot to disagg 2P1D immediately", now=True)
        assert release_worker.wait(timeout=5.0), "operator --now feedback did not wake planner!"
        return WorkerOutcome("CANDIDATE_READY", summary="finished")

    services = CallbackPerfServices(plan_fn=plan, run_task_fn=run_task)
    orch = PerfGraphOrchestrator(
        services, ws, poll_s=0.01, event_window_s=900.0, inbox_settle_s=120.0
    )
    assert orch.run() == "done"
    assert saw_feedback.is_set()
    taken_files = list((ws / "inbox" / "taken").glob("*.md"))
    assert len(taken_files) == 1


def test_crash_and_lossless_restart_recovery_for_running_and_waiting_job(tmp_path: Path) -> None:
    """Crashing while t-run is running and t-wait is waiting_job recovers cleanly from disk."""
    ws = tmp_path / "ws"
    spool = tmp_path / "spool"
    (spool / "done").mkdir(parents=True)

    t_wait_suspended = threading.Event()
    t_run_started = threading.Event()

    # --- Phase 1: Orchestrator #1 crashes mid-run while t-wait is waiting_job and t-run is running.
    def plan_before_crash(turn: PlannerTurn) -> PlannerAnswer:
        if not turn.graph.tasks:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "launch t-wait and t-run",
                PerfGraph(
                    tasks=[
                        PerfTask(id="t-wait", kind="optimize", goal="async bench", gpus=1),
                        PerfTask(id="t-run", kind="optimize", goal="cpu refactor", gpus=1),
                    ]
                ),
            )
        raise _SimulatedCrash("process killed mid-planner-turn")

    def run_before_crash(task: PerfTask, resume_context: Mapping[str, Any] | None) -> WorkerOutcome:
        if task.id == "t-wait":
            t_wait_suspended.set()
            return WorkerOutcome(
                "WAITING_JOB",
                summary="submitted job-crash-1",
                job_id="job-crash-1",
                spool=str(spool),
                fork_from="sess-before-crash",
                resume_hint="verify output after restart",
            )
        t_run_started.set()
        # Keep running until main loop crashes.
        time.sleep(2.0)
        return WorkerOutcome("CANDIDATE_READY", summary="late")

    poll_ticks = 0

    def free_gpus_crash() -> int:
        nonlocal poll_ticks
        if t_wait_suspended.is_set() and t_run_started.is_set():
            poll_ticks += 1
            if poll_ticks >= 3:
                # Confirm graph on disk actually holds t-wait=waiting_job and t-run=running before crashing.
                on_disk = PerfGraph.load(ws / GRAPH_FILENAME).by_id()
                if (
                    on_disk["t-wait"].status == "waiting_job"
                    and on_disk["t-run"].status == "running"
                ):
                    raise _SimulatedCrash("simulated hard crash of orchestrator loop")
        return 4

    s1 = CallbackPerfServices(
        plan_fn=plan_before_crash, run_task_fn=run_before_crash, free_gpus_fn=free_gpus_crash
    )
    orch1 = PerfGraphOrchestrator(s1, ws, poll_s=0.01, event_window_s=0.0)
    with pytest.raises(_SimulatedCrash):
        orch1.run()

    # Verify crashed disk snapshot: t-wait is waiting_job, t-run is running.
    crashed_graph = PerfGraph.load(ws / GRAPH_FILENAME).by_id()
    assert crashed_graph["t-wait"].status == "waiting_job"
    assert crashed_graph["t-wait"].waiting_job_id == "job-crash-1"
    assert crashed_graph["t-wait"].fork_from == "sess-before-crash"
    assert crashed_graph["t-run"].status == "running"

    # While orchestrator is dead, the external GPU job finishes and writes its .rc file!
    (spool / "done" / "job-crash-1.rc").write_text("0\n", encoding="utf-8")

    # --- Phase 2: Fresh Orchestrator #2 recovers losslessly from disk state.
    resumed_contexts: dict[str, Any] = {}
    rerun_ids: list[str] = []

    def plan_after_restart(turn: PlannerTurn) -> PlannerAnswer:
        return PlannerAnswer("DONE", "recovered cleanly")

    def run_after_restart(
        task: PerfTask, resume_context: Mapping[str, Any] | None
    ) -> WorkerOutcome:
        rerun_ids.append(task.id)
        if task.id == "t-wait":
            assert resume_context is not None
            resumed_contexts[task.id] = dict(resume_context)
            return WorkerOutcome("CANDIDATE_READY", summary="resumed from waiting_job")
        if task.id == "t-run":
            return WorkerOutcome("CANDIDATE_READY", summary="restarted from interrupted running")
        raise AssertionError(task.id)

    s2 = CallbackPerfServices(
        plan_fn=plan_after_restart, run_task_fn=run_after_restart, free_gpus_fn=lambda: 4
    )
    orch2 = PerfGraphOrchestrator(s2, ws, poll_s=0.01, event_window_s=0.0)
    assert orch2.run() == "done"

    assert set(rerun_ids) == {"t-wait", "t-run"}
    assert resumed_contexts["t-wait"]["job_id"] == "job-crash-1"
    assert resumed_contexts["t-wait"]["fork_from"] == "sess-before-crash"
    assert resumed_contexts["t-wait"]["resume_hint"] == "verify output after restart"
    assert resumed_contexts["t-wait"]["rc"] == 0

    final_graph = PerfGraph.load(ws / GRAPH_FILENAME).by_id()
    assert final_graph["t-wait"].status == "done"
    assert final_graph["t-run"].status == "done"


def test_custom_poll_job_callback_and_terminal_verdicts(tmp_path: Path) -> None:
    """Verify injectable poll_job callback, ESCALATE, planner-refused, and planner-stalled."""
    # 1. Custom poll_job callback wakes waiting_job without touching filesystem rc files.
    poll_count = 0
    calls = 0

    def poll_job(task: PerfTask, job_id: str, spool: str) -> JobPollResult:
        nonlocal poll_count
        poll_count += 1
        assert job_id == "custom-job-7"
        return JobPollResult(done=poll_count >= 2, rc=0, detail="callback done")

    def plan_cb(turn: PlannerTurn) -> PlannerAnswer:
        if not turn.graph.tasks:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "run one task",
                PerfGraph(tasks=[PerfTask(id="opt", kind="optimize", goal="work")]),
            )
        return PlannerAnswer("DONE", "done")

    def run_cb(task: PerfTask, resume_context: Mapping[str, Any] | None) -> WorkerOutcome:
        nonlocal calls
        calls += 1
        if calls == 1:
            return WorkerOutcome("WAITING_JOB", job_id="custom-job-7", resume_hint="from callback")
        assert resume_context is not None and resume_context["detail"] == "callback done"
        return WorkerOutcome("CANDIDATE_READY", summary="done")

    s_cb = CallbackPerfServices(plan_fn=plan_cb, run_task_fn=run_cb, poll_job_fn=poll_job)
    assert PerfGraphOrchestrator(s_cb, tmp_path / "ws_cb", poll_s=0.005).run() == "done"
    assert poll_count >= 2

    # 2. ESCALATE returns "escalated" when idle.
    s_esc = CallbackPerfServices(
        plan_fn=lambda turn: PlannerAnswer("ESCALATE", "Gate H2 needed for shared core"),
        run_task_fn=lambda task, ctx: WorkerOutcome("CANDIDATE_READY"),
    )
    assert PerfGraphOrchestrator(s_esc, tmp_path / "ws_esc", poll_s=0.005).run() == "escalated"

    # 3. 3 consecutive invalid proposals return "planner-refused".
    cyclic = PerfGraph(
        tasks=[
            PerfTask(id="a", kind="optimize", goal="a", depends_on=["b"]),
            PerfTask(id="b", kind="optimize", goal="b", depends_on=["a"]),
        ]
    )
    s_ref = CallbackPerfServices(
        plan_fn=lambda turn: PlannerAnswer("GRAPH_UPDATED", "bad cycle", cyclic),
        run_task_fn=lambda task, ctx: WorkerOutcome("CANDIDATE_READY"),
    )
    assert (
        PerfGraphOrchestrator(s_ref, tmp_path / "ws_ref", poll_s=0.005).run() == "planner-refused"
    )

    # 4. Revising empty graphs up to revision_cap without progress returns "planner-stalled".
    s_stall = CallbackPerfServices(
        plan_fn=lambda turn: PlannerAnswer("GRAPH_UPDATED", "no-op", PerfGraph(tasks=[])),
        run_task_fn=lambda task, ctx: WorkerOutcome("CANDIDATE_READY"),
    )
    assert (
        PerfGraphOrchestrator(s_stall, tmp_path / "ws_stall", revision_cap=2, poll_s=0.005).run()
        == "planner-stalled"
    )


def test_orchestrator_prevents_gpu_oversubscription_across_concurrent_tasks(tmp_path: Path) -> None:
    """Running tasks' GPUs are deducted from free_gpus() so concurrent GPU usage never exceeds capacity."""
    lock = threading.Lock()
    active_gpus = 0
    peak_gpus = 0
    completed: list[str] = []

    def plan(turn: PlannerTurn) -> PlannerAnswer:
        if not turn.graph.tasks:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "launch three 2-GPU tasks on a 4-GPU node",
                PerfGraph(
                    tasks=[
                        PerfTask(id="g1", kind="optimize", goal="gpu task 1", gpus=2),
                        PerfTask(id="g2", kind="optimize", goal="gpu task 2", gpus=2),
                        PerfTask(id="g3", kind="optimize", goal="gpu task 3", gpus=2),
                    ]
                ),
            )
        return PlannerAnswer("DONE", "all gpu tasks done")

    def run_task(task: PerfTask, _ctx: Mapping[str, Any] | None) -> WorkerOutcome:
        nonlocal active_gpus, peak_gpus
        with lock:
            active_gpus += task.gpus
            peak_gpus = max(peak_gpus, active_gpus)
        time.sleep(0.05)
        with lock:
            active_gpus -= task.gpus
            completed.append(task.id)
        return WorkerOutcome("CANDIDATE_READY", summary=f"{task.id} ok")

    # free_gpus_fn returns static total=4 (like workflow._free_gpus / SlurmRemoteSpoolExecutor).
    services = CallbackPerfServices(plan_fn=plan, run_task_fn=run_task, free_gpus_fn=lambda: 4)
    orch = PerfGraphOrchestrator(
        services, tmp_path / "ws_gpu", max_parallel=8, poll_s=0.005, event_window_s=0.0
    )
    assert orch.run() == "done"
    assert sorted(completed) == ["g1", "g2", "g3"]
    assert peak_gpus <= 4, f"GPU oversubscription detected: peak_gpus={peak_gpus} > 4"


def test_urgent_wakeups_for_analysis_ready_gate_rejected_and_no_decision(tmp_path: Path) -> None:
    """ANALYSIS_READY, GATE_REJECTED, and NO_DECISION wake Planner immediately bypassing event_window_s."""
    release_bg = threading.Event()
    seen_events: list[str] = []
    turns: list[PlannerTurn] = []

    def plan(turn: PlannerTurn) -> PlannerAnswer:
        turns.append(turn)
        if len(turns) == 1:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "dispatch analysis, gate-fail, no-decision, and bg",
                PerfGraph(
                    tasks=[
                        PerfTask(id="an1", kind="profile_analyze", goal="analyze trace"),
                        PerfTask(id="land1", kind="verify_and_land", goal="gate reject"),
                        PerfTask(id="opt_nd", kind="optimize", goal="missing decision"),
                        PerfTask(id="bg", kind="optimize", goal="slow sibling"),
                    ]
                ),
            )
        seen_events.extend(turn.event_texts)
        if all(
            any(tok in e for e in seen_events)
            for tok in ("ANALYSIS_READY", "GATE_REJECTED", "NO_DECISION")
        ):
            release_bg.set()
            if turn.graph.by_id()["bg"].status == "done":
                return PlannerAnswer("DONE", "all urgent outcomes received")
        return PlannerAnswer("GRAPH_UPDATED", "ack urgent outcomes", turn.graph)

    def run_task(task: PerfTask, _ctx: Mapping[str, Any] | None) -> WorkerOutcome:
        if task.id == "an1":
            return WorkerOutcome("ANALYSIS_READY", summary="bottleneck found")
        if task.id == "land1":
            return WorkerOutcome("GATE_REJECTED", summary="hygiene failed")
        if task.id == "opt_nd":
            return WorkerOutcome("NO_DECISION", summary="no decision file")
        assert release_bg.wait(timeout=5.0), "urgent events did not wake planner mid-run!"
        return WorkerOutcome("CANDIDATE_READY", summary="bg finished")

    services = CallbackPerfServices(plan_fn=plan, run_task_fn=run_task)
    orch = PerfGraphOrchestrator(
        services, tmp_path / "ws_urg", max_parallel=6, poll_s=0.01, event_window_s=900.0
    )
    assert orch.run() == "done"


def test_hard_budget_stop_loss_gpu_hours_and_wall_hours(tmp_path: Path) -> None:
    """Explicit max_gpu_hours / max_wall_hours trigger 'budget_exhausted'; None never auto-stops."""
    # 1. max_gpu_hours exhausted after first task reports 2.5 GPU-h >= 2.0 GPU-h cap.
    dispatched: list[str] = []

    def plan_gpu(turn: PlannerTurn) -> PlannerAnswer:
        if not turn.graph.tasks:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "two sequential tasks",
                PerfGraph(
                    tasks=[
                        PerfTask(id="t1", kind="optimize", goal="step 1", gpus=4),
                        PerfTask(
                            id="t2", kind="optimize", goal="step 2", depends_on=["t1"], gpus=4
                        ),
                    ]
                ),
            )
        return PlannerAnswer("DONE", "done")

    def run_gpu(task: PerfTask, _ctx: Mapping[str, Any] | None) -> WorkerOutcome:
        dispatched.append(task.id)
        return WorkerOutcome("CANDIDATE_READY", summary="ran", payload={"gpu_hours": 2.5})

    orch_gpu = PerfGraphOrchestrator(
        CallbackPerfServices(plan_fn=plan_gpu, run_task_fn=run_gpu),
        tmp_path / "ws_budget_gpu",
        max_gpu_hours=2.0,
        poll_s=0.01,
        event_window_s=0.0,
    )
    assert orch_gpu.run() == "budget_exhausted"
    assert dispatched == ["t1"]  # t2 must NOT start once GPU-hour cap is hit!

    # 2. max_wall_hours exhausted cleanly returns "budget_exhausted".
    def plan_wall(turn: PlannerTurn) -> PlannerAnswer:
        if not turn.graph.tasks:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "one slow task then another",
                PerfGraph(
                    tasks=[
                        PerfTask(id="w1", kind="optimize", goal="wall 1", gpus=0),
                        PerfTask(
                            id="w2", kind="optimize", goal="wall 2", depends_on=["w1"], gpus=0
                        ),
                    ]
                ),
            )
        return PlannerAnswer("DONE", "done")

    wall_runs: list[str] = []

    def run_wall(task: PerfTask, _ctx: Mapping[str, Any] | None) -> WorkerOutcome:
        wall_runs.append(task.id)
        time.sleep(0.06)
        return WorkerOutcome("CANDIDATE_READY", summary="slept")

    orch_wall = PerfGraphOrchestrator(
        CallbackPerfServices(plan_fn=plan_wall, run_task_fn=run_wall),
        tmp_path / "ws_budget_wall",
        max_wall_hours=0.04 / 3600.0,
        poll_s=0.005,
        event_window_s=0.0,
    )
    assert orch_wall.run() == "budget_exhausted"
    assert wall_runs == ["w1"]

    # 3. When both max_gpu_hours and max_wall_hours are None, huge gpu_hours never stops campaign.
    ran_unbounded: list[str] = []

    def run_unbounded(task: PerfTask, _ctx: Mapping[str, Any] | None) -> WorkerOutcome:
        ran_unbounded.append(task.id)
        return WorkerOutcome("CANDIDATE_READY", summary="ok", payload={"gpu_hours": 1000.0})

    orch_none = PerfGraphOrchestrator(
        CallbackPerfServices(plan_fn=plan_gpu, run_task_fn=run_unbounded),
        tmp_path / "ws_budget_none",
        max_gpu_hours=None,
        max_wall_hours=None,
        poll_s=0.01,
        event_window_s=0.0,
    )
    assert orch_none.run() == "done"
    assert ran_unbounded == ["t1", "t2"]


def test_rebase_conflict_requeues_optimizer_with_exact_conflict_files(tmp_path: Path) -> None:
    """Repairable REBASE_CONFLICT from verify_and_land passes conflicts into optimizer resume_context."""
    opt_contexts: list[dict[str, Any] | None] = []
    land_calls = 0

    def plan(turn: PlannerTurn) -> PlannerAnswer:
        if not turn.graph.tasks:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "opt + verify_and_land",
                PerfGraph(
                    tasks=[
                        PerfTask(id="opt1", kind="optimize", goal="patch kernel"),
                        PerfTask(
                            id="land1",
                            kind="verify_and_land",
                            goal="land opt1",
                            depends_on=["opt1"],
                            ref="opt1",
                        ),
                    ]
                ),
            )
        return PlannerAnswer("DONE", "landed after conflict resolution")

    def run_task(task: PerfTask, resume_context: Mapping[str, Any] | None) -> WorkerOutcome:
        nonlocal land_calls
        if task.id == "opt1":
            opt_contexts.append(dict(resume_context) if resume_context is not None else None)
            return WorkerOutcome("CANDIDATE_READY", summary="rebased cleanly")
        if task.id == "land1":
            land_calls += 1
            if land_calls == 1:
                return WorkerOutcome(
                    "REBASE_CONFLICT",
                    summary="conflict in models/fast_op.py",
                    payload={
                        "target_task_id": "opt1",
                        "conflicts": ["models/fast_op.py"],
                        "base": "abc12345",
                        "repairable": True,
                        "conflict_retries_exhausted": False,
                    },
                )
            return WorkerOutcome("DONE", summary="merged cleanly")
        raise AssertionError(task.id)

    orch = PerfGraphOrchestrator(
        CallbackPerfServices(plan_fn=plan, run_task_fn=run_task),
        tmp_path / "ws_rebase",
        poll_s=0.005,
        event_window_s=0.0,
    )
    assert orch.run() == "done"
    assert len(opt_contexts) == 2
    assert opt_contexts[0] is None
    assert opt_contexts[1] is not None
    assert opt_contexts[1]["conflicts"] == ["models/fast_op.py"]
    assert opt_contexts[1]["base"] == "abc12345"


def test_control_pause_keeps_inflight_alive_blocks_new_dispatches_and_resumes(
    tmp_path: Path,
) -> None:
    from agent_flow.workflows.perf_optimize_v2.run.orchestrator import (
        MILESTONES_FILENAME,
        request_pause,
        request_resume,
    )

    ws = tmp_path / "ws_pause"
    t1_started = threading.Event()
    release_t1 = threading.Event()
    t2_started = threading.Event()
    order: list[str] = []

    def plan(turn: PlannerTurn) -> PlannerAnswer:
        if not turn.graph.tasks:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "t1 then t2",
                PerfGraph(
                    tasks=[
                        PerfTask(id="t1", kind="optimize", goal="in-flight task"),
                        PerfTask(
                            id="t2", kind="optimize", goal="downstream task", depends_on=["t1"]
                        ),
                    ]
                ),
            )
        return PlannerAnswer("DONE", "all tasks completed")

    def run_task(task: PerfTask, _resume_context: Mapping[str, Any] | None) -> WorkerOutcome:
        if task.id == "t1":
            t1_started.set()
            release_t1.wait(timeout=5.0)
            order.append("t1")
            return WorkerOutcome("CANDIDATE_READY", summary="t1 done")
        if task.id == "t2":
            t2_started.set()
            order.append("t2")
            return WorkerOutcome("CANDIDATE_READY", summary="t2 done")
        raise AssertionError(task.id)

    def _controller() -> None:
        assert t1_started.wait(timeout=5.0)
        request_pause(ws, reason="operator inspection")
        # Wait until PAUSED milestone is written, then let t1 finish cleanly while paused.
        ms_path = ws / MILESTONES_FILENAME
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if ms_path.is_file() and '"PAUSED"' in ms_path.read_text(encoding="utf-8"):
                break
            time.sleep(0.01)
        release_t1.set()
        time.sleep(0.08)
        # While paused, t2 MUST NOT have started!
        assert not t2_started.is_set()
        assert request_resume(ws) is True

    ctrl = threading.Thread(target=_controller, daemon=True)
    ctrl.start()
    orch = PerfGraphOrchestrator(
        CallbackPerfServices(plan_fn=plan, run_task_fn=run_task),
        ws,
        poll_s=0.01,
        event_window_s=0.0,
    )
    assert orch.run() == "done"
    ctrl.join(timeout=5.0)
    assert order == ["t1", "t2"]
    events = [
        json.loads(line)["event"]
        for line in (ws / MILESTONES_FILENAME).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert "PAUSED" in events
    assert "RESUMED" in events


def test_control_stop_graceful_and_force_returns_stopped(tmp_path: Path) -> None:
    from agent_flow.workflows.perf_optimize_v2.run.orchestrator import (
        MILESTONES_FILENAME,
        request_stop,
    )

    # 1. Graceful stop waits for in-flight t1, does not start t2, emits STOPPED, returns 'stopped'.
    ws_grace = tmp_path / "ws_stop_grace"
    t1_started = threading.Event()
    t1_finished = threading.Event()
    t2_started = threading.Event()

    def plan_grace(turn: PlannerTurn) -> PlannerAnswer:
        if not turn.graph.tasks:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "t1 then t2",
                PerfGraph(
                    tasks=[
                        PerfTask(id="t1", kind="optimize", goal="first"),
                        PerfTask(id="t2", kind="optimize", goal="second", depends_on=["t1"]),
                    ]
                ),
            )
        return PlannerAnswer("DONE", "done")

    def run_grace(task: PerfTask, _ctx: Mapping[str, Any] | None) -> WorkerOutcome:
        if task.id == "t1":
            t1_started.set()
            time.sleep(0.05)
            t1_finished.set()
            return WorkerOutcome("CANDIDATE_READY", summary="t1 done")
        t2_started.set()
        return WorkerOutcome("CANDIDATE_READY", summary="t2 done")

    def _stop_grace() -> None:
        assert t1_started.wait(timeout=5.0)
        request_stop(ws_grace, force=False, reason="graceful shutdown")

    threading.Thread(target=_stop_grace, daemon=True).start()
    orch_g = PerfGraphOrchestrator(
        CallbackPerfServices(plan_fn=plan_grace, run_task_fn=run_grace),
        ws_grace,
        poll_s=0.01,
        event_window_s=0.0,
    )
    assert orch_g.run() == "stopped"
    assert t1_finished.is_set()
    assert not t2_started.is_set()
    ms_grace = [
        json.loads(line)
        for line in (ws_grace / MILESTONES_FILENAME).read_text(encoding="utf-8").splitlines()
    ]
    assert any(m["event"] == "STOPPED" and m.get("force") is False for m in ms_grace)

    # 2. Force stop returns 'stopped' immediately even while t1 is blocked.
    ws_force = tmp_path / "ws_stop_force"
    f_started = threading.Event()
    f_release = threading.Event()

    def run_force(task: PerfTask, _ctx: Mapping[str, Any] | None) -> WorkerOutcome:
        f_started.set()
        f_release.wait(timeout=5.0)
        return WorkerOutcome("CANDIDATE_READY", summary="late")

    def _stop_force() -> None:
        assert f_started.wait(timeout=5.0)
        request_stop(ws_force, force=True, reason="urgent stop")

    threading.Thread(target=_stop_force, daemon=True).start()
    start_ts = time.monotonic()
    orch_f = PerfGraphOrchestrator(
        CallbackPerfServices(plan_fn=plan_grace, run_task_fn=run_force),
        ws_force,
        poll_s=0.01,
        event_window_s=0.0,
    )
    verdict_f = orch_f.run()
    elapsed = time.monotonic() - start_ts
    f_release.set()
    assert verdict_f == "stopped"
    assert elapsed < 2.0
    ms_force = [
        json.loads(line)
        for line in (ws_force / MILESTONES_FILENAME).read_text(encoding="utf-8").splitlines()
    ]
    assert any(m["event"] == "STOPPED" and m.get("force") is True for m in ms_force)


def test_waiting_approval_runs_independent_tasks_and_enters_natural_paused_without_stalling(
    tmp_path: Path,
) -> None:
    """Verify independent tasks keep running while approval-blocked work enters natural PAUSED.

    When all remaining tasks depend on waiting_approval, the orchestrator enters
    PAUSED(reason='waiting_approval') at 0 LLM tokens without burning revision_cap,
    then resumes automatically on grant or reject.
    """
    from agent_flow.workflows.perf_optimize_v2.run.orchestrator import (
        MILESTONES_FILENAME,
        record_approval_decision,
        write_pending_approval,
    )

    ws = tmp_path / "ws_approval_pause"
    planner_calls = 0
    indep_done = threading.Event()
    grant_resume_ctx: list[dict[str, Any]] = []
    land_calls = 0
    post_ran = threading.Event()

    def plan(turn: PlannerTurn) -> PlannerAnswer:
        nonlocal planner_calls
        planner_calls += 1
        if planner_calls == 1:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "parallel independent work + approval-gated branch",
                PerfGraph(
                    tasks=[
                        PerfTask(id="land-h2", kind="verify_and_land", goal="land shared core"),
                        PerfTask(
                            id="post-h2",
                            kind="optimize",
                            goal="depends on land-h2",
                            depends_on=["land-h2"],
                        ),
                        PerfTask(id="indep-b", kind="optimize", goal="independent parallel task"),
                    ]
                ),
            )
        return PlannerAnswer("DONE", "all tasks completed after approval")

    def run_task(task: PerfTask, resume_context: Mapping[str, Any] | None) -> WorkerOutcome:
        nonlocal land_calls
        if task.id == "land-h2":
            land_calls += 1
            if land_calls == 1:
                write_pending_approval(
                    ws,
                    "apr-h2-1",
                    {
                        "task_id": "land-h2",
                        "approval_required_paths": ["cpp/core.cu"],
                    },
                )
                return WorkerOutcome(
                    "WAITING_APPROVAL",
                    summary="needs operator signoff",
                    payload={
                        "approval_id": "apr-h2-1",
                        "target_task_id": "land-h2",
                        "approval_required_paths": ["cpp/core.cu"],
                    },
                )
            assert resume_context is not None
            grant_resume_ctx.append(dict(resume_context))
            return WorkerOutcome("DONE", summary="merged after grant", landed=True)
        if task.id == "indep-b":
            time.sleep(0.03)
            indep_done.set()
            return WorkerOutcome("CANDIDATE_READY", summary="indep finished while land-h2 waited")
        if task.id == "post-h2":
            post_ran.set()
            return WorkerOutcome("CANDIDATE_READY", summary="downstream done")
        raise AssertionError(task.id)

    def _approver() -> None:
        # Independent task must finish even before approval is granted!
        assert indep_done.wait(timeout=5.0)
        ms_path = ws / MILESTONES_FILENAME
        deadline = time.monotonic() + 5.0
        saw_natural_pause = False
        while time.monotonic() < deadline:
            if ms_path.is_file():
                lines = [
                    json.loads(line)
                    for line in ms_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                if any(
                    m.get("event") == "PAUSED" and m.get("reason") == "waiting_approval"
                    for m in lines
                ):
                    saw_natural_pause = True
                    break
            time.sleep(0.01)
        assert saw_natural_pause, "expected natural PAUSED(reason='waiting_approval')"
        # Stay paused briefly to confirm 0 extra planner turns and no false planner-stalled!
        time.sleep(0.08)
        assert planner_calls == 1
        assert not post_ran.is_set()
        record_approval_decision(ws, "apr-h2-1", granted=True, note="approved in test")

    t = threading.Thread(target=_approver, daemon=True)
    t.start()
    orch = PerfGraphOrchestrator(
        CallbackPerfServices(plan_fn=plan, run_task_fn=run_task),
        ws,
        revision_cap=1,  # Tight cap proves natural PAUSED never burns revision_cap!
        poll_s=0.01,
        event_window_s=60.0,
    )
    assert orch.run() == "done"
    t.join(timeout=5.0)
    assert post_ran.is_set()
    assert len(grant_resume_ctx) == 1
    assert grant_resume_ctx[0]["approval_granted"] is True
    assert grant_resume_ctx[0]["approved_paths"] == ["cpp/core.cu"]
    assert planner_calls == 2  # 1 initial plan + 1 final DONE (0 wasted turns while waiting!)

    # Also test rejection path: wakes planner immediately and marks waiting task failed.
    ws_rej = tmp_path / "ws_approval_reject"
    rej_planner_events: list[list[str]] = []

    def plan_rej(turn: PlannerTurn) -> PlannerAnswer:
        rej_planner_events.append(list(turn.event_texts))
        if len(rej_planner_events) == 1:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "task requiring approval",
                PerfGraph(
                    tasks=[
                        PerfTask(id="land-rej", kind="verify_and_land", goal="land risky patch"),
                    ]
                ),
            )
        return PlannerAnswer("ESCALATE", "replanning after rejection")

    def run_rej(task: PerfTask, _ctx: Mapping[str, Any] | None) -> WorkerOutcome:
        write_pending_approval(
            ws_rej,
            "apr-rej-1",
            {"task_id": task.id, "approval_required_paths": ["cpp/core.cu"]},
        )
        return WorkerOutcome(
            "WAITING_APPROVAL",
            summary="waiting approval",
            payload={"approval_id": "apr-rej-1", "approval_required_paths": ["cpp/core.cu"]},
        )

    def _rejector() -> None:
        ms_path = ws_rej / MILESTONES_FILENAME
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if ms_path.is_file() and '"waiting_approval"' in ms_path.read_text(encoding="utf-8"):
                break
            time.sleep(0.01)
        record_approval_decision(ws_rej, "apr-rej-1", granted=False, note="too risky")

    tr = threading.Thread(target=_rejector, daemon=True)
    tr.start()
    orch_r = PerfGraphOrchestrator(
        CallbackPerfServices(plan_fn=plan_rej, run_task_fn=run_rej),
        ws_rej,
        revision_cap=2,
        poll_s=0.01,
        event_window_s=0.0,
    )
    assert orch_r.run() == "escalated"
    tr.join(timeout=5.0)
    assert any("REJECTED" in txt for txt in rej_planner_events[-1])
    assert PerfGraph.load(ws_rej / GRAPH_FILENAME).by_id()["land-rej"].status == "failed"


def test_on_heartbeat_refreshes_during_waiting_job_and_paused(tmp_path: Path) -> None:
    """on_heartbeat fires periodically during 0-token WAITING_JOB and manual PAUSED states."""
    from agent_flow.workflows.perf_optimize_v2.run.orchestrator import request_pause, request_resume

    ws = tmp_path / "ws_hb"
    spool = tmp_path / "spool_hb"
    (spool / "done").mkdir(parents=True)

    hb_times: list[float] = []
    waiting_entered = threading.Event()
    opt_calls = 0

    def plan(turn: PlannerTurn) -> PlannerAnswer:
        if not turn.graph.tasks:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "single waiting_job task",
                PerfGraph(tasks=[PerfTask(id="opt-hb", kind="optimize", goal="long gpu job")]),
            )
        return PlannerAnswer("DONE", "done")

    def run_task(task: PerfTask, resume_context: Mapping[str, Any] | None) -> WorkerOutcome:
        nonlocal opt_calls
        opt_calls += 1
        if opt_calls == 1:
            waiting_entered.set()
            return WorkerOutcome(
                "WAITING_JOB",
                summary="waiting on spool job",
                job_id="job-hb",
                spool=str(spool),
            )
        assert resume_context is not None
        return WorkerOutcome("CANDIDATE_READY", summary="done after wait")

    def _driver() -> None:
        assert waiting_entered.wait(timeout=5.0)
        # Let WAITING_JOB sit idle across several heartbeat intervals without any turn transitions.
        time.sleep(0.12)
        beats_during_wait = len(hb_times)
        assert beats_during_wait >= 3, f"expected >=3 beats in WAITING_JOB, got {beats_during_wait}"

        # Enter manual PAUSED while still waiting, confirm heartbeats keep refreshing in PAUSED.
        request_pause(ws, reason="testing heartbeat in pause")
        time.sleep(0.10)
        beats_during_pause = len(hb_times)
        assert beats_during_pause > beats_during_wait, (
            f"heartbeat stalled while PAUSED ({beats_during_wait} -> {beats_during_pause})"
        )
        request_resume(ws)
        (spool / "done" / "job-hb.rc").write_text("0\n", encoding="utf-8")

    t = threading.Thread(target=_driver, daemon=True)
    t.start()
    orch = PerfGraphOrchestrator(
        CallbackPerfServices(plan_fn=plan, run_task_fn=run_task),
        ws,
        poll_s=0.01,
        event_window_s=0.0,
        on_heartbeat=lambda: hb_times.append(time.monotonic()),
        heartbeat_interval_s=0.025,
    )
    assert orch.run() == "done"
    t.join(timeout=5.0)
    assert len(hb_times) >= 5
    # Verify throttling: intervals between consecutive beats respect heartbeat_interval_s.
    gaps = [b - a for a, b in zip(hb_times, hb_times[1:])]
    assert all(gap >= 0.015 for gap in gaps[:-1]), f"heartbeats were not throttled: {gaps}"


def test_on_lease_tick_during_waiting_job_milestones_planner_wakeup_and_paused_skip(
    tmp_path: Path,
) -> None:
    """on_lease_tick ticks in WAITING_JOB, logs milestones, wakes Planner on EXCEEDS_MAX_WALL, and skips paused-idle."""
    from agent_flow.workflows.perf_optimize_v2.run.orchestrator import (
        MILESTONES_FILENAME,
        request_pause,
        request_resume,
    )

    ws = tmp_path / "ws_lease_tick"
    spool = tmp_path / "spool_lease_tick"
    (spool / "done").mkdir(parents=True)

    waiting_entered = threading.Event()
    planner_saw_wall_warning = threading.Event()
    tick_lock = threading.Lock()
    tick_times: list[float] = []
    tick_script: list[Any] = [
        RuntimeError("transient lease query timeout"),
        {"action": "NOOP", "reason": "active lease healthy"},
        {
            "action": "PROVISIONED",
            "job_id": "9001",
            "nodes": 2,
            "wall_time": "04:00:00",
            "reason": "submitted 2-node lease for pending sweep",
        },
        {
            "action": "EXCEEDS_MAX_WALL",
            "nodes": 1,
            "wall_time": "08:00:00",
            "reason": "pending job wall 8h exceeds partition max 4h",
        },
    ]
    tick_idx = 0
    opt_calls = 0
    turns: list[PlannerTurn] = []

    def on_lease_tick() -> Mapping[str, Any] | None:
        nonlocal tick_idx
        if not waiting_entered.is_set():
            return {"action": "NOOP", "reason": "no pending jobs yet"}
        with tick_lock:
            tick_times.append(time.monotonic())
            if tick_idx < len(tick_script):
                item = tick_script[tick_idx]
                tick_idx += 1
            else:
                item = {"action": "ALREADY_PENDING", "job_id": "9001", "reason": "queued"}
        if isinstance(item, Exception):
            raise item
        return item

    def plan(turn: PlannerTurn) -> PlannerAnswer:
        turns.append(turn)
        if len(turns) == 1:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "launch async gpu job",
                PerfGraph(tasks=[PerfTask(id="opt-lease", kind="optimize", goal="long gpu job")]),
            )
        if any("EXCEEDS_MAX_WALL" in txt for txt in turn.event_texts):
            assert turn.graph.by_id()["opt-lease"].status == "waiting_job"
            planner_saw_wall_warning.set()
            (spool / "done" / "job-lease.rc").write_text("0\n", encoding="utf-8")
            return PlannerAnswer("GRAPH_UPDATED", "will split sweep points", turn.graph)
        return PlannerAnswer("DONE", "all tasks completed")

    def run_task(task: PerfTask, resume_context: Mapping[str, Any] | None) -> WorkerOutcome:
        nonlocal opt_calls
        opt_calls += 1
        if opt_calls == 1:
            waiting_entered.set()
            return WorkerOutcome(
                "WAITING_JOB",
                summary="waiting on spool job",
                job_id="job-lease",
                spool=str(spool),
            )
        assert resume_context is not None
        assert resume_context["rc"] == 0
        return WorkerOutcome("CANDIDATE_READY", summary="finished after wakeup")

    orch = PerfGraphOrchestrator(
        CallbackPerfServices(plan_fn=plan, run_task_fn=run_task),
        ws,
        poll_s=0.01,
        event_window_s=900.0,
        on_lease_tick=on_lease_tick,
        lease_tick_interval_s=0.025,
    )
    assert orch.run() == "done"
    assert planner_saw_wall_warning.is_set()
    assert len(tick_times) >= 4
    gaps = [b - a for a, b in zip(tick_times, tick_times[1:])]
    assert all(gap >= 0.015 for gap in gaps), f"on_lease_tick was not throttled: {gaps}"

    ms_path = ws / MILESTONES_FILENAME
    assert ms_path.is_file()
    records = [
        json.loads(line)
        for line in ms_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    provisioned = [r for r in records if r.get("event") == "LEASE_PROVISIONED"]
    warnings = [r for r in records if r.get("event") == "LEASE_CAPACITY_WARNING"]
    assert len(provisioned) == 1
    assert provisioned[0]["job_id"] == "9001"
    assert provisioned[0]["nodes"] == 2
    assert provisioned[0]["wall_time"] == "04:00:00"
    assert len(warnings) == 1
    assert warnings[0]["wall_time"] == "08:00:00"

    # Also verify PAUSED with no in-flight demand skips on_lease_tick.
    ws_pause = tmp_path / "ws_lease_pause"
    request_pause(ws_pause, reason="operator idle pause")
    paused_ticks: list[float] = []

    def _unpause_later() -> None:
        time.sleep(0.08)
        assert len(paused_ticks) == 0, f"on_lease_tick fired while paused-idle: {paused_ticks}"
        request_resume(ws_pause)

    t = threading.Thread(target=_unpause_later, daemon=True)
    t.start()
    orch_pause = PerfGraphOrchestrator(
        CallbackPerfServices(
            plan_fn=lambda _turn: PlannerAnswer("DONE", "done after resume"),
            run_task_fn=lambda _task, _ctx: WorkerOutcome("DONE"),
        ),
        ws_pause,
        poll_s=0.01,
        event_window_s=0.0,
        on_lease_tick=lambda: (paused_ticks.append(time.monotonic()), None)[1],
        lease_tick_interval_s=0.02,
    )
    assert orch_pause.run() == "done"
    t.join(timeout=5.0)


def test_force_stop_sets_stop_event_cancels_futures_and_shuts_down_without_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--force stop sets stop_event immediately and shuts down pools with wait=False, cancel_futures=True."""
    from concurrent.futures import ThreadPoolExecutor

    from agent_flow.workflows.perf_optimize_v2.run.orchestrator import request_stop

    ws = tmp_path / "ws_force_shutdown"
    worker_started = threading.Event()
    worker_release = threading.Event()
    worker_saw_stop_event = threading.Event()
    dirty_write_attempted = threading.Event()
    shutdown_calls: list[tuple[bool, bool]] = []

    orig_shutdown = ThreadPoolExecutor.shutdown

    def _spy_shutdown(
        self: ThreadPoolExecutor,
        wait: bool = True,
        *,
        cancel_futures: bool = False,
    ) -> None:
        shutdown_calls.append((wait, cancel_futures))
        orig_shutdown(self, wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(ThreadPoolExecutor, "shutdown", _spy_shutdown)

    orch_ref: list[PerfGraphOrchestrator] = []

    def plan(turn: PlannerTurn) -> PlannerAnswer:
        if not turn.graph.tasks:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "launch blocked worker",
                PerfGraph(
                    tasks=[
                        PerfTask(id="t-block", kind="optimize", goal="long running"),
                        PerfTask(id="t-queued", kind="optimize", goal="queued second"),
                    ]
                ),
            )
        return PlannerAnswer("DONE", "done")

    def run_task(task: PerfTask, _ctx: Mapping[str, Any] | None) -> WorkerOutcome:
        if task.id == "t-block":
            worker_started.set()
            worker_release.wait(timeout=5.0)
            if orch_ref and orch_ref[0].stop_event.is_set():
                worker_saw_stop_event.set()
            else:
                dirty_write_attempted.set()
            return WorkerOutcome("CANDIDATE_READY", summary="late return")
        return WorkerOutcome("CANDIDATE_READY", summary="queued")

    def _trigger_force_stop() -> None:
        assert worker_started.wait(timeout=5.0)
        request_stop(ws, force=True, reason="force restart")

    stopper = threading.Thread(target=_trigger_force_stop, daemon=True)
    stopper.start()

    orch = PerfGraphOrchestrator(
        CallbackPerfServices(plan_fn=plan, run_task_fn=run_task),
        ws,
        max_parallel=2,
        poll_s=0.01,
        event_window_s=0.0,
    )
    orch_ref.append(orch)
    verdict = orch.run()
    assert verdict == "stopped"
    assert orch.is_force_stopped is True
    assert orch.stop_event.is_set() is True
    assert shutdown_calls == [(False, True), (False, True)]

    worker_release.set()
    stopper.join(timeout=5.0)
    assert worker_saw_stop_event.wait(timeout=2.0)
    assert not dirty_write_attempted.is_set()


def test_concurrency_starvation_wakes_planner_and_respects_cooldown(tmp_path: Path) -> None:
    """Sustained ready==0, pending>=2, active<max_parallel wakes Planner once and honors cooldown."""
    from agent_flow.workflows.perf_optimize_v2.run.orchestrator import CONCURRENCY_STARVATION_KIND

    ws = tmp_path / "ws_starvation"
    release_blocker = threading.Event()
    starvation_seen = threading.Event()
    logs: list[str] = []
    turns: list[PlannerTurn] = []

    def plan(turn: PlannerTurn) -> PlannerAnswer:
        turns.append(turn)
        if len(turns) == 1:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "serial chain creating concurrency starvation",
                PerfGraph(
                    tasks=[
                        PerfTask(id="blocker", kind="optimize", goal="long blocker", gpus=1),
                        PerfTask(
                            id="p1",
                            kind="optimize",
                            goal="blocked child 1",
                            depends_on=["blocker"],
                            gpus=1,
                        ),
                        PerfTask(
                            id="p2",
                            kind="optimize",
                            goal="blocked child 2",
                            depends_on=["blocker"],
                            gpus=1,
                        ),
                        PerfTask(
                            id="p3",
                            kind="verify_and_land",
                            goal="transitive child",
                            depends_on=["p1"],
                            gpus=0,
                        ),
                    ]
                ),
            )
        starv_events = [ev for ev in turn.events if ev.kind == CONCURRENCY_STARVATION_KIND]
        if starv_events:
            starv = starv_events[0]
            assert starv.urgent is True
            assert starv.payload["active_count"] == 1
            assert starv.payload["max_parallel"] == 4
            assert starv.payload["pending_count"] == 3
            assert starv.payload["top_blockers"][0]["blocker_id"] == "blocker"
            assert starv.payload["top_blockers"][0]["total_blocked"] == 3
            assert turn.max_parallel == 4
            starvation_seen.set()
            # Keep graph starved during cooldown window to verify Planner is not spammed.
            return PlannerAnswer("GRAPH_UPDATED", "keep serial deps for now", turn.graph)
        return PlannerAnswer("DONE", "all tasks completed")

    def run_task(task: PerfTask, _ctx: Mapping[str, Any] | None) -> WorkerOutcome:
        if task.id == "blocker":
            assert starvation_seen.wait(timeout=5.0), "CONCURRENCY_STARVATION did not wake planner!"
            # Stay starved well past another starvation_wake_s, but within starvation_cooldown_s.
            time.sleep(0.15)
            release_blocker.set()
            return WorkerOutcome("CANDIDATE_READY", summary="blocker done")
        return WorkerOutcome("CANDIDATE_READY", summary=f"{task.id} done")

    services = CallbackPerfServices(
        plan_fn=plan,
        run_task_fn=run_task,
        free_gpus_fn=lambda: 8,
        log_fn=logs.append,
    )
    orch = PerfGraphOrchestrator(
        services,
        ws,
        max_parallel=4,
        poll_s=0.01,
        event_window_s=900.0,
        starvation_wake_s=0.05,
        starvation_cooldown_s=1.0,
    )
    assert orch.run() == "done"
    assert release_blocker.is_set()
    assert starvation_seen.is_set()

    starvation_turns = [
        t for t in turns if any(ev.kind == CONCURRENCY_STARVATION_KIND for ev in t.events)
    ]
    assert len(starvation_turns) == 1, f"cooldown failed to prevent spam: {len(starvation_turns)}"
    assert any(
        "[starvation] waking planner: active=1/4, ready=0, pending=3, top_blockers=" in msg
        and "blocker(running, blocks=3)" in msg
        for msg in logs
    ), f"expected starvation log not found in {logs}"


def test_concurrency_starvation_waiting_job_and_disabled_mode(tmp_path: Path) -> None:
    """waiting_job counts toward active slots for starvation, and starvation_wake_s<=0 disables it."""
    from agent_flow.workflows.perf_optimize_v2.run.orchestrator import CONCURRENCY_STARVATION_KIND

    # 1. waiting_job holding 1/4 slots with 2 pending dependents triggers CONCURRENCY_STARVATION.
    ws = tmp_path / "ws_starv_wait"
    spool = tmp_path / "spool_starv_wait"
    (spool / "done").mkdir(parents=True)
    saw_waiting_starvation = threading.Event()
    calls = 0

    def plan_wait(turn: PlannerTurn) -> PlannerAnswer:
        if not turn.graph.tasks:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "waiting_job blocking two pending tasks",
                PerfGraph(
                    tasks=[
                        PerfTask(id="wj", kind="optimize", goal="async job"),
                        PerfTask(id="c1", kind="optimize", goal="child 1", depends_on=["wj"]),
                        PerfTask(id="c2", kind="optimize", goal="child 2", depends_on=["wj"]),
                    ]
                ),
            )
        starv = [ev for ev in turn.events if ev.kind == CONCURRENCY_STARVATION_KIND]
        if starv:
            assert starv[0].payload["active_count"] == 1
            assert starv[0].payload["pending_count"] == 2
            assert starv[0].payload["top_blockers"][0]["blocker_id"] == "wj"
            assert starv[0].payload["top_blockers"][0]["status"] == "waiting_job"
            saw_waiting_starvation.set()
            (spool / "done" / "job-wj.rc").write_text("0\n", encoding="utf-8")
            return PlannerAnswer("GRAPH_UPDATED", "unblocked job", turn.graph)
        return PlannerAnswer("DONE", "all done")

    def run_wait(task: PerfTask, resume_context: Mapping[str, Any] | None) -> WorkerOutcome:
        nonlocal calls
        if task.id == "wj":
            calls += 1
            if calls == 1:
                return WorkerOutcome(
                    "WAITING_JOB",
                    summary="submitted async job",
                    job_id="job-wj",
                    spool=str(spool),
                )
            assert resume_context is not None
            return WorkerOutcome("CANDIDATE_READY", summary="resumed done")
        return WorkerOutcome("CANDIDATE_READY", summary=f"{task.id} done")

    orch_wait = PerfGraphOrchestrator(
        CallbackPerfServices(plan_fn=plan_wait, run_task_fn=run_wait),
        ws,
        max_parallel=4,
        poll_s=0.01,
        event_window_s=900.0,
        starvation_wake_s=0.04,
        starvation_cooldown_s=1.0,
    )
    assert orch_wait.run() == "done"
    assert saw_waiting_starvation.is_set()

    # 2. starvation_wake_s <= 0 disables automatic starvation wakeups completely.
    ws_off = tmp_path / "ws_starv_off"
    off_turns: list[PlannerTurn] = []

    def plan_off(turn: PlannerTurn) -> PlannerAnswer:
        off_turns.append(turn)
        if len(off_turns) == 1:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "serial chain with starvation disabled",
                PerfGraph(
                    tasks=[
                        PerfTask(id="b", kind="optimize", goal="slow"),
                        PerfTask(id="d1", kind="optimize", goal="d1", depends_on=["b"]),
                        PerfTask(id="d2", kind="optimize", goal="d2", depends_on=["b"]),
                    ]
                ),
            )
        return PlannerAnswer("DONE", "done")

    def run_off(task: PerfTask, _ctx: Mapping[str, Any] | None) -> WorkerOutcome:
        if task.id == "b":
            time.sleep(0.08)
        return WorkerOutcome("CANDIDATE_READY", summary=f"{task.id} done")

    orch_off = PerfGraphOrchestrator(
        CallbackPerfServices(plan_fn=plan_off, run_task_fn=run_off),
        ws_off,
        max_parallel=4,
        poll_s=0.01,
        event_window_s=900.0,
        starvation_wake_s=0.0,
    )
    assert orch_off.run() == "done"
    assert not any(
        ev.kind == CONCURRENCY_STARVATION_KIND for turn in off_turns for ev in turn.events
    )


def test_ten_slot_budget_and_reserved_executor_slot_under_full_worker_load(tmp_path: Path) -> None:
    """10-slot budget reserves 1 Planner + 1 Executor + 8 Workers without contention."""
    from agent_flow.workflows.perf_optimize_v2.run.orchestrator import (
        DEFAULT_MAX_PARALLEL_TASKS,
        post_feedback,
    )

    assert DEFAULT_MAX_PARALLEL_TASKS == 10

    # 1. Backward compatibility: omitting on_executor_incident keeps 1 Planner + (N-1) Workers.
    legacy_orch = PerfGraphOrchestrator(
        CallbackPerfServices(
            plan_fn=lambda _t: PlannerAnswer("DONE", "done"),
            run_task_fn=lambda _task, _ctx: WorkerOutcome("CANDIDATE_READY", summary="ok"),
        ),
        tmp_path / "ws_legacy",
        max_parallel=4,
    )
    assert legacy_orch.reserve_executor_slot is False
    assert legacy_orch.slot_budget() == {
        "max_parallel": 4,
        "worker_slots": 3,
        "planner_reserved": 1,
        "executor_reserved": 0,
    }

    # 2. 10-slot budget with Executor enabled: 8 workers saturated simultaneously while
    #    Executor and Planner BOTH execute immediately in their dedicated reserved slots.
    ws = tmp_path / "ws_ten_slots"
    all_eight_active = threading.Event()
    release_workers = threading.Event()
    executor_ran = threading.Event()
    planner_woke_concurrently = threading.Event()

    state_lock = threading.Lock()
    active_workers = 0
    peak_workers = 0
    executor_batches: list[list[dict[str, Any]]] = []
    planner_turns: list[PlannerTurn] = []
    orch_ref: list[PerfGraphOrchestrator] = []

    def on_executor(batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        with state_lock:
            assert active_workers == 8, f"expected 8 saturated workers, saw {active_workers}"
        executor_batches.append([dict(item) for item in batch])
        executor_ran.set()
        return {
            "decision": "OPS_ACTION_APPLIED",
            "summary": "quarantined node-bad-01",
            "bad_nodes": [{"site_id": "site-a", "node_name": "node-bad-01"}],
        }

    def plan(turn: PlannerTurn) -> PlannerAnswer:
        planner_turns.append(turn)
        assert turn.max_parallel == 10
        assert turn.worker_slots == 8
        assert turn.planner_reserved == 1
        assert turn.executor_reserved == 1
        assert turn.resources["max_parallel"] == 10
        assert turn.resources["worker_slots"] == 8
        assert turn.resources["planner_reserved"] == 1
        assert turn.resources["executor_reserved"] == 1

        if len(planner_turns) == 1:
            return PlannerAnswer(
                "GRAPH_UPDATED",
                "launch 9 independent workers to saturate 8 worker slots",
                PerfGraph(
                    tasks=[
                        PerfTask(id=f"w{i}", kind="optimize", goal=f"worker {i}", gpus=1)
                        for i in range(9)
                    ]
                ),
            )
        if any(ev.kind == "operator" for ev in turn.events):
            with state_lock:
                assert active_workers == 8
            planner_woke_concurrently.set()
            return PlannerAnswer("GRAPH_UPDATED", "ack operator steer", turn.graph)
        return PlannerAnswer("DONE", "all 9 tasks completed")

    def run_task(task: PerfTask, _ctx: Mapping[str, Any] | None) -> WorkerOutcome:
        nonlocal active_workers, peak_workers
        with state_lock:
            active_workers += 1
            peak_workers = max(peak_workers, active_workers)
            reached_eight = active_workers == 8
        if reached_eight:
            all_eight_active.set()
        if task.id != "w8":
            assert release_workers.wait(timeout=5.0), f"worker {task.id} timed out"
        with state_lock:
            active_workers -= 1
        return WorkerOutcome("CANDIDATE_READY", summary=f"{task.id} done")

    def _trigger_concurrent_ops_and_planner() -> None:
        assert all_eight_active.wait(timeout=5.0), "8 worker slots never saturated"
        # Give the loop a brief beat to verify w8 does NOT steal a 9th worker slot.
        time.sleep(0.05)
        with state_lock:
            assert peak_workers == 8
        assert orch_ref[0].queue_executor_incident(
            {"kind": "INFRA_FAULT", "site_id": "site-a", "reason": "Xid 79 on node-bad-01"}
        )
        post_feedback(ws, "urgent planner steer while 8 workers saturated", now=True)
        assert executor_ran.wait(timeout=5.0), "Executor slot failed to wake under 8-worker load"
        assert planner_woke_concurrently.wait(timeout=5.0), "Planner slot blocked under load"
        release_workers.set()

    driver = threading.Thread(target=_trigger_concurrent_ops_and_planner, daemon=True)
    driver.start()

    orch = PerfGraphOrchestrator(
        CallbackPerfServices(plan_fn=plan, run_task_fn=run_task, free_gpus_fn=lambda: 16),
        ws,
        max_parallel=DEFAULT_MAX_PARALLEL_TASKS,
        poll_s=0.01,
        event_window_s=900.0,
        on_executor_incident=on_executor,
        executor_cooldown_s=0.0,
    )
    orch_ref.append(orch)
    assert orch.slot_budget() == {
        "max_parallel": 10,
        "worker_slots": 8,
        "planner_reserved": 1,
        "executor_reserved": 1,
    }
    assert orch.run() == "done"
    driver.join(timeout=5.0)
    assert peak_workers == 8
    assert len(executor_batches) == 1
    assert executor_batches[0][0]["kind"] == "INFRA_FAULT"

    # 3. Zero-token silent standby: when no incident is queued, Executor is never invoked.
    silent_calls: list[Any] = []
    silent_orch = PerfGraphOrchestrator(
        CallbackPerfServices(
            plan_fn=lambda t: (
                PlannerAnswer(
                    "GRAPH_UPDATED",
                    "one task",
                    PerfGraph(tasks=[PerfTask(id="solo", kind="optimize", goal="solo")]),
                )
                if not t.graph.tasks
                else PlannerAnswer("DONE", "done")
            ),
            run_task_fn=lambda _task, _ctx: WorkerOutcome("CANDIDATE_READY", summary="ok"),
        ),
        tmp_path / "ws_silent_exec",
        max_parallel=10,
        poll_s=0.01,
        event_window_s=0.0,
        on_executor_incident=lambda b: silent_calls.append(b),
    )
    assert silent_orch.run() == "done"
    assert silent_calls == []
