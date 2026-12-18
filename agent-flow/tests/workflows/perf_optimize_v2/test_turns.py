# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU unit tests for ``agents/turns.py`` and ``agents/primers.py``."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import pytest
import yaml

from agent_flow.backends.base import Backend, BackendClient, ResultEvent
from agent_flow.types import AgentTextEvent, SessionInitEvent, ToolCallEvent, UsageInfo
from agent_flow.workflows.perf_optimize_v2.agents.decisions import DecisionValidationError
from agent_flow.workflows.perf_optimize_v2.agents.primers import (
    MAX_SUMMARY_LINES,
    PRIMED_ROLES,
    PrimerManager,
    can_fork,
    cap_summary_lines,
    prepare_turn_prompt,
    primer_cache_key,
    summary_path,
)
from agent_flow.workflows.perf_optimize_v2.agents.roles import RoleAgentConfig
from agent_flow.workflows.perf_optimize_v2.agents.turns import (
    DEFAULT_ROLE_TURN_TIMEOUTS,
    AgentGate,
    InProcessTurnExecutor,
    Priority,
    TurnExecutionError,
    TurnRequest,
    TurnTimeout,
    adopt_answered,
    allocate_decision_path,
    decision_dispatch_path,
    find_adoptable_decision,
    mark_decision_consumed,
    mark_decision_dispatch,
    read_and_validate_decision,
    read_dispatch_identity,
)
from agent_flow.workflows.perf_optimize_v2.run.blackboard import BlackboardStore


class _FakeClient(BackendClient):
    def __init__(
        self,
        handler: Callable[[str], list[Any]],
        *,
        session_id: str | None = "sess-fake-1",
        fork_degraded: bool = False,
        delay_s: float = 0.0,
    ) -> None:
        self._handler = handler
        self.session_id = session_id
        self.fork_degraded = fork_degraded
        self._delay_s = delay_s

    async def send_message(self, message: str) -> AsyncIterator[Any]:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        for ev in self._handler(message):
            yield ev


class _FakeBackend(Backend):
    def __init__(
        self,
        handler: Callable[[str, dict[str, Any]], list[Any]],
        *,
        session_id: str | None = "sess-fake-1",
        degrade_fork: bool = False,
        reject_fork_not_implemented: bool = False,
        delay_s: float = 0.0,
    ) -> None:
        self._handler = handler
        self._session_id = session_id
        self._degrade_fork = degrade_fork
        self._reject_fork_not_implemented = reject_fork_not_implemented
        self._delay_s = delay_s
        self.calls: list[dict[str, Any]] = []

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
        call_info: dict[str, Any] = {
            "system_prompt": system_prompt,
            "model": model,
            "cwd": cwd,
            "fork_from": fork_from,
            "sent_prompts": [],
        }
        self.calls.append(call_info)
        if fork_from is not None and self._reject_fork_not_implemented:
            raise NotImplementedError("backend does not support session/fork")
        fork_degraded = bool(fork_from is not None and self._degrade_fork)

        def _handle(msg: str) -> list[Any]:
            call_info["sent_prompts"].append(msg)
            return self._handler(msg, call_info)

        yield _FakeClient(
            _handle,
            session_id=self._session_id,
            fork_degraded=fork_degraded,
            delay_s=self._delay_s,
        )


def test_zero_sdk_top_level_imports() -> None:
    """Importing perf_optimize_v2 runtime modules must never eagerly load claude/codex SDKs."""
    import agent_flow.workflows.perf_optimize_v2.agents.primers  # noqa: F401
    import agent_flow.workflows.perf_optimize_v2.agents.prompts  # noqa: F401
    import agent_flow.workflows.perf_optimize_v2.agents.turns  # noqa: F401
    import agent_flow.workflows.perf_optimize_v2.cli  # noqa: F401
    import agent_flow.workflows.perf_optimize_v2.run.workflow  # noqa: F401

    assert "claude_agent_sdk" not in sys.modules
    assert "openai_codex" not in sys.modules


def test_dispatched_excl_anti_stale_mtime_and_validation(tmp_path: Path) -> None:
    decision_path = tmp_path / "tasks" / "opt-1" / "decisions" / "optimizer-a1-001.yaml"
    identity = {"task_id": "opt-1", "attempt": 1, "role": "optimizer", "turn_id": "001-optimizer"}

    dispatch_path = mark_decision_dispatch(decision_path, identity)
    assert dispatch_path == decision_dispatch_path(decision_path)
    assert dispatch_path.is_file()

    # O_CREAT | O_EXCL rejects duplicate claim on the same decision path.
    with pytest.raises(FileExistsError):
        mark_decision_dispatch(decision_path, identity)

    recorded = read_dispatch_identity(dispatch_path)
    assert recorded is not None
    assert recorded["task_id"] == "opt-1"
    assert recorded["attempt"] == 1
    assert recorded["role"] == "optimizer"
    assert recorded["turn_id"] == "001-optimizer"

    # Stale decision file predating .dispatched is rejected (returns None).
    decision_path.write_text(
        yaml.safe_dump({"decision": "CANDIDATE_READY", "summary": "old turn"}),
        encoding="utf-8",
    )
    disp_mtime = dispatch_path.stat().st_mtime
    os.utime(decision_path, (disp_mtime - 10.0, disp_mtime - 10.0))
    assert read_and_validate_decision("optimizer", decision_path, dispatch_path) is None

    # Fresh decision file newer than .dispatched validates cleanly.
    decision_path.write_text(
        yaml.safe_dump(
            {
                "decision": "WAITING_JOB",
                "summary": "submitted bench job",
                "job_id": "job-99",
                "resume_hint": "check receipt",
            }
        ),
        encoding="utf-8",
    )
    os.utime(decision_path, (disp_mtime + 2.0, disp_mtime + 2.0))
    validated = read_and_validate_decision("optimizer", decision_path, dispatch_path)
    assert validated is not None
    assert validated["decision"] == "WAITING_JOB"
    assert validated["job_id"] == "job-99"

    # Invalid decision payload fails closed-key validation when strict=True.
    decision_path.write_text(
        yaml.safe_dump({"decision": "WAITING_JOB", "summary": "missing job_id"}),
        encoding="utf-8",
    )
    os.utime(decision_path, (disp_mtime + 3.0, disp_mtime + 3.0))
    with pytest.raises(DecisionValidationError, match="job_id"):
        read_and_validate_decision("optimizer", decision_path, dispatch_path, strict=True)
    assert (
        read_and_validate_decision("optimizer", decision_path, dispatch_path, strict=False) is None
    )


def test_adopt_answered_crash_recovery_and_consumed_marker(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    dec_path, disp_path = allocate_decision_path(ws, "opt-crash", "optimizer", attempt=2)
    disp_mtime = disp_path.stat().st_mtime

    # Before decision file exists, nothing to adopt.
    assert adopt_answered("optimizer", dec_path, disp_path) is None

    # Agent writes valid decision before process crashes.
    dec_path.write_text(
        yaml.safe_dump(
            {
                "decision": "CANDIDATE_READY",
                "summary": "completed before crash",
                "commit_sha": "abc1234",
            }
        ),
        encoding="utf-8",
    )
    os.utime(dec_path, (disp_mtime + 1.0, disp_mtime + 1.0))

    # Wrong expected_identity does not adopt.
    assert (
        adopt_answered(
            "optimizer",
            dec_path,
            disp_path,
            expected_identity={"task_id": "other-task", "attempt": 2},
        )
        is None
    )

    # Matching crash restart adopts cleanly without re-running turn.
    adopted = find_adoptable_decision(ws, "opt-crash", "optimizer", attempt=2)
    assert adopted is not None
    assert adopted.decision == "CANDIDATE_READY"
    assert adopted.summary == "completed before crash"
    assert adopted.payload["commit_sha"] == "abc1234"

    # Once marked consumed, subsequent restarts do not re-adopt it.
    mark_decision_consumed(dec_path)
    assert adopt_answered("optimizer", dec_path, disp_path) is None
    assert find_adoptable_decision(ws, "opt-crash", "optimizer", attempt=2) is None


def test_turn_archive_and_blackboard_index_registration(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    bb = BlackboardStore(ws)
    dec_path, disp_path = allocate_decision_path(ws, "opt-arch", "optimizer", attempt=1)

    def _handler(_msg: str, _info: dict[str, Any]) -> list[Any]:
        dec_path.write_text(
            yaml.safe_dump(
                {
                    "decision": "CANDIDATE_READY",
                    "summary": "fused norm kernel ready",
                    "bench_receipt_path": "receipts/opt-arch.json",
                }
            ),
            encoding="utf-8",
        )
        return [
            SessionInitEvent(backend="devin", model="gemini-4", session_id="devin-sess-77"),
            ToolCallEvent(name="Write", input={"file_path": str(dec_path)}),
            AgentTextEvent(text="Done implementing fused norm."),
            ResultEvent(
                text="Done implementing fused norm.",
                session_id="devin-sess-77",
                usage=UsageInfo(input_tokens=100, output_tokens=20, total_tokens=120),
            ),
        ]

    backend = _FakeBackend(_handler, session_id="devin-sess-77")
    executor = InProcessTurnExecutor(workspace=ws, blackboard=bb, backend=backend)

    outcome = executor.run(
        TurnRequest(
            role="optimizer",
            task_id="opt-arch",
            task_kind="optimize",
            what="optimize norm",
            prompt="Optimize RMSNorm",
            system_prompt="You are optimizer.",
            backend="devin",
            model="gemini-4",
            decision_file=dec_path,
            dispatch_file=disp_path,
        )
    )

    assert outcome.status == "answered"
    assert outcome.session_id == "devin-sess-77"
    assert outcome.turn_id == "001-optimizer"
    assert outcome.turn_dir is not None
    for fname in (
        "request.json",
        "system.md",
        "prompt.md",
        "activity.log",
        "result.md",
        "outcome.json",
    ):
        assert (outcome.turn_dir / fname).is_file(), f"missing {fname}"

    req_json = json.loads((outcome.turn_dir / "request.json").read_text(encoding="utf-8"))
    assert req_json["task_id"] == "opt-arch"
    assert req_json["backend"] == "devin"
    out_json = json.loads((outcome.turn_dir / "outcome.json").read_text(encoding="utf-8"))
    assert out_json["session_id"] == "devin-sess-77"
    assert out_json["decision"] == "CANDIDATE_READY"
    assert out_json["usage"]["total_tokens"] == 120
    assert "Write" in (outcome.turn_dir / "activity.log").read_text(encoding="utf-8")

    # Verify registration in blackboard/index.yaml.
    index = bb.load_index()
    entry = index["tasks"]["opt-arch"]
    assert entry["turns_dir"] == str((ws / "tasks" / "opt-arch" / "turns").resolve())
    assert entry["summary"] == "fused norm kernel ready"
    assert entry["last_session_id"] == "devin-sess-77"
    assert "receipts/opt-arch.json" in entry["paths"]

    # Restarted executor continues turn numbering without clobbering 001-optimizer.
    executor2 = InProcessTurnExecutor(workspace=ws, blackboard=bb, backend=backend)
    outcome2 = executor2.run(
        TurnRequest(
            role="optimizer",
            task_id="opt-arch",
            task_kind="optimize",
            what="second turn",
            prompt="Continue",
            backend="devin",
            model="gemini-4",
        )
    )
    assert outcome2.turn_id == "002-optimizer"


def test_fork_degradation_devin_style_and_not_implemented_fallback(tmp_path: Path) -> None:
    ws = tmp_path / "ws"

    # Case 1: DevinBackend style (client.fork_degraded=True) switches to fallback_prompt.
    devin_like = _FakeBackend(
        lambda msg, _info: [ResultEvent(text=f"saw:{msg[:18]}", session_id="fresh-devin-1")],
        session_id="fresh-devin-1",
        degrade_fork=True,
    )
    exec_devin = InProcessTurnExecutor(workspace=ws, backend=devin_like)
    out1 = exec_devin.run(
        TurnRequest(
            role="optimizer",
            task_id="opt-fork1",
            what="fork degrade devin",
            prompt="SHORT_FORK_PROMPT",
            fallback_prompt="SUMMARY_INJECTED_FALLBACK_PROMPT",
            fork_from="primer-sess-1",
            backend="devin",
            model="gemini-4",
        )
    )
    assert out1.fork_degraded is True
    assert devin_like.calls[0]["sent_prompts"] == ["SUMMARY_INJECTED_FALLBACK_PROMPT"]

    # Case 2: Backend raising NotImplementedError retries with fork_from=None + fallback_prompt.
    reject_like = _FakeBackend(
        lambda msg, _info: [ResultEvent(text="ok", session_id="fresh-2")],
        session_id="fresh-2",
        reject_fork_not_implemented=True,
    )
    exec_reject = InProcessTurnExecutor(workspace=ws, backend=reject_like)
    out2 = exec_reject.run(
        TurnRequest(
            role="analyst",
            task_id="an-fork2",
            what="fork degrade error",
            prompt="SHORT_FORK_PROMPT",
            fallback_prompt="FALLBACK_SUMMARY",
            fork_from="primer-sess-2",
            backend="codex",
            model="gpt-6",
        )
    )
    assert out2.fork_degraded is True
    assert len(reject_like.calls) == 2
    assert reject_like.calls[0]["fork_from"] == "primer-sess-2"
    assert reject_like.calls[1]["fork_from"] is None
    assert reject_like.calls[1]["sent_prompts"] == ["FALLBACK_SUMMARY"]


def test_turn_timeout_and_empty_response_errors(tmp_path: Path) -> None:
    slow_backend = _FakeBackend(
        lambda _msg, _info: [ResultEvent(text="too late")],
        delay_s=0.3,
    )
    executor = InProcessTurnExecutor(workspace=tmp_path / "ws1", backend=slow_backend)
    with pytest.raises(TurnTimeout):
        executor.run(
            TurnRequest(
                role="optimizer",
                task_id="opt-slow",
                what="slow turn",
                prompt="hi",
                timeout_s=0.05,
            )
        )

    empty_backend = _FakeBackend(lambda _msg, _info: [])
    executor2 = InProcessTurnExecutor(workspace=tmp_path / "ws2", backend=empty_backend)
    with pytest.raises(TurnExecutionError, match="EmptyResponse"):
        executor2.run(TurnRequest(role="optimizer", task_id="opt-empty", what="empty", prompt="hi"))


def test_agent_gate_four_level_priority_and_planner_reserve() -> None:
    gate = AgentGate(capacity=2)  # 1 reserved planner slot + 1 worker task slot
    assert gate.task_slots == 1

    worker_entered = threading.Event()
    release_worker = threading.Event()
    planner_entered = threading.Event()
    order: list[str] = []

    def _run_required_blocker() -> None:
        with gate.slot(Priority.REQUIRED):
            worker_entered.set()
            release_worker.wait(timeout=5.0)

    def _run_planner() -> None:
        with gate.slot(Priority.PLANNER):
            planner_entered.set()

    def _run_waiter(label: str, prio: Priority, queued: threading.Event) -> None:
        queued.set()
        with gate.slot(prio):
            order.append(label)

    t_block = threading.Thread(target=_run_required_blocker)
    t_block.start()
    assert worker_entered.wait(timeout=2.0)

    # Planner MUST acquire its reserved slot immediately even though worker slot is saturated.
    t_plan = threading.Thread(target=_run_planner)
    t_plan.start()
    assert planner_entered.wait(timeout=2.0)
    t_plan.join(timeout=2.0)

    # Queue SIDE, REQUIRED, and CRITICAL waiters; CRITICAL must go ahead of REQUIRED > SIDE.
    q_side, q_req, q_crit = threading.Event(), threading.Event(), threading.Event()
    t_side = threading.Thread(target=_run_waiter, args=("side", Priority.SIDE, q_side))
    t_req = threading.Thread(target=_run_waiter, args=("required", Priority.REQUIRED, q_req))
    t_crit = threading.Thread(target=_run_waiter, args=("critical", Priority.CRITICAL, q_crit))
    t_side.start()
    t_req.start()
    t_crit.start()
    assert q_side.wait(2.0) and q_req.wait(2.0) and q_crit.wait(2.0)
    # Wait until all three threads are registered in gate._waiting.
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        wc = gate.waiting_counts()
        if wc[Priority.SIDE] == 1 and wc[Priority.REQUIRED] == 1 and wc[Priority.CRITICAL] == 1:
            break
        time.sleep(0.01)

    release_worker.set()
    for thr in (t_block, t_crit, t_req, t_side):
        thr.join(timeout=3.0)

    assert order == ["critical", "required", "side"]


def test_primers_cache_key_150_line_cap_and_devin_summary_fallback(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    repo = tmp_path / "repo"
    repo.mkdir()

    # SHA-256 cache key depends on (role, system_prompt_sha, backend, model).
    k1, _ = primer_cache_key("optimizer", "sys A", backend="devin", model="m1")
    k2, _ = primer_cache_key("optimizer", "sys B", backend="devin", model="m1")
    k3, _ = primer_cache_key("optimizer", "sys A", backend="claude-code", model="m1")
    k4, _ = primer_cache_key("optimizer", "sys A", backend="devin", model="m2")
    assert len({k1, k2, k3, k4}) == 4
    assert len(k1) == 64

    # 150-line cap works strictly.
    long_text = "\n".join(f"line {i}" for i in range(240))
    capped = cap_summary_lines(long_text)
    assert len(capped.splitlines()) == MAX_SUMMARY_LINES

    assert not can_fork("devin")
    assert can_fork("claude-code")
    assert can_fork("codex")

    call_count = [0]

    def _primer_handler(_msg: str, _info: dict[str, Any]) -> list[Any]:
        call_count[0] += 1
        body = "\n".join(f"- Fact {i}: symbol_{i}" for i in range(200))
        return [ResultEvent(text=body, session_id=f"primer-sess-{call_count[0]}")]

    executor = InProcessTurnExecutor(workspace=ws, backend=_FakeBackend(_primer_handler))
    pm = PrimerManager(ws, executor=executor)

    devin_agent = RoleAgentConfig(role="optimizer", backend="devin", model="gemini-4")
    rec = pm.prime_role(
        "optimizer",
        agent=devin_agent,
        system_prompt="SYS_OPT",
        repo=repo,
        commit="1234567890abcdef",
    )
    assert summary_path(ws, "optimizer").is_file()
    assert len(Path(rec.summary_path).read_text(encoding="utf-8").splitlines()) <= MAX_SUMMARY_LINES
    assert rec.primer_session_id is None  # devin cannot fork

    # Cache hit avoids re-running primer turn.
    rec_cached = pm.prime_role(
        "optimizer",
        agent=devin_agent,
        system_prompt="SYS_OPT",
        repo=repo,
        commit="1234567890abcdef",
    )
    assert rec_cached.cache_key == rec.cache_key
    assert call_count[0] == 1

    # Devin prepare_turn_prompt seamlessly injects primers/optimizer.md + git diff hint.
    prepared = prepare_turn_prompt(
        "optimizer",
        "TASK_BODY",
        primer=rec,
        backend="devin",
        current_commit="fedcba0987654321",
    )
    assert prepared.fork_from is None
    assert prepared.uses_summary_fallback is True
    assert "Fact 0: symbol_0" in prepared.prompt
    assert "git diff 1234567890ab" in prepared.prompt
    assert "TASK_BODY" in prepared.prompt

    # Claude-code primer keeps primer_session_id and prepares both fork + fallback_prompt.
    claude_agent = RoleAgentConfig(role="analyst", backend="claude-code", model="claude-opus")
    rec_claude = pm.prime_role(
        "analyst",
        agent=claude_agent,
        system_prompt="SYS_AN",
        repo=repo,
        commit="abcdef1234567890",
    )
    assert rec_claude.primer_session_id is not None
    prep_claude = prepare_turn_prompt(
        "analyst", "ANALYZE_BODY", primer=rec_claude, backend="claude-code"
    )
    assert prep_claude.fork_from == rec_claude.primer_session_id
    assert prep_claude.uses_summary_fallback is False
    assert "git diff abcdef123456" in prep_claude.prompt
    assert "Fact 0: symbol_0" in prep_claude.fallback_prompt

    # Challenger must never be primed.
    with pytest.raises(ValueError, match="not in PRIMED_ROLES"):
        pm.prime_role(
            "challenger",
            agent=RoleAgentConfig(role="challenger", backend="devin", model="m"),
            system_prompt="SYS",
            repo=repo,
            commit="abc",
        )

    # Background priming runs for remaining PRIMED_ROLES cleanly.
    role_agents = {
        r: RoleAgentConfig(role=r, backend="devin", model="gemini-4") for r in PRIMED_ROLES
    }
    futures, pool = pm.prime_in_background(
        role_agents=role_agents,
        system_prompts={r: f"SYS_{r}" for r in PRIMED_ROLES},
        repo=repo,
        commit="1111222233334444",
    )
    try:
        results = {r: f.result(timeout=5.0) for r, f in futures.items()}
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    assert set(results) == set(PRIMED_ROLES)
    assert all(res is not None for res in results.values())


def test_real_devin_backend_acp_subprocess_fork_degradation(tmp_path: Path) -> None:
    """Exercise real DevinBackend JSON-RPC stdio with InProcessTurnExecutor and fork degradation."""
    from agent_flow.backends.devin import DevinBackend

    ws = tmp_path / "ws_acp"
    dec_path, disp_path = allocate_decision_path(ws, "opt-acp", "optimizer", attempt=1)
    captured_prompt = tmp_path / "captured_prompt.txt"
    fake_acp = tmp_path / "fake_acp_server.py"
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
                "sessionId": "acp-sess-99",
                "configOptions": [
                    {{"id": "mode", "currentValue": "bypass", "options": [{{"value": "bypass"}}]}},
                ],
            }},
        }}
    elif method == "session/set_config_option":
        opt = {{"id": req["params"]["configId"], "currentValue": req["params"]["value"]}}
        resp = {{"jsonrpc": "2.0", "id": mid, "result": {{"configOptions": [opt]}}}}
    elif method == "session/prompt":
        prompt_text = req["params"]["prompt"][0]["text"]
        Path({str(captured_prompt)!r}).write_text(prompt_text, encoding="utf-8")
        Path({str(dec_path)!r}).write_text(
            "decision: CANDIDATE_READY\\nsummary: real acp turn ok\\n",
            encoding="utf-8",
        )
        note = {{
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {{
                "sessionId": "acp-sess-99",
                "update": {{
                    "sessionUpdate": "agent_message_chunk",
                    "content": {{"type": "text", "text": "ACP_DONE"}},
                }},
            }},
        }}
        sys.stdout.write(json.dumps(note) + "\\n")
        sys.stdout.flush()
        resp = {{
            "jsonrpc": "2.0",
            "id": mid,
            "result": {{"stopReason": "end_turn", "usage": {{"totalTokens": 42}}}},
        }}
    elif method == "session/close":
        resp = {{"jsonrpc": "2.0", "id": mid, "result": {{}}}}
    else:
        resp = {{"jsonrpc": "2.0", "id": mid, "error": {{"code": -32601, "message": "unknown"}}}}
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )

    real_devin = DevinBackend(command_prefix=(sys.executable, str(fake_acp)))
    executor = InProcessTurnExecutor(workspace=ws, backend=real_devin)
    outcome = executor.run(
        TurnRequest(
            role="optimizer",
            task_id="opt-acp",
            task_kind="optimize",
            what="real acp fork degrade",
            prompt="SHORT_FORK_ONLY",
            fallback_prompt="INJECTED_PRIMER_SUMMARY_FOR_DEVIN",
            system_prompt="You are optimizer.",
            backend="devin",
            model="gemini-4-neon-xhigh",
            cwd=ws,
            decision_file=dec_path,
            dispatch_file=disp_path,
            fork_from="nonexistent-parent-sess",
        )
    )
    assert outcome.status == "answered"
    assert outcome.session_id == "acp-sess-99"
    assert outcome.fork_degraded is True
    assert outcome.decision_payload is not None
    assert outcome.decision_payload["decision"] == "CANDIDATE_READY"
    assert "INJECTED_PRIMER_SUMMARY_FOR_DEVIN" in captured_prompt.read_text(encoding="utf-8")


def test_register_turn_and_record_task_artifact_preserve_session_and_paths(tmp_path: Path) -> None:
    from agent_flow.workflows.perf_optimize_v2.agents.primers import build_primer_prompt
    from agent_flow.workflows.perf_optimize_v2.agents.turns import register_turn_in_index

    ws = tmp_path / "ws_idx"
    bb = BlackboardStore(ws)
    turn_dir = ws / "tasks" / "opt-merge" / "turns" / "001-optimizer"
    turn_dir.mkdir(parents=True)

    register_turn_in_index(
        bb,
        task_id="opt-merge",
        task_kind="optimize",
        role="optimizer",
        turn_id="001-optimizer",
        turn_dir=turn_dir,
        status="answered",
        summary="initial turn summary",
        session_id="sess-keep-42",
        artifact_paths=["tasks/opt-merge/decisions/optimizer-a1-001.yaml"],
    )

    # Orchestrator updates task status via record_task_artifact -> MUST NOT clobber last_session_id or paths!
    bb.record_task_artifact(
        "opt-merge",
        kind="optimize",
        status="done",
        paths=["receipts/opt-merge.json"],
        summary="completed cleanly",
    )

    entry = bb.load_index()["tasks"]["opt-merge"]
    assert entry["last_session_id"] == "sess-keep-42"
    assert entry["turns_dir"] == str(turn_dir.parent.resolve())
    assert entry["last_turn_id"] == "001-optimizer"
    assert entry["status"] == "done"
    assert entry["summary"] == "completed cleanly"
    assert "tasks/opt-merge/decisions/optimizer-a1-001.yaml" in entry["paths"]
    assert "receipts/opt-merge.json" in entry["paths"]
    assert str(turn_dir / "outcome.json") in entry["paths"]

    # Primer prompt explicitly enforces read-only rule and forbids writing receipts/.
    primer_txt = build_primer_prompt(
        "optimizer",
        repo=tmp_path / "repo",
        commit="abcdef123456",
        workspace=ws,
        summary_file=ws / "primers" / "optimizer.md",
        forks=False,
    )
    assert "Read-only rule" in primer_txt
    assert "receipts/" in primer_txt


def test_executor_default_role_turn_timeout(tmp_path: Path) -> None:
    """Executor role has an explicit 10-minute default turn timeout instead of 2h fallback."""
    assert DEFAULT_ROLE_TURN_TIMEOUTS["executor"] == 600.0
    turn_exec = InProcessTurnExecutor(workspace=tmp_path / "ws_exec_timeout")
    assert (
        turn_exec.timeout_for(
            TurnRequest(role="executor", task_id="executor", what="dispatch", prompt="run")
        )
        == 600.0
    )
    assert (
        turn_exec.timeout_for(
            TurnRequest(
                role="executor",
                task_id="executor",
                what="dispatch",
                prompt="run",
                timeout_s=480.0,
            )
        )
        == 480.0
    )
