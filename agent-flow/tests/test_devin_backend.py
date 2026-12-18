# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and live-gated tests for the pure-stdlib Devin ACP backend."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from agent_flow import (
    AgentLayer,
    AgentLayerConfig,
    AgentTextEvent,
    BackendConfig,
    SessionConfig,
    SessionInitEvent,
    ThinkingEvent,
    ToolCallEvent,
)
from agent_flow.agent_runtime import resolve_agent_config, validate_agents
from agent_flow.backends import create_backend
from agent_flow.backends.base import ResultEvent
from agent_flow.backends.devin import DevinBackend, spill_system_prompt, translate_mcp_servers
from agent_flow.config import DEVIN_DEFAULT_MODEL

_FAKE_ACP_SERVER = textwrap.dedent(
    """\
    import json
    import os
    import sys
    import time

    config = json.loads(os.environ["FAKE_ACP_CONFIG"])
    log_path = os.environ["FAKE_ACP_LOG"]
    records = []

    def record(entry):
        records.append(entry)
        with open(log_path, "w", encoding="utf-8") as fh:
            json.dump({"argv": sys.argv[1:], "events": records}, fh)

    def send(obj):
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", **obj}) + "\\n")
        sys.stdout.flush()

    mode_state = config.get("initial_mode", "accept-edits")
    thought_state = config.get("initial_thought", "high")
    model_state = config.get("resolved_model", "claude-opus-5-5-medium")
    turn_idx = 0

    def config_options():
        opts = [
            {
                "id": "mode",
                "category": "mode",
                "type": "select",
                "currentValue": mode_state,
                "options": [
                    {"value": v, "name": v}
                    for v in config.get("offered_modes", ["accept-edits", "smart", "bypass"])
                ],
            },
            {
                "id": "model",
                "category": "model",
                "type": "select",
                "currentValue": model_state,
                "options": [{"value": model_state, "name": model_state}],
            },
        ]
        if config.get("include_thought_level", True):
            opts.append(
                {
                    "id": "thought_level",
                    "category": "thought_level",
                    "type": "select",
                    "currentValue": thought_state,
                    "options": [
                        {"value": v, "name": v}
                        for v in config.get("offered_thoughts", ["low", "medium", "high", "xhigh"])
                    ],
                }
            )
        return opts

    def emit_session_metadata(session_id):
        if config.get("emit_plugins", True):
            send(
                {
                    "method": "session/update",
                    "params": {
                        "sessionId": session_id,
                        "update": {
                            "sessionUpdate": "session_info_update",
                            "_meta": {
                                "cognition.ai/eventType": "plugins_activated",
                                "cognition.ai/activatedPlugins": [
                                    {"name": "Playbooks"},
                                    {"name": "default"},
                                ],
                            },
                        },
                    },
                }
            )
        if config.get("emit_commands", True):
            send(
                {
                    "method": "session/update",
                    "params": {
                        "sessionId": session_id,
                        "update": {
                            "sessionUpdate": "available_commands_update",
                            "availableCommands": [
                                {"name": "login", "_meta": {"cognition.ai/category": "Account"}},
                                {"name": "compact", "_meta": {"cognition.ai/category": "Session"}},
                                {
                                    "name": "perf-analysis",
                                    "_meta": {"cognition.ai/category": "Skills"},
                                },
                                {
                                    "name": "slurm-driver-lease",
                                    "_meta": {"cognition.ai/category": "Skills"},
                                },
                            ],
                        },
                    },
                }
            )

    def read_client_response():
        line = sys.stdin.readline()
        if not line:
            return None
        msg = json.loads(line)
        record({"client_reply": msg})
        return msg

    session_counter = 0

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        msg = json.loads(raw)
        record(msg)

        if "method" not in msg:
            continue

        method = msg["method"]
        req_id = msg.get("id")
        params = msg.get("params") or {}

        if method == "initialize":
            caps = {
                "loadSession": True,
                "mcpCapabilities": config.get("mcp_caps", {"http": True, "sse": True}),
                "sessionCapabilities": {"list": {}, "close": {}},
            }
            if config.get("advertise_fork", False):
                caps["sessionCapabilities"]["fork"] = {}
            send(
                {
                    "id": req_id,
                    "result": {
                        "protocolVersion": 1,
                        "agentCapabilities": caps,
                        "agentInfo": {"name": "fake-devin", "version": "0.0.1"},
                    },
                }
            )
        elif method == "session/new":
            session_counter += 1
            sid = config.get("session_id", f"fake-session-{session_counter}")
            send(
                {
                    "id": req_id,
                    "result": {
                        "sessionId": sid,
                        "modes": {"currentModeId": mode_state},
                        "configOptions": config_options(),
                    },
                }
            )
            emit_session_metadata(sid)
        elif method == "session/fork":
            if config.get("fork_method_not_found", False):
                send({"id": req_id, "error": {"code": -32601, "message": "Method not found"}})
            else:
                parent = params.get("sessionId", "parent")
                sid = f"forked-from-{parent}"
                send(
                    {
                        "id": req_id,
                        "result": {
                            "sessionId": sid,
                            "modes": {"currentModeId": mode_state},
                            "configOptions": config_options(),
                        },
                    }
                )
                emit_session_metadata(sid)
        elif method == "session/set_config_option":
            cid = params.get("configId")
            val = params.get("value")
            if cid == "mode":
                if val == "bypass" and config.get("bypass_rpc_error", False):
                    send({"id": req_id, "error": {"code": -32000, "message": "bypass disabled"}})
                    continue
                if val == "bypass" and config.get("bypass_silent_reset", False):
                    mode_state = "accept-edits"
                else:
                    mode_state = val
            elif cid == "thought_level":
                thought_state = val
            send({"id": req_id, "result": {"configOptions": config_options()}})
        elif method == "session/prompt":
            turn_idx += 1
            sid = params["sessionId"]
            scenario = config.get("scenario", "basic")

            if scenario == "crash_mid_turn":
                sys.stderr.write("FATAL: synthetic worker crash\\n")
                sys.stderr.flush()
                sys.exit(42)

            if scenario == "rpc_error":
                send({"id": req_id, "error": {"code": -32005, "message": "provider failure"}})
                continue

            if scenario in {"hang_until_cancel", "hang_after_tool_call"}:
                if scenario == "hang_after_tool_call":
                    send(
                        {
                            "method": "session/update",
                            "params": {
                                "sessionId": sid,
                                "update": {
                                    "sessionUpdate": "tool_call",
                                    "toolCallId": "call-hang-1",
                                    "title": "Running long cmd",
                                    "kind": "execute",
                                    "rawInput": {"command": "sleep 60"},
                                    "_meta": {"cognition.ai/inferenceToolName": "exec"},
                                },
                            },
                        }
                    )
                # Block until session/cancel arrives on stdin, then exit cleanly.
                for next_line in sys.stdin:
                    next_line = next_line.strip()
                    if not next_line:
                        continue
                    cancel_msg = json.loads(next_line)
                    record(cancel_msg)
                    if cancel_msg.get("method") == "session/cancel":
                        send({"id": req_id, "result": {"stopReason": "cancelled"}})
                        break
                continue

            if scenario == "rich_stream":
                send(
                    {
                        "method": "session/update",
                        "params": {
                            "sessionId": sid,
                            "update": {
                                "sessionUpdate": "agent_thought_chunk",
                                "content": {"type": "text", "text": "Step 1: "},
                            },
                        },
                    }
                )
                send(
                    {
                        "method": "session/update",
                        "params": {
                            "sessionId": sid,
                            "update": {
                                "sessionUpdate": "agent_thought_chunk",
                                "content": {"type": "text", "text": "check file"},
                            },
                        },
                    }
                )
                send(
                    {
                        "method": "_cognition.ai/thinking_complete",
                        "params": {"sessionId": sid},
                    }
                )
                send(
                    {
                        "method": "session/update",
                        "params": {
                            "sessionId": sid,
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": "Running "},
                            },
                        },
                    }
                )
                send(
                    {
                        "method": "session/update",
                        "params": {
                            "sessionId": sid,
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": "checks..."},
                            },
                        },
                    }
                )
                # Duplicate toolCallId should be emitted only once.
                for _ in range(2):
                    send(
                        {
                            "method": "session/update",
                            "params": {
                                "sessionId": sid,
                                "update": {
                                    "sessionUpdate": "tool_call",
                                    "toolCallId": "call-exec-1",
                                    "title": "Ran ls",
                                    "kind": "execute",
                                    "rawInput": {"command": "ls -la"},
                                    "_meta": {"cognition.ai/inferenceToolName": "exec"},
                                },
                            },
                        }
                    )
                send(
                    {
                        "method": "session/update",
                        "params": {
                            "sessionId": sid,
                            "update": {
                                "sessionUpdate": "tool_call",
                                "toolCallId": "call-write-1",
                                "title": "Wrote decision.yaml",
                                "kind": "edit",
                                "rawInput": {"file_path": "/tmp/decision.yaml", "content": "ok: 1"},
                                "_meta": {"cognition.ai/inferenceToolName": "write"},
                            },
                        },
                    }
                )
                send(
                    {
                        "method": "session/update",
                        "params": {
                            "sessionId": sid,
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": "FINAL_"},
                            },
                        },
                    }
                )
                send(
                    {
                        "method": "session/update",
                        "params": {
                            "sessionId": sid,
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": "ANSWER"},
                            },
                        },
                    }
                )
                send(
                    {
                        "method": "session/update",
                        "params": {
                            "sessionId": sid,
                            "update": {
                                "sessionUpdate": "usage_update",
                                "used": 25000,
                                "size": 100000,
                            },
                        },
                    }
                )
                send(
                    {
                        "method": "_cognition.ai/agent_stopped",
                        "params": {"sessionId": sid, "stats": {"totalTimeMs": 1234}},
                    }
                )
                send(
                    {
                        "id": req_id,
                        "result": {
                            "stopReason": "end_turn",
                            "usage": {
                                "inputTokens": 200,
                                "outputTokens": 50,
                                "cachedReadTokens": 100,
                                "cachedWriteTokens": 20,
                                "totalTokens": 250,
                            },
                        },
                    }
                )
                continue

            if scenario == "permission_request":
                # Also exercise an unknown server request with a UUID string id.
                send(
                    {
                        "id": "uuid-unknown-req-1",
                        "method": "custom/unknown_request",
                        "params": {},
                    }
                )
                read_client_response()

                perm_options = config.get(
                    "perm_options",
                    [
                        {"optionId": "allow_once", "name": "Allow", "kind": "allow_once"},
                        {"optionId": "reject_once", "name": "Reject", "kind": "reject_once"},
                    ],
                )
                send(
                    {
                        "id": "4bcf3c54-989d-4930-93fc-319b5163677a",
                        "method": "session/request_permission",
                        "params": {
                            "sessionId": sid,
                            "toolCall": {
                                "toolCallId": "call-perm-1",
                                "_meta": {
                                    "cognition.ai/editableCommand": "rm -rf /tmp/x",
                                    "cognition.ai/permissionRule": "Exec(rm)",
                                },
                            },
                            "options": perm_options,
                        },
                    }
                )
                read_client_response()
                send(
                    {
                        "method": "session/update",
                        "params": {
                            "sessionId": sid,
                            "update": {
                                "sessionUpdate": "tool_call_update",
                                "toolCallId": "call-perm-1",
                                "status": "failed",
                                "_meta": {"cognition.ai/rejected": True},
                            },
                        },
                    }
                )
                send(
                    {
                        "method": "session/update",
                        "params": {
                            "sessionId": sid,
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": "Permission denied."},
                            },
                        },
                    }
                )
                send({"id": req_id, "result": {"stopReason": "end_turn", "usage": {}}})
                continue

            if scenario == "non_end_turn":
                send(
                    {
                        "method": "session/update",
                        "params": {
                            "sessionId": sid,
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": "partial"},
                            },
                        },
                    }
                )
                send({"id": req_id, "result": {"stopReason": "refusal", "usage": {}}})
                continue

            # Default echo / multi-turn scenario.
            prompt_text = params["prompt"][0]["text"]
            send(
                {
                    "method": "session/update",
                    "params": {
                        "sessionId": sid,
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": f"turn-{turn_idx}:{prompt_text}"},
                        },
                    },
                }
            )
            send(
                {
                    "id": req_id,
                    "result": {
                        "stopReason": "end_turn",
                        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
                    },
                }
            )
        elif method == "session/close":
            send({"id": req_id, "result": {}})
        else:
            send({"id": req_id, "error": {"code": -32601, "message": f"Unknown {method}"}})
    """
)


def _setup_fake_acp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config: dict[str, Any] | None = None,
) -> tuple[tuple[str, ...], Path]:
    script = tmp_path / "fake_devin_acp.py"
    script.write_text(_FAKE_ACP_SERVER, encoding="utf-8")
    log_path = tmp_path / "acp_log.json"
    monkeypatch.setenv("FAKE_ACP_CONFIG", json.dumps(config or {}))
    monkeypatch.setenv("FAKE_ACP_LOG", str(log_path))
    return (sys.executable, str(script)), log_path


def _read_log(log_path: Path) -> dict[str, Any]:
    return json.loads(log_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Lazy import isolation & config / agent_runtime registration
# ---------------------------------------------------------------------------


def test_lazy_import_isolation_without_external_sdks() -> None:
    """Importing agent_flow and creating DevinBackend never touches Claude/Codex SDKs."""
    probe = textwrap.dedent(
        """\
        import sys

        class BlockExternalSdks:
            def find_spec(self, fullname, path, target=None):
                root = fullname.split(".")[0]
                if root in {"claude_agent_sdk", "openai_codex"}:
                    raise ImportError(f"Blocked external SDK import: {fullname}")
                return None

        sys.meta_path.insert(0, BlockExternalSdks())

        import agent_flow
        from agent_flow import BackendConfig
        from agent_flow.backends import create_backend

        backend = create_backend(
            BackendConfig(kind="devin", model="claude-opus-5-5", reasoning_effort="high")
        )
        assert backend.__class__.__name__ == "DevinBackend"
        assert backend.reasoning_effort() == "high"
        assert "agent_flow.backends.claude_code" not in sys.modules
        assert "agent_flow.backends.codex" not in sys.modules
        assert "claude_agent_sdk" not in sys.modules
        assert "openai_codex" not in sys.modules
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_create_backend_devin_and_unknown() -> None:
    backend = create_backend(
        BackendConfig(
            kind="devin",
            model="claude-opus-5-5",
            reasoning_effort="medium",
            disabled_skills=("unused-skill",),
            writable_roots=("/tmp",),
            plugins=False,
        )
    )
    assert isinstance(backend, DevinBackend)
    assert backend.reasoning_effort() == "medium"

    bare = create_backend("devin")
    assert isinstance(bare, DevinBackend)
    assert bare.reasoning_effort() == ""

    with pytest.raises(ValueError, match="Unknown backend"):
        create_backend("nonexistent-backend")


def test_agent_runtime_registers_devin_backend() -> None:
    roles = ("planner", "analyst", "optimizer")
    spec = {
        "agents": {
            "defaults": {"backend": "claude-code", "model": "claude-test"},
            "roles": {
                "planner": {"backend": "devin", "reasoning_effort": "high"},
                "optimizer": {"backend": "devin", "model": "gemini-4-neon-high"},
            },
        }
    }
    assert validate_agents(spec, roles) == []

    planner = resolve_agent_config(spec, "planner")
    assert (planner.backend, planner.model, planner.reasoning_effort) == (
        "devin",
        DEVIN_DEFAULT_MODEL,
        "high",
    )

    optimizer = resolve_agent_config(spec, "optimizer")
    assert (optimizer.backend, optimizer.model) == ("devin", "gemini-4-neon-high")

    bad_errors = validate_agents({"agents": {"defaults": {"backend": "other"}}}, roles)
    assert any("devin" in err for err in bad_errors)


# ---------------------------------------------------------------------------
# Handshake, session/new, mode fallback, thought_level, MCP servers
# ---------------------------------------------------------------------------


async def test_handshake_session_new_model_and_config_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix, log_path = _setup_fake_acp(tmp_path, monkeypatch)
    backend = DevinBackend(reasoning_effort="medium", command_prefix=prefix)

    async with backend:
        async with backend.create_client(
            system_prompt="Follow strict rules.",
            model="claude-opus-5-5",
            cwd=tmp_path,
        ) as client:
            skills = await client.list_available_skills()
            assert skills == ["perf-analysis", "slurm-driver-lease"]
            assert await client.get_context_usage() is None

            events = [ev async for ev in client.send_message("hello")]

    log = _read_log(log_path)
    assert log["argv"] == ["--model", "claude-opus-5-5"]

    methods = [e.get("method") for e in log["events"] if "method" in e]
    assert methods == [
        "initialize",
        "session/new",
        "session/set_config_option",
        "session/set_config_option",
        "session/prompt",
        "session/close",
    ]
    new_req = next(e for e in log["events"] if e.get("method") == "session/new")
    assert new_req["params"] == {"cwd": str(tmp_path.resolve()), "mcpServers": []}

    set_opts = [
        (e["params"]["configId"], e["params"]["value"])
        for e in log["events"]
        if e.get("method") == "session/set_config_option"
    ]
    assert set_opts == [("thought_level", "medium"), ("mode", "bypass")]

    assert isinstance(events[0], SessionInitEvent)
    assert events[0].backend == "devin"
    assert events[0].model == "claude-opus-5-5-medium"
    assert events[0].reasoning_effort == "medium"
    assert events[0].approval_policy == "bypass"
    assert events[0].session_id == "fake-session-1"
    assert events[0].skills == ["perf-analysis", "slurm-driver-lease"]
    assert events[0].plugins == ["Playbooks", "default"]

    results = [e for e in events if isinstance(e, ResultEvent)]
    assert len(results) == 1
    assert results[0].session_id == "fake-session-1"
    assert results[0].text == "turn-1:Follow strict rules.\n\nhello"


@pytest.mark.parametrize(
    "server_cfg",
    [
        {"bypass_rpc_error": True},
        {"bypass_silent_reset": True},
    ],
    ids=["rpc_error", "silent_reset"],
)
async def test_mode_falls_back_from_bypass_to_smart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server_cfg: dict[str, Any]
) -> None:
    prefix, log_path = _setup_fake_acp(tmp_path, monkeypatch, server_cfg)
    backend = DevinBackend(command_prefix=prefix)

    async with backend.create_client("", "m", cwd=tmp_path) as client:
        events = [ev async for ev in client.send_message("ping")]

    init_ev = next(e for e in events if isinstance(e, SessionInitEvent))
    assert init_ev.approval_policy == "smart"

    log = _read_log(log_path)
    mode_attempts = [
        e["params"]["value"]
        for e in log["events"]
        if e.get("method") == "session/set_config_option" and e["params"]["configId"] == "mode"
    ]
    assert mode_attempts == ["bypass", "smart"]


async def test_invalid_reasoning_effort_raises_with_offered_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix, _ = _setup_fake_acp(
        tmp_path, monkeypatch, {"offered_thoughts": ["low", "medium", "high"]}
    )
    backend = DevinBackend(reasoning_effort="ultra", command_prefix=prefix)

    with pytest.raises(ValueError, match="low, medium, high"):
        async with backend.create_client("", "m", cwd=tmp_path):
            pass


# ---------------------------------------------------------------------------
# Streaming event mapping & coalescing
# ---------------------------------------------------------------------------


async def test_rich_event_stream_mapping_and_coalescing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix, _ = _setup_fake_acp(tmp_path, monkeypatch, {"scenario": "rich_stream"})
    backend = DevinBackend(command_prefix=prefix)

    async with backend.create_client("", "m", cwd=tmp_path) as client:
        events = [ev async for ev in client.send_message("run")]
        ctx = await client.get_context_usage()

    assert isinstance(events[0], SessionInitEvent)
    thinking = [e for e in events if isinstance(e, ThinkingEvent)]
    assert [e.text for e in thinking] == ["Step 1: check file"]

    texts = [e for e in events if isinstance(e, AgentTextEvent)]
    assert [e.text for e in texts] == ["Running checks...", "FINAL_ANSWER"]

    tools = [e for e in events if isinstance(e, ToolCallEvent)]
    assert [(t.name, t.tool_use_id, t.input) for t in tools] == [
        ("Bash", "call-exec-1", {"command": "ls -la"}),
        ("Write", "call-write-1", {"file_path": "/tmp/decision.yaml", "content": "ok: 1"}),
    ]

    results = [e for e in events if isinstance(e, ResultEvent)]
    assert len(results) == 1
    result = results[0]
    assert result.text == "FINAL_ANSWER"
    assert result.is_error is False
    assert result.session_id == "fake-session-1"
    assert result.usage is not None
    assert result.usage.input_tokens == 200
    assert result.usage.output_tokens == 50
    assert result.usage.cache_read_tokens == 100
    assert result.usage.cache_creation_tokens == 20
    assert result.usage.total_tokens == 250
    assert result.usage.duration_ms == 1234
    assert result.usage.num_turns == 1
    assert result.usage.context_tokens == 25000
    assert result.usage.context_window == 100000
    assert result.usage.context_percentage == pytest.approx(25.0)
    assert ctx is not None
    assert ctx.context_tokens == 25000


async def test_non_end_turn_stop_reason_yields_error_result_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix, _ = _setup_fake_acp(tmp_path, monkeypatch, {"scenario": "non_end_turn"})
    backend = DevinBackend(command_prefix=prefix)

    async with backend.create_client("", "m", cwd=tmp_path) as client:
        events = [ev async for ev in client.send_message("go")]

    results = [e for e in events if isinstance(e, ResultEvent)]
    assert len(results) == 1
    assert results[0].is_error is True
    assert results[0].errors == ["Devin session stopped: refusal"]
    assert results[0].text == "partial"


# ---------------------------------------------------------------------------
# Multi-turn persistent session, system_prompt first-turn-only & spill
# ---------------------------------------------------------------------------


async def test_persistent_session_injects_system_prompt_only_on_first_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix, log_path = _setup_fake_acp(tmp_path, monkeypatch)
    backend = DevinBackend(command_prefix=prefix)

    layer = AgentLayer(
        AgentLayerConfig(
            name="optimizer",
            system_prompt="SYS_HEADER",
            backend=BackendConfig(kind="devin", model="claude-opus-5-5", cwd=tmp_path),
            session=SessionConfig(mode="persistent"),
            print_activity=False,
        )
    )
    with patch("agent_flow.layers.create_backend", return_value=backend):
        async with layer:
            r1 = await layer.aforward("first prompt")
            r2 = await layer.aforward("second prompt")

    assert r1 == "turn-1:SYS_HEADER\n\nfirst prompt"
    assert r2 == "turn-2:second prompt"
    assert layer.session_id == "fake-session-1"

    log = _read_log(log_path)
    prompts = [
        e["params"]["prompt"][0]["text"]
        for e in log["events"]
        if e.get("method") == "session/prompt"
    ]
    assert prompts == ["SYS_HEADER\n\nfirst prompt", "second prompt"]
    assert sum(1 for e in log["events"] if e.get("method") == "session/new") == 1


async def test_large_system_prompt_spills_to_content_addressed_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    big_prompt = "X" * 512
    pointer = spill_system_prompt(big_prompt, tmp_path, threshold=128)
    assert "could not be passed inline" in pointer
    spilled_files = list((tmp_path / ".agent-flow").glob("system-prompt-*.md"))
    assert len(spilled_files) == 1
    assert spilled_files[0].read_text(encoding="utf-8") == big_prompt

    prefix, log_path = _setup_fake_acp(tmp_path, monkeypatch)
    backend = DevinBackend(command_prefix=prefix, system_prompt_threshold=128)
    async with backend.create_client(big_prompt, "m", cwd=tmp_path) as client:
        _ = [ev async for ev in client.send_message("do work")]
        _ = [ev async for ev in client.send_message("follow up")]

    log = _read_log(log_path)
    prompts = [
        e["params"]["prompt"][0]["text"]
        for e in log["events"]
        if e.get("method") == "session/prompt"
    ]
    assert str(spilled_files[0]) in prompts[0]
    assert big_prompt not in prompts[0]
    assert prompts[1] == "follow up"


# ---------------------------------------------------------------------------
# fork_from: native session/fork AND safe degradation to session/new
# ---------------------------------------------------------------------------


async def test_fork_from_uses_session_fork_when_advertised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix, log_path = _setup_fake_acp(tmp_path, monkeypatch, {"advertise_fork": True})
    backend = DevinBackend(command_prefix=prefix)

    async with backend.create_client(
        "SYS_PROMPT", "m", cwd=tmp_path, fork_from="parent-42"
    ) as client:
        assert client.fork_degraded is False
        events = [ev async for ev in client.send_message("ask peer")]

    result = next(e for e in events if isinstance(e, ResultEvent))
    assert result.session_id == "forked-from-parent-42"
    # Forked session already has history, so system_prompt is not re-injected.
    assert result.text == "turn-1:ask peer"

    log = _read_log(log_path)
    methods = [e.get("method") for e in log["events"] if "method" in e]
    assert "session/fork" in methods
    assert "session/new" not in methods
    assert "session/load" not in methods


@pytest.mark.parametrize(
    "server_cfg",
    [
        {"advertise_fork": False},
        {"advertise_fork": True, "fork_method_not_found": True},
    ],
    ids=["not_advertised", "method_not_found"],
)
async def test_fork_from_safely_degrades_to_session_new(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    server_cfg: dict[str, Any],
) -> None:
    prefix, log_path = _setup_fake_acp(tmp_path, monkeypatch, server_cfg)
    backend = DevinBackend(command_prefix=prefix)

    with caplog.at_level(logging.WARNING, logger="agent_flow.backends.devin"):
        async with backend.create_client(
            "SYS_PROMPT", "m", cwd=tmp_path, fork_from="parent-99"
        ) as client:
            assert client.fork_degraded is True
            events = [ev async for ev in client.send_message("work")]

    result = next(e for e in events if isinstance(e, ResultEvent))
    assert result.session_id == "fake-session-1"
    assert result.session_id != "parent-99"
    # Fresh fallback session must still receive system_prompt on turn 1.
    assert result.text == "turn-1:SYS_PROMPT\n\nwork"
    assert any("session/fork" in rec.message for rec in caplog.records)

    log = _read_log(log_path)
    methods = [e.get("method") for e in log["events"] if "method" in e]
    assert "session/new" in methods
    assert "session/load" not in methods


# ---------------------------------------------------------------------------
# Permission requests, MCP server translation, unsupported args
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("perm_options", "expected_outcome"),
    [
        (
            [
                {"optionId": "allow_once", "name": "Allow", "kind": "allow_once"},
                {"optionId": "reject_once", "name": "Reject", "kind": "reject_once"},
            ],
            {"outcome": {"outcome": "selected", "optionId": "reject_once"}},
        ),
        (
            [{"optionId": "allow_once", "name": "Allow", "kind": "allow_once"}],
            {"outcome": {"outcome": "cancelled"}},
        ),
    ],
    ids=["reject_option", "no_reject_option_cancels"],
)
async def test_permission_request_declines_and_records_denial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    perm_options: list[dict[str, str]],
    expected_outcome: dict[str, Any],
) -> None:
    prefix, log_path = _setup_fake_acp(
        tmp_path,
        monkeypatch,
        {"scenario": "permission_request", "perm_options": perm_options},
    )
    backend = DevinBackend(command_prefix=prefix)

    async with backend.create_client("", "m", cwd=tmp_path) as client:
        events = [ev async for ev in client.send_message("run risky command")]

    result = next(e for e in events if isinstance(e, ResultEvent))
    assert result.is_error is False
    # Deduplicated: 1 denial even though tool_call_update also had rejected=True.
    assert len(result.permission_denials) == 1
    assert result.permission_denials[0]["tool_call_id"] == "call-perm-1"
    assert result.permission_denials[0]["command"] == "rm -rf /tmp/x"
    assert result.permission_denials[0]["permission_rule"] == "Exec(rm)"

    log = _read_log(log_path)
    replies = [e["client_reply"] for e in log["events"] if "client_reply" in e]
    unknown_reply = next(r for r in replies if r["id"] == "uuid-unknown-req-1")
    assert unknown_reply["error"]["code"] == -32601

    perm_reply = next(r for r in replies if r["id"] == "4bcf3c54-989d-4930-93fc-319b5163677a")
    assert perm_reply["result"] == expected_outcome


async def test_extra_mcp_servers_translated_and_passed_to_session_new(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    servers = {
        "local-tool": {
            "command": "/usr/bin/env",
            "args": ["python3", "srv.py"],
            "env": {"FOO": "bar"},
        },
        "kb": {
            "type": "http",
            "url": "https://mcp.example.test/v1",
            "headers": {"Authorization": "Bearer tok"},
        },
        "events": {
            "type": "sse",
            "url": "https://mcp.example.test/sse",
            "http_headers": {"X-Api": "1"},
        },
    }
    expected = [
        {
            "name": "local-tool",
            "command": "/usr/bin/env",
            "args": ["python3", "srv.py"],
            "env": [{"name": "FOO", "value": "bar"}],
        },
        {
            "type": "http",
            "name": "kb",
            "url": "https://mcp.example.test/v1",
            "headers": [{"name": "Authorization", "value": "Bearer tok"}],
        },
        {
            "type": "sse",
            "name": "events",
            "url": "https://mcp.example.test/sse",
            "headers": [{"name": "X-Api", "value": "1"}],
        },
    ]
    assert translate_mcp_servers(servers) == expected

    prefix, log_path = _setup_fake_acp(tmp_path, monkeypatch)
    backend = DevinBackend(command_prefix=prefix)
    async with backend.create_client("", "m", extra_mcp_servers=servers, cwd=tmp_path):
        pass

    log = _read_log(log_path)
    new_req = next(e for e in log["events"] if e.get("method") == "session/new")
    assert new_req["params"]["mcpServers"] == expected


async def test_unsupported_mcp_capability_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix, _ = _setup_fake_acp(tmp_path, monkeypatch, {"mcp_caps": {"http": False, "sse": False}})
    backend = DevinBackend(command_prefix=prefix)
    with pytest.raises(ValueError, match="does not support HTTP MCP"):
        async with backend.create_client(
            "",
            "m",
            extra_mcp_servers={"kb": {"type": "http", "url": "https://mcp.example.test"}},
            cwd=tmp_path,
        ):
            pass


async def test_rejects_in_process_tools_hooks_and_disallowed_tools(tmp_path: Path) -> None:
    backend = DevinBackend(command_prefix=(sys.executable, "-c", "raise SystemExit(99)"))

    with pytest.raises(NotImplementedError, match="in-process Python tools"):
        async with backend.create_client("", "m", tools=[object()], cwd=tmp_path):
            pass

    with pytest.raises(NotImplementedError, match="SDK hooks"):
        async with backend.create_client("", "m", hooks={"Stop": []}, cwd=tmp_path):
            pass

    with pytest.raises(NotImplementedError, match="disallowed_tools"):
        async with backend.create_client("", "m", disallowed_tools=["Bash"], cwd=tmp_path):
            pass


# ---------------------------------------------------------------------------
# Error handling, crash diagnostics, timeout cleanup, missing skills
# ---------------------------------------------------------------------------


async def test_subprocess_crash_mid_turn_surfaces_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix, _ = _setup_fake_acp(tmp_path, monkeypatch, {"scenario": "crash_mid_turn"})
    backend = DevinBackend(command_prefix=prefix)

    async with backend.create_client("", "m", cwd=tmp_path) as client:
        with pytest.raises(RuntimeError, match="synthetic worker crash"):
            async for _ in client.send_message("boom"):
                pass


async def test_rpc_error_mid_turn_raises_runtime_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix, _ = _setup_fake_acp(tmp_path, monkeypatch, {"scenario": "rpc_error"})
    backend = DevinBackend(command_prefix=prefix)

    async with backend.create_client("", "m", cwd=tmp_path) as client:
        with pytest.raises(RuntimeError, match="provider failure"):
            async for _ in client.send_message("fail"):
                pass


async def test_turn_timeout_sends_cancel_and_cleans_up_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix, log_path = _setup_fake_acp(tmp_path, monkeypatch, {"scenario": "hang_until_cancel"})
    backend = DevinBackend(command_prefix=prefix, turn_timeout_s=0.15)

    async with backend.create_client("", "m", cwd=tmp_path) as client:
        with pytest.raises(TimeoutError):
            async for _ in client.send_message("slow"):
                pass

    log = _read_log(log_path)
    methods = [e.get("method") for e in log["events"] if "method" in e]
    assert "session/cancel" in methods


async def test_list_available_skills_returns_none_when_server_omits_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix, _ = _setup_fake_acp(tmp_path, monkeypatch, {"emit_commands": False})
    backend = DevinBackend(command_prefix=prefix)

    async with backend.create_client("", "m", cwd=tmp_path) as client:
        # Shorten wait window so the test stays fast.
        client._skills_wait_s = 0.05
        assert await client.list_available_skills() is None


def test_version_parses_cli_output_and_handles_missing_binary(tmp_path: Path) -> None:
    fake_cli = tmp_path / "fake-devin"
    fake_cli.write_text(
        "#!/bin/sh\necho 'devin 3000.16.16 (37875ab7ce1e)'\n",
        encoding="utf-8",
    )
    fake_cli.chmod(0o755)
    assert DevinBackend(executable=str(fake_cli)).version() == "cli 3000.16.16"
    assert DevinBackend(executable=str(tmp_path / "does-not-exist")).version() == ""


def test_translate_mcp_servers_validation_errors() -> None:
    with pytest.raises(ValueError, match="does not support MCP transport"):
        translate_mcp_servers({"bad": {"type": "websocket", "url": "ws://localhost"}})
    with pytest.raises(ValueError, match="http:// or https://"):
        translate_mcp_servers({"bad": {"type": "http", "url": "ftp://example.test"}})
    with pytest.raises(ValueError, match="non-empty 'command'"):
        translate_mcp_servers({"bad": {"type": "stdio", "command": ""}})
    with pytest.raises(TypeError, match="must be a string"):
        translate_mcp_servers({"bad": {"command": "/bin/true", "env": {"K": 123}}})
    with pytest.raises(ValueError, match="both 'headers' and 'http_headers'"):
        translate_mcp_servers(
            {
                "bad": {
                    "type": "http",
                    "url": "https://example.test/mcp",
                    "headers": {"A": "1"},
                    "http_headers": {"B": "2"},
                }
            }
        )


async def test_explicit_permission_mode_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix, _ = _setup_fake_acp(tmp_path, monkeypatch)
    ok_backend = DevinBackend(permission_mode="smart", command_prefix=prefix)
    async with ok_backend.create_client("", "m", cwd=tmp_path) as client:
        events = [ev async for ev in client.send_message("hi")]
    init_ev = next(e for e in events if isinstance(e, SessionInitEvent))
    assert init_ev.approval_policy == "smart"

    bad_backend = DevinBackend(permission_mode="dangerous", command_prefix=prefix)
    with pytest.raises(ValueError, match="Unsupported Devin ACP mode"):
        async with bad_backend.create_client("", "m", cwd=tmp_path):
            pass


def test_sync_agent_layer_forward_persistent_with_devin_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix, _ = _setup_fake_acp(tmp_path, monkeypatch)
    backend = DevinBackend(command_prefix=prefix)

    layer = AgentLayer(
        AgentLayerConfig(
            name="sync-worker",
            system_prompt="SYNC_SYS",
            backend=BackendConfig(kind="devin", model="claude-opus-5-5", cwd=tmp_path),
            session=SessionConfig(mode="persistent"),
            print_activity=False,
        )
    )
    with patch("agent_flow.layers.create_backend", return_value=backend):
        with layer:
            r1 = layer("one")
            r2 = layer("two")

    assert r1 == "turn-1:SYNC_SYS\n\none"
    assert r2 == "turn-2:two"
    assert layer.session_id == "fake-session-1"


async def test_early_generator_break_sends_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix, log_path = _setup_fake_acp(tmp_path, monkeypatch, {"scenario": "hang_after_tool_call"})
    backend = DevinBackend(command_prefix=prefix)

    async with backend.create_client("", "m", cwd=tmp_path) as client:
        stream = client.send_message("interrupt me")
        try:
            first_event = await anext(stream)
            assert isinstance(first_event, SessionInitEvent)
            second_event = await anext(stream)
            assert isinstance(second_event, ToolCallEvent)
            assert second_event.name == "Bash"
        finally:
            await stream.aclose()

    log = _read_log(log_path)
    methods = [e.get("method") for e in log["events"] if "method" in e]
    assert "session/cancel" in methods


# ---------------------------------------------------------------------------
# Live-gated end-to-end test against real `devin acp`
# ---------------------------------------------------------------------------


def _live_backends_enabled(config: pytest.Config) -> bool:
    if os.environ.get("AGENT_FLOW_RUN_LIVE_BACKENDS") == "1":
        return True
    try:
        return bool(config.getoption("--run-live-backends"))
    except ValueError:
        return False


async def test_live_devin_acp_decision_file_roundtrip(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Real `devin acp` smoke test; gated by --run-live-backends or AGENT_FLOW_RUN_LIVE_BACKENDS=1."""
    if not _live_backends_enabled(request.config):
        pytest.skip(
            "Pass --run-live-backends (when registered) or set "
            "AGENT_FLOW_RUN_LIVE_BACKENDS=1 to run live Devin ACP tests."
        )

    decision_file = tmp_path / "decision.yaml"
    observed: list[tuple[str, Any]] = []
    layer = AgentLayer(
        AgentLayerConfig(
            name="live-probe",
            system_prompt="You are running a minimal backend smoke test. Be brief.",
            backend=BackendConfig(
                kind="devin",
                model=os.environ.get("DEVIN_TEST_MODEL", DEVIN_DEFAULT_MODEL),
                reasoning_effort="low",
                cwd=tmp_path,
            ),
            session=SessionConfig(mode="stateless"),
            print_activity=False,
            on_activity=lambda kind, ev: observed.append((kind, ev)),
        )
    )

    async with layer:
        reply = await layer.aforward(
            f"Write the file {decision_file} with exact content:\n"
            "decision: DONE\nok: true\n"
            "Then reply with only LIVE_OK."
        )

    assert decision_file.is_file()
    content = decision_file.read_text(encoding="utf-8")
    assert "decision: DONE" in content
    assert "ok: true" in content
    assert "LIVE_OK" in reply
    assert layer.session_id is not None
    assert any(kind == "session" and ev.backend == "devin" for kind, ev in observed)
    assert any(kind == "tool" for kind, _ in observed)
