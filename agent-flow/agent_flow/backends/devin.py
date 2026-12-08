# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib Devin ACP (Agent Client Protocol) backend over JSON-RPC 2.0 stdio."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from collections import deque
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..types import AgentTextEvent, SessionInitEvent, ThinkingEvent, ToolCallEvent, UsageInfo
from .base import Backend, BackendClient, BackendEvent, ResultEvent

__all__ = [
    "CLI_PATH_ENV",
    "DevinBackend",
    "DevinClient",
    "spill_system_prompt",
    "translate_mcp_servers",
]

_LOGGER = logging.getLogger(__name__)

CLI_PATH_ENV = "AGENT_FLOW_DEVIN_CLI"
_DEVIN_BIN_ENV = "DEVIN_BIN"
_ACP_MODE_ENV = "DEVIN_ACP_MODE"
_SYSTEM_PROMPT_THRESHOLD_ENV = "AGENT_FLOW_SYSTEM_PROMPT_FILE_THRESHOLD"

_DEFAULT_SYSTEM_PROMPT_FILE_THRESHOLD = 64 * 1024
_DEFAULT_RPC_TIMEOUT_S = 30.0
_CLI_VERSION_TIMEOUT_S = 5.0
_CLOSE_RPC_TIMEOUT_S = 3.0
_PROCESS_WAIT_TIMEOUT_S = 3.0
_SKILLS_WAIT_TIMEOUT_S = 0.5
_STREAM_READER_LIMIT = 16 * 1024 * 1024
_STDERR_TAIL_LINES = 200
_RPC_METHOD_NOT_FOUND = -32601

_CANONICAL_TOOL_NAMES = {
    "exec": "Bash",
    "read": "Read",
    "write": "Write",
    "edit": "Edit",
    "todo_write": "TodoWrite",
}

_VERSION_CACHE: dict[str, str] = {}

_TURN_DONE = object()
_PERMISSION_DENIED = object()
_TRANSPORT_ERROR = object()


class _AcpRpcError(RuntimeError):
    """JSON-RPC 2.0 error returned by the Devin ACP server."""

    def __init__(self, method: str, code: int | None, message: str, data: Any = None) -> None:
        self.method = method
        self.code = code
        self.rpc_message = message
        self.data = data
        detail = f" (code={code}, data={data!r})" if data is not None else f" (code={code})"
        super().__init__(f"Devin ACP {method} failed: {message}{detail}")


def _integer(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _resolve_devin_bin(explicit: str | None = None) -> str:
    """Locate the ``devin`` CLI binary from explicit arg, env overrides, or ``PATH``."""
    if explicit:
        path = Path(explicit)
        if path.is_file():
            return str(path)
        found = shutil.which(explicit)
        if found:
            return found
        raise FileNotFoundError(f"Devin CLI binary not found: {explicit!r}")

    for env_name in (CLI_PATH_ENV, _DEVIN_BIN_ENV):
        override = os.environ.get(env_name, "").strip()
        if override:
            if not Path(override).is_file():
                raise FileNotFoundError(f"{env_name}={override!r} does not point to a file.")
            return override

    system_bin = shutil.which("devin")
    if system_bin:
        return system_bin
    raise FileNotFoundError(
        "Devin CLI binary not found. Install 'devin' on PATH or set "
        f"{CLI_PATH_ENV} / {_DEVIN_BIN_ENV}."
    )


def _devin_cli_version(cli_path: str) -> str:
    """Run ``devin --version`` and format as ``cli <version>``, or ``""`` on failure."""
    cached = _VERSION_CACHE.get(cli_path)
    if cached is not None:
        return cached
    try:
        out = subprocess.run(
            [cli_path, "--version"],
            capture_output=True,
            text=True,
            timeout=_CLI_VERSION_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if out.returncode != 0:
        return ""
    parts = out.stdout.strip().split()
    # ``devin --version`` prints e.g. ``devin 3000.16.16 (37875ab7ce1e)``.
    version_token = (
        parts[1] if len(parts) >= 2 and parts[0].lower() == "devin" else (parts[0] if parts else "")
    )
    formatted = f"cli {version_token}" if version_token else ""
    _VERSION_CACHE[cli_path] = formatted
    return formatted


def _system_prompt_file_threshold() -> int:
    raw = os.environ.get(_SYSTEM_PROMPT_THRESHOLD_ENV)
    if raw is None:
        return _DEFAULT_SYSTEM_PROMPT_FILE_THRESHOLD
    try:
        return int(raw)
    except ValueError:
        _LOGGER.warning(
            "Ignoring invalid %s=%r; falling back to %d",
            _SYSTEM_PROMPT_THRESHOLD_ENV,
            raw,
            _DEFAULT_SYSTEM_PROMPT_FILE_THRESHOLD,
        )
        return _DEFAULT_SYSTEM_PROMPT_FILE_THRESHOLD


def spill_system_prompt(system_prompt: str, cwd: Path, threshold: int | None = None) -> str:
    """Return inline prompt or spill large instructions to a content-addressed file under ``cwd``."""
    limit = _system_prompt_file_threshold() if threshold is None else threshold
    data = system_prompt.encode("utf-8")
    if len(data) <= limit:
        return system_prompt
    digest = hashlib.sha256(data).hexdigest()[:12]
    target_dir = Path(cwd) / ".agent-flow"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"system-prompt-{digest}.md"
    if not target.exists():
        fd, tmp_name = tempfile.mkstemp(dir=target_dir, prefix=target.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp_name, target)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
    kb = (len(data) + 1023) // 1024
    return (
        "Your full system instructions could not be passed inline and were written to "
        f"this file: {target}\n\n"
        f"Before doing anything else, read that file IN FULL ({kb} KB; if a single read stops "
        "short of the end, continue with offset until you have read the last line) and follow it "
        "as your system prompt for the whole session. Everything it says applies unchanged."
    )


def _normalize_name_value_pairs(raw: Any, label: str) -> list[dict[str, str]]:
    """Convert either a ``{name: value}`` mapping or ``[{name, value}]`` list to ACP pairs."""
    if raw is None:
        return []
    if isinstance(raw, Mapping):
        pairs: list[dict[str, str]] = []
        for key, value in raw.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"{label} keys must be non-empty strings")
            if not isinstance(value, str):
                raise TypeError(f"{label}[{key!r}] must be a string")
            pairs.append({"name": key, "value": value})
        return pairs
    if isinstance(raw, list):
        pairs = []
        for entry in raw:
            if not isinstance(entry, Mapping):
                raise TypeError(f"{label} entries must be mappings with 'name' and 'value'")
            key = entry.get("name")
            value = entry.get("value")
            if not isinstance(key, str) or not key:
                raise ValueError(f"{label} entry 'name' must be a non-empty string")
            if not isinstance(value, str):
                raise TypeError(f"{label} entry {key!r} 'value' must be a string")
            pairs.append({"name": key, "value": value})
        return pairs
    raise TypeError(f"{label} must be a mapping or list of {{name, value}} entries")


def translate_mcp_servers(extra_mcp_servers: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Translate Claude-style ``extra_mcp_servers`` mapping into ACP ``mcpServers`` list format."""
    if not extra_mcp_servers:
        return []
    if not isinstance(extra_mcp_servers, Mapping):
        raise TypeError("extra_mcp_servers must be a mapping")

    translated: list[dict[str, Any]] = []
    for name, raw in extra_mcp_servers.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("MCP server name must be a non-empty string")
        if not isinstance(raw, Mapping):
            raise TypeError(f"MCP server {name!r} must be a mapping")

        transport = raw.get("type")
        if transport is None:
            transport = "stdio" if "command" in raw else "http"

        if transport == "stdio":
            command = raw.get("command")
            if not isinstance(command, str) or not command.strip():
                raise ValueError(f"STDIO MCP server {name!r} requires a non-empty 'command'")
            args = raw.get("args", [])
            if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
                raise TypeError(f"STDIO MCP server {name!r} 'args' must be a list of strings")
            env = _normalize_name_value_pairs(raw.get("env"), f"MCP server {name!r} env")
            translated.append(
                {
                    "name": name,
                    "command": command,
                    "args": list(args),
                    "env": env,
                }
            )
        elif transport in {"http", "streamable-http", "sse"}:
            url = raw.get("url")
            if not isinstance(url, str) or not url.strip():
                raise ValueError(f"MCP server {name!r} requires a non-empty 'url'")
            parsed = urlsplit(url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError(
                    f"MCP server {name!r} URL must use http:// or https:// with a host"
                )
            if "headers" in raw and "http_headers" in raw:
                raise ValueError(f"MCP server {name!r} specifies both 'headers' and 'http_headers'")
            raw_headers = raw.get("headers") if "headers" in raw else raw.get("http_headers")
            headers = _normalize_name_value_pairs(raw_headers, f"MCP server {name!r} headers")
            acp_type = "sse" if transport == "sse" else "http"
            translated.append(
                {
                    "type": acp_type,
                    "name": name,
                    "url": url,
                    "headers": headers,
                }
            )
        else:
            raise ValueError(
                f"Devin ACP does not support MCP transport {transport!r} for server {name!r}; "
                "use 'stdio', 'http', or 'sse'."
            )
    return translated


def _find_config_option(
    config_options: list[dict[str, Any]], config_id: str
) -> dict[str, Any] | None:
    for option in config_options:
        if isinstance(option, dict) and option.get("id") == config_id:
            return option
    return None


def _offered_option_values(option: dict[str, Any] | None) -> list[str]:
    if not isinstance(option, dict):
        return []
    raw_options = option.get("options")
    if not isinstance(raw_options, list):
        return []
    return [
        entry["value"]
        for entry in raw_options
        if isinstance(entry, dict) and isinstance(entry.get("value"), str)
    ]


def _extract_tool_call_event(update: dict[str, Any]) -> ToolCallEvent:
    meta = update.get("_meta")
    meta_dict = meta if isinstance(meta, dict) else {}
    inference_name = meta_dict.get("cognition.ai/inferenceToolName")
    kind = update.get("kind")
    title = update.get("title")

    if isinstance(inference_name, str) and inference_name:
        name = _CANONICAL_TOOL_NAMES.get(inference_name, inference_name)
    elif kind == "execute":
        name = "Bash"
    elif isinstance(title, str) and title:
        name = title
    elif isinstance(kind, str) and kind:
        name = kind
    else:
        name = "tool"

    raw_input = update.get("rawInput")
    if isinstance(raw_input, dict):
        tool_input = dict(raw_input)
    elif isinstance(title, str) and title:
        tool_input = {"title": title}
    else:
        tool_input = {}

    tool_id = update.get("toolCallId")
    return ToolCallEvent(
        name=name,
        input=tool_input,
        tool_use_id=tool_id if isinstance(tool_id, str) else None,
    )


def _extract_text_chunk(update: dict[str, Any]) -> str:
    content = update.get("content")
    if isinstance(content, dict) and content.get("type") == "text":
        text = content.get("text")
        if isinstance(text, str):
            return text
    return ""


def _build_usage(
    prompt_result: dict[str, Any],
    context: UsageInfo | None,
    duration_ms: int | None,
) -> UsageInfo:
    raw = prompt_result.get("usage")
    raw_usage = raw if isinstance(raw, dict) else {}
    input_tokens = _integer(raw_usage.get("inputTokens"))
    output_tokens = _integer(raw_usage.get("outputTokens"))
    cache_read = _integer(raw_usage.get("cachedReadTokens"))
    cache_write = _integer(raw_usage.get("cachedWriteTokens"))
    total_tokens = _integer(raw_usage.get("totalTokens"))
    if total_tokens is None:
        parts = [v for v in (input_tokens, output_tokens) if v is not None]
        if parts:
            total_tokens = sum(parts)
    return UsageInfo(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_creation_tokens=cache_write,
        cache_read_tokens=cache_read,
        total_tokens=total_tokens,
        num_turns=1,
        duration_ms=duration_ms,
        context_tokens=context.context_tokens if context is not None else None,
        context_window=context.context_window if context is not None else None,
        context_percentage=context.context_percentage if context is not None else None,
    )


def _permission_denial_record(params: dict[str, Any]) -> dict[str, Any]:
    tool_call = params.get("toolCall")
    tool_dict = tool_call if isinstance(tool_call, dict) else {}
    meta = tool_dict.get("_meta")
    meta_dict = meta if isinstance(meta, dict) else {}
    raw_input = tool_dict.get("rawInput")
    command = (
        raw_input.get("command")
        if isinstance(raw_input, dict) and isinstance(raw_input.get("command"), str)
        else None
    )
    if command is None:
        editable = meta_dict.get("cognition.ai/editableCommand")
        command = editable if isinstance(editable, str) else tool_dict.get("title")
    return {
        "tool_call_id": tool_dict.get("toolCallId"),
        "command": command,
        "permission_rule": meta_dict.get("cognition.ai/permissionRule"),
        "tool_call": tool_dict,
    }


def _select_rejection_outcome(options: Any) -> dict[str, Any]:
    if isinstance(options, list):
        for option in options:
            if not isinstance(option, dict):
                continue
            kind = option.get("kind")
            option_id = option.get("optionId")
            if isinstance(kind, str) and kind.startswith("reject") and isinstance(option_id, str):
                return {"outcome": {"outcome": "selected", "optionId": option_id}}
    return {"outcome": {"outcome": "cancelled"}}


class _AcpTransport:
    """Async JSON-RPC 2.0 transport over a ``devin acp`` child process's stdio."""

    def __init__(
        self,
        argv: list[str],
        *,
        on_notification: Callable[[str, dict[str, Any]], None],
        on_permission_request: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> None:
        self._argv = argv
        self._on_notification = on_notification
        self._on_permission_request = on_permission_request
        self._proc: asyncio.subprocess.Process | None = None
        self._write_lock = asyncio.Lock()
        self._pending: dict[int, tuple[str, asyncio.Future[Any]]] = {}
        self._next_id = 0
        self._stderr_lines: deque[str] = deque(maxlen=_STDERR_TAIL_LINES)
        self._stdout_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._server_req_tasks: set[asyncio.Task[None]] = set()
        self._closed = False
        self._failure: BaseException | None = None
        self._error_listeners: set[Callable[[BaseException], None]] = set()

    def add_error_listener(self, listener: Callable[[BaseException], None]) -> None:
        self._error_listeners.add(listener)

    def remove_error_listener(self, listener: Callable[[BaseException], None]) -> None:
        self._error_listeners.discard(listener)

    def stderr_tail(self, limit: int = 10) -> str:
        if not self._stderr_lines:
            return ""
        lines = list(self._stderr_lines)[-limit:]
        return "\n".join(lines)

    async def start(self) -> None:
        self._proc = await asyncio.create_subprocess_exec(
            *self._argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=_STREAM_READER_LIMIT,
        )
        self._stderr_task = asyncio.create_task(self._read_stderr())
        self._stdout_task = asyncio.create_task(self._read_stdout())

    async def _send_raw(self, payload: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None or self._closed:
            raise RuntimeError("Devin ACP transport is closed.")
        encoded = (json.dumps({"jsonrpc": "2.0", **payload}, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
        async with self._write_lock:
            if self._proc.stdin.is_closing():
                raise RuntimeError("Devin ACP stdin is closed.")
            try:
                self._proc.stdin.write(encoded)
                await self._proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                tail = self.stderr_tail(5)
                suffix = f": {tail}" if tail else ""
                raise RuntimeError(f"Failed writing to Devin ACP subprocess{suffix}") from exc

    async def request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("Devin ACP transport is closed.")
        if self._failure is not None:
            raise RuntimeError("Devin ACP transport failed.") from self._failure

        self._next_id += 1
        req_id = self._next_id
        fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[req_id] = (method, fut)
        try:
            await self._send_raw({"id": req_id, "method": method, "params": params})
            if timeout is not None:
                result = await asyncio.wait_for(fut, timeout=timeout)
            else:
                result = await fut
        finally:
            self._pending.pop(req_id, None)
        return result if isinstance(result, dict) else {}

    async def notify(self, method: str, params: dict[str, Any]) -> None:
        if self._closed or self._failure is not None:
            return
        try:
            await self._send_raw({"method": method, "params": params})
        except RuntimeError:
            pass

    async def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        try:
            while True:
                line = await self._proc.stderr.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    self._stderr_lines.append(text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            _LOGGER.debug("Devin ACP stderr reader stopped: %s", exc)

    async def _handle_server_request(self, req_id: Any, method: str, params: Any) -> None:
        try:
            if method == "session/request_permission":
                result = self._on_permission_request(params if isinstance(params, dict) else {})
                await self._send_raw({"id": req_id, "result": result})
            else:
                await self._send_raw(
                    {
                        "id": req_id,
                        "error": {
                            "code": _RPC_METHOD_NOT_FOUND,
                            "message": f"Unsupported client request method: {method}",
                        },
                    }
                )
        except Exception as exc:  # noqa: BLE001
            _LOGGER.debug("Failed replying to Devin ACP server request %s: %s", method, exc)

    def _fail_all(self, exc: BaseException) -> None:
        if self._failure is None:
            self._failure = exc
        pending = list(self._pending.values())
        self._pending.clear()
        for _, fut in pending:
            if not fut.done():
                fut.set_exception(exc)
        for listener in tuple(self._error_listeners):
            listener(exc)

    async def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                line = await self._proc.stdout.readline()
                if not line:
                    break
                raw = line.decode("utf-8", errors="replace").strip()
                if not raw:
                    continue
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    _LOGGER.debug("Ignoring non-JSON line from Devin ACP stdout: %s", raw[:200])
                    continue
                if not isinstance(msg, dict):
                    continue

                if "method" in msg and "id" in msg and msg["id"] is not None:
                    task = asyncio.create_task(
                        self._handle_server_request(
                            msg["id"], str(msg["method"]), msg.get("params")
                        )
                    )
                    self._server_req_tasks.add(task)
                    task.add_done_callback(self._server_req_tasks.discard)
                elif "method" in msg:
                    params = msg.get("params")
                    self._on_notification(
                        str(msg["method"]),
                        params if isinstance(params, dict) else {},
                    )
                elif "id" in msg and msg["id"] in self._pending:
                    method, fut = self._pending.pop(msg["id"])
                    if fut.done():
                        continue
                    if "error" in msg:
                        err = msg["error"]
                        if isinstance(err, dict):
                            fut.set_exception(
                                _AcpRpcError(
                                    method,
                                    err.get("code"),
                                    str(err.get("message", "Unknown RPC error")),
                                    err.get("data"),
                                )
                            )
                        else:
                            fut.set_exception(_AcpRpcError(method, None, str(err)))
                    else:
                        fut.set_result(msg.get("result"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            self._fail_all(RuntimeError(f"Devin ACP stdout reader failed: {exc}"))
            return

        if not self._closed:
            exit_code: int | None = None
            try:
                exit_code = await asyncio.wait_for(self._proc.wait(), timeout=1.0)
            except (asyncio.TimeoutError, ProcessLookupError):
                exit_code = self._proc.returncode
            if self._stderr_task is not None and not self._stderr_task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(self._stderr_task), timeout=0.5)
                except (asyncio.TimeoutError, Exception):  # noqa: BLE001
                    pass
            tail = self.stderr_tail(5)
            suffix = f": {tail}" if tail else ""
            self._fail_all(
                RuntimeError(f"Devin ACP process exited unexpectedly (code={exit_code}){suffix}")
            )

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        proc = self._proc
        if proc is not None and proc.stdin is not None and not proc.stdin.is_closing():
            try:
                proc.stdin.close()
            except OSError:
                pass

        if proc is not None and proc.returncode is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=_PROCESS_WAIT_TIMEOUT_S)
            except asyncio.TimeoutError:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=_PROCESS_WAIT_TIMEOUT_S)
                except asyncio.TimeoutError:
                    pass

        tasks: list[asyncio.Task[Any]] = list(self._server_req_tasks)
        if self._stdout_task is not None:
            tasks.append(self._stdout_task)
        if self._stderr_task is not None:
            tasks.append(self._stderr_task)
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        self._fail_all(RuntimeError("Devin ACP transport closed."))


class _SessionNotificationHub:
    """Routes ACP notifications between session-init metadata and active turn streams."""

    def __init__(self) -> None:
        self.session_id: str | None = None
        self.skills: list[str] | None = None
        self.plugins: list[str] = []
        self.commands_ready = asyncio.Event()
        self.model: str | None = None
        self.reasoning_effort: str | None = None
        self.mode: str | None = None
        self.active_queue: asyncio.Queue[tuple[Any, Any]] | None = None

    def handle_notification(self, method: str, params: dict[str, Any]) -> None:
        msg_session = params.get("sessionId")
        if (
            self.session_id is not None
            and isinstance(msg_session, str)
            and msg_session != self.session_id
        ):
            return

        if method == "session/update":
            update = params.get("update")
            if isinstance(update, dict):
                self._capture_session_metadata(update)

        if self.active_queue is not None:
            self.active_queue.put_nowait((method, params))

    def _capture_session_metadata(self, update: dict[str, Any]) -> None:
        kind = update.get("sessionUpdate")
        if kind == "available_commands_update":
            raw_commands = update.get("availableCommands")
            if isinstance(raw_commands, list):
                skills: list[str] = []
                for entry in raw_commands:
                    if not isinstance(entry, dict):
                        continue
                    meta = entry.get("_meta")
                    category = meta.get("cognition.ai/category") if isinstance(meta, dict) else None
                    name = entry.get("name")
                    if category == "Skills" and isinstance(name, str) and name not in skills:
                        skills.append(name)
                self.skills = skills
                self.commands_ready.set()
        elif kind == "session_info_update":
            meta = update.get("_meta")
            if isinstance(meta, dict) and meta.get("cognition.ai/eventType") == "plugins_activated":
                activated = meta.get("cognition.ai/activatedPlugins")
                if isinstance(activated, list):
                    for plugin in activated:
                        if isinstance(plugin, dict) and isinstance(plugin.get("name"), str):
                            if plugin["name"] not in self.plugins:
                                self.plugins.append(plugin["name"])
        elif kind == "config_option_update":
            options = update.get("configOptions")
            if isinstance(options, list):
                self.update_from_config_options(options)
        elif kind == "current_mode_update":
            mode_id = update.get("currentModeId")
            if isinstance(mode_id, str):
                self.mode = mode_id

    def update_from_config_options(self, config_options: list[dict[str, Any]]) -> None:
        model_opt = _find_config_option(config_options, "model")
        if model_opt and isinstance(model_opt.get("currentValue"), str):
            self.model = model_opt["currentValue"]
        tl_opt = _find_config_option(config_options, "thought_level")
        if tl_opt and isinstance(tl_opt.get("currentValue"), str):
            self.reasoning_effort = tl_opt["currentValue"]
        mode_opt = _find_config_option(config_options, "mode")
        if mode_opt and isinstance(mode_opt.get("currentValue"), str):
            self.mode = mode_opt["currentValue"]

    def handle_permission_request(self, params: dict[str, Any]) -> dict[str, Any]:
        record = _permission_denial_record(params)
        _LOGGER.warning(
            "Devin ACP requested permission for %r (rule=%r), but this backend runs unattended; "
            "request declined.",
            record.get("command"),
            record.get("permission_rule"),
        )
        if self.active_queue is not None:
            self.active_queue.put_nowait((_PERMISSION_DENIED, record))
        return _select_rejection_outcome(params.get("options"))


class DevinClient(BackendClient):
    """Per-session ACP client implementing :class:`BackendClient`."""

    def __init__(
        self,
        transport: _AcpTransport,
        hub: _SessionNotificationHub,
        session_id: str,
        *,
        system_prompt: str = "",
        system_prompt_sent: bool = False,
        fork_degraded: bool = False,
        turn_timeout_s: float | None = None,
        skills_wait_s: float = _SKILLS_WAIT_TIMEOUT_S,
    ) -> None:
        self._transport = transport
        self._hub = hub
        self._session_id = session_id
        self._system_prompt = system_prompt
        self._system_prompt_sent = system_prompt_sent
        self.fork_degraded = fork_degraded
        self._turn_timeout_s = turn_timeout_s
        self._skills_wait_s = skills_wait_s
        self._initialized = False
        self._in_turn = False
        self._context: UsageInfo | None = None

    @property
    def session_id(self) -> str:
        return self._session_id

    async def get_context_usage(self) -> UsageInfo | None:
        return replace(self._context) if self._context is not None else None

    async def list_available_skills(self) -> list[str] | None:
        if not self._hub.commands_ready.is_set() and self._skills_wait_s > 0:
            try:
                await asyncio.wait_for(self._hub.commands_ready.wait(), timeout=self._skills_wait_s)
            except asyncio.TimeoutError:
                pass
        if self._hub.skills is None:
            return None
        return list(self._hub.skills)

    def _build_session_init_event(self) -> SessionInitEvent:
        return SessionInitEvent(
            skills=list(self._hub.skills) if self._hub.skills is not None else [],
            plugins=list(self._hub.plugins),
            agents=[],
            backend="devin",
            model=self._hub.model,
            reasoning_effort=self._hub.reasoning_effort,
            session_id=self._session_id,
            approval_policy=self._hub.mode,
        )

    async def send_message(self, message: str) -> AsyncIterator[BackendEvent]:
        if self._in_turn:
            raise RuntimeError("Concurrent turns on the same Devin session are not supported.")
        self._in_turn = True

        if not self._initialized:
            self._initialized = True
            yield self._build_session_init_event()

        if self._system_prompt and not self._system_prompt_sent:
            prompt_body = f"{self._system_prompt}\n\n{message}" if message else self._system_prompt
            self._system_prompt_sent = True
        else:
            prompt_body = message

        queue: asyncio.Queue[tuple[Any, Any]] = asyncio.Queue()
        self._hub.active_queue = queue

        def on_transport_error(exc: BaseException) -> None:
            queue.put_nowait((_TRANSPORT_ERROR, exc))

        self._transport.add_error_listener(on_transport_error)

        turn_start = time.monotonic()
        prompt_task = asyncio.create_task(
            self._transport.request(
                "session/prompt",
                {
                    "sessionId": self._session_id,
                    "prompt": [{"type": "text", "text": prompt_body}],
                },
                timeout=self._turn_timeout_s,
            )
        )
        prompt_task.add_done_callback(lambda task: queue.put_nowait((_TURN_DONE, task)))

        thought_buf: list[str] = []
        text_buf: list[str] = []
        last_text_segment = ""
        seen_tool_calls: set[str] = set()
        permission_denials: list[Any] = []
        seen_denial_ids: set[str] = set()
        latest_context: UsageInfo | None = None
        stats_duration_ms: int | None = None

        def flush_thinking() -> ThinkingEvent | None:
            if not thought_buf:
                return None
            combined = "".join(thought_buf).strip()
            thought_buf.clear()
            return ThinkingEvent(text=combined) if combined else None

        def flush_text() -> AgentTextEvent | None:
            nonlocal last_text_segment
            if not text_buf:
                return None
            combined = "".join(text_buf).strip()
            text_buf.clear()
            if not combined:
                return None
            last_text_segment = combined
            return AgentTextEvent(text=combined)

        def record_denial(record: dict[str, Any]) -> None:
            call_id = record.get("tool_call_id")
            if isinstance(call_id, str) and call_id:
                if call_id in seen_denial_ids:
                    return
                seen_denial_ids.add(call_id)
            permission_denials.append(record)

        try:
            while True:
                kind, payload = await queue.get()

                if kind is _TRANSPORT_ERROR:
                    raise payload

                if kind is _PERMISSION_DENIED:
                    record_denial(payload)
                    continue

                if kind is _TURN_DONE:
                    thinking_event = flush_thinking()
                    if thinking_event is not None:
                        yield thinking_event
                    text_event = flush_text()
                    if text_event is not None:
                        yield text_event

                    try:
                        result = payload.result()
                    except TimeoutError:
                        await self._transport.notify(
                            "session/cancel", {"sessionId": self._session_id}
                        )
                        raise

                    duration_ms = (
                        stats_duration_ms
                        if stats_duration_ms is not None
                        else int((time.monotonic() - turn_start) * 1000)
                    )
                    usage = _build_usage(result, latest_context, duration_ms)
                    stop_reason = result.get("stopReason")
                    if stop_reason is None or stop_reason == "end_turn":
                        is_error = False
                        errors: list[str] = []
                    else:
                        is_error = True
                        errors = [f"Devin session stopped: {stop_reason}"]

                    yield ResultEvent(
                        text=last_text_segment,
                        usage=usage,
                        is_error=is_error,
                        errors=errors,
                        permission_denials=permission_denials,
                        session_id=self._session_id,
                    )
                    return

                if kind == "_cognition.ai/thinking_complete":
                    thinking_event = flush_thinking()
                    if thinking_event is not None:
                        yield thinking_event
                    continue

                if kind == "_cognition.ai/agent_stopped":
                    stats = payload.get("stats")
                    if isinstance(stats, dict):
                        total_ms = _integer(stats.get("totalTimeMs"))
                        if total_ms is not None:
                            stats_duration_ms = total_ms
                    continue

                if kind != "session/update":
                    continue

                update = payload.get("update")
                if not isinstance(update, dict):
                    continue
                update_type = update.get("sessionUpdate")

                if update_type == "agent_thought_chunk":
                    text_event = flush_text()
                    if text_event is not None:
                        yield text_event
                    chunk = _extract_text_chunk(update)
                    if chunk:
                        thought_buf.append(chunk)
                elif update_type == "agent_message_chunk":
                    thinking_event = flush_thinking()
                    if thinking_event is not None:
                        yield thinking_event
                    chunk = _extract_text_chunk(update)
                    if chunk:
                        text_buf.append(chunk)
                elif update_type == "tool_call":
                    thinking_event = flush_thinking()
                    if thinking_event is not None:
                        yield thinking_event
                    text_event = flush_text()
                    if text_event is not None:
                        yield text_event
                    tool_event = _extract_tool_call_event(update)
                    if tool_event.tool_use_id is not None:
                        if tool_event.tool_use_id in seen_tool_calls:
                            continue
                        seen_tool_calls.add(tool_event.tool_use_id)
                    yield tool_event
                elif update_type == "tool_call_update":
                    meta = update.get("_meta")
                    if isinstance(meta, dict) and meta.get("cognition.ai/rejected") is True:
                        record_denial(
                            {
                                "tool_call_id": update.get("toolCallId"),
                                "command": update.get("title"),
                                "permission_rule": None,
                                "tool_call": update,
                            }
                        )
                elif update_type == "usage_update":
                    used = _integer(update.get("used"))
                    size = _integer(update.get("size"))
                    pct = 100.0 * used / size if used is not None and size else None
                    latest_context = UsageInfo(
                        context_tokens=used,
                        context_window=size,
                        context_percentage=pct,
                    )
                    self._context = replace(latest_context)
        finally:
            self._hub.active_queue = None
            self._transport.remove_error_listener(on_transport_error)
            self._in_turn = False
            if not prompt_task.done():
                await self._transport.notify("session/cancel", {"sessionId": self._session_id})
                prompt_task.cancel()
            await asyncio.gather(prompt_task, return_exceptions=True)


async def _set_config_option(
    transport: _AcpTransport,
    session_id: str,
    config_id: str,
    value: str,
    *,
    timeout: float,
) -> tuple[list[dict[str, Any]], str | None]:
    response = await transport.request(
        "session/set_config_option",
        {"sessionId": session_id, "configId": config_id, "value": value},
        timeout=timeout,
    )
    raw_options = response.get("configOptions")
    options = raw_options if isinstance(raw_options, list) else []
    selected = _find_config_option(options, config_id)
    actual = selected.get("currentValue") if selected is not None else None
    return options, actual if isinstance(actual, str) else None


async def _configure_session_options(
    transport: _AcpTransport,
    session_id: str,
    config_options: list[dict[str, Any]],
    *,
    reasoning_effort: str | None,
    permission_mode: str | None,
    timeout: float,
) -> list[dict[str, Any]]:
    options = list(config_options)

    if reasoning_effort is not None:
        tl_opt = _find_config_option(options, "thought_level")
        if tl_opt is None:
            _LOGGER.warning(
                "Devin ACP session %s does not expose 'thought_level'; ignoring reasoning_effort=%r",
                session_id,
                reasoning_effort,
            )
        else:
            offered = _offered_option_values(tl_opt)
            if offered and reasoning_effort not in offered:
                raise ValueError(
                    f"Unsupported reasoning_effort {reasoning_effort!r} for Devin; "
                    f"offered thought_level values: {', '.join(offered)}"
                )
            updated, actual = await _set_config_option(
                transport, session_id, "thought_level", reasoning_effort, timeout=timeout
            )
            if updated:
                options = updated
            if actual is not None and actual != reasoning_effort:
                raise ValueError(
                    f"Devin ACP rejected thought_level={reasoning_effort!r} "
                    f"(resolved to {actual!r})"
                )

    mode_opt = _find_config_option(options, "mode")
    offered_modes = _offered_option_values(mode_opt)
    explicit_mode = permission_mode or os.environ.get(_ACP_MODE_ENV, "").strip() or None

    if explicit_mode is not None:
        if offered_modes and explicit_mode not in offered_modes:
            raise ValueError(
                f"Unsupported Devin ACP mode {explicit_mode!r}; "
                f"offered values: {', '.join(offered_modes)}"
            )
        updated, actual = await _set_config_option(
            transport, session_id, "mode", explicit_mode, timeout=timeout
        )
        if updated:
            options = updated
        if actual is not None and actual != explicit_mode:
            raise ValueError(f"Devin ACP rejected mode={explicit_mode!r} (resolved to {actual!r})")
    elif mode_opt is not None:
        for candidate in ("bypass", "smart"):
            if offered_modes and candidate not in offered_modes:
                continue
            try:
                updated, actual = await _set_config_option(
                    transport, session_id, "mode", candidate, timeout=timeout
                )
            except _AcpRpcError:
                continue
            if updated:
                options = updated
            if actual is None or actual == candidate:
                break
        else:
            _LOGGER.warning(
                "Devin ACP session %s could not switch to 'bypass' or 'smart'; staying on %r",
                session_id,
                mode_opt.get("currentValue"),
            )

    return options


class DevinBackend(Backend):
    """Backend driving local Devin CLI sessions over ACP JSON-RPC 2.0 stdio."""

    def __init__(
        self,
        reasoning_effort: str | None = None,
        disabled_skills: tuple[str, ...] = (),
        writable_roots: tuple[str, ...] = (),
        plugins: bool = True,
        *,
        permission_mode: str | None = None,
        executable: str | None = None,
        command_prefix: tuple[str, ...] | None = None,
        rpc_timeout_s: float = _DEFAULT_RPC_TIMEOUT_S,
        turn_timeout_s: float | None = None,
        system_prompt_threshold: int | None = None,
    ) -> None:
        self._reasoning_effort = reasoning_effort
        self._disabled_skills = disabled_skills
        self._writable_roots = writable_roots
        self._plugins = plugins
        self._permission_mode = permission_mode
        self._executable = executable
        self._command_prefix = command_prefix
        self._rpc_timeout_s = rpc_timeout_s
        self._turn_timeout_s = turn_timeout_s
        self._system_prompt_threshold = system_prompt_threshold

    def version(self) -> str:
        try:
            cli_path = _resolve_devin_bin(self._executable)
        except FileNotFoundError:
            return ""
        return _devin_cli_version(cli_path)

    def reasoning_effort(self) -> str:
        return self._reasoning_effort or ""

    def _build_argv(self, model: str) -> list[str]:
        if self._command_prefix is not None:
            argv = list(self._command_prefix)
        else:
            cli_path = _resolve_devin_bin(self._executable)
            argv = [cli_path, "acp", "--process-model", "in-process"]
        if model:
            argv.extend(["--model", model])
        return argv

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
        if tools:
            raise NotImplementedError(
                "DevinBackend does not support in-process Python tools; pass external MCP "
                "servers via extra_mcp_servers or use a file-based decision protocol."
            )
        if hooks:
            raise NotImplementedError(
                "DevinBackend does not support per-client SDK hooks; use "
                "AgentLayerConfig.required_tools for shared required-tool checks."
            )
        if disallowed_tools:
            raise NotImplementedError(
                "DevinBackend does not support per-session disallowed_tools restrictions; "
                "configure Devin permission rules or omit disallowed_tools."
            )

        mcp_servers = translate_mcp_servers(extra_mcp_servers)
        session_cwd = (cwd or Path.cwd()).resolve()
        prepared_prompt = (
            spill_system_prompt(system_prompt, session_cwd, threshold=self._system_prompt_threshold)
            if system_prompt
            else ""
        )

        argv = self._build_argv(model)
        hub = _SessionNotificationHub()
        transport = _AcpTransport(
            argv,
            on_notification=hub.handle_notification,
            on_permission_request=hub.handle_permission_request,
        )
        await transport.start()

        session_id: str | None = None
        try:
            init_result = await transport.request(
                "initialize",
                {
                    "protocolVersion": 1,
                    "clientCapabilities": {
                        "fs": {"readTextFile": False, "writeTextFile": False},
                        "terminal": False,
                    },
                },
                timeout=self._rpc_timeout_s,
            )

            agent_caps = init_result.get("agentCapabilities")
            agent_caps_dict = agent_caps if isinstance(agent_caps, dict) else {}
            mcp_caps = agent_caps_dict.get("mcpCapabilities")
            mcp_caps_dict = mcp_caps if isinstance(mcp_caps, dict) else {}
            for server in mcp_servers:
                server_type = server.get("type")
                if server_type == "http" and mcp_caps_dict.get("http") is False:
                    raise ValueError(
                        f"Devin ACP server does not support HTTP MCP servers ({server['name']!r})"
                    )
                if server_type == "sse" and mcp_caps_dict.get("sse") is False:
                    raise ValueError(
                        f"Devin ACP server does not support SSE MCP servers ({server['name']!r})"
                    )

            session_caps = agent_caps_dict.get("sessionCapabilities")
            session_caps_dict = session_caps if isinstance(session_caps, dict) else {}
            supports_fork = (
                "fork" in session_caps_dict
                and session_caps_dict["fork"] is not False
                and session_caps_dict["fork"] is not None
            )

            session_result: dict[str, Any] | None = None
            forked = False
            fork_degraded = False
            if fork_from is not None:
                if supports_fork:
                    try:
                        session_result = await transport.request(
                            "session/fork",
                            {
                                "sessionId": fork_from,
                                "cwd": str(session_cwd),
                                "mcpServers": mcp_servers,
                            },
                            timeout=self._rpc_timeout_s,
                        )
                        forked = True
                    except _AcpRpcError as exc:
                        if exc.code != _RPC_METHOD_NOT_FOUND:
                            raise
                        _LOGGER.warning(
                            "Devin ACP server returned Method not found for session/fork "
                            "(fork_from=%r); falling back to a fresh session/new.",
                            fork_from,
                        )
                        fork_degraded = True
                else:
                    _LOGGER.warning(
                        "Devin ACP server does not advertise session/fork (fork_from=%r); "
                        "falling back to a fresh session/new so the parent session stays "
                        "untouched.",
                        fork_from,
                    )
                    fork_degraded = True

            if not forked:
                session_result = await transport.request(
                    "session/new",
                    {"cwd": str(session_cwd), "mcpServers": mcp_servers},
                    timeout=self._rpc_timeout_s,
                )

            assert session_result is not None
            raw_session_id = session_result.get("sessionId")
            if not isinstance(raw_session_id, str) or not raw_session_id:
                raise RuntimeError(
                    f"Devin ACP session creation returned invalid sessionId: {raw_session_id!r}"
                )
            session_id = raw_session_id
            hub.session_id = session_id

            raw_modes = session_result.get("modes")
            if isinstance(raw_modes, dict) and isinstance(raw_modes.get("currentModeId"), str):
                hub.mode = raw_modes["currentModeId"]

            raw_config_options = session_result.get("configOptions")
            config_options = raw_config_options if isinstance(raw_config_options, list) else []
            hub.update_from_config_options(config_options)
            if hub.model is None and model:
                hub.model = model

            updated_options = await _configure_session_options(
                transport,
                session_id,
                config_options,
                reasoning_effort=self._reasoning_effort,
                permission_mode=self._permission_mode,
                timeout=self._rpc_timeout_s,
            )
            hub.update_from_config_options(updated_options)

            client = DevinClient(
                transport,
                hub,
                session_id,
                system_prompt=prepared_prompt,
                system_prompt_sent=forked,
                fork_degraded=fork_degraded,
                turn_timeout_s=self._turn_timeout_s,
            )
        except BaseException:
            await transport.close()
            raise

        try:
            yield client
        finally:
            if session_id is not None:
                try:
                    await transport.request(
                        "session/close",
                        {"sessionId": session_id},
                        timeout=_CLOSE_RPC_TIMEOUT_S,
                    )
                except Exception:  # noqa: BLE001
                    pass
            await transport.close()
