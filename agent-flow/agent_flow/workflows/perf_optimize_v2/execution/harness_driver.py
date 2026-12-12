#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Self-contained stdlib Python main-step harness driver for Agg and Disagg runs.

Staged into ``<spool>/_compute/harness_driver.py`` so remote containers execute the
main-step control plane in pure standard-library Python without fragile multi-hundred-line
bash traps:

1. Strips borrowed scheduler/MPI variables (``PMI*``, ``PMIX*``, ``OMPI*``, ``MPI*``,
   ``SLURM*``, ``SRUN*``) before launching ``trtllm-serve disaggregated`` so uvicorn
   subprocesses never trigger PMIx initialization.
2. Allocates a free TCP port dynamically when ``--proxy-port 0`` (or ``proxy_port: 0``),
   renders ``disagg_server_config.yaml`` (preserving ``context_servers.router``,
   ``generation_servers.router``, shared ``internal_request_auth_key``, and
   ``server_keep_alive_timeout: 3600``), and passes
   ``--server_start_timeout 7200 --request_timeout 7200`` by default.
3. Polls ``endpoints/*.endpoint`` every 2s, fails fast within 5s when any
   ``service_status/*.rc`` file appears, and waits for HTTP 200 on ``/health``.
4. Atomically writes ``done/<job_id>.{json,rc}`` idempotently as soon as all
   ``bench_commands`` succeed (immune to teardown signals), then gracefully terminates
   the proxy process group (``SIGTERM`` -> ``STOP_GRACE_S`` -> ``SIGKILL``).

Usage::

    python3 harness_driver.py --mode agg|disagg --spec-json <file> [--proxy-port 0]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

#: Scheduler/MPI environment prefixes stripped before starting the disagg proxy subprocess.
BORROWED_ENV_PREFIXES: tuple[str, ...] = ("PMI", "PMIX", "OMPI", "MPI", "SLURM", "SRUN")

DEFAULT_POLL_INTERVAL_S: float = 2.0
DEFAULT_READY_TIMEOUT_S: float = 1800.0
DEFAULT_STOP_GRACE_S: float = 90.0
STOP_GRACE_S: float = DEFAULT_STOP_GRACE_S
DEFAULT_KEEP_ALIVE_TIMEOUT_S: int = 3600
DEFAULT_SERVER_START_TIMEOUT_S: int = 7200
DEFAULT_REQUEST_TIMEOUT_S: int = 7200
HEALTH_PROBE_TIMEOUT_S: float = 3.0
SUMMARY_MARKER: str = "PERFOPT_HARNESS_DRIVER"

#: Direct HTTP opener ignoring any proxy variables in the container environment.
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))

_YAML_SAFE_STR_RE = re.compile(r"^[A-Za-z0-9._/+-]+$")
_YAML_NUMERIC_RE = re.compile(
    r"^[+-]?(?:0x[0-9a-fA-F]+|0o[0-7]+|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)$"
)
_YAML_RESERVED_WORDS = frozenset(
    {
        "true",
        "false",
        "null",
        "yes",
        "no",
        "on",
        "off",
        "y",
        "n",
        "~",
        ".inf",
        "-.inf",
        "+.inf",
        ".nan",
    }
)


class _DriverError(RuntimeError):
    """Expected control-plane failure carrying a specific process exit code."""

    def __init__(self, message: str, *, returncode: int) -> None:
        super().__init__(message)
        self.returncode = int(returncode)


class _SignalExit(BaseException):
    """Raised from signal handlers prior to ``bench_ok`` to unwind cleanly through ``finally``."""

    def __init__(self, signum: int) -> None:
        super().__init__(f"terminated by signal {signum}")
        self.signum = int(signum)
        self.returncode = 128 + int(signum)


def _format_yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return str(value) if math.isfinite(value) else json.dumps(str(value))
    text = str(value)
    if (
        text
        and _YAML_SAFE_STR_RE.match(text)
        and text.lower() not in _YAML_RESERVED_WORDS
        and not _YAML_NUMERIC_RE.match(text)
        and not text.startswith(("-", "+", "."))
    ):
        return text
    return json.dumps(text)


def _dump_yaml_lines(value: Any, indent: int = 0) -> list[str]:
    pad = " " * indent
    if isinstance(value, Mapping):
        if not value:
            return [f"{pad}{{}}"]
        lines: list[str] = []
        for raw_key, item in value.items():
            key_str = _format_yaml_scalar(str(raw_key))
            if isinstance(item, Mapping):
                if not item:
                    lines.append(f"{pad}{key_str}: {{}}")
                else:
                    lines.append(f"{pad}{key_str}:")
                    lines.extend(_dump_yaml_lines(item, indent + 2))
            elif isinstance(item, (list, tuple)):
                if not item:
                    lines.append(f"{pad}{key_str}: []")
                else:
                    lines.append(f"{pad}{key_str}:")
                    lines.extend(_dump_yaml_lines(item, indent + 2))
            else:
                lines.append(f"{pad}{key_str}: {_format_yaml_scalar(item)}")
        return lines
    if isinstance(value, (list, tuple)):
        if not value:
            return [f"{pad}[]"]
        lines = []
        for item in value:
            if isinstance(item, Mapping) and item:
                sub = _dump_yaml_lines(item, indent + 2)
                lines.append(f"{pad}- {sub[0].lstrip()}")
                lines.extend(sub[1:])
            elif isinstance(item, (list, tuple)) and item:
                lines.append(f"{pad}-")
                lines.extend(_dump_yaml_lines(item, indent + 2))
            else:
                lines.append(f"{pad}- {_format_yaml_scalar(item)}")
        return lines
    return [f"{pad}{_format_yaml_scalar(value)}"]


def dump_yaml_document(data: Any) -> str:
    """Serialize a JSON-compatible object to YAML 1.2 using only the Python standard library."""
    return "\n".join(_dump_yaml_lines(data)) + "\n"


def _write_text_atomic(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return path


def clean_proxy_env(
    env: Mapping[str, str] | None = None,
    *,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return a copy of ``env`` with all ``BORROWED_ENV_PREFIXES`` stripped."""
    source: Mapping[str, str] = os.environ if env is None else env
    merged: dict[str, str] = {str(k): str(v) for k, v in source.items()}
    if extra_env:
        for key, val in extra_env.items():
            merged[str(key)] = str(val)
    return {k: v for k, v in merged.items() if not k.startswith(BORROWED_ENV_PREFIXES)}


def allocate_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral TCP socket and return an available port number."""
    candidates: list[str] = []
    cleaned = str(host or "").strip()
    if cleaned and cleaned not in ("0.0.0.0", "::"):
        candidates.append(cleaned)
    for fallback in ("127.0.0.1", ""):
        if fallback not in candidates:
            candidates.append(fallback)
    last_err: OSError | None = None
    for candidate in candidates:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((candidate, 0))
                port = int(sock.getsockname()[1])
                if port > 0:
                    return port
        except OSError as exc:
            last_err = exc
    raise RuntimeError(f"failed to allocate a free TCP port for host={host!r}: {last_err}")


def build_disagg_server_config(
    spec: Mapping[str, Any],
    *,
    proxy_host: str,
    proxy_port: int,
    ctx_urls: Sequence[str],
    gen_urls: Sequence[str],
) -> dict[str, Any]:
    """Build the ``disagg_server_config.yaml`` document aligned with ``disagg_utils.py``."""
    ctx_router = dict(spec.get("ctx_router_config") or {"type": "conversation"})
    gen_router = dict(spec.get("gen_router_config") or {"type": "load_balancing"})
    doc: dict[str, Any] = {
        "hostname": str(proxy_host),
        "port": int(proxy_port),
        "backend": str(spec.get("backend") or "pytorch"),
        "context_servers": {
            "num_instances": len(ctx_urls),
            "urls": list(ctx_urls),
            "router": ctx_router,
        },
        "generation_servers": {
            "num_instances": len(gen_urls),
            "urls": list(gen_urls),
            "router": gen_router,
        },
        "gen_strip_message_history": bool(spec.get("gen_strip_message_history", True)),
        "gen_tokids_ctxbytes": bool(spec.get("gen_tokids_ctxbytes", True)),
        "server_keep_alive_timeout": int(
            spec.get("server_keep_alive_timeout", DEFAULT_KEEP_ALIVE_TIMEOUT_S)
        ),
    }
    hdr = str(spec.get("conversation_affinity_header_for_subagents") or "").strip()
    if hdr:
        doc["conversation_affinity_header_for_subagents"] = hdr
    auth = str(spec.get("internal_request_auth_key") or "").strip()
    if auth:
        doc["internal_request_auth_key"] = auth
    return doc


def render_disagg_server_config(
    spec: Mapping[str, Any],
    *,
    proxy_host: str,
    proxy_port: int,
    ctx_urls: Sequence[str],
    gen_urls: Sequence[str],
    targets: Sequence[Path],
) -> dict[str, Any]:
    """Build and atomically write ``disagg_server_config.yaml`` to every path in ``targets``."""
    doc = build_disagg_server_config(
        spec,
        proxy_host=proxy_host,
        proxy_port=proxy_port,
        ctx_urls=ctx_urls,
        gen_urls=gen_urls,
    )
    text = dump_yaml_document(doc)
    for target in targets:
        _write_text_atomic(Path(target), text)
    return doc


def check_service_failures(service_status_dir: Path | None) -> tuple[str, int, Path] | None:
    """Return ``(service_name, rc, rc_file)`` if any worker recorded a premature exit, else ``None``."""
    if service_status_dir is None or not service_status_dir.is_dir():
        return None
    try:
        entries = sorted(service_status_dir.glob("*.rc"))
    except OSError:
        return None
    for rc_file in entries:
        if not rc_file.is_file():
            continue
        try:
            content = rc_file.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not content:
            continue
        first_tok = content.splitlines()[0].strip()
        try:
            parsed = int(first_tok)
        except ValueError:
            parsed = 1
        rc = parsed if 1 <= parsed <= 255 else 1
        return rc_file.stem, rc, rc_file
    return None


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return True
    parts = stat_text.rpartition(")")[2].split()
    return not parts or parts[0] != "Z"


def _tail_file(path: Path | None, lines: int = 40) -> str:
    if path is None or not path.is_file():
        return ""
    try:
        return "".join(
            path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)[-lines:]
        )
    except OSError:
        return ""


def _read_nonempty_line(path: Path) -> str:
    if not path.is_file():
        return ""
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    return text.splitlines()[0].strip() if text else ""


def _check_premature_exits(
    *,
    service_status_dir: Path | None,
    proxy_proc: subprocess.Popen[Any] | None = None,
    proxy_log: Path | None = None,
    server_pid: int | None = None,
) -> None:
    failed = check_service_failures(service_status_dir)
    if failed is not None:
        svc_name, svc_rc, rc_file = failed
        raise _DriverError(
            f"harness_driver: service step {svc_name} exited prematurely "
            f"(rc={svc_rc}, status_file={rc_file})",
            returncode=svc_rc,
        )
    if proxy_proc is not None and proxy_proc.poll() is not None:
        raw_rc = int(proxy_proc.returncode)
        eff_rc = raw_rc if 1 <= raw_rc <= 255 else 1
        tail = _tail_file(proxy_log, lines=30)
        suffix = f"\n--- proxy log tail ({proxy_log}) ---\n{tail}" if tail else ""
        raise _DriverError(
            f"harness_driver: disagg proxy exited prematurely (rc={raw_rc}, log={proxy_log}){suffix}",
            returncode=eff_rc,
        )
    if server_pid is not None and server_pid > 0 and not _pid_alive(server_pid):
        # Give the server's exit trap a brief moment to flush its exact rc into service_status/.
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            failed = check_service_failures(service_status_dir)
            if failed is not None:
                svc_name, svc_rc, rc_file = failed
                raise _DriverError(
                    f"harness_driver: service step {svc_name} exited prematurely "
                    f"(rc={svc_rc}, status_file={rc_file})",
                    returncode=svc_rc,
                )
            time.sleep(0.05)
        raise _DriverError(
            f"harness_driver: local server process pid={server_pid} exited prematurely",
            returncode=1,
        )


def wait_for_endpoints(
    endpoint_files: Sequence[Path],
    *,
    service_status_dir: Path | None = None,
    server_pid: int | None = None,
    timeout_s: float = DEFAULT_READY_TIMEOUT_S,
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
) -> list[str]:
    """Poll ``endpoint_files`` every ``poll_interval_s`` until all are non-empty."""
    deadline = time.monotonic() + max(0.1, float(timeout_s))
    interval = max(0.05, float(poll_interval_s))
    paths = [Path(p) for p in endpoint_files]
    while True:
        _check_premature_exits(
            service_status_dir=service_status_dir,
            server_pid=server_pid,
        )
        urls = [_read_nonempty_line(p) for p in paths]
        if all(urls):
            return urls
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            missing = [str(p) for p, u in zip(paths, urls) if not u]
            raise _DriverError(
                f"harness_driver: timed out after {timeout_s:.0f}s waiting for endpoints: "
                f"{', '.join(missing)}",
                returncode=124,
            )
        time.sleep(min(interval, remaining))


def probe_health_once(url: str, *, timeout_s: float = HEALTH_PROBE_TIMEOUT_S) -> bool:
    """Return True iff HTTP GET ``url`` responds with status 200."""
    req = urllib.request.Request(url, method="GET")
    try:
        with _DIRECT.open(req, timeout=timeout_s) as resp:
            return int(getattr(resp, "status", 0)) == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def _parse_endpoint_host_port(raw_endpoint: str, default_port: int) -> tuple[str, int]:
    cleaned = raw_endpoint.strip()
    if cleaned.startswith("http://"):
        cleaned = cleaned[len("http://") :]
    elif cleaned.startswith("https://"):
        cleaned = cleaned[len("https://") :]
    cleaned = cleaned.split("/", 1)[0]
    if ":" in cleaned:
        host_part, port_part = cleaned.rsplit(":", 1)
        if host_part and port_part.isdigit():
            return host_part, int(port_part)
    return cleaned, int(default_port)


def wait_for_health(
    base_url: str,
    *,
    service_status_dir: Path | None = None,
    proxy_proc: subprocess.Popen[Any] | None = None,
    proxy_log: Path | None = None,
    server_pid: int | None = None,
    endpoint_file: Path | None = None,
    default_port: int = 8000,
    timeout_s: float = DEFAULT_READY_TIMEOUT_S,
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
) -> str:
    """Wait until ``<base_url>/health`` returns HTTP 200, failing fast on service/proxy crash."""
    deadline = time.monotonic() + max(0.1, float(timeout_s))
    interval = max(0.05, float(poll_interval_s))
    current_base = base_url.rstrip("/")
    while True:
        _check_premature_exits(
            service_status_dir=service_status_dir,
            proxy_proc=proxy_proc,
            proxy_log=proxy_log,
            server_pid=server_pid,
        )
        if endpoint_file is not None:
            ep_text = _read_nonempty_line(endpoint_file)
            if ep_text:
                ep_host, ep_port = _parse_endpoint_host_port(ep_text, default_port)
                if ep_host:
                    current_base = f"http://{ep_host}:{ep_port}"
        health_url = f"{current_base}/health"
        if probe_health_once(health_url, timeout_s=HEALTH_PROBE_TIMEOUT_S):
            return current_base
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise _DriverError(
                f"harness_driver: timed out after {timeout_s:.0f}s waiting for {health_url}",
                returncode=124,
            )
        time.sleep(min(interval, remaining))


def write_done_receipt(
    *,
    done_json: Path | None,
    done_rc: Path | None,
    rc: int,
    job_id: str,
    token: str = "",
    deployment: str = "agg",
    nodes: int = 1,
    total_gpus: int = 1,
    execution_mode: str = "multistep",
) -> dict[str, Any]:
    """Atomically write ``<spool>/done/<job_id>.json`` and ``<spool>/done/<job_id>.rc``."""
    rc_i = int(rc)
    reason = "exit" if rc_i == 0 else ("timeout" if rc_i == 124 else "error")
    payload: dict[str, Any] = {
        "job_id": str(job_id),
        "rc": rc_i,
        "reason": reason,
        "token": str(token),
        "execution_mode": str(execution_mode or "multistep"),
        "deployment": str(deployment),
        "nodes": int(nodes),
        "total_gpus": int(total_gpus),
        "finished_at": time.time(),
    }
    if done_json is not None:
        _write_text_atomic(Path(done_json), json.dumps(payload, indent=2, sort_keys=True) + "\n")
    if done_rc is not None:
        _write_text_atomic(Path(done_rc), f"{rc_i}\n")
    return payload


class DoneReceiptGuard:
    """Idempotent wrapper ensuring ``done/<job_id>.{json,rc}`` is written at most once."""

    def __init__(
        self,
        *,
        done_json: Path | None,
        done_rc: Path | None,
        job_id: str,
        token: str = "",
        deployment: str = "agg",
        nodes: int = 1,
        total_gpus: int = 1,
        execution_mode: str = "multistep",
    ) -> None:
        self.done_json = Path(done_json) if done_json else None
        self.done_rc = Path(done_rc) if done_rc else None
        self.job_id = str(job_id)
        self.token = str(token)
        self.deployment = str(deployment)
        self.nodes = int(nodes)
        self.total_gpus = int(total_gpus)
        self.execution_mode = str(execution_mode or "multistep")
        self.written: bool = False
        self.written_rc: int | None = None

    def write(self, rc: int) -> bool:
        """Write the receipt atomically on the first invocation; no-op afterwards."""
        if self.written:
            return False
        self.written = True
        self.written_rc = int(rc)
        if self.done_json is not None or self.done_rc is not None:
            write_done_receipt(
                done_json=self.done_json,
                done_rc=self.done_rc,
                rc=self.written_rc,
                job_id=self.job_id,
                token=self.token,
                deployment=self.deployment,
                nodes=self.nodes,
                total_gpus=self.total_gpus,
                execution_mode=self.execution_mode,
            )
        return True


def stop_process_group(
    proc: subprocess.Popen[Any] | None,
    *,
    grace_s: float = STOP_GRACE_S,
    should_escalate: Any = None,
) -> int | None:
    """Gracefully terminate ``proc``'s process group (``SIGTERM`` -> ``grace_s`` -> ``SIGKILL``)."""
    if proc is None:
        return None
    if proc.poll() is not None:
        return proc.returncode
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        try:
            proc.terminate()
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + max(0.0, float(grace_s))
    escalated = False
    while proc.poll() is None and time.monotonic() < deadline:
        if not escalated and callable(should_escalate) and should_escalate():
            escalated = True
            deadline = min(deadline, time.monotonic() + 1.0)
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            break
        try:
            proc.wait(timeout=min(0.25, max(0.01, remaining)))
            break
        except subprocess.TimeoutExpired:
            pass
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            pass
    return proc.returncode


def _resolve_proxy_host(spec: Mapping[str, Any], override: str = "") -> str:
    for candidate in (
        override,
        str(spec.get("proxy_host") or ""),
        os.environ.get("PROXY_HOST", ""),
        os.environ.get("HEAD_NODE", ""),
    ):
        cleaned = candidate.strip()
        if cleaned:
            return cleaned
    try:
        return socket.getfqdn() or socket.gethostname()
    except OSError:
        return "127.0.0.1"


def _resolve_agg_host(spec: Mapping[str, Any], override: str = "") -> str:
    for candidate in (
        override,
        str(spec.get("server_host") or ""),
        os.environ.get("HEAD_NODE", ""),
        os.environ.get("SELF_HOST", ""),
    ):
        cleaned = candidate.strip()
        if cleaned:
            return cleaned
    try:
        return socket.getfqdn() or socket.gethostname()
    except OSError:
        return "127.0.0.1"


def _build_proxy_argv(
    spec: Mapping[str, Any],
    *,
    config_path: Path,
    proxy_host: str,
    proxy_port: int,
    server_start_timeout: int,
    request_timeout: int,
) -> list[str]:
    custom_cmd = spec.get("proxy_command")
    if isinstance(custom_cmd, Sequence) and not isinstance(custom_cmd, (str, bytes)) and custom_cmd:
        subs = {
            "{config_path}": str(config_path),
            "{proxy_host}": str(proxy_host),
            "{proxy_port}": str(int(proxy_port)),
            "{server_start_timeout}": str(int(server_start_timeout)),
            "{request_timeout}": str(int(request_timeout)),
        }
        argv: list[str] = []
        for raw_tok in custom_cmd:
            tok = str(raw_tok)
            for placeholder, replacement in subs.items():
                tok = tok.replace(placeholder, replacement)
            argv.append(tok)
        return argv
    proxy_bin = str(spec.get("proxy_bin") or "trtllm-serve").strip() or "trtllm-serve"
    return [
        proxy_bin,
        "disaggregated",
        "-c",
        str(config_path),
        "--server_start_timeout",
        str(int(server_start_timeout)),
        "--request_timeout",
        str(int(request_timeout)),
    ]


def _start_proxy_process(
    argv: Sequence[str],
    *,
    log_path: Path,
    env: Mapping[str, str],
) -> subprocess.Popen[Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log_handle:
        return subprocess.Popen(
            list(argv),
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            env=dict(env),
            start_new_session=True,
        )


def _resolve_done_paths(spec: Mapping[str, Any]) -> tuple[Path | None, Path | None]:
    raw_json = str(spec.get("done_json") or "").strip()
    raw_rc = str(spec.get("done_rc") or "").strip()
    if raw_json or raw_rc:
        return (Path(raw_json) if raw_json else None, Path(raw_rc) if raw_rc else None)
    spool_dir = str(spec.get("spool_dir") or "").strip()
    job_id = str(spec.get("job_id") or "").strip()
    if spool_dir and job_id:
        done_dir = Path(spool_dir) / "done"
        return done_dir / f"{job_id}.json", done_dir / f"{job_id}.rc"
    return None, None


def run_driver(
    spec: Mapping[str, Any],
    *,
    mode_override: str | None = None,
    proxy_host_override: str = "",
    proxy_port_override: int | None = None,
    server_host_override: str = "",
    server_pid: int | None = None,
    stop_grace_s: float | None = None,
    poll_interval_s: float | None = None,
    install_signal_handlers: bool = True,
) -> int:
    """Execute the Agg or Disagg main-step lifecycle according to ``spec``."""
    mode = str(mode_override or spec.get("mode") or spec.get("deployment") or "").strip().lower()
    if mode not in ("agg", "disagg"):
        raise ValueError(f"unsupported driver mode {mode!r}; expected 'agg' or 'disagg'")

    job_id = str(spec.get("job_id") or "job").strip()
    token = str(spec.get("token") or "").strip()
    nodes = max(1, int(spec.get("nodes") or 1))
    total_gpus = max(1, int(spec.get("total_gpus") or 1))
    execution_mode = str(spec.get("execution_mode") or "multistep").strip() or "multistep"
    ready_timeout_s = max(1.0, float(spec.get("ready_timeout_s") or DEFAULT_READY_TIMEOUT_S))
    eff_poll_s = (
        max(0.05, float(poll_interval_s))
        if poll_interval_s is not None
        else max(0.05, float(spec.get("poll_interval_s") or DEFAULT_POLL_INTERVAL_S))
    )
    eff_grace_s = (
        max(0.0, float(stop_grace_s))
        if stop_grace_s is not None
        else max(0.0, float(spec.get("stop_grace_s", STOP_GRACE_S)))
    )
    run_dir = str(spec.get("run_dir") or "").rstrip("/")
    out_dir = str(spec.get("out_dir") or "").rstrip("/")
    raw_svc_dir = str(spec.get("service_status_dir") or "").strip()
    service_status_dir = Path(raw_svc_dir) if raw_svc_dir else None
    raw_gang_done = str(spec.get("gang_done_file") or "").strip()
    gang_done_file = Path(raw_gang_done) if raw_gang_done else None

    done_json, done_rc = _resolve_done_paths(spec)
    receipt = DoneReceiptGuard(
        done_json=done_json,
        done_rc=done_rc,
        job_id=job_id,
        token=token,
        deployment=mode,
        nodes=nodes,
        total_gpus=total_gpus,
        execution_mode=execution_mode,
    )

    proxy_proc: subprocess.Popen[Any] | None = None
    active_bench_proc: subprocess.Popen[Any] | None = None
    bench_ok = False
    in_teardown = False
    teardown_signalled = False
    final_rc = 1
    report: dict[str, Any] = {
        "mode": mode,
        "job_id": job_id,
        "base_url": "",
        "proxy_port": None,
        "bench_ok": False,
        "rc": 1,
        "error": "",
    }

    prev_sigterm = None
    prev_sigint = None

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal teardown_signalled
        if in_teardown or bench_ok:
            teardown_signalled = True
            return
        raise _SignalExit(signum)

    if install_signal_handlers:
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

    try:
        if out_dir:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
        if service_status_dir is not None:
            service_status_dir.mkdir(parents=True, exist_ok=True)

        bench_env = dict(os.environ)

        if mode == "agg":
            server_port = int(spec.get("server_port") or 8000)
            server_host = _resolve_agg_host(spec, override=server_host_override)
            raw_ep = str(spec.get("endpoint_file") or "").strip()
            ep_path = Path(raw_ep) if raw_ep else None
            initial_base_url = f"http://{server_host}:{server_port}"
            resolved_base_url = wait_for_health(
                initial_base_url,
                service_status_dir=service_status_dir,
                server_pid=server_pid,
                endpoint_file=ep_path,
                default_port=server_port,
                timeout_s=ready_timeout_s,
                poll_interval_s=eff_poll_s,
            )
            resolved_host, resolved_port = _parse_endpoint_host_port(resolved_base_url, server_port)
            bench_env["HEAD_NODE"] = resolved_host
            bench_env["SERVER_PORT"] = str(resolved_port)
            bench_env["BASE_URL"] = resolved_base_url
            report["base_url"] = resolved_base_url
        else:
            ctx_files = [Path(p) for p in (spec.get("ctx_endpoint_files") or ())]
            gen_files = [Path(p) for p in (spec.get("gen_endpoint_files") or ())]
            if not ctx_files or not gen_files:
                raise _DriverError(
                    "harness_driver: disagg spec requires non-empty ctx_endpoint_files and "
                    "gen_endpoint_files",
                    returncode=1,
                )
            all_urls = wait_for_endpoints(
                [*ctx_files, *gen_files],
                service_status_dir=service_status_dir,
                server_pid=server_pid,
                timeout_s=ready_timeout_s,
                poll_interval_s=eff_poll_s,
            )
            ctx_urls = all_urls[: len(ctx_files)]
            gen_urls = all_urls[len(ctx_files) :]

            proxy_host = _resolve_proxy_host(spec, override=proxy_host_override)
            raw_proxy_port = (
                proxy_port_override
                if proxy_port_override is not None
                else (8000 if spec.get("proxy_port") is None else spec["proxy_port"])
            )
            req_proxy_port = int(raw_proxy_port)
            if req_proxy_port == 0:
                proxy_port = allocate_free_port(proxy_host)
            elif 0 < req_proxy_port <= 65535:
                proxy_port = req_proxy_port
            else:
                raise _DriverError(
                    f"harness_driver: invalid proxy_port {req_proxy_port!r}",
                    returncode=1,
                )
            report["proxy_port"] = proxy_port

            disagg_cfg_path = Path(
                str(spec.get("disagg_config_path") or f"{run_dir}/config/disagg_server_config.yaml")
            )
            targets = [disagg_cfg_path]
            raw_copy = str(spec.get("disagg_config_copy_path") or "").strip()
            if raw_copy and Path(raw_copy) != disagg_cfg_path:
                targets.append(Path(raw_copy))

            render_disagg_server_config(
                spec,
                proxy_host=proxy_host,
                proxy_port=proxy_port,
                ctx_urls=ctx_urls,
                gen_urls=gen_urls,
                targets=targets,
            )

            server_start_timeout = max(
                1,
                int(
                    spec.get("server_start_timeout")
                    or max(DEFAULT_SERVER_START_TIMEOUT_S, int(ready_timeout_s))
                ),
            )
            request_timeout = max(
                1,
                int(spec.get("request_timeout") or DEFAULT_REQUEST_TIMEOUT_S),
            )
            proxy_argv = _build_proxy_argv(
                spec,
                config_path=disagg_cfg_path,
                proxy_host=proxy_host,
                proxy_port=proxy_port,
                server_start_timeout=server_start_timeout,
                request_timeout=request_timeout,
            )
            proxy_log = Path(
                str(spec.get("proxy_log") or f"{out_dir or run_dir or '.'}/disagg_proxy.log")
            )
            proxy_extra_env = (
                spec.get("proxy_env") if isinstance(spec.get("proxy_env"), Mapping) else None
            )
            proxy_env = clean_proxy_env(os.environ, extra_env=proxy_extra_env)
            proxy_proc = _start_proxy_process(proxy_argv, log_path=proxy_log, env=proxy_env)

            proxy_base_url = f"http://{proxy_host}:{proxy_port}"
            resolved_base_url = wait_for_health(
                proxy_base_url,
                service_status_dir=service_status_dir,
                proxy_proc=proxy_proc,
                proxy_log=proxy_log,
                server_pid=server_pid,
                timeout_s=ready_timeout_s,
                poll_interval_s=eff_poll_s,
            )
            bench_env["PROXY_HOST"] = proxy_host
            bench_env["PROXY_PORT"] = str(proxy_port)
            bench_env["BASE_URL"] = resolved_base_url
            bench_env["AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID"] = "true"
            report["base_url"] = resolved_base_url

        raw_bench_cmds = spec.get("bench_commands") or ()
        for raw_cmd in raw_bench_cmds:
            cmd = (
                str(raw_cmd)
                .replace("__BASE_URL__", resolved_base_url)
                .replace("__REMOTE_RUN_DIR__", run_dir)
                .replace("__REMOTE_OUT_DIR__", out_dir)
            )
            active_bench_proc = subprocess.Popen(
                ["bash", "-c", cmd],
                env=bench_env,
                start_new_session=True,
            )
            cmd_rc = active_bench_proc.wait()
            active_bench_proc = None
            if cmd_rc != 0:
                eff_cmd_rc = (
                    cmd_rc if 1 <= cmd_rc <= 255 else (128 + abs(cmd_rc) if cmd_rc < 0 else 1)
                )
                raise _DriverError(
                    f"harness_driver: bench command exited with rc={cmd_rc}: {cmd}",
                    returncode=eff_cmd_rc,
                )

        bench_ok = True
        final_rc = 0
        report["bench_ok"] = True
        report["rc"] = 0
        receipt.write(0)
        if gang_done_file is not None:
            _write_text_atomic(gang_done_file, "0\n")
    except _DriverError as exc:
        final_rc = exc.returncode
        report["rc"] = final_rc
        report["error"] = str(exc)
        print(str(exc), file=sys.stderr, flush=True)
    except _SignalExit as exc:
        final_rc = exc.returncode
        report["rc"] = final_rc
        report["error"] = str(exc)
        print(f"harness_driver: {exc}", file=sys.stderr, flush=True)
    except FileNotFoundError as exc:
        final_rc = 127
        report["rc"] = 127
        report["error"] = f"FileNotFoundError: {exc}"
        print(f"harness_driver: command not found: {exc}", file=sys.stderr, flush=True)
    except Exception as exc:  # noqa: BLE001 - top-level driver error boundary
        final_rc = 1
        report["rc"] = 1
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(f"harness_driver: unexpected error: {exc}", file=sys.stderr, flush=True)
    finally:
        in_teardown = True
        if active_bench_proc is not None and active_bench_proc.poll() is None:
            stop_process_group(
                active_bench_proc,
                grace_s=min(5.0, eff_grace_s),
                should_escalate=lambda: teardown_signalled,
            )
        if proxy_proc is not None:
            stop_process_group(
                proxy_proc,
                grace_s=eff_grace_s,
                should_escalate=lambda: teardown_signalled,
            )
        if not bench_ok:
            if final_rc == 0:
                final_rc = 143
                report["rc"] = final_rc
            receipt.write(final_rc)
            if gang_done_file is not None and not gang_done_file.is_file():
                _write_text_atomic(gang_done_file, f"{final_rc}\n")
        else:
            final_rc = 0
            report["rc"] = 0
            receipt.write(0)
        print(f"{SUMMARY_MARKER} {json.dumps(report, sort_keys=True)}", flush=True)
        if install_signal_handlers:
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)

    return final_rc


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pure-stdlib main-step harness driver for Agg and Disagg TensorRT-LLM runs."
    )
    parser.add_argument(
        "--mode",
        choices=("agg", "disagg"),
        default=None,
        help="Execution deployment mode (overrides spec JSON when specified).",
    )
    parser.add_argument(
        "--spec-json",
        required=True,
        type=Path,
        help="Path to the JSON specification describing endpoints, proxy, and bench commands.",
    )
    parser.add_argument(
        "--proxy-host",
        default="",
        help="Override proxy bind/advertise host for disaggregated mode.",
    )
    parser.add_argument(
        "--proxy-port",
        type=int,
        default=None,
        help="Override proxy TCP port (pass 0 to dynamically allocate a free TCP port).",
    )
    parser.add_argument(
        "--server-host",
        default="",
        help="Override target server host for aggregated mode.",
    )
    parser.add_argument(
        "--server-pid",
        type=int,
        default=None,
        help="Optional local server PID to watch for premature exit (Gang rank-0 mode).",
    )
    parser.add_argument(
        "--stop-grace-s",
        type=float,
        default=None,
        help=f"Seconds between SIGTERM and SIGKILL when stopping the proxy (default {STOP_GRACE_S:.0f}s).",
    )
    parser.add_argument(
        "--poll-interval-s",
        type=float,
        default=None,
        help=f"Polling interval in seconds for endpoints/health (default {DEFAULT_POLL_INTERVAL_S:.1f}s).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``harness_driver.py``."""
    args = _build_parser().parse_args(argv)
    spec = json.loads(args.spec_json.read_text(encoding="utf-8"))
    if not isinstance(spec, Mapping):
        raise ValueError(f"spec JSON must be an object: {args.spec_json}")
    return run_driver(
        spec,
        mode_override=args.mode,
        proxy_host_override=args.proxy_host,
        proxy_port_override=args.proxy_port,
        server_host_override=args.server_host,
        server_pid=args.server_pid,
        stop_grace_s=args.stop_grace_s,
        poll_interval_s=args.poll_interval_s,
    )


if __name__ == "__main__":
    sys.exit(main())
