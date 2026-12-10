#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib TCP rsh server/client and transparent ``PATH`` ``ssh`` shim.

Designed for multi-node OpenMPI 5 / PRTE launches inside Enroot single-UID (``uid=0``)
containers where OpenSSH ``sshd`` fails privilege separation or lacks host keys:

- Zero non-stdlib dependencies so it can be staged to ``<spool>/_compute/py_rsh.py`` and run
  directly inside any container with an empty ``PYTHONPATH``.
- Never invokes ``setuid``/``setgid``.
- Authenticates every request with a per-job 256-bit hex token (``0o600`` token file)
  verified in constant time via :func:`hmac.compare_digest`.
- Strips outer scheduler / PMIx / MPI environment variables (``SLURM_*``, ``PMIX_*``,
  ``PMI_*``, ``SRUN_*``, ``OMPI_COMM_WORLD_*``, ``PRTE_*``) before spawning commands.
- Runs each remote command in its own process group (``start_new_session=True``), relays
  ``stdin``/``stdout``/``stderr`` and exit codes, and reaps the entire process group via
  :func:`os.killpg` on client disconnect or server ``SIGTERM``.
- Exposes a transparent ``ssh`` shim placed ahead of system binaries on ``PATH`` so
  ``mpirun`` and ``trtllm-llmapi-launch`` work without ``--prtemca plm_ssh_args ""``.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import secrets
import shlex
import signal
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

#: Default TCP port for per-node ``py_rsh`` daemons inside gang allocations.
DEFAULT_PY_RSH_PORT: int = 22225

#: Outer scheduler and MPI rank prefixes stripped before executing remote commands.
STRIPPED_ENV_PREFIXES: tuple[str, ...] = (
    "SLURM_",
    "PMIX_",
    "PMI_",
    "SRUN_",
    "OMPI_COMM_WORLD_",
    "PRTE_",
)

HDR_FMT: str = "!BI"
HDR_LEN: int = struct.calcsize(HDR_FMT)

TAG_STDIN: int = 0
TAG_STDOUT: int = 1
TAG_STDERR: int = 2
TAG_EXIT: int = 3
TAG_STDIN_EOF: int = 4
TAG_REQ: int = 5

_MAX_REQ_BYTES: int = 1 * 1024 * 1024
_MAX_FRAME_BYTES: int = 16 * 1024 * 1024
_REQ_TIMEOUT_S: float = 15.0

#: OpenSSH flags that take a separate argument (or attached value like ``-oBatchMode=yes``).
_SSH_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-B",
        "-D",
        "-E",
        "-F",
        "-I",
        "-J",
        "-L",
        "-O",
        "-Q",
        "-R",
        "-S",
        "-W",
        "-b",
        "-c",
        "-e",
        "-i",
        "-l",
        "-m",
        "-o",
        "-p",
        "-w",
    }
)


def generate_auth_token() -> str:
    """Return a cryptographically random 256-bit hex authentication token."""
    return secrets.token_hex(32)


def _write_text_atomic(path: Path, text: str, *, mode: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(staging, mode)
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)
    return path


def write_token_file(path: str | Path, token: str | None = None) -> tuple[Path, str]:
    """Atomically write a 256-bit auth token to ``path`` with strict ``0o600`` permissions."""
    resolved_token = token.strip() if token is not None else generate_auth_token()
    if not resolved_token:
        raise ValueError("py_rsh authentication token must be non-empty")
    target = Path(path)
    _write_text_atomic(target, f"{resolved_token}\n", mode=0o600)
    return target, resolved_token


def _read_token_file(path: str | Path) -> str:
    token = Path(path).read_text(encoding="utf-8").strip()
    if not token:
        raise ValueError(f"py_rsh token file {path} is empty")
    return token


def clean_subprocess_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a copy of ``env`` with outer scheduler/PMIx/MPI pollution variables removed."""
    source = os.environ if env is None else env
    return {
        str(k): str(v) for k, v in source.items() if not str(k).startswith(STRIPPED_ENV_PREFIXES)
    }


def send_frame(sock: socket.socket, lock: threading.Lock, tag: int, payload: bytes) -> None:
    """Send a single length-prefixed frame thread-safely over ``sock``."""
    hdr = struct.pack(HDR_FMT, tag, len(payload))
    with lock:
        sock.sendall(hdr + payload)


def recv_exact(sock: socket.socket, n: int) -> bytes | None:
    """Read exactly ``n`` bytes from ``sock``, returning ``None`` on EOF."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def recv_frame(
    sock: socket.socket, *, max_bytes: int = _MAX_FRAME_BYTES
) -> tuple[int | None, bytes | None]:
    """Receive a single ``(tag, payload)`` frame, or ``(None, None)`` on EOF."""
    hdr = recv_exact(sock, HDR_LEN)
    if hdr is None:
        return None, None
    tag, length = struct.unpack(HDR_FMT, hdr)
    if length > max_bytes:
        raise ValueError(f"py_rsh frame length {length} exceeds maximum {max_bytes}")
    payload = recv_exact(sock, length) if length else b""
    if payload is None:
        return None, None
    return tag, payload


def _write_all_fd(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    while written < len(view):
        n = os.write(fd, view[written:])
        if n <= 0:
            break
        written += n


def _write_all_pipe(pipe: Any, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    while written < len(view):
        n = pipe.write(view[written:])
        if n is None:
            return
        if n <= 0:
            break
        written += n


def _pgid_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _kill_process_group(proc: subprocess.Popen[bytes], *, grace_s: float = 1.5) -> None:
    """Terminate and force-reap the session/process group led by ``proc``."""
    pgid = proc.pid
    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        pass

    deadline = time.monotonic() + max(0.0, grace_s)
    while time.monotonic() < deadline:
        if proc.poll() is not None and not _pgid_alive(pgid):
            break
        time.sleep(0.05)

    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass

    if proc.poll() is None:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=2.0)
    except (subprocess.TimeoutExpired, OSError):
        pass


def _parse_rsh_args_detail(raw_args: Sequence[str]) -> tuple[str, str, bool]:
    """Strip OpenSSH/PRTE flags and return ``(host, cmd, null_stdin)``."""
    args = list(raw_args)
    null_stdin = False
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            i += 1
            break
        if arg.startswith("-") and len(arg) >= 2:
            if arg in _SSH_VALUE_FLAGS:
                i += 2
                continue
            prefix = arg[:2]
            if prefix in _SSH_VALUE_FLAGS:
                i += 1
                continue
            if "n" in arg[1:]:
                null_stdin = True
            i += 1
            continue
        break
    if i >= len(args):
        raise ValueError(f"missing target host in rsh/ssh args: {args!r}")
    host_token = args[i].strip()
    host = host_token.split("@", 1)[-1]
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    if not host:
        raise ValueError(f"empty target host in rsh/ssh args: {args!r}")
    cmd_tokens = args[i + 1 :]
    if (
        len(cmd_tokens) >= 3
        and cmd_tokens[0] in ("sh", "bash", "/bin/sh", "/bin/bash")
        and cmd_tokens[1] == "-c"
        and not (
            len(cmd_tokens[2]) >= 2
            and cmd_tokens[2][0] == cmd_tokens[2][-1]
            and cmd_tokens[2][0] in ("'", '"')
        )
        and shlex.quote(cmd_tokens[2]) != cmd_tokens[2]
    ):
        cmd = " ".join([cmd_tokens[0], cmd_tokens[1], *(shlex.quote(t) for t in cmd_tokens[2:])])
    else:
        cmd = " ".join(cmd_tokens)
    if not cmd.strip():
        raise ValueError(f"missing remote command for host {host!r} in args: {args!r}")
    return host, cmd, null_stdin


def parse_rsh_args(raw_args: Sequence[str]) -> tuple[str, str]:
    """Parse OpenSSH/PRTE flags from ``raw_args`` and return ``(host, command)``."""
    host, cmd, _ = _parse_rsh_args_detail(raw_args)
    return host, cmd


def install_ssh_shim_script(
    shim_dir: str | Path,
    *,
    python_bin: str | Path = "python3",
    py_rsh_path: str | Path,
    port: int = DEFAULT_PY_RSH_PORT,
    token_file: str | Path,
    log_file: str | Path | None = None,
) -> Path:
    """Install an executable ``ssh`` shim into ``shim_dir`` backed by ``py_rsh.py client``.

    Placing ``shim_dir`` first on ``PATH`` lets OpenMPI 5 / PRTE and ``trtllm-llmapi-launch``
    invoke ``ssh`` transparently without ``--prtemca plm_ssh_args ""``.
    """
    if not (0 < int(port) <= 65535):
        raise ValueError(f"port must be in 1..65535, got {port!r}")
    target_dir = Path(shim_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    cmd_parts = [
        shlex.quote(str(python_bin)),
        shlex.quote(str(py_rsh_path)),
        "client",
        "--port",
        str(int(port)),
        "--token-file",
        shlex.quote(str(token_file)),
    ]
    if log_file is not None and str(log_file).strip():
        cmd_parts.extend(["--log-file", shlex.quote(str(log_file))])
    cmd_parts.extend(["--", '"$@"'])
    script = "\n".join(
        [
            "#!/usr/bin/env bash",
            "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
            "# SPDX-License-Identifier: Apache-2.0",
            f"exec {' '.join(cmd_parts)}",
            "",
        ]
    )
    return _write_text_atomic(target_dir / "ssh", script, mode=0o755)


class PyRshServer(socketserver.ThreadingTCPServer):
    """Multi-threaded TCP server tracking active child process groups for clean teardown."""

    allow_reuse_address: bool = True
    daemon_threads: bool = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        expected_token: str,
        base_env: Mapping[str, str] | None = None,
    ) -> None:
        if not expected_token:
            raise ValueError("expected_token must be non-empty")
        self.expected_token = expected_token
        self.base_env = None if base_env is None else dict(base_env)
        self._procs_lock = threading.Lock()
        self._active_procs: set[subprocess.Popen[bytes]] = set()
        self._active_sockets: set[socket.socket] = set()
        super().__init__(server_address, _PyRshRequestHandler)

    @property
    def bound_port(self) -> int:
        """Actual bound TCP port (useful when binding ephemeral port ``0``)."""
        return int(self.server_address[1])

    def register_socket(self, sock: socket.socket) -> None:
        with self._procs_lock:
            self._active_sockets.add(sock)

    def unregister_socket(self, sock: socket.socket) -> None:
        with self._procs_lock:
            self._active_sockets.discard(sock)

    def register_proc(self, proc: subprocess.Popen[bytes]) -> None:
        with self._procs_lock:
            self._active_procs.add(proc)

    def unregister_proc(self, proc: subprocess.Popen[bytes]) -> None:
        with self._procs_lock:
            self._active_procs.discard(proc)

    def reap_all_children(self, *, grace_s: float = 1.0) -> None:
        """Terminate and reap all tracked child process groups and close active sockets."""
        with self._procs_lock:
            procs = list(self._active_procs)
            socks = list(self._active_sockets)
        for proc in procs:
            _kill_process_group(proc, grace_s=grace_s)
        for sock in socks:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def shutdown_and_reap(self, *, grace_s: float = 1.0) -> None:
        """Stop accepting connections, reap all child process groups, and close the socket."""
        self.shutdown()
        self.reap_all_children(grace_s=grace_s)
        self.server_close()


class _PyRshRequestHandler(socketserver.BaseRequestHandler):
    server: PyRshServer

    def handle(self) -> None:
        sock: socket.socket = self.request
        self.server.register_socket(sock)
        send_lock = threading.Lock()
        proc: subprocess.Popen[bytes] | None = None
        proc_done = threading.Event()
        client_disconnected = threading.Event()
        try:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            sock.settimeout(_REQ_TIMEOUT_S)
            tag, payload = recv_frame(sock, max_bytes=_MAX_REQ_BYTES)
            if tag != TAG_REQ or payload is None:
                self._reject(sock, send_lock, b"py_rsh: bad request\n")
                return
            try:
                req = json.loads(payload.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                self._reject(sock, send_lock, b"py_rsh: malformed request\n")
                return
            if not isinstance(req, dict):
                self._reject(sock, send_lock, b"py_rsh: malformed request\n")
                return

            tok = req.get("token")
            cmd = req.get("cmd")
            if (
                not isinstance(tok, str)
                or not tok
                or not hmac.compare_digest(tok, self.server.expected_token)
            ):
                self._reject(sock, send_lock, b"py_rsh: auth failed\n")
                return
            if not isinstance(cmd, str) or not cmd.strip():
                self._reject(sock, send_lock, b"py_rsh: empty command\n")
                return

            sock.settimeout(None)
            clean_env = clean_subprocess_env(self.server.base_env)
            proc = subprocess.Popen(
                ["/bin/bash", "-c", cmd],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                env=clean_env,
                start_new_session=True,
            )
            self.server.register_proc(proc)
            assert proc.stdin is not None
            assert proc.stdout is not None
            assert proc.stderr is not None

            def pump_pipe(pipe: Any, out_tag: int) -> None:
                try:
                    while True:
                        data = pipe.read(4096)
                        if not data:
                            break
                        send_frame(sock, send_lock, out_tag, data)
                except OSError:
                    pass
                finally:
                    try:
                        pipe.close()
                    except OSError:
                        pass

            def pump_stdin() -> None:
                assert proc is not None and proc.stdin is not None
                stdin_closed = False

                def _close_stdin() -> None:
                    nonlocal stdin_closed
                    if not stdin_closed:
                        stdin_closed = True
                        try:
                            proc.stdin.close()  # type: ignore[union-attr]
                        except OSError:
                            pass

                try:
                    while True:
                        t, data = recv_frame(sock)
                        if t is None:
                            if not proc_done.is_set():
                                client_disconnected.set()
                                _close_stdin()
                                _kill_process_group(proc, grace_s=0.5)
                            break
                        if t == TAG_STDIN_EOF:
                            _close_stdin()
                            continue
                        if t == TAG_STDIN and data and not stdin_closed:
                            try:
                                _write_all_pipe(proc.stdin, data)
                            except OSError:
                                _close_stdin()
                except (OSError, ValueError):
                    if not proc_done.is_set():
                        client_disconnected.set()
                        _close_stdin()
                        _kill_process_group(proc, grace_s=0.5)
                finally:
                    _close_stdin()

            t_out = threading.Thread(target=pump_pipe, args=(proc.stdout, TAG_STDOUT), daemon=True)
            t_err = threading.Thread(target=pump_pipe, args=(proc.stderr, TAG_STDERR), daemon=True)
            t_in = threading.Thread(target=pump_stdin, daemon=True)
            t_out.start()
            t_err.start()
            t_in.start()

            t_out.join()
            t_err.join()
            rc = proc.wait()
            proc_done.set()

            if not client_disconnected.is_set():
                try:
                    send_frame(sock, send_lock, TAG_EXIT, struct.pack("!i", rc))
                except OSError:
                    pass
        except Exception as exc:
            try:
                self._reject(sock, send_lock, f"py_rsh server err: {exc}\n".encode("utf-8"))
            except OSError:
                pass
        finally:
            if proc is not None:
                self.server.unregister_proc(proc)
                if proc.poll() is None or client_disconnected.is_set():
                    _kill_process_group(proc, grace_s=0.5)
            self.server.unregister_socket(sock)

    @staticmethod
    def _reject(sock: socket.socket, send_lock: threading.Lock, msg: bytes) -> None:
        try:
            send_frame(sock, send_lock, TAG_STDERR, msg)
            send_frame(sock, send_lock, TAG_EXIT, struct.pack("!i", 255))
        except OSError:
            pass


def run_server(
    port: int,
    token_file: str | Path,
    *,
    host: str = "0.0.0.0",
    pid_file: str | Path | None = None,
    ready_file: str | Path | None = None,
) -> int:
    """Run the ``py_rsh`` TCP server until ``SIGTERM``/``SIGINT`` and reap all child groups."""
    expected_token = _read_token_file(token_file)
    pid_path = Path(pid_file) if pid_file and str(pid_file).strip() else None
    ready_path = Path(ready_file) if ready_file and str(ready_file).strip() else None

    with PyRshServer((host, int(port)), expected_token=expected_token) as srv:
        stop_started = threading.Event()

        def _request_shutdown(_signum: int, _frame: Any) -> None:
            if not stop_started.is_set():
                stop_started.set()
                threading.Thread(target=srv.shutdown, daemon=True).start()

        prev_handlers: list[tuple[int, Any]] = []
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                prev_handlers.append((sig, signal.getsignal(sig)))
                signal.signal(sig, _request_shutdown)

        try:
            if pid_path is not None:
                _write_text_atomic(pid_path, f"{os.getpid()}\n", mode=0o644)
            if ready_path is not None:
                _write_text_atomic(
                    ready_path,
                    f"pid={os.getpid()} port={srv.bound_port}\n",
                    mode=0o644,
                )
            srv.serve_forever(poll_interval=0.2)
        finally:
            srv.reap_all_children(grace_s=1.0)
            for sig, prev in prev_handlers:
                signal.signal(sig, prev)
            if pid_path is not None:
                pid_path.unlink(missing_ok=True)
            if ready_path is not None:
                ready_path.unlink(missing_ok=True)
    return 0


def run_client(
    port: int,
    token_file: str | Path,
    raw_args: Sequence[str],
    *,
    connect_timeout_s: float = 15.0,
    log_file: str | Path | None = None,
) -> int:
    """Connect to a remote ``py_rsh`` server, relay stdio, and return the remote exit code."""
    token = _read_token_file(token_file)
    host, cmd, null_stdin = _parse_rsh_args_detail(raw_args)

    if log_file and str(log_file).strip():
        try:
            with open(log_file, "a", encoding="utf-8") as handle:
                handle.write(
                    f"[{time.time():.3f}] host={host} cmd={cmd!r} raw={list(raw_args)!r}\n"
                )
        except OSError:
            pass

    try:
        sock = socket.create_connection((host, int(port)), timeout=connect_timeout_s)
    except OSError as exc:
        sys.stderr.write(f"py_rsh: connect to {host}:{port} failed: {exc}\n")
        return 255

    try:
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        sock.settimeout(None)
        send_lock = threading.Lock()
        req = json.dumps({"token": token, "cmd": cmd}).encode("utf-8")
        send_frame(sock, send_lock, TAG_REQ, req)

        def pump_stdin() -> None:
            try:
                if not null_stdin:
                    while True:
                        data = os.read(0, 4096)
                        if not data:
                            break
                        send_frame(sock, send_lock, TAG_STDIN, data)
                send_frame(sock, send_lock, TAG_STDIN_EOF, b"")
            except OSError:
                pass

        threading.Thread(target=pump_stdin, daemon=True).start()

        while True:
            tag, payload = recv_frame(sock)
            if tag is None:
                return 255
            if tag == TAG_STDOUT and payload:
                _write_all_fd(1, payload)
            elif tag == TAG_STDERR and payload:
                _write_all_fd(2, payload)
            elif tag == TAG_EXIT and payload is not None and len(payload) == 4:
                return int(struct.unpack("!i", payload)[0])
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"py_rsh: transport error for {host}:{port}: {exc}\n")
        return 255
    finally:
        try:
            sock.close()
        except OSError:
            pass


def _build_serve_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="py_rsh.py serve")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=DEFAULT_PY_RSH_PORT)
    parser.add_argument("--token-file", required=True)
    parser.add_argument("--pid-file", default="")
    parser.add_argument("--ready-file", default="")
    return parser


def _build_client_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="py_rsh.py client")
    parser.add_argument("--port", type=int, default=DEFAULT_PY_RSH_PORT)
    parser.add_argument("--token-file", required=True)
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--log-file", default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point supporting ``serve`` and ``client`` subcommands."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw[0] in ("-h", "--help"):
        sys.stdout.write(
            "usage: py_rsh.py {serve,client} ...\n"
            "  serve   --port <P> --token-file <F> [--pid-file <PID>] [--ready-file <READY>]\n"
            "  client  --port <P> --token-file <F> -- [ssh_args...] <host> <cmd...>\n"
        )
        return 0

    mode = raw[0]
    rest = raw[1:]
    if mode == "serve":
        args = _build_serve_parser().parse_args(rest)
        return run_server(
            args.port,
            args.token_file,
            host=args.host,
            pid_file=args.pid_file or None,
            ready_file=args.ready_file or None,
        )
    if mode == "client":
        if "--" in rest:
            split_idx = rest.index("--")
            opt_part = rest[:split_idx]
            rsh_args = rest[split_idx + 1 :]
            args = _build_client_parser().parse_args(opt_part)
        else:
            args, rsh_args = _build_client_parser().parse_known_args(rest)
        return run_client(
            args.port,
            args.token_file,
            rsh_args,
            connect_timeout_s=args.timeout,
            log_file=args.log_file or None,
        )

    sys.stderr.write(f"py_rsh.py: unknown subcommand {mode!r} (expected 'serve' or 'client')\n")
    return 2


__all__ = [
    "DEFAULT_PY_RSH_PORT",
    "HDR_FMT",
    "HDR_LEN",
    "STRIPPED_ENV_PREFIXES",
    "TAG_EXIT",
    "TAG_REQ",
    "TAG_STDERR",
    "TAG_STDIN",
    "TAG_STDIN_EOF",
    "TAG_STDOUT",
    "PyRshServer",
    "clean_subprocess_env",
    "generate_auth_token",
    "install_ssh_shim_script",
    "main",
    "parse_rsh_args",
    "recv_exact",
    "recv_frame",
    "run_client",
    "run_server",
    "send_frame",
    "write_token_file",
]


if __name__ == "__main__":
    raise SystemExit(main())
