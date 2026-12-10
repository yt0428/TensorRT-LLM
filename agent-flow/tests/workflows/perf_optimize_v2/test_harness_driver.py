# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for pure-stdlib ``execution/harness_driver.py`` with local HTTP mock servers."""

from __future__ import annotations

import http.server
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import yaml

from agent_flow.workflows.perf_optimize_v2.execution import harness_driver

DRIVER_PATH = Path(harness_driver.__file__).resolve()


def _wait_for_file(path: Path, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.is_file():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for file {path}")


def _pid_alive(pid: int) -> bool:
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


def _start_local_mock_http_server() -> tuple[http.server.ThreadingHTTPServer, int, list[str]]:
    seen_paths: list[str] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            seen_paths.append(self.path)
            if self.path == "/health":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')
                return
            if self.path == "/bench":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"throughput":123.4}')
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            del format, args

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port, seen_paths


def test_harness_driver_standalone_stdlib_and_yaml_roundtrip(tmp_path: Path) -> None:
    """Verify harness_driver.py runs with empty PYTHONPATH and renders valid disagg YAML."""
    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_path),
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": "",
    }
    proc = subprocess.run(
        [sys.executable, str(DRIVER_PATH), "--help"],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--mode" in proc.stdout
    assert "--spec-json" in proc.stdout
    assert "--proxy-port" in proc.stdout

    # Pure-stdlib YAML dump round-trips identically through PyYAML safe_load.
    cfg_path = tmp_path / "config" / "disagg_server_config.yaml"
    copy_path = tmp_path / "out" / "disagg_server_config.yaml"
    doc = harness_driver.render_disagg_server_config(
        {
            "ctx_router_config": {"type": "conversation", "sticky": True},
            "gen_router_config": {"type": "load_balancing", "max_inflight": 64},
            "gen_strip_message_history": True,
            "gen_tokids_ctxbytes": True,
            "conversation_affinity_header_for_subagents": "X-Dynamo-Parent-Session-ID",
            "server_keep_alive_timeout": 3600,
            "internal_request_auth_key": "deadbeef0123456789abcdef",
        },
        proxy_host="127.0.0.1",
        proxy_port=18123,
        ctx_urls=["node-01:8100", "node-02:8101"],
        gen_urls=["node-03:8200"],
        targets=[cfg_path, copy_path],
    )
    loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert loaded == doc
    assert yaml.safe_load(copy_path.read_text(encoding="utf-8")) == doc
    assert loaded["context_servers"]["router"] == {"type": "conversation", "sticky": True}
    assert loaded["generation_servers"]["router"] == {"type": "load_balancing", "max_inflight": 64}
    assert loaded["server_keep_alive_timeout"] == 3600
    assert loaded["internal_request_auth_key"] == "deadbeef0123456789abcdef"


def test_harness_driver_agg_e2e_with_local_http_mock(tmp_path: Path) -> None:
    """End-to-end Agg mode: discovers endpoint, polls /health, runs bench, writes rc=0 receipt."""
    server, port, seen_paths = _start_local_mock_http_server()
    try:
        spool_dir = tmp_path / "spool"
        run_dir = tmp_path / "run-agg"
        out_dir = run_dir / "out"
        ep_file = run_dir / "endpoints" / "agg_server.endpoint"
        ep_file.parent.mkdir(parents=True, exist_ok=True)
        ep_file.write_text(f"127.0.0.1:{port}\n", encoding="utf-8")

        bench_out = out_dir / "bench_reply.json"
        spec_file = run_dir / "harness_spec.json"
        spec_file.write_text(
            json.dumps(
                {
                    "mode": "agg",
                    "job_id": "agg-e2e-1",
                    "token": "tok-agg-e2e",
                    "execution_mode": "multistep",
                    "nodes": 2,
                    "total_gpus": 8,
                    "spool_dir": str(spool_dir),
                    "run_dir": str(run_dir),
                    "out_dir": str(out_dir),
                    "service_status_dir": str(run_dir / "service_status"),
                    "endpoint_file": str(ep_file),
                    "server_port": 9999,
                    "ready_timeout_s": 30,
                    "bench_commands": [
                        (
                            f"{shlex.quote(sys.executable)} -c "
                            '"import sys, urllib.request; from pathlib import Path; '
                            "data = urllib.request.urlopen(sys.argv[1], timeout=5).read(); "
                            'Path(sys.argv[2]).write_bytes(data)" '
                            f'"__BASE_URL__/bench" {shlex.quote(str(bench_out))}'
                        )
                    ],
                }
            ),
            encoding="utf-8",
        )

        proc = subprocess.run(
            [
                sys.executable,
                str(DRIVER_PATH),
                "--mode",
                "agg",
                "--spec-json",
                str(spec_file),
                "--poll-interval-s",
                "0.1",
            ],
            env={
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(tmp_path),
                "PYTHONNOUSERSITE": "1",
                "PYTHONPATH": "",
            },
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "/health" in seen_paths
        assert "/bench" in seen_paths
        assert json.loads(bench_out.read_text(encoding="utf-8")) == {"throughput": 123.4}
        assert (spool_dir / "done" / "agg-e2e-1.rc").read_text(encoding="utf-8").strip() == "0"
        done_doc = json.loads((spool_dir / "done" / "agg-e2e-1.json").read_text(encoding="utf-8"))
        assert done_doc["rc"] == 0
        assert done_doc["reason"] == "exit"
        assert done_doc["token"] == "tok-agg-e2e"
        assert done_doc["deployment"] == "agg"
    finally:
        server.shutdown()
        server.server_close()


def _write_mock_disagg_proxy(
    script_path: Path,
    *,
    env_dump_path: Path,
    argv_dump_path: Path,
    ignore_sigterm: bool = False,
    sigterm_marker: Path | None = None,
    grandchild_pid_file: Path | None = None,
) -> None:
    """Create a real local Python HTTP mock pretending to be ``trtllm-serve disaggregated``."""
    script_path.write_text(
        f"#!{sys.executable}\n"
        "import http.server, json, os, re, signal, subprocess, sys, time\n"
        "from pathlib import Path\n"
        f"Path({str(argv_dump_path)!r}).write_text(json.dumps(sys.argv[1:]), encoding='utf-8')\n"
        "bad_env = sorted(\n"
        "    k for k in os.environ\n"
        "    if k.startswith(('PMI', 'PMIX', 'OMPI', 'MPI', 'SLURM', 'SRUN'))\n"
        ")\n"
        f"Path({str(env_dump_path)!r}).write_text(json.dumps({{'bad_env': bad_env}}), encoding='utf-8')\n"
        "cfg_idx = sys.argv.index('-c') + 1\n"
        "cfg_text = Path(sys.argv[cfg_idx]).read_text(encoding='utf-8')\n"
        "m_port = re.search(r'^port:\\s*(\\d+)\\s*$', cfg_text, re.MULTILINE)\n"
        "assert m_port is not None, f'missing port in {cfg_text}'\n"
        "port = int(m_port.group(1))\n"
        f"if {str(grandchild_pid_file)!r} != 'None':\n"
        "    gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"    Path({str(grandchild_pid_file)!r}).write_text(str(gc.pid), encoding='utf-8')\n"
        "def _on_term(signum, frame):\n"
        f"    if {str(sigterm_marker)!r} != 'None':\n"
        f"        Path({str(sigterm_marker)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
        f"    if not {bool(ignore_sigterm)!r}:\n"
        "        raise SystemExit(0)\n"
        "signal.signal(signal.SIGTERM, _on_term)\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        self.send_response(200)\n"
        "        self.send_header('Content-Type', 'application/json')\n"
        "        self.end_headers()\n"
        "        self.wfile.write(json.dumps({'path': self.path, 'port': port}).encode('utf-8'))\n"
        "    def log_message(self, fmt, *args):\n"
        "        pass\n"
        "srv = http.server.ThreadingHTTPServer(('127.0.0.1', port), H)\n"
        "try:\n"
        "    srv.serve_forever(poll_interval=0.1)\n"
        "except SystemExit:\n"
        "    pass\n"
        "finally:\n"
        "    srv.server_close()\n",
        encoding="utf-8",
    )
    script_path.chmod(0o755)


def test_harness_driver_disagg_port0_env_stripping_and_e2e(tmp_path: Path) -> None:
    """Disagg e2e: --proxy-port 0 binds free port, strips SLURM/PMIX/OMPI, runs mock proxy+bench."""
    spool_dir = tmp_path / "spool"
    run_dir = tmp_path / "run-disagg"
    out_dir = run_dir / "out"
    ep_dir = run_dir / "endpoints"
    ep_dir.mkdir(parents=True, exist_ok=True)
    ctx_ep = ep_dir / "ctx_0.endpoint"
    gen_ep = ep_dir / "gen_0.endpoint"
    ctx_ep.write_text("127.0.0.1:8100\n", encoding="utf-8")
    gen_ep.write_text("127.0.0.1:8200\n", encoding="utf-8")

    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    env_dump = tmp_path / "proxy_env.json"
    argv_dump = tmp_path / "proxy_argv.json"
    mock_proxy = fake_bin / "trtllm-serve"
    _write_mock_disagg_proxy(mock_proxy, env_dump_path=env_dump, argv_dump_path=argv_dump)

    bench_dump = out_dir / "bench_out.json"
    disagg_cfg = run_dir / "config" / "disagg_server_config.yaml"
    disagg_cfg_copy = out_dir / "disagg_server_config.yaml"
    spec_file = run_dir / "disagg_spec.json"
    spec_file.write_text(
        json.dumps(
            {
                "mode": "disagg",
                "job_id": "disagg-port0-e2e",
                "token": "tok-disagg-p0",
                "execution_mode": "multistep",
                "nodes": 2,
                "total_gpus": 8,
                "spool_dir": str(spool_dir),
                "run_dir": str(run_dir),
                "out_dir": str(out_dir),
                "service_status_dir": str(run_dir / "service_status"),
                "ctx_endpoint_files": [str(ctx_ep)],
                "gen_endpoint_files": [str(gen_ep)],
                "disagg_config_path": str(disagg_cfg),
                "disagg_config_copy_path": str(disagg_cfg_copy),
                "proxy_log": str(out_dir / "disagg_proxy.log"),
                "proxy_host": "127.0.0.1",
                "proxy_port": 0,
                "ctx_router_config": {"type": "conversation"},
                "gen_router_config": {"type": "load_balancing"},
                "conversation_affinity_header_for_subagents": "X-Dynamo-Parent-Session-ID",
                "internal_request_auth_key": "shared-auth-secret-0123456789",
                "server_keep_alive_timeout": 3600,
                "ready_timeout_s": 30,
                "bench_commands": [
                    (
                        f"{shlex.quote(sys.executable)} -c "
                        '"import json, os, sys, urllib.request; from pathlib import Path; '
                        "reply = json.loads(urllib.request.urlopen(sys.argv[1], timeout=5).read()); "
                        "reply['dynamo_hdr'] = os.environ.get('AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID'); "
                        "reply['proxy_port_env'] = os.environ.get('PROXY_PORT'); "
                        'Path(sys.argv[2]).write_text(json.dumps(reply))" '
                        f'"__BASE_URL__/v1/completions" {shlex.quote(str(bench_dump))}'
                    )
                ],
            }
        ),
        encoding="utf-8",
    )

    polluted_env = {
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "HOME": str(tmp_path),
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": "",
        "SLURM_JOB_ID": "998877",
        "SLURM_PROCID": "0",
        "PMIX_RANK": "0",
        "PMI_RANK": "0",
        "OMPI_COMM_WORLD_RANK": "2",
        "MPI_LOCALRANKID": "1",
        "SRUN_DEBUG": "3",
    }
    proc = subprocess.run(
        [
            sys.executable,
            str(DRIVER_PATH),
            "--mode",
            "disagg",
            "--spec-json",
            str(spec_file),
            "--proxy-port",
            "0",
            "--poll-interval-s",
            "0.1",
            "--stop-grace-s",
            "5",
        ],
        env=polluted_env,
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"

    # 1. Borrowed scheduler/MPI env vars stripped before starting proxy subprocess!
    assert json.loads(env_dump.read_text(encoding="utf-8")) == {"bad_env": []}

    # 2. Proxy invoked with --server_start_timeout 7200 --request_timeout 7200!
    proxy_argv = json.loads(argv_dump.read_text(encoding="utf-8"))
    assert proxy_argv[:3] == ["disaggregated", "-c", str(disagg_cfg)]
    assert "--server_start_timeout" in proxy_argv
    assert proxy_argv[proxy_argv.index("--server_start_timeout") + 1] == "7200"
    assert "--request_timeout" in proxy_argv
    assert proxy_argv[proxy_argv.index("--request_timeout") + 1] == "7200"

    # 3. Dynamically allocated port > 0 written into disagg_server_config.yaml and reached by bench!
    rendered = yaml.safe_load(disagg_cfg.read_text(encoding="utf-8"))
    chosen_port = int(rendered["port"])
    assert chosen_port > 0
    assert rendered["context_servers"] == {
        "num_instances": 1,
        "urls": ["127.0.0.1:8100"],
        "router": {"type": "conversation"},
    }
    assert rendered["generation_servers"] == {
        "num_instances": 1,
        "urls": ["127.0.0.1:8200"],
        "router": {"type": "load_balancing"},
    }
    assert rendered["server_keep_alive_timeout"] == 3600
    assert rendered["internal_request_auth_key"] == "shared-auth-secret-0123456789"

    bench_reply = json.loads(bench_dump.read_text(encoding="utf-8"))
    assert bench_reply["port"] == chosen_port
    assert bench_reply["proxy_port_env"] == str(chosen_port)
    assert bench_reply["dynamo_hdr"] == "true"

    # 4. Done receipt atomically recorded rc=0, reason=exit, and proxy port is released!
    assert (spool_dir / "done" / "disagg-port0-e2e.rc").read_text(encoding="utf-8").strip() == "0"
    done_doc = json.loads(
        (spool_dir / "done" / "disagg-port0-e2e.json").read_text(encoding="utf-8")
    )
    assert done_doc["rc"] == 0
    assert done_doc["reason"] == "exit"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
        probe_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe_sock.bind(("127.0.0.1", chosen_port))


def test_harness_driver_5s_early_crash_failfast(tmp_path: Path) -> None:
    """Service crash in service_status/*.rc triggers <5s fail-fast in both Agg and Disagg modes."""
    spool_dir = tmp_path / "spool"
    run_dir = tmp_path / "run-ff"
    svc_dir = run_dir / "service_status"
    svc_dir.mkdir(parents=True, exist_ok=True)
    (svc_dir / "ctx_0.rc").write_text("137\n", encoding="utf-8")

    spec_file = run_dir / "ff_spec.json"
    spec_file.write_text(
        json.dumps(
            {
                "mode": "disagg",
                "job_id": "disagg-ff-137",
                "token": "tok-ff-137",
                "spool_dir": str(spool_dir),
                "run_dir": str(run_dir),
                "out_dir": str(run_dir / "out"),
                "service_status_dir": str(svc_dir),
                "ctx_endpoint_files": [str(run_dir / "endpoints" / "ctx_0.endpoint")],
                "gen_endpoint_files": [str(run_dir / "endpoints" / "gen_0.endpoint")],
                "ready_timeout_s": 1800,
                "bench_commands": ["true"],
            }
        ),
        encoding="utf-8",
    )

    t0 = time.monotonic()
    proc = subprocess.run(
        [
            sys.executable,
            str(DRIVER_PATH),
            "--mode",
            "disagg",
            "--spec-json",
            str(spec_file),
            "--poll-interval-s",
            "0.2",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    elapsed = time.monotonic() - t0
    assert proc.returncode == 137
    assert elapsed < 5.0, f"expected fail-fast <5s, took {elapsed:.2f}s"
    assert "ctx_0 exited prematurely" in proc.stderr
    assert (spool_dir / "done" / "disagg-ff-137.rc").read_text(encoding="utf-8").strip() == "137"
    done_doc = json.loads((spool_dir / "done" / "disagg-ff-137.json").read_text(encoding="utf-8"))
    assert done_doc["rc"] == 137
    assert done_doc["reason"] == "error"


def test_harness_driver_bench_ok_rc0_survives_teardown_sigterm_and_reaps_pgid(
    tmp_path: Path,
) -> None:
    """BENCH_OK writes rc=0 immediately, survives teardown SIGTERM, and SIGKILLs stubborn proxy PGID."""
    spool_dir = tmp_path / "spool"
    run_dir = tmp_path / "run-td"
    out_dir = run_dir / "out"
    ep_dir = run_dir / "endpoints"
    ep_dir.mkdir(parents=True, exist_ok=True)
    ctx_ep = ep_dir / "ctx_0.endpoint"
    gen_ep = ep_dir / "gen_0.endpoint"
    ctx_ep.write_text("127.0.0.1:8100\n", encoding="utf-8")
    gen_ep.write_text("127.0.0.1:8200\n", encoding="utf-8")

    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    sigterm_marker = tmp_path / "proxy_got_sigterm.flag"
    grandchild_pid_file = tmp_path / "grandchild.pid"
    _write_mock_disagg_proxy(
        fake_bin / "trtllm-serve",
        env_dump_path=tmp_path / "td_env.json",
        argv_dump_path=tmp_path / "td_argv.json",
        ignore_sigterm=True,
        sigterm_marker=sigterm_marker,
        grandchild_pid_file=grandchild_pid_file,
    )

    spec_file = run_dir / "td_spec.json"
    spec_file.write_text(
        json.dumps(
            {
                "mode": "disagg",
                "job_id": "disagg-td-sigterm",
                "token": "tok-td-sigterm",
                "execution_mode": "multistep",
                "nodes": 2,
                "total_gpus": 8,
                "spool_dir": str(spool_dir),
                "run_dir": str(run_dir),
                "out_dir": str(out_dir),
                "service_status_dir": str(run_dir / "service_status"),
                "ctx_endpoint_files": [str(ctx_ep)],
                "gen_endpoint_files": [str(gen_ep)],
                "disagg_config_path": str(run_dir / "config" / "disagg_server_config.yaml"),
                "proxy_log": str(out_dir / "disagg_proxy.log"),
                "proxy_host": "127.0.0.1",
                "proxy_port": 0,
                "ready_timeout_s": 30,
                "bench_commands": ["true"],
            }
        ),
        encoding="utf-8",
    )

    proc = subprocess.Popen(
        [
            sys.executable,
            str(DRIVER_PATH),
            "--mode",
            "disagg",
            "--spec-json",
            str(spec_file),
            "--poll-interval-s",
            "0.1",
            "--stop-grace-s",
            "15",
        ],
        env={
            "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "HOME": str(tmp_path),
            "PYTHONNOUSERSITE": "1",
            "PYTHONPATH": "",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        # Wait until bench succeeded and proxy received SIGTERM during teardown.
        _wait_for_file(sigterm_marker, timeout_s=10.0)
        # Receipt MUST already exist with rc=0 BEFORE teardown finishes!
        assert (spool_dir / "done" / "disagg-td-sigterm.rc").read_text(
            encoding="utf-8"
        ).strip() == "0"
        # Now send SIGTERM to harness_driver.py mid-teardown.
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=10.0)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)

    assert proc.returncode == 0
    assert (spool_dir / "done" / "disagg-td-sigterm.rc").read_text(encoding="utf-8").strip() == "0"
    done_doc = json.loads(
        (spool_dir / "done" / "disagg-td-sigterm.json").read_text(encoding="utf-8")
    )
    assert done_doc["rc"] == 0
    assert done_doc["reason"] == "exit"

    # Both the stubborn proxy AND its grandchild process in the same PGID must be dead!
    proxy_pid = int(sigterm_marker.read_text(encoding="utf-8").strip())
    grandchild_pid = int(grandchild_pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 5.0
    while (_pid_alive(proxy_pid) or _pid_alive(grandchild_pid)) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _pid_alive(proxy_pid), f"proxy pid {proxy_pid} leaked"
    assert not _pid_alive(grandchild_pid), f"grandchild pid {grandchild_pid} leaked"


def test_harness_driver_pre_bench_sigterm_records_rc143(tmp_path: Path) -> None:
    """SIGTERM arriving BEFORE bench completes MUST write rc=143 (reason=error)."""
    server, port, _ = _start_local_mock_http_server()
    try:
        spool_dir = tmp_path / "spool"
        run_dir = tmp_path / "run-preterm"
        ep_file = run_dir / "endpoints" / "agg_server.endpoint"
        ep_file.parent.mkdir(parents=True, exist_ok=True)
        ep_file.write_text(f"127.0.0.1:{port}\n", encoding="utf-8")
        started_marker = tmp_path / "bench_started.flag"
        spec_file = run_dir / "preterm_spec.json"
        spec_file.write_text(
            json.dumps(
                {
                    "mode": "agg",
                    "job_id": "agg-preterm-143",
                    "token": "tok-preterm",
                    "spool_dir": str(spool_dir),
                    "run_dir": str(run_dir),
                    "out_dir": str(run_dir / "out"),
                    "endpoint_file": str(ep_file),
                    "server_port": port,
                    "ready_timeout_s": 30,
                    "bench_commands": [
                        f"touch {shlex.quote(str(started_marker))}; sleep 30",
                    ],
                }
            ),
            encoding="utf-8",
        )
        proc = subprocess.Popen(
            [
                sys.executable,
                str(DRIVER_PATH),
                "--mode",
                "agg",
                "--spec-json",
                str(spec_file),
                "--poll-interval-s",
                "0.1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            _wait_for_file(started_marker, timeout_s=8.0)
            assert not (spool_dir / "done" / "agg-preterm-143.rc").exists()
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=10.0)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
        assert proc.returncode == 143
        assert (spool_dir / "done" / "agg-preterm-143.rc").read_text(
            encoding="utf-8"
        ).strip() == "143"
        done_doc = json.loads(
            (spool_dir / "done" / "agg-preterm-143.json").read_text(encoding="utf-8")
        )
        assert done_doc["rc"] == 143
        assert done_doc["reason"] == "error"
    finally:
        server.shutdown()
        server.server_close()
