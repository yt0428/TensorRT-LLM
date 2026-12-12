# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit and loopback TCP end-to-end tests for ``py_rsh`` and ``common_runtime``."""

from __future__ import annotations

import json
import os
import shlex
import signal
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from agent_flow.workflows.perf_optimize_v2.execution import (
    OverlayValidationError,
    clean_subprocess_env,
    derive_parallel_sizes_from_config,
    format_serve_parallel_flags,
    generate_auth_token,
    install_ssh_shim_script,
    merge_serving_config_and_overlay,
    parse_rsh_args,
    render_py_rsh_gang_bootstrap_lines,
    render_strip_outer_scheduler_env_lines,
    render_triton_local_cache_lines,
    render_unified_autotuner_cache_lines,
    render_venv_path_lines,
    write_token_file,
)
from agent_flow.workflows.perf_optimize_v2.execution import py_rsh as py_rsh_mod


def _alloc_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_file(path: Path, *, timeout_s: float = 10.0) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.is_file():
            content = path.read_text(encoding="utf-8").strip()
            if content:
                return content
        time.sleep(0.05)
    raise TimeoutError(f"timed out waiting for non-empty file {path}")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_pid_dead(pid: int, *, timeout_s: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


def test_py_rsh_standalone_zero_dependency_and_token_file_permissions(tmp_path: Path) -> None:
    """py_rsh.py runs standalone with empty PYTHONPATH and writes 0o600 256-bit tokens."""
    py_rsh_file = Path(py_rsh_mod.__file__).resolve()
    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_path),
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": "",
    }
    res = subprocess.run(
        [sys.executable, str(py_rsh_file), "--help"],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "serve" in res.stdout and "client" in res.stdout

    tok = generate_auth_token()
    assert len(tok) == 64
    assert all(ch in "0123456789abcdef" for ch in tok)

    tok_path, written_tok = write_token_file(tmp_path / "secrets" / "py_rsh.token")
    assert tok_path.is_file()
    assert len(written_tok) == 64
    assert (tok_path.stat().st_mode & 0o777) == 0o600
    assert tok_path.read_text(encoding="utf-8").strip() == written_tok


def test_parse_rsh_args_and_clean_subprocess_env() -> None:
    """parse_rsh_args strips OpenSSH/PRTE flags cleanly and clean_subprocess_env strips scheduler vars."""
    host, cmd = parse_rsh_args(
        [
            "-x",
            "-n",
            "-q",
            "-T",
            "-o",
            "StrictHostKeyChecking=no",
            "-oBatchMode=yes",
            "-p",
            "22",
            "-i",
            "/dev/null",
            "-l",
            "worker",
            "-v",
            "-F",
            "/dev/null",
            "--",
            "root@127.0.0.1",
            "bash",
            "-c",
            "echo hi; exit 7",
        ]
    )
    assert host == "127.0.0.1"
    assert cmd == "bash -c 'echo hi; exit 7'"

    # Real OpenMPI 5 / PRTE prted launch syntax stays untouched via space join.
    prte_host, prte_cmd = parse_rsh_args(
        [
            "-x",
            "node-01",
            "PRTE_PREFIX=/usr/local/mpi;export PRTE_PREFIX;/usr/local/mpi/bin/prted",
            "--prtemca",
            "ess",
            '"env"',
            "--prtemca",
            "prte_hnp_uri",
            '"prterun-1@0.0;tcp://10.0.0.1:45678"',
        ]
    )
    assert prte_host == "node-01"
    assert '/usr/local/mpi/bin/prted --prtemca ess "env"' in prte_cmd
    assert '"prterun-1@0.0;tcp://10.0.0.1:45678"' in prte_cmd

    # Double-quoted OpenSSH style bash -c is not double-quoted.
    h2, c2 = parse_rsh_args(["[127.0.0.1]", "bash -c 'echo ok'"])
    assert h2 == "127.0.0.1"
    assert c2 == "bash -c 'echo ok'"

    with pytest.raises(ValueError, match="missing target host"):
        parse_rsh_args(["-x", "-o", "BatchMode=yes"])
    with pytest.raises(ValueError, match="missing remote command"):
        parse_rsh_args(["-x", "127.0.0.1"])

    cleaned = clean_subprocess_env(
        {
            "SLURM_JOB_ID": "1001",
            "SLURM_PROCID": "2",
            "PMIX_RANK": "2",
            "PMI_RANK": "2",
            "SRUN_DEBUG": "1",
            "OMPI_COMM_WORLD_RANK": "2",
            "PRTE_MCA_foo": "bar",
            "OMPI_MCA_pml": "ob1",
            "KEEP_VAR": "preserved",
        }
    )
    for stripped in (
        "SLURM_JOB_ID",
        "SLURM_PROCID",
        "PMIX_RANK",
        "PMI_RANK",
        "SRUN_DEBUG",
        "OMPI_COMM_WORLD_RANK",
        "PRTE_MCA_foo",
    ):
        assert stripped not in cleaned
    assert cleaned["OMPI_MCA_pml"] == "ob1"
    assert cleaned["KEEP_VAR"] == "preserved"


def test_py_rsh_loopback_e2e_auth_stdio_env_strip_and_sigterm_pgid_cleanup(tmp_path: Path) -> None:
    """Real loopback TCP E2E: auth rejection, PATH ssh shim stdio/exit/env-strip, disconnect & SIGTERM reap."""
    py_rsh_file = Path(py_rsh_mod.__file__).resolve()
    port = _alloc_free_port()
    token_file, _token = write_token_file(tmp_path / "py_rsh.token")
    bad_token_file, _bad = write_token_file(tmp_path / "wrong.token")
    pid_file = tmp_path / "py_rsh.pid"
    ready_file = tmp_path / "py_rsh.ready"

    server_env = {
        **os.environ,
        "SLURM_JOB_ID": "99999",
        "SLURM_PROCID": "3",
        "PMIX_RANK": "3",
        "PMI_RANK": "3",
        "SRUN_DEBUG": "1",
        "OMPI_COMM_WORLD_RANK": "3",
        "PRTE_MCA_test": "stale",
        "OMPI_MCA_pml": "ob1",
        "KEEP_CONTAINER_VAR": "alive",
    }
    server_proc = subprocess.Popen(
        [
            sys.executable,
            str(py_rsh_file),
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--token-file",
            str(token_file),
            "--pid-file",
            str(pid_file),
            "--ready-file",
            str(ready_file),
        ],
        env=server_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        ready_text = _wait_for_file(ready_file, timeout_s=10.0)
        assert f"port={port}" in ready_text
        assert int(_wait_for_file(pid_file, timeout_s=5.0)) == server_proc.pid

        # 1. Wrong token MUST be strictly rejected with non-zero exit code.
        bad_res = subprocess.run(
            [
                sys.executable,
                str(py_rsh_file),
                "client",
                "--port",
                str(port),
                "--token-file",
                str(bad_token_file),
                "--",
                "127.0.0.1",
                "echo should-not-run",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert bad_res.returncode != 0
        assert "auth failed" in bad_res.stderr
        assert "should-not-run" not in bad_res.stdout

        # 2. Install PATH ssh shim and verify bash -n + executable permission.
        shim_dir = tmp_path / "shim_bin"
        shim_log = tmp_path / "ssh_shim.log"
        shim_path = install_ssh_shim_script(
            shim_dir,
            python_bin=sys.executable,
            py_rsh_path=py_rsh_file,
            port=port,
            token_file=token_file,
            log_file=shim_log,
        )
        assert shim_path == shim_dir / "ssh"
        assert bool(shim_path.stat().st_mode & stat.S_IXUSR)
        assert subprocess.run(["bash", "-n", str(shim_path)], check=False).returncode == 0

        client_env = {
            **os.environ,
            "PATH": f"{shim_dir}:{os.environ.get('PATH', '')}",
        }

        # 3. PRTE-like ssh invocation: stdin/stdout/stderr passthrough, non-zero exit code,
        #    and outer SLURM_*/PMIX_*/PMI_*/SRUN_*/OMPI_COMM_WORLD_*/PRTE_* stripped!
        remote_script = (
            "read -r line; "
            'printf "OUT:%s\\n" "$line"; '
            'printf "ERR:diag\\n" >&2; '
            'printf "ENV:SLURM=%s|PMIX=%s|PMI=%s|SRUN=%s|OMPI_R=%s|PRTE=%s|PML=%s|KEEP=%s\\n" '
            '"${SLURM_JOB_ID:-UNSET}" "${PMIX_RANK:-UNSET}" "${PMI_RANK:-UNSET}" '
            '"${SRUN_DEBUG:-UNSET}" "${OMPI_COMM_WORLD_RANK:-UNSET}" "${PRTE_MCA_test:-UNSET}" '
            '"${OMPI_MCA_pml:-UNSET}" "${KEEP_CONTAINER_VAR:-UNSET}"; '
            "exit 42"
        )
        shim_res = subprocess.run(
            [
                "ssh",
                "-x",
                "-o",
                "StrictHostKeyChecking=no",
                "-q",
                "-T",
                "127.0.0.1",
                "bash",
                "-c",
                remote_script,
            ],
            input="hello-stdin-payload\n",
            env=client_env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert shim_res.returncode == 42, f"stderr={shim_res.stderr}"
        assert "OUT:hello-stdin-payload" in shim_res.stdout
        assert "ERR:diag" in shim_res.stderr
        assert (
            "ENV:SLURM=UNSET|PMIX=UNSET|PMI=UNSET|SRUN=UNSET|OMPI_R=UNSET|PRTE=UNSET|PML=ob1|KEEP=alive"
            in shim_res.stdout
        )
        assert shim_log.is_file() and "host=127.0.0.1" in shim_log.read_text(encoding="utf-8")

        # 4. Abrupt client disconnect reaps remote child process group cleanly via os.killpg.
        disc_pid_file = tmp_path / "disconnect_child.pid"
        disc_client = subprocess.Popen(
            [
                "ssh",
                "-n",
                "-x",
                "127.0.0.1",
                "bash",
                "-c",
                f"sleep 60 & echo $! > {shlex.quote(str(disc_pid_file))}; wait",
            ],
            env=client_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        disc_child_pid = int(_wait_for_file(disc_pid_file, timeout_s=10.0))
        assert _pid_alive(disc_child_pid)
        disc_client.kill()
        disc_client.wait(timeout=5)
        assert _wait_pid_dead(disc_child_pid, timeout_s=8.0), (
            f"remote child pid {disc_child_pid} survived client disconnect"
        )

        # 5. Server SIGTERM cleanly reaps active remote child process group and removes pid_file.
        term_pid_file = tmp_path / "sigterm_child.pid"
        term_client = subprocess.Popen(
            [
                "ssh",
                "-n",
                "-x",
                "127.0.0.1",
                "bash",
                "-c",
                f"sleep 60 & echo $! > {shlex.quote(str(term_pid_file))}; wait",
            ],
            env=client_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        term_child_pid = int(_wait_for_file(term_pid_file, timeout_s=10.0))
        assert _pid_alive(term_child_pid)

        server_proc.send_signal(signal.SIGTERM)
        rc_srv = server_proc.wait(timeout=10)
        assert rc_srv == 0
        assert _wait_pid_dead(term_child_pid, timeout_s=8.0), (
            f"remote child pid {term_child_pid} survived server SIGTERM"
        )
        assert not pid_file.exists()
        term_client.wait(timeout=5)
    finally:
        if server_proc.poll() is None:
            server_proc.kill()
            server_proc.wait(timeout=5)


def test_common_runtime_venv_path_triton_local_autotuner_seed_and_strip_env(
    tmp_path: Path,
) -> None:
    """Behaviorally verify venv PATH, node-local Triton cache, rank>=4 AutoTuner warm seed, and env strip."""
    # 1. render_venv_path_lines: venv prepended idempotently; /usr/bin never steals precedence.
    assert render_venv_path_lines("python3") == []
    venv_lines = render_venv_path_lines("/opt/my-venv/bin/python")
    sys_lines = render_venv_path_lines("/usr/bin/python3")
    dyn_lines = render_venv_path_lines("$PYTHON_BIN")

    path_check_script = "\n".join(
        [
            "set -euo pipefail",
            'PATH="/usr/local/bin:/usr/bin:/bin"',
            *venv_lines,
            'echo "AFTER_VENV=$PATH"',
            *venv_lines,
            'echo "AFTER_VENV_2=$PATH"',
            *sys_lines,
            'echo "AFTER_SYS=$PATH"',
            'PYTHON_BIN="/opt/dyn-venv/bin/python"',
            *dyn_lines,
            'echo "AFTER_DYN=$PATH"',
        ]
    )
    r_path = subprocess.run(
        ["bash", "-c", path_check_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_path.returncode == 0, r_path.stderr
    kv = dict(line.split("=", 1) for line in r_path.stdout.strip().splitlines())
    assert kv["AFTER_VENV"] == "/opt/my-venv/bin:/usr/local/bin:/usr/bin:/bin"
    assert kv["AFTER_VENV_2"] == kv["AFTER_VENV"]
    assert kv["AFTER_SYS"] == kv["AFTER_VENV"]
    assert kv["AFTER_DYN"].startswith("/opt/dyn-venv/bin:/opt/my-venv/bin:")

    # 2. render_triton_local_cache_lines: overrides shared NFS TRITON_CACHE_DIR to node-local TMPDIR.
    local_tmp = tmp_path / "node_tmp"
    local_tmp.mkdir()
    triton_script = "\n".join(
        [
            "set -euo pipefail",
            *render_triton_local_cache_lines("agg/ctx"),
            'test -d "$TRITON_CACHE_DIR"',
            'echo "TRITON=$TRITON_CACHE_DIR"',
            'echo "LOCAL=$_PERFOPT_TRITON_LOCAL_DIR"',
        ]
    )
    r_triton = subprocess.run(
        ["bash", "-c", triton_script],
        env={
            **os.environ,
            "TMPDIR": str(local_tmp),
            "SLURM_JOB_ID": "777",
            "SLURM_PROCID": "2",
            "TRITON_CACHE_DIR": "/shared/nfs/triton_should_not_be_used",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_triton.returncode == 0, r_triton.stderr
    t_kv = dict(line.split("=", 1) for line in r_triton.stdout.strip().splitlines())
    expected_triton = str(local_tmp / "perfopt-triton-777-agg-ctx-rank-2")
    assert t_kv["TRITON"] == expected_triton
    assert t_kv["LOCAL"] == expected_triton
    assert Path(expected_triton).is_dir()

    # 3. render_unified_autotuner_cache_lines: rank>=4 copies rank-(rank%4).json else cache.json;
    #    never clobbers an existing rank file.
    at_dir = tmp_path / "autotuner"
    at_dir.mkdir()
    (at_dir / "rank-0.json").write_text('{"seed": "r0"}\n', encoding="utf-8")
    (at_dir / "rank-1.json").write_text('{"seed": "r1"}\n', encoding="utf-8")
    (at_dir / "cache.json").write_text('{"seed": "generic"}\n', encoding="utf-8")

    at_script = "\n".join(
        [
            "set -euo pipefail",
            *render_unified_autotuner_cache_lines(),
            'echo "AT_PATH=$TLLM_AUTOTUNER_CACHE_PATH"',
        ]
    )

    def _run_at_rank(rank: int) -> Path:
        env = {
            **os.environ,
            "TLLM_AUTOTUNER_CACHE_DIR": str(at_dir),
            "SLURM_PROCID": str(rank),
        }
        env.pop("TLLM_AUTOTUNER_CACHE_PATH", None)
        res = subprocess.run(
            ["bash", "-c", at_script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        out_path = Path(res.stdout.strip().split("=", 1)[1])
        return out_path

    # Rank 4 -> warm-seeded from rank-0.json (4 % 4 == 0).
    p4 = _run_at_rank(4)
    assert p4 == at_dir / "rank-4.json"
    assert json.loads(p4.read_text(encoding="utf-8")) == {"seed": "r0"}

    # Rank 5 -> warm-seeded from rank-1.json (5 % 4 == 1).
    p5 = _run_at_rank(5)
    assert p5 == at_dir / "rank-5.json"
    assert json.loads(p5.read_text(encoding="utf-8")) == {"seed": "r1"}

    # Rank 6 -> rank-2.json missing, falls back to cache.json.
    p6 = _run_at_rank(6)
    assert p6 == at_dir / "rank-6.json"
    assert json.loads(p6.read_text(encoding="utf-8")) == {"seed": "generic"}

    # Existing rank-4.json is preserved untouched on subsequent launches.
    p4.write_text('{"seed": "tuned-r4"}\n', encoding="utf-8")
    assert _run_at_rank(4) == p4
    assert json.loads(p4.read_text(encoding="utf-8")) == {"seed": "tuned-r4"}

    # 4. render_strip_outer_scheduler_env_lines strips SLURM_*/PMIX_*/PMI_*/SRUN_*/OMPI_COMM_WORLD_*/PRTE_*.
    strip_script = "\n".join(
        [
            "set -euo pipefail",
            *render_strip_outer_scheduler_env_lines(),
            'echo "${SLURM_JOB_ID:-UNSET}|${PMIX_RANK:-UNSET}|${PMI_SIZE:-UNSET}|'
            "${SRUN_DEBUG:-UNSET}|${OMPI_COMM_WORLD_RANK:-UNSET}|${PRTE_MCA_x:-UNSET}|"
            '${OMPI_MCA_pml:-UNSET}|${KEEP_ME:-UNSET}"',
            # Second pass with no matching vars must still pass set -euo pipefail.
            *render_strip_outer_scheduler_env_lines(),
            'echo "SECOND_OK"',
        ]
    )
    r_strip = subprocess.run(
        ["bash", "-c", strip_script],
        env={
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "SLURM_JOB_ID": "123",
            "PMIX_RANK": "0",
            "PMI_SIZE": "8",
            "SRUN_DEBUG": "1",
            "OMPI_COMM_WORLD_RANK": "4",
            "PRTE_MCA_x": "1",
            "OMPI_MCA_pml": "ob1",
            "KEEP_ME": "yes",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_strip.returncode == 0, r_strip.stderr
    lines = r_strip.stdout.strip().splitlines()
    assert lines[0] == "UNSET|UNSET|UNSET|UNSET|UNSET|UNSET|ob1|yes"
    assert lines[1] == "SECOND_OK"


def test_common_runtime_py_rsh_gang_bootstrap_loopback_e2e(tmp_path: Path) -> None:
    """render_py_rsh_gang_bootstrap_lines starts server, installs PATH ssh shim, and cleans up."""
    py_rsh_file = Path(py_rsh_mod.__file__).resolve()
    port = _alloc_free_port()
    token_file, _tok = write_token_file(tmp_path / "gang.token")
    shim_dir = tmp_path / "gang_shim"

    bootstrap_lines = render_py_rsh_gang_bootstrap_lines(
        py_rsh_path=str(py_rsh_file),
        python_bin=sys.executable,
        port=port,
        token_file=str(token_file),
        shim_dir=str(shim_dir),
    )
    script = tmp_path / "gang_bootstrap.sh"
    script.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                *bootstrap_lines,
                "trap cleanup_py_rsh EXIT",
                'echo "WHICH_SSH=$(command -v ssh)"',
                'echo "SRV_PID=$_PERFOPT_PY_RSH_PID"',
                'ssh -x -o StrictHostKeyChecking=no 127.0.0.1 "echo GANG_RSH_OK"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    assert subprocess.run(["bash", "-n", str(script)], check=False).returncode == 0

    res = subprocess.run(
        ["bash", str(script)],
        env={**os.environ, "TMPDIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert f"WHICH_SSH={shim_dir / 'ssh'}" in res.stdout
    assert "GANG_RSH_OK" in res.stdout
    srv_pid_line = next(ln for ln in res.stdout.splitlines() if ln.startswith("SRV_PID="))
    srv_pid = int(srv_pid_line.split("=", 1)[1])
    assert _wait_pid_dead(srv_pid, timeout_s=5.0), "cleanup_py_rsh did not stop server"


def test_common_runtime_merge_overlay_and_derive_parallel_sizes(tmp_path: Path) -> None:
    """Verify merge_serving_config_and_overlay invariant/env guards and derive_parallel_sizes_from_config."""
    base_yaml = yaml.safe_dump(
        {
            "name": "seed_dep8",
            "role": "gen",
            "max_seq_len": 1048576,
            "tensor_parallel_size": 8,
            "kv_cache_config": {"dtype": "fp8_ds_mla", "free_gpu_memory_fraction": 0.85},
        }
    )
    overlay_file = tmp_path / "candidate_overlay.yaml"
    overlay_file.write_text(
        yaml.safe_dump(
            {
                "serving_config_patch": {
                    "kv_cache_config": {"free_gpu_memory_fraction": 0.92},
                    "moe_tensor_parallel_size": 1,
                },
                "env": {"TRTLLM_ENABLE_PDL": "1"},
                "pre_launch_hooks": ["ulimit -n 65536"],
            }
        ),
        encoding="utf-8",
    )
    invariants = {"max_seq_len": 1048576, "kv_cache_dtype": "fp8_ds_mla"}

    merged_cfg, validated_env, hooks = merge_serving_config_and_overlay(
        base_yaml,
        overlay_file,
        locked_invariants=invariants,
    )
    assert "name" not in merged_cfg
    assert "role" not in merged_cfg
    assert merged_cfg["max_seq_len"] == 1048576
    assert merged_cfg["kv_cache_config"]["dtype"] == "fp8_ds_mla"
    assert merged_cfg["kv_cache_config"]["free_gpu_memory_fraction"] == 0.92
    assert validated_env == {"TRTLLM_ENABLE_PDL": "1"}
    assert hooks == ["ulimit -n 65536"]

    # Locked invariant mutation rejected (direct, aliased nested key, subtree nullification).
    for bad_overlay in (
        {"serving_config_patch": {"max_seq_len": 4096}},
        {"serving_config_patch": {"kv_cache_config": {"dtype": "auto"}}},
        {"serving_config_patch": {"kv_cache_config": None}},
        {"env": {"LD_PRELOAD": "/tmp/evil.so"}},
        {"env": {"SLURM_JOB_ID": "123"}},
        {"env": {"123_BAD_KEY": "1"}},
        {"pre_launch_hooks": ["rm -rf /tmp/x"]},
        {"unknown_section": {}},
    ):
        with pytest.raises(OverlayValidationError):
            merge_serving_config_and_overlay(base_yaml, bad_overlay, locked_invariants=invariants)

    # Base config violating locked invariants rejected even when overlay is None.
    with pytest.raises(OverlayValidationError):
        merge_serving_config_and_overlay(
            {"max_seq_len": 4096},
            None,
            locked_invariants={"max_seq_len": 1048576},
        )

    # derive_parallel_sizes_from_config: never forces ep_size=1 when unspecified.
    assert derive_parallel_sizes_from_config(merged_cfg) == (8, 8, 1)
    assert format_serve_parallel_flags(8, 8, 1) == "--tp_size 8 --ep_size 8 --pp_size 1"

    assert derive_parallel_sizes_from_config(
        {"tensor_parallel_size": 8, "enable_attention_dp": True}
    ) == (8, None, 1)
    assert format_serve_parallel_flags(8, None, 1) == "--tp_size 8 --pp_size 1"

    assert derive_parallel_sizes_from_config(
        {"tensor_parallel_size": 8, "moe_expert_parallel_size": 4, "pipeline_parallel_size": 2}
    ) == (8, 4, 2)
    assert derive_parallel_sizes_from_config({}, default_tp=4, default_pp=2) == (4, None, 2)
    assert derive_parallel_sizes_from_config(
        {"tensor_parallel_size": 6, "moe_tensor_parallel_size": 4}
    ) == (6, None, 1)
