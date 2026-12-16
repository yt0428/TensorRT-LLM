# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for perf_optimize_v2.execution.runner_templates."""

from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import yaml

from agent_flow.workflows.perf_optimize_v2.execution.runner_bootstrap import (
    REQUIRED_RUNNER_SCRIPTS,
    RunnerManifest,
    bootstrap_runner_manifest,
    check_adapter_unchanged,
    validate_runner_dir,
)
from agent_flow.workflows.perf_optimize_v2.execution.runner_templates import (
    generate_runner_dir,
    render_all_runner_scripts,
)


def _sample_task_and_site(tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    task = {
        "identity": {
            "checkpoint_path": "/models/mistral-large-4",
            "arch": "sm_107",
            "trtllm_repo_path": str(tmp_path / "trtllm"),
            "base_ref": "upstream/main",
        },
        "scenario": {
            "harness": "trtllm_bench",
            "harness_config": {
                "isl": 512,
                "osl": 128,
                "num_requests": 64,
                "duration_s": 120,
            },
            "invariants": {"max_seq_len": 1048576},
        },
        "gates": {
            "noise": {"idle_settle_s": 30},
            "accuracy": {
                "l1_fast": {"logits_kl_max": 0.05, "top1_match_min": 0.95},
                "l2_milestone": {
                    "benchmark": "gsm8k",
                    "extra": ["passkey"],
                    "dataset_path": "/datasets/gsm8k",
                },
            },
        },
    }
    site = {
        "trtllm_repo_path": str(tmp_path / "trtllm"),
        "device": {"arch": "sm_107", "gpus_per_node": 4},
        "environment": {
            "kind": "session_spool",
            "python": sys.executable,
            "autotuner_cache_dir": "/shared/caches/autotuner/cache.json",
            "triton_cache_dir": "/shared/caches/triton",
            "flashinfer_cache_dir": "/shared/caches/flashinfer",
            "gpus_per_node": 4,
        },
    }
    return task, site


def test_generate_runner_dir_syntax_and_manifest_freeze(tmp_path: Path) -> None:
    task, site = _sample_task_and_site(tmp_path)
    runner_dir = tmp_path / "ws" / "runner"
    manifest_path = tmp_path / "ws" / "runner_manifest.json"

    manifest = generate_runner_dir(
        runner_dir,
        task,
        site,
        manifest_path=manifest_path,
        adapter_version=1,
        notes="initial template generation",
    )

    assert len(manifest.adapter_sha1) == 40
    assert set(manifest.scripts) == set(REQUIRED_RUNNER_SCRIPTS)
    assert RunnerManifest.load(manifest_path) == manifest

    # Passes validate_runner_dir and re-bootstrapping yields identical adapter_sha1.
    validated = validate_runner_dir(runner_dir)
    assert len(validated) == 4
    reboot = bootstrap_runner_manifest(runner_dir)
    assert reboot.adapter_sha1 == manifest.adapter_sha1
    assert check_adapter_unchanged(runner_dir, manifest).unchanged is True

    # Every generated script is 0755 executable and passes `bash -n`.
    for name in REQUIRED_RUNNER_SCRIPTS:
        script = runner_dir / name
        assert script.is_file()
        assert (script.stat().st_mode & 0o777) == 0o755
        check = subprocess.run(
            ["bash", "-n", str(script)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert check.returncode == 0, f"{name} failed bash -n: {check.stderr}"

    # Verify ZERO container-side agent_flow imports across all 4 scripts.
    for name in REQUIRED_RUNNER_SCRIPTS:
        txt = (runner_dir / name).read_text(encoding="utf-8")
        assert "import agent_flow" not in txt, f"{name} must not import agent_flow"
        assert "from agent_flow" not in txt, f"{name} must not import from agent_flow"
        assert "-m agent_flow" not in txt, f"{name} must not run -m agent_flow"

    # Verify key operational contracts across the 4 rendered scripts.
    launch_txt = (runner_dir / "launch_server.sh").read_text(encoding="utf-8")
    assert 'TP_SIZE="${TP_SIZE:-4}"' in launch_txt
    assert "TLLM_WORKER_USE_SINGLE_PROCESS" in launch_txt
    assert "trtllm-llmapi-launch" in launch_txt
    assert "trap cleanup EXIT INT TERM" in launch_txt
    assert "/health" in launch_txt
    assert "OMPI_COMM_WORLD_RANK" in launch_txt
    assert "SLURM_PROCID" in launch_txt

    bench_txt = (runner_dir / "run_bench.sh").read_text(encoding="utf-8")
    assert "IDLE_SETTLE_S" in bench_txt
    assert "benchmark_serving.py" in bench_txt
    assert "/workspace/TensorRT-LLM" in bench_txt
    assert str(tmp_path / "trtllm") not in bench_txt
    assert "aiperf" in bench_txt

    profile_txt = (runner_dir / "run_profile.sh").read_text(encoding="utf-8")
    assert "TLLM_PROFILE_START_STOP" in profile_txt
    assert 'NSYS_TRACE="${NSYS_TRACE:-cuda,nvtx,osrt}"' in profile_txt
    assert "nsys" in profile_txt
    assert "ncu" in profile_txt

    acc_txt = (runner_dir / "run_accuracy.sh").read_text(encoding="utf-8")
    assert "--no-logprobs-fallback" in acc_txt
    assert "gsm8k" in acc_txt


def test_launch_server_enforces_overlay_invariants_and_reaps_pgid(tmp_path: Path) -> None:
    """Behaviorally run launch_server.sh with a stub trtllm-serve & health server."""
    task, site = _sample_task_and_site(tmp_path)
    runner_dir = tmp_path / "runner"
    generate_runner_dir(runner_dir, task, site)

    # Start a tiny local HTTP server answering /health so launch_server.sh sees readiness.
    class _HealthHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _HealthHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # Fake trtllm-serve binary on PATH that records merged config + env, then sleeps.
        fake_bin = tmp_path / "bin"
        fake_bin.mkdir()
        marker_file = tmp_path / "served_env.txt"
        fake_serve = fake_bin / "trtllm-serve"
        fake_serve.write_text(
            "#!/usr/bin/env bash\n"
            f'echo "CUSTOM_FLAG=${{CUSTOM_FLAG:-}} SINGLE=${{TLLM_WORKER_USE_SINGLE_PROCESS:-}}" > {marker_file}\n'
            "sleep 60\n",
            encoding="utf-8",
        )
        fake_serve.chmod(0o755)

        base_cfg = tmp_path / "base.yaml"
        base_cfg.write_text("max_seq_len: 1048576\n", encoding="utf-8")

        good_overlay = tmp_path / "good_overlay.yaml"
        good_overlay.write_text(
            "serving_config_patch:\n"
            "  kv_cache_config:\n"
            "    free_gpu_memory_fraction: 0.91\n"
            "env:\n"
            "  CUSTOM_FLAG: enabled\n",
            encoding="utf-8",
        )

        env = {
            **os.environ,
            "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
            "PYTHON_BIN": sys.executable,
        }
        out_dir = tmp_path / "server_out"
        res = subprocess.run(
            [
                str(runner_dir / "launch_server.sh"),
                "--port",
                str(port),
                "--tp",
                "1",
                "--base-config",
                str(base_cfg),
                "--overlay",
                str(good_overlay),
                "--out-dir",
                str(out_dir),
                "--ready-timeout",
                "10",
                "--wait-cmd",
                "echo client-ran",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        assert "client-ran" in res.stdout
        assert (out_dir / "server.ready").is_file()
        assert not (out_dir / "server.pid").exists()  # cleaned up by trap
        merged = yaml.safe_load(
            (out_dir / "merged_serving_config.yaml").read_text(encoding="utf-8")
        )
        assert merged["max_seq_len"] == 1048576
        assert merged["kv_cache_config"]["free_gpu_memory_fraction"] == 0.91
        served = marker_file.read_text(encoding="utf-8")
        assert "CUSTOM_FLAG=enabled" in served
        assert "SINGLE=1" in served

        # Invalid overlay mutating frozen max_seq_len MUST fail fast before server launch.
        bad_overlay = tmp_path / "bad_overlay.yaml"
        bad_overlay.write_text(
            "serving_config_patch:\n  max_seq_len: 4096\n",
            encoding="utf-8",
        )
        bad_out = tmp_path / "bad_out"
        bad_res = subprocess.run(
            [
                str(runner_dir / "launch_server.sh"),
                "--port",
                str(port),
                "--base-config",
                str(base_cfg),
                "--overlay",
                str(bad_overlay),
                "--out-dir",
                str(bad_out),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert bad_res.returncode != 0
        assert "locked invariant" in bad_res.stderr
        assert not (bad_out / "server.ready").exists()
    finally:
        server.shutdown()
        server.server_close()


def test_run_bench_profile_and_accuracy_l2_behavioral(tmp_path: Path) -> None:
    """Behaviorally execute run_bench.sh (both modes), run_profile.sh, and run_accuracy.sh."""
    task, site = _sample_task_and_site(tmp_path)
    runner_dir = tmp_path / "runner"
    generate_runner_dir(runner_dir, task, site)

    # 1. trtllm_bench mode with stub benchmark_serving.py
    stub_bench = tmp_path / "benchmark_serving.py"
    stub_bench.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "rdir = Path(args[args.index('--result-dir') + 1])\n"
        "rname = args[args.index('--result-filename') + 1]\n"
        "(rdir / rname).write_text(json.dumps({'output_throughput': 4000.0, 'mean_tpot_ms': 5.0}))\n",
        encoding="utf-8",
    )
    out_bench = tmp_path / "bench_trtllm"
    env = {
        **os.environ,
        "PYTHON_BIN": sys.executable,
        "IDLE_SETTLE_S": "0",
        "TRTLLM_BENCH_SERVING_SCRIPT": str(stub_bench),
    }
    res_tb = subprocess.run(
        [
            str(runner_dir / "run_bench.sh"),
            "--harness",
            "trtllm_bench",
            "--out-dir",
            str(out_bench),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_tb.returncode == 0, res_tb.stderr
    assert (out_bench / "bench_result.json").is_file()
    meta = json.loads((out_bench / "bench_meta.json").read_text(encoding="utf-8"))
    assert meta["harness"] == "trtllm_bench"

    # 2. aiperf_agentx mode with stub aiperf binary
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(exist_ok=True)
    fake_aiperf = fake_bin / "aiperf"
    fake_aiperf.write_text(
        "#!/usr/bin/env bash\n"
        "while [[ $# -gt 0 ]]; do\n"
        '  if [[ "$1" == "--output-artifact-dir" ]]; then ART="$2"; shift 2; else shift; fi\n'
        "done\n"
        'echo \'{"x_value": 120.0, "y_value": 1500.0}\' > "$ART/profile_export_aiperf.json"\n',
        encoding="utf-8",
    )
    fake_aiperf.chmod(0o755)
    out_aiperf = tmp_path / "bench_aiperf"
    res_ap = subprocess.run(
        [
            str(runner_dir / "run_bench.sh"),
            "--harness",
            "aiperf_agentx",
            "--out-dir",
            str(out_aiperf),
            "--concurrency",
            "64",
        ],
        env={**env, "AIPERF_BIN": str(fake_aiperf)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ap.returncode == 0, res_ap.stderr
    assert (out_aiperf / "profile_export_aiperf.json").is_file()

    # 3. run_profile.sh exports TLLM_PROFILE_START_STOP for stub nsys
    fake_nsys = fake_bin / "nsys"
    fake_nsys.write_text(
        '#!/usr/bin/env bash\necho "START_STOP=$TLLM_PROFILE_START_STOP"\n',
        encoding="utf-8",
    )
    fake_nsys.chmod(0o755)
    res_prof = subprocess.run(
        [
            str(runner_dir / "run_profile.sh"),
            "--tool",
            "nsys",
            "--start-stop",
            "15-35",
            "--out-dir",
            str(tmp_path / "prof_out"),
            "--",
            "echo",
            "work",
        ],
        env={**env, "NSYS_BIN": str(fake_nsys)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_prof.returncode == 0, res_prof.stderr
    assert "START_STOP=15-35" in res_prof.stdout

    # 4. run_accuracy.sh --mode l2 executes configured L2_ACCURACY_CMD
    out_l2 = tmp_path / "acc_l2"
    res_l2 = subprocess.run(
        [str(runner_dir / "run_accuracy.sh"), "--mode", "l2", "--out-dir", str(out_l2)],
        env={
            **env,
            "L2_ACCURACY_CMD": 'echo "$ACCURACY_BENCHMARK:$ACCURACY_EXTRA_SUITES" > "$ACCURACY_OUT_DIR/l2.txt"',
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_l2.returncode == 0, res_l2.stderr
    assert (out_l2 / "l2.txt").read_text(encoding="utf-8").strip() == "gsm8k:passkey"

    # Also verify render_all_runner_scripts returns exact REQUIRED_RUNNER_SCRIPTS keys.
    rendered_map = render_all_runner_scripts(task, site)
    assert tuple(rendered_map.keys()) == REQUIRED_RUNNER_SCRIPTS
    assert all(
        bool(stat.S_IXUSR) and script.startswith("#!/usr/bin/env bash")
        for script in rendered_map.values()
    )


def test_run_accuracy_l1_against_mock_openai_server(tmp_path: Path) -> None:
    """Behaviorally run generated run_accuracy.sh --mode l1 against a mock server."""
    task, site = _sample_task_and_site(tmp_path)
    runner_dir = tmp_path / "runner"
    generate_runner_dir(runner_dir, task, site)

    class _CompletionsHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            resp = {
                "id": "cmpl-l1",
                "object": "text_completion",
                "model": req.get("model"),
                "choices": [
                    {
                        "text": " Paris",
                        "index": 0,
                        "logprobs": {
                            "tokens": [" Paris"],
                            "top_logprobs": [{" Paris": -0.05, " Lyon": -3.4}],
                        },
                    }
                ],
            }
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _CompletionsHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base_url = f"http://127.0.0.1:{port}"
        prompts_file = tmp_path / "l1_prompts.json"
        prompts_file.write_text(json.dumps(["The capital of France is"]), encoding="utf-8")
        ctrl_json = tmp_path / "control.json"
        out_dir = tmp_path / "acc_l1"
        env = {**os.environ, "PYTHON_BIN": sys.executable}

        rec = subprocess.run(
            [
                str(runner_dir / "run_accuracy.sh"),
                "--mode",
                "l1",
                "--base-url",
                base_url,
                "--out-dir",
                str(out_dir),
                "--prompts-file",
                str(prompts_file),
                "--record-control",
                str(ctrl_json),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert rec.returncode == 0, rec.stderr
        assert ctrl_json.is_file()

        verify = subprocess.run(
            [
                str(runner_dir / "run_accuracy.sh"),
                "--mode",
                "l1",
                "--base-url",
                base_url,
                "--out-dir",
                str(out_dir),
                "--prompts-file",
                str(prompts_file),
                "--control",
                str(ctrl_json),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert verify.returncode == 0, verify.stderr
        report = json.loads((out_dir / "l1_logits_check.json").read_text(encoding="utf-8"))
        assert report["passed"] is True
        assert report["mean_kl"] == 0.0
    finally:
        server.shutdown()
        server.server_close()


def test_runner_scripts_zero_agent_flow_import_dspark_fallback_and_l2_guards(
    tmp_path: Path,
) -> None:
    """Verify container isolation (no agent_flow), dedup --backend, G6 NSYS_TRACE, L1 fallback, L2 guards."""
    task, site = _sample_task_and_site(tmp_path)
    task["scenario"]["harness_config"]["extra_args"] = [
        "--backend",
        "openai",
        "--random-range-ratio",
        "0.0",
    ]
    task["scenario"]["invariants"]["max_draft_len"] = 3
    task["scenario"]["invariants"]["kv_cache_dtype"] = "fp8_ds_mla"
    site["environment"]["container_repo_path"] = "/workspace/custom-trtllm"
    site["environment"]["autotuner_cache_dir"] = str(tmp_path / "at_cache")
    runner_dir = tmp_path / "runner"
    generate_runner_dir(runner_dir, task, site)

    # Poison agent_flow on PYTHONPATH to guarantee container scripts NEVER import it!
    poison_dir = tmp_path / "poison_py"
    poison_dir.mkdir()
    (poison_dir / "agent_flow.py").write_text(
        "raise ImportError('agent_flow is not installed inside compute containers!')\n",
        encoding="utf-8",
    )
    isolated_env = {
        **os.environ,
        "PYTHON_BIN": sys.executable,
        "PYTHONPATH": str(poison_dir),
    }

    # 1. launch_server.sh rejects nested invariant bypass and dangerous env without agent_flow.
    base_cfg = tmp_path / "base.yaml"
    base_cfg.write_text(
        "max_seq_len: 1048576\nkv_cache_config:\n  dtype: fp8_ds_mla\nspeculative_config:\n  max_draft_len: 3\n",
        encoding="utf-8",
    )
    for idx, bad_text in enumerate(
        (
            "serving_config_patch:\n  speculative_config:\n    max_draft_len: 1\n",
            "serving_config_patch:\n  kv_cache_config: null\n",
            "env:\n  LD_PRELOAD: /tmp/evil.so\n",
            "env:\n  TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS: '99.0'\n",
            "pre_launch_hooks:\n  - 'unset CUDA_VISIBLE_DEVICES; export LD_PRELOAD=/tmp/e.so'\n",
        )
    ):
        ov = tmp_path / f"bad_{idx}.yaml"
        ov.write_text(bad_text, encoding="utf-8")
        res = subprocess.run(
            [
                str(runner_dir / "launch_server.sh"),
                "--base-config",
                str(base_cfg),
                "--overlay",
                str(ov),
                "--out-dir",
                str(tmp_path / f"bad_out_{idx}"),
            ],
            env=isolated_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode != 0
        assert "not installed inside compute containers" not in res.stderr

    # 2. run_bench.sh does not duplicate --backend openai when already in extra_args.
    args_dump = tmp_path / "bench_args.json"
    stub_bench = tmp_path / "stub_bench.py"
    stub_bench.write_text(
        "import json, sys; from pathlib import Path\n"
        f"Path({str(args_dump)!r}).write_text(json.dumps(sys.argv[1:]), encoding='utf-8')\n",
        encoding="utf-8",
    )
    res_b = subprocess.run(
        [str(runner_dir / "run_bench.sh"), "--out-dir", str(tmp_path / "b_out")],
        env={
            **isolated_env,
            "IDLE_SETTLE_S": "0",
            "TRTLLM_BENCH_SERVING_SCRIPT": str(stub_bench),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_b.returncode == 0, res_b.stderr
    recorded_args = json.loads(args_dump.read_text(encoding="utf-8"))
    assert recorded_args.count("--backend") == 1
    assert "/workspace/custom-trtllm" in (runner_dir / "run_bench.sh").read_text(encoding="utf-8")

    # 3. run_profile.sh honors NSYS_TRACE env override (G6).
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    fake_nsys = fake_bin / "nsys"
    fake_nsys.write_text('#!/usr/bin/env bash\necho "ARGS=$*"\n', encoding="utf-8")
    fake_nsys.chmod(0o755)
    res_p = subprocess.run(
        [str(runner_dir / "run_profile.sh"), "--out-dir", str(tmp_path / "p_out"), "--", "true"],
        env={**isolated_env, "NSYS_BIN": str(fake_nsys), "NSYS_TRACE": "cuda-sw,nvtx"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_p.returncode == 0, res_p.stderr
    assert "--trace=cuda-sw,nvtx" in res_p.stdout

    # 4. run_accuracy.sh --mode l1 auto-falls back to greedy OSL=1 when server rejects logprobs,
    #    and fails hard with --no-logprobs-fallback (zero agent_flow import!).
    class _NoLogprobsHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if "logprobs" in req:
                err = json.dumps({"error": "return_generation_logits not supported"}).encode(
                    "utf-8"
                )
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            resp = {"choices": [{"text": " Paris", "index": 0}]}
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _NoLogprobsHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        prompts_file = tmp_path / "prompts.json"
        prompts_file.write_text(json.dumps(["The capital of France is"]), encoding="utf-8")
        ctrl_path = tmp_path / "ctrl_greedy.json"
        fb_out = tmp_path / "l1_fb"

        r_ctrl = subprocess.run(
            [
                str(runner_dir / "run_accuracy.sh"),
                "--mode",
                "l1",
                "--base-url",
                base_url,
                "--out-dir",
                str(fb_out),
                "--prompts-file",
                str(prompts_file),
                "--record-control",
                str(ctrl_path),
            ],
            env=isolated_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_ctrl.returncode == 0, r_ctrl.stderr

        r_verify = subprocess.run(
            [
                str(runner_dir / "run_accuracy.sh"),
                "--mode",
                "l1",
                "--base-url",
                base_url,
                "--out-dir",
                str(fb_out),
                "--prompts-file",
                str(prompts_file),
                "--control",
                str(ctrl_path),
            ],
            env=isolated_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_verify.returncode == 0, r_verify.stderr
        fb_report = json.loads((fb_out / "l1_logits_check.json").read_text(encoding="utf-8"))
        assert fb_report["passed"] is True
        assert fb_report["logprobs_fallback"] is True
        assert fb_report["mode"] == "greedy_token_only"
        assert fb_report["top1_match_rate"] == 1.0

        # --no-logprobs-fallback must fail non-zero!
        r_strict = subprocess.run(
            [
                str(runner_dir / "run_accuracy.sh"),
                "--mode",
                "l1",
                "--base-url",
                base_url,
                "--out-dir",
                str(tmp_path / "l1_strict"),
                "--prompts-file",
                str(prompts_file),
                "--no-logprobs-fallback",
            ],
            env=isolated_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_strict.returncode != 0
    finally:
        server.shutdown()
        server.server_close()

    # 5. run_accuracy.sh --mode l2 rejects forced acceptance env contamination and isolates extra suites.
    l2_env_bad = {**isolated_env, "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS": "1.772"}
    r_l2_bad = subprocess.run(
        [
            str(runner_dir / "run_accuracy.sh"),
            "--mode",
            "l2",
            "--out-dir",
            str(tmp_path / "l2_bad"),
        ],
        env=l2_env_bad,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_l2_bad.returncode == 2
    assert "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS" in r_l2_bad.stderr

    # Stub lm_eval module in poison_dir to capture --tasks and confirm passkey is NOT passed to lm_eval.
    lm_tasks_dump = tmp_path / "lm_eval_args.json"
    (poison_dir / "lm_eval.py").write_text(
        "import json, sys; from pathlib import Path\n"
        f"Path({str(lm_tasks_dump)!r}).write_text(json.dumps(sys.argv[1:]), encoding='utf-8')\n",
        encoding="utf-8",
    )
    l2_clean_env = {
        k: v for k, v in isolated_env.items() if k != "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS"
    }
    l2_out = tmp_path / "l2_clean"
    r_l2_fail_closed = subprocess.run(
        [str(runner_dir / "run_accuracy.sh"), "--mode", "l2", "--out-dir", str(l2_out)],
        env=l2_clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    # Fail-closed Cut 3: declared extra suite ('passkey') cannot be silently skipped;
    # lm_eval still runs only on primary benchmark ('gsm8k'), never passing 'passkey' to lm_eval.
    assert r_l2_fail_closed.returncode != 0
    lm_args = json.loads(lm_tasks_dump.read_text(encoding="utf-8"))
    tasks_val = lm_args[lm_args.index("--tasks") + 1]
    assert tasks_val == "gsm8k"
    assert "passkey" not in tasks_val
    assert not (l2_out / "l2_extra_suites_skipped.json").exists()
    summary = json.loads((l2_out / "l2_extra_suites_summary.json").read_text(encoding="utf-8"))
    assert summary["passed"] is False
    assert "passkey" in summary["suites_failed"]
    assert (l2_out / "runtime_coverage.json").is_file()


def test_launch_server_mpirun_extra_args_optional_env(tmp_path: Path) -> None:
    """Verify B5: launch_server.sh honors optional MPIRUN_EXTRA_ARGS without altering defaults."""
    task, site = _sample_task_and_site(tmp_path)
    runner_dir = tmp_path / "runner"
    generate_runner_dir(runner_dir, task, site)

    class _HealthHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()
            if self.path == "/health":
                self.wfile.write(b"ok")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _HealthHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        fake_bin = tmp_path / "bin"
        fake_bin.mkdir()
        args_dump = tmp_path / "mpirun_args.txt"
        fake_mpirun = fake_bin / "mpirun"
        fake_mpirun.write_text(
            f'#!/usr/bin/env bash\nprintf "%s\\n" "$@" > {str(args_dump)!r}\nsleep 60\n',
            encoding="utf-8",
        )
        fake_mpirun.chmod(0o755)

        base_env = {k: v for k, v in os.environ.items() if k != "MPIRUN_EXTRA_ARGS"}
        base_env["PATH"] = f"{fake_bin}:{base_env.get('PATH', '')}"
        base_env["PYTHON_BIN"] = sys.executable

        def _invoke(extra_env: dict[str, str], label: str) -> list[str]:
            args_dump.unlink(missing_ok=True)
            res = subprocess.run(
                [
                    str(runner_dir / "launch_server.sh"),
                    "--port",
                    str(port),
                    "--tp",
                    "4",
                    "--out-dir",
                    str(tmp_path / f"out_{label}"),
                    "--ready-timeout",
                    "10",
                    "--wait-cmd",
                    "echo ok",
                ],
                env={**base_env, **extra_env},
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            assert res.returncode == 0, f"{label} failed: {res.stderr}"
            return args_dump.read_text(encoding="utf-8").splitlines()

        # 1. Default (MPIRUN_EXTRA_ARGS unset): exact existing arguments.
        default_args = _invoke({}, "default")
        assert default_args[:4] == ["--allow-run-as-root", "--oversubscribe", "-n", "4"]

        # 2. Custom MPIRUN_EXTRA_ARGS injected before -n "$WORLD_SIZE".
        extra_args = _invoke({"MPIRUN_EXTRA_ARGS": "--bind-to none --map-by socket"}, "custom")
        assert extra_args[:8] == [
            "--allow-run-as-root",
            "--oversubscribe",
            "--bind-to",
            "none",
            "--map-by",
            "socket",
            "-n",
            "4",
        ]

        # 3. Whitespace-only MPIRUN_EXTRA_ARGS stays safe under set -euo pipefail.
        blank_args = _invoke({"MPIRUN_EXTRA_ARGS": "   "}, "blank")
        assert blank_args[:4] == ["--allow-run-as-root", "--oversubscribe", "-n", "4"]
    finally:
        server.shutdown()
        server.server_close()


def test_launch_server_unsets_slurm_rendezvous_exports_loopback_and_prepends_venv_path(
    tmp_path: Path,
) -> None:
    """Verify loopback rendezvous, env -u cleanup, OMPI_MCA_pml default, and venv PATH prepend."""
    task, site = _sample_task_and_site(tmp_path)
    venv_bin = tmp_path / "isolated_venv" / "bin"
    venv_bin.mkdir(parents=True)
    fake_py = venv_bin / "python"
    fake_py.write_text(f'#!/usr/bin/env bash\nexec {sys.executable!r} "$@"\n', encoding="utf-8")
    fake_py.chmod(0o755)

    sys_bin = tmp_path / "sys_bin"
    sys_bin.mkdir()
    mpirun_env_dump = tmp_path / "mpirun_env.json"
    rank_env_dump = tmp_path / "rank_env.json"

    # System binary that should be shadowed by isolated_venv/bin/trtllm-llmapi-launch.
    sys_launch = sys_bin / "trtllm-llmapi-launch"
    sys_launch.write_text(
        "#!/usr/bin/env bash\necho WRONG_SYSTEM_BIN >&2\nexit 99\n", encoding="utf-8"
    )
    sys_launch.chmod(0o755)

    # Venv binary that records resolved rank environment and sleeps until reaped.
    venv_launch = venv_bin / "trtllm-llmapi-launch"
    venv_launch.write_text(
        "#!/usr/bin/env bash\n"
        f"{sys.executable!r} - {str(rank_env_dump)!r} <<'PY'\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "Path(sys.argv[1]).write_text(json.dumps({\n"
        "  'MASTER_ADDR': os.environ.get('MASTER_ADDR'),\n"
        "  'MASTER_PORT': os.environ.get('MASTER_PORT'),\n"
        "  'RANK': os.environ.get('RANK'),\n"
        "  'LOCAL_RANK': os.environ.get('LOCAL_RANK'),\n"
        "  'WORLD_SIZE': os.environ.get('WORLD_SIZE'),\n"
        "  'OMPI_MCA_pml': os.environ.get('OMPI_MCA_pml'),\n"
        "  'PATH': os.environ.get('PATH', ''),\n"
        "  'TLLM_AUTOTUNER_CACHE_PATH': os.environ.get('TLLM_AUTOTUNER_CACHE_PATH'),\n"
        "  'LAUNCH_BIN': 'venv',\n"
        "}), encoding='utf-8')\n"
        "PY\n"
        "sleep 60\n",
        encoding="utf-8",
    )
    venv_launch.chmod(0o755)

    # Stub mpirun: records pre-rank env (proving env -u cleared Slurm vars) then executes the
    # rank_cache_shim subcommand with OMPI_COMM_WORLD_RANK=2 & OMPI_COMM_WORLD_SIZE=4.
    fake_mpirun = sys_bin / "mpirun"
    fake_mpirun.write_text(
        "#!/usr/bin/env bash\n"
        f"{sys.executable!r} - {str(mpirun_env_dump)!r} <<'PY'\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "Path(sys.argv[1]).write_text(json.dumps({\n"
        "  'MASTER_ADDR': os.environ.get('MASTER_ADDR'),\n"
        "  'MASTER_PORT': os.environ.get('MASTER_PORT'),\n"
        "  'RANK': os.environ.get('RANK'),\n"
        "  'LOCAL_RANK': os.environ.get('LOCAL_RANK'),\n"
        "  'WORLD_SIZE': os.environ.get('WORLD_SIZE'),\n"
        "  'SLURM_PROCID': os.environ.get('SLURM_PROCID'),\n"
        "  'OMPI_MCA_pml': os.environ.get('OMPI_MCA_pml'),\n"
        "}), encoding='utf-8')\n"
        "PY\n"
        'while [[ $# -gt 0 && "$1" != "bash" ]]; do shift; done\n'
        'OMPI_COMM_WORLD_RANK="${TEST_MPI_RANK:-2}" OMPI_COMM_WORLD_SIZE=4 exec "$@"\n',
        encoding="utf-8",
    )
    fake_mpirun.chmod(0o755)

    site["environment"]["python"] = str(fake_py)
    site["environment"]["autotuner_cache_dir"] = str(tmp_path / "at_cache")
    runner_dir = tmp_path / "runner"
    generate_runner_dir(runner_dir, task, site)

    launch_script = runner_dir / "launch_server.sh"
    launch_txt = launch_script.read_text(encoding="utf-8")
    assert subprocess.run(["bash", "-n", str(launch_script)], check=False).returncode == 0
    assert "-u MASTER_ADDR -u MASTER_PORT -u RANK -u LOCAL_RANK -u WORLD_SIZE" in launch_txt
    assert "127.0.0.1" in launch_txt
    assert "OMPI_MCA_pml" in launch_txt
    assert "READY_TIMEOUT=1800" in launch_txt

    class _HealthHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()
            if self.path == "/health":
                self.wfile.write(b"ok")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _HealthHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Inject poisoned Slurm single-task rendezvous env (like 1-task srun step).
        env = {
            **os.environ,
            "PATH": f"{sys_bin}:{os.environ.get('PATH', '')}",
            "PYTHON_BIN": str(fake_py),
            "MASTER_ADDR": "bad-node-hostname",
            "MASTER_PORT": "64289",
            "RANK": "0",
            "LOCAL_RANK": "0",
            "WORLD_SIZE": "1",
            "SLURM_PROCID": "0",
        }
        env.pop("OMPI_MCA_pml", None)
        wait_for_dump = f"for _ in $(seq 1 50); do [ -f {str(rank_env_dump)!r} ] && exit 0; sleep 0.1; done; exit 1"
        res = subprocess.run(
            [
                str(launch_script),
                "--port",
                str(port),
                "--tp",
                "4",
                "--out-dir",
                str(tmp_path / "out_mpirun"),
                "--ready-timeout",
                "10",
                "--wait-cmd",
                wait_for_dump,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        mpirun_env = json.loads(mpirun_env_dump.read_text(encoding="utf-8"))
        for cleared in (
            "MASTER_ADDR",
            "MASTER_PORT",
            "RANK",
            "LOCAL_RANK",
            "WORLD_SIZE",
            "SLURM_PROCID",
        ):
            assert mpirun_env[cleared] is None, f"{cleared} must be unset before mpirun"
        assert mpirun_env["OMPI_MCA_pml"] == "ob1"

        rank_env = json.loads(rank_env_dump.read_text(encoding="utf-8"))
        assert rank_env["LAUNCH_BIN"] == "venv"
        assert rank_env["PATH"].startswith(f"{venv_bin}:")
        assert rank_env["MASTER_ADDR"] == "127.0.0.1"
        assert rank_env["MASTER_PORT"] == "29500"
        assert rank_env["RANK"] == "2"
        assert rank_env["LOCAL_RANK"] == "2"
        assert rank_env["WORLD_SIZE"] == "4"
        assert rank_env["OMPI_MCA_pml"] == "ob1"
        assert rank_env["TLLM_AUTOTUNER_CACHE_PATH"].endswith("rank-2.json")

        # Verify custom PERFOPT_MASTER_PORT and OMPI_MCA_pml overrides are honored.
        rank_env_dump.unlink()
        res_ovr = subprocess.run(
            [
                str(launch_script),
                "--port",
                str(port),
                "--tp",
                "4",
                "--out-dir",
                str(tmp_path / "out_override"),
                "--ready-timeout",
                "10",
                "--wait-cmd",
                wait_for_dump,
            ],
            env={
                **env,
                "PERFOPT_MASTER_ADDR": "127.0.0.2",
                "PERFOPT_MASTER_PORT": "29517",
                "OMPI_MCA_pml": "ucx",
            },
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert res_ovr.returncode == 0, res_ovr.stderr
        ovr_env = json.loads(rank_env_dump.read_text(encoding="utf-8"))
        assert ovr_env["MASTER_ADDR"] == "127.0.0.2"
        assert ovr_env["MASTER_PORT"] == "29517"
        assert ovr_env["OMPI_MCA_pml"] == "ucx"
    finally:
        server.shutdown()
        server.server_close()


def test_run_bench_auto_appends_random_ids_without_duplicating(tmp_path: Path) -> None:
    """Verify --random-ids is auto-appended for --dataset-name random unless already provided."""
    task, site = _sample_task_and_site(tmp_path)
    runner_dir = tmp_path / "runner"
    generate_runner_dir(runner_dir, task, site)

    args_dump = tmp_path / "args.json"
    stub_bench = tmp_path / "stub_bench.py"
    stub_bench.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        f"Path({str(args_dump)!r}).write_text(json.dumps(sys.argv[1:]), encoding='utf-8')\n",
        encoding="utf-8",
    )
    base_env = {
        **os.environ,
        "PYTHON_BIN": sys.executable,
        "IDLE_SETTLE_S": "0",
        "TRTLLM_BENCH_SERVING_SCRIPT": str(stub_bench),
    }

    # 1. Default random dataset -> --random-ids automatically appended once.
    r1 = subprocess.run(
        [str(runner_dir / "run_bench.sh"), "--out-dir", str(tmp_path / "b1")],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r1.returncode == 0, r1.stderr
    a1 = json.loads(args_dump.read_text(encoding="utf-8"))
    assert "--dataset-name" in a1 and a1[a1.index("--dataset-name") + 1] == "random"
    assert a1.count("--random-ids") == 1

    # 2. Explicit --random-ids in extra args -> NOT duplicated.
    r2 = subprocess.run(
        [
            str(runner_dir / "run_bench.sh"),
            "--out-dir",
            str(tmp_path / "b2"),
            "--",
            "--random-ids",
            "--ignore-eos",
        ],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r2.returncode == 0, r2.stderr
    a2 = json.loads(args_dump.read_text(encoding="utf-8"))
    assert a2.count("--random-ids") == 1

    # 3. Explicit --dataset-path -> --random-ids NOT appended.
    r3 = subprocess.run(
        [
            str(runner_dir / "run_bench.sh"),
            "--out-dir",
            str(tmp_path / "b3"),
            "--",
            "--dataset-path",
            "/datasets/custom.json",
        ],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r3.returncode == 0, r3.stderr
    a3 = json.loads(args_dump.read_text(encoding="utf-8"))
    assert "--random-ids" not in a3


def test_run_bench_aiperf_agentx_flags_no_config_file_and_dedup(tmp_path: Path) -> None:
    """Verify aiperf_agentx omits --config-file, uses --output-artifact-dir, and injects required flags."""
    task, site = _sample_task_and_site(tmp_path)
    task["scenario"]["harness"] = "aiperf_agentx"
    task["scenario"]["harness_config"] = {
        "duration_s": 3600,
        "config_file": "./agentx_preset.yaml",
        "extra_args": ["--public-dataset", "trace_corpus"],
    }
    task["scenario"]["invariants"] = {"max_seq_len": 1048576}
    runner_dir = tmp_path / "runner"
    generate_runner_dir(runner_dir, task, site)

    bench_script = runner_dir / "run_bench.sh"
    check = subprocess.run(
        ["bash", "-n", str(bench_script)], capture_output=True, text=True, check=False
    )
    assert check.returncode == 0, check.stderr

    args_dump = tmp_path / "agentx_args.json"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_agentx = fake_bin / "agentx"
    fake_agentx.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        f"Path({str(args_dump)!r}).write_text(json.dumps(sys.argv[1:]), encoding='utf-8')\n"
        "args = sys.argv[1:]\n"
        "out = Path(args[args.index('--output-artifact-dir') + 1])\n"
        "payload = json.dumps({'x_value': 100.0, 'y_value': 5000.0})\n"
        "(out / 'profile_export_aiperf.json').write_text(payload, encoding='utf-8')\n",
        encoding="utf-8",
    )
    fake_agentx.chmod(0o755)

    base_env = {
        **os.environ,
        "PYTHON_BIN": sys.executable,
        "IDLE_SETTLE_S": "0",
        "AIPERF_BIN": str(fake_agentx),
    }
    base_env.pop("AIPERF_CONFIG_FILE", None)

    # 1. Default run with campaign metadata config_file baked in AND --config-file passed on CLI:
    #    MUST NOT forward --config-file or --config, MUST pass official flags.
    out1 = tmp_path / "out1"
    r1 = subprocess.run(
        [
            str(bench_script),
            "--out-dir",
            str(out1),
            "--concurrency",
            "16",
            "--config-file",
            "./campaign_preset.yaml",
        ],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r1.returncode == 0, r1.stderr
    a1 = json.loads(args_dump.read_text(encoding="utf-8"))
    assert a1[0] == "profile"
    assert "--config-file" not in a1
    assert "--config" not in a1
    assert "--artifact-dir" not in a1
    assert a1[a1.index("--output-artifact-dir") + 1] == str(out1)
    assert a1[a1.index("--benchmark-duration") + 1] == "3600"
    assert a1[a1.index("--concurrency") + 1] == "16"
    assert a1[a1.index("--ui") + 1] == "simple"
    assert a1[a1.index("--extra-inputs") + 1] == "skip_special_tokens:false"
    assert a1[a1.index("--max-context-length") + 1] == "1048576"
    assert "--public-dataset" in a1 and a1[a1.index("--public-dataset") + 1] == "trace_corpus"

    # 2. Explicit --aiperf-config forwards --config (still never --config-file).
    aiperf_cfg = tmp_path / "aiperf_cfg.yaml"
    aiperf_cfg.write_text("endpoint: {}\n", encoding="utf-8")
    r2 = subprocess.run(
        [
            str(bench_script),
            "--out-dir",
            str(tmp_path / "out2"),
            "--aiperf-config",
            str(aiperf_cfg),
        ],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r2.returncode == 0, r2.stderr
    a2 = json.loads(args_dump.read_text(encoding="utf-8"))
    assert "--config-file" not in a2
    assert a2[a2.index("--config") + 1] == str(aiperf_cfg)

    # 3. Env AIPERF_CONFIG_FILE only forwards --config when the file exists.
    r3_missing = subprocess.run(
        [str(bench_script), "--out-dir", str(tmp_path / "out3m")],
        env={**base_env, "AIPERF_CONFIG_FILE": str(tmp_path / "does_not_exist.yaml")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert r3_missing.returncode == 0, r3_missing.stderr
    assert "--config" not in json.loads(args_dump.read_text(encoding="utf-8"))

    r3_exists = subprocess.run(
        [str(bench_script), "--out-dir", str(tmp_path / "out3e")],
        env={**base_env, "AIPERF_CONFIG_FILE": str(aiperf_cfg)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert r3_exists.returncode == 0, r3_exists.stderr
    a3 = json.loads(args_dump.read_text(encoding="utf-8"))
    assert a3[a3.index("--config") + 1] == str(aiperf_cfg)

    # 4. Explicit overrides in EXTRA_ARGS are not duplicated; unrelated --extra-inputs still gets skip_special_tokens.
    r4 = subprocess.run(
        [
            str(bench_script),
            "--out-dir",
            str(tmp_path / "out4"),
            "--",
            "--ui",
            "none",
            "--max-context-length",
            "65536",
            "--extra-inputs",
            "max_completion_tokens:1",
        ],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r4.returncode == 0, r4.stderr
    a4 = json.loads(args_dump.read_text(encoding="utf-8"))
    assert a4.count("--ui") == 1
    assert a4[a4.index("--ui") + 1] == "none"
    assert a4.count("--max-context-length") == 1
    assert a4[a4.index("--max-context-length") + 1] == "65536"
    extra_vals = [a4[i + 1] for i, tok in enumerate(a4[:-1]) if tok == "--extra-inputs"]
    assert "skip_special_tokens:false" in extra_vals
    assert "max_completion_tokens:1" in extra_vals

    r5 = subprocess.run(
        [
            str(bench_script),
            "--out-dir",
            str(tmp_path / "out5"),
            "--",
            "--extra-inputs",
            "skip_special_tokens:false",
        ],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r5.returncode == 0, r5.stderr
    a5 = json.loads(args_dump.read_text(encoding="utf-8"))
    assert a5.count("--extra-inputs") == 1


def test_launch_server_multinode_local_rank_seed_metadata_strip_and_unset_forced_al(
    tmp_path: Path,
) -> None:
    """Verify multi-node LOCAL_RANK, seed metadata stripping (name/role), and --unset-forced-al."""
    task, site = _sample_task_and_site(tmp_path)
    runner_dir = tmp_path / "runner"
    generate_runner_dir(runner_dir, task, site)

    launch_script = runner_dir / "launch_server.sh"
    check = subprocess.run(
        ["bash", "-n", str(launch_script)], capture_output=True, text=True, check=False
    )
    assert check.returncode == 0, check.stderr

    class _HealthHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()
            if self.path == "/health":
                self.wfile.write(b"ok")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _HealthHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        fake_bin = tmp_path / "bin"
        fake_bin.mkdir()
        rank_env_dump = tmp_path / "rank_env.json"

        # Fake trtllm-serve / trtllm-llmapi-launch dumping relevant env vars.
        dump_body = (
            "#!/usr/bin/env bash\n"
            f"{sys.executable!r} - {str(rank_env_dump)!r} <<'PY'\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "Path(sys.argv[1]).write_text(json.dumps({\n"
            "  'MASTER_ADDR': os.environ.get('MASTER_ADDR'),\n"
            "  'RANK': os.environ.get('RANK'),\n"
            "  'LOCAL_RANK': os.environ.get('LOCAL_RANK'),\n"
            "  'WORLD_SIZE': os.environ.get('WORLD_SIZE'),\n"
            "  'FORCED_AL': os.environ.get('TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS'),\n"
            "}), encoding='utf-8')\n"
            "PY\n"
            "sleep 60\n"
        )
        for tool in ("trtllm-serve", "trtllm-llmapi-launch"):
            p = fake_bin / tool
            p.write_text(dump_body, encoding="utf-8")
            p.chmod(0o755)

        # Fake mpirun that forwards TEST_OMPI_RANK / local rank vars into rank_cache_shim.
        fake_mpirun = fake_bin / "mpirun"
        fake_mpirun.write_text(
            "#!/usr/bin/env bash\n"
            'while [[ $# -gt 0 && "$1" != "bash" ]]; do shift; done\n'
            'export OMPI_COMM_WORLD_RANK="${TEST_OMPI_RANK:-5}"\n'
            'export OMPI_COMM_WORLD_SIZE="${TEST_OMPI_SIZE:-8}"\n'
            'if [[ -n "${TEST_OMPI_LOCAL_RANK:-}" ]]; then\n'
            '  export OMPI_COMM_WORLD_LOCAL_RANK="$TEST_OMPI_LOCAL_RANK"\n'
            "else\n"
            "  unset OMPI_COMM_WORLD_LOCAL_RANK\n"
            "fi\n"
            'if [[ -n "${TEST_SLURM_LOCALID:-}" ]]; then\n'
            '  export SLURM_LOCALID="$TEST_SLURM_LOCALID"\n'
            "else\n"
            "  unset SLURM_LOCALID\n"
            "fi\n"
            'if [[ -n "${TEST_PMI_LOCAL_RANK:-}" ]]; then\n'
            '  export PMI_LOCAL_RANK="$TEST_PMI_LOCAL_RANK"\n'
            "else\n"
            "  unset PMI_LOCAL_RANK\n"
            "fi\n"
            'exec "$@"\n',
            encoding="utf-8",
        )
        fake_mpirun.chmod(0o755)

        base_cfg = tmp_path / "seed_base.yaml"
        base_cfg.write_text(
            yaml.safe_dump(
                {
                    "name": "disagg_ctx_seed",
                    "role": "ctx",
                    "max_seq_len": 1048576,
                    "max_batch_size": 128,
                }
            ),
            encoding="utf-8",
        )
        base_env = {
            **os.environ,
            "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
            "PYTHON_BIN": sys.executable,
            "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS": "1.772",
        }
        wait_for_dump = f"for _ in $(seq 1 50); do [ -f {str(rank_env_dump)!r} ] && exit 0; sleep 0.1; done; exit 1"

        def _run_case(
            label: str, extra_args: list[str], extra_env: dict[str, str]
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            rank_env_dump.unlink(missing_ok=True)
            out_dir = tmp_path / f"out_{label}"
            res = subprocess.run(
                [
                    str(launch_script),
                    "--port",
                    str(port),
                    "--base-config",
                    str(base_cfg),
                    "--out-dir",
                    str(out_dir),
                    "--ready-timeout",
                    "10",
                    "--wait-cmd",
                    wait_for_dump,
                    *extra_args,
                ],
                env={**base_env, **extra_env},
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            assert res.returncode == 0, f"{label} failed: {res.stderr}"
            merged = yaml.safe_load(
                (out_dir / "merged_serving_config.yaml").read_text(encoding="utf-8")
            )
            env_seen = json.loads(rank_env_dump.read_text(encoding="utf-8"))
            return merged, env_seen

        # 1. OMPI_COMM_WORLD_LOCAL_RANK priority + PERFOPT_MASTER_ADDR + seed name/role stripped.
        merged_1, env_1 = _run_case(
            "ompi_local",
            ["--tp", "8"],
            {
                "TEST_OMPI_RANK": "5",
                "TEST_OMPI_LOCAL_RANK": "1",
                "PERFOPT_MASTER_ADDR": "10.0.0.1",
            },
        )
        assert "name" not in merged_1
        assert "role" not in merged_1
        assert merged_1["max_seq_len"] == 1048576
        assert merged_1["max_batch_size"] == 128
        assert env_1["RANK"] == "5"
        assert env_1["LOCAL_RANK"] == "1"
        assert env_1["WORLD_SIZE"] == "8"
        assert env_1["MASTER_ADDR"] == "10.0.0.1"
        assert env_1["FORCED_AL"] == "1.772"

        # 2. SLURM_LOCALID priority when OMPI_COMM_WORLD_LOCAL_RANK is absent.
        _, env_2 = _run_case(
            "slurm_local",
            ["--tp", "8"],
            {"TEST_OMPI_RANK": "6", "TEST_SLURM_LOCALID": "2"},
        )
        assert env_2["LOCAL_RANK"] == "2"

        # 3. PMI_LOCAL_RANK priority when OMPI & SLURM local ranks are absent.
        _, env_3 = _run_case(
            "pmi_local",
            ["--tp", "8"],
            {"TEST_OMPI_RANK": "7", "TEST_PMI_LOCAL_RANK": "3"},
        )
        assert env_3["LOCAL_RANK"] == "3"

        # 4. Modulo fallback (_RANK % GPUS_PER_NODE) when no local rank env is set (rank 5 % 4 == 1).
        _, env_4 = _run_case(
            "mod_fallback",
            ["--tp", "8", "--unset-forced-al"],
            {"TEST_OMPI_RANK": "5"},
        )
        assert env_4["RANK"] == "5"
        assert env_4["LOCAL_RANK"] == "1"
        assert env_4["FORCED_AL"] is None

        # 5. Single-process (--tp 1) with --unset-forced-al also clears forced AL.
        _, env_5 = _run_case(
            "tp1_unset",
            ["--tp", "1", "--unset-forced-al"],
            {},
        )
        assert env_5["FORCED_AL"] is None
    finally:
        server.shutdown()
        server.server_close()


def test_launch_server_derives_tp_ep_pp_from_merged_serving_config(tmp_path: Path) -> None:
    """launch_server.sh derives --tp_size/--ep_size/--pp_size from YAML unless explicitly overridden."""
    task, site = _sample_task_and_site(tmp_path)
    site["environment"]["python"] = sys.executable
    site["device"]["gpus_per_node"] = 4
    scripts = render_all_runner_scripts(task, site)
    script_path = tmp_path / "launch_server.sh"
    script_path.write_text(scripts["launch_server.sh"], encoding="utf-8")
    script_path.chmod(0o755)
    syntax = subprocess.run(["bash", "-n", str(script_path)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    capture_file = tmp_path / "captured_args.txt"
    fake_mpirun = fake_bin / "mpirun"
    fake_mpirun.write_text(
        f"#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > {str(capture_file)!r}\nexit 0\n",
        encoding="utf-8",
    )
    fake_mpirun.chmod(0o755)

    base_dep4 = tmp_path / "base_dep4.yaml"
    base_dep4.write_text(
        yaml.safe_dump(
            {
                "name": "agg_dep4_dspark3",
                "tensor_parallel_size": 4,
                "moe_expert_parallel_size": 4,
                "moe_tensor_parallel_size": 1,
                "pipeline_parallel_size": 1,
                "enable_attention_dp": True,
                "max_seq_len": 1048576,
                "kv_cache_config": {"dtype": "fp8_ds_mla"},
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
    env.pop("TP_SIZE", None)
    env.pop("EP_SIZE", None)
    env.pop("PP_SIZE", None)

    # 1. Without explicit --ep, launch_server.sh must forward --ep_size 4 from YAML (never 1).
    out_auto = tmp_path / "out_auto"
    res = subprocess.run(
        [
            "bash",
            str(script_path),
            "--base-config",
            str(base_dep4),
            "--out-dir",
            str(out_auto),
            "--no-wait",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    args_auto = capture_file.read_text(encoding="utf-8").splitlines()
    assert args_auto[args_auto.index("--ep_size") + 1] == "4"
    assert args_auto[args_auto.index("--tp_size") + 1] == "4"
    assert args_auto[args_auto.index("--pp_size") + 1] == "1"

    # 2. Explicit --ep 2 still takes precedence over YAML moe_expert_parallel_size: 4.
    out_explicit = tmp_path / "out_explicit"
    res_exp = subprocess.run(
        [
            "bash",
            str(script_path),
            "--base-config",
            str(base_dep4),
            "--ep",
            "2",
            "--out-dir",
            str(out_explicit),
            "--no-wait",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_exp.returncode == 0, res_exp.stderr
    args_exp = capture_file.read_text(encoding="utf-8").splitlines()
    assert args_exp[args_exp.index("--ep_size") + 1] == "2"


def test_run_bench_keepalive_timeout_and_run_accuracy_num_concurrent(tmp_path: Path) -> None:
    """Verify aiperf_agentx defaults AIPERF_HTTP_KEEPALIVE_TIMEOUT=4 and L2 lm_eval defaults num_concurrent=32."""
    task, site = _sample_task_and_site(tmp_path)
    task["scenario"]["harness"] = "aiperf_agentx"
    task["scenario"]["harness_config"] = {"duration_s": 60}
    task["gates"]["accuracy"]["l2_milestone"]["extra"] = []
    runner_dir = tmp_path / "runner"
    generate_runner_dir(runner_dir, task, site)

    bench_script = runner_dir / "run_bench.sh"
    acc_script = runner_dir / "run_accuracy.sh"
    for script in (bench_script, acc_script):
        chk = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        assert chk.returncode == 0, chk.stderr

    # 1. aiperf_agentx exports AIPERF_HTTP_KEEPALIVE_TIMEOUT=4 by default and respects overrides.
    env_dump = tmp_path / "aiperf_env.json"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_aiperf = fake_bin / "aiperf"
    fake_aiperf.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        f"Path({str(env_dump)!r}).write_text("
        "json.dumps({'keepalive': os.environ.get('AIPERF_HTTP_KEEPALIVE_TIMEOUT')}), encoding='utf-8')\n"
        "out = Path(args[args.index('--output-artifact-dir') + 1])\n"
        "(out / 'profile_export_aiperf.json').write_text("
        "json.dumps({'x_value': 80.0, 'y_value': 4000.0}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    fake_aiperf.chmod(0o755)

    base_env = {k: v for k, v in os.environ.items() if k != "AIPERF_HTTP_KEEPALIVE_TIMEOUT"}
    base_env.update(
        {
            "PYTHON_BIN": sys.executable,
            "IDLE_SETTLE_S": "0",
            "AIPERF_BIN": str(fake_aiperf),
        }
    )

    r_default = subprocess.run(
        [str(bench_script), "--out-dir", str(tmp_path / "bench_default"), "--concurrency", "64"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_default.returncode == 0, r_default.stderr
    assert json.loads(env_dump.read_text(encoding="utf-8"))["keepalive"] == "4"

    r_override = subprocess.run(
        [str(bench_script), "--out-dir", str(tmp_path / "bench_override"), "--concurrency", "64"],
        env={**base_env, "AIPERF_HTTP_KEEPALIVE_TIMEOUT": "2"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_override.returncode == 0, r_override.stderr
    assert json.loads(env_dump.read_text(encoding="utf-8"))["keepalive"] == "2"

    # 2. run_accuracy.sh --mode l2 passes num_concurrent=32 by default and honors LM_EVAL_NUM_CONCURRENT.
    stub_pkg_dir = tmp_path / "stub_lm_eval"
    stub_pkg_dir.mkdir()
    lm_args_dump = tmp_path / "lm_eval_argv.json"
    (stub_pkg_dir / "lm_eval.py").write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        f"Path({str(lm_args_dump)!r}).write_text(json.dumps(sys.argv[1:]), encoding='utf-8')\n",
        encoding="utf-8",
    )
    l2_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", "LM_EVAL_NUM_CONCURRENT")
    }
    l2_env["PYTHON_BIN"] = sys.executable
    l2_env["PYTHONPATH"] = str(stub_pkg_dir)

    r_l2_def = subprocess.run(
        [str(acc_script), "--mode", "l2", "--out-dir", str(tmp_path / "l2_def")],
        env=l2_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_l2_def.returncode == 0, r_l2_def.stderr
    argv_def = json.loads(lm_args_dump.read_text(encoding="utf-8"))
    model_args_def = argv_def[argv_def.index("--model_args") + 1]
    assert "num_concurrent=32" in model_args_def

    r_l2_ovr = subprocess.run(
        [str(acc_script), "--mode", "l2", "--out-dir", str(tmp_path / "l2_ovr")],
        env={**l2_env, "LM_EVAL_NUM_CONCURRENT": "16"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_l2_ovr.returncode == 0, r_l2_ovr.stderr
    argv_ovr = json.loads(lm_args_dump.read_text(encoding="utf-8"))
    model_args_ovr = argv_ovr[argv_ovr.index("--model_args") + 1]
    assert "num_concurrent=16" in model_args_ovr


def test_runner_scripts_reuse_common_runtime_local_triton_no_forced_ep1_and_bench_venv_path(
    tmp_path: Path,
) -> None:
    """Verify launch_server.sh/run_bench.sh reuse common_runtime (local Triton, EP, seed, PATH)."""
    task, site = _sample_task_and_site(tmp_path)
    at_dir = tmp_path / "at_cache"
    at_dir.mkdir()
    (at_dir / "rank-0.json").write_text('{"warm": "rank0"}\n', encoding="utf-8")
    site["environment"]["autotuner_cache_dir"] = str(at_dir)
    site["environment"]["python"] = sys.executable

    runner_dir = tmp_path / "runner"
    generate_runner_dir(runner_dir, task, site)
    launch_script = runner_dir / "launch_server.sh"
    bench_script = runner_dir / "run_bench.sh"

    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    args_dump = tmp_path / "serve_args.txt"
    rank_info = tmp_path / "rank_info.json"
    (fake_bin / "trtllm-llmapi-launch").write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        f"Path({str(args_dump)!r}).write_text('\\n'.join(sys.argv[1:]), encoding='utf-8')\n"
        f"Path({str(rank_info)!r}).write_text(json.dumps({{\n"
        "  'triton': os.environ.get('TRITON_CACHE_DIR'),\n"
        "  'triton_local': os.environ.get('_PERFOPT_TRITON_LOCAL_DIR'),\n"
        "  'at_path': os.environ.get('TLLM_AUTOTUNER_CACHE_PATH'),\n"
        "}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    (fake_bin / "trtllm-llmapi-launch").chmod(0o755)
    (fake_bin / "mpirun").write_text(
        "#!/usr/bin/env bash\n"
        'while [[ $# -gt 0 && "$1" != "bash" ]]; do shift; done\n'
        'OMPI_COMM_WORLD_RANK=4 OMPI_COMM_WORLD_SIZE=8 exec "$@"\n',
        encoding="utf-8",
    )
    (fake_bin / "mpirun").chmod(0o755)

    local_tmp = tmp_path / "node_tmp"
    local_tmp.mkdir()
    base_no_ep = tmp_path / "tp4_no_ep.yaml"
    base_no_ep.write_text(
        yaml.safe_dump({"tensor_parallel_size": 4, "max_seq_len": 1048576}),
        encoding="utf-8",
    )
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
        "TMPDIR": str(local_tmp),
        "TRITON_CACHE_DIR": "/shared/nfs/triton_forbidden",
    }
    env.pop("TP_SIZE", None)
    env.pop("EP_SIZE", None)
    env.pop("PP_SIZE", None)

    res = subprocess.run(
        [
            "bash",
            str(launch_script),
            "--base-config",
            str(base_no_ep),
            "--out-dir",
            str(tmp_path / "out_no_ep"),
            "--no-wait",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    serve_args = args_dump.read_text(encoding="utf-8").splitlines()
    assert "--ep_size" not in serve_args
    assert serve_args[serve_args.index("--tp_size") + 1] == "4"

    info = json.loads(rank_info.read_text(encoding="utf-8"))
    assert info["triton"].startswith(str(local_tmp / "perfopt-triton-"))
    assert info["triton"].endswith("-server-rank-4")
    assert info["triton"] == info["triton_local"]
    assert info["at_path"] == str(at_dir / "rank-4.json")
    assert json.loads((at_dir / "rank-4.json").read_text(encoding="utf-8")) == {"warm": "rank0"}

    # Verify DEP config omitting moe_expert_parallel_size derives --ep_size from moe_tensor_parallel_size.
    base_dep_implicit = tmp_path / "dep4_implicit.yaml"
    base_dep_implicit.write_text(
        yaml.safe_dump(
            {
                "tensor_parallel_size": 4,
                "moe_tensor_parallel_size": 1,
                "enable_attention_dp": True,
                "max_seq_len": 1048576,
            }
        ),
        encoding="utf-8",
    )
    res_dep = subprocess.run(
        [
            "bash",
            str(launch_script),
            "--base-config",
            str(base_dep_implicit),
            "--out-dir",
            str(tmp_path / "out_dep_imp"),
            "--no-wait",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_dep.returncode == 0, res_dep.stderr
    dep_args = args_dump.read_text(encoding="utf-8").splitlines()
    assert dep_args[dep_args.index("--ep_size") + 1] == "4"

    # Verify run_bench.sh prepends isolated venv bin to PATH so venv aiperf wins over system PATH.
    venv_bin = tmp_path / "bench_venv" / "bin"
    venv_bin.mkdir(parents=True)
    fake_py = venv_bin / "python"
    fake_py.write_text(f'#!/usr/bin/env bash\nexec {sys.executable!r} "$@"\n', encoding="utf-8")
    fake_py.chmod(0o755)
    marker = tmp_path / "bench_aiperf_source.txt"
    (venv_bin / "aiperf").write_text(
        "#!/usr/bin/env bash\n"
        f'echo "venv_aiperf" > {str(marker)!r}\n'
        "while [[ $# -gt 0 ]]; do\n"
        '  if [[ "$1" == "--output-artifact-dir" ]]; then ART="$2"; shift 2; else shift; fi\n'
        "done\n"
        'echo \'{"x_value": 10.0, "y_value": 100.0}\' > "$ART/profile_export_aiperf.json"\n',
        encoding="utf-8",
    )
    (venv_bin / "aiperf").chmod(0o755)
    res_b = subprocess.run(
        [
            "bash",
            str(bench_script),
            "--harness",
            "aiperf_agentx",
            "--out-dir",
            str(tmp_path / "bench_venv_out"),
        ],
        env={
            **os.environ,
            "PYTHON_BIN": str(fake_py),
            "IDLE_SETTLE_S": "0",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_b.returncode == 0, res_b.stderr
    assert marker.read_text(encoding="utf-8").strip() == "venv_aiperf"


def test_l1_upgraded_multistep_decode_passkey_and_fail_fast(tmp_path: Path) -> None:
    """Cut 1: L1 probes multi-step decode logits/greedy + cold/hot passkey and fails fast on mismatch."""
    task, site = _sample_task_and_site(tmp_path)
    task["gates"]["accuracy"]["l1_fast"].update(
        {
            "max_tokens": 8,
            "passkey_enabled": True,
            "passkey_lengths": [256],
            "passkey_cold_hot": True,
            "greedy_exact_match_min": 0.99,
            "max_prompts": 2,
        }
    )
    runner_dir = tmp_path / "runner"
    generate_runner_dir(runner_dir, task, site)
    acc_script = runner_dir / "run_accuracy.sh"
    assert subprocess.run(["bash", "-n", str(acc_script)], check=False).returncode == 0

    state = {"corrupt_passkey": False, "seen_prompts": []}

    class _MockOpenAI(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = str(body.get("prompt") or "")
            state["seen_prompts"].append(prompt)
            import re

            m = re.search(r"pass key is (\d+)", prompt)
            if m:
                ans = "000000" if state["corrupt_passkey"] else m.group(1)
                resp = {
                    "choices": [
                        {
                            "text": f" {ans}",
                            "logprobs": {
                                "tokens": [f" {ans}"],
                                "top_logprobs": [{f" {ans}": -0.01}],
                            },
                        }
                    ]
                }
            else:
                n_toks = min(int(body.get("max_tokens", 1)), 4)
                toks = [f"t{i}" for i in range(n_toks)]
                resp = {
                    "choices": [
                        {
                            "text": " ".join(toks),
                            "logprobs": {
                                "tokens": toks,
                                "top_logprobs": [{t: -0.02, "alt": -4.0} for t in toks],
                            },
                        }
                    ]
                }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAI)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env = {**os.environ, "PYTHON_BIN": sys.executable}
        ctrl_json = tmp_path / "l1_control.json"
        r_rec = subprocess.run(
            [
                str(acc_script),
                "--mode",
                "l1",
                "--base-url",
                f"http://127.0.0.1:{port}",
                "--out-dir",
                str(tmp_path / "l1_rec"),
                "--record-control",
                str(ctrl_json),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_rec.returncode == 0, r_rec.stderr
        assert ctrl_json.is_file()
        ctrl_data = json.loads(ctrl_json.read_text("utf-8"))
        assert ctrl_data["max_tokens"] == 8

        # Clean candidate vs recorded control passes with greedy_exact_match=1.0 and cold/hot passkey.
        r_ok = subprocess.run(
            [
                str(acc_script),
                "--mode",
                "l1",
                "--base-url",
                f"http://127.0.0.1:{port}",
                "--out-dir",
                str(tmp_path / "l1_ok"),
                "--control",
                str(ctrl_json),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_ok.returncode == 0, r_ok.stderr
        ok_res = json.loads((tmp_path / "l1_ok" / "l1_logits_check.json").read_text("utf-8"))
        assert ok_res["passed"] is True
        assert ok_res["max_tokens"] == 8
        assert ok_res["top1_match_rate"] == 1.0
        assert ok_res["passkey"]["passed"] is True
        assert ok_res["passkey"]["cold_hot"] is True
        assert ok_res["passkey"]["probes"][0]["cold_passed"] is True
        assert ok_res["passkey"]["probes"][0]["hot_passed"] is True

        # Corrupted passkey fails fast with non-zero rc and passed=False.
        state["corrupt_passkey"] = True
        r_bad = subprocess.run(
            [
                str(acc_script),
                "--mode",
                "l1",
                "--base-url",
                f"http://127.0.0.1:{port}",
                "--out-dir",
                str(tmp_path / "l1_bad"),
                "--control",
                str(ctrl_json),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_bad.returncode != 0
        bad_res = json.loads((tmp_path / "l1_bad" / "l1_logits_check.json").read_text("utf-8"))
        assert bad_res["passed"] is False
        assert bad_res["passkey"]["passed"] is False
    finally:
        server.shutdown()
        server.server_close()


def test_l2_fail_closed_full_suite_single_server_and_runtime_coverage(tmp_path: Path) -> None:
    """Cut 3 & 4: L2 forbids --limit, runs full GSM8K+MMLU+NaturalAL+Passkey+Disagg, emits runtime_coverage."""
    task, site = _sample_task_and_site(tmp_path)
    task["gates"]["accuracy"]["l2_milestone"].update(
        {
            "benchmark": "gsm8k",
            "extra": ["natural_al", "passkey_long_context_30k", "disagg_accuracy", "mmlu"],
            "passkey_lengths": [256],
            "natural_al_min": 1.2,
        }
    )
    runner_dir = tmp_path / "runner"
    generate_runner_dir(runner_dir, task, site)
    acc_script = runner_dir / "run_accuracy.sh"

    stub_dir = tmp_path / "stub_py"
    stub_dir.mkdir()
    tasks_seen_file = tmp_path / "lm_eval_tasks_seen.jsonl"
    (stub_dir / "lm_eval.py").write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "task = args[args.index('--tasks') + 1]\n"
        "out_path = Path(args[args.index('--output_path') + 1])\n"
        "out_path.parent.mkdir(parents=True, exist_ok=True)\n"
        f"with open({str(tasks_seen_file)!r}, 'a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps({'task': task, 'args': args}) + '\\n')\n"
        "payload = {'results': {task: {'exact_match,strict-match': 0.92}}}\n"
        "out_path.write_text(json.dumps(payload), encoding='utf-8')\n",
        encoding="utf-8",
    )

    class _MockL2Server(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            elif self.path == "/metrics":
                body = json.dumps(
                    [
                        {
                            "iter": 10,
                            "numActiveRequests": 8,
                            "specDecodingStats": {
                                "numDraftTokens": 300,
                                "numAcceptedTokens": 180,
                                "numRequestsWithDraftTokens": 100,
                            },
                        }
                    ]
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = str(body.get("prompt") or "")
            import re

            m = re.search(r"pass key is (\d+)", prompt)
            txt = f" {m.group(1)}" if m else " deterministic output"
            raw = json.dumps({"choices": [{"text": txt}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server_logs = tmp_path / "server_logs"
    server_logs.mkdir()
    (server_logs / "gen_0.log").write_text(
        "Resolved ModelingV2 class DeepSeekV3ForCausalLM\n"
        "NIXL cache transceiver initialized for disagg_server kv_transfer\n"
        "KV cache manager v2 disk_cache tier enabled; disk_offload bytes=4096\n"
        '{"iter": 10, "specDecodingStats": {"numDraftTokens": 300, "numAcceptedTokens": 240}}\n',
        encoding="utf-8",
    )

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockL2Server)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_env = {
            k: v for k, v in os.environ.items() if k != "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS"
        }
        base_env.update(
            {
                "PYTHON_BIN": sys.executable,
                "PYTHONPATH": str(stub_dir),
                "L2_DEPLOYMENT": "disagg",
            }
        )

        # 1. --limit is hard-rejected (full 1,319 GSM8K must never be shrunk).
        r_lim = subprocess.run(
            [
                str(acc_script),
                "--mode",
                "l2",
                "--base-url",
                f"http://127.0.0.1:{port}",
                "--out-dir",
                str(tmp_path / "l2_limit"),
                "--",
                "--limit",
                "100",
            ],
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_lim.returncode == 2
        assert "--limit is forbidden" in r_lim.stderr

        # 2. Full single-server run executes GSM8K + MMLU + Natural AL + Passkey + Disagg + runtime_coverage.
        l2_out = tmp_path / "l2_full"
        r_full = subprocess.run(
            [
                str(acc_script),
                "--mode",
                "l2",
                "--base-url",
                f"http://127.0.0.1:{port}",
                "--out-dir",
                str(l2_out),
                "--server-log-dir",
                str(server_logs),
            ],
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_full.returncode == 0, f"stdout={r_full.stdout}\nstderr={r_full.stderr}"
        assert not (l2_out / "l2_extra_suites_skipped.json").exists()
        summary = json.loads((l2_out / "l2_extra_suites_summary.json").read_text("utf-8"))
        assert summary["passed"] is True
        assert set(summary["suites_executed"]) >= {
            "natural_al",
            "passkey_long_context_30k",
            "disagg_accuracy",
            "mmlu",
        }
        assert summary["suites_failed"] == []

        cov = json.loads((l2_out / "runtime_coverage.json").read_text("utf-8"))
        assert "DeepSeekV3ForCausalLM" in cov["modeling_v2_classes"]
        assert cov["deployment"] == "disagg"
        assert cov["disagg_kv_transfer_observed"] is True
        assert cov["disk_io_observed"] is True
        assert cov["natural_al"] is not None and cov["natural_al"] >= 1.2

        seen_tasks = [
            json.loads(line)["task"]
            for line in tasks_seen_file.read_text("utf-8").splitlines()
            if line.strip()
        ]
        assert "gsm8k" in seen_tasks
        assert "mmlu" in seen_tasks
    finally:
        server.shutdown()
        server.server_close()


def test_l2_inspect_server_runtime_disk_tier_distinction(tmp_path: Path) -> None:
    """disk_cache_path=None must not false-positive; 0 GiB vs >0 GiB I/O is truthfully distinguished."""
    from agent_flow.workflows.perf_optimize_v2.execution.runner_templates import (
        _inline_l2_suite_runner_script,
    )

    ns: dict[str, Any] = {}
    exec(_inline_l2_suite_runner_script(), ns)
    inspect_fn = ns["inspect_server_runtime"]

    # Case 1: Agg server with disk_cache_path=None must NOT mark disk tier configured or observed.
    d1 = tmp_path / "agg_nodisk"
    d1.mkdir()
    (d1 / "merged.yaml").write_text("kv_cache_config:\n  disk_cache_path: null\n", encoding="utf-8")
    (d1 / "server.log").write_text(
        "Resolved ModelingV2 class DeepSeekV3ForCausalLM\n"
        "KVCacheConfig(disk_cache_path=None, enable_block_reuse=True)\n",
        encoding="utf-8",
    )
    r1 = inspect_fn(d1, d1, "agg")
    assert r1["disk_tier_configured"] is False
    assert r1["disk_io_observed"] is False

    # Case 2: Disk tier configured with 0.00 GiB written/read -> configured=True, io_observed=False.
    d2 = tmp_path / "disk_zero_io"
    d2.mkdir()
    (d2 / "gen_0.log").write_text(
        "KV cache manager v2 disk cache quota set to 512 GiB\n"
        "KV cache manager v2 disk tier, last 10s: wrote 0.00 GiB, read 0.00 GiB\n",
        encoding="utf-8",
    )
    r2 = inspect_fn(d2, d2, "disagg")
    assert r2["disk_tier_configured"] is True
    assert r2["disk_io_observed"] is False
    assert r2["disk_written_gib"] == 0.0
    assert r2["disk_read_gib"] == 0.0

    # Case 3: Disk tier configured with nonzero written/read -> configured=True, io_observed=True.
    d3 = tmp_path / "disk_real_io"
    d3.mkdir()
    (d3 / "gen_0.log").write_text(
        "KV cache manager v2 disk cache quota set to 512 GiB\n"
        "KV cache manager v2 disk tier, last 10s: wrote 1.25 GiB, read 0.50 GiB\n",
        encoding="utf-8",
    )
    r3 = inspect_fn(d3, d3, "disagg")
    assert r3["disk_tier_configured"] is True
    assert r3["disk_io_observed"] is True
    assert r3["disk_written_gib"] == 1.25
    assert r3["disk_read_gib"] == 0.5


def test_l2_natural_al_disagg_threshold_waiver_and_al_probes_continuation(tmp_path: Path) -> None:
    """Disagg natural_al honors disagg threshold/waiver; Agg stays strict; AL probes use continuation+min_tokens."""
    task, site = _sample_task_and_site(tmp_path)
    task["gates"]["accuracy"]["l2_milestone"].update(
        {
            "benchmark": "gsm8k",
            "extra": ["natural_al"],
            "natural_al_min": 3.0,
            "natural_al_min_disagg": 2.4,
        }
    )
    runner_dir = tmp_path / "runner"
    generate_runner_dir(runner_dir, task, site)
    acc_script = runner_dir / "run_accuracy.sh"
    assert subprocess.run(["bash", "-n", str(acc_script)], check=False).returncode == 0

    stub_dir = tmp_path / "stub_py"
    stub_dir.mkdir()
    (stub_dir / "lm_eval.py").write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "task = args[args.index('--tasks') + 1]\n"
        "out_path = Path(args[args.index('--output_path') + 1])\n"
        "out_path.parent.mkdir(parents=True, exist_ok=True)\n"
        "payload = {'results': {task: {'exact_match,strict-match': 0.92}}, "
        "'n-samples': {task: {'effective': 1319}}}\n"
        "out_path.write_text(json.dumps(payload), encoding='utf-8')\n",
        encoding="utf-8",
    )

    state: dict[str, Any] = {
        "accepted_tokens": 177,  # AL = (177 + 100) / 100 = 2.77
        "reject_min_tokens": False,
        "requests": [],
    }

    class _MockALServer(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/metrics":
                body = json.dumps(
                    [
                        {
                            "iter": 10,
                            "numActiveRequests": 4,
                            "specDecodingStats": {
                                "numDraftTokens": 300,
                                "numAcceptedTokens": int(state["accepted_tokens"]),
                                "numRequestsWithDraftTokens": 100,
                            },
                        }
                    ]
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            state["requests"].append(body)
            if state["reject_min_tokens"] and "min_tokens" in body:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error": "min_tokens unsupported"}')
                return
            prompt = str(body.get("prompt") or "")
            # Simulate raw /v1/completions EOS on bare '?' without continuation suffix.
            if prompt.rstrip().endswith("?") and "Answer:" not in prompt:
                txt = ""
            else:
                txt = "Step 1: 144 - 7 * 12 = 60 muffins remain."
            raw = json.dumps({"choices": [{"text": txt}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockALServer)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_env = {
            k: v for k, v in os.environ.items() if k != "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS"
        }
        base_env.update({"PYTHON_BIN": sys.executable, "PYTHONPATH": str(stub_dir)})

        def _run_l2(label: str, *, deployment: str, extra_env: dict[str, str] | None = None):
            out = tmp_path / f"l2_{label}"
            env = {**base_env, **(extra_env or {})}
            res = subprocess.run(
                [
                    str(acc_script),
                    "--mode",
                    "l2",
                    "--base-url",
                    f"http://127.0.0.1:{port}",
                    "--out-dir",
                    str(out),
                    "--deployment",
                    deployment,
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            al_rep = json.loads((out / "l2_extra_natural_al.json").read_text("utf-8"))
            cov = json.loads((out / "runtime_coverage.json").read_text("utf-8"))
            return res, al_rep, cov

        # 1. Disagg at AL=2.77 passes against natural_al_min_disagg=2.4 and uses continuation + min_tokens=16.
        state["accepted_tokens"] = 177
        state["requests"].clear()
        r_dis_ok, rep_dis_ok, cov_dis_ok = _run_l2("disagg_ok", deployment="disagg")
        assert r_dis_ok.returncode == 0, f"stdout={r_dis_ok.stdout}\nstderr={r_dis_ok.stderr}"
        assert rep_dis_ok["passed"] is True
        assert rep_dis_ok["deployment"] == "disagg"
        assert rep_dis_ok["status"] == "disagg_threshold"
        assert rep_dis_ok["waived"] is False
        assert rep_dis_ok["min_required"] == 2.4
        assert rep_dis_ok["min_required_agg"] == 3.0
        assert abs(rep_dis_ok["natural_al"] - 2.77) < 1e-3
        assert cov_dis_ok["natural_al_min_applied"] == 2.4
        assert cov_dis_ok["natural_al_waived"] is False
        assert len(state["requests"]) == 16
        assert all(req.get("min_tokens") == 16 for req in state["requests"])
        assert all(
            "\nAnswer: Let's solve this step by step.\n" in str(req.get("prompt", ""))
            for req in state["requests"]
        )
        assert any("144 muffins" in str(req.get("prompt", "")) for req in state["requests"])

        # 2. Agg at AL=2.77 MUST FAIL against strict natural_al_min=3.0.
        r_agg_fail, rep_agg_fail, _ = _run_l2("agg_fail", deployment="agg")
        assert r_agg_fail.returncode != 0
        assert rep_agg_fail["passed"] is False
        assert rep_agg_fail["deployment"] == "agg"
        assert rep_agg_fail["min_required"] == 3.0

        # 3. Agg at AL=3.18 PASSES against natural_al_min=3.0.
        state["accepted_tokens"] = 218
        r_agg_ok, rep_agg_ok, _ = _run_l2("agg_ok", deployment="agg")
        assert r_agg_ok.returncode == 0, r_agg_ok.stderr
        assert rep_agg_ok["passed"] is True
        assert rep_agg_ok["min_required"] == 3.0
        assert abs(rep_agg_ok["natural_al"] - 3.18) < 1e-3

        # 4. Disagg below natural_al_min_disagg (AL=2.10 < 2.4) FAILS.
        state["accepted_tokens"] = 110
        r_dis_low, rep_dis_low, _ = _run_l2("disagg_low", deployment="disagg")
        assert r_dis_low.returncode != 0
        assert rep_dis_low["passed"] is False
        assert rep_dis_low["min_required"] == 2.4

        # 5. Disagg with L2_NATURAL_AL_MIN_DISAGG=waive passes while preserving real telemetry.
        r_dis_waive, rep_dis_waive, cov_dis_waive = _run_l2(
            "disagg_waive",
            deployment="disagg",
            extra_env={"L2_NATURAL_AL_MIN_DISAGG": "waive"},
        )
        assert r_dis_waive.returncode == 0, r_dis_waive.stderr
        assert rep_dis_waive["passed"] is True
        assert rep_dis_waive["waived"] is True
        assert rep_dis_waive["status"] == "waived_known_upstream_disagg_draft_kv_bug"
        assert abs(rep_dis_waive["natural_al"] - 2.10) < 1e-3
        assert cov_dis_waive["natural_al_waived"] is True
        assert abs(cov_dis_waive["natural_al"] - 2.10) < 1e-3

        # 6. Fallback when server rejects min_tokens with HTTP 400 still succeeds via continuation suffix.
        state["accepted_tokens"] = 177
        state["reject_min_tokens"] = True
        r_fb, rep_fb, _ = _run_l2("min_tokens_fallback", deployment="disagg")
        assert r_fb.returncode == 0, r_fb.stderr
        assert rep_fb["passed"] is True
    finally:
        server.shutdown()
        server.server_close()


def test_l1_forced_acceptance_caps_max_tokens_and_skips_passkey(tmp_path: Path) -> None:
    """Under forced acceptance, L1 caps max_tokens=1 and skips passkey; clean servers run full L1."""
    task, site = _sample_task_and_site(tmp_path)
    task["gates"]["accuracy"]["l1_fast"].update(
        {
            "max_tokens": 32,
            "passkey_lengths": [256],
            "passkey_cold_hot": True,
        }
    )
    runner_dir = tmp_path / "runner"
    generate_runner_dir(runner_dir, task, site)
    script = runner_dir / "run_accuracy.sh"
    syntax = subprocess.run(
        ["bash", "-n", str(script)], capture_output=True, text=True, check=False
    )
    assert syntax.returncode == 0, syntax.stderr

    state: dict = {
        "requests": [],
        "passkey_session_headers": [],
        "corrupt_token1": False,
        "garble_multitoken": True,
        "emit_empty": False,
        "emit_ws_collapse": False,
    }

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = str(body.get("prompt", ""))
            max_toks = int(body.get("max_tokens", 1))
            sess_hdr = self.headers.get("X-Dynamo-Parent-Session-ID")
            state["requests"].append(
                {"prompt": prompt, "max_tokens": max_toks, "session": sess_hdr}
            )
            m = re.search(r"The pass key is (\d+)\.", prompt)
            if m:
                state["passkey_session_headers"].append(sess_hdr)
                if state["garble_multitoken"] and max_toks > 1:
                    text = f" {m.group(1)[:3]}We need answer user. likely promptiddle"
                else:
                    text = f" {m.group(1)}."
            elif state["emit_empty"]:
                text = ""
            elif state["emit_ws_collapse"]:
                text = " " * max(1, max_toks)
            else:
                if state["corrupt_token1"]:
                    tok1 = " WRONG"
                elif "17 times 23" in prompt or "Water boils" in prompt or "derivative" in prompt:
                    tok1 = " "
                else:
                    tok1 = " Paris"
                if state["garble_multitoken"] and max_toks > 1:
                    text = tok1 + " garbled forced draft tokens"
                elif max_toks > 1 and tok1 == " ":
                    text = " 391"
                else:
                    text = tok1
            resp = {
                "id": "cmpl-l1-forced-al",
                "choices": [{"text": text, "index": 0, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 32, "completion_tokens": max_toks},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in (
                "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS",
                "L1_MAX_TOKENS",
                "L1_PASSKEY_LENGTHS",
            )
        }
        base_env["PYTHON_BIN"] = sys.executable

        # 1. Forced-AL active: caps max_tokens=1, skips passkey probes, passes cleanly without draft garbling.
        forced_env = {**base_env, "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS": "1.772"}
        ctrl_json = tmp_path / "ctrl_forced.json"
        out_forced_ctrl = tmp_path / "out_forced_ctrl"
        r_rec = subprocess.run(
            [
                "bash",
                str(script),
                "--mode",
                "l1",
                "--base-url",
                f"http://127.0.0.1:{port}",
                "--out-dir",
                str(out_forced_ctrl),
                "--suite",
                "short",
                "--record-control",
                str(ctrl_json),
            ],
            env=forced_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_rec.returncode == 0, r_rec.stderr
        ctrl_payload = json.loads(ctrl_json.read_text(encoding="utf-8"))
        assert ctrl_payload["max_tokens"] == 1
        assert ctrl_payload["forced_acceptance_active"] is True
        assert ctrl_payload["forced_acceptance_env"] == "1.772"

        state["requests"].clear()
        state["passkey_session_headers"].clear()
        out_forced = tmp_path / "out_forced"
        r_forced = subprocess.run(
            [
                "bash",
                str(script),
                "--mode",
                "l1",
                "--base-url",
                f"http://127.0.0.1:{port}",
                "--out-dir",
                str(out_forced),
                "--suite",
                "short",
                "--control",
                str(ctrl_json),
            ],
            env=forced_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_forced.returncode == 0, r_forced.stderr + r_forced.stdout
        rep_forced = json.loads((out_forced / "l1_logits_check.json").read_text(encoding="utf-8"))
        assert rep_forced["passed"] is True
        assert rep_forced["max_tokens"] == 1
        assert rep_forced["forced_acceptance_active"] is True
        assert rep_forced["forced_acceptance_env"] == "1.772"
        assert rep_forced["passkey"]["enabled"] is False
        assert rep_forced["passkey"]["passed"] is True
        assert rep_forced["passkey"]["skipped_reason"] == "forced_acceptance_active"
        assert "forced_acceptance_active" in rep_forced["reason"]
        assert {req["max_tokens"] for req in state["requests"]} == {1}
        assert state["passkey_session_headers"] == []

        # 2. Forced-AL active still FAILS FAST if token-1 target prefill diverges vs control.
        state["corrupt_token1"] = True
        out_forced_bad = tmp_path / "out_forced_bad"
        r_bad = subprocess.run(
            [
                "bash",
                str(script),
                "--mode",
                "l1",
                "--base-url",
                f"http://127.0.0.1:{port}",
                "--out-dir",
                str(out_forced_bad),
                "--suite",
                "short",
                "--control",
                str(ctrl_json),
            ],
            env=forced_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_bad.returncode != 0
        rep_bad = json.loads((out_forced_bad / "l1_logits_check.json").read_text(encoding="utf-8"))
        assert rep_bad["passed"] is False
        assert rep_bad["top1_match_rate"] == 0.0

        # 3. Clean server (forced-AL unset): full max_tokens=32 + cold/hot passkey with shared session affinity.
        state["corrupt_token1"] = False
        state["garble_multitoken"] = False
        state["requests"].clear()
        state["passkey_session_headers"].clear()
        out_clean = tmp_path / "out_clean"
        r_clean = subprocess.run(
            [
                "bash",
                str(script),
                "--mode",
                "l1",
                "--base-url",
                f"http://127.0.0.1:{port}",
                "--out-dir",
                str(out_clean),
                "--suite",
                "short",
            ],
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_clean.returncode == 0, r_clean.stderr + r_clean.stdout
        rep_clean = json.loads((out_clean / "l1_logits_check.json").read_text(encoding="utf-8"))
        assert rep_clean["passed"] is True
        assert rep_clean["max_tokens"] == 32
        assert rep_clean["forced_acceptance_active"] is False
        assert rep_clean["forced_acceptance_env"] is None
        assert rep_clean["passkey"]["enabled"] is True
        assert rep_clean["passkey"]["passed"] is True
        assert len(state["passkey_session_headers"]) == 2
        assert state["passkey_session_headers"][0]
        assert state["passkey_session_headers"][0] == state["passkey_session_headers"][1]

        # 4. Forced-AL max_tokens=1 still FAILS FAST on truly empty 0-token outputs "".
        state["emit_empty"] = True
        out_forced_empty = tmp_path / "out_forced_empty"
        r_empty = subprocess.run(
            [
                "bash",
                str(script),
                "--mode",
                "l1",
                "--base-url",
                f"http://127.0.0.1:{port}",
                "--out-dir",
                str(out_forced_empty),
                "--suite",
                "short",
            ],
            env=forced_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_empty.returncode != 0
        rep_empty = json.loads(
            (out_forced_empty / "l1_logits_check.json").read_text(encoding="utf-8")
        )
        assert rep_empty["passed"] is False
        assert "empty output" in rep_empty["reason"]

        # 5. Clean multi-token server (max_tokens=32) still FAILS FAST on whitespace-only collapse.
        state["emit_empty"] = False
        state["emit_ws_collapse"] = True
        out_clean_ws = tmp_path / "out_clean_ws"
        r_ws = subprocess.run(
            [
                "bash",
                str(script),
                "--mode",
                "l1",
                "--base-url",
                f"http://127.0.0.1:{port}",
                "--out-dir",
                str(out_clean_ws),
                "--suite",
                "short",
            ],
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_ws.returncode != 0
        rep_ws = json.loads((out_clean_ws / "l1_logits_check.json").read_text(encoding="utf-8"))
        assert rep_ws["passed"] is False
        assert "empty output" in rep_ws["reason"]
    finally:
        server.shutdown()
        server.server_close()
