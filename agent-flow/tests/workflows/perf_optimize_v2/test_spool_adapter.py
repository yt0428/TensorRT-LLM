# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for perf_optimize_v2.execution.spool_adapter."""

from __future__ import annotations

import errno
import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agent_flow.workflows.perf_optimize_v2.execution.spool_adapter import (
    COMPUTE_RUNTIME_DIRNAME,
    ENV_ALLOW_UNDERSIZED_GANG,
    ENV_DISABLE_SELF_RELOAD,
    ENV_ELASTIC_POOL,
    SPOOL_STANDARD_SUBDIRS,
    build_cache_env,
    build_nvme_cache_setup,
    check_session_ending,
    describe_compute_environment,
    install_session_scripts,
    map_pool_role,
    poll_spool_job,
    project_to_modeling_v2_task,
    render_session_scripts,
    session_cli_main,
    stage_compute_runtime,
    submit_spool_job,
    to_modeling_v2_session_specs,
    unmap_spool_role,
    verify_spool_provenance,
)
from agent_flow.workflows.perf_optimize_v2.run.orchestrator import JobPollResult
from agent_flow.workflows.perf_optimize_v2.spec.site_schema import validate_site_dict


def _sample_site_dict(tmp_path: Path) -> dict:
    return {
        "trtllm_repo_path": str(tmp_path / "trtllm"),
        "device": {"arch": "sm_107", "gpu_name": "VR200", "gpus_per_node": 4},
        "environment": {
            "kind": "slurm_lease_spool",
            "python": "/opt/venv/bin/python",
            "container_image": "nvcr.io/nvidia/tensorrt-llm/release:latest",
            "autotuner_cache_dir": str(tmp_path / "caches" / "autotuner" / "cache.json"),
            "triton_cache_dir": str(tmp_path / "caches" / "triton"),
            "flashinfer_cache_dir": str(tmp_path / "caches" / "flashinfer"),
            "env": {"NCCL_DEBUG": "WARN"},
            "gpus_per_node": 4,
            "sessions": [
                {
                    "name": "bench-vr200",
                    "spool": str(tmp_path / "spools" / "bench"),
                    "role": "bench",
                    "nodes": 2,
                    "gpus_per_node": 4,
                    "time_limit": "4h",
                    "handover_lead": "30m",
                },
                {
                    "name": "dev-vr200",
                    "spool": str(tmp_path / "spools" / "dev"),
                    "role": "dev",
                    "nodes": 1,
                    "gpus_per_node": 4,
                    "time_limit": "4h",
                },
                {
                    "name": "any-vr200",
                    "spool": str(tmp_path / "spools" / "any"),
                    "role": "any",
                    "nodes": 1,
                },
            ],
        },
    }


def test_no_eager_import_of_modeling_v2() -> None:
    """Importing execution & spool_adapter must NOT pull in trtllm_modeling_v2 eagerly."""
    code = (
        "import sys; "
        "import agent_flow.workflows.perf_optimize_v2.execution as ex; "
        "import agent_flow.workflows.perf_optimize_v2.execution.spool_adapter as sa; "
        "bad = [m for m in sys.modules if 'trtllm_modeling_v2' in m or 'claude_agent_sdk' in m]; "
        "assert not bad, f'unexpected eager imports: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_role_mapping_and_session_spec_projection(tmp_path: Path) -> None:
    assert map_pool_role("bench") == "gates"
    assert map_pool_role("dev") == "work"
    assert map_pool_role("any") == "any"
    assert map_pool_role("gates") == "gates"
    assert map_pool_role("work") == "work"
    assert unmap_spool_role("gates") == "bench"
    assert unmap_spool_role("work") == "dev"
    assert unmap_spool_role("any") == "any"

    with pytest.raises(ValueError, match="unknown session pool/role"):
        map_pool_role("invalid_pool")

    site_dict = _sample_site_dict(tmp_path)
    projected = project_to_modeling_v2_task(site_dict)
    assert projected["environment"]["kind"] == "session_spool"
    assert projected["trtllm_repo_path"] == str(tmp_path / "trtllm")

    specs = to_modeling_v2_session_specs(site_dict)
    by_name = {s.name: s for s in specs}
    assert by_name["bench-vr200"].role == "gates"
    assert by_name["dev-vr200"].role == "work"
    assert by_name["any-vr200"].role == "any"

    # Cross-job caches injected into every SessionSpec.env.
    for spec in specs:
        assert spec.env["TLLM_AUTOTUNER_CACHE_PATH"] == str(
            tmp_path / "caches" / "autotuner" / "cache.json"
        )
        assert spec.env["TRITON_CACHE_DIR"] == str(tmp_path / "caches" / "triton")
        assert spec.env["FLASHINFER_WORKSPACE_DIR"] == str(tmp_path / "caches" / "flashinfer")
        assert spec.env["NCCL_DEBUG"] == "WARN"


def test_render_and_install_session_scripts_preserve_mv2flow_and_caches(tmp_path: Path) -> None:
    site_dict = _sample_site_dict(tmp_path)

    # Multi-node bench session renders entry + session_env.sh + session_lead.sh.
    bench = render_session_scripts(
        site_dict,
        "bench-vr200",
        nvme_cache_dir="/raid/tmp/perfopt-cache",
        sync_nvme_back=True,
    )
    assert bench.pool_role == "bench"
    assert bench.spool_role == "gates"
    assert bench.nodes == 2
    assert bench.lead_script is not None

    # MV2FLOW_* protocol preserved verbatim.
    assert "MV2FLOW_SPOOL" in bench.entry_script
    assert "MV2FLOW_SESSION=bench-vr200" in bench.entry_script
    assert "MV2FLOW_REPO=" in bench.entry_script
    assert "--lead" in bench.lead_script

    # AutoTuner / Triton / FlashInfer caches + NVMe warmup injected into session_env.sh.
    assert "TLLM_AUTOTUNER_CACHE_PATH=" in bench.env_script
    assert "TRITON_CACHE_DIR=" in bench.env_script
    assert "FLASHINFER_WORKSPACE_DIR=" in bench.env_script
    assert "/raid/tmp/perfopt-cache" in bench.env_script
    assert "trap _perfopt_sync_nvme_cache EXIT" in bench.env_script

    # Install to disk and validate permissions + bash syntax.
    installed = install_session_scripts(
        site_dict,
        "bench-vr200",
        nvme_cache_dir="/raid/tmp/perfopt-cache",
        sync_nvme_back=True,
    )
    assert set(installed) == {"entry", "env", "lead"}
    for script_path in installed.values():
        assert script_path.is_file()
        assert bool(script_path.stat().st_mode & stat.S_IXUSR)
        syntax = subprocess.run(
            ["bash", "-n", str(script_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert syntax.returncode == 0, f"{script_path} syntax error: {syntax.stderr}"

    # Single-node dev session has no lead script by default.
    dev = render_session_scripts(site_dict, "dev-vr200")
    assert dev.pool_role == "dev"
    assert dev.spool_role == "work"
    assert dev.lead_script is None
    assert "TLLM_AUTOTUNER_CACHE_PATH=" in dev.env_script


def test_nvme_cache_setup_directory_and_file_modes(tmp_path: Path) -> None:
    dir_lines = build_nvme_cache_setup("/shared/autotuner", "/raid/tmp/at", write_back=True)
    assert any("cp -rn" in line for line in dir_lines)
    assert any("export TLLM_AUTOTUNER_CACHE_PATH=/raid/tmp/at" in line for line in dir_lines)
    assert any("trap _perfopt_sync_nvme_cache EXIT" in line for line in dir_lines)

    file_lines = build_nvme_cache_setup(
        "/shared/autotuner/cache.json", "/raid/tmp/at", write_back=False
    )
    assert any("cache.json" in line for line in file_lines)
    assert not any("trap _perfopt_sync_nvme_cache" in line for line in file_lines)

    env = build_cache_env(
        {"autotuner_cache_dir": "/a", "triton_cache_dir": "/t", "flashinfer_cache_dir": "/f"}
    )
    assert env == {
        "TLLM_AUTOTUNER_CACHE_PATH": "/a/cache.json",
        "TLLM_AUTOTUNER_CACHE_DIR": "/a",
        "TRITON_CACHE_DIR": "/t",
        "FLASHINFER_WORKSPACE_DIR": "/f",
        "FLASHINFER_WORKSPACE_BASE": "/f",
    }

    env_json = build_cache_env({"autotuner_cache_dir": "/a/custom.json"})
    assert env_json["TLLM_AUTOTUNER_CACHE_PATH"] == "/a/custom.json"
    assert env_json["TLLM_AUTOTUNER_CACHE_DIR"] == "/a"


def test_describe_compute_environment_from_site_spec(tmp_path: Path) -> None:
    site_spec, errors = validate_site_dict(
        {
            "trtllm_repo_path": str(tmp_path / "repo"),
            "environment": {
                "kind": "session_spool",
                "python": "/opt/venv/bin/python",
                "container_image": "docker://nvcr.io/nvidia/tensorrt-llm/release:latest",
                "container_repo_path": "/workspace/TensorRT-LLM",
                "autotuner_cache_dir": "/shared/autotuner",
                "triton_cache_dir": "/shared/triton",
                "flashinfer_cache_dir": "/shared/flashinfer",
                "storage_mode": "shared_fs",
                "sessions": [
                    {
                        "name": "acct_proj.bench-0",
                        "spool": str(tmp_path / "spool-bench"),
                        "pool": "bench",
                        "exclusive": True,
                        "nodes": 1,
                        "gpus_per_node": 4,
                    },
                    {
                        "name": "dev-0",
                        "spool": str(tmp_path / "spool-dev"),
                        "pool": "dev",
                        "exclusive": False,
                        "nodes": 1,
                        "gpus_per_node": 4,
                    },
                ],
            },
        }
    )
    assert not errors
    assert site_spec is not None
    assert site_spec.environment is not None
    eff_env = site_spec.environment.effective_env()
    assert eff_env["TLLM_AUTOTUNER_CACHE_PATH"] == "/shared/autotuner/cache.json"
    assert eff_env["TLLM_AUTOTUNER_CACHE_DIR"] == "/shared/autotuner"
    assert eff_env["FLASHINFER_WORKSPACE_DIR"] == "/shared/flashinfer"
    assert eff_env["FLASHINFER_WORKSPACE_BASE"] == "/shared/flashinfer"

    prompt_block = describe_compute_environment(site_spec)
    assert "acct_proj.bench-0" in prompt_block
    assert "pool=bench" in prompt_block
    assert "dev-0" in prompt_block
    assert "pool=dev" in prompt_block
    assert "spoolctl.py launch" in prompt_block
    assert "spoolctl submit --async" not in prompt_block
    assert "TLLM_AUTOTUNER_CACHE_PATH=/shared/autotuner/cache.json" in prompt_block
    assert "TRITON_CACHE_DIR=/shared/triton" in prompt_block
    assert "FLASHINFER_WORKSPACE_DIR=/shared/flashinfer" in prompt_block
    assert "FLASHINFER_WORKSPACE_BASE=/shared/flashinfer" in prompt_block
    assert "sbatch" in prompt_block
    assert "CUDA_VISIBLE_DEVICES" in prompt_block


def test_session_cli_main_renders_task_and_site_without_modeling_v2_mismatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify session_cli_main resolves perf_optimize_v2 --task + --site and renders scripts."""
    import yaml

    site_file = tmp_path / "site.yaml"
    site_file.write_text(
        yaml.safe_dump(
            {
                "trtllm_repo_path": str(tmp_path / "trtllm"),
                "device": {"arch": "sm_107", "gpus_per_node": 4},
                "environment": {
                    "kind": "slurm_lease_spool",
                    "python": "/usr/bin/python3",
                    "autotuner_cache_dir": "/shared/cache/autotuner",
                    "triton_cache_dir": "/shared/cache/triton",
                    "flashinfer_cache_dir": "/shared/cache/flashinfer",
                    "gpus_per_node": 4,
                    "sessions": [
                        {
                            "name": "bench-1n",
                            "spool": str(tmp_path / "spools" / "bench"),
                            "pool": "bench",
                            "exclusive": True,
                            "nodes": 1,
                            "gpus_per_node": 4,
                        }
                    ],
                    "lease": {
                        "provider": "cluster-a",
                        "partition": "gpu-part",
                        "account": "perf-acct",
                        "use_gres": False,
                        "job_name": "perf-acct-sub.bench-1n",
                        "storage_mode": "shared_fs",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    task_file = tmp_path / "task.yaml"
    task_file.write_text(
        yaml.safe_dump(
            {
                "identity": {
                    "checkpoint_path": "/mnt/checkpoint",
                    "arch": "sm_107",
                    "base_ref": "HEAD",
                },
                "scenario": {
                    "harness": "trtllm_bench",
                    "harness_config": {"isl": 1024, "osl": 256, "num_requests": 8},
                    "metric_policy": {
                        "x_axis": "interactivity_tok_s_user",
                        "y_axis": "throughput_tok_s_gpu",
                        "count_cached_tokens": False,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "rendered_out"
    rc = session_cli_main(
        [
            "render",
            "--task",
            str(task_file),
            "--site",
            str(site_file),
            "--name",
            "bench-1n",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    out_lines = capsys.readouterr().out.strip().splitlines()
    assert str(out_dir / "session_entry.sh") in out_lines
    assert str(out_dir / "session_env.sh") in out_lines

    env_txt = (out_dir / "session_env.sh").read_text(encoding="utf-8")
    assert "TLLM_AUTOTUNER_CACHE_PATH=/shared/cache/autotuner/cache.json" in env_txt
    assert "FLASHINFER_WORKSPACE_BASE=/shared/cache/flashinfer" in env_txt
    for fname in ("session_entry.sh", "session_env.sh"):
        syntax = subprocess.run(
            ["bash", "-n", str(out_dir / fname)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert syntax.returncode == 0, syntax.stderr

    # --stdout mode works with --site alone too.
    rc_stdout = session_cli_main(
        ["render", "--site", str(site_file), "--name", "bench-1n", "--stdout"]
    )
    assert rc_stdout == 0
    assert "MV2FLOW_SPOOL" in capsys.readouterr().out

    # Unknown session fails cleanly with rc=2.
    rc_bad = session_cli_main(["render", "--site", str(site_file), "--name", "missing-pool"])
    assert rc_bad == 2


def test_submit_and_poll_spool_job_async_lifecycle(tmp_path: Path) -> None:
    spool = tmp_path / "spool"
    tree = tmp_path / "worktree"
    tree.mkdir()

    sub = submit_spool_job(
        spool,
        "bench-c64-r1",
        "echo hello",
        gpus=4,
        wall_s="30m",
        priority=2,
        tree=tree,
        extra_env={"TLLM_AUTOTUNER_CACHE_PATH": "/shared/cache.json"},
    )
    script_path = Path(sub.script_path)
    assert script_path.is_file()
    script_text = script_path.read_text(encoding="utf-8")
    assert "#spool:" in script_text
    assert "gpus=4" in script_text
    assert "wall=1800" in script_text
    assert "priority=2" in script_text
    assert f"tree={os.path.abspath(tree)}" in script_text
    assert "export TLLM_AUTOTUNER_CACHE_PATH=/shared/cache.json" in script_text

    # Pending -> done=False
    polled_pending = poll_spool_job(spool, sub.job_id, token=sub.token)
    assert isinstance(polled_pending, JobPollResult)
    assert polled_pending.done is False
    assert polled_pending.reason == "pending"

    # Write stale token receipt -> ignored while token doesn't match
    done_dir = spool / "done"
    done_dir.mkdir(parents=True, exist_ok=True)
    (done_dir / f"{sub.job_id}.json").write_text(
        json.dumps({"rc": 1, "token": "wrong-token", "reason": "exit"}),
        encoding="utf-8",
    )
    (done_dir / f"{sub.job_id}.rc").write_text("1\n", encoding="utf-8")
    polled_stale = poll_spool_job(spool, sub.job_id, token=sub.token)
    assert polled_stale.done is False
    assert polled_stale.reason == "stale_token"

    # Write matching receipt -> done=True, rc=0
    (done_dir / f"{sub.job_id}.json").write_text(
        json.dumps({"rc": 0, "token": sub.token, "reason": "exit", "detail": "completed"}),
        encoding="utf-8",
    )
    (done_dir / f"{sub.job_id}.rc").write_text("0\n", encoding="utf-8")
    polled_done = poll_spool_job(spool, sub.job_id, token=sub.token)
    assert isinstance(polled_done, JobPollResult)
    assert polled_done.done is True
    assert polled_done.rc == 0
    assert polled_done.timed_out is False
    assert polled_done.session_lost is False


def test_verify_spool_provenance_inode_and_mixed_checkout_detection(tmp_path: Path) -> None:
    spool = tmp_path / "spool"
    logs = spool / "logs"
    logs.mkdir(parents=True)

    tree_a = tmp_path / "checkout_a"
    (tree_a / "tensorrt_llm").mkdir(parents=True)
    (tree_a / "tensorrt_llm" / "__init__.py").write_text("", encoding="utf-8")

    # Symlink alias pointing to the exact same directory (same st_dev, st_ino).
    tree_a_alias = tmp_path / "checkout_a_symlink"
    tree_a_alias.symlink_to(tree_a)

    tree_b = tmp_path / "checkout_b"
    (tree_b / "tensorrt_llm").mkdir(parents=True)
    (tree_b / "tensorrt_llm" / "__init__.py").write_text("", encoding="utf-8")

    # Missing resolvehook log fails when require_records=True.
    missing = verify_spool_provenance(spool, "job-missing", tree_a)
    assert missing.ok is False
    assert missing.record_count == 0

    # Two ranks importing via tree_a and tree_a_alias share the same (st_dev, st_ino) -> PASS.
    (logs / "job-ok.resolve.jsonl").write_text(
        json.dumps(
            {
                "module": "tensorrt_llm",
                "origin": str(tree_a / "tensorrt_llm" / "__init__.py"),
                "rank": "0",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (logs / "job-ok.resolve.jsonl.node1").write_text(
        json.dumps(
            {
                "module": "tensorrt_llm",
                "origin": str(tree_a_alias / "tensorrt_llm" / "__init__.py"),
                "rank": "1",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ok_res = verify_spool_provenance(spool, "job-ok", tree_a)
    assert ok_res.ok is True
    assert ok_res.record_count == 2

    # Mixed checkout (rank 0 tree_a, rank 1 tree_b) -> FAIL!
    (logs / "job-mixed.resolve.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "module": "tensorrt_llm",
                        "origin": str(tree_a / "tensorrt_llm" / "__init__.py"),
                        "rank": "0",
                    }
                ),
                json.dumps(
                    {
                        "module": "tensorrt_llm",
                        "origin": str(tree_b / "tensorrt_llm" / "__init__.py"),
                        "rank": "1",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    mixed_res = verify_spool_provenance(spool, "job-mixed", tree_a)
    assert mixed_res.ok is False
    assert "2 checkouts" in mixed_res.message

    # Single checkout but wrong tree -> FAIL!
    (logs / "job-wrong.resolve.jsonl").write_text(
        json.dumps(
            {
                "module": "tensorrt_llm",
                "origin": str(tree_b / "tensorrt_llm" / "__init__.py"),
                "rank": "0",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    wrong_res = verify_spool_provenance(spool, "job-wrong", tree_a)
    assert wrong_res.ok is False
    assert "not to the job's tree" in wrong_res.message


def test_check_session_ending_states(tmp_path: Path) -> None:
    spool = tmp_path / "spool"
    watchers = spool / "watchers"
    watchers.mkdir(parents=True)
    now = time.time()

    # No watcher yet
    empty = check_session_ending(spool, now=now)
    assert empty.state == "NO_WATCHER"
    assert empty.needs_successor is False

    # Healthy watcher
    wfile = watchers / "node0-1001.json"
    wfile.write_text(
        json.dumps(
            {
                "watcher": "node0-1001",
                "session": "bench-vr200",
                "slurm_job": "12345",
                "alive_epoch": now - 5.0,
                "ends_at_epoch": now + 7200.0,
                "devices": ["0", "1", "2", "3"],
                "free": ["0", "1", "2", "3"],
                "handover": None,
            }
        ),
        encoding="utf-8",
    )
    healthy = check_session_ending(spool, now=now)
    assert healthy.state == "HEALTHY"
    assert healthy.alert is None
    assert healthy.needs_successor is False
    assert healthy.free_gpus == 4
    assert healthy.total_gpus == 4

    # In handover with no live successor -> SESSION_ENDING
    wfile.write_text(
        json.dumps(
            {
                "watcher": "node0-1001",
                "session": "bench-vr200",
                "slurm_job": "12345",
                "alive_epoch": now - 3.0,
                "ends_at_epoch": now + 1200.0,
                "devices": ["0", "1", "2", "3"],
                "free": ["0", "1"],
                "handover": {"since": "2026-12-07T01:00:00Z"},
            }
        ),
        encoding="utf-8",
    )
    ending = check_session_ending(spool, now=now)
    assert ending.state == "SESSION_ENDING"
    assert ending.alert == "SESSION_ENDING"
    assert ending.in_handover is True
    assert ending.needs_successor is True
    assert ending.slurm_job == "12345"

    # Handover with ack file recorded
    ack_dir = spool / "handover" / "acks"
    ack_dir.mkdir(parents=True)
    (ack_dir / "12345.json").write_text(json.dumps({"successor_job_id": "12346"}), encoding="utf-8")
    ending_acked = check_session_ending(spool, now=now)
    assert ending_acked.acked_successor_job == "12346"

    # Handover with live successor watcher -> HANDOVER_IN_PROGRESS
    wfile.write_text(
        json.dumps(
            {
                "watcher": "node0-1001",
                "session": "bench-vr200",
                "slurm_job": "12345",
                "alive_epoch": now - 2.0,
                "ends_at_epoch": now + 900.0,
                "devices": ["0", "1", "2", "3"],
                "free": [],
                "handover": {"since": "2026-12-07T01:00:00Z", "successor": "node1-2002"},
            }
        ),
        encoding="utf-8",
    )
    in_prog = check_session_ending(spool, now=now)
    assert in_prog.state == "HANDOVER_IN_PROGRESS"
    assert in_prog.needs_successor is False
    assert in_prog.successor == "node1-2002"

    # Stale heartbeat -> SESSION_STALE
    wfile.write_text(
        json.dumps(
            {
                "watcher": "node0-1001",
                "session": "bench-vr200",
                "slurm_job": "12345",
                "alive_epoch": now - 600.0,
                "devices": ["0", "1", "2", "3"],
                "free": [],
            }
        ),
        encoding="utf-8",
    )
    stale = check_session_ending(spool, now=now, stale_s=180.0)
    assert stale.state == "SESSION_STALE"
    assert stale.alert == "SESSION_STALE"
    assert stale.needs_successor is True


def test_stage_compute_runtime_and_self_contained_session_scripts(tmp_path: Path) -> None:
    """Verify B2: <spool>/_compute/ runs standalone with zero agent_flow imports and valid bash."""
    site_dict = _sample_site_dict(tmp_path)
    spool_dir = tmp_path / "spools" / "bench"

    # 1. stage_compute_runtime copies all pure-stdlib compute modules + files.py + resolvehook.
    compute_dir = stage_compute_runtime(spool_dir)
    assert compute_dir == spool_dir / COMPUTE_RUNTIME_DIRNAME
    for required in (
        "scheduler.py",
        "spoolctl.py",
        "provenance.py",
        "rebuild.py",
        "steps.py",
        "files.py",
        "py_rsh.py",
        "harness_driver.py",
        "resolvehook/sitecustomize.py",
    ):
        assert (compute_dir / required).is_file(), f"missing staged file: {required}"
    for exe_name in ("scheduler.py", "spoolctl.py", "rebuild.py", "py_rsh.py", "harness_driver.py"):
        assert bool((compute_dir / exe_name).stat().st_mode & stat.S_IXUSR)

    # 2. Staged scheduler.py, spoolctl.py, py_rsh.py, and harness_driver.py execute standalone with empty PYTHONPATH.
    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_path),
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": "",
    }
    for script_name in ("scheduler.py", "spoolctl.py", "py_rsh.py", "harness_driver.py"):
        proc = subprocess.run(
            [sys.executable, str(compute_dir / script_name), "--help"],
            cwd=str(tmp_path),
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{script_name} standalone failed: {proc.stderr}"

    # 3. Default self_contained_spool=True rewrites entry + lead scripts to "$SPOOL/_compute/scheduler.py".
    sc_rendered = render_session_scripts(site_dict, "bench-vr200", self_contained_spool=True)
    assert '"$SPOOL/_compute/scheduler.py"' in sc_rendered.entry_script
    assert "trtllm_modeling_v2/infra/compute/scheduler.py" not in sc_rendered.entry_script
    assert sc_rendered.lead_script is not None
    assert '"$SPOOL/_compute/scheduler.py"' in sc_rendered.lead_script
    assert "trtllm_modeling_v2/infra/compute/scheduler.py" not in sc_rendered.lead_script

    for fname, content in (
        ("sc_entry.sh", sc_rendered.entry_script),
        ("sc_lead.sh", sc_rendered.lead_script),
    ):
        script_file = tmp_path / fname
        script_file.write_text(content, encoding="utf-8")
        syntax = subprocess.run(
            ["bash", "-n", str(script_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert syntax.returncode == 0, f"{fname} syntax error: {syntax.stderr}"

    # 4. Legacy mode self_contained_spool=False preserves original SCHEDULER_PATH verbatim.
    legacy_rendered = render_session_scripts(site_dict, "bench-vr200", self_contained_spool=False)
    assert '"$SPOOL/_compute/scheduler.py"' not in legacy_rendered.entry_script
    assert "scheduler.py" in legacy_rendered.entry_script

    # 5. install_session_scripts stages _compute/ automatically when self_contained_spool=True.
    install_dir = tmp_path / "installed_self_contained"
    installed = install_session_scripts(
        site_dict,
        "bench-vr200",
        out_dir=install_dir,
        self_contained_spool=True,
    )
    assert set(installed) == {"entry", "env", "lead"}
    assert (install_dir / "_compute" / "scheduler.py").is_file()
    assert (install_dir / "_compute" / "py_rsh.py").is_file()
    assert (install_dir / "_compute" / "harness_driver.py").is_file()
    assert bool((install_dir / "_compute" / "harness_driver.py").stat().st_mode & stat.S_IXUSR)
    assert (install_dir / "_compute" / "files.py").is_file()
    assert (install_dir / "_compute" / "resolvehook" / "sitecustomize.py").is_file()


def test_session_scripts_prepend_isolated_venv_python_bin_to_path(tmp_path: Path) -> None:
    """Verify absolute venv environment.python prepends bin dir to PATH in session scripts."""
    site_dict = _sample_site_dict(tmp_path)
    site_dict["environment"]["python"] = "/opt/custom-venv/bin/python"

    rendered = render_session_scripts(site_dict, "dev-vr200")
    assert 'export PATH=/opt/custom-venv/bin:"$PATH"' in rendered.env_script
    assert 'export PATH=/opt/custom-venv/bin:"$PATH"' in rendered.entry_script

    for fname, content in (
        ("venv_env.sh", rendered.env_script),
        ("venv_entry.sh", rendered.entry_script),
    ):
        p = tmp_path / fname
        p.write_text(content, encoding="utf-8")
        assert subprocess.run(["bash", "-n", str(p)], check=False).returncode == 0

    # Preserves existing custom PATH entries while placing venv bin first.
    site_with_path = _sample_site_dict(tmp_path)
    site_with_path["environment"]["python"] = "/opt/custom-venv/bin/python"
    site_with_path["environment"]["env"]["PATH"] = "/opt/extra/bin"
    rendered_merged = render_session_scripts(site_with_path, "dev-vr200")
    assert 'export PATH=/opt/custom-venv/bin:/opt/extra/bin:"$PATH"' in rendered_merged.env_script
    assert 'export PATH=/opt/custom-venv/bin:/opt/extra/bin:"$PATH"' in rendered_merged.entry_script

    # System /usr/bin/python3 does NOT demote /usr/local/bin ahead of system PATH.
    sys_site = _sample_site_dict(tmp_path)
    sys_site["environment"]["python"] = "/usr/bin/python3"
    rendered_sys = render_session_scripts(sys_site, "dev-vr200")
    assert "export PATH=/usr/bin:" not in rendered_sys.env_script
    assert "export PATH=/usr/bin:" not in rendered_sys.entry_script


def test_staged_scheduler_multinode_1n_guard_and_idle_self_exit(tmp_path: Path) -> None:
    """Verify staged scheduler.py enforces 100% full-node reuse, rejects sub-node jobs, and self-exits when idle."""
    import importlib.util

    spool = tmp_path / "spool-guard"
    compute_dir = stage_compute_runtime(spool)
    assert (compute_dir / "_base_scheduler.py").is_file()
    assert (compute_dir / "scheduler.py").is_file()

    spec = importlib.util.spec_from_file_location(
        "perfopt_staged_scheduler_test", compute_dir / "scheduler.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    saved_path = list(sys.path)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved_path

    def _write_peer_watcher(
        root: Path,
        *,
        watcher: str,
        slurm_job: str,
        alive_epoch: float,
        ends_at_epoch: float | None = None,
        devices: list[str] | None = None,
        free: list[str] | None = None,
        running: list[dict[str, object]] | None = None,
    ) -> None:
        wdir = root / "watchers"
        wdir.mkdir(parents=True, exist_ok=True)
        devs = ["0", "1", "2", "3"] if devices is None else devices
        free_devs = list(devs) if free is None else free
        (wdir / f"{watcher}.json").write_text(
            json.dumps(
                {
                    "watcher": watcher,
                    "host": watcher,
                    "pid": 1000,
                    "slurm_job": slurm_job,
                    "lead": False,
                    "alive_epoch": alive_epoch,
                    "ends_at_epoch": (
                        alive_epoch + 10_000.0 if ends_at_epoch is None else ends_at_epoch
                    ),
                    "devices": devs,
                    "free": free_devs,
                    "quarantined": [],
                    "running": running or [],
                }
            ),
            encoding="utf-8",
        )

    now = [1000.0]
    cfg_4n = mod.SchedulerConfig(
        devices=("0", "1", "2", "3"),
        session="bench",
        ends_at=now[0] + 10_000.0,
    )
    sched_4n = mod.PerfOptScheduler(
        spool,
        cfg_4n,
        clock=lambda: now[0],
        environ={"SLURM_JOB_ID": "5001", "SLURM_JOB_NUM_NODES": "4", "SLURM_NODEID": "0"},
        watcher_id="node0-5001",
    )
    sched_4n.device_memory_mib = lambda: None  # type: ignore[method-assign]
    for peer_idx in (1, 2, 3):
        _write_peer_watcher(
            spool, watcher=f"node{peer_idx}-5001", slurm_job="5001", alive_epoch=now[0] - 2.0
        )

    # 1. Idle 1N lease present -> 4N watcher yields full-node 1N job for 1 poll cycle.
    _write_peer_watcher(spool, watcher="solo-6001", slurm_job="6001", alive_epoch=now[0] - 2.0)
    (spool / "pending" / "one-1n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all wall=1800\nexit 0\n", encoding="utf-8"
    )
    (spool / "pending" / "two-1n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=1800\nexit 0\n", encoding="utf-8"
    )
    sched_4n.tick()
    assert not sched_4n.jobs
    assert "yielding 1N job" in sched_4n.pending_reasons.get("one-1n", "")
    assert "yielding 1N job" in sched_4n.pending_reasons.get("two-1n", "")

    # 2. Remove idle 1N lease: sub-node jobs (gpus=1 < gpus_per_node=4) are ALWAYS rejected on 4N!
    (spool / "watchers" / "solo-6001.json").unlink()
    for p in (spool / "pending").glob("*.sh"):
        p.unlink()
    for sub_idx in range(4):
        (spool / "pending" / f"sub-{sub_idx}.sh").write_text(
            "#!/bin/bash\n#spool: gpus=1 wall=1800\nexit 0\n", encoding="utf-8"
        )
    now[0] += 5.0
    sched_4n.tick()
    assert not sched_4n.jobs
    for sub_idx in range(4):
        assert "rejects sub-node job" in sched_4n.pending_reasons.get(f"sub-{sub_idx}", "")
        assert (spool / "pending" / f"sub-{sub_idx}.sh").is_file()

    # 3. 2x 1N (gpus=4) jobs on 4N lease (50% occupancy < 100%) -> HELD!
    for p in (spool / "pending").glob("*.sh"):
        p.unlink()
    for idx in range(2):
        (spool / "pending" / f"full-{idx}.sh").write_text(
            "#!/bin/bash\n#spool: gpus=4 wall=1800\nexit 0\n", encoding="utf-8"
        )
    now[0] += 5.0
    sched_4n.tick()
    assert not sched_4n.jobs
    assert "defers 1N job" in sched_4n.pending_reasons.get("full-0", "")
    assert "required_nodes=4" in sched_4n.pending_reasons.get("full-0", "")

    # 4. 3x 1N (gpus=4) + 2x sub-node (gpus=1) -> sub-node does NOT count; 3 < 4 -> ALL HELD!
    (spool / "pending" / "full-2.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=1800\nexit 0\n", encoding="utf-8"
    )
    (spool / "pending" / "sub-extra.sh").write_text(
        "#!/bin/bash\n#spool: gpus=1 wall=1800\nexit 0\n", encoding="utf-8"
    )
    now[0] += 5.0
    sched_4n.tick()
    assert not sched_4n.jobs
    assert "rejects sub-node job" in sched_4n.pending_reasons.get("sub-extra", "")
    assert "eligible_pending_1n=3" in sched_4n.pending_reasons.get("full-0", "")
    (spool / "pending" / "sub-extra.sh").unlink()

    # 5. 4x 1N (gpus=4) jobs on 4N lease (100% full!) -> 4N lease claims immediately!
    (spool / "pending" / "full-3.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=1800\nexit 0\n", encoding="utf-8"
    )
    now[0] += 5.0
    sched_4n.tick()
    assert len(sched_4n.jobs) == 1
    for job in list(sched_4n.jobs.values()):
        job.proc.wait(timeout=5.0)
    now[0] += 2.0
    sched_4n.tick()
    for p in (spool / "pending").glob("*.sh"):
        p.unlink(missing_ok=True)
    for job in list(sched_4n.jobs.values()):
        job.proc.wait(timeout=5.0)
    now[0] += 2.0
    sched_4n.tick()
    assert not sched_4n.jobs

    # 6. Partial-running 4N lease (2 busy peer nodes): defense-in-depth immediately admits a
    #    full-node 1N job to fill an idle node and prevent cluster idle-node kills!
    for peer_idx in (1, 2):
        _write_peer_watcher(
            spool,
            watcher=f"node{peer_idx}-5001",
            slurm_job="5001",
            alive_epoch=now[0] - 1.0,
            ends_at_epoch=cfg_4n.ends_at,
            free=[],
            running=[{"name": f"busy-{peer_idx}", "gpus": 4}],
        )
    _write_peer_watcher(
        spool,
        watcher="node3-5001",
        slurm_job="5001",
        alive_epoch=now[0] - 1.0,
        ends_at_epoch=cfg_4n.ends_at,
    )
    (spool / "pending" / "fill-a.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=1800\nexit 0\n", encoding="utf-8"
    )
    now[0] += 5.0
    sched_4n.tick()
    assert "fill-a" in sched_4n.jobs
    for job in list(sched_4n.jobs.values()):
        job.proc.wait(timeout=5.0)
    for p in (spool / "pending").glob("*.sh"):
        p.unlink(missing_ok=True)
    now[0] += 2.0
    sched_4n.tick()
    assert not sched_4n.jobs

    # 7. 2N lease: rejects gpus=1, defers 1x 1N (50%), claims 2x 1N (100% full)!
    spool_2n = tmp_path / "spool-2n-guard"
    spool_2n.mkdir()
    t2n = [3000.0]
    cfg_2n = mod.SchedulerConfig(
        devices=("0", "1", "2", "3"),
        session="bench",
        ends_at=t2n[0] + 10_000.0,
    )
    sched_2n = mod.PerfOptScheduler(
        spool_2n,
        cfg_2n,
        clock=lambda: t2n[0],
        environ={"SLURM_JOB_ID": "5002", "SLURM_JOB_NUM_NODES": "2", "SLURM_NODEID": "0"},
        watcher_id="node0-5002",
    )
    sched_2n.device_memory_mib = lambda: None  # type: ignore[method-assign]
    _write_peer_watcher(spool_2n, watcher="node1-5002", slurm_job="5002", alive_epoch=t2n[0] - 2.0)

    (spool_2n / "pending" / "small-1g.sh").write_text(
        "#!/bin/bash\n#spool: gpus=1 wall=1800\nexit 0\n", encoding="utf-8"
    )
    (spool_2n / "pending" / "one-full.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=1800\nexit 0\n", encoding="utf-8"
    )
    sched_2n.tick()
    assert not sched_2n.jobs
    assert "rejects sub-node job" in sched_2n.pending_reasons.get("small-1g", "")
    assert "defers 1N job" in sched_2n.pending_reasons.get("one-full", "")
    assert "required_nodes=2" in sched_2n.pending_reasons.get("one-full", "")

    (spool_2n / "pending" / "two-full.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=1800\nexit 0\n", encoding="utf-8"
    )
    t2n[0] += 5.0
    sched_2n.tick()
    assert len(sched_2n.jobs) == 1
    assert "small-1g" not in sched_2n.jobs
    for job in list(sched_2n.jobs.values()):
        job.proc.wait(timeout=5.0)

    # 8. 1N lease accepts sub-node gpus=1 jobs normally!
    spool_1n_sub = tmp_path / "spool-1n-subnode"
    spool_1n_sub.mkdir()
    t1n_sub = [4000.0]
    cfg_1n_sub = mod.SchedulerConfig(devices=("0", "1", "2", "3"), session="bench")
    sched_1n_sub = mod.PerfOptScheduler(
        spool_1n_sub,
        cfg_1n_sub,
        clock=lambda: t1n_sub[0],
        environ={"SLURM_JOB_ID": "5003", "SLURM_JOB_NUM_NODES": "1"},
        watcher_id="solo-5003",
    )
    sched_1n_sub.device_memory_mib = lambda: None  # type: ignore[method-assign]
    (spool_1n_sub / "pending" / "sub-1g.sh").write_text(
        "#!/bin/bash\n#spool: gpus=1 wall=1800\nexit 0\n", encoding="utf-8"
    )
    sched_1n_sub.tick()
    assert "sub-1g" in sched_1n_sub.jobs
    for job in list(sched_1n_sub.jobs.values()):
        job.proc.wait(timeout=5.0)

    # 9. Container-side idle self-exit guard: 4N default is 420s.
    idle_t0 = now[0]
    for peer_idx in (1, 2, 3):
        _write_peer_watcher(
            spool,
            watcher=f"node{peer_idx}-5001",
            slurm_job="5001",
            alive_epoch=idle_t0,
            ends_at_epoch=cfg_4n.ends_at,
        )
    sched_4n.tick()
    assert sched_4n._should_idle_exit is False
    assert not (spool / "lease.stop.5001").exists()

    now[0] = idle_t0 + 419.0
    for peer_idx in (1, 2, 3):
        _write_peer_watcher(
            spool, watcher=f"node{peer_idx}-5001", slurm_job="5001", alive_epoch=now[0] - 2.0
        )
    sched_4n.tick()
    assert sched_4n._should_idle_exit is False

    now[0] = idle_t0 + 420.0
    for peer_idx in (1, 2, 3):
        _write_peer_watcher(
            spool, watcher=f"node{peer_idx}-5001", slurm_job="5001", alive_epoch=now[0] - 2.0
        )
    sched_4n.tick()
    assert sched_4n._should_idle_exit is True
    assert (spool / "lease.stop.5001").is_file()

    # Peer node on the same 4N lease detects lease.stop.5001 and serve() exits 0 cleanly!
    peer_sched = mod.PerfOptScheduler(
        spool,
        cfg_4n,
        clock=lambda: now[0],
        environ={"SLURM_JOB_ID": "5001", "SLURM_JOB_NUM_NODES": "4", "SLURM_NODEID": "1"},
        watcher_id="node1-5001",
    )
    peer_sched.device_memory_mib = lambda: None  # type: ignore[method-assign]
    assert peer_sched.serve() == 0
    assert not (spool / "watchers" / "node1-5001.json").exists()

    # 5. Single-node default is 720s, custom PERFOPT_IDLE_EXIT_S overrides, and 0 disables!
    spool_1n = tmp_path / "spool-1n-exit"
    spool_1n.mkdir()
    t1 = [5000.0]
    cfg_1n = mod.SchedulerConfig(devices=("0", "1", "2", "3"), session="bench")
    sched_1n = mod.PerfOptScheduler(
        spool_1n,
        cfg_1n,
        clock=lambda: t1[0],
        environ={"SLURM_JOB_ID": "7001", "SLURM_JOB_NUM_NODES": "1"},
        watcher_id="solo-7001",
    )
    sched_1n.device_memory_mib = lambda: None  # type: ignore[method-assign]
    sched_1n.tick()
    t1[0] += 420.0
    sched_1n.tick()
    assert sched_1n._should_idle_exit is False  # 1N does not exit at 420s
    t1[0] += 300.0  # total 720s
    sched_1n.tick()
    assert sched_1n._should_idle_exit is True
    assert (spool_1n / "lease.stop.7001").is_file()

    spool_custom = tmp_path / "spool-custom-exit"
    spool_custom.mkdir()
    t2 = [8000.0]
    sched_off = mod.PerfOptScheduler(
        spool_custom,
        cfg_1n,
        clock=lambda: t2[0],
        environ={"SLURM_JOB_ID": "7002", "PERFOPT_IDLE_EXIT_S": "0"},
        watcher_id="solo-7002",
    )
    sched_off.device_memory_mib = lambda: None  # type: ignore[method-assign]
    sched_off.tick()
    t2[0] += 10_000.0
    sched_off.tick()
    assert sched_off._should_idle_exit is False


def test_staged_spoolctl_allow_cold_spool_breaks_exit_70_deadlock(tmp_path: Path) -> None:
    """Wrapped _compute/spoolctl.py queues onto a cold/stale spool under PERFOPT_ALLOW_COLD_SPOOL=1 or --allow-cold."""
    import importlib.util

    spool = tmp_path / "cold-spool"
    spool.mkdir()
    compute_dir = stage_compute_runtime(spool)
    assert (compute_dir / "_base_spoolctl.py").is_file()
    assert (compute_dir / "spoolctl.py").is_file()

    # Plant a 4000s stale watcher heartbeat (exact cold-spool exit 70 scenario).
    watchers_dir = spool / "watchers"
    watchers_dir.mkdir(parents=True, exist_ok=True)
    (watchers_dir / "dead-node-1234.json").write_text(
        json.dumps(
            {
                "watcher": "dead-node-1234",
                "session": "bench",
                "slurm_job": "1234",
                "alive_epoch": time.time() - 4000.0,
                "devices": ["0", "1", "2", "3"],
                "free": ["0", "1", "2", "3"],
                "running": [],
                "pending": [],
            }
        ),
        encoding="utf-8",
    )

    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_path),
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": "",
        "SPOOL": str(spool),
    }

    # 1. Default (without PERFOPT_ALLOW_COLD_SPOOL / --allow-cold) still refuses with exit 70.
    default_proc = subprocess.run(
        [
            sys.executable,
            str(compute_dir / "spoolctl.py"),
            "launch",
            "--gpus",
            "1",
            "--wall",
            "10m",
            "cold-refused",
            "echo",
            "hello",
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert default_proc.returncode == 70
    assert "stale" in default_proc.stderr
    assert not (spool / "pending" / "cold-refused.sh").exists()

    # 2. PERFOPT_ALLOW_COLD_SPOOL=1 allows queueing onto the stale/cold spool with exit 0!
    env_allow = {**clean_env, "PERFOPT_ALLOW_COLD_SPOOL": "1"}
    env_proc = subprocess.run(
        [
            sys.executable,
            str(compute_dir / "spoolctl.py"),
            "launch",
            "--gpus",
            "2",
            "--wall",
            "30m",
            "cold-env-ok",
            "echo",
            "ok-from-cold-env",
        ],
        cwd=str(tmp_path),
        env=env_allow,
        capture_output=True,
        text=True,
        check=False,
    )
    assert env_proc.returncode == 0, env_proc.stderr
    assert "queued cold-env-ok" in env_proc.stdout
    pending_env_script = spool / "pending" / "cold-env-ok.sh"
    assert pending_env_script.is_file()
    pending_text = pending_env_script.read_text(encoding="utf-8")
    assert "#spool: gpus=2 wall=1800 " in pending_text
    assert "echo ok-from-cold-env" in pending_text

    # 3. CLI flag --allow-cold (both after and before 'launch') succeeds with exit 0 even with 0 watchers ever.
    (watchers_dir / "dead-node-1234.json").unlink()
    flag_after = subprocess.run(
        [
            sys.executable,
            str(compute_dir / "spoolctl.py"),
            "launch",
            "--allow-cold",
            "--gpus",
            "all",
            "cold-flag-after",
            "echo",
            "flag-after",
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert flag_after.returncode == 0, flag_after.stderr
    assert (spool / "pending" / "cold-flag-after.sh").is_file()

    flag_before = subprocess.run(
        [
            sys.executable,
            str(compute_dir / "spoolctl.py"),
            "--allow-cold",
            "launch",
            "--gpus",
            "1",
            "cold-flag-before",
            "echo",
            "flag-before",
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert flag_before.returncode == 0, flag_before.stderr
    assert (spool / "pending" / "cold-flag-before.sh").is_file()

    # 4. Staged PerfOptScheduler accepts & runs jobs with deferred tree (delta-<sha12>.json sibling).
    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    deferred_tree = stage_dir / "abcdef123456"
    (stage_dir / "delta-abcdef123456.json").write_text(
        json.dumps({"mode": "delta", "commit_sha": "abcdef123456" + "0" * 28}),
        encoding="utf-8",
    )
    spec_mod = importlib.util.spec_from_file_location(
        "perfopt_staged_sched_deferred_test", compute_dir / "scheduler.py"
    )
    assert spec_mod is not None and spec_mod.loader is not None
    sched_mod = importlib.util.module_from_spec(spec_mod)
    saved_path = list(sys.path)
    try:
        spec_mod.loader.exec_module(sched_mod)
    finally:
        sys.path[:] = saved_path

    deferred_spool = tmp_path / "deferred-sched-spool"
    deferred_spool.mkdir()
    (deferred_spool / "pending").mkdir(parents=True)
    (deferred_spool / "pending" / "deferred-job.sh").write_text(
        "#!/bin/bash\n"
        f"#spool: gpus=0 tree={deferred_tree}\n"
        f"mkdir -p {deferred_tree}\n"
        f"cd {deferred_tree} && pwd\n",
        encoding="utf-8",
    )
    sched = sched_mod.PerfOptScheduler(
        deferred_spool,
        sched_mod.SchedulerConfig(devices=("0",), session="bench"),
        environ={"SLURM_JOB_ID": "9901", "PERFOPT_IDLE_EXIT_S": "0"},
        watcher_id="w-deferred",
    )
    sched.device_memory_mib = lambda: None  # type: ignore[method-assign]
    sched.tick()
    deadline = time.time() + 5.0
    while not (deferred_spool / "done" / "deferred-job.rc").is_file() and time.time() < deadline:
        time.sleep(0.05)
        sched.tick()
    assert (deferred_spool / "done" / "deferred-job.rc").read_text(encoding="utf-8").strip() == "0"
    assert deferred_tree.is_dir()

    # 5. describe_compute_environment surfaces PERFOPT_ALLOW_COLD_SPOOL=1 when auto-lease is enabled.
    site_dict = _sample_site_dict(tmp_path)
    desc = describe_compute_environment(
        site_dict,
        enable_auto_lease=True,
        preferred_spool=str(spool),
    )
    assert "PERFOPT_ALLOW_COLD_SPOOL=1" in desc
    assert "--allow-cold" in desc
    assert f"{spool}/_compute/spoolctl.py" in desc


def test_stage_and_install_precreate_all_standard_spool_subdirs(tmp_path: Path) -> None:
    """stage_compute_runtime and install_session_scripts pre-create all 11 standard spool subdirs."""
    expected = (
        "pending",
        "running",
        "done",
        "cancel",
        "logs",
        "watchers",
        "gangs",
        "history",
        "lease-logs",
        "_stage",
        "_compute",
    )
    assert SPOOL_STANDARD_SUBDIRS == expected
    assert len(SPOOL_STANDARD_SUBDIRS) == 11

    # 1. Brand-new cold spool via stage_compute_runtime.
    cold_spool = tmp_path / "cold-stage-spool"
    assert not cold_spool.exists()
    compute_dir = stage_compute_runtime(cold_spool)
    assert compute_dir == cold_spool / "_compute"
    for subdir in expected:
        assert (cold_spool / subdir).is_dir(), f"missing standard subdir after stage: {subdir}"

    # 2. Brand-new cold spool via install_session_scripts (both self_contained_spool=True and False).
    site_dict = _sample_site_dict(tmp_path)
    for sc_flag, name in ((True, "install-sc-true"), (False, "install-sc-false")):
        target = tmp_path / name
        assert not target.exists()
        installed = install_session_scripts(
            site_dict,
            "dev-vr200",
            out_dir=target,
            self_contained_spool=sc_flag,
        )
        assert installed["entry"].is_file()
        assert installed["env"].is_file()
        for subdir in expected:
            assert (target / subdir).is_dir(), (
                f"missing standard subdir after install (self_contained={sc_flag}): {subdir}"
            )


def test_staged_scheduler_elastic_pool_handover_prevents_parallel_self_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify elastic pool handover semantics across parallel 1N/4N leases, expiry, and opt-out."""
    import importlib.util

    assert ENV_ELASTIC_POOL == "PERFOPT_ELASTIC_POOL"

    spool = tmp_path / "spool-elastic"
    compute_dir = stage_compute_runtime(spool)
    spec = importlib.util.spec_from_file_location(
        "perfopt_staged_scheduler_elastic_test", compute_dir / "scheduler.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    saved_path = list(sys.path)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved_path

    now = [10_000.0]
    ends_old = now[0] + 12_000.0
    ends_new = now[0] + 14_400.0
    handover_lead_s = 900.0

    watcher_old = mod.PerfOptScheduler(
        spool,
        mod.SchedulerConfig(
            devices=("0", "1", "2", "3"),
            session="bench",
            ends_at=ends_old,
            handover_lead_s=handover_lead_s,
        ),
        clock=lambda: now[0],
        environ={
            "SLURM_JOB_ID": "8001",
            "SLURM_JOB_NUM_NODES": "1",
            "PERFOPT_IDLE_EXIT_S": "0",
        },
        watcher_id="node1n-8001",
    )
    watcher_old.device_memory_mib = lambda: None  # type: ignore[method-assign]

    watcher_new = mod.PerfOptScheduler(
        spool,
        mod.SchedulerConfig(
            devices=("0", "1", "2", "3"),
            session="bench",
            ends_at=ends_new,
            handover_lead_s=handover_lead_s,
        ),
        clock=lambda: now[0],
        environ={
            "SLURM_JOB_ID": "8002",
            "SLURM_JOB_NUM_NODES": "4",
            "SLURM_NODEID": "0",
            "PERFOPT_IDLE_EXIT_S": "0",
        },
        watcher_id="node4n-0-8002",
    )
    watcher_new.device_memory_mib = lambda: None  # type: ignore[method-assign]

    def _refresh_4n_peers(ts: float) -> None:
        watcher_new.heartbeat()
        for idx in (1, 2, 3):
            (spool / "watchers" / f"node4n-{idx}-8002.json").write_text(
                json.dumps(
                    {
                        "watcher": f"node4n-{idx}-8002",
                        "host": f"node4n-{idx}",
                        "pid": 2000 + idx,
                        "slurm_job": "8002",
                        "lead": False,
                        "alive_epoch": ts - 1.0,
                        "ends_at_epoch": ends_new,
                        "devices": ["0", "1", "2", "3"],
                        "free": ["0", "1", "2", "3"],
                        "quarantined": [],
                        "running": [],
                    }
                ),
                encoding="utf-8",
            )

    _refresh_4n_peers(now[0])

    # 1. Parallel 1N watcher (remaining 12000s > 900s) alongside newer 4N watcher (14400s):
    #    must clear any residual handover, never set successor, admit 1N work, and not self-exit.
    watcher_old.handover = {"since": "2026-01-01T00:00:00Z", "successor": "stale-peer"}
    (spool / "pending" / "job-1n.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all wall=1800\nexit 0\n", encoding="utf-8"
    )
    watcher_new.tick()
    assert "job-1n" not in watcher_new.jobs

    watcher_old.tick()
    assert watcher_old.handover == {}
    old_snap = json.loads((spool / "watchers" / "node1n-8001.json").read_text(encoding="utf-8"))
    assert old_snap["handover"] is None
    assert "job-1n" in watcher_old.jobs

    for job in list(watcher_old.jobs.values()):
        job.proc.wait(timeout=5.0)
    now[0] += 5.0
    _refresh_4n_peers(now[0])
    watcher_old.tick()
    assert not watcher_old.jobs
    assert (spool / "done" / "job-1n.rc").read_text(encoding="utf-8").strip() == "0"
    assert watcher_old.handover == {}

    class _StopServeLoop(Exception):
        pass

    def _run_serve_three_passes(sched: object) -> None:
        serve_sleeps = 0

        def _stop_after_three_passes(_seconds: float) -> None:
            nonlocal serve_sleeps
            serve_sleeps += 1
            if serve_sleeps >= 3:
                raise _StopServeLoop

        with monkeypatch.context() as mp:
            mp.setattr(mod.time, "sleep", _stop_after_three_passes)
            with pytest.raises(_StopServeLoop):
                sched.serve()  # type: ignore[attr-defined]
        assert serve_sleeps == 3

    _run_serve_three_passes(watcher_old)
    assert watcher_old.handover == {}
    assert (spool / "watchers" / "node1n-8001.json").is_file()

    # 2. Near expiry (remaining 600s < handover_lead=900s): sets handover={"since": ...} without
    #    successor, rejects wall=3600s long job, admits wall=120s short job, and stays alive.
    now[0] = ends_old - 600.0
    _refresh_4n_peers(now[0])
    (spool / "pending" / "long-job.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all wall=3600\nexit 0\n", encoding="utf-8"
    )
    (spool / "pending" / "short-job.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all wall=120\nexit 0\n", encoding="utf-8"
    )
    watcher_old.tick()
    assert set(watcher_old.handover.keys()) == {"since"}
    assert "successor" not in watcher_old.handover
    since_first = watcher_old.handover["since"]
    near_snap = json.loads((spool / "watchers" / "node1n-8001.json").read_text(encoding="utf-8"))
    assert near_snap["handover"] == {"since": since_first}
    assert "long-job" not in watcher_old.jobs
    assert "too soon" in watcher_old.pending_reasons.get("long-job", "")
    assert "handing over to" not in watcher_old.pending_reasons.get("long-job", "")
    assert "short-job" in watcher_old.jobs

    for job in list(watcher_old.jobs.values()):
        job.proc.wait(timeout=5.0)
    now[0] += 5.0
    _refresh_4n_peers(now[0])
    watcher_old.handover["successor"] = "injected-peer"
    watcher_old.tick()
    assert not watcher_old.jobs
    assert (spool / "done" / "short-job.rc").read_text(encoding="utf-8").strip() == "0"
    assert watcher_old.handover == {"since": since_first}

    _run_serve_three_passes(watcher_old)
    assert watcher_old.handover == {"since": since_first}

    # 3. Explicit PERFOPT_ELASTIC_POOL=0 falls back to single-lease successor handover behavior.
    spool_legacy = tmp_path / "spool-legacy"
    spool_legacy.mkdir()
    now_legacy = [20_000.0]
    legacy_old = mod.PerfOptScheduler(
        spool_legacy,
        mod.SchedulerConfig(
            devices=("0", "1", "2", "3"),
            session="bench",
            ends_at=now_legacy[0] + 12_000.0,
            handover_lead_s=900.0,
        ),
        clock=lambda: now_legacy[0],
        environ={
            "SLURM_JOB_ID": "9001",
            "SLURM_JOB_NUM_NODES": "1",
            "PERFOPT_ELASTIC_POOL": "0",
            "PERFOPT_IDLE_EXIT_S": "0",
        },
        watcher_id="legacy-old-9001",
    )
    legacy_old.device_memory_mib = lambda: None  # type: ignore[method-assign]

    legacy_new = mod.PerfOptScheduler(
        spool_legacy,
        mod.SchedulerConfig(
            devices=("0", "1", "2", "3"),
            session="bench",
            ends_at=now_legacy[0] + 14_400.0,
            handover_lead_s=900.0,
        ),
        clock=lambda: now_legacy[0],
        environ={
            "SLURM_JOB_ID": "9002",
            "SLURM_JOB_NUM_NODES": "1",
            "PERFOPT_ELASTIC_POOL": "0",
            "PERFOPT_IDLE_EXIT_S": "0",
        },
        watcher_id="legacy-new-9002",
    )
    legacy_new.device_memory_mib = lambda: None  # type: ignore[method-assign]
    legacy_new.heartbeat()

    (spool_legacy / "pending" / "legacy-job.sh").write_text(
        "#!/bin/bash\n#spool: gpus=all wall=120\nexit 0\n", encoding="utf-8"
    )
    legacy_old.tick()
    assert legacy_old.handover.get("successor") == "legacy-new-9002"
    assert "legacy-job" not in legacy_old.jobs
    assert legacy_old.pending_reasons.get("legacy-job") == (
        "this session is handing over to legacy-new-9002"
    )
    assert legacy_old.serve() == 0
    assert not (spool_legacy / "watchers" / "legacy-old-9001.json").exists()


def _load_staged_scheduler_module(spool: Path, module_name: str):
    import importlib.util

    compute_dir = stage_compute_runtime(spool)
    spec = importlib.util.spec_from_file_location(module_name, compute_dir / "scheduler.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    saved_path = list(sys.path)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved_path
    return mod


def _make_multinode_lease_watchers(
    mod: object,
    spool: Path,
    *,
    slurm_job: str,
    hosts: tuple[str, ...],
    extra_env: dict[str, str] | None = None,
) -> list[object]:
    watchers: list[object] = []
    for idx, host in enumerate(hosts):
        env = {
            "SLURM_JOB_ID": slurm_job,
            "SLURM_JOB_NUM_NODES": str(len(hosts)),
            "SLURM_NODEID": str(idx),
            "PERFOPT_IDLE_EXIT_S": "0",
        }
        if extra_env:
            env.update(extra_env)
        sched = mod.PerfOptScheduler(  # type: ignore[attr-defined]
            spool,
            mod.SchedulerConfig(  # type: ignore[attr-defined]
                devices=("0", "1", "2", "3"),
                session="bench",
                leftover_grace_s=0.0,
            ),
            environ=env,
            watcher_id=f"{host}-{slurm_job}",
        )
        sched.host = host
        sched.device_memory_mib = lambda: None
        sched.heartbeat()
        watchers.append(sched)
    return watchers


def test_staged_scheduler_multilease_parallel_gang_isolation_and_intra_lease_mutex(
    tmp_path: Path,
) -> None:
    """Three independent multi-node leases run gang jobs in parallel while each lease stays mutex."""
    spool = tmp_path / "spool-multilease-gang"
    mod = _load_staged_scheduler_module(spool, "perfopt_staged_multilease_gang_test")

    lease_a = _make_multinode_lease_watchers(mod, spool, slurm_job="1001", hosts=("h1", "h2", "h3"))
    lease_b = _make_multinode_lease_watchers(mod, spool, slurm_job="1002", hosts=("h4", "h5", "h6"))
    lease_c = _make_multinode_lease_watchers(mod, spool, slurm_job="1003", hosts=("h7", "h8"))
    all_watchers = [*lease_a, *lease_b, *lease_c]

    release_gate = tmp_path / "release.gate"
    blocking_body = f'while [ ! -f "{release_gate}" ]; do sleep 0.02; done\nexit 0\n'
    for name, nodes in (("gang-3n-a", 3), ("gang-3n-b", 3), ("gang-2n-c", 2)):
        (spool / "pending" / f"{name}.sh").write_text(
            f"#!/bin/bash\n#spool: nodes={nodes} wall=60\n{blocking_body}",
            encoding="utf-8",
        )

    def _lease_running_gangs(lease_watchers: list[object]) -> set[str]:
        names: set[str] = set()
        for watcher in lease_watchers:
            for job in watcher.jobs.values():  # type: ignore[attr-defined]
                if job.gang:
                    names.add(str(job.gang["name"]))
        return names

    def _lease_node_count(lease_watchers: list[object], gang_name: str) -> int:
        return sum(
            1
            for watcher in lease_watchers
            if any(
                job.gang and job.gang.get("name") == gang_name
                for job in watcher.jobs.values()  # type: ignore[attr-defined]
            )
        )

    try:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            for watcher in all_watchers:
                watcher.tick()  # type: ignore[attr-defined]
                for reason in watcher.pending_reasons.values():  # type: ignore[attr-defined]
                    assert "holds this session's nodes" not in reason
            if (
                len(_lease_running_gangs(lease_a)) == 1
                and len(_lease_running_gangs(lease_b)) == 1
                and len(_lease_running_gangs(lease_c)) == 1
                and all(
                    _lease_node_count(lease, next(iter(_lease_running_gangs(lease)))) == len(lease)
                    for lease in (lease_a, lease_b, lease_c)
                )
            ):
                break
            time.sleep(0.02)
        else:
            raise AssertionError(
                "3 leases did not run gang jobs in parallel; "
                f"a={_lease_running_gangs(lease_a)}, "
                f"b={_lease_running_gangs(lease_b)}, "
                f"c={_lease_running_gangs(lease_c)}, "
                f"reasons={[w.pending_reasons for w in all_watchers]}"  # type: ignore[attr-defined]
            )

        a_job = next(iter(_lease_running_gangs(lease_a)))
        b_job = next(iter(_lease_running_gangs(lease_b)))
        c_job = next(iter(_lease_running_gangs(lease_c)))
        assert {a_job, b_job} == {"gang-3n-a", "gang-3n-b"}
        assert c_job == "gang-2n-c"
        assert _lease_node_count(lease_a, a_job) == 3
        assert _lease_node_count(lease_b, b_job) == 3
        assert _lease_node_count(lease_c, c_job) == 2

        # Each formed gang record tags both slurm_job and allocation with its owning lease.
        for job_name, expected_slurm in ((a_job, "1001"), (b_job, "1002"), (c_job, "1003")):
            rec = json.loads((spool / "gangs" / job_name / "record.json").read_text("utf-8"))
            assert rec["slurm_job"] == expected_slurm
            assert rec["allocation"] == expected_slurm

        # Control check: same slurm_job ("1001") MUST NOT run a second overlapping gang job.
        (spool / "pending" / "gang-3n-extra.sh").write_text(
            "#!/bin/bash\n#spool: nodes=3 wall=60\nexit 0\n",
            encoding="utf-8",
        )
        for _ in range(3):
            for watcher in all_watchers:
                watcher.tick()  # type: ignore[attr-defined]
        assert not (spool / "gangs" / "gang-3n-extra").exists()
        assert (spool / "pending" / "gang-3n-extra.sh").is_file()
        assert _lease_running_gangs(lease_a) == {a_job}
        for watcher in lease_a:
            reason = watcher.pending_reasons.get("gang-3n-extra", "")  # type: ignore[attr-defined]
            assert f"the multi-node job {a_job} holds this lease's nodes" in reason
            assert "holds this session's nodes" not in reason

        # Release the 3 concurrent gang jobs -> all complete rc=0 and gang-3n-extra then runs.
        release_gate.write_text("go\n", encoding="utf-8")
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            for watcher in all_watchers:
                watcher.tick()  # type: ignore[attr-defined]
            if all(
                (spool / "done" / f"{name}.rc").is_file()
                for name in ("gang-3n-a", "gang-3n-b", "gang-2n-c", "gang-3n-extra")
            ) and all(not w.jobs for w in all_watchers):  # type: ignore[attr-defined]
                break
            time.sleep(0.02)
        else:
            raise AssertionError("gang jobs did not complete cleanly after release")

        for name in ("gang-3n-a", "gang-3n-b", "gang-2n-c", "gang-3n-extra"):
            assert (spool / "done" / f"{name}.rc").read_text("utf-8").strip() == "0"
    finally:
        release_gate.write_text("go\n", encoding="utf-8")
        for watcher in all_watchers:
            for job in list(watcher.jobs.values()):  # type: ignore[attr-defined]
                if job.proc.poll() is None:
                    job.proc.terminate()
                    try:
                        job.proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        job.proc.kill()

    # Intra-lease mutex also holds on a 4N lease (with PERFOPT_ALLOW_UNDERSIZED_GANG=1 opt-in):
    # idle nodes n3/n4 of slurm_job=2001 must NOT launch a second 2N gang while n1/n2 run one.
    spool_4n = tmp_path / "spool-4n-mutex"
    stage_compute_runtime(spool_4n)
    lease_4n = _make_multinode_lease_watchers(
        mod,
        spool_4n,
        slurm_job="2001",
        hosts=("n1", "n2", "n3", "n4"),
        extra_env={ENV_ALLOW_UNDERSIZED_GANG: "1"},
    )
    gate_4n = tmp_path / "release-4n.gate"
    (spool_4n / "pending" / "gang-2n-one.sh").write_text(
        f'#!/bin/bash\n#spool: nodes=2 wall=60\nwhile [ ! -f "{gate_4n}" ]; do sleep 0.02; done\n',
        encoding="utf-8",
    )
    try:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            for watcher in lease_4n:
                watcher.tick()  # type: ignore[attr-defined]
            if _lease_node_count(lease_4n, "gang-2n-one") == 2:
                break
            time.sleep(0.02)
        assert _lease_node_count(lease_4n, "gang-2n-one") == 2

        (spool_4n / "pending" / "gang-2n-two.sh").write_text(
            "#!/bin/bash\n#spool: nodes=2 wall=60\nexit 0\n", encoding="utf-8"
        )
        for _ in range(3):
            for watcher in lease_4n:
                watcher.tick()  # type: ignore[attr-defined]
        assert not (spool_4n / "gangs" / "gang-2n-two").exists()
        assert (spool_4n / "pending" / "gang-2n-two.sh").is_file()
        # Even the 2 idle nodes (n3, n4) in slurm_job=2001 enforce intra-lease mutex.
        for idle_watcher in lease_4n[2:]:
            assert not idle_watcher.jobs  # type: ignore[attr-defined]
            assert (
                "the multi-node job gang-2n-one holds this lease's nodes"
                in idle_watcher.pending_reasons.get("gang-2n-two", "")  # type: ignore[attr-defined]
            )
    finally:
        gate_4n.write_text("go\n", encoding="utf-8")
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            for watcher in lease_4n:
                watcher.tick()  # type: ignore[attr-defined]
            if (
                all(not w.jobs for w in lease_4n)
                and (spool_4n / "done" / "gang-2n-two.rc").is_file()
            ):  # type: ignore[attr-defined]
                break
            time.sleep(0.02)
        for watcher in lease_4n:
            for job in list(watcher.jobs.values()):  # type: ignore[attr-defined]
                if job.proc.poll() is None:
                    job.proc.kill()
        assert (spool_4n / "done" / "gang-2n-one.rc").read_text("utf-8").strip() == "0"
        assert (spool_4n / "done" / "gang-2n-two.rc").read_text("utf-8").strip() == "0"


def test_staged_scheduler_multilease_gang_hol_skip_race_and_legacy_fallback(
    tmp_path: Path,
) -> None:
    """Verify head-of-line skip, live-watcher fallback, atomic race, and PERFOPT_ELASTIC_POOL=0."""
    import threading

    spool = tmp_path / "spool-hol-race"
    mod = _load_staged_scheduler_module(spool, "perfopt_staged_hol_race_test")

    lease_a = _make_multinode_lease_watchers(mod, spool, slurm_job="1001", hosts=("h1", "h2", "h3"))
    lease_b = _make_multinode_lease_watchers(mod, spool, slurm_job="1002", hosts=("h4", "h5", "h6"))

    # 1. Head-of-line non-blocking: Lease A forms gang-1 (still draining in pending/),
    #    and Lease B immediately skips gang-1 and forms gang-2 in a SINGLE tick.
    (spool / "pending" / "gang-1.sh").write_text(
        "#!/bin/bash\n#spool: nodes=3 wall=60\nexit 0\n", encoding="utf-8"
    )
    (spool / "pending" / "gang-2.sh").write_text(
        "#!/bin/bash\n#spool: nodes=3 wall=60\nexit 0\n", encoding="utf-8"
    )
    lease_a[0].tick()  # type: ignore[attr-defined]
    assert (spool / "gangs" / "gang-1" / "record.json").is_file()
    assert (spool / "pending" / "gang-1.sh").is_file()  # still draining

    lease_b[0].tick()  # type: ignore[attr-defined]
    assert (spool / "gangs" / "gang-2" / "record.json").is_file()
    rec_1 = json.loads((spool / "gangs" / "gang-1" / "record.json").read_text("utf-8"))
    rec_2 = json.loads((spool / "gangs" / "gang-2" / "record.json").read_text("utf-8"))
    assert rec_1["slurm_job"] == "1001"
    assert rec_2["slurm_job"] == "1002"
    assert "holds this session's nodes" not in lease_b[0].pending_reasons.get("gang-2", "")  # type: ignore[attr-defined]

    # 2. Legacy record without slurm_job/allocation resolves via live_watchers + zombie cleanup.
    spool_rev = tmp_path / "spool-reverse-lookup"
    stage_compute_runtime(spool_rev)
    rev_a = _make_multinode_lease_watchers(
        mod, spool_rev, slurm_job="1001", hosts=("h1", "h2", "h3")
    )
    rev_b = _make_multinode_lease_watchers(
        mod, spool_rev, slurm_job="1002", hosts=("h4", "h5", "h6")
    )
    (spool_rev / "gangs" / "legacy-live").mkdir(parents=True)
    (spool_rev / "gangs" / "legacy-live" / "record.json").write_text(
        json.dumps(
            {
                "name": "legacy-live",
                "leader": "h1-1001",
                "members": ["h1-1001", "h2-1001", "h3-1001"],
                "hosts": ["h1", "h2", "h3"],
            }
        ),
        encoding="utf-8",
    )
    (spool_rev / "gangs" / "zombie-dead").mkdir(parents=True)
    (spool_rev / "gangs" / "zombie-dead" / "record.json").write_text(
        json.dumps({"name": "zombie-dead", "leader": "ghost-9999", "slurm_job": "9999"}),
        encoding="utf-8",
    )
    (spool_rev / "pending" / "gang-next.sh").write_text(
        "#!/bin/bash\n#spool: nodes=3 wall=60\nexit 0\n", encoding="utf-8"
    )
    # Lease A (1001) is still blocked by legacy-live via live_watchers reverse lookup.
    rev_a[1].tick()  # type: ignore[attr-defined]
    assert not (spool_rev / "gangs" / "gang-next").exists()
    assert not (spool_rev / "gangs" / "zombie-dead").exists()
    assert "legacy-live holds this lease's nodes" in rev_a[1].pending_reasons.get("gang-next", "")  # type: ignore[attr-defined]

    # Lease B (1002) resolves legacy-live -> slurm_job 1001, ignores it, and forms gang-next.
    rev_b[0].tick()  # type: ignore[attr-defined]
    rec_next = json.loads((spool_rev / "gangs" / "gang-next" / "record.json").read_text("utf-8"))
    assert rec_next["slurm_job"] == "1002"
    assert rec_next["leader"] == "h4-1002"

    # 3. Concurrent atomic race: Lease A & Lease B race on the same pending gang-race-a
    #    with gang-race-b queued behind it -> distinct leases win without corruption.
    spool_race = tmp_path / "spool-atomic-race"
    stage_compute_runtime(spool_race)
    race_a = _make_multinode_lease_watchers(
        mod, spool_race, slurm_job="1001", hosts=("h1", "h2", "h3")
    )
    race_b = _make_multinode_lease_watchers(
        mod, spool_race, slurm_job="1002", hosts=("h4", "h5", "h6")
    )
    for name in ("gang-race-a", "gang-race-b"):
        (spool_race / "pending" / f"{name}.sh").write_text(
            "#!/bin/bash\n#spool: nodes=3 wall=60\nexit 0\n", encoding="utf-8"
        )
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def _race_tick(watcher: object) -> None:
        try:
            barrier.wait(timeout=5.0)
            watcher.tick()  # type: ignore[attr-defined]
            watcher.tick()  # type: ignore[attr-defined]
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=_race_tick, args=(race_a[0],)),
        threading.Thread(target=_race_tick, args=(race_b[0],)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert not errors
    rec_ra = json.loads((spool_race / "gangs" / "gang-race-a" / "record.json").read_text("utf-8"))
    rec_rb = json.loads((spool_race / "gangs" / "gang-race-b" / "record.json").read_text("utf-8"))
    assert {rec_ra["slurm_job"], rec_rb["slurm_job"]} == {"1001", "1002"}

    # 4. PERFOPT_ELASTIC_POOL=0 falls back to _base_scheduler single-lease global lock.
    spool_off = tmp_path / "spool-elastic-off"
    stage_compute_runtime(spool_off)
    off_a = _make_multinode_lease_watchers(
        mod,
        spool_off,
        slurm_job="3001",
        hosts=("h1", "h2"),
        extra_env={"PERFOPT_ELASTIC_POOL": "0"},
    )
    off_b = _make_multinode_lease_watchers(
        mod,
        spool_off,
        slurm_job="3002",
        hosts=("h3", "h4"),
        extra_env={"PERFOPT_ELASTIC_POOL": "0"},
    )
    (spool_off / "gangs" / "existing-gang").mkdir(parents=True)
    (spool_off / "gangs" / "existing-gang" / "record.json").write_text(
        json.dumps(
            {
                "name": "existing-gang",
                "leader": "h1-3001",
                "allocation": "3001",
                "slurm_job": "3001",
                "members": ["h1-3001", "h2-3001"],
                "hosts": ["h1", "h2"],
            }
        ),
        encoding="utf-8",
    )
    (spool_off / "pending" / "second-gang.sh").write_text(
        "#!/bin/bash\n#spool: nodes=2 wall=60\nexit 0\n", encoding="utf-8"
    )
    off_b[0].tick()  # type: ignore[attr-defined]
    assert not (spool_off / "gangs" / "second-gang").exists()
    assert (
        "the multi-node job existing-gang holds this session's nodes"
        in off_b[0].pending_reasons.get("second-gang", "")  # type: ignore[attr-defined]
    )
    del off_a

    # 5. Idle 3N lease strictly skips a 2N gang by default (exact-size match) so the idle 2N
    #    lease claims it cleanly; with PERFOPT_ALLOW_UNDERSIZED_GANG=1 it falls back to yielding.
    spool_yield = tmp_path / "spool-gang-yield"
    stage_compute_runtime(spool_yield)
    yield_3n = _make_multinode_lease_watchers(
        mod, spool_yield, slurm_job="4001", hosts=("h1", "h2", "h3")
    )
    yield_2n = _make_multinode_lease_watchers(
        mod, spool_yield, slurm_job="4002", hosts=("h4", "h5")
    )
    (spool_yield / "pending" / "only-2n.sh").write_text(
        "#!/bin/bash\n#spool: nodes=2 wall=60\nexit 0\n", encoding="utf-8"
    )
    yield_3n[0].tick()  # type: ignore[attr-defined]
    assert not (spool_yield / "gangs" / "only-2n").exists()
    assert (
        "exact-size gang match required: 3-node lease skips 2-node gang only-2n "
        "to prevent idle-node kill" in yield_3n[0].pending_reasons.get("only-2n", "")  # type: ignore[attr-defined]
    )
    yield_2n[0].tick()  # type: ignore[attr-defined]
    rec_y = json.loads((spool_yield / "gangs" / "only-2n" / "record.json").read_text("utf-8"))
    assert rec_y["slurm_job"] == "4002"
    assert rec_y["leader"] == "h4-4002"

    spool_yield_opt = tmp_path / "spool-gang-yield-optin"
    stage_compute_runtime(spool_yield_opt)
    yield_3n_opt = _make_multinode_lease_watchers(
        mod,
        spool_yield_opt,
        slurm_job="4003",
        hosts=("h1", "h2", "h3"),
        extra_env={ENV_ALLOW_UNDERSIZED_GANG: "1"},
    )
    _make_multinode_lease_watchers(mod, spool_yield_opt, slurm_job="4004", hosts=("h4", "h5"))
    (spool_yield_opt / "pending" / "only-2n-opt.sh").write_text(
        "#!/bin/bash\n#spool: nodes=2 wall=60\nexit 0\n", encoding="utf-8"
    )
    yield_3n_opt[0].tick()  # type: ignore[attr-defined]
    assert not (spool_yield_opt / "gangs" / "only-2n-opt").exists()
    assert (
        "yielding 2-node gang only-2n-opt to idle 2-node lease 4004"
        in yield_3n_opt[0].pending_reasons.get("only-2n-opt", "")  # type: ignore[attr-defined]
    )


def test_staged_scheduler_idle_hot_reload_via_execv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Staged scheduler.py hot-reloads in place via os.execv only when idle and disk code is valid."""
    import importlib.util

    assert ENV_DISABLE_SELF_RELOAD == "PERFOPT_DISABLE_SELF_RELOAD"

    spool = tmp_path / "spool-hot-reload"
    compute_dir = stage_compute_runtime(spool)
    sched_path = compute_dir / "scheduler.py"
    base_path = compute_dir / "_base_scheduler.py"
    orig_sched_text = sched_path.read_text(encoding="utf-8")
    orig_base_text = base_path.read_text(encoding="utf-8")

    module_name = f"perfopt_staged_hot_reload_{tmp_path.name.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(module_name, sched_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(module_name, None)

    assert len(mod._STARTUP_CODE_SHA) == 64

    class _StopServe(BaseException):
        pass

    class _ExecvInvoked(BaseException):
        pass

    now = [1000.0]

    def _make_sched(extra_env: dict[str, str] | None = None) -> object:
        env = {"SLURM_JOB_ID": "9001", "SLURM_JOB_NUM_NODES": "1", "PERFOPT_IDLE_EXIT_S": "0"}
        if extra_env:
            env.update(extra_env)
        cfg = mod.SchedulerConfig(devices=("0", "1", "2", "3"), session="bench")
        sched = mod.PerfOptScheduler(
            spool,
            cfg,
            clock=lambda: now[0],
            environ=env,
            watcher_id="node0-9001",
        )
        sched.device_memory_mib = lambda: None  # type: ignore[method-assign]
        return sched

    execv_calls: list[tuple[str, list[str]]] = []

    def _fake_execv(executable: str, argv: list[str]) -> None:
        execv_calls.append((executable, list(argv)))
        raise _ExecvInvoked()

    def _stop_after_one_tick(_seconds: float) -> None:
        raise _StopServe()

    fake_argv = [str(sched_path), "watch", str(spool), "--gpus", "4", "--session", "bench"]
    monkeypatch.setattr(mod.os, "execv", _fake_execv)
    monkeypatch.setattr(mod.time, "sleep", _stop_after_one_tick)
    monkeypatch.setattr(mod.sys, "argv", fake_argv)

    # 1. No code change on disk -> serve() does not trigger execv.
    sched = _make_sched()
    with pytest.raises(_StopServe):
        sched.serve()  # type: ignore[attr-defined]
    assert execv_calls == []

    # 2. Updated valid scheduler.py on disk, BUT self.jobs is non-empty -> NEVER interrupts!
    updated_sched_text = orig_sched_text + "\n# hot-reload revision 2\n"
    sched_path.write_text(updated_sched_text, encoding="utf-8")
    busy_sched = _make_sched()
    busy_sched.jobs["active-job"] = object()  # type: ignore[attr-defined]
    busy_sched.tick = lambda: None  # type: ignore[attr-defined]
    with pytest.raises(_StopServe):
        busy_sched.serve()  # type: ignore[attr-defined]
    assert execv_calls == []

    # 3. Idle self.jobs == {}, BUT self._reserved_for is non-empty (forming Gang) -> no execv!
    gang_sched = _make_sched()
    gang_sched._reserved_for = "forming-gang"  # type: ignore[attr-defined]
    gang_sched.tick = lambda: None  # type: ignore[attr-defined]
    with pytest.raises(_StopServe):
        gang_sched.serve()  # type: ignore[attr-defined]
    assert execv_calls == []

    # 4. PERFOPT_DISABLE_SELF_RELOAD=1 disables hot-reload even when idle with valid update!
    disabled_sched = _make_sched({"PERFOPT_DISABLE_SELF_RELOAD": "1"})
    with pytest.raises(_StopServe):
        disabled_sched.serve()  # type: ignore[attr-defined]
    assert execv_calls == []

    # 5. Syntax validation intercepts broken / empty scheduler.py and broken _base_scheduler.py!
    sched_path.write_text("def broken(:\n", encoding="utf-8")
    guard_sched = _make_sched()
    with pytest.raises(_StopServe):
        guard_sched.serve()  # type: ignore[attr-defined]
    assert execv_calls == []
    assert "skipping hot-reload for invalid scheduler code" in capsys.readouterr().err

    sched_path.write_text("   \n", encoding="utf-8")
    with pytest.raises(_StopServe):
        guard_sched.serve()  # type: ignore[attr-defined]
    assert execv_calls == []
    assert "scheduler.py is empty" in capsys.readouterr().err

    sched_path.write_text(orig_sched_text, encoding="utf-8")
    base_path.write_text("class Broken(:\n", encoding="utf-8")
    with pytest.raises(_StopServe):
        guard_sched.serve()  # type: ignore[attr-defined]
    assert execv_calls == []
    assert "_base_scheduler.py" in capsys.readouterr().err

    # 6. Restore valid _base_scheduler.py and update scheduler.py -> idle serve() calls os.execv!
    base_path.write_text(orig_base_text, encoding="utf-8")
    sched_path.write_text(updated_sched_text, encoding="utf-8")
    idle_sched = _make_sched()
    with pytest.raises(_ExecvInvoked):
        idle_sched.serve()  # type: ignore[attr-defined]
    assert execv_calls == [(sys.executable, [sys.executable, *fake_argv])]
    status_log = idle_sched.paths.status.read_text(encoding="utf-8")  # type: ignore[attr-defined]
    assert (
        "watcher: detected updated scheduler.py on disk while idle; "
        "hot-reloading in place via execv"
    ) in status_log

    # 7. Updating sibling _base_scheduler.py alone (valid Python) also triggers idle hot-reload!
    execv_calls.clear()
    sched_path.write_text(orig_sched_text, encoding="utf-8")
    base_path.write_text(orig_base_text + "\n# base revision 2\n", encoding="utf-8")
    idle_base_sched = _make_sched()
    with pytest.raises(_ExecvInvoked):
        idle_base_sched.serve()  # type: ignore[attr-defined]
    assert execv_calls == [(sys.executable, [sys.executable, *fake_argv])]


def test_staged_scheduler_elastic_recover_orphans_cross_lease_and_legacy_fallback(
    tmp_path: Path,
) -> None:
    """Elastic pool isolates _recover_orphans per slurm_job; PERFOPT_ELASTIC_POOL=0 falls back."""
    spool = tmp_path / "spool-cross-lease-orphan"
    mod = _load_staged_scheduler_module(spool, "perfopt_staged_cross_lease_orphan_test")
    now = 800_000.0

    # Lease A (1001) has a running job whose watcher heartbeat is aged 500s (clock skew / FS glitch)
    # and a freshly-started running script without running/<name>.json metadata.
    run_sh = spool / "running" / "job-a.sh"
    run_json = spool / "running" / "job-a.json"
    run_sh.write_text("#!/bin/bash\n#spool: gpus=all wall=3600\nexit 0\n", encoding="utf-8")
    run_json.write_text(
        json.dumps(
            {
                "name": "job-a",
                "watcher": "node0-1001",
                "host": "node0",
                "slurm_job": "1001",
                "started": "2026-01-01T00:00:00Z",
                "started_epoch": now - 900.0,
                "token": "tok-a",
            }
        ),
        encoding="utf-8",
    )
    os.utime(run_sh, (now - 900.0, now - 900.0))
    os.utime(run_json, (now - 900.0, now - 900.0))

    stale_watcher_a = spool / "watchers" / "node0-1001.json"
    stale_watcher_a.write_text(
        json.dumps(
            {
                "watcher": "node0-1001",
                "host": "node0",
                "slurm_job": "1001",
                "alive_epoch": now - 500.0,
                "devices": ["0", "1", "2", "3"],
                "free": [],
                "running": [{"name": "job-a", "gpus": "all"}],
            }
        ),
        encoding="utf-8",
    )
    os.utime(stale_watcher_a, (now - 500.0, now - 500.0))

    no_meta_sh = spool / "running" / "job-no-meta.sh"
    no_meta_sh.write_text("#!/bin/bash\n#spool: gpus=all wall=3600\nexit 0\n", encoding="utf-8")
    os.utime(no_meta_sh, (now - 500.0, now - 500.0))

    # Lease B (1002) ticks under default PERFOPT_ELASTIC_POOL=1 -> MUST NOT touch Lease A's jobs!
    lease_b = mod.PerfOptScheduler(
        spool,
        mod.SchedulerConfig(
            devices=("0", "1", "2", "3"),
            session="bench",
            ends_at=now + 60.0,
            handover_lead_s=900.0,
        ),
        clock=lambda: now,
        environ={
            "SLURM_JOB_ID": "1002",
            "SLURM_JOB_NUM_NODES": "1",
            "PERFOPT_IDLE_EXIT_S": "0",
        },
        watcher_id="node0-1002",
    )
    lease_b.device_memory_mib = lambda: None  # type: ignore[method-assign]
    lease_b.tick()

    assert run_sh.is_file()
    assert run_json.is_file()
    assert not (spool / "pending" / "job-a.sh").exists()
    assert not (spool / "done" / "job-a.rc").exists()
    assert mod.reruns_of(run_sh.read_text(encoding="utf-8")) == 0
    assert no_meta_sh.is_file()
    assert not (spool / "done" / "job-no-meta.rc").exists()

    # PERFOPT_ELASTIC_POOL=0 falls back to _base_scheduler single-lease orphan recovery.
    spool_legacy = tmp_path / "spool-legacy-orphan"
    stage_compute_runtime(spool_legacy)
    legacy_sh = spool_legacy / "running" / "job-legacy.sh"
    legacy_json = spool_legacy / "running" / "job-legacy.json"
    legacy_sh.write_text("#!/bin/bash\n#spool: gpus=all wall=3600\nexit 0\n", encoding="utf-8")
    legacy_json.write_text(
        json.dumps(
            {
                "name": "job-legacy",
                "watcher": "node0-1001",
                "host": "node0",
                "slurm_job": "1001",
                "started": "2026-01-01T00:00:00Z",
                "started_epoch": now - 900.0,
            }
        ),
        encoding="utf-8",
    )
    legacy_watcher_a = spool_legacy / "watchers" / "node0-1001.json"
    legacy_watcher_a.write_text(
        json.dumps(
            {
                "watcher": "node0-1001",
                "host": "node0",
                "slurm_job": "1001",
                "alive_epoch": now - 500.0,
                "devices": ["0", "1", "2", "3"],
                "free": [],
                "running": [{"name": "job-legacy", "gpus": "all"}],
            }
        ),
        encoding="utf-8",
    )
    os.utime(legacy_watcher_a, (now - 500.0, now - 500.0))

    lease_b_legacy = mod.PerfOptScheduler(
        spool_legacy,
        mod.SchedulerConfig(
            devices=("0", "1", "2", "3"),
            session="bench",
            ends_at=now + 60.0,
            handover_lead_s=900.0,
        ),
        clock=lambda: now,
        environ={
            "SLURM_JOB_ID": "1002",
            "SLURM_JOB_NUM_NODES": "1",
            "PERFOPT_ELASTIC_POOL": "0",
            "PERFOPT_IDLE_EXIT_S": "0",
        },
        watcher_id="node0-1002",
    )
    lease_b_legacy.device_memory_mib = lambda: None  # type: ignore[method-assign]
    lease_b_legacy.tick()

    assert not legacy_sh.exists()
    requeued_sh = spool_legacy / "pending" / "job-legacy.sh"
    assert requeued_sh.is_file()
    assert mod.reruns_of(requeued_sh.read_text(encoding="utf-8")) == 1


def test_staged_scheduler_same_lease_live_log_and_owner_watcher_protection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same-lease and non-Slurm recovery guard fresh logs, fresh owner mtime, and read errors."""
    spool = tmp_path / "spool-same-lease-live-log"
    mod = _load_staged_scheduler_module(spool, "perfopt_staged_same_lease_log_test")
    now = 850_000.0

    # 1. Same slurm_job="1001" with expired owner watcher, BUT logs/job-live.log is fresh (<600s).
    run_sh = spool / "running" / "job-live.sh"
    run_json = spool / "running" / "job-live.json"
    log_file = spool / "logs" / "job-live.log"
    owner_file = spool / "watchers" / "node0-1001.json"

    run_sh.write_text("#!/bin/bash\n#spool: gpus=all wall=3600\nexit 0\n", encoding="utf-8")
    run_json.write_text(
        json.dumps(
            {
                "name": "job-live",
                "watcher": "node0-1001",
                "host": "node0",
                "slurm_job": "1001",
                "started": "2026-01-01T00:00:00Z",
                "started_epoch": now - 900.0,
            }
        ),
        encoding="utf-8",
    )
    log_file.write_text("iteration 12/100 running\n", encoding="utf-8")
    os.utime(log_file, (now - 30.0, now - 30.0))

    def _write_owner_watcher(alive_epoch: float, mtime: float) -> None:
        owner_file.write_text(
            json.dumps(
                {
                    "watcher": "node0-1001",
                    "host": "node0",
                    "slurm_job": "1001",
                    "alive_epoch": alive_epoch,
                    "devices": ["0", "1", "2", "3"],
                    "free": [],
                    "running": [{"name": "job-live", "gpus": "all"}],
                }
            ),
            encoding="utf-8",
        )
        os.utime(owner_file, (mtime, mtime))

    _write_owner_watcher(alive_epoch=now - 500.0, mtime=now - 500.0)

    peer = mod.PerfOptScheduler(
        spool,
        mod.SchedulerConfig(
            devices=("0", "1", "2", "3"),
            session="bench",
            ends_at=now + 60.0,
            handover_lead_s=900.0,
        ),
        clock=lambda: now,
        environ={
            "SLURM_JOB_ID": "1001",
            "SLURM_JOB_NUM_NODES": "2",
            "SLURM_NODEID": "1",
            "PERFOPT_IDLE_EXIT_S": "0",
        },
        watcher_id="node1-1001",
    )
    peer.device_memory_mib = lambda: None  # type: ignore[method-assign]
    peer.tick()

    assert run_sh.is_file()
    assert not (spool / "pending" / "job-live.sh").exists()
    assert not (spool / "done" / "job-live.rc").exists()

    # 2. Age log beyond 600s, but owner watcher file mtime is fresh despite skewed alive_epoch.
    os.utime(log_file, (now - 700.0, now - 700.0))
    _write_owner_watcher(alive_epoch=now - 500.0, mtime=now - 15.0)
    peer.tick()
    assert run_sh.is_file()
    assert not (spool / "pending" / "job-live.sh").exists()

    # 3. Corrupted owner watcher JSON (ValueError) -> conservatively skip recovery.
    owner_file.write_text("{truncated json", encoding="utf-8")
    os.utime(owner_file, (now - 500.0, now - 500.0))
    peer.tick()
    assert run_sh.is_file()
    assert not (spool / "pending" / "job-live.sh").exists()

    # 4. Transient OSError reading owner watcher JSON -> conservatively skip recovery.
    _write_owner_watcher(alive_epoch=now - 500.0, mtime=now - 500.0)
    orig_read_text = Path.read_text

    def _flaky_read_text(self_path: Path, *args: object, **kwargs: object) -> str:
        if self_path == owner_file:
            raise OSError(errno.EIO, "transient shared-fs error")
        return orig_read_text(self_path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "read_text", _flaky_read_text)
    peer.tick()
    assert run_sh.is_file()
    assert not (spool / "pending" / "job-live.sh").exists()
    monkeypatch.undo()

    # 5. Control: once log >= 600s AND owner watcher is genuinely expired & readable, same-lease recovers.
    peer.tick()
    assert not run_sh.exists()
    requeued = spool / "pending" / "job-live.sh"
    assert requeued.is_file()
    assert mod.reruns_of(requeued.read_text(encoding="utf-8")) == 1

    # 6. Non-Slurm watcher (no SLURM_JOB_ID) also respects live-log protection (<600s).
    spool_noslurm = tmp_path / "spool-noslurm-live-log"
    stage_compute_runtime(spool_noslurm)
    ns_sh = spool_noslurm / "running" / "job-ns-live.sh"
    ns_json = spool_noslurm / "running" / "job-ns-live.json"
    ns_log = spool_noslurm / "logs" / "job-ns-live.log"
    ns_sh.write_text("#!/bin/bash\n#spool: gpus=all wall=3600\nexit 0\n", encoding="utf-8")
    ns_json.write_text(
        json.dumps(
            {
                "name": "job-ns-live",
                "watcher": "local-dead",
                "host": "local0",
                "slurm_job": "unknown",
                "started": "2026-01-01T00:00:00Z",
                "started_epoch": now - 900.0,
            }
        ),
        encoding="utf-8",
    )
    ns_log.write_text("still progressing\n", encoding="utf-8")
    os.utime(ns_log, (now - 10.0, now - 10.0))

    local_sched = mod.PerfOptScheduler(
        spool_noslurm,
        mod.SchedulerConfig(devices=("0", "1", "2", "3"), session="dev"),
        clock=lambda: now,
        environ={"PERFOPT_IDLE_EXIT_S": "0"},
        watcher_id="local-peer",
    )
    local_sched.device_memory_mib = lambda: None  # type: ignore[method-assign]
    local_sched.tick()

    assert ns_sh.is_file()
    assert not (spool_noslurm / "pending" / "job-ns-live.sh").exists()
    assert not (spool_noslurm / "done" / "job-ns-live.rc").exists()


def test_staged_scheduler_duplicate_running_job_admission_guard(tmp_path: Path) -> None:
    """Refuses to launch 1N or gang job when any live watcher already reports it in running[]."""
    spool = tmp_path / "spool-dup-running-guard"
    mod = _load_staged_scheduler_module(spool, "perfopt_staged_dup_running_guard_test")
    now = time.time()

    # 1. 1N job dup-job is already running on live watcher node0-1001 -> Watcher B refuses it,
    #    while still admitting unrelated job other-job without head-of-line blocking.
    live_a = spool / "watchers" / "node0-1001.json"
    live_a.write_text(
        json.dumps(
            {
                "watcher": "node0-1001",
                "host": "node0",
                "slurm_job": "1001",
                "alive_epoch": now - 5.0,
                "devices": ["0", "1", "2", "3"],
                "free": [],
                "running": [{"name": "dup-job", "gpus": "all", "state": "running"}],
            }
        ),
        encoding="utf-8",
    )
    dup_pending = spool / "pending" / "dup-job.sh"
    dup_pending.write_text("#!/bin/bash\n#spool: gpus=all wall=60\nexit 0\n", encoding="utf-8")
    other_pending = spool / "pending" / "other-job.sh"
    other_pending.write_text("#!/bin/bash\n#spool: gpus=all wall=60\nexit 0\n", encoding="utf-8")

    watcher_b = mod.PerfOptScheduler(
        spool,
        mod.SchedulerConfig(
            devices=("0", "1", "2", "3"),
            session="bench",
            leftover_grace_s=0.0,
        ),
        clock=lambda: now,
        environ={
            "SLURM_JOB_ID": "1002",
            "SLURM_JOB_NUM_NODES": "1",
            "PERFOPT_IDLE_EXIT_S": "0",
        },
        watcher_id="node0-1002",
    )
    watcher_b.device_memory_mib = lambda: None  # type: ignore[method-assign]
    try:
        watcher_b.tick()
        assert "dup-job" not in watcher_b.jobs
        assert dup_pending.is_file()
        assert not (spool / "running" / "dup-job.sh").exists()
        assert (
            "job dup-job is already running on another live watcher"
            in watcher_b.pending_reasons.get("dup-job", "")
        )

        # Unrelated other-job was not head-of-line blocked and completes rc=0.
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            watcher_b.tick()
            if (spool / "done" / "other-job.rc").is_file() and not watcher_b.jobs:
                break
            time.sleep(0.02)
        assert (spool / "done" / "other-job.rc").read_text(encoding="utf-8").strip() == "0"
        assert dup_pending.is_file()

        # Once node0-1001 clears dup-job from running[], Watcher B admits and finishes dup-job.
        live_a.write_text(
            json.dumps(
                {
                    "watcher": "node0-1001",
                    "host": "node0",
                    "slurm_job": "1001",
                    "alive_epoch": now - 2.0,
                    "devices": ["0", "1", "2", "3"],
                    "free": ["0", "1", "2", "3"],
                    "running": [],
                }
            ),
            encoding="utf-8",
        )
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            watcher_b.tick()
            if (spool / "done" / "dup-job.rc").is_file() and not watcher_b.jobs:
                break
            time.sleep(0.02)
        assert (spool / "done" / "dup-job.rc").read_text(encoding="utf-8").strip() == "0"
    finally:
        for job in list(watcher_b.jobs.values()):
            if job.proc.poll() is None:
                job.proc.kill()

    # 2. Multi-node Gang job dup-gang is already running as dup-gang.node1 on another live watcher
    #    -> 2N Lease B refuses to form or start dup-gang!
    spool_gang = tmp_path / "spool-dup-gang-guard"
    stage_compute_runtime(spool_gang)
    lease_b_2n = _make_multinode_lease_watchers(
        mod, spool_gang, slurm_job="2002", hosts=("h3", "h4")
    )
    (spool_gang / "watchers" / "h2-2001.json").write_text(
        json.dumps(
            {
                "watcher": "h2-2001",
                "host": "h2",
                "slurm_job": "2001",
                "alive_epoch": time.time() - 3.0,
                "devices": ["0", "1", "2", "3"],
                "free": [],
                "running": [{"name": "dup-gang.node1", "gpus": "all", "state": "running"}],
            }
        ),
        encoding="utf-8",
    )
    dup_gang_pending = spool_gang / "pending" / "dup-gang.sh"
    dup_gang_pending.write_text("#!/bin/bash\n#spool: nodes=2 wall=60\nexit 0\n", encoding="utf-8")

    for _ in range(3):
        for watcher in lease_b_2n:
            watcher.tick()  # type: ignore[attr-defined]
    assert not (spool_gang / "gangs" / "dup-gang").exists()
    assert dup_gang_pending.is_file()
    assert all(not w.jobs for w in lease_b_2n)  # type: ignore[attr-defined]
    assert (
        "job dup-gang is already running on another live watcher"
        in lease_b_2n[0].pending_reasons.get("dup-gang", "")  # type: ignore[attr-defined]
    )


def test_staged_scheduler_exact_size_gang_matching_and_partial_running_1n_fill(
    tmp_path: Path,
) -> None:
    """Enforce exact-size multi-node gang matching without HoL block and partial-running 1N fill."""
    assert ENV_ALLOW_UNDERSIZED_GANG == "PERFOPT_ALLOW_UNDERSIZED_GANG"

    # 1. 4N lease with [3N gang (older), 4N gang (newer)] in pending/ skips 3N gang without
    #    HoL blocking and runs the exact-matching 4N gang across all 4 nodes (0 idle nodes).
    spool = tmp_path / "spool-exact-gang-hol"
    mod = _load_staged_scheduler_module(spool, "perfopt_staged_exact_gang_test")
    lease_4n = _make_multinode_lease_watchers(
        mod, spool, slurm_job="6101", hosts=("n1", "n2", "n3", "n4")
    )
    gang_3n_path = spool / "pending" / "a-gang-3n.sh"
    gang_4n_path = spool / "pending" / "b-gang-4n.sh"
    gang_3n_path.write_text("#!/bin/bash\n#spool: nodes=3 wall=60\nexit 0\n", encoding="utf-8")
    gang_4n_path.write_text("#!/bin/bash\n#spool: nodes=4 wall=60\nexit 0\n", encoding="utf-8")
    t_base = time.time() - 20.0
    os.utime(gang_3n_path, (t_base, t_base))
    os.utime(gang_4n_path, (t_base + 5.0, t_base + 5.0))

    try:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            for watcher in lease_4n:
                watcher.tick()  # type: ignore[attr-defined]
            if (spool / "done" / "b-gang-4n.rc").is_file() and all(
                not w.jobs
                for w in lease_4n  # type: ignore[attr-defined]
            ):
                break
            time.sleep(0.02)
        else:
            raise AssertionError(
                f"4N lease failed to skip 3N gang and finish 4N gang: "
                f"{[w.pending_reasons for w in lease_4n]}"  # type: ignore[attr-defined]
            )

        assert (spool / "done" / "b-gang-4n.rc").read_text(encoding="utf-8").strip() == "0"
        assert gang_3n_path.is_file()
        assert not (spool / "gangs" / "a-gang-3n").exists()
        assert not (spool / "done" / "a-gang-3n.rc").exists()
        assert (
            "exact-size gang match required: 4-node lease skips 3-node gang a-gang-3n "
            "to prevent idle-node kill" in lease_4n[0].pending_reasons.get("a-gang-3n", "")  # type: ignore[attr-defined]
        )

        # 2. 4N lease with ONLY a 3N gang in pending/ strictly refuses to claim it across ticks,
        #    even when only 3 of 4 watchers have booted (SLURM_JOB_NUM_NODES=4).
        for _ in range(3):
            for watcher in lease_4n:
                watcher.tick()  # type: ignore[attr-defined]
        assert gang_3n_path.is_file()
        assert not (spool / "gangs" / "a-gang-3n").exists()
        assert all(not w.jobs for w in lease_4n)  # type: ignore[attr-defined]

        spool_boot = tmp_path / "spool-exact-gang-boot"
        stage_compute_runtime(spool_boot)
        boot_watchers = _make_multinode_lease_watchers(
            mod,
            spool_boot,
            slurm_job="6102",
            hosts=("b1", "b2", "b3"),
            extra_env={"SLURM_JOB_NUM_NODES": "4"},
        )
        (spool_boot / "pending" / "only-3n.sh").write_text(
            "#!/bin/bash\n#spool: nodes=3 wall=60\nexit 0\n", encoding="utf-8"
        )
        for _ in range(2):
            for watcher in boot_watchers:
                watcher.tick()  # type: ignore[attr-defined]
        assert not (spool_boot / "gangs" / "only-3n").exists()
        assert (
            "exact-size gang match required: 4-node lease skips 3-node gang only-3n "
            "to prevent idle-node kill" in boot_watchers[0].pending_reasons.get("only-3n", "")  # type: ignore[attr-defined]
        )

        # 3. Exact-size `reserved for pending gang work`: a 3N gang in pending/ does NOT reserve
        #    an idle 4N lease (4x 1N runs immediately; 1x 1N stays deferred without counting 3N).
        spool_res = tmp_path / "spool-exact-gang-reserve"
        stage_compute_runtime(spool_res)
        res_4n = _make_multinode_lease_watchers(
            mod, spool_res, slurm_job="6103", hosts=("r1", "r2", "r3", "r4")
        )
        (spool_res / "pending" / "gang-3n-other.sh").write_text(
            "#!/bin/bash\n#spool: nodes=3 wall=60\nexit 0\n", encoding="utf-8"
        )
        (spool_res / "pending" / "solo-1n.sh").write_text(
            "#!/bin/bash\n#spool: gpus=4 wall=60\nexit 0\n", encoding="utf-8"
        )
        res_4n[0].tick()  # type: ignore[attr-defined]
        assert not res_4n[0].jobs  # type: ignore[attr-defined]
        assert "defers 1N job solo-1n" in res_4n[0].pending_reasons.get("solo-1n", "")  # type: ignore[attr-defined]
        assert "fitting_gang_nodes" not in res_4n[0].pending_reasons.get("solo-1n", "")  # type: ignore[attr-defined]

        for idx in range(3):
            (spool_res / "pending" / f"extra-1n-{idx}.sh").write_text(
                "#!/bin/bash\n#spool: gpus=4 wall=60\nexit 0\n", encoding="utf-8"
            )
        res_4n[0].tick()  # type: ignore[attr-defined]
        assert len(res_4n[0].jobs) == 1  # type: ignore[attr-defined]
        assert "reserved for pending gang work" not in res_4n[0].pending_reasons.get(  # type: ignore[attr-defined]
            "solo-1n", ""
        )
        for job in list(res_4n[0].jobs.values()):  # type: ignore[attr-defined]
            job.proc.wait(timeout=5.0)
        res_4n[0].tick()  # type: ignore[attr-defined]

        # 3b. Control: an exact-size 4N gang in pending/ DOES reserve an idle 4N lease against 1N jobs.
        spool_res4 = tmp_path / "spool-exact-gang-reserve-4n"
        stage_compute_runtime(spool_res4)
        res4_4n = _make_multinode_lease_watchers(
            mod, spool_res4, slurm_job="6106", hosts=("q1", "q2", "q3", "q4")
        )
        t_res4 = time.time() - 20.0
        for idx in range(4):
            p1n = spool_res4 / "pending" / f"a-job-1n-{idx}.sh"
            p1n.write_text("#!/bin/bash\n#spool: gpus=4 wall=60\nexit 0\n", encoding="utf-8")
            os.utime(p1n, (t_res4, t_res4))
        p4n = spool_res4 / "pending" / "z-gang-4n.sh"
        p4n.write_text("#!/bin/bash\n#spool: nodes=4 wall=60\nexit 0\n", encoding="utf-8")
        os.utime(p4n, (t_res4 + 5.0, t_res4 + 5.0))
        res4_4n[0].tick()  # type: ignore[attr-defined]
        assert not res4_4n[0].jobs  # type: ignore[attr-defined]
        assert "reserved for pending gang work" in res4_4n[0].pending_reasons.get(  # type: ignore[attr-defined]
            "a-job-1n-0", ""
        )
        assert (spool_res4 / "gangs" / "z-gang-4n" / "record.json").is_file()

        # 4. Defense-in-depth: 4N lease already at running_nodes == 3 immediately admits a single
        #    pending full-node 1N job to fill the 4th idle node (no defer!), while still rejecting
        #    sub-node (gpus=1) jobs.
        spool_partial = tmp_path / "spool-partial-3of4"
        stage_compute_runtime(spool_partial)
        t_part = [50_000.0]
        cfg_part = mod.SchedulerConfig(
            devices=("0", "1", "2", "3"),
            session="bench",
            ends_at=t_part[0] + 10_000.0,
            leftover_grace_s=0.0,
        )
        sched_idle_node = mod.PerfOptScheduler(
            spool_partial,
            cfg_part,
            clock=lambda: t_part[0],
            environ={
                "SLURM_JOB_ID": "6104",
                "SLURM_JOB_NUM_NODES": "4",
                "SLURM_NODEID": "0",
                "PERFOPT_IDLE_EXIT_S": "0",
            },
            watcher_id="p0-6104",
        )
        sched_idle_node.device_memory_mib = lambda: None  # type: ignore[method-assign]
        for idx in (1, 2, 3):
            (spool_partial / "watchers" / f"p{idx}-6104.json").write_text(
                json.dumps(
                    {
                        "watcher": f"p{idx}-6104",
                        "host": f"p{idx}",
                        "pid": 2000 + idx,
                        "slurm_job": "6104",
                        "lead": False,
                        "alive_epoch": t_part[0] - 1.0,
                        "ends_at_epoch": t_part[0] + 10_000.0,
                        "devices": ["0", "1", "2", "3"],
                        "free": [],
                        "quarantined": [],
                        "running": [{"name": f"busy-job-{idx}", "gpus": 4}],
                    }
                ),
                encoding="utf-8",
            )
        (spool_partial / "pending" / "sub-1g.sh").write_text(
            "#!/bin/bash\n#spool: gpus=1 wall=60\nexit 0\n", encoding="utf-8"
        )
        (spool_partial / "pending" / "fill-fourth.sh").write_text(
            "#!/bin/bash\n#spool: gpus=4 wall=60\nexit 0\n", encoding="utf-8"
        )
        sched_idle_node.tick()
        assert "sub-1g" not in sched_idle_node.jobs
        assert "rejects sub-node job" in sched_idle_node.pending_reasons.get("sub-1g", "")
        assert "fill-fourth" in sched_idle_node.jobs
        for job in list(sched_idle_node.jobs.values()):
            job.proc.wait(timeout=5.0)
        t_part[0] += 2.0
        sched_idle_node.tick()
        assert (spool_partial / "done" / "fill-fourth.rc").read_text(
            encoding="utf-8"
        ).strip() == "0"

        # 5. Explicit opt-in escape hatch: PERFOPT_ELASTIC_POOL=0 allows 4N lease to claim 3N gang.
        spool_legacy = tmp_path / "spool-exact-gang-legacy-off"
        stage_compute_runtime(spool_legacy)
        legacy_4n = _make_multinode_lease_watchers(
            mod,
            spool_legacy,
            slurm_job="6105",
            hosts=("l1", "l2", "l3", "l4"),
            extra_env={ENV_ELASTIC_POOL: "0"},
        )
        (spool_legacy / "pending" / "legacy-3n.sh").write_text(
            "#!/bin/bash\n#spool: nodes=3 wall=60\nexit 0\n", encoding="utf-8"
        )
        legacy_4n[0].tick()  # type: ignore[attr-defined]
        assert (spool_legacy / "gangs" / "legacy-3n" / "record.json").is_file()
    finally:
        for watcher in lease_4n:
            for job in list(watcher.jobs.values()):  # type: ignore[attr-defined]
                if job.proc.poll() is None:
                    job.proc.kill()
