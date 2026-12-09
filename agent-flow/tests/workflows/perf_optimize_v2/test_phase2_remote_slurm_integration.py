# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Phase 2 integration tests uniting workflow + spool/runner/lease + remote Slurm config."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

from agent_flow.workflows.perf_optimize_v2.execution.lease_bridge import (
    CommandOutput,
    LeaseSpec,
    render_slurm_lease_sbatch,
    run_access_preflight,
)
from agent_flow.workflows.perf_optimize_v2.execution.remote_spool import (
    MountedSharedSpoolExecutor,
    RemoteSpoolConfig,
    _resolve_job_wall_s,
)
from agent_flow.workflows.perf_optimize_v2.execution.runner_bootstrap import (
    REQUIRED_RUNNER_SCRIPTS,
    validate_runner_dir,
)
from agent_flow.workflows.perf_optimize_v2.execution.spool_adapter import (
    describe_compute_environment,
    render_session_scripts,
)
from agent_flow.workflows.perf_optimize_v2.run.workflow import PerfOptimizeV2Workflow
from agent_flow.workflows.perf_optimize_v2.spec.task_schema import load_and_validate_task_yaml


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _bash_syntax_ok(script_text: str, tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_text(script_text, encoding="utf-8")
    done = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True, check=False)
    assert done.returncode == 0, f"bash -n failed for {name}: {done.stderr}"


def test_phase2_remote_slurm_end_to_end_preflight_runner_spool_and_lease(
    tmp_path: Path,
) -> None:
    """Verify full workflow + spool/runner/lease wiring for a remote Slurm node-local setup."""
    repo = tmp_path / "trtllm"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Perf Tester")
    _git(repo, "config", "user.email", "perf@example.com")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "README.md").write_text("remote slurm smoke\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-s", "-m", "init")

    spool_bench = tmp_path / "spools" / "bench"
    spool_dev = tmp_path / "spools" / "dev"
    site_path = tmp_path / "site.cluster-a.yaml"
    site_path.write_text(
        yaml.safe_dump(
            {
                "trtllm_repo_path": str(repo),
                "device": {
                    "arch": "sm_100",
                    "gpu_name": "B200",
                    "gpu_memory_gib": 192,
                    "gpus_per_node": 4,
                    "interconnect": "nvlink",
                },
                "environment": {
                    "kind": "slurm_lease_spool",
                    "python": "/usr/bin/python3",
                    "container_image": "/raid/tmp/perf-opt-v2/images/runtime.sqsh",
                    "mounts": [
                        "/raid/tmp/perf-opt-v2/models:/mnt/checkpoint:ro",
                        "/raid/tmp/perf-opt-v2/cache:/raid/tmp/perf-opt-v2/cache",
                        f"{spool_bench}:{spool_bench}",
                    ],
                    "autotuner_cache_dir": "/raid/tmp/perf-opt-v2/cache/autotuner",
                    "triton_cache_dir": "/raid/tmp/perf-opt-v2/cache/triton",
                    "gpus_per_node": 4,
                    "env": {
                        "LD_PRELOAD": "/opt/nccl/lib/libnccl.so.2",
                        "TRTLLM_CACHE_DIR": "/raid/tmp/perf-opt-v2/cache",
                        "TRTLLM_MODELING_V2": "require",
                    },
                    "sessions": [
                        {
                            "name": "bench-1n",
                            "spool": str(spool_bench),
                            "pool": "bench",
                            "exclusive": True,
                            "nodes": 1,
                            "gpus_per_node": 4,
                            "time_limit": "02:00:00",
                            "handover_lead": "15m",
                        },
                        {
                            "name": "dev-1n",
                            "spool": str(spool_dev),
                            "pool": "dev",
                            "exclusive": False,
                            "nodes": 1,
                            "gpus_per_node": 4,
                            "time_limit": "02:00:00",
                            "handover_lead": "15m",
                        },
                    ],
                    "lease": {
                        "provider": "cluster-a",
                        "partition": "gpu-part",
                        "account": "perf-acct",
                        "max_nodes": 1,
                        "time_limit": "02:00:00",
                        "handover_lead": "15m",
                        "extra_args": [
                            "--qos=perf-qos",
                            "--constraint=4GPU&NVLINK&(G1|G2)",
                            "--exclude=node-01",
                            "--cpus-per-task=64",
                            "--mem=0",
                            "--no-requeue",
                        ],
                    },
                },
                "agents": {
                    "defaults": {
                        "backend": "devin",
                        "model": "gemini-4-neon-xhigh",
                        "reasoning_effort": "high",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    task_path = tmp_path / "task.sample-smoke.yaml"
    task_path.write_text(
        yaml.safe_dump(
            {
                "identity": {
                    "checkpoint_path": "/mnt/checkpoint",
                    "arch": "sm_100",
                    "trtllm_repo_path": str(repo),
                    "base_ref": "HEAD",
                },
                "scenario": {
                    "harness": "trtllm_bench",
                    "harness_config": {
                        "dataset": "random",
                        "isl": 4096,
                        "osl": 512,
                        "num_requests": 32,
                    },
                    "metric_policy": {
                        "x_axis": "interactivity_tok_s_user",
                        "y_axis": "throughput_tok_s_gpu",
                        "count_cached_tokens": False,
                    },
                    "invariants": {"max_seq_len": 131072},
                },
                "objective": {"mode": "full_pareto"},
                "search_space": {
                    "deployments": ["agg"],
                    "approaches": ["config", "code"],
                    "bans": ["no_lossy_quant"],
                    "code_policy": {"auto_allowed_paths": ["tensorrt_llm/_torch/modeling_v2/"]},
                },
                "gates": {
                    "noise": {"rule": "3se", "min_rel_pct": 1.0, "gray_zone_pct": 2.5},
                    "accuracy": {
                        "l1_fast": {"logits_kl_max": 0.05},
                        "l2_milestone": {"benchmark": "gsm8k", "reference": 91.926},
                    },
                    "hygiene": {"static_debt": True},
                },
                "budget": {"max_gpu_hours": 8.0, "low_roi_action": "notify"},
            }
        ),
        encoding="utf-8",
    )

    spec = load_and_validate_task_yaml(task_path, site_path=site_path)
    ws = tmp_path / "ws"
    wf = PerfOptimizeV2Workflow(spec, ws)
    pre = wf.preflight()

    # 1. Real runner_templates materialized and validated.
    runner_dir = ws / "runner"
    validate_runner_dir(runner_dir)
    for name in REQUIRED_RUNNER_SCRIPTS:
        script_text = (runner_dir / name).read_text(encoding="utf-8")
        _bash_syntax_ok(script_text, tmp_path, f"check_{name}")
    launch_text = (runner_dir / "launch_server.sh").read_text(encoding="utf-8")
    assert "TLLM_AUTOTUNER_CACHE_PATH" in launch_text
    assert "/raid/tmp/perf-opt-v2/cache/autotuner/cache.json" in launch_text
    acc_text = (runner_dir / "run_accuracy.sh").read_text(encoding="utf-8")
    assert "unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS" in acc_text
    assert pre.runner_manifest.adapter_sha1

    # 2. session_spool adapter renders bench->gates entry script cleanly with MV2FLOW_* intact.
    rendered = render_session_scripts(spec, "bench-1n")
    assert rendered.pool_role == "bench"
    assert rendered.spool_role == "gates"
    _bash_syntax_ok(rendered.entry_script, tmp_path, "check_session_entry.sh")
    assert "MV2FLOW_SPOOL" in rendered.entry_script or str(spool_bench) in rendered.entry_script
    env_desc = describe_compute_environment(spec)
    assert "bench" in env_desc.lower()
    assert "dev" in env_desc.lower()

    # 3. LeaseSpec.from_task_spec respects node-local mounts without injecting unmounted scratch.
    lease_spec = LeaseSpec.from_task_spec(spec, session_name="bench-1n")
    assert lease_spec.cluster == "cluster-a"
    assert lease_spec.partition == "gpu-part"
    assert lease_spec.account == "perf-acct"
    assert lease_spec.qos == "perf-qos"
    assert lease_spec.scratch_mount == ""

    sbatch_text = render_slurm_lease_sbatch(lease_spec, f"{rendered.spool}/session_entry.sh")
    _bash_syntax_ok(sbatch_text, tmp_path, "check_lease.sbatch")
    assert "#SBATCH --partition=gpu-part" in sbatch_text
    assert "#SBATCH --account=perf-acct" in sbatch_text
    assert "#SBATCH --qos=perf-qos" in sbatch_text
    assert "#SBATCH --gres=gpu:4" in sbatch_text
    assert '#SBATCH --constraint="4GPU&NVLINK&(G1|G2)"' in sbatch_text
    assert "#SBATCH --exclude=node-01" in sbatch_text
    assert "LD_PRELOAD=/opt/nccl/lib/libnccl.so.2" in sbatch_text
    assert "/raid/tmp/perf-opt-v2/cache/autotuner/cache.json" in sbatch_text
    assert sys.executable  # keep import used cleanly


def test_phase2_access_spec_seed_config_and_runner_loopback_end_to_end(tmp_path: Path) -> None:
    """Unite site.environment.access + seed_configs + access preflight + runner/session/remote wiring."""
    repo = tmp_path / "trtllm"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Perf Tester")
    _git(repo, "config", "user.email", "perf@example.com")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "README.md").write_text("integration\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-s", "-m", "init")

    mounted_local = tmp_path / "mounted_cluster"
    mounted_local.mkdir()
    site_path = tmp_path / "site.yaml"
    site_path.write_text(
        yaml.safe_dump(
            {
                "trtllm_repo_path": str(repo),
                "device": {"arch": "sm_100", "gpu_name": "GPU-X", "gpus_per_node": 4},
                "environment": {
                    "kind": "slurm_lease_spool",
                    "python": "/opt/isolated-venv/bin/python",
                    "container_image": "/raid/tmp/perf-opt-v2/runtime.sqsh",
                    "mounts": [
                        "/raid/tmp/models:/mnt/checkpoint:ro",
                        "/raid/tmp/perf-opt-v2/src:/workspace/TensorRT-LLM",
                    ],
                    "setup": ["ulimit -s 65536"],
                    "gpus_per_node": 4,
                    "sessions": [
                        {
                            "name": "bench-1n",
                            "spool": "/raid/tmp/perf-opt-v2/spools/bench",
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
                    },
                    "access": {
                        "skill": "cluster-workflow",
                        "helper_cmd": ["/opt/venv/bin/python", "/opt/slurm_helper.py"],
                        "check_cmd": ["/opt/venv/bin/python", "/opt/slurm_helper.py", "check"],
                        "reconnect_cmd": [
                            "/opt/venv/bin/python",
                            "/opt/slurm_helper.py",
                            "reconnect",
                        ],
                        "auth_hint_cmd": ["/opt/venv/bin/python", "/opt/slurm_helper.py", "login"],
                        "mount_map": {"/raid/tmp": str(mounted_local)},
                        "poll_interval_s": 20.0,
                        "transient_retries": 3,
                    },
                },
                "agents": {
                    "defaults": {
                        "backend": "devin",
                        "model": "gemini-4-neon-xhigh",
                        "reasoning_effort": "high",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    task_path = tmp_path / "task.yaml"
    task_path.write_text(
        yaml.safe_dump(
            {
                "identity": {
                    "checkpoint_path": "/mnt/checkpoint",
                    "arch": "sm_100",
                    "base_ref": "HEAD",
                },
                "scenario": {
                    "harness": "trtllm_bench",
                    "harness_config": {"isl": 4096, "osl": 512, "num_requests": 8},
                    "metric_policy": {
                        "x_axis": "interactivity_tok_s_user",
                        "y_axis": "throughput_tok_s_gpu",
                        "count_cached_tokens": False,
                    },
                },
                "search_space": {
                    "deployments": ["agg"],
                    "approaches": ["config"],
                    "seed_configs": [
                        {
                            "name": "seed_tp4",
                            "max_batch_size": 16,
                            "kv_cache_config": {"dtype": "fp8"},
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )

    spec = load_and_validate_task_yaml(task_path, site_path=site_path)
    assert spec.environment is not None and spec.environment.access is not None

    # 1. Access preflight verifies mount + check_cmd cleanly.
    access_res = run_access_preflight(
        spec.environment.access,
        command_runner=lambda argv: CommandOutput(0, stdout="ok"),
    )
    assert access_res.ok is True
    assert access_res.checked_mounts == (str(mounted_local),)

    # 2. LeaseSpec + RemoteSpoolConfig inherit access + seed_configs + mounts.
    lease_spec = LeaseSpec.from_task_spec(spec, session_name="bench-1n")
    assert lease_spec.helper_python == "/opt/venv/bin/python"
    assert lease_spec.helper_script == "/opt/slurm_helper.py"

    remote_cfg = RemoteSpoolConfig.from_task_spec(spec, lease_job_id="551234")
    assert remote_cfg.poll_interval_s == 20.0
    assert remote_cfg.transient_retries == 3
    assert remote_cfg.active_src_remote_dir == "/raid/tmp/perf-opt-v2/src"
    assert remote_cfg.setup == ("ulimit -s 65536",)
    assert yaml.safe_load(remote_cfg.base_serving_config_yaml)["max_batch_size"] == 16

    # 3. Session scripts prepend isolated venv PATH; runner scripts pass bash -n with loopback + --random-ids.
    rendered = render_session_scripts(spec, "bench-1n")
    assert 'export PATH=/opt/isolated-venv/bin:"$PATH"' in rendered.env_script
    assert 'export PATH=/opt/isolated-venv/bin:"$PATH"' in rendered.entry_script

    ws = tmp_path / "ws"
    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        access_command_runner=lambda argv: CommandOutput(0, stdout="ok"),
    )
    wf.preflight()
    launch_txt = (ws / "runner" / "launch_server.sh").read_text(encoding="utf-8")
    bench_txt = (ws / "runner" / "run_bench.sh").read_text(encoding="utf-8")
    _bash_syntax_ok(launch_txt, tmp_path, "launch_e2e.sh")
    _bash_syntax_ok(bench_txt, tmp_path, "bench_e2e.sh")
    assert "-u MASTER_ADDR -u MASTER_PORT -u RANK -u LOCAL_RANK -u WORLD_SIZE" in launch_txt
    assert "127.0.0.1" in launch_txt
    assert "--random-ids" in bench_txt


def test_phase2_agentx_3600s_multinode_runner_and_spool_wiring(tmp_path: Path) -> None:
    """Verify end-to-end 3600s AgentX runner templates, seed metadata stripping, and spool wall limits."""
    repo = tmp_path / "trtllm"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Perf Tester")
    _git(repo, "config", "user.email", "perf@example.com")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "README.md").write_text("agentx integration\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-s", "-m", "init")

    mounted_local = tmp_path / "mounted_cluster"
    mounted_local.mkdir()
    site_path = tmp_path / "site.yaml"
    site_path.write_text(
        yaml.safe_dump(
            {
                "trtllm_repo_path": str(repo),
                "device": {"arch": "sm_103", "gpu_name": "GPU-X", "gpus_per_node": 4},
                "environment": {
                    "kind": "slurm_lease_spool",
                    "storage_mode": "shared_fs",
                    "python": "/opt/venv/bin/python",
                    "container_image": "/raid/tmp/perf-opt-v2/runtime.sqsh",
                    "mounts": [
                        "/raid/tmp/models:/mnt/checkpoint:ro",
                        "/raid/tmp/perf-opt-v2/src:/workspace/TensorRT-LLM",
                    ],
                    "gpus_per_node": 4,
                    "sessions": [
                        {
                            "name": "bench-2n",
                            "spool": "/raid/tmp/perf-opt-v2/spools/bench",
                            "pool": "bench",
                            "exclusive": True,
                            "nodes": 2,
                            "gpus_per_node": 4,
                            "time_limit": "04:00:00",
                            "handover_lead": "15m",
                        }
                    ],
                    "lease": {
                        "provider": "cluster-a",
                        "partition": "gpu-part",
                        "account": "perf-acct",
                        "time_limit": "04:00:00",
                        "handover_lead": "15m",
                    },
                    "access": {
                        "helper_cmd": ["/opt/venv/bin/python", "/opt/slurm_helper.py"],
                        "mount_map": {"/raid/tmp": str(mounted_local)},
                    },
                },
                "agents": {
                    "defaults": {
                        "backend": "devin",
                        "model": "gemini-4-neon-xhigh",
                        "reasoning_effort": "high",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "agentx_preset.yaml").write_text(
        "benchmark:\n  duration_s: 3600\n", encoding="utf-8"
    )
    task_path = tmp_path / "task.yaml"
    task_path.write_text(
        yaml.safe_dump(
            {
                "identity": {
                    "checkpoint_path": "/mnt/checkpoint",
                    "arch": "sm_103",
                    "base_ref": "HEAD",
                },
                "scenario": {
                    "harness": "aiperf_agentx",
                    "harness_config": {
                        "duration_s": 3600,
                        "config_file": "./agentx_preset.yaml",
                        "extra_args": ["--public-dataset", "trace_corpus"],
                    },
                    "metric_policy": {
                        "x_axis": "interactivity_tok_s_user",
                        "y_axis": "throughput_tok_s_gpu",
                        "count_cached_tokens": True,
                    },
                    "invariants": {"max_seq_len": 1048576},
                },
                "search_space": {
                    "deployments": ["agg", "disagg"],
                    "approaches": ["config"],
                    "seed_configs": [
                        {
                            "name": "disagg_ctx_seed",
                            "role": "ctx",
                            "max_batch_size": 128,
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )

    spec = load_and_validate_task_yaml(task_path, site_path=site_path)
    remote_cfg = RemoteSpoolConfig.from_task_spec(spec, lease_job_id="991122")
    assert remote_cfg.scenario_harness == "aiperf_agentx"
    assert remote_cfg.scenario_duration_s == 3600
    assert remote_cfg.session_time_limit_s == 14400
    assert remote_cfg.session_handover_lead_s == 900
    seed_yaml = yaml.safe_load(remote_cfg.base_serving_config_yaml)
    assert "name" not in seed_yaml and "role" not in seed_yaml
    assert seed_yaml["max_batch_size"] == 128

    executor = MountedSharedSpoolExecutor(remote_cfg)
    assert executor.job_timeout_s == 14400.0
    assert _resolve_job_wall_s({"id": "pt1"}, None, config=remote_cfg, num_points=1) == 6600
    assert _resolve_job_wall_s({"id": "pt2"}, None, config=remote_cfg, num_points=2) == 11400

    ws = tmp_path / "ws"
    wf = PerfOptimizeV2Workflow(
        spec,
        ws,
        access_command_runner=lambda argv: CommandOutput(0, stdout="ok"),
    )
    wf.preflight()

    launch_txt = (ws / "runner" / "launch_server.sh").read_text(encoding="utf-8")
    bench_txt = (ws / "runner" / "run_bench.sh").read_text(encoding="utf-8")
    _bash_syntax_ok(launch_txt, tmp_path, "agentx_launch.sh")
    _bash_syntax_ok(bench_txt, tmp_path, "agentx_bench.sh")

    assert "OMPI_COMM_WORLD_LOCAL_RANK" in launch_txt
    assert "SLURM_LOCALID" in launch_txt
    assert "PMI_LOCAL_RANK" in launch_txt
    assert "--unset-forced-al" in launch_txt
    assert "SEED_METADATA_KEYS" in launch_txt

    aiperf_section = bench_txt.split("aiperf_agentx)", 1)[1].split("ibc_trtllm|custom_cmd)", 1)[0]
    assert "--config-file" not in aiperf_section
    assert "--output-artifact-dir" in aiperf_section
    assert "--ui simple" in aiperf_section
    assert "--extra-inputs skip_special_tokens:false" in aiperf_section
    assert "--max-context-length" in aiperf_section
