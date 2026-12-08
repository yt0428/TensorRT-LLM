# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Phase 2 integration tests uniting [L] workflow + [M] spool/runner/lease + [N] DLCluster VR200 config."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

from agent_flow.workflows.perf_optimize_v2.execution.lease_bridge import (
    LeaseSpec,
    render_dlcluster_lease_sbatch,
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


def test_phase2_dlcluster_vr200_end_to_end_preflight_runner_spool_and_lease(
    tmp_path: Path,
) -> None:
    """Verify full [L]+[M]+[N] wiring for a DLCluster VR200 sm_107 node-local ML4 setup."""
    repo = tmp_path / "trtllm"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Perf Tester")
    _git(repo, "config", "user.email", "perf@example.com")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "README.md").write_text("ml4 vr200\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-s", "-m", "init")

    spool_bench = tmp_path / "spools" / "bench"
    spool_dev = tmp_path / "spools" / "dev"
    site_path = tmp_path / "site.dlcluster-vr200.yaml"
    site_path.write_text(
        yaml.safe_dump(
            {
                "trtllm_repo_path": str(repo),
                "device": {
                    "arch": "sm_107",
                    "gpu_name": "VR200",
                    "gpu_memory_gib": 280,
                    "gpus_per_node": 4,
                    "interconnect": "nvlink_nvl72_imex",
                },
                "environment": {
                    "kind": "slurm_lease_spool",
                    "python": "/usr/bin/python3",
                    "container_image": "/raid/tmp/tayuan/ml4-agentx/runtime.sqsh",
                    "mounts": [
                        "/raid/tmp/tayuan/ml4-agentx/models:/mnt/ml4-checkpoint:ro",
                        "/raid/tmp/tayuan/perf-opt-v2/cache:/raid/tmp/tayuan/perf-opt-v2/cache",
                        f"{spool_bench}:{spool_bench}",
                    ],
                    "autotuner_cache_dir": "/raid/tmp/tayuan/perf-opt-v2/cache/autotuner",
                    "triton_cache_dir": "/raid/tmp/tayuan/perf-opt-v2/cache/triton",
                    "gpus_per_node": 4,
                    "env": {
                        "LD_PRELOAD": "/opt/nccl-2.32.3/usr/lib/aarch64-linux-gnu/libnccl.so.2",
                        "TRTLLM_CACHE_DIR": "/raid/tmp/tayuan/perf-opt-v2/cache",
                        "TRTLLM_MODELING_V2": "require",
                    },
                    "sessions": [
                        {
                            "name": "vr200-bench-1n",
                            "spool": str(spool_bench),
                            "pool": "bench",
                            "exclusive": True,
                            "nodes": 1,
                            "gpus_per_node": 4,
                            "time_limit": "02:00:00",
                            "handover_lead": "15m",
                        },
                        {
                            "name": "vr200-dev-1n",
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
                        "provider": "dlcluster",
                        "partition": "vrnvl72",
                        "account": "trt-llm-priority",
                        "max_nodes": 1,
                        "time_limit": "02:00:00",
                        "handover_lead": "15m",
                        "extra_args": [
                            "--qos=trt-llm-priority",
                            "--constraint=VR200&4GPU&IMEX&CC107&aarch64&(TS3|TS4B)",
                            "--exclude=vr-nvl72-ts3-l11-062-c03",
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

    task_path = tmp_path / "task.ml4-vr200-smoke.yaml"
    task_path.write_text(
        yaml.safe_dump(
            {
                "identity": {
                    "checkpoint_path": "/mnt/ml4-checkpoint",
                    "arch": "sm_107",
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
    assert "/raid/tmp/tayuan/perf-opt-v2/cache/autotuner/cache.json" in launch_text
    acc_text = (runner_dir / "run_accuracy.sh").read_text(encoding="utf-8")
    assert "unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS" in acc_text
    assert pre.runner_manifest.adapter_sha1

    # 2. session_spool adapter renders bench->gates entry script cleanly with MV2FLOW_* intact.
    rendered = render_session_scripts(spec, "vr200-bench-1n")
    assert rendered.pool_role == "bench"
    assert rendered.spool_role == "gates"
    _bash_syntax_ok(rendered.entry_script, tmp_path, "check_session_entry.sh")
    assert "MV2FLOW_SPOOL" in rendered.entry_script or str(spool_bench) in rendered.entry_script
    env_desc = describe_compute_environment(spec)
    assert "bench" in env_desc.lower()
    assert "dev" in env_desc.lower()

    # 3. LeaseSpec.from_task_spec respects VR200 node-local mounts (NO /home/scratch mount!).
    lease_spec = LeaseSpec.from_task_spec(spec, session_name="vr200-bench-1n")
    assert lease_spec.partition == "vrnvl72"
    assert lease_spec.account == "trt-llm-priority"
    assert lease_spec.qos == "trt-llm-priority"
    assert lease_spec.scratch_mount == ""
    assert all("/home/scratch" not in m for m in lease_spec.resolved_mounts())

    sbatch_text = render_dlcluster_lease_sbatch(lease_spec, f"{rendered.spool}/session_entry.sh")
    _bash_syntax_ok(sbatch_text, tmp_path, "check_lease.sbatch")
    assert "#SBATCH --partition=vrnvl72" in sbatch_text
    assert "#SBATCH --account=trt-llm-priority" in sbatch_text
    assert "#SBATCH --gres=gpu:4" in sbatch_text
    assert '#SBATCH --constraint="VR200&4GPU&IMEX&CC107&aarch64&(TS3|TS4B)"' in sbatch_text
    assert "LD_PRELOAD=/opt/nccl-2.32.3/usr/lib/aarch64-linux-gnu/libnccl.so.2" in sbatch_text
    assert "/raid/tmp/tayuan/perf-opt-v2/cache/autotuner/cache.json" in sbatch_text
    assert "/home/scratch.tayuan_coreai" not in sbatch_text
    assert sys.executable  # keep import used cleanly
