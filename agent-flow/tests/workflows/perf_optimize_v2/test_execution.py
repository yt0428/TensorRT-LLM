# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for perf_optimize_v2.execution (overlay, runner_bootstrap, harness_adapters)."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from agent_flow.workflows.perf_optimize_v2.execution.harness_adapters import (
    HarnessParseError,
    parse_aiperf_agentx_json,
    parse_custom_cmd_json,
    parse_harness_result,
    parse_ibc_trtllm_result,
    parse_trtllm_bench_json,
)
from agent_flow.workflows.perf_optimize_v2.execution.overlay import (
    CandidateOverlay,
    OverlayValidationError,
    load_and_validate_overlay,
    merge_server_runtime,
    validate_overlay_mapping,
)
from agent_flow.workflows.perf_optimize_v2.execution.runner_bootstrap import (
    REQUIRED_RUNNER_SCRIPTS,
    RunnerManifest,
    RunnerValidationError,
    bootstrap_runner_manifest,
    check_adapter_unchanged,
    compute_adapter_sha1,
    plan_runner_upgrade,
    validate_runner_dir,
)
from agent_flow.workflows.perf_optimize_v2.gates.stats import NoisePolicy, judge_single_arm_vs_cache

# ---------------------------------------------------------------------------
# overlay.py tests
# ---------------------------------------------------------------------------


def test_overlay_valid_load_and_safe_merge(tmp_path: Path) -> None:
    overlay_file = tmp_path / "candidate_overlay.yaml"
    overlay_file.write_text(
        "serving_config_patch:\n"
        "  kv_cache_config:\n"
        "    free_gpu_memory_fraction: 0.92\n"
        "  cuda_graph_config:\n"
        "    enable_padding: true\n"
        "env:\n"
        "  TRTLLM_ENABLE_FAST_MOE: 1\n"
        "build_required: true\n"
        "pre_launch_hooks:\n"
        "  - 'echo warming cache'\n",
        encoding="utf-8",
    )

    overlay = load_and_validate_overlay(
        overlay_file,
        locked_invariants={"max_seq_len": 1048576},
    )
    assert overlay.build_required is True
    assert overlay.env == {"TRTLLM_ENABLE_FAST_MOE": "1"}
    assert overlay.registered_env_names() == frozenset({"TRTLLM_ENABLE_FAST_MOE"})

    base_cfg = {
        "max_seq_len": 1048576,
        "kv_cache_config": {"free_gpu_memory_fraction": 0.85, "enable_block_reuse": True},
    }
    base_env = {"CUDA_VISIBLE_DEVICES": "0,1,2,3", "PYTHONPATH": "/workspace/trtllm"}
    merged = merge_server_runtime(
        base_cfg,
        base_env,
        overlay,
        locked_invariants={"max_seq_len": 1048576},
    )
    assert merged.serving_config["kv_cache_config"]["free_gpu_memory_fraction"] == 0.92
    assert merged.serving_config["kv_cache_config"]["enable_block_reuse"] is True
    assert merged.serving_config["max_seq_len"] == 1048576
    assert merged.env["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
    assert merged.env["TRTLLM_ENABLE_FAST_MOE"] == "1"
    # Base dicts must not be mutated.
    assert base_cfg["kv_cache_config"]["free_gpu_memory_fraction"] == 0.85
    assert "TRTLLM_ENABLE_FAST_MOE" not in base_env


@pytest.mark.parametrize(
    "bad_env",
    [
        {"CUDA_VISIBLE_DEVICES": "0"},
        {"PYTHONPATH": "/tmp/evil"},
        {"MV2FLOW_RESOLVE_LOG": "/dev/null"},
        {"PERFOPT_SKIP_GATE": "1"},
        {"AIPERF_NUM_PROMPTS": "1"},
    ],
)
def test_overlay_rejects_forbidden_env_vars(bad_env: dict[str, str]) -> None:
    with pytest.raises(OverlayValidationError):
        validate_overlay_mapping({"env": bad_env})

    # Even hand-constructed CandidateOverlay is caught during merge_server_runtime.
    smuggled = CandidateOverlay(env=bad_env)
    with pytest.raises(OverlayValidationError):
        merge_server_runtime({}, {}, smuggled)


def test_overlay_rejects_unknown_keys_client_params_hooks_and_invariants() -> None:
    # Closed-set unknown key
    with pytest.raises(OverlayValidationError, match="unknown overlay key"):
        validate_overlay_mapping({"servng_config_patch": {}})

    # Client evaluation parameter nested inside serving_config_patch
    with pytest.raises(OverlayValidationError, match="client/evaluation parameter"):
        validate_overlay_mapping({"serving_config_patch": {"nested": {"num_prompts": 5}}})

    with pytest.raises(OverlayValidationError, match="client/evaluation parameter"):
        validate_overlay_mapping({"serving_config_patch": {"count_cached_tokens": False}})

    # Pre-launch hook mutating forbidden env
    with pytest.raises(OverlayValidationError, match="forbidden environment variable"):
        validate_overlay_mapping({"pre_launch_hooks": ["export CUDA_VISIBLE_DEVICES=0"]})

    # Locked fairness invariant (max_seq_len)
    with pytest.raises(OverlayValidationError, match="locked invariant"):
        validate_overlay_mapping(
            {"serving_config_patch": {"max_seq_len": 32768}},
            locked_invariants={"max_seq_len": 1048576},
        )


def test_overlay_closes_invariant_and_injection_bypasses() -> None:
    """Regression suite for nested invariant, env, and shell injection overlay bypasses."""
    locked = {
        "max_seq_len": 1048576,
        "kv_cache_dtype": "fp8_ds_mla",
        "speculative_decoding_type": "DSpark",
        "max_draft_len": 3,
        "trtllm_custom_locked_flag": 0,
    }
    base_cfg = {
        "max_seq_len": 1048576,
        "kv_cache_config": {"dtype": "fp8_ds_mla", "free_gpu_memory_fraction": 0.85},
        "speculative_config": {"decoding_type": "DSpark", "max_draft_len": 3},
        "nested_block": {"custom_leaf": 7},
    }

    # Bypass 1: nested leaf key and canonical alias mutation must fail.
    with pytest.raises(OverlayValidationError, match="locked invariant"):
        validate_overlay_mapping(
            {"serving_config_patch": {"speculative_config": {"max_draft_len": 1}}},
            locked_invariants=locked,
        )
    with pytest.raises(OverlayValidationError, match="locked invariant"):
        validate_overlay_mapping(
            {"serving_config_patch": {"kv_cache_config": {"dtype": "auto"}}},
            locked_invariants=locked,
        )
    with pytest.raises(OverlayValidationError, match="locked invariant"):
        validate_overlay_mapping(
            {"serving_config_patch": {"speculative_config": {"max_draft_len": 2}}},
            locked_invariants={"speculative_config.max_draft_len": 3},
        )

    # Bypass 2: None or empty mapping clearing locked parent subtree must fail.
    for clearing_patch in (
        {"kv_cache_config": None},
        {"kv_cache_config": {}},
        {"speculative_config": None},
        {"speculative_config": {}},
    ):
        with pytest.raises(OverlayValidationError, match="clear or nullify"):
            validate_overlay_mapping(
                {"serving_config_patch": clearing_patch},
                locked_invariants=locked,
            )
    # Even when lock is only a short leaf key discovered in base_serving_config, clearing fails!
    with pytest.raises(OverlayValidationError, match="clear or nullify"):
        merge_server_runtime(
            base_cfg,
            {},
            CandidateOverlay(serving_config_patch={"nested_block": None}),
            locked_invariants={"custom_leaf": 7},
        )
    with pytest.raises(OverlayValidationError, match="clear or nullify"):
        merge_server_runtime(
            base_cfg,
            {},
            CandidateOverlay(serving_config_patch={"nested_block": {}}),
            locked_invariants={"custom_leaf": 7},
        )

    # Bypass 3: dangerous env overrides and locked invariant env overrides must fail.
    for bad_env in (
        {"LD_PRELOAD": "/tmp/evil.so"},
        {"LD_LIBRARY_PATH": "/tmp/evil"},
        {"TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS": "99.0"},
        {"TRTLLM_MODELING_V2": "disable"},
        {"PYTHONSTARTUP": "/tmp/evil.py"},
        {"OMPI_ALLOW_RUN_AS_ROOT": "0"},
        {"PMIX_RANK": "0"},
        {"SLURM_JOB_ID": "99999"},
        {"TRTLLM_CUSTOM_LOCKED_FLAG": "1"},
    ):
        with pytest.raises(OverlayValidationError):
            validate_overlay_mapping({"env": bad_env}, locked_invariants=locked)

    # Bypass 4: pre_launch_hooks bash injection must fail; strict whitelist succeeds.
    for evil_hook in (
        "unset CUDA_VISIBLE_DEVICES; export LD_PRELOAD=/tmp/evil.so",
        "unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS",
        "bash -c 'id'",
        "python3 -c 'import os'",
        "echo $(cat /etc/passwd)",
        "echo hi > /tmp/pwn",
        "echo hi | cat",
        "echo hi\nrm -rf /tmp/x",
        "numactl --cpunodebind=0 /bin/sh",
        "taskset -c 0 /bin/sh",
    ):
        with pytest.raises(OverlayValidationError):
            validate_overlay_mapping({"pre_launch_hooks": [evil_hook]})

    safe = validate_overlay_mapping(
        {
            "serving_config_patch": {"kv_cache_config": {"free_gpu_memory_fraction": 0.9}},
            "pre_launch_hooks": [
                "ulimit -s 65536",
                "numactl --cpunodebind=0 --membind=0",
                "taskset -c 0-3",
                "echo warming up",
            ],
        },
        locked_invariants=locked,
    )
    merged = merge_server_runtime(base_cfg, {}, safe, locked_invariants=locked)
    assert merged.serving_config["kv_cache_config"]["dtype"] == "fp8_ds_mla"
    assert merged.serving_config["kv_cache_config"]["free_gpu_memory_fraction"] == 0.9
    assert len(merged.pre_launch_hooks) == 4


# ---------------------------------------------------------------------------
# runner_bootstrap.py tests
# ---------------------------------------------------------------------------


def _create_runner_dir(tmp_path: Path) -> Path:
    rdir = tmp_path / "runner"
    rdir.mkdir()
    for name in REQUIRED_RUNNER_SCRIPTS:
        script = rdir / name
        script.write_text(
            f"#!/usr/bin/env bash\nset -euo pipefail\necho {name}\n", encoding="utf-8"
        )
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return rdir


def test_runner_bootstrap_manifest_and_drift_detection(tmp_path: Path) -> None:
    rdir = _create_runner_dir(tmp_path)
    scripts = validate_runner_dir(rdir)
    assert len(scripts) == 4

    sha1_a = compute_adapter_sha1(rdir)
    sha1_b = compute_adapter_sha1(rdir)
    assert sha1_a == sha1_b
    assert len(sha1_a) == 40

    manifest_path = tmp_path / "runner_manifest.json"
    manifest = bootstrap_runner_manifest(rdir, manifest_path=manifest_path, adapter_version=1)
    loaded = RunnerManifest.load(manifest_path)
    assert loaded == manifest

    yaml_manifest_path = tmp_path / "runner_manifest.yaml"
    manifest.save(yaml_manifest_path)
    assert RunnerManifest.load(yaml_manifest_path) == manifest

    ok_check = check_adapter_unchanged(rdir, loaded)
    assert bool(ok_check) is True
    assert ok_check.unchanged is True
    assert ok_check.changed_scripts == ()

    # Mutate one script -> detected cleanly.
    (rdir / "run_bench.sh").write_text("#!/usr/bin/env bash\necho modified\n", encoding="utf-8")
    drift_check = check_adapter_unchanged(rdir, loaded)
    assert bool(drift_check) is False
    assert drift_check.changed_scripts == ("run_bench.sh",)
    assert drift_check.actual_sha1 != loaded.adapter_sha1


def test_runner_dir_validation_rejects_missing_and_non_executable(tmp_path: Path) -> None:
    rdir = _create_runner_dir(tmp_path)
    (rdir / "run_accuracy.sh").unlink()
    os.chmod(rdir / "run_profile.sh", 0o644)

    with pytest.raises(RunnerValidationError) as exc_info:
        validate_runner_dir(rdir)
    msg = str(exc_info.value)
    assert "run_accuracy.sh" in msg
    assert "run_profile.sh" in msg


def test_plan_runner_upgrade_aa_equivalence() -> None:
    # Unchanged SHA -> no bump
    same = plan_runner_upgrade("sha_v1", "sha_v1", aa_equivalent=True, current_version=2)
    assert same.changed is False
    assert same.rebaseline_required is False
    assert same.next_adapter_version == 2

    # A/A equivalent -> painless upgrade without rebaseline
    aa_ok = plan_runner_upgrade("sha_v1", "sha_v2", aa_equivalent=True, current_version=2)
    assert aa_ok.changed is True
    assert aa_ok.rebaseline_required is False
    assert aa_ok.next_adapter_version == 3
    assert aa_ok.challenger_review_required is True

    # Measurement semantics changed -> rebaseline required!
    aa_diff = plan_runner_upgrade("sha_v1", "sha_v3", aa_equivalent=False, current_version=2)
    assert aa_diff.changed is True
    assert aa_diff.rebaseline_required is True
    assert aa_diff.next_adapter_version == 3


# ---------------------------------------------------------------------------
# harness_adapters.py tests
# ---------------------------------------------------------------------------


def test_parse_trtllm_bench_json_and_cache_exclusion(tmp_path: Path) -> None:
    # Flat benchmark_serving.py style
    p1 = tmp_path / "bench_serving.json"
    p1.write_text(
        json.dumps(
            {
                "num_gpus": 8,
                "output_throughput": 16000.0,
                "mean_tpot_ms": 10.0,
                "p99_ttft_ms": 210.5,
                "num_prompts": 200,
                "completed": 198,
                "fatal_errors": 0,
            }
        ),
        encoding="utf-8",
    )
    res1 = parse_trtllm_bench_json(p1)
    assert res1.x_value == pytest.approx(100.0)
    assert res1.y_value == pytest.approx(2000.0)
    assert res1.failed_requests == 2
    assert res1.fatal_errors == 0
    assert res1.ttft_p99_ms == pytest.approx(210.5)
    assert res1.count_cached_tokens is False

    # Total throughput with cached tokens MUST exclude cached tokens!
    p2 = tmp_path / "bench_cached.json"
    p2.write_text(
        json.dumps(
            {
                "num_gpus": 4,
                "total_token_throughput": 12000.0,
                "cached_token_throughput": 4000.0,
                "interactivity_tok_s_user": 150.0,
            }
        ),
        encoding="utf-8",
    )
    res2 = parse_trtllm_bench_json(p2)
    assert res2.y_value == pytest.approx((12000.0 - 4000.0) / 4.0)

    # Nested trtllm-bench schema (performance / streaming_metrics / world_info)
    p3 = tmp_path / "trtllm_bench_nested.json"
    p3.write_text(
        json.dumps(
            {
                "world_info": {"world_size": 4},
                "performance": {
                    "output_throughput_tok_s": 8000.0,
                    "tokens_per_sec_per_user": 180.0,
                },
                "streaming_metrics": {"ttft_ms": {"p99": 125.0}},
            }
        ),
        encoding="utf-8",
    )
    res3 = parse_trtllm_bench_json(p3)
    assert res3.num_gpus == 4
    assert res3.x_value == pytest.approx(180.0)
    assert res3.y_value == pytest.approx(2000.0)
    assert res3.ttft_p99_ms == pytest.approx(125.0)

    # Enforces fairness policy: trtllm_bench rejects count_cached_tokens=True
    with pytest.raises(HarnessParseError, match="count_cached_tokens=False"):
        parse_trtllm_bench_json(p1, count_cached_tokens=True)


def test_parse_aiperf_agentx_json_counts_cached_tokens(tmp_path: Path) -> None:
    p = tmp_path / "agentx.json"
    p.write_text(
        json.dumps(
            {
                "num_gpus": 8,
                "duration_s": 100.0,
                "uncached_input_tokens": 200000,
                "cached_input_tokens": 600000,
                "output_tokens": 200000,
                "output_token_throughput_per_user": {"avg": 120.65},
                "time_to_first_token": {"p99": 340.0},
                "inter_token_latency": {"p90": 8.2},
                "dwpd": 0.004,
                "failed_requests": 0,
                "fatal_errors": 0,
            }
        ),
        encoding="utf-8",
    )
    res = parse_aiperf_agentx_json(p)
    # AgentX counts cached + uncached + output = 1,000,000 / 100s / 8 GPUs = 1250 tok/s/gpu
    assert res.y_value == pytest.approx(1250.0)
    assert res.x_value == pytest.approx(120.65)
    assert res.ttft_p99_ms == pytest.approx(340.0)
    assert res.dwpd == pytest.approx(0.004)
    assert res.count_cached_tokens is True
    assert res.extra_metrics["itl_p90_ms"] == pytest.approx(8.2)

    # AgentX rejects count_cached_tokens=False
    with pytest.raises(HarnessParseError, match="count_cached_tokens=True"):
        parse_aiperf_agentx_json(p, count_cached_tokens=False)

    # Conversion bridge into gates/stats.BenchSample works cleanly.
    sample = res.to_bench_sample("c360", "max_tput", topology="2P1D", concurrency=360)
    assert sample.y_value == pytest.approx(1250.0)
    assert sample.extra_metrics["ttft_p99_ms"] == pytest.approx(340.0)
    assert sample.extra_metrics["dwpd"] == pytest.approx(0.004)


def test_parse_ibc_trtllm_and_custom_cmd_and_dispatcher(tmp_path: Path) -> None:
    ibc_path = tmp_path / "ibc.json"
    ibc_path.write_text(
        json.dumps(
            {
                "num_ctx_gpus": 8,
                "num_gen_gpus": 4,
                "e2e": {
                    "total_token_throughput": 36000.0,
                    "cached_token_throughput": 12000.0,
                    "mean_tpot_ms": 5.0,
                    "ttft_p99_ms": 410.0,
                    "dwpd": 0.001,
                },
                "failed_requests": 0,
                "fatal_errors": 0,
            }
        ),
        encoding="utf-8",
    )
    ibc_res = parse_ibc_trtllm_result(ibc_path)
    assert ibc_res.num_gpus == 12
    assert ibc_res.x_value == pytest.approx(200.0)
    # Cached tokens excluded: (36000 - 12000) / 12 = 2000.0
    assert ibc_res.y_value == pytest.approx(2000.0)
    assert ibc_res.dwpd == pytest.approx(0.001)
    assert ibc_res.count_cached_tokens is False

    with pytest.raises(HarnessParseError):
        parse_ibc_trtllm_result(ibc_path, count_cached_tokens=True)

    custom_path = tmp_path / "custom.json"
    custom_path.write_text(
        json.dumps(
            {
                "x_value": 450.0,
                "y_value": 3200.0,
                "failed_requests": 0,
                "fatal_errors": 0,
                "dwpd": None,
                "ttft_p99_ms": 95.0,
                "extra_metrics": {"kv_hit_ratio": 0.42},
            }
        ),
        encoding="utf-8",
    )
    custom_res = parse_custom_cmd_json(custom_path)
    assert custom_res.x_value == pytest.approx(450.0)
    assert custom_res.y_value == pytest.approx(3200.0)
    assert custom_res.ttft_p99_ms == pytest.approx(95.0)
    assert custom_res.extra_metrics["kv_hit_ratio"] == pytest.approx(0.42)

    # Dispatcher routes correctly and rejects unknown harness.
    dispatched = parse_harness_result("custom_cmd", custom_path)
    assert dispatched == custom_res
    assert parse_harness_result("ibc_trtllm", ibc_path) == ibc_res
    unknown: object = "unknown_harness"
    with pytest.raises(HarnessParseError):
        parse_harness_result(unknown, custom_path)  # pyright: ignore[reportArgumentType]


def test_parse_benchmark_serving_missing_num_gpus_and_errors_list(tmp_path: Path) -> None:
    """Real benchmark_serving.py omits num_gpus/num_prompts and reports per-request errors list."""
    p = tmp_path / "benchmark_serving_real.json"
    p.write_text(
        json.dumps(
            {
                "duration": 10.0,
                "completed": 30,
                "total_input_tokens": 245760,
                "total_output_tokens": 30720,
                "output_throughput": 12000.0,
                "total_token_throughput": 27648.0,
                "user_throughput": 210.5,
                "mean_tpot_ms": 4.0,
                "p99_ttft_ms": 310.0,
                "errors": ["", "", "TimeoutError", "ConnectionReset"],
            }
        ),
        encoding="utf-8",
    )

    # Explicit default_num_gpus fallback divides output_throughput accurately when JSON lacks num_gpus.
    res = parse_trtllm_bench_json(p, default_num_gpus=4)
    assert res.num_gpus == 4
    assert res.y_value == pytest.approx(3000.0)
    assert res.x_value == pytest.approx(250.0)
    assert res.failed_requests == 2
    assert res.ttft_p99_ms == pytest.approx(310.0)

    # Explicit num_gpus override via parse_harness_result also works.
    res_disp = parse_harness_result("trtllm_bench", p, num_gpus=8)
    assert res_disp.num_gpus == 8
    assert res_disp.y_value == pytest.approx(1500.0)
    assert res_disp.failed_requests == 2

    # When JSON has explicit num_gpus, default_num_gpus does NOT override JSON value.
    p_with_gpus = tmp_path / "with_gpus.json"
    p_with_gpus.write_text(
        json.dumps(
            {
                "num_gpus": 2,
                "duration": 20.0,
                "total_output_tokens": 4000,
                "user_throughput": 95.0,
                "completed": 10,
                "errors": ["", "HTTP 500"],
            }
        ),
        encoding="utf-8",
    )
    res_keep = parse_trtllm_bench_json(p_with_gpus, default_num_gpus=8)
    assert res_keep.num_gpus == 2
    assert res_keep.x_value == pytest.approx(95.0)
    assert res_keep.y_value == pytest.approx(4000.0 / 20.0 / 2.0)
    assert res_keep.failed_requests == 1


def test_parse_aiperf_agentx_x50_metadata_and_submission_valid_gate(tmp_path: Path) -> None:
    """Verify official AgentX x50 formula, metadata extraction, and submission_valid=False gating."""
    p_valid = tmp_path / "profile_export_aiperf_valid.json"
    p_valid.write_text(
        json.dumps(
            {
                "benchmark_duration": {"unit": "sec", "avg": 3600.0},
                "total_token_throughput": {"unit": "tokens/sec", "avg": 400000.0},
                "output_token_throughput_per_user": {"unit": "tokens/sec/user", "avg": 105.0},
                "inter_token_latency": {"unit": "ms", "avg": 9.5, "p50": 8.0, "p90": 12.5},
                "time_to_first_token": {"unit": "ms", "p99": 2500.0},
                "error_summary": [],
                "metadata": {
                    "submission_valid": True,
                    "metric_duration_coverage": [
                        {
                            "phase_name": "profiling",
                            "ttft_ratio": 0.99,
                            "inter_token_latency_ratio": 0.96,
                            "required_ratio": 0.95,
                        }
                    ],
                    "error_fraction": 0.002,
                },
            }
        ),
        encoding="utf-8",
    )
    res_valid = parse_aiperf_agentx_json(p_valid, num_gpus=4)
    # Official AgentX x50 = 1000.0 / inter_token_latency.p50 takes precedence over output_token_throughput_per_user.avg
    assert res_valid.x_value == pytest.approx(125.0)
    assert res_valid.y_value == pytest.approx(100000.0)
    assert res_valid.failed_requests == 0
    assert res_valid.extra_metrics["inverse_itl_p50"] == pytest.approx(125.0)
    assert res_valid.extra_metrics["inverse_itl_p90"] == pytest.approx(80.0)
    assert res_valid.extra_metrics["submission_valid"] is True
    assert res_valid.extra_metrics["metric_duration_coverage"] == pytest.approx(0.96)
    assert res_valid.extra_metrics["error_fraction"] == pytest.approx(0.002)
    valid_sample = res_valid.to_bench_sample("c16", "mid_knee", concurrency=16)
    assert valid_sample.is_stable is True

    # Invalid run: metadata.submission_valid is explicitly False -> must fail stability gate!
    p_invalid = tmp_path / "profile_export_aiperf_invalid.json"
    p_invalid.write_text(
        json.dumps(
            {
                "num_gpus": 4,
                "benchmark_duration": {"unit": "sec", "avg": 900.0},
                "total_token_throughput": {"unit": "tokens/sec", "avg": 500000.0},
                "inter_token_latency": {"unit": "ms", "p50": 5.0, "p90": 10.0},
                "failed_requests": 0,
                "metadata": {
                    "submission_valid": False,
                    "metric_duration_coverage": 0.42,
                    "error_fraction": 0.05,
                },
            }
        ),
        encoding="utf-8",
    )
    res_invalid = parse_aiperf_agentx_json(p_invalid)
    assert res_invalid.x_value == pytest.approx(200.0)
    assert res_invalid.extra_metrics["submission_valid"] is False
    assert res_invalid.extra_metrics["metric_duration_coverage"] == pytest.approx(0.42)
    assert res_invalid.extra_metrics["error_fraction"] == pytest.approx(0.05)
    assert res_invalid.failed_requests >= 1
    bad_sample = res_invalid.to_bench_sample("c16", "mid_knee", concurrency=16)
    assert bad_sample.is_stable is False
    verdict = judge_single_arm_vs_cache(bad_sample, valid_sample, NoisePolicy())
    assert verdict.verdict == "FAIL_UNSTABLE"

    # Direct active_decode_throughput_per_user override still preserves inverse_itl_p50 in extra_metrics,
    # and list-form error_summary counts failed requests.
    p_override = tmp_path / "profile_export_override.json"
    p_override.write_text(
        json.dumps(
            {
                "num_gpus": 4,
                "active_decode_throughput_per_user": 140.0,
                "total_token_throughput": {"avg": 320000.0},
                "inter_token_latency": {"p50": 8.0},
                "error_summary": [{"error_details": {"type": "HTTPError"}, "count": 3}],
            }
        ),
        encoding="utf-8",
    )
    res_ovr = parse_aiperf_agentx_json(p_override)
    assert res_ovr.x_value == pytest.approx(140.0)
    assert res_ovr.extra_metrics["inverse_itl_p50"] == pytest.approx(125.0)
    assert res_ovr.failed_requests == 3
