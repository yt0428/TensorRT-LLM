# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU unit tests for ``execution/tcb.py`` zero-trust verification and fault attribution."""

from __future__ import annotations

import dataclasses

import pytest

from agent_flow.workflows.perf_optimize_v2.execution import (
    INFRA_EXIT_CODES,
    RunSpec,
    build_run_spec,
    classify_failure_attribution,
    compute_config_sha256,
    compute_exec_recipe_sha1,
    verify_run_provenance,
)

FULL_COMMIT = "abcdef1234567890abcdef1234567890abcdef12"
SCENARIO_SHA1 = "11223344556677889900aabbccddeeff00112233"


def test_run_spec_immutability_hashing_canonical_digests_and_roundtrip() -> None:
    """RunSpec is frozen, hashable, key-order invariant, and round-trips through dict."""
    cfg_a = {"tensor_parallel_size": 4, "nested": {"b": 2, "a": 1}, "max_batch_size": 32}
    cfg_b = {"max_batch_size": 32, "nested": {"a": 1, "b": 2}, "tensor_parallel_size": 4}
    assert compute_config_sha256(cfg_a) == compute_config_sha256(cfg_b)
    assert len(compute_config_sha256(cfg_a)) == 64

    recipe_a = {
        "mode": "gang_py_rsh",
        "segment": 2,
        "env": {"AIPERF_HTTP_KEEPALIVE_TIMEOUT": "4"},
        "serving_config": {"max_batch_size": 32},
    }
    recipe_b = {
        "env": {"AIPERF_HTTP_KEEPALIVE_TIMEOUT": "4"},
        "segment": 2,
        "mode": "gang_py_rsh",
        "serving_config": {"max_batch_size": 256},
        "model_config": {"dtype": "fp8"},
    }
    assert compute_exec_recipe_sha1(recipe_a) == compute_exec_recipe_sha1(recipe_b)
    assert len(compute_exec_recipe_sha1(recipe_a)) == 40
    assert compute_exec_recipe_sha1("raw-recipe-v1") != compute_exec_recipe_sha1("raw-recipe-v2")

    spec1 = build_run_spec(
        run_id="run-001",
        task_id="opt-moe",
        expected_commit_sha=FULL_COMMIT,
        config_payload=cfg_a,
        scenario_sha1=SCENARIO_SHA1,
        exec_recipe_id="distilled_nvl72_gang_py_rsh",
        exec_recipe_payload=recipe_a,
        expected_gpus=8,
        deployment="agg",
        locked_env={"TRTLLM_FORCE_ACCEPT": "0", "TRTLLM_PRECISION_LOCK": "fp8"},
    )
    spec2 = build_run_spec(
        run_id="run-001",
        task_id="opt-moe",
        expected_commit_sha=FULL_COMMIT,
        config_payload=cfg_b,
        scenario_sha1=SCENARIO_SHA1,
        exec_recipe_id="distilled_nvl72_gang_py_rsh",
        exec_recipe_payload=recipe_b,
        expected_gpus=8,
        deployment="agg",
        locked_env={"TRTLLM_PRECISION_LOCK": "fp8", "TRTLLM_FORCE_ACCEPT": "0"},
    )

    assert len(spec1.nonce) == 32
    assert spec1.nonce != spec2.nonce
    assert spec1.expected_config_sha256 == spec2.expected_config_sha256
    assert spec1.exec_recipe_sha1 == spec2.exec_recipe_sha1
    assert spec1.locked_env == (
        ("TRTLLM_FORCE_ACCEPT", "0"),
        ("TRTLLM_PRECISION_LOCK", "fp8"),
    )
    assert isinstance(hash(spec1), int)
    assert {spec1: "ok"}[spec1] == "ok"

    with pytest.raises(dataclasses.FrozenInstanceError):
        spec1.expected_gpus = 4  # type: ignore[misc]

    restored = RunSpec.from_dict(spec1.to_dict())
    assert restored == spec1
    assert hash(restored) == hash(spec1)
    assert restored.locked_env_dict() == {
        "TRTLLM_FORCE_ACCEPT": "0",
        "TRTLLM_PRECISION_LOCK": "fp8",
    }


def test_run_spec_rejects_invalid_fields() -> None:
    """RunSpec validates non-empty IDs, non-negative integer GPUs, and legal deployment."""
    with pytest.raises(ValueError, match="run_id"):
        build_run_spec(
            run_id="   ",
            task_id="t1",
            expected_commit_sha=FULL_COMMIT,
            scenario_sha1=SCENARIO_SHA1,
            exec_recipe_id="r1",
            expected_gpus=4,
        )
    with pytest.raises(ValueError, match="expected_gpus"):
        build_run_spec(
            run_id="r1",
            task_id="t1",
            expected_commit_sha=FULL_COMMIT,
            scenario_sha1=SCENARIO_SHA1,
            exec_recipe_id="r1",
            expected_gpus=-1,
        )
    with pytest.raises(ValueError, match="deployment"):
        build_run_spec(
            run_id="r1",
            task_id="t1",
            expected_commit_sha=FULL_COMMIT,
            scenario_sha1=SCENARIO_SHA1,
            exec_recipe_id="r1",
            expected_gpus=4,
            deployment="hybrid",
        )


def test_verify_run_provenance_all_six_conditions() -> None:
    """Zero-trust provenance verification enforces commit, config, nonce, locked_env, gpus, drift."""
    spec = build_run_spec(
        run_id="run-verify-1",
        task_id="opt-attn",
        expected_commit_sha=FULL_COMMIT,
        config_payload={"tensor_parallel_size": 4, "max_batch_size": 64},
        scenario_sha1=SCENARIO_SHA1,
        exec_recipe_id="distilled_single_node_spool",
        exec_recipe_payload={"mode": "single_node_spool", "idle_release_s": 600},
        expected_gpus=4,
        deployment="agg",
        locked_env={"TRTLLM_QUANT_MODE": "fp8", "TRTLLM_ACCEPT_LOCK": "strict"},
    )

    good_provenance = {
        "commit_sha": FULL_COMMIT[:12],
        "config_sha256": spec.expected_config_sha256,
        "nonce": spec.nonce,
        "env": {
            "TRTLLM_QUANT_MODE": "fp8",
            "TRTLLM_ACCEPT_LOCK": "strict",
            "PATH": "/usr/bin",
        },
        "actual_gpus": 4,
        "exec_recipe_sha1": spec.exec_recipe_sha1,
    }
    ok_res = verify_run_provenance(
        spec, good_provenance, baseline_recipe_sha1=spec.exec_recipe_sha1
    )
    assert ok_res.ok is True
    assert bool(ok_res) is True
    assert ok_res.provenance_ok is True
    assert ok_res.recipe_drifted is False
    assert ok_res.violations == ()
    assert ok_res.recommended_action == "accept"

    # 1. commit_sha too short (<12) or mismatched.
    short_sha = verify_run_provenance(spec, {**good_provenance, "commit_sha": FULL_COMMIT[:11]})
    assert short_sha.ok is False
    assert short_sha.provenance_ok is False
    assert any("length >= 12" in v for v in short_sha.violations)

    wrong_sha = verify_run_provenance(spec, {**good_provenance, "commit_sha": "0" * 40})
    assert wrong_sha.ok is False
    assert any("commit_sha mismatch" in v for v in wrong_sha.violations)

    # 2. config_sha256 mismatch (passes if omitted, fails if carried and mismatched).
    bad_cfg = verify_run_provenance(spec, {**good_provenance, "config_sha256": "f" * 64})
    assert bad_cfg.ok is False
    assert any("config_sha256 mismatch" in v for v in bad_cfg.violations)
    no_cfg = {k: v for k, v in good_provenance.items() if k != "config_sha256"}
    assert verify_run_provenance(spec, no_cfg).ok is True

    # 3. nonce mismatch (anti-replay).
    bad_nonce = verify_run_provenance(spec, {**good_provenance, "nonce": "0" * 32})
    assert bad_nonce.ok is False
    assert any("nonce mismatch" in v for v in bad_nonce.violations)

    # 4. locked_env tampered or missing.
    tampered_env = verify_run_provenance(
        spec,
        {
            **good_provenance,
            "env": {"TRTLLM_QUANT_MODE": "int4_lossy", "TRTLLM_ACCEPT_LOCK": "strict"},
        },
    )
    assert tampered_env.ok is False
    assert any("TRTLLM_QUANT_MODE" in v and "tampered" in v for v in tampered_env.violations)

    missing_env = verify_run_provenance(
        spec,
        {k: v for k, v in good_provenance.items() if k != "env"},
    )
    assert missing_env.ok is False
    assert any("missing runtime 'env'" in v for v in missing_env.violations)

    # 5. actual_gpus mismatch.
    bad_gpus = verify_run_provenance(spec, {**good_provenance, "actual_gpus": 8})
    assert bad_gpus.ok is False
    assert any("actual_gpus mismatch" in v for v in bad_gpus.violations)

    # 6. recipe_drifted detected against baseline_recipe_sha1 -> flags paired A/B check.
    other_recipe_sha1 = compute_exec_recipe_sha1({"mode": "gang_py_rsh", "segment": 4})
    drifted = verify_run_provenance(spec, good_provenance, baseline_recipe_sha1=other_recipe_sha1)
    assert drifted.ok is False
    assert drifted.provenance_ok is True
    assert drifted.recipe_drifted is True
    assert drifted.recommended_action == "NEED_AB_SANITY"
    assert any("paired A/B" in v for v in drifted.violations)


def test_classify_failure_attribution_logits_and_candidate_traceback() -> None:
    """logits_ok=False and tracebacks inside candidate_diff_files always indict the candidate."""
    logits_fail = classify_failure_attribution(
        stage_reached="accuracy",
        rc=137,
        stderr_tail="NCCL timeout happened later",
        candidate_diff_files=["tensorrt_llm/_torch/moe/router.py"],
        logits_ok=False,
    )
    assert logits_fail.blame == "CANDIDATE_FAULT"
    assert logits_fail.deduct_candidate_attempt is True

    tb_stderr = (
        "Traceback (most recent call last):\n"
        '  File "/workspace/TensorRT-LLM/tensorrt_llm/_torch/moe/router.py", line 88, in forward\n'
        "    raise RuntimeError('shape mismatch not found')\n"
        "RuntimeError: shape mismatch not found\n"
    )
    tb_fail = classify_failure_attribution(
        stage_reached="warmup",
        rc=137,
        stderr_tail=tb_stderr,
        candidate_diff_files=["tensorrt_llm/_torch/moe/router.py"],
        logits_ok=None,
    )
    assert tb_fail.blame == "CANDIDATE_FAULT"
    assert tb_fail.deduct_candidate_attempt is True
    assert "router.py" in tb_fail.reason


@pytest.mark.parametrize("rc", sorted(INFRA_EXIT_CODES))
def test_classify_failure_attribution_infra_exit_codes(rc: int) -> None:
    """Known infrastructure exit codes classify as INFRA_FAULT without burning retries."""
    verdict = classify_failure_attribution(
        stage_reached="launch",
        rc=rc,
        stderr_tail="",
        candidate_diff_files=["tensorrt_llm/_torch/models/modeling_sample.py"],
    )
    assert verdict.blame == "INFRA_FAULT"
    assert verdict.deduct_candidate_attempt is False
    assert verdict.recommended_action == "dispatch_executor"


@pytest.mark.parametrize(
    "stderr_snippet",
    [
        "OSError: [Errno 521] Stale file handle on shared mount",
        "mca_btl_tcp_endpoint_complete_connect failed",
        "NIXL_ERR_BACKEND: RDMA QP transition failed",
        "sbatch: error: Requested node configuration is Reserved for maintenance",
        "OSError: [Errno 5] Input/output error reading checkpoint",
        "huggingface_hub.errors.OfflineModeIsEnabled: cannot reach hub",
        "ssh_exchange_identification: write: Broken pipe",
        "NVRM: Xid (PCI:0000:1b:00): 79, GPU has fallen off the bus",
        "NCCL WARN Call to connect returned Connection refused",
        "bash: line 4: trtllm-serve: command not found",
        "cuDevicePrimaryCtxRetain failed: CUDA_ERROR_OUT_OF_MEMORY (CUDA error)",
        "PRTE has lost communication with a remote daemon. Daemon exit status: 1",
    ],
)
def test_classify_failure_attribution_infra_stderr_signatures(stderr_snippet: str) -> None:
    """Every canonical infrastructure stderr signature routes to INFRA_FAULT."""
    verdict = classify_failure_attribution(
        stage_reached="bench",
        rc=1,
        stderr_tail=stderr_snippet,
        candidate_diff_files=["tensorrt_llm/_torch/attention/flash.py"],
    )
    assert verdict.blame == "INFRA_FAULT"
    assert verdict.deduct_candidate_attempt is False
    assert verdict.recommended_action == "dispatch_executor"


def test_classify_failure_attribution_ambiguous_need_ab_and_validation() -> None:
    """Recipe drift + severe perf drop or unattributed startup failure yields AMBIGUOUS_NEED_AB."""
    drifted_drop = classify_failure_attribution(
        stage_reached="bench",
        rc=0,
        stderr_tail="",
        recipe_drifted=True,
        perf_drop_pct=-18.4,
    )
    assert drifted_drop.blame == "AMBIGUOUS_NEED_AB"
    assert drifted_drop.deduct_candidate_attempt is False
    assert drifted_drop.recommended_action == "run_ab_baseline_sanity"

    startup_mystery = classify_failure_attribution(
        stage_reached="startup",
        rc=2,
        stderr_tail="server exited before readiness without stack trace",
        candidate_diff_files=["tensorrt_llm/_torch/moe/fused_moe.py"],
    )
    assert startup_mystery.blame == "AMBIGUOUS_NEED_AB"
    assert startup_mystery.deduct_candidate_attempt is False

    # Same perf drop WITHOUT recipe drift indicts candidate.
    clean_drop = classify_failure_attribution(
        stage_reached="bench",
        rc=0,
        stderr_tail="",
        recipe_drifted=False,
        perf_drop_pct=-22.0,
    )
    assert clean_drop.blame == "CANDIDATE_FAULT"
    assert clean_drop.deduct_candidate_attempt is True

    with pytest.raises(ValueError, match="stage_reached"):
        classify_failure_attribution(stage_reached="bogus_stage", rc=1, stderr_tail="")
