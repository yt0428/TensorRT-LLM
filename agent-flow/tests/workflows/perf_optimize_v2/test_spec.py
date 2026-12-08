# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU unit tests for perf_optimize_v2 specs, role routing, decisions, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from agent_flow.workflows.perf_optimize_v2.agents.decisions import (
    DECISIONS,
    DECISIONS_BY_ROLE,
    DecisionValidationError,
    render_ending_section,
    validate_decision_payload,
)
from agent_flow.workflows.perf_optimize_v2.agents.roles import (
    ROLES,
    AgentConfigError,
    resolve_role_agents,
)
from agent_flow.workflows.perf_optimize_v2.cli import (
    CommitIdentity,
    WorkspaceLockedError,
    claim_workspace,
    resolve_commit_identity,
    run_cli,
    trial_commit,
)
from agent_flow.workflows.perf_optimize_v2.spec.site_schema import (
    SiteSchemaError,
    load_and_validate_site_yaml,
    merge_site_into_task,
)
from agent_flow.workflows.perf_optimize_v2.spec.task_schema import (
    AiperfAgentxConfig,
    CustomCmdConfig,
    IbcTrtllmConfig,
    TaskSchemaError,
    TrtllmBenchConfig,
    build_run_manifest,
    load_and_validate_task_yaml,
    validate_task_dict,
    verify_run_manifest,
)


def _base_task_dict(
    *,
    harness: str = "aiperf_agentx",
    harness_config: dict | None = None,
) -> dict:
    return {
        "identity": {
            "checkpoint_path": "/models/mistral-large-4",
            "arch": "sm_107",
            "trtllm_repo_path": "/repos/TensorRT-LLM",
            "base_ref": "upstream/main",
        },
        "scenario": {
            "harness": harness,
            "harness_config": (
                harness_config if harness_config is not None else {"preset": "agentx_v2"}
            ),
            "metric_policy": {
                "x_axis": "interactivity_tok_s_user",
                "y_axis": "throughput_tok_s_gpu",
                "count_cached_tokens": True,
            },
            "invariants": {"max_seq_len": 1048576},
        },
    }


def _site_dict() -> dict:
    return {
        "trtllm_repo_path": "/cluster/TensorRT-LLM",
        "device": {
            "arch": "sm_107",
            "gpu_name": "VR200",
            "gpu_memory_gib": 288,
            "gpus_per_node": 8,
            "interconnect": "nvswitch",
        },
        "environment": {
            "kind": "slurm_lease_spool",
            "python": "/opt/venv/bin/python",
            "container_image": "nvcr.io/nvidia/trtllm:latest",
            "autotuner_cache_dir": "/shared/cache/autotuner",
            "triton_cache_dir": "/shared/cache/triton",
            "env": {"NCCL_DEBUG": "WARN"},
            "sessions": [
                {
                    "name": "bench-pool",
                    "spool": "/shared/spools/bench",
                    "pool": "bench",
                    "nodes": 2,
                    "gpus_per_node": 8,
                    "time_limit": "4h",
                    "handover_lead": "30m",
                },
                {
                    "name": "dev-pool",
                    "spool": "/shared/spools/dev",
                    "pool": "dev",
                    "nodes": 1,
                    "gpus_per_node": 8,
                },
            ],
            "lease": {
                "provider": "slurm_ssh",
                "partition": "gpu-part",
                "account": "perf-acct",
                "max_nodes": 4,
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


# ---------------------------------------------------------------- site schema
def test_site_yaml_validates_pools_caches_and_lease(tmp_path: Path) -> None:
    site_file = tmp_path / "vr200.yaml"
    site_file.write_text(yaml.safe_dump(_site_dict()), encoding="utf-8")

    site = load_and_validate_site_yaml(site_file)
    assert site.device is not None
    assert site.device.arch == "sm_107"
    assert site.environment is not None
    assert len(site.environment.bench_sessions()) == 1
    assert len(site.environment.dev_sessions()) == 1
    bench = site.environment.bench_sessions()[0]
    dev = site.environment.dev_sessions()[0]
    assert bench.exclusive is True
    assert bench.to_modeling_v2_role() == "gates"
    assert dev.exclusive is False
    assert dev.to_modeling_v2_role() == "work"
    eff_env = site.environment.effective_env()
    assert eff_env["TLLM_AUTOTUNER_CACHE_DIR"] == "/shared/cache/autotuner"
    assert eff_env["TRITON_CACHE_DIR"] == "/shared/cache/triton"
    assert eff_env["NCCL_DEBUG"] == "WARN"
    assert "spoolctl submit" in site.environment.describe()
    assert site.environment.lease is not None
    assert site.environment.lease.provider == "slurm_ssh"

    # Custom site-defined slug providers are also accepted; malformed slugs are rejected.
    custom_raw = _site_dict()
    custom_raw["environment"]["lease"]["provider"] = "cluster-a"
    custom_file = tmp_path / "custom_site.yaml"
    custom_file.write_text(yaml.safe_dump(custom_raw), encoding="utf-8")
    custom_site = load_and_validate_site_yaml(custom_file)
    assert custom_site.environment is not None and custom_site.environment.lease is not None
    assert custom_site.environment.lease.provider == "cluster-a"

    bad_provider = _site_dict()
    bad_provider["environment"]["lease"]["provider"] = "Bad Provider!"
    bad_provider_file = tmp_path / "bad_provider.yaml"
    bad_provider_file.write_text(yaml.safe_dump(bad_provider), encoding="utf-8")
    with pytest.raises(SiteSchemaError, match="provider"):
        load_and_validate_site_yaml(bad_provider_file)


def test_site_yaml_rejects_unknown_key_with_hint(tmp_path: Path) -> None:
    raw = _site_dict()
    raw["environment"]["autotuner_cach_dir"] = "/typo"
    site_file = tmp_path / "bad_site.yaml"
    site_file.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(SiteSchemaError) as exc_info:
        load_and_validate_site_yaml(site_file)
    msg = str(exc_info.value)
    assert "unknown key 'environment.autotuner_cach_dir'" in msg
    assert "autotuner_cache_dir" in msg


def test_merge_site_into_task_inherits_repo_and_keeps_explicit_arch(tmp_path: Path) -> None:
    site_file = tmp_path / "site.yaml"
    site_file.write_text(yaml.safe_dump(_site_dict()), encoding="utf-8")
    site = load_and_validate_site_yaml(site_file)

    task_raw = _base_task_dict()
    del task_raw["identity"]["trtllm_repo_path"]
    task_raw["agents"] = {
        "roles": {"planner": {"model": "claude-opus-5-5", "backend": "claude-code"}}
    }
    merged = merge_site_into_task(site, task_raw)

    assert merged["identity"]["trtllm_repo_path"] == "/cluster/TensorRT-LLM"
    assert merged["agents"]["defaults"]["backend"] == "devin"
    assert merged["agents"]["roles"]["planner"]["backend"] == "claude-code"

    spec, errors = validate_task_dict(merged)
    assert errors == []
    assert spec is not None
    assert spec.device is not None and spec.device.arch == "sm_107"


def test_merge_site_does_not_silently_infer_missing_arch(tmp_path: Path) -> None:
    site_file = tmp_path / "site.yaml"
    site_file.write_text(yaml.safe_dump(_site_dict()), encoding="utf-8")
    site = load_and_validate_site_yaml(site_file)

    task_raw = _base_task_dict()
    del task_raw["identity"]["arch"]
    merged = merge_site_into_task(site, task_raw)
    spec, errors = validate_task_dict(merged)
    assert spec is None
    assert any("identity.arch" in e for e in errors)


def test_task_arch_mismatch_with_site_device_fails() -> None:
    task_raw = _base_task_dict()
    task_raw["identity"]["arch"] = "sm_100"
    merged = merge_site_into_task(_site_dict(), task_raw)
    spec, errors = validate_task_dict(merged)
    assert spec is None
    assert any("conflicts with 'device.arch'" in e for e in errors)


# ------------------------------------------------------------ task schema
def test_task_closed_key_rejection_and_no_features_allowed_whitelist() -> None:
    raw = _base_task_dict()
    raw["identityy"] = {}
    raw["search_space"] = {"features_allowed": ["mtp"]}
    spec, errors = validate_task_dict(raw)
    assert spec is None
    joined = "\n".join(errors)
    assert "unknown key 'identityy'" in joined
    assert "identity" in joined
    assert "unknown key 'search_space.features_allowed'" in joined


def test_polymorphic_harness_aiperf_agentx_forbids_isl_osl_and_hashes_external_file(
    tmp_path: Path,
) -> None:
    # 1. aiperf_agentx rejects isl/osl as unknown keys.
    bad = _base_task_dict(
        harness="aiperf_agentx",
        harness_config={"preset": "agentx_v2", "isl": 4096, "osl": 1024},
    )
    spec_bad, errors_bad = validate_task_dict(bad)
    assert spec_bad is None
    assert any("isl" in e for e in errors_bad)
    assert any("osl" in e for e in errors_bad)

    # 2. aiperf_agentx works without isl/osl and incorporates external config_file bytes into sha1.
    ext_cfg = tmp_path / "agentx_profile.yaml"
    ext_cfg.write_text("workload: agentx\nduration_s: 3600\n", encoding="utf-8")
    task_file = tmp_path / "task.yaml"
    raw = _base_task_dict(
        harness="aiperf_agentx",
        harness_config={"config_file": "agentx_profile.yaml", "duration_s": 3600},
    )
    task_file.write_text(yaml.safe_dump(raw), encoding="utf-8")

    spec1 = load_and_validate_task_yaml(task_file)
    assert isinstance(spec1.scenario.harness_config, AiperfAgentxConfig)
    assert spec1.scenario.external_config_sha256 is not None
    sha1_before = spec1.scenario.scenario_sha1

    # Mutate one value in the external YAML file -> scenario_sha1 MUST change!
    ext_cfg.write_text("workload: agentx\nduration_s: 1800\n", encoding="utf-8")
    spec2 = load_and_validate_task_yaml(task_file)
    assert spec2.scenario.scenario_sha1 != sha1_before

    # Missing external config_file must fail validation.
    ext_cfg.unlink()
    with pytest.raises(TaskSchemaError, match="does not exist"):
        load_and_validate_task_yaml(task_file)


def test_polymorphic_harnesses_trtllm_bench_ibc_and_custom_cmd(tmp_path: Path) -> None:
    # trtllm_bench
    tb_raw = _base_task_dict(
        harness="trtllm_bench",
        harness_config={"isl": 8192, "osl": 1024, "concurrency_grid": [1, 8, 64]},
    )
    tb_spec, tb_err = validate_task_dict(tb_raw)
    assert tb_err == []
    assert isinstance(tb_spec.scenario.harness_config, TrtllmBenchConfig)

    # trtllm_bench missing isl/osl/dataset/config_file fails
    tb_bad = _base_task_dict(harness="trtllm_bench", harness_config={"streaming": True})
    _, tb_bad_err = validate_task_dict(tb_bad)
    assert any("trtllm_bench" in e for e in tb_bad_err)

    # ibc_trtllm
    ibc_raw = _base_task_dict(
        harness="ibc_trtllm",
        harness_config={"preset": "disagg_2p1d", "mode": "gen_only", "rate_matching": True},
    )
    ibc_spec, ibc_err = validate_task_dict(ibc_raw)
    assert ibc_err == []
    assert isinstance(ibc_spec.scenario.harness_config, IbcTrtllmConfig)
    assert ibc_spec.scenario.harness_config.mode == "gen_only"

    # custom_cmd with external config file
    script_cfg = tmp_path / "custom.json"
    script_cfg.write_text('{"n": 100}\n', encoding="utf-8")
    cc_raw = _base_task_dict(
        harness="custom_cmd",
        harness_config={
            "command": "python bench.py --cfg custom.json",
            "config_file": str(script_cfg),
            "timeout_s": 600,
        },
    )
    cc_spec, cc_err = validate_task_dict(cc_raw)
    assert cc_err == []
    assert isinstance(cc_spec.scenario.harness_config, CustomCmdConfig)
    assert cc_spec.scenario.external_config_sha256 is not None


def test_objective_search_space_bans_budget_defaults_and_manifest() -> None:
    raw = _base_task_dict()
    raw["search_space"] = {
        "deployments": ["agg", "disagg"],
        "gpu_budget_per_instance": {"min": 4, "max": 16},
        "approaches": ["config", "code", "kernel"],
        "bans": ["lossy_quantization", "replace_draft_weights"],
        "code_policy": {
            "auto_allowed_paths": ["tensorrt_llm/_torch/models/"],
            "approval_required_paths": ["tensorrt_llm/_torch/pyexecutor/"],
            "denied_paths": ["tensorrt_llm/usage/"],
        },
        "seed_configs": [{"name": "seed0", "tp": 8}],
    }
    spec, errors = validate_task_dict(raw)
    assert errors == []
    assert spec is not None

    # Objective defaults to unconstrained full_pareto with empty target_regimes.
    assert spec.objective.mode == "full_pareto"
    assert spec.objective.target_regimes == ()
    assert spec.objective.constraints == {}
    assert spec.objective.reference_frontier is None

    # Budget defaults to None caps and notify (never auto-stop on low ROI).
    assert spec.budget.max_gpu_hours is None
    assert spec.budget.max_wall_hours is None
    assert spec.budget.min_marginal_roi_pct is None
    assert spec.budget.low_roi_action == "notify"

    # Bans & code policy path classification.
    assert spec.search_space.bans == ("lossy_quantization", "replace_draft_weights")
    cp = spec.search_space.code_policy
    assert cp.classify_path("tensorrt_llm/usage/metrics.py") == "denied"
    assert cp.classify_path("tensorrt_llm/_torch/pyexecutor/model_engine.py") == "approval_required"
    assert cp.classify_path("tensorrt_llm/_torch/models/modeling_mistral.py") == "auto_allowed"
    assert cp.classify_path("cpp/kernels/foo.cu") == "outside"

    manifest = build_run_manifest(spec, adapter_sha1="abc123", base_commit="deadbeef")
    assert manifest["scenario_sha1"] == spec.scenario.scenario_sha1
    assert manifest["adapter_sha1"] == "abc123"
    assert verify_run_manifest(manifest, manifest) == []

    drifted = {**manifest, "scenario_sha1": "0" * 40}
    mismatches = verify_run_manifest(manifest, drifted)
    assert any("scenario_sha1" in m for m in mismatches)


# --------------------------------------------------------------- roles & decisions
def test_role_routing_explicit_and_rejects_implicit_inheritance() -> None:
    cfg = {
        "agents": {
            "defaults": {"backend": "devin", "model": "gemini-4-neon-xhigh"},
            "roles": {
                "challenger": {
                    "backend": "claude-code",
                    "model": "claude-opus-5-5",
                    "reasoning_effort": "max",
                }
            },
        }
    }
    resolved = resolve_role_agents(cfg)
    assert set(resolved) == set(ROLES)
    assert resolved["planner"].backend == "devin"
    assert resolved["planner"].model == "gemini-4-neon-xhigh"
    assert resolved["analyst"].read_only is True
    assert resolved["analyst"].stateless is False
    assert resolved["challenger"].backend == "claude-code"
    assert resolved["challenger"].stateless is True
    assert resolved["challenger"].read_only is True
    assert resolved["optimizer"].read_only is False

    # Missing agents block must fail (no host fallback).
    with pytest.raises(AgentConfigError):
        resolve_role_agents({})

    # Cross-backend override without its own model must fail.
    bad_cross = {
        "agents": {
            "defaults": {"backend": "devin", "model": "gemini-4-neon-xhigh"},
            "roles": {"optimizer": {"backend": "codex"}},
        }
    }
    with pytest.raises(AgentConfigError, match="optimizer"):
        resolve_role_agents(bad_cross)


def test_decisions_table_renders_prompts_and_validates_payloads() -> None:
    assert set(DECISIONS) == set(ROLES)
    assert DECISIONS_BY_ROLE["optimizer"] == (
        "CANDIDATE_READY",
        "WAITING_JOB",
        "SPLIT_NEEDED",
        "HYPOTHESIS_FALSIFIED",
        "BLOCKED",
    )
    assert DECISIONS_BY_ROLE["analyst"] == (
        "ANALYSIS_READY",
        "IMPLEMENTATION_FIXABLE",
        "HYPOTHESIS_FALSIFIED",
        "REGIME_SHIFTED",
        "BLOCKED",
    )
    assert DECISIONS_BY_ROLE["challenger"] == ("OK", "REVISE", "ESCALATE_HUMAN")
    assert DECISIONS_BY_ROLE["planner"] == ("GRAPH_UPDATED", "ESCALATE", "DONE")

    ending = render_ending_section("optimizer")
    for name in DECISIONS_BY_ROLE["optimizer"]:
        assert f"`{name}`" in ending

    ok_wait = validate_decision_payload(
        "optimizer",
        {
            "decision": "WAITING_JOB",
            "summary": "submitted nsys capture job",
            "job_id": "job-42",
            "fork_from": "sess-1",
            "resume_hint": "check sqlite trace",
        },
    )
    assert ok_wait["job_id"] == "job-42"

    # WAITING_JOB without job_id fails.
    with pytest.raises(DecisionValidationError, match="job_id"):
        validate_decision_payload("optimizer", {"decision": "WAITING_JOB", "summary": "oops"})

    # challenger REVISE requires objections.
    with pytest.raises(DecisionValidationError, match="objections"):
        validate_decision_payload("challenger", {"decision": "REVISE", "summary": "needs fix"})

    # Unknown extra key fails closed-key validation.
    with pytest.raises(DecisionValidationError, match="unknown key"):
        validate_decision_payload(
            "planner",
            {"decision": "DONE", "summary": "finished", "bogus_field": 123},
        )


# ------------------------------------------------------------------------ CLI
def test_cli_dry_run_site_merge_lock_and_subcommands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    site_file = tmp_path / "site.yaml"
    site_file.write_text(yaml.safe_dump(_site_dict()), encoding="utf-8")

    task_raw = _base_task_dict()
    del task_raw["identity"]["trtllm_repo_path"]
    task_file = tmp_path / "task.yaml"
    task_file.write_text(yaml.safe_dump(task_raw), encoding="utf-8")

    ws = tmp_path / "ws"
    rc = run_cli(
        [
            "--task",
            str(task_file),
            "--site",
            str(site_file),
            "--workspace",
            str(ws),
            "--dry-run",
            "--skip-commit-check",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "dry-run"
    assert out["manifest"]["identity"]["trtllm_repo_path"] == "/cluster/TensorRT-LLM"
    assert set(out["roles"]) == set(ROLES)

    # Exclusive flock rejects second claim on same workspace.
    lock_ws = tmp_path / "locked_ws"
    handle = claim_workspace(lock_ws)
    try:
        with pytest.raises(WorkspaceLockedError):
            claim_workspace(lock_ws)
    finally:
        handle.close()

    # Subcommands: feedback, monitor status, metrics.
    assert run_cli(["feedback", "--workspace", str(ws), "--now", "focus on C400A"]) == 0
    capsys.readouterr()
    assert run_cli(["monitor", "--workspace", str(ws), "status", "--json"]) == 0
    mon_json = json.loads(capsys.readouterr().out)
    assert mon_json["e2e_reconcile_owed"] == 0
    assert run_cli(["metrics", "--workspace", str(ws)]) == 0
    met_json = json.loads(capsys.readouterr().out)
    assert met_json["operating_points"] == 0


def test_cli_commit_identity_and_trial_commit_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Perf Bot"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "perfbot@nvidia.com"], check=True
    )
    monkeypatch.delenv("PERF_OPT_GIT_NAME", raising=False)
    monkeypatch.delenv("PERF_OPT_GIT_EMAIL", raising=False)
    monkeypatch.delenv("MV2FLOW_GIT_NAME", raising=False)
    monkeypatch.delenv("MV2FLOW_GIT_EMAIL", raising=False)

    identity = resolve_commit_identity(repo)
    assert identity == CommitIdentity(name="Perf Bot", email="perfbot@nvidia.com")
    assert trial_commit(identity) == []

    # Full CLI --dry-run WITH real commit pre-flight check enabled.
    task_raw = _base_task_dict()
    task_raw["identity"]["trtllm_repo_path"] = str(repo)
    task_raw["agents"] = {"defaults": {"backend": "devin", "model": "gemini-4-neon-xhigh"}}
    task_file = tmp_path / "task.yaml"
    task_file.write_text(yaml.safe_dump(task_raw), encoding="utf-8")

    rc = run_cli(["--task", str(task_file), "--workspace", str(tmp_path / "ws"), "--dry-run"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["commit_identity"] == "Perf Bot <perfbot@nvidia.com>"
