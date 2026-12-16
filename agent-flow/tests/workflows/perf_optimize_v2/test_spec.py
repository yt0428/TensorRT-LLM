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
    DEFAULT_MAX_CONCURRENT_LEASES,
    SiteSchemaError,
    load_and_validate_site_yaml,
    merge_site_into_task,
)
from agent_flow.workflows.perf_optimize_v2.spec.site_schema import LeaseSpec as SiteLeaseSpec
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
    assert site.environment.lease.max_concurrent_leases == DEFAULT_MAX_CONCURRENT_LEASES
    assert f"max_concurrent_leases={DEFAULT_MAX_CONCURRENT_LEASES}" in site.environment.describe()
    assert SiteLeaseSpec.from_dict(site.environment.lease.to_dict()) == site.environment.lease
    assert (
        SiteLeaseSpec.from_dict({"provider": "slurm_ssh", "max_nodes": 2}).max_concurrent_leases
        == DEFAULT_MAX_CONCURRENT_LEASES
    )

    # Explicit max_concurrent_leases round-trips and invalid values are rejected.
    multi_raw = _site_dict()
    multi_raw["environment"]["lease"]["max_concurrent_leases"] = 3
    multi_file = tmp_path / "multi_lease_site.yaml"
    multi_file.write_text(yaml.safe_dump(multi_raw), encoding="utf-8")
    multi_site = load_and_validate_site_yaml(multi_file)
    assert multi_site.environment is not None and multi_site.environment.lease is not None
    assert multi_site.environment.lease.max_concurrent_leases == 3
    assert multi_site.environment.lease.to_dict()["max_concurrent_leases"] == 3
    assert (
        SiteLeaseSpec.from_dict(multi_site.environment.lease.to_dict()).max_concurrent_leases == 3
    )

    for bad_val in (0, -2, True, "3"):
        bad_leases = _site_dict()
        bad_leases["environment"]["lease"]["max_concurrent_leases"] = bad_val
        bad_leases_file = tmp_path / "bad_max_leases.yaml"
        bad_leases_file.write_text(yaml.safe_dump(bad_leases), encoding="utf-8")
        with pytest.raises(SiteSchemaError, match="max_concurrent_leases"):
            load_and_validate_site_yaml(bad_leases_file)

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
        "SUBMIT_JOB",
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
    assert DECISIONS_BY_ROLE["challenger"] == ("OK", "REVISE", "REJECT", "ESCALATE_HUMAN")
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
    assert payload["autonomy"] == "unattended"
    assert payload["manifest"]["autonomy"] == "unattended"


def test_task_spec_autonomy_defaults_unattended_and_validates_modes() -> None:
    default_spec, default_errs = validate_task_dict(_base_task_dict(), check_external_files=False)
    assert default_errs == []
    assert default_spec is not None
    assert default_spec.autonomy == "unattended"
    assert default_spec.to_dict()["autonomy"] == "unattended"
    assert build_run_manifest(default_spec)["autonomy"] == "unattended"

    sup_raw = {**_base_task_dict(), "autonomy": "supervised"}
    sup_spec, sup_errs = validate_task_dict(sup_raw, check_external_files=False)
    assert sup_errs == []
    assert sup_spec is not None
    assert sup_spec.autonomy == "supervised"

    bad_raw = {**_base_task_dict(), "autonomy": "manual_invalid"}
    bad_spec, bad_errs = validate_task_dict(bad_raw, check_external_files=False)
    assert bad_spec is None
    assert any("autonomy" in err for err in bad_errs)


def test_cli_control_subcommands_approve_pause_resume_stop_and_overrides(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from agent_flow.workflows.perf_optimize_v2.run.orchestrator import (
        drain_approval_decisions,
        is_paused,
        is_stop_requested,
        write_pending_approval,
    )

    ws = tmp_path / "ws_ctrl"

    # pause -> monitor status -> resume
    assert run_cli(["pause", "--workspace", str(ws), "--reason", "check thermal drift"]) == 0
    capsys.readouterr()
    assert is_paused(ws) == (True, "check thermal drift")

    assert run_cli(["monitor", "status", "--workspace", str(ws), "--json"]) == 0
    mon_paused = json.loads(capsys.readouterr().out)
    assert mon_paused["paused"] is True
    assert mon_paused["pause_reason"] == "check thermal drift"

    assert run_cli(["resume", "--workspace", str(ws)]) == 0
    capsys.readouterr()
    assert is_paused(ws) == (False, "")

    # stop (--force + --reason)
    assert run_cli(["stop", "--workspace", str(ws), "--force", "--reason", "lease expiring"]) == 0
    capsys.readouterr()
    assert is_stop_requested(ws) == (True, True, "lease expiring")

    # approve --list / --grant / --reject
    write_pending_approval(
        ws,
        "h2-land-1",
        {
            "task_id": "land-1",
            "approval_required_paths": ["cpp/core.cu"],
            "summary": "Shared core patch",
        },
    )
    write_pending_approval(
        ws,
        "h2-land-2",
        {
            "task_id": "land-2",
            "approval_required_paths": ["cpp/other.cu"],
            "summary": "Second patch",
        },
    )
    assert run_cli(["approve", "--workspace", str(ws), "--list", "--json"]) == 0
    pending_list = json.loads(capsys.readouterr().out)
    assert [item["approval_id"] for item in pending_list] == ["h2-land-1", "h2-land-2"]

    assert (
        run_cli(
            [
                "approve",
                "--workspace",
                str(ws),
                "--id",
                "h2-land-1",
                "--grant",
                "--note",
                "looks solid",
                "--json",
            ]
        )
        == 0
    )
    grant_out = json.loads(capsys.readouterr().out)
    assert grant_out["granted"] is True
    assert grant_out["decision"] == "granted"

    assert (
        run_cli(
            [
                "approve",
                "--workspace",
                str(ws),
                "--id",
                "h2-land-2",
                "--reject",
                "--reason",
                "too invasive",
            ]
        )
        == 0
    )
    capsys.readouterr()

    drained = drain_approval_decisions(ws)
    assert len(drained) == 2
    by_aid = {d["approval_id"]: d for d in drained}
    assert by_aid["h2-land-1"]["granted"] is True
    assert by_aid["h2-land-1"]["note"] == "looks solid"
    assert by_aid["h2-land-1"]["approval_required_paths"] == ["cpp/core.cu"]
    assert by_aid["h2-land-2"]["granted"] is False
    assert by_aid["h2-land-2"]["note"] == "too invasive"

    # CLI --supervised / --unattended override task.yaml autonomy in dry-run preview.
    site_file = tmp_path / "site.yaml"
    site_file.write_text(yaml.safe_dump(_site_dict()), encoding="utf-8")
    task_raw = _base_task_dict()
    del task_raw["identity"]["trtllm_repo_path"]
    task_file = tmp_path / "task.yaml"
    task_file.write_text(yaml.safe_dump(task_raw), encoding="utf-8")

    rc_sup = run_cli(
        [
            "--task",
            str(task_file),
            "--site",
            str(site_file),
            "--workspace",
            str(tmp_path / "ws_sup"),
            "--supervised",
            "--dry-run",
            "--skip-commit-check",
        ]
    )
    assert rc_sup == 0
    sup_preview = json.loads(capsys.readouterr().out)
    assert sup_preview["autonomy"] == "supervised"
    assert sup_preview["manifest"]["autonomy"] == "supervised"


def test_cli_spawn_monitor_and_build_spool_executor_x_f1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import shutil
    import subprocess

    from agent_flow.workflows.perf_optimize_v2.cli import (
        _resolve_reference_recipes_dir,
        _spawn_monitor_companion,
    )
    from agent_flow.workflows.perf_optimize_v2.execution.executor_bridge import (
        ENV_MOUNT_MAP,
        MountPathMapper,
    )

    ws = tmp_path / "campaign-demo"

    # 1. --spawn-monitor gracefully skips without crashing when devin-orch is absent.
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert _spawn_monitor_companion(ws) is False
    assert "devin-orch" in capsys.readouterr().err

    # 2. --spawn-monitor invokes devin-orch spawn with expected read-only Monitor Companion args.
    spawned_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        spawned_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="spawned monitor-1\n", stderr="")

    real_subprocess_run = subprocess.run
    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/local/bin/devin-orch" if name == "devin-orch" else None
    )
    monkeypatch.setattr(subprocess, "run", _fake_run)
    assert _spawn_monitor_companion(ws) is True
    assert len(spawned_cmds) == 1
    cmd = spawned_cmds[0]
    assert cmd[:4] == ["/usr/local/bin/devin-orch", "spawn", "--title", "Monitor: campaign-demo"]
    assert "--no-reply" in cmd
    assert str(ws.resolve()) in cmd
    assert "--mode" in cmd
    mode_idx = cmd.index("--mode")
    assert cmd[mode_idx + 1] == "bypass"
    assert "--prompt" in cmd
    prompt_text = cmd[cmd.index("--prompt") + 1]
    assert 'json.load(sys.stdin)["session_id"]' in prompt_text
    assert '--to "$MY_SID"' in prompt_text
    assert 'MY_ID="$(devin-orch whoami)"' not in prompt_text

    # Execute the exact --poll-cmd embedded in the Monitor Companion prompt to verify quoting.
    poll_marker = "--poll-cmd '"
    assert poll_marker in prompt_text
    poll_cmd = prompt_text.split(poll_marker, 1)[1].split("'\n```", 1)[0]
    poll_run = real_subprocess_run(
        ["bash", "-c", poll_cmd],
        capture_output=True,
        text=True,
        check=True,
    )
    poll_data = json.loads(poll_run.stdout)
    assert poll_data["state"] == "RUNNING"
    assert poll_data["milestones_count"] == 0
    assert poll_data["pending_approvals"] == []

    # Verify SKILL.md Monitor Companion template matches --mode bypass and JSON session_id parsing.
    skill_md = (
        Path(__file__).resolve().parents[3] / ".devin" / "skills" / "perf-optimize-v2" / "SKILL.md"
    )
    skill_text = skill_md.read_text(encoding="utf-8")
    assert "--mode bypass" in skill_text
    assert 'json.load(sys.stdin)["session_id"]' in skill_text
    assert 'MY_ID="$(devin-orch whoami)"' not in skill_text

    # 3. MountPathMapper and --reference-recipes-dir auto-detection work cleanly.
    monkeypatch.delenv(ENV_MOUNT_MAP, raising=False)
    mapper = MountPathMapper.parse("/shared=/mnt/local-shared")
    assert mapper.has_remote("/shared/spools/bench")
    assert mapper.to_local("/shared/spools/bench") == Path("/mnt/local-shared/spools/bench")

    task_dir = tmp_path / "campaign_bundle"
    task_dir.mkdir()
    site_file = task_dir / "site.yaml"
    site_file.write_text(yaml.safe_dump(_site_dict()), encoding="utf-8")
    task_file = task_dir / "task.yaml"
    task_file.write_text(yaml.safe_dump(_base_task_dict()), encoding="utf-8")
    assert _resolve_reference_recipes_dir(task_file, None) is None

    auto_refs = task_dir / "reference_recipes"
    auto_refs.mkdir()
    assert _resolve_reference_recipes_dir(task_file, None) == auto_refs.resolve()

    explicit_refs = tmp_path / "custom_recipes"
    explicit_refs.mkdir()
    assert _resolve_reference_recipes_dir(task_file, explicit_refs) == explicit_refs.resolve()

    # Dry-run includes resolved reference_recipes_dir in JSON preview.
    capsys.readouterr()
    rc_dry = run_cli(
        [
            "--task",
            str(task_file),
            "--site",
            str(site_file),
            "--workspace",
            str(tmp_path / "ws_ref_dry"),
            "--dry-run",
            "--skip-commit-check",
            "--reference-recipes-dir",
            str(explicit_refs),
        ]
    )
    assert rc_dry == 0
    dry_preview = json.loads(capsys.readouterr().out)
    assert dry_preview["reference_recipes_dir"] == str(explicit_refs.resolve())


def test_cli_no_auto_lease_flag_and_live_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from agent_flow.workflows.perf_optimize_v2.cli import build_parser
    from agent_flow.workflows.perf_optimize_v2.run.workflow import (
        PerfOptimizeV2Workflow,
        WorkflowResult,
    )

    parser = build_parser()
    parsed_default = parser.parse_args(["--task", "task.yaml"])
    assert parsed_default.no_auto_lease is False

    parsed_disabled = parser.parse_args(["--task", "task.yaml", "--no-auto-lease"])
    assert parsed_disabled.no_auto_lease is True

    site_file = tmp_path / "site.yaml"
    site_file.write_text(yaml.safe_dump(_site_dict()), encoding="utf-8")
    task_raw = _base_task_dict()
    del task_raw["identity"]["trtllm_repo_path"]
    task_file = tmp_path / "task.yaml"
    task_file.write_text(yaml.safe_dump(task_raw), encoding="utf-8")

    observed: list[bool] = []

    def _capture_run(self: PerfOptimizeV2Workflow) -> WorkflowResult:
        observed.append(self.enable_auto_lease)
        pf = self.preflight()
        report = self.deliver("done")
        return WorkflowResult(
            verdict="done",
            workspace=self.workspace,
            report_path=report,
            preflight=pf,
            frontier_version=0,
            e2e_reconcile_owed=0,
        )

    monkeypatch.setattr(PerfOptimizeV2Workflow, "run", _capture_run)
    monkeypatch.setenv("PERFOPT_LEASE_JOB_ID", "424242")

    # Live slurm_lease_spool mode enables enable_auto_lease=True by default.
    rc_on = run_cli(
        [
            "--task",
            str(task_file),
            "--site",
            str(site_file),
            "--workspace",
            str(tmp_path / "ws_auto_on"),
            "--skip-commit-check",
        ]
    )
    assert rc_on == 0
    capsys.readouterr()

    # --no-auto-lease explicitly disables enable_auto_lease.
    rc_off = run_cli(
        [
            "--task",
            str(task_file),
            "--site",
            str(site_file),
            "--workspace",
            str(tmp_path / "ws_auto_off"),
            "--skip-commit-check",
            "--no-auto-lease",
        ]
    )
    assert rc_off == 0
    capsys.readouterr()

    assert observed == [True, False]


def test_cli_multi_site_dry_run_and_arch_mismatch_rejection(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from agent_flow.workflows.perf_optimize_v2.cli import build_parser

    parser = build_parser()
    parsed_single = parser.parse_args(["--task", "task.yaml", "--site", "site_a.yaml"])
    assert parsed_single.site == [Path("site_a.yaml")]
    parsed_multi = parser.parse_args(
        ["--task", "task.yaml", "--site", "site_a.yaml", "--site", "site_b.yaml"]
    )
    assert parsed_multi.site == [Path("site_a.yaml"), Path("site_b.yaml")]

    def _make_site_payload(arch: str, *, storage_mode: str, spool: str, provider: str) -> dict:
        raw = _site_dict()
        raw["device"]["arch"] = arch
        raw["environment"]["storage_mode"] = storage_mode
        raw["environment"]["sessions"] = [
            {"name": "bench-pool", "spool": spool, "pool": "bench", "nodes": 2, "gpus_per_node": 4}
        ]
        raw["environment"]["lease"]["provider"] = provider
        raw["environment"]["lease"]["storage_mode"] = storage_mode
        return raw

    site_a_file = tmp_path / "site_a.yaml"
    site_a_file.write_text(
        yaml.safe_dump(
            _make_site_payload(
                "sm_103",
                storage_mode="shared_fs",
                spool="/shared/site-a/spools/bench",
                provider="slurm_broker",
            )
        ),
        encoding="utf-8",
    )
    site_b_file = tmp_path / "site_b.yaml"
    site_b_file.write_text(
        yaml.safe_dump(
            _make_site_payload(
                "sm_103",
                storage_mode="shared_fs",
                spool="/shared/site-b/spools/bench",
                provider="slurm_ssh",
            )
        ),
        encoding="utf-8",
    )
    site_mismatch_file = tmp_path / "site_wrong_arch.yaml"
    site_mismatch_file.write_text(
        yaml.safe_dump(
            _make_site_payload(
                "sm_107",
                storage_mode="node_local",
                spool="/shared/site-c/spools/bench",
                provider="slurm_ssh",
            )
        ),
        encoding="utf-8",
    )

    task_raw = _base_task_dict()
    task_raw["identity"]["arch"] = "sm_103"
    del task_raw["identity"]["trtllm_repo_path"]
    task_file = tmp_path / "task.yaml"
    task_file.write_text(yaml.safe_dump(task_raw), encoding="utf-8")

    # 1. Single --site dry-run keeps existing schema without extra_sites.
    rc_single = run_cli(
        [
            "--task",
            str(task_file),
            "--site",
            str(site_a_file),
            "--workspace",
            str(tmp_path / "ws_single"),
            "--dry-run",
            "--skip-commit-check",
        ]
    )
    assert rc_single == 0
    single_out = json.loads(capsys.readouterr().out)
    assert "extra_sites" not in single_out

    # 2. Repeatable --site dry-run validates both sites and reports extra_sites metadata.
    rc_multi = run_cli(
        [
            "--task",
            str(task_file),
            "--site",
            str(site_a_file),
            "--site",
            str(site_b_file),
            "--workspace",
            str(tmp_path / "ws_multi"),
            "--dry-run",
            "--skip-commit-check",
        ]
    )
    assert rc_multi == 0
    multi_out = json.loads(capsys.readouterr().out)
    assert multi_out["mode"] == "dry-run"
    assert multi_out["extra_sites"] == [
        {
            "arch": "sm_103",
            "path": str(site_b_file.resolve()),
            "site_id": "site_b",
            "storage_mode": "shared_fs",
        }
    ]

    # 3. Extra site with mismatched device.arch (sm_107 vs task sm_103) fails fast.
    rc_mismatch = run_cli(
        [
            "--task",
            str(task_file),
            "--site",
            str(site_a_file),
            "--site",
            str(site_mismatch_file),
            "--workspace",
            str(tmp_path / "ws_mismatch"),
            "--dry-run",
            "--skip-commit-check",
        ]
    )
    assert rc_mismatch == 2
    err_text = capsys.readouterr().err
    assert "sm_107" in err_text
    assert "sm_103" in err_text

    # Even when task.yaml explicitly specifies device.arch, mismatched extra site is still rejected.
    task_with_dev = {**task_raw, "device": {"arch": "sm_103", "gpus_per_node": 4}}
    task_with_dev_file = tmp_path / "task_with_dev.yaml"
    task_with_dev_file.write_text(yaml.safe_dump(task_with_dev), encoding="utf-8")
    rc_mismatch_dev = run_cli(
        [
            "--task",
            str(task_with_dev_file),
            "--site",
            str(site_a_file),
            "--site",
            str(site_mismatch_file),
            "--workspace",
            str(tmp_path / "ws_mismatch_dev"),
            "--dry-run",
            "--skip-commit-check",
        ]
    )
    assert rc_mismatch_dev == 2
    assert "sm_107" in capsys.readouterr().err


def test_cli_multi_site_live_wiring_and_access_preflight_degradation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from agent_flow.workflows.perf_optimize_v2.execution.executor_bridge import AgentDrivenExecutor
    from agent_flow.workflows.perf_optimize_v2.run import workflow as wf_mod
    from agent_flow.workflows.perf_optimize_v2.run.workflow import (
        PerfOptimizeV2Workflow,
        WorkflowResult,
    )

    mnt_a = tmp_path / "mnt_a"
    mnt_b = tmp_path / "mnt_b"
    (mnt_a / "spools" / "bench").mkdir(parents=True)
    (mnt_b / "spools" / "bench").mkdir(parents=True)

    site_a_raw = _site_dict()
    site_a_raw["device"]["arch"] = "sm_103"
    site_a_raw["device"]["interconnect"] = "ib"
    site_a_raw["environment"]["storage_mode"] = "shared_fs"
    site_a_raw["environment"]["sessions"] = [
        {"name": "bench-a", "spool": "/shared/a/spools/bench", "pool": "bench", "nodes": 2}
    ]
    site_a_raw["environment"]["lease"] = {
        "provider": "slurm_broker",
        "partition": "batch",
        "account": "perf-acct",
        "max_nodes": 4,
        "max_concurrent_leases": 2,
        "helper_extra_args": ["--cluster", "cluster-a"],
        "storage_mode": "shared_fs",
    }
    site_a_raw["environment"]["access"] = {
        "skill": "primary-access",
        "helper_cmd": ["/opt/bin/slurm-broker"],
        "check_cmd": ["/opt/bin/slurm-broker", "status", "cluster-a"],
        "mount_map": {"/shared/a": str(mnt_a)},
        "poll_interval_s": 20.0,
    }
    site_a_file = tmp_path / "site_a.yaml"
    site_a_file.write_text(yaml.safe_dump(site_a_raw), encoding="utf-8")

    site_b_raw = _site_dict()
    site_b_raw["device"]["arch"] = "sm_103"
    site_b_raw["device"]["interconnect"] = "roce"
    site_b_raw["environment"]["storage_mode"] = "shared_fs"
    site_b_raw["environment"]["sessions"] = [
        {"name": "bench-b", "spool": "/shared/b/spools/bench", "pool": "bench", "nodes": 4}
    ]
    site_b_raw["environment"]["lease"] = {
        "provider": "slurm_ssh",
        "partition": "gpu-part",
        "account": "perf-acct",
        "max_nodes": 8,
        "max_concurrent_leases": 3,
        "storage_mode": "shared_fs",
    }
    site_b_raw["environment"]["access"] = {
        "skill": "secondary-access",
        "helper_cmd": ["/opt/venv/bin/python", "/opt/helpers/slurm_ssh.py"],
        "check_cmd": ["/opt/venv/bin/python", "/opt/helpers/slurm_ssh.py", "check"],
        "mount_map": {"/shared/b": str(mnt_b)},
        "poll_interval_s": 240.0,
    }
    site_b_file = tmp_path / "site_b.yaml"
    site_b_file.write_text(yaml.safe_dump(site_b_raw), encoding="utf-8")

    task_raw = _base_task_dict()
    task_raw["identity"]["arch"] = "sm_103"
    del task_raw["identity"]["trtllm_repo_path"]
    task_file = tmp_path / "task.yaml"
    task_file.write_text(yaml.safe_dump(task_raw), encoding="utf-8")

    checked_skills: list[str] = []
    fail_skills: set[str] = {"secondary-access"}

    def _fake_eval_access(
        access_spec: object, **_kw: object
    ) -> tuple[bool, str, dict[str, object]]:
        skill = str(getattr(access_spec, "skill", "") or "")
        checked_skills.append(skill)
        if skill in fail_skills:
            return False, f"{skill} tunnel down", {"ok": False}
        return True, "", {"ok": True}

    monkeypatch.setattr(wf_mod, "_evaluate_access_preflight", _fake_eval_access)

    captured_execs: list[AgentDrivenExecutor] = []

    def _capture_run(self: PerfOptimizeV2Workflow) -> WorkflowResult:
        pf = self.preflight()
        assert isinstance(self.spool_executor, AgentDrivenExecutor)
        captured_execs.append(self.spool_executor)
        report = self.deliver("done")
        return WorkflowResult(
            verdict="done",
            workspace=self.workspace,
            report_path=report,
            preflight=pf,
            frontier_version=0,
            e2e_reconcile_owed=0,
        )

    monkeypatch.setattr(PerfOptimizeV2Workflow, "run", _capture_run)

    # 1. Primary passes, extra site fails access preflight -> warning + ops_memory unhealthy degradation.
    rc = run_cli(
        [
            "--task",
            str(task_file),
            "--site",
            str(site_a_file),
            "--site",
            str(site_b_file),
            "--workspace",
            str(tmp_path / "ws_live_degrade"),
            "--skip-commit-check",
        ]
    )
    assert rc == 0
    captured_io = capsys.readouterr()
    assert "site_b" in captured_io.err
    assert "healthy=False" in captured_io.err
    assert checked_skills == ["primary-access", "secondary-access"]
    assert len(captured_execs) == 1
    snap = captured_execs[0].resource_snapshot()
    assert snap["executor"] == "agent_driven"
    assert snap["preferred_healthy_site"] == "site_a"
    assert snap["unavailable_sites"] == ["site_b"]
    assert snap["sites"]["site_b"]["unavailable"] is True

    # 2. Primary fails access preflight -> fail-fast RuntimeError!
    checked_skills.clear()
    fail_skills.add("primary-access")
    with pytest.raises(RuntimeError, match="primary-access tunnel down"):
        run_cli(
            [
                "--task",
                str(task_file),
                "--site",
                str(site_a_file),
                "--site",
                str(site_b_file),
                "--workspace",
                str(tmp_path / "ws_live_primary_fail"),
                "--skip-commit-check",
            ]
        )
    assert checked_skills == ["primary-access"]

    # 3. --skip-access-check bypasses preflight for both primary and extra sites.
    checked_skills.clear()
    rc_skip = run_cli(
        [
            "--task",
            str(task_file),
            "--site",
            str(site_a_file),
            "--site",
            str(site_b_file),
            "--workspace",
            str(tmp_path / "ws_live_skip"),
            "--skip-commit-check",
            "--skip-access-check",
        ]
    )
    assert rc_skip == 0
    capsys.readouterr()
    assert checked_skills == []


def test_site_lease_segment_and_use_segment_validation(tmp_path: Path) -> None:
    """Verify environment.lease accepts optional segment and use_segment and rejects invalid types."""
    from agent_flow.workflows.perf_optimize_v2.spec.site_schema import LEASE_KEYS

    assert "segment" in LEASE_KEYS
    assert "use_segment" in LEASE_KEYS

    site_raw = _site_dict()
    site_raw["environment"]["lease"]["segment"] = 3
    site_raw["environment"]["lease"]["use_segment"] = True
    site_file = tmp_path / "site_seg.yaml"
    site_file.write_text(yaml.safe_dump(site_raw), encoding="utf-8")

    site = load_and_validate_site_yaml(site_file)
    assert site.environment is not None and site.environment.lease is not None
    assert site.environment.lease.segment == 3
    assert site.environment.lease.use_segment is True
    assert site.environment.lease.to_dict()["segment"] == 3
    assert site.environment.lease.to_dict()["use_segment"] is True
    assert SiteLeaseSpec.from_dict(site.environment.lease.to_dict()) == site.environment.lease

    # Defaults omit segment/use_segment and round-trip cleanly.
    default_lease = SiteLeaseSpec.from_dict({"provider": "native_slurm"})
    assert default_lease.segment is None
    assert default_lease.use_segment is False
    assert SiteLeaseSpec.from_dict(default_lease.to_dict()) == default_lease

    # Invalid values fail schema validation fast.
    for bad_patch in ({"segment": 0}, {"segment": True}, {"use_segment": "yes"}):
        with pytest.raises(SiteSchemaError):
            SiteLeaseSpec.from_dict({"provider": "native_slurm", **bad_patch})


def test_site_lease_multi_node_mode_validation_and_defaults(tmp_path: Path) -> None:
    """Verify environment.lease.multi_node_mode defaults to 'auto', round-trips, and rejects invalid values."""
    from agent_flow.workflows.perf_optimize_v2.spec.site_schema import LEASE_KEYS

    assert "multi_node_mode" in LEASE_KEYS

    # Backward compatibility: YAML omitting multi_node_mode defaults to 'auto'.
    default_lease = SiteLeaseSpec.from_dict({"provider": "native_slurm"})
    assert default_lease.multi_node_mode == "auto"
    assert default_lease.to_dict()["multi_node_mode"] == "auto"
    assert SiteLeaseSpec.from_dict(default_lease.to_dict()) == default_lease

    for mode in ("auto", "gang", "multistep"):
        site_raw = _site_dict()
        site_raw["environment"]["lease"]["multi_node_mode"] = mode
        site_file = tmp_path / f"site_{mode}.yaml"
        site_file.write_text(yaml.safe_dump(site_raw), encoding="utf-8")
        site = load_and_validate_site_yaml(site_file)
        assert site.environment is not None and site.environment.lease is not None
        assert site.environment.lease.multi_node_mode == mode
        assert site.environment.lease.to_dict()["multi_node_mode"] == mode
        assert SiteLeaseSpec.from_dict(site.environment.lease.to_dict()) == site.environment.lease

    for bad_mode in ("hybrid", 123, True):
        bad_raw = _site_dict()
        bad_raw["environment"]["lease"]["multi_node_mode"] = bad_mode
        bad_file = tmp_path / f"site_bad_{bad_mode}.yaml"
        bad_file.write_text(yaml.safe_dump(bad_raw), encoding="utf-8")
        with pytest.raises(SiteSchemaError, match="multi_node_mode"):
            load_and_validate_site_yaml(bad_file)


def test_site_lease_idle_release_validation_and_defaults(tmp_path: Path) -> None:
    """Verify idle_release_{multi,single}node_s defaults, round-trip, and validation."""
    from agent_flow.workflows.perf_optimize_v2.spec.site_schema import (
        DEFAULT_IDLE_RELEASE_MULTINODE_S,
        DEFAULT_IDLE_RELEASE_SINGLENODE_S,
        LEASE_KEYS,
    )

    assert "idle_release_multinode_s" in LEASE_KEYS
    assert "idle_release_singlenode_s" in LEASE_KEYS
    assert DEFAULT_IDLE_RELEASE_MULTINODE_S == 300.0
    assert DEFAULT_IDLE_RELEASE_SINGLENODE_S == 600.0

    # Backward compatibility: omitting both keys keeps 300s / 600s defaults.
    default_lease = SiteLeaseSpec.from_dict({"provider": "native_slurm"})
    assert default_lease.idle_release_multinode_s == 300.0
    assert default_lease.idle_release_singlenode_s == 600.0
    assert default_lease.to_dict()["idle_release_multinode_s"] == 300.0
    assert default_lease.to_dict()["idle_release_singlenode_s"] == 600.0
    assert SiteLeaseSpec.from_dict(default_lease.to_dict()) == default_lease

    # Custom positive values and 0 (disabled) round-trip cleanly through site.yaml.
    for multi_s, single_s in ((180, 450.5), (0, 0)):
        site_raw = _site_dict()
        site_raw["environment"]["lease"]["idle_release_multinode_s"] = multi_s
        site_raw["environment"]["lease"]["idle_release_singlenode_s"] = single_s
        site_file = tmp_path / f"site_idle_{multi_s}_{single_s}.yaml"
        site_file.write_text(yaml.safe_dump(site_raw), encoding="utf-8")
        site = load_and_validate_site_yaml(site_file)
        assert site.environment is not None and site.environment.lease is not None
        assert site.environment.lease.idle_release_multinode_s == float(multi_s)
        assert site.environment.lease.idle_release_singlenode_s == float(single_s)
        assert SiteLeaseSpec.from_dict(site.environment.lease.to_dict()) == site.environment.lease

    for key in ("idle_release_multinode_s", "idle_release_singlenode_s"):
        for bad_val in (-1, -0.5, "300s", True):
            with pytest.raises(SiteSchemaError, match=key):
                SiteLeaseSpec.from_dict({"provider": "native_slurm", key: bad_val})


def test_site_schema_executor_role_and_cli_ten_slot_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """validate_agents_block accepts agents.roles.executor and CLI defaults to 10 slots."""
    from agent_flow.workflows.perf_optimize_v2.cli import DEFAULT_MAX_PARALLEL_TASKS, build_parser
    from agent_flow.workflows.perf_optimize_v2.run.workflow import PerfOptimizeV2Workflow
    from agent_flow.workflows.perf_optimize_v2.spec.site_schema import validate_agents_block

    # 1. validate_agents_block default known_roles includes "executor".
    errors: list[str] = []
    agents_block = {
        "defaults": {"backend": "devin", "model": "gemini-4-neon-xhigh"},
        "roles": {
            "executor": {
                "backend": "codex",
                "model": "gpt-5.4",
                "reasoning_effort": "medium",
            }
        },
    }
    validated = validate_agents_block(agents_block, errors)
    assert errors == []
    assert validated["roles"]["executor"]["backend"] == "codex"

    # Full site.yaml and task.yaml validation passes with agents.roles.executor.
    site_raw = _site_dict()
    site_raw["agents"] = agents_block
    site_file = tmp_path / "site_exec.yaml"
    site_file.write_text(yaml.safe_dump(site_raw), encoding="utf-8")
    loaded_site = load_and_validate_site_yaml(site_file)
    assert loaded_site.agents["roles"]["executor"]["model"] == "gpt-5.4"

    task_raw = _base_task_dict()
    task_file = tmp_path / "task_exec.yaml"
    task_file.write_text(yaml.safe_dump(task_raw), encoding="utf-8")
    loaded_task = load_and_validate_task_yaml(task_file, site_path=site_file)
    resolved = resolve_role_agents(loaded_task.raw)
    assert resolved["executor"].backend == "codex"
    assert resolved["executor"].model == "gpt-5.4"

    # 2. CLI defaults: DEFAULT_MAX_PARALLEL_TASKS == 10 and --no-executor / --no-worktree-gc flags.
    assert DEFAULT_MAX_PARALLEL_TASKS == 10
    parser = build_parser()
    parsed_default = parser.parse_args(["--task", str(task_file)])
    assert parsed_default.max_parallel_tasks == 10
    assert parsed_default.no_executor is False
    assert parsed_default.no_worktree_gc is False

    parsed_disabled = parser.parse_args(
        ["--task", str(task_file), "--no-executor", "--no-worktree-gc"]
    )
    assert parsed_disabled.no_executor is True
    assert parsed_disabled.no_worktree_gc is True

    # 3. CLI dry-run resolves executor role by default and omits it under --no-executor.
    ws_dry = tmp_path / "ws_dry_exec"
    rc = run_cli(
        [
            "--task",
            str(task_file),
            "--site",
            str(site_file),
            "--workspace",
            str(ws_dry),
            "--dry-run",
            "--skip-commit-check",
        ]
    )
    assert rc == 0
    preview = json.loads(capsys.readouterr().out)
    assert "executor" in preview["roles"]
    assert preview["roles"]["executor"]["backend"] == "codex"

    # 4. Live CLI wires enable_executor=False and enable_worktree_gc=False when flags set.
    captured: list[dict[str, object]] = []

    def _capture_run(self: PerfOptimizeV2Workflow) -> object:
        captured.append(
            {
                "max_parallel": self.max_parallel,
                "enable_executor": self.enable_executor,
                "enable_worktree_gc": self.enable_worktree_gc,
                "roles": sorted(self.role_agents),
            }
        )
        return type(
            "_Res",
            (),
            {
                "verdict": "done",
                "frontier_version": 0,
                "e2e_reconcile_owed": 0,
                "report_path": ws_dry / "optimization_report.md",
            },
        )()

    monkeypatch.setattr(PerfOptimizeV2Workflow, "run", _capture_run)
    rc2 = run_cli(
        [
            "--task",
            str(task_file),
            "--site",
            str(site_file),
            "--workspace",
            str(tmp_path / "ws_flags"),
            "--skip-commit-check",
            "--skip-access-check",
            "--no-auto-lease",
            "--no-executor",
            "--no-worktree-gc",
        ]
    )
    assert rc2 == 0
    assert len(captured) == 1
    assert captured[0]["max_parallel"] == 10
    assert captured[0]["enable_executor"] is False
    assert captured[0]["enable_worktree_gc"] is False
    assert "executor" not in captured[0]["roles"]  # type: ignore[operator]


def test_noise_gate_tradeoff_fields_defaults_overrides_and_validation() -> None:
    """NoiseGateSpec accepts optional tradeoff_net_pct and max_tradeoff_regress_pct with validation."""
    raw = _base_task_dict()
    spec_default, errs = validate_task_dict(raw)
    assert errs == [] and spec_default is not None
    assert spec_default.gates.noise.tradeoff_net_pct == 1.0
    assert spec_default.gates.noise.max_tradeoff_regress_pct == 2.5

    raw_override = _base_task_dict()
    raw_override["gates"] = {
        "noise": {
            "rule": "3se",
            "min_rel_pct": 1.0,
            "gray_zone_pct": 2.5,
            "tradeoff_net_pct": 1.5,
            "max_tradeoff_regress_pct": 2.0,
        }
    }
    spec_override, errs_ov = validate_task_dict(raw_override)
    assert errs_ov == [] and spec_override is not None
    assert spec_override.gates.noise.tradeoff_net_pct == 1.5
    assert spec_override.gates.noise.max_tradeoff_regress_pct == 2.0
    assert spec_override.gates.noise.to_dict()["tradeoff_net_pct"] == 1.5
    assert spec_override.gates.noise.to_dict()["max_tradeoff_regress_pct"] == 2.0

    raw_bad = _base_task_dict()
    raw_bad["gates"] = {"noise": {"tradeoff_net_pct": -1.0, "max_tradeoff_regress_pct": -0.5}}
    spec_bad, errs_bad = validate_task_dict(raw_bad)
    assert spec_bad is None
    assert any("tradeoff_net_pct" in e for e in errs_bad)
    assert any("max_tradeoff_regress_pct" in e for e in errs_bad)


def test_l2_milestone_natural_al_min_disagg_validation_and_scenario_sha1_stability() -> None:
    """L2AccuracySpec supports natural_al_min_disagg (float>=0 / skip / waive) without changing scenario_sha1."""
    base_raw = _base_task_dict()
    base_spec, base_errs = validate_task_dict(base_raw, check_external_files=False)
    assert base_errs == [] and base_spec is not None

    for valid_val, expected in ((2.4, 2.4), (0, 0.0), ("skip", "skip"), ("WAIVE", "waive")):
        raw = _base_task_dict()
        raw["gates"] = {
            "accuracy": {
                "l2_milestone": {
                    "benchmark": "gsm8k",
                    "natural_al_min": 3.0,
                    "natural_al_min_disagg": valid_val,
                }
            }
        }
        spec, errs = validate_task_dict(raw, check_external_files=False)
        assert errs == [], f"unexpected errors for {valid_val!r}: {errs}"
        assert spec is not None
        assert spec.gates.accuracy.l2_milestone.natural_al_min == 3.0
        assert spec.gates.accuracy.l2_milestone.natural_al_min_disagg == expected
        assert spec.gates.accuracy.l2_milestone.to_dict()["natural_al_min_disagg"] == expected
        assert spec.scenario.scenario_sha1 == base_spec.scenario.scenario_sha1

    for bad_val in (-0.5, "ignore", True):
        raw_bad = _base_task_dict()
        raw_bad["gates"] = {"accuracy": {"l2_milestone": {"natural_al_min_disagg": bad_val}}}
        spec_bad, errs_bad = validate_task_dict(raw_bad, check_external_files=False)
        assert spec_bad is None
        assert any("natural_al_min_disagg" in e for e in errs_bad)
