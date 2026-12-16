# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU unit tests for ``agents/decisions.py`` closed-set decision schemas."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from agent_flow.workflows.perf_optimize_v2.agents.decisions import (
    DECISIONS_BY_ROLE,
    DecisionValidationError,
    decision_spec,
    finishing_decisions,
    load_decision_file,
    render_ending_section,
    urgent_decisions,
    validate_decision_payload,
)
from agent_flow.workflows.perf_optimize_v2.agents.roles import (
    EXECUTOR_ROLE,
    PLANNER_ROLES,
    RESERVED_OPS_ROLES,
    ROLES,
    WORKER_ROLES,
    resolve_role_agents,
)


def test_optimizer_candidate_ready_accepts_agg_serving_config_and_disagg_spec(
    tmp_path: Path,
) -> None:
    """CANDIDATE_READY accepts first-class Agg serving_config and Disagg 3P1D disagg_spec."""
    spec = decision_spec("optimizer", "CANDIDATE_READY")
    for expected_key in (
        "deployment",
        "serving_config",
        "disagg_spec",
        "concurrency",
        "point_id",
        "topology",
        "regime",
        "gpus",
    ):
        assert expected_key in spec.optional_keys

    # 1. Agg candidate with inline serving_config mapping.
    agg_payload = validate_decision_payload(
        "optimizer",
        {
            "decision": "CANDIDATE_READY",
            "summary": "Fused MoE epilogue for Agg DEP4",
            "commit_sha": "deadbeef1234",
            "deployment": "AGG",
            "serving_config": {
                "tensor_parallel_size": 4,
                "pipeline_parallel_size": 1,
                "moe_expert_parallel_size": 4,
                "enable_attention_dp": True,
                "max_batch_size": 32,
            },
            "concurrency": 64,
            "point_id": "agg_dep4_c64",
            "topology": "agg_dep4_mbs32",
            "regime": "mid_knee",
            "gpus": 4,
        },
    )
    assert agg_payload["deployment"] == "agg"
    assert agg_payload["serving_config"]["enable_attention_dp"] is True
    assert agg_payload["concurrency"] == 64
    assert agg_payload["gpus"] == 4
    assert agg_payload["point_id"] == "agg_dep4_c64"

    # 2. Agg candidate with serving_config file path string.
    path_payload = validate_decision_payload(
        "optimizer",
        {
            "decision": "CANDIDATE_READY",
            "summary": "TP8 latency tuning with explicit YAML config path",
            "deployment": "agg",
            "serving_config": "configs/agg_tp8.yaml",
            "concurrency": 4,
            "gpus": 8,
        },
    )
    assert path_payload["serving_config"] == "configs/agg_tp8.yaml"

    # 3. Disagg 3P1D candidate with full xPyD disagg_spec (including proxy_config) via YAML file.
    disagg_yaml = tmp_path / "optimizer-a1-001.yaml"
    disagg_yaml.write_text(
        yaml.safe_dump(
            {
                "decision": "CANDIDATE_READY",
                "summary": "Optimized 3P1D disaggregated decode overlap",
                "deployment": "disagg",
                "disagg_spec": {
                    "ctx_instances": 3,
                    "gen_instances": 1,
                    "ctx_config": {"tensor_parallel_size": 4, "pipeline_parallel_size": 1},
                    "gen_config": {"tensor_parallel_size": 8, "pipeline_parallel_size": 1},
                    "proxy_config": {"ctx_router_config": {"type": "conversation"}},
                },
                "concurrency": 256,
                "point_id": "disagg_3p1d_c256",
                "topology": "3p1d_dep4_dep8",
                "regime": "max_tput",
                "gpus": 20,
            }
        ),
        encoding="utf-8",
    )
    loaded = load_decision_file(disagg_yaml, "optimizer")
    assert loaded["deployment"] == "disagg"
    assert loaded["disagg_spec"]["ctx_instances"] == 3
    assert loaded["disagg_spec"]["gen_instances"] == 1
    assert loaded["gpus"] == 20
    assert loaded["concurrency"] == 256

    ending = render_ending_section("optimizer")
    assert "serving_config" in ending
    assert "disagg_spec" in ending


@pytest.mark.parametrize(
    ("bad_fields", "match"),
    [
        ({"unknown_field": 123}, "unknown"),
        ({"deployment": "hybrid"}, "deployment"),
        ({"serving_config": {}}, "serving_config"),
        ({"serving_config": "   "}, "serving_config"),
        ({"disagg_spec": "not-a-mapping"}, "disagg_spec"),
        ({"disagg_spec": {}}, "disagg_spec"),
        ({"concurrency": 0}, "concurrency"),
        ({"concurrency": True}, "concurrency"),
        ({"gpus": -4}, "gpus"),
        ({"point_id": "  "}, "point_id"),
    ],
)
def test_optimizer_candidate_ready_rejects_invalid_eval_target_fields(
    bad_fields: dict[str, object],
    match: str,
) -> None:
    """Closed-key and type validation rejects malformed CANDIDATE_READY target fields."""
    payload = {
        "decision": "CANDIDATE_READY",
        "summary": "candidate ready",
        **bad_fields,
    }
    with pytest.raises(DecisionValidationError, match=match):
        validate_decision_payload("optimizer", payload)


def test_executor_role_registration_and_closed_set_decisions(tmp_path: Path) -> None:
    """Executor is registered as a reserved ops role with its 4 closed-set decisions."""
    assert EXECUTOR_ROLE == "executor"
    assert EXECUTOR_ROLE in ROLES
    assert EXECUTOR_ROLE in RESERVED_OPS_ROLES
    assert EXECUTOR_ROLE not in WORKER_ROLES
    assert EXECUTOR_ROLE not in PLANNER_ROLES
    assert WORKER_ROLES == ("analyst", "optimizer", "challenger")

    resolved = resolve_role_agents(
        {
            "agents": {
                "defaults": {"backend": "devin", "model": "gemini-4-neon-xhigh"},
                "roles": {
                    "executor": {
                        "backend": "codex",
                        "model": "gpt-5-codex",
                        "reasoning_effort": "high",
                    }
                },
            }
        }
    )
    assert resolved["executor"].backend == "codex"
    assert resolved["executor"].model == "gpt-5-codex"
    assert resolved["executor"].reasoning_effort == "high"
    assert resolved["executor"].read_only is False
    assert resolved["executor"].stateless is False

    assert DECISIONS_BY_ROLE["executor"] == (
        "JOB_SUBMITTED",
        "OPS_ACTION_APPLIED",
        "NEED_AB_SANITY",
        "INFRA_RESOLVED",
        "INFRA_ESCALATE",
    )

    submit_spec = decision_spec("executor", "JOB_SUBMITTED")
    assert submit_spec.finishes is True
    assert submit_spec.urgent is False
    assert submit_spec.required_keys == ("job_id", "watch_path")
    assert submit_spec.optional_keys == (
        "site_id",
        "slurm_job_id",
        "out_dir",
        "spool",
        "token",
        "exec_recipe_id",
        "exec_recipe_sha1",
        "bad_nodes",
        "env_quirks",
        "site_cooldowns",
        "note",
        "artifacts",
    )
    assert "JOB_SUBMITTED" in finishing_decisions("executor")

    submitted_payload = validate_decision_payload(
        "executor",
        {
            "decision": "JOB_SUBMITTED",
            "summary": "Dispatched candidate bench job on site-a",
            "job_id": " job-42 ",
            "watch_path": " /mnt/shared/spools/bench/done/job-42.rc ",
            "site_id": " site-a ",
            "slurm_job_id": 990123,
            "exec_recipe_id": "distilled_single_node_spool",
            "exec_recipe_sha1": "a" * 40,
            "bad_nodes": ["node-09"],
        },
    )
    assert submitted_payload["job_id"] == "job-42"
    assert submitted_payload["watch_path"] == "/mnt/shared/spools/bench/done/job-42.rc"
    assert submitted_payload["site_id"] == "site-a"
    assert submitted_payload["slurm_job_id"] == "990123"

    ops_spec = decision_spec("executor", "OPS_ACTION_APPLIED")
    assert ops_spec.finishes is True
    assert ops_spec.urgent is False
    assert ops_spec.optional_keys == (
        "bad_nodes",
        "env_quirks",
        "site_cooldowns",
        "recipe_overrides",
        "cancelled_jobs",
        "requeue_tasks",
        "rebound_jobs",
        "note",
        "artifacts",
    )

    ab_spec = decision_spec("executor", "NEED_AB_SANITY")
    assert ab_spec.finishes is True
    assert ab_spec.urgent is False
    assert ab_spec.optional_keys == ("site_id", "recipe_id", "target_task_id", "note", "artifacts")

    res_spec = decision_spec("executor", "INFRA_RESOLVED")
    assert res_spec.finishes is True
    assert res_spec.urgent is False
    assert res_spec.optional_keys == ("note", "artifacts")

    esc_spec = decision_spec("executor", "INFRA_ESCALATE")
    assert esc_spec.finishes is True
    assert esc_spec.urgent is True
    assert esc_spec.optional_keys == ("blocker", "note", "artifacts")
    assert "INFRA_ESCALATE" in urgent_decisions("executor")
    assert "OPS_ACTION_APPLIED" in finishing_decisions("executor")

    ops_payload = validate_decision_payload(
        "executor",
        {
            "decision": "OPS_ACTION_APPLIED",
            "summary": "Quarantined Xid-79 node and requeued unburned task",
            "bad_nodes": [
                {"site_id": "site-a", "node_name": "node-07", "reason": "Xid 79", "ttl_s": 14400}
            ],
            "env_quirks": [
                {
                    "site_id": "site-a",
                    "key": "triton_tmp",
                    "symptom": "Errno 521",
                    "mitigation": "Use /tmp cache",
                }
            ],
            "site_cooldowns": {"site-b": 600},
            "recipe_overrides": {"site-a": "distilled_nvl72_gang_py_rsh"},
            "cancelled_jobs": ["job-101"],
            "requeue_tasks": ["opt-moe"],
            "artifacts": ["ops_memory/bad_nodes.yaml"],
        },
    )
    assert ops_payload["decision"] == "OPS_ACTION_APPLIED"
    assert ops_payload["requeue_tasks"] == ["opt-moe"]
    assert ops_payload["site_cooldowns"] == {"site-b": 600}

    ab_yaml = tmp_path / "exec-ab.yaml"
    ab_yaml.write_text(
        yaml.safe_dump(
            {
                "decision": "NEED_AB_SANITY",
                "summary": "Recipe drifted after fabric switch; request paired A/B check",
                "site_id": " site-a ",
                "recipe_id": " distilled_nvl72_gang_py_rsh ",
                "target_task_id": " opt-moe ",
            }
        ),
        encoding="utf-8",
    )
    loaded_ab = load_decision_file(ab_yaml, "executor")
    assert loaded_ab["site_id"] == "site-a"
    assert loaded_ab["recipe_id"] == "distilled_nvl72_gang_py_rsh"
    assert loaded_ab["target_task_id"] == "opt-moe"

    ok_resolved = validate_decision_payload(
        "executor",
        {"decision": "INFRA_RESOLVED", "summary": "Transient queue spike cleared"},
    )
    assert ok_resolved["decision"] == "INFRA_RESOLVED"

    ok_esc = validate_decision_payload(
        "executor",
        {
            "decision": "INFRA_ESCALATE",
            "summary": "All configured sites are in maintenance window",
            "blocker": "Zero schedulable sites until maintenance completes",
        },
    )
    assert ok_esc["blocker"] == "Zero schedulable sites until maintenance completes"

    ending = render_ending_section("executor")
    for name in DECISIONS_BY_ROLE["executor"]:
        assert f"`{name}`" in ending


@pytest.mark.parametrize(
    ("decision", "bad_fields", "match"),
    [
        ("JOB_SUBMITTED", {"job_id": "j1"}, "watch_path"),
        ("JOB_SUBMITTED", {"watch_path": "/tmp/done.rc"}, "job_id"),
        ("JOB_SUBMITTED", {"job_id": "j1", "watch_path": "  "}, "watch_path"),
        (
            "JOB_SUBMITTED",
            {"job_id": "j1", "watch_path": "/tmp/x.rc", "slurm_job_id": True},
            "slurm_job_id",
        ),
        ("JOB_SUBMITTED", {"job_id": "j1", "watch_path": "/tmp/x.rc", "unknown_x": 1}, "unknown"),
        ("OPS_ACTION_APPLIED", {"bogus_key": 1}, "unknown"),
        ("OPS_ACTION_APPLIED", {"bad_nodes": "node-01"}, "bad_nodes"),
        ("OPS_ACTION_APPLIED", {"bad_nodes": [{}]}, "bad_nodes"),
        ("OPS_ACTION_APPLIED", {"bad_nodes": [{"node_name": "n1", "ttl_s": -5}]}, "ttl_s"),
        ("OPS_ACTION_APPLIED", {"env_quirks": ["plain-str"]}, "env_quirks"),
        ("OPS_ACTION_APPLIED", {"site_cooldowns": {"site-a": 0}}, "site_cooldowns"),
        ("OPS_ACTION_APPLIED", {"site_cooldowns": {"site-a": True}}, "site_cooldowns"),
        ("OPS_ACTION_APPLIED", {"recipe_overrides": ["not-a-map"]}, "recipe_overrides"),
        ("OPS_ACTION_APPLIED", {"cancelled_jobs": [""]}, "cancelled_jobs"),
        ("OPS_ACTION_APPLIED", {"requeue_tasks": [123]}, "requeue_tasks"),
        ("OPS_ACTION_APPLIED", {"rebound_jobs": ["not-a-map"]}, "rebound_jobs"),
        ("OPS_ACTION_APPLIED", {"rebound_jobs": {"t1": {"job_id": "j2"}}}, "watch_path"),
        ("OPS_ACTION_APPLIED", {"artifacts": "not-a-list"}, "artifacts"),
        ("NEED_AB_SANITY", {"site_id": "  "}, "site_id"),
        ("NEED_AB_SANITY", {"bad_nodes": ["n1"]}, "unknown"),
        ("INFRA_RESOLVED", {"blocker": "wrong-decision"}, "unknown"),
        ("INFRA_ESCALATE", {"blocker": ""}, "blocker"),
    ],
)
def test_executor_rejects_malformed_decision_payloads(
    decision: str,
    bad_fields: dict[str, object],
    match: str,
) -> None:
    """Closed-key and strict type checks reject malformed executor decision payloads."""
    payload = {"decision": decision, "summary": "ops update", **bad_fields}
    with pytest.raises(DecisionValidationError, match=match):
        validate_decision_payload("executor", payload)


def test_optimizer_submit_job_and_executor_rebound_jobs_decisions() -> None:
    """Optimizer SUBMIT_JOB requires request_path; Executor OPS_ACTION_APPLIED normalizes rebound_jobs."""
    submit_spec = decision_spec("optimizer", "SUBMIT_JOB")
    assert submit_spec.finishes is False
    assert submit_spec.required_keys == ("request_path",)
    assert submit_spec.optional_keys == ("fork_from", "resume_hint", "note")

    ok = validate_decision_payload(
        "optimizer",
        {
            "decision": "SUBMIT_JOB",
            "summary": "Submit dev kernel test via Executor",
            "request_path": " tasks/opt-1/dev_jobs/test/run_request.json ",
            "resume_hint": "check out/result.json",
        },
    )
    assert ok["decision"] == "SUBMIT_JOB"
    assert ok["request_path"] == "tasks/opt-1/dev_jobs/test/run_request.json"

    with pytest.raises(DecisionValidationError, match="request_path"):
        validate_decision_payload(
            "optimizer",
            {"decision": "SUBMIT_JOB", "summary": "missing request path"},
        )
    with pytest.raises(DecisionValidationError, match="request_path"):
        validate_decision_payload(
            "optimizer",
            {"decision": "SUBMIT_JOB", "summary": "blank path", "request_path": "   "},
        )
    with pytest.raises(DecisionValidationError, match="unknown"):
        validate_decision_payload(
            "optimizer",
            {
                "decision": "SUBMIT_JOB",
                "summary": "forbids site leak",
                "request_path": "req.json",
                "spool": "/bad/spool",
            },
        )

    rebound = validate_decision_payload(
        "executor",
        {
            "decision": "OPS_ACTION_APPLIED",
            "summary": "Failed over stalled waiting job to healthy peer site",
            "rebound_jobs": {
                "opt-1": {
                    "job_id": " dev-opt-1-new ",
                    "watch_path": " /mnt/peer/spools/main/done/dev-opt-1-new.rc ",
                    "site_id": " site-b ",
                    "slurm_job_id": 445566,
                    "spool": " /mnt/peer/spools/main ",
                    "out_dir": " /ws/tasks/opt-1/dev_jobs/test/out ",
                }
            },
        },
    )
    assert rebound["rebound_jobs"]["opt-1"] == {
        "job_id": "dev-opt-1-new",
        "watch_path": "/mnt/peer/spools/main/done/dev-opt-1-new.rc",
        "site_id": "site-b",
        "slurm_job_id": "445566",
        "spool": "/mnt/peer/spools/main",
        "out_dir": "/ws/tasks/opt-1/dev_jobs/test/out",
    }


def test_executor_job_submitted_accepts_empty_slurm_job_id_for_warm_watcher_reuse() -> None:
    """Reusing a warm watcher may produce empty slurm_job_id/token/exec_recipe_sha1."""
    warm = validate_decision_payload(
        "executor",
        {
            "decision": "JOB_SUBMITTED",
            "summary": "Reused active warm 1N watcher",
            "job_id": "dev-task-a1b2c3",
            "watch_path": "/mnt/site/spools/main/done/dev-task-a1b2c3.rc",
            "site_id": "site-a",
            "slurm_job_id": "",
            "token": "",
            "exec_recipe_sha1": "",
        },
    )
    assert warm["slurm_job_id"] == ""
    assert warm["token"] == ""
    assert warm["exec_recipe_sha1"] == ""

    warm_ws = validate_decision_payload(
        "executor",
        {
            "decision": "JOB_SUBMITTED",
            "summary": "Whitespace slurm_job_id normalizes to empty string",
            "job_id": "dev-task-d4e5f6",
            "watch_path": "/mnt/site/spools/main/done/dev-task-d4e5f6.rc",
            "slurm_job_id": "   ",
        },
    )
    assert warm_ws["slurm_job_id"] == ""

    for bad_sji in (0, -7, True, ["123"]):
        with pytest.raises(DecisionValidationError, match="slurm_job_id"):
            validate_decision_payload(
                "executor",
                {
                    "decision": "JOB_SUBMITTED",
                    "summary": "bad slurm id",
                    "job_id": "dev-1",
                    "watch_path": "/tmp/dev-1.rc",
                    "slurm_job_id": bad_sji,
                },
            )


def test_challenger_reject_decision_validation() -> None:
    """Challenger closed-set decisions include REJECT with optional objections/evidence."""
    assert "REJECT" in DECISIONS_BY_ROLE["challenger"]
    minimal = validate_decision_payload(
        "challenger",
        {"decision": "REJECT", "summary": "Breaks public API compatibility."},
    )
    assert minimal["decision"] == "REJECT"

    detailed = validate_decision_payload(
        "challenger",
        {
            "decision": "REJECT",
            "summary": "Unisolated global behavior change with unsupported lossy risk.",
            "objections": ["Mutates default attention precision for all models"],
            "evidence": "diff lines 12-40",
        },
    )
    assert detailed["objections"] == ["Mutates default attention precision for all models"]
