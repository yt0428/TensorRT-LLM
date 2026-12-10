# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU unit tests for ``agents/decisions.py`` closed-set decision schemas."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from agent_flow.workflows.perf_optimize_v2.agents.decisions import (
    DecisionValidationError,
    decision_spec,
    load_decision_file,
    render_ending_section,
    validate_decision_payload,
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
