# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for perf_optimize_v2.gates.stats."""

from __future__ import annotations

import math

import pytest

from agent_flow.workflows.perf_optimize_v2.gates.stats import (
    BenchSample,
    ComparisonVerdict,
    NoisePolicy,
    classify_multi_point_outcome,
    classify_pareto_point,
    compare_pareto_frontiers,
    compute_pareto_frontier,
    judge_paired_ab_3se,
    judge_single_arm_vs_cache,
    pareto_dominates,
)


def test_single_arm_vs_cache_all_branches() -> None:
    policy = NoisePolicy(min_rel_pct=1.0, gray_zone_pct=2.5, se_multiplier=3.0)
    base = BenchSample(point_id="c64", regime="balanced", x_value=100.0, y_value=1000.0)

    # Clear win >= max(2.5, 2.0) -> WIN_FAST
    win_cand = BenchSample(point_id="c64", regime="balanced", x_value=105.0, y_value=1050.0)
    v_win = judge_single_arm_vs_cache(win_cand, base, policy, same_host_and_adapter=True)
    assert v_win.verdict == "WIN_FAST"
    assert v_win.rel_delta_pct == pytest.approx(5.0)

    # Clear loss <= -2.5% -> LOSS_FAST
    loss_cand = BenchSample(point_id="c64", regime="balanced", x_value=95.0, y_value=960.0)
    v_loss = judge_single_arm_vs_cache(loss_cand, base, policy, same_host_and_adapter=True)
    assert v_loss.verdict == "LOSS_FAST"
    assert v_loss.rel_delta_pct == pytest.approx(-4.0)

    # Gray zone (+1.5% < 2.5%) -> NEED_PAIRED_AB
    gray_cand = BenchSample(point_id="c64", regime="balanced", x_value=101.0, y_value=1015.0)
    v_gray = judge_single_arm_vs_cache(gray_cand, base, policy, same_host_and_adapter=True)
    assert v_gray.verdict == "NEED_PAIRED_AB"

    # Different host / adapter -> NEED_PAIRED_AB even on large delta
    v_mismatch = judge_single_arm_vs_cache(win_cand, base, policy, same_host_and_adapter=False)
    assert v_mismatch.verdict == "NEED_PAIRED_AB"

    # Missing cached baseline -> NEED_PAIRED_AB
    v_nobase = judge_single_arm_vs_cache(win_cand, None, policy, same_host_and_adapter=True)
    assert v_nobase.verdict == "NEED_PAIRED_AB"

    # Unstable candidate -> FAIL_UNSTABLE
    bad_cand = BenchSample(
        point_id="c64", regime="balanced", x_value=120.0, y_value=1200.0, failed_requests=2
    )
    v_unstable = judge_single_arm_vs_cache(bad_cand, base, policy, same_host_and_adapter=True)
    assert v_unstable.verdict == "FAIL_UNSTABLE"

    fatal_cand = BenchSample(
        point_id="c64", regime="balanced", x_value=120.0, y_value=1200.0, fatal_errors=1
    )
    v_fatal = judge_single_arm_vs_cache(fatal_cand, base, policy, same_host_and_adapter=True)
    assert v_fatal.verdict == "FAIL_UNSTABLE"


def test_paired_ab_3se_win_loss_neutral_and_variance() -> None:
    policy = NoisePolicy(min_rel_pct=1.0, gray_zone_pct=2.5, se_multiplier=3.0)

    # Tight variance, +3% gain -> WIN
    ctrl = [BenchSample("p1", "max_tput", 100.0, v) for v in (1000.0, 1002.0, 998.0, 1000.0)]
    cand = [BenchSample("p1", "max_tput", 103.0, v) for v in (1030.0, 1032.0, 1028.0, 1030.0)]
    verdict = judge_paired_ab_3se(ctrl, cand, policy)
    assert verdict.verdict == "WIN"
    assert verdict.rel_delta_pct == pytest.approx(3.0)
    expected_se = math.sqrt((8.0 / 3.0) / 4.0 + (8.0 / 3.0) / 4.0)
    assert verdict.combined_se == pytest.approx(expected_se)
    assert verdict.threshold_pct == pytest.approx(1.0)

    # High variance: +3% mean shift drowned out by noise -> NEUTRAL
    noisy_ctrl = [BenchSample("p1", "max_tput", 100.0, v) for v in (940.0, 1060.0, 950.0, 1050.0)]
    noisy_cand = [BenchSample("p1", "max_tput", 103.0, v) for v in (970.0, 1090.0, 980.0, 1080.0)]
    noisy_v = judge_paired_ab_3se(noisy_ctrl, noisy_cand, policy)
    assert noisy_v.verdict == "NEUTRAL"
    assert noisy_v.threshold_pct is not None and noisy_v.threshold_pct > 3.0

    # Tight variance, -2.5% regression -> LOSS
    reg_cand = [BenchSample("p1", "max_tput", 97.0, v) for v in (975.0, 976.0, 974.0, 975.0)]
    loss_v = judge_paired_ab_3se(ctrl, reg_cand, policy)
    assert loss_v.verdict == "LOSS"
    assert loss_v.rel_delta_pct == pytest.approx(-2.5)

    # Small delta below min_rel_pct -> NEUTRAL
    tiny_cand = [BenchSample("p1", "max_tput", 100.5, 1005.0) for _ in range(4)]
    tiny_v = judge_paired_ab_3se(ctrl, tiny_cand, policy)
    assert tiny_v.verdict == "NEUTRAL"

    # Unstable sample inside paired batch -> FAIL_UNSTABLE
    bad = [*cand[:-1], BenchSample("p1", "max_tput", 103.0, 1030.0, fatal_errors=1)]
    assert judge_paired_ab_3se(ctrl, bad, policy).verdict == "FAIL_UNSTABLE"

    # Empty sample lists -> ValueError
    with pytest.raises(ValueError):
        judge_paired_ab_3se([], cand, policy)


def test_paired_ab_lower_is_better_metric() -> None:
    policy = NoisePolicy(min_rel_pct=1.0, higher_is_better=False, metric_field="x_value")
    ctrl = [BenchSample("p1", "ull", x, 1000.0) for x in (10.0, 10.1, 9.9)]
    cand = [BenchSample("p1", "ull", x, 1000.0) for x in (9.0, 9.1, 8.9)]
    v = judge_paired_ab_3se(ctrl, cand, policy)
    assert v.verdict == "WIN"
    assert v.rel_delta_pct == pytest.approx(10.0)


def test_classify_multi_point_inert_exemption_and_split() -> None:
    # 1. Inert point with noisy LOSS must NOT fail a winning optimization.
    v_win = ComparisonVerdict(
        verdict="WIN",
        point_id="c256",
        regime="max_tput",
        rel_delta_pct=6.5,
        threshold_pct=1.0,
        control_mean=1000.0,
        candidate_mean=1065.0,
        path_triggered=True,
        concurrency=256,
    )
    v_inert_loss = ComparisonVerdict(
        verdict="LOSS",
        point_id="c1",
        regime="ull",
        rel_delta_pct=-1.8,
        threshold_pct=1.0,
        control_mean=500.0,
        candidate_mean=491.0,
        path_triggered=False,
        concurrency=1,
    )
    outcome = classify_multi_point_outcome([v_win, v_inert_loss])
    assert outcome.outcome == "KEEP"
    assert outcome.winning_points == ("c256",)
    assert outcome.inert_points == ("c1",)
    assert outcome.losing_points == ()

    # 2. Triggered WIN on ULL + triggered LOSS on max_tput -> SPLIT_NEEDED by regime & concurrency.
    v_ull_win = ComparisonVerdict(
        verdict="WIN_FAST",
        point_id="c1",
        regime="ull",
        rel_delta_pct=8.0,
        threshold_pct=2.5,
        control_mean=500.0,
        candidate_mean=540.0,
        path_triggered=True,
        topology="1P1D",
        concurrency=1,
    )
    v_tput_loss = ComparisonVerdict(
        verdict="LOSS_FAST",
        point_id="c360",
        regime="max_tput",
        rel_delta_pct=-5.0,
        threshold_pct=2.5,
        control_mean=100000.0,
        candidate_mean=95000.0,
        path_triggered=True,
        topology="2P1D",
        concurrency=360,
    )
    split_outcome = classify_pareto_point([v_ull_win, v_tput_loss])
    assert split_outcome.outcome == "SPLIT_NEEDED"
    assert "regime" in split_outcome.split_dimensions
    assert "topology" in split_outcome.split_dimensions
    assert "concurrency" in split_outcome.split_dimensions

    # 3. Hard SLA constraint breach -> FAIL_CONSTRAINT
    v_sla_bad = ComparisonVerdict(
        verdict="WIN",
        point_id="c64",
        regime="balanced",
        rel_delta_pct=4.0,
        threshold_pct=1.0,
        control_mean=1000.0,
        candidate_mean=1040.0,
        extra_metrics={"ttft_p99_ms": 850.0, "dwpd": 0.002},
    )
    sla_outcome = classify_multi_point_outcome([v_sla_bad], constraints={"ttft_p99_max_ms": 500.0})
    assert sla_outcome.outcome == "FAIL_CONSTRAINT"
    assert len(sla_outcome.constraint_violations) == 1


def test_pareto_dominance_and_frontier_comparison() -> None:
    p1 = BenchSample("p1", "ull", x_value=500.0, y_value=2000.0)
    p2 = BenchSample("p2", "balanced", x_value=250.0, y_value=5000.0)
    p3_dom = BenchSample("p3_dom", "balanced", x_value=200.0, y_value=4000.0)
    p4_max = BenchSample("p4_max", "max_tput", x_value=100.0, y_value=8000.0)
    p5_unstable = BenchSample("p5_bad", "ull", x_value=999.0, y_value=99999.0, failed_requests=1)

    assert pareto_dominates(p2, p3_dom) is True
    assert pareto_dominates(p3_dom, p2) is False
    assert pareto_dominates(p5_unstable, p1) is False

    frontier = compute_pareto_frontier([p1, p2, p3_dom, p4_max, p5_unstable])
    assert [p.point_id for p in frontier] == ["p4_max", "p2", "p1"]

    # Candidate dominates p2 and advances frontier.
    cand_better = BenchSample("p2_new", "balanced", x_value=300.0, y_value=5500.0)
    diff = compare_pareto_frontiers([p1, p2, p4_max], [cand_better])
    assert diff.advances_frontier is True
    assert diff.added_point_ids == ("p2_new",)
    assert diff.dominated_baseline_ids == ("p2",)
