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
    assert diff.newly_added_frontier_ids == ("p2_new",)
    assert diff.strictly_dominating_cand_ids == ("p2_new",)
    assert diff.dominated_baseline_ids == ("p2",)
    assert diff.regressed_base_ids == ("p1", "p4_max")


def test_compare_pareto_frontiers_same_point_id_dominance_tie_regression_and_mixed() -> None:
    base_c360 = BenchSample("c360", "max_tput", x_value=100.0, y_value=1000.0)

    # 1. Same point_id with +20% on both X and Y strictly dominates baseline -> advances_frontier=True.
    cand_dom = BenchSample("c360", "max_tput", x_value=120.0, y_value=1200.0)
    diff_dom = compare_pareto_frontiers([base_c360], [cand_dom])
    assert diff_dom.advances_frontier is True
    assert diff_dom.strictly_dominating_cand_ids == ("c360",)
    assert diff_dom.newly_added_frontier_ids == ("c360",)
    assert diff_dom.added_point_ids == ("c360",)
    assert diff_dom.dominated_baseline_ids == ("c360",)
    assert diff_dom.regressed_base_ids == ()
    assert diff_dom.frontier_points == (cand_dom,)

    # 2. Same point_id with identical coordinates -> tie, advances_frontier=False, no regression.
    cand_tie = BenchSample("c360", "max_tput", x_value=100.0, y_value=1000.0)
    diff_tie = compare_pareto_frontiers([base_c360], [cand_tie])
    assert diff_tie.advances_frontier is False
    assert diff_tie.strictly_dominating_cand_ids == ()
    assert diff_tie.newly_added_frontier_ids == ()
    assert diff_tie.added_point_ids == ()
    assert diff_tie.dominated_baseline_ids == ()
    assert diff_tie.regressed_base_ids == ()
    assert diff_tie.frontier_points == (base_c360,)

    # 2b. Renamed point_id with identical coordinates still does NOT advance the frontier.
    cand_tie_renamed = BenchSample("c360_renamed", "max_tput", x_value=100.0, y_value=1000.0)
    diff_tie_renamed = compare_pareto_frontiers([base_c360], [cand_tie_renamed])
    assert diff_tie_renamed.advances_frontier is False
    assert diff_tie_renamed.newly_added_frontier_ids == ()
    assert diff_tie_renamed.regressed_base_ids == ()

    # 3. Same point_id regressed -5% -> advances_frontier=False, baseline marked regressed.
    cand_reg = BenchSample("c360", "max_tput", x_value=95.0, y_value=950.0)
    diff_reg = compare_pareto_frontiers([base_c360], [cand_reg])
    assert diff_reg.advances_frontier is False
    assert diff_reg.strictly_dominating_cand_ids == ()
    assert diff_reg.newly_added_frontier_ids == ()
    assert diff_reg.added_point_ids == ()
    assert diff_reg.dominated_baseline_ids == ()
    assert diff_reg.regressed_base_ids == ("c360",)
    assert diff_reg.frontier_points == (base_c360,)

    # 4. Same point_id improved on Y only with equal X -> strictly dominates baseline.
    cand_y_only = BenchSample("c360", "max_tput", x_value=100.0, y_value=1150.0)
    diff_y = compare_pareto_frontiers([base_c360], [cand_y_only])
    assert diff_y.advances_frontier is True
    assert diff_y.strictly_dominating_cand_ids == ("c360",)
    assert diff_y.dominated_baseline_ids == ("c360",)

    # 5. Mixed multi-point: same point_id tie + same point_id dominating + same point_id regressed
    #    + brand new trade-off point_id + unstable candidate (must be ignored).
    b_ull = BenchSample("c1", "ull", x_value=500.0, y_value=2000.0)
    b_bal = BenchSample("c64", "balanced", x_value=250.0, y_value=5000.0)
    b_tput = BenchSample("c360", "max_tput", x_value=100.0, y_value=8000.0)

    c_ull_tie = BenchSample("c1", "ull", x_value=500.0, y_value=2000.0)
    c_bal_win = BenchSample("c64", "balanced", x_value=300.0, y_value=6000.0)
    c_tput_loss = BenchSample("c360", "max_tput", x_value=95.0, y_value=7600.0)
    c_new_tradeoff = BenchSample("c128", "balanced", x_value=180.0, y_value=7000.0)
    c_unstable = BenchSample("c999", "ull", x_value=999.0, y_value=99999.0, failed_requests=1)

    diff_mixed = compare_pareto_frontiers(
        [b_ull, b_bal, b_tput],
        [c_ull_tie, c_bal_win, c_tput_loss, c_new_tradeoff, c_unstable],
    )
    assert diff_mixed.advances_frontier is True
    assert diff_mixed.strictly_dominating_cand_ids == ("c64",)
    assert diff_mixed.newly_added_frontier_ids == ("c128", "c64")
    assert diff_mixed.added_point_ids == ("c128", "c64")
    assert diff_mixed.dominated_baseline_ids == ("c64",)
    assert diff_mixed.regressed_base_ids == ("c360",)
    assert diff_mixed.frontier_points == (b_tput, c_new_tradeoff, c_bal_win, b_ull)

    # 6. Epsilon tolerance: noise within eps does not advance frontier; gain beyond eps does.
    cand_within_eps = BenchSample("c360", "max_tput", x_value=100.5, y_value=1000.5)
    diff_eps_tie = compare_pareto_frontiers([base_c360], [cand_within_eps], eps=1.0)
    assert diff_eps_tie.advances_frontier is False
    assert diff_eps_tie.regressed_base_ids == ()

    cand_above_eps = BenchSample("c360", "max_tput", x_value=102.0, y_value=1000.0)
    diff_eps_win = compare_pareto_frontiers([base_c360], [cand_above_eps], eps=1.0)
    assert diff_eps_win.advances_frontier is True
    assert diff_eps_win.strictly_dominating_cand_ids == ("c360",)


def test_single_arm_pareto_2d_accepts_clear_x_interactivity_win_without_y_regression() -> None:
    """In full_pareto mode, a clear +x interactivity win with non-regressing y is WIN_FAST."""
    pol = NoisePolicy(min_rel_pct=1.0, gray_zone_pct=2.5)
    base = BenchSample("tp4_c4", "default", x_value=169.05, y_value=6043.34)
    cand_x_win = BenchSample("tp4_c4", "default", x_value=194.72, y_value=6057.53)
    # 1D y-only stays NEED_PAIRED_AB (+0.23% y).
    v_1d = judge_single_arm_vs_cache(cand_x_win, base, policy=pol, pareto_2d=False)
    assert v_1d.verdict == "NEED_PAIRED_AB"
    # 2D Pareto recognizes +15.18% x with +0.23% y as WIN_FAST!
    v_2d = judge_single_arm_vs_cache(cand_x_win, base, policy=pol, pareto_2d=True)
    assert v_2d.verdict == "WIN_FAST"
    assert v_2d.rel_delta_pct is not None and v_2d.rel_delta_pct > 15.0
    # Tradeoff (+10% x, -3% y regression) still escalates to NEED_PAIRED_AB.
    cand_tradeoff = BenchSample("tp4_c4", "default", x_value=186.0, y_value=5860.0)
    v_trade = judge_single_arm_vs_cache(cand_tradeoff, base, policy=pol, pareto_2d=True)
    assert v_trade.verdict == "NEED_PAIRED_AB"
    # Clear x regression (-10% x, flat y) is LOSS_FAST.
    cand_x_loss = BenchSample("tp4_c4", "default", x_value=150.0, y_value=6050.0)
    v_loss = judge_single_arm_vs_cache(cand_x_loss, base, policy=pol, pareto_2d=True)
    assert v_loss.verdict == "LOSS_FAST"


def test_paired_ab_pareto_2d_accepts_x_interactivity_win_and_handles_tradeoff_or_loss() -> None:
    """Paired A/B in full_pareto mode evaluates both interactivity (x) and throughput (y)."""
    pol = NoisePolicy(min_rel_pct=1.0, gray_zone_pct=2.5, se_multiplier=3.0)
    ctrl = [BenchSample("tp8_c4", "ull_low_conc", x_value=425.0, y_value=4500.0)]
    cand_x_win = [BenchSample("tp8_c4", "ull_low_conc", x_value=435.37, y_value=4491.0)]

    # 1D y-only sees -0.20% y -> NEUTRAL; 2D Pareto sees +2.44% x with -0.20% y -> WIN!
    assert judge_paired_ab_3se(ctrl, cand_x_win, policy=pol, pareto_2d=False).verdict == "NEUTRAL"
    v_win = judge_paired_ab_3se(ctrl, cand_x_win, policy=pol, pareto_2d=True)
    assert v_win.verdict == "WIN"
    assert v_win.rel_delta_pct == pytest.approx(2.44, abs=0.05)

    # Tradeoff (+2.44% x, -1.8% y regression) -> conservative NEUTRAL (not a clean single-point win).
    cand_tradeoff = [BenchSample("tp8_c4", "ull_low_conc", x_value=435.37, y_value=4419.0)]
    assert judge_paired_ab_3se(ctrl, cand_tradeoff, policy=pol, pareto_2d=True).verdict == "NEUTRAL"

    # Pure x regression (-2.5% x, flat y) -> LOSS.
    cand_x_loss = [BenchSample("tp8_c4", "ull_low_conc", x_value=414.375, y_value=4505.0)]
    v_loss = judge_paired_ab_3se(ctrl, cand_x_loss, policy=pol, pareto_2d=True)
    assert v_loss.verdict == "LOSS"
    assert v_loss.rel_delta_pct == pytest.approx(-2.5, abs=0.05)

    # Noisy multi-round x (+2.4% mean drowned by 3-SE noise) -> NEUTRAL.
    noisy_ctrl = [
        BenchSample("tp8_c4", "ull_low_conc", x_value=v, y_value=4500.0)
        for v in (400.0, 450.0, 405.0, 445.0)
    ]
    noisy_cand = [
        BenchSample("tp8_c4", "ull_low_conc", x_value=v, y_value=4500.0)
        for v in (410.0, 460.0, 415.0, 455.0)
    ]
    assert (
        judge_paired_ab_3se(noisy_ctrl, noisy_cand, policy=pol, pareto_2d=True).verdict == "NEUTRAL"
    )


def test_paired_ab_pareto_2d_guarded_tradeoff_win() -> None:
    """Guarded 2D Pareto Tradeoff-Win accepts clear net gains within minor-axis floor."""
    pol = NoisePolicy(
        min_rel_pct=1.0,
        gray_zone_pct=2.5,
        se_multiplier=3.0,
        tradeoff_net_pct=1.0,
        max_tradeoff_regress_pct=2.5,
    )
    ctrl = [BenchSample("p_disagg", "max_tput", x_value=100.0, y_value=100000.0)]

    # 1. Throughput-heavy tradeoff (x=-1.41%, y=+5.22%, x+y=+3.81%) -> WIN via tradeoff gain.
    cand_y_heavy = [BenchSample("p_disagg", "max_tput", x_value=98.59, y_value=105220.0)]
    v_y = judge_paired_ab_3se(ctrl, cand_y_heavy, policy=pol, pareto_2d=True)
    assert v_y.verdict == "WIN"
    assert "Paired A/B 2D Pareto tradeoff gain" in v_y.reason
    assert "x=-1.41%" in v_y.reason
    assert "y=+5.22%" in v_y.reason
    assert "x+y=+3.81%" in v_y.reason
    assert v_y.rel_delta_pct == pytest.approx(5.22, abs=0.05)

    # 2. Interactivity-heavy tradeoff (x=+3.66%, y=-1.03%, x+y=+2.63%) -> WIN via tradeoff gain.
    cand_x_heavy = [BenchSample("p_disagg", "max_tput", x_value=103.66, y_value=98970.0)]
    v_x = judge_paired_ab_3se(ctrl, cand_x_heavy, policy=pol, pareto_2d=True)
    assert v_x.verdict == "WIN"
    assert "Paired A/B 2D Pareto tradeoff gain" in v_x.reason
    assert "x=+3.66%" in v_x.reason
    assert "y=-1.03%" in v_x.reason
    assert "x+y=+2.63%" in v_x.reason
    assert v_x.rel_delta_pct == pytest.approx(3.66, abs=0.05)

    # 3. Zero-net tradeoff (x=+1.90%, y=-1.92%, x+y=-0.02%) -> NEUTRAL.
    cand_balanced = [BenchSample("p_disagg", "max_tput", x_value=101.90, y_value=98080.0)]
    assert judge_paired_ab_3se(ctrl, cand_balanced, policy=pol, pareto_2d=True).verdict == "NEUTRAL"

    # 4. Minor-axis collapse (x=-3.5%, y=+6.0%, x+y=+2.5%) -> NEUTRAL (blocked by -2.5% floor).
    cand_collapse = [BenchSample("p_disagg", "max_tput", x_value=96.50, y_value=106000.0)]
    assert judge_paired_ab_3se(ctrl, cand_collapse, policy=pol, pareto_2d=True).verdict == "NEUTRAL"

    # 5. Dual micro-noise (x=+0.55%, y=+0.55%, x+y=+1.10%) -> NEUTRAL (blocked by max(x, y) >= thr).
    cand_noise = [BenchSample("p_disagg", "max_tput", x_value=100.55, y_value=100550.0)]
    assert judge_paired_ab_3se(ctrl, cand_noise, policy=pol, pareto_2d=True).verdict == "NEUTRAL"

    # 6. Strict Pareto WIN still hits strict branch (not labeled tradeoff).
    cand_strict = [BenchSample("p_disagg", "max_tput", x_value=100.2, y_value=103000.0)]
    v_strict = judge_paired_ab_3se(ctrl, cand_strict, policy=pol, pareto_2d=True)
    assert v_strict.verdict == "WIN"
    assert "Paired A/B 2D Pareto gain" in v_strict.reason
    assert "tradeoff" not in v_strict.reason

    # 7. Hard redline: failed_requests / fatal_errors still FAIL_UNSTABLE even on huge tradeoff gain.
    cand_unstable = [
        BenchSample("p_disagg", "max_tput", x_value=99.0, y_value=110000.0, failed_requests=1)
    ]
    assert (
        judge_paired_ab_3se(ctrl, cand_unstable, policy=pol, pareto_2d=True).verdict
        == "FAIL_UNSTABLE"
    )

    # 8. Custom tighter guardrail rejects throughput-heavy tradeoff; negative values rejected by NoisePolicy.
    tight_pol = NoisePolicy(tradeoff_net_pct=1.0, max_tradeoff_regress_pct=1.0)
    assert (
        judge_paired_ab_3se(ctrl, cand_y_heavy, policy=tight_pol, pareto_2d=True).verdict
        == "NEUTRAL"
    )
    with pytest.raises(ValueError, match="tradeoff_net_pct"):
        NoisePolicy(tradeoff_net_pct=-0.5)
    with pytest.raises(ValueError, match="max_tradeoff_regress_pct"):
        NoisePolicy(max_tradeoff_regress_pct=-1.0)
