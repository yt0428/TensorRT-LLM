# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for perf_optimize_v2.gates.ledger_roi."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from agent_flow.workflows.perf_optimize_v2.gates.ledger_roi import (
    AttributionLedger,
    BisectSession,
    LedgerItem,
    evaluate_heavy_item_roi,
    plan_bisect_step,
    reconcile_provisional_batch,
)
from agent_flow.workflows.perf_optimize_v2.gates.receipt import MilestoneReceipt, sign_receipt


def _milestone(passed: bool = True, milestone_id: str = "ms-1") -> MilestoneReceipt:
    return sign_receipt(
        MilestoneReceipt(
            milestone_id=milestone_id,
            commit_sha="tip-sha",
            scenario_sha1="scen-1",
            adapter_sha1="adap-1",
            hygiene_ok=True,
            provenance_ok=True,
            bench_passed=passed,
            accuracy_passed=passed,
            challenger_passed=True,
        )
    )


def test_ledger_yaml_atomic_roundtrip_and_reconcile_pass(tmp_path: Path) -> None:
    ledger_path = tmp_path / "blackboard" / "ledger.yaml"
    ledger = AttributionLedger.load_or_empty(ledger_path)
    assert ledger.owed_items() == []

    ledger.record_landed_item(
        item_id="opt-1",
        commit_sha="c1",
        title="fuse rmsnorm",
        tier="tier1_fast",
        loc_added=120,
        loc_deleted=20,
        claimed_gain_pct=2.1,
    )
    ledger.record_landed_item(
        item_id="opt-2",
        commit_sha="c2",
        title="tune adp timeout",
        tier="tier1_fast",
        loc_added=40,
        loc_deleted=5,
        claimed_gain_pct=1.8,
    )
    ledger.record_landed_item(
        item_id="opt-3",
        commit_sha="c3",
        title="verified kernel win",
        tier="tier2_authoritative",
        loc_added=300,
        loc_deleted=10,
        claimed_gain_pct=5.4,
    )

    assert [i.commit_sha for i in ledger.owed_items()] == ["c1", "c2"]

    ledger.save_yaml(ledger_path)
    reloaded = AttributionLedger.load_yaml(ledger_path)
    assert [i.item_id for i in reloaded.items] == ["opt-1", "opt-2", "opt-3"]
    assert [i.commit_sha for i in reloaded.owed_items()] == ["c1", "c2"]

    result = reconcile_provisional_batch(
        reloaded, _milestone(passed=True, milestone_id="ms-wave1"), passed=True
    )
    assert result.passed is True
    assert result.promoted_commits == ("c1", "c2")
    assert result.remaining_owed_commits == ()
    assert result.bisect_session is None
    assert reloaded.owed_items() == []
    assert reloaded.get_by_commit("c1").land_status == "verified"
    assert reloaded.get_by_commit("c1").reconciled_by_milestone == "ms-wave1"


def test_reconcile_failure_spawns_bisect_session() -> None:
    ledger = AttributionLedger()
    for idx in range(1, 5):
        ledger.record_landed_item(
            item_id=f"opt-{idx}",
            commit_sha=f"c{idx}",
            title=f"change {idx}",
            tier="tier1_fast",
        )

    res = ledger.reconcile_provisional_batch(
        _milestone(passed=False, milestone_id="ms-fail"), passed=False
    )
    assert res.passed is False
    assert res.promoted_commits == ()
    assert res.remaining_owed_commits == ("c1", "c2", "c3", "c4")
    assert res.bisect_session is not None
    assert res.bisect_session.suspect_commits == ["c1", "c2", "c3", "c4"]

    # Passing passed=True with an actually failed receipt MUST NOT promote!
    bad_res = ledger.reconcile_provisional_batch(
        _milestone(passed=False, milestone_id="ms-bad-receipt"),
        passed=True,
    )
    assert bad_res.passed is False
    assert len(ledger.owed_items()) == 4


@pytest.mark.parametrize("batch_size", [1, 2, 5, 8])
def test_plan_bisect_step_finds_every_possible_culprit(batch_size: int) -> None:
    commits = [f"sha_{i}" for i in range(batch_size)]
    max_steps = 0 if batch_size == 1 else math.ceil(math.log2(batch_size))

    for culprit_idx in range(batch_size):
        session = BisectSession(suspect_commits=commits)
        steps = 0
        while True:
            step = session.next_step()
            if step.status == "culprit_found":
                assert step.culprit_commit == commits[culprit_idx]
                assert steps <= max_steps
                break
            assert step.status == "continue"
            assert step.next_commit is not None
            probe_idx = commits.index(step.next_commit)
            outcome = "good" if probe_idx < culprit_idx else "bad"
            session.record_outcome(step.next_commit, outcome)
            steps += 1


def test_plan_bisect_step_edge_cases_skip_flaky_and_contradiction() -> None:
    commits = ["c0", "c1", "c2", "c3"]

    # Skip midpoint c1 -> falls back to adjacent untested c2 or c0
    step_skip = plan_bisect_step(commits, {"c1": "skip"})
    assert step_skip.status == "continue"
    assert step_skip.next_commit in ("c0", "c2")

    # All non-tip commits skipped -> inconclusive
    step_all_skip = plan_bisect_step(commits, {"c0": "skip", "c1": "skip", "c2": "skip"})
    assert step_all_skip.status == "inconclusive"
    assert step_all_skip.remaining_suspects == ("c0", "c1", "c2", "c3")

    # Tip tested good (flaky failure) -> no_culprit
    step_flaky = plan_bisect_step(commits, {"c3": "good"})
    assert step_flaky.status == "no_culprit"

    # Contradictory (earlier bad, later good) -> inconclusive
    step_contra = plan_bisect_step(commits, {"c1": "bad", "c2": "good"})
    assert step_contra.status == "inconclusive"


def test_evaluate_heavy_item_roi_policy() -> None:
    # Lightweight non-core item is exempt from heavy-item LOO pruning.
    light = LedgerItem(
        item_id="light-1",
        commit_sha="c10",
        title="small config tweak",
        tier="tier2_authoritative",
        land_status="verified",
        e2e_reconcile_owed=False,
        loc_added=150,
        loc_deleted=10,
        touches_shared_core=False,
    )
    ev_light = evaluate_heavy_item_roi(
        light, remaining_marginal_gain_pct=0.2, min_marginal_roi_pct=1.5
    )
    assert ev_light.verdict == "KEEP"
    assert ev_light.is_heavy is False
    assert ev_light.stop_campaign is False

    # Heavy Megakernel item (10.7k LOC) with 0.73% remaining gain -> SUSPECT_LOW_ROI_NOTIFY (never STOP_CAMPAIGN).
    heavy = LedgerItem(
        item_id="mega-1",
        commit_sha="c11",
        title="10.7k megakernel",
        tier="tier2_authoritative",
        land_status="verified",
        e2e_reconcile_owed=False,
        loc_added=10700,
        loc_deleted=0,
        touches_shared_core=False,
    )
    ev_notify = evaluate_heavy_item_roi(
        heavy,
        remaining_marginal_gain_pct=0.73,
        min_marginal_roi_pct=1.5,
        heavy_loc_threshold=2000,
        low_roi_action="notify",
    )
    assert ev_notify.verdict == "SUSPECT_LOW_ROI_NOTIFY"
    assert ev_notify.requires_gate_h3 is True
    assert ev_notify.stop_campaign is False

    ev_prune = evaluate_heavy_item_roi(
        heavy,
        remaining_marginal_gain_pct=0.73,
        min_marginal_roi_pct=1.5,
        heavy_loc_threshold=2000,
        low_roi_action="prune_suggest",
    )
    assert ev_prune.verdict == "SUGGEST_PRUNE"
    assert ev_prune.requires_gate_h3 is True
    assert ev_prune.stop_campaign is False

    # Explicit opt-in low_roi_action='stop' emits STOP_CAMPAIGN with stop_campaign=True.
    ev_stop = evaluate_heavy_item_roi(
        heavy,
        remaining_marginal_gain_pct=0.73,
        min_marginal_roi_pct=1.5,
        heavy_loc_threshold=2000,
        low_roi_action="stop",
    )
    assert ev_stop.verdict == "STOP_CAMPAIGN"
    assert ev_stop.requires_gate_h3 is True
    assert ev_stop.stop_campaign is True

    # Lightweight item stays KEEP with stop_campaign=False even when low_roi_action='stop'.
    ev_light_stop = evaluate_heavy_item_roi(
        light,
        remaining_marginal_gain_pct=0.2,
        min_marginal_roi_pct=1.5,
        low_roi_action="stop",
    )
    assert ev_light_stop.verdict == "KEEP"
    assert ev_light_stop.stop_campaign is False

    # Heavy item still carrying strong marginal gain -> KEEP.
    ev_keep = evaluate_heavy_item_roi(
        heavy,
        remaining_marginal_gain_pct=4.5,
        min_marginal_roi_pct=1.5,
    )
    assert ev_keep.verdict == "KEEP"
    assert ev_keep.requires_gate_h3 is False

    # Small item touching shared core is treated as heavy.
    shared_core = LedgerItem(
        item_id="core-1",
        commit_sha="c12",
        title="pyexecutor scheduler hook",
        tier="tier2_authoritative",
        land_status="verified",
        e2e_reconcile_owed=False,
        loc_added=120,
        loc_deleted=20,
        touches_shared_core=True,
    )
    ev_core = evaluate_heavy_item_roi(
        shared_core,
        remaining_marginal_gain_pct=0.4,
        min_marginal_roi_pct=1.0,
    )
    assert ev_core.is_heavy is True
    assert ev_core.verdict == "SUSPECT_LOW_ROI_NOTIFY"
    assert ev_core.stop_campaign is False
