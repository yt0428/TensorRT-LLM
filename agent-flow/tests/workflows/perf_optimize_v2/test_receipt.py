# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for perf_optimize_v2.gates.receipt."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_flow.workflows.perf_optimize_v2.gates.receipt import (
    BenchReceipt,
    L0Receipt,
    MilestoneReceipt,
    compute_receipt_digest,
    read_receipt_json,
    read_receipt_yaml,
    sign_receipt,
    verify_receipt_digest,
    verify_receipt_for_integration,
    write_receipt_json,
    write_receipt_yaml,
)


def _make_tier1_receipt(**overrides) -> BenchReceipt:
    base = BenchReceipt(
        receipt_id="rcpt-t1-001",
        tier="tier1_fast",
        commit_sha="aaa111",
        scenario_sha1="scen-sha1",
        adapter_sha1="adap-sha1",
        hygiene_ok=True,
        gpu_used=True,
        provenance_ok=True,
        evidence_kind="short_smoke_logits",
        verdict="PASS",
        logits_check_ok=True,
        metrics={"logits_kl": 0.002},
        artifact_paths=("artifacts/smoke.json",),
    )
    return sign_receipt(replace(base, **overrides))


def _make_tier2_receipt(**overrides) -> BenchReceipt:
    base = BenchReceipt(
        receipt_id="rcpt-t2-001",
        tier="tier2_authoritative",
        commit_sha="bbb222",
        scenario_sha1="scen-sha1",
        adapter_sha1="adap-sha1",
        hygiene_ok=True,
        gpu_used=True,
        provenance_ok=True,
        evidence_kind="paired_ab_3se",
        verdict="WIN",
        metrics={"rel_delta_pct": 4.2, "rel_se_pct": 0.3},
        artifact_paths=("artifacts/ab.json",),
    )
    return sign_receipt(replace(base, **overrides))


def test_receipt_serialization_and_digest_integrity(tmp_path: Path) -> None:
    l0 = sign_receipt(
        L0Receipt(
            receipt_id="l0-1",
            commit_sha="ccc333",
            scenario_sha1="scen-sha1",
            gate0_drift_ok=True,
            prescreen_kind="adp_sim",
            predicted_gain_pct=3.5,
        )
    )
    assert verify_receipt_digest(l0) is True
    assert l0.digest == compute_receipt_digest(l0)

    l0_json_path = tmp_path / "l0.json"
    write_receipt_json(l0_json_path, l0)
    assert read_receipt_json(l0_json_path) == l0

    bench = _make_tier2_receipt()
    bench_yaml_path = tmp_path / "bench.yaml"
    write_receipt_yaml(bench_yaml_path, bench)
    assert read_receipt_yaml(bench_yaml_path) == bench

    ms = sign_receipt(
        MilestoneReceipt(
            milestone_id="ms-01",
            commit_sha="ddd444",
            scenario_sha1="scen-sha1",
            adapter_sha1="adap-sha1",
            hygiene_ok=True,
            provenance_ok=True,
            bench_passed=True,
            accuracy_passed=True,
            reconciled_commits=("aaa111", "bbb222"),
            accuracy_scores={"gsm8k": 94.5},
        )
    )
    ms_path = tmp_path / "ms.json"
    write_receipt_json(ms_path, ms)
    assert read_receipt_json(ms_path) == ms

    # Tampering breaks digest verification.
    tampered = replace(bench, verdict="WIN_FAST")
    assert verify_receipt_digest(tampered) is False


def test_verify_tier0_is_hard_rejected() -> None:
    tier0 = sign_receipt(
        BenchReceipt(
            receipt_id="rcpt-t0",
            tier="tier0_none",
            commit_sha="aaa111",
            scenario_sha1="scen-sha1",
            adapter_sha1="adap-sha1",
            hygiene_ok=True,
            gpu_used=False,
            provenance_ok=True,
            evidence_kind="none",
            verdict="PASS",
        )
    )
    res = verify_receipt_for_integration(tier0, "aaa111", "scen-sha1", "adap-sha1")
    assert res.accepted is False
    assert res.land_status == "rejected"
    assert res.e2e_reconcile_owed is False
    assert any("Tier-0" in r for r in res.reasons)


def test_verify_tier1_provisional_and_tier2_verified() -> None:
    t1 = _make_tier1_receipt()
    res1 = verify_receipt_for_integration(t1, "aaa111", "scen-sha1", "adap-sha1")
    assert res1.accepted is True
    assert res1.land_status == "provisional"
    assert res1.e2e_reconcile_owed is True

    # Tier-1 rejected when require_tier2=True.
    res1_strict = verify_receipt_for_integration(
        t1, "aaa111", "scen-sha1", "adap-sha1", require_tier2=True
    )
    assert res1_strict.accepted is False
    assert res1_strict.land_status == "rejected"

    # Tier-1 CPU simulation (gpu_used=False) allowed even without GPU resolvehook.
    t1_sim = _make_tier1_receipt(
        gpu_used=False,
        provenance_ok=False,
        evidence_kind="simulation",
        logits_check_ok=None,
    )
    res_sim = verify_receipt_for_integration(t1_sim, "aaa111", "scen-sha1", "adap-sha1")
    assert res_sim.accepted is True
    assert res_sim.land_status == "provisional"
    assert res_sim.e2e_reconcile_owed is True

    # Tier-2 authoritative receipt lands as verified with zero debt.
    t2 = _make_tier2_receipt()
    res2 = verify_receipt_for_integration(
        t2, "bbb222", "scen-sha1", "adap-sha1", require_tier2=True
    )
    assert res2.accepted is True
    assert res2.land_status == "verified"
    assert res2.e2e_reconcile_owed is False


def test_verify_rejects_mismatches_hygiene_provenance_errors_and_bad_logits() -> None:
    # Hygiene failed
    bad_hygiene = _make_tier2_receipt(hygiene_ok=False)
    assert (
        verify_receipt_for_integration(bad_hygiene, "bbb222", "scen-sha1", "adap-sha1").accepted
        is False
    )

    # GPU used without provenance_ok
    bad_prov = _make_tier2_receipt(gpu_used=True, provenance_ok=False)
    res_prov = verify_receipt_for_integration(bad_prov, "bbb222", "scen-sha1", "adap-sha1")
    assert res_prov.accepted is False
    assert any("provenance_ok" in r for r in res_prov.reasons)

    # Commit / scenario / adapter mismatch
    valid_t2 = _make_tier2_receipt()
    res_mis = verify_receipt_for_integration(valid_t2, "wrong-commit", "wrong-scen", "wrong-adap")
    assert res_mis.accepted is False
    assert len(res_mis.reasons) == 3

    # Non-zero runtime errors
    err_t2 = _make_tier2_receipt(failed_requests=1)
    assert (
        verify_receipt_for_integration(err_t2, "bbb222", "scen-sha1", "adap-sha1").accepted is False
    )

    # Tier-1 smoke without logits_check_ok=True
    bad_logits = _make_tier1_receipt(evidence_kind="short_smoke_logits", logits_check_ok=False)
    assert (
        verify_receipt_for_integration(bad_logits, "aaa111", "scen-sha1", "adap-sha1").accepted
        is False
    )

    # Tier-2 gray-zone verdict cannot integrate
    gray_t2 = _make_tier2_receipt(verdict="NEED_PAIRED_AB")
    assert (
        verify_receipt_for_integration(gray_t2, "bbb222", "scen-sha1", "adap-sha1").accepted
        is False
    )
