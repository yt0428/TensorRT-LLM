# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for perf_optimize_v2.gates.receipt."""

from __future__ import annotations

import stat
from dataclasses import replace
from pathlib import Path

import pytest

from agent_flow.workflows.perf_optimize_v2.gates import (
    RECEIPT_KEY_FILENAME,
    load_or_create_receipt_key,
    verify_receipt_origin,
)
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

    # Negative error count cannot bypass check
    neg_err_t2 = _make_tier2_receipt(failed_requests=-1)
    assert (
        verify_receipt_for_integration(neg_err_t2, "bbb222", "scen-sha1", "adap-sha1").accepted
        is False
    )


def test_load_or_create_receipt_key_atomic_permissions_and_validation(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    key1 = load_or_create_receipt_key(ws)
    key_file = ws / RECEIPT_KEY_FILENAME

    assert len(key1) == 32
    assert key_file.is_file()
    assert not key_file.is_symlink()
    assert stat.S_IMODE(key_file.stat().st_mode) == 0o600

    # Idempotent reload returns the exact same key.
    key2 = load_or_create_receipt_key(ws)
    assert key2 == key1

    # Symlink key file is rejected.
    sym_ws = tmp_path / "sym_ws"
    sym_ws.mkdir()
    (sym_ws / RECEIPT_KEY_FILENAME).symlink_to(key_file)
    with pytest.raises(ValueError, match="symlink"):
        load_or_create_receipt_key(sym_ws)

    # Corrupted / short key file is rejected.
    short_ws = tmp_path / "short_ws"
    short_ws.mkdir()
    (short_ws / RECEIPT_KEY_FILENAME).write_bytes(b"too-short")
    with pytest.raises(ValueError, match="too short"):
        load_or_create_receipt_key(short_ws)


def test_hmac_signing_blocks_unkeyed_and_wrong_key_forgery(tmp_path: Path) -> None:
    key = load_or_create_receipt_key(tmp_path / "ws")
    other_key = load_or_create_receipt_key(tmp_path / "other_ws")
    assert key != other_key

    unsigned = BenchReceipt(
        receipt_id="rcpt-hmac-001",
        tier="tier2_authoritative",
        commit_sha="ccc333",
        scenario_sha1="scen-sha1",
        adapter_sha1="adap-sha1",
        hygiene_ok=True,
        gpu_used=True,
        provenance_ok=True,
        evidence_kind="paired_ab_3se",
        verdict="WIN",
    )

    with pytest.raises(ValueError, match="non-empty"):
        compute_receipt_digest(unsigned, hmac_key=b"")

    hmac_signed = sign_receipt(unsigned, hmac_key=key)
    assert hmac_signed.digest.startswith("hmac-sha256:")
    assert verify_receipt_digest(hmac_signed, hmac_key=key) is True
    assert verify_receipt_digest(hmac_signed, hmac_key=key, require_hmac=True) is True
    assert verify_receipt_digest(hmac_signed, hmac_key=other_key) is False
    assert verify_receipt_digest(hmac_signed) is False
    assert verify_receipt_digest(hmac_signed, require_hmac=True) is False
    assert verify_receipt_digest(hmac_signed, hmac_key=b"") is False

    # Tampering breaks HMAC verification.
    tampered = replace(hmac_signed, verdict="WIN_FAST")
    assert verify_receipt_digest(tampered, hmac_key=key) is False

    # Unkeyed plain SHA-256 self-signed receipt is hard-rejected whenever hmac_key or require_hmac is used.
    forged_sha256 = sign_receipt(unsigned)
    assert not forged_sha256.digest.startswith("hmac-sha256:")
    assert verify_receipt_digest(forged_sha256) is True
    assert verify_receipt_digest(forged_sha256, hmac_key=key) is False
    assert verify_receipt_digest(forged_sha256, require_hmac=True) is False

    res_forged_key = verify_receipt_for_integration(
        forged_sha256, "ccc333", "scen-sha1", "adap-sha1", hmac_key=key
    )
    assert res_forged_key.accepted is False
    assert res_forged_key.land_status == "rejected"
    assert any("HMAC" in r for r in res_forged_key.reasons)

    res_forged_req = verify_receipt_for_integration(
        forged_sha256, "ccc333", "scen-sha1", "adap-sha1", require_hmac=True
    )
    assert res_forged_req.accepted is False
    assert any("hmac_key" in r for r in res_forged_req.reasons)

    # Wrong-key HMAC forgery is hard-rejected.
    wrong_key_signed = sign_receipt(unsigned, hmac_key=other_key)
    res_wrong_key = verify_receipt_for_integration(
        wrong_key_signed, "ccc333", "scen-sha1", "adap-sha1", hmac_key=key
    )
    assert res_wrong_key.accepted is False
    assert any("wrong HMAC key" in r for r in res_wrong_key.reasons)

    # Valid HMAC receipt passes integration verification.
    res_ok = verify_receipt_for_integration(
        hmac_signed, "ccc333", "scen-sha1", "adap-sha1", hmac_key=key, require_tier2=True
    )
    assert res_ok.accepted is True
    assert res_ok.land_status == "verified"

    # L0Receipt and MilestoneReceipt also roundtrip cleanly with HMAC signatures.
    ms = sign_receipt(
        MilestoneReceipt(
            milestone_id="ms-hmac",
            commit_sha="ddd444",
            scenario_sha1="scen-sha1",
            adapter_sha1="adap-sha1",
            hygiene_ok=True,
            provenance_ok=True,
            bench_passed=True,
            accuracy_passed=True,
        ),
        hmac_key=key,
    )
    ms_path = tmp_path / "ms.json"
    write_receipt_json(ms_path, ms)
    reloaded_ms = read_receipt_json(ms_path)
    assert isinstance(reloaded_ms, MilestoneReceipt)
    assert verify_receipt_digest(reloaded_ms, hmac_key=key) is True
    assert verify_receipt_digest(reloaded_ms, hmac_key=other_key) is False


def test_verify_receipt_origin_blocks_worktree_and_symlink_escapes(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    receipts_dir = ws / "receipts"
    nested_dir = receipts_dir / "wave1"
    worktree_dir = ws / "worktrees" / "opt-1"
    sibling_evil_dir = ws / "receipts_evil"
    for d in (nested_dir, worktree_dir, sibling_evil_dir):
        d.mkdir(parents=True)

    key = load_or_create_receipt_key(ws)
    receipt = sign_receipt(
        BenchReceipt(
            receipt_id="rcpt-origin-1",
            tier="tier2_authoritative",
            commit_sha="eee555",
            scenario_sha1="scen-sha1",
            adapter_sha1="adap-sha1",
            hygiene_ok=True,
            gpu_used=True,
            provenance_ok=True,
            evidence_kind="paired_ab_3se",
            verdict="WIN",
        ),
        hmac_key=key,
    )

    trusted_file = receipts_dir / "opt-1.json"
    nested_file = nested_dir / "opt-2.json"
    worktree_file = worktree_dir / "bench_receipt.json"
    sibling_evil_file = sibling_evil_dir / "opt-1.json"
    for p in (trusted_file, nested_file, worktree_file, sibling_evil_file):
        write_receipt_json(p, receipt)

    # Direct and nested regular files inside trusted_receipts_dir pass.
    assert verify_receipt_origin(trusted_file, receipts_dir)[0] is True
    assert verify_receipt_origin(nested_file, receipts_dir)[0] is True

    # Worker worktree self-signed receipt is rejected.
    ok_wt, msg_wt = verify_receipt_origin(worktree_file, receipts_dir)
    assert ok_wt is False
    assert "escapes" in msg_wt

    # Traversal and prefix-collision directories are rejected.
    traversal_path = receipts_dir / ".." / "worktrees" / "opt-1" / "bench_receipt.json"
    assert verify_receipt_origin(traversal_path, receipts_dir)[0] is False
    assert verify_receipt_origin(sibling_evil_file, receipts_dir)[0] is False

    # Symlink file escaping to worktree OR pointing inside receipts is rejected.
    escape_link = receipts_dir / "escape.json"
    escape_link.symlink_to(worktree_file)
    assert verify_receipt_origin(escape_link, receipts_dir)[0] is False

    internal_link = receipts_dir / "alias.json"
    internal_link.symlink_to(trusted_file)
    assert verify_receipt_origin(internal_link, receipts_dir)[0] is False

    # Symlink directory inside receipts (escape or internal) is rejected.
    escape_dir_link = receipts_dir / "wt_link"
    escape_dir_link.symlink_to(worktree_dir)
    assert verify_receipt_origin(escape_dir_link / "bench_receipt.json", receipts_dir)[0] is False

    internal_dir_link = receipts_dir / "wave_link"
    internal_dir_link.symlink_to(nested_dir)
    assert verify_receipt_origin(internal_dir_link / "opt-2.json", receipts_dir)[0] is False

    # Legitimate mount/OS symlink ABOVE workspace does NOT cause a false rejection.
    alias_root = tmp_path / "ws_alias"
    alias_root.symlink_to(ws)
    assert (
        verify_receipt_origin(alias_root / "receipts" / "opt-1.json", alias_root / "receipts")[0]
        is True
    )

    # Missing file or missing trusted dir rejected cleanly.
    assert verify_receipt_origin(receipts_dir / "missing.json", receipts_dir)[0] is False
    assert verify_receipt_origin(trusted_file, ws / "missing_receipts")[0] is False

    # verify_receipt_for_integration enforces receipt_path + origin when trusted_receipts_dir is set.
    res_no_path = verify_receipt_for_integration(
        receipt,
        "eee555",
        "scen-sha1",
        "adap-sha1",
        hmac_key=key,
        trusted_receipts_dir=receipts_dir,
    )
    assert res_no_path.accepted is False
    assert any("receipt_path" in r for r in res_no_path.reasons)

    res_untrusted = verify_receipt_for_integration(
        receipt,
        "eee555",
        "scen-sha1",
        "adap-sha1",
        hmac_key=key,
        receipt_path=worktree_file,
        trusted_receipts_dir=receipts_dir,
    )
    assert res_untrusted.accepted is False
    assert any("Untrusted receipt origin" in r for r in res_untrusted.reasons)

    res_trusted = verify_receipt_for_integration(
        receipt,
        "eee555",
        "scen-sha1",
        "adap-sha1",
        hmac_key=key,
        receipt_path=trusted_file,
        trusted_receipts_dir=receipts_dir,
    )
    assert res_trusted.accepted is True
    assert res_trusted.land_status == "verified"
