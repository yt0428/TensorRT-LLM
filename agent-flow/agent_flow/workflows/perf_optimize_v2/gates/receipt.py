# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tiered machine-readable verification receipts (blocks Tier-0, tracks Tier-1 debt)."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, TypeVar

import yaml

EvidenceTier = Literal["tier0_none", "tier1_fast", "tier2_authoritative"]
LandStatus = Literal["rejected", "provisional", "verified"]

_VALID_TIERS: frozenset[str] = frozenset({"tier0_none", "tier1_fast", "tier2_authoritative"})
_TIER1_PASSING_VERDICTS: frozenset[str] = frozenset(
    {"PASS", "OK", "WIN", "WIN_FAST", "PROVISIONAL_PASS", "KEEP"}
)
_TIER2_PASSING_VERDICTS: frozenset[str] = frozenset({"WIN_FAST", "WIN", "KEEP", "PASS"})
_FORBIDDEN_EVIDENCE_KINDS: frozenset[str] = frozenset({"", "none", "conjecture", "manual_claim"})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


@dataclass(frozen=True)
class L0Receipt:
    """Zero/micro-cost pre-screen receipt (Gate 0 + SOL consensus + sim/microbench)."""

    receipt_id: str
    commit_sha: str
    scenario_sha1: str
    gate0_drift_ok: bool
    sol_consensus_ok: bool = True
    prescreen_kind: str = ""
    predicted_gain_pct: float | None = None
    rough_tolerance_ok: bool = True
    artifact_paths: tuple[str, ...] = ()
    created_at: str = field(default_factory=_utc_now_iso)
    digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize this L0 receipt to a plain dictionary."""
        return {
            "kind": "l0_receipt",
            "receipt_id": self.receipt_id,
            "commit_sha": self.commit_sha,
            "scenario_sha1": self.scenario_sha1,
            "gate0_drift_ok": self.gate0_drift_ok,
            "sol_consensus_ok": self.sol_consensus_ok,
            "prescreen_kind": self.prescreen_kind,
            "predicted_gain_pct": self.predicted_gain_pct,
            "rough_tolerance_ok": self.rough_tolerance_ok,
            "artifact_paths": list(self.artifact_paths),
            "created_at": self.created_at,
            "digest": self.digest,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> L0Receipt:
        """Deserialize an :class:`L0Receipt` from a mapping."""
        return cls(
            receipt_id=str(data["receipt_id"]),
            commit_sha=str(data["commit_sha"]),
            scenario_sha1=str(data["scenario_sha1"]),
            gate0_drift_ok=bool(data["gate0_drift_ok"]),
            sol_consensus_ok=bool(data.get("sol_consensus_ok", True)),
            prescreen_kind=str(data.get("prescreen_kind", "")),
            predicted_gain_pct=(
                float(data["predicted_gain_pct"])
                if data.get("predicted_gain_pct") is not None
                else None
            ),
            rough_tolerance_ok=bool(data.get("rough_tolerance_ok", True)),
            artifact_paths=tuple(str(p) for p in data.get("artifact_paths", ())),
            created_at=str(data.get("created_at", "")),
            digest=str(data.get("digest", "")),
        )

    def to_json(self) -> str:
        """Serialize to deterministic JSON."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, text: str) -> L0Receipt:
        """Deserialize from JSON text."""
        return cls.from_dict(json.loads(text))

    def to_yaml(self) -> str:
        """Serialize to deterministic YAML."""
        return yaml.safe_dump(self.to_dict(), sort_keys=True, default_flow_style=False)

    @classmethod
    def from_yaml(cls, text: str) -> L0Receipt:
        """Deserialize from YAML text."""
        data = yaml.safe_load(text)
        if not isinstance(data, Mapping):
            raise ValueError("L0Receipt YAML must be a mapping")
        return cls.from_dict(data)


@dataclass(frozen=True)
class BenchReceipt:
    """L1/L2 machine-readable runtime evidence receipt for candidate integration."""

    receipt_id: str
    tier: EvidenceTier
    commit_sha: str
    scenario_sha1: str
    adapter_sha1: str
    hygiene_ok: bool
    gpu_used: bool
    provenance_ok: bool
    evidence_kind: str
    verdict: str
    logits_check_ok: bool | None = None
    failed_requests: int = 0
    fatal_errors: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)
    artifact_paths: tuple[str, ...] = ()
    created_at: str = field(default_factory=_utc_now_iso)
    digest: str = ""

    def __post_init__(self) -> None:
        if self.tier not in _VALID_TIERS:
            raise ValueError(
                f"invalid evidence tier {self.tier!r}; expected one of {sorted(_VALID_TIERS)}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this bench receipt to a plain dictionary."""
        return {
            "kind": "bench_receipt",
            "receipt_id": self.receipt_id,
            "tier": self.tier,
            "commit_sha": self.commit_sha,
            "scenario_sha1": self.scenario_sha1,
            "adapter_sha1": self.adapter_sha1,
            "hygiene_ok": self.hygiene_ok,
            "gpu_used": self.gpu_used,
            "provenance_ok": self.provenance_ok,
            "evidence_kind": self.evidence_kind,
            "verdict": self.verdict,
            "logits_check_ok": self.logits_check_ok,
            "failed_requests": self.failed_requests,
            "fatal_errors": self.fatal_errors,
            "metrics": dict(self.metrics),
            "artifact_paths": list(self.artifact_paths),
            "created_at": self.created_at,
            "digest": self.digest,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BenchReceipt:
        """Deserialize a :class:`BenchReceipt` from a mapping."""
        logits = data.get("logits_check_ok")
        return cls(
            receipt_id=str(data["receipt_id"]),
            tier=data["tier"],
            commit_sha=str(data["commit_sha"]),
            scenario_sha1=str(data["scenario_sha1"]),
            adapter_sha1=str(data["adapter_sha1"]),
            hygiene_ok=bool(data["hygiene_ok"]),
            gpu_used=bool(data["gpu_used"]),
            provenance_ok=bool(data["provenance_ok"]),
            evidence_kind=str(data["evidence_kind"]),
            verdict=str(data["verdict"]),
            logits_check_ok=None if logits is None else bool(logits),
            failed_requests=int(data.get("failed_requests", 0)),
            fatal_errors=int(data.get("fatal_errors", 0)),
            metrics=dict(data.get("metrics") or {}),
            artifact_paths=tuple(str(p) for p in data.get("artifact_paths", ())),
            created_at=str(data.get("created_at", "")),
            digest=str(data.get("digest", "")),
        )

    def to_json(self) -> str:
        """Serialize to deterministic JSON."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, text: str) -> BenchReceipt:
        """Deserialize from JSON text."""
        return cls.from_dict(json.loads(text))

    def to_yaml(self) -> str:
        """Serialize to deterministic YAML."""
        return yaml.safe_dump(self.to_dict(), sort_keys=True, default_flow_style=False)

    @classmethod
    def from_yaml(cls, text: str) -> BenchReceipt:
        """Deserialize from YAML text."""
        data = yaml.safe_load(text)
        if not isinstance(data, Mapping):
            raise ValueError("BenchReceipt YAML must be a mapping")
        return cls.from_dict(data)


@dataclass(frozen=True)
class MilestoneReceipt:
    """L2 authoritative milestone reconciliation receipt."""

    milestone_id: str
    commit_sha: str
    scenario_sha1: str
    adapter_sha1: str
    hygiene_ok: bool
    provenance_ok: bool
    bench_passed: bool
    accuracy_passed: bool
    challenger_passed: bool = True
    failed_requests: int = 0
    fatal_errors: int = 0
    reconciled_commits: tuple[str, ...] = ()
    accuracy_scores: dict[str, float] = field(default_factory=dict)
    frontier_metrics: dict[str, Any] = field(default_factory=dict)
    artifact_paths: tuple[str, ...] = ()
    created_at: str = field(default_factory=_utc_now_iso)
    digest: str = ""

    @property
    def all_checks_passed(self) -> bool:
        """Whether every L2 check in this milestone passed with zero errors."""
        return (
            self.hygiene_ok
            and self.provenance_ok
            and self.bench_passed
            and self.accuracy_passed
            and self.challenger_passed
            and self.failed_requests == 0
            and self.fatal_errors == 0
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this milestone receipt to a plain dictionary."""
        return {
            "kind": "milestone_receipt",
            "milestone_id": self.milestone_id,
            "commit_sha": self.commit_sha,
            "scenario_sha1": self.scenario_sha1,
            "adapter_sha1": self.adapter_sha1,
            "hygiene_ok": self.hygiene_ok,
            "provenance_ok": self.provenance_ok,
            "bench_passed": self.bench_passed,
            "accuracy_passed": self.accuracy_passed,
            "challenger_passed": self.challenger_passed,
            "failed_requests": self.failed_requests,
            "fatal_errors": self.fatal_errors,
            "reconciled_commits": list(self.reconciled_commits),
            "accuracy_scores": dict(self.accuracy_scores),
            "frontier_metrics": dict(self.frontier_metrics),
            "artifact_paths": list(self.artifact_paths),
            "created_at": self.created_at,
            "digest": self.digest,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MilestoneReceipt:
        """Deserialize a :class:`MilestoneReceipt` from a mapping."""
        return cls(
            milestone_id=str(data["milestone_id"]),
            commit_sha=str(data["commit_sha"]),
            scenario_sha1=str(data["scenario_sha1"]),
            adapter_sha1=str(data["adapter_sha1"]),
            hygiene_ok=bool(data["hygiene_ok"]),
            provenance_ok=bool(data["provenance_ok"]),
            bench_passed=bool(data["bench_passed"]),
            accuracy_passed=bool(data["accuracy_passed"]),
            challenger_passed=bool(data.get("challenger_passed", True)),
            failed_requests=int(data.get("failed_requests", 0)),
            fatal_errors=int(data.get("fatal_errors", 0)),
            reconciled_commits=tuple(str(c) for c in data.get("reconciled_commits", ())),
            accuracy_scores={
                str(k): float(v) for k, v in (data.get("accuracy_scores") or {}).items()
            },
            frontier_metrics=dict(data.get("frontier_metrics") or {}),
            artifact_paths=tuple(str(p) for p in data.get("artifact_paths", ())),
            created_at=str(data.get("created_at", "")),
            digest=str(data.get("digest", "")),
        )

    def to_json(self) -> str:
        """Serialize to deterministic JSON."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, text: str) -> MilestoneReceipt:
        """Deserialize from JSON text."""
        return cls.from_dict(json.loads(text))

    def to_yaml(self) -> str:
        """Serialize to deterministic YAML."""
        return yaml.safe_dump(self.to_dict(), sort_keys=True, default_flow_style=False)

    @classmethod
    def from_yaml(cls, text: str) -> MilestoneReceipt:
        """Deserialize from YAML text."""
        data = yaml.safe_load(text)
        if not isinstance(data, Mapping):
            raise ValueError("MilestoneReceipt YAML must be a mapping")
        return cls.from_dict(data)


@dataclass(frozen=True)
class ReceiptVerification:
    """Integration verdict returned by :func:`verify_receipt_for_integration`."""

    accepted: bool
    land_status: LandStatus
    e2e_reconcile_owed: bool
    tier: EvidenceTier
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this verification verdict to a plain dictionary."""
        return {
            "accepted": self.accepted,
            "land_status": self.land_status,
            "e2e_reconcile_owed": self.e2e_reconcile_owed,
            "tier": self.tier,
            "reasons": list(self.reasons),
        }


ReceiptT = TypeVar("ReceiptT", L0Receipt, BenchReceipt, MilestoneReceipt)


def compute_receipt_digest(
    receipt: L0Receipt | BenchReceipt | MilestoneReceipt | Mapping[str, Any],
) -> str:
    """Compute a canonical SHA-256 hex digest over ``receipt`` excluding ``digest``."""
    payload = dict(receipt.to_dict() if not isinstance(receipt, Mapping) else receipt)
    payload.pop("digest", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sign_receipt(receipt: ReceiptT) -> ReceiptT:
    """Return a copy of ``receipt`` stamped with its canonical SHA-256 ``digest``."""
    return replace(receipt, digest=compute_receipt_digest(receipt))


def verify_receipt_digest(receipt: L0Receipt | BenchReceipt | MilestoneReceipt) -> bool:
    """Verify that ``receipt.digest`` is present and matches its canonical payload."""
    if not receipt.digest:
        return False
    expected = compute_receipt_digest(receipt)
    return hmac.compare_digest(receipt.digest, expected)


def verify_receipt_for_integration(
    receipt: BenchReceipt,
    expected_commit_sha: str,
    expected_scenario_sha1: str,
    expected_adapter_sha1: str,
    *,
    require_tier2: bool = False,
    verify_digest: bool = True,
) -> ReceiptVerification:
    """Verify a :class:`BenchReceipt` before allowing branch integration.

    Hard rules:
      - ``tier0_none`` receipts are always rejected.
      - ``hygiene_ok`` must be True.
      - ``commit_sha``, ``scenario_sha1``, and ``adapter_sha1`` must match exactly.
      - When ``gpu_used`` is True, ``provenance_ok`` must be True.
      - Zero failed requests and zero fatal errors are required.
      - Valid ``tier1_fast`` receipts land as ``provisional`` with ``e2e_reconcile_owed=True``.
      - Valid ``tier2_authoritative`` receipts land as ``verified`` with ``e2e_reconcile_owed=False``.
    """
    reasons: list[str] = []

    if verify_digest and not verify_receipt_digest(receipt):
        reasons.append("Receipt digest is missing or does not match payload (possible tampering).")

    if receipt.tier == "tier0_none":
        reasons.append("Tier-0 receipts without machine-readable runtime evidence are forbidden.")

    if receipt.evidence_kind.strip().lower() in _FORBIDDEN_EVIDENCE_KINDS:
        reasons.append(f"Invalid or empty evidence_kind: {receipt.evidence_kind!r}.")

    if not receipt.hygiene_ok:
        reasons.append("Static hygiene gate did not pass (hygiene_ok is False).")

    if not expected_commit_sha or receipt.commit_sha != expected_commit_sha:
        reasons.append(
            f"commit_sha mismatch: receipt={receipt.commit_sha!r} vs expected={expected_commit_sha!r}."
        )

    if not expected_scenario_sha1 or receipt.scenario_sha1 != expected_scenario_sha1:
        reasons.append(
            f"scenario_sha1 mismatch: receipt={receipt.scenario_sha1!r} "
            f"vs expected={expected_scenario_sha1!r}."
        )

    if not expected_adapter_sha1 or receipt.adapter_sha1 != expected_adapter_sha1:
        reasons.append(
            f"adapter_sha1 mismatch: receipt={receipt.adapter_sha1!r} "
            f"vs expected={expected_adapter_sha1!r}."
        )

    if receipt.gpu_used and not receipt.provenance_ok:
        reasons.append(
            "GPU was used but resolvehook provenance_ok is False (tree contamination risk)."
        )

    if receipt.failed_requests > 0 or receipt.fatal_errors > 0:
        reasons.append(
            f"Non-zero runtime errors: failed_requests={receipt.failed_requests}, "
            f"fatal_errors={receipt.fatal_errors}."
        )

    if require_tier2 and receipt.tier != "tier2_authoritative":
        reasons.append(f"Tier-2 authoritative receipt is required, got {receipt.tier!r}.")

    verdict_upper = receipt.verdict.strip().upper()
    if receipt.tier == "tier1_fast":
        if receipt.logits_check_ok is False:
            reasons.append("Tier-1 logits_check failed (logits_check_ok is False).")
        if (
            "smoke" in receipt.evidence_kind.lower() or "logits" in receipt.evidence_kind.lower()
        ) and receipt.logits_check_ok is not True:
            reasons.append("Tier-1 smoke/logits evidence requires logits_check_ok=True.")
        if verdict_upper not in _TIER1_PASSING_VERDICTS:
            reasons.append(
                f"Tier-1 receipt verdict {receipt.verdict!r} is not a passing verdict "
                f"(allowed: {sorted(_TIER1_PASSING_VERDICTS)})."
            )
    elif receipt.tier == "tier2_authoritative":
        if verdict_upper not in _TIER2_PASSING_VERDICTS:
            reasons.append(
                f"Tier-2 authoritative receipt verdict {receipt.verdict!r} is not accepted "
                f"(allowed: {sorted(_TIER2_PASSING_VERDICTS)})."
            )

    if reasons:
        return ReceiptVerification(
            accepted=False,
            land_status="rejected",
            e2e_reconcile_owed=False,
            tier=receipt.tier,
            reasons=tuple(reasons),
        )

    if receipt.tier == "tier1_fast":
        return ReceiptVerification(
            accepted=True,
            land_status="provisional",
            e2e_reconcile_owed=True,
            tier="tier1_fast",
            reasons=(),
        )

    return ReceiptVerification(
        accepted=True,
        land_status="verified",
        e2e_reconcile_owed=False,
        tier="tier2_authoritative",
        reasons=(),
    )


verify_receipt = verify_receipt_for_integration


def write_receipt_json(
    path: str | Path,
    receipt: L0Receipt | BenchReceipt | MilestoneReceipt,
) -> None:
    """Atomically write a receipt as JSON."""
    _write_text_atomic(Path(path), receipt.to_json())


def write_receipt_yaml(
    path: str | Path,
    receipt: L0Receipt | BenchReceipt | MilestoneReceipt,
) -> None:
    """Atomically write a receipt as YAML."""
    _write_text_atomic(Path(path), receipt.to_yaml())


def _parse_receipt_mapping(data: Mapping[str, Any]) -> L0Receipt | BenchReceipt | MilestoneReceipt:
    kind = data.get("kind")
    if kind == "l0_receipt":
        return L0Receipt.from_dict(data)
    if kind == "bench_receipt":
        return BenchReceipt.from_dict(data)
    if kind == "milestone_receipt":
        return MilestoneReceipt.from_dict(data)
    raise ValueError(f"unknown receipt kind {kind!r}")


def read_receipt_json(path: str | Path) -> L0Receipt | BenchReceipt | MilestoneReceipt:
    """Read any receipt type from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"receipt JSON {path} must be an object")
    return _parse_receipt_mapping(data)


def read_receipt_yaml(path: str | Path) -> L0Receipt | BenchReceipt | MilestoneReceipt:
    """Read any receipt type from a YAML file."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"receipt YAML {path} must be a mapping")
    return _parse_receipt_mapping(data)


__all__ = [
    "BenchReceipt",
    "EvidenceTier",
    "L0Receipt",
    "LandStatus",
    "MilestoneReceipt",
    "ReceiptVerification",
    "compute_receipt_digest",
    "read_receipt_json",
    "read_receipt_yaml",
    "sign_receipt",
    "verify_receipt",
    "verify_receipt_digest",
    "verify_receipt_for_integration",
    "write_receipt_json",
    "write_receipt_yaml",
]
