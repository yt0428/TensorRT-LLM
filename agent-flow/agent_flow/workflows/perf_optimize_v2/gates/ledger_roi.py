# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AttributionLedger: provisional debt reconciliation, deterministic bisect, and heavy-item ROI."""

from __future__ import annotations

import math
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import yaml

from .receipt import EvidenceTier, MilestoneReceipt

ItemLandStatus = Literal["provisional", "verified", "reverted", "pruned"]
BisectOutcome = Literal["good", "bad", "skip"]
BisectStatus = Literal["continue", "culprit_found", "no_culprit", "inconclusive"]
RoiAction = Literal["notify", "prune_suggest", "stop"]
RoiVerdictKind = Literal["KEEP", "SUSPECT_LOW_ROI_NOTIFY", "SUGGEST_PRUNE", "STOP_CAMPAIGN"]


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
class MilestoneCoverageFloor:
    """Coarse-grained minimum L2 coverage floor derived from owed provisional items.

    Intentionally capped to 1-2 coarse boolean dimensions (Agg / Disagg / Disk Tier)
    rather than a rigid file-regex-to-matrix table, so Planner keeps flexible minimal-set
    planning while Python prevents obvious coverage omissions.
    """

    require_agg: bool = False
    require_disagg: bool = False
    require_disk_tier: bool = False
    reasons: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.require_agg or self.require_disagg or self.require_disk_tier)

    @property
    def required_legs(self) -> tuple[str, ...]:
        legs: list[str] = []
        if self.require_agg:
            legs.append("agg")
        if self.require_disagg:
            legs.append("disagg")
        if self.require_disk_tier:
            legs.append("disk_tier")
        return tuple(legs)

    def missing_dimensions(
        self,
        *,
        agg_covered: bool,
        disagg_covered: bool,
        disk_tier_covered: bool,
    ) -> tuple[str, ...]:
        missing: list[str] = []
        if self.require_agg and not agg_covered:
            missing.append("agg")
        if self.require_disagg and not disagg_covered:
            missing.append("disagg")
        if self.require_disk_tier and not disk_tier_covered:
            missing.append("disk_tier")
        return tuple(missing)

    def to_dict(self) -> dict[str, Any]:
        return {
            "require_agg": self.require_agg,
            "require_disagg": self.require_disagg,
            "require_disk_tier": self.require_disk_tier,
            "required_legs": list(self.required_legs),
            "reasons": list(self.reasons),
        }


def _mapping_has_disk_tier(payload: Any) -> bool:
    if isinstance(payload, Mapping):
        for k, v in payload.items():
            kl = str(k).lower()
            if any(
                tok in kl
                for tok in (
                    "disk_tier",
                    "disk_cache",
                    "kvdisk",
                    "offload_to_disk",
                    "secondary_offload",
                )
            ):
                if v not in (None, False, 0, "", {}, []):
                    return True
            if kl in ("topology", "point_id", "regime", "title", "item_id", "notes"):
                vl = str(v or "").lower()
                if "kvdisk" in vl or "disk_tier" in vl or "disk-tier" in vl:
                    return True
            if isinstance(v, (Mapping, list, tuple)) and _mapping_has_disk_tier(v):
                return True
    elif isinstance(payload, (list, tuple)):
        return any(_mapping_has_disk_tier(item) for item in payload)
    return False


def compute_milestone_coverage_floor(
    owed_items: Sequence[LedgerItem],
    *,
    receipts_by_item: Mapping[str, Mapping[str, Any]] | None = None,
    frontier_deployments: Sequence[str] = (),
) -> MilestoneCoverageFloor:
    """Derive coarse Agg/Disagg/Disk coverage floor from owed provisional items + frontier.

    Rules (capped at 1-2 dimensions, never forcing obsolete non-frontier topologies):
    - Any Agg-originating provisional item -> require at least 1 Agg leg;
    - Any Disagg-originating provisional item OR (``touches_shared_core`` while active
      frontier includes Disagg) -> require at least 1 Disagg leg;
    - Any Disk-Tier-involved provisional item -> require at least 1 Disk Tier leg
      (satisfiable inside the Disagg+Disk leg so a single compact run can cover both);
    - Pure Agg batch with no shared-core+Disagg or Disk-Tier involvement -> only Agg.
    """
    if not owed_items:
        return MilestoneCoverageFloor()

    receipt_map = receipts_by_item or {}
    frontier_deps = {str(d).strip().lower() for d in frontier_deployments if str(d).strip()}
    frontier_has_disagg = "disagg" in frontier_deps
    frontier_has_agg = ("agg" in frontier_deps) or (not frontier_deps)

    req_agg = False
    req_disagg = False
    req_disk = False
    reasons: list[str] = []

    for item in owed_items:
        rcpt = receipt_map.get(item.item_id) or receipt_map.get(item.commit_sha) or {}
        metrics = rcpt.get("metrics") if isinstance(rcpt.get("metrics"), Mapping) else rcpt
        dep = str(metrics.get("deployment") or "").strip().lower()
        if not dep:
            topo = str(metrics.get("topology") or item.title or item.item_id).lower()
            dep = "disagg" if "disagg" in topo else "agg"

        if dep == "disagg":
            if not req_disagg:
                reasons.append(f"disagg item {item.item_id} requires >=1 Disagg milestone leg")
            req_disagg = True
        else:
            if not req_agg:
                reasons.append(f"agg item {item.item_id} requires >=1 Agg milestone leg")
            req_agg = True

        if item.touches_shared_core:
            if frontier_has_agg and not req_agg:
                req_agg = True
                reasons.append(
                    f"shared-core item {item.item_id} with Agg frontier requires >=1 Agg leg"
                )
            if frontier_has_disagg and not req_disagg:
                req_disagg = True
                reasons.append(
                    f"shared-core item {item.item_id} with Disagg frontier requires >=1 Disagg leg"
                )

        if _mapping_has_disk_tier(metrics) or _mapping_has_disk_tier(
            {"title": item.title, "item_id": item.item_id, "notes": item.notes}
        ):
            if not req_disk:
                reasons.append(
                    f"disk-tier item {item.item_id} requires >=1 Disk Tier milestone leg"
                )
            req_disk = True

    return MilestoneCoverageFloor(
        require_agg=req_agg,
        require_disagg=req_disagg,
        require_disk_tier=req_disk,
        reasons=tuple(reasons),
    )


def evaluate_milestone_runtime_coverage(
    runtime_coverage: Mapping[str, Any] | None,
    *,
    expected_deployment: str = "",
    min_gsm8k_samples: int = 1319,
    expected_disk_tier: bool = False,
) -> tuple[str, tuple[str, ...]]:
    """Validate runtime coverage fingerprint collected from a milestone run.

    Returns ``(coverage_verdict, reasons)`` where ``coverage_verdict`` is one of
    ``""`` (no runtime coverage recorded), ``"PASS"``, ``"INCONCLUSIVE"``, or ``"FAIL"``.
    """
    if not isinstance(runtime_coverage, Mapping) or not runtime_coverage:
        return "", ()

    failures: list[str] = []
    inconclusive: list[str] = []

    if runtime_coverage.get("forced_al_unset") is False:
        failures.append("forced acceptance length env was active during L2 milestone")

    suites_failed = [
        str(s) for s in (runtime_coverage.get("suites_failed") or ()) if str(s).strip()
    ]
    if suites_failed:
        failures.append(f"declared L2 extra suites failed/unexecuted: {', '.join(suites_failed)}")

    skipped_extra = [
        str(s) for s in (runtime_coverage.get("skipped_extra_suites") or ()) if str(s).strip()
    ]
    if skipped_extra:
        failures.append(
            f"declared L2 extra suites skipped (fail-closed): {', '.join(skipped_extra)}"
        )

    gsm8k_n = runtime_coverage.get("gsm8k_num_samples")
    if isinstance(gsm8k_n, (int, float)) and not isinstance(gsm8k_n, bool):
        if int(gsm8k_n) < int(min_gsm8k_samples):
            failures.append(
                f"GSM8K sample count truncated ({int(gsm8k_n)} < {int(min_gsm8k_samples)})"
            )

    actual_dep = str(runtime_coverage.get("deployment") or "").strip().lower()
    exp_dep = str(expected_deployment or "").strip().lower()
    if exp_dep and actual_dep and exp_dep != actual_dep:
        inconclusive.append(
            f"target deployment mismatch: expected {exp_dep!r}, runtime observed {actual_dep!r}"
        )
    if (exp_dep == "disagg" or actual_dep == "disagg") and runtime_coverage.get(
        "disagg_kv_transfer_observed"
    ) is False:
        inconclusive.append("Disagg milestone did not observe real CTX->GEN KV transfer markers")
    disk_obs = (
        runtime_coverage.get("disk_io_observed")
        if "disk_io_observed" in runtime_coverage
        else runtime_coverage.get("disk_tier_io_observed")
    )
    if (expected_disk_tier or runtime_coverage.get("disk_tier_configured") is True) and (
        disk_obs is False
    ):
        inconclusive.append("Disk-tier milestone did not observe KVCM2 disk tier activation/I/O")

    if failures:
        return "FAIL", tuple(failures + inconclusive)
    if inconclusive:
        return "INCONCLUSIVE", tuple(inconclusive)
    return "PASS", ()


def _coverage_flags_from_record(rec: Mapping[str, Any]) -> tuple[bool, bool, bool]:
    rc = rec.get("runtime_coverage") if isinstance(rec.get("runtime_coverage"), Mapping) else {}
    dep = str(rec.get("deployment") or rc.get("deployment") or "").strip().lower()
    agg_ok = dep == "agg"
    disagg_ok = dep == "disagg" and (rc.get("disagg_kv_transfer_observed", True) is not False)
    disk_obs = (
        rc.get("disk_io_observed") if "disk_io_observed" in rc else rc.get("disk_tier_io_observed")
    )
    disk_ok = bool(
        rec.get("disk_tier_covered")
        or disk_obs
        or (rc.get("disk_tier_configured") and disk_obs is not False)
    )
    return agg_ok, disagg_ok, disk_ok


@dataclass
class LedgerItem:
    """One landed optimization entry tracked in :class:`AttributionLedger`."""

    item_id: str
    commit_sha: str
    title: str
    tier: EvidenceTier
    land_status: ItemLandStatus
    e2e_reconcile_owed: bool
    loc_added: int = 0
    loc_deleted: int = 0
    touches_shared_core: bool = False
    claimed_gain_pct: float | None = None
    measured_marginal_gain_pct: float | None = None
    receipt_id: str = ""
    reconciled_by_milestone: str | None = None
    roi_status: str = "active"
    landed_at: str = field(default_factory=_utc_now_iso)
    notes: str = ""

    @property
    def loc_delta(self) -> int:
        """Net lines of code added by this item."""
        return self.loc_added - self.loc_deleted

    @property
    def loc_churn(self) -> int:
        """Total lines of code touched (added + deleted)."""
        return self.loc_added + self.loc_deleted

    def to_dict(self) -> dict[str, Any]:
        """Serialize this ledger item to a plain dictionary."""
        return {
            "item_id": self.item_id,
            "commit_sha": self.commit_sha,
            "title": self.title,
            "tier": self.tier,
            "land_status": self.land_status,
            "e2e_reconcile_owed": self.e2e_reconcile_owed,
            "loc_added": self.loc_added,
            "loc_deleted": self.loc_deleted,
            "touches_shared_core": self.touches_shared_core,
            "claimed_gain_pct": self.claimed_gain_pct,
            "measured_marginal_gain_pct": self.measured_marginal_gain_pct,
            "receipt_id": self.receipt_id,
            "reconciled_by_milestone": self.reconciled_by_milestone,
            "roi_status": self.roi_status,
            "landed_at": self.landed_at,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LedgerItem:
        """Deserialize a :class:`LedgerItem` from a mapping."""
        claimed = data.get("claimed_gain_pct")
        marginal = data.get("measured_marginal_gain_pct")
        return cls(
            item_id=str(data["item_id"]),
            commit_sha=str(data["commit_sha"]),
            title=str(data["title"]),
            tier=data["tier"],
            land_status=data["land_status"],
            e2e_reconcile_owed=bool(data["e2e_reconcile_owed"]),
            loc_added=int(data.get("loc_added", 0)),
            loc_deleted=int(data.get("loc_deleted", 0)),
            touches_shared_core=bool(data.get("touches_shared_core", False)),
            claimed_gain_pct=None if claimed is None else float(claimed),
            measured_marginal_gain_pct=None if marginal is None else float(marginal),
            receipt_id=str(data.get("receipt_id", "")),
            reconciled_by_milestone=(
                None
                if data.get("reconciled_by_milestone") is None
                else str(data["reconciled_by_milestone"])
            ),
            roi_status=str(data.get("roi_status", "active")),
            landed_at=str(data.get("landed_at", "")),
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True)
class BisectStep:
    """Deterministic binary-search recommendation over a provisional commit batch."""

    status: BisectStatus
    next_commit: str | None
    culprit_commit: str | None
    remaining_suspects: tuple[str, ...]
    tested_count: int
    estimated_steps_remaining: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this bisect step to a plain dictionary."""
        return {
            "status": self.status,
            "next_commit": self.next_commit,
            "culprit_commit": self.culprit_commit,
            "remaining_suspects": list(self.remaining_suspects),
            "tested_count": self.tested_count,
            "estimated_steps_remaining": self.estimated_steps_remaining,
            "reason": self.reason,
        }


def _normalize_bisect_outcome(value: BisectOutcome | bool) -> BisectOutcome:
    if isinstance(value, bool):
        return "good" if value else "bad"
    if value in ("good", "bad", "skip"):
        return value
    raise ValueError(f"invalid bisect outcome {value!r}; expected 'good', 'bad', 'skip', or bool")


def plan_bisect_step(
    suspect_commits: Sequence[str],
    outcomes: Mapping[str, BisectOutcome | bool] | None = None,
) -> BisectStep:
    """Plan the next deterministic binary-search probe to isolate the first bad commit.

    ``suspect_commits`` is ordered chronologically (oldest first, newest/failing tip last)
    on top of a known-good base commit. Each entry in ``outcomes`` maps a commit SHA to
    ``"good"`` (or ``True``), ``"bad"`` (or ``False``), or ``"skip"``.
    """
    commits = list(suspect_commits)
    n = len(commits)
    norm_outcomes: dict[str, BisectOutcome] = {}
    if outcomes is not None:
        for sha, raw in outcomes.items():
            norm_outcomes[str(sha)] = _normalize_bisect_outcome(raw)

    tested_count = sum(1 for c in commits if c in norm_outcomes)
    if n == 0:
        return BisectStep(
            status="no_culprit",
            next_commit=None,
            culprit_commit=None,
            remaining_suspects=(),
            tested_count=0,
            estimated_steps_remaining=0,
            reason="No suspect commits supplied.",
        )

    lo = 0
    hi = n - 1
    for idx, sha in enumerate(commits):
        outcome = norm_outcomes.get(sha)
        if outcome == "good":
            lo = max(lo, idx + 1)
        elif outcome == "bad":
            hi = min(hi, idx)

    if lo > hi:
        # Either the failing tip itself tested good (flaky/non-reproducible failure)
        # or non-monotonic outcomes contradicted each other.
        if norm_outcomes.get(commits[-1]) == "good" and all(
            norm_outcomes.get(c) != "bad" for c in commits
        ):
            return BisectStep(
                status="no_culprit",
                next_commit=None,
                culprit_commit=None,
                remaining_suspects=(),
                tested_count=tested_count,
                estimated_steps_remaining=0,
                reason="Tip commit tested good with no failing commits; failure did not reproduce.",
            )
        return BisectStep(
            status="inconclusive",
            next_commit=None,
            culprit_commit=None,
            remaining_suspects=tuple(commits),
            tested_count=tested_count,
            estimated_steps_remaining=0,
            reason="Non-monotonic bisect outcomes (a later commit tested good after an earlier bad commit).",
        )

    remaining = tuple(commits[lo : hi + 1])
    if lo == hi:
        culprit = commits[lo]
        return BisectStep(
            status="culprit_found",
            next_commit=None,
            culprit_commit=culprit,
            remaining_suspects=(culprit,),
            tested_count=tested_count,
            estimated_steps_remaining=0,
            reason=f"Isolated single culprit commit {culprit}.",
        )

    # Search for the midpoint inside [lo, hi - 1] (since commits[hi] is already known bad,
    # or is the failing tip of the batch; testing hi itself wouldn't shrink [lo, hi]).
    probe_hi = hi - 1
    mid = (lo + probe_hi) // 2
    candidate_indices: list[int] = [mid]
    for offset in range(1, (probe_hi - lo) + 1):
        if mid + offset <= probe_hi:
            candidate_indices.append(mid + offset)
        if mid - offset >= lo:
            candidate_indices.append(mid - offset)

    next_idx: int | None = None
    for idx in candidate_indices:
        if commits[idx] not in norm_outcomes:
            next_idx = idx
            break

    if next_idx is None:
        return BisectStep(
            status="inconclusive",
            next_commit=None,
            culprit_commit=None,
            remaining_suspects=remaining,
            tested_count=tested_count,
            estimated_steps_remaining=0,
            reason=(
                f"All remaining probes before {commits[hi]} were skipped; "
                f"{len(remaining)} suspect commits remain."
            ),
        )

    untested_in_window = sum(1 for i in range(lo, hi) if commits[i] not in norm_outcomes)
    est_steps = max(1, math.ceil(math.log2(untested_in_window + 1)))
    return BisectStep(
        status="continue",
        next_commit=commits[next_idx],
        culprit_commit=None,
        remaining_suspects=remaining,
        tested_count=tested_count,
        estimated_steps_remaining=est_steps,
        reason=(
            f"Test midpoint commit {commits[next_idx]} (index {next_idx} in [{lo}, {hi}]; "
            f"{len(remaining)} suspects remaining)."
        ),
    )


@dataclass
class BisectSession:
    """Stateful helper managing a deterministic bisect over a failed provisional batch."""

    suspect_commits: list[str]
    outcomes: dict[str, BisectOutcome] = field(default_factory=dict)
    milestone_id: str = ""

    def next_step(self) -> BisectStep:
        """Compute the next bisect probe or terminal verdict."""
        return plan_bisect_step(self.suspect_commits, self.outcomes)

    def record_outcome(self, commit_sha: str, outcome: BisectOutcome | bool) -> BisectStep:
        """Record an observed outcome for ``commit_sha`` and return the next step."""
        if commit_sha not in self.suspect_commits:
            raise ValueError(f"commit {commit_sha!r} is not in suspect_commits")
        self.outcomes[commit_sha] = _normalize_bisect_outcome(outcome)
        return self.next_step()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this bisect session to a plain dictionary."""
        return {
            "milestone_id": self.milestone_id,
            "suspect_commits": list(self.suspect_commits),
            "outcomes": dict(self.outcomes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BisectSession:
        """Deserialize a :class:`BisectSession` from a mapping."""
        return cls(
            suspect_commits=[str(c) for c in data.get("suspect_commits", ())],
            outcomes={
                str(k): _normalize_bisect_outcome(v)
                for k, v in (data.get("outcomes") or {}).items()
            },
            milestone_id=str(data.get("milestone_id", "")),
        )


@dataclass(frozen=True)
class ReconcileBatchResult:
    """Result of reconciling a provisional batch against an L2 milestone receipt."""

    milestone_id: str
    passed: bool
    promoted_commits: tuple[str, ...]
    remaining_owed_commits: tuple[str, ...]
    bisect_session: BisectSession | None
    reason: str


@dataclass(frozen=True)
class RoiEvaluation:
    """Marginal ROI decision for one heavy or shared-core landed item."""

    item_id: str
    commit_sha: str
    verdict: RoiVerdictKind
    is_heavy: bool
    loc_delta: int
    touches_shared_core: bool
    remaining_marginal_gain_pct: float
    min_marginal_roi_pct: float | None
    requires_gate_h3: bool
    stop_campaign: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize this ROI evaluation to a plain dictionary."""
        return {
            "item_id": self.item_id,
            "commit_sha": self.commit_sha,
            "verdict": self.verdict,
            "is_heavy": self.is_heavy,
            "loc_delta": self.loc_delta,
            "touches_shared_core": self.touches_shared_core,
            "remaining_marginal_gain_pct": self.remaining_marginal_gain_pct,
            "min_marginal_roi_pct": self.min_marginal_roi_pct,
            "requires_gate_h3": self.requires_gate_h3,
            "stop_campaign": self.stop_campaign,
            "reason": self.reason,
        }


def evaluate_heavy_item_roi(
    item: LedgerItem,
    remaining_marginal_gain_pct: float,
    min_marginal_roi_pct: float | None,
    heavy_loc_threshold: int = 2000,
    low_roi_action: RoiAction = "notify",
) -> RoiEvaluation:
    """Evaluate marginal ROI of a heavy or shared-core landed optimization.

    Only items with ``loc_delta > heavy_loc_threshold`` or ``touches_shared_core`` are
    candidates for low-ROI pruning. Never outputs ``STOP_CAMPAIGN`` by default.
    """
    if low_roi_action not in ("notify", "prune_suggest", "stop"):
        raise ValueError(
            f"invalid low_roi_action {low_roi_action!r}; expected 'notify', 'prune_suggest', or 'stop'"
        )

    is_heavy = (item.loc_delta > heavy_loc_threshold) or item.touches_shared_core
    if not is_heavy:
        return RoiEvaluation(
            item_id=item.item_id,
            commit_sha=item.commit_sha,
            verdict="KEEP",
            is_heavy=False,
            loc_delta=item.loc_delta,
            touches_shared_core=item.touches_shared_core,
            remaining_marginal_gain_pct=remaining_marginal_gain_pct,
            min_marginal_roi_pct=min_marginal_roi_pct,
            requires_gate_h3=False,
            stop_campaign=False,
            reason=(
                f"Lightweight non-core item (loc_delta={item.loc_delta} <= {heavy_loc_threshold}) "
                "is exempt from heavy-item LOO pruning."
            ),
        )

    if min_marginal_roi_pct is None:
        return RoiEvaluation(
            item_id=item.item_id,
            commit_sha=item.commit_sha,
            verdict="KEEP",
            is_heavy=True,
            loc_delta=item.loc_delta,
            touches_shared_core=item.touches_shared_core,
            remaining_marginal_gain_pct=remaining_marginal_gain_pct,
            min_marginal_roi_pct=None,
            requires_gate_h3=False,
            stop_campaign=False,
            reason="No min_marginal_roi_pct configured; keeping heavy item.",
        )

    if remaining_marginal_gain_pct >= min_marginal_roi_pct:
        return RoiEvaluation(
            item_id=item.item_id,
            commit_sha=item.commit_sha,
            verdict="KEEP",
            is_heavy=True,
            loc_delta=item.loc_delta,
            touches_shared_core=item.touches_shared_core,
            remaining_marginal_gain_pct=remaining_marginal_gain_pct,
            min_marginal_roi_pct=min_marginal_roi_pct,
            requires_gate_h3=False,
            stop_campaign=False,
            reason=(
                f"Remaining marginal gain {remaining_marginal_gain_pct:+.2f}% >= "
                f"min_marginal_roi_pct {min_marginal_roi_pct:.2f}%."
            ),
        )

    stop_campaign = False
    if low_roi_action == "prune_suggest":
        verdict: RoiVerdictKind = "SUGGEST_PRUNE"
        reason = (
            f"Heavy item {item.item_id} (loc_delta={item.loc_delta}, "
            f"shared_core={item.touches_shared_core}) dropped to {remaining_marginal_gain_pct:+.2f}% "
            f"< {min_marginal_roi_pct:.2f}%; suggesting Gate H3 single-item prune (campaign continues)."
        )
    elif low_roi_action == "stop":
        verdict = "STOP_CAMPAIGN"
        stop_campaign = True
        reason = (
            f"Heavy item {item.item_id} (loc_delta={item.loc_delta}, "
            f"shared_core={item.touches_shared_core}) dropped to {remaining_marginal_gain_pct:+.2f}% "
            f"< {min_marginal_roi_pct:.2f}%; stopping campaign per configured low_roi_action='stop'."
        )
    else:
        verdict = "SUSPECT_LOW_ROI_NOTIFY"
        reason = (
            f"Heavy item {item.item_id} (loc_delta={item.loc_delta}, "
            f"shared_core={item.touches_shared_core}) dropped to {remaining_marginal_gain_pct:+.2f}% "
            f"< {min_marginal_roi_pct:.2f}%; notifying planner/human at Gate H3 (campaign continues)."
        )

    return RoiEvaluation(
        item_id=item.item_id,
        commit_sha=item.commit_sha,
        verdict=verdict,
        is_heavy=True,
        loc_delta=item.loc_delta,
        touches_shared_core=item.touches_shared_core,
        remaining_marginal_gain_pct=remaining_marginal_gain_pct,
        min_marginal_roi_pct=min_marginal_roi_pct,
        requires_gate_h3=True,
        stop_campaign=stop_campaign,
        reason=reason,
    )


@dataclass
class AttributionLedger:
    """Durable YAML ledger of landed optimizations, provisional debt, and milestones."""

    items: list[LedgerItem] = field(default_factory=list)
    milestones: list[dict[str, Any]] = field(default_factory=list)
    version: int = 1

    def record_landed_item(
        self,
        item: LedgerItem | None = None,
        *,
        item_id: str = "",
        commit_sha: str = "",
        title: str = "",
        tier: EvidenceTier = "tier1_fast",
        land_status: ItemLandStatus | None = None,
        e2e_reconcile_owed: bool | None = None,
        loc_added: int = 0,
        loc_deleted: int = 0,
        touches_shared_core: bool = False,
        claimed_gain_pct: float | None = None,
        receipt_id: str = "",
        notes: str = "",
    ) -> LedgerItem:
        """Append a landed optimization to the ledger."""
        if item is None:
            if not item_id or not commit_sha:
                raise ValueError("item_id and commit_sha are required when item is not supplied")
            resolved_status: ItemLandStatus = (
                land_status
                if land_status is not None
                else ("provisional" if tier == "tier1_fast" else "verified")
            )
            resolved_owed = (
                e2e_reconcile_owed
                if e2e_reconcile_owed is not None
                else (resolved_status == "provisional")
            )
            item = LedgerItem(
                item_id=item_id,
                commit_sha=commit_sha,
                title=title or item_id,
                tier=tier,
                land_status=resolved_status,
                e2e_reconcile_owed=resolved_owed,
                loc_added=loc_added,
                loc_deleted=loc_deleted,
                touches_shared_core=touches_shared_core,
                claimed_gain_pct=claimed_gain_pct,
                receipt_id=receipt_id,
                notes=notes,
            )

        if any(existing.item_id == item.item_id for existing in self.items):
            raise ValueError(f"duplicate ledger item_id: {item.item_id!r}")
        self.items.append(item)
        return item

    def owed_items(self) -> list[LedgerItem]:
        """Return all provisional items that still owe L2 E2E reconciliation."""
        return [
            item
            for item in self.items
            if item.e2e_reconcile_owed and item.land_status == "provisional"
        ]

    def get_by_commit(self, commit_sha: str) -> LedgerItem | None:
        """Find the first ledger item matching ``commit_sha``."""
        for item in self.items:
            if item.commit_sha == commit_sha:
                return item
        return None

    def reconcile_provisional_batch(
        self,
        milestone_receipt: MilestoneReceipt,
        passed: bool,
        *,
        commit_shas: Sequence[str] | None = None,
        coverage_floor: MilestoneCoverageFloor | None = None,
    ) -> ReconcileBatchResult:
        """Reconcile owed provisional items against an L2 milestone receipt.

        When ``passed`` is True and ``milestone_receipt.all_checks_passed`` is True:
        - If ``coverage_floor`` is omitted or satisfied by the cumulative passing milestone
          legs recorded for ``milestone_receipt.commit_sha``, all selected owed items
          transition to ``verified`` with ``e2e_reconcile_owed = False``.
        - If ``coverage_floor`` still has unmet dimensions (e.g., an Agg leg passed while
          a parallel Disagg/Disk leg is still pending), the leg is recorded as passing
          without triggering a bisect, and owed items remain provisional until the
          remaining required leg(s) pass.
        Otherwise, items remain provisional and a :class:`BisectSession` is returned over
        the suspect commits.
        """
        owed = self.owed_items()
        if commit_shas is not None:
            target_set = set(commit_shas)
            targets = [item for item in owed if item.commit_sha in target_set]
        elif milestone_receipt.reconciled_commits:
            target_set = set(milestone_receipt.reconciled_commits)
            targets = [item for item in owed if item.commit_sha in target_set]
        else:
            targets = owed

        effective_pass = bool(passed) and milestone_receipt.all_checks_passed
        rc_map = (
            dict(milestone_receipt.runtime_coverage)
            if isinstance(milestone_receipt.runtime_coverage, Mapping)
            else {}
        )
        leg_dep = (
            str(
                rc_map.get("deployment")
                or milestone_receipt.frontier_metrics.get("deployment")
                or ""
            )
            .strip()
            .lower()
        )
        leg_disk = bool(
            rc_map.get("disk_io_observed")
            or (rc_map.get("disk_tier_configured") and rc_map.get("disk_io_observed") is not False)
        )
        milestone_entry: dict[str, Any] = {
            "milestone_id": milestone_receipt.milestone_id,
            "commit_sha": milestone_receipt.commit_sha,
            "passed": effective_pass,
            "target_commits": [item.commit_sha for item in targets],
            "recorded_at": _utc_now_iso(),
        }
        if leg_dep:
            milestone_entry["deployment"] = leg_dep
        if leg_disk:
            milestone_entry["disk_tier_covered"] = True
        if milestone_receipt.coverage_verdict:
            milestone_entry["coverage_verdict"] = milestone_receipt.coverage_verdict
        if rc_map:
            milestone_entry["runtime_coverage"] = rc_map
        self.milestones.append(milestone_entry)

        if effective_pass:
            if coverage_floor is not None and not coverage_floor.is_empty:
                agg_cov = False
                disagg_cov = False
                disk_cov = False
                has_any_typed_leg = False
                for m_rec in self.milestones:
                    if not m_rec.get("passed"):
                        continue
                    if str(m_rec.get("commit_sha") or "") != milestone_receipt.commit_sha:
                        continue
                    a_ok, d_ok, k_ok = _coverage_flags_from_record(m_rec)
                    if a_ok or d_ok or k_ok or m_rec.get("runtime_coverage"):
                        has_any_typed_leg = True
                    agg_cov = agg_cov or a_ok
                    disagg_cov = disagg_cov or d_ok
                    disk_cov = disk_cov or k_ok
                if has_any_typed_leg:
                    missing = coverage_floor.missing_dimensions(
                        agg_covered=agg_cov,
                        disagg_covered=disagg_cov,
                        disk_tier_covered=disk_cov,
                    )
                    if missing:
                        covered_dims = [
                            name
                            for name, ok in (
                                ("agg", agg_cov),
                                ("disagg", disagg_cov),
                                ("disk_tier", disk_cov),
                            )
                            if ok
                        ]
                        return ReconcileBatchResult(
                            milestone_id=milestone_receipt.milestone_id,
                            passed=True,
                            promoted_commits=(),
                            remaining_owed_commits=tuple(
                                item.commit_sha for item in self.owed_items()
                            ),
                            bisect_session=None,
                            reason=(
                                f"Milestone leg {milestone_receipt.milestone_id} passed "
                                f"(covered={covered_dims or ['unspecified']}); awaiting remaining "
                                f"coverage floor dimension(s): {', '.join(missing)} before "
                                "promoting provisional batch."
                            ),
                        )

            promoted: list[str] = []
            for item in targets:
                item.land_status = "verified"
                item.e2e_reconcile_owed = False
                item.reconciled_by_milestone = milestone_receipt.milestone_id
                promoted.append(item.commit_sha)
            remaining = tuple(item.commit_sha for item in self.owed_items())
            return ReconcileBatchResult(
                milestone_id=milestone_receipt.milestone_id,
                passed=True,
                promoted_commits=tuple(promoted),
                remaining_owed_commits=remaining,
                bisect_session=None,
                reason=f"Promoted {len(promoted)} provisional item(s) to verified.",
            )

        suspect_commits = [item.commit_sha for item in targets]
        session = BisectSession(
            suspect_commits=suspect_commits,
            milestone_id=milestone_receipt.milestone_id,
        )
        why = (
            "Milestone receipt checks failed despite passed=True."
            if passed and not milestone_receipt.all_checks_passed
            else "L2 milestone reconciliation failed; bisect session initialized over provisional batch."
        )
        return ReconcileBatchResult(
            milestone_id=milestone_receipt.milestone_id,
            passed=False,
            promoted_commits=(),
            remaining_owed_commits=tuple(item.commit_sha for item in self.owed_items()),
            bisect_session=session,
            reason=why,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this ledger to a plain dictionary."""
        return {
            "version": self.version,
            "items": [item.to_dict() for item in self.items],
            "milestones": list(self.milestones),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AttributionLedger:
        """Deserialize an :class:`AttributionLedger` from a mapping."""
        raw_items = data.get("items") or []
        raw_milestones = data.get("milestones") or []
        return cls(
            version=int(data.get("version", 1)),
            items=[LedgerItem.from_dict(entry) for entry in raw_items],
            milestones=[dict(m) for m in raw_milestones],
        )

    def save_yaml(self, path: str | Path) -> None:
        """Atomically persist the ledger as YAML."""
        text = yaml.safe_dump(self.to_dict(), sort_keys=False, default_flow_style=False)
        _write_text_atomic(Path(path), text)

    @classmethod
    def load_yaml(cls, path: str | Path) -> AttributionLedger:
        """Load an :class:`AttributionLedger` from YAML."""
        file_path = Path(path)
        data = yaml.safe_load(file_path.read_text(encoding="utf-8"))
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise ValueError(f"ledger YAML {file_path} must be a mapping")
        return cls.from_dict(data)

    @classmethod
    def load_or_empty(cls, path: str | Path) -> AttributionLedger:
        """Load an :class:`AttributionLedger` if ``path`` exists, otherwise return an empty one."""
        file_path = Path(path)
        if not file_path.exists():
            return cls()
        return cls.load_yaml(file_path)


def reconcile_provisional_batch(
    ledger: AttributionLedger,
    milestone_receipt: MilestoneReceipt,
    passed: bool,
    *,
    commit_shas: Sequence[str] | None = None,
    coverage_floor: MilestoneCoverageFloor | None = None,
) -> ReconcileBatchResult:
    """Module-level wrapper around :meth:`AttributionLedger.reconcile_provisional_batch`."""
    return ledger.reconcile_provisional_batch(
        milestone_receipt,
        passed,
        commit_shas=commit_shas,
        coverage_floor=coverage_floor,
    )


__all__ = [
    "AttributionLedger",
    "BisectOutcome",
    "BisectSession",
    "BisectStatus",
    "BisectStep",
    "ItemLandStatus",
    "LedgerItem",
    "MilestoneCoverageFloor",
    "ReconcileBatchResult",
    "RoiAction",
    "RoiEvaluation",
    "RoiVerdictKind",
    "compute_milestone_coverage_floor",
    "evaluate_heavy_item_roi",
    "evaluate_milestone_runtime_coverage",
    "plan_bisect_step",
    "reconcile_provisional_batch",
]
