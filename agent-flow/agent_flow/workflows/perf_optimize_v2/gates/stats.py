# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Statistical noise gates: single-arm cache, paired A/B 3-SE, inert/split, and Pareto."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

MetricField = Literal["y_value", "x_value"]
SingleArmVerdictKind = Literal["WIN_FAST", "LOSS_FAST", "NEED_PAIRED_AB", "FAIL_UNSTABLE"]
PairedVerdictKind = Literal["WIN", "LOSS", "NEUTRAL", "FAIL_UNSTABLE"]
MultiPointVerdictKind = Literal[
    "KEEP",
    "REJECT",
    "NEUTRAL",
    "SPLIT_NEEDED",
    "FAIL_CONSTRAINT",
    "FAIL_UNSTABLE",
]


@dataclass(frozen=True)
class BenchSample:
    """One measured operating point sample."""

    point_id: str
    regime: str
    x_value: float
    y_value: float
    extra_metrics: dict[str, float] = field(default_factory=dict)
    failed_requests: int = 0
    fatal_errors: int = 0
    path_triggered: bool = True
    topology: str = ""
    concurrency: int | None = None

    @property
    def is_stable(self) -> bool:
        """Whether the sample ran with zero failed requests and zero fatal errors."""
        return self.failed_requests == 0 and self.fatal_errors == 0

    def metric_value(self, metric_field: MetricField) -> float:
        """Return the scalar value selected by ``metric_field``."""
        return self.y_value if metric_field == "y_value" else self.x_value


@dataclass(frozen=True)
class NoisePolicy:
    """Noise and significance thresholds for L1/L2 comparisons."""

    min_rel_pct: float = 1.0
    gray_zone_pct: float = 2.5
    se_multiplier: float = 3.0
    max_regression_pct: float | None = None
    higher_is_better: bool = True
    metric_field: MetricField = "y_value"
    tradeoff_net_pct: float = 1.0
    max_tradeoff_regress_pct: float = 2.5

    def __post_init__(self) -> None:
        if self.min_rel_pct < 0:
            raise ValueError(f"min_rel_pct must be >= 0, got {self.min_rel_pct}")
        if self.gray_zone_pct < 0:
            raise ValueError(f"gray_zone_pct must be >= 0, got {self.gray_zone_pct}")
        if self.se_multiplier <= 0:
            raise ValueError(f"se_multiplier must be > 0, got {self.se_multiplier}")
        if self.max_regression_pct is not None and self.max_regression_pct < 0:
            raise ValueError(f"max_regression_pct must be >= 0, got {self.max_regression_pct}")
        if self.tradeoff_net_pct < 0:
            raise ValueError(f"tradeoff_net_pct must be >= 0, got {self.tradeoff_net_pct}")
        if self.max_tradeoff_regress_pct < 0:
            raise ValueError(
                f"max_tradeoff_regress_pct must be >= 0, got {self.max_tradeoff_regress_pct}"
            )


@dataclass(frozen=True)
class ComparisonVerdict:
    """Detailed statistical verdict for a single operating point."""

    verdict: str
    point_id: str
    regime: str
    rel_delta_pct: float | None
    threshold_pct: float | None
    control_mean: float | None
    candidate_mean: float | None
    combined_se: float | None = None
    rel_se_pct: float | None = None
    n_control: int = 0
    n_candidate: int = 0
    path_triggered: bool = True
    topology: str = ""
    concurrency: int | None = None
    x_value: float | None = None
    y_value: float | None = None
    extra_metrics: dict[str, float] = field(default_factory=dict)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize this verdict to a plain mapping."""
        return {
            "verdict": self.verdict,
            "point_id": self.point_id,
            "regime": self.regime,
            "rel_delta_pct": self.rel_delta_pct,
            "threshold_pct": self.threshold_pct,
            "control_mean": self.control_mean,
            "candidate_mean": self.candidate_mean,
            "combined_se": self.combined_se,
            "rel_se_pct": self.rel_se_pct,
            "n_control": self.n_control,
            "n_candidate": self.n_candidate,
            "path_triggered": self.path_triggered,
            "topology": self.topology,
            "concurrency": self.concurrency,
            "x_value": self.x_value,
            "y_value": self.y_value,
            "extra_metrics": dict(self.extra_metrics),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class MultiPointOutcome:
    """Aggregate decision across multiple operating points (with inert/split handling)."""

    outcome: MultiPointVerdictKind
    winning_points: tuple[str, ...] = ()
    losing_points: tuple[str, ...] = ()
    neutral_points: tuple[str, ...] = ()
    inert_points: tuple[str, ...] = ()
    unstable_points: tuple[str, ...] = ()
    constraint_violations: tuple[str, ...] = ()
    split_dimensions: tuple[str, ...] = ()
    split_recommendation: str = ""
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize this multi-point outcome to a plain mapping."""
        return {
            "outcome": self.outcome,
            "winning_points": list(self.winning_points),
            "losing_points": list(self.losing_points),
            "neutral_points": list(self.neutral_points),
            "inert_points": list(self.inert_points),
            "unstable_points": list(self.unstable_points),
            "constraint_violations": list(self.constraint_violations),
            "split_dimensions": list(self.split_dimensions),
            "split_recommendation": self.split_recommendation,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ParetoFrontierDiff:
    """Comparison between a baseline Pareto frontier and a candidate frontier."""

    frontier_points: tuple[BenchSample, ...]
    added_point_ids: tuple[str, ...]
    dominated_baseline_ids: tuple[str, ...]
    advances_frontier: bool
    strictly_dominating_cand_ids: tuple[str, ...] = ()
    newly_added_frontier_ids: tuple[str, ...] = ()
    regressed_base_ids: tuple[str, ...] = ()


def _signed_rel_delta_pct(control: float, candidate: float, *, higher_is_better: bool) -> float:
    if control == 0:
        raise ValueError("control metric value cannot be zero when computing relative delta")
    if higher_is_better:
        return ((candidate - control) / abs(control)) * 100.0
    return ((control - candidate) / abs(control)) * 100.0


def _sample_variance(values: Sequence[float], mean: float) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    return sum((v - mean) ** 2 for v in values) / (n - 1)


def _mean_extra_metrics(samples: Sequence[BenchSample]) -> dict[str, float]:
    buckets: dict[str, list[float]] = {}
    for sample in samples:
        for key, val in sample.extra_metrics.items():
            buckets.setdefault(key, []).append(float(val))
    return {key: sum(vals) / len(vals) for key, vals in buckets.items()}


def judge_single_arm_vs_cache(
    candidate: BenchSample,
    cached_baseline: BenchSample | None,
    policy: NoisePolicy | None = None,
    same_host_and_adapter: bool = True,
    *,
    pareto_2d: bool = False,
) -> ComparisonVerdict:
    """Evaluate a single-arm candidate run against a cached same-host baseline.

    Decision rules:
      - ``failed_requests > 0`` or ``fatal_errors > 0`` -> ``FAIL_UNSTABLE``.
      - Missing baseline or host/adapter mismatch -> ``NEED_PAIRED_AB``.
      - ``rel_delta >= max(gray_zone_pct, 2 * min_rel_pct)`` -> ``WIN_FAST``.
      - ``rel_delta <= -max(gray_zone_pct, 2 * min_rel_pct)`` -> ``LOSS_FAST``.
      - Gray zone -> ``NEED_PAIRED_AB`` to trigger same-host paired A/B.
    """
    pol = policy or NoisePolicy()
    cand_val = candidate.metric_value(pol.metric_field)

    if not candidate.is_stable:
        return ComparisonVerdict(
            verdict="FAIL_UNSTABLE",
            point_id=candidate.point_id,
            regime=candidate.regime,
            rel_delta_pct=None,
            threshold_pct=None,
            control_mean=(
                cached_baseline.metric_value(pol.metric_field)
                if cached_baseline is not None
                else None
            ),
            candidate_mean=cand_val,
            n_control=1 if cached_baseline is not None else 0,
            n_candidate=1,
            path_triggered=candidate.path_triggered,
            topology=candidate.topology,
            concurrency=candidate.concurrency,
            x_value=candidate.x_value,
            y_value=candidate.y_value,
            extra_metrics=dict(candidate.extra_metrics),
            reason=(
                f"Candidate is unstable: failed_requests={candidate.failed_requests}, "
                f"fatal_errors={candidate.fatal_errors}."
            ),
        )

    if cached_baseline is None or not same_host_and_adapter:
        why = (
            "No cached baseline available for single-arm comparison."
            if cached_baseline is None
            else "Cached baseline does not match host/adapter_sha1; paired A/B required."
        )
        return ComparisonVerdict(
            verdict="NEED_PAIRED_AB",
            point_id=candidate.point_id,
            regime=candidate.regime,
            rel_delta_pct=None,
            threshold_pct=max(pol.gray_zone_pct, 2.0 * pol.min_rel_pct),
            control_mean=(
                cached_baseline.metric_value(pol.metric_field)
                if cached_baseline is not None
                else None
            ),
            candidate_mean=cand_val,
            n_control=1 if cached_baseline is not None else 0,
            n_candidate=1,
            path_triggered=candidate.path_triggered,
            topology=candidate.topology,
            concurrency=candidate.concurrency,
            x_value=candidate.x_value,
            y_value=candidate.y_value,
            extra_metrics=dict(candidate.extra_metrics),
            reason=why,
        )

    if not cached_baseline.is_stable:
        return ComparisonVerdict(
            verdict="NEED_PAIRED_AB",
            point_id=candidate.point_id,
            regime=candidate.regime,
            rel_delta_pct=None,
            threshold_pct=max(pol.gray_zone_pct, 2.0 * pol.min_rel_pct),
            control_mean=cached_baseline.metric_value(pol.metric_field),
            candidate_mean=cand_val,
            n_control=1,
            n_candidate=1,
            path_triggered=candidate.path_triggered,
            topology=candidate.topology,
            concurrency=candidate.concurrency,
            x_value=candidate.x_value,
            y_value=candidate.y_value,
            extra_metrics=dict(candidate.extra_metrics),
            reason="Cached baseline itself has errors; cannot trust single-arm comparison.",
        )

    base_val = cached_baseline.metric_value(pol.metric_field)
    if base_val == 0:
        return ComparisonVerdict(
            verdict="NEED_PAIRED_AB",
            point_id=candidate.point_id,
            regime=candidate.regime,
            rel_delta_pct=None,
            threshold_pct=max(pol.gray_zone_pct, 2.0 * pol.min_rel_pct),
            control_mean=base_val,
            candidate_mean=cand_val,
            n_control=1,
            n_candidate=1,
            path_triggered=candidate.path_triggered,
            topology=candidate.topology,
            concurrency=candidate.concurrency,
            x_value=candidate.x_value,
            y_value=candidate.y_value,
            extra_metrics=dict(candidate.extra_metrics),
            reason="Cached baseline value is zero; paired A/B required.",
        )

    rel_delta = _signed_rel_delta_pct(base_val, cand_val, higher_is_better=pol.higher_is_better)
    fast_threshold = max(pol.gray_zone_pct, 2.0 * pol.min_rel_pct)

    verdict: SingleArmVerdictKind
    if pareto_2d and cached_baseline.x_value > 0 and cached_baseline.y_value > 0:
        x_delta = _signed_rel_delta_pct(
            cached_baseline.x_value, candidate.x_value, higher_is_better=True
        )
        y_delta = _signed_rel_delta_pct(
            cached_baseline.y_value, candidate.y_value, higher_is_better=True
        )
        no_regress = -pol.min_rel_pct
        if (y_delta >= fast_threshold and x_delta >= no_regress) or (
            x_delta >= fast_threshold and y_delta >= no_regress
        ):
            verdict = "WIN_FAST"
            rel_delta = max(x_delta, y_delta)
            reason = (
                f"Single-arm 2D Pareto win (x={x_delta:+.2f}%, y={y_delta:+.2f}%) >= "
                f"fast threshold +{fast_threshold:.2f}% with no regression "
                f"(floor {no_regress:+.2f}%; skipping redundant baseline rerun)."
            )
        elif (y_delta <= -fast_threshold and x_delta <= pol.min_rel_pct) or (
            x_delta <= -fast_threshold and y_delta <= pol.min_rel_pct
        ):
            verdict = "LOSS_FAST"
            rel_delta = min(x_delta, y_delta)
            reason = (
                f"Single-arm 2D Pareto loss (x={x_delta:+.2f}%, y={y_delta:+.2f}%) <= "
                f"-fast threshold -{fast_threshold:.2f}% (clear regression)."
            )
        else:
            verdict = "NEED_PAIRED_AB"
            rel_delta = max(x_delta, y_delta) if abs(x_delta) >= abs(y_delta) else y_delta
            reason = (
                f"Single-arm 2D delta (x={x_delta:+.2f}%, y={y_delta:+.2f}%) falls inside "
                f"gray/tradeoff band (+/-{fast_threshold:.2f}%); escalating to same-host paired A/B."
            )
    elif rel_delta >= fast_threshold:
        verdict = "WIN_FAST"
        reason = (
            f"Single-arm delta {rel_delta:+.2f}% >= fast threshold +{fast_threshold:.2f}% "
            "(skipping redundant baseline rerun)."
        )
    elif rel_delta <= -fast_threshold:
        verdict = "LOSS_FAST"
        reason = (
            f"Single-arm delta {rel_delta:+.2f}% <= -fast threshold -{fast_threshold:.2f}% "
            "(clear regression)."
        )
    else:
        verdict = "NEED_PAIRED_AB"
        reason = (
            f"Single-arm delta {rel_delta:+.2f}% falls inside gray/uncertain band "
            f"(+/-{fast_threshold:.2f}%); escalating to same-host paired A/B."
        )

    return ComparisonVerdict(
        verdict=verdict,
        point_id=candidate.point_id,
        regime=candidate.regime,
        rel_delta_pct=rel_delta,
        threshold_pct=fast_threshold,
        control_mean=base_val,
        candidate_mean=cand_val,
        n_control=1,
        n_candidate=1,
        path_triggered=candidate.path_triggered,
        topology=candidate.topology,
        concurrency=candidate.concurrency,
        x_value=candidate.x_value,
        y_value=candidate.y_value,
        extra_metrics=dict(candidate.extra_metrics),
        reason=reason,
    )


def judge_paired_ab_3se(
    control_samples: Sequence[BenchSample],
    candidate_samples: Sequence[BenchSample],
    policy: NoisePolicy | None = None,
    *,
    pareto_2d: bool = False,
) -> ComparisonVerdict:
    """Compare same-host control vs candidate sample sets with a 3-SE noise gate."""
    if not control_samples or not candidate_samples:
        raise ValueError("control_samples and candidate_samples must both be non-empty")

    pol = policy or NoisePolicy()
    ref = candidate_samples[0]
    n_c = len(control_samples)
    n_t = len(candidate_samples)

    c_vals = [s.metric_value(pol.metric_field) for s in control_samples]
    t_vals = [s.metric_value(pol.metric_field) for s in candidate_samples]
    mean_c = sum(c_vals) / n_c
    mean_t = sum(t_vals) / n_t
    mean_cx = sum(s.x_value for s in control_samples) / n_c
    mean_cy = sum(s.y_value for s in control_samples) / n_c
    mean_x = sum(s.x_value for s in candidate_samples) / n_t
    mean_y = sum(s.y_value for s in candidate_samples) / n_t
    merged_extra = _mean_extra_metrics(candidate_samples)
    path_triggered = any(s.path_triggered for s in candidate_samples)

    cand_failed = sum(s.failed_requests for s in candidate_samples)
    cand_fatal = sum(s.fatal_errors for s in candidate_samples)
    ctrl_failed = sum(s.failed_requests for s in control_samples)
    ctrl_fatal = sum(s.fatal_errors for s in control_samples)
    if cand_failed > 0 or cand_fatal > 0 or ctrl_failed > 0 or ctrl_fatal > 0:
        return ComparisonVerdict(
            verdict="FAIL_UNSTABLE",
            point_id=ref.point_id,
            regime=ref.regime,
            rel_delta_pct=None,
            threshold_pct=None,
            control_mean=mean_c,
            candidate_mean=mean_t,
            n_control=n_c,
            n_candidate=n_t,
            path_triggered=path_triggered,
            topology=ref.topology,
            concurrency=ref.concurrency,
            x_value=mean_x,
            y_value=mean_y,
            extra_metrics=merged_extra,
            reason=(
                f"Unstable paired A/B run: candidate(failed={cand_failed}, fatal={cand_fatal}), "
                f"control(failed={ctrl_failed}, fatal={ctrl_fatal})."
            ),
        )

    if mean_c == 0:
        raise ValueError("control mean cannot be zero in paired A/B comparison")

    def _axis_stats(
        ctrl_axis: Sequence[float],
        cand_axis: Sequence[float],
        mc: float,
        mt: float,
        *,
        higher_is_better: bool,
    ) -> tuple[float, float, float, float, float]:
        vc = _sample_variance(ctrl_axis, mc)
        vt = _sample_variance(cand_axis, mt)
        se = math.sqrt(vc / len(ctrl_axis) + vt / len(cand_axis))
        rse = (se / abs(mc)) * 100.0
        delta = _signed_rel_delta_pct(mc, mt, higher_is_better=higher_is_better)
        thr = max(pol.se_multiplier * rse, pol.min_rel_pct)
        loss_thr = thr
        if pol.max_regression_pct is not None:
            loss_thr = min(thr, max(pol.se_multiplier * rse, pol.max_regression_pct))
        return se, rse, delta, thr, loss_thr

    verdict: PairedVerdictKind
    if pareto_2d and mean_cx > 0 and mean_cy > 0:
        cx_vals = [s.x_value for s in control_samples]
        tx_vals = [s.x_value for s in candidate_samples]
        cy_vals = [s.y_value for s in control_samples]
        ty_vals = [s.y_value for s in candidate_samples]
        se_x, rse_x, x_delta, thr_x, loss_thr_x = _axis_stats(
            cx_vals, tx_vals, mean_cx, mean_x, higher_is_better=True
        )
        se_y, rse_y, y_delta, thr_y, loss_thr_y = _axis_stats(
            cy_vals, ty_vals, mean_cy, mean_y, higher_is_better=True
        )
        y_wins = y_delta >= thr_y and x_delta >= -loss_thr_x
        x_wins = x_delta >= thr_x and y_delta >= -loss_thr_y
        y_loses = y_delta <= -loss_thr_y and x_delta < thr_x
        x_loses = x_delta <= -loss_thr_x and y_delta < thr_y
        max_axis_thr = max(thr_x, thr_y)
        net_delta = x_delta + y_delta
        net_thr = max(pol.tradeoff_net_pct, thr_x, thr_y)
        tradeoff_wins = (
            net_delta >= net_thr
            and max(x_delta, y_delta) >= max_axis_thr
            and min(x_delta, y_delta) >= -pol.max_tradeoff_regress_pct
        )

        use_x_primary = False
        if y_wins or x_wins:
            verdict = "WIN"
            use_x_primary = x_wins and (not y_wins or (x_delta / thr_x) > (y_delta / thr_y))
            reason = (
                f"Paired A/B 2D Pareto gain (x={x_delta:+.2f}% [thr=+/-{thr_x:.2f}%, se={rse_x:.2f}%], "
                f"y={y_delta:+.2f}% [thr=+/-{thr_y:.2f}%, se={rse_y:.2f}%])."
            )
        elif tradeoff_wins:
            verdict = "WIN"
            use_x_primary = x_delta >= y_delta
            reason = (
                f"Paired A/B 2D Pareto tradeoff gain "
                f"(x={x_delta:+.2f}% [thr=+/-{thr_x:.2f}%, se={rse_x:.2f}%], "
                f"y={y_delta:+.2f}% [thr=+/-{thr_y:.2f}%, se={rse_y:.2f}%], "
                f"x+y={net_delta:+.2f}% [net_thr=+{net_thr:.2f}%, "
                f"regress_floor=-{pol.max_tradeoff_regress_pct:.2f}%])."
            )
        elif y_loses or x_loses:
            verdict = "LOSS"
            use_x_primary = x_loses and (
                not y_loses or (abs(x_delta) / loss_thr_x) > (abs(y_delta) / loss_thr_y)
            )
            reason = (
                f"Paired A/B 2D Pareto regression (x={x_delta:+.2f}% [thr=+/-{loss_thr_x:.2f}%, se={rse_x:.2f}%], "
                f"y={y_delta:+.2f}% [thr=+/-{loss_thr_y:.2f}%, se={rse_y:.2f}%])."
            )
        else:
            verdict = "NEUTRAL"
            use_x_primary = (abs(x_delta) / thr_x) > (abs(y_delta) / thr_y)
            reason = (
                f"Paired A/B 2D Pareto neutral/tradeoff (x={x_delta:+.2f}% [thr=+/-{thr_x:.2f}%, se={rse_x:.2f}%], "
                f"y={y_delta:+.2f}% [thr=+/-{thr_y:.2f}%, se={rse_y:.2f}%])."
            )

        if use_x_primary:
            mean_c, mean_t = mean_cx, mean_x
            combined_se, rel_se_pct, rel_delta, threshold_pct = se_x, rse_x, x_delta, thr_x
        else:
            mean_c, mean_t = mean_cy, mean_y
            combined_se, rel_se_pct, rel_delta, threshold_pct = se_y, rse_y, y_delta, thr_y
    else:
        combined_se, rel_se_pct, rel_delta, threshold_pct, loss_threshold = _axis_stats(
            c_vals, t_vals, mean_c, mean_t, higher_is_better=pol.higher_is_better
        )
        if rel_delta >= threshold_pct:
            verdict = "WIN"
            reason = (
                f"Paired A/B gain {rel_delta:+.2f}% >= {pol.se_multiplier:.1f}-SE threshold "
                f"+{threshold_pct:.2f}% (rel_se={rel_se_pct:.2f}%)."
            )
        elif rel_delta <= -loss_threshold:
            verdict = "LOSS"
            reason = (
                f"Paired A/B regression {rel_delta:+.2f}% <= -{loss_threshold:.2f}% "
                f"(rel_se={rel_se_pct:.2f}%)."
            )
        else:
            verdict = "NEUTRAL"
            reason = (
                f"Paired A/B delta {rel_delta:+.2f}% is within noise band "
                f"(+/-{threshold_pct:.2f}%, rel_se={rel_se_pct:.2f}%)."
            )

    return ComparisonVerdict(
        verdict=verdict,
        point_id=ref.point_id,
        regime=ref.regime,
        rel_delta_pct=rel_delta,
        threshold_pct=threshold_pct,
        control_mean=mean_c,
        candidate_mean=mean_t,
        combined_se=combined_se,
        rel_se_pct=rel_se_pct,
        n_control=n_c,
        n_candidate=n_t,
        path_triggered=path_triggered,
        topology=ref.topology,
        concurrency=ref.concurrency,
        x_value=mean_x,
        y_value=mean_y,
        extra_metrics=merged_extra,
        reason=reason,
    )


def _evaluate_constraints(
    point_verdicts: Sequence[ComparisonVerdict],
    constraints: Mapping[str, float] | None,
) -> list[str]:
    if not constraints:
        return []
    violations: list[str] = []
    for v in point_verdicts:
        for key, raw_limit in sorted(constraints.items()):
            limit = float(raw_limit)
            if key == "ttft_p99_max_ms":
                val = v.extra_metrics.get("ttft_p99_ms")
                if val is not None and val > limit:
                    violations.append(f"{v.point_id}: ttft_p99_ms={val:.2f} > limit {limit:.2f}")
            elif key == "dwpd_max":
                val = v.extra_metrics.get("dwpd")
                if val is not None and val > limit:
                    violations.append(f"{v.point_id}: dwpd={val:.4f} > limit {limit:.4f}")
            elif key in ("x_min", "interactivity_min"):
                if v.x_value is not None and v.x_value < limit:
                    violations.append(f"{v.point_id}: x_value={v.x_value:.2f} < limit {limit:.2f}")
            elif key in ("y_min", "throughput_min"):
                if v.y_value is not None and v.y_value < limit:
                    violations.append(f"{v.point_id}: y_value={v.y_value:.2f} < limit {limit:.2f}")
            elif key == "max_regression_pct":
                if v.path_triggered and v.rel_delta_pct is not None and v.rel_delta_pct < -limit:
                    violations.append(
                        f"{v.point_id}: rel_delta_pct={v.rel_delta_pct:+.2f}% < -{limit:.2f}%"
                    )
            elif key.endswith("_max"):
                metric_name = key[:-4]
                val = v.extra_metrics.get(metric_name)
                if val is not None and val > limit:
                    violations.append(f"{v.point_id}: {metric_name}={val:.4f} > limit {limit:.4f}")
            elif key.endswith("_min"):
                metric_name = key[:-4]
                val = v.extra_metrics.get(metric_name)
                if val is not None and val < limit:
                    violations.append(f"{v.point_id}: {metric_name}={val:.4f} < limit {limit:.4f}")
    return violations


def _detect_split_dimensions(
    wins: Sequence[ComparisonVerdict],
    losses: Sequence[ComparisonVerdict],
) -> tuple[tuple[str, ...], str]:
    dims: list[str] = []
    details: list[str] = []

    win_regimes = {w.regime for w in wins if w.regime}
    loss_regimes = {lo.regime for lo in losses if lo.regime}
    if win_regimes and loss_regimes and win_regimes.isdisjoint(loss_regimes):
        dims.append("regime")
        details.append(f"regime(win={sorted(win_regimes)} vs loss={sorted(loss_regimes)})")

    win_topos = {w.topology for w in wins if w.topology}
    loss_topos = {lo.topology for lo in losses if lo.topology}
    if win_topos and loss_topos and win_topos.isdisjoint(loss_topos):
        dims.append("topology")
        details.append(f"topology(win={sorted(win_topos)} vs loss={sorted(loss_topos)})")

    win_conc = [w.concurrency for w in wins if w.concurrency is not None]
    loss_conc = [lo.concurrency for lo in losses if lo.concurrency is not None]
    if win_conc and loss_conc:
        if max(win_conc) < min(loss_conc):
            dims.append("concurrency")
            details.append(f"concurrency(win<={max(win_conc)} vs loss>={min(loss_conc)})")
        elif min(win_conc) > max(loss_conc):
            dims.append("concurrency")
            details.append(f"concurrency(win>={min(win_conc)} vs loss<={max(loss_conc)})")
        elif set(win_conc).isdisjoint(set(loss_conc)):
            dims.append("concurrency")
            details.append(
                f"concurrency(win={sorted(set(win_conc))} vs loss={sorted(set(loss_conc))})"
            )

    recommendation = "Split optimization dispatch along " + "; ".join(details) if details else ""
    return tuple(dims), recommendation


def classify_multi_point_outcome(
    point_verdicts: Sequence[ComparisonVerdict],
    constraints: Mapping[str, float] | None = None,
) -> MultiPointOutcome:
    """Classify multi-point benchmark verdicts with inert exemption and split detection."""
    unstable = [v for v in point_verdicts if v.verdict == "FAIL_UNSTABLE"]
    if unstable:
        return MultiPointOutcome(
            outcome="FAIL_UNSTABLE",
            unstable_points=tuple(v.point_id for v in unstable),
            reason=f"Unstable operating point(s): {[v.point_id for v in unstable]}.",
        )

    constraint_violations = _evaluate_constraints(point_verdicts, constraints)
    if constraint_violations:
        return MultiPointOutcome(
            outcome="FAIL_CONSTRAINT",
            constraint_violations=tuple(constraint_violations),
            reason="Hard SLA constraint(s) violated: " + "; ".join(constraint_violations),
        )

    inert: list[ComparisonVerdict] = []
    wins: list[ComparisonVerdict] = []
    losses: list[ComparisonVerdict] = []
    neutrals: list[ComparisonVerdict] = []

    for v in point_verdicts:
        if not v.path_triggered:
            inert.append(v)
            continue
        if v.verdict in ("WIN", "WIN_FAST"):
            wins.append(v)
        elif v.verdict in ("LOSS", "LOSS_FAST"):
            losses.append(v)
        else:
            neutrals.append(v)

    win_ids = tuple(v.point_id for v in wins)
    loss_ids = tuple(v.point_id for v in losses)
    neutral_ids = tuple(v.point_id for v in neutrals)
    inert_ids = tuple(v.point_id for v in inert)

    if wins and losses:
        split_dims, split_rec = _detect_split_dimensions(wins, losses)
        if split_dims:
            return MultiPointOutcome(
                outcome="SPLIT_NEEDED",
                winning_points=win_ids,
                losing_points=loss_ids,
                neutral_points=neutral_ids,
                inert_points=inert_ids,
                split_dimensions=split_dims,
                split_recommendation=split_rec,
                reason=f"Significant wins and losses cleanly separate by {list(split_dims)}; {split_rec}.",
            )
        return MultiPointOutcome(
            outcome="REJECT",
            winning_points=win_ids,
            losing_points=loss_ids,
            neutral_points=neutral_ids,
            inert_points=inert_ids,
            reason=(
                f"Mixed wins {list(win_ids)} and losses {list(loss_ids)} with no clean "
                "regime/topology/concurrency split."
            ),
        )

    if losses:
        return MultiPointOutcome(
            outcome="REJECT",
            winning_points=win_ids,
            losing_points=loss_ids,
            neutral_points=neutral_ids,
            inert_points=inert_ids,
            reason=f"Significant regression on triggered point(s): {list(loss_ids)}.",
        )

    if wins:
        inert_note = f" ({len(inert_ids)} inert point(s) exempted)" if inert_ids else ""
        return MultiPointOutcome(
            outcome="KEEP",
            winning_points=win_ids,
            losing_points=loss_ids,
            neutral_points=neutral_ids,
            inert_points=inert_ids,
            reason=f"Significant gain on {list(win_ids)} with no triggered regressions{inert_note}.",
        )

    return MultiPointOutcome(
        outcome="NEUTRAL",
        winning_points=win_ids,
        losing_points=loss_ids,
        neutral_points=neutral_ids,
        inert_points=inert_ids,
        reason="No statistically significant gain or regression across triggered points.",
    )


classify_pareto_point = classify_multi_point_outcome


def pareto_dominates(a: BenchSample, b: BenchSample, *, eps: float = 0.0) -> bool:
    """Return True if stable sample ``a`` Pareto-dominates ``b`` (higher x and y)."""
    if not a.is_stable:
        return False
    if not b.is_stable:
        return True
    ge_both = (a.x_value >= b.x_value - eps) and (a.y_value >= b.y_value - eps)
    gt_one = (a.x_value > b.x_value + eps) or (a.y_value > b.y_value + eps)
    return ge_both and gt_one


def compute_pareto_frontier(
    points: Sequence[BenchSample],
    *,
    eps: float = 0.0,
) -> list[BenchSample]:
    """Compute the non-dominated Pareto frontier sorted by ascending ``x_value``."""
    stable = [p for p in points if p.is_stable]
    frontier: list[BenchSample] = []
    for idx, cand in enumerate(stable):
        dominated = False
        for other_idx, other in enumerate(stable):
            if idx == other_idx:
                continue
            if pareto_dominates(other, cand, eps=eps):
                dominated = True
                break
        if not dominated:
            frontier.append(cand)
    frontier.sort(key=lambda p: (p.x_value, -p.y_value, p.point_id))
    return frontier


def _pareto_weakly_dominates(a: BenchSample, b: BenchSample, *, eps: float = 0.0) -> bool:
    """Return True if stable ``a`` matches or beats ``b`` on both axes within ``eps``."""
    if not a.is_stable:
        return False
    if not b.is_stable:
        return True
    return (a.x_value >= b.x_value - eps) and (a.y_value >= b.y_value - eps)


def compare_pareto_frontiers(
    baseline_points: Sequence[BenchSample],
    candidate_points: Sequence[BenchSample],
    *,
    eps: float = 0.0,
) -> ParetoFrontierDiff:
    """Compare baseline and candidate operating points on the combined Pareto frontier.

    Baseline and candidate samples are tagged internally by origin ``("base"|"cand", index)``
    so shared ``point_id`` values never collide or cancel out during dominance comparison.
    """
    base_frontier = compute_pareto_frontier(baseline_points, eps=eps)
    stable_cands = [p for p in candidate_points if p.is_stable]

    tagged_base: list[tuple[Literal["base"], int, BenchSample]] = [
        ("base", idx, sample) for idx, sample in enumerate(base_frontier)
    ]
    tagged_cand: list[tuple[Literal["cand"], int, BenchSample]] = [
        ("cand", idx, sample) for idx, sample in enumerate(stable_cands)
    ]

    surviving_cands = [
        item
        for item in tagged_cand
        if not any(_pareto_weakly_dominates(b, item[2], eps=eps) for _, _, b in tagged_base)
        and not any(
            other_idx != item[1] and pareto_dominates(other_c, item[2], eps=eps)
            for _, other_idx, other_c in tagged_cand
        )
    ]

    dominated_base = [
        item
        for item in tagged_base
        if any(pareto_dominates(c, item[2], eps=eps) for _, _, c in surviving_cands)
    ]
    surviving_base = [
        item
        for item in tagged_base
        if not any(pareto_dominates(c, item[2], eps=eps) for _, _, c in surviving_cands)
    ]

    strictly_dominating_cands = [
        c
        for _, _, c in surviving_cands
        if any(pareto_dominates(c, b, eps=eps) for _, _, b in tagged_base)
    ]
    regressed_base = [
        b
        for _, _, b in surviving_base
        if not any(_pareto_weakly_dominates(c, b, eps=eps) for _, _, c in tagged_cand)
    ]

    combined = [sample for _, _, sample in (*surviving_base, *surviving_cands)]
    combined.sort(key=lambda p: (p.x_value, -p.y_value, p.point_id))

    newly_added = tuple(sorted({c.point_id for _, _, c in surviving_cands}))
    strictly_dominating = tuple(sorted({c.point_id for c in strictly_dominating_cands}))
    dominated_base_ids = tuple(sorted({b.point_id for _, _, b in dominated_base}))
    regressed_base_ids = tuple(sorted({b.point_id for b in regressed_base}))
    return ParetoFrontierDiff(
        frontier_points=tuple(combined),
        added_point_ids=newly_added,
        dominated_baseline_ids=dominated_base_ids,
        advances_frontier=bool(surviving_cands),
        strictly_dominating_cand_ids=strictly_dominating,
        newly_added_frontier_ids=newly_added,
        regressed_base_ids=regressed_base_ids,
    )


__all__ = [
    "BenchSample",
    "ComparisonVerdict",
    "MetricField",
    "MultiPointOutcome",
    "MultiPointVerdictKind",
    "NoisePolicy",
    "PairedVerdictKind",
    "ParetoFrontierDiff",
    "SingleArmVerdictKind",
    "classify_multi_point_outcome",
    "classify_pareto_point",
    "compare_pareto_frontiers",
    "compute_pareto_frontier",
    "judge_paired_ab_3se",
    "judge_single_arm_vs_cache",
    "pareto_dominates",
]
