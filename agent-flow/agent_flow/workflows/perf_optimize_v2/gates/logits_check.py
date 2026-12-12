# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""L1 fast accuracy gate: first-token / step top-k log-probability KL divergence.

Zero ``torch`` dependency (pure Python stdlib ``math`` + ``json`` + ``urllib.request``).
Inspired by the original ``trtllm_modeling_v2/tune/logits_check.py`` first-token
distribution check, extended with log-sum-exp union-support KL (preventing false
negatives on disjoint top-k sets), symmetric KL, p99 tail KL, NaN/Inf detection,
and a lightweight OpenAI ``/v1/completions`` HTTP collector that runs directly
against a live ``trtllm-serve`` instance in seconds.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_SHORT_PROMPTS: tuple[str, ...] = (
    "The capital of France is",
    "The chemical symbol for gold is",
    "def fibonacci(n):",
    "Q: What is 17 times 23?\nA:",
    "Water boils at a temperature of",
    "The largest planet in our solar system is",
    "In 1969, the first humans to walk on the Moon were",
    "The derivative of x squared is",
)

DEFAULT_MEDIUM_PROMPTS: tuple[str, ...] = (
    (
        "Natalia sold 48 clips in April and half as many in May. "
        "How many clips did she sell in April and May altogether? Let's solve step by step:\n"
    ),
    (
        "You are an expert systems engineer debugging a GPU inference engine. "
        "Given an observed inter-token latency increase after enabling a new fused kernel, "
        "the first diagnostic metric to compare between baseline and candidate is"
    ),
    (
        "import numpy as np\n\n"
        "def softmax(logits: np.ndarray) -> np.ndarray:\n"
        "    shifted = logits - np.max(logits, axis=-1, keepdims=True)\n"
        "    exps = np.exp(shifted)\n"
        "    return "
    ),
    (
        "Summarize the key trade-off between throughput per GPU and interactivity per user "
        "when sweeping batch concurrency on a serving cluster:\n"
    ),
)

_LONG_CONTEXT_PARAGRAPH = (
    "In large-scale transformer inference, prefill compute saturates tensor cores while "
    "autoregressive decode is typically memory-bandwidth bound at low batch sizes and "
    "transitions toward compute or communication limits at high concurrency. Prefix KV caching "
    "eliminates redundant attention computation across shared system prompts, whereas "
    "disaggregated serving separates context and generation phases onto independent GPU pools. "
)

DEFAULT_LONG_PROMPTS: tuple[str, ...] = (
    (
        _LONG_CONTEXT_PARAGRAPH * 8
        + "Based on the passage above, prefix KV caching eliminates redundant computation across"
    ),
    (
        _LONG_CONTEXT_PARAGRAPH
        * 8
        + "Based on the passage above, disaggregated serving separates context and generation "
        "phases onto"
    ),
)

DEFAULT_PROMPTS: tuple[str, ...] = (
    *DEFAULT_SHORT_PROMPTS,
    *DEFAULT_MEDIUM_PROMPTS,
    *DEFAULT_LONG_PROMPTS,
)

DEFAULT_PROMPT_SUITES: dict[str, tuple[str, ...]] = {
    "short": DEFAULT_SHORT_PROMPTS,
    "medium": DEFAULT_MEDIUM_PROMPTS,
    "long": DEFAULT_LONG_PROMPTS,
    "all": DEFAULT_PROMPTS,
}


def _json_safe_float(value: float) -> float | None:
    if not math.isfinite(value):
        return None
    return round(float(value), 6)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


@dataclass(frozen=True)
class LogitsSample:
    """Captured tokens and per-step top-k logprobs for one prompt.

    Compatible with OpenAI ``/v1/completions`` ``choices[0].logprobs``
    (``tokens`` + ``top_logprobs``) and ``/v1/chat/completions`` logprobs.
    """

    prompt_id: str
    tokens: tuple[str, ...]
    top_logprobs: tuple[dict[str, float], ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this sample to a JSON-compatible dictionary."""
        return {
            "prompt_id": self.prompt_id,
            "tokens": list(self.tokens),
            "top_logprobs": [
                {str(tok): float(lp) for tok, lp in step.items()} for step in self.top_logprobs
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LogitsSample:
        """Deserialize a :class:`LogitsSample` from a mapping."""
        raw_tokens = data.get("tokens") or ()
        raw_steps = data.get("top_logprobs") or ()
        steps: list[dict[str, float]] = []
        for step in raw_steps:
            if isinstance(step, Mapping):
                steps.append({str(k): float(v) for k, v in step.items()})
            else:
                steps.append({})
        return cls(
            prompt_id=str(data["prompt_id"]),
            tokens=tuple(str(t) for t in raw_tokens),
            top_logprobs=tuple(steps),
        )

    @classmethod
    def from_openai_completion(
        cls,
        prompt_id: str,
        payload: Mapping[str, Any],
    ) -> LogitsSample:
        """Parse an OpenAI ``/v1/completions`` or ``/v1/chat/completions`` JSON response."""
        choices = payload.get("choices")
        if not isinstance(choices, Sequence) or not choices:
            return cls(prompt_id=prompt_id, tokens=(), top_logprobs=())
        first = choices[0]
        if not isinstance(first, Mapping):
            return cls(prompt_id=prompt_id, tokens=(), top_logprobs=())
        logprobs = first.get("logprobs")
        if not isinstance(logprobs, Mapping):
            return cls(prompt_id=prompt_id, tokens=(), top_logprobs=())

        # Format 1: /v1/completions -> {"tokens": [...], "top_logprobs": [{tok: lp}, ...]}
        if "top_logprobs" in logprobs:
            raw_tokens = logprobs.get("tokens") or ()
            raw_steps = logprobs.get("top_logprobs") or ()
            steps: list[dict[str, float]] = []
            for step in raw_steps:
                if isinstance(step, Mapping):
                    parsed: dict[str, float] = {}
                    for tok, val in step.items():
                        if val is not None:
                            parsed[str(tok)] = float(val)
                    steps.append(parsed)
                else:
                    steps.append({})
            tokens = tuple(str(t) for t in raw_tokens)
            if not tokens and steps:
                tokens = tuple(
                    max(step, key=lambda t: (step[t], t)) if step else "" for step in steps
                )
            return cls(prompt_id=prompt_id, tokens=tokens, top_logprobs=tuple(steps))

        # Format 2: /v1/chat/completions -> {"content": [{"token": ..., "top_logprobs": [...]}]}
        content = logprobs.get("content")
        if isinstance(content, Sequence):
            tokens_list: list[str] = []
            steps_list: list[dict[str, float]] = []
            for item in content:
                if not isinstance(item, Mapping):
                    continue
                tok = str(item.get("token", ""))
                tokens_list.append(tok)
                step_map: dict[str, float] = {}
                for entry in item.get("top_logprobs") or ():
                    if isinstance(entry, Mapping) and "token" in entry and "logprob" in entry:
                        step_map[str(entry["token"])] = float(entry["logprob"])
                if not step_map and item.get("logprob") is not None:
                    step_map[tok] = float(item["logprob"])
                steps_list.append(step_map)
            return cls(
                prompt_id=prompt_id,
                tokens=tuple(tokens_list),
                top_logprobs=tuple(steps_list),
            )

        return cls(prompt_id=prompt_id, tokens=(), top_logprobs=())


@dataclass(frozen=True)
class StepLogitsMetrics:
    """Divergence metrics for a single decoding step's top-k logprob distributions."""

    forward_kl: float
    reverse_kl: float
    symmetric_kl: float
    max_abs_diff: float
    top1_match: bool
    exact_top1_match: bool
    control_top1: str
    candidate_top1: str
    valid: bool = True
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize step metrics to a JSON-safe mapping."""
        return {
            "forward_kl": _json_safe_float(self.forward_kl),
            "reverse_kl": _json_safe_float(self.reverse_kl),
            "symmetric_kl": _json_safe_float(self.symmetric_kl),
            "max_abs_diff": _json_safe_float(self.max_abs_diff),
            "top1_match": self.top1_match,
            "exact_top1_match": self.exact_top1_match,
            "control_top1": self.control_top1,
            "candidate_top1": self.candidate_top1,
            "valid": self.valid,
            "error": self.error,
        }


def _coerce_logprob_map(raw: Mapping[Any, Any], label: str) -> tuple[dict[str, float], str]:
    if not raw:
        return {}, f"{label} top_logprobs is empty"
    out: dict[str, float] = {}
    for k, v in raw.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return {}, f"{label} logprob for token {k!r} is not numeric ({v!r})"
        fval = float(v)
        if not math.isfinite(fval):
            return {}, f"{label} logprob for token {k!r} is non-finite ({fval!r})"
        out[str(k)] = fval
    return out, ""


def _log_softmax_over_support(
    values: Mapping[str, float],
    support: Sequence[str],
    floor: float,
) -> dict[str, float]:
    raw = {tok: values.get(tok, floor) for tok in support}
    max_lp = max(raw.values())
    sum_exp = sum(math.exp(lp - max_lp) for lp in raw.values())
    lse = max_lp + math.log(sum_exp)
    return {tok: lp - lse for tok, lp in raw.items()}


def compute_topk_kl_divergence(
    control_logprobs: Mapping[Any, float],
    candidate_logprobs: Mapping[Any, float],
    *,
    floor_logprob: float = -30.0,
    tie_margin: float = 0.0,
) -> StepLogitsMetrics:
    """Compute forward/reverse/symmetric KL, max abs diff, and argmax match on top-k logprobs.

    Distributions are normalized via log-sum-exp over the union of control and candidate tokens,
    assigning ``min(min_listed, floor_logprob)`` to tokens missing from either top-k list. This
    prevents false-negative KL=0 when top-k sets are disjoint.
    """
    if not math.isfinite(floor_logprob):
        raise ValueError(f"floor_logprob must be finite, got {floor_logprob!r}")
    if tie_margin < 0 or not math.isfinite(tie_margin):
        raise ValueError(f"tie_margin must be finite and >= 0, got {tie_margin!r}")

    ctrl, ctrl_err = _coerce_logprob_map(control_logprobs, "control")
    if ctrl_err:
        return StepLogitsMetrics(
            forward_kl=math.inf,
            reverse_kl=math.inf,
            symmetric_kl=math.inf,
            max_abs_diff=math.inf,
            top1_match=False,
            exact_top1_match=False,
            control_top1="",
            candidate_top1="",
            valid=False,
            error=ctrl_err,
        )

    cand, cand_err = _coerce_logprob_map(candidate_logprobs, "candidate")
    if cand_err:
        return StepLogitsMetrics(
            forward_kl=math.inf,
            reverse_kl=math.inf,
            symmetric_kl=math.inf,
            max_abs_diff=math.inf,
            top1_match=False,
            exact_top1_match=False,
            control_top1=max(ctrl, key=lambda t: (ctrl[t], t)),
            candidate_top1="",
            valid=False,
            error=cand_err,
        )

    support = sorted(set(ctrl) | set(cand))
    ctrl_floor = min(min(ctrl.values()), floor_logprob)
    cand_floor = min(min(cand.values()), floor_logprob)

    log_p = _log_softmax_over_support(ctrl, support, ctrl_floor)
    log_q = _log_softmax_over_support(cand, support, cand_floor)

    forward_kl = 0.0
    reverse_kl = 0.0
    max_abs_diff = 0.0
    for tok in support:
        p_prob = math.exp(log_p[tok])
        q_prob = math.exp(log_q[tok])
        if p_prob > 0.0:
            forward_kl += p_prob * (log_p[tok] - log_q[tok])
        if q_prob > 0.0:
            reverse_kl += q_prob * (log_q[tok] - log_p[tok])
        diff = abs(ctrl.get(tok, ctrl_floor) - cand.get(tok, cand_floor))
        if diff > max_abs_diff:
            max_abs_diff = diff

    # Clamp sub-ULP negative rounding noise around zero.
    forward_kl = max(0.0, forward_kl)
    reverse_kl = max(0.0, reverse_kl)
    symmetric_kl = 0.5 * (forward_kl + reverse_kl)

    control_top1 = max(ctrl, key=lambda t: (ctrl[t], t))
    candidate_top1 = max(cand, key=lambda t: (cand[t], t))
    exact_top1_match = control_top1 == candidate_top1
    near_tie = (
        tie_margin > 0.0
        and candidate_top1 in ctrl
        and (ctrl[control_top1] - ctrl[candidate_top1]) <= tie_margin
    )
    top1_match = exact_top1_match or near_tie

    return StepLogitsMetrics(
        forward_kl=forward_kl,
        reverse_kl=reverse_kl,
        symmetric_kl=symmetric_kl,
        max_abs_diff=max_abs_diff,
        top1_match=top1_match,
        exact_top1_match=exact_top1_match,
        control_top1=control_top1,
        candidate_top1=candidate_top1,
        valid=True,
        error="",
    )


@dataclass(frozen=True)
class PromptLogitsReport:
    """Per-prompt summary emitted by :func:`evaluate_logits_check`."""

    prompt_id: str
    num_steps: int
    mean_kl: float
    max_kl: float
    max_abs_diff: float
    top1_match_rate: float
    valid: bool
    error: str = ""
    steps: tuple[StepLogitsMetrics, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this per-prompt report to a JSON-safe mapping."""
        return {
            "prompt_id": self.prompt_id,
            "num_steps": self.num_steps,
            "mean_kl": _json_safe_float(self.mean_kl),
            "max_kl": _json_safe_float(self.max_kl),
            "max_abs_diff": _json_safe_float(self.max_abs_diff),
            "top1_match_rate": round(self.top1_match_rate, 6),
            "valid": self.valid,
            "error": self.error,
            "steps": [step.to_dict() for step in self.steps],
        }


@dataclass(frozen=True)
class LogitsCheckResult:
    """Aggregate verdict returned by :func:`evaluate_logits_check`."""

    passed: bool
    mean_kl: float
    p99_kl: float
    max_kl: float
    max_abs_diff: float
    top1_match_rate: float
    per_prompt: tuple[PromptLogitsReport, ...] = ()
    reason: str = ""
    num_prompts: int = 0
    num_steps: int = 0
    thresholds: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this check result to a JSON-safe mapping."""
        return {
            "passed": self.passed,
            "mean_kl": _json_safe_float(self.mean_kl),
            "p99_kl": _json_safe_float(self.p99_kl),
            "max_kl": _json_safe_float(self.max_kl),
            "max_abs_diff": _json_safe_float(self.max_abs_diff),
            "top1_match_rate": round(self.top1_match_rate, 6),
            "num_prompts": self.num_prompts,
            "num_steps": self.num_steps,
            "thresholds": dict(self.thresholds),
            "reason": self.reason,
            "per_prompt": [item.to_dict() for item in self.per_prompt],
        }


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return math.inf
    if any(not math.isfinite(v) for v in values):
        return math.inf
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _index_samples(
    samples: Sequence[LogitsSample] | Mapping[str, LogitsSample],
) -> dict[str, LogitsSample]:
    if isinstance(samples, Mapping):
        return {str(k): v for k, v in samples.items()}
    return {s.prompt_id: s for s in samples}


def evaluate_logits_check(
    control_samples: Sequence[LogitsSample] | Mapping[str, LogitsSample],
    candidate_samples: Sequence[LogitsSample] | Mapping[str, LogitsSample],
    *,
    max_mean_kl: float = 0.05,
    max_p99_kl: float = 0.20,
    min_top1_match_rate: float = 0.95,
    floor_logprob: float = -30.0,
    tie_margin: float = 0.0,
    use_symmetric_kl: bool = False,
) -> LogitsCheckResult:
    """Compare candidate top-k logprobs against control samples for L1 accuracy gating."""
    thresholds = {
        "max_mean_kl": float(max_mean_kl),
        "max_p99_kl": float(max_p99_kl),
        "min_top1_match_rate": float(min_top1_match_rate),
    }
    ctrl_map = _index_samples(control_samples)
    cand_map = _index_samples(candidate_samples)

    if not ctrl_map:
        return LogitsCheckResult(
            passed=False,
            mean_kl=math.inf,
            p99_kl=math.inf,
            max_kl=math.inf,
            max_abs_diff=math.inf,
            top1_match_rate=0.0,
            per_prompt=(),
            reason="no control samples provided",
            num_prompts=0,
            num_steps=0,
            thresholds=thresholds,
        )

    all_kls: list[float] = []
    all_abs_diffs: list[float] = []
    total_matches = 0
    total_steps = 0
    invalid_prompts: list[str] = []
    reports: list[PromptLogitsReport] = []

    for prompt_id, ctrl in ctrl_map.items():
        if not ctrl.top_logprobs:
            invalid_prompts.append(f"{prompt_id} (empty control)")
            reports.append(
                PromptLogitsReport(
                    prompt_id=prompt_id,
                    num_steps=0,
                    mean_kl=math.inf,
                    max_kl=math.inf,
                    max_abs_diff=math.inf,
                    top1_match_rate=0.0,
                    valid=False,
                    error="control sample has no logprobs steps",
                )
            )
            continue

        cand = cand_map.get(prompt_id)
        if cand is None or not cand.top_logprobs:
            missing_steps = len(ctrl.top_logprobs)
            total_steps += missing_steps
            all_kls.extend([math.inf] * missing_steps)
            all_abs_diffs.extend([math.inf] * missing_steps)
            invalid_prompts.append(f"{prompt_id} (missing candidate)")
            reports.append(
                PromptLogitsReport(
                    prompt_id=prompt_id,
                    num_steps=missing_steps,
                    mean_kl=math.inf,
                    max_kl=math.inf,
                    max_abs_diff=math.inf,
                    top1_match_rate=0.0,
                    valid=False,
                    error="candidate sample missing or has no logprobs steps",
                )
            )
            continue

        step_metrics: list[StepLogitsMetrics] = []
        prompt_kls: list[float] = []
        prompt_diffs: list[float] = []
        prompt_matches = 0
        prompt_valid = True
        prompt_errors: list[str] = []

        for idx, ctrl_step in enumerate(ctrl.top_logprobs):
            if idx >= len(cand.top_logprobs):
                metric = StepLogitsMetrics(
                    forward_kl=math.inf,
                    reverse_kl=math.inf,
                    symmetric_kl=math.inf,
                    max_abs_diff=math.inf,
                    top1_match=False,
                    exact_top1_match=False,
                    control_top1="",
                    candidate_top1="",
                    valid=False,
                    error=f"candidate missing step {idx}",
                )
            else:
                metric = compute_topk_kl_divergence(
                    ctrl_step,
                    cand.top_logprobs[idx],
                    floor_logprob=floor_logprob,
                    tie_margin=tie_margin,
                )
            step_metrics.append(metric)
            kl_val = metric.symmetric_kl if use_symmetric_kl else metric.forward_kl
            prompt_kls.append(kl_val)
            prompt_diffs.append(metric.max_abs_diff)
            if metric.top1_match:
                prompt_matches += 1
            if not metric.valid:
                prompt_valid = False
                prompt_errors.append(metric.error)

        n_steps = len(step_metrics)
        total_steps += n_steps
        total_matches += prompt_matches
        all_kls.extend(prompt_kls)
        all_abs_diffs.extend(prompt_diffs)

        if not prompt_valid:
            invalid_prompts.append(f"{prompt_id} ({'; '.join(prompt_errors)})")

        p_mean_kl = (
            sum(prompt_kls) / n_steps
            if n_steps and all(math.isfinite(v) for v in prompt_kls)
            else math.inf
        )
        p_max_kl = max(prompt_kls) if prompt_kls else math.inf
        p_max_diff = max(prompt_diffs) if prompt_diffs else math.inf
        reports.append(
            PromptLogitsReport(
                prompt_id=prompt_id,
                num_steps=n_steps,
                mean_kl=p_mean_kl,
                max_kl=p_max_kl,
                max_abs_diff=p_max_diff,
                top1_match_rate=prompt_matches / n_steps if n_steps else 0.0,
                valid=prompt_valid,
                error="; ".join(prompt_errors),
                steps=tuple(step_metrics),
            )
        )

    if total_steps == 0:
        return LogitsCheckResult(
            passed=False,
            mean_kl=math.inf,
            p99_kl=math.inf,
            max_kl=math.inf,
            max_abs_diff=math.inf,
            top1_match_rate=0.0,
            per_prompt=tuple(reports),
            reason="no comparable decoding steps found across control samples",
            num_prompts=len(ctrl_map),
            num_steps=0,
            thresholds=thresholds,
        )

    all_finite = all(math.isfinite(v) for v in all_kls)
    mean_kl = sum(all_kls) / total_steps if all_finite else math.inf
    p99_kl = _percentile(all_kls, 99.0)
    max_kl = max(all_kls)
    max_abs_diff = max(all_abs_diffs) if all_abs_diffs else math.inf
    top1_match_rate = total_matches / total_steps

    failures: list[str] = []
    if invalid_prompts:
        failures.append(f"invalid/missing logprobs in: {', '.join(invalid_prompts)}")
    if not math.isfinite(mean_kl) or mean_kl > max_mean_kl:
        failures.append(f"mean_kl={mean_kl:.6g} > max_mean_kl={max_mean_kl:g}")
    if not math.isfinite(p99_kl) or p99_kl > max_p99_kl:
        failures.append(f"p99_kl={p99_kl:.6g} > max_p99_kl={max_p99_kl:g}")
    if top1_match_rate < min_top1_match_rate:
        failures.append(
            f"top1_match_rate={top1_match_rate:.4f} < min_top1_match_rate={min_top1_match_rate:g}"
        )

    passed = not failures
    reason = (
        f"PASS: mean_kl={mean_kl:.6f} (<= {max_mean_kl:g}), "
        f"p99_kl={p99_kl:.6f} (<= {max_p99_kl:g}), "
        f"top1_match_rate={top1_match_rate:.2%} (>= {min_top1_match_rate:.2%}) "
        f"across {len(ctrl_map)} prompt(s) / {total_steps} step(s)"
        if passed
        else "FAIL: " + "; ".join(failures)
    )
    return LogitsCheckResult(
        passed=passed,
        mean_kl=mean_kl,
        p99_kl=p99_kl,
        max_kl=max_kl,
        max_abs_diff=max_abs_diff,
        top1_match_rate=top1_match_rate,
        per_prompt=tuple(reports),
        reason=reason,
        num_prompts=len(ctrl_map),
        num_steps=total_steps,
        thresholds=thresholds,
    )


def _normalize_prompt_pairs(
    prompts: Sequence[str] | Mapping[str, str],
) -> list[tuple[str, str]]:
    if isinstance(prompts, Mapping):
        return [(str(pid), str(text)) for pid, text in prompts.items()]
    return [(f"p{idx}", str(text)) for idx, text in enumerate(prompts)]


def collect_openai_logprobs(
    base_url: str,
    model: str,
    prompts: Sequence[str] | Mapping[str, str] = DEFAULT_PROMPTS,
    *,
    top_logprobs: int = 5,
    max_tokens: int = 1,
    temperature: float = 0.0,
    timeout_s: float = 60.0,
    api_key: str | None = None,
    endpoint: str = "/v1/completions",
) -> list[LogitsSample]:
    """Collect per-prompt top-k logprobs from a live OpenAI-compatible ``trtllm-serve`` server."""
    if top_logprobs < 1:
        raise ValueError(f"top_logprobs must be >= 1, got {top_logprobs}")
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")

    url = base_url.rstrip("/") + "/" + endpoint.lstrip("/")
    is_chat = endpoint.rstrip("/").endswith("/chat/completions")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    samples: list[LogitsSample] = []
    for prompt_id, prompt_text in _normalize_prompt_pairs(prompts):
        if is_chat:
            body: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": prompt_text}],
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
                "logprobs": True,
                "top_logprobs": int(top_logprobs),
            }
        else:
            body = {
                "model": model,
                "prompt": prompt_text,
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
                "logprobs": int(top_logprobs),
                "echo": False,
            }

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(
                f"OpenAI logprobs request failed for {prompt_id!r} at {url}: "
                f"HTTP {exc.code} {err_body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"OpenAI logprobs request failed for {prompt_id!r} at {url}: {exc.reason}"
            ) from exc

        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except ValueError as exc:
            raise RuntimeError(
                f"OpenAI logprobs response for {prompt_id!r} was not valid JSON: {exc}"
            ) from exc
        if not isinstance(payload, Mapping):
            raise RuntimeError(f"OpenAI logprobs response for {prompt_id!r} must be a JSON object")
        samples.append(LogitsSample.from_openai_completion(prompt_id, payload))
    return samples


def save_logits_samples(path: str | Path, samples: Sequence[LogitsSample]) -> Path:
    """Atomically write collected :class:`LogitsSample` records to a JSON file."""
    target = Path(path)
    _write_json_atomic(
        target,
        {
            "version": 1,
            "samples": [s.to_dict() for s in samples],
        },
    )
    return target


def load_logits_samples(path: str | Path) -> list[LogitsSample]:
    """Load :class:`LogitsSample` records previously written by :func:`save_logits_samples`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, Mapping) and isinstance(data.get("samples"), list):
        return [LogitsSample.from_dict(item) for item in data["samples"]]
    if isinstance(data, list):
        return [LogitsSample.from_dict(item) for item in data]
    raise ValueError(f"unsupported logits samples JSON structure in {path}")


def _load_prompts_arg(suite: str, prompts_file: Path | None) -> Sequence[str] | Mapping[str, str]:
    if prompts_file is not None:
        raw = json.loads(prompts_file.read_text(encoding="utf-8"))
        if isinstance(raw, Mapping):
            return {str(k): str(v) for k, v in raw.items()}
        if isinstance(raw, list):
            return [str(item) for item in raw]
        raise ValueError(f"prompts file {prompts_file} must be a JSON array or object")
    if suite not in DEFAULT_PROMPT_SUITES:
        raise ValueError(
            f"unknown suite {suite!r}; expected one of {sorted(DEFAULT_PROMPT_SUITES)}"
        )
    return DEFAULT_PROMPT_SUITES[suite]


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser used by ``run_accuracy.sh --mode l1``."""
    parser = argparse.ArgumentParser(
        prog="perf-opt-v2 logits-check",
        description="L1 fast top-k logprobs KL accuracy gate against an OpenAI-compatible server.",
    )
    parser.add_argument(
        "--base-url", required=True, help="Live server URL (e.g. http://127.0.0.1:8000)."
    )
    parser.add_argument("--model", required=True, help="Served model name or checkpoint path.")
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="Output directory for JSON artifacts."
    )
    parser.add_argument(
        "--control", type=Path, default=None, help="Control logprobs JSON to compare against."
    )
    parser.add_argument(
        "--record-control",
        type=Path,
        default=None,
        help="Capture and save control baseline logprobs JSON to this path.",
    )
    parser.add_argument(
        "--suite",
        choices=tuple(sorted(DEFAULT_PROMPT_SUITES)),
        default="all",
        help="Built-in short/medium/long prompt suite (default: all).",
    )
    parser.add_argument(
        "--prompts-file", type=Path, default=None, help="Optional custom prompts JSON."
    )
    parser.add_argument(
        "--top-logprobs", type=int, default=5, help="Top-k logprobs per step (default: 5)."
    )
    parser.add_argument(
        "--max-tokens", type=int, default=1, help="Generated tokens per prompt (default: 1)."
    )
    parser.add_argument(
        "--max-mean-kl", type=float, default=0.05, help="Max allowed mean KL (default: 0.05)."
    )
    parser.add_argument(
        "--max-p99-kl", type=float, default=0.20, help="Max allowed p99 KL (default: 0.20)."
    )
    parser.add_argument(
        "--min-top1-match",
        type=float,
        default=0.95,
        help="Min allowed top-1 argmax agreement rate (default: 0.95).",
    )
    parser.add_argument("--floor-logprob", type=float, default=-30.0)
    parser.add_argument("--tie-margin", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--endpoint", default="/v1/completions")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python -m agent_flow.workflows.perf_optimize_v2.gates.logits_check``."""
    args = build_parser().parse_args(argv)
    prompts = _load_prompts_arg(args.suite, args.prompts_file)
    samples = collect_openai_logprobs(
        args.base_url,
        args.model,
        prompts,
        top_logprobs=args.top_logprobs,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout,
        endpoint=args.endpoint,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.record_control is not None:
        saved = save_logits_samples(args.record_control, samples)
        summary = {"mode": "record_control", "num_prompts": len(samples), "path": str(saved)}
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    cand_path = save_logits_samples(args.out_dir / "l1_candidate_logprobs.json", samples)

    if args.control is None:
        # Smoke mode without control reference: verify self-consistency and finite logprobs.
        result = evaluate_logits_check(
            samples,
            samples,
            max_mean_kl=args.max_mean_kl,
            max_p99_kl=args.max_p99_kl,
            min_top1_match_rate=args.min_top1_match,
            floor_logprob=args.floor_logprob,
            tie_margin=args.tie_margin,
        )
    else:
        control_samples = load_logits_samples(args.control)
        result = evaluate_logits_check(
            control_samples,
            samples,
            max_mean_kl=args.max_mean_kl,
            max_p99_kl=args.max_p99_kl,
            min_top1_match_rate=args.min_top1_match,
            floor_logprob=args.floor_logprob,
            tie_margin=args.tie_margin,
        )

    report_path = args.out_dir / "l1_logits_check.json"
    payload = {**result.to_dict(), "candidate_samples_path": str(cand_path)}
    _write_json_atomic(report_path, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if result.passed else 1


__all__ = [
    "DEFAULT_LONG_PROMPTS",
    "DEFAULT_MEDIUM_PROMPTS",
    "DEFAULT_PROMPTS",
    "DEFAULT_PROMPT_SUITES",
    "DEFAULT_SHORT_PROMPTS",
    "LogitsCheckResult",
    "LogitsSample",
    "PromptLogitsReport",
    "StepLogitsMetrics",
    "build_parser",
    "collect_openai_logprobs",
    "compute_topk_kl_divergence",
    "evaluate_logits_check",
    "load_logits_samples",
    "main",
    "save_logits_samples",
]


if __name__ == "__main__":
    sys.exit(main())
