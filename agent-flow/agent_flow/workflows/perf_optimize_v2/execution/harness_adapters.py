# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standardized harness result parsers enforcing count_cached_tokens fairness policy."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping

from ..gates.stats import BenchSample

HarnessKind = Literal["trtllm_bench", "aiperf_agentx", "ibc_trtllm", "custom_cmd"]


class HarnessParseError(ValueError):
    """Raised when a harness output JSON is missing, malformed, or violates fairness policy."""


@dataclass(frozen=True)
class HarnessResult:
    """Normalized benchmark output produced by the immutable Core Harness parsers."""

    x_value: float
    y_value: float
    failed_requests: int
    fatal_errors: int
    dwpd: float | None
    ttft_p99_ms: float | None
    raw_path: str
    harness: str = ""
    count_cached_tokens: bool = False
    num_gpus: int = 1
    extra_metrics: dict[str, float | bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this harness result to a plain mapping."""
        return {
            "x_value": self.x_value,
            "y_value": self.y_value,
            "failed_requests": self.failed_requests,
            "fatal_errors": self.fatal_errors,
            "dwpd": self.dwpd,
            "ttft_p99_ms": self.ttft_p99_ms,
            "raw_path": self.raw_path,
            "harness": self.harness,
            "count_cached_tokens": self.count_cached_tokens,
            "num_gpus": self.num_gpus,
            "extra_metrics": dict(self.extra_metrics),
        }

    def to_bench_sample(
        self,
        point_id: str,
        regime: str,
        *,
        topology: str = "",
        concurrency: int | None = None,
        path_triggered: bool = True,
    ) -> BenchSample:
        """Convert this harness result into a :class:`BenchSample` for statistical gating."""
        extra: dict[str, float] = {
            k: float(v) if isinstance(v, bool) else v for k, v in self.extra_metrics.items()
        }
        if self.dwpd is not None:
            extra.setdefault("dwpd", self.dwpd)
        if self.ttft_p99_ms is not None:
            extra.setdefault("ttft_p99_ms", self.ttft_p99_ms)
        return BenchSample(
            point_id=point_id,
            regime=regime,
            x_value=self.x_value,
            y_value=self.y_value,
            extra_metrics=extra,
            failed_requests=self.failed_requests,
            fatal_errors=self.fatal_errors,
            path_triggered=path_triggered,
            topology=topology,
            concurrency=concurrency,
        )


def _load_json_mapping(path: str | Path) -> tuple[dict[str, Any], str]:
    file_path = Path(path)
    try:
        raw = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise HarnessParseError(f"could not read harness output {file_path}: {exc}") from exc
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise HarnessParseError(f"invalid JSON in harness output {file_path}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise HarnessParseError(
            f"harness output {file_path} must be a JSON object, got {type(data).__name__}"
        )
    return dict(data), str(file_path)


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, (int, float)):
        return int(value)
    return default


def _nested_get(data: Mapping[str, Any], *keys: str) -> Any:
    cur: Any = data
    for key in keys:
        if not isinstance(cur, Mapping) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _metric_stat(value: Any, stat_key: str = "avg") -> float | None:
    direct = _as_float(value)
    if direct is not None:
        return direct
    if isinstance(value, Mapping):
        for candidate in (stat_key, "avg", "mean", "value"):
            found = _as_float(value.get(candidate))
            if found is not None:
                return found
    return None


def _resolve_num_gpus(
    data: Mapping[str, Any],
    override: int | None,
    *,
    default_num_gpus: int | None = None,
) -> int:
    if override is not None:
        if override <= 0:
            raise HarnessParseError(f"num_gpus must be positive, got {override}")
        return override
    for candidate in (
        data.get("num_gpus"),
        data.get("total_gpus"),
        data.get("world_size"),
        _nested_get(data, "world_info", "world_size"),
        _nested_get(data, "hardware", "num_gpus"),
    ):
        val = _as_int(candidate, default=0)
        if val > 0:
            return val
    ctx_gpus = _as_int(data.get("num_ctx_gpus"), default=0)
    gen_gpus = _as_int(data.get("num_gen_gpus"), default=0)
    if ctx_gpus + gen_gpus > 0:
        return ctx_gpus + gen_gpus
    tp = _as_int(data.get("tensor_parallel_size") or data.get("tp_size"), default=0)
    if tp > 0:
        pp = max(1, _as_int(data.get("pipeline_parallel_size") or data.get("pp_size"), default=1))
        return tp * pp
    if default_num_gpus is not None:
        if default_num_gpus <= 0:
            raise HarnessParseError(f"default_num_gpus must be positive, got {default_num_gpus}")
        return default_num_gpus
    return 1


def _extract_x_interactivity(data: Mapping[str, Any]) -> float | None:
    for candidate in (
        data.get("x_value"),
        data.get("active_decode_throughput_per_user"),
        data.get("interactivity_tok_s_user"),
        data.get("interactivity"),
        data.get("tok_s_user"),
        data.get("tokens_per_sec_per_user"),
        _nested_get(data, "performance", "tokens_per_sec_per_user"),
        _nested_get(data, "performance", "interactivity_tok_s_user"),
        _metric_stat(data.get("output_token_throughput_per_user"), "avg"),
    ):
        val = _as_float(candidate)
        if val is not None:
            return val

    for latency_ms in (
        data.get("mean_tpot_ms"),
        data.get("tpot_ms"),
        data.get("median_tpot_ms"),
        data.get("mean_itl_ms"),
        data.get("itl_ms"),
        _nested_get(data, "streaming_metrics", "tpot_ms", "mean"),
        _nested_get(data, "streaming_metrics", "itl_ms", "mean"),
        _metric_stat(data.get("inter_token_latency"), "avg"),
        _metric_stat(data.get("time_per_output_token"), "avg"),
    ):
        ms = _as_float(latency_ms)
        if ms is not None and ms > 0:
            return 1000.0 / ms

    user_tput = _as_float(data.get("user_throughput"))
    if user_tput is not None and user_tput > 0:
        return user_tput
    return None


def _extract_ttft_p99(data: Mapping[str, Any]) -> float | None:
    for candidate in (
        data.get("ttft_p99_ms"),
        data.get("p99_ttft_ms"),
        _nested_get(data, "streaming_metrics", "ttft_ms", "p99"),
        _nested_get(data, "ttft_ms", "p99"),
        _nested_get(data, "time_to_first_token", "p99"),
        _nested_get(data, "ttft", "p99"),
    ):
        val = _as_float(candidate)
        if val is not None:
            return val
    return None


def _extract_dwpd(data: Mapping[str, Any]) -> float | None:
    for candidate in (
        data.get("dwpd"),
        data.get("disagg_dwpd"),
        _nested_get(data, "metrics", "dwpd"),
    ):
        val = _as_float(candidate)
        if val is not None:
            return val
    return None


def _extract_error_counts(data: Mapping[str, Any]) -> tuple[int, int]:
    errors_list_count = 0
    raw_errors = data.get("errors")
    if isinstance(raw_errors, list):
        errors_list_count = sum(
            1
            for item in raw_errors
            if item is not None and (not isinstance(item, str) or bool(item.strip()))
        )

    error_summary_list_count = 0
    raw_summary = data.get("error_summary")
    if isinstance(raw_summary, list):
        for entry in raw_summary:
            if isinstance(entry, Mapping):
                cnt = _as_int(entry.get("count"), default=0)
                if cnt > 0:
                    error_summary_list_count += cnt

    failed = None
    for candidate in (
        data.get("failed_requests"),
        data.get("num_failed_requests"),
        data.get("request_count_failed"),
        data.get("failed"),
        _nested_get(data, "error_summary", "failed_requests"),
        _nested_get(data, "requests", "failed"),
    ):
        if not isinstance(candidate, bool) and isinstance(candidate, (int, float)):
            failed = int(candidate)
            break

    if failed is None:
        num_prompts = _as_int(data.get("num_prompts"), default=-1)
        completed = _as_int(data.get("completed"), default=-1)
        if num_prompts >= 0 and completed >= 0:
            failed = max(0, num_prompts - completed)
        elif isinstance(raw_errors, list) and completed >= 0:
            failed = max(errors_list_count, len(raw_errors) - completed)
        else:
            failed = max(errors_list_count, error_summary_list_count)
    else:
        failed = max(failed, errors_list_count, error_summary_list_count)

    fatal = 0
    for candidate in (
        data.get("fatal_errors"),
        data.get("cuda_nccl_fatal_errors"),
        data.get("server_fatal_errors"),
        _nested_get(data, "error_summary", "fatal_errors"),
    ):
        if not isinstance(candidate, bool) and isinstance(candidate, (int, float)):
            fatal = int(candidate)
            break
    return max(0, failed), max(0, fatal)


def _extract_metric_duration_coverage(raw: Any) -> float | None:
    """Extract a scalar duration coverage ratio from scalar, mapping, or phase list."""
    direct = _as_float(raw)
    if direct is not None:
        return direct
    ratio_keys = (
        "ratio",
        "min_ratio",
        "coverage",
        "ttft_ratio",
        "inter_token_latency_ratio",
        "itl_ratio",
    )
    if isinstance(raw, Mapping):
        vals = [val for key in ratio_keys if (val := _as_float(raw.get(key))) is not None]
        return min(vals) if vals else None
    if isinstance(raw, list):
        phase_dicts = [item for item in raw if isinstance(item, Mapping)]
        if phase_dicts:
            prof_dicts = [
                item
                for item in phase_dicts
                if str(item.get("phase_name") or "").strip().lower() == "profiling"
            ]
            target_dicts = prof_dicts or phase_dicts
            vals = [
                val
                for item in target_dicts
                for key in ratio_keys
                if (val := _as_float(item.get(key))) is not None
            ]
            return min(vals) if vals else None
        scalar_vals = [val for item in raw if (val := _as_float(item)) is not None]
        return min(scalar_vals) if scalar_vals else None
    return None


def _compute_uncached_y_value(data: Mapping[str, Any], num_gpus: int) -> float | None:
    """Compute per-GPU throughput excluding cached tokens (non-AgentX policy)."""
    # 1. Explicit per-GPU throughput (subtract cached component if marked as included).
    direct_y = _as_float(data.get("y_value"))
    if direct_y is None:
        direct_y = _as_float(data.get("throughput_tok_s_gpu"))
    if direct_y is None:
        direct_y = _as_float(data.get("throughput_per_gpu"))
    if direct_y is not None:
        cached_per_gpu = _as_float(data.get("cached_token_throughput_per_gpu"))
        if cached_per_gpu is None:
            cached_total = _as_float(data.get("cached_token_throughput"))
            if cached_total is not None and data.get("includes_cached_tokens", False):
                cached_per_gpu = cached_total / num_gpus
        if cached_per_gpu is not None and data.get("includes_cached_tokens", True):
            return max(0.0, direct_y - cached_per_gpu)
        return direct_y

    # 2. Output-only throughput (decode output tokens are never prefix-cached).
    for candidate in (
        data.get("output_throughput"),
        _nested_get(data, "performance", "output_throughput_tok_s"),
        _nested_get(data, "performance", "total_output_throughput"),
    ):
        val = _as_float(candidate)
        if val is not None:
            return val / num_gpus

    # 3. Total token throughput with explicit exclusion of cached tokens.
    total_tput = _as_float(data.get("total_token_throughput"))
    if total_tput is None:
        total_tput = _as_float(_nested_get(data, "performance", "total_token_throughput"))
    if total_tput is not None:
        cached_tput = _as_float(data.get("cached_token_throughput"))
        if cached_tput is None:
            cached_tput = _as_float(_nested_get(data, "performance", "cached_token_throughput"))
        includes_cache = bool(data.get("total_includes_cached_tokens", True))
        effective = (
            total_tput - cached_tput if (cached_tput is not None and includes_cache) else total_tput
        )
        return max(0.0, effective) / num_gpus

    # 4. Token counts + duration (explicitly exclude cached tokens).
    duration_s = _as_float(data.get("duration_s"))
    if duration_s is None:
        duration_s = _as_float(data.get("duration"))
    if duration_s is not None and duration_s > 0:
        out_tok = _as_float(data.get("output_tokens"))
        if out_tok is None:
            out_tok = _as_float(data.get("total_output_tokens"))
        in_tok = _as_float(data.get("uncached_input_tokens"))
        cached_tok = (
            _as_float(data.get("cached_tokens"))
            or _as_float(data.get("cached_input_tokens"))
            or 0.0
        )
        if in_tok is None:
            raw_in = _as_float(data.get("input_tokens")) or _as_float(
                data.get("total_input_tokens")
            )
            if raw_in is not None:
                if bool(data.get("input_tokens_includes_cache", True)):
                    in_tok = max(0.0, raw_in - cached_tok)
                else:
                    in_tok = raw_in
        if out_tok is not None or in_tok is not None:
            return ((out_tok or 0.0) + (in_tok or 0.0)) / duration_s / num_gpus

    return None


def parse_trtllm_bench_json(
    path: str | Path,
    *,
    num_gpus: int | None = None,
    default_num_gpus: int | None = None,
    count_cached_tokens: bool = False,
) -> HarnessResult:
    """Parse ``trtllm-bench`` / ``benchmark_serving.py`` JSON (cached tokens excluded)."""
    if count_cached_tokens:
        raise HarnessParseError(
            "Fairness policy violation: trtllm_bench must exclude cached tokens "
            "(count_cached_tokens=False)."
        )
    data, raw_path = _load_json_mapping(path)
    gpus = _resolve_num_gpus(data, num_gpus, default_num_gpus=default_num_gpus)
    x_val = _extract_x_interactivity(data)
    y_val = _compute_uncached_y_value(data, gpus)
    if x_val is None or y_val is None:
        raise HarnessParseError(
            f"trtllm_bench output {raw_path} is missing required throughput/interactivity fields "
            f"(x_value={x_val}, y_value={y_val})."
        )
    failed, fatal = _extract_error_counts(data)
    extra: dict[str, float] = {}
    for key in (
        "request_throughput",
        "mean_ttft_ms",
        "median_ttft_ms",
        "mean_tpot_ms",
        "p99_itl_ms",
    ):
        val = _as_float(data.get(key))
        if val is not None:
            extra[key] = val

    return HarnessResult(
        x_value=x_val,
        y_value=y_val,
        failed_requests=failed,
        fatal_errors=fatal,
        dwpd=_extract_dwpd(data),
        ttft_p99_ms=_extract_ttft_p99(data),
        raw_path=raw_path,
        harness="trtllm_bench",
        count_cached_tokens=False,
        num_gpus=gpus,
        extra_metrics=extra,
    )


def parse_aiperf_agentx_json(
    path: str | Path,
    *,
    num_gpus: int | None = None,
    default_num_gpus: int | None = None,
    count_cached_tokens: bool = True,
) -> HarnessResult:
    """Parse AIPerf AgentX JSON (fairness policy requires ``count_cached_tokens=True``)."""
    if not count_cached_tokens:
        raise HarnessParseError(
            "Fairness policy violation: aiperf_agentx must count cached tokens "
            "(count_cached_tokens=True)."
        )
    data, raw_path = _load_json_mapping(path)
    gpus = _resolve_num_gpus(data, num_gpus, default_num_gpus=default_num_gpus)

    itl_p50 = _as_float(_nested_get(data, "inter_token_latency", "p50"))
    itl_p90 = _as_float(_nested_get(data, "inter_token_latency", "p90"))
    inverse_itl_p50 = (1000.0 / itl_p50) if (itl_p50 is not None and itl_p50 > 0) else None
    inverse_itl_p90 = (1000.0 / itl_p90) if (itl_p90 is not None and itl_p90 > 0) else None

    # Prefer explicit single-value interactivity override, then official AgentX x50
    # (1000.0 / inter_token_latency.p50), then generic interactivity fallbacks.
    x_val = _as_float(data.get("x_value"))
    if x_val is None:
        x_val = _as_float(data.get("active_decode_throughput_per_user"))
    if x_val is None and inverse_itl_p50 is not None:
        x_val = inverse_itl_p50
    if x_val is None:
        x_val = _extract_x_interactivity(data)

    y_val: float | None = None
    # 1. Explicit token counts + duration (AgentX includes cached input tokens).
    duration_s = _as_float(data.get("duration_s"))
    if duration_s is None:
        duration_s = _metric_stat(data.get("benchmark_duration"), "avg")
    if duration_s is None:
        duration_s = _metric_stat(data.get("duration"), "avg")
    if duration_s is not None and duration_s > 0:
        usage_prompt = _as_float(data.get("total_usage_prompt_tokens"))
        usage_completion = _as_float(data.get("total_usage_completion_tokens"))
        if usage_prompt is not None and usage_completion is not None:
            # OpenAI/AIPerf usage prompt tokens already include prefix-cache read tokens.
            y_val = ((usage_prompt + usage_completion) / duration_s) / gpus
        else:
            out_tok = _as_float(data.get("output_tokens"))
            cached_tok = _as_float(data.get("cached_tokens"))
            if cached_tok is None:
                cached_tok = _as_float(data.get("cached_input_tokens"))
            uncached_in = _as_float(data.get("uncached_input_tokens"))
            raw_in = _as_float(data.get("input_tokens"))
            if raw_in is None:
                raw_in = _as_float(data.get("total_input_tokens"))

            if out_tok is not None and (
                uncached_in is not None or raw_in is not None or cached_tok is not None
            ):
                if uncached_in is not None:
                    total_tok = uncached_in + (cached_tok or 0.0) + out_tok
                elif raw_in is not None:
                    if bool(data.get("input_tokens_includes_cache", False)):
                        total_tok = raw_in + out_tok
                    else:
                        total_tok = raw_in + (cached_tok or 0.0) + out_tok
                else:
                    total_tok = (cached_tok or 0.0) + out_tok
                y_val = (total_tok / duration_s) / gpus

    # 2. Direct per-GPU throughput.
    if y_val is None:
        direct_y = _as_float(data.get("y_value"))
        if direct_y is None:
            direct_y = _as_float(data.get("throughput_tok_s_gpu"))
        if direct_y is not None:
            cached_per_gpu = _as_float(data.get("cached_token_throughput_per_gpu"))
            if cached_per_gpu is not None and not bool(
                data.get("throughput_includes_cached_tokens", True)
            ):
                y_val = direct_y + cached_per_gpu
            else:
                y_val = direct_y

    # 3. Total token throughput (adding cached_token_throughput if reported separately).
    if y_val is None:
        total_tput = _metric_stat(data.get("total_token_throughput"), "avg")
        if total_tput is not None:
            cached_tput = _metric_stat(data.get("cached_token_throughput"), "avg")
            if cached_tput is not None and not bool(data.get("total_includes_cached_tokens", True)):
                total_tput += cached_tput
            y_val = total_tput / gpus

    # 4. Component throughputs (output + uncached input + cached).
    if y_val is None:
        out_tput = _metric_stat(data.get("output_token_throughput"), "avg")
        if out_tput is None:
            out_tput = _as_float(data.get("output_throughput"))
        if out_tput is not None:
            uncached_tput = _metric_stat(data.get("uncached_input_token_throughput"), "avg") or 0.0
            cached_tput = _metric_stat(data.get("cached_token_throughput"), "avg") or 0.0
            y_val = (out_tput + uncached_tput + cached_tput) / gpus

    if x_val is None or y_val is None:
        raise HarnessParseError(
            f"aiperf_agentx output {raw_path} is missing required throughput/interactivity fields "
            f"(x_value={x_val}, y_value={y_val})."
        )

    failed, fatal = _extract_error_counts(data)
    extra: dict[str, float | bool] = {}
    cached_hit = _as_float(data.get("cache_hit_rate"))
    if cached_hit is not None:
        extra["cache_hit_rate"] = cached_hit
    if itl_p50 is not None:
        extra["itl_p50_ms"] = itl_p50
    if inverse_itl_p50 is not None:
        extra["inverse_itl_p50"] = inverse_itl_p50
    if itl_p90 is not None:
        extra["itl_p90_ms"] = itl_p90
    if inverse_itl_p90 is not None:
        extra["inverse_itl_p90"] = inverse_itl_p90

    metadata = data.get("metadata") if isinstance(data.get("metadata"), Mapping) else {}
    raw_submission_valid = metadata.get("submission_valid")
    if not isinstance(raw_submission_valid, bool) and isinstance(
        data.get("submission_valid"), bool
    ):
        raw_submission_valid = data.get("submission_valid")
    if isinstance(raw_submission_valid, bool):
        extra["submission_valid"] = raw_submission_valid
        if raw_submission_valid is False:
            failed = max(failed, 1)
    if data.get("was_cancelled") is True:
        failed = max(failed, 1)
        extra.setdefault("submission_valid", False)

    coverage = _extract_metric_duration_coverage(metadata.get("metric_duration_coverage"))
    if coverage is None:
        coverage = _extract_metric_duration_coverage(data.get("metric_duration_coverage"))
    if coverage is not None:
        extra["metric_duration_coverage"] = coverage

    error_fraction = _as_float(metadata.get("error_fraction"))
    if error_fraction is None:
        error_fraction = _as_float(data.get("error_fraction"))
    if error_fraction is not None:
        extra["error_fraction"] = error_fraction

    return HarnessResult(
        x_value=x_val,
        y_value=y_val,
        failed_requests=failed,
        fatal_errors=fatal,
        dwpd=_extract_dwpd(data),
        ttft_p99_ms=_extract_ttft_p99(data),
        raw_path=raw_path,
        harness="aiperf_agentx",
        count_cached_tokens=True,
        num_gpus=gpus,
        extra_metrics=extra,
    )


def parse_ibc_trtllm_result(
    path: str | Path,
    *,
    num_gpus: int | None = None,
    default_num_gpus: int | None = None,
    count_cached_tokens: bool = False,
) -> HarnessResult:
    """Parse IBC TRT-LLM disaggregated benchmark result JSON (cached tokens excluded)."""
    if count_cached_tokens:
        raise HarnessParseError(
            "Fairness policy violation: ibc_trtllm must exclude cached tokens "
            "(count_cached_tokens=False)."
        )
    data, raw_path = _load_json_mapping(path)
    # Allow metrics nested under e2e/summary while preserving top-level GPU counts and errors.
    merged: dict[str, Any] = dict(data)
    for block_key in ("summary", "e2e", "gen_only"):
        sub = data.get(block_key)
        if isinstance(sub, Mapping):
            for k, v in sub.items():
                merged.setdefault(k, v)

    gpus = _resolve_num_gpus(merged, num_gpus, default_num_gpus=default_num_gpus)
    x_val = _extract_x_interactivity(merged)
    y_val = _compute_uncached_y_value(merged, gpus)
    if x_val is None or y_val is None:
        raise HarnessParseError(
            f"ibc_trtllm output {raw_path} is missing required throughput/interactivity fields "
            f"(x_value={x_val}, y_value={y_val})."
        )

    failed, fatal = _extract_error_counts(merged)
    extra: dict[str, float] = {}
    for key in ("ctx_throughput", "gen_throughput", "num_ctx_gpus", "num_gen_gpus"):
        val = _as_float(merged.get(key))
        if val is not None:
            extra[key] = val

    return HarnessResult(
        x_value=x_val,
        y_value=y_val,
        failed_requests=failed,
        fatal_errors=fatal,
        dwpd=_extract_dwpd(merged),
        ttft_p99_ms=_extract_ttft_p99(merged),
        raw_path=raw_path,
        harness="ibc_trtllm",
        count_cached_tokens=False,
        num_gpus=gpus,
        extra_metrics=extra,
    )


def parse_custom_cmd_json(
    path: str | Path,
    *,
    num_gpus: int | None = None,
    default_num_gpus: int | None = None,
    count_cached_tokens: bool = False,
) -> HarnessResult:
    """Parse a custom benchmark command's standardized JSON output (cached tokens excluded)."""
    if count_cached_tokens:
        raise HarnessParseError(
            "Fairness policy violation: custom_cmd must exclude cached tokens "
            "(count_cached_tokens=False)."
        )
    data, raw_path = _load_json_mapping(path)
    gpus = _resolve_num_gpus(data, num_gpus, default_num_gpus=default_num_gpus)
    x_val = _extract_x_interactivity(data)
    y_val = _compute_uncached_y_value(data, gpus)
    if x_val is None or y_val is None:
        raise HarnessParseError(
            f"custom_cmd output {raw_path} is missing required x_value/y_value fields "
            f"(x_value={x_val}, y_value={y_val})."
        )
    failed, fatal = _extract_error_counts(data)
    extra: dict[str, float] = {}
    raw_extra = data.get("extra_metrics")
    if isinstance(raw_extra, Mapping):
        for k, v in raw_extra.items():
            fval = _as_float(v)
            if fval is not None:
                extra[str(k)] = fval

    return HarnessResult(
        x_value=x_val,
        y_value=y_val,
        failed_requests=failed,
        fatal_errors=fatal,
        dwpd=_extract_dwpd(data),
        ttft_p99_ms=_extract_ttft_p99(data),
        raw_path=raw_path,
        harness="custom_cmd",
        count_cached_tokens=False,
        num_gpus=gpus,
        extra_metrics=extra,
    )


parse_trtllm_bench = parse_trtllm_bench_json
parse_aiperf_agentx = parse_aiperf_agentx_json
parse_ibc_trtllm = parse_ibc_trtllm_result
parse_custom_cmd = parse_custom_cmd_json


def parse_harness_result(
    harness: HarnessKind,
    path: str | Path,
    *,
    num_gpus: int | None = None,
    default_num_gpus: int | None = None,
    count_cached_tokens: bool | None = None,
) -> HarnessResult:
    """Dispatch to the appropriate harness parser while enforcing ``count_cached_tokens``."""
    if harness == "trtllm_bench":
        flag = False if count_cached_tokens is None else count_cached_tokens
        return parse_trtllm_bench_json(
            path,
            num_gpus=num_gpus,
            default_num_gpus=default_num_gpus,
            count_cached_tokens=flag,
        )
    if harness == "aiperf_agentx":
        flag = True if count_cached_tokens is None else count_cached_tokens
        return parse_aiperf_agentx_json(
            path,
            num_gpus=num_gpus,
            default_num_gpus=default_num_gpus,
            count_cached_tokens=flag,
        )
    if harness == "ibc_trtllm":
        flag = False if count_cached_tokens is None else count_cached_tokens
        return parse_ibc_trtllm_result(
            path,
            num_gpus=num_gpus,
            default_num_gpus=default_num_gpus,
            count_cached_tokens=flag,
        )
    if harness == "custom_cmd":
        flag = False if count_cached_tokens is None else count_cached_tokens
        return parse_custom_cmd_json(
            path,
            num_gpus=num_gpus,
            default_num_gpus=default_num_gpus,
            count_cached_tokens=flag,
        )
    raise HarnessParseError(
        f"unsupported harness {harness!r}; expected one of "
        "('trtllm_bench', 'aiperf_agentx', 'ibc_trtllm', 'custom_cmd')"
    )


__all__ = [
    "HarnessKind",
    "HarnessParseError",
    "HarnessResult",
    "parse_aiperf_agentx",
    "parse_aiperf_agentx_json",
    "parse_custom_cmd",
    "parse_custom_cmd_json",
    "parse_harness_result",
    "parse_ibc_trtllm",
    "parse_ibc_trtllm_result",
    "parse_trtllm_bench",
    "parse_trtllm_bench_json",
]
