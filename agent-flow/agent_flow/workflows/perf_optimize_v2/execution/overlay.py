# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Closed-set candidate_overlay.yaml validation and safe server runtime merging."""

from __future__ import annotations

import copy
import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

OVERLAY_KNOWN_KEYS: tuple[str, ...] = (
    "serving_config_patch",
    "env",
    "build_required",
    "pre_launch_hooks",
)

FORBIDDEN_ENV_EXACT: frozenset[str] = frozenset(
    {
        "CUDA_VISIBLE_DEVICES",
        "PYTHONPATH",
    }
)

FORBIDDEN_ENV_PREFIXES: tuple[str, ...] = (
    "MV2FLOW_",
    "PERFOPT_",
    "AIPERF_",
    "TRTLLM_BENCH_",
    "IBC_BENCH_",
)

FORBIDDEN_CLIENT_PATCH_KEYS: frozenset[str] = frozenset(
    {
        "accuracy_benchmark",
        "benchmark",
        "benchmark_args",
        "client_args",
        "concurrency",
        "concurrency_list",
        "count_cached_tokens",
        "dataset",
        "dataset_name",
        "dataset_path",
        "duration_s",
        "eval_dataset",
        "eval_tasks",
        "harness",
        "harness_config",
        "ignore_eos",
        "input_len",
        "isl",
        "metric_policy",
        "num_prompts",
        "osl",
        "output_len",
        "prompt_len",
        "random_input_len",
        "random_output_len",
        "request_rate",
    }
)

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FORBIDDEN_HOOK_ASSIGN_RE = re.compile(
    r"\b(?:CUDA_VISIBLE_DEVICES|PYTHONPATH|MV2FLOW_[A-Za-z0-9_]*|PERFOPT_[A-Za-z0-9_]*|"
    r"AIPERF_[A-Za-z0-9_]*|TRTLLM_BENCH_[A-Za-z0-9_]*|IBC_BENCH_[A-Za-z0-9_]*)\s*="
)


class OverlayValidationError(ValueError):
    """Raised when ``candidate_overlay.yaml`` violates closed-set or security policies."""


@dataclass(frozen=True)
class CandidateOverlay:
    """Validated declarative runtime overlay supplied by an optimization candidate."""

    serving_config_patch: dict[str, Any] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    build_required: bool = False
    pre_launch_hooks: tuple[str, ...] = ()
    source_path: str = ""

    def registered_env_names(self) -> frozenset[str]:
        """Return the set of environment variable names declared by this overlay."""
        return frozenset(self.env.keys())

    def to_dict(self) -> dict[str, Any]:
        """Serialize this overlay to a plain mapping."""
        return {
            "serving_config_patch": copy.deepcopy(self.serving_config_patch),
            "env": dict(self.env),
            "build_required": self.build_required,
            "pre_launch_hooks": list(self.pre_launch_hooks),
        }


@dataclass(frozen=True)
class MergedServerRuntime:
    """Result of safely merging a :class:`CandidateOverlay` onto a base server runtime."""

    serving_config: dict[str, Any]
    env: dict[str, str]
    build_required: bool
    pre_launch_hooks: tuple[str, ...]


def _is_forbidden_env_key(name: str) -> str | None:
    if name in FORBIDDEN_ENV_EXACT:
        return f"env var {name!r} is forbidden from candidate overrides"
    for prefix in FORBIDDEN_ENV_PREFIXES:
        if name.startswith(prefix):
            return f"env var {name!r} uses reserved prefix {prefix!r} and is forbidden"
    return None


def _check_patch_keys_recursive(
    mapping: Mapping[str, Any],
    prefix: str,
    errors: list[str],
    locked_invariants: Mapping[str, Any] | None,
) -> None:
    for raw_key, value in mapping.items():
        key = str(raw_key)
        dotted = f"{prefix}.{key}" if prefix else key
        if key in FORBIDDEN_CLIENT_PATCH_KEYS:
            errors.append(
                f"serving_config_patch.{dotted}: client/evaluation parameter {key!r} "
                "cannot be overridden by candidate_overlay.yaml"
            )
        if locked_invariants is not None:
            if dotted in locked_invariants and value != locked_invariants[dotted]:
                errors.append(
                    f"serving_config_patch.{dotted}: cannot modify locked invariant "
                    f"(locked={locked_invariants[dotted]!r}, got={value!r})"
                )
            elif key in locked_invariants and not prefix and value != locked_invariants[key]:
                errors.append(
                    f"serving_config_patch.{dotted}: cannot modify locked invariant "
                    f"(locked={locked_invariants[key]!r}, got={value!r})"
                )
        if isinstance(value, Mapping):
            _check_patch_keys_recursive(value, dotted, errors, locked_invariants)


def validate_overlay_mapping(
    data: Mapping[str, Any] | None,
    *,
    locked_invariants: Mapping[str, Any] | None = None,
    source_path: str = "",
) -> CandidateOverlay:
    """Validate a raw mapping against the closed ``candidate_overlay.yaml`` schema."""
    if data is None:
        return CandidateOverlay(source_path=source_path)
    if not isinstance(data, Mapping):
        raise OverlayValidationError(
            f"candidate overlay must be a YAML mapping, got {type(data).__name__}"
        )

    errors: list[str] = []
    for key in sorted(set(data) - set(OVERLAY_KNOWN_KEYS)):
        close = difflib.get_close_matches(str(key), list(OVERLAY_KNOWN_KEYS), n=1, cutoff=0.6)
        hint = f" — did you mean {close[0]!r}?" if close else ""
        errors.append(f"unknown overlay key {key!r}{hint} (known keys: {list(OVERLAY_KNOWN_KEYS)})")

    raw_patch = data.get("serving_config_patch", {})
    patch: dict[str, Any] = {}
    if raw_patch is None:
        patch = {}
    elif not isinstance(raw_patch, Mapping):
        errors.append(f"'serving_config_patch' must be a mapping, got {type(raw_patch).__name__}")
    else:
        patch = copy.deepcopy(dict(raw_patch))
        _check_patch_keys_recursive(patch, "", errors, locked_invariants)

    raw_env = data.get("env", {})
    clean_env: dict[str, str] = {}
    if raw_env is None:
        clean_env = {}
    elif not isinstance(raw_env, Mapping):
        errors.append(f"'env' must be a mapping, got {type(raw_env).__name__}")
    else:
        for raw_k, raw_v in raw_env.items():
            key = str(raw_k)
            if not _ENV_NAME_RE.match(key):
                errors.append(f"env key {key!r} is not a valid POSIX environment variable name")
                continue
            forbidden = _is_forbidden_env_key(key)
            if forbidden is not None:
                errors.append(forbidden)
                continue
            if raw_v is None or isinstance(raw_v, (list, dict, tuple, set)):
                errors.append(
                    f"env[{key!r}] must be a scalar value (str/int/float/bool), "
                    f"got {type(raw_v).__name__}"
                )
                continue
            clean_env[key] = str(raw_v)

    raw_build = data.get("build_required", False)
    if not isinstance(raw_build, bool):
        errors.append(f"'build_required' must be a boolean, got {type(raw_build).__name__}")
        build_required = False
    else:
        build_required = raw_build

    raw_hooks = data.get("pre_launch_hooks", ())
    clean_hooks: list[str] = []
    if raw_hooks is None:
        clean_hooks = []
    elif not isinstance(raw_hooks, (list, tuple)):
        errors.append(
            f"'pre_launch_hooks' must be a list of command strings, got {type(raw_hooks).__name__}"
        )
    else:
        for idx, hook in enumerate(raw_hooks):
            if not isinstance(hook, str) or not hook.strip():
                errors.append(f"pre_launch_hooks[{idx}] must be a non-empty string")
                continue
            if _FORBIDDEN_HOOK_ASSIGN_RE.search(hook):
                errors.append(
                    f"pre_launch_hooks[{idx}] attempts to overwrite a forbidden environment variable: "
                    f"{hook!r}"
                )
                continue
            clean_hooks.append(hook.strip())

    if errors:
        prefix = f"{source_path}: " if source_path else ""
        raise OverlayValidationError(prefix + "; ".join(errors))

    return CandidateOverlay(
        serving_config_patch=patch,
        env=clean_env,
        build_required=build_required,
        pre_launch_hooks=tuple(clean_hooks),
        source_path=source_path,
    )


def load_and_validate_overlay(
    path: str | Path,
    *,
    locked_invariants: Mapping[str, Any] | None = None,
) -> CandidateOverlay:
    """Read and validate a ``candidate_overlay.yaml`` file from disk."""
    overlay_path = Path(path)
    try:
        raw_text = overlay_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise OverlayValidationError(f"could not read overlay {overlay_path}: {exc}") from exc
    try:
        parsed = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise OverlayValidationError(f"invalid YAML in overlay {overlay_path}: {exc}") from exc
    return validate_overlay_mapping(
        parsed,
        locked_invariants=locked_invariants,
        source_path=str(overlay_path),
    )


def _deep_merge(base: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(dict(base))
    for key, val in patch.items():
        if isinstance(val, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _lookup_dotted(mapping: Mapping[str, Any], dotted_key: str) -> tuple[bool, Any]:
    cur: Any = mapping
    for part in dotted_key.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return False, None
        cur = cur[part]
    return True, cur


def merge_server_runtime(
    base_serving_config: Mapping[str, Any],
    base_env: Mapping[str, str],
    overlay: CandidateOverlay,
    *,
    locked_invariants: Mapping[str, Any] | None = None,
) -> MergedServerRuntime:
    """Safely merge a validated :class:`CandidateOverlay` onto base server config and env."""
    # Re-validate even hand-constructed overlays to guarantee invariants cannot be bypassed.
    validated = validate_overlay_mapping(
        overlay.to_dict(),
        locked_invariants=locked_invariants,
        source_path=overlay.source_path,
    )

    merged_config = _deep_merge(base_serving_config, validated.serving_config_patch)
    if locked_invariants:
        for inv_key, expected in locked_invariants.items():
            present, actual = _lookup_dotted(merged_config, inv_key)
            if present and actual != expected:
                raise OverlayValidationError(
                    f"merged serving_config violated locked invariant {inv_key!r}: "
                    f"expected {expected!r}, got {actual!r}"
                )

    merged_env = dict(base_env)
    merged_env.update(validated.env)

    return MergedServerRuntime(
        serving_config=merged_config,
        env=merged_env,
        build_required=validated.build_required,
        pre_launch_hooks=validated.pre_launch_hooks,
    )


__all__ = [
    "CandidateOverlay",
    "FORBIDDEN_CLIENT_PATCH_KEYS",
    "FORBIDDEN_ENV_EXACT",
    "FORBIDDEN_ENV_PREFIXES",
    "MergedServerRuntime",
    "OVERLAY_KNOWN_KEYS",
    "OverlayValidationError",
    "load_and_validate_overlay",
    "merge_server_runtime",
    "validate_overlay_mapping",
]
