# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Closed-set candidate_overlay.yaml validation and safe server runtime merging."""

from __future__ import annotations

import copy
import difflib
import re
import shlex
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
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS",
        "TRTLLM_MODELING_V2",
    }
)

FORBIDDEN_ENV_PREFIXES: tuple[str, ...] = (
    "MV2FLOW_",
    "PERFOPT_",
    "AIPERF_",
    "TRTLLM_BENCH_",
    "IBC_BENCH_",
    "OMPI_",
    "PMIX_",
    "SLURM_",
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

#: Canonical aliases mapping short invariant names to dotted serving-config paths.
INVARIANT_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "kv_cache_dtype": ("kv_cache_config.dtype",),
    "speculative_decoding_type": ("speculative_config.decoding_type",),
    "max_draft_len": ("speculative_config.max_draft_len",),
    "enable_block_reuse": ("kv_cache_config.enable_block_reuse",),
}

#: Strict allowlist of safe pre-launch hook executables (no arbitrary bash/command execution).
ALLOWED_PRE_LAUNCH_HOOK_COMMANDS: frozenset[str] = frozenset(
    {
        "echo",
        "numactl",
        "taskset",
        "ulimit",
    }
)

FORBIDDEN_HOOK_METACHARS: tuple[str, ...] = (
    ";",
    "|",
    "&",
    "$",
    "`",
    ">",
    "<",
    "\n",
    "\r",
    "(",
    ")",
    "{",
    "}",
    "\\",
    "\x00",
)

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ENV_ASSIGN_TOKEN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_ULIMIT_FLAG_RE = re.compile(r"^-[a-zA-Z]$")
_ULIMIT_VAL_RE = re.compile(r"^(?:\d+|unlimited|soft|hard)$")
_NUMACTL_VAL_RE = re.compile(r"^(?:[0-9,+.-]+|all|local)$")
_NUMACTL_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--cpunodebind",
        "--membind",
        "--interleave",
        "--preferred",
        "--physcpubind",
    }
)
_NUMACTL_BARE_FLAGS: frozenset[str] = frozenset(
    {
        "--localalloc",
        "--show",
        "--hardware",
    }
)
_TASKSET_MASK_RE = re.compile(r"^(?:0[xX])?[0-9a-fA-F,-]+$")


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


def _expand_locked_invariants(
    locked_invariants: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if not locked_invariants:
        return {}
    expanded: dict[str, Any] = {}
    reverse_aliases: dict[str, list[str]] = {}
    for short_key, dotted_targets in INVARIANT_KEY_ALIASES.items():
        for target in dotted_targets:
            reverse_aliases.setdefault(target, []).append(short_key)

    for raw_k, val in locked_invariants.items():
        key = str(raw_k)
        expanded[key] = val
        for alias in INVARIANT_KEY_ALIASES.get(key, ()):
            expanded.setdefault(alias, val)
        for short_alias in reverse_aliases.get(key, ()):
            expanded.setdefault(short_alias, val)
    return expanded


def _is_forbidden_env_key(
    name: str,
    locked_invariants: Mapping[str, Any] | None = None,
) -> str | None:
    if name in FORBIDDEN_ENV_EXACT:
        return f"env var {name!r} is forbidden from candidate overrides"
    for prefix in FORBIDDEN_ENV_PREFIXES:
        if name.startswith(prefix):
            return f"env var {name!r} uses reserved prefix {prefix!r} and is forbidden"
    if locked_invariants:
        lower_name = name.lower()
        for inv_key in locked_invariants:
            inv_str = str(inv_key)
            if name == inv_str or lower_name == inv_str.lower():
                return (
                    f"env var {name!r} matches locked invariant {inv_str!r} "
                    "and cannot be overridden by candidate_overlay.yaml"
                )
    return None


def _has_locked_descendant(dotted: str, expanded_locked: Mapping[str, Any]) -> str | None:
    prefix = f"{dotted}."
    for inv_key in expanded_locked:
        if inv_key.startswith(prefix):
            return inv_key
    return None


def _check_patch_keys_recursive(
    mapping: Mapping[str, Any],
    prefix: str,
    errors: list[str],
    expanded_locked: Mapping[str, Any],
) -> None:
    for raw_key, value in mapping.items():
        key = str(raw_key)
        dotted = f"{prefix}.{key}" if prefix else key
        if key in FORBIDDEN_CLIENT_PATCH_KEYS:
            errors.append(
                f"serving_config_patch.{dotted}: client/evaluation parameter {key!r} "
                "cannot be overridden by candidate_overlay.yaml"
            )
        if expanded_locked:
            if dotted in expanded_locked and value != expanded_locked[dotted]:
                errors.append(
                    f"serving_config_patch.{dotted}: cannot modify locked invariant "
                    f"(locked={expanded_locked[dotted]!r}, got={value!r})"
                )
            elif key in expanded_locked and value != expanded_locked[key]:
                errors.append(
                    f"serving_config_patch.{dotted}: cannot modify locked invariant "
                    f"{key!r} (locked={expanded_locked[key]!r}, got={value!r})"
                )

            descendant = _has_locked_descendant(dotted, expanded_locked)
            if descendant is not None:
                if value is None or not isinstance(value, Mapping) or len(value) == 0:
                    errors.append(
                        f"serving_config_patch.{dotted}: cannot clear or nullify subtree "
                        f"containing locked invariant {descendant!r} (got={value!r})"
                    )
        if isinstance(value, Mapping):
            _check_patch_keys_recursive(value, dotted, errors, expanded_locked)


def _validate_pre_launch_hook(hook: Any, idx: int) -> tuple[str | None, str | None]:
    if not isinstance(hook, str) or not hook.strip():
        return None, f"pre_launch_hooks[{idx}] must be a non-empty string"
    raw = hook.strip()

    for bad in FORBIDDEN_HOOK_METACHARS:
        if bad in raw:
            return (
                None,
                f"pre_launch_hooks[{idx}] contains forbidden shell metacharacter {bad!r}: {raw!r}",
            )

    try:
        tokens = shlex.split(raw)
    except ValueError as exc:
        return None, f"pre_launch_hooks[{idx}] has malformed quoting ({exc}): {raw!r}"
    if not tokens:
        return None, f"pre_launch_hooks[{idx}] must be a non-empty command"

    first = tokens[0]
    if first in ("export", "unset", "env") or _ENV_ASSIGN_TOKEN_RE.match(first):
        return (
            None,
            f"pre_launch_hooks[{idx}] attempts to overwrite a forbidden environment variable: "
            f"{raw!r}",
        )

    if first not in ALLOWED_PRE_LAUNCH_HOOK_COMMANDS:
        return (
            None,
            f"pre_launch_hooks[{idx}] command {first!r} is not in allowed hook whitelist "
            f"{sorted(ALLOWED_PRE_LAUNCH_HOOK_COMMANDS)}: {raw!r}",
        )

    args = tokens[1:]
    if first == "ulimit":
        if not args:
            return None, f"pre_launch_hooks[{idx}] ulimit requires arguments: {raw!r}"
        for tok in args:
            if not (_ULIMIT_FLAG_RE.match(tok) or _ULIMIT_VAL_RE.match(tok)):
                return None, f"pre_launch_hooks[{idx}] invalid ulimit argument {tok!r}: {raw!r}"
    elif first == "numactl":
        if not args:
            return None, f"pre_launch_hooks[{idx}] numactl requires tuning flags: {raw!r}"
        i = 0
        while i < len(args):
            tok = args[i]
            if tok in _NUMACTL_BARE_FLAGS:
                i += 1
                continue
            if "=" in tok:
                flag, val = tok.split("=", 1)
                if flag not in _NUMACTL_VALUE_FLAGS or not _NUMACTL_VAL_RE.match(val):
                    return (
                        None,
                        f"pre_launch_hooks[{idx}] invalid numactl flag/value {tok!r}: {raw!r}",
                    )
                i += 1
                continue
            if tok in _NUMACTL_VALUE_FLAGS and i + 1 < len(args):
                val = args[i + 1]
                if not _NUMACTL_VAL_RE.match(val):
                    return (
                        None,
                        f"pre_launch_hooks[{idx}] invalid numactl value {val!r} for {tok!r}: {raw!r}",
                    )
                i += 2
                continue
            return (
                None,
                f"pre_launch_hooks[{idx}] numactl only permits pure binding flags "
                f"(no arbitrary command execution), rejected {tok!r}: {raw!r}",
            )
    elif first == "taskset":
        if not args:
            return None, f"pre_launch_hooks[{idx}] taskset requires CPU affinity flags: {raw!r}"
        for tok in args:
            if tok not in ("-c", "-p", "--cpu-list") and not _TASKSET_MASK_RE.match(tok):
                return (
                    None,
                    f"pre_launch_hooks[{idx}] taskset only permits CPU mask/list flags "
                    f"(no arbitrary command execution), rejected {tok!r}: {raw!r}",
                )
    elif first == "echo":
        for tok in args:
            if _ENV_ASSIGN_TOKEN_RE.match(tok):
                return (
                    None,
                    f"pre_launch_hooks[{idx}] echo argument must not contain env assignment "
                    f"{tok!r}: {raw!r}",
                )

    return raw, None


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

    expanded_locked = _expand_locked_invariants(locked_invariants)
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
        _check_patch_keys_recursive(patch, "", errors, expanded_locked)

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
            forbidden = _is_forbidden_env_key(key, locked_invariants)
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
            cleaned, err = _validate_pre_launch_hook(hook, idx)
            if err is not None:
                errors.append(err)
            elif cleaned is not None:
                clean_hooks.append(cleaned)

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


def _collect_matching_locked_paths(
    mapping: Mapping[str, Any],
    expanded_locked: Mapping[str, Any],
    prefix: str = "",
) -> list[tuple[str, Any]]:
    found: list[tuple[str, Any]] = []
    for raw_key, value in mapping.items():
        key = str(raw_key)
        dotted = f"{prefix}.{key}" if prefix else key
        if dotted in expanded_locked:
            found.append((dotted, expanded_locked[dotted]))
        elif key in expanded_locked:
            found.append((dotted, expanded_locked[key]))
        if isinstance(value, Mapping):
            found.extend(_collect_matching_locked_paths(value, expanded_locked, dotted))
    return found


def _iter_ancestors(dotted_path: str) -> list[str]:
    parts = dotted_path.split(".")
    return [".".join(parts[:i]) for i in range(1, len(parts))]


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

    expanded_locked = _expand_locked_invariants(locked_invariants)
    base_locked_paths = (
        _collect_matching_locked_paths(base_serving_config, expanded_locked)
        if expanded_locked
        else []
    )

    for locked_path, _expected in base_locked_paths:
        for ancestor in _iter_ancestors(locked_path):
            present_in_patch, patch_val = _lookup_dotted(validated.serving_config_patch, ancestor)
            if present_in_patch and (
                patch_val is None or not isinstance(patch_val, Mapping) or len(patch_val) == 0
            ):
                raise OverlayValidationError(
                    f"serving_config_patch.{ancestor}: cannot clear or nullify parent subtree "
                    f"containing base locked invariant {locked_path!r} (got={patch_val!r})"
                )

    merged_config = _deep_merge(base_serving_config, validated.serving_config_patch)
    if expanded_locked:
        for locked_path, expected in base_locked_paths:
            present, actual = _lookup_dotted(merged_config, locked_path)
            if not present or actual != expected:
                raise OverlayValidationError(
                    f"merged serving_config violated or removed locked invariant {locked_path!r}: "
                    f"expected {expected!r}, got {actual!r} (present={present})"
                )

        for inv_key, expected in expanded_locked.items():
            base_present, _ = _lookup_dotted(base_serving_config, inv_key)
            present, actual = _lookup_dotted(merged_config, inv_key)
            if base_present and not present:
                raise OverlayValidationError(
                    f"merged serving_config removed locked invariant {inv_key!r} "
                    f"(expected {expected!r})"
                )
            if present and actual != expected:
                raise OverlayValidationError(
                    f"merged serving_config violated locked invariant {inv_key!r}: "
                    f"expected {expected!r}, got {actual!r}"
                )

        merged_matches = _collect_matching_locked_paths(merged_config, expanded_locked)
        for path, expected in merged_matches:
            present, actual = _lookup_dotted(merged_config, path)
            if not present or actual != expected:
                raise OverlayValidationError(
                    f"merged serving_config violated locked invariant at {path!r}: "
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
    "ALLOWED_PRE_LAUNCH_HOOK_COMMANDS",
    "CandidateOverlay",
    "FORBIDDEN_CLIENT_PATCH_KEYS",
    "FORBIDDEN_ENV_EXACT",
    "FORBIDDEN_ENV_PREFIXES",
    "FORBIDDEN_HOOK_METACHARS",
    "INVARIANT_KEY_ALIASES",
    "MergedServerRuntime",
    "OVERLAY_KNOWN_KEYS",
    "OverlayValidationError",
    "load_and_validate_overlay",
    "merge_server_runtime",
    "validate_overlay_mapping",
]
