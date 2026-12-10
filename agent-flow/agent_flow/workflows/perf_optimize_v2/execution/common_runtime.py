# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified single-node and multi-node runtime helpers for ``perf_optimize_v2``.

Provides one shared foundation for both single-node runner scripts
(:mod:`.runner_templates`) and multi-node gang / multi-step launch scripts so
venv ``PATH`` precedence, node-local Triton cache isolation, per-rank AutoTuner
warm-seeding, outer scheduler env stripping, ``py_rsh`` gang bootstrap, overlay
validation/merging, and ``(tp, ep, pp)`` derivation stay strictly aligned.
"""

from __future__ import annotations

import copy
import posixpath
import re
import shlex
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from .overlay import (
    CandidateOverlay,
    OverlayValidationError,
    load_and_validate_overlay,
    merge_server_runtime,
    validate_overlay_mapping,
)
from .py_rsh import DEFAULT_PY_RSH_PORT, STRIPPED_ENV_PREFIXES

#: System binary directories that must never steal ``PATH`` precedence from a venv or ``/usr/local/bin``.
SYSTEM_BIN_DIRS: frozenset[str] = frozenset(
    {"/", "/bin", "/usr/bin", "/sbin", "/usr/sbin", "/usr/local/bin"}
)

#: Seed-config metadata keys stripped before emitting ``merged_serving_config.yaml``.
SEED_METADATA_KEYS: frozenset[str] = frozenset({"name", "role"})

#: Default outer scheduler/PMIx/MPI prefixes stripped before launching inner OpenMPI 5 / PRTE jobs.
DEFAULT_STRIPPED_SCHEDULER_ENV_PREFIXES: tuple[str, ...] = STRIPPED_ENV_PREFIXES

_ENV_PREFIX_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _escape_bash_double_quoted(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("`", "\\`")


def _bash_path_expr(value: str) -> str:
    """Quote a path for bash assignment while allowing caller-supplied ``$VAR`` expansions."""
    cleaned = str(value).strip()
    if "$" in cleaned:
        escaped = cleaned.replace("\\", "\\\\").replace('"', '\\"').replace("`", "\\`")
        return f'"{escaped}"'
    return shlex.quote(cleaned)


def _positive_int(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
        return int(val)
    return None


def render_venv_path_lines(python_bin: str) -> list[str]:
    """Render bash lines that idempotently prepend ``python_bin``'s ``bin`` dir onto ``PATH``.

    - For an isolated venv interpreter (e.g. ``/opt/venv/bin/python``), prepends its ``bin``
      directory to the front of ``PATH`` unless it is already first.
    - For a standard system directory (e.g. ``/usr/bin/python3``), appends/prepends only if
      completely absent from ``PATH`` so it never demotes ``/usr/local/bin`` or an active venv.
    - For a dynamic shell variable expression (e.g. ``$PYTHON_BIN``), emits a runtime-checked
      equivalent preserving the exact same precedence rule.
    """
    cleaned = str(python_bin or "").strip()
    if not cleaned:
        return []
    if "$" in cleaned:
        expr = _bash_path_expr(cleaned)
        return [
            f"if [[ {expr} == */* ]]; then",
            f'  _PERFOPT_PY_DIR="$(dirname {expr})"',
            '  case "$_PERFOPT_PY_DIR" in',
            '    ""|/|/bin|/usr/bin|/sbin|/usr/sbin|/usr/local/bin)',
            '      if [[ -n "$_PERFOPT_PY_DIR" && "$_PERFOPT_PY_DIR" != "/" ]]; then',
            '        case ":${PATH:-}:" in',
            '          *":${_PERFOPT_PY_DIR}:"*) ;;',
            '          *) export PATH="${_PERFOPT_PY_DIR}${PATH:+:${PATH}}" ;;',
            "        esac",
            "      fi",
            "      ;;",
            "    *)",
            '      case ":${PATH:-}:" in',
            '        ":${_PERFOPT_PY_DIR}:"*) ;;',
            '        *) export PATH="${_PERFOPT_PY_DIR}${PATH:+:${PATH}}" ;;',
            "      esac",
            "      ;;",
            "  esac",
            "fi",
        ]

    if "/" not in cleaned:
        return []
    bin_dir = posixpath.dirname(cleaned)
    if not bin_dir or bin_dir in (".", "/"):
        return []
    escaped = _escape_bash_double_quoted(bin_dir)
    if bin_dir in SYSTEM_BIN_DIRS:
        return [
            'case ":${PATH:-}:" in',
            f'  *":{escaped}:"*) ;;',
            f'  *) export PATH="{escaped}${{PATH:+:${{PATH}}}}" ;;',
            "esac",
        ]
    return [
        'case ":${PATH:-}:" in',
        f'  ":{escaped}:"*) ;;',
        f'  *) export PATH="{escaped}${{PATH:+:${{PATH}}}}" ;;',
        "esac",
    ]


def render_triton_local_cache_lines(
    tag: str = "worker",
    *,
    rank_expr: str = "${SLURM_PROCID:-${OMPI_COMM_WORLD_RANK:-0}}",
) -> list[str]:
    """Isolate ``TRITON_CACHE_DIR`` on node-local temporary storage per job/tag/rank.

    Prevents shared NFSv4 ``Errno 521`` stale file handle failures under concurrent Triton
    JIT compilation and exports ``_PERFOPT_TRITON_LOCAL_DIR`` for exit-trap cleanup.
    """
    safe_tag = re.sub(r"[^A-Za-z0-9._-]+", "-", str(tag or "").strip()).strip("-") or "worker"
    triton_path = (
        f"${{TMPDIR:-/tmp}}/perfopt-triton-${{SLURM_JOB_ID:-$$}}-{safe_tag}-rank-{rank_expr}"
    )
    return [
        f'export _PERFOPT_TRITON_LOCAL_DIR="{triton_path}"',
        'mkdir -p "$_PERFOPT_TRITON_LOCAL_DIR"',
        'export TRITON_CACHE_DIR="$_PERFOPT_TRITON_LOCAL_DIR"',
    ]


def render_unified_autotuner_cache_lines(
    *,
    rank_expr: str = "${SLURM_PROCID:-${OMPI_COMM_WORLD_RANK:-0}}",
    seed_modulo: int = 4,
) -> list[str]:
    """Render unified per-rank AutoTuner cache setup with automatic warm-seed copy.

    Resolves ``TLLM_AUTOTUNER_CACHE_PATH`` to ``<TLLM_AUTOTUNER_CACHE_DIR>/rank-<rank>.json``,
    reusing TensorRT-LLM's cross-node ``fcntl.lockf`` and ``(op, shape, mapping)`` keying.
    On cold start when ``rank-<rank>.json`` does not yet exist:
    - If ``rank >= seed_modulo`` (default ``4``) and ``rank-$((rank % 4)).json`` exists,
      copies it via ``cp -n`` so TP8/TP16/DEP8 ranks warm-start from 4-GPU tuned caches.
    - Otherwise falls back to copying ``cache.json`` via ``cp -n`` if present.
    """
    mod = max(1, int(seed_modulo))
    return [
        '_PERFOPT_AT_DIR=""',
        'if [[ -n "${TLLM_AUTOTUNER_CACHE_DIR:-}" ]]; then',
        '  _PERFOPT_AT_DIR="${TLLM_AUTOTUNER_CACHE_DIR%/}"',
        'elif [[ -n "${TLLM_AUTOTUNER_CACHE_PATH:-}" ]]; then',
        '  if [[ "$TLLM_AUTOTUNER_CACHE_PATH" == *.json ]]; then',
        '    _PERFOPT_AT_DIR="$(dirname "$TLLM_AUTOTUNER_CACHE_PATH")"',
        "  else",
        '    _PERFOPT_AT_DIR="${TLLM_AUTOTUNER_CACHE_PATH%/}"',
        "  fi",
        "fi",
        'if [[ -n "$_PERFOPT_AT_DIR" ]]; then',
        '  mkdir -p "$_PERFOPT_AT_DIR" 2>/dev/null || true',
        f'  _PERFOPT_AT_RANK="{rank_expr}"',
        '  if ! [[ "$_PERFOPT_AT_RANK" =~ ^[0-9]+$ ]]; then _PERFOPT_AT_RANK=0; fi',
        '  _PERFOPT_AT_FILE="${_PERFOPT_AT_DIR}/rank-${_PERFOPT_AT_RANK}.json"',
        '  if [[ ! -f "$_PERFOPT_AT_FILE" ]]; then',
        f'    _PERFOPT_AT_SEED_MOD="${{_PERFOPT_AT_DIR}}/rank-$(( _PERFOPT_AT_RANK % {mod} )).json"',
        f'    if (( _PERFOPT_AT_RANK >= {mod} )) && [[ -f "$_PERFOPT_AT_SEED_MOD" ]]; then',
        '      cp -n "$_PERFOPT_AT_SEED_MOD" "$_PERFOPT_AT_FILE" 2>/dev/null || true',
        '    elif [[ -f "${_PERFOPT_AT_DIR}/cache.json" ]]; then',
        '      cp -n "${_PERFOPT_AT_DIR}/cache.json" "$_PERFOPT_AT_FILE" 2>/dev/null || true',
        "    fi",
        "  fi",
        '  export TLLM_AUTOTUNER_CACHE_DIR="$_PERFOPT_AT_DIR"',
        '  export TLLM_AUTOTUNER_CACHE_PATH="$_PERFOPT_AT_FILE"',
        "fi",
    ]


def render_strip_outer_scheduler_env_lines(
    *,
    prefixes: Sequence[str] = DEFAULT_STRIPPED_SCHEDULER_ENV_PREFIXES,
) -> list[str]:
    """Render bash lines that unset outer ``SLURM_*``/``PMIX_*``/``PMI_*``/``SRUN_*`` vars."""
    cleaned_prefixes: list[str] = []
    for raw in prefixes:
        pfx = str(raw).strip()
        if not pfx:
            continue
        if not _ENV_PREFIX_RE.match(pfx):
            raise ValueError(f"invalid env var prefix {raw!r}")
        if pfx not in cleaned_prefixes:
            cleaned_prefixes.append(pfx)
    if not cleaned_prefixes:
        return []
    joined = " ".join(cleaned_prefixes)
    return [
        f"for _perfopt_pfx in {joined}; do",
        "  while IFS= read -r _perfopt_var; do",
        '    [[ -n "$_perfopt_var" ]] && unset "$_perfopt_var" 2>/dev/null || true',
        '  done < <(compgen -v "$_perfopt_pfx" 2>/dev/null || true)',
        "done",
        "unset _perfopt_pfx _perfopt_var",
    ]


def render_py_rsh_gang_bootstrap_lines(
    *,
    py_rsh_path: str,
    python_bin: str,
    port: int = DEFAULT_PY_RSH_PORT,
    token_file: str,
    shim_dir: str,
) -> list[str]:
    """Render per-node Gang bootstrap lines for ``py_rsh`` daemon, ``PATH`` ``ssh`` shim, and ``cleanup_py_rsh()``."""
    if not (0 < int(port) <= 65535):
        raise ValueError(f"port must be in 1..65535, got {port!r}")
    for label, val in (
        ("py_rsh_path", py_rsh_path),
        ("python_bin", python_bin),
        ("token_file", token_file),
        ("shim_dir", shim_dir),
    ):
        if not str(val or "").strip():
            raise ValueError(f"{label} must be non-empty")

    return [
        f"_PERFOPT_PY_RSH_PY={_bash_path_expr(python_bin)}",
        f"_PERFOPT_PY_RSH_SCRIPT={_bash_path_expr(py_rsh_path)}",
        f"_PERFOPT_PY_RSH_PORT={int(port)}",
        f"_PERFOPT_PY_RSH_TOKEN={_bash_path_expr(token_file)}",
        f"_PERFOPT_PY_RSH_SHIM_DIR={_bash_path_expr(shim_dir)}",
        '_PERFOPT_PY_RSH_STATE_DIR="${TMPDIR:-/tmp}/perfopt-pyrsh-${SLURM_JOB_ID:-$$}"',
        '_PERFOPT_PY_RSH_NODE_TAG="$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo node)"',
        '_PERFOPT_PY_RSH_PID_FILE="${_PERFOPT_PY_RSH_STATE_DIR}/py_rsh-${_PERFOPT_PY_RSH_NODE_TAG}-$$.pid"',
        '_PERFOPT_PY_RSH_READY_FILE="${_PERFOPT_PY_RSH_STATE_DIR}/py_rsh-${_PERFOPT_PY_RSH_NODE_TAG}-$$.ready"',
        '_PERFOPT_PY_RSH_LOG_FILE="${_PERFOPT_PY_RSH_STATE_DIR}/py_rsh-${_PERFOPT_PY_RSH_NODE_TAG}-$$.log"',
        '_PERFOPT_PY_RSH_PID=""',
        'mkdir -p "$_PERFOPT_PY_RSH_SHIM_DIR" "$_PERFOPT_PY_RSH_STATE_DIR"',
        '_perfopt_ssh_tmp="${_PERFOPT_PY_RSH_SHIM_DIR}/.ssh.tmp.${_PERFOPT_PY_RSH_NODE_TAG}.$$"',
        "printf '#!/usr/bin/env bash\\nexec %q %q client --port %q --token-file %q -- \"$@\"\\n' \\",
        '  "$_PERFOPT_PY_RSH_PY" "$_PERFOPT_PY_RSH_SCRIPT" "$_PERFOPT_PY_RSH_PORT" "$_PERFOPT_PY_RSH_TOKEN" \\',
        '  > "$_perfopt_ssh_tmp"',
        'chmod 0755 "$_perfopt_ssh_tmp"',
        'mv -f "$_perfopt_ssh_tmp" "${_PERFOPT_PY_RSH_SHIM_DIR}/ssh"',
        'case ":${PATH:-}:" in',
        '  ":${_PERFOPT_PY_RSH_SHIM_DIR}:"*) ;;',
        '  *) export PATH="${_PERFOPT_PY_RSH_SHIM_DIR}${PATH:+:${PATH}}" ;;',
        "esac",
        "cleanup_py_rsh() {",
        '  local _pid="${_PERFOPT_PY_RSH_PID:-}"',
        '  if [[ -z "$_pid" && -s "${_PERFOPT_PY_RSH_PID_FILE:-}" ]]; then',
        '    _pid="$(head -n 1 "$_PERFOPT_PY_RSH_PID_FILE" 2>/dev/null | tr -d \'[:space:]\')"',
        "  fi",
        '  if [[ -n "$_pid" ]] && kill -0 "$_pid" 2>/dev/null; then',
        '    kill -TERM "$_pid" 2>/dev/null || true',
        "    for _ in 1 2 3 4 5 6; do",
        '      kill -0 "$_pid" 2>/dev/null || break',
        "      sleep 0.25",
        "    done",
        '    kill -KILL "$_pid" 2>/dev/null || true',
        '    wait "$_pid" 2>/dev/null || true',
        "  fi",
        '  _PERFOPT_PY_RSH_PID=""',
        '  rm -f "${_PERFOPT_PY_RSH_PID_FILE:-}" "${_PERFOPT_PY_RSH_READY_FILE:-}" 2>/dev/null || true',
        "}",
        "for _ in $(seq 1 60); do",
        '  [[ -s "$_PERFOPT_PY_RSH_TOKEN" ]] && break',
        "  sleep 0.25",
        "done",
        'if [[ ! -s "$_PERFOPT_PY_RSH_TOKEN" ]]; then',
        '  echo "py_rsh bootstrap: missing or empty token file $_PERFOPT_PY_RSH_TOKEN" >&2',
        "  exit 1",
        "fi",
        '"$_PERFOPT_PY_RSH_PY" "$_PERFOPT_PY_RSH_SCRIPT" serve \\',
        '  --port "$_PERFOPT_PY_RSH_PORT" \\',
        '  --token-file "$_PERFOPT_PY_RSH_TOKEN" \\',
        '  --pid-file "$_PERFOPT_PY_RSH_PID_FILE" \\',
        '  --ready-file "$_PERFOPT_PY_RSH_READY_FILE" \\',
        '  >"$_PERFOPT_PY_RSH_LOG_FILE" 2>&1 &',
        "_PERFOPT_PY_RSH_PID=$!",
        "_perfopt_pyrsh_ready=0",
        "for _ in $(seq 1 40); do",
        '  if [[ -s "$_PERFOPT_PY_RSH_READY_FILE" ]]; then',
        "    _perfopt_pyrsh_ready=1",
        "    break",
        "  fi",
        '  if ! kill -0 "$_PERFOPT_PY_RSH_PID" 2>/dev/null; then',
        '    echo "py_rsh bootstrap: server exited prematurely" >&2',
        '    cat "$_PERFOPT_PY_RSH_LOG_FILE" >&2 || true',
        "    exit 1",
        "  fi",
        "  sleep 0.25",
        "done",
        'if [[ "$_perfopt_pyrsh_ready" -ne 1 ]]; then',
        '  echo "py_rsh bootstrap: timed out waiting for py_rsh server on port $_PERFOPT_PY_RSH_PORT" >&2',
        '  cat "$_PERFOPT_PY_RSH_LOG_FILE" >&2 || true',
        "  cleanup_py_rsh",
        "  exit 1",
        "fi",
        "unset _perfopt_ssh_tmp _perfopt_pyrsh_ready",
    ]


def _load_base_serving_config(
    base_config_yaml: str | Mapping[str, Any] | Path | None,
) -> dict[str, Any]:
    if base_config_yaml is None:
        raw: Mapping[str, Any] = {}
    elif isinstance(base_config_yaml, Mapping):
        raw = base_config_yaml
    elif isinstance(base_config_yaml, Path):
        try:
            text = base_config_yaml.read_text(encoding="utf-8")
        except OSError as exc:
            raise OverlayValidationError(
                f"could not read base serving config {base_config_yaml}: {exc}"
            ) from exc
        try:
            loaded = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise OverlayValidationError(
                f"invalid YAML in base serving config {base_config_yaml}: {exc}"
            ) from exc
        if loaded is None:
            raw = {}
        elif isinstance(loaded, Mapping):
            raw = loaded
        else:
            raise OverlayValidationError(
                f"base serving config {base_config_yaml} must be a YAML mapping, "
                f"got {type(loaded).__name__}"
            )
    elif isinstance(base_config_yaml, str):
        text = base_config_yaml.strip()
        if not text:
            raw = {}
        else:
            try:
                loaded = yaml.safe_load(text)
            except yaml.YAMLError as exc:
                raise OverlayValidationError(f"invalid YAML in base serving config: {exc}") from exc
            if loaded is None:
                raw = {}
            elif isinstance(loaded, Mapping):
                raw = loaded
            else:
                raise OverlayValidationError(
                    f"base serving config must be a YAML mapping, got {type(loaded).__name__}"
                )
    else:
        raise OverlayValidationError(
            f"unsupported base serving config type: {type(base_config_yaml).__name__}"
        )

    return {str(k): copy.deepcopy(v) for k, v in raw.items() if str(k) not in SEED_METADATA_KEYS}


def merge_serving_config_and_overlay(
    base_config_yaml: str | Mapping[str, Any] | Path | None,
    overlay: Mapping[str, Any] | Path | CandidateOverlay | None,
    *,
    locked_invariants: Mapping[str, Any] | Sequence[tuple[str, Any]] = (),
) -> tuple[dict[str, Any], dict[str, str], list[str]]:
    """Validate and merge a base serving config and candidate overlay on the control host.

    Enforces :mod:`.overlay` security policies (closed key set, forbidden env vars/prefixes,
    valid POSIX env names, locked invariant preservation including nested/aliased keys and
    subtree nullification, and pre-launch hook allowlist), strips seed metadata keys
    (``name``, ``role``), and returns ``(merged_config, validated_env, pre_launch_hooks)``.
    """
    clean_base = _load_base_serving_config(base_config_yaml)
    locked_map = dict(locked_invariants) if locked_invariants else {}

    if overlay is None:
        cand_overlay = CandidateOverlay()
    elif isinstance(overlay, CandidateOverlay):
        cand_overlay = overlay
    elif isinstance(overlay, Path):
        cand_overlay = load_and_validate_overlay(overlay, locked_invariants=locked_map)
    elif isinstance(overlay, Mapping):
        cand_overlay = validate_overlay_mapping(overlay, locked_invariants=locked_map)
    else:
        raise OverlayValidationError(f"unsupported overlay type: {type(overlay).__name__}")

    merged = merge_server_runtime(
        clean_base,
        {},
        cand_overlay,
        locked_invariants=locked_map,
    )
    return merged.serving_config, dict(merged.env), list(merged.pre_launch_hooks)


def derive_parallel_sizes_from_config(
    cfg: Mapping[str, Any],
    *,
    default_tp: int = 1,
    default_pp: int = 1,
) -> tuple[int, int | None, int]:
    """Derive ``(tp_size, ep_size, pp_size)`` from a merged serving config.

    Never synthesizes ``ep_size=1`` when EP is unspecified, preserving DEP/MoE YAML settings:
    - Uses explicit ``moe_expert_parallel_size`` / ``ep_size`` / ``ep`` when present.
    - Otherwise derives ``tp // moe_tensor_parallel_size`` when ``moe_tensor_parallel_size``
      evenly divides ``tp``.
    - Otherwise returns ``ep_size=None``.
    """
    tp = _positive_int(cfg.get("tensor_parallel_size") or cfg.get("tp_size") or cfg.get("tp"))
    pp = _positive_int(cfg.get("pipeline_parallel_size") or cfg.get("pp_size") or cfg.get("pp"))
    ep = _positive_int(cfg.get("moe_expert_parallel_size") or cfg.get("ep_size") or cfg.get("ep"))

    resolved_tp = tp if tp is not None else max(1, int(default_tp))
    resolved_pp = pp if pp is not None else max(1, int(default_pp))
    if ep is None:
        moe_tp = _positive_int(cfg.get("moe_tensor_parallel_size") or cfg.get("moe_tp_size"))
        if moe_tp is not None and resolved_tp % moe_tp == 0:
            ep = resolved_tp // moe_tp
    return resolved_tp, ep, resolved_pp


def format_serve_parallel_flags(tp_size: int, ep_size: int | None, pp_size: int) -> str:
    """Format ``trtllm-serve`` parallel CLI flags, omitting ``--ep_size`` when ``ep_size is None``."""
    parts = [f"--tp_size {int(tp_size)}"]
    if ep_size is not None and int(ep_size) > 0:
        parts.append(f"--ep_size {int(ep_size)}")
    parts.append(f"--pp_size {int(pp_size)}")
    return " ".join(parts)


__all__ = [
    "DEFAULT_STRIPPED_SCHEDULER_ENV_PREFIXES",
    "SEED_METADATA_KEYS",
    "SYSTEM_BIN_DIRS",
    "derive_parallel_sizes_from_config",
    "format_serve_parallel_flags",
    "merge_serving_config_and_overlay",
    "render_py_rsh_gang_bootstrap_lines",
    "render_strip_outer_scheduler_env_lines",
    "render_triton_local_cache_lines",
    "render_unified_autotuner_cache_lines",
    "render_venv_path_lines",
]
