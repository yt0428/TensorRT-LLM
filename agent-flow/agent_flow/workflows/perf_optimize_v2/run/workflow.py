# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live end-to-end workflow driver (``preflight -> execution -> deliver``) for ``perf_optimize_v2``.

:class:`PerfOptimizeV2Workflow` wires together:
- Spec & manifest freezing (:mod:`..spec.task_schema`),
- Runner adapter ``adapter_sha1`` validation/bootstrapping (:mod:`..execution.runner_bootstrap`),
- ``host_facts.md`` hardware/environment/model capability snapshot,
- Multi-backend :class:`InProcessTurnExecutor` with 4-level :class:`AgentGate`,
- Read-only role :class:`PrimerManager` with graceful summary degradation,
- Strict Jinja2 4-role prompts & 3-layer context bundles (:mod:`..agents.prompts`),
- Serial :class:`PerfIntegration` with mandatory :func:`make_default_pre_integrate_gate`,
- :class:`BlackboardStore`, :class:`AttributionLedger`, and :class:`PerfGraphOrchestrator`,
- Final delivery of ``<workspace>/optimization_report.md``.
"""

from __future__ import annotations

import copy
import inspect
import json
import math
import os
import platform
import re
import secrets
import shlex
import socket
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import yaml

from ..agents.decisions import DecisionValidationError
from ..agents.primers import PRIMED_ROLES, PrimerManager, PrimerRecord
from ..agents.prompts import (
    build_analyst_context_bundle,
    build_challenger_prompt,
    build_executor_prompt,
    build_optimizer_prompt,
    build_planner_prompt,
    build_system_prompts,
    format_frontier_summary,
    format_graph_summary,
    format_ledger_summary,
    render_role_system_prompt,
)
from ..agents.roles import EXECUTOR_ROLE, RoleAgentConfig, resolve_role_agents
from ..agents.turns import (
    TASKS_DIRNAME,
    TURNS_DIRNAME,
    AgentGate,
    BackendFactory,
    InProcessTurnExecutor,
    Priority,
    TurnRequest,
    TurnTimeout,
    allocate_decision_path,
    find_adoptable_decision,
    mark_decision_consumed,
    read_and_validate_decision,
    register_turn_in_index,
)
from ..execution.executor_bridge import (
    RUN_REQUEST_FILENAME,
    AgentDrivenExecutor,
    ExecutorDispatchError,
    ExecutorJobHandle,
    InvalidRunRequestError,
    MountPathMapper,
    RunRequest,
    discover_job_token,
    poll_watch_path,
)
from ..execution.harness_adapters import HarnessParseError, parse_harness_result
from ..execution.ops_memory import (
    BUILTIN_DISTILLED_RECIPES,
    DEFAULT_BAD_NODE_TTL_S,
    OPS_MEMORY_DIRNAME,
    OpsMemoryStore,
)
from ..execution.runner_bootstrap import (
    RunnerManifest,
    RunnerValidationError,
    bootstrap_runner_manifest,
    check_adapter_unchanged,
)
from ..execution.tcb import (
    EXCLUDED_RECIPE_MODEL_KEYS,
    VALID_EXECUTION_STAGES,
    FailureAttribution,
    classify_failure_attribution,
)
from ..gates import receipt as receipt_mod
from ..gates.hygiene import run_static_hygiene_gate
from ..gates.ledger_roi import (
    AttributionLedger,
    MilestoneCoverageFloor,
    compute_milestone_coverage_floor,
    evaluate_heavy_item_roi,
    evaluate_milestone_runtime_coverage,
    reconcile_provisional_batch,
)
from ..gates.logits_check import evaluate_logits_check, load_logits_samples
from ..gates.receipt import (
    BenchReceipt,
    MilestoneReceipt,
    read_receipt_json,
    read_receipt_yaml,
    sign_receipt,
    verify_receipt_digest,
    verify_receipt_for_integration,
    write_receipt_json,
)
from ..gates.stats import BenchSample, NoisePolicy, judge_paired_ab_3se, judge_single_arm_vs_cache
from ..spec.task_schema import (
    AutonomyMode,
    TaskSpec,
    build_run_manifest,
    load_and_validate_task_yaml,
    verify_run_manifest,
)
from .archive import gc_terminal_worktrees
from .blackboard import (
    BlackboardStore,
    OperatingPoint,
    read_json,
    utc_now,
    write_json_atomic,
    write_text_atomic,
)
from .graph import GRAPH_FILENAME, MAX_ATTEMPTS, PerfGraph, PerfTask
from .integration import (
    DEFAULT_DISTRIBUTED_ENV_VARS,
    INTEGRATED_FILENAME,
    WORKTREES_DIRNAME,
    IntegrationOutcome,
    PerfIntegration,
    PreIntegrateGateResult,
    _compute_hmac_fallback,
    _verify_hmac_fallback,
    make_default_pre_integrate_gate,
)
from .orchestrator import (
    DEFAULT_EVENT_WINDOW_S,
    DEFAULT_EXECUTOR_COOLDOWN_S,
    DEFAULT_LEASE_TICK_INTERVAL_S,
    DEFAULT_MAX_PARALLEL_TASKS,
    DEFAULT_POLL_S,
    DEFAULT_REVISION_CAP,
    DEFAULT_WAITING_JOB_STALL_COOLDOWN_S,
    DEFAULT_WAITING_JOB_STALL_S,
    MILESTONES_FILENAME,
    PLANNER_RETRY_S,
    CallbackPerfServices,
    FinalCheckResult,
    JobPollResult,
    PerfGraphOrchestrator,
    PlannerAnswer,
    PlannerTurn,
    WorkerOutcome,
    _normalize_poll_result,
    append_campaign_milestone,
    write_pending_approval,
)

HOST_FACTS_FILENAME = "host_facts.md"
MANIFEST_FILENAME = "run_manifest.json"
RUNNER_MANIFEST_FILENAME = "runner_manifest.json"
RECEIPT_HMAC_KEY_FILENAME = ".receipt_hmac.key"
REPORT_FILENAME = "optimization_report.md"
ASYNC_JOB_FILENAME = "async_job.json"
RUNNER_DIRNAME = "runner"
RECEIPTS_DIRNAME = "receipts"
MILESTONES_DIRNAME = "milestones"
DISPATCH_DIRNAME = "dispatch"
HEARTBEAT_FILENAME = "orchestrator.heartbeat"
EXIT_FILENAME = "orchestrator.exit"
ESCALATIONS_FILENAME = "escalations.jsonl"
DEFAULT_EXECUTOR_DISPATCH_TIMEOUT_S: float = 480.0
DEFAULT_EXECUTOR_INCIDENT_TIMEOUT_S: float = 600.0
_DEFAULT_SITE_COOLDOWN_TTL_S: float = 600.0
_FORBIDDEN_RECIPE_OVERRIDE_KEYS: frozenset[str] = EXCLUDED_RECIPE_MODEL_KEYS | frozenset(
    {
        "harness",
        "harness_config",
        "metric_policy",
        "invariants",
        "scenario",
        "scenario_sha1",
        "concurrency",
        "locked_env",
        "expected_commit_sha",
        "expected_config_sha256",
        "nonce",
        "model",
        "weights",
    }
)
_RECEIPT_SUFFIX = ".receipt.yaml"
_SEED_METADATA_KEYS: frozenset[str] = frozenset({"name", "role"})
_NON_BENCH_SUMMARY_JSON_NAMES: frozenset[str] = frozenset(
    {
        "bench_meta.json",
        "done.json",
        "executor_job.json",
        "l1_logits_check.json",
        "l2_accuracy_results.json",
        "logits_result.json",
        "provenance.json",
        "run_request.json",
    }
)
_L2_PRIMARY_METRIC_KEYS: tuple[str, ...] = (
    "exact_match,strict-match",
    "exact_match,flexible-extract",
    "exact_match,none",
    "exact_match",
    "acc_norm,none",
    "acc_norm",
    "acc,none",
    "acc",
    "pass@1,none",
    "pass@1",
)
_L2_NON_SCORE_KEYS: frozenset[str] = frozenset(
    {
        "rc",
        "ok",
        "elapsed_s",
        "duration_s",
        "total_gpus",
        "gpus",
        "nodes",
        "failed_requests",
        "fatal_errors",
    }
)
_DEP_HINT_RE = re.compile(
    r"(?:__dep(?:$|[^a-z])|(?:^|[^a-z0-9])dep(?:\d+|[-_]|$))",
    re.IGNORECASE,
)
_DEP_DEGREE_RE = re.compile(
    r"(?:__dep|(?:^|[^a-z0-9])dep)(\d+)(?:$|[^0-9])",
    re.IGNORECASE,
)
_TEP_HINT_RE = re.compile(
    r"(?:__tep(?:$|[^a-z])|(?:^|[^a-z0-9])tep(?:\d+|[-_]|$))",
    re.IGNORECASE,
)
_TEP_DEGREE_RE = re.compile(
    r"(?:__tep|(?:^|[^a-z0-9])tep)(\d+)(?:$|[^0-9])",
    re.IGNORECASE,
)
_TP_DEGREE_RE = re.compile(
    r"(?:__tp|(?:^|[^a-z0-9])tp)(\d+)(?:$|[^0-9])",
    re.IGNORECASE,
)
_DISAGG_HINT_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:disagg(?:regated)?|xpyd|\d+p\d+d)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
_GEN_ROLE_HINT_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:gen|generation)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
_CTX_ROLE_HINT_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:ctx|context)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)

RunnerBootstrapFn = Callable[[TaskSpec, Path], RunnerManifest]
PollJobFn = Callable[[PerfTask, str, str], JobPollResult | tuple[bool, int | None] | bool]
PythonTaskHook = Callable[[PerfTask, "PerfOptimizeV2Workflow"], WorkerOutcome | Mapping[str, Any]]
FinalCheckFn = Callable[[], FinalCheckResult | Sequence[str]]


@dataclass(frozen=True)
class PreflightResult:
    """Artifacts and validated state produced by :meth:`PerfOptimizeV2Workflow.preflight`."""

    workspace: Path
    manifest_path: Path
    host_facts_path: Path
    runner_manifest: RunnerManifest
    manifest: dict[str, Any]
    base_commit: str
    role_agents: dict[str, RoleAgentConfig]


@dataclass(frozen=True)
class WorkflowResult:
    """Final outcome returned by :meth:`PerfOptimizeV2Workflow.run`."""

    verdict: str
    workspace: Path
    report_path: Path
    preflight: PreflightResult
    frontier_version: int
    e2e_reconcile_owed: int


def _git_stdout(repo: Path, *args: str) -> str:
    if not repo.is_dir():
        return ""
    done = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    return done.stdout.strip() if done.returncode == 0 else ""


def _git_diff_stats(repo: Path, base: str, head: str) -> tuple[int, int, tuple[str, ...]]:
    """Compute ``(loc_added, loc_deleted, changed_paths)`` between ``base`` and ``head``."""
    if not base or not head or not repo.is_dir():
        return 0, 0, ()
    raw = _git_stdout(repo, "diff", "--numstat", f"{base}..{head}")
    added = 0
    deleted = 0
    paths: list[str] = []
    for line in raw.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        add_s, del_s, path = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if add_s.isdigit():
            added += int(add_s)
        if del_s.isdigit():
            deleted += int(del_s)
        if path:
            paths.append(path)
    return added, deleted, tuple(paths)


def _scaffold_default_runner_scripts(runner_dir: Path, task_spec: TaskSpec) -> None:
    """Materialize runnable adapter scripts under ``<workspace>/runner/`` via ``runner_templates``."""
    from ..execution.runner_templates import generate_runner_dir

    generate_runner_dir(runner_dir, task_spec)


def _inspect_model_capabilities(task_spec: TaskSpec) -> dict[str, Any]:
    """Collect a pure-CPU snapshot of checkpoint config and repo model directories."""
    info: dict[str, Any] = {
        "checkpoint_path": task_spec.identity.checkpoint_path,
        "checkpoint_exists": False,
        "config": {},
        "repo_model_files_sample": [],
    }
    ckpt = Path(task_spec.identity.checkpoint_path)
    if ckpt.exists():
        info["checkpoint_exists"] = True
        cfg_path = ckpt / "config.json" if ckpt.is_dir() else None
        if cfg_path is not None and cfg_path.is_file():
            raw_cfg = read_json(cfg_path)
            if raw_cfg:
                for key in (
                    "model_type",
                    "architectures",
                    "hidden_size",
                    "num_hidden_layers",
                    "num_attention_heads",
                    "num_key_value_heads",
                    "max_position_embeddings",
                    "torch_dtype",
                ):
                    if key in raw_cfg:
                        info["config"][key] = raw_cfg[key]

    repo = Path(task_spec.identity.trtllm_repo_path)
    for rel in ("tensorrt_llm/_torch/models", "models"):
        models_dir = repo / rel
        if models_dir.is_dir():
            sample = sorted(p.name for p in models_dir.iterdir() if p.suffix == ".py")[:25]
            info["repo_model_files_sample"] = [f"{rel}/{name}" for name in sample]
            break
    return info


def _render_host_facts(
    task_spec: TaskSpec,
    *,
    base_commit: str,
    runner_manifest: RunnerManifest,
) -> str:
    """Render ``<workspace>/host_facts.md`` snapshot."""
    caps = _inspect_model_capabilities(task_spec)
    device_yaml = (
        yaml.safe_dump(task_spec.device.to_dict(), sort_keys=False, allow_unicode=True).strip()
        if task_spec.device is not None
        else f"arch: {task_spec.identity.arch}"
    )
    env_desc = (
        task_spec.environment.describe()
        if task_spec.environment is not None
        else "kind: local (no site environment block configured)"
    )
    eff_env = task_spec.environment.effective_env() if task_spec.environment is not None else {}
    lines = [
        "# Host & Campaign Preflight Facts",
        "",
        f"- Generated at: `{utc_now()}`",
        f"- Control host: `{socket.gethostname()}` (`{platform.platform()}`)",
        f"- Control Python: `{sys.executable}` (`{platform.python_version()}`)",
        f"- Repository: `{task_spec.identity.trtllm_repo_path}` "
        f"(base_ref=`{task_spec.identity.base_ref}`, base_commit=`{base_commit or 'n/a'}`)",
        f"- Scenario: harness=`{task_spec.scenario.harness}`, "
        f"scenario_sha1=`{task_spec.scenario.scenario_sha1}`",
        f"- Frozen runner adapter: version=`{runner_manifest.adapter_version}`, "
        f"adapter_sha1=`{runner_manifest.adapter_sha1}`",
        "",
        "## Target Hardware (`device`)",
        "",
        f"```yaml\n{device_yaml}\n```",
        "",
        "## Execution Environment & Persistent Caches",
        "",
        env_desc,
    ]
    if eff_env:
        env_yaml = yaml.safe_dump(eff_env, sort_keys=True, allow_unicode=True).strip()
        lines.extend(["", "Effective environment variables:", f"```yaml\n{env_yaml}\n```"])
    lines.extend(
        [
            "",
            "## Model Checkpoint & Repository Capabilities Snapshot",
            "",
            f"- Checkpoint path: `{caps['checkpoint_path']}` "
            f"(exists=`{caps['checkpoint_exists']}`)",
        ]
    )
    if caps["config"]:
        cfg_yaml = yaml.safe_dump(caps["config"], sort_keys=True, allow_unicode=True).strip()
        lines.extend(["", f"```yaml\n{cfg_yaml}\n```"])
    if caps["repo_model_files_sample"]:
        lines.append(
            "- Detected repo model files (sample): "
            + ", ".join(f"`{p}`" for p in caps["repo_model_files_sample"])
        )
    return "\n".join(lines).strip() + "\n"


def _read_any_receipt(path: Path) -> BenchReceipt | MilestoneReceipt | Any:
    if path.suffix.lower() in (".yaml", ".yml"):
        return read_receipt_yaml(path)
    return read_receipt_json(path)


def _load_or_create_receipt_key(workspace: Path) -> bytes:
    """Load or create the per-workspace 32-byte HMAC secret for Python-issued receipts."""
    loader = getattr(receipt_mod, "load_or_create_receipt_key", None)
    if callable(loader):
        return bytes(loader(workspace))

    key_path = Path(workspace) / RECEIPT_HMAC_KEY_FILENAME
    key_path.parent.mkdir(parents=True, exist_ok=True)
    if key_path.is_file():
        raw = key_path.read_bytes()
        if len(raw) == 32:
            return raw
        try:
            text = raw.decode("ascii").strip()
            if len(text) == 64:
                return bytes.fromhex(text)
        except (UnicodeDecodeError, ValueError):
            pass
        if raw:
            return raw

    key = secrets.token_bytes(32)
    staging = key_path.with_name(f".{key_path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(key)
            handle.flush()
        os.replace(staging, key_path)
    finally:
        staging.unlink(missing_ok=True)
    return key


def _sign_receipt_compat(receipt: Any, *, hmac_key: bytes | None) -> Any:
    """Sign ``receipt`` with ``hmac_key`` using ``gates.receipt.sign_receipt`` when available."""
    sig = inspect.signature(sign_receipt)
    if "hmac_key" in sig.parameters:
        return sign_receipt(receipt, hmac_key=hmac_key)
    if hmac_key is not None:
        return replace(receipt, digest=_compute_hmac_fallback(receipt, hmac_key))
    return sign_receipt(receipt)


def _verify_receipt_digest_compat(receipt: Any, *, hmac_key: bytes | None) -> bool:
    """Verify ``receipt`` digest using HMAC when ``hmac_key`` is configured."""
    sig = inspect.signature(verify_receipt_digest)
    if "hmac_key" in sig.parameters:
        kwargs: dict[str, Any] = {"hmac_key": hmac_key}
        if "require_hmac" in sig.parameters:
            kwargs["require_hmac"] = hmac_key is not None
        return bool(verify_receipt_digest(receipt, **kwargs))
    if hmac_key is not None:
        return _verify_hmac_fallback(receipt, hmac_key)
    return bool(verify_receipt_digest(receipt))


def _invoke_flexible(fn: Callable[..., Any], **context: Any) -> Any:
    """Invoke a hook or executor method matching its declared signature safely."""
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    if has_var_kw:
        return fn(**context)

    positional = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    kw_only = [p for p in params if p.kind == inspect.Parameter.KEYWORD_ONLY]
    accepted_names = {p.name for p in positional} | {p.name for p in kw_only}

    # Classic PythonTaskHook signature: (task, wf)
    if (
        len(positional) == 2
        and not kw_only
        and positional[0].name in ("task", "_task")
        and positional[1].name in ("wf", "workflow", "_wf")
        and "task" in context
        and "wf" in context
    ):
        return fn(context["task"], context["wf"])

    kwargs = {name: val for name, val in context.items() if name in accepted_names}
    if kwargs:
        return fn(**kwargs)

    # Positional fallback for (task, sweep_plan) style hooks.
    if len(positional) == 2 and "task" in context and "sweep_plan" in context:
        return fn(context["task"], context["sweep_plan"])
    if len(positional) == 1 and "task" in context:
        return fn(context["task"])
    return fn()


def _fn_accepts_param(fn: Callable[..., Any], name: str) -> bool:
    sig = inspect.signature(fn)
    return name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _as_result_mapping(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        return dict(raw)
    if hasattr(raw, "to_dict") and callable(raw.to_dict):
        res = raw.to_dict()
        if isinstance(res, Mapping):
            return dict(res)
    if hasattr(raw, "__dict__"):
        return dict(vars(raw))
    return {}


def _json_safe(obj: Any) -> Any:
    """Recursively convert values into JSON-serializable primitives."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _json_safe(obj.to_dict())
    return str(obj)


def _extract_resume_job_rc(resume_context: Mapping[str, Any] | None) -> tuple[bool, int | None]:
    """Return ``(is_job_resume, rc)`` when ``resume_context`` came from a completed async job."""
    if not isinstance(resume_context, Mapping):
        return False, None
    for key in ("job_rc", "rc"):
        if key in resume_context:
            raw = resume_context.get(key)
            if raw is None:
                return True, None
            try:
                return True, int(raw)
            except (TypeError, ValueError):
                return True, None
    if str(resume_context.get("resume_hint") or "").startswith("async_collect:"):
        return True, None
    return False, None


def _call_collect_method(
    collect_fn: Callable[..., Any],
    meta: Mapping[str, Any],
    *,
    rc: int | None,
) -> Any:
    """Invoke a spool executor ``collect_*(meta, *, rc=...)`` method safely."""
    if _fn_accepts_param(collect_fn, "rc"):
        return collect_fn(dict(meta), rc=rc)
    return collect_fn(dict(meta))


def _extract_artifact_paths(raw_artifacts: Any) -> list[str]:
    """Normalize ``artifacts`` whether returned as a list of paths or a metadata dict."""
    paths: list[str] = []
    if isinstance(raw_artifacts, Mapping):
        for key in ("log_path", "out_dir", "remote_out_dir", "trace_path", "profile_dir"):
            val = raw_artifacts.get(key)
            if isinstance(val, (str, Path)) and str(val).strip():
                s = str(val).strip()
                if s not in paths:
                    paths.append(s)
        for val in raw_artifacts.values():
            if isinstance(val, (list, tuple)):
                for item in val:
                    if isinstance(item, (str, Path)) and str(item).strip():
                        s = str(item).strip()
                        if s not in paths:
                            paths.append(s)
    elif isinstance(raw_artifacts, (list, tuple)):
        for item in raw_artifacts:
            if isinstance(item, (str, Path)) and str(item).strip():
                s = str(item).strip()
                if s not in paths:
                    paths.append(s)
    return paths


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _extract_l2_metric_value(entry: Any) -> float | None:
    direct = _finite_float(entry)
    if direct is not None:
        return direct
    if not isinstance(entry, Mapping):
        return None
    for key in _L2_PRIMARY_METRIC_KEYS:
        if key in entry:
            val = _finite_float(entry[key])
            if val is not None:
                return val
    for key in sorted(entry.keys(), key=str):
        low = str(key).lower()
        if "stderr" in low or low in ("alias", "sample_len", "samples"):
            continue
        val = _finite_float(entry[key])
        if val is not None:
            return val
    return None


def _is_l2_results_json_file(path: Path) -> bool:
    name = path.name
    if name == "l2_accuracy_results.json":
        return True
    if name.startswith("l2_accuracy_results") and name.endswith(".json"):
        return True
    if (
        name.startswith("results_")
        and name.endswith(".json")
        and any(part in ("l2", "l2_accuracy_results.json") for part in path.parts)
    ):
        return True
    return False


def _parse_l2_accuracy_json(path: Path) -> dict[str, float]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, Mapping):
        return {}
    scores: dict[str, float] = {}
    for container_key in ("accuracy_scores", "results", "scores"):
        block = payload.get(container_key)
        if not isinstance(block, Mapping):
            continue
        for bench_name, raw_entry in block.items():
            key = str(bench_name).strip()
            if not key:
                continue
            val = _extract_l2_metric_value(raw_entry)
            if val is not None:
                scores[key] = val
        if scores:
            return scores
    if path.name == "l2_accuracy_results.json":
        for raw_key, raw_val in payload.items():
            key = str(raw_key).strip()
            if not key or key in _L2_NON_SCORE_KEYS:
                continue
            val = _finite_float(raw_val)
            if val is not None:
                scores[key] = val
    return scores


def _extract_l2_accuracy_scores(
    raw_map: Mapping[str, Any],
    *,
    search_dirs: Sequence[Path] = (),
) -> dict[str, float]:
    candidate_files: list[Path] = []
    seen_files: set[str] = set()

    def _add_candidate(path: Path) -> None:
        if path.is_file() and _is_l2_results_json_file(path):
            key = str(path)
            if key not in seen_files:
                seen_files.add(key)
                candidate_files.append(path)
        elif path.is_dir():
            for child in sorted(path.rglob("*.json")):
                if child.is_file() and _is_l2_results_json_file(child):
                    key = str(child)
                    if key not in seen_files:
                        seen_files.add(key)
                        candidate_files.append(child)

    raw_paths = raw_map.get("raw_result_paths")
    if isinstance(raw_paths, (list, tuple)):
        for item in raw_paths:
            if isinstance(item, (str, Path)) and str(item).strip():
                _add_candidate(Path(str(item).strip()))
    for art_path in _extract_artifact_paths(
        raw_map.get("artifact_paths") or raw_map.get("artifacts")
    ):
        _add_candidate(Path(art_path))
    for scan_dir in search_dirs:
        _add_candidate(Path(scan_dir))

    scores: dict[str, float] = {}
    for file_path in candidate_files:
        scores.update(_parse_l2_accuracy_json(file_path))

    explicit_scores = raw_map.get("accuracy_scores")
    if isinstance(explicit_scores, Mapping):
        for raw_k, raw_v in explicit_scores.items():
            key = str(raw_k).strip()
            val = _finite_float(raw_v)
            if key and val is not None:
                scores[key] = val
    return scores


def _evaluate_l2_accuracy_threshold(
    scores: Mapping[str, float],
    l2_spec: Any,
) -> bool | None:
    if not scores or l2_spec is None:
        return None
    ref_val = _finite_float(getattr(l2_spec, "reference", None))
    if ref_val is None:
        return None
    bench = str(getattr(l2_spec, "benchmark", "") or "").strip()
    measured: float | None = None
    if bench:
        if bench in scores:
            measured = scores[bench]
        else:
            bench_low = bench.lower()
            for key, val in scores.items():
                if key.lower() == bench_low:
                    measured = val
                    break
            if measured is None:
                for key, val in scores.items():
                    if key.lower().startswith(bench_low):
                        measured = val
                        break
    if measured is None and len(scores) == 1:
        measured = next(iter(scores.values()))
    if measured is None:
        return None
    ref_pct = ref_val * 100.0 if ref_val <= 1.0 else ref_val
    meas_pct = measured * 100.0 if measured <= 1.0 else measured
    raw_drop = _finite_float(getattr(l2_spec, "max_drop_pct", None))
    max_drop = raw_drop if raw_drop is not None else 0.0
    return (ref_pct - meas_pct) <= max_drop + 1e-9


def _normalize_sweep_points(sweep_plan: Any, workspace: Path) -> list[dict[str, Any]]:
    """Extract a list of point dicts from an analyst ``sweep_plan`` payload or file path."""
    raw = sweep_plan
    if isinstance(raw, (str, Path)):
        p = Path(raw)
        if not p.is_absolute():
            p = workspace / p
        if p.is_file():
            try:
                raw = yaml.safe_load(p.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError):
                raw = None
    if isinstance(raw, Mapping):
        pts = raw.get("points") or raw.get("sweep_points")
        if isinstance(pts, list):
            top_defaults = {
                k: raw[k]
                for k in (
                    "gpus",
                    "num_gpus",
                    "total_gpus",
                    "num_ctx_gpus",
                    "num_gen_gpus",
                    "ctx_gpus",
                    "gen_gpus",
                    "regime",
                    "deployment",
                    "topology",
                    "disagg_spec",
                    "serving_config",
                    "seed_config",
                    "base_config",
                    "base_config_path",
                    "proxy_config",
                )
                if k in raw and raw[k] is not None
            }
            return [{**top_defaults, **dict(item)} for item in pts if isinstance(item, Mapping)]
        return [dict(raw)]
    if isinstance(raw, list):
        return [dict(item) for item in raw if isinstance(item, Mapping)]
    return []


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        ival = int(value)
        return ival if ival > 0 else None
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned.isdigit():
            ival = int(cleaned)
            return ival if ival > 0 else None
    return None


def _extract_task_gpus(task: Any) -> int | None:
    if task is None:
        return None
    direct = _positive_int(getattr(task, "gpus", None))
    if direct is not None:
        return direct
    resources = getattr(task, "resources", None)
    if isinstance(resources, Mapping):
        return _positive_int(resources.get("gpus") or resources.get("num_gpus"))
    if resources is not None:
        return _positive_int(
            getattr(resources, "gpus", None) or getattr(resources, "num_gpus", None)
        )
    return None


def _extract_prefixed_tp_pp_cp(data: Mapping[str, Any], prefix: str = "") -> int | None:
    tp = _positive_int(
        data.get(f"{prefix}tensor_parallel_size")
        or data.get(f"{prefix}tp_size")
        or data.get(f"{prefix}tp")
    )
    if tp is None:
        return None
    pp = (
        _positive_int(
            data.get(f"{prefix}pipeline_parallel_size")
            or data.get(f"{prefix}pp_size")
            or data.get(f"{prefix}pp")
        )
        or 1
    )
    cp = (
        _positive_int(
            data.get(f"{prefix}context_parallel_size")
            or data.get(f"{prefix}cp_size")
            or data.get(f"{prefix}cp")
        )
        or 1
    )
    return tp * pp * cp


def _extract_disagg_spec_gpus(
    spec: Mapping[str, Any] | None,
    *,
    resolve_config_gpus: Callable[[Any], int | None] | None = None,
) -> int | None:
    """Compute total CTX + GEN GPU count from a disaggregated specification mapping."""
    if not isinstance(spec, Mapping):
        return None
    for key in ("total_gpus", "gpus", "num_gpus"):
        val = _positive_int(spec.get(key))
        if val is not None:
            return val

    def _resolve_ref(ref: Any) -> int | None:
        if ref is None:
            return None
        if isinstance(ref, Mapping):
            return _extract_gpus_from_mapping(ref, resolve_config_gpus=resolve_config_gpus)
        if resolve_config_gpus is not None:
            return resolve_config_gpus(ref)
        return None

    def _pool_gpus(role_prefix: str, alt_prefix: str) -> int:
        explicit_total = _positive_int(
            spec.get(f"num_{role_prefix}_gpus")
            or spec.get(f"{role_prefix}_total_gpus")
            or spec.get(f"num_{alt_prefix}_gpus")
        )
        if explicit_total is not None:
            return explicit_total

        per_inst = _positive_int(
            spec.get(f"{role_prefix}_gpus_per_instance")
            or spec.get(f"{role_prefix}_world_size")
            or spec.get(f"{alt_prefix}_gpus_per_instance")
        )
        if per_inst is None:
            for cfg_key in (
                f"{role_prefix}_config",
                f"{role_prefix}_seed_config",
                f"{role_prefix}_seed",
                f"{role_prefix}_config_path",
                f"{alt_prefix}_config",
                f"{alt_prefix}_seed_config",
            ):
                if cfg_key in spec and spec[cfg_key] is not None:
                    per_inst = _resolve_ref(spec[cfg_key])
                    if per_inst is not None:
                        break
        if per_inst is None:
            per_inst = _extract_prefixed_tp_pp_cp(spec, f"{role_prefix}_")
        if per_inst is None:
            per_inst = _extract_prefixed_tp_pp_cp(spec, f"{alt_prefix}_")

        raw_instances: Any = None
        for cnt_key in (
            f"{role_prefix}_instances",
            f"num_{role_prefix}_instances",
            f"{role_prefix}_replicas",
            f"{role_prefix}_count",
            f"{role_prefix}_workers",
            f"{alt_prefix}_instances",
            f"num_{alt_prefix}_instances",
        ):
            if cnt_key in spec and spec[cnt_key] is not None:
                raw_instances = spec[cnt_key]
                break

        if isinstance(raw_instances, (list, tuple)):
            total = 0
            for item in raw_instances:
                item_g = _resolve_ref(item) if item is not None else None
                if item_g is None:
                    item_g = per_inst
                if item_g is not None:
                    total += item_g
            if total > 0:
                return total

        inst_count = _positive_int(raw_instances)
        if per_inst is not None:
            return (inst_count or 1) * per_inst

        fallback_total = _positive_int(
            spec.get(f"{role_prefix}_gpus") or spec.get(f"{alt_prefix}_gpus")
        )
        if fallback_total is not None:
            return fallback_total
        return 0

    ctx_gpus = _pool_gpus("ctx", "prefill")
    gen_gpus = _pool_gpus("gen", "decode")
    if ctx_gpus + gen_gpus > 0:
        return ctx_gpus + gen_gpus
    return None


def _extract_deployment_and_disagg_spec(
    *sources: Mapping[str, Any] | None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Extract ``(deployment, disagg_spec)`` from ordered metadata/config/overlay sources."""
    deployment: str | None = None
    disagg_spec: dict[str, Any] | None = None
    for src in sources:
        if not isinstance(src, Mapping):
            continue
        if disagg_spec is None:
            raw_spec = src.get("disagg_spec")
            if isinstance(raw_spec, Mapping) and raw_spec:
                disagg_spec = dict(raw_spec)
        if deployment is None:
            raw_dep = src.get("deployment")
            if isinstance(raw_dep, str) and raw_dep.strip():
                deployment = raw_dep.strip().lower()
    if disagg_spec is not None:
        deployment = "disagg"
    return deployment, disagg_spec


def _extract_gpus_from_mapping(
    data: Mapping[str, Any] | None,
    *,
    resolve_config_gpus: Callable[[Any], int | None] | None = None,
) -> int | None:
    if not isinstance(data, Mapping):
        return None
    disagg_spec = data.get("disagg_spec")
    if isinstance(disagg_spec, Mapping):
        val = _extract_disagg_spec_gpus(disagg_spec, resolve_config_gpus=resolve_config_gpus)
        if val is not None:
            return val
    for key in ("gpus", "num_gpus", "total_gpus", "world_size"):
        val = _positive_int(data.get(key))
        if val is not None:
            return val
    val = _extract_disagg_spec_gpus(data, resolve_config_gpus=resolve_config_gpus)
    if val is not None:
        return val
    tp_pp_cp = _extract_prefixed_tp_pp_cp(data)
    if tp_pp_cp is not None:
        return tp_pp_cp
    for nested_key in ("serving_config", "seed_config", "base_config", "config", "resources"):
        nested = data.get(nested_key)
        if isinstance(nested, Mapping):
            val = _extract_gpus_from_mapping(nested, resolve_config_gpus=resolve_config_gpus)
            if val is not None:
                return val
    return None


def _extract_task_eval_spec(task: Any) -> dict[str, Any]:
    """Extract first-class Planner eval-target fields (and legacy ``task.metadata``) from a task."""
    out: dict[str, Any] = {}
    if task is None:
        return out
    raw_meta = getattr(task, "metadata", None)
    if isinstance(raw_meta, Mapping):
        out.update(raw_meta)
    for str_key in ("deployment", "point_id", "topology", "regime"):
        val = getattr(task, str_key, None)
        if isinstance(val, str) and val.strip():
            out[str_key] = val.strip().lower() if str_key == "deployment" else val.strip()
    sc = getattr(task, "serving_config", None)
    if isinstance(sc, Mapping) and sc:
        out["serving_config"] = copy.deepcopy(dict(sc))
    elif isinstance(sc, (str, Path)) and str(sc).strip():
        out["serving_config"] = str(sc).strip()
    ds = getattr(task, "disagg_spec", None)
    if isinstance(ds, Mapping) and ds:
        out["disagg_spec"] = copy.deepcopy(dict(ds))
    conc = _positive_int(getattr(task, "concurrency", None))
    if conc is not None:
        out["concurrency"] = conc
    return out


def _has_primary_eval_config(src: Mapping[str, Any] | None) -> bool:
    if not isinstance(src, Mapping):
        return False
    raw_ds = src.get("disagg_spec")
    if isinstance(raw_ds, Mapping) and raw_ds:
        return True
    for key in ("serving_config", "base_config", "seed_config", "base_config_path"):
        val = src.get(key)
        if isinstance(val, Mapping) and val:
            return True
        if isinstance(val, (str, Path)) and str(val).strip():
            return True
    return False


def _is_bench_summary_json_path(path: Path) -> bool:
    """Return True when ``path`` looks like a benchmark summary JSON rather than auxiliary output."""
    if path.suffix.lower() != ".json":
        return False
    name_lower = path.name.lower()
    if "timeslice" in name_lower or name_lower in _NON_BENCH_SUMMARY_JSON_NAMES:
        return False
    return True


def _bench_summary_json_priority(path: Path) -> int:
    """Priority bucket for benchmark summary JSON files (lower is preferred)."""
    name_lower = path.name.lower()
    if name_lower == "profile_export_aiperf.json":
        return 0
    if name_lower.startswith("bench_result") and name_lower.endswith(".json"):
        return 1
    return 2


def _filter_and_sort_bench_json_paths(paths: Sequence[Path]) -> list[Path]:
    """Filter non-summary artifacts and stably sort summary JSON files by priority."""
    deduped: list[Path] = []
    seen: set[str] = set()
    for p in paths:
        if not _is_bench_summary_json_path(p):
            continue
        key = str(p)
        if key not in seen:
            seen.add(key)
            deduped.append(p)
    return sorted(deduped, key=_bench_summary_json_priority)


def _serialize_seed_config_mapping(seed_map: Mapping[str, Any]) -> str:
    """Serialize a ``seed_configs`` mapping to serving YAML text without metadata keys."""
    cleaned = {k: v for k, v in seed_map.items() if str(k) not in _SEED_METADATA_KEYS}
    return yaml.safe_dump(cleaned, sort_keys=True)


def _token_in_text(token: str, text: str) -> bool:
    """Return True when ``token`` appears as an alphanumeric-bounded token inside ``text``."""
    cleaned = token.strip().lower()
    if not cleaned or not text:
        return False
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(cleaned)}(?![a-z0-9])", text.lower()))


def _is_agg_seed(name: str, cfg: Mapping[str, Any]) -> bool:
    """Return True when ``(name, cfg)`` represents an aggregated (non-disagg) serving seed."""
    role = str(cfg.get("role") or "").strip().lower()
    return (
        role not in ("context", "generation")
        and not name.strip().lower().startswith("disagg_")
        and cfg.get("enable_chunked_prefill", True) is not False
    )


def _is_tep_seed(cfg: Mapping[str, Any]) -> bool:
    """Return True when ``cfg`` uses Tensor+Expert Parallelism (EP > 1 without attention DP)."""
    ep = _positive_int(cfg.get("moe_expert_parallel_size") or cfg.get("ep_size"))
    return ep is not None and ep > 1 and not bool(cfg.get("enable_attention_dp"))


def _point_matches_seed(
    pt: OperatingPoint,
    seed_name: str,
    seed_dict: Mapping[str, Any] | None,
) -> bool:
    """Check whether a frontier ``OperatingPoint`` belongs to the same topology as a seed config."""
    pt_id_l = pt.id.lower()
    pt_topo_l = pt.topology.lower()
    seed_l = seed_name.strip().lower()
    seed_is_dep = bool(seed_dict.get("enable_attention_dp")) if seed_dict is not None else None
    pt_is_dep = bool(_DEP_HINT_RE.search(pt_id_l) or _DEP_HINT_RE.search(pt_topo_l))

    if seed_is_dep is not None and seed_is_dep != pt_is_dep:
        return False

    seed_is_tep = _is_tep_seed(seed_dict) if seed_dict is not None else None
    pt_is_tep = bool(_TEP_HINT_RE.search(pt_id_l) or _TEP_HINT_RE.search(pt_topo_l))
    if seed_is_tep is not None and seed_is_tep != pt_is_tep:
        return False

    seed_is_disagg = (not _is_agg_seed(seed_name, seed_dict)) if seed_dict is not None else None
    pt_is_disagg = pt.deployment.strip().lower() == "disagg" or bool(
        _DISAGG_HINT_RE.search(pt_id_l) or _DISAGG_HINT_RE.search(pt_topo_l)
    )
    if seed_is_disagg is not None and seed_is_disagg != pt_is_disagg:
        return False

    if seed_l and seed_l != "default":
        if (
            pt_id_l == seed_l
            or pt_id_l.startswith(seed_l + "_")
            or pt_id_l.startswith(seed_l + "-")
        ):
            return True
        if pt_topo_l and (pt_topo_l == seed_l or seed_l in pt_topo_l or pt_topo_l in seed_l):
            return True

    if seed_dict is not None:
        seed_gpus = _extract_gpus_from_mapping(seed_dict)
        if seed_gpus is not None and pt.gpus > 0:
            return pt.gpus == seed_gpus
        return True
    return False


def _is_submission_invalid(extra_metrics: Mapping[str, Any] | None) -> bool:
    """Return True when ``extra_metrics`` explicitly reports ``submission_valid`` as false."""
    if not isinstance(extra_metrics, Mapping) or "submission_valid" not in extra_metrics:
        return False
    val = extra_metrics.get("submission_valid")
    if val is None:
        return False
    if isinstance(val, bool):
        return not val
    if isinstance(val, (int, float)):
        return float(val) == 0.0
    if isinstance(val, str):
        return val.strip().lower() in ("false", "0", "no")
    return False


def _format_submission_invalid_reason(
    extra_metrics: Mapping[str, Any] | None,
    *,
    label: str = "",
) -> str:
    details: list[str] = ["submission_valid=False"]
    if isinstance(extra_metrics, Mapping):
        for key in (
            "submission_invalid_reason",
            "submission_invalid_reasons",
            "metric_duration_coverage",
            "error_fraction",
            "ttft_p90_ms",
        ):
            val = extra_metrics.get(key)
            if val is not None and val != "" and val != []:
                details.append(f"{key}={val}")
    prefix = f"{label}: " if label else ""
    return f"{prefix}rejected benchmark result ({', '.join(details)})"


def _access_attr(access: Any, name: str, default: Any = None) -> Any:
    if isinstance(access, Mapping):
        return access.get(name, default)
    return getattr(access, name, default)


def _format_cmd_hint(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, (list, tuple)):
        parts = [str(tok).strip() for tok in raw if str(tok).strip()]
        return shlex.join(parts) if parts else ""
    return str(raw).strip()


def _run_shell_or_argv(
    cmd: Any,
    *,
    command_runner: Callable[..., Any] | None = None,
    timeout_s: float = 30.0,
) -> tuple[int, str, str]:
    if command_runner is not None:
        raw = command_runner(cmd)
        if isinstance(raw, tuple) and len(raw) == 3:
            return int(raw[0]), str(raw[1] or ""), str(raw[2] or "")
        if isinstance(raw, Mapping):
            return (
                int(raw.get("returncode", 0)),
                str(raw.get("stdout", "") or ""),
                str(raw.get("stderr", "") or ""),
            )
        return (
            int(getattr(raw, "returncode", 0)),
            str(getattr(raw, "stdout", "") or ""),
            str(getattr(raw, "stderr", "") or ""),
        )
    try:
        if isinstance(cmd, str):
            done = subprocess.run(
                ["bash", "-c", cmd],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        else:
            done = subprocess.run(
                [str(tok) for tok in cmd],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        return done.returncode, done.stdout or "", done.stderr or ""
    except subprocess.TimeoutExpired:
        return 124, "", f"access check command timed out after {timeout_s:g}s"
    except OSError as exc:
        return 127, "", str(exc)


def _format_access_failure_message(
    detail: str,
    *,
    skill: str = "",
    auth_hint_cmd: str = "",
) -> str:
    parts = [f"environment.access preflight failed: {detail or 'cluster access check failed'}"]
    if skill:
        parts.append(f"Cluster access skill: {skill}")
    if auth_hint_cmd:
        parts.append(f"Re-authenticate / inspect access with: {auth_hint_cmd}")
    return "\n  ".join(parts)


def _extract_site_provenance(data: Mapping[str, Any] | None) -> dict[str, str]:
    """Extract non-empty ``site_id`` / ``interconnect_class`` audit tags from a result mapping."""
    if not isinstance(data, Mapping):
        return {}
    out: dict[str, str] = {}
    artifacts = data.get("artifacts") if isinstance(data.get("artifacts"), Mapping) else None
    for key in ("site_id", "interconnect_class"):
        raw_val = data.get(key)
        if (raw_val is None or not str(raw_val).strip()) and artifacts is not None:
            raw_val = artifacts.get(key)
        if isinstance(raw_val, str) and raw_val.strip():
            out[key] = raw_val.strip()
    return out


def _evaluate_access_preflight(
    access_spec: Any,
    *,
    command_runner: Callable[..., Any] | None = None,
) -> tuple[bool, str, Any]:
    """Evaluate one site's ``environment.access`` preflight, returning ``(ok, error_msg, raw)``."""
    skill = str(_access_attr(access_spec, "skill", "") or "").strip()
    auth_hint_cmd = _format_cmd_hint(_access_attr(access_spec, "auth_hint_cmd", ""))
    check_cmd = _access_attr(access_spec, "check_cmd", None)
    reconnect_cmd = _access_attr(access_spec, "reconnect_cmd", None)
    if not check_cmd:
        return True, "", None
    rc, stdout, stderr = _run_shell_or_argv(check_cmd, command_runner=command_runner)
    if rc != 0 and reconnect_cmd:
        _run_shell_or_argv(reconnect_cmd, command_runner=command_runner)
        rc, stdout, stderr = _run_shell_or_argv(check_cmd, command_runner=command_runner)
    if rc != 0:
        detail = (stderr or stdout or f"check_cmd exited {rc}").strip()
        return (
            False,
            _format_access_failure_message(detail, skill=skill, auth_hint_cmd=auth_hint_cmd),
            {"ok": False, "returncode": rc},
        )
    return True, "", {"ok": True, "returncode": rc}


def _mark_router_site_unhealthy(
    router: Any,
    site_id: str,
    detail: str,
    *,
    ops_memory: OpsMemoryStore | None = None,
) -> None:
    """Record a failed access preflight in ``ops_memory`` and any optional custom router."""
    if ops_memory is not None:
        try:
            ops_memory.update_site_health(
                site_id,
                status="unhealthy",
                reason=f"access preflight failed: {detail}",
                recent_failures=1,
            )
        except OSError:
            pass
    if router is None:
        return
    mark_fn = getattr(router, "mark_site_unavailable", None)
    if callable(mark_fn):
        try:
            mark_fn(site_id, reason=f"access preflight failed: {detail}", ttl_s=600.0)
        except Exception:
            pass


def _normalize_lease_decision_payload(
    decision: Any,
    *,
    default_nodes: int | None = None,
    default_wall_time: str = "",
) -> dict[str, Any] | None:
    """Normalize a lease demand decision object or mapping into a dict for ``orchestrator``."""
    if decision is None:
        return None
    if isinstance(decision, Mapping):
        payload = dict(decision)
    else:
        to_dict = getattr(decision, "to_dict", None)
        if callable(to_dict):
            converted = to_dict()
            payload = dict(converted) if isinstance(converted, Mapping) else {}
        else:
            payload = {}
        if not payload:
            payload = {
                "action": str(getattr(decision, "action", "NOOP") or "NOOP"),
                "job_id": str(getattr(decision, "job_id", "") or ""),
                "nodes": getattr(decision, "nodes", None),
                "wall_time": str(getattr(decision, "wall_time", "") or ""),
                "reason": str(getattr(decision, "reason", "") or ""),
            }
            site_id = str(getattr(decision, "site_id", "") or "").strip()
            if site_id:
                payload["site_id"] = site_id
            ic = str(getattr(decision, "interconnect_class", "") or "").strip()
            if ic:
                payload["interconnect_class"] = ic
            reclaimed_items = getattr(decision, "reclaimed", None)
            if reclaimed_items:
                payload["reclaimed"] = list(reclaimed_items)
    act_upper = str(payload.get("action") or "").strip().upper()
    if act_upper == "PROVISIONED" and not str(payload.get("reason") or "").strip():
        site_suffix = (
            f" on site {payload['site_id']}" if str(payload.get("site_id") or "").strip() else ""
        )
        payload["reason"] = (
            f"provisioned {payload.get('nodes') or default_nodes or 1}-node lease "
            f"{payload.get('job_id') or 'unknown'}{site_suffix} "
            f"(wall={payload.get('wall_time') or default_wall_time})"
        )
    elif act_upper == "RECLAIMED" and not str(payload.get("reason") or "").strip():
        site_suffix = (
            f" on site {payload['site_id']}" if str(payload.get("site_id") or "").strip() else ""
        )
        payload["reason"] = (
            f"reclaimed idle {payload.get('nodes') or default_nodes or 1}-node lease "
            f"{payload.get('job_id') or 'unknown'}{site_suffix}"
        )
    return payload


class PerfOptimizeV2Workflow:
    """Live event-driven ``perf_optimize_v2`` workflow: ``preflight -> execution -> deliver``."""

    def __init__(
        self,
        task_spec: TaskSpec,
        workspace: str | Path,
        *,
        role_agents: Mapping[str, RoleAgentConfig] | None = None,
        backend: Any | None = None,
        backend_factory: BackendFactory | None = None,
        runner_bootstrap: RunnerBootstrapFn | None = None,
        spool_executor: Any | None = None,
        poll_job_fn: PollJobFn | None = None,
        bench_candidate_fn: Callable[..., Any] | None = None,
        sweep_plan_fn: Callable[..., Any] | None = None,
        milestone_reconcile_fn: PythonTaskHook | None = None,
        profile_capture_fn: PythonTaskHook | None = None,
        final_check_fn: FinalCheckFn | None = None,
        enable_primers: bool = False,
        enable_challenger: bool = True,
        enable_executor: bool = True,
        enable_worktree_gc: bool = True,
        executor_cooldown_s: float = DEFAULT_EXECUTOR_COOLDOWN_S,
        executor_dispatch_timeout_s: float = DEFAULT_EXECUTOR_DISPATCH_TIMEOUT_S,
        executor_incident_timeout_s: float = DEFAULT_EXECUTOR_INCIDENT_TIMEOUT_S,
        waiting_job_stall_s: float = DEFAULT_WAITING_JOB_STALL_S,
        waiting_job_stall_cooldown_s: float = DEFAULT_WAITING_JOB_STALL_COOLDOWN_S,
        ambiguous_incident_cooldown_s: float = 300.0,
        enable_auto_lease: bool = False,
        lease_tick_fn: Callable[[], Mapping[str, Any] | None] | None = None,
        lease_tick_interval_s: float = DEFAULT_LEASE_TICK_INTERVAL_S,
        autonomy_override: AutonomyMode | None = None,
        skip_access_check: bool = False,
        access_command_runner: Callable[..., Any] | None = None,
        extra_site_access: Mapping[str, Any] | None = None,
        site_specs: Mapping[str, Any] | Sequence[Any] | None = None,
        site_config_paths: Sequence[str | Path] = (),
        reference_recipes_dir: str | Path | None = None,
        max_parallel: int = DEFAULT_MAX_PARALLEL_TASKS,
        revision_cap: int = DEFAULT_REVISION_CAP,
        max_attempts: int = MAX_ATTEMPTS,
        event_window_s: float = DEFAULT_EVENT_WINDOW_S,
        poll_s: float = DEFAULT_POLL_S,
        planner_retry_s: float = PLANNER_RETRY_S,
        turn_timeout_s: float | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.task_spec = task_spec
        self.workspace = Path(workspace).resolve()
        self.repo_path = Path(task_spec.identity.trtllm_repo_path)
        self.role_agents: dict[str, RoleAgentConfig] = (
            dict(role_agents) if role_agents is not None else resolve_role_agents(task_spec.raw)
        )
        self._backend = backend
        self._backend_factory = backend_factory
        self._runner_bootstrap = runner_bootstrap
        self.spool_executor = spool_executor
        self._poll_job_fn = poll_job_fn
        self._bench_candidate_fn = bench_candidate_fn
        self._sweep_plan_fn = sweep_plan_fn
        self._milestone_reconcile_fn = milestone_reconcile_fn
        self._profile_capture_fn = profile_capture_fn
        self._final_check_fn = final_check_fn
        self.enable_primers = enable_primers
        self.enable_challenger = enable_challenger
        self.enable_executor = bool(enable_executor)
        self.enable_worktree_gc = bool(enable_worktree_gc)
        self.executor_cooldown_s = max(0.0, float(executor_cooldown_s))
        self.executor_dispatch_timeout_s = max(0.001, float(executor_dispatch_timeout_s))
        self.executor_incident_timeout_s = max(0.001, float(executor_incident_timeout_s))
        self.waiting_job_stall_s = float(waiting_job_stall_s)
        self.waiting_job_stall_cooldown_s = max(0.0, float(waiting_job_stall_cooldown_s))
        self.ambiguous_incident_cooldown_s = max(0.0, float(ambiguous_incident_cooldown_s))
        self.enable_auto_lease = bool(enable_auto_lease)
        self._lease_tick_fn = lease_tick_fn
        self.lease_tick_interval_s = max(0.0, float(lease_tick_interval_s))
        self.autonomy: AutonomyMode = (
            autonomy_override if autonomy_override is not None else task_spec.autonomy
        )
        self.skip_access_check = bool(skip_access_check)
        self._access_command_runner = access_command_runner
        self._extra_site_access: dict[str, Any] = {
            str(site_id).strip(): access_spec
            for site_id, access_spec in (extra_site_access or {}).items()
            if str(site_id).strip()
        }
        self.site_specs: dict[str, Any] = {}
        if isinstance(site_specs, Mapping):
            self.site_specs = {
                str(sid).strip(): spec for sid, spec in site_specs.items() if str(sid).strip()
            }
        elif site_specs:
            for idx, item in enumerate(site_specs):
                if isinstance(item, tuple) and len(item) == 2:
                    sid = str(item[0]).strip() or f"site-{idx}"
                    self.site_specs[sid] = item[1]
                else:
                    sid = str(getattr(item, "site_id", "") or f"site-{idx}").strip()
                    self.site_specs[sid] = item
        self.site_config_paths: tuple[str, ...] = tuple(
            str(Path(p).resolve()) for p in (site_config_paths or ()) if str(p).strip()
        )
        self.reference_recipes_dir: str = (
            str(Path(reference_recipes_dir).resolve())
            if reference_recipes_dir is not None and str(reference_recipes_dir).strip()
            else ""
        )
        self.max_parallel = max(1, int(max_parallel))
        self.revision_cap = max(1, int(revision_cap))
        self.max_attempts = max(1, int(max_attempts))
        self.event_window_s = max(0.0, float(event_window_s))
        self.poll_s = max(0.001, float(poll_s))
        self.planner_retry_s = max(0.0, float(planner_retry_s))
        self.turn_timeout_s = turn_timeout_s
        self.log = log or (lambda msg: None)

        self.blackboard = BlackboardStore(self.workspace)
        self.ops_memory = OpsMemoryStore(self.workspace / OPS_MEMORY_DIRNAME)
        self._bootstrap_ops_memory_recipes()
        if (
            self.spool_executor is None
            and self._executor_enabled()
            and (self.site_specs or self.site_config_paths)
        ):
            self.spool_executor = AgentDrivenExecutor(
                workspace=self.workspace,
                ops_memory=self.ops_memory,
                dispatch_fn=self._dispatch_run_request_via_executor,
                task_spec=self.task_spec,
                site_specs=self.site_specs,
                site_config_paths=self.site_config_paths,
                reference_recipes_dir=self.reference_recipes_dir or None,
            )
        self._bind_spool_exclude_nodes()
        gate_min_capacity = 3 if self._executor_enabled() else 2
        self.gate = AgentGate(capacity=max(gate_min_capacity, self.max_parallel))
        self.turn_executor = InProcessTurnExecutor(
            workspace=self.workspace,
            blackboard=self.blackboard,
            backend=self._backend,
            backend_factory=self._backend_factory,
            gate=self.gate,
            timeout_s=self.turn_timeout_s,
        )
        self.primers = PrimerManager(
            self.workspace,
            executor=self.turn_executor,
            log=self.log,
        )

        self.preflight_result: PreflightResult | None = None
        self.system_prompts: dict[str, str] = {}
        self.integrator: PerfIntegration | None = None
        self.orchestrator: PerfGraphOrchestrator | None = None
        self._receipt_hmac_key: bytes | None = None
        self._ledger_lock = threading.RLock()
        self._approved_paths_lock = threading.RLock()
        self._approved_paths_by_task: dict[str, set[str]] = {}
        self._planner_seq: int = 0
        self._executor_seq: int = 0
        self._executor_turn_lock = threading.Lock()
        self._executor_exec_lock = threading.Lock()
        self._incident_dedupe_lock = threading.Lock()
        self._ambiguous_incident_seen_jobs: set[tuple[str, str, str]] = set()
        self._ambiguous_incident_last_by_task: dict[tuple[str, str, str], float] = {}
        self._primer_futures: dict[str, Future[PrimerRecord | None]] = {}
        self._primer_pool: ThreadPoolExecutor | None = None
        self._stopped_event = threading.Event()

    @classmethod
    def from_files(
        cls,
        task_path: str | Path,
        workspace: str | Path,
        *,
        site_path: str | Path | None = None,
        **kwargs: Any,
    ) -> PerfOptimizeV2Workflow:
        """Load and validate ``task.yaml`` (+ optional ``site.yaml``) and build a workflow."""
        spec = load_and_validate_task_yaml(task_path, site_path=site_path)
        return cls(spec, workspace, **kwargs)

    # ---------------------------------------- ops_memory, TCB & executor plane
    def _executor_enabled(self) -> bool:
        return bool(self.enable_executor and self.role_agents.get(EXECUTOR_ROLE) is not None)

    def _bootstrap_ops_memory_recipes(self) -> None:
        """Persist built-in distilled Python execution recipes into ``ops_memory/recipes.yaml``."""
        try:
            with self.ops_memory._locked():
                if not self.ops_memory.recipes_path.is_file():
                    payload = {"recipes": [r.to_dict() for r in BUILTIN_DISTILLED_RECIPES]}
                    write_text_atomic(
                        self.ops_memory.recipes_path,
                        yaml.safe_dump(payload, sort_keys=True, allow_unicode=True),
                    )
        except OSError as exc:
            self.log(f"[ops-memory] skipped initial recipes bootstrap ({exc})")

    def _bind_spool_exclude_nodes(self) -> None:
        """Wire ``ops_memory.active_excluded_nodes`` into the configured spool executor."""
        if self.spool_executor is None:
            return
        setter = getattr(self.spool_executor, "set_exclude_nodes_fn", None)
        if callable(setter):
            if getattr(self.spool_executor, "exclude_nodes_fn", None) is None:
                setter(self.ops_memory.active_excluded_nodes)
        elif (
            hasattr(self.spool_executor, "exclude_nodes_fn")
            and getattr(self.spool_executor, "exclude_nodes_fn", None) is None
        ):
            self.spool_executor.exclude_nodes_fn = self.ops_memory.active_excluded_nodes

    def _default_site_id(self) -> str:
        if self.site_specs:
            return next(iter(self.site_specs))
        router = (
            getattr(self.spool_executor, "router", None)
            if self.spool_executor is not None
            else None
        )
        endpoints = getattr(router, "endpoints", None) if router is not None else None
        if isinstance(endpoints, Sequence) and endpoints:
            first_sid = str(getattr(endpoints[0], "site_id", "") or "").strip()
            if first_sid:
                return first_sid
        env_spec = self.task_spec.environment
        if env_spec is not None and env_spec.lease is not None:
            provider = str(env_spec.lease.provider or "").strip()
            if provider:
                return provider
        return "primary"

    def _dispatch_executor_incident(self, incident: Mapping[str, Any]) -> bool:
        if not self._executor_enabled() or self.orchestrator is None:
            return False
        return self.orchestrator.queue_executor_incident(incident)

    def _candidate_diff_files_for_task(self, target_task_id: str) -> tuple[str, ...]:
        if self.integrator is None or not target_task_id.strip():
            return ()
        tree = self.integrator.tree(target_task_id)
        if not tree.is_dir():
            return ()
        base_ref = (
            self.preflight_result.base_commit
            if self.preflight_result is not None and self.preflight_result.base_commit
            else self._current_head()
        )
        diff_range = f"{base_ref}..HEAD" if base_ref else "HEAD~1..HEAD"
        raw = _git_stdout(tree, "diff", "--name-only", diff_range)
        if not raw and base_ref:
            raw = _git_stdout(tree, "diff", "--name-only", "HEAD~1..HEAD")
        return tuple(line.strip() for line in raw.splitlines() if line.strip())

    @staticmethod
    def _extract_failure_stderr_tail(raw_res: Mapping[str, Any]) -> str:
        parts: list[str] = []
        for key in ("stderr_tail", "stderr", "detail", "error", "summary"):
            val = raw_res.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
        log_path_raw = str(raw_res.get("log_path") or "").strip()
        if log_path_raw and not any(raw_res.get(k) for k in ("stderr_tail", "stderr")):
            lp = Path(log_path_raw)
            if lp.is_file():
                try:
                    tail = lp.read_text(encoding="utf-8", errors="replace")[-1600:].strip()
                    if tail:
                        parts.append(tail)
                except OSError:
                    pass
        return "\n".join(parts)

    def _claim_ambiguous_incident_slot(
        self,
        *,
        kind: str,
        site_id: str,
        task_id: str,
        job_id: str,
    ) -> bool:
        """Deduplicate and rate-limit ambiguous diagnostic incidents to prevent Executor storms."""
        now = time.monotonic()
        with self._incident_dedupe_lock:
            if job_id:
                job_key = (kind, site_id, job_id)
                if job_key in self._ambiguous_incident_seen_jobs:
                    return False
            task_key = (kind, site_id, task_id)
            last_ts = self._ambiguous_incident_last_by_task.get(task_key)
            if (
                last_ts is not None
                and self.ambiguous_incident_cooldown_s > 0.0
                and (now - last_ts) < self.ambiguous_incident_cooldown_s
            ):
                return False
            if job_id:
                self._ambiguous_incident_seen_jobs.add((kind, site_id, job_id))
            self._ambiguous_incident_last_by_task[task_key] = now
            return True

    def _attribute_and_maybe_dispatch_infra_failure(
        self,
        *,
        task: PerfTask,
        default_stage: str,
        raw_res: Mapping[str, Any],
        job_rc: int | None = None,
        target_task_id: str = "",
        meta: Mapping[str, Any] | None = None,
        dispatch_ambiguous_incident: bool = False,
        incident_kind: str = "",
        incident_context: Mapping[str, Any] | None = None,
    ) -> FailureAttribution:
        raw_stage = (
            str(raw_res.get("stage_reached") or raw_res.get("stage") or default_stage)
            .strip()
            .lower()
        )
        eff_stage = raw_stage if raw_stage in VALID_EXECUTION_STAGES else default_stage
        if eff_stage not in VALID_EXECUTION_STAGES:
            eff_stage = "bench"

        eff_rc = job_rc
        if eff_rc is None:
            raw_rc = raw_res.get("rc")
            if raw_rc is not None and not isinstance(raw_rc, bool):
                try:
                    eff_rc = int(raw_rc)
                except (TypeError, ValueError):
                    eff_rc = None
        if eff_rc is None:
            eff_rc = 1

        stderr_tail = self._extract_failure_stderr_tail(raw_res)
        cand_id = target_task_id.strip() or task.ref.strip() or task.id
        candidate_diff_files = (
            self._candidate_diff_files_for_task(cand_id)
            if task.kind in ("optimize", "verify_and_land")
            else ()
        )
        logits_ok = raw_res.get("logits_ok") if isinstance(raw_res.get("logits_ok"), bool) else None
        recipe_drifted = bool(raw_res.get("recipe_drifted", False))
        raw_drop = raw_res.get("perf_drop_pct")
        perf_drop_pct = (
            float(raw_drop)
            if isinstance(raw_drop, (int, float)) and not isinstance(raw_drop, bool)
            else None
        )

        attribution = classify_failure_attribution(
            stage_reached=eff_stage,
            rc=eff_rc,
            stderr_tail=stderr_tail,
            candidate_diff_files=candidate_diff_files,
            logits_ok=logits_ok,
            recipe_drifted=recipe_drifted,
            perf_drop_pct=perf_drop_pct,
        )

        meta_map = meta if isinstance(meta, Mapping) else {}
        site_id = (
            str(
                raw_res.get("site_id") or meta_map.get("site_id") or self._default_site_id()
            ).strip()
            or "primary"
        )
        job_id = str(raw_res.get("job_id") or meta_map.get("job_id") or "").strip()
        log_path = str(raw_res.get("log_path") or meta_map.get("log_path") or "").strip()

        if (
            attribution.blame == "INFRA_FAULT"
            and attribution.recommended_action == "dispatch_executor"
        ):
            try:
                self.ops_memory.update_site_health(
                    site_id,
                    status="degraded",
                    reason=attribution.reason,
                    recent_failures=1,
                )
            except OSError:
                pass
            self._dispatch_executor_incident(
                {
                    "kind": "INFRA_FAULT",
                    "blame": attribution.blame,
                    "recommended_action": attribution.recommended_action,
                    "site_id": site_id,
                    "task_id": task.id,
                    "job_id": job_id,
                    "stage_reached": eff_stage,
                    "rc": eff_rc,
                    "reason": attribution.reason,
                    "stderr_tail": stderr_tail[:600],
                    **({"log_path": log_path} if log_path else {}),
                }
            )
            self.log(
                f"[tcb] attributed {task.id} failure to INFRA_FAULT (rc={eff_rc}, "
                f"stage={eff_stage}, site={site_id}); dispatched executor without deducting attempts"
            )
        elif attribution.blame == "AMBIGUOUS_NEED_AB" and recipe_drifted:
            self._dispatch_executor_incident(
                {
                    "kind": "NEED_AB_SANITY",
                    "blame": attribution.blame,
                    "recommended_action": attribution.recommended_action,
                    "site_id": site_id,
                    "task_id": task.id,
                    "job_id": job_id,
                    "stage_reached": eff_stage,
                    "rc": eff_rc,
                    "reason": attribution.reason,
                    "stderr_tail": stderr_tail[:600],
                    **({"log_path": log_path} if log_path else {}),
                }
            )
        elif attribution.blame == "AMBIGUOUS_NEED_AB" and dispatch_ambiguous_incident:
            eff_kind = incident_kind.strip() or "BENCH_OUTPUT_FAILURE"
            if self._claim_ambiguous_incident_slot(
                kind=eff_kind,
                site_id=site_id,
                task_id=task.id,
                job_id=job_id,
            ):
                ctx_extra = dict(incident_context) if isinstance(incident_context, Mapping) else {}
                extra_summary = str(ctx_extra.pop("diagnostic_summary", "") or "").strip()
                reason_text = (
                    f"{attribution.reason}; {extra_summary}"
                    if extra_summary
                    else attribution.reason
                )
                dispatched = self._dispatch_executor_incident(
                    {
                        "kind": eff_kind,
                        "blame": attribution.blame,
                        "recommended_action": "dispatch_executor",
                        "site_id": site_id,
                        "task_id": task.id,
                        "target_task_id": cand_id,
                        "job_id": job_id,
                        "stage_reached": eff_stage,
                        "rc": eff_rc,
                        "reason": reason_text,
                        "stderr_tail": stderr_tail[:600],
                        **({"log_path": log_path} if log_path else {}),
                        **ctx_extra,
                    }
                )
                if dispatched:
                    self.log(
                        f"[tcb] dispatched diagnostic executor incident ({eff_kind}) for "
                        f"{task.id} (job={job_id or 'unknown'}, rc={eff_rc}, site={site_id}, "
                        f"blame={attribution.blame})"
                    )
        return attribution

    def _observe_lease_tick_result(self, payload: Mapping[str, Any] | None) -> None:
        """Sync lease health events into ``ops_memory`` and dispatch Executor on infra faults."""
        if not isinstance(payload, Mapping) or not payload:
            return
        site_decisions = payload.get("site_decisions")
        items: list[Mapping[str, Any]]
        if (
            isinstance(site_decisions, Sequence)
            and not isinstance(site_decisions, (str, bytes))
            and site_decisions
        ):
            items = [it for it in site_decisions if isinstance(it, Mapping)]
        else:
            items = [payload]

        for item in items:
            act = str(item.get("action") or "").strip().upper()
            site_id = str(item.get("site_id") or self._default_site_id()).strip() or "primary"
            reason = str(item.get("reason") or "").strip()
            job_id = str(item.get("job_id") or "").strip()

            if act in ("MAINTENANCE_BLOCKED", "QUEUE_FAILOVER", "SITE_UNREACHABLE"):
                health_status = (
                    "maintenance_blocked"
                    if act == "MAINTENANCE_BLOCKED"
                    else ("queue_failover" if act == "QUEUE_FAILOVER" else "unreachable")
                )
                try:
                    self.ops_memory.update_site_health(
                        site_id,
                        status=health_status,
                        reason=reason or act.lower(),
                        recent_failures=1,
                    )
                except OSError:
                    pass
                self._dispatch_executor_incident(
                    {
                        "kind": act,
                        "blame": "INFRA_FAULT",
                        "site_id": site_id,
                        "job_id": job_id,
                        "reason": reason or f"lease tick reported {act}",
                        "pending_jobs": list(item.get("pending_jobs") or ()),
                    }
                )
            elif act == "PROVISIONED":
                try:
                    self.ops_memory.update_site_health(
                        site_id,
                        status="healthy",
                        reason=reason,
                        recent_failures=0,
                    )
                except OSError:
                    pass

            reclaimed_entries: list[Mapping[str, Any]] = []
            nested = item.get("reclaimed")
            if isinstance(nested, Sequence) and not isinstance(nested, (str, bytes)):
                reclaimed_entries.extend(rec for rec in nested if isinstance(rec, Mapping))
            elif act == "RECLAIMED":
                reclaimed_entries.append(item)

            for rec in reclaimed_entries:
                rec_reason = str(rec.get("reason") or reason).strip()
                is_stalled = bool(rec.get("stalled")) or ("stalled" in rec_reason.lower())
                if not is_stalled:
                    continue
                rec_site = str(rec.get("site_id") or site_id).strip() or "primary"
                rec_job = str(rec.get("job_id") or job_id).strip()
                try:
                    self.ops_memory.update_site_health(
                        rec_site,
                        status="degraded",
                        reason=rec_reason or "stalled lease reclaimed",
                        recent_failures=1,
                    )
                except OSError:
                    pass
                self._dispatch_executor_incident(
                    {
                        "kind": "STALLED_LEASE_RECLAIMED",
                        "blame": "INFRA_FAULT",
                        "site_id": rec_site,
                        "job_id": rec_job,
                        "reason": rec_reason or "stalled lease reclaimed",
                    }
                )

    def _collect_site_health_snapshot(self) -> dict[str, dict[str, Any]]:
        snapshot = self.ops_memory.all_site_health()
        router = (
            getattr(self.spool_executor, "router", None)
            if self.spool_executor is not None
            else None
        )
        endpoints = getattr(router, "endpoints", None) if router is not None else None
        if router is not None and isinstance(endpoints, Sequence):
            for ep in endpoints:
                sid = str(getattr(ep, "site_id", "") or "").strip()
                if not sid:
                    continue
                cached = router.cached_snapshot(sid) if hasattr(router, "cached_snapshot") else None
                entry = dict(snapshot.get(sid) or {"site_id": sid})
                if cached is not None:
                    if getattr(cached, "maintenance_blocked", False):
                        entry["status"] = "maintenance_blocked"
                    elif not getattr(cached, "healthy", True):
                        entry["status"] = "unhealthy"
                    else:
                        entry.setdefault("status", "healthy")
                    detail = str(getattr(cached, "detail", "") or "").strip()
                    if detail and not entry.get("reason"):
                        entry["reason"] = detail
                else:
                    entry.setdefault("status", "unknown")
                snapshot[sid] = entry
        return snapshot

    @classmethod
    def _sanitize_recipe_override_params(cls, raw: Mapping[str, Any]) -> dict[str, Any]:
        cleaned: dict[str, Any] = {}
        for key, val in raw.items():
            key_str = str(key).strip()
            if not key_str or key_str.lower() in _FORBIDDEN_RECIPE_OVERRIDE_KEYS:
                continue
            if isinstance(val, Mapping):
                nested = cls._sanitize_recipe_override_params(val)
                if nested:
                    cleaned[key_str] = nested
            else:
                cleaned[key_str] = copy.deepcopy(val)
        return cleaned

    def _apply_executor_ops_actions(
        self,
        payload: Mapping[str, Any],
        *,
        fallback_site: str,
    ) -> dict[str, int]:
        """Apply strictly whitelisted Executor ops actions to ``ops_memory`` and site router."""
        counts = {
            "bad_nodes": 0,
            "env_quirks": 0,
            "site_cooldowns": 0,
            "recipe_overrides": 0,
            "rebound_jobs": 0,
        }
        summary = str(payload.get("summary") or "").strip()

        for entry in payload.get("bad_nodes") or ():
            if isinstance(entry, str):
                node_name = entry.strip()
                site_id = fallback_site
                reason = summary or "quarantined by executor"
                ttl_s = DEFAULT_BAD_NODE_TTL_S
            elif isinstance(entry, Mapping):
                node_name = str(entry.get("node_name") or entry.get("node") or "").strip()
                site_id = (
                    str(entry.get("site_id") or entry.get("site") or fallback_site).strip()
                    or fallback_site
                )
                reason = str(entry.get("reason") or summary or "quarantined by executor").strip()
                raw_ttl = entry.get("ttl_s")
                ttl_s = (
                    float(raw_ttl)
                    if isinstance(raw_ttl, (int, float))
                    and not isinstance(raw_ttl, bool)
                    and float(raw_ttl) > 0.0
                    else DEFAULT_BAD_NODE_TTL_S
                )
            else:
                continue
            if node_name:
                self.ops_memory.quarantine_node(
                    site_id,
                    node_name,
                    reason=reason,
                    ttl_s=ttl_s,
                )
                counts["bad_nodes"] += 1

        for entry in payload.get("env_quirks") or ():
            if not isinstance(entry, Mapping):
                continue
            site_id = (
                str(entry.get("site_id") or entry.get("site") or fallback_site).strip()
                or fallback_site
            )
            key = str(entry.get("key") or entry.get("id") or entry.get("name") or "").strip()
            if not key:
                continue
            symptom = str(entry.get("symptom") or summary or "cluster quirk").strip()
            mitigation = str(
                entry.get("mitigation") or entry.get("fix") or summary or "applied mitigation"
            ).strip()
            raw_patch = entry.get("env_patch") or entry.get("env")
            env_patch: dict[str, str] | None = None
            if isinstance(raw_patch, Mapping):
                env_patch = {
                    str(k).strip(): str(v)
                    for k, v in raw_patch.items()
                    if str(k).strip()
                    and str(k).strip().lower() not in _FORBIDDEN_RECIPE_OVERRIDE_KEYS
                }
            self.ops_memory.record_quirk(
                site_id,
                key,
                symptom=symptom,
                mitigation=mitigation,
                env_patch=env_patch,
            )
            counts["env_quirks"] += 1

        router = (
            getattr(self.spool_executor, "router", None)
            if self.spool_executor is not None
            else None
        )
        raw_cooldowns = payload.get("site_cooldowns")
        if isinstance(raw_cooldowns, Mapping):
            for site_key, cd_val in raw_cooldowns.items():
                site_id = str(site_key).strip()
                if not site_id:
                    continue
                if isinstance(cd_val, Mapping):
                    raw_ttl = cd_val.get("ttl_s", cd_val.get("seconds"))
                    ttl_s = (
                        float(raw_ttl)
                        if isinstance(raw_ttl, (int, float))
                        and not isinstance(raw_ttl, bool)
                        and float(raw_ttl) > 0.0
                        else _DEFAULT_SITE_COOLDOWN_TTL_S
                    )
                    reason = str(cd_val.get("reason") or summary or "executor cooldown").strip()
                elif isinstance(cd_val, (int, float)) and not isinstance(cd_val, bool):
                    ttl_s = max(1.0, float(cd_val))
                    reason = summary or "executor cooldown"
                else:
                    continue
                self.ops_memory.update_site_health(
                    site_id,
                    status="cooldown",
                    reason=reason,
                    recent_failures=1,
                )
                if router is not None and callable(getattr(router, "mark_site_unavailable", None)):
                    try:
                        router.mark_site_unavailable(site_id, reason=reason, ttl_s=ttl_s)
                    except KeyError:
                        self.log(
                            f"[executor] site_cooldown target {site_id!r} not in site router; "
                            "recorded in ops_memory only"
                        )
                counts["site_cooldowns"] += 1

        raw_overrides = payload.get("recipe_overrides")
        if isinstance(raw_overrides, Mapping) and raw_overrides:
            override_items: list[tuple[str, Mapping[str, Any]]] = []
            if (
                isinstance(raw_overrides.get("recipe_id"), str)
                and raw_overrides["recipe_id"].strip()
            ):
                override_items.append((raw_overrides["recipe_id"].strip(), raw_overrides))
            else:
                for rid_raw, spec_val in raw_overrides.items():
                    rid = str(rid_raw).strip()
                    if rid and isinstance(spec_val, Mapping):
                        override_items.append((rid, spec_val))
            for rid, spec_val in override_items:
                existing = self.ops_memory.get_recipe(rid)
                mode = str(
                    spec_val.get("mode")
                    or (existing.mode if existing is not None else "")
                    or "ops_override"
                ).strip()
                desc = str(
                    spec_val.get("description")
                    or (existing.description if existing is not None else "")
                    or summary
                    or f"Executor override for {rid}"
                ).strip()
                raw_topos = spec_val.get("supported_topologies")
                topos = (
                    tuple(str(t).strip() for t in raw_topos if str(t).strip())
                    if isinstance(raw_topos, Sequence) and not isinstance(raw_topos, (str, bytes))
                    else (existing.supported_topologies if existing is not None else ())
                )
                raw_guar = spec_val.get("guarantees")
                guarantees = (
                    tuple(str(g).strip() for g in raw_guar if str(g).strip())
                    if isinstance(raw_guar, Sequence) and not isinstance(raw_guar, (str, bytes))
                    else (existing.guarantees if existing is not None else ())
                )
                if isinstance(spec_val.get("parameters"), Mapping):
                    raw_params = dict(spec_val["parameters"])
                else:
                    raw_params = {
                        k: v
                        for k, v in spec_val.items()
                        if str(k)
                        not in (
                            "recipe_id",
                            "mode",
                            "description",
                            "supported_topologies",
                            "guarantees",
                            "verified_site",
                        )
                    }
                safe_params = self._sanitize_recipe_override_params(raw_params)
                verified_site = str(spec_val.get("verified_site") or fallback_site).strip()
                self.ops_memory.record_recipe(
                    rid,
                    mode=mode,
                    description=desc,
                    supported_topologies=topos,
                    guarantees=guarantees,
                    parameters=safe_params,
                    verified_site=verified_site,
                )
                counts["recipe_overrides"] += 1

        raw_rebound = payload.get("rebound_jobs")
        if isinstance(raw_rebound, Mapping):
            rebind_fn = (
                getattr(self.spool_executor, "rebind_job", None)
                if self.spool_executor is not None
                else None
            )
            for raw_tid, raw_job in raw_rebound.items():
                tid = str(raw_tid).strip()
                if not tid or not isinstance(raw_job, Mapping):
                    continue
                new_job_id = str(raw_job.get("job_id") or "").strip()
                new_watch = str(raw_job.get("watch_path") or "").strip()
                if not new_job_id or not new_watch:
                    continue
                new_spool = str(raw_job.get("spool") or "").strip() or str(Path(new_watch).parent)
                new_site = str(raw_job.get("site_id") or "").strip()
                new_slurm = str(raw_job.get("slurm_job_id") or "").strip()
                new_out = str(raw_job.get("out_dir") or "").strip()
                new_token = str(raw_job.get("token") or "").strip()

                saved = self._read_async_job(tid)
                old_job_id = str((saved or {}).get("job_id") or "").strip()
                resolved_token = new_token
                if saved is not None:
                    meta = dict(saved.get("meta") or {})
                    old_watch = str(meta.get("watch_path") or "").strip()
                    ej_path_raw = str(meta.get("executor_job_path") or "").strip()
                    job_changed = bool(
                        (old_job_id and old_job_id != new_job_id)
                        or (old_watch and new_watch and old_watch != new_watch)
                    )
                    old_token = str(meta.get("token") or "").strip()
                    if not resolved_token and job_changed:
                        cand_fn = getattr(self.spool_executor, "_candidate_local_paths", None)
                        watch_candidates: Sequence[str | Path] = (
                            cand_fn(new_watch, site_id=new_site or str(meta.get("site_id") or ""))
                            if callable(cand_fn)
                            else (new_watch,)
                        )
                        resolved_token = discover_job_token(
                            new_job_id,
                            watch_paths=watch_candidates,
                            executor_job_path=ej_path_raw,
                            ignore_token=old_token,
                        )
                    meta["job_id"] = new_job_id
                    meta["watch_path"] = new_watch
                    meta["spool"] = new_spool
                    if new_site:
                        meta["site_id"] = new_site
                    if new_slurm:
                        meta["slurm_job_id"] = new_slurm
                    if new_out:
                        meta["out_dir"] = new_out
                    if resolved_token:
                        meta["token"] = resolved_token
                    elif job_changed:
                        meta["token"] = ""
                    meta["submitted_at"] = utc_now()
                    self._write_async_job(
                        tid,
                        phase=str(saved.get("phase") or "dev_job"),
                        job_id=new_job_id,
                        spool=new_spool,
                        meta=meta,
                        context=saved.get("context")
                        if isinstance(saved.get("context"), Mapping)
                        else None,
                    )
                    if ej_path_raw:
                        try:
                            ExecutorJobHandle(
                                job_id=new_job_id,
                                watch_path=new_watch,
                                out_dir=str(meta.get("out_dir") or ""),
                                site_id=str(meta.get("site_id") or ""),
                                slurm_job_id=str(meta.get("slurm_job_id") or ""),
                                exec_recipe_id=str(meta.get("exec_recipe_id") or ""),
                                exec_recipe_sha1=str(meta.get("exec_recipe_sha1") or ""),
                                token=str(meta.get("token") or ""),
                                spool=new_spool,
                            ).write_json(ej_path_raw)
                        except (OSError, ValueError):
                            pass
                if callable(rebind_fn):
                    rebind_payload: dict[str, Any] = {
                        "job_id": new_job_id,
                        "watch_path": new_watch,
                        "spool": new_spool,
                        "site_id": new_site,
                        "slurm_job_id": new_slurm,
                        "out_dir": new_out,
                    }
                    if saved is not None:
                        rebind_payload["token"] = str(meta.get("token") or "")
                    elif resolved_token:
                        rebind_payload["token"] = resolved_token
                    try:
                        rebind_fn(old_job_id, rebind_payload)
                    except Exception:
                        pass
                counts["rebound_jobs"] += 1

        return counts

    def _collect_cluster_skills(self) -> tuple[str, ...]:
        """Collect deduplicated cluster access skill names declared across task & site specs."""
        skills: list[str] = []
        seen: set[str] = set()
        specs_to_check: list[Any] = [self.task_spec, *self.site_specs.values()]
        for spec in specs_to_check:
            env = getattr(spec, "environment", None)
            access = getattr(env, "access", None) if env is not None else None
            if access is None and isinstance(spec, Mapping):
                raw_env = spec.get("environment")
                if isinstance(raw_env, Mapping):
                    access = raw_env.get("access")
            skill = str(_access_attr(access, "skill", "") or "").strip()
            if skill and skill not in seen:
                seen.add(skill)
                skills.append(skill)
        return tuple(skills)

    def _try_recover_executor_job_handle(
        self,
        request: RunRequest,
        *,
        min_mtime: float | None = None,
    ) -> ExecutorJobHandle | None:
        """Recover a fresh, matching ``ExecutorJobHandle`` from ``request.executor_job_path``."""
        if not request.executor_job_path:
            return None
        ej_path = Path(request.executor_job_path)
        if not ej_path.is_file():
            return None
        if min_mtime is not None:
            try:
                if ej_path.stat().st_mtime < (min_mtime - 0.05):
                    return None
            except OSError:
                return None
        loaded = read_json(ej_path)
        if not isinstance(loaded, Mapping):
            return None
        raw_req_id = str(loaded.get("request_id") or "").strip()
        if raw_req_id and request.request_id and raw_req_id != request.request_id:
            return None
        raw_job_id = loaded.get("job_id")
        raw_watch_path = loaded.get("watch_path")
        if (
            raw_job_id is None
            or isinstance(raw_job_id, bool)
            or not str(raw_job_id).strip()
            or not isinstance(raw_watch_path, str)
            or not raw_watch_path.strip()
        ):
            return None
        job_id_str = str(raw_job_id).strip()
        req_id_str = str(request.request_id or "").strip()
        if req_id_str and job_id_str != req_id_str:
            req_m = re.match(r"^(.*)-([0-9a-f]{8})$", req_id_str)
            job_m = re.match(r"^(.*)-([0-9a-f]{8})$", job_id_str)
            if req_m and job_m and req_m.group(1) == job_m.group(1):
                return None
        if min_mtime is not None:
            try:
                wp = Path(raw_watch_path.strip())
                if wp.is_file() and wp.stat().st_mtime < (min_mtime - 0.05):
                    return None
            except OSError:
                pass
        try:
            handle = ExecutorJobHandle.from_dict(loaded)
        except (KeyError, TypeError, ValueError):
            return None
        if not handle.out_dir and request.out_dir:
            handle = replace(handle, out_dir=request.out_dir)
            handle.write_json(ej_path)
        return handle

    def _dispatch_run_request_via_executor(self, request: RunRequest) -> ExecutorJobHandle:
        """Dispatch an immutable ``RunRequest`` through the reserved ``Executor`` agent role."""
        if not self._executor_enabled():
            raise RuntimeError("Executor role is disabled; cannot dispatch RunRequest")
        agent = self.role_agents.get(EXECUTOR_ROLE)
        if agent is None:
            raise RuntimeError("Executor role agent configuration is missing")

        with self._executor_exec_lock:
            with self._executor_turn_lock:
                self._executor_seq += 1
                seq = self._executor_seq

            system_prompt = self.system_prompts.get(EXECUTOR_ROLE)
            if not system_prompt:
                system_prompt = render_role_system_prompt(
                    EXECUTOR_ROLE,
                    self.task_spec,
                    self.workspace,
                    host_facts_path=self.workspace / HOST_FACTS_FILENAME,
                    max_attempts=self.max_attempts,
                )
                self.system_prompts[EXECUTOR_ROLE] = system_prompt

            decision_path, dispatch_path = allocate_decision_path(
                self.workspace,
                EXECUTOR_ROLE,
                EXECUTOR_ROLE,
                attempt=seq,
            )
            req_path = (Path(request.out_dir) / RUN_REQUEST_FILENAME) if request.out_dir else None
            site_health = self._collect_site_health_snapshot()
            prompt = build_executor_prompt(
                workspace=self.workspace,
                decision_path=decision_path,
                mode="dispatch",
                ops_memory=self.ops_memory,
                ops_memory_summary=self.ops_memory.format_summary(),
                site_health=site_health,
                run_request=request,
                run_request_path=req_path,
                site_config_paths=self.site_config_paths or request.site_config_paths,
                cluster_skills=self._collect_cluster_skills(),
                reference_recipes_dir=self.reference_recipes_dir
                or request.reference_recipes_dir
                or None,
            )

            if request.executor_job_path:
                try:
                    Path(request.executor_job_path).unlink(missing_ok=True)
                except OSError:
                    pass
            dispatch_started_at = time.time()
            try:
                self.turn_executor.run(
                    TurnRequest(
                        role=EXECUTOR_ROLE,
                        task_id=EXECUTOR_ROLE,
                        task_kind=EXECUTOR_ROLE,
                        what=f"executor dispatch {request.phase}:{request.task_id} (turn {seq})",
                        prompt=prompt,
                        system_prompt=system_prompt,
                        backend=agent.backend,
                        model=agent.model,
                        reasoning_effort=agent.reasoning_effort,
                        extra_mcp_servers=agent.extra_mcp_servers,
                        cwd=self.workspace,
                        decision_file=decision_path,
                        dispatch_file=dispatch_path,
                        attempt=seq,
                        priority=Priority.CRITICAL,
                        timeout_s=self.executor_dispatch_timeout_s,
                    )
                )
            except TurnTimeout as exc:
                recovered = self._try_recover_executor_job_handle(
                    request, min_mtime=dispatch_started_at
                )
                if recovered is not None:
                    self.log(
                        f"[executor] dispatch turn {seq} timed out after "
                        f"{self.executor_dispatch_timeout_s:g}s for {request.request_id}, "
                        f"but recovered valid executor_job.json "
                        f"(job_id={recovered.job_id}, watch={recovered.watch_path}); adopting job"
                    )
                    try:
                        append_campaign_milestone(
                            self.workspace,
                            "EXECUTOR_JOB_SUBMITTED",
                            reason="adopted valid executor_job.json after dispatch turn timeout",
                            task_id=request.task_id,
                            extra={
                                "request_id": request.request_id,
                                "phase": request.phase,
                                "job_id": recovered.job_id,
                                "site_id": recovered.site_id,
                                "slurm_job_id": recovered.slurm_job_id,
                                "watch_path": recovered.watch_path,
                                "recovered_after_timeout": True,
                            },
                        )
                    except OSError:
                        pass
                    return recovered
                self.log(
                    f"[executor] WARNING: dispatch turn {seq} timed out after "
                    f"{self.executor_dispatch_timeout_s:g}s for {request.request_id} "
                    f"with no valid executor_job.json ({exc})"
                )
                raise RuntimeError(
                    f"executor dispatch timed out after {self.executor_dispatch_timeout_s:g}s "
                    f"for request {request.request_id}: {exc}"
                ) from exc

            try:
                payload = read_and_validate_decision(
                    EXECUTOR_ROLE,
                    decision_path,
                    dispatch_path,
                    strict=True,
                )
            except DecisionValidationError as exc:
                raw_decision_name = ""
                try:
                    raw_dec = yaml.safe_load(decision_path.read_text(encoding="utf-8"))
                    if isinstance(raw_dec, Mapping):
                        raw_decision_name = str(raw_dec.get("decision") or "").strip()
                except Exception:
                    raw_decision_name = ""
                if raw_decision_name != "INFRA_ESCALATE":
                    recovered = self._try_recover_executor_job_handle(
                        request, min_mtime=dispatch_started_at
                    )
                    if recovered is not None:
                        mark_decision_consumed(decision_path)
                        self.log(
                            f"[executor] dispatch turn {seq} wrote invalid decision for "
                            f"{request.request_id} ({exc}), but recovered valid executor_job.json "
                            f"(job_id={recovered.job_id}, watch={recovered.watch_path}); "
                            "adopting submitted job"
                        )
                        try:
                            append_campaign_milestone(
                                self.workspace,
                                "EXECUTOR_JOB_SUBMITTED",
                                reason=(
                                    "adopted valid executor_job.json after executor decision "
                                    "validation error"
                                ),
                                task_id=request.task_id,
                                extra={
                                    "request_id": request.request_id,
                                    "phase": request.phase,
                                    "job_id": recovered.job_id,
                                    "site_id": recovered.site_id,
                                    "slurm_job_id": recovered.slurm_job_id,
                                    "watch_path": recovered.watch_path,
                                    "recovered_after_decision_validation_error": True,
                                },
                            )
                        except OSError:
                            pass
                        return recovered
                raise ExecutorDispatchError(
                    f"executor wrote invalid decision at {decision_path} "
                    f"for request {request.request_id}: {exc}"
                ) from exc
            if payload is None:
                raise ExecutorDispatchError(
                    f"executor wrote no fresh decision file at {decision_path} "
                    f"for request {request.request_id}"
                )
            mark_decision_consumed(decision_path)

            decision = str(payload["decision"])
            summary = str(payload["summary"])
            site_id = str(payload.get("site_id") or "").strip()
            fallback_site = site_id or self._default_site_id()

            if decision == "JOB_SUBMITTED":
                if any(payload.get(k) for k in ("bad_nodes", "env_quirks", "site_cooldowns")):
                    applied = self._apply_executor_ops_actions(payload, fallback_site=fallback_site)
                    self.log(f"[executor] persisted ops updates on JOB_SUBMITTED ({applied})")

                file_handle: dict[str, Any] = {}
                if request.executor_job_path:
                    ej_path = Path(request.executor_job_path)
                    if ej_path.is_file():
                        loaded = read_json(ej_path)
                        if isinstance(loaded, Mapping):
                            file_handle = dict(loaded)

                handle = ExecutorJobHandle(
                    job_id=str(payload["job_id"]),
                    watch_path=str(payload["watch_path"]),
                    out_dir=str(
                        payload.get("out_dir") or file_handle.get("out_dir") or request.out_dir
                    ),
                    site_id=site_id or str(file_handle.get("site_id") or ""),
                    slurm_job_id=str(
                        payload.get("slurm_job_id") or file_handle.get("slurm_job_id") or ""
                    ),
                    exec_recipe_id=str(
                        payload.get("exec_recipe_id") or file_handle.get("exec_recipe_id") or ""
                    ),
                    exec_recipe_sha1=str(
                        payload.get("exec_recipe_sha1") or file_handle.get("exec_recipe_sha1") or ""
                    ),
                    token=str(payload.get("token") or file_handle.get("token") or ""),
                    spool=str(payload.get("spool") or file_handle.get("spool") or ""),
                )
                if request.executor_job_path:
                    handle.write_json(request.executor_job_path)
                self.log(
                    f"[executor] JOB_SUBMITTED request={request.request_id} "
                    f"job_id={handle.job_id} site={handle.site_id or 'default'} "
                    f"watch={handle.watch_path}: {summary}"
                )
                try:
                    append_campaign_milestone(
                        self.workspace,
                        "EXECUTOR_JOB_SUBMITTED",
                        reason=summary,
                        task_id=request.task_id,
                        extra={
                            "request_id": request.request_id,
                            "phase": request.phase,
                            "job_id": handle.job_id,
                            "site_id": handle.site_id,
                            "slurm_job_id": handle.slurm_job_id,
                            "watch_path": handle.watch_path,
                        },
                    )
                except OSError:
                    pass
                return handle

            if decision == "OPS_ACTION_APPLIED":
                self._apply_executor_ops_actions(payload, fallback_site=fallback_site)
            elif decision == "INFRA_ESCALATE":
                blocker = str(payload.get("blocker") or summary).strip()
                esc_record = {
                    "at": utc_now(),
                    "decision": decision,
                    "blocker": blocker,
                    "summary": summary,
                    "request_id": request.request_id,
                    "task_id": request.task_id,
                }
                try:
                    self.ops_memory.ops_dir.mkdir(parents=True, exist_ok=True)
                    esc_path = self.ops_memory.ops_dir / ESCALATIONS_FILENAME
                    with esc_path.open("a", encoding="utf-8") as handle_fp:
                        handle_fp.write(
                            json.dumps(esc_record, sort_keys=True, ensure_ascii=False) + "\n"
                        )
                        handle_fp.flush()
                except OSError:
                    pass
                try:
                    append_campaign_milestone(
                        self.workspace,
                        "EXECUTOR_INFRA_ESCALATE",
                        reason=blocker,
                        task_id=request.task_id,
                        extra={"request_id": request.request_id, "summary": summary},
                    )
                except OSError:
                    pass
                raise RuntimeError(
                    f"executor escalated dispatch for {request.request_id}: {blocker}"
                )
            raise RuntimeError(
                f"executor returned unexpected decision {decision!r} instead of JOB_SUBMITTED "
                f"for {request.request_id}: {summary}"
            )

    def _run_executor_turn(
        self,
        incidents: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any] | None:
        """Run one TCB-isolated Executor ops turn in its dedicated reserved slot."""
        if not self._executor_enabled():
            return None
        agent = self.role_agents.get(EXECUTOR_ROLE)
        if agent is None:
            return None

        allowed_incident_keys = (
            "kind",
            "blame",
            "recommended_action",
            "site_id",
            "site",
            "task_id",
            "job_id",
            "spool",
            "watch_path",
            "out_dir",
            "slurm_job_id",
            "request_path",
            "executor_job_path",
            "state",
            "waited_s",
            "idle_for_s",
            "stage_reached",
            "stage",
            "rc",
            "reason",
            "detail",
            "stderr_tail",
            "log_path",
            "pending_jobs",
            "queued_at",
        )
        sanitized_incidents: list[dict[str, Any]] = []
        incident_task_ids: set[str] = set()
        fallback_site = ""
        for raw_inc in incidents:
            if not isinstance(raw_inc, Mapping):
                continue
            item = {k: copy.deepcopy(raw_inc[k]) for k in allowed_incident_keys if k in raw_inc}
            if not item:
                continue
            sanitized_incidents.append(item)
            tid = str(item.get("task_id") or "").strip()
            if tid:
                incident_task_ids.add(tid)
            if not fallback_site:
                cand_site = str(item.get("site_id") or item.get("site") or "").strip()
                if cand_site:
                    fallback_site = cand_site
        if not sanitized_incidents:
            return None
        fallback_site = fallback_site or self._default_site_id()

        with self._executor_exec_lock:
            with self._executor_turn_lock:
                self._executor_seq += 1
                seq = self._executor_seq

            system_prompt = self.system_prompts.get(EXECUTOR_ROLE)
            if not system_prompt:
                system_prompt = render_role_system_prompt(
                    EXECUTOR_ROLE,
                    self.task_spec,
                    self.workspace,
                    host_facts_path=self.workspace / HOST_FACTS_FILENAME,
                    max_attempts=self.max_attempts,
                )
                self.system_prompts[EXECUTOR_ROLE] = system_prompt

            decision_path, dispatch_path = allocate_decision_path(
                self.workspace,
                EXECUTOR_ROLE,
                EXECUTOR_ROLE,
                attempt=seq,
            )

            # Build strictly structured blocked-task metadata (no Planner/Optimizer free text).
            impacted_tasks: list[dict[str, Any]] = []
            if self.orchestrator is not None:
                try:
                    for t in list(self.orchestrator.graph.tasks):
                        if t.status == "waiting_job" or t.id in incident_task_ids:
                            task_rec: dict[str, Any] = {
                                "task_id": t.id,
                                "kind": t.kind,
                                "status": t.status,
                                "pool": t.pool,
                                "gpus": t.gpus,
                                "reason": (
                                    f"waiting_job={t.waiting_job_id}"
                                    if t.waiting_job_id
                                    else "impacted_by_infra_incident"
                                ),
                            }
                            if t.waiting_watch_path:
                                task_rec["watch_path"] = t.waiting_watch_path
                            if t.waiting_site_id:
                                task_rec["site_id"] = t.waiting_site_id
                            if t.waiting_since:
                                task_rec["waiting_since"] = t.waiting_since
                            impacted_tasks.append(task_rec)
                except Exception:
                    pass

            site_health = self._collect_site_health_snapshot()
            prompt = build_executor_prompt(
                workspace=self.workspace,
                decision_path=decision_path,
                mode="incident",
                ops_memory=self.ops_memory,
                ops_memory_summary=self.ops_memory.format_summary(),
                incidents=sanitized_incidents,
                blocked_tasks=impacted_tasks,
                site_health=site_health,
                site_config_paths=self.site_config_paths,
                cluster_skills=self._collect_cluster_skills(),
                reference_recipes_dir=self.reference_recipes_dir or None,
            )

            try:
                self.turn_executor.run(
                    TurnRequest(
                        role=EXECUTOR_ROLE,
                        task_id=EXECUTOR_ROLE,
                        task_kind=EXECUTOR_ROLE,
                        what=f"executor ops turn {seq} ({len(sanitized_incidents)} incident(s))",
                        prompt=prompt,
                        system_prompt=system_prompt,
                        backend=agent.backend,
                        model=agent.model,
                        reasoning_effort=agent.reasoning_effort,
                        extra_mcp_servers=agent.extra_mcp_servers,
                        cwd=self.workspace,
                        decision_file=decision_path,
                        dispatch_file=dispatch_path,
                        attempt=seq,
                        priority=Priority.CRITICAL,
                        timeout_s=self.executor_incident_timeout_s,
                    )
                )
            except TurnTimeout as exc:
                self.log(
                    f"[executor] WARNING: incident ops turn {seq} timed out after "
                    f"{self.executor_incident_timeout_s:g}s ({exc}); skipping turn safely"
                )
                return None

            try:
                payload = read_and_validate_decision(
                    EXECUTOR_ROLE,
                    decision_path,
                    dispatch_path,
                    strict=True,
                )
            except DecisionValidationError as exc:
                self.log(f"[executor] rejected invalid executor decision: {exc}")
                return None
            if payload is None:
                self.log(f"[executor] wrote no fresh decision file at {decision_path}")
                return None
            mark_decision_consumed(decision_path)

            decision = str(payload["decision"])
            summary = str(payload["summary"])
            if decision == "OPS_ACTION_APPLIED":
                applied = self._apply_executor_ops_actions(payload, fallback_site=fallback_site)
                self.log(f"[executor] OPS_ACTION_APPLIED ({applied}): {summary}")
                try:
                    append_campaign_milestone(
                        self.workspace,
                        "EXECUTOR_OPS_ACTION_APPLIED",
                        reason=summary,
                        extra={"applied": applied, "incidents": len(sanitized_incidents)},
                    )
                except OSError:
                    pass
            elif decision == "NEED_AB_SANITY":
                self.log(
                    f"[executor] NEED_AB_SANITY (site={payload.get('site_id', '')}, "
                    f"recipe={payload.get('recipe_id', '')}, "
                    f"target={payload.get('target_task_id', '')}): {summary}"
                )
                try:
                    append_campaign_milestone(
                        self.workspace,
                        "EXECUTOR_NEED_AB_SANITY",
                        reason=summary,
                        task_id=str(payload.get("target_task_id") or ""),
                        extra={
                            "site_id": str(payload.get("site_id") or fallback_site),
                            "recipe_id": str(payload.get("recipe_id") or ""),
                        },
                    )
                except OSError:
                    pass
            elif decision == "INFRA_RESOLVED":
                self.log(f"[executor] INFRA_RESOLVED: {summary}")
                try:
                    append_campaign_milestone(
                        self.workspace,
                        "EXECUTOR_INFRA_RESOLVED",
                        reason=summary,
                    )
                except OSError:
                    pass
            elif decision == "INFRA_ESCALATE":
                blocker = str(payload.get("blocker") or summary).strip()
                self.log(f"[executor] INFRA_ESCALATE: {blocker}")
                esc_record = {
                    "at": utc_now(),
                    "decision": decision,
                    "blocker": blocker,
                    "summary": summary,
                    "incidents": sanitized_incidents,
                }
                try:
                    self.ops_memory.ops_dir.mkdir(parents=True, exist_ok=True)
                    esc_path = self.ops_memory.ops_dir / ESCALATIONS_FILENAME
                    with esc_path.open("a", encoding="utf-8") as handle:
                        handle.write(
                            json.dumps(esc_record, sort_keys=True, ensure_ascii=False) + "\n"
                        )
                        handle.flush()
                except OSError:
                    pass
                try:
                    append_campaign_milestone(
                        self.workspace,
                        "EXECUTOR_INFRA_ESCALATE",
                        reason=blocker,
                        extra={"summary": summary},
                    )
                except OSError:
                    pass

            return payload

    def _maybe_gc_terminal_worktree(self, task: PerfTask, outcome: WorkerOutcome) -> None:
        """Archive refs/patches and remove worktrees when tasks reach terminal state."""
        if not self.enable_worktree_gc:
            return
        if task.status not in ("done", "failed", "abandoned"):
            return

        worktrees_root = self.workspace / WORKTREES_DIRNAME
        if not worktrees_root.is_dir():
            return

        integrated_map = read_json(worktrees_root / INTEGRATED_FILENAME) or {}
        candidate_ids: list[str] = []

        own_wt = worktrees_root / task.id
        if own_wt.exists() and not own_wt.is_symlink():
            if task.status == "done":
                is_integrated = bool(outcome.landed or task.id in integrated_map)
                if is_integrated and not self._has_downstream_verify_task(task.id):
                    candidate_ids.append(task.id)
            else:
                candidate_ids.append(task.id)

        if task.kind == "verify_and_land" and task.status == "done" and outcome.landed:
            target_id = (task.ref or (task.depends_on[0] if task.depends_on else "")).strip()
            if target_id and target_id not in candidate_ids:
                target_wt = worktrees_root / target_id
                if (
                    target_wt.exists()
                    and not target_wt.is_symlink()
                    and not self._has_downstream_verify_task(target_id)
                ):
                    candidate_ids.append(target_id)

        if not candidate_ids:
            return

        try:
            report = gc_terminal_worktrees(
                self.workspace,
                self.repo_path,
                task_ids=candidate_ids,
            )
        except Exception as exc:
            self.log(f"[worktree-gc] auto GC failed for {candidate_ids} (ignored): {exc}")
            return
        if report.removed:
            self.log(
                f"[worktree-gc] archived & removed terminal worktree(s): "
                f"{', '.join(report.removed)} (refs={len(report.archived_refs)}, "
                f"patches={len(report.patch_paths)})"
            )
        if report.errors:
            self.log(f"[worktree-gc] warnings for {candidate_ids}: {'; '.join(report.errors)}")

    # ------------------------------------------------------------ heartbeats
    def _write_heartbeat(self) -> None:
        write_json_atomic(
            self.workspace / DISPATCH_DIRNAME / HEARTBEAT_FILENAME,
            {
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "at": time.time(),
                "utc": utc_now(),
            },
        )

    def _write_exit(self, verdict: str) -> None:
        write_json_atomic(
            self.workspace / DISPATCH_DIRNAME / EXIT_FILENAME,
            {
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "at": time.time(),
                "utc": utc_now(),
                "verdict": verdict,
            },
        )

    # ------------------------------------------------------------- preflight
    def _prepare_runner(self) -> RunnerManifest:
        runner_dir = self.workspace / RUNNER_DIRNAME
        manifest_path = self.workspace / RUNNER_MANIFEST_FILENAME

        if self._runner_bootstrap is not None:
            manifest = self._runner_bootstrap(self.task_spec, self.workspace)
            if not manifest_path.is_file():
                manifest.save(manifest_path)
            return manifest

        if manifest_path.is_file() and runner_dir.is_dir():
            saved = RunnerManifest.load(manifest_path)
            check = check_adapter_unchanged(runner_dir, saved)
            if not check.unchanged:
                raise RunnerValidationError(check.reason)
            return saved

        if not runner_dir.is_dir():
            _scaffold_default_runner_scripts(runner_dir, self.task_spec)
            self.log(f"[preflight] materialized default runner adapter scripts under {runner_dir}")

        return bootstrap_runner_manifest(
            runner_dir,
            manifest_path=manifest_path,
            notes=f"frozen for harness={self.task_spec.scenario.harness}",
        )

    def _run_environment_access_preflight(self) -> Any | None:
        """Verify cluster connectivity/auth declared in ``environment.access`` before spending tokens."""
        if self.skip_access_check:
            return None
        access_spec: Any | None = None
        if self.task_spec.environment is not None:
            access_spec = getattr(self.task_spec.environment, "access", None)
        if access_spec is None and isinstance(self.task_spec.raw, Mapping):
            raw_env = self.task_spec.raw.get("environment")
            if isinstance(raw_env, Mapping):
                access_spec = raw_env.get("access")

        primary_res: Any | None = None
        if access_spec is not None:
            ok, err_msg, primary_res = _evaluate_access_preflight(
                access_spec,
                command_runner=self._access_command_runner,
            )
            if not ok:
                raise RuntimeError(err_msg)

        if self._extra_site_access:
            router = (
                getattr(self.spool_executor, "router", None)
                if self.spool_executor is not None
                else None
            )
            for extra_site_id, extra_access in self._extra_site_access.items():
                if extra_access is None:
                    continue
                try:
                    extra_ok, extra_err, _ = _evaluate_access_preflight(
                        extra_access,
                        command_runner=self._access_command_runner,
                    )
                except Exception as exc:
                    extra_ok = False
                    extra_err = f"{type(exc).__name__}: {exc}"
                if not extra_ok:
                    warn_msg = (
                        f"extra site {extra_site_id!r} failed access preflight "
                        f"({extra_err}); marking healthy=False and degrading to remaining sites"
                    )
                    self.log(f"[preflight] warning: {warn_msg}")
                    print(f"warning: {warn_msg}", file=sys.stderr)
                    _mark_router_site_unhealthy(
                        router,
                        extra_site_id,
                        extra_err,
                        ops_memory=self.ops_memory,
                    )

        return primary_res

    def preflight(self) -> PreflightResult:
        """Validate spec, check ``environment.access``, freeze runner ``adapter_sha1``, and init workspace."""
        self._run_environment_access_preflight()

        self.workspace.mkdir(parents=True, exist_ok=True)
        for dirname in (RECEIPTS_DIRNAME, MILESTONES_DIRNAME, DISPATCH_DIRNAME, TASKS_DIRNAME):
            (self.workspace / dirname).mkdir(parents=True, exist_ok=True)
        self._bootstrap_ops_memory_recipes()
        self._bind_spool_exclude_nodes()

        repo_path = Path(self.task_spec.identity.trtllm_repo_path)
        base_commit = _git_stdout(repo_path, "rev-parse", "HEAD")

        runner_manifest = self._prepare_runner()
        manifest = build_run_manifest(
            self.task_spec,
            adapter_sha1=runner_manifest.adapter_sha1,
            base_commit=base_commit,
            compatible_adapter_sha1s=runner_manifest.compatible_adapter_sha1s,
        )
        manifest_path = self.workspace / MANIFEST_FILENAME
        if manifest_path.is_file():
            existing = read_json(manifest_path)
            if existing is not None:
                mismatches = verify_run_manifest(
                    existing,
                    manifest,
                    compatible_adapter_sha1s=runner_manifest.compatible_adapter_sha1s,
                )
                if mismatches:
                    raise RuntimeError(
                        "run_manifest.json immutability check failed on restart:\n  - "
                        + "\n  - ".join(mismatches)
                    )
        else:
            write_json_atomic(manifest_path, manifest)

        host_facts_path = self.workspace / HOST_FACTS_FILENAME
        write_text_atomic(
            host_facts_path,
            _render_host_facts(
                self.task_spec,
                base_commit=base_commit,
                runner_manifest=runner_manifest,
            ),
        )

        self.system_prompts = build_system_prompts(
            self.task_spec,
            self.workspace,
            host_facts_path=host_facts_path,
            max_attempts=self.max_attempts,
            autonomy=self.autonomy,
        )

        self._receipt_hmac_key = _load_or_create_receipt_key(self.workspace)
        site_env_vars = (
            tuple(self.task_spec.environment.effective_env().keys())
            if self.task_spec.environment is not None
            else ()
        )

        def _dynamic_pre_integrate_gate(
            task_id: str, tree: Path, head: str, branch: str
        ) -> PreIntegrateGateResult:
            ov = tree / "candidate_overlay.yaml"
            if ov.is_file() and not ov.is_symlink():
                from ..execution.overlay import OverlayValidationError, load_and_validate_overlay

                try:
                    load_and_validate_overlay(
                        ov,
                        locked_invariants=self.task_spec.scenario.invariants,
                    )
                except OverlayValidationError as exc:
                    return PreIntegrateGateResult(
                        passed=False,
                        detail=f"candidate_overlay.yaml failed validation: {exc}",
                        repairable=True,
                    )
            with self._approved_paths_lock:
                approved = tuple(sorted(self._approved_paths_by_task.get(task_id, ())))
            gate_fn = make_default_pre_integrate_gate(
                expected_scenario_sha1=self.task_spec.scenario.scenario_sha1,
                expected_adapter_sha1=runner_manifest.adapter_sha1,
                compatible_adapter_sha1s=runner_manifest.compatible_adapter_sha1s,
                receipt_locator=self._locate_bench_receipt,
                code_policy=self.task_spec.search_space.code_policy,
                max_test_per_op=self.task_spec.gates.hygiene.max_test_per_op,
                hmac_key=self._receipt_hmac_key,
                require_hmac=True,
                trusted_receipts_dir=self.workspace / RECEIPTS_DIRNAME,
                site_env_vars=site_env_vars,
                approved_paths=approved,
            )
            gate_res = gate_fn(task_id, tree, head, branch)
            receipt_path = self._locate_bench_receipt(task_id, tree)
            if receipt_path is not None and receipt_path.is_file():
                try:
                    loaded_receipt = _read_any_receipt(receipt_path)
                except Exception:
                    loaded_receipt = None
                if (
                    isinstance(loaded_receipt, BenchReceipt)
                    and loaded_receipt.gpu_used
                    and not loaded_receipt.provenance_ok
                ):
                    prov_reason = str(
                        loaded_receipt.metrics.get("provenance_failure_reason")
                        or f"provenance_ok=False for {task_id}@{loaded_receipt.commit_sha[:8]} "
                        "(staged commit mismatch)"
                    )
                    detail = prov_reason
                    if gate_res.detail and detail not in gate_res.detail:
                        detail = f"{detail}; {gate_res.detail}"
                    return PreIntegrateGateResult(
                        passed=False,
                        detail=detail,
                        repairable=True,
                        approval_required_paths=gate_res.approval_required_paths,
                    )
                if isinstance(loaded_receipt, BenchReceipt) and _is_submission_invalid(
                    loaded_receipt.metrics
                ):
                    sub_reason = str(
                        loaded_receipt.metrics.get("submission_invalid_reason")
                        or _format_submission_invalid_reason(loaded_receipt.metrics, label=task_id)
                    )
                    detail = (
                        sub_reason
                        if "submission_valid=False" in sub_reason
                        else f"submission_valid=False: {sub_reason}"
                    )
                    if gate_res.detail and detail not in gate_res.detail:
                        detail = f"{detail}; {gate_res.detail}"
                    return PreIntegrateGateResult(
                        passed=False,
                        detail=detail,
                        repairable=False,
                        approval_required_paths=gate_res.approval_required_paths,
                    )
            return gate_res  # type: ignore[return-value]

        self.integrator = PerfIntegration(
            repo_path,
            self.workspace,
            code_policy=self.task_spec.search_space.code_policy,
            require_dco=self.task_spec.gates.hygiene.require_dco,
            pre_integrate_gate=_dynamic_pre_integrate_gate,
            require_gate=True,
            log=self.log,
        )

        self._write_heartbeat()
        self.preflight_result = PreflightResult(
            workspace=self.workspace,
            manifest_path=manifest_path,
            host_facts_path=host_facts_path,
            runner_manifest=runner_manifest,
            manifest=manifest,
            base_commit=base_commit,
            role_agents=dict(self.role_agents),
        )
        return self.preflight_result

    def start_primers(
        self, roles: Sequence[str] = PRIMED_ROLES
    ) -> dict[str, Future[PrimerRecord | None]]:
        """Launch read-only background priming turns for ``roles``."""
        if self.preflight_result is None:
            self.preflight()
        assert self.preflight_result is not None
        futures, pool = self.primers.prime_in_background(
            role_agents=self.role_agents,
            system_prompts=self.system_prompts,
            repo=self.task_spec.identity.trtllm_repo_path,
            commit=self.preflight_result.base_commit,
            roles=roles,
            executor=self.turn_executor,
        )
        self._primer_futures = futures
        self._primer_pool = pool
        return futures

    # ------------------------------------------------------- receipt & landing
    def _task_receipt_path(self, task_id: str) -> Path:
        return self.workspace / TASKS_DIRNAME / f"{task_id}{_RECEIPT_SUFFIX}"

    def _read_task_receipt(self, task_id: str) -> dict[str, Any] | None:
        path = self._task_receipt_path(task_id)
        if not path.is_file():
            return None
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            return None
        return raw if isinstance(raw, dict) else None

    def _write_task_receipt(
        self,
        task: PerfTask,
        *,
        decision: str,
        summary: str,
        payload: Mapping[str, Any] | None = None,
        decision_file: Path | None = None,
        turn_dir: Path | None = None,
    ) -> Path:
        rec: dict[str, Any] = {
            "task": task.id,
            "kind": task.kind,
            "attempt": task.attempts,
            "decision": decision,
            "summary": summary,
            "written_at": utc_now(),
        }
        if isinstance(payload, Mapping):
            for key in (
                "commit_sha",
                "overlay_path",
                "bench_receipt_path",
                "artifacts",
                "root_cause",
                "fix_proposal",
                "sweep_plan",
                "bottleneck_frontier",
                "deployment",
                "serving_config",
                "disagg_spec",
                "seed_config",
                "base_config",
                "base_config_path",
                "point_id",
                "concurrency",
                "topology",
                "regime",
                "gpus",
            ):
                if key in payload and payload[key] is not None:
                    rec[key] = payload[key]
        if decision_file is not None:
            rec["decision_file"] = str(decision_file)
        if turn_dir is not None:
            rec["turn_dir"] = str(turn_dir)
        path = self._task_receipt_path(task.id)
        write_text_atomic(path, yaml.safe_dump(rec, sort_keys=False, allow_unicode=True))
        return path

    def _locate_bench_receipt(self, task_id: str, tree: Path) -> Path | None:
        """Locate a Python-issued ``BenchReceipt`` strictly under ``<workspace>/receipts/``.

        Never reads or trusts receipts located inside a worker worktree or agent-supplied paths.
        """
        trusted_root = (self.workspace / RECEIPTS_DIRNAME).resolve()
        resolved_tree = tree.resolve()
        for ext in (".json", ".yaml", ".yml"):
            cand = (trusted_root / f"{task_id}{ext}").resolve()
            if (
                cand.is_file()
                and cand.is_relative_to(trusted_root)
                and not cand.is_relative_to(resolved_tree)
            ):
                return cand
        return None

    def _locate_milestone_receipt(self, task_id: str) -> Path | None:
        trusted_root = (self.workspace / MILESTONES_DIRNAME).resolve()
        for ext in (".json", ".yaml", ".yml"):
            cand = (trusted_root / f"{task_id}{ext}").resolve()
            if cand.is_file() and cand.is_relative_to(trusted_root):
                return cand
        return None

    def _has_downstream_verify_task(self, task_id: str) -> bool:
        if self.orchestrator is None:
            return False
        return self.orchestrator.has_downstream_verify_task(task_id)

    def _append_task_milestone(self, task_id: str, payload: Mapping[str, Any]) -> None:
        path = self.workspace / TASKS_DIRNAME / task_id / MILESTONES_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(dict(payload), sort_keys=True, ensure_ascii=False) + "\n"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()

    # --------------------------------------------------- async GPU job helpers
    def _is_force_stopping(self) -> bool:
        if self._stopped_event.is_set():
            return True
        orch = self.orchestrator
        return orch is not None and orch.is_force_stopped

    def _async_job_path(self, task_id: str) -> Path:
        return self.workspace / TASKS_DIRNAME / task_id / ASYNC_JOB_FILENAME

    def _read_async_job(self, task_id: str) -> dict[str, Any] | None:
        data = read_json(self._async_job_path(task_id))
        return data if isinstance(data, dict) else None

    def _write_async_job(
        self,
        task_id: str,
        *,
        phase: str,
        job_id: str,
        spool: str,
        meta: Mapping[str, Any],
        context: Mapping[str, Any] | None = None,
    ) -> Path:
        path = self._async_job_path(task_id)
        if self._is_force_stopping():
            self.log(
                f"[async-guard] skipped writing {ASYNC_JOB_FILENAME} for {task_id} "
                f"(job {job_id}): orchestrator force-stopped"
            )
            return path
        record: dict[str, Any] = {
            "phase": phase,
            "task_id": task_id,
            "job_id": job_id,
            "spool": spool,
            "meta": _json_safe(dict(meta)),
            "context": _json_safe(dict(context or {})),
            "submitted_at": utc_now(),
        }
        write_json_atomic(path, record)
        return path

    def _clear_async_job(self, task_id: str) -> None:
        if self._is_force_stopping():
            self.log(
                f"[async-guard] skipped clearing {ASYNC_JOB_FILENAME} for {task_id}: "
                "orchestrator force-stopped"
            )
            return
        self._async_job_path(task_id).unlink(missing_ok=True)

    def _guard_async_job_for_collect(
        self,
        task: PerfTask,
        *,
        expected_phase: str,
        resume_context: Mapping[str, Any] | None,
    ) -> tuple[dict[str, Any] | None, int | None, WorkerOutcome | None]:
        """Verify an on-disk ``async_job.json`` is truly done before allowing ``collect_*``.

        When ``resume_context`` does not supply an explicit non-None ``rc`` matching the persisted
        ``job_id``, polls ``_poll_job`` (delegating to ``spool_executor.poll_job``) first. If the
        job is still active, preserves ``async_job.json`` untouched and returns a ``WAITING_JOB``
        outcome so the task re-suspends at 0 tokens.
        """
        async_rec = self._read_async_job(task.id)
        if async_rec is None or async_rec.get("phase") != expected_phase:
            return None, None, None

        meta = async_rec.get("meta") if isinstance(async_rec.get("meta"), Mapping) else {}
        rec_job_id = str(async_rec.get("job_id") or meta.get("job_id") or "").strip()
        rec_spool = str(
            async_rec.get("spool") or meta.get("spool") or meta.get("spool_dir") or ""
        ).strip()
        if not rec_job_id:
            return None, None, None

        _, job_rc = _extract_resume_job_rc(resume_context)
        ctx_job_id = (
            str(resume_context.get("job_id") or "").strip()
            if isinstance(resume_context, Mapping)
            else ""
        )
        if ctx_job_id and ctx_job_id != rec_job_id:
            job_rc = None

        if job_rc is None:
            raw_polled = self._poll_job(task, rec_job_id, rec_spool)
            polled = _normalize_poll_result(raw_polled)
            if not polled.done:
                detail = polled.detail or "active"
                resume_hint = f"async_collect:{expected_phase}"
                self.log(
                    f"[async-guard] job {rec_job_id} for {task.id} is still active "
                    f"({detail}); re-suspending as WAITING_JOB"
                )
                return (
                    None,
                    None,
                    WorkerOutcome(
                        decision="WAITING_JOB",
                        summary=(
                            f"async {expected_phase} job {rec_job_id} is still active "
                            f"({detail}); re-suspending as WAITING_JOB"
                        ),
                        job_id=rec_job_id,
                        spool=rec_spool,
                        resume_hint=resume_hint,
                        payload={
                            "job_id": rec_job_id,
                            "spool": rec_spool,
                            "watch_path": str(meta.get("watch_path") or ""),
                            "site_id": str(meta.get("site_id") or ""),
                            "resume_hint": resume_hint,
                            "phase": expected_phase,
                            "guard_detail": detail,
                        },
                    ),
                )
            job_rc = polled.rc

        return async_rec, job_rc, None

    def _async_spool_pair(
        self,
        submit_name: str,
        collect_name: str,
    ) -> tuple[Callable[..., Any], Callable[..., Any]] | None:
        if self.spool_executor is None:
            return None
        submit_fn = getattr(self.spool_executor, submit_name, None)
        collect_fn = getattr(self.spool_executor, collect_name, None)
        if callable(submit_fn) and callable(collect_fn):
            return submit_fn, collect_fn
        return None

    def _suspend_async_job(
        self,
        task: PerfTask,
        *,
        phase: str,
        meta: Mapping[str, Any],
        raw_submit: Any = None,
        context: Mapping[str, Any] | None = None,
        summary_prefix: str = "",
    ) -> WorkerOutcome:
        if isinstance(raw_submit, WorkerOutcome) and raw_submit.decision != "WAITING_JOB":
            return raw_submit
        if str(meta.get("decision", "")).upper() == "BLOCKED" or (
            meta.get("ok") is False and not str(meta.get("job_id") or "").strip()
        ):
            return WorkerOutcome(
                decision="BLOCKED",
                blocked_reason=str(meta.get("blocked_reason") or "environment"),
                summary=str(
                    meta.get("summary")
                    or meta.get("detail")
                    or meta.get("error")
                    or f"async {phase} submit failed for {task.id}"
                ),
                payload=dict(meta),
            )
        job_id = str(meta.get("job_id") or "").strip()
        if not job_id:
            return WorkerOutcome(
                decision="BLOCKED",
                blocked_reason="environment",
                summary=f"async {phase} submit for {task.id} returned no job_id",
                payload=dict(meta),
            )
        spool = str(meta.get("spool") or meta.get("spool_dir") or "").strip()
        resume_hint = f"async_collect:{phase}"
        self._write_async_job(
            task.id,
            phase=phase,
            job_id=job_id,
            spool=spool,
            meta=meta,
            context=context,
        )
        summary = (
            f"{summary_prefix} (job_id={job_id})"
            if summary_prefix
            else f"submitted async {phase} job {job_id}"
        )
        return WorkerOutcome(
            decision="WAITING_JOB",
            summary=summary,
            job_id=job_id,
            spool=spool,
            resume_hint=resume_hint,
            payload={
                "job_id": job_id,
                "spool": spool,
                "watch_path": str(meta.get("watch_path") or ""),
                "site_id": str(meta.get("site_id") or ""),
                "out_dir": str(meta.get("out_dir") or ""),
                "resume_hint": resume_hint,
                "phase": phase,
            },
        )

    def _config_ref_gpus(
        self,
        ref: Any,
        *,
        extra_dirs: Sequence[Path] = (),
        _seen: frozenset[str] = frozenset(),
    ) -> int | None:
        """Resolve GPU count from a seed config name, YAML file path, or mapping."""
        if ref is None:
            return None
        if isinstance(ref, Mapping):
            return _extract_gpus_from_mapping(
                ref,
                resolve_config_gpus=lambda sub: self._config_ref_gpus(
                    sub, extra_dirs=extra_dirs, _seen=_seen
                ),
            )
        if isinstance(ref, (str, Path)):
            raw = str(ref).strip()
            if not raw:
                return None
            raw_l = raw.lower()
            if raw_l in _seen:
                return None
            next_seen = _seen | {raw_l}
            for name, cfg in self._load_seed_configs():
                if name.lower() == raw_l:
                    val = _extract_gpus_from_mapping(
                        cfg,
                        resolve_config_gpus=lambda sub: self._config_ref_gpus(
                            sub, extra_dirs=extra_dirs, _seen=next_seen
                        ),
                    )
                    if val is not None:
                        return val
            p = Path(raw)
            candidates = (
                [p]
                if p.is_absolute()
                else [
                    *(d / p for d in extra_dirs),
                    self.workspace / p,
                    Path(self.task_spec.identity.trtllm_repo_path) / p,
                ]
            )
            for cand in candidates:
                if cand.is_file():
                    try:
                        loaded = yaml.safe_load(cand.read_text(encoding="utf-8"))
                    except (OSError, yaml.YAMLError):
                        continue
                    if isinstance(loaded, Mapping):
                        val = _extract_gpus_from_mapping(
                            loaded,
                            resolve_config_gpus=lambda sub: self._config_ref_gpus(
                                sub, extra_dirs=extra_dirs, _seen=next_seen
                            ),
                        )
                        if val is not None:
                            return val
        return None

    def _seed_config_gpus(self, seed_entry: Any) -> int | None:
        return self._config_ref_gpus(seed_entry)

    def _resolve_num_gpus(
        self,
        *,
        point_meta: Mapping[str, Any] | None = None,
        raw_res: Mapping[str, Any] | None = None,
        task: PerfTask | None = None,
    ) -> int | None:
        """Resolve authoritative GPU count for harness throughput normalization."""
        task_eval = _extract_task_eval_spec(task)
        meta_sources: tuple[Mapping[str, Any] | None, ...] = (
            point_meta,
            raw_res,
            task_eval if task_eval else None,
        )
        for source in meta_sources:
            if not isinstance(source, Mapping):
                continue
            disagg_spec = source.get("disagg_spec")
            if isinstance(disagg_spec, Mapping):
                val = _extract_disagg_spec_gpus(
                    disagg_spec, resolve_config_gpus=self._config_ref_gpus
                )
                if val is not None:
                    return val

        for source in meta_sources:
            val = _extract_gpus_from_mapping(source, resolve_config_gpus=self._config_ref_gpus)
            if val is not None:
                return val

        for source in meta_sources:
            if not isinstance(source, Mapping):
                continue
            for cfg_key in ("base_config_path", "serving_config", "base_config"):
                cfg_val = source.get(cfg_key)
                if isinstance(cfg_val, (str, Path)) and str(cfg_val).strip():
                    val = self._config_ref_gpus(cfg_val)
                    if val is not None:
                        return val

        task_gpus = _extract_task_gpus(task)
        if task_gpus is not None:
            return task_gpus

        seeds = self.task_spec.search_space.seed_configs
        if seeds:
            target_topo = ""
            for source in meta_sources:
                if isinstance(source, Mapping):
                    topo = str(source.get("topology") or source.get("seed_name") or "").strip()
                    if topo and topo != "default":
                        target_topo = topo
                        break
            if target_topo:
                for seed in seeds:
                    if (
                        isinstance(seed, Mapping)
                        and str(seed.get("name") or "").strip() == target_topo
                    ):
                        val = self._seed_config_gpus(seed)
                        if val is not None:
                            return val
            val = self._seed_config_gpus(seeds[0])
            if val is not None:
                return val

        if self.task_spec.device is not None:
            dev_gpus = _positive_int(self.task_spec.device.gpus_per_node)
            if dev_gpus is not None:
                return dev_gpus
        if self.task_spec.environment is not None:
            env_gpus = _positive_int(self.task_spec.environment.gpus_per_node)
            if env_gpus is not None:
                return env_gpus
        return None

    def _cached_baseline_sample(
        self,
        point_id: str,
        regime: str,
        raw_res: Mapping[str, Any],
        *,
        num_gpus: int | None,
    ) -> BenchSample | None:
        raw_base_obj = raw_res.get("cached_baseline")
        if isinstance(raw_base_obj, BenchSample):
            return raw_base_obj
        if isinstance(raw_base_obj, Mapping):
            x_v = raw_base_obj.get("x_value")
            y_v = raw_base_obj.get("y_value")
            if isinstance(x_v, (int, float)) and isinstance(y_v, (int, float)):
                return BenchSample(
                    point_id=str(raw_base_obj.get("point_id") or point_id),
                    regime=str(raw_base_obj.get("regime") or regime),
                    x_value=float(x_v),
                    y_value=float(y_v),
                    failed_requests=int(raw_base_obj.get("failed_requests", 0) or 0),
                    fatal_errors=int(raw_base_obj.get("fatal_errors", 0) or 0),
                )

        base_path = raw_res.get("baseline_output_path")
        if isinstance(base_path, (str, Path)) and str(base_path).strip():
            bp = Path(base_path)
            if not bp.is_absolute():
                bp = self.workspace / bp
            if bp.is_file():
                resolved_gpus = (
                    num_gpus
                    if (num_gpus is not None and num_gpus > 0)
                    else self._resolve_num_gpus(raw_res=raw_res)
                )
                parsed = parse_harness_result(
                    self.task_spec.scenario.harness,  # type: ignore[arg-type]
                    bp,
                    num_gpus=resolved_gpus,
                    count_cached_tokens=self.task_spec.scenario.metric_policy.count_cached_tokens,
                )
                return parsed.to_bench_sample(point_id, regime)

        frontier = self.blackboard.load_frontier()
        candidates = [
            pt
            for pt in frontier.points
            if pt.status in ("baseline", "verified", "provisional")
            and pt.x_value is not None
            and pt.y_value is not None
        ]
        for pt in candidates:
            if pt.id == point_id:
                return BenchSample(
                    point_id=pt.id,
                    regime=pt.regime or regime,
                    x_value=float(pt.x_value),  # type: ignore[arg-type]
                    y_value=float(pt.y_value),  # type: ignore[arg-type]
                    topology=pt.topology,
                    concurrency=pt.concurrency if isinstance(pt.concurrency, int) else None,
                )
        for pt in candidates:
            if regime and pt.regime == regime:
                return BenchSample(
                    point_id=pt.id,
                    regime=pt.regime,
                    x_value=float(pt.x_value),  # type: ignore[arg-type]
                    y_value=float(pt.y_value),  # type: ignore[arg-type]
                    topology=pt.topology,
                    concurrency=pt.concurrency if isinstance(pt.concurrency, int) else None,
                )
        return None

    def _parse_samples_from_result(
        self,
        raw_res: Mapping[str, Any],
        *,
        paths_keys: Sequence[str],
        single_path_keys: Sequence[str],
        point_id: str,
        regime: str,
        topology: str,
        concurrency: int | None,
        num_gpus: int | None,
    ) -> tuple[list[BenchSample], list[str], int, int]:
        samples: list[BenchSample] = []
        artifacts: list[str] = []
        failed_total = 0
        fatal_total = 0

        raw_paths: list[Path] = []
        for paths_key in paths_keys:
            multi = raw_res.get(paths_key)
            if isinstance(multi, (list, tuple)):
                candidates = _filter_and_sort_bench_json_paths(
                    [
                        Path(item)
                        for item in multi
                        if isinstance(item, (str, Path)) and str(item).strip()
                    ]
                )
                if candidates:
                    raw_paths = candidates
                    break
        if not raw_paths:
            for key in single_path_keys:
                val = raw_res.get(key)
                if isinstance(val, (str, Path)) and str(val).strip():
                    candidates = _filter_and_sort_bench_json_paths([Path(val)])
                    if candidates:
                        raw_paths = candidates
                        break

        resolved_gpus = (
            num_gpus
            if (num_gpus is not None and num_gpus > 0)
            else self._resolve_num_gpus(raw_res=raw_res)
        )
        for p in raw_paths:
            resolved = p if p.is_absolute() else (self.workspace / p)
            try:
                parsed = parse_harness_result(
                    self.task_spec.scenario.harness,  # type: ignore[arg-type]
                    resolved,
                    num_gpus=resolved_gpus,
                    count_cached_tokens=self.task_spec.scenario.metric_policy.count_cached_tokens,
                )
            except HarnessParseError as exc:
                if samples and _bench_summary_json_priority(p) >= 2:
                    self.log(
                        f"[check-runner] skipping non-summary JSON {resolved.name} after "
                        f"parsing primary summary: {exc}"
                    )
                    continue
                raise
            samples.append(
                parsed.to_bench_sample(
                    point_id,
                    regime,
                    topology=topology,
                    concurrency=concurrency,
                )
            )
            artifacts.append(str(resolved))
            failed_total += parsed.failed_requests
            fatal_total += parsed.fatal_errors
        return samples, artifacts, failed_total, fatal_total

    def _existing_valid_bench_receipt(
        self,
        target_task_id: str,
        tree: Path,
        tip_sha: str,
    ) -> BenchReceipt | None:
        if self.preflight_result is None or self._receipt_hmac_key is None or not tip_sha:
            return None
        existing_path = self._locate_bench_receipt(target_task_id, tree)
        if existing_path is None:
            return None
        try:
            loaded = _read_any_receipt(existing_path)
            if (
                isinstance(loaded, BenchReceipt)
                and _verify_receipt_digest_compat(loaded, hmac_key=self._receipt_hmac_key)
                and loaded.commit_sha == tip_sha
                and loaded.scenario_sha1 == self.task_spec.scenario.scenario_sha1
                and self.preflight_result.runner_manifest.accepts_adapter_sha1(loaded.adapter_sha1)
                and (not loaded.gpu_used or loaded.provenance_ok)
            ):
                return loaded
        except Exception:
            pass
        return None

    def _run_fast_hygiene_precheck(
        self,
        target_task_id: str,
        tree: Path,
        branch: str,
    ) -> bool:
        """Fast 30s CPU hygiene pre-check before spending GPU time on benchmarking."""
        head_sha = self._current_head()
        overlay_path = tree / "candidate_overlay.yaml"
        site_env_vars = (
            tuple(self.task_spec.environment.effective_env().keys())
            if self.task_spec.environment is not None
            else ()
        )
        hygiene_kwargs: dict[str, Any] = {
            "base_ref": head_sha or "HEAD~1",
            "head_ref": branch,
            "auto_allowed_paths": self.task_spec.search_space.code_policy.auto_allowed_paths,
            "approval_required_paths": self.task_spec.search_space.code_policy.approval_required_paths,
            "denied_paths": self.task_spec.search_space.code_policy.denied_paths,
            "registered_env_vars": set(DEFAULT_DISTRIBUTED_ENV_VARS) | set(site_env_vars),
            "overlay_path": overlay_path if overlay_path.is_file() else None,
            "max_test_per_op": self.task_spec.gates.hygiene.max_test_per_op,
            "allow_co_authors": self.task_spec.search_space.code_policy.allow_co_authors,
        }
        hygiene_params = inspect.signature(run_static_hygiene_gate).parameters
        if "site_env_vars" in hygiene_params:
            hygiene_kwargs["site_env_vars"] = site_env_vars
        if "locked_invariants" in hygiene_params:
            hygiene_kwargs["locked_invariants"] = self.task_spec.scenario.invariants
        hygiene = run_static_hygiene_gate(tree, **hygiene_kwargs)
        if not hygiene.passed:
            self.log(
                f"[check-runner] skipping GPU benchmark for {target_task_id}: "
                "30s static hygiene gate failed"
            )
            return False
        return True

    def _load_seed_configs(self) -> list[tuple[str, dict[str, Any]]]:
        """Load ``search_space.seed_configs`` into ``[(name, mapping), ...]``."""
        repo_path = Path(self.task_spec.identity.trtllm_repo_path)
        entries: list[tuple[str, dict[str, Any]]] = []
        for idx, seed in enumerate(self.task_spec.search_space.seed_configs):
            if isinstance(seed, Mapping):
                name = str(seed.get("name") or f"seed_{idx}").strip()
                entries.append((name, dict(seed)))
            elif isinstance(seed, (str, Path)) and str(seed).strip():
                p = Path(seed)
                if not p.is_absolute():
                    p = repo_path / p
                if p.is_file():
                    try:
                        loaded = yaml.safe_load(p.read_text(encoding="utf-8"))
                    except (OSError, yaml.YAMLError):
                        continue
                    if isinstance(loaded, Mapping):
                        name = str(loaded.get("name") or p.stem).strip()
                        entries.append((name, dict(loaded)))
        return entries

    def _read_overlay_mapping(self, tree: Path) -> dict[str, Any]:
        overlay_path = tree / "candidate_overlay.yaml"
        if not overlay_path.is_file() or overlay_path.is_symlink():
            return {}
        try:
            ov_data = yaml.safe_load(overlay_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            return {}
        return dict(ov_data) if isinstance(ov_data, Mapping) else {}

    def _select_candidate_seed_config(
        self,
        task: PerfTask | None,
        target_task_id: str,
        tree: Path,
        *,
        eff_payload: Mapping[str, Any],
        task_meta: Mapping[str, Any],
    ) -> tuple[str, dict[str, Any] | None, bool, Path | None]:
        """Match a candidate to a specific ``seed_config`` when explicitly or topologically indicated.

        Returns ``(seed_name, seed_dict, explicitly_matched, explicit_config_path)``.
        When ``explicitly_matched`` is False, callers preserve the default ``seed_configs[0]``
        fallback without writing an override file.
        """
        seeds = self._load_seed_configs()
        non_ctx_seeds = [
            (n, d) for n, d in seeds if str(d.get("role") or "").strip().lower() != "context"
        ]

        # 1. Explicit file path override from payload or task metadata.
        for src in (eff_payload, task_meta):
            raw_path = src.get("base_config_path")
            if isinstance(raw_path, (str, Path)) and str(raw_path).strip():
                cand = Path(raw_path)
                for base_dir in (
                    tree,
                    self.workspace,
                    Path(self.task_spec.identity.trtllm_repo_path),
                ):
                    resolved = cand if cand.is_absolute() else (base_dir / cand)
                    if resolved.is_file():
                        return resolved.stem, None, True, resolved

        # 2. Explicit seed_config / base_config name (or inline mapping).
        for src in (eff_payload, task_meta):
            for key in ("seed_config", "base_config"):
                val = src.get(key)
                if isinstance(val, Mapping) and val:
                    return str(val.get("name") or "custom").strip(), dict(val), True, None
                if isinstance(val, str) and val.strip():
                    target_l = val.strip().lower()
                    for name, cfg in seeds:
                        if name.lower() == target_l:
                            return name, cfg, True, None
                    for name, cfg in non_ctx_seeds or seeds:
                        if target_l in name.lower() or name.lower() in target_l:
                            return name, cfg, True, None

        if not seeds:
            return "", None, False, None

        # 3. Inspect candidate_overlay.yaml serving_config_patch if present.
        overlay_dep = False
        overlay_tep = False
        overlay_tp: int | None = None
        ov_data = self._read_overlay_mapping(tree)
        overlay_deployment, overlay_disagg_spec = _extract_deployment_and_disagg_spec(ov_data)
        patch = ov_data.get("serving_config_patch")
        if isinstance(patch, Mapping):
            overlay_dep = patch.get("enable_attention_dp") is True
            overlay_tp = _positive_int(patch.get("tensor_parallel_size") or patch.get("tp_size"))
            overlay_ep = _positive_int(
                patch.get("moe_expert_parallel_size") or patch.get("ep_size")
            )
            overlay_tep = (
                overlay_ep is not None
                and overlay_ep > 1
                and patch.get("enable_attention_dp") is False
            )

        id_topo_parts: list[str] = [target_task_id]
        if task is not None:
            id_topo_parts.extend([task.id, task.ref, *task.tags])
        for src in (eff_payload, task_meta):
            for key in ("topology", "point_id", "deployment", "role"):
                val = src.get(key)
                if isinstance(val, str) and val.strip():
                    id_topo_parts.append(val.strip())
        id_topo_text = " ".join(part for part in id_topo_parts if part)
        hint_parts: list[str] = list(id_topo_parts)
        if task is not None:
            hint_parts.extend(task.touches)
        hint_text = " ".join(part for part in hint_parts if part)

        is_disagg_hint = (
            overlay_deployment == "disagg"
            or overlay_disagg_spec is not None
            or bool(_DISAGG_HINT_RE.search(hint_text))
        )
        explicit_gen_hint = is_disagg_hint or bool(_GEN_ROLE_HINT_RE.search(id_topo_text))
        explicit_ctx_hint = is_disagg_hint or bool(_CTX_ROLE_HINT_RE.search(id_topo_text))

        def _find_by_degree(
            pool: Sequence[tuple[str, dict[str, Any]]], deg: int
        ) -> tuple[str, dict[str, Any]] | None:
            for name, cfg in pool:
                cfg_tp = _positive_int(
                    cfg.get("tensor_parallel_size") or cfg.get("moe_expert_parallel_size")
                )
                if cfg_tp == deg or _extract_gpus_from_mapping(cfg) == deg:
                    return name, cfg
            return None

        # 4. Direct match against a named seed_config in structured hints (longest wins).
        named_pool = seeds if explicit_ctx_hint else (non_ctx_seeds or seeds)
        named_matches = [
            (name, cfg)
            for name, cfg in named_pool
            if len(name) >= 3 and name.lower() != "default" and _token_in_text(name, hint_text)
        ]
        if named_matches:
            named_matches.sort(key=lambda item: len(item[0]), reverse=True)
            chosen_name, chosen_cfg = named_matches[0]
            return chosen_name, chosen_cfg, True, None

        # 5. DEP topology indicator (__dep / dep4 / dep- / overlay enable_attention_dp).
        if overlay_dep or _DEP_HINT_RE.search(hint_text):
            dep_seeds = [(n, d) for n, d in non_ctx_seeds if bool(d.get("enable_attention_dp"))]
            agg_dep_seeds = [(n, d) for n, d in dep_seeds if _is_agg_seed(n, d)]
            disagg_dep_seeds = [(n, d) for n, d in dep_seeds if not _is_agg_seed(n, d)]
            deg_m = _DEP_DEGREE_RE.search(hint_text)
            dep_deg = int(deg_m.group(1)) if deg_m else None
            if explicit_gen_hint:
                ordered_pools = (disagg_dep_seeds, agg_dep_seeds)
                if dep_deg is not None:
                    for pool in ordered_pools:
                        found = _find_by_degree(pool, dep_deg)
                        if found is not None:
                            return found[0], found[1], True, None
                for pool in ordered_pools:
                    if pool:
                        return pool[0][0], pool[0][1], True, None
            else:
                if dep_deg is not None:
                    found = _find_by_degree(agg_dep_seeds, dep_deg)
                    if found is not None:
                        return found[0], found[1], True, None
                    found_disagg = _find_by_degree(disagg_dep_seeds, dep_deg)
                    if found_disagg is not None:
                        return found_disagg[0], found_disagg[1], True, None
                if agg_dep_seeds:
                    return agg_dep_seeds[0][0], agg_dep_seeds[0][1], True, None

        # 6. TEP topology indicator (__tep / tep4 / tep- / overlay EP > 1 with adp=False).
        if overlay_tep or _TEP_HINT_RE.search(hint_text):
            all_tep_seeds = [(n, d) for n, d in seeds if _is_tep_seed(d)]
            agg_tep_seeds = [(n, d) for n, d in all_tep_seeds if _is_agg_seed(n, d)]
            disagg_tep_seeds = [(n, d) for n, d in all_tep_seeds if not _is_agg_seed(n, d)]
            tep_m = _TEP_DEGREE_RE.search(hint_text)
            tep_deg = int(tep_m.group(1)) if tep_m else None
            if explicit_ctx_hint:
                ordered_pools = (disagg_tep_seeds, agg_tep_seeds)
                if tep_deg is not None:
                    for pool in ordered_pools:
                        found = _find_by_degree(pool, tep_deg)
                        if found is not None:
                            return found[0], found[1], True, None
                for pool in ordered_pools:
                    if pool:
                        return pool[0][0], pool[0][1], True, None
            else:
                if tep_deg is not None:
                    found = _find_by_degree(agg_tep_seeds, tep_deg)
                    if found is not None:
                        return found[0], found[1], True, None
                if agg_tep_seeds:
                    return agg_tep_seeds[0][0], agg_tep_seeds[0][1], True, None

        # 7. Explicit TP degree indicator (e.g. tp16 / tp8 -> tensor_parallel_size: 16 / 8).
        tp_deg = overlay_tp
        if tp_deg is None:
            tp_m = _TP_DEGREE_RE.search(hint_text)
            if tp_m:
                tp_deg = int(tp_m.group(1))
        if tp_deg is not None:
            tp_matches = [
                (n, d)
                for n, d in non_ctx_seeds
                if _positive_int(d.get("tensor_parallel_size") or d.get("tp_size") or d.get("tp"))
                == tp_deg
            ]
            if tp_matches:
                pure_tp = [
                    (n, d)
                    for n, d in tp_matches
                    if not bool(d.get("enable_attention_dp")) and not _is_tep_seed(d)
                ]
                candidates = (
                    pure_tp
                    or [(n, d) for n, d in tp_matches if not bool(d.get("enable_attention_dp"))]
                    or tp_matches
                )
                preferred = [
                    (n, d)
                    for n, d in candidates
                    if (not _is_agg_seed(n, d) if explicit_gen_hint else _is_agg_seed(n, d))
                ]
                chosen_name, chosen_cfg = (preferred or candidates)[0]
                return chosen_name, chosen_cfg, True, None

        return "", None, False, None

    def _load_graph_tasks(self) -> dict[str, PerfTask]:
        graph_path = self.workspace / GRAPH_FILENAME
        if not graph_path.is_file():
            return {}
        try:
            return PerfGraph.load(graph_path).by_id()
        except Exception:
            return {}

    def _materialize_serving_config_value(
        self,
        raw_val: Any,
        *,
        out_dir: Path,
        tree: Path,
    ) -> tuple[Path | None, dict[str, Any] | None, str]:
        """Resolve an explicit serving config (mapping, file path, or seed name) to disk."""
        if isinstance(raw_val, Mapping) and raw_val:
            cfg_dict = copy.deepcopy(dict(raw_val))
            serialized = _serialize_seed_config_mapping(cfg_dict)
            cfg_path: Path | None = None
            if serialized.strip():
                cfg_path = out_dir / "base_serving_config.yaml"
                write_text_atomic(cfg_path, serialized)
            return cfg_path, cfg_dict, str(cfg_dict.get("name") or "").strip()

        if isinstance(raw_val, (str, Path)) and str(raw_val).strip():
            raw_s = str(raw_val).strip()
            cand = Path(raw_s)
            search_bases = (
                tree,
                self.workspace,
                Path(self.task_spec.identity.trtllm_repo_path),
            )
            for base_dir in search_bases:
                resolved = cand if cand.is_absolute() else (base_dir / cand)
                if resolved.is_file():
                    loaded_dict: dict[str, Any] | None = None
                    try:
                        loaded = yaml.safe_load(resolved.read_text(encoding="utf-8"))
                        if isinstance(loaded, Mapping):
                            loaded_dict = dict(loaded)
                    except (OSError, yaml.YAMLError):
                        loaded_dict = None
                    name = (
                        str(loaded_dict.get("name") or resolved.stem).strip()
                        if loaded_dict is not None
                        else resolved.stem
                    )
                    return resolved, loaded_dict, name

            # Convenience fallback if raw_s names an entry in seed_configs.
            seeds = self._load_seed_configs()
            target_l = raw_s.lower()
            for name, cfg in seeds:
                if name.lower() == target_l:
                    cfg_dict = dict(cfg)
                    serialized = _serialize_seed_config_mapping(cfg_dict)
                    cfg_path = out_dir / "base_serving_config.yaml" if serialized.strip() else None
                    if cfg_path is not None:
                        write_text_atomic(cfg_path, serialized)
                    return cfg_path, cfg_dict, name
            non_ctx = [
                (n, d) for n, d in seeds if str(d.get("role") or "").strip().lower() != "context"
            ]
            for name, cfg in non_ctx or seeds:
                if target_l in name.lower() or name.lower() in target_l:
                    cfg_dict = dict(cfg)
                    serialized = _serialize_seed_config_mapping(cfg_dict)
                    cfg_path = out_dir / "base_serving_config.yaml" if serialized.strip() else None
                    if cfg_path is not None:
                        write_text_atomic(cfg_path, serialized)
                    return cfg_path, cfg_dict, name
        return None, None, ""

    def _inherit_upstream_sweep_config(
        self,
        task: PerfTask | None,
        target_task_id: str,
        *,
        graph_tasks: Mapping[str, PerfTask],
        preferred_point_id: str = "",
        preferred_topology: str = "",
        preferred_deployment: str = "",
    ) -> tuple[str, dict[str, Any]]:
        """Walk upstream ``depends_on`` / ``depends_on_soft`` to inherit Analyst ``sweep_plan.yaml``."""
        queue: list[str] = []
        enqueued: set[str] = set()
        self_ids: set[str] = set()
        if task is not None and task.id:
            self_ids.add(task.id)
        if target_task_id:
            self_ids.add(target_task_id)

        def _enqueue_deps(t: PerfTask | None) -> None:
            if t is None:
                return
            for dep in (*t.depends_on, *t.depends_on_soft):
                dep_id = str(dep).strip()
                if dep_id and dep_id not in enqueued:
                    enqueued.add(dep_id)
                    queue.append(dep_id)

        _enqueue_deps(task)
        if target_task_id and target_task_id in graph_tasks:
            _enqueue_deps(graph_tasks[target_task_id])
        if task is not None and task.ref and task.ref in graph_tasks:
            _enqueue_deps(graph_tasks[task.ref])

        visited: set[str] = set()
        fallback_meta: tuple[str, dict[str, Any]] | None = None

        while queue:
            dep_id = queue.pop(0)
            if dep_id in visited:
                continue
            visited.add(dep_id)
            dep_task = graph_tasks.get(dep_id)
            if dep_id in self_ids:
                _enqueue_deps(dep_task)
                continue

            # 1. Load upstream sweep_plan from task receipt or well-known disk locations.
            sweep_points: list[dict[str, Any]] = []
            dep_receipt = self._read_task_receipt(dep_id)
            if isinstance(dep_receipt, Mapping) and dep_receipt.get("sweep_plan"):
                sweep_points = _normalize_sweep_points(dep_receipt["sweep_plan"], self.workspace)
            if not sweep_points:
                for rel_cand in (
                    self.workspace / TASKS_DIRNAME / dep_id / "sweep_plan.yaml",
                    self.workspace / TASKS_DIRNAME / dep_id / "sweep_plan.yml",
                    self.workspace / TASKS_DIRNAME / dep_id / "sweep" / "sweep_plan.json",
                ):
                    if rel_cand.is_file():
                        sweep_points = _normalize_sweep_points(rel_cand, self.workspace)
                        if sweep_points:
                            break

            if sweep_points:
                chosen: dict[str, Any] | None = None
                if preferred_point_id:
                    for pt in sweep_points:
                        pid = str(
                            pt.get("point_id") or pt.get("id") or pt.get("name") or ""
                        ).strip()
                        if pid == preferred_point_id:
                            chosen = pt
                            break
                if chosen is None and preferred_topology:
                    topo_l = preferred_topology.lower()
                    for pt in sweep_points:
                        pt_topo = str(pt.get("topology") or "").strip().lower()
                        if pt_topo and (
                            pt_topo == topo_l or topo_l in pt_topo or pt_topo in topo_l
                        ):
                            chosen = pt
                            break
                if chosen is None and preferred_deployment:
                    dep_l = preferred_deployment.lower()
                    for pt in sweep_points:
                        if str(pt.get("deployment") or "").strip().lower() == dep_l:
                            chosen = pt
                            break
                if chosen is None:
                    for pt in sweep_points:
                        if _has_primary_eval_config(pt):
                            chosen = pt
                            break
                if chosen is None:
                    chosen = sweep_points[0]

                extracted: dict[str, Any] = {}
                for key in (
                    "deployment",
                    "serving_config",
                    "seed_config",
                    "base_config",
                    "base_config_path",
                    "disagg_spec",
                    "concurrency",
                    "topology",
                    "regime",
                    "gpus",
                    "num_gpus",
                    "total_gpus",
                    "num_ctx_gpus",
                    "num_gen_gpus",
                ):
                    if key in chosen and chosen[key] is not None:
                        extracted[key] = copy.deepcopy(chosen[key])
                pid = str(
                    chosen.get("point_id") or chosen.get("id") or chosen.get("name") or ""
                ).strip()
                if pid:
                    extracted["point_id"] = pid
                if _has_primary_eval_config(extracted):
                    return f"upstream_sweep_plan:{dep_id}", extracted
                if extracted and fallback_meta is None:
                    fallback_meta = (f"upstream_sweep_plan:{dep_id}", extracted)

            # 2. Check explicit Planner eval-target fields on the upstream task itself.
            if dep_task is not None:
                dep_eval = _extract_task_eval_spec(dep_task)
                if _has_primary_eval_config(dep_eval):
                    return f"upstream_task:{dep_id}", dep_eval
                if dep_eval and fallback_meta is None:
                    fallback_meta = (f"upstream_task:{dep_id}", dep_eval)
                _enqueue_deps(dep_task)

        return fallback_meta if fallback_meta is not None else ("", {})

    def _resolve_eval_config_plan(
        self,
        task: PerfTask | None,
        target_task_id: str,
        tree: Path,
        *,
        out_dir: Path,
        eff_payload: Mapping[str, Any],
        ov_data: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Resolve benchmark/profile config via strict 3-tier priority (zero ``seed_configs`` lock-in).

        Priority:
          1. Explicit config from Optimizer ``CANDIDATE_READY`` / ``candidate_overlay.yaml`` /
             Planner ``PerfTask`` (``graph.yaml``).
          2. Inherited config from upstream ``depends_on`` Analyst ``sweep_plan.yaml``.
          3. Minimal backward-compatible ``seed_configs`` fallback only when Tiers 1 & 2 omit config.
        """
        graph_tasks = self._load_graph_tasks()
        target_graph_task = graph_tasks.get(target_task_id)
        planner_target_eval = _extract_task_eval_spec(target_graph_task)
        planner_task_eval = _extract_task_eval_spec(task)
        planner_eval: dict[str, Any] = {**planner_target_eval, **planner_task_eval}

        # Pre-extract preferred hints from Tier 1 to disambiguate multi-point upstream sweep plans.
        pref_pid = ""
        pref_topo = ""
        pref_dep = ""
        for src in (eff_payload, ov_data, planner_eval):
            if not isinstance(src, Mapping):
                continue
            if not pref_pid and isinstance(src.get("point_id"), str) and src["point_id"].strip():
                pref_pid = src["point_id"].strip()
            if not pref_topo and isinstance(src.get("topology"), str) and src["topology"].strip():
                pref_topo = src["topology"].strip()
            if (
                not pref_dep
                and isinstance(src.get("deployment"), str)
                and src["deployment"].strip()
            ):
                pref_dep = src["deployment"].strip().lower()

        upstream_src_label, upstream_eval = self._inherit_upstream_sweep_config(
            task,
            target_task_id,
            graph_tasks=graph_tasks,
            preferred_point_id=pref_pid,
            preferred_topology=pref_topo,
            preferred_deployment=pref_dep,
        )

        ordered_tiers: list[tuple[str, Mapping[str, Any]]] = [
            ("optimizer_decision", eff_payload),
            ("candidate_overlay", ov_data),
            ("planner_task", planner_eval),
        ]
        if upstream_eval:
            ordered_tiers.append((upstream_src_label or "upstream_sweep_plan", upstream_eval))

        config_source = ""
        resolved_disagg_spec: dict[str, Any] | None = None
        resolved_base_config_path: Path | None = None
        resolved_serving_config: dict[str, Any] | None = None
        matched_seed_name = ""
        explicit_config_match = False
        explicit_config_path: Path | None = None

        # Level 1 & Level 2: First tier providing a primary config locks Agg vs Disagg cleanly.
        for label, tier_map in ordered_tiers:
            if not _has_primary_eval_config(tier_map):
                continue
            config_source = label
            explicit_config_match = True
            raw_ds = tier_map.get("disagg_spec")
            if isinstance(raw_ds, Mapping) and raw_ds:
                resolved_disagg_spec = copy.deepcopy(dict(raw_ds))
                disagg_path = out_dir / "disagg_spec.yaml"
                write_text_atomic(
                    disagg_path,
                    yaml.safe_dump(resolved_disagg_spec, sort_keys=False, allow_unicode=True),
                )
                self.log(
                    f"[check-runner] resolved disagg_spec (source={label}) for "
                    f"{target_task_id} -> {disagg_path}"
                )
                break

            raw_cfg: Any = None
            for cfg_key in ("base_config_path", "serving_config", "base_config", "seed_config"):
                val = tier_map.get(cfg_key)
                if (isinstance(val, Mapping) and val) or (
                    isinstance(val, (str, Path)) and str(val).strip()
                ):
                    raw_cfg = val
                    break
            cfg_path, cfg_dict, cfg_name = self._materialize_serving_config_value(
                raw_cfg, out_dir=out_dir, tree=tree
            )
            resolved_base_config_path = cfg_path
            explicit_config_path = cfg_path if isinstance(raw_cfg, (str, Path)) else None
            resolved_serving_config = cfg_dict
            matched_seed_name = cfg_name
            if cfg_path is not None:
                self.log(
                    f"[check-runner] resolved serving_config (source={label}) for "
                    f"{target_task_id} -> {cfg_path}"
                )
            break

        # Level 3: Minimal backward-compatible seed_configs fallback ONLY when Levels 1 & 2 omit config.
        if not explicit_config_match:
            (
                matched_seed_name,
                matched_seed_dict,
                explicit_seed_match,
                explicit_config_path,
            ) = self._select_candidate_seed_config(
                task,
                target_task_id,
                tree,
                eff_payload=eff_payload,
                task_meta=planner_eval,
            )
            explicit_config_match = explicit_seed_match
            resolved_serving_config = matched_seed_dict
            resolved_base_config_path = explicit_config_path
            if (
                resolved_base_config_path is None
                and explicit_seed_match
                and matched_seed_dict is not None
            ):
                serialized = _serialize_seed_config_mapping(matched_seed_dict)
                if serialized.strip():
                    cfg_path = out_dir / "base_serving_config.yaml"
                    write_text_atomic(cfg_path, serialized)
                    resolved_base_config_path = cfg_path
                    config_source = f"seed_fallback:{matched_seed_name}"
                    self.log(
                        f"[check-runner] selected seed_config={matched_seed_name!r} for "
                        f"{target_task_id} -> {cfg_path}"
                    )

        return {
            "config_source": config_source,
            "ordered_sources": tuple(m for _, m in ordered_tiers if isinstance(m, Mapping) and m),
            "planner_eval": planner_eval,
            "upstream_eval": upstream_eval,
            "target_graph_task": target_graph_task,
            "matched_seed_name": matched_seed_name,
            "serving_config": resolved_serving_config,
            "explicit_config_match": explicit_config_match,
            "explicit_config_path": explicit_config_path,
            "base_config_path": resolved_base_config_path,
            "disagg_spec": resolved_disagg_spec,
        }

    def _resolve_bench_target(
        self,
        task: PerfTask | None,
        target_task_id: str,
        *,
        eff_payload: Mapping[str, Any],
        task_meta: Mapping[str, Any],
        matched_seed_name: str,
        matched_seed_dict: Mapping[str, Any] | None,
        explicit_seed_match: bool,
        extra_sources: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, Any]:
        """Resolve ``concurrency``, ``point_id``, ``topology``, and ``regime`` for benchmarking."""
        explicit_point_id = ""
        explicit_conc: int | None = None
        explicit_topo = ""
        explicit_regime = ""
        all_sources = extra_sources if extra_sources else (eff_payload, task_meta)
        for src in all_sources:
            if not isinstance(src, Mapping):
                continue
            if not explicit_point_id:
                raw_pid = src.get("point_id")
                if isinstance(raw_pid, str) and raw_pid.strip():
                    explicit_point_id = raw_pid.strip()
            if explicit_conc is None:
                explicit_conc = _positive_int(src.get("concurrency"))
            if not explicit_topo:
                raw_topo = src.get("topology")
                if isinstance(raw_topo, str) and raw_topo.strip() and raw_topo.strip() != "default":
                    explicit_topo = raw_topo.strip()
            if not explicit_regime:
                raw_reg = src.get("regime")
                if isinstance(raw_reg, str) and raw_reg.strip() and raw_reg.strip() != "default":
                    explicit_regime = raw_reg.strip()

        frontier = self.blackboard.load_frontier()
        anchor_points = [
            pt
            for pt in frontier.points
            if pt.status in ("baseline", "verified", "provisional")
            and pt.x_value is not None
            and pt.y_value is not None
        ]
        if not anchor_points:
            anchor_points = [
                pt for pt in frontier.points if pt.status in ("baseline", "verified", "provisional")
            ]

        chosen_pt: OperatingPoint | None = None
        # 1. Exact point_id lookup from explicit metadata or target_task_id.
        if explicit_point_id:
            for pt in anchor_points:
                if pt.id == explicit_point_id:
                    chosen_pt = pt
                    break
        if chosen_pt is None:
            for pt in anchor_points:
                if pt.id == target_task_id or (task is not None and pt.id in (task.id, task.ref)):
                    chosen_pt = pt
                    break

        # 2. Token match against anchor point IDs in task id / ref / goal (longest match wins).
        if chosen_pt is None and anchor_points:
            search_text = " ".join(
                p
                for p in (
                    target_task_id,
                    task.id if task is not None else "",
                    task.ref if task is not None else "",
                    task.goal if task is not None else "",
                )
                if p
            )
            id_matches = [
                pt for pt in anchor_points if pt.id and _token_in_text(pt.id, search_text)
            ]
            if id_matches:
                id_matches.sort(key=lambda pt: len(pt.id), reverse=True)
                chosen_pt = id_matches[0]

        # 3. Topology / serving_config anchor match (lowest valid concurrency on same topology).
        if chosen_pt is None and anchor_points:
            seeds = self._load_seed_configs()
            eff_seed_name = matched_seed_name
            eff_seed_dict = matched_seed_dict
            if not eff_seed_name and eff_seed_dict is None and seeds:
                eff_seed_name, eff_seed_dict = seeds[0]

            topo_matches: list[OperatingPoint] = []
            if eff_seed_name or eff_seed_dict is not None:
                topo_matches = [
                    pt
                    for pt in anchor_points
                    if _point_matches_seed(pt, eff_seed_name, eff_seed_dict)
                ]
            elif explicit_topo:
                topo_l = explicit_topo.lower()
                topo_matches = [
                    pt
                    for pt in anchor_points
                    if pt.topology.lower() == topo_l or topo_l in pt.id.lower()
                ]

            if topo_matches:
                if explicit_conc is not None:
                    exact_c = [
                        pt for pt in topo_matches if _positive_int(pt.concurrency) == explicit_conc
                    ]
                    chosen_pt = exact_c[0] if exact_c else None
                if chosen_pt is None:
                    with_conc = [
                        pt for pt in topo_matches if _positive_int(pt.concurrency) is not None
                    ]
                    if with_conc:
                        chosen_pt = min(
                            with_conc,
                            key=lambda pt: (_positive_int(pt.concurrency) or 10**9, pt.id),
                        )
                    else:
                        chosen_pt = topo_matches[0]
            elif not explicit_seed_match and not explicit_topo:
                # Only fall back to arbitrary frontier points when no conflicting topology was selected.
                if frontier.active_targets:
                    by_id = {pt.id: pt for pt in anchor_points}
                    for target_pt_id in frontier.active_targets:
                        if target_pt_id in by_id:
                            chosen_pt = by_id[target_pt_id]
                            break
                if chosen_pt is None:
                    with_conc = [
                        pt for pt in anchor_points if _positive_int(pt.concurrency) is not None
                    ]
                    if with_conc:
                        chosen_pt = min(
                            with_conc,
                            key=lambda pt: (_positive_int(pt.concurrency) or 10**9, pt.id),
                        )

        resolved_point_id = explicit_point_id or (chosen_pt.id if chosen_pt is not None else "")
        resolved_conc = explicit_conc
        if resolved_conc is None and chosen_pt is not None:
            resolved_conc = _positive_int(chosen_pt.concurrency)
        resolved_topo = explicit_topo
        if not resolved_topo and chosen_pt is not None and chosen_pt.topology.strip():
            if chosen_pt.topology.strip() != "default":
                resolved_topo = chosen_pt.topology.strip()
        if not resolved_topo and explicit_seed_match and matched_seed_name:
            resolved_topo = matched_seed_name
        resolved_regime = explicit_regime
        if not resolved_regime and chosen_pt is not None and chosen_pt.regime.strip():
            if chosen_pt.regime.strip() != "default":
                resolved_regime = chosen_pt.regime.strip()

        out: dict[str, Any] = {}
        if resolved_conc is not None:
            out["concurrency"] = resolved_conc
        if resolved_point_id:
            out["point_id"] = resolved_point_id
        if resolved_topo:
            out["topology"] = resolved_topo
        if resolved_regime:
            out["regime"] = resolved_regime
        if matched_seed_name:
            out["seed_name"] = matched_seed_name
        if chosen_pt is not None and chosen_pt.deployment.strip().lower() == "disagg":
            out["deployment"] = "disagg"
        return out

    def _resolve_invocation_gpus_and_disagg(
        self,
        *,
        task: PerfTask | None,
        eff_payload: Mapping[str, Any],
        task_meta: Mapping[str, Any],
        ov_data: Mapping[str, Any],
        matched_seed_dict: Mapping[str, Any] | None,
        explicit_seed_match: bool,
        explicit_config_path: Path | None,
        target_meta: Mapping[str, Any] | None = None,
        ordered_sources: Sequence[Mapping[str, Any]] = (),
        resolved_disagg_spec: Mapping[str, Any] | None = None,
        primary_config_locked: bool = False,
        tree: Path | None = None,
        target_graph_task: PerfTask | None = None,
    ) -> tuple[int | None, str | None, dict[str, Any] | None]:
        """Compute ``(gpus, deployment, disagg_spec)`` for bench/profile execution calls."""
        extra_dirs: tuple[Path, ...] = (tree,) if tree is not None else ()
        resolver = lambda ref: self._config_ref_gpus(ref, extra_dirs=extra_dirs)  # noqa: E731
        sources = tuple(ordered_sources) if ordered_sources else (eff_payload, task_meta, ov_data)
        if isinstance(resolved_disagg_spec, Mapping) and resolved_disagg_spec:
            deployment: str | None = "disagg"
            disagg_spec: dict[str, Any] | None = copy.deepcopy(dict(resolved_disagg_spec))
        elif primary_config_locked:
            deployment = "agg"
            disagg_spec = None
        else:
            deployment, disagg_spec = _extract_deployment_and_disagg_spec(
                *sources,
                matched_seed_dict,
                target_meta,
            )
        if disagg_spec is not None:
            gpus = _extract_disagg_spec_gpus(disagg_spec, resolve_config_gpus=resolver)
            if gpus is None:
                for src in (*sources, target_meta):
                    gpus = _extract_gpus_from_mapping(src, resolve_config_gpus=resolver)
                    if gpus is not None:
                        break
            if gpus is None:
                gpus = _extract_task_gpus(task) or _extract_task_gpus(target_graph_task)
            if gpus is None:
                gpus = self._resolve_num_gpus(point_meta=target_meta, task=task)
            return gpus, "disagg", disagg_spec

        if deployment == "disagg":
            gpus = None
            for src in (*sources, target_meta):
                gpus = _extract_gpus_from_mapping(src, resolve_config_gpus=resolver)
                if gpus is not None:
                    break
            if gpus is None:
                gpus = _extract_task_gpus(task) or _extract_task_gpus(target_graph_task)
            if gpus is None:
                gpus = self._resolve_num_gpus(point_meta=target_meta, task=task)
            return gpus, "disagg", None

        raw_patch = ov_data.get("serving_config_patch") if isinstance(ov_data, Mapping) else None
        ov_patch: Mapping[str, Any] = raw_patch if isinstance(raw_patch, Mapping) else {}
        ov_has_parallel = any(
            k in ov_patch
            for k in (
                "tensor_parallel_size",
                "tp_size",
                "tp",
                "pipeline_parallel_size",
                "pp_size",
                "pp",
                "context_parallel_size",
                "cp_size",
                "cp",
            )
        )

        def _merged_cfg_gpus(base_cfg: Mapping[str, Any] | None) -> int | None:
            merged: dict[str, Any] = dict(base_cfg) if isinstance(base_cfg, Mapping) else {}
            merged.update(ov_patch)
            return _extract_gpus_from_mapping(merged, resolve_config_gpus=resolver)

        base_cfg: dict[str, Any] | None = None
        if explicit_config_path is not None and explicit_config_path.is_file():
            try:
                loaded = yaml.safe_load(explicit_config_path.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError):
                loaded = None
            if isinstance(loaded, Mapping):
                base_cfg = dict(loaded)
        elif matched_seed_dict is not None:
            base_cfg = dict(matched_seed_dict)

        gpus: int | None = None
        if explicit_seed_match or ov_has_parallel:
            if base_cfg is None:
                seeds = self._load_seed_configs()
                if seeds:
                    base_cfg = dict(seeds[0][1])
            gpus = _merged_cfg_gpus(base_cfg)
        if gpus is None:
            for src in sources:
                gpus = _extract_gpus_from_mapping(src, resolve_config_gpus=resolver)
                if gpus is not None:
                    break
        if gpus is None:
            if base_cfg is None:
                seeds = self._load_seed_configs()
                if seeds:
                    base_cfg = dict(seeds[0][1])
            gpus = _merged_cfg_gpus(base_cfg)
        if gpus is None:
            gpus = _extract_task_gpus(task) or _extract_task_gpus(target_graph_task)
        if gpus is None:
            gpus = self._resolve_num_gpus(point_meta=target_meta, task=task)
        return gpus, deployment, None

    def _bench_invoke_ctx(
        self,
        task: PerfTask | None,
        target_task_id: str,
        tree: Path,
        branch: str,
        tip_sha: str,
        *,
        paired_ab: bool = False,
        out_dir: Path | None = None,
        base_payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        overlay_path = tree / "candidate_overlay.yaml"
        ov_data = self._read_overlay_mapping(tree)
        bench_out_dir = (
            out_dir
            if out_dir is not None
            else (self.workspace / TASKS_DIRNAME / target_task_id / "bench")
        )
        eff_payload: Mapping[str, Any] = (
            base_payload
            if isinstance(base_payload, Mapping) and base_payload
            else (self._read_task_receipt(target_task_id) or {})
        )

        plan = self._resolve_eval_config_plan(
            task,
            target_task_id,
            tree,
            out_dir=bench_out_dir,
            eff_payload=eff_payload,
            ov_data=ov_data,
        )
        matched_seed_name = str(plan["matched_seed_name"])
        matched_seed_dict = plan["serving_config"]
        explicit_config_match = bool(plan["explicit_config_match"])
        explicit_config_path = plan["explicit_config_path"]
        resolved_base_config_path = plan["base_config_path"]
        ordered_sources = plan["ordered_sources"]
        planner_eval = plan["planner_eval"]

        target_meta = self._resolve_bench_target(
            task,
            target_task_id,
            eff_payload=eff_payload,
            task_meta=planner_eval,
            matched_seed_name=matched_seed_name,
            matched_seed_dict=matched_seed_dict,
            explicit_seed_match=explicit_config_match,
            extra_sources=ordered_sources,
        )
        resolved_gpus, resolved_deployment, resolved_disagg_spec = (
            self._resolve_invocation_gpus_and_disagg(
                task=task,
                eff_payload=eff_payload,
                task_meta=planner_eval,
                ov_data=ov_data,
                matched_seed_dict=matched_seed_dict,
                explicit_seed_match=explicit_config_match,
                explicit_config_path=explicit_config_path,
                target_meta=target_meta,
                ordered_sources=ordered_sources,
                resolved_disagg_spec=plan["disagg_spec"],
                primary_config_locked=bool(
                    plan["config_source"]
                    and not str(plan["config_source"]).startswith("seed_fallback:")
                ),
                tree=tree,
                target_graph_task=plan["target_graph_task"],
            )
        )

        ctx: dict[str, Any] = {
            "task": task
            or PerfTask(id=target_task_id, kind="verify_and_land", goal=target_task_id),
            "wf": self,
            "workflow": self,
            "task_id": target_task_id,
            "repo_path": tree,
            "worktree": tree,
            "tree": tree,
            "branch": branch,
            "commit_sha": tip_sha,
            "overlay_path": overlay_path if overlay_path.is_file() else None,
            "paired_ab": paired_ab,
            "workspace": self.workspace,
            "runner_dir": self.workspace / RUNNER_DIRNAME,
            "out_dir": bench_out_dir,
        }
        if resolved_base_config_path is not None:
            ctx["base_config_path"] = resolved_base_config_path
        if (
            isinstance(matched_seed_dict, Mapping)
            and explicit_config_match
            and resolved_disagg_spec is None
        ):
            ctx["serving_config"] = copy.deepcopy(dict(matched_seed_dict))
        for key in ("concurrency", "point_id", "topology", "regime", "seed_name"):
            if key in target_meta:
                ctx[key] = target_meta[key]
        if resolved_gpus is not None:
            ctx["gpus"] = resolved_gpus
        if resolved_deployment == "disagg":
            ctx["deployment"] = "disagg"
        if resolved_disagg_spec is not None:
            ctx["disagg_spec"] = copy.deepcopy(dict(resolved_disagg_spec))
        if paired_ab:
            base_repo = (
                self.integrator.repo
                if self.integrator is not None
                else Path(self.task_spec.identity.trtllm_repo_path)
            )
            base_sha = (
                _git_stdout(base_repo, "merge-base", "HEAD", tip_sha)
                or _git_stdout(base_repo, "rev-parse", "HEAD")
                or ""
            )
            ctx["baseline_repo_path"] = base_repo
            if base_sha:
                ctx["baseline_commit_sha"] = base_sha
        return ctx

    def _build_and_sign_bench_receipt(
        self,
        task: PerfTask | None,
        target_task_id: str,
        tip_sha: str,
        raw_res: dict[str, Any],
        *,
        ab_runner_fn: Callable[..., Any] | None = None,
        invoke_ctx: Mapping[str, Any] | None = None,
        bench_out_dir: Path | None = None,
        allow_async_paired_ab: bool = False,
    ) -> tuple[BenchReceipt | None, bool]:
        """Parse harness metrics, evaluate stats/logits, and sign HMAC ``BenchReceipt``.

        Returns ``(receipt, needs_async_paired_ab)``.
        """
        if self.preflight_result is None or self._receipt_hmac_key is None or not raw_res:
            return None, False

        ctx_map = invoke_ctx if isinstance(invoke_ctx, Mapping) else {}
        point_id = str(raw_res.get("point_id") or ctx_map.get("point_id") or target_task_id)
        regime = str(raw_res.get("regime") or ctx_map.get("regime") or "default")
        deployment = str(raw_res.get("deployment") or ctx_map.get("deployment") or "agg")
        topology = str(raw_res.get("topology") or ctx_map.get("topology") or "default")
        num_gpus = self._resolve_num_gpus(raw_res=raw_res, point_meta=ctx_map, task=task)
        raw_conc = raw_res.get("concurrency")
        if raw_conc is None:
            raw_conc = ctx_map.get("concurrency")
        concurrency = (
            int(raw_conc) if isinstance(raw_conc, int) and not isinstance(raw_conc, bool) else None
        )

        provenance_failed = raw_res.get("provenance_ok") is False
        provenance_detail = ""
        if provenance_failed:
            detail_hint = str(raw_res.get("detail") or "").strip()
            provenance_detail = (
                f"provenance_ok=False for {target_task_id}@{tip_sha[:8]} "
                "(staged commit mismatch)" + (f": {detail_hint}" if detail_hint else "")
            )
            self.log(
                f"[check-runner] provenance_ok=False for {target_task_id}@{tip_sha[:8]} "
                "(staged commit mismatch)" + (f"; detail={detail_hint}" if detail_hint else "")
            )

        artifact_paths = _extract_artifact_paths(
            raw_res.get("artifact_paths") or raw_res.get("artifacts")
        )
        try:
            cand_samples, cand_arts, cand_failed, cand_fatal = self._parse_samples_from_result(
                raw_res,
                paths_keys=("candidate_output_paths", "raw_result_paths"),
                single_path_keys=(
                    "harness_output_path",
                    "bench_json_path",
                    "candidate_output_path",
                    "result_path",
                ),
                point_id=point_id,
                regime=regime,
                topology=topology,
                concurrency=concurrency,
                num_gpus=num_gpus,
            )
            ctrl_samples, ctrl_arts, ctrl_failed, ctrl_fatal = self._parse_samples_from_result(
                raw_res,
                paths_keys=("control_output_paths",),
                single_path_keys=("control_output_path",),
                point_id=point_id,
                regime=regime,
                topology=topology,
                concurrency=concurrency,
                num_gpus=num_gpus,
            )
        except HarnessParseError as exc:
            self.log(f"[check-runner] failed parsing harness output for {target_task_id}: {exc}")
            if not provenance_failed:
                return None, False
            cand_samples, cand_arts, cand_failed, cand_fatal = [], [], 0, 1
            ctrl_samples, ctrl_arts, ctrl_failed, ctrl_fatal = [], [], 0, 0

        for p in (*cand_arts, *ctrl_arts):
            if p not in artifact_paths:
                artifact_paths.append(p)

        if not cand_samples:
            x_raw = raw_res.get("x_value")
            y_raw = raw_res.get("y_value")
            if isinstance(x_raw, (int, float)) and isinstance(y_raw, (int, float)):
                cand_failed = int(raw_res.get("failed_requests", 0) or 0)
                cand_fatal = int(raw_res.get("fatal_errors", 0) or 0)
                cand_samples = [
                    BenchSample(
                        point_id=point_id,
                        regime=regime,
                        x_value=float(x_raw),
                        y_value=float(y_raw),
                        failed_requests=cand_failed,
                        fatal_errors=cand_fatal,
                        topology=topology,
                        concurrency=concurrency,
                    )
                ]
        if not cand_samples:
            if not provenance_failed:
                self.log(
                    f"[check-runner] no candidate benchmark samples parsed for "
                    f"{target_task_id}@{tip_sha[:8]} (rc={raw_res.get('rc')}, "
                    f"ok={raw_res.get('ok')}, provenance_ok={raw_res.get('provenance_ok')}, "
                    f"raw_result_paths={len(raw_res.get('raw_result_paths') or ())}, "
                    f"control_output_paths={len(raw_res.get('control_output_paths') or ())}); "
                    "skipping BenchReceipt issuance"
                )
                return None, False
            failed_requests = max(
                cand_failed + ctrl_failed, int(raw_res.get("failed_requests", 0) or 0)
            )
            fatal_errors = max(cand_fatal + ctrl_fatal, int(raw_res.get("fatal_errors", 0) or 0), 1)
            tier_raw = str(raw_res.get("tier") or "tier1_fast")
            tier = tier_raw if tier_raw in ("tier1_fast", "tier2_authoritative") else "tier1_fast"
            metrics_payload: dict[str, Any] = {
                "point_id": point_id,
                "regime": regime,
                "deployment": deployment,
                "topology": topology,
                "gpus": num_gpus or int(raw_res.get("gpus") or 1),
                "concurrency": raw_conc if raw_conc is not None else 1,
                "config_hash": str(raw_res.get("config_hash") or tip_sha[:10]),
                "stat_verdict": "FAIL_PROVENANCE",
                "stat_reason": provenance_detail,
                "provenance_failure_reason": provenance_detail,
            }
            for prov_key, prov_val in _extract_site_provenance(raw_res).items():
                metrics_payload.setdefault(prov_key, prov_val)
            receipt = _sign_receipt_compat(
                BenchReceipt(
                    receipt_id=str(
                        raw_res.get("receipt_id") or f"rcpt-{target_task_id}-{tip_sha[:8]}"
                    ),
                    tier=tier,  # type: ignore[arg-type]
                    commit_sha=tip_sha,
                    scenario_sha1=self.task_spec.scenario.scenario_sha1,
                    adapter_sha1=self.preflight_result.runner_manifest.adapter_sha1,
                    hygiene_ok=True,
                    gpu_used=bool(raw_res.get("gpu_used", True)),
                    provenance_ok=False,
                    evidence_kind=str(raw_res.get("evidence_kind") or "single_arm_bench"),
                    verdict="FAIL_PROVENANCE",
                    logits_check_ok=None,
                    failed_requests=failed_requests,
                    fatal_errors=fatal_errors,
                    metrics=metrics_payload,
                    artifact_paths=tuple(dict.fromkeys(artifact_paths)),
                ),
                hmac_key=self._receipt_hmac_key,
            )
            out_path = self.workspace / RECEIPTS_DIRNAME / f"{target_task_id}.json"
            write_receipt_json(out_path, receipt)
            self.log(
                f"[check-runner] issued rejected HMAC BenchReceipt for {target_task_id}@{tip_sha[:8]}: "
                f"verdict={receipt.verdict}, provenance_ok=False, path={out_path}"
            )
            return receipt, False

        if raw_res.get("ok") is False:
            cand_fatal = max(cand_fatal, 1)

        submission_invalid_reasons: list[str] = []
        for sample in cand_samples:
            if _is_submission_invalid(sample.extra_metrics):
                submission_invalid_reasons.append(
                    _format_submission_invalid_reason(
                        sample.extra_metrics, label=f"candidate {point_id}"
                    )
                )
        for sample in ctrl_samples:
            if _is_submission_invalid(sample.extra_metrics):
                submission_invalid_reasons.append(
                    _format_submission_invalid_reason(
                        sample.extra_metrics, label=f"control {point_id}"
                    )
                )
        if _is_submission_invalid(raw_res):
            submission_invalid_reasons.append(
                _format_submission_invalid_reason(raw_res, label=f"candidate {point_id}")
            )
        elif _is_submission_invalid(raw_res.get("extra_metrics")):
            submission_invalid_reasons.append(
                _format_submission_invalid_reason(
                    raw_res.get("extra_metrics"), label=f"candidate {point_id}"
                )
            )

        noise_cfg = self.task_spec.gates.noise
        noise_policy = NoisePolicy(
            min_rel_pct=noise_cfg.min_rel_pct,
            gray_zone_pct=noise_cfg.gray_zone_pct,
            tradeoff_net_pct=noise_cfg.tradeoff_net_pct,
            max_tradeoff_regress_pct=noise_cfg.max_tradeoff_regress_pct,
        )
        used_paired_ab = False
        is_full_pareto = self.task_spec.objective.mode == "full_pareto"
        if ctrl_samples:
            used_paired_ab = True
            stat_verdict = judge_paired_ab_3se(
                ctrl_samples, cand_samples, policy=noise_policy, pareto_2d=is_full_pareto
            )
        else:
            cached_base = self._cached_baseline_sample(point_id, regime, raw_res, num_gpus=num_gpus)
            stat_verdict = judge_single_arm_vs_cache(
                cand_samples[0],
                cached_base,
                policy=noise_policy,
                pareto_2d=is_full_pareto,
            )
            if (
                not submission_invalid_reasons
                and not provenance_failed
                and stat_verdict.verdict == "NEED_PAIRED_AB"
            ):
                if allow_async_paired_ab:
                    return None, True
                if (
                    ab_runner_fn is not None
                    and invoke_ctx is not None
                    and bench_out_dir is not None
                    and _fn_accepts_param(ab_runner_fn, "paired_ab")
                ):
                    ab_out = _invoke_flexible(
                        ab_runner_fn,
                        **{**invoke_ctx, "paired_ab": True, "out_dir": bench_out_dir / "paired_ab"},
                    )
                    ab_res = _as_result_mapping(ab_out)
                    if ab_res:
                        ab_num_gpus = _extract_gpus_from_mapping(ab_res) or num_gpus
                        ab_cand, ab_cand_arts, ab_cf, ab_cft = self._parse_samples_from_result(
                            ab_res,
                            paths_keys=("candidate_output_paths", "raw_result_paths"),
                            single_path_keys=("harness_output_path", "candidate_output_path"),
                            point_id=point_id,
                            regime=regime,
                            topology=topology,
                            concurrency=concurrency,
                            num_gpus=ab_num_gpus,
                        )
                        ab_ctrl, ab_ctrl_arts, ab_bf, ab_bft = self._parse_samples_from_result(
                            ab_res,
                            paths_keys=("control_output_paths",),
                            single_path_keys=("control_output_path", "baseline_output_path"),
                            point_id=point_id,
                            regime=regime,
                            topology=topology,
                            concurrency=concurrency,
                            num_gpus=ab_num_gpus,
                        )
                        for p in (*ab_cand_arts, *ab_ctrl_arts):
                            if p not in artifact_paths:
                                artifact_paths.append(p)
                        if ab_ctrl and ab_cand:
                            used_paired_ab = True
                            cand_samples = ab_cand
                            ctrl_samples = ab_ctrl
                            cand_failed, cand_fatal = ab_cf, ab_cft
                            ctrl_failed, ctrl_fatal = ab_bf, ab_bft
                            for sample in cand_samples:
                                if _is_submission_invalid(sample.extra_metrics):
                                    submission_invalid_reasons.append(
                                        _format_submission_invalid_reason(
                                            sample.extra_metrics, label=f"candidate {point_id}"
                                        )
                                    )
                            for sample in ctrl_samples:
                                if _is_submission_invalid(sample.extra_metrics):
                                    submission_invalid_reasons.append(
                                        _format_submission_invalid_reason(
                                            sample.extra_metrics, label=f"control {point_id}"
                                        )
                                    )
                            stat_verdict = judge_paired_ab_3se(
                                ctrl_samples,
                                cand_samples,
                                policy=noise_policy,
                                pareto_2d=is_full_pareto,
                            )
                        if _is_submission_invalid(ab_res):
                            submission_invalid_reasons.append(
                                _format_submission_invalid_reason(
                                    ab_res, label=f"candidate {point_id}"
                                )
                            )
                        elif _is_submission_invalid(ab_res.get("extra_metrics")):
                            submission_invalid_reasons.append(
                                _format_submission_invalid_reason(
                                    ab_res.get("extra_metrics"), label=f"candidate {point_id}"
                                )
                            )
                        for k in (
                            "logits_control_path",
                            "logits_candidate_path",
                            "logits_result_path",
                            "logits_check_ok",
                            "site_id",
                            "interconnect_class",
                        ):
                            if k in ab_res and (
                                k not in raw_res or not str(raw_res.get(k) or "").strip()
                            ):
                                raw_res[k] = ab_res[k]

        # Optional L1 logits_check verification (supports raw sample pairs or pre-evaluated JSON).
        logits_check_ok: bool | None = None
        logits_summary: dict[str, Any] | None = None
        ctrl_logits_samples = raw_res.get("logits_control_samples")
        cand_logits_samples = raw_res.get("logits_candidate_samples")
        ctrl_logits_path = raw_res.get("logits_control_path")
        cand_logits_path = raw_res.get("logits_candidate_path")
        logits_result_path = raw_res.get("logits_result_path")
        if ctrl_logits_samples is None and isinstance(ctrl_logits_path, (str, Path)):
            clp = Path(ctrl_logits_path)
            if not clp.is_absolute():
                clp = self.workspace / clp
            if clp.is_file():
                ctrl_logits_samples = load_logits_samples(clp)
                artifact_paths.append(str(clp))
        if cand_logits_samples is None and isinstance(cand_logits_path, (str, Path)):
            dlp = Path(cand_logits_path)
            if not dlp.is_absolute():
                dlp = self.workspace / dlp
            if dlp.is_file():
                cand_logits_samples = load_logits_samples(dlp)
                artifact_paths.append(str(dlp))

        if ctrl_logits_samples is not None and cand_logits_samples is not None:
            l1_acc = self.task_spec.gates.accuracy.l1_fast
            logits_res = evaluate_logits_check(
                ctrl_logits_samples,  # type: ignore[arg-type]
                cand_logits_samples,  # type: ignore[arg-type]
                max_mean_kl=l1_acc.logits_kl_max,
            )
            logits_check_ok = logits_res.passed
            logits_summary = logits_res.to_dict()
        elif isinstance(logits_result_path, (str, Path)) and str(logits_result_path).strip():
            lrp = Path(logits_result_path)
            if not lrp.is_absolute():
                lrp = self.workspace / lrp
            if lrp.is_file():
                artifact_paths.append(str(lrp))
                raw_lr = read_json(lrp)
                if raw_lr is not None and isinstance(raw_lr.get("passed"), bool):
                    logits_check_ok = bool(raw_lr["passed"])
                    logits_summary = dict(raw_lr)
        elif isinstance(raw_res.get("logits_check_ok"), bool):
            logits_check_ok = bool(raw_res["logits_check_ok"])

        failed_requests = max(
            cand_failed + ctrl_failed, int(raw_res.get("failed_requests", 0) or 0)
        )
        fatal_errors = max(cand_fatal + ctrl_fatal, int(raw_res.get("fatal_errors", 0) or 0))
        verdict_str = str(stat_verdict.verdict)
        if (
            verdict_str == "NEED_PAIRED_AB"
            and bool(raw_res.get("is_baseline_anchor"))
            and failed_requests == 0
            and fatal_errors == 0
            and not submission_invalid_reasons
        ):
            verdict_str = "PASS"

        combined_sub_reason = ""
        if submission_invalid_reasons:
            verdict_str = "FAIL_SUBMISSION_INVALID"
            combined_sub_reason = "; ".join(dict.fromkeys(submission_invalid_reasons))
            self.log(f"[check-runner] rejecting {target_task_id}: {combined_sub_reason}")

        combined_reject_reason = combined_sub_reason
        if provenance_failed:
            if not combined_sub_reason:
                verdict_str = "FAIL_PROVENANCE"
            combined_reject_reason = (
                f"{provenance_detail}; {combined_sub_reason}"
                if combined_sub_reason
                else provenance_detail
            )

        tier_raw = str(raw_res.get("tier") or "tier1_fast")
        tier = tier_raw if tier_raw in ("tier1_fast", "tier2_authoritative") else "tier1_fast"
        evidence_kind = str(
            raw_res.get("evidence_kind") or ("paired_ab" if used_paired_ab else "single_arm_bench")
        )
        metrics_payload: dict[str, Any] = {
            "point_id": point_id,
            "regime": regime,
            "deployment": deployment,
            "topology": topology,
            "gpus": num_gpus or int(raw_res.get("gpus") or 1),
            "concurrency": raw_conc if raw_conc is not None else 1,
            "config_hash": str(raw_res.get("config_hash") or tip_sha[:10]),
            "x_value": stat_verdict.x_value
            if stat_verdict.x_value is not None
            else cand_samples[0].x_value,
            "y_value": stat_verdict.y_value
            if stat_verdict.y_value is not None
            else cand_samples[0].y_value,
            "stat_verdict": verdict_str
            if (combined_sub_reason or provenance_failed)
            else stat_verdict.verdict,
            "stat_reason": combined_reject_reason or stat_verdict.reason,
        }
        if provenance_failed:
            metrics_payload["provenance_failure_reason"] = provenance_detail
        if combined_sub_reason:
            metrics_payload["submission_valid"] = False
            metrics_payload["submission_invalid_reason"] = combined_sub_reason
        elif "submission_valid" in cand_samples[0].extra_metrics:
            metrics_payload["submission_valid"] = True
        if stat_verdict.rel_delta_pct is not None:
            metrics_payload["claimed_gain_pct"] = round(stat_verdict.rel_delta_pct, 4)
            metrics_payload["rel_delta_pct"] = round(stat_verdict.rel_delta_pct, 4)
        if logits_summary is not None:
            metrics_payload["logits_mean_kl"] = logits_summary.get("mean_kl")
            metrics_payload["logits_top1_match_rate"] = logits_summary.get("top1_match_rate")
            if isinstance(logits_summary.get("max_tokens"), int):
                metrics_payload["l1_max_tokens"] = int(logits_summary["max_tokens"])
            pk_info = logits_summary.get("passkey")
            if isinstance(pk_info, Mapping) and pk_info.get("enabled"):
                metrics_payload["l1_passkey_passed"] = bool(pk_info.get("passed"))
                if isinstance(pk_info.get("max_length_tokens"), int):
                    metrics_payload["l1_passkey_max_length"] = int(pk_info["max_length_tokens"])
        for prov_key, prov_val in _extract_site_provenance(raw_res).items():
            metrics_payload.setdefault(prov_key, prov_val)

        receipt = _sign_receipt_compat(
            BenchReceipt(
                receipt_id=str(raw_res.get("receipt_id") or f"rcpt-{target_task_id}-{tip_sha[:8]}"),
                tier=tier,  # type: ignore[arg-type]
                commit_sha=tip_sha,
                scenario_sha1=self.task_spec.scenario.scenario_sha1,
                adapter_sha1=self.preflight_result.runner_manifest.adapter_sha1,
                hygiene_ok=True,
                gpu_used=bool(raw_res.get("gpu_used", True)),
                provenance_ok=bool(raw_res.get("provenance_ok", True)),
                evidence_kind=evidence_kind,
                verdict=verdict_str,
                logits_check_ok=logits_check_ok,
                failed_requests=failed_requests,
                fatal_errors=fatal_errors,
                metrics=metrics_payload,
                artifact_paths=tuple(dict.fromkeys(artifact_paths)),
            ),
            hmac_key=self._receipt_hmac_key,
        )
        out_path = self.workspace / RECEIPTS_DIRNAME / f"{target_task_id}.json"
        write_receipt_json(out_path, receipt)
        self.log(
            f"[check-runner] issued HMAC BenchReceipt for {target_task_id}@{tip_sha[:8]}: "
            f"verdict={receipt.verdict}, logits_ok={receipt.logits_check_ok}, path={out_path}"
        )
        return receipt, False

    def _maybe_submit_async_bench_candidate(
        self,
        task: PerfTask,
        target_task_id: str,
        tree: Path,
        branch: str,
        *,
        approved_paths: Sequence[str] = (),
        approval_note: str = "",
        owner_role: str = "verify_and_land",
        base_payload: Mapping[str, Any] | None = None,
    ) -> WorkerOutcome | None:
        """Submit non-blocking async CheckRunner bench job if supported and no receipt exists."""
        if self._bench_candidate_fn is not None:
            return None
        async_pair = self._async_spool_pair("submit_bench_candidate", "collect_bench_candidate")
        if async_pair is None or self.preflight_result is None or self._receipt_hmac_key is None:
            return None
        tip_sha = _git_stdout(tree, "rev-parse", branch)
        if not tip_sha:
            return None
        if self._existing_valid_bench_receipt(target_task_id, tree, tip_sha) is not None:
            return None
        if not self._run_fast_hygiene_precheck(target_task_id, tree, branch):
            return None

        submit_fn, _ = async_pair
        invoke_ctx = self._bench_invoke_ctx(
            task,
            target_task_id,
            tree,
            branch,
            tip_sha,
            base_payload=base_payload,
        )
        meta_raw = _invoke_flexible(submit_fn, **invoke_ctx)
        meta = _as_result_mapping(meta_raw)
        saved_ctx: dict[str, Any] = {
            "target_task_id": target_task_id,
            "branch": branch,
            "commit_sha": tip_sha,
            "stage": "single_arm",
            "approved_paths": [str(p) for p in approved_paths if str(p).strip()],
            "approval_note": approval_note,
            "owner_role": owner_role,
            "base_payload": dict(base_payload or {}),
        }
        for key in (
            "concurrency",
            "point_id",
            "topology",
            "regime",
            "seed_name",
            "gpus",
            "deployment",
            "disagg_spec",
            "serving_config",
        ):
            if key in invoke_ctx:
                saved_ctx[key] = invoke_ctx[key]
        return self._suspend_async_job(
            task,
            phase="verify_and_land",
            meta=meta,
            raw_submit=meta_raw,
            context=saved_ctx,
            summary_prefix=f"submitted async bench candidate job for {target_task_id}",
        )

    def _collect_async_bench_candidate(
        self,
        task: PerfTask,
        async_rec: Mapping[str, Any],
        *,
        job_rc: int | None,
        poll_verified: bool = False,
    ) -> tuple[WorkerOutcome | None, BenchReceipt | None, dict[str, Any]]:
        """Collect async CheckRunner bench job and issue HMAC BenchReceipt (or submit paired A/B)."""
        ctx = dict(async_rec.get("context") or {})
        target_id = str(ctx.get("target_task_id") or task.ref or task.id).strip() or task.id
        if job_rc is None and not poll_verified:
            meta_map = async_rec.get("meta") if isinstance(async_rec.get("meta"), Mapping) else {}
            rec_job_id = str(async_rec.get("job_id") or meta_map.get("job_id") or "").strip()
            rec_spool = str(
                async_rec.get("spool") or meta_map.get("spool") or meta_map.get("spool_dir") or ""
            ).strip()
            if rec_job_id:
                polled = _normalize_poll_result(self._poll_job(task, rec_job_id, rec_spool))
                if not polled.done:
                    detail = polled.detail or "active"
                    resume_hint = "async_collect:verify_and_land"
                    self.log(
                        f"[async-guard] job {rec_job_id} for {task.id} is still active "
                        f"({detail}); re-suspending as WAITING_JOB"
                    )
                    return (
                        WorkerOutcome(
                            decision="WAITING_JOB",
                            summary=(
                                f"async verify_and_land job {rec_job_id} is still active "
                                f"({detail}); re-suspending as WAITING_JOB"
                            ),
                            job_id=rec_job_id,
                            spool=rec_spool,
                            resume_hint=resume_hint,
                            payload={
                                "job_id": rec_job_id,
                                "spool": rec_spool,
                                "resume_hint": resume_hint,
                                "phase": "verify_and_land",
                                "guard_detail": detail,
                            },
                        ),
                        None,
                        ctx,
                    )
                job_rc = polled.rc

        pair = self._async_spool_pair("submit_bench_candidate", "collect_bench_candidate")
        collect_fn = (
            pair[1]
            if pair is not None
            else getattr(self.spool_executor, "collect_bench_candidate", None)
        )
        if not callable(collect_fn):
            self._clear_async_job(task.id)
            return (
                WorkerOutcome(
                    decision="BLOCKED",
                    blocked_reason="environment",
                    summary=(
                        f"cannot collect async bench job for {target_id}: "
                        "spool_executor missing collect_bench_candidate"
                    ),
                ),
                None,
                ctx,
            )

        raw_out = _call_collect_method(collect_fn, async_rec.get("meta") or {}, rc=job_rc)
        if isinstance(raw_out, WorkerOutcome) and raw_out.decision not in ("DONE", ""):
            self._clear_async_job(task.id)
            return raw_out, None, ctx
        raw_res = _as_result_mapping(raw_out)
        for prov_key, prov_val in _extract_site_provenance(async_rec.get("meta")).items():
            if not str(raw_res.get(prov_key) or "").strip():
                raw_res[prov_key] = prov_val
        if str(raw_res.get("decision", "")).upper() == "BLOCKED":
            self._clear_async_job(task.id)
            attribution = self._attribute_and_maybe_dispatch_infra_failure(
                task=task,
                default_stage="bench",
                raw_res=raw_res,
                job_rc=job_rc,
                target_task_id=target_id,
                meta=async_rec.get("meta") if isinstance(async_rec.get("meta"), Mapping) else None,
            )
            blocked_payload = {**dict(raw_res), "failure_attribution": attribution.to_dict()}
            return WorkerOutcome.from_raw(blocked_payload), None, ctx

        has_any_bench_output = bool(
            raw_res.get("raw_result_paths")
            or raw_res.get("candidate_output_paths")
            or raw_res.get("harness_output_path")
            or raw_res.get("bench_json_path")
            or raw_res.get("candidate_output_path")
            or raw_res.get("result_path")
            or (
                isinstance(raw_res.get("x_value"), (int, float))
                and isinstance(raw_res.get("y_value"), (int, float))
            )
        )
        stage = str(ctx.get("stage") or "single_arm")
        has_control_outputs = bool(
            raw_res.get("control_output_paths")
            or raw_res.get("control_output_path")
            or raw_res.get("baseline_output_path")
        )
        missing_paired_control = (
            stage == "paired_ab"
            and bool(ctx.get("paired_ab_with_control"))
            and not has_control_outputs
            and raw_res.get("ok") is False
        )

        def _blocked_missing_bench_outputs(
            reason_prefix: str,
        ) -> tuple[WorkerOutcome, None, dict[str, Any]]:
            self._clear_async_job(task.id)
            rec_job_id = str(async_rec.get("job_id") or raw_res.get("job_id") or "").strip()
            detail = str(
                raw_res.get("detail") or raw_res.get("error") or f"exit rc={job_rc}"
            ).strip()
            raw_rc_val = job_rc if job_rc is not None else raw_res.get("rc")
            nonzero_rc = (
                isinstance(raw_rc_val, int) and not isinstance(raw_rc_val, bool) and raw_rc_val != 0
            )
            partial_arm_failure = (has_control_outputs and not has_any_bench_output) or (
                has_any_bench_output and missing_paired_control
            )
            should_dispatch_ambiguous = partial_arm_failure or (
                not has_any_bench_output and (nonzero_rc or raw_rc_val is None)
            )
            diag_kind = "PARTIAL_ARM_FAILURE" if partial_arm_failure else "BENCH_MISSING_OUTPUTS"
            meta_map = (
                dict(async_rec.get("meta")) if isinstance(async_rec.get("meta"), Mapping) else {}
            )
            if rec_job_id and not meta_map.get("job_id"):
                meta_map["job_id"] = rec_job_id
            out_dir_hint = str(
                raw_res.get("out_dir")
                or (
                    raw_res.get("artifacts", {}).get("out_dir")
                    if isinstance(raw_res.get("artifacts"), Mapping)
                    else ""
                )
                or meta_map.get("out_dir")
                or ""
            ).strip()
            watch_hint = str(
                async_rec.get("watch_path") or meta_map.get("watch_path") or ""
            ).strip()
            attribution = self._attribute_and_maybe_dispatch_infra_failure(
                task=task,
                default_stage="bench",
                raw_res=raw_res,
                job_rc=job_rc,
                target_task_id=target_id,
                meta=meta_map if meta_map else None,
                dispatch_ambiguous_incident=should_dispatch_ambiguous,
                incident_kind=diag_kind,
                incident_context={
                    "diagnostic_summary": (
                        f"{reason_prefix} (stage={stage}, cand_out={has_any_bench_output}, "
                        f"ctrl_out={has_control_outputs}): {detail}"
                    ),
                    "bench_stage": stage,
                    "cand_out": has_any_bench_output,
                    "ctrl_out": has_control_outputs,
                    **({"out_dir": out_dir_hint} if out_dir_hint else {}),
                    **({"watch_path": watch_hint} if watch_hint else {}),
                },
            )
            self.log(
                f"[check-runner] transient bench failure/missing outputs for {target_id} "
                f"(job={rec_job_id}, rc={job_rc}, ok={raw_res.get('ok')}, "
                f"cand_out={has_any_bench_output}, ctrl_out={has_control_outputs}, "
                f"blame={attribution.blame}): {detail}; returning BLOCKED(environment)"
            )
            return (
                WorkerOutcome(
                    decision="BLOCKED",
                    blocked_reason="environment",
                    summary=f"async bench job {rec_job_id or target_id} {reason_prefix} (rc={job_rc}): {detail}",
                    payload={**dict(raw_res), "failure_attribution": attribution.to_dict()},
                ),
                None,
                ctx,
            )

        # Cut 1 (L1 Fail-Fast): if pre-benchmark L1 probes explicitly failed and aborted
        # before spending GPU time on the full benchmark, treat as a clean accuracy gate
        # rejection rather than an infra/missing-output environment failure.
        if not has_any_bench_output:
            lrp_raw = raw_res.get("logits_result_path")
            if isinstance(lrp_raw, (str, Path)) and str(lrp_raw).strip():
                lrp_path = Path(lrp_raw)
                if not lrp_path.is_absolute():
                    lrp_path = self.workspace / lrp_path
                if lrp_path.is_file():
                    l1_payload = read_json(lrp_path)
                    if isinstance(l1_payload, Mapping) and l1_payload.get("passed") is False:
                        self._clear_async_job(task.id)
                        l1_reason = str(
                            l1_payload.get("reason") or "L1 accuracy probe failed"
                        ).strip()
                        self.log(
                            f"[check-runner] L1 fail-fast rejected {target_id} before full benchmark: "
                            f"{l1_reason}"
                        )
                        return (
                            WorkerOutcome(
                                decision="GATE_REJECTED",
                                summary=(
                                    f"L1 accuracy fail-fast rejected {target_id} before benchmark: "
                                    f"{l1_reason}"
                                ),
                                payload={
                                    **dict(raw_res),
                                    "l1_fail_fast": True,
                                    "logits_check": dict(l1_payload),
                                },
                            ),
                            None,
                            ctx,
                        )

        if (
            (job_rc == 124)
            or (not has_any_bench_output and raw_res.get("provenance_ok") is not False)
            or (missing_paired_control and raw_res.get("provenance_ok") is not False)
        ):
            reason_prefix = (
                "did not produce paired A/B control arm outputs"
                if (has_any_bench_output and missing_paired_control)
                else "did not produce benchmark outputs"
            )
            return _blocked_missing_bench_outputs(reason_prefix)

        assert self.integrator is not None
        tree = self.integrator.tree(target_id)
        branch = str(ctx.get("branch") or self.integrator.branch(target_id))
        bench_commit_sha = str(ctx.get("commit_sha") or _git_stdout(tree, "rev-parse", branch))
        submit_fn = pair[0] if pair is not None else None
        legacy_single_arm_ab = (
            stage == "paired_ab"
            and not bool(ctx.get("paired_ab_with_control"))
            and not has_control_outputs
        )
        can_async_ab = (
            (stage == "single_arm" or legacy_single_arm_ab)
            and callable(submit_fn)
            and _fn_accepts_param(submit_fn, "paired_ab")
        )
        receipt, needs_async_ab = self._build_and_sign_bench_receipt(
            task,
            target_id,
            bench_commit_sha,
            raw_res,
            invoke_ctx=ctx,
            allow_async_paired_ab=can_async_ab,
        )
        if needs_async_ab and callable(submit_fn):
            bench_out_dir = self.workspace / TASKS_DIRNAME / target_id / "bench" / "paired_ab"
            ab_ctx = self._bench_invoke_ctx(
                task,
                target_id,
                tree,
                branch,
                bench_commit_sha,
                paired_ab=True,
                out_dir=bench_out_dir,
                base_payload=ctx.get("base_payload")
                if isinstance(ctx.get("base_payload"), Mapping)
                else None,
            )
            ab_meta_raw = _invoke_flexible(submit_fn, **ab_ctx)
            ab_meta = _as_result_mapping(ab_meta_raw)
            waiting = self._suspend_async_job(
                task,
                phase="verify_and_land",
                meta=ab_meta,
                raw_submit=ab_meta_raw,
                context={**ctx, "stage": "paired_ab", "paired_ab_with_control": True},
                summary_prefix=f"submitted async paired-AB bench job for {target_id}",
            )
            return waiting, None, ctx

        if (
            receipt is None
            and self.preflight_result is not None
            and self._receipt_hmac_key is not None
        ):
            return _blocked_missing_bench_outputs("produced no parseable benchmark samples")

        self._clear_async_job(task.id)
        return None, receipt, ctx

    def _ensure_python_bench_receipt(
        self,
        task: PerfTask | None,
        target_task_id: str,
        tree: Path,
        branch: str,
    ) -> BenchReceipt | None:
        """Run Python's independent CheckRunner when no valid HMAC BenchReceipt exists yet."""
        if self.preflight_result is None or self._receipt_hmac_key is None:
            return None
        tip_sha = _git_stdout(tree, "rev-parse", branch)
        if not tip_sha:
            return None

        existing = self._existing_valid_bench_receipt(target_task_id, tree, tip_sha)
        if existing is not None:
            return existing

        runner_fn: Callable[..., Any] | None = self._bench_candidate_fn
        if runner_fn is None and self.spool_executor is not None:
            cand_fn = getattr(self.spool_executor, "run_bench_candidate", None)
            if callable(cand_fn):
                runner_fn = cand_fn
        if runner_fn is None:
            return None

        if not self._run_fast_hygiene_precheck(target_task_id, tree, branch):
            return None

        bench_out_dir = self.workspace / TASKS_DIRNAME / target_task_id / "bench"
        invoke_ctx = self._bench_invoke_ctx(
            task, target_task_id, tree, branch, tip_sha, out_dir=bench_out_dir
        )
        raw_out = _invoke_flexible(runner_fn, **invoke_ctx)
        raw_res = _as_result_mapping(raw_out)
        if not raw_res:
            return None
        raw_rc = raw_res.get("rc")
        if task is not None and (
            raw_res.get("ok") is False
            or str(raw_res.get("decision", "")).upper() == "BLOCKED"
            or (isinstance(raw_rc, int) and not isinstance(raw_rc, bool) and raw_rc != 0)
        ):
            self._attribute_and_maybe_dispatch_infra_failure(
                task=task,
                default_stage="bench",
                raw_res=raw_res,
                target_task_id=target_task_id,
            )

        receipt, _ = self._build_and_sign_bench_receipt(
            task,
            target_task_id,
            tip_sha,
            raw_res,
            ab_runner_fn=runner_fn,
            invoke_ctx=invoke_ctx,
            bench_out_dir=bench_out_dir,
        )
        return receipt

    def _save_ledger_with_audit(self, ledger: AttributionLedger) -> None:
        payload = ledger.to_dict()
        for entry in payload.get("items") or ():
            if isinstance(entry, dict) and "auto_approved_unattended: true" in str(
                entry.get("notes") or ""
            ):
                entry["auto_approved_unattended"] = True
        text = yaml.safe_dump(payload, sort_keys=False, default_flow_style=False)
        write_text_atomic(self.blackboard.ledger_path, text)

    def _verify_bench_receipt_for_approval(
        self,
        target_task_id: str,
        tree: Path,
        branch: str,
    ) -> tuple[bool, BenchReceipt | None, str]:
        """Verify that ``target_task_id`` has a valid, accepted, HMAC-signed ``BenchReceipt``."""
        if self.preflight_result is None:
            return False, None, "preflight has not completed"
        receipt_path = self._locate_bench_receipt(target_task_id, tree)
        if receipt_path is None or not receipt_path.is_file():
            return False, None, "missing BenchReceipt (0-evidence merge is forbidden)"
        if receipt_path.is_symlink():
            return False, None, f"untrusted symlink BenchReceipt is forbidden: {receipt_path}"
        try:
            loaded = _read_any_receipt(receipt_path)
        except Exception as exc:
            return False, None, f"invalid BenchReceipt at {receipt_path}: {exc}"
        if not isinstance(loaded, BenchReceipt):
            return False, None, f"expected BenchReceipt, got {type(loaded).__name__}"
        tip_sha = _git_stdout(tree, "rev-parse", branch)
        if not tip_sha:
            return False, loaded, f"could not resolve branch tip for {branch!r}"
        verify_sig = inspect.signature(verify_receipt_for_integration)
        verify_kwargs: dict[str, Any] = {
            "expected_commit_sha": tip_sha,
            "expected_scenario_sha1": self.task_spec.scenario.scenario_sha1,
            "expected_adapter_sha1": self.preflight_result.runner_manifest.adapter_sha1,
            "require_tier2": False,
        }
        if "compatible_adapter_sha1s" in verify_sig.parameters:
            verify_kwargs["compatible_adapter_sha1s"] = (
                self.preflight_result.runner_manifest.compatible_adapter_sha1s
            )
        if "hmac_key" in verify_sig.parameters:
            verify_kwargs["hmac_key"] = self._receipt_hmac_key
            if "require_hmac" in verify_sig.parameters:
                verify_kwargs["require_hmac"] = self._receipt_hmac_key is not None
            if "receipt_path" in verify_sig.parameters:
                verify_kwargs["receipt_path"] = receipt_path
            if "trusted_receipts_dir" in verify_sig.parameters:
                verify_kwargs["trusted_receipts_dir"] = self.workspace / RECEIPTS_DIRNAME
            ver = verify_receipt_for_integration(loaded, **verify_kwargs)
        else:
            if self._receipt_hmac_key is not None and not _verify_receipt_digest_compat(
                loaded, hmac_key=self._receipt_hmac_key
            ):
                return False, loaded, "BenchReceipt HMAC digest mismatch"
            verify_kwargs["verify_digest"] = self._receipt_hmac_key is None
            ver = verify_receipt_for_integration(loaded, **verify_kwargs)
        if not ver.accepted:
            reasons = "; ".join(ver.reasons)
            if loaded.gpu_used and not loaded.provenance_ok:
                prov_reason = str(
                    loaded.metrics.get("provenance_failure_reason")
                    or f"provenance_ok=False for {target_task_id}@{loaded.commit_sha[:8]} "
                    "(staged commit mismatch)"
                )
                if prov_reason not in reasons:
                    reasons = f"{prov_reason}; {reasons}" if reasons else prov_reason
            return False, loaded, reasons
        if _is_submission_invalid(loaded.metrics):
            sub_reason = str(
                loaded.metrics.get("submission_invalid_reason")
                or _format_submission_invalid_reason(loaded.metrics, label=target_task_id)
            )
            return False, loaded, sub_reason
        return True, loaded, "accepted"

    def _record_integrated_in_ledger_and_frontier(
        self,
        target_task_id: str,
        outcome: IntegrationOutcome,
        *,
        task_title: str = "",
        bench_receipt: BenchReceipt | None = None,
        auto_approved_unattended: bool = False,
        approval_note: str = "",
    ) -> None:
        if not outcome.head:
            return
        repo_path = Path(self.task_spec.identity.trtllm_repo_path)
        loc_added, loc_deleted, changed_files = _git_diff_stats(
            repo_path, outcome.base, outcome.head
        )
        cp = self.task_spec.search_space.code_policy
        touches_shared = any(cp.classify_path(p) == "approval_required" for p in changed_files)

        tier = bench_receipt.tier if bench_receipt is not None else "tier1_fast"
        if tier == "tier0_none":
            tier = "tier1_fast"
        land_status = "verified" if tier == "tier2_authoritative" else "provisional"
        owed = land_status == "provisional"
        claimed_gain: float | None = None
        if bench_receipt is not None and isinstance(bench_receipt.metrics, Mapping):
            raw_gain = bench_receipt.metrics.get("claimed_gain_pct")
            if isinstance(raw_gain, (int, float)) and not isinstance(raw_gain, bool):
                claimed_gain = float(raw_gain)

        notes_parts: list[str] = []
        if auto_approved_unattended:
            notes_parts.append("auto_approved_unattended: true")
        if approval_note.strip():
            notes_parts.append(approval_note.strip())
        item_notes = "; ".join(notes_parts)

        with self._ledger_lock, self.blackboard.locked():
            ledger = AttributionLedger.load_or_empty(self.blackboard.ledger_path)
            if not any(it.item_id == target_task_id for it in ledger.items):
                ledger.record_landed_item(
                    item_id=target_task_id,
                    commit_sha=outcome.head,
                    title=task_title or target_task_id,
                    tier=tier,
                    land_status=land_status,
                    e2e_reconcile_owed=owed,
                    loc_added=loc_added,
                    loc_deleted=loc_deleted,
                    touches_shared_core=touches_shared,
                    claimed_gain_pct=claimed_gain,
                    receipt_id=bench_receipt.receipt_id if bench_receipt is not None else "",
                    notes=item_notes,
                )
                self._save_ledger_with_audit(ledger)

            if (
                bench_receipt is not None
                and isinstance(bench_receipt.metrics, Mapping)
                and not _is_submission_invalid(bench_receipt.metrics)
            ):
                metrics = bench_receipt.metrics
                x_val = metrics.get("x_value")
                y_val = metrics.get("y_value")
                if isinstance(x_val, (int, float)) and isinstance(y_val, (int, float)):
                    receipt_str = (
                        str(
                            self._locate_bench_receipt(
                                target_task_id, self.integrator.tree(target_task_id)
                            )
                            or ""
                        )
                        if self.integrator is not None
                        else ""
                    )
                    self.blackboard.upsert_point(
                        OperatingPoint(
                            id=str(metrics.get("point_id") or target_task_id),
                            regime=str(metrics.get("regime") or "default"),
                            deployment=str(metrics.get("deployment") or "agg"),
                            topology=str(metrics.get("topology") or "default"),
                            gpus=int(metrics.get("gpus") or 1),
                            concurrency=metrics.get("concurrency", 1),
                            config_hash=str(metrics.get("config_hash") or outcome.head[:10]),
                            status=land_status,
                            x_value=float(x_val),
                            y_value=float(y_val),
                            commit_sha=outcome.head,
                            receipt_path=receipt_str,
                            metrics=dict(metrics),
                        ),
                        commit_sha=outcome.head,
                        recompute=True,
                        bump_version=True,
                    )

    def _integrate_candidate(
        self,
        target_task_id: str,
        *,
        task: PerfTask | None = None,
        task_title: str = "",
        approved_paths: Sequence[str] = (),
        auto_approved_unattended: bool = False,
        approval_note: str = "",
        precomputed_bench_receipt: BenchReceipt | None = None,
        skip_bench_runner: bool = False,
    ) -> IntegrationOutcome:
        assert self.integrator is not None
        tree = self.integrator.tree(target_task_id)
        branch = self.integrator.branch(target_task_id)

        # Ensure Python's CheckRunner measures & issues HMAC BenchReceipt when configured.
        bench_receipt: BenchReceipt | None = precomputed_bench_receipt
        if bench_receipt is None and not skip_bench_runner:
            bench_receipt = self._ensure_python_bench_receipt(task, target_task_id, tree, branch)
        if bench_receipt is None:
            receipt_path = self._locate_bench_receipt(target_task_id, tree)
            if receipt_path is not None and receipt_path.is_file():
                try:
                    loaded = _read_any_receipt(receipt_path)
                    if isinstance(loaded, BenchReceipt):
                        bench_receipt = loaded
                except Exception:
                    bench_receipt = None

        approved_tuple = tuple(str(p).strip() for p in approved_paths if str(p).strip())
        prev_approved: set[str] | None = None
        if approved_tuple:
            with self._approved_paths_lock:
                prev_approved = set(self._approved_paths_by_task.get(target_task_id, ()))
                self._approved_paths_by_task[target_task_id] = {
                    p.lstrip("./") for p in approved_tuple
                }
        try:
            outcome = self.integrator.integrate(target_task_id, approved_paths=approved_tuple)
        finally:
            if approved_tuple:
                with self._approved_paths_lock:
                    if prev_approved:
                        self._approved_paths_by_task[target_task_id] = prev_approved
                    else:
                        self._approved_paths_by_task.pop(target_task_id, None)

        if outcome.merged and outcome.commits > 0:
            self._record_integrated_in_ledger_and_frontier(
                target_task_id,
                outcome,
                task_title=task_title,
                bench_receipt=bench_receipt,
                auto_approved_unattended=auto_approved_unattended,
                approval_note=approval_note,
            )
        return outcome

    def _outcome_for_failed_integration(
        self,
        target_task_id: str,
        outcome: IntegrationOutcome,
        *,
        task: PerfTask | None = None,
        task_title: str = "",
        success_decision: str = "DONE",
        base_payload: Mapping[str, Any] | None = None,
    ) -> WorkerOutcome:
        payload = dict(base_payload or {})
        payload["target_task_id"] = target_task_id
        if outcome.conflicts:
            payload["conflicts"] = list(outcome.conflicts)
            payload["base"] = outcome.base
            payload["repairable"] = outcome.repairable
            payload["conflict_retries_exhausted"] = outcome.conflict_retries_exhausted
            return WorkerOutcome(
                decision="REBASE_CONFLICT",
                summary=outcome.detail,
                note=outcome.detail,
                payload=payload,
            )

        if outcome.approval_required_paths and self.integrator is not None:
            payload["approval_required_paths"] = list(outcome.approval_required_paths)
            tree = self.integrator.tree(target_task_id)
            branch = self.integrator.branch(target_task_id)

            # Hard redline: HMAC BenchReceipt & accuracy/stats gates must pass in BOTH modes.
            receipt_ok, verified_receipt, receipt_reason = self._verify_bench_receipt_for_approval(
                target_task_id, tree, branch
            )
            if not receipt_ok:
                reject_msg = (
                    f"Gate H2 candidate {target_task_id} rejected before approval: "
                    f"BenchReceipt check failed ({receipt_reason})"
                )
                payload["receipt_rejection"] = receipt_reason
                return WorkerOutcome(
                    decision="GATE_REJECTED",
                    summary=reject_msg,
                    note=reject_msg,
                    payload=payload,
                )

            diff_text = (
                _git_stdout(tree, "diff", "--stat", "-p", f"{outcome.base}..{branch}")
                if outcome.base and tree.is_dir()
                else ""
            )
            diff_stat = (
                _git_stdout(tree, "diff", "--stat", f"{outcome.base}..{branch}")
                if outcome.base and tree.is_dir()
                else ""
            )
            bench_metrics: dict[str, Any] = {}
            receipt_summary = ""
            if verified_receipt is not None:
                bench_metrics = {
                    "receipt_id": verified_receipt.receipt_id,
                    "tier": verified_receipt.tier,
                    "verdict": verified_receipt.verdict,
                    "logits_check_ok": verified_receipt.logits_check_ok,
                    "metrics": dict(verified_receipt.metrics),
                }
                receipt_summary = json.dumps(bench_metrics, indent=2, sort_keys=True)

            ch_out: WorkerOutcome | None = None
            if self.enable_challenger:
                overlay_p = tree / "candidate_overlay.yaml"
                ch_out = self.run_challenger_review(
                    target_id=target_task_id,
                    reason=(
                        "Candidate touches approval_required_paths (Gate H2): "
                        + ", ".join(outcome.approval_required_paths)
                    ),
                    diff_text=diff_text,
                    changed_files=outcome.approval_required_paths,
                    candidate_overlay_path=overlay_p if overlay_p.is_file() else None,
                    receipt_summary=receipt_summary,
                    sibling_kernels=outcome.sibling_hints,
                    gate_trigger="Gate H2",
                )
                payload["challenger_decision"] = ch_out.decision
                payload["challenger_summary"] = ch_out.summary
                if ch_out.payload:
                    payload["challenger_payload"] = dict(ch_out.payload)

            # Mode 1: Unattended (default) — auto-approve ONLY if stateless Challenger says OK.
            if self.autonomy == "unattended":
                if ch_out is not None and ch_out.decision == "OK":
                    approval_note = f"unattended challenger OK: {ch_out.summary}"
                    replayed = self._integrate_candidate(
                        target_task_id,
                        task=task,
                        task_title=task_title
                        or (task.goal[:120] if task is not None else target_task_id),
                        approved_paths=outcome.approval_required_paths,
                        auto_approved_unattended=True,
                        approval_note=approval_note,
                    )
                    if replayed.merged:
                        append_campaign_milestone(
                            self.workspace,
                            "AUTO_APPROVED_UNATTENDED",
                            reason=approval_note,
                            task_id=task.id if task is not None else target_task_id,
                            extra={
                                "target_task_id": target_task_id,
                                "approved_paths": list(outcome.approval_required_paths),
                                "commit_sha": replayed.head,
                                "auto_approved_unattended": True,
                            },
                        )
                        land_payload = {
                            **payload,
                            "commit_sha": replayed.head,
                            "commits": replayed.commits,
                            "auto_approved_unattended": True,
                            "approved_paths": list(outcome.approval_required_paths),
                        }
                        if task is not None:
                            self._write_task_receipt(
                                task,
                                decision=success_decision,
                                summary=f"{replayed.detail} [auto_approved_unattended: true]",
                                payload=land_payload,
                            )
                        return WorkerOutcome(
                            decision=success_decision,
                            summary=f"{replayed.detail} [auto_approved_unattended: true]",
                            payload=land_payload,
                            landed=True,
                        )
                    if replayed.conflicts:
                        return self._outcome_for_failed_integration(
                            target_task_id,
                            replayed,
                            task=task,
                            task_title=task_title,
                            success_decision=success_decision,
                            base_payload=payload,
                        )
                    return WorkerOutcome(
                        decision="GATE_REJECTED",
                        summary=replayed.detail,
                        note=replayed.detail,
                        payload=payload,
                    )

                if ch_out is not None and ch_out.decision == "REVISE":
                    detail = f"{outcome.detail}; challenger=REVISE ({ch_out.summary})"
                    return WorkerOutcome(
                        decision="REVISE",
                        summary=detail,
                        note=detail,
                        payload=payload,
                    )
                if ch_out is not None and ch_out.decision == "ESCALATE_HUMAN":
                    guidance = (
                        "auto-downgraded from ESCALATE_HUMAN in unattended mode: narrow the "
                        "shared-core blast radius or add an opt-in/guarded condition with unit "
                        "tests, then resubmit for Challenger review"
                    )
                    detail = (
                        f"{outcome.detail}; challenger=ESCALATE_HUMAN ({ch_out.summary}); "
                        f"{guidance}"
                    )
                    payload["downgraded_from"] = "ESCALATE_HUMAN"
                    return WorkerOutcome(
                        decision="REVISE",
                        summary=detail,
                        note=detail,
                        payload=payload,
                    )

                detail = (
                    f"{outcome.detail}; challenger={ch_out.decision} ({ch_out.summary})"
                    if ch_out is not None
                    else f"{outcome.detail}; challenger disabled in unattended mode"
                )
                return WorkerOutcome(
                    decision="GATE_REJECTED",
                    summary=detail,
                    note=detail,
                    payload=payload,
                )

            # Mode 2: Supervised — write pending approval ticket, append milestone, enter waiting_approval.
            if ch_out is not None and ch_out.decision == "REVISE":
                detail = f"{outcome.detail}; challenger=REVISE ({ch_out.summary})"
                return WorkerOutcome(
                    decision="REVISE",
                    summary=detail,
                    note=detail,
                    payload=payload,
                )
            if ch_out is not None and ch_out.decision == "REJECT":
                detail = f"{outcome.detail}; challenger=REJECT ({ch_out.summary})"
                return WorkerOutcome(
                    decision="GATE_REJECTED",
                    summary=detail,
                    note=detail,
                    payload=payload,
                )

            owner_task_id = task.id if task is not None else target_task_id
            attempt_num = task.attempts if task is not None else 1
            approval_id = f"h2-{owner_task_id}-a{attempt_num}"
            pending_payload: dict[str, Any] = {
                "gate": "Gate H2",
                "task_id": owner_task_id,
                "target_task_id": target_task_id,
                "approval_required_paths": list(outcome.approval_required_paths),
                "diff_summary": diff_stat or diff_text[:4000],
                "bench_metrics": bench_metrics,
                "challenger": (
                    {
                        "decision": ch_out.decision,
                        "summary": ch_out.summary,
                        "payload": dict(ch_out.payload),
                    }
                    if ch_out is not None
                    else {}
                ),
                "summary": (
                    f"Gate H2 approval required for {owner_task_id} touching "
                    + ", ".join(outcome.approval_required_paths)
                ),
            }
            pending_path = write_pending_approval(self.workspace, approval_id, pending_payload)
            append_campaign_milestone(
                self.workspace,
                "APPROVAL_NEEDED",
                reason=pending_payload["summary"],
                task_id=owner_task_id,
                approval_id=approval_id,
                extra={
                    "target_task_id": target_task_id,
                    "approval_required_paths": list(outcome.approval_required_paths),
                    "pending_path": str(pending_path),
                    "challenger_decision": ch_out.decision if ch_out is not None else "",
                },
            )
            payload["approval_id"] = approval_id
            payload["pending_approval_path"] = str(pending_path)
            return WorkerOutcome(
                decision="WAITING_APPROVAL",
                summary=pending_payload["summary"],
                note=pending_payload["summary"],
                payload=payload,
            )

        fail_dec = "GATE_REJECTED" if outcome.gate_rejected else "INTEGRATION_FAILED"
        return WorkerOutcome(
            decision=fail_dec,
            summary=outcome.detail,
            note=outcome.detail,
            payload=payload,
        )

    # ------------------------------------------------------------ role runners
    def _current_head(self) -> str:
        repo = Path(self.task_spec.identity.trtllm_repo_path)
        return _git_stdout(repo, "rev-parse", "HEAD")

    def _plan(self, turn: PlannerTurn) -> PlannerAnswer:
        self._write_heartbeat()
        self._planner_seq += 1
        agent = self.role_agents["planner"]
        system_prompt = self.system_prompts["planner"]
        decision_path, dispatch_path = allocate_decision_path(
            self.workspace,
            "planner",
            "planner",
            attempt=self._planner_seq,
        )
        proposed_dir = self.workspace / TASKS_DIRNAME / "planner" / "proposed"
        proposed_dir.mkdir(parents=True, exist_ok=True)
        proposed_graph_path = proposed_dir / f"graph-{self._planner_seq:03d}.yaml"

        planner_ledger = self.blackboard.load_ledger()
        planner_floor = (
            self._compute_milestone_coverage_floor(
                AttributionLedger.from_dict(planner_ledger)
                if isinstance(planner_ledger, Mapping)
                else AttributionLedger()
            ).to_dict()
            if turn.e2e_reconcile_owed > 0
            else None
        )
        raw_prompt = build_planner_prompt(
            turn,
            workspace=self.workspace,
            decision_path=decision_path,
            proposed_graph_path=proposed_graph_path,
            ledger=planner_ledger,
            falsified=self.blackboard.load_falsified(),
            host_facts_path=self.workspace / HOST_FACTS_FILENAME,
            blackboard_index_path=self.blackboard.index_path,
            max_attempts=self.max_attempts,
            milestone_coverage_floor=planner_floor,
        )
        eff_planner_res = int(getattr(turn, "planner_reserved", 1))
        eff_exec_res = int(getattr(turn, "executor_reserved", 0))
        eff_worker_slots = (
            int(turn.worker_slots)
            if getattr(turn, "worker_slots", None) is not None
            else max(1, int(turn.max_parallel) - (eff_planner_res + eff_exec_res))
        )
        telemetry_hdr = "## Concurrency & Bottleneck Telemetry\n\n"
        if telemetry_hdr in raw_prompt:
            slot_line = (
                f"- Slot budget: `max_parallel={turn.max_parallel}`, "
                f"`worker_slots={eff_worker_slots}`, "
                f"`planner_reserved={eff_planner_res}`, "
                f"`executor_reserved={eff_exec_res}`\n"
            )
            raw_prompt = raw_prompt.replace(telemetry_hdr, telemetry_hdr + slot_line, 1)
        prepared = self.primers.prepare_prompt(
            "planner",
            raw_prompt,
            agent=agent,
            system_prompt=system_prompt,
            current_commit=self._current_head(),
        )
        try:
            self.turn_executor.run(
                TurnRequest(
                    role="planner",
                    task_id="planner",
                    task_kind="planner",
                    what=f"plan revision {self._planner_seq}",
                    prompt=prepared.prompt,
                    fallback_prompt=prepared.fallback_prompt,
                    system_prompt=system_prompt,
                    backend=agent.backend,
                    model=agent.model,
                    reasoning_effort=agent.reasoning_effort,
                    extra_mcp_servers=agent.extra_mcp_servers,
                    cwd=self.workspace,
                    decision_file=decision_path,
                    dispatch_file=dispatch_path,
                    fork_from=prepared.fork_from,
                    attempt=self._planner_seq,
                    priority=Priority.PLANNER,
                )
            )
        except TurnTimeout:
            try:
                recovered_payload = read_and_validate_decision(
                    "planner", decision_path, dispatch_path, strict=True
                )
            except DecisionValidationError:
                recovered_payload = None
            if recovered_payload is None:
                raise
            rec_dec = str(recovered_payload.get("decision") or "")
            if rec_dec == "GRAPH_UPDATED":
                rec_raw = recovered_payload.get("graph_path")
                rec_file = (
                    Path(rec_raw)
                    if isinstance(rec_raw, str) and rec_raw.strip()
                    else proposed_graph_path
                )
                if not rec_file.is_absolute():
                    rec_file = self.workspace / rec_file
                if not rec_file.is_file():
                    raise
                try:
                    PerfGraph.load(rec_file)
                except Exception:
                    raise
            self.log(
                f"[planner] turn {self._planner_seq} timed out, but recovered valid "
                f"decision file {decision_path.name} ({rec_dec}); adopting"
            )

        try:
            payload = read_and_validate_decision(
                "planner", decision_path, dispatch_path, strict=True
            )
        except DecisionValidationError as exc:
            return PlannerAnswer(decision="", problem=str(exc))
        if payload is None:
            return PlannerAnswer(
                decision="",
                problem=f"planner wrote no fresh decision file at {decision_path}",
            )
        mark_decision_consumed(decision_path)

        decision = str(payload["decision"])
        summary = str(payload["summary"])
        if decision == "GRAPH_UPDATED":
            graph_file_raw = payload.get("graph_path")
            graph_file = (
                Path(graph_file_raw)
                if isinstance(graph_file_raw, str) and graph_file_raw.strip()
                else proposed_graph_path
            )
            if not graph_file.is_absolute():
                graph_file = self.workspace / graph_file
            if not graph_file.is_file():
                return PlannerAnswer(
                    decision="GRAPH_UPDATED",
                    summary=summary,
                    graph=None,
                    problem=f"proposed graph file not found: {graph_file}",
                )
            try:
                proposed = PerfGraph.load(graph_file)
            except Exception as exc:
                return PlannerAnswer(
                    decision="GRAPH_UPDATED",
                    summary=summary,
                    graph=None,
                    problem=f"failed to parse proposed graph {graph_file}: {exc}",
                )
            return PlannerAnswer(decision="GRAPH_UPDATED", summary=summary, graph=proposed)

        return PlannerAnswer(decision=decision, summary=summary)

    def _task_priority(self, task: PerfTask) -> Priority:
        if task.priority != "required":
            return Priority.SIDE
        if task.exclusive or task.notify_planner in ("on_done", "on_any"):
            return Priority.CRITICAL
        return Priority.REQUIRED

    def _resolve_dev_job_request_path(self, task: PerfTask, raw_path: str, worktree: Path) -> Path:
        cleaned = str(raw_path or "").strip()
        p = Path(cleaned)
        if p.is_absolute():
            return p.resolve()
        for base in (
            worktree,
            self.workspace / TASKS_DIRNAME / task.id,
            self.workspace,
        ):
            cand = (base / p).resolve()
            if cand.is_file():
                return cand
        return (self.workspace / TASKS_DIRNAME / task.id / p).resolve()

    def _enrich_dev_job_resume_context(
        self,
        task: PerfTask,
        async_rec: Mapping[str, Any],
        job_rc: int | None,
        resume_context: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        meta = async_rec.get("meta") if isinstance(async_rec.get("meta"), Mapping) else {}
        ctx_saved = (
            async_rec.get("context") if isinstance(async_rec.get("context"), Mapping) else {}
        )
        merged: dict[str, Any] = dict(resume_context or {})
        job_id = str(
            merged.get("job_id") or async_rec.get("job_id") or meta.get("job_id") or ""
        ).strip()
        watch_path = str(merged.get("watch_path") or meta.get("watch_path") or "").strip()
        site_id = str(merged.get("site_id") or meta.get("site_id") or "").strip()
        out_dir = str(merged.get("out_dir") or meta.get("out_dir") or "").strip()
        spool = str(
            merged.get("spool") or async_rec.get("spool") or meta.get("spool") or ""
        ).strip()
        merged.update(
            {
                "phase": "dev_job",
                "job_id": job_id,
                "rc": job_rc if job_rc is not None else merged.get("rc"),
                "spool": spool,
                "watch_path": watch_path,
                "out_dir": out_dir,
                "site_id": site_id,
                "slurm_job_id": str(meta.get("slurm_job_id") or "").strip(),
                "request_path": str(meta.get("request_path") or "").strip(),
            }
        )
        if not merged.get("fork_from") and ctx_saved.get("fork_from"):
            merged["fork_from"] = str(ctx_saved["fork_from"])
        if not merged.get("resume_hint") and ctx_saved.get("resume_hint"):
            merged["resume_hint"] = str(ctx_saved["resume_hint"])

        if watch_path and self.spool_executor is not None:
            cand_fn = getattr(self.spool_executor, "_candidate_local_paths", None)
            candidates = (
                cand_fn(watch_path, site_id=site_id) if callable(cand_fn) else [Path(watch_path)]
            )
            for cand in candidates:
                sidecar = cand.with_suffix(".json")
                if sidecar.is_file():
                    meta_json = read_json(sidecar)
                    if isinstance(meta_json, Mapping):
                        if meta_json.get("reason") and not merged.get("reason"):
                            merged["reason"] = str(meta_json["reason"]).strip()
                        if meta_json.get("detail") and not merged.get("detail"):
                            merged["detail"] = str(meta_json["detail"]).strip()
                        break
        self._clear_async_job(task.id)
        return merged

    def _submit_optimizer_dev_job(
        self,
        task: PerfTask,
        *,
        worktree: Path,
        session_id: str | None,
        payload: Mapping[str, Any],
        summary: str,
    ) -> WorkerOutcome:
        raw_req = str(payload.get("request_path") or "").strip()
        req_path = self._resolve_dev_job_request_path(task, raw_req, worktree)
        submit_fn = (
            getattr(self.spool_executor, "submit_dev_job", None)
            if self.spool_executor is not None
            else None
        )
        if not callable(submit_fn):
            return WorkerOutcome(
                decision="BLOCKED",
                blocked_reason="environment",
                summary=(
                    f"SUBMIT_JOB for {task.id} requires an Executor-backed spool_executor "
                    "with submit_dev_job support"
                ),
                payload={**dict(payload), "request_path": str(req_path)},
            )
        head_sha = _git_stdout(worktree, "rev-parse", "HEAD") if worktree.is_dir() else ""
        if not head_sha:
            head_sha = self._current_head()
        default_out_dir = (
            self.workspace
            / TASKS_DIRNAME
            / task.id
            / "dev_jobs"
            / f"{req_path.stem}-{uuid.uuid4().hex[:6]}"
        )
        try:
            meta = submit_fn(
                task,
                req_path,
                repo_path=worktree,
                commit_sha=head_sha,
                default_out_dir=default_out_dir,
            )
        except ExecutorDispatchError as exc:
            return WorkerOutcome(
                decision="BLOCKED",
                blocked_reason="environment",
                summary=f"Executor dev_job dispatch failed for {task.id}: {exc}",
                payload={**dict(payload), "request_path": str(req_path)},
            )
        except (FileNotFoundError, InvalidRunRequestError) as exc:
            return WorkerOutcome(
                decision="BLOCKED",
                blocked_reason="invalid_run_request",
                summary=f"invalid SUBMIT_JOB run_request ({req_path}): {exc}",
                payload={**dict(payload), "request_path": str(req_path)},
            )
        except Exception as exc:
            return WorkerOutcome(
                decision="BLOCKED",
                blocked_reason="environment",
                summary=f"Executor dev_job dispatch failed for {task.id}: {exc}",
                payload={**dict(payload), "request_path": str(req_path)},
            )

        job_id = str(meta.get("job_id") or "").strip()
        watch_path = str(meta.get("watch_path") or "").strip()
        spool = str(meta.get("spool") or "").strip()
        site_id = str(meta.get("site_id") or "").strip()
        out_dir = str(meta.get("out_dir") or "").strip()
        fork_from = str(payload.get("fork_from") or session_id or "").strip()
        resume_hint = str(payload.get("resume_hint") or "").strip()
        if not job_id:
            return WorkerOutcome(
                decision="BLOCKED",
                blocked_reason="environment",
                summary=f"Executor dev_job dispatch for {task.id} returned no job_id",
                payload={**dict(payload), "request_path": str(req_path), "meta": dict(meta)},
            )
        self._write_async_job(
            task.id,
            phase="dev_job",
            job_id=job_id,
            spool=spool,
            meta=meta,
            context={"fork_from": fork_from, "resume_hint": resume_hint},
        )
        return WorkerOutcome(
            decision="WAITING_JOB",
            summary=f"{summary} (dev_job={job_id}, site={site_id or 'default'})",
            payload={
                **dict(payload),
                "job_id": job_id,
                "watch_path": watch_path,
                "spool": spool,
                "site_id": site_id,
                "out_dir": out_dir,
                "slurm_job_id": str(meta.get("slurm_job_id") or ""),
                "request_path": str(meta.get("request_path") or req_path),
                "phase": "dev_job",
            },
            job_id=job_id,
            spool=spool,
            fork_from=fork_from,
            resume_hint=resume_hint,
        )

    def _run_optimizer_task(
        self,
        task: PerfTask,
        resume_context: Mapping[str, Any] | None,
    ) -> WorkerOutcome:
        assert self.integrator is not None
        worktree = self.integrator.open(task.id)
        branch = self.integrator.branch(task.id)

        async_rec, job_rc, guard_out = self._guard_async_job_for_collect(
            task, expected_phase="verify_and_land", resume_context=resume_context
        )
        if guard_out is not None:
            return guard_out
        if async_rec is not None:
            early_out, receipt, ctx = self._collect_async_bench_candidate(
                task, async_rec, job_rc=job_rc, poll_verified=True
            )
            if early_out is not None:
                return early_out
            base_payload = dict(ctx.get("base_payload") or {})
            int_outcome = self._integrate_candidate(
                task.id,
                task=task,
                task_title=task.goal[:120],
                precomputed_bench_receipt=receipt,
                skip_bench_runner=True,
            )
            if not int_outcome.merged:
                return self._outcome_for_failed_integration(
                    task.id,
                    int_outcome,
                    task=task,
                    task_title=task.goal[:120],
                    success_decision="CANDIDATE_READY",
                    base_payload=base_payload,
                )
            summary = str(base_payload.get("summary") or task.goal[:120])
            return WorkerOutcome(
                decision="CANDIDATE_READY",
                summary=f"{summary} ({int_outcome.detail})",
                payload=base_payload,
                landed=True,
            )

        effective_resume_context: Mapping[str, Any] | None = resume_context
        dev_async_rec, dev_job_rc, dev_guard_out = self._guard_async_job_for_collect(
            task, expected_phase="dev_job", resume_context=resume_context
        )
        if dev_guard_out is not None:
            return dev_guard_out
        if dev_async_rec is not None:
            effective_resume_context = self._enrich_dev_job_resume_context(
                task, dev_async_rec, dev_job_rc, resume_context
            )

        if (
            isinstance(resume_context, Mapping)
            and bool(resume_context.get("approval_granted"))
            and not self._has_downstream_verify_task(task.id)
        ):
            approved_paths = tuple(
                str(p) for p in (resume_context.get("approved_paths") or ()) if str(p).strip()
            )
            approval_note = str(resume_context.get("approval_note") or "").strip()
            int_outcome = self._integrate_candidate(
                task.id,
                task=task,
                task_title=task.goal[:120],
                approved_paths=approved_paths,
                approval_note=approval_note or "approved via operator grant",
            )
            if not int_outcome.merged:
                return self._outcome_for_failed_integration(
                    task.id,
                    int_outcome,
                    task=task,
                    task_title=task.goal[:120],
                    success_decision="CANDIDATE_READY",
                )
            return WorkerOutcome(
                decision="CANDIDATE_READY",
                summary=f"{int_outcome.detail} (approved)",
                payload={
                    "commit_sha": int_outcome.head,
                    "commits": int_outcome.commits,
                    "approved_paths": list(approved_paths),
                },
                landed=True,
            )

        adopted = find_adoptable_decision(
            self.workspace, task.id, "optimizer", attempt=task.attempts
        )
        turn_dir: Path | None = None
        session_id: str | None = None
        if adopted is not None:
            payload = adopted.payload
            decision_path = adopted.decision_path
            self.log(f"[adopt] adopted prior optimizer decision for {task.id}: {adopted.decision}")
        else:
            agent = self.role_agents["optimizer"]
            system_prompt = self.system_prompts["optimizer"]
            decision_path, dispatch_path = allocate_decision_path(
                self.workspace,
                task.id,
                "optimizer",
                attempt=task.attempts,
            )
            raw_prompt = build_optimizer_prompt(
                task,
                workspace=self.workspace,
                decision_path=decision_path,
                worktree_path=worktree,
                branch_name=branch,
                resume_context=effective_resume_context,
                spool_executor=self.spool_executor,
                enable_auto_lease=self.enable_auto_lease,
            )
            explicit_fork = (
                str(effective_resume_context.get("fork_from") or "").strip()
                if isinstance(effective_resume_context, Mapping)
                else ""
            ) or task.fork_from.strip()

            prepared = self.primers.prepare_prompt(
                "optimizer",
                raw_prompt,
                agent=agent,
                system_prompt=system_prompt,
                current_commit=self._current_head(),
            )
            fork_from = explicit_fork or prepared.fork_from
            prompt_to_use = raw_prompt if explicit_fork else prepared.prompt
            fallback_to_use = prepared.fallback_prompt

            turn_outcome = self.turn_executor.run(
                TurnRequest(
                    role="optimizer",
                    task_id=task.id,
                    task_kind=task.kind,
                    what=f"optimize {task.id}",
                    prompt=prompt_to_use,
                    fallback_prompt=fallback_to_use,
                    system_prompt=system_prompt,
                    backend=agent.backend,
                    model=agent.model,
                    reasoning_effort=agent.reasoning_effort,
                    extra_mcp_servers=agent.extra_mcp_servers,
                    cwd=worktree,
                    decision_file=decision_path,
                    dispatch_file=dispatch_path,
                    fork_from=fork_from or None,
                    attempt=task.attempts,
                    priority=self._task_priority(task),
                )
            )
            turn_dir = turn_outcome.turn_dir
            session_id = turn_outcome.session_id
            payload = read_and_validate_decision(
                "optimizer", decision_path, dispatch_path, strict=True
            )
            if payload is None:
                return WorkerOutcome(
                    decision="NO_DECISION",
                    summary=f"optimizer wrote no fresh decision at {decision_path}",
                )

        mark_decision_consumed(decision_path)
        decision = str(payload["decision"])
        summary = str(payload["summary"])
        self._write_task_receipt(
            task,
            decision=decision,
            summary=summary,
            payload=payload,
            decision_file=decision_path,
            turn_dir=turn_dir,
        )

        if decision == "SUBMIT_JOB":
            return self._submit_optimizer_dev_job(
                task,
                worktree=worktree,
                session_id=session_id,
                payload=payload,
                summary=summary,
            )

        if decision == "WAITING_JOB":
            return WorkerOutcome(
                decision="WAITING_JOB",
                summary=summary,
                payload=dict(payload),
                job_id=str(payload.get("job_id", "")),
                spool=str(payload.get("spool", "")),
                fork_from=str(payload.get("fork_from") or session_id or ""),
                resume_hint=str(payload.get("resume_hint", "")),
            )

        if decision == "CANDIDATE_READY" and not self._has_downstream_verify_task(task.id):
            waiting_out = self._maybe_submit_async_bench_candidate(
                task,
                task.id,
                worktree,
                branch,
                owner_role="optimizer",
                base_payload=payload,
            )
            if waiting_out is not None:
                return waiting_out
            int_outcome = self._integrate_candidate(task.id, task=task, task_title=task.goal[:120])
            if not int_outcome.merged:
                return self._outcome_for_failed_integration(
                    task.id,
                    int_outcome,
                    task=task,
                    task_title=task.goal[:120],
                    success_decision="CANDIDATE_READY",
                    base_payload=payload,
                )
            return WorkerOutcome(
                decision="CANDIDATE_READY",
                summary=f"{summary} ({int_outcome.detail})",
                payload=dict(payload),
                landed=True,
            )

        return WorkerOutcome(
            decision=decision,
            summary=summary,
            note=str(payload.get("note", "")),
            payload=dict(payload),
            blocked_reason=str(payload.get("blocked_reason", "")),
        )

    def _finalize_frontier_scout_sweep(
        self,
        task: PerfTask,
        *,
        decision: str,
        summary: str,
        payload: Mapping[str, Any],
        sweep_points: list[dict[str, Any]],
        sweep_raw: Any,
        decision_path: Path | None = None,
        turn_dir: Path | None = None,
        job_rc: int | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> WorkerOutcome:
        sweep_res = _as_result_mapping(sweep_raw)
        if isinstance(sweep_raw, WorkerOutcome) and sweep_raw.decision not in (
            "DONE",
            "ANALYSIS_READY",
            "",
        ):
            return sweep_raw
        if sweep_res.get("ok") is False or str(sweep_res.get("decision", "")).upper() == "BLOCKED":
            attribution = self._attribute_and_maybe_dispatch_infra_failure(
                task=task,
                default_stage="bench",
                raw_res=sweep_res,
                job_rc=job_rc,
                meta=meta,
            )
            return WorkerOutcome(
                decision="BLOCKED",
                blocked_reason=str(sweep_res.get("blocked_reason") or "environment"),
                summary=str(
                    sweep_res.get("summary")
                    or sweep_res.get("detail")
                    or sweep_res.get("error")
                    or f"frontier_scout sweep_plan failed for {task.id}"
                ),
                payload={
                    **dict(payload),
                    "sweep_result": sweep_res,
                    "failure_attribution": attribution.to_dict(),
                },
            )
        head_sha = self._current_head()
        site_prov = _extract_site_provenance(sweep_res)
        recorded_points = 0
        rejected_submission_reasons: list[str] = []
        raw_points = list(sweep_res.get("points") or ())
        for raw_pt in raw_points:
            if isinstance(raw_pt, OperatingPoint):
                if _is_submission_invalid(raw_pt.metrics):
                    reason = _format_submission_invalid_reason(
                        raw_pt.metrics, label=f"point {raw_pt.id}"
                    )
                    rejected_submission_reasons.append(reason)
                    self.log(f"[frontier-scout] {reason}")
                    continue
                if site_prov:
                    merged_metrics = dict(raw_pt.metrics)
                    for prov_key, prov_val in site_prov.items():
                        merged_metrics.setdefault(prov_key, prov_val)
                    raw_pt = replace(raw_pt, metrics=merged_metrics)
                self.blackboard.upsert_point(raw_pt, commit_sha=head_sha, bump_version=True)
                recorded_points += 1
            elif isinstance(raw_pt, Mapping):
                pt_metrics = (
                    raw_pt.get("metrics")
                    if isinstance(raw_pt.get("metrics"), Mapping)
                    else raw_pt.get("extra_metrics")
                )
                if _is_submission_invalid(raw_pt) or _is_submission_invalid(pt_metrics):
                    pid = str(
                        raw_pt.get("id") or raw_pt.get("point_id") or raw_pt.get("name") or "?"
                    )
                    src = raw_pt if _is_submission_invalid(raw_pt) else pt_metrics
                    reason = _format_submission_invalid_reason(src, label=f"point {pid}")
                    rejected_submission_reasons.append(reason)
                    self.log(f"[frontier-scout] {reason}")
                    continue
                pt = OperatingPoint.from_dict(
                    {
                        "status": "baseline",
                        "commit_sha": head_sha,
                        **dict(raw_pt),
                    }
                )
                for prov_key, prov_val in site_prov.items():
                    pt.metrics.setdefault(prov_key, prov_val)
                self.blackboard.upsert_point(pt, commit_sha=head_sha, bump_version=True)
                recorded_points += 1
        if not raw_points:
            filtered_raw_paths: list[Path] = []
            for raw_path in sweep_res.get("raw_result_paths") or ():
                p = Path(raw_path)
                if not _is_bench_summary_json_path(p):
                    continue
                if not p.is_absolute():
                    p = self.workspace / p
                if p.is_file():
                    filtered_raw_paths.append(p)
            for idx, p in enumerate(filtered_raw_paths):
                pt_meta = sweep_points[idx] if idx < len(sweep_points) else {}
                pid = str(
                    pt_meta.get("point_id")
                    or pt_meta.get("id")
                    or pt_meta.get("name")
                    or p.parent.name
                    or f"sweep_{idx}"
                )
                resolved_gpus = self._resolve_num_gpus(
                    point_meta=pt_meta,
                    raw_res=sweep_res,
                    task=task,
                )
                try:
                    parsed = parse_harness_result(
                        self.task_spec.scenario.harness,  # type: ignore[arg-type]
                        p,
                        num_gpus=resolved_gpus,
                        count_cached_tokens=self.task_spec.scenario.metric_policy.count_cached_tokens,
                    )
                except HarnessParseError:
                    continue
                if _is_submission_invalid(parsed.extra_metrics):
                    reason = _format_submission_invalid_reason(
                        parsed.extra_metrics, label=f"point {pid}"
                    )
                    rejected_submission_reasons.append(reason)
                    self.log(f"[frontier-scout] {reason}")
                    continue
                pt_extra_metrics = dict(parsed.extra_metrics)
                for prov_key, prov_val in site_prov.items():
                    pt_extra_metrics.setdefault(prov_key, prov_val)
                self.blackboard.upsert_point(
                    OperatingPoint(
                        id=pid,
                        regime=str(pt_meta.get("regime") or "default"),
                        deployment=str(
                            pt_meta.get("deployment")
                            or (
                                "disagg"
                                if isinstance(pt_meta.get("disagg_spec"), Mapping)
                                else "agg"
                            )
                        ),
                        topology=str(pt_meta.get("topology") or "default"),
                        gpus=int(resolved_gpus or parsed.num_gpus),
                        concurrency=pt_meta.get("concurrency", 1),
                        config_hash=head_sha[:10] if head_sha else "baseline",
                        status="baseline",
                        x_value=parsed.x_value,
                        y_value=parsed.y_value,
                        commit_sha=head_sha,
                        receipt_path=str(p),
                        metrics=pt_extra_metrics,
                    ),
                    commit_sha=head_sha,
                    bump_version=True,
                )
                recorded_points += 1
        updated_payload = dict(payload)
        for prov_key, prov_val in site_prov.items():
            updated_payload.setdefault(prov_key, prov_val)
        extra_arts = _extract_artifact_paths(sweep_res.get("artifacts"))
        for rp in sweep_res.get("raw_result_paths") or ():
            s = str(rp).strip()
            if s and s not in extra_arts:
                extra_arts.append(s)
        if rejected_submission_reasons:
            updated_payload["rejected_submission_reasons"] = rejected_submission_reasons
        if extra_arts:
            merged_arts = list(
                dict.fromkeys([*(updated_payload.get("artifacts") or ()), *extra_arts])
            )
            updated_payload["artifacts"] = merged_arts
        if rejected_submission_reasons and recorded_points == 0:
            rej_summary = "; ".join(rejected_submission_reasons)
            self._write_task_receipt(
                task,
                decision="GATE_REJECTED",
                summary=rej_summary,
                payload=updated_payload,
                decision_file=decision_path,
                turn_dir=turn_dir,
            )
            return WorkerOutcome(
                decision="GATE_REJECTED",
                summary=rej_summary,
                note=rej_summary,
                payload={**updated_payload, "sweep_result": sweep_res},
            )
        if sweep_points and recorded_points == 0:
            raw_count = len(list(sweep_res.get("raw_result_paths") or ()))
            detail = str(
                sweep_res.get("detail") or sweep_res.get("error") or sweep_res.get("summary") or ""
            ).strip()
            empty_summary = (
                f"frontier_scout sweep produced 0 valid benchmark outputs for {task.id} "
                f"(planned_points={len(sweep_points)}, raw_result_paths={raw_count}, "
                f"rc={sweep_res.get('rc')})"
            )
            if detail:
                empty_summary = f"{empty_summary}: {detail}"
            updated_payload["blocked_reason"] = "environment"
            self._write_task_receipt(
                task,
                decision="BLOCKED",
                summary=empty_summary,
                payload=updated_payload,
                decision_file=decision_path,
                turn_dir=turn_dir,
            )
            return WorkerOutcome(
                decision="BLOCKED",
                blocked_reason="environment",
                summary=empty_summary,
                note=empty_summary,
                payload={**updated_payload, "sweep_result": sweep_res},
            )
        final_summary = summary
        if rejected_submission_reasons:
            final_summary = (
                f"{summary} (rejected invalid point(s): {'; '.join(rejected_submission_reasons)})"
            )
        if extra_arts or rejected_submission_reasons or site_prov:
            self._write_task_receipt(
                task,
                decision=decision,
                summary=final_summary,
                payload=updated_payload,
                decision_file=decision_path,
                turn_dir=turn_dir,
            )
        return WorkerOutcome(
            decision=decision,
            summary=final_summary,
            note=str(updated_payload.get("note", "")),
            payload=updated_payload,
            blocked_reason=str(updated_payload.get("blocked_reason", "")),
        )

    def _run_analyst_task(
        self,
        task: PerfTask,
        resume_context: Mapping[str, Any] | None,
    ) -> WorkerOutcome:
        if task.kind == "frontier_scout":
            async_rec, job_rc, guard_out = self._guard_async_job_for_collect(
                task, expected_phase="frontier_scout", resume_context=resume_context
            )
            if guard_out is not None:
                return guard_out
            if async_rec is not None:
                pair = self._async_spool_pair("submit_sweep_plan", "collect_sweep_plan")
                collect_fn = (
                    pair[1]
                    if pair is not None
                    else getattr(self.spool_executor, "collect_sweep_plan", None)
                )
                if not callable(collect_fn):
                    self._clear_async_job(task.id)
                    return WorkerOutcome(
                        decision="BLOCKED",
                        blocked_reason="environment",
                        summary=(
                            f"cannot collect async frontier_scout job for {task.id}: "
                            "spool_executor missing collect_sweep_plan"
                        ),
                    )
                sweep_raw = _call_collect_method(collect_fn, async_rec.get("meta") or {}, rc=job_rc)
                if isinstance(sweep_raw, Mapping):
                    sweep_tagged = dict(sweep_raw)
                    for prov_key, prov_val in _extract_site_provenance(
                        async_rec.get("meta")
                    ).items():
                        if not str(sweep_tagged.get(prov_key) or "").strip():
                            sweep_tagged[prov_key] = prov_val
                    sweep_raw = sweep_tagged
                self._clear_async_job(task.id)
                ctx = dict(async_rec.get("context") or {})
                dec_path_str = str(ctx.get("decision_path") or "").strip()
                turn_dir_str = str(ctx.get("turn_dir") or "").strip()
                return self._finalize_frontier_scout_sweep(
                    task,
                    decision=str(ctx.get("decision") or "ANALYSIS_READY"),
                    summary=str(ctx.get("summary") or f"frontier_scout {task.id} complete"),
                    payload=dict(ctx.get("payload") or {}),
                    sweep_points=list(ctx.get("sweep_points") or ()),
                    sweep_raw=sweep_raw,
                    decision_path=Path(dec_path_str) if dec_path_str else None,
                    turn_dir=Path(turn_dir_str) if turn_dir_str else None,
                    job_rc=job_rc,
                    meta=async_rec.get("meta")
                    if isinstance(async_rec.get("meta"), Mapping)
                    else None,
                )

        adopted = find_adoptable_decision(self.workspace, task.id, "analyst", attempt=task.attempts)
        turn_dir: Path | None = None
        if adopted is not None:
            payload = adopted.payload
            decision_path = adopted.decision_path
        else:
            agent = self.role_agents["analyst"]
            system_prompt = self.system_prompts["analyst"]
            decision_path, dispatch_path = allocate_decision_path(
                self.workspace,
                task.id,
                "analyst",
                attempt=task.attempts,
            )
            source_id = task.ref or (task.depends_on[0] if task.depends_on else "")
            source_tree = (
                self.integrator.tree(source_id)
                if (self.integrator is not None and source_id)
                else None
            )
            evidence_paths: list[Path] = []
            if source_id:
                src_rec = self._read_task_receipt(source_id)
                if src_rec:
                    for key in ("bench_receipt_path", "decision_file"):
                        val = src_rec.get(key)
                        if isinstance(val, str) and val.strip():
                            evidence_paths.append(Path(val))
                    for art in src_rec.get("artifacts") or ():
                        if isinstance(art, str) and art.strip():
                            evidence_paths.append(Path(art))

            diff_base_ref = "HEAD~1"
            if source_tree is not None and source_tree.is_dir():
                cur_head = self._current_head()
                base_candidate = cur_head or (
                    self.preflight_result.base_commit if self.preflight_result is not None else ""
                )
                if base_candidate:
                    mb = _git_stdout(source_tree, "merge-base", base_candidate, "HEAD")
                    diff_base_ref = mb or base_candidate

            bundle = build_analyst_context_bundle(
                task=task,
                source_task_id=source_id,
                worktree_path=source_tree if (source_tree and source_tree.is_dir()) else None,
                diff_base_ref=diff_base_ref,
                evidence_paths=evidence_paths,
                workspace=self.workspace,
                decision_path=decision_path,
            )
            prepared = self.primers.prepare_prompt(
                "analyst",
                bundle.render(),
                agent=agent,
                system_prompt=system_prompt,
                current_commit=self._current_head(),
            )
            turn_outcome = self.turn_executor.run(
                TurnRequest(
                    role="analyst",
                    task_id=task.id,
                    task_kind=task.kind,
                    what=f"{task.kind} {task.id}",
                    prompt=prepared.prompt,
                    fallback_prompt=prepared.fallback_prompt,
                    system_prompt=system_prompt,
                    backend=agent.backend,
                    model=agent.model,
                    reasoning_effort=agent.reasoning_effort,
                    extra_mcp_servers=agent.extra_mcp_servers,
                    cwd=Path(self.task_spec.identity.trtllm_repo_path),
                    decision_file=decision_path,
                    dispatch_file=dispatch_path,
                    fork_from=prepared.fork_from,
                    attempt=task.attempts,
                    priority=self._task_priority(task),
                )
            )
            turn_dir = turn_outcome.turn_dir
            payload = read_and_validate_decision(
                "analyst", decision_path, dispatch_path, strict=True
            )
            if payload is None:
                return WorkerOutcome(
                    decision="NO_DECISION",
                    summary=f"analyst wrote no fresh decision at {decision_path}",
                )

        mark_decision_consumed(decision_path)
        decision = str(payload["decision"])
        summary = str(payload["summary"])
        self._write_task_receipt(
            task,
            decision=decision,
            summary=summary,
            payload=payload,
            decision_file=decision_path,
            turn_dir=turn_dir,
        )

        if (
            task.kind == "frontier_scout"
            and decision == "ANALYSIS_READY"
            and payload.get("sweep_plan")
        ):
            sweep_points = _normalize_sweep_points(payload["sweep_plan"], self.workspace)
            sweep_out_dir = self.workspace / TASKS_DIRNAME / task.id / "sweep"
            task_eval = _extract_task_eval_spec(task)
            sweep_deployment, sweep_disagg_spec = _extract_deployment_and_disagg_spec(
                *sweep_points,
                payload,
                task_eval,
            )
            point_gpu_vals: list[int] = []
            for pt in sweep_points:
                pt_g: int | None = None
                if isinstance(pt.get("disagg_spec"), Mapping):
                    pt_g = _extract_disagg_spec_gpus(
                        pt["disagg_spec"], resolve_config_gpus=self._config_ref_gpus
                    )
                if pt_g is None:
                    pt_g = _extract_gpus_from_mapping(pt, resolve_config_gpus=self._config_ref_gpus)
                if pt_g is None:
                    topo = str(pt.get("topology") or pt.get("seed_name") or "").strip()
                    if topo and topo != "default":
                        pt_g = self._config_ref_gpus(topo)
                if pt_g is not None:
                    point_gpu_vals.append(pt_g)
            sweep_gpus: int | None = max(point_gpu_vals) if point_gpu_vals else None
            if sweep_gpus is None and sweep_disagg_spec is not None:
                sweep_gpus = _extract_disagg_spec_gpus(
                    sweep_disagg_spec, resolve_config_gpus=self._config_ref_gpus
                )
            if sweep_gpus is None:
                for src in (payload, task_eval):
                    sweep_gpus = _extract_gpus_from_mapping(
                        src, resolve_config_gpus=self._config_ref_gpus
                    )
                    if sweep_gpus is not None:
                        break
            if sweep_gpus is None:
                sweep_gpus = _extract_task_gpus(task)
            if sweep_gpus is None:
                sweep_gpus = self._resolve_num_gpus(task=task)

            sweep_base_config_path: Path | None = None
            if sweep_disagg_spec is not None:
                write_text_atomic(
                    sweep_out_dir / "disagg_spec.yaml",
                    yaml.safe_dump(sweep_disagg_spec, sort_keys=False, allow_unicode=True),
                )
            elif sweep_deployment != "disagg":
                first_cfg: Any = None
                for src in (*sweep_points[:1], payload, task_eval):
                    if not isinstance(src, Mapping):
                        continue
                    for cfg_key in (
                        "base_config_path",
                        "serving_config",
                        "base_config",
                        "seed_config",
                    ):
                        val = src.get(cfg_key)
                        if (isinstance(val, Mapping) and val) or (
                            isinstance(val, (str, Path)) and str(val).strip()
                        ):
                            first_cfg = val
                            break
                    if first_cfg is not None:
                        break
                if first_cfg is not None:
                    sweep_base_config_path, _, _ = self._materialize_serving_config_value(
                        first_cfg,
                        out_dir=sweep_out_dir,
                        tree=Path(self.task_spec.identity.trtllm_repo_path),
                    )

            sweep_head_sha = self._current_head()
            sweep_repo_path = Path(self.task_spec.identity.trtllm_repo_path)
            sweep_invoke_kwargs: dict[str, Any] = {
                "task": task,
                "sweep_plan": payload["sweep_plan"],
                "sweep_points": sweep_points,
                "wf": self,
                "workflow": self,
                "workspace": self.workspace,
                "runner_dir": self.workspace / RUNNER_DIRNAME,
                "out_dir": sweep_out_dir,
                "repo_path": sweep_repo_path,
            }
            if sweep_head_sha:
                sweep_invoke_kwargs["commit_sha"] = sweep_head_sha
            if sweep_base_config_path is not None:
                sweep_invoke_kwargs["base_config_path"] = sweep_base_config_path
            if sweep_gpus is not None:
                sweep_invoke_kwargs["gpus"] = sweep_gpus
            if sweep_deployment == "disagg":
                sweep_invoke_kwargs["deployment"] = "disagg"
            if sweep_disagg_spec is not None:
                sweep_invoke_kwargs["disagg_spec"] = copy.deepcopy(dict(sweep_disagg_spec))

            async_pair = (
                self._async_spool_pair("submit_sweep_plan", "collect_sweep_plan")
                if self._sweep_plan_fn is None
                else None
            )
            if async_pair is not None:
                submit_fn, _ = async_pair
                meta_raw = _invoke_flexible(submit_fn, **sweep_invoke_kwargs)
                meta = _as_result_mapping(meta_raw)
                return self._suspend_async_job(
                    task,
                    phase="frontier_scout",
                    meta=meta,
                    raw_submit=meta_raw,
                    context={
                        "decision": decision,
                        "summary": summary,
                        "payload": dict(payload),
                        "sweep_points": sweep_points,
                        "decision_path": str(decision_path) if decision_path is not None else "",
                        "turn_dir": str(turn_dir) if turn_dir is not None else "",
                    },
                    summary_prefix=(
                        f"submitted async frontier_scout sweep ({len(sweep_points)} point(s))"
                    ),
                )

            sweep_fn: Callable[..., Any] | None = self._sweep_plan_fn
            if sweep_fn is None and self.spool_executor is not None:
                cand_sweep = getattr(self.spool_executor, "run_sweep_plan", None)
                if callable(cand_sweep):
                    sweep_fn = cand_sweep
            if sweep_fn is not None:
                sweep_raw = _invoke_flexible(sweep_fn, **sweep_invoke_kwargs)
                return self._finalize_frontier_scout_sweep(
                    task,
                    decision=decision,
                    summary=summary,
                    payload=payload,
                    sweep_points=sweep_points,
                    sweep_raw=sweep_raw,
                    decision_path=decision_path,
                    turn_dir=turn_dir,
                )

        return WorkerOutcome(
            decision=decision,
            summary=summary,
            note=str(payload.get("note", "")),
            payload=dict(payload),
            blocked_reason=str(payload.get("blocked_reason", "")),
        )

    def run_challenger_review(
        self,
        target_id: str,
        *,
        reason: str,
        diff_text: str = "",
        changed_files: Sequence[str] = (),
        candidate_overlay_path: str | Path | None = None,
        receipt_summary: str = "",
        sibling_kernels: Sequence[str] = (),
        gate_trigger: str = "",
    ) -> WorkerOutcome:
        """Run one strictly stateless, fresh-eyes adversarial review via ``challenger``."""
        if self.preflight_result is None:
            self.preflight()
        agent = self.role_agents["challenger"]
        system_prompt = self.system_prompts["challenger"]
        decision_path, dispatch_path = allocate_decision_path(
            self.workspace,
            f"challenger-{target_id}",
            "challenger",
            attempt=1,
        )
        prompt = build_challenger_prompt(
            target_id=target_id,
            reason=reason,
            workspace=self.workspace,
            decision_path=decision_path,
            diff_text=diff_text,
            changed_files=changed_files,
            candidate_overlay_path=candidate_overlay_path,
            receipt_summary=receipt_summary,
            sibling_kernels=sibling_kernels,
            gate_trigger=gate_trigger,
            autonomy=self.autonomy,
        )
        self.turn_executor.run(
            TurnRequest(
                role="challenger",
                task_id=f"challenger-{target_id}",
                task_kind="challenger",
                what=f"challenge {target_id}",
                prompt=prompt,
                system_prompt=system_prompt,
                backend=agent.backend,
                model=agent.model,
                reasoning_effort=agent.reasoning_effort,
                extra_mcp_servers=agent.extra_mcp_servers,
                cwd=Path(self.task_spec.identity.trtllm_repo_path),
                decision_file=decision_path,
                dispatch_file=dispatch_path,
                fork_from=None,  # Strictly stateless fresh-eyes.
                priority=Priority.CRITICAL,
            )
        )
        payload = read_and_validate_decision(
            "challenger", decision_path, dispatch_path, strict=True
        )
        if payload is None:
            return WorkerOutcome(
                decision="NO_DECISION",
                summary=f"challenger wrote no fresh decision at {decision_path}",
            )
        mark_decision_consumed(decision_path)
        return WorkerOutcome(
            decision=str(payload["decision"]),
            summary=str(payload["summary"]),
            note=str(payload.get("note", "")),
            payload=dict(payload),
        )

    # ----------------------------------------------------- 0-token Python nodes
    def _run_verify_and_land(
        self,
        task: PerfTask,
        resume_context: Mapping[str, Any] | None = None,
    ) -> WorkerOutcome:
        target_id = task.ref.strip() or (task.depends_on[0] if task.depends_on else task.id)
        approved_paths: tuple[str, ...] = ()
        approval_note = ""
        precomputed_receipt: BenchReceipt | None = None
        skip_bench_runner = False

        async_rec, job_rc, guard_out = self._guard_async_job_for_collect(
            task, expected_phase="verify_and_land", resume_context=resume_context
        )
        if guard_out is not None:
            return guard_out
        if async_rec is not None:
            early_out, precomputed_receipt, ctx = self._collect_async_bench_candidate(
                task, async_rec, job_rc=job_rc, poll_verified=True
            )
            if early_out is not None:
                return early_out
            target_id = str(ctx.get("target_task_id") or target_id).strip() or target_id
            approved_paths = tuple(
                str(p) for p in (ctx.get("approved_paths") or ()) if str(p).strip()
            )
            approval_note = str(ctx.get("approval_note") or "").strip()
            skip_bench_runner = True

        if isinstance(resume_context, Mapping) and bool(resume_context.get("approval_granted")):
            approved_paths = tuple(
                str(p) for p in (resume_context.get("approved_paths") or ()) if str(p).strip()
            )
            approval_note = (
                str(resume_context.get("approval_note") or "").strip()
                or "approved via operator grant"
            )

        if not skip_bench_runner and self.integrator is not None:
            tree = self.integrator.tree(target_id)
            branch = self.integrator.branch(target_id)
            waiting_out = self._maybe_submit_async_bench_candidate(
                task,
                target_id,
                tree,
                branch,
                approved_paths=approved_paths,
                approval_note=approval_note,
                owner_role="verify_and_land",
            )
            if waiting_out is not None:
                return waiting_out

        outcome = self._integrate_candidate(
            target_id,
            task=task,
            task_title=task.goal[:120],
            approved_paths=approved_paths,
            approval_note=approval_note,
            precomputed_bench_receipt=precomputed_receipt,
            skip_bench_runner=skip_bench_runner,
        )
        if not outcome.merged:
            return self._outcome_for_failed_integration(
                target_id,
                outcome,
                task=task,
                task_title=task.goal[:120],
                success_decision="DONE",
            )
        self._write_task_receipt(
            task,
            decision="DONE",
            summary=outcome.detail,
            payload={
                "commit_sha": outcome.head,
                **({"approved_paths": list(approved_paths)} if approved_paths else {}),
            },
        )
        return WorkerOutcome(
            decision="DONE",
            summary=outcome.detail,
            payload={
                "commit_sha": outcome.head,
                "commits": outcome.commits,
                **({"approved_paths": list(approved_paths)} if approved_paths else {}),
            },
            landed=True,
        )

    def _compute_milestone_coverage_floor(
        self, ledger: AttributionLedger
    ) -> MilestoneCoverageFloor:
        """Compute Cut 4(a) coarse Agg/Disagg/Disk floor from owed provisional items + frontier."""
        owed = ledger.owed_items()
        if not owed:
            return MilestoneCoverageFloor()
        receipts_by_item: dict[str, dict[str, Any]] = {}
        rcpt_dir = self.workspace / RECEIPTS_DIRNAME
        if rcpt_dir.is_dir():
            for item in owed:
                candidates = [
                    rcpt_dir / f"{item.item_id}.json",
                    rcpt_dir / f"{item.receipt_id}.json",
                ]
                for path in candidates:
                    if path.is_file():
                        data = read_json(path)
                        if isinstance(data, Mapping):
                            receipts_by_item[item.item_id] = dict(data)
                            break
        frontier_deps: list[str] = []
        try:
            frontier = self.blackboard.load_frontier()
            for pt in frontier.points:
                dep = str(getattr(pt, "deployment", "") or "").strip().lower()
                if not dep:
                    topo = str(getattr(pt, "topology", "") or "").lower()
                    dep = "disagg" if "disagg" in topo else "agg"
                if dep and dep not in frontier_deps:
                    frontier_deps.append(dep)
        except Exception:
            pass
        return compute_milestone_coverage_floor(
            owed,
            receipts_by_item=receipts_by_item,
            frontier_deployments=frontier_deps,
        )

    def _resolve_milestone_target_kwargs(
        self,
        task: PerfTask,
        *,
        out_dir: Path,
        repo_path: Path,
    ) -> dict[str, Any]:
        """Resolve first-class Planner evaluation target fields for ``milestone_reconcile``."""
        task_eval = _extract_task_eval_spec(task)
        ms_deployment, ms_disagg_spec = _extract_deployment_and_disagg_spec(task_eval)
        ms_gpus: int | None = None
        if ms_disagg_spec is not None:
            ms_gpus = _extract_disagg_spec_gpus(
                ms_disagg_spec, resolve_config_gpus=self._config_ref_gpus
            )
        if ms_gpus is None:
            ms_gpus = _extract_gpus_from_mapping(
                task_eval, resolve_config_gpus=self._config_ref_gpus
            )
        if ms_gpus is None:
            ms_gpus = _extract_task_gpus(task)

        ms_base_config_path: Path | None = None
        ms_serving_config: dict[str, Any] | None = None
        if ms_disagg_spec is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            write_text_atomic(
                out_dir / "disagg_spec.yaml",
                yaml.safe_dump(ms_disagg_spec, sort_keys=False, allow_unicode=True),
            )
        elif ms_deployment != "disagg":
            raw_cfg: Any = None
            for cfg_key in ("base_config_path", "serving_config", "base_config", "seed_config"):
                val = task_eval.get(cfg_key)
                if (isinstance(val, Mapping) and val) or (
                    isinstance(val, (str, Path)) and str(val).strip()
                ):
                    raw_cfg = val
                    break
            if raw_cfg is not None:
                ms_base_config_path, _, _ = self._materialize_serving_config_value(
                    raw_cfg,
                    out_dir=out_dir,
                    tree=repo_path,
                )
                if isinstance(raw_cfg, Mapping):
                    ms_serving_config = copy.deepcopy(dict(raw_cfg))

        kwargs: dict[str, Any] = {}
        if ms_deployment:
            kwargs["deployment"] = ms_deployment
        if ms_disagg_spec is not None:
            kwargs["disagg_spec"] = copy.deepcopy(dict(ms_disagg_spec))
        if ms_base_config_path is not None:
            kwargs["base_config_path"] = ms_base_config_path
        if ms_serving_config is not None:
            kwargs["serving_config"] = ms_serving_config
        if ms_gpus is not None:
            kwargs["gpus"] = ms_gpus
        for field_name in ("point_id", "topology", "regime"):
            val = str(task_eval.get(field_name) or "").strip()
            if val:
                kwargs[field_name] = val
        return kwargs

    def _read_milestone_runtime_artifacts(
        self,
        raw_map: Mapping[str, Any],
        *,
        search_dirs: Sequence[Path],
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, bool]:
        """Locate ``l2_extra_suites_summary.json``, ``runtime_coverage.json``, and forbidden skipped marker."""
        extra_summary: dict[str, Any] | None = None
        runtime_cov: dict[str, Any] | None = None
        skipped_found = False

        if isinstance(raw_map.get("runtime_coverage"), Mapping):
            runtime_cov = dict(raw_map["runtime_coverage"])
        if isinstance(raw_map.get("l2_extra_summary"), Mapping):
            extra_summary = dict(raw_map["l2_extra_summary"])

        def _load_candidate(raw_path: Any) -> dict[str, Any] | None:
            if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
                return None
            p = Path(raw_path)
            if not p.is_absolute():
                p = self.workspace / p
            if p.is_file():
                loaded = read_json(p)
                if isinstance(loaded, Mapping):
                    return dict(loaded)
            return None

        if extra_summary is None:
            extra_summary = _load_candidate(raw_map.get("l2_extra_summary_path"))
        if runtime_cov is None:
            runtime_cov = _load_candidate(raw_map.get("runtime_coverage_path"))

        raw_arts = raw_map.get("artifacts")
        art_paths: list[Path] = []
        if isinstance(raw_arts, Mapping):
            for v in raw_arts.values():
                if isinstance(v, (str, Path)) and str(v).strip():
                    art_paths.append(Path(v))
        for sd in search_dirs:
            if sd.is_dir():
                for fname in (
                    "l2_extra_suites_summary.json",
                    "runtime_coverage.json",
                    "l2_extra_suites_skipped.json",
                ):
                    for found in sd.rglob(fname):
                        if found.is_file():
                            art_paths.append(found)
        for p in art_paths:
            if not p.is_file():
                continue
            nl = p.name.lower()
            if nl == "l2_extra_suites_skipped.json":
                skipped_found = True
            elif nl == "l2_extra_suites_summary.json" and extra_summary is None:
                loaded = read_json(p)
                if isinstance(loaded, Mapping):
                    extra_summary = dict(loaded)
            elif nl == "runtime_coverage.json" and runtime_cov is None:
                loaded = read_json(p)
                if isinstance(loaded, Mapping):
                    runtime_cov = dict(loaded)

        return extra_summary, runtime_cov, skipped_found

    def _provisional_batch_diff_stat(
        self, ledger: AttributionLedger, *, target_commits: Sequence[str]
    ) -> tuple[str, list[str]]:
        """Collect ``git diff --stat`` and changed file list across provisional batch commits."""
        repo_path = Path(self.task_spec.identity.trtllm_repo_path)
        commits = [str(c).strip() for c in target_commits if str(c).strip()]
        if not commits:
            commits = [item.commit_sha for item in ledger.owed_items() if item.commit_sha]
        if not commits:
            return "", []
        stat_chunks: list[str] = []
        changed_files: list[str] = []
        seen_files: set[str] = set()
        for sha in commits[:16]:
            st = _git_stdout(repo_path, "show", "--stat", "--format=%h %s", sha)
            if st:
                stat_chunks.append(st)
            names = _git_stdout(repo_path, "diff-tree", "--no-commit-id", "--name-only", "-r", sha)
            for ln in names.splitlines():
                fn = ln.strip()
                if fn and fn not in seen_files:
                    seen_files.add(fn)
                    changed_files.append(fn)
        return "\n\n".join(stat_chunks), changed_files

    def _materialize_milestone_receipt_from_raw(
        self,
        task: PerfTask,
        raw: Any,
        *,
        job_rc: int | None = None,
        meta: Mapping[str, Any] | None = None,
        expected_target: Mapping[str, Any] | None = None,
    ) -> WorkerOutcome | None:
        assert self.preflight_result is not None
        if isinstance(raw, WorkerOutcome) and raw.decision not in ("DONE", ""):
            return raw
        raw_map = _as_result_mapping(raw)
        if str(raw_map.get("decision", "")).upper() == "BLOCKED":
            attribution = self._attribute_and_maybe_dispatch_infra_failure(
                task=task,
                default_stage="accuracy",
                raw_res=raw_map,
                job_rc=job_rc,
                meta=meta,
            )
            return WorkerOutcome.from_raw(
                {**dict(raw_map), "failure_attribution": attribution.to_dict()}
            )

        if isinstance(raw, MilestoneReceipt):
            signed_ms = _sign_receipt_compat(raw, hmac_key=self._receipt_hmac_key)
            out_ms = self.workspace / MILESTONES_DIRNAME / f"{task.id}.json"
            write_receipt_json(out_ms, signed_ms)
        elif "bench_passed" in raw_map or "accuracy_passed" in raw_map or "ok" in raw_map:
            ms_dir = self.workspace / MILESTONES_DIRNAME / task.id
            ms_arts = _extract_artifact_paths(
                raw_map.get("artifact_paths") or raw_map.get("artifacts")
            )
            accuracy_scores = _extract_l2_accuracy_scores(
                raw_map,
                search_dirs=(ms_dir,),
            )
            extra_summary, runtime_cov, skipped_found = self._read_milestone_runtime_artifacts(
                raw_map,
                search_dirs=(ms_dir,),
            )
            if isinstance(extra_summary, Mapping):
                p_score = extra_summary.get("primary_score")
                p_bench = str(extra_summary.get("primary_benchmark") or "gsm8k")
                if isinstance(p_score, (int, float)) and p_bench not in accuracy_scores:
                    accuracy_scores[p_bench] = float(p_score)
                suite_reps = extra_summary.get("suite_reports")
                if isinstance(suite_reps, Mapping):
                    for sname, srep in suite_reps.items():
                        if isinstance(srep, Mapping):
                            if isinstance(srep.get("natural_al"), (int, float)):
                                accuracy_scores["natural_al"] = float(srep["natural_al"])
                            elif isinstance(srep.get("score"), (int, float)):
                                accuracy_scores[str(sname)] = float(srep["score"])

            raw_rc = raw_map.get("rc")
            rc_val: int | None = job_rc
            if raw_rc is not None and not isinstance(raw_rc, bool):
                try:
                    rc_val = int(raw_rc)
                except (TypeError, ValueError):
                    rc_val = job_rc
            job_failed = (raw_map.get("ok") is False) or (rc_val is not None and rc_val != 0)
            has_structured_l2_outcome = bool(accuracy_scores) or isinstance(extra_summary, Mapping)
            if job_failed and not has_structured_l2_outcome:
                attribution = self._attribute_and_maybe_dispatch_infra_failure(
                    task=task,
                    default_stage="accuracy",
                    raw_res=raw_map,
                    job_rc=rc_val,
                    meta=meta,
                )
                detail = str(raw_map.get("detail") or raw_map.get("summary") or "").strip()
                summary = (
                    f"milestone_reconcile {task.id} failed without valid L2 accuracy results "
                    f"(ok={raw_map.get('ok')!r}, rc={rc_val!r}); treating as environment failure "
                    "without triggering accuracy bisect"
                )
                if detail:
                    summary = f"{summary}: {detail}"
                return WorkerOutcome(
                    decision="BLOCKED",
                    blocked_reason="environment",
                    summary=summary,
                    payload={
                        "artifacts": ms_arts,
                        "ok": False,
                        "rc": rc_val,
                        "l2_results_missing": True,
                        "failure_attribution": attribution.to_dict(),
                        **({"detail": detail} if detail else {}),
                    },
                )

            head_sha = str(raw_map.get("commit_sha") or self._current_head())
            with self._ledger_lock, self.blackboard.locked():
                cur_ledger = AttributionLedger.load_or_empty(self.blackboard.ledger_path)
                default_commits = tuple(it.commit_sha for it in cur_ledger.owed_items())
            reconciled_commits = tuple(
                str(c) for c in (raw_map.get("reconciled_commits") or default_commits)
            )
            ok_default = bool(raw_map.get("ok", False))
            if "accuracy_passed" in raw_map:
                accuracy_passed = bool(raw_map["accuracy_passed"])
            else:
                threshold_ok = _evaluate_l2_accuracy_threshold(
                    accuracy_scores,
                    self.task_spec.gates.accuracy.l2_milestone,
                )
                accuracy_passed = (
                    ok_default if threshold_ok is None else (ok_default and threshold_ok)
                )

            # Fail-Closed Cut 3: abolish silent L2_EXTRA_SUITES skipping.
            extra_fail_reasons: list[str] = []
            if skipped_found:
                accuracy_passed = False
                extra_fail_reasons.append(
                    "legacy l2_extra_suites_skipped.json detected (fail-closed policy)"
                )
            if isinstance(extra_summary, Mapping):
                if extra_summary.get("passed") is False or bool(extra_summary.get("suites_failed")):
                    accuracy_passed = False
                    failed_list = [str(s) for s in (extra_summary.get("suites_failed") or ())]
                    extra_fail_reasons.append(
                        f"L2 extra suites failed/unexecuted: {', '.join(failed_list) or 'summary.passed=False'}"
                    )

            exp_tgt = expected_target if isinstance(expected_target, Mapping) else {}
            exp_dep = (
                str(
                    exp_tgt.get("deployment")
                    or (meta.get("deployment") if isinstance(meta, Mapping) else "")
                    or raw_map.get("deployment")
                    or ""
                )
                .strip()
                .lower()
            )
            exp_disk = bool(exp_tgt.get("disk_tier_expected", False))
            cov_verdict = str(raw_map.get("coverage_verdict") or "").strip()
            cov_reasons: tuple[str, ...] = ()
            if not cov_verdict and isinstance(runtime_cov, Mapping) and runtime_cov:
                cov_verdict, cov_reasons = evaluate_milestone_runtime_coverage(
                    runtime_cov,
                    expected_deployment=exp_dep,
                    expected_disk_tier=exp_disk,
                )
            if skipped_found and cov_verdict in ("", "PASS"):
                cov_verdict = "FAIL"
            if extra_fail_reasons and cov_verdict in ("", "PASS"):
                cov_verdict = "FAIL"
            if cov_verdict and cov_verdict.upper() != "PASS":
                accuracy_passed = False

            frontier_metrics = dict(raw_map.get("frontier_metrics") or {})
            for key in ("deployment", "topology", "point_id", "regime"):
                val = (
                    raw_map.get(key)
                    or (meta.get(key) if isinstance(meta, Mapping) else None)
                    or exp_tgt.get(key)
                )
                if val is not None and str(val).strip():
                    frontier_metrics.setdefault(key, str(val).strip())
            gpus_val = (
                raw_map.get("gpus")
                or (meta.get("gpus") if isinstance(meta, Mapping) else None)
                or exp_tgt.get("gpus")
            )
            if isinstance(gpus_val, int) and gpus_val > 0:
                frontier_metrics.setdefault("gpus", gpus_val)
            if cov_reasons or extra_fail_reasons:
                frontier_metrics["coverage_reasons"] = list((*extra_fail_reasons, *cov_reasons))

            signed_ms = _sign_receipt_compat(
                MilestoneReceipt(
                    milestone_id=str(raw_map.get("milestone_id") or task.id),
                    commit_sha=head_sha,
                    scenario_sha1=self.task_spec.scenario.scenario_sha1,
                    adapter_sha1=self.preflight_result.runner_manifest.adapter_sha1,
                    hygiene_ok=bool(raw_map.get("hygiene_ok", True)),
                    provenance_ok=bool(raw_map.get("provenance_ok", True)),
                    bench_passed=bool(raw_map.get("bench_passed", ok_default)),
                    accuracy_passed=accuracy_passed,
                    challenger_passed=bool(raw_map.get("challenger_passed", True)),
                    failed_requests=int(raw_map.get("failed_requests", 0) or 0),
                    fatal_errors=int(raw_map.get("fatal_errors", 0) or 0),
                    reconciled_commits=reconciled_commits,
                    accuracy_scores=accuracy_scores,
                    frontier_metrics=frontier_metrics,
                    artifact_paths=tuple(ms_arts),
                    runtime_coverage=dict(runtime_cov) if isinstance(runtime_cov, Mapping) else {},
                    coverage_verdict=cov_verdict,
                ),
                hmac_key=self._receipt_hmac_key,
            )
            out_ms = self.workspace / MILESTONES_DIRNAME / f"{task.id}.json"
            write_receipt_json(out_ms, signed_ms)
        return None

    def _run_milestone_reconcile(
        self,
        task: PerfTask,
        resume_context: Mapping[str, Any] | None = None,
    ) -> WorkerOutcome:
        assert self.preflight_result is not None
        if self._milestone_reconcile_fn is not None:
            return WorkerOutcome.from_raw(self._milestone_reconcile_fn(task, self))

        is_job_resume, _ = _extract_resume_job_rc(resume_context)
        collected_async = False
        async_rec, job_rc, guard_out = self._guard_async_job_for_collect(
            task, expected_phase="milestone_reconcile", resume_context=resume_context
        )
        if guard_out is not None:
            return guard_out
        if async_rec is not None:
            collected_async = True
            pair = self._async_spool_pair(
                "submit_milestone_reconcile", "collect_milestone_reconcile"
            )
            collect_fn = (
                pair[1]
                if pair is not None
                else getattr(self.spool_executor, "collect_milestone_reconcile", None)
            )
            if not callable(collect_fn):
                self._clear_async_job(task.id)
                return WorkerOutcome(
                    decision="BLOCKED",
                    blocked_reason="environment",
                    summary=(
                        f"cannot collect async milestone_reconcile job for {task.id}: "
                        "spool_executor missing collect_milestone_reconcile"
                    ),
                )
            raw = _call_collect_method(collect_fn, async_rec.get("meta") or {}, rc=job_rc)
            async_ctx = (
                async_rec.get("context") if isinstance(async_rec.get("context"), Mapping) else None
            )
            self._clear_async_job(task.id)
            early = self._materialize_milestone_receipt_from_raw(
                task,
                raw,
                job_rc=job_rc,
                meta=async_rec.get("meta") if isinstance(async_rec.get("meta"), Mapping) else None,
                expected_target=async_ctx,
            )
            if early is not None:
                return early

        ms_path = self._locate_milestone_receipt(task.id)
        if ms_path is None:
            repo_path = Path(self.task_spec.identity.trtllm_repo_path)
            head_overlay = repo_path / "candidate_overlay.yaml"
            milestone_overlay = (
                head_overlay if head_overlay.is_file() and not head_overlay.is_symlink() else None
            )
            ms_out_dir = self.workspace / MILESTONES_DIRNAME / task.id
            target_kwargs = self._resolve_milestone_target_kwargs(
                task,
                out_dir=ms_out_dir,
                repo_path=repo_path,
            )
            target_ctx: dict[str, Any] = {
                k: target_kwargs[k]
                for k in ("deployment", "gpus", "point_id", "topology", "regime")
                if k in target_kwargs
            }
            if target_kwargs.get("deployment") == "disagg" or target_kwargs.get("disagg_spec"):
                spec_str = yaml.safe_dump(
                    target_kwargs.get("disagg_spec") or {}, sort_keys=False
                ).lower()
                topo_str = str(target_kwargs.get("topology") or "").lower()
                if any(
                    tok in spec_str or tok in topo_str
                    for tok in ("disk_cache", "disk_tier", "kvdisk", "storage_path")
                ):
                    target_ctx["disk_tier_expected"] = True

            # Allow topology-scoped Agg legs when the campaign has a Disagg floor leg pending;
            # standalone L2 invocations without this env fail closed on disagg_accuracy.
            ms_extra_env: dict[str, str] = {}
            if str(target_kwargs.get("deployment") or "agg").lower() != "disagg":
                ms_extra_env["L2_ALLOW_TOPOLOGY_SCOPED_DISAGG"] = "1"

            async_pair = self._async_spool_pair(
                "submit_milestone_reconcile", "collect_milestone_reconcile"
            )
            if async_pair is not None and not is_job_resume and not collected_async:
                submit_fn, _ = async_pair
                meta_raw = _invoke_flexible(
                    submit_fn,
                    task=task,
                    wf=self,
                    workflow=self,
                    workspace=self.workspace,
                    commit_sha=self._current_head(),
                    repo_path=repo_path,
                    runner_dir=self.workspace / RUNNER_DIRNAME,
                    overlay_path=milestone_overlay,
                    out_dir=ms_out_dir,
                    **({"extra_env": ms_extra_env} if ms_extra_env else {}),
                    **target_kwargs,
                )
                meta = _as_result_mapping(meta_raw)
                return self._suspend_async_job(
                    task,
                    phase="milestone_reconcile",
                    meta=meta,
                    raw_submit=meta_raw,
                    context=target_ctx,
                    summary_prefix=f"submitted async milestone_reconcile job for {task.id}",
                )

            if self.spool_executor is not None and callable(
                getattr(self.spool_executor, "run_milestone_reconcile", None)
            ):
                raw = _invoke_flexible(
                    self.spool_executor.run_milestone_reconcile,
                    task=task,
                    wf=self,
                    workflow=self,
                    workspace=self.workspace,
                    commit_sha=self._current_head(),
                    repo_path=repo_path,
                    runner_dir=self.workspace / RUNNER_DIRNAME,
                    overlay_path=milestone_overlay,
                    out_dir=ms_out_dir,
                    **({"extra_env": ms_extra_env} if ms_extra_env else {}),
                    **target_kwargs,
                )
                early = self._materialize_milestone_receipt_from_raw(
                    task, raw, expected_target=target_ctx
                )
                if early is not None:
                    return early
                ms_path = self._locate_milestone_receipt(task.id)

        if ms_path is None:
            return WorkerOutcome(
                decision="BLOCKED",
                blocked_reason="prerequisite",
                summary=(
                    f"no signed MilestoneReceipt found for {task.id} and no "
                    "spool_executor/milestone_reconcile_fn configured"
                ),
            )
        try:
            loaded = _read_any_receipt(ms_path)
        except Exception as exc:
            return WorkerOutcome(
                decision="BLOCKED",
                blocked_reason="prerequisite",
                summary=f"invalid MilestoneReceipt at {ms_path}: {exc}",
            )
        if not isinstance(loaded, MilestoneReceipt):
            return WorkerOutcome(
                decision="BLOCKED",
                blocked_reason="prerequisite",
                summary=f"expected MilestoneReceipt at {ms_path}, got {type(loaded).__name__}",
            )
        if not _verify_receipt_digest_compat(loaded, hmac_key=self._receipt_hmac_key):
            return WorkerOutcome(
                decision="BLOCKED",
                blocked_reason="prerequisite",
                summary=f"MilestoneReceipt HMAC/digest mismatch at {ms_path}",
            )
        if loaded.scenario_sha1 != self.task_spec.scenario.scenario_sha1:
            return WorkerOutcome(
                decision="BLOCKED",
                blocked_reason="prerequisite",
                summary=(
                    f"MilestoneReceipt scenario_sha1 mismatch: {loaded.scenario_sha1!r} "
                    f"!= {self.task_spec.scenario.scenario_sha1!r}"
                ),
            )
        if not self.preflight_result.runner_manifest.accepts_adapter_sha1(loaded.adapter_sha1):
            return WorkerOutcome(
                decision="BLOCKED",
                blocked_reason="prerequisite",
                summary=(
                    f"MilestoneReceipt adapter_sha1 mismatch: {loaded.adapter_sha1!r} "
                    f"!= {self.preflight_result.runner_manifest.adapter_sha1!r}"
                ),
            )

        with self._ledger_lock, self.blackboard.locked():
            preview_ledger = AttributionLedger.load_or_empty(self.blackboard.ledger_path)
            coverage_floor = self._compute_milestone_coverage_floor(preview_ledger)
            diff_stat_text, batch_changed_files = self._provisional_batch_diff_stat(
                preview_ledger,
                target_commits=loaded.reconciled_commits,
            )

        # Fresh-eyes stateless Challenger semantic coverage & adversarial audit before promotion.
        if self.enable_challenger and loaded.all_checks_passed:
            receipt_summary = json.dumps(
                {
                    "milestone_id": loaded.milestone_id,
                    "commit_sha": loaded.commit_sha,
                    "bench_passed": loaded.bench_passed,
                    "accuracy_passed": loaded.accuracy_passed,
                    "accuracy_scores": loaded.accuracy_scores,
                    "frontier_metrics": loaded.frontier_metrics,
                    "runtime_coverage": loaded.runtime_coverage,
                    "coverage_verdict": loaded.coverage_verdict,
                    "coverage_floor": coverage_floor.to_dict(),
                    "reconciled_commits": list(loaded.reconciled_commits),
                },
                indent=2,
                sort_keys=True,
            )
            ch_out = self.run_challenger_review(
                target_id=task.id,
                reason=f"L2 milestone semantic coverage & adversarial audit for {task.id}",
                diff_text=diff_stat_text,
                changed_files=batch_changed_files,
                receipt_summary=receipt_summary,
                gate_trigger="L2 Milestone",
            )
            if ch_out.decision == "REVISE":
                return WorkerOutcome(
                    decision="REVISE",
                    summary=f"challenger blocked L2 milestone {task.id}: {ch_out.summary}",
                    payload={
                        "challenger": dict(ch_out.payload),
                        "objections": list(ch_out.payload.get("objections") or ()),
                    },
                )
            if ch_out.decision == "REJECT":
                return WorkerOutcome(
                    decision="GATE_REJECTED",
                    summary=f"challenger rejected L2 milestone {task.id}: {ch_out.summary}",
                    payload={
                        "challenger": dict(ch_out.payload),
                        "objections": list(ch_out.payload.get("objections") or ()),
                    },
                )
            if ch_out.decision == "ESCALATE_HUMAN":
                return WorkerOutcome(
                    decision="ESCALATE_HUMAN",
                    summary=f"challenger escalated L2 milestone {task.id}: {ch_out.summary}",
                    payload={
                        "challenger": dict(ch_out.payload),
                        "gate": ch_out.payload.get("gate", "Gate H4"),
                    },
                )

        roi_alerts: list[dict[str, Any]] = []
        with self._ledger_lock, self.blackboard.locked():
            ledger = AttributionLedger.load_or_empty(self.blackboard.ledger_path)
            coverage_floor = self._compute_milestone_coverage_floor(ledger)
            rec = reconcile_provisional_batch(
                ledger,
                loaded,
                passed=loaded.all_checks_passed,
                coverage_floor=coverage_floor,
            )

            if rec.passed:
                partial_leg_only = bool(rec.remaining_owed_commits) and not bool(
                    rec.promoted_commits
                )
                if not partial_leg_only:
                    # Evaluate heavy-item marginal ROI (notify / prune_suggest only; never auto-stops).
                    min_roi = self.task_spec.budget.min_marginal_roi_pct
                    low_roi_action = self.task_spec.budget.low_roi_action
                    raw_item_gains = loaded.frontier_metrics.get("item_marginal_gains")
                    item_gains = raw_item_gains if isinstance(raw_item_gains, Mapping) else {}
                    for item in ledger.items:
                        raw_gain = (
                            item.measured_marginal_gain_pct
                            if item.measured_marginal_gain_pct is not None
                            else item_gains.get(item.item_id, item.claimed_gain_pct)
                        )
                        if not isinstance(raw_gain, (int, float)) or isinstance(raw_gain, bool):
                            continue
                        roi_eval = evaluate_heavy_item_roi(
                            item,
                            remaining_marginal_gain_pct=float(raw_gain),
                            min_marginal_roi_pct=min_roi,
                            low_roi_action=low_roi_action,  # type: ignore[arg-type]
                        )
                        if roi_eval.requires_gate_h3:
                            item.roi_status = roi_eval.verdict.lower()
                            alert = roi_eval.to_dict()
                            roi_alerts.append(alert)
                            self._append_task_milestone(
                                task.id,
                                {
                                    "event": roi_eval.verdict,
                                    "action": low_roi_action,
                                    "item_id": item.item_id,
                                    "summary": roi_eval.reason,
                                    "wake_planner": True,
                                    "stop_campaign": False,
                                },
                            )

                self._save_ledger_with_audit(ledger)
                promoted_set = set(rec.promoted_commits)

                if not partial_leg_only:

                    def _promote_frontier(frontier: Any) -> None:
                        changed = False
                        for pt in frontier.points:
                            if pt.status == "provisional" and (
                                not promoted_set or pt.commit_sha in promoted_set
                            ):
                                pt.status = "verified"
                                changed = True
                        if changed:
                            frontier.recompute_pareto_front()

                    self.blackboard.update_frontier(_promote_frontier, bump_version=True)
            else:
                self._save_ledger_with_audit(ledger)

        if rec.passed:
            summary_msg = rec.reason
            if roi_alerts:
                flagged = ", ".join(a["item_id"] for a in roi_alerts)
                summary_msg = f"{summary_msg} (Gate H3 low-ROI advisory for: {flagged})"
            self._write_task_receipt(
                task,
                decision="DONE",
                summary=summary_msg,
                payload={"artifacts": [str(ms_path)]},
            )
            return WorkerOutcome(
                decision="DONE",
                summary=summary_msg,
                payload={"artifacts": [str(ms_path)], "roi_alerts": roi_alerts},
            )

        bisect_payload: dict[str, Any] | None = None
        next_commit: str | None = None
        if rec.bisect_session is not None:
            bisect_payload = rec.bisect_session.to_dict()
            next_commit = rec.bisect_session.next_step().next_commit
            write_json_atomic(
                self.workspace / MILESTONES_DIRNAME / f"{task.id}.bisect.json",
                bisect_payload,
            )
        return WorkerOutcome(
            decision="BLOCKED",
            blocked_reason="reconcile_failed",
            summary=rec.reason,
            payload={
                "bisect": bisect_payload,
                "bisect_next_commit": next_commit,
            },
        )

    def _finalize_profile_capture_result(
        self,
        task: PerfTask,
        raw: Any,
        *,
        job_rc: int | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> WorkerOutcome:
        if isinstance(raw, WorkerOutcome):
            outcome = raw
        elif isinstance(raw, Mapping) and "decision" in raw:
            outcome = WorkerOutcome.from_raw(raw)
        else:
            raw_map = _as_result_mapping(raw)
            ok = bool(raw_map.get("ok", True))
            arts = _extract_artifact_paths(raw_map.get("artifacts"))
            detail = str(
                raw_map.get("summary")
                or raw_map.get("detail")
                or (
                    f"profile_capture {task.id} succeeded"
                    if ok
                    else f"profile_capture {task.id} failed"
                )
            )
            if ok:
                outcome = WorkerOutcome(
                    decision="DONE",
                    summary=detail,
                    payload={"artifacts": arts, **raw_map},
                )
            else:
                attribution = self._attribute_and_maybe_dispatch_infra_failure(
                    task=task,
                    default_stage="bench",
                    raw_res=raw_map,
                    job_rc=job_rc,
                    meta=meta,
                )
                outcome = WorkerOutcome(
                    decision="BLOCKED",
                    blocked_reason=str(raw_map.get("blocked_reason") or "environment"),
                    summary=detail,
                    payload={
                        "artifacts": arts,
                        **raw_map,
                        "failure_attribution": attribution.to_dict(),
                    },
                )
        if outcome.decision == "BLOCKED" and "failure_attribution" not in outcome.payload:
            attribution = self._attribute_and_maybe_dispatch_infra_failure(
                task=task,
                default_stage="bench",
                raw_res=outcome.payload or {"detail": outcome.summary or outcome.note},
                job_rc=job_rc,
                meta=meta,
            )
            outcome.payload["failure_attribution"] = attribution.to_dict()
        if outcome.decision in ("DONE", "ANALYSIS_READY"):
            self._write_task_receipt(
                task,
                decision=outcome.decision,
                summary=outcome.summary or f"profile_capture {task.id} succeeded",
                payload=outcome.payload,
            )
        return outcome

    def _run_profile_capture(
        self,
        task: PerfTask,
        resume_context: Mapping[str, Any] | None = None,
    ) -> WorkerOutcome:
        if self._profile_capture_fn is not None:
            return WorkerOutcome.from_raw(self._profile_capture_fn(task, self))

        async_rec, job_rc, guard_out = self._guard_async_job_for_collect(
            task, expected_phase="profile_capture", resume_context=resume_context
        )
        if guard_out is not None:
            return guard_out
        if async_rec is not None:
            pair = self._async_spool_pair("submit_profile_capture", "collect_profile_capture")
            collect_fn = (
                pair[1]
                if pair is not None
                else getattr(self.spool_executor, "collect_profile_capture", None)
            )
            if not callable(collect_fn):
                self._clear_async_job(task.id)
                return WorkerOutcome(
                    decision="BLOCKED",
                    blocked_reason="environment",
                    summary=(
                        f"cannot collect async profile_capture job for {task.id}: "
                        "spool_executor missing collect_profile_capture"
                    ),
                )
            raw = _call_collect_method(collect_fn, async_rec.get("meta") or {}, rc=job_rc)
            self._clear_async_job(task.id)
            return self._finalize_profile_capture_result(
                task,
                raw,
                job_rc=job_rc,
                meta=async_rec.get("meta") if isinstance(async_rec.get("meta"), Mapping) else None,
            )

        def _profile_invoke_kwargs(profile_out_dir: Path) -> dict[str, Any]:
            ref_id = task.ref.strip() if task.ref else ""
            ref_payload: Mapping[str, Any] = self._read_task_receipt(ref_id) or {} if ref_id else {}
            tree = Path(self.task_spec.identity.trtllm_repo_path)
            if self.integrator is not None and ref_id:
                cand_tree = self.integrator.tree(ref_id)
                if (cand_tree / ".git").exists():
                    tree = cand_tree
            ov_data = self._read_overlay_mapping(tree)
            plan = self._resolve_eval_config_plan(
                task,
                ref_id or task.id,
                tree,
                out_dir=profile_out_dir,
                eff_payload=ref_payload,
                ov_data=ov_data,
            )
            profile_gpus, profile_deployment, profile_disagg_spec = (
                self._resolve_invocation_gpus_and_disagg(
                    task=task,
                    eff_payload=ref_payload,
                    task_meta=plan["planner_eval"],
                    ov_data=ov_data,
                    matched_seed_dict=plan["serving_config"],
                    explicit_seed_match=bool(plan["explicit_config_match"]),
                    explicit_config_path=plan["explicit_config_path"],
                    ordered_sources=plan["ordered_sources"],
                    resolved_disagg_spec=plan["disagg_spec"],
                    primary_config_locked=bool(
                        plan["config_source"]
                        and not str(plan["config_source"]).startswith("seed_fallback:")
                    ),
                    tree=tree,
                    target_graph_task=plan["target_graph_task"],
                )
            )
            resolved_base_cfg = plan["base_config_path"] if profile_deployment != "disagg" else None

            invoke_kw: dict[str, Any] = {
                "task": task,
                "wf": self,
                "workflow": self,
                "workspace": self.workspace,
                "commit_sha": _git_stdout(tree, "rev-parse", "HEAD") or self._current_head(),
                "repo_path": tree,
                "runner_dir": self.workspace / RUNNER_DIRNAME,
                "out_dir": profile_out_dir,
            }
            if resolved_base_cfg is not None:
                invoke_kw["base_config_path"] = resolved_base_cfg
            if profile_gpus is not None:
                invoke_kw["gpus"] = profile_gpus
            if profile_deployment == "disagg":
                invoke_kw["deployment"] = "disagg"
            if profile_disagg_spec is not None:
                invoke_kw["disagg_spec"] = copy.deepcopy(dict(profile_disagg_spec))
            return invoke_kw

        async_pair = self._async_spool_pair("submit_profile_capture", "collect_profile_capture")
        if async_pair is not None:
            submit_fn, _ = async_pair
            profile_out_dir = self.workspace / TASKS_DIRNAME / task.id / "profile"
            meta_raw = _invoke_flexible(submit_fn, **_profile_invoke_kwargs(profile_out_dir))
            meta = _as_result_mapping(meta_raw)
            return self._suspend_async_job(
                task,
                phase="profile_capture",
                meta=meta,
                raw_submit=meta_raw,
                summary_prefix=f"submitted async profile_capture job for {task.id}",
            )

        if self.spool_executor is not None and callable(
            getattr(self.spool_executor, "run_profile_capture", None)
        ):
            profile_out_dir = self.workspace / TASKS_DIRNAME / task.id / "profile"
            raw = _invoke_flexible(
                self.spool_executor.run_profile_capture,
                **_profile_invoke_kwargs(profile_out_dir),
            )
            return self._finalize_profile_capture_result(task, raw)
        script = self.workspace / RUNNER_DIRNAME / "run_profile.sh"
        if (
            self.task_spec.environment is not None
            and self.task_spec.environment.kind == "local"
            and script.is_file()
        ):
            done = subprocess.run(
                [str(script), task.id],
                cwd=str(self.workspace),
                capture_output=True,
                text=True,
                check=False,
            )
            if done.returncode == 0:
                return WorkerOutcome(
                    decision="DONE",
                    summary=done.stdout.strip() or f"profile_capture {task.id} succeeded",
                )
            return WorkerOutcome(
                decision="BLOCKED",
                blocked_reason="environment",
                summary=f"run_profile.sh exited {done.returncode}: {done.stderr.strip()[:400]}",
            )
        return WorkerOutcome(
            decision="BLOCKED",
            blocked_reason="prerequisite",
            summary="no profile_capture_fn or spool_executor configured",
        )

    def _run_task(
        self,
        task: PerfTask,
        resume_context: Mapping[str, Any] | None,
    ) -> WorkerOutcome:
        self._write_heartbeat()
        if task.kind == "verify_and_land":
            return self._run_verify_and_land(task, resume_context)
        if task.kind == "milestone_reconcile":
            return self._run_milestone_reconcile(task, resume_context)
        if task.kind == "profile_capture":
            return self._run_profile_capture(task, resume_context)
        if task.kind == "optimize":
            return self._run_optimizer_task(task, resume_context)
        return self._run_analyst_task(task, resume_context)

    def _free_gpus(self) -> int:
        if self.spool_executor is not None and callable(
            getattr(self.spool_executor, "free_gpus", None)
        ):
            return int(self.spool_executor.free_gpus())
        if self.task_spec.device is not None:
            return int(self.task_spec.device.gpus_per_node)
        if (
            self.task_spec.environment is not None
            and self.task_spec.environment.gpus_per_node is not None
        ):
            return int(self.task_spec.environment.gpus_per_node)
        return 8

    def _resource_snapshot(self) -> dict[str, Any]:
        if self.spool_executor is not None and callable(
            getattr(self.spool_executor, "resource_snapshot", None)
        ):
            snap = self.spool_executor.resource_snapshot()
            if isinstance(snap, Mapping):
                return dict(snap)
        snap: dict[str, Any] = {
            "free_gpus": self._free_gpus(),
            "e2e_reconcile_owed": self.blackboard.provisional_owed_count(),
        }
        if self.task_spec.environment is not None:
            snap["environment_kind"] = self.task_spec.environment.kind
            snap["bench_pools"] = [s.name for s in self.task_spec.environment.bench_sessions()]
            snap["dev_pools"] = [s.name for s in self.task_spec.environment.dev_sessions()]
        return snap

    def _probe_job_progress(self, task: PerfTask, job_id: str, spool: str) -> dict[str, Any] | None:
        if self.spool_executor is not None and callable(
            getattr(self.spool_executor, "probe_job_progress", None)
        ):
            res = self.spool_executor.probe_job_progress(task, job_id, spool)
            if isinstance(res, Mapping):
                return dict(res)
        return None

    def _poll_job(
        self, task: PerfTask, job_id: str, spool: str
    ) -> JobPollResult | tuple[bool, int | None] | bool | None:
        if self._poll_job_fn is not None:
            return self._poll_job_fn(task, job_id, spool)
        if self.spool_executor is not None and callable(
            getattr(self.spool_executor, "poll_job", None)
        ):
            return _normalize_poll_result(self.spool_executor.poll_job(task, job_id, spool))
        if task.waiting_watch_path:
            local_watch = self._resolve_local_spool_dir(task.waiting_watch_path)
            return _normalize_poll_result(poll_watch_path(local_watch))
        if spool and job_id:
            local_target = self._resolve_local_spool_dir(spool)
            watch_path = (
                local_target
                if local_target.suffix in (".rc", ".json")
                else (local_target / "done" / f"{job_id}.rc")
            )
            return _normalize_poll_result(poll_watch_path(watch_path))
        return None

    def _on_task_finished(self, task: PerfTask, outcome: WorkerOutcome) -> None:
        """Preserve Layer-1 ``turns_dir`` metadata in ``blackboard/index.yaml``."""
        turns_root = self.workspace / TASKS_DIRNAME / task.id / TURNS_DIRNAME
        if turns_root.is_dir():
            sub_dirs = sorted(p for p in turns_root.iterdir() if p.is_dir())
            if sub_dirs:
                last_dir = sub_dirs[-1]
                artifacts: list[Path] = []
                rec_path = self._task_receipt_path(task.id)
                if rec_path.is_file():
                    artifacts.append(rec_path)
                role_name = (
                    "optimizer"
                    if task.kind == "optimize"
                    else (
                        "analyst"
                        if task.kind
                        in ("frontier_scout", "profile_analyze", "prescreen", "postmortem")
                        else task.kind
                    )
                )
                register_turn_in_index(
                    self.blackboard,
                    task_id=task.id,
                    task_kind=task.kind,
                    role=role_name,
                    turn_id=last_dir.name,
                    turn_dir=last_dir,
                    status=task.status,
                    summary=outcome.summary or outcome.note,
                    artifact_paths=artifacts,
                )
        self._maybe_gc_terminal_worktree(task, outcome)

    # --------------------------------------------------------------- deliver
    def deliver(self, verdict: str) -> Path:
        """Generate ``<workspace>/optimization_report.md`` with frontier and attribution ledger."""
        assert self.preflight_result is not None
        frontier = self.blackboard.load_frontier()
        ledger = AttributionLedger.load_or_empty(self.blackboard.ledger_path)
        falsified = self.blackboard.load_falsified()
        graph_path = self.workspace / GRAPH_FILENAME
        graph = PerfGraph.load(graph_path) if graph_path.is_file() else PerfGraph()
        owed_count = self.blackboard.provisional_owed_count()
        current_head = self._current_head()

        lines: list[str] = [
            "# TensorRT-LLM `perf_optimize_v2` Optimization Report",
            "",
            f"- **Campaign Verdict**: `{verdict}`",
            f"- **Generated At**: `{utc_now()}`",
            f"- **Workspace**: `{self.workspace}`",
            f"- **Target Architecture**: `{self.task_spec.identity.arch}`",
            f"- **Harness**: `{self.task_spec.scenario.harness}` "
            f"(`scenario_sha1={self.task_spec.scenario.scenario_sha1}`)",
            f"- **Runner Adapter**: `v{self.preflight_result.runner_manifest.adapter_version}` "
            f"(`adapter_sha1={self.preflight_result.runner_manifest.adapter_sha1}`)",
            f"- **Repository**: `{self.task_spec.identity.trtllm_repo_path}` "
            f"(base=`{self.preflight_result.base_commit or 'n/a'}`, head=`{current_head or 'n/a'}`)",
            f"- **Objective Mode**: `{self.task_spec.objective.mode}`",
            f"- **Autonomy Mode**: `{self.autonomy}`",
            f"- **Remaining `e2e_reconcile_owed`**: `{owed_count}`",
            "",
            "## 1. Pareto Frontier Evolution",
            "",
            format_frontier_summary(frontier),
            "",
            "## 2. Attribution Ledger",
            "",
            format_ledger_summary(ledger, e2e_reconcile_owed=owed_count),
        ]

        if ledger.items:
            lines.extend(
                [
                    "",
                    "| Item ID | Commit | Tier | Status | Owed | LOC (+/-) | Shared Core | "
                    "Claimed Gain | Marginal Gain | Milestone | ROI | Audit |",
                    "|---|---|---|---|---|---:|---|---:|---:|---|---|---|",
                ]
            )
            auto_approved_items = []
            for item in ledger.items:
                claimed = (
                    f"{item.claimed_gain_pct:+.2f}%" if item.claimed_gain_pct is not None else "-"
                )
                marginal = (
                    f"{item.measured_marginal_gain_pct:+.2f}%"
                    if item.measured_marginal_gain_pct is not None
                    else "-"
                )
                is_auto = "auto_approved_unattended: true" in str(item.notes or "")
                if is_auto:
                    auto_approved_items.append(item)
                audit_cell = "`auto_approved_unattended: true`" if is_auto else (item.notes or "-")
                lines.append(
                    f"| `{item.item_id}` | `{item.commit_sha[:10]}` | `{item.tier}` | "
                    f"`{item.land_status}` | `{item.e2e_reconcile_owed}` | "
                    f"+{item.loc_added}/-{item.loc_deleted} ({item.loc_delta:+d}) | "
                    f"`{item.touches_shared_core}` | {claimed} | {marginal} | "
                    f"`{item.reconciled_by_milestone or '-'}` | `{item.roi_status}` | {audit_cell} |"
                )
            if auto_approved_items:
                lines.extend(["", "### Unattended Auto-Approval Audit", ""])
                for item in auto_approved_items:
                    lines.append(
                        f"- `{item.item_id}` @ `{item.commit_sha[:10]}`: "
                        f"`auto_approved_unattended: true` ({item.notes})"
                    )

        if ledger.milestones:
            lines.extend(["", "### L2 Milestone History", ""])
            for ms in ledger.milestones:
                lines.append(
                    f"- `{ms.get('milestone_id', '?')}` @ `{str(ms.get('commit_sha', ''))[:10]}`: "
                    f"passed=`{ms.get('passed')}`, commits=`{ms.get('target_commits', [])}`"
                )

        lines.extend(
            [
                "",
                "## 3. Falsified Hypotheses",
                "",
            ]
        )
        if falsified:
            for entry in falsified:
                lines.append(
                    f"- `{entry.get('hypothesis_id', '?')}` (task `{entry.get('task_id', '')}`): "
                    f"{entry.get('summary', '')}"
                )
        else:
            lines.append("*(None recorded.)*")

        lines.extend(
            [
                "",
                "## 4. Task Graph & Turn Archive Summary",
                "",
                format_graph_summary(graph),
                "",
                f"- Blackboard Layer-1 index: `{self.blackboard.index_path}`",
                f"- Frozen run manifest: `{self.preflight_result.manifest_path}`",
                f"- Host facts snapshot: `{self.preflight_result.host_facts_path}`",
            ]
        )

        report_path = self.workspace / REPORT_FILENAME
        write_text_atomic(report_path, "\n".join(lines).strip() + "\n")
        return report_path

    # ---------------------------------------------- startup & lease supervision
    def _resolve_local_spool_dir(self, remote_spool: str) -> Path:
        cleaned = remote_spool.strip().rstrip("/")
        if self.spool_executor is not None:
            mapper = getattr(self.spool_executor, "mount_map", None)
            if mapper is not None and callable(getattr(mapper, "to_local", None)):
                try:
                    return Path(mapper.to_local(cleaned, strict=False))
                except Exception:
                    pass
            to_local = getattr(self.spool_executor, "_to_local", None)
            if callable(to_local):
                try:
                    return Path(to_local(cleaned))
                except Exception:
                    pass
        try:
            env_mapper = MountPathMapper.from_env()
            if env_mapper:
                return Path(env_mapper.to_local(cleaned, strict=False))
            env_spec = self.task_spec.environment
            access = getattr(env_spec, "access", None) if env_spec is not None else None
            raw_map = _access_attr(access, "mount_map", None) if access is not None else None
            if isinstance(raw_map, str) and raw_map.strip():
                acc_mapper = MountPathMapper.parse(raw_map)
                if acc_mapper:
                    return Path(acc_mapper.to_local(cleaned, strict=False))
            elif isinstance(raw_map, Mapping) and raw_map:
                acc_mapper = MountPathMapper.from_mapping(raw_map)
                if acc_mapper:
                    return Path(acc_mapper.to_local(cleaned, strict=False))
        except Exception:
            pass
        return Path(cleaned)

    def _reconcile_orphaned_pending_jobs(self, *, default_spool: str | None = None) -> None:
        """Cancel orphaned ``pending/`` spool scripts not referenced by any ``waiting_job`` task."""
        graph_path = self.workspace / GRAPH_FILENAME
        if not graph_path.is_file():
            return
        try:
            graph = PerfGraph.load(graph_path)
        except Exception as exc:
            self.log(
                f"[recovery] skipped orphan pending cleanup (failed loading {graph_path}): {exc}"
            )
            return

        active_ids: set[str] = {
            t.waiting_job_id.strip()
            for t in graph.tasks
            if t.status == "waiting_job" and t.waiting_job_id.strip()
        }
        for t in graph.tasks:
            if t.status in ("waiting_job", "running", "pending"):
                rec = self._read_async_job(t.id)
                if rec is not None:
                    rec_jid = str(rec.get("job_id") or "").strip()
                    if rec_jid:
                        active_ids.add(rec_jid)

        reconcile_fn = (
            getattr(self.spool_executor, "reconcile_orphaned_pending", None)
            if self.spool_executor is not None
            else None
        )
        if callable(reconcile_fn):
            try:
                result = reconcile_fn(active_ids)
                self.log(
                    f"[recovery] reconciled orphaned pending spool jobs "
                    f"(active={sorted(active_ids)}): {result}"
                )
            except Exception as exc:
                self.log(f"[recovery] reconcile_orphaned_pending failed (ignored): {exc}")
            return

        if not default_spool:
            return
        local_spool = self._resolve_local_spool_dir(default_spool)
        pending_dir = local_spool / "pending"
        if not pending_dir.is_dir():
            return
        cancel_dir = local_spool / "cancel"
        cancelled: list[str] = []
        try:
            for script in sorted(pending_dir.glob("*.sh")):
                jid = script.stem
                if jid in active_ids:
                    continue
                cancel_dir.mkdir(parents=True, exist_ok=True)
                script.rename(cancel_dir / script.name)
                cancelled.append(jid)
            if cancelled:
                self.log(
                    f"[recovery] cancelled orphaned pending spool scripts under {local_spool}: "
                    f"{cancelled}"
                )
        except OSError as exc:
            self.log(f"[recovery] local orphan pending cleanup failed (ignored): {exc}")

    def _record_lease_reclaimed_milestone(
        self,
        item: Mapping[str, Any],
        *,
        site_id: str = "",
        interconnect_class: str = "",
    ) -> None:
        job_id = str(item.get("job_id") or "").strip()
        nodes = item.get("nodes")
        eff_site = str(item.get("site_id") or site_id or "").strip()
        eff_ic = str(item.get("interconnect_class") or interconnect_class or "").strip()
        reason = (
            str(item.get("reason") or "").strip()
            or f"reclaimed idle {nodes or 1}-node lease {job_id or 'unknown'}"
        )
        extra: dict[str, Any] = {"action": "RECLAIMED"}
        for key, val in item.items():
            key_str = str(key)
            if key_str in ("event", "at", "reason", "site_decisions", "reclaimed"):
                continue
            if val is not None and val != "":
                extra[key_str] = val
        if eff_site:
            extra.setdefault("site_id", eff_site)
        if eff_ic:
            extra.setdefault("interconnect_class", eff_ic)
        self.log(
            f"[lease] LEASE_RECLAIMED (job_id={job_id or '-'}, nodes={nodes}, "
            f"site={eff_site or '-'}): {reason}"
        )
        try:
            append_campaign_milestone(
                self.workspace,
                "LEASE_RECLAIMED",
                reason=reason,
                extra=extra,
            )
        except OSError:
            pass

    def _record_nested_reclaimed_milestones(self, item: Mapping[str, Any]) -> None:
        nested = item.get("reclaimed")
        if not isinstance(nested, Sequence) or isinstance(nested, (str, bytes)):
            return
        parent_site = str(item.get("site_id") or "").strip()
        parent_ic = str(item.get("interconnect_class") or "").strip()
        for rec in nested:
            if isinstance(rec, Mapping):
                self._record_lease_reclaimed_milestone(
                    rec,
                    site_id=parent_site,
                    interconnect_class=parent_ic,
                )

    def _build_lease_tick_fn(
        self,
        *,
        default_spool: str | None = None,
    ) -> Callable[[], Mapping[str, Any] | None] | None:
        """Build the periodic background lease supervision callback for ``PerfGraphOrchestrator``."""
        if self._lease_tick_fn is not None:
            custom_tick = self._lease_tick_fn

            def _observed_custom_lease_tick() -> Mapping[str, Any] | None:
                raw = custom_tick()
                payload = _normalize_lease_decision_payload(raw)
                if payload:
                    self._observe_lease_tick_result(payload)
                return raw

            return _observed_custom_lease_tick
        if not self.enable_auto_lease:
            return None

        exec_ensure = (
            getattr(self.spool_executor, "ensure_capacity_for_pending", None)
            if self.spool_executor is not None
            else None
        )
        if callable(exec_ensure):

            def _delegated_lease_tick() -> dict[str, Any] | None:
                decision = exec_ensure()
                payload = _normalize_lease_decision_payload(decision)
                if not payload:
                    return None
                site_decisions = payload.get("site_decisions")
                if isinstance(site_decisions, Sequence) and not isinstance(
                    site_decisions, (str, bytes)
                ):
                    winner_key = (
                        str(payload.get("site_id") or "").strip(),
                        str(payload.get("job_id") or "").strip(),
                        str(payload.get("action") or "").strip().upper(),
                    )
                    for item in site_decisions:
                        if not isinstance(item, Mapping):
                            continue
                        act = str(item.get("action") or "").strip().upper()
                        if act == "RECLAIMED":
                            if isinstance(item.get("reclaimed"), Sequence) and not isinstance(
                                item.get("reclaimed"), (str, bytes)
                            ):
                                self._record_nested_reclaimed_milestones(item)
                            else:
                                self._record_lease_reclaimed_milestone(item)
                            continue
                        self._record_nested_reclaimed_milestones(item)
                        if act not in ("PROVISIONED", "EXCEEDS_MAX_WALL"):
                            continue
                        item_key = (
                            str(item.get("site_id") or "").strip(),
                            str(item.get("job_id") or "").strip(),
                            act,
                        )
                        if item_key == winner_key:
                            continue
                        event_name = (
                            "LEASE_PROVISIONED"
                            if act == "PROVISIONED"
                            else "LEASE_CAPACITY_WARNING"
                        )
                        item_reason = str(item.get("reason") or "").strip() or (
                            f"provisioned lease job {item.get('job_id') or 'unknown'}"
                            if act == "PROVISIONED"
                            else "pending job wall time exceeds maximum lease wall time"
                        )
                        extra: dict[str, Any] = {"action": act}
                        for key, val in item.items():
                            key_str = str(key)
                            if key_str in ("event", "at", "reason"):
                                continue
                            if val is not None and val != "":
                                extra[key_str] = val
                        try:
                            append_campaign_milestone(
                                self.workspace,
                                event_name,
                                reason=item_reason,
                                extra=extra,
                            )
                        except OSError:
                            pass
                else:
                    act_single = str(payload.get("action") or "").strip().upper()
                    if act_single == "RECLAIMED":
                        if isinstance(payload.get("reclaimed"), Sequence) and not isinstance(
                            payload.get("reclaimed"), (str, bytes)
                        ):
                            self._record_nested_reclaimed_milestones(payload)
                        else:
                            self._record_lease_reclaimed_milestone(payload)
                    else:
                        self._record_nested_reclaimed_milestones(payload)
                self._observe_lease_tick_result(payload)
                return payload

            return _delegated_lease_tick

        del default_spool
        return None

    # ------------------------------------------------------------------- run
    def run(self) -> WorkflowResult:
        """Execute ``preflight -> execution -> deliver`` and return :class:`WorkflowResult`."""
        preflight = self.preflight_result or self.preflight()
        if self.enable_primers:
            self.start_primers()

        default_spool: str | None = None
        if self.task_spec.environment is not None:
            bench_sessions = self.task_spec.environment.bench_sessions()
            if bench_sessions:
                default_spool = bench_sessions[0].spool
            elif self.task_spec.environment.spool:
                default_spool = self.task_spec.environment.spool
            elif self.task_spec.environment.sessions:
                default_spool = self.task_spec.environment.sessions[0].spool
        if default_spool is None and self.spool_executor is not None:
            exec_spool = str(getattr(self.spool_executor, "default_spool_dir", "") or "").strip()
            default_spool = exec_spool or None

        self._reconcile_orphaned_pending_jobs(default_spool=default_spool)
        lease_tick_fn = self._build_lease_tick_fn(default_spool=default_spool)

        services = CallbackPerfServices(
            plan_fn=self._plan,
            run_task_fn=self._run_task,
            free_gpus_fn=self._free_gpus,
            poll_job_fn=self._poll_job,
            probe_job_progress_fn=self._probe_job_progress,
            final_check_fn=self._final_check_fn,
            resource_snapshot_fn=self._resource_snapshot,
            on_task_finished_fn=self._on_task_finished,
            log_fn=self.log,
            checkpoint_fn=self._write_heartbeat,
        )

        max_gpus = self._free_gpus()
        self.orchestrator = PerfGraphOrchestrator(
            services,
            self.workspace,
            blackboard=self.blackboard,
            revision_cap=self.revision_cap,
            max_attempts=self.max_attempts,
            max_parallel=self.max_parallel,
            poll_s=self.poll_s,
            event_window_s=self.event_window_s,
            max_gpus=max_gpus,
            max_gpu_hours=self.task_spec.budget.max_gpu_hours,
            max_wall_hours=self.task_spec.budget.max_wall_hours,
            denied_paths=self.task_spec.search_space.code_policy.denied_paths,
            default_spool=default_spool,
            planner_retry_s=self.planner_retry_s,
            on_heartbeat=self._write_heartbeat,
            on_lease_tick=lease_tick_fn,
            lease_tick_interval_s=self.lease_tick_interval_s,
            on_executor_incident=(self._run_executor_turn if self._executor_enabled() else None),
            executor_cooldown_s=self.executor_cooldown_s,
            waiting_job_stall_s=self.waiting_job_stall_s,
            waiting_job_stall_cooldown_s=self.waiting_job_stall_cooldown_s,
        )

        self._stopped_event.clear()
        verdict = "interrupted"
        try:
            verdict = self.orchestrator.run()
        finally:
            if verdict in ("stopped", "interrupted") or (
                self.orchestrator is not None and self.orchestrator.is_force_stopped
            ):
                self._stopped_event.set()
            if self._primer_pool is not None:
                self._primer_pool.shutdown(wait=False, cancel_futures=True)
                self._primer_pool = None
            self._write_exit(verdict)

        report_path = self.deliver(verdict)
        frontier = self.blackboard.load_frontier()
        return WorkflowResult(
            verdict=verdict,
            workspace=self.workspace,
            report_path=report_path,
            preflight=preflight,
            frontier_version=frontier.version,
            e2e_reconcile_owed=self.blackboard.provisional_owed_count(),
        )


__all__ = [
    "ASYNC_JOB_FILENAME",
    "DEFAULT_EXECUTOR_DISPATCH_TIMEOUT_S",
    "DEFAULT_EXECUTOR_INCIDENT_TIMEOUT_S",
    "DISPATCH_DIRNAME",
    "EXIT_FILENAME",
    "FinalCheckFn",
    "HEARTBEAT_FILENAME",
    "HOST_FACTS_FILENAME",
    "MANIFEST_FILENAME",
    "MILESTONES_DIRNAME",
    "PerfOptimizeV2Workflow",
    "PollJobFn",
    "PreflightResult",
    "RECEIPT_HMAC_KEY_FILENAME",
    "PythonTaskHook",
    "RECEIPTS_DIRNAME",
    "REPORT_FILENAME",
    "RUNNER_DIRNAME",
    "RUNNER_MANIFEST_FILENAME",
    "RunnerBootstrapFn",
    "WorkflowResult",
]
