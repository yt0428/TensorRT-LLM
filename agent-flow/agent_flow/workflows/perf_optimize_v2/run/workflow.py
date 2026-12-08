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

import os
import platform
import socket
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import yaml

from ..agents.decisions import DecisionValidationError
from ..agents.primers import PRIMED_ROLES, PrimerManager, PrimerRecord
from ..agents.prompts import (
    build_analyst_context_bundle,
    build_challenger_prompt,
    build_optimizer_prompt,
    build_planner_prompt,
    build_system_prompts,
    format_frontier_summary,
    format_graph_summary,
    format_ledger_summary,
)
from ..agents.roles import RoleAgentConfig, resolve_role_agents
from ..agents.turns import (
    TASKS_DIRNAME,
    TURNS_DIRNAME,
    AgentGate,
    BackendFactory,
    InProcessTurnExecutor,
    Priority,
    TurnRequest,
    allocate_decision_path,
    find_adoptable_decision,
    mark_decision_consumed,
    read_and_validate_decision,
    register_turn_in_index,
)
from ..execution.runner_bootstrap import (
    RunnerManifest,
    RunnerValidationError,
    bootstrap_runner_manifest,
    check_adapter_unchanged,
)
from ..gates.ledger_roi import AttributionLedger, reconcile_provisional_batch
from ..gates.receipt import (
    BenchReceipt,
    MilestoneReceipt,
    read_receipt_json,
    read_receipt_yaml,
    verify_receipt_digest,
)
from ..spec.task_schema import (
    TaskSpec,
    build_run_manifest,
    load_and_validate_task_yaml,
    verify_run_manifest,
)
from .blackboard import (
    BlackboardStore,
    OperatingPoint,
    read_json,
    utc_now,
    write_json_atomic,
    write_text_atomic,
)
from .graph import GRAPH_FILENAME, MAX_ATTEMPTS, PerfGraph, PerfTask
from .integration import IntegrationOutcome, PerfIntegration, make_default_pre_integrate_gate
from .orchestrator import (
    DEFAULT_EVENT_WINDOW_S,
    DEFAULT_MAX_PARALLEL_TASKS,
    DEFAULT_POLL_S,
    DEFAULT_REVISION_CAP,
    PLANNER_RETRY_S,
    CallbackPerfServices,
    FinalCheckResult,
    JobPollResult,
    PerfGraphOrchestrator,
    PlannerAnswer,
    PlannerTurn,
    WorkerOutcome,
)

HOST_FACTS_FILENAME = "host_facts.md"
MANIFEST_FILENAME = "run_manifest.json"
RUNNER_MANIFEST_FILENAME = "runner_manifest.json"
REPORT_FILENAME = "optimization_report.md"
RUNNER_DIRNAME = "runner"
RECEIPTS_DIRNAME = "receipts"
MILESTONES_DIRNAME = "milestones"
DISPATCH_DIRNAME = "dispatch"
HEARTBEAT_FILENAME = "orchestrator.heartbeat"
EXIT_FILENAME = "orchestrator.exit"
_RECEIPT_SUFFIX = ".receipt.yaml"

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
        milestone_reconcile_fn: PythonTaskHook | None = None,
        profile_capture_fn: PythonTaskHook | None = None,
        final_check_fn: FinalCheckFn | None = None,
        enable_primers: bool = False,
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
        self.role_agents: dict[str, RoleAgentConfig] = (
            dict(role_agents) if role_agents is not None else resolve_role_agents(task_spec.raw)
        )
        self._backend = backend
        self._backend_factory = backend_factory
        self._runner_bootstrap = runner_bootstrap
        self.spool_executor = spool_executor
        self._poll_job_fn = poll_job_fn
        self._milestone_reconcile_fn = milestone_reconcile_fn
        self._profile_capture_fn = profile_capture_fn
        self._final_check_fn = final_check_fn
        self.enable_primers = enable_primers
        self.max_parallel = max(1, int(max_parallel))
        self.revision_cap = max(1, int(revision_cap))
        self.max_attempts = max(1, int(max_attempts))
        self.event_window_s = max(0.0, float(event_window_s))
        self.poll_s = max(0.001, float(poll_s))
        self.planner_retry_s = max(0.0, float(planner_retry_s))
        self.turn_timeout_s = turn_timeout_s
        self.log = log or (lambda msg: None)

        self.blackboard = BlackboardStore(self.workspace)
        self.gate = AgentGate(capacity=max(2, self.max_parallel))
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
        self._planner_seq: int = 0
        self._primer_futures: dict[str, Future[PrimerRecord | None]] = {}
        self._primer_pool: ThreadPoolExecutor | None = None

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

    def preflight(self) -> PreflightResult:
        """Validate spec, freeze runner ``adapter_sha1``, write ``run_manifest.json`` & ``host_facts.md``."""
        self.workspace.mkdir(parents=True, exist_ok=True)
        for dirname in (RECEIPTS_DIRNAME, MILESTONES_DIRNAME, DISPATCH_DIRNAME, TASKS_DIRNAME):
            (self.workspace / dirname).mkdir(parents=True, exist_ok=True)

        repo_path = Path(self.task_spec.identity.trtllm_repo_path)
        base_commit = _git_stdout(repo_path, "rev-parse", "HEAD")

        runner_manifest = self._prepare_runner()
        manifest = build_run_manifest(
            self.task_spec,
            adapter_sha1=runner_manifest.adapter_sha1,
            base_commit=base_commit,
        )
        manifest_path = self.workspace / MANIFEST_FILENAME
        if manifest_path.is_file():
            existing = read_json(manifest_path)
            if existing is not None:
                mismatches = verify_run_manifest(existing, manifest)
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
        )

        self.integrator = PerfIntegration(
            repo_path,
            self.workspace,
            code_policy=self.task_spec.search_space.code_policy,
            require_dco=self.task_spec.gates.hygiene.require_dco,
            pre_integrate_gate=make_default_pre_integrate_gate(
                expected_scenario_sha1=self.task_spec.scenario.scenario_sha1,
                expected_adapter_sha1=runner_manifest.adapter_sha1,
                receipt_locator=self._locate_bench_receipt,
                code_policy=self.task_spec.search_space.code_policy,
                max_test_per_op=self.task_spec.gates.hygiene.max_test_per_op,
            ),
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
        """Locate the candidate's machine-readable ``BenchReceipt`` on disk."""
        candidates: list[Path] = []
        task_rec = self._read_task_receipt(task_id)
        if task_rec and isinstance(task_rec.get("bench_receipt_path"), str):
            raw = Path(task_rec["bench_receipt_path"])
            if raw.is_absolute():
                candidates.append(raw)
            else:
                candidates.append(self.workspace / raw)
                candidates.append(tree / raw)

        for ext in (".json", ".yaml", ".yml"):
            candidates.append(self.workspace / RECEIPTS_DIRNAME / f"{task_id}{ext}")
            candidates.append(self.workspace / TASKS_DIRNAME / task_id / f"bench_receipt{ext}")
            candidates.append(tree / f"bench_receipt{ext}")

        for cand in candidates:
            if cand.is_file():
                return cand
        return None

    def _locate_milestone_receipt(self, task_id: str) -> Path | None:
        for ext in (".json", ".yaml", ".yml"):
            for cand in (
                self.workspace / MILESTONES_DIRNAME / f"{task_id}{ext}",
                self.workspace / TASKS_DIRNAME / task_id / f"milestone_receipt{ext}",
            ):
                if cand.is_file():
                    return cand
        return None

    def _has_downstream_verify_task(self, task_id: str) -> bool:
        if self.orchestrator is None:
            return False
        for other in self.orchestrator.graph.tasks:
            if other.kind != "verify_and_land":
                continue
            if other.status in ("done", "abandoned"):
                continue
            if other.ref == task_id or task_id in other.depends_on:
                return True
        return False

    def _record_integrated_in_ledger_and_frontier(
        self,
        target_task_id: str,
        outcome: IntegrationOutcome,
        *,
        task_title: str = "",
        bench_receipt: BenchReceipt | None = None,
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
            )
            ledger.save_yaml(self.blackboard.ledger_path)

        if bench_receipt is not None and isinstance(bench_receipt.metrics, Mapping):
            metrics = bench_receipt.metrics
            x_val = metrics.get("x_value")
            y_val = metrics.get("y_value")
            if isinstance(x_val, (int, float)) and isinstance(y_val, (int, float)):
                frontier = self.blackboard.load_frontier()
                frontier.commit_sha = outcome.head
                frontier.upsert_point(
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
                        receipt_path=str(
                            self._locate_bench_receipt(
                                target_task_id, self.integrator.tree(target_task_id)
                            )
                            or ""
                        )
                        if self.integrator is not None
                        else "",
                        metrics=dict(metrics),
                    )
                )
                frontier.recompute_pareto_front()
                self.blackboard.save_frontier(frontier, bump_version=True)

    def _integrate_candidate(
        self,
        target_task_id: str,
        *,
        task_title: str = "",
    ) -> IntegrationOutcome:
        assert self.integrator is not None
        tree = self.integrator.tree(target_task_id)
        receipt_path = self._locate_bench_receipt(target_task_id, tree)
        bench_receipt: BenchReceipt | None = None
        if receipt_path is not None and receipt_path.is_file():
            try:
                loaded = _read_any_receipt(receipt_path)
                if isinstance(loaded, BenchReceipt):
                    bench_receipt = loaded
            except Exception:
                bench_receipt = None

        outcome = self.integrator.integrate(target_task_id)
        if outcome.merged and outcome.commits > 0:
            self._record_integrated_in_ledger_and_frontier(
                target_task_id,
                outcome,
                task_title=task_title,
                bench_receipt=bench_receipt,
            )
        return outcome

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

        raw_prompt = build_planner_prompt(
            turn,
            workspace=self.workspace,
            decision_path=decision_path,
            proposed_graph_path=proposed_graph_path,
            ledger=self.blackboard.load_ledger(),
            falsified=self.blackboard.load_falsified(),
            host_facts_path=self.workspace / HOST_FACTS_FILENAME,
            blackboard_index_path=self.blackboard.index_path,
            max_attempts=self.max_attempts,
        )
        prepared = self.primers.prepare_prompt(
            "planner",
            raw_prompt,
            agent=agent,
            system_prompt=system_prompt,
            current_commit=self._current_head(),
        )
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

    def _run_optimizer_task(
        self,
        task: PerfTask,
        resume_context: Mapping[str, Any] | None,
    ) -> WorkerOutcome:
        assert self.integrator is not None
        worktree = self.integrator.open(task.id)
        branch = self.integrator.branch(task.id)

        adopted = (
            find_adoptable_decision(self.workspace, task.id, "optimizer", attempt=task.attempts)
            if resume_context is None
            else None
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
                resume_context=resume_context,
            )
            explicit_fork = (
                str(resume_context.get("fork_from") or "").strip()
                if isinstance(resume_context, Mapping)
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
            int_outcome = self._integrate_candidate(task.id, task_title=task.goal[:120])
            if not int_outcome.merged:
                fail_dec = "GATE_REJECTED" if int_outcome.gate_rejected else "INTEGRATION_FAILED"
                return WorkerOutcome(
                    decision=fail_dec,
                    summary=int_outcome.detail,
                    note=int_outcome.detail,
                    payload=dict(payload),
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

    def _run_analyst_task(
        self,
        task: PerfTask,
        resume_context: Mapping[str, Any] | None,
    ) -> WorkerOutcome:
        adopted = (
            find_adoptable_decision(self.workspace, task.id, "analyst", attempt=task.attempts)
            if resume_context is None
            else None
        )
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

            bundle = build_analyst_context_bundle(
                task=task,
                source_task_id=source_id,
                worktree_path=source_tree if (source_tree and source_tree.is_dir()) else None,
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
            and self.spool_executor is not None
            and callable(getattr(self.spool_executor, "run_sweep_plan", None))
            and payload.get("sweep_plan")
        ):
            self.spool_executor.run_sweep_plan(task, payload["sweep_plan"])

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
    def _run_verify_and_land(self, task: PerfTask) -> WorkerOutcome:
        target_id = task.ref.strip() or (task.depends_on[0] if task.depends_on else task.id)
        outcome = self._integrate_candidate(target_id, task_title=task.goal[:120])
        if not outcome.merged:
            fail_dec = "GATE_REJECTED" if outcome.gate_rejected else "INTEGRATION_FAILED"
            return WorkerOutcome(
                decision=fail_dec,
                summary=outcome.detail,
                note=outcome.detail,
            )
        self._write_task_receipt(
            task,
            decision="DONE",
            summary=outcome.detail,
            payload={"commit_sha": outcome.head},
        )
        return WorkerOutcome(
            decision="DONE",
            summary=outcome.detail,
            payload={"commit_sha": outcome.head, "commits": outcome.commits},
            landed=True,
        )

    def _run_milestone_reconcile(self, task: PerfTask) -> WorkerOutcome:
        if self._milestone_reconcile_fn is not None:
            return WorkerOutcome.from_raw(self._milestone_reconcile_fn(task, self))

        if self.spool_executor is not None and callable(
            getattr(self.spool_executor, "run_milestone_reconcile", None)
        ):
            raw = self.spool_executor.run_milestone_reconcile(task, self)
            return WorkerOutcome.from_raw(raw)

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
        if not verify_receipt_digest(loaded):
            return WorkerOutcome(
                decision="BLOCKED",
                blocked_reason="prerequisite",
                summary=f"MilestoneReceipt digest mismatch at {ms_path}",
            )
        assert self.preflight_result is not None
        if loaded.scenario_sha1 != self.task_spec.scenario.scenario_sha1:
            return WorkerOutcome(
                decision="BLOCKED",
                blocked_reason="prerequisite",
                summary=(
                    f"MilestoneReceipt scenario_sha1 mismatch: {loaded.scenario_sha1!r} "
                    f"!= {self.task_spec.scenario.scenario_sha1!r}"
                ),
            )
        if loaded.adapter_sha1 != self.preflight_result.runner_manifest.adapter_sha1:
            return WorkerOutcome(
                decision="BLOCKED",
                blocked_reason="prerequisite",
                summary=(
                    f"MilestoneReceipt adapter_sha1 mismatch: {loaded.adapter_sha1!r} "
                    f"!= {self.preflight_result.runner_manifest.adapter_sha1!r}"
                ),
            )

        ledger = AttributionLedger.load_or_empty(self.blackboard.ledger_path)
        rec = reconcile_provisional_batch(ledger, loaded, passed=loaded.all_checks_passed)
        ledger.save_yaml(self.blackboard.ledger_path)

        if rec.passed:
            promoted_set = set(rec.promoted_commits)
            frontier = self.blackboard.load_frontier()
            changed_frontier = False
            for pt in frontier.points:
                if pt.status == "provisional" and (
                    not promoted_set or pt.commit_sha in promoted_set
                ):
                    pt.status = "verified"
                    changed_frontier = True
            if changed_frontier:
                frontier.recompute_pareto_front()
                self.blackboard.save_frontier(frontier, bump_version=True)
            self._write_task_receipt(
                task,
                decision="DONE",
                summary=rec.reason,
                payload={"artifacts": [str(ms_path)]},
            )
            return WorkerOutcome(decision="DONE", summary=rec.reason)

        return WorkerOutcome(
            decision="BLOCKED",
            blocked_reason="reconcile_failed",
            summary=rec.reason,
            payload={
                "bisect": rec.bisect_session.to_dict() if rec.bisect_session else None,
            },
        )

    def _run_profile_capture(self, task: PerfTask) -> WorkerOutcome:
        if self._profile_capture_fn is not None:
            return WorkerOutcome.from_raw(self._profile_capture_fn(task, self))
        if self.spool_executor is not None and callable(
            getattr(self.spool_executor, "run_profile_capture", None)
        ):
            raw = self.spool_executor.run_profile_capture(task, self)
            return WorkerOutcome.from_raw(raw)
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
            return self._run_verify_and_land(task)
        if task.kind == "milestone_reconcile":
            return self._run_milestone_reconcile(task)
        if task.kind == "profile_capture":
            return self._run_profile_capture(task)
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

    def _poll_job(
        self, task: PerfTask, job_id: str, spool: str
    ) -> JobPollResult | tuple[bool, int | None] | bool | None:
        if self._poll_job_fn is not None:
            return self._poll_job_fn(task, job_id, spool)
        if self.spool_executor is not None and callable(
            getattr(self.spool_executor, "poll_job", None)
        ):
            return self.spool_executor.poll_job(task, job_id, spool)
        if spool and job_id:
            from ..execution.spool_adapter import poll_spool_job

            return poll_spool_job(spool, job_id)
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
                    "Claimed Gain | Marginal Gain | Milestone | ROI |",
                    "|---|---|---|---|---|---:|---|---:|---:|---|---|",
                ]
            )
            for item in ledger.items:
                claimed = (
                    f"{item.claimed_gain_pct:+.2f}%" if item.claimed_gain_pct is not None else "-"
                )
                marginal = (
                    f"{item.measured_marginal_gain_pct:+.2f}%"
                    if item.measured_marginal_gain_pct is not None
                    else "-"
                )
                lines.append(
                    f"| `{item.item_id}` | `{item.commit_sha[:10]}` | `{item.tier}` | "
                    f"`{item.land_status}` | `{item.e2e_reconcile_owed}` | "
                    f"+{item.loc_added}/-{item.loc_deleted} ({item.loc_delta:+d}) | "
                    f"`{item.touches_shared_core}` | {claimed} | {marginal} | "
                    f"`{item.reconciled_by_milestone or '-'}` | `{item.roi_status}` |"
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

    # ------------------------------------------------------------------- run
    def run(self) -> WorkflowResult:
        """Execute ``preflight -> execution -> deliver`` and return :class:`WorkflowResult`."""
        preflight = self.preflight_result or self.preflight()
        if self.enable_primers:
            self.start_primers()

        default_spool: str | None = None
        if self.task_spec.environment is not None:
            if self.task_spec.environment.spool:
                default_spool = self.task_spec.environment.spool
            elif self.task_spec.environment.sessions:
                default_spool = self.task_spec.environment.sessions[0].spool

        services = CallbackPerfServices(
            plan_fn=self._plan,
            run_task_fn=self._run_task,
            free_gpus_fn=self._free_gpus,
            poll_job_fn=self._poll_job,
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
            denied_paths=self.task_spec.search_space.code_policy.denied_paths,
            default_spool=default_spool,
            planner_retry_s=self.planner_retry_s,
        )

        verdict = "interrupted"
        try:
            verdict = self.orchestrator.run()
        finally:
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
    "PythonTaskHook",
    "RECEIPTS_DIRNAME",
    "REPORT_FILENAME",
    "RUNNER_DIRNAME",
    "RUNNER_MANIFEST_FILENAME",
    "RunnerBootstrapFn",
    "WorkflowResult",
]
