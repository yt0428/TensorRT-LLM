# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI entrypoint and subcommand dispatcher for ``perf_optimize_v2``.

Provides fail-fast pre-flight validation (closed-key site + task schema merge,
explicit role routing, ``flock(.orchestrator.lock)`` workspace claim,
``git commit -s`` identity trial, and ``--dry-run``) plus unified subcommands:

- ``perf-opt-v2 --task task.yaml [--site site.yaml] --workspace ws [--dry-run]``
- ``perf-opt-v2 gate     ...``
- ``perf-opt-v2 spool    ...``
- ``perf-opt-v2 monitor  status|wait --workspace ws``
- ``perf-opt-v2 feedback --workspace ws [--now] "<message>"``
- ``perf-opt-v2 metrics  --workspace ws``
- ``perf-opt-v2 gc       --workspace ws [--repo path] [--dry-run] [--json]``
- ``perf-opt-v2 archive  --workspace ws --dest dir [--repo path] [--no-gc] [--no-bundle] [--dry-run] [--json]``
"""

from __future__ import annotations

import argparse
import fcntl
import importlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, Any, Callable, Mapping, Sequence

from .agents.roles import EXECUTOR_ROLE, ROLES, AgentConfigError, resolve_role_agents
from .run.archive import archive_campaign_workspace, gc_terminal_worktrees
from .run.blackboard import BlackboardStore, read_json
from .run.graph import GRAPH_FILENAME, MAX_ATTEMPTS, PerfGraph
from .run.orchestrator import (
    APPROVALS_DIRNAME,
    DEFAULT_EVENT_WINDOW_S,
    DEFAULT_MAX_PARALLEL_TASKS,
    DEFAULT_REVISION_CAP,
    EVENTS_FILENAME,
    INBOX_MAX_CHARS,
    MILESTONES_FILENAME,
    is_paused,
    is_stop_requested,
    list_pending_approvals,
    post_feedback,
    record_approval_decision,
    request_pause,
    request_resume,
    request_stop,
)
from .spec.site_schema import SiteSchemaError, load_and_validate_site_yaml
from .spec.task_schema import (
    AutonomyMode,
    TaskSchemaError,
    TaskSpec,
    build_run_manifest,
    load_and_validate_task_yaml,
)

LOCK_FILENAME = ".orchestrator.lock"
DISPATCH_DIRNAME = "dispatch"
HEARTBEAT_FILENAME = "orchestrator.heartbeat"
EXIT_FILENAME = "orchestrator.exit"
ORCHESTRATOR_STALE_S = 120.0

ENV_GIT_NAME = "PERF_OPT_GIT_NAME"
ENV_GIT_EMAIL = "PERF_OPT_GIT_EMAIL"
ENV_LEASE_JOB_ID = "PERFOPT_LEASE_JOB_ID"
FALLBACK_ENV_GIT_NAME = "MV2FLOW_GIT_NAME"
FALLBACK_ENV_GIT_EMAIL = "MV2FLOW_GIT_EMAIL"

_SIGNED_OFF_RE = re.compile(r"(?im)^Signed-off-by:\s+(.+?)\s+<([^>]+)>\s*$")
_CO_AUTHOR_RE = re.compile(r"(?im)^Co-authored-by:\s+")

#: Open file handles whose ``flock`` this process holds; kept alive until exit.
_HELD_LOCKS: list[IO[str]] = []


class CommitPolicyError(ValueError):
    """Raised when git commit identity or ``git commit -s`` pre-flight fails."""


class WorkspaceLockedError(RuntimeError):
    """Raised when another orchestrator process already holds ``.orchestrator.lock``."""


@dataclass(frozen=True)
class CommitIdentity:
    """Author/committer identity used for every ``git commit -s`` in the run."""

    name: str
    email: str

    def render(self) -> str:
        return f"{self.name} <{self.email}>"

    def env(self) -> dict[str, str]:
        return {
            "GIT_AUTHOR_NAME": self.name,
            "GIT_AUTHOR_EMAIL": self.email,
            "GIT_COMMITTER_NAME": self.name,
            "GIT_COMMITTER_EMAIL": self.email,
        }


def _git_config_value(repo: Path, key: str) -> str:
    cmd = ["git", "config", "--get", key]
    if repo.is_dir():
        cmd = ["git", "-C", str(repo), "config", "--get", key]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return done.stdout.strip() if done.returncode == 0 else ""


def resolve_commit_identity(repo: str | Path) -> CommitIdentity:
    """Resolve explicit git commit identity from env overrides or repository config."""
    for name_var, email_var in (
        (ENV_GIT_NAME, ENV_GIT_EMAIL),
        (FALLBACK_ENV_GIT_NAME, FALLBACK_ENV_GIT_EMAIL),
    ):
        env_name = os.environ.get(name_var, "").strip()
        env_email = os.environ.get(email_var, "").strip()
        if env_name and env_email:
            return CommitIdentity(name=env_name, email=env_email)

    repo_path = Path(repo)
    name = _git_config_value(repo_path, "user.name")
    email = _git_config_value(repo_path, "user.email")
    if not name or not email:
        raise CommitPolicyError(
            "git commit identity is incomplete: configure `git config user.name` and "
            f"`git config user.email` (or export {ENV_GIT_NAME} and {ENV_GIT_EMAIL})"
        )
    return CommitIdentity(name=name, email=email)


def trial_commit(
    identity: CommitIdentity,
    *,
    allow_co_authors: bool = False,
) -> list[str]:
    """Run one throwaway ``git commit -s`` in a temporary directory and verify DCO compliance."""
    problems: list[str] = []
    env = {**os.environ, **identity.env()}
    with tempfile.TemporaryDirectory(prefix="perf-opt-v2-trial-") as tmp:
        root = Path(tmp)
        init = subprocess.run(
            ["git", "-C", str(root), "init", "-q"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if init.returncode != 0:
            return [f"trial `git init` failed: {init.stderr.strip()}"]
        (root / "probe.txt").write_text("probe\n", encoding="utf-8")
        subprocess.run(
            ["git", "-C", str(root), "add", "probe.txt"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        commit = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-s",
                "-m",
                "trial commit",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if commit.returncode != 0:
            return [f"trial `git commit -s` failed: {commit.stderr.strip()}"]
        body = subprocess.run(
            ["git", "-C", str(root), "show", "-s", "--format=%B", "HEAD"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        ).stdout
        match = _SIGNED_OFF_RE.search(body)
        if match is None:
            problems.append("trial commit is missing a `Signed-off-by:` trailer")
        elif match.group(2).strip().lower() != identity.email.strip().lower():
            problems.append(
                f"trial commit sign-off email {match.group(2)!r} does not match {identity.email!r}"
            )
        if not allow_co_authors and _CO_AUTHOR_RE.search(body):
            problems.append("trial commit unexpectedly injected a `Co-authored-by:` trailer")
    return problems


def _commit_identity(task: TaskSpec) -> CommitIdentity:
    """Resolve and verify git commit identity before starting any work."""
    identity = resolve_commit_identity(task.identity.trtllm_repo_path)
    problems = trial_commit(
        identity,
        allow_co_authors=task.search_space.code_policy.allow_co_authors,
    )
    if problems:
        raise CommitPolicyError(
            f"trial `git commit -s` failed under {identity.render()}:\n  - "
            + "\n  - ".join(problems)
        )
    return identity


def claim_workspace(workspace: str | Path) -> IO[str]:
    """Acquire an exclusive non-blocking ``flock`` on ``<workspace>/.orchestrator.lock``.

    Raises :class:`WorkspaceLockedError` if another process already holds the lock.
    """
    ws = Path(workspace)
    ws.mkdir(parents=True, exist_ok=True)
    lock_path = ws / LOCK_FILENAME
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise WorkspaceLockedError(
            f"another perf-opt-v2 process already holds {lock_path}; "
            "stop the other process or pass a different --workspace"
        ) from exc
    handle.seek(0)
    handle.truncate()
    handle.write(f"{os.getpid()}\n")
    handle.flush()
    _HELD_LOCKS.append(handle)
    return handle


def _claim_workspace(workspace: Path) -> IO[str]:
    try:
        return claim_workspace(workspace)
    except WorkspaceLockedError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(3)


def _lazy_main(
    module: str,
    *,
    attr: str = "main",
    package: str | None = None,
) -> Callable[[list[str]], int]:
    """Import ``module`` only when its subcommand is invoked."""

    def _run(argv: list[str]) -> int:
        try:
            mod = importlib.import_module(module, package or __package__)
        except ModuleNotFoundError as exc:
            print(f"error: subcommand module '{module}' is not available: {exc}", file=sys.stderr)
            return 2
        entry = getattr(mod, attr, None)
        if not callable(entry):
            print(
                f"error: module '{module}' exposes no callable {attr}(argv)",
                file=sys.stderr,
            )
            return 2
        result = entry(argv)
        return int(result) if isinstance(result, int) else 0

    return _run


def _subcmd_gate(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="perf-opt-v2 gate",
        description="Run deterministic performance gates (hygiene, receipt, l1-bench, l2-accuracy).",
    )
    parser.add_argument(
        "gate_name",
        choices=("hygiene", "receipt", "l1-bench", "l2-accuracy"),
        help="Deterministic gate to execute.",
    )
    parser.add_argument("rest", nargs=argparse.REMAINDER, help="Gate-specific arguments.")
    args = parser.parse_args(argv)

    if args.gate_name == "hygiene":
        from .gates.hygiene import run_static_hygiene_gate

        hp = argparse.ArgumentParser(prog="perf-opt-v2 gate hygiene")
        hp.add_argument("--repo", type=Path, required=True, help="Git repository/worktree path.")
        hp.add_argument("--base-ref", default="HEAD~1", help="Base ref for diff inspection.")
        hp.add_argument("--head-ref", default="HEAD", help="Head ref for diff inspection.")
        hp.add_argument("--overlay", type=Path, default=None, help="Optional overlay YAML path.")
        hp.add_argument("--json", action="store_true", help="Emit JSON report.")
        hargs = hp.parse_args(args.rest)
        report = run_static_hygiene_gate(
            hargs.repo,
            base_ref=hargs.base_ref,
            head_ref=hargs.head_ref,
            overlay_path=hargs.overlay,
        )
        payload = report.to_dict()
        print(json.dumps(payload, indent=2, sort_keys=True) if hargs.json else payload)
        return 0 if report.passed and not report.requires_human_approval else 1

    if args.gate_name == "receipt":
        from .gates.receipt import (
            BenchReceipt,
            read_receipt_json,
            read_receipt_yaml,
            verify_receipt_for_integration,
        )

        rp = argparse.ArgumentParser(prog="perf-opt-v2 gate receipt")
        rp.add_argument("--receipt", type=Path, required=True, help="Path to BenchReceipt file.")
        rp.add_argument("--commit-sha", required=True)
        rp.add_argument("--scenario-sha1", required=True)
        rp.add_argument("--adapter-sha1", required=True)
        rp.add_argument("--require-tier2", action="store_true")
        rargs = rp.parse_args(args.rest)
        loaded = (
            read_receipt_yaml(rargs.receipt)
            if rargs.receipt.suffix.lower() in {".yaml", ".yml"}
            else read_receipt_json(rargs.receipt)
        )
        if not isinstance(loaded, BenchReceipt):
            print(f"error: expected BenchReceipt, got {type(loaded).__name__}", file=sys.stderr)
            return 2
        ver = verify_receipt_for_integration(
            loaded,
            expected_commit_sha=rargs.commit_sha,
            expected_scenario_sha1=rargs.scenario_sha1,
            expected_adapter_sha1=rargs.adapter_sha1,
            require_tier2=rargs.require_tier2,
        )
        print(
            json.dumps(
                {
                    "accepted": ver.accepted,
                    "land_status": ver.land_status,
                    "e2e_reconcile_owed": ver.e2e_reconcile_owed,
                    "tier": ver.tier,
                    "reasons": list(ver.reasons),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0 if ver.accepted else 1

    if args.gate_name == "l1-bench":
        from .execution.harness_adapters import HarnessParseError, parse_harness_result
        from .gates.stats import (
            BenchSample,
            NoisePolicy,
            judge_paired_ab_3se,
            judge_single_arm_vs_cache,
        )

        bp = argparse.ArgumentParser(prog="perf-opt-v2 gate l1-bench")
        bp.add_argument(
            "--candidate",
            type=Path,
            nargs="+",
            required=True,
            help="Candidate benchmark JSON path(s).",
        )
        bp.add_argument(
            "--baseline",
            "--control",
            dest="control",
            type=Path,
            nargs="+",
            default=None,
            help="Cached baseline or paired A/B control benchmark JSON path(s).",
        )
        bp.add_argument(
            "--harness",
            choices=("trtllm_bench", "aiperf_agentx", "ibc_trtllm", "custom_cmd"),
            default="trtllm_bench",
            help="Benchmark harness format (default: trtllm_bench).",
        )
        bp.add_argument(
            "--mode",
            choices=("auto", "single-arm", "paired-ab"),
            default="auto",
            help="Statistical comparison mode (default: auto).",
        )
        bp.add_argument("--point-id", default="default")
        bp.add_argument("--regime", default="default")
        bp.add_argument("--num-gpus", type=int, default=None)
        bp.add_argument("--min-rel-pct", type=float, default=1.0)
        bp.add_argument("--gray-zone-pct", type=float, default=2.5)
        bp.add_argument("--se-multiplier", type=float, default=3.0)
        bp.add_argument("--metric-field", choices=("y_value", "x_value"), default="y_value")
        bp.add_argument("--lower-is-better", action="store_true")
        bargs = bp.parse_args(args.rest)

        def _load_samples(paths: list[Path]) -> list[BenchSample]:
            loaded_samples: list[BenchSample] = []
            for p in paths:
                parsed = parse_harness_result(
                    bargs.harness,
                    p,
                    num_gpus=bargs.num_gpus,
                )
                loaded_samples.append(parsed.to_bench_sample(bargs.point_id, bargs.regime))
            return loaded_samples

        try:
            cand_samples = _load_samples(list(bargs.candidate))
            ctrl_samples = _load_samples(list(bargs.control)) if bargs.control else []
        except (HarnessParseError, OSError, ValueError) as exc:
            print(f"error: failed to load l1-bench inputs: {exc}", file=sys.stderr)
            return 2

        policy = NoisePolicy(
            min_rel_pct=bargs.min_rel_pct,
            gray_zone_pct=bargs.gray_zone_pct,
            se_multiplier=bargs.se_multiplier,
            higher_is_better=not bargs.lower_is_better,
            metric_field=bargs.metric_field,
        )
        use_paired = bargs.mode == "paired-ab" or (
            bargs.mode == "auto" and (len(cand_samples) > 1 or len(ctrl_samples) > 1)
        )
        if use_paired:
            if not ctrl_samples:
                print(
                    "error: paired-ab mode requires at least one --control/--baseline JSON file",
                    file=sys.stderr,
                )
                return 2
            verdict = judge_paired_ab_3se(ctrl_samples, cand_samples, policy=policy)
        else:
            verdict = judge_single_arm_vs_cache(
                cand_samples[0],
                ctrl_samples[0] if ctrl_samples else None,
                policy=policy,
            )

        print(json.dumps(verdict.to_dict(), indent=2, sort_keys=True))
        return 0 if verdict.verdict in {"WIN_FAST", "WIN"} else 1

    if args.gate_name == "l2-accuracy":
        from .gates.logits_check import evaluate_logits_check, load_logits_samples
        from .gates.receipt import MilestoneReceipt, read_receipt_json, read_receipt_yaml
        from .run.workflow import (
            RECEIPT_HMAC_KEY_FILENAME,
            _load_or_create_receipt_key,
            _verify_receipt_digest_compat,
        )

        ap = argparse.ArgumentParser(prog="perf-opt-v2 gate l2-accuracy")
        ap.add_argument(
            "--receipt",
            type=Path,
            default=None,
            help="MilestoneReceipt JSON/YAML file to verify.",
        )
        ap.add_argument("--commit-sha", default=None)
        ap.add_argument("--scenario-sha1", default=None)
        ap.add_argument("--adapter-sha1", default=None)
        ap.add_argument(
            "--workspace",
            type=Path,
            default=None,
            help="Workspace holding .receipt_hmac.key for HMAC digest verification.",
        )
        ap.add_argument("--control-logits", type=Path, default=None)
        ap.add_argument("--candidate-logits", type=Path, default=None)
        ap.add_argument("--max-mean-kl", type=float, default=0.05)
        ap.add_argument("--max-p99-kl", type=float, default=0.20)
        ap.add_argument("--min-top1-match-rate", type=float, default=0.95)
        ap.add_argument("--scores-json", type=Path, default=None)
        ap.add_argument("--min-score", type=float, default=None)
        aargs = ap.parse_args(args.rest)

        has_logits = aargs.control_logits is not None or aargs.candidate_logits is not None
        if aargs.receipt is None and not has_logits and aargs.scores_json is None:
            print(
                "error: l2-accuracy requires --receipt, (--control-logits & --candidate-logits), "
                "or (--scores-json & --min-score)",
                file=sys.stderr,
            )
            return 2

        if has_logits and (aargs.control_logits is None or aargs.candidate_logits is None):
            print(
                "error: both --control-logits and --candidate-logits must be provided together",
                file=sys.stderr,
            )
            return 2

        if aargs.scores_json is not None and aargs.min_score is None:
            print("error: --scores-json requires --min-score", file=sys.stderr)
            return 2

        all_passed = True
        report_payload: dict[str, Any] = {}

        if aargs.receipt is not None:
            try:
                loaded_ms = (
                    read_receipt_yaml(aargs.receipt)
                    if aargs.receipt.suffix.lower() in {".yaml", ".yml"}
                    else read_receipt_json(aargs.receipt)
                )
            except (OSError, ValueError) as exc:
                print(
                    f"error: failed to read MilestoneReceipt '{aargs.receipt}': {exc}",
                    file=sys.stderr,
                )
                return 2
            if not isinstance(loaded_ms, MilestoneReceipt):
                print(
                    f"error: expected MilestoneReceipt, got {type(loaded_ms).__name__}",
                    file=sys.stderr,
                )
                return 2
            hmac_key: bytes | None = None
            if (
                aargs.workspace is not None
                and (aargs.workspace / RECEIPT_HMAC_KEY_FILENAME).is_file()
            ):
                hmac_key = _load_or_create_receipt_key(aargs.workspace)
            reasons: list[str] = []
            if not _verify_receipt_digest_compat(loaded_ms, hmac_key=hmac_key):
                reasons.append("MilestoneReceipt digest/HMAC verification failed")
            if aargs.commit_sha and loaded_ms.commit_sha != aargs.commit_sha:
                reasons.append(
                    f"commit_sha mismatch: {loaded_ms.commit_sha!r} != {aargs.commit_sha!r}"
                )
            if aargs.scenario_sha1 and loaded_ms.scenario_sha1 != aargs.scenario_sha1:
                reasons.append(
                    f"scenario_sha1 mismatch: {loaded_ms.scenario_sha1!r} != {aargs.scenario_sha1!r}"
                )
            if aargs.adapter_sha1 and loaded_ms.adapter_sha1 != aargs.adapter_sha1:
                reasons.append(
                    f"adapter_sha1 mismatch: {loaded_ms.adapter_sha1!r} != {aargs.adapter_sha1!r}"
                )
            if not loaded_ms.accuracy_passed:
                reasons.append("MilestoneReceipt accuracy_passed is False")
            if not loaded_ms.all_checks_passed:
                reasons.append("MilestoneReceipt all_checks_passed is False")
            ms_ok = not reasons
            all_passed = all_passed and ms_ok
            report_payload["milestone_receipt"] = {
                "passed": ms_ok,
                "milestone_id": loaded_ms.milestone_id,
                "accuracy_scores": loaded_ms.accuracy_scores,
                "reasons": reasons,
            }

        if has_logits:
            assert aargs.control_logits is not None and aargs.candidate_logits is not None
            try:
                ctrl_l = load_logits_samples(aargs.control_logits)
                cand_l = load_logits_samples(aargs.candidate_logits)
            except (OSError, ValueError) as exc:
                print(f"error: failed to load logits samples: {exc}", file=sys.stderr)
                return 2
            lres = evaluate_logits_check(
                ctrl_l,
                cand_l,
                max_mean_kl=aargs.max_mean_kl,
                max_p99_kl=aargs.max_p99_kl,
                min_top1_match_rate=aargs.min_top1_match_rate,
            )
            all_passed = all_passed and lres.passed
            report_payload["logits_check"] = lres.to_dict()

        if aargs.scores_json is not None:
            assert aargs.min_score is not None
            try:
                raw_scores = json.loads(aargs.scores_json.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                print(
                    f"error: failed to read scores JSON '{aargs.scores_json}': {exc}",
                    file=sys.stderr,
                )
                return 2
            if not isinstance(raw_scores, dict) or not raw_scores:
                print("error: --scores-json must be a non-empty JSON object", file=sys.stderr)
                return 2
            failed_benches: list[str] = []
            for name, val in sorted(raw_scores.items()):
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    failed_benches.append(f"{name}=non-numeric({val!r})")
                elif float(val) < aargs.min_score:
                    failed_benches.append(f"{name}={float(val):.4f} < {aargs.min_score:.4f}")
            scores_ok = not failed_benches
            all_passed = all_passed and scores_ok
            report_payload["scores"] = {
                "passed": scores_ok,
                "min_score": aargs.min_score,
                "failures": failed_benches,
            }

        report_payload["passed"] = all_passed
        print(json.dumps(report_payload, indent=2, sort_keys=True))
        return 0 if all_passed else 1

    print(f"error: unsupported gate '{args.gate_name}'", file=sys.stderr)
    return 2


def _subcmd_feedback(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="perf-opt-v2 feedback",
        description=(
            "Leave an operator steer in <workspace>/inbox/ for the planner. "
            f"Messages longer than {INBOX_MAX_CHARS} chars pass their head plus full path."
        ),
    )
    parser.add_argument("--workspace", type=Path, required=True, help="Campaign workspace.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("message", nargs="?", help="Feedback text.")
    src.add_argument("--file", type=Path, help="Read feedback text from file.")
    parser.add_argument(
        "--now",
        action="store_true",
        help="Wake the planner immediately instead of waiting for the event window.",
    )
    args = parser.parse_args(argv)
    text = args.file.read_text(encoding="utf-8") if args.file else args.message
    try:
        path = post_feedback(args.workspace, text or "", now=args.now)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"queued operator feedback ({'urgent' if args.now else 'normal'}): {path}")
    return 0


def _read_orchestrator_state(workspace: Path, now: float | None = None) -> tuple[str, str]:
    now_ts = time.time() if now is None else now
    dispatch = workspace / DISPATCH_DIRNAME
    beat = read_json(dispatch / HEARTBEAT_FILENAME)
    gone = read_json(dispatch / EXIT_FILENAME)
    if gone and (not beat or float(gone.get("at", 0)) >= float(beat.get("at", 0))):
        return "exited", f"pid {gone.get('pid')} on {gone.get('host')}"
    if beat:
        age = now_ts - float(beat.get("at", 0))
        if age > ORCHESTRATOR_STALE_S:
            return "exited", f"pid {beat.get('pid')} heartbeat stale ({age:.0f}s)"
        return "running", f"pid {beat.get('pid')} on {beat.get('host')}, heartbeat {age:.0f}s ago"
    return "unknown", "no orchestrator heartbeat"


def _subcmd_approve(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="perf-opt-v2 approve",
        description="List or resolve pending Gate H2 approval tickets under <workspace>/approvals/.",
    )
    parser.add_argument("--workspace", type=Path, required=True, help="Campaign workspace.")
    parser.add_argument(
        "--list",
        dest="list_pending",
        action="store_true",
        help="List all pending approval tickets.",
    )
    parser.add_argument("--id", dest="approval_id", default=None, help="Approval ticket ID.")
    decision = parser.add_mutually_exclusive_group()
    decision.add_argument(
        "--grant", action="store_true", help="Grant approval and replay integration."
    )
    decision.add_argument("--reject", action="store_true", help="Reject approval and wake planner.")
    parser.add_argument(
        "--note",
        "--reason",
        dest="note",
        default="",
        help="Optional audit note explaining the approval decision.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    ws = args.workspace.resolve()
    if args.list_pending:
        pending = list_pending_approvals(ws)
        if args.json:
            print(json.dumps(pending, indent=2, sort_keys=True))
        elif not pending:
            print("no pending approvals")
        else:
            for item in pending:
                aid = item.get("approval_id", "?")
                tid = item.get("task_id", "")
                paths = ", ".join(str(p) for p in (item.get("approval_required_paths") or ()))
                summary = str(item.get("summary") or "")
                print(f"- {aid} (task={tid}, paths=[{paths}]): {summary}")
        return 0

    if not args.approval_id:
        parser.error("either --list or --id <approval_id> with --grant/--reject is required")
    if not (args.grant or args.reject):
        parser.error("--id requires either --grant or --reject")

    try:
        path = record_approval_decision(
            ws,
            args.approval_id,
            granted=bool(args.grant),
            note=args.note,
        )
    except ValueError as exc:
        parser.error(str(exc))

    verdict_word = "granted" if args.grant else "rejected"
    if args.json:
        print(
            json.dumps(
                {
                    "approval_id": args.approval_id,
                    "granted": bool(args.grant),
                    "decision": verdict_word,
                    "note": args.note,
                    "path": str(path),
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        print(f"recorded approval {args.approval_id} ({verdict_word}): {path}")
    return 0


def _subcmd_pause(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="perf-opt-v2 pause",
        description="Pause new task dispatches gracefully without killing in-flight work.",
    )
    parser.add_argument("--workspace", type=Path, required=True, help="Campaign workspace.")
    parser.add_argument("--reason", default="", help="Optional reason for pausing.")
    args = parser.parse_args(argv)
    path = request_pause(args.workspace.resolve(), reason=args.reason)
    print(f"paused campaign dispatches: {path}")
    return 0


def _subcmd_resume(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="perf-opt-v2 resume",
        description="Resume a paused perf-opt-v2 campaign.",
    )
    parser.add_argument("--workspace", type=Path, required=True, help="Campaign workspace.")
    args = parser.parse_args(argv)
    cleared = request_resume(args.workspace.resolve())
    if cleared:
        print("resumed campaign dispatches (cleared control.pause)")
    else:
        print("campaign was not paused (no control.pause found)")
    return 0


def _subcmd_stop(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="perf-opt-v2 stop",
        description="Request graceful (or --force immediate) shutdown of a running campaign.",
    )
    parser.add_argument("--workspace", type=Path, required=True, help="Campaign workspace.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Stop immediately without waiting for in-flight tasks to drain.",
    )
    parser.add_argument("--reason", default="", help="Optional stop reason.")
    args = parser.parse_args(argv)
    path = request_stop(args.workspace.resolve(), force=bool(args.force), reason=args.reason)
    mode_lbl = "force" if args.force else "graceful"
    print(f"requested {mode_lbl} campaign stop: {path}")
    return 0


def _subcmd_monitor(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="perf-opt-v2 monitor",
        description="Inspect orchestrator liveness, frontier progress, and provisional debt.",
    )
    parser.add_argument("--workspace", type=Path, default=None, help="Campaign workspace.")
    sub = parser.add_subparsers(dest="action", required=True)
    show = sub.add_parser("status", help="Print current orchestrator and frontier status.")
    show.add_argument("--workspace", dest="sub_workspace", type=Path, default=None)
    show.add_argument("--json", action="store_true", help="Emit JSON output.")
    wait_cmd = sub.add_parser("wait", help="Poll until orchestrator exits or timeout elapses.")
    wait_cmd.add_argument("--workspace", dest="sub_workspace", type=Path, default=None)
    wait_cmd.add_argument("--timeout", type=float, default=60.0)
    wait_cmd.add_argument("--poll", type=float, default=5.0)
    args = parser.parse_args(argv)

    ws_arg = args.sub_workspace or args.workspace
    if ws_arg is None:
        parser.error("the following arguments are required: --workspace")
    ws = ws_arg.resolve()
    if args.action == "wait":
        deadline = time.monotonic() + max(0.0, args.timeout)
        while True:
            state, detail = _read_orchestrator_state(ws)
            if state == "exited":
                print(f"ORCHESTRATOR_EXITED  {detail}")
                return 0
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                print("TIMEOUT  orchestrator still running or unknown")
                return 0
            time.sleep(min(max(0.05, args.poll), remaining))

    store = BlackboardStore(ws)
    frontier = store.load_frontier()
    state, detail = _read_orchestrator_state(ws)
    paused, pause_reason = is_paused(ws)
    stop_req, stop_force, stop_reason = is_stop_requested(ws)
    pending = list_pending_approvals(ws)
    if state == "running" and paused:
        state = "paused"
    payload = {
        "workspace": str(ws),
        "orchestrator": {"state": state, "detail": detail},
        "paused": paused,
        "pause_reason": pause_reason,
        "stop_requested": stop_req,
        "stop_force": stop_force,
        "stop_reason": stop_reason,
        "pending_approvals": [item.get("approval_id", "") for item in pending],
        "frontier_version": frontier.version,
        "operating_points": len(frontier.points),
        "pareto_front_ids": frontier.pareto_front_ids,
        "e2e_reconcile_owed": store.provisional_owed_count(),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"orchestrator: {state} ({detail})")
        if paused:
            print(f"pause_reason: {pause_reason or 'manual pause'}")
        if pending:
            print(f"pending_approvals: {payload['pending_approvals']}")
        print(
            f"frontier: v{frontier.version}, points={len(frontier.points)}, "
            f"pareto={frontier.pareto_front_ids}, e2e_reconcile_owed={payload['e2e_reconcile_owed']}"
        )
    return 0


def _subcmd_metrics(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="perf-opt-v2 metrics",
        description="Summarize task graph counts, Pareto points, and ledger provisional debt.",
    )
    parser.add_argument("--workspace", type=Path, required=True, help="Campaign workspace.")
    args = parser.parse_args(argv)

    ws = args.workspace.resolve()
    store = BlackboardStore(ws)
    frontier = store.load_frontier()
    ledger = store.load_ledger()
    graph_path = ws / GRAPH_FILENAME
    status_counts: dict[str, int] = {}
    if graph_path.is_file():
        graph = PerfGraph.load(graph_path)
        for task in graph.tasks:
            status_counts[task.status] = status_counts.get(task.status, 0) + 1

    summary = {
        "workspace": str(ws),
        "tasks_by_status": status_counts,
        "frontier_version": frontier.version,
        "operating_points": len(frontier.points),
        "pareto_front_ids": frontier.pareto_front_ids,
        "ledger_items": len(ledger.get("items") or ()),
        "e2e_reconcile_owed": store.provisional_owed_count(),
        "falsified_count": len(store.load_falsified()),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _subcmd_gc(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="perf-opt-v2 gc",
        description=(
            "Archive terminal task worktree commits/patches and remove terminal worktrees "
            "while protecting active tasks and in-flight async jobs."
        ),
    )
    parser.add_argument("--workspace", type=Path, required=True, help="Campaign workspace.")
    parser.add_argument(
        "--repo",
        type=Path,
        default=None,
        help="Optional git repository path (inferred from run_manifest.json when omitted).",
    )
    parser.add_argument(
        "--campaign-name",
        default="",
        help="Optional campaign name override for refs/perf-opt-archive/<campaign>/.",
    )
    parser.add_argument(
        "--task-id",
        action="append",
        dest="task_ids",
        default=None,
        help="Restrict GC to specific task ID(s); may be repeated.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview worktree GC actions without modifying git refs or files.",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    args = parser.parse_args(argv)

    report = gc_terminal_worktrees(
        args.workspace,
        repo_path=args.repo,
        campaign_name=args.campaign_name,
        dry_run=bool(args.dry_run),
        task_ids=args.task_ids,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        mode = "dry-run" if report.dry_run else "applied"
        print(
            f"worktree gc ({mode}): removed={len(report.removed)}, "
            f"skipped_active={len(report.skipped_active)}, "
            f"archived_refs={len(report.archived_refs)}, "
            f"patches={len(report.patch_paths)}, "
            f"errors={len(report.errors)}"
        )
        if report.removed:
            print(f"  removed: {', '.join(report.removed)}")
        if report.skipped_active:
            print(f"  skipped_active: {', '.join(report.skipped_active)}")
        for err in report.errors:
            print(f"  error: {err}", file=sys.stderr)
    return 0 if not report.errors else 1


def _subcmd_archive(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="perf-opt-v2 archive",
        description=(
            "Package lightweight campaign knowledge assets, patches, and offline git bundle "
            "while excluding secrets and indexing heavy profiling artifacts."
        ),
    )
    parser.add_argument("--workspace", type=Path, required=True, help="Campaign workspace.")
    parser.add_argument("--dest", type=Path, required=True, help="Destination archive directory.")
    parser.add_argument(
        "--repo",
        type=Path,
        default=None,
        help="Optional git repository path (inferred from run_manifest.json when omitted).",
    )
    parser.add_argument(
        "--no-gc",
        action="store_true",
        help="Skip terminal worktree GC before archiving.",
    )
    parser.add_argument(
        "--no-bundle",
        action="store_true",
        help="Skip creating offline git-refs.bundle.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview archive manifest and exclusions without writing files.",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    args = parser.parse_args(argv)

    report = archive_campaign_workspace(
        args.workspace,
        args.dest,
        repo_path=args.repo,
        run_gc_first=not args.no_gc,
        include_git_bundle=not args.no_bundle,
        dry_run=bool(args.dry_run),
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        mode = "dry-run" if report.dry_run else "archived"
        print(
            f"campaign archive ({mode}): campaign={report.campaign_name}, "
            f"files={len(report.copied_files)} ({report.total_copied_bytes} bytes), "
            f"excluded_secrets={len(report.excluded_secret_files)}, "
            f"large_artifacts_indexed={len(report.large_artifact_index)}, "
            f"errors={len(report.errors)}"
        )
        print(f"  manifest: {report.manifest_path}")
        if report.git_bundle_path:
            print(f"  git_bundle: {report.git_bundle_path} ({len(report.bundled_refs)} ref(s))")
        for err in report.errors:
            print(f"  error: {err}", file=sys.stderr)
    return 0 if not report.errors else 1


#: Unified CLI subcommands routed before campaign arguments are parsed.
SUBCOMMANDS: dict[str, Callable[[list[str]], int]] = {
    "gate": _subcmd_gate,
    "spool": _lazy_main("agent_flow.workflows.trtllm_modeling_v2.infra.compute.spoolctl"),
    "monitor": _subcmd_monitor,
    "feedback": _subcmd_feedback,
    "metrics": _subcmd_metrics,
    "gc": _subcmd_gc,
    "archive": _subcmd_archive,
    "approve": _subcmd_approve,
    "pause": _subcmd_pause,
    "resume": _subcmd_resume,
    "stop": _subcmd_stop,
}


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``perf-opt-v2`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="perf-opt-v2",
        description="Event-driven TensorRT-LLM performance optimization workflow.",
    )
    parser.add_argument(
        "--task",
        type=Path,
        required=True,
        help="Path to the campaign task.yaml specification.",
    )
    parser.add_argument(
        "--site",
        action="append",
        type=Path,
        default=None,
        help=(
            "Optional cluster site.yaml profile merged beneath task.yaml before validation. "
            "Repeat --site to enable adaptive multi-site routing (first --site is primary)."
        ),
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path("workspace/perf-optimize-v2"),
        help="Workspace directory holding graph.yaml, planner_events.json, and blackboard/.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate site/task specs, role routing, and manifest without launching GPU work.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove previous runtime state files in --workspace before starting.",
    )
    parser.add_argument(
        "--skip-commit-check",
        action="store_true",
        help="Skip trial `git commit -s` pre-flight check (for offline dry-run validation).",
    )
    parser.add_argument(
        "--max-parallel-tasks",
        type=int,
        default=DEFAULT_MAX_PARALLEL_TASKS,
        help=(
            "Maximum concurrent slots including reserved planner and executor slots "
            f"(default {DEFAULT_MAX_PARALLEL_TASKS}: 1 Planner + 1 Executor + 8 Workers)."
        ),
    )
    parser.add_argument(
        "--revision-cap",
        type=int,
        default=DEFAULT_REVISION_CAP,
        help=f"Revisions without progress before stopping stalled (default {DEFAULT_REVISION_CAP}).",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=MAX_ATTEMPTS,
        help=f"Worker retry budget per task id (default {MAX_ATTEMPTS}).",
    )
    parser.add_argument(
        "--event-window",
        dest="event_window_s",
        type=float,
        default=DEFAULT_EVENT_WINDOW_S,
        metavar="SECONDS",
        help=f"Event batching window while work is in flight (default {DEFAULT_EVENT_WINDOW_S:g}).",
    )
    parser.add_argument(
        "--lease-job-id",
        default=None,
        help=(
            "Active Slurm lease job ID for slurm_lease_spool execution "
            f"(defaults to ${ENV_LEASE_JOB_ID})."
        ),
    )
    parser.add_argument(
        "--enable-primers",
        action="store_true",
        help="Enable read-only background role primers before/during campaign execution.",
    )
    autonomy_group = parser.add_mutually_exclusive_group()
    autonomy_group.add_argument(
        "--supervised",
        action="store_true",
        help="Override task.yaml autonomy to 'supervised' (Gate H2 waits for perf-opt-v2 approve).",
    )
    autonomy_group.add_argument(
        "--unattended",
        action="store_true",
        help="Override task.yaml autonomy to 'unattended' (default; Challenger OK auto-approves Gate H2).",
    )
    parser.add_argument(
        "--skip-access-check",
        action="store_true",
        help="Skip environment.access connectivity/authentication preflight check.",
    )
    parser.add_argument(
        "--no-auto-lease",
        action="store_true",
        help=(
            "Disable automatic background Slurm lease capacity provisioning during "
            "slurm_lease_spool execution."
        ),
    )
    parser.add_argument(
        "--no-executor",
        action="store_true",
        help=(
            "Disable the reserved event-driven Executor ops role "
            "(allocates 1 Planner + N-1 Workers)."
        ),
    )
    parser.add_argument(
        "--no-worktree-gc",
        action="store_true",
        help="Disable automatic terminal task worktree archival and garbage collection.",
    )
    parser.add_argument(
        "--reference-recipes-dir",
        type=Path,
        default=None,
        help=(
            "Optional local directory of cluster launch/reference recipes for the Executor agent "
            "(auto-detects <task_dir>/reference_recipes when present)."
        ),
    )
    parser.add_argument(
        "--spawn-monitor",
        action="store_true",
        help=(
            "Attach a read-only Devin Desktop sidebar Monitor Companion via `devin-orch spawn` "
            "(gracefully skipped when devin-orch is unavailable)."
        ),
    )
    return parser


def _get_environment_access(task_spec: TaskSpec) -> Any | None:
    if task_spec.environment is not None:
        access = getattr(task_spec.environment, "access", None)
        if access is not None:
            return access
    if isinstance(task_spec.raw, Mapping):
        raw_env = task_spec.raw.get("environment")
        if isinstance(raw_env, Mapping):
            return raw_env.get("access")
    return None


_GENERIC_LEASE_PROVIDERS = frozenset({"", "native_slurm", "slurm_ssh", "slurm_broker", "custom"})


def _parse_broker_cluster_and_prefix(raw_args: Sequence[str]) -> tuple[str, tuple[str, ...]]:
    cluster = ""
    prefix: list[str] = []
    items = [str(a).strip() for a in raw_args if str(a).strip()]
    idx = 0
    while idx < len(items):
        tok = items[idx]
        if tok == "--cluster" and idx + 1 < len(items):
            cluster = items[idx + 1]
            idx += 2
        elif tok.startswith("--cluster="):
            cluster = tok.split("=", 1)[1].strip()
            idx += 1
        else:
            prefix.append(tok)
            idx += 1
    return cluster, tuple(prefix)


def _derive_site_id(
    task_spec: TaskSpec,
    *,
    site_path: Path | None = None,
    explicit_id: str = "",
    index: int = 0,
    used_ids: set[str] | None = None,
) -> str:
    base = explicit_id.strip()
    env_spec = task_spec.environment
    lease_cfg = env_spec.lease if env_spec is not None else None
    broker_cluster = ""
    if lease_cfg is not None and lease_cfg.helper_extra_args:
        broker_cluster, _ = _parse_broker_cluster_and_prefix(lease_cfg.helper_extra_args)

    if not base and site_path is not None:
        stem = site_path.stem.strip()
        if stem and stem.lower() != "site":
            base = stem
        elif broker_cluster:
            base = broker_cluster
        elif site_path.parent.name.strip():
            base = site_path.parent.name.strip()
        elif stem:
            base = stem

    if not base:
        if broker_cluster:
            base = broker_cluster
        elif lease_cfg is not None and lease_cfg.provider.strip() not in _GENERIC_LEASE_PROVIDERS:
            base = lease_cfg.provider.strip()
        elif lease_cfg is not None and (
            lease_cfg.job_name_prefix.strip() or lease_cfg.job_name.strip()
        ):
            base = (lease_cfg.job_name_prefix or lease_cfg.job_name).strip()
        else:
            base = f"site-{index}"

    if used_ids is None:
        return base
    candidate = base
    suffix = index
    while candidate in used_ids:
        candidate = f"{base}-{suffix}"
        suffix += 1
    used_ids.add(candidate)
    return candidate


def _resolve_reference_recipes_dir(
    task_path: Path,
    explicit_dir: Path | None,
) -> Path | None:
    """Resolve optional local reference-recipes directory (explicit flag or sibling auto-detect)."""
    if explicit_dir is not None:
        return explicit_dir.resolve()
    auto_dir = task_path.resolve().parent / "reference_recipes"
    return auto_dir if auto_dir.is_dir() else None


def _render_monitor_companion_prompt(workspace: Path) -> str:
    ws_str = str(workspace.resolve())
    ws_quoted = shlex.quote(ws_str)
    ws_py_escaped = json.dumps(ws_str).replace("\\", "\\\\").replace('"', '\\"')
    return (
        f"You are the read-only Monitor Companion for the perf-opt-v2 campaign in `{ws_str}`.\n\n"
        "Operating rules:\n"
        f"1. Run `perf-opt-v2 monitor status --workspace {ws_quoted}` once, then extract your own "
        "session_id from the JSON returned by `devin-orch whoami` (NEVER pass raw "
        "`$(devin-orch whoami)` JSON directly to `--to`!) and attach a single detached 0-token "
        "`devin-orch watch` polling `milestones.jsonl`, `approvals/pending/`, and "
        "`dispatch/orchestrator.exit`:\n"
        "```bash\n"
        'MY_SID="$(devin-orch whoami | python3 -c '
        '\'import json,sys; print(json.load(sys.stdin)["session_id"])\')"\n'
        "devin-orch watch \\\n"
        '  --to "$MY_SID" \\\n'
        '  --label "perfopt-monitor" \\\n'
        "  --interval 15 \\\n"
        "  --max-seconds 86400 \\\n"
        '  --until-regex "ORCHESTRATOR_EXITED" \\\n'
        "  --poll-cmd 'python3 -c \"\n"
        "import hashlib, json, pathlib\n"
        f"ws = pathlib.Path({ws_py_escaped})\n"
        'ex = ws / \\"dispatch\\" / \\"orchestrator.exit\\"\n'
        'ms = ws / \\"milestones.jsonl\\"\n'
        'pend_dir = ws / \\"approvals\\" / \\"pending\\"\n'
        'pending = sorted(p.name for p in pend_dir.glob(\\"*.json\\")) if pend_dir.is_dir() else []\n'
        'ms_lines = ms.read_text(encoding=\\"utf-8\\").splitlines() if ms.is_file() else []\n'
        'ms_tail = ms_lines[-1] if ms_lines else \\"\\"\n'
        "ms_hash = hashlib.sha1(chr(10).join(ms_lines).encode()).hexdigest()[:12]\n"
        'state = \\"ORCHESTRATOR_EXITED\\" if ex.is_file() else \\"RUNNING\\"\n'
        "print(json.dumps({\n"
        '    \\"state\\": state,\n'
        '    \\"milestones_count\\": len(ms_lines),\n'
        '    \\"milestones_sha\\": ms_hash,\n'
        '    \\"last_milestone\\": ms_tail[:240],\n'
        '    \\"pending_approvals\\": pending,\n'
        "}, sort_keys=True))\n"
        "\"'\n"
        "```\n"
        "Give a brief 3-5 line confirmation and end your turn immediately so this session idles "
        "at 0 LLM tokens.\n"
        "2. Stay strictly read-only: NEVER edit repository files or workspace state files directly.\n"
        "3. On wakeups or user questions, read disk state under the workspace (`blackboard/`, "
        "`graph.yaml`, `milestones.jsonl`, `approvals/pending/`, `tasks/*/turns/`, "
        "`optimization_report.md`) and summarize concisely.\n"
        "4. Only forward operator control commands (`perf-opt-v2 approve|pause|resume|stop|feedback`) "
        "after explicit two-stage user confirmation.\n"
    )


def _spawn_monitor_companion(workspace: Path) -> bool:
    """Attach a read-only Monitor Companion sidebar session via ``devin-orch spawn``."""
    devin_orch = shutil.which("devin-orch")
    if not devin_orch:
        print(
            "note: --spawn-monitor skipped because 'devin-orch' was not found on PATH",
            file=sys.stderr,
        )
        return False
    ws = workspace.resolve()
    ws.mkdir(parents=True, exist_ok=True)
    cmd = [
        devin_orch,
        "spawn",
        "--title",
        f"Monitor: {ws.name}",
        "--cwd",
        str(ws),
        "--mode",
        "bypass",
        "--no-reply",
        "--prompt",
        _render_monitor_companion_prompt(ws),
    ]
    try:
        done = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        print(
            f"warning: --spawn-monitor failed to invoke devin-orch: {exc}",
            file=sys.stderr,
        )
        return False
    if done.returncode != 0:
        detail = (done.stderr or done.stdout or f"exit {done.returncode}").strip()
        print(
            f"warning: --spawn-monitor devin-orch spawn exited {done.returncode}: {detail}",
            file=sys.stderr,
        )
        return False
    if done.stdout.strip():
        print(f"spawned monitor companion: {done.stdout.strip()}", flush=True)
    return True


def _clean_workspace(workspace: Path) -> None:
    for name in (
        GRAPH_FILENAME,
        EVENTS_FILENAME,
        MILESTONES_FILENAME,
        "run_manifest.json",
        "runner_manifest.json",
        ".receipt_hmac.key",
        "optimization_report.md",
        "host_facts.md",
    ):
        (workspace / name).unlink(missing_ok=True)
    for dirname in (
        "blackboard",
        "tasks",
        "receipts",
        "milestones",
        "inbox",
        "primers",
        APPROVALS_DIRNAME,
        DISPATCH_DIRNAME,
    ):
        target = workspace / dirname
        if target.is_dir():
            shutil.rmtree(target)


def run_cli(argv: list[str] | None = None) -> int:
    """Execute the ``perf-opt-v2`` CLI and return a POSIX exit code."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] in SUBCOMMANDS:
        return SUBCOMMANDS[args_list[0]](args_list[1:])

    parser = build_parser()
    args = parser.parse_args(args_list)

    raw_sites = args.site
    if raw_sites is None:
        site_paths: list[Path] = []
    elif isinstance(raw_sites, list):
        site_paths = list(raw_sites)
    else:
        site_paths = [raw_sites]
    primary_site_path = site_paths[0] if site_paths else None
    extra_site_paths = site_paths[1:]

    try:
        task_spec = load_and_validate_task_yaml(args.task, site_path=primary_site_path)
    except (TaskSchemaError, SiteSchemaError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    effective_autonomy: AutonomyMode = (
        "supervised"
        if args.supervised
        else ("unattended" if args.unattended else task_spec.autonomy)
    )
    effective_task_spec = replace(task_spec, autonomy=effective_autonomy)

    used_site_ids: set[str] = set()
    primary_site_id = _derive_site_id(
        effective_task_spec,
        site_path=primary_site_path,
        index=0,
        used_ids=used_site_ids,
    )
    extra_site_entries: list[tuple[str, Path, TaskSpec]] = []
    if extra_site_paths:
        try:
            for idx, extra_path in enumerate(extra_site_paths, start=1):
                extra_site_spec = load_and_validate_site_yaml(extra_path)
                if (
                    extra_site_spec.device is not None
                    and extra_site_spec.device.arch != effective_task_spec.identity.arch
                ):
                    raise SiteSchemaError(
                        f"extra site '{extra_path}' device.arch "
                        f"({extra_site_spec.device.arch!r}) conflicts with task "
                        f"identity.arch ({effective_task_spec.identity.arch!r})"
                    )
                extra_task_spec = load_and_validate_task_yaml(args.task, site=extra_site_spec)
                if (
                    extra_task_spec.device is not None
                    and extra_task_spec.device.arch != effective_task_spec.identity.arch
                ):
                    raise SiteSchemaError(
                        f"extra site '{extra_path}' device.arch "
                        f"({extra_task_spec.device.arch!r}) conflicts with task "
                        f"identity.arch ({effective_task_spec.identity.arch!r})"
                    )
                extra_effective = replace(extra_task_spec, autonomy=effective_autonomy)
                extra_sid = _derive_site_id(
                    extra_effective,
                    site_path=extra_path,
                    index=idx,
                    used_ids=used_site_ids,
                )
                extra_site_entries.append((extra_sid, extra_path, extra_effective))
        except (TaskSchemaError, SiteSchemaError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    target_roles = (
        tuple(role for role in ROLES if role != EXECUTOR_ROLE) if args.no_executor else ROLES
    )
    try:
        role_agents = resolve_role_agents(effective_task_spec.raw, roles=target_roles)
    except AgentConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    identity: CommitIdentity | None = None
    if not args.skip_commit_check:
        try:
            identity = _commit_identity(effective_task_spec)
        except CommitPolicyError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    try:
        lock_handle = claim_workspace(args.workspace)
    except WorkspaceLockedError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3

    manifest = build_run_manifest(effective_task_spec)
    ref_recipes_dir = _resolve_reference_recipes_dir(args.task, args.reference_recipes_dir)

    if args.dry_run:
        preview: dict[str, Any] = {
            "mode": "dry-run",
            "autonomy": effective_autonomy,
            "workspace": str(args.workspace.resolve()),
            "scenario_sha1": effective_task_spec.scenario.scenario_sha1,
            "commit_identity": identity.render() if identity is not None else None,
            "roles": {role: cfg.to_dict() for role, cfg in role_agents.items()},
            "manifest": manifest,
        }
        if ref_recipes_dir is not None:
            preview["reference_recipes_dir"] = str(ref_recipes_dir)
        if extra_site_entries:
            preview["extra_sites"] = [
                {
                    "site_id": sid,
                    "path": str(spath.resolve()),
                    "arch": (
                        espec.device.arch if espec.device is not None else espec.identity.arch
                    ),
                    "storage_mode": (
                        espec.environment.storage_mode if espec.environment is not None else ""
                    ),
                }
                for sid, spath, espec in extra_site_entries
            ]
        print(json.dumps(preview, indent=2, sort_keys=True))
        # Release lock cleanly on dry-run exit so subsequent runs are not blocked in-process.
        try:
            fcntl.flock(lock_handle, fcntl.LOCK_UN)
            lock_handle.close()
        finally:
            if lock_handle in _HELD_LOCKS:
                _HELD_LOCKS.remove(lock_handle)
        return 0

    if args.clean:
        _clean_workspace(args.workspace)

    if identity is not None:
        os.environ[ENV_GIT_NAME], os.environ[ENV_GIT_EMAIL] = identity.name, identity.email
        os.environ.update(identity.env())
    if args.lease_job_id:
        os.environ[ENV_LEASE_JOB_ID] = str(args.lease_job_id).strip()

    from .run.workflow import PerfOptimizeV2Workflow

    site_specs: dict[str, TaskSpec] = {}
    if site_paths or (
        effective_task_spec.environment is not None
        and effective_task_spec.environment.kind != "local"
    ):
        site_specs[primary_site_id] = effective_task_spec
    for sid, _spath, espec in extra_site_entries:
        site_specs[sid] = espec
    site_config_paths = [p.resolve() for p in site_paths]
    extra_site_access = {
        sid: _get_environment_access(espec)
        for sid, _spath, espec in extra_site_entries
        if _get_environment_access(espec) is not None
    }

    if args.spawn_monitor:
        _spawn_monitor_companion(args.workspace)

    has_slurm_lease = any(
        spec.environment is not None
        and spec.environment.kind == "slurm_lease_spool"
        and spec.environment.lease is not None
        for spec in (effective_task_spec, *(espec for _sid, _spath, espec in extra_site_entries))
    )
    workflow_kwargs: dict[str, Any] = {
        "role_agents": role_agents,
        "site_specs": site_specs,
        "site_config_paths": site_config_paths,
        "reference_recipes_dir": ref_recipes_dir,
        "enable_primers": args.enable_primers,
        "enable_executor": not args.no_executor,
        "enable_worktree_gc": not args.no_worktree_gc,
        "enable_auto_lease": bool(has_slurm_lease and not args.no_auto_lease),
        "autonomy_override": effective_autonomy,
        "skip_access_check": args.skip_access_check,
        "max_parallel": args.max_parallel_tasks,
        "revision_cap": args.revision_cap,
        "max_attempts": args.max_attempts,
        "event_window_s": args.event_window_s,
        "log": lambda msg: print(msg, flush=True),
    }
    if extra_site_access:
        workflow_kwargs["extra_site_access"] = extra_site_access
    try:
        workflow = PerfOptimizeV2Workflow(
            effective_task_spec,
            args.workspace,
            **workflow_kwargs,
        )
        result = workflow.run()
    finally:
        try:
            fcntl.flock(lock_handle, fcntl.LOCK_UN)
            lock_handle.close()
        finally:
            if lock_handle in _HELD_LOCKS:
                _HELD_LOCKS.remove(lock_handle)

    print(
        f"perf-opt-v2 finished (verdict={result.verdict}, "
        f"frontier_v={result.frontier_version}, "
        f"e2e_reconcile_owed={result.e2e_reconcile_owed}, "
        f"report={result.report_path})"
    )
    return 0 if result.verdict in ("done", "escalated", "stopped") else 1


def main(argv: list[str] | None = None) -> None:
    """Console script entry point for ``perf-opt-v2``."""
    sys.exit(run_cli(argv))


__all__ = [
    "CommitIdentity",
    "CommitPolicyError",
    "DEFAULT_MAX_PARALLEL_TASKS",
    "ENV_GIT_EMAIL",
    "ENV_GIT_NAME",
    "ENV_LEASE_JOB_ID",
    "LOCK_FILENAME",
    "SUBCOMMANDS",
    "WorkspaceLockedError",
    "_claim_workspace",
    "_commit_identity",
    "build_parser",
    "claim_workspace",
    "main",
    "resolve_commit_identity",
    "run_cli",
    "trial_commit",
]
