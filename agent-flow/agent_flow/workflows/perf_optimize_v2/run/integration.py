# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serial worktree integration lane for ``perf_optimize_v2``.

Parallel optimizers edit isolated git worktrees without development-time file
locks. Integration serializes under one lock:
1. Audits branch commits (DCO ``Signed-off-by``, no ``Co-authored-by``, no
   symlinks/sandbox placeholders, and :class:`CodePolicySpec` path boundaries);
2. Invokes the injected ``pre_integrate_gate`` callback (e.g., 30s static
   hygiene gate + verified ``BenchReceipt``) — refusing 0-evidence merges when
   ``require_gate=True``;
3. Rebases the task branch onto current integration ``HEAD`` (counting conflicts
   and returning conflict files up to ``max_rebase_retries``);
4. Fast-forwards the integration checkout with ``git merge --ff-only``.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import hmac
import inspect
import json
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping

from ..spec.task_schema import CodePolicySpec
from .blackboard import write_text_atomic

WORKTREES_DIRNAME = "worktrees"
INTEGRATED_FILENAME = "integrated.json"
CONFLICTS_FILENAME = "conflicts.json"
DEFAULT_MAX_REBASE_RETRIES = 2
LOCK_RETRIES = 5
LOCK_RETRY_S = 1.0

DEFAULT_DISTRIBUTED_ENV_VARS: tuple[str, ...] = (
    "RANK",
    "WORLD_SIZE",
    "LOCAL_RANK",
    "LOCAL_WORLD_SIZE",
    "NODE_RANK",
    "CUDA_VISIBLE_DEVICES",
    "OMPI_COMM_WORLD_RANK",
    "OMPI_COMM_WORLD_SIZE",
    "OMPI_COMM_WORLD_LOCAL_RANK",
    "SLURM_PROCID",
    "SLURM_LOCALID",
    "SLURM_NTASKS",
)

SANDBOX_PLACEHOLDER_NAMES: frozenset[str] = frozenset({".mcp.json"})
SANDBOX_PLACEHOLDER_DIRS: frozenset[str] = frozenset({".claude", ".cc-writes"})

_SIGNED_OFF_RE = re.compile(r"(?im)^Signed-off-by:\s+.+<[^>]+>\s*$")
_CO_AUTHOR_RE = re.compile(r"(?im)^Co-authored-by:\s+")


@dataclass(frozen=True)
class PreIntegrateGateResult:
    """Outcome returned by an injected ``pre_integrate_gate`` verification hook."""

    passed: bool
    detail: str = ""
    repairable: bool = False
    evidence_tier: str = ""
    receipt_id: str = ""
    approval_required_paths: tuple[str, ...] = ()
    sibling_hints: tuple[str, ...] = ()


PreIntegrateGate = Callable[
    [str, Path, str, str],
    PreIntegrateGateResult | tuple[bool, str] | bool,
]


@dataclass(frozen=True)
class IntegrationOutcome:
    """Result of attempting to integrate one task branch onto integration ``HEAD``."""

    merged: bool
    detail: str
    commits: int = 0
    base: str = ""
    head: str = ""
    conflicts: tuple[str, ...] = ()
    repairable: bool = False
    gate_rejected: bool = False
    conflict_retries_exhausted: bool = False
    approval_required_paths: tuple[str, ...] = ()
    sibling_hints: tuple[str, ...] = ()


def _git_run(
    cwd: Path,
    *args: str,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "--no-optional-locks", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        env={**os.environ, **(env or {})},
        check=False,
    )


def _git_checked(cwd: Path, *args: str, env: dict[str, str] | None = None) -> str:
    done = _git_run(cwd, *args, env=env)
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def _rebase_in_progress(tree: Path) -> bool:
    git_dir = _git_run(tree, "rev-parse", "--git-dir").stdout.strip()
    if not git_dir:
        return False
    resolved = Path(git_dir)
    if not resolved.is_absolute():
        resolved = tree / resolved
    return (resolved / "rebase-merge").exists() or (resolved / "rebase-apply").exists()


def _normalize_gate_result(
    raw: PreIntegrateGateResult | tuple[bool, str] | bool,
) -> PreIntegrateGateResult:
    if isinstance(raw, PreIntegrateGateResult):
        return raw
    if isinstance(raw, tuple) and len(raw) == 2:
        return PreIntegrateGateResult(passed=bool(raw[0]), detail=str(raw[1]))
    return PreIntegrateGateResult(
        passed=bool(raw), detail="" if raw else "pre-integrate gate failed"
    )


@contextlib.contextmanager
def _repo_flock(repo: Path) -> Iterator[None]:
    common = _git_run(repo, "rev-parse", "--git-common-dir").stdout.strip()
    lock_dir = Path(common) if common else repo / ".git"
    if not lock_dir.is_absolute():
        lock_dir = repo / lock_dir
    lock_path = lock_dir / ".perf-opt-v2-integrate.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _compute_hmac_fallback(receipt: Any, hmac_key: bytes) -> str:
    payload = dict(receipt.to_dict() if not isinstance(receipt, Mapping) else receipt)
    payload.pop("digest", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hmac.new(hmac_key, canonical.encode("utf-8"), hashlib.sha256).hexdigest()


def _verify_hmac_fallback(receipt: Any, hmac_key: bytes) -> bool:
    digest = str(getattr(receipt, "digest", "") or "")
    if not digest:
        return False
    expected = _compute_hmac_fallback(receipt, hmac_key)
    return hmac.compare_digest(digest, expected) or hmac.compare_digest(
        digest, f"hmac-sha256:{expected}"
    )


class PerfIntegration:
    """Single-lock serial ``rebase --ff-only`` integrator with mandatory evidence gate."""

    def __init__(
        self,
        repo: str | Path,
        workspace: str | Path,
        *,
        prefix: str = "perf-opt-v2",
        env: dict[str, str] | None = None,
        log: Callable[[str], None] | None = None,
        code_policy: CodePolicySpec | None = None,
        require_dco: bool = True,
        pre_integrate_gate: PreIntegrateGate | None = None,
        require_gate: bool = True,
        max_rebase_retries: int = DEFAULT_MAX_REBASE_RETRIES,
    ) -> None:
        self.repo = Path(repo)
        self.workspace = Path(workspace)
        self.root = self.workspace / WORKTREES_DIRNAME
        self.prefix = prefix
        self.env = dict(env or {})
        self.log = log or (lambda msg: None)
        self.code_policy = code_policy
        self.require_dco = require_dco
        self.pre_integrate_gate = pre_integrate_gate
        self.require_gate = require_gate
        self.max_rebase_retries = max(0, int(max_rebase_retries))
        self._lock = threading.Lock()
        self._conflict_counts: dict[str, int] = self._load_conflict_counts()

    def _load_conflict_counts(self) -> dict[str, int]:
        path = self.root / CONFLICTS_FILENAME
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        return {str(k): int(v) for k, v in data.items() if isinstance(v, (int, float))}

    def _save_conflict_counts(self) -> None:
        write_text_atomic(
            self.root / CONFLICTS_FILENAME,
            json.dumps(self._conflict_counts, indent=2, sort_keys=True) + "\n",
        )

    def branch(self, task_id: str) -> str:
        return f"{self.prefix}/{task_id}"

    def tree(self, task_id: str) -> Path:
        return self.root / task_id

    def conflict_count(self, task_id: str) -> int:
        """How many consecutive rebase conflicts ``task_id`` has hit."""
        return self._conflict_counts.get(task_id, 0)

    def reset_conflict_count(self, task_id: str) -> None:
        if task_id in self._conflict_counts:
            self._conflict_counts.pop(task_id, None)
            self._save_conflict_counts()

    def open(self, task_id: str) -> Path:
        """Create or reuse an isolated git worktree on ``<prefix>/<task_id>``."""
        tree = self.tree(task_id)
        if (tree / ".git").exists():
            return tree
        if tree.exists():
            shutil.rmtree(tree, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)
        branch = self.branch(task_id)
        with self._lock, _repo_flock(self.repo):
            branch_exists = (
                _git_run(self.repo, "rev-parse", "--verify", "--quiet", branch).returncode == 0
            )
            if branch_exists:
                args = ("worktree", "add", str(tree), branch)
            else:
                args = ("worktree", "add", "-b", branch, str(tree), "HEAD")
            done = _git_run(self.repo, *args, env=self.env)
            if done.returncode != 0:
                raise RuntimeError(f"git {' '.join(args)} failed: {done.stderr.strip()}")
        self.log(f"{task_id}: opened worktree at {tree} on branch {branch}")
        return tree

    def changed_paths(self, task_id: str) -> tuple[str, ...]:
        """Repo-relative files modified by ``task_id``'s branch since ``HEAD``."""
        done = _git_run(self.repo, "diff", "--name-only", f"HEAD...{self.branch(task_id)}")
        if done.returncode != 0:
            return ()
        return tuple(sorted({line.strip() for line in done.stdout.splitlines() if line.strip()}))

    def _integrated_map(self) -> dict[str, str]:
        path = self.root / INTEGRATED_FILENAME
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _record_integrated(self, task_id: str, tip: str) -> None:
        record = {**self._integrated_map(), task_id: tip}
        write_text_atomic(self.root / INTEGRATED_FILENAME, json.dumps(record, indent=2) + "\n")

    def _already_integrated(self, task_id: str) -> bool:
        tip = str(self._integrated_map().get(task_id) or "")
        if not tip:
            return False
        cur = _git_run(self.repo, "rev-parse", "--verify", "--quiet", self.branch(task_id))
        if cur.returncode != 0 or cur.stdout.strip() != tip:
            return False
        return _git_run(self.repo, "merge-base", "--is-ancestor", tip, "HEAD").returncode == 0

    def _audit_branch(
        self,
        tree: Path,
        head: str,
        branch: str,
        *,
        approved_paths: Iterable[str] = (),
    ) -> tuple[list[str], list[str]]:
        findings: list[str] = []
        approval_hits: list[str] = []
        approved_set = {p.lstrip("./") for p in approved_paths}
        rev_range = f"{head}..{branch}"

        revs = _git_run(tree, "rev-list", rev_range).stdout.splitlines()
        allow_co_authors = bool(self.code_policy and self.code_policy.allow_co_authors)
        for sha in revs:
            body = _git_run(tree, "show", "-s", "--format=%B", sha).stdout
            if self.require_dco and not _SIGNED_OFF_RE.search(body):
                findings.append(f"commit {sha[:10]} is missing a Signed-off-by trailer (DCO)")
            if not allow_co_authors and _CO_AUTHOR_RE.search(body):
                findings.append(f"commit {sha[:10]} carries forbidden Co-authored-by trailer")

        # Detect newly added symlinks or sandbox placeholders.
        raw_tree = _git_run(tree, "diff", "--raw", "--no-renames", f"{head}...{branch}").stdout
        for line in raw_tree.splitlines():
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            meta, path = parts[0].split(), parts[1].strip()
            new_mode = meta[1] if len(meta) >= 2 else ""
            if new_mode == "120000":
                findings.append(f"symlink addition is forbidden: {path}")
            path_parts = Path(path).parts
            if any(part in SANDBOX_PLACEHOLDER_DIRS for part in path_parts) or (
                path_parts and path_parts[-1] in SANDBOX_PLACEHOLDER_NAMES
            ):
                findings.append(f"sandbox placeholder file is forbidden: {path}")

            if self.code_policy is not None:
                tier = self.code_policy.classify_path(path)
                if tier == "denied":
                    findings.append(f"path {path!r} is in denied_paths")
                elif tier == "outside":
                    findings.append(f"path {path!r} is outside auto_allowed_paths")
                elif tier == "approval_required" and path.lstrip("./") not in approved_set:
                    approval_hits.append(path)
        return findings, approval_hits

    def integrate(
        self,
        task_id: str,
        *,
        approved_paths: Iterable[str] = (),
    ) -> IntegrationOutcome:
        """Audit, gate-verify, serially rebase onto ``HEAD``, and fast-forward ``task_id``."""
        tree, branch = self.tree(task_id), self.branch(task_id)
        if self._already_integrated(task_id):
            head = _git_checked(self.repo, "rev-parse", "HEAD")
            return IntegrationOutcome(
                True, f"{branch} was already integrated", commits=0, head=head
            )
        if not (tree / ".git").exists():
            return IntegrationOutcome(False, f"task {task_id!r} has no worktree at {tree}")

        if _rebase_in_progress(tree):
            _git_run(tree, "rebase", "--abort", env=self.env)

        on = _git_run(tree, "symbolic-ref", "--quiet", "HEAD").stdout.strip()
        if on != f"refs/heads/{branch}":
            return IntegrationOutcome(
                False,
                f"worktree {tree} is on {on or 'detached HEAD'}, expected refs/heads/{branch}",
                repairable=True,
            )

        dirty = _git_run(tree, "status", "--porcelain", "--untracked-files=no").stdout.strip()
        if dirty:
            return IntegrationOutcome(
                False,
                f"uncommitted tracked changes in {tree}; commit with `git commit -s` first",
                repairable=True,
            )

        with self._lock, _repo_flock(self.repo):
            head = _git_checked(self.repo, "rev-parse", "HEAD")
            ahead_raw = _git_run(tree, "rev-list", "--count", f"{head}..{branch}").stdout.strip()
            ahead = int(ahead_raw) if ahead_raw.isdigit() else 0
            if ahead == 0:
                return IntegrationOutcome(
                    True, "nothing to integrate", commits=0, base=head, head=head
                )

            audit_errors, approval_hits = self._audit_branch(
                tree, head, branch, approved_paths=approved_paths
            )
            if audit_errors:
                return IntegrationOutcome(
                    False,
                    "commit audit failed:\n  - " + "\n  - ".join(audit_errors),
                    base=head,
                    repairable=True,
                    gate_rejected=True,
                )

            if self.pre_integrate_gate is None:
                if approval_hits:
                    return IntegrationOutcome(
                        False,
                        "Gate H2 approval required for shared paths: " + ", ".join(approval_hits),
                        base=head,
                        repairable=False,
                        gate_rejected=True,
                        approval_required_paths=tuple(approval_hits),
                    )
                if self.require_gate:
                    return IntegrationOutcome(
                        False,
                        "integration refused: pre_integrate_gate is required "
                        "(0-evidence merge is forbidden)",
                        base=head,
                        gate_rejected=True,
                    )
            else:
                gate_res = _normalize_gate_result(
                    self.pre_integrate_gate(task_id, tree, head, branch)
                )
                if not gate_res.passed:
                    combined_approvals = gate_res.approval_required_paths or tuple(approval_hits)
                    return IntegrationOutcome(
                        False,
                        f"pre-integrate gate rejected {branch}: {gate_res.detail or 'failed'}",
                        base=head,
                        repairable=gate_res.repairable,
                        gate_rejected=True,
                        approval_required_paths=combined_approvals,
                        sibling_hints=gate_res.sibling_hints,
                    )
                if approval_hits:
                    return IntegrationOutcome(
                        False,
                        "Gate H2 approval required for shared paths: " + ", ".join(approval_hits),
                        base=head,
                        repairable=False,
                        gate_rejected=True,
                        approval_required_paths=tuple(approval_hits),
                        sibling_hints=gate_res.sibling_hints,
                    )

            rebased = _git_run(tree, "rebase", head, env=self.env)
            if rebased.returncode != 0:
                conflicts = tuple(
                    _git_run(tree, "diff", "--name-only", "--diff-filter=U").stdout.split()
                )
                _git_run(tree, "rebase", "--abort", env=self.env)
                count = self._conflict_counts.get(task_id, 0) + 1
                self._conflict_counts[task_id] = count
                self._save_conflict_counts()
                exhausted = count > self.max_rebase_retries
                conflict_summary = ", ".join(conflicts) or rebased.stderr.strip()[-300:]
                return IntegrationOutcome(
                    False,
                    f"branch {branch} conflicted with {head[:10]} in {conflict_summary} "
                    f"(conflict {count}/{self.max_rebase_retries})",
                    base=head,
                    conflicts=conflicts,
                    repairable=not exhausted,
                    conflict_retries_exhausted=exhausted,
                )

            merged = _git_run(self.repo, "merge", "--ff-only", "--quiet", branch, env=self.env)
            for _ in range(LOCK_RETRIES):
                if merged.returncode == 0 or "index.lock" not in merged.stderr:
                    break
                time.sleep(LOCK_RETRY_S)
                merged = _git_run(self.repo, "merge", "--ff-only", "--quiet", branch, env=self.env)
            if merged.returncode != 0:
                return IntegrationOutcome(
                    False,
                    f"fast-forward merge of {branch} failed: {merged.stderr.strip()}",
                    base=head,
                )

            new_head = _git_checked(self.repo, "rev-parse", "HEAD")
            self._record_integrated(task_id, new_head)
            if task_id in self._conflict_counts:
                self._conflict_counts.pop(task_id, None)
                self._save_conflict_counts()
            self.log(f"{task_id}: integrated {ahead} commit(s) onto {new_head[:10]}")
            return IntegrationOutcome(
                True,
                f"integrated {branch} ({ahead} commit(s))",
                commits=ahead,
                base=head,
                head=new_head,
            )

    def close(self, task_id: str) -> None:
        """Remove a task's worktree while retaining its branch history."""
        tree = self.tree(task_id)
        if tree.exists():
            with self._lock, _repo_flock(self.repo):
                _git_run(self.repo, "worktree", "remove", "--force", str(tree), env=self.env)
                shutil.rmtree(tree, ignore_errors=True)


def make_default_pre_integrate_gate(
    *,
    expected_scenario_sha1: str,
    expected_adapter_sha1: str,
    compatible_adapter_sha1s: Iterable[str] = (),
    receipt_locator: Callable[[str, Path], Path | None],
    code_policy: CodePolicySpec | None = None,
    require_tier2: bool = False,
    forbid_temp_toggles: bool = False,
    max_test_per_op: float = 3.0,
    overlay_filename: str = "candidate_overlay.yaml",
    hmac_key: bytes | None = None,
    require_hmac: bool = False,
    trusted_receipts_dir: str | Path | None = None,
    site_env_vars: Iterable[str] = (),
    approved_paths: Iterable[str] = (),
) -> PreIntegrateGate:
    """Build a deterministic pre-integration gate wiring ``gates.hygiene`` + ``gates.receipt``.

    Enforces two mandatory checks before any branch is rebased onto integration ``HEAD``:
    1. 30s CPU static engineering-debt check (source-text-assertion fake tests, dead code, hot-path/unregistered
       env vars, path policy & Gate H2 shared-core boundary);
    2. HMAC-verified machine-readable ``BenchReceipt`` check strictly outside the worker worktree
       (and inside ``trusted_receipts_dir`` when configured), matching branch tip commit, frozen
       ``scenario_sha1``, ``adapter_sha1``, and cross-rank ``provenance_ok``.
    """
    from ..gates.hygiene import run_static_hygiene_gate
    from ..gates.receipt import (
        BenchReceipt,
        read_receipt_json,
        read_receipt_yaml,
        verify_receipt_for_integration,
    )

    site_env_tuple = tuple(str(k).strip() for k in site_env_vars if str(k).strip())
    compat_adapters = tuple(str(s).strip() for s in compatible_adapter_sha1s if str(s).strip())
    registered_env = set(DEFAULT_DISTRIBUTED_ENV_VARS) | set(site_env_tuple)
    approved_set = {str(p).lstrip("./") for p in approved_paths}
    hygiene_sig = inspect.signature(run_static_hygiene_gate)
    hygiene_supports_site_env = "site_env_vars" in hygiene_sig.parameters
    verify_sig = inspect.signature(verify_receipt_for_integration)
    supports_hmac = "hmac_key" in verify_sig.parameters
    supports_require_hmac = "require_hmac" in verify_sig.parameters
    supports_receipt_path = "receipt_path" in verify_sig.parameters
    supports_trusted_dir = "trusted_receipts_dir" in verify_sig.parameters
    supports_compat_adapters = "compatible_adapter_sha1s" in verify_sig.parameters

    def _gate(task_id: str, tree: Path, head: str, branch: str) -> PreIntegrateGateResult:
        overlay_path = tree / overlay_filename
        hygiene_kwargs: dict[str, Any] = {
            "base_ref": head,
            "head_ref": branch,
            "auto_allowed_paths": code_policy.auto_allowed_paths if code_policy else (),
            "approval_required_paths": code_policy.approval_required_paths if code_policy else (),
            "denied_paths": code_policy.denied_paths if code_policy else (),
            "registered_env_vars": registered_env,
            "overlay_path": overlay_path if overlay_path.is_file() else None,
            "forbid_temp_toggles": forbid_temp_toggles,
            "max_test_per_op": max_test_per_op,
            "allow_co_authors": bool(code_policy and code_policy.allow_co_authors),
        }
        if hygiene_supports_site_env:
            hygiene_kwargs["site_env_vars"] = site_env_tuple
        hygiene = run_static_hygiene_gate(tree, **hygiene_kwargs)
        raw_siblings = getattr(hygiene, "sibling_hints", ()) or ()
        sibling_hints = tuple(
            str(getattr(s, "path", s)) for s in raw_siblings if str(getattr(s, "path", s)).strip()
        )
        if not hygiene.passed:
            msgs = "; ".join(f"[{v.rule}] {v.path}: {v.detail}" for v in hygiene.violations)
            return PreIntegrateGateResult(
                passed=False,
                detail=f"static hygiene gate failed: {msgs}",
                repairable=True,
                sibling_hints=sibling_hints,
            )
        unapproved = tuple(
            p for p in hygiene.approval_required_paths if p.lstrip("./") not in approved_set
        )
        if unapproved:
            paths = ", ".join(unapproved)
            return PreIntegrateGateResult(
                passed=False,
                detail=f"Gate H2 approval required for shared paths: {paths}",
                repairable=False,
                approval_required_paths=unapproved,
                sibling_hints=sibling_hints,
            )

        receipt_path = receipt_locator(task_id, tree)
        if receipt_path is None or not Path(receipt_path).is_file():
            return PreIntegrateGateResult(
                passed=False,
                detail="missing BenchReceipt (0-evidence merge is forbidden)",
                repairable=True,
                sibling_hints=sibling_hints,
            )
        raw_rp = Path(receipt_path)
        if raw_rp.is_symlink():
            return PreIntegrateGateResult(
                passed=False,
                detail=f"untrusted symlink BenchReceipt is forbidden: {raw_rp}",
                repairable=False,
                sibling_hints=sibling_hints,
            )
        rp = raw_rp.resolve()
        resolved_tree = tree.resolve()
        if rp.is_relative_to(resolved_tree):
            return PreIntegrateGateResult(
                passed=False,
                detail=f"untrusted BenchReceipt inside worker worktree is forbidden: {rp}",
                repairable=False,
                sibling_hints=sibling_hints,
            )
        if trusted_receipts_dir is not None:
            trusted_root = Path(trusted_receipts_dir).resolve()
            if not rp.is_relative_to(trusted_root):
                return PreIntegrateGateResult(
                    passed=False,
                    detail=(
                        f"untrusted BenchReceipt {rp} is outside "
                        f"trusted_receipts_dir {trusted_root}"
                    ),
                    repairable=False,
                    sibling_hints=sibling_hints,
                )

        try:
            raw = (
                read_receipt_yaml(rp)
                if rp.suffix.lower() in {".yaml", ".yml"}
                else read_receipt_json(rp)
            )
        except Exception as exc:
            return PreIntegrateGateResult(
                passed=False,
                detail=f"invalid BenchReceipt at {rp}: {exc}",
                repairable=True,
                sibling_hints=sibling_hints,
            )
        if not isinstance(raw, BenchReceipt):
            return PreIntegrateGateResult(
                passed=False,
                detail=f"expected BenchReceipt, got {type(raw).__name__}",
                repairable=True,
                sibling_hints=sibling_hints,
            )

        tip_sha = _git_checked(tree, "rev-parse", branch)
        if supports_hmac:
            verify_kwargs: dict[str, Any] = {
                "expected_commit_sha": tip_sha,
                "expected_scenario_sha1": expected_scenario_sha1,
                "expected_adapter_sha1": expected_adapter_sha1,
                "require_tier2": require_tier2,
                "hmac_key": hmac_key,
            }
            if supports_require_hmac:
                verify_kwargs["require_hmac"] = require_hmac
            if supports_receipt_path:
                verify_kwargs["receipt_path"] = raw_rp
            if supports_trusted_dir:
                verify_kwargs["trusted_receipts_dir"] = trusted_receipts_dir
            if supports_compat_adapters and compat_adapters:
                verify_kwargs["compatible_adapter_sha1s"] = compat_adapters
            ver = verify_receipt_for_integration(raw, **verify_kwargs)
        else:
            if require_hmac and hmac_key is None:
                return PreIntegrateGateResult(
                    passed=False,
                    detail="receipt verification failed: HMAC key required when require_hmac=True",
                    repairable=False,
                    evidence_tier=raw.tier,
                    receipt_id=raw.receipt_id,
                    sibling_hints=sibling_hints,
                )
            if hmac_key is not None:
                if not _verify_hmac_fallback(raw, hmac_key):
                    return PreIntegrateGateResult(
                        passed=False,
                        detail=(
                            "receipt verification failed: HMAC digest mismatch "
                            "(forged or tampered BenchReceipt)"
                        ),
                        repairable=False,
                        evidence_tier=raw.tier,
                        receipt_id=raw.receipt_id,
                        sibling_hints=sibling_hints,
                    )
                ver = verify_receipt_for_integration(
                    raw,
                    expected_commit_sha=tip_sha,
                    expected_scenario_sha1=expected_scenario_sha1,
                    expected_adapter_sha1=expected_adapter_sha1,
                    require_tier2=require_tier2,
                    verify_digest=False,
                )
            else:
                ver = verify_receipt_for_integration(
                    raw,
                    expected_commit_sha=tip_sha,
                    expected_scenario_sha1=expected_scenario_sha1,
                    expected_adapter_sha1=expected_adapter_sha1,
                    require_tier2=require_tier2,
                )

        if not ver.accepted:
            return PreIntegrateGateResult(
                passed=False,
                detail="receipt verification failed: " + "; ".join(ver.reasons),
                repairable=True,
                evidence_tier=ver.tier,
                receipt_id=raw.receipt_id,
                sibling_hints=sibling_hints,
            )
        return PreIntegrateGateResult(
            passed=True,
            detail=f"accepted ({ver.land_status}, e2e_reconcile_owed={ver.e2e_reconcile_owed})",
            evidence_tier=ver.tier,
            receipt_id=raw.receipt_id,
            sibling_hints=sibling_hints,
        )

    return _gate


__all__ = [
    "CONFLICTS_FILENAME",
    "DEFAULT_DISTRIBUTED_ENV_VARS",
    "DEFAULT_MAX_REBASE_RETRIES",
    "INTEGRATED_FILENAME",
    "IntegrationOutcome",
    "PerfIntegration",
    "PreIntegrateGate",
    "PreIntegrateGateResult",
    "SANDBOX_PLACEHOLDER_DIRS",
    "SANDBOX_PLACEHOLDER_NAMES",
    "WORKTREES_DIRNAME",
    "make_default_pre_integrate_gate",
]
