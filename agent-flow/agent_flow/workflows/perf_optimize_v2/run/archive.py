# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worktree lifecycle GC and lightweight campaign archiving for ``perf_optimize_v2``.

Provides two safe, pure-CPU primitives:
- :func:`gc_terminal_worktrees`: preserves every terminal task worktree's git commit
  under ``refs/perf-opt-archive/<safe_campaign>/<tid>-<status>``, exports committed and
  uncommitted patches to ``<workspace>/archive/patches/``, and removes only terminal
  worktrees while strictly protecting active tasks and in-flight ``async_job.json``.
- :func:`archive_campaign_workspace`: packages lightweight campaign knowledge assets
  (reports, graph, blackboard, ops_memory, sanitized receipts, task dossiers, patches,
  and an offline ``git-refs.bundle``) into a compact archive directory while strictly
  excluding secrets and indexing large binary/profile artifacts in ``manifest.yaml``.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence

import yaml

from .blackboard import BLACKBOARD_DIRNAME, BlackboardStore, read_json, utc_now, write_text_atomic
from .graph import GRAPH_FILENAME
from .integration import INTEGRATED_FILENAME, WORKTREES_DIRNAME, _repo_flock

TERMINAL_TASK_STATUSES: frozenset[str] = frozenset({"done", "failed", "abandoned"})
ACTIVE_TASK_STATUSES: frozenset[str] = frozenset(
    {"pending", "running", "waiting_job", "waiting_approval"}
)

ARCHIVE_REF_PREFIX = "refs/perf-opt-archive"
ARCHIVE_DIRNAME = "archive"
PATCHES_DIRNAME = "patches"
WORKTREE_BRANCH_PREFIX = "perf-opt-v2"
GIT_BUNDLE_FILENAME = "git-refs.bundle"
ARCHIVE_MANIFEST_FILENAME = "manifest.yaml"
OPS_MEMORY_DIRNAME = "ops_memory"
DOSSIERS_DIRNAME = "dossiers"
RECEIPTS_DIRNAME = "receipts"
TASKS_DIRNAME = "tasks"
ASYNC_JOB_FILENAME = "async_job.json"
RUN_MANIFEST_FILENAME = "run_manifest.json"

#: Top-level lightweight workspace files archived when present.
TOP_LEVEL_CORE_FILES: tuple[str, ...] = (
    "optimization_report.md",
    GRAPH_FILENAME,
    RUN_MANIFEST_FILENAME,
    "milestones.jsonl",
    "planner_events.json",
    "host_facts.md",
    "runner_manifest.json",
)

#: Directories excluded from workspace archival and scanning.
EXCLUDED_TOP_LEVEL_DIRS: frozenset[str] = frozenset(
    {
        WORKTREES_DIRNAME,
        "dispatch",
        "inbox",
        "outbox",
        ".git",
    }
)

#: Top-level runtime files excluded from archival.
EXCLUDED_TOP_LEVEL_FILES: frozenset[str] = frozenset(
    {
        "launcher.pid",
        ".orchestrator.lock",
    }
)

#: Lightweight text/structured extensions allowed when copying directory trees.
LIGHTWEIGHT_TEXT_SUFFIXES: frozenset[str] = frozenset(
    {
        ".yaml",
        ".yml",
        ".md",
        ".json",
        ".jsonl",
        ".txt",
        ".patch",
    }
)

#: Exact filenames treated as secrets and strictly excluded from archives.
SECRET_EXACT_FILENAMES: frozenset[str] = frozenset(
    {
        ".receipt_hmac_key",
        ".receipt_hmac.key",
        ".env",
        ".netrc",
        ".npmrc",
        ".pypirc",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
    }
)

#: File extensions treated as secrets and strictly excluded from archives.
SECRET_SUFFIXES: frozenset[str] = frozenset(
    {
        ".key",
        ".pem",
        ".p12",
        ".pfx",
        ".jks",
        ".pkcs12",
        ".keystore",
    }
)

_SECRET_FILENAME_RE = re.compile(
    r"(?:secret|token|hmac[_.]?key|private[_.-]?key|credential|passwd|password|"
    r"api[_.-]?key|auth[_.-]?key|access[_.-]?key)",
    re.IGNORECASE,
)

#: Glob patterns matching heavy binary/trace/per-request artifacts indexed without copy.
LARGE_ARTIFACT_PATTERNS: tuple[str, ...] = (
    "*.nsys-rep",
    "*.ncu-rep",
    "*.sqlite",
    "*.sqlite-wal",
    "*.sqlite-shm",
    "*.sqlite3",
    "*profile_export.jsonl",
    "*timeslices*.csv",
)

#: Files exceeding this size are also indexed in ``large_artifact_index`` instead of copied.
MAX_INLINE_COPY_BYTES: int = 50 * 1024 * 1024

#: Maximum individual untracked file size inlined into an uncommitted diff patch.
_MAX_UNTRACKED_PATCH_BYTES: int = 10 * 1024 * 1024

_ASYNC_TERMINAL_STATES: frozenset[str] = frozenset(
    {
        "done",
        "completed",
        "finished",
        "failed",
        "cancelled",
        "canceled",
        "abandoned",
        "exited",
        "timeout",
        "timed_out",
    }
)
_ASYNC_ACTIVE_STATES: frozenset[str] = frozenset(
    {
        "running",
        "pending",
        "queued",
        "waiting",
        "waiting_job",
        "active",
        "submitted",
        "in_progress",
    }
)

_DOSSIER_FILENAMES: frozenset[str] = frozenset({"dossier.md", "postmortem.md", "report.md"})
_SAFE_REF_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SHA256_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True)
class WorktreeGcReport:
    """Structured outcome returned by :func:`gc_terminal_worktrees`."""

    removed: tuple[str, ...] = ()
    skipped_active: tuple[str, ...] = ()
    archived_refs: dict[str, str] = field(default_factory=dict)
    patch_paths: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize this GC report to a JSON/YAML-compatible dictionary."""
        return {
            "removed": list(self.removed),
            "skipped_active": list(self.skipped_active),
            "archived_refs": dict(self.archived_refs),
            "patch_paths": list(self.patch_paths),
            "errors": list(self.errors),
            "dry_run": self.dry_run,
        }


@dataclass(frozen=True)
class LargeArtifactRecord:
    """Metadata index entry for a heavy artifact excluded from archive copy."""

    path: str
    source_path: str
    size_bytes: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this artifact record to a plain dictionary."""
        return {
            "path": self.path,
            "source_path": self.source_path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class CampaignArchiveReport:
    """Structured outcome returned by :func:`archive_campaign_workspace`."""

    campaign_name: str
    source_workspace: str
    dest_dir: str
    manifest_path: str
    copied_files: tuple[str, ...] = ()
    excluded_secret_files: tuple[str, ...] = ()
    large_artifact_index: tuple[LargeArtifactRecord, ...] = ()
    git_bundle_path: str | None = None
    bundled_refs: tuple[str, ...] = ()
    gc_report: WorktreeGcReport | None = None
    total_copied_bytes: int = 0
    errors: tuple[str, ...] = ()
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize this campaign archive report to a JSON/YAML-compatible dictionary."""
        return {
            "campaign_name": self.campaign_name,
            "source_workspace": self.source_workspace,
            "dest_dir": self.dest_dir,
            "manifest_path": self.manifest_path,
            "copied_files": list(self.copied_files),
            "excluded_secret_files": list(self.excluded_secret_files),
            "large_artifact_index": [item.to_dict() for item in self.large_artifact_index],
            "git_bundle_path": self.git_bundle_path,
            "bundled_refs": list(self.bundled_refs),
            "gc_summary": self.gc_report.to_dict() if self.gc_report is not None else None,
            "total_copied_bytes": self.total_copied_bytes,
            "errors": list(self.errors),
            "dry_run": self.dry_run,
        }


def _git_run(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "--no-optional-locks", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _git_stdout(cwd: Path, *args: str) -> str:
    if not cwd.is_dir():
        return ""
    done = _git_run(cwd, *args)
    return done.stdout.strip() if done.returncode == 0 else ""


def _sanitize_ref_component(value: str, *, fallback: str) -> str:
    cleaned = _SAFE_REF_RE.sub("-", value.strip())
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "-")
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip(".-")
    if cleaned.endswith(".lock"):
        cleaned = f"{cleaned[:-5]}-lock"
    return cleaned or fallback


def _safe_filename_stem(value: str, *, fallback: str) -> str:
    return _sanitize_ref_component(value, fallback=fallback)


def _is_within_dir(target: Path, parent: Path) -> bool:
    try:
        resolved_parent = parent.resolve()
        resolved_target = target.resolve()
    except OSError:
        return False
    return resolved_target != resolved_parent and resolved_target.is_relative_to(resolved_parent)


def _is_secret_filename(name: str) -> bool:
    lower = name.lower()
    if lower in SECRET_EXACT_FILENAMES:
        return True
    if lower.startswith(".env."):
        return True
    if Path(lower).suffix in SECRET_SUFFIXES:
        return True
    return bool(_SECRET_FILENAME_RE.search(lower))


def _is_large_artifact_path(path: Path, *, size_bytes: int | None = None) -> bool:
    name_lower = path.name.lower()
    if any(fnmatch.fnmatch(name_lower, pat) for pat in LARGE_ARTIFACT_PATTERNS):
        return True
    if size_bytes is None:
        try:
            size_bytes = path.stat().st_size
        except OSError:
            return False
    return size_bytes > MAX_INLINE_COPY_BYTES


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_SHA256_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _infer_repo_from_worktrees(worktrees_root: Path) -> Path | None:
    if not worktrees_root.is_dir():
        return None
    for child in sorted(worktrees_root.iterdir()):
        if not child.is_dir() or child.is_symlink():
            continue
        common = _git_stdout(child, "rev-parse", "--git-common-dir")
        if not common:
            continue
        common_path = Path(common)
        if not common_path.is_absolute():
            common_path = (child / common_path).resolve()
        else:
            common_path = common_path.resolve()
        if common_path.name == ".git" and common_path.parent.is_dir():
            return common_path.parent
    return None


def _resolve_campaign_context(
    workspace: Path,
    repo_path: str | Path | None,
    campaign_name: str,
) -> tuple[dict[str, Any], Path | None, str]:
    manifest = read_json(workspace / RUN_MANIFEST_FILENAME) or {}
    identity = manifest.get("identity") if isinstance(manifest.get("identity"), Mapping) else {}

    resolved_repo: Path | None = None
    if repo_path is not None and str(repo_path).strip():
        resolved_repo = Path(repo_path).resolve()
    else:
        for candidate in (
            identity.get("trtllm_repo_path"),
            manifest.get("repo_path"),
            manifest.get("trtllm_repo_path"),
        ):
            if isinstance(candidate, str) and candidate.strip():
                resolved_repo = Path(candidate.strip()).resolve()
                break
        if resolved_repo is None:
            resolved_repo = _infer_repo_from_worktrees(workspace / WORKTREES_DIRNAME)

    extra = manifest.get("extra") if isinstance(manifest.get("extra"), Mapping) else {}
    resolved_campaign = (
        campaign_name.strip()
        or str(manifest.get("campaign_name") or "").strip()
        or str(extra.get("campaign_name") or "").strip()
        or workspace.name
    )
    return manifest, resolved_repo, resolved_campaign


def _load_task_statuses(
    workspace: Path,
    graph_tasks: Sequence[Mapping[str, Any]] | None,
) -> tuple[list[tuple[str, str]], list[str]]:
    errors: list[str] = []
    entries: list[tuple[str, str]] = []
    seen: set[str] = set()

    raw_tasks: Sequence[Any]
    if graph_tasks is not None:
        raw_tasks = graph_tasks
    else:
        graph_path = workspace / GRAPH_FILENAME
        if not graph_path.is_file():
            return [], []
        try:
            loaded = yaml.safe_load(graph_path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            errors.append(f"failed to read {graph_path}: {exc}")
            return [], errors
        if not isinstance(loaded, Mapping):
            errors.append(f"invalid graph YAML in {graph_path}: expected mapping")
            return [], errors
        tasks_obj = loaded.get("tasks") or ()
        raw_tasks = tasks_obj if isinstance(tasks_obj, Sequence) else ()

    for item in raw_tasks:
        if isinstance(item, Mapping):
            tid = str(item.get("id") or "").strip()
            status = str(item.get("status") or "").strip().lower()
        else:
            tid = str(getattr(item, "id", "") or "").strip()
            status = str(getattr(item, "status", "") or "").strip().lower()
        if not tid or tid in seen:
            continue
        seen.add(tid)
        entries.append((tid, status))
    return entries, errors


def _has_active_async_job(workspace: Path, task_id: str) -> bool:
    """Return ``True`` if ``tasks/<task_id>/async_job.json`` points to an unfinished async job."""
    async_path = workspace / TASKS_DIRNAME / task_id / ASYNC_JOB_FILENAME
    if not async_path.exists():
        return False
    data = read_json(async_path)
    if data is None:
        # Fail-safe: unreadable or partially written async_job.json blocks GC.
        return True

    for done_key in ("done", "completed", "finished"):
        val = data.get(done_key)
        if val is True:
            return False

    state_raw = str(data.get("status") or data.get("state") or "").strip().lower()
    if state_raw in _ASYNC_TERMINAL_STATES:
        return False
    if state_raw in _ASYNC_ACTIVE_STATES:
        return True

    for rc_key in ("rc", "returncode", "exit_code"):
        if data.get(rc_key) is not None:
            return False

    if data.get("active") is False:
        return False

    meta = data.get("meta") if isinstance(data.get("meta"), Mapping) else {}
    job_id = str(data.get("job_id") or meta.get("job_id") or "").strip()
    spool = str(data.get("spool") or meta.get("spool") or meta.get("spool_dir") or "").strip()
    if job_id and spool:
        rc_file = Path(spool) / "done" / f"{job_id}.rc"
        if rc_file.is_file():
            return False
        return True
    if job_id:
        return True
    return True


def _compute_committed_patch(
    wt: Path,
    head_sha: str,
    *,
    manifest_base_sha: str,
    repo_head_sha: str,
    was_integrated: bool,
) -> str:
    """Compute a unified diff patch for commits on ``wt`` relative to its baseline or parent."""
    base_for_diff = ""

    if manifest_base_sha:
        mb = _git_stdout(wt, "merge-base", "HEAD", manifest_base_sha)
        if mb:
            if mb == head_sha:
                return ""
            base_for_diff = mb
    elif repo_head_sha:
        mb = _git_stdout(wt, "merge-base", "HEAD", repo_head_sha)
        if mb:
            if mb != head_sha:
                base_for_diff = mb
            elif was_integrated:
                base_for_diff = _git_stdout(wt, "rev-parse", "--verify", "HEAD~1")
            else:
                return ""

    if not base_for_diff:
        base_for_diff = _git_stdout(wt, "rev-parse", "--verify", "HEAD~1")
    if not base_for_diff or base_for_diff == head_sha:
        return ""

    done = _git_run(wt, "diff", "--binary", f"{base_for_diff}..HEAD")
    return done.stdout if done.returncode == 0 else ""


def _compute_uncommitted_patch(wt: Path) -> str:
    """Export tracked and untracked uncommitted edits in ``wt`` as a unified diff."""
    status_done = _git_run(wt, "status", "--porcelain")
    if status_done.returncode != 0 or not status_done.stdout.strip():
        return ""

    sections: list[str] = []
    tracked = _git_run(wt, "diff", "--binary", "HEAD")
    if tracked.returncode == 0 and tracked.stdout.strip():
        sections.append(tracked.stdout.rstrip("\n"))

    untracked_done = _git_run(wt, "ls-files", "--others", "--exclude-standard")
    if untracked_done.returncode == 0:
        for rel in sorted(
            line.strip() for line in untracked_done.stdout.splitlines() if line.strip()
        ):
            file_path = wt / rel
            if not file_path.is_file() or file_path.is_symlink():
                continue
            try:
                size_bytes = file_path.stat().st_size
            except OSError:
                continue
            if size_bytes > _MAX_UNTRACKED_PATCH_BYTES:
                sections.append(
                    f"# Skipped large untracked file (> {_MAX_UNTRACKED_PATCH_BYTES} B): "
                    f"{rel} ({size_bytes} bytes)"
                )
                continue
            diff_done = _git_run(wt, "diff", "--no-index", "--binary", "--", "/dev/null", rel)
            if diff_done.returncode in (0, 1) and diff_done.stdout.strip():
                sections.append(diff_done.stdout.rstrip("\n"))

    return ("\n\n".join(sections) + "\n") if sections else ""


def gc_terminal_worktrees(
    workspace: str | Path,
    repo_path: str | Path | None = None,
    *,
    graph_tasks: Sequence[Mapping[str, Any]] | None = None,
    campaign_name: str = "",
    dry_run: bool = False,
    task_ids: Collection[str] | None = None,
) -> WorktreeGcReport:
    """Safely archive commits/patches and remove worktrees for terminal tasks.

    Only tasks with status in ``("done", "failed", "abandoned")`` and no active
    ``tasks/<tid>/async_job.json`` are eligible for garbage collection. Before
    removing a worktree, its ``HEAD`` commit is pinned under
    ``refs/perf-opt-archive/<safe_campaign>/<tid>-<status>`` and committed plus
    uncommitted diffs are exported under ``<workspace>/archive/patches/``.
    """
    ws = Path(workspace).resolve()
    manifest, resolved_repo, resolved_campaign = _resolve_campaign_context(
        ws, repo_path, campaign_name
    )
    safe_campaign = _sanitize_ref_component(resolved_campaign, fallback="campaign")

    task_entries, errors = _load_task_statuses(ws, graph_tasks)
    if errors:
        return WorktreeGcReport(errors=tuple(errors), dry_run=dry_run)

    allowed_ids: set[str] | None = (
        {str(tid).strip() for tid in task_ids if str(tid).strip()} if task_ids is not None else None
    )

    worktrees_root = ws / WORKTREES_DIRNAME
    patches_dir = ws / ARCHIVE_DIRNAME / PATCHES_DIRNAME
    integrated_map = read_json(worktrees_root / INTEGRATED_FILENAME) or {}
    manifest_base_sha = str(manifest.get("base_commit") or "").strip()
    repo_is_git = (
        resolved_repo is not None
        and resolved_repo.is_dir()
        and bool(_git_stdout(resolved_repo, "rev-parse", "--git-dir"))
    )
    repo_head_sha = (
        _git_stdout(resolved_repo, "rev-parse", "HEAD")
        if repo_is_git and resolved_repo is not None
        else ""
    )

    removed: list[str] = []
    skipped_active: list[str] = []
    archived_refs: dict[str, str] = {}
    patch_paths: list[str] = []
    pruned_repos: set[Path] = set()

    for tid, status in task_entries:
        if allowed_ids is not None and tid not in allowed_ids:
            continue

        wt = worktrees_root / tid
        if not wt.exists() and not wt.is_symlink():
            continue
        if wt.is_symlink() or not _is_within_dir(wt, worktrees_root):
            errors.append(f"{tid}: refused to touch worktree path outside {worktrees_root}: {wt}")
            continue

        if status not in TERMINAL_TASK_STATUSES:
            skipped_active.append(tid)
            continue

        if _has_active_async_job(ws, tid):
            skipped_active.append(tid)
            continue

        safe_tid = _safe_filename_stem(tid, fallback="task")
        safe_status = _sanitize_ref_component(status, fallback="terminal")
        head_sha = _git_stdout(wt, "rev-parse", "HEAD")
        branch_name = _git_stdout(wt, "symbolic-ref", "--quiet", "--short", "HEAD")

        if not head_sha:
            if (wt / ".git").exists():
                errors.append(
                    f"{tid}: failed to read HEAD commit from worktree {wt}; skipped removal"
                )
                continue
            if not dry_run:
                shutil.rmtree(wt)
            removed.append(tid)
            continue

        target_repo = resolved_repo if repo_is_git else None
        if target_repo is None:
            common = _git_stdout(wt, "rev-parse", "--git-common-dir")
            if common:
                common_path = Path(common)
                if not common_path.is_absolute():
                    common_path = (wt / common_path).resolve()
                if common_path.name == ".git" and common_path.parent.is_dir():
                    target_repo = common_path.parent
        if target_repo is None:
            errors.append(
                f"{tid}: could not resolve target git repository for {wt}; skipped removal"
            )
            continue

        ref_name = f"{ARCHIVE_REF_PREFIX}/{safe_campaign}/{safe_tid}-{safe_status}"
        was_integrated = str(integrated_map.get(tid) or "").strip() == head_sha
        committed_patch = _compute_committed_patch(
            wt,
            head_sha,
            manifest_base_sha=manifest_base_sha,
            repo_head_sha=repo_head_sha,
            was_integrated=was_integrated,
        )
        uncommitted_patch = _compute_uncommitted_patch(wt)

        planned_patch = patches_dir / f"{safe_tid}.patch"
        planned_uncommitted = patches_dir / f"{safe_tid}.uncommitted.patch"

        if dry_run:
            archived_refs[tid] = ref_name
            if committed_patch:
                patch_paths.append(str(planned_patch))
            if uncommitted_patch:
                patch_paths.append(str(planned_uncommitted))
            removed.append(tid)
            continue

        with _repo_flock(target_repo):
            upd = _git_run(target_repo, "update-ref", ref_name, head_sha)
            if upd.returncode != 0:
                errors.append(
                    f"{tid}: failed to create archive ref {ref_name} -> {head_sha}: "
                    f"{upd.stderr.strip()}"
                )
                continue
            archived_refs[tid] = ref_name

            if committed_patch:
                write_text_atomic(planned_patch, committed_patch)
                patch_paths.append(str(planned_patch))
            if uncommitted_patch:
                write_text_atomic(planned_uncommitted, uncommitted_patch)
                patch_paths.append(str(planned_uncommitted))

            rm_done = _git_run(target_repo, "worktree", "remove", "--force", str(wt))
            if wt.exists():
                if _is_within_dir(wt, worktrees_root):
                    shutil.rmtree(wt)
                else:
                    errors.append(
                        f"{tid}: git worktree remove failed ({rm_done.stderr.strip()}) and "
                        f"fallback refused path {wt}"
                    )
                    continue

            current_repo_branch = _git_stdout(
                target_repo, "symbolic-ref", "--quiet", "--short", "HEAD"
            )
            candidate_branches: list[str] = []
            default_task_branch = f"{WORKTREE_BRANCH_PREFIX}/{tid}"
            candidate_branches.append(default_task_branch)
            if (
                branch_name
                and branch_name.startswith(f"{WORKTREE_BRANCH_PREFIX}/")
                and branch_name not in candidate_branches
            ):
                candidate_branches.append(branch_name)

            for local_branch in candidate_branches:
                if local_branch == current_repo_branch:
                    continue
                exists_done = _git_run(
                    target_repo,
                    "rev-parse",
                    "--verify",
                    "--quiet",
                    f"refs/heads/{local_branch}",
                )
                if exists_done.returncode == 0:
                    _git_run(target_repo, "branch", "-D", local_branch)

            pruned_repos.add(target_repo)
            removed.append(tid)

    if not dry_run and pruned_repos:
        for prune_repo in sorted(pruned_repos):
            with _repo_flock(prune_repo):
                _git_run(prune_repo, "worktree", "prune")

    return WorktreeGcReport(
        removed=tuple(removed),
        skipped_active=tuple(skipped_active),
        archived_refs=archived_refs,
        patch_paths=tuple(patch_paths),
        errors=tuple(errors),
        dry_run=dry_run,
    )


def _scan_workspace_exclusions(
    workspace: Path,
    *,
    dest_dir: Path,
) -> tuple[list[str], list[LargeArtifactRecord]]:
    """Walk ``workspace`` (skipping excluded runtime dirs) to catalog secrets and large files."""
    secret_paths: list[str] = []
    large_records: list[LargeArtifactRecord] = []

    resolved_ws = workspace.resolve()
    resolved_dest = dest_dir.resolve()

    for root_str, dirnames, filenames in os.walk(resolved_ws, topdown=True, followlinks=False):
        root_path = Path(root_str)
        rel_root = root_path.relative_to(resolved_ws)

        pruned_dirs: list[str] = []
        for dname in sorted(dirnames):
            child_dir = root_path / dname
            if child_dir.is_symlink():
                continue
            if rel_root == Path(".") and dname in EXCLUDED_TOP_LEVEL_DIRS:
                continue
            if child_dir.resolve() == resolved_dest:
                continue
            pruned_dirs.append(dname)
        dirnames[:] = pruned_dirs

        for fname in sorted(filenames):
            file_path = root_path / fname
            if file_path.is_symlink() or not file_path.is_file():
                continue
            rel_posix = file_path.relative_to(resolved_ws).as_posix()

            if _is_secret_filename(fname):
                secret_paths.append(rel_posix)
                continue

            if rel_root == Path(".") and fname in EXCLUDED_TOP_LEVEL_FILES:
                continue

            try:
                size_bytes = file_path.stat().st_size
            except OSError:
                continue

            if _is_large_artifact_path(file_path, size_bytes=size_bytes):
                try:
                    digest = _sha256_file(file_path)
                except OSError:
                    digest = ""
                large_records.append(
                    LargeArtifactRecord(
                        path=rel_posix,
                        source_path=str(file_path),
                        size_bytes=size_bytes,
                        sha256=digest,
                    )
                )

    secret_paths.sort()
    large_records.sort(key=lambda r: r.path)
    return secret_paths, large_records


def _collect_copy_plan(
    workspace: Path,
    *,
    dest_dir: Path,
    planned_gc_patches: Sequence[str] = (),
) -> list[tuple[Path | None, Path, int]]:
    """Build deterministic ``(src_path, dest_rel_path, byte_size)`` copy list."""
    plan: list[tuple[Path | None, Path, int]] = []
    seen_dests: set[str] = set()
    resolved_dest = dest_dir.resolve()

    def _add_file(src: Path, dest_rel: Path) -> None:
        if src.is_symlink() or not src.is_file():
            return
        if _is_secret_filename(src.name):
            return
        try:
            size_bytes = src.stat().st_size
        except OSError:
            return
        if _is_large_artifact_path(src, size_bytes=size_bytes):
            return
        key = dest_rel.as_posix()
        if key in seen_dests:
            return
        seen_dests.add(key)
        plan.append((src, dest_rel, size_bytes))

    # 1. Top-level core files
    for fname in TOP_LEVEL_CORE_FILES:
        src = workspace / fname
        if src.is_file():
            _add_file(src, Path(fname))

    # 2. Blackboard lightweight files
    bb_root = workspace / BLACKBOARD_DIRNAME
    if bb_root.is_dir() and not bb_root.is_symlink():
        for fpath in sorted(bb_root.rglob("*")):
            if not fpath.is_file() or fpath.is_symlink():
                continue
            if fpath.suffix.lower() not in LIGHTWEIGHT_TEXT_SUFFIXES:
                continue
            _add_file(fpath, Path(BLACKBOARD_DIRNAME) / fpath.relative_to(bb_root))

    # 3. Ops memory lightweight files (when present)
    ops_root = workspace / OPS_MEMORY_DIRNAME
    if ops_root.is_dir() and not ops_root.is_symlink():
        for fpath in sorted(ops_root.rglob("*")):
            if not fpath.is_file() or fpath.is_symlink():
                continue
            if fpath.suffix.lower() not in LIGHTWEIGHT_TEXT_SUFFIXES:
                continue
            _add_file(fpath, Path(OPS_MEMORY_DIRNAME) / fpath.relative_to(ops_root))

    # 4. Sanitized receipts (*.json / *.yaml / *.yml)
    receipts_root = workspace / RECEIPTS_DIRNAME
    if receipts_root.is_dir() and not receipts_root.is_symlink():
        for fpath in sorted(receipts_root.rglob("*")):
            if not fpath.is_file() or fpath.is_symlink():
                continue
            if fpath.suffix.lower() not in {".json", ".yaml", ".yml"}:
                continue
            _add_file(fpath, Path(RECEIPTS_DIRNAME) / fpath.relative_to(receipts_root))

    # 5. Task dossiers, postmortems, reports, and task-level *.receipt.yaml
    tasks_root = workspace / TASKS_DIRNAME
    if tasks_root.is_dir() and not tasks_root.is_symlink():
        for task_dir in sorted(tasks_root.iterdir()):
            if not task_dir.is_dir() or task_dir.is_symlink():
                continue
            tid = task_dir.name
            safe_tid = _safe_filename_stem(tid, fallback="task")
            dossier_files: list[Path] = []
            other_docs: list[Path] = []
            for fpath in sorted(task_dir.rglob("*")):
                if not fpath.is_file() or fpath.is_symlink():
                    continue
                if fpath.resolve().is_relative_to(resolved_dest):
                    continue
                lower_name = fpath.name.lower()
                if lower_name == "dossier.md":
                    dossier_files.append(fpath)
                elif (
                    lower_name in _DOSSIER_FILENAMES
                    or lower_name.endswith(".receipt.yaml")
                    or lower_name.endswith(".receipt.yml")
                ):
                    other_docs.append(fpath)

            # Prefer <task_id>/dossier.md as primary dossiers/<task_id>.md
            dossier_files.sort(key=lambda p: (len(p.relative_to(task_dir).parts), p.as_posix()))
            primary_used = False
            for fpath in dossier_files:
                if not primary_used:
                    _add_file(fpath, Path(DOSSIERS_DIRNAME) / f"{safe_tid}.md")
                    primary_used = True
                else:
                    _add_file(
                        fpath,
                        Path(DOSSIERS_DIRNAME) / safe_tid / fpath.relative_to(task_dir),
                    )

            for fpath in other_docs:
                rel_in_task = fpath.relative_to(task_dir)
                lower_name = fpath.name.lower()
                if len(rel_in_task.parts) == 1 and lower_name in {"postmortem.md", "report.md"}:
                    _add_file(fpath, Path(DOSSIERS_DIRNAME) / f"{safe_tid}.{lower_name}")
                else:
                    _add_file(fpath, Path(DOSSIERS_DIRNAME) / safe_tid / rel_in_task)

    # 6. Exported worktree patches
    patches_root = workspace / ARCHIVE_DIRNAME / PATCHES_DIRNAME
    if patches_root.is_dir() and not patches_root.is_symlink():
        for fpath in sorted(patches_root.glob("*.patch")):
            _add_file(fpath, Path(PATCHES_DIRNAME) / fpath.name)

    # Include planned dry-run patches that would be generated by GC
    for planned in planned_gc_patches:
        p = Path(planned)
        dest_rel = Path(PATCHES_DIRNAME) / p.name
        key = dest_rel.as_posix()
        if key not in seen_dests:
            seen_dests.add(key)
            plan.append((None, dest_rel, 0))

    plan.sort(key=lambda item: item[1].as_posix())
    return plan


def archive_campaign_workspace(
    workspace: str | Path,
    dest_dir: str | Path,
    *,
    repo_path: str | Path | None = None,
    run_gc_first: bool = True,
    include_git_bundle: bool = True,
    dry_run: bool = False,
) -> CampaignArchiveReport:
    """Package lightweight campaign assets and git refs into ``dest_dir``.

    Excludes worktrees, runtime control directories, secret/key material, and heavy
    profiling artifacts (which are instead indexed with size and SHA-256 in
    ``manifest.yaml``). When ``include_git_bundle`` is enabled, creates an offline
    ``git-refs.bundle`` containing this campaign's ``refs/perf-opt-archive/<campaign>/*``
    refs and current integration ``HEAD``.
    """
    ws = Path(workspace).resolve()
    dest = Path(dest_dir).resolve()
    errors: list[str] = []

    if not ws.is_dir():
        return CampaignArchiveReport(
            campaign_name=ws.name,
            source_workspace=str(ws),
            dest_dir=str(dest),
            manifest_path=str(dest / ARCHIVE_MANIFEST_FILENAME),
            errors=(f"workspace directory does not exist: {ws}",),
            dry_run=dry_run,
        )

    run_manifest, resolved_repo, campaign_name = _resolve_campaign_context(ws, repo_path, "")
    safe_campaign = _sanitize_ref_component(campaign_name, fallback="campaign")

    gc_report: WorktreeGcReport | None = None
    if run_gc_first:
        gc_report = gc_terminal_worktrees(
            ws,
            repo_path=resolved_repo,
            campaign_name=campaign_name,
            dry_run=dry_run,
        )
        errors.extend(gc_report.errors)

    excluded_secrets, large_artifacts = _scan_workspace_exclusions(ws, dest_dir=dest)
    planned_gc_patches = gc_report.patch_paths if (dry_run and gc_report is not None) else ()
    copy_plan = _collect_copy_plan(ws, dest_dir=dest, planned_gc_patches=planned_gc_patches)

    copied_rel_paths: list[str] = []
    total_copied_bytes = 0

    if not dry_run:
        dest.mkdir(parents=True, exist_ok=True)
        for src_path, dest_rel, size_bytes in copy_plan:
            if src_path is None:
                continue
            target = dest / dest_rel
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                if src_path.resolve() != target.resolve():
                    shutil.copy2(src_path, target)
            except OSError as exc:
                errors.append(f"failed to copy {src_path} -> {target}: {exc}")
                continue
            copied_rel_paths.append(dest_rel.as_posix())
            total_copied_bytes += size_bytes
    else:
        for _src_path, dest_rel, size_bytes in copy_plan:
            copied_rel_paths.append(dest_rel.as_posix())
            total_copied_bytes += size_bytes

    # Git refs bundle (archive refs for this campaign + current integration HEAD)
    repo_is_git = (
        resolved_repo is not None
        and resolved_repo.is_dir()
        and bool(_git_stdout(resolved_repo, "rev-parse", "--git-dir"))
    )
    final_head = (
        _git_stdout(resolved_repo, "rev-parse", "HEAD")
        if repo_is_git and resolved_repo is not None
        else ""
    )

    bundled_refs: list[str] = []
    git_bundle_path: str | None = None
    if include_git_bundle and repo_is_git and resolved_repo is not None:
        ref_namespace = f"{ARCHIVE_REF_PREFIX}/{safe_campaign}"
        existing_refs_raw = _git_stdout(
            resolved_repo,
            "for-each-ref",
            "--format=%(refname)",
            ref_namespace,
        )
        ref_list = [r.strip() for r in existing_refs_raw.splitlines() if r.strip()]
        if dry_run and gc_report is not None:
            for planned_ref in gc_report.archived_refs.values():
                if planned_ref not in ref_list:
                    ref_list.append(planned_ref)
        ref_list.sort()
        bundle_targets = list(ref_list)
        if final_head:
            bundle_targets.append("HEAD")

        if bundle_targets:
            bundle_file = dest / GIT_BUNDLE_FILENAME
            if dry_run:
                git_bundle_path = str(bundle_file)
                bundled_refs = bundle_targets
            else:
                bundle_done = _git_run(
                    resolved_repo,
                    "bundle",
                    "create",
                    str(bundle_file),
                    *bundle_targets,
                )
                if bundle_done.returncode == 0 and bundle_file.is_file():
                    git_bundle_path = str(bundle_file)
                    bundled_refs = bundle_targets
                else:
                    errors.append(
                        f"git bundle create failed: "
                        f"{(bundle_done.stderr or bundle_done.stdout).strip()}"
                    )

    store = BlackboardStore(ws)
    frontier_version = store.load_frontier().version if store.frontier_path.is_file() else 0
    ledger = store.load_ledger()
    ledger_items = len(ledger.get("items") or ())

    manifest_path = dest / ARCHIVE_MANIFEST_FILENAME
    manifest_payload: dict[str, Any] = {
        "campaign_name": campaign_name,
        "archived_at": utc_now(),
        "source_workspace": str(ws),
        "repo_path": str(resolved_repo) if resolved_repo is not None else "",
        "scenario_sha1": str(run_manifest.get("scenario_sha1") or ""),
        "base_commit": str(run_manifest.get("base_commit") or ""),
        "final_head": final_head,
        "frontier_version": frontier_version,
        "ledger_items": ledger_items,
        "gc_summary": gc_report.to_dict() if gc_report is not None else None,
        "excluded_secret_files": excluded_secrets,
        "large_artifact_index": [item.to_dict() for item in large_artifacts],
        "git_bundle": GIT_BUNDLE_FILENAME if git_bundle_path is not None else None,
        "bundled_refs": bundled_refs,
        "copied_files": copied_rel_paths,
        "total_copied_bytes": total_copied_bytes,
    }
    if not dry_run:
        write_text_atomic(
            manifest_path,
            yaml.safe_dump(manifest_payload, sort_keys=False, allow_unicode=True),
        )

    return CampaignArchiveReport(
        campaign_name=campaign_name,
        source_workspace=str(ws),
        dest_dir=str(dest),
        manifest_path=str(manifest_path),
        copied_files=tuple(copied_rel_paths),
        excluded_secret_files=tuple(excluded_secrets),
        large_artifact_index=tuple(large_artifacts),
        git_bundle_path=git_bundle_path,
        bundled_refs=tuple(bundled_refs),
        gc_report=gc_report,
        total_copied_bytes=total_copied_bytes,
        errors=tuple(errors),
        dry_run=dry_run,
    )


__all__ = [
    "ACTIVE_TASK_STATUSES",
    "ARCHIVE_DIRNAME",
    "ARCHIVE_MANIFEST_FILENAME",
    "ARCHIVE_REF_PREFIX",
    "CampaignArchiveReport",
    "DOSSIERS_DIRNAME",
    "EXCLUDED_TOP_LEVEL_DIRS",
    "EXCLUDED_TOP_LEVEL_FILES",
    "GIT_BUNDLE_FILENAME",
    "LARGE_ARTIFACT_PATTERNS",
    "LargeArtifactRecord",
    "MAX_INLINE_COPY_BYTES",
    "OPS_MEMORY_DIRNAME",
    "PATCHES_DIRNAME",
    "SECRET_EXACT_FILENAMES",
    "SECRET_SUFFIXES",
    "TERMINAL_TASK_STATUSES",
    "TOP_LEVEL_CORE_FILES",
    "WORKTREE_BRANCH_PREFIX",
    "WorktreeGcReport",
    "archive_campaign_workspace",
    "gc_terminal_worktrees",
]
