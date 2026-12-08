# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Static engineering-debt hygiene gate (30s CPU pre-GPU checks)."""

from __future__ import annotations

import ast
import fnmatch
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Collection, Literal, Mapping, Sequence

import yaml

Severity = Literal["error", "warning", "info"]

DEFAULT_HOT_PATH_FUNCTIONS: tuple[str, ...] = (
    "forward",
    "step",
    "_forward_step",
    "prepare_inputs",
    "_step",
    "execute_model",
    "decode_step",
    "prefill_step",
    "sample",
)

DEFAULT_DEAD_CODE_ALLOWLIST_DECORATORS: tuple[str, ...] = (
    "register",
    "fixture",
    "overload",
    "property",
    "abstractmethod",
    "staticmethod",
    "classmethod",
    "jit",
    "kernel",
    "custom_op",
)

SANDBOX_PLACEHOLDER_NAMES: tuple[str, ...] = (
    ".mcp.json",
    ".DS_Store",
)
SANDBOX_PLACEHOLDER_DIRS: tuple[str, ...] = (
    ".claude",
    ".cc-writes",
    ".devin",
)
SANDBOX_PLACEHOLDER_SUFFIXES: tuple[str, ...] = (
    ".orig",
    ".rej",
)

_TEMP_TOGGLE_RE = re.compile(
    r"(?:^|_)(?:TMP|TEMP|AB|TOGGLE|EXP|EXPERIMENTAL|DEBUG_AB)(?:_|$)",
    re.IGNORECASE,
)

_HARDCODED_DEBUG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "hardcoded scratch/workspace path",
        re.compile(
            r"(?:/home/(?:[A-Za-z0-9_.-]+/(?:worktrees|workspace|tmp|scratch)"
            r"|[A-Za-z0-9_.-]+\.[A-Za-z0-9_.-]+)/|/Users/[A-Za-z0-9_.-]+/)"
        ),
    ),
    (
        "debug marker comment",
        re.compile(
            r"#\s*(?:DEBUG|HACK\s*:\s*temp|XXX\s*:\s*remove|TODO\s*\(\s*debug\s*\))", re.IGNORECASE
        ),
    ),
    (
        "interactive debugger call",
        re.compile(r"\b(?:breakpoint\s*\(|pdb\.set_trace\s*\(|ipdb\.set_trace\s*\()"),
    ),
)

_NON_SOURCE_DATA_SUFFIXES: tuple[str, ...] = (
    ".json",
    ".jsonl",
    ".yaml",
    ".yml",
    ".csv",
    ".tsv",
    ".log",
    ".txt",
    ".md",
    ".toml",
    ".ini",
    ".cfg",
)

_TEMP_PATH_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "tmp_path",
        "tmpdir",
        "tmp_dir",
        "temp_dir",
        "tempdir",
        "tmp_file",
        "tempfile",
    }
)

_GIT_TIMEOUT_S = 15


@dataclass(frozen=True)
class HygieneViolation:
    """One structured finding emitted by the static hygiene gate."""

    rule: str
    severity: Severity
    path: str
    line: int | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this violation to a plain mapping."""
        return {
            "rule": self.rule,
            "severity": self.severity,
            "path": self.path,
            "line": self.line,
            "detail": self.detail,
        }

    def render(self) -> str:
        """Render a concise single-line summary."""
        loc = f"{self.path}:{self.line}" if self.line is not None else self.path
        return f"[{self.severity.upper()}] {self.rule} ({loc}): {self.detail}"


@dataclass(frozen=True)
class DriftReport:
    """Gate 0 upstream drift check result against ``base_ref``."""

    base_ref: str
    merge_base: str | None
    base_head: str | None
    drifted_paths: tuple[str, ...] = ()
    conflict_risk_paths: tuple[str, ...] = ()
    ahead_commits_on_base: int = 0
    error: str = ""

    @property
    def has_conflict_risk(self) -> bool:
        """Whether any touched path also changed upstream since the merge base."""
        return bool(self.conflict_risk_paths)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this drift report to a plain mapping."""
        return {
            "base_ref": self.base_ref,
            "merge_base": self.merge_base,
            "base_head": self.base_head,
            "drifted_paths": list(self.drifted_paths),
            "conflict_risk_paths": list(self.conflict_risk_paths),
            "ahead_commits_on_base": self.ahead_commits_on_base,
            "error": self.error,
        }


@dataclass(frozen=True)
class SiblingKernelMatch:
    """One sibling-file pattern match for challenger cross-kernel bug sweeps."""

    path: str
    line: int
    pattern: str
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this match to a plain mapping."""
        return {
            "path": self.path,
            "line": self.line,
            "pattern": self.pattern,
            "snippet": self.snippet,
        }


@dataclass(frozen=True)
class HygieneReport:
    """Aggregate result of :func:`run_static_hygiene_gate`."""

    passed: bool
    violations: tuple[HygieneViolation, ...] = ()
    approval_required_paths: tuple[str, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)
    drift: DriftReport | None = None
    sibling_hints: tuple[SiblingKernelMatch, ...] = ()

    @property
    def requires_human_approval(self) -> bool:
        """Whether any touched path requires Gate H2 human authorization."""
        return bool(self.approval_required_paths)

    @property
    def auto_land_allowed(self) -> bool:
        """Whether the change passed hygiene with no Gate H2 approval requirement."""
        return self.passed and not self.approval_required_paths

    def to_dict(self) -> dict[str, Any]:
        """Serialize this report to a plain mapping."""
        return {
            "passed": self.passed,
            "requires_human_approval": self.requires_human_approval,
            "auto_land_allowed": self.auto_land_allowed,
            "violations": [v.to_dict() for v in self.violations],
            "approval_required_paths": list(self.approval_required_paths),
            "metrics": dict(self.metrics),
            "drift": self.drift.to_dict() if self.drift is not None else None,
            "sibling_hints": [m.to_dict() for m in self.sibling_hints],
        }


def _git(
    repo: str | Path,
    *args: str,
    timeout: float | None = _GIT_TIMEOUT_S,
) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", "--no-optional-locks", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _git_output(repo: str | Path, *args: str) -> str | None:
    done = _git(repo, *args)
    if done is None or done.returncode != 0:
        return None
    return done.stdout


def _normalize_rel_path(path: str) -> str:
    cleaned = path.replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def _is_test_file(rel_path: str) -> bool:
    norm = _normalize_rel_path(rel_path)
    name = Path(norm).name
    if not name.endswith(".py"):
        return False
    if name.startswith("test_") or name.endswith("_test.py"):
        return True
    parts = norm.split("/")
    return "tests" in parts[:-1] and name != "__init__.py" and name != "conftest.py"


def _is_placeholder_path(rel_path: str) -> bool:
    norm = _normalize_rel_path(rel_path)
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return False
    filename = parts[-1]
    if filename in SANDBOX_PLACEHOLDER_NAMES:
        return True
    if any(filename.endswith(suffix) for suffix in SANDBOX_PLACEHOLDER_SUFFIXES):
        return True
    return any(part in SANDBOX_PLACEHOLDER_DIRS for part in parts[:-1])


def _match_boundary_pattern(rel_path: str, pattern: str) -> int:
    """Return match specificity (>0) if ``rel_path`` matches ``pattern``, else 0."""
    norm_path = _normalize_rel_path(rel_path)
    raw_pat = pattern.replace("\\", "/").strip()
    while raw_pat.startswith("./"):
        raw_pat = raw_pat[2:]
    raw_pat = raw_pat.lstrip("/")
    if not raw_pat:
        return 0

    if any(ch in raw_pat for ch in ("*", "?", "[")):
        if fnmatch.fnmatch(norm_path, raw_pat):
            literal_chars = sum(1 for ch in raw_pat if ch not in "*?[]")
            return max(1, literal_chars)
        return 0

    if raw_pat.endswith("/"):
        if norm_path.startswith(raw_pat):
            return len(raw_pat)
        return 0

    if norm_path == raw_pat or norm_path.startswith(raw_pat + "/"):
        return len(raw_pat) + 1
    return 0


def _best_pattern_match(rel_path: str, patterns: Sequence[str]) -> tuple[int, str]:
    best_score = 0
    best_pat = ""
    for pat in patterns:
        score = _match_boundary_pattern(rel_path, pat)
        if score > best_score:
            best_score = score
            best_pat = pat
    return best_score, best_pat


def check_upstream_drift(
    repo_path: str | Path,
    base_ref: str,
    touched_paths: Sequence[str] | None = None,
    *,
    head_ref: str = "HEAD",
) -> DriftReport:
    """Check whether ``base_ref`` has moved ahead on paths touched by ``head_ref``."""
    repo = Path(repo_path)
    base_head_raw = _git_output(repo, "rev-parse", "--verify", "--quiet", f"{base_ref}^{{commit}}")
    if base_head_raw is None or not base_head_raw.strip():
        return DriftReport(
            base_ref=base_ref,
            merge_base=None,
            base_head=None,
            error=f"base_ref {base_ref!r} could not be resolved in {repo}",
        )
    base_head = base_head_raw.strip()

    merge_base_raw = _git_output(repo, "merge-base", head_ref, base_ref)
    if merge_base_raw is None or not merge_base_raw.strip():
        return DriftReport(
            base_ref=base_ref,
            merge_base=None,
            base_head=base_head,
            error=f"could not determine merge-base between {head_ref!r} and {base_ref!r}",
        )
    merge_base = merge_base_raw.strip()

    ahead_raw = _git_output(repo, "rev-list", "--count", f"{merge_base}..{base_ref}")
    ahead_count = int(ahead_raw.strip()) if ahead_raw and ahead_raw.strip().isdigit() else 0

    drifted_raw = _git_output(repo, "diff", "--name-only", f"{merge_base}..{base_ref}") or ""
    drifted_set = {_normalize_rel_path(line) for line in drifted_raw.splitlines() if line.strip()}

    if touched_paths is None:
        branch_diff = _git_output(repo, "diff", "--name-only", f"{merge_base}..{head_ref}") or ""
        worktree_diff = _git_output(repo, "diff", "--name-only", head_ref) or ""
        touched_set = {
            _normalize_rel_path(line)
            for line in (*branch_diff.splitlines(), *worktree_diff.splitlines())
            if line.strip()
        }
    else:
        touched_set = {_normalize_rel_path(p) for p in touched_paths if p.strip()}

    conflict_risk = sorted(drifted_set & touched_set)
    return DriftReport(
        base_ref=base_ref,
        merge_base=merge_base,
        base_head=base_head,
        drifted_paths=tuple(sorted(drifted_set)),
        conflict_risk_paths=tuple(conflict_risk),
        ahead_commits_on_base=ahead_count,
    )


def find_sibling_kernel_patterns(
    repo_path: str | Path,
    pattern_hints: Sequence[str],
    exclude_files: Sequence[str] = (),
    *,
    search_dirs: Sequence[str] | None = None,
    extensions: Sequence[str] = (".py", ".cu", ".cuh", ".cpp", ".h", ".hpp"),
) -> list[SiblingKernelMatch]:
    """Find sibling files matching ``pattern_hints`` for cross-kernel bug sweeps."""
    repo = Path(repo_path)
    if not pattern_hints or not repo.exists():
        return []

    excluded = {_normalize_rel_path(p) for p in exclude_files if p.strip()}
    compiled: list[tuple[str, re.Pattern[str]]] = []
    for hint in pattern_hints:
        if not hint:
            continue
        try:
            compiled.append((hint, re.compile(hint)))
        except re.error:
            compiled.append((hint, re.compile(re.escape(hint))))
    if not compiled:
        return []

    target_dirs: list[Path] = []
    if search_dirs is not None:
        for rel_dir in search_dirs:
            cand = repo / _normalize_rel_path(rel_dir)
            if cand.is_dir():
                target_dirs.append(cand)
    elif excluded:
        seen_dirs: set[Path] = set()
        for rel in sorted(excluded):
            parent = (repo / rel).parent
            if parent.is_dir() and parent not in seen_dirs:
                seen_dirs.add(parent)
                target_dirs.append(parent)
    else:
        target_dirs.append(repo)

    ext_set = {e.lower() for e in extensions}
    matches: list[SiblingKernelMatch] = []
    seen_files: set[Path] = set()

    for directory in target_dirs:
        if not directory.is_dir():
            continue
        for entry in sorted(directory.iterdir()):
            if not entry.is_file() or entry.is_symlink():
                continue
            if entry in seen_files:
                continue
            seen_files.add(entry)
            if ext_set and entry.suffix.lower() not in ext_set:
                continue
            try:
                rel_posix = entry.relative_to(repo).as_posix()
            except ValueError:
                rel_posix = entry.name
            if rel_posix in excluded:
                continue
            try:
                text = entry.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for lineno, line in enumerate(text.splitlines(), start=1):
                for hint, regex in compiled:
                    if regex.search(line):
                        matches.append(
                            SiblingKernelMatch(
                                path=rel_posix,
                                line=lineno,
                                pattern=hint,
                                snippet=line.strip()[:200],
                            )
                        )
    return matches


def _parse_unified_diff_added_lines(diff_text: str) -> dict[str, dict[int, str]]:
    """Parse ``git diff -U0`` output into ``{rel_path: {lineno: text}}``."""
    added: dict[str, dict[int, str]] = {}
    current_path: str | None = None
    current_line = 0
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")

    for raw_line in diff_text.splitlines():
        if raw_line.startswith("+++ "):
            target = raw_line[4:].strip()
            if target == "/dev/null":
                current_path = None
            else:
                if target.startswith("b/"):
                    target = target[2:]
                current_path = _normalize_rel_path(target)
                added.setdefault(current_path, {})
            continue
        if raw_line.startswith("@@ "):
            match = hunk_re.match(raw_line)
            if match and current_path is not None:
                current_line = int(match.group(1))
            continue
        if current_path is None:
            continue
        if raw_line.startswith("+") and not raw_line.startswith("+++"):
            added[current_path][current_line] = raw_line[1:]
            current_line += 1
        elif not raw_line.startswith("-") and not raw_line.startswith("\\"):
            current_line += 1
    return added


def _collect_git_context(
    repo: Path,
    base_ref: str | None,
    head_ref: str,
    explicit_touched: Sequence[str] | None,
) -> tuple[
    bool,
    str | None,
    list[str],
    dict[str, dict[int, str]],
    dict[str, str],
    set[str],
]:
    """Gather git diff, added lines, base contents, and added symlinks if ``repo`` is a git repo."""
    is_git = _git_output(repo, "rev-parse", "--is-inside-work-tree")
    if is_git is None or is_git.strip() != "true":
        paths = [_normalize_rel_path(p) for p in (explicit_touched or ()) if p.strip()]
        return False, None, sorted(set(paths)), {}, {}, set()

    compare_base: str | None = None
    if base_ref:
        mb = _git_output(repo, "merge-base", head_ref, base_ref)
        if mb and mb.strip():
            compare_base = mb.strip()
        else:
            resolved = _git_output(
                repo, "rev-parse", "--verify", "--quiet", f"{base_ref}^{{commit}}"
            )
            if resolved and resolved.strip():
                compare_base = resolved.strip()

    added_lines: dict[str, dict[int, str]] = {}
    touched: set[str] = set()
    added_symlinks: set[str] = set()

    if compare_base is not None:
        diff_out = (
            _git_output(repo, "diff", "--no-renames", "-U0", f"{compare_base}..{head_ref}") or ""
        )
        added_lines.update(_parse_unified_diff_added_lines(diff_out))
        raw_out = (
            _git_output(repo, "diff", "--no-renames", "--raw", f"{compare_base}..{head_ref}") or ""
        )
        for line in raw_out.splitlines():
            if not line.startswith(":") or "\t" not in line:
                continue
            meta, rel = line.split("\t", 1)
            rel_norm = _normalize_rel_path(rel)
            modes = meta.split()
            status = modes[4] if len(modes) >= 5 else ""
            if status != "D":
                touched.add(rel_norm)
            if len(modes) >= 2 and modes[1] == "120000" and modes[0] != ":120000":
                added_symlinks.add(rel_norm)

    wt_diff = _git_output(repo, "diff", "--no-renames", "-U0", head_ref) or ""
    for path_key, line_map in _parse_unified_diff_added_lines(wt_diff).items():
        added_lines.setdefault(path_key, {}).update(line_map)
        touched.add(path_key)

    untracked_out = _git_output(repo, "ls-files", "--others", "--exclude-standard") or ""
    for line in untracked_out.splitlines():
        rel_norm = _normalize_rel_path(line)
        if rel_norm:
            touched.add(rel_norm)

    if explicit_touched is not None:
        touched = {_normalize_rel_path(p) for p in explicit_touched if p.strip()}

    base_contents: dict[str, str] = {}
    if compare_base is not None:
        for rel_path in sorted(touched):
            if rel_path.endswith(".py"):
                base_blob = _git_output(repo, "show", f"{compare_base}:{rel_path}")
                if base_blob is not None:
                    base_contents[rel_path] = base_blob

    return True, compare_base, sorted(touched), added_lines, base_contents, added_symlinks


def _email_from_trailer(value: str) -> str:
    stripped = value.strip()
    if "<" in stripped and stripped.endswith(">"):
        return stripped.rsplit("<", 1)[1][:-1].strip()
    return ""


def _check_commit_hygiene(
    repo: Path,
    rev_range: str,
    *,
    require_signoff: bool,
    allow_co_authors: bool,
) -> list[HygieneViolation]:
    fmt = (
        "%x1e%H%x1f%ae%x1f%s"
        "%x1f%(trailers:key=Signed-off-by,valueonly,separator=%x1d)"
        "%x1f%(trailers:key=Co-authored-by,valueonly,separator=%x1d)%x1f"
    )
    out = _git(repo, "log", "--no-merges", "--raw", "--no-renames", f"--format={fmt}", rev_range)
    if out is None or out.returncode != 0:
        return []

    violations: list[HygieneViolation] = []
    for record in out.stdout.split("\x1e"):
        if not record.strip():
            continue
        fields = record.split("\x1f")
        if len(fields) < 6:
            continue
        sha, author_email, subject, signoffs, coauthors, raw = fields[:6]
        short_sha = sha[:10]

        if require_signoff:
            signed = [s for s in signoffs.split("\x1d") if s.strip()]
            if not signed:
                violations.append(
                    HygieneViolation(
                        rule="commit_missing_signoff",
                        severity="error",
                        path=f"commit:{short_sha}",
                        line=None,
                        detail=f"Commit {short_sha} ({subject[:60]}) is missing Signed-off-by trailer.",
                    )
                )
            elif not any(
                _email_from_trailer(v).lower() == author_email.strip().lower() for v in signed
            ):
                violations.append(
                    HygieneViolation(
                        rule="commit_signoff_mismatch",
                        severity="error",
                        path=f"commit:{short_sha}",
                        line=None,
                        detail=(
                            f"Commit {short_sha} Signed-off-by does not match author email <{author_email}>."
                        ),
                    )
                )

        if not allow_co_authors and any(c.strip() for c in coauthors.split("\x1d")):
            violations.append(
                HygieneViolation(
                    rule="commit_co_authored_by",
                    severity="error",
                    path=f"commit:{short_sha}",
                    line=None,
                    detail=f"Commit {short_sha} ({subject[:60]}) contains forbidden Co-authored-by trailer.",
                )
            )

        for line in raw.splitlines():
            if not line.startswith(":") or "\t" not in line:
                continue
            meta, path = line.split("\t", 1)
            rel_norm = _normalize_rel_path(path)
            modes = meta.split()
            if len(modes) >= 2 and modes[1] == "120000" and modes[0] != ":120000":
                violations.append(
                    HygieneViolation(
                        rule="commit_added_symlink",
                        severity="error",
                        path=rel_norm,
                        line=None,
                        detail=f"Commit {short_sha} adds a symlink: {rel_norm}",
                    )
                )
            if _is_placeholder_path(rel_norm) and not (len(modes) >= 2 and modes[1] == "000000"):
                violations.append(
                    HygieneViolation(
                        rule="sandbox_placeholder_file",
                        severity="error",
                        path=rel_norm,
                        line=None,
                        detail=f"Commit {short_sha} adds a sandbox placeholder file: {rel_norm}",
                    )
                )
    return violations


def _extract_os_import_aliases(tree: ast.AST) -> tuple[set[str], set[str], set[str]]:
    """Return ``(os_aliases, environ_aliases, getenv_aliases)`` imported in ``tree``."""
    os_aliases: set[str] = {"os"}
    environ_aliases: set[str] = set()
    getenv_aliases: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os":
                    os_aliases.add(alias.asname or "os")
        elif isinstance(node, ast.ImportFrom) and node.module == "os":
            for alias in node.names:
                local_name = alias.asname or alias.name
                if alias.name == "environ":
                    environ_aliases.add(local_name)
                elif alias.name == "getenv":
                    getenv_aliases.add(local_name)
    return os_aliases, environ_aliases, getenv_aliases


def _is_environ_expr(
    node: ast.AST,
    os_aliases: set[str],
    environ_aliases: set[str],
) -> bool:
    if isinstance(node, ast.Name) and node.id in environ_aliases:
        return True
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id in os_aliases
    )


def _str_constant(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


@dataclass(frozen=True)
class _EnvAccess:
    env_name: str | None
    line: int
    enclosing_functions: tuple[str, ...]


class _EnvAccessVisitor(ast.NodeVisitor):
    def __init__(
        self,
        os_aliases: set[str],
        environ_aliases: set[str],
        getenv_aliases: set[str],
    ) -> None:
        self._os_aliases = os_aliases
        self._environ_aliases = environ_aliases
        self._getenv_aliases = getenv_aliases
        self._func_stack: list[str] = []
        self.accesses: list[_EnvAccess] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._func_stack.append(node.name)
        self.generic_visit(node)
        self._func_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._func_stack.append(node.name)
        self.generic_visit(node)
        self._func_stack.pop()

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        env_key_node: ast.AST | None = None
        matched = False

        if isinstance(func, ast.Name) and func.id in self._getenv_aliases:
            matched = True
            env_key_node = node.args[0] if node.args else _kwarg_value(node, "key")
        elif (
            isinstance(func, ast.Attribute)
            and func.attr == "getenv"
            and isinstance(func.value, ast.Name)
            and func.value.id in self._os_aliases
        ):
            matched = True
            env_key_node = node.args[0] if node.args else _kwarg_value(node, "key")
        elif (
            isinstance(func, ast.Attribute)
            and func.attr in ("get", "pop", "setdefault")
            and _is_environ_expr(func.value, self._os_aliases, self._environ_aliases)
        ):
            matched = True
            env_key_node = node.args[0] if node.args else _kwarg_value(node, "key")

        if matched:
            self.accesses.append(
                _EnvAccess(
                    env_name=_str_constant(env_key_node),
                    line=node.lineno,
                    enclosing_functions=tuple(self._func_stack),
                )
            )
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if _is_environ_expr(node.value, self._os_aliases, self._environ_aliases):
            self.accesses.append(
                _EnvAccess(
                    env_name=_str_constant(node.slice),
                    line=node.lineno,
                    enclosing_functions=tuple(self._func_stack),
                )
            )
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        for op, comparator in zip(node.ops, node.comparators):
            if isinstance(op, (ast.In, ast.NotIn)) and _is_environ_expr(
                comparator, self._os_aliases, self._environ_aliases
            ):
                self.accesses.append(
                    _EnvAccess(
                        env_name=_str_constant(node.left),
                        line=node.lineno,
                        enclosing_functions=tuple(self._func_stack),
                    )
                )
        self.generic_visit(node)


def _kwarg_value(call: ast.Call, name: str) -> ast.AST | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _check_env_discipline(
    rel_path: str,
    tree: ast.AST,
    *,
    added_line_numbers: set[int] | None,
    hot_path_functions: Collection[str],
    registered_env_vars: Collection[str],
    require_registered_env: bool,
    forbid_temp_toggles: bool,
    temp_toggle_vars: Collection[str],
) -> tuple[list[HygieneViolation], int]:
    os_aliases, environ_aliases, getenv_aliases = _extract_os_import_aliases(tree)
    visitor = _EnvAccessVisitor(os_aliases, environ_aliases, getenv_aliases)
    visitor.visit(tree)

    hot_set = set(hot_path_functions)
    registered_set = set(registered_env_vars)
    temp_set = set(temp_toggle_vars)
    violations: list[HygieneViolation] = []
    scanned = 0

    for access in visitor.accesses:
        if added_line_numbers is not None and access.line not in added_line_numbers:
            continue
        scanned += 1
        env_label = access.env_name or "<dynamic>"
        hot_hits = [fn for fn in access.enclosing_functions if fn in hot_set]
        if hot_hits:
            violations.append(
                HygieneViolation(
                    rule="env_in_hot_path",
                    severity="error",
                    path=rel_path,
                    line=access.line,
                    detail=(
                        f"Environment variable {env_label!r} read inside hot-path function "
                        f"{hot_hits[-1]!r}; cache configuration at init time instead."
                    ),
                )
            )
        if forbid_temp_toggles and access.env_name is not None:
            if access.env_name in temp_set or _TEMP_TOGGLE_RE.search(access.env_name):
                violations.append(
                    HygieneViolation(
                        rule="forbidden_temp_toggle",
                        severity="error",
                        path=rel_path,
                        line=access.line,
                        detail=(
                            f"Temporary A/B toggle env var {access.env_name!r} must be removed "
                            "before L2 milestone reconciliation."
                        ),
                    )
                )
        if require_registered_env and access.env_name is not None:
            if access.env_name not in registered_set:
                violations.append(
                    HygieneViolation(
                        rule="unregistered_env_var",
                        severity="error",
                        path=rel_path,
                        line=access.line,
                        detail=(
                            f"Environment variable {access.env_name!r} is not registered in "
                            "candidate_overlay.yaml."
                        ),
                    )
                )
    return violations, scanned


def _decorator_names(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> list[str]:
    names: list[str] = []
    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Name):
            names.append(target.id)
        elif isinstance(target, ast.Attribute):
            parts: list[str] = []
            cur: ast.AST = target
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                parts.append(cur.id)
            parts.reverse()
            names.append(".".join(parts))
            names.append(target.attr)
    return names


def _extract_dunder_all(tree: ast.AST) -> set[str]:
    exported: set[str] = set()
    for node in getattr(tree, "body", ()):
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if "__all__" in targets and isinstance(node.value, (ast.List, ast.Tuple, ast.Set)):
                for elt in node.value.elts:
                    val = _str_constant(elt)
                    if val is not None:
                        exported.add(val)
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "__all__"
            and isinstance(node.value, (ast.List, ast.Tuple, ast.Set))
        ):
            for elt in node.value.elts:
                val = _str_constant(elt)
                if val is not None:
                    exported.add(val)
    return exported


@dataclass(frozen=True)
class _DefinedSymbol:
    name: str
    qualname: str
    scope: Literal["module", "class", "local"]
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


def _collect_defined_symbols(tree: ast.AST) -> list[_DefinedSymbol]:
    symbols: list[_DefinedSymbol] = []

    def _walk_body(
        stmts: Sequence[ast.stmt],
        prefix: str,
        scope: Literal["module", "class", "local"],
    ) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qn = f"{prefix}.{stmt.name}" if prefix else stmt.name
                symbols.append(_DefinedSymbol(stmt.name, qn, scope, stmt))
                _walk_body(stmt.body, qn, "local")
            elif isinstance(stmt, ast.ClassDef):
                qn = f"{prefix}.{stmt.name}" if prefix else stmt.name
                symbols.append(_DefinedSymbol(stmt.name, qn, scope, stmt))
                _walk_body(stmt.body, qn, "class")
            elif isinstance(
                stmt, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)
            ):
                for attr in ("body", "orelse", "finalbody"):
                    branch = getattr(stmt, attr, None)
                    if isinstance(branch, list):
                        _walk_body(branch, prefix, scope)
                for handler in getattr(stmt, "handlers", ()):
                    _walk_body(handler.body, prefix, scope)

    _walk_body(getattr(tree, "body", ()), "", "module")
    return symbols


def _collect_references_excluding(
    tree: ast.AST,
    exclude_node: ast.AST | None = None,
) -> set[str]:
    refs: set[str] = set()

    def _visit(node: ast.AST) -> None:
        if exclude_node is not None and node is exclude_node:
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            refs.add(node.id)
        elif isinstance(node, ast.Attribute):
            refs.add(node.attr)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                refs.add(alias.name)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
        ):
            if len(node.args) >= 2:
                attr_name = _str_constant(node.args[1])
                if attr_name is not None:
                    refs.add(attr_name)
        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(tree)
    return refs


def _is_decorator_allowlisted(
    dec_names: Sequence[str],
    allowlist_decorators: Collection[str],
) -> bool:
    allow_lower = tuple(d.lower() for d in allowlist_decorators)
    for dec in dec_names:
        low = dec.lower()
        for pat in allow_lower:
            if low == pat or low.endswith("." + pat) or pat in low.split(".")[-1]:
                return True
    return False


def _check_dead_code(
    parsed_files: Mapping[str, ast.AST],
    base_parsed_files: Mapping[str, ast.AST],
    added_lines_by_file: Mapping[str, set[int] | None],
    *,
    allowlist_decorators: Collection[str],
    allowlist_names: Collection[str],
    check_public_symbols: bool = False,
) -> list[HygieneViolation]:
    # Precompute cross-file references per file so a module-level helper imported by another
    # changed file in the same commit counts as live.
    file_refs: dict[str, set[str]] = {
        path: _collect_references_excluding(tree) for path, tree in parsed_files.items()
    }
    allow_names = set(allowlist_names)
    violations: list[HygieneViolation] = []

    for rel_path, tree in sorted(parsed_files.items()):
        if _is_test_file(rel_path):
            continue
        base_tree = base_parsed_files.get(rel_path)
        base_qualnames = (
            {s.qualname for s in _collect_defined_symbols(base_tree)} if base_tree else set()
        )
        added_lines = added_lines_by_file.get(rel_path)
        exported = _extract_dunder_all(tree)

        other_file_refs: set[str] = set()
        for other_path, refs in file_refs.items():
            if other_path != rel_path:
                other_file_refs.update(refs)

        for sym in _collect_defined_symbols(tree):
            if sym.qualname in base_qualnames:
                continue
            if added_lines is not None and sym.node.lineno not in added_lines:
                continue
            if sym.name.startswith("__") and sym.name.endswith("__"):
                continue
            if sym.name in allow_names or sym.name in exported:
                continue
            if _is_decorator_allowlisted(_decorator_names(sym.node), allowlist_decorators):
                continue

            is_private = sym.name.startswith("_")
            should_check = (
                sym.scope == "local"
                or (sym.scope == "class" and is_private)
                or (sym.scope == "module" and (is_private or check_public_symbols))
            )
            if not should_check:
                continue

            same_file_refs = _collect_references_excluding(tree, exclude_node=sym.node)
            if sym.name in same_file_refs:
                continue
            if sym.scope != "local" and sym.name in other_file_refs:
                continue

            violations.append(
                HygieneViolation(
                    rule="dead_code",
                    severity="error",
                    path=rel_path,
                    line=sym.node.lineno,
                    detail=f"Newly added {sym.scope} symbol {sym.qualname!r} has 0 references.",
                )
            )
    return violations


def _expr_references_temp_or_data(node: ast.AST, temp_vars: set[str]) -> bool:
    """Return True if ``node`` looks like a temp fixture or non-source data path."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in (temp_vars | _TEMP_PATH_IDENTIFIERS):
            return True
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            low = sub.value.lower()
            if any(low.endswith(suf) for suf in _NON_SOURCE_DATA_SUFFIXES):
                return True
    return False


def _is_source_read_expr(
    node: ast.AST,
    open_source_handles: set[str],
    temp_vars: set[str],
) -> bool:
    """Detect ``read_text()``, ``open(...).read()``, or ``inspect.getsource(...)`` on source files."""
    if not isinstance(node, ast.Call):
        return False
    func = node.func

    # inspect.getsource(...)
    if (
        isinstance(func, ast.Attribute)
        and func.attr == "getsource"
        and isinstance(func.value, ast.Name)
        and func.value.id == "inspect"
    ):
        return True
    if isinstance(func, ast.Name) and func.id == "getsource":
        return True

    # path.read_text(...)
    if isinstance(func, ast.Attribute) and func.attr == "read_text":
        return not _expr_references_temp_or_data(func.value, temp_vars)

    # open(...).read(...) or handle.read(...)
    if isinstance(func, ast.Attribute) and func.attr in ("read", "readlines"):
        recv = func.value
        if isinstance(recv, ast.Name) and recv.id in open_source_handles:
            return True
        if (
            isinstance(recv, ast.Call)
            and isinstance(recv.func, ast.Name)
            and recv.func.id == "open"
        ):
            target = recv.args[0] if recv.args else _kwarg_value(recv, "file")
            return target is None or not _expr_references_temp_or_data(target, temp_vars)
        if (
            isinstance(recv, ast.Call)
            and isinstance(recv.func, ast.Attribute)
            and recv.func.attr == "open"
        ):
            return not _expr_references_temp_or_data(recv.func.value, temp_vars)
    return False


def _is_regex_search_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if (
        isinstance(func, ast.Attribute)
        and func.attr in ("search", "match", "findall", "finditer", "fullmatch")
        and isinstance(func.value, ast.Name)
        and func.value.id == "re"
    ):
        return True
    return isinstance(func, ast.Attribute) and func.attr in (
        "search",
        "match",
        "findall",
        "finditer",
        "fullmatch",
    )


def _node_uses_tainted(
    node: ast.AST,
    tainted_vars: set[str],
    open_source_handles: set[str],
    temp_vars: set[str],
) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in tainted_vars:
            return True
        if _is_source_read_expr(sub, open_source_handles, temp_vars):
            return True
    return False


def _expr_is_d27_assertion(
    expr: ast.AST,
    tainted_vars: set[str],
    regex_result_vars: set[str],
    open_source_handles: set[str],
    temp_vars: set[str],
) -> bool:
    """Return True if ``expr`` asserts over source code strings/regexes."""
    if isinstance(expr, ast.Name) and expr.id in regex_result_vars:
        return True
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        return _expr_is_d27_assertion(
            expr.operand, tainted_vars, regex_result_vars, open_source_handles, temp_vars
        )
    if isinstance(expr, ast.BoolOp):
        return any(
            _expr_is_d27_assertion(
                v, tainted_vars, regex_result_vars, open_source_handles, temp_vars
            )
            for v in expr.values
        )
    if isinstance(expr, ast.Compare):
        if any(
            isinstance(op, (ast.In, ast.NotIn, ast.Eq, ast.NotEq, ast.IsNot, ast.Is))
            for op in expr.ops
        ):
            if _node_uses_tainted(expr, tainted_vars, open_source_handles, temp_vars):
                return True
            for sub in ast.walk(expr):
                if isinstance(sub, ast.Name) and sub.id in regex_result_vars:
                    return True
    if _is_regex_search_call(expr) and _node_uses_tainted(
        expr, tainted_vars, open_source_handles, temp_vars
    ):
        return True
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
        if expr.func.attr in ("find", "count", "startswith", "endswith", "index"):
            if _node_uses_tainted(expr.func.value, tainted_vars, open_source_handles, temp_vars):
                return True
    return False


def _iter_stmts_in_order(node: ast.AST) -> list[ast.AST]:
    """Return AST statements under ``node`` in DFS source execution order."""
    ordered: list[ast.AST] = []

    def _visit(cur: ast.AST) -> None:
        ordered.append(cur)
        for child in ast.iter_child_nodes(cur):
            _visit(child)

    _visit(node)
    return ordered


def _check_anti_d27_in_test_file(
    rel_path: str,
    tree: ast.AST,
    *,
    added_line_numbers: set[int] | None,
) -> list[HygieneViolation]:
    violations: list[HygieneViolation] = []

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        temp_vars: set[str] = set()
        open_source_handles: set[str] = set()
        tainted_vars: set[str] = set()
        regex_result_vars: set[str] = set()
        ordered_nodes = _iter_stmts_in_order(node)

        for stmt in ordered_nodes:
            if isinstance(stmt, ast.Assign):
                targets = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
                if _expr_references_temp_or_data(stmt.value, temp_vars):
                    temp_vars.update(targets)
                elif (
                    isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Name)
                    and stmt.value.func.id == "open"
                ):
                    arg0 = (
                        stmt.value.args[0] if stmt.value.args else _kwarg_value(stmt.value, "file")
                    )
                    if arg0 is None or not _expr_references_temp_or_data(arg0, temp_vars):
                        open_source_handles.update(targets)
                elif _is_source_read_expr(stmt.value, open_source_handles, temp_vars):
                    tainted_vars.update(targets)
                elif _is_regex_search_call(stmt.value) and _node_uses_tainted(
                    stmt.value, tainted_vars, open_source_handles, temp_vars
                ):
                    regex_result_vars.update(targets)
                elif _node_uses_tainted(stmt.value, tainted_vars, open_source_handles, temp_vars):
                    tainted_vars.update(targets)

            elif isinstance(stmt, ast.With):
                for item in stmt.items:
                    ctx = item.context_expr
                    var = item.optional_vars
                    if not isinstance(var, ast.Name):
                        continue
                    if (
                        isinstance(ctx, ast.Call)
                        and isinstance(ctx.func, ast.Name)
                        and ctx.func.id == "open"
                    ):
                        arg0 = ctx.args[0] if ctx.args else _kwarg_value(ctx, "file")
                        if arg0 is None or not _expr_references_temp_or_data(arg0, temp_vars):
                            open_source_handles.add(var.id)
                    elif (
                        isinstance(ctx, ast.Call)
                        and isinstance(ctx.func, ast.Attribute)
                        and ctx.func.attr == "open"
                        and not _expr_references_temp_or_data(ctx.func.value, temp_vars)
                    ):
                        open_source_handles.add(var.id)

        for stmt in ordered_nodes:
            if isinstance(stmt, ast.Assert):
                if added_line_numbers is not None and stmt.lineno not in added_line_numbers:
                    continue
                if _expr_is_d27_assertion(
                    stmt.test, tainted_vars, regex_result_vars, open_source_handles, temp_vars
                ):
                    violations.append(
                        HygieneViolation(
                            rule="anti_d27_source_assertion",
                            severity="error",
                            path=rel_path,
                            line=stmt.lineno,
                            detail=(
                                f"Test {node.name!r} asserts against raw source file text "
                                "(D27 fake unit test); assert runtime behavior instead."
                            ),
                        )
                    )
            elif (
                isinstance(stmt, ast.Call)
                and isinstance(stmt.func, ast.Attribute)
                and stmt.func.attr in ("assertIn", "assertNotIn", "assertRegex", "assertNotRegex")
            ):
                if added_line_numbers is not None and stmt.lineno not in added_line_numbers:
                    continue
                if any(
                    _node_uses_tainted(arg, tainted_vars, open_source_handles, temp_vars)
                    for arg in stmt.args
                ):
                    violations.append(
                        HygieneViolation(
                            rule="anti_d27_source_assertion",
                            severity="error",
                            path=rel_path,
                            line=stmt.lineno,
                            detail=(
                                f"Test {node.name!r} uses {stmt.func.attr} against raw source text "
                                "(D27 fake unit test); assert runtime behavior instead."
                            ),
                        )
                    )
    return violations


def _count_added_test_functions(
    tree: ast.AST,
    base_tree: ast.AST | None,
    added_lines: set[int] | None,
) -> int:
    base_names = {
        s.qualname
        for s in (_collect_defined_symbols(base_tree) if base_tree is not None else ())
        if s.name.startswith("test_")
    }
    count = 0
    for sym in _collect_defined_symbols(tree):
        if not sym.name.startswith("test_"):
            continue
        if sym.qualname in base_names:
            continue
        if added_lines is not None and sym.node.lineno not in added_lines:
            continue
        count += 1
    return count


def _count_added_ops_or_modules(
    touched_prod_paths: Sequence[str],
    parsed_files: Mapping[str, ast.AST],
    base_parsed_files: Mapping[str, ast.AST],
    added_lines_by_file: Mapping[str, set[int] | None],
) -> int:
    total = 0
    for rel_path in touched_prod_paths:
        tree = parsed_files.get(rel_path)
        if tree is None:
            total += 1
            continue
        base_tree = base_parsed_files.get(rel_path)
        base_names = (
            {s.qualname for s in _collect_defined_symbols(base_tree)} if base_tree else set()
        )
        added_lines = added_lines_by_file.get(rel_path)
        new_public_defs = 0
        for sym in _collect_defined_symbols(tree):
            if sym.scope != "module" or sym.name.startswith("_"):
                continue
            if sym.qualname in base_names:
                continue
            if added_lines is not None and sym.node.lineno not in added_lines:
                continue
            new_public_defs += 1
        total += max(1, new_public_defs)
    return total


def _load_overlay_env_vars(overlay_path: str | Path | None) -> set[str]:
    if overlay_path is None:
        return set()
    path = Path(overlay_path)
    if not path.is_file():
        return set()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return set()
    if isinstance(raw, Mapping) and isinstance(raw.get("env"), Mapping):
        return {str(k) for k in raw["env"]}
    return set()


def _check_debug_comments(
    rel_path: str,
    lines_to_scan: Mapping[int, str],
) -> list[HygieneViolation]:
    violations: list[HygieneViolation] = []
    for lineno, text in sorted(lines_to_scan.items()):
        for label, pattern in _HARDCODED_DEBUG_PATTERNS:
            if pattern.search(text):
                violations.append(
                    HygieneViolation(
                        rule="hardcoded_debug_comment",
                        severity="error",
                        path=rel_path,
                        line=lineno,
                        detail=f"Found {label} in line: {text.strip()[:120]}",
                    )
                )
    return violations


def run_static_hygiene_gate(
    repo_path: str | Path,
    *,
    base_ref: str | None = None,
    head_ref: str = "HEAD",
    touched_paths: Sequence[str] | None = None,
    auto_allowed_paths: Sequence[str] = (),
    approval_required_paths: Sequence[str] = (),
    denied_paths: Sequence[str] = (),
    registered_env_vars: Collection[str] = (),
    overlay_path: str | Path | None = None,
    require_registered_env: bool = True,
    hot_path_functions: Collection[str] = DEFAULT_HOT_PATH_FUNCTIONS,
    forbid_temp_toggles: bool = False,
    temp_toggle_vars: Collection[str] = (),
    dead_code_allowlist_decorators: Collection[str] = DEFAULT_DEAD_CODE_ALLOWLIST_DECORATORS,
    dead_code_allowlist_names: Collection[str] = (),
    max_test_per_op: float = 3.0,
    fail_on_test_bloat: bool = False,
    fail_on_drift: bool = False,
    require_signoff: bool = True,
    allow_co_authors: bool = False,
    rev_range: str | None = None,
    sibling_pattern_hints: Sequence[str] = (),
) -> HygieneReport:
    """Run all 30s CPU static engineering-debt checks on a candidate change.

    Checks performed:
      1. Gate 0 upstream drift against ``base_ref`` (when in a git repo).
      2. Code boundary & approval tier classification (denied / Gate H2 / auto).
      3. AST environment variable discipline (hot-path reads, registration, temp toggles).
      4. AST dead-code detection on newly added private/local helpers.
      5. Anti-D27 source-text-assertion fake test detection & test bloat ratio.
      6. Commit hygiene (DCO sign-off, no Co-authored-by, no symlinks/placeholders/debug paths).
      7. Optional sibling-kernel pattern scan for challenger sweeps.
    """
    repo = Path(repo_path)
    violations: list[HygieneViolation] = []
    approval_hits: list[str] = []

    (
        is_git,
        compare_base,
        resolved_touched,
        added_lines_by_file_text,
        base_contents,
        git_added_symlinks,
    ) = _collect_git_context(repo, base_ref, head_ref, touched_paths)

    # 1. Gate 0 upstream drift
    drift_report: DriftReport | None = None
    if is_git and base_ref:
        drift_report = check_upstream_drift(repo, base_ref, resolved_touched, head_ref=head_ref)
        if drift_report.conflict_risk_paths:
            for rel_path in drift_report.conflict_risk_paths:
                violations.append(
                    HygieneViolation(
                        rule="upstream_drift",
                        severity="error" if fail_on_drift else "warning",
                        path=rel_path,
                        line=None,
                        detail=(
                            f"Path {rel_path!r} also changed on {base_ref!r} since merge-base "
                            f"{(drift_report.merge_base or '')[:10]}."
                        ),
                    )
                )

    # 2. Code boundary & approval tiers + placeholder/symlink checks
    for rel_path in resolved_touched:
        if _is_placeholder_path(rel_path):
            violations.append(
                HygieneViolation(
                    rule="sandbox_placeholder_file",
                    severity="error",
                    path=rel_path,
                    line=None,
                    detail=f"Sandbox placeholder file {rel_path!r} is forbidden.",
                )
            )
        full_path = repo / rel_path
        if rel_path in git_added_symlinks or full_path.is_symlink():
            violations.append(
                HygieneViolation(
                    rule="added_symlink",
                    severity="error",
                    path=rel_path,
                    line=None,
                    detail=f"Added symlink {rel_path!r} is forbidden.",
                )
            )

        denied_score, denied_pat = _best_pattern_match(rel_path, denied_paths)
        if denied_score > 0:
            violations.append(
                HygieneViolation(
                    rule="boundary_denied",
                    severity="error",
                    path=rel_path,
                    line=None,
                    detail=f"Path {rel_path!r} matches denied boundary {denied_pat!r}.",
                )
            )
            continue

        approval_score, approval_pat = _best_pattern_match(rel_path, approval_required_paths)
        auto_score, _ = _best_pattern_match(rel_path, auto_allowed_paths)

        if approval_score > 0 and approval_score >= auto_score:
            approval_hits.append(rel_path)
            violations.append(
                HygieneViolation(
                    rule="boundary_approval_required",
                    severity="warning",
                    path=rel_path,
                    line=None,
                    detail=(
                        f"Path {rel_path!r} matches approval-required boundary {approval_pat!r} "
                        "(requires Gate H2 human authorization)."
                    ),
                )
            )
        elif auto_allowed_paths and auto_score == 0:
            violations.append(
                HygieneViolation(
                    rule="boundary_outside_allowed",
                    severity="error",
                    path=rel_path,
                    line=None,
                    detail=(
                        f"Path {rel_path!r} is outside configured auto_allowed_paths "
                        f"{list(auto_allowed_paths)}."
                    ),
                )
            )

    # 3-5. Parse Python files and run AST checks + debug comment check
    all_registered_env = set(registered_env_vars) | _load_overlay_env_vars(overlay_path)
    parsed_files: dict[str, ast.AST] = {}
    base_parsed_files: dict[str, ast.AST] = {}
    added_line_numbers_map: dict[str, set[int] | None] = {}
    env_access_count = 0

    for rel_path in resolved_touched:
        full_path = repo / rel_path
        if not full_path.is_file() or full_path.is_symlink():
            continue
        try:
            source = full_path.read_text(encoding="utf-8")
        except OSError:
            continue

        line_map = added_lines_by_file_text.get(rel_path)
        if line_map is not None:
            lines_to_scan = line_map
            added_nums: set[int] | None = set(line_map)
        else:
            lines_to_scan = {idx: text for idx, text in enumerate(source.splitlines(), start=1)}
            added_nums = None

        violations.extend(_check_debug_comments(rel_path, lines_to_scan))

        if not rel_path.endswith(".py"):
            continue
        try:
            tree = ast.parse(source, filename=rel_path)
        except SyntaxError as exc:
            violations.append(
                HygieneViolation(
                    rule="python_syntax_error",
                    severity="error",
                    path=rel_path,
                    line=exc.lineno,
                    detail=f"Could not parse Python file: {exc.msg}",
                )
            )
            continue

        parsed_files[rel_path] = tree
        added_line_numbers_map[rel_path] = added_nums

        if rel_path in base_contents:
            try:
                base_parsed_files[rel_path] = ast.parse(base_contents[rel_path], filename=rel_path)
            except SyntaxError:
                pass

        if not _is_test_file(rel_path):
            env_viols, scanned = _check_env_discipline(
                rel_path,
                tree,
                added_line_numbers=added_nums,
                hot_path_functions=hot_path_functions,
                registered_env_vars=all_registered_env,
                require_registered_env=require_registered_env,
                forbid_temp_toggles=forbid_temp_toggles,
                temp_toggle_vars=temp_toggle_vars,
            )
            env_access_count += scanned
            violations.extend(env_viols)
        else:
            violations.extend(
                _check_anti_d27_in_test_file(
                    rel_path,
                    tree,
                    added_line_numbers=added_nums,
                )
            )

    # 4. AST dead code check
    violations.extend(
        _check_dead_code(
            parsed_files,
            base_parsed_files,
            added_line_numbers_map,
            allowlist_decorators=dead_code_allowlist_decorators,
            allowlist_names=dead_code_allowlist_names,
        )
    )

    # 5b. Test bloat ratio check
    added_test_functions = 0
    touched_prod_paths: list[str] = []
    for rel_path in resolved_touched:
        if _is_test_file(rel_path):
            tree = parsed_files.get(rel_path)
            if tree is not None:
                added_test_functions += _count_added_test_functions(
                    tree,
                    base_parsed_files.get(rel_path),
                    added_line_numbers_map.get(rel_path),
                )
        elif not _is_placeholder_path(rel_path):
            touched_prod_paths.append(rel_path)

    added_ops_or_modules = _count_added_ops_or_modules(
        touched_prod_paths,
        parsed_files,
        base_parsed_files,
        added_line_numbers_map,
    )
    denom = max(1, added_ops_or_modules)
    test_per_op_ratio = added_test_functions / denom if added_test_functions > 0 else 0.0
    if added_test_functions > 0 and test_per_op_ratio > max_test_per_op:
        violations.append(
            HygieneViolation(
                rule="test_bloat_ratio",
                severity="error" if fail_on_test_bloat else "warning",
                path="tests",
                line=None,
                detail=(
                    f"Added test-to-op ratio {test_per_op_ratio:.2f} "
                    f"({added_test_functions} tests / {denom} ops/modules) exceeds "
                    f"max_test_per_op={max_test_per_op:.2f}."
                ),
            )
        )

    # 6. Git commit hygiene
    effective_rev_range = rev_range
    if effective_rev_range is None and is_git and compare_base is not None:
        effective_rev_range = f"{compare_base}..{head_ref}"
    if is_git and effective_rev_range:
        violations.extend(
            _check_commit_hygiene(
                repo,
                effective_rev_range,
                require_signoff=require_signoff,
                allow_co_authors=allow_co_authors,
            )
        )

    # 7. Sibling kernel pattern hints
    sibling_matches = (
        tuple(
            find_sibling_kernel_patterns(
                repo, sibling_pattern_hints, exclude_files=resolved_touched
            )
        )
        if sibling_pattern_hints
        else ()
    )

    error_count = sum(1 for v in violations if v.severity == "error")
    warning_count = sum(1 for v in violations if v.severity == "warning")
    metrics: dict[str, Any] = {
        "touched_file_count": len(resolved_touched),
        "python_file_count": len(parsed_files),
        "env_access_count": env_access_count,
        "added_test_functions": added_test_functions,
        "added_ops_or_modules": added_ops_or_modules,
        "test_per_op_ratio": round(test_per_op_ratio, 4),
        "error_count": error_count,
        "warning_count": warning_count,
        "approval_required_count": len(approval_hits),
        "sibling_hint_count": len(sibling_matches),
        "upstream_conflict_risk_count": (
            len(drift_report.conflict_risk_paths) if drift_report is not None else 0
        ),
    }

    return HygieneReport(
        passed=(error_count == 0),
        violations=tuple(violations),
        approval_required_paths=tuple(sorted(set(approval_hits))),
        metrics=metrics,
        drift=drift_report,
        sibling_hints=sibling_matches,
    )


__all__ = [
    "DEFAULT_DEAD_CODE_ALLOWLIST_DECORATORS",
    "DEFAULT_HOT_PATH_FUNCTIONS",
    "DriftReport",
    "HygieneReport",
    "HygieneViolation",
    "SANDBOX_PLACEHOLDER_DIRS",
    "SANDBOX_PLACEHOLDER_NAMES",
    "SANDBOX_PLACEHOLDER_SUFFIXES",
    "Severity",
    "SiblingKernelMatch",
    "check_upstream_drift",
    "find_sibling_kernel_patterns",
    "run_static_hygiene_gate",
]
