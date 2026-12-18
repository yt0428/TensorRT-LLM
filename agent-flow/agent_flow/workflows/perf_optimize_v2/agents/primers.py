# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only role primers and 150-line summary degradation for ``perf_optimize_v2``.

Primers orient ``planner``, ``analyst``, and ``optimizer`` once per
``(role, system_prompt_sha, backend, model)`` cache key, leaving
``primers/<role>.md`` (capped at 150 lines) plus an optional
``primer_session_id``. ``challenger`` is intentionally excluded so adversarial
reviews remain stateless and fresh-eyed.

When a backend does not support ``session/fork`` (such as ``devin`` on current
ACP) or when a fork attempt degrades at runtime, turns seamlessly switch to
injecting the ``primers/<role>.md`` summary and a ``git diff <primer_commit>``
staleness hint at the top of the prompt.
"""

from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..run.blackboard import read_json, utc_now, write_json_atomic, write_text_atomic
from .roles import RoleAgentConfig
from .turns import InProcessTurnExecutor, Priority, TurnRequest

#: Roles eligible for read-only priming (``challenger`` is always stateless).
PRIMED_ROLES: tuple[str, ...] = ("planner", "analyst", "optimizer")
PRIMERS_DIRNAME = "primers"
RECORD_FILENAME = "primers.json"
MAX_SUMMARY_LINES = 150

#: Backends known to support native session forking; ``devin`` degrades to summary injection.
FORKING_BACKENDS: tuple[str, ...] = ("claude-code", "codex")

_ROLE_READING_GUIDES: dict[str, str] = {
    "planner": (
        "1. `<workspace>/run_manifest.json` and `<workspace>/host_facts.md`.\n"
        "2. `<workspace>/blackboard/frontier.yaml`, `ledger.yaml`, and `index.yaml` (if present).\n"
        "3. High-level layout of the target TensorRT-LLM repo (`tensorrt_llm/_torch/pyexecutor/`, "
        "`tensorrt_llm/_torch/models/`, and `examples/configs/database/`): directory listing only.\n"
    ),
    "analyst": (
        "1. `<workspace>/run_manifest.json` and `<workspace>/host_facts.md`.\n"
        "2. `<workspace>/runner/` adapter scripts (`launch_server.sh`, `run_bench.sh`, "
        "`run_profile.sh`, `run_accuracy.sh`) to understand metric extraction and profiling hooks.\n"
        "3. `<workspace>/blackboard/frontier.yaml`, `ledger.yaml`, and `falsified.jsonl`.\n"
    ),
    "optimizer": (
        "1. `<workspace>/run_manifest.json` and `<workspace>/host_facts.md`.\n"
        "2. The `search_space.code_policy` boundaries (`auto_allowed_paths`, "
        "`approval_required_paths`, `denied_paths`) and `search_space.bans`.\n"
        "3. Target model / runtime files referenced by the campaign and existing `candidate_overlay.yaml` "
        "conventions.\n"
    ),
}


@dataclass(frozen=True)
class PrimerRecord:
    """Persisted metadata for one role's read-only primer."""

    role: str
    cache_key: str
    system_prompt_sha: str
    backend: str
    model: str
    commit: str
    summary_path: str
    primer_session_id: str | None = None
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PrimerRecord:
        sid = data.get("primer_session_id")
        return cls(
            role=str(data["role"]),
            cache_key=str(data["cache_key"]),
            system_prompt_sha=str(data["system_prompt_sha"]),
            backend=str(data["backend"]),
            model=str(data["model"]),
            commit=str(data.get("commit", "")),
            summary_path=str(data["summary_path"]),
            primer_session_id=str(sid) if isinstance(sid, str) and sid.strip() else None,
            created_at=str(data.get("created_at", "")),
        )


@dataclass(frozen=True)
class PreparedTurnPrompt:
    """Resolved ``fork_from`` plus primary and fallback prompts for one turn."""

    fork_from: str | None
    prompt: str
    fallback_prompt: str
    uses_summary_fallback: bool


def sha256_text(text: str) -> str:
    """Return full SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def primer_cache_key(
    role: str,
    system_prompt: str,
    *,
    backend: str,
    model: str,
) -> tuple[str, str]:
    """Compute ``(cache_key, system_prompt_sha)`` from ``(role, system_prompt_sha, backend, model)``."""
    sys_sha = sha256_text(system_prompt)
    payload = json.dumps(
        {
            "role": role,
            "system_prompt_sha": sys_sha,
            "backend": backend,
            "model": model,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256_text(payload), sys_sha


def can_fork(backend: str) -> bool:
    """Return True if ``backend`` supports native ``session/fork``."""
    return backend in FORKING_BACKENDS


def summary_path(workspace: str | Path, role: str) -> Path:
    """Return ``<workspace>/primers/<role>.md``."""
    return (Path(workspace) / PRIMERS_DIRNAME / f"{role}.md").resolve()


def cap_summary_lines(text: str, *, max_lines: int = MAX_SUMMARY_LINES) -> str:
    """Truncate primer summary text to at most ``max_lines`` lines."""
    lines = text.strip().splitlines()
    if len(lines) <= max_lines:
        return "\n".join(lines) + ("\n" if lines else "")
    kept = lines[: max(1, max_lines - 1)]
    kept.append(f"... [truncated to {max_lines} lines]")
    return "\n".join(kept) + "\n"


def build_primer_prompt(
    role: str,
    *,
    repo: str | Path,
    commit: str,
    workspace: str | Path,
    summary_file: str | Path,
    forks: bool,
) -> str:
    """Build the read-only briefing prompt executed once to prime ``role``."""
    if role not in PRIMED_ROLES:
        raise ValueError(f"role {role!r} is not primeable; expected one of {list(PRIMED_ROLES)}")
    commit_short = commit[:12] if commit else "HEAD"
    if forks:
        handoff_note = (
            f"your session may be forked to start later `{role}` turns, and your summary file "
            "serves as the fallback briefing whenever forking is unavailable"
        )
    else:
        handoff_note = (
            f"this backend does not support session forking, so every later `{role}` turn will "
            "receive the summary file you write here at the top of its prompt"
        )
    reading = _ROLE_READING_GUIDES.get(role, "")
    return (
        f"You are preparing a **read-only briefing primer** for `{role}` turns in this "
        f"`perf_optimize_v2` campaign. You write no repository code and run no mutating commands: "
        f"when finished, {handoff_note}.\n\n"
        "**Read-only rule**: edit or create NO file except the summary file named below — "
        "never modify repository files, never write to `<workspace>/receipts/` or "
        "`<workspace>/milestones/`, and run no command that modifies the git checkout or "
        "launches GPU jobs.\n\n"
        f"- Workspace: `{workspace}`\n"
        f"- TensorRT-LLM checkout: `{repo}` (commit `{commit_short}`)\n\n"
        f"Read selectively:\n{reading}\n"
        f"Write `{summary_file}` in **at most {MAX_SUMMARY_LINES} lines** summarizing the key "
        "facts, file paths, symbols, constraints, and environment rules that every future "
        f"`{role}` turn needs. Cite file paths and symbol names rather than line numbers. "
        "No decision file is required for this priming turn.\n\n"
        "End your final reply with the single word `primed`.\n"
    )


def primed_preamble(commit: str) -> str:
    """Preamble prepended when a turn genuinely forks a primed session."""
    short = commit[:12] if commit else "HEAD"
    return (
        "**You are now executing your own task turn, not the read-only primer.** "
        f"The primer reading above was captured at commit `{short}` and read-only limits no "
        "longer apply to writable roles. Your worktree may contain newer commits: before relying "
        f"on or editing any file cited above, run `git diff {short} -- <file>` and re-read it "
        "if modified."
    )


def build_summary_injection(
    primer: PrimerRecord,
    *,
    summary_text: str | None = None,
    current_commit: str = "",
) -> str:
    """Render the inline ``primers/<role>.md`` summary and ``git diff`` hint for fallback turns."""
    path = Path(primer.summary_path)
    body = summary_text
    if body is None:
        try:
            body = path.read_text(encoding="utf-8")
        except OSError:
            body = ""
    body = cap_summary_lines(body, max_lines=MAX_SUMMARY_LINES).strip()

    commit_short = primer.commit[:12] if primer.commit else ""
    if commit_short:
        diff_hint = (
            f"This primer summary was captured at commit `{commit_short}`"
            + (
                f" (current HEAD `{current_commit[:12]}`)"
                if current_commit and current_commit[:12] != commit_short
                else ""
            )
            + f". Before relying on or editing any cited file, check `git diff {commit_short}` "
            f"(or `git diff {commit_short} -- <file>`) and re-read changed files."
        )
    else:
        diff_hint = (
            "Your worktree may hold newer code than this summary; re-read files before editing."
        )

    header = f"## Role Primer Summary (`{primer.role}` — `{path}`)\n\n{diff_hint}\n\n"
    if body:
        return f"{header}```markdown\n{body}\n```"
    return f"{header}(Read `{path}` for the role briefing summary.)"


def prepare_turn_prompt(
    role: str,
    prompt: str,
    *,
    primer: PrimerRecord | None,
    backend: str,
    current_commit: str = "",
) -> PreparedTurnPrompt:
    """Attach a primer via native ``fork_from`` or inline summary degradation.

    - If ``primer`` is ``None`` or ``role`` is not in :data:`PRIMED_ROLES`, returns
      the prompt unchanged with ``fork_from=None``.
    - Always prepares ``fallback_prompt`` with ``primers/<role>.md`` inline +
      ``git diff <primer_commit>`` hint.
    - When ``can_fork(backend)`` is False (e.g. ``devin``) or
      ``primer.primer_session_id`` is absent, uses ``fallback_prompt`` directly
      with ``fork_from=None``.
    """
    if primer is None or role not in PRIMED_ROLES:
        return PreparedTurnPrompt(
            fork_from=None,
            prompt=prompt,
            fallback_prompt=prompt,
            uses_summary_fallback=False,
        )

    injection = build_summary_injection(primer, current_commit=current_commit)
    fallback_prompt = f"{injection}\n\n{prompt}"

    if primer.primer_session_id and can_fork(backend):
        primary_prompt = f"{primed_preamble(primer.commit)}\n\n{prompt}"
        return PreparedTurnPrompt(
            fork_from=primer.primer_session_id,
            prompt=primary_prompt,
            fallback_prompt=fallback_prompt,
            uses_summary_fallback=False,
        )

    return PreparedTurnPrompt(
        fork_from=None,
        prompt=fallback_prompt,
        fallback_prompt=fallback_prompt,
        uses_summary_fallback=True,
    )


class PrimerManager:
    """Manages cached read-only role primers and background pre-warming."""

    def __init__(
        self,
        workspace: str | Path,
        *,
        executor: InProcessTurnExecutor | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.primers_dir = self.workspace / PRIMERS_DIRNAME
        self.record_path = self.primers_dir / RECORD_FILENAME
        self.executor = executor
        self.log = log or (lambda msg: None)
        self._lock = threading.Lock()
        self._records: dict[str, PrimerRecord] = self.load()

    def load(self) -> dict[str, PrimerRecord]:
        """Load persisted primer records from ``<workspace>/primers/primers.json``."""
        raw = read_json(self.record_path)
        if not raw:
            return {}
        out: dict[str, PrimerRecord] = {}
        for role, entry in raw.items():
            if not isinstance(entry, Mapping):
                continue
            try:
                out[str(role)] = PrimerRecord.from_dict(entry)
            except (KeyError, TypeError, ValueError):
                continue
        return out

    def save(self) -> Path:
        """Atomically persist current primer records to ``primers.json``."""
        with self._lock:
            payload = {role: rec.to_dict() for role, rec in sorted(self._records.items())}
        write_json_atomic(self.record_path, payload)
        return self.record_path

    def get_valid(
        self,
        role: str,
        *,
        system_prompt: str,
        backend: str,
        model: str,
    ) -> PrimerRecord | None:
        """Return cached :class:`PrimerRecord` if its SHA-256 key matches and summary exists."""
        if role not in PRIMED_ROLES:
            return None
        expected_key, _ = primer_cache_key(role, system_prompt, backend=backend, model=model)
        with self._lock:
            record = self._records.get(role)
        if record is None or record.cache_key != expected_key:
            return None
        path = Path(record.summary_path)
        if not path.is_file() or not path.read_text(encoding="utf-8").strip():
            return None
        return record

    def prime_role(
        self,
        role: str,
        *,
        agent: RoleAgentConfig,
        system_prompt: str,
        repo: str | Path,
        commit: str,
        executor: InProcessTurnExecutor | None = None,
        force: bool = False,
    ) -> PrimerRecord:
        """Run or reuse one read-only priming turn for ``role``."""
        if role not in PRIMED_ROLES:
            raise ValueError(
                f"role {role!r} is not in PRIMED_ROLES ({list(PRIMED_ROLES)}); "
                "challenger remains stateless"
            )
        if not force:
            cached = self.get_valid(
                role,
                system_prompt=system_prompt,
                backend=agent.backend,
                model=agent.model,
            )
            if cached is not None:
                return cached

        turn_executor = executor or self.executor
        if turn_executor is None:
            raise RuntimeError("PrimerManager requires an InProcessTurnExecutor to run priming")

        cache_key, sys_sha = primer_cache_key(
            role,
            system_prompt,
            backend=agent.backend,
            model=agent.model,
        )
        out_summary = summary_path(self.workspace, role)
        out_summary.parent.mkdir(parents=True, exist_ok=True)
        forks = can_fork(agent.backend)
        prompt = build_primer_prompt(
            role,
            repo=repo,
            commit=commit,
            workspace=self.workspace,
            summary_file=out_summary,
            forks=forks,
        )

        outcome = turn_executor.run(
            TurnRequest(
                role=role,
                task_id=f"primer-{role}",
                task_kind="primer",
                what=f"prime {role}",
                prompt=prompt,
                system_prompt=system_prompt,
                backend=agent.backend,
                model=agent.model,
                reasoning_effort=agent.reasoning_effort,
                extra_mcp_servers=agent.extra_mcp_servers,
                cwd=Path(repo) if Path(repo).is_dir() else self.workspace,
                priority=Priority.SIDE,
                register_in_index=False,
            )
        )

        if out_summary.is_file() and out_summary.read_text(encoding="utf-8").strip():
            raw_summary = out_summary.read_text(encoding="utf-8")
        else:
            raw_summary = outcome.text or f"# {role} primer\n\nPrimed at commit `{commit[:12]}`.\n"
        capped = cap_summary_lines(raw_summary, max_lines=MAX_SUMMARY_LINES)
        write_text_atomic(out_summary, capped)

        record = PrimerRecord(
            role=role,
            cache_key=cache_key,
            system_prompt_sha=sys_sha,
            backend=agent.backend,
            model=agent.model,
            commit=commit,
            summary_path=str(out_summary),
            primer_session_id=outcome.session_id if forks else None,
            created_at=utc_now(),
        )
        with self._lock:
            self._records[role] = record
        self.save()
        self.log(
            f"[primer] primed {role} (backend={agent.backend}, "
            f"session_id={record.primer_session_id!r}, summary={out_summary})"
        )
        return record

    def prime_in_background(
        self,
        *,
        role_agents: Mapping[str, RoleAgentConfig],
        system_prompts: Mapping[str, str],
        repo: str | Path,
        commit: str,
        roles: Sequence[str] = PRIMED_ROLES,
        executor: InProcessTurnExecutor | None = None,
        pool: ThreadPoolExecutor | None = None,
    ) -> tuple[dict[str, Future[PrimerRecord | None]], ThreadPoolExecutor | None]:
        """Launch read-only background priming futures for ``roles``.

        Returns ``(futures_by_role, owned_pool)``. When ``pool`` is supplied,
        ``owned_pool`` is ``None``; otherwise the caller should shut down
        ``owned_pool`` on workflow teardown.
        """
        target_roles = [r for r in roles if r in PRIMED_ROLES and r in role_agents]
        if not target_roles:
            return {}, None

        owned_pool: ThreadPoolExecutor | None = None
        if pool is None:
            owned_pool = ThreadPoolExecutor(
                max_workers=len(target_roles),
                thread_name_prefix="perfv2-primer",
            )
            pool = owned_pool

        def _safe_prime(role_name: str) -> PrimerRecord | None:
            try:
                return self.prime_role(
                    role_name,
                    agent=role_agents[role_name],
                    system_prompt=system_prompts.get(role_name, ""),
                    repo=repo,
                    commit=commit,
                    executor=executor,
                )
            except Exception as exc:
                self.log(f"[primer] background prime for {role_name} skipped ({exc})")
                return None

        futures = {r: pool.submit(_safe_prime, r) for r in target_roles}
        return futures, owned_pool

    def prepare_prompt(
        self,
        role: str,
        prompt: str,
        *,
        agent: RoleAgentConfig,
        system_prompt: str,
        current_commit: str = "",
    ) -> PreparedTurnPrompt:
        """Prepare a turn prompt using any valid cached primer for ``role``."""
        primer = self.get_valid(
            role,
            system_prompt=system_prompt,
            backend=agent.backend,
            model=agent.model,
        )
        return prepare_turn_prompt(
            role,
            prompt,
            primer=primer,
            backend=agent.backend,
            current_commit=current_commit,
        )


__all__ = [
    "FORKING_BACKENDS",
    "MAX_SUMMARY_LINES",
    "PRIMED_ROLES",
    "PRIMERS_DIRNAME",
    "PreparedTurnPrompt",
    "PrimerManager",
    "PrimerRecord",
    "RECORD_FILENAME",
    "build_primer_prompt",
    "build_summary_injection",
    "can_fork",
    "cap_summary_lines",
    "prepare_turn_prompt",
    "primed_preamble",
    "primer_cache_key",
    "sha256_text",
    "summary_path",
]
