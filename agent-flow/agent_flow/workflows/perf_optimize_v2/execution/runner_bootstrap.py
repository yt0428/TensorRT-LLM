# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task-adapter runner bootstrap, deterministic adapter_sha1 freezing, and upgrade planning."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

REQUIRED_RUNNER_SCRIPTS: tuple[str, ...] = (
    "launch_server.sh",
    "run_bench.sh",
    "run_profile.sh",
    "run_accuracy.sh",
)


class RunnerValidationError(ValueError):
    """Raised when ``<workspace>/runner/`` scripts are missing, empty, or non-executable."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


@dataclass(frozen=True)
class RunnerManifest:
    """Frozen manifest of ``<workspace>/runner/*.sh`` scripts and their ``adapter_sha1``."""

    runner_dir: str
    adapter_sha1: str
    adapter_version: int = 1
    scripts: dict[str, str] = field(default_factory=dict)
    created_at: str = field(default_factory=_utc_now_iso)
    notes: str = ""
    compatible_adapter_sha1s: tuple[str, ...] = ()

    def accepts_adapter_sha1(self, sha1: str) -> bool:
        """Return whether ``sha1`` matches the active or an A/A-compatible historical adapter."""
        cleaned = str(sha1 or "").strip()
        if not cleaned:
            return False
        return cleaned == self.adapter_sha1 or cleaned in self.compatible_adapter_sha1s

    def to_dict(self) -> dict[str, Any]:
        """Serialize this manifest to a plain mapping."""
        out: dict[str, Any] = {
            "runner_dir": self.runner_dir,
            "adapter_sha1": self.adapter_sha1,
            "adapter_version": self.adapter_version,
            "scripts": dict(sorted(self.scripts.items())),
            "created_at": self.created_at,
            "notes": self.notes,
        }
        if self.compatible_adapter_sha1s:
            out["compatible_adapter_sha1s"] = list(self.compatible_adapter_sha1s)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunnerManifest:
        """Deserialize a :class:`RunnerManifest` from a mapping."""
        raw_compat = data.get("compatible_adapter_sha1s") or ()
        compat = tuple(
            dict.fromkeys(str(s).strip() for s in raw_compat if isinstance(s, str) and s.strip())
        )
        return cls(
            runner_dir=str(data["runner_dir"]),
            adapter_sha1=str(data["adapter_sha1"]),
            adapter_version=int(data.get("adapter_version", 1)),
            scripts={str(k): str(v) for k, v in (data.get("scripts") or {}).items()},
            created_at=str(data.get("created_at", "")),
            notes=str(data.get("notes", "")),
            compatible_adapter_sha1s=compat,
        )

    def save(self, path: str | Path) -> None:
        """Atomically persist this manifest as JSON or YAML (inferred from suffix)."""
        out = Path(path)
        if out.suffix.lower() in (".yaml", ".yml"):
            text = yaml.safe_dump(self.to_dict(), sort_keys=True, default_flow_style=False)
        else:
            text = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        _write_text_atomic(out, text)

    @classmethod
    def load(cls, path: str | Path) -> RunnerManifest:
        """Load a :class:`RunnerManifest` from JSON or YAML."""
        src = Path(path)
        raw = src.read_text(encoding="utf-8")
        if src.suffix.lower() in (".yaml", ".yml"):
            data = yaml.safe_load(raw)
        else:
            data = json.loads(raw)
        if not isinstance(data, Mapping):
            raise RunnerValidationError(f"runner manifest {src} must be a mapping")
        return cls.from_dict(data)


@dataclass(frozen=True)
class AdapterCheckResult:
    """Result of checking whether ``<workspace>/runner/`` still matches its frozen digest."""

    unchanged: bool
    expected_sha1: str
    actual_sha1: str
    changed_scripts: tuple[str, ...] = ()
    reason: str = ""

    def __bool__(self) -> bool:
        return self.unchanged


@dataclass(frozen=True)
class RunnerUpgradePlan:
    """Controlled runner upgrade decision based on A/A equivalence."""

    old_sha1: str
    new_sha1: str
    changed: bool
    aa_equivalent: bool
    rebaseline_required: bool
    next_adapter_version: int
    challenger_review_required: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this upgrade plan to a plain mapping."""
        return {
            "old_sha1": self.old_sha1,
            "new_sha1": self.new_sha1,
            "changed": self.changed,
            "aa_equivalent": self.aa_equivalent,
            "rebaseline_required": self.rebaseline_required,
            "next_adapter_version": self.next_adapter_version,
            "challenger_review_required": self.challenger_review_required,
            "reason": self.reason,
        }


def validate_runner_dir(
    runner_dir: str | Path,
    *,
    required_scripts: Sequence[str] = REQUIRED_RUNNER_SCRIPTS,
) -> list[Path]:
    """Verify that every required runner script exists, is non-empty, and is executable."""
    root = Path(runner_dir)
    if not root.exists():
        raise RunnerValidationError(f"runner directory does not exist: {root}")
    if not root.is_dir():
        raise RunnerValidationError(f"runner path is not a directory: {root}")

    problems: list[str] = []
    validated: list[Path] = []
    for name in sorted(required_scripts):
        script = root / name
        if not script.exists():
            problems.append(f"missing required runner script: {name}")
            continue
        if not script.is_file():
            problems.append(f"runner script is not a regular file: {name}")
            continue
        st = script.stat()
        if st.st_size == 0:
            problems.append(f"runner script is empty: {name}")
            continue
        is_exec = bool(st.st_mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)) and os.access(
            script, os.X_OK
        )
        if not is_exec:
            problems.append(f"runner script is not executable (chmod +x required): {name}")
            continue
        validated.append(script)

    if problems:
        raise RunnerValidationError(f"invalid runner directory {root}: " + "; ".join(problems))
    return validated


def compute_script_sha1s(
    runner_dir: str | Path,
    *,
    required_scripts: Sequence[str] = REQUIRED_RUNNER_SCRIPTS,
) -> dict[str, str]:
    """Compute per-script SHA-1 hex digests for all required runner scripts."""
    scripts = validate_runner_dir(runner_dir, required_scripts=required_scripts)
    digests: dict[str, str] = {}
    for script in scripts:
        data = script.read_bytes()
        digests[script.name] = hashlib.sha1(data).hexdigest()
    return digests


def compute_adapter_sha1(
    runner_dir: str | Path,
    *,
    required_scripts: Sequence[str] = REQUIRED_RUNNER_SCRIPTS,
) -> str:
    """Compute a deterministic aggregate ``adapter_sha1`` across all required runner scripts."""
    scripts = validate_runner_dir(runner_dir, required_scripts=required_scripts)
    hasher = hashlib.sha1()
    for script in scripts:
        data = script.read_bytes()
        header = f"{script.name}\0{len(data)}\0".encode("utf-8")
        hasher.update(header)
        hasher.update(data)
    return hasher.hexdigest()


def bootstrap_runner_manifest(
    runner_dir: str | Path,
    *,
    manifest_path: str | Path | None = None,
    adapter_version: int = 1,
    notes: str = "",
    compatible_adapter_sha1s: Sequence[str] = (),
    required_scripts: Sequence[str] = REQUIRED_RUNNER_SCRIPTS,
) -> RunnerManifest:
    """Validate ``runner_dir``, compute ``adapter_sha1``, and persist a :class:`RunnerManifest`."""
    root = Path(runner_dir)
    script_hashes = compute_script_sha1s(root, required_scripts=required_scripts)
    adapter_sha1 = compute_adapter_sha1(root, required_scripts=required_scripts)
    compat = tuple(
        dict.fromkeys(
            str(s).strip()
            for s in compatible_adapter_sha1s
            if str(s).strip() and str(s).strip() != adapter_sha1
        )
    )
    manifest = RunnerManifest(
        runner_dir=str(root.resolve()),
        adapter_sha1=adapter_sha1,
        adapter_version=adapter_version,
        scripts=script_hashes,
        notes=notes,
        compatible_adapter_sha1s=compat,
    )
    if manifest_path is not None:
        manifest.save(manifest_path)
    return manifest


def check_adapter_unchanged(
    runner_dir: str | Path,
    expected: str | RunnerManifest,
    *,
    required_scripts: Sequence[str] = REQUIRED_RUNNER_SCRIPTS,
) -> AdapterCheckResult:
    """Verify that ``runner_dir`` still matches its frozen ``adapter_sha1``."""
    expected_sha1 = expected.adapter_sha1 if isinstance(expected, RunnerManifest) else str(expected)
    expected_scripts = expected.scripts if isinstance(expected, RunnerManifest) else None

    actual_scripts = compute_script_sha1s(runner_dir, required_scripts=required_scripts)
    actual_sha1 = compute_adapter_sha1(runner_dir, required_scripts=required_scripts)

    if actual_sha1 == expected_sha1:
        return AdapterCheckResult(
            unchanged=True,
            expected_sha1=expected_sha1,
            actual_sha1=actual_sha1,
            changed_scripts=(),
            reason="Runner adapter scripts match frozen adapter_sha1.",
        )

    changed: list[str] = []
    if expected_scripts is not None:
        all_names = sorted(set(expected_scripts) | set(actual_scripts))
        for name in all_names:
            if expected_scripts.get(name) != actual_scripts.get(name):
                changed.append(name)

    changed_desc = f" (changed scripts: {changed})" if changed else ""
    return AdapterCheckResult(
        unchanged=False,
        expected_sha1=expected_sha1,
        actual_sha1=actual_sha1,
        changed_scripts=tuple(changed),
        reason=(
            f"Runner adapter_sha1 drifted: expected={expected_sha1[:12]}, "
            f"actual={actual_sha1[:12]}{changed_desc}."
        ),
    )


def plan_runner_upgrade(
    old_sha: str,
    new_sha: str,
    aa_equivalent: bool,
    *,
    current_version: int = 1,
    reason: str = "",
) -> RunnerUpgradePlan:
    """Plan a controlled runner adapter version upgrade.

    If ``aa_equivalent`` is True, the upgrade bumps ``adapter_version`` cleanly without
    invalidating cached baselines (``rebaseline_required=False``). If ``aa_equivalent``
    is False, measurement semantics changed and ``rebaseline_required=True`` is enforced.
    """
    if not old_sha or not new_sha:
        raise RunnerValidationError("old_sha and new_sha must both be non-empty")

    if old_sha == new_sha:
        return RunnerUpgradePlan(
            old_sha1=old_sha,
            new_sha1=new_sha,
            changed=False,
            aa_equivalent=True,
            rebaseline_required=False,
            next_adapter_version=current_version,
            challenger_review_required=False,
            reason=reason or "Runner adapter SHA-1 is unchanged; no upgrade needed.",
        )

    if aa_equivalent:
        return RunnerUpgradePlan(
            old_sha1=old_sha,
            new_sha1=new_sha,
            changed=True,
            aa_equivalent=True,
            rebaseline_required=False,
            next_adapter_version=current_version + 1,
            challenger_review_required=True,
            reason=reason
            or (
                f"A/A-equivalent runner upgrade {old_sha[:10]} -> {new_sha[:10]}; "
                f"bumping adapter_version to {current_version + 1} without re-baselining."
            ),
        )

    return RunnerUpgradePlan(
        old_sha1=old_sha,
        new_sha1=new_sha,
        changed=True,
        aa_equivalent=False,
        rebaseline_required=True,
        next_adapter_version=current_version + 1,
        challenger_review_required=True,
        reason=reason
        or (
            f"Runner upgrade {old_sha[:10]} -> {new_sha[:10]} alters measurement semantics; "
            f"bumping adapter_version to {current_version + 1} with mandatory baseline re-anchor."
        ),
    )


__all__ = [
    "AdapterCheckResult",
    "REQUIRED_RUNNER_SCRIPTS",
    "RunnerManifest",
    "RunnerUpgradePlan",
    "RunnerValidationError",
    "bootstrap_runner_manifest",
    "check_adapter_unchanged",
    "compute_adapter_sha1",
    "compute_script_sha1s",
    "plan_runner_upgrade",
    "validate_runner_dir",
]
