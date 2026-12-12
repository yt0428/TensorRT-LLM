# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU unit tests for worktree lifecycle GC, campaign archiving, and CLI subcommands."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from agent_flow.workflows.perf_optimize_v2 import cli
from agent_flow.workflows.perf_optimize_v2.run import (
    ARCHIVE_MANIFEST_FILENAME,
    ARCHIVE_REF_PREFIX,
    GIT_BUNDLE_FILENAME,
    BlackboardStore,
    CampaignArchiveReport,
    OperatingPoint,
    WorktreeGcReport,
    archive_campaign_workspace,
    gc_terminal_worktrees,
)


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=check,
    )


def _make_git_repo(root: Path) -> tuple[Path, str]:
    repo = root / "trtllm_repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Perf Bot")
    _git(repo, "config", "user.email", "perfbot@example.com")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "src").mkdir()
    (repo / "src" / "kernel.py").write_text("def compute(x):\n    return x + 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-s", "-m", "baseline commit")
    base_sha = _git(repo, "rev-parse", "HEAD").stdout.strip()
    return repo, base_sha


def _add_worktree(repo: Path, ws: Path, task_id: str) -> Path:
    wt = ws / "worktrees" / task_id
    wt.parent.mkdir(parents=True, exist_ok=True)
    _git(repo, "worktree", "add", "-b", f"perf-opt-v2/{task_id}", str(wt), "HEAD")
    return wt


def _write_run_manifest(
    ws: Path,
    repo: Path,
    base_sha: str,
    *,
    campaign_name: str = "camp-alpha",
    scenario_sha1: str = "abc123scenario",
) -> None:
    payload = {
        "schema_version": 1,
        "campaign_name": campaign_name,
        "base_commit": base_sha,
        "scenario_sha1": scenario_sha1,
        "identity": {
            "trtllm_repo_path": str(repo),
            "arch": "sm100",
            "checkpoint_path": "/models/demo-ckpt",
            "base_ref": "main",
        },
    }
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "run_manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_graph(ws: Path, tasks: list[dict[str, Any]]) -> None:
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "graph.yaml").write_text(
        yaml.safe_dump({"tasks": tasks, "revisions": []}, sort_keys=False),
        encoding="utf-8",
    )


def test_gc_terminal_worktrees_dry_run_and_apply(tmp_path: Path) -> None:
    """Verify dry-run makes zero changes and real GC archives refs/patches while protecting live tasks."""
    repo, base_sha = _make_git_repo(tmp_path)
    ws = tmp_path / "ws-campaign"
    _write_run_manifest(ws, repo, base_sha, campaign_name="camp-alpha")

    # 1. done task with a committed optimization
    wt_done = _add_worktree(repo, ws, "t_done")
    (wt_done / "src" / "kernel.py").write_text(
        "def compute(x):\n    return x * 2  # done opt\n", encoding="utf-8"
    )
    _git(wt_done, "add", "src/kernel.py")
    _git(wt_done, "commit", "-s", "-m", "optimize compute in t_done")
    done_sha = _git(wt_done, "rev-parse", "HEAD").stdout.strip()

    # 2. failed task with a committed step AND uncommitted tracked + untracked edits
    wt_failed = _add_worktree(repo, ws, "t_failed")
    (wt_failed / "src" / "kernel.py").write_text(
        "def compute(x):\n    return x + 42  # committed attempt\n", encoding="utf-8"
    )
    _git(wt_failed, "add", "src/kernel.py")
    _git(wt_failed, "commit", "-s", "-m", "partial attempt in t_failed")
    failed_sha = _git(wt_failed, "rev-parse", "HEAD").stdout.strip()
    (wt_failed / "src" / "kernel.py").write_text(
        "def compute(x):\n    return x + 99  # dirty uncommitted edit\n", encoding="utf-8"
    )
    (wt_failed / "src" / "scratch_probe.py").write_text(
        "PROBE_MARKER = 'keep-untracked-code'\n", encoding="utf-8"
    )

    # 3. running task (must never be touched)
    wt_running = _add_worktree(repo, ws, "t_running")
    running_file = wt_running / "src" / "in_progress.py"
    running_file.write_text("WIP = True\n", encoding="utf-8")

    # 4. waiting_job task (must never be touched)
    wt_waiting = _add_worktree(repo, ws, "t_waiting")
    waiting_file = wt_waiting / "src" / "waiting_probe.py"
    waiting_file.write_text("WAITING = True\n", encoding="utf-8")

    _write_graph(
        ws,
        [
            {"id": "t_done", "kind": "optimize", "goal": "g1", "status": "done"},
            {"id": "t_failed", "kind": "optimize", "goal": "g2", "status": "failed"},
            {"id": "t_running", "kind": "optimize", "goal": "g3", "status": "running"},
            {"id": "t_waiting", "kind": "optimize", "goal": "g4", "status": "waiting_job"},
        ],
    )

    # Dry-run: must report planned actions with ZERO filesystem or git mutations.
    dry_report = gc_terminal_worktrees(ws, dry_run=True)
    assert isinstance(dry_report, WorktreeGcReport)
    assert dry_report.dry_run is True
    assert dry_report.errors == ()
    assert set(dry_report.removed) == {"t_done", "t_failed"}
    assert set(dry_report.skipped_active) == {"t_running", "t_waiting"}
    assert dry_report.archived_refs == {
        "t_done": f"{ARCHIVE_REF_PREFIX}/camp-alpha/t_done-done",
        "t_failed": f"{ARCHIVE_REF_PREFIX}/camp-alpha/t_failed-failed",
    }
    assert any(p.endswith("t_done.patch") for p in dry_report.patch_paths)
    assert any(p.endswith("t_failed.patch") for p in dry_report.patch_paths)
    assert any(p.endswith("t_failed.uncommitted.patch") for p in dry_report.patch_paths)

    assert wt_done.is_dir()
    assert wt_failed.is_dir()
    assert wt_running.is_dir()
    assert wt_waiting.is_dir()
    assert not (ws / "archive").exists()
    assert _git(repo, "for-each-ref", ARCHIVE_REF_PREFIX).stdout.strip() == ""

    # Real run: archives commits & patches, removes terminal worktrees, preserves active worktrees.
    report = gc_terminal_worktrees(ws, dry_run=False)
    assert report.dry_run is False
    assert report.errors == ()
    assert set(report.removed) == {"t_done", "t_failed"}
    assert set(report.skipped_active) == {"t_running", "t_waiting"}

    # Terminal worktrees and temporary branches are removed.
    assert not wt_done.exists()
    assert not wt_failed.exists()
    assert (
        _git(
            repo, "rev-parse", "--verify", "--quiet", "refs/heads/perf-opt-v2/t_done", check=False
        ).returncode
        != 0
    )
    assert (
        _git(
            repo, "rev-parse", "--verify", "--quiet", "refs/heads/perf-opt-v2/t_failed", check=False
        ).returncode
        != 0
    )

    # Archive refs preserve exact commits in the git object store.
    assert (
        _git(repo, "rev-parse", f"{ARCHIVE_REF_PREFIX}/camp-alpha/t_done-done").stdout.strip()
        == done_sha
    )
    assert (
        _git(repo, "rev-parse", f"{ARCHIVE_REF_PREFIX}/camp-alpha/t_failed-failed").stdout.strip()
        == failed_sha
    )

    # Patches accurately capture both committed and uncommitted (tracked + untracked) diffs.
    done_patch = ws / "archive" / "patches" / "t_done.patch"
    failed_patch = ws / "archive" / "patches" / "t_failed.patch"
    failed_uncommitted = ws / "archive" / "patches" / "t_failed.uncommitted.patch"
    assert done_patch.is_file()
    assert "return x * 2  # done opt" in done_patch.read_text(encoding="utf-8")
    assert failed_patch.is_file()
    assert "return x + 42  # committed attempt" in failed_patch.read_text(encoding="utf-8")
    assert failed_uncommitted.is_file()
    uncommitted_text = failed_uncommitted.read_text(encoding="utf-8")
    assert "return x + 99  # dirty uncommitted edit" in uncommitted_text
    assert "keep-untracked-code" in uncommitted_text

    # Active worktrees and branches remain 100% intact.
    assert wt_running.is_dir()
    assert running_file.read_text(encoding="utf-8") == "WIP = True\n"
    assert wt_waiting.is_dir()
    assert waiting_file.read_text(encoding="utf-8") == "WAITING = True\n"
    assert (
        _git(
            repo,
            "rev-parse",
            "--verify",
            "--quiet",
            "refs/heads/perf-opt-v2/t_running",
            check=False,
        ).returncode
        == 0
    )
    assert (
        _git(
            repo,
            "rev-parse",
            "--verify",
            "--quiet",
            "refs/heads/perf-opt-v2/t_waiting",
            check=False,
        ).returncode
        == 0
    )

    # Serialization check.
    as_dict = report.to_dict()
    assert as_dict["removed"] == list(report.removed)
    assert as_dict["skipped_active"] == list(report.skipped_active)
    assert as_dict["archived_refs"] == report.archived_refs
    assert as_dict["dry_run"] is False


def test_gc_guards_active_async_job_pending_and_task_ids_filter(tmp_path: Path) -> None:
    """Ensure active async_job.json blocks GC even on terminal status and task_ids scopes removal."""
    repo, base_sha = _make_git_repo(tmp_path)
    ws = tmp_path / "ws-guard"
    spool = tmp_path / "spool"
    (spool / "done").mkdir(parents=True)
    _write_run_manifest(ws, repo, base_sha, campaign_name="guard-camp")

    wt_async = _add_worktree(repo, ws, "t_async_done")
    wt_abandoned = _add_worktree(repo, ws, "t_abandoned")
    wt_pending = _add_worktree(repo, ws, "t_pending")
    wt_other_done = _add_worktree(repo, ws, "t_other_done")

    # Active async_job.json with no <spool>/done/job-99.rc yet.
    async_path = ws / "tasks" / "t_async_done" / "async_job.json"
    async_path.parent.mkdir(parents=True, exist_ok=True)
    async_path.write_text(
        json.dumps(
            {"task_id": "t_async_done", "job_id": "job-99", "spool": str(spool), "phase": "bench"}
        ),
        encoding="utf-8",
    )

    graph_tasks = [
        {"id": "t_async_done", "status": "done"},
        {"id": "t_abandoned", "status": "abandoned"},
        {"id": "t_pending", "status": "pending"},
        {"id": "t_other_done", "status": "done"},
    ]

    # Restrict via task_ids: t_other_done must remain untouched; t_async_done and t_pending skipped.
    rep1 = gc_terminal_worktrees(
        ws,
        repo_path=repo,
        graph_tasks=graph_tasks,
        campaign_name="guard-camp",
        task_ids=["t_async_done", "t_abandoned", "t_pending"],
    )
    assert rep1.errors == ()
    assert rep1.removed == ("t_abandoned",)
    assert set(rep1.skipped_active) == {"t_async_done", "t_pending"}
    assert not wt_abandoned.exists()
    assert wt_async.is_dir()
    assert wt_pending.is_dir()
    assert wt_other_done.is_dir()

    # Once the spool job completes (done/job-99.rc appears), GC can safely reclaim t_async_done.
    (spool / "done" / "job-99.rc").write_text("0\n", encoding="utf-8")
    rep2 = gc_terminal_worktrees(
        ws,
        repo_path=repo,
        graph_tasks=graph_tasks,
        campaign_name="guard-camp",
        task_ids=["t_async_done"],
    )
    assert rep2.errors == ()
    assert rep2.removed == ("t_async_done",)
    assert rep2.skipped_active == ()
    assert not wt_async.exists()
    assert wt_pending.is_dir()
    assert wt_other_done.is_dir()


def test_archive_campaign_workspace_lightweight_exclusions_and_verified_bundle(
    tmp_path: Path,
) -> None:
    """Verify full campaign archival, secret/large exclusions, manifest index, and git bundle verify."""
    repo, base_sha = _make_git_repo(tmp_path)
    ws = tmp_path / "ws-archive-test"
    _write_run_manifest(
        ws,
        repo,
        base_sha,
        campaign_name="campaign-pack",
        scenario_sha1="deadbeef1234",
    )

    # Create one terminal worktree (with commit) and one active worktree.
    wt_done = _add_worktree(repo, ws, "t1")
    (wt_done / "src" / "kernel.py").write_text(
        "def compute(x):\n    return x * 8\n", encoding="utf-8"
    )
    _git(wt_done, "add", "src/kernel.py")
    _git(wt_done, "commit", "-s", "-m", "t1 8x optimization")
    t1_sha = _git(wt_done, "rev-parse", "HEAD").stdout.strip()

    wt_live = _add_worktree(repo, ws, "t_live")
    (wt_live / "src" / "live.py").write_text("LIVE = 1\n", encoding="utf-8")

    _write_graph(
        ws,
        [
            {"id": "t1", "kind": "optimize", "goal": "speed up kernel", "status": "done"},
            {"id": "t_live", "kind": "optimize", "goal": "still running", "status": "running"},
        ],
    )

    # Top-level core files
    (ws / "optimization_report.md").write_text(
        "# Optimization Report\n+15% tok/s\n", encoding="utf-8"
    )
    (ws / "milestones.jsonl").write_text('{"event": "baseline_done"}\n', encoding="utf-8")
    (ws / "planner_events.json").write_text(
        json.dumps({"events": [{"kind": "done"}]}), encoding="utf-8"
    )

    # Blackboard files
    store = BlackboardStore(ws)
    store.upsert_point(
        OperatingPoint(
            id="p1",
            regime="throughput",
            deployment="agg",
            topology="tp4",
            gpus=4,
            concurrency=64,
            config_hash="cfg1",
            status="verified",
            x_value=50.0,
            y_value=1200.0,
            commit_sha=t1_sha,
        ),
        commit_sha=t1_sha,
    )
    store.save_ledger(
        {"items": [{"id": "l1", "status": "verified"}, {"id": "l2", "status": "verified"}]}
    )
    (ws / "blackboard" / "index.yaml").write_text(
        "tasks:\n  t1: tasks/t1/dossier.md\n", encoding="utf-8"
    )
    store.append_falsified({"hypothesis_id": "h1", "task_id": "t0", "summary": "no gain"})

    # Ops memory files
    ops_dir = ws / "ops_memory"
    ops_dir.mkdir()
    for fname, body in (
        ("cluster_health.yaml", "healthy: true\n"),
        ("bad_nodes.yaml", "nodes: []\n"),
        ("env_quirks.yaml", "quirks:\n  - warmup_needed\n"),
        ("recipes.yaml", "recipes: []\n"),
        ("retrospective.md", "# Retrospective\nGood run.\n"),
    ):
        (ops_dir / fname).write_text(body, encoding="utf-8")

    # Receipts (valid + secret files that must be strictly excluded)
    receipts_dir = ws / "receipts"
    receipts_dir.mkdir()
    (receipts_dir / "t1.json").write_text(
        json.dumps({"task_id": "t1", "ok": True}), encoding="utf-8"
    )
    (receipts_dir / "service.key").write_text("PRIVATE-KEY-MATERIAL\n", encoding="utf-8")
    (receipts_dir / "cert.pem").write_text("DUMMY-PEM-CERT-PAYLOAD\n", encoding="utf-8")
    (receipts_dir / "api_token.json").write_text('{"token": "secret-val"}\n', encoding="utf-8")
    (receipts_dir / "my_secret.yaml").write_text("secret: top\n", encoding="utf-8")
    (ws / ".receipt_hmac_key").write_bytes(b"0123456789abcdef0123456789abcdef")
    (ws / ".receipt_hmac.key").write_bytes(b"fedcba9876543210fedcba9876543210")

    # Task dossiers, postmortems, receipts, and heavy profiling artifacts
    t1_dir = ws / "tasks" / "t1"
    t1_dir.mkdir(parents=True)
    (t1_dir / "dossier.md").write_text("# Task t1 Dossier\nKernel optimized.\n", encoding="utf-8")
    (t1_dir / "postmortem.md").write_text("# Postmortem\nNone.\n", encoding="utf-8")
    (t1_dir / "bench.receipt.yaml").write_text("task_id: t1\nstatus: ok\n", encoding="utf-8")

    t2_nested = ws / "tasks" / "t2" / "round1"
    t2_nested.mkdir(parents=True)
    (t2_nested / "dossier.md").write_text("# Task t2 Nested Dossier\n", encoding="utf-8")

    nsys_bytes = b"FAKE-NSYS-BINARY-PAYLOAD-0001"
    sqlite_bytes = b"SQLite format 3\x00fake-db-content"
    profile_jsonl_bytes = b'{"req": 1, "ttft_ms": 12.3}\n{"req": 2, "ttft_ms": 13.1}\n'
    timeslices_bytes = b"ts,tok_s\n0,1000\n1,1100\n"
    (t1_dir / "trace.nsys-rep").write_bytes(nsys_bytes)
    (t1_dir / "trace.sqlite").write_bytes(sqlite_bytes)
    (t1_dir / "trace.sqlite-wal").write_bytes(b"wal-bytes")
    (t1_dir / "trace.sqlite-shm").write_bytes(b"shm-bytes")
    (t1_dir / "aiperf_profile_export.jsonl").write_bytes(profile_jsonl_bytes)
    (t1_dir / "metrics_timeslices_0.csv").write_bytes(timeslices_bytes)

    # Blacklisted runtime control dirs/files
    (ws / "dispatch").mkdir()
    (ws / "dispatch" / "orchestrator.heartbeat").write_text("12345\n", encoding="utf-8")
    (ws / "inbox").mkdir()
    (ws / "inbox" / "note.txt").write_text("steer\n", encoding="utf-8")
    (ws / "outbox").mkdir()
    (ws / "outbox" / "reply.txt").write_text("ack\n", encoding="utf-8")
    (ws / "launcher.pid").write_text("99999\n", encoding="utf-8")

    # Dry-run must leave dest uncreated and workspace untouched.
    dest_dry = tmp_path / "archive_dry"
    dry_report = archive_campaign_workspace(ws, dest_dry, dry_run=True)
    assert isinstance(dry_report, CampaignArchiveReport)
    assert dry_report.dry_run is True
    assert dry_report.errors == ()
    assert not dest_dry.exists()
    assert wt_done.is_dir()

    # Real archive run.
    dest = tmp_path / "archive_out"
    report = archive_campaign_workspace(
        ws,
        dest,
        run_gc_first=True,
        include_git_bundle=True,
        dry_run=False,
    )
    assert report.dry_run is False
    assert report.errors == ()
    assert not wt_done.exists()
    assert wt_live.is_dir()

    # Verify manifest.yaml completeness and accuracy.
    manifest_file = dest / ARCHIVE_MANIFEST_FILENAME
    assert manifest_file.is_file()
    manifest = yaml.safe_load(manifest_file.read_text(encoding="utf-8"))
    assert manifest["campaign_name"] == "campaign-pack"
    assert manifest["source_workspace"] == str(ws.resolve())
    assert manifest["repo_path"] == str(repo.resolve())
    assert manifest["scenario_sha1"] == "deadbeef1234"
    assert manifest["base_commit"] == base_sha
    assert manifest["final_head"] == base_sha
    assert manifest["frontier_version"] == 2
    assert manifest["ledger_items"] == 2
    assert manifest["gc_summary"]["removed"] == ["t1"]
    assert manifest["gc_summary"]["skipped_active"] == ["t_live"]

    # Verify lightweight assets were packaged.
    for rel in (
        "optimization_report.md",
        "graph.yaml",
        "run_manifest.json",
        "milestones.jsonl",
        "planner_events.json",
        "blackboard/frontier.yaml",
        "blackboard/ledger.yaml",
        "blackboard/index.yaml",
        "blackboard/falsified.jsonl",
        "ops_memory/cluster_health.yaml",
        "ops_memory/bad_nodes.yaml",
        "ops_memory/env_quirks.yaml",
        "ops_memory/recipes.yaml",
        "ops_memory/retrospective.md",
        "receipts/t1.json",
        "dossiers/t1.md",
        "dossiers/t1.postmortem.md",
        "dossiers/t1/bench.receipt.yaml",
        "dossiers/t2.md",
        "patches/t1.patch",
        GIT_BUNDLE_FILENAME,
    ):
        assert (dest / rel).is_file(), f"expected archived asset missing: {rel}"

    # Verify strict exclusions: NO secrets, heavy artifacts, or runtime dirs anywhere in dest.
    archived_rel_paths = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}
    for forbidden in (
        ".receipt_hmac_key",
        ".receipt_hmac.key",
        "receipts/service.key",
        "receipts/cert.pem",
        "receipts/api_token.json",
        "receipts/my_secret.yaml",
        "launcher.pid",
    ):
        assert forbidden not in archived_rel_paths
    assert not any(
        p.startswith(("worktrees/", "dispatch/", "inbox/", "outbox/")) for p in archived_rel_paths
    )
    assert not any(
        p.endswith(
            (
                ".nsys-rep",
                ".sqlite",
                ".sqlite-wal",
                ".sqlite-shm",
                "profile_export.jsonl",
                ".key",
                ".pem",
            )
        )
        for p in archived_rel_paths
    )
    assert not any("timeslices" in p for p in archived_rel_paths)

    # Verify excluded_secret_files recorded accurately.
    recorded_secrets = set(manifest["excluded_secret_files"])
    assert {
        ".receipt_hmac_key",
        ".receipt_hmac.key",
        "receipts/service.key",
        "receipts/cert.pem",
        "receipts/api_token.json",
        "receipts/my_secret.yaml",
    }.issubset(recorded_secrets)

    # Verify large_artifact_index recorded exact paths, byte sizes, and SHA-256 digests.
    by_rel = {entry["path"]: entry for entry in manifest["large_artifact_index"]}
    assert by_rel["tasks/t1/trace.nsys-rep"]["size_bytes"] == len(nsys_bytes)
    assert by_rel["tasks/t1/trace.nsys-rep"]["sha256"] == hashlib.sha256(nsys_bytes).hexdigest()
    assert by_rel["tasks/t1/trace.nsys-rep"]["source_path"] == str(
        (t1_dir / "trace.nsys-rep").resolve()
    )
    assert by_rel["tasks/t1/trace.sqlite"]["size_bytes"] == len(sqlite_bytes)
    assert by_rel["tasks/t1/aiperf_profile_export.jsonl"]["size_bytes"] == len(profile_jsonl_bytes)
    assert (
        by_rel["tasks/t1/aiperf_profile_export.jsonl"]["sha256"]
        == hashlib.sha256(profile_jsonl_bytes).hexdigest()
    )
    assert by_rel["tasks/t1/metrics_timeslices_0.csv"]["size_bytes"] == len(timeslices_bytes)
    assert "tasks/t1/trace.sqlite-wal" in by_rel
    assert "tasks/t1/trace.sqlite-shm" in by_rel

    # Verify git-refs.bundle is genuinely verifiable and restorable in a fresh empty git repo.
    bundle_path = dest / GIT_BUNDLE_FILENAME
    verify_repo = tmp_path / "offline_restore_repo"
    verify_repo.mkdir()
    _git(verify_repo, "init", "-q")
    verify_res = _git(verify_repo, "bundle", "verify", str(bundle_path))
    assert verify_res.returncode == 0
    heads_out = _git(verify_repo, "bundle", "list-heads", str(bundle_path)).stdout
    expected_ref = f"{ARCHIVE_REF_PREFIX}/campaign-pack/t1-done"
    assert f"{t1_sha} {expected_ref}" in heads_out
    assert f"{base_sha} HEAD" in heads_out
    _git(verify_repo, "fetch", str(bundle_path), f"{expected_ref}:{expected_ref}")
    assert _git(verify_repo, "rev-parse", expected_ref).stdout.strip() == t1_sha


def test_cli_gc_and_archive_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Smoke-test ``perf-opt-v2 gc`` and ``perf-opt-v2 archive`` via ``cli.main``."""
    assert "gc" in cli.SUBCOMMANDS
    assert "archive" in cli.SUBCOMMANDS

    repo, base_sha = _make_git_repo(tmp_path)
    ws = tmp_path / "ws-cli"
    _write_run_manifest(ws, repo, base_sha, campaign_name="cli-camp")

    wt_done = _add_worktree(repo, ws, "t_cli_done")
    (wt_done / "src" / "kernel.py").write_text(
        "def compute(x):\n    return x + 100\n", encoding="utf-8"
    )
    _git(wt_done, "add", "src/kernel.py")
    _git(wt_done, "commit", "-s", "-m", "cli test commit")

    _write_graph(ws, [{"id": "t_cli_done", "kind": "optimize", "goal": "cli", "status": "done"}])
    (ws / "optimization_report.md").write_text("# CLI Report\n", encoding="utf-8")

    # 1. gc --dry-run --json
    with pytest.raises(SystemExit) as exc:
        cli.main(["gc", "--workspace", str(ws), "--dry-run", "--json"])
    assert exc.value.code == 0
    gc_dry = json.loads(capsys.readouterr().out)
    assert gc_dry["dry_run"] is True
    assert gc_dry["removed"] == ["t_cli_done"]
    assert wt_done.is_dir()

    # 2. gc --json (real apply)
    with pytest.raises(SystemExit) as exc:
        cli.main(["gc", "--workspace", str(ws), "--repo", str(repo), "--json"])
    assert exc.value.code == 0
    gc_real = json.loads(capsys.readouterr().out)
    assert gc_real["dry_run"] is False
    assert gc_real["removed"] == ["t_cli_done"]
    assert not wt_done.exists()

    # 3. archive --dry-run --json
    dest_dry = tmp_path / "cli_archive_dry"
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "archive",
                "--workspace",
                str(ws),
                "--dest",
                str(dest_dry),
                "--dry-run",
                "--json",
            ]
        )
    assert exc.value.code == 0
    arc_dry = json.loads(capsys.readouterr().out)
    assert arc_dry["dry_run"] is True
    assert not dest_dry.exists()

    # 4. archive --no-gc --json (with git bundle)
    dest_real = tmp_path / "cli_archive_real"
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "archive",
                "--workspace",
                str(ws),
                "--dest",
                str(dest_real),
                "--repo",
                str(repo),
                "--no-gc",
                "--json",
            ]
        )
    assert exc.value.code == 0
    arc_real = json.loads(capsys.readouterr().out)
    assert arc_real["dry_run"] is False
    assert arc_real["gc_summary"] is None
    assert (dest_real / ARCHIVE_MANIFEST_FILENAME).is_file()
    assert (dest_real / GIT_BUNDLE_FILENAME).is_file()
    verify_res = _git(repo, "bundle", "verify", str(dest_real / GIT_BUNDLE_FILENAME))
    assert verify_res.returncode == 0

    # 5. archive --no-gc --no-bundle (human summary mode)
    dest_no_bundle = tmp_path / "cli_archive_nobundle"
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "archive",
                "--workspace",
                str(ws),
                "--dest",
                str(dest_no_bundle),
                "--no-gc",
                "--no-bundle",
            ]
        )
    assert exc.value.code == 0
    out_text = capsys.readouterr().out
    assert "campaign archive (archived):" in out_text
    assert not (dest_no_bundle / GIT_BUNDLE_FILENAME).exists()


def test_gc_handles_unregistered_worktree_and_refuses_symlink_escape(tmp_path: Path) -> None:
    """Verify fallback rmtree works inside worktrees/ while symlinks outside are refused."""
    repo, base_sha = _make_git_repo(tmp_path)
    ws = tmp_path / "ws-edge"
    _write_run_manifest(ws, repo, base_sha, campaign_name="edge-camp")

    # Plain unregistered directory inside worktrees/ (e.g., partial leftover without .git).
    orphan_wt = ws / "worktrees" / "t_orphan"
    orphan_wt.mkdir(parents=True)
    (orphan_wt / "leftover.txt").write_text("stale\n", encoding="utf-8")

    # Symlink pointing outside worktrees/ must be refused and target preserved.
    outside_dir = tmp_path / "do_not_delete"
    outside_dir.mkdir()
    outside_marker = outside_dir / "precious.txt"
    outside_marker.write_text("keep\n", encoding="utf-8")
    escape_link = ws / "worktrees" / "t_escape"
    escape_link.symlink_to(outside_dir)

    report = gc_terminal_worktrees(
        ws,
        repo_path=repo,
        graph_tasks=[
            {"id": "t_orphan", "status": "failed"},
            {"id": "t_escape", "status": "done"},
        ],
        campaign_name="edge-camp",
    )
    assert report.removed == ("t_orphan",)
    assert not orphan_wt.exists()
    assert len(report.errors) == 1
    assert "t_escape" in report.errors[0]
    assert outside_marker.read_text(encoding="utf-8") == "keep\n"
