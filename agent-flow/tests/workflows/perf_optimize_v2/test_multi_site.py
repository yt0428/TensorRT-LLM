# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for perf_optimize_v2.execution.multi_site."""

from __future__ import annotations

import errno
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

from agent_flow.workflows.perf_optimize_v2.execution.lease_bridge import (
    SUBMITTED_LEASES_FILENAME,
    BrokerLeaseBackend,
    CommandOutput,
    LeaseDemandDecision,
    LeaseSpec,
    LeaseSupervisor,
)
from agent_flow.workflows.perf_optimize_v2.execution.multi_site import (
    DEFAULT_MAINTENANCE_MAX_COOLDOWN_S,
    DEFAULT_MAINTENANCE_UNAVAILABLE_TTL_S,
    DEFAULT_MIN_PROBE_INTERVAL_S,
    DEFAULT_MOUNT_UNREACHABLE_TTL_S,
    DEFAULT_PENDING_QUEUE_FAILOVER_COOLDOWN_S,
    MAINTENANCE_BACKOFF_SCHEDULE_S,
    MAINTENANCE_NODE_STATES,
    MAINTENANCE_REASON_TOKENS,
    SITE_MAINTENANCE_FILENAME,
    AdaptiveSiteRouter,
    MultiSiteSpoolExecutor,
    SiteEndpoint,
    SiteQueueSnapshot,
    is_maintenance_reason,
    parse_sinfo_squeue_snapshot,
)
from agent_flow.workflows.perf_optimize_v2.execution.remote_spool import (
    MountedSharedSpoolExecutor,
    MountPathMapper,
    RemoteSpoolConfig,
)
from agent_flow.workflows.perf_optimize_v2.run.orchestrator import JobPollResult
from agent_flow.workflows.perf_optimize_v2.run.workflow import _fn_accepts_param, _invoke_flexible


def _write_watcher(
    spool_dir: Path,
    watcher_id: str,
    *,
    alive_epoch: float,
    free: Sequence[str] = ("0", "1", "2", "3"),
    devices: Sequence[str] = ("0", "1", "2", "3"),
    ends_at_epoch: float | None = None,
    remaining_s: float | None = None,
    slurm_job: str = "1001",
    quarantined: Sequence[str] = (),
    handover: Mapping[str, Any] | None = None,
    lead: bool = False,
) -> Path:
    watchers_dir = spool_dir / "watchers"
    watchers_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "watcher": watcher_id,
        "alive_epoch": alive_epoch,
        "devices": list(devices),
        "free": list(free),
        "slurm_job": slurm_job,
    }
    if ends_at_epoch is not None:
        payload["ends_at_epoch"] = ends_at_epoch
    if remaining_s is not None:
        payload["remaining_s"] = remaining_s
    if quarantined:
        payload["quarantined"] = list(quarantined)
    if handover is not None:
        payload["handover"] = dict(handover)
    if lead:
        payload["lead"] = True
    target = watchers_dir / f"{watcher_id}.json"
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def _make_mounted_executor(
    tmp_path: Path,
    site_id: str,
    *,
    gpus_per_node: int = 4,
) -> tuple[MountedSharedSpoolExecutor, Path, str]:
    local_root = tmp_path / f"mnt-{site_id}"
    remote_root = f"/shared/{site_id}/perf-opt"
    remote_spool = f"{remote_root}/spools/bench"
    local_spool = local_root / "spools" / "bench"
    for sub in ("pending", "running", "done", "logs", "cancel", "watchers"):
        (local_spool / sub).mkdir(parents=True, exist_ok=True)
    (local_root / "runs").mkdir(parents=True, exist_ok=True)
    (local_root / "stage").mkdir(parents=True, exist_ok=True)

    mapper = MountPathMapper(((remote_root, str(local_root)),))
    cfg = RemoteSpoolConfig(
        lease_job_id="10001",
        remote_root=remote_root,
        spool_dir=remote_spool,
        gpus_per_node=gpus_per_node,
        storage_mode="shared_fs",
        mount_map={remote_root: str(local_root)},
    )
    executor = MountedSharedSpoolExecutor(cfg, mount_map=mapper, spool_dir=remote_spool)
    return executor, local_spool, remote_spool


def _make_runner_dir(tmp_path: Path) -> Path:
    runner_dir = tmp_path / "runner"
    runner_dir.mkdir(parents=True, exist_ok=True)
    for name in ("launch_server.sh", "run_bench.sh", "run_accuracy.sh", "run_profile.sh"):
        script = runner_dir / name
        script.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
        script.chmod(0o755)
    return runner_dir


class _FakeSpoolExecutor:
    """Lightweight stub executor for verifying facade delegation across all phases."""

    def __init__(
        self,
        site_id: str,
        spool_dir: str,
        *,
        gpus_per_node: int = 4,
        lease_decision: Any = None,
        lease_error: Exception | None = None,
        orphan_cancelled: Sequence[str] = (),
    ) -> None:
        self.site_id = site_id
        self.default_spool_dir = spool_dir
        self._gpus_per_node = gpus_per_node
        self._lease_decision = lease_decision
        self._lease_error = lease_error
        self._orphan_cancelled = list(orphan_cancelled)
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._counter = 0

    def free_gpus(self) -> int:
        return self._gpus_per_node

    def _next_job_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}-{self.site_id}-{self._counter}"

    def submit_sweep_plan(self, task: Any, **kwargs: Any) -> dict[str, Any]:
        jid = self._next_job_id("sweep")
        self.calls.append(("submit_sweep_plan", {"task": task, "job_id": jid, **kwargs}))
        return {"job_id": jid, "spool": self.default_spool_dir, "phase": "sweep_plan"}

    def collect_sweep_plan(
        self, meta: Mapping[str, Any], *, rc: int | None = None
    ) -> dict[str, Any]:
        self.calls.append(("collect_sweep_plan", {"meta": dict(meta), "rc": rc}))
        return {
            "ok": True,
            "rc": 0 if rc is None else rc,
            "raw_result_paths": [f"/out/{self.site_id}/sweep.json"],
            "artifacts": {"log_path": f"{self.default_spool_dir}/logs/{meta['job_id']}.log"},
        }

    def submit_bench_candidate(self, task: Any, **kwargs: Any) -> dict[str, Any]:
        jid = self._next_job_id("bench")
        self.calls.append(("submit_bench_candidate", {"task": task, "job_id": jid, **kwargs}))
        return {"job_id": jid, "spool": self.default_spool_dir, "phase": "bench_candidate"}

    def collect_bench_candidate(
        self, meta: Mapping[str, Any], *, rc: int | None = None
    ) -> dict[str, Any]:
        self.calls.append(("collect_bench_candidate", {"meta": dict(meta), "rc": rc}))
        return {
            "ok": True,
            "rc": 0 if rc is None else rc,
            "raw_result_paths": [f"/out/{self.site_id}/bench.json"],
            "artifacts": {"out_dir": str(meta.get("out_dir", ""))},
        }

    def run_bench_candidate(self, task: Any, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("run_bench_candidate", {"task": task, **kwargs}))
        return {"ok": True, "rc": 0, "artifacts": {"mode": "sync_bench"}}

    def submit_profile_capture(self, task: Any, **kwargs: Any) -> dict[str, Any]:
        jid = self._next_job_id("profile")
        self.calls.append(("submit_profile_capture", {"task": task, "job_id": jid, **kwargs}))
        return {"job_id": jid, "spool": self.default_spool_dir, "phase": "profile_capture"}

    def collect_profile_capture(
        self, meta: Mapping[str, Any], *, rc: int | None = None
    ) -> dict[str, Any]:
        self.calls.append(("collect_profile_capture", {"meta": dict(meta), "rc": rc}))
        return {
            "ok": True,
            "rc": 0 if rc is None else rc,
            "artifacts": {"trace_path": "t.nsys-rep"},
        }

    def run_profile_capture(self, task: Any, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("run_profile_capture", {"task": task, **kwargs}))
        return {"ok": True, "rc": 0, "artifacts": {"mode": "sync_profile"}}

    def submit_milestone_reconcile(self, task: Any, **kwargs: Any) -> dict[str, Any]:
        jid = self._next_job_id("milestone")
        self.calls.append(("submit_milestone_reconcile", {"task": task, "job_id": jid, **kwargs}))
        return {"job_id": jid, "spool": self.default_spool_dir, "phase": "milestone_reconcile"}

    def collect_milestone_reconcile(
        self, meta: Mapping[str, Any], *, rc: int | None = None
    ) -> dict[str, Any]:
        self.calls.append(("collect_milestone_reconcile", {"meta": dict(meta), "rc": rc}))
        return {"ok": True, "rc": 0 if rc is None else rc, "artifacts": {"mode": "l2"}}

    def run_milestone_reconcile(self, task: Any, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("run_milestone_reconcile", {"task": task, **kwargs}))
        return {"ok": True, "rc": 0, "artifacts": {"mode": "sync_milestone"}}

    def poll_job(self, task: Any, job_id: str, spool: str = "") -> JobPollResult:
        self.calls.append(("poll_job", {"task": task, "job_id": job_id, "spool": spool}))
        return JobPollResult(done=True, rc=0, detail=f"done on {self.site_id}")

    def reconcile_orphaned_pending(
        self, active_job_ids: Sequence[str], *, reason: str = ""
    ) -> list[str]:
        self.calls.append(
            ("reconcile_orphaned_pending", {"active": list(active_job_ids), "reason": reason})
        )
        return [jid for jid in self._orphan_cancelled if jid not in active_job_ids]

    def ensure_capacity_for_pending(self, *, now: float | None = None) -> Any:
        self.calls.append(("ensure_capacity_for_pending", {"now": now}))
        if self._lease_error is not None:
            raise self._lease_error
        return self._lease_decision or LeaseDemandDecision(action="NOOP", reason="idle")


# ---------------------------------------------------------------------------
# 1. Validation & Probe Caching / Throttling / Degradation
# ---------------------------------------------------------------------------


def test_validation_errors() -> None:
    fake = _FakeSpoolExecutor("site-a", "/shared/site-a/spool")
    with pytest.raises(ValueError, match="non-empty"):
        AdaptiveSiteRouter([])
    with pytest.raises(ValueError, match="duplicate site_id"):
        AdaptiveSiteRouter([SiteEndpoint("site-a", fake), SiteEndpoint("site-a", fake)])
    with pytest.raises(ValueError, match="site_id"):
        SiteEndpoint("  ", fake)
    with pytest.raises(ValueError, match="gpus_per_node"):
        SiteEndpoint("site-a", fake, gpus_per_node=0)
    with pytest.raises(ValueError, match="min_probe_interval_s"):
        SiteEndpoint("site-a", fake, min_probe_interval_s=-1.0)


def test_probe_throttling_and_zero_network_watcher_refresh(tmp_path: Path) -> None:
    exec_a, local_spool_a, _ = _make_mounted_executor(tmp_path, "site-a")
    probe_calls = 0

    def _probe_a() -> SiteQueueSnapshot:
        nonlocal probe_calls
        probe_calls += 1
        return SiteQueueSnapshot(
            site_id="site-a",
            healthy=True,
            idle_nodes=probe_calls,
            schedulable_pending_jobs=5,
            schedulable_pending_nodes=5,
            fairshare=0.7,
        )

    assert DEFAULT_MIN_PROBE_INTERVAL_S == pytest.approx(180.0)
    ep_a = SiteEndpoint(
        site_id="site-a",
        spool_executor=exec_a,
        queue_probe_fn=_probe_a,
    )
    assert ep_a.min_probe_interval_s == pytest.approx(180.0)
    router = AdaptiveSiteRouter([ep_a])

    snap1 = router.probe_site("site-a", now=1000.0)
    assert probe_calls == 1
    assert snap1.idle_nodes == 1
    assert snap1.alive_watchers == 0

    # High-frequency calls inside min_probe_interval_s (180s) hit cache without invoking probe.
    for ts in (1005.0, 1090.0, 1179.9):
        cached = router.probe_site("site-a", now=ts)
        assert cached.idle_nodes == 1
    assert probe_calls == 1

    # A new local watcher appears during cooldown: picked up with zero extra queue_probe_fn calls.
    _write_watcher(
        local_spool_a,
        "w-01",
        alive_epoch=1100.0,
        free=("0", "1", "2", "3"),
        ends_at_epoch=1110.0 + 3600.0,
    )
    snap_with_watcher = router.probe_site("site-a", now=1110.0)
    assert probe_calls == 1
    assert snap_with_watcher.alive_watchers == 1
    assert snap_with_watcher.alive_free_gpus == 4
    assert snap_with_watcher.alive_max_remaining_s == pytest.approx(3600.0)

    # Once min_probe_interval_s (180s) elapses, queue_probe_fn runs again.
    snap2 = router.probe_site("site-a", now=1180.0)
    assert probe_calls == 2
    assert snap2.idle_nodes == 2
    assert snap2.alive_watchers == 1

    # force=True bypasses cooldown immediately.
    snap3 = router.probe_site("site-a", force=True, now=1185.0)
    assert probe_calls == 3
    assert snap3.idle_nodes == 3


def test_probe_exception_degradation_and_recovery() -> None:
    fake_a = _FakeSpoolExecutor("site-a", "/shared/site-a/spool")
    fake_b = _FakeSpoolExecutor("site-b", "/shared/site-b/spool")

    mode_a = {"state": "ok"}

    def _probe_a() -> SiteQueueSnapshot:
        if mode_a["state"] == "fail":
            raise RuntimeError("ssh helper rate limited")
        if mode_a["state"] == "bad_type":
            return {"not": "a snapshot"}  # type: ignore[return-value]
        return SiteQueueSnapshot(site_id="site-a", healthy=True, idle_nodes=6, fairshare=0.8)

    def _probe_b() -> SiteQueueSnapshot:
        raise TimeoutError("slurmctld timeout")

    router = AdaptiveSiteRouter(
        [
            SiteEndpoint("site-a", fake_a, min_probe_interval_s=90.0, queue_probe_fn=_probe_a),
            SiteEndpoint("site-b", fake_b, min_probe_interval_s=90.0, queue_probe_fn=_probe_b),
        ],
        unhealthy_after_failures=2,
    )

    # Cold-start failure on site-b immediately marks healthy=False without crashing.
    snap_b = router.probe_site("site-b", now=100.0)
    assert snap_b.healthy is False
    assert "TimeoutError" in snap_b.detail

    # Warm up site-a as healthy first.
    snap_a_ok = router.probe_site("site-a", now=100.0)
    assert snap_a_ok.healthy is True
    assert snap_a_ok.idle_nodes == 6

    # 1st transient failure on previously healthy site-a degrades safely (still healthy=True).
    mode_a["state"] = "fail"
    snap_a_f1 = router.probe_site("site-a", now=200.0)
    assert snap_a_f1.healthy is True
    assert snap_a_f1.idle_nodes == 6
    assert "1 consecutive" in snap_a_f1.detail

    # 2nd consecutive failure flips site-a to healthy=False.
    snap_a_f2 = router.probe_site("site-a", now=300.0)
    assert snap_a_f2.healthy is False
    assert "2 consecutive" in snap_a_f2.detail

    # When all probes are unhealthy, select_site gracefully falls back to first configured site.
    fallback_sel = router.select_site(4, 1800, now=310.0)
    assert fallback_sel.tier == "fallback"
    assert fallback_sel.site_id == "site-a"
    assert "unhealthy" in fallback_sel.reason

    # Subsequent probe success restores healthy=True and resets failure counter.
    mode_a["state"] = "ok"
    snap_a_recovered = router.probe_site("site-a", now=400.0)
    assert snap_a_recovered.healthy is True
    assert snap_a_recovered.idle_nodes == 6

    # Bad return type is also caught cleanly without crashing.
    mode_a["state"] = "bad_type"
    snap_bad_1 = router.probe_site("site-a", force=True, now=410.0)
    snap_bad_2 = router.probe_site("site-a", force=True, now=420.0)
    assert snap_bad_1.healthy is True
    assert snap_bad_2.healthy is False
    assert "TypeError" in snap_bad_2.detail


def test_probe_site_thread_safe_no_stampede() -> None:
    fake = _FakeSpoolExecutor("site-a", "/shared/site-a/spool")
    call_count = 0
    counter_lock = threading.Lock()

    def _slow_probe() -> SiteQueueSnapshot:
        nonlocal call_count
        time.sleep(0.03)
        with counter_lock:
            call_count += 1
        return SiteQueueSnapshot(site_id="site-a", healthy=True, idle_nodes=8)

    router = AdaptiveSiteRouter(
        [SiteEndpoint("site-a", fake, min_probe_interval_s=90.0, queue_probe_fn=_slow_probe)]
    )
    results: list[SiteQueueSnapshot] = []
    errors: list[Exception] = []

    def _worker() -> None:
        try:
            results.append(router.probe_site("site-a", now=500.0))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(results) == 8
    assert call_count == 1
    assert all(r.idle_nodes == 8 for r in results)


# ---------------------------------------------------------------------------
# 2. Tier 1 (instant_free_watcher) & Tier 2 (fastest_queue) Routing
# ---------------------------------------------------------------------------


def test_tier1_prefers_instant_free_watcher_and_checks_handover_margin(tmp_path: Path) -> None:
    exec_a, spool_a, _ = _make_mounted_executor(tmp_path, "site-a")
    exec_b, spool_b, _ = _make_mounted_executor(tmp_path, "site-b")
    exec_c, spool_c, _ = _make_mounted_executor(tmp_path, "site-c")

    now = 2000.0
    # site-a: alive watcher with 4 free GPUs, 3600s remaining (plenty for 1800s + 180s).
    _write_watcher(spool_a, "wa", alive_epoch=now - 5, free=("0", "1", "2", "3"), remaining_s=3600)
    # site-b: alive watcher with 4 free GPUs, 5400s remaining (more time left -> wins Tier 1).
    _write_watcher(spool_b, "wb", alive_epoch=now - 5, free=("0", "1", "2", "3"), remaining_s=5400)
    # site-c: 100 idle Slurm nodes, but watcher only has 1900s left (< 1800 + 180 = 1980s).
    _write_watcher(spool_c, "wc", alive_epoch=now - 5, free=("0", "1", "2", "3"), remaining_s=1900)

    router = AdaptiveSiteRouter(
        [
            SiteEndpoint(
                "site-a",
                exec_a,
                priority=0,
                queue_probe_fn=lambda: SiteQueueSnapshot("site-a", idle_nodes=0),
            ),
            SiteEndpoint(
                "site-b",
                exec_b,
                priority=1,
                queue_probe_fn=lambda: SiteQueueSnapshot("site-b", idle_nodes=0),
            ),
            SiteEndpoint(
                "site-c",
                exec_c,
                priority=2,
                queue_probe_fn=lambda: SiteQueueSnapshot("site-c", idle_nodes=100),
            ),
        ]
    )

    sel = router.select_site(req_gpus=4, req_wall_s=1800, now=now)
    assert sel.tier == "instant_free_watcher"
    assert sel.site_id == "site-b"

    # When both site-a and site-b tie on remaining_s, smaller priority wins.
    _write_watcher(spool_b, "wb", alive_epoch=now - 5, free=("0", "1", "2", "3"), remaining_s=3600)
    sel_tie = router.select_site(req_gpus=4, req_wall_s=1800, now=now)
    assert sel_tie.tier == "instant_free_watcher"
    assert sel_tie.site_id == "site-a"

    # If a request needs 5000s (+180s > all watchers), fall through to Tier 2 (site-c has 100 idle).
    sel_t2 = router.select_site(req_gpus=4, req_wall_s=5000, now=now)
    assert sel_t2.tier == "fastest_queue"
    assert sel_t2.site_id == "site-c"


def test_tier1_multi_lease_does_not_combine_unrelated_allocations(tmp_path: Path) -> None:
    exec_a, spool_a, _ = _make_mounted_executor(tmp_path, "site-a", gpus_per_node=4)
    exec_b, _spool_b, _ = _make_mounted_executor(tmp_path, "site-b", gpus_per_node=4)
    now = 3000.0

    # Two separate Slurm allocations on site-a:
    # - job 101: 2 nodes (8 free GPUs) expiring soon (300s left)
    # - job 102: 1 node (4 free GPUs) with long remaining time (7200s left)
    _write_watcher(
        spool_a,
        "w101-0",
        alive_epoch=now,
        free=("0", "1", "2", "3"),
        remaining_s=300,
        slurm_job="101",
    )
    _write_watcher(
        spool_a,
        "w101-1",
        alive_epoch=now,
        free=("0", "1", "2", "3"),
        remaining_s=300,
        slurm_job="101",
    )
    _write_watcher(
        spool_a,
        "w102-0",
        alive_epoch=now,
        free=("0", "1", "2", "3"),
        remaining_s=7200,
        slurm_job="102",
    )

    router = AdaptiveSiteRouter(
        [
            SiteEndpoint(
                "site-a",
                exec_a,
                gpus_per_node=4,
                max_nodes=4,
                queue_probe_fn=lambda: SiteQueueSnapshot(
                    "site-a", idle_nodes=0, schedulable_pending_jobs=10
                ),
            ),
            SiteEndpoint(
                "site-b",
                exec_b,
                gpus_per_node=4,
                max_nodes=4,
                queue_probe_fn=lambda: SiteQueueSnapshot(
                    "site-b", idle_nodes=12, schedulable_pending_jobs=0
                ),
            ),
        ]
    )

    # 8-GPU / 1800s request CANNOT fit on job 101 (only 300s) OR job 102 (only 4 GPUs) -> Tier 2 site-b.
    sel_8 = router.select_site(req_gpus=8, req_wall_s=1800, now=now)
    assert sel_8.tier == "fastest_queue"
    assert sel_8.site_id == "site-b"

    # 4-GPU / 1800s request DOES fit on job 102 -> Tier 1 site-a.
    sel_4 = router.select_site(req_gpus=4, req_wall_s=1800, now=now)
    assert sel_4.tier == "instant_free_watcher"
    assert sel_4.site_id == "site-a"


def test_tier2_routes_away_from_congested_site_a_to_open_site_b() -> None:
    fake_a = _FakeSpoolExecutor("site-a", "/shared/site-a/spool")
    fake_b = _FakeSpoolExecutor("site-b", "/shared/site-b/spool")

    router = AdaptiveSiteRouter(
        [
            SiteEndpoint(
                site_id="site-a",
                spool_executor=fake_a,
                priority=0,
                interconnect_class="ib",
                queue_probe_fn=lambda: SiteQueueSnapshot(
                    site_id="site-a",
                    healthy=True,
                    idle_nodes=0,
                    schedulable_pending_jobs=64,
                    schedulable_pending_nodes=64,
                    fairshare=0.4,
                ),
            ),
            SiteEndpoint(
                site_id="site-b",
                spool_executor=fake_b,
                priority=1,
                interconnect_class="roce",
                queue_probe_fn=lambda: SiteQueueSnapshot(
                    site_id="site-b",
                    healthy=True,
                    idle_nodes=34,
                    schedulable_pending_jobs=3,
                    schedulable_pending_nodes=3,
                    fairshare=0.99,
                ),
            ),
        ]
    )

    sel = router.select_site(req_gpus=8, req_wall_s=3600, now=1000.0)
    assert sel.tier == "fastest_queue"
    assert sel.site_id == "site-b"
    assert sel.snapshot.idle_nodes == 34
    assert sel.snapshot.schedulable_pending_jobs == 3


def test_tier2_scoring_tuple_ordering_and_capacity_filters() -> None:
    fake_a = _FakeSpoolExecutor("site-a", "/shared/site-a/spool")
    fake_b = _FakeSpoolExecutor("site-b", "/shared/site-b/spool")
    fake_c = _FakeSpoolExecutor("site-c", "/shared/site-c/spool")

    # site-a has 0 pending and enough idle nodes (2 >= needed 2) -> immediate flag = 1 beats site-b.
    router = AdaptiveSiteRouter(
        [
            SiteEndpoint(
                "site-a",
                fake_a,
                gpus_per_node=4,
                max_nodes=4,
                max_wall_s=7200,
                priority=2,
                queue_probe_fn=lambda: SiteQueueSnapshot(
                    "site-a",
                    idle_nodes=2,
                    schedulable_pending_jobs=0,
                    schedulable_pending_nodes=0,
                    fairshare=0.3,
                ),
            ),
            SiteEndpoint(
                "site-b",
                fake_b,
                gpus_per_node=4,
                max_nodes=8,
                max_wall_s=14400,
                priority=0,
                queue_probe_fn=lambda: SiteQueueSnapshot(
                    "site-b",
                    idle_nodes=20,
                    schedulable_pending_jobs=1,
                    schedulable_pending_nodes=1,
                    fairshare=0.95,
                ),
            ),
            SiteEndpoint(
                "site-c",
                fake_c,
                gpus_per_node=4,
                max_nodes=2,
                max_wall_s=3600,
                priority=1,
                queue_probe_fn=lambda: SiteQueueSnapshot(
                    "site-c",
                    idle_nodes=2,
                    schedulable_pending_jobs=0,
                    schedulable_pending_nodes=0,
                    fairshare=0.9,
                ),
            ),
        ]
    )

    # For 8 GPUs / 7200s: site-c fails max_wall_s; site-a beats site-b via zero-pending immediate flag.
    sel1 = router.select_site(req_gpus=8, req_wall_s=7200, now=100.0)
    assert sel1.tier == "fastest_queue"
    assert sel1.site_id == "site-a"

    # For 8 GPUs / 10800s: only site-b satisfies max_wall_s >= 10800.
    sel2 = router.select_site(req_gpus=8, req_wall_s=10800, now=100.0)
    assert sel2.tier == "fastest_queue"
    assert sel2.site_id == "site-b"

    # For 64 GPUs: no site has max_gpus >= 64 -> graceful fallback to first site.
    sel3 = router.select_site(req_gpus=64, req_wall_s=1800, now=100.0)
    assert sel3.tier == "fallback"
    assert sel3.site_id == "site-a"


# ---------------------------------------------------------------------------
# 3. preferred_site Pinning & require_same_interconnect Filtering
# ---------------------------------------------------------------------------


def test_preferred_site_pinning_and_interconnect_filtering() -> None:
    fake_a = _FakeSpoolExecutor("site-a", "/shared/site-a/spool")
    fake_b = _FakeSpoolExecutor("site-b", "/shared/site-b/spool")

    router = AdaptiveSiteRouter(
        [
            SiteEndpoint(
                site_id="site-a",
                spool_executor=fake_a,
                priority=0,
                interconnect_class="ib",
                queue_probe_fn=lambda: SiteQueueSnapshot(
                    site_id="site-a",
                    healthy=True,
                    idle_nodes=0,
                    schedulable_pending_jobs=50,
                    schedulable_pending_nodes=50,
                ),
            ),
            SiteEndpoint(
                site_id="site-b",
                spool_executor=fake_b,
                priority=1,
                interconnect_class="roce",
                queue_probe_fn=lambda: SiteQueueSnapshot(
                    site_id="site-b",
                    healthy=True,
                    idle_nodes=30,
                    alive_watchers=1,
                    alive_free_gpus=8,
                    alive_max_remaining_s=10000.0,
                ),
            ),
        ]
    )

    # Without pinning, site-b wins instantly via Tier 1 free watcher.
    normal = router.select_site(req_gpus=4, req_wall_s=1800, now=100.0)
    assert normal.tier == "instant_free_watcher"
    assert normal.site_id == "site-b"

    # Explicit preferred_site pins to site-a (e.g. same-cluster paired A/B comparison).
    pinned = router.select_site(req_gpus=4, req_wall_s=1800, preferred_site="site-a", now=100.0)
    assert pinned.tier == "pinned"
    assert pinned.site_id == "site-a"

    # require_same_interconnect="IB" (case-insensitive) excludes RoCE site-b and picks IB site-a.
    ib_only = router.select_site(
        req_gpus=4, req_wall_s=1800, require_same_interconnect="IB", now=100.0
    )
    assert ib_only.tier == "fastest_queue"
    assert ib_only.site_id == "site-a"

    # Unmatched interconnect falls back cleanly with diagnostic reason.
    no_match = router.select_site(
        req_gpus=4, req_wall_s=1800, require_same_interconnect="nvlink-fabric", now=100.0
    )
    assert no_match.tier == "fallback"
    assert no_match.site_id == "site-a"
    assert "interconnect" in no_match.reason


# ---------------------------------------------------------------------------
# 4. parse_sinfo_squeue_snapshot Slurm Output Parsing
# ---------------------------------------------------------------------------


def test_parse_sinfo_squeue_snapshot_tabular_excludes_held_and_dependency() -> None:
    sinfo_stdout = """
PARTITION AVAIL  TIMELIMIT  NODES  STATE NODELIST
gpu*         up 4-00:00:00     34   idle node[001-034]
gpu*         up 4-00:00:00     12  alloc node[035-046]
gpu*         up 4-00:00:00      3    mix node[047-049]
gpu*         up 4-00:00:00      2  drain node[050-051]
gpu*         up 4-00:00:00      1  idle* node052
maint      down 4-00:00:00     10   idle node[060-069]
"""
    squeue_stdout = """
             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)
            100001       gpu   bench1    user1 PD       0:00      4 (Resources)
            100002       gpu        S    user2 PD       0:00      2 (Priority)
            100003       gpu   held_u    user3 PD       0:00      8 (JobHeldUser)
            100004       gpu   held_a    user4 PD       0:00      8 (JobHeldAdmin)
            100005       gpu   dep_ok    user5 PD       0:00     16 (Dependency)
            100006       gpu  dep_bad    user6 PD       0:00     16 (DependencyNeverSatisfied)
            100007       gpu deferred    user7 PD       0:00      4 (BeginTime)
            100008       gpu  running    user8  R    1:23:45      4 node[035-038]
            100009       gpu   ready0    user9 PD       0:00      1 (None)
"""
    snap = parse_sinfo_squeue_snapshot(
        "site-b",
        sinfo_stdout,
        squeue_stdout,
        fairshare=0.99,
        probed_at=1234.5,
    )
    assert snap.site_id == "site-b"
    assert snap.healthy is True
    assert snap.idle_nodes == 34
    assert snap.schedulable_pending_jobs == 3  # 100001, 100002, 100009
    assert snap.schedulable_pending_nodes == 7  # 4 + 2 + 1
    assert snap.fairshare == pytest.approx(0.99)
    assert snap.probed_at == pytest.approx(1234.5)


def test_parse_sinfo_squeue_snapshot_pipe_and_node_formats() -> None:
    sinfo_pipe = "\n".join(
        [
            "NODES|STATE",
            "12|idle",
            "4|idle~",
            "2|idle*",
            "8|allocated",
            "1|drained",
        ]
    )
    squeue_pipe = "\n".join(
        [
            "JOBID|STATE|NODES|REASON",
            "201|PENDING|4|Resources",
            "202|PENDING|8|JobHeldUser",
            "203|PENDING|6|Dependency:afterok:200",
            "204|RUNNING|4|None",
            "205|PD|2|Priority",
        ]
    )
    snap_pipe = parse_sinfo_squeue_snapshot("site-a", sinfo_pipe, squeue_pipe, fairshare=0.65)
    assert snap_pipe.idle_nodes == 16  # 12 + 4 (idle~)
    assert snap_pipe.schedulable_pending_jobs == 2
    assert snap_pipe.schedulable_pending_nodes == 6

    # A/I/O/T format (`sinfo -h -o "%F"`) and per-node format (`sinfo -h -N -o "%N %T"`).
    snap_aiot = parse_sinfo_squeue_snapshot("site-c", "10/25/3/38\n", "")
    assert snap_aiot.idle_nodes == 25
    assert snap_aiot.schedulable_pending_jobs == 0

    snap_per_node = parse_sinfo_squeue_snapshot(
        "site-d",
        "node01 idle\nnode02 idle\nnode03 alloc\nnode04 idle*\n",
        "PD|3|(Resources)\nPD|5|(Dependency)\n",
    )
    assert snap_per_node.idle_nodes == 2
    assert snap_per_node.schedulable_pending_jobs == 1
    assert snap_per_node.schedulable_pending_nodes == 3


# ---------------------------------------------------------------------------
# 5. MultiSiteSpoolExecutor Full Lifecycle + Crash Recovery
# ---------------------------------------------------------------------------


def test_multi_site_executor_submit_crash_restart_poll_and_collect(tmp_path: Path) -> None:
    exec_a, spool_a, _remote_spool_a = _make_mounted_executor(tmp_path, "site-a", gpus_per_node=4)
    exec_b, spool_b, remote_spool_b = _make_mounted_executor(tmp_path, "site-b", gpus_per_node=4)
    runner_dir = _make_runner_dir(tmp_path)
    out_dir = tmp_path / "workspace" / "tasks" / "t1" / "sweep"
    base_cfg = tmp_path / "base_serving_config.yaml"
    base_cfg.write_text("tensor_parallel_size: 4\n", encoding="utf-8")

    def _build_router() -> AdaptiveSiteRouter:
        return AdaptiveSiteRouter(
            [
                SiteEndpoint(
                    site_id="site-a",
                    spool_executor=exec_a,
                    gpus_per_node=4,
                    max_nodes=8,
                    priority=0,
                    interconnect_class="ib",
                    queue_probe_fn=lambda: SiteQueueSnapshot(
                        site_id="site-a",
                        healthy=True,
                        idle_nodes=0,
                        schedulable_pending_jobs=64,
                        schedulable_pending_nodes=64,
                        fairshare=0.5,
                    ),
                ),
                SiteEndpoint(
                    site_id="site-b",
                    spool_executor=exec_b,
                    gpus_per_node=4,
                    max_nodes=8,
                    priority=1,
                    interconnect_class="roce",
                    queue_probe_fn=lambda: SiteQueueSnapshot(
                        site_id="site-b",
                        healthy=True,
                        idle_nodes=34,
                        schedulable_pending_jobs=3,
                        schedulable_pending_nodes=3,
                        fairshare=0.99,
                    ),
                ),
            ]
        )

    # Process 1: submit sweep plan -> auto-routed to site-b with site_id + interconnect tags.
    multi_1 = MultiSiteSpoolExecutor(_build_router())
    meta = multi_1.submit_sweep_plan(
        {"id": "t1", "gpus": 4},
        sweep_points=[{"point_id": "c16", "concurrency": 16}],
        runner_dir=runner_dir,
        out_dir=out_dir,
        base_config_path=base_cfg,
        wall_s=1800,
    )
    job_id = str(meta["job_id"])
    assert meta["site_id"] == "site-b"
    assert meta["interconnect_class"] == "roce"
    assert meta["selection_tier"] == "fastest_queue"
    assert meta["spool"] == remote_spool_b
    assert (spool_b / "pending" / f"{job_id}.sh").is_file()
    assert not (spool_a / "pending" / f"{job_id}.sh").exists()

    # Simulate compute worker finishing the job on site-b and writing output artifacts.
    (spool_b / "pending" / f"{job_id}.sh").unlink()
    (spool_b / "done" / f"{job_id}.rc").write_text("0\n", encoding="utf-8")
    (spool_b / "done" / f"{job_id}.json").write_text(
        json.dumps({"rc": 0, "token": meta.get("token", "")}),
        encoding="utf-8",
    )
    local_remote_out = exec_b._to_local(str(meta["remote_out_dir"]))
    points_dir = local_remote_out / "points" / "c16"
    points_dir.mkdir(parents=True, exist_ok=True)
    (points_dir / "bench_result.json").write_text(
        json.dumps({"throughput_tok_s": 4200.0}), encoding="utf-8"
    )

    # Process 2 (simulated crash restart): fresh MultiSiteSpoolExecutor with EMPTY in-memory map!
    exec_a_restarted, _, _ = _make_mounted_executor(tmp_path, "site-a", gpus_per_node=4)
    exec_b_restarted, _, _ = _make_mounted_executor(tmp_path, "site-b", gpus_per_node=4)
    router_restarted = AdaptiveSiteRouter(
        [
            SiteEndpoint("site-a", exec_a_restarted, interconnect_class="ib"),
            SiteEndpoint("site-b", exec_b_restarted, interconnect_class="roce"),
        ]
    )
    multi_restarted = MultiSiteSpoolExecutor(router_restarted)
    assert multi_restarted._job_site_map == {}

    # Poll purely by spool path (no in-memory map, no site_id arg).
    polled = multi_restarted.poll_job(None, job_id, spool=meta["spool"])
    assert polled.done is True
    assert polled.rc == 0

    # Also verify local mounted spool path reverse-lookup works after restart.
    multi_restarted_local = MultiSiteSpoolExecutor(router_restarted)
    polled_local = multi_restarted_local.poll_job(None, job_id, spool=str(spool_b))
    assert polled_local.done is True
    assert polled_local.rc == 0

    # Collect even when site_id is stripped from meta -> spool reverse-lookup routes to site-b
    # and re-tags site_id + interconnect_class on both top-level result and artifacts.
    meta_without_site = {k: v for k, v in meta.items() if k != "site_id"}
    collected = multi_restarted.collect_sweep_plan(meta_without_site, rc=0)
    assert collected["ok"] is True
    assert collected["rc"] == 0
    assert collected["site_id"] == "site-b"
    assert collected["interconnect_class"] == "roce"
    assert collected["artifacts"]["site_id"] == "site-b"
    assert collected["artifacts"]["interconnect_class"] == "roce"
    assert (out_dir / "points" / "c16" / "bench_result.json").is_file()


def test_multi_site_executor_all_phases_workflow_compat_and_orphans(tmp_path: Path) -> None:
    fake_a = _FakeSpoolExecutor(
        "site-a",
        "/shared/site-a/spool",
        gpus_per_node=4,
        orphan_cancelled=("orphan-a1", "active-job"),
    )
    fake_b = _FakeSpoolExecutor(
        "site-b",
        "/shared/site-b/spool",
        gpus_per_node=8,
        orphan_cancelled=("orphan-b1",),
    )

    router = AdaptiveSiteRouter(
        [
            SiteEndpoint(
                "site-a",
                fake_a,
                gpus_per_node=4,
                interconnect_class="ib",
                queue_probe_fn=lambda: SiteQueueSnapshot("site-a", idle_nodes=1, fairshare=0.5),
            ),
            SiteEndpoint(
                "site-b",
                fake_b,
                gpus_per_node=8,
                interconnect_class="roce",
                queue_probe_fn=lambda: SiteQueueSnapshot("site-b", idle_nodes=10, fairshare=0.9),
            ),
        ]
    )
    multi = MultiSiteSpoolExecutor(router)
    runner_dir = tmp_path / "runner"
    out_dir = tmp_path / "out"

    # Workflow signature compatibility: _fn_accepts_param(..., "paired_ab") stays False,
    # and _invoke_flexible cleanly strips extra workflow context keys.
    assert _fn_accepts_param(multi.submit_bench_candidate, "paired_ab") is False
    bench_meta = _invoke_flexible(
        multi.submit_bench_candidate,
        task={"id": "t-bench"},
        wf="ignored",
        workflow="ignored",
        workspace=tmp_path,
        commit_sha="deadbeef",
        runner_dir=runner_dir,
        overlay_path=None,
        out_dir=out_dir,
        paired_ab=False,
    )
    assert bench_meta["site_id"] == "site-b"
    assert bench_meta["interconnect_class"] == "roce"
    bench_res = multi.collect_bench_candidate(bench_meta, rc=0)
    assert bench_res["site_id"] == "site-b"
    assert bench_res["interconnect_class"] == "roce"

    # Pinned paired bench on site-a.
    pinned_bench = multi.run_bench_candidate(
        {"id": "t-ab"},
        commit_sha="cafebabe",
        runner_dir=runner_dir,
        out_dir=out_dir,
        preferred_site="site-a",
    )
    assert pinned_bench["site_id"] == "site-a"
    assert pinned_bench["interconnect_class"] == "ib"

    # Profile capture async & sync.
    prof_meta = multi.submit_profile_capture(
        {"id": "t-prof"}, runner_dir=runner_dir, out_dir=out_dir
    )
    assert prof_meta["site_id"] == "site-b"
    prof_res = multi.collect_profile_capture(prof_meta, rc=0)
    assert prof_res["site_id"] == "site-b"
    prof_sync = multi.run_profile_capture(
        {"id": "t-prof-sync"},
        runner_dir=runner_dir,
        out_dir=out_dir,
        require_same_interconnect="ib",
    )
    assert prof_sync["site_id"] == "site-a"
    assert prof_sync["interconnect_class"] == "ib"

    # Milestone reconcile async & sync.
    ms_meta = multi.submit_milestone_reconcile(
        {"id": "t-ms"}, commit_sha="12345678", runner_dir=runner_dir, out_dir=out_dir
    )
    assert ms_meta["site_id"] == "site-b"
    ms_res = multi.collect_milestone_reconcile(ms_meta, rc=0)
    assert ms_res["site_id"] == "site-b"
    ms_sync = multi.run_milestone_reconcile(
        {"id": "t-ms-sync"}, commit_sha="12345678", runner_dir=runner_dir, out_dir=out_dir
    )
    assert ms_sync["site_id"] == "site-b"

    # Orphan reconciliation spans all sites while preserving active_job_ids.
    cancelled = multi.reconcile_orphaned_pending(["active-job"])
    assert cancelled == ["orphan-a1", "orphan-b1"]

    # Capacity & resource snapshot helpers: sums capacity across healthy sites (4 + 8 = 12).
    assert multi.free_gpus() == 12
    snap = multi.resource_snapshot()
    assert snap["executor"] == "multi_site_spool"
    assert set(snap["sites"]) == {"site-a", "site-b"}

    # Unhealthy site capacity is excluded while healthy sites remain aggregated.
    router_degraded = AdaptiveSiteRouter(
        [
            SiteEndpoint(
                "site-a",
                _FakeSpoolExecutor("site-a", str(tmp_path / "spool_deg_a"), gpus_per_node=32),
                gpus_per_node=4,
                max_nodes=8,
                queue_probe_fn=lambda: SiteQueueSnapshot("site-a", healthy=True, idle_nodes=4),
            ),
            SiteEndpoint(
                "site-b",
                _FakeSpoolExecutor("site-b", str(tmp_path / "spool_deg_b"), gpus_per_node=32),
                gpus_per_node=4,
                max_nodes=8,
                queue_probe_fn=lambda: SiteQueueSnapshot("site-b", healthy=False, detail="down"),
            ),
        ]
    )
    multi_degraded = MultiSiteSpoolExecutor(router_degraded)
    assert multi_degraded.free_gpus() == 64  # before probe, both assumed healthy
    router_degraded.probe_site("site-b", force=True)
    assert multi_degraded.free_gpus() == 32  # degraded site excluded


def test_ensure_capacity_for_pending_prioritizes_provisioned_with_site_id(tmp_path: Path) -> None:
    exec_a, spool_a, remote_spool_a = _make_mounted_executor(tmp_path, "site-a")
    exec_b, spool_b, remote_spool_b = _make_mounted_executor(tmp_path, "site-b")
    exec_c = _FakeSpoolExecutor(
        "site-c",
        "/shared/site-c/spool",
        lease_error=RuntimeError("transient broker error"),
    )

    spec_a = LeaseSpec(cluster="site-a", spool=remote_spool_a, nodes=1, gpus_per_node=4)
    spec_b = LeaseSpec(cluster="site-b", spool=remote_spool_b, nodes=2, gpus_per_node=4)

    ensure_calls: list[tuple[str, Path, int | None, int | None]] = []

    def _fake_ensure(
        spec: LeaseSpec,
        local_spool: Path,
        *,
        broker_backend: Any = None,
        session_entry_script: str = "",
        max_wall_s: int | None = None,
        max_nodes: int | None = None,
        now: float | None = None,
    ) -> LeaseDemandDecision:
        del broker_backend, session_entry_script, now
        ensure_calls.append((spec.cluster, local_spool, max_wall_s, max_nodes))
        if spec.cluster == "site-a":
            return LeaseDemandDecision(action="ALREADY_PENDING", job_id="7001", reason="queued")
        return LeaseDemandDecision(
            action="PROVISIONED",
            job_id="8002",
            nodes=2,
            wall_time="04:00:00",
            reason="submitted 2-node lease",
            pending_jobs=("sweep-1",),
        )

    router = AdaptiveSiteRouter(
        [
            SiteEndpoint(
                "site-a",
                exec_a,
                lease_spec=spec_a,
                max_nodes=4,
                max_wall_s=7200,
                interconnect_class="ib",
            ),
            SiteEndpoint(
                "site-b",
                exec_b,
                lease_spec=spec_b,
                max_nodes=8,
                max_wall_s=14400,
                interconnect_class="roce",
            ),
            SiteEndpoint("site-c", exec_c, interconnect_class="ib"),
        ]
    )
    multi = MultiSiteSpoolExecutor(router, lease_ensure_fn=_fake_ensure)

    summary = multi.ensure_capacity_for_pending(now=5000.0)
    # PROVISIONED on site-b wins over ALREADY_PENDING on site-a and error on site-c.
    assert summary["action"] == "PROVISIONED"
    assert summary["site_id"] == "site-b"
    assert summary["interconnect_class"] == "roce"
    assert summary["job_id"] == "8002"
    assert summary["nodes"] == 2
    assert summary["wall_time"] == "04:00:00"
    assert len(summary["site_decisions"]) == 3
    by_site = {d["site_id"]: d for d in summary["site_decisions"]}
    assert by_site["site-a"]["action"] == "ALREADY_PENDING"
    assert by_site["site-b"]["action"] == "PROVISIONED"
    assert by_site["site-c"]["action"] == "NOOP"
    assert "transient broker error" in by_site["site-c"]["error"]

    assert ensure_calls == [
        ("site-a", spool_a, 7200, 4),
        ("site-b", spool_b, 14400, 8),
    ]


def test_tier1_ignores_stale_and_handover_successor_watchers(tmp_path: Path) -> None:
    exec_a, spool_a, _ = _make_mounted_executor(tmp_path, "site-a")
    exec_b, spool_b, _ = _make_mounted_executor(tmp_path, "site-b")
    now = 4000.0

    # site-a has a stale watcher (> 180s old) and a watcher already handing over to a successor.
    _write_watcher(
        spool_a, "w-stale", alive_epoch=now - 400.0, free=("0", "1", "2", "3"), remaining_s=7200
    )
    _write_watcher(
        spool_a,
        "w-handover",
        alive_epoch=now - 5.0,
        free=("0", "1", "2", "3"),
        remaining_s=7200,
        handover={"since": "2026-01-01T00:00:00Z", "successor": "w-next"},
    )
    # site-b has no queue_probe_fn (local-only mode) and one healthy free watcher.
    _write_watcher(
        spool_b, "w-live", alive_epoch=now - 2.0, free=("0", "1", "2", "3"), remaining_s=3600
    )

    router = AdaptiveSiteRouter(
        [
            SiteEndpoint("site-a", exec_a, priority=0),
            SiteEndpoint("site-b", exec_b, priority=1),
        ]
    )
    snap_a = router.probe_site("site-a", now=now)
    assert snap_a.alive_watchers == 1  # w-handover is alive, w-stale is ignored
    assert snap_a.alive_free_gpus == 0  # handing over to live successor -> 0 claimable GPUs

    sel = router.select_site(req_gpus=4, req_wall_s=1800, now=now)
    assert sel.tier == "instant_free_watcher"
    assert sel.site_id == "site-b"


def test_ensure_capacity_priority_exceeds_max_wall_over_already_pending() -> None:
    fake_a = _FakeSpoolExecutor(
        "site-a",
        "/shared/site-a/spool",
        lease_decision=LeaseDemandDecision(action="ALREADY_PENDING", job_id="100", reason="queued"),
    )
    fake_b = _FakeSpoolExecutor(
        "site-b",
        "/shared/site-b/spool",
        lease_decision=LeaseDemandDecision(
            action="EXCEEDS_MAX_WALL",
            nodes=2,
            wall_time="06:00:00",
            reason="exceeds site-b 4h wall limit",
        ),
    )
    router = AdaptiveSiteRouter(
        [
            SiteEndpoint("site-a", fake_a, interconnect_class="ib"),
            SiteEndpoint("site-b", fake_b, interconnect_class="roce"),
        ]
    )
    multi = MultiSiteSpoolExecutor(router)
    summary = multi.ensure_capacity_for_pending()
    assert summary["action"] == "EXCEEDS_MAX_WALL"
    assert summary["site_id"] == "site-b"
    assert summary["interconnect_class"] == "roce"
    assert len(summary["site_decisions"]) == 2


def test_execution_init_exports_multi_site_public_symbols() -> None:
    from agent_flow.workflows.perf_optimize_v2 import execution as exec_pkg

    expected = (
        "AdaptiveSiteRouter",
        "MultiSiteSpoolExecutor",
        "SiteEndpoint",
        "SiteQueueSnapshot",
        "SiteSelection",
        "SiteSelectionTier",
        "parse_sinfo_squeue_snapshot",
    )
    for name in expected:
        assert name in exec_pkg.__all__
        assert hasattr(exec_pkg, name)


def test_build_multi_site_spool_executor_on_demand_probe_and_routing(tmp_path: Path) -> None:
    import yaml

    from agent_flow.workflows.perf_optimize_v2.cli import _build_multi_site_spool_executor
    from agent_flow.workflows.perf_optimize_v2.execution.lease_bridge import (
        BrokerLeaseBackend,
        CommandOutput,
    )
    from agent_flow.workflows.perf_optimize_v2.spec.task_schema import load_and_validate_task_yaml

    mnt_a = tmp_path / "mnt-cluster-a"
    mnt_b = tmp_path / "mnt-cluster-b"
    for root in (mnt_a, mnt_b):
        for sub in ("pending", "running", "done", "logs", "cancel", "watchers"):
            (root / "spools" / "bench" / sub).mkdir(parents=True, exist_ok=True)
        (root / "runs").mkdir(parents=True, exist_ok=True)
        (root / "stage").mkdir(parents=True, exist_ok=True)

    task_raw = {
        "identity": {
            "checkpoint_path": "/models/demo-model",
            "arch": "sm_103",
            "trtllm_repo_path": "/repos/TensorRT-LLM",
            "base_ref": "upstream/main",
        },
        "scenario": {
            "harness": "aiperf_agentx",
            "harness_config": {"preset": "agentx_v2"},
            "metric_policy": {
                "x_axis": "interactivity_tok_s_user",
                "y_axis": "throughput_tok_s_gpu",
                "count_cached_tokens": True,
            },
            "invariants": {"max_seq_len": 131072},
        },
        "agents": {"defaults": {"backend": "devin", "model": "gemini-4-neon-xhigh"}},
    }
    task_file = tmp_path / "task.yaml"
    task_file.write_text(yaml.safe_dump(task_raw), encoding="utf-8")

    site_a_file = tmp_path / "site_a.yaml"
    site_a_file.write_text(
        yaml.safe_dump(
            {
                "device": {
                    "arch": "sm_103",
                    "gpu_name": "B300",
                    "gpus_per_node": 4,
                    "interconnect": "ib",
                },
                "environment": {
                    "kind": "slurm_lease_spool",
                    "storage_mode": "shared_fs",
                    "sessions": [
                        {
                            "name": "bench-a",
                            "spool": "/shared/cluster-a/spools/bench",
                            "pool": "bench",
                            "nodes": 2,
                            "gpus_per_node": 4,
                            "time_limit": "4h",
                        }
                    ],
                    "lease": {
                        "provider": "slurm_broker",
                        "partition": "batch-a",
                        "account": "perf-acct",
                        "max_nodes": 4,
                        "max_concurrent_leases": 2,
                        "helper_extra_args": ["--cluster", "cluster-a"],
                        "storage_mode": "shared_fs",
                    },
                    "access": {
                        "helper_cmd": ["/opt/bin/slurm-broker", "--agent", "worker"],
                        "mount_map": {"/shared/cluster-a": str(mnt_a)},
                        "poll_interval_s": 15.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    site_b_file = tmp_path / "site_b.yaml"
    site_b_file.write_text(
        yaml.safe_dump(
            {
                "device": {
                    "arch": "sm_103",
                    "gpu_name": "B300",
                    "gpus_per_node": 4,
                    "interconnect": "roce",
                },
                "environment": {
                    "kind": "slurm_lease_spool",
                    "storage_mode": "shared_fs",
                    "sessions": [
                        {
                            "name": "bench-b",
                            "spool": "/shared/cluster-b/spools/bench",
                            "pool": "bench",
                            "nodes": 2,
                            "gpus_per_node": 4,
                            "time_limit": "6h",
                        }
                    ],
                    "lease": {
                        "provider": "slurm_ssh",
                        "partition": "batch-b",
                        "account": "perf-acct",
                        "max_nodes": 8,
                        "max_concurrent_leases": 3,
                        "storage_mode": "shared_fs",
                    },
                    "access": {
                        "helper_cmd": ["/opt/venv/bin/python", "/opt/helpers/slurm_ssh.py"],
                        "mount_map": {"/shared/cluster-b": str(mnt_b)},
                        "poll_interval_s": 240.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    spec_a = load_and_validate_task_yaml(task_file, site_path=site_a_file)
    spec_b = load_and_validate_task_yaml(task_file, site_path=site_b_file)

    probe_invocations: list[list[str]] = []
    fail_site_b = {"active": False}

    def _probe_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = [str(tok) for tok in argv]
        probe_invocations.append(cmd)
        if "query" in cmd and "cluster-a" in cmd:
            if "sinfo" in cmd:
                return CommandOutput(
                    0,
                    stdout=(
                        "PARTITION AVAIL TIMELIMIT NODES STATE NODELIST\n"
                        "batch-a      up  04:00:00    16 alloc node[01-16]\n"
                    ),
                )
            if "squeue" in cmd:
                return CommandOutput(
                    0,
                    stdout=(
                        "JOBID PARTITION NAME USER ST TIME NODES NODELIST(REASON)\n"
                        "101 batch-a j1 u1 PD 0:00 8 (Resources)\n"
                        "102 batch-a j2 u2 PD 0:00 4 (Priority)\n"
                    ),
                )
        if "/opt/helpers/slurm_ssh.py" in cmd and "exec" in cmd:
            if fail_site_b["active"]:
                raise RuntimeError("transient ssh transport drop")
            if "sinfo" in cmd:
                return CommandOutput(
                    0,
                    stdout=(
                        "PARTITION AVAIL TIMELIMIT NODES STATE NODELIST\n"
                        "batch-b      up  06:00:00    24  idle node[01-24]\n"
                    ),
                )
            if "squeue" in cmd:
                return CommandOutput(
                    0,
                    stdout=(
                        "JOBID PARTITION NAME USER ST TIME NODES NODELIST(REASON)\n"
                        "201 batch-b held u1 PD 0:00 8 (JobHeldUser)\n"
                    ),
                )
        return CommandOutput(1, stderr=f"unexpected probe argv: {cmd}")

    multi = _build_multi_site_spool_executor(
        spec_a,
        [("site-b", spec_b)],
        primary_site_id="site-a",
        probe_command_runner=_probe_runner,
    )
    assert isinstance(multi, MultiSiteSpoolExecutor)
    # Strictly on-demand: constructing the executor executes zero probes!
    assert probe_invocations == []

    ep_a = multi.router.get_endpoint("site-a")
    ep_b = multi.router.get_endpoint("site-b")
    assert isinstance(ep_a.spool_executor, MountedSharedSpoolExecutor)
    assert isinstance(ep_b.spool_executor, MountedSharedSpoolExecutor)
    assert isinstance(ep_a.broker_backend, BrokerLeaseBackend)
    assert ep_b.broker_backend is None
    assert ep_a.session_entry_script == "/shared/cluster-a/spools/bench/session_entry.sh"
    assert ep_b.session_entry_script == "/shared/cluster-b/spools/bench/session_entry.sh"
    assert ep_a.max_nodes == 4 and ep_a.max_concurrent_leases == 2
    assert ep_b.max_nodes == 8 and ep_b.max_concurrent_leases == 3
    assert ep_a.min_probe_interval_s == pytest.approx(180.0)
    assert ep_b.min_probe_interval_s == pytest.approx(240.0)
    assert ep_a.interconnect_class == "ib" and ep_a.priority == 0
    assert ep_b.interconnect_class == "roce" and ep_b.priority == 1

    # Submitting triggers on-demand sinfo/squeue probes and routes to faster site-b (24 idle, 0 pending).
    runner_dir = _make_runner_dir(tmp_path)
    out_dir = tmp_path / "ws" / "tasks" / "t-route" / "sweep"
    base_cfg = tmp_path / "base_cfg.yaml"
    base_cfg.write_text("tensor_parallel_size: 4\n", encoding="utf-8")

    meta = multi.submit_sweep_plan(
        {"id": "t-route", "gpus": 4},
        sweep_points=[{"point_id": "c16", "concurrency": 16}],
        runner_dir=runner_dir,
        out_dir=out_dir,
        base_config_path=base_cfg,
        wall_s=1800,
    )
    assert meta["site_id"] == "site-b"
    assert meta["interconnect_class"] == "roce"
    assert meta["selection_tier"] == "fastest_queue"
    assert (mnt_b / "spools" / "bench" / "pending" / f"{meta['job_id']}.sh").is_file()
    assert not (mnt_a / "spools" / "bench" / "pending" / f"{meta['job_id']}.sh").exists()

    # Verify exact broker query & SSH helper exec argv shapes.
    assert any(
        cmd[:5] == ["/opt/bin/slurm-broker", "--agent", "worker", "query", "cluster-a"]
        and "sinfo" in cmd
        for cmd in probe_invocations
    )
    assert any(
        cmd[:3] == ["/opt/venv/bin/python", "/opt/helpers/slurm_ssh.py", "exec"]
        and "--" in cmd
        and "squeue" in cmd
        for cmd in probe_invocations
    )

    # Exception-safe degradation: probe exception on site-b never crashes and marks healthy=False.
    fail_site_b["active"] = True
    snap_b_degraded = multi.router.probe_site("site-b", force=True)
    assert snap_b_degraded.healthy is False
    assert "RuntimeError" in snap_b_degraded.detail
    sel_after_fail = multi.router.select_site(req_gpus=4, req_wall_s=1800)
    assert sel_after_fail.site_id == "site-a"


def test_select_site_tier1_local_watcher_zero_queue_probes(tmp_path: Path) -> None:
    exec_a, _spool_a, _ = _make_mounted_executor(tmp_path, "site-a", gpus_per_node=4)
    exec_b, spool_b, _ = _make_mounted_executor(tmp_path, "site-b", gpus_per_node=4)

    now = 6000.0
    _write_watcher(
        spool_b,
        "wb-live",
        alive_epoch=now - 3.0,
        free=("0", "1", "2", "3"),
        remaining_s=5400.0,
    )

    probe_calls = {"site-a": 0, "site-b": 0}

    def _probe_a() -> SiteQueueSnapshot:
        probe_calls["site-a"] += 1
        return SiteQueueSnapshot("site-a", idle_nodes=40, schedulable_pending_jobs=0)

    def _probe_b() -> SiteQueueSnapshot:
        probe_calls["site-b"] += 1
        return SiteQueueSnapshot("site-b", idle_nodes=2, schedulable_pending_jobs=5)

    router = AdaptiveSiteRouter(
        [
            SiteEndpoint("site-a", exec_a, priority=0, queue_probe_fn=_probe_a),
            SiteEndpoint("site-b", exec_b, priority=1, queue_probe_fn=_probe_b),
        ]
    )

    # Local watcher on site-b already satisfies (4 GPUs, 1800s): Tier 1 hits with ZERO queue probes.
    sel = router.select_site(req_gpus=4, req_wall_s=1800, now=now)
    assert sel.tier == "instant_free_watcher"
    assert sel.site_id == "site-b"
    assert probe_calls == {"site-a": 0, "site-b": 0}

    # Explicit preferred_site on site-b with ready local watcher also skips queue_probe_fn.
    pinned = router.select_site(req_gpus=4, req_wall_s=1800, preferred_site="site-b", now=now + 5.0)
    assert pinned.tier == "pinned"
    assert pinned.site_id == "site-b"
    assert probe_calls == {"site-a": 0, "site-b": 0}

    # Only when no local watcher fits (needs 10000s > 5400s) does select_site probe on demand.
    sel_t2 = router.select_site(req_gpus=4, req_wall_s=10000, now=now + 10.0)
    assert sel_t2.tier == "fastest_queue"
    assert sel_t2.site_id == "site-a"
    assert probe_calls == {"site-a": 1, "site-b": 1}

    # Repeated call inside default 180s cooldown reuses cached queue probe results.
    sel_t2_cached = router.select_site(req_gpus=4, req_wall_s=10000, now=now + 120.0)
    assert sel_t2_cached.site_id == "site-a"
    assert probe_calls == {"site-a": 1, "site-b": 1}


def test_default_free_cross_site_routing_preserves_audit_tags(tmp_path: Path) -> None:
    fake_a = _FakeSpoolExecutor("site-a", "/shared/site-a/spool", gpus_per_node=4)
    fake_b = _FakeSpoolExecutor("site-b", "/shared/site-b/spool", gpus_per_node=4)

    router = AdaptiveSiteRouter(
        [
            SiteEndpoint(
                "site-a",
                fake_a,
                gpus_per_node=4,
                max_nodes=8,
                priority=0,
                interconnect_class="ib",
                queue_probe_fn=lambda: SiteQueueSnapshot(
                    "site-a",
                    idle_nodes=0,
                    schedulable_pending_jobs=40,
                    schedulable_pending_nodes=40,
                ),
            ),
            SiteEndpoint(
                "site-b",
                fake_b,
                gpus_per_node=4,
                max_nodes=8,
                priority=1,
                interconnect_class="roce",
                queue_probe_fn=lambda: SiteQueueSnapshot(
                    "site-b",
                    idle_nodes=20,
                    schedulable_pending_jobs=0,
                    schedulable_pending_nodes=0,
                ),
            ),
        ]
    )

    multi = MultiSiteSpoolExecutor(router)
    assert multi.require_same_interconnect is None

    # Same-NVL72-domain 32-GPU Agg routes freely across ib/roce by fastest queue even if the task
    # carries passive metadata fields, while stamping site_id & interconnect_class for audit.
    meta = multi.submit_sweep_plan(
        {"id": "t-agg32", "gpus": 32, "interconnect_class": "ib", "site_id": "site-a"},
        sweep_points=[{"point_id": "c64", "concurrency": 64}],
        runner_dir=tmp_path / "runner",
        out_dir=tmp_path / "out",
    )
    assert meta["site_id"] == "site-b"
    assert meta["interconnect_class"] == "roce"
    assert meta["selection_tier"] == "fastest_queue"

    collected = multi.collect_sweep_plan(meta, rc=0)
    assert collected["site_id"] == "site-b"
    assert collected["interconnect_class"] == "roce"
    assert collected["artifacts"]["site_id"] == "site-b"
    assert collected["artifacts"]["interconnect_class"] == "roce"

    # Explicit require_same_interconnect or preferred_site locks to site-a (e.g. RDMA disagg / A/B).
    locked_ic = multi.submit_sweep_plan(
        {"id": "t-disagg", "gpus": 32},
        sweep_points=[{"point_id": "c64", "concurrency": 64}],
        runner_dir=tmp_path / "runner",
        out_dir=tmp_path / "out",
        require_same_interconnect="ib",
    )
    assert locked_ic["site_id"] == "site-a"
    assert locked_ic["interconnect_class"] == "ib"

    locked_pin = multi.submit_sweep_plan(
        {"id": "t-ab", "gpus": 32},
        sweep_points=[{"point_id": "c64", "concurrency": 64}],
        runner_dir=tmp_path / "runner",
        out_dir=tmp_path / "out",
        preferred_site="site-a",
    )
    assert locked_pin["site_id"] == "site-a"
    assert locked_pin["selection_tier"] == "pinned"


def test_multi_site_submit_bench_candidate_forwards_repo_path_and_point_metadata(
    tmp_path: Path,
) -> None:
    """P0-1 & P0-3: MultiSiteSpoolExecutor forwards repo_path/concurrency/point_id to selected site."""
    # Create a candidate git repo with a candidate Python commit.
    cand_repo = tmp_path / "cand_repo"
    cand_repo.mkdir()
    subprocess.run(["git", "-C", str(cand_repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(cand_repo), "config", "user.name", "Tester"], check=True)
    subprocess.run(
        ["git", "-C", str(cand_repo), "config", "user.email", "tester@example.com"], check=True
    )
    subprocess.run(["git", "-C", str(cand_repo), "config", "commit.gpgsign", "false"], check=True)
    (cand_repo / "tensorrt_llm").mkdir()
    (cand_repo / "tensorrt_llm" / "__init__.py").write_text('TAG = "cand-ms"\n', encoding="utf-8")
    subprocess.run(["git", "-C", str(cand_repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(cand_repo), "commit", "-q", "-m", "cand"], check=True)
    cand_sha = subprocess.run(
        ["git", "-C", str(cand_repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    # Build two real MountedSharedSpoolExecutor sites, each with its own compiled baseline tree.
    def _build_site(site_id: str) -> tuple[MountedSharedSpoolExecutor, Path, Path, str]:
        local_root = tmp_path / f"mnt-{site_id}"
        remote_root = f"/shared/{site_id}/perf-opt"
        remote_spool = f"{remote_root}/spools/bench"
        remote_base = f"{remote_root}/baseline"
        local_spool = local_root / "spools" / "bench"
        for sub in ("pending", "running", "done", "logs", "cancel", "watchers"):
            (local_spool / sub).mkdir(parents=True, exist_ok=True)
        (local_root / "runs").mkdir(parents=True, exist_ok=True)
        (local_root / "stage").mkdir(parents=True, exist_ok=True)

        local_base = local_root / "baseline"
        (local_base / "tensorrt_llm" / "libs").mkdir(parents=True)
        (local_base / "tensorrt_llm" / "libs" / "libtensorrt_llm.so").write_bytes(b"ELF")
        (local_base / "tensorrt_llm" / "bindings.cpython-312-x86_64-linux-gnu.so").write_bytes(
            b"ELF-BIND"
        )

        cfg = RemoteSpoolConfig(
            lease_job_id="20001",
            remote_root=remote_root,
            spool_dir=remote_spool,
            gpus_per_node=4,
            storage_mode="shared_fs",
            mounts=(
                f"{remote_base}:/workspace/TensorRT-LLM",
                f"{remote_root}/stage:{remote_root}/stage",
                f"{remote_spool}:{remote_spool}",
                f"{remote_root}/runs:{remote_root}/runs",
            ),
            active_src_remote_dir=remote_base,
            mount_map={remote_root: str(local_root)},
        )
        ex = MountedSharedSpoolExecutor(
            cfg,
            mount_map=MountPathMapper(((remote_root, str(local_root)),)),
            spool_dir=remote_spool,
        )
        return ex, local_root, local_spool, remote_root

    exec_a, local_root_a, _spool_a, _remote_root_a = _build_site("site-a")
    exec_b, local_root_b, spool_b, remote_root_b = _build_site("site-b")

    # Give site-b a live local watcher so Tier 1 routes candidate bench directly to site-b.
    now = time.time()
    _write_watcher(
        spool_b,
        "w-b1",
        alive_epoch=now,
        free=("0", "1", "2", "3"),
        devices=("0", "1", "2", "3"),
        remaining_s=7200.0,
    )

    router = AdaptiveSiteRouter(
        [
            SiteEndpoint("site-a", exec_a, gpus_per_node=4, interconnect_class="ib"),
            SiteEndpoint("site-b", exec_b, gpus_per_node=4, interconnect_class="roce"),
        ]
    )
    multi = MultiSiteSpoolExecutor(router)
    runner_dir = _make_runner_dir(tmp_path)
    out_dir = tmp_path / "out_cand_ms"

    # Non-blocking submit via _invoke_flexible verifies workflow integration signature too.
    meta = _invoke_flexible(
        multi.submit_bench_candidate,
        task={"id": "t-cand-ms"},
        wf="ignored",
        commit_sha=cand_sha,
        runner_dir=runner_dir,
        overlay_path=None,
        out_dir=out_dir,
        repo_path=cand_repo,
        concurrency=4,
        point_id="agg_tp4_c4",
        topology="tp4",
        regime="steady",
        paired_ab=False,
    )
    assert meta["site_id"] == "site-b"
    assert meta["interconnect_class"] == "roce"
    assert meta["concurrency"] == 4
    assert meta["point_id"] == "agg_tp4_c4"
    assert meta["topology"] == "tp4"
    assert meta["regime"] == "steady"

    # Candidate commit staged onto site-b's shared storage (site-a untouched).
    staged_b = local_root_b / "stage" / cand_sha[:12]
    assert staged_b.is_dir()
    assert (staged_b / ".staged_commit_sha").read_text(encoding="utf-8").strip() == cand_sha
    assert os.readlink(staged_b / "tensorrt_llm" / "libs") == (
        "/workspace/TensorRT-LLM/tensorrt_llm/libs"
    )
    assert not (local_root_a / "stage" / cand_sha[:12]).exists()

    pending_sh = (spool_b / "pending" / f"{meta['job_id']}.sh").read_text(encoding="utf-8")
    expected_staged_remote = f"{remote_root_b}/stage/{cand_sha[:12]}"
    assert f"cd {expected_staged_remote} || exit 1" in pending_sh
    assert f"export PYTHONPATH={expected_staged_remote}" in pending_sh
    assert "--concurrency 4" in pending_sh

    # Populate site-b outputs including noisy siblings and verify collect returns clean point metadata.
    remote_out_local = exec_b._to_local(meta["remote_out_dir"])
    (remote_out_local / "bench").mkdir(parents=True, exist_ok=True)
    (remote_out_local / "provenance.json").write_text(
        json.dumps({"ok": True, "staged_commit_sha": cand_sha}),
        encoding="utf-8",
    )
    (remote_out_local / "bench" / "profile_export.jsonl").write_text("{}\n{}\n", encoding="utf-8")
    (remote_out_local / "bench" / "profile_export_aiperf.csv").write_text("a,b\n", encoding="utf-8")
    (remote_out_local / "bench" / "profile_export_aiperf_timeslices.json").write_text(
        "{}\n", encoding="utf-8"
    )
    (remote_out_local / "bench" / "profile_export_aiperf.json").write_text(
        '{"output_token_throughput": {"avg": 1800.0}}\n', encoding="utf-8"
    )

    collected = multi.collect_bench_candidate(meta, rc=0)
    assert collected["ok"] is True
    assert collected["provenance_ok"] is True
    assert collected["site_id"] == "site-b"
    assert collected["interconnect_class"] == "roce"
    assert collected["concurrency"] == 4
    assert collected["point_id"] == "agg_tp4_c4"
    assert collected["topology"] == "tp4"
    assert collected["regime"] == "steady"
    assert len(collected["raw_result_paths"]) == 1
    assert collected["raw_result_paths"][0].endswith("profile_export_aiperf.json")

    # Sync run_bench_candidate also forwards repo_path/concurrency/point_id/topology/regime.
    fake_a = _FakeSpoolExecutor("site-a", "/shared/site-a/spool", gpus_per_node=4)
    fake_router = AdaptiveSiteRouter(
        [
            SiteEndpoint(
                "site-a",
                fake_a,
                gpus_per_node=4,
                interconnect_class="ib",
                queue_probe_fn=lambda: SiteQueueSnapshot("site-a", idle_nodes=4),
            )
        ]
    )
    fake_multi = MultiSiteSpoolExecutor(fake_router)
    sync_res = fake_multi.run_bench_candidate(
        {"id": "t-sync"},
        commit_sha=cand_sha,
        runner_dir=runner_dir,
        out_dir=out_dir,
        repo_path=cand_repo,
        concurrency=8,
        point_id="agg_tp4_c8",
        topology="tp4",
        regime="throughput",
    )
    assert sync_res["concurrency"] == 8
    assert sync_res["point_id"] == "agg_tp4_c8"
    assert sync_res["topology"] == "tp4"
    assert sync_res["regime"] == "throughput"
    call_name, call_kwargs = fake_a.calls[-1]
    assert call_name == "run_bench_candidate"
    assert call_kwargs["repo_path"] == cand_repo
    assert call_kwargs["concurrency"] == 8
    assert call_kwargs["point_id"] == "agg_tp4_c8"
    assert call_kwargs["topology"] == "tp4"
    assert call_kwargs["regime"] == "throughput"


def _make_shared_remote_mounted_executor(
    tmp_path: Path,
    mount_dir_name: str,
    *,
    remote_root: str = "/cluster/shared/perf-opt-v2",
    remote_spool: str = "/cluster/shared/perf-opt-v2/spools/main",
    gpus_per_node: int = 4,
) -> tuple[MountedSharedSpoolExecutor, Path]:
    local_root = tmp_path / mount_dir_name
    rel_spool = os.path.relpath(remote_spool, remote_root)
    local_spool = local_root / rel_spool
    for sub in ("pending", "running", "done", "logs", "cancel", "watchers"):
        (local_spool / sub).mkdir(parents=True, exist_ok=True)
    (local_root / "runs").mkdir(parents=True, exist_ok=True)
    (local_root / "stage").mkdir(parents=True, exist_ok=True)

    mapper = MountPathMapper(((remote_root, str(local_root)),))
    cfg = RemoteSpoolConfig(
        lease_job_id="30001",
        remote_root=remote_root,
        spool_dir=remote_spool,
        gpus_per_node=gpus_per_node,
        storage_mode="shared_fs",
        mount_map={remote_root: str(local_root)},
    )
    executor = MountedSharedSpoolExecutor(cfg, mount_map=mapper, spool_dir=remote_spool)
    return executor, local_spool


def test_shared_remote_spool_restart_poll_and_no_negative_cache(tmp_path: Path) -> None:
    shared_remote_spool = "/cluster/shared/perf-opt-v2/spools/main"
    exec_a, spool_a = _make_shared_remote_mounted_executor(tmp_path, "mnt_a")
    exec_b, spool_b = _make_shared_remote_mounted_executor(tmp_path, "mnt_b")

    (spool_b / "done" / "job-site-b-1.rc").write_text("0\n", encoding="utf-8")
    (spool_b / "done" / "job-site-b-1.json").write_text(json.dumps({"rc": 0}), encoding="utf-8")
    (spool_b / "running" / "job-site-b-2.sh").write_text("#!/bin/bash\n", encoding="utf-8")

    # Simulate stale log on site-a while site-b has completed done/<id>.rc.
    (spool_a / "logs" / "job-site-b-3.log").write_text("stale\n", encoding="utf-8")
    (spool_b / "done" / "job-site-b-3.rc").write_text("0\n", encoding="utf-8")

    router = AdaptiveSiteRouter(
        [
            SiteEndpoint("site-a", exec_a, gpus_per_node=4, interconnect_class="ib"),
            SiteEndpoint("site-b", exec_b, gpus_per_node=4, interconnect_class="roce"),
        ]
    )
    multi = MultiSiteSpoolExecutor(router)
    assert multi._job_site_map == {}

    assert multi._resolve_sites_for_spool(shared_remote_spool) == ["site-a", "site-b"]
    assert multi._resolve_site_for_spool(shared_remote_spool) is None
    assert multi._resolve_site_for_spool(str(spool_a)) == "site-a"
    assert multi._resolve_site_for_spool(str(spool_b)) == "site-b"

    polled = multi.poll_job(None, "job-site-b-1", spool=shared_remote_spool)
    assert polled.done is True
    assert polled.rc == 0
    assert (
        multi.resolve_site_for_job(job_id="job-site-b-1", spool=shared_remote_spool).site_id
        == "site-b"
    )
    assert multi._resolve_site_for_spool(shared_remote_spool) is None

    assert (
        multi.resolve_site_for_job(job_id="job-site-b-2", spool=shared_remote_spool).site_id
        == "site-b"
    )
    polled_running = multi.poll_job(None, "job-site-b-2", spool=shared_remote_spool)
    assert polled_running.done is False

    polled_done_priority = multi.poll_job(None, "job-site-b-3", spool=shared_remote_spool)
    assert polled_done_priority.done is True
    assert polled_done_priority.rc == 0
    assert (
        multi.resolve_site_for_job(job_id="job-site-b-3", spool=shared_remote_spool).site_id
        == "site-b"
    )

    # Polling an unseen job falls back without caching a wrong site mapping.
    polled_early = multi.poll_job(None, "job-later", spool=shared_remote_spool)
    assert polled_early.done is False
    assert "job-later" not in multi._job_site_map

    (spool_b / "done" / "job-later.rc").write_text("0\n", encoding="utf-8")
    polled_later = multi.poll_job(None, "job-later", spool=shared_remote_spool)
    assert polled_later.done is True
    assert polled_later.rc == 0
    assert (
        multi.resolve_site_for_job(job_id="job-later", spool=shared_remote_spool).site_id
        == "site-b"
    )


def test_shared_remote_spool_reconcile_orphaned_pending_covers_all_matching_sites(
    tmp_path: Path,
) -> None:
    shared_remote_spool = "/cluster/shared/perf-opt-v2/spools/main"
    exec_a, spool_a = _make_shared_remote_mounted_executor(tmp_path, "mnt_a")
    exec_b, spool_b = _make_shared_remote_mounted_executor(tmp_path, "mnt_b")
    exec_c, spool_c = _make_shared_remote_mounted_executor(
        tmp_path,
        "mnt_c",
        remote_root="/cluster/other/perf-opt-v2",
        remote_spool="/cluster/other/perf-opt-v2/spools/main",
    )

    (spool_a / "pending" / "orphan-a.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    (spool_a / "pending" / "active-a.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    (spool_b / "pending" / "orphan-b.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    (spool_b / "pending" / "active-b.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    (spool_c / "pending" / "orphan-c.sh").write_text("#!/bin/bash\n", encoding="utf-8")

    router = AdaptiveSiteRouter(
        [
            SiteEndpoint("site-a", exec_a, gpus_per_node=4),
            SiteEndpoint("site-b", exec_b, gpus_per_node=4),
            SiteEndpoint("site-c", exec_c, gpus_per_node=4),
        ]
    )
    multi = MultiSiteSpoolExecutor(router)

    cancelled = multi.reconcile_orphaned_pending(
        ["active-a", "active-b"],
        spool=shared_remote_spool,
    )
    assert cancelled == ["orphan-a", "orphan-b"]
    assert not (spool_a / "pending" / "orphan-a.sh").exists()
    assert (spool_a / "cancel" / "orphan-a.sh").is_file()
    assert (spool_a / "pending" / "active-a.sh").is_file()
    assert not (spool_b / "pending" / "orphan-b.sh").exists()
    assert (spool_b / "cancel" / "orphan-b.sh").is_file()
    assert (spool_b / "pending" / "active-b.sh").is_file()
    assert (spool_c / "pending" / "orphan-c.sh").is_file()

    cancelled_c = multi.reconcile_orphaned_pending([], spool=str(spool_c))
    assert cancelled_c == ["orphan-c"]
    assert not (spool_c / "pending" / "orphan-c.sh").exists()
    assert (spool_c / "cancel" / "orphan-c.sh").is_file()


def test_multi_site_forwards_disagg_spec_deployment_gpus_and_total_gpus(tmp_path: Path) -> None:
    """Verify MultiSiteSpoolExecutor routes 16-GPU disagg jobs, forwards args, and propagates total_gpus."""
    runner_dir = _make_runner_dir(tmp_path)
    disagg_spec = {
        "ctx_instances": 2,
        "gen_instances": 1,
        "ctx_nodes": 1,
        "gen_nodes": 2,
        "ctx_config": {"tensor_parallel_size": 4, "enable_attention_dp": True},
        "gen_config": {"tensor_parallel_size": 8, "enable_attention_dp": True},
    }

    # 1. Stub executor delegation checks exact forwarding of deployment, disagg_spec, gpus=16.
    fake_small = _FakeSpoolExecutor("site-a", "/shared/site-a/spool", gpus_per_node=4)
    fake_large = _FakeSpoolExecutor("site-b", "/shared/site-b/spool", gpus_per_node=4)
    router_stub = AdaptiveSiteRouter(
        [
            SiteEndpoint(
                "site-a",
                fake_small,
                gpus_per_node=4,
                max_nodes=2,
                priority=0,
                interconnect_class="nvlink",
                queue_probe_fn=lambda: SiteQueueSnapshot("site-a", idle_nodes=2),
            ),
            SiteEndpoint(
                "site-b",
                fake_large,
                gpus_per_node=4,
                max_nodes=8,
                priority=1,
                interconnect_class="nvlink",
                queue_probe_fn=lambda: SiteQueueSnapshot("site-b", idle_nodes=6),
            ),
        ]
    )
    multi_stub = MultiSiteSpoolExecutor(router_stub)
    meta_stub = multi_stub.submit_bench_candidate(
        {"id": "cand-disagg-16g"},
        commit_sha="cafebabe",
        runner_dir=runner_dir,
        out_dir=tmp_path / "stub-out",
        deployment="disagg",
        disagg_spec=disagg_spec,
        gpus=16,
        concurrency=32,
    )
    # site-a has max_gpus=8 < 16, so router MUST select site-b (max_gpus=32)!
    assert meta_stub["site_id"] == "site-b"
    assert meta_stub["deployment"] == "disagg"
    assert meta_stub["gpus"] == 16
    assert meta_stub["total_gpus"] == 16
    assert fake_small.calls == []
    call_name, call_kwargs = fake_large.calls[-1]
    assert call_name == "submit_bench_candidate"
    assert call_kwargs["deployment"] == "disagg"
    assert call_kwargs["disagg_spec"] == disagg_spec
    assert call_kwargs["gpus"] == 16

    collected_stub = multi_stub.collect_bench_candidate(meta_stub, rc=0)
    assert collected_stub["site_id"] == "site-b"
    assert collected_stub["deployment"] == "disagg"
    assert collected_stub["gpus"] == 16
    assert collected_stub["total_gpus"] == 16

    # Also verify sweep_plan and profile_capture infer 16 GPUs from disagg_spec even when gpus=None.
    meta_sweep = multi_stub.submit_sweep_plan(
        {"id": "sweep-disagg"},
        sweep_points=[{"point_id": "2p1d_c16", "concurrency": 16}],
        runner_dir=runner_dir,
        out_dir=tmp_path / "stub-sweep",
        deployment="disagg",
        disagg_spec=disagg_spec,
    )
    assert meta_sweep["site_id"] == "site-b"
    assert meta_sweep["total_gpus"] == 16
    assert fake_large.calls[-1][0] == "submit_sweep_plan"
    assert fake_large.calls[-1][1]["deployment"] == "disagg"
    assert fake_large.calls[-1][1]["disagg_spec"] == disagg_spec

    meta_prof = multi_stub.submit_profile_capture(
        {"id": "prof-disagg"},
        runner_dir=runner_dir,
        out_dir=tmp_path / "stub-prof",
        deployment="disagg",
        disagg_spec=disagg_spec,
        gpus=16,
    )
    assert meta_prof["site_id"] == "site-b"
    assert meta_prof["total_gpus"] == 16
    assert fake_large.calls[-1][0] == "submit_profile_capture"
    assert fake_large.calls[-1][1]["gpus"] == 16

    # 2. Real MountedSharedSpoolExecutor + SiteEndpoint(broker_backend=...) end-to-end disagg submit/poll/collect!
    exec_b, spool_b, remote_spool_b = _make_mounted_executor(tmp_path, "site-b", gpus_per_node=4)
    exec_b.config = RemoteSpoolConfig(
        lease_job_id="10002",
        remote_root=exec_b.config.remote_root,
        spool_dir=remote_spool_b,
        container_image="/shared/images/runtime.sqsh",
        gpus_per_node=4,
        max_nodes=8,
        storage_mode="shared_fs",
        use_gres=False,
        mounts=(f"{exec_b.config.remote_root}:{exec_b.config.remote_root}",),
        mount_map=exec_b.config.mount_map,
    )
    exec_b.active_container_image = exec_b.config.container_image

    broker_cmds: list[tuple[str, ...]] = []
    broker_b = BrokerLeaseBackend(
        broker_cli="/opt/bin/slurm-broker",
        command_runner=lambda argv: (
            broker_cmds.append(tuple(str(a) for a in argv))
            or CommandOutput(0, stdout='{"job_id": "880016"}\n')
        ),
    )
    lease_spec_b = LeaseSpec(
        cluster="slurm_broker",
        spool=remote_spool_b,
        nodes=1,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="04:00:00",
        container_image="/shared/images/runtime.sqsh",
        helper_extra_args=("--cluster", "site-b"),
        use_gres=False,
        storage_mode="shared_fs",
        multi_node_mode="multistep",
    )

    multi_real = MultiSiteSpoolExecutor(
        AdaptiveSiteRouter(
            [
                SiteEndpoint(
                    "site-b",
                    exec_b,
                    lease_spec=lease_spec_b,
                    broker_backend=broker_b,
                    gpus_per_node=4,
                    max_nodes=8,
                    interconnect_class="nvlink",
                    queue_probe_fn=lambda: SiteQueueSnapshot("site-b", idle_nodes=8),
                )
            ]
        )
    )
    real_meta = multi_real.submit_bench_candidate(
        {"id": "real-2p1d"},
        commit_sha="feedface1234",
        runner_dir=runner_dir,
        out_dir=tmp_path / "real-2p1d-out",
        deployment="disagg",
        disagg_spec=disagg_spec,
        gpus=16,
    )
    assert real_meta["site_id"] == "site-b"
    assert real_meta["execution_mode"] == "multistep"
    assert real_meta["deployment"] == "disagg"
    assert real_meta["nodes"] == 4
    assert real_meta["gpus"] == 16
    assert real_meta["total_gpus"] == 16
    assert real_meta["slurm_job_id"] == "880016"
    assert len(broker_cmds) == 1
    assert "submit-steps" in broker_cmds[0]

    # Simulate main step finishing + writing done receipt and artifacts.
    local_out_remote = exec_b._to_local(real_meta["remote_out_dir"])
    (local_out_remote / "bench").mkdir(parents=True, exist_ok=True)
    (local_out_remote / "provenance.json").write_text(
        json.dumps({"ok": True, "staged_commit_sha": "feedface1234"}),
        encoding="utf-8",
    )
    (local_out_remote / "bench" / "profile_export_aiperf.json").write_text(
        '{"output_token_throughput": {"avg": 6400.0}}\n',
        encoding="utf-8",
    )
    (spool_b / "done" / f"{real_meta['job_id']}.json").write_text(
        json.dumps({"rc": 0, "token": real_meta["token"]}),
        encoding="utf-8",
    )
    (spool_b / "done" / f"{real_meta['job_id']}.rc").write_text("0\n", encoding="utf-8")

    polled = multi_real.poll_job(None, real_meta["job_id"], spool=real_meta["spool"])
    assert polled.done is True
    assert polled.rc == 0
    collected_real = multi_real.collect_bench_candidate(real_meta)
    assert collected_real["ok"] is True
    assert collected_real["provenance_ok"] is True
    assert collected_real["site_id"] == "site-b"
    assert collected_real["deployment"] == "disagg"
    assert collected_real["gpus"] == 16
    assert collected_real["total_gpus"] == 16
    assert collected_real["nodes"] == 4
    assert collected_real["execution_mode"] == "multistep"


def test_multi_site_forwards_commit_sha_and_repo_path_for_sweeps_and_profiles(
    tmp_path: Path,
) -> None:
    """Verify MultiSiteSpoolExecutor forwards commit_sha & repo_path to sweep/profile/milestone delegates."""
    fake_site = _FakeSpoolExecutor("site-a", str(tmp_path / "spool-a"), gpus_per_node=4)
    multi = MultiSiteSpoolExecutor(
        AdaptiveSiteRouter(
            [
                SiteEndpoint(
                    "site-a",
                    fake_site,
                    gpus_per_node=4,
                    max_nodes=4,
                    queue_probe_fn=lambda: SiteQueueSnapshot("site-a", idle_nodes=4),
                )
            ]
        )
    )
    runner_dir = tmp_path / "runner"
    runner_dir.mkdir()
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    multi.submit_sweep_plan(
        {"id": "sweep-head"},
        sweep_points=[{"point_id": "agg_tp8_c4", "concurrency": 4}],
        runner_dir=runner_dir,
        out_dir=tmp_path / "out-sweep",
        gpus=8,
        commit_sha="a1b2c3d4e5f6",
        repo_path=repo_dir,
    )
    assert fake_site.calls[-1][0] == "submit_sweep_plan"
    assert fake_site.calls[-1][1]["commit_sha"] == "a1b2c3d4e5f6"
    assert fake_site.calls[-1][1]["repo_path"] == repo_dir

    multi.submit_profile_capture(
        {"id": "prof-head"},
        runner_dir=runner_dir,
        out_dir=tmp_path / "out-prof",
        gpus=8,
        commit_sha="a1b2c3d4e5f6",
        repo_path=repo_dir,
    )
    assert fake_site.calls[-1][0] == "submit_profile_capture"
    assert fake_site.calls[-1][1]["commit_sha"] == "a1b2c3d4e5f6"
    assert fake_site.calls[-1][1]["repo_path"] == repo_dir

    multi.submit_milestone_reconcile(
        {"id": "ms-head"},
        commit_sha="a1b2c3d4e5f6",
        runner_dir=runner_dir,
        out_dir=tmp_path / "out-ms",
        gpus=8,
        repo_path=repo_dir,
    )
    assert fake_site.calls[-1][0] == "submit_milestone_reconcile"
    assert fake_site.calls[-1][1]["commit_sha"] == "a1b2c3d4e5f6"
    assert fake_site.calls[-1][1]["repo_path"] == repo_dir


def test_router_instant_watcher_requires_same_lease_idle_nodes_for_gang(tmp_path: Path) -> None:
    """Verify multi-node Gang routing requires whole idle nodes inside the same Slurm lease."""
    now = time.time()
    exec_a, spool_a, _ = _make_mounted_executor(tmp_path, "site-frag", gpus_per_node=4)
    exec_b, spool_b, _ = _make_mounted_executor(tmp_path, "site-intact", gpus_per_node=4)

    # site-frag: 4N lease where 2 nodes are partially busy (3 free each) and 2 nodes are idle -> 14 free GPUs
    # total, but only 2 whole idle nodes (cannot immediately run a 3N / 12-GPU Gang job!).
    for idx in (0, 1):
        _write_watcher(
            spool_a,
            f"frag-n{idx}",
            alive_epoch=now - 5.0,
            ends_at_epoch=now + 6000.0,
            devices=("0", "1", "2", "3"),
            free=("1", "2", "3"),
            slurm_job="4001",
        )
    for idx in (2, 3):
        _write_watcher(
            spool_a,
            f"frag-n{idx}",
            alive_epoch=now - 5.0,
            ends_at_epoch=now + 6000.0,
            devices=("0", "1", "2", "3"),
            free=("0", "1", "2", "3"),
            slurm_job="4001",
        )

    # site-intact: 3N lease with 3 whole idle nodes in the same Slurm job 4002 -> instant Gang match!
    for idx in range(3):
        _write_watcher(
            spool_b,
            f"intact-n{idx}",
            alive_epoch=now - 5.0,
            ends_at_epoch=now + 6000.0,
            devices=("0", "1", "2", "3"),
            free=("0", "1", "2", "3"),
            slurm_job="4002",
        )

    router = AdaptiveSiteRouter(
        [
            SiteEndpoint("site-frag", exec_a, gpus_per_node=4, max_nodes=4),
            SiteEndpoint("site-intact", exec_b, gpus_per_node=4, max_nodes=4),
        ]
    )
    sel = router.select_site(req_gpus=12, req_wall_s=1800, now=now)
    assert sel.site_id == "site-intact"
    assert sel.tier == "instant_free_watcher"


def test_multi_site_ensure_capacity_reclaims_idle_leases_and_records_milestones(
    tmp_path: Path,
) -> None:
    """Verify MultiSiteSpoolExecutor forwards/summarizes RECLAIMED across sites & workflow milestones."""
    from agent_flow.workflows.perf_optimize_v2.execution.lease_bridge import (
        BrokerLeaseBackend,
        CommandOutput,
    )
    from agent_flow.workflows.perf_optimize_v2.run.workflow import PerfOptimizeV2Workflow
    from agent_flow.workflows.perf_optimize_v2.spec.task_schema import load_and_validate_task_yaml

    exec_a, spool_a, remote_spool_a = _make_mounted_executor(tmp_path, "site-a", gpus_per_node=4)
    exec_b, spool_b, remote_spool_b = _make_mounted_executor(tmp_path, "site-b", gpus_per_node=4)

    spec_a = LeaseSpec(
        cluster="slurm_broker",
        spool=remote_spool_a,
        nodes=4,
        gpus_per_node=4,
        helper_extra_args=("--cluster", "cluster-a"),
    )
    spec_b = LeaseSpec(
        cluster="slurm_broker",
        spool=remote_spool_b,
        nodes=1,
        gpus_per_node=4,
        helper_extra_args=("--cluster", "cluster-b"),
    )
    cancels_a: list[tuple[str, ...]] = []
    cancels_b: list[tuple[str, ...]] = []
    backend_a = BrokerLeaseBackend(
        spec=spec_a,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=lambda argv: (
            cancels_a.append(tuple(str(a) for a in argv)) or CommandOutput(0, stdout="ok\n")
        ),
    )
    backend_b = BrokerLeaseBackend(
        spec=spec_b,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=lambda argv: (
            cancels_b.append(tuple(str(a) for a in argv)) or CommandOutput(0, stdout="ok\n")
        ),
    )

    router = AdaptiveSiteRouter(
        [
            SiteEndpoint(
                "site-a",
                exec_a,
                lease_spec=spec_a,
                broker_backend=backend_a,
                gpus_per_node=4,
                max_nodes=8,
                interconnect_class="ib",
            ),
            SiteEndpoint(
                "site-b",
                exec_b,
                lease_spec=spec_b,
                broker_backend=backend_b,
                gpus_per_node=4,
                max_nodes=8,
                interconnect_class="roce",
            ),
        ]
    )
    multi = MultiSiteSpoolExecutor(router)

    t0 = 100_000.0

    def _write_site_watchers(ts: float, *, include_a: bool = True, include_b: bool = True) -> None:
        if include_a:
            for idx in range(4):
                _write_watcher(
                    spool_a,
                    f"a-n{idx}",
                    alive_epoch=ts - 5.0,
                    ends_at_epoch=ts + 8000.0,
                    devices=("0", "1", "2", "3"),
                    free=("0", "1", "2", "3"),
                    slurm_job="894985",
                )
        if include_b:
            _write_watcher(
                spool_b,
                "b-n0",
                alive_epoch=ts - 5.0,
                ends_at_epoch=ts + 8000.0,
                devices=("0", "1", "2", "3"),
                free=("0", "1", "2", "3"),
                slurm_job="77001",
            )

    # Tick 1 (t0): starts idle timers on both sites -> NOOP.
    _write_site_watchers(t0)
    s0 = multi.ensure_capacity_for_pending(now=t0)
    assert s0["action"] == "NOOP"
    assert cancels_a == [] and cancels_b == []

    # Tick 2 (t0 + 300s): 4N lease on site-a hits 300s -> RECLAIMED; 1N lease on site-b stays NOOP.
    _write_site_watchers(t0 + 300.0)
    s300 = multi.ensure_capacity_for_pending(now=t0 + 300.0)
    assert s300["action"] == "RECLAIMED"
    assert s300["site_id"] == "site-a"
    assert s300["interconnect_class"] == "ib"
    assert s300["job_id"] == "894985"
    assert s300["nodes"] == 4
    assert cancels_a == [("/opt/bin/slurm-broker", "job", "cancel", "cluster-a", "894985")]
    assert cancels_b == []
    by_site_300 = {d["site_id"]: d for d in s300["site_decisions"]}
    assert by_site_300["site-a"]["action"] == "RECLAIMED"
    assert by_site_300["site-b"]["action"] == "NOOP"

    # Tick 3 (t0 + 600s): 1N lease on site-b hits 600s -> RECLAIMED; site-a is NOOP.
    _write_site_watchers(t0 + 600.0, include_a=False, include_b=True)
    s600 = multi.ensure_capacity_for_pending(now=t0 + 600.0)
    assert s600["action"] == "RECLAIMED"
    assert s600["site_id"] == "site-b"
    assert s600["interconnect_class"] == "roce"
    assert s600["job_id"] == "77001"
    assert s600["nodes"] == 1
    assert cancels_b == [("/opt/bin/slurm-broker", "job", "cancel", "cluster-b", "77001")]

    # Priority check: RECLAIMED outranks ALREADY_PENDING, while PROVISIONED outranks RECLAIMED.
    fake_reclaim = _FakeSpoolExecutor(
        "site-a",
        "/shared/site-a/spool",
        lease_decision=LeaseDemandDecision(
            action="RECLAIMED",
            job_id="894985",
            nodes=4,
            reason="reclaimed idle 4-node lease 894985 after 300s idle",
        ),
    )
    fake_pending = _FakeSpoolExecutor(
        "site-b",
        "/shared/site-b/spool",
        lease_decision=LeaseDemandDecision(
            action="ALREADY_PENDING",
            job_id="895000",
            nodes=1,
            reason="queued",
        ),
    )
    multi_prio = MultiSiteSpoolExecutor(
        AdaptiveSiteRouter(
            [
                SiteEndpoint("site-a", fake_reclaim, interconnect_class="ib"),
                SiteEndpoint("site-b", fake_pending, interconnect_class="roce"),
            ]
        )
    )
    prio_res = multi_prio.ensure_capacity_for_pending()
    assert prio_res["action"] == "RECLAIMED"
    assert prio_res["site_id"] == "site-a"

    # Workflow delegated lease tick records LEASE_RECLAIMED into milestones.jsonl!
    import yaml

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    site_yaml = tmp_path / "site.yaml"
    site_yaml.write_text(
        yaml.safe_dump(
            {
                "trtllm_repo_path": str(repo_dir),
                "device": {"arch": "sm_100", "gpus_per_node": 4},
                "environment": {
                    "kind": "slurm_lease_spool",
                    "spool": str(spool_a),
                    "lease": {"provider": "native_slurm", "max_nodes": 4},
                },
            }
        ),
        encoding="utf-8",
    )
    task_yaml = tmp_path / "task.yaml"
    task_yaml.write_text(
        yaml.safe_dump(
            {
                "identity": {
                    "trtllm_repo_path": str(repo_dir),
                    "base_ref": "HEAD",
                    "checkpoint_path": str(tmp_path / "ckpt"),
                    "arch": "sm_100",
                },
                "scenario": {
                    "harness": "aiperf_agentx",
                    "harness_config": {"preset": "agentx_v2"},
                    "metric_policy": {
                        "x_axis": "interactivity_tok_s_user",
                        "y_axis": "throughput_tok_s_gpu",
                        "count_cached_tokens": True,
                    },
                    "invariants": {"max_seq_len": 131072},
                },
                "agents": {"defaults": {"backend": "devin", "model": "gemini-4-neon-xhigh"}},
            }
        ),
        encoding="utf-8",
    )
    task_spec = load_and_validate_task_yaml(task_yaml, site_path=site_yaml)
    ws = tmp_path / "ws_reclaim_ms"
    ws.mkdir()
    wf = PerfOptimizeV2Workflow(
        task_spec,
        ws,
        spool_executor=multi_prio,
        enable_auto_lease=True,
    )
    tick_fn = wf._build_lease_tick_fn(default_spool=str(spool_a))
    assert tick_fn is not None
    tick_out = tick_fn()
    assert tick_out is not None and tick_out["action"] == "RECLAIMED"
    ms_records = [
        json.loads(line)
        for line in (ws / "milestones.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(
        r.get("event") == "LEASE_RECLAIMED"
        and r.get("job_id") == "894985"
        and r.get("site_id") == "site-a"
        for r in ms_records
    )


# ---------------------------------------------------------------------------
# 10. Maintenance Window Detection, Circuit Breaker & Seamless Failover
# ---------------------------------------------------------------------------


def test_parse_sinfo_squeue_snapshot_detects_maintenance_window_and_unavailable_nodes() -> None:
    """Draining idle nodes + maintenance pending reasons must mark site unhealthy/blocked."""
    assert "reserved for maintenance" in MAINTENANCE_REASON_TOKENS
    assert "maint" in MAINTENANCE_NODE_STATES
    assert is_maintenance_reason("(ReqNodeNotAvail, Reserved for maintenance)") is True
    assert is_maintenance_reason("PartitionDown") is True
    assert is_maintenance_reason("(Resources)") is False

    # 1. Pre-maintenance draining cluster: sinfo still shows 42 idle nodes, while squeue jobs
    #    are locked in (ReqNodeNotAvail, Reserved for maintenance).
    sinfo_draining = """
PARTITION AVAIL  TIMELIMIT  NODES  STATE NODELIST
gpu*         up 4-00:00:00     42   idle node[001-042]
gpu*         up 4-00:00:00     18  alloc node[043-060]
gpu*         up 4-00:00:00      2  drain node[061-062]
"""
    squeue_pipe_maint = "\n".join(
        [
            "50001|PENDING|4|(ReqNodeNotAvail, Reserved for maintenance)",
            "50002|PENDING|4|(ReqNodeNotAvail, Reserved for maintenance)",
            "50003|PENDING|2|ReqNodeNotAvail, Reserved for maintenance",
            "50004|RUNNING|4|node[043-046]",
        ]
    )
    snap = parse_sinfo_squeue_snapshot(
        "site-b", sinfo_draining, squeue_pipe_maint, probed_at=2000.0
    )
    assert snap.healthy is False
    assert snap.maintenance_blocked is True
    assert snap.idle_nodes == 42
    assert snap.schedulable_pending_jobs == 0
    assert snap.schedulable_pending_nodes == 0
    assert "maintenance blocked" in snap.detail
    assert "maint_pending_jobs=3" in snap.detail
    assert snap.to_dict()["maintenance_blocked"] is True
    assert snap.to_dict()["healthy"] is False

    # Compact %t|%D|%R and tabular squeue formats also detect maintenance reservations.
    snap_compact = parse_sinfo_squeue_snapshot(
        "site-b",
        sinfo_draining,
        "PD|4|(ReqNodeNotAvail, Reserved for maintenance)\nPD|2|(PartitionInactive)\n",
    )
    assert snap_compact.healthy is False
    assert snap_compact.maintenance_blocked is True

    squeue_tabular_maint = """
             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)
            600001       gpu   lease1    user1 PD       0:00      4 (ReqNodeNotAvail, Reserved for maintenance)
            600002       gpu   lease2    user1 PD       0:00      4 (ReqNodeNotAvail, Reserved for maintenance)
"""
    snap_tabular = parse_sinfo_squeue_snapshot("site-b", sinfo_draining, squeue_tabular_maint)
    assert snap_tabular.healthy is False
    assert snap_tabular.maintenance_blocked is True

    # 2. Active maintenance: all parsed nodes are maint/resv/drng/down with 0 idle and empty squeue.
    sinfo_all_maint = """
PARTITION AVAIL  TIMELIMIT  NODES  STATE NODELIST
gpu*         up 4-00:00:00     40  maint node[001-040]
gpu*         up 4-00:00:00     16   resv node[041-056]
gpu*         up 4-00:00:00      4   drng node[057-060]
"""
    snap_all_unavail = parse_sinfo_squeue_snapshot("site-b", sinfo_all_maint, "")
    assert snap_all_unavail.healthy is False
    assert snap_all_unavail.maintenance_blocked is True
    assert snap_all_unavail.idle_nodes == 0
    assert "all_nodes_unavailable=True" in snap_all_unavail.detail

    # Partition AVAIL=down with idle nodes is also treated as all nodes unavailable.
    snap_part_down = parse_sinfo_squeue_snapshot(
        "site-b",
        "PARTITION AVAIL TIMELIMIT NODES STATE NODELIST\ngpu* down 4-00:00:00 32 idle node[01-32]\n",
        "",
    )
    assert snap_part_down.healthy is False
    assert snap_part_down.maintenance_blocked is True

    # 3. Busy healthy cluster (100% alloc, 0 idle, normal Resources queue) stays healthy!
    snap_busy = parse_sinfo_squeue_snapshot(
        "site-a",
        "PARTITION AVAIL TIMELIMIT NODES STATE NODELIST\ngpu* up 4-00:00:00 32 alloc node[01-32]\n",
        "7001|PENDING|4|(Resources)\n7002|PENDING|2|(Priority)\n",
    )
    assert snap_busy.healthy is True
    assert snap_busy.maintenance_blocked is False
    assert snap_busy.schedulable_pending_jobs == 2

    # 4. Single isolated maintenance job alongside 5 normal pending jobs stays healthy
    #    (maint job is excluded from schedulable count), whereas >= 2 maint jobs trips block.
    squeue_one_maint = "\n".join(
        [
            "7101|PENDING|4|(ReqNodeNotAvail, Reserved for maintenance)",
            *[f"720{i}|PENDING|1|(Resources)" for i in range(5)],
        ]
    )
    snap_one_maint = parse_sinfo_squeue_snapshot("site-a", sinfo_draining, squeue_one_maint)
    assert snap_one_maint.healthy is True
    assert snap_one_maint.maintenance_blocked is False
    assert snap_one_maint.schedulable_pending_jobs == 5

    squeue_two_maint = "\n".join(
        [
            "7101|PENDING|4|(ReqNodeNotAvail, Reserved for maintenance)",
            "7102|PENDING|4|(ReqNodeNotAvail, Reserved for maintenance)",
            *[f"720{i}|PENDING|1|(Resources)" for i in range(5)],
        ]
    )
    snap_two_maint = parse_sinfo_squeue_snapshot("site-a", sinfo_draining, squeue_two_maint)
    assert snap_two_maint.healthy is False
    assert snap_two_maint.maintenance_blocked is True


def test_build_site_queue_probe_requests_reason_format_and_falls_back_on_broker_flag_reject(
    tmp_path: Path,
) -> None:
    """cli._build_site_queue_probe passes reason format to squeue and detects maintenance."""
    import yaml

    from agent_flow.workflows.perf_optimize_v2.cli import _build_site_queue_probe
    from agent_flow.workflows.perf_optimize_v2.spec.task_schema import load_and_validate_task_yaml

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    task_file = tmp_path / "task.yaml"
    task_file.write_text(
        yaml.safe_dump(
            {
                "identity": {
                    "trtllm_repo_path": str(repo_dir),
                    "base_ref": "HEAD",
                    "checkpoint_path": str(tmp_path / "ckpt"),
                    "arch": "sm_100",
                },
                "scenario": {
                    "harness": "aiperf_agentx",
                    "harness_config": {"preset": "agentx_v2"},
                    "metric_policy": {
                        "x_axis": "interactivity_tok_s_user",
                        "y_axis": "throughput_tok_s_gpu",
                        "count_cached_tokens": True,
                    },
                    "invariants": {"max_seq_len": 131072},
                },
                "agents": {"defaults": {"backend": "devin", "model": "gemini-4-neon-xhigh"}},
            }
        ),
        encoding="utf-8",
    )
    site_b_file = tmp_path / "site-b.yaml"
    site_b_file.write_text(
        yaml.safe_dump(
            {
                "trtllm_repo_path": str(repo_dir),
                "device": {"arch": "sm_100", "gpus_per_node": 4},
                "environment": {
                    "kind": "slurm_lease_spool",
                    "spool": "/shared/site-b/spools/bench",
                    "lease": {
                        "provider": "slurm_broker",
                        "partition": "gpu-part",
                        "max_nodes": 8,
                        "helper_extra_args": ["--cluster", "cluster-b"],
                    },
                    "access": {"helper_cmd": ["/opt/bin/slurm-broker"]},
                },
            }
        ),
        encoding="utf-8",
    )
    spec_b = load_and_validate_task_yaml(task_file, site_path=site_b_file)

    seen_cmds: list[list[str]] = []

    def _runner_direct_reason(argv: Sequence[str]) -> CommandOutput:
        cmd = [str(a) for a in argv]
        seen_cmds.append(cmd)
        if "sinfo" in cmd:
            return CommandOutput(
                0,
                stdout=(
                    "PARTITION AVAIL TIMELIMIT NODES STATE NODELIST\n"
                    "gpu-part up 4-00:00:00 40 idle node[01-40]\n"
                ),
            )
        if "squeue" in cmd:
            assert "-o" in cmd and "%R" in cmd[cmd.index("-o") + 1]
            return CommandOutput(
                0,
                stdout=(
                    "8001|PENDING|4|(ReqNodeNotAvail, Reserved for maintenance)\n"
                    "8002|PENDING|4|(ReqNodeNotAvail, Reserved for maintenance)\n"
                ),
            )
        return CommandOutput(1, stderr=f"unexpected: {cmd}")

    probe_fn = _build_site_queue_probe("site-b", spec_b, command_runner=_runner_direct_reason)
    snap = probe_fn()
    assert snap.healthy is False
    assert snap.maintenance_blocked is True
    assert snap.idle_nodes == 40
    assert any("squeue" in cmd and "-o" in cmd for cmd in seen_cmds)

    # Broker that rejects -o falls back cleanly to plain `query <cluster> squeue -p <part>`.
    fallback_cmds: list[list[str]] = []

    def _runner_flag_reject(argv: Sequence[str]) -> CommandOutput:
        cmd = [str(a) for a in argv]
        fallback_cmds.append(cmd)
        if "sinfo" in cmd:
            return CommandOutput(
                0,
                stdout="PARTITION AVAIL TIMELIMIT NODES STATE NODELIST\ngpu-part up 4-00:00:00 20 idle node[01-20]\n",
            )
        if "squeue" in cmd and "-o" in cmd:
            return CommandOutput(2, stderr="unrecognized arguments: -o")
        if "squeue" in cmd:
            return CommandOutput(
                0,
                stdout=(
                    "JOBID PARTITION NAME USER ST TIME NODES NODELIST(REASON)\n"
                    "8001 gpu-part l1 u1 PD 0:00 4 (ReqNodeNotAvail, Reserved for maintenance)\n"
                    "8002 gpu-part l2 u1 PD 0:00 4 (ReqNodeNotAvail, Reserved for maintenance)\n"
                ),
            )
        return CommandOutput(1, stderr=f"unexpected: {cmd}")

    probe_fb = _build_site_queue_probe("site-b", spec_b, command_runner=_runner_flag_reject)
    snap_fb = probe_fb()
    assert snap_fb.healthy is False
    assert snap_fb.maintenance_blocked is True
    assert len([c for c in fallback_cmds if "squeue" in c]) == 2


def test_router_maintenance_failover_skips_lingering_watchers_and_recovers_after_ttl(
    tmp_path: Path,
) -> None:
    """Maintenance-blocked site-b fails over to site-a, ignores lingering watchers, recovers post-TTL."""
    exec_a, _spool_a, _ = _make_mounted_executor(tmp_path, "site-a", gpus_per_node=4)
    exec_b, spool_b, _ = _make_mounted_executor(tmp_path, "site-b", gpus_per_node=4)

    site_b_in_maint = {"active": True}
    probe_b_calls = 0

    def _probe_a() -> SiteQueueSnapshot:
        return parse_sinfo_squeue_snapshot(
            "site-a",
            "PARTITION AVAIL TIMELIMIT NODES STATE NODELIST\ngpu* up 4-00:00:00 4 idle node[01-04]\n",
            "101|PENDING|1|(Resources)\n",
            fairshare=0.6,
        )

    def _probe_b() -> SiteQueueSnapshot:
        nonlocal probe_b_calls
        probe_b_calls += 1
        sinfo = (
            "PARTITION AVAIL TIMELIMIT NODES STATE NODELIST\n"
            "gpu* up 4-00:00:00 48 idle node[01-48]\n"
        )
        if site_b_in_maint["active"]:
            squeue = (
                "501|PENDING|4|(ReqNodeNotAvail, Reserved for maintenance)\n"
                "502|PENDING|4|(ReqNodeNotAvail, Reserved for maintenance)\n"
            )
        else:
            squeue = ""
        return parse_sinfo_squeue_snapshot("site-b", sinfo, squeue, fairshare=0.95)

    router = AdaptiveSiteRouter(
        [
            SiteEndpoint(
                "site-a", exec_a, priority=0, min_probe_interval_s=180.0, queue_probe_fn=_probe_a
            ),
            SiteEndpoint(
                "site-b", exec_b, priority=1, min_probe_interval_s=180.0, queue_probe_fn=_probe_b
            ),
        ]
    )

    # 1. On-demand probe detects Reserved for maintenance on site-b (despite 48 idle nodes)
    #    and seamlessly fails over to healthy site-a with explicit failover reason.
    t0 = 10_000.0
    sel1 = router.select_site(req_gpus=4, req_wall_s=1800, now=t0)
    assert sel1.site_id == "site-a"
    assert sel1.tier == "fastest_queue"
    assert "failover excluding:" in sel1.reason
    assert "site-b" in sel1.reason
    assert "maintenance blocked" in sel1.reason
    assert probe_b_calls == 1

    # 2. Even if a lingering watcher file appears on site-b during cooldown, Tier 1 skips it!
    _write_watcher(
        spool_b,
        "w-lingering",
        alive_epoch=t0 + 15.0,
        free=("0", "1", "2", "3"),
        remaining_s=7200.0,
    )
    sel_during_cooldown = router.select_site(req_gpus=4, req_wall_s=1800, now=t0 + 20.0)
    assert sel_during_cooldown.site_id == "site-a"
    assert probe_b_calls == 1  # No repeated probe during cooldown.

    # 3. Explicit mark_site_unavailable(ttl_s=600.0) circuit-breaks site-b beyond min_probe_interval_s
    #    (even when preferred_site="site-b" and a local watcher file is present).
    router.mark_site_unavailable(
        "site-b",
        reason="site blocked by maintenance reservation",
        ttl_s=600.0,
        now=t0 + 30.0,
    )
    assert router.is_site_unavailable("site-b", now=t0 + 300.0) is True
    sel_pinned_failover = router.select_site(
        req_gpus=4,
        req_wall_s=1800,
        preferred_site="site-b",
        now=t0 + 300.0,
    )
    assert sel_pinned_failover.site_id == "site-a"
    assert "site-b" in sel_pinned_failover.reason
    assert probe_b_calls == 1  # Still inside 600s TTL (t0+300 < t0+630).

    # 4. Once maintenance ends and TTL expires (t0 + 630s), router auto-reprobes and shifts back!
    site_b_in_maint["active"] = False
    (spool_b / "watchers" / "w-lingering.json").unlink()
    assert router.is_site_unavailable("site-b", now=t0 + 630.0) is False
    sel_recovered = router.select_site(req_gpus=4, req_wall_s=1800, now=t0 + 630.0)
    assert sel_recovered.site_id == "site-b"
    assert sel_recovered.tier == "fastest_queue"
    assert sel_recovered.snapshot.healthy is True
    assert sel_recovered.snapshot.maintenance_blocked is False
    assert probe_b_calls == 2


def test_multi_site_ensure_capacity_maintenance_blocked_circuit_breaks_and_updates_free_gpus(
    tmp_path: Path,
) -> None:
    """MAINTENANCE_BLOCKED from site-b auto-trips circuit breaker, updates free_gpus, and fails over."""
    exec_a, spool_a, remote_spool_a = _make_mounted_executor(tmp_path, "site-a", gpus_per_node=4)
    exec_b, spool_b, remote_spool_b = _make_mounted_executor(tmp_path, "site-b", gpus_per_node=4)
    runner_dir = _make_runner_dir(tmp_path)
    base_cfg = tmp_path / "base_cfg.yaml"
    base_cfg.write_text("tensor_parallel_size: 4\n", encoding="utf-8")

    # Put one pending spool job on site-b whose active Slurm pending leases are blocked by maintenance.
    (spool_b / "pending" / "job-maint-1.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=1800\necho run\n",
        encoding="utf-8",
    )

    spec_a = LeaseSpec(cluster="site-a", spool=remote_spool_a, nodes=1, gpus_per_node=4)
    spec_b = LeaseSpec(cluster="site-b", spool=remote_spool_b, nodes=1, gpus_per_node=4)

    probe_b_count = 0

    def _probe_a() -> SiteQueueSnapshot:
        return SiteQueueSnapshot("site-a", healthy=True, idle_nodes=2, schedulable_pending_jobs=1)

    def _probe_b() -> SiteQueueSnapshot:
        nonlocal probe_b_count
        probe_b_count += 1
        # Even if site-b's stale/optimistic probe claims 40 idle nodes, circuit breaker blocks it!
        return SiteQueueSnapshot("site-b", healthy=True, idle_nodes=40, schedulable_pending_jobs=0)

    def _fake_ensure(
        spec: LeaseSpec,
        local_spool: Path,
        *,
        broker_backend: Any = None,
        session_entry_script: str = "",
        max_wall_s: int | None = None,
        max_nodes: int | None = None,
        now: float | None = None,
    ) -> LeaseDemandDecision:
        del local_spool, broker_backend, session_entry_script, max_wall_s, max_nodes, now
        if spec.cluster == "site-b":
            return LeaseDemandDecision(
                action="MAINTENANCE_BLOCKED",
                job_id="9901,9902",
                nodes=2,
                reason=(
                    "site blocked by maintenance reservation; cancelled 2 blocked pending lease(s): "
                    "9901 ((ReqNodeNotAvail, Reserved for maintenance)), "
                    "9902 ((ReqNodeNotAvail, Reserved for maintenance))"
                ),
            )
        return LeaseDemandDecision(action="NOOP", reason="no pending spool jobs")

    clock_now = [50_000.0]
    router = AdaptiveSiteRouter(
        [
            SiteEndpoint(
                "site-a",
                exec_a,
                lease_spec=spec_a,
                gpus_per_node=4,
                max_nodes=8,
                priority=0,
                interconnect_class="ib",
                queue_probe_fn=_probe_a,
            ),
            SiteEndpoint(
                "site-b",
                exec_b,
                lease_spec=spec_b,
                gpus_per_node=4,
                max_nodes=8,
                priority=1,
                interconnect_class="roce",
                queue_probe_fn=_probe_b,
            ),
        ],
        clock=lambda: clock_now[0],
    )
    multi = MultiSiteSpoolExecutor(router, lease_ensure_fn=_fake_ensure)

    # Before maintenance detection: both sites counted (4 + 4 = 8 GPUs).
    assert multi.free_gpus() == 8

    # ensure_capacity_for_pending sees MAINTENANCE_BLOCKED on site-b and immediately trips breaker!
    summary = multi.ensure_capacity_for_pending(now=clock_now[0])
    assert summary["action"] == "MAINTENANCE_BLOCKED"
    assert summary["site_id"] == "site-b"
    assert summary["job_id"] == "9901,9902"
    assert router.is_site_unavailable("site-b") is True

    # free_gpus() immediately excludes maintenance-blocked site-b and reports only site-a (4 GPUs).
    assert multi.free_gpus() == 4

    # Subsequent submissions route 100% to healthy site-a with zero probes to site-b!
    for i in range(3):
        meta = multi.submit_bench_candidate(
            {"id": f"cand-{i}", "gpus": 4},
            commit_sha="abc1234",
            runner_dir=runner_dir,
            out_dir=tmp_path / f"out-{i}",
            base_config_path=base_cfg,
            wall_s=1800,
        )
        assert meta["site_id"] == "site-a"
        assert "site-b" in meta["selection_reason"]
        assert "maintenance blocked" in meta["selection_reason"]
    assert probe_b_count == 0

    # If all configured sites enter maintenance, free_gpus() reports 0 (never over-reports capacity).
    router.mark_site_unavailable("site-a", reason="site-a maintenance", ttl_s=600.0)
    assert multi.free_gpus() == 0
    assert DEFAULT_MAINTENANCE_UNAVAILABLE_TTL_S == pytest.approx(600.0)

    # End-to-end with real lease_bridge.ensure_capacity_for_pending + BrokerLeaseBackend:
    # cancels maintenance-blocked pending lease on site-b and auto-circuit-breaks site-b.
    exec_a2, _spool_a2, remote_spool_a2 = _make_mounted_executor(tmp_path / "e2e", "site-a")
    exec_b2, spool_b2, remote_spool_b2 = _make_mounted_executor(tmp_path / "e2e", "site-b")
    (spool_b2 / "pending" / "bench-e2e.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=1800\necho e2e\n",
        encoding="utf-8",
    )
    spec_a2 = LeaseSpec(
        cluster="slurm_broker",
        spool=remote_spool_a2,
        nodes=1,
        gpus_per_node=4,
        helper_extra_args=("--cluster", "cluster-a"),
    )
    spec_b2 = LeaseSpec(
        cluster="slurm_broker",
        spool=remote_spool_b2,
        nodes=1,
        gpus_per_node=4,
        helper_extra_args=("--cluster", "cluster-b"),
    )
    b2_cancels: list[tuple[str, ...]] = []
    b2_submits: list[tuple[str, ...]] = []

    def _b2_runner(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if "list" in cmd:
            return CommandOutput(
                0,
                stdout=json.dumps(
                    [
                        {
                            "job_id": "8801",
                            "job_name": "perfopt-bench-lease-1n-m1",
                            "state": "PENDING",
                            "nodes": 1,
                            "time_limit": "04:00:00",
                            "reason": "(ReqNodeNotAvail, Reserved for maintenance)",
                        }
                    ]
                ),
            )
        if "cancel" in cmd:
            b2_cancels.append(cmd)
            return CommandOutput(0, stdout="ok\n")
        if "submit" in cmd:
            b2_submits.append(cmd)
            return CommandOutput(0, stdout=json.dumps({"job_id": "8899"}))
        return CommandOutput(1, stderr=f"unexpected: {cmd}")

    backend_b2 = BrokerLeaseBackend(
        spec=spec_b2,
        broker_cli="/opt/bin/slurm-broker",
        command_runner=_b2_runner,
    )
    router_e2e = AdaptiveSiteRouter(
        [
            SiteEndpoint(
                "site-a",
                exec_a2,
                lease_spec=spec_a2,
                gpus_per_node=4,
                max_nodes=8,
                queue_probe_fn=lambda: SiteQueueSnapshot("site-a", healthy=True, idle_nodes=1),
            ),
            SiteEndpoint(
                "site-b",
                exec_b2,
                lease_spec=spec_b2,
                broker_backend=backend_b2,
                gpus_per_node=4,
                max_nodes=8,
                queue_probe_fn=lambda: SiteQueueSnapshot("site-b", healthy=True, idle_nodes=50),
            ),
        ]
    )
    multi_e2e = MultiSiteSpoolExecutor(router_e2e)
    e2e_summary = multi_e2e.ensure_capacity_for_pending()
    assert e2e_summary["action"] == "MAINTENANCE_BLOCKED"
    assert e2e_summary["site_id"] == "site-b"
    assert e2e_summary["job_id"] == "8801"
    assert b2_cancels == [("/opt/bin/slurm-broker", "job", "cancel", "cluster-b", "8801")]
    assert b2_submits == []
    assert router_e2e.is_site_unavailable("site-b") is True
    assert multi_e2e.free_gpus() == 4
    e2e_meta = multi_e2e.submit_sweep_plan(
        {"id": "t-e2e", "gpus": 4},
        sweep_points=[{"point_id": "c16", "concurrency": 16}],
        runner_dir=runner_dir,
        out_dir=tmp_path / "e2e-out",
        base_config_path=base_cfg,
        wall_s=1800,
    )
    assert e2e_meta["site_id"] == "site-a"

    # Also verify executor-delegated ensure_capacity_for_pending path auto-trips circuit breaker.
    fake_a = _FakeSpoolExecutor("site-a", "/shared/site-a/spool", gpus_per_node=16)
    fake_b = _FakeSpoolExecutor(
        "site-b",
        "/shared/site-b/spool",
        gpus_per_node=16,
        lease_decision=LeaseDemandDecision(
            action="MAINTENANCE_BLOCKED",
            job_id="7001",
            nodes=1,
            reason="site blocked by maintenance reservation; cancelled 1 blocked pending lease(s)",
        ),
    )
    router_delegated = AdaptiveSiteRouter(
        [
            SiteEndpoint("site-a", fake_a, gpus_per_node=4, max_nodes=4),
            SiteEndpoint("site-b", fake_b, gpus_per_node=4, max_nodes=4),
        ]
    )
    multi_delegated = MultiSiteSpoolExecutor(router_delegated)
    del_summary = multi_delegated.ensure_capacity_for_pending()
    assert del_summary["action"] == "MAINTENANCE_BLOCKED"
    assert del_summary["site_id"] == "site-b"
    assert router_delegated.is_site_unavailable("site-b") is True
    assert multi_delegated.free_gpus() == 16


def test_multi_site_maintenance_cooldown_three_ticks_zero_resubmit_and_failover(
    tmp_path: Path,
) -> None:
    """3x 60s ticks: Tick 1 cancels + fails over (rc=75) + 600s breaker; Tick 2/3 do 0 submits; post-TTL recovers."""
    from agent_flow.workflows.perf_optimize_v2.execution.spool_adapter import poll_spool_job

    exec_a, spool_a, remote_spool_a = _make_mounted_executor(tmp_path, "site-a", gpus_per_node=4)
    exec_b, spool_b, remote_spool_b = _make_mounted_executor(tmp_path, "site-b", gpus_per_node=4)

    spec_a = LeaseSpec(
        cluster="slurm_broker",
        spool=remote_spool_a,
        nodes=1,
        gpus_per_node=4,
        helper_extra_args=("--cluster", "cluster-a"),
    )
    spec_b = LeaseSpec(
        cluster="slurm_broker",
        spool=remote_spool_b,
        nodes=1,
        gpus_per_node=4,
        helper_extra_args=("--cluster", "cluster-b"),
    )

    state_a: dict[str, Any] = {"jobs": [], "submits": [], "next_id": 5101}
    state_b: dict[str, Any] = {
        "in_maint": True,
        "jobs": [
            {
                "job_id": "8801",
                "job_name": "perfopt-bench-lease-1n-m1",
                "state": "PENDING",
                "nodes": 1,
                "time_limit": "04:00:00",
                "reason": "(ReqNodeNotAvail, Reserved for maintenance)",
            }
        ],
        "lists": 0,
        "submits": [],
        "cancels": [],
        "next_id": 8802,
    }

    def _runner_a(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if "list" in cmd:
            return CommandOutput(0, stdout=json.dumps(state_a["jobs"]))
        if "submit" in cmd:
            state_a["submits"].append(cmd)
            jid = str(state_a["next_id"])
            state_a["next_id"] += 1
            state_a["jobs"].append(
                {
                    "job_id": jid,
                    "job_name": cmd[cmd.index("--job-name") + 1],
                    "state": "PENDING",
                    "nodes": int(cmd[cmd.index("--nodes") + 1]),
                    "time_limit": cmd[cmd.index("--time-limit") + 1],
                }
            )
            return CommandOutput(0, stdout=json.dumps({"job_id": jid}))
        return CommandOutput(1, stderr=f"unexpected a: {cmd}")

    def _runner_b(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if "list" in cmd:
            state_b["lists"] += 1
            return CommandOutput(0, stdout=json.dumps(state_b["jobs"]))
        if "cancel" in cmd:
            jid = cmd[-1]
            state_b["cancels"].append(jid)
            state_b["jobs"] = [j for j in state_b["jobs"] if j["job_id"] != jid]
            return CommandOutput(0, stdout="ok\n")
        if "submit" in cmd:
            state_b["submits"].append(cmd)
            jid = str(state_b["next_id"])
            state_b["next_id"] += 1
            state_b["jobs"].append(
                {
                    "job_id": jid,
                    "job_name": cmd[cmd.index("--job-name") + 1],
                    "state": "PENDING",
                    "nodes": int(cmd[cmd.index("--nodes") + 1]),
                    "time_limit": cmd[cmd.index("--time-limit") + 1],
                    "reason": "(ReqNodeNotAvail, Reserved for maintenance)"
                    if state_b["in_maint"]
                    else "(Resources)",
                }
            )
            return CommandOutput(0, stdout=json.dumps({"job_id": jid}))
        return CommandOutput(1, stderr=f"unexpected b: {cmd}")

    be_a = BrokerLeaseBackend(
        spec=spec_a, broker_cli="/opt/bin/slurm-broker", command_runner=_runner_a
    )
    be_b = BrokerLeaseBackend(
        spec=spec_b, broker_cli="/opt/bin/slurm-broker", command_runner=_runner_b
    )

    clock_now = [60_000.0]
    router = AdaptiveSiteRouter(
        [
            SiteEndpoint(
                "site-a",
                exec_a,
                lease_spec=spec_a,
                broker_backend=be_a,
                gpus_per_node=4,
                max_nodes=8,
                priority=0,
                queue_probe_fn=lambda: SiteQueueSnapshot("site-a", healthy=True, idle_nodes=4),
            ),
            SiteEndpoint(
                "site-b",
                exec_b,
                lease_spec=spec_b,
                broker_backend=be_b,
                gpus_per_node=4,
                max_nodes=8,
                priority=1,
                queue_probe_fn=lambda: SiteQueueSnapshot(
                    "site-b",
                    healthy=not state_b["in_maint"],
                    idle_nodes=40,
                    maintenance_blocked=state_b["in_maint"],
                ),
            ),
        ],
        clock=lambda: clock_now[0],
    )
    multi = MultiSiteSpoolExecutor(router)

    # Stranded pending job on site-b with token.
    (spool_b / "pending" / "bench-stranded.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-ms-01 wall=1800\necho stranded\n",
        encoding="utf-8",
    )

    # Tick 1 (t0): cancels blocked lease 8801, fails over pending job (rc=75), trips 600s breaker.
    t0 = clock_now[0]
    s1 = multi.ensure_capacity_for_pending(now=t0)
    assert s1["action"] == "MAINTENANCE_BLOCKED"
    assert s1["site_id"] == "site-b"
    assert s1["job_id"] == "8801"
    assert state_b["cancels"] == ["8801"]
    assert state_b["submits"] == []
    assert state_b["lists"] == 1
    assert router.is_site_unavailable("site-b", now=t0) is True
    assert not (spool_b / "pending" / "bench-stranded.sh").exists()
    assert (spool_b / "done" / "bench-stranded.rc").read_text(encoding="utf-8").strip() == "75"
    rec = json.loads((spool_b / "done" / "bench-stranded.json").read_text(encoding="utf-8"))
    assert rec["name"] == "bench-stranded"
    assert rec["rc"] == 75
    assert rec["reason"] == "maintenance_blocked"
    assert rec["token"] == "tok-ms-01"
    polled = poll_spool_job(spool_b, "bench-stranded", token="tok-ms-01")
    assert polled.done is True
    assert polled.rc == 75
    assert polled.reason == "maintenance_blocked"

    # Tick 2 (t0 + 60s): even if another job sits in site-b/pending, 0 broker calls to site-b!
    (spool_b / "pending" / "bench-stray.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-ms-02 wall=1800\necho stray\n",
        encoding="utf-8",
    )
    clock_now[0] = t0 + 60.0
    s2 = multi.ensure_capacity_for_pending(now=clock_now[0])
    assert s2["action"] == "MAINTENANCE_BLOCKED"
    assert s2["site_id"] == "site-b"
    assert "maintenance cooldown active" in s2["reason"]
    assert state_b["submits"] == []
    assert state_b["lists"] == 1  # Zero extra broker calls during cooldown!
    assert not (spool_b / "pending" / "bench-stray.sh").exists()
    polled2 = poll_spool_job(spool_b, "bench-stray", token="tok-ms-02")
    assert polled2.done is True
    assert polled2.rc == 75
    assert polled2.reason == "maintenance_blocked"

    # Tick 3 (t0 + 120s): healthy site-a provisions while site-b stays in cooldown with 0 submits!
    (spool_a / "pending" / "bench-rerouted.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-a-01 wall=1800\necho healthy\n",
        encoding="utf-8",
    )
    clock_now[0] = t0 + 120.0
    s3 = multi.ensure_capacity_for_pending(now=clock_now[0])
    assert s3["action"] == "PROVISIONED"
    assert s3["site_id"] == "site-a"
    assert s3["job_id"] == "5101"
    assert len(state_a["submits"]) == 1
    assert state_b["submits"] == []
    assert state_b["lists"] == 1
    site_b_dec = next(d for d in s3["site_decisions"] if d["site_id"] == "site-b")
    assert site_b_dec["action"] == "MAINTENANCE_BLOCKED"
    assert "maintenance cooldown active" in site_b_dec["reason"]

    # Tick 4 (t0 + 600s, TTL expired): site-b recovers, free_gpus restores, provisioning resumes!
    state_b["in_maint"] = False
    (spool_a / "pending" / "bench-rerouted.sh").unlink()
    (spool_b / "pending" / "bench-after-maint.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-b-ok wall=1800\necho recovered\n",
        encoding="utf-8",
    )
    clock_now[0] = t0 + 600.0
    assert router.is_site_unavailable("site-b", now=clock_now[0]) is False
    assert multi.free_gpus() == 8
    s4 = multi.ensure_capacity_for_pending(now=clock_now[0])
    assert s4["action"] == "PROVISIONED"
    assert s4["site_id"] == "site-b"
    assert s4["job_id"] == "8802"
    assert len(state_b["submits"]) == 1

    # Also verify delegated spool_executor.ensure_capacity_for_pending is NOT invoked during cooldown.
    fake_a = _FakeSpoolExecutor("site-a", "/shared/site-a/spool", gpus_per_node=4)
    fake_b = _FakeSpoolExecutor(
        "site-b",
        "/shared/site-b/spool",
        gpus_per_node=4,
        lease_decision=LeaseDemandDecision(
            action="MAINTENANCE_BLOCKED",
            job_id="9001",
            nodes=1,
            reason="site blocked by maintenance reservation",
        ),
    )
    del_clock = [70_000.0]
    router_del = AdaptiveSiteRouter(
        [
            SiteEndpoint("site-a", fake_a, gpus_per_node=4, max_nodes=4),
            SiteEndpoint("site-b", fake_b, gpus_per_node=4, max_nodes=4),
        ],
        clock=lambda: del_clock[0],
    )
    multi_del = MultiSiteSpoolExecutor(router_del)
    d_t1 = multi_del.ensure_capacity_for_pending(now=del_clock[0])
    assert d_t1["action"] == "MAINTENANCE_BLOCKED"
    assert len([c for c in fake_b.calls if c[0] == "ensure_capacity_for_pending"]) == 1

    del_clock[0] += 60.0
    d_t2 = multi_del.ensure_capacity_for_pending(now=del_clock[0])
    assert d_t2["action"] == "MAINTENANCE_BLOCKED"
    assert "maintenance cooldown active" in d_t2["reason"]
    assert len([c for c in fake_b.calls if c[0] == "ensure_capacity_for_pending"]) == 1

    del_clock[0] += 60.0
    d_t3 = multi_del.ensure_capacity_for_pending(now=del_clock[0])
    assert d_t3["action"] == "MAINTENANCE_BLOCKED"
    assert len([c for c in fake_b.calls if c[0] == "ensure_capacity_for_pending"]) == 1

    # After 600s TTL expires, delegated ensure_capacity_for_pending is called again.
    del_clock[0] = 70_000.0 + 600.0
    multi_del.ensure_capacity_for_pending(now=del_clock[0])
    assert len([c for c in fake_b.calls if c[0] == "ensure_capacity_for_pending"]) == 2


def test_multi_site_preferred_healthy_spool_dir_skips_unavailable_maintenance_site(
    tmp_path: Path,
) -> None:
    """When site-b is circuit-broken via mark_site_unavailable, preferred_healthy_spool_dir returns site-a."""
    exec_a, spool_a, remote_spool_a = _make_mounted_executor(tmp_path, "site-a", gpus_per_node=4)
    exec_b, spool_b, remote_spool_b = _make_mounted_executor(tmp_path, "site-b", gpus_per_node=4)

    clock_now = [80_000.0]
    router = AdaptiveSiteRouter(
        [
            SiteEndpoint("site-b", exec_b, priority=1, gpus_per_node=4, max_nodes=4),
            SiteEndpoint("site-a", exec_a, priority=0, gpus_per_node=4, max_nodes=4),
        ],
        clock=lambda: clock_now[0],
    )
    multi = MultiSiteSpoolExecutor(router, default_preferred_site="site-b")

    # 1. Both sites healthy -> higher-priority preferred site-b wins.
    assert multi.preferred_healthy_site().site_id == "site-b"
    assert multi.preferred_healthy_spool_dir() == remote_spool_b
    assert multi.preferred_healthy_spool_dir(local=True) == str(spool_b)
    assert multi.default_spool_dir == remote_spool_b

    # 2. Circuit-break site-b for maintenance -> seamlessly switches to healthy site-a!
    router.mark_site_unavailable(
        "site-b",
        reason="ReqNodeNotAvail, Reserved for maintenance",
        ttl_s=600.0,
        now=clock_now[0],
    )
    clock_now[0] += 30.0
    assert router.is_site_unavailable("site-b", now=clock_now[0]) is True
    assert multi.preferred_healthy_site(now=clock_now[0]).site_id == "site-a"
    assert multi.preferred_healthy_spool_dir(now=clock_now[0]) == remote_spool_a
    assert multi.preferred_healthy_spool_dir(now=clock_now[0], local=True) == str(spool_a)
    assert multi.default_spool_dir == remote_spool_a

    snap = multi.resource_snapshot()
    assert snap["preferred_healthy_site"] == "site-a"
    assert snap["preferred_healthy_spool_dir"] == remote_spool_a
    assert snap["default_spool_dir"] == remote_spool_a
    assert snap["unavailable_sites"] == ["site-b"]
    assert snap["sites"]["site-b"]["unavailable"] is True
    assert snap["sites"]["site-a"]["unavailable"] is False

    # 3. Once the maintenance TTL expires, preferred_healthy_spool_dir recovers back to site-b.
    clock_now[0] = 80_000.0 + 600.0
    assert router.is_site_unavailable("site-b", now=clock_now[0]) is False
    assert multi.preferred_healthy_site(now=clock_now[0]).site_id == "site-b"
    assert multi.preferred_healthy_spool_dir(now=clock_now[0]) == remote_spool_b
    assert multi.default_spool_dir == remote_spool_b


def test_tier1_avoids_watchers_in_handover_window_pickable_false(tmp_path: Path) -> None:
    """Watchers in a handover window (without successor yet) are pickable=False for Tier 1."""
    exec_a, spool_a, _ = _make_mounted_executor(tmp_path, "site-a", gpus_per_node=4)
    exec_b, spool_b, _ = _make_mounted_executor(tmp_path, "site-b", gpus_per_node=4)
    now = 5000.0

    # 1. site-a has a live free watcher inside handover window (no successor yet),
    #    even with remaining_s=3600 >= 1800+180; site-b has a healthy non-handover watcher (2400s).
    _write_watcher(
        spool_a,
        "w-a-handover",
        alive_epoch=now - 5.0,
        free=("0", "1", "2", "3"),
        remaining_s=3600,
        handover={"since": "2026-01-01T00:00:00Z"},
    )
    _write_watcher(
        spool_b,
        "w-b-healthy",
        alive_epoch=now - 5.0,
        free=("0", "1", "2", "3"),
        remaining_s=2400,
    )

    probe_calls: list[str] = []
    router = AdaptiveSiteRouter(
        [
            SiteEndpoint(
                "site-a",
                exec_a,
                priority=0,
                queue_probe_fn=lambda: (
                    probe_calls.append("site-a") or SiteQueueSnapshot("site-a", idle_nodes=0)
                ),
            ),
            SiteEndpoint(
                "site-b",
                exec_b,
                priority=1,
                queue_probe_fn=lambda: (
                    probe_calls.append("site-b") or SiteQueueSnapshot("site-b", idle_nodes=4)
                ),
            ),
        ]
    )

    sel = router.select_site(req_gpus=4, req_wall_s=1800, now=now)
    assert sel.tier == "instant_free_watcher"
    assert sel.site_id == "site-b"
    assert probe_calls == []  # zero network probes needed because healthy site-b won Tier 1!

    snap_a = router.probe_site("site-a", now=now)
    assert snap_a.alive_watchers == 1
    assert snap_a.in_handover is True
    assert snap_a.pickable is False
    assert snap_a.to_dict()["in_handover"] is True
    assert snap_a.to_dict()["pickable"] is False

    # 2. When NO healthy non-handover watcher exists, a handover watcher with short remaining_s
    #    (< req_wall_s + handover_margin_s) is NOT a Tier 1 hit; router falls through to Tier 2.
    (spool_b / "watchers" / "w-b-healthy.json").unlink()
    _write_watcher(
        spool_a,
        "w-a-handover",
        alive_epoch=now - 2.0,
        free=("0", "1", "2", "3"),
        remaining_s=1500,
        handover={"since": "2026-01-01T00:00:00Z"},
    )
    sel_t2 = router.select_site(req_gpus=4, req_wall_s=1800, now=now + 10.0)
    assert sel_t2.tier == "fastest_queue"
    assert sel_t2.site_id == "site-b"

    # 3. Same site holding BOTH a handover allocation (job 101) AND a fresh healthy allocation
    #    (job 102) IS pickable via job 102!
    _write_watcher(
        spool_a,
        "w-a-fresh",
        alive_epoch=now + 15.0,
        free=("0", "1", "2", "3"),
        remaining_s=10800,
        slurm_job="102",
    )
    sel_fresh = router.select_site(req_gpus=4, req_wall_s=1800, now=now + 20.0)
    assert sel_fresh.tier == "instant_free_watcher"
    assert sel_fresh.site_id == "site-a"
    snap_a_fresh = router.probe_site("site-a", now=now + 20.0)
    assert snap_a_fresh.in_handover is False
    assert snap_a_fresh.pickable is True
    assert snap_a_fresh.alive_free_gpus == 4

    # 4. Remote-only SiteQueueSnapshot with in_handover=True also marks pickable=False.
    snap_remote_ho = SiteQueueSnapshot(
        "remote-a",
        alive_watchers=1,
        alive_free_gpus=4,
        alive_max_remaining_s=7200.0,
        in_handover=True,
    )
    assert snap_remote_ho.pickable is False
    remote_router = AdaptiveSiteRouter(
        [
            SiteEndpoint(
                "remote-a",
                _FakeSpoolExecutor("remote-a", "/remote/a"),
                priority=0,
                queue_probe_fn=lambda: snap_remote_ho,
            ),
            SiteEndpoint(
                "remote-b",
                _FakeSpoolExecutor("remote-b", "/remote/b"),
                priority=1,
                queue_probe_fn=lambda: SiteQueueSnapshot(
                    "remote-b",
                    idle_nodes=8,
                    schedulable_pending_jobs=0,
                ),
            ),
        ]
    )
    sel_remote = remote_router.select_site(req_gpus=4, req_wall_s=1800, now=now)
    assert sel_remote.tier == "fastest_queue"
    assert sel_remote.site_id == "remote-b"


def test_maintenance_circuit_breaker_persists_across_hot_restart_and_exponential_backoff(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Maintenance breaker persists to .site_maintenance.json, survives restart, and backs off 600->1800->3600s."""
    exec_a, spool_a, remote_spool_a = _make_mounted_executor(tmp_path, "site-a", gpus_per_node=4)
    exec_b, spool_b, remote_spool_b = _make_mounted_executor(tmp_path, "site-b", gpus_per_node=4)
    exec_c, spool_c, remote_spool_c = _make_mounted_executor(tmp_path, "site-c", gpus_per_node=4)

    assert DEFAULT_MAINTENANCE_UNAVAILABLE_TTL_S == pytest.approx(600.0)
    assert DEFAULT_MAINTENANCE_MAX_COOLDOWN_S == pytest.approx(3600.0)
    assert MAINTENANCE_BACKOFF_SCHEDULE_S == (600.0, 1800.0, 3600.0)

    clock_now = [100_000.0]
    probe_b_state = {"in_maint": True, "calls": 0}

    def _probe_a() -> SiteQueueSnapshot:
        return SiteQueueSnapshot("site-a", healthy=True, idle_nodes=4)

    def _probe_b() -> SiteQueueSnapshot:
        probe_b_state["calls"] += 1
        if probe_b_state["in_maint"]:
            return SiteQueueSnapshot(
                "site-b",
                healthy=False,
                idle_nodes=0,
                maintenance_blocked=True,
                detail="ReqNodeNotAvail, Reserved for maintenance",
            )
        return SiteQueueSnapshot("site-b", healthy=True, idle_nodes=32)

    def _probe_c() -> SiteQueueSnapshot:
        return SiteQueueSnapshot("site-c", healthy=True, idle_nodes=2)

    def _make_endpoints() -> list[SiteEndpoint]:
        return [
            SiteEndpoint(
                "site-a", exec_a, priority=0, gpus_per_node=4, max_nodes=4, queue_probe_fn=_probe_a
            ),
            SiteEndpoint(
                "site-b", exec_b, priority=1, gpus_per_node=4, max_nodes=4, queue_probe_fn=_probe_b
            ),
            SiteEndpoint(
                "site-c", exec_c, priority=2, gpus_per_node=4, max_nodes=4, queue_probe_fn=_probe_c
            ),
        ]

    # 1. Cold-pool ordering: all 3 sites healthy with 0 live watchers -> MUST pick primary endpoints[0] (site-a),
    #    never reversing to priority=2 (site-c)!
    router1 = AdaptiveSiteRouter(_make_endpoints(), clock=lambda: clock_now[0])
    multi1 = MultiSiteSpoolExecutor(router1)
    assert multi1.preferred_healthy_site().site_id == "site-a"
    assert multi1.preferred_healthy_spool_dir() == remote_spool_a

    # 2. Mark site-b maintenance-blocked (hit #1 -> 600s) -> writes .site_maintenance.json atomically.
    t0 = clock_now[0]
    router1.mark_site_unavailable(
        "site-b",
        reason="ReqNodeNotAvail, Reserved for maintenance",
        now=t0,
    )
    maint_file_b = spool_b / SITE_MAINTENANCE_FILENAME
    assert maint_file_b.is_file()
    persisted1 = json.loads(maint_file_b.read_text(encoding="utf-8"))
    assert persisted1["site_id"] == "site-b"
    assert persisted1["streak"] == 1
    assert persisted1["until_epoch"] == pytest.approx(t0 + 600.0)
    assert "Reserved for maintenance" in persisted1["reason"]
    assert persisted1["updated_at"]

    # 3. Simulate hot restart 30s later with brand-new AdaptiveSiteRouter + MultiSiteSpoolExecutor!
    clock_now[0] = t0 + 30.0
    router_restarted = AdaptiveSiteRouter(_make_endpoints(), clock=lambda: clock_now[0])
    multi_restarted = MultiSiteSpoolExecutor(router_restarted)
    assert router_restarted.is_site_unavailable("site-b") is True
    assert multi_restarted.preferred_healthy_site().site_id == "site-a"
    assert multi_restarted.preferred_healthy_spool_dir() == remote_spool_a
    # Even if site-a is also unavailable, site-b is still skipped in favor of healthy site-c.
    router_restarted.mark_site_unavailable("site-a", reason="site-a maint", ttl_s=120.0)
    assert multi_restarted.preferred_healthy_site().site_id == "site-c"
    assert multi_restarted.preferred_healthy_spool_dir() == remote_spool_c
    router_restarted.clear_site_unavailable("site-a")
    assert not (spool_a / SITE_MAINTENANCE_FILENAME).exists()

    # select_site avoids site-b (even when pinned) with zero probes to site-b!
    sel_after_restart = router_restarted.select_site(
        req_gpus=4, req_wall_s=1800, preferred_site="site-b", now=clock_now[0]
    )
    assert sel_after_restart.site_id == "site-a"
    assert "site-b" in sel_after_restart.reason
    assert probe_b_state["calls"] == 0

    # 4. Exponential backoff across consecutive maintenance hits (surviving restart):
    #    Hit #1 was 600s (t0 + 600). At expiry (t0 + 600), Hit #2 -> 1800s (until t0 + 2400).
    t1 = t0 + 600.0
    clock_now[0] = t1
    assert router_restarted.is_site_unavailable("site-b", now=t1) is False
    snap2 = router_restarted.probe_site("site-b", now=t1)
    assert snap2.maintenance_blocked is True
    assert probe_b_state["calls"] == 1
    persisted2 = json.loads(maint_file_b.read_text(encoding="utf-8"))
    assert persisted2["streak"] == 2
    assert persisted2["until_epoch"] == pytest.approx(t1 + 1800.0)
    assert router_restarted.is_site_unavailable("site-b", now=t1 + 1799.0) is True

    #    Hit #3 at t1 + 1800 -> 3600s cap (until t2 + 3600).
    t2 = t1 + 1800.0
    clock_now[0] = t2
    router_restarted.mark_site_unavailable("site-b", reason="still in maintenance", now=t2)
    persisted3 = json.loads(maint_file_b.read_text(encoding="utf-8"))
    assert persisted3["streak"] == 3
    assert persisted3["until_epoch"] == pytest.approx(t2 + 3600.0)
    assert router_restarted.is_site_unavailable("site-b", now=t2 + 3599.0) is True

    #    Hit #4 at t2 + 3600 -> stays capped at 3600s!
    t3 = t2 + 3600.0
    clock_now[0] = t3
    router_restarted.mark_site_unavailable("site-b", reason="extended maintenance", now=t3)
    persisted4 = json.loads(maint_file_b.read_text(encoding="utf-8"))
    assert persisted4["streak"] == 4
    assert persisted4["until_epoch"] == pytest.approx(t3 + 3600.0)

    # 5. Once maintenance ends and TTL expires, healthy probe resets streak=0 and deletes .site_maintenance.json!
    probe_b_state["in_maint"] = False
    t4 = t3 + 3600.0
    clock_now[0] = t4
    assert router_restarted.is_site_unavailable("site-b", now=t4) is False
    recovered = router_restarted.probe_site("site-b", now=t4)
    assert recovered.healthy is True
    assert recovered.maintenance_blocked is False
    assert not maint_file_b.exists()

    # Subsequent fresh maintenance starts back at streak=1 (600s), proving streak was reset.
    router_restarted.mark_site_unavailable("site-b", reason="fresh maint window", now=t4 + 10.0)
    persisted_reset = json.loads(maint_file_b.read_text(encoding="utf-8"))
    assert persisted_reset["streak"] == 1
    assert persisted_reset["until_epoch"] == pytest.approx(t4 + 10.0 + 600.0)

    # 6. When ALL sites are unavailable, preferred_healthy_site logs explicit unavailable_sites diagnostic
    #    and resource_snapshot marks all_sites_unavailable=True before falling back to primary site-a.
    clock_now[0] = t4 + 20.0
    router_restarted.mark_site_unavailable("site-a", reason="maint-a", now=clock_now[0])
    router_restarted.mark_site_unavailable("site-c", reason="maint-c", now=clock_now[0])
    with caplog.at_level("WARNING"):
        fallback_ep = multi_restarted.preferred_healthy_site(now=clock_now[0])
    assert fallback_ep.site_id == "site-a"
    assert any("unavailable_sites=" in rec.message for rec in caplog.records)
    res_snap = multi_restarted.resource_snapshot()
    assert res_snap["all_sites_unavailable"] is True
    assert set(res_snap["unavailable_sites"]) == {"site-a", "site-b", "site-c"}
    assert set(res_snap["unavailable_details"]) == {"site-a", "site-b", "site-c"}


def test_single_site_sshfs_eio_isolated_in_router_and_multi_site_executor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single-site EIO mount outage isolates only that site in memory without breaking healthy sites."""
    assert DEFAULT_MOUNT_UNREACHABLE_TTL_S == pytest.approx(300.0)

    exec_a, spool_a, remote_spool_a = _make_mounted_executor(tmp_path, "site-a", gpus_per_node=4)
    exec_b, spool_b, remote_spool_b = _make_mounted_executor(tmp_path, "site-b", gpus_per_node=4)

    site_b_broken = {"enabled": True, "errno": errno.EIO}
    spool_b_prefix = str(spool_b)
    orig_stat = Path.stat

    def _flaky_stat(self: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        if site_b_broken["enabled"] and (
            str(self) == spool_b_prefix or str(self).startswith(spool_b_prefix + os.sep)
        ):
            code = site_b_broken["errno"]
            raise OSError(code, os.strerror(code))
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", _flaky_stat)

    clock_now = [300_000.0]
    t0 = clock_now[0]

    def _make_broker(site_label: str, next_id: list[int]) -> BrokerLeaseBackend:
        def _runner(argv: Sequence[str]) -> CommandOutput:
            cmd = tuple(str(a) for a in argv)
            if "list" in cmd:
                return CommandOutput(0, stdout="[]\n")
            if "submit" in cmd:
                jid = str(next_id[0])
                next_id[0] += 1
                return CommandOutput(0, stdout=json.dumps({"job_id": jid}) + "\n")
            if "cancel" in cmd:
                return CommandOutput(0, stdout="ok\n")
            return CommandOutput(1, stderr=f"unexpected {site_label}: {cmd}")

        return BrokerLeaseBackend(
            cluster=site_label,
            broker_cli="/opt/bin/slurm-broker",
            command_runner=_runner,
            sleep_fn=lambda _s: None,
        )

    broker_a_id = [41001]
    broker_b_id = [42001]
    lease_spec_a = LeaseSpec(
        cluster="slurm_broker",
        role="bench",
        spool=remote_spool_a,
        nodes=1,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="02:00:00",
        container_image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
        helper_extra_args=("--cluster", "site-a"),
    )
    lease_spec_b = LeaseSpec(
        cluster="slurm_broker",
        role="bench",
        spool=remote_spool_b,
        nodes=1,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="02:00:00",
        container_image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
        helper_extra_args=("--cluster", "site-b"),
    )

    def _make_eps() -> list[SiteEndpoint]:
        return [
            # Put site-b FIRST with priority=0 to prove EIO is isolated rather than crashing early.
            SiteEndpoint(
                site_id="site-b",
                spool_executor=exec_b,
                priority=0,
                gpus_per_node=4,
                max_nodes=4,
                lease_spec=lease_spec_b,
                broker_backend=_make_broker("site-b", broker_b_id),
                queue_probe_fn=lambda: SiteQueueSnapshot("site-b", healthy=True, idle_nodes=16),
            ),
            SiteEndpoint(
                site_id="site-a",
                spool_executor=exec_a,
                priority=1,
                gpus_per_node=4,
                max_nodes=4,
                lease_spec=lease_spec_a,
                broker_backend=_make_broker("site-a", broker_a_id),
                queue_probe_fn=lambda: SiteQueueSnapshot("site-a", healthy=True, idle_nodes=4),
            ),
        ]

    # 1. Cold start with site-b ALREADY EIO -> router init isolates site-b in memory (persist=False).
    router_init = AdaptiveSiteRouter(_make_eps(), clock=lambda: clock_now[0])
    multi_init = MultiSiteSpoolExecutor(router_init)
    assert router_init.is_site_unavailable("site-b", now=t0) is True
    assert router_init.is_site_unavailable("site-a", now=t0) is False
    assert router_init._cache["site-b"].maintenance_streak == 0
    assert multi_init.preferred_healthy_site(now=t0).site_id == "site-a"
    sel_init = router_init.select_site(4, 1800, preferred_site="site-b", now=t0)
    assert sel_init.site_id == "site-a"

    # 2. Mid-run mount drop AFTER router init -> verify select_site, preferred_healthy_site,
    #    ensure_capacity_for_all_sites, ensure_capacity_for_pending, reconcile_orphaned_pending,
    #    _scan_sites_for_job_id, and poll_job all isolate site-b while serving site-a normally!
    site_b_broken["enabled"] = False
    router = AdaptiveSiteRouter(_make_eps(), clock=lambda: clock_now[0])
    multi = MultiSiteSpoolExecutor(router)
    assert router.is_site_unavailable("site-b", now=t0) is False

    # Stage a pending job and an orphaned pending job + done marker on healthy site-a.
    (spool_a / "pending" / "bench-active-1.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=1800\necho active\n",
        encoding="utf-8",
    )
    (spool_a / "pending" / "bench-orphan-1.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 wall=1800\necho orphan\n",
        encoding="utf-8",
    )
    (spool_a / "done" / "job-scan-a.rc").write_text("0\n", encoding="utf-8")

    # Drop site-b mount with EIO right before on_lease_tick().
    site_b_broken["enabled"] = True
    site_b_broken["errno"] = errno.EIO

    # ensure_capacity_for_pending() hits EIO on site-b (first endpoint), isolates site-b,
    # and STILL provisions a lease for site-a!
    summary = multi.ensure_capacity_for_pending(now=t0)
    assert summary["action"] == "PROVISIONED"
    assert summary["site_id"] == "site-a"
    assert summary["job_id"] == "41001"
    by_site = {dec["site_id"]: dec for dec in summary["site_decisions"]}
    assert by_site["site-b"]["action"] == "SITE_UNREACHABLE"
    assert "spool mount unreachable" in by_site["site-b"]["reason"]
    assert by_site["site-a"]["action"] == "PROVISIONED"
    assert router.is_site_unavailable("site-b", now=t0) is True
    assert router._cache["site-b"].maintenance_streak == 0

    # Subsequent tick inside the 300s cooldown also handles site-b EIO cleanly without crashing.
    decisions_cooldown = multi.ensure_capacity_for_all_sites(now=t0 + 60.0)
    cd_by_site = {dec["site_id"]: dec for dec in decisions_cooldown}
    assert cd_by_site["site-b"]["action"] == "SITE_UNREACHABLE"
    assert cd_by_site["site-a"]["action"] == "PROVISIONED"

    # Routing + preferred_healthy_site + reconcile_orphaned_pending + _scan_sites_for_job_id
    # all isolate site-b and succeed on site-a.
    sel = router.select_site(4, 1800, now=t0 + 60.0)
    assert sel.site_id == "site-a"
    assert multi.preferred_healthy_site(now=t0 + 60.0).site_id == "site-a"
    cleaned = multi.reconcile_orphaned_pending(["bench-active-1"])
    assert cleaned == ["bench-orphan-1"]
    assert multi._scan_sites_for_job_id("job-scan-a") == "site-a"
    poll_b = multi.poll_job(None, "job-on-b", spool=remote_spool_b)
    assert poll_b.done is False
    assert "mount unreachable" in poll_b.detail

    # Also verify mid-run EIO discovered directly by select_site() on a fresh router.
    site_b_broken["enabled"] = False
    router_route = AdaptiveSiteRouter(_make_eps(), clock=lambda: clock_now[0])
    site_b_broken["enabled"] = True
    site_b_broken["errno"] = errno.ESTALE
    sel_mid = router_route.select_site(4, 1800, now=t0)
    assert sel_mid.site_id == "site-a"
    assert router_route.is_site_unavailable("site-b", now=t0) is True

    # 3. After 300s TTL expires and mount recovers, site-b returns healthy with NO persisted
    #    .site_maintenance.json file (proving persist=False).
    site_b_broken["enabled"] = False
    assert not (spool_b / SITE_MAINTENANCE_FILENAME).exists()
    t_recover = t0 + DEFAULT_MOUNT_UNREACHABLE_TTL_S
    clock_now[0] = t_recover
    assert router.is_site_unavailable("site-b", now=t_recover) is False
    recovered_snap = router.probe_site("site-b", now=t_recover)
    assert recovered_snap.healthy is True
    assert recovered_snap.maintenance_blocked is False


def test_mount_unreachable_and_maintenance_cooldown_deduplicates_repeated_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Unavailable cooldown logs once on entry, stays silent during window, and logs once on re-probe expiry."""
    exec_a, spool_a, remote_spool_a = _make_mounted_executor(tmp_path, "site-a", gpus_per_node=4)
    exec_b, spool_b, remote_spool_b = _make_mounted_executor(tmp_path, "site-b", gpus_per_node=4)

    site_b_broken = {"enabled": False}
    spool_b_prefix = str(spool_b)
    orig_stat = Path.stat

    def _flaky_stat(self: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        if site_b_broken["enabled"] and (
            str(self) == spool_b_prefix or str(self).startswith(spool_b_prefix + os.sep)
        ):
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(self))
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", _flaky_stat)

    clock_now = [400_000.0]
    t0 = clock_now[0]

    def _make_broker(site_label: str) -> BrokerLeaseBackend:
        def _runner(argv: Sequence[str]) -> CommandOutput:
            cmd = tuple(str(a) for a in argv)
            if "list" in cmd:
                return CommandOutput(0, stdout="[]\n")
            if "submit" in cmd:
                return CommandOutput(0, stdout='{"job_id": "51001"}\n')
            if "cancel" in cmd:
                return CommandOutput(0, stdout="ok\n")
            return CommandOutput(1, stderr=f"unexpected {site_label}: {cmd}")

        return BrokerLeaseBackend(
            cluster=site_label,
            broker_cli="/opt/bin/slurm-broker",
            command_runner=_runner,
            sleep_fn=lambda _s: None,
        )

    lease_spec_a = LeaseSpec(
        cluster="slurm_broker",
        role="bench",
        spool=remote_spool_a,
        nodes=1,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="02:00:00",
        container_image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
        helper_extra_args=("--cluster", "site-a"),
    )
    lease_spec_b = LeaseSpec(
        cluster="slurm_broker",
        role="bench",
        spool=remote_spool_b,
        nodes=1,
        gpus_per_node=4,
        partition="gpu-part",
        account="perf-acct",
        wall_time="02:00:00",
        container_image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
        helper_extra_args=("--cluster", "site-b"),
    )

    router = AdaptiveSiteRouter(
        [
            SiteEndpoint(
                site_id="site-b",
                spool_executor=exec_b,
                priority=0,
                gpus_per_node=4,
                max_nodes=4,
                lease_spec=lease_spec_b,
                broker_backend=_make_broker("site-b"),
                queue_probe_fn=lambda: SiteQueueSnapshot("site-b", healthy=True, idle_nodes=8),
            ),
            SiteEndpoint(
                site_id="site-a",
                spool_executor=exec_a,
                priority=1,
                gpus_per_node=4,
                max_nodes=4,
                lease_spec=lease_spec_a,
                broker_backend=_make_broker("site-a"),
                queue_probe_fn=lambda: SiteQueueSnapshot("site-a", healthy=True, idle_nodes=4),
            ),
        ],
        clock=lambda: clock_now[0],
    )
    multi = MultiSiteSpoolExecutor(router)

    # Break site-b mount with EIO right before tick 0.
    site_b_broken["enabled"] = True

    ms_logger = "agent_flow.workflows.perf_optimize_v2.execution.multi_site"
    with caplog.at_level("WARNING"):
        caplog.clear()
        multi.ensure_capacity_for_pending(now=t0)
        entry_warnings = [
            r.message for r in caplog.records if r.name == ms_logger and "site-b" in r.message
        ]
        assert len(entry_warnings) == 1
        assert "marked site site-b unavailable" in entry_warnings[0]
        assert "spool mount unreachable" in entry_warnings[0]
        initial_until = router._cache["site-b"].unavailable_until
        assert initial_until == pytest.approx(t0 + DEFAULT_MOUNT_UNREACHABLE_TTL_S)

        # Simulate 15s ticks across the entire 300s cooldown window:
        # ensure_capacity, reconcile_orphaned_pending, reclaim_idle_leases, preferred_healthy_site,
        # poll_job, and direct _mark_mount_unreachable with a different path MUST emit 0 logs
        # across ALL loggers and MUST NOT push out unavailable_until!
        caplog.clear()
        for step in range(1, 20):
            ts = t0 + step * 15.0
            clock_now[0] = ts
            decisions = multi.ensure_capacity_for_all_sites(now=ts)
            dec_b = next(d for d in decisions if d["site_id"] == "site-b")
            assert dec_b["action"] == "SITE_UNREACHABLE"
            assert multi.preferred_healthy_site(now=ts).site_id == "site-a"
            assert multi.reconcile_orphaned_pending([]) == []
            assert multi.reclaim_idle_leases(now=ts) == []
            poll_b = multi.poll_job(None, "job-on-b", spool=remote_spool_b)
            assert poll_b.done is False
            assert "mount unreachable" in poll_b.detail
            router._mark_mount_unreachable(
                "site-b",
                OSError(errno.EIO, os.strerror(errno.EIO), f"{spool_b}/pending/different.sh"),
                now=ts,
            )
        cooldown_warnings = [r.message for r in caplog.records if "site-b" in r.message]
        assert cooldown_warnings == []
        assert router._cache["site-b"].unavailable_until == pytest.approx(initial_until)

        # After 300s cooldown expires, re-probe still hits EIO -> logs exactly 1 concise warning
        # from multi_site and starts the next 300s cooldown window!
        caplog.clear()
        t_expire = t0 + DEFAULT_MOUNT_UNREACHABLE_TTL_S
        clock_now[0] = t_expire
        multi.ensure_capacity_for_pending(now=t_expire)
        reprobe_warnings = [
            r.message for r in caplog.records if r.name == ms_logger and "site-b" in r.message
        ]
        assert len(reprobe_warnings) == 1
        assert "marked site site-b unavailable" in reprobe_warnings[0]
        assert router._cache["site-b"].unavailable_until == pytest.approx(
            t_expire + DEFAULT_MOUNT_UNREACHABLE_TTL_S
        )

        # Also verify maintenance cooldown deduplication (same reason inside window stays silent,
        # does not bump streak; after expiry logs once and bumps streak).
        caplog.clear()
        router.mark_site_unavailable(
            "site-a",
            reason="ReqNodeNotAvail, Reserved for maintenance",
            now=t_expire,
        )
        assert (
            len([r for r in caplog.records if r.name == ms_logger and "site-a" in r.message]) == 1
        )
        assert router._cache["site-a"].maintenance_streak == 1
        maint_until = router._cache["site-a"].unavailable_until
        assert maint_until == pytest.approx(t_expire + DEFAULT_MAINTENANCE_UNAVAILABLE_TTL_S)

        caplog.clear()
        router.mark_site_unavailable(
            "site-a",
            reason="ReqNodeNotAvail, Reserved for maintenance",
            now=t_expire + 30.0,
        )
        assert [r for r in caplog.records if r.name == ms_logger and "site-a" in r.message] == []
        assert router._cache["site-a"].maintenance_streak == 1
        assert router._cache["site-a"].unavailable_until == pytest.approx(maint_until)

        caplog.clear()
        router.mark_site_unavailable(
            "site-a",
            reason="ReqNodeNotAvail, Reserved for maintenance",
            now=t_expire + DEFAULT_MAINTENANCE_UNAVAILABLE_TTL_S,
        )
        assert (
            len([r for r in caplog.records if r.name == ms_logger and "site-a" in r.message]) == 1
        )
        assert router._cache["site-a"].maintenance_streak == 2


def test_multi_site_auto_refreshes_compute_runtime_after_outage_and_caches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recovering from mount EIO or maintenance auto-refreshes _compute/ once and caches O(1)."""
    from agent_flow.workflows.perf_optimize_v2.execution import multi_site as multi_site_mod
    from agent_flow.workflows.perf_optimize_v2.execution.spool_adapter import (
        stage_compute_runtime as real_stage_compute_runtime,
    )

    exec_a, spool_a, remote_spool_a = _make_mounted_executor(tmp_path, "site-a", gpus_per_node=4)
    exec_b, spool_b, remote_spool_b = _make_mounted_executor(tmp_path, "site-b", gpus_per_node=4)

    # Pre-seed stale _compute/scheduler.py on both sites (simulating 14h-old runtime from before upgrade).
    for spool_dir in (spool_a, spool_b):
        compute_dir = spool_dir / "_compute"
        compute_dir.mkdir(parents=True, exist_ok=True)
        (compute_dir / "scheduler.py").write_text("# stale scheduler v0\n", encoding="utf-8")

    stage_calls: list[Path] = []
    stage_fault: dict[str, Exception | None] = {"exc": None, "target": None}

    def _spy_stage_compute_runtime(spool_local_dir: str | Path) -> Path:
        target = Path(spool_local_dir)
        stage_calls.append(target)
        if stage_fault["exc"] is not None and (
            stage_fault["target"] is None or target == stage_fault["target"]
        ):
            raise stage_fault["exc"]
        return real_stage_compute_runtime(target)

    monkeypatch.setattr(multi_site_mod, "stage_compute_runtime", _spy_stage_compute_runtime)

    site_b_broken = {"enabled": True}
    spool_b_prefix = str(spool_b)
    orig_stat = Path.stat

    def _flaky_stat(self: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        if site_b_broken["enabled"] and (
            str(self) == spool_b_prefix or str(self).startswith(spool_b_prefix + os.sep)
        ):
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(self))
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", _flaky_stat)

    clock_now = [500_000.0]
    t0 = clock_now[0]

    def _make_broker(site_label: str) -> BrokerLeaseBackend:
        def _runner(argv: Sequence[str]) -> CommandOutput:
            cmd = tuple(str(a) for a in argv)
            if "list" in cmd:
                return CommandOutput(0, stdout="[]\n")
            if "submit" in cmd:
                return CommandOutput(0, stdout='{"job_id": "61001"}\n')
            return CommandOutput(0, stdout="ok\n")

        return BrokerLeaseBackend(
            cluster=site_label,
            broker_cli="/opt/bin/slurm-broker",
            command_runner=_runner,
            sleep_fn=lambda _s: None,
        )

    ep_a = SiteEndpoint(
        site_id="site-a",
        spool_executor=exec_a,
        priority=0,
        gpus_per_node=4,
        max_nodes=4,
        lease_spec=LeaseSpec(
            cluster="slurm_broker",
            role="bench",
            spool=remote_spool_a,
            nodes=1,
            gpus_per_node=4,
            partition="gpu-part",
            account="perf-acct",
            wall_time="02:00:00",
            container_image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
            helper_extra_args=("--cluster", "site-a"),
        ),
        broker_backend=_make_broker("site-a"),
        queue_probe_fn=lambda: SiteQueueSnapshot("site-a", healthy=True, idle_nodes=4),
    )
    ep_b = SiteEndpoint(
        site_id="site-b",
        spool_executor=exec_b,
        priority=1,
        gpus_per_node=4,
        max_nodes=4,
        lease_spec=LeaseSpec(
            cluster="slurm_broker",
            role="bench",
            spool=remote_spool_b,
            nodes=1,
            gpus_per_node=4,
            partition="gpu-part",
            account="perf-acct",
            wall_time="02:00:00",
            container_image="docker://nvcr.io/nvidia/pytorch:26.07-py3",
            helper_extra_args=("--cluster", "site-b"),
        ),
        broker_backend=_make_broker("site-b"),
        queue_probe_fn=lambda: SiteQueueSnapshot("site-b", healthy=True, idle_nodes=8),
    )
    assert ep_a.spool_local_dir == spool_a
    assert ep_b.spool_local_dir == spool_b

    # 1. Start with site-b experiencing EIO mount outage: site-a stages once; site-b is isolated safely.
    router = AdaptiveSiteRouter([ep_a, ep_b], clock=lambda: clock_now[0])
    multi = MultiSiteSpoolExecutor(router)
    assert router.is_site_unavailable("site-b", now=t0) is True
    assert multi._compute_staged_sites == set()

    decisions_t0 = multi.ensure_capacity_for_all_sites(now=t0)
    by_site_t0 = {dec["site_id"]: dec for dec in decisions_t0}
    assert by_site_t0["site-b"]["action"] == "SITE_UNREACHABLE"
    assert stage_calls == [spool_a]
    assert multi._compute_staged_sites == {"site-a"}
    assert "# stale scheduler v0" not in (spool_a / "_compute" / "scheduler.py").read_text(
        encoding="utf-8"
    )

    # Repeated ticks and routing on healthy site-a hit O(1) cache with zero extra stage_compute_runtime calls.
    clock_now[0] = t0 + 30.0
    multi.ensure_capacity_for_all_sites(now=clock_now[0])
    sel_a = multi.select_site(4, 1800, now=clock_now[0])
    assert sel_a.site_id == "site-a"
    assert stage_calls == [spool_a]

    # 2. site-b mount recovers after cooldown: first ensure_capacity_for_all_sites auto-refreshes _compute/!
    site_b_broken["enabled"] = False
    assert (spool_b / "_compute" / "scheduler.py").read_text(encoding="utf-8") == (
        "# stale scheduler v0\n"
    )
    t1 = t0 + DEFAULT_MOUNT_UNREACHABLE_TTL_S + 1.0
    clock_now[0] = t1
    assert router.is_site_unavailable("site-b", now=t1) is False

    multi.ensure_capacity_for_all_sites(now=t1)
    assert stage_calls == [spool_a, spool_b]
    assert multi._compute_staged_sites == {"site-a", "site-b"}
    refreshed_sched = (spool_b / "_compute" / "scheduler.py").read_text(encoding="utf-8")
    assert "# stale scheduler v0" not in refreshed_sched
    assert "_base_scheduler" in refreshed_sched
    for fname in ("scheduler.py", "spoolctl.py", "py_rsh.py", "harness_driver.py"):
        assert (spool_b / "_compute" / fname).is_file()

    # Subsequent ticks and select_site on site-b hit O(1) cache (no redundant disk staging).
    clock_now[0] = t1 + 15.0
    multi.ensure_capacity_for_all_sites(now=clock_now[0])
    assert multi.select_site(4, 1800, preferred_site="site-b", now=clock_now[0]).site_id == "site-b"
    assert stage_calls == [spool_a, spool_b]

    # 3. site-b enters maintenance circuit breaker -> evicted from _compute_staged_sites immediately;
    #    once maintenance clears, first select_site() / submit_* routing auto-refreshes stale _compute/!
    t2 = t1 + 60.0
    clock_now[0] = t2
    router.mark_site_unavailable("site-b", reason="scheduled maintenance", ttl_s=600.0, now=t2)
    assert "site-b" not in multi._compute_staged_sites
    assert "site-a" in multi._compute_staged_sites

    # Simulate stale scheduler left on site-b during maintenance window.
    (spool_b / "_compute" / "scheduler.py").write_text(
        "# stale scheduler during maintenance\n",
        encoding="utf-8",
    )
    assert multi._ensure_site_compute_runtime_fresh(ep_b, now=t2 + 60.0) is False
    assert stage_calls == [spool_a, spool_b]

    t3 = t2 + 601.0
    clock_now[0] = t3
    assert router.is_site_unavailable("site-b", now=t3) is False
    runner_dir = _make_runner_dir(tmp_path)
    meta = multi.submit_bench_candidate(
        {"id": "cand-after-maint"},
        commit_sha="deadbeef",
        runner_dir=runner_dir,
        out_dir=tmp_path / "out-after-maint",
        preferred_site="site-b",
    )
    assert meta["site_id"] == "site-b"
    assert stage_calls == [spool_a, spool_b, spool_b]
    assert multi._compute_staged_sites == {"site-a", "site-b"}
    assert "# stale scheduler during maintenance" not in (
        spool_b / "_compute" / "scheduler.py"
    ).read_text(encoding="utf-8")

    # Second submit to site-b hits O(1) cache without re-staging.
    meta2 = multi.submit_bench_candidate(
        {"id": "cand-after-maint-2"},
        commit_sha="deadbeef",
        runner_dir=runner_dir,
        out_dir=tmp_path / "out-after-maint-2",
        preferred_site="site-b",
    )
    assert meta2["site_id"] == "site-b"
    assert stage_calls == [spool_a, spool_b, spool_b]

    # 4. Non-mount OSError inside stage_compute_runtime is caught safely without crashing main loop
    #    and leaves site unstaged so a subsequent healthy pass retries cleanly.
    t4 = t3 + 120.0
    clock_now[0] = t4
    multi._invalidate_site_compute_runtime("site-a")
    stage_fault["exc"] = PermissionError(errno.EACCES, "read-only filesystem")
    stage_fault["target"] = spool_a
    assert multi._ensure_site_compute_runtime_fresh(ep_a, now=t4) is False
    assert "site-a" not in multi._compute_staged_sites
    assert router.is_site_unavailable("site-a", now=t4) is False

    stage_fault["exc"] = None
    assert multi._ensure_site_compute_runtime_fresh(ep_a, now=t4 + 5.0) is True
    assert "site-a" in multi._compute_staged_sites
    assert stage_calls == [spool_a, spool_b, spool_b, spool_a, spool_a]


def test_multi_site_pending_queue_failover_end_to_end_and_cooldown_recovery(
    tmp_path: Path,
) -> None:
    """Verify dual-site QUEUE_FAILOVER cancel, rc=75 failover, 1800s in-memory cooldown, and recovery."""
    from agent_flow.workflows.perf_optimize_v2.execution.spool_adapter import poll_spool_job

    assert DEFAULT_PENDING_QUEUE_FAILOVER_COOLDOWN_S == pytest.approx(1800.0)

    exec_a, spool_a, remote_spool_a = _make_mounted_executor(tmp_path, "site-a", gpus_per_node=4)
    exec_b, spool_b, remote_spool_b = _make_mounted_executor(tmp_path, "site-b", gpus_per_node=4)
    runner_dir = _make_runner_dir(tmp_path)
    base_cfg = tmp_path / "base_cfg.yaml"
    base_cfg.write_text("tensor_parallel_size: 4\n", encoding="utf-8")

    spec_a = LeaseSpec(
        cluster="slurm_broker",
        spool=remote_spool_a,
        nodes=1,
        gpus_per_node=4,
        helper_extra_args=("--cluster", "cluster-a"),
    )
    spec_b = LeaseSpec(
        cluster="slurm_broker",
        spool=remote_spool_b,
        nodes=1,
        gpus_per_node=4,
        helper_extra_args=("--cluster", "cluster-b"),
    )

    t0 = 150_000.0
    (spool_a / SUBMITTED_LEASES_FILENAME).write_text(
        json.dumps(
            {
                "8101": {"nodes": 1, "wall_s": 14400, "submitted_at": t0},
                "8102": {"nodes": 2, "wall_s": 14400, "submitted_at": t0},
            }
        ),
        encoding="utf-8",
    )
    (spool_a / "pending" / "bench-starved-1.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-qf-1 wall=1800\necho s1\n",
        encoding="utf-8",
    )
    (spool_a / "pending" / "bench-starved-2.sh").write_text(
        "#!/bin/bash\n#spool: gpus=8 nodes=2 token=tok-qf-2 wall=1800\necho s2\n",
        encoding="utf-8",
    )

    state_a: dict[str, Any] = {
        "jobs": [
            {
                "job_id": "8101",
                "job_name": "perfopt-bench-lease-1n-s1",
                "state": "PENDING",
                "nodes": 1,
                "time_limit": "04:00:00",
                "reason": "(Priority)",
            },
            {
                "job_id": "8102",
                "job_name": "perfopt-bench-lease-2n-s2",
                "state": "PENDING",
                "nodes": 2,
                "time_limit": "04:00:00",
                "reason": "(Priority)",
            },
        ],
        "lists": 0,
        "cancels": [],
        "submits": [],
        "next_id": 8190,
    }
    state_b: dict[str, Any] = {
        "jobs": [],
        "lists": 0,
        "cancels": [],
        "submits": [],
        "next_id": 5201,
    }

    def _runner_a(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if "list" in cmd:
            state_a["lists"] += 1
            return CommandOutput(0, stdout=json.dumps(state_a["jobs"]))
        if "cancel" in cmd:
            jid = cmd[-1]
            state_a["cancels"].append(jid)
            state_a["jobs"] = [j for j in state_a["jobs"] if j["job_id"] != jid]
            return CommandOutput(0, stdout="ok\n")
        if "submit" in cmd:
            state_a["submits"].append(cmd)
            jid = str(state_a["next_id"])
            state_a["next_id"] += 1
            return CommandOutput(0, stdout=json.dumps({"job_id": jid}))
        return CommandOutput(1, stderr=f"unexpected a: {cmd}")

    def _runner_b(argv: Sequence[str]) -> CommandOutput:
        cmd = tuple(str(a) for a in argv)
        if "list" in cmd:
            state_b["lists"] += 1
            return CommandOutput(0, stdout=json.dumps(state_b["jobs"]))
        if "cancel" in cmd:
            jid = cmd[-1]
            state_b["cancels"].append(jid)
            state_b["jobs"] = [j for j in state_b["jobs"] if j["job_id"] != jid]
            return CommandOutput(0, stdout="ok\n")
        if "submit" in cmd:
            state_b["submits"].append(cmd)
            jid = str(state_b["next_id"])
            state_b["next_id"] += 1
            return CommandOutput(0, stdout=json.dumps({"job_id": jid}))
        return CommandOutput(1, stderr=f"unexpected b: {cmd}")

    be_a = BrokerLeaseBackend(
        spec=spec_a, broker_cli="/opt/bin/slurm-broker", command_runner=_runner_a
    )
    be_b = BrokerLeaseBackend(
        spec=spec_b, broker_cli="/opt/bin/slurm-broker", command_runner=_runner_b
    )

    probe_a_calls = 0

    def _probe_a() -> SiteQueueSnapshot:
        nonlocal probe_a_calls
        probe_a_calls += 1
        return SiteQueueSnapshot("site-a", healthy=True, idle_nodes=32, schedulable_pending_jobs=0)

    clock_now = [t0 + 1200.0]
    router = AdaptiveSiteRouter(
        [
            SiteEndpoint(
                "site-a",
                exec_a,
                lease_spec=spec_a,
                broker_backend=be_a,
                gpus_per_node=4,
                max_nodes=8,
                priority=0,
                queue_probe_fn=_probe_a,
            ),
            SiteEndpoint(
                "site-b",
                exec_b,
                lease_spec=spec_b,
                broker_backend=be_b,
                gpus_per_node=4,
                max_nodes=8,
                priority=1,
                queue_probe_fn=lambda: SiteQueueSnapshot(
                    "site-b", healthy=True, idle_nodes=4, schedulable_pending_jobs=0
                ),
            ),
        ],
        clock=lambda: clock_now[0],
    )
    multi = MultiSiteSpoolExecutor(router)

    # 1. Below threshold (1200s < 2700s): stays ALREADY_PENDING without cancelling.
    s_early = multi.ensure_capacity_for_pending(now=clock_now[0])
    assert s_early["action"] == "ALREADY_PENDING"
    assert s_early["site_id"] == "site-a"
    assert state_a["cancels"] == []
    assert router.is_site_unavailable("site-a", now=clock_now[0]) is False
    assert (spool_a / "pending" / "bench-starved-1.sh").is_file()
    assert (spool_a / "pending" / "bench-starved-2.sh").is_file()

    # 2. At threshold (2700s): site-a triggers QUEUE_FAILOVER!
    t_failover = t0 + 2700.0
    clock_now[0] = t_failover
    s_failover = multi.ensure_capacity_for_pending(now=t_failover)
    assert s_failover["action"] == "QUEUE_FAILOVER"
    assert s_failover["site_id"] == "site-a"
    assert s_failover["job_id"] == "8101,8102"
    assert state_a["cancels"] == ["8101", "8102"]
    assert state_a["submits"] == []
    lists_after_failover = state_a["lists"]

    # Stranded pending jobs failed over with rc=75 and reason="pending_queue_failover".
    for jid, tok in (("bench-starved-1", "tok-qf-1"), ("bench-starved-2", "tok-qf-2")):
        assert not (spool_a / "pending" / f"{jid}.sh").exists()
        assert (spool_a / "done" / f"{jid}.rc").read_text(encoding="utf-8").strip() == "75"
        rec = json.loads((spool_a / "done" / f"{jid}.json").read_text(encoding="utf-8"))
        assert rec["rc"] == 75
        assert rec["reason"] == "pending_queue_failover"
        assert rec["token"] == tok
        polled = poll_spool_job(spool_a, jid, token=tok)
        assert polled.done is True
        assert polled.rc == 75
        assert polled.reason == "pending_queue_failover"

    # site-a entered 1800s in-memory congestion cooldown with NO .site_maintenance.json on disk!
    assert router.is_site_unavailable("site-a", now=t_failover) is True
    assert router.is_site_unavailable("site-a", now=t_failover + 1799.0) is True
    assert not (spool_a / SITE_MAINTENANCE_FILENAME).exists()
    assert multi.free_gpus() == 4

    # Subsequent new submissions route 100% to healthy site-b (zero probes to site-a).
    for idx in range(3):
        meta = multi.submit_bench_candidate(
            {"id": f"rerouted-{idx}", "gpus": 4},
            commit_sha="abc1234",
            runner_dir=runner_dir,
            out_dir=tmp_path / f"out-rerouted-{idx}",
            base_config_path=base_cfg,
            wall_s=1800,
        )
        assert meta["site_id"] == "site-b"
    assert probe_a_calls == 0

    # 3. During cooldown (t_failover + 60s): 0 broker calls to site-a; stray job gets pending_queue_failover.
    (spool_a / "pending" / "bench-stray.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-stray wall=1800\necho stray\n",
        encoding="utf-8",
    )
    clock_now[0] = t_failover + 60.0
    decs_cool = multi.ensure_capacity_for_all_sites(now=clock_now[0])
    dec_a_cool = next(d for d in decs_cool if d["site_id"] == "site-a")
    assert dec_a_cool["action"] == "QUEUE_FAILOVER"
    assert "queue failover cooldown active" in dec_a_cool["reason"]
    assert state_a["lists"] == lists_after_failover
    assert not (spool_a / "pending" / "bench-stray.sh").exists()
    stray_rec = json.loads((spool_a / "done" / "bench-stray.json").read_text(encoding="utf-8"))
    assert stray_rec["rc"] == 75
    assert stray_rec["reason"] == "pending_queue_failover"

    # 4. After 1800s cooldown expires: site-a automatically recovers for on-demand probing/provisioning!
    t_recover = t_failover + 1800.0
    clock_now[0] = t_recover
    assert router.is_site_unavailable("site-a", now=t_recover) is False
    assert multi.free_gpus() == 8
    (spool_a / "pending" / "bench-after-cooldown.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-rec wall=1800\necho recovered\n",
        encoding="utf-8",
    )
    decs_rec = multi.ensure_capacity_for_all_sites(now=t_recover)
    dec_a_rec = next(d for d in decs_rec if d["site_id"] == "site-a")
    assert dec_a_rec["action"] == "PROVISIONED"
    assert dec_a_rec["job_id"] == "8190"
    assert len(state_a["submits"]) == 1


def test_multi_site_pending_queue_failover_safety_controls_and_no_cascade(
    tmp_path: Path,
) -> None:
    """Verify queue failover safety controls: no peer, running lease present, anti-cascade, and supervisor."""
    t0 = 250_000.0

    def _build_pair(
        subdir: str,
        *,
        jobs_a: list[dict[str, Any]],
        jobs_b: list[dict[str, Any]],
        sub_a: dict[str, dict[str, Any]],
        sub_b: dict[str, dict[str, Any]],
        use_supervisor: bool = False,
    ) -> tuple[
        AdaptiveSiteRouter,
        MultiSiteSpoolExecutor,
        Path,
        Path,
        dict[str, Any],
        dict[str, Any],
    ]:
        root = tmp_path / subdir
        exec_a, spool_a, remote_a = _make_mounted_executor(root, "site-a", gpus_per_node=4)
        exec_b, spool_b, remote_b = _make_mounted_executor(root, "site-b", gpus_per_node=4)
        spec_a = LeaseSpec(
            cluster="slurm_broker",
            spool=remote_a,
            nodes=1,
            gpus_per_node=4,
            helper_extra_args=("--cluster", "cluster-a"),
        )
        spec_b = LeaseSpec(
            cluster="slurm_broker",
            spool=remote_b,
            nodes=1,
            gpus_per_node=4,
            helper_extra_args=("--cluster", "cluster-b"),
        )
        if sub_a:
            (spool_a / SUBMITTED_LEASES_FILENAME).write_text(json.dumps(sub_a), encoding="utf-8")
        if sub_b:
            (spool_b / SUBMITTED_LEASES_FILENAME).write_text(json.dumps(sub_b), encoding="utf-8")

        st_a: dict[str, Any] = {"jobs": list(jobs_a), "cancels": [], "submits": []}
        st_b: dict[str, Any] = {"jobs": list(jobs_b), "cancels": [], "submits": []}

        def _make_runner(st: dict[str, Any]) -> Any:
            def _run(argv: Sequence[str]) -> CommandOutput:
                cmd = tuple(str(a) for a in argv)
                if "list" in cmd:
                    return CommandOutput(0, stdout=json.dumps(st["jobs"]))
                if "cancel" in cmd:
                    jid = cmd[-1]
                    st["cancels"].append(jid)
                    st["jobs"] = [j for j in st["jobs"] if j["job_id"] != jid]
                    return CommandOutput(0, stdout="ok\n")
                if "submit" in cmd:
                    st["submits"].append(cmd)
                    return CommandOutput(0, stdout=json.dumps({"job_id": "9991"}))
                return CommandOutput(1, stderr=f"unexpected: {cmd}")

            return _run

        be_a = BrokerLeaseBackend(
            spec=spec_a, broker_cli="/opt/bin/slurm-broker", command_runner=_make_runner(st_a)
        )
        be_b = BrokerLeaseBackend(
            spec=spec_b, broker_cli="/opt/bin/slurm-broker", command_runner=_make_runner(st_b)
        )
        sup_a = (
            LeaseSupervisor(
                spec_a,
                f"{remote_a}/session_entry.sh",
                local_spool=spool_a,
                backend=be_a,
            )
            if use_supervisor
            else None
        )
        sup_b = (
            LeaseSupervisor(
                spec_b,
                f"{remote_b}/session_entry.sh",
                local_spool=spool_b,
                backend=be_b,
            )
            if use_supervisor
            else None
        )
        router = AdaptiveSiteRouter(
            [
                SiteEndpoint(
                    "site-a",
                    exec_a,
                    lease_spec=spec_a,
                    broker_backend=be_a,
                    gpus_per_node=4,
                    max_nodes=8,
                    priority=0,
                    queue_probe_fn=lambda: SiteQueueSnapshot("site-a", healthy=True, idle_nodes=2),
                    lease_supervisor=sup_a,
                ),
                SiteEndpoint(
                    "site-b",
                    exec_b,
                    lease_spec=spec_b,
                    broker_backend=be_b,
                    gpus_per_node=4,
                    max_nodes=8,
                    priority=1,
                    queue_probe_fn=lambda: SiteQueueSnapshot("site-b", healthy=True, idle_nodes=2),
                    lease_supervisor=sup_b,
                ),
            ]
        )
        return router, MultiSiteSpoolExecutor(router), spool_a, spool_b, st_a, st_b

    # Safety Control A: site-b in maintenance circuit-breaker -> site-a NEVER cancels even at 4000s!
    router_a, multi_a, spool_a1, _spool_b1, st_a1, _st_b1 = _build_pair(
        "ctrl-a",
        jobs_a=[
            {
                "job_id": "7101",
                "job_name": "perfopt-bench-lease-1n-ca1",
                "state": "PENDING",
                "nodes": 1,
                "time_limit": "04:00:00",
                "reason": "(Priority)",
            }
        ],
        jobs_b=[],
        sub_a={"7101": {"nodes": 1, "wall_s": 14400, "submitted_at": t0}},
        sub_b={},
    )
    (spool_a1 / "pending" / "bench-ca.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-ca wall=1800\necho ca\n",
        encoding="utf-8",
    )
    router_a.mark_site_unavailable(
        "site-b",
        reason="site-b in scheduled maintenance",
        ttl_s=7200.0,
        now=t0,
        persist=False,
    )
    decs_a = multi_a.ensure_capacity_for_all_sites(now=t0 + 4000.0)
    dec_a1 = next(d for d in decs_a if d["site_id"] == "site-a")
    assert dec_a1["action"] == "ALREADY_PENDING"
    assert st_a1["cancels"] == []
    assert (spool_a1 / "pending" / "bench-ca.sh").is_file()
    assert router_a.is_site_unavailable("site-a", now=t0 + 4000.0) is False

    # Safety Control B: site-a has 1 RUNNING lease + 1 PENDING lease (4000s) -> NEVER cancels either!
    router_b, multi_b, spool_a2, _spool_b2, st_a2, _st_b2 = _build_pair(
        "ctrl-b",
        jobs_a=[
            {
                "job_id": "7200",
                "job_name": "perfopt-bench-lease-1n-run",
                "state": "RUNNING",
                "nodes": 1,
                "time_limit": "04:00:00",
            },
            {
                "job_id": "7201",
                "job_name": "perfopt-bench-lease-1n-pd",
                "state": "PENDING",
                "nodes": 1,
                "time_limit": "04:00:00",
                "reason": "(Priority)",
            },
        ],
        jobs_b=[],
        sub_a={"7201": {"nodes": 1, "wall_s": 14400, "submitted_at": t0}},
        sub_b={},
    )
    _write_watcher(
        spool_a2,
        "w-7200",
        alive_epoch=t0 + 3995.0,
        free=(),
        devices=("0", "1", "2", "3"),
        remaining_s=1200.0,
        slurm_job="7200",
    )
    (spool_a2 / "pending" / "bench-cb.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-cb wall=1800\necho cb\n",
        encoding="utf-8",
    )
    decs_b = multi_b.ensure_capacity_for_all_sites(now=t0 + 4000.0)
    dec_a2 = next(d for d in decs_b if d["site_id"] == "site-a")
    assert dec_a2["action"] == "ALREADY_PENDING"
    assert st_a2["cancels"] == []
    assert (spool_a2 / "pending" / "bench-cb.sh").is_file()
    assert router_b.is_site_unavailable("site-a", now=t0 + 4000.0) is False

    # Safety Control C + LeaseSupervisor path: both site-a and site-b starved simultaneously ->
    # site-a fails over and enters 1800s cooldown; site-b immediately sees has_healthy_peer=False
    # and keeps its queue (zero cascade!).
    router_c, multi_c, spool_a3, spool_b3, st_a3, st_b3 = _build_pair(
        "ctrl-c-sup",
        jobs_a=[
            {
                "job_id": "7301",
                "job_name": "perfopt-bench-lease-1n-sa",
                "state": "PENDING",
                "nodes": 1,
                "time_limit": "04:00:00",
                "reason": "(Priority)",
            }
        ],
        jobs_b=[
            {
                "job_id": "7302",
                "job_name": "perfopt-bench-lease-1n-sb",
                "state": "PENDING",
                "nodes": 1,
                "time_limit": "04:00:00",
                "reason": "(Priority)",
            }
        ],
        sub_a={"7301": {"nodes": 1, "wall_s": 14400, "submitted_at": t0}},
        sub_b={"7302": {"nodes": 1, "wall_s": 14400, "submitted_at": t0}},
        use_supervisor=True,
    )
    (spool_a3 / "pending" / "job-a3.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-a3 wall=1800\necho a3\n",
        encoding="utf-8",
    )
    (spool_b3 / "pending" / "job-b3.sh").write_text(
        "#!/bin/bash\n#spool: gpus=4 token=tok-b3 wall=1800\necho b3\n",
        encoding="utf-8",
    )
    decs_c = multi_c.ensure_capacity_for_all_sites(now=t0 + 4000.0)
    dec_a3 = next(d for d in decs_c if d["site_id"] == "site-a")
    dec_b3 = next(d for d in decs_c if d["site_id"] == "site-b")
    assert dec_a3["action"] == "QUEUE_FAILOVER"
    assert st_a3["cancels"] == ["7301"]
    assert not (spool_a3 / "pending" / "job-a3.sh").exists()
    assert router_c.is_site_unavailable("site-a", now=t0 + 4000.0) is True
    assert not (spool_a3 / SITE_MAINTENANCE_FILENAME).exists()

    # site-b MUST stay ALREADY_PENDING because site-a just entered cooldown!
    assert dec_b3["action"] == "ALREADY_PENDING"
    assert st_b3["cancels"] == []
    assert (spool_b3 / "pending" / "job-b3.sh").is_file()
    assert router_c.is_site_unavailable("site-b", now=t0 + 4000.0) is False
