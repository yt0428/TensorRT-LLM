# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU unit tests for ``execution/ops_memory.py`` persistent ops blackboard and recipes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from agent_flow.workflows.perf_optimize_v2.execution import (
    BUILTIN_DISTILLED_RECIPES,
    BUILTIN_DISTILLED_RECIPES_BY_ID,
    OpsMemoryStore,
)


def test_builtin_distilled_recipes_registered_with_unique_sha1s() -> None:
    """All four battle-tested Python execution paths are registered as built-in recipes."""
    expected_ids = (
        "distilled_single_node_spool",
        "distilled_nvl72_gang_py_rsh",
        "distilled_multistep_broker",
        "distilled_multistep_slurm",
    )
    assert tuple(r.recipe_id for r in BUILTIN_DISTILLED_RECIPES) == expected_ids
    assert set(BUILTIN_DISTILLED_RECIPES_BY_ID) == set(expected_ids)

    sha1s = [r.recipe_sha1 for r in BUILTIN_DISTILLED_RECIPES]
    assert len(set(sha1s)) == 4
    for recipe in BUILTIN_DISTILLED_RECIPES:
        assert len(recipe.recipe_sha1) == 40
        assert recipe.builtin is True
        assert recipe.mode
        assert recipe.description
        assert recipe.supported_topologies
        assert recipe.guarantees

    single = BUILTIN_DISTILLED_RECIPES_BY_ID["distilled_single_node_spool"]
    assert "AIPERF_HTTP_KEEPALIVE_TIMEOUT=4" in single.description
    assert "num_concurrent=32" in single.description

    gang = BUILTIN_DISTILLED_RECIPES_BY_ID["distilled_nvl72_gang_py_rsh"]
    assert "--segment=N" in gang.description
    assert "py_rsh" in gang.description
    assert "OMPI_MCA_btl_tcp_if_include" in gang.description
    assert "/tmp" in gang.description

    broker = BUILTIN_DISTILLED_RECIPES_BY_ID["distilled_multistep_broker"]
    assert "submit-steps" in broker.description
    assert "7200s" in broker.description
    assert "5s" in broker.description

    slurm = BUILTIN_DISTILLED_RECIPES_BY_ID["distilled_multistep_slurm"]
    assert "--kill-on-bad-exit=1" in slurm.description
    assert "set -m" in slurm.description


def test_record_recipe_deduplicates_by_sha1_and_persists(tmp_path: Path) -> None:
    """record_recipe persists verified custom versions and deduplicates by recipe_sha1."""
    store = OpsMemoryStore(tmp_path / "ops_memory")
    assert len(store.list_recipes()) == 4

    r1 = store.record_recipe(
        "tuned_gang_v2",
        mode="gang_py_rsh",
        description="Tuned 4N Gang with explicit fabric interface hint",
        supported_topologies=("4N_disagg",),
        guarantees=("exact_size_gang_4n", "pinned_tcp_if"),
        parameters={"min_nodes": 4, "max_nodes": 4, "if_hint": "eth0"},
        verified_site="site-a",
        now=1000.0,
    )
    assert r1.builtin is False
    assert r1.verified_sites == ("site-a",)

    # Recording an identical recipe from another site deduplicates on recipe_sha1.
    r1_dup = store.record_recipe(
        "tuned_gang_v2",
        mode="gang_py_rsh",
        description="Tuned 4N Gang with explicit fabric interface hint",
        supported_topologies=("4N_disagg",),
        guarantees=("exact_size_gang_4n", "pinned_tcp_if"),
        parameters={"max_nodes": 4, "if_hint": "eth0", "min_nodes": 4},
        verified_site="site-b",
        now=1050.0,
    )
    assert r1_dup.recipe_sha1 == r1.recipe_sha1
    assert r1_dup.verified_sites == ("site-a", "site-b")
    assert len(store.list_recipes(include_builtin=False)) == 1
    assert len(store.list_recipes(include_builtin=True)) == 5

    # Reload from disk cleanly.
    reloaded = OpsMemoryStore(tmp_path / "ops_memory")
    found = reloaded.get_recipe("tuned_gang_v2")
    assert found is not None
    assert found.recipe_sha1 == r1.recipe_sha1
    assert reloaded.get_recipe_by_sha1(r1.recipe_sha1) == found


def test_bad_nodes_quarantine_ttl_expiry_and_exclude_output(tmp_path: Path) -> None:
    """bad_nodes.yaml tracks TTL expiration, returns sorted --exclude list, and clears expired."""
    store = OpsMemoryStore(tmp_path / "ops_memory")
    t0 = 10_000.0

    e1 = store.quarantine_node("site-a", "gpu-node-09", reason="Xid 79", ttl_s=3600.0, now=t0)
    assert e1["hits"] == 1
    store.quarantine_node("site-a", "gpu-node-02", reason="NCCL timeout", ttl_s=7200.0, now=t0)
    store.quarantine_node("site-b", "gpu-node-01", reason="Errno 521", ttl_s=1800.0, now=t0)

    # Re-quarantining increments hits.
    e1_again = store.quarantine_node(
        "site-a", "gpu-node-09", reason="Xid 79 repeat", ttl_s=3600.0, now=t0 + 100.0
    )
    assert e1_again["hits"] == 2

    # Sorted exclusion list per site for --exclude=<csv>.
    assert store.active_excluded_nodes("site-a", now=t0 + 200.0) == ["gpu-node-02", "gpu-node-09"]
    assert store.active_excluded_nodes("site-b", now=t0 + 200.0) == ["gpu-node-01"]

    # After 4000s: site-b node-01 (1800s) and site-a node-09 (3700s) expired; node-02 remains.
    assert store.active_excluded_nodes("site-a", now=t0 + 4000.0) == ["gpu-node-02"]
    assert store.active_excluded_nodes("site-b", now=t0 + 4000.0) == []

    removed = store.clear_expired(now=t0 + 4000.0)
    assert removed == 2
    assert store.clear_expired(now=t0 + 4000.0) == 0
    assert store.active_excluded_nodes("site-a", now=t0 + 4000.0) == ["gpu-node-02"]

    with pytest.raises(ValueError, match="ttl_s"):
        store.quarantine_node("site-a", "gpu-node-03", reason="bad", ttl_s=0.0, now=t0)


def test_env_quirks_dedup_hit_counter_and_site_health_rolling_stats(tmp_path: Path) -> None:
    """env_quirks deduplicates by (site_id, key) with hits; cluster_health tracks rolling stats."""
    store = OpsMemoryStore(tmp_path / "ops_memory")
    t0 = 20_000.0

    q1 = store.record_quirk(
        "site-a",
        "stale_triton_nfs",
        symptom="Errno 521 under shared Triton cache",
        mitigation="Pin TRITON_CACHE_DIR to node-local /tmp",
        env_patch={"TRITON_CACHE_DIR": "/tmp/triton_cache"},
        now=t0,
    )
    assert q1["hits"] == 1

    q2 = store.record_quirk(
        "site-a",
        "stale_triton_nfs",
        symptom="Errno 521 under shared Triton cache (confirmed)",
        mitigation="Pin TRITON_CACHE_DIR to node-local /tmp",
        env_patch={"TRITON_HOME": "/tmp/triton_home"},
        now=t0 + 60.0,
    )
    assert q2["hits"] == 2
    assert q2["first_seen_at"] == t0
    assert q2["last_seen_at"] == t0 + 60.0
    assert q2["env_patch"] == {
        "TRITON_CACHE_DIR": "/tmp/triton_cache",
        "TRITON_HOME": "/tmp/triton_home",
    }

    store.record_quirk(
        "site-a",
        "ompi_bridge_if",
        symptom="btl_tcp_endpoint failed on docker0",
        mitigation="Use kernel-route primary NIC",
        now=t0 + 120.0,
    )
    store.record_quirk(
        "site-b",
        "offline_hf_hub",
        symptom="OfflineModeIsEnabled",
        mitigation="Mount local checkpoint cache",
        now=t0 + 120.0,
    )

    site_a_quirks = store.quirks_for_site("site-a")
    assert [q["key"] for q in site_a_quirks] == ["stale_triton_nfs", "ompi_bridge_if"]
    assert site_a_quirks[0]["hits"] == 2
    assert len(store.quirks_for_site("site-b")) == 1

    h1 = store.update_site_health(
        "site-a",
        status="healthy",
        avg_queue_s=30.0,
        recent_failures=0,
        now=t0,
    )
    assert h1["avg_queue_s"] == 30.0
    assert h1["rolling_avg_queue_s"] == 30.0

    h2 = store.update_site_health(
        "site-a",
        status="degraded",
        reason="high queue backlog",
        avg_queue_s=90.0,
        recent_failures=2,
        now=t0 + 300.0,
    )
    assert h2["status"] == "degraded"
    assert h2["avg_queue_s"] == 90.0
    assert h2["rolling_avg_queue_s"] == 60.0
    assert h2["recent_failures"] == 2
    assert h2["cumulative_failures"] == 2
    assert h2["total_updates"] == 2
    assert store.get_site_health("site-a") == h2


def test_format_summary_truncation_retrospective_export_and_thread_safety(tmp_path: Path) -> None:
    """format_summary respects max_chars, export_retrospective_md renders all sections, concurrent writes stay valid."""
    store = OpsMemoryStore(tmp_path / "ops_memory")
    t0 = 30_000.0

    store.quarantine_node("site-a", "node-07", reason="Xid 79", ttl_s=3600.0, now=t0)
    store.quarantine_node("site-a", "node-08", reason="expired test", ttl_s=10.0, now=t0)
    store.record_quirk(
        "site-a",
        "keepalive_drop",
        symptom="Broken pipe on HTTP client",
        mitigation="Set AIPERF_HTTP_KEEPALIVE_TIMEOUT=4",
        env_patch={"AIPERF_HTTP_KEEPALIVE_TIMEOUT": "4"},
        now=t0,
    )
    store.update_site_health(
        "site-a",
        status="healthy",
        avg_queue_s=15.0,
        recent_failures=0,
        now=t0,
    )

    summary = store.format_summary(max_chars=4000, now=t0 + 60.0)
    assert "distilled_single_node_spool" in summary
    assert "distilled_nvl72_gang_py_rsh" in summary
    assert "node-07" in summary
    assert "node-08" not in summary
    assert "keepalive_drop" in summary
    assert "`site-a`: status=`healthy`" in summary

    capped = store.format_summary(max_chars=220, now=t0 + 60.0)
    assert len(capped) <= 220
    assert capped.endswith("... [truncated]")

    retro_path = store.export_retrospective_md(tmp_path / "reports" / "ops_retro.md", now=t0 + 60.0)
    assert retro_path.is_file()
    retro_text = retro_path.read_text(encoding="utf-8")
    assert "# Operations Memory Retrospective" in retro_text
    assert "## Distilled & Verified Execution Recipes" in retro_text
    assert "## Cluster Site Health Summary" in retro_text
    assert "## Quarantined Bad Nodes" in retro_text
    assert "## Discovered Cluster Environment Quirks" in retro_text
    assert "distilled_multistep_broker" in retro_text
    assert "distilled_multistep_slurm" in retro_text
    assert "`node-07`" in retro_text
    assert "`active`" in retro_text
    assert "`expired`" in retro_text

    # Concurrent multi-threaded writes stay atomic and consistent.
    def _worker(idx: int) -> None:
        store.record_quirk(
            "site-concurrent",
            "shared_quirk",
            symptom="transient glitch",
            mitigation="retry",
            now=t0 + idx,
        )
        store.quarantine_node(
            "site-concurrent",
            f"node-{idx:02d}",
            reason="parallel test",
            ttl_s=3600.0,
            now=t0,
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_worker, range(12)))

    concurrent_quirks = store.quirks_for_site("site-concurrent")
    assert len(concurrent_quirks) == 1
    assert concurrent_quirks[0]["hits"] == 12
    assert len(store.active_excluded_nodes("site-concurrent", now=t0 + 10.0)) == 12
