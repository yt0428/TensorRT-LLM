# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Onboarding of reused disk KV blocks before a context request is scheduled.

Covers the KVCacheManagerV2 bookkeeping (start, poll, cancel), the executor hook that gates
requests with ``py_kv_onboard_pending``, and the scheduler check that honors the flag. The KV
cache itself is faked; the disk path is tested with real caches in kv_cache_manager_v2_tests.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_module
from tensorrt_llm._torch.pyexecutor.kv_cache import (
    kv_cache_manager_v2 as kv_cache_manager_v2_module,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler import RequestScheduler
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import (
    BudgetTracker,
    KVCacheV2Scheduler,
    ScheduleAction,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import CACHE_LEVEL1, DiskIoStatus

pytestmark = pytest.mark.cpu_only


class _FakeKvCache:
    """Answers poll_disk_reads() from a script; the last status repeats."""

    def __init__(self, statuses, prefetch_result=True):
        self.statuses = list(statuses)
        self.prefetch_result = prefetch_result
        self.prefetch_targets = []
        self.closed = False

    def prefetch(self, target):
        self.prefetch_targets.append(target)
        return self.prefetch_result

    def poll_disk_reads(self, wait=False):
        return self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]

    def close(self):
        assert not self.closed
        self.closed = True


def _manager(*kv_caches, block_reuse=True, prefetch_limit=2, can_gate=True):
    manager = object.__new__(KVCacheManagerV2)
    manager.enable_block_reuse = block_reuse
    manager._disk_tier_enabled = True
    manager.disk_prefetch_num_reqs = prefetch_limit
    manager.kv_cache_map = {}
    manager.mapping = SimpleNamespace(
        enable_attention_dp=True,
        tp_size=1 if can_gate else 2,
        pp_size=1,
        cp_size=1,
    )
    if not can_gate:
        manager.mapping.enable_attention_dp = False
    manager._context_onboards = {}
    manager._ready_context_onboards = {}
    manager._onboard_bypass_request_ids = set()
    manager._iter_onboarded_requests = 0
    manager._iter_onboard_failures = 0
    manager._iter_onboard_wait_s = 0.0
    manager._disk_io_stats_window = {}
    manager._disk_io_log_window = {}
    manager._disk_io_log_start = 0.0
    manager._context_reuse_tokens = lambda req, reuse_limit=None: [1, 2, 3]
    manager._derive_reuse_salt = lambda cache_salt: None
    manager.impl = SimpleNamespace(
        create_kv_cache=Mock(side_effect=list(kv_caches)),
        has_disk_resident_prefix=Mock(return_value=False),
        clear_reusable_blocks=Mock(),
        get_and_reset_disk_io_stats=Mock(return_value=_disk_io_sample()),
    )
    manager.conversation_manager = None
    manager.event_manager = None
    manager._sharing = None
    manager.mixed_precision_reuse = "strict"
    manager.last_n = 0
    manager.is_draft = False
    manager._place_on_allocation_stream = lambda _req, _kv: None
    manager._request_locality_domain_id = lambda _req: None
    manager._cache_stream = lambda _req_id: 123
    return manager


def _request(request_id):
    return SimpleNamespace(py_request_id=request_id, lora_task_id=None, cache_salt=None)


def test_start_keeps_the_cache_open_while_reads_are_pending():
    kv_cache = _FakeKvCache([DiskIoStatus.PENDING])
    manager = _manager(kv_cache)
    assert manager.start_context_onboard(_request(7))
    assert kv_cache.prefetch_targets == [CACHE_LEVEL1]
    assert not kv_cache.closed
    assert manager.num_context_onboards == 1
    # A second start for the same request does not match again.
    assert not manager.start_context_onboard(_request(7))
    assert manager.impl.create_kv_cache.call_count == 1


@pytest.mark.parametrize(
    ("statuses", "prefetch_result"),
    [
        ([DiskIoStatus.OK], True),  # Nothing matched on disk.
        ([DiskIoStatus.PENDING], False),  # The host tier could not take the blocks.
    ],
)
def test_start_closes_the_cache_when_there_is_nothing_to_wait_for(statuses, prefetch_result):
    kv_cache = _FakeKvCache(statuses, prefetch_result)
    manager = _manager(kv_cache)
    assert not manager.start_context_onboard(_request(7))
    assert kv_cache.closed
    assert manager.num_context_onboards == 0


def test_start_is_a_no_op_without_block_reuse():
    manager = _manager(block_reuse=False)
    assert not manager.start_context_onboard(_request(7))
    manager.impl.create_kv_cache.assert_not_called()


@pytest.mark.parametrize("final_status", [DiskIoStatus.OK, DiskIoStatus.FAILED])
def test_poll_reports_each_request_once_and_holds_ok_until_consumed(final_status):
    kv_cache = _FakeKvCache([DiskIoStatus.PENDING, DiskIoStatus.PENDING, final_status])
    manager = _manager(kv_cache)
    request = _request(7)
    assert manager.start_context_onboard(request)
    assert manager.poll_context_onboards() == []
    assert not kv_cache.closed
    assert manager.poll_context_onboards() == [request]
    assert manager.num_context_onboards == 0
    if final_status == DiskIoStatus.FAILED:
        assert kv_cache.closed
        assert manager.num_ready_context_onboards == 0
    else:
        # Completed onboards remain held until prepare_context_cache() or cancel/teardown consumes them.
        assert not kv_cache.closed
        assert manager.num_ready_context_onboards == 1
        assert manager.is_context_onboard_ready(7)
        manager.release_ready_context_onboard(7)
        assert kv_cache.closed
        assert manager.num_ready_context_onboards == 0
    assert manager.poll_context_onboards() == []
    assert manager._iter_onboarded_requests == 1
    assert manager._iter_onboard_failures == (1 if final_status == DiskIoStatus.FAILED else 0)


_DISK_IO_FIELDS = (
    "read_bytes",
    "write_bytes",
    "required_write_bytes",
    "read_ops",
    "write_ops",
    "read_busy_ns",
    "write_busy_ns",
    "read_errors",
    "write_errors",
    "read_batches",
    "read_batch_latency_ns_sum",
    "read_batch_latency_ns_max",
    "queued_read_ops",
    "queued_write_ops",
    "peak_queued_read_ops",
    "peak_queued_write_ops",
    "pending_write_bytes",
    "peak_pending_write_bytes",
    "reserve_evicted_pages",
    "reserve_deferred_pages",
    "last_level_dropped_pages",
    "failed_pages",
    "retained_copies_current",
    "retained_copies_created",
    "retained_copies_reused",
    "retained_copies_reclaimed",
    "retained_copies_dropped",
)


def _disk_io_sample(**counters):
    return SimpleNamespace(**{**dict.fromkeys(_DISK_IO_FIELDS, 0), **counters})


def test_disk_io_counters_reach_both_the_iteration_stats_and_the_log(monkeypatch):
    gib = 1 << 30
    manager = _manager()
    manager.impl.get_and_reset_disk_io_stats = Mock(
        side_effect=[
            _disk_io_sample(
                write_bytes=3 * gib,
                required_write_bytes=gib,
                pending_write_bytes=5 * gib,
                peak_pending_write_bytes=6 * gib,
                reserve_deferred_pages=7,
                retained_copies_current=12,
                retained_copies_reused=5,
            ),
            _disk_io_sample(
                write_bytes=gib,
                pending_write_bytes=gib,
                peak_pending_write_bytes=2 * gib,
                last_level_dropped_pages=4,
                retained_copies_current=9,
                retained_copies_reused=3,
                retained_copies_reclaimed=2,
            ),
            _disk_io_sample(write_bytes=gib, retained_copies_current=8),
        ]
    )
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(
        kv_cache_manager_v2_module, "time", SimpleNamespace(monotonic=lambda: clock.now)
    )
    log = Mock()
    monkeypatch.setattr(kv_cache_manager_v2_module, "logger", log)
    manager._disk_io_log_start = 100.0

    # Inside the interval the log neither drains nor logs.
    clock.now = 159.0
    manager._maybe_log_disk_io()
    assert manager.impl.get_and_reset_disk_io_stats.call_count == 0
    log.info.assert_not_called()

    stats = manager._drain_disk_io_stats()
    assert stats["writeBytes"] == 3 * gib
    assert stats["requiredWriteBytes"] == gib
    assert stats["reserveDeferredPages"] == 7
    assert stats["retainedCopiesCurrent"] == 12
    assert stats["retainedCopiesReused"] == 5

    # The log line covers both drains since the previous line.
    clock.now = 161.0
    manager._maybe_log_disk_io()
    line = log.info.call_args.args[0]
    assert "last 61 s" in line
    assert "wrote 4.00 GiB" in line
    assert "deferred 7" in line
    assert "pending writes 1.00 GiB, peak 6.00 GiB" in line
    assert "dropped from the last tier 4 pages" in line
    assert "required writes 1.00 GiB" in line
    assert "retained copies 9 (reused 8, reclaimed 2)" in line

    # The iteration stats still get what the log drained: sums add, gauges keep the latest value and
    # peaks the largest.
    stats = manager._drain_disk_io_stats()
    assert stats["writeBytes"] == 2 * gib
    assert stats["lastLevelDroppedPages"] == 4
    assert stats["pendingWriteBytes"] == 0
    assert stats["peakPendingWriteBytes"] == 2 * gib
    assert stats["retainedCopiesCurrent"] == 8
    assert stats["retainedCopiesReused"] == 3
    assert manager._disk_io_log_window["writeBytes"] == gib


def test_cancel_closes_the_cache():
    kv_cache = _FakeKvCache([DiskIoStatus.PENDING])
    manager = _manager(kv_cache)
    assert manager.start_context_onboard(_request(7))
    manager.cancel_context_onboard(7)
    assert kv_cache.closed
    assert manager.num_context_onboards == 0
    manager.cancel_context_onboard(7)
    manager.cancel_context_onboard(8)


@pytest.mark.parametrize(
    ("enable_attention_dp", "tp_size", "pp_size", "cp_size", "expected"),
    [
        (True, 4, 1, 1, True),
        (False, 1, 1, 1, True),
        (False, 2, 1, 1, False),
        (True, 4, 2, 1, False),
        (True, 4, 1, 2, False),
    ],
)
def test_gating_needs_each_rank_to_schedule_its_own_requests(
    enable_attention_dp, tp_size, pp_size, cp_size, expected
):
    manager = object.__new__(KVCacheManagerV2)
    manager.mapping = SimpleNamespace(
        enable_attention_dp=enable_attention_dp, tp_size=tp_size, pp_size=pp_size, cp_size=cp_size
    )
    assert manager.can_gate_context_onboards is expected


class _OnboardingKvManager:
    """Stands in for KVCacheManagerV2: requests in `on_disk` onboard until finish() is called."""

    def __init__(self, on_disk, limit=1, can_gate=True):
        self.enable_block_reuse = True
        self.disk_prefetch_num_reqs = limit
        self.can_gate_context_onboards = can_gate
        self.kv_cache_map = {}
        self.on_disk = set(on_disk)
        self.onboarding = {}
        self.probed = []
        self.disk_checked = []
        self._finished = []

    @property
    def num_context_onboards(self):
        return len(self.onboarding)

    def has_disk_prefix_to_onboard(self, request):
        self.disk_checked.append(request.py_request_id)
        return request.py_request_id in self.on_disk

    def start_context_onboard(self, request):
        self.probed.append(request.py_request_id)
        if request.py_request_id not in self.on_disk:
            return False
        self.onboarding[request.py_request_id] = request
        return True

    def poll_context_onboards(self):
        finished, self._finished = self._finished, []
        return finished

    def finish(self, request_id):
        self._finished.append(self.onboarding.pop(request_id))


def _context_request(request_id, **overrides):
    fields = dict(
        py_request_id=request_id,
        is_first_context_chunk=True,
        is_dummy=False,
        is_disagg_generation_init_state=False,
        py_kv_onboard_pending=False,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _executor(kv_cache_manager, requests):
    return SimpleNamespace(
        _is_kv_manager_v2=True,
        kv_cache_manager=kv_cache_manager,
        active_requests=requests,
        _prefetched_request_ids=set(),
    )


def test_executor_gates_disk_hits_up_to_the_limit():
    kv_manager = _OnboardingKvManager(on_disk={1, 3}, limit=1)
    requests = [_context_request(i) for i in (1, 2, 3)]
    executor = _executor(kv_manager, requests)

    PyExecutor._prefetch_for_context_requests(executor)
    assert kv_manager.probed == [1]
    assert kv_manager.disk_checked == [2, 3]
    # Request 2 has no disk prefix so it can be scheduled immediately; request 3 has disk blocks so
    # it waits for an onboarding slot rather than bypassing into a synchronous Disk->GPU resume.
    assert [r.py_kv_onboard_pending for r in requests] == [True, False, True]

    # Still reading: nothing new starts, nobody is released, and held request 3 is not re-probed.
    PyExecutor._prefetch_for_context_requests(executor)
    assert kv_manager.probed == [1]
    assert kv_manager.disk_checked == [2, 3]
    assert [r.py_kv_onboard_pending for r in requests] == [True, False, True]

    kv_manager.finish(1)
    PyExecutor._prefetch_for_context_requests(executor)
    assert kv_manager.probed == [1, 3]
    assert [r.py_kv_onboard_pending for r in requests] == [False, False, True]

    kv_manager.finish(3)
    PyExecutor._prefetch_for_context_requests(executor)
    assert [r.py_kv_onboard_pending for r in requests] == [False, False, False]


def test_executor_releases_held_request_when_disk_blocks_already_onboarded():
    kv_manager = _OnboardingKvManager(on_disk={1, 2}, limit=1)
    requests = [_context_request(1), _context_request(2)]
    executor = _executor(kv_manager, requests)

    PyExecutor._prefetch_for_context_requests(executor)
    assert [r.py_kv_onboard_pending for r in requests] == [True, True]

    # Request 1 finishes and brought request 2's shared prefix into host memory as well.
    kv_manager.on_disk.discard(2)
    kv_manager.finish(1)
    PyExecutor._prefetch_for_context_requests(executor)
    assert kv_manager.probed == [1, 2]
    assert [r.py_kv_onboard_pending for r in requests] == [False, False]


def test_executor_onboards_without_gating_where_it_cannot_gate():
    kv_manager = _OnboardingKvManager(on_disk={1}, can_gate=False)
    request = _context_request(1)
    PyExecutor._prefetch_for_context_requests(_executor(kv_manager, [request]))
    assert kv_manager.probed == [1]
    assert not request.py_kv_onboard_pending


def test_executor_skips_requests_that_cannot_onboard():
    kv_manager = _OnboardingKvManager(on_disk={1, 2, 3, 4, 5}, limit=8)
    kv_manager.kv_cache_map[4] = object()
    requests = [
        _context_request(1, is_first_context_chunk=False),
        _context_request(2, is_dummy=True),
        _context_request(3, is_disagg_generation_init_state=True),
        _context_request(4),
        _context_request(5),
    ]
    PyExecutor._prefetch_for_context_requests(_executor(kv_manager, requests))
    assert kv_manager.probed == [5]
    assert [r.py_kv_onboard_pending for r in requests] == [False] * 4 + [True]


def test_executor_onboarding_is_off_with_a_zero_limit():
    kv_manager = _OnboardingKvManager(on_disk={1}, limit=0)
    kv_manager.poll_context_onboards = Mock()
    PyExecutor._prefetch_for_context_requests(_executor(kv_manager, [_context_request(1)]))
    kv_manager.poll_context_onboards.assert_not_called()
    assert kv_manager.probed == []


def test_scheduler_leaves_onboarding_requests_out():
    scheduler = SimpleNamespace(
        scheduling_state_range=(
            LlmRequestState.CONTEXT_INIT,
            LlmRequestState.GENERATION_TO_COMPLETE,
        )
    )
    request = SimpleNamespace(
        state=LlmRequestState.CONTEXT_INIT,
        state_value=LlmRequestState.CONTEXT_INIT.value,
        is_context_init_state=True,
        py_kv_onboard_pending=True,
    )
    assert not RequestScheduler.is_request_in_schedulable_state(scheduler, request)
    request.py_kv_onboard_pending = False
    assert RequestScheduler.is_request_in_schedulable_state(scheduler, request)
    # An object that answers every attribute name is not mistaken for a gated request.
    assert RequestScheduler.is_request_in_schedulable_state(
        scheduler, Mock(state=request.state, state_value=request.state_value)
    )


@pytest.mark.parametrize("waiting_for_peer", [False, True])
@pytest.mark.parametrize("onboarding", [False, True])
def test_gen_first_context_waits_for_both_its_peer_and_its_reads(waiting_for_peer, onboarding):
    """A generation-first context request may onboard while it waits for its peer; either wait holds it."""
    scheduler = SimpleNamespace(
        scheduling_state_range=(
            LlmRequestState.CONTEXT_INIT,
            LlmRequestState.GENERATION_TO_COMPLETE,
        )
    )
    state = (
        LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER
        if waiting_for_peer
        else LlmRequestState.CONTEXT_INIT
    )
    request = SimpleNamespace(
        state=state,
        state_value=state.value,
        is_context_init_state=state == LlmRequestState.CONTEXT_INIT,
        py_kv_onboard_pending=onboarding,
    )
    expected = not waiting_for_peer and not onboarding
    assert RequestScheduler.is_request_in_schedulable_state(scheduler, request) is expected


def test_path1a_host_resident_queued_request_evicted_to_disk_reenters_onboard(monkeypatch):
    """A request that arrived in host memory and was later evicted to disk re-enters async onboarding."""
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(py_executor_module, "time", SimpleNamespace(monotonic=lambda: clock.now))
    kv_cache = _FakeKvCache([DiskIoStatus.OK])
    re_onboard_cache = _FakeKvCache([DiskIoStatus.PENDING, DiskIoStatus.OK])
    manager = _manager(kv_cache, re_onboard_cache, prefetch_limit=2)
    req = _context_request(11, lora_task_id=None, cache_salt=None)
    executor = _executor(manager, [req])

    # Arrival: prefix is in host memory, so req is not gated and does not hold a transient cache.
    PyExecutor._prefetch_for_context_requests(executor)
    assert not req.py_kv_onboard_pending
    assert kv_cache.closed
    assert manager.num_context_onboards == 0

    # While req waits in active_requests, host eviction moves its prefix to disk.
    manager.impl.has_disk_resident_prefix.return_value = True
    clock.now += py_executor_module._HOST_ONBOARD_RECHECK_INTERVAL_S + 0.05

    PyExecutor._prefetch_for_context_requests(executor)
    assert req.py_kv_onboard_pending
    assert manager.num_context_onboards == 1
    assert not re_onboard_cache.closed

    # Onboard finishes -> request is released and held in _ready_context_onboards until consumed.
    PyExecutor._prefetch_for_context_requests(executor)
    assert not req.py_kv_onboard_pending
    assert manager.num_context_onboards == 0
    assert manager.num_ready_context_onboards == 1
    assert not re_onboard_cache.closed


def test_path1a_jit_scheduler_guard_catches_immediate_eviction_before_resume():
    """Even a sub-millisecond host->disk eviction before scheduling is caught before prepare_context_cache."""
    onboard_cache = _FakeKvCache([DiskIoStatus.PENDING, DiskIoStatus.OK])
    manager = _manager(onboard_cache, prefetch_limit=1)
    manager.impl.has_disk_resident_prefix.return_value = True

    req = _context_request(
        21,
        lora_task_id=None,
        cache_salt=None,
        context_remaining_length=128,
        state=LlmRequestState.CONTEXT_INIT,
        state_value=LlmRequestState.CONTEXT_INIT.value,
        is_generation_in_progress_state=False,
        is_generation_to_complete_state=False,
    )
    req.request_id = 21

    scheduler = object.__new__(KVCacheV2Scheduler)
    scheduler.kv_cache_manager = manager
    scheduler.draft_kv_cache_manager = None
    scheduler.cross_kv_cache_manager = None
    scheduler.chunking_enabled = True
    scheduler.chunk_unit_size = 32
    scheduler.chunking_policy = None
    scheduler.enable_prefix_aware_scheduling = True
    scheduler._try_schedule_context_chunked = Mock(
        side_effect=AssertionError(
            "Must not call _try_schedule_context_chunked on disk-evicted prefix"
        )
    )
    scheduler._stalled_schedules = 0
    scheduler._async_transfer_manager = None

    budget = BudgetTracker(max_num_requests=8, max_num_tokens=4096)
    action, tokens, chunking = scheduler._try_schedule_context(req, budget, lambda _r: False)
    assert action is ScheduleAction.SKIP
    assert tokens == 0
    assert chunking is False
    assert req.py_kv_onboard_pending is True
    assert manager.num_context_onboards == 1
    scheduler._try_schedule_context_chunked.assert_not_called()

    # Deferring via the JIT guard must not trip _detect_deadlock on the same pass.
    scheduler._detect_deadlock([req], set(), [req], set(), made_progress=False)
    assert scheduler._stalled_schedules == 0


def test_path1b_ready_onboard_stays_pinned_refreshes_mru_and_closes_on_prepare_or_cancel():
    """Completed onboards stay held until prepare_context_cache() consumes them or cancel/reset cleans up."""
    onboard_cache = _FakeKvCache([DiskIoStatus.PENDING, DiskIoStatus.OK, DiskIoStatus.OK])
    manager = _manager(onboard_cache, prefetch_limit=1)
    req = _context_request(
        31,
        lora_task_id=None,
        cache_salt=None,
        kv_cache_retention_config=None,
        is_context_only_request=False,
        return_perf_metrics=False,
        prompt_len=128,
        total_input_len_cp=128,
    )
    executor = _executor(manager, [req])

    # Start and complete onboarding.
    PyExecutor._prefetch_for_context_requests(executor)
    assert manager.num_context_onboards == 1
    assert req.py_kv_onboard_pending
    PyExecutor._prefetch_for_context_requests(executor)
    assert not req.py_kv_onboard_pending
    assert manager.num_ready_context_onboards == 1
    assert not onboard_cache.closed

    # Next iteration before scheduling: refresh touches host MRU via prefetch(CACHE_LEVEL1).
    PyExecutor._prefetch_for_context_requests(executor)
    assert onboard_cache.prefetch_targets == [CACHE_LEVEL1, CACHE_LEVEL1]
    assert not onboard_cache.closed
    assert not req.py_kv_onboard_pending

    # prepare_context_cache() keeps ready_kv_cache alive while _create_kv_cache() runs, then closes it.
    observed_closed_during_create = []
    real_cache = SimpleNamespace(
        cuda_stream=0,
        num_committed_tokens=64,
        enable_swa_scratch_reuse=True,
        stop_committing=Mock(),
        drop_cached_token_attribution=Mock(),
    )

    def _fake_create(*_args, **_kwargs):
        observed_closed_during_create.append(onboard_cache.closed)
        return real_cache

    manager._create_kv_cache = _fake_create
    manager._stream = SimpleNamespace(cuda_stream=123)
    manager._has_cp_helix = False
    manager._record_branch_snapshot_point = Mock()
    manager.is_estimating_kv_cache = False
    manager._connector_may_serve = lambda _r: False
    manager._resume_context_cache = Mock(return_value=True)

    reused = manager.prepare_context_cache(req)
    assert reused == 64
    assert observed_closed_during_create == [False]
    assert onboard_cache.closed
    assert manager.num_ready_context_onboards == 0


def test_path1b_ready_onboard_re_evicted_back_to_disk_reenters_async_onboard():
    """If a held ready cache's pages are evicted back to disk before scheduling, refresh re-onboards them."""
    onboard_cache = _FakeKvCache(
        [DiskIoStatus.PENDING, DiskIoStatus.OK, DiskIoStatus.PENDING, DiskIoStatus.OK]
    )
    manager = _manager(onboard_cache, prefetch_limit=1)
    req = _context_request(32, lora_task_id=None, cache_salt=None)
    executor = _executor(manager, [req])

    PyExecutor._prefetch_for_context_requests(executor)
    assert req.py_kv_onboard_pending
    PyExecutor._prefetch_for_context_requests(executor)
    assert not req.py_kv_onboard_pending
    assert manager.num_ready_context_onboards == 1

    # Next iteration: prefetch(CACHE_LEVEL1) observes pages fell back to disk (PENDING).
    PyExecutor._prefetch_for_context_requests(executor)
    assert req.py_kv_onboard_pending
    assert manager.num_context_onboards == 1
    assert manager.num_ready_context_onboards == 0
    assert not onboard_cache.closed

    # Re-onboard finishes cleanly.
    PyExecutor._prefetch_for_context_requests(executor)
    assert not req.py_kv_onboard_pending
    assert manager.num_context_onboards == 0
    assert manager.num_ready_context_onboards == 1


def test_path1b_ready_onboards_are_bounded_and_cleaned_on_cancel_and_reset():
    """Ready caches stay bounded at disk_prefetch_num_reqs and never leak on cancel/reset/shutdown."""
    caches = [_FakeKvCache([DiskIoStatus.PENDING, DiskIoStatus.OK]) for _ in range(3)]
    manager = _manager(*caches, prefetch_limit=2)
    for idx in range(3):
        assert manager.start_context_onboard(_request(100 + idx))
        assert len(manager.poll_context_onboards()) == 1

    # limit=2 -> max ready = 2, so the oldest (caches[0]) was closed on inserting caches[2].
    assert caches[0].closed
    assert not caches[1].closed
    assert not caches[2].closed
    assert manager.num_ready_context_onboards == 2

    manager.cancel_context_onboard(101)
    assert caches[1].closed
    assert manager.num_ready_context_onboards == 1

    manager.reset_reuse_state()
    assert caches[2].closed
    assert manager.num_ready_context_onboards == 0


def test_path2a_transient_out_of_pages_defers_and_retries_without_sync_bypass():
    """Host OutOfPagesError keeps the request gated while other work runs and retries next iter."""
    oom_cache = _FakeKvCache([DiskIoStatus.PENDING], prefetch_result=False)
    retry_cache = _FakeKvCache([DiskIoStatus.PENDING, DiskIoStatus.OK], prefetch_result=True)
    manager = _manager(oom_cache, retry_cache, prefetch_limit=2)

    running_req = _context_request(40, is_first_context_chunk=False)
    manager.kv_cache_map[40] = object()
    waiting_req = _context_request(41, lora_task_id=None, cache_salt=None)
    executor = _executor(manager, [running_req, waiting_req])

    # Iter 1: Host cannot absorb waiting_req yet; running_req is active -> defer, do NOT bypass.
    PyExecutor._prefetch_for_context_requests(executor)
    assert oom_cache.closed
    assert waiting_req.py_kv_onboard_pending is True
    assert not manager.is_context_onboard_bypassed(41)
    assert manager.num_context_onboards == 0

    # Iter 2: Host frees up -> retry starts async onboard cleanly.
    PyExecutor._prefetch_for_context_requests(executor)
    assert waiting_req.py_kv_onboard_pending is True
    assert manager.num_context_onboards == 1
    assert not retry_cache.closed

    # Iter 3: Onboard completes.
    PyExecutor._prefetch_for_context_requests(executor)
    assert waiting_req.py_kv_onboard_pending is False
    assert manager.num_ready_context_onboards == 1


def test_path2b_deadlock_escape_valve_waits_for_pending_writes_then_releases_single_giant_request():
    """When no other work exists and host cannot fit a giant request, escape valve guarantees progress."""
    oom_caches = [_FakeKvCache([DiskIoStatus.PENDING], prefetch_result=False) for _ in range(5)]
    manager = _manager(*oom_caches, prefetch_limit=2)
    req1 = _context_request(51, lora_task_id=None, cache_salt=None)
    req2 = _context_request(52, lora_task_id=None, cache_salt=None)
    executor = _executor(manager, [req1, req2])

    # While pending disk writes are draining deferred host slots, keep both gated (no premature bypass).
    manager.impl.get_and_reset_disk_io_stats = Mock(
        return_value=_disk_io_sample(pending_write_bytes=1 << 20)
    )
    PyExecutor._prefetch_for_context_requests(executor)
    assert req1.py_kv_onboard_pending is True
    assert req2.py_kv_onboard_pending is True
    assert not manager.is_context_onboard_bypassed(51)

    # Once pending writes drain to 0 and still no other active/schedulable work exists,
    # escape valve releases ONLY req1 (never a simultaneous sync storm of req2).
    manager.impl.get_and_reset_disk_io_stats = Mock(
        return_value=_disk_io_sample(pending_write_bytes=0)
    )
    PyExecutor._prefetch_for_context_requests(executor)
    assert req1.py_kv_onboard_pending is False
    assert req2.py_kv_onboard_pending is True
    assert manager.is_context_onboard_bypassed(51)
    assert not manager.is_context_onboard_bypassed(52)

    # The JIT scheduler guard honors the escape-valve bypass so req1 proceeds without hanging.
    manager.impl.has_disk_resident_prefix.return_value = True
    assert manager.should_defer_context_for_disk_onboard(req1) is False
    assert manager.should_defer_context_for_disk_onboard(req2) is True


def test_path2b_escape_valve_releases_unscheduled_ready_holds_before_bypassing():
    """Before bypassing to sync disk read, release unscheduled ready holds and retry async onboard."""
    held_ready_cache = _FakeKvCache([DiskIoStatus.PENDING, DiskIoStatus.OK])
    oom_cache = _FakeKvCache([DiskIoStatus.PENDING], prefetch_result=False)
    retry_ok_cache = _FakeKvCache([DiskIoStatus.PENDING, DiskIoStatus.OK], prefetch_result=True)
    manager = _manager(held_ready_cache, oom_cache, retry_ok_cache, prefetch_limit=1)

    # Request 61 finished onboarding while waiting on its disagg peer (not schedulable yet).
    peer_wait_req = _context_request(
        61,
        lora_task_id=None,
        cache_salt=None,
        state=LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER,
        state_value=LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER.value,
        is_context_init_state=False,
    )
    ready_req = _context_request(
        62,
        lora_task_id=None,
        cache_salt=None,
        state=LlmRequestState.CONTEXT_INIT,
        state_value=LlmRequestState.CONTEXT_INIT.value,
        is_context_init_state=True,
    )
    scheduler = SimpleNamespace(
        scheduling_state_range=(
            LlmRequestState.CONTEXT_INIT,
            LlmRequestState.GENERATION_TO_COMPLETE,
        )
    )
    scheduler.is_request_in_schedulable_state = (
        lambda r: RequestScheduler.is_request_in_schedulable_state(scheduler, r)
    )

    assert manager.start_context_onboard(peer_wait_req)
    assert manager.poll_context_onboards() == [peer_wait_req]
    assert manager.num_ready_context_onboards == 1
    assert not held_ready_cache.closed

    executor = _executor(manager, [peer_wait_req, ready_req])
    executor.scheduler = scheduler
    # On this pass: peer_wait_req is not schedulable, ready_req hits OOM, escape valve releases
    # held_ready_cache and retries ready_req -> async onboard succeeds WITHOUT sync bypass!
    PyExecutor._prefetch_for_context_requests(executor)
    assert held_ready_cache.closed
    assert manager.num_ready_context_onboards == 0
    assert manager.num_context_onboards == 1
    assert ready_req.py_kv_onboard_pending is True
    assert not manager.is_context_onboard_bypassed(62)
    assert not retry_ok_cache.closed


def test_dynamic_host_reserve_onboard_byte_budget_scales_without_hardcoded_constants(monkeypatch):
    """Onboard byte budget scales automatically with host_cache_size * host_reserve_fraction."""
    gib = 1 << 30
    monkeypatch.delenv("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", raising=False)
    manager = _manager(prefetch_limit=4)

    # 300 GiB host * default 0.10 reserve -> 30 GiB
    manager._host_cache_quota = 300 * gib
    assert manager.host_reserve_fraction == pytest.approx(0.10)
    assert manager.context_onboard_byte_budget == 30 * gib

    # 250 GiB Slurm 26.05.5 host * default 0.10 reserve -> 25 GiB
    manager._host_cache_quota = 250 * gib
    assert manager.context_onboard_byte_budget == 25 * gib

    # Explicit tier reserve fraction (e.g. 0.15 on 250 GiB -> 37.5 GiB)
    manager._host_reserve_fraction = 0.15
    assert manager.context_onboard_byte_budget == int(250 * gib * 0.15)

    # Env override of host reserve fraction (including 0.0 to disable)
    monkeypatch.setenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", "0.08")
    assert manager.context_onboard_byte_budget == int(250 * gib * 0.08)
    monkeypatch.setenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", "0.0")
    assert manager.context_onboard_byte_budget == 0


def test_dynamic_onboard_byte_budget_gates_concurrent_burst_without_bypass(monkeypatch):
    """Dynamic reserve budget (250 GiB * 0.10 = 25 GiB) stops mid-burst prefetching cleanly."""
    gib = 1 << 30
    monkeypatch.delenv("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", raising=False)
    caches = [_FakeKvCache([DiskIoStatus.PENDING, DiskIoStatus.OK]) for _ in range(4)]
    manager = _manager(*caches, prefetch_limit=4)
    manager._host_cache_quota = 250 * gib
    # 14 GiB/req -> 2 requests = 28 GiB >= 25 GiB budget -> 3rd & 4th defer without sync bypass.
    manager.get_cache_bytes_per_token = lambda: 14 * gib // 1024
    manager.impl.has_disk_resident_prefix.return_value = True

    reqs = [
        _context_request(200 + i, lora_task_id=None, cache_salt=None, prompt_len=1024)
        for i in range(4)
    ]
    executor = _executor(manager, reqs)

    PyExecutor._prefetch_for_context_requests(executor)
    assert manager.context_onboard_byte_budget == 25 * gib
    assert manager.num_context_onboards == 2
    assert manager.inflight_and_ready_onboard_bytes == 28 * gib
    assert all(r.py_kv_onboard_pending for r in reqs)
    assert not any(manager.is_context_onboard_bypassed(r.py_request_id) for r in reqs)

    # First two finish and stay held in _ready_context_onboards (28 GiB >= 25 GiB),
    # so 3rd & 4th still wait until ready caches are consumed.
    PyExecutor._prefetch_for_context_requests(executor)
    assert manager.num_context_onboards == 0
    assert manager.num_ready_context_onboards == 2
    assert not reqs[0].py_kv_onboard_pending
    assert not reqs[1].py_kv_onboard_pending
    assert reqs[2].py_kv_onboard_pending
    assert reqs[3].py_kv_onboard_pending

    # Releasing both ready holds frees host reserve budget -> 3rd & 4th launch cleanly.
    manager.release_ready_context_onboard(200)
    manager.release_ready_context_onboard(201)
    executor.active_requests = reqs[2:]
    PyExecutor._prefetch_for_context_requests(executor)
    assert manager.num_context_onboards == 2


def test_dynamic_onboard_byte_budget_allows_single_giant_request_deadlock_free(monkeypatch):
    """A single prompt exceeding host_reserve_bytes always starts when no other onboard is active."""
    gib = 1 << 30
    monkeypatch.delenv("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", raising=False)
    giant_cache = _FakeKvCache([DiskIoStatus.PENDING, DiskIoStatus.OK])
    second_cache = _FakeKvCache([DiskIoStatus.PENDING, DiskIoStatus.OK])
    manager = _manager(giant_cache, second_cache, prefetch_limit=4)
    manager._host_cache_quota = 250 * gib
    manager.get_cache_bytes_per_token = lambda: 45 * gib // 1024
    manager.impl.has_disk_resident_prefix.return_value = True

    giant = _context_request(301, lora_task_id=None, cache_salt=None, prompt_len=1024)
    second = _context_request(302, lora_task_id=None, cache_salt=None, prompt_len=1024)
    executor = _executor(manager, [giant, second])

    PyExecutor._prefetch_for_context_requests(executor)
    assert manager.num_context_onboards == 1
    assert manager.is_context_onboard_inflight(301)
    assert not manager.is_context_onboard_inflight(302)
    assert giant.py_kv_onboard_pending
    assert second.py_kv_onboard_pending
    assert not manager.is_context_onboard_bypassed(301)


def test_jit_guard_respects_dynamic_onboard_byte_budget(monkeypatch):
    """JIT pre-admission guard defers without launching over dynamic reserve cap."""
    gib = 1 << 30
    monkeypatch.delenv("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", raising=False)
    c1 = _FakeKvCache([DiskIoStatus.PENDING, DiskIoStatus.OK])
    c2 = _FakeKvCache([DiskIoStatus.PENDING, DiskIoStatus.OK])
    manager = _manager(c1, c2, prefetch_limit=4)
    manager._host_cache_quota = 250 * gib
    manager.get_cache_bytes_per_token = lambda: 30 * gib // 1024
    manager.impl.has_disk_resident_prefix.return_value = True

    req1 = _context_request(401, lora_task_id=None, cache_salt=None, prompt_len=1024)
    req2 = _context_request(402, lora_task_id=None, cache_salt=None, prompt_len=1024)
    assert manager.start_context_onboard(req1)
    assert manager.inflight_and_ready_onboard_bytes == 30 * gib

    assert manager.should_defer_context_for_disk_onboard(req2) is True
    assert req2.py_kv_onboard_pending is True
    assert manager.num_context_onboards == 1
    assert not manager.is_context_onboard_inflight(402)


def test_drain_routing_disk_io_kb_preserves_iter_and_log_windows():
    """Physical disk feedback drain reports read + 2*requiredWrite in KiB without stealing stats."""
    manager = _manager(prefetch_limit=2)
    manager._disk_io_stats_window = {}
    manager._disk_io_log_window = {}
    manager._iter_onboarded_requests = 0
    manager._iter_onboard_failures = 0
    manager._iter_onboard_wait_s = 0.0
    io_sample = SimpleNamespace(
        read_bytes=10 * (1 << 20),  # 10 MiB = 10240 KiB
        write_bytes=4 * (1 << 20),
        required_write_bytes=3 * (1 << 20),  # 3 MiB -> 2*3 MiB = 6144 KiB
        read_ops=1,
        write_ops=1,
        read_busy_ns=0,
        write_busy_ns=0,
        read_errors=0,
        write_errors=0,
        read_batches=1,
        read_batch_latency_ns_sum=0,
        read_batch_latency_ns_max=0,
        queued_read_ops=0,
        queued_write_ops=0,
        peak_queued_read_ops=0,
        peak_queued_write_ops=0,
        pending_write_bytes=0,
        peak_pending_write_bytes=0,
        reserve_evicted_pages=0,
        reserve_deferred_pages=0,
        last_level_dropped_pages=0,
        failed_pages=0,
        retained_copies_current=0,
        retained_copies_created=0,
        retained_copies_reused=0,
        retained_copies_reclaimed=0,
        retained_copies_dropped=0,
    )
    zero_sample = SimpleNamespace(**{k: 0 for k in vars(io_sample)})
    manager.impl.get_and_reset_disk_io_stats.side_effect = [io_sample, zero_sample]

    assert manager.drain_routing_disk_io_kb() == 10_240 + 6_144
    # Stats and log windows still contain the full sample!
    assert manager._disk_io_stats_window["readBytes"] == 10 * (1 << 20)
    assert manager._disk_io_stats_window["requiredWriteBytes"] == 3 * (1 << 20)
    assert manager._disk_io_log_window["readBytes"] == 10 * (1 << 20)
    # Second drain returns 0.
    assert manager.drain_routing_disk_io_kb() == 0

    # PyExecutor._sample_physical_feedback updates EWMA cleanly and returns None when disabled.
    exec_off = SimpleNamespace(
        adp_router=SimpleNamespace(needs_physical_feedback=False),
        _is_kv_manager_v2=True,
        kv_cache_manager=manager,
    )
    assert PyExecutor._sample_physical_feedback(exec_off) is None

    manager.impl.get_and_reset_disk_io_stats.side_effect = [io_sample, zero_sample]
    exec_on = SimpleNamespace(
        adp_router=SimpleNamespace(needs_physical_feedback=True),
        _is_kv_manager_v2=True,
        kv_cache_manager=manager,
        _phys_feedback_ewma_decay=0.5,
        _phys_disk_io_kb_ewma=0.0,
        _phys_uncached_tokens_ewma=0.0,
        _pending_phys_uncached_tokens=1000,
    )
    assert PyExecutor._sample_physical_feedback(exec_on) == (16_384, 1000)
    assert exec_on._pending_phys_uncached_tokens == 0
    assert PyExecutor._sample_physical_feedback(exec_on) == (8_192, 500)
