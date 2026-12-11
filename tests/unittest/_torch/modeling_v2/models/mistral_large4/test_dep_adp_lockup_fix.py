# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU unit tests for DEP ADP O(1) token counting and V2 scheduler GPU headroom backoff."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from test_common.llm_request_stubs import make_llm_request_mock

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    BlockReusePolicy,
    KVCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import (
    BudgetTracker,
    KVCacheV2Scheduler,
    ScheduleAction,
)
from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextSchedulingPolicy

pytestmark = pytest.mark.cpu_only

_CONTEXT_INIT = LlmRequestState.CONTEXT_INIT.value
_ENCODER_INIT = LlmRequestState.ENCODER_INIT.value


class _KVCacheMap(dict):
    def __missing__(self, key):
        entry = Mock()
        entry.is_active = True
        self[key] = entry
        return entry


def _make_ctx_request(
    request_id: int,
    context_remaining_length: int,
    *,
    is_first_context_chunk: bool = True,
) -> Mock:
    req = make_llm_request_mock()
    req.py_csa2_remote_tail_mode = None
    req.request_id = request_id
    req.py_request_id = request_id
    req.state_value = _CONTEXT_INIT
    req.context_remaining_length = context_remaining_length
    req.prompt_len = context_remaining_length
    req.context_current_position = 0
    req.py_served_prefix_end = 0
    req.expect_snapshot_points = []
    req.num_draft_tokens = 0
    req.has_draft_tokens = False
    req.py_draft_tokens = []
    req.is_first_context_chunk = is_first_context_chunk
    req.is_last_context_chunk = True
    req.context_chunk_size = 0
    req.lora_task_id = None
    req.is_context_init_state = True
    req.is_generation_in_progress_state = False
    req.is_context_only_request = False
    req.encoder_output_len = None
    req.py_encoder_output_ready_event = None
    req.py_skip_cross_kv_projection = False
    req.py_ctx_sched_since_iter = None
    return req


def _make_encoder_request(request_id: int, encoder_output_len: int) -> Mock:
    req = make_llm_request_mock()
    req.py_ctx_sched_since_iter = None
    req.py_csa2_remote_tail_mode = None
    req.request_id = request_id
    req.py_request_id = request_id
    req.state_value = _ENCODER_INIT
    req.encoder_output_len = encoder_output_len
    req.lora_task_id = None
    req.is_context_init_state = False
    req.is_generation_in_progress_state = False
    req.is_first_context_chunk = True
    return req


def _make_kv_cache_manager(
    *,
    tokens_per_block: int = 64,
    prepare_context_fn=None,
    resize_context_fn=None,
    enable_joint_kv_cache_reuse: bool = False,
    has_cache_tier_below_gpu: bool = True,
) -> Mock:
    mgr = Mock()
    mgr.kv_connector_manager = None
    mgr.tokens_per_block = tokens_per_block
    mgr.block_reuse_policy = BlockReusePolicy.PER_REQUEST
    mgr.enable_partial_reuse = True
    mgr.enable_joint_kv_cache_reuse = enable_joint_kv_cache_reuse
    mgr.enable_block_reuse = False
    mgr.num_extra_kv_tokens = 0
    mgr._spec_recompute_tail = 0
    mgr.is_draft = False
    mgr.context_replay_tokens.side_effect = lambda req: None
    mgr.can_evict = False
    mgr._has_cp_helix = False
    mgr.inforward_snapshot_rows = 0
    mgr.is_vswa = False
    mgr.probe_first_new_block_key.side_effect = lambda req: None
    mgr.can_share_inflight_prefix = False
    mgr.kv_cache_map = _KVCacheMap()
    mgr.prepare_context.side_effect = prepare_context_fn or (lambda req, reuse_limit=None: True)
    mgr.prepare_context_cache.side_effect = lambda req, reuse_limit=None: 0
    mgr.context_reuse_claim_limit.side_effect = lambda req: (
        KVCacheManagerV2.context_reuse_claim_limit(mgr, req)
    )
    mgr.reuse_match_backoff = 0
    mgr.probe_context_reuse.side_effect = lambda req: None
    mgr.resize_context.side_effect = resize_context_fn or (lambda req, n: True)
    mgr.try_allocate_draft_context.side_effect = lambda req, n: True
    mgr.prepare_disagg_gen_init.side_effect = lambda req: True
    mgr.try_allocate_generation.side_effect = lambda req: True
    mgr.admit_mirror.side_effect = lambda req: True
    mgr._resume_and_restore.return_value = True
    mgr.is_request_active.side_effect = lambda req_id: mgr.kv_cache_map[req_id].is_active
    mgr.has_cache_tier_below_gpu = has_cache_tier_below_gpu

    def preempt_request(req):
        mgr.free_resources(req)
        return True

    mgr.preempt_request.side_effect = preempt_request
    mgr.has_pending_preemption.return_value = False
    mgr.flush_deferred_closes.return_value = False
    mgr._max_util_for_resume = 0.95
    mgr.gpu_resume_headroom.side_effect = lambda: KVCacheManagerV2.gpu_resume_headroom(mgr)
    return mgr


def _make_scheduler(
    kv_cache_manager: Mock,
    *,
    max_num_tokens: int = 1024,
    ctx_chunk_config: tuple | None = None,
    draft_kv_cache_manager: Mock | None = None,
    cross_kv_cache_manager: Mock | None = None,
    no_schedule_until_state: LlmRequestState = LlmRequestState.CONTEXT_INIT,
) -> KVCacheV2Scheduler:
    with patch(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.KVCacheManagerV2",
        new=type(kv_cache_manager),
    ):
        kwargs = {}
        if draft_kv_cache_manager is not None:
            kwargs["draft_kv_cache_manager"] = draft_kv_cache_manager
        if cross_kv_cache_manager is not None:
            kwargs["cross_kv_cache_manager"] = cross_kv_cache_manager
        return KVCacheV2Scheduler(
            max_batch_size=100,
            max_num_tokens=max_num_tokens,
            kv_cache_manager=kv_cache_manager,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            ctx_chunk_config=ctx_chunk_config,
            context_scheduling_policy=ContextSchedulingPolicy.FCFS,
            no_schedule_until_state=no_schedule_until_state,
            **kwargs,
        )


def _ids(reqs) -> list[int]:
    return [r.request_id for r in reqs]


def _make_adp_executor(allgather_rows: list[list[int]]) -> PyExecutor:
    executor = object.__new__(PyExecutor)
    executor.max_batch_size = 64
    executor.attention_dp_enable_balance = True
    executor.attention_dp_time_out_iters = 60
    executor.attention_dp_batching_wait_iters = 0
    executor.attention_dp_min_generation_requests = 0
    executor.attention_dp_low_occupancy_timeout_iters = 0
    executor.adp_ctx_waiting_iters_count = 0
    executor.adp_ctx_batching_wait_iters_count = 0
    executor.dist = SimpleNamespace(
        tp_allgather_int64=Mock(return_value=np.array(allgather_rows, dtype=np.int64))
    )
    return executor


class TestFirstChunkGpuHeadroomBackoff:
    """O(1) GPU utilization pre-check and available-watermarked failure-epoch backoff."""

    @staticmethod
    def _stats(total: int, unavailable: int, available: int) -> list[SimpleNamespace]:
        return [SimpleNamespace(total=total, unavailable=unavailable, available=available)]

    def test_first_chunk_skips_prepare_when_gpu_util_exceeds_max_util_for_resume(self):
        mgr = _make_kv_cache_manager(tokens_per_block=64, has_cache_tier_below_gpu=True)
        mgr.get_storage_statistics.return_value = self._stats(100, 96, 4)
        sched = _make_scheduler(mgr, max_num_tokens=1024, ctx_chunk_config=(None, 64))
        sched._DEADLOCK_STALL_ITERS = 6
        req = _make_ctx_request(0, context_remaining_length=256)

        for expected_stalls in range(1, 6):
            out = sched.schedule_request([req], set())
            assert out.context_requests == []
            assert out.failed_requests == []
            assert sched._stalled_schedules == expected_stalls
        assert mgr.prepare_context.call_count == 0
        assert mgr.prepare_context_cache.call_count == 0

        mgr.get_storage_statistics.return_value = self._stats(100, 90, 10)
        out = sched.schedule_request([req], set())
        assert _ids(out.context_requests) == [0]
        assert mgr.prepare_context.call_count == 1
        assert sched._stalled_schedules == 0

        stalled_mgr = _make_kv_cache_manager(tokens_per_block=64, has_cache_tier_below_gpu=True)
        stalled_mgr.get_storage_statistics.return_value = self._stats(100, 96, 4)
        stalled_sched = _make_scheduler(
            stalled_mgr, max_num_tokens=1024, ctx_chunk_config=(None, 64)
        )
        stalled_sched._DEADLOCK_STALL_ITERS = 3
        stalled_req = _make_ctx_request(1, context_remaining_length=256)
        for _ in range(2):
            out = stalled_sched.schedule_request([stalled_req], set())
            assert out.failed_requests == []
        out = stalled_sched.schedule_request([stalled_req], set())
        assert _ids(out.failed_requests) == [1]
        assert stalled_mgr.prepare_context.call_count == 0

    def test_first_chunk_failure_epoch_backoff_and_immediate_retry_on_free_increase(self):
        can_prepare = [False]
        mgr = _make_kv_cache_manager(
            tokens_per_block=64,
            has_cache_tier_below_gpu=True,
            prepare_context_fn=lambda req: can_prepare[0],
        )
        mgr.get_storage_statistics.return_value = self._stats(100, 70, 30)
        sched = _make_scheduler(mgr, max_num_tokens=1024, ctx_chunk_config=(None, 64))
        req = _make_ctx_request(0, context_remaining_length=256)

        out = sched.schedule_request([req], set())
        assert out.context_requests == []
        assert mgr.prepare_context.call_count == 1
        assert 0 in sched._ctx_admission_blocked
        assert req.set_prepopulated_prompt_len.call_count == 1

        for avail in (30, 30, 28, 28):
            mgr.get_storage_statistics.return_value = self._stats(100, 100 - avail, avail)
            out = sched.schedule_request([req], set())
            assert out.context_requests == []
        assert mgr.prepare_context.call_count == 1

        can_prepare[0] = True
        mgr.get_storage_statistics.return_value = self._stats(100, 69, 31)
        out = sched.schedule_request([req], set())
        assert _ids(out.context_requests) == [0]
        assert mgr.prepare_context.call_count == 2
        assert 0 not in sched._ctx_admission_blocked

    def test_first_chunk_backoff_safety_refresh_after_retry_interval(self):
        mgr = _make_kv_cache_manager(
            tokens_per_block=64,
            has_cache_tier_below_gpu=True,
            prepare_context_fn=lambda req: False,
        )
        mgr.get_storage_statistics.return_value = self._stats(100, 70, 30)
        sched = _make_scheduler(mgr, max_num_tokens=1024, ctx_chunk_config=(None, 64))
        sched._DEADLOCK_STALL_ITERS = sched._CTX_ADMISSION_RETRY_ITERS + 10
        req = _make_ctx_request(0, context_remaining_length=256)

        sched.schedule_request([req], set())
        assert mgr.prepare_context.call_count == 1

        for _ in range(sched._CTX_ADMISSION_RETRY_ITERS - 1):
            sched.schedule_request([req], set())
        assert mgr.prepare_context.call_count == 1

        sched.schedule_request([req], set())
        assert mgr.prepare_context.call_count == 2

    def test_non_first_chunk_and_gpu_only_preemption_never_bypassed(self):
        mgr = _make_kv_cache_manager(tokens_per_block=64, has_cache_tier_below_gpu=True)
        mgr.get_storage_statistics.return_value = self._stats(100, 96, 4)
        sched = _make_scheduler(mgr, max_num_tokens=1024, ctx_chunk_config=(None, 64))
        mid_req = _make_ctx_request(0, context_remaining_length=128, is_first_context_chunk=False)

        out = sched.schedule_request([mid_req], set())
        assert _ids(out.context_requests) == [0]
        assert mgr.prepare_context.call_count == 1

        gpu_only_mgr = _make_kv_cache_manager(
            tokens_per_block=64,
            has_cache_tier_below_gpu=False,
            resize_context_fn=lambda req, n: False,
        )
        gpu_only_mgr.get_storage_statistics.return_value = self._stats(100, 90, 0)
        gpu_only_sched = _make_scheduler(
            gpu_only_mgr, max_num_tokens=1024, ctx_chunk_config=(None, 64)
        )
        blocked_ctx = _make_ctx_request(1, context_remaining_length=256)
        victim_ctx = _make_ctx_request(
            2, context_remaining_length=128, is_first_context_chunk=False
        )
        gpu_only_mgr.kv_cache_map[2] = Mock(is_active=True)

        out = gpu_only_sched.schedule_request([blocked_ctx, victim_ctx], set())
        assert gpu_only_mgr.prepare_context.call_count == 1
        assert _ids(out.recompute_paused_requests) == [2]

    def test_blocked_map_pruned_when_request_cancelled_or_completed(self):
        mgr = _make_kv_cache_manager(
            tokens_per_block=64,
            has_cache_tier_below_gpu=True,
            prepare_context_fn=lambda req: False,
        )
        mgr.get_storage_statistics.return_value = self._stats(100, 70, 30)
        sched = _make_scheduler(mgr, max_num_tokens=1024, ctx_chunk_config=(None, 64))
        req = _make_ctx_request(0, context_remaining_length=256)

        sched.schedule_request([req], set())
        assert 0 in sched._ctx_admission_blocked

        sched.schedule_request([], set())
        assert 0 not in sched._ctx_admission_blocked

    def test_joint_draft_headroom_and_zero_avail_guard_and_fallback(self):
        target_mgr = _make_kv_cache_manager(
            tokens_per_block=64, enable_joint_kv_cache_reuse=True, has_cache_tier_below_gpu=True
        )
        draft_mgr = _make_kv_cache_manager(tokens_per_block=64, has_cache_tier_below_gpu=True)
        target_mgr.get_storage_statistics.return_value = self._stats(100, 50, 50)
        draft_mgr.get_storage_statistics.return_value = self._stats(100, 96, 4)
        sched = _make_scheduler(
            target_mgr,
            max_num_tokens=1024,
            ctx_chunk_config=(None, 64),
            draft_kv_cache_manager=draft_mgr,
        )
        req = _make_ctx_request(0, context_remaining_length=256)

        out = sched.schedule_request([req], set())
        assert out.context_requests == []
        assert target_mgr.probe_context_reuse.call_count == 0
        assert draft_mgr.prepare_context_cache.call_count == 0

        draft_mgr.get_storage_statistics.return_value = self._stats(100, 90, 0)
        out = sched.schedule_request([req], set())
        assert out.context_requests == []
        assert draft_mgr.prepare_context_cache.call_count == 0

        draft_mgr.get_storage_statistics.return_value = self._stats(100, 80, 20)
        draft_mgr.prepare_context_cache.side_effect = [None, 0]
        target_mgr.prepare_context_cache.side_effect = [0]
        assert sched.schedule_request([req], set()).context_requests == []
        assert draft_mgr.prepare_context_cache.call_count == 1
        assert sched.schedule_request([req], set()).context_requests == []
        assert draft_mgr.prepare_context_cache.call_count == 1

        draft_mgr.get_storage_statistics.return_value = self._stats(100, 79, 21)
        out = sched.schedule_request([req], set())
        assert _ids(out.context_requests) == [0]
        assert draft_mgr.prepare_context_cache.call_count == 2

        bare_mgr = object.__new__(KVCacheManagerV2)
        can_resume, avail = bare_mgr.gpu_resume_headroom()
        assert can_resume is True and avail > 10**9

    def test_unpaired_gpu_only_draft_gates_can_resume_without_false_avail_skip(self):
        target_mgr = _make_kv_cache_manager(
            tokens_per_block=64, enable_joint_kv_cache_reuse=False, has_cache_tier_below_gpu=True
        )
        draft_mgr = _make_kv_cache_manager(tokens_per_block=64, has_cache_tier_below_gpu=False)
        target_mgr.get_storage_statistics.return_value = self._stats(100, 50, 50)
        draft_mgr.get_storage_statistics.return_value = self._stats(100, 96, 4)
        sched = _make_scheduler(
            target_mgr,
            max_num_tokens=1024,
            ctx_chunk_config=(None, 64),
            draft_kv_cache_manager=draft_mgr,
        )
        assert sched._joint_draft_manager is None
        req = _make_ctx_request(0, context_remaining_length=256)

        # Gate 1 must skip when unpaired SWA draft exceeds max_util_for_resume.
        out = sched.schedule_request([req], set())
        assert out.context_requests == []
        assert target_mgr.prepare_context.call_count == 0
        assert draft_mgr.admit_mirror.call_count == 0

        # Gate 2 must not skip on raw_draft_avail == 0 when draft has no host tier.
        draft_mgr.get_storage_statistics.return_value = self._stats(100, 90, 0)
        out = sched.schedule_request([req], set())
        assert _ids(out.context_requests) == [0]
        assert target_mgr.prepare_context.call_count == 1
        assert draft_mgr.admit_mirror.call_count == 1

        # Gate 3 watermark records sys.maxsize for GPU-only draft and tracks target_avail.
        req2 = _make_ctx_request(1, context_remaining_length=256)
        can_prepare = [False]
        target_mgr.prepare_context.side_effect = lambda r, reuse_limit=None: can_prepare[0]
        target_mgr.get_storage_statistics.return_value = self._stats(100, 70, 30)
        draft_mgr.get_storage_statistics.return_value = self._stats(100, 80, 20)
        assert sched.schedule_request([req2], set()).context_requests == []
        assert sched._ctx_admission_blocked[1][:2] == (30, sys.maxsize)
        assert target_mgr.prepare_context.call_count == 2

        # Increasing GPU-only draft avail alone stays backed off; target avail rise retries.
        draft_mgr.get_storage_statistics.return_value = self._stats(100, 70, 30)
        assert sched.schedule_request([req2], set()).context_requests == []
        assert target_mgr.prepare_context.call_count == 2

        can_prepare[0] = True
        target_mgr.get_storage_statistics.return_value = self._stats(100, 69, 31)
        out = sched.schedule_request([req2], set())
        assert _ids(out.context_requests) == [1]
        assert target_mgr.prepare_context.call_count == 3

    def test_unpaired_tiered_draft_tracks_draft_avail_for_gates_2_and_3(self):
        target_mgr = _make_kv_cache_manager(
            tokens_per_block=64, enable_joint_kv_cache_reuse=False, has_cache_tier_below_gpu=True
        )
        draft_mgr = _make_kv_cache_manager(tokens_per_block=64, has_cache_tier_below_gpu=True)
        target_mgr.get_storage_statistics.return_value = self._stats(100, 50, 50)
        draft_mgr.get_storage_statistics.return_value = self._stats(100, 90, 0)
        sched = _make_scheduler(
            target_mgr,
            max_num_tokens=1024,
            ctx_chunk_config=(None, 64),
            draft_kv_cache_manager=draft_mgr,
        )
        assert sched._joint_draft_manager is None
        req = _make_ctx_request(0, context_remaining_length=256)

        assert sched.schedule_request([req], set()).context_requests == []
        assert target_mgr.prepare_context.call_count == 0

        draft_mgr.get_storage_statistics.return_value = self._stats(100, 80, 20)
        draft_mgr.admit_mirror.side_effect = [False, True]
        assert sched.schedule_request([req], set()).context_requests == []
        assert sched._ctx_admission_blocked[0][:2] == (50, 20)
        assert draft_mgr.admit_mirror.call_count == 1

        assert sched.schedule_request([req], set()).context_requests == []
        assert draft_mgr.admit_mirror.call_count == 1

        draft_mgr.get_storage_statistics.return_value = self._stats(100, 79, 21)
        out = sched.schedule_request([req], set())
        assert _ids(out.context_requests) == [0]
        assert draft_mgr.admit_mirror.call_count == 2

    def test_gpu_resume_headroom_fp32_boundary_parity(self):
        mgr = _make_kv_cache_manager(tokens_per_block=64, has_cache_tier_below_gpu=True)
        mgr._max_util_for_resume = 0.95

        # fp64: 19000001 / 20000001 > 0.95, but C++ fp32 rounds to == float32(0.95) -> can_resume.
        assert 19_000_001 / 20_000_001 > 0.95
        mgr.get_storage_statistics.return_value = self._stats(20_000_001, 19_000_001, 1_000_000)
        assert mgr.gpu_resume_headroom() == (True, 1_000_000)

        # fp64: 31876711 / 33554433 <= 0.95, but C++ fp32 exceeds float32(0.95) -> cannot resume.
        assert 31_876_711 / 33_554_433 <= 0.95
        mgr.get_storage_statistics.return_value = self._stats(33_554_433, 31_876_711, 1_677_722)
        assert mgr.gpu_resume_headroom() == (False, 1_677_722)

        # Multi-pool-group: any group exceeding fp32 threshold disables resume; min avail tracked.
        mgr.get_storage_statistics.return_value = [
            SimpleNamespace(total=20_000_001, unavailable=19_000_001, available=1_000_000),
            SimpleNamespace(total=33_554_433, unavailable=31_876_711, available=500_000),
        ]
        assert mgr.gpu_resume_headroom() == (False, 500_000)

    def test_non_chunked_gpu_resume_headroom_stops_and_prevents_bypass(self):
        mgr = _make_kv_cache_manager(tokens_per_block=64, has_cache_tier_below_gpu=True)
        cross_mgr = _make_kv_cache_manager(tokens_per_block=64, has_cache_tier_below_gpu=False)
        mgr.get_storage_statistics.return_value = self._stats(100, 96, 4)
        sched = _make_scheduler(
            mgr,
            max_num_tokens=1024,
            ctx_chunk_config=None,
            cross_kv_cache_manager=cross_mgr,
            no_schedule_until_state=LlmRequestState.ENCODER_INIT,
        )
        assert not sched.chunking_enabled

        blocked_ctx = _make_ctx_request(0, context_remaining_length=256)
        holding_ctx = _make_ctx_request(1, context_remaining_length=128)
        mgr.kv_cache_map[1] = Mock(is_active=True)
        enc_req = _make_encoder_request(2, encoder_output_len=64)

        budget = BudgetTracker(max_num_tokens=1024, max_num_requests=100)
        action, tokens, chunking = sched._try_schedule_context(
            blocked_ctx, budget, lambda _req: False
        )
        assert (action, tokens, chunking) == (ScheduleAction.STOP, 0, False)
        assert mgr.prepare_context.call_count == 0

        out = sched.schedule_request([blocked_ctx, holding_ctx, enc_req], set())
        assert out.context_requests == []
        assert out.encoder_requests == []
        assert mgr.prepare_context.call_count == 0

        mgr.get_storage_statistics.return_value = self._stats(100, 90, 10)
        out = sched.schedule_request([blocked_ctx, holding_ctx, enc_req], set())
        assert _ids(out.context_requests) == [0, 1]
        assert _ids(out.encoder_requests) == [2]

    def test_non_chunked_failed_admission_skips_backoff_map_and_preserves_fcfs_stop(self):
        mgr = _make_kv_cache_manager(
            tokens_per_block=64,
            has_cache_tier_below_gpu=True,
            prepare_context_fn=lambda req, reuse_limit=None: req.py_request_id != 0,
        )
        cross_mgr = _make_kv_cache_manager(tokens_per_block=64, has_cache_tier_below_gpu=False)
        mgr.get_storage_statistics.return_value = self._stats(100, 70, 30)
        sched = _make_scheduler(
            mgr,
            max_num_tokens=1024,
            ctx_chunk_config=None,
            cross_kv_cache_manager=cross_mgr,
            no_schedule_until_state=LlmRequestState.ENCODER_INIT,
        )
        assert not sched.chunking_enabled

        blocked_ctx = _make_ctx_request(0, context_remaining_length=256)
        holding_ctx = _make_ctx_request(1, context_remaining_length=128)
        mgr.kv_cache_map[1] = Mock(is_active=True)
        enc_req = _make_encoder_request(2, encoder_output_len=64)

        out = sched.schedule_request([blocked_ctx, holding_ctx, enc_req], set())
        assert out.context_requests == []
        assert out.encoder_requests == []
        assert sched._ctx_admission_blocked == {}
        assert mgr.prepare_context.call_count == 1

        out = sched.schedule_request([blocked_ctx, holding_ctx, enc_req], set())
        assert out.context_requests == []
        assert out.encoder_requests == []
        assert sched._ctx_admission_blocked == {}
        assert mgr.prepare_context.call_count == 2

        sched._ctx_admission_blocked[0] = (30, sys.maxsize, sched._sched_iter)
        out = sched.schedule_request([blocked_ctx, holding_ctx, enc_req], set())
        assert out.context_requests == []
        assert out.encoder_requests == []
        assert mgr.prepare_context.call_count == 3

    @pytest.mark.parametrize(
        ("total", "unavailable", "available"),
        [
            (True, 1, 0),
            (False, 0, 0),
            (100, True, 0),
            (100, False, 100),
            (100, 96, False),
            (100, 96, True),
        ],
    )
    def test_gpu_resume_headroom_rejects_bool_stat_fields(self, total, unavailable, available):
        mgr = _make_kv_cache_manager(tokens_per_block=64, has_cache_tier_below_gpu=True)
        mgr.get_storage_statistics.return_value = self._stats(total, unavailable, available)
        assert mgr.gpu_resume_headroom() == (True, sys.maxsize)

    @pytest.mark.parametrize(
        "bad_headroom",
        [(False, True), (False, False), (True, True), (True, False)],
    )
    def test_manager_gpu_resume_headroom_rejects_bool_available(self, bad_headroom):
        mgr = SimpleNamespace(gpu_resume_headroom=lambda: bad_headroom)
        assert KVCacheV2Scheduler._manager_gpu_resume_headroom(mgr) == (True, sys.maxsize)
        assert KVCacheV2Scheduler._manager_gpu_resume_headroom(
            SimpleNamespace(gpu_resume_headroom=lambda: (False, 4))
        ) == (False, 4)
        assert KVCacheV2Scheduler._manager_gpu_resume_headroom(
            SimpleNamespace(gpu_resume_headroom=lambda: (True, 0))
        ) == (True, 0)


class TestAdpBalanceTokenCount:
    """_balance_adp_requests uses O(1) get_num_tokens(0) with legacy-Mock fallback."""

    def test_balance_adp_requests_uses_o1_get_num_tokens_not_get_tokens(self):
        executor = _make_adp_executor([[1, 1, 740_001, 1], [1, 1, 740_001, 1]])
        ctx_req = Mock()
        ctx_req.get_num_tokens.return_value = 740_000
        ctx_req.get_tokens.side_effect = AssertionError("must not materialize token list")
        gen_req = Mock(is_attention_dp_dummy=False)

        balanced = PyExecutor._balance_adp_requests(executor, [ctx_req], [gen_req])

        ctx_req.get_tokens.assert_not_called()
        ctx_req.get_num_tokens.assert_called_once_with(0)
        executor.dist.tp_allgather_int64.assert_called_once_with([1, 1, 740_001, 1])
        assert balanced == [ctx_req]

    @pytest.mark.parametrize("bad_return", [Mock(), True])
    def test_balance_adp_requests_falls_back_to_get_tokens_for_legacy_mock(self, bad_return):
        executor = _make_adp_executor([[1, 1, 5, 1], [1, 1, 5, 1]])
        ctx_req = Mock()
        ctx_req.get_num_tokens.return_value = bad_return
        ctx_req.get_tokens.return_value = [0, 1, 2, 3]
        gen_req = Mock(is_attention_dp_dummy=False)

        balanced = PyExecutor._balance_adp_requests(executor, [ctx_req], [gen_req])

        ctx_req.get_num_tokens.assert_called_once_with(0)
        ctx_req.get_tokens.assert_called_once_with(0)
        executor.dist.tp_allgather_int64.assert_called_once_with([1, 1, 5, 1])
        assert balanced == [ctx_req]
