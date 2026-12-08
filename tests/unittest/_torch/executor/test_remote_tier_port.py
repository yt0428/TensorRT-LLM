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
"""CPU-only unit tests for the KVCM2 Remote Tier port + 4-tier hybrid coexistence."""

from __future__ import annotations

import types
import unittest
from unittest import mock

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    ContextOnboardStatus,
    KVCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler, ScheduleAction
from tensorrt_llm.llmapi.llm_args import (
    CapacitySchedulerPolicy,
    KvCacheConfig,
    RemoteCacheConfig,
    RemoteDonorConfig,
    RemoteExpectedDonorsConfig,
    RemoteFabricTransportConfig,
    RemoteLevelConfig,
    RemoteNixlTransportConfig,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import CACHE_LEVEL1, CacheTier, RemoteMemError


@pytest.mark.cpu_only
class TestRemoteCacheConfigCoexistence(unittest.TestCase):
    def test_3tier_fabric_and_nixl_configs_validate(self):
        cfg_fabric = KvCacheConfig(
            use_kv_cache_manager_v2=True,
            host_cache_size=300 << 30,
            remote_cache_config=RemoteCacheConfig(
                directory="/tmp/kv_rendezvous_test",
                transport=RemoteFabricTransportConfig(
                    kind="fabric",
                    donor_reserve_size=24 << 30,
                    compact_host_memory=True,
                ),
                level=RemoteLevelConfig(
                    size=250 << 30,
                    expected=RemoteExpectedDonorsConfig(
                        num_donors=8,
                        claim_size=2000 << 30,
                    ),
                ),
            ),
        )
        self.assertEqual(cfg_fabric.remote_cache_config.transport.kind, "fabric")
        self.assertEqual(cfg_fabric.remote_cache_config.level.size, 250 << 30)

        cfg_nixl = KvCacheConfig(
            use_kv_cache_manager_v2=True,
            host_cache_size=0,
            remote_cache_config=RemoteCacheConfig(
                directory="/tmp/kv_rendezvous_test",
                transport=RemoteNixlTransportConfig(
                    kind="nixl",
                    ucx_devices="mlx5_30:1",
                    transfer_timeout_s=30.0,
                ),
                donor=RemoteDonorConfig(size=256 << 30),
            ),
        )
        self.assertEqual(cfg_nixl.remote_cache_config.transport.kind, "nixl")
        self.assertEqual(cfg_nixl.remote_cache_config.donor.size, 256 << 30)

    def test_4tier_remote_plus_disk_coexistence_validates(self):
        cfg_4tier = KvCacheConfig(
            use_kv_cache_manager_v2=True,
            host_cache_size=300 << 30,
            disk_cache_size=1024 << 30,
            disk_cache_path="/tmp",
            disk_prefetch_num_reqs=4,
            remote_cache_config=RemoteCacheConfig(
                directory="/tmp/kv_rendezvous_test",
                transport=RemoteFabricTransportConfig(kind="fabric"),
                level=RemoteLevelConfig(size=250 << 30),
            ),
        )
        self.assertEqual(cfg_4tier.disk_cache_size, 1024 << 30)
        self.assertEqual(cfg_4tier.remote_cache_config.level.size, 250 << 30)

    def test_rejects_v1_and_rebalance_and_empty_role(self):
        with self.assertRaisesRegex(ValueError, "donor.*level"):
            RemoteCacheConfig(directory="/tmp/kv_rendezvous_test")

        with self.assertRaisesRegex(ValueError, "use_kv_cache_manager_v2"):
            KvCacheConfig(
                use_kv_cache_manager_v2=False,
                remote_cache_config=RemoteCacheConfig(
                    directory="/tmp/kv_rendezvous_test",
                    donor=RemoteDonorConfig(size=1 << 30),
                ),
            )

        with self.assertRaisesRegex(ValueError, "enable_kv_pool_rebalance"):
            KvCacheConfig(
                use_kv_cache_manager_v2=True,
                enable_kv_pool_rebalance=True,
                remote_cache_config=RemoteCacheConfig(
                    directory="/tmp/kv_rendezvous_test",
                    level=RemoteLevelConfig(size=1 << 30),
                ),
            )


@pytest.mark.cpu_only
class TestRemoteTierRuntimeHelpers(unittest.TestCase):
    def test_durable_tier_below_gpu_for_3tier_and_4tier(self):
        mgr = object.__new__(KVCacheManagerV2)
        mgr._can_evict = True
        mgr._only_remote_below_gpu = False
        mgr.impl = types.SimpleNamespace(
            cache_tier_list=[
                CacheTier.GPU_MEM,
                CacheTier.HOST_MEM,
                CacheTier.REMOTE,
                CacheTier.DISK,
            ],
            any_remote_level_failed=True,
        )
        self.assertTrue(mgr.has_remote_cache_level)
        self.assertTrue(mgr.has_cache_tier_below_gpu)
        self.assertTrue(mgr.can_evict)

        mgr_remote_only = object.__new__(KVCacheManagerV2)
        mgr_remote_only._can_evict = True
        mgr_remote_only._only_remote_below_gpu = True
        mgr_remote_only.impl = types.SimpleNamespace(
            cache_tier_list=[CacheTier.GPU_MEM, CacheTier.REMOTE],
            any_remote_level_failed=False,
        )
        self.assertTrue(mgr_remote_only.can_evict)
        mgr_remote_only.impl.any_remote_level_failed = True
        self.assertFalse(mgr_remote_only.can_evict)
        self.assertFalse(mgr_remote_only.has_cache_tier_below_gpu)

    def test_onboard_catches_remote_mem_error_and_closes_transient_cache(self):
        mgr = object.__new__(KVCacheManagerV2)
        mgr.enable_block_reuse = True
        mgr._context_onboards = {}
        mgr._ready_context_onboards = {}
        mgr._iter_onboard_failures = 0
        mgr._context_reuse_tokens = lambda req: [1, 2, 3, 4]
        mgr._derive_reuse_salt = lambda salt: 0

        transient = mock.MagicMock()
        transient.prefetch.side_effect = RemoteMemError("donor disconnected")
        mgr.impl = mock.MagicMock()
        mgr.impl.create_kv_cache.return_value = transient

        req = types.SimpleNamespace(py_request_id=7, lora_task_id=None, cache_salt=None)
        status = mgr.try_start_context_onboard(req)
        self.assertEqual(status, ContextOnboardStatus.NO_DISK_WORK)
        transient.prefetch.assert_called_once_with(CACHE_LEVEL1)
        transient.close.assert_called_once()
        self.assertEqual(mgr._iter_onboard_failures, 1)

    def test_scheduler_remote_mem_error_recovery_dep_vs_lockstep(self):
        mgr = object.__new__(KVCacheManagerV2)
        mgr.tokens_per_block = 32
        mgr.enable_block_reuse = True
        mgr.enable_joint_kv_cache_reuse = False
        mgr._has_cp_helix = False
        mgr.impl = types.SimpleNamespace(
            cache_tier_list=[CacheTier.GPU_MEM, CacheTier.HOST_MEM, CacheTier.REMOTE],
            any_remote_level_failed=False,
        )
        mgr.block_reuse_policy = None

        sched_dep = KVCacheV2Scheduler(
            max_batch_size=8,
            max_num_tokens=1024,
            kv_cache_manager=mgr,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            enable_prefix_aware_scheduling=False,
            recover_lost_kv_per_rank=True,
        )
        req = types.SimpleNamespace(py_request_id=42)
        sched_dep._is_started_request = lambda r: False
        sched_dep.release_context_admission = mock.MagicMock()
        sched_dep._lost_kv_error = RemoteMemError("remote read timed out")
        action = sched_dep._on_lost_kv_cache(req, set(), [])
        self.assertEqual(action, ScheduleAction.SKIP)
        sched_dep.release_context_admission.assert_called_once_with(req)

        sched_lockstep = KVCacheV2Scheduler(
            max_batch_size=8,
            max_num_tokens=1024,
            kv_cache_manager=mgr,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            enable_prefix_aware_scheduling=False,
            recover_lost_kv_per_rank=False,
        )
        mgr.impl.any_remote_level_failed = True
        with self.assertRaises(RemoteMemError):
            sched_lockstep._raise_if_lockstep_remote_level_failed()

    def test_prefetch_onboards_remote_and_disk_requests_in_4tier(self):
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

        req_remote_only = types.SimpleNamespace(
            py_request_id=101,
            is_first_context_chunk=True,
            is_dummy=False,
            is_disagg_generation_init_state=False,
            py_kv_onboard_pending=False,
        )
        req_disk = types.SimpleNamespace(
            py_request_id=102,
            is_first_context_chunk=True,
            is_dummy=False,
            is_disagg_generation_init_state=False,
            py_kv_onboard_pending=False,
        )

        started: list[int] = []
        kv_mgr = mock.MagicMock()
        kv_mgr.enable_block_reuse = True
        kv_mgr.disk_prefetch_num_reqs = 4
        kv_mgr.can_gate_context_onboards = True
        kv_mgr.kv_cache_map = {}
        kv_mgr.num_context_onboards = 0
        kv_mgr.context_onboard_byte_budget = 0
        kv_mgr.inflight_and_ready_onboard_bytes = 0
        kv_mgr.poll_context_onboards.return_value = []
        kv_mgr.refresh_ready_context_onboards.return_value = ([], [])
        kv_mgr.is_context_onboard_inflight.return_value = False
        kv_mgr.is_context_onboard_ready.return_value = False
        kv_mgr.is_context_onboard_bypassed.return_value = False
        kv_mgr.has_remote_cache_level.return_value = True
        kv_mgr.has_disk_prefix_to_onboard.return_value = True

        def _fake_try_start(req):
            started.append(req.py_request_id)
            return ContextOnboardStatus.STARTED

        kv_mgr.try_start_context_onboard.side_effect = _fake_try_start

        executor = object.__new__(PyExecutor)
        executor._is_kv_manager_v2 = True
        executor.kv_cache_manager = kv_mgr
        executor.active_requests = [req_remote_only, req_disk]
        executor.scheduler = None

        PyExecutor._prefetch_for_context_requests(executor)

        self.assertEqual(started, [101, 102])
        self.assertTrue(req_remote_only.py_kv_onboard_pending)
        self.assertTrue(req_disk.py_kv_onboard_pending)

    def test_try_start_context_onboard_pins_fast_remote_hit_in_ready_cache(self):
        from tensorrt_llm.runtime.kv_cache_manager_v2 import DiskIoStatus

        mgr = object.__new__(KVCacheManagerV2)
        mgr.enable_block_reuse = True
        mgr._disk_tier_enabled = True
        mgr.disk_prefetch_num_reqs = 4
        mgr._context_onboards = {}
        mgr._ready_context_onboards = {}
        mgr._iter_onboard_failures = 0
        mgr._context_reuse_tokens = lambda req: [1, 2, 3, 4]
        mgr._derive_reuse_salt = lambda salt: 0
        mgr._estimate_onboard_bytes = lambda req, kv_cache: 4096

        transient = mock.MagicMock()
        transient.cached_tokens_by_level = [0, 0, 128, 0]
        transient.prefetch.return_value = True
        transient.poll_disk_reads.return_value = DiskIoStatus.OK
        mgr.impl = mock.MagicMock()
        mgr.impl.cache_tier_list = [
            CacheTier.GPU_MEM,
            CacheTier.HOST_MEM,
            CacheTier.REMOTE,
            CacheTier.DISK,
        ]
        mgr.impl.create_kv_cache.return_value = transient

        req = types.SimpleNamespace(py_request_id=77, lora_task_id=None, cache_salt=None)
        status = mgr.try_start_context_onboard(req)
        self.assertEqual(status, ContextOnboardStatus.NO_DISK_WORK)
        self.assertIn(77, mgr._ready_context_onboards)
        transient.close.assert_not_called()

    def test_has_disk_prefix_to_onboard_uses_cold_prefix_in_4tier(self):
        mgr = object.__new__(KVCacheManagerV2)
        mgr.enable_block_reuse = True
        mgr._disk_tier_enabled = True
        mgr._context_onboards = {}
        mgr._context_reuse_tokens = lambda req: [1, 2, 3, 4]
        mgr._derive_reuse_salt = lambda salt: 0
        mgr.impl = mock.MagicMock()
        mgr.impl.cache_tier_list = [
            CacheTier.GPU_MEM,
            CacheTier.HOST_MEM,
            CacheTier.REMOTE,
            CacheTier.DISK,
        ]
        mgr.impl.has_cold_resident_prefix.return_value = True
        mgr.impl.has_disk_resident_prefix.return_value = False

        req = types.SimpleNamespace(py_request_id=88, lora_task_id=None, cache_salt=None)
        self.assertTrue(mgr.has_disk_prefix_to_onboard(req))
        mgr.impl.has_cold_resident_prefix.assert_called_once()
        mgr.impl.has_disk_resident_prefix.assert_not_called()
