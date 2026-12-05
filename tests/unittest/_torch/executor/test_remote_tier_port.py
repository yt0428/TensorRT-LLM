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
