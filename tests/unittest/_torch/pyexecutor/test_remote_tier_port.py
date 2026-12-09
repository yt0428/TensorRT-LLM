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
"""CPU-only unit tests for 4-tier KVCM2 Remote Tier + 3P1D GEN0 sparse/donor coexistence + 12:8 rendezvous."""

from __future__ import annotations

import math
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    ContextOnboardStatus,
    HostMemoryLimits,
    KVCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.remote_donor import (
    check_remote_capacity,
    scan_donors,
)
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler, ScheduleAction
from tensorrt_llm.llmapi.llm_args import (
    REMOTE_CACHE_CHUNK_BYTES,
    CapacitySchedulerPolicy,
    KvCacheConfig,
    RemoteCacheConfig,
    RemoteDonorConfig,
    RemoteExpectedDonorsConfig,
    RemoteFabricTransportConfig,
    RemoteLevelConfig,
    RemoteNixlTransportConfig,
    SparseKvCacheOffloadConfig,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import CACHE_LEVEL1, CacheTier, RemoteMemError

_GIB = 1 << 30
_ML4_COLD_PAGE_BYTES = 1_511_424


def _chunks_claimed_per_client(level_size_bytes: int, page_bytes: int = _ML4_COLD_PAGE_BYTES) -> int:
    """Exact mirror of StorageManager + RemoteRange::reserve() chunk claiming for 1 cold pool group."""
    num_slots = level_size_bytes // page_bytes
    slots_per_chunk = REMOTE_CACHE_CHUNK_BYTES // page_bytes
    return math.ceil(num_slots / slots_per_chunk)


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
            host_cache_size=268 << 30,
            disk_cache_size=1024 << 30,
            disk_cache_path="/tmp",
            disk_prefetch_num_reqs=4,
            remote_cache_config=RemoteCacheConfig(
                directory="/tmp/kv_rendezvous_test",
                transport=RemoteFabricTransportConfig(kind="fabric"),
                level=RemoteLevelConfig(
                    size=60 << 30,
                    expected=RemoteExpectedDonorsConfig(
                        num_donors=8,
                        claim_size=12 * 61 << 30,
                    ),
                ),
            ),
        )
        self.assertEqual(cfg_4tier.disk_cache_size, 1024 << 30)
        self.assertEqual(cfg_4tier.remote_cache_config.level.size, 60 << 30)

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
        mgr.can_share_inflight_prefix = False
        mgr.max_beam_width = 1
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

    def test_prefetch_fires_ungated_remote_warmup_hint_in_4tier(self):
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

        called: list[int] = []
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
        kv_mgr.has_remote_cache_level = True
        kv_mgr.has_disk_prefix_to_onboard.side_effect = lambda req: req.py_request_id == 102

        def _fake_try_start(req):
            called.append(req.py_request_id)
            if req.py_request_id == 101:
                return ContextOnboardStatus.NO_DISK_WORK
            return ContextOnboardStatus.STARTED

        kv_mgr.try_start_context_onboard.side_effect = _fake_try_start

        executor = object.__new__(PyExecutor)
        executor._is_kv_manager_v2 = True
        executor.kv_cache_manager = kv_mgr
        executor.active_requests = [req_remote_only, req_disk]
        executor.scheduler = None

        PyExecutor._prefetch_for_context_requests(executor)

        self.assertEqual(called, [101, 102])
        self.assertFalse(req_remote_only.py_kv_onboard_pending)
        self.assertTrue(req_disk.py_kv_onboard_pending)
        self.assertIn(101, executor._host_verified_at)

    def test_has_disk_prefix_to_onboard_stays_disk_only_in_4tier(self):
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
        self.assertFalse(mgr.has_disk_prefix_to_onboard(req))
        mgr.impl.has_disk_resident_prefix.assert_called_once()
        mgr.impl.has_cold_resident_prefix.assert_not_called()


@pytest.mark.cpu_only
class Test3P1DGenCoexistenceAnd12To8Rendezvous(unittest.TestCase):
    def test_gen0_early_donor_not_double_counted_under_ts3_ts4b_1258gib_cap(self):
        """TS3/TS4B RealMemory=1,257.95 GiB/node: early_donor resident before KVCacheManagerV2 init."""
        mapping = Mapping(world_size=1, rank=0)
        dspark_spec = types.SimpleNamespace(
            spec_dec_mode=types.SimpleNamespace(is_dspark=lambda: True),
            max_draft_len=3,
        )
        gen_kv_96 = KvCacheConfig(
            use_kv_cache_manager_v2=True,
            host_cache_size=16 * _GIB,
            remote_cache_config=RemoteCacheConfig(
                directory="/tmp/kv_rendezvous_3p1d_test",
                transport=RemoteFabricTransportConfig(
                    kind="fabric",
                    donor_reserve_size=24 * _GIB,
                    compact_host_memory=True,
                ),
                donor=RemoteDonorConfig(size=96 * _GIB),
            ),
        )
        offload_128 = SparseKvCacheOffloadConfig(
            gpu_cache_factor=1.5,
            host_history_size=128 * _GIB,
        )

        # Case 1: early_donor already allocated 4 x 96 GiB = 384 GiB on TS4B node (1,148 - 384 = 764 GiB avail).
        post_donor_limits = HostMemoryLimits(
            local_ranks=4,
            mem_available=764 * _GIB,
            memlock_limit=float("inf"),
        )
        fake_donor = mock.MagicMock()
        with mock.patch(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.get_host_memory_limits",
            return_value=post_donor_limits,
        ):
            # Must pass when remote_donor is already started (128 + 16 = 144 <= 191 GiB rank_share).
            KVCacheManagerV2._check_sparse_kv_offload_config(
                offload_128,
                gen_kv_96,
                mapping,
                spec_config=dspark_spec,
                remote_donor=fake_donor,
            )
            fake_donor.wait_started.assert_called_once()

            # Without remote_donor, 128 + 16 + 96 = 240 > 191 GiB would be rejected.
            with self.assertRaisesRegex(ValueError, "exceeds this rank's"):
                KVCacheManagerV2._check_sparse_kv_offload_config(
                    offload_128,
                    gen_kv_96,
                    mapping,
                    spec_config=dspark_spec,
                    remote_donor=None,
                )

            # Even with remote_donor started, genuinely oversized host_history (180 + 16 = 196 > 191) fails.
            with self.assertRaisesRegex(ValueError, "exceeds this rank's"):
                KVCacheManagerV2._check_sparse_kv_offload_config(
                    SparseKvCacheOffloadConfig(gpu_cache_factor=1.5, host_history_size=180 * _GIB),
                    gen_kv_96,
                    mapping,
                    spec_config=dspark_spec,
                    remote_donor=fake_donor,
                )

        # Case 2: RLIMIT_MEMLOCK is a total ceiling, so total_pinned (128 + 16 + 96 = 240) still enforces it.
        tight_memlock_limits = HostMemoryLimits(
            local_ranks=4,
            mem_available=764 * _GIB,
            memlock_limit=220 * _GIB,
        )
        with mock.patch(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.get_host_memory_limits",
            return_value=tight_memlock_limits,
        ):
            with self.assertRaisesRegex(ValueError, "RLIMIT_MEMLOCK"):
                KVCacheManagerV2._check_sparse_kv_offload_config(
                    offload_128,
                    gen_kv_96,
                    mapping,
                    spec_config=dspark_spec,
                    remote_donor=fake_donor,
                )

        # Case 3: Pre-donation path (TRTLLM_SKIP_KV_CACHE_ESTIMATION=1 -> remote_donor=None) sees full 1,148 GiB.
        pre_donor_limits = HostMemoryLimits(
            local_ranks=4,
            mem_available=1148 * _GIB,
            memlock_limit=float("inf"),
        )
        with mock.patch(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.get_host_memory_limits",
            return_value=pre_donor_limits,
        ):
            # 128 + 16 + 96 = 240 <= 287 GiB passes; 128 + 16 + 160 = 304 > 287 GiB fails.
            KVCacheManagerV2._check_sparse_kv_offload_config(
                offload_128,
                gen_kv_96,
                mapping,
                spec_config=dspark_spec,
                remote_donor=None,
            )
            gen_kv_oversub = KvCacheConfig(
                use_kv_cache_manager_v2=True,
                host_cache_size=16 * _GIB,
                remote_cache_config=RemoteCacheConfig(
                    directory="/tmp/kv_rendezvous_3p1d_test",
                    transport=RemoteFabricTransportConfig(kind="fabric"),
                    donor=RemoteDonorConfig(size=160 * _GIB),
                ),
            )
            with self.assertRaisesRegex(ValueError, "exceeds this rank's"):
                KVCacheManagerV2._check_sparse_kv_offload_config(
                    offload_128,
                    gen_kv_oversub,
                    mapping,
                    spec_config=dspark_spec,
                    remote_donor=None,
                )

    def test_gen0_simultaneous_host_mem_and_remote_donor_tier_properties(self):
        """GEN0 with HOST_MEM (16 GiB) + sparse offload + donor keeps durable tier without a remote level."""
        mgr = object.__new__(KVCacheManagerV2)
        mgr._can_evict = True
        mgr._only_remote_below_gpu = False
        mgr._remote_donor = mock.MagicMock()
        mgr.impl = types.SimpleNamespace(
            cache_tier_list=[CacheTier.GPU_MEM, CacheTier.HOST_MEM],
            any_remote_level_failed=False,
        )
        self.assertTrue(mgr._has_durable_tier_below_gpu)
        self.assertTrue(mgr.has_cache_tier_below_gpu)
        self.assertFalse(mgr.has_remote_cache_level)
        self.assertIsNotNone(mgr.remote_donor)

    def test_asymmetric_12_clients_8_donors_chunk_rounding_and_capacity(self):
        """Verify 12 CTX clients : 8 GEN0 donors ML4 non-power-of-two chunk rounding and check_remote_capacity."""
        # ML4 cold page = 1,511,424 B -> 710 slots per 1 GiB chunk -> L GiB level claims L + 1 chunks.
        self.assertEqual(REMOTE_CACHE_CHUNK_BYTES // _ML4_COLD_PAGE_BYTES, 710)
        self.assertEqual(_chunks_claimed_per_client(60 * _GIB), 61)
        self.assertEqual(_chunks_claimed_per_client(56 * _GIB), 57)
        self.assertEqual(_chunks_claimed_per_client(64 * _GIB), 65)

        # Primary 3P1D split: 8 x 96 GiB = 768 chunks >= 12 x 61 = 732 chunks (36 chunks real slack).
        self.assertLessEqual(12 * _chunks_claimed_per_client(60 * _GIB), 8 * 96)
        self.assertEqual(8 * 96 - 12 * _chunks_claimed_per_client(60 * _GIB), 36)
        # Conservative fallback: 8 x 88 GiB = 704 chunks >= 12 x 57 = 684 chunks (20 chunks real slack).
        self.assertLessEqual(12 * _chunks_claimed_per_client(56 * _GIB), 8 * 88)
        self.assertEqual(8 * 88 - 12 * _chunks_claimed_per_client(56 * _GIB), 20)
        # Naive 12 x 64 GiB against 8 x 96 GiB would need 12 x 65 = 780 > 768 chunks and fail!
        self.assertGreater(12 * _chunks_claimed_per_client(64 * _GIB), 8 * 96)

        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td)
            for idx in range(8):
                name = f"gen0-rank{idx}"
                meta = "\n".join(
                    [
                        "version 1",
                        f"name {name}",
                        f"host gen-node-{idx // 4}",
                        f"pid {1000 + idx}",
                        f"chunk_bytes {REMOTE_CACHE_CHUNK_BYTES}",
                        "transport fabric",
                        f"numa {idx % 2}",
                        f"numa_chunks {idx % 2}:96",
                        f"segment 0 {96 * _GIB}",
                        "",
                    ]
                )
                (rdir / f"donor.{name}.meta").write_text(meta)
                (rdir / f"donor.{name}.ready").write_text("")

            published, failed = scan_donors(str(rdir))
            self.assertEqual(len(published), 8)
            self.assertEqual(len(failed), 0)
            self.assertEqual(sum(p["offered_bytes"] for p in published), 768 * _GIB)

            # 12 CTX ranks claiming 61 GiB/rank (732 GiB actual chunks) passes cleanly.
            res = check_remote_capacity(
                str(rdir),
                num_donors=8,
                need_bytes=12 * 61 * _GIB,
                transport="fabric",
                timeout_s=1.0,
                poll_s=0.01,
            )
            self.assertEqual(res["offered_bytes"], 768 * _GIB)
            self.assertEqual(res["need_bytes"], 732 * _GIB)

            # Demanding naive 12 x 65 = 780 GiB fails fast once all 8 donors have reported.
            with self.assertRaisesRegex(RuntimeError, "capacity check failed"):
                check_remote_capacity(
                    str(rdir),
                    num_donors=8,
                    need_bytes=12 * 65 * _GIB,
                    transport="fabric",
                    timeout_s=1.0,
                    poll_s=0.01,
                )

            # If 1 donor fails (leaving 7 x 96 = 672 GiB < 732 GiB), capacity check fails fast.
            (rdir / "donor.gen0-rank7.ready").unlink()
            (rdir / "donor.gen0-rank7.failed").write_text(
                "version 1\nname gen0-rank7\nhost gen-node-1\ntransport fabric\n"
                f"planned_bytes {96 * _GIB}\nerror RuntimeError('simulated OOM')\n"
            )
            with self.assertRaisesRegex(RuntimeError, "1 failed.*simulated OOM"):
                check_remote_capacity(
                    str(rdir),
                    num_donors=8,
                    need_bytes=12 * 61 * _GIB,
                    transport="fabric",
                    timeout_s=1.0,
                    poll_s=0.01,
                )
