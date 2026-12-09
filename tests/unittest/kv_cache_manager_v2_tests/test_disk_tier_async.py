# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Live GPU tests for Track 1/3 async DiskIoChannel / DiskIoEngine KVCM2 Disk Tier."""

from __future__ import annotations

import errno
import tempfile
import unittest
from typing import cast

import pytest

from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    GPU_LEVEL,
    AttentionLayerConfig,
    BufferConfig,
    CacheLevel,
    CudaStream,
    DataRole,
    DiskCacheTierConfig,
    DiskIoStatus,
    GpuCacheTierConfig,
    HostCacheTierConfig,
    KVCacheManager,
    KVCacheManagerConfig,
    LayerId,
    TokenIdExt,
    _introspection,
)
from cuda_test_utils import TemporaryCudaStream


class TestDiskTierAsync(unittest.TestCase):
    """Disk tier transfers through DiskIoChannel: async prefetch, faults, host reserve, and retained copies."""

    HOST_LEVEL = CacheLevel(1)
    DISK_LEVEL = CacheLevel(2)
    TOKENS_PER_BLOCK = 4

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="kvcm2_disk_async_")
        self._next_tok = 100
        cfg = KVCacheManagerConfig(
            tokens_per_block=self.TOKENS_PER_BLOCK,
            cache_tiers=[
                GpuCacheTierConfig(quota=8 << 20),
                HostCacheTierConfig(quota=8 << 20),
                DiskCacheTierConfig(
                    quota=64 << 20,
                    path=self._tmpdir.name,
                    num_io_threads=8,
                    keep_copy_after_restore=True,
                    write_through=False,
                    direct_io=True,
                    host_reserve_fraction=0.1,
                ),
            ],
            layers=[
                AttentionLayerConfig(
                    layer_id=LayerId(0),
                    buffers=[
                        BufferConfig(role=DataRole("key"), size=1024),
                        BufferConfig(role=DataRole("value"), size=1024),
                    ],
                ),
                AttentionLayerConfig(
                    layer_id=LayerId(1),
                    buffers=[
                        BufferConfig(role=DataRole("key"), size=1024),
                        BufferConfig(role=DataRole("value"), size=1024),
                    ],
                ),
            ],
        )
        self.manager = KVCacheManager(cfg)

    def tearDown(self) -> None:
        self.manager.shutdown()
        self._tmpdir.cleanup()

    def next_token(self) -> int:
        self._next_tok += 1
        return self._next_tok

    def _commit(self, stream: CudaStream, tokens: list[TokenIdExt]) -> None:
        kv_cache = self.manager.create_kv_cache()
        try:
            self.assertTrue(kv_cache.resume(stream))
            self.assertTrue(kv_cache.resize(len(tokens), len(tokens)))
            kv_cache.commit(tokens)
            kv_cache.stop_committing()
        finally:
            kv_cache.close()

    def _push_prefix_to_disk(self, stream: CudaStream, prompt: list[TokenIdExt]) -> None:
        self._commit(stream, prompt)
        for _ in range(64):
            probe = self.manager.create_kv_cache(input_tokens=prompt)
            counts, _ = _introspection.active_page_stats(probe)
            probe.close()
            if (
                counts[GPU_LEVEL] == 0
                and counts[self.HOST_LEVEL] == 0
                and counts[self.DISK_LEVEL] > 0
            ):
                return
            filler = [self.next_token() for _ in range(1024 * self.TOKENS_PER_BLOCK)]
            self._commit(stream, filler)
        self.fail("the prefix never reached the disk tier")

    def test_config_validation_and_async_fields(self) -> None:
        config = DiskCacheTierConfig(
            quota=1 << 20,
            path="/tmp",
            num_io_threads=8,
            keep_copy_after_restore=True,
        )
        self.assertTrue(config.direct_io)
        self.assertEqual(config.num_io_threads, 8)
        self.assertAlmostEqual(config.host_reserve_fraction, 0.1)
        self.assertEqual(config.max_pending_write_bytes, 8 << 30)
        self.assertTrue(config.keep_copy_after_restore)
        self.assertAlmostEqual(config.protected_copy_fraction, 1.0)
        config.validate()
        for bad in (-0.1, 1.0, float("nan")):
            config.host_reserve_fraction = bad
            with self.assertRaises(ValueError):
                config.validate()

    def test_prefetch_is_polled_until_reads_land(self) -> None:
        prompt = [self.next_token() for _ in range(64)]
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            self._push_prefix_to_disk(stream, prompt)
            self.assertTrue(self.manager.has_disk_resident_prefix(input_tokens=prompt))
            reader = self.manager.create_kv_cache(input_tokens=prompt)
            try:
                num_reused = reader.num_committed_tokens
                self.assertGreater(num_reused, 0)
                self.assertTrue(reader.prefetch(self.HOST_LEVEL))
                self.assertNotEqual(reader.poll_disk_reads(), DiskIoStatus.FAILED)
                self.assertEqual(reader.poll_disk_reads(wait=True), DiskIoStatus.OK)
                counts, _ = _introspection.active_page_stats(reader)
                self.assertEqual(counts[self.DISK_LEVEL], 0)
                self.assertTrue(reader.resume(stream))
                self.assertEqual(reader.num_committed_tokens, num_reused)
            finally:
                reader.close()
        s.take_finish_event()
        stats = self.manager.get_and_reset_disk_io_stats()
        self.assertGreater(stats.write_bytes, 0)
        self.assertGreater(stats.read_bytes, 0)
        self.assertEqual(stats.read_errors + stats.write_errors, 0)
        self.assertEqual(stats.failed_pages, 0)
        self.assertIsInstance(stats.stream_mem_ops, bool)
        self.assertEqual(self.manager.get_and_reset_disk_io_stats().read_bytes, 0)

    def test_failed_read_drops_blocks_from_reuse(self) -> None:
        prompt = [self.next_token() for _ in range(64)]
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            self._push_prefix_to_disk(stream, prompt)
            _introspection.inject_disk_io_faults(self.manager, True, 1 << 20, errno.EIO)
            reader = self.manager.create_kv_cache(input_tokens=prompt)
            try:
                self.assertGreater(reader.num_committed_tokens, 0)
                self.assertTrue(reader.prefetch(self.HOST_LEVEL))
                self.assertEqual(reader.poll_disk_reads(wait=True), DiskIoStatus.FAILED)
            finally:
                reader.close()
            _introspection.inject_disk_io_faults(self.manager, True, 0, 0)
            fresh = self.manager.create_kv_cache(input_tokens=prompt)
            try:
                self.assertEqual(fresh.num_committed_tokens, 0)
            finally:
                fresh.close()
        s.take_finish_event()
        stats = self.manager.get_and_reset_disk_io_stats()
        self.assertGreater(stats.failed_pages, 0)
        self.assertGreater(stats.read_errors, 0)

    def test_maintain_host_reserve_keeps_reuse_intact(self) -> None:
        prompt = [self.next_token() for _ in range(64)]
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            self._commit(stream, prompt)
            for _ in range(3):
                self._commit(
                    stream, [self.next_token() for _ in range(1024 * self.TOKENS_PER_BLOCK)]
                )
            self.manager.maintain_host_reserve()
            probe = self.manager.create_kv_cache(input_tokens=prompt)
            try:
                self.assertGreater(probe.num_committed_tokens, 0)
                self.assertEqual(probe.poll_disk_reads(wait=True), DiskIoStatus.OK)
            finally:
                probe.close()
        s.take_finish_event()

    def test_keep_copy_after_restore_skips_rewrite_and_tracks_counters(self) -> None:
        prompt = [self.next_token() for _ in range(64)]
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            self._push_prefix_to_disk(stream, prompt)
            self.assertTrue(self.manager.has_disk_resident_prefix(input_tokens=prompt))
            reader = self.manager.create_kv_cache(input_tokens=prompt)
            try:
                self.assertTrue(reader.prefetch(self.HOST_LEVEL))
                self.assertEqual(reader.poll_disk_reads(wait=True), DiskIoStatus.OK)
                self.assertFalse(self.manager.has_disk_resident_prefix(input_tokens=prompt))
                disk_stats = self.manager.get_storage_statistics(self.DISK_LEVEL)
                retained = sum(stat.retained_copies for stat in disk_stats)
                self.assertGreater(retained, 0)
                self.assertTrue(reader.resume(stream))
            finally:
                reader.close()
            counters = _introspection.disk_copy_counters(self.manager)
            self.assertGreater(counters["retained"], 0)
            for _ in range(64):
                probe = self.manager.create_kv_cache(input_tokens=prompt)
                counts, _ = _introspection.active_page_stats(probe)
                probe.close()
                if counts[GPU_LEVEL] == 0 and counts[self.HOST_LEVEL] == 0:
                    break
                filler = [self.next_token() for _ in range(1024 * self.TOKENS_PER_BLOCK)]
                self._commit(stream, filler)
            after = _introspection.disk_copy_counters(self.manager)
            self.assertGreater(after["reused"], counters["reused"])
        s.take_finish_event()


if __name__ == "__main__":
    unittest.main()
