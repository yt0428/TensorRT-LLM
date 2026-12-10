/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "kv_cache_manager_v2/common.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

//! 128-bit external KV connector content key hash (matches Mooncake blake2b-128).
using ExternalKeyHash = std::array<uint8_t, 16>;

//! Metadata describing one cold host page copied into ExternalEvictionRing.
struct EvictedPageEntry
{
    uint32_t slotIndex{0};
    int32_t layerGroupId{0};
    uint64_t payloadBytes{0};
    ExternalKeyHash keyHash{};
};

//! Runtime counters and NUMA placement diagnostics for ExternalEvictionRing.
struct ExternalEvictionStats
{
    uint64_t enqueuedPages{0};
    uint64_t enqueuedBytes{0};
    uint64_t droppedFullPages{0};
    uint64_t skippedUntaggedPages{0};
    uint64_t reserveEvictedPages{0};
    uint64_t backpressureWaits{0};
    uint64_t backpressureWaitUs{0};
    uint32_t capacitySlots{0};
    uint32_t freeSlots{0};
    int32_t gpuNumaNode{-1};
    int32_t actualNumaNode{-1};
    bool pinned{false};
};

//! Bounded GPU-NUMA-local pinned host ring buffer for non-blocking Host L1 -> external store offload.
//!
//! Producer (StorageManager on Host L1 eviction) acquires a free slot (optionally waiting up to
//! `enqueueTimeoutMs` for a consumer to release slots on rare burst spillover), copies the
//! contiguous cold Host page into the slot, and publishes an EvictedPageEntry. If the ring remains
//! full past the bounded timeout, the producer drops the offload so Host eviction never deadlocks.
//! Consumers (Mooncake background threads) pop batches (releasing the Python GIL while waiting),
//! transfer directly from the single registered pinned buffer, and return slots via releaseSlots().
class ExternalEvictionRing
{
public:
    ExternalEvictionRing(size_t payloadBytes, uint32_t numSlots, bool allowRemoteNumaFallback = true,
        uint32_t enqueueTimeoutMs = 150);
    ~ExternalEvictionRing();

    ExternalEvictionRing(ExternalEvictionRing const&) = delete;
    ExternalEvictionRing& operator=(ExternalEvictionRing const&) = delete;

    [[nodiscard]] MemAddress baseAddress() const noexcept
    {
        return mBaseAddr;
    }

    [[nodiscard]] size_t totalBytes() const noexcept
    {
        return mTotalBytes;
    }

    [[nodiscard]] size_t slotStride() const noexcept
    {
        return mSlotStride;
    }

    [[nodiscard]] size_t payloadBytes() const noexcept
    {
        return mPayloadBytes;
    }

    [[nodiscard]] uint32_t capacitySlots() const noexcept
    {
        return mNumSlots;
    }

    [[nodiscard]] int32_t gpuNumaNode() const noexcept
    {
        return mGpuNumaNode;
    }

    [[nodiscard]] int32_t actualNumaNode() const noexcept
    {
        return mActualNumaNode;
    }

    [[nodiscard]] bool isPinned() const noexcept
    {
        return mPinned;
    }

    [[nodiscard]] uint32_t numFreeSlots() const noexcept;

    [[nodiscard]] uint32_t enqueueTimeoutMs() const noexcept
    {
        return mEnqueueTimeoutMs;
    }

    //! Producer hook: copies `payloadBytes` from `srcPtr` into a free ring slot and publishes the
    //! entry. When `mFreeSlots` is empty and `mEnqueueTimeoutMs > 0`, wakes waiting consumers and
    //! waits up to `mEnqueueTimeoutMs` for slots to be released before dropping. Set
    //! `notifyConsumer = false` when batch-coalescing notifications via `notifyReady()`.
    bool tryEnqueueFromHost(void const* srcPtr, int32_t layerGroupId, size_t payloadBytes,
        ExternalKeyHash const& keyHash, bool notifyConsumer = true) noexcept;

    //! Wake consumer workers after publishing a coalesced batch of entries.
    void notifyReady() noexcept;

    void recordSkippedUntagged(uint64_t count = 1) noexcept
    {
        mSkippedUntaggedPages.fetch_add(count, std::memory_order_relaxed);
    }

    void recordReserveEvicted(uint64_t count = 1) noexcept
    {
        mReserveEvictedPages.fetch_add(count, std::memory_order_relaxed);
    }

    //! Consumer pop: waits up to `timeoutMs` for at least one entry, then returns up to `maxItems`.
    [[nodiscard]] std::vector<EvictedPageEntry> popBatch(size_t maxItems, uint32_t timeoutMs);

    //! Consumer return: returns previously popped slot indices to the free pool.
    void releaseSlots(std::vector<uint32_t> const& slotIndices);

    //! Wake any blocked consumer and reject future producer enqueues.
    void close() noexcept;

    [[nodiscard]] bool isClosed() const noexcept;

    [[nodiscard]] ExternalEvictionStats stats() const noexcept;

private:
    static constexpr size_t kSlotAlignment = 4096;

    size_t mPayloadBytes{0};
    size_t mSlotStride{0};
    uint32_t mNumSlots{0};
    size_t mTotalBytes{0};
    MemAddress mBaseAddr{0};
    int32_t mGpuNumaNode{-1};
    int32_t mActualNumaNode{-1};
    bool mPinned{false};
    uint32_t mEnqueueTimeoutMs{150};
    void* mCudaContext{nullptr};

    mutable std::mutex mMutex;
    std::condition_variable mReadyCv;
    std::condition_variable mSlotFreedCv;
    std::vector<uint32_t> mFreeSlots;
    std::vector<uint8_t> mSlotInUse;
    std::deque<EvictedPageEntry> mReady;
    bool mClosed{false};

    std::atomic<uint64_t> mEnqueuedPages{0};
    std::atomic<uint64_t> mEnqueuedBytes{0};
    std::atomic<uint64_t> mDroppedFullPages{0};
    std::atomic<uint64_t> mSkippedUntaggedPages{0};
    std::atomic<uint64_t> mReserveEvictedPages{0};
    std::atomic<uint64_t> mBackpressureWaits{0};
    std::atomic<uint64_t> mBackpressureWaitUs{0};
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
