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

#include "kv_cache_manager_v2/externalEvictionRing.h"
#include "kv_cache_manager_v2/exceptions.h"
#include "kv_cache_manager_v2/utils/hostMem.h"
#include "kv_cache_manager_v2/utils/math.h"

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/runtime/moeLoadBalancer/topologyDetector.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <exception>
#include <limits>
#include <memory>
#include <numa.h>
#include <numaif.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{
namespace
{

size_t systemPageSize()
{
    long const pg = ::sysconf(_SC_PAGESIZE);
    return pg > 0 ? static_cast<size_t>(pg) : size_t{4096};
}

int32_t queryPageNumaNode(void* addr) noexcept
{
    int status = -1;
    void* pages[1] = {addr};
    if (::move_pages(0, 1, pages, nullptr, &status, 0) == 0 && status >= 0)
    {
        return static_cast<int32_t>(status);
    }
    return -1;
}

int32_t bindRingToGpuNumaNode(MemAddress addr, size_t size, bool allowRemoteFallback)
{
    if (numa_available() < 0)
    {
        return -1;
    }
    int const node = runtime::TopologyDetector::getInstance().getCurrentGpuNumaId();
    if (node < 0)
    {
        return -1;
    }
    if (numa_max_node() < 1)
    {
        return static_cast<int32_t>(node);
    }

    std::unique_ptr<bitmask, decltype(&numa_free_nodemask)> mask{numa_allocate_nodemask(), &numa_free_nodemask};
    if (mask == nullptr)
    {
        return static_cast<int32_t>(node);
    }
    numa_bitmask_setbit(mask.get(), static_cast<unsigned>(node));

    int const mode = allowRemoteFallback ? MPOL_PREFERRED : MPOL_BIND;
    if (::mbind(reinterpret_cast<void*>(addr), size, mode, mask->maskp, mask->size + 1, MPOL_MF_MOVE) != 0)
    {
        if (::mbind(reinterpret_cast<void*>(addr), size, MPOL_PREFERRED, mask->maskp, mask->size + 1, 0) != 0)
        {
            TLLM_LOG_WARNING(
                "KVCM2 external eviction ring: mbind to NUMA node %d failed (errno=%d); relying on thread binding",
                node, errno);
        }
    }
    return static_cast<int32_t>(node);
}

} // namespace

ExternalEvictionRing::ExternalEvictionRing(
    size_t payloadBytes, uint32_t numSlots, bool allowRemoteNumaFallback, uint32_t enqueueTimeoutMs)
    : mPayloadBytes(payloadBytes)
    , mSlotStride(roundUp(payloadBytes, std::max(kSlotAlignment, systemPageSize())))
    , mNumSlots(numSlots)
    , mEnqueueTimeoutMs(enqueueTimeoutMs)
    , mSlotInUse(numSlots, 0)
{
    if (payloadBytes == 0 || numSlots == 0)
    {
        throw std::invalid_argument("ExternalEvictionRing requires payloadBytes > 0 and numSlots > 0");
    }
    if (mSlotStride > std::numeric_limits<size_t>::max() / static_cast<size_t>(numSlots))
    {
        throw std::overflow_error("ExternalEvictionRing total byte size overflow");
    }

    size_t const pageSize = systemPageSize();
    mTotalBytes = roundUp(mSlotStride * static_cast<size_t>(numSlots), pageSize);
    mBaseAddr = hostMmap(mTotalBytes);

    try
    {
        hostMadvisePageMode(mBaseAddr, mTotalBytes, hostUseThp());
        mGpuNumaNode = bindRingToGpuNumaNode(mBaseAddr, mTotalBytes, allowRemoteNumaFallback);
        int dev = -1;
        bool const hasCudaDev = (cudaGetDevice(&dev) == cudaSuccess && dev >= 0);
        if (mGpuNumaNode >= 0 && hasCudaDev)
        {
            // Prefault on a short-lived thread bound to the GPU's local NUMA node so first-touch
            // placement stays local without mutating the caller thread's CPU affinity mask.
            std::exception_ptr prefaultErr;
            std::thread prefaultWorker(
                [this, dev, &prefaultErr]()
                {
                    try
                    {
                        if (cudaSetDevice(dev) == cudaSuccess)
                        {
                            runtime::TopologyDetector::getInstance().bindThreadByCurrentGpu();
                        }
                        hostPrefaultChunk(mBaseAddr, mTotalBytes);
                    }
                    catch (...)
                    {
                        prefaultErr = std::current_exception();
                    }
                });
            prefaultWorker.join();
            if (prefaultErr)
            {
                std::rethrow_exception(prefaultErr);
            }
        }
        else
        {
            hostPrefaultChunk(mBaseAddr, mTotalBytes);
        }
        mActualNumaNode = queryPageNumaNode(reinterpret_cast<void*>(mBaseAddr));

        CUcontext ctx = nullptr;
        if (cuCtxGetCurrent(&ctx) == CUDA_SUCCESS && ctx != nullptr)
        {
            CUresult const regRes = cuMemHostRegister(reinterpret_cast<void*>(mBaseAddr), mTotalBytes,
                CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP);
            if (regRes == CUDA_SUCCESS)
            {
                mPinned = true;
                mCudaContext = static_cast<void*>(ctx);
            }
            else if (regRes == CUDA_ERROR_OUT_OF_MEMORY)
            {
                throw HostOOMError("ExternalEvictionRing cuMemHostRegister failed: out of memory");
            }
            else
            {
                char const* errName = nullptr;
                cuGetErrorName(regRes, &errName);
                TLLM_LOG_WARNING("KVCM2 external eviction ring: cuMemHostRegister returned %s; continuing unpinned",
                    errName != nullptr ? errName : "unknown");
            }
        }
    }
    catch (...)
    {
        if (mPinned && mBaseAddr != 0)
        {
            cuMemHostUnregister(reinterpret_cast<void*>(mBaseAddr));
            mPinned = false;
        }
        if (mBaseAddr != 0)
        {
            hostMunmap(mBaseAddr, mTotalBytes);
            mBaseAddr = 0;
        }
        throw;
    }

    mFreeSlots.reserve(mNumSlots);
    for (uint32_t i = mNumSlots; i > 0; --i)
    {
        mFreeSlots.push_back(i - 1);
    }

    TLLM_LOG_INFO(
        "KVCM2 external eviction ring ready: %u slots x %zu B (stride=%zu B, total=%.1f MiB, pinned=%s, "
        "gpu_numa=%d, actual_numa=%d, enqueue_timeout_ms=%u)",
        mNumSlots, mPayloadBytes, mSlotStride, static_cast<double>(mTotalBytes) / (1024.0 * 1024.0),
        mPinned ? "true" : "false", mGpuNumaNode, mActualNumaNode, mEnqueueTimeoutMs);
}

ExternalEvictionRing::~ExternalEvictionRing()
{
    close();
    if (mBaseAddr == 0)
    {
        return;
    }
    if (mPinned)
    {
        CUcontext ctx = nullptr;
        if ((cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr) && mCudaContext != nullptr)
        {
            cuCtxSetCurrent(static_cast<CUcontext>(mCudaContext));
        }
        CUresult const res = cuMemHostUnregister(reinterpret_cast<void*>(mBaseAddr));
        if (res != CUDA_SUCCESS)
        {
            char const* errName = nullptr;
            cuGetErrorName(res, &errName);
            TLLM_LOG_WARNING("KVCM2 external eviction ring: cuMemHostUnregister failed (%s)",
                errName != nullptr ? errName : "unknown");
        }
        mPinned = false;
    }
    hostMunmap(mBaseAddr, mTotalBytes);
    mBaseAddr = 0;
}

uint32_t ExternalEvictionRing::numFreeSlots() const noexcept
{
    std::lock_guard<std::mutex> lock(mMutex);
    return static_cast<uint32_t>(mFreeSlots.size());
}

bool ExternalEvictionRing::tryEnqueueFromHost(void const* srcPtr, int32_t layerGroupId, size_t payloadBytes,
    ExternalKeyHash const& keyHash, bool notifyConsumer) noexcept
{
    if (srcPtr == nullptr || payloadBytes == 0 || payloadBytes > mPayloadBytes)
    {
        return false;
    }

    uint32_t slotIdx = 0;
    {
        std::unique_lock<std::mutex> lock(mMutex);
        if (!mClosed && mFreeSlots.empty() && mEnqueueTimeoutMs > 0)
        {
            // Flush any coalesced ready entries so consumer workers drain slots while we wait.
            if (!mReady.empty())
            {
                mReadyCv.notify_all();
            }
            auto const waitStart = std::chrono::steady_clock::now();
            mSlotFreedCv.wait_for(lock, std::chrono::milliseconds(mEnqueueTimeoutMs),
                [this]() { return !mFreeSlots.empty() || mClosed; });
            auto const waitUs = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - waitStart)
                    .count());
            mBackpressureWaits.fetch_add(1, std::memory_order_relaxed);
            mBackpressureWaitUs.fetch_add(waitUs, std::memory_order_relaxed);
        }
        if (mClosed || mFreeSlots.empty())
        {
            mDroppedFullPages.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        slotIdx = mFreeSlots.back();
        mFreeSlots.pop_back();
        mSlotInUse[slotIdx] = 1;
    }

    // Copy outside the ring mutex so consumer threads can pop/release concurrently.
    auto* const dstPtr = reinterpret_cast<void*>(mBaseAddr + static_cast<size_t>(slotIdx) * mSlotStride);
    std::memcpy(dstPtr, srcPtr, payloadBytes);

    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (mClosed)
        {
            mSlotInUse[slotIdx] = 0;
            mFreeSlots.push_back(slotIdx);
            return false;
        }
        mReady.push_back(EvictedPageEntry{slotIdx, layerGroupId, static_cast<uint64_t>(payloadBytes), keyHash});
    }
    mEnqueuedPages.fetch_add(1, std::memory_order_relaxed);
    mEnqueuedBytes.fetch_add(payloadBytes, std::memory_order_relaxed);
    if (notifyConsumer)
    {
        mReadyCv.notify_one();
    }
    return true;
}

void ExternalEvictionRing::notifyReady() noexcept
{
    mReadyCv.notify_all();
}

std::vector<EvictedPageEntry> ExternalEvictionRing::popBatch(size_t maxItems, uint32_t timeoutMs)
{
    std::vector<EvictedPageEntry> batch;
    if (maxItems == 0)
    {
        return batch;
    }

    std::unique_lock<std::mutex> lock(mMutex);
    if (mReady.empty() && !mClosed && timeoutMs > 0)
    {
        mReadyCv.wait_for(
            lock, std::chrono::milliseconds(timeoutMs), [this]() { return !mReady.empty() || mClosed; });
    }
    size_t const count = std::min(maxItems, mReady.size());
    batch.reserve(count);
    for (size_t i = 0; i < count; ++i)
    {
        batch.push_back(mReady.front());
        mReady.pop_front();
    }
    return batch;
}

void ExternalEvictionRing::releaseSlots(std::vector<uint32_t> const& slotIndices)
{
    if (slotIndices.empty())
    {
        return;
    }
    bool anyFreed = false;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        for (uint32_t const idx : slotIndices)
        {
            if (idx < mNumSlots && mSlotInUse[idx] != 0)
            {
                mSlotInUse[idx] = 0;
                mFreeSlots.push_back(idx);
                anyFreed = true;
            }
        }
    }
    if (anyFreed)
    {
        mSlotFreedCv.notify_all();
    }
}

void ExternalEvictionRing::close() noexcept
{
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (mClosed)
        {
            return;
        }
        mClosed = true;
    }
    mReadyCv.notify_all();
    mSlotFreedCv.notify_all();
}

bool ExternalEvictionRing::isClosed() const noexcept
{
    std::lock_guard<std::mutex> lock(mMutex);
    return mClosed;
}

ExternalEvictionStats ExternalEvictionRing::stats() const noexcept
{
    ExternalEvictionStats s{};
    s.enqueuedPages = mEnqueuedPages.load(std::memory_order_relaxed);
    s.enqueuedBytes = mEnqueuedBytes.load(std::memory_order_relaxed);
    s.droppedFullPages = mDroppedFullPages.load(std::memory_order_relaxed);
    s.skippedUntaggedPages = mSkippedUntaggedPages.load(std::memory_order_relaxed);
    s.reserveEvictedPages = mReserveEvictedPages.load(std::memory_order_relaxed);
    s.backpressureWaits = mBackpressureWaits.load(std::memory_order_relaxed);
    s.backpressureWaitUs = mBackpressureWaitUs.load(std::memory_order_relaxed);
    s.capacitySlots = mNumSlots;
    s.freeSlots = numFreeSlots();
    s.gpuNumaNode = mGpuNumaNode;
    s.actualNumaNode = mActualNumaNode;
    s.pinned = mPinned;
    return s;
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
