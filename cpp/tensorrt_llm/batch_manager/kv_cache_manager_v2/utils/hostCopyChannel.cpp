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

#include "kv_cache_manager_v2/utils/hostCopyChannel.h"
#include "kv_cache_manager_v2/exceptions.h"

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/runtime/moeLoadBalancer/topologyDetector.h"

#include <cstring>
#ifndef _WIN32
#include <numa.h>
#endif

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

namespace
{

bool probeStreamMemOps(CUdeviceptr word)
{
    CUstream stream = nullptr;
    if (cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS)
    {
        return false;
    }
    bool const supported = cuStreamWaitValue32(stream, word, 0, CU_STREAM_WAIT_VALUE_GEQ) == CUDA_SUCCESS
        && cuStreamSynchronize(stream) == CUDA_SUCCESS;
    cuStreamDestroy(stream);
    return supported;
}

constexpr std::chrono::milliseconds kDestroyDrainTimeout{60'000};

} // namespace

void CUDA_CB HostCopyChannel::runActivateHostFn(void* userData) noexcept
{
    std::unique_ptr<ActivateArgs> const args(static_cast<ActivateArgs*>(userData));
    args->channel->activate(std::move(args->batch));
}

HostCopyChannel::HostCopyChannel(int numThreads, uint32_t ringSize)
    : mRingSize(ringSize)
    , mSlotTicket(ringSize, 0)
{
    TLLM_CHECK_WITH_INFO(numThreads > 0, "HostCopyChannel requires at least 1 thread");
    TLLM_CHECK_WITH_INFO(
        ringSize > 0 && (ringSize & (ringSize - 1)) == 0, "HostCopyChannel ringSize must be power of 2");

    size_t const bytes = sizeof(uint32_t) * mRingSize;
    void* words = nullptr;
    cuCheck(cuMemHostAlloc(&words, bytes, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP));
    std::memset(words, 0, bytes);
    mWords = static_cast<uint32_t*>(words);
    try
    {
        cuCheck(cuMemHostGetDevicePointer(&mWordsDevice, words, 0));
        mStreamMemOps = probeStreamMemOps(mWordsDevice);
    }
    catch (...)
    {
        cuMemFreeHost(words);
        mWords = nullptr;
        throw;
    }

    int gpuNode = -1;
#ifndef _WIN32
    if (numa_available() >= 0 && numa_max_node() >= 1)
    {
        gpuNode = runtime::TopologyDetector::getInstance().getCurrentGpuNumaId();
    }
#endif
    mWorkers.reserve(static_cast<size_t>(numThreads));
    for (int i = 0; i < numThreads; ++i)
    {
        mWorkers.emplace_back([this, gpuNode]() { workerLoop(gpuNode); });
    }
    TLLM_LOG_INFO("KVCM2 host copy channel: %d worker thread(s), gpu_numa=%d, stream_mem_ops=%d", numThreads, gpuNode,
        static_cast<int>(mStreamMemOps));
}

HostCopyChannel::~HostCopyChannel()
{
    destroy();
}

void HostCopyChannel::enqueue(CUstream stream, std::vector<CopyPair> pairs, size_t bytesPerPair, bool streamOrdered)
{
    TLLM_CHECK_WITH_INFO(!mDestroyed, "HostCopyChannel used after destroy()");
    if (pairs.empty() || bytesPerPair == 0)
    {
        return;
    }
    if (streamOrdered)
    {
        TLLM_CHECK_WITH_INFO(mStreamMemOps, "HostCopyChannel stream-ordered enqueue requires stream memory ops");
    }

    auto batch = std::make_shared<Batch>();
    batch->pairs = std::move(pairs);
    batch->bytesPerPair = bytesPerPair;

    uint32_t ticket = 0;
    uint32_t slotIdx = 0;
    {
        std::unique_lock<std::mutex> lock(mMutex);
        ticket = mNextTicket++;
        if (mNextTicket == 0)
        {
            mNextTicket = 1;
        }
        slotIdx = ticket & (mRingSize - 1);
        mDoneCv.wait(lock, [this, slotIdx]() { return mSlotTicket[slotIdx] == 0; });
        mSlotTicket[slotIdx] = ticket;
        batch->ticket = ticket;
        batch->slotIdx = slotIdx;
        ++mInflightBatches;
        if (!streamOrdered)
        {
            mReadyBatches.push_back(std::move(batch));
            lock.unlock();
            mWorkCv.notify_all();
            wait(slotIdx, ticket);
            return;
        }
    }

    auto args = std::make_unique<ActivateArgs>(ActivateArgs{this, batch});
    if (CUresult const result = cuLaunchHostFunc(stream, runActivateHostFn, args.get()); result != CUDA_SUCCESS)
    {
        activate(std::move(batch));
        wait(slotIdx, ticket);
        cuCheck(result);
    }
    args.release();

    CUdeviceptr const word = mWordsDevice + sizeof(uint32_t) * slotIdx;
    cuCheck(cuStreamWaitValue32(stream, word, ticket, CU_STREAM_WAIT_VALUE_GEQ));
}

void HostCopyChannel::activate(std::shared_ptr<Batch> batch) noexcept
{
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mReadyBatches.push_back(std::move(batch));
    }
    mWorkCv.notify_all();
}

void HostCopyChannel::wait(uint32_t slotIdx, uint32_t ticket)
{
    std::unique_lock<std::mutex> lock(mMutex);
    mDoneCv.wait(lock, [this, slotIdx, ticket]() { return mSlotTicket[slotIdx] != ticket; });
}

void HostCopyChannel::workerLoop(int gpuNumaNode)
{
#ifndef _WIN32
    if (gpuNumaNode >= 0 && numa_available() >= 0)
    {
        (void) numa_run_on_node(gpuNumaNode);
    }
#else
    (void) gpuNumaNode;
#endif
    while (true)
    {
        std::shared_ptr<Batch> batch;
        {
            std::unique_lock<std::mutex> lock(mMutex);
            mWorkCv.wait(lock, [this]() { return mStop || !mReadyBatches.empty(); });
            if (mStop && mReadyBatches.empty())
            {
                return;
            }
            batch = mReadyBatches.front();
        }
        size_t const total = batch->pairs.size();
        size_t const bytes = batch->bytesPerPair;
        while (true)
        {
            size_t const idx = batch->nextIndex.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total)
            {
                break;
            }
            if (idx + 1 == total)
            {
                std::lock_guard<std::mutex> lock(mMutex);
                if (!mReadyBatches.empty() && mReadyBatches.front() == batch)
                {
                    mReadyBatches.pop_front();
                }
                else
                {
                    for (auto it = mReadyBatches.begin(); it != mReadyBatches.end(); ++it)
                    {
                        if (*it == batch)
                        {
                            mReadyBatches.erase(it);
                            break;
                        }
                    }
                }
            }
            auto const& pair = batch->pairs[idx];
            std::memcpy(pair.dst, pair.src, bytes);
            if (batch->completed.fetch_add(1, std::memory_order_acq_rel) + 1 == total)
            {
                uint32_t const slotIdx = batch->slotIdx;
                uint32_t const ticket = batch->ticket;
                __atomic_store_n(&mWords[slotIdx], ticket, __ATOMIC_RELEASE);
                {
                    std::lock_guard<std::mutex> lock(mMutex);
                    mSlotTicket[slotIdx] = 0;
                    --mInflightBatches;
                }
                mDoneCv.notify_all();
                break;
            }
        }
    }
}

bool HostCopyChannel::drainFor(std::chrono::milliseconds timeout)
{
    std::unique_lock<std::mutex> lock(mMutex);
    return mDoneCv.wait_for(lock, timeout, [this]() { return mInflightBatches == 0; });
}

void HostCopyChannel::destroy()
{
    if (mDestroyed)
    {
        return;
    }
    mDestroyed = true;
    if (!drainFor(kDestroyDrainTimeout))
    {
        TLLM_LOG_ERROR(
            "KVCM2 host copy channel: batches still pending at shutdown; detaching workers and leaking completion "
            "words.");
        for (auto& w : mWorkers)
        {
            if (w.joinable())
            {
                w.detach();
            }
        }
        mWorkers.clear();
        mWords = nullptr;
        return;
    }
    CUresult const synced = cuCtxSynchronize();
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mStop = true;
    }
    mWorkCv.notify_all();
    for (auto& w : mWorkers)
    {
        if (w.joinable())
        {
            w.join();
        }
    }
    mWorkers.clear();
    if (mWords != nullptr && synced == CUDA_SUCCESS)
    {
        cuMemFreeHost(mWords);
    }
    mWords = nullptr;
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
