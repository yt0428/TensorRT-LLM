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

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

//! Zero-SM, zero-C2C multi-threaded host-to-host memcpy channel ordered with CUDA streams.
//!
//! Both HostMemBacking and GPU-NUMA-bound StaticHostMem staging buffers live in local host DRAM
//! attached to the GPU's NUMA node. Copying pages between them on NUMA-local CPU threads avoids
//! launching GPU SM copy kernels and avoids round-tripping bytes across NVLink-C2C.
class HostCopyChannel
{
public:
    struct CopyPair
    {
        void* dst = nullptr;
        void const* src = nullptr;
    };

    //! Needs a current CUDA context.
    explicit HostCopyChannel(int numThreads = 4, uint32_t ringSize = 1024);
    ~HostCopyChannel();

    HostCopyChannel(HostCopyChannel const&) = delete;
    HostCopyChannel& operator=(HostCopyChannel const&) = delete;

    //! Queues `pairs` (each `bytesPerPair` bytes) on the worker pool.
    //! When `streamOrdered` is true, work starts via cuLaunchHostFunc once `stream` reaches this
    //! point and subsequent work on `stream` waits via cuStreamWaitValue32 (requires
    //! usesStreamMemOps()). When `streamOrdered` is false, copies run immediately and this call
    //! blocks until they complete.
    void enqueue(CUstream stream, std::vector<CopyPair> pairs, size_t bytesPerPair, bool streamOrdered);

    [[nodiscard]] bool usesStreamMemOps() const noexcept
    {
        return mStreamMemOps;
    }

    void destroy();

private:
    struct Batch
    {
        std::vector<CopyPair> pairs;
        size_t bytesPerPair = 0;
        uint32_t ticket = 0;
        uint32_t slotIdx = 0;
        std::atomic<size_t> nextIndex{0};
        std::atomic<size_t> completed{0};
    };

    struct ActivateArgs
    {
        HostCopyChannel* channel = nullptr;
        std::shared_ptr<Batch> batch;
    };

    static void CUDA_CB runActivateHostFn(void* userData) noexcept;

    void activate(std::shared_ptr<Batch> batch) noexcept;
    void wait(uint32_t slotIdx, uint32_t ticket);
    void workerLoop(int gpuNumaNode);
    bool drainFor(std::chrono::milliseconds timeout);

    uint32_t mRingSize = 0;
    uint32_t* mWords = nullptr;
    CUdeviceptr mWordsDevice = 0;
    bool mStreamMemOps = false;
    bool mDestroyed = false;

    std::mutex mMutex;
    std::condition_variable mWorkCv;
    std::condition_variable mDoneCv;
    std::vector<uint32_t> mSlotTicket; // 0 when free, active ticket when in flight
    std::deque<std::shared_ptr<Batch>> mReadyBatches;
    uint32_t mNextTicket = 1;
    uint32_t mInflightBatches = 0;
    bool mStop = false;
    std::vector<std::thread> mWorkers;
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
