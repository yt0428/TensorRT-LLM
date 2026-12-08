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

#include "kv_cache_manager_v2/utils/staticHostMem.h"
#include "kv_cache_manager_v2/exceptions.h"
#include "kv_cache_manager_v2/utils/math.h"

#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/runtime/moeLoadBalancer/topologyDetector.h"

#include <cerrno>
#include <cstring>
#include <cuda.h>
#include <numa.h>
#include <numaif.h>
#include <sys/mman.h>
#include <unistd.h>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

namespace
{

int queryPageNumaNode(void* ptr) noexcept
{
    int node = -1;
    if (::get_mempolicy(&node, nullptr, 0, ptr, MPOL_F_NODE | MPOL_F_ADDR) != 0)
    {
        return -1;
    }
    return node;
}

void* allocMmapBoundAndRegistered(size_t size, int gpuNode, size_t& mappedSizeOut)
{
    size_t const pageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    size_t const mappedSize = roundUp(size, pageSize);
    void* ptr = ::mmap(nullptr, mappedSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED)
    {
        return nullptr;
    }
    (void) ::madvise(ptr, mappedSize, MADV_HUGEPAGE);
    std::unique_ptr<bitmask, decltype(&numa_free_nodemask)> mask{numa_allocate_nodemask(), &numa_free_nodemask};
    if (mask != nullptr)
    {
        numa_bitmask_setbit(mask.get(), static_cast<unsigned>(gpuNode));
        if (::mbind(ptr, mappedSize, MPOL_BIND, mask->maskp, mask->size + 1, 0) != 0
            && ::mbind(ptr, mappedSize, MPOL_PREFERRED, mask->maskp, mask->size + 1, 0) != 0)
        {
            TLLM_LOG_WARNING("KVCM2 static host staging: mbind to NUMA node %d failed (errno=%d)", gpuNode, errno);
        }
    }
    std::memset(ptr, 0, size);
    CUresult const regRes = cuMemHostRegister(ptr, size, CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP);
    if (regRes != CUDA_SUCCESS)
    {
        ::munmap(ptr, mappedSize);
        return nullptr;
    }
    mappedSizeOut = mappedSize;
    return ptr;
}

} // namespace

void StaticHostMem::Deleter::operator()(void* ptr) const noexcept
{
    if (ptr == nullptr)
    {
        return;
    }
    if (mmapSize > 0)
    {
        CUresult const result = cuMemHostUnregister(ptr);
        if (result != CUDA_SUCCESS)
        {
            char const* errorString = nullptr;
            cuGetErrorString(result, &errorString);
            TLLM_LOG_ERROR(
                "Failed to unregister static host memory: %s", errorString != nullptr ? errorString : "unknown");
        }
        ::munmap(ptr, mmapSize);
        return;
    }
    CUresult const result = cuMemFreeHost(ptr);
    if (result != CUDA_SUCCESS)
    {
        char const* errorString = nullptr;
        cuGetErrorString(result, &errorString);
        TLLM_LOG_ERROR("Failed to free static host memory: %s", errorString != nullptr ? errorString : "unknown");
    }
}

StaticHostMem::StaticHostMem(size_t size)
{
    TLLM_CHECK_WITH_INFO(size > 0, "StaticHostMem size must be non-zero");

    int gpuNode = -1;
    if (numa_available() >= 0 && numa_max_node() >= 1)
    {
        gpuNode = runtime::TopologyDetector::getInstance().getCurrentGpuNumaId();
    }

    if (gpuNode >= 0)
    {
        std::unique_ptr<bitmask, decltype(&numa_free_nodemask)> mask{numa_allocate_nodemask(), &numa_free_nodemask};
        bool policySet = false;
        if (mask != nullptr)
        {
            numa_bitmask_setbit(mask.get(), static_cast<unsigned>(gpuNode));
            policySet = (::set_mempolicy(MPOL_BIND, mask->maskp, mask->size + 1) == 0);
            if (!policySet)
            {
                policySet = (::set_mempolicy(MPOL_PREFERRED, mask->maskp, mask->size + 1) == 0);
            }
        }
        void* ptr = nullptr;
        CUresult allocRes = cuMemHostAlloc(&ptr, size, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP);
        if (allocRes != CUDA_SUCCESS && mask != nullptr)
        {
            policySet = (::set_mempolicy(MPOL_PREFERRED, mask->maskp, mask->size + 1) == 0);
            allocRes = cuMemHostAlloc(&ptr, size, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP);
        }
        if (allocRes == CUDA_SUCCESS)
        {
            std::memset(ptr, 0, size);
        }
        if (policySet)
        {
            (void) ::set_mempolicy(MPOL_DEFAULT, nullptr, 0);
        }
        cuCheck(allocRes);
        int actualNode = queryPageNumaNode(ptr);
        if (actualNode == gpuNode || actualNode < 0)
        {
            mPtr = std::unique_ptr<void, Deleter>(ptr, Deleter{0});
            mSize = size;
            if (size >= (1u << 20u))
            {
                TLLM_LOG_INFO("KVCM2 static host staging (%zu MiB): gpu_numa=%d actual_numa=%d method=cuMemHostAlloc",
                    size >> 20u, gpuNode, actualNode);
            }
            return;
        }
        // cuMemHostAlloc placed pages on the calling CPU's socket instead of the GPU's NUMA node.
        // Reallocate via mmap + mbind + cuMemHostRegister so staging sits on the GPU's local NUMA node.
        size_t mappedSize = 0;
        if (void* boundPtr = allocMmapBoundAndRegistered(size, gpuNode, mappedSize); boundPtr != nullptr)
        {
            (void) cuMemFreeHost(ptr);
            int const boundNode = queryPageNumaNode(boundPtr);
            mPtr = std::unique_ptr<void, Deleter>(boundPtr, Deleter{mappedSize});
            mSize = size;
            if (size >= (1u << 20u))
            {
                TLLM_LOG_INFO(
                    "KVCM2 static host staging (%zu MiB): gpu_numa=%d actual_numa=%d (was %d) "
                    "method=mmap+mbind+register",
                    size >> 20u, gpuNode, boundNode, actualNode);
            }
            return;
        }
        mPtr = std::unique_ptr<void, Deleter>(ptr, Deleter{0});
        mSize = size;
        return;
    }

    void* ptr = nullptr;
    cuCheck(cuMemHostAlloc(&ptr, size, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP));
    mPtr = std::unique_ptr<void, Deleter>(ptr, Deleter{0});
    mSize = size;
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
