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

#include "kv_cache_manager_v2/config.h"
#include "kv_cache_manager_v2/exceptions.h"

#include <algorithm>
#include <filesystem>
#include <optional>
#include <set>
#include <stdexcept>
#include <variant>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

void DiskCacheTierConfig::validate() const
{
    if (quota == 0)
    {
        throw std::invalid_argument("DiskCacheTierConfig: quota must be > 0");
    }
    if (!std::filesystem::is_directory(path))
    {
        throw std::invalid_argument("DiskCacheTierConfig: path '" + path + "' is not a directory");
    }
    if (numIoThreads < 1)
    {
        throw std::invalid_argument("DiskCacheTierConfig: numIoThreads must be >= 1");
    }
    if (!(hostReserveFraction >= 0.0 && hostReserveFraction < 1.0))
    {
        throw std::invalid_argument("DiskCacheTierConfig: hostReserveFraction must be in [0, 1)");
    }
    if (!(protectedCopyFraction >= 0.0F && protectedCopyFraction <= 1.0F)) // also rejects NaN
    {
        throw std::invalid_argument("DiskCacheTierConfig: protectedCopyFraction must be between 0 and 1");
    }
}

void RemoteCacheTierConfig::validate() const
{
    TLLM_CHECK_WITH_INFO(quota > 0, "RemoteCacheTierConfig: quota must be > 0");
    TLLM_CHECK_WITH_INFO(std::filesystem::is_directory(path),
        "RemoteCacheTierConfig: rendezvous directory '%s' is not a directory", path.c_str());
    TLLM_CHECK_WITH_INFO(0 < waitTimeoutMs && waitTimeoutMs <= kMaxRemoteTimeoutMs,
        "RemoteCacheTierConfig: wait_timeout_ms (donor_wait_timeout_s) must be in (0, %lld], got %lld",
        static_cast<long long>(kMaxRemoteTimeoutMs), static_cast<long long>(waitTimeoutMs));
    // The fabric transport's copies are stream-ordered and never timed.
    TLLM_CHECK_WITH_INFO(transfer.transport != RemoteTransport::kNixl
            || (0 < transfer.timeoutMs && transfer.timeoutMs <= kMaxRemoteTimeoutMs),
        "RemoteCacheTierConfig: the NIXL transfer timeout_ms (transfer_timeout_s) must be in (0, %lld], got %lld",
        static_cast<long long>(kMaxRemoteTimeoutMs), static_cast<long long>(transfer.timeoutMs));
    TLLM_CHECK_WITH_INFO(std::all_of(poolRatio.begin(), poolRatio.end(),
                             [](double weight) { return std::isfinite(weight) && weight > 0.0; }),
        "RemoteCacheTierConfig: pool ratio entries must be positive and finite");
}

void KVCacheManagerConfig::validate() const
{
    if (swaScratchReuse.has_value())
    {
        swaScratchReuse->validate();
    }
    for (auto const& batch : constraints)
    {
        batch.validate();
    }
    if (typicalStep.has_value())
    {
        typicalStep->validate();
    }

    poolRebalance.validate();

    // These mirror Python's KVCacheManagerConfig.__post_init__ asserts, so they
    // throw AssertionError (translated in the binding layer) rather than ValueError.
    if (cacheTiers.empty() || cacheTierOf(cacheTiers[0]) != CacheTier::GPU_MEM)
    {
        throw AssertionError("KVCacheManagerConfig: first cache tier must be GPU memory");
    }

    for (auto const& tier : cacheTiers)
    {
        std::visit([](auto const& cfg) { cfg.validate(); }, tier);
    }

    // Remote levels move pages through the page staging buffer, which cannot reach a file-backed disk level, and share
    // one transport, so that their copies are either all stream-ordered or all host-synchronous.
    std::optional<RemoteTransport> remoteTransport;
    bool hasFileDisk = false;
    for (auto const& tier : cacheTiers)
    {
        if (std::holds_alternative<DiskCacheTierConfig>(tier))
        {
            hasFileDisk = true;
        }
        else if (auto const* remote = std::get_if<RemoteCacheTierConfig>(&tier))
        {
            if (remoteTransport.value_or(remote->transfer.transport) != remote->transfer.transport)
            {
                throw AssertionError("KVCacheManagerConfig: remote cache levels must share one transport");
            }
            remoteTransport = remote->transfer.transport;
        }
    }
    if (remoteTransport.has_value() && hasFileDisk)
    {
        throw AssertionError(
            "KVCacheManagerConfig: a remote cache level cannot be combined with a file-backed disk level");
    }

    // Check for duplicate layer ids.
    std::set<LayerId> seenLayerIds;
    for (auto const& layer : layers)
    {
        std::visit(
            [&](auto const& cfg)
            {
                cfg.validate();
                if (!seenLayerIds.insert(cfg.layerId).second)
                {
                    throw AssertionError("KVCacheManagerConfig: duplicate layer id");
                }
                for (auto const& buf : cfg.buffers)
                {
                    if (buf.isSparse && (cacheTiers.size() < 2 || cacheTierOf(cacheTiers[1]) != CacheTier::HOST_MEM))
                    {
                        throw std::invalid_argument("Sparse buffers require cache level 1 to use HOST_MEM");
                    }
                    if (buf.tokensPerBlockOverride.has_value()
                        && (*buf.tokensPerBlockOverride <= 0 || tokensPerBlock % *buf.tokensPerBlockOverride != 0))
                    {
                        throw AssertionError(
                            "KVCacheManagerConfig: tokensPerBlockOverride must be a divisor of "
                            "tokensPerBlock");
                    }
                }
            },
            layer);
    }

    // SSM-specific validation.
    bool hasSSM = false;
    for (auto const& layer : layers)
    {
        if (std::holds_alternative<SsmLayerConfig>(layer))
        {
            hasSSM = true;
            break;
        }
    }
    if (hasSSM)
    {
        if (!commitMinSnapshot)
            throw AssertionError("KVCacheManagerConfig: commit_min_snapshot must be True when SSM layers are present");
    }
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
