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

#include "kv_cache_manager_v2/storageManager.h"
#include "kv_cache_manager_v2/batchedPageCopy.h"
#include "kv_cache_manager_v2/blockRadixTree.h"
#include "kv_cache_manager_v2/common.h"
#include "kv_cache_manager_v2/copyEngine.h"
#include "kv_cache_manager_v2/diskIoChannel.h"
#include "kv_cache_manager_v2/exceptions.h"
#include "kv_cache_manager_v2/kvCache.h"
#include "kv_cache_manager_v2/page.h"
#include "kv_cache_manager_v2/stagingBuffer.h"
#include "kv_cache_manager_v2/storage/remoteMem.h"
#include "kv_cache_manager_v2/utils/funcGuard.h"
#include "kv_cache_manager_v2/utils/hostCopyChannel.h"
#include "kv_cache_manager_v2/utils/hostMem.h"
#include "kv_cache_manager_v2/utils/math.h"
#include "tensorrt_llm/batch_manager/kvCacheManagerV2Utils.h"
#include "tensorrt_llm/common/logger.h"

#include "tensorrt_llm/common/assert.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <variant>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

// ---------------------------------------------------------------------------
// LifeCyclePoolGroupMapping
// ---------------------------------------------------------------------------

LifeCyclePoolGroupMapping::LifeCyclePoolGroupMapping(TypedVec<LifeCycleId, PoolGroupIndex> forward)
    : mForward(std::move(forward))
{
    size_t numPoolGroups = 0;
    for (PoolGroupIndex poolGroup : mForward)
    {
        TLLM_CHECK_WITH_INFO(poolGroup >= PoolGroupIndex{0}, "Pool group index must be non-negative");
        numPoolGroups = std::max(numPoolGroups, static_cast<size_t>(poolGroup.value()) + 1);
    }
    TLLM_CHECK_WITH_INFO(numPoolGroups <= static_cast<size_t>(std::numeric_limits<int>::max()), "Too many pool groups");
    TLLM_CHECK_WITH_INFO(
        mForward.stdSize() <= static_cast<size_t>(std::numeric_limits<int>::max()), "Too many lifecycles");

    mPoolGroupOffsets.assign(numPoolGroups + 1, 0);
    for (PoolGroupIndex poolGroup : mForward)
    {
        ++mPoolGroupOffsets.at(static_cast<size_t>(poolGroup.value()) + 1);
    }
    for (size_t poolGroup = 0; poolGroup < numPoolGroups; ++poolGroup)
    {
        TLLM_CHECK_WITH_INFO(mPoolGroupOffsets[poolGroup + 1] > 0, "Pool group indices must be canonical");
    }
    std::partial_sum(mPoolGroupOffsets.begin(), mPoolGroupOffsets.end(), mPoolGroupOffsets.begin());

    mInverse.resize(mForward.stdSize());
    auto next = mPoolGroupOffsets;
    for (LifeCycleId lifeCycle{0}; lifeCycle < mForward.size(); ++lifeCycle)
    {
        size_t const poolGroup = static_cast<size_t>(mForward[lifeCycle].value());
        mInverse[next[poolGroup]++] = lifeCycle;
    }
}

PoolGroupIndex LifeCyclePoolGroupMapping::poolGroup(LifeCycleId lifeCycle) const
{
    return mForward.at(lifeCycle);
}

Span<LifeCycleId const> LifeCyclePoolGroupMapping::lifeCycles(PoolGroupIndex poolGroup) const
{
    TLLM_CHECK_WITH_INFO(poolGroup >= PoolGroupIndex{0}, "Pool group index must be non-negative");
    size_t const index = static_cast<size_t>(poolGroup.value());
    size_t const begin = mPoolGroupOffsets.at(index);
    size_t const end = mPoolGroupOffsets.at(index + 1);
    return Span<LifeCycleId const>{mInverse.data() + begin, static_cast<int>(end - begin)};
}

PoolGroupIndex LifeCyclePoolGroupMapping::numPoolGroups() const noexcept
{
    return PoolGroupIndex{static_cast<int>(mPoolGroupOffsets.empty() ? 0 : mPoolGroupOffsets.size() - 1)};
}

// ---------------------------------------------------------------------------
// CacheLevelManager
// ---------------------------------------------------------------------------

CacheLevelManager::CacheLevelManager(TypedVec<LifeCycleId, PoolGroupIndex> const& lifeCycleGrouping, CacheLevel cl,
    CacheTierConfig const& tierConfig, TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList,
    TypedVec<PoolGroupIndex, SlotCount> const& slotCountList, PooledPhysMemAllocator* gpuPhysMemAllocator,
    HostMemBackingOptions const& options, SharedPtr<RemoteMemClient> remoteClient)
    : cacheLevel(cl)
    , cacheTier(cacheTierOf(tierConfig))
    , controller(lifeCycleGrouping, cl)
{
    TLLM_CHECK((cacheTier == CacheTier::GPU_MEM) == (gpuPhysMemAllocator != nullptr));
    storage = createCacheLevelStorage(
        tierConfig, slotDescList, slotCountList, gpuPhysMemAllocator, options, std::move(remoteClient));
}

// ---------------------------------------------------------------------------
// StorageManager constructor helpers
// ---------------------------------------------------------------------------

namespace
{

bool isGpuAccessibleMemory(CacheTier tier) noexcept
{
    return tier == CacheTier::GPU_MEM || tier == CacheTier::HOST_MEM;
}

bool isRemoteTier(CacheTierConfig const& tier) noexcept
{
    return std::holds_alternative<RemoteCacheTierConfig>(tier);
}

//! A remote level's own split of its quota across layer groups (RemoteCacheTierConfig::poolRatio), normalized;
//! nullopt where the level follows the hot level's ratio. Throws when the entry count is not one per layer group.
std::optional<TypedVec<LifeCycleId, float>> remotePoolRatioOf(CacheTierConfig const& tier, LifeCycleId numLifeCycles)
{
    auto const* remote = std::get_if<RemoteCacheTierConfig>(&tier);
    if (remote == nullptr || remote->poolRatio.empty())
    {
        return std::nullopt;
    }
    auto const& weights = remote->poolRatio;
    TLLM_CHECK_WITH_INFO(weights.size() == toSizeT(numLifeCycles),
        "remote pool ratio: %zu entries for %zu layer groups", weights.size(), toSizeT(numLifeCycles));
    double const sum = std::accumulate(weights.begin(), weights.end(), 0.0);
    TypedVec<LifeCycleId, float> ratio(numLifeCycles, 0.F);
    for (LifeCycleId lc{0}; lc < numLifeCycles; ++lc)
    {
        ratio[lc] = static_cast<float>(weights[toSizeT(lc)] / sum);
    }
    return ratio;
}

SlotId toSlotId(int32_t pageIndex)
{
    TLLM_CHECK_DEBUG(pageIndex >= 0);
    return SlotId{pageIndex};
}

//! Drop a page-index buffer kept across calls (thread_local) once a large batch has grown it past 1 MiB.
void trimRetainedPageIndices(std::vector<PageIndexPair>& pageIndices)
{
    constexpr size_t kMaxRetainedPageIndexPairs = (1u << 20u) / sizeof(PageIndexPair);
    if (pageIndices.capacity() > kMaxRetainedPageIndexPairs)
    {
        std::vector<PageIndexPair>().swap(pageIndices);
    }
}

DiskCacheTierConfig const* findDiskTierConfig(StorageConfig const& config) noexcept
{
    for (auto const& tierConfig : config.cacheTiers)
    {
        if (auto const* disk = std::get_if<DiskCacheTierConfig>(&tierConfig))
        {
            return disk;
        }
    }
    return nullptr;
}

// With a disk tier, cold pages are padded to the O_DIRECT alignment so that host slots and the page
// staging ring can be read and written without a bounce copy.
std::unique_ptr<IKvCacheColdPageCodec> createStorageColdPageCodec(StorageConfig const& config)
{
    return findDiskTierConfig(config) != nullptr ? createAlignedDefaultKvCacheColdPageCodec(kDiskIoAlignment)
                                                 : createDefaultKvCacheColdPageCodec();
}

// Compute the slot-to-page-indices scale factors.
// For each (lcId, poolIdx), scale = numBuffersInCoalescedSlot.
// Python: _slot_to_page_indices[lc_id][pool_idx] = numBuffers
TypedVec<LifeCycleId, TypedVec<PoolIndex, int>> computeSlotToPageIndices(StorageConfig const& config)
{
    LifeCycleId numLc = config.numLifeCycles();
    TypedVec<LifeCycleId, TypedVec<PoolIndex, int>> result(numLc);

    auto const& slotDescList = config.slotDescList;
    auto const& grouping = config.lifeCycleGrouping();

    for (LifeCycleId lcId{0}; lcId < result.size(); ++lcId)
    {
        PoolGroupIndex pgIdx = grouping[lcId];
        SlotDesc const& sd = slotDescList.at(pgIdx);
        // Find the variant that corresponds to this lifecycle.
        for (auto const& variant : sd.variants)
        {
            if (variant.lifeCycleId == lcId)
            {
                // Each coalesced buffer contributes its numBuffers as the scale.
                result[lcId].reserve(variant.coalescedBuffers.size());
                for (auto const& cb : variant.coalescedBuffers)
                    result[lcId].push_back(cb.numBuffers());
                break;
            }
        }
        TLLM_CHECK_WITH_INFO(!result[lcId].empty(), "Lifecycle %d has no SlotDescVariant", lcId.value());
    }
    return result;
}

void sortFallenPagesByPriority(TypedVec<LifeCycleId, std::deque<SharedPtr<Page>>>& fallenPages)
{
    for (auto& pages : fallenPages)
    {
        std::stable_sort(
            pages.begin(), pages.end(), [](auto const& lhs, auto const& rhs) { return lhs->priority < rhs->priority; });
    }
}

//! Whether a page's bytes are immutable and valid, so a retained disk copy of it stays reusable.
//! A committed page is final only once its block is full: a partial tail can continue decoding in place.
bool hasFinalContent(Page const& page) noexcept
{
    if (!page.isCommitted() || page.ioFailed)
    {
        return false;
    }
    auto const& committed = static_cast<CommittedPage const&>(page);
    return committed.block != nullptr && committed.numTokensInBlock >= committed.block->tokensPerBlock();
}

} // namespace

template <typename Submit>
bool StorageManager::submitColdPageCodec(
    PageIndexLocation location, PageIndexPair const* pageIndices, size_t numPages, CUstream stream, Submit&& submit)
{
    if (location == PageIndexLocation::kHost || numPages == 0)
    {
        return submit(pageIndices, numPages, stream);
    }
    if (location != PageIndexLocation::kDevice || pageIndices == nullptr || !mIndexStagingManager)
    {
        return false;
    }
    TLLM_CHECK_WITH_INFO(
        numPages <= std::numeric_limits<size_t>::max() / sizeof(PageIndexPair), "Codec index array is too large");

    size_t offset = 0;
    while (offset < numPages)
    {
        size_t const remainingBytes = (numPages - offset) * sizeof(PageIndexPair);
        auto device = mIndexStagingManager->acquire(sizeof(PageIndexPair),
            std::min(remainingBytes, kMaxIndexBatchBytes), sizeof(PageIndexPair), alignof(PageIndexPair), stream);
        size_t const chunkPages = std::min(numPages - offset, device.size() / sizeof(PageIndexPair));
        TLLM_CHECK_DEBUG(chunkPages > 0);
        // The index vector is ephemeral. The helper captures it before returning while the device update remains
        // asynchronous.
        detail::copyPageIndicesToDevice(
            static_cast<CUdeviceptr>(device.address()), pageIndices + offset, chunkPages, stream);

        if (!submit(reinterpret_cast<PageIndexPair const*>(device.address()), chunkPages, stream))
        {
            return false;
        }
        offset += chunkPages;
    }
    return true;
}

// ---------------------------------------------------------------------------
// StorageManager
// ---------------------------------------------------------------------------

StorageManager::StorageManager(LifeCycleRegistry const& lifeCycles, StorageConfig const& config, int tokensPerBlock,
    std::unique_ptr<IKvCacheColdPageCodec> coldPageCodec, std::optional<SwaScratchReuseConfig> swaScratchReuse,
    std::optional<BatchDesc> const& typicalBatch, std::vector<BatchDesc> const& constraints,
    std::optional<std::vector<float>> const& initialPoolRatio, std::shared_ptr<EventSink> eventSink,
    float maxUtilForResume)
    : mLifeCycles(lifeCycles)
    , mEventSink(std::move(eventSink))
    , mHotPoolGroupMapping(config.lifeCycleGrouping())
    , mSwaScratchReuse(std::move(swaScratchReuse))
    , mColdPageCodec(coldPageCodec ? std::move(coldPageCodec) : createStorageColdPageCodec(config))
{
    IKvCacheColdPageCodec& codec = *mColdPageCodec;
    mLayerToLifeCycleIds = config.layerToLifeCycleIds();
    mSlotToPageIndices = computeSlotToPageIndices(config);
    mBufferAttr = config.bufferAttributes();
    // The hot tier is registered up front; the cold tiers follow once the codec has told us
    // their page sizes. Nothing may read a cold level before then.
    TLLM_CHECK(appendLevelSlotDescList(config.slotDescList) == kHotLevel);

    // Compute layer attributes and slot utilization fractions for scratch support.
    mLayerAttributes = config.layerAttributes();
    mSlotUtilFracMax.resize(lifeCycles.size(), Rational{0, 1});
    for (auto const& [layerId, layerAttr] : mLayerAttributes)
    {
        LifeCycleId const lcIdx = layerAttr.lifeCycleId;
        if (layerAttr.slotUtilFracMax > mSlotUtilFracMax[lcIdx])
        {
            mSlotUtilFracMax[lcIdx] = layerAttr.slotUtilFracMax;
        }
    }

    auto const& hotLifeCycleGrouping = lifeCycleGrouping(kHotLevel);
    auto const& hotSlotDescList = slotDescList(kHotLevel);
    TLLM_CHECK_DEBUG(std::all_of(hotLifeCycleGrouping.begin(), hotLifeCycleGrouping.end(),
        [this](PoolGroupIndex pg) { return pg < numPoolGroups(); }));
    TLLM_CHECK_DEBUG(numPoolGroups()
        == PoolGroupIndex{static_cast<int>(
            std::set<PoolGroupIndex>(hotLifeCycleGrouping.begin(), hotLifeCycleGrouping.end()).size())});

    // Build one CacheLevelManager per tier.
    TLLM_CHECK_DEBUG(!config.cacheTiers.empty());
    bool const needsPageStaging = config.cacheTiers.size() > CacheLevel{1}
        && std::any_of(config.cacheTiers.begin() + 1, config.cacheTiers.end(),
            [](CacheTierConfig const& tierConfig) { return !isGpuAccessibleMemory(cacheTierOf(tierConfig)); });
    TLLM_CHECK_DEBUG_WITH_INFO(
        std::holds_alternative<GpuCacheTierConfig>(config.cacheTiers[kHotLevel]), "First cache tier must be GPU");

    // Compute slot size lists for all pool groups.
    TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> slotSizeLists;
    slotSizeLists.reserve(hotSlotDescList.size());
    for (auto const& sd : hotSlotDescList)
    {
        slotSizeLists.push_back(sd.slotSizeList());
    }

    size_t const gpuQuota = cacheTierQuota(config.cacheTiers[kHotLevel]);
    mGpuPhysMemAllocator
        = std::make_unique<PooledPhysMemAllocator>(tierAllocationGranularity(CacheTier::GPU_MEM, gpuQuota));
    size_t const gpuGranularity = mGpuPhysMemAllocator->physMemSize();

    // Constraints are hot-level feasibility floors. They are scaled by
    // 1/maxUtilForResume because KvCache::resume rejects a pool group above that
    // utilization. Other levels need only the structural one-slot floor.
    mMinSlots
        = computePoolGroupMinSlotsFromConstraints(constraints, tokensPerBlock, mSwaScratchReuse, maxUtilForResume);

    // Derive hot-tier lifecycle byte weights. Cold initialization preserves the slot-count proportions implied by
    // those weights while accounting for the cold representation's page sizes.
    TypedVec<LifeCycleId, float> lifeCycleRatio;
    if (initialPoolRatio.has_value())
    {
        if (initialPoolRatio->size() != toSizeT(numLifeCycles()))
        {
            throw std::invalid_argument("initial_pool_ratio length must match number of layer groups");
        }
        if (std::any_of(initialPoolRatio->begin(), initialPoolRatio->end(), [](float ratio) { return ratio <= 0.0F; }))
        {
            throw std::invalid_argument("initial_pool_ratio values must be positive");
        }

        constexpr double kExpectedRatioSum = 1.0;
        constexpr double kRatioSumTolerance = 1e-6;
        double const ratioSum = std::accumulate(initialPoolRatio->begin(), initialPoolRatio->end(), 0.0);
        if (!std::isfinite(ratioSum) || std::abs(ratioSum - kExpectedRatioSum) > kRatioSumTolerance)
        {
            throw std::invalid_argument("initial_pool_ratio values must sum to 1.0");
        }
        lifeCycleRatio = TypedVec<LifeCycleId, float>(*initialPoolRatio);
    }
    else if (typicalBatch.has_value())
    {
        lifeCycleRatio = ratioFromBatch(*typicalBatch, tokensPerBlock, mSwaScratchReuse, gpuGranularity);
    }
    else if (!constraints.empty())
    {
        auto lifeCycleSlots
            = computeSlotsFromConstraints(constraints, tokensPerBlock, mSwaScratchReuse, maxUtilForResume);
        lifeCycleRatio = normalizeToRatio(slotsToBytes(lifeCycleSlots, gpuGranularity));
    }
    else
    {
        // Fallback: average history length 2048.
        BatchDesc fallback;
        fallback.kvCaches.push_back(KVCacheDesc{2049, 2048});
        lifeCycleRatio = ratioFromBatch(fallback, tokensPerBlock, mSwaScratchReuse, gpuGranularity);
    }

    auto const hotRatio = toPoolGroupRatio(kHotLevel, lifeCycleRatio);

    // Checked before any level exists, so a malformed ratio fails construction before remote memory is claimed.
    mHasRemoteLevel = std::any_of(config.cacheTiers.begin(), config.cacheTiers.end(), isRemoteTier);
    TypedVec<CacheLevel, std::optional<TypedVec<LifeCycleId, float>>> remotePoolRatios;
    for (auto const& tier : config.cacheTiers)
    {
        remotePoolRatios.push_back(remotePoolRatioOf(tier, numLifeCycles()));
    }

    mLevels.reserve(config.cacheTiers.size());

    auto gpuSlotCounts = computeSlotCountForLevel(config.cacheTiers[kHotLevel], slotSizeLists, hotRatio, mMinSlots);
    mLevels.emplace_back(lifeCycleGrouping(kHotLevel), kHotLevel, config.cacheTiers[kHotLevel], slotDescList(kHotLevel),
        gpuSlotCounts, mGpuPhysMemAllocator.get(), tierBackingOptions(config.cacheTiers[kHotLevel]));

    auto const gpuDescs = poolGroupDescs();
    TLLM_CHECK_WITH_INFO(
        codec.configure(gpuDescs.raw().data(), gpuDescs.size()), "Cold-page codec configuration failed");

    TypedVec<LifeCycleId, size_t> coldPageBytesByLifeCycle(numLifeCycles());
    size_t maxColdPageBytes = 0;
    mBatchingLayerGroupIds.resize(numLifeCycles());
    mPageIndexLocations.resize(numLifeCycles());
    for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
    {
        size_t const coldPageBytes = codec.queryColdPageBytes(lifeCycle);
        TLLM_CHECK_WITH_INFO(coldPageBytes > 0, "Cold-page codec returned an invalid page size");
        coldPageBytesByLifeCycle[lifeCycle] = coldPageBytes;
        maxColdPageBytes = std::max(maxColdPageBytes, coldPageBytes);

        LayerGroupId const batchingLayerGroupId = codec.getBatchingLayerGroupId(lifeCycle);
        TLLM_CHECK_WITH_INFO(batchingLayerGroupId.value() >= 0 && batchingLayerGroupId < numLifeCycles()
                && batchingLayerGroupId <= lifeCycle,
            "Cold-page codec returned an invalid batching layer-group ID");
        TLLM_CHECK_WITH_INFO(
            getPoolGroupIndex(kHotLevel, batchingLayerGroupId) == getPoolGroupIndex(kHotLevel, lifeCycle),
            "Cold-page codec batching class spans hot pool groups");
        mBatchingLayerGroupIds[lifeCycle] = batchingLayerGroupId;

        PageIndexLocation const pageIndexLocation = codec.queryPageIndexLocation(lifeCycle);
        TLLM_CHECK_WITH_INFO(
            pageIndexLocation == PageIndexLocation::kHost || pageIndexLocation == PageIndexLocation::kDevice,
            "Cold-page codec returned an invalid page-index location");
        mPageIndexLocations[lifeCycle] = pageIndexLocation;
    }

    size_t pageStagingBytes = 0;
    if (needsPageStaging)
    {
        TLLM_CHECK_WITH_INFO(maxColdPageBytes <= std::numeric_limits<size_t>::max() / kPageStagingDepth,
            "Cold-page staging size overflow");
        pageStagingBytes = std::max(kDefaultPageStagingBytes, kPageStagingDepth * maxColdPageBytes);
    }

    for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
    {
        LayerGroupId const batchingLayerGroupId = mBatchingLayerGroupIds[lifeCycle];
        TLLM_CHECK_WITH_INFO(mBatchingLayerGroupIds[batchingLayerGroupId] == batchingLayerGroupId
                && coldPageBytesByLifeCycle[batchingLayerGroupId] == coldPageBytesByLifeCycle[lifeCycle]
                && mPageIndexLocations[batchingLayerGroupId] == mPageIndexLocations[lifeCycle],
            "Cold-page codec batching class is inconsistent");
    }

    bool const needsIndexStaging = std::any_of(mPageIndexLocations.begin(), mPageIndexLocations.end(),
        [](PageIndexLocation location) { return location == PageIndexLocation::kDevice; });
    if (needsIndexStaging)
    {
        mIndexStagingManager = std::make_unique<StagingBufferManager>(kIndexStagingBytes, StagingBufferMemory::kDevice);
    }

    TypedVec<LifeCycleId, PoolGroupIndex> coldGrouping(numLifeCycles());
    TypedVec<PoolGroupIndex, SlotDesc> coldSlotDescList;
    std::map<std::pair<AttentionReusePolicy, size_t>, PoolGroupIndex> coldGroupByPageBytes;
    for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
    {
        size_t const coldPageBytes = coldPageBytesByLifeCycle[lifeCycle];
        auto const* attn = std::get_if<AttnLifeCycle>(&mLifeCycles[lifeCycle]);
        auto const policy = attn ? attn->reusePolicy : AttentionReusePolicy::REQUIRED;
        auto [it, inserted] = coldGroupByPageBytes.emplace(
            std::make_pair(policy, coldPageBytes), PoolGroupIndex{static_cast<int>(coldSlotDescList.size().value())});
        PoolGroupIndex const coldPgIdx = it->second;
        if (inserted)
        {
            coldSlotDescList.push_back(SlotDesc{});
        }
        coldGrouping[lifeCycle] = coldPgIdx;

        SlotDescVariant variant;
        variant.lifeCycleId = lifeCycle;
        variant.coalescedBuffers.push_back(
            CoalescedBuffer{coldPageBytes, std::vector<BufferId>{BufferId{-1, "__cold_page__"}}});
        coldSlotDescList[coldPgIdx].variants.push_back(std::move(variant));
    }

    TypedVec<PoolGroupIndex, SlotCount> coldMinSlots(coldSlotDescList.size(), 1);

    TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> coldSlotSizeLists;
    coldSlotSizeLists.reserve(coldSlotDescList.size());
    for (auto const& desc : coldSlotDescList)
    {
        auto sizes = desc.slotSizeList();
        TLLM_CHECK_WITH_INFO(sizes.size() == PoolIndex{1}, "Cold pool groups must contain exactly one pool");
        coldSlotSizeLists.push_back(std::move(sizes));
    }

    mColdPoolGroupMapping = LifeCyclePoolGroupMapping(std::move(coldGrouping));

    // Every pool group needs an allocation unit of its own, so a level whose configured maximum is
    // below that total cannot be built at any size: the quota is raised to the same minimum below,
    // and would then sit above the maximum from the outset. Checked for all cold levels before any
    // of them is built, so a rejection does not leave earlier levels already allocated.
    for (CacheLevel level{1}; level < config.cacheTiers.size(); ++level)
    {
        auto const& tierConfig = config.cacheTiers[level];
        auto const maxQuota = cacheTierMaxQuota(tierConfig);
        if (!maxQuota.has_value())
        {
            continue;
        }
        size_t const granularity = tierCommitUnit(tierConfig);
        if (size_t const minQuota = minQuotaForLevel(coldSlotSizeLists, granularity, coldMinSlots);
            *maxQuota < minQuota)
        {
            throw std::invalid_argument("max_quota " + std::to_string(*maxQuota) + " for cache level "
                + std::to_string(level.value()) + " is below the " + std::to_string(minQuota)
                + " bytes it needs at minimum, one allocation unit of " + std::to_string(granularity) + " per pool");
        }
    }

    // A remote level with its own pool ratio takes that share of its own bytes per layer group (layer groups that
    // share a cold pool group add up); it is a ratio of this level's bytes, so it is not projected from the hot level.
    auto const levelShareRatio = [this](CacheLevel level, TypedVec<LifeCycleId, float> const& shares)
    {
        TypedVec<PoolGroupIndex, double> weights(numPoolGroups(level), 0.0);
        for (LifeCycleId lc{0}; lc < numLifeCycles(); ++lc)
        {
            weights[getPoolGroupIndex(level, lc)] += static_cast<double>(shares[lc]);
        }
        return normalizeToRatio(weights);
    };

    for (CacheLevel level{1}; level < config.cacheTiers.size(); ++level)
    {
        TLLM_CHECK(appendLevelSlotDescList(coldSlotDescList) == level);
        auto const& remotePoolRatio = remotePoolRatios[level];
        auto const coldRatio = remotePoolRatio.has_value() ? levelShareRatio(level, *remotePoolRatio)
                                                           : projectPoolGroupRatio(kHotLevel, level, lifeCycleRatio);
        auto slotCounts
            = computeSlotCountForLevel(config.cacheTiers[level], coldSlotSizeLists, coldRatio, coldMinSlots);
        auto* gpuPhysMemAllocator
            = cacheTierOf(config.cacheTiers[level]) == CacheTier::GPU_MEM ? mGpuPhysMemAllocator.get() : nullptr;
        mLevels.emplace_back(lifeCycleGrouping(level), level, config.cacheTiers[level], slotDescList(level), slotCounts,
            gpuPhysMemAllocator, tierBackingOptions(config.cacheTiers[level]),
            remoteClientFor(config.cacheTiers[level]));
    }

    for (CacheLevel level{0}; level < mLevels.size(); ++level)
    {
        TLLM_CHECK_DEBUG(numPoolGroups(level) == mLevels[level].storage->numPoolGroups());
        TLLM_CHECK_DEBUG(numPoolGroups(level) == poolGroupMapping(level).numPoolGroups());
    }

    if (needsPageStaging)
    {
        size_t const effectivePageStagingBytes = mHasRemoteLevel
            ? std::max({pageStagingBytes, kRemoteHotStagingBytes, kPageStagingDepth * maxColdPageBytes})
            : pageStagingBytes;
        mPageStagingManager
            = std::make_unique<StagingBufferManager>(effectivePageStagingBytes, StagingBufferMemory::kPinnedHost);
    }

    if (mHasRemoteLevel)
    {
        size_t const remoteColdStagingBytes = std::max(kRemoteColdStagingBytes, kPageStagingDepth * maxColdPageBytes);
        mRemoteColdStagingManager
            = std::make_unique<StagingBufferManager>(remoteColdStagingBytes, StagingBufferMemory::kPinnedHost);
        mHostCopyChannel = std::make_unique<HostCopyChannel>();
    }

    if (auto const* diskConfig = findDiskTierConfig(config))
    {
        DiskIoEngine::Options options;
        options.numThreads = diskConfig->numIoThreads;
        // One worker favors writes so that queued evictions keep moving under a stream of reads.
        options.numWritePreferringThreads = diskConfig->numIoThreads > 1 ? 1 : 0;
        mDiskIo = std::make_unique<DiskIoChannel>(options);
        mHostReserveFraction = diskConfig->hostReserveFraction;
        mMaxPendingWriteBytes = diskConfig->maxPendingWriteBytes;
        if (mHasRemoteLevel)
        {
            size_t const remoteDiskStagingBytes
                = std::max(kRemoteDiskStagingBytes, kPageStagingDepth * maxColdPageBytes);
            mRemoteDiskStagingManager
                = std::make_unique<StagingBufferManager>(remoteDiskStagingBytes, StagingBufferMemory::kPinnedHost);
        }
    }

    mCopyEngine = std::make_unique<CopyEngine>(mPageStagingManager.get(), mDiskIo.get());

    // A remote level moves its pages between the page staging buffers and remote memory, so each staging ring is
    // registered with each client once, for the life of this manager.
    for (auto const& client : mRemoteClients)
    {
        TLLM_CHECK_WITH_INFO(mPageStagingManager != nullptr, "A remote cache level needs page staging");
        client->registerLocal(mPageStagingManager->baseAddress(), mPageStagingManager->totalSize());
        if (mRemoteColdStagingManager != nullptr)
        {
            client->registerLocal(mRemoteColdStagingManager->baseAddress(), mRemoteColdStagingManager->totalSize());
        }
        if (mRemoteDiskStagingManager != nullptr)
        {
            client->registerLocal(mRemoteDiskStagingManager->baseAddress(), mRemoteDiskStagingManager->totalSize());
        }
    }
    mLastLiveLevel = numCacheLevels() - 1;

    mNumRetainedCopies.resize(numCacheLevels());
    for (CacheLevel level{0}; level < mLevels.size(); ++level)
    {
        mNumRetainedCopies[level].resize(numPoolGroups(level), 0);
    }
    mKeepCopyAfterRestoreAt = TypedVec<CacheLevel, uint8_t>(numCacheLevels(), 0);
    mProtectedCopyFractionAt = TypedVec<CacheLevel, float>(numCacheLevels(), 1.0F);
    for (CacheLevel level{0}; level < config.cacheTiers.size(); ++level)
    {
        if (auto const* disk = std::get_if<DiskCacheTierConfig>(&config.cacheTiers[level]))
        {
            mKeepCopyAfterRestoreAt[level] = static_cast<uint8_t>(disk->keepCopyAfterRestore);
            mProtectedCopyFractionAt[level] = disk->protectedCopyFraction;
            if (disk->keepCopyAfterRestore)
            {
                TLLM_LOG_INFO("[kvCacheManagerV2] disk tier %d: keep_copy_after_restore=1 protected_copy_fraction=%g",
                    static_cast<int>(level.value()), static_cast<double>(disk->protectedCopyFraction));
            }
        }
    }
}

SharedPtr<RemoteMemClient> StorageManager::remoteClientFor(CacheTierConfig const& tier)
{
    auto const* remote = std::get_if<RemoteCacheTierConfig>(&tier);
    if (remote == nullptr)
    {
        return nullptr;
    }
    RemoteMemOptions options{remote->path, remote->waitTimeoutMs, remote->expectedDonors};
    for (auto const& client : mRemoteClients)
    {
        if (client->directory() != remote->path)
        {
            continue;
        }
        TLLM_CHECK_WITH_INFO(client->options() == options && client->transferConfig() == remote->transfer,
            "remote cache levels sharing rendezvous directory '%s' must use the same timeouts, transport, devices and "
            "expected donors",
            remote->path.c_str());
        return client;
    }
    return mRemoteClients.emplace_back(makeRemoteMemClient(std::move(options), remote->transfer));
}

RemoteCacheLevelStorage* StorageManager::remoteLevel(CacheLevel level) const
{
    auto const& lvl = mLevels.at(level);
    return lvl.cacheTier == CacheTier::REMOTE ? static_cast<RemoteCacheLevelStorage*>(lvl.storage.get()) : nullptr;
}

bool StorageManager::anyRemoteLevelFailed() const noexcept
{
    return std::any_of(
        mRemoteClients.begin(), mRemoteClients.end(), [](auto const& client) { return client->failed(); });
}

size_t StorageManager::numFailedRemoteClients() const noexcept
{
    return static_cast<size_t>(std::count_if(
        mRemoteClients.begin(), mRemoteClients.end(), [](auto const& client) { return client->failed(); }));
}

bool StorageManager::remoteLevelFailed(CacheLevel level) const
{
    // One flag per client while none has failed: this runs whenever a page is scheduled for eviction.
    if (std::none_of(mRemoteClients.begin(), mRemoteClients.end(), [](auto const& client) { return client->failed(); }))
    {
        return false;
    }
    auto const* const remote = remoteLevel(level);
    return remote != nullptr && remote->client().failed();
}

std::vector<SharedPtr<Page>> StorageManager::queuedPages(CacheLevel level, PageStatus status)
{
    auto& controller = mLevels.at(level).controller;
    std::vector<SharedPtr<Page>> pages;
    for (PoolGroupIndex pgIdx{0}; pgIdx < controller.numPoolGroups(); ++pgIdx)
    {
        auto next = controller.pageGenerator(pgIdx);
        while (auto const* page = next())
        {
            if ((*page)->status() == status)
            {
                pages.push_back(*page);
            }
        }
    }
    return pages;
}

void StorageManager::dropPagesOfFailedRemoteLevels()
{
    if (!mUnquiescedRemoteTransfers.empty())
    {
        reapQuiescedRemoteTransfers();
    }
    for (CacheLevel level{1}; level < numCacheLevels(); ++level)
    {
        if (!remoteLevelFailed(level))
        {
            continue;
        }
        auto const dropped = queuedPages(level, PageStatus::DROPPABLE);
        for (auto const& page : dropped)
        {
            excludeFromEviction(*page);
        }
        if (!dropped.empty())
        {
            TLLM_LOG_WARNING(
                "KVCM2 remote level %d failed: dropped its %zu cached page(s)", level.value(), dropped.size());
        }
        // `dropped` holds the last references: the pages leave the radix tree and release their slots here.
    }
    // Trailing failed levels take no pages, so held pages above them stop being evictable: they would only fall
    // into a level that cannot hold them.
    CacheLevel lastLive = numCacheLevels() - 1;
    while (lastLive > kHotLevel && remoteLevelFailed(lastLive))
    {
        --lastLive;
    }
    if (lastLive < mLastLiveLevel)
    {
        mLastLiveLevel = lastLive;
        for (auto const& page : queuedPages(lastLive, PageStatus::HELD))
        {
            excludeFromEviction(*page);
        }
    }
}

StorageManager::~StorageManager()
{
    KVCM2_POISON_ON_EXCEPT([this]() { destroy(); });
}

void StorageManager::destroy()
{
    // Queued disk transfers still use the pool files, host slots, and staging released below.
    if (mDiskIo)
    {
        mDiskIo->destroy();
    }
    mInflightDiskBatches.clear();
    // A transfer that missed its deadline gets one more transfer timeout to quiesce. One that still has not may yet
    // access its staging lease, its chunks and its client's registrations: all of them are leaked rather than reused.
    bool leakStaging = false;
    for (auto& transfer : mUnquiescedRemoteTransfers)
    {
        auto const deadline = remoteDeadlineAfter(transfer.client->transferConfig().timeoutMs);
        while (!transfer.attempt->quiesced() && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!transfer.attempt->quiesced())
        {
            TLLM_LOG_ERROR(
                "KVCM2 remote level %s: a transfer never quiesced; its staging, claims and transport are leaked",
                transfer.client->directory().c_str());
            transfer.client->abandon();
            static_cast<void>(transfer.attempt.release());
            static_cast<void>(transfer.staging.release());
            leakStaging = true;
        }
    }
    mUnquiescedRemoteTransfers.clear();
    // Before the levels go: the last level holding a client destroys it, and the staging must be deregistered first,
    // after every stream-ordered transfer that uses it has finished.
    for (auto const& client : mRemoteClients)
    {
        client->drain();
    }
    if (mHostCopyChannel)
    {
        mHostCopyChannel->destroy();
    }
    for (auto const& client : mRemoteClients)
    {
        client->deregisterLocal(mPageStagingManager->baseAddress(), mPageStagingManager->totalSize());
        if (mRemoteColdStagingManager != nullptr)
        {
            client->deregisterLocal(mRemoteColdStagingManager->baseAddress(), mRemoteColdStagingManager->totalSize());
        }
        if (mRemoteDiskStagingManager != nullptr)
        {
            client->deregisterLocal(mRemoteDiskStagingManager->baseAddress(), mRemoteDiskStagingManager->totalSize());
        }
    }
    mRemoteClients.clear();
    // Gone before releasing retained/deferred slots and destroying levels: no I/O remains in flight,
    // and CopyEngine borrows the channel.
    mCopyEngine.reset();
    mHostCopyChannel.reset();
    mDiskIo.reset();
    releaseAllRetainedCopies(/*level=*/std::nullopt);
    for (auto& release : mDeferredReleases)
    {
        poolGroup(release.level, release.poolGroup).release(std::move(release.slot));
    }
    mDeferredReleases.clear();
    for (auto& lvl : mLevels)
    {
        TLLM_CHECK_DEBUG(lvl.storage);
        lvl.storage->destroy();
    }
    mLevels.clear();
    mGpuPhysMemAllocator.reset();

    mIndexStagingManager.reset();
    if (leakStaging)
    {
        static_cast<void>(mPageStagingManager.release());
        static_cast<void>(mRemoteColdStagingManager.release());
        static_cast<void>(mRemoteDiskStagingManager.release());
    }
    mRemoteDiskStagingManager.reset();
    mRemoteColdStagingManager.reset();
    mPageStagingManager.reset();
}

size_t StorageManager::reapQuiescedRemoteTransfers() noexcept
{
    auto const quiesced = [](UnquiescedRemoteTransfer& transfer) { return transfer.attempt->quiesced(); };
    mUnquiescedRemoteTransfers.erase(
        std::remove_if(mUnquiescedRemoteTransfers.begin(), mUnquiescedRemoteTransfers.end(), quiesced),
        mUnquiescedRemoteTransfers.end());
    return mUnquiescedRemoteTransfers.size();
}

void StorageManager::runRemoteTransfer(RemoteMemClient& client, bool write, std::vector<RemoteIo> const& ios,
    size_t bytes, CUstream stream, std::unique_ptr<StagingBuffer>& staging)
{
    auto attempt = client.submit(write, ios, bytes, stream);
    if (client.streamOrdered())
    {
        // Concluded at once; the staging lease, retired on the stream, is reused only after the copies have run.
        auto const outcome = attempt->poll();
        if (!outcome.has_value() || !outcome->ok())
        {
            client.fail(outcome.has_value() ? outcome->fault : "KVCM2 remote level: a transfer did not conclude");
        }
        return;
    }
    int64_t const timeoutMs = client.transferConfig().timeoutMs;
    auto const outcome = attempt->wait(timeoutMs);
    if (!attempt->quiesced())
    {
        mUnquiescedRemoteTransfers.push_back({std::move(attempt), std::move(staging), &client});
    }
    if (!outcome.has_value())
    {
        client.fail("KVCM2 remote level: a " + std::string(write ? "WRITE" : "READ") + " of "
            + std::to_string(ios.size()) + " page(s) x " + std::to_string(bytes) + " B timed out after "
            + std::to_string(timeoutMs) + " ms");
    }
    if (!outcome->ok())
    {
        client.fail(outcome->fault);
    }
}

// ---------------------------------------------------------------------------
// newSlots
// ---------------------------------------------------------------------------

TypedVec<LifeCycleId, std::vector<Slot>> StorageManager::newSlots(CacheLevel level,
    TypedVec<LifeCycleId, SlotCount> const& numSlotsPerLc, MigrationRecorder const& migrationRecorder,
    DropRecorder const& dropRecorder)
{
    auto const& grouping = lifeCycleGrouping(level);
    TLLM_CHECK_DEBUG(numSlotsPerLc.size() == numLifeCycles());
    auto& storage = *mLevels.at(level).storage;

    // Aggregate by pool group.
    TypedVec<PoolGroupIndex, SlotCount> pgNumSlots(numPoolGroups(level), 0);
    for (LifeCycleId lcId{0}; lcId < numSlotsPerLc.size(); ++lcId)
    {
        SlotCount const numSlots = numSlotsPerLc[lcId];
        if (numSlots < 0)
        {
            throw LogicError("StorageManager::newSlots: slot count must be non-negative");
        }
        pgNumSlots[grouping[lcId]] += numSlots;
    }

    // Prepare free slots if needed.
    bool needMore = false;
    for (PoolGroupIndex pgIdx{0}; pgIdx < pgNumSlots.size(); ++pgIdx)
    {
        if (pgNumSlots[pgIdx] > storage.numFreeSlots(pgIdx))
        {
            needMore = true;
            break;
        }
    }

    if (needMore)
    {
        prepareFreeSlots(level, pgNumSlots, migrationRecorder, dropRecorder);
    }

    // A14: post-condition — free-slot counts satisfy requirements.
    for (PoolGroupIndex pgIdx{0}; pgIdx < pgNumSlots.size(); ++pgIdx)
    {
        TLLM_CHECK_DEBUG_WITH_INFO(pgNumSlots[pgIdx] <= storage.numFreeSlots(pgIdx),
            "Free slot count does not satisfy requirement after prepareFreeSlots");
    }

    // Allocate.
    TypedVec<LifeCycleId, std::vector<Slot>> ret(numLifeCycles());
    try
    {
        for (LifeCycleId lcId{0}; lcId < ret.size(); ++lcId)
        {
            PoolGroupIndex pg = grouping[lcId];
            ret[lcId] = storage.allocateMultiple(pg, numSlotsPerLc[lcId]);
        }
    }
    catch (...)
    {
        for (LifeCycleId lcId{0}; lcId < ret.size(); ++lcId)
        {
            PoolGroupIndex pg = grouping[lcId];
            for (auto& s : ret[lcId])
                storage.release(pg, std::move(s));
        }
        throw;
    }
    return ret;
}

TypedVec<LifeCycleId, std::vector<Slot>> StorageManager::newGpuSlots(
    TypedVec<LifeCycleId, SlotCount> const& numSlotsPerLc, MigrationRecorder const& migrationRecorder,
    DropRecorder const& dropRecorder)
{
    return newSlots(kHotLevel, numSlotsPerLc, migrationRecorder, dropRecorder);
}

std::vector<Slot> StorageManager::newSlotsForPoolGroup(CacheLevel level, PoolGroupIndex pgIdx, SlotCount numSlots,
    MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder)
{
    if (numSlots < 0)
    {
        throw LogicError("StorageManager::newSlotsForPoolGroup: numSlots must be non-negative");
    }
    auto& storage = *mLevels.at(level).storage;
    if (numSlots > storage.numFreeSlots(pgIdx))
    {
        TypedVec<PoolGroupIndex, SlotCount> requirements(numPoolGroups(level), 0);
        requirements.at(pgIdx) = numSlots;
        prepareFreeSlots(level, requirements, migrationRecorder, dropRecorder);
    }
    TLLM_CHECK_DEBUG(numSlots <= storage.numFreeSlots(pgIdx));
    return storage.allocateMultiple(pgIdx, numSlots);
}

Address StorageManager::slotAddress(CacheLevel level, PoolGroupIndex pgIdx, SlotId slotId, PoolIndex poolIdx) const
{
    return mLevels.at(level).storage->slotAddress(pgIdx, slotId).at(poolIdx);
}

bool StorageManager::encodeColdPages(
    LayerGroupId layerGroup, void* dstBase, PageIndexPair const* pageIndices, size_t numPages, CUstream stream)
{
    return submitColdPageCodec(mPageIndexLocations.at(layerGroup), pageIndices, numPages, stream,
        [this, layerGroup, dstBase](PageIndexPair const* submitted, size_t submittedPages, CUstream submittedStream)
        {
            return mColdPageCodec->encode(
                layerGroup, dstBase, submitted, submittedPages, reinterpret_cast<cudaStream_t>(submittedStream));
        });
}

bool StorageManager::decodeColdPages(
    LayerGroupId layerGroup, void const* srcBase, PageIndexPair const* pageIndices, size_t numPages, CUstream stream)
{
    return submitColdPageCodec(mPageIndexLocations.at(layerGroup), pageIndices, numPages, stream,
        [this, layerGroup, srcBase](PageIndexPair const* submitted, size_t submittedPages, CUstream submittedStream)
        {
            return mColdPageCodec->decode(
                layerGroup, srcBase, submitted, submittedPages, reinterpret_cast<cudaStream_t>(submittedStream));
        });
}

void StorageManager::submitMigrationBatch(CacheLevel dstLevel, CacheLevel srcLevel, LayerGroupId batchingLayerGroupId,
    PageIndexPair const* pageIndices, size_t numPages, CUstream stream, std::vector<DiskIoTicket>* pageTickets,
    bool fenceDisk)
{
    TLLM_CHECK_DEBUG(pageIndices != nullptr && numPages > 0);
    PoolGroupIndex const srcPgIdx = getPoolGroupIndex(srcLevel, batchingLayerGroupId);
    PoolGroupIndex const dstPgIdx = getPoolGroupIndex(dstLevel, batchingLayerGroupId);
    CacheTier const srcTier = cacheTier(srcLevel);
    CacheTier const dstTier = cacheTier(dstLevel);
    bool const srcIsHot = srcLevel == kHotLevel;
    bool const dstIsHot = dstLevel == kHotLevel;
    auto& srcPoolGroup = poolGroup(srcLevel, srcPgIdx);
    auto& dstPoolGroup = poolGroup(dstLevel, dstPgIdx);

    if (srcIsHot == dstIsHot)
    {
        if (!srcIsHot && (remoteLevel(srcLevel) != nullptr || remoteLevel(dstLevel) != nullptr))
        {
            submitRemoteColdMigration(
                dstLevel, srcLevel, dstPgIdx, srcPgIdx, pageIndices, numPages, stream, pageTickets);
            return;
        }
        auto const srcSizes = slotSize(srcLevel, srcPgIdx);
        TLLM_CHECK_DEBUG(srcSizes == slotSize(dstLevel, dstPgIdx));
        for (PoolIndex poolIdx{0}; poolIdx < srcSizes.size(); ++poolIdx)
        {
            std::vector<CopyTask> tasks;
            tasks.reserve(numPages);
            for (size_t index = 0; index < numPages; ++index)
            {
                tasks.push_back({dstPoolGroup.slotAddress(toSlotId(pageIndices[index].dst)).at(poolIdx),
                    srcPoolGroup.slotAddress(toSlotId(pageIndices[index].src)).at(poolIdx)});
            }
            mCopyEngine->transfer(dstTier, srcTier, srcSizes.at(poolIdx), tasks, stream, pageTickets, fenceDisk);
        }
        return;
    }

    if (remoteLevel(srcIsHot ? dstLevel : srcLevel) != nullptr)
    {
        submitRemoteHotMigration(dstLevel, srcLevel, batchingLayerGroupId, pageIndices, numPages, stream);
        return;
    }

    CacheLevel const coldLevel = srcIsHot ? dstLevel : srcLevel;
    PoolGroupIndex const coldPgIdx = srcIsHot ? dstPgIdx : srcPgIdx;
    CacheTier const coldTier = srcIsHot ? dstTier : srcTier;
    size_t const coldPageBytes = slotSize(coldLevel, coldPgIdx).at(PoolIndex{0});
    auto encodeBatch = [this, batchingLayerGroupId](
                           void* dstBasePtr, PageIndexPair const* indices, size_t count, CUstream batchStream)
    { return encodeColdPages(batchingLayerGroupId, dstBasePtr, indices, count, batchStream); };
    auto decodeBatch = [this, batchingLayerGroupId](
                           void const* srcBasePtr, PageIndexPair const* indices, size_t count, CUstream batchStream)
    { return decodeColdPages(batchingLayerGroupId, srcBasePtr, indices, count, batchStream); };

    if (isGpuAccessibleMemory(coldTier))
    {
        MemAddress const coldBase = mLevels.at(coldLevel).storage->getBaseAddress(coldPgIdx, PoolIndex{0}, SlotId{0});
        bool const submitted = srcIsHot
            ? encodeBatch(reinterpret_cast<void*>(coldBase), pageIndices, numPages, stream)
            : decodeBatch(reinterpret_cast<void const*>(coldBase), pageIndices, numPages, stream);
        TLLM_CHECK_WITH_INFO(submitted, "Cold-page codec rejected a migration batch");
        return;
    }

    TLLM_CHECK_WITH_INFO(coldTier == CacheTier::DISK, "Unsupported cold cache tier");
    thread_local std::vector<PageIndexPair> stagingPageIndices;
    size_t remaining = numPages;
    size_t offset = 0;
    while (remaining > 0)
    {
        size_t const maxStagingBytes = remaining > std::numeric_limits<size_t>::max() / coldPageBytes
            ? std::numeric_limits<size_t>::max()
            : coldPageBytes * remaining;
        // The cold-page codec's copy path needs a 16-byte-aligned base. A disk file opened with O_DIRECT
        // also needs kDiskIoAlignment, which it is only when coldPageBytes is a multiple of it; the size
        // granularity must be a multiple of the alignment, so smaller pages stay at the 16-byte floor.
        static_assert(kDiskIoAlignment % 16 == 0);
        size_t const stagingAlignment = coldPageBytes % kDiskIoAlignment == 0 ? kDiskIoAlignment : 16;
        auto const staging
            = mPageStagingManager->acquire(coldPageBytes, maxStagingBytes, coldPageBytes, stagingAlignment, stream);
        size_t const batchSize = std::min(remaining, staging.size() / coldPageBytes);
        stagingPageIndices.resize(batchSize);

        if (srcIsHot)
        {
            for (size_t index = 0; index < batchSize; ++index)
            {
                stagingPageIndices[index] = PageIndexPair{static_cast<int32_t>(index), pageIndices[offset + index].src};
            }
            TLLM_CHECK_WITH_INFO(
                encodeBatch(reinterpret_cast<void*>(staging.address()), stagingPageIndices.data(), batchSize, stream),
                "Cold-page codec rejected a migration batch");

            std::vector<CopyTask> tasks;
            tasks.reserve(batchSize);
            for (size_t index = 0; index < batchSize; ++index)
            {
                tasks.push_back({dstPoolGroup.slotAddress(toSlotId(pageIndices[offset + index].dst)).at(PoolIndex{0}),
                    Address{std::in_place_type<MemAddress>, staging.address() + index * coldPageBytes}});
            }
            mCopyEngine->transfer(CacheTier::DISK, CacheTier::HOST_MEM, coldPageBytes, tasks, stream, pageTickets);
        }
        else
        {
            std::vector<CopyTask> tasks;
            tasks.reserve(batchSize);
            for (size_t index = 0; index < batchSize; ++index)
            {
                tasks.push_back({Address{std::in_place_type<MemAddress>, staging.address() + index * coldPageBytes},
                    srcPoolGroup.slotAddress(toSlotId(pageIndices[offset + index].src)).at(PoolIndex{0})});
            }
            mCopyEngine->transfer(CacheTier::HOST_MEM, CacheTier::DISK, coldPageBytes, tasks, stream, pageTickets);
            for (size_t index = 0; index < batchSize; ++index)
            {
                stagingPageIndices[index] = PageIndexPair{pageIndices[offset + index].dst, static_cast<int32_t>(index)};
            }
            TLLM_CHECK_WITH_INFO(decodeBatch(reinterpret_cast<void const*>(staging.address()),
                                     stagingPageIndices.data(), batchSize, stream),
                "Cold-page codec rejected a migration batch");
        }

        offset += batchSize;
        remaining -= batchSize;
    }

    trimRetainedPageIndices(stagingPageIndices);
}

void StorageManager::submitRemoteHotMigration(CacheLevel dstLevel, CacheLevel srcLevel,
    LayerGroupId batchingLayerGroupId, PageIndexPair const* pageIndices, size_t numPages, CUstream stream)
{
    TLLM_CHECK_WITH_INFO(mPageStagingManager != nullptr, "A remote cache level needs page staging");
    bool const srcIsHot = srcLevel == kHotLevel;
    CacheLevel const coldLevel = srcIsHot ? dstLevel : srcLevel;
    PoolGroupIndex const coldPgIdx = getPoolGroupIndex(coldLevel, batchingLayerGroupId);
    size_t const coldPageBytes = slotSize(coldLevel, coldPgIdx).at(PoolIndex{0});
    auto encodeBatch = [this, batchingLayerGroupId](
                           void* dstBasePtr, PageIndexPair const* indices, size_t count, CUstream batchStream)
    { return encodeColdPages(batchingLayerGroupId, dstBasePtr, indices, count, batchStream); };
    auto decodeBatch = [this, batchingLayerGroupId](
                           void const* srcBasePtr, PageIndexPair const* indices, size_t count, CUstream batchStream)
    { return decodeColdPages(batchingLayerGroupId, srcBasePtr, indices, count, batchStream); };

    // Kept across calls, as the disk path's: a migration batch reuses the previous one's allocation.
    thread_local std::vector<PageIndexPair> stagingPageIndices;
    size_t remaining = numPages;
    size_t offset = 0;
    // Remote level: the codec runs against the page staging buffer, and the client moves the bytes between
    // staging and the remote slots, on the stream or on the host (a failure then throws before _batchedMigrate
    // points any page at its new slot).
    RemoteRange& range = remoteLevel(coldLevel)->remoteRange(coldPgIdx, PoolIndex{0});
    RemoteMemClient& client = range.client();
    // Before any staging lease: a failed level's unquiesced transfer may hold all of it, and the lease would then fail
    // with a plain exception instead of the RemoteMemError that costs only this request.
    client.checkUsable();
    bool const streamOrdered = client.streamOrdered();
    size_t const chunkCapPages = std::max<size_t>(1, kRemoteHotChunkBytes / coldPageBytes);
    bool const pipelineChunks = streamOrdered && numPages > chunkCapPages;
    std::optional<CachedCudaEvent> entryEvent;
    if (pipelineChunks)
    {
        entryEvent.emplace(reinterpret_cast<CudaStream>(stream));
    }
    std::vector<CachedCudaEvent> chunkDoneEvents;
    std::vector<RemoteIo> ios;
    while (remaining > 0)
    {
        size_t const maxBatchPages = std::min(remaining, chunkCapPages);
        size_t const maxStagingBytes = maxBatchPages > std::numeric_limits<size_t>::max() / coldPageBytes
            ? std::numeric_limits<size_t>::max() - (std::numeric_limits<size_t>::max() % coldPageBytes)
            : coldPageBytes * maxBatchPages;
        std::optional<TemporaryCudaStream> chunkTempStream;
        CUstream chunkStream = stream;
        if (pipelineChunks)
        {
            chunkTempStream.emplace(std::vector<CUevent>{entryEvent->handle()});
            chunkStream = chunkTempStream->get();
        }
        ios.clear();
        if (srcIsHot)
        {
            // Hot -> remote: encode into staging on the stream, then WRITE once the encode is done.
            auto staging = std::make_unique<StagingBuffer>(*mPageStagingManager, coldPageBytes, maxStagingBytes,
                coldPageBytes, 16, std::optional<CUstream>{chunkStream});
            MemAddress const base = staging->address();
            size_t const batchSize = std::min(remaining, staging->size() / coldPageBytes);
            stagingPageIndices.resize(batchSize);
            for (size_t index = 0; index < batchSize; ++index)
            {
                stagingPageIndices[index] = PageIndexPair{static_cast<int32_t>(index), pageIndices[offset + index].src};
            }
            TLLM_CHECK_WITH_INFO(
                encodeBatch(reinterpret_cast<void*>(base), stagingPageIndices.data(), batchSize, chunkStream),
                "Cold-page codec rejected a migration batch");
            for (size_t index = 0; index < batchSize; ++index)
            {
                auto const [donor, remoteAddr] = range.locate(toSlotId(pageIndices[offset + index].dst));
                ios.push_back(RemoteIo{base + index * coldPageBytes, donor, remoteAddr});
            }
            // Stream-ordered, the WRITE starts when the stream has encoded the batch and the lease retires after
            // it; on the host, it waits for the encode.
            if (!streamOrdered)
            {
                cuCheck(cuStreamSynchronize(chunkStream));
            }
            runRemoteTransfer(client, /*write=*/true, ios, coldPageBytes, chunkStream, staging);
            staging.reset();
            if (chunkTempStream.has_value())
            {
                {
                    auto scope = chunkTempStream->enter();
                }
                chunkDoneEvents.push_back(chunkTempStream->takeFinishEvent());
            }
            offset += batchSize;
            remaining -= batchSize;
        }
        else
        {
            // Remote -> hot: READ into staging, then decode on the stream. Stream-ordered, the lease is the
            // stream's from the start and the READ begins when the stream reaches it; on the host, the lease is
            // host-synchronous and moves to the stream only after the READ has finished.
            auto staging = std::make_unique<StagingBuffer>(*mPageStagingManager, coldPageBytes, maxStagingBytes,
                coldPageBytes, 16, streamOrdered ? std::optional<CUstream>{chunkStream} : std::nullopt);
            MemAddress const base = staging->address();
            size_t const batchSize = std::min(remaining, staging->size() / coldPageBytes);
            for (size_t index = 0; index < batchSize; ++index)
            {
                auto const [donor, remoteAddr] = range.locate(toSlotId(pageIndices[offset + index].src));
                ios.push_back(RemoteIo{base + index * coldPageBytes, donor, remoteAddr});
            }
            runRemoteTransfer(client, /*write=*/false, ios, coldPageBytes, chunkStream, staging);
            if (!streamOrdered)
            {
                staging->setStream(chunkStream);
            }
            stagingPageIndices.resize(batchSize);
            for (size_t index = 0; index < batchSize; ++index)
            {
                stagingPageIndices[index] = PageIndexPair{pageIndices[offset + index].dst, static_cast<int32_t>(index)};
            }
            TLLM_CHECK_WITH_INFO(
                decodeBatch(reinterpret_cast<void const*>(base), stagingPageIndices.data(), batchSize, chunkStream),
                "Cold-page codec rejected a migration batch");
            staging.reset();
            if (chunkTempStream.has_value())
            {
                {
                    auto scope = chunkTempStream->enter();
                }
                chunkDoneEvents.push_back(chunkTempStream->takeFinishEvent());
            }
            offset += batchSize;
            remaining -= batchSize;
        }
    }
    if (!chunkDoneEvents.empty())
    {
        std::vector<CUevent> handles;
        handles.reserve(chunkDoneEvents.size());
        for (auto const& ev : chunkDoneEvents)
        {
            handles.push_back(ev.handle());
        }
        streamWaitEvents(reinterpret_cast<CudaStream>(stream), std::move(handles));
    }
    trimRetainedPageIndices(stagingPageIndices);
}

void StorageManager::submitRemoteColdMigration(CacheLevel dstLevel, CacheLevel srcLevel, PoolGroupIndex dstPgIdx,
    PoolGroupIndex srcPgIdx, PageIndexPair const* pageIndices, size_t numPages, CUstream stream,
    std::vector<DiskIoTicket>* pageTickets)
{
    TLLM_CHECK_WITH_INFO(mPageStagingManager != nullptr, "A remote cache level needs page staging");
    auto* const srcRemote = remoteLevel(srcLevel);
    auto* const dstRemote = remoteLevel(dstLevel);
    CacheTier const srcTier = cacheTier(srcLevel);
    CacheTier const dstTier = cacheTier(dstLevel);
    bool const srcIsDisk = srcTier == CacheTier::DISK;
    bool const dstIsDisk = dstTier == CacheTier::DISK;
    auto const sizes = slotSize(srcLevel, srcPgIdx);
    TLLM_CHECK_DEBUG(sizes == slotSize(dstLevel, dstPgIdx));
    auto& srcGroup = poolGroup(srcLevel, srcPgIdx);
    auto& dstGroup = poolGroup(dstLevel, dstPgIdx);
    // Cold levels hold one pool per group (the codec's single cold page), but nothing here depends on it.
    for (PoolIndex poolIdx{0}; poolIdx < sizes.size(); ++poolIdx)
    {
        size_t const pageBytes = sizes.at(poolIdx);
        RemoteRange* const srcRange = srcRemote != nullptr ? &srcRemote->remoteRange(srcPgIdx, poolIdx) : nullptr;
        RemoteRange* const dstRange = dstRemote != nullptr ? &dstRemote->remoteRange(dstPgIdx, poolIdx) : nullptr;
        // The local side is either GPU-accessible (host pinned memory copied over C2C) or a file-backed disk level
        // transferred via CopyEngine/DiskIoChannel through the aligned page staging ring.
        TLLM_CHECK_WITH_INFO(srcRange != nullptr || isGpuAccessibleMemory(srcTier) || srcIsDisk,
            "Remote level: unsupported source medium");
        TLLM_CHECK_WITH_INFO(dstRange != nullptr || isGpuAccessibleMemory(dstTier) || dstIsDisk,
            "Remote level: unsupported destination medium");
        // Stream-ordered only if every remote side's transfers are: the legs (and the local copies) then follow one
        // another on the stream.
        bool const streamOrdered = (srcRange == nullptr || srcRange->client().streamOrdered())
            && (dstRange == nullptr || dstRange->client().streamOrdered());
        // Before any staging lease, as in submitRemoteHotMigration.
        for (RemoteRange const* remoteRange : {srcRange, dstRange})
        {
            if (remoteRange != nullptr)
            {
                remoteRange->client().checkUsable();
            }
        }
        bool const touchesDisk = srcIsDisk || dstIsDisk;
        // Isolate the three remote migration paths across dedicated contiguous cuMemHostAlloc rings:
        // - GPU <-> Remote uses mPageStagingManager (64 MiB) exclusively
        // - Host <-> Remote uses mRemoteColdStagingManager (128 MiB) via 1-launch copyHostToDevice + coalesced
        //   32-64 MiB cuMemcpyAsync (avoiding uncoalesced cuMemHostRegister -> Fabric copies)
        // - Remote <-> Disk uses mRemoteDiskStagingManager (512 MiB) with 32 MiB pipelined chunks
        StagingBufferManager& stagingMgr = (touchesDisk && mRemoteDiskStagingManager != nullptr)
            ? *mRemoteDiskStagingManager
            : (mRemoteColdStagingManager != nullptr ? *mRemoteColdStagingManager : *mPageStagingManager);
        static_assert(kDiskIoAlignment % 16 == 0);
        size_t const stagingAlignment = (touchesDisk && pageBytes % kDiskIoAlignment == 0) ? kDiskIoAlignment : 16;
        // Cap per-chunk staging acquisition so multi-GiB migrations pipeline cleanly across ring halves instead of
        // grabbing the entire ring in one lease. Round down to a whole number of pages so maxStagingBytes always
        // satisfies StagingBufferManager's sizeGranularity check even for non-power-of-two pages (e.g. ML4 1,511,424
        // B).
        size_t const chunkBytes = touchesDisk ? kRemoteDiskChunkBytes : kRemoteColdChunkBytes;
        size_t const chunkCapPages = std::max<size_t>(1, chunkBytes / pageBytes);
        std::vector<RemoteIo> ios;
        std::vector<Task<MemAddress, MemAddress>> tasks;
        std::vector<CopyTask> diskTasks;
        std::vector<CachedCudaEvent> chunkDoneEvents;
        bool const pipelineChunks = streamOrdered && numPages > chunkCapPages;
        bool const unfencedRemoteToDisk = srcRange != nullptr && dstIsDisk && streamOrdered && mUnfencedDiskWrites;
        bool const useChunkStreams = pipelineChunks || unfencedRemoteToDisk;
        std::optional<CachedCudaEvent> entryEvent;
        if (useChunkStreams)
        {
            entryEvent.emplace(reinterpret_cast<CudaStream>(stream));
        }
        size_t remaining = numPages;
        size_t offset = 0;
        while (remaining > 0)
        {
            size_t const maxBatchPages = std::min(remaining, chunkCapPages);
            size_t const maxStagingBytes = maxBatchPages > std::numeric_limits<size_t>::max() / pageBytes
                ? std::numeric_limits<size_t>::max() - (std::numeric_limits<size_t>::max() % pageBytes)
                : pageBytes * maxBatchPages;
            // Give pipelined chunks (and unfenced Remote -> Disk reserve writes) their own TemporaryCudaStream chained
            // after `stream`'s entry state so Host <-> Remote overlaps C2C with Fabric DMA, Remote <-> Disk overlaps
            // Fabric with NVMe I/O, and unfenced Remote -> Disk never chains NVMe wait fences onto `stream`.
            std::optional<TemporaryCudaStream> chunkTempStream;
            CUstream chunkStream = stream;
            if (useChunkStreams)
            {
                chunkTempStream.emplace(std::vector<CUevent>{entryEvent->handle()});
                chunkStream = chunkTempStream->get();
            }
            // Stream-ordered: the stream's lease, so every leg below is ordered after the range's previous users.
            // On the host: a host-synchronous lease, nothing else is using this range of staging once acquire returns.
            auto staging = std::make_unique<StagingBuffer>(stagingMgr, pageBytes, maxStagingBytes, pageBytes,
                stagingAlignment, streamOrdered ? std::optional<CUstream>{chunkStream} : std::nullopt);
            size_t const batchSize = std::min(remaining, staging->size() / pageBytes);
            MemAddress const base = staging->address();

            // 1. Source pages into staging.
            if (srcRange != nullptr)
            {
                ios.clear();
                for (size_t index = 0; index < batchSize; ++index)
                {
                    auto const [donor, remoteAddr] = srcRange->locate(toSlotId(pageIndices[offset + index].src));
                    ios.push_back(RemoteIo{base + index * pageBytes, donor, remoteAddr});
                }
                runRemoteTransfer(srcRange->client(), /*write=*/false, ios, pageBytes, chunkStream, staging);
                if (unfencedRemoteToDisk)
                {
                    // For unfenced Remote -> Disk reserve writes, the Remote source slots are no longer read once
                    // Fabric READ into staging finishes. Ordering `stream` on this event (instead of post-NVMe
                    // chunkStream completion) prevents NVMe write fences from chaining into later Remote/Host work,
                    // while staging retirement on chunkStream keeps the staging buffer pinned until DiskIoEngine ends.
                    chunkDoneEvents.emplace_back(reinterpret_cast<CudaStream>(chunkStream));
                }
            }
            else if (srcIsDisk)
            {
                diskTasks.clear();
                diskTasks.reserve(batchSize);
                for (size_t index = 0; index < batchSize; ++index)
                {
                    diskTasks.push_back({Address{std::in_place_type<MemAddress>, base + index * pageBytes},
                        srcGroup.slotAddress(toSlotId(pageIndices[offset + index].src)).at(poolIdx)});
                }
                staging->setStream(chunkStream);
                mCopyEngine->transfer(CacheTier::HOST_MEM, CacheTier::DISK, pageBytes, diskTasks, chunkStream,
                    pageTickets, /*fenceDisk=*/true);
                if (!streamOrdered)
                {
                    cuCheck(cuStreamSynchronize(chunkStream));
                }
            }
            else
            {
                bool const useHostCopy
                    = mHostCopyChannel != nullptr && (!streamOrdered || mHostCopyChannel->usesStreamMemOps());
                if (useHostCopy)
                {
                    std::vector<HostCopyChannel::CopyPair> hostPairs;
                    hostPairs.reserve(batchSize);
                    for (size_t index = 0; index < batchSize; ++index)
                    {
                        auto const srcAddr = std::get<MemAddress>(
                            srcGroup.slotAddress(toSlotId(pageIndices[offset + index].src)).at(poolIdx));
                        hostPairs.push_back(HostCopyChannel::CopyPair{
                            reinterpret_cast<void*>(static_cast<uintptr_t>(base + index * pageBytes)),
                            reinterpret_cast<void const*>(static_cast<uintptr_t>(srcAddr))});
                    }
                    if (!streamOrdered)
                    {
                        cuCheck(cuStreamSynchronize(chunkStream));
                    }
                    else
                    {
                        staging->setStream(chunkStream);
                    }
                    mHostCopyChannel->enqueue(chunkStream, std::move(hostPairs), pageBytes, streamOrdered);
                }
                else
                {
                    tasks.clear();
                    for (size_t index = 0; index < batchSize; ++index)
                    {
                        tasks.push_back({base + index * pageBytes,
                            std::get<MemAddress>(
                                srcGroup.slotAddress(toSlotId(pageIndices[offset + index].src)).at(poolIdx))});
                    }
                    // The stream already waits for the source pages' writers; the copy kernel reads host memory over
                    // C2C.
                    staging->setStream(chunkStream);
                    cuCheck(copyHostToDevice(tasks, static_cast<ssize_t>(pageBytes), chunkStream));
                    if (!streamOrdered)
                    {
                        cuCheck(cuStreamSynchronize(chunkStream));
                    }
                }
            }

            // 2. Staging into the destination pages.
            if (dstRange != nullptr)
            {
                ios.clear();
                for (size_t index = 0; index < batchSize; ++index)
                {
                    auto const [donor, remoteAddr] = dstRange->locate(toSlotId(pageIndices[offset + index].dst));
                    ios.push_back(RemoteIo{base + index * pageBytes, donor, remoteAddr});
                }
                // Stream-ordered, starts when the stream has the source bytes in staging; on the host, they are there.
                runRemoteTransfer(dstRange->client(), /*write=*/true, ios, pageBytes, chunkStream, staging);
            }
            else if (dstIsDisk)
            {
                diskTasks.clear();
                diskTasks.reserve(batchSize);
                for (size_t index = 0; index < batchSize; ++index)
                {
                    diskTasks.push_back({dstGroup.slotAddress(toSlotId(pageIndices[offset + index].dst)).at(poolIdx),
                        Address{std::in_place_type<MemAddress>, base + index * pageBytes}});
                }
                // Fenced on chunkStream so the staging lease retires only once DiskIoEngine finishes reading from
                // staging. Reserve evictions (mUnfencedDiskWrites) use kBackground priority so they never preempt
                // critical-path disk reads.
                std::optional<DiskIoPriority> const priorityOverride
                    = mUnfencedDiskWrites ? std::optional<DiskIoPriority>{DiskIoPriority::kBackground} : std::nullopt;
                staging->setStream(chunkStream);
                mCopyEngine->transfer(CacheTier::DISK, CacheTier::HOST_MEM, pageBytes, diskTasks, chunkStream,
                    pageTickets, /*fenceDisk=*/true, priorityOverride);
            }
            else
            {
                bool const useHostCopy
                    = mHostCopyChannel != nullptr && (!streamOrdered || mHostCopyChannel->usesStreamMemOps());
                if (useHostCopy)
                {
                    std::vector<HostCopyChannel::CopyPair> hostPairs;
                    hostPairs.reserve(batchSize);
                    for (size_t index = 0; index < batchSize; ++index)
                    {
                        auto const dstAddr = std::get<MemAddress>(
                            dstGroup.slotAddress(toSlotId(pageIndices[offset + index].dst)).at(poolIdx));
                        hostPairs.push_back(
                            HostCopyChannel::CopyPair{reinterpret_cast<void*>(static_cast<uintptr_t>(dstAddr)),
                                reinterpret_cast<void const*>(static_cast<uintptr_t>(base + index * pageBytes))});
                    }
                    if (streamOrdered)
                    {
                        staging->setStream(chunkStream);
                    }
                    mHostCopyChannel->enqueue(chunkStream, std::move(hostPairs), pageBytes, streamOrdered);
                }
                else
                {
                    tasks.clear();
                    for (size_t index = 0; index < batchSize; ++index)
                    {
                        tasks.push_back(
                            {std::get<MemAddress>(
                                 dstGroup.slotAddress(toSlotId(pageIndices[offset + index].dst)).at(poolIdx)),
                                base + index * pageBytes});
                    }
                    // On the host: the READ above has finished, so handing the lease to the stream needs no
                    // synchronization. Stream-ordered: the lease is the stream's already, and the copy waits for the
                    // READ.
                    staging->setStream(chunkStream);
                    cuCheck(copyHostToDevice(tasks, static_cast<ssize_t>(pageBytes), chunkStream));
                }
            }
            staging.reset();
            if (chunkTempStream.has_value() && !unfencedRemoteToDisk)
            {
                {
                    auto scope = chunkTempStream->enter();
                }
                chunkDoneEvents.push_back(chunkTempStream->takeFinishEvent());
            }
            offset += batchSize;
            remaining -= batchSize;
        }
        if (!chunkDoneEvents.empty())
        {
            std::vector<CUevent> handles;
            handles.reserve(chunkDoneEvents.size());
            for (auto const& ev : chunkDoneEvents)
            {
                handles.push_back(ev.handle());
            }
            streamWaitEvents(reinterpret_cast<CudaStream>(stream), std::move(handles));
        }
    }
}

void StorageManager::copySlotData(LifeCycleId lifeCycle, CacheLevel dstLevel, CacheLevel srcLevel, SlotId dstSlotId,
    SlotId srcSlotId, CUstream stream)
{
    LayerGroupId const batchingLayerGroupId = getMigrationBatchingLayerGroupId(dstLevel, srcLevel, lifeCycle);
    PageIndexPair const pageIndex{slotIdToPageIndexValue(dstSlotId), slotIdToPageIndexValue(srcSlotId)};
    submitMigrationBatch(dstLevel, srcLevel, batchingLayerGroupId, &pageIndex, 1, stream);
}

CacheTier StorageManager::cacheTier(CacheLevel level) const
{
    return mLevels.at(level).cacheTier;
}

void StorageManager::releaseSlot(LifeCycleId lc, CacheLevel level, Slot slot)
{
    PoolGroupIndex pg = getPoolGroupIndex(level, lc);
    mLevels.at(level).storage->release(pg, std::move(slot));
}

void StorageManager::releaseSlot(LifeCycleId lc, CacheLevel level, Slot slot, DiskIoTicket ticket)
{
    PoolGroupIndex const pg = getPoolGroupIndex(level, lc);
    if (ticket != kNoDiskIoTicket && mDiskIo && mDiskIo->engine().query(ticket) == DiskIoStatus::kPending)
    {
        mDeferredReleases.push_back(DeferredRelease{level, pg, std::move(slot), ticket});
        return;
    }
    mLevels.at(level).storage->release(pg, std::move(slot));
}

StorageManager::DiskCopyCounters StorageManager::diskCopyCounters() const noexcept
{
    DiskCopyCounters counters = mDiskCopyCounters;
    counters.retained = mRetainedCopies.size();
    return counters;
}

SlotCount StorageManager::numRetainedCopies(CacheLevel level, std::optional<PoolGroupIndex> pgIdx) const
{
    auto const& counts = mNumRetainedCopies.at(level);
    if (pgIdx.has_value())
    {
        return counts.at(*pgIdx);
    }
    return std::accumulate(counts.begin(), counts.end(), SlotCount{0});
}

SlotCount StorageManager::protectedCopyShare(CacheLevel level, PoolGroupIndex pgIdx) const
{
    float const fraction = mProtectedCopyFractionAt.at(level);
    SlotCount const slots = numSlots(pgIdx, level);
    return fraction >= 1.0F ? slots
                            : static_cast<SlotCount>(static_cast<double>(fraction) * static_cast<double>(slots));
}

void StorageManager::addRetainedCopy(
    Page& page, CacheLevel level, PoolGroupIndex pgIdx, Slot slot, DiskIoTicket inFlightTicket)
{
    // With several disk levels a page may still retain a copy at another level; keep only the newest.
    if (auto it = mRetainedByPage.find(&page); it != mRetainedByPage.end())
    {
        eraseRetainedCopy(it->second, /*waitInFlight=*/false);
        ++mDiskCopyCounters.reclaimed;
        ++mIterRetainedReclaimed;
    }
    mRetainedCopies.push_back(RetainedCopy{&page, level, pgIdx, std::move(slot), false, inFlightTicket});
    try
    {
        mRetainedByPage.emplace(&page, std::prev(mRetainedCopies.end()));
    }
    catch (...)
    {
        // Without its map entry the node would outlive the page; give the slot back instead.
        auto& failedCopy = mRetainedCopies.back();
        if (failedCopy.inFlightTicket != kNoDiskIoTicket && mDiskIo
            && mDiskIo->engine().query(failedCopy.inFlightTicket) == DiskIoStatus::kPending)
        {
            mDeferredReleases.push_back(
                DeferredRelease{level, pgIdx, std::move(failedCopy.slot), failedCopy.inFlightTicket});
        }
        else
        {
            mLevels.at(level).storage->release(pgIdx, std::move(failedCopy.slot));
        }
        mRetainedCopies.pop_back();
        throw;
    }
    ++mNumRetainedCopies.at(level).at(pgIdx);
    ++mDiskCopyCounters.created;
    ++mIterRetainedCreated;
}

bool StorageManager::hasRetainedCopy(Page const& page, CacheLevel level) const noexcept
{
    if (page.ioFailed)
    {
        return false;
    }
    auto const it = mRetainedByPage.find(&page);
    return it != mRetainedByPage.end() && it->second->level == level;
}

bool StorageManager::validateRetainedCopy(Page const& page, CacheLevel level)
{
    auto const it = mRetainedByPage.find(&page);
    if (it == mRetainedByPage.end() || it->second->level != level)
    {
        return false;
    }
    auto& copy = *it->second;
    bool usable = !page.ioFailed;
    if (usable && copy.inFlightTicket != kNoDiskIoTicket && mDiskIo)
    {
        DiskIoStatus const status = mDiskIo->engine().query(copy.inFlightTicket);
        if (status == DiskIoStatus::kOk)
        {
            copy.inFlightTicket = kNoDiskIoTicket;
        }
        else if (status == DiskIoStatus::kFailed)
        {
            usable = false;
        }
    }
    if (!usable)
    {
        eraseRetainedCopy(it->second, /*waitInFlight=*/false);
        ++mDiskCopyCounters.reclaimed;
        ++mIterRetainedReclaimed;
    }
    return usable;
}

std::optional<Slot> StorageManager::takeRetainedCopy(Page const& page, CacheLevel level)
{
    auto it = mRetainedByPage.find(&page);
    if (it == mRetainedByPage.end() || it->second->level != level)
    {
        return std::nullopt;
    }
    if (!validateRetainedCopy(page, level))
    {
        return std::nullopt;
    }
    it = mRetainedByPage.find(&page);
    auto entry = it->second;
    if (entry->inFlightTicket != kNoDiskIoTicket && mDiskIo)
    {
        if (mDiskIo->engine().wait(entry->inFlightTicket) == DiskIoStatus::kFailed)
        {
            eraseRetainedCopy(entry, /*waitInFlight=*/false);
            ++mDiskCopyCounters.reclaimed;
            ++mIterRetainedReclaimed;
            return std::nullopt;
        }
        entry->inFlightTicket = kNoDiskIoTicket;
    }
    Slot slot = std::move(entry->slot);
    --mNumRetainedCopies.at(level).at(entry->pgIdx);
    mRetainedByPage.erase(it);
    mRetainedCopies.erase(entry);
    return slot;
}

bool StorageManager::reserveRetainedCopy(Page const& page, CacheLevel level, bool reserve) noexcept
{
    auto const it = mRetainedByPage.find(&page);
    if (it == mRetainedByPage.end() || it->second->level != level)
    {
        return false;
    }
    it->second->reserved = reserve;
    return true;
}

void StorageManager::eraseRetainedCopy(RetainedCopyList::iterator iter, bool waitInFlight)
{
    if (iter->inFlightTicket != kNoDiskIoTicket && mDiskIo
        && mDiskIo->engine().query(iter->inFlightTicket) == DiskIoStatus::kPending)
    {
        if (waitInFlight)
        {
            mDiskIo->engine().wait(iter->inFlightTicket);
            mLevels.at(iter->level).storage->release(iter->pgIdx, std::move(iter->slot));
        }
        else
        {
            mDeferredReleases.push_back(
                DeferredRelease{iter->level, iter->pgIdx, std::move(iter->slot), iter->inFlightTicket});
        }
    }
    else
    {
        mLevels.at(iter->level).storage->release(iter->pgIdx, std::move(iter->slot));
    }
    --mNumRetainedCopies.at(iter->level).at(iter->pgIdx);
    mRetainedByPage.erase(iter->page);
    mRetainedCopies.erase(iter);
}

void StorageManager::releaseRetainedCopies(CacheLevel level, PoolGroupIndex pgIdx, SlotCount count)
{
    // First reclaim copies whose reads already landed so their disk slots return immediately without waiting.
    for (auto it = mRetainedCopies.begin(); it != mRetainedCopies.end() && count > 0;)
    {
        auto next = std::next(it);
        bool const pending = it->inFlightTicket != kNoDiskIoTicket && mDiskIo
            && mDiskIo->engine().query(it->inFlightTicket) == DiskIoStatus::kPending;
        if (it->level == level && it->pgIdx == pgIdx && !it->reserved && !pending)
        {
            eraseRetainedCopy(it, /*waitInFlight=*/false);
            ++mDiskCopyCounters.reclaimed;
            ++mIterRetainedReclaimed;
            --count;
        }
        it = next;
    }
    // Only if still short, wait on in-flight reads for remaining non-reserved copies so every reclaimed copy
    // yields an immediately usable free slot.
    for (auto it = mRetainedCopies.begin(); it != mRetainedCopies.end() && count > 0;)
    {
        auto next = std::next(it);
        if (it->level == level && it->pgIdx == pgIdx && !it->reserved)
        {
            eraseRetainedCopy(it, /*waitInFlight=*/true);
            ++mDiskCopyCounters.reclaimed;
            ++mIterRetainedReclaimed;
            --count;
        }
        it = next;
    }
}

void StorageManager::releaseAllRetainedCopies(std::optional<CacheLevel> level)
{
    for (auto it = mRetainedCopies.begin(); it != mRetainedCopies.end();)
    {
        auto next = std::next(it);
        if (!level.has_value() || it->level == *level)
        {
            eraseRetainedCopy(it, /*waitInFlight=*/false);
            ++mDiskCopyCounters.reclaimed;
            ++mIterRetainedReclaimed;
        }
        it = next;
    }
}

void StorageManager::onPageDestroyed(Page& page) noexcept
{
    if (mRetainedByPage.empty())
    {
        return;
    }
    KVCM2_POISON_ON_EXCEPT(
        [this, &page]()
        {
            auto const it = mRetainedByPage.find(&page);
            if (it != mRetainedByPage.end())
            {
                eraseRetainedCopy(it->second, /*waitInFlight=*/false);
                ++mDiskCopyCounters.dropped;
                ++mIterRetainedDropped;
            }
        });
}

// ---------------------------------------------------------------------------
// isEvictable
// ---------------------------------------------------------------------------

bool StorageManager::isEvictable(Page const& page, std::optional<CacheLevel> level) const noexcept
{
    PageStatus s = page.status();
    CacheLevel lvl = level.value_or(page.cacheLevel);
    if (s == PageStatus::DROPPABLE && page.isCommitted())
    {
        // A migration batch can outlive checkpoint invalidation. Do not put
        // detached bundle members back in an LRU that would retain their slots.
        auto const& committed = static_cast<CommittedPage const&>(page);
        return committed.block && !committed.block->isOrphan() && committed.block->holdsPage(committed);
    }
    // A held page cannot drop, so it is evictable only with a level below it that still takes pages.
    return s == PageStatus::HELD && lvl < mLastLiveLevel;
}

// ---------------------------------------------------------------------------
// scheduleForEviction / excludeFromEviction
// ---------------------------------------------------------------------------

void StorageManager::scheduleForEviction(Page& page)
{
    // A droppable page on a failed remote level is left unscheduled, so it drops with its last reference.
    if (isEvictable(page) && !(page.status() == PageStatus::DROPPABLE && remoteLevelFailed(page.cacheLevel)))
        mLevels.at(page.cacheLevel).controller.scheduleForEviction(page);
}

void StorageManager::excludeFromEviction(Page& page)
{
    TLLM_CHECK_DEBUG(page.nodeRef.has_value());
    mLevels.at(page.cacheLevel).controller.remove(*page.nodeRef);
}

[[nodiscard]] auto StorageManager::makeEvictionRollbackGuard(
    TypedVec<PoolGroupIndex, std::vector<SharedPtr<Page>>> const& evicted)
{
    std::vector<WeakPtr<Page>> tracker;
    tracker.reserve(std::accumulate(
        evicted.begin(), evicted.end(), size_t{0}, [](size_t acc, auto const& vec) { return acc + vec.size(); }));
    for (auto const& pages : evicted)
    {
        tracker.insert(tracker.end(), pages.begin(), pages.end());
    }
    return FuncGuard(
        [this, tracker = std::move(tracker)]()
        {
            for (auto iter = tracker.rbegin(); iter != tracker.rend(); ++iter)
            {
                auto page = iter->lock();
                if (page && page->hasValidSlot() && !page->scheduledForEviction() && isEvictable(*page))
                {
                    mLevels.at(page->cacheLevel).controller.scheduleForEviction(*page, /*evictFirst=*/true);
                }
            }
        });
}

// ---------------------------------------------------------------------------
// prepareFreeSlots
// ---------------------------------------------------------------------------

void StorageManager::prepareFreeSlots(CacheLevel level, TypedVec<PoolGroupIndex, SlotCount> const& requirements,
    MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder)
{
    reapDiskIo();
    dropPagesOfFailedRemoteLevels();
    for (auto failedBefore = numFailedRemoteClients();; failedBefore = numFailedRemoteClients())
    {
        try
        {
            _prepareFreeSlots(level, requirements, migrationRecorder, dropRecorder);
            return;
        }
        catch (RemoteMemError const&)
        {
            // An eviction WRITE failed the level before pointing any page at it, and the rollback guards put the
            // evicted pages back (kept alive through the unwinding by _prepareFreeSlots' keepAlive): retire the level
            // and evict past it, instead of failing whoever needed the room.
            if (numFailedRemoteClients() == failedBefore)
            {
                throw;
            }
            dropPagesOfFailedRemoteLevels();
        }
    }
}

std::vector<CacheLevel> StorageManager::takeNewlyFailedRemoteLevels()
{
    std::vector<CacheLevel> levels;
    if (std::none_of(mRemoteClients.begin(), mRemoteClients.end(), [](auto const& client) { return client->failed(); }))
    {
        return levels;
    }
    dropPagesOfFailedRemoteLevels();
    for (CacheLevel level{1}; level < numCacheLevels(); ++level)
    {
        if (remoteLevelFailed(level)
            && std::find(mRetiredRemoteLevels.begin(), mRetiredRemoteLevels.end(), level) == mRetiredRemoteLevels.end())
        {
            mRetiredRemoteLevels.push_back(level);
            levels.push_back(level);
        }
    }
    return levels;
}

void StorageManager::_prepareFreeSlots(CacheLevel level, TypedVec<PoolGroupIndex, SlotCount> const& requirements,
    MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder)
{
    TypedVec<CacheLevel, TypedVec<PoolGroupIndex, SlotCount>> goals(numCacheLevels());
    for (CacheLevel lvl{0}; lvl < goals.size(); ++lvl)
    {
        goals[lvl].resize(numPoolGroups(lvl), 0);
    }
    for (PoolGroupIndex pgIdx{0}; pgIdx < requirements.size(); ++pgIdx)
    {
        goals.at(level).at(pgIdx) = requirements.at(pgIdx);
    }

    PagesByLifeCycle fallenPages(numLifeCycles());
    std::vector<SharedPtr<Page>> keepAlive;
    _prepareFreeSlots(goals, level, fallenPages, keepAlive, migrationRecorder, dropRecorder);
}

void StorageManager::forceEvict(
    CacheLevel level, TypedVec<PoolGroupIndex, SlotCount> const& minNumPages, DropRecorder const& dropRecorder)
{
    // Declared before the rollback guard, so that the pages they hold outlive it on failure.
    PagesByLifeCycle fallen(numLifeCycles());
    std::vector<SharedPtr<Page>> keepAlive;
    auto evicted = mLevels.at(level).controller.evict(minNumPages);
    auto rescheduleEvictedPagesOnFailure = makeEvictionRollbackGuard(evicted);

    if (isLastLiveLevel(level))
    {
        // Last level: all evicted pages must be DROPPABLE (they get dropped, not migrated).
        for (auto const& pages : evicted)
        {
            for (auto const& page : pages)
            {
                TLLM_CHECK_DEBUG_WITH_INFO(page->status() == PageStatus::DROPPABLE, "Corrupted eviction controller");
            }
            mLastLevelDroppedPages += pages.size();
        }
        if (dropRecorder)
        {
            for (auto const& pages : evicted)
            {
                if (!pages.empty())
                {
                    dropRecorder(pages, level);
                }
            }
        }
        rescheduleEvictedPagesOnFailure.cancel();
        return;
    }

    TypedVec<CacheLevel, TypedVec<PoolGroupIndex, SlotCount>> goals(numCacheLevels());
    for (CacheLevel lvl{0}; lvl < goals.size(); ++lvl)
    {
        goals[lvl].resize(numPoolGroups(lvl), 0);
    }
    CacheLevel nextLvl = level + 1;

    for (PoolGroupIndex pgIdx{0}; pgIdx < evicted.size(); ++pgIdx)
    {
        for (auto& sp : evicted.at(pgIdx))
        {
            LifeCycleId const lifeCycle = sp->lifeCycle;
            fallen.at(lifeCycle).push_back(std::move(sp));
        }
    }
    sortFallenPagesByPriority(fallen);
    _prepareFreeSlots(goals, nextLvl, fallen, keepAlive, MigrationRecorder{}, dropRecorder);
    rescheduleEvictedPagesOnFailure.cancel();
}

// ---------------------------------------------------------------------------
// _prepareFreeSlots (recursive)
// ---------------------------------------------------------------------------

void StorageManager::_prepareFreeSlots(TypedVec<CacheLevel, TypedVec<PoolGroupIndex, SlotCount>>& goals,
    CacheLevel lvlId, PagesByLifeCycle& fallenPages, std::vector<SharedPtr<Page>>& keepAlive,
    MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder)
{
    if (TLLM_UNLIKELY(gDebug))
    {
        TLLM_CHECK_WITH_INFO(goals.size() == numCacheLevels(), "goals.rows must equal numCacheLevels");
        for (CacheLevel level{0}; level < goals.size(); ++level)
        {
            TLLM_CHECK_DEBUG_WITH_INFO(
                goals[level].size() == numPoolGroups(level), "goals row must match the level's pool groups");
        }
        TLLM_CHECK_DEBUG_WITH_INFO(fallenPages.size() == numLifeCycles(), "fallenPages must be lifecycle-keyed");
        for (LifeCycleId lifeCycle{0}; lifeCycle < fallenPages.size(); ++lifeCycle)
        {
            TLLM_CHECK_DEBUG_WITH_INFO(std::all_of(fallenPages[lifeCycle].begin(), fallenPages[lifeCycle].end(),
                                           [lifeCycle](auto const& page) { return page->lifeCycle == lifeCycle; }),
                "Fallen page stored under the wrong lifecycle");
        }
    }

    TLLM_CHECK_DEBUG_WITH_INFO(std::all_of(fallenPages.begin(), fallenPages.end(),
                                   [lvlId](auto const& pages) {
                                       return std::all_of(pages.begin(), pages.end(),
                                           [lvlId](auto const& p) { return p->cacheLevel < lvlId; });
                                   }),
        "Fallen pages must come from upper cache levels");

    auto& lvl = mLevels.at(lvlId);
    auto& storage = *lvl.storage;
    auto& ctrl = lvl.controller;
    // Pages stop at the last live level: below it are only failed remote levels, which take none. The held pages
    // falling to it are reserved there, as at the last level; nothing recurses into the failed levels.
    bool const isLast = isLastLiveLevel(lvlId);
    // A failed remote level counts as full with nothing to evict: pages fall past it, or drop after the last level.
    bool const isFailed = remoteLevelFailed(lvlId);
    auto const& grouping = poolGroupMapping(lvlId);

    auto countPages = [&](PoolGroupIndex pgIdx, PagesByLifeCycle const& pagesByLifeCycle)
    {
        auto const lifeCycles = grouping.lifeCycles(pgIdx);
        return std::accumulate(lifeCycles.begin(), lifeCycles.end(), SlotCount{0},
            [&](SlotCount count, LifeCycleId lifeCycle)
            { return count + slotCountValueFromSize(pagesByLifeCycle.at(lifeCycle).size()); });
    };

    // Keep-on-read: a fallen page whose copy is retained at this level takes that slot back and needs no free slot.
    // Reserve those copies, then reclaim other retained copies only for what eviction cannot cover.
    PagesByLifeCycle keptPages(numLifeCycles());
    bool keptPagesAccepted = false;
    auto unreserveKeptPages = FuncGuard(
        [&]()
        {
            for (LifeCycleId lifeCycle{0}; lifeCycle < keptPages.size(); ++lifeCycle)
            {
                for (auto& page : keptPages.at(lifeCycle))
                {
                    reserveRetainedCopy(*page, lvlId, /*reserve=*/false);
                    if (!keptPagesAccepted)
                    {
                        try
                        {
                            fallenPages.at(lifeCycle).push_back(std::move(page));
                        }
                        catch (std::exception const&)
                        {
                            // Out of memory while unwinding: the page is dropped, as it would be without the guard.
                        }
                    }
                }
            }
        });
    if (numRetainedCopies(lvlId) > 0)
    {
        for (LifeCycleId lifeCycle{0}; lifeCycle < fallenPages.size(); ++lifeCycle)
        {
            auto& pages = fallenPages.at(lifeCycle);
            PageQueue remaining;
            while (!pages.empty())
            {
                auto page = std::move(pages.front());
                pages.pop_front();
                if (validateRetainedCopy(*page, lvlId) && reserveRetainedCopy(*page, lvlId, /*reserve=*/true))
                {
                    keptPages.at(lifeCycle).push_back(std::move(page));
                }
                else
                {
                    remaining.push_back(std::move(page));
                }
            }
            pages = std::move(remaining);
        }
        for (PoolGroupIndex pgIdx{0}; pgIdx < numPoolGroups(lvlId); ++pgIdx)
        {
            SlotCount const required = goals.at(lvlId).at(pgIdx) + countPages(pgIdx, fallenPages);
            // Copies beyond the tier's protected share give way first, before any page whose only copy is here.
            if (SlotCount const free = storage.numFreeSlots(pgIdx); required > free)
            {
                SlotCount const copies = numRetainedCopies(lvlId, pgIdx);
                if (SlotCount const share = protectedCopyShare(lvlId, pgIdx); copies > share)
                {
                    releaseRetainedCopies(lvlId, pgIdx, std::min(copies - share, required - free));
                }
            }
            // Within the share: at the last level, disk-only LRU pages drop with no I/O and are older than retained
            // copies whose pages still live in a hotter level, so evict disk-only pages first and reclaim copies only
            // for the shortfall. At non-last levels, reclaim duplicates before migrating pages down.
            SlotCount const available
                = storage.numFreeSlots(pgIdx) + (isLast ? ctrl.numEvictablePages(pgIdx) : SlotCount{0});
            if (required > available)
            {
                releaseRetainedCopies(lvlId, pgIdx, required - available);
            }
        }
        if (isLast)
        {
            // Held pages must fit at the last level. A reserved copy of a droppable page only saves that page a
            // write, so when held pages need the room, give the copy up.
            bool movedKeptPages = false;
            for (PoolGroupIndex pgIdx{0}; pgIdx < numPoolGroups(lvlId); ++pgIdx)
            {
                SlotCount heldNeed = goals.at(lvlId).at(pgIdx);
                for (LifeCycleId lifeCycle : grouping.lifeCycles(pgIdx))
                {
                    for (auto const& page : fallenPages.at(lifeCycle))
                    {
                        if (page->status() == PageStatus::HELD)
                        {
                            ++heldNeed;
                        }
                    }
                }
                SlotCount room = storage.numFreeSlots(pgIdx) + ctrl.numEvictablePages(pgIdx);
                for (LifeCycleId lifeCycle : grouping.lifeCycles(pgIdx))
                {
                    auto& kept = keptPages.at(lifeCycle);
                    for (auto it = kept.begin(); it != kept.end() && room < heldNeed;)
                    {
                        if ((*it)->status() == PageStatus::HELD)
                        {
                            ++it;
                            continue;
                        }
                        if (auto found = mRetainedByPage.find(it->get()); found != mRetainedByPage.end())
                        {
                            eraseRetainedCopy(found->second, /*waitInFlight=*/true);
                            ++mDiskCopyCounters.reclaimed;
                            ++mIterRetainedReclaimed;
                            ++room;
                        }
                        fallenPages.at(lifeCycle).push_back(std::move(*it));
                        it = kept.erase(it);
                        movedKeptPages = true;
                    }
                }
            }
            if (movedKeptPages)
            {
                sortFallenPagesByPriority(fallenPages);
            }
        }
    }

    TypedVec<PoolGroupIndex, SlotCount> numToEvict(numPoolGroups(lvlId), 0);
    PagesByLifeCycle heldPages(numLifeCycles());
    bool const dropDroppableAtDisk = isLast && cacheTier(lvlId) == CacheTier::DISK && !mUnfencedDiskWrites
        && mDiskIo != nullptr && mMaxPendingWriteBytes > 0
        && mDiskIo->engine().pendingWriteBytes() >= mMaxPendingWriteBytes;

    for (PoolGroupIndex pgIdx{0}; pgIdx < numToEvict.size(); ++pgIdx)
    {
        SlotCount const goal = goals.at(lvlId).at(pgIdx);
        SlotCount const oldFree = isFailed ? 0 : storage.numFreeSlots(pgIdx);
        SlotCount const evictableCount = isFailed ? 0 : ctrl.numEvictablePages(pgIdx);

        SlotCount fallenHeld = 0;
        if (isLast)
        {
            for (LifeCycleId lifeCycle : grouping.lifeCycles(pgIdx))
            {
                auto& pages = fallenPages.at(lifeCycle);
                auto& held = heldPages.at(lifeCycle);
                PageQueue remaining;
                while (!pages.empty())
                {
                    auto page = std::move(pages.front());
                    pages.pop_front();
                    (page->status() == PageStatus::HELD ? held : remaining).push_back(std::move(page));
                }
                pages = std::move(remaining);
            }
            fallenHeld = countPages(pgIdx, heldPages);

            if (fallenHeld > oldFree + evictableCount)
            {
                throw OutOfPagesError(
                    "Too many held pages falling to last-level cache for group " + std::to_string(pgIdx.value()));
            }
        }

        SlotCount const fallen = dropDroppableAtDisk ? fallenHeld : (fallenHeld + countPages(pgIdx, fallenPages));
        SlotCount const required = goal + fallen;
        SlotCount const shortage = required > oldFree ? required - oldFree : 0;
        numToEvict.at(pgIdx) = std::min(shortage, evictableCount);

        if (oldFree + evictableCount < fallenHeld + goal)
        {
            throw OutOfPagesError("Impossible to meet free-slot goal " + std::to_string(goal) + " for group "
                + std::to_string(pgIdx.value()));
        }
    }

    auto evicted = ctrl.evict(numToEvict);
    auto rescheduleEvictedPagesOnFailure = makeEvictionRollbackGuard(evicted);
    TypedVec<LifeCycleId, std::vector<SharedPtr<Page>>> acceptedPages(numLifeCycles());

    auto acceptFallenPages = [&](PoolGroupIndex pgIdx, SlotCount count)
    {
        auto const lifeCycles = grouping.lifeCycles(pgIdx);
        auto backPriority = [&](LifeCycleId lifeCycle) -> std::optional<Priority>
        {
            auto const& fallen = fallenPages.at(lifeCycle);
            return fallen.empty() ? std::nullopt : std::optional<Priority>{fallen.back()->priority};
        };
        while (count > 0)
        {
            auto const bestLifeCycle = std::max_element(lifeCycles.begin(), lifeCycles.end(),
                [&](LifeCycleId lhs, LifeCycleId rhs) { return backPriority(lhs) < backPriority(rhs); });
            TLLM_CHECK_DEBUG(bestLifeCycle != lifeCycles.end() && backPriority(*bestLifeCycle).has_value());
            Priority const bestPriority = *backPriority(*bestLifeCycle);
            for (LifeCycleId lifeCycle : lifeCycles)
            {
                auto& fallen = fallenPages.at(lifeCycle);
                auto matchingBegin = std::lower_bound(fallen.begin(), fallen.end(), bestPriority,
                    [](auto const& page, Priority priority) { return page->priority < priority; });
                SlotCount const numAccepted
                    = std::min(count, slotCountValueFromSize(std::distance(matchingBegin, fallen.end())));
                matchingBegin = fallen.end() - numAccepted;
                auto& accepted = acceptedPages.at(lifeCycle);
                accepted.insert(
                    accepted.end(), std::make_move_iterator(matchingBegin), std::make_move_iterator(fallen.end()));
                fallen.erase(matchingBegin, fallen.end());
                count -= numAccepted;
                if (count == 0)
                {
                    break;
                }
            }
        }
    };

    for (PoolGroupIndex pgIdx{0}; pgIdx < evicted.size(); ++pgIdx)
    {
        auto& ev = evicted.at(pgIdx);
        SlotCount const oldFree = isFailed ? 0 : storage.numFreeSlots(pgIdx);
        SlotCount const numEvicted = slotCountValueFromSize(ev.size());
        SlotCount freeAfterEviction{};

        if (isLast)
        {
            TLLM_CHECK_DEBUG_WITH_INFO(
                std::all_of(ev.begin(), ev.end(), [](auto const& p) { return p->status() == PageStatus::DROPPABLE; }),
                "Evicted page at last level must be DROPPABLE");
            if (dropRecorder && !ev.empty())
            {
                dropRecorder(ev, lvlId);
            }
            mLastLevelDroppedPages += ev.size();
            ev.clear();

            freeAfterEviction = isFailed ? 0 : storage.numFreeSlots(pgIdx);
            TLLM_CHECK_DEBUG(freeAfterEviction >= numEvicted + oldFree);
            TLLM_CHECK_DEBUG_WITH_INFO(
                countPages(pgIdx, heldPages) <= freeAfterEviction, "held_pages count exceeds new free slot count");
        }
        else
        {
            freeAfterEviction = oldFree + numEvicted;
        }

        SlotCount const goal = goals.at(lvlId).at(pgIdx);
        SlotCount const availableAfterGoal = freeAfterEviction > goal ? freeAfterEviction - goal : 0;
        SlotCount const numHeld = isLast ? countPages(pgIdx, heldPages) : SlotCount{0};
        TLLM_CHECK_DEBUG(numHeld <= availableAfterGoal);
        SlotCount const numAccepted = dropDroppableAtDisk
            ? SlotCount{0}
            : std::min(availableAfterGoal - numHeld, countPages(pgIdx, fallenPages));
        acceptFallenPages(pgIdx, numAccepted);

        if (isLast)
        {
            for (LifeCycleId lifeCycle : grouping.lifeCycles(pgIdx))
            {
                auto& accepted = acceptedPages.at(lifeCycle);
                auto& held = heldPages.at(lifeCycle);
                accepted.insert(
                    accepted.end(), std::make_move_iterator(held.begin()), std::make_move_iterator(held.end()));
                held.clear();
                auto& rejected = fallenPages.at(lifeCycle);
                // Fallen pages the last level has no room for are dropped.
                mLastLevelDroppedPages += rejected.size();
                if (dropRecorder && !rejected.empty() && !isLastLevel(lvlId))
                {
                    // Above failed trailing levels these droppable pages would have been migrated down: count them
                    // as dropped from the level they leave. At the last level, rejected pages are cleared below
                    // without a drop record.
                    std::map<CacheLevel, std::vector<SharedPtr<Page>>> byLevel;
                    for (auto const& page : rejected)
                    {
                        byLevel[page->cacheLevel].push_back(page);
                    }
                    for (auto const& [fromLevel, pages] : byLevel)
                    {
                        dropRecorder(pages, fromLevel);
                    }
                }
                rejected.clear();
            }
        }
        else
        {
            // Pages evicted from this level fall before rejected incoming pages so that the latter are accepted first.
            for (auto iter = ev.rbegin(); iter != ev.rend(); ++iter)
            {
                LifeCycleId const lifeCycle = (*iter)->lifeCycle;
                fallenPages.at(lifeCycle).push_front(std::move(*iter));
            }
            ev.clear();
        }
    }

    // The accepted pages live only in this frame from here on (the eviction lists let go of them): if a migration
    // below or here throws, they would die before the rollback guards of this frame and the ones above run.
    for (auto const& pages : acceptedPages)
    {
        keepAlive.insert(keepAlive.end(), pages.begin(), pages.end());
    }
    if (!isLast)
    {
        sortFallenPagesByPriority(fallenPages);
        _prepareFreeSlots(goals, lvlId + 1, fallenPages, keepAlive, migrationRecorder, dropRecorder);
    }

    TLLM_CHECK_DEBUG_WITH_INFO(
        std::all_of(fallenPages.begin(), fallenPages.end(), [](auto const& fp) { return fp.empty(); }),
        "All fallen pages must be consumed after level loop");

    for (LifeCycleId lifeCycle{0}; lifeCycle < keptPages.size(); ++lifeCycle)
    {
        auto& accepted = acceptedPages.at(lifeCycle);
        accepted.insert(accepted.end(), keptPages.at(lifeCycle).begin(), keptPages.at(lifeCycle).end());
    }
    keptPagesAccepted = true;

    for (PoolGroupIndex pgIdx{0}; pgIdx < grouping.numPoolGroups(); ++pgIdx)
    {
        std::map<MigrationBatchKey, std::vector<SharedPtr<Page>>> migrationBatches;
        for (LifeCycleId lifeCycle : grouping.lifeCycles(pgIdx))
        {
            auto& pages = acceptedPages.at(lifeCycle);
            for (auto& page : pages)
            {
                TLLM_CHECK_DEBUG(page->lifeCycle == lifeCycle);
                LayerGroupId const batchingLayerGroupId
                    = getMigrationBatchingLayerGroupId(lvlId, page->cacheLevel, lifeCycle);
                migrationBatches[{page->cacheLevel, batchingLayerGroupId}].push_back(std::move(page));
            }
            pages.clear();
        }
        for (auto& [batchKey, pages] : migrationBatches)
        {
            CacheLevel const srcLevel = batchKey.first;
            _batchedMigrate(lvlId, srcLevel, pages, /*updateSrc=*/true, migrationRecorder);
            for (auto const& page : pages)
            {
                scheduleForEviction(*page);
            }
        }
    }
    rescheduleEvictedPagesOnFailure.cancel();
}

// ---------------------------------------------------------------------------
// _batchedMigrate
// ---------------------------------------------------------------------------

LayerGroupId StorageManager::getMigrationBatchingLayerGroupId(
    CacheLevel dstLevel, CacheLevel srcLevel, LifeCycleId lifeCycle) const
{
    bool const srcIsHot = srcLevel == kHotLevel;
    bool const dstIsHot = dstLevel == kHotLevel;
    if (srcIsHot != dstIsHot)
    {
        return mBatchingLayerGroupIds.at(lifeCycle);
    }

    auto const& srcGrouping = poolGroupMapping(srcLevel);
    auto const lifeCycles = srcGrouping.lifeCycles(srcGrouping.poolGroup(lifeCycle));
    TLLM_CHECK_DEBUG(lifeCycles.size() > 0);
    LayerGroupId const batchingLayerGroupId = lifeCycles[0];
    TLLM_CHECK_DEBUG(getPoolGroupIndex(dstLevel, batchingLayerGroupId) == getPoolGroupIndex(dstLevel, lifeCycle));
    return batchingLayerGroupId;
}

std::optional<std::vector<Slot>> StorageManager::_batchedMigrate(CacheLevel dstLevel, CacheLevel srcLevel,
    std::vector<SharedPtr<Page>> const& srcPages, bool updateSrc, MigrationRecorder const& migrationRecorder,
    bool defrag)
{
    TLLM_CHECK_DEBUG(defrag || dstLevel != srcLevel);
    if (srcPages.empty())
    {
        if (migrationRecorder && !defrag)
        {
            migrationRecorder(srcPages, {}, srcLevel, dstLevel);
        }
        return updateSrc ? std::nullopt : std::optional<std::vector<Slot>>{std::in_place};
    }

    if (updateSrc && !defrag
        && std::any_of(
            srcPages.begin(), srcPages.end(), [](auto const& page) { return page->status() == PageStatus::LOCKED; }))
        throw LogicError("Cannot migrate a locked page between storage levels");

    // The source data must be complete before anything reads it, and a fenced migration has no GPU
    // event to wait on for an unfenced transfer.
    waitForPageIo(srcPages);

    SlotCount const numSlots = slotCountValueFromSize(srcPages.size());
    LifeCycleId const firstLifeCycle = srcPages.front()->lifeCycle;
    LayerGroupId const batchingLayerGroupId = getMigrationBatchingLayerGroupId(dstLevel, srcLevel, firstLifeCycle);
    PoolGroupIndex const srcPgIdx = getPoolGroupIndex(srcLevel, batchingLayerGroupId);
    PoolGroupIndex const dstPgIdx = getPoolGroupIndex(dstLevel, batchingLayerGroupId);
    TLLM_CHECK_DEBUG(std::all_of(srcPages.begin(), srcPages.end(),
        [this, srcLevel, dstLevel, srcPgIdx, dstPgIdx, batchingLayerGroupId](auto const& page)
        {
            return getPoolGroupIndex(srcLevel, page->lifeCycle) == srcPgIdx
                && getPoolGroupIndex(dstLevel, page->lifeCycle) == dstPgIdx
                && getMigrationBatchingLayerGroupId(dstLevel, srcLevel, page->lifeCycle) == batchingLayerGroupId;
        }));
    auto& srcPoolGroup = poolGroup(srcLevel, srcPgIdx);
    auto& dstPoolGroup = poolGroup(dstLevel, dstPgIdx);

    // Keep-on-read: pages with a retained copy at dstLevel take that slot back and skip the copy.
    std::vector<Slot> dstSlots(srcPages.size());
    std::vector<char> reusedCopy(srcPages.size(), 0);
    SlotCount numNewSlots = numSlots;
    uint64_t unusedTakenCopies = 0;
    try
    {
        if (updateSrc && !defrag && !mRetainedByPage.empty())
        {
            // Validate and check room before taking any copy so a failure cannot lose retained slots.
            SlotCount numUsable = 0;
            for (auto const& page : srcPages)
            {
                if (validateRetainedCopy(*page, dstLevel))
                {
                    ++numUsable;
                }
            }
            if (dstPoolGroup.numFreeSlots() < numSlots - numUsable)
            {
                throw OutOfPagesError("Not enough free slots for migration");
            }
            for (std::size_t i = 0; i < srcPages.size(); ++i)
            {
                if (auto kept = takeRetainedCopy(*srcPages.at(i), dstLevel))
                {
                    dstSlots.at(i) = std::move(*kept);
                    reusedCopy.at(i) = 1;
                    --numNewSlots;
                    ++unusedTakenCopies;
                }
            }
        }
        if (dstPoolGroup.numFreeSlots() < numNewSlots)
        {
            throw OutOfPagesError("Not enough free slots for migration");
        }
        if (numNewSlots > 0)
        {
            auto freshSlots = dstPoolGroup.allocateMultiple(numNewSlots);
            // A15: allocated slot count must match the request.
            TLLM_CHECK_DEBUG_WITH_INFO(
                slotCountValueFromSize(freshSlots.size()) == numNewSlots, "dst_slots size mismatch");
            std::size_t nextFresh = 0;
            for (std::size_t i = 0; i < srcPages.size(); ++i)
            {
                if (!reusedCopy.at(i))
                {
                    dstSlots.at(i) = std::move(freshSlots.at(nextFresh++));
                }
            }
        }
        bool const srcIsDisk = cacheTier(srcLevel) == CacheTier::DISK;
        bool const dstIsDisk = cacheTier(dstLevel) == CacheTier::DISK;
        bool const touchesDisk = srcIsDisk || dstIsDisk;
        bool const retainSrcCopy
            = updateSrc && !defrag && dstLevel < srcLevel && srcIsDisk && mKeepCopyAfterRestoreAt.at(srcLevel) != 0;
        // Host/disk and remote/disk transfers in the background scopes leave every stream free to run ahead: a stream
        // parked on disk I/O would stall the streams sharing its hardware connection.
        bool const unfenced = updateSrc && !defrag
            && ((srcIsDisk && cacheTier(dstLevel) == CacheTier::HOST_MEM && mUnfencedDiskReads)
                || (dstIsDisk
                    && (cacheTier(srcLevel) == CacheTier::HOST_MEM || cacheTier(srcLevel) == CacheTier::REMOTE)
                    && mUnfencedDiskWrites));

        thread_local std::vector<PageIndexPair> pageIndices;
        pageIndices.clear();
        pageIndices.reserve(static_cast<size_t>(numNewSlots));
        std::vector<CUevent> priorEvents;
        priorEvents.reserve(2 * static_cast<size_t>(numNewSlots));
        for (std::size_t i = 0; i < srcPages.size(); ++i)
        {
            TLLM_CHECK_DEBUG(defrag || !srcPages.at(i)->scheduledForEviction());
            if (reusedCopy.at(i))
            {
                continue;
            }
            pageIndices.push_back(PageIndexPair{
                slotIdToPageIndexValue(dstSlots.at(i).slotId()), slotIdToPageIndexValue(srcPages.at(i)->slotId())});
            priorEvents.push_back(srcPages.at(i)->readyEvent.handle());
            priorEvents.push_back(dstSlots.at(i).readyEvent.handle());
        }

        std::vector<DiskIoTicket> pageTickets;
        if (!pageIndices.empty())
        {
            TemporaryCudaStream tempStream(std::move(priorEvents));
            auto updateReadyEvents = FuncGuard(
                [&]()
                {
                    auto const finishEvent = tempStream.takeFinishEvent();
                    for (std::size_t i = 0; i < srcPages.size(); ++i)
                    {
                        if (!reusedCopy.at(i))
                        {
                            dstSlots.at(i).readyEvent = finishEvent;
                            srcPages.at(i)->readyEvent = finishEvent;
                        }
                    }
                });
            {
                auto scope = tempStream.enter();
                CUstream const stream = tempStream.get();
                submitMigrationBatch(dstLevel, srcLevel, batchingLayerGroupId, pageIndices.data(), pageIndices.size(),
                    stream, touchesDisk ? &pageTickets : nullptr, !unfenced);
            }
            updateReadyEvents.run();
            TLLM_CHECK_DEBUG(pageTickets.empty() || pageTickets.size() == pageIndices.size());
        }

        constexpr size_t kMaxRetainedPageIndexPairs = (1u << 20u) / sizeof(PageIndexPair);
        if (pageIndices.capacity() > kMaxRetainedPageIndexPairs)
        {
            std::vector<PageIndexPair>().swap(pageIndices);
        }
        if (migrationRecorder && !defrag)
        {
            migrationRecorder(srcPages, dstSlots, srcLevel, dstLevel);
        }
        std::set<std::pair<std::string, int>> emittedCacheLevelUpdates;
        bool const emitCacheLevelUpdates
            = updateSrc && !defrag && srcLevel != dstLevel && static_cast<bool>(mEventSink);
        std::vector<SharedPtr<Page>> ioPages;
        if (updateSrc && !pageTickets.empty())
        {
            ioPages.reserve(pageTickets.size());
        }
        std::size_t submittedIdx = 0;
        for (std::size_t i = 0; i < srcPages.size(); ++i)
        {
            if (updateSrc)
            {
                bool wasScheduled = srcPages.at(i)->scheduledForEviction();
                if (wasScheduled)
                    excludeFromEviction(*srcPages.at(i));
                // Replace the page's source slot with its destination. The source slot is released, deferred for
                // an unfenced transfer, or kept as a retained disk copy.
                Slot srcSlot = srcPages.at(i)->exchangeSlot(std::move(dstSlots.at(i)));
                srcPages.at(i)->cacheLevel = dstLevel;
                if (reusedCopy.at(i))
                {
                    --unusedTakenCopies;
                    ++mDiskCopyCounters.reused;
                    ++mIterRetainedReused;
                    // No disk write read the source slot, so it can return immediately with its prior readyEvent.
                    srcPoolGroup.release(std::move(srcSlot));
                    srcPages.at(i)->diskIoTicket = kNoDiskIoTicket;
                }
                else
                {
                    DiskIoTicket const ticket = pageTickets.empty() ? kNoDiskIoTicket : pageTickets.at(submittedIdx++);
                    if (!pageTickets.empty())
                    {
                        ioPages.push_back(srcPages.at(i));
                    }
                    if (retainSrcCopy && hasFinalContent(*srcPages.at(i)))
                    {
                        DiskIoTicket const copyTicket = unfenced ? ticket : kNoDiskIoTicket;
                        addRetainedCopy(*srcPages.at(i), srcLevel, srcPgIdx, std::move(srcSlot), copyTicket);
                    }
                    else if (unfenced)
                    {
                        mDeferredReleases.push_back(DeferredRelease{srcLevel, srcPgIdx, std::move(srcSlot), ticket});
                    }
                    else
                    {
                        srcPoolGroup.release(std::move(srcSlot));
                    }
                    if (!pageTickets.empty())
                    {
                        // A fenced write needs no ticket: readyEvent covers it and its batch record reports a
                        // failure. A read keeps one either way, so that pollDiskReads() can report success.
                        srcPages.at(i)->diskIoTicket = srcIsDisk || unfenced ? ticket : kNoDiskIoTicket;
                    }
                }
                if (emitCacheLevelUpdates && srcPages.at(i)->isCommitted())
                {
                    auto const& page = static_cast<CommittedPage const&>(*srcPages.at(i));
                    Block const* block = page.block;
                    std::string const blockKey = block
                        ? std::string(reinterpret_cast<char const*>(block->key.data()), block->key.size())
                        : std::string{};
                    if (block && !block->isOrphan()
                        && emittedCacheLevelUpdates.insert({blockKey, page.lifeCycle.value()}).second)
                    {
                        mEventSink->addCacheLevelUpdated(block->key, srcLevel, dstLevel, page.lifeCycle);
                    }
                }
                if (wasScheduled)
                    scheduleForEviction(*srcPages.at(i));
            }
        }
        if (updateSrc && !pageTickets.empty())
        {
            recordDiskBatch(ioPages, pageTickets, srcIsDisk);
        }
        return updateSrc ? std::nullopt : std::optional<std::vector<Slot>>{std::move(dstSlots)};
    }
    catch (...)
    {
        for (auto& s : dstSlots)
        {
            if (s.hasValidSlot())
            {
                dstPoolGroup.release(std::move(s));
            }
        }
        mDiskCopyCounters.reclaimed += unusedTakenCopies;
        mIterRetainedReclaimed += unusedTakenCopies;
        throw;
    }
}

// ---------------------------------------------------------------------------
// batchedMigrate
// ---------------------------------------------------------------------------

void StorageManager::batchedMigrate(
    CacheLevel dstLevel, std::vector<SharedPtr<Page>> const& pages, MigrationRecorder const& migrationRecorder)
{
    reapDiskIo();
    std::map<MigrationBatchKey, std::vector<SharedPtr<Page>>> groups;
    std::set<Page*> seen;
    for (auto const& page : pages)
    {
        if (page->cacheLevel == dstLevel || !seen.insert(page.get()).second)
        {
            continue;
        }
        CacheLevel const srcLevel = page->cacheLevel;
        groups[{srcLevel, getMigrationBatchingLayerGroupId(dstLevel, srcLevel, page->lifeCycle)}].push_back(page);
    }
    for (auto& [key, group] : groups)
    {
        _batchedMigrate(dstLevel, key.first, group, /*updateSrc=*/true, migrationRecorder);
    }
}

void StorageManager::offloadSparsePages(KvCache& requestingCache, std::vector<SharedPtr<Page>> const& pages,
    MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder)
{
    if (requestingCache.storageManager() != this)
    {
        throw LogicError("Offload pages and requesting cache must belong to the same manager");
    }
    _migrateLockedSparsePages(
        requestingCache.cudaStream(), kSparseHistoryLevel, pages, &requestingCache, migrationRecorder, dropRecorder);
}

void StorageManager::promoteSparsePages(CUstream stream, std::vector<SharedPtr<Page>> const& pages,
    MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder)
{
    _migrateLockedSparsePages(stream, kHotLevel, pages, nullptr, migrationRecorder, dropRecorder);
}

void StorageManager::_migrateLockedSparsePages(CUstream stream, CacheLevel dstLevel,
    std::vector<SharedPtr<Page>> const& pages, KvCache const* offloadingCache,
    MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder)
{
    waitForPageIo(pages);
    CacheLevel const srcLevel = dstLevel == kHotLevel ? kSparseHistoryLevel : kHotLevel;

    struct MigrationBatch
    {
        std::vector<SharedPtr<Page>> srcPages;
        std::vector<SharedPtr<UniqPageLock>> srcPageLocks;
        std::vector<Slot> dstSlots;
        std::vector<PageIndexPair> srcDstPageIndices;
    };

    std::map<LayerGroupId, MigrationBatch> batches;
    std::set<Page*> seen;
    std::set<CUstream> ownerStreams;
    for (auto const& page : pages)
    {
        if (!page || page->manager != this)
        {
            throw LogicError("Sparse migration pages must belong to the same manager");
        }
        if (!seen.insert(page.get()).second)
        {
            continue;
        }
        auto holder = page->holder.lock();
        auto lock = holder ? holder->uniqLock.lock() : nullptr;
        if (!lock)
        {
            throw LogicError("Sparse migration requires a locked page");
        }
        if (offloadingCache)
        {
            lock->prepareSparseOffload(*offloadingCache);
        }
        else
        {
            lock->prepareSparsePromotion();
        }
        if (page->cacheLevel == dstLevel)
        {
            continue;
        }
        auto& batch = batches[getMigrationBatchingLayerGroupId(dstLevel, srcLevel, page->lifeCycle)];
        batch.srcPages.push_back(page);
        for (auto const& owner : lock->owners())
        {
            ownerStreams.insert(owner.kvCache->cudaStream());
        }
        batch.srcPageLocks.push_back(std::move(lock));
    }
    if (batches.empty())
    {
        return;
    }

    TypedVec<PoolGroupIndex, SlotCount> requirements(numPoolGroups(dstLevel), 0);
    for (auto const& [layerGroup, batch] : batches)
    {
        requirements[getPoolGroupIndex(dstLevel, layerGroup)] += slotCountValueFromSize(batch.srcPages.size());
    }
    prepareFreeSlots(dstLevel, requirements, migrationRecorder, dropRecorder);
    auto releaseDestinations = FuncGuard(
        [&]()
        {
            for (auto& [layerGroup, batch] : batches)
            {
                for (auto& slot : batch.dstSlots)
                {
                    if (slot.hasValidSlot())
                    {
                        releaseSlot(layerGroup, dstLevel, std::move(slot));
                    }
                }
            }
        });
    for (auto& [layerGroup, batch] : batches)
    {
        auto& pool = poolGroup(dstLevel, getPoolGroupIndex(dstLevel, layerGroup));
        batch.dstSlots = pool.allocateMultiple(slotCountValueFromSize(batch.srcPages.size()));
        batch.srcDstPageIndices.reserve(batch.srcPages.size());
        for (size_t i = 0; i < batch.srcPages.size(); ++i)
        {
            batch.srcDstPageIndices.push_back({.dst = slotIdToPageIndexValue(batch.dstSlots[i].slotId()),
                .src = slotIdToPageIndexValue(batch.srcPages[i]->slotId())});
        }
    }

    auto const cudaStream = reinterpret_cast<CudaStream>(stream);
    std::vector<CachedCudaEvent> ownerEvents;
    ownerEvents.reserve(ownerStreams.size());
    for (auto const ownerStream : ownerStreams)
    {
        ownerEvents.emplace_back(reinterpret_cast<CudaStream>(ownerStream));
        ownerEvents.back().waitInStream(cudaStream);
    }
    for (auto const& [layerGroup, batch] : batches)
    {
        for (size_t i = 0; i < batch.srcPages.size(); ++i)
        {
            batch.srcPages[i]->readyEvent.waitInStream(cudaStream);
            batch.dstSlots[i].readyEvent.waitInStream(cudaStream);
            for (auto const& event : batch.srcPageLocks[i]->finishEvents)
            {
                event.waitInStream(cudaStream);
            }
        }
    }

    // Install the fence even when a codec rejects after enqueueing only part of a batch.
    CachedCudaEvent completion = CachedCudaEvent::makeNull();
    auto fenceCopies = FuncGuard(
        [&]()
        {
            completion = CachedCudaEvent(cudaStream);
            for (auto& [layerGroup, batch] : batches)
            {
                for (size_t i = 0; i < batch.srcPages.size(); ++i)
                {
                    batch.dstSlots[i].readyEvent = completion;
                    batch.srcPageLocks[i]->recordMigrationEvent(completion);
                }
            }
        });
    for (auto const& [layerGroup, batch] : batches)
    {
        submitMigrationBatch(
            dstLevel, srcLevel, layerGroup, batch.srcDstPageIndices.data(), batch.srcDstPageIndices.size(), stream);
    }
    fenceCopies.run();

    // Subsequent readers on every owner's stream must observe the completed copy.
    for (auto const ownerStream : ownerStreams)
    {
        completion.waitInStream(reinterpret_cast<CudaStream>(ownerStream));
    }
    for (auto const& [layerGroup, batch] : batches)
    {
        if (migrationRecorder)
        {
            migrationRecorder(batch.srcPages, batch.dstSlots, srcLevel, dstLevel);
        }
    }
    for (auto& [layerGroup, batch] : batches)
    {
        for (size_t i = 0; i < batch.srcPages.size(); ++i)
        {
            Slot source = batch.srcPageLocks[i]->moveToCacheLevel(dstLevel, std::move(batch.dstSlots[i]));
            releaseSlot(batch.srcPages[i]->lifeCycle, srcLevel, std::move(source));
        }
    }
    if (mEventSink)
    {
        for (auto const& [layerGroup, batch] : batches)
        {
            for (auto const& page : batch.srcPages)
            {
                if (page->isCommitted())
                {
                    auto const& committed = static_cast<CommittedPage const&>(*page);
                    auto const* block = committed.block;
                    if (block && !block->isOrphan() && block->holdsPage(committed))
                    {
                        mEventSink->addCacheLevelUpdated(block->key, srcLevel, dstLevel, page->lifeCycle);
                    }
                }
            }
        }
    }
}

int64_t StorageManager::prefetch(
    CacheLevel dstLevel, TypedVec<LifeCycleId, TypedVec<CacheLevel, std::vector<SharedPtr<Page>>>> const& pages)
{
    reapDiskIo();
    TypedVec<PoolGroupIndex, SlotCount> numSlotsToMigrate(numPoolGroups(dstLevel), 0);
    int64_t diskBlocksMigrated = 0;
    std::vector<SharedPtr<Page>> scheduled;

    auto reschedulePagesGuard = FuncGuard(
        [this, &scheduled]()
        {
            for (auto const& page : scheduled)
            {
                scheduleForEviction(*page);
            }
            scheduled.clear();
        });

    for (LifeCycleId lifeCycle{0}; lifeCycle < pages.size(); ++lifeCycle)
    {
        auto const& lifeCyclePages = pages.at(lifeCycle);
        for (CacheLevel level{0}; level < lifeCyclePages.size(); ++level)
        {
            auto const& levelPages = lifeCyclePages.at(level);
            TLLM_CHECK_DEBUG(level >= dstLevel || levelPages.empty());
            TLLM_CHECK_DEBUG(std::all_of(levelPages.begin(), levelPages.end(),
                [lifeCycle](auto const& page) { return page->lifeCycle == lifeCycle; }));
            for (auto const& page : levelPages)
            {
                if (page->scheduledForEviction())
                {
                    excludeFromEviction(*page);
                    scheduled.push_back(page);
                }
                else if (isEvictable(*page, dstLevel))
                {
                    scheduled.push_back(page);
                }
                if (level != dstLevel)
                {
                    auto const dstPgIdx = getPoolGroupIndex(dstLevel, lifeCycle);
                    ++numSlotsToMigrate.at(dstPgIdx);
                }
            }
        }
    }

    prepareFreeSlots(dstLevel, numSlotsToMigrate);
    // Reads into host memory run unfenced; whoever uses a page later waits for its ticket. The room made
    // above stays fenced: its slots must be reusable at once.
    auto restoreUnfencedReads = FuncGuard([this, previous = mUnfencedDiskReads]() { mUnfencedDiskReads = previous; });
    mUnfencedDiskReads = cacheTier(dstLevel) == CacheTier::HOST_MEM;
    std::map<MigrationBatchKey, std::vector<SharedPtr<Page>>> migrationGroups;
    for (LifeCycleId lifeCycle{0}; lifeCycle < pages.size(); ++lifeCycle)
    {
        auto const& lifeCyclePages = pages.at(lifeCycle);
        for (CacheLevel level = dstLevel + 1; level < numCacheLevels(); ++level)
        {
            auto const& levelPages = lifeCyclePages.at(level);
            if (levelPages.empty())
            {
                continue;
            }
            auto& group = migrationGroups[{level, getMigrationBatchingLayerGroupId(dstLevel, level, lifeCycle)}];
            group.insert(group.end(), levelPages.begin(), levelPages.end());
        }
    }
    for (auto& [migrationPath, migrationPages] : migrationGroups)
    {
        CacheLevel const srcLevel = migrationPath.first;
        if (dstLevel == kHotLevel && srcLevel == kSparseHistoryLevel)
        {
            std::vector<SharedPtr<Page>> lockedPages;
            for (auto const& page : migrationPages)
            {
                if (page->status() == PageStatus::LOCKED)
                {
                    lockedPages.push_back(page);
                }
            }
            if (!lockedPages.empty())
            {
                TemporaryCudaStream stream({});
                auto scope = stream.enter();
                promoteSparsePages(stream.get(), lockedPages);
                std::erase_if(migrationPages, [](auto const& page) { return page->cacheLevel == kHotLevel; });
            }
        }
        _batchedMigrate(dstLevel, srcLevel, migrationPages, /*updateSrc=*/true);
        // Per batch, after it landed: the pages are already grouped by source level, so this costs
        // nothing per page and never credits a batch that did not run.
        if (cacheTier(srcLevel) == CacheTier::DISK)
        {
            diskBlocksMigrated += static_cast<int64_t>(migrationPages.size());
        }
    }
    reschedulePagesGuard.run();
    return diskBlocksMigrated;
}

// ---------------------------------------------------------------------------
// Disk tier
// ---------------------------------------------------------------------------

void StorageManager::recordDiskBatch(
    std::vector<SharedPtr<Page>> const& pages, std::vector<DiskIoTicket> const& pageTickets, bool isRead)
{
    DiskBatchRecord record;
    record.isRead = isRead;
    record.pageTickets = pageTickets;
    record.uniqueTickets = pageTickets;
    std::sort(record.uniqueTickets.begin(), record.uniqueTickets.end());
    record.uniqueTickets.erase(
        std::unique(record.uniqueTickets.begin(), record.uniqueTickets.end()), record.uniqueTickets.end());
    record.pages.reserve(pages.size());
    for (auto const& page : pages)
    {
        record.pages.emplace_back(page);
    }
    mInflightDiskBatches.push_back(std::move(record));
}

void StorageManager::detachFailedPage(SharedPtr<Page> const& page)
{
    if (page->ioFailed)
    {
        return;
    }
    page->ioFailed = true;
    ++mFailedPages;
    if (auto const it = mRetainedByPage.find(page.get()); it != mRetainedByPage.end())
    {
        eraseRetainedCopy(it->second, /*waitInFlight=*/false);
        ++mDiskCopyCounters.reclaimed;
        ++mIterRetainedReclaimed;
    }
    if (!page->isCommitted())
    {
        // Private to one request, which learns about it from pollDiskReads().
        return;
    }
    auto& committed = static_cast<CommittedPage&>(*page);
    if (page->scheduledForEviction() && page->status() == PageStatus::DROPPABLE)
    {
        // The eviction queue may be the only other owner; the caller's reference keeps the page alive
        // until it lets go.
        excludeFromEviction(*page);
    }
    if (Block* const block = committed.block; block != nullptr)
    {
        // Same sequence as ~CommittedPage, done early so no later match can reach the page. Without a
        // block, a droppable page is no longer evictable, so it is freed when its last owner releases it.
        if (block->unlinkPage(page->lifeCycle, &committed) != nullptr)
        {
            Block::clearStaleBlocksAfterPageUnlink(*block, page->lifeCycle, getLifeCycle(page->lifeCycle));
        }
    }
}

void StorageManager::waitForPageIo(Page& page)
{
    if (!mDiskIo || page.diskIoTicket == kNoDiskIoTicket)
    {
        return;
    }
    if (mDiskIo->engine().wait(page.diskIoTicket) == DiskIoStatus::kOk)
    {
        page.diskIoTicket = kNoDiskIoTicket;
    }
    else
    {
        // Keep the ticket; settling the batch marks the page ioFailed and takes it out of reuse.
        reapDiskIo();
    }
}

void StorageManager::waitForPageIo(std::vector<SharedPtr<Page>> const& pages)
{
    if (!mDiskIo)
    {
        return;
    }
    for (auto const& page : pages)
    {
        waitForPageIo(*page);
    }
}

void StorageManager::flushDiskIo()
{
    if (!mDiskIo)
    {
        return;
    }
    mDiskIo->engine().drain();
    reapDiskIo();
    TLLM_CHECK_DEBUG(mDeferredReleases.empty() && mInflightDiskBatches.empty());
}

void StorageManager::reapDiskIo()
{
    if (!mDiskIo)
    {
        return;
    }
    auto& engine = mDiskIo->engine();
    // Slots that unfenced transfers no longer use go back to their pools.
    auto const stillInUse = std::stable_partition(mDeferredReleases.begin(), mDeferredReleases.end(),
        [&engine](DeferredRelease const& release) { return engine.query(release.ticket) == DiskIoStatus::kPending; });
    for (auto it = stillInUse; it != mDeferredReleases.end(); ++it)
    {
        poolGroup(it->level, it->poolGroup).release(std::move(it->slot));
    }
    mDeferredReleases.erase(stillInUse, mDeferredReleases.end());
    if (mInflightDiskBatches.empty())
    {
        return;
    }
    auto settled = std::stable_partition(mInflightDiskBatches.begin(), mInflightDiskBatches.end(),
        [&engine](DiskBatchRecord const& record)
        {
            return std::any_of(record.uniqueTickets.begin(), record.uniqueTickets.end(),
                [&engine](DiskIoTicket ticket) { return engine.query(ticket) == DiskIoStatus::kPending; });
        });
    // Settle outside the partition: detaching a page can destroy it, and nothing here may run while
    // the record vector is being rearranged.
    std::vector<DiskBatchRecord> done(
        std::make_move_iterator(settled), std::make_move_iterator(mInflightDiskBatches.end()));
    mInflightDiskBatches.erase(settled, mInflightDiskBatches.end());
    for (auto const& record : done)
    {
        std::vector<DiskIoTicket> failed;
        for (DiskIoTicket const ticket : record.uniqueTickets)
        {
            if (engine.query(ticket) == DiskIoStatus::kFailed)
            {
                failed.push_back(ticket);
            }
        }
        if (failed.empty())
        {
            if (record.isRead && !mRetainedByPage.empty())
            {
                for (size_t i = 0; i < record.pages.size(); ++i)
                {
                    if (auto page = record.pages[i].lock())
                    {
                        if (auto const it = mRetainedByPage.find(page.get());
                            it != mRetainedByPage.end() && it->second->inFlightTicket == record.pageTickets[i])
                        {
                            it->second->inFlightTicket = kNoDiskIoTicket;
                        }
                    }
                }
            }
            continue;
        }
        size_t numFailedPages = 0;
        for (size_t i = 0; i < record.pages.size(); ++i)
        {
            if (std::find(failed.begin(), failed.end(), record.pageTickets[i]) == failed.end())
            {
                continue;
            }
            ++numFailedPages;
            if (auto page = record.pages[i].lock())
            {
                detachFailedPage(page);
            }
        }
        int const err = engine.error(failed.front());
        TLLM_LOG_ERROR(
            "KV cache manager v2: a disk %s failed (%s) for %zu pages; they are dropped from prefix reuse, and a "
            "request that already holds one fails rather than use it.",
            record.isRead ? "read" : "write", std::strerror(err), numFailedPages);
    }
}

void StorageManager::evictForHostReserve(CacheLevel level, TypedVec<PoolGroupIndex, SlotCount> const& numPages)
{
    TLLM_CHECK_DEBUG(!isLastLevel(level));
    auto evicted = mLevels.at(level).controller.evict(numPages);
    // On failure every evicted page goes back to the front of its queue.
    auto rescheduleEvictedPagesOnFailure = makeEvictionRollbackGuard(evicted);
    PagesByLifeCycle fallen(numLifeCycles());
    uint64_t numMoved = 0;
    for (auto const& pages : evicted)
    {
        for (auto const& page : pages)
        {
            fallen.at(page->lifeCycle).push_back(page);
            ++numMoved;
        }
    }
    sortFallenPagesByPriority(fallen);
    TypedVec<CacheLevel, TypedVec<PoolGroupIndex, SlotCount>> goals(numCacheLevels());
    for (CacheLevel lvl{0}; lvl < goals.size(); ++lvl)
    {
        goals[lvl].resize(numPoolGroups(lvl), 0);
    }
    {
        // The freed host slots return to their pool only once each write lands (reapDiskIo), so no GPU
        // work ever waits for these writes.
        auto restoreUnfencedWrites
            = FuncGuard([this, previous = mUnfencedDiskWrites]() { mUnfencedDiskWrites = previous; });
        mUnfencedDiskWrites = true;
        std::vector<SharedPtr<Page>> keepAlive;
        _prepareFreeSlots(goals, level + 1, fallen, keepAlive);
    }
    rescheduleEvictedPagesOnFailure.cancel();
    mReserveEvictedPages += numMoved;
}

void StorageManager::maintainHostReserve()
{
    if (!mDiskIo)
    {
        return;
    }
    reapDiskIo();
    if (mHostReserveFraction <= 0.0)
    {
        return;
    }
    for (CacheLevel level{1}; level + 1 < numCacheLevels(); ++level)
    {
        CacheTier const tier = cacheTier(level);
        if (tier != CacheTier::HOST_MEM && tier != CacheTier::REMOTE)
        {
            continue;
        }
        if (remoteLevelFailed(level))
        {
            continue;
        }
        CacheTier const nextTier = cacheTier(level + 1);
        bool const nextIsLiveRemote = nextTier == CacheTier::REMOTE && !remoteLevelFailed(level + 1);
        std::optional<CacheLevel> diskLevelOpt;
        if (nextTier == CacheTier::DISK)
        {
            diskLevelOpt = level + 1;
        }
        else if (tier == CacheTier::HOST_MEM && nextTier == CacheTier::REMOTE && remoteLevelFailed(level + 1)
            && level + 2 < numCacheLevels() && cacheTier(level + 2) == CacheTier::DISK)
        {
            diskLevelOpt = level + 2;
        }
        if (!nextIsLiveRemote && !diskLevelOpt.has_value())
        {
            continue;
        }
        auto& levelManager = mLevels.at(level);
        TypedVec<PoolGroupIndex, SlotCount> shortfall(numPoolGroups(level), 0);
        bool anyShortfall = false;
        if (nextIsLiveRemote && mHostToRemoteRefilling.size() != shortfall.size())
        {
            mHostToRemoteRefilling.resize(shortfall.size(), 0);
        }
        for (PoolGroupIndex pgIdx{0}; pgIdx < shortfall.size(); ++pgIdx)
        {
            auto const total = static_cast<double>(levelManager.storage->numSlots(pgIdx));
            // Slots whose reserve writes are still running count as free: they are on their way back.
            SlotCount const deferred
                = slotCountValueFromSize(std::count_if(mDeferredReleases.begin(), mDeferredReleases.end(),
                    [level, pgIdx](DeferredRelease const& release)
                    { return release.level == level && release.poolGroup == pgIdx; }));
            SlotCount const free = levelManager.storage->numFreeSlots(pgIdx) + deferred;
            if (nextIsLiveRemote)
            {
                // Hysteresis watermark on L1 -> L2: start refilling only when free drops below 5%
                // (0.5 * mHostReserveFraction) and stop once refilled to 9% (0.9 * mHostReserveFraction).
                auto const lowReserve = std::max<SlotCount>(
                    1, static_cast<SlotCount>(std::floor(total * mHostReserveFraction * kHostToRemoteLowRatio)));
                auto const highReserve = std::max<SlotCount>(lowReserve,
                    static_cast<SlotCount>(std::ceil(total * mHostReserveFraction * kHostToRemoteHighRatio)));
                if (free < lowReserve)
                {
                    mHostToRemoteRefilling[pgIdx] = 1;
                }
                else if (free >= highReserve)
                {
                    mHostToRemoteRefilling[pgIdx] = 0;
                }
                if (mHostToRemoteRefilling[pgIdx] && free < highReserve)
                {
                    shortfall[pgIdx] = std::min(highReserve - free, levelManager.controller.numEvictablePages(pgIdx));
                    anyShortfall = anyShortfall || shortfall[pgIdx] > 0;
                }
            }
            else
            {
                auto const reserve = static_cast<SlotCount>(std::ceil(total * mHostReserveFraction));
                if (free < reserve)
                {
                    shortfall[pgIdx] = std::min(reserve - free, levelManager.controller.numEvictablePages(pgIdx));
                    anyShortfall = anyShortfall || shortfall[pgIdx] > 0;
                }
            }
        }
        if (!anyShortfall)
        {
            continue;
        }
        if (nextIsLiveRemote)
        {
            // Keep L1 Host topped up ahead of GPU evictions and Disk onboards by moving cold Host pages into
            // already-free slots on the live Remote tier (never cascading into Remote -> Disk here, which the
            // next iteration maintains under the disk pendingWriteBytes budget).
            auto const& remoteStorage = *mLevels.at(level + 1).storage;
            anyShortfall = false;
            uint64_t totalBytes = 0;
            TypedVec<PoolGroupIndex, uint64_t> pageBytesByGroup(shortfall.size(), 0);
            for (PoolGroupIndex pgIdx{0}; pgIdx < shortfall.size(); ++pgIdx)
            {
                if (shortfall[pgIdx] == 0)
                {
                    continue;
                }
                auto const lifeCycles = poolGroupMapping(level).lifeCycles(pgIdx);
                SlotCount const remoteFree = lifeCycles.size() == 0
                    ? SlotCount{0}
                    : remoteStorage.numFreeSlots(getPoolGroupIndex(level + 1, lifeCycles[0]));
                shortfall[pgIdx] = std::min(shortfall[pgIdx], remoteFree);
                auto const& sizes = slotSize(level, pgIdx);
                uint64_t const pageBytes = std::accumulate(sizes.begin(), sizes.end(), uint64_t{0});
                pageBytesByGroup[pgIdx] = pageBytes;
                totalBytes += static_cast<uint64_t>(shortfall[pgIdx]) * pageBytes;
                anyShortfall = anyShortfall || shortfall[pgIdx] > 0;
            }
            if (anyShortfall && totalBytes > kMaxHostToRemoteReserveBytes)
            {
                anyShortfall = false;
                for (PoolGroupIndex pgIdx{0}; pgIdx < shortfall.size(); ++pgIdx)
                {
                    if (shortfall[pgIdx] == 0)
                    {
                        continue;
                    }
                    SlotCount allowed = static_cast<SlotCount>(std::floor(static_cast<double>(shortfall[pgIdx])
                        * static_cast<double>(kMaxHostToRemoteReserveBytes) / static_cast<double>(totalBytes)));
                    if (pageBytesByGroup[pgIdx] > 0 && allowed == 0)
                    {
                        allowed = SlotCount{1};
                    }
                    shortfall[pgIdx] = allowed;
                    anyShortfall = anyShortfall || allowed > 0;
                }
            }
            if (anyShortfall)
            {
                try
                {
                    evictForHostReserve(level, shortfall);
                }
                catch (OutOfPagesError const&)
                {
                }
                catch (RemoteMemError const&)
                {
                    dropPagesOfFailedRemoteLevels();
                }
            }
            continue;
        }
        // Queued writes stay within maxPendingWriteBytes. Pages that already retain a disk copy at diskLevel
        // cost zero write bytes and free their slots immediately even when queued writes are at the cap.
        CacheLevel const diskLevel = *diskLevelOpt;
        bool const checkRetained = numRetainedCopies(diskLevel) > 0;
        uint64_t const pendingBytes = mDiskIo->engine().pendingWriteBytes();
        uint64_t const budget = mMaxPendingWriteBytes > pendingBytes ? mMaxPendingWriteBytes - pendingBytes : 0;
        TypedVec<PoolGroupIndex, uint64_t> pageBytesByGroup(shortfall.size(), 0);
        TypedVec<PoolGroupIndex, uint64_t> writeBytesByGroup(shortfall.size(), 0);
        uint64_t shortfallWriteBytes = 0;
        for (PoolGroupIndex pgIdx{0}; pgIdx < shortfall.size(); ++pgIdx)
        {
            auto const& sizes = slotSize(level, pgIdx);
            uint64_t const pageBytes = std::accumulate(sizes.begin(), sizes.end(), uint64_t{0});
            pageBytesByGroup[pgIdx] = pageBytes;
            if (!checkRetained)
            {
                writeBytesByGroup[pgIdx] = static_cast<uint64_t>(shortfall[pgIdx]) * pageBytes;
            }
            else if (shortfall[pgIdx] > 0)
            {
                auto gen = levelManager.controller.pageGenerator(pgIdx);
                for (SlotCount seen = 0; seen < shortfall[pgIdx]; ++seen)
                {
                    auto const* page = gen();
                    if (page == nullptr)
                    {
                        break;
                    }
                    if (!hasRetainedCopy(**page, diskLevel))
                    {
                        writeBytesByGroup[pgIdx] += pageBytes;
                    }
                }
            }
            shortfallWriteBytes += writeBytesByGroup[pgIdx];
        }
        if (shortfallWriteBytes > budget)
        {
            anyShortfall = false;
            for (PoolGroupIndex pgIdx{0}; pgIdx < shortfall.size(); ++pgIdx)
            {
                if (shortfall[pgIdx] == 0)
                {
                    continue;
                }
                SlotCount allowed = 0;
                if (!checkRetained)
                {
                    // Each group gets the same share of its shortfall.
                    allowed = static_cast<SlotCount>(std::floor(static_cast<double>(shortfall[pgIdx])
                        * static_cast<double>(budget) / static_cast<double>(shortfallWriteBytes)));
                }
                else
                {
                    uint64_t const groupBudget = writeBytesByGroup[pgIdx] == 0
                        ? 0
                        : static_cast<uint64_t>(
                            std::floor(static_cast<double>(budget) * static_cast<double>(writeBytesByGroup[pgIdx])
                                / static_cast<double>(shortfallWriteBytes)));
                    uint64_t const pageBytes = pageBytesByGroup[pgIdx];
                    uint64_t usedBytes = 0;
                    auto gen = levelManager.controller.pageGenerator(pgIdx);
                    for (SlotCount seen = 0; seen < shortfall[pgIdx]; ++seen)
                    {
                        auto const* page = gen();
                        if (page == nullptr)
                        {
                            break;
                        }
                        uint64_t const cost = hasRetainedCopy(**page, diskLevel) ? 0 : pageBytes;
                        if (usedBytes + cost > groupBudget)
                        {
                            break;
                        }
                        usedBytes += cost;
                        ++allowed;
                    }
                }
                if (pendingBytes == 0 && shortfall[pgIdx] > 0)
                {
                    // With nothing queued, a cap smaller than a page still lets one page per group go.
                    allowed = std::max(allowed, SlotCount{1});
                }
                mReserveDeferredPages += static_cast<uint64_t>(shortfall[pgIdx] - allowed);
                shortfall[pgIdx] = allowed;
                anyShortfall = anyShortfall || allowed > 0;
            }
        }
        if (anyShortfall)
        {
            try
            {
                evictForHostReserve(level, shortfall);
            }
            catch (OutOfPagesError const&)
            {
                // The level below cannot take the pages, e.g. held pages that a full disk tier has no
                // room for. The eviction was rolled back; the reserve is best effort.
            }
            catch (RemoteMemError const&)
            {
                // A remote level failed while maintaining its reserve ahead of disk; drop its pages and let normal
                // evictions bypass it straight to disk.
                dropPagesOfFailedRemoteLevels();
            }
        }
    }
}

DiskIoIterationStats StorageManager::getAndResetDiskIoStats()
{
    DiskIoIterationStats stats;
    if (!mDiskIo)
    {
        return stats;
    }
    stats.io = mDiskIo->engine().takeStats();
    stats.reserveEvictedPages = std::exchange(mReserveEvictedPages, 0);
    stats.reserveDeferredPages = std::exchange(mReserveDeferredPages, 0);
    stats.lastLevelDroppedPages = std::exchange(mLastLevelDroppedPages, 0);
    stats.failedPages = std::exchange(mFailedPages, 0);
    stats.retainedCopiesCurrent = mRetainedCopies.size();
    stats.retainedCopiesCreated = std::exchange(mIterRetainedCreated, 0);
    stats.retainedCopiesReused = std::exchange(mIterRetainedReused, 0);
    stats.retainedCopiesReclaimed = std::exchange(mIterRetainedReclaimed, 0);
    stats.retainedCopiesDropped = std::exchange(mIterRetainedDropped, 0);
    stats.streamMemOps = mDiskIo->usesStreamMemOps();
    return stats;
}

// ---------------------------------------------------------------------------
// Query helpers
// ---------------------------------------------------------------------------

LifeCycle const& StorageManager::getLifeCycle(LifeCycleId lc) const
{
    return mLifeCycles[lc];
}

PoolGroupIndex StorageManager::getPoolGroupIndex(CacheLevel level, LifeCycleId lc) const
{
    return poolGroupMapping(level).poolGroup(lc);
}

PoolGroupIndex StorageManager::getPoolGroupIndex(LifeCycleId lc) const
{
    return getPoolGroupIndex(kHotLevel, lc);
}

PoolIndex StorageManager::numPools(CacheLevel level, PoolGroupIndex pgIdx) const
{
    return mLevels.at(level).storage->numPools(pgIdx);
}

PoolIndex StorageManager::numPools(PoolGroupIndex pgIdx) const
{
    return numPools(kHotLevel, pgIdx);
}

CacheLevel StorageManager::appendLevelSlotDescList(TypedVec<PoolGroupIndex, SlotDesc> const& slotDescs)
{
    CacheLevel const level = mSlotDescLists.size();
    mSlotDescLists.push_back(slotDescs);

    TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> sizes;
    sizes.reserve(slotDescs.size());
    for (PoolGroupIndex pgIdx{0}; pgIdx < slotDescs.size(); ++pgIdx)
    {
        sizes.push_back(slotDescs.at(pgIdx).slotSizeList());
    }
    mSlotSizes.push_back(std::move(sizes));

    TLLM_CHECK_DEBUG(mSlotSizes.size() == mSlotDescLists.size());
    return level;
}

PoolGroupBase& StorageManager::poolGroup(CacheLevel lvl, PoolGroupIndex pgIdx)
{
    return mLevels.at(lvl).storage->poolGroup(pgIdx);
}

MemAddress StorageManager::getMemPoolBaseAddress(LayerId layerId, DataRole role) const
{
    auto it = mBufferAttr.find(BufferId{layerId, role});
    if (it == mBufferAttr.end())
        throw std::out_of_range("Unknown BufferId");
    auto const& attr = it->second;
    PoolGroupIndex pgIdx = getPoolGroupIndex(kHotLevel, attr.lifeCycleId);
    return mLevels[kHotLevel].storage->getBaseAddress(pgIdx, attr.poolIndex, SlotId{0}) + attr.offset;
}

MemAddress StorageManager::getMemPoolBaseAddress(PoolGroupIndex pgIdx, PoolIndex poolIdx) const
{
    return mLevels[kHotLevel].storage->getBaseAddress(pgIdx, poolIdx, SlotId{0});
}

TypedVec<PoolGroupIndex, PoolGroupDesc> StorageManager::poolGroupDescs() const
{
    auto const& descList = slotDescList(kHotLevel);
    TypedVec<PoolGroupIndex, PoolGroupDesc> result;
    result.reserve(descList.size());
    for (PoolGroupIndex pgIdx{0}; pgIdx < descList.size(); ++pgIdx)
    {
        auto const& slotSizeList = slotSize(kHotLevel, pgIdx);
        TypedVec<PoolIndex, PoolDesc> pools;
        pools.reserve(slotSizeList.size());
        for (PoolIndex poolIdx{0}; poolIdx < slotSizeList.size(); ++poolIdx)
        {
            pools.push_back(PoolDesc{poolIdx, getMemPoolBaseAddress(pgIdx, poolIdx), slotSizeList.at(poolIdx)});
        }
        result.push_back(PoolGroupDesc{pgIdx, numSlots(pgIdx, kHotLevel), descList.at(pgIdx), std::move(pools)});
    }
    return result;
}

LayerAttr const& StorageManager::getLayerAttr(LayerId layerId) const
{
    auto it = mLayerAttributes.find(layerId);
    if (it == mLayerAttributes.end())
        throw std::out_of_range("Unknown LayerId for LayerAttr");
    return it->second;
}

SlotCount StorageManager::numSlots(PoolGroupIndex pgIdx, CacheLevel level) const
{
    return mLevels.at(level).storage->numSlots(pgIdx);
}

StorageStatistics StorageManager::getStatistics(CacheLevel level, PoolGroupIndex pgIdx) const
{
    auto const& lvl = mLevels.at(level);
    SlotCount freeSlots = lvl.storage->numFreeSlots(pgIdx);
    SlotCount totalSlots = lvl.storage->numSlots(pgIdx);
    SlotCount evictable = lvl.controller.numEvictablePages(pgIdx);
    SlotCount retainedCopies = mNumRetainedCopies.at(level).at(pgIdx);
    auto sizes = lvl.storage->slotSize(pgIdx);
    return StorageStatistics{sizes, totalSlots, freeSlots, evictable, retainedCopies};
}

TypedVec<PoolGroupIndex, float> StorageManager::getUtilization(CacheLevel level) const
{
    TypedVec<PoolGroupIndex, float> result;
    result.reserve(numPoolGroups(level));
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPoolGroups(level); ++pgIdx)
    {
        auto const s = getStatistics(level, pgIdx);
        TLLM_CHECK_WITH_INFO(s.total > 0, "getUtilization: pool group %d at level %d has zero capacity",
            static_cast<int>(pgIdx.value()), static_cast<int>(level.value()));
        result.push_back(static_cast<float>(s.unavailable()) / static_cast<float>(s.total));
    }
    return result;
}

float StorageManager::getOverallUtilization(CacheLevel level) const
{
    float num = 0.f, den = 0.f;
    for (PoolGroupIndex pgIdx{0}; pgIdx < numPoolGroups(level); ++pgIdx)
    {
        auto s = getStatistics(level, pgIdx);
        float sz = 0.f;
        for (auto v : s.slotSizes)
            sz += static_cast<float>(v);
        num += sz * static_cast<float>(s.unavailable());
        den += sz * static_cast<float>(s.total);
    }
    TLLM_CHECK_DEBUG(den > 0.f);
    return num / den;
}

// ---------------------------------------------------------------------------
// expandPoolGroup
// ---------------------------------------------------------------------------

void StorageManager::expandPoolGroup(CacheLevel level, PoolGroupIndex pgIdx, SlotCount newNumSlots)
{
    auto& pg = poolGroup(level, pgIdx);
    TLLM_CHECK_DEBUG(newNumSlots > pg.numSlots());
    pg.resizePools(newNumSlots);
    pg.slotAllocator().expand(newNumSlots);
}

// ---------------------------------------------------------------------------
// shrinkPoolGroup — mirrors Python _storage_manager.py::shrink_pool_group
// ---------------------------------------------------------------------------

void StorageManager::shrinkPoolGroup(
    CacheLevel level, PoolGroupIndex pgIdx, SlotCount newNumSlots, std::vector<SharedPtr<Page>> const& persistentPages)
{
    // A slot still in use by disk I/O is neither free nor owned by a page that defrag would move.
    flushDiskIo();
    // Retained copies are duplicates; release this group's copies rather than relocate them during shrink.
    releaseRetainedCopies(level, pgIdx, numRetainedCopies(level, pgIdx));
    auto& pg = poolGroup(level, pgIdx);
    auto& allocator = pg.slotAllocator();
    auto& ctrl = mLevels.at(level).controller;
    TLLM_CHECK_DEBUG(newNumSlots < pg.numSlots());

    // A16: persistent_pages preconditions.
    TLLM_CHECK_DEBUG_WITH_INFO(
        persistentPages.size() <= slotCountToSizeT(newNumSlots), "Not enough slots to hold all persistent pages");
    TLLM_CHECK_WITH_INFO(std::all_of(persistentPages.begin(), persistentPages.end(),
                             [this, level, pgIdx](auto const& p)
                             { return p->cacheLevel == level && getPoolGroupIndex(level, p->lifeCycle) == pgIdx; }),
        "Persistent page cache level or pool group mismatch");

    // Fast path: when no slot id has ever been issued in the to-be-removed
    // range [newNumSlots, capacity), there is nothing to migrate.
    // numActiveSlots() is a monotone high-water mark of issued ids.
    if (allocator.numActiveSlots() <= newNumSlots)
    {
        allocator.prepareForShrink(newNumSlots);
        allocator.finishShrink();
        pg.resizePools(newNumSlots);
        return;
    }

    // Find overflow pages: scheduled pages with slot_id >= newNumSlots.
    auto gen = ctrl.pageGenerator(pgIdx);
    std::deque<std::pair<SlotCount, SharedPtr<Page>>> overflowSlots;
    {
        SlotCount idx = 0;
        while (auto const* page = gen())
        {
            if ((*page)->slotId() >= newNumSlots)
                overflowSlots.emplace_back(idx, *page);
            ++idx;
        }
    }

    // Persistent pages in overflow range.
    std::vector<SharedPtr<Page>> overflowPersistent;
    for (auto const& p : persistentPages)
    {
        if (p->slotId() >= newNumSlots)
            overflowPersistent.push_back(p);
    }
    SlotCount numOverflowPersistent = slotCountValueFromSize(overflowPersistent.size());

    // A2: RUNTIME check — persistent overflow pages must fit in the new capacity.
    if (numOverflowPersistent > newNumSlots)
    {
        throw OutOfPagesError("Not enough slots to hold all persistent pages");
    }

    // Mark the allocator for shrink.
    allocator.prepareForShrink(newNumSlots);

    // Calculate minimum number of lowest-priority pages to evict.
    // Need numEvictedOverflowSlots because evicted overflow pages won't become free,
    // because only free non-overflow slots can be used for defragmentation.
    SlotCount minNumEvicted = 0;
    SlotCount numEvictedOverflowSlots = 0;
    while (!overflowSlots.empty()
        && slotCountValueFromSize(overflowSlots.size()) + numOverflowPersistent
            > std::min(newNumSlots, overflowSlots.front().first + allocator.numFreeSlots() - numEvictedOverflowSlots))
    {
        minNumEvicted = overflowSlots.front().first + 1;
        overflowSlots.pop_front();
        ++numEvictedOverflowSlots;
    }

    // Force-evict the required pages.
    TypedVec<PoolGroupIndex, SlotCount> evictReqs(numPoolGroups(level), 0);
    evictReqs[pgIdx] = minNumEvicted;
    forceEvict(level, evictReqs);

    // Remaining overflow pages to defragment.
    std::vector<SharedPtr<Page>> overflowPages;
    overflowPages.reserve(overflowSlots.size() + overflowPersistent.size());
    for (auto& [idx, p] : overflowSlots)
        overflowPages.push_back(p);
    for (auto& p : overflowPersistent)
        overflowPages.push_back(p);

    // Ensure free slots for the overflow pages.
    TypedVec<PoolGroupIndex, SlotCount> reqs(numPoolGroups(level), 0);
    reqs[pgIdx] = slotCountValueFromSize(overflowPages.size());
    prepareFreeSlots(level, reqs);

    // A17: all overflow pages must be at the expected cache level.
    TLLM_CHECK_DEBUG_WITH_INFO(std::all_of(overflowPages.begin(), overflowPages.end(),
                                   [level](auto const& p) { return p->cacheLevel == level; }),
        "Overflow page cache level mismatch");

    // Defragment: migrate overflow pages to free slots within the same level.
    _batchedMigrate(level, level, overflowPages, /*updateSrc=*/true, MigrationRecorder{}, /*defrag=*/true);

    // A18: post-defrag overflow assertion — overflow slot count matches expectations.
    TLLM_CHECK_DEBUG_WITH_INFO(allocator.numOverflowSlots() == allocator.numActiveSlots() - allocator.targetCapacity(),
        "Post-defrag overflow slot count mismatch");

    // Finalize shrink and resize pools.
    allocator.finishShrink();
    pg.resizePools(newNumSlots);
}

// ---------------------------------------------------------------------------
// adjustCacheLevel — mirrors Python _storage_manager.py::adjust_cache_level
// ---------------------------------------------------------------------------

void StorageManager::adjustCacheLevel(CacheLevel level, std::optional<size_t> newQuota,
    TypedVec<PoolGroupIndex, float> const& ratioList,
    TypedVec<PoolGroupIndex, std::vector<SharedPtr<Page>>> const* persistentPages)
{
    flushDiskIo();
    auto& lvlStorage = *mLevels.at(level).storage;
    auto oldNumSlots = lvlStorage.slotCountList();
    size_t quota = newQuota.has_value()
        ? roundUp(newQuota.value(), static_cast<size_t>(lvlStorage.poolSizeGranularity()))
        : lvlStorage.totalQuota();
    auto const minSlots
        = level == kHotLevel ? mMinSlots : TypedVec<PoolGroupIndex, SlotCount>(numPoolGroups(level), SlotCount{1});
    size_t minQuota = minQuotaForLevel(lvlStorage.slotSizeLists(), lvlStorage.poolSizeGranularity(), minSlots);
    if (quota < minQuota)
    {
        throw std::invalid_argument("Quota " + std::to_string(quota)
            + " is insufficient for min_slots constraints (requires at least " + std::to_string(minQuota) + ")");
    }
    // Rejected here rather than deeper down: a level whose address space was
    // reserved up front cannot grow past it without moving the base address,
    // and by the time a pool discovers that, some groups may already be resized.
    if (auto const maxQuota = lvlStorage.maxQuota(); maxQuota.has_value() && quota > *maxQuota)
    {
        throw std::invalid_argument("Quota " + std::to_string(quota) + " exceeds the reserved maximum of "
            + std::to_string(*maxQuota) + " for this cache level (raise the tier's max_quota)");
    }
    auto newNumSlots = lvlStorage.computeSlotCountList(ratioList, minSlots, quota);

    TLLM_CHECK_DEBUG(isLastLevel(level) || persistentPages == nullptr);

    // Shrink first.
    for (PoolGroupIndex pgIdx{0}; pgIdx < newNumSlots.size(); ++pgIdx)
    {
        if (newNumSlots[pgIdx] >= oldNumSlots[pgIdx])
            continue;
        std::vector<SharedPtr<Page>> pages;
        if (persistentPages)
            pages = (*persistentPages)[pgIdx];
        shrinkPoolGroup(level, pgIdx, newNumSlots[pgIdx], pages);
    }
    // Then expand.
    for (PoolGroupIndex pgIdx{0}; pgIdx < newNumSlots.size(); ++pgIdx)
    {
        if (newNumSlots[pgIdx] <= oldNumSlots[pgIdx])
            continue;
        expandPoolGroup(level, pgIdx, newNumSlots[pgIdx]);
    }
    if (lvlStorage.cacheTier() == CacheTier::GPU_MEM)
    {
        TLLM_CHECK_DEBUG(mGpuPhysMemAllocator);
        mGpuPhysMemAllocator->clear();
    }
}

TypedVec<PoolGroupIndex, float> StorageManager::getRatioList(CacheLevel level) const
{
    return mLevels.at(level).storage->ratioList();
}

TypedVec<LifeCycleId, float> StorageManager::ratioFromLength(
    CacheLevel level, int tokensPerBlock, int historyLength, int capacity, int beamWidth, int promptLength) const
{
    if (capacity < historyLength)
    {
        TLLM_LOG_WARNING("Bad sampling for capacity and history_length");
        capacity = historyLength;
    }

    int const numBlocks = divUp(capacity, tokensPerBlock);
    int const effBeamWidth = std::max(1, beamWidth);
    // Floors, so the block holding the prompt tail lands on the per-beam side —
    // same boundary KvCache::_appendBeams() uses.
    HalfOpenRange<BlockOrdinal> const sharedRange{0, std::min(std::max(promptLength, 0) / tokensPerBlock, numBlocks)};
    TypedVec<LifeCycleId, size_t> numBytes(numLifeCycles(), 0);
    auto const ssmLcId = mLifeCycles.ssmLifeCycleId();
    auto const& lifeCycles = mLifeCycles.getAll();
    for (LifeCycleId lifeCycle{0}; lifeCycle < lifeCycles.size(); ++lifeCycle)
    {
        auto const poolSizes = slotSize(level, getPoolGroupIndex(level, lifeCycle));
        size_t const slotBytes = std::accumulate(poolSizes.begin(), poolSizes.end(), size_t{0});
        int numRequiredBlocks;
        if (ssmLcId.has_value() && lifeCycle == *ssmLcId)
        {
            // One recurrent-state block per beam.
            numRequiredBlocks = effBeamWidth;
        }
        else
        {
            auto const stale = getStaleRange(lifeCycles[lifeCycle], historyLength, tokensPerBlock);
            int const nonStale = std::max(numBlocks - stale.length(), 1);
            int const nonStaleShared
                = std::min(sharedRange.length() - intersect(stale, sharedRange).length(), nonStale);
            int const nonStaleBeam = nonStale - nonStaleShared;
            numRequiredBlocks = std::max(nonStaleShared + effBeamWidth * nonStaleBeam, 1);
        }
        numBytes[lifeCycle] = static_cast<size_t>(numRequiredBlocks) * slotBytes;
    }
    return normalizeToRatio(numBytes);
}

TypedVec<PoolGroupIndex, float> StorageManager::toPoolGroupRatio(
    CacheLevel level, TypedVec<LifeCycleId, float> const& lifeCycleRatio) const
{
    TLLM_CHECK_WITH_INFO(
        lifeCycleRatio.size() == numLifeCycles(), "Lifecycle ratio length must match the number of lifecycles");
    TypedVec<PoolGroupIndex, float> poolGroupRatio(numPoolGroups(level), 0.0F);
    for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
    {
        poolGroupRatio[getPoolGroupIndex(level, lifeCycle)] += lifeCycleRatio[lifeCycle];
    }
    return normalizeToRatio(poolGroupRatio);
}

TypedVec<PoolGroupIndex, float> StorageManager::projectPoolGroupRatio(
    CacheLevel srcLevel, CacheLevel dstLevel, TypedVec<LifeCycleId, float> const& srcLifeCycleRatio) const
{
    TLLM_CHECK_WITH_INFO(
        srcLifeCycleRatio.size() == numLifeCycles(), "Lifecycle ratio length must match the number of lifecycles");
    TypedVec<PoolGroupIndex, double> dstPoolGroupWeights(numPoolGroups(dstLevel), 0.0);
    for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
    {
        auto bytesPerSlot = [&](CacheLevel level)
        {
            auto const sizes = slotSize(level, getPoolGroupIndex(level, lifeCycle));
            return std::accumulate(sizes.begin(), sizes.end(), size_t{0});
        };
        size_t const srcBytesPerSlot = bytesPerSlot(srcLevel);
        size_t const dstBytesPerSlot = bytesPerSlot(dstLevel);
        TLLM_CHECK_WITH_INFO(srcBytesPerSlot > 0 && dstBytesPerSlot > 0, "Cache slot size must be positive");
        dstPoolGroupWeights[getPoolGroupIndex(dstLevel, lifeCycle)] += static_cast<double>(srcLifeCycleRatio[lifeCycle])
            * static_cast<double>(dstBytesPerSlot) / static_cast<double>(srcBytesPerSlot);
    }
    return normalizeToRatio(dstPoolGroupWeights);
}

TypedVec<LifeCycleId, float> StorageManager::ratioFromBatch(BatchDesc const& batch, int tokensPerBlock,
    std::optional<SwaScratchReuseConfig> const& swaScratchReuse, size_t granularity) const
{
    auto numSlots = computeSlotsForBatch(batch, tokensPerBlock, swaScratchReuse);
    // A soft preference, not a feasibility floor: keep one optional endpoint
    // per typical request in addition to its private working pages.
    for (auto const& [lc, attention] : mLifeCycles.attentionLifeCycles())
    {
        if (attention->allowsCheckpoint())
        {
            numSlots[lc] += slotCountValueFromSize(batch.kvCaches.size());
        }
    }
    return normalizeToRatio(slotsToBytes(numSlots, granularity));
}

// ---------------------------------------------------------------------------
// computeSlotsFromConstraints
// ---------------------------------------------------------------------------

TypedVec<LifeCycleId, SlotCount> StorageManager::computeSlotsFromConstraints(std::vector<BatchDesc> const& constraints,
    int tokensPerBlock, std::optional<SwaScratchReuseConfig> const& swaScratchReuse, float maxUtilForResume) const
{
    TLLM_CHECK_WITH_INFO(maxUtilForResume > 0.0F && maxUtilForResume <= 1.0F, "max_util_for_resume must be in (0, 1]");
    // All returned elements are positive. Constraint-derived floors include headroom
    // for the utilization gate checked by KvCache::resume.
    TypedVec<LifeCycleId, SlotCount> maxSlots(numLifeCycles(), 0);

    auto swaFloorBlocks = [tokensPerBlock](AttnLifeCycle const& lc) -> int
    {
        int window = *lc.windowSize;
        // Handle oscillation of slot count required by SWA while the window slides.
        return lc.numSinkBlocks + (window + tokensPerBlock - 2) / tokensPerBlock + 1;
    };

    // Full-attention lifecycles share the largest SWA floor: all attention
    // lifecycles see the same seq_len, so this is a valid lower bound.
    int floorNumBlocks = 1;
    for (auto const& [lcId, attn] : mLifeCycles.attentionLifeCycles())
    {
        if (attn->windowSize.has_value())
            floorNumBlocks = std::max(floorNumBlocks, swaFloorBlocks(*attn));
    }
    for (auto const& [lcIdx, lc] : mLifeCycles)
    {
        auto const* attn = std::get_if<AttnLifeCycle>(&lc);
        if (attn == nullptr)
        {
            // SSM / non-attention: 1 slot floor per life cycle.
            maxSlots[lcIdx] = 1;
        }
        else if (attn->windowSize.has_value())
        {
            maxSlots[lcIdx] = swaFloorBlocks(*attn);
        }
        else
        {
            maxSlots[lcIdx] = floorNumBlocks;
        }
    }
    for (auto const& batch : constraints)
    {
        auto slots = computeSlotsForBatch(batch, tokensPerBlock, swaScratchReuse);
        for (LifeCycleId lifeCycle{0}; lifeCycle < slots.size(); ++lifeCycle)
        {
            auto const scaledSlots = static_cast<SlotCount>(
                std::ceil(static_cast<double>(slots[lifeCycle]) / static_cast<double>(maxUtilForResume)));
            maxSlots[lifeCycle] = std::max(maxSlots[lifeCycle], scaledSlots);
        }
    }
    return maxSlots;
}

TypedVec<PoolGroupIndex, SlotCount> StorageManager::computePoolGroupMinSlotsFromConstraints(
    std::vector<BatchDesc> const& constraints, int tokensPerBlock,
    std::optional<SwaScratchReuseConfig> const& swaScratchReuse, float maxUtilForResume) const
{
    auto const lifeCycleFloors = computeSlotsFromConstraints({}, tokensPerBlock, swaScratchReuse, maxUtilForResume);
    TypedVec<PoolGroupIndex, SlotCount> maxSlots(numPoolGroups(kHotLevel), 0);
    for (LifeCycleId lifeCycle{0}; lifeCycle < numLifeCycles(); ++lifeCycle)
    {
        maxSlots[getPoolGroupIndex(kHotLevel, lifeCycle)] += lifeCycleFloors[lifeCycle];
    }

    for (auto const& batch : constraints)
    {
        auto const slots = computePoolGroupSlotsForBatch(batch, tokensPerBlock, swaScratchReuse);
        for (PoolGroupIndex poolGroup{0}; poolGroup < slots.size(); ++poolGroup)
        {
            auto const scaledSlots = static_cast<SlotCount>(
                std::ceil(static_cast<double>(slots[poolGroup]) / static_cast<double>(maxUtilForResume)));
            maxSlots[poolGroup] = std::max(maxSlots[poolGroup], scaledSlots);
        }
    }
    return maxSlots;
}

// ---------------------------------------------------------------------------
// computeSlotsForBatch
// ---------------------------------------------------------------------------

TypedVec<LifeCycleId, SlotCount> StorageManager::computeSlotsForBatch(
    BatchDesc const& batch, int tokensPerBlock, std::optional<SwaScratchReuseConfig> const& swaScratchReuse) const
{
    TypedVec<LifeCycleId, SlotCount> numSlots(numLifeCycles(), 0);
    auto ssmLcId = mLifeCycles.ssmLifeCycleId();
    int sysBlocks = batch.systemPromptLength / tokensPerBlock;

    for (auto const& [lcIdx, lc] : mLifeCycles)
    {
        if (ssmLcId.has_value() && lcIdx == *ssmLcId)
        {
            // SSM: one dedicated block per request per beam, never shared.
            // _appendBeams() gives every beam its own recurrent-state slot.
            size_t ssmBlocks = 0;
            for (auto const& kv : batch.kvCaches)
            {
                ssmBlocks += static_cast<size_t>(std::max(1, kv.beamWidth));
            }
            numSlots[lcIdx] += slotCountValueFromSize(ssmBlocks);
            continue;
        }
        // Shared sys blocks (counted once): union of non-stale sys blocks across all requests.
        HalfOpenRange<BlockOrdinal> sysRange{0, sysBlocks};
        HalfOpenRange<BlockOrdinal> staleIntersection = sysRange;
        for (auto const& kv : batch.kvCaches)
        {
            auto stale = getStaleRange(lc, kv.historyLength, tokensPerBlock);
            staleIntersection = intersect(staleIntersection, stale);
        }
        numSlots[lcIdx] += sysBlocks - staleIntersection.length();

        // Per-request unique blocks (excluding shared sys blocks already counted above).
        for (auto const& kv : batch.kvCaches)
        {
            int totalBlocks = divUp(kv.capacity, tokensPerBlock);
            auto stale = getStaleRange(lc, kv.historyLength, tokensPerBlock);
            int nonStale = totalBlocks - stale.length();
            int nonStaleSys = sysBlocks - intersect(stale, sysRange).length();
            int uniqueNonStale = std::max(0, nonStale - nonStaleSys);

            // Split into the prefix the beams share and the tail each beam owns.
            // The block holding the prompt tail is itself per-beam, so the
            // boundary floors rather than rounds up — this matches
            // _appendBeams()'s firstGenerationBlock exactly.
            int const beamWidth = std::max(1, kv.beamWidth);
            HalfOpenRange<BlockOrdinal> const sharedRange{0, std::min(kv.promptLength / tokensPerBlock, totalBlocks)};
            int const nonStaleShared = sharedRange.length() - intersect(stale, sharedRange).length();
            int const uniqueShared = std::min(std::max(0, nonStaleShared - nonStaleSys), uniqueNonStale);
            int const uniqueBeam = uniqueNonStale - uniqueShared;

            if (swaScratchReuse.has_value())
            {
                auto scratch = computeScratchRange(
                    lc, kv.historyLength, kv.capacity, tokensPerBlock, swaScratchReuse->maxRewindLen);
                int numScratch = scratch.length();
                // Scratch blocks are input blocks, so they sit in the per-beam
                // tail; only a conservative remainder can reach the shared prefix.
                int const scratchBeam = std::min(numScratch, uniqueBeam);
                int const scratchShared = std::min(numScratch - scratchBeam, uniqueShared);
                // Scratch blocks share coalesced slots: actual slots = ceil(numScratch * fracMax).
                numSlots[lcIdx] += (uniqueShared - scratchShared) + mSlotUtilFracMax[lcIdx].ceilMul(scratchShared)
                    + beamWidth * ((uniqueBeam - scratchBeam) + mSlotUtilFracMax[lcIdx].ceilMul(scratchBeam));
            }
            else
            {
                numSlots[lcIdx] += uniqueShared + beamWidth * uniqueBeam;
            }
        }
    }
    return numSlots;
}

// ---------------------------------------------------------------------------
// computePoolGroupSlotsForBatch
// ---------------------------------------------------------------------------

TypedVec<PoolGroupIndex, SlotCount> StorageManager::computePoolGroupSlotsForBatch(
    BatchDesc const& batch, int tokensPerBlock, std::optional<SwaScratchReuseConfig> const& swaScratchReuse) const
{
    auto const slotsByLifeCycle = computeSlotsForBatch(batch, tokensPerBlock, swaScratchReuse);
    TypedVec<PoolGroupIndex, SlotCount> numSlots(numPoolGroups(kHotLevel), 0);
    for (LifeCycleId lifeCycle{0}; lifeCycle < slotsByLifeCycle.size(); ++lifeCycle)
    {
        numSlots[getPoolGroupIndex(kHotLevel, lifeCycle)] += slotsByLifeCycle[lifeCycle];
    }
    return numSlots;
}

// ---------------------------------------------------------------------------
// slotsToBytes
// ---------------------------------------------------------------------------

TypedVec<LifeCycleId, size_t> StorageManager::slotsToBytes(
    TypedVec<LifeCycleId, SlotCount> const& numSlots, size_t granularity) const
{
    TypedVec<LifeCycleId, size_t> numBytes(numLifeCycles(), 0);
    for (LifeCycleId lifeCycle{0}; lifeCycle < numSlots.size(); ++lifeCycle)
    {
        auto const poolGroup = getPoolGroupIndex(kHotLevel, lifeCycle);
        for (auto const poolSize : slotSize(kHotLevel, poolGroup))
        {
            numBytes[lifeCycle] += roundUp(slotCountToSizeT(numSlots[lifeCycle]) * poolSize, granularity);
        }
    }
    return numBytes;
}

TypedVec<PoolGroupIndex, size_t> StorageManager::slotsToBytes(
    TypedVec<PoolGroupIndex, SlotCount> const& numSlots, size_t granularity) const
{
    TypedVec<PoolGroupIndex, size_t> numBytes(numPoolGroups(), 0);
    for (PoolGroupIndex pgIdx{0}; pgIdx < numSlots.size(); ++pgIdx)
    {
        for (auto poolSize : slotSize(pgIdx))
        {
            numBytes[pgIdx] += roundUp(slotCountToSizeT(numSlots[pgIdx]) * poolSize, granularity);
        }
    }
    return numBytes;
}

// ---------------------------------------------------------------------------
// computeSlotCountForLevel
// ---------------------------------------------------------------------------

TypedVec<PoolGroupIndex, SlotCount> StorageManager::computeSlotCountForLevel(CacheTierConfig const& tierConfig,
    TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> const& slotSizeLists,
    TypedVec<PoolGroupIndex, float> const& ratio, TypedVec<PoolGroupIndex, SlotCount> const& minSlots) const
{
    size_t quota = cacheTierQuota(tierConfig);
    size_t const granularity = tierCommitUnit(tierConfig);
    quota = std::max(minQuotaForLevel(slotSizeLists, granularity, minSlots), roundUp(quota, granularity));
    return CacheLevelStorage::ratioToSlotCountList(quota, slotSizeLists, ratio, granularity, minSlots);
}

size_t StorageManager::tierCommitUnit(CacheTierConfig const& tierConfig) const
{
    // Every GPU level shares one allocator, whose unit was derived from the hot
    // level's quota. A cold GPU level must report that unit rather than one
    // recomputed from its own quota, which is smaller and would not match the
    // chunks the allocator actually hands out.
    return cacheTierOf(tierConfig) == CacheTier::GPU_MEM
        ? mGpuPhysMemAllocator->physMemSize()
        : tierAllocationGranularity(cacheTierOf(tierConfig), cacheTierQuota(tierConfig));
}

HostMemBackingOptions StorageManager::tierBackingOptions(CacheTierConfig const& tierConfig) const
{
    HostMemBackingOptions options;
    options.commitUnit = tierCommitUnit(tierConfig);
    if (auto const* host = std::get_if<HostCacheTierConfig>(&tierConfig))
    {
        options.allowRemoteNumaFallback = host->allowRemoteNumaFallback;
    }
    return options;
}

// ---------------------------------------------------------------------------
// minQuotaForLevel
// ---------------------------------------------------------------------------

size_t StorageManager::minQuotaForLevel(TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> const& slotSizeLists,
    size_t granularity, TypedVec<PoolGroupIndex, SlotCount> const& minSlots) const
{
    size_t total = 0;
    for (PoolGroupIndex pgIdx{0}; pgIdx < slotSizeLists.size(); ++pgIdx)
    {
        for (auto slotSize : slotSizeLists[pgIdx])
        {
            total += roundUp(slotCountToSizeT(minSlots[pgIdx]) * slotSize, granularity);
        }
    }
    return total;
}

// ---------------------------------------------------------------------------
// constrainPoolGroupRatio
// ---------------------------------------------------------------------------

TypedVec<PoolGroupIndex, float> StorageManager::constrainPoolGroupRatio(
    TypedVec<PoolGroupIndex, float> const& ratio) const
{
    auto& gpuStorage = *mLevels[kHotLevel].storage;
    size_t granularity = gpuStorage.poolSizeGranularity();
    auto slotCountList = gpuStorage.computeSlotCountList(ratio, mMinSlots);
    auto numBytes = slotsToBytes(slotCountList, granularity);
    return normalizeToRatio(numBytes);
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
