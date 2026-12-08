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

#include "kv_cache_manager_v2/coldPageCodec.h"
#include "kv_cache_manager_v2/common.h"
#include "kv_cache_manager_v2/config.h"
#include "kv_cache_manager_v2/diskIoEngine.h"
#include "kv_cache_manager_v2/eventSink.h"
#include "kv_cache_manager_v2/evictionController.h"
#include "kv_cache_manager_v2/lifeCycleRegistry.h"
#include "kv_cache_manager_v2/storage/config.h"
#include "kv_cache_manager_v2/storage/core.h"
#include "kv_cache_manager_v2/utils/sharedPtr.h"
#include "tensorrt_llm/common/assert.h"

#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

// Forward declarations.
class Page;
class KvCache;
class CopyEngine;
class DiskIoChannel;
class HostCopyChannel;
class StagingBuffer;
class StagingBufferManager;

// Disk tier counters since the last StorageManager::getAndResetDiskIoStats().
struct DiskIoIterationStats
{
    DiskIoStats io;
    // Host pages that maintainHostReserve() wrote to disk ahead of demand, and host pages short of the
    // reserve that it left for a later call because queued writes had reached maxPendingWriteBytes.
    uint64_t reserveEvictedPages = 0;
    uint64_t reserveDeferredPages = 0;
    // Pages dropped from the last cache level to make room, which leaves them in no tier.
    uint64_t lastLevelDroppedPages = 0;
    // Pages whose disk transfer failed and that left the radix tree.
    uint64_t failedPages = 0;
    // Retained disk copies: current gauge plus per-window deltas.
    uint64_t retainedCopiesCurrent = 0;
    uint64_t retainedCopiesCreated = 0;
    uint64_t retainedCopiesReused = 0;
    uint64_t retainedCopiesReclaimed = 0;
    uint64_t retainedCopiesDropped = 0;
    // Whether streams wait for disk I/O with stream memory operations rather than host functions.
    bool streamMemOps = false;
};

using MigrationRecorder
    = std::function<void(std::vector<SharedPtr<Page>> const&, std::vector<Slot> const&, CacheLevel, CacheLevel)>;
using DropRecorder = std::function<void(std::vector<SharedPtr<Page>> const&, CacheLevel)>;

// Immutable bidirectional mapping between lifecycles and pool groups.
class LifeCyclePoolGroupMapping
{
public:
    LifeCyclePoolGroupMapping() = default;
    explicit LifeCyclePoolGroupMapping(TypedVec<LifeCycleId, PoolGroupIndex> forward);

    [[nodiscard]] PoolGroupIndex poolGroup(LifeCycleId lifeCycle) const;
    [[nodiscard]] Span<LifeCycleId const> lifeCycles(PoolGroupIndex poolGroup) const;
    [[nodiscard]] PoolGroupIndex numPoolGroups() const noexcept;

    [[nodiscard]] TypedVec<LifeCycleId, PoolGroupIndex> const& forward() const noexcept
    {
        return mForward;
    }

private:
    TypedVec<LifeCycleId, PoolGroupIndex> mForward;
    std::vector<LifeCycleId> mInverse;
    std::vector<size_t> mPoolGroupOffsets;
};

// ---------------------------------------------------------------------------
// StorageStatistics — per-pool-group slot counts.
// ---------------------------------------------------------------------------
struct StorageStatistics
{
    TypedVec<PoolIndex, size_t> slotSizes;
    SlotCount total;     // total slots
    SlotCount free;      // free (unallocated) slots
    SlotCount evictable; // scheduled for eviction
    // Retained disk copies: duplicates of pages that live in a hotter level, released when the level needs room.
    SlotCount retainedCopies{0};

    SlotCount available() const noexcept
    {
        return free + evictable + retainedCopies;
    }

    SlotCount unavailable() const noexcept
    {
        return total - available();
    }
};

// ---------------------------------------------------------------------------
// CacheLevelManager — one storage level (GPU/Host/Disk) + its eviction controller.
// ---------------------------------------------------------------------------
class CacheLevelManager
{
public:
    CacheLevelManager(TypedVec<LifeCycleId, PoolGroupIndex> const& lifeCycleGrouping, CacheLevel cacheLevel,
        CacheTierConfig const& tierConfig, TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList,
        TypedVec<PoolGroupIndex, SlotCount> const& slotCountList, PooledPhysMemAllocator* gpuPhysMemAllocator = nullptr,
        HostMemBackingOptions const& options = {}, SharedPtr<RemoteMemClient> remoteClient = nullptr);

    CacheLevel cacheLevel;
    CacheTier cacheTier;
    std::unique_ptr<CacheLevelStorage> storage;
    PerLevelEvictionController controller;

    [[nodiscard]] PoolGroupIndex numPoolGroups() const noexcept
    {
        TLLM_CHECK_DEBUG_WITH_INFO(
            storage->numPoolGroups() == controller.numPoolGroups(), "Storage and controller disagree on numPoolGroups");
        return controller.numPoolGroups();
    }
};

// ---------------------------------------------------------------------------
// StorageManager — manages all cache levels and the eviction pipeline.
// Mirrors Python's StorageManager.
// ---------------------------------------------------------------------------
class StorageManager : public std::enable_shared_from_this<StorageManager>
{
public:
    // Takes ownership of coldPageCodec immediately; nullptr selects the default lossless codec.
    StorageManager(LifeCycleRegistry const& lifeCycles, StorageConfig const& config, int tokensPerBlock,
        std::unique_ptr<IKvCacheColdPageCodec> coldPageCodec = nullptr,
        std::optional<SwaScratchReuseConfig> swaScratchReuse = std::nullopt,
        std::optional<BatchDesc> const& typicalBatch = std::nullopt, std::vector<BatchDesc> const& constraints = {},
        std::optional<std::vector<float>> const& initialPoolRatio = std::nullopt,
        std::shared_ptr<EventSink> eventSink = nullptr, float maxUtilForResume = 1.0f);
    ~StorageManager();

    StorageManager(StorageManager const&) = delete;
    StorageManager& operator=(StorageManager const&) = delete;

    void destroy();

    // ---- Allocation -------------------------------------------------------

    // Allocate slots for all life cycles at the given cache level.
    // numSlotsPerLc[lcId] = how many slots to allocate for that life cycle.
    // Returns a vector indexed by lcId.
    TypedVec<LifeCycleId, std::vector<Slot>> newSlots(CacheLevel level,
        TypedVec<LifeCycleId, SlotCount> const& numSlotsPerLc, MigrationRecorder const& migrationRecorder = {},
        DropRecorder const& dropRecorder = {});

    TypedVec<LifeCycleId, std::vector<Slot>> newGpuSlots(TypedVec<LifeCycleId, SlotCount> const& numSlotsPerLc,
        MigrationRecorder const& migrationRecorder = {}, DropRecorder const& dropRecorder = {});

    // Allocate slots for a single pool group at the given cache level.
    // Returns numSlots Slot objects. Throws OutOfPagesError if allocation fails.
    std::vector<Slot> newSlotsForPoolGroup(CacheLevel level, PoolGroupIndex pgIdx, SlotCount numSlots,
        MigrationRecorder const& migrationRecorder = {}, DropRecorder const& dropRecorder = {});

    // Release a slot back to its pool.
    void releaseSlot(LifeCycleId lc, CacheLevel level, Slot slot);
    // Release a page's slot once `ticket`, the unfenced disk transfer that last used it, completes.
    void releaseSlot(LifeCycleId lc, CacheLevel level, Slot slot, DiskIoTicket ticket);

    // ---- Eviction ----------------------------------------------------------

    // Schedule a page for eviction (if evictable).
    void scheduleForEviction(Page& page);

    // Remove a page from the eviction queue.
    void excludeFromEviction(Page& page);

    // Check if a page is evictable (optionally at a target level).
    bool isEvictable(Page const& page, std::optional<CacheLevel> level = std::nullopt) const noexcept;

    // Ensure the requested free slots exist at this level (evicting pages as needed). A remote level that fails an
    // eviction WRITE is retired and the eviction retried past it.
    void prepareFreeSlots(CacheLevel level, TypedVec<PoolGroupIndex, SlotCount> const& requirements,
        MigrationRecorder const& migrationRecorder = {}, DropRecorder const& dropRecorder = {});

    //! Remote levels that failed since the last call, each returned once, after their evictable pages are dropped.
    //! The caller unlinks the pages still held there from the radix tree, so that reuse no longer finds them.
    [[nodiscard]] std::vector<CacheLevel> takeNewlyFailedRemoteLevels();
    //! Whether any remote level failed (a transfer, or a claim from a donor that went away). Cheap: one atomic flag
    //! per client, read without the manager lock.
    [[nodiscard]] bool anyRemoteLevelFailed() const noexcept;
    //! How many remote clients have failed; only grows. Lock-free, like anyRemoteLevelFailed().
    [[nodiscard]] size_t numFailedRemoteClients() const noexcept;

    // Force-evict pages from a level to free space.
    void forceEvict(CacheLevel level, TypedVec<PoolGroupIndex, SlotCount> const& minNumPages,
        DropRecorder const& dropRecorder = {});

    // Dynamic cache level resizing.
    void adjustCacheLevel(CacheLevel level, std::optional<size_t> newQuota,
        TypedVec<PoolGroupIndex, float> const& ratioList,
        TypedVec<PoolGroupIndex, std::vector<SharedPtr<Page>>> const* persistentPages);
    void shrinkPoolGroup(CacheLevel level, PoolGroupIndex pgIdx, SlotCount newNumSlots,
        std::vector<SharedPtr<Page>> const& persistentPages);
    void expandPoolGroup(CacheLevel level, PoolGroupIndex pgIdx, SlotCount newNumSlots);

    // ---- Migration ---------------------------------------------------------

    // Migrate pages excluded from eviction to one destination level. Locked pages cannot move.
    void batchedMigrate(
        CacheLevel dstLevel, std::vector<SharedPtr<Page>> const& pages, MigrationRecorder const& migrationRecorder);

    //! Demote complete locked sparse pages on the requesting owner's stream, updating every live owner.
    //! Caller holds the manager's exclusive lock. Allocation/copy failure preserves GPU ownership.
    void offloadSparsePages(KvCache& requestingCache, std::vector<SharedPtr<Page>> const& pages,
        MigrationRecorder const& migrationRecorder = {}, DropRecorder const& dropRecorder = {});

    //! Promote locked sparse host pages into one shared GPU allocation per page, updating all owners.
    //! Caller holds the manager's exclusive lock. Allocation/copy failure preserves host ownership.
    void promoteSparsePages(CUstream stream, std::vector<SharedPtr<Page>> const& pages,
        MigrationRecorder const& migrationRecorder = {}, DropRecorder const& dropRecorder = {});

    // Best-effort migration of grouped pages to a destination cache level. Returns how many pages
    // it moved off the disk tier. If a later batch fails, earlier batches may already have migrated.
    // Disk reads into host memory complete in the background, unfenced; each moved page records its read
    // in diskIoTicket.
    int64_t prefetch(
        CacheLevel dstLevel, TypedVec<LifeCycleId, TypedVec<CacheLevel, std::vector<SharedPtr<Page>>>> const& pages);

    // ---- Disk tier ---------------------------------------------------------

    // Null without a disk tier.
    [[nodiscard]] DiskIoChannel* diskIo() const noexcept
    {
        return mDiskIo.get();
    }

    // Settles completed disk batches: every page of a failed batch is marked ioFailed and leaves the
    // radix tree, at once if it is droppable and otherwise when its last owner lets go. Caller holds
    // the manager's exclusive lock.
    void reapDiskIo();

    // Keeps each host level that spills to disk at hostReserveFraction free slots by writing its
    // coldest pages to disk. The call only queues the writes; the freed host slots carry the writes'
    // completion events, and allocation prefers slots whose events have completed, so GPU eviction
    // into host no longer waits for a write. Queued writes stay within maxPendingWriteBytes: the part
    // of the shortfall beyond it waits for a later call, and no page is dropped. Caller holds the
    // manager's exclusive lock.
    void maintainHostReserve();

    // Caller holds the manager's exclusive lock.
    DiskIoIterationStats getAndResetDiskIoStats();

    // Blocks until the disk transfers that produced these pages' data complete. Needed before work that
    // reads a page's data or reuses its slot whenever that transfer was unfenced (see Page::diskIoTicket).
    // Caller holds the manager's exclusive lock.
    void waitForPageIo(std::vector<SharedPtr<Page>> const& pages);
    void waitForPageIo(Page& page);

    // Completes every queued disk transfer and settles it, so no slot is in use by I/O. For operations
    // that move or drop slots wholesale, such as resizing a level. Caller holds the exclusive lock.
    void flushDiskIo();

    // ---- Query helpers -----------------------------------------------------

    LifeCycleRegistry const& lifeCycles() const noexcept
    {
        return mLifeCycles;
    }

    LifeCycle const& getLifeCycle(LifeCycleId lc) const;

    LifeCycleId numLifeCycles() const noexcept
    {
        return mHotPoolGroupMapping.forward().size();
    }

    PoolGroupIndex numPoolGroups(CacheLevel level) const
    {
        return mSlotDescLists.at(level).size();
    }

    PoolGroupIndex numPoolGroups() const
    {
        return numPoolGroups(kHotLevel);
    }

    TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList(CacheLevel level) const
    {
        return mSlotDescLists.at(level);
    }

    TypedVec<PoolGroupIndex, SlotDesc> const& slotDescList() const
    {
        return slotDescList(kHotLevel);
    }

    TypedVec<LifeCycleId, PoolGroupIndex> const& lifeCycleGrouping(CacheLevel level) const
    {
        return poolGroupMapping(level).forward();
    }

    CacheLevel numCacheLevels() const noexcept
    {
        return mLevels.size();
    }

    bool isLastLevel(CacheLevel lvl) const noexcept
    {
        return lvl == numCacheLevels() - 1;
    }

    //! Whether evicted pages stop at `lvl`: the last level, or the last one above trailing failed remote levels.
    bool isLastLiveLevel(CacheLevel lvl) const noexcept
    {
        return lvl >= mLastLiveLevel;
    }

    //! Whether a cold level keeps its slots in remote memory (RemoteCacheTierConfig).
    [[nodiscard]] bool hasRemoteLevel() const noexcept
    {
        return mHasRemoteLevel;
    }

    //! Whether `level` is a remote level whose client has failed.
    [[nodiscard]] bool isRemoteLevelFailed(CacheLevel level) const noexcept
    {
        return remoteLevelFailed(level);
    }

    //! Release the staging leases of remote transfers that have quiesced since their deadline; returns how many
    //! remain out of use.
    size_t reapQuiescedRemoteTransfers() noexcept;

    PoolGroupIndex getPoolGroupIndex(CacheLevel level, LifeCycleId lc) const;
    PoolGroupIndex getPoolGroupIndex(LifeCycleId lc) const;
    PoolIndex numPools(CacheLevel level, PoolGroupIndex pgIdx) const;
    PoolIndex numPools(PoolGroupIndex pgIdx) const;

    // Describe every hot-tier pool group: slot count, slot descriptor and per-pool base
    // addresses. Used to configure the cold-page codec and exposed through KvCacheManager.
    TypedVec<PoolGroupIndex, PoolGroupDesc> poolGroupDescs() const;

    // Return the byte size of each pool in a pool group.
    // Precomputed at construction and returned by reference: slot sizes derive from the
    // immutable slot descriptors, so this needs no invalidation and allocates nothing. It is
    // called once per migrated/dropped page by the statistics recorders.
    TypedVec<PoolIndex, size_t> const& slotSize(CacheLevel level, PoolGroupIndex pgIdx) const
    {
        return mSlotSizes.at(level).at(pgIdx);
    }

    TypedVec<PoolIndex, size_t> const& slotSize(PoolGroupIndex pgIdx) const
    {
        return slotSize(kHotLevel, pgIdx);
    }

    // Current ratio list for a cache level (proportional to byte usage per pool group).
    TypedVec<PoolGroupIndex, float> getRatioList(CacheLevel level) const;

    // Compute lifecycle allocation weights, then project them onto a cache level's pool grouping.
    // `beamWidth` / `promptLength` describe the typical request the weights are derived from; only
    // the blocks from the prompt tail onward are replicated per beam (see KVCacheDesc).
    TypedVec<LifeCycleId, float> ratioFromLength(CacheLevel level, int tokensPerBlock, int historyLength, int capacity,
        int beamWidth = 1, int promptLength = 0) const;
    TypedVec<PoolGroupIndex, float> toPoolGroupRatio(
        CacheLevel level, TypedVec<LifeCycleId, float> const& lifeCycleRatio) const;

    // Apply stored min_slots constraint to a ratio list for GPU level.
    TypedVec<PoolGroupIndex, float> constrainPoolGroupRatio(TypedVec<PoolGroupIndex, float> const& ratio) const;

    // Byte address of a slot's buffer in GPU memory (per-layer, with offset).
    MemAddress getMemPoolBaseAddress(LayerId layerId, DataRole role) const;

    void copySlotData(LifeCycleId lifeCycle, CacheLevel dstLevel, CacheLevel srcLevel, SlotId dstSlotId,
        SlotId srcSlotId, CUstream stream);
    // Pool group base address without per-layer offset.
    MemAddress getMemPoolBaseAddress(PoolGroupIndex pgIdx, PoolIndex poolIdx) const;

    // Per-layer storage attributes.
    LayerAttr const& getLayerAttr(LayerId layerId) const;

    // Address of a slot's buffer in a specific pool at a cache level.
    Address slotAddress(CacheLevel level, PoolGroupIndex pgIdx, SlotId slotId, PoolIndex poolIdx) const;

    // Cache tier for a given level.
    CacheTier cacheTier(CacheLevel level) const;

    // NOTE: Python's get_statistics(level) returns a list over all pool groups.
    // C++ takes a single pgIdx for flexibility; the nanobind wrapper loops over
    // all pool groups to match Python's signature.
    StorageStatistics getStatistics(CacheLevel level = kHotLevel, PoolGroupIndex pgIdx = PoolGroupIndex{0}) const;
    TypedVec<PoolGroupIndex, float> getUtilization(CacheLevel level = kHotLevel) const;
    float getOverallUtilization(CacheLevel level = kHotLevel) const;

    // Pool-group slot count (number of pages).
    SlotCount numSlots(PoolGroupIndex pgIdx, CacheLevel level = kHotLevel) const;

    // Layer-to-lifecycle mapping (for KvCacheManager queries).
    std::unordered_map<LayerId, LifeCycleId> const& layerToLifeCycleIds() const noexcept
    {
        return mLayerToLifeCycleIds;
    }

    // Per-lifecycle max slot utilization fraction (for scratch slot computation).
    Rational const& slotUtilFracMax(LifeCycleId lcId) const
    {
        return mSlotUtilFracMax.at(lcId);
    }

    // Keep-on-read: a full committed page restored from disk keeps its immutable disk slot as a
    // retained copy and takes it back on its next eviction to disk, skipping the write.

    //! Called from Page::~Page: releases the page's retained disk copy, if any.
    void onPageDestroyed(Page& page) noexcept;

    [[nodiscard]] SlotCount numRetainedCopies(
        CacheLevel level, std::optional<PoolGroupIndex> pgIdx = std::nullopt) const;

    //! Retained disk copy counters. With one disk tier, retained == created - reused - reclaimed - dropped.
    struct DiskCopyCounters
    {
        uint64_t retained{0};  //!< Retained copies held now.
        uint64_t created{0};   //!< Copies kept after a restore from disk.
        uint64_t reused{0};    //!< Evictions that took a retained slot back instead of writing.
        uint64_t reclaimed{0}; //!< Copies released to make room, on resize, or after an I/O failure.
        uint64_t dropped{0};   //!< Copies released because their page was destroyed.
    };

    [[nodiscard]] DiskCopyCounters diskCopyCounters() const noexcept;

    friend class KvCacheManager;
    // White-box test introspection reaches computePoolGroupSlotsForBatch() via friendship
    // (mirrors Python's _compute_slots_for_batch).
    friend class KvCacheIntrospection;

private:
    using PageQueue = std::deque<SharedPtr<Page>>;
    using PagesByLifeCycle = TypedVec<LifeCycleId, PageQueue>;
    using MigrationBatchKey = std::pair<CacheLevel, LayerGroupId>;

    // Minimum per-pool-group slot counts to support a BatchDesc.
    TypedVec<PoolGroupIndex, SlotCount> computePoolGroupSlotsForBatch(
        BatchDesc const& batch, int tokensPerBlock, std::optional<SwaScratchReuseConfig> const& swaScratchReuse) const;

    TypedVec<LifeCycleId, SlotCount> computeSlotsForBatch(
        BatchDesc const& batch, int tokensPerBlock, std::optional<SwaScratchReuseConfig> const& swaScratchReuse) const;

    // Constraint floors apply only to the hot level. Lifecycle demands remain available only as ratio weights.
    TypedVec<PoolGroupIndex, SlotCount> computePoolGroupMinSlotsFromConstraints(
        std::vector<BatchDesc> const& constraints, int tokensPerBlock,
        std::optional<SwaScratchReuseConfig> const& swaScratchReuse, float maxUtilForResume = 1.0f) const;
    TypedVec<LifeCycleId, SlotCount> computeSlotsFromConstraints(std::vector<BatchDesc> const& constraints,
        int tokensPerBlock, std::optional<SwaScratchReuseConfig> const& swaScratchReuse,
        float maxUtilForResume = 1.0f) const;
    TypedVec<LifeCycleId, float> ratioFromBatch(BatchDesc const& batch, int tokensPerBlock,
        std::optional<SwaScratchReuseConfig> const& swaScratchReuse, size_t granularity) const;
    // Project source-level lifecycle byte weights onto destination pool groups while preserving the implied
    // lifecycle slot-count proportions.
    TypedVec<PoolGroupIndex, float> projectPoolGroupRatio(
        CacheLevel srcLevel, CacheLevel dstLevel, TypedVec<LifeCycleId, float> const& srcLifeCycleRatio) const;
    TypedVec<LifeCycleId, size_t> slotsToBytes(
        TypedVec<LifeCycleId, SlotCount> const& numSlots, size_t granularity) const;
    TypedVec<PoolGroupIndex, size_t> slotsToBytes(
        TypedVec<PoolGroupIndex, SlotCount> const& numSlots, size_t granularity) const;
    //! Allocation granularity for a tier, decided once from its configured
    //! quota. Fixed for the tier's lifetime, so every size derived from it stays
    //! consistent with what the pools were built for.
    [[nodiscard]] size_t tierCommitUnit(CacheTierConfig const& tierConfig) const;

    //! Backing options for a tier: its fixed allocation unit together with the
    //! page-placement policy the tier's config asks for.
    [[nodiscard]] HostMemBackingOptions tierBackingOptions(CacheTierConfig const& tierConfig) const;

    TypedVec<PoolGroupIndex, SlotCount> computeSlotCountForLevel(CacheTierConfig const& tierConfig,
        TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> const& slotSizeLists,
        TypedVec<PoolGroupIndex, float> const& ratio, TypedVec<PoolGroupIndex, SlotCount> const& minSlots) const;
    size_t minQuotaForLevel(TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>> const& slotSizeLists,
        size_t granularity, TypedVec<PoolGroupIndex, SlotCount> const& minSlots) const;

    // Internal helpers.
    // Register the slot descriptors for the next cache level and derive its slot-size table.
    // This is the only mutator of mSlotDescLists/mSlotSizes, so the two cannot go out of sync.
    // Levels must be appended in order -- the hot tier first, then the cold tiers once the codec
    // has been queried -- and the returned level lets callers assert that ordering.
    CacheLevel appendLevelSlotDescList(TypedVec<PoolGroupIndex, SlotDesc> const& slotDescs);

    [[nodiscard]] auto makeEvictionRollbackGuard(TypedVec<PoolGroupIndex, std::vector<SharedPtr<Page>>> const& evicted);

    void _prepareFreeSlots(CacheLevel level, TypedVec<PoolGroupIndex, SlotCount> const& requirements,
        MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder);
    //! `keepAlive` collects the pages each level accepts for migration. A frame's own containers die as an exception
    //! unwinds it, before the rollback guards of the frames above run; whoever owns `keepAlive` keeps those pages
    //! alive until then, so that the guards can put them back.
    void _prepareFreeSlots(TypedVec<CacheLevel, TypedVec<PoolGroupIndex, SlotCount>>& goals, CacheLevel lvlId,
        PagesByLifeCycle& fallenPages, std::vector<SharedPtr<Page>>& keepAlive,
        MigrationRecorder const& migrationRecorder = {}, DropRecorder const& dropRecorder = {});

    std::optional<std::vector<Slot>> _batchedMigrate(CacheLevel dstLevel, CacheLevel srcLevel,
        std::vector<SharedPtr<Page>> const& srcPages, bool updateSrc, MigrationRecorder const& migrationRecorder = {},
        bool defrag = false);
    void _migrateLockedSparsePages(CUstream stream, CacheLevel dstLevel, std::vector<SharedPtr<Page>> const& pages,
        KvCache const* offloadingCache, MigrationRecorder const& migrationRecorder, DropRecorder const& dropRecorder);
    [[nodiscard]] LayerGroupId getMigrationBatchingLayerGroupId(
        CacheLevel dstLevel, CacheLevel srcLevel, LifeCycleId lifeCycle) const;
    // When the batch touches disk and pageTickets is non-null, appends each page's disk ticket.
    // Without fenceDisk, a host/disk batch does not hold back later work on `stream`.
    void submitMigrationBatch(CacheLevel dstLevel, CacheLevel srcLevel, LayerGroupId batchingLayerGroupId,
        PageIndexPair const* pageIndices, size_t numPages, CUstream stream,
        std::vector<DiskIoTicket>* pageTickets = nullptr, bool fenceDisk = true);

    //! The level's storage when it is a remote level (storage/remoteMem.h), else null.
    [[nodiscard]] RemoteCacheLevelStorage* remoteLevel(CacheLevel level) const;
    //! Whether `level` is a remote level whose client failed a transfer: it takes and gives up no pages.
    [[nodiscard]] bool remoteLevelFailed(CacheLevel level) const;
    //! Drop the evictable pages of every failed remote level, which could not be read back, so reuse no longer finds
    //! them. Pages a request holds stay until it lets go of them (scheduleForEviction then drops them).
    void dropPagesOfFailedRemoteLevels();
    //! The pages of `level`'s eviction queues with `status`, collected before any leaves a queue.
    [[nodiscard]] std::vector<SharedPtr<Page>> queuedPages(CacheLevel level, PageStatus status);
    //! Run one remote transfer of a migration batch and act on its outcome: stream-ordered, the enqueue's; on the
    //! host, waited for up to the transfer timeout, and a transfer not quiesced by then keeps `staging` out of use.
    //! A fault or timeout fails the client (RemoteMemError).
    void runRemoteTransfer(RemoteMemClient& client, bool write, std::vector<RemoteIo> const& ios, size_t bytes,
        CUstream stream, std::unique_ptr<StagingBuffer>& staging);
    //! The client of a remote tier's rendezvous directory, created on first use; null for any other tier.
    SharedPtr<RemoteMemClient> remoteClientFor(CacheTierConfig const& tier);
    //! A hot-to-remote or remote-to-hot migration: the cold-page codec runs against the page-staging buffer and the
    //! remote level's client moves the bytes. Separate from the disk path.
    void submitRemoteHotMigration(CacheLevel dstLevel, CacheLevel srcLevel, LayerGroupId batchingLayerGroupId,
        PageIndexPair const* pageIndices, size_t numPages, CUstream stream);
    //! A cold-to-cold migration where either side is a remote level, through the page-staging buffer. A failed
    //! transfer on the host throws RemoteMemError before any page is pointed at its new slot.
    void submitRemoteColdMigration(CacheLevel dstLevel, CacheLevel srcLevel, PoolGroupIndex dstPgIdx,
        PoolGroupIndex srcPgIdx, PageIndexPair const* pageIndices, size_t numPages, CUstream stream,
        std::vector<DiskIoTicket>* pageTickets = nullptr);

    //! Encode hot pages (PageIndexPair::src) of `layerGroup` into cold pages at `dstBase` (PageIndexPair::dst), the
    //! cold level's base or a staging buffer; false if the codec rejects the batch.
    bool encodeColdPages(
        LayerGroupId layerGroup, void* dstBase, PageIndexPair const* pageIndices, size_t numPages, CUstream stream);
    //! The reverse of encodeColdPages: cold pages at `srcBase` (src) into hot pages (dst).
    bool decodeColdPages(LayerGroupId layerGroup, void const* srcBase, PageIndexPair const* pageIndices,
        size_t numPages, CUstream stream);

    // Tracks the pages of a disk batch until reapDiskIo() settles it.
    void recordDiskBatch(
        std::vector<SharedPtr<Page>> const& pages, std::vector<DiskIoTicket> const& pageTickets, bool isRead);
    // Marks a page whose disk data is garbage and takes it out of the radix tree.
    void detachFailedPage(SharedPtr<Page> const& page);
    // Moves the `numPages` coldest pages of a host level to the next level.
    void evictForHostReserve(CacheLevel level, TypedVec<PoolGroupIndex, SlotCount> const& numPages);

    template <typename Submit>
    bool submitColdPageCodec(PageIndexLocation location, PageIndexPair const* pageIndices, size_t numPages,
        CUstream stream, Submit&& submit);

    PoolGroupBase& poolGroup(CacheLevel lvl, PoolGroupIndex pgIdx);

    LifeCyclePoolGroupMapping const& poolGroupMapping(CacheLevel level) const
    {
        TLLM_CHECK(level >= CacheLevel{0} && level < mSlotDescLists.size());
        // Every cold level uses the same encoded page layout and therefore shares one pool-group mapping.
        return level == kHotLevel ? mHotPoolGroupMapping : mColdPoolGroupMapping;
    }

    LifeCycleRegistry const& mLifeCycles;
    std::shared_ptr<EventSink> mEventSink;
    LifeCyclePoolGroupMapping mHotPoolGroupMapping;
    LifeCyclePoolGroupMapping mColdPoolGroupMapping;
    // Codec batching representative for each lifecycle.
    TypedVec<LifeCycleId, LayerGroupId> mBatchingLayerGroupIds;
    // Codec-selected PageIndexPair memory location for each lifecycle.
    TypedVec<LifeCycleId, PageIndexLocation> mPageIndexLocations;
    std::unordered_map<LayerId, LifeCycleId> mLayerToLifeCycleIds;

    // slot-to-page-index scale factors: [lcId][poolIdx]
    TypedVec<LifeCycleId, TypedVec<PoolIndex, int>> mSlotToPageIndices;

    // Per-layer storage attributes for scratch slot management.
    std::map<LayerId, LayerAttr> mLayerAttributes;

    // Max slot utilization fraction per lifecycle (across all layers in that lifecycle).
    TypedVec<LifeCycleId, Rational> mSlotUtilFracMax;

    // Whether SWA scratch reuse is enabled.
    std::optional<SwaScratchReuseConfig> mSwaScratchReuse;

    // Owns the configured codec and outlives the storage and staging resources declared below.
    std::unique_ptr<IKvCacheColdPageCodec> mColdPageCodec;

    // Optional model-sized page staging is owned here and borrowed by CopyEngine (used for GPU <-> Remote).
    std::unique_ptr<StagingBufferManager> mPageStagingManager;
    // Dedicated pinned-host ring for Host <-> Remote migrations so GPU <-> Remote never contends with Host <-> Remote
    // and Host <-> Remote always copies through a single contiguous cuMemHostAlloc ring (1-launch copyHostToDevice +
    // coalesced 32-64 MiB cuMemcpyAsync over Fabric).
    std::unique_ptr<StagingBufferManager> mRemoteColdStagingManager;
    // Dedicated pinned-host ring for Remote <-> Disk migrations so slow NVMe I/O never head-of-line blocks
    // Remote <-> GPU onboards or Host <-> Remote transfers.
    std::unique_ptr<StagingBufferManager> mRemoteDiskStagingManager;
    // Present iff a cold tier is disk. Borrowed by CopyEngine, so declared before it.
    std::unique_ptr<DiskIoChannel> mDiskIo;
    std::unique_ptr<CopyEngine> mCopyEngine;
    // One remote-memory client per rendezvous directory, shared by this manager's levels that name it. The page
    // staging buffer is registered with each and deregistered before the staging is freed.
    std::vector<SharedPtr<RemoteMemClient>> mRemoteClients;

    //! A host-concluded remote transfer that had not quiesced by its deadline, and the staging lease it may still
    //! access: kept out of use until it quiesces (reapQuiescedRemoteTransfers), leaked with its client at teardown
    //! if it never does.
    struct UnquiescedRemoteTransfer
    {
        std::unique_ptr<RemoteTransferAttempt> attempt;
        std::unique_ptr<StagingBuffer> staging;
        RemoteMemClient* client;
    };

    std::vector<UnquiescedRemoteTransfer> mUnquiescedRemoteTransfers;
    bool mHasRemoteLevel = false;
    // The deepest level that still takes pages: the last level, until trailing remote levels fail.
    CacheLevel mLastLiveLevel{0};
    // Failed remote levels takeNewlyFailedRemoteLevels() has returned.
    std::vector<CacheLevel> mRetiredRemoteLevels;

    struct DiskBatchRecord
    {
        bool isRead = false;
        std::vector<DiskIoTicket> uniqueTickets;
        std::vector<DiskIoTicket> pageTickets;
        std::vector<WeakPtr<Page>> pages;
    };

    // Disk batches not yet settled by reapDiskIo().
    std::vector<DiskBatchRecord> mInflightDiskBatches;

    // A slot that an unfenced disk transfer still uses; reapDiskIo() returns it to its pool once the
    // transfer completes.
    struct DeferredRelease
    {
        CacheLevel level;
        PoolGroupIndex poolGroup;
        Slot slot;
        DiskIoTicket ticket;
    };

    std::vector<DeferredRelease> mDeferredReleases;
    // Set while migrations between host and disk may run unfenced: reads during prefetch to host,
    // writes during host-reserve eviction. Nothing on the GPU consumes those transfers directly.
    bool mUnfencedDiskReads = false;
    bool mUnfencedDiskWrites = false;
    double mHostReserveFraction = 0.0;
    size_t mMaxPendingWriteBytes = 0;
    TypedVec<PoolGroupIndex, uint8_t> mHostToRemoteRefilling;
    std::unique_ptr<HostCopyChannel> mHostCopyChannel;
    uint64_t mReserveEvictedPages = 0;
    uint64_t mReserveDeferredPages = 0;
    uint64_t mLastLevelDroppedPages = 0;
    uint64_t mFailedPages = 0;
    uint64_t mIterRetainedCreated = 0;
    uint64_t mIterRetainedReused = 0;
    uint64_t mIterRetainedReclaimed = 0;
    uint64_t mIterRetainedDropped = 0;

    struct RetainedCopy
    {
        Page* page;
        CacheLevel level;
        PoolGroupIndex pgIdx;
        Slot slot;
        // Set while a fallen page is about to take this slot back, so reclaiming skips it.
        bool reserved = false;
        // Unfenced disk read ticket that may still be reading from this slot.
        DiskIoTicket inFlightTicket = kNoDiskIoTicket;
    };

    using RetainedCopyList = std::list<RetainedCopy>;

    void addRetainedCopy(
        Page& page, CacheLevel level, PoolGroupIndex pgIdx, Slot slot, DiskIoTicket inFlightTicket = kNoDiskIoTicket);
    [[nodiscard]] std::optional<Slot> takeRetainedCopy(Page const& page, CacheLevel level);
    [[nodiscard]] bool hasRetainedCopy(Page const& page, CacheLevel level) const noexcept;
    bool validateRetainedCopy(Page const& page, CacheLevel level);
    bool reserveRetainedCopy(Page const& page, CacheLevel level, bool reserve) noexcept;
    void releaseRetainedCopies(CacheLevel level, PoolGroupIndex pgIdx, SlotCount count);
    void releaseAllRetainedCopies(std::optional<CacheLevel> level);
    void eraseRetainedCopy(RetainedCopyList::iterator iter, bool waitInFlight);
    [[nodiscard]] SlotCount protectedCopyShare(CacheLevel level, PoolGroupIndex pgIdx) const;

    TypedVec<CacheLevel, uint8_t> mKeepCopyAfterRestoreAt;
    TypedVec<CacheLevel, float> mProtectedCopyFractionAt;
    // Oldest first.
    RetainedCopyList mRetainedCopies;
    std::unordered_map<Page const*, RetainedCopyList::iterator> mRetainedByPage;
    TypedVec<CacheLevel, TypedVec<PoolGroupIndex, SlotCount>> mNumRetainedCopies;
    DiskCopyCounters mDiskCopyCounters;

    // Get buffer attributes for a (LayerId, DataRole) pair. Throws std::out_of_range if not found.
    // Mirrors Python's get_buffer_attr().
    BufferAttr const& getBufferAttr(LayerId layerId, DataRole role) const
    {
        auto it = mBufferAttr.find(BufferId{layerId, role});
        if (it == mBufferAttr.end())
            throw std::out_of_range("Unknown buffer id");
        return it->second;
    }

    // Buffer attributes keyed by BufferId.
    std::map<BufferId, BufferAttr> mBufferAttr;

    TypedVec<CacheLevel, TypedVec<PoolGroupIndex, SlotDesc>> mSlotDescLists;
    // Slot sizes per (level, pool group), built from mSlotDescLists.
    TypedVec<CacheLevel, TypedVec<PoolGroupIndex, TypedVec<PoolIndex, size_t>>> mSlotSizes;
    TypedVec<PoolGroupIndex, SlotCount> mMinSlots;
    // All GPU cache levels borrow this allocator. It must outlive mLevels.
    std::unique_ptr<PooledPhysMemAllocator> mGpuPhysMemAllocator;
    TypedVec<CacheLevel, CacheLevelManager> mLevels;

    static constexpr size_t kDefaultPageStagingBytes = 64u << 20u;
    static constexpr size_t kRemoteHotStagingBytes = 128u << 20u;
    static constexpr size_t kRemoteHotChunkBytes = 32u << 20u;
    static constexpr size_t kRemoteColdStagingBytes = 128u << 20u;
    static constexpr size_t kRemoteColdChunkBytes = 32u << 20u;
    static constexpr size_t kRemoteDiskStagingBytes = 512u << 20u;
    static constexpr size_t kRemoteDiskChunkBytes = 32u << 20u;
    static constexpr size_t kMaxHostToRemoteReserveBytes = size_t{2} << 30u;
    static constexpr double kHostToRemoteLowRatio = 0.5;
    static constexpr double kHostToRemoteHighRatio = 0.9;
    static constexpr size_t kPageStagingDepth = 3;
    static constexpr size_t kMaxIndexBatchBytes = 64u << 10u;
    static constexpr size_t kIndexStagingBytes = 256u << 10u;
    // Allocated only when a codec requests device indices; protected through codec completion.
    std::unique_ptr<StagingBufferManager> mIndexStagingManager;
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
