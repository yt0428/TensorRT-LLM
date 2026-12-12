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

// Production-path e2e: bounce engaged transparently through NixlTransferAgent::submitTransferRequests
// with BaseAgentConfig::agentBufferSizeMb > 0. Real agents (2..N), real RDMA, wired exactly as production disagg
// does (tensorrt_llm/_torch/disaggregation/native/transfer.py): one-directional AgentDesc exchange
// (senders load the receiver, never the reverse) and the receiver self-bootstraps each sender from
// its WANT — no manual addPeer, no connection-info path. NOTE: the KV src/dst buffers are
// intentionally NOT NIXL-registered, so the standard path's createXferReq would fail on them --
// a SUCCESS here proves the bounce fast path was taken (only the bounce arena is registered).

#include "bounceTestNixlNode.h"

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/transferAgent.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace kvc = tensorrt_llm::executor::kv_cache;

using bounce_test::freeXferBufs;
using bounce_test::hasCuda;
using bounce_test::makeXferBufs;
using bounce_test::verifyXferBufs;
using bounce_test::XferBufs;

namespace
{
kvc::TransferRequest makeReq(XferBufs const& x, char const* dstPeer)
{
    return kvc::TransferRequest{kvc::TransferOp::kWRITE, x.srcDescs, x.dstDescs, dstPeer, std::nullopt};
}

// Poll a transfer status to a terminal state (bounce futures resolve once all chunks are
// scattered+ACKed); returns the last observed state (kIN_PROGRESS on deadline).
template <typename StatusPtr>
kvc::TransferState waitTerminal(StatusPtr& status, int seconds)
{
    auto st = kvc::TransferState::kIN_PROGRESS;
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (std::chrono::steady_clock::now() < deadline)
    {
        st = status->wait(100);
        if (st != kvc::TransferState::kIN_PROGRESS)
        {
            break;
        }
    }
    return st;
}

// Fan out one transfer per (sender agent, dst peer) route, each on its own thread, and return how
// many completed SUCCESS. bufs[i] backs routes[i].
int runConcurrentFlows(
    std::vector<std::pair<kvc::NixlTransferAgent*, char const*>> const& routes, std::vector<XferBufs> const& bufs)
{
    std::atomic<int> ok{0};
    std::vector<std::thread> threads;
    threads.reserve(routes.size());
    for (std::size_t i = 0; i < routes.size(); ++i)
    {
        threads.emplace_back(
            [&, i]
            {
                auto req = makeReq(bufs[i], routes[i].second);
                auto status = routes[i].first->submitTransferRequests(req);
                if (status == nullptr)
                {
                    return;
                }
                if (waitTerminal(status, 60) == kvc::TransferState::kSUCCESS)
                {
                    ok.fetch_add(1);
                }
            });
    }
    for (auto& t : threads)
    {
        t.join();
    }
    return ok.load();
}

// Bounce-enabled agent config: agentBufferSizeMb switches bounce on, and the expert knobs ride
// bounceParams (dict > env > default) with thresholds tuned so a modest transfer engages bounce
// (small regions -> recycling). sizeMb == 0 keeps bounce off (no knobs attached).
kvc::BaseAgentConfig makeBounceConfig(
    std::string name, std::size_t arenaSizeMb = 2, char const* granularityBytes = "256")
{
    kvc::BaseAgentConfig cfg{std::move(name), true, false, true};
    cfg.agentBufferSizeMb = arenaSizeMb;
    if (arenaSizeMb > 0)
    {
        cfg.bounceParams = {
            {"min_descriptor_count", "4"},
            {"max_chunk_size", "4096"},
            {"arena_allocation_granularity", granularityBytes},
            {"max_inflight_chunks_per_request", "2"},
        };
    }
    return cfg;
}

// Construct a NixlTransferAgent, returning nullptr (with the failure reason in skipMsg) when the
// NIXL agent/backend is unavailable — callers GTEST_SKIP on nullptr, mirroring makeNode().
std::unique_ptr<kvc::NixlTransferAgent> tryMakeAgent(kvc::BaseAgentConfig cfg, std::string& skipMsg)
{
    try
    {
        return std::make_unique<kvc::NixlTransferAgent>(std::move(cfg));
    }
    catch (std::exception const& e)
    {
        skipMsg = e.what();
        return nullptr;
    }
}
} // namespace

// BaseAgentConfig::agentBufferSizeMb (CacheTransceiverConfig.kv_cache_bounce_size_mb, passed
// through) is the ONLY on/off switch: 0 keeps bounce disabled, >0 enables it.
TEST(BounceAgentE2E, AgentBufferSizeControlsBounce)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    try
    {
        EXPECT_FALSE(std::make_unique<kvc::NixlTransferAgent>(makeBounceConfig("cfgOffAgent", 0))->isBounceEnabled());
        EXPECT_TRUE(std::make_unique<kvc::NixlTransferAgent>(makeBounceConfig("cfgOnAgent", 2))->isBounceEnabled());
        // size 0 + non-empty params: the params must be ignored (warned about, not honored) and
        // bounce must stay off. (The llm_args validator rejects this combination upfront; this
        // covers the direct BaseAgentConfig entry point.)
        auto orphanParams = makeBounceConfig("cfgOrphanAgent", 0);
        orphanParams.bounceParams = {{"copy_stream_count", "2"}};
        EXPECT_FALSE(std::make_unique<kvc::NixlTransferAgent>(orphanParams)->isBounceEnabled());
    }
    catch (std::exception const& e)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << e.what();
    }
}

TEST(BounceAgentE2E, SubmitTransferRequestsUsesBounce)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    std::string skipMsg;
    auto a = tryMakeAgent(makeBounceConfig("bAgentA", /*arenaSizeMb=*/1, /*granularityBytes=*/"4096"), skipMsg);
    auto b = a ? tryMakeAgent(makeBounceConfig("bAgentB", /*arenaSizeMb=*/1, /*granularityBytes=*/"4096"), skipMsg)
               : nullptr;
    if (!a || !b)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }

    // Connect exactly as production disagg does (tensorrt_llm/_torch/disaggregation/native/transfer.py):
    // the metadata exchange is ONE-DIRECTIONAL — only the KV sender loads the receiver's AgentDesc
    // (get_local_agent_desc / loadRemoteAgent(AgentDesc)); the receiver never loads the sender. The
    // bounce control endpoint rides inside that AgentDesc. B's reverse control path (GRANT/ACK back
    // to A) is self-bootstrapped from A's WANT (BounceReceiver::onWant) — exercising it
    // here is the whole point. (We deliberately do NOT touch the connection-info path.)
    a->loadRemoteAgent("bAgentB", b->getLocalAgentDesc());

    auto bufs = makeXferBufs(/*nDescs=*/24, /*descBytes=*/600, /*seed=*/7);
    auto req = makeReq(bufs, "bAgentB");
    auto status = a->submitTransferRequests(req);
    ASSERT_NE(status, nullptr);
    EXPECT_EQ(waitTerminal(status, 30), kvc::TransferState::kSUCCESS)
        << "bounce transfer via submitTransferRequests did not succeed";
    EXPECT_TRUE(verifyXferBufs(bufs));

    a->shutdown();
    b->shutdown();
    freeXferBufs(bufs);
}

// A non-power-of-two arena can clamp the effective chunk cap below the configured cap. A descriptor
// between those limits must use ordinary NIXL instead of entering bounce and failing plan creation.
TEST(BounceAgentE2E, EffectiveChunkCapFallsBackToStandardNixl)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    // 3 MiB arena (non-power-of-two) -> buddy capacity is 2 MiB, below the configured 3 MiB chunk
    // cap. The descriptor below sits between the two limits.
    auto makeCapConfig = [](char const* name)
    {
        kvc::BaseAgentConfig cfg{name, true, false, true};
        cfg.agentBufferSizeMb = 3;
        cfg.bounceParams = {
            {"min_descriptor_count", "1"},
            {"max_chunk_size", "3145728"}, // configured 3 MiB
            {"arena_allocation_granularity", "256"},
            {"max_average_descriptor_size", "8MB"},
        };
        return cfg;
    };

    std::string skipMsg;
    auto a = tryMakeAgent(makeCapConfig("capAgentA"), skipMsg);
    auto b = a ? tryMakeAgent(makeCapConfig("capAgentB"), skipMsg) : nullptr;
    if (!a || !b)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }

    // 2.5 MiB: above the effective (buddy) 2 MiB cap, below the configured 3 MiB cap.
    auto bufs = makeXferBufs(/*nDescs=*/1, /*descBytes=*/2560 * 1024, /*seed=*/8);
    auto req = makeReq(bufs, "capAgentB");
    a->registerMemory(req.getSrcDescs());
    b->registerMemory(req.getDstDescs());
    a->loadRemoteAgent("capAgentB", b->getLocalAgentDesc());

    auto status = a->submitTransferRequests(req);
    ASSERT_NE(status, nullptr);
    EXPECT_EQ(waitTerminal(status, 30), kvc::TransferState::kSUCCESS);
    EXPECT_EQ(a->getBounceSubmitCount(), 0);
    // The one declined request is counted per reason (descriptor_shape: len > effective chunk cap),
    // so a deployment can tell "bounce silently bypassed" from "bounce engaged" without log parsing.
    EXPECT_EQ(a->getBounceRejectCount(), 1u);
    auto const bucket = static_cast<std::size_t>(kvc::bounce::BounceRejectReason::kDescriptorShape);
    EXPECT_EQ(a->getBounceRejectCounts()[bucket], 1u);
    EXPECT_TRUE(verifyXferBufs(bufs));
    EXPECT_TRUE(status->release());
    status.reset();

    a->deregisterMemory(req.getSrcDescs());
    b->deregisterMemory(req.getDstDescs());
    a->shutdown();
    b->shutdown();
    freeXferBufs(bufs);
}

// Production-path CONCURRENCY: many threads call submitTransferRequests on the SAME sender agent at
// once (mirrors transfer.py's KV_TRANSFER_NUM_THREADS>1 worker pool fanning out to one receiver).
// Each gets its own seeded buffers; all must complete SUCCESS + land byte-exact with no cross-talk,
// no hang/deadlock — the production-API counterpart of the transport-level concurrency tests.
TEST(BounceAgentE2E, ConcurrentSubmitUsesBounce)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    std::string skipMsg;
    auto a = tryMakeAgent(makeBounceConfig("cAgentA"), skipMsg);
    auto b = a ? tryMakeAgent(makeBounceConfig("cAgentB"), skipMsg) : nullptr;
    if (!a || !b)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }

    // One-directional bootstrap, exactly like transfer.py: only the sender (A) loads the receiver
    // (B); B self-bootstraps A from the first WANT (BounceReceiver::onWant). No manual addPeer — the agent's own
    // bounce transport is wired through loadRemoteAgent(AgentDesc).
    a->loadRemoteAgent("cAgentB", b->getLocalAgentDesc());

    constexpr int kThreads = 8;
    std::vector<XferBufs> bufs;
    std::vector<std::pair<kvc::NixlTransferAgent*, char const*>> routes;
    bufs.reserve(kThreads);
    routes.reserve(kThreads);
    for (int i = 0; i < kThreads; ++i)
    {
        bufs.push_back(makeXferBufs(/*nDescs=*/16, /*descBytes=*/500, /*seed=*/static_cast<std::uint32_t>(i + 1)));
        routes.emplace_back(a.get(), "cAgentB");
    }

    EXPECT_EQ(runConcurrentFlows(routes, bufs), kThreads) << "not all concurrent submitTransferRequests completed";
    for (auto const& x : bufs)
    {
        EXPECT_TRUE(verifyXferBufs(x)) << "byte mismatch / cross-talk for seed=" << x.seed;
    }

    a->shutdown();
    b->shutdown();
    for (auto& x : bufs)
    {
        freeXferBufs(x);
    }
}

// Production-path BIDIRECTIONAL concurrency: two bounce-enabled agents each submit to the OTHER at
// once, so both arenas serve sender (gather) AND receiver (scatter) roles simultaneously. Both are
// senders here, so — exactly like transfer.py when two ranks each write to each other — each loads
// the other's AgentDesc; there is still NO manual addPeer (loadRemoteAgent wires each agent's own
// bounce transport). Every transfer must land byte-exact with no cross-talk or hang over the
// production API.
TEST(BounceAgentE2E, ConcurrentBidirectionalUsesBounce)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    std::string skipMsg;
    auto a = tryMakeAgent(makeBounceConfig("biAgentA"), skipMsg);
    auto b = a ? tryMakeAgent(makeBounceConfig("biAgentB"), skipMsg) : nullptr;
    if (!a || !b)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }

    // Both agents send, so both load the other's AgentDesc (each direction's WANT self-bootstraps
    // the reverse control path anyway; the redundant load is harmless and mirrors a two-way flow).
    a->loadRemoteAgent("biAgentB", b->getLocalAgentDesc());
    b->loadRemoteAgent("biAgentA", a->getLocalAgentDesc());

    constexpr int kThreads = 8; // 4 flows A->B + 4 flows B->A, all concurrent
    std::vector<XferBufs> bufs;
    std::vector<std::pair<kvc::NixlTransferAgent*, char const*>> routes;
    bufs.reserve(kThreads);
    routes.reserve(kThreads);
    for (int i = 0; i < kThreads; ++i)
    {
        bufs.push_back(makeXferBufs(/*nDescs=*/16, /*descBytes=*/500, /*seed=*/static_cast<std::uint32_t>(i + 1)));
        // Even threads send A->B; odd threads send B->A (both arenas act as both roles).
        bool const a2b = (i % 2 == 0);
        routes.emplace_back(a2b ? a.get() : b.get(), a2b ? "biAgentB" : "biAgentA");
    }

    EXPECT_EQ(runConcurrentFlows(routes, bufs), kThreads) << "not all bidirectional submitTransferRequests completed";
    for (auto const& x : bufs)
    {
        EXPECT_TRUE(verifyXferBufs(x)) << "byte mismatch / cross-talk for seed=" << x.seed;
    }

    a->shutdown();
    b->shutdown();
    for (auto& x : bufs)
    {
        freeXferBufs(x);
    }
}

// Production-path MULTI-AGENT (N>2): 1 receiver + S sender agents, every sender writing to the one
// receiver concurrently (the disagg "many context workers -> one gen" shape). This is the REAL
// one-directional bootstrap that transfer.py uses: each sender loads the receiver's AgentDesc; the
// receiver loads NOBODY and self-bootstraps every sender from its WANT (BounceReceiver::onWant) —
// so the reverse-control self-bootstrap is exercised across N distinct peers at once.
// Seed-distinct patterns -> any cross-talk fails; all must complete SUCCESS + land byte-exact.
TEST(BounceAgentE2E, MultiAgentManySendersToOneReceiver)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    constexpr int kSenders = 3; // total agents = 1 receiver + 3 senders
    std::string const recvName = "mnAgentR";

    std::string skipMsg;
    auto recv = tryMakeAgent(makeBounceConfig(recvName), skipMsg);
    std::vector<std::unique_ptr<kvc::NixlTransferAgent>> senders;
    for (int i = 1; recv && i <= kSenders; ++i)
    {
        auto s = tryMakeAgent(makeBounceConfig("mnAgentS" + std::to_string(i)), skipMsg);
        if (!s)
        {
            break;
        }
        senders.push_back(std::move(s));
    }
    if (!recv || senders.size() != static_cast<std::size_t>(kSenders))
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }

    // One-directional wiring: each sender loads the receiver; the receiver loads NOBODY. The
    // receiver only ever hears about a sender when that sender's WANT arrives (self-bootstrap).
    for (auto& s : senders)
    {
        s->loadRemoteAgent(recvName, recv->getLocalAgentDesc());
    }

    std::vector<XferBufs> bufs;
    std::vector<std::pair<kvc::NixlTransferAgent*, char const*>> routes;
    bufs.reserve(kSenders);
    routes.reserve(kSenders);
    for (int i = 0; i < kSenders; ++i)
    {
        bufs.push_back(makeXferBufs(/*nDescs=*/16, /*descBytes=*/500, /*seed=*/static_cast<std::uint32_t>(100 + i)));
        routes.emplace_back(senders[i].get(), recvName.c_str());
    }

    EXPECT_EQ(runConcurrentFlows(routes, bufs), kSenders) << "not all senders completed to the shared receiver";
    for (auto const& x : bufs)
    {
        EXPECT_TRUE(verifyXferBufs(x)) << "byte mismatch / cross-talk for seed=" << x.seed;
    }

    for (auto& s : senders)
    {
        s->shutdown();
    }
    recv->shutdown();
    for (auto& x : bufs)
    {
        freeXferBufs(x);
    }
}

// kVRAM -> kDRAM bounce into DEVICEMAP-registered pinned host memory (mirroring GEN HostSlotPool):
// exercises ML4-sized 20,992 B pages (exceeding the default 16 KiB maxAverageDescriptorSizeBytes gate)
// plus a contiguous slice larger than max_chunk_size to prove splitting, MNNVL bounce, and C2C scatter
// land 100% bit-exact without NIXL-registering the source/destination buffers.
TEST(BounceAgentE2E, VramToDeviceMappedDramBitExact)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    std::string skipMsg;
    auto cfgS = makeBounceConfig("dramBounceS", /*arenaSizeMb=*/4, /*granularityBytes=*/"4096");
    cfgS.bounceParams["max_chunk_size"] = "65536";
    // Keep default min_descriptor_count (1024) and max_average_descriptor_size (16 KiB) to verify
    // kVRAM->kDRAM bypasses the small-descriptor gate and never falls back to RoCE.
    cfgS.bounceParams.erase("min_descriptor_count");
    auto cfgR = makeBounceConfig("dramBounceR", /*arenaSizeMb=*/4, /*granularityBytes=*/"4096");
    cfgR.bounceParams = cfgS.bounceParams;

    auto sender = tryMakeAgent(cfgS, skipMsg);
    auto recv = sender ? tryMakeAgent(cfgR, skipMsg) : nullptr;
    if (!sender || !recv)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }
    sender->loadRemoteAgent("dramBounceR", recv->getLocalAgentDesc());

    // 8 x 20,992 B pages (167,936 B) + 1 x 131,072 B contiguous slice (> 64 KiB max_chunk_size).
    std::vector<std::size_t> const sizes = {20992, 20992, 20992, 20992, 20992, 20992, 20992, 20992, 131072};
    std::size_t totalBytes = 0;
    for (auto s : sizes)
    {
        totalBytes += s;
    }

    void* dSrc = nullptr;
    ASSERT_EQ(cudaMalloc(&dSrc, totalBytes), cudaSuccess);
    void* hDst = nullptr;
    ASSERT_EQ(cudaHostAlloc(&hDst, totalBytes, cudaHostAllocPortable | cudaHostAllocMapped), cudaSuccess);
    std::memset(hDst, 0, totalBytes);

    std::vector<std::uint8_t> expected(totalBytes);
    for (std::size_t i = 0; i < totalBytes; ++i)
    {
        expected[i] = static_cast<std::uint8_t>((i * 131U + 17U) & 0xFFU);
    }
    ASSERT_EQ(cudaMemcpy(dSrc, expected.data(), totalBytes, cudaMemcpyHostToDevice), cudaSuccess);

    std::vector<kvc::MemoryDesc> srcList;
    std::vector<kvc::MemoryDesc> dstList;
    std::size_t off = 0;
    for (auto s : sizes)
    {
        srcList.emplace_back(reinterpret_cast<std::uintptr_t>(dSrc) + off, s, /*deviceId=*/0);
        dstList.emplace_back(reinterpret_cast<std::uintptr_t>(hDst) + off, s, /*deviceId=*/0);
        off += s;
    }
    kvc::TransferRequest req{kvc::TransferOp::kWRITE, kvc::TransferDescs{kvc::MemoryType::kVRAM, std::move(srcList)},
        kvc::TransferDescs{kvc::MemoryType::kDRAM, std::move(dstList)}, "dramBounceR", std::nullopt};

    auto status = sender->submitTransferRequests(req);
    ASSERT_NE(status, nullptr);
    EXPECT_EQ(waitTerminal(status, 30), kvc::TransferState::kSUCCESS) << status->getLastStatusStr();
    EXPECT_EQ(sender->getBounceSubmitCount(), 1u);
    EXPECT_EQ(sender->getBounceRejectCount(), 0u);
    EXPECT_EQ(std::memcmp(hDst, expected.data(), totalBytes), 0);

    sender->shutdown();
    recv->shutdown();
    (void) cudaFreeHost(hDst);
    (void) cudaFree(dSrc);
}

// Negative safety test: scattering into unregistered plain host memory must NACK cleanly without
// raising a CUDA illegal memory access.
TEST(BounceAgentE2E, VramToUnregisteredDramNacksCleanly)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    std::string skipMsg;
    auto cfgS = makeBounceConfig("unregDramS");
    auto cfgR = makeBounceConfig("unregDramR");
    auto sender = tryMakeAgent(cfgS, skipMsg);
    auto recv = sender ? tryMakeAgent(cfgR, skipMsg) : nullptr;
    if (!sender || !recv)
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }
    sender->loadRemoteAgent("unregDramR", recv->getLocalAgentDesc());

    constexpr std::size_t kBytes = 4096;
    void* dSrc = nullptr;
    ASSERT_EQ(cudaMalloc(&dSrc, kBytes), cudaSuccess);
    std::vector<std::uint8_t> plainHost(kBytes, 0x5AU);

    kvc::TransferRequest req{kvc::TransferOp::kWRITE,
        kvc::TransferDescs{kvc::MemoryType::kVRAM, {kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(dSrc), kBytes, 0}}},
        kvc::TransferDescs{kvc::MemoryType::kDRAM,
            {kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(plainHost.data()), kBytes, 0}}},
        "unregDramR", std::nullopt};

    auto status = sender->submitTransferRequests(req);
    ASSERT_NE(status, nullptr);
    EXPECT_EQ(waitTerminal(status, 30), kvc::TransferState::kFAILURE);
    EXPECT_EQ(sender->getBounceSubmitCount(), 1u);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    sender->shutdown();
    recv->shutdown();
    (void) cudaFree(dSrc);
}

// High-fragmentation concurrency stress test mirroring AgentX c=600 warmup: 3 concurrent senders
// writing 26,667 non-contiguous 20,992 B ML4 descriptors each (80,001 runs total, ~1.68 GB) into a
// single NIXL-registered DEVICEMAP pinned host slab on 1 receiver (32 MiB chunks, 4 inflight, 512 MiB
// arena). Verifies O(log S) pre-registered slab lookup eliminates per-run cudaPointerGetAttributes
// stalls and completes bit-exact in < 5 seconds.
TEST(BounceAgentE2E, VramToFragmented80kDeviceMappedDramStress)
{
    if (!hasCuda())
    {
        GTEST_SKIP() << "no CUDA device";
    }
    constexpr int kSenders = 3;
    constexpr std::size_t kDescsPerSender = 26667;
    constexpr std::size_t kPageBytes = 20992;
    constexpr std::size_t kStrideBytes = kPageBytes * 2; // non-contiguous: 1-page gap prevents coalescing!
    constexpr std::size_t kSenderSpanBytes = kDescsPerSender * kStrideBytes;
    constexpr std::size_t kTotalHostBytes = kSenders * kSenderSpanBytes;

    std::string skipMsg;
    auto makeStressCfg = [](std::string name)
    {
        kvc::BaseAgentConfig cfg{std::move(name), true, false, true};
        cfg.agentBufferSizeMb = 256;
        cfg.bounceParams = {
            {"max_chunk_size", "32MB"},
            {"max_inflight_chunks_per_request", "4"},
            {"copy_stream_count", "8"},
            {"scatter_worker_count", "4"},
            {"request_timeout_ms", "30000"},
        };
        return cfg;
    };

    auto recv = tryMakeAgent(makeStressCfg("frag80kR"), skipMsg);
    std::vector<std::unique_ptr<kvc::NixlTransferAgent>> senders;
    for (int i = 0; recv && i < kSenders; ++i)
    {
        auto s = tryMakeAgent(makeStressCfg("frag80kS" + std::to_string(i)), skipMsg);
        if (!s)
        {
            break;
        }
        senders.push_back(std::move(s));
    }
    if (!recv || senders.size() != static_cast<std::size_t>(kSenders))
    {
        GTEST_SKIP() << "NIXL agent/backend unavailable: " << skipMsg;
    }

    // Allocate & register a single DEVICEMAP pinned host slab on receiver (exact HostSlotPool contract).
    void* hDst = nullptr;
    ASSERT_EQ(cudaHostAlloc(&hDst, kTotalHostBytes, cudaHostAllocPortable | cudaHostAllocMapped), cudaSuccess);
    std::memset(hDst, 0, kTotalHostBytes);
    recv->registerMemory(kvc::RegisterDescs{
        kvc::MemoryType::kDRAM, {kvc::MemoryDesc{reinterpret_cast<std::uintptr_t>(hDst), kTotalHostBytes, 0}}});

    for (auto& s : senders)
    {
        s->loadRemoteAgent("frag80kR", recv->getLocalAgentDesc());
    }

    // Shared GPU source buffer (kDescsPerSender * kPageBytes = 560 MB), initialized with deterministic bytes.
    std::size_t const srcBytes = kDescsPerSender * kPageBytes;
    void* dSrc = nullptr;
    ASSERT_EQ(cudaMalloc(&dSrc, srcBytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(dSrc, 0xA5, srcBytes), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    auto const t0 = std::chrono::steady_clock::now();
    std::atomic<int> okCount{0};
    std::vector<std::thread> threads;
    for (int sIdx = 0; sIdx < kSenders; ++sIdx)
    {
        threads.emplace_back(
            [&, sIdx]
            {
                std::vector<kvc::MemoryDesc> srcList;
                std::vector<kvc::MemoryDesc> dstList;
                srcList.reserve(kDescsPerSender);
                dstList.reserve(kDescsPerSender);
                std::uintptr_t const sBase = reinterpret_cast<std::uintptr_t>(dSrc);
                std::uintptr_t const dBase
                    = reinterpret_cast<std::uintptr_t>(hDst) + static_cast<std::size_t>(sIdx) * kSenderSpanBytes;
                for (std::size_t i = 0; i < kDescsPerSender; ++i)
                {
                    // Reverse page order so neither src nor dst coalesces into a uniform stride run!
                    std::size_t const dstIdx = (i & 1U) ? (kDescsPerSender - 1 - i) : i;
                    srcList.emplace_back(sBase + i * kPageBytes, kPageBytes, 0);
                    dstList.emplace_back(dBase + dstIdx * kStrideBytes, kPageBytes, 0);
                }
                kvc::TransferRequest req{kvc::TransferOp::kWRITE,
                    kvc::TransferDescs{kvc::MemoryType::kVRAM, std::move(srcList)},
                    kvc::TransferDescs{kvc::MemoryType::kDRAM, std::move(dstList)}, "frag80kR", std::nullopt};
                auto st = senders[sIdx]->submitTransferRequests(req);
                if (st != nullptr && waitTerminal(st, 30) == kvc::TransferState::kSUCCESS)
                {
                    okCount.fetch_add(1);
                }
            });
    }
    for (auto& t : threads)
    {
        t.join();
    }
    auto const elapsedMs
        = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    double const totalGb = static_cast<double>(kSenders) * static_cast<double>(srcBytes) / 1e9;
    double const gbPerSec = elapsedMs > 0 ? (totalGb / (static_cast<double>(elapsedMs) / 1000.0)) : 0.0;
    char const* copyEngineEnv = std::getenv("TRTLLM_BOUNCE_USE_COPY_ENGINE");
    std::printf("[BounceStress80k] use_copy_engine=%s total_gb=%.3f elapsed_ms=%lld eff_gb_s=%.2f\n",
        (copyEngineEnv != nullptr && std::strcmp(copyEngineEnv, "0") == 0) ? "0(SM-kernel)" : "1(ZeroSM-DMA)",
        totalGb, static_cast<long long>(elapsedMs), gbPerSec);
    std::fflush(stdout);
    EXPECT_EQ(okCount.load(), kSenders);
    EXPECT_LT(elapsedMs, 5000) << "80K fragmented scatter took " << elapsedMs << " ms (expected < 5000 ms)";

    // Spot-check bit-exactness across first/mid/last pages of every sender!
    auto const* hBytes = static_cast<std::uint8_t const*>(hDst);
    for (int sIdx = 0; sIdx < kSenders; ++sIdx)
    {
        for (std::size_t checkIdx : {std::size_t{0}, std::size_t{1}, kDescsPerSender / 2, kDescsPerSender - 1})
        {
            std::size_t const off = static_cast<std::size_t>(sIdx) * kSenderSpanBytes + checkIdx * kStrideBytes;
            EXPECT_EQ(hBytes[off], 0xA5U);
            EXPECT_EQ(hBytes[off + kPageBytes - 1], 0xA5U);
            // Gap page must remain untouched 0!
            EXPECT_EQ(hBytes[off + kPageBytes], 0x00U);
        }
    }

    for (auto& s : senders)
    {
        s->shutdown();
    }
    recv->shutdown();
    (void) cudaFreeHost(hDst);
    (void) cudaFree(dSrc);
}
