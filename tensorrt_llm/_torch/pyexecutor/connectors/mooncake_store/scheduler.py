# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Leader side of the Mooncake store KV cache connector.

Runs only on rank 0, deciding what to load and what to save while the workers
do the moving. That needs two pieces of per-request bookkeeping:

* a hash chain, since `KVCacheManagerV2` reports `RequestData.block_hashes`
  empty and a block has no content identity otherwise;
* the page slot index per block ordinal, accumulated across iterations. The
  manager reports only newly allocated indices each step, but a block is
  allocated before it is full and is savable only once it is full.
"""

from concurrent.futures import Future
from typing import Dict, List, Optional, Tuple

from tensorrt_llm.bindings.internal.batch_manager import LlmRequest
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

from ..kv_cache_connector import KvCacheConnectorScheduler, RequestData, SchedulerOutput
from .config import MooncakeStoreConnectorConfig
from .keys import BlockHashChain, ReuseScope
from .metadata import MooncakeStoreMetadata, PageTransfer, RequestEvictionTags, RequestTransfers
from .validation import validate_llm_args
from .worker import MooncakeStoreConnectorWorker, resolve_local_worker

__all__ = ["MooncakeStoreConnectorScheduler"]


def _multimodal_item_digests(request: LlmRequest) -> Optional[Tuple[bytes, ...]]:
    """Content digest per multimodal item of *request*, in prompt order.

    Returns:
        An empty tuple for a text-only request, one digest per item for a
        multimodal one, and None when the request carries media the digests do
        not describe. The placeholder tokens of such a request say nothing
        about its content, so no key names its pages without naming someone
        else's; the caller leaves it alone.
    """
    # The same three fields `KVCacheManagerV2` reads to decide whether a
    # request is multimodal, so local reuse and the store agree.
    hashes = request.multimodal_hashes
    if hashes:
        # 8 int32 chunks per item, most significant byte first, matching
        # `_hash_to_digest` in kv_cache_manager_v2 and C++ `getNthByte`.
        return tuple(
            b"".join(int(chunk).to_bytes(4, "big", signed=True) for chunk in item_hash)
            for item_hash in hashes
        )
    if request.multimodal_positions or request.multimodal_lengths:
        return None
    return ()


def _reuse_scope(request: LlmRequest) -> Optional[ReuseScope]:
    """The scope *request*'s block hashes belong in, or None to leave it alone.

    None for a request whose pages no key can name without naming someone
    else's. The caller gives such a request neither a lookup nor a save.
    """
    if request.lora_task_id is not None:
        logger.warning_once(
            "mooncake-store is bypassing requests that carry a LoRA adapter: an "
            "adapter id is assigned by whoever submitted the request, so the "
            "same id names different weights on two servers sharing a pool and "
            "a page keyed by it would be served against the wrong weights.",
            key="mooncake-store-lora",
        )
        return None
    digests = _multimodal_item_digests(request)
    if digests is None:
        logger.warning_once(
            "mooncake-store is bypassing requests whose multimodal content "
            "carries no hashes: their prompt tokens do not identify the media "
            "behind them, so a stored page could be served to a different "
            "request.",
            key="mooncake-store-unhashed-multimodal",
        )
        return None
    return ReuseScope(cache_salt=request.cache_salt, multimodal_digests=digests)


class _RequestState:
    """Per-request bookkeeping that has to outlive a single iteration."""

    __slots__ = (
        "chain",
        "tokens",
        "pages",
        "saved_upto",
        "load_first_block",
        "load_blocks",
        "load_is_async",
        "emitted_saves",
    )

    def __init__(self, chain: BlockHashChain):
        self.chain = chain
        #: The request's tokens, accumulated from the per-step deltas.
        self.tokens: List[int] = []
        #: Page slot index per block ordinal, per layer group.
        self.pages: Dict[int, List[int]] = {}
        #: First block ordinal not yet considered for saving.
        self.saved_upto = 0
        #: The offer made by `get_num_new_matched_tokens`, in block ordinals.
        self.load_first_block = 0
        self.load_blocks = 0
        self.load_is_async = False
        self.emitted_saves = False


class MooncakeStoreConnectorScheduler(KvCacheConnectorScheduler):
    """Chooses which pages the Mooncake pool serves and which it receives."""

    supports_attention_dp: bool = True

    def __init__(self, llm_args: TorchLlmArgs):
        super().__init__(llm_args)

        validate_llm_args(llm_args)
        self._config = MooncakeStoreConnectorConfig.resolve(llm_args)
        self._tokens_per_block = int(llm_args.kv_cache_config.tokens_per_block)
        self._requests: Dict[int, _RequestState] = {}
        self._pending_async_loads: List[RequestTransfers] = []
        self._worker: Optional[MooncakeStoreConnectorWorker] = None
        #: In-flight background prefix lookups keyed by request_id.
        #: Value is `(first_block, last_block, future)` where `future` resolves
        #: to the number of matched blocks starting at `first_block`.
        self._lookup_futures: Dict[int, Tuple[int, int, Future]] = {}
        #: Completed background prefix lookups cached until consumed or reset.
        #: Value is `(first_block, last_block, hit_blocks)`.
        self._lookup_results: Dict[int, Tuple[int, int, int]] = {}

        logger.warning(
            f"mooncake-store leader ready (role={self._config.role.value}, "
            f"tokens_per_block={self._tokens_per_block}, "
            f"async_load={self._config.async_load}, "
            f"lookup_async={self._config.lookup_async}, "
            f"max_inflight_async_loads={self._config.max_inflight_async_loads}, "
            f"allow_host_cache_tier={self._config.allow_host_cache_tier})"
        )

    @property
    def async_load_enabled(self) -> bool:
        return bool(
            self._config.async_load
            and self._config.role.loads
            and not self._config.capacity_only
        )

    @property
    def lookup_async_enabled(self) -> bool:
        return bool(
            self._config.lookup_async
            and self._config.role.loads
            and not self._config.capacity_only
        )

    @property
    def max_inflight_async_loads(self) -> int:
        if not self.async_load_enabled:
            return 0
        return self._config.max_inflight_async_loads

    @property
    def async_load_kv_high_watermark(self) -> float:
        return self._config.async_load_kv_high_watermark

    @property
    def defer_large_prefix_truncation(self) -> bool:
        return bool(
            self.async_load_enabled
            and self._config.max_inflight_async_loads > 0
            and self._config.defer_large_prefix_truncation
        )

    @property
    def supports_host_cache_tier(self) -> bool:
        return bool(self._config.allow_host_cache_tier)

    def wait_for_initialization(self):
        """Bind to the process-local worker, which owns the store handle."""
        self._worker = resolve_local_worker()

    # ---- async arrival-time lookup & pre-admission helpers ----

    def start_async_lookup(self, request: LlmRequest, num_computed_tokens: int) -> None:
        """Start a non-blocking background prefix lookup for *request* if eligible."""
        if not self.lookup_async_enabled:
            return
        if getattr(request, "py_connector_load_failed", False):
            return
        if num_computed_tokens % self._tokens_per_block:
            return
        req_id = request.request_id
        tokens = request.get_tokens(0)
        first_block = num_computed_tokens // self._tokens_per_block
        last_block = (len(tokens) - 1) // self._tokens_per_block
        if first_block >= last_block:
            self._lookup_results[req_id] = (first_block, last_block, 0)
            return

        cached = self._lookup_results.get(req_id)
        if cached is not None and cached[0] == first_block and cached[1] == last_block:
            return
        inflight = self._lookup_futures.get(req_id)
        if inflight is not None and inflight[0] == first_block and inflight[1] == last_block:
            return

        scope = _reuse_scope(request)
        if scope is None:
            return
        worker = self._require_worker()
        if not worker.is_registered:
            return

        submit_chain = getattr(worker, "submit_async_lookup_for_chain", None)
        if callable(submit_chain):
            state = self._get_or_create_state(request, scope)
            future = submit_chain(state.chain, tokens, first_block, last_block)
        else:
            state = self._state_for(request, tokens, scope)
            candidates = state.chain.hashes[first_block:last_block]
            if not candidates:
                self._lookup_results[req_id] = (first_block, last_block, 0)
                return
            future = worker.submit_async_lookup(candidates)
        if future is not None:
            self._lookup_futures[req_id] = (first_block, last_block, future)

    def poll_async_lookup(self, request: LlmRequest, num_computed_tokens: int) -> Optional[int]:
        """Return cached/completed matched token count without blocking, or None if pending."""
        if not self.lookup_async_enabled:
            return None
        if num_computed_tokens % self._tokens_per_block:
            return 0
        req_id = request.request_id
        tokens = request.get_tokens(0)
        first_block = num_computed_tokens // self._tokens_per_block
        last_block = (len(tokens) - 1) // self._tokens_per_block
        if first_block >= last_block:
            return 0

        cached = self._lookup_results.get(req_id)
        if cached is not None and cached[0] == first_block and cached[1] == last_block:
            return cached[2] * self._tokens_per_block

        inflight = self._lookup_futures.get(req_id)
        if inflight is None or inflight[0] != first_block or inflight[1] != last_block:
            return None
        _, _, future = inflight
        if not future.done():
            return None
        self._lookup_futures.pop(req_id, None)
        try:
            hit_blocks = int(future.result())
        except Exception as exc:
            logger.warning(
                f"mooncake-store async lookup failed for request {req_id}; treating as miss: "
                f"{type(exc).__name__}: {exc}"
            )
            hit_blocks = 0
        self._lookup_results[req_id] = (first_block, last_block, hit_blocks)
        return hit_blocks * self._tokens_per_block

    def _consume_lookup_hit_blocks(
        self, request_id: int, first_block: int, last_block: int
    ) -> Optional[int]:
        """Consume a cached or completed async lookup matching `(first_block, last_block)`."""
        cached = self._lookup_results.pop(request_id, None)
        if cached is not None and cached[0] == first_block and cached[1] == last_block:
            return cached[2]
        inflight = self._lookup_futures.pop(request_id, None)
        if inflight is not None and inflight[0] == first_block and inflight[1] == last_block:
            try:
                return int(inflight[2].result())
            except Exception as exc:
                logger.warning(
                    f"mooncake-store async lookup wait failed for request {request_id}; "
                    f"treating as miss: {type(exc).__name__}: {exc}"
                )
                return 0
        return None

    def _drop_lookup_state(self, request_id: int) -> None:
        self._lookup_results.pop(request_id, None)
        inflight = self._lookup_futures.pop(request_id, None)
        if inflight is not None:
            inflight[2].cancel()

    def take_pending_async_loads_metadata(self) -> Optional[MooncakeStoreMetadata]:
        """Pop any pre-admitted async loads into a standalone metadata object."""
        if not self._pending_async_loads:
            return None
        metadata = MooncakeStoreMetadata(async_loads=self._pending_async_loads)
        self._pending_async_loads = []
        return metadata

    # ---- lookup ----

    def get_num_new_matched_tokens(
        self, request: LlmRequest, num_computed_tokens: int
    ) -> Tuple[int, bool]:
        """Offer the longest stored prefix beyond what the device already has.

        Args:
            request: The request being scheduled.
            num_computed_tokens: Tokens already matched in the local KV cache.

        Returns:
            Tokens the store can supply, and `False` for a synchronous load.
        """
        if self._config.capacity_only:
            # Neither a lookup nor a save will read the hash chain this would
            # otherwise build, which costs a SHA-256 over the whole prompt of
            # every request.
            return 0, False

        scope = _reuse_scope(request)
        if scope is None:
            # Leaving it without a `_RequestState` suppresses its saves too,
            # since `build_connector_meta` skips requests it has no state for.
            return 0, False

        tokens = request.get_tokens(0)
        state = self._state_for(request, tokens, scope)
        state.load_first_block = 0
        state.load_blocks = 0
        state.load_is_async = False
        # Local GPU L0 / Host L1 hits are already materialized locally and were
        # saved when first computed; advance `saved_upto` past full locally
        # matched blocks even when Mooncake returns 0 hits so L0/L1 hits never
        # emit redundant Mooncake save RPCs or pin GPU pages at request_finished.
        local_blocks = max(0, int(num_computed_tokens)) // self._tokens_per_block
        if local_blocks > 0:
            state.saved_upto = max(state.saved_upto, local_blocks)

        if getattr(request, "py_connector_load_failed", False):
            # Decline further external reads after a failed load so a stale
            # metadata hit cannot restart the request repeatedly, while keeping
            # `_RequestState` initialized so newly recomputed blocks are saved.
            return 0, False

        if not self._config.role.loads:
            return 0, False

        # A partial local match means the boundary block is half computed on
        # device. Overwriting it with a stored page would discard tokens the
        # runtime already counted, so only whole-block offers are made.
        if num_computed_tokens % self._tokens_per_block:
            return 0, False

        first_block = num_computed_tokens // self._tokens_per_block
        # Stop one token short of the prompt: the runtime still has to run a
        # forward pass for this request, and it cannot do that with nothing left
        # to compute.
        last_block = (len(tokens) - 1) // self._tokens_per_block
        candidates = state.chain.hashes[first_block:last_block]
        if not candidates:
            return 0, False

        hit_blocks = self._consume_lookup_hit_blocks(
            request.request_id, first_block, last_block
        )
        if hit_blocks is None:
            hit_blocks = self._require_worker().count_prefix_hit(candidates)
        if hit_blocks == 0:
            return 0, False

        use_async = self._config.async_load
        state.load_first_block = first_block
        state.load_blocks = hit_blocks
        state.load_is_async = use_async
        logger.debug(
            f"mooncake-store matched {hit_blocks} blocks "
            f"({hit_blocks * self._tokens_per_block} tokens, async={use_async}) "
            f"for request {request.request_id}"
        )
        return hit_blocks * self._tokens_per_block, use_async

    def update_state_after_alloc(self, request: LlmRequest, block_ids: List[int]):
        """Capture allocated flat pages for a single-layer-group async prefix load."""
        if block_ids:
            self.update_state_after_alloc_by_layer_group(request, [block_ids])

    def update_state_after_alloc_by_layer_group(
        self, request: LlmRequest, block_ids_by_layer_group: List[List[int]]
    ):
        """Capture allocated destination pages for parked asynchronous prefix loads.

        Parked async-loading requests are skipped by `SchedulerOutputManager.build_scheduler_output`,
        so their destination page indices arrive here rather than in `SchedulerOutput.new_requests`.
        """
        state = self._requests.get(request.request_id)
        if state is None or not state.load_is_async:
            return

        honoured_tokens = getattr(request, "py_num_connector_matched_tokens", None)
        if honoured_tokens is None:
            honoured_blocks = state.load_blocks
        else:
            honoured_blocks = min(
                state.load_blocks, max(0, int(honoured_tokens) // self._tokens_per_block)
            )

        transfers = RequestTransfers(request.request_id)
        if block_ids_by_layer_group and honoured_blocks > 0:
            group_limit = min(len(indices) for indices in block_ids_by_layer_group)
            limit = min(len(state.chain.hashes), group_limit)
            for offset in range(honoured_blocks):
                block = state.load_first_block + offset
                if block >= limit:
                    break
                block_hash = state.chain.hashes[block]
                pages: List[PageTransfer] = []
                valid = True
                for lg_id, indices in enumerate(block_ids_by_layer_group):
                    page_index = int(indices[block])
                    if page_index == BAD_PAGE_INDEX:
                        valid = False
                        break
                    pages.append(PageTransfer(block_hash, lg_id, page_index))
                if valid:
                    transfers.pages.extend(pages)

        # Always enqueue the entry (even with 0 pages on a 0-block short honour)
        # so the worker reports this request completed on the next `get_finished`.
        self._pending_async_loads.append(transfers)
        state.saved_upto = max(state.saved_upto, state.load_first_block + honoured_blocks)
        state.load_blocks = 0
        state.load_is_async = False

    # ---- work lists ----

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> MooncakeStoreMetadata:
        """Turn this iteration's scheduled requests into load and save lists."""
        metadata = MooncakeStoreMetadata()
        if self._pending_async_loads:
            metadata.async_loads = self._pending_async_loads
            self._pending_async_loads = []
        for request_data in (*scheduler_output.new_requests, *scheduler_output.cached_requests):
            state = self._requests.get(request_data.request_id)
            if state is None:
                # Only requests that went through get_num_new_matched_tokens
                # have a hash chain.
                continue

            state.tokens.extend(request_data.new_tokens)
            state.chain.extend(state.tokens)
            self._record_pages(state, request_data)

            loads = self._loads_for(state, request_data)
            if loads.pages:
                metadata.loads.append(loads)

            # Whatever the store just supplied, and whatever the local cache
            # matched, is not ours to write back: the store already has the
            # former, and the latter was never allocated during this run.
            state.saved_upto = max(state.saved_upto, state.load_first_block + state.load_blocks)
            # An offer is consumed once. The load is issued in exactly the
            # iteration the runtime allocated pages to hold it.
            state.load_blocks = 0

            if self._config.role.saves:
                if self._config.eviction_only_save:
                    tags = self._eviction_tags_for(state, request_data)
                    if tags.block_ordinals:
                        metadata.eviction_tags.append(tags)
                else:
                    saves = self._saves_for(state, request_data)
                    if saves.pages:
                        state.emitted_saves = True
                        metadata.saves.append(saves)
        return metadata

    def request_finished(self, request: LlmRequest, cache_block_ids: List[int]) -> bool:
        """Report whether pages must stay pinned for in-flight saves.

        Whether a write has landed is known per rank and this runs only on the
        leader, so the answer is "any save was emitted" rather than "a save is
        in flight". A request whose writes already retired is reported done by
        the next `get_finished`, costing one iteration; the exact answer would
        cost a per-rank report back to the leader.

        Returns:
            True when this request handed any page to the background save
            thread, so freeing its pages now could let a later request
            overwrite bytes mid-transfer.
        """
        state = self._requests.pop(request.request_id, None)
        self._drop_lookup_state(request.request_id)
        if self._pending_async_loads:
            self._pending_async_loads = [
                entry for entry in self._pending_async_loads if entry.request_id != request.request_id
            ]
        return bool(state is not None and state.emitted_saves)

    def request_finished_by_layer_group(
        self, request: LlmRequest, cache_block_ids_by_layer_group: List[List[int]]
    ) -> bool:
        """Per-layer-group companion to `request_finished`."""
        return self.request_finished(request, [])

    def request_reset(self, request: LlmRequest) -> None:
        """Forget a request whose pages were released for it to run again.

        `pages` and `saved_upto` describe the allocation that was just freed,
        and the lookup preceding the next attempt rebuilds the rest.
        """
        self._requests.pop(request.request_id, None)
        self._drop_lookup_state(request.request_id)
        if self._pending_async_loads:
            self._pending_async_loads = [
                entry for entry in self._pending_async_loads if entry.request_id != request.request_id
            ]

    # ---- internals ----

    def _require_worker(self) -> MooncakeStoreConnectorWorker:
        if self._worker is None:
            self._worker = resolve_local_worker()
        return self._worker

    def _get_or_create_state(self, request: LlmRequest, scope: ReuseScope) -> _RequestState:
        state = self._requests.get(request.request_id)
        if state is None:
            state = _RequestState(BlockHashChain(self._tokens_per_block, scope=scope))
            self._requests[request.request_id] = state
        return state

    def _state_for(
        self, request: LlmRequest, tokens: List[int], scope: ReuseScope
    ) -> _RequestState:
        state = self._get_or_create_state(request, scope)
        # The lookup runs before the request is scheduled, so the chain has to
        # be ready before any scheduler output exists.
        state.chain.extend(tokens)
        return state

    def _record_pages(self, state: _RequestState, request_data: RequestData) -> None:
        """Record this step's live page slot indices, by block ordinal.

        When `all_block_ids_by_layer_group` is supplied (KVCacheManagerV2),
        replace `state.pages` with the live GPU-locked slot snapshot for this
        iteration so any page reassigned after suspend/host-eviction/resume
        never carries a stale pre-eviction slot_id.
        """
        live_by_group = getattr(request_data, "all_block_ids_by_layer_group", None)
        if live_by_group:
            for layer_group_id, indices in enumerate(live_by_group):
                state.pages[layer_group_id] = [int(index) for index in indices]
            return
        by_group = request_data.new_block_ids_by_layer_group
        if not by_group:
            # The flat `new_block_ids` the manager also fills does not say
            # which layer group its indices belong to, so it is unusable here.
            return
        for layer_group_id, indices in enumerate(by_group):
            state.pages.setdefault(layer_group_id, []).extend(int(index) for index in indices)

    def _addressable_blocks(self, state: _RequestState) -> int:
        """Block ordinals that are both hashed and backed by a page everywhere."""
        if not state.pages:
            return 0
        return min(len(state.chain.hashes), min(len(indices) for indices in state.pages.values()))

    def _loads_for(self, state: _RequestState, request_data: RequestData) -> RequestTransfers:
        transfers = RequestTransfers(request_data.request_id)
        limit = self._addressable_blocks(state)
        for offset in range(state.load_blocks):
            block = state.load_first_block + offset
            if block >= limit:
                # The runtime allocated fewer pages than it accepted tokens
                # for, so the tail of the offer has nowhere to land. Dropping
                # it here leaves the runtime to recompute it.
                break
            self._append_pages(state, transfers, block)
        return transfers

    def _saves_for(self, state: _RequestState, request_data: RequestData) -> RequestTransfers:
        transfers = RequestTransfers(request_data.request_id)
        limit = self._addressable_blocks(state)
        for block in range(state.saved_upto, limit):
            self._append_pages(state, transfers, block)
        state.saved_upto = max(state.saved_upto, limit)
        return transfers

    def _eviction_tags_for(
        self, state: _RequestState, request_data: RequestData
    ) -> RequestEvictionTags:
        """Emit 16-byte block hashes for newly computed full blocks to tag on KVCM2 CommittedPages."""
        tags = RequestEvictionTags(request_data.request_id)
        limit = self._addressable_blocks(state)
        for block in range(state.saved_upto, limit):
            if any(indices[block] == BAD_PAGE_INDEX for indices in state.pages.values()):
                continue
            tags.block_ordinals.append(block)
            tags.block_hashes.append(state.chain.hashes[block])
        state.saved_upto = max(state.saved_upto, limit)
        return tags

    def _append_pages(self, state: _RequestState, transfers: RequestTransfers, block: int) -> None:
        """Add one block's page from every layer group, or none of them."""
        block_hash = state.chain.hashes[block]
        pages: List[PageTransfer] = []
        for layer_group_id, indices in state.pages.items():
            page_index = indices[block]
            if page_index == BAD_PAGE_INDEX:
                # A sliding window dropped the block in this group, and a
                # partial block is not a usable cache entry.
                return
            pages.append(PageTransfer(block_hash, layer_group_id, page_index))
        transfers.pages.extend(pages)
