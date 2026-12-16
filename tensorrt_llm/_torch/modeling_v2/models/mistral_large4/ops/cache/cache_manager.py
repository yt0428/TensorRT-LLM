# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KV cache manager for Mistral-Large-4 checkpoints: an fp8_ds_mla latent pool with
cross-layer KV sharing.

The checkpoint names, per layer, the layer whose latent it attends over
(``kv_source_layers``); a layer is a KV *owner* when that is itself. Only owners get
a latent page, so a sharing layer allocates no latent at all and its readers address
its source's page. Every latent row is the fp8_ds_mla token the reference
implementation writes::

    [ 512 x e4m3 NoPE | 4 x fp32 power-of-two tile scale | 64 x bf16 RoPE ]  = 656 B

The indexer K cache is the DSA one (``index_head_dim`` e4m3 + one fp32 scale per key)
on every ``index_sharing == 'full'`` layer, owners and sharers alike. Indexer
pages belong to their logical layers independently of latent ownership.

Bytes per token = owners x 656 + full-indexer layers x 132.
The targets declare this manager (``RuntimeHooks.kv_cache_manager_cls``) in place of the
``DSACacheManagerV2`` the engine resolves for their DSA config, so it requires KV cache
manager V2.
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import TYPE_CHECKING, List, Optional, Sequence, Union

import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import (
    DSA_SPARSE_UNIT_TOKENS,
    DSACacheManagerV2,
    _get_indexer_k_cache_bytes_per_token,
    derive_indexer_k_cache_layer_mask,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa.params import DSAParams
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role
from tensorrt_llm._torch.pyexecutor.kv_cache.sparse_offload_memory import sparse_cache_config
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.executor import KvCacheConfig
from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    DataRole,
    LayerId,
    PageIndexMode,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import KVCacheManagerConfig as KVCacheManagerConfigPy

if TYPE_CHECKING:
    import tensorrt_llm.bindings
    from tensorrt_llm.llmapi.llm_args import DecodingBaseConfig, SparseAttentionConfig

    ModelConfig = tensorrt_llm.bindings.ModelConfig

#: The latent row each owner layer stores per token, in bytes.
DIM_NOPE = 512
DIM_ROPE = 64
QUANT_TILE = 128
SCALE_BYTES = DIM_NOPE // QUANT_TILE * 4
ROPE_OFFSET = DIM_NOPE + SCALE_BYTES
TOKEN_BYTES = ROPE_OFFSET + DIM_ROPE * 2  # 656
#: The layout name targets check before they address the pool.
LATENT_LAYOUT = "fp8_ds_mla"
_INDEXER_QUANT_BLOCK = 128
#: Default host-offloaded owner layer count (30 GPU / 33 Host on 63-owner Mistral Large 4).
DEFAULT_ML4_HOST_OFFLOAD_LAYERS = 33


def select_ml4_offload_layers(
    sources: Sequence[int],
    *,
    num_host_layers: int = DEFAULT_ML4_HOST_OFFLOAD_LAYERS,
    explicit_layer_ids: Optional[Sequence[int]] = None,
) -> tuple[list[int], list[int], list[int]]:
    """Partition ML4 KV owner layers into GPU-resident and Host-offloaded subsets.

    Shared KV source layers (any owner referenced by at least one sharer layer,
    such as Layer 35 and its 9 KV sharers) are always kept on GPU so sharer layers
    never incur redundant host fetches.

    Returns:
        ``(gpu_owner_layers, host_offload_layers, protected_shared_owners)`` sorted ascending.
    """
    owners = [i for i, s in enumerate(sources) if s == i]
    shared_owners = sorted({int(s) for i, s in enumerate(sources) if int(s) != i})
    shared_set = set(shared_owners)
    eligible = [i for i in owners if i not in shared_set]

    if explicit_layer_ids is not None:
        requested = sorted({int(i) for i in explicit_layer_ids})
        owner_set = set(owners)
        for layer_id in requested:
            if layer_id not in owner_set:
                raise ValueError(
                    f"offload_layer_ids entry {layer_id} is not a KV owner layer (sharer or out of range)"
                )
            if layer_id in shared_set:
                raise ValueError(
                    f"offload_layer_ids entry {layer_id} is a shared KV source layer (kept on GPU)"
                )
        host_layers = requested
    else:
        if num_host_layers < 0 or num_host_layers > len(eligible):
            raise ValueError(
                f"Requested {num_host_layers} host offload layers, but only {len(eligible)} "
                f"non-shared owner layers are eligible (protected shared owners: {shared_owners})"
            )
        # Keep early layers and all shared KV owners on GPU; offload the trailing non-shared owners.
        host_layers = eligible[len(eligible) - num_host_layers :] if num_host_layers > 0 else []

    host_set = set(host_layers)
    gpu_layers = [i for i in owners if i not in host_set]
    return gpu_layers, host_layers, shared_owners


def ml4_offload_selection_groups(
    offloaded_layers: Sequence[int],
    index_sharing: Sequence[str],
) -> tuple[list[tuple[int, tuple[int, ...]]], list[int]]:
    """Group host-offloaded ML4 layers by shared-indexer selection owner.

    Returns:
        ``(groups, split_leaders)`` where ``groups`` is a list of
        ``(selection_owner, (member_layers...))`` sorted ascending, and
        ``split_leaders`` lists base full-indexer leaders whose 3-layer group was
        split across the GPU/Host boundary.
    """
    offload_set = set(int(i) for i in offloaded_layers)
    if not offload_set:
        return [], []
    base_groups: dict[int, list[int]] = {}
    leader = 0
    for layer_idx, role in enumerate(index_sharing):
        if role == "full" or layer_idx == 0:
            leader = layer_idx
        base_groups.setdefault(leader, []).append(layer_idx)
    groups: list[tuple[int, tuple[int, ...]]] = []
    split_leaders: list[int] = []
    for base_leader, members in sorted(base_groups.items()):
        offloaded_members = tuple(m for m in members if m in offload_set)
        if not offloaded_members:
            continue
        groups.append((offloaded_members[0], offloaded_members))
        if len(offloaded_members) < len(members):
            split_leaders.append(base_leader)
    return groups, split_leaders


def kv_source_layers(pretrained_config) -> Optional[List[int]]:
    """The checkpoint's per-layer KV source, or None when it shares nothing."""
    sources = getattr(pretrained_config, "kv_source_layers", None)
    if sources is None:
        return None
    return [int(s) for s in sources]


def latent_cache_bytes_per_token(
    sources: List[int], indexer_mask: List[bool], indexer_bytes: int
) -> int:
    """Owners x 656 + full-indexer layers x the indexer bytes."""
    owners = sum(1 for i, s in enumerate(sources) if s == i)
    return owners * TOKEN_BYTES + sum(indexer_mask) * indexer_bytes


def _indexer_bytes(sparse_params: DSAParams) -> int:
    return _get_indexer_k_cache_bytes_per_token(
        sparse_params.index_head_dim,
        _INDEXER_QUANT_BLOCK,
        sparse_params.indexer_k_dtype == "fp4",
    )


class MistralLarge4CacheManager(DSACacheManagerV2):
    """DSA cache manager with an owner-only fp8_ds_mla latent pool (see module doc)."""

    latent_layout = LATENT_LAYOUT
    latent_token_bytes = TOKEN_BYTES

    def __init__(
        self,
        kv_cache_config: KvCacheConfig,
        kv_cache_type: CacheTypeCpp,
        *,
        num_layers: int,
        num_kv_heads: Union[int, List[Optional[int]]],
        head_dim: int,
        tokens_per_block: int,
        max_seq_len: int,
        max_batch_size: int,
        mapping: Mapping,
        dtype: DataType = DataType.HALF,
        spec_config: Optional["DecodingBaseConfig"] = None,
        layer_mask: Optional[List[bool]] = None,
        max_num_tokens: int = 8192,
        model_config: Optional["ModelConfig"] = None,
        max_beam_width: int = 1,
        sparse_attention_config: Optional["SparseAttentionConfig"] = None,
        pretrained_config=None,
        **kwargs,
    ) -> None:
        sources = kv_source_layers(pretrained_config)
        if sparse_attention_config is None and model_config is not None:
            sparse_attention_config = model_config.sparse_attention_config
        indexer_mask = derive_indexer_k_cache_layer_mask(
            sparse_attention_config, pretrained_config, num_layers
        )
        # The routed targets fix this structure (mistral_large4/routing.py): one SELFKONLY
        # 512+64 MLA latent per layer at pp_size 1, sources that own their latent, and an
        # indexer K-cache on every latent-sharing layer.
        assert (
            sources is not None
            and len(sources) == num_layers
            and all(sources[source] == source <= layer for layer, source in enumerate(sources))
            and all(indexer_mask[layer] for layer, source in enumerate(sources) if source != layer)
            and mapping.pp_size == 1
            and kv_cache_type == CacheTypeCpp.SELFKONLY
            and num_kv_heads
            in (1, [1] * num_layers, [1 if s == i else None for i, s in enumerate(sources)])
            and head_dim == DIM_NOPE + DIM_ROPE
        ), "the Mistral-Large-4 latent cache needs the routed targets' layer structure"
        # Separate-draft allocation passes an all-target-layer mask. Physical
        # latent ownership still comes exclusively from kv_source_layers.
        if layer_mask is not None and layer_mask != [True] * len(sources):
            raise NotImplementedError(
                f"{type(self).__name__} derives its layer mask from kv_source_layers"
            )
        if spec_config is not None and (
            not spec_config.spec_dec_mode.is_dspark()
            or spec_config.draft_is_embedded_in_target
            or spec_config._use_shared_kv_cache
        ):
            raise NotImplementedError(
                f"{type(self).__name__} supports DSpark with a separate draft KV pool only"
            )
        owner_heads = [1 if source == layer else None for layer, source in enumerate(sources)]
        requested = getattr(kv_cache_config, "dtype", "auto")
        if dtype != DataType.FP8 or requested not in ("auto", "fp8", "fp8_ds_mla"):
            raise ValueError(
                "the Mistral-Large-4 latent cache is fp8_ds_mla (656 B/token): set "
                "kv_cache_config.dtype to auto (the checkpoint's fp8_kv_cache), fp8 or "
                f"fp8_ds_mla; got dtype={requested!r} ({dtype})"
            )
        if getattr(kv_cache_config, "enable_kv_pool_rebalance", False):
            raise ValueError(
                "the fp8_ds_mla latent cache does not support enable_kv_pool_rebalance"
            )
        if requested == "fp8_ds_mla":
            # The generic DSA check for this dtype string describes the SM120 FlashInfer
            # inline-scale pages (576-element head, 64-token pages). This manager owns the
            # 656-byte layout itself and takes any page size, so hand the base the plain
            # FP8 element type.
            kv_cache_config = kv_cache_config.model_copy(update={"dtype": "fp8"})

        self.kv_source_layers = sources
        self.kv_owner_layers = [i for i, s in enumerate(sources) if s == i]
        self.kv_sharer_layers = [i for i, s in enumerate(sources) if s != i]

        offload_cfg = (
            sparse_attention_config.get_kv_cache_offload_config()
            if sparse_attention_config is not None
            else None
        )
        effective_sparse_cfg = sparse_attention_config
        if offload_cfg is not None:
            env_n = os.environ.get("TRTLLM_ML4_SPARSE_OFFLOAD_NUM_LAYERS")
            num_host = int(env_n) if env_n is not None else DEFAULT_ML4_HOST_OFFLOAD_LAYERS
            gpu_owners, host_owners, protected_shared = select_ml4_offload_layers(
                sources,
                num_host_layers=num_host,
                explicit_layer_ids=getattr(offload_cfg, "offload_layer_ids", None),
            )
            self.gpu_owner_layers = gpu_owners
            self.offloaded_owner_layers = host_owners
            self.protected_shared_owner_layers = protected_shared
            if not host_owners:
                # 0-layer shallow-sweep baseline: cleanly run dense GPU without sparse Batch overhead.
                offload_cfg = None
                effective_sparse_cfg = sparse_attention_config.model_copy(
                    update={"enable_kv_cache_offload": False, "kv_cache_offload_config": None}
                )
        else:
            self.gpu_owner_layers = list(self.kv_owner_layers)
            self.offloaded_owner_layers = []
            self.protected_shared_owner_layers = sorted(
                {int(s) for i, s in enumerate(sources) if int(s) != i}
            )
        self._offloaded_owner_set = frozenset(self.offloaded_owner_layers)
        index_sharing = list(getattr(pretrained_config, "index_sharing", None) or [])
        self._offload_selection_groups, self._offload_split_leaders = (
            ml4_offload_selection_groups(self.offloaded_owner_layers, index_sharing)
            if self.offloaded_owner_layers and len(index_sharing) == num_layers
            else ([], [])
        )
        # Verify step appends 1 + max_draft_len tokens; under the overlap scheduler, two
        # verify steps can be in flight concurrently before the older step's accepted tokens
        # are flushed to host history, alongside KVCacheManagerV2's _kv_alloc_extra_tokens.
        max_draft = (
            int(getattr(spec_config, "max_draft_len", 0) or 0) if spec_config is not None else 0
        )
        self._ml4_verify_tokens = 1 + max_draft
        extra_spec_tokens = max(0, max_draft - 1) if max_draft > 0 else 0
        max_concurrent_verify = 2 if max_draft > 0 else 1
        self._ml4_max_input_tokens = (
            max_concurrent_verify * self._ml4_verify_tokens + extra_spec_tokens
        )
        self._sparse_arena_kv_views: dict[int, torch.Tensor] = {}

        super().__init__(
            kv_cache_config,
            kv_cache_type,
            num_layers=num_layers,
            num_kv_heads=owner_heads,
            head_dim=TOKEN_BYTES,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            mapping=mapping,
            dtype=DataType.FP8,
            spec_config=spec_config,
            layer_mask=None,
            max_num_tokens=max_num_tokens,
            model_config=model_config,
            max_beam_width=max_beam_width,
            sparse_attention_config=effective_sparse_cfg,
            pretrained_config=pretrained_config,
            **kwargs,
        )
        if offload_cfg is not None:
            self._sparse_max_input_tokens = self._ml4_max_input_tokens
        actual_owners = [
            layer for local, layer in enumerate(self.pp_layers) if self.has_buffer(local, Role.KEY)
        ]
        if actual_owners != self.kv_owner_layers:
            raise RuntimeError(f"Physical KEY owners {actual_owners} do not match KV sources")

        num_groups = len(self._offload_selection_groups)
        num_followers = max(0, len(self.offloaded_owner_layers) - num_groups)
        group_summary = (
            f" ({num_groups} selection groups, {num_followers} shared followers, "
            f"{len(self._offload_split_leaders)} split boundary groups)"
            if self.offloaded_owner_layers
            else ""
        )
        logger.info(
            f"[{type(self).__name__}] {len(self.gpu_owner_layers)} GPU owners + "
            f"{len(self.offloaded_owner_layers)} host-offloaded owners{group_summary} x {TOKEN_BYTES} B "
            f"(protected shared GPU owners={self.protected_shared_owner_layers}) + "
            f"{sum(indexer_mask)} indexer layers x "
            f"{self.get_layer_bytes_per_token(0, Role.INDEX_KEY)} B; "
            f"max_input_tokens={self._ml4_max_input_tokens}, "
            f"sharers {self.kv_sharer_layers} read their GPU source's latent"
        )

    def get_disagg_pool_view_partition(
        self, layer_id: LayerId, role: DataRole
    ) -> tuple[str, int] | None:
        """Keep all head-independent INDEX_KEY layers in a single contiguous transfer view."""
        partition = super().get_disagg_pool_view_partition(layer_id, role)
        if role == Role.INDEX_KEY and partition is not None:
            return partition[0], 0
        return partition

    def _sparse_offload_stats_unit_bytes(self) -> int:
        return TOKEN_BYTES

    def _sparse_offload_layers_per_selection(self) -> float:
        if not self.offloaded_owner_layers:
            return 1.0
        num_groups = len(self._offload_selection_groups)
        if num_groups > 0:
            return len(self.offloaded_owner_layers) / float(num_groups)
        leaders = self._offload_selection_leaders()
        unique_groups = {owner if owner is not None else layer for layer, owner in leaders.items()}
        return len(self.offloaded_owner_layers) / float(max(len(unique_groups), 1))

    def _check_dsa_offload_support(self, dtype: DataType) -> None:
        """Allow lossless fp8_ds_mla sparse offload on ML4 (forbid FP4 KV)."""
        if dtype != DataType.FP8:
            raise ValueError(
                f"{type(self).__name__} sparse offload requires lossless fp8_ds_mla (FP8), got {dtype}"
            )
        if self._sparse_offload_topk is None or self._sparse_offload_topk <= 0:
            raise ValueError("ML4 sparse KV cache offload requires a positive index_topk")

    def _offload_selection_leaders(self) -> dict[int, int | None]:
        """Compute shared selection leaders restricted to host-offloaded owner layers.

        When a shared-indexer group spans the GPU/Host boundary (for example,
        group ``[28, 29, 30]`` under 30/33 offload where layer 28 stays on GPU
        and layers 29, 30 are host-offloaded), the first *offloaded* member
        (layer 29) becomes the group's ``selection_owner`` so it invokes
        ``resolve_sparse_selection`` once before ``fetch_resolved_pages`` runs
        for every offloaded member in that group.
        """
        base_leaders = self._selection_leaders()
        groups: dict[int, list[int]] = {}
        for layer in sorted(self.offloaded_owner_layers):
            base_leader = base_leaders.get(layer)
            if base_leader is not None:
                groups.setdefault(base_leader, []).append(layer)
        result: dict[int, int | None] = {}
        for members in groups.values():
            if len(members) > 1:
                owner = members[0]
                for layer in members:
                    result[layer] = owner
            else:
                result[members[0]] = None
        return result

    def _build_cache_config(self, config: KVCacheManagerConfigPy) -> KVCacheManagerConfigPy:
        """Mark only the selected non-shared owner layers ``is_sparse=True``.

        GPU-resident owner layers (including Layer 35 and any other shared KV source)
        keep dense GPU ``KEY`` buffers; host-offloaded owner layers receive pinned
        host-backed ``KEY`` pools and a ``SparseCacheConfig`` sized for
        ``topk * max_input_tokens`` (DSpark K=3 verify support).
        """
        if self._sparse_kv_offload is None or not self._offloaded_owner_set:
            return config

        leaders = self._offload_selection_leaders()
        verify_tokens = self._ml4_verify_tokens
        max_input = self._ml4_max_input_tokens
        selection_width = int(self._sparse_offload_topk) * verify_tokens

        def selection_id(global_layer_idx: int) -> int | None:
            leader = leaders.get(global_layer_idx)
            return None if leader is None else -(leader + 1)

        layers = []
        for layer in config.layers:
            if not isinstance(layer, AttentionLayerConfig):
                layers.append(layer)
                continue
            global_layer = self.pp_layers[int(layer.layer_id)]
            if global_layer not in self._offloaded_owner_set:
                layers.append(layer)
                continue
            buffers = [
                BufferConfig(role=buf.role, size=buf.size, is_sparse=True)
                if buf.role == Role.KEY
                else buf
                for buf in layer.buffers
            ]
            layers.append(
                AttentionLayerConfig(
                    layer_id=layer.layer_id,
                    buffers=buffers,
                    sliding_window_size=layer.sliding_window_size,
                    num_sink_tokens=layer.num_sink_tokens,
                    sparse_cache=sparse_cache_config(
                        num_selected_units=selection_width,
                        unit_tokens=DSA_SPARSE_UNIT_TOKENS,
                        tokens_per_block=self.tokens_per_block,
                        gpu_cache_factor=self._sparse_kv_offload.gpu_cache_factor,
                        selection_id=selection_id(global_layer),
                        max_input_tokens=max_input,
                    ),
                )
            )
        return replace(config, layers=layers)

    def get_sparse_offload_descriptors(self):
        """Return sparse arena descriptors for only the host-offloaded owner layers."""
        if not self._enable_kv_cache_offload or not self._offloaded_owner_set:
            return {}
        layout = self._sparse_arena_layout()
        leaders = self._offload_selection_leaders()
        return {
            layer: self._build_sparse_offload_descriptor(
                layout,
                self.layer_offsets[layer],
                Role.KEY,
                unit_tokens=DSA_SPARSE_UNIT_TOKENS,
                scale_role=None,
                selection_owner=leaders.get(layer),
                name=f"ML4 Layer {layer}",
            )
            for layer in self.offloaded_owner_layers
        }

    def is_layer_sparse_offloaded(self, layer_idx: int) -> bool:
        """Whether ``layer_idx``'s KV source lives in pinned host sparse memory."""
        return self.kv_source_layers[layer_idx] in self._offloaded_owner_set

    def get_sparse_arena_kv(self, layer_idx: int) -> torch.Tensor:
        """Return a FlashMLA-compatible uint8 ``[rows, 1, 1, 656]`` view of a layer's sparse arena."""
        source = self.kv_source_layers[layer_idx]
        if source not in self._offloaded_owner_set:
            raise ValueError(f"Layer {layer_idx} (source {source}) is GPU-resident, not offloaded")
        cached = self._sparse_arena_kv_views.get(source)
        if cached is not None:
            return cached
        desc = self.get_sparse_offload_descriptors()[source]
        base = desc.arena_base_addresses[desc.data_buffer_index]
        rows = desc.arena_row_counts[desc.data_buffer_index]
        view = convert_to_torch_tensor(TensorWrapper(base, torch.uint8, [rows, 1, 1, TOKEN_BYTES]))
        self._sparse_arena_kv_views[source] = view
        return view

    def _kv_pool_mapping_offset(
        self, layer_id: LayerId, layer_group_id: int, key_base_addr: int
    ) -> int:
        source = self.kv_source_layers[self.pp_layers[int(layer_id)]]
        if source in self._offloaded_owner_set:
            # Sparse-offloaded owner layers live in pinned host history pools rather
            # than the contiguous GPU KEY pool. The ML4 forward reads them via
            # get_sparse_arena_kv(), never via kv_cache_pool_pointers/mapping.
            return 0
        # When partial-layer sparse offload is active, _pool_layer_ids_by_role may
        # have picked a host-offloaded layer as the group representative (giving a
        # host-memory key_base_addr). Always anchor GPU-resident owners against the
        # GPU-resident owner pool base address.
        if self._offloaded_owner_set:
            gpu_base = min(
                self.impl.get_mem_pool_base_address(
                    self.layer_offsets[owner], Role.KEY, PageIndexMode.SHARED
                )
                for owner in self.gpu_owner_layers
            )
            key_base_addr = gpu_base
        return super()._kv_pool_mapping_offset(
            self.layer_offsets[source], layer_group_id, key_base_addr
        )

    def get_unique_primary_pool(self) -> torch.Tensor:
        """Return the contiguous GPU-resident latent pool in physical owner order."""
        if self._unique_primary_pool is not None:
            return self._unique_primary_pool
        gpu_owners = self.gpu_owner_layers
        gpu_local_ids = {self.layer_offsets[layer] for layer in gpu_owners}
        key_buffers = [
            buffer
            for buffer in self.impl.all_buffer_ids
            if buffer.role == Role.KEY and int(buffer.layer_id) in gpu_local_ids
        ]
        pages = self.impl.get_aggregated_pages(key_buffers)
        if len(pages) != 1:
            raise ValueError("ML4 latent kernels require a single contiguous GPU KEY pool")
        page = pages[0]
        bytes_per_slot = len(gpu_owners) * self.tokens_per_block * TOKEN_BYTES
        if (
            int(page.size) != bytes_per_slot
            or int(page.stride) != bytes_per_slot
            or any(int(buffer.expansion) != 1 for buffer in page.buffers)
        ):
            raise ValueError("ML4 latent kernels require packed, unexpanded GPU KEY pages")
        self._unique_primary_pool = convert_to_torch_tensor(
            TensorWrapper(
                page.base,
                self.dtype,
                [
                    self.blocks_in_primary_pool,
                    len(gpu_owners),
                    1,
                    self.tokens_per_block * TOKEN_BYTES,
                ],
            )
        )
        return self._unique_primary_pool

    @staticmethod
    def get_cache_size_per_token(
        model_config: "ModelConfig",
        mapping: Mapping,
        num_layers: Optional[int] = None,
        **kwargs,
    ) -> int:
        """GPU-resident owners x 656 + full-indexer layers x indexer bytes."""
        config = model_config.pretrained_config
        sources = kv_source_layers(config)
        if sources is None or num_layers is not None:
            raise ValueError("the Mistral-Large-4 cache is sized from its own kv_source_layers")
        sparse = model_config.sparse_attention_config
        indexer_mask = derive_indexer_k_cache_layer_mask(sparse, config, len(sources))
        offload_cfg = sparse.get_kv_cache_offload_config() if sparse is not None else None
        if offload_cfg is not None:
            env_n = os.environ.get("TRTLLM_ML4_SPARSE_OFFLOAD_NUM_LAYERS")
            num_host = int(env_n) if env_n is not None else DEFAULT_ML4_HOST_OFFLOAD_LAYERS
            gpu_owners, _, _ = select_ml4_offload_layers(
                sources,
                num_host_layers=num_host,
                explicit_layer_ids=getattr(offload_cfg, "offload_layer_ids", None),
            )
            return len(gpu_owners) * TOKEN_BYTES + sum(indexer_mask) * _indexer_bytes(
                sparse.to_sparse_params(pretrained_config=config)
            )
        return latent_cache_bytes_per_token(
            sources, indexer_mask, _indexer_bytes(sparse.to_sparse_params(pretrained_config=config))
        )

    # ---- accessors the targets read ----

    def latent_pool_row(self, layer_idx: int) -> int:
        """The latent page row (0..owners-1) layer `layer_idx` reads: its source's."""
        source = self.layer_offsets[self.kv_source_layers[layer_idx]]
        return self.get_primary_pool_page_index_params(source)[1]

    def get_latent_pool(self) -> torch.Tensor:
        """The whole latent pool as uint8 `[blocks, owners, tokens_per_block, 656]`;
        the token at position p of a request whose block-table entry is b lives, for
        layer L, at `[b, latent_pool_row(L), p % tokens_per_block]`."""
        pool = self.get_unique_primary_pool()
        return pool.view(torch.uint8).view(
            pool.shape[0], pool.shape[1], self.tokens_per_block, TOKEN_BYTES
        )
