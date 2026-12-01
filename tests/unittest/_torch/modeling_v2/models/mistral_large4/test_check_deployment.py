# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU deployment-check and runtime-hooks tests for all six Mistral Large 4 ModelCores."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    MistralLarge4CacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.runtime_hooks import (
    MistralLarge4PerfCacheManager,
    MistralLarge4SteadyDSABackend,
    build_dep_runtime_hooks,
    build_tep_runtime_hooks,
    build_tp_runtime_hooks,
    fused_spec_offsets_op,
)
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, MTPDecodingConfig, TorchLlmArgs
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only

_DUMMY_MODEL = "/tmp/dummy_ml4_model"
_PKG = "tensorrt_llm._torch.modeling_v2.models.mistral_large4"

_CORES = {
    "sm103_tep": ("mistral_large_4_nvfp4__sm_103__tep", "ModelingV2MistralLarge4Nvfp4Sm103Tep"),
    "sm103_dep": ("mistral_large_4_nvfp4__sm_103__dep", "ModelingV2MistralLarge4Nvfp4Sm103Dep"),
    "sm103_tp": ("mistral_large_4_nvfp4__sm_103__tp", "ModelingV2MistralLarge4Nvfp4Sm103Tp"),
    "sm107_tep": ("mistral_large_4_nvfp4__sm_107__tep", "ModelingV2MistralLarge4Nvfp4Sm107Tep"),
    "sm107_dep": ("mistral_large_4_nvfp4__sm_107__dep", "ModelingV2MistralLarge4Nvfp4Sm107Dep"),
    "sm107_tp": ("mistral_large_4_nvfp4__sm_107__tp", "ModelingV2MistralLarge4Nvfp4Sm107Tp"),
}


def _core_cls(key: str):
    subdir, cls_name = _CORES[key]
    mod = importlib.import_module(f"{_PKG}.{subdir}.modeling")
    return getattr(mod, cls_name)


def _mapping(layout: str, world: int, **extra) -> Mapping:
    base = dict(world_size=world, tp_size=world, gpus_per_node=min(world, 4))
    if layout == "tep":
        base.update(moe_ep_size=world, moe_tp_size=1, enable_attention_dp=False)
    elif layout == "dep":
        base.update(moe_ep_size=world, moe_tp_size=1, enable_attention_dp=True)
    elif layout == "tp":
        base.update(moe_ep_size=1, moe_tp_size=world, enable_attention_dp=False)
    else:
        raise ValueError(layout)
    base.update(extra)
    return Mapping(**base)


def _model_cfg(mapping: Mapping, *, spec_config=None, kv_algo=QuantAlgo.FP8) -> ModelConfig:
    pretrained = PretrainedConfig(
        architectures=["MistralLarge4ForCausalLM"],
        num_hidden_layers=72,
        hidden_size=6144,
        num_attention_heads=64,
        n_routed_experts=128,
        n_shared_experts=1,
        moe_intermediate_size=6144,
        intermediate_size=24576,
        vocab_size=204800,
    )
    return ModelConfig(
        pretrained_config=pretrained,
        mapping=mapping,
        spec_config=spec_config,
        quant_config=QuantConfig(kv_cache_quant_algo=kv_algo),
    )


def _llm_args(*, use_v2_kv: bool = True, kv_dtype: str = "auto", tpb: int = 32) -> TorchLlmArgs:
    return TorchLlmArgs(
        model=_DUMMY_MODEL,
        modeling_v2="require",
        kv_cache_config=KvCacheConfig(
            use_kv_cache_manager_v2=use_v2_kv, dtype=kv_dtype, tokens_per_block=tpb
        ),
    )


@pytest.mark.parametrize(
    "core_key, sm, mapping_spec, llm_kw, spec_cfg, env, match",
    [
        # Accepted deployments across all 6 ModelCores (including SM107 TP16 & megakernel).
        ("sm103_tep", (10, 3), ("tep", 4, {}), {}, None, {}, None),
        ("sm103_tep", (10, 3), ("tep", 8, {}), {}, None, {}, None),
        ("sm103_dep", (10, 3), ("dep", 4, {}), {}, None, {}, None),
        ("sm103_dep", (10, 3), ("dep", 8, {}), {}, None, {}, None),
        ("sm103_tp", (10, 3), ("tp", 4, {}), {}, None, {}, None),
        ("sm103_tp", (10, 3), ("tp", 8, {}), {}, None, {}, None),
        ("sm107_tep", (10, 7), ("tep", 4, {}), {}, None, {}, None),
        ("sm107_tep", (10, 7), ("tep", 8, {}), {}, None, {}, None),
        ("sm107_dep", (10, 7), ("dep", 4, {}), {}, None, {}, None),
        ("sm107_dep", (10, 7), ("dep", 8, {}), {}, None, {}, None),
        ("sm107_tp", (10, 7), ("tp", 4, {}), {}, None, {}, None),
        ("sm107_tp", (10, 7), ("tp", 8, {}), {}, None, {}, None),
        ("sm107_tp", (10, 7), ("tp", 16, {}), {}, None, {}, None),
        (
            "sm107_tp",
            (10, 7),
            ("tp", 16, {}),
            {"tpb": 64},
            None,
            {"TRTLLM_ML4_MEGAKERNEL": "1"},
            None,
        ),
        # Rejected deployments: SM mismatch, unsupported world/layout, KV cache, spec, megakernel.
        ("sm107_tp", (10, 3), ("tp", 4, {}), {}, None, {}, "sm_107"),
        ("sm103_tp", (10, 3), ("tp", 16, {}), {}, None, {}, r"world_size=16"),
        ("sm107_dep", (10, 7), ("dep", 16, {}), {}, None, {}, r"world_size=16"),
        ("sm107_tep", (10, 7), ("tep", 16, {}), {}, None, {}, r"world_size=16"),
        (
            "sm107_dep",
            (10, 7),
            ("dep", 4, {"enable_lm_head_tp_in_adp": True}),
            {},
            None,
            {},
            "lm_head_tp_in_adp",
        ),
        (
            "sm107_tp",
            (10, 7),
            ("tp", 4, {"pp_size": 2, "world_size": 8, "tp_size": 4, "moe_tp_size": 4}),
            {},
            None,
            {},
            "pp=2",
        ),
        (
            "sm107_dep",
            (10, 7),
            ("dep", 4, {}),
            {"use_v2_kv": False},
            None,
            {},
            "use_kv_cache_manager_v2",
        ),
        ("sm107_tp", (10, 7), ("tp", 4, {}), {"kv_dtype": "bfloat16"}, None, {}, "fp8_ds_mla"),
        (
            "sm107_tp",
            (10, 7),
            ("tp", 4, {}),
            {},
            MTPDecodingConfig(max_draft_len=1),
            {},
            "speculative decoding MTP",
        ),
        (
            "sm107_dep",
            (10, 7),
            ("dep", 4, {}),
            {},
            None,
            {"TRTLLM_ML4_MEGAKERNEL": "1"},
            "TRTLLM_ML4_MEGAKERNEL=1",
        ),
        (
            "sm107_tp",
            (10, 7),
            ("tp", 8, {}),
            {},
            None,
            {"TRTLLM_ML4_MEGAKERNEL": "1"},
            "requires TP16",
        ),
        (
            "sm107_tp",
            (10, 7),
            ("tp", 16, {}),
            {"tpb": 128},
            None,
            {"TRTLLM_ML4_MEGAKERNEL": "1"},
            "tokens_per_block",
        ),
        (
            "sm107_tp",
            (10, 7),
            ("tp", 16, {}),
            {},
            None,
            {"TRTLLM_ML4_MEGAKERNEL": "maybe"},
            "must be 0 or 1",
        ),
    ],
)
def test_check_deployment_matrix(
    monkeypatch, core_key, sm, mapping_spec, llm_kw, spec_cfg, env, match
) -> None:
    """Every ModelCore's `check_deployment` accepts its supported matrix and refuses near-misses."""
    monkeypatch.delenv("TRTLLM_ML4_MEGAKERNEL", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    cls = _core_cls(core_key)
    layout, world, extra = mapping_spec
    m = _mapping(layout, world, **extra)
    mc = _model_cfg(m, spec_config=spec_cfg)
    args = _llm_args(**llm_kw)
    if match is None:
        assert cls.check_deployment(mc, args, sm) is None
    else:
        with pytest.raises(NoTarget, match=match):
            cls.check_deployment(mc, args, sm)


def test_runtime_hooks_builders_preserve_cache_manager() -> None:
    """Family runtime-hooks builders wire `MistralLarge4CacheManager` (or its perf subclass),
    fused spec-offset op, steady-decode backend, and eager-worker GC preservation."""
    mapping = SimpleNamespace(local_rank=1, enable_attention_dp=True)

    dep_graph = build_dep_runtime_hooks(mapping, use_cuda_graph=True)
    assert dep_graph.kv_cache_manager_cls is MistralLarge4PerfCacheManager
    assert issubclass(dep_graph.kv_cache_manager_cls, MistralLarge4CacheManager)
    assert dep_graph.attention_backend_cls is None
    assert dep_graph.steady_decode_prepare is False
    assert dep_graph.spec_offsets_op is fused_spec_offsets_op
    assert dep_graph.executor_events.disable_gc is True

    dep_eager = build_dep_runtime_hooks(mapping, use_cuda_graph=False)
    assert dep_eager.kv_cache_manager_cls is MistralLarge4CacheManager
    assert dep_eager.pack_step_inputs is False
    assert dep_eager.skip_unchanged_h2d is False
    assert dep_eager.executor_events.disable_gc is False

    for builder in (build_tp_runtime_hooks, build_tep_runtime_hooks):
        hooks = builder(SimpleNamespace(local_rank=0), use_cuda_graph=True)
        assert hooks.kv_cache_manager_cls is MistralLarge4PerfCacheManager
        assert issubclass(hooks.kv_cache_manager_cls, MistralLarge4CacheManager)
        assert hooks.attention_backend_cls is MistralLarge4SteadyDSABackend
        assert hooks.steady_decode_prepare is True
        assert hooks.spec_offsets_op is fused_spec_offsets_op
