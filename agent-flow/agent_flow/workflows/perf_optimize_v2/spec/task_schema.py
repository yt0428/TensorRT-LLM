# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Closed-key task schema (``task.yaml``) and immutable run manifest builder.

A ``perf_optimize_v2`` task locks the race track and fairness boundaries
(``identity``, polymorphic ``scenario`` with immutable ``scenario_sha1``,
``gates``, ``budget``, ``search_space.bans``, and ``search_space.code_policy``)
without locking dynamic search solutions (topology, P:D ratio, concurrency) and
without restricting feature invention via a feature whitelist.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import yaml

from .site_schema import (
    ARCH_PATTERN,
    DeviceSpec,
    EnvironmentSpec,
    SiteSpec,
    load_and_validate_site_yaml,
    merge_site_into_task,
    reject_unknown_keys,
    validate_agents_block,
    validate_device_block,
    validate_environment_block,
)

SCHEMA_VERSION = "perf_optimize_v2/1.0"

HARNESS_KINDS: tuple[str, ...] = (
    "aiperf_agentx",
    "trtllm_bench",
    "ibc_trtllm",
    "custom_cmd",
)
OBJECTIVE_MODES: tuple[str, ...] = ("full_pareto", "target_regimes", "sla_constrained")
DEPLOYMENT_MODES: tuple[str, ...] = ("agg", "disagg")
APPROACH_KINDS: tuple[str, ...] = ("config", "code", "kernel")
NOISE_RULES: tuple[str, ...] = ("3se", "2se", "fixed_pct")
LOW_ROI_ACTIONS: tuple[str, ...] = ("notify", "prune_suggest", "stop")
IBC_MODES: tuple[str, ...] = ("e2e", "ctx_only", "gen_only")
AUTONOMY_MODES: tuple[str, ...] = ("unattended", "supervised")
AutonomyMode = Literal["unattended", "supervised"]

TASK_TOP_LEVEL_KEYS: tuple[str, ...] = (
    "identity",
    "scenario",
    "objective",
    "search_space",
    "gates",
    "budget",
    "device",
    "environment",
    "agents",
    "autonomy",
    "notes",
)
IDENTITY_KEYS: tuple[str, ...] = (
    "checkpoint_path",
    "arch",
    "trtllm_repo_path",
    "base_ref",
)
SCENARIO_KEYS: tuple[str, ...] = (
    "harness",
    "harness_config",
    "metric_policy",
    "invariants",
)
METRIC_POLICY_KEYS: tuple[str, ...] = (
    "x_axis",
    "y_axis",
    "count_cached_tokens",
    "extra_metrics",
)
AIPERF_AGENTX_CONFIG_KEYS: tuple[str, ...] = (
    "preset",
    "config_file",
    "duration_s",
    "concurrency_grid",
    "extra_args",
)
TRTLLM_BENCH_CONFIG_KEYS: tuple[str, ...] = (
    "isl",
    "osl",
    "dataset",
    "num_requests",
    "concurrency_grid",
    "config_file",
    "duration_s",
    "streaming",
    "extra_args",
)
IBC_TRTLLM_CONFIG_KEYS: tuple[str, ...] = (
    "preset",
    "config_file",
    "mode",
    "isl",
    "osl",
    "concurrency_grid",
    "duration_s",
    "rate_matching",
    "extra_args",
)
CUSTOM_CMD_CONFIG_KEYS: tuple[str, ...] = (
    "command",
    "config_file",
    "parser",
    "timeout_s",
    "env",
    "extra_args",
)
OBJECTIVE_KEYS: tuple[str, ...] = (
    "mode",
    "target_regimes",
    "constraints",
    "reference_frontier",
)
SEARCH_SPACE_KEYS: tuple[str, ...] = (
    "deployments",
    "gpu_budget_per_instance",
    "approaches",
    "bans",
    "code_policy",
    "seed_configs",
)
GPU_BUDGET_KEYS: tuple[str, ...] = ("min", "max")
CODE_POLICY_KEYS: tuple[str, ...] = (
    "auto_allowed_paths",
    "approval_required_paths",
    "denied_paths",
    "allow_co_authors",
)
GATES_KEYS: tuple[str, ...] = ("noise", "accuracy", "hygiene")
NOISE_GATE_KEYS: tuple[str, ...] = (
    "rule",
    "min_rel_pct",
    "gray_zone_pct",
    "idle_settle_s",
    "tradeoff_net_pct",
    "max_tradeoff_regress_pct",
)
ACCURACY_GATE_KEYS: tuple[str, ...] = ("l1_fast", "l2_milestone")
L1_ACCURACY_KEYS: tuple[str, ...] = (
    "logits_kl_max",
    "top1_match_min",
    "enabled",
    "max_tokens",
    "passkey_lengths",
    "passkey_cold_hot",
)
L2_ACCURACY_KEYS: tuple[str, ...] = (
    "benchmark",
    "reference",
    "reference_yaml",
    "model_key",
    "max_drop_pct",
    "k_se",
    "extra",
    "dataset_path",
    "natural_al_min",
    "natural_al_min_disagg",
    "passkey_lengths",
)
HYGIENE_GATE_KEYS: tuple[str, ...] = (
    "static_debt",
    "no_unregistered_env",
    "max_test_per_op",
    "require_dco",
    "forbid_co_authors",
)
BUDGET_KEYS: tuple[str, ...] = (
    "max_gpu_hours",
    "max_wall_hours",
    "min_marginal_roi_pct",
    "low_roi_action",
)


class TaskSchemaError(ValueError):
    """Raised when ``task.yaml`` fails closed-key or semantic validation."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_repo_prefix(entry: Any, where: str, errors: list[str]) -> str | None:
    if not _is_non_empty_str(entry):
        errors.append(f"'{where}' path prefix must be a non-empty string")
        return None
    cleaned = entry.strip()
    if cleaned.startswith("/"):
        errors.append(f"'{where}' entry {cleaned!r} must be repo-relative, not absolute")
        return None
    if any(part in (".", "..") for part in cleaned.strip("/").split("/")):
        errors.append(f"'{where}' entry {cleaned!r} must not contain '.' or '..' components")
        return None
    return cleaned


def _prefix_matches(path: str, prefix: str) -> bool:
    clean_path = path.lstrip("./")
    clean_prefix = prefix.lstrip("./")
    if clean_prefix.endswith("/"):
        return clean_path.startswith(clean_prefix)
    return clean_path == clean_prefix or clean_path.startswith(clean_prefix + "/")


@dataclass(frozen=True)
class IdentitySpec:
    """Immutable run identity."""

    checkpoint_path: str
    arch: str
    trtllm_repo_path: str
    base_ref: str = "upstream/main"

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_path": self.checkpoint_path,
            "arch": self.arch,
            "trtllm_repo_path": self.trtllm_repo_path,
            "base_ref": self.base_ref,
        }


@dataclass(frozen=True)
class MetricPolicySpec:
    """Locked Pareto axes and token-accounting policy."""

    x_axis: str = "interactivity_tok_s_user"
    y_axis: str = "throughput_tok_s_gpu"
    count_cached_tokens: bool = True
    extra_metrics: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "x_axis": self.x_axis,
            "y_axis": self.y_axis,
            "count_cached_tokens": self.count_cached_tokens,
        }
        if self.extra_metrics:
            out["extra_metrics"] = list(self.extra_metrics)
        return out


@dataclass(frozen=True)
class AiperfAgentxConfig:
    """Polymorphic harness config for ``aiperf_agentx`` (no ``isl``/``osl``)."""

    harness: Literal["aiperf_agentx"] = "aiperf_agentx"
    preset: str | None = None
    config_file: str | None = None
    duration_s: float | None = None
    concurrency_grid: tuple[int | str, ...] = ()
    extra_args: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.preset is not None:
            out["preset"] = self.preset
        if self.config_file is not None:
            out["config_file"] = self.config_file
        if self.duration_s is not None:
            out["duration_s"] = self.duration_s
        if self.concurrency_grid:
            out["concurrency_grid"] = list(self.concurrency_grid)
        if self.extra_args:
            out["extra_args"] = list(self.extra_args)
        return out


@dataclass(frozen=True)
class TrtllmBenchConfig:
    """Polymorphic harness config for ``trtllm_bench``."""

    harness: Literal["trtllm_bench"] = "trtllm_bench"
    isl: int | None = None
    osl: int | None = None
    dataset: str | None = None
    num_requests: int | None = None
    concurrency_grid: tuple[int, ...] = ()
    config_file: str | None = None
    duration_s: float | None = None
    streaming: bool = True
    extra_args: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"streaming": self.streaming}
        if self.isl is not None:
            out["isl"] = self.isl
        if self.osl is not None:
            out["osl"] = self.osl
        if self.dataset is not None:
            out["dataset"] = self.dataset
        if self.num_requests is not None:
            out["num_requests"] = self.num_requests
        if self.concurrency_grid:
            out["concurrency_grid"] = list(self.concurrency_grid)
        if self.config_file is not None:
            out["config_file"] = self.config_file
        if self.duration_s is not None:
            out["duration_s"] = self.duration_s
        if self.extra_args:
            out["extra_args"] = list(self.extra_args)
        return out


@dataclass(frozen=True)
class IbcTrtllmConfig:
    """Polymorphic harness config for ``ibc_trtllm``."""

    harness: Literal["ibc_trtllm"] = "ibc_trtllm"
    preset: str | None = None
    config_file: str | None = None
    mode: str = "e2e"
    isl: int | None = None
    osl: int | None = None
    concurrency_grid: tuple[int | str, ...] = ()
    duration_s: float | None = None
    rate_matching: bool = False
    extra_args: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"mode": self.mode, "rate_matching": self.rate_matching}
        if self.preset is not None:
            out["preset"] = self.preset
        if self.config_file is not None:
            out["config_file"] = self.config_file
        if self.isl is not None:
            out["isl"] = self.isl
        if self.osl is not None:
            out["osl"] = self.osl
        if self.concurrency_grid:
            out["concurrency_grid"] = list(self.concurrency_grid)
        if self.duration_s is not None:
            out["duration_s"] = self.duration_s
        if self.extra_args:
            out["extra_args"] = list(self.extra_args)
        return out


@dataclass(frozen=True)
class CustomCmdConfig:
    """Polymorphic harness config for ``custom_cmd``."""

    command: str
    harness: Literal["custom_cmd"] = "custom_cmd"
    config_file: str | None = None
    parser: str | None = None
    timeout_s: float | None = None
    env: dict[str, str] = field(default_factory=dict)
    extra_args: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"command": self.command}
        if self.config_file is not None:
            out["config_file"] = self.config_file
        if self.parser is not None:
            out["parser"] = self.parser
        if self.timeout_s is not None:
            out["timeout_s"] = self.timeout_s
        if self.env:
            out["env"] = dict(self.env)
        if self.extra_args:
            out["extra_args"] = list(self.extra_args)
        return out


HarnessConfig = AiperfAgentxConfig | TrtllmBenchConfig | IbcTrtllmConfig | CustomCmdConfig


@dataclass(frozen=True)
class ScenarioSpec:
    """Frozen race track: discriminated-union harness config, metric policy, invariants, SHA-1."""

    harness: str
    harness_config: HarnessConfig
    metric_policy: MetricPolicySpec = field(default_factory=MetricPolicySpec)
    invariants: dict[str, Any] = field(default_factory=dict)
    scenario_sha1: str = ""
    external_config_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "harness": self.harness,
            "harness_config": self.harness_config.to_dict(),
            "metric_policy": self.metric_policy.to_dict(),
            "invariants": copy.deepcopy(self.invariants),
            "scenario_sha1": self.scenario_sha1,
        }
        if self.external_config_sha256 is not None:
            out["external_config_sha256"] = self.external_config_sha256
        return out


@dataclass(frozen=True)
class ObjectiveSpec:
    """Campaign objective (defaults to unconstrained ``full_pareto``)."""

    mode: str = "full_pareto"
    target_regimes: tuple[Any, ...] = ()
    constraints: dict[str, Any] = field(default_factory=dict)
    reference_frontier: str | dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "target_regimes": copy.deepcopy(list(self.target_regimes)),
            "constraints": copy.deepcopy(self.constraints),
            "reference_frontier": copy.deepcopy(self.reference_frontier),
        }


@dataclass(frozen=True)
class GpuBudgetSpec:
    """Per-instance GPU count bounds."""

    min: int = 1
    max: int = 8

    def to_dict(self) -> dict[str, int]:
        return {"min": self.min, "max": self.max}


@dataclass(frozen=True)
class CodePolicySpec:
    """Path-based code risk tiers (autonomous, human-approval, and denied zones)."""

    auto_allowed_paths: tuple[str, ...] = ()
    approval_required_paths: tuple[str, ...] = ()
    denied_paths: tuple[str, ...] = ()
    allow_co_authors: bool = False

    def classify_path(
        self, path: str
    ) -> Literal["denied", "approval_required", "auto_allowed", "outside"]:
        """Classify a repo-relative path according to precedence: denied > approval > auto."""
        if any(_prefix_matches(path, prefix) for prefix in self.denied_paths):
            return "denied"
        if any(_prefix_matches(path, prefix) for prefix in self.approval_required_paths):
            return "approval_required"
        norm = path.replace("\\", "/").strip()
        while norm.startswith("./"):
            norm = norm[2:]
        if norm.lstrip("/") == "candidate_overlay.yaml":
            return "auto_allowed"
        if not self.auto_allowed_paths:
            return "auto_allowed"
        if any(_prefix_matches(path, prefix) for prefix in self.auto_allowed_paths):
            return "auto_allowed"
        return "outside"

    def to_dict(self) -> dict[str, Any]:
        return {
            "auto_allowed_paths": list(self.auto_allowed_paths),
            "approval_required_paths": list(self.approval_required_paths),
            "denied_paths": list(self.denied_paths),
            "allow_co_authors": self.allow_co_authors,
        }


@dataclass(frozen=True)
class SearchSpaceSpec:
    """Open innovation search space bounded by blacklist ``bans`` and ``code_policy``."""

    deployments: tuple[str, ...] = ("agg", "disagg")
    gpu_budget_per_instance: GpuBudgetSpec = field(default_factory=GpuBudgetSpec)
    approaches: tuple[str, ...] = ("config", "code", "kernel")
    bans: tuple[str, ...] = ()
    code_policy: CodePolicySpec = field(default_factory=CodePolicySpec)
    seed_configs: tuple[Any, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "deployments": list(self.deployments),
            "gpu_budget_per_instance": self.gpu_budget_per_instance.to_dict(),
            "approaches": list(self.approaches),
            "bans": list(self.bans),
            "code_policy": self.code_policy.to_dict(),
            "seed_configs": copy.deepcopy(list(self.seed_configs)),
        }


@dataclass(frozen=True)
class NoiseGateSpec:
    """Statistical noise & gray-zone gate settings."""

    rule: str = "3se"
    min_rel_pct: float = 1.0
    gray_zone_pct: float = 2.5
    idle_settle_s: float = 30.0
    tradeoff_net_pct: float = 1.0
    max_tradeoff_regress_pct: float = 2.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "min_rel_pct": self.min_rel_pct,
            "gray_zone_pct": self.gray_zone_pct,
            "idle_settle_s": self.idle_settle_s,
            "tradeoff_net_pct": self.tradeoff_net_pct,
            "max_tradeoff_regress_pct": self.max_tradeoff_regress_pct,
        }


@dataclass(frozen=True)
class L1AccuracySpec:
    """Fast L1 accuracy guard (multi-step logits KL, greedy exact match, cold/hot passkey)."""

    logits_kl_max: float = 0.05
    top1_match_min: float | None = None
    enabled: bool = True
    max_tokens: int = 32
    passkey_lengths: tuple[int, ...] = ()
    passkey_cold_hot: bool = True

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "logits_kl_max": self.logits_kl_max,
            "enabled": self.enabled,
        }
        if self.top1_match_min is not None:
            out["top1_match_min"] = self.top1_match_min
        if self.max_tokens != 32:
            out["max_tokens"] = self.max_tokens
        if self.passkey_lengths:
            out["passkey_lengths"] = list(self.passkey_lengths)
        if not self.passkey_cold_hot:
            out["passkey_cold_hot"] = self.passkey_cold_hot
        return out


@dataclass(frozen=True)
class L2AccuracySpec:
    """Milestone L2 accuracy gate configuration."""

    benchmark: str | None = None
    reference: float | None = None
    reference_yaml: str | None = None
    model_key: str | None = None
    max_drop_pct: float | None = None
    k_se: float | None = None
    extra: tuple[str, ...] = ()
    dataset_path: str | None = None
    natural_al_min: float | None = None
    natural_al_min_disagg: float | Literal["skip", "waive"] | None = None
    passkey_lengths: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.benchmark is not None:
            out["benchmark"] = self.benchmark
        if self.reference is not None:
            out["reference"] = self.reference
        if self.reference_yaml is not None:
            out["reference_yaml"] = self.reference_yaml
        if self.model_key is not None:
            out["model_key"] = self.model_key
        if self.max_drop_pct is not None:
            out["max_drop_pct"] = self.max_drop_pct
        if self.k_se is not None:
            out["k_se"] = self.k_se
        if self.extra:
            out["extra"] = list(self.extra)
        if self.dataset_path is not None:
            out["dataset_path"] = self.dataset_path
        if self.natural_al_min is not None:
            out["natural_al_min"] = self.natural_al_min
        if self.natural_al_min_disagg is not None:
            out["natural_al_min_disagg"] = self.natural_al_min_disagg
        if self.passkey_lengths:
            out["passkey_lengths"] = list(self.passkey_lengths)
        return out


@dataclass(frozen=True)
class AccuracyGateSpec:
    """Layered L1 + L2 accuracy gate configuration."""

    l1_fast: L1AccuracySpec = field(default_factory=L1AccuracySpec)
    l2_milestone: L2AccuracySpec = field(default_factory=L2AccuracySpec)

    def to_dict(self) -> dict[str, Any]:
        return {
            "l1_fast": self.l1_fast.to_dict(),
            "l2_milestone": self.l2_milestone.to_dict(),
        }


@dataclass(frozen=True)
class HygieneGateSpec:
    """30-second CPU static engineering hygiene gate settings."""

    static_debt: bool = True
    no_unregistered_env: bool = True
    max_test_per_op: float = 3.0
    require_dco: bool = True
    forbid_co_authors: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "static_debt": self.static_debt,
            "no_unregistered_env": self.no_unregistered_env,
            "max_test_per_op": self.max_test_per_op,
            "require_dco": self.require_dco,
            "forbid_co_authors": self.forbid_co_authors,
        }


@dataclass(frozen=True)
class GatesSpec:
    """Combined noise, accuracy, and static hygiene gates."""

    noise: NoiseGateSpec = field(default_factory=NoiseGateSpec)
    accuracy: AccuracyGateSpec = field(default_factory=AccuracyGateSpec)
    hygiene: HygieneGateSpec = field(default_factory=HygieneGateSpec)

    def to_dict(self) -> dict[str, Any]:
        return {
            "noise": self.noise.to_dict(),
            "accuracy": self.accuracy.to_dict(),
            "hygiene": self.hygiene.to_dict(),
        }


@dataclass(frozen=True)
class BudgetSpec:
    """Optional budget bounds and low-ROI action (never auto-stops by default)."""

    max_gpu_hours: float | None = None
    max_wall_hours: float | None = None
    min_marginal_roi_pct: float | None = None
    low_roi_action: str = "notify"

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_gpu_hours": self.max_gpu_hours,
            "max_wall_hours": self.max_wall_hours,
            "min_marginal_roi_pct": self.min_marginal_roi_pct,
            "low_roi_action": self.low_roi_action,
        }


@dataclass(frozen=True)
class TaskSpec:
    """Validated ``perf_optimize_v2`` campaign contract."""

    identity: IdentitySpec
    scenario: ScenarioSpec
    objective: ObjectiveSpec = field(default_factory=ObjectiveSpec)
    search_space: SearchSpaceSpec = field(default_factory=SearchSpaceSpec)
    gates: GatesSpec = field(default_factory=GatesSpec)
    budget: BudgetSpec = field(default_factory=BudgetSpec)
    device: DeviceSpec | None = None
    environment: EnvironmentSpec | None = None
    agents: dict[str, Any] = field(default_factory=dict)
    autonomy: AutonomyMode = "unattended"
    notes: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "identity": self.identity.to_dict(),
            "scenario": self.scenario.to_dict(),
            "objective": self.objective.to_dict(),
            "search_space": self.search_space.to_dict(),
            "gates": self.gates.to_dict(),
            "budget": self.budget.to_dict(),
            "autonomy": self.autonomy,
        }
        if self.device is not None:
            out["device"] = self.device.to_dict()
        if self.environment is not None:
            out["environment"] = self.environment.to_dict()
        if self.agents:
            out["agents"] = copy.deepcopy(self.agents)
        if self.notes:
            out["notes"] = self.notes
        return out


def compute_scenario_sha1(
    harness: str,
    harness_config: HarnessConfig,
    metric_policy: MetricPolicySpec,
    invariants: Mapping[str, Any],
    *,
    external_config_bytes: bytes | None = None,
) -> tuple[str, str | None]:
    """Compute immutable ``scenario_sha1`` incorporating external config file bytes."""
    ext_sha256: str | None = None
    if external_config_bytes is not None:
        ext_sha256 = hashlib.sha256(external_config_bytes).hexdigest()

    canonical = {
        "harness": harness,
        "harness_config": harness_config.to_dict(),
        "external_config_sha256": ext_sha256,
        "metric_policy": metric_policy.to_dict(),
        "invariants": dict(invariants),
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest(), ext_sha256


def _validate_identity(block: Any, errors: list[str]) -> IdentitySpec | None:
    if not isinstance(block, Mapping):
        errors.append("'identity' is required and must be a mapping")
        return None
    reject_unknown_keys(block, IDENTITY_KEYS, errors, where="identity")

    checkpoint = block.get("checkpoint_path")
    if not _is_non_empty_str(checkpoint):
        errors.append("'identity.checkpoint_path' is required and must be a non-empty string")
        checkpoint = ""

    arch = block.get("arch")
    if not isinstance(arch, str) or not ARCH_PATTERN.match(arch.strip()):
        errors.append(
            f"'identity.arch' is required (never inferred) and must match {ARCH_PATTERN.pattern}"
        )
        arch = ""

    repo = block.get("trtllm_repo_path")
    if not _is_non_empty_str(repo):
        errors.append("'identity.trtllm_repo_path' is required and must be a non-empty string")
        repo = ""

    base_ref = block.get("base_ref", "upstream/main")
    if not _is_non_empty_str(base_ref):
        errors.append("'identity.base_ref' must be a non-empty string")
        base_ref = "upstream/main"

    if not (checkpoint and arch and repo):
        return None
    return IdentitySpec(
        checkpoint_path=str(checkpoint).strip(),
        arch=str(arch).strip(),
        trtllm_repo_path=str(repo).strip(),
        base_ref=str(base_ref).strip(),
    )


def _validate_extra_args(value: Any, where: str, errors: list[str]) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        errors.append(f"'{where}' must be a list of strings")
        return ()
    return tuple(value)


def _validate_concurrency_grid(
    value: Any, where: str, errors: list[str], *, allow_labels: bool = True
) -> tuple[Any, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        errors.append(f"'{where}' must be a list")
        return ()
    out: list[Any] = []
    for idx, item in enumerate(value):
        if _is_int(item) and item > 0:
            out.append(int(item))
        elif allow_labels and _is_non_empty_str(item):
            out.append(item.strip())
        else:
            kind = "a positive int or non-empty label" if allow_labels else "a positive int"
            errors.append(f"'{where}[{idx}]' must be {kind}")
    return tuple(out)


def _validate_harness_config(harness: str, block: Any, errors: list[str]) -> HarnessConfig | None:
    where = "scenario.harness_config"
    if not isinstance(block, Mapping):
        errors.append(f"'{where}' is required and must be a mapping")
        return None

    if harness == "aiperf_agentx":
        reject_unknown_keys(block, AIPERF_AGENTX_CONFIG_KEYS, errors, where=where)
        preset = block.get("preset")
        if preset is not None and not _is_non_empty_str(preset):
            errors.append(f"'{where}.preset' must be a non-empty string")
            preset = None
        config_file = block.get("config_file")
        if config_file is not None and not _is_non_empty_str(config_file):
            errors.append(f"'{where}.config_file' must be a non-empty path string")
            config_file = None
        if preset is None and config_file is None:
            errors.append(
                f"'{where}' for harness='aiperf_agentx' requires 'preset' or 'config_file'"
            )
        duration_s = block.get("duration_s")
        duration_val: float | None = None
        if duration_s is not None:
            if not _is_number(duration_s) or float(duration_s) <= 0:
                errors.append(f"'{where}.duration_s' must be a positive number")
            else:
                duration_val = float(duration_s)
        grid = _validate_concurrency_grid(
            block.get("concurrency_grid"), f"{where}.concurrency_grid", errors, allow_labels=True
        )
        extra_args = _validate_extra_args(block.get("extra_args"), f"{where}.extra_args", errors)
        return AiperfAgentxConfig(
            preset=None if preset is None else str(preset).strip(),
            config_file=None if config_file is None else str(config_file).strip(),
            duration_s=duration_val,
            concurrency_grid=grid,
            extra_args=extra_args,
        )

    if harness == "trtllm_bench":
        reject_unknown_keys(block, TRTLLM_BENCH_CONFIG_KEYS, errors, where=where)
        isl = block.get("isl")
        osl = block.get("osl")
        isl_val: int | None = None
        osl_val: int | None = None
        if isl is not None:
            if not _is_int(isl) or isl <= 0:
                errors.append(f"'{where}.isl' must be a positive integer")
            else:
                isl_val = int(isl)
        if osl is not None:
            if not _is_int(osl) or osl <= 0:
                errors.append(f"'{where}.osl' must be a positive integer")
            else:
                osl_val = int(osl)
        dataset = block.get("dataset")
        if dataset is not None and not _is_non_empty_str(dataset):
            errors.append(f"'{where}.dataset' must be a non-empty string")
            dataset = None
        config_file = block.get("config_file")
        if config_file is not None and not _is_non_empty_str(config_file):
            errors.append(f"'{where}.config_file' must be a non-empty path string")
            config_file = None
        if config_file is None and dataset is None and (isl_val is None or osl_val is None):
            errors.append(
                f"'{where}' for harness='trtllm_bench' requires ('isl' and 'osl'), "
                "'dataset', or 'config_file'"
            )
        num_requests = block.get("num_requests")
        num_req_val: int | None = None
        if num_requests is not None:
            if not _is_int(num_requests) or num_requests <= 0:
                errors.append(f"'{where}.num_requests' must be a positive integer")
            else:
                num_req_val = int(num_requests)
        duration_s = block.get("duration_s")
        duration_val = None
        if duration_s is not None:
            if not _is_number(duration_s) or float(duration_s) <= 0:
                errors.append(f"'{where}.duration_s' must be a positive number")
            else:
                duration_val = float(duration_s)
        streaming = block.get("streaming", True)
        if not isinstance(streaming, bool):
            errors.append(f"'{where}.streaming' must be true or false")
            streaming = True
        grid = _validate_concurrency_grid(
            block.get("concurrency_grid"), f"{where}.concurrency_grid", errors, allow_labels=False
        )
        extra_args = _validate_extra_args(block.get("extra_args"), f"{where}.extra_args", errors)
        return TrtllmBenchConfig(
            isl=isl_val,
            osl=osl_val,
            dataset=None if dataset is None else str(dataset).strip(),
            num_requests=num_req_val,
            concurrency_grid=tuple(int(x) for x in grid),
            config_file=None if config_file is None else str(config_file).strip(),
            duration_s=duration_val,
            streaming=streaming,
            extra_args=extra_args,
        )

    if harness == "ibc_trtllm":
        reject_unknown_keys(block, IBC_TRTLLM_CONFIG_KEYS, errors, where=where)
        preset = block.get("preset")
        if preset is not None and not _is_non_empty_str(preset):
            errors.append(f"'{where}.preset' must be a non-empty string")
            preset = None
        config_file = block.get("config_file")
        if config_file is not None and not _is_non_empty_str(config_file):
            errors.append(f"'{where}.config_file' must be a non-empty path string")
            config_file = None
        if preset is None and config_file is None:
            errors.append(f"'{where}' for harness='ibc_trtllm' requires 'preset' or 'config_file'")
        mode = block.get("mode", "e2e")
        if not isinstance(mode, str) or mode not in IBC_MODES:
            errors.append(f"'{where}.mode' must be one of {IBC_MODES}; got {mode!r}")
            mode = "e2e"
        isl = block.get("isl")
        osl = block.get("osl")
        isl_val = int(isl) if _is_int(isl) and isl > 0 else None
        if isl is not None and isl_val is None:
            errors.append(f"'{where}.isl' must be a positive integer")
        osl_val = int(osl) if _is_int(osl) and osl > 0 else None
        if osl is not None and osl_val is None:
            errors.append(f"'{where}.osl' must be a positive integer")
        duration_s = block.get("duration_s")
        duration_val = None
        if duration_s is not None:
            if not _is_number(duration_s) or float(duration_s) <= 0:
                errors.append(f"'{where}.duration_s' must be a positive number")
            else:
                duration_val = float(duration_s)
        rate_matching = block.get("rate_matching", False)
        if not isinstance(rate_matching, bool):
            errors.append(f"'{where}.rate_matching' must be true or false")
            rate_matching = False
        grid = _validate_concurrency_grid(
            block.get("concurrency_grid"), f"{where}.concurrency_grid", errors, allow_labels=True
        )
        extra_args = _validate_extra_args(block.get("extra_args"), f"{where}.extra_args", errors)
        return IbcTrtllmConfig(
            preset=None if preset is None else str(preset).strip(),
            config_file=None if config_file is None else str(config_file).strip(),
            mode=mode,
            isl=isl_val,
            osl=osl_val,
            concurrency_grid=grid,
            duration_s=duration_val,
            rate_matching=rate_matching,
            extra_args=extra_args,
        )

    if harness == "custom_cmd":
        reject_unknown_keys(block, CUSTOM_CMD_CONFIG_KEYS, errors, where=where)
        command = block.get("command")
        if not _is_non_empty_str(command):
            errors.append(f"'{where}.command' is required for harness='custom_cmd'")
            command = ""
        config_file = block.get("config_file")
        if config_file is not None and not _is_non_empty_str(config_file):
            errors.append(f"'{where}.config_file' must be a non-empty path string")
            config_file = None
        parser = block.get("parser")
        if parser is not None and not _is_non_empty_str(parser):
            errors.append(f"'{where}.parser' must be a non-empty string")
            parser = None
        timeout_s = block.get("timeout_s")
        timeout_val: float | None = None
        if timeout_s is not None:
            if not _is_number(timeout_s) or float(timeout_s) <= 0:
                errors.append(f"'{where}.timeout_s' must be a positive number")
            else:
                timeout_val = float(timeout_s)
        env_raw = block.get("env")
        env_dict: dict[str, str] = {}
        if env_raw is not None:
            if not isinstance(env_raw, Mapping):
                errors.append(f"'{where}.env' must be a mapping")
            else:
                for k, v in env_raw.items():
                    if (
                        not _is_non_empty_str(k)
                        or isinstance(v, bool)
                        or not isinstance(v, (str, int, float))
                    ):
                        errors.append(f"'{where}.env.{k}' must map string key to scalar value")
                    else:
                        env_dict[str(k)] = str(v)
        extra_args = _validate_extra_args(block.get("extra_args"), f"{where}.extra_args", errors)
        return CustomCmdConfig(
            command=str(command).strip(),
            config_file=None if config_file is None else str(config_file).strip(),
            parser=None if parser is None else str(parser).strip(),
            timeout_s=timeout_val,
            env=env_dict,
            extra_args=extra_args,
        )

    return None


def _validate_scenario(
    block: Any,
    errors: list[str],
    *,
    base_dir: Path | None,
    check_external_files: bool,
) -> ScenarioSpec | None:
    if not isinstance(block, Mapping):
        errors.append("'scenario' is required and must be a mapping")
        return None
    reject_unknown_keys(block, SCENARIO_KEYS, errors, where="scenario")

    harness = block.get("harness")
    if not isinstance(harness, str) or harness not in HARNESS_KINDS:
        errors.append(f"'scenario.harness' must be one of {HARNESS_KINDS}; got {harness!r}")
        return None

    harness_config = _validate_harness_config(harness, block.get("harness_config"), errors)

    mp_raw = block.get("metric_policy")
    if mp_raw is None:
        metric_policy = MetricPolicySpec()
    elif not isinstance(mp_raw, Mapping):
        errors.append("'scenario.metric_policy' must be a mapping")
        metric_policy = MetricPolicySpec()
    else:
        reject_unknown_keys(mp_raw, METRIC_POLICY_KEYS, errors, where="scenario.metric_policy")
        x_axis = mp_raw.get("x_axis", "interactivity_tok_s_user")
        y_axis = mp_raw.get("y_axis", "throughput_tok_s_gpu")
        if not _is_non_empty_str(x_axis):
            errors.append("'scenario.metric_policy.x_axis' must be a non-empty string")
            x_axis = "interactivity_tok_s_user"
        if not _is_non_empty_str(y_axis):
            errors.append("'scenario.metric_policy.y_axis' must be a non-empty string")
            y_axis = "throughput_tok_s_gpu"
        count_cached = mp_raw.get("count_cached_tokens", True)
        if not isinstance(count_cached, bool):
            errors.append("'scenario.metric_policy.count_cached_tokens' must be true or false")
            count_cached = True
        extra_metrics = _validate_extra_args(
            mp_raw.get("extra_metrics"), "scenario.metric_policy.extra_metrics", errors
        )
        metric_policy = MetricPolicySpec(
            x_axis=str(x_axis).strip(),
            y_axis=str(y_axis).strip(),
            count_cached_tokens=count_cached,
            extra_metrics=extra_metrics,
        )

    inv_raw = block.get("invariants")
    if inv_raw is None:
        invariants: dict[str, Any] = {}
    elif not isinstance(inv_raw, Mapping):
        errors.append("'scenario.invariants' must be a mapping")
        invariants = {}
    else:
        invariants = copy.deepcopy(dict(inv_raw))

    if harness_config is None:
        return None

    external_bytes: bytes | None = None
    cfg_file = harness_config.config_file
    if cfg_file is not None:
        resolved = Path(cfg_file)
        if not resolved.is_absolute() and base_dir is not None:
            resolved = base_dir / resolved
        if resolved.is_file():
            external_bytes = resolved.read_bytes()
        elif check_external_files:
            errors.append(f"'scenario.harness_config.config_file' path '{resolved}' does not exist")

    sha1, ext_sha256 = compute_scenario_sha1(
        harness,
        harness_config,
        metric_policy,
        invariants,
        external_config_bytes=external_bytes,
    )
    return ScenarioSpec(
        harness=harness,
        harness_config=harness_config,
        metric_policy=metric_policy,
        invariants=invariants,
        scenario_sha1=sha1,
        external_config_sha256=ext_sha256,
    )


def _validate_objective(block: Any, errors: list[str]) -> ObjectiveSpec:
    if block is None:
        return ObjectiveSpec()
    if not isinstance(block, Mapping):
        errors.append("'objective' must be a mapping")
        return ObjectiveSpec()
    reject_unknown_keys(block, OBJECTIVE_KEYS, errors, where="objective")

    mode = block.get("mode", "full_pareto")
    if not isinstance(mode, str) or mode not in OBJECTIVE_MODES:
        errors.append(f"'objective.mode' must be one of {OBJECTIVE_MODES}; got {mode!r}")
        mode = "full_pareto"

    regimes = block.get("target_regimes")
    regimes_out: tuple[Any, ...] = ()
    if regimes is not None:
        if not isinstance(regimes, list):
            errors.append("'objective.target_regimes' must be a list")
        else:
            for idx, item in enumerate(regimes):
                if not (_is_non_empty_str(item) or isinstance(item, Mapping)):
                    errors.append(f"'objective.target_regimes[{idx}]' must be a string or mapping")
            regimes_out = tuple(copy.deepcopy(regimes))

    constraints = block.get("constraints")
    constraints_out: dict[str, Any] = {}
    if constraints is not None:
        if not isinstance(constraints, Mapping):
            errors.append("'objective.constraints' must be a mapping")
        else:
            constraints_out = copy.deepcopy(dict(constraints))

    ref = block.get("reference_frontier")
    if ref is not None and not (_is_non_empty_str(ref) or isinstance(ref, Mapping)):
        errors.append("'objective.reference_frontier' must be a path/string or mapping")
        ref = None

    return ObjectiveSpec(
        mode=mode,
        target_regimes=regimes_out,
        constraints=constraints_out,
        reference_frontier=copy.deepcopy(ref),
    )


def _validate_search_space(block: Any, errors: list[str]) -> SearchSpaceSpec:
    if block is None:
        return SearchSpaceSpec()
    if not isinstance(block, Mapping):
        errors.append("'search_space' must be a mapping")
        return SearchSpaceSpec()
    reject_unknown_keys(block, SEARCH_SPACE_KEYS, errors, where="search_space")

    raw_deployments = block.get("deployments", list(DEPLOYMENT_MODES))
    deployments: list[str] = []
    if not isinstance(raw_deployments, list) or not raw_deployments:
        errors.append("'search_space.deployments' must be a non-empty list")
        deployments = list(DEPLOYMENT_MODES)
    else:
        for item in raw_deployments:
            if not isinstance(item, str) or item not in DEPLOYMENT_MODES:
                errors.append(
                    f"'search_space.deployments' item {item!r} must be in {DEPLOYMENT_MODES}"
                )
            elif item not in deployments:
                deployments.append(item)

    raw_budget = block.get("gpu_budget_per_instance")
    if raw_budget is None:
        gpu_budget = GpuBudgetSpec()
    elif not isinstance(raw_budget, Mapping):
        errors.append("'search_space.gpu_budget_per_instance' must be a mapping")
        gpu_budget = GpuBudgetSpec()
    else:
        reject_unknown_keys(
            raw_budget, GPU_BUDGET_KEYS, errors, where="search_space.gpu_budget_per_instance"
        )
        gmin = raw_budget.get("min", 1)
        gmax = raw_budget.get("max", 8)
        if not _is_int(gmin) or gmin < 1:
            errors.append("'search_space.gpu_budget_per_instance.min' must be an int >= 1")
            gmin = 1
        if not _is_int(gmax) or gmax < 1:
            errors.append("'search_space.gpu_budget_per_instance.max' must be an int >= 1")
            gmax = max(8, gmin)
        if gmin > gmax:
            errors.append("'search_space.gpu_budget_per_instance.min' must be <= 'max'")
        gpu_budget = GpuBudgetSpec(min=int(gmin), max=int(gmax))

    raw_approaches = block.get("approaches", list(APPROACH_KINDS))
    approaches: list[str] = []
    if not isinstance(raw_approaches, list) or not raw_approaches:
        errors.append("'search_space.approaches' must be a non-empty list")
        approaches = list(APPROACH_KINDS)
    else:
        for item in raw_approaches:
            if not isinstance(item, str) or item not in APPROACH_KINDS:
                errors.append(
                    f"'search_space.approaches' item {item!r} must be in {APPROACH_KINDS}"
                )
            elif item not in approaches:
                approaches.append(item)

    raw_bans = block.get("bans", [])
    bans: list[str] = []
    if raw_bans is not None:
        if not isinstance(raw_bans, list) or not all(_is_non_empty_str(b) for b in raw_bans):
            errors.append("'search_space.bans' must be a list of non-empty strings")
        else:
            bans = [b.strip() for b in raw_bans]

    raw_cp = block.get("code_policy")
    if raw_cp is None:
        code_policy = CodePolicySpec()
    elif not isinstance(raw_cp, Mapping):
        errors.append("'search_space.code_policy' must be a mapping")
        code_policy = CodePolicySpec()
    else:
        reject_unknown_keys(raw_cp, CODE_POLICY_KEYS, errors, where="search_space.code_policy")

        def _parse_paths(field_name: str) -> tuple[str, ...]:
            raw_list = raw_cp.get(field_name)
            if raw_list is None:
                return ()
            if not isinstance(raw_list, list):
                errors.append(f"'search_space.code_policy.{field_name}' must be a list of strings")
                return ()
            parsed: list[str] = []
            for item in raw_list:
                cleaned = _validate_repo_prefix(
                    item, f"search_space.code_policy.{field_name}", errors
                )
                if cleaned is not None:
                    parsed.append(cleaned)
            return tuple(parsed)

        allow_co = raw_cp.get("allow_co_authors", False)
        if not isinstance(allow_co, bool):
            errors.append("'search_space.code_policy.allow_co_authors' must be true or false")
            allow_co = False
        code_policy = CodePolicySpec(
            auto_allowed_paths=_parse_paths("auto_allowed_paths"),
            approval_required_paths=_parse_paths("approval_required_paths"),
            denied_paths=_parse_paths("denied_paths"),
            allow_co_authors=allow_co,
        )

    raw_seeds = block.get("seed_configs", [])
    seeds_out: tuple[Any, ...] = ()
    if raw_seeds is not None:
        if not isinstance(raw_seeds, list):
            errors.append("'search_space.seed_configs' must be a list")
        else:
            for idx, item in enumerate(raw_seeds):
                if not (_is_non_empty_str(item) or isinstance(item, Mapping)):
                    errors.append(
                        f"'search_space.seed_configs[{idx}]' must be a path string or mapping"
                    )
            seeds_out = tuple(copy.deepcopy(raw_seeds))

    return SearchSpaceSpec(
        deployments=tuple(deployments),
        gpu_budget_per_instance=gpu_budget,
        approaches=tuple(approaches),
        bans=tuple(bans),
        code_policy=code_policy,
        seed_configs=seeds_out,
    )


def _validate_gates(block: Any, errors: list[str]) -> GatesSpec:
    if block is None:
        return GatesSpec()
    if not isinstance(block, Mapping):
        errors.append("'gates' must be a mapping")
        return GatesSpec()
    reject_unknown_keys(block, GATES_KEYS, errors, where="gates")

    # Noise gate
    raw_noise = block.get("noise")
    if raw_noise is None:
        noise = NoiseGateSpec()
    elif not isinstance(raw_noise, Mapping):
        errors.append("'gates.noise' must be a mapping")
        noise = NoiseGateSpec()
    else:
        reject_unknown_keys(raw_noise, NOISE_GATE_KEYS, errors, where="gates.noise")
        rule = raw_noise.get("rule", "3se")
        if not isinstance(rule, str) or rule not in NOISE_RULES:
            errors.append(f"'gates.noise.rule' must be one of {NOISE_RULES}; got {rule!r}")
            rule = "3se"
        min_rel = raw_noise.get("min_rel_pct", 1.0)
        if not _is_number(min_rel) or float(min_rel) < 0:
            errors.append("'gates.noise.min_rel_pct' must be a number >= 0")
            min_rel = 1.0
        gray = raw_noise.get("gray_zone_pct", 2.5)
        if not _is_number(gray) or float(gray) < 0:
            errors.append("'gates.noise.gray_zone_pct' must be a number >= 0")
            gray = 2.5
        if float(gray) < float(min_rel):
            errors.append("'gates.noise.gray_zone_pct' must be >= 'min_rel_pct'")
        settle = raw_noise.get("idle_settle_s", 30.0)
        if not _is_number(settle) or float(settle) < 0:
            errors.append("'gates.noise.idle_settle_s' must be a number >= 0")
            settle = 30.0
        tradeoff_net = raw_noise.get("tradeoff_net_pct", 1.0)
        if not _is_number(tradeoff_net) or float(tradeoff_net) < 0:
            errors.append("'gates.noise.tradeoff_net_pct' must be a number >= 0")
            tradeoff_net = 1.0
        max_tradeoff_regress = raw_noise.get("max_tradeoff_regress_pct", 2.5)
        if not _is_number(max_tradeoff_regress) or float(max_tradeoff_regress) < 0:
            errors.append("'gates.noise.max_tradeoff_regress_pct' must be a number >= 0")
            max_tradeoff_regress = 2.5
        noise = NoiseGateSpec(
            rule=rule,
            min_rel_pct=float(min_rel),
            gray_zone_pct=float(gray),
            idle_settle_s=float(settle),
            tradeoff_net_pct=float(tradeoff_net),
            max_tradeoff_regress_pct=float(max_tradeoff_regress),
        )

    # Accuracy gate
    raw_acc = block.get("accuracy")
    if raw_acc is None:
        accuracy = AccuracyGateSpec()
    elif not isinstance(raw_acc, Mapping):
        errors.append("'gates.accuracy' must be a mapping")
        accuracy = AccuracyGateSpec()
    else:
        reject_unknown_keys(raw_acc, ACCURACY_GATE_KEYS, errors, where="gates.accuracy")

        raw_l1 = raw_acc.get("l1_fast")
        if raw_l1 is None:
            l1 = L1AccuracySpec()
        elif not isinstance(raw_l1, Mapping):
            errors.append("'gates.accuracy.l1_fast' must be a mapping")
            l1 = L1AccuracySpec()
        else:
            reject_unknown_keys(raw_l1, L1_ACCURACY_KEYS, errors, where="gates.accuracy.l1_fast")
            kl_max = raw_l1.get("logits_kl_max", 0.05)
            if not _is_number(kl_max) or float(kl_max) < 0:
                errors.append("'gates.accuracy.l1_fast.logits_kl_max' must be a number >= 0")
                kl_max = 0.05
            top1 = raw_l1.get("top1_match_min")
            top1_val: float | None = None
            if top1 is not None:
                if not _is_number(top1) or not (0.0 <= float(top1) <= 1.0):
                    errors.append(
                        "'gates.accuracy.l1_fast.top1_match_min' must be between 0.0 and 1.0"
                    )
                else:
                    top1_val = float(top1)
            enabled = raw_l1.get("enabled", True)
            if not isinstance(enabled, bool):
                errors.append("'gates.accuracy.l1_fast.enabled' must be true or false")
                enabled = True
            l1_max_tokens = raw_l1.get("max_tokens", 32)
            if not _is_int(l1_max_tokens) or l1_max_tokens < 1:
                errors.append("'gates.accuracy.l1_fast.max_tokens' must be an int >= 1")
                l1_max_tokens = 32
            raw_l1_pk = raw_l1.get("passkey_lengths")
            l1_pk: list[int] = []
            if raw_l1_pk is not None:
                if not isinstance(raw_l1_pk, list) or not all(
                    _is_int(x) and x > 0 for x in raw_l1_pk
                ):
                    errors.append(
                        "'gates.accuracy.l1_fast.passkey_lengths' must be a list of positive ints"
                    )
                else:
                    l1_pk = [int(x) for x in raw_l1_pk]
            l1_cold_hot = raw_l1.get("passkey_cold_hot", True)
            if not isinstance(l1_cold_hot, bool):
                errors.append("'gates.accuracy.l1_fast.passkey_cold_hot' must be true or false")
                l1_cold_hot = True
            l1 = L1AccuracySpec(
                logits_kl_max=float(kl_max),
                top1_match_min=top1_val,
                enabled=enabled,
                max_tokens=int(l1_max_tokens),
                passkey_lengths=tuple(l1_pk),
                passkey_cold_hot=l1_cold_hot,
            )

        raw_l2 = raw_acc.get("l2_milestone")
        if raw_l2 is None:
            l2 = L2AccuracySpec()
        elif not isinstance(raw_l2, Mapping):
            errors.append("'gates.accuracy.l2_milestone' must be a mapping")
            l2 = L2AccuracySpec()
        else:
            reject_unknown_keys(
                raw_l2, L2_ACCURACY_KEYS, errors, where="gates.accuracy.l2_milestone"
            )
            benchmark = raw_l2.get("benchmark")
            if benchmark is not None and not _is_non_empty_str(benchmark):
                errors.append("'gates.accuracy.l2_milestone.benchmark' must be a non-empty string")
                benchmark = None
            reference = raw_l2.get("reference")
            ref_val: float | None = None
            if reference is not None:
                if not _is_number(reference):
                    errors.append("'gates.accuracy.l2_milestone.reference' must be numeric")
                else:
                    ref_val = float(reference)
            ref_yaml = raw_l2.get("reference_yaml")
            if ref_yaml is not None and not _is_non_empty_str(ref_yaml):
                errors.append(
                    "'gates.accuracy.l2_milestone.reference_yaml' must be a non-empty string"
                )
                ref_yaml = None
            model_key = raw_l2.get("model_key")
            if model_key is not None and not _is_non_empty_str(model_key):
                errors.append("'gates.accuracy.l2_milestone.model_key' must be a non-empty string")
                model_key = None
            max_drop = raw_l2.get("max_drop_pct")
            drop_val: float | None = None
            if max_drop is not None:
                if not _is_number(max_drop) or float(max_drop) < 0:
                    errors.append(
                        "'gates.accuracy.l2_milestone.max_drop_pct' must be a number >= 0"
                    )
                else:
                    drop_val = float(max_drop)
            k_se = raw_l2.get("k_se")
            k_se_val: float | None = None
            if k_se is not None:
                if not _is_number(k_se) or float(k_se) <= 0:
                    errors.append("'gates.accuracy.l2_milestone.k_se' must be a positive number")
                else:
                    k_se_val = float(k_se)
            extra = _validate_extra_args(
                raw_l2.get("extra"), "gates.accuracy.l2_milestone.extra", errors
            )
            dataset_path = raw_l2.get("dataset_path")
            if dataset_path is not None and not _is_non_empty_str(dataset_path):
                errors.append(
                    "'gates.accuracy.l2_milestone.dataset_path' must be a non-empty string"
                )
                dataset_path = None
            raw_nat_al = raw_l2.get("natural_al_min")
            nat_al_min: float | None = None
            if raw_nat_al is not None:
                if not _is_number(raw_nat_al) or float(raw_nat_al) <= 0:
                    errors.append(
                        "'gates.accuracy.l2_milestone.natural_al_min' must be a positive number"
                    )
                else:
                    nat_al_min = float(raw_nat_al)
            raw_nat_al_disagg = raw_l2.get("natural_al_min_disagg")
            nat_al_min_disagg: float | Literal["skip", "waive"] | None = None
            if raw_nat_al_disagg is not None:
                if isinstance(raw_nat_al_disagg, str):
                    low_disagg_al = raw_nat_al_disagg.strip().lower()
                    if low_disagg_al in ("skip", "waive"):
                        nat_al_min_disagg = low_disagg_al  # type: ignore[assignment]
                    else:
                        errors.append(
                            "'gates.accuracy.l2_milestone.natural_al_min_disagg' "
                            "must be a number >= 0, 'skip', or 'waive'"
                        )
                elif _is_number(raw_nat_al_disagg) and float(raw_nat_al_disagg) >= 0:
                    nat_al_min_disagg = float(raw_nat_al_disagg)
                else:
                    errors.append(
                        "'gates.accuracy.l2_milestone.natural_al_min_disagg' "
                        "must be a number >= 0, 'skip', or 'waive'"
                    )
            raw_l2_pk = raw_l2.get("passkey_lengths")
            l2_pk: list[int] = []
            if raw_l2_pk is not None:
                if not isinstance(raw_l2_pk, list) or not all(
                    _is_int(x) and x > 0 for x in raw_l2_pk
                ):
                    errors.append(
                        "'gates.accuracy.l2_milestone.passkey_lengths' must be a list of positive ints"
                    )
                else:
                    l2_pk = [int(x) for x in raw_l2_pk]
            l2 = L2AccuracySpec(
                benchmark=None if benchmark is None else str(benchmark).strip(),
                reference=ref_val,
                reference_yaml=None if ref_yaml is None else str(ref_yaml).strip(),
                model_key=None if model_key is None else str(model_key).strip(),
                max_drop_pct=drop_val,
                k_se=k_se_val,
                extra=extra,
                dataset_path=None if dataset_path is None else str(dataset_path).strip(),
                natural_al_min=nat_al_min,
                natural_al_min_disagg=nat_al_min_disagg,
                passkey_lengths=tuple(l2_pk),
            )
        accuracy = AccuracyGateSpec(l1_fast=l1, l2_milestone=l2)

    # Hygiene gate
    raw_hygiene = block.get("hygiene")
    if raw_hygiene is None:
        hygiene = HygieneGateSpec()
    elif not isinstance(raw_hygiene, Mapping):
        errors.append("'gates.hygiene' must be a mapping")
        hygiene = HygieneGateSpec()
    else:
        reject_unknown_keys(raw_hygiene, HYGIENE_GATE_KEYS, errors, where="gates.hygiene")
        static_debt = raw_hygiene.get("static_debt", True)
        no_unreg = raw_hygiene.get("no_unregistered_env", True)
        require_dco = raw_hygiene.get("require_dco", True)
        forbid_co = raw_hygiene.get("forbid_co_authors", True)
        for name, val in (
            ("static_debt", static_debt),
            ("no_unregistered_env", no_unreg),
            ("require_dco", require_dco),
            ("forbid_co_authors", forbid_co),
        ):
            if not isinstance(val, bool):
                errors.append(f"'gates.hygiene.{name}' must be true or false")
        ratio = raw_hygiene.get("max_test_per_op", 3.0)
        if not _is_number(ratio) or float(ratio) <= 0:
            errors.append("'gates.hygiene.max_test_per_op' must be a positive number")
            ratio = 3.0
        hygiene = HygieneGateSpec(
            static_debt=bool(static_debt),
            no_unregistered_env=bool(no_unreg),
            max_test_per_op=float(ratio),
            require_dco=bool(require_dco),
            forbid_co_authors=bool(forbid_co),
        )

    return GatesSpec(noise=noise, accuracy=accuracy, hygiene=hygiene)


def _validate_budget(block: Any, errors: list[str]) -> BudgetSpec:
    if block is None:
        return BudgetSpec()
    if not isinstance(block, Mapping):
        errors.append("'budget' must be a mapping")
        return BudgetSpec()
    reject_unknown_keys(block, BUDGET_KEYS, errors, where="budget")

    def _opt_pos(key: str) -> float | None:
        val = block.get(key)
        if val is None:
            return None
        if not _is_number(val) or float(val) <= 0:
            errors.append(f"'budget.{key}' must be null or a positive number")
            return None
        return float(val)

    action = block.get("low_roi_action", "notify")
    if not isinstance(action, str) or action not in LOW_ROI_ACTIONS:
        errors.append(f"'budget.low_roi_action' must be one of {LOW_ROI_ACTIONS}; got {action!r}")
        action = "notify"

    return BudgetSpec(
        max_gpu_hours=_opt_pos("max_gpu_hours"),
        max_wall_hours=_opt_pos("max_wall_hours"),
        min_marginal_roi_pct=_opt_pos("min_marginal_roi_pct"),
        low_roi_action=action,
    )


def validate_task_dict(
    data: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
    check_external_files: bool = True,
) -> tuple[TaskSpec | None, list[str]]:
    """Validate a raw (or site-merged) ``task.yaml`` mapping; returns ``(TaskSpec | None, errors)``."""
    if not isinstance(data, Mapping):
        return None, ["task.yaml root must be a YAML mapping"]

    errors: list[str] = []
    reject_unknown_keys(data, TASK_TOP_LEVEL_KEYS, errors)

    identity = _validate_identity(data.get("identity"), errors)
    scenario = _validate_scenario(
        data.get("scenario"),
        errors,
        base_dir=base_dir,
        check_external_files=check_external_files,
    )
    objective = _validate_objective(data.get("objective"), errors)
    search_space = _validate_search_space(data.get("search_space"), errors)
    gates = _validate_gates(data.get("gates"), errors)
    budget = _validate_budget(data.get("budget"), errors)
    device = validate_device_block(data.get("device"), errors)
    environment = validate_environment_block(data.get("environment"), errors)
    agents = validate_agents_block(data.get("agents"), errors)

    raw_autonomy = data.get("autonomy", "unattended")
    if raw_autonomy is None:
        autonomy: AutonomyMode = "unattended"
    elif not isinstance(raw_autonomy, str) or raw_autonomy.strip() not in AUTONOMY_MODES:
        errors.append(f"'autonomy' must be one of {AUTONOMY_MODES}; got {raw_autonomy!r}")
        autonomy = "unattended"
    else:
        autonomy = raw_autonomy.strip()  # type: ignore[assignment]

    notes = data.get("notes", "")
    if notes is None:
        notes = ""
    elif not isinstance(notes, str):
        errors.append("'notes' must be a string")
        notes = ""

    if identity is not None and device is not None and identity.arch != device.arch:
        errors.append(
            f"'identity.arch' ({identity.arch!r}) conflicts with 'device.arch' ({device.arch!r})"
        )

    if errors or identity is None or scenario is None:
        return None, errors
    return (
        TaskSpec(
            identity=identity,
            scenario=scenario,
            objective=objective,
            search_space=search_space,
            gates=gates,
            budget=budget,
            device=device,
            environment=environment,
            agents=agents,
            autonomy=autonomy,
            notes=notes,
            raw=copy.deepcopy(dict(data)),
        ),
        [],
    )


def load_and_validate_task_yaml(
    path: str | Path,
    *,
    site_path: str | Path | None = None,
    site: SiteSpec | None = None,
    check_external_files: bool = True,
) -> TaskSpec:
    """Load, optionally merge a ``site.yaml``, and strictly validate ``task.yaml``."""
    file_path = Path(path)
    try:
        raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise TaskSchemaError(f"failed to read task YAML '{file_path}': {exc}") from exc
    if not isinstance(raw, Mapping):
        raise TaskSchemaError(f"invalid task YAML '{file_path}': root must be a YAML mapping")

    merged: Mapping[str, Any] = raw
    if site is not None or site_path is not None:
        resolved_site = site if site is not None else load_and_validate_site_yaml(site_path)
        merged = merge_site_into_task(resolved_site, raw)

    spec, errors = validate_task_dict(
        merged,
        base_dir=file_path.resolve().parent,
        check_external_files=check_external_files,
    )
    if errors or spec is None:
        bullet_list = "\n  - ".join(errors)
        raise TaskSchemaError(f"invalid task YAML '{file_path}':\n  - {bullet_list}")
    return spec


def build_run_manifest(
    task: TaskSpec,
    *,
    adapter_sha1: str = "",
    compatible_adapter_sha1s: Sequence[str] = (),
    base_commit: str = "",
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the immutable ``run_manifest.json`` payload frozen at campaign launch."""
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "identity": task.identity.to_dict(),
        "base_commit": base_commit,
        "scenario": task.scenario.to_dict(),
        "scenario_sha1": task.scenario.scenario_sha1,
        "adapter_sha1": adapter_sha1,
        "objective": task.objective.to_dict(),
        "search_space": task.search_space.to_dict(),
        "gates": task.gates.to_dict(),
        "budget": task.budget.to_dict(),
        "autonomy": task.autonomy,
    }
    compat = [
        str(s).strip()
        for s in compatible_adapter_sha1s
        if str(s).strip() and str(s).strip() != adapter_sha1
    ]
    if compat:
        manifest["compatible_adapter_sha1s"] = list(dict.fromkeys(compat))
    if task.device is not None:
        manifest["device"] = task.device.to_dict()
    if extra:
        manifest["extra"] = copy.deepcopy(dict(extra))
    return manifest


def verify_run_manifest(
    existing: Mapping[str, Any],
    current: Mapping[str, Any],
    *,
    compatible_adapter_sha1s: Sequence[str] = (),
) -> list[str]:
    """Check that immutable run manifest fields have not drifted across restarts."""
    mismatches: list[str] = []
    extra_compat = {
        str(s).strip() for s in compatible_adapter_sha1s if isinstance(s, str) and s.strip()
    }
    for key in ("identity", "scenario_sha1", "adapter_sha1"):
        old_val = existing.get(key)
        new_val = current.get(key)
        if old_val != new_val:
            if key == "adapter_sha1":
                old_str = str(old_val or "").strip()
                new_str = str(new_val or "").strip()
                cur_compat = {
                    str(s).strip()
                    for s in (current.get("compatible_adapter_sha1s") or ())
                    if isinstance(s, str) and s.strip()
                } | extra_compat
                old_compat = {
                    str(s).strip()
                    for s in (existing.get("compatible_adapter_sha1s") or ())
                    if isinstance(s, str) and s.strip()
                } | extra_compat
                if (old_str and old_str in cur_compat) or (new_str and new_str in old_compat):
                    continue
            mismatches.append(f"manifest '{key}' drifted: saved={old_val!r} vs current={new_val!r}")
    return mismatches


__all__ = [
    "ACCURACY_GATE_KEYS",
    "AIPERF_AGENTX_CONFIG_KEYS",
    "APPROACH_KINDS",
    "AUTONOMY_MODES",
    "AccuracyGateSpec",
    "AiperfAgentxConfig",
    "AutonomyMode",
    "BUDGET_KEYS",
    "BudgetSpec",
    "CODE_POLICY_KEYS",
    "CUSTOM_CMD_CONFIG_KEYS",
    "CodePolicySpec",
    "CustomCmdConfig",
    "DEPLOYMENT_MODES",
    "GATES_KEYS",
    "GPU_BUDGET_KEYS",
    "GatesSpec",
    "GpuBudgetSpec",
    "HARNESS_KINDS",
    "HYGIENE_GATE_KEYS",
    "HarnessConfig",
    "HygieneGateSpec",
    "IBC_MODES",
    "IBC_TRTLLM_CONFIG_KEYS",
    "IDENTITY_KEYS",
    "IbcTrtllmConfig",
    "IdentitySpec",
    "L1_ACCURACY_KEYS",
    "L2_ACCURACY_KEYS",
    "LOW_ROI_ACTIONS",
    "L1AccuracySpec",
    "L2AccuracySpec",
    "METRIC_POLICY_KEYS",
    "MetricPolicySpec",
    "NOISE_GATE_KEYS",
    "NOISE_RULES",
    "NoiseGateSpec",
    "OBJECTIVE_KEYS",
    "OBJECTIVE_MODES",
    "ObjectiveSpec",
    "SCENARIO_KEYS",
    "SCHEMA_VERSION",
    "SEARCH_SPACE_KEYS",
    "ScenarioSpec",
    "SearchSpaceSpec",
    "TASK_TOP_LEVEL_KEYS",
    "TRTLLM_BENCH_CONFIG_KEYS",
    "TaskSchemaError",
    "TaskSpec",
    "TrtllmBenchConfig",
    "build_run_manifest",
    "compute_scenario_sha1",
    "load_and_validate_task_yaml",
    "validate_task_dict",
    "verify_run_manifest",
]
