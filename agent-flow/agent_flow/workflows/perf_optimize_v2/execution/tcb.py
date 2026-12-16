# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic Trusted Computing Base (TCB) for zero-trust run verification and fault attribution.

Provides three pure, deterministic primitives shared by Python control-plane gates and the
``executor`` ops plane:

1. :class:`RunSpec` + :func:`build_run_spec` + :func:`compute_exec_recipe_sha1`: immutable run
   contract binding commit SHA, canonical serving config SHA-256, frozen ``scenario_sha1``,
   128-bit anti-replay ``nonce``, execution recipe digest, GPU count, deployment mode, and
   locked runtime environment variables.
2. :func:`verify_run_provenance`: independent zero-trust verification of observed runtime
   provenance against :class:`RunSpec`, plus baseline recipe drift detection.
3. :func:`classify_failure_attribution`: deterministic blame classifier separating
   ``INFRA_FAULT`` (no candidate retry burned) from ``CANDIDATE_FAULT`` and
   ``AMBIGUOUS_NEED_AB`` (paired A/B sanity falsification required).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

ExecutionStage = Literal["launch", "startup", "health", "warmup", "bench", "accuracy"]
FailureBlame = Literal["INFRA_FAULT", "CANDIDATE_FAULT", "AMBIGUOUS_NEED_AB"]

VALID_EXECUTION_STAGES: tuple[str, ...] = (
    "launch",
    "startup",
    "health",
    "warmup",
    "bench",
    "accuracy",
)
VALID_DEPLOYMENTS: tuple[str, ...] = ("agg", "disagg")
MIN_COMMIT_SHA_LEN: int = 12
NONCE_NUM_BYTES: int = 16
DEFAULT_PERF_DROP_AB_THRESHOLD_PCT: float = -15.0

#: Model/workload keys stripped when hashing an execution-only recipe mapping.
EXCLUDED_RECIPE_MODEL_KEYS: frozenset[str] = frozenset(
    {
        "serving_config",
        "model_config",
        "disagg_spec",
        "candidate_overlay",
        "overlay",
        "checkpoint_path",
    }
)

#: Exit codes indicating scheduler, timeout, missing-binary, or signal-based infra faults.
INFRA_EXIT_CODES: frozenset[int] = frozenset({70, 75, 124, 127, 137, 143})

_INFRA_STDERR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Errno 521", re.compile(r"Errno\s+521")),
    ("btl_tcp_endpoint", re.compile(r"btl_tcp_endpoint")),
    ("NIXL_ERR_", re.compile(r"NIXL_ERR_")),
    ("Reserved for maintenance", re.compile(r"Reserved for maintenance", re.IGNORECASE)),
    ("Input/output error", re.compile(r"Input/output error", re.IGNORECASE)),
    ("OfflineModeIsEnabled", re.compile(r"OfflineModeIsEnabled")),
    ("Broken pipe", re.compile(r"Broken pipe", re.IGNORECASE)),
    ("Xid", re.compile(r"\bXid\b")),
    ("NCCL", re.compile(r"\bNCCL\b")),
    ("not found", re.compile(r"not found", re.IGNORECASE)),
    ("cuDevicePrimaryCtxRetain", re.compile(r"cuDevicePrimaryCtxRetain")),
    ("Daemon exit status", re.compile(r"Daemon exit status", re.IGNORECASE)),
)

_CANDIDATE_RUNTIME_ERROR_PATTERN = re.compile(
    r"\b("
    r"AssertionError|AttributeError|ImportError|IndexError|KeyError|NameError|"
    r"RuntimeError|SyntaxError|TypeError|ValueError|ZeroDivisionError|"
    r"CUDA error|illegal memory access|misaligned address|segmentation fault"
    r")\b",
    re.IGNORECASE,
)

_TRACEBACK_FILE_PATTERN = re.compile(r'File\s+"([^"]+)",\s+line\s+\d+')
_HEX_SHA_PATTERN = re.compile(r"^[0-9a-f]+$")


def _normalize_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(k): _normalize_json_value(v)
            for k, v in sorted(value.items(), key=lambda i: str(i[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_normalize_json_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_normalize_json_value(item) for item in value)
    return value


def _canonical_json_bytes(payload: Any) -> bytes:
    normalized = _normalize_json_value(payload)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def _normalize_locked_env(
    locked_env: Mapping[str, Any] | Sequence[tuple[str, Any]] | None,
) -> tuple[tuple[str, str], ...]:
    if not locked_env:
        return ()
    if isinstance(locked_env, Mapping):
        items = locked_env.items()
    else:
        items = locked_env
    normalized: dict[str, str] = {}
    for pair in items:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"locked_env entries must be (key, value) pairs; got {pair!r}")
        key = str(pair[0]).strip()
        if not key:
            raise ValueError("locked_env key must be a non-empty string")
        normalized[key] = str(pair[1])
    return tuple(sorted(normalized.items()))


def compute_config_sha256(config_payload: Mapping[str, Any] | str) -> str:
    """Compute a canonical SHA-256 hex digest for a serving/model configuration."""
    if isinstance(config_payload, str):
        raw = config_payload.encode("utf-8")
    elif isinstance(config_payload, Mapping):
        raw = _canonical_json_bytes(config_payload)
    else:
        raise TypeError(
            f"config_payload must be a Mapping or str; got {type(config_payload).__name__}"
        )
    return hashlib.sha256(raw).hexdigest()


def compute_exec_recipe_sha1(recipe_payload: Mapping[str, Any] | str) -> str:
    """Compute a stable SHA-1 hex digest over execution-recipe parameters (excluding model config)."""
    if isinstance(recipe_payload, str):
        raw = recipe_payload.encode("utf-8")
    elif isinstance(recipe_payload, Mapping):
        filtered = {
            str(k): v for k, v in recipe_payload.items() if str(k) not in EXCLUDED_RECIPE_MODEL_KEYS
        }
        raw = _canonical_json_bytes(filtered)
    else:
        raise TypeError(
            f"recipe_payload must be a Mapping or str; got {type(recipe_payload).__name__}"
        )
    return hashlib.sha1(raw).hexdigest()


@dataclass(frozen=True)
class RunSpec:
    """Immutable, hashable TCB contract describing one authorized execution run."""

    run_id: str
    task_id: str
    expected_commit_sha: str
    expected_config_sha256: str
    scenario_sha1: str
    nonce: str
    exec_recipe_id: str
    exec_recipe_sha1: str
    expected_gpus: int
    deployment: str = "agg"
    locked_env: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        run_id = str(self.run_id).strip()
        task_id = str(self.task_id).strip()
        commit_sha = str(self.expected_commit_sha).strip().lower()
        config_sha = str(self.expected_config_sha256).strip().lower()
        scenario_sha = str(self.scenario_sha1).strip().lower()
        nonce = str(self.nonce).strip()
        recipe_id = str(self.exec_recipe_id).strip()
        recipe_sha = str(self.exec_recipe_sha1).strip().lower()
        deployment = str(self.deployment).strip().lower() or "agg"

        if not run_id:
            raise ValueError("RunSpec.run_id must be a non-empty string")
        if not task_id:
            raise ValueError("RunSpec.task_id must be a non-empty string")
        if isinstance(self.expected_gpus, bool) or not isinstance(self.expected_gpus, int):
            raise ValueError("RunSpec.expected_gpus must be an integer")
        if self.expected_gpus < 0:
            raise ValueError("RunSpec.expected_gpus must be >= 0")
        if deployment not in VALID_DEPLOYMENTS:
            raise ValueError(
                f"RunSpec.deployment must be one of {VALID_DEPLOYMENTS}; got {deployment!r}"
            )

        locked = _normalize_locked_env(self.locked_env)

        object.__setattr__(self, "run_id", run_id)
        object.__setattr__(self, "task_id", task_id)
        object.__setattr__(self, "expected_commit_sha", commit_sha)
        object.__setattr__(self, "expected_config_sha256", config_sha)
        object.__setattr__(self, "scenario_sha1", scenario_sha)
        object.__setattr__(self, "nonce", nonce)
        object.__setattr__(self, "exec_recipe_id", recipe_id)
        object.__setattr__(self, "exec_recipe_sha1", recipe_sha)
        object.__setattr__(self, "deployment", deployment)
        object.__setattr__(self, "locked_env", locked)

    def locked_env_dict(self) -> dict[str, str]:
        """Return ``locked_env`` as a plain dictionary."""
        return dict(self.locked_env)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this run contract to a JSON/YAML-safe dictionary."""
        return {
            "run_id": self.run_id,
            "task_id": self.task_id,
            "expected_commit_sha": self.expected_commit_sha,
            "expected_config_sha256": self.expected_config_sha256,
            "scenario_sha1": self.scenario_sha1,
            "nonce": self.nonce,
            "exec_recipe_id": self.exec_recipe_id,
            "exec_recipe_sha1": self.exec_recipe_sha1,
            "expected_gpus": self.expected_gpus,
            "deployment": self.deployment,
            "locked_env": dict(self.locked_env),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunSpec:
        """Deserialize a :class:`RunSpec` from a plain mapping."""
        if not isinstance(data, Mapping):
            raise ValueError("RunSpec payload must be a mapping")
        return cls(
            run_id=str(data["run_id"]),
            task_id=str(data["task_id"]),
            expected_commit_sha=str(data["expected_commit_sha"]),
            expected_config_sha256=str(data["expected_config_sha256"]),
            scenario_sha1=str(data["scenario_sha1"]),
            nonce=str(data["nonce"]),
            exec_recipe_id=str(data["exec_recipe_id"]),
            exec_recipe_sha1=str(data["exec_recipe_sha1"]),
            expected_gpus=int(data["expected_gpus"]),
            deployment=str(data.get("deployment", "agg")),
            locked_env=_normalize_locked_env(data.get("locked_env")),
        )


def build_run_spec(
    *,
    run_id: str,
    task_id: str,
    expected_commit_sha: str,
    scenario_sha1: str,
    exec_recipe_id: str,
    expected_gpus: int,
    config_payload: Mapping[str, Any] | str | None = None,
    expected_config_sha256: str = "",
    exec_recipe_payload: Mapping[str, Any] | str | None = None,
    exec_recipe_sha1: str = "",
    deployment: str = "agg",
    locked_env: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
    nonce: str = "",
) -> RunSpec:
    """Construct an immutable :class:`RunSpec` with canonical digests and 128-bit nonce."""
    cfg_sha = expected_config_sha256.strip().lower()
    if not cfg_sha:
        cfg_sha = compute_config_sha256({} if config_payload is None else config_payload)

    recipe_sha = exec_recipe_sha1.strip().lower()
    if not recipe_sha:
        if exec_recipe_payload is not None:
            recipe_sha = compute_exec_recipe_sha1(exec_recipe_payload)
        else:
            recipe_sha = compute_exec_recipe_sha1({"recipe_id": exec_recipe_id})

    resolved_nonce = nonce.strip() if nonce else secrets.token_hex(NONCE_NUM_BYTES)
    return RunSpec(
        run_id=run_id,
        task_id=task_id,
        expected_commit_sha=expected_commit_sha,
        expected_config_sha256=cfg_sha,
        scenario_sha1=scenario_sha1,
        nonce=resolved_nonce,
        exec_recipe_id=exec_recipe_id,
        exec_recipe_sha1=recipe_sha,
        expected_gpus=expected_gpus,
        deployment=deployment,
        locked_env=_normalize_locked_env(locked_env),
    )


@dataclass(frozen=True)
class TcbVerificationResult:
    """Zero-trust runtime provenance verification verdict returned by the TCB."""

    ok: bool
    violations: tuple[str, ...] = ()
    recipe_drifted: bool = False
    provenance_ok: bool = True
    recommended_action: str = ""

    def __bool__(self) -> bool:
        return self.ok

    def to_dict(self) -> dict[str, Any]:
        """Serialize this verification verdict to a plain dictionary."""
        return {
            "ok": self.ok,
            "violations": list(self.violations),
            "recipe_drifted": self.recipe_drifted,
            "provenance_ok": self.provenance_ok,
            "recommended_action": self.recommended_action,
        }


def _commit_sha_matches(expected: str, actual: str) -> tuple[bool, str]:
    exp = expected.strip().lower()
    act = actual.strip().lower()
    if len(exp) < MIN_COMMIT_SHA_LEN or not _HEX_SHA_PATTERN.match(exp):
        return (
            False,
            f"expected_commit_sha {expected!r} must be a hex SHA of length >= {MIN_COMMIT_SHA_LEN}",
        )
    if not act:
        return False, "missing commit_sha in provenance"
    if len(act) < MIN_COMMIT_SHA_LEN or not _HEX_SHA_PATTERN.match(act):
        return (
            False,
            f"commit_sha {actual!r} must be a hex SHA of length >= {MIN_COMMIT_SHA_LEN}",
        )
    if act == exp or act.startswith(exp) or exp.startswith(act):
        return True, ""
    return False, f"commit_sha mismatch: expected {exp!r}, got {act!r}"


def verify_run_provenance(
    run_spec: RunSpec,
    provenance: Mapping[str, Any],
    *,
    baseline_recipe_sha1: str = "",
) -> TcbVerificationResult:
    """Independently verify observed runtime provenance against ``run_spec``.

    Checks six hard conditions:
    1. ``commit_sha`` matches ``run_spec.expected_commit_sha`` (prefix or full, len >= 12).
    2. ``config_sha256`` (when present in ``provenance``) matches ``expected_config_sha256``.
    3. ``nonce`` (when required by ``run_spec`` and present in ``provenance``) matches strictly.
    4. Every variable in ``run_spec.locked_env`` matches runtime ``provenance["env"]``.
    5. ``actual_gpus`` (when provided) matches ``run_spec.expected_gpus``.
    6. ``recipe_drifted`` detection against ``baseline_recipe_sha1`` (flags paired A/B check).
    """
    if not isinstance(provenance, Mapping):
        return TcbVerificationResult(
            ok=False,
            violations=("provenance must be a mapping",),
            recipe_drifted=False,
            provenance_ok=False,
            recommended_action="reject_invalid_provenance",
        )

    provenance_violations: list[str] = []

    # 1. commit_sha check.
    commit_ok, commit_err = _commit_sha_matches(
        run_spec.expected_commit_sha,
        str(provenance.get("commit_sha") or ""),
    )
    if not commit_ok:
        provenance_violations.append(commit_err)

    # 2. config_sha256 check (when carried by provenance).
    if "config_sha256" in provenance and provenance["config_sha256"] is not None:
        actual_cfg_sha = str(provenance["config_sha256"]).strip().lower()
        if not hmac.compare_digest(actual_cfg_sha, run_spec.expected_config_sha256):
            provenance_violations.append(
                f"config_sha256 mismatch: expected {run_spec.expected_config_sha256!r}, "
                f"got {actual_cfg_sha!r}"
            )

    # 3. Anti-replay nonce check (when required by run_spec and carried by provenance).
    if run_spec.nonce and "nonce" in provenance and provenance["nonce"] is not None:
        actual_nonce = str(provenance["nonce"]).strip()
        if not hmac.compare_digest(actual_nonce, run_spec.nonce):
            provenance_violations.append("nonce mismatch: possible stale or replayed run artifact")

    # 4. Locked runtime environment check.
    if run_spec.locked_env:
        actual_env = provenance.get("env")
        if not isinstance(actual_env, Mapping):
            provenance_violations.append(
                "missing runtime 'env' mapping in provenance while run_spec declares locked_env"
            )
        else:
            for key, expected_val in run_spec.locked_env:
                if key not in actual_env or actual_env[key] is None:
                    provenance_violations.append(
                        f"locked_env '{key}' missing from runtime env (expected {expected_val!r})"
                    )
                else:
                    actual_val = str(actual_env[key])
                    if actual_val != expected_val:
                        provenance_violations.append(
                            f"locked_env '{key}' tampered: expected {expected_val!r}, "
                            f"got {actual_val!r}"
                        )

    # 5. GPU count check (when provided).
    if "actual_gpus" in provenance and provenance["actual_gpus"] is not None:
        raw_gpus = provenance["actual_gpus"]
        if isinstance(raw_gpus, bool) or not isinstance(raw_gpus, int):
            provenance_violations.append(
                f"actual_gpus must be an integer matching {run_spec.expected_gpus}; got {raw_gpus!r}"
            )
        elif raw_gpus != run_spec.expected_gpus:
            provenance_violations.append(
                f"actual_gpus mismatch: expected {run_spec.expected_gpus}, got {raw_gpus}"
            )

    # Optional consistency check if provenance also reports exec_recipe_sha1 directly.
    if "exec_recipe_sha1" in provenance and provenance["exec_recipe_sha1"] is not None:
        actual_recipe_sha = str(provenance["exec_recipe_sha1"]).strip().lower()
        if actual_recipe_sha and not hmac.compare_digest(
            actual_recipe_sha, run_spec.exec_recipe_sha1
        ):
            provenance_violations.append(
                f"exec_recipe_sha1 mismatch: expected {run_spec.exec_recipe_sha1!r}, "
                f"got {actual_recipe_sha!r}"
            )

    provenance_ok = len(provenance_violations) == 0
    violations = list(provenance_violations)

    # 6. Baseline recipe drift detection.
    baseline_sha = baseline_recipe_sha1.strip().lower()
    recipe_drifted = bool(baseline_sha and baseline_sha != run_spec.exec_recipe_sha1)
    if recipe_drifted:
        violations.append(
            f"exec_recipe_sha1 drifted from baseline (run={run_spec.exec_recipe_sha1[:12]}, "
            f"baseline={baseline_sha[:12]}): paired A/B sanity check required before "
            "attributing metric deltas to candidate code"
        )

    ok = len(violations) == 0
    if not provenance_ok:
        recommended_action = "reject_provenance_violation"
    elif recipe_drifted:
        recommended_action = "NEED_AB_SANITY"
    else:
        recommended_action = "accept"

    return TcbVerificationResult(
        ok=ok,
        violations=tuple(violations),
        recipe_drifted=recipe_drifted,
        provenance_ok=provenance_ok,
        recommended_action=recommended_action,
    )


@dataclass(frozen=True)
class FailureAttribution:
    """Deterministic failure blame verdict separating infra faults from candidate faults."""

    blame: FailureBlame
    reason: str
    deduct_candidate_attempt: bool
    recommended_action: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this failure attribution verdict to a plain dictionary."""
        return {
            "blame": self.blame,
            "reason": self.reason,
            "deduct_candidate_attempt": self.deduct_candidate_attempt,
            "recommended_action": self.recommended_action,
        }


def _normalize_relpath(path: str) -> str:
    cleaned = str(path).strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.strip("/")


def _traceback_hits_candidate_files(
    stderr_tail: str,
    candidate_diff_files: Sequence[str],
) -> list[str]:
    if not stderr_tail or not candidate_diff_files:
        return []
    diff_norms: list[tuple[str, str]] = []
    for raw in candidate_diff_files:
        norm = _normalize_relpath(raw)
        if norm:
            diff_norms.append((str(raw).strip(), norm))
    if not diff_norms:
        return []

    tb_paths = [
        m.group(1).strip().replace("\\", "/") for m in _TRACEBACK_FILE_PATTERN.finditer(stderr_tail)
    ]
    if not tb_paths:
        return []

    matched: list[str] = []
    seen: set[str] = set()
    for orig, norm in diff_norms:
        for tb_path in tb_paths:
            tb_rel = tb_path
            while tb_rel.startswith("./"):
                tb_rel = tb_rel[2:]
            if tb_rel == norm or tb_path == orig or tb_path.endswith("/" + norm):
                if orig not in seen:
                    seen.add(orig)
                    matched.append(orig)
                break
    return matched


def _match_infra_stderr_signatures(stderr_tail: str) -> list[str]:
    if not stderr_tail:
        return []
    hits: list[str] = []
    for label, pattern in _INFRA_STDERR_PATTERNS:
        if pattern.search(stderr_tail):
            hits.append(label)
    return hits


def classify_failure_attribution(
    *,
    stage_reached: str,
    rc: int,
    stderr_tail: str,
    candidate_diff_files: Sequence[str] = (),
    logits_ok: bool | None = None,
    recipe_drifted: bool = False,
    perf_drop_pct: float | None = None,
    perf_drop_threshold_pct: float = DEFAULT_PERF_DROP_AB_THRESHOLD_PCT,
) -> FailureAttribution:
    """Deterministically attribute a failed or anomalous run to infra, candidate, or A/B check."""
    stage = str(stage_reached).strip().lower()
    if stage not in VALID_EXECUTION_STAGES:
        raise ValueError(
            f"unknown stage_reached {stage_reached!r}; expected one of {VALID_EXECUTION_STAGES}"
        )

    # 1. Hard proof: logits mismatch always indicts the candidate.
    if logits_ok is False:
        return FailureAttribution(
            blame="CANDIDATE_FAULT",
            reason=(
                f"logits verification failed (logits_ok=False) at stage '{stage}': "
                "candidate altered numerical outputs"
            ),
            deduct_candidate_attempt=True,
            recommended_action="route_to_postmortem_or_optimizer",
        )

    # 2. Python traceback pointing directly into candidate_diff_files indicts the candidate.
    tb_hits = _traceback_hits_candidate_files(stderr_tail, candidate_diff_files)
    if tb_hits:
        return FailureAttribution(
            blame="CANDIDATE_FAULT",
            reason=(
                f"Python traceback at stage '{stage}' (rc={rc}) hit candidate diff file(s): "
                + ", ".join(tb_hits)
            ),
            deduct_candidate_attempt=True,
            recommended_action="route_to_postmortem_or_optimizer",
        )

    # 3. Clear infrastructure exit code or stderr signature (with no candidate-file traceback).
    infra_rc = rc in INFRA_EXIT_CODES
    infra_sigs = _match_infra_stderr_signatures(stderr_tail)
    if infra_rc or infra_sigs:
        parts: list[str] = []
        if infra_rc:
            parts.append(f"infra exit code rc={rc}")
        if infra_sigs:
            parts.append("stderr matched [" + ", ".join(infra_sigs) + "]")
        return FailureAttribution(
            blame="INFRA_FAULT",
            reason=f"infrastructure fault at stage '{stage}': " + "; ".join(parts),
            deduct_candidate_attempt=False,
            recommended_action="dispatch_executor",
        )

    # 4. Recipe drift + severe perf drop, or unattributed early-stage / drifted failure -> A/B.
    if (
        recipe_drifted
        and perf_drop_pct is not None
        and float(perf_drop_pct) <= float(perf_drop_threshold_pct)
    ):
        return FailureAttribution(
            blame="AMBIGUOUS_NEED_AB",
            reason=(
                f"exec_recipe drifted and performance dropped {float(perf_drop_pct):.2f}% "
                f"(<= {float(perf_drop_threshold_pct):.1f}%) at stage '{stage}': "
                "cannot separate recipe drift from candidate regression"
            ),
            deduct_candidate_attempt=False,
            recommended_action="run_ab_baseline_sanity",
        )

    if stage in ("launch", "startup", "health") and rc != 0:
        return FailureAttribution(
            blame="AMBIGUOUS_NEED_AB",
            reason=(
                f"unattributed failure (rc={rc}) during '{stage}' stage with no candidate-file "
                "traceback and no known infra signature"
            ),
            deduct_candidate_attempt=False,
            recommended_action="run_ab_baseline_sanity",
        )

    if recipe_drifted and rc != 0:
        return FailureAttribution(
            blame="AMBIGUOUS_NEED_AB",
            reason=(
                f"failure (rc={rc}) at stage '{stage}' occurred under a drifted exec_recipe "
                "without candidate-file traceback"
            ),
            deduct_candidate_attempt=False,
            recommended_action="run_ab_baseline_sanity",
        )

    # 5. Non-drifted perf regression or clear runtime exception during warmup/bench/accuracy.
    if perf_drop_pct is not None and float(perf_drop_pct) <= float(perf_drop_threshold_pct):
        return FailureAttribution(
            blame="CANDIDATE_FAULT",
            reason=(
                f"performance dropped {float(perf_drop_pct):.2f}% "
                f"(<= {float(perf_drop_threshold_pct):.1f}%) at stage '{stage}' "
                "with unchanged exec_recipe"
            ),
            deduct_candidate_attempt=True,
            recommended_action="route_to_postmortem_or_optimizer",
        )

    if rc != 0 and _CANDIDATE_RUNTIME_ERROR_PATTERN.search(stderr_tail or ""):
        return FailureAttribution(
            blame="CANDIDATE_FAULT",
            reason=(
                f"runtime error at stage '{stage}' (rc={rc}) with unchanged exec_recipe "
                "and no infra signature"
            ),
            deduct_candidate_attempt=True,
            recommended_action="route_to_postmortem_or_optimizer",
        )

    return FailureAttribution(
        blame="AMBIGUOUS_NEED_AB",
        reason=(
            f"ambiguous outcome at stage '{stage}' (rc={rc}) without definitive candidate "
            "or infrastructure attribution"
        ),
        deduct_candidate_attempt=False,
        recommended_action="run_ab_baseline_sanity",
    )


__all__ = [
    "DEFAULT_PERF_DROP_AB_THRESHOLD_PCT",
    "EXCLUDED_RECIPE_MODEL_KEYS",
    "ExecutionStage",
    "FailureAttribution",
    "FailureBlame",
    "INFRA_EXIT_CODES",
    "MIN_COMMIT_SHA_LEN",
    "NONCE_NUM_BYTES",
    "RunSpec",
    "TcbVerificationResult",
    "VALID_DEPLOYMENTS",
    "VALID_EXECUTION_STAGES",
    "build_run_spec",
    "classify_failure_attribution",
    "compute_config_sha256",
    "compute_exec_recipe_sha1",
    "verify_run_provenance",
]
