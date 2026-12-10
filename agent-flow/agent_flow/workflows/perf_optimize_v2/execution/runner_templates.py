# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Executable ``<workspace>/runner/`` script generator for ``perf_optimize_v2``.

Renders the four self-contained task-adapter shell scripts required by
:mod:`.runner_bootstrap` with **zero** runtime ``agent_flow`` import dependencies
inside compute containers:

- ``launch_server.sh``: validates and merges ``candidate_overlay.yaml`` via an
  inline stdlib + PyYAML script (mirroring :mod:`.overlay` security policies),
  isolates ``TLLM_AUTOTUNER_CACHE_PATH`` per rank, defaults ``TP_SIZE`` to
  ``gpus_per_node``, launches single-GPU (``TLLM_WORKER_USE_SINGLE_PROCESS=1``)
  or single-node multi-GPU (``trtllm-llmapi-launch trtllm-serve``), polls
  ``/health``, and cleans up its entire process group on ``EXIT``/``INT``/``TERM``.
- ``run_bench.sh``: enforces ``IDLE_SETTLE_S`` warmup settle, locates
  ``benchmark_serving.py`` inside ``container_repo_path`` (never control-host VM
  paths), avoids duplicate ``--backend`` flags, and drives ``trtllm_bench``,
  ``aiperf_agentx``, ``ibc_trtllm``, or ``custom_cmd``.
- ``run_profile.sh``: steady-state ``TLLM_PROFILE_START_STOP`` capture wrapper
  for ``nsys`` (honoring ``NSYS_TRACE`` env overrides such as ``cuda-sw,nvtx``)
  and optional ``ncu``.
- ``run_accuracy.sh``: ``--mode l1`` (standalone stdlib top-k logprobs KL and
  greedy ``OSL=1`` ``top1_match`` fallback for speculative-decoding servers that
  reject ``logprobs``) and ``--mode l2`` (enforcing clean server env without
  forced acceptance length and separating custom extra suites from ``lm_eval``).
"""

from __future__ import annotations

import copy
import json
import os
import shlex
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from ..spec.site_schema import DEFAULT_CONTAINER_REPO_PATH, normalize_autotuner_cache_path
from .overlay import (
    ALLOWED_PRE_LAUNCH_HOOK_COMMANDS,
    FORBIDDEN_CLIENT_PATCH_KEYS,
    FORBIDDEN_ENV_EXACT,
    FORBIDDEN_ENV_PREFIXES,
    FORBIDDEN_HOOK_METACHARS,
    INVARIANT_KEY_ALIASES,
    OVERLAY_KNOWN_KEYS,
)
from .runner_bootstrap import (
    REQUIRED_RUNNER_SCRIPTS,
    RunnerManifest,
    bootstrap_runner_manifest,
    validate_runner_dir,
)


def _as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return copy.deepcopy(dict(obj))
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        result = to_dict()
        if isinstance(result, Mapping):
            return copy.deepcopy(dict(result))
    raise TypeError(f"expected mapping or spec with to_dict(), got {type(obj).__name__}")


def _write_executable_atomic(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o755)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(staging, 0o755)
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)
    return path


def _inline_overlay_merger_script() -> str:
    """Return a self-contained stdlib + PyYAML overlay validator/merger (no agent_flow import)."""
    known_keys = json.dumps(list(OVERLAY_KNOWN_KEYS))
    forb_env_exact = json.dumps(sorted(FORBIDDEN_ENV_EXACT))
    forb_env_prefixes = json.dumps(list(FORBIDDEN_ENV_PREFIXES))
    forb_client_keys = json.dumps(sorted(FORBIDDEN_CLIENT_PATCH_KEYS))
    inv_aliases = json.dumps({k: list(v) for k, v in INVARIANT_KEY_ALIASES.items()}, sort_keys=True)
    allowed_hooks = json.dumps(sorted(ALLOWED_PRE_LAUNCH_HOOK_COMMANDS))
    forb_meta = json.dumps(list(FORBIDDEN_HOOK_METACHARS))

    return f"""import copy, json, re, shlex, sys
from pathlib import Path
from typing import Any, Mapping
import yaml

KNOWN_KEYS = set({known_keys})
FORBIDDEN_ENV_EXACT = set({forb_env_exact})
FORBIDDEN_ENV_PREFIXES = tuple({forb_env_prefixes})
FORBIDDEN_CLIENT_KEYS = set({forb_client_keys})
INVARIANT_KEY_ALIASES = {inv_aliases}
ALLOWED_HOOKS = set({allowed_hooks})
FORBIDDEN_METACHARS = tuple({forb_meta})
SEED_METADATA_KEYS = frozenset({{"name", "role"}})

ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
ULIMIT_FLAG_RE = re.compile(r"^-[a-zA-Z]$")
ULIMIT_VAL_RE = re.compile(r"^(?:\\d+|unlimited|soft|hard)$")
NUMACTL_VAL_RE = re.compile(r"^(?:[0-9,+.-]+|all|local)$")
NUMACTL_VALUE_FLAGS = {{"--cpunodebind", "--membind", "--interleave", "--preferred", "--physcpubind"}}
NUMACTL_BARE_FLAGS = {{"--localalloc", "--show", "--hardware"}}
TASKSET_MASK_RE = re.compile(r"^(?:0[xX])?[0-9a-fA-F,-]+$")

def expand_locked(locked: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {{}}
    rev: dict[str, list[str]] = {{}}
    for sk, targets in INVARIANT_KEY_ALIASES.items():
        for t in targets:
            rev.setdefault(t, []).append(sk)
    for k, v in locked.items():
        ks = str(k)
        out[ks] = v
        for a in INVARIANT_KEY_ALIASES.get(ks, ()):
            out.setdefault(a, v)
        for sa in rev.get(ks, ()):
            out.setdefault(sa, v)
    return out

def lookup_dotted(mapping: Mapping[str, Any], dotted: str) -> tuple[bool, Any]:
    cur: Any = mapping
    for part in dotted.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return False, None
        cur = cur[part]
    return True, cur

def collect_locked(mapping: Mapping[str, Any], expanded: Mapping[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    found: list[tuple[str, Any]] = []
    for rk, val in mapping.items():
        k = str(rk)
        d = f"{{prefix}}.{{k}}" if prefix else k
        if d in expanded:
            found.append((d, expanded[d]))
        elif k in expanded:
            found.append((d, expanded[k]))
        if isinstance(val, Mapping):
            found.extend(collect_locked(val, expanded, d))
    return found

def has_locked_descendant(dotted: str, expanded: Mapping[str, Any]) -> str | None:
    pref = dotted + "."
    for ik in expanded:
        if ik.startswith(pref):
            return ik
    return None

def check_patch(mapping: Mapping[str, Any], prefix: str, errors: list[str], expanded: Mapping[str, Any]) -> None:
    for rk, val in mapping.items():
        k = str(rk)
        d = f"{{prefix}}.{{k}}" if prefix else k
        if k in FORBIDDEN_CLIENT_KEYS:
            errors.append(f"serving_config_patch.{{d}}: client/evaluation parameter {{k!r}} forbidden")
        if expanded:
            if d in expanded and val != expanded[d]:
                errors.append(
                    f"serving_config_patch.{{d}}: cannot modify locked invariant "
                    f"(locked={{expanded[d]!r}}, got={{val!r}})"
                )
            elif k in expanded and val != expanded[k]:
                errors.append(
                    f"serving_config_patch.{{d}}: cannot modify locked invariant "
                    f"{{k!r}} (locked={{expanded[k]!r}}, got={{val!r}})"
                )
            desc = has_locked_descendant(d, expanded)
            if desc is not None and (val is None or not isinstance(val, Mapping) or len(val) == 0):
                errors.append(
                    f"serving_config_patch.{{d}}: cannot clear or nullify subtree "
                    f"containing locked invariant {{desc!r}}"
                )
        if isinstance(val, Mapping):
            check_patch(val, d, errors, expanded)

def check_hook(hook: Any, idx: int, errors: list[str]) -> str | None:
    if not isinstance(hook, str) or not hook.strip():
        errors.append(f"pre_launch_hooks[{{idx}}] must be a non-empty string")
        return None
    raw = hook.strip()
    for ch in FORBIDDEN_METACHARS:
        if ch in raw:
            errors.append(f"pre_launch_hooks[{{idx}}] contains forbidden shell metacharacter {{ch!r}}")
            return None
    try:
        tokens = shlex.split(raw)
    except ValueError as exc:
        errors.append(f"pre_launch_hooks[{{idx}}] malformed quoting: {{exc}}")
        return None
    if not tokens:
        errors.append(f"pre_launch_hooks[{{idx}}] empty command")
        return None
    first = tokens[0]
    if first in ("export", "unset", "env") or ENV_ASSIGN_RE.match(first):
        errors.append(f"pre_launch_hooks[{{idx}}] attempts to overwrite a forbidden environment variable")
        return None
    if first not in ALLOWED_HOOKS:
        errors.append(f"pre_launch_hooks[{{idx}}] command {{first!r}} not in allowed hook whitelist")
        return None
    args = tokens[1:]
    if first == "ulimit":
        if not args or any(not (ULIMIT_FLAG_RE.match(t) or ULIMIT_VAL_RE.match(t)) for t in args):
            errors.append(f"pre_launch_hooks[{{idx}}] invalid ulimit args")
            return None
    elif first == "numactl":
        if not args:
            errors.append(f"pre_launch_hooks[{{idx}}] numactl requires flags")
            return None
        i = 0
        while i < len(args):
            tok = args[i]
            if tok in NUMACTL_BARE_FLAGS:
                i += 1
            elif "=" in tok:
                fl, vl = tok.split("=", 1)
                if fl not in NUMACTL_VALUE_FLAGS or not NUMACTL_VAL_RE.match(vl):
                    errors.append(f"pre_launch_hooks[{{idx}}] invalid numactl flag {{tok!r}}")
                    return None
                i += 1
            elif tok in NUMACTL_VALUE_FLAGS and i + 1 < len(args) and NUMACTL_VAL_RE.match(args[i + 1]):
                i += 2
            else:
                errors.append(f"pre_launch_hooks[{{idx}}] disallowed numactl arg {{tok!r}}")
                return None
    elif first == "taskset":
        if not args or any(t not in ("-c", "-p", "--cpu-list") and not TASKSET_MASK_RE.match(t) for t in args):
            errors.append(f"pre_launch_hooks[{{idx}}] disallowed taskset arg")
            return None
    elif first == "echo":
        if any(ENV_ASSIGN_RE.match(t) for t in args):
            errors.append(f"pre_launch_hooks[{{idx}}] echo must not contain env assignment")
            return None
    return raw

def deep_merge(base: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(base))
    for k, v in patch.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out

base_path, overlay_path, inv_json, out_cfg, out_env, out_hooks = sys.argv[1:7]
invariants = json.loads(inv_json) if inv_json else {{}}
expanded = expand_locked(invariants)

base_cfg: dict[str, Any] = {{}}
if base_path and Path(base_path).is_file():
    loaded_base = yaml.safe_load(Path(base_path).read_text(encoding="utf-8"))
    if isinstance(loaded_base, Mapping):
        base_cfg = {{
            k: v for k, v in loaded_base.items() if str(k) not in SEED_METADATA_KEYS
        }}

raw_overlay: dict[str, Any] = {{}}
if overlay_path and Path(overlay_path).is_file():
    loaded_ov = yaml.safe_load(Path(overlay_path).read_text(encoding="utf-8"))
    if loaded_ov is not None:
        if not isinstance(loaded_ov, Mapping):
            sys.stderr.write("overlay validation error: candidate overlay must be a YAML mapping\\n")
            sys.exit(1)
        raw_overlay = dict(loaded_ov)

errors: list[str] = []
for k in sorted(set(raw_overlay) - KNOWN_KEYS):
    errors.append(f"unknown overlay key {{k!r}}")

patch_raw = raw_overlay.get("serving_config_patch")
patch: dict[str, Any] = {{}}
if patch_raw is not None:
    if not isinstance(patch_raw, Mapping):
        errors.append("'serving_config_patch' must be a mapping")
    else:
        patch = copy.deepcopy(dict(patch_raw))
        check_patch(patch, "", errors, expanded)

env_raw = raw_overlay.get("env")
clean_env: dict[str, str] = {{}}
inv_lower = {{str(k).lower(): str(k) for k in invariants}}
if env_raw is not None:
    if not isinstance(env_raw, Mapping):
        errors.append("'env' must be a mapping")
    else:
        for rk, rv in env_raw.items():
            k = str(rk)
            if not ENV_NAME_RE.match(k):
                errors.append(f"invalid env key {{k!r}}")
            elif k in FORBIDDEN_ENV_EXACT or any(k.startswith(p) for p in FORBIDDEN_ENV_PREFIXES):
                errors.append(f"env var {{k!r}} is forbidden from candidate overrides")
            elif k.lower() in inv_lower:
                errors.append(f"env var {{k!r}} matches locked invariant {{inv_lower[k.lower()]!r}}")
            elif rv is None or isinstance(rv, (list, dict, tuple, set)):
                errors.append(f"env[{{k!r}}] must be scalar")
            else:
                clean_env[k] = str(rv)

build_req = raw_overlay.get("build_required", False)
if not isinstance(build_req, bool):
    errors.append("'build_required' must be a boolean")

hooks_raw = raw_overlay.get("pre_launch_hooks")
clean_hooks: list[str] = []
if hooks_raw is not None:
    if not isinstance(hooks_raw, (list, tuple)):
        errors.append("'pre_launch_hooks' must be a list")
    else:
        for idx, h in enumerate(hooks_raw):
            ch = check_hook(h, idx, errors)
            if ch is not None:
                clean_hooks.append(ch)

base_locked = collect_locked(base_cfg, expanded) if expanded else []
for lp, _exp in base_locked:
    parts = lp.split(".")
    for i in range(1, len(parts)):
        ancestor = ".".join(parts[:i])
        p_in, p_val = lookup_dotted(patch, ancestor)
        if p_in and (p_val is None or not isinstance(p_val, Mapping) or len(p_val) == 0):
            errors.append(
                f"serving_config_patch.{{ancestor}}: cannot clear parent subtree of locked invariant {{lp!r}}"
            )

if errors:
    sys.stderr.write("overlay validation error: " + "; ".join(errors) + "\\n")
    sys.exit(1)

merged = deep_merge(base_cfg, patch)
if expanded:
    for lp, exp in base_locked:
        present, actual = lookup_dotted(merged, lp)
        if not present or actual != exp:
            sys.stderr.write(
                f"overlay validation error: merged serving_config violated locked invariant "
                f"{{lp!r}} (expected={{exp!r}}, got={{actual!r}}, present={{present}})\\n"
            )
            sys.exit(1)
    for mp, exp in collect_locked(merged, expanded):
        present, actual = lookup_dotted(merged, mp)
        if not present or actual != exp:
            sys.stderr.write(
                f"overlay validation error: merged serving_config violated locked invariant "
                f"{{mp!r}} (expected={{exp!r}}, got={{actual!r}})\\n"
            )
            sys.exit(1)

Path(out_cfg).write_text(yaml.safe_dump(merged, sort_keys=True), encoding="utf-8")
Path(out_env).write_text(
    "\\n".join(f"export {{k}}={{shlex.quote(v)}}" for k, v in sorted(clean_env.items())) + "\\n",
    encoding="utf-8",
)
Path(out_hooks).write_text(
    "\\n".join(clean_hooks) + ("\\n" if clean_hooks else ""),
    encoding="utf-8",
)
"""


def _inline_l1_accuracy_script() -> str:
    """Return a self-contained pure-stdlib L1 logits/greedy checker (zero agent_flow import)."""
    return """import argparse, json, math, os, sys, urllib.error, urllib.request, uuid
from pathlib import Path

SHORT_PROMPTS = (
    "The capital of France is",
    "The chemical symbol for gold is",
    "def fibonacci(n):",
    "Q: What is 17 times 23?\\nA:",
    "Water boils at a temperature of",
    "The largest planet in our solar system is",
    "In 1969, the first humans to walk on the Moon were",
    "The derivative of x squared is",
)
MEDIUM_PROMPTS = (
    "Natalia sold 48 clips in April and half as many in May. "
    "How many clips did she sell in April and May altogether? Let's solve step by step:\\n",
    "You are an expert systems engineer debugging a GPU inference engine. "
    "Given an observed inter-token latency increase after enabling a new fused kernel, "
    "the first diagnostic metric to compare between baseline and candidate is",
    "import numpy as np\\n\\ndef softmax(logits: np.ndarray) -> np.ndarray:\\n"
    "    shifted = logits - np.max(logits, axis=-1, keepdims=True)\\n"
    "    exps = np.exp(shifted)\\n    return ",
    "Summarize the key trade-off between throughput per GPU and interactivity per user "
    "when sweeping batch concurrency on a serving cluster:\\n",
)
LONG_PARA = (
    "In large-scale transformer inference, prefill compute saturates tensor cores while "
    "autoregressive decode is typically memory-bandwidth bound at low batch sizes and "
    "transitions toward compute or communication limits at high concurrency. Prefix KV caching "
    "eliminates redundant attention computation across shared system prompts, whereas "
    "disaggregated serving separates context and generation phases onto independent GPU pools. "
)
LONG_PROMPTS = (
    LONG_PARA * 8 + "Based on the passage above, prefix KV caching eliminates redundant computation across",
    LONG_PARA * 8 + "Based on the passage above, disaggregated serving separates context and generation phases onto",
)
SUITES = {
    "short": SHORT_PROMPTS,
    "medium": MEDIUM_PROMPTS,
    "long": LONG_PROMPTS,
    "all": (*SHORT_PROMPTS, *MEDIUM_PROMPTS, *LONG_PROMPTS),
}

def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()

def load_prompts(suite: str, prompts_file: str) -> list[tuple[str, str]]:
    if prompts_file:
        raw = json.loads(Path(prompts_file).read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return [(str(k), str(v)) for k, v in raw.items()]
        if isinstance(raw, list):
            return [(f"p{i}", str(x)) for i, x in enumerate(raw)]
        raise ValueError("prompts file must be JSON array or object")
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}")
    return [(f"p{i}", p) for i, p in enumerate(SUITES[suite])]

def post_json(url: str, body: dict, timeout_s: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))

def parse_openai_choice(prompt_id: str, payload: dict) -> tuple[list[str], list[dict[str, float]], str]:
    choices = payload.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return [], [], ""
    first = choices[0]
    text = str(first.get("text") or "")
    lp = first.get("logprobs")
    if isinstance(lp, dict) and "top_logprobs" in lp:
        steps = []
        for st in (lp.get("top_logprobs") or []):
            if isinstance(st, dict):
                steps.append({str(k): float(v) for k, v in st.items() if v is not None})
            else:
                steps.append({})
        toks = [str(t) for t in (lp.get("tokens") or [])]
        if not toks and steps:
            toks = [max(s, key=lambda t: (s[t], t)) if s else "" for s in steps]
        return toks, steps, text
    if isinstance(lp, dict) and isinstance(lp.get("content"), list):
        toks, steps = [], []
        for item in lp["content"]:
            if not isinstance(item, dict):
                continue
            toks.append(str(item.get("token", "")))
            step_map = {}
            for cand in (item.get("top_logprobs") or []):
                if isinstance(cand, dict) and "token" in cand and cand.get("logprob") is not None:
                    step_map[str(cand["token"])] = float(cand["logprob"])
            steps.append(step_map)
        return toks, steps, text
    if not text and isinstance(first.get("message"), dict):
        text = str(first["message"].get("content") or "")
    return ([text] if text else []), [], text

def collect_samples(
    base_url: str,
    model: str,
    prompts: list[tuple[str, str]],
    top_logprobs: int,
    max_tokens: int,
    timeout_s: float,
    endpoint: str,
    allow_fallback: bool,
) -> tuple[list[dict], bool]:
    url = base_url.rstrip("/") + "/" + endpoint.lstrip("/")
    is_chat = endpoint.rstrip("/").endswith("/chat/completions")
    use_greedy_only = False
    samples: list[dict] = []

    for pid, text in prompts:
        if not use_greedy_only:
            body = (
                {
                    "model": model,
                    "messages": [{"role": "user", "content": text}],
                    "max_tokens": int(max_tokens),
                    "temperature": 0.0,
                    "logprobs": True,
                    "top_logprobs": int(top_logprobs),
                }
                if is_chat
                else {
                    "model": model,
                    "prompt": text,
                    "max_tokens": int(max_tokens),
                    "temperature": 0.0,
                    "logprobs": int(top_logprobs),
                    "echo": False,
                }
            )
            try:
                payload = post_json(url, body, timeout_s)
                toks, steps, gen_text = parse_openai_choice(pid, payload)
                if steps and any(bool(s) for s in steps):
                    samples.append(
                        {"prompt_id": pid, "tokens": toks, "top_logprobs": steps, "text": gen_text}
                    )
                    continue
                if not allow_fallback:
                    raise RuntimeError(f"server returned empty logprobs for {pid!r} and fallback disabled")
                use_greedy_only = True
                samples.append({"prompt_id": pid, "tokens": toks or [gen_text], "top_logprobs": [], "text": gen_text})
                continue
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
                if not allow_fallback:
                    raise RuntimeError(f"HTTP {exc.code} requesting logprobs for {pid!r}: {err_body}") from exc
                use_greedy_only = True

        greedy_body = (
            {
                "model": model,
                "messages": [{"role": "user", "content": text}],
                "max_tokens": int(max_tokens),
                "temperature": 0.0,
            }
            if is_chat
            else {
                "model": model,
                "prompt": text,
                "max_tokens": int(max_tokens),
                "temperature": 0.0,
                "echo": False,
            }
        )
        payload = post_json(url, greedy_body, timeout_s)
        toks, _steps, gen_text = parse_openai_choice(pid, payload)
        samples.append({"prompt_id": pid, "tokens": toks or [gen_text], "top_logprobs": [], "text": gen_text})

    return samples, use_greedy_only

def normalize_logprobs(lps: dict[str, float]) -> dict[str, float]:
    mx = max(lps.values())
    exps = {k: math.exp(v - mx) for k, v in lps.items()}
    total = sum(exps.values())
    return {k: v / total for k, v in exps.items()}

def step_kl(p_raw: dict[str, float], q_raw: dict[str, float], floor_lp: float) -> tuple[float, float, bool]:
    if not p_raw or not q_raw:
        return math.inf, math.inf, False
    if any(not math.isfinite(v) for v in (*p_raw.values(), *q_raw.values())):
        return math.inf, math.inf, False
    union = set(p_raw) | set(q_raw)
    p_ext = {t: p_raw.get(t, floor_lp) for t in union}
    q_ext = {t: q_raw.get(t, floor_lp) for t in union}
    p_probs = normalize_logprobs(p_ext)
    q_probs = normalize_logprobs(q_ext)
    kl = 0.0
    max_abs = 0.0
    for t in union:
        pp = max(p_probs[t], 1e-30)
        qp = max(q_probs[t], 1e-30)
        kl += pp * math.log(pp / qp)
        diff = abs(p_ext[t] - q_ext[t])
        if diff > max_abs:
            max_abs = diff
    p_top = max(p_raw, key=lambda t: (p_raw[t], t))
    q_top = max(q_raw, key=lambda t: (q_raw[t], t))
    return max(0.0, kl), max_abs, (p_top == q_top)

def percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return math.inf
    sv = sorted(vals)
    if len(sv) == 1:
        return sv[0]
    rank = (pct / 100.0) * (len(sv) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return sv[lo]
    return sv[lo] + (rank - lo) * (sv[hi] - sv[lo])

def json_float(val: float):
    return None if not math.isfinite(val) else round(float(val), 6)

def evaluate(
    ctrl: list[dict],
    cand: list[dict],
    *,
    max_mean_kl: float,
    max_p99_kl: float,
    min_top1: float,
    floor_lp: float,
    greedy_fallback: bool,
) -> dict:
    ctrl_map = {str(s["prompt_id"]): s for s in ctrl}
    cand_map = {str(s["prompt_id"]): s for s in cand}
    has_lp = (
        not greedy_fallback
        and all(bool(s.get("top_logprobs")) for s in ctrl)
        and all(bool(s.get("top_logprobs")) for s in cand)
    )
    thresholds = {
        "max_mean_kl": max_mean_kl,
        "max_p99_kl": max_p99_kl,
        "min_top1_match_rate": min_top1,
    }
    if not has_lp:
        total, matches = 0, 0
        per_prompt = []
        for pid, cs in ctrl_map.items():
            ns = cand_map.get(pid)
            c_toks = list(cs.get("tokens") or [])
            n_toks = list(ns.get("tokens") or []) if ns else []
            n_steps = max(len(c_toks), len(n_toks), 1)
            p_matches = 0
            for idx in range(n_steps):
                ct = c_toks[idx] if idx < len(c_toks) else ""
                nt = n_toks[idx] if idx < len(n_toks) else ""
                if ct == nt and ct != "":
                    p_matches += 1
            total += n_steps
            matches += p_matches
            per_prompt.append({"prompt_id": pid, "steps": n_steps, "top1_matches": p_matches})
        rate = (matches / total) if total > 0 else 0.0
        passed = total > 0 and rate >= min_top1
        return {
            "passed": passed,
            "mode": "greedy_token_only",
            "logprobs_fallback": True,
            "mean_kl": 0.0,
            "p99_kl": 0.0,
            "max_kl": 0.0,
            "max_abs_diff": 0.0,
            "top1_match_rate": round(rate, 6),
            "num_prompts": len(ctrl_map),
            "num_steps": total,
            "per_prompt": per_prompt,
            "thresholds": thresholds,
            "reason": (
                f"PASS (greedy fallback): top1_match_rate={rate:.2%} (>= {min_top1:.2%})"
                if passed
                else f"FAIL (greedy fallback): top1_match_rate={rate:.4f} < {min_top1:g}"
            ),
        }

    all_kls, all_abs = [], []
    total_steps, total_matches = 0, 0
    invalid = []
    per_prompt = []
    for pid, cs in ctrl_map.items():
        ns = cand_map.get(pid)
        if ns is None:
            invalid.append(pid)
            continue
        c_steps = cs.get("top_logprobs") or []
        n_steps = ns.get("top_logprobs") or []
        if not c_steps or len(c_steps) != len(n_steps):
            invalid.append(pid)
            continue
        p_kls = []
        p_matches = 0
        for cp, np_ in zip(c_steps, n_steps):
            kl, ad, m = step_kl(cp, np_, floor_lp)
            all_kls.append(kl)
            all_abs.append(ad)
            p_kls.append(kl)
            total_steps += 1
            if m:
                total_matches += 1
                p_matches += 1
        per_prompt.append(
            {
                "prompt_id": pid,
                "steps": len(p_kls),
                "mean_kl": json_float(sum(p_kls) / len(p_kls)),
                "top1_matches": p_matches,
            }
        )

    if total_steps == 0:
        return {
            "passed": False,
            "mode": "logprobs_kl",
            "logprobs_fallback": False,
            "mean_kl": None,
            "p99_kl": None,
            "max_kl": None,
            "max_abs_diff": None,
            "top1_match_rate": 0.0,
            "num_prompts": len(ctrl_map),
            "num_steps": 0,
            "per_prompt": per_prompt,
            "thresholds": thresholds,
            "reason": "FAIL: no valid logprobs steps",
        }
    all_fin = all(math.isfinite(x) for x in all_kls)
    mean_kl = (sum(all_kls) / total_steps) if all_fin else math.inf
    p99_kl = percentile(all_kls, 99.0)
    max_kl = max(all_kls)
    max_abs = max(all_abs) if all_abs else math.inf
    rate = total_matches / total_steps
    failures = []
    if invalid:
        failures.append(f"invalid/missing logprobs in: {', '.join(invalid)}")
    if not math.isfinite(mean_kl) or mean_kl > max_mean_kl:
        failures.append(f"mean_kl={mean_kl:.6g} > max_mean_kl={max_mean_kl:g}")
    if not math.isfinite(p99_kl) or p99_kl > max_p99_kl:
        failures.append(f"p99_kl={p99_kl:.6g} > max_p99_kl={max_p99_kl:g}")
    if rate < min_top1:
        failures.append(f"top1_match_rate={rate:.4f} < min_top1_match_rate={min_top1:g}")
    passed = not failures
    return {
        "passed": passed,
        "mode": "logprobs_kl",
        "logprobs_fallback": False,
        "mean_kl": json_float(mean_kl),
        "p99_kl": json_float(p99_kl),
        "max_kl": json_float(max_kl),
        "max_abs_diff": json_float(max_abs),
        "top1_match_rate": round(rate, 6),
        "num_prompts": len(ctrl_map),
        "num_steps": total_steps,
        "per_prompt": per_prompt,
        "thresholds": thresholds,
        "reason": (
            f"PASS: mean_kl={mean_kl:.6f} (<= {max_mean_kl:g}), p99_kl={p99_kl:.6f}, top1={rate:.2%}"
            if passed
            else "FAIL: " + "; ".join(failures)
        ),
    }

parser = argparse.ArgumentParser()
parser.add_argument("--base-url", required=True)
parser.add_argument("--model", required=True)
parser.add_argument("--out-dir", required=True)
parser.add_argument("--control", default="")
parser.add_argument("--record-control", default="")
parser.add_argument("--suite", default="all")
parser.add_argument("--prompts-file", default="")
parser.add_argument("--top-logprobs", type=int, default=5)
parser.add_argument("--max-tokens", type=int, default=1)
parser.add_argument("--max-mean-kl", type=float, default=0.05)
parser.add_argument("--max-p99-kl", type=float, default=0.20)
parser.add_argument("--min-top1-match", type=float, default=0.95)
parser.add_argument("--floor-logprob", type=float, default=-30.0)
parser.add_argument("--timeout", type=float, default=60.0)
parser.add_argument("--endpoint", default="/v1/completions")
parser.add_argument("--no-logprobs-fallback", action="store_true")
args = parser.parse_args()

prompts = load_prompts(args.suite, args.prompts_file)
samples, fell_back = collect_samples(
    args.base_url,
    args.model,
    prompts,
    args.top_logprobs,
    args.max_tokens,
    args.timeout,
    args.endpoint,
    allow_fallback=not args.no_logprobs_fallback,
)
out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
if args.record_control:
    ctrl_path = Path(args.record_control)
    write_json_atomic(
        ctrl_path,
        {"version": 1, "logprobs_fallback": fell_back, "samples": samples},
    )
    summary = {
        "mode": "record_control",
        "num_prompts": len(samples),
        "logprobs_fallback": fell_back,
        "path": str(ctrl_path),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    sys.exit(0)

cand_path = out_dir / "l1_candidate_logprobs.json"
write_json_atomic(cand_path, {"version": 1, "logprobs_fallback": fell_back, "samples": samples})
if args.control:
    loaded = json.loads(Path(args.control).read_text(encoding="utf-8"))
    ctrl_samples = loaded["samples"] if isinstance(loaded, dict) and "samples" in loaded else loaded
    ctrl_fb = bool(loaded.get("logprobs_fallback", False)) if isinstance(loaded, dict) else False
else:
    ctrl_samples = samples
    ctrl_fb = fell_back

report = evaluate(
    ctrl_samples,
    samples,
    max_mean_kl=args.max_mean_kl,
    max_p99_kl=args.max_p99_kl,
    min_top1=args.min_top1_match,
    floor_lp=args.floor_logprob,
    greedy_fallback=(fell_back or ctrl_fb),
)
report["candidate_samples_path"] = str(cand_path)
write_json_atomic(out_dir / "l1_logits_check.json", report)
print(json.dumps(report, indent=2, sort_keys=True))
sys.exit(0 if report["passed"] else 1)
"""


@dataclass(frozen=True)
class RunnerTemplateContext:
    """Resolved task + site defaults baked into ``<workspace>/runner/*.sh``."""

    checkpoint_path: str
    arch: str
    trtllm_repo_path: str
    container_repo_path: str = DEFAULT_CONTAINER_REPO_PATH
    python: str = "python3"
    harness: str = "trtllm_bench"
    harness_config: dict[str, Any] = field(default_factory=dict)
    locked_invariants: dict[str, Any] = field(default_factory=dict)
    idle_settle_s: float = 30.0
    l1_logits_kl_max: float = 0.05
    l1_top1_match_min: float = 0.95
    l2_benchmark: str = "gsm8k"
    l2_dataset_path: str = ""
    l2_extra: tuple[str, ...] = ()
    autotuner_cache_dir: str = ""
    triton_cache_dir: str = ""
    flashinfer_cache_dir: str = ""
    gpus_per_node: int = 1
    default_host: str = "0.0.0.0"
    default_port: int = 8000
    profile_start_stop: str = "20-40"


def build_runner_context(
    task_spec: Any,
    site_spec: Any = None,
) -> RunnerTemplateContext:
    """Extract rendering parameters from ``task_spec`` and optional ``site_spec``."""
    task = _as_dict(task_spec)
    site = _as_dict(site_spec) if site_spec is not None else {}

    identity = task.get("identity") if isinstance(task.get("identity"), Mapping) else {}
    scenario = task.get("scenario") if isinstance(task.get("scenario"), Mapping) else {}
    gates = task.get("gates") if isinstance(task.get("gates"), Mapping) else {}
    noise = gates.get("noise") if isinstance(gates.get("noise"), Mapping) else {}
    accuracy = gates.get("accuracy") if isinstance(gates.get("accuracy"), Mapping) else {}
    l1_fast = accuracy.get("l1_fast") if isinstance(accuracy.get("l1_fast"), Mapping) else {}
    l2_mile = (
        accuracy.get("l2_milestone") if isinstance(accuracy.get("l2_milestone"), Mapping) else {}
    )

    site_env = site.get("environment") if isinstance(site.get("environment"), Mapping) else {}
    task_env = task.get("environment") if isinstance(task.get("environment"), Mapping) else {}
    env_cfg = {**site_env, **task_env}

    site_dev = site.get("device") if isinstance(site.get("device"), Mapping) else {}
    task_dev = task.get("device") if isinstance(task.get("device"), Mapping) else {}
    dev_cfg = {**site_dev, **task_dev}

    checkpoint_path = str(identity.get("checkpoint_path") or "")
    arch = str(identity.get("arch") or dev_cfg.get("arch") or "")
    repo = str(identity.get("trtllm_repo_path") or site.get("trtllm_repo_path") or "")
    container_repo = str(env_cfg.get("container_repo_path") or DEFAULT_CONTAINER_REPO_PATH).strip()
    python_bin = str(env_cfg.get("python") or "python3")

    harness = str(scenario.get("harness") or "trtllm_bench")
    harness_config = (
        copy.deepcopy(dict(scenario["harness_config"]))
        if isinstance(scenario.get("harness_config"), Mapping)
        else {}
    )
    invariants = (
        copy.deepcopy(dict(scenario["invariants"]))
        if isinstance(scenario.get("invariants"), Mapping)
        else {}
    )

    idle_settle_s = float(noise.get("idle_settle_s", 30.0))
    l1_kl_max = float(l1_fast.get("logits_kl_max", 0.05))
    raw_top1 = l1_fast.get("top1_match_min")
    l1_top1_min = float(raw_top1) if raw_top1 is not None else 0.95

    l2_benchmark = str(l2_mile.get("benchmark") or "gsm8k")
    l2_dataset_path = str(l2_mile.get("dataset_path") or "")
    l2_extra = tuple(str(x) for x in (l2_mile.get("extra") or ()))

    gpus_per_node = int(env_cfg.get("gpus_per_node") or dev_cfg.get("gpus_per_node") or 1)

    return RunnerTemplateContext(
        checkpoint_path=checkpoint_path,
        arch=arch,
        trtllm_repo_path=repo,
        container_repo_path=container_repo or DEFAULT_CONTAINER_REPO_PATH,
        python=python_bin,
        harness=harness,
        harness_config=harness_config,
        locked_invariants=invariants,
        idle_settle_s=idle_settle_s,
        l1_logits_kl_max=l1_kl_max,
        l1_top1_match_min=l1_top1_min,
        l2_benchmark=l2_benchmark,
        l2_dataset_path=l2_dataset_path,
        l2_extra=l2_extra,
        autotuner_cache_dir=str(env_cfg.get("autotuner_cache_dir") or ""),
        triton_cache_dir=str(env_cfg.get("triton_cache_dir") or ""),
        flashinfer_cache_dir=str(env_cfg.get("flashinfer_cache_dir") or ""),
        gpus_per_node=max(1, gpus_per_node),
    )


def render_launch_server_sh(ctx: RunnerTemplateContext) -> str:
    """Render ``launch_server.sh`` with standalone overlay validation, PGID cleanup, and per-rank cache."""
    invariants_json = json.dumps(ctx.locked_invariants, sort_keys=True)
    inline_overlay_py = _inline_overlay_merger_script()

    cache_exports: list[str] = []
    if ctx.autotuner_cache_dir:
        at_raw = ctx.autotuner_cache_dir.strip()
        at_dir = str(Path(at_raw).parent) if at_raw.endswith(".json") else at_raw.rstrip("/")
        at_file = normalize_autotuner_cache_path(at_raw)
        cache_exports.extend(
            [
                f'export TLLM_AUTOTUNER_CACHE_DIR="${{TLLM_AUTOTUNER_CACHE_DIR:-{at_dir}}}"',
                '_PERFOPT_RANK="${OMPI_COMM_WORLD_RANK:-${SLURM_PROCID:-}}"',
                'if [[ -z "${TLLM_AUTOTUNER_CACHE_PATH:-}" ]]; then',
                '  if [[ -n "$_PERFOPT_RANK" ]]; then',
                '    export TLLM_AUTOTUNER_CACHE_PATH="${TLLM_AUTOTUNER_CACHE_DIR%/}/rank-${_PERFOPT_RANK}.json"',
                "  else",
                f'    export TLLM_AUTOTUNER_CACHE_PATH="{at_file}"',
                "  fi",
                'elif [[ -d "$TLLM_AUTOTUNER_CACHE_PATH" || "$TLLM_AUTOTUNER_CACHE_PATH" != *.json ]]; then',
                '  if [[ -n "$_PERFOPT_RANK" ]]; then',
                '    export TLLM_AUTOTUNER_CACHE_PATH="${TLLM_AUTOTUNER_CACHE_PATH%/}/rank-${_PERFOPT_RANK}.json"',
                "  else",
                '    export TLLM_AUTOTUNER_CACHE_PATH="${TLLM_AUTOTUNER_CACHE_PATH%/}/cache.json"',
                "  fi",
                "fi",
                'mkdir -p "$(dirname "$TLLM_AUTOTUNER_CACHE_PATH")" 2>/dev/null || true',
            ]
        )
    else:
        cache_exports.extend(
            [
                'if [[ -n "${TLLM_AUTOTUNER_CACHE_PATH:-}" ]] \\',
                '  && [[ -d "$TLLM_AUTOTUNER_CACHE_PATH" || "$TLLM_AUTOTUNER_CACHE_PATH" != *.json ]]; then',
                '  _PERFOPT_RANK="${OMPI_COMM_WORLD_RANK:-${SLURM_PROCID:-}}"',
                '  if [[ -n "$_PERFOPT_RANK" ]]; then',
                '    export TLLM_AUTOTUNER_CACHE_PATH="${TLLM_AUTOTUNER_CACHE_PATH%/}/rank-${_PERFOPT_RANK}.json"',
                "  else",
                '    export TLLM_AUTOTUNER_CACHE_PATH="${TLLM_AUTOTUNER_CACHE_PATH%/}/cache.json"',
                "  fi",
                "fi",
            ]
        )
    if ctx.triton_cache_dir:
        cache_exports.append(
            f'export TRITON_CACHE_DIR="${{TRITON_CACHE_DIR:-{ctx.triton_cache_dir}}}"'
        )
    if ctx.flashinfer_cache_dir:
        cache_exports.append(
            f'export FLASHINFER_WORKSPACE_DIR="${{FLASHINFER_WORKSPACE_DIR:-{ctx.flashinfer_cache_dir}}}"'
        )
        cache_exports.append(
            f'export FLASHINFER_WORKSPACE_BASE="${{FLASHINFER_WORKSPACE_BASE:-{ctx.flashinfer_cache_dir}}}"'
        )
    cache_block = "\n".join(cache_exports) if cache_exports else "# No static cache defaults baked"
    health_py = "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=3)"
    default_gpn = max(1, int(ctx.gpus_per_node))
    rank_cache_shim = (
        '_RANK="${OMPI_COMM_WORLD_RANK:-${PMIX_RANK:-${SLURM_PROCID:-0}}}"; '
        '_WS="${OMPI_COMM_WORLD_SIZE:-${PMIX_SIZE:-${PERFOPT_WORLD_SIZE:-1}}}"; '
        f'_GPN="${{PERFOPT_GPUS_PER_NODE:-${{GPUS_PER_NODE:-{default_gpn}}}}}"; '
        'if ! [[ "$_GPN" =~ ^[1-9][0-9]*$ ]]; then _GPN=1; fi; '
        '_LOCAL_RANK="${OMPI_COMM_WORLD_LOCAL_RANK:-${SLURM_LOCALID:-${PMI_LOCAL_RANK:-}}}"; '
        'if [[ -z "$_LOCAL_RANK" ]]; then _LOCAL_RANK=$(( _RANK % _GPN )); fi; '
        'export MASTER_ADDR="${PERFOPT_MASTER_ADDR:-127.0.0.1}"; '
        'export MASTER_PORT="${PERFOPT_MASTER_PORT:-29500}"; '
        'export RANK="$_RANK"; '
        'export LOCAL_RANK="$_LOCAL_RANK"; '
        'export WORLD_SIZE="$_WS"; '
        'if [[ -n "${TLLM_AUTOTUNER_CACHE_DIR:-}" ]]; then '
        '  _at_dir="${TLLM_AUTOTUNER_CACHE_DIR%/}"; '
        '  mkdir -p "$_at_dir"; '
        '  _rank_file="${_at_dir}/rank-${_RANK}.json"; '
        '  if [[ ! -f "$_rank_file" && -f "${_at_dir}/cache.json" ]]; then '
        '    cp -n "${_at_dir}/cache.json" "$_rank_file" 2>/dev/null || true; '
        "  fi; "
        '  export TLLM_AUTOTUNER_CACHE_PATH="$_rank_file"; '
        'elif [[ -n "${TLLM_AUTOTUNER_CACHE_PATH:-}" ]]; then '
        '  _at_dir="$(dirname "$TLLM_AUTOTUNER_CACHE_PATH")"; '
        '  mkdir -p "$_at_dir"; '
        '  export TLLM_AUTOTUNER_CACHE_PATH="${_at_dir}/rank-${_RANK}.json"; '
        "fi; "
        'exec "$@"'
    )

    return f"""#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Auto-generated by perf_optimize_v2.execution.runner_templates (frozen via adapter_sha1).
set -euo pipefail

PYTHON_BIN="${{PYTHON_BIN:-{ctx.python}}}"
if [[ "$PYTHON_BIN" == */* ]]; then
  _PERFOPT_PY_DIR="$(dirname "$PYTHON_BIN")"
  case "$_PERFOPT_PY_DIR" in
    ""|/bin|/usr/bin|/sbin|/usr/sbin|/usr/local/bin)
      case ":${{PATH:-}}:" in
        *":${{_PERFOPT_PY_DIR}}:"*) ;;
        *) export PATH="${{_PERFOPT_PY_DIR}}${{PATH:+:${{PATH}}}}" ;;
      esac
      ;;
    *)
      case ":${{PATH:-}}:" in
        ":${{_PERFOPT_PY_DIR}}:"*) ;;
        *) export PATH="${{_PERFOPT_PY_DIR}}${{PATH:+:${{PATH}}}}" ;;
      esac
      ;;
  esac
fi
MODEL_PATH={shlex.quote(ctx.checkpoint_path)}
HOST={shlex.quote(ctx.default_host)}
PORT={int(ctx.default_port)}
TP_SIZE="${{TP_SIZE:-{int(ctx.gpus_per_node)}}}"
EP_SIZE="${{EP_SIZE:-1}}"
PP_SIZE="${{PP_SIZE:-1}}"
TP_EXPLICIT=0
EP_EXPLICIT=0
PP_EXPLICIT=0
GPUS_PER_NODE="${{GPUS_PER_NODE:-{int(ctx.gpus_per_node)}}}"
WORLD_SIZE=""
BASE_CONFIG=""
OVERLAY_YAML=""
OUT_DIR="./server_out"
READY_TIMEOUT=1800
NO_WAIT=0
UNSET_FORCED_AL=0
WAIT_CMD=""
EXTRA_SERVE_ARGS=()
LOCKED_INVARIANTS_JSON={shlex.quote(invariants_json)}

{cache_block}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL_PATH="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --tp|--tp-size) TP_SIZE="$2"; TP_EXPLICIT=1; shift 2 ;;
    --ep|--ep-size) EP_SIZE="$2"; EP_EXPLICIT=1; shift 2 ;;
    --pp|--pp-size) PP_SIZE="$2"; PP_EXPLICIT=1; shift 2 ;;
    --gpus-per-node) GPUS_PER_NODE="$2"; shift 2 ;;
    --world-size) WORLD_SIZE="$2"; shift 2 ;;
    --base-config) BASE_CONFIG="$2"; shift 2 ;;
    --overlay) OVERLAY_YAML="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --ready-timeout) READY_TIMEOUT="$2"; shift 2 ;;
    --no-wait) NO_WAIT=1; shift ;;
    --unset-forced-al) UNSET_FORCED_AL=1; shift ;;
    --wait-cmd) WAIT_CMD="$2"; shift 2 ;;
    --) shift; EXTRA_SERVE_ARGS+=("$@"); break ;;
    *) EXTRA_SERVE_ARGS+=("$1"); shift ;;
  esac
done

mkdir -p "$OUT_DIR"
MERGED_CFG="$OUT_DIR/merged_serving_config.yaml"
OVERLAY_ENV_SH="$OUT_DIR/overlay_env.sh"
OVERLAY_HOOKS_SH="$OUT_DIR/pre_launch_hooks.sh"
SERVER_LOG="$OUT_DIR/server.log"
SERVER_PID_FILE="$OUT_DIR/server.pid"

# Validate candidate_overlay.yaml inline using Python stdlib + PyYAML (no container-side package import).
"$PYTHON_BIN" - "$BASE_CONFIG" "$OVERLAY_YAML" "$LOCKED_INVARIANTS_JSON" \\
  "$MERGED_CFG" "$OVERLAY_ENV_SH" "$OVERLAY_HOOKS_SH" <<'PERFOPT_OVERLAY_PY'
{inline_overlay_py}
PERFOPT_OVERLAY_PY

# Derive tp/ep/pp from merged_serving_config.yaml when not explicitly passed on CLI,
# so trtllm-serve CLI flags never clobber YAML moe_expert_parallel_size / TP / PP.
if [[ -s "$MERGED_CFG" ]]; then
  read -r _CFG_TP _CFG_EP _CFG_PP < <(
    "$PYTHON_BIN" - "$MERGED_CFG" <<'PERFOPT_PARALLEL_PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8")) or {{}}
if not isinstance(cfg, dict):
    cfg = {{}}
def _pos_int(val):
    return str(int(val)) if isinstance(val, int) and not isinstance(val, bool) and val > 0 else "0"
print(
    _pos_int(cfg.get("tensor_parallel_size")),
    _pos_int(cfg.get("moe_expert_parallel_size")),
    _pos_int(cfg.get("pipeline_parallel_size")),
)
PERFOPT_PARALLEL_PY
  )
  if [[ "$TP_EXPLICIT" -eq 0 && "${{_CFG_TP:-0}}" -gt 0 ]]; then
    TP_SIZE="$_CFG_TP"
  fi
  if [[ "$EP_EXPLICIT" -eq 0 && "${{_CFG_EP:-0}}" -gt 0 ]]; then
    EP_SIZE="$_CFG_EP"
  fi
  if [[ "$PP_EXPLICIT" -eq 0 && "${{_CFG_PP:-0}}" -gt 0 ]]; then
    PP_SIZE="$_CFG_PP"
  fi
fi

if [[ -z "$WORLD_SIZE" ]]; then
  WORLD_SIZE=$(( TP_SIZE * PP_SIZE ))
fi

# shellcheck disable=SC1090
source "$OVERLAY_ENV_SH"
if [[ -s "$OVERLAY_HOOKS_SH" ]]; then
  bash "$OVERLAY_HOOKS_SH"
fi
if [[ "$UNSET_FORCED_AL" -eq 1 ]]; then
  unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS || true
fi

SERVER_PID=""
SERVER_PGID=""
cleanup() {{
  local rc=$?
  trap - EXIT INT TERM
  if [[ -n "$SERVER_PGID" ]]; then
    kill -TERM -- "-$SERVER_PGID" 2>/dev/null || true
    for _ in 1 2 3 4 5; do
      if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        sleep 1
      else
        break
      fi
    done
    kill -KILL -- "-$SERVER_PGID" 2>/dev/null || true
  elif [[ -n "$SERVER_PID" ]]; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    sleep 1
    kill -KILL "$SERVER_PID" 2>/dev/null || true
  fi
  rm -f "$SERVER_PID_FILE"
  exit "$rc"
}}
trap cleanup EXIT INT TERM

SERVE_CMD=(
  trtllm-serve "$MODEL_PATH"
  --host "$HOST"
  --port "$PORT"
  --tp_size "$TP_SIZE"
  --ep_size "$EP_SIZE"
  --pp_size "$PP_SIZE"
  --extra_llm_api_options "$MERGED_CFG"
)
if [[ ${{#EXTRA_SERVE_ARGS[@]}} -gt 0 ]]; then
  SERVE_CMD+=("${{EXTRA_SERVE_ARGS[@]}}")
fi

# Launch server in its own process group so trap cleanup reaps every rank cleanly.
if [[ "$WORLD_SIZE" -le 1 ]]; then
  export TLLM_WORKER_USE_SINGLE_PROCESS="${{TLLM_WORKER_USE_SINGLE_PROCESS:-1}}"
  LAUNCH_CMD=("${{SERVE_CMD[@]}}")
else
  export OMPI_MCA_pml="${{OMPI_MCA_pml:-ob1}}"
  MPIRUN_CMD=(mpirun --allow-run-as-root --oversubscribe)
  if [[ -n "${{MPIRUN_EXTRA_ARGS:-}}" ]]; then
    read -r -a MPIRUN_EXTRA_ARR <<< "$MPIRUN_EXTRA_ARGS"
    if [[ ${{#MPIRUN_EXTRA_ARR[@]}} -gt 0 ]]; then
      MPIRUN_CMD+=("${{MPIRUN_EXTRA_ARR[@]}}")
    fi
  fi
  LAUNCH_CMD=(
    env
    -u SLURM_PROCID -u SLURM_LOCALID -u SLURM_NTASKS -u SLURM_STEP_ID -u SLURM_STEP_NUM_TASKS
    -u MASTER_ADDR -u MASTER_PORT -u RANK -u LOCAL_RANK -u WORLD_SIZE
    PERFOPT_WORLD_SIZE="$WORLD_SIZE"
    PERFOPT_GPUS_PER_NODE="$GPUS_PER_NODE"
    "${{MPIRUN_CMD[@]}}" -n "$WORLD_SIZE"
    bash -c {shlex.quote(rank_cache_shim)} _
    trtllm-llmapi-launch "${{SERVE_CMD[@]}}"
  )
fi

if command -v setsid >/dev/null 2>&1; then
  setsid "${{LAUNCH_CMD[@]}}" >"$SERVER_LOG" 2>&1 &
  SERVER_PID=$!
  SERVER_PGID=$SERVER_PID
else
  set -m
  "${{LAUNCH_CMD[@]}}" >"$SERVER_LOG" 2>&1 &
  SERVER_PID=$!
  SERVER_PGID=$SERVER_PID
fi
echo "$SERVER_PID" >"$SERVER_PID_FILE"

HEALTH_URL="http://127.0.0.1:${{PORT}}/health"
check_health() {{
  if command -v curl >/dev/null 2>&1; then
    curl -sf --max-time 3 "$HEALTH_URL" >/dev/null 2>&1
  else
    "$PYTHON_BIN" -c {shlex.quote(health_py)} "$HEALTH_URL" >/dev/null 2>&1
  fi
}}

if [[ "$NO_WAIT" -eq 0 ]]; then
  START_TS=$(date +%s)
  while true; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "launch_server.sh: server exited prematurely; see $SERVER_LOG" >&2
      exit 1
    fi
    if check_health; then
      echo "ready" >"$OUT_DIR/server.ready"
      break
    fi
    NOW_TS=$(date +%s)
    if (( NOW_TS - START_TS >= READY_TIMEOUT )); then
      echo "launch_server.sh: timed out after ${{READY_TIMEOUT}}s waiting for $HEALTH_URL" >&2
      exit 124
    fi
    sleep 2
  done
fi

if [[ -n "$WAIT_CMD" ]]; then
  bash -c "$WAIT_CMD"
else
  wait "$SERVER_PID"
fi
"""


def render_run_bench_sh(ctx: RunnerTemplateContext) -> str:
    """Render ``run_bench.sh`` using ``container_repo_path`` and deduplicated ``--backend``."""
    hcfg = ctx.harness_config
    default_isl = hcfg.get("isl") or 1024
    default_osl = hcfg.get("osl") or 1024
    default_num_prompts = hcfg.get("num_requests") or 200
    default_duration = hcfg.get("duration_s") or 180
    default_config_file = str(hcfg.get("config_file") or "")
    default_custom_cmd = str(hcfg.get("command") or "")
    default_extra = " ".join(shlex.quote(str(a)) for a in (hcfg.get("extra_args") or ()))
    raw_max_seq_len = ctx.locked_invariants.get("max_seq_len")
    if (
        isinstance(raw_max_seq_len, (int, float))
        and not isinstance(raw_max_seq_len, bool)
        and int(raw_max_seq_len) > 0
    ):
        default_max_seq_len = str(int(raw_max_seq_len))
    elif isinstance(raw_max_seq_len, str) and raw_max_seq_len.strip().isdigit():
        default_max_seq_len = raw_max_seq_len.strip()
    else:
        default_max_seq_len = ""
    settle_check_py = "import sys; sys.exit(0 if float(sys.argv[1]) > 0 else 1)"
    bench_meta_py = (
        "import json, sys, time; from pathlib import Path; "
        "Path(sys.argv[1]).write_text("
        "json.dumps({"
        "'harness': sys.argv[2], 'out_dir': sys.argv[3], "
        "'idle_settle_s': float(sys.argv[4]), 'timestamp': time.time()"
        "}, indent=2, sort_keys=True) + '\\n', encoding='utf-8')"
    )

    return f"""#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Auto-generated by perf_optimize_v2.execution.runner_templates (frozen via adapter_sha1).
set -euo pipefail

PYTHON_BIN="${{PYTHON_BIN:-{ctx.python}}}"
HARNESS={shlex.quote(ctx.harness)}
BASE_URL="http://127.0.0.1:{int(ctx.default_port)}"
MODEL_PATH={shlex.quote(ctx.checkpoint_path)}
OUT_DIR="./bench_out"
CONCURRENCY=""
ISL={int(default_isl)}
OSL={int(default_osl)}
NUM_PROMPTS={int(default_num_prompts)}
DURATION_S={shlex.quote(str(default_duration))}
CONFIG_FILE={shlex.quote(default_config_file)}
AIPERF_CONFIG_FILE="${{AIPERF_CONFIG_FILE:-}}"
AIPERF_CONFIG_EXPLICIT=0
MAX_SEQ_LEN={shlex.quote(default_max_seq_len)}
CUSTOM_CMD={shlex.quote(default_custom_cmd)}
IDLE_SETTLE_S="${{IDLE_SETTLE_S:-{ctx.idle_settle_s:g}}}"
TRTLLM_CONTAINER_REPO="${{TRTLLM_CONTAINER_REPO:-{ctx.container_repo_path}}}"
EXTRA_ARGS=({default_extra})

while [[ $# -gt 0 ]]; do
  case "$1" in
    --harness) HARNESS="$2"; shift 2 ;;
    --base-url) BASE_URL="$2"; shift 2 ;;
    --model) MODEL_PATH="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --concurrency) CONCURRENCY="$2"; shift 2 ;;
    --isl) ISL="$2"; shift 2 ;;
    --osl) OSL="$2"; shift 2 ;;
    --num-prompts) NUM_PROMPTS="$2"; shift 2 ;;
    --duration|--duration-s) DURATION_S="$2"; shift 2 ;;
    --config-file) CONFIG_FILE="$2"; shift 2 ;;
    --aiperf-config) AIPERF_CONFIG_FILE="$2"; AIPERF_CONFIG_EXPLICIT=1; shift 2 ;;
    --idle-settle-s) IDLE_SETTLE_S="$2"; shift 2 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

mkdir -p "$OUT_DIR"

# Idle settle warmup to stabilize GPU clocks and thermals before measuring.
if [[ -n "$IDLE_SETTLE_S" ]] \\
  && "$PYTHON_BIN" -c {shlex.quote(settle_check_py)} "$IDLE_SETTLE_S"; then
  echo "run_bench.sh: settling GPU idle for ${{IDLE_SETTLE_S}}s..."
  sleep "$IDLE_SETTLE_S"
fi

case "$HARNESS" in
  trtllm_bench)
    if [[ -n "${{TRTLLM_BENCH_SERVING_SCRIPT:-}}" ]]; then
      BENCH_SCRIPT="$TRTLLM_BENCH_SERVING_SCRIPT"
    elif [[ -f "$TRTLLM_CONTAINER_REPO/tensorrt_llm/serve/scripts/benchmark_serving.py" ]]; then
      BENCH_SCRIPT="$TRTLLM_CONTAINER_REPO/tensorrt_llm/serve/scripts/benchmark_serving.py"
    else
      BENCH_SCRIPT="$TRTLLM_CONTAINER_REPO/benchmarks/cpp/benchmark_serving.py"
    fi

    HAS_BACKEND=0
    HAS_RANDOM_IDS=0
    HAS_DATASET_PATH=0
    for _arg in "${{EXTRA_ARGS[@]+"${{EXTRA_ARGS[@]}}"}}"; do
      if [[ "$_arg" == "--backend" || "$_arg" == --backend=* ]]; then
        HAS_BACKEND=1
      fi
      if [[ "$_arg" == "--random-ids" ]]; then
        HAS_RANDOM_IDS=1
      fi
      if [[ "$_arg" == "--dataset-path" || "$_arg" == --dataset-path=* ]]; then
        HAS_DATASET_PATH=1
      fi
      if [[ "$_arg" == "--download-path" || "$_arg" == --download-path=* ]]; then
        HAS_DATASET_PATH=1
      fi
    done

    CMD=("$PYTHON_BIN" "$BENCH_SCRIPT")
    if [[ "$HAS_BACKEND" -eq 0 ]]; then
      CMD+=(--backend openai)
    fi
    CMD+=(
      --base-url "$BASE_URL"
      --model "$MODEL_PATH"
      --dataset-name random
      --random-input-len "$ISL"
      --random-output-len "$OSL"
      --num-prompts "$NUM_PROMPTS"
      --save-result
      --result-dir "$OUT_DIR"
      --result-filename "bench_result.json"
    )
    if [[ "$HAS_RANDOM_IDS" -eq 0 && "$HAS_DATASET_PATH" -eq 0 ]]; then
      CMD+=(--random-ids)
    fi
    if [[ -n "$CONCURRENCY" ]]; then
      CMD+=(--max-concurrency "$CONCURRENCY")
    fi
    if [[ ${{#EXTRA_ARGS[@]}} -gt 0 ]]; then
      CMD+=("${{EXTRA_ARGS[@]}}")
    fi
    "${{CMD[@]}}"
    ;;

  aiperf_agentx)
    AIPERF_BIN="${{AIPERF_BIN:-aiperf}}"
    export AIPERF_HTTP_KEEPALIVE_TIMEOUT="${{AIPERF_HTTP_KEEPALIVE_TIMEOUT:-4}}"
    HAS_UI=0
    HAS_SKIP_SPECIAL=0
    HAS_MAX_CTX=0
    HAS_AIPERF_CONFIG=0
    _idx=0
    _n_extra=${{#EXTRA_ARGS[@]}}
    while (( _idx < _n_extra )); do
      _arg="${{EXTRA_ARGS[$_idx]}}"
      if [[ "$_arg" == "--ui" || "$_arg" == --ui=* || "$_arg" == "--ui-type" || "$_arg" == --ui-type=* ]]; then
        HAS_UI=1
      fi
      if [[ "$_arg" == "--max-context-length" || "$_arg" == --max-context-length=* ]]; then
        HAS_MAX_CTX=1
      fi
      if [[ "$_arg" == "--config" || "$_arg" == --config=* || "$_arg" == "-f" || "$_arg" == -f=* ]]; then
        HAS_AIPERF_CONFIG=1
      fi
      if [[ "$_arg" == "--extra-inputs" && $(( _idx + 1 )) -lt _n_extra ]]; then
        if [[ "${{EXTRA_ARGS[$(( _idx + 1 ))]}}" == *skip_special_tokens* ]]; then
          HAS_SKIP_SPECIAL=1
        fi
      elif [[ "$_arg" == --extra-inputs=* && "$_arg" == *skip_special_tokens* ]]; then
        HAS_SKIP_SPECIAL=1
      fi
      _idx=$(( _idx + 1 ))
    done
    CMD=(
      "$AIPERF_BIN" profile
      --url "$BASE_URL"
      --model "$MODEL_PATH"
      --output-artifact-dir "$OUT_DIR"
      --benchmark-duration "$DURATION_S"
    )
    if [[ "$HAS_AIPERF_CONFIG" -eq 0 && -n "$AIPERF_CONFIG_FILE" ]]; then
      if [[ "$AIPERF_CONFIG_EXPLICIT" -eq 1 || -f "$AIPERF_CONFIG_FILE" ]]; then
        CMD+=(--config "$AIPERF_CONFIG_FILE")
      fi
    fi
    if [[ -n "$CONCURRENCY" ]]; then
      CMD+=(--concurrency "$CONCURRENCY")
    fi
    if [[ "$HAS_UI" -eq 0 ]]; then
      CMD+=(--ui simple)
    fi
    if [[ "$HAS_SKIP_SPECIAL" -eq 0 ]]; then
      CMD+=(--extra-inputs skip_special_tokens:false)
    fi
    if [[ "$HAS_MAX_CTX" -eq 0 && -n "$MAX_SEQ_LEN" ]]; then
      CMD+=(--max-context-length "$MAX_SEQ_LEN")
    fi
    if [[ ${{#EXTRA_ARGS[@]}} -gt 0 ]]; then
      CMD+=("${{EXTRA_ARGS[@]}}")
    fi
    "${{CMD[@]}}"
    ;;

  ibc_trtllm|custom_cmd)
    export BENCH_OUT_DIR="$OUT_DIR"
    export BENCH_BASE_URL="$BASE_URL"
    export BENCH_MODEL_PATH="$MODEL_PATH"
    export BENCH_CONCURRENCY="$CONCURRENCY"
    export BENCH_CONFIG_FILE="$CONFIG_FILE"
    if [[ -n "$CUSTOM_CMD" ]]; then
      bash -c "$CUSTOM_CMD"
    elif [[ ${{#EXTRA_ARGS[@]}} -gt 0 ]]; then
      "${{EXTRA_ARGS[@]}}"
    else
      echo "run_bench.sh: harness '$HARNESS' requires a command or extra args" >&2
      exit 2
    fi
    ;;

  *)
    echo "run_bench.sh: unsupported harness '$HARNESS'" >&2
    exit 2
    ;;
esac

"$PYTHON_BIN" -c {shlex.quote(bench_meta_py)} \\
  "$OUT_DIR/bench_meta.json" "$HARNESS" "$OUT_DIR" "$IDLE_SETTLE_S"
"""


def render_run_profile_sh(ctx: RunnerTemplateContext) -> str:
    """Render ``run_profile.sh`` with steady-state ``TLLM_PROFILE_START_STOP`` ``nsys``/``ncu``."""
    return f"""#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Auto-generated by perf_optimize_v2.execution.runner_templates (frozen via adapter_sha1).
set -euo pipefail

TOOL="nsys"
OUT_DIR="./profile_out"
START_STOP="${{TLLM_PROFILE_START_STOP:-{ctx.profile_start_stop}}}"
NSYS_TRACE="${{NSYS_TRACE:-cuda,nvtx,osrt}}"
NCU_SET="full"
NCU_KERNEL=""
EXTRA_TOOL_ARGS=()
TARGET_CMD=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tool) TOOL="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --start-stop) START_STOP="$2"; shift 2 ;;
    --trace) NSYS_TRACE="$2"; shift 2 ;;
    --ncu-set) NCU_SET="$2"; shift 2 ;;
    --ncu-kernel) NCU_KERNEL="$2"; shift 2 ;;
    --tool-arg) EXTRA_TOOL_ARGS+=("$2"); shift 2 ;;
    --) shift; TARGET_CMD=("$@"); break ;;
    *) TARGET_CMD+=("$1"); shift ;;
  esac
done

if [[ ${{#TARGET_CMD[@]}} -eq 0 ]]; then
  echo "run_profile.sh: missing target command after '--'" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"
export TLLM_PROFILE_START_STOP="$START_STOP"
export TLLM_NVTX_DEBUG="${{TLLM_NVTX_DEBUG:-1}}"

case "$TOOL" in
  nsys)
    NSYS_BIN="${{NSYS_BIN:-nsys}}"
    CMD=(
      "$NSYS_BIN" profile
      --trace="$NSYS_TRACE"
      --capture-range=cudaProfilerApi
      --capture-range-end=stop
      --cuda-graph-trace=node
      --sample=none
      --force-overwrite=true
      -o "$OUT_DIR/profile"
    )
    if [[ ${{#EXTRA_TOOL_ARGS[@]}} -gt 0 ]]; then
      CMD+=("${{EXTRA_TOOL_ARGS[@]}}")
    fi
    CMD+=(-- "${{TARGET_CMD[@]}}")
    "${{CMD[@]}}"
    ;;

  ncu)
    NCU_BIN="${{NCU_BIN:-ncu}}"
    CMD=(
      "$NCU_BIN"
      --set "$NCU_SET"
      --target-processes all
      --replay-mode application
      --nvtx
      --force-overwrite
      -o "$OUT_DIR/profile"
    )
    if [[ -n "$NCU_KERNEL" ]]; then
      CMD+=(-k "$NCU_KERNEL")
    fi
    if [[ ${{#EXTRA_TOOL_ARGS[@]}} -gt 0 ]]; then
      CMD+=("${{EXTRA_TOOL_ARGS[@]}}")
    fi
    CMD+=("${{TARGET_CMD[@]}}")
    "${{CMD[@]}}"
    ;;

  *)
    echo "run_profile.sh: unsupported profiler tool '$TOOL' (expected nsys or ncu)" >&2
    exit 2
    ;;
esac
"""


def render_run_accuracy_sh(ctx: RunnerTemplateContext) -> str:
    """Render ``run_accuracy.sh`` with standalone stdlib L1 check and guarded L2 evaluation."""
    extra_suites = ",".join(ctx.l2_extra)
    inline_l1_py = _inline_l1_accuracy_script()
    skipped_meta_py = (
        "import json, sys; from pathlib import Path; "
        "Path(sys.argv[1]).write_text("
        "json.dumps({'skipped_extra_suites': [s for s in sys.argv[2].split(',') if s], "
        "'reason': 'custom extra suites require L2_EXTRA_CMD hook; not passed to lm_eval --tasks'}, "
        "indent=2, sort_keys=True) + '\\n', encoding='utf-8')"
    )

    return f"""#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Auto-generated by perf_optimize_v2.execution.runner_templates (frozen via adapter_sha1).
set -euo pipefail

PYTHON_BIN="${{PYTHON_BIN:-{ctx.python}}}"
MODE="l1"
BASE_URL="http://127.0.0.1:{int(ctx.default_port)}"
MODEL_PATH={shlex.quote(ctx.checkpoint_path)}
OUT_DIR="./accuracy_out"
CONTROL_JSON=""
RECORD_CONTROL=""
SUITE="all"
PROMPTS_FILE=""
TOP_LOGPROBS=5
MAX_TOKENS=1
MAX_MEAN_KL={ctx.l1_logits_kl_max:g}
MAX_P99_KL=0.20
MIN_TOP1_MATCH={ctx.l1_top1_match_min:g}
NO_LOGPROBS_FALLBACK="${{NO_LOGPROBS_FALLBACK:-0}}"
L2_BENCHMARK={shlex.quote(ctx.l2_benchmark)}
L2_DATASET_PATH={shlex.quote(ctx.l2_dataset_path)}
L2_EXTRA_SUITES={shlex.quote(extra_suites)}
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --base-url) BASE_URL="$2"; shift 2 ;;
    --model) MODEL_PATH="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --control) CONTROL_JSON="$2"; shift 2 ;;
    --record-control) RECORD_CONTROL="$2"; shift 2 ;;
    --suite) SUITE="$2"; shift 2 ;;
    --prompts-file) PROMPTS_FILE="$2"; shift 2 ;;
    --top-logprobs) TOP_LOGPROBS="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --max-mean-kl) MAX_MEAN_KL="$2"; shift 2 ;;
    --max-p99-kl) MAX_P99_KL="$2"; shift 2 ;;
    --min-top1-match) MIN_TOP1_MATCH="$2"; shift 2 ;;
    --no-logprobs-fallback) NO_LOGPROBS_FALLBACK=1; shift ;;
    --benchmark) L2_BENCHMARK="$2"; shift 2 ;;
    --dataset-path) L2_DATASET_PATH="$2"; shift 2 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

mkdir -p "$OUT_DIR"

case "$MODE" in
  l1)
    L1_ARGS=(
      --base-url "$BASE_URL"
      --model "$MODEL_PATH"
      --out-dir "$OUT_DIR"
      --suite "$SUITE"
      --top-logprobs "$TOP_LOGPROBS"
      --max-tokens "$MAX_TOKENS"
      --max-mean-kl "$MAX_MEAN_KL"
      --max-p99-kl "$MAX_P99_KL"
      --min-top1-match "$MIN_TOP1_MATCH"
    )
    if [[ -n "$CONTROL_JSON" ]]; then
      L1_ARGS+=(--control "$CONTROL_JSON")
    fi
    if [[ -n "$RECORD_CONTROL" ]]; then
      L1_ARGS+=(--record-control "$RECORD_CONTROL")
    fi
    if [[ -n "$PROMPTS_FILE" ]]; then
      L1_ARGS+=(--prompts-file "$PROMPTS_FILE")
    fi
    if [[ "$NO_LOGPROBS_FALLBACK" == "1" ]]; then
      L1_ARGS+=(--no-logprobs-fallback)
    fi
    if [[ ${{#EXTRA_ARGS[@]}} -gt 0 ]]; then
      L1_ARGS+=("${{EXTRA_ARGS[@]}}")
    fi
    "$PYTHON_BIN" - "${{L1_ARGS[@]}}" <<'PERFOPT_L1_PY'
{inline_l1_py}
PERFOPT_L1_PY
    ;;

  l2)
    if [[ -n "${{TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS:-}}" ]]; then
      echo "run_accuracy.sh: ERROR: TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS is set;" \\
        "restart server with unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS before L2" >&2
      if [[ "${{ALLOW_FORCED_AL_CLIENT_UNSET:-0}}" != "1" ]]; then
        exit 2
      fi
      unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS
    fi
    export ACCURACY_OUT_DIR="$OUT_DIR"
    export ACCURACY_BASE_URL="$BASE_URL"
    export ACCURACY_MODEL_PATH="$MODEL_PATH"
    export ACCURACY_BENCHMARK="$L2_BENCHMARK"
    export ACCURACY_DATASET_PATH="$L2_DATASET_PATH"
    export ACCURACY_EXTRA_SUITES="$L2_EXTRA_SUITES"
    if [[ -n "${{L2_ACCURACY_CMD:-}}" ]]; then
      bash -c "$L2_ACCURACY_CMD"
    else
      L2_MODEL_ARGS="model=${{MODEL_PATH}},base_url=${{BASE_URL}}/v1/completions,tokenized_requests=False"
      L2_MODEL_ARGS+=",num_concurrent=${{LM_EVAL_NUM_CONCURRENT:-32}}"
      CMD=(
        "$PYTHON_BIN" -m lm_eval
        --model local-completions
        --model_args "$L2_MODEL_ARGS"
        --tasks "$L2_BENCHMARK"
        --output_path "$OUT_DIR/l2_accuracy_results.json"
      )
      if [[ ${{#EXTRA_ARGS[@]}} -gt 0 ]]; then
        CMD+=("${{EXTRA_ARGS[@]}}")
      fi
      "${{CMD[@]}}"
      if [[ -n "$L2_EXTRA_SUITES" ]]; then
        if [[ -n "${{L2_EXTRA_CMD:-}}" ]]; then
          bash -c "$L2_EXTRA_CMD"
        else
          echo "run_accuracy.sh: INFO: skipping custom extra suites ($L2_EXTRA_SUITES);" \\
            "set L2_EXTRA_CMD to run them" >&2
          "$PYTHON_BIN" -c {shlex.quote(skipped_meta_py)} \\
            "$OUT_DIR/l2_extra_suites_skipped.json" "$L2_EXTRA_SUITES"
        fi
      fi
    fi
    ;;

  *)
    echo "run_accuracy.sh: unsupported mode '$MODE' (expected l1 or l2)" >&2
    exit 2
    ;;
esac
"""


def render_all_runner_scripts(
    task_spec: Any,
    site_spec: Any = None,
) -> dict[str, str]:
    """Render all four required ``<workspace>/runner/*.sh`` scripts from task + site specs."""
    ctx = build_runner_context(task_spec, site_spec)
    scripts = {
        "launch_server.sh": render_launch_server_sh(ctx),
        "run_bench.sh": render_run_bench_sh(ctx),
        "run_profile.sh": render_run_profile_sh(ctx),
        "run_accuracy.sh": render_run_accuracy_sh(ctx),
    }
    assert tuple(scripts.keys()) == REQUIRED_RUNNER_SCRIPTS
    return scripts


def generate_runner_dir(
    runner_dir: str | Path,
    task_spec: Any,
    site_spec: Any = None,
    *,
    manifest_path: str | Path | None = None,
    adapter_version: int = 1,
    notes: str = "",
) -> RunnerManifest:
    """Render all 4 runner scripts (``0755``), validate, and freeze ``adapter_sha1``."""
    target = Path(runner_dir)
    target.mkdir(parents=True, exist_ok=True)
    rendered = render_all_runner_scripts(task_spec, site_spec)
    for name, content in rendered.items():
        _write_executable_atomic(target / name, content)
    validate_runner_dir(target)
    return bootstrap_runner_manifest(
        target,
        manifest_path=manifest_path,
        adapter_version=adapter_version,
        notes=notes,
    )


__all__ = [
    "RunnerTemplateContext",
    "build_runner_context",
    "generate_runner_dir",
    "render_all_runner_scripts",
    "render_launch_server_sh",
    "render_run_accuracy_sh",
    "render_run_bench_sh",
    "render_run_profile_sh",
]
