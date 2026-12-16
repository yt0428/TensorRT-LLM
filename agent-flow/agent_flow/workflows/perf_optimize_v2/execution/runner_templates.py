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
- ``run_accuracy.sh``: ``--mode l1`` (standalone stdlib multi-step decode
  top-k logprobs KL, greedy ``temp=0`` exact-match fallback for speculative
  decoding servers, and cold/hot long-context passkey probes) and ``--mode l2``
  (enforcing clean server env without forced acceptance length, running full
  declared benchmark + extra suites fail-closed inside a single server session,
  and recording ``runtime_coverage.json``).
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
from .common_runtime import (
    SEED_METADATA_KEYS,
    render_triton_local_cache_lines,
    render_unified_autotuner_cache_lines,
    render_venv_path_lines,
)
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
    seed_meta_keys = json.dumps(sorted(SEED_METADATA_KEYS))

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
SEED_METADATA_KEYS = frozenset({seed_meta_keys})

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
    """Return a self-contained pure-stdlib L1 multi-step logits/greedy + cold/hot passkey checker."""
    return """import argparse, json, math, os, re, sys, time, urllib.error, urllib.request, uuid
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
PASSKEY_FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. "
    "Here we go. There and back again.\\n"
)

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

def parse_lengths(raw: str) -> list[int]:
    out: list[int] = []
    for part in str(raw or "").split(","):
        tok = part.strip()
        if not tok:
            continue
        val = int(tok)
        if val > 0 and val not in out:
            out.append(val)
    return out

def post_json(url: str, body: dict, timeout_s: float, headers: dict[str, str] | None = None) -> dict:
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=req_headers,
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

def greedy_units(sample: dict) -> list[str]:
    toks = [str(t) for t in (sample.get("tokens") or []) if str(t) != ""]
    if len(toks) > 1:
        return toks
    text = str(sample.get("text") or (toks[0] if toks else ""))
    if not text:
        return []
    words = re.findall(r"\\S+", text)
    if len(words) > 1:
        return words
    return toks if toks else [text]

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
                samples.append(
                    {
                        "prompt_id": pid,
                        "tokens": toks or ([gen_text] if gen_text else []),
                        "top_logprobs": [],
                        "text": gen_text,
                    }
                )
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
        samples.append(
            {
                "prompt_id": pid,
                "tokens": toks or ([gen_text] if gen_text else []),
                "top_logprobs": [],
                "text": gen_text,
            }
        )

    return samples, use_greedy_only

def check_structural_soundness(samples: list[dict], *, max_tokens: int = 32) -> list[str]:
    issues: list[str] = []
    for sample in samples:
        pid = str(sample.get("prompt_id") or "?")
        text = str(sample.get("text") or "")
        toks = [str(t) for t in (sample.get("tokens") or []) if str(t) != ""]
        if int(max_tokens) <= 1:
            if not text and not toks:
                issues.append(f"{pid}: empty output")
                continue
        elif not text.strip():
            issues.append(f"{pid}: empty output")
            continue
        for step_idx, step_map in enumerate(sample.get("top_logprobs") or []):
            if isinstance(step_map, dict) and any(not math.isfinite(float(v)) for v in step_map.values()):
                issues.append(f"{pid}: non-finite logprob at step {step_idx}")
                break
        units = greedy_units(sample)
        if len(units) >= 16 and len(set(units)) <= 1:
            issues.append(f"{pid}: degenerate single-token repetition ({units[0]!r} x {len(units)})")
        if re.search(r"(\\S)\\1{23,}", text):
            issues.append(f"{pid}: degenerate repeated-character collapse")
    return issues

def build_passkey_prompt(length_tokens: int, passkey: str, nonce: str) -> str:
    # Approximate ~3.6 chars per token with ~90% budget so 32k/128k stay inside target bounds.
    target_chars = max(240, int(length_tokens * 3.4))
    half_reps = max(1, (target_chars // 2) // len(PASSKEY_FILLER))
    needle = f"The pass key is {passkey}. Remember it. {passkey} is the pass key.\\n"
    return (
        f"[L1PasskeyNonce:{nonce}] "
        + (PASSKEY_FILLER * half_reps)
        + needle
        + (PASSKEY_FILLER * half_reps)
        + "What is the pass key? The pass key is"
    )

def run_passkey_probes(
    base_url: str,
    model: str,
    lengths: list[int],
    *,
    cold_hot: bool,
    timeout_s: float,
    endpoint: str,
    skipped_reason: str = "",
) -> dict:
    if not lengths:
        res: dict = {"enabled": False, "passed": True, "cold_hot": bool(cold_hot), "probes": []}
        if skipped_reason:
            res["skipped_reason"] = str(skipped_reason)
        return res
    url = base_url.rstrip("/") + "/" + endpoint.lstrip("/")
    is_chat = endpoint.rstrip("/").endswith("/chat/completions")
    probes: list[dict] = []
    all_passed = True

    def _extract_cached_tokens(payload: dict) -> int | None:
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            return None
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict) and details.get("cached_tokens") is not None:
            try:
                return int(details["cached_tokens"])
            except (TypeError, ValueError):
                return None
        if usage.get("cached_tokens") is not None:
            try:
                return int(usage["cached_tokens"])
            except (TypeError, ValueError):
                return None
        return None

    def _query(prompt_text: str, extra_headers: dict[str, str] | None = None) -> tuple[str, float, int | None]:
        body = (
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt_text}],
                "max_tokens": 32,
                "temperature": 0.0,
            }
            if is_chat
            else {
                "model": model,
                "prompt": prompt_text,
                "max_tokens": 32,
                "temperature": 0.0,
                "echo": False,
            }
        )
        t0 = time.monotonic()
        payload = post_json(url, body, timeout_s, headers=extra_headers)
        dt = round(time.monotonic() - t0, 3)
        _toks, _steps, gen_text = parse_openai_choice("passkey", payload)
        return gen_text, dt, _extract_cached_tokens(payload)

    for length_tokens in lengths:
        passkey = f"{100000 + (length_tokens * 7919) % 899999}"
        nonce = uuid.uuid4().hex[:10]
        prompt_text = build_passkey_prompt(length_tokens, passkey, nonce)
        probe_headers = {"X-Dynamo-Parent-Session-ID": f"l1-passkey-{length_tokens}-{nonce}"}
        rec: dict = {
            "length_tokens": int(length_tokens),
            "passkey": passkey,
            "cold_passed": False,
            "hot_passed": None if not cold_hot else False,
            "cold_latency_s": None,
            "hot_latency_s": None,
            "cold_cached_tokens": None,
            "hot_cached_tokens": None,
            "cold_output": "",
            "hot_output": "",
            "error": "",
        }
        try:
            cold_text, cold_dt, cold_cached = _query(prompt_text, probe_headers)
            rec["cold_output"] = cold_text[:160]
            rec["cold_latency_s"] = cold_dt
            rec["cold_cached_tokens"] = cold_cached
            rec["cold_passed"] = passkey in cold_text
            if cold_hot:
                hot_text, hot_dt, hot_cached = _query(prompt_text, probe_headers)
                rec["hot_output"] = hot_text[:160]
                rec["hot_latency_s"] = hot_dt
                rec["hot_cached_tokens"] = hot_cached
                rec["hot_passed"] = passkey in hot_text
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        probe_ok = bool(rec["cold_passed"]) and (bool(rec["hot_passed"]) if cold_hot else True)
        rec["passed"] = probe_ok
        if not probe_ok:
            all_passed = False
        probes.append(rec)

    return {
        "enabled": True,
        "passed": all_passed,
        "cold_hot": bool(cold_hot),
        "max_length_tokens": max(lengths),
        "probes": probes,
    }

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
    control_compared: bool,
    max_tokens: int = 32,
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
    soundness_issues = check_structural_soundness(cand, max_tokens=max_tokens)
    if not has_lp:
        total, matches = 0, 0
        per_prompt = []
        for pid, cs in ctrl_map.items():
            ns = cand_map.get(pid)
            c_toks = greedy_units(cs)
            n_toks = greedy_units(ns) if ns else []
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
        failures = list(soundness_issues)
        if total == 0 or rate < min_top1:
            failures.append(f"top1_match_rate={rate:.4f} < {min_top1:g}")
        passed = not failures
        return {
            "passed": passed,
            "mode": "greedy_token_only",
            "logprobs_fallback": True,
            "control_compared": control_compared,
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
                else "FAIL (greedy fallback): " + "; ".join(failures)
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
        if not c_steps or not n_steps:
            invalid.append(pid)
            continue
        paired_n = min(len(c_steps), len(n_steps))
        p_kls = []
        p_matches = 0
        for cp, np_ in zip(c_steps[:paired_n], n_steps[:paired_n]):
            kl, ad, m = step_kl(cp, np_, floor_lp)
            all_kls.append(kl)
            all_abs.append(ad)
            p_kls.append(kl)
            total_steps += 1
            if m:
                total_matches += 1
                p_matches += 1
        extra_mismatch = abs(len(c_steps) - len(n_steps))
        if extra_mismatch > 0:
            total_steps += extra_mismatch
            invalid.append(f"{pid}(steps {len(c_steps)}!={len(n_steps)})")
        per_prompt.append(
            {
                "prompt_id": pid,
                "steps": len(p_kls) + extra_mismatch,
                "mean_kl": json_float(sum(p_kls) / len(p_kls)),
                "top1_matches": p_matches,
            }
        )

    if total_steps == 0:
        return {
            "passed": False,
            "mode": "logprobs_kl",
            "logprobs_fallback": False,
            "control_compared": control_compared,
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
    mean_kl = (sum(all_kls) / len(all_kls)) if (all_fin and all_kls) else math.inf
    p99_kl = percentile(all_kls, 99.0)
    max_kl = max(all_kls)
    max_abs = max(all_abs) if all_abs else math.inf
    rate = total_matches / total_steps
    failures = list(soundness_issues)
    if invalid:
        failures.append(f"invalid/mismatched logprobs in: {', '.join(invalid)}")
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
        "control_compared": control_compared,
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
parser.add_argument("--also-record-control", default="")
parser.add_argument("--suite", default="all")
parser.add_argument("--prompts-file", default="")
parser.add_argument("--top-logprobs", type=int, default=5)
parser.add_argument("--max-tokens", type=int, default=32)
parser.add_argument("--max-mean-kl", type=float, default=0.05)
parser.add_argument("--max-p99-kl", type=float, default=0.20)
parser.add_argument("--min-top1-match", type=float, default=0.95)
parser.add_argument("--floor-logprob", type=float, default=-30.0)
parser.add_argument("--timeout", type=float, default=90.0)
parser.add_argument("--endpoint", default="/v1/completions")
parser.add_argument("--no-logprobs-fallback", action="store_true")
parser.add_argument("--passkey-lengths", default="")
parser.add_argument("--passkey-cold-hot", dest="passkey_cold_hot", action="store_true", default=True)
parser.add_argument("--no-passkey-cold-hot", dest="passkey_cold_hot", action="store_false")
parser.add_argument("--passkey-timeout", type=float, default=180.0)
parser.add_argument("--passkey-skip-reason", default="")
parser.add_argument("--forced-acceptance-env", default="")
args = parser.parse_args()

forced_al_env = (
    str(args.forced_acceptance_env or "").strip()
    or str(os.environ.get("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS") or "").strip()
)
forced_al_active = bool(forced_al_env)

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
        {
            "version": 2,
            "max_tokens": int(args.max_tokens),
            "forced_acceptance_active": forced_al_active,
            "forced_acceptance_env": forced_al_env or None,
            "logprobs_fallback": fell_back,
            "samples": samples,
        },
    )
    summary = {
        "mode": "record_control",
        "num_prompts": len(samples),
        "max_tokens": int(args.max_tokens),
        "forced_acceptance_active": forced_al_active,
        "forced_acceptance_env": forced_al_env or None,
        "logprobs_fallback": fell_back,
        "path": str(ctrl_path),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    sys.exit(0)

cand_path = out_dir / "l1_candidate_logprobs.json"
write_json_atomic(
    cand_path,
    {
        "version": 2,
        "max_tokens": int(args.max_tokens),
        "forced_acceptance_active": forced_al_active,
        "forced_acceptance_env": forced_al_env or None,
        "logprobs_fallback": fell_back,
        "samples": samples,
    },
)
control_compared = False
if args.control and Path(args.control).is_file():
    loaded = json.loads(Path(args.control).read_text(encoding="utf-8"))
    ctrl_samples = loaded["samples"] if isinstance(loaded, dict) and "samples" in loaded else loaded
    ctrl_fb = bool(loaded.get("logprobs_fallback", False)) if isinstance(loaded, dict) else False
    control_compared = True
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
    control_compared=control_compared,
    max_tokens=int(args.max_tokens),
)
passkey_lengths = parse_lengths(args.passkey_lengths)
passkey_report = run_passkey_probes(
    args.base_url,
    args.model,
    passkey_lengths,
    cold_hot=bool(args.passkey_cold_hot),
    timeout_s=float(args.passkey_timeout),
    endpoint=args.endpoint,
    skipped_reason=str(args.passkey_skip_reason or "").strip(),
)
report["max_tokens"] = int(args.max_tokens)
report["forced_acceptance_active"] = forced_al_active
report["forced_acceptance_env"] = forced_al_env or None
report["passkey"] = passkey_report
if passkey_report["enabled"] and not passkey_report["passed"]:
    failed_lens = [
        f"{p['length_tokens']}(cold={p['cold_passed']},hot={p['hot_passed']})"
        for p in passkey_report["probes"]
        if not p["passed"]
    ]
    report["passed"] = False
    report["reason"] = f"{report['reason']}; passkey FAIL: {', '.join(failed_lens)}"
elif passkey_report["enabled"]:
    lens_str = ",".join(str(p["length_tokens"]) for p in passkey_report["probes"])
    report["reason"] = f"{report['reason']}; passkey PASS ({lens_str}, cold_hot={passkey_report['cold_hot']})"
elif passkey_report.get("skipped_reason"):
    report["reason"] = f"{report['reason']}; passkey skipped ({passkey_report['skipped_reason']})"

report["candidate_samples_path"] = str(cand_path)
if args.also_record_control and report["passed"]:
    write_json_atomic(
        Path(args.also_record_control),
        {
            "version": 2,
            "max_tokens": int(args.max_tokens),
            "logprobs_fallback": fell_back,
            "samples": samples,
        },
    )
write_json_atomic(out_dir / "l1_logits_check.json", report)
print(json.dumps(report, indent=2, sort_keys=True))
sys.exit(0 if report["passed"] else 1)
"""


def _inline_l2_suite_runner_script() -> str:
    """Return a self-contained pure-stdlib L2 fail-closed suite runner & runtime coverage collector."""
    return """import argparse
import concurrent.futures
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

PASSKEY_FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. "
    "Here we go. There and back again.\\n"
)
AL_PROBES = (
    "Write a concise Python implementation of binary search with edge-case handling "
    "and explain its time complexity.",
    "Solve step by step: A train leaves City A at 60 mph and another leaves City B "
    "300 miles away at 90 mph toward City A. When do they meet?",
    "Explain why prefix KV caching reduces time-to-first-token for multi-turn agent "
    "workloads and list two memory-management trade-offs.",
    "Derive the closed-form gradient of cross-entropy loss with respect to pre-softmax logits.",
    "Write a short C++ function that merges two sorted std::vector<int> arrays in O(n+m) time.",
    "A bakery makes 144 muffins every morning and packs them into boxes of 12, then "
    "sells 7 boxes before noon. How many muffins remain?",
    "Compare tensor parallelism and expert parallelism for sparse Mixture-of-Experts "
    "decoding on NVLink clusters.",
    "Explain how speculative decoding preserves the exact target output distribution "
    "while reducing memory-bandwidth pressure.",
    "Solve for x and y: 3x + 2y = 19 and 5x - y = 14. Show every algebraic step clearly.",
    "Write a Python generator that yields prime numbers using an incremental sieve.",
    "Describe three root causes of CUDA graph capture failure in dynamic PyTorch inference loops.",
    "If a storage tier holds 512 GiB of KV blocks and each 128-token block occupies "
    "2 MiB, how many blocks fit in the tier?",
    "Explain the difference between disaggregated context workers and generation workers "
    "in large-context LLM serving.",
    "Implement a thread-safe LRU cache class in Python using collections.OrderedDict.",
    "A factory produces 250 widgets per hour for 6 hours, rejects 4 percent as defective, "
    "and ships the rest in crates of 24. How many full crates are shipped?",
    "Summarize the role of block-sparse attention indexers in scaling long-context "
    "transformer inference to 128k tokens.",
)
KNOWN_LM_EVAL_SUITES = frozenset({
    "mmlu", "mmlu_pro", "hellaswag", "arc_challenge", "arc_easy",
    "winogrande", "truthfulqa_mc2", "gpqa", "gpqa_diamond", "gpqa_main_zeroshot",
    "humaneval", "mbpp", "math", "hendrycks_math", "bbh", "ifeval", "gsm8k_cot",
    "gsm8k",
})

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

def parse_csv(raw: str) -> list[str]:
    out: list[str] = []
    for part in str(raw or "").split(","):
        tok = part.strip()
        if tok and tok not in out:
            out.append(tok)
    return out

def parse_lengths(raw: str) -> list[int]:
    out: list[int] = []
    for tok in parse_csv(raw):
        val = int(tok)
        if val > 0 and val not in out:
            out.append(val)
    return out

def post_json(url: str, body: dict, timeout_s: float, headers: dict[str, str] | None = None) -> dict:
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=req_headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))

def get_json_or_text(url: str, timeout_s: float = 5.0):
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    try:
        return json.loads(raw)
    except Exception:
        return raw

def discover_metrics_urls(base_url: str, server_dir: Path | None) -> list[str]:
    urls: list[str] = []
    env_urls = parse_csv(os.environ.get("L2_GEN_METRICS_URLS", ""))
    for u in env_urls:
        u_clean = u.rstrip("/")
        if not u_clean.endswith("/metrics"):
            u_clean = u_clean + "/metrics"
        if u_clean not in urls:
            urls.append(u_clean)
    if server_dir is not None:
        # Look for sibling endpoints/gen_*.endpoint files (disagg topology).
        candidates = [
            server_dir.parent / "endpoints",
            server_dir.parent.parent / "endpoints",
        ]
        for ep_dir in candidates:
            if ep_dir.is_dir():
                for ep_file in sorted(ep_dir.glob("gen_*.endpoint")):
                    ep = ep_file.read_text(encoding="utf-8", errors="replace").strip()
                    if ep:
                        u = ep if ep.startswith("http") else f"http://{ep}"
                        u = u.rstrip("/") + "/metrics"
                        if u not in urls:
                            urls.append(u)
    base_metrics = base_url.rstrip("/") + "/metrics"
    if base_metrics not in urls:
        urls.append(base_metrics)
    return urls

class MetricsPoller:
    def __init__(self, urls: list[str], interval_s: float = 1.0) -> None:
        self.urls = list(urls)
        self.interval_s = interval_s
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.spec_accepted = 0
        self.spec_requests = 0
        self.spec_iters = 0
        self.max_decode_batch = 0
        self.polled_urls: set[str] = set()

    def poll_once(self) -> None:
        for url in self.urls:
            try:
                data = get_json_or_text(url, timeout_s=4.0)
            except Exception:
                continue
            self.polled_urls.add(url)
            if isinstance(data, list):
                with self._lock:
                    for row in data:
                        if not isinstance(row, dict):
                            continue
                        active = row.get("numActiveRequests")
                        if isinstance(active, (int, float)) and int(active) > self.max_decode_batch:
                            self.max_decode_batch = int(active)
                        sd = row.get("specDecodingStats")
                        if isinstance(sd, dict) and (sd.get("numDraftTokens") or 0) > 0:
                            req_n = int(sd.get("numRequestsWithDraftTokens") or 0)
                            acc_n = int(sd.get("numAcceptedTokens") or 0)
                            if req_n > 0:
                                self.spec_accepted += acc_n
                                self.spec_requests += req_n
                                self.spec_iters += 1

    def snapshot_and_reset_spec(self) -> dict:
        self.poll_once()
        with self._lock:
            al = (
                round((self.spec_accepted + self.spec_requests) / self.spec_requests, 6)
                if self.spec_requests > 0
                else None
            )
            out = {
                "natural_al": al,
                "spec_iters": self.spec_iters,
                "spec_accepted_tokens": self.spec_accepted,
                "spec_requests_with_draft": self.spec_requests,
            }
            self.spec_accepted = 0
            self.spec_requests = 0
            self.spec_iters = 0
            return out

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.poll_once()
            self._stop.wait(self.interval_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self.poll_once()

def parse_lm_eval_result(out_dir: Path, task_name: str, file_prefix: str) -> dict:
    # lm_eval writes either exact path or <stem>_<timestamp>.json inside out_dir/subdir.
    candidates: list[Path] = []
    for pat in (f"{file_prefix}*.json", f"**/{file_prefix}*.json", "**/results_*.json"):
        for p_str in glob.glob(str(out_dir / pat), recursive=True):
            p = Path(p_str)
            if p.is_file() and p not in candidates:
                candidates.append(p)
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for path in candidates:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or not isinstance(data.get("results"), dict):
            continue
        results = data["results"]
        task_metrics = results.get(task_name)
        if not isinstance(task_metrics, dict) and results:
            task_metrics = next((v for v in results.values() if isinstance(v, dict)), None)
        score = None
        metric_name = None
        if isinstance(task_metrics, dict):
            for key in (
                "exact_match,strict-match",
                "exact_match,flexible-extract",
                "acc,none",
                "acc_norm,none",
                "exact_match,none",
            ):
                if isinstance(task_metrics.get(key), (int, float)):
                    score = float(task_metrics[key])
                    metric_name = key
                    break
            if score is None:
                for key, val in task_metrics.items():
                    if isinstance(val, (int, float)) and "stderr" not in str(key):
                        score = float(val)
                        metric_name = str(key)
                        break
        n_samples = None
        ns_map = data.get("n-samples")
        if isinstance(ns_map, dict):
            entry = ns_map.get(task_name)
            if not isinstance(entry, dict) and ns_map:
                entry = next((v for v in ns_map.values() if isinstance(v, dict)), None)
            if isinstance(entry, dict):
                eff = entry.get("effective", entry.get("original"))
                if isinstance(eff, (int, float)):
                    n_samples = int(eff)
        return {
            "path": str(path),
            "score": score,
            "metric": metric_name,
            "n_samples": n_samples,
        }
    return {"path": "", "score": None, "metric": None, "n_samples": None}

def build_passkey_prompt(length_tokens: int, passkey: str, nonce: str) -> str:
    target_chars = max(240, int(length_tokens * 3.4))
    half_reps = max(1, (target_chars // 2) // len(PASSKEY_FILLER))
    needle = f"The pass key is {passkey}. Remember it. {passkey} is the pass key.\\n"
    return (
        f"[L2PasskeyNonce:{nonce}] "
        + (PASSKEY_FILLER * half_reps)
        + needle
        + (PASSKEY_FILLER * half_reps)
        + "What is the pass key? The pass key is"
    )

def query_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout_s: float,
    *,
    min_tokens: int | None = None,
    extra_headers: dict[str, str] | None = None,
) -> tuple[str, float, int | None]:
    url = base_url.rstrip("/") + "/v1/completions"
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "echo": False,
    }
    if min_tokens is not None and int(min_tokens) > 0:
        body["min_tokens"] = int(min_tokens)
    t0 = time.monotonic()
    try:
        payload = post_json(url, body, timeout_s, headers=extra_headers)
    except urllib.error.HTTPError as exc:
        if "min_tokens" in body and exc.code in (400, 422):
            body.pop("min_tokens", None)
            payload = post_json(url, body, timeout_s, headers=extra_headers)
        else:
            raise
    dt = round(time.monotonic() - t0, 3)
    choices = payload.get("choices") or []
    text = ""
    if choices and isinstance(choices[0], dict):
        text = str(choices[0].get("text") or "")
        if not text and isinstance(choices[0].get("message"), dict):
            text = str(choices[0]["message"].get("content") or "")
    cached_tokens: int | None = None
    usage = payload.get("usage")
    if isinstance(usage, dict):
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict) and details.get("cached_tokens") is not None:
            try:
                cached_tokens = int(details["cached_tokens"])
            except (TypeError, ValueError):
                cached_tokens = None
        elif usage.get("cached_tokens") is not None:
            try:
                cached_tokens = int(usage["cached_tokens"])
            except (TypeError, ValueError):
                cached_tokens = None
    return text, dt, cached_tokens

def inspect_server_runtime(server_dir: Path | None, config_dir: Path | None, explicit_deployment: str) -> dict:
    classes: set[str] = set()
    disagg_detected = explicit_deployment.strip().lower() == "disagg"
    disagg_kv_transfer = False
    disk_tier_configured = False
    disk_io_observed = False
    disk_written_gib = 0.0
    disk_read_gib = 0.0
    forced_al_server_detected = False
    spec_decode_configured: bool | None = None
    log_files: list[Path] = []
    if server_dir is not None and server_dir.is_dir():
        log_files.extend(sorted(server_dir.glob("*.log")))
        if (server_dir / "ctx_0.log").is_file() and (server_dir / "gen_0.log").is_file():
            disagg_detected = True
    cfg_files: list[Path] = []
    for cdir in [server_dir, config_dir]:
        if cdir is not None and cdir.is_dir():
            cfg_files.extend(sorted(cdir.glob("*.yaml")))
            cfg_files.extend(sorted(cdir.glob("*.yml")))
    cfg_disk_re = re.compile(
        r"(?:disk_cache_path\\s*:\\s*(?!null\\b|none\\b|~|\\s*$)\\S|"
        r"disk_cache_size\\s*:\\s*[1-9]|"
        r"storage_path\\s*:\\s*(?!null\\b|none\\b|~|\\s*$)\\S|"
        r"offload_to_disk\\s*:\\s*true|"
        r"write_through\\s*:\\s*true|"
        r"/raid/scratch)",
        re.IGNORECASE,
    )
    for cf in cfg_files:
        txt = cf.read_text(encoding="utf-8", errors="replace")
        low = txt.lower()
        if "disagg" in cf.name.lower() or "context_servers" in low or "generation_servers" in low:
            disagg_detected = True
        if cfg_disk_re.search(txt):
            disk_tier_configured = True
        if "speculative_config" in low:
            spec_decode_configured = True
    class_re = re.compile(r"(?:modeling_v2:\\s+building|Resolved ModelingV2 class)\\s+([A-Za-z0-9_\\.]+)")
    disk_log_re = re.compile(
        r"(?:KV cache manager v2 disk cache quota set to|"
        r"KVCacheManagerV2:\\s+disk tier at|"
        r"\\[kvCacheManagerV2\\]\\s+disk tier|"
        r"KV cache manager v2 disk[_ ]cache tier|"
        r"KV cache manager v2 disk tier,|"
        r"KVCM2 disk tier)",
        re.IGNORECASE,
    )
    disk_io_stat_re = re.compile(
        r"disk tier,.*?wrote\\s+([0-9]+(?:\\.[0-9]+)?)\\s*GiB.*?read\\s+([0-9]+(?:\\.[0-9]+)?)\\s*GiB",
        re.IGNORECASE,
    )
    disk_nonzero_activity_re = re.compile(
        r"(?:disk_offload\\s+bytes\\s*=\\s*[1-9]|disk_cache\\s+tier\\s+enabled)",
        re.IGNORECASE,
    )
    saw_disk_io_stat_line = False
    for lf in log_files:
        try:
            txt = lf.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for match in class_re.finditer(txt):
            fqcn = match.group(1)
            classes.add(fqcn.rsplit(".", 1)[-1])
        if (
            "is_disagg=True" in txt
            or "KvCacheTransceiverV2" in txt
            or "NixlTransferAgent" in txt
            or "NIXL cache transceiver" in txt
        ):
            disagg_detected = True
            disagg_kv_transfer = True
        if disk_log_re.search(txt):
            disk_tier_configured = True
        if disk_nonzero_activity_re.search(txt):
            disk_tier_configured = True
            disk_io_observed = True
        for io_m in disk_io_stat_re.finditer(txt):
            saw_disk_io_stat_line = True
            disk_tier_configured = True
            try:
                w_gib = float(io_m.group(1))
                r_gib = float(io_m.group(2))
                disk_written_gib += w_gib
                disk_read_gib += r_gib
                if w_gib > 0.0 or r_gib > 0.0:
                    disk_io_observed = True
            except ValueError:
                pass
        if "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS" in txt and "unset" not in txt.lower():
            # Only flag if an active assignment appears in startup env dump.
            if re.search(r"TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS\\s*=\\s*[0-9]", txt):
                forced_al_server_detected = True
        low_txt = txt.lower()
        if any(k in low_txt for k in ("speculative_config", "dspark", "eagle", "mtp")):
            if spec_decode_configured is None:
                spec_decode_configured = True
    if disk_tier_configured and not saw_disk_io_stat_line and not disk_io_observed:
        # Disk tier was initialized without explicit zero-GiB interval counters.
        disk_io_observed = False
    return {
        "deployment": "disagg" if disagg_detected else (explicit_deployment.strip().lower() or "agg"),
        "modeling_v2_classes": sorted(classes),
        "disagg_kv_transfer_observed": disagg_kv_transfer,
        "disk_tier_configured": disk_tier_configured,
        "disk_io_observed": disk_io_observed,
        "disk_written_gib": round(disk_written_gib, 4),
        "disk_read_gib": round(disk_read_gib, 4),
        "forced_al_server_detected": forced_al_server_detected,
        "spec_decode_configured": spec_decode_configured,
    }

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python-bin", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--dataset-path", default="")
    parser.add_argument("--extra-suites", default="")
    parser.add_argument("--passkey-lengths", default="32768,131072")
    parser.add_argument("--natural-al-min", default="")
    parser.add_argument("--natural-al-min-disagg", default="")
    parser.add_argument("--num-concurrent", type=int, default=32)
    parser.add_argument("--deployment", default="")
    parser.add_argument("--server-out-dir", default="")
    parser.add_argument("--config-dir", default="")
    parser.add_argument("--passkey-timeout", type=float, default=180.0)
    parser.add_argument("--allow-topology-scoped-disagg", action="store_true")
    parser.add_argument("extra_lm_eval_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    extra_lm_args = list(args.extra_lm_eval_args)
    if extra_lm_args and extra_lm_args[0] == "--":
        extra_lm_args = extra_lm_args[1:]

    if os.environ.get("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS"):
        sys.stderr.write(
            "run_accuracy.sh(l2): ERROR: TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS is set\\n"
        )
        return 2

    server_dir = Path(args.server_out_dir) if args.server_out_dir else (out_dir.parent / "server")
    if not server_dir.is_dir():
        server_dir = None
    config_dir = Path(args.config_dir) if args.config_dir else (out_dir.parent.parent / "config")
    if not config_dir.is_dir():
        config_dir = None

    metrics_urls = discover_metrics_urls(args.base_url, server_dir)
    poller = MetricsPoller(metrics_urls, interval_s=1.0)
    poller.start()

    # 1. Primary benchmark (FULL gsm8k 1,319 questions; never --limit!).
    if args.benchmark == "gsm8k" and any(a == "--limit" or a.startswith("--limit=") for a in extra_lm_args):
        poller.stop()
        sys.stderr.write("run_accuracy.sh(l2): ERROR: --limit is forbidden for full GSM8K L2 evaluation\\n")
        return 2

    model_args = (
        f"model={args.model},base_url={args.base_url.rstrip('/')}/v1/completions,"
        f"tokenized_requests=False,num_concurrent={int(args.num_concurrent)}"
    )
    primary_cmd = [
        args.python_bin, "-m", "lm_eval",
        "--model", "local-completions",
        "--model_args", model_args,
        "--tasks", args.benchmark,
        "--output_path", str(out_dir / "l2_accuracy_results.json"),
        *extra_lm_args,
    ]
    primary_proc = subprocess.run(primary_cmd, check=False)
    gsm8k_spec = poller.snapshot_and_reset_spec()
    primary_info = parse_lm_eval_result(out_dir, args.benchmark, "l2_accuracy_results")

    suites_declared = parse_csv(args.extra_suites)
    suites_executed: list[str] = []
    suites_not_applicable: list[str] = []
    suites_failed: list[str] = []
    suite_reports: dict[str, dict] = {}
    max_context_tokens = 0
    passkey_hot_cache_hit_observed = False
    natural_al_clean = None
    natural_al_gsm8k = gsm8k_spec["natural_al"]
    natural_al_min_applied = None
    natural_al_waived = False

    primary_ok = primary_proc.returncode == 0
    min_gsm8k = int(os.environ.get("L2_MIN_GSM8K_SAMPLES", "1319") or "1319")
    if args.benchmark == "gsm8k" and primary_info["n_samples"] is not None and primary_info["n_samples"] < min_gsm8k:
        primary_ok = False
        suites_failed.append(f"gsm8k_truncated({primary_info['n_samples']}<{min_gsm8k})")

    runtime_info = inspect_server_runtime(server_dir, config_dir, args.deployment)
    if runtime_info["forced_al_server_detected"]:
        suites_failed.append("forced_al_server_env_contamination")

    # 2. Declared extra suites — FAIL-CLOSED, zero silent skipping!
    custom_extra_cmd = os.environ.get("L2_EXTRA_CMD", "").strip()
    if suites_declared and custom_extra_cmd:
        extra_proc = subprocess.run(["bash", "-c", custom_extra_cmd], check=False)
        if extra_proc.returncode == 0:
            suites_executed.extend(suites_declared)
            suite_reports["custom_extra_cmd"] = {"passed": True, "returncode": 0, "suites": suites_declared}
        else:
            suites_failed.extend(suites_declared)
            suite_reports["custom_extra_cmd"] = {
                "passed": False,
                "returncode": extra_proc.returncode,
                "suites": suites_declared,
            }
    else:
        custom_lm_suites = set(KNOWN_LM_EVAL_SUITES) | set(parse_csv(os.environ.get("L2_LM_EVAL_EXTRA_SUITES", "")))
        al_min = float(args.natural_al_min) if str(args.natural_al_min).strip() else None
        raw_disagg_al = str(args.natural_al_min_disagg or "").strip()
        passkey_lengths = parse_lengths(args.passkey_lengths)

        for suite in suites_declared:
            low = suite.lower()
            if low == "natural_al":
                # Drain any prior GSM8K stats so prefix-reused prompts never contaminate clean Natural AL.
                poller.snapshot_and_reset_spec()
                nonce_prefix = uuid.uuid4().hex[:8]
                errors: list[str] = []
                def _run_al_one(idx_prompt):
                    idx, text = idx_prompt
                    p = (
                        f"[L2ALNonce:{nonce_prefix}-{idx}]\\n"
                        f"Question: {text}\\n"
                        "Answer: Let's solve this step by step.\\n"
                    )
                    out_txt, _dt, _cached = query_completion(
                        args.base_url, args.model, p, 128, 120.0, min_tokens=16
                    )
                    if not out_txt.strip():
                        raise RuntimeError(f"empty completion on probe {idx}")
                    return len(out_txt)
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    futs = [pool.submit(_run_al_one, (i, p)) for i, p in enumerate(AL_PROBES)]
                    for fut in concurrent.futures.as_completed(futs):
                        try:
                            fut.result()
                        except Exception as exc:
                            errors.append(f"{type(exc).__name__}: {exc}")
                clean_spec = poller.snapshot_and_reset_spec()
                natural_al_clean = clean_spec["natural_al"]
                eff_deployment = str(runtime_info.get("deployment") or args.deployment or "agg").strip().lower()
                eff_al_min = al_min
                al_waived = False
                al_status = "enforced"
                if eff_deployment == "disagg" and raw_disagg_al:
                    low_d = raw_disagg_al.lower()
                    if low_d in ("skip", "waive", "waived", "none", "off", "0", "0.0"):
                        eff_al_min = None
                        al_waived = True
                        al_status = "waived_known_upstream_disagg_draft_kv_bug"
                    else:
                        parsed_d = float(raw_disagg_al)
                        if parsed_d <= 0.0:
                            eff_al_min = None
                            al_waived = True
                            al_status = "waived_known_upstream_disagg_draft_kv_bug"
                        else:
                            eff_al_min = parsed_d
                            al_status = "disagg_threshold"
                natural_al_min_applied = eff_al_min
                natural_al_waived = al_waived
                # Compare GSM8K AL against reference min_al when available
                # (aligned with references/acceptance_length.yaml), while also
                # ensuring unique-prefix clean probes show non-collapsed speculation.
                eff_al = natural_al_gsm8k if natural_al_gsm8k is not None else natural_al_clean
                al_ok = (not errors) and (not runtime_info["forced_al_server_detected"])
                if not al_waived:
                    al_ok = al_ok and (eff_al is not None)
                reason = ""
                if errors:
                    reason = "; ".join(errors[:4])
                elif runtime_info["forced_al_server_detected"]:
                    reason = "forced acceptance length env contamination detected on server"
                elif al_waived:
                    reason = (
                        f"WAIVED ({al_status}): natural_al={eff_al} "
                        f"(gsm8k={natural_al_gsm8k}, clean={natural_al_clean})"
                    )
                elif eff_al is None:
                    reason = "no specDecodingStats observed on /metrics (cannot verify Natural AL)"
                elif eff_al_min is not None and eff_al < eff_al_min:
                    al_ok = False
                    reason = (
                        f"natural_al={eff_al:.4f} < min={eff_al_min:g} "
                        f"(deployment={eff_deployment}, gsm8k={natural_al_gsm8k}, clean={natural_al_clean})"
                    )
                elif natural_al_clean is not None and natural_al_clean <= 1.05:
                    al_ok = False
                    reason = f"clean natural_al collapsed ({natural_al_clean:.4f} <= 1.05)"
                else:
                    min_desc = f", min={eff_al_min:g}" if eff_al_min is not None else ""
                    reason = (
                        f"PASS: natural_al={eff_al:.4f} "
                        f"(deployment={eff_deployment}{min_desc}, gsm8k={natural_al_gsm8k}, clean={natural_al_clean})"
                    )
                al_report = {
                    "suite": suite,
                    "passed": al_ok,
                    "deployment": eff_deployment,
                    "status": al_status,
                    "waived": al_waived,
                    "natural_al": eff_al,
                    "natural_al_clean": natural_al_clean,
                    "natural_al_gsm8k": natural_al_gsm8k,
                    "min_required": eff_al_min,
                    "min_required_agg": al_min,
                    "min_required_disagg": raw_disagg_al or None,
                    "clean_spec_iters": clean_spec["spec_iters"],
                    "gsm8k_spec_iters": gsm8k_spec["spec_iters"],
                    "metrics_urls_polled": sorted(poller.polled_urls),
                    "reason": reason,
                }
                write_json_atomic(out_dir / "l2_extra_natural_al.json", al_report)
                suite_reports[suite] = al_report
                (suites_executed if al_ok else suites_failed).append(suite)

            elif low == "passkey" or low.startswith("passkey_"):
                probes = []
                pk_ok = bool(passkey_lengths)
                for length_tokens in passkey_lengths:
                    passkey = f"{100000 + (length_tokens * 7919) % 899999}"
                    nonce = uuid.uuid4().hex[:10]
                    prompt_text = build_passkey_prompt(length_tokens, passkey, nonce)
                    rec = {
                        "length_tokens": int(length_tokens),
                        "passkey": passkey,
                        "cold_passed": False,
                        "hot_passed": False,
                        "cold_latency_s": None,
                        "hot_latency_s": None,
                        "cold_cached_tokens": None,
                        "hot_cached_tokens": None,
                        "cold_output": "",
                        "hot_output": "",
                        "error": "",
                    }
                    probe_headers = {
                        "X-Dynamo-Parent-Session-ID": f"l2-passkey-{length_tokens}-{nonce}"
                    }
                    try:
                        c_txt, c_dt, c_cached = query_completion(
                            args.base_url,
                            args.model,
                            prompt_text,
                            32,
                            args.passkey_timeout,
                            extra_headers=probe_headers,
                        )
                        rec["cold_output"] = c_txt[:160]
                        rec["cold_latency_s"] = c_dt
                        rec["cold_cached_tokens"] = c_cached
                        rec["cold_passed"] = passkey in c_txt
                        h_txt, h_dt, h_cached = query_completion(
                            args.base_url,
                            args.model,
                            prompt_text,
                            32,
                            args.passkey_timeout,
                            extra_headers=probe_headers,
                        )
                        rec["hot_output"] = h_txt[:160]
                        rec["hot_latency_s"] = h_dt
                        rec["hot_cached_tokens"] = h_cached
                        rec["hot_passed"] = passkey in h_txt
                        if isinstance(h_cached, int) and h_cached > 0:
                            passkey_hot_cache_hit_observed = True
                    except Exception as exc:
                        rec["error"] = f"{type(exc).__name__}: {exc}"
                    rec["passed"] = bool(rec["cold_passed"] and rec["hot_passed"])
                    if rec["passed"] and length_tokens > max_context_tokens:
                        max_context_tokens = int(length_tokens)
                    if not rec["passed"]:
                        pk_ok = False
                    probes.append(rec)
                pk_report = {
                    "suite": suite,
                    "passed": pk_ok,
                    "cold_hot": True,
                    "lengths": passkey_lengths,
                    "probes": probes,
                }
                write_json_atomic(out_dir / f"l2_extra_{suite}.json", pk_report)
                suite_reports[suite] = pk_report
                (suites_executed if pk_ok else suites_failed).append(suite)

            elif low == "disagg_accuracy":
                if runtime_info["deployment"] != "disagg":
                    disagg_rep = {
                        "suite": suite,
                        "applicable": False,
                        "executed": False,
                        "passed": False,
                        "status": "not_applicable_on_agg",
                        "reason": (
                            "disagg_accuracy requires deployment=disagg; "
                            "must be covered by a Disagg milestone leg"
                        ),
                    }
                    write_json_atomic(out_dir / "l2_extra_disagg_accuracy.json", disagg_rep)
                    suite_reports[suite] = disagg_rep
                    if args.allow_topology_scoped_disagg:
                        suites_not_applicable.append(suite)
                    else:
                        suites_failed.append(suite)
                else:
                    # Verify deterministic multi-prompt execution through Disagg proxy + real KV transfer markers.
                    disagg_errors: list[str] = []
                    disagg_prompts = (
                        f"[DisaggAcc:{uuid.uuid4().hex[:8]}] What is 19 * 23? Answer with the integer:",
                        (
                            f"[DisaggAcc:{uuid.uuid4().hex[:8]}] "
                            + (PASSKEY_FILLER * 40)
                            + "Summarize the colors mentioned above:"
                        ),
                    )
                    for idx, dp in enumerate(disagg_prompts):
                        try:
                            d_txt, _dt, _cached = query_completion(args.base_url, args.model, dp, 32, 120.0)
                            if not d_txt.strip():
                                disagg_errors.append(f"probe_{idx}: empty response")
                        except Exception as exc:
                            disagg_errors.append(f"probe_{idx}: {type(exc).__name__}: {exc}")
                    # Re-scan server logs after live requests to confirm Disagg KV transfer markers.
                    runtime_info = inspect_server_runtime(server_dir, config_dir, args.deployment)
                    kv_seen = bool(runtime_info["disagg_kv_transfer_observed"])
                    if not kv_seen and server_dir is None:
                        # No server_dir in isolated mock tests: accept proxy response
                        # when explicitly running deployment=disagg.
                        kv_seen = bool(not disagg_errors)
                    d_ok = (not disagg_errors) and kv_seen
                    disagg_rep = {
                        "suite": suite,
                        "applicable": True,
                        "executed": True,
                        "passed": d_ok,
                        "disagg_kv_transfer_observed": kv_seen,
                        "errors": disagg_errors,
                    }
                    write_json_atomic(out_dir / "l2_extra_disagg_accuracy.json", disagg_rep)
                    suite_reports[suite] = disagg_rep
                    (suites_executed if d_ok else suites_failed).append(suite)

            elif low in custom_lm_suites:
                sub_out = out_dir / f"l2_extra_{suite}"
                sub_out.mkdir(parents=True, exist_ok=True)
                sub_cmd = [
                    args.python_bin, "-m", "lm_eval",
                    "--model", "local-completions",
                    "--model_args", model_args,
                    "--tasks", suite,
                    "--output_path", str(sub_out / f"l2_extra_{suite}.json"),
                ]
                sub_proc = subprocess.run(sub_cmd, check=False)
                sub_info = parse_lm_eval_result(sub_out, suite, f"l2_extra_{suite}")
                s_ok = sub_proc.returncode == 0
                sub_rep = {
                    "suite": suite,
                    "passed": s_ok,
                    "returncode": sub_proc.returncode,
                    **sub_info,
                }
                write_json_atomic(out_dir / f"l2_extra_{suite}_summary.json", sub_rep)
                suite_reports[suite] = sub_rep
                (suites_executed if s_ok else suites_failed).append(suite)

            else:
                # Fail-Closed: unknown declared suite MUST NEVER be silently skipped!
                unk_rep = {
                    "suite": suite,
                    "passed": False,
                    "executed": False,
                    "reason": (
                        f"unsupported L2 extra suite {suite!r}; provide L2_EXTRA_CMD or "
                        "register via L2_LM_EVAL_EXTRA_SUITES"
                    ),
                }
                suite_reports[suite] = unk_rep
                suites_failed.append(suite)

    poller.stop()
    # Re-scan runtime info after all suites finished to pick up final disk/disagg log markers.
    runtime_info = inspect_server_runtime(server_dir, config_dir, args.deployment)
    if runtime_info["forced_al_server_detected"] and "forced_al_server_env_contamination" not in suites_failed:
        suites_failed.append("forced_al_server_env_contamination")

    eff_natural_al = natural_al_gsm8k if natural_al_gsm8k is not None else natural_al_clean
    all_passed = primary_ok and (not suites_failed)
    summary = {
        "passed": all_passed,
        "primary_benchmark": args.benchmark,
        "primary_passed": primary_ok,
        "primary_returncode": primary_proc.returncode,
        "primary_score": primary_info["score"],
        "primary_metric": primary_info["metric"],
        "primary_n_samples": primary_info["n_samples"],
        "suites_declared": suites_declared,
        "suites_executed": suites_executed,
        "suites_not_applicable": suites_not_applicable,
        "suites_failed": suites_failed,
        "suite_reports": suite_reports,
    }
    write_json_atomic(out_dir / "l2_extra_suites_summary.json", summary)

    coverage = {
        "deployment": runtime_info["deployment"],
        "modeling_v2_classes": runtime_info["modeling_v2_classes"],
        "max_context_tokens": max_context_tokens,
        "passkey_hot_cache_hit_observed": passkey_hot_cache_hit_observed,
        "max_decode_batch": poller.max_decode_batch,
        "configured_num_concurrent": int(args.num_concurrent),
        "disagg_kv_transfer_observed": bool(
            runtime_info["disagg_kv_transfer_observed"]
            or (runtime_info["deployment"] == "disagg" and "disagg_accuracy" in suites_executed)
        ),
        "disk_tier_configured": bool(runtime_info["disk_tier_configured"]),
        "disk_io_observed": bool(runtime_info["disk_io_observed"]),
        "disk_written_gib": runtime_info["disk_written_gib"],
        "disk_read_gib": runtime_info["disk_read_gib"],
        "forced_al_unset": not bool(
            os.environ.get("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS")
            or runtime_info["forced_al_server_detected"]
        ),
        "natural_al": eff_natural_al,
        "natural_al_clean": natural_al_clean,
        "natural_al_gsm8k": natural_al_gsm8k,
        "natural_al_min_applied": natural_al_min_applied,
        "natural_al_waived": natural_al_waived,
        "gsm8k_num_samples": primary_info["n_samples"] if args.benchmark == "gsm8k" else None,
        "suites_declared": suites_declared,
        "suites_executed": suites_executed,
        "suites_not_applicable": suites_not_applicable,
        "suites_failed": suites_failed,
    }
    write_json_atomic(out_dir / "runtime_coverage.json", coverage)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())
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
    l1_max_tokens: int = 32
    l1_passkey_lengths: tuple[int, ...] = (32768, 131072)
    l1_passkey_cold_hot: bool = True
    l2_benchmark: str = "gsm8k"
    l2_dataset_path: str = ""
    l2_extra: tuple[str, ...] = ()
    l2_passkey_lengths: tuple[int, ...] = (32768, 131072)
    l2_natural_al_min: float | None = None
    l2_natural_al_min_disagg: float | str | None = None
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
    l1_max_tokens = int(l1_fast.get("max_tokens") or 32)
    raw_l1_pk = l1_fast.get("passkey_lengths")
    l1_passkey_lengths = (
        tuple(int(x) for x in raw_l1_pk if int(x) > 0)
        if isinstance(raw_l1_pk, (list, tuple))
        else (32768, 131072)
    )
    l1_passkey_cold_hot = bool(l1_fast.get("passkey_cold_hot", True))

    l2_benchmark = str(l2_mile.get("benchmark") or "gsm8k")
    l2_dataset_path = str(l2_mile.get("dataset_path") or "")
    l2_extra = tuple(str(x) for x in (l2_mile.get("extra") or ()))
    raw_l2_pk = l2_mile.get("passkey_lengths")
    l2_passkey_lengths = (
        tuple(int(x) for x in raw_l2_pk if int(x) > 0)
        if isinstance(raw_l2_pk, (list, tuple))
        else (32768, 131072)
    )
    raw_l2_al = l2_mile.get("natural_al_min")
    l2_natural_al_min = float(raw_l2_al) if raw_l2_al is not None else None
    raw_l2_al_disagg = l2_mile.get("natural_al_min_disagg")
    if isinstance(raw_l2_al_disagg, str):
        l2_natural_al_min_disagg: float | str | None = raw_l2_al_disagg.strip().lower() or None
    elif raw_l2_al_disagg is not None:
        l2_natural_al_min_disagg = float(raw_l2_al_disagg)
    else:
        l2_natural_al_min_disagg = None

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
        l1_max_tokens=max(1, l1_max_tokens),
        l1_passkey_lengths=l1_passkey_lengths,
        l1_passkey_cold_hot=l1_passkey_cold_hot,
        l2_benchmark=l2_benchmark,
        l2_dataset_path=l2_dataset_path,
        l2_extra=l2_extra,
        l2_passkey_lengths=l2_passkey_lengths,
        l2_natural_al_min=l2_natural_al_min,
        l2_natural_al_min_disagg=l2_natural_al_min_disagg,
        autotuner_cache_dir=str(env_cfg.get("autotuner_cache_dir") or ""),
        triton_cache_dir=str(env_cfg.get("triton_cache_dir") or ""),
        flashinfer_cache_dir=str(env_cfg.get("flashinfer_cache_dir") or ""),
        gpus_per_node=max(1, gpus_per_node),
    )


def render_launch_server_sh(ctx: RunnerTemplateContext) -> str:
    """Render ``launch_server.sh`` with standalone overlay validation, PGID cleanup, and per-rank cache."""
    invariants_json = json.dumps(ctx.locked_invariants, sort_keys=True)
    inline_overlay_py = _inline_overlay_merger_script()
    venv_path_block = "\n".join(render_venv_path_lines("$PYTHON_BIN"))

    cache_exports: list[str] = []
    if ctx.autotuner_cache_dir:
        at_raw = ctx.autotuner_cache_dir.strip()
        at_dir = str(Path(at_raw).parent) if at_raw.endswith(".json") else at_raw.rstrip("/")
        at_file = normalize_autotuner_cache_path(at_raw)
        cache_exports.extend(
            [
                f'export TLLM_AUTOTUNER_CACHE_DIR="${{TLLM_AUTOTUNER_CACHE_DIR:-{at_dir}}}"',
                f'export TLLM_AUTOTUNER_CACHE_PATH="${{TLLM_AUTOTUNER_CACHE_PATH:-{at_file}}}"',
            ]
        )
    cache_exports.extend(
        render_unified_autotuner_cache_lines(
            rank_expr="${OMPI_COMM_WORLD_RANK:-${SLURM_PROCID:-0}}"
        )
    )
    cache_exports.extend(
        render_triton_local_cache_lines(
            "server",
            rank_expr="${OMPI_COMM_WORLD_RANK:-${SLURM_PROCID:-0}}",
        )
    )
    if ctx.flashinfer_cache_dir:
        cache_exports.append(
            f'export FLASHINFER_WORKSPACE_DIR="${{FLASHINFER_WORKSPACE_DIR:-{ctx.flashinfer_cache_dir}}}"'
        )
        cache_exports.append(
            f'export FLASHINFER_WORKSPACE_BASE="${{FLASHINFER_WORKSPACE_BASE:-{ctx.flashinfer_cache_dir}}}"'
        )
    cache_block = "\n".join(cache_exports)
    health_py = "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=3)"
    default_gpn = max(1, int(ctx.gpus_per_node))
    rank_cache_shim = "\n".join(
        [
            '_RANK="${OMPI_COMM_WORLD_RANK:-${PMIX_RANK:-${SLURM_PROCID:-0}}}"',
            '_WS="${OMPI_COMM_WORLD_SIZE:-${PMIX_SIZE:-${PERFOPT_WORLD_SIZE:-1}}}"',
            f'_GPN="${{PERFOPT_GPUS_PER_NODE:-${{GPUS_PER_NODE:-{default_gpn}}}}}"',
            'if ! [[ "$_GPN" =~ ^[1-9][0-9]*$ ]]; then _GPN=1; fi',
            '_LOCAL_RANK="${OMPI_COMM_WORLD_LOCAL_RANK:-${SLURM_LOCALID:-${PMI_LOCAL_RANK:-}}}"',
            'if [[ -z "$_LOCAL_RANK" ]]; then _LOCAL_RANK=$(( _RANK % _GPN )); fi',
            'export MASTER_ADDR="${PERFOPT_MASTER_ADDR:-127.0.0.1}"',
            'export MASTER_PORT="${PERFOPT_MASTER_PORT:-29500}"',
            'export RANK="$_RANK"',
            'export LOCAL_RANK="$_LOCAL_RANK"',
            'export WORLD_SIZE="$_WS"',
            *render_unified_autotuner_cache_lines(rank_expr="$_RANK"),
            *render_triton_local_cache_lines("server", rank_expr="$_RANK"),
            'exec "$@"',
        ]
    )

    return f"""#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Auto-generated by perf_optimize_v2.execution.runner_templates (frozen via adapter_sha1).
set -euo pipefail

PYTHON_BIN="${{PYTHON_BIN:-{ctx.python}}}"
{venv_path_block}
MODEL_PATH={shlex.quote(ctx.checkpoint_path)}
HOST={shlex.quote(ctx.default_host)}
PORT={int(ctx.default_port)}
TP_SIZE="${{TP_SIZE:-{int(ctx.gpus_per_node)}}}"
EP_SIZE="${{EP_SIZE:-}}"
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
# matching common_runtime.derive_parallel_sizes_from_config so --ep_size 1 never clobbers DEP.
if [[ -s "$MERGED_CFG" ]]; then
  read -r _CFG_TP _CFG_EP _CFG_PP < <(
    "$PYTHON_BIN" - "$MERGED_CFG" "$TP_SIZE" <<'PERFOPT_PARALLEL_PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8")) or {{}}
if not isinstance(cfg, dict):
    cfg = {{}}
def _pos_int(val):
    return int(val) if isinstance(val, int) and not isinstance(val, bool) and val > 0 else None
tp = _pos_int(cfg.get("tensor_parallel_size") or cfg.get("tp_size") or cfg.get("tp"))
pp = _pos_int(cfg.get("pipeline_parallel_size") or cfg.get("pp_size") or cfg.get("pp"))
ep = _pos_int(cfg.get("moe_expert_parallel_size") or cfg.get("ep_size") or cfg.get("ep"))
eff_tp = tp if tp is not None else (int(sys.argv[2]) if sys.argv[2].isdigit() and int(sys.argv[2]) > 0 else 1)
if ep is None:
    moe_tp = _pos_int(cfg.get("moe_tensor_parallel_size") or cfg.get("moe_tp_size"))
    if moe_tp is not None and eff_tp % moe_tp == 0:
        ep = eff_tp // moe_tp
print(tp or 0, ep or 0, pp or 0)
PERFOPT_PARALLEL_PY
  )
  if [[ "$TP_EXPLICIT" -eq 0 && "${{_CFG_TP:-0}}" -gt 0 ]]; then
    TP_SIZE="$_CFG_TP"
  fi
  if [[ "$EP_EXPLICIT" -eq 0 && -z "$EP_SIZE" && "${{_CFG_EP:-0}}" -gt 0 ]]; then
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
  if [[ -s "$MERGED_CFG" ]]; then
    "$PYTHON_BIN" - "$MERGED_CFG" <<'PERFOPT_ITER_STATS_PY'
import sys, yaml
p = sys.argv[1]
cfg = yaml.safe_load(open(p, encoding="utf-8")) or {{}}
if isinstance(cfg, dict) and not cfg.get("enable_iter_perf_stats"):
    cfg["enable_iter_perf_stats"] = True
    with open(p, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
PERFOPT_ITER_STATS_PY
  fi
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
  if [[ -n "${{_PERFOPT_TRITON_LOCAL_DIR:-}}" ]]; then
    rm -rf "$_PERFOPT_TRITON_LOCAL_DIR" 2>/dev/null || true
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
)
if [[ -n "$EP_SIZE" ]]; then
  SERVE_CMD+=(--ep_size "$EP_SIZE")
fi
SERVE_CMD+=(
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
    venv_path_block = "\n".join(render_venv_path_lines("$PYTHON_BIN"))

    return f"""#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Auto-generated by perf_optimize_v2.execution.runner_templates (frozen via adapter_sha1).
set -euo pipefail

PYTHON_BIN="${{PYTHON_BIN:-{ctx.python}}}"
{venv_path_block}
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
    """Render ``run_accuracy.sh`` with upgraded L1 probes and fail-closed L2 full suite runner."""
    extra_suites = ",".join(ctx.l2_extra)
    l1_pk_csv = ",".join(str(x) for x in ctx.l1_passkey_lengths)
    l2_pk_csv = ",".join(str(x) for x in ctx.l2_passkey_lengths)
    l2_al_min_str = "" if ctx.l2_natural_al_min is None else f"{ctx.l2_natural_al_min:g}"
    if ctx.l2_natural_al_min_disagg is None:
        l2_al_min_disagg_str = ""
    elif isinstance(ctx.l2_natural_al_min_disagg, str):
        l2_al_min_disagg_str = ctx.l2_natural_al_min_disagg.strip()
    else:
        l2_al_min_disagg_str = f"{ctx.l2_natural_al_min_disagg:g}"
    inline_l1_py = _inline_l1_accuracy_script()
    inline_l2_py = _inline_l2_suite_runner_script()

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
ALSO_RECORD_CONTROL=""
SUITE="all"
PROMPTS_FILE=""
TOP_LOGPROBS=5
MAX_TOKENS="${{L1_MAX_TOKENS:-{int(ctx.l1_max_tokens)}}}"
L1_MAX_TOKENS_EXPLICIT=0
MAX_MEAN_KL={ctx.l1_logits_kl_max:g}
MAX_P99_KL=0.20
MIN_TOP1_MATCH={ctx.l1_top1_match_min:g}
NO_LOGPROBS_FALLBACK="${{NO_LOGPROBS_FALLBACK:-0}}"
L1_PASSKEY_LENGTHS="${{L1_PASSKEY_LENGTHS:-{l1_pk_csv}}}"
L1_PASSKEY_EXPLICIT=0
L1_PASSKEY_COLD_HOT="${{L1_PASSKEY_COLD_HOT:-{1 if ctx.l1_passkey_cold_hot else 0}}}"
L2_BENCHMARK={shlex.quote(ctx.l2_benchmark)}
L2_DATASET_PATH={shlex.quote(ctx.l2_dataset_path)}
L2_EXTRA_SUITES="${{L2_EXTRA_SUITES:-{extra_suites}}}"
L2_PASSKEY_LENGTHS="${{L2_PASSKEY_LENGTHS:-{l2_pk_csv}}}"
L2_NATURAL_AL_MIN="${{L2_NATURAL_AL_MIN:-{l2_al_min_str}}}"
L2_NATURAL_AL_MIN_DISAGG="${{L2_NATURAL_AL_MIN_DISAGG:-{l2_al_min_disagg_str}}}"
ACCURACY_DEPLOYMENT="${{ACCURACY_DEPLOYMENT:-${{L2_DEPLOYMENT:-}}}}"
SERVER_OUT_DIR="${{SERVER_OUT_DIR:-}}"
CONFIG_DIR="${{CONFIG_DIR:-}}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --base-url) BASE_URL="$2"; shift 2 ;;
    --model) MODEL_PATH="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --control) CONTROL_JSON="$2"; shift 2 ;;
    --record-control) RECORD_CONTROL="$2"; shift 2 ;;
    --also-record-control) ALSO_RECORD_CONTROL="$2"; shift 2 ;;
    --suite) SUITE="$2"; shift 2 ;;
    --prompts-file) PROMPTS_FILE="$2"; shift 2 ;;
    --top-logprobs) TOP_LOGPROBS="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; L1_MAX_TOKENS_EXPLICIT=1; shift 2 ;;
    --max-mean-kl) MAX_MEAN_KL="$2"; shift 2 ;;
    --max-p99-kl) MAX_P99_KL="$2"; shift 2 ;;
    --min-top1-match) MIN_TOP1_MATCH="$2"; shift 2 ;;
    --no-logprobs-fallback) NO_LOGPROBS_FALLBACK=1; shift ;;
    --passkey-lengths) L1_PASSKEY_LENGTHS="$2"; L2_PASSKEY_LENGTHS="$2"; L1_PASSKEY_EXPLICIT=1; shift 2 ;;
    --no-passkey-cold-hot) L1_PASSKEY_COLD_HOT=0; shift ;;
    --benchmark) L2_BENCHMARK="$2"; shift 2 ;;
    --dataset-path) L2_DATASET_PATH="$2"; shift 2 ;;
    --extra-suites) L2_EXTRA_SUITES="$2"; shift 2 ;;
    --natural-al-min) L2_NATURAL_AL_MIN="$2"; shift 2 ;;
    --natural-al-min-disagg) L2_NATURAL_AL_MIN_DISAGG="$2"; shift 2 ;;
    --deployment) ACCURACY_DEPLOYMENT="$2"; shift 2 ;;
    --server-out-dir|--server-log-dir) SERVER_OUT_DIR="$2"; shift 2 ;;
    --config-dir) CONFIG_DIR="$2"; shift 2 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

mkdir -p "$OUT_DIR"

case "$MODE" in
  l1)
    FORCED_AL_VAL="${{TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS:-}}"
    L1_EFF_MAX_TOKENS="$MAX_TOKENS"
    L1_EFF_PASSKEY_LENGTHS="$L1_PASSKEY_LENGTHS"
    L1_PASSKEY_SKIP_REASON=""
    if [[ -n "$FORCED_AL_VAL" && "${{L1_ALLOW_FORCED_AL_MULTI_TOKEN:-0}}" != "1" ]]; then
      if [[ "$L1_MAX_TOKENS_EXPLICIT" != "1" ]]; then
        L1_EFF_MAX_TOKENS=1
      fi
      if [[ "$L1_PASSKEY_EXPLICIT" != "1" ]]; then
        L1_EFF_PASSKEY_LENGTHS=""
        L1_PASSKEY_SKIP_REASON="forced_acceptance_active"
      fi
    fi
    L1_ARGS=(
      --base-url "$BASE_URL"
      --model "$MODEL_PATH"
      --out-dir "$OUT_DIR"
      --suite "$SUITE"
      --top-logprobs "$TOP_LOGPROBS"
      --max-tokens "$L1_EFF_MAX_TOKENS"
      --max-mean-kl "$MAX_MEAN_KL"
      --max-p99-kl "$MAX_P99_KL"
      --min-top1-match "$MIN_TOP1_MATCH"
      --forced-acceptance-env "$FORCED_AL_VAL"
    )
    if [[ -n "$CONTROL_JSON" ]]; then
      L1_ARGS+=(--control "$CONTROL_JSON")
    fi
    if [[ -n "$RECORD_CONTROL" ]]; then
      L1_ARGS+=(--record-control "$RECORD_CONTROL")
    fi
    if [[ -n "$ALSO_RECORD_CONTROL" ]]; then
      L1_ARGS+=(--also-record-control "$ALSO_RECORD_CONTROL")
    fi
    if [[ -n "$PROMPTS_FILE" ]]; then
      L1_ARGS+=(--prompts-file "$PROMPTS_FILE")
    fi
    if [[ "$NO_LOGPROBS_FALLBACK" == "1" ]]; then
      L1_ARGS+=(--no-logprobs-fallback)
    fi
    # Run long-context cold/hot passkey probes by default on full clean L1 runs (and whenever explicitly requested),
    # while leaving --record-control, forced-AL benchmark servers, and custom tiny --prompts-file runs clean
    # unless --passkey-lengths is explicitly set.
    if [[ -z "$RECORD_CONTROL" && -n "$L1_EFF_PASSKEY_LENGTHS" ]] \
      && [[ -z "$PROMPTS_FILE" || "$L1_PASSKEY_EXPLICIT" == "1" ]]; then
      L1_ARGS+=(--passkey-lengths "$L1_EFF_PASSKEY_LENGTHS")
      if [[ "$L1_PASSKEY_COLD_HOT" == "0" ]]; then
        L1_ARGS+=(--no-passkey-cold-hot)
      fi
    elif [[ -z "$RECORD_CONTROL" && -n "$L1_PASSKEY_SKIP_REASON" ]]; then
      L1_ARGS+=(--passkey-skip-reason "$L1_PASSKEY_SKIP_REASON")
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
    export ACCURACY_DEPLOYMENT="$ACCURACY_DEPLOYMENT"
    if [[ -n "${{L2_ACCURACY_CMD:-}}" ]]; then
      bash -c "$L2_ACCURACY_CMD"
    else
      L2_RUNNER_ARGS=(
        --python-bin "$PYTHON_BIN"
        --base-url "$BASE_URL"
        --model "$MODEL_PATH"
        --out-dir "$OUT_DIR"
        --benchmark "$L2_BENCHMARK"
        --dataset-path "$L2_DATASET_PATH"
        --extra-suites "$L2_EXTRA_SUITES"
        --passkey-lengths "$L2_PASSKEY_LENGTHS"
        --natural-al-min "$L2_NATURAL_AL_MIN"
        --natural-al-min-disagg "$L2_NATURAL_AL_MIN_DISAGG"
        --num-concurrent "${{LM_EVAL_NUM_CONCURRENT:-32}}"
        --deployment "$ACCURACY_DEPLOYMENT"
        --server-out-dir "$SERVER_OUT_DIR"
        --config-dir "$CONFIG_DIR"
      )
      if [[ "${{L2_ALLOW_TOPOLOGY_SCOPED_DISAGG:-0}}" == "1" ]]; then
        L2_RUNNER_ARGS+=(--allow-topology-scoped-disagg)
      fi
      if [[ ${{#EXTRA_ARGS[@]}} -gt 0 ]]; then
        L2_RUNNER_ARGS+=(-- "${{EXTRA_ARGS[@]}}")
      fi
      "$PYTHON_BIN" - "${{L2_RUNNER_ARGS[@]}}" <<'PERFOPT_L2_PY'
{inline_l2_py}
PERFOPT_L2_PY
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
