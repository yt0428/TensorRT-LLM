# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Executable ``<workspace>/runner/`` script generator for ``perf_optimize_v2``.

Renders the four task-adapter shell scripts required by :mod:`.runner_bootstrap`:

- ``launch_server.sh``: merges ``candidate_overlay.yaml`` via :mod:`.overlay` (enforcing locked
  invariants), launches single-GPU (``TLLM_WORKER_USE_SINGLE_PROCESS=1``) or single-node
  multi-GPU (``trtllm-llmapi-launch trtllm-serve``), polls ``/health``, and cleans up its entire
  process group on ``EXIT``/``INT``/``TERM`` via ``trap``.
- ``run_bench.sh``: enforces ``IDLE_SETTLE_S`` warmup settle and drives ``trtllm_bench``
  (``benchmark_serving.py``) or ``aiperf_agentx`` (plus ``ibc_trtllm`` / ``custom_cmd``), saving
  result JSON under ``--out-dir``.
- ``run_profile.sh``: steady-state ``TLLM_PROFILE_START_STOP`` capture wrapper for ``nsys``
  (and optional ``ncu``).
- ``run_accuracy.sh``: ``--mode l1`` (:mod:`..gates.logits_check` short/medium/long prompt KL
  check) and ``--mode l2`` (full ``l2_milestone`` accuracy evaluation).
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


@dataclass(frozen=True)
class RunnerTemplateContext:
    """Resolved task + site defaults baked into ``<workspace>/runner/*.sh``."""

    checkpoint_path: str
    arch: str
    trtllm_repo_path: str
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
    """Render ``launch_server.sh`` with overlay validation, PGID cleanup trap, and health wait."""
    invariants_json = json.dumps(ctx.locked_invariants, sort_keys=True)
    # Single-line Python overlay merger invoked via `$PYTHON_BIN -c` to validate invariants.
    overlay_oneliner = (
        "import json, os, shlex, sys, yaml; "
        "from pathlib import Path; "
        "from agent_flow.workflows.perf_optimize_v2.execution.overlay import "
        "CandidateOverlay, load_and_validate_overlay, merge_server_runtime; "
        "base_path, overlay_path, inv_json, out_cfg, out_env, out_hooks = sys.argv[1:7]; "
        "invariants = json.loads(inv_json) if inv_json else {}; "
        "base_cfg = yaml.safe_load(Path(base_path).read_text(encoding='utf-8')) "
        "if (base_path and Path(base_path).is_file()) else {}; "
        "base_cfg = dict(base_cfg) if isinstance(base_cfg, dict) else {}; "
        "overlay = load_and_validate_overlay(overlay_path, locked_invariants=invariants) "
        "if (overlay_path and Path(overlay_path).is_file()) else CandidateOverlay(); "
        "merged = merge_server_runtime(base_cfg, {}, overlay, locked_invariants=invariants); "
        "Path(out_cfg).write_text("
        "yaml.safe_dump(merged.serving_config, sort_keys=True), encoding='utf-8'); "
        "Path(out_env).write_text("
        "'\\n'.join(f'export {k}={shlex.quote(v)}' for k, v in sorted(merged.env.items())) + '\\n', "
        "encoding='utf-8'); "
        "Path(out_hooks).write_text("
        "'\\n'.join(merged.pre_launch_hooks) + ('\\n' if merged.pre_launch_hooks else ''), "
        "encoding='utf-8')"
    )

    cache_exports: list[str] = []
    if ctx.autotuner_cache_dir:
        at_file = (
            ctx.autotuner_cache_dir
            if ctx.autotuner_cache_dir.endswith(".json")
            else f"{ctx.autotuner_cache_dir.rstrip('/')}/cache.json"
        )
        cache_exports.append(
            f'export TLLM_AUTOTUNER_CACHE_PATH="${{TLLM_AUTOTUNER_CACHE_PATH:-{at_file}}}"'
        )
        cache_exports.append(
            f'export TLLM_AUTOTUNER_CACHE_DIR="${{TLLM_AUTOTUNER_CACHE_DIR:-{ctx.autotuner_cache_dir}}}"'
        )
    if ctx.triton_cache_dir:
        cache_exports.append(
            f'export TRITON_CACHE_DIR="${{TRITON_CACHE_DIR:-{ctx.triton_cache_dir}}}"'
        )
    if ctx.flashinfer_cache_dir:
        cache_exports.append(
            f'export FLASHINFER_WORKSPACE_DIR="${{FLASHINFER_WORKSPACE_DIR:-{ctx.flashinfer_cache_dir}}}"'
        )
    cache_block = "\n".join(cache_exports) if cache_exports else "# No static cache defaults baked"
    health_py = "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=3)"

    return f"""#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Auto-generated by perf_optimize_v2.execution.runner_templates (frozen via adapter_sha1).
set -euo pipefail

PYTHON_BIN="${{PYTHON_BIN:-{ctx.python}}}"
MODEL_PATH={shlex.quote(ctx.checkpoint_path)}
HOST={shlex.quote(ctx.default_host)}
PORT={int(ctx.default_port)}
TP_SIZE=1
EP_SIZE=1
PP_SIZE=1
WORLD_SIZE=""
BASE_CONFIG=""
OVERLAY_YAML=""
OUT_DIR="./server_out"
READY_TIMEOUT=600
NO_WAIT=0
WAIT_CMD=""
EXTRA_SERVE_ARGS=()
LOCKED_INVARIANTS_JSON={shlex.quote(invariants_json)}

{cache_block}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL_PATH="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --tp|--tp-size) TP_SIZE="$2"; shift 2 ;;
    --ep|--ep-size) EP_SIZE="$2"; shift 2 ;;
    --pp|--pp-size) PP_SIZE="$2"; shift 2 ;;
    --world-size) WORLD_SIZE="$2"; shift 2 ;;
    --base-config) BASE_CONFIG="$2"; shift 2 ;;
    --overlay) OVERLAY_YAML="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --ready-timeout) READY_TIMEOUT="$2"; shift 2 ;;
    --no-wait) NO_WAIT=1; shift ;;
    --wait-cmd) WAIT_CMD="$2"; shift 2 ;;
    --) shift; EXTRA_SERVE_ARGS+=("$@"); break ;;
    *) EXTRA_SERVE_ARGS+=("$1"); shift ;;
  esac
done

if [[ -z "$WORLD_SIZE" ]]; then
  WORLD_SIZE=$(( TP_SIZE * PP_SIZE ))
fi

mkdir -p "$OUT_DIR"
MERGED_CFG="$OUT_DIR/merged_serving_config.yaml"
OVERLAY_ENV_SH="$OUT_DIR/overlay_env.sh"
OVERLAY_HOOKS_SH="$OUT_DIR/pre_launch_hooks.sh"
SERVER_LOG="$OUT_DIR/server.log"
SERVER_PID_FILE="$OUT_DIR/server.pid"

# Validate candidate_overlay.yaml via execution.overlay and enforce frozen invariants.
"$PYTHON_BIN" -c {shlex.quote(overlay_oneliner)} \\
  "$BASE_CONFIG" "$OVERLAY_YAML" "$LOCKED_INVARIANTS_JSON" \\
  "$MERGED_CFG" "$OVERLAY_ENV_SH" "$OVERLAY_HOOKS_SH"

# shellcheck disable=SC1090
source "$OVERLAY_ENV_SH"
if [[ -s "$OVERLAY_HOOKS_SH" ]]; then
  bash "$OVERLAY_HOOKS_SH"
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
  LAUNCH_CMD=(
    env -u SLURM_PROCID -u SLURM_LOCALID -u SLURM_NTASKS -u SLURM_STEP_ID -u SLURM_STEP_NUM_TASKS
    mpirun --allow-run-as-root --oversubscribe -n "$WORLD_SIZE"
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
    """Render ``run_bench.sh`` supporting ``IDLE_SETTLE_S``, ``trtllm_bench``, and ``aiperf_agentx``."""
    hcfg = ctx.harness_config
    default_isl = hcfg.get("isl") or 1024
    default_osl = hcfg.get("osl") or 1024
    default_num_prompts = hcfg.get("num_requests") or 200
    default_duration = hcfg.get("duration_s") or 180
    default_config_file = str(hcfg.get("config_file") or "")
    default_custom_cmd = str(hcfg.get("command") or "")
    default_extra = " ".join(shlex.quote(str(a)) for a in (hcfg.get("extra_args") or ()))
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
CUSTOM_CMD={shlex.quote(default_custom_cmd)}
IDLE_SETTLE_S="${{IDLE_SETTLE_S:-{ctx.idle_settle_s:g}}}"
TRTLLM_REPO_PATH={shlex.quote(ctx.trtllm_repo_path)}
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
    BENCH_SCRIPT="${{TRTLLM_BENCH_SERVING_SCRIPT:-$TRTLLM_REPO_PATH/benchmarks/cpp/benchmark_serving.py}}"
    if [[ ! -f "$BENCH_SCRIPT" ]]; then
      BENCH_SCRIPT="${{TRTLLM_BENCH_SERVING_SCRIPT:-$TRTLLM_REPO_PATH/tensorrt_llm/serve/scripts/benchmark_serving.py}}"
    fi
    CMD=(
      "$PYTHON_BIN" "$BENCH_SCRIPT"
      --backend openai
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
    CMD=(
      "$AIPERF_BIN" profile
      --url "$BASE_URL"
      --model "$MODEL_PATH"
      --artifact-dir "$OUT_DIR"
      --benchmark-duration "$DURATION_S"
    )
    if [[ -n "$CONFIG_FILE" ]]; then
      CMD+=(--config-file "$CONFIG_FILE")
    fi
    if [[ -n "$CONCURRENCY" ]]; then
      CMD+=(--concurrency "$CONCURRENCY")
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
NSYS_TRACE="cuda,nvtx,osrt"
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
    """Render ``run_accuracy.sh`` supporting ``--mode l1`` (logits_check) and ``--mode l2``."""
    extra_suites = ",".join(ctx.l2_extra)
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
    --benchmark) L2_BENCHMARK="$2"; shift 2 ;;
    --dataset-path) L2_DATASET_PATH="$2"; shift 2 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

mkdir -p "$OUT_DIR"

case "$MODE" in
  l1)
    CMD=(
      "$PYTHON_BIN" -m agent_flow.workflows.perf_optimize_v2.gates.logits_check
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
      CMD+=(--control "$CONTROL_JSON")
    fi
    if [[ -n "$RECORD_CONTROL" ]]; then
      CMD+=(--record-control "$RECORD_CONTROL")
    fi
    if [[ -n "$PROMPTS_FILE" ]]; then
      CMD+=(--prompts-file "$PROMPTS_FILE")
    fi
    if [[ ${{#EXTRA_ARGS[@]}} -gt 0 ]]; then
      CMD+=("${{EXTRA_ARGS[@]}}")
    fi
    "${{CMD[@]}}"
    ;;

  l2)
    unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS || true
    export ACCURACY_OUT_DIR="$OUT_DIR"
    export ACCURACY_BASE_URL="$BASE_URL"
    export ACCURACY_MODEL_PATH="$MODEL_PATH"
    export ACCURACY_BENCHMARK="$L2_BENCHMARK"
    export ACCURACY_DATASET_PATH="$L2_DATASET_PATH"
    export ACCURACY_EXTRA_SUITES="$L2_EXTRA_SUITES"
    if [[ -n "${{L2_ACCURACY_CMD:-}}" ]]; then
      bash -c "$L2_ACCURACY_CMD"
    else
      TASKS="$L2_BENCHMARK"
      if [[ -n "$L2_EXTRA_SUITES" ]]; then
        TASKS="${{TASKS}},${{L2_EXTRA_SUITES}}"
      fi
      CMD=(
        "$PYTHON_BIN" -m lm_eval
        --model local-completions
        --model_args "model=${{MODEL_PATH}},base_url=${{BASE_URL}}/v1/completions,tokenized_requests=False"
        --tasks "$TASKS"
        --output_path "$OUT_DIR/l2_accuracy_results.json"
      )
      if [[ ${{#EXTRA_ARGS[@]}} -gt 0 ]]; then
        CMD+=("${{EXTRA_ARGS[@]}}")
      fi
      "${{CMD[@]}}"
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
