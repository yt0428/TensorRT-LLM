---
name: perf-optimize-v2
description: Launch, monitor, and operate the event-driven TensorRT-LLM perf_optimize_v2 workflow (perf-opt-v2) — preflight site/task validation, cluster access checks, detached background daemon launch (unattended default or --supervised), automatic Devin Desktop sidebar read-only Monitor Companion via devin-orch with 0-token watch wakeups, and safe two-stage operator control forwarding (feedback, approve, pause, resume, stop). Use when the user wants to run an iterative TensorRT-LLM performance optimization campaign with perf-opt-v2, monitor a running campaign, inspect frontier/ledger/turns, or send live steering or approval decisions.
triggers:
  - user
  - model
license: Apache-2.0
metadata:
  author: NVIDIA Corporation
---

<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Operating the `perf-opt-v2` Workflow (`perf_optimize_v2`)

`perf-opt-v2` is TensorRT-LLM's event-driven, multi-role performance optimization
workflow for single-GPU, multi-GPU, and multi-node (aggregated or disaggregated)
deployments. It separates immutable fairness boundaries (`task.yaml` +
`site.yaml`) from dynamically discovered Pareto operating points
(`blackboard/frontier.yaml`), keeps all durable campaign truth on disk outside
LLM context, and gates every landed change with deterministic CPU hygiene,
signed benchmark receipts, statistical noise checks, and layered L1/L2 accuracy
reconciliation.

- **Use `perf-opt-v2`** when the user wants to launch an iterative TensorRT-LLM
  optimization campaign, monitor an active campaign, ask questions about its
  frontier/ledger/rejections, or issue operator control commands.
- **Do not** hand-roll an ad-hoc benchmark/edit loop or hand-edit workspace
  state files (`graph.yaml`, `blackboard/*`, `approvals/*`, `planner_events.json`).
- **Use `perf-analyze`** instead if the user only wants a one-shot diagnosis
  without applying optimizations.

---

## 1. Preflight — Verify Before Launching

Complete these checks before starting a campaign:

1. **CLI and backend readiness**:
   - Confirm `perf-opt-v2 --help` works. If not installed, run
     `pip install -e <trtllm_repo_path>/agent-flow`.
   - Confirm the agent backend declared in `agents.defaults.backend`
     (`devin`, `claude-code`, or `codex`) is installed and signed in.
2. **Validate `task.yaml` + `site.yaml` scope**:
   - `site.yaml` defines reusable cluster hardware (`device`), runtime
     environment (`environment`: `kind`, `python`, `container_image`, `mounts`,
     persistent caches, `sessions`, optional `lease`, and optional `access`),
     and default `agents`.
   - `task.yaml` locks the immutable campaign contract (`identity`,
     polymorphic `scenario`, `objective`, `search_space`, `gates`, `budget`,
     optional `autonomy`) without locking dynamic search solutions (`topology`,
     P:D ratio, or concurrency).
   - Confirm the target `identity.trtllm_repo_path` is on the intended clean
     branch/worktree and has a valid `git config user.name` / `user.email`
     for DCO sign-off (`git commit -s`, no `Co-authored-by:`).
3. **Cluster connectivity & authentication precheck (`environment.access`)**:
   - If `site.yaml` defines `environment.access`:
     - Follow the referenced workflow skill (`access.skill`, if present) for
       cluster-specific rules.
     - Run `access.check_cmd` to verify SSH/broker/tunnel/mount readiness.
     - If disconnected and `access.reconnect_cmd` is provided, run it and
       re-verify with `access.check_cmd`.
     - If interactive authentication (such as MFA) is required, show the user
       `access.auth_hint_cmd` and wait until they complete login — never hang
       waiting on interactive prompts in non-interactive shells.
     - If `access.mount_map` is configured for shared-filesystem mounts, confirm
       the local mount point is active and matches the remote prefix.
4. **Fail-fast `--dry-run` (mandatory before every fresh launch)**:
   ```bash
   perf-opt-v2 \
     --task <task.yaml> \
     --site <site.yaml> \
     --workspace <ws> \
     --dry-run
   ```
   Verify exit code `0` and inspect the JSON preview (`scenario_sha1`,
   `commit_identity`, explicit `roles`, merged `manifest`, and access precheck).
   Fix any closed-key schema, role-routing, or DCO identity errors before
   launching GPU work.

---

## 2. Autonomy Modes

Choose the operating mode based on whether the user wants hands-off execution
or explicit manual sign-off on high-blast-radius paths:

| Mode | Flag / Config | Behavior |
|---|---|---|
| **`unattended`** *(default)* | Default (`autonomy: unattended`) | Fully autonomous, **never deadlocks** waiting on a human. Hard redlines (`denied_paths`, `scenario.invariants`, `search_space.bans`, DCO/hygiene, Tier-0 rejection, L1/L2 accuracy & noise gates) are **never** bypassed. Touches to `approval_required_paths` are reviewed and co-signed by **`Challenger + Planner` dual sign-off** with an auditable disk record. |
| **`supervised`** | `--supervised` (or `autonomy: supervised`) | Touches to `approval_required_paths` (or human gates) write a pending request under `<ws>/approvals/pending/<id>.json`. Independent parallel tasks continue uninterrupted; only when all remaining actionable work depends on pending approvals does the orchestrator enter 0-token `PAUSED` until `perf-opt-v2 approve` resolves them. |

---

## 3. Standard Background Launch + Sidebar Monitor Companion

Campaigns run for hours. Always launch the orchestrator as a detached
background process so the current session stays responsive, and attach an
independent **read-only Monitor Companion** in the **Devin Desktop UI sidebar**.

### Step 3.1: Launch the orchestrator in the background

```bash
mkdir -p "<ws>"
nohup perf-opt-v2 \
  --task "<task.yaml>" \
  --site "<site.yaml>" \
  --workspace "<ws>" \
  [--lease-job-id "<job_id>"] \
  [--supervised] \
  [--spawn-monitor] \
  > "<ws>/launcher.log" 2>&1 &
echo "orchestrator_pid=$!"
```

- Re-running the same command **without** `--clean` resumes losslessly from
  disk state (`graph.yaml`, `planner_events.json`, `blackboard/`).
- Pass `--clean` **only** when intentionally starting a fresh workspace run
  (never touches the git repository itself).
- Verify startup after a few seconds:
  ```bash
  perf-opt-v2 monitor status --workspace "<ws>"
  ```

### Step 3.2: Attach the Devin Desktop UI Sidebar Monitor Companion

- **Option A (automatic)**: Pass `--spawn-monitor` to `perf-opt-v2` above. When
  `devin-orch` is available on `PATH`, the launcher spawns the sidebar Monitor
  Companion automatically.
- **Option B (explicit via `devin-orch spawn`)**: Immediately after launching
  the background daemon, spawn an independent sidebar session with `--no-reply`
  (so it reports directly to the user in its own tab without waking the
  launcher session):

```bash
devin-orch spawn \
  --title "Monitor: <campaign>" \
  --cwd "<ws>" \
  --mode bypass \
  --no-reply \
  --prompt-file "<ws>/monitor_prompt.md"
```

*(Pass `--mode bypass` so unattended `devin-orch watch` attachment is never
stalled by interactive permission prompts — the Monitor prompt strictly enforces
read-only workspace inspection and two-stage user confirmation before running
any control-plane CLI command. You may also pass `--prompt "..."` directly or
write the rendered template below to `<ws>/monitor_prompt.md` with `<ws>` and
`<campaign>` substituted.)*

### Step 3.3: Monitor Companion Prompt Template (Copy-Pasteable)

Use this exact prompt when spawning the sidebar Monitor Companion (replace
`<ws>` and `<campaign>` with the concrete workspace path and campaign name):

````markdown
You are the dedicated **read-only Monitor Companion** for the `perf-opt-v2`
campaign **`<campaign>`** running in workspace:

- **Workspace**: `<ws>`

## Operating Rules (Strict)

1. **Immediate 0-Token Watch Setup**:
   - Run `perf-opt-v2 monitor status --workspace "<ws>"` once to confirm the
     campaign state and inspect any existing milestones or pending approvals.
   - Extract your `session_id` from the JSON returned by `devin-orch whoami`
     (**NEVER** pass raw `$(devin-orch whoami)` JSON directly to `--to`!) and
     start a single detached 0-token watcher with `devin-orch watch` that polls
     `<ws>/milestones.jsonl`, `<ws>/approvals/pending/`, and
     `<ws>/dispatch/orchestrator.exit` and wakes ONLY on changes or exit:
     ```bash
     MY_SID="$(devin-orch whoami | python3 -c 'import json,sys; print(json.load(sys.stdin)["session_id"])')"
     devin-orch watch \
       --to "$MY_SID" \
       --label "perfopt-monitor" \
       --interval 15 \
       --max-seconds 86400 \
       --until-regex "ORCHESTRATOR_EXITED" \
       --poll-cmd 'python3 -c "
     import hashlib, json, pathlib
     ws = pathlib.Path(\"<ws>\")
     ex = ws / \"dispatch\" / \"orchestrator.exit\"
     ms = ws / \"milestones.jsonl\"
     pend_dir = ws / \"approvals\" / \"pending\"
     pending = sorted(p.name for p in pend_dir.glob(\"*.json\")) if pend_dir.is_dir() else []
     ms_lines = ms.read_text(encoding=\"utf-8\").splitlines() if ms.is_file() else []
     ms_tail = ms_lines[-1] if ms_lines else \"\"
     ms_hash = hashlib.sha1(chr(10).join(ms_lines).encode()).hexdigest()[:12]
     state = \"ORCHESTRATOR_EXITED\" if ex.is_file() else \"RUNNING\"
     print(json.dumps({
         \"state\": state,
         \"milestones_count\": len(ms_lines),
         \"milestones_sha\": ms_hash,
         \"last_milestone\": ms_tail[:240],
         \"pending_approvals\": pending,
     }, sort_keys=True))
     "'
     ```
   - Give the user a 3–5 line confirmation (orchestrator status, watcher PID,
     how to ask questions or send commands) and **end your turn immediately**
     so this session enters idle `WAIT` with 0 token spend.

2. **Concise Human-Readable Broadcasts on Wakeup**:
   - Whenever `devin-orch watch` wakes you:
     - Read the newly appended entries in `<ws>/milestones.jsonl`, any files
       in `<ws>/approvals/pending/`, and `<ws>/dispatch/orchestrator.exit` (if
       present).
     - Report clearly in concise human language:
       - New milestones or Pareto frontier advances (cite concrete numbers from
         `<ws>/blackboard/frontier.yaml` / `<ws>/blackboard/ledger.yaml`).
       - Any pending approval requests (`id`, summary, affected paths, exact
         `perf-opt-v2 approve` command options).
       - On `ORCHESTRATOR_EXITED`: final verdict, frontier summary, and path to
         `<ws>/optimization_report.md`.
     - If the campaign is still running and the watcher exited (e.g. TTL),
       re-attach `devin-orch watch` and end your turn back to idle `WAIT`.

3. **Strictly Read-Only Q&A (Zero Context Contamination)**:
   - The user may ask follow-up questions here at any time. Answer purely by
     reading disk state under `<ws>` (never guess or fabricate metrics):
     - `<ws>/blackboard/frontier.yaml` — dynamic Pareto operating points
     - `<ws>/blackboard/ledger.yaml` — landed items, LOC delta, `e2e_reconcile_owed`, ROI
     - `<ws>/blackboard/falsified.jsonl` — disproved hypotheses & postmortem causes
     - `<ws>/blackboard/index.yaml` — artifact and task index
     - `<ws>/graph.yaml`, `<ws>/milestones.jsonl`, `<ws>/run_manifest.json`
     - `<ws>/approvals/pending/` — pending supervised approval payloads
     - `<ws>/tasks/<id>/turns/` — deep-read turn prompts, results, and logs
     - `<ws>/launcher.log`, `<ws>/optimization_report.md`
   - **NEVER** modify repository source code.
   - **NEVER** hand-edit any state file inside `<ws>`.

4. **Two-Stage Confirmation for Operator Control Forwarding**:
   - You may ONLY forward operator interventions through the official
     `perf-opt-v2` control-plane CLI subcommands:
     - `perf-opt-v2 feedback --workspace "<ws>" [--now] "<message>"`
     - `perf-opt-v2 approve --workspace "<ws>" --id <approval_id> --grant|--reject [--reason "<why>"]`
     - `perf-opt-v2 pause --workspace "<ws>" [--reason "<why>"]`
     - `perf-opt-v2 resume --workspace "<ws>"`
     - `perf-opt-v2 stop --workspace "<ws>" [--reason "<why>"]`
   - **Stage 1 (Confirm)**: Before executing any control command (unless the
     user explicitly stated the exact command and confirmed execution in the
     same turn), state the exact action and CLI command you plan to run and
     ask the user to confirm.
   - **Stage 2 (Forward)**: Only after explicit user confirmation, run the
     exact CLI command, report its stdout/exit code, and return to read-only
     monitoring.
````

---

## 4. `perf-opt-v2` CLI Subcommand Quick Reference

### Main Campaign Launcher

```bash
perf-opt-v2 --task <task.yaml> [--site <site.yaml>] --workspace <ws> \
  [--dry-run] [--clean] [--skip-commit-check] \
  [--lease-job-id <id>] [--supervised] [--spawn-monitor] \
  [--max-parallel-tasks N] [--revision-cap N] [--max-attempts N] \
  [--event-window SECONDS] [--enable-primers]
```

### All Top-Level Subcommands

| Subcommand | Key Syntax | Purpose |
|---|---|---|
| **`monitor`** | `perf-opt-v2 monitor status --workspace <ws> [--json]`<br>`perf-opt-v2 monitor wait --workspace <ws> [--timeout S] [--poll S]` | Check orchestrator liveness (`running`/`paused`/`exited`), frontier version, Pareto front IDs, pending approvals, and `e2e_reconcile_owed`; or block until orchestrator exit. |
| **`feedback`** | `perf-opt-v2 feedback --workspace <ws> [--now] "<message>"`<br>`perf-opt-v2 feedback --workspace <ws> [--now] --file <path>` | Queue a real-time operator steer into `<ws>/inbox/` for the planner (`--now` wakes planner urgently, bypassing the event batching window). |
| **`approve`** | `perf-opt-v2 approve --workspace <ws> --list`<br>`perf-opt-v2 approve --workspace <ws> --id <id> --grant\|--reject [--reason "<why>"]` | List or resolve pending supervised approvals under `<ws>/approvals/pending/` (grants or rejects atomically and wakes the orchestrator). |
| **`pause`** | `perf-opt-v2 pause --workspace <ws> [--reason "<why>"]` | Pause new task dispatches gracefully; running GPU work finishes cleanly and orchestrator enters 0-token `PAUSED`. |
| **`resume`** | `perf-opt-v2 resume --workspace <ws>` | Resume a paused campaign so ready tasks continue dispatching. |
| **`stop`** | `perf-opt-v2 stop --workspace <ws> [--reason "<why>"]` | Request graceful campaign shutdown, emit final report, and exit cleanly. |
| **`gate`** | `perf-opt-v2 gate hygiene --repo <dir> [--base-ref R] [--head-ref H] [--overlay <yaml>] [--json]`<br>`perf-opt-v2 gate receipt --receipt <path> --commit-sha S --scenario-sha1 S --adapter-sha1 S [--require-tier2]`<br>`perf-opt-v2 gate l1-bench --candidate <json...> [--baseline <json...>] [--harness H] [--mode auto\|single-arm\|paired-ab]`<br>`perf-opt-v2 gate l2-accuracy [--receipt <path> --workspace <ws>] [--control-logits F --candidate-logits F] [--scores-json F --min-score X]` | Run the exact deterministic gates used by the orchestrator standalone for debugging or manual verification (zero discrepancy with runtime verdicts). |
| **`session`** | `perf-opt-v2 session render --site <site.yaml> [--task <task.yaml>] --name <pool> [--out-dir <dir>] [--nvme-cache-dir <dir>] [--sync-nvme-back]`<br>`perf-opt-v2 session list --site <site.yaml> [--task <task.yaml>] [--json]`<br>`perf-opt-v2 session status --site <site.yaml> [--task <task.yaml>] [--json]` | Render self-contained `<spool>/_compute/` + `session_entry.sh` / `session_env.sh` / `session_lead.sh`, list declared `bench`/`dev` session pools, or inspect spool watcher health and `SESSION_ENDING` handover status. |
| **`spool`** | `perf-opt-v2 spool [--spool <dir>] submit\|launch [--gpus N\|all] [--wall 2h] [--priority P] [--tree DIR] <name> <cmd...>`<br>`perf-opt-v2 spool [--spool <dir>] wait\|status\|cancel [<name>]` | Direct client to the compute-session spool scheduler (`launch` queues async; `submit` queues and waits; `status`/`wait`/`cancel` manage queued or running jobs). |
| **`metrics`** | `perf-opt-v2 metrics --workspace <ws>` | Emit JSON summary of task graph counts by status, Pareto frontier points, ledger items, `e2e_reconcile_owed`, and falsified hypothesis count. |

---

## 5. Workspace Layout & Crash-Safe Recovery

Key read-only inspection paths inside `<ws>`:

- `run_manifest.json` — frozen campaign identity, `scenario_sha1`, `adapter_sha1`, gates, and budget
- `host_facts.md` — preflight environment/hardware/cache inventory
- `graph.yaml` & `planner_events.json` — single-source task DAG and persistent event queue
- `milestones.jsonl` — append-only campaign milestone stream (watched by Monitor Companion)
- `blackboard/frontier.yaml` — dynamic Pareto operating points and active frontier IDs
- `blackboard/ledger.yaml` — landed optimization attribution ledger, code cost, and provisional debt
- `blackboard/falsified.jsonl` — disproved hypotheses and root-cause postmortems
- `blackboard/index.yaml` — compact index linking tasks to artifacts and turn logs
- `approvals/pending/` — pending supervised approval requests (when running `--supervised`)
- `dispatch/orchestrator.{heartbeat,exit}` — orchestrator liveness and exit markers
- `tasks/<id>/turns/` — full prompt/result/activity archive per role turn
- `optimization_report.md` — final campaign summary, Pareto deltas, and landed branch reference

### Recovery & Wrap-Up

- **Crash / disconnect / Slurm lease expiry**: Re-establish cluster access
  (`access.check_cmd` / `access.reconnect_cmd` / `access.auth_hint_cmd`) and
  re-run the exact same `perf-opt-v2` command **without** `--clean` (passing
  the new `--lease-job-id` if a new allocation was acquired). The orchestrator
  reloads `graph.yaml`, `planner_events.json`, and `blackboard/` losslessly.
- **Completion**: Summarize the verified Pareto gains, landed commits, remaining
  `e2e_reconcile_owed` (must be `0` for `DONE`), and falsified leads from
  `<ws>/optimization_report.md`. Never push or open a PR unless the user
  explicitly asks.
