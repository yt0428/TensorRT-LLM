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
"""Scale-free active working-set routing for conversation-pinned CTX placement.

Implements two zero-magic-constant placement scorers shared across the L1
disaggregated proxy (``ConversationRouter``) and L2 attention-DP scheduler
(``ConversationAwareADPRouter``):

- ``gen_a`` (``Gen-A-KVheavy``): purely observed sliding-window working set,
  decayed positive turn delta, live pinned session count, and instantaneous
  queue depth with zero protocol/allgather changes.
- ``gen_ab_phys_unc`` (``Gen-AB-physUnc``): augments ``gen_a`` with optional
  physical rank telemetry (weighted disk I/O pressure and real uncached prefill
  tokens), automatically folding the disk weight back into ``live_ws`` when no
  disk tier traffic is present.
"""

from __future__ import annotations

import heapq
import os
from collections.abc import Hashable, Iterable, Sequence
from typing import Generic, TypeVar

TargetT = TypeVar("TargetT", bound=Hashable)

ROUTING_MODE_ENV = "TLLM_CTX_ROUTING_MODE"
PHYS_EWMA_DECAY_ENV = "TLLM_CTX_PHYS_EWMA_DECAY"

ROUTING_MODE_GEN_A = "gen_a"
ROUTING_MODE_GEN_AB = "gen_ab"
ROUTING_MODE_GEN_AB_PHYS_UNC = "gen_ab_phys_unc"

# (w_ws, w_unc, w_cnt, w_q)
GEN_A_KVHEAVY_WEIGHTS: tuple[float, float, float, float] = (0.55, 0.15, 0.20, 0.10)
# (w_ws, w_disk, w_comp, w_cnt, w_q)
GEN_AB_PHYS_UNC_WEIGHTS: tuple[float, float, float, float, float] = (0.40, 0.20, 0.20, 0.15, 0.05)

DEFAULT_L1_WINDOW_REQS = 4000
DEFAULT_L1_UNC_DECAY = 0.9995
DEFAULT_L2_WINDOW_REQS = 2000
DEFAULT_L2_UNC_DECAY = 0.9990
DEFAULT_PHYS_EWMA_DECAY = 0.998

_MODE_ALIASES: dict[str, str] = {
    "": ROUTING_MODE_GEN_A,
    "gen_a": ROUTING_MODE_GEN_A,
    "gen-a": ROUTING_MODE_GEN_A,
    "gen_a_kvheavy": ROUTING_MODE_GEN_A,
    "gen-a-kvheavy": ROUTING_MODE_GEN_A,
    "working_set": ROUTING_MODE_GEN_A,
    "gen_ab": ROUTING_MODE_GEN_AB,
    "gen-ab": ROUTING_MODE_GEN_AB,
    "gen_ab_phys_unc": ROUTING_MODE_GEN_AB_PHYS_UNC,
    "gen-ab-phys-unc": ROUTING_MODE_GEN_AB_PHYS_UNC,
    "gen_ab_physunc": ROUTING_MODE_GEN_AB_PHYS_UNC,
    "phys_unc": ROUTING_MODE_GEN_AB_PHYS_UNC,
}


def resolve_routing_mode(explicit: str | None = None) -> str:
    """Resolve the active working-set routing mode from an explicit arg or env."""
    raw = explicit if explicit is not None else os.environ.get(ROUTING_MODE_ENV, "")
    return _MODE_ALIASES.get(str(raw).strip().lower(), ROUTING_MODE_GEN_A)


def resolve_phys_ewma_decay(default: float = DEFAULT_PHYS_EWMA_DECAY) -> float:
    """Resolve the per-step EWMA decay factor for physical rank feedback."""
    raw = os.environ.get(PHYS_EWMA_DECAY_ENV)
    if raw:
        try:
            val = float(raw)
        except ValueError:
            return default
        if 0.0 < val < 1.0:
            return val
    return default


def normalized_squared_load(values: Sequence[float]) -> list[float]:
    """Return scale-free squared utilization ``(v / mean(v))^2``, or zeros if empty."""
    n = len(values)
    if n == 0:
        return []
    total = sum(values)
    if total <= 0.0:
        return [0.0] * n
    mean = total / n
    return [(v / mean) ** 2 for v in values]


def score_working_set_targets(
    ws_vals: Sequence[float],
    unc_vals: Sequence[float],
    cnt_vals: Sequence[int],
    q_vals: Sequence[float],
    *,
    phys_disk_vals: Sequence[float] | None = None,
    phys_unc_vals: Sequence[float] | None = None,
    routing_mode: str = ROUTING_MODE_GEN_A,
) -> list[float]:
    """Compute dimensionless per-target placement scores (lower is better).

    Every term is scale-free with respect to token and byte units: scaling all
    observed token counts or disk I/O bytes by any positive constant leaves
    every score unchanged. Dimensions whose cluster total is zero evaluate to
    ``0.0`` so cold-start traffic degrades smoothly to uniform session count
    and queue-depth placement.
    """
    n = len(ws_vals)
    if n == 0:
        return []

    u_ws_sq = normalized_squared_load(ws_vals)
    u_cnt_sq = normalized_squared_load([float(c + 1) for c in cnt_vals])
    mean_q = sum(q_vals) / n
    u_q = [(q + 1.0) / (mean_q + 1.0) for q in q_vals]

    if routing_mode in (ROUTING_MODE_GEN_AB, ROUTING_MODE_GEN_AB_PHYS_UNC):
        w_ws, w_disk, w_comp, w_cnt, w_q = GEN_AB_PHYS_UNC_WEIGHTS
        has_disk = phys_disk_vals is not None and sum(phys_disk_vals) > 0.0
        if has_disk:
            u_disk_sq = normalized_squared_load(phys_disk_vals)
            eff_ws = w_ws
            eff_disk = w_disk
        else:
            u_disk_sq = [0.0] * n
            eff_ws = w_ws + w_disk
            eff_disk = 0.0

        use_phys_unc = (
            routing_mode == ROUTING_MODE_GEN_AB_PHYS_UNC
            and phys_unc_vals is not None
            and sum(phys_unc_vals) > 0.0
        )
        u_comp_sq = (
            normalized_squared_load(phys_unc_vals)
            if use_phys_unc
            else normalized_squared_load(unc_vals)
        )
        return [
            eff_ws * u_ws_sq[i]
            + eff_disk * u_disk_sq[i]
            + w_comp * u_comp_sq[i]
            + w_cnt * u_cnt_sq[i]
            + w_q * u_q[i]
            for i in range(n)
        ]

    w_ws, w_unc, w_cnt, w_q = GEN_A_KVHEAVY_WEIGHTS
    u_unc_sq = normalized_squared_load(unc_vals)
    return [
        w_ws * u_ws_sq[i] + w_unc * u_unc_sq[i] + w_cnt * u_cnt_sq[i] + w_q * u_q[i]
        for i in range(n)
    ]


class WorkingSetTracker(Generic[TargetT]):
    """O(1)-amortized sliding-window tracker of active per-target conversation load.

    Tracks three incremental sums per target over a logical request window
    ``window_reqs`` (deterministic across ranks with no wall-clock dependence):

    - ``live_ws[t]``: sum of observed ``peak_input_tokens`` across live sessions.
    - ``live_unc[t]``: sum of exponentially decayed positive turn deltas
      ``max(cur_tokens - prev_tokens, 0)`` across live sessions.
    - ``live_cnt[t]``: count of live pinned sessions (incremented immediately on
      placement to prevent thundering-herd bursts on cold start).
    """

    def __init__(
        self,
        targets: Iterable[TargetT] = (),
        *,
        window_reqs: int = DEFAULT_L2_WINDOW_REQS,
        unc_decay: float = DEFAULT_L2_UNC_DECAY,
    ) -> None:
        self._window_reqs = max(1, int(window_reqs))
        self._unc_decay = float(unc_decay)
        self._seq = 0
        # conv_id -> [target, peak_tokens, last_seq, is_live, prev_tokens, unc_contrib]
        self._sessions: dict[str, list] = {}
        self._live_heap: list[tuple[int, str]] = []
        self._live_ws: dict[TargetT, float] = {}
        self._live_unc: dict[TargetT, float] = {}
        self._live_cnt: dict[TargetT, int] = {}
        self.ensure_targets(targets)

    @property
    def window_reqs(self) -> int:
        return self._window_reqs

    @property
    def seq(self) -> int:
        return self._seq

    @property
    def has_live_sessions(self) -> bool:
        return any(cnt > 0 for cnt in self._live_cnt.values())

    def live_ws(self, target: TargetT) -> float:
        return self._live_ws.get(target, 0.0)

    def live_unc(self, target: TargetT) -> float:
        return self._live_unc.get(target, 0.0)

    def live_cnt(self, target: TargetT) -> int:
        return self._live_cnt.get(target, 0)

    def _ensure_target(self, target: TargetT) -> None:
        if target not in self._live_cnt:
            self._live_cnt[target] = 0
            self._live_ws[target] = 0.0
            self._live_unc[target] = 0.0

    def ensure_targets(self, targets: Iterable[TargetT]) -> None:
        for target in targets:
            self._ensure_target(target)

    def reset_targets(self, targets: Iterable[TargetT]) -> None:
        self._seq = 0
        self._sessions.clear()
        self._live_heap.clear()
        self._live_ws.clear()
        self._live_unc.clear()
        self._live_cnt.clear()
        self.ensure_targets(targets)

    def _subtract_live(self, target: TargetT, peak: float, unc: float) -> None:
        if target not in self._live_cnt:
            return
        new_cnt = max(0, self._live_cnt[target] - 1)
        self._live_cnt[target] = new_cnt
        if new_cnt == 0:
            self._live_ws[target] = 0.0
            self._live_unc[target] = 0.0
        else:
            self._live_ws[target] = max(0.0, self._live_ws[target] - peak)
            self._live_unc[target] = max(0.0, self._live_unc[target] - unc)

    def expire(self) -> None:
        """Lazily expire sessions inactive for more than ``window_reqs`` turns."""
        cutoff = self._seq - self._window_reqs
        while self._live_heap and self._live_heap[0][0] < cutoff:
            seen_seq, conv_id = heapq.heappop(self._live_heap)
            ent = self._sessions.get(conv_id)
            if ent is not None and ent[3] and ent[2] == seen_seq:
                ent[3] = False
                self._subtract_live(ent[0], ent[1], ent[5])

    def drop_session(self, conv_id: str) -> None:
        """Remove a conversation on LRU eviction and subtract its live contribution."""
        ent = self._sessions.pop(conv_id, None)
        if ent is not None and ent[3]:
            self._subtract_live(ent[0], ent[1], ent[5])

    def remove_target(self, target: TargetT) -> None:
        """Remove a target (e.g. removed backend server) and drop all sessions bound to it."""
        self._live_ws.pop(target, None)
        self._live_unc.pop(target, None)
        self._live_cnt.pop(target, None)
        stale_ids = [cid for cid, ent in self._sessions.items() if ent[0] == target]
        for cid in stale_ids:
            self._sessions.pop(cid, None)

    def record_turn(self, conv_id: str, target: TargetT, num_tokens: float) -> None:
        """Record an observed conversation turn on ``target`` and advance logical time."""
        self._seq += 1
        self.expire()
        t_val = float(max(num_tokens, 0.0))
        self._ensure_target(target)
        ent = self._sessions.get(conv_id)
        if ent is not None:
            old_target = ent[0]
            if old_target != target and ent[3]:
                self._subtract_live(old_target, ent[1], ent[5])
                ent[3] = False
            old_pk = ent[1]
            new_pk = max(old_pk, t_val)
            est_unc = max(t_val - ent[4], 0.0) if ent[4] > 0.0 else t_val
            dt_reqs = max(0, self._seq - ent[2])
            new_unc = ent[5] * (self._unc_decay**dt_reqs) + est_unc
            if ent[3]:
                self._live_ws[target] += new_pk - old_pk
                self._live_unc[target] = max(0.0, self._live_unc[target] + (new_unc - ent[5]))
            else:
                ent[3] = True
                self._live_cnt[target] += 1
                self._live_ws[target] += new_pk
                self._live_unc[target] += new_unc
            ent[0] = target
            ent[1] = new_pk
            ent[2] = self._seq
            ent[4] = t_val
            ent[5] = new_unc
        else:
            self._sessions[conv_id] = [target, t_val, self._seq, True, t_val, t_val]
            self._live_cnt[target] += 1
            self._live_ws[target] += t_val
            self._live_unc[target] += t_val
        heapq.heappush(self._live_heap, (self._seq, conv_id))

    def select_best_index(
        self,
        candidates: Sequence[TargetT],
        q_vals: Sequence[float],
        *,
        secondary_keys: Sequence[tuple] | None = None,
        phys_disk_vals: Sequence[float] | None = None,
        phys_unc_vals: Sequence[float] | None = None,
        routing_mode: str = ROUTING_MODE_GEN_A,
    ) -> int:
        """Return index into ``candidates`` minimizing the scale-free working-set score."""
        self.expire()
        n = len(candidates)
        ws_vals = [self._live_ws.get(t, 0.0) for t in candidates]
        unc_vals = [self._live_unc.get(t, 0.0) for t in candidates]
        cnt_vals = [self._live_cnt.get(t, 0) for t in candidates]
        scores = score_working_set_targets(
            ws_vals,
            unc_vals,
            cnt_vals,
            q_vals,
            phys_disk_vals=phys_disk_vals,
            phys_unc_vals=phys_unc_vals,
            routing_mode=routing_mode,
        )
        if secondary_keys is None:
            return min(range(n), key=lambda i: (scores[i], cnt_vals[i], q_vals[i], i))
        return min(
            range(n),
            key=lambda i: (scores[i], cnt_vals[i], secondary_keys[i]),
        )


__all__ = [
    "DEFAULT_L1_UNC_DECAY",
    "DEFAULT_L1_WINDOW_REQS",
    "DEFAULT_L2_UNC_DECAY",
    "DEFAULT_L2_WINDOW_REQS",
    "DEFAULT_PHYS_EWMA_DECAY",
    "GEN_A_KVHEAVY_WEIGHTS",
    "GEN_AB_PHYS_UNC_WEIGHTS",
    "PHYS_EWMA_DECAY_ENV",
    "ROUTING_MODE_ENV",
    "ROUTING_MODE_GEN_A",
    "ROUTING_MODE_GEN_AB",
    "ROUTING_MODE_GEN_AB_PHYS_UNC",
    "WorkingSetTracker",
    "normalized_squared_load",
    "resolve_phys_ewma_decay",
    "resolve_routing_mode",
    "score_working_set_targets",
]
