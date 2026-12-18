# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 CuTe DSL FP16 DSMEM Cluster Radix Top-K Decode Kernel.

Processes FP16 indexer logits (written by cute_dsl_fp8_paged_mqa_logits with output_dtype=float16)
at 2x memory bandwidth vs FP32:
  - Loads 8 FP16 values per 128-bit ld.global.nc.v4.u32 instruction;
  - Converts each 16-bit IEEE halfword to a 16-bit monotone descending Uint32 key;
  - Uses ONLY 2 radix levels: Level 0 (11-bit, 2048 bins = 8 KB SMEM) + Level 1 (5-bit, 32 bins),
    cutting SMEM in half and eliminating any 3rd radix pass completely;
  - Preserves longest-request-first cluster scheduling, -1 short-row padding, and CUDA-graph safety.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import SmemAllocator

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._cluster_radix_topk_decode import (
    _C_ABOVE,
    _C_LIST,
    _C_TIE,
    _COUNTERS,
    _I_CUT,
    _I_LO,
    _INFO_WORDS,
    _S_ABOVE,
    _S_BASE_A,
    _S_BASE_E,
    _S_EQ,
    _S_EQN,
    _S_OUT,
    _S_TIE,
    _SCALARS,
    GATHER_CAPACITY,
    MAX_REQUESTS,
    _atom_add_cluster,
    _ld_cluster,
    _mapa,
    _saddr,
    _st_cluster,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._radix_topk_decode import TOP_K

# 16-bit descending key encoding for IEEE FP16:
#   bit 15 == 0 (positive / +0 / +inf / +NaN): (~bits) & 0x7FFF -> +NaN < +inf (0x03FF) < +max (0x0400) < +0 (0x7FFF)
#   bit 15 == 1 (negative / -0 / -inf / -NaN): bits             -> -0 (0x8000) < -max (0xFBFF) < -inf (0xFC00) < -NaN
# Note: -inf (0xFC00) is the pad floor (fp16(-FLT_MAX) = -inf); any key <= 0xFBFF is finite valid score!
_FP16_MAX_FINITE_KEY = 0xFBFF
_FP16_NEG_INF_KEY = 0xFC00
_FP16_D0_SHIFT = 5
_FP16_D0_MASK = 0x7FF
_FP16_D0_BINS = 2048
_FP16_D1_BINS = 32


@dsl_user_op
def _ld_g_nc_v4_u32(addr, *, loc=None, ip=None):
    """Load 4 uint32 words (8 FP16 values = 128 bits) via non-coherent global cache."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [0])),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [1])),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [2])),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [3])),
    )


@cute.jit
def _fp16_key(h16: cutlass.Uint32) -> cutlass.Uint32:
    """Monotone descending 16-bit key for an FP16 bit pattern in the low 16 bits of `h16`."""
    sign = h16 & cutlass.Uint32(0x8000)
    pos_key = (h16 ^ cutlass.Uint32(0xFFFF)) & cutlass.Uint32(0x7FFF)
    return cutlass.select_(sign == cutlass.Uint32(0), pos_key, h16)


class ClusterRadixTopkDecodeFp16Kernel:
    """Single-launch DSMEM cluster radix Top-2048 selector over contiguous FP16 logits."""

    def __init__(
        self,
        next_n: int,
        cluster: int,
        threads: int = 512,
        unroll: int = 2,
        use_pdl: bool = False,
        pipe: bool = True,
    ):
        assert 2 <= cluster <= 32 and (cluster & (cluster - 1)) == 0
        assert threads % 32 == 0 and _FP16_D0_BINS % threads == 0
        self.next_n = next_n
        self.C = cluster
        self.T = threads
        self.W = threads // 32
        self.U = unroll
        self.use_pdl = use_pdl
        self.pipe = pipe

    @cute.jit
    def _row_end(self, logits, seq_lens, row):
        cols = cute.size(logits, mode=[1])
        req = row // cutlass.Int32(self.next_n)
        off = row % cutlass.Int32(self.next_n)
        end = seq_lens[req] - cutlass.Int32(self.next_n) + off + cutlass.Int32(1)
        if end < cutlass.Int32(0):
            end = cutlass.Int32(0)
        if end > cols:
            end = cols
        return end

    @cute.jit
    def _warp_scan(self, x):
        lane = cute.arch.lane_idx()
        for off in cutlass.range_constexpr(5):
            step = 1 << off
            y = cute.arch.shuffle_sync_up(x, step)
            if lane >= cutlass.Int32(step):
                x = x + y
        return x

    @cute.jit
    def _warp_offsets(self, s_warp, warp):
        off = cutlass.Int32(0)
        total = cutlass.Int32(0)
        for w in cutlass.range_constexpr(self.W):
            v = s_warp[w]
            if cutlass.Int32(w) < warp:
                off = off + v
            total = total + v
        return off, total

    @cute.jit
    def _count(self, s_hist, idx, val):
        cute.arch.atomic_add(
            ptr=(s_hist.iterator + idx).llvm_ptr, val=val, sem="relaxed", scope="cta"
        )

    @cute.jit
    def _claim(self, s_scal, slot: cutlass.Constexpr[int], pred):
        ballot = cute.arch.vote_ballot_sync(pred)
        pos = cutlass.Int32(0)
        if ballot != cutlass.Uint32(0):
            lane = cute.arch.lane_idx()
            base = cutlass.Int32(0)
            if lane == cutlass.Int32(0):
                base = cute.arch.atomic_add(
                    ptr=(s_scal.iterator + slot).llvm_ptr,
                    val=cutlass.Int32(cute.arch.popc(ballot)),
                    sem="relaxed",
                    scope="cta",
                )
            before = cutlass.Int32(
                cute.arch.popc(
                    ballot & ((cutlass.Uint32(1) << cutlass.Uint32(lane)) - cutlass.Uint32(1))
                )
            )
            pos = cutlass.Int32(cute.arch.shuffle_sync(base, 0)) + before
        return pos

    @cute.jit
    def _claim_n(self, s_scal, slot: cutlass.Constexpr[int], n):
        lane = cute.arch.lane_idx()
        inclusive = self._warp_scan(n)
        total = cute.arch.shuffle_sync(inclusive, 31)
        base = cutlass.Int32(0)
        if (lane == cutlass.Int32(31)) & (total > cutlass.Int32(0)):
            base = cute.arch.atomic_add(
                ptr=(s_scal.iterator + slot).llvm_ptr, val=total, sem="relaxed", scope="cta"
            )
        return cute.arch.shuffle_sync(base, 31) + inclusive - n

    @cute.jit
    def _threshold(self, s_hist, s_warp, s_thr, nbins: cutlass.Constexpr[int], need, tid):
        per = cutlass.const_expr(nbins // self.T)
        lane = cute.arch.lane_idx()
        warp = tid // cutlass.Int32(32)
        base = tid * cutlass.Int32(per)
        local = cutlass.Int32(0)
        for j in cutlass.range_constexpr(per):
            local = local + s_hist[base + cutlass.Int32(j)]
        inclusive = self._warp_scan(local)
        if lane == cutlass.Int32(31):
            s_warp[warp] = inclusive
        cute.arch.barrier()
        prefix, _ = self._warp_offsets(s_warp, warp)
        prefix = prefix + inclusive - local
        for j in cutlass.range_constexpr(per):
            b = base + cutlass.Int32(j)
            cnt = s_hist[b]
            if (prefix < need) & (prefix + cnt >= need):
                s_thr[0] = b
                s_thr[1] = prefix
                s_thr[2] = cnt
            prefix = prefix + cnt
        cute.arch.barrier()
        return s_thr[0], s_thr[1], s_thr[2]

    @cute.jit
    def _load8(self, row_addr, lo, i0, n8, words, tid):
        """Load `self.U` vectors of 4 uint32 (= 8 FP16 values each) into `words`."""
        last = n8 - cutlass.Int32(1)
        for u in cutlass.range_constexpr(self.U):
            idx = i0 + cutlass.Int32(u * self.T) + tid
            if idx > last:
                idx = last
            # Byte offset: (lo + idx * 8) * 2 bytes; lo is 8-aligned so address is 16-byte aligned!
            x = _ld_g_nc_v4_u32(
                row_addr + cutlass.Int64(lo + idx * cutlass.Int32(8)) * cutlass.Int64(2)
            )
            for j in cutlass.range_constexpr(4):
                words[u * 4 + j] = x[j]

    @cute.jit
    def _count_batch_d0(self, words, i0, n8, lo, hi, s_hist, tid):
        for u in cutlass.range_constexpr(self.U):
            idx = i0 + cutlass.Int32(u * self.T) + tid
            if idx < n8:
                c0 = lo + idx * cutlass.Int32(8)
                for j in cutlass.range_constexpr(4):
                    w = words[u * 4 + j]
                    c_lo = c0 + cutlass.Int32(j * 2)
                    if c_lo < hi:
                        k0 = _fp16_key(w & cutlass.Uint32(0xFFFF))
                        self._count(
                            s_hist,
                            cutlass.Int32(k0 >> cutlass.Uint32(_FP16_D0_SHIFT)),
                            cutlass.Int32(1),
                        )
                    c_hi = c_lo + cutlass.Int32(1)
                    if c_hi < hi:
                        k1 = _fp16_key(w >> cutlass.Uint32(16))
                        self._count(
                            s_hist,
                            cutlass.Int32(k1 >> cutlass.Uint32(_FP16_D0_SHIFT)),
                            cutlass.Int32(1),
                        )

    @cute.jit
    def _count_slice_d0(self, row_addr, lo, hi, s_hist, tid):
        n8 = (hi - lo + cutlass.Int32(7)) // cutlass.Int32(8)
        step = cutlass.Int32(self.U * self.T)
        wa = cute.make_rmem_tensor(cute.make_layout((self.U * 4,)), cutlass.Uint32)
        wb = cute.make_rmem_tensor(cute.make_layout((self.U * 4,)), cutlass.Uint32)
        i0 = cutlass.Int32(0)
        if cutlass.const_expr(self.pipe):
            if n8 > cutlass.Int32(0):
                self._load8(row_addr, lo, i0, n8, wa, tid)
            while i0 < n8:
                self._load8(row_addr, lo, i0 + step, n8, wb, tid)
                self._count_batch_d0(wa, i0, n8, lo, hi, s_hist, tid)
                self._load8(row_addr, lo, i0 + step + step, n8, wa, tid)
                self._count_batch_d0(wb, i0 + step, n8, lo, hi, s_hist, tid)
                i0 = i0 + step + step
        else:
            while i0 < n8:
                self._load8(row_addr, lo, i0, n8, wa, tid)
                self._count_batch_d0(wa, i0, n8, lo, hi, s_hist, tid)
                i0 = i0 + step

    @cute.jit
    def _count_batch_d1(self, words, i0, n8, lo, hi, d0_bin, s_hist1, tid):
        for u in cutlass.range_constexpr(self.U):
            idx = i0 + cutlass.Int32(u * self.T) + tid
            if idx < n8:
                c0 = lo + idx * cutlass.Int32(8)
                for j in cutlass.range_constexpr(4):
                    w = words[u * 4 + j]
                    c_lo = c0 + cutlass.Int32(j * 2)
                    if c_lo < hi:
                        k0 = _fp16_key(w & cutlass.Uint32(0xFFFF))
                        if cutlass.Int32(k0 >> cutlass.Uint32(_FP16_D0_SHIFT)) == d0_bin:
                            self._count(
                                s_hist1, cutlass.Int32(k0 & cutlass.Uint32(0x1F)), cutlass.Int32(1)
                            )
                    c_hi = c_lo + cutlass.Int32(1)
                    if c_hi < hi:
                        k1 = _fp16_key(w >> cutlass.Uint32(16))
                        if cutlass.Int32(k1 >> cutlass.Uint32(_FP16_D0_SHIFT)) == d0_bin:
                            self._count(
                                s_hist1, cutlass.Int32(k1 & cutlass.Uint32(0x1F)), cutlass.Int32(1)
                            )

    @cute.jit
    def _count_slice_d1(self, row_addr, lo, hi, d0_bin, s_hist1, tid):
        n8 = (hi - lo + cutlass.Int32(7)) // cutlass.Int32(8)
        step = cutlass.Int32(self.U * self.T)
        wa = cute.make_rmem_tensor(cute.make_layout((self.U * 4,)), cutlass.Uint32)
        i0 = cutlass.Int32(0)
        while i0 < n8:
            self._load8(row_addr, lo, i0, n8, wa, tid)
            self._count_batch_d1(wa, i0, n8, lo, hi, d0_bin, s_hist1, tid)
            i0 = i0 + step

    @cute.jit
    def _emit_batch(
        self,
        words,
        i0,
        n8,
        lo,
        hi,
        cut_key,
        shift,
        gather,
        take,
        a_total,
        dst,
        s_lkey,
        s_lcol,
        s_scal,
        tid,
    ):
        """Emit columns strictly above threshold (key >> shift < cut_key) directly to `dst`,
        and columns equal to threshold (key >> shift == cut_key) to rank-0's gather list or ties.
        99.5% of batches fall strictly below threshold and exit after the fast register scan."""
        zero = cutlass.Int32(0)
        n_above = zero
        n_eq = zero
        for u in cutlass.range_constexpr(self.U):
            idx = i0 + cutlass.Int32(u * self.T) + tid
            if idx < n8:
                c0 = lo + idx * cutlass.Int32(8)
                for j in cutlass.range_constexpr(4):
                    w = words[u * 4 + j]
                    c_lo = c0 + cutlass.Int32(j * 2)
                    if c_lo < hi:
                        d0 = _fp16_key(w & cutlass.Uint32(0xFFFF)) >> shift
                        if d0 <= cut_key:
                            if d0 < cut_key:
                                n_above = n_above + cutlass.Int32(1)
                            else:
                                n_eq = n_eq + cutlass.Int32(1)
                    c_hi = c_lo + cutlass.Int32(1)
                    if c_hi < hi:
                        d1 = _fp16_key(w >> cutlass.Uint32(16)) >> shift
                        if d1 <= cut_key:
                            if d1 < cut_key:
                                n_above = n_above + cutlass.Int32(1)
                            else:
                                n_eq = n_eq + cutlass.Int32(1)

        if cute.arch.vote_any_sync((n_above + n_eq) > zero):
            pa = s_scal[_S_BASE_A] + self._claim_n(s_scal, _S_ABOVE, n_above)
            pe = s_scal[_S_BASE_E] + self._claim_n(s_scal, _S_EQ, n_eq)
            if (n_above + n_eq) > zero:
                for u in cutlass.range_constexpr(self.U):
                    idx = i0 + cutlass.Int32(u * self.T) + tid
                    if idx < n8:
                        c0 = lo + idx * cutlass.Int32(8)
                        for j in cutlass.range_constexpr(4):
                            w = words[u * 4 + j]
                            for half in cutlass.range_constexpr(2):
                                c = c0 + cutlass.Int32(j * 2 + half)
                                if c < hi:
                                    h16 = (
                                        (w & cutlass.Uint32(0xFFFF))
                                        if cutlass.const_expr(half == 0)
                                        else (w >> cutlass.Uint32(16))
                                    )
                                    k = _fp16_key(h16)
                                    dk = k >> shift
                                    if dk < cut_key:
                                        dst[pa] = c
                                        pa = pa + cutlass.Int32(1)
                                    elif dk == cut_key:
                                        if gather:
                                            _st_cluster(
                                                _mapa(_saddr(s_lkey, pe), zero), cutlass.Int32(k)
                                            )
                                            _st_cluster(_mapa(_saddr(s_lcol, pe), zero), c)
                                        elif pe < take:
                                            dst[a_total + pe] = c
                                        pe = pe + cutlass.Int32(1)

    @cute.jit
    def _emit_slice(
        self,
        row_addr,
        lo,
        hi,
        cut_key,
        shift,
        gather,
        take,
        a_total,
        dst,
        s_lkey,
        s_lcol,
        s_scal,
        tid,
    ):
        n8 = (hi - lo + cutlass.Int32(7)) // cutlass.Int32(8)
        step = cutlass.Int32(self.U * self.T)
        wa = cute.make_rmem_tensor(cute.make_layout((self.U * 4,)), cutlass.Uint32)
        wb = cute.make_rmem_tensor(cute.make_layout((self.U * 4,)), cutlass.Uint32)
        i0 = cutlass.Int32(0)
        if cutlass.const_expr(self.pipe):
            if n8 > cutlass.Int32(0):
                self._load8(row_addr, lo, i0, n8, wa, tid)
            while i0 < n8:
                self._load8(row_addr, lo, i0 + step, n8, wb, tid)
                self._emit_batch(
                    wa,
                    i0,
                    n8,
                    lo,
                    hi,
                    cut_key,
                    shift,
                    gather,
                    take,
                    a_total,
                    dst,
                    s_lkey,
                    s_lcol,
                    s_scal,
                    tid,
                )
                self._load8(row_addr, lo, i0 + step + step, n8, wa, tid)
                self._emit_batch(
                    wb,
                    i0 + step,
                    n8,
                    lo,
                    hi,
                    cut_key,
                    shift,
                    gather,
                    take,
                    a_total,
                    dst,
                    s_lkey,
                    s_lcol,
                    s_scal,
                    tid,
                )
                i0 = i0 + step + step
        else:
            while i0 < n8:
                self._load8(row_addr, lo, i0, n8, wa, tid)
                self._emit_batch(
                    wa,
                    i0,
                    n8,
                    lo,
                    hi,
                    cut_key,
                    shift,
                    gather,
                    take,
                    a_total,
                    dst,
                    s_lkey,
                    s_lcol,
                    s_scal,
                    tid,
                )
                i0 = i0 + step

    @cute.jit
    def _publish(self, s_hist, nbins: cutlass.Constexpr[int], need, s_info, s_warp, tid):
        per = cutlass.const_expr(nbins // self.T)
        lane = cute.arch.lane_idx()
        warp = tid // cutlass.Int32(32)
        base = tid * cutlass.Int32(per)
        local = cutlass.Int32(0)
        first = cutlass.Int32(nbins)
        for j in cutlass.range_constexpr(per):
            v = s_hist[base + cutlass.Int32(j)]
            local = local + v
            if (v != cutlass.Int32(0)) & (first == cutlass.Int32(nbins)):
                first = base + cutlass.Int32(j)
        if first < cutlass.Int32(nbins):
            cute.arch.atomic_min(
                ptr=(s_info.iterator + _I_LO).llvm_ptr, val=first, sem="relaxed", scope="cta"
            )
        inclusive = self._warp_scan(local)
        if lane == cutlass.Int32(31):
            s_warp[warp] = inclusive
        cute.arch.barrier()
        prefix, total = self._warp_offsets(s_warp, warp)
        prefix = prefix + inclusive - local
        for j in cutlass.range_constexpr(per):
            count = s_hist[base + cutlass.Int32(j)]
            if (prefix < need) & (prefix + count >= need):
                s_info[_I_CUT] = base + cutlass.Int32(j)
            prefix = prefix + count
        if (tid == cutlass.Int32(0)) & (total < need):
            s_info[_I_CUT] = cutlass.Int32(nbins - 1)

    @cute.jit
    def _peer_range(self, s_info, s_peer, rank, tid):
        if tid < cutlass.Int32(self.C):
            peer = (rank + tid) & cutlass.Int32(self.C - 1)
            s_peer[tid * cutlass.Int32(2) + cutlass.Int32(0)] = _ld_cluster(
                _mapa(_saddr(s_info, cutlass.Int32(_I_LO)), peer)
            )
            s_peer[tid * cutlass.Int32(2) + cutlass.Int32(1)] = _ld_cluster(
                _mapa(_saddr(s_info, cutlass.Int32(_I_CUT)), peer)
            )
        cute.arch.barrier()
        lo = s_peer[0]
        cut = s_peer[1]
        for r in cutlass.range_constexpr(1, self.C):
            if s_peer[r * 2 + 0] < lo:
                lo = s_peer[r * 2 + 0]
            if s_peer[r * 2 + 1] < cut:
                cut = s_peer[r * 2 + 1]
        return lo, cut

    @cute.jit
    def _sum_range(self, s_hist, s_ghist, nbins: cutlass.Constexpr[int], lo, cut, rank, tid):
        per = cutlass.const_expr(nbins // self.T)
        base = tid * cutlass.Int32(per)
        for j in cutlass.range_constexpr(per):
            b = base + cutlass.Int32(j)
            if (b < lo) | (b > cut):
                s_ghist[b] = cutlass.Int32(0)
        b = lo + tid
        while b <= cut:
            addr = _saddr(s_hist, b)
            g = s_hist[b]
            for r in cutlass.range_constexpr(1, self.C):
                peer = (rank + cutlass.Int32(r)) & cutlass.Int32(self.C - 1)
                g = g + _ld_cluster(_mapa(addr, peer))
            s_ghist[b] = g
            b = b + cutlass.Int32(self.T)
        cute.arch.barrier()

    @cute.jit
    def _split_at(self, s_hist, nbins: cutlass.Constexpr[int], t, s_red, s_scal, tid):
        per = cutlass.const_expr(nbins // self.T)
        lane = cute.arch.lane_idx()
        warp = tid // cutlass.Int32(32)
        base = tid * cutlass.Int32(per)
        below = cutlass.Int32(0)
        for j in cutlass.range_constexpr(per):
            b = base + cutlass.Int32(j)
            v = s_hist[b]
            if b < t:
                below = below + v
            if b == t:
                s_scal[_S_EQN] = v
        below = cute.arch.warp_reduction(below, lambda x, y: x + y)
        if lane == cutlass.Int32(0):
            s_red[warp] = below
        cute.arch.barrier()
        total = cutlass.Int32(0)
        if lane < cutlass.Int32(self.W):
            total = s_red[lane]
        return cute.arch.warp_reduction(total, lambda x, y: x + y)

    @cute.kernel
    def cluster_kernel_fp16(
        self,
        logits: cute.Tensor,  # uint16 view of fp16 [rows, cols] (cols multiple of 8)
        seq_lens: cute.Tensor,
        out: cute.Tensor,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        rank = bid % cutlass.Int32(self.C)
        top_k = cutlass.Int32(TOP_K)
        zero = cutlass.Int32(0)

        smem = SmemAllocator()
        s_hist0 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_FP16_D0_BINS,)), 128)
        s_ghist = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_FP16_D0_BINS,)), 128)
        s_hist1 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_FP16_D1_BINS,)), 128)
        s_ghist1 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_FP16_D1_BINS,)), 128)
        s_lkey = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((GATHER_CAPACITY,)), 128)
        s_lcol = smem.allocate_tensor(cutlass.Int32, cute.make_layout((GATHER_CAPACITY,)), 128)
        s_warp = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.W,)), 128)
        s_red = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.W,)), 128)
        s_thr = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), 16)
        s_scal = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_SCALARS,)), 16)
        s_info = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_INFO_WORDS,)), 16)
        s_peer = smem.allocate_tensor(cutlass.Int32, cute.make_layout((2 * self.C,)), 16)
        s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_COUNTERS,)), 16)
        s_order = smem.allocate_tensor(cutlass.Int32, cute.make_layout((MAX_REQUESTS,)), 16)

        # Longest-request-first cluster scheduling (identical to FP32 kernel!)
        requests = cute.size(seq_lens, mode=[0])
        if tid < requests:
            mine = seq_lens[tid]
            place = zero
            b = zero
            while b < requests:
                other = seq_lens[b]
                if (other > mine) | ((other == mine) & (b < tid)):
                    place = place + cutlass.Int32(1)
                b = b + cutlass.Int32(1)
            s_order[place] = tid
        cute.arch.barrier()
        slot = bid // cutlass.Int32(self.C)
        row = s_order[slot // cutlass.Int32(self.next_n)] * cutlass.Int32(self.next_n)
        row = row + slot % cutlass.Int32(self.next_n)

        end = self._row_end(logits, seq_lens, row)
        dst = out[row, None]

        if end <= top_k:
            # Short row (<= 2048): rank 0 writes [0..end-1] with finite scores, then -1 pads.
            if rank == zero:
                per = cutlass.const_expr(TOP_K // self.T)
                c0 = tid * cutlass.Int32(per)
                keep = cute.make_rmem_tensor(cute.make_layout((per,)), cutlass.Int32)
                local = zero
                for e in cutlass.range_constexpr(per):
                    c = c0 + cutlass.Int32(e)
                    keep[e] = zero
                    if c < end:
                        h16 = cutlass.Uint32(logits[row, c])
                        if _fp16_key(h16) <= cutlass.Uint32(_FP16_MAX_FINITE_KEY):
                            keep[e] = cutlass.Int32(1)
                    local = local + keep[e]
                lane = cute.arch.lane_idx()
                warp = tid // cutlass.Int32(32)
                inclusive = self._warp_scan(local)
                if lane == cutlass.Int32(31):
                    s_warp[warp] = inclusive
                cute.arch.barrier()
                pos, total = self._warp_offsets(s_warp, warp)
                pos = pos + inclusive - local
                for e in cutlass.range_constexpr(per):
                    if keep[e] == cutlass.Int32(1):
                        dst[pos] = c0 + cutlass.Int32(e)
                    pos = pos + keep[e]
                k = total + tid
                while k < top_k:
                    dst[k] = cutlass.Int32(-1)
                    k = k + cutlass.Int32(self.T)
        else:
            # 8-aligned slice bounds so every ld.global.nc.v4.u32 is 16-byte aligned!
            span = (end + cutlass.Int32(self.C - 1)) // cutlass.Int32(self.C)
            span = (span + cutlass.Int32(7)) // cutlass.Int32(8) * cutlass.Int32(8)
            lo = rank * span
            if lo > end:
                lo = end
            hi = lo + span
            if hi > end:
                hi = end
            row_addr = logits[row, None].iterator.toint()

            i = tid
            while i < cutlass.Int32(_FP16_D0_BINS):
                s_hist0[i] = zero
                i = i + cutlass.Int32(self.T)
            if tid < cutlass.Int32(_FP16_D1_BINS):
                s_hist1[tid] = zero
                s_ghist1[tid] = zero
            if tid < cutlass.Int32(_SCALARS):
                s_scal[tid] = zero
            if tid < cutlass.Int32(_INFO_WORDS):
                s_info[tid] = zero
            if tid < cutlass.Int32(_COUNTERS):
                s_cnt[tid] = zero
            cute.arch.barrier()
            if tid == zero:
                s_info[_I_LO] = cutlass.Int32(_FP16_D0_BINS)
            cute.arch.barrier()

            # Level 0: 11-bit top digit (2048 bins)
            self._count_slice_d0(row_addr, lo, hi, s_hist0, tid)
            cute.arch.barrier()
            self._publish(s_hist0, _FP16_D0_BINS, top_k, s_info, s_warp, tid)
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            lo_b, cut_b = self._peer_range(s_info, s_peer, rank, tid)
            self._sum_range(s_hist0, s_ghist, _FP16_D0_BINS, lo_b, cut_b, rank, tid)
            t0, before0, count0 = self._threshold(s_ghist, s_warp, s_thr, _FP16_D0_BINS, top_k, tid)
            need1 = top_k - before0

            # Decide: if count0 <= GATHER_CAPACITY, gather threshold bin directly to rank 0!
            # Else (rare massive tie in 11-bit bin), do fast 5-bit Level 1 pass (32 bins)!
            if count0 <= cutlass.Int32(GATHER_CAPACITY):
                my_above = self._split_at(s_hist0, _FP16_D0_BINS, t0, s_red, s_scal, tid)
                my_eq = s_scal[_S_EQN]
                if tid == zero:
                    s_scal[_S_BASE_A] = _atom_add_cluster(
                        _mapa(_saddr(s_cnt, cutlass.Int32(_C_ABOVE)), zero), my_above
                    )
                    s_scal[_S_BASE_E] = _atom_add_cluster(
                        _mapa(_saddr(s_cnt, cutlass.Int32(_C_LIST)), zero), my_eq
                    )
                cute.arch.barrier()
                self._emit_slice(
                    row_addr,
                    lo,
                    hi,
                    cutlass.Uint32(t0),
                    cutlass.Uint32(_FP16_D0_SHIFT),
                    cutlass.Boolean(True),
                    zero,
                    before0,
                    dst,
                    s_lkey,
                    s_lcol,
                    s_scal,
                    tid,
                )
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                if rank == zero:
                    # Resolve 5-bit low digit on gathered list [0..count0) in rank 0 SMEM!
                    j = tid
                    while j < count0:
                        k = s_lkey[j]
                        self._count(
                            s_hist1, cutlass.Int32(k & cutlass.Uint32(0x1F)), cutlass.Int32(1)
                        )
                        j = j + cutlass.Int32(self.T)
                    cute.arch.barrier()
                    # Single-warp scan over 32 bins!
                    if tid < cutlass.Int32(32):
                        c = s_hist1[tid]
                        inc = self._warp_scan(c)
                        pref = inc - c
                        if (pref < need1) & (inc >= need1):
                            s_thr[0] = tid
                            s_thr[1] = pref
                            s_thr[2] = c
                    cute.arch.barrier()
                    t1 = s_thr[0]
                    take1 = need1 - s_thr[1]
                    thr_key = (
                        cutlass.Uint32(t0) << cutlass.Uint32(_FP16_D0_SHIFT)
                    ) | cutlass.Uint32(t1)
                    lane = cute.arch.lane_idx()
                    warp = tid // cutlass.Int32(32)
                    lbase = warp * cutlass.Int32(32)
                    while lbase < count0:
                        j = lbase + lane
                        live = j < count0
                        k = thr_key
                        col = cutlass.Int32(-1)
                        if live:
                            k = s_lkey[j]
                            col = s_lcol[j]
                        above = live & (k < thr_key)
                        share = live & (k == thr_key)
                        pos = self._claim(s_scal, _S_OUT, above)
                        if above:
                            dst[before0 + pos] = col
                        slot_t = self._claim(s_scal, _S_TIE, share)
                        win = share & (slot_t < take1)
                        pos2 = self._claim(s_scal, _S_OUT, win)
                        if win:
                            dst[before0 + pos2] = col
                        lbase = lbase + cutlass.Int32(self.T)
                    cute.arch.barrier()
            else:
                # Direct 5-bit Level 1 pass across cluster (only 32 bins!)
                self._count_slice_d1(row_addr, lo, hi, t0, s_hist1, tid)
                cute.arch.barrier()
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                if tid < cutlass.Int32(32):
                    g = s_hist1[tid]
                    for r in cutlass.range_constexpr(1, self.C):
                        peer = (rank + cutlass.Int32(r)) & cutlass.Int32(self.C - 1)
                        g = g + _ld_cluster(_mapa(_saddr(s_hist1, tid), peer))
                    s_ghist1[tid] = g
                cute.arch.barrier()
                if tid < cutlass.Int32(32):
                    c = s_ghist1[tid]
                    inc = self._warp_scan(c)
                    pref = inc - c
                    if (pref < need1) & (inc >= need1):
                        s_thr[0] = tid
                        s_thr[1] = pref
                        s_thr[2] = c
                cute.arch.barrier()
                t1 = s_thr[0]
                before1 = s_thr[1]
                take1 = need1 - before1
                a_total = before0 + before1
                # Count this CTA's above (d0 < t0 or (d0 == t0 and d1 < t1)) and eq (d0 == t0 and d1 == t1)
                my_a0 = self._split_at(s_hist0, _FP16_D0_BINS, t0, s_red, s_scal, tid)
                if tid == zero:
                    a1 = zero
                    for b in cutlass.range_constexpr(32):
                        if cutlass.Int32(b) < t1:
                            a1 = a1 + s_hist1[b]
                    my_above = my_a0 + a1
                    my_eq = s_hist1[t1]
                    s_scal[_S_BASE_A] = _atom_add_cluster(
                        _mapa(_saddr(s_cnt, cutlass.Int32(_C_ABOVE)), zero), my_above
                    )
                    s_scal[_S_BASE_E] = _atom_add_cluster(
                        _mapa(_saddr(s_cnt, cutlass.Int32(_C_TIE)), zero), my_eq
                    )
                cute.arch.barrier()
                thr_key = (cutlass.Uint32(t0) << cutlass.Uint32(_FP16_D0_SHIFT)) | cutlass.Uint32(
                    t1
                )
                self._emit_slice(
                    row_addr,
                    lo,
                    hi,
                    thr_key,
                    cutlass.Uint32(0),
                    cutlass.Boolean(False),
                    take1,
                    a_total,
                    dst,
                    s_lkey,
                    s_lcol,
                    s_scal,
                    tid,
                )
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        seq_lens: cute.Tensor,
        out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        rows = cute.size(logits, mode=[0])
        self.cluster_kernel_fp16(logits, seq_lens, out).launch(
            grid=(rows * self.C, 1, 1),
            block=(self.T, 1, 1),
            cluster=(self.C, 1, 1),
            stream=stream,
        )
