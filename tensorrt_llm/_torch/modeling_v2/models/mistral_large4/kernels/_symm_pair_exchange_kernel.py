# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-CTA 3-slot MNNVL ``symm_mem`` multicast pair-exchange kernel for vocab-parallel argmax.

Replaces ``AllReduce(AUTO)`` + ``_reduce_pairs_kernel`` in ``SoftcapVocabParallelHead`` and
``rnn_markov_chain_tokens``:
1. Reduces this rank's local ``splits`` ``(val, global_idx)`` pairs per row to one pair in warp
   registers (exact ``torch.argmax`` NaN and lowest-index tie order).
2. Publishes each row's 16-byte ``(val_bits, gidx, slot_tag, 0)`` record via 1-shot
   ``multimem.st.relaxed.sys.global.v4.f32`` into a 3-slot ``symm_mem`` workspace.
3. Polls all ``world`` peers with ``ld.acquire.sys.global.v4.u32`` (sentinel ``0xFFFFFFFF`` in
   ``gidx/slot_tag/pad`` so even ``-NaN`` payload bits ``0xFFFFFFFF`` are safe), reduces across
   ranks in warp registers, and writes ``out_pairs[row, 0:2]`` (and optionally ``out_tokens[row]``).
4. Clears ``clear_slot = (cur_slot + 2) % 3`` (covering ``clear_rows`` rows) after a CTA barrier,
   issues ``fence.acq_rel.sys``, and advances the device slot counter.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir as _ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

PING_PONG = 3
STATE_WORDS = 8
_STATE_SLOT = 0
_STATE_SLOT_ROWS = 1  # slots 1, 2, 3
SENTINEL_U32 = 0xFFFFFFFF
SENTINEL_I32 = -1
NUM_THREADS = 256
NUM_WARPS = NUM_THREADS // 32


@dsl_user_op
def _multimem_st_relaxed_sys_v4_u32(mc_addr, w0, w1, w2, w3, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(mc_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
        ],
        "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_relaxed_sys_v4_u32(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
        ],
        "st.relaxed.sys.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_acquire_sys_v4_u32(addr, *, loc=None, ip=None):
    ret = llvm.inline_asm(
        _ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.acquire.sys.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Uint32(llvm.extractvalue(T.i32(), ret, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _fence_acq_rel_sys(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.sys;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _f32_to_u32(x):
    return cutlass.Uint32(llvm.bitcast(cutlass.Uint32.mlir_type, x.ir_value()))


@cute.jit
def _u32_to_f32(x):
    return cutlass.Float32(llvm.bitcast(cutlass.Float32.mlir_type, x.ir_value()))


@cute.jit
def _argmax_combine(val_a, idx_a, val_b, idx_b):
    """Exact ``torch.argmax`` order: NaN beats any number, equal values go to lower index."""
    nan_a = val_a != val_a
    nan_b = val_b != val_b
    take_a = cutlass.Boolean(False)
    if nan_a:
        take_a = (not nan_b) | (idx_a < idx_b)
    elif not nan_b:
        take_a = (val_a > val_b) | ((val_a == val_b) & (idx_a < idx_b))
    out_v = val_b
    out_i = idx_b
    if take_a:
        out_v = val_a
        out_i = idx_a
    return out_v, out_i


class SymmPairExchangeKernel:
    """1-CTA 3-slot MNNVL multicast pair-exchange + exact argmax reduction."""

    def __init__(
        self,
        tp_rank: int,
        world_size: int,
        max_rows: int,
        use_multicast: bool = True,
        use_pdl: bool = False,
    ):
        assert 2 <= world_size <= 32
        self.tp_rank = int(tp_rank)
        self.world = int(world_size)
        self.max_rows = int(max_rows)
        self.use_mc = bool(use_multicast)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def _warp_argmax(self, val, idx, width: cutlass.Constexpr[int]):
        lane = cute.arch.lane_idx()
        off = width // 2
        while off >= 1:
            ov = cute.arch.shuffle_sync(val, lane ^ cutlass.Int32(off))
            oi = cute.arch.shuffle_sync(idx, lane ^ cutlass.Int32(off))
            val, idx = _argmax_combine(val, idx, ov, oi)
            off = off // 2
        return val, idx

    @cute.kernel
    def kernel(
        self,
        local_pairs: cute.Tensor,
        splits: cutlass.Int32,
        out_pairs: cute.Tensor,
        out_tokens: cute.Tensor,
        write_tokens: cutlass.Int32,
        uc_buf: cute.Tensor,
        peer_ptrs: cute.Tensor,
        state: cute.Tensor,
        mc_base: cutlass.Int64,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        tid, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        warp = tid // cutlass.Int32(32)
        zero = cutlass.Int32(0)
        rows = cute.size(local_pairs, mode=[0])
        neg_inf = _u32_to_f32(cutlass.Uint32(0xFF800000))
        int32_max = cutlass.Int32(0x7FFFFFFF)
        sentinel = cutlass.Uint32(SENTINEL_U32)

        slot_ptr = (state.iterator + cutlass.Int64(_STATE_SLOT)).llvm_ptr
        cur_slot = cute.arch.load(slot_ptr, cutlass.Int32, sem="acquire", scope="gpu")
        clear_slot = (cur_slot + cutlass.Int32(2)) % cutlass.Int32(PING_PONG)
        clear_rows_ptr = (
            state.iterator + cutlass.Int64(_STATE_SLOT_ROWS) + cutlass.Int64(clear_slot)
        ).llvm_ptr
        clear_rows = cute.arch.load(clear_rows_ptr, cutlass.Int32, sem="acquire", scope="gpu")

        # Step 1: Reduce local splits per row and 1-shot multicast publish to all peers.
        row = warp
        while row < rows:
            best_v = neg_inf
            best_i = int32_max
            s = lane
            while s < splits:
                v = local_pairs[row, s * cutlass.Int32(2)]
                gi = cutlass.Int32(local_pairs[row, s * cutlass.Int32(2) + cutlass.Int32(1)])
                best_v, best_i = _argmax_combine(best_v, best_i, v, gi)
                s = s + cutlass.Int32(32)
            best_v, best_i = self._warp_argmax(best_v, best_i, 32)
            if lane == zero:
                off = (
                    (cutlass.Int64(cur_slot) * cutlass.Int64(self.max_rows) + cutlass.Int64(row))
                    * cutlass.Int64(self.world)
                    + cutlass.Int64(self.tp_rank)
                ) * cutlass.Int64(16)
                w0 = _f32_to_u32(best_v)
                w1 = cutlass.Uint32(best_i)
                w2 = cutlass.Uint32(cur_slot)
                w3 = cutlass.Uint32(0)
                if cutlass.const_expr(self.use_mc):
                    _multimem_st_relaxed_sys_v4_u32(mc_base + off, w0, w1, w2, w3)
                else:
                    for peer in cutlass.range_constexpr(self.world):
                        _st_relaxed_sys_v4_u32(peer_ptrs[peer] + off, w0, w1, w2, w3)
            row = row + cutlass.Int32(NUM_WARPS)

        # Step 2: Poll all W peers per row in parallel warp lanes and reduce globally.
        uc_base = uc_buf.iterator.toint()
        row = warp
        while row < rows:
            pv = neg_inf
            pi = int32_max
            if lane < cutlass.Int32(self.world):
                peer = (cutlass.Int32(self.tp_rank) + lane) % cutlass.Int32(self.world)
                addr = uc_base + (
                    (cutlass.Int64(cur_slot) * cutlass.Int64(self.max_rows) + cutlass.Int64(row))
                    * cutlass.Int64(self.world)
                    + cutlass.Int64(peer)
                ) * cutlass.Int64(16)
                w0, w1, w2, w3 = _ld_acquire_sys_v4_u32(addr)
                while (w1 == sentinel) | (w2 == sentinel) | (w3 == sentinel):
                    w0, w1, w2, w3 = _ld_acquire_sys_v4_u32(addr)
                pv = _u32_to_f32(w0)
                pi = cutlass.Int32(w1)
            pv, pi = self._warp_argmax(pv, pi, 32)
            if lane == zero:
                out_pairs[row, zero] = pv
                out_pairs[row, cutlass.Int32(1)] = cutlass.Float32(pi)
                if write_tokens != zero:
                    out_tokens[row] = cutlass.Int64(pi)
            row = row + cutlass.Int32(NUM_WARPS)

        # Step 3: CTA barrier ensures every warp finished polling cur_slot -> safe to clear clear_slot.
        cute.arch.barrier()
        total_clear = clear_rows * cutlass.Int32(self.world)
        clear_base = uc_base + cutlass.Int64(clear_slot) * cutlass.Int64(
            self.max_rows * self.world
        ) * cutlass.Int64(16)
        cidx = tid
        while cidx < total_clear:
            _st_relaxed_sys_v4_u32(
                clear_base + cutlass.Int64(cidx) * cutlass.Int64(16),
                sentinel,
                sentinel,
                sentinel,
                sentinel,
            )
            cidx = cidx + cutlass.Int32(NUM_THREADS)
        _fence_acq_rel_sys()
        cute.arch.barrier()
        if tid == zero:
            cur_rows_ptr = (
                state.iterator + cutlass.Int64(_STATE_SLOT_ROWS) + cutlass.Int64(cur_slot)
            ).llvm_ptr
            next_slot = (cur_slot + cutlass.Int32(1)) % cutlass.Int32(PING_PONG)
            cute.arch.store(cur_rows_ptr, rows, sem="release", scope="gpu")
            cute.arch.store(slot_ptr, next_slot, sem="release", scope="gpu")

    @cute.jit
    def __call__(
        self,
        local_pairs: cute.Tensor,
        splits: cutlass.Int32,
        out_pairs: cute.Tensor,
        out_tokens: cute.Tensor,
        write_tokens: cutlass.Int32,
        uc_buf: cute.Tensor,
        peer_ptrs: cute.Tensor,
        state: cute.Tensor,
        mc_base: cutlass.Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            local_pairs,
            splits,
            out_pairs,
            out_tokens,
            write_tokens,
            uc_buf,
            peer_ptrs,
            state,
            mc_base,
        ).launch(
            grid=(1, 1, 1),
            block=(NUM_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )


SymmPairExchangeKernel.kernel.set_name_prefix(
    SymmPairExchangeKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)
