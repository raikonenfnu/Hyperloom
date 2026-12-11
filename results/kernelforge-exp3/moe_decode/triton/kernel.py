"""Routed MXFP4 expert projections for small Muse Spark verify batches."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.moe.mxfp4_compact_a4_moe import compact_a4_experts
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import cdna4
from triton.experimental.gluon.language.amd.cdna4 import async_copy


@gluon.jit
def _route_add(a, b):
    return a + b


@gluon.jit
def _compact_routes(
    IDS, SORTED, BLOCKS,
    M: gl.constexpr, START: gl.constexpr, E: gl.constexpr,
    ROW_STRIDE: gl.constexpr, SLOT_STRIDE: gl.constexpr,
    S: gl.constexpr, NB: gl.constexpr, NB_PADDED: gl.constexpr,
):
    L: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    SHARED: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    slot = gl.arange(0, S, layout=L)
    expert = gl.load(
        IDS + (slot // 8) * ROW_STRIDE + (slot % 8) * SLOT_STRIDE,
        slot < M * 8, other=START + E,
    ) - START
    local = (expert >= 0) & (expert < E)
    expert = gl.where(local, expert, 0)

    # The atomic increment returns a unique rank within the local expert.
    # Both projections carry the original slot, so the ranks need no sort.
    counters = gl.allocate_shared_memory(gl.int32, [E], SHARED, gl.full((E,), 0, gl.int32, L))
    rank = counters.atomic_scatter_add(gl.full((S,), 1, gl.int32, L), expert, 0, local)
    counts = counters.load(L)
    blocks = (counts + 15) // 16
    # At most 128 routes contribute to the scan, so the low byte holds
    # the route prefix without carrying into the block prefix.
    prefix = gl.associative_scan((blocks << 8) | counts, 0, _route_add)
    block_end = prefix >> 8
    route_start = (prefix & 255) - counts
    counters.store(route_start)
    gl.store(SORTED + counters.gather(expert, 0) + rank, slot, local)

    idx = gl.arange(0, E, layout=L)
    tail = gl.arange(0, NB_PADDED, layout=L)
    gl.store(BLOCKS + tail, 0, (tail >= gl.sum(blocks, 0)) & (tail < NB))
    for b in range(gl.max(blocks, 0)):
        length = gl.minimum(counts - b * 16, 16)
        start = route_start + b * 16
        meta = idx | (length << 6) | (start << 11)
        gl.store(BLOCKS + block_end - blocks + b, meta, b < blocks)


@triton.jit
def _load_w(W, n0, k0, BN: tl.constexpr, KB: tl.constexpr):
    # Both weight formats group 16 output columns and 16 packed K bytes.
    # Read those groups contiguously before forming the dot operand.
    g = tl.arange(0, BN // 16)
    kc = tl.arange(0, KB // 16)
    r = tl.arange(0, 16)
    b = tl.arange(0, 16)
    offset = (
        ((n0 // 16 + g) * 32768)[:, None, None, None]
        + ((k0 // 16 + kc) * 256)[None, :, None, None]
        + (r * 16)[None, None, :, None]
        + b[None, None, None, :]
    )
    x = tl.permute(tl.load(W + offset, cache_modifier=".cg"), (1, 3, 0, 2))
    return tl.reshape(x, (KB, BN))


@triton.jit
def _s_offset(n, c):
    # E8M0 layout: [N/32, K/256, 4 scale columns, 16 rows,
    # 2 scale-column halves, 2 row halves].
    n2, c2 = n[:, None], c[None, :]
    return (
        ((((n2 // 32) * 16 + c2 // 8) * 4 + c2 % 4) * 16 + n2 % 16) * 4
        + ((c2 % 8) // 4) * 2
        + (n2 % 32) // 16
    )


@triton.jit
def _down_projection(
    A, AS, W, WS, SORTED, BLOCKS, Y,
    BN: tl.constexpr, BK: tl.constexpr,
):
    n_block, expert_block = tl.program_id(0), tl.program_id(1)
    meta = tl.load(BLOCKS + expert_block)
    if meta != 0:
        # Each entry encodes the expert, route count, and first sorted slot.
        expert = meta & 63
        start = meta >> 11
        count = (meta >> 6) & 31
        r = tl.arange(0, 16)
        valid = r < count
        slot = tl.load(SORTED + start + r, valid, other=0)
        n = n_block * BN + tl.arange(0, BN)
        kp = tl.arange(0, BK // 2)
        ks = tl.arange(0, BK // 32)
        acc = tl.full((16, BN), 0, tl.float32)
        for tile in range(4096 // BK):
            a = tl.load(
                A + slot[:, None] * 2048 + tile * (BK // 2) + kp[None, :],
                valid[:, None], other=0,
            )
            asc = tl.load(
                AS + slot[:, None] * 128 + tile * (BK // 32) + ks[None, :],
                valid[:, None], other=127,
            )
            w = _load_w(W + expert * (4096 * 2048), n_block * BN, tile * (BK // 2), BN, BK // 2)
            ws = tl.load(WS + expert * (4096 * 128) + _s_offset(n, tile * (BK // 32) + ks))
            acc = tl.dot_scaled(a, asc, "e2m1", w, ws, "e2m1", acc)
        tl.store(Y + slot[:, None] * 4096 + n[None, :], acc, valid[:, None])


@gluon.jit
def _weight_offsets(n, k):
    # The preshuffle holds 16 consecutive K bytes for each of 16 output
    # columns. A 16x16x128 MFMA consumes exactly one such vector per lane.
    return (n[None, :] // 16) * 32768 + (n[None, :] % 16) * 16 + (
        (k[:, None] // 16) * 256 + k[:, None] % 16
    )


@gluon.jit
def _scale_offsets(n, k):
    return (n[:, None] // 32) * 4096 + (n[:, None] % 16) * 4 + (
        (k[None, :] // 8) * 256 + (k[None, :] % 4) * 64
        + ((k[None, :] % 8) // 4) * 2 + (n[:, None] % 32) // 16
    )


@gluon.jit
def _store_activation(
    Q, QS, gate, up, SORTED, start, count, n0, BN: gl.constexpr, BM: gl.constexpr,
    token_bits=None, expert=0,
):
    x = (gate * (1.0 / (1.0 + gl.exp(-gate))) * up).to(gl.bfloat16)
    L: gl.constexpr = gl.BlockedLayout([1, 8], [16, 4], [1, gl.num_warps()], [1, 0])
    x = gl.convert_layout(x, L)
    r = gl.arange(0, BM, layout=gl.SliceLayout(1, L))
    if token_bits is None:
        valid = r < count
        slot = gl.load(SORTED + start + r, valid, other=0)
    else:
        valid = gl.convert_layout(token_bits, gl.SliceLayout(1, L)) != 0
        slot = expert * BM + r
    evens, odds = gl.split(x.reshape(BM, BN // 32, 16, 2))
    amax = gl.max(gl.maximum(gl.abs(evens), gl.abs(odds)).to(gl.float32), 2)
    exponent = ((amax.to(gl.uint32, bitcast=True) + 0x200000) >> 23).to(gl.int32)
    scale = gl.maximum(exponent - 2, 0).to(gl.uint8)
    packed = cdna4.scaled_downcast(x, scale, "e2m1", axis=1)
    QL: gl.constexpr = packed.type.layout
    q = n0 // 2 + gl.arange(0, BN // 2, layout=gl.SliceLayout(0, QL))
    q_slot = gl.convert_layout(slot, gl.SliceLayout(1, QL))
    q_valid = gl.convert_layout(valid, gl.SliceLayout(1, QL))
    cdna4.buffer_store(packed, Q, q_slot[:, None] * 2048 + q[None, :], mask=q_valid[:, None])
    SL: gl.constexpr = scale.type.layout
    s = n0 // 32 + gl.arange(0, BN // 32, layout=gl.SliceLayout(0, SL))
    s_slot = gl.convert_layout(slot, gl.SliceLayout(1, SL))
    s_valid = gl.convert_layout(valid, gl.SliceLayout(1, SL))
    cdna4.buffer_store(scale, QS, s_slot[:, None] * 128 + s[None, :], mask=s_valid[:, None])


@gluon.jit
def _packed_scale_offsets(n0, BN: gl.constexpr, BK: gl.constexpr, DB: gl.constexpr):
    SBL_WORDS: gl.constexpr = cdna4.get_mfma_scale_layout(DB, [BN, BK // 64])
    n = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, SBL_WORDS))
    k = gl.arange(0, BK // 64, layout=gl.SliceLayout(0, SBL_WORDS))
    offset = (n[:, None] // 32) * 1024 + (n[:, None] % 16) + (
        (k[None, :] // 4) * 64 + (k[None, :] % 4) * 16
    )
    return offset, ((n % 32) // 16) * 8


@gluon.jit
def _load_weight_scales(WS, offset, shift, step, BN: gl.constexpr, SBL: gl.constexpr, PACK_SCALE: gl.constexpr):
    if PACK_SCALE:
        # Each word contains two K groups for each half of a 32-column tile.
        # Select the half, then place the two scale bytes in MFMA K order.
        words = cdna4.buffer_load(WS.to(gl.pointer_type(gl.uint32)), offset + step // 4)
        words = words >> shift[:, None]
        lo = words.to(gl.uint8)
        hi = (words >> 16).to(gl.uint8)
        scales = gl.join(lo, hi).permute((0, 2, 1)).reshape(BN, 8)
        return gl.convert_layout(scales, SBL, assert_trivial=True)
    else:
        return cdna4.buffer_load(WS, offset + step)


@gluon.jit
def _gate_up_tile(
    A, AS, W, WS, SORTED, OUT, OS, expert, start, count, n0,
    BN: gl.constexpr, PACK_SCALE: gl.constexpr, UNROLL: gl.constexpr, token_bits=None,
):
    BM: gl.constexpr = 16
    BK: gl.constexpr = 256
    MFMA: gl.constexpr = gl.amd.AMDMFMALayout(4, [16, 16, 128], True, [1, gl.num_warps()])
    DA: gl.constexpr = gl.DotOperandLayout(0, MFMA, 16)
    DB: gl.constexpr = gl.DotOperandLayout(1, MFMA, 16)
    AL: gl.constexpr = gl.to_linear_layout(DA, [BM, BK // 2])
    BL: gl.constexpr = gl.to_linear_layout(DB, [BK // 2, BN])
    SAL: gl.constexpr = cdna4.get_mfma_scale_layout(DA, [BM, BK // 32])
    SBL: gl.constexpr = cdna4.get_mfma_scale_layout(DB, [BN, BK // 32])

    ar = gl.arange(0, BM, layout=gl.SliceLayout(1, AL))
    ak = gl.arange(0, BK // 2, layout=gl.SliceLayout(0, AL))
    if token_bits is None:
        a_slot = gl.load(SORTED + start + ar, ar < count, other=0)
        a_row = a_slot // 8
    else:
        a_row = ar
    a_off = a_row[:, None] * 2048 + ak[None, :]

    sar = gl.arange(0, BM, layout=gl.SliceLayout(1, SAL))
    sak = gl.arange(0, BK // 32, layout=gl.SliceLayout(0, SAL))
    sa_off = gl.convert_layout(a_row, gl.SliceLayout(1, SAL))[:, None] * 128 + sak[None, :]

    bn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(0, BL))
    bk = gl.arange(0, BK // 2, layout=gl.SliceLayout(1, BL))
    b_off = _weight_offsets(bn, bk)
    if PACK_SCALE:
        sb_off, shift = _packed_scale_offsets(n0, BN, BK, DB)
    else:
        sbn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, SBL))
        sbk = gl.arange(0, BK // 32, layout=gl.SliceLayout(0, SBL))
        sb_off = _scale_offsets(sbn, sbk)
        shift = 0
    if token_bits is None:
        W += expert * (8192 * 2048)
        WS += expert * (8192 * 128)
        a_valid = ar[:, None] < count
        sa_valid = sar[:, None] < count
    else:
        # Keep the buffer descriptors uniform for the expert selected
        # from device IDs. Add its displacement to the vector offsets.
        b_off += expert * (8192 * 2048)
        sb_off += expert * (8192 * 128 // 4)
        a_valid = gl.convert_layout(token_bits, gl.SliceLayout(1, AL))[:, None] != 0
        sa_valid = gl.convert_layout(token_bits, gl.SliceLayout(1, SAL))[:, None] != 0
    gate = gl.zeros((BM, BN), gl.float32, MFMA)
    up = gl.zeros((BM, BN), gl.float32, MFMA)
    for k in tl.range(0, 4096 // BK, loop_unroll_factor=UNROLL):
        a = cdna4.buffer_load(A, a_off + k * (BK // 2), a_valid, other=0)
        sa = cdna4.buffer_load(AS, sa_off + k * (BK // 32), sa_valid, other=127)
        weight_offset = b_off + k * (BK * 8)
        w_gate = cdna4.buffer_load(W, weight_offset, cache=".cg")
        s_gate = _load_weight_scales(WS, sb_off, shift, k * BK, BN, SBL, PACK_SCALE)
        w_up = cdna4.buffer_load(W, weight_offset + 4096 * 2048, cache=".cg")
        s_up = _load_weight_scales(WS + 4096 * 128, sb_off, shift, k * BK, BN, SBL, PACK_SCALE)

        act = gl.convert_layout(a, DA, assert_trivial=True)
        w_gate = gl.convert_layout(w_gate, DB, assert_trivial=True)
        w_up = gl.convert_layout(w_up, DB, assert_trivial=True)
        gate = cdna4.mfma_scaled(act, sa, "e2m1", w_gate, s_gate, "e2m1", gate)
        up = cdna4.mfma_scaled(act, sa, "e2m1", w_up, s_up, "e2m1", up)
    _store_activation(OUT, OS, gate, up, SORTED, start, count, n0, BN, BM, token_bits, expert)


@gluon.jit
def _gate_up(
    A, AS, W, WS, SORTED, BLOCKS, OUT, OS,
    BN: gl.constexpr, PACK_SCALE: gl.constexpr, UNROLL: gl.constexpr,
):
    meta = gl.load(BLOCKS + gl.program_id(1))
    if meta != 0:
        expert = meta & 63
        start = meta >> 11
        count = (meta >> 6) & 31
        n0 = gl.program_id(0) * BN
        _gate_up_tile(
            A, AS, W, WS, SORTED, OUT, OS, expert, start, count, n0, BN, PACK_SCALE, UNROLL,
        )


@gluon.jit
def _down_projection_staged(
    A, AS, W, WS, SORTED, BLOCKS, Y, BN: gl.constexpr, RANKED: gl.constexpr = False,
):
    BK: gl.constexpr = 256
    if RANKED:
        # Ranked routing passes one presence word and one slot mask per token
        # for every live expert.
        expert = gl.program_id(1)
        present = (gl.load(BLOCKS) >> expert) & 1
    else:
        meta = gl.load(BLOCKS + gl.program_id(1))
        present = meta != 0
        expert = meta & 63
        start = meta >> 11
        count = (meta >> 6) & 31
    if present:
        n0 = gl.program_id(0) * BN
        MFMA: gl.constexpr = gl.amd.AMDMFMALayout(4, [16, 16, 128], True, [1, gl.num_warps()])
        DA: gl.constexpr = gl.DotOperandLayout(0, MFMA, 16)
        DB: gl.constexpr = gl.DotOperandLayout(1, MFMA, 16)
        AL: gl.constexpr = gl.to_linear_layout(DA, [16, BK // 2])
        BL: gl.constexpr = gl.to_linear_layout(DB, [BK // 2, BN])
        SAL: gl.constexpr = cdna4.get_mfma_scale_layout(DA, [16, BK // 32])
        SBL: gl.constexpr = cdna4.get_mfma_scale_layout(DB, [BN, BK // 32])
        COPY: gl.constexpr = gl.BlockedLayout([1, 16], [2048 // BK, BK // 32], [gl.num_warps(), 1], [1, 0])
        LDS: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])

        ar = gl.arange(0, 16, layout=gl.SliceLayout(1, COPY))
        ak = gl.arange(0, BK // 2, layout=gl.SliceLayout(0, COPY))
        if RANKED:
            slot = expert * 16 + ar
            valid = gl.load(SORTED + slot) != 0
        else:
            valid = ar < count
            slot = gl.load(SORTED + start + ar, valid, other=0)
        a_off = slot[:, None] * 2048 + ak[None, :]
        sr = gl.convert_layout(slot, gl.SliceLayout(1, SAL))
        s_valid = gl.convert_layout(valid, gl.SliceLayout(1, SAL))
        sk = gl.arange(0, BK // 32, layout=gl.SliceLayout(0, SAL))
        sa_off = sr[:, None] * 128 + sk[None, :]

        sb_off, shift = _packed_scale_offsets(n0, BN, BK, DB)
        bn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(0, BL))
        bk = gl.arange(0, BK // 2, layout=gl.SliceLayout(1, BL))
        w_off = _weight_offsets(bn, bk)
        W += expert * (4096 * 2048)
        WS += expert * (4096 * 128)
        acc = gl.zeros((16, BN), gl.float32, MFMA)

        # Stage the activation tile once per workgroup, then share it across
        # the waves computing different output columns.
        smem = gl.allocate_shared_memory(gl.uint8, [2, 16, BK // 2], LDS)
        async_copy.buffer_load_to_shared(smem.index(0), A, a_off, valid[:, None])
        async_copy.commit_group()
        for k in range(4096 // BK):
            w = cdna4.buffer_load(W, w_off + k * (BK * 8), cache=".cg")
            w = gl.convert_layout(w, DB, assert_trivial=True)
            asc = cdna4.buffer_load(AS, sa_off + k * (BK // 32), s_valid[:, None], other=127)
            ws = _load_weight_scales(WS, sb_off, shift, k * BK, BN, SBL, True)

            next_k = k + 1
            async_copy.buffer_load_to_shared(
                smem.index(next_k % 2), A, a_off + next_k * (BK // 2),
                valid[:, None] & (next_k < 4096 // BK),
            )
            async_copy.commit_group()
            async_copy.wait_group(1)
            gl.barrier()
            a = async_copy.load_shared_relaxed(smem.index(k % 2), AL)
            a = gl.convert_layout(a, DA, assert_trivial=True)
            acc = cdna4.mfma_scaled(a, asc, "e2m1", w, ws, "e2m1", acc)
        async_copy.wait_group(0)

        YL: gl.constexpr = gl.to_linear_layout(MFMA, [16, BN])
        n = n0 + gl.arange(0, BN, layout=gl.SliceLayout(0, YL))
        r = gl.arange(0, 16, layout=gl.SliceLayout(1, YL))
        y = gl.convert_layout(acc, YL, assert_trivial=True).to(gl.bfloat16)
        if RANKED:
            bits = gl.load(SORTED + expert * 16 + r).to(gl.uint32)
            first = _least_slot(bits)
            cdna4.buffer_store(
                y, Y, (r * 8 + first)[:, None] * 4096 + n[None, :],
                mask=bits[:, None] != 0,
            )
            # Repeated expert IDs use the same projection at every matching slot.
            more = bits & (bits - 1)
            while gl.max(more, 0) != 0:
                duplicate = _least_slot(more)
                cdna4.buffer_store(
                    y, Y, (r * 8 + duplicate)[:, None] * 4096 + n[None, :],
                    mask=more[:, None] != 0,
                )
                more &= more - 1
        else:
            out_valid = r < count
            out_slot = gl.load(SORTED + start + r, out_valid, other=0)
            cdna4.buffer_store(y, Y, out_slot[:, None] * 4096 + n[None, :], mask=out_valid[:, None])


@gluon.jit
def _route_or(a, b):
    return a | b


@gluon.jit
def _least_slot(bits):
    return gl.inline_asm_elementwise(
        "v_ffbl_b32 $0, $1", "=v,v", [bits], dtype=gl.int32, is_pure=True, pack=1,
    )


@gluon.jit
def _popc(bits):
    return gl.inline_asm_elementwise(
        "v_bcnt_u32_b32 $0, $1, 0", "=v,v", [bits], dtype=gl.int32, is_pure=True, pack=1,
    )


@gluon.jit
def _gate_up_ranked(
    A, AS, W, WS, IDS, PRESENCE, TOKEN_MASKS, OUT, OS,
    M: gl.constexpr, BN: gl.constexpr, START: gl.constexpr,
    STRIDE_M: gl.constexpr, STRIDE_K: gl.constexpr,
    GRID_EXPERTS: gl.constexpr, UNROLL: gl.constexpr,
):
    BM: gl.constexpr = 16
    first_rank = gl.program_id(1)
    n_block = gl.program_id(0)
    L: gl.constexpr = gl.BlockedLayout([BM // 8, 1], [8, 8], [1, gl.num_warps()], [1, 0])
    row = gl.arange(0, BM, layout=gl.SliceLayout(1, L))
    k = gl.arange(0, 8, layout=gl.SliceLayout(0, L))
    index = gl.load(IDS + row[:, None] * STRIDE_M + k[None, :] * STRIDE_K,
                    row[:, None] < M, other=START - 1) - START
    local = (index >= 0) & (index < 32)
    expert_bits = gl.where(local, (1 << index).to(gl.uint32), 0)
    presence = gl.reduce(gl.reduce(expert_bits, 1, _route_or), 0, _route_or)
    if first_rank == 0 and n_block == 0:
        gl.store(PRESENCE, presence)
    count = _popc(presence)
    # Assign tiles by rank among live experts. If the grid covers fewer
    # ranks than are present, the same workgroups visit the extra ranks.
    for ordinal in range(first_rank, count, GRID_EXPERTS):
        remaining = presence
        rank = ordinal
        expert = 0
        # Bisect the 32-bit presence mask to find the expert at this rank.
        for shift in gl.static_range(4, -1, -1):
            lower = remaining & ((1 << (1 << shift)) - 1)
            below = _popc(lower)
            upper = rank >= below
            rank -= gl.where(upper, below, 0)
            expert += gl.where(upper, 1 << shift, 0)
            remaining = gl.where(upper, remaining >> (1 << shift), lower)
        token_bits = gl.reduce(gl.where(local & (index == expert), 1 << k[None, :], 0), 1, _route_or)
        if n_block == 0:
            gl.store(TOKEN_MASKS + expert * BM + row, token_bits)
        _gate_up_tile(
            A, AS, W, WS, None, OUT, OS, expert, 0, 0, n_block * BN, BN, True, UNROLL, token_bits,
        )


def moe_decode(
    x: torch.Tensor,
    ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    s13: torch.Tensor,
    s2: torch.Tensor,
    *,
    local_start: int,
    shuffled: bool,
    quantized: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Return unweighted BF16 rows in token-slot order for local routes."""
    m = ids.shape[0]
    e = w13.shape[0]
    if not (
        shuffled
        and quantized is not None
        and 0 < m <= 16
        and ids.shape == (m, 8)
        and e in (32, 64)
        and w13.shape == (e, 8192, 2048)
        and w2.shape == (e, 4096, 2048)
        and s13.shape == (e, 8192, 128)
        and s2.shape == (e, 4096, 128)
        and all(t.dtype == torch.uint8 and t.is_contiguous() for t in (w13, w2, s13, s2))
    ):
        return compact_a4_experts(
            x, ids, w13, w2, s13, s2,
            local_start=local_start, shuffled=shuffled, quantized=quantized,
        )

    q, qs = quantized
    if m > 8 and e == 32 and s13.data_ptr() % 4 == 0 and s2.data_ptr() % 4 == 0:
        bn = 64
        grid_experts = 16
        token_rows = e * 16
        inter = torch.empty((token_rows, 2048), dtype=torch.uint8, device=ids.device)
        inter_scale = torch.empty((token_rows, 128), dtype=torch.uint8, device=ids.device)
        out = torch.empty((m * 8, 4096), dtype=torch.bfloat16, device=ids.device)
        token_masks = torch.empty((token_rows,), dtype=torch.uint8, device=ids.device)
        presence = torch.empty((1,), dtype=torch.uint32, device=ids.device)
        _gate_up_ranked[(4096 // bn, grid_experts)](
            q, qs, w13, s13, ids, presence, token_masks, inter, inter_scale,
            m, bn, local_start, *ids.stride(), grid_experts, 4,
            num_warps=4, num_stages=1,
        )
        _down_projection_staged[(4096 // bn, e)](
            inter, inter_scale, w2, s2, token_masks, presence, out, bn,
            RANKED=True, num_warps=4,
        )
        return out

    rows = m * 8
    experts = min(rows, e)
    # Each occupied expert uses one block plus one for every 16 extra routes.
    max_blocks = experts + (rows - experts) // 16
    slots = torch.empty((rows,), dtype=torch.int32, device=ids.device)
    blocks = torch.empty((max_blocks,), dtype=torch.int32, device=ids.device)
    inter = torch.empty((rows, 2048), dtype=torch.uint8, device=ids.device)
    inter_scale = torch.empty((rows, 128), dtype=torch.uint8, device=ids.device)
    out = torch.empty((rows, 4096), dtype=torch.bfloat16, device=ids.device)

    _compact_routes[(1,)](
        ids, slots, blocks, m, local_start, e, *ids.stride(),
        triton.next_power_of_2(rows), max_blocks, triton.next_power_of_2(max_blocks),
        num_warps=1,
    )
    small = m <= 8
    bn = 32 if small else 64
    grid = (4096 // bn, max_blocks)
    _gate_up[grid](
        q, qs, w13, s13, slots, blocks, inter, inter_scale,
        bn, s13.data_ptr() % 4 == 0, 0 if small else 4,
        num_warps=bn // 16, num_stages=1,
    )
    if not small and s2.data_ptr() % 4 == 0:
        _down_projection_staged[grid](
            inter, inter_scale, w2, s2, slots, blocks, out, bn,
            num_warps=bn // 16,
        )
    else:
        _down_projection[grid](
            inter, inter_scale, w2, s2, slots, blocks, out, bn, 1024 if small else 512,
            num_warps=bn // 16, num_stages=2 if small else 3, matrix_instr_nonkdim=16,
        )
    return out
