"""Block-scaled MXFP4 MoE prefill for one expert-parallel rank."""

from __future__ import annotations

import types

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from sglang.srt.rocm_muse_spark import mxfp4_moe


@gluon.jit
def _wave_ballot(predicate):
    return gl.inline_asm_elementwise(
        "v_cmp_ne_u32_e64 $0, 0, $1", "=s,v", [predicate.to(gl.uint32)],
        dtype=gl.uint64, is_pure=True, pack=1,
    )


@gluon.jit
def _expert_ballot(expert, target, valid, EXPERT_BITS: gl.constexpr):
    # Intersect the bit masks to find all routes for each lane's target expert.
    for bit in gl.static_range(EXPERT_BITS):
        ballot = _wave_ballot((expert & (1 << bit)) != 0)
        valid &= gl.where((target & (1 << bit)) != 0, ballot, ~ballot)
    return valid


@gluon.jit
def _route_histogram(Ids, Counts, ROUTES: gl.constexpr, START: gl.constexpr,
                     E: gl.constexpr, CHUNKS: gl.constexpr, CHUNK: gl.constexpr):
    lane = gl.arange(0, CHUNK, gl.BlockedLayout([1], [64], [CHUNK // 64], [0]))
    chunk = gl.program_id(0) * (CHUNK // 64) + lane // 64
    route = gl.program_id(0) * CHUNK + lane
    expert = gl.load(Ids + route, route < ROUTES, START + E) - START
    target = lane % 64
    ballot = _expert_ballot(expert, target, _wave_ballot((expert >= 0) & (expert < E)), 5)
    count = gl.inline_asm_elementwise(
        "v_bcnt_u32_b32 $0, $1, 0\nv_bcnt_u32_b32 $0, $2, $0",
        "=&v,v,v", [ballot.to(gl.uint32), (ballot >> 32).to(gl.uint32)],
        dtype=gl.int32, is_pure=True, pack=1,
    )
    gl.store(Counts + target * CHUNKS + chunk, count, target < E)


@triton.jit
def _route_prefix(Counts, Prefix, Totals, CHUNKS: tl.constexpr, BLOCK: tl.constexpr):
    expert = tl.program_id(0)
    chunk = tl.arange(0, BLOCK)
    count = tl.load(Counts + expert * CHUNKS + chunk, chunk < CHUNKS, 0)
    tl.store(Prefix + expert * CHUNKS + chunk, tl.cumsum(count) - count, chunk < CHUNKS)
    tl.store(Totals + expert, tl.sum(count, 0))


@triton.jit
def _route_tiles(Totals, Offsets, Tiles, TileCount, E: tl.constexpr, BM: tl.constexpr):
    expert = tl.program_id(0)
    count = tl.load(Totals + expert)
    e = tl.arange(0, E)
    blocks = tl.cdiv(tl.load(Totals + e), BM)
    base = tl.sum(tl.where(e < expert, blocks, 0), 0)
    tl.store(Offsets + expert, base * BM)
    if expert == 0:
        tl.store(TileCount, tl.sum(blocks, 0))
    # Each descriptor packs an expert ID and the number of valid rows.
    for start in range(0, tl.cdiv(count, BM), 128):
        i = start + tl.arange(0, 128)
        valid = tl.minimum(count - i * BM, BM)
        tl.store(Tiles + base + i, valid * E + expert, valid > 0)


@gluon.jit
def _route_scatter(Ids, Offsets, Prefix, Sorted, Inverse, Pending, ROUTES: gl.constexpr,
                   START: gl.constexpr, E: gl.constexpr, CHUNKS: gl.constexpr,
                   CHUNK: gl.constexpr, TOPK: gl.constexpr, PACK_MASK: gl.constexpr,
                   PACK_FIRST: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [CHUNK // 64], [0])
    lane = gl.arange(0, CHUNK, layout)
    chunk = gl.program_id(0) * (CHUNK // 64) + lane // 64
    route = gl.program_id(0) * CHUNK + lane
    expert = gl.load(Ids + route, route < ROUTES, START + E) - START
    local = (expert >= 0) & (expert < E)
    valid = _wave_ballot(local)
    if PACK_MASK:
        # Every token owned by this wave fits in one 32-lane half of the ballot.
        half_wave = gl.where(lane % 64 < 32, valid.to(gl.uint32), (valid >> 32).to(gl.uint32))
        token_mask = (half_wave >> (lane % 32 // TOPK * TOPK)) & ((1 << TOPK) - 1)
        token = route // TOPK
        first_lane = (lane % TOPK == 0) & (route < ROUTES)
        if PACK_FIRST:
            gl.store(Pending + token, 0, (token_mask == 0) & first_lane)
        else:
            gl.store(Pending + token, token_mask, first_lane)

    ballot = _expert_ballot(expert, expert, valid, 5)
    rank = gl.inline_asm_elementwise(
        "v_mbcnt_lo_u32_b32 $0, $1, 0\nv_mbcnt_hi_u32_b32 $0, $2, $0",
        "=&v,v,v", [ballot.to(gl.uint32), (ballot >> 32).to(gl.uint32)],
        dtype=gl.int32, is_pure=True, pack=1,
    )
    start = gl.load(Offsets + expert, local, 0)
    prefix = gl.load(Prefix + expert * CHUNKS + chunk, local, 0)
    row = start + prefix + rank
    gl.store(Sorted + row, route, local)
    if PACK_FIRST:
        # The lowest local slot supplies the row and mask used by finalize.
        slot = gl.cast(1, gl.uint32) << (lane % TOPK)
        first = (token_mask & (0 - token_mask)) == slot
        gl.store(Pending + route // TOPK, (row.to(gl.uint32) << TOPK) | token_mask, local & first)
        gl.store(Inverse + route, row, local & ~first)
    elif PACK_MASK:
        gl.store(Inverse + route, row, local)
    else:
        gl.store(Inverse + route, gl.where(local, row, -1), route < ROUTES)


@gluon.constexpr_function
def _gather_layout(k_tile):
    # The third dimension holds the four words belonging to one scale group.
    groups = k_tile // 32
    regs = [[0, 0, 1], [0, 0, 2]]
    regs += [[1 << bit, 0, 0] for bit in range(4, groups.bit_length() - 1)]
    lanes = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]]
    warps = [[0, 8, 0], [8 if groups >= 16 else 0, 0, 0]]
    return gl.DistributedLinearLayout(regs, lanes, warps, [], [groups, 16, 4])


@gluon.jit
def _gather_a(A, AS, Sorted, Tiles, TileCount, Packed, PackedScale, H: gl.constexpr,
              TOPK: gl.constexpr, E: gl.constexpr, BM: gl.constexpr, K_TILE: gl.constexpr, K_BATCH: gl.constexpr):
    panels: gl.constexpr = H // K_TILE
    jobs_per_row: gl.constexpr = panels // K_BATCH
    values: gl.constexpr = _gather_layout(K_TILE)
    scales: gl.constexpr = gl.SliceLayout(2, values)
    local_row = gl.arange(0, 16, gl.SliceLayout(0, scales))
    group = gl.arange(0, K_TILE // 32, gl.SliceLayout(1, scales))
    word = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(0, values)))
    word = word.expand_dims(0).expand_dims(0)
    a = A.to(gl.pointer_type(gl.uint32))
    packed = Packed.to(gl.pointer_type(gl.uint32))
    tile_count = gl.load(TileCount)
    for work in range(gl.program_id(0), tile_count * (BM // 16) * jobs_per_row, gl.num_programs(0)):
        row_panel = work // jobs_per_row
        first_panel = work % jobs_per_row * K_BATCH
        block = row_panel // (BM // 16)
        row_base = row_panel * 16
        live = gl.load(Tiles + block) // E
        # Short GEMM tiles consume only the first half of their reserved rows.
        if row_base - block * BM < BM // 2 or live > BM // 2:
            row = row_base + local_row
            token = gl.load(Sorted + row, row - block * BM < live, 0) // TOPK
            for sub in gl.static_range(K_BATCH):
                k_panel = first_panel + sub
                k = k_panel * (K_TILE // 32) + group
                offset = (token[None, :] * (H // 8) + k[:, None] * 4)[:, :, None] + word
                q = gl.load(a + offset)
                packed_offset = (
                    (row_panel * panels + k_panel) * (2 * K_TILE)
                    + (group[:, None] * 16 + local_row[None, :])[:, :, None] * 4
                    + word
                )
                gl.store(packed + packed_offset, q)
                s = gl.load(AS + token[None, :] * (H // 32) + k[:, None])
                gl.store(PackedScale + row_base * (H // 32) + k[:, None] * 16 + local_row[None, :], s)


@gluon.constexpr_function
def _fp4_shared(rows, bk, transpose):
    bases = [[0, 1 << i] for i in range(4)]
    bases += [[1 << i, 0] for i in range(4)]
    bases += [[0, 1 << i] for i in range(4, (bk // 2).bit_length() - 1)]
    bases += [[1 << i, 0] for i in range(4, rows.bit_length() - 1)]
    if transpose:
        bases = [[k, row] for row, k in bases]
    return gl.SharedLinearLayout(bases, [], alignment=16)


@gluon.constexpr_function
def _scale_shared(rows, groups):
    bases = [[1 << i, 0] for i in range(4)]
    bases += [[0, 1 << i] for i in range(groups.bit_length() - 1)]
    bases += [[1 << i, 0] for i in range(4, rows.bit_length() - 1)]
    return gl.SharedLinearLayout(bases, [], alignment=4)


@gluon.jit
def _copy_operands(A, AS, B, BS, a, asc, b, bsc, ao, aso, bo, bso, step, slot,
                   BK: gl.constexpr):
    gl.amd.cdna4.async_copy.buffer_load_to_shared(a.index(slot), A + step * (BK * 2), ao)
    gl.amd.cdna4.async_copy.buffer_load_to_shared(asc.index(slot), AS + step * (BK // 8), aso)
    gl.amd.cdna4.async_copy.buffer_load_to_shared(b.index(slot), B + step * (BK * 16), bo)
    gl.amd.cdna4.async_copy.buffer_load_to_shared(bsc.index(slot), BS + step * BK, bso)
    gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def _load_lds(a, asc, b, bsc, slot, AD: gl.constexpr, BD: gl.constexpr,
              ALS: gl.constexpr, BLS: gl.constexpr, BM: gl.constexpr, N: gl.constexpr,
              BK: gl.constexpr):
    a_tile = a.index(slot).reinterpret(gl.uint8, (BM, BK // 2), _fp4_shared(BM, BK, False))
    b_tile = b.index(slot).reinterpret(gl.uint8, (BK // 2, N), _fp4_shared(N, BK, True))
    a_scale = asc.index(slot).reinterpret(gl.uint8, (BM, BK // 32), _scale_shared(BM, BK // 32))
    b_scale = bsc.index(slot).reinterpret(gl.uint8, (N, BK // 32), _scale_shared(N, BK // 32))
    return (gl.amd.cdna4.async_copy.load_shared_relaxed(a_tile, AD),
            gl.amd.cdna4.async_copy.load_shared_relaxed(a_scale, ALS),
            gl.amd.cdna4.async_copy.load_shared_relaxed(b_tile, BD),
            gl.amd.cdna4.async_copy.load_shared_relaxed(b_scale, BLS))


@gluon.jit
def _fp4_dot(A, AS, B, BS, row_base, column, expert, H: gl.constexpr, BM: gl.constexpr,
             BN: gl.constexpr, BK: gl.constexpr, FIRST: gl.constexpr):
    PIPE: gl.constexpr = 2
    N: gl.constexpr = BN * (2 if FIRST else 1)
    WEIGHT_N: gl.constexpr = H * (2 if FIRST else 1)
    WARPS: gl.constexpr = 4
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        4, [16, 16, 128], True, [2, 2], tiles_per_warp=[1, 2] if FIRST else [1, 1],
    )
    ad: gl.constexpr = gl.DotOperandLayout(0, mfma, 16)
    bd: gl.constexpr = gl.DotOperandLayout(1, mfma, 16)
    asl: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(ad, [BM, BK // 32])
    bsl: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(bd, [N, BK // 32])
    vf: gl.constexpr = gl.BlockedLayout([4], [64], [WARPS], [0])
    sf: gl.constexpr = gl.BlockedLayout([1], [64], [WARPS], [0])
    sh: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])

    ai = 4 * gl.arange(0, BM * (BK // 8), vf)
    bi = 4 * gl.arange(0, N * (BK // 8), vf)
    mi = ai // (BK * 8) * 16 + ai // 16 % 16
    ni = bi // (BK * 8) * 16 + bi // 16 % 16
    ak = ai // 256 % (BK // 32) * 16 + ai % 16
    bk = bi // 256 % (BK // 32) * 16 + bi % 16
    asi = gl.arange(0, BM * (BK // 128), sf)
    bsi = gl.arange(0, N * (BK // 128), sf)
    nsi = bsi // (BK // 8) * 16 + bsi % 4 * 4
    ksw = bsi // 4 % (BK // 32)

    # Keep the lane offsets invariant across both the expert and K loops.
    ao = (mi // 16 * (2 * H) + ak // 64 * 256
          + ak % 64 // 16 * 64 + mi % 16 * 4 + ai // 4 % 4)
    ao = gl.max_contiguous(gl.multiple_of(ao, 4), 4)
    aso = asi // (BK // 8) * (H // 8) + asi % (BK // 8)
    wn = ni % BN + ni // BN * H
    wns = nsi % BN + nsi // BN * H
    bo = (wn // 128 * (16 * H) + bk // 64 * 2048
          + wn % 128 // 16 * 256 + bk % 64 // 16 * 64 + wn % 16 * 4 + bi // 4 % 4)
    bo = gl.max_contiguous(gl.multiple_of(bo, 4), 4)
    bso = (wns // 128 * H + ksw // 4 * 128
           + wns % 128 // 16 * 16 + ksw % 4 * 4 + wns % 16 // 4)
    weight_panel = expert * (WEIGHT_N // 128) + column * BN // 128
    panel_subtile = column * BN % 128 // 16
    B = B.to(gl.pointer_type(gl.uint32)) + weight_panel * (16 * H) + panel_subtile * 256
    A = A.to(gl.pointer_type(gl.uint32)) + row_base * (H // 8)
    BS = BS.to(gl.pointer_type(gl.uint32)) + weight_panel * H + panel_subtile * 16
    AS = AS.to(gl.pointer_type(gl.uint32)) + row_base * (H // 128)
    a = gl.allocate_shared_memory(gl.uint32, (PIPE, BM * (BK // 8)), sh)
    b = gl.allocate_shared_memory(gl.uint32, (PIPE, N * (BK // 8)), sh)
    asc = gl.allocate_shared_memory(gl.uint32, (PIPE, BM * (BK // 128)), sh)
    bsc = gl.allocate_shared_memory(gl.uint32, (PIPE, N * (BK // 128)), sh)

    # Issue the next panel into the alternate LDS slot before consuming this one.
    acc = gl.zeros((BM, N), gl.float32, mfma)
    for step in gl.static_range(PIPE - 1):
        _copy_operands(A, AS, B, BS, a, asc, b, bsc, ao, aso, bo, bso, step, step, BK)
    for step in range(H // BK - (PIPE - 1)):
        gl.amd.cdna4.async_copy.wait_group(PIPE - 2)
        gl.barrier()
        ahead = step + PIPE - 1
        _copy_operands(A, AS, B, BS, a, asc, b, bsc, ao, aso, bo, bso, ahead, ahead % PIPE, BK)
        av, sa, bv, sb = _load_lds(a, asc, b, bsc, step % PIPE, ad, bd, asl, bsl, BM, N, BK)
        acc = gl.amd.cdna4.mfma_scaled(av, sa, "e2m1", bv, sb, "e2m1", acc)
    for tail in gl.static_range(PIPE - 1):
        gl.amd.cdna4.async_copy.wait_group(PIPE - 2 - tail)
        gl.barrier()
        av, sa, bv, sb = _load_lds(a, asc, b, bsc, (H // BK - (PIPE - 1) + tail) % PIPE, ad, bd, asl, bsl, BM, N, BK)
        acc = gl.amd.cdna4.mfma_scaled(av, sa, "e2m1", bv, sb, "e2m1", acc)
    return acc


@gluon.jit
def _requantize(acc, Q, QS, row_base, column, H: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr):
    gate, up = gl.split(acc.reshape((BM, 2, BN)).permute((0, 2, 1)))
    # A subnormal exponential rounds away in the FP32 addition to 1.0.
    exp_neg_gate = gl.inline_asm_elementwise(
        "v_exp_f32 $0, $1", "=v,v", [-1.4426950408889634 * gate],
        dtype=gl.float32, is_pure=True, pack=1,
    )
    sigmoid = gl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1", "=v,v", [1.0 + exp_neg_gate], dtype=gl.float32, is_pure=True, pack=1,
    )
    value = (gate * sigmoid) * up
    groups = value.reshape((BM, BN // 32, 32))
    peak = gl.max(gl.abs(groups), 2)
    # Match the serving quantizer's FP32 amax rounding before converting to E2M1.
    exponent = ((peak.to(gl.uint32, bitcast=True) + 0x400000) >> 23) & 255
    scale = gl.maximum(exponent.to(gl.int32) - 2, 0).to(gl.uint8)
    # One scale byte for every 32 adjacent FP32 activations.
    packed = gl.amd.cdna4.scaled_downcast(groups, scale.expand_dims(2), "e2m1", axis=2)
    # Keep four bytes owned by the same MFMA lane consecutive in memory.
    packed = packed.reshape((BM, BN // 32, 2, 4, 2)).permute((0, 1, 3, 2, 4)).reshape((BM, BN // 2))
    rows = row_base + gl.arange(0, BM, gl.SliceLayout(1, packed.type.layout))
    cols = column * (BN // 2) + gl.arange(0, BN // 2, gl.SliceLayout(0, packed.type.layout))
    q_offset = (rows[:, None] // 16 * (8 * H) + cols[None, :] // 16 * 256
                + rows[:, None] % 16 * 16 + cols[None, :] % 16)
    gl.store(Q + q_offset, packed)

    sr = row_base + gl.arange(0, BM, gl.SliceLayout(1, scale.type.layout))
    sc = column * (BN // 32) + gl.arange(0, BN // 32, gl.SliceLayout(0, scale.type.layout))
    scale_offset = sr[:, None] // 16 * (H // 2) + sc[None, :] * 16 + sr[:, None] % 16
    gl.store(QS + scale_offset, scale)


@gluon.jit
def _store_down(acc, Norm, Y, Squares, row_base, column, live, gain,
                H: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr):
    ep: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [4, 1], [1, 0])
    y = gl.convert_layout(acc.to(gl.bfloat16), ep).to(gl.float32)
    rm = gl.arange(0, BM, gl.SliceLayout(1, ep))
    cn = column * BN + gl.arange(0, BN, gl.SliceLayout(0, ep))
    norm = (gl.load(Norm + cn).to(gl.float32) + gain).to(gl.bfloat16).to(gl.float32)
    scaled = (y * norm[None, :]).to(gl.bfloat16)
    row = row_base + rm
    gl.store(Y + row.to(gl.int64)[:, None] * (H + 64) + cn[None, :], scaled, rm[:, None] < live)
    f = scaled.to(gl.float32)
    gl.store(Squares + row * (H // BN) + column, gl.sum(f * f, 1), rm < live)


@gluon.jit
def _moe_gemm(A, AS, B, BS, Tiles, TileCount, Q, QS, Norm, gain,
              H: gl.constexpr, E: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
              BK: gl.constexpr, FIRST: gl.constexpr, ROUTE_BM: gl.constexpr):
    GROUP: gl.constexpr = 2 if FIRST else 8
    COLUMNS: gl.constexpr = H // BN
    SUB: gl.constexpr = ROUTE_BM // BM
    total = gl.load(TileCount) * SUB
    tiles = gl.cdiv(total, GROUP) * GROUP * COLUMNS
    limit = tiles if FIRST else gl.cdiv(tiles, 256) * 256
    for pid in range(gl.program_id(0), limit, gl.num_programs(0)):
        p = pid.to(gl.uint32)
        if FIRST:
            # Each of the eight XCDs keeps the same subset of weight columns.
            local_columns: gl.constexpr = COLUMNS // 8
            local = p // 8
            block = local // (GROUP * local_columns) * GROUP + local % GROUP
            column = p % 8 * local_columns + local // GROUP % local_columns
        else:
            # Assign a run of 32 consecutive tiles to each XCD within a stripe.
            p = p // 256 * 256 + p % 8 * 32 + p // 8 % 32
            block = p // (GROUP * COLUMNS) * GROUP + p % GROUP
            column = p // GROUP % COLUMNS
        if (p < tiles) & (block < total):
            info = gl.load(Tiles + block // SUB)
            expert = info % E
            live = gl.minimum(info // E - block % SUB * BM, BM)
            if live > 0:
                row_base = block * BM
                # The live row count is rebuilt from the routes on every replay.
                if FIRST:
                    if live <= 64:
                        tail = _fp4_dot(A, AS, B, BS, row_base, column, expert, H, 64, BN, BK, True)
                        _requantize(tail, Q, QS, row_base, column, H, 64, BN)
                    else:
                        acc = _fp4_dot(A, AS, B, BS, row_base, column, expert, H, BM, BN, BK, True)
                        _requantize(acc, Q, QS, row_base, column, H, BM, BN)
                else:
                    if live <= 64:
                        tail_down = _fp4_dot(A, AS, B, BS, row_base, column, expert, H, 64, BN, BK, False)
                        _store_down(tail_down, Norm, Q, QS, row_base, column, live, gain, H, 64, BN)
                    else:
                        acc = _fp4_dot(A, AS, B, BS, row_base, column, expert, H, BM, BN, BK, False)
                        _store_down(acc, Norm, Q, QS, row_base, column, live, gain, H, BM, BN)


@triton.jit
def _first_slot(pending):
    return tl.inline_asm_elementwise("v_ffbl_b32 $0, $1", "=v,v", [pending],
                                     dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def _accumulate_route(out, Y, Squares, Scores, score_index, row, cols, eps,
                      H: tl.constexpr, PARTS: tl.constexpr):
    weight = tl.load(Scores + score_index)
    ss = tl.load(Squares + row * PARTS + tl.arange(0, PARTS))
    mult = weight * tl.rsqrt(tl.sum(ss, 0) * (1.0 / H) + eps)
    y = tl.load(Y + row.to(tl.int64) * (H + 64) + cols).to(tl.float32)
    return out + y * mult


@triton.jit
def _finalize(Y, Squares, Inverse, Pending, Scores, Out, eps, H: tl.constexpr,
              TOPK: tl.constexpr, ROUTE_BLOCK: tl.constexpr, PARTS: tl.constexpr,
              PACK_MASK: tl.constexpr, PACK_FIRST: tl.constexpr):
    token = tl.program_id(0)
    slots = tl.arange(0, ROUTE_BLOCK)
    cols = tl.arange(0, H)
    out = tl.full((H,), 0, tl.float32)
    for base in tl.static_range(0, TOPK, 32):
        if PACK_FIRST:
            word = tl.load(Pending + token).to(tl.uint32)
            pending = word & ((1 << TOPK) - 1)
            if pending != 0:
                slot = _first_slot(pending)
                row = (word >> TOPK).to(tl.int32)
                out = _accumulate_route(out, Y, Squares, Scores, token * TOPK + slot, row, cols, eps, H, PARTS)
                pending &= pending - 1
        elif PACK_MASK:
            pending = tl.load(Pending + token).to(tl.uint32)
        else:
            rows = tl.load(Inverse + token * TOPK + base + slots, base + slots < TOPK, -1)
            pending = tl.sum(tl.where(rows >= 0, tl.full((), 1, tl.uint32) << slots, 0), 0)
        while pending != 0:
            index = _first_slot(pending)
            slot = base + index
            row = tl.load(Inverse + token * TOPK + slot)
            out = _accumulate_route(out, Y, Squares, Scores, token * TOPK + slot, row, cols, eps, H, PARTS)
            pending &= pending - 1
    # Stream the dense output to reduce cache pressure from its stores.
    tl.store(Out + token * H + cols, out, cache_modifier=".cs")


def _pack_weights(w: torch.Tensor, scale: torch.Tensor, *, down: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    experts, n, half_k = w.shape
    if down:
        # Apply the intermediate activation's byte permutation to each matching weight group.
        q = w.reshape(experts, n // 128, 8, 16, half_k // 64, 4, 2, 4, 2)
        q = q.permute(0, 1, 4, 2, 5, 3, 7, 6, 8).contiguous()
    else:
        q = w.reshape(experts, n // 128, 8, 16, half_k // 64, 4, 16)
        q = q.permute(0, 1, 4, 2, 5, 3, 6).contiguous()
    s = scale.reshape(experts, n // 128, 8, 16, half_k // 64, 4)
    s = s.permute(0, 1, 4, 2, 5, 3).contiguous()
    return q, s


def prepare_weights(w13: torch.Tensor, w13_scale: torch.Tensor, w2: torch.Tensor,
                    w2_scale: torch.Tensor) -> types.SimpleNamespace:
    """Pack the Quark checkpoint weights in the order consumed by scaled MFMA."""
    experts, hidden, packed_intermediate = w2.shape
    if w13.is_cuda:
        arch = getattr(torch.cuda.get_device_properties(w13.device), "gcnArchName", "").split(":")[0]
        if arch == "gfx950" and w13.shape == (32, 8192, 2048) and w2.shape == (32, 4096, 2048):
            return types.SimpleNamespace(
                gate_up=_pack_weights(w13, w13_scale),
                down=_pack_weights(w2, w2_scale, down=True),
                num_local_experts=experts,
                expert_hidden_size=hidden,
            )
    weights = types.SimpleNamespace(
        w13_weight=w13, w13_weight_scale=w13_scale, w2_weight=w2, w2_weight_scale=w2_scale,
        num_local_experts=experts, expert_hidden_size=hidden, intermediate_size=packed_intermediate * 2,
    )
    mxfp4_moe.prepare_a4w4_weights(weights, keep_native=True)
    return weights


def moe_a4w4(a1: torch.Tensor, a1_scale: torch.Tensor, topk_scores: torch.Tensor, topk_ids: torch.Tensor,
             weights: types.SimpleNamespace, local_start: int, norm_weight: torch.Tensor, eps: float,
             gain: float) -> torch.Tensor:
    """Return the weighted sum of the local experts' normalized BF16 outputs."""
    if not hasattr(weights, "gate_up"):
        return mxfp4_moe.run_a4w4(None, topk_scores, topk_ids, weights, local_start, norm_weight,
                                  eps, gain, quantized=(a1, a1_scale))

    m, topk = topk_ids.shape
    h = weights.expert_hidden_size
    experts = weights.num_local_experts
    device = a1.device
    out = torch.empty((m, h), dtype=torch.bfloat16, device=device)
    if m == 0:
        return out
    if topk == 0:
        return out.zero_()

    a1 = a1.view(torch.uint8).contiguous()
    a1_scale = a1_scale.view(torch.uint8).contiguous()
    topk_ids = topk_ids.contiguous()
    topk_scores = topk_scores.contiguous()
    norm_weight = norm_weight.contiguous()
    routes = m * topk
    bm = 128
    # The gate and up projections each contribute half of the MFMA columns.
    up_bn = 64
    down_bn = 128
    chunk = 256
    programs = triton.cdiv(routes, chunk)
    chunks = programs * (chunk // 64)
    pack_mask = topk <= 32 and chunk % topk == 0
    max_tiles = triton.cdiv(routes, bm) + experts
    capacity = max_tiles * bm
    pack_first = pack_mask and topk < 32 and capacity <= (1 << (32 - topk))

    counts = torch.empty((experts, chunks), dtype=torch.int32, device=device)
    prefix = torch.empty_like(counts)
    totals = torch.empty((experts,), dtype=torch.int32, device=device)
    offsets = torch.empty_like(totals)
    tile_count = torch.empty((), dtype=torch.int32, device=device)
    tiles = torch.empty((max_tiles,), dtype=torch.int32, device=device)
    sorted_routes = torch.empty((capacity,), dtype=torch.int32, device=device)
    inverse = torch.empty((routes,), dtype=torch.int32, device=device)
    pending = torch.empty((m,), dtype=torch.int32, device=device) if pack_mask else inverse
    hq = torch.empty((capacity, h // 2), dtype=torch.uint8, device=device)
    hs = torch.empty((capacity, h // 32), dtype=torch.uint8, device=device)
    y = torch.empty((capacity, h + 64), dtype=torch.bfloat16, device=device)
    squares = torch.empty((capacity, h // down_bn), dtype=torch.float32, device=device)

    _route_histogram[(programs,)](topk_ids, counts, routes, local_start, experts, chunks, chunk, num_warps=4)
    _route_prefix[(experts,)](counts, prefix, totals, chunks, triton.next_power_of_2(chunks), num_warps=4)
    _route_tiles[(experts,)](totals, offsets, tiles, tile_count, experts, bm, num_warps=2)
    _route_scatter[(programs,)](topk_ids, offsets, prefix, sorted_routes, inverse, pending, routes, local_start,
                             experts, chunks, chunk, topk, pack_mask, pack_first, num_warps=4)
    # The down projection overwrites this workspace after stage 1 has consumed it.
    scratch = y.view(torch.uint8).view(-1)
    aq = scratch[:capacity * (h // 2)]
    aqs = scratch[capacity * (h // 2):capacity * (h // 2 + h // 32)]
    _gather_a[(2048,)](a1, a1_scale, sorted_routes, tiles, tile_count, aq, aqs, h, topk, experts, bm,
                       512, 2, num_warps=4)
    for first, inp, ins, weight, result, result_scale, bn in (
        (True, aq, aqs, weights.gate_up, hq, hs, up_bn),
        (False, hq, hs, weights.down, y, squares, down_bn),
    ):
        grid = 32768 if first else 16384
        _moe_gemm[(min(grid, max_tiles * (h // bn)),)](
            inp, ins, *weight, tiles, tile_count, result, result_scale, norm_weight,
            gain, h, experts, bm, bn, 128, first, bm, num_warps=4,
        )
    _finalize[(m,)](y, squares, inverse, pending, topk_scores, out, eps, h, topk,
                    triton.next_power_of_2(min(topk, 32)), h // down_bn, pack_mask, pack_first, num_warps=4)
    return out
