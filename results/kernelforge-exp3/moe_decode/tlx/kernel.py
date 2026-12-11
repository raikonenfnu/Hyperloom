"""MXFP4 routed experts for Muse Spark verify on gfx950."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from sglang.kernels.ops.moe.mxfp4_compact_a4_moe import compact_a4_experts


@triton.jit
def _load_scale_words(S, n, tile, BN: tl.constexpr, BK: tl.constexpr, WARPS: tl.constexpr,
                      CACHE: tl.constexpr):
    # AITER puts both 16-row halves and both K groups in each dword.
    # Index the dwords in MFMA lane order (row % 16, scale group % 4).
    PAIRS: tl.constexpr = BK // 256
    WORDS: tl.constexpr = PAIRS * 4
    layout: tl.constexpr = tlx.layout(
        shape=((16, 4, WARPS), (PAIRS,)),
        stride=((WORDS, 1, 16 * WORDS), (4,)),
    )
    pair = tl.arange(0, PAIRS)
    group = tl.arange(0, 4)
    off = (
        ((n // 32) * 1024 + n % 16)[:, None, None]
        + ((tile * PAIRS + pair) * 64)[None, :, None]
        + (group * 16)[None, None, :]
    )
    words = tlx.buffer_load(S.to(tl.pointer_type(tl.uint32)), tlx.require_layout(off, layout), cache=CACHE)
    words = words >> ((n % 32 // 16) * 8)[:, None, None]
    lo = words.to(tl.uint8)
    hi = (words >> 16).to(tl.uint8)
    return tl.reshape(tl.permute(tl.join(lo, hi), (0, 1, 3, 2)), (BN, BK // 32))


@triton.jit
def _requantize(acc, BN: tl.constexpr):
    # AITER even scale selection and gfx950 E2M1 round-to-nearest-even packing.
    x = tl.reshape(acc, (16, BN // 32, 32))
    # Keep each scale group, including both values of every FP4 pair, in
    # one wave. The MFMA result splits these groups across adjacent waves.
    quant_layout: tl.constexpr = tlx.layout(
        shape=((8, 8, 2, BN // 32), (4,)),
        stride=((4, BN, 8 * BN, 32), (1,)),
    )
    exchange = tlx.local_alloc((16, BN // 32, 32), tl.bfloat16, 1)
    tlx.local_store(exchange[0], x)
    x = tlx.local_load(exchange[0], layout=quant_layout).to(tl.float32)
    amax = tl.max(tl.abs(x), 2)
    biased = ((amax.to(tl.uint32, bitcast=True) + 0x200000) >> 23).to(tl.int32)
    exponent = tl.where(biased == 255, 254, tl.maximum(biased - 2, 0))
    # E8M0 byte zero represents 2^-127, a subnormal FP32 scale.
    scale = tl.where(exponent == 0, 0x00400000, exponent << 23).to(tl.float32, bitcast=True)
    invalid = tl.broadcast_to((exponent == 254)[:, :, None], (16, BN // 32, 32))
    x = tl.where(tlx.require_layout(invalid, quant_layout), 0.0, x)
    lo, hi = tl.split(tl.reshape(x, (16, BN // 32, 16, 2)))
    pack = tl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_fp4_f32 $0, $1, $2, $3", "=v,v,v,v",
        [lo, hi, tl.broadcast_to(scale[:, :, None], (16, BN // 32, 16))],
        tl.int32, is_pure=True, pack=1,
    )
    return tl.reshape(pack.to(tl.uint8), (16, BN // 2)), exponent.to(tl.uint8)


@triton.jit
def _load_down_scales(AS, offsets, tile, valid, BK: tl.constexpr):
    if BK == 512:
        words = tlx.buffer_load(AS.to(tl.pointer_type(tl.uint32)) + tile,
                                offsets, valid[:, None], other=0x7F7F7F7F)
        first = tl.join(words.to(tl.uint8), (words >> 8).to(tl.uint8))
        second = tl.join((words >> 16).to(tl.uint8), (words >> 24).to(tl.uint8))
        return tl.reshape(tl.permute(tl.join(first, second), (0, 3, 2, 1)), (16, 16))
    else:
        words = tlx.buffer_load(AS.to(tl.pointer_type(tl.uint16)) + tile,
                                offsets, valid[:, None], other=0x7F7F)
        return tl.reshape(tl.permute(tl.join(words.to(tl.uint8), (words >> 8).to(tl.uint8)),
                                     (0, 2, 1)), (16, 8))


@triton.jit
def _load_operands(A, AS, W, WS, a_off, as_off, w_off, n, tile, valid,
                   BN: tl.constexpr, BK: tl.constexpr, WARPS: tl.constexpr, ACT: tl.constexpr):
    a = tlx.buffer_load(A + tile * (BK // 2), tl.max_contiguous(a_off, (1, 16)), valid[:, None], other=0, contiguity=16)
    if ACT:
        asc = tlx.buffer_load(AS + tile * (BK // 32), as_off, valid[:, None], other=127)
    else:
        asc = _load_down_scales(AS, as_off, tile, valid, BK)
    w = tlx.buffer_load(W + tile * (BK * 8), w_off, cache=".cs", contiguity=16)
    scale_cache: tl.constexpr = ".ca" if ACT or BN == 64 else ".cs"
    ws = _load_scale_words(WS, n, tile, BN, BK, WARPS, scale_cache)
    if ACT:
        wu = tlx.buffer_load(W + 4096 * 2048 + tile * (BK * 8), w_off, cache=".cs", contiguity=16)
        wsu = _load_scale_words(WS, n + 4096, tile, BN, BK, WARPS, ".ca")
    else:
        wu, wsu = w, ws
    return a, asc, w, ws, wu, wsu


@triton.jit
def _weight_offsets(n, BK: tl.constexpr):
    # AITER's [N/16, K/32, 16 rows, 16 bytes] preshuffle.
    kp = tl.arange(0, BK // 2)
    return (n // 16 * 32768 + n % 16 * 16)[None, :] + (kp // 16 * 256 + kp % 16)[:, None]


@triton.jit
def _initial_weight_tiles(W, gate_buf, up_buf, copy_offsets, BK: tl.constexpr):
    for i in tl.static_range(2):
        ptr = W + i * (BK * 8)
        g = tlx.buffer_load_to_local(gate_buf[i], ptr, copy_offsets, contiguity=16)
        u = tlx.buffer_load_to_local(up_buf[i], ptr + 4096 * 2048, copy_offsets, contiguity=16)
        tlx.async_load_commit_group([g, u])


@triton.jit
def _prefetch_lds(W, expert, nblock, BN: tl.constexpr, BK: tl.constexpr):
    flat_bases: tl.constexpr = [
        [1], [2], [4], [8], [16], [32], [64], [128], [256], [512],
        [1024], [2048], [4096], [8192],
    ]
    shared: tl.constexpr = tlx.shared_linear_layout_encoding(flat_bases, alignment=128)
    copy_layout: tl.constexpr = tlx.layout(
        shape=((64, 4), (16, 4)),
        stride=((16, 1024), (1, 4096)),
    )
    gate_buf = tlx.local_alloc((BK * BN // 2,), tl.uint8, 2, layout=shared)
    up_buf = tlx.local_alloc((BK * BN // 2,), tl.uint8, 2, layout=shared)
    linear = tl.arange(0, BK * BN // 2)
    # Write contiguous 16-byte vectors to LDS. XOR the row bits in the
    # global offsets so the two copy views can use different layouts.
    lanes = linear // 16
    swizzled = lanes ^ ((lanes >> 2) & 12)
    vector_offset = nblock * (BN * 2048) + swizzled // (BK // 2) * 32768 + swizzled % (BK // 2) * 16
    vector_offset = tlx.require_layout(tl.multiple_of(vector_offset, 16), copy_layout)
    byte = tlx.require_layout(linear % 16, copy_layout)
    off = tl.max_contiguous(vector_offset + byte, 16)
    _initial_weight_tiles(W + expert * (8192 * 2048), gate_buf, up_buf, off, BK)
    return gate_buf, up_buf, off


@triton.jit
def _load_lds_rhs(buffer, BN: tl.constexpr, BK: tl.constexpr, RHS: tl.constexpr):
    # Reinterpret the asynchronously copied stream in MFMA coordinates.
    bases: tl.constexpr = [
        [1, 0], [2, 0], [4, 0], [8, 0], [0, 1], [0, 2], [0, 4],
        [0, 8], [16, 4], [32, 8], [64, 0], [128, 0], [0, 16], [0, 32],
    ]
    shared: tl.constexpr = tlx.shared_linear_layout_encoding(bases, alignment=128)
    view = tlx.local_reinterpret(buffer, tl.uint8, (BK // 2, BN), layout=shared)
    return tlx.local_load(view, layout=RHS, relaxed=True)


@triton.jit
def _gate_up_lds(A, AS, W, WS, a_off, as_off, n, valid, prefetch,
                 BN: tl.constexpr, BK: tl.constexpr, WARPS: tl.constexpr, RHS: tl.constexpr):
    gate_buf, up_buf, copy_offsets = prefetch
    acc = tl.full((16, BN), 0, tl.float32)
    up = tl.full((16, BN), 0, tl.float32)
    for i in tl.range(0, 4096 // BK, num_stages=1):
        tile = i
        a = tlx.buffer_load(A + tile * (BK // 2), tl.max_contiguous(a_off, (1, 16)),
                            valid[:, None], other=0, contiguity=16)
        asc = tlx.buffer_load(AS + tile * (BK // 32), as_off, valid[:, None], other=127)
        gs = _load_scale_words(WS, n, tile, BN, BK, WARPS, ".ca")
        us = _load_scale_words(WS, n + 4096, tile, BN, BK, WARPS, ".ca")
        if i < 4096 // BK - 1:
            tlx.async_load_wait_group(1)
        else:
            tlx.async_load_wait_group(0)
        w = _load_lds_rhs(gate_buf[i % 2], BN, BK, RHS)
        wu = _load_lds_rhs(up_buf[i % 2], BN, BK, RHS)
        if i + 2 < 4096 // BK:
            next_tile = (tile + 2) % (4096 // BK)
            ptr = W + next_tile * (BK * 8)
            g = tlx.buffer_load_to_local(gate_buf[i % 2], ptr, copy_offsets, contiguity=16)
            u = tlx.buffer_load_to_local(up_buf[i % 2], ptr + 4096 * 2048, copy_offsets, contiguity=16)
            tlx.async_load_commit_group([g, u])
        acc = tl.dot_scaled(a, asc, "e2m1", w, gs, "e2m1", acc)
        up = tl.dot_scaled(a, asc, "e2m1", wu, us, "e2m1", up)
    return acc, up


@triton.jit
def _or(a, b):
    return a | b


@triton.jit
def _popc(x):
    return tl.extra.libdevice.popc(x.to(tl.int32, bitcast=True))


@triton.jit
def _nth_set_bit(bits, rank):
    base = tl.full((), 0, tl.int32)
    for shift in tl.static_range(4, -1, -1):
        half = 1 << shift
        lo_count = _popc(bits & ((1 << half) - 1))
        high = rank >= lo_count
        bits = tl.where(high, bits >> half, bits)
        rank = tl.where(high, rank - lo_count, rank)
        base = tl.where(high, base + half, base)
    return base


@triton.jit
def _project_tile(
    A, AS, W, WS, OUT, OS, slot, valid, expert, nblock, prefetch,
    ROWS: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, ACT: tl.constexpr, WARPS: tl.constexpr,
):
    src = slot // 8 if ACT else slot
    n = nblock * BN + tl.arange(0, BN)
    kp = tl.arange(0, BK // 2)
    ks = tl.arange(0, BK // 32)
    wn: tl.constexpr = 8192 if ACT else 4096
    w_base = W + expert * (wn * 2048)
    s_base = WS + expert * (wn * 128)
    mma: tl.constexpr = tlx.amd_mfma_layout(4, [16, 16, 128], True, [1, WARPS])
    lhs: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=16)
    rhs: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=16)
    KS: tl.constexpr = BK // 32
    as_layout: tl.constexpr = tlx.layout(
        shape=((16, 4, WARPS), (KS // 4,)), stride=((KS, 1, 0), (4,))
    )
    a_rows = tlx.require_layout(src, tlx.slice_layout(lhs, 1))
    a_k = tlx.require_layout(kp, tlx.slice_layout(lhs, 0))
    a_off = a_rows[:, None] * 2048 + a_k[None, :]
    if ACT:
        as_off = tlx.require_layout(src[:, None] * 128 + ks[None, :], as_layout)
    else:
        group = tl.arange(0, 4)
        STEPS: tl.constexpr = BK // 128
        packed_as_layout: tl.constexpr = tlx.layout(
            shape=((16, 4, WARPS), (1,)), stride=((4, 1, 0), (0,)),
        )
        as_off = tlx.require_layout(
            src[:, None] * (128 // STEPS) + (group * (32 // STEPS))[None, :],
            packed_as_layout,
        )
    w_off = tlx.require_layout(_weight_offsets(n, BK), rhs)

    if ACT and ROWS == 128:
        acc, up = _gate_up_lds(A, AS, w_base, s_base, a_off, as_off, n, valid,
                              prefetch, BN, BK, WARPS, rhs)
    else:
        acc = tl.full((16, BN), 0, tl.float32)
        if ACT:
            up = tl.full((16, BN), 0, tl.float32)
        # Stagger the starting K tile across the small M8 projection grid.
        rotation = (nblock + expert) % (4096 // BK) if ROWS == 64 else 0
        # Load directly into the operand layouts, one tile ahead of the MFMA.
        current = _load_operands(A, AS, w_base, s_base, a_off, as_off, w_off, n, rotation,
                                 valid, BN, BK, WARPS, ACT)
        for tile in tl.range(1, 4096 // BK, num_stages=1):
            next_tile = (tile + rotation) % (4096 // BK)
            following = _load_operands(A, AS, w_base, s_base, a_off, as_off, w_off, n, next_tile,
                                       valid, BN, BK, WARPS, ACT)
            acc = tl.dot_scaled(current[0], current[1], "e2m1", current[2], current[3], "e2m1", acc)
            if ACT:
                up = tl.dot_scaled(current[0], current[1], "e2m1", current[4], current[5], "e2m1", up)
            current = following
        acc = tl.dot_scaled(current[0], current[1], "e2m1", current[2], current[3], "e2m1", acc)
        if ACT:
            up = tl.dot_scaled(current[0], current[1], "e2m1", current[4], current[5], "e2m1", up)
    if ACT:
        x = (acc * tl.sigmoid(acc) * up).to(tl.bfloat16)
        q, s = _requantize(x, BN)
        pn = nblock * (BN // 2) + tl.arange(0, BN // 2)
        sn = nblock * (BN // 32) + tl.arange(0, BN // 32)
        tl.store(OUT + slot[:, None] * 2048 + pn[None, :], q, valid[:, None])
        # Consecutive bytes are the K-step scales consumed by one MFMA lane.
        scale_offset = sn % 4 * 32 + sn // 4
        tl.store(OS + slot[:, None] * 128 + scale_offset[None, :], s, valid[:, None])
    else:
        tl.store(OUT + slot[:, None] * 4096 + n[None, :], acc, valid[:, None])


@triton.jit
def _project_impl(
    A, AS, W, WS, SLOTS, IDS, OUT, OS,
    ROWS: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ACT: tl.constexpr, WARPS: tl.constexpr,
    START: tl.constexpr, META_ONLY: tl.constexpr,
):
    block = tl.program_id(1)

    nblock = tl.program_id(0)
    if ACT:
        if ROWS == 64:
            save_metadata = nblock == 0
        else:
            save_metadata = META_ONLY
        # All waves see the same route words. A compact expert ordinal
        # selects one set bit of the local expert mask.
        route_layout: tl.constexpr = tlx.layout(shape=((64, WARPS), (ROWS // 64,)),
                                                stride=((1, 0), (64,)))
        route = tlx.require_layout(tl.arange(0, ROWS), route_layout)
        ids = tl.load(IDS + route) - START
        local = (ids >= 0) & (ids < 32)
        active = tl.reduce(tl.where(local, 1 << (ids & 31), 0).to(tl.uint32), 0, _or)
        num_active = _popc(active)
        if save_metadata:
            ordinals = block + tl.arange(0, 32) * tl.num_programs(1)
            tl.store(SLOTS + 32 * ROWS + ordinals, 0, (ordinals >= num_active) & (ordinals < 32))
        for ordinal in tl.range(block, num_active, tl.num_programs(1), num_stages=1):
            expert = _nth_set_bit(active, ordinal)
            if ROWS == 128 and not META_ONLY:
                # Start both K tiles while this expert's slots are still being ranked.
                prefetch = _prefetch_lds(W, expert, nblock, BN, BK)
            else:
                prefetch = None
            hits = ids == expert
            if ROWS == 64:
                lo = tl.reduce(tl.where(hits & (route < 32), 1 << (route & 31), 0).to(tl.uint32), 0, _or)
                hi = tl.reduce(tl.where(hits & (route >= 32), 1 << (route & 31), 0).to(tl.uint32), 0, _or)
                lower = _popc(lo)
                count = lower + _popc(hi)
            else:
                word_index = tl.arange(0, ROWS // 32)
                match_bits = tl.where(hits, 1 << (route & 31), 0).to(tl.uint32)
                words = tl.reduce(tl.reshape(match_bits, (ROWS // 32, 32)), 1, _or)
                count = tl.sum(_popc(words), 0)
            if save_metadata:
                if count > 3:
                    tl.store(SLOTS + 32 * ROWS + ordinal, expert | (count << 8))
            tiles = tl.cdiv(count, 16)
            for tile in tl.range(tiles, num_stages=1):
                rank = tile * 16 + tl.arange(0, 16)
                if ROWS == 64:
                    low = rank < lower
                    slot = tl.where(rank < count,
                                    _nth_set_bit(tl.where(low, lo, hi), tl.where(low, rank, rank - lower))
                                    + tl.where(low, 0, 32), ROWS)
                else:
                    base = 0
                    mask = tl.full((16,), 0, tl.uint32)
                    word_offset = tl.full((16,), 0, tl.int32)
                    word_rank = tl.full((16,), 0, tl.int32)
                    for i in tl.static_range(ROWS // 32):
                        bits = tl.sum(tl.where(word_index == i, words, 0), 0).to(tl.uint32)
                        stop = base + _popc(bits)
                        take = (rank >= base) & (rank < stop)
                        mask = tl.where(take, bits, mask)
                        word_offset = tl.where(take, i * 32, word_offset)
                        word_rank = tl.where(take, rank - base, word_rank)
                        base = stop
                    slot = tl.where(rank < count, word_offset + _nth_set_bit(mask, word_rank), ROWS)
                if save_metadata:
                    if count <= 3:
                        # The low byte identifies the expert and marks the packed form.
                        # Each remaining byte holds a route slot or the padding sentinel.
                        shift = ((rank + 1) & 3) * 8
                        packed = tl.reduce(
                            tl.where(rank < 3, slot.to(tl.uint32) << shift, 0), 0, _or,
                        )
                        header = packed | 128 | expert.to(tl.uint32)
                        tl.store(SLOTS + 32 * ROWS + ordinal, header.to(tl.int32, bitcast=True))
                    else:
                        tl.store(SLOTS + ordinal * ROWS + rank, slot)
                if not META_ONLY:
                    _project_tile(A, AS, W, WS, OUT, OS, slot, slot < ROWS,
                                  expert, nblock, prefetch, ROWS, BN, BK, ACT, WARPS)
                    if ROWS == 128:
                        if tile + 1 < tiles:
                            # The projection has drained both buffers for this route block.
                            gate_buf, up_buf, off = prefetch
                            _initial_weight_tiles(W + expert * (8192 * 2048), gate_buf, up_buf, off, BK)
    else:
        metadata = tl.load(SLOTS + 32 * ROWS + block).to(tl.uint32, bitcast=True)
        expert = (metadata & 31).to(tl.int32)
        packed = (metadata & 128) != 0
        count = tl.where(packed, 1, (metadata >> 8).to(tl.int32))
        for tile in tl.range(tl.cdiv(count, 16), num_stages=1):
            rank = tl.arange(0, 16)
            if packed:
                shift = ((rank + 1) & 3) * 8
                slot = tl.where(rank < 3, ((metadata >> shift) & 255).to(tl.int32), ROWS)
            else:
                slot = tl.load(SLOTS + block * ROWS + tile * 16 + rank)
            _project_tile(A, AS, W, WS, OUT, OS, slot, slot < ROWS,
                          expert, nblock, None, ROWS, BN, BK, ACT, WARPS)


@triton.jit
def _project(
    A, AS, W, WS, SLOTS, IDS, OUT, OS,
    ROWS: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ACT: tl.constexpr, WARPS: tl.constexpr, START: tl.constexpr = 0,
):
    if ACT and ROWS == 128:
        # The extra N tile writes route lists only. A constexpr role lets
        # projection tiles skip metadata stores throughout the K pipeline.
        if tl.program_id(0) == 4096 // BN:
            _project_impl(A, AS, W, WS, SLOTS, IDS, OUT, OS, ROWS, BN, BK, ACT, WARPS, START, True)
        else:
            _project_impl(A, AS, W, WS, SLOTS, IDS, OUT, OS, ROWS, BN, BK, ACT, WARPS, START, False)
    else:
        _project_impl(A, AS, W, WS, SLOTS, IDS, OUT, OS, ROWS, BN, BK, ACT, WARPS, START, False)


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
    """Unweighted per-(token, slot) expert rows BF16 [M * 8, 4096]. Only rows whose route hits a local expert
    (``local_start <= ids < local_start + 32``) are defined.

    x: BF16 [M, 4096] expert input (not read when ``quantized`` is given). ids: int32 [M, 8] global expert ids.
    w13 / w2: uint8 [32, 8192, 2048] / [32, 4096, 2048] MXFP4 (AITER A4W4 / A16W4 preshuffles).
    s13 / s2: uint8 [32, 8192, 128] / [32, 4096, 128] E8M0 scales (aiter shuffled layout when ``shuffled``).
    quantized: per-row MXFP4 input (uint8 [M, 2048], uint8 [M, 128] E8M0)."""
    m = ids.shape[0]
    if not (
        shuffled and m in (8, 16) and ids.shape == (m, 8)
        and ids.dtype == torch.int32 and ids.is_contiguous() and quantized is not None
        and w13.shape == (32, 8192, 2048) and w2.shape == (32, 4096, 2048)
        and s13.shape == (32, 8192, 128) and s2.shape == (32, 4096, 128)
        and quantized[0].shape == (m, 2048) and quantized[1].shape == (m, 128)
        and all(t.dtype == torch.uint8 and t.is_contiguous() for t in (w13, w2, s13, s2, *quantized))
        and triton.runtime.driver.active.get_current_target().arch == "gfx950"
    ):
        return compact_a4_experts(
            x, ids, w13, w2, s13, s2, local_start=local_start, shuffled=shuffled, quantized=quantized
        )
    rows = m * 8
    slots = torch.empty(32 * rows + 32, device=ids.device, dtype=torch.int32)
    inter = torch.empty((rows, 2048), device=ids.device, dtype=torch.uint8)
    scales = torch.empty((rows, 128), device=ids.device, dtype=torch.uint8)
    y = torch.empty((rows, 4096), device=ids.device, dtype=torch.bfloat16)
    bn = 32 if m == 8 else 64
    warps = bn // 16
    _project[(4096 // bn + int(m == 16), m)](
        *quantized, w13, s13, slots, ids, inter, scales, rows, bn, 512,
        True, warps, local_start, num_warps=warps, num_stages=1, matrix_instr_nonkdim=16,
    )
    _project[(4096 // bn, 32)](
        inter, scales, w2, s2, slots, ids, y, y, rows, bn, 512 if m == 8 else 256,
        False, warps, local_start, num_warps=warps, num_stages=1, matrix_instr_nonkdim=16,
    )
    return y
