"""Muse Spark target-verify attention on the FP8 paged KV cache."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import cdna4
from sglang.kernels.ops.attention.muse_verify_flydsl import gqa_verify_flydsl
from sglang.kernels.ops.attention.swa_verify_splitkv import swa_verify_splitkv
from sglang.kernels.ops.attention.verify_reduce_norm_gate import verify_reduce_norm_gate

QL = 8  # verify tokens per request
HEAD_DIM = 64
SOFTMAX_SCALE = HEAD_DIM**-0.5
NORM_EPS = 1e-5  # rms_norm_eps of the weightless output norm
WINDOW = 2047  # sliding layers: window_size (2046, 0), 2047 keys per query including itself


@triton.jit
def _verify_partials(
    Q, K, V, Seq, Table, Cu, KScale, Partial, LogSum,
    TABLE_STRIDE: tl.constexpr, WINDOW_SIZE: tl.constexpr, SPLITS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, SINGLE_TILE: tl.constexpr, RECORD_WIDTH: tl.constexpr,
    SMALL_POOL: tl.constexpr,
):
    if SINGLE_TILE:
        group = tl.program_id(0)
        split = tl.program_id(1)
    else:
        split = tl.program_id(0)
        group = tl.program_id(1)
    request = tl.program_id(2)
    kv_head = group // (64 // BM)
    query_block = group % (64 // BM)
    q_start = tl.load(Cu + request)
    q_len = tl.load(Cu + request + 1) - q_start
    kv_len = tl.load(Seq + request).to(tl.int32)
    scale = (0.125 * 1.4426950408889634) * tl.load(KScale)

    m = query_block * BM + tl.arange(0, BM)
    d = tl.arange(0, 64)
    q_token = m // 8
    q_head = kv_head * 8 + m % 8
    row = (q_start + q_token) * 16 + q_head
    q = tl.load(Q + row[:, None] * 64 + d[None, :], q_token[:, None] < q_len, 0)
    pos = kv_len - q_len + q_token

    low = 0
    if WINDOW_SIZE:
        first_pos = kv_len - q_len + query_block * (BM // 8)
        low = tl.maximum(0, first_pos - WINDOW_SIZE + 1)
    last_token = tl.minimum((query_block + 1) * (BM // 8), q_len)
    high = tl.maximum(0, kv_len - q_len + last_token)
    if SINGLE_TILE:
        iterations = 1
    else:
        first_tile = low // BN
        tiles = tl.maximum(0, tl.cdiv(high, BN) - first_tile)
        active = tl.maximum(1, tl.minimum(SPLITS, tiles))
        begin = first_tile + split * tiles // active
        end = first_tile + tl.minimum(split + 1, active) * tiles // active
        iterations = end - begin

    maximum = tl.full((BM,), float("-inf"), tl.float32)
    denom = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, 64), tl.float32)
    for step in range(iterations):
        if SINGLE_TILE:
            # Starting at the window boundary avoids a partially used extra split.
            key = low + split * BN + tl.arange(0, BN)
            physical = tl.load(Table + request * TABLE_STRIDE + (key >> 4), key < high, 0)
            if not SMALL_POOL:
                physical = physical.to(tl.int64)
            offset = physical * 2048 + (key & 15) * 128
        else:
            tile = begin + step
            page = tile * (BN // 16) + tl.arange(0, BN // 16)
            physical = tl.load(Table + request * TABLE_STRIDE + page, page * 16 < high, 0)
            # Large pools need wide byte offsets before adding the cache base.
            if not SMALL_POOL:
                physical = physical.to(tl.int64)
            offset = tl.reshape(
                physical[:, None] * 2048 + tl.arange(0, 16)[None, :] * 128,
                (BN,),
            )
            key = tile * BN + tl.arange(0, BN)
        ptr = offset[:, None] + kv_head * 64 + d[None, :]
        k = tl.load(K + ptr, key[:, None] < high, 0.0, cache_modifier=".cv").to(tl.bfloat16)
        v = tl.load(V + ptr, key[:, None] < high, 0.0, cache_modifier=".cv")
        scores = tl.dot(q, tl.trans(k)) * scale
        valid = (key[None, :] <= pos[:, None]) & (q_token[:, None] < q_len)
        if WINDOW_SIZE:
            valid &= key[None, :] > pos[:, None] - WINDOW_SIZE
        scores = tl.where(valid, scores, float("-inf"))
        next_maximum = tl.maximum(maximum, tl.max(scores, 1))
        safe_maximum = tl.where(next_maximum == float("-inf"), 0.0, next_maximum)
        p = tl.exp2(scores - safe_maximum[:, None])
        alpha = tl.exp2(maximum - safe_maximum)
        denom = denom * alpha + tl.sum(p, 1)
        if SINGLE_TILE:
            # E5M2 can represent the small residual directly, so the two
            # native FP8 products can share one FP32 accumulator.
            p8 = p.to(tl.float8e4nv)
            residual = (p - p8.to(tl.float32)).to(tl.float8e5)
            acc = tl.dot(residual, v, tl.dot(p8, v))
        else:
            acc = tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16), acc * alpha[:, None])
        maximum = next_maximum

    index = row * SPLITS + split
    if RECORD_WIDTH == 64:
        log_ptr = LogSum + index
    else:
        # The packed window record keeps its FP32 log mass after the FP16 mean.
        log_ptr = (Partial + index * RECORD_WIDTH + 64).to(tl.pointer_type(tl.float32))
    tl.store(log_ptr, maximum + tl.log2(denom), q_token < q_len)
    mean = acc * (1.0 / tl.where(denom > 0, denom, 1.0))[:, None]
    tl.store(Partial + index[:, None] * RECORD_WIDTH + d[None, :], mean, q_token[:, None] < q_len)


@triton.jit
def _verify_merge(
    Partial, LogSum, VScale, Gate, Out,
    GATE_ROW: tl.constexpr, GATE_COL: tl.constexpr, SPLITS: tl.constexpr, RECORD_WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    splits = tl.arange(0, triton.next_power_of_2(SPLITS))
    d = tl.arange(0, 64)
    index = row * SPLITS + splits
    if RECORD_WIDTH == 64:
        log_ptr = LogSum + index
    else:
        log_ptr = (Partial + index * RECORD_WIDTH + 64).to(tl.pointer_type(tl.float32))
    log_sum = tl.load(log_ptr, splits < SPLITS, float("-inf"))
    top = tl.max(log_sum, 0)
    top = tl.where(top == float("-inf"), 0.0, top)
    factor = tl.exp2(log_sum - top)
    total = tl.sum(factor, 0)
    values = tl.load(Partial + index[:, None] * RECORD_WIDTH + d[None, :], splits[:, None] < SPLITS, 0).to(tl.float32)
    merged = tl.sum(values * factor[:, None], 0)
    v_scale = tl.load(VScale)
    x = (merged * (v_scale / tl.where(total > 0, total, 1.0))).to(tl.bfloat16).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 64) + 1e-5)
    gate = tl.load(Gate + (row // 16) * GATE_ROW + ((row % 16) * 64 + d) * GATE_COL)
    tl.store(Out + row * 64 + d, (x * inv_rms) * tl.sigmoid(gate.to(tl.float32)))


@gluon.jit
def _full_kv_addresses(
    Table, start, kv_head, high,
    BN: gl.constexpr, LOAD: gl.constexpr, OFFSET_BITS: gl.constexpr, MASKED: gl.constexpr,
    VALUE: gl.constexpr, SHARED: gl.constexpr,
):
    n = gl.arange(0, BN, layout=gl.SliceLayout(1, LOAD))
    d = gl.arange(0, 64, layout=gl.SliceLayout(0, LOAD))
    phase = (n // SHARED.per_phase) % SHARED.max_phase
    vector = (d // SHARED.vec)[None, :] ^ phase[:, None]
    d = vector * SHARED.vec + (d % SHARED.vec)[None, :]
    if VALUE:
        n = (n & ~31) + (n & 3) + ((n & 4) << 2) + ((n & 24) >> 1)
    table = Table + (start >> 4)
    if MASKED:
        pages = (high - start + 15) >> 4
        page = gl.load(table + (n >> 4), (n >> 4) < pages, 0)
    else:
        page = gl.load(table + (n >> 4))
    if OFFSET_BITS == 64:
        page = page.to(gl.int64)
    elif OFFSET_BITS == 32:
        page = page.to(gl.uint32)
    offset = page[:, None] * 2048 + (n[:, None] & 15) * 128 + kv_head * 64 + d
    return offset, start + n


@gluon.jit
def _full_kv_tile_addresses(
    Table, start, kv_head, high,
    BN: gl.constexpr, LOAD: gl.constexpr, OFFSET_BITS: gl.constexpr, MASKED: gl.constexpr,
    K_LAYOUT: gl.constexpr, V_LAYOUT: gl.constexpr,
):
    ko, key = _full_kv_addresses(Table, start, kv_head, high, BN, LOAD, OFFSET_BITS, MASKED, False, K_LAYOUT)
    vo, value_key = _full_kv_addresses(Table, start, kv_head, high, BN, LOAD, OFFSET_BITS, MASKED, True, V_LAYOUT)
    return ko, vo, key, value_key


@gluon.jit
def _stage_full_kv(
    K, V, Table, k_stage, v_stage, start, kv_head, high,
    BN: gl.constexpr, LOAD: gl.constexpr, OFFSET_BITS: gl.constexpr, MASKED: gl.constexpr,
):
    ko, vo, key, value_key = _full_kv_tile_addresses(
        Table, start, kv_head, high, BN, LOAD, OFFSET_BITS, MASKED, k_stage.type.layout, v_stage.type.layout,
    )
    _copy_full_kv(K, V, k_stage, v_stage, ko, vo, key, value_key, high, OFFSET_BITS, MASKED)


@gluon.jit
def _copy_full_kv(
    K, V, k_stage, v_stage, ko, vo, key, value_key, high, OFFSET_BITS: gl.constexpr, MASKED: gl.constexpr,
):
    if MASKED:
        k_mask = (key < high)[:, None]
        v_mask = (value_key < high)[:, None]
    else:
        k_mask = None
        v_mask = None
    # Select each lane's source vector in the destination's physical bank order.
    # Copy into the linear LDS view and read through the swizzled view for MFMA.
    LINEAR: gl.constexpr = gl.SwizzledSharedLayout(16, 1, 1, [1, 0])
    k_dest = k_stage.reinterpret(layout=LINEAR)
    v_dest = v_stage.reinterpret(layout=LINEAR)
    other: gl.constexpr = 0.0 if MASKED else None
    if OFFSET_BITS == 31:
        cdna4.async_copy.buffer_load_to_shared(k_dest, K, ko, k_mask, other, cache_modifier=".cv")
        cdna4.async_copy.buffer_load_to_shared(v_dest, V, vo, v_mask, other, cache_modifier=".cv")
    else:
        cdna4.async_copy.global_load_to_shared(k_dest, K + ko.to(gl.int64), k_mask, other, cache_modifier=".cv")
        cdna4.async_copy.global_load_to_shared(v_dest, V + vo.to(gl.int64), v_mask, other, cache_modifier=".cv")
    cdna4.async_copy.commit_group()


@gluon.jit
def _consume_full_tile(
    k_slots, v_slots, q, pos, q_valid, ns, scale, start_key, maximum, denom, acc,
    BN: gl.constexpr, BM: gl.constexpr, CHUNK: gl.constexpr, A: gl.constexpr, B: gl.constexpr,
    C: gl.constexpr, MASKED: gl.constexpr, LINEAR: gl.constexpr = False,
):
    key = start_key + ns
    k = cdna4.async_copy.load_shared_relaxed(k_slots.slice(CHUNK * BN, BN), A).to(gl.bfloat16)
    scores = cdna4.mfma(k, q, gl.full((BN, BM), 0.0, gl.float32, C)) * scale
    if MASKED:
        valid = (key[:, None] <= pos[None, :]) & q_valid[None, :]
        scores = gl.where(valid, scores, float("-inf"))
    if LINEAR:
        p = gl.exp2(scores)
        # The MFMA layout assigns 16 key lanes per query. Sum each lane's
        # local keys here and reduce across lanes after the last tile.
        denom += gl.sum(p.reshape((BN // 16, 16, BM)), 0)
    else:
        next_maximum = gl.maximum(maximum, gl.max(scores, 0))
        safe_maximum = gl.where(next_maximum == float("-inf"), 0.0, next_maximum)
        p = gl.exp2(scores - safe_maximum[None, :])
        alpha = gl.exp2(maximum - safe_maximum)
        denom = denom * alpha + gl.sum(p, 0)
    # The key permutation matches the two QK accumulator tiles
    # to a PV operand without moving data between lanes.
    packed_p = p.to(gl.bfloat16).reshape((BN // 32, 2, 4, 4, BM))
    packed_p = packed_p.permute((0, 2, 1, 3, 4)).reshape((BN, BM))
    pb = gl.convert_layout(packed_p, B, assert_trivial=True)
    va = cdna4.async_copy.load_shared_relaxed(v_slots.slice(CHUNK * BN, BN).permute((1, 0)), A).to(gl.bfloat16)
    if LINEAR:
        acc = cdna4.mfma(va, pb, acc)
    else:
        acc = cdna4.mfma(va, pb, acc * alpha[None, :])
        maximum = next_maximum
    return maximum, denom, acc


@gluon.jit
def _full_group(
    K, V, Table, k_slots, v_slots, q, pos, q_valid, ns, scale, start_key, kv_head, high, first_pos,
    maximum, denom, acc,
    BN: gl.constexpr, BM: gl.constexpr, TILES: gl.constexpr, LOAD: gl.constexpr,
    OFFSET_BITS: gl.constexpr, A: gl.constexpr, B: gl.constexpr, C: gl.constexpr, LINEAR: gl.constexpr,
):
    extent: gl.constexpr = triton.next_power_of_2(TILES) * BN
    gl.barrier()
    if start_key + extent <= first_pos + 1:
        _stage_full_kv(K, V, Table, k_slots, v_slots, start_key, kv_head, high, extent, LOAD, OFFSET_BITS, False)
        cdna4.async_copy.wait_group(0)
        gl.barrier()
        for chunk in gl.static_range(TILES):
            maximum, denom, acc = _consume_full_tile(
                k_slots, v_slots, q, pos, q_valid, ns, scale, start_key + chunk * BN,
                maximum, denom, acc, BN, BM, chunk, A, B, C, False, LINEAR,
            )
    else:
        cutoff = gl.minimum(high, start_key + TILES * BN)
        _stage_full_kv(K, V, Table, k_slots, v_slots, start_key, kv_head, cutoff, extent, LOAD, OFFSET_BITS, True)
        cdna4.async_copy.wait_group(0)
        gl.barrier()
        for chunk in gl.static_range(TILES):
            maximum, denom, acc = _consume_full_tile(
                k_slots, v_slots, q, pos, q_valid, ns, scale, start_key + chunk * BN,
                maximum, denom, acc, BN, BM, chunk, A, B, C, True, LINEAR,
            )
    return maximum, denom, acc


@gluon.jit
def _full_single_group(
    K, V, Table, k_slots, v_slots, q, pos, q_valid, ns, scale, start, kv_head, high, maximum, denom, acc,
    BN: gl.constexpr, BM: gl.constexpr, LOAD: gl.constexpr, OFFSET_BITS: gl.constexpr,
    A: gl.constexpr, B: gl.constexpr, C: gl.constexpr, MASK_SCORE: gl.constexpr,
):
    gl.barrier()
    if start + BN <= high:
        _stage_full_kv(K, V, Table, k_slots, v_slots, start, kv_head, high, BN, LOAD, OFFSET_BITS, False)
    else:
        _stage_full_kv(K, V, Table, k_slots, v_slots, start, kv_head, high, BN, LOAD, OFFSET_BITS, True)
    cdna4.async_copy.wait_group(0)
    gl.barrier()
    return _consume_full_tile(
        k_slots, v_slots, q, pos, q_valid, ns, scale, start,
        maximum, denom, acc, BN, BM, 0, A, B, C, MASK_SCORE,
    )


@gluon.jit
def _full_multiple_groups(
    K, V, table, k_slots, v_slots, q, pos, q_valid, ns, scale, kv_head, high, first_pos,
    begin, iterations, maximum, denom, acc,
    BN: gl.constexpr, BM: gl.constexpr, FILL: gl.constexpr, LOAD: gl.constexpr, OFFSET_BITS: gl.constexpr,
    A: gl.constexpr, B: gl.constexpr, C: gl.constexpr, LINEAR: gl.constexpr,
):
    complete = iterations // FILL
    for group in range(complete):
        start_key = (begin + group * FILL) * BN
        maximum, denom, acc = _full_group(
            K, V, table, k_slots, v_slots, q, pos, q_valid, ns, scale, start_key, kv_head, high, first_pos,
            maximum, denom, acc, BN, BM, FILL, LOAD, OFFSET_BITS, A, B, C, LINEAR,
        )
    # Stage a small remainder separately so interior groups stay unmasked.
    start_key = (begin + complete * FILL) * BN
    tail = iterations % FILL
    for count in gl.static_range(1, FILL):
        if tail == count:
            extent: gl.constexpr = triton.next_power_of_2(count) * BN
            maximum, denom, acc = _full_group(
                K, V, table, k_slots.slice(0, extent), v_slots.slice(0, extent),
                q, pos, q_valid, ns, scale, start_key, kv_head, high, first_pos,
                maximum, denom, acc, BN, BM, count, LOAD, OFFSET_BITS, A, B, C, LINEAR,
            )
    return maximum, denom, acc


@gluon.jit
def _full_pipelined_groups(
    K, V, table, k_slots, v_slots, q, pos, q_valid, ns, scale, kv_head, high, first_pos,
    begin, iterations, maximum, denom, acc,
    BN: gl.constexpr, BM: gl.constexpr, FILL: gl.constexpr, LOAD: gl.constexpr, OFFSET_BITS: gl.constexpr,
    A: gl.constexpr, B: gl.constexpr, C: gl.constexpr,
):
    start = begin * BN
    if ((iterations == FILL + 2) | (iterations == FILL + 3)) & (start + iterations * BN <= first_pos + 1):
        k0 = k_slots.slice(0, 2 * BN)
        v0 = v_slots.slice(0, 2 * BN)
        k1 = k_slots.slice(2 * BN, 2 * BN)
        v1 = v_slots.slice(2 * BN, 2 * BN)
        mid = start + 2 * BN
        tail_start = start + FILL * BN
        # Resolve all three pairs' page addresses ahead of the copies. Waiting
        # on a later page lookup can otherwise drain earlier async copies.
        ko0, vo0, key0, vk0 = _full_kv_tile_addresses(
            table, start, kv_head, high, 2 * BN, LOAD, OFFSET_BITS, False, k0.type.layout, v0.type.layout,
        )
        ko1, vo1, key1, vk1 = _full_kv_tile_addresses(
            table, mid, kv_head, high, 2 * BN, LOAD, OFFSET_BITS, False, k1.type.layout, v1.type.layout,
        )
        ko2, vo2, key2, vk2 = _full_kv_tile_addresses(
            table, tail_start, kv_head, high, 2 * BN, LOAD, OFFSET_BITS, False, k0.type.layout, v0.type.layout,
        )
        _copy_full_kv(K, V, k0, v0, ko0, vo0, key0, vk0, high, OFFSET_BITS, False)
        _copy_full_kv(K, V, k1, v1, ko1, vo1, key1, vk1, high, OFFSET_BITS, False)
        cdna4.async_copy.wait_group(1)
        gl.barrier()
        for chunk in gl.static_range(2):
            maximum, denom, acc = _consume_full_tile(
                k0, v0, q, pos, q_valid, ns, scale, start + chunk * BN,
                maximum, denom, acc, BN, BM, chunk, A, B, C, False, True,
            )
        # All waves must finish reading the first pair before overwriting it.
        gl.barrier()
        _copy_full_kv(K, V, k0, v0, ko2, vo2, key2, vk2, high, OFFSET_BITS, False)
        cdna4.async_copy.wait_group(1)
        gl.barrier()
        for chunk in gl.static_range(2):
            maximum, denom, acc = _consume_full_tile(
                k1, v1, q, pos, q_valid, ns, scale, mid + chunk * BN,
                maximum, denom, acc, BN, BM, chunk, A, B, C, False, True,
            )
        cdna4.async_copy.wait_group(0)
        gl.barrier()
        for chunk in gl.static_range(2):
            maximum, denom, acc = _consume_full_tile(
                k0, v0, q, pos, q_valid, ns, scale, tail_start + chunk * BN,
                maximum, denom, acc, BN, BM, chunk, A, B, C, False, True,
            )
        if iterations == FILL + 3:
            maximum, denom, acc = _full_group(
                K, V, table, k_slots.slice(0, BN), v_slots.slice(0, BN),
                q, pos, q_valid, ns, scale, tail_start + 2 * BN, kv_head, high, first_pos,
                maximum, denom, acc, BN, BM, 1, LOAD, OFFSET_BITS, A, B, C, True,
            )
    else:
        maximum, denom, acc = _full_multiple_groups(
            K, V, table, k_slots, v_slots, q, pos, q_valid, ns, scale, kv_head, high, first_pos,
            begin, iterations, maximum, denom, acc, BN, BM, FILL, LOAD, OFFSET_BITS, A, B, C, True,
        )
    return maximum, denom, acc


@gluon.jit
def _full_staged_partials(
    Q, K, V, Seq, Table, Cu, KScale, Partial, LogSum,
    SPLITS: gl.constexpr, OFFSET_BITS: gl.constexpr, TABLE_STRIDE: gl.constexpr,
    BN: gl.constexpr, FILL: gl.constexpr, K_PHASE: gl.constexpr, V_CYCLE: gl.constexpr,
):
    BM: gl.constexpr = 64
    C: gl.constexpr = gl.amd.AMDMFMALayout(4, [16, 16, 32], False, [1, 4])
    A: gl.constexpr = gl.DotOperandLayout(0, C, 8)
    B: gl.constexpr = gl.DotOperandLayout(1, C, 8)
    LOAD: gl.constexpr = gl.BlockedLayout([1, 16], [16, 4], [4, 1], [1, 0])
    # Rotate the LDS banks across rows while preserving 16-byte copy vectors.
    K_SHARED: gl.constexpr = gl.SwizzledSharedLayout(16, K_PHASE, 4, [1, 0])
    V_SHARED: gl.constexpr = gl.SwizzledSharedLayout(16, 2, V_CYCLE, [1, 0])

    split = gl.program_id(0)
    kv_head = gl.program_id(1)
    request = gl.program_id(2)
    q_start = gl.load(Cu + request)
    q_len = gl.load(Cu + request + 1) - q_start
    kv_len = gl.load(Seq + request).to(gl.int32)
    scale = (0.125 * 1.4426950408889634) * gl.load(KScale)
    qj = gl.arange(0, BM, layout=gl.SliceLayout(0, B))
    qd = gl.arange(0, 64, layout=gl.SliceLayout(1, B))
    row = (q_start + qj // 8) * 16 + kv_head * 8 + qj % 8
    q = gl.load(Q + row[None, :] * 64 + qd[:, None], (qj // 8 < q_len)[None, :], 0)

    high = gl.maximum(0, kv_len - q_len + gl.minimum(BM // 8, q_len))
    tiles = gl.cdiv(high, BN)
    if FILL == 1:
        begin = split * tiles // SPLITS
        end = (split + 1) * tiles // SPLITS
        iterations = end - begin
    else:
        # Put the splits with one extra tile first so they can start earlier.
        base = tiles // SPLITS
        extra = tiles % SPLITS
        begin = split * base + gl.minimum(split, extra)
        iterations = base + (split < extra).to(gl.int32)

    mj = gl.arange(0, BM, layout=gl.SliceLayout(0, C))
    q_token = mj // 8
    pos = kv_len - q_len + q_token
    out_d = gl.arange(0, 64, layout=gl.SliceLayout(1, C))
    ns = gl.arange(0, BN, layout=gl.SliceLayout(1, C))
    maximum = gl.full((BM,), float("-inf"), gl.float32, gl.SliceLayout(0, C))
    denom = gl.full((BM,), 0.0, gl.float32, gl.SliceLayout(0, C))
    acc = gl.full((64, BM), 0.0, gl.float32, C)
    k_slots = gl.allocate_shared_memory(gl.float8e4nv, (FILL * BN, 64), K_SHARED)
    v_slots = gl.allocate_shared_memory(gl.float8e4nv, (FILL * BN, 64), V_SHARED)
    table = Table + request * TABLE_STRIDE
    first_pos = kv_len - q_len
    if FILL == 1:
        # Only the tiles crossing the first query position need a score mask.
        causal = gl.minimum(end, gl.maximum(begin, (first_pos + 1) // BN))
        for tile in range(begin, causal):
            maximum, denom, acc = _full_single_group(
                K, V, table, k_slots, v_slots, q, pos, q_token < q_len, ns, scale, tile * BN, kv_head, high,
                maximum, denom, acc, BN, BM, LOAD, OFFSET_BITS, A, B, C, False,
            )
        for tile in range(causal, end):
            maximum, denom, acc = _full_single_group(
                K, V, table, k_slots, v_slots, q, pos, q_token < q_len, ns, scale, tile * BN, kv_head, high,
                maximum, denom, acc, BN, BM, LOAD, OFFSET_BITS, A, B, C, True,
            )
    else:
        zero_mass = gl.full((BN, BM), 0.0, gl.float32, C)
        lane_mass = gl.sum(zero_mass.reshape((BN // 16, 16, BM)), 0)
        if FILL == 4:
            maximum, lane_mass, acc = _full_pipelined_groups(
                K, V, table, k_slots, v_slots, q, pos, q_token < q_len, ns, scale, kv_head, high, first_pos,
                begin, iterations, maximum, lane_mass, acc, BN, BM, FILL, LOAD, OFFSET_BITS, A, B, C,
            )
        else:
            maximum, lane_mass, acc = _full_multiple_groups(
                K, V, table, k_slots, v_slots, q, pos, q_token < q_len, ns, scale, kv_head, high, first_pos,
                begin, iterations, maximum, lane_mass, acc, BN, BM, FILL, LOAD, OFFSET_BITS, A, B, C, True,
            )
        denom = gl.convert_layout(gl.sum(lane_mass, 0), gl.SliceLayout(0, C))
        # Leave headroom for the BF16 probability conversion and the FP32
        # value accumulator. Recompute with online rescaling outside this range.
        safe_mass = ((denom >= 2.0**-80) & (denom <= 2.0**110)) | (
            (iterations == 0) | (begin * BN > pos) | (q_token >= q_len)
        )
        if gl.min(safe_mass.to(gl.int32), 0) == 0:
            denom = gl.full((BM,), 0.0, gl.float32, gl.SliceLayout(0, C))
            acc = gl.full((64, BM), 0.0, gl.float32, C)
            maximum, denom, acc = _full_multiple_groups(
                K, V, table, k_slots, v_slots, q, pos, q_token < q_len, ns, scale, kv_head, high, first_pos,
                begin, iterations, maximum, denom, acc, BN, BM, FILL, LOAD, OFFSET_BITS, A, B, C, False,
            )
        else:
            maximum = gl.full((BM,), 0.0, gl.float32, gl.SliceLayout(0, C))

    out_row = (q_start + q_token) * 16 + kv_head * 8 + mj % 8
    index = out_row * SPLITS + split
    gl.store(LogSum + index, maximum + gl.log2(denom), q_token < q_len)
    mean = acc * (1.0 / gl.where(denom > 0, denom, 1.0))[None, :]
    gl.store(Partial + index[None, :] * 64 + out_d[:, None], mean, q_token[None, :] < q_len)


def verify_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    seqused_k: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    gate: torch.Tensor,
    k_descale: torch.Tensor,
    v_descale: torch.Tensor,
    window: int,
) -> torch.Tensor:
    """Return ``sigmoid(gate) * rmsnorm(attention)`` as ``[T, H * 64]`` BF16.

    q [T, H, 64] BF16 (T = 8 * requests), k_cache / v_cache [pages, 16, KVH, 64] float8_e4m3fn (NHD pages),
    seqused_k [n] int64 (KV length including the 8 verify tokens), block_table [n, max_pages] int32,
    cu_seqlens_q [n + 1] int32, gate [T, H * 64] BF16 (a strided view of the QKV-gate projection),
    k_descale / v_descale [1] FP32, window 0 (full layer) or 2047 (sliding layer).
    """
    out = torch.empty((q.shape[0], q.shape[1] * HEAD_DIM), dtype=q.dtype, device=q.device)
    requests = seqused_k.numel()
    if (
        requests > 0
        and q.shape == (requests * QL, 16, HEAD_DIM)
        and q.dtype == torch.bfloat16
        and q.is_contiguous()
        and k_cache.shape[1:] == v_cache.shape[1:] == (16, 2, HEAD_DIM)
        and k_cache.is_contiguous()
        and v_cache.is_contiguous()
        and k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
        and k_descale is not None
        and v_descale is not None
        and block_table.stride(1) == seqused_k.stride(0) == cu_seqlens_q.stride(0) == 1
    ):
        staged_full = window == 0 and requests <= 2
        single_tile = 0 < window <= WINDOW
        if staged_full:
            splits, bn, fill, k_phase, v_cycle = (200, 256, 1, 2, 4) if requests == 1 else (128, 64, 4, 2, 2)
        elif single_tile:
            bm, bn, warps, stages = 16, 64, 1, 1
            splits = triton.cdiv(window + bm // 8 - 1, bn)
        else:
            bm, bn, warps, stages = 64, 128, 4, 2
            splits = 128

        rows = q.shape[0] * q.shape[1]
        record_width = 68 if single_tile else HEAD_DIM
        partial = torch.empty((rows, splits, record_width), device=q.device, dtype=torch.float16)
        log_sum = None if single_tile else torch.empty((rows, splits), device=q.device, dtype=torch.float32)
        pool_bytes = max(k_cache.numel(), v_cache.numel())
        small_pool = pool_bytes < 2**31
        if staged_full:
            # Buffer offsets are signed, while global pointers can use zero-extended offsets.
            offset_bits = 31 if small_pool else 32 if pool_bytes <= 2**32 else 64
            _full_staged_partials[(splits, 2, requests)](
                q, k_cache, v_cache, seqused_k, block_table, cu_seqlens_q, k_descale, partial, log_sum,
                splits, offset_bits, block_table.stride(0), bn, fill, k_phase, v_cycle, num_warps=4, num_stages=3,
            )
        else:
            groups = 128 // bm
            grid = (groups, splits, requests) if single_tile else (splits, groups, requests)
            _verify_partials[grid](
                q, k_cache, v_cache, seqused_k, block_table, cu_seqlens_q, k_descale,
                partial, log_sum, block_table.stride(0), window, splits, bm, bn, single_tile, record_width, small_pool,
                num_warps=warps, num_stages=stages, matrix_instr_nonkdim=16,
                waves_per_eu=4 if single_tile else 0,
            )
        _verify_merge[(rows,)](
            partial, log_sum, v_descale, gate, out, *gate.stride(), splits, record_width,
            num_warps=1, num_stages=1,
        )
        return out

    o = out.view(-1, q.shape[1], HEAD_DIM)
    if window == 0:
        state = gqa_verify_flydsl(
            q, k_cache, v_cache, o, seqused_k, block_table, SOFTMAX_SCALE, k_descale, v_descale, defer_reduce=True,
        )  # fmt: skip
    else:
        state = swa_verify_splitkv(
            q, k_cache, v_cache, o, cu_seqlens_q, QL, seqused_k, None, SOFTMAX_SCALE, True, (window - 1, 0),
            block_table, 0, None, k_descale, v_descale, num_splits=16, defer_reduce=True,
        )  # fmt: skip
    return verify_reduce_norm_gate((*state, v_descale), out.shape, out.dtype, gate.unsqueeze(1), NORM_EPS, None)
