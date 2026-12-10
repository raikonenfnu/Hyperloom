"""Muse Spark target-verify attention on the FP8 paged KV cache."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from sglang.kernels.ops.attention.muse_verify_flydsl import gqa_verify_flydsl
from sglang.kernels.ops.attention.swa_verify_splitkv import swa_verify_splitkv
from sglang.kernels.ops.attention.verify_reduce_norm_gate import verify_reduce_norm_gate

QL = 8  # verify tokens per request
HEAD_DIM = 64
SOFTMAX_SCALE = HEAD_DIM**-0.5
NORM_EPS = 1e-5  # rms_norm_eps of the weightless output norm
WINDOW = 2047  # sliding layers: window_size (2046, 0), 2047 keys per query including itself


@triton.jit
def _rcp(x):
    return tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1", constraints="=v,v", args=[x],
        dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _load_packed_k(k_buf, KEY_TILE: tl.constexpr, WARPS: tl.constexpr):
    # Load FP8 key features as words and convert them in the MFMA operand lanes.
    packed_view = tlx.local_reinterpret(k_buf, tl.uint32, (KEY_TILE, 16))
    packed_layout: tl.constexpr = tlx.layout(
        shape=((16, 4, WARPS), (2, 2, KEY_TILE // 16)),
        stride=((16, 2, 0), (1, 8, 256)),
    )
    packed = tlx.local_load(packed_view, layout=packed_layout)
    low_pair = tl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_bf16_fp8 $0, $1, 1.0",
        constraints="=v,v", args=[packed], dtype=tl.uint32, is_pure=True, pack=1,
    )
    high_pair = tl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_bf16_fp8 $0, $1, 1.0 op_sel:[1,0,0]",
        constraints="=v,v", args=[packed], dtype=tl.uint32, is_pure=True, pack=1,
    )
    pairs = tl.reshape(tl.join(low_pair, high_pair), (KEY_TILE, 32))
    bf16 = tl.join(pairs.to(tl.uint16), (pairs >> 16).to(tl.uint16)).to(tl.bfloat16, bitcast=True)
    return tl.trans(tl.reshape(bf16, (KEY_TILE, 64)))


@triton.jit
def _cache_offsets(
    Pages, req, kv_head, page, in_page, d, TABLE_STRIDE: tl.constexpr, OFFSET_U32: tl.constexpr,
):
    physical = tl.load(Pages + req * TABLE_STRIDE + page)
    if OFFSET_U32:
        # Widen unsigned byte offsets at pointer formation for pools up to 4 GiB.
        offset = physical.to(tl.uint32) * 2048 + in_page.to(tl.uint32) * 128 + kv_head.to(tl.uint32) * 64
        return (offset[:, None] + d[None, :].to(tl.uint32)).to(tl.int64)
    offset = physical.to(tl.int64) * 2048 + in_page * 128 + kv_head * 64
    return offset[:, None] + d[None, :]


@triton.jit
def _prefetch_full_kv(
    K, V, Pages, k_buf, v_buf, req, kv_head, length, last_page, tile, n, d,
    TABLE_STRIDE: tl.constexpr, KEY_TILE: tl.constexpr, OFFSET_U32: tl.constexpr,
):
    tile_page = tile * (KEY_TILE // 16)
    key = tile_page * 16 + n
    page = tl.minimum(tile_page + n // 16, last_page - 1)
    in_page = tl.where(key < length, n % 16, 0)
    offsets = _cache_offsets(Pages, req, kv_head, page, in_page, d, TABLE_STRIDE, OFFSET_U32)
    k_copy = tlx.async_load(K + offsets, k_buf)
    tlx.async_load_commit_group([k_copy])
    v_copy = tlx.async_load(V + offsets, v_buf)
    tlx.async_load_commit_group([v_copy])


@triton.jit
def _verify_partials(
    Q, K, V, Lengths, Pages, KScale, Partial, Stats,
    TABLE_STRIDE: tl.constexpr, WINDOW: tl.constexpr, SPLITS: tl.constexpr,
    KEY_TILE: tl.constexpr, WARPS: tl.constexpr, Q_ROWS: tl.constexpr,
    OFFSET_U32: tl.constexpr, FP8_QK: tl.constexpr,
):
    # Adapted from the NHD direct-K/V path of TLX gfx950_decode.
    split = tl.program_id(0)
    query_block = tl.program_id(1)
    kv_group = query_block // (64 // Q_ROWS)
    req = kv_group // 2
    kv_head = kv_group % 2
    length = tl.load(Lengths + req).to(tl.int32)
    last_page = tl.cdiv(length, 16)
    q_row_begin = (query_block % (64 // Q_ROWS)) * Q_ROWS
    if WINDOW:
        # This query block owns two neighboring positions whose windows
        # span at most 2048 keys. Start the tile grid at the first key.
        first_key = tl.maximum(length - 8 + q_row_begin // 8 - WINDOW + 1, 0)
    pages_per_tile: tl.constexpr = KEY_TILE // 16
    if WINDOW:
        begin = split
        tile_count = 1
    else:
        tiles = tl.cdiv(last_page, pages_per_tile)
        begin = split * tiles // SPLITS
        tile_count = (split + 1) * tiles // SPLITS - begin

    m = q_row_begin + tl.arange(0, Q_ROWS)
    d = tl.arange(0, 64)
    n = tl.arange(0, KEY_TILE)
    token = req * 8 + m // 8
    head = kv_head * 8 + m % 8
    # Load query features into the lanes that will consume them in QK.
    if FP8_QK:
        q_load_layout: tl.constexpr = tlx.layout(
            shape=((32, 2, WARPS), (16, 2, Q_ROWS // (32 * WARPS))),
            stride=((64, 16, 32 * 64), (1, 32, 32 * 64 * WARPS)),
        )
    else:
        q_load_layout: tl.constexpr = tlx.layout(
            shape=((16, 4, WARPS), (8, 2, Q_ROWS // (16 * WARPS))),
            stride=((64, 8, 16 * 64), (1, 32, 16 * 64 * WARPS)),
        )
    q_layout = tlx.require_layout(tl.arange(0, Q_ROWS)[:, None] * 64 + d[None, :], q_load_layout)
    q_rows = tlx.require_layout(token * 16 + head, tlx.slice_layout(q_layout, 1))
    q_features = tlx.require_layout(d, tlx.slice_layout(q_layout, 0))
    q = tlx.buffer_load(Q, q_rows[:, None] * 64 + q_features[None, :])
    qk_scale = tl.load(KScale) * (0.125 * 1.4426950408889634)
    if FP8_QK:
        # Approximate each BF16 query with a high FP8 term and its residual.
        # Fold the descale sign into Q so the row max can use unscaled dots.
        q_direction = tl.where(qk_scale == 0, 0.0, tl.where(qk_scale < 0, -1.0, 1.0))
        q_float = q.to(tl.float32) * q_direction
        q_scale = tl.maximum(tl.max(tl.abs(q_float), 1) * (1.0 / 256.0), 1e-37)
        q_scaled = q_float * _rcp(q_scale)[:, None]
        q_hi = q_scaled.to(K.dtype.element_ty)
        q_lo = (q_scaled - q_hi.to(tl.float32)).to(K.dtype.element_ty)
        scale = tl.where(qk_scale != 0.0, tl.abs(qk_scale) * q_scale, 1.0)
        score_scale = tlx.release_layout(scale)
    position = length - 8 + m // 8
    max_score = tl.full((Q_ROWS,), float("-inf"), tl.float32)
    denom = tl.zeros((Q_ROWS,), tl.float32)
    acc = tl.zeros((Q_ROWS, 64), tl.float32)
    if FP8_QK:
        k_tile = tlx.local_alloc((KEY_TILE, 64), K.dtype.element_ty, 2)
        v_tile = tlx.local_alloc((KEY_TILE, 64), V.dtype.element_ty, 2)
        if tile_count > 0:
            _prefetch_full_kv(
                K, V, Pages, tlx.local_view(k_tile, 0), tlx.local_view(v_tile, 0),
                req, kv_head, length, last_page, begin, n, d, TABLE_STRIDE, KEY_TILE, OFFSET_U32,
            )
    else:
        k_tile = tlx.local_alloc((KEY_TILE, 64), K.dtype.element_ty, 1)
        k_buf = tlx.local_view(k_tile, 0)
        v_tile = tlx.local_alloc((KEY_TILE, 64), V.dtype.element_ty, 1)
        v_buf = tlx.local_view(v_tile, 0)

    for step in range(tile_count):
        tile = begin + step
        if FP8_QK:
            key = tile * KEY_TILE + n
            k_buf = tlx.local_view(k_tile, step % 2)
            v_buf = tlx.local_view(v_tile, step % 2)
            tlx.async_load_wait_group(1)
        else:
            if WINDOW:
                key = first_key + tile * KEY_TILE + n
                # Short contexts still launch the full grid. Read valid cache bytes for padding.
                cache_key = tl.minimum(key.to(tl.uint32), (length - 1).to(tl.uint32))
                page = (cache_key // 16).to(tl.int32)
                in_page = (cache_key % 16).to(tl.int32)
            else:
                tile_page = tile * pages_per_tile
                key = tile_page * 16 + n
                page = tl.minimum(tile_page + n // 16, last_page - 1)
                in_page = tl.where(key < length, n % 16, 0)
            offsets = _cache_offsets(Pages, req, kv_head, page, in_page, d, TABLE_STRIDE, OFFSET_U32)
            k_copy = tlx.async_load(K + offsets, k_buf)
            if WINDOW:
                tlx.async_load_commit_group([k_copy])
                v_offsets = offsets
            else:
                # Swap key bits 2–3 with 4–5 so PV probabilities stay in the
                # lanes that produced the QK scores.
                v_n = (n & ~0x3C) | ((n & 0x0C) << 2) | ((n & 0x30) >> 2)
                v_key = tile_page * 16 + v_n
                v_page = tl.minimum(tile_page + v_n // 16, last_page - 1)
                v_in_page = tl.where(v_key < length, v_n % 16, 0)
                v_offsets = _cache_offsets(Pages, req, kv_head, v_page, v_in_page, d, TABLE_STRIDE, OFFSET_U32)
            v_copy = tlx.async_load(V + v_offsets, v_buf)
            if WINDOW:
                # Leave V in flight while QK and softmax run.
                tlx.async_load_commit_group([v_copy])
                tlx.async_load_wait_group(1)
            else:
                tlx.async_load_commit_group([k_copy, v_copy])
                tlx.async_load_wait_group(0)

        if FP8_QK:
            k = tlx.local_load(tlx.local_trans(k_buf))
            has_next = step + 1 < tile_count
            if has_next:
                next_slot = (step + 1) % 2
                _prefetch_full_kv(
                    K, V, Pages, tlx.local_view(k_tile, next_slot), tlx.local_view(v_tile, next_slot),
                    req, kv_head, length, last_page, tile + 1, n, d, TABLE_STRIDE, KEY_TILE, OFFSET_U32,
                )
        elif WINDOW:
            k = _load_packed_k(k_buf, KEY_TILE, WARPS)
        else:
            k = tlx.local_load(tlx.local_trans(k_buf)).to(tl.bfloat16)
        if not WINDOW and not FP8_QK:
            v = tlx.local_load(v_buf)
        if FP8_QK:
            scores = tl.dot(q_lo, k, tl.dot(q_hi, k))
        else:
            scores = tl.dot(q, k) * qk_scale
        if WINDOW:
            tile_begin = first_key + tile * KEY_TILE
            earliest_query = length - 8 + q_row_begin // 8
            latest_query = earliest_query + Q_ROWS // 8 - 1
            if (tile_begin <= latest_query - WINDOW) | (tile_begin + KEY_TILE - 1 > earliest_query):
                visible = (key[None, :] <= position[:, None]) & (key[None, :] > position[:, None] - WINDOW)
                scores = tl.where(visible, scores, float("-inf"))
        else:
            scores = tl.where(key[None, :] <= position[:, None], scores, float("-inf"))

        tile_max = tl.max(scores, 1)
        if WINDOW:
            new_max = tile_max
        else:
            new_max = tl.maximum(max_score, tile_max)
        safe_max = tl.where(new_max == float("-inf"), 0.0, new_max)
        if WINDOW:
            p = tl.exp2(scores - safe_max[:, None])
            denom = tl.sum(p, 1)
        else:
            # Scale probabilities before FP8 conversion. The common factor
            # of 256 cancels when the merge divides by the total weight.
            if FP8_QK:
                p = tl.exp2(tl.fma(scores - safe_max[:, None], score_scale[:, None], 8.0))
                alpha = tl.exp2((max_score - safe_max) * score_scale)
            else:
                p = tl.exp2((scores - safe_max[:, None]) + 8.0)
                alpha = tl.exp2(max_score - safe_max)
            denom = denom * alpha + tl.sum(p, 1)
        if FP8_QK:
            if has_next:
                # Wait for the current V copy, leaving both next-tile groups in flight.
                tlx.async_load_wait_group(2)
            else:
                tlx.async_load_wait_group(0)
            v = tlx.local_load(v_buf)
        elif WINDOW:
            tlx.async_load_wait_group(0)
            v = tlx.local_load(v_buf)
        if WINDOW:
            acc = tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16))
        else:
            p_fp8 = p.to(v.dtype)
            if not FP8_QK:
                p_groups = tl.reshape(p_fp8, (Q_ROWS, KEY_TILE // 64, 4, 4, 4))
                p_fp8 = tl.reshape(tl.permute(p_groups, (0, 1, 3, 2, 4)), (Q_ROWS, KEY_TILE))
            acc = acc * alpha[:, None] + tl.dot(p_fp8, v)
        max_score = new_max

    if FP8_QK:
        # The merge consumes maxima in log2 softmax units.
        max_score = tlx.release_layout(max_score * score_scale)

    split_row = (kv_group * SPLITS + split) * 64 + m
    stat = (kv_group * 64 + m) * SPLITS + split
    if WINDOW:
        safe_denom = tl.where(denom > 0, denom, 1.0)
        tl.store(Partial + split_row[:, None] * 64 + d[None, :], acc * _rcp(safe_denom)[:, None])
        tl.store(Stats + stat, max_score + tl.log2(safe_denom))
    else:
        tl.store(Partial + split_row[:, None] * 64 + d[None, :], acc)
        tl.store(Stats + stat[:, None] * 2 + tl.arange(0, 2)[None, :], tl.join(max_score, denom))


@triton.jit
def _verify_merge(
    Partial, Stats, Gate, VScale, Out,
    GATE_STRIDE: tl.constexpr, WINDOW: tl.constexpr, SPLITS: tl.constexpr,
):
    # Merge base-2 softmax statistics, then apply the gated RMSNorm.
    row = tl.program_id(0)
    token, head = row // 16, row % 16
    kv_group = (token // 8) * 2 + head // 8
    m = (token % 8) * 8 + head % 8
    split = tl.arange(0, triton.next_power_of_2(SPLITS))
    d = tl.arange(0, 64)
    split_row = (kv_group * SPLITS + split) * 64 + m
    stat = (kv_group * 64 + m) * SPLITS + split
    if WINDOW:
        log_weight = tl.load(Stats + stat)
    else:
        stats = tl.load(Stats + stat[:, None] * 2 + tl.arange(0, 2)[None, :], split[:, None] < SPLITS, 0.0)
        log_weight, split_denom = tl.split(stats)
        log_weight = tl.where(split < SPLITS, log_weight, float("-inf"))
    max_log_weight = tl.max(log_weight, 0)
    weight = tl.exp2(log_weight - tl.where(max_log_weight == float("-inf"), 0.0, max_log_weight))
    if WINDOW:
        denom = tl.sum(weight, 0)
    else:
        denom = tl.sum(weight * split_denom, 0)
    partial = tl.load(Partial + split_row[:, None] * 64 + d[None, :], split[:, None] < SPLITS, 0.0)
    x = tl.sum(partial * weight[:, None], 0)
    x *= tl.load(VScale) * _rcp(tl.where(denom > 0, denom, 1.0))
    x = x.to(tl.bfloat16).to(tl.float32)
    x *= tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 64) + 1e-5)
    gate = tl.load(Gate + token * GATE_STRIDE + head * 64 + d).to(tl.float32)
    sigmoid = _rcp(1.0 + tl.exp2(-gate * 1.4426950408889634))
    tl.store(Out + row * 64 + d, x * sigmoid)


def _supports_paged_verify(q, k, v, lengths, pages, cu_q, gate, k_scale, v_scale, window):
    if lengths.ndim != 1:
        return False
    batch = lengths.shape[0]
    return (
        batch in (1, 2)
        and window in (0, WINDOW)
        and q.shape == (batch * QL, 16, HEAD_DIM)
        and q.dtype == torch.bfloat16
        and q.is_contiguous()
        and k.ndim == 4 and k.shape[1:] == (16, 2, HEAD_DIM)
        and v.shape == k.shape
        and k.dtype == v.dtype == torch.float8_e4m3fn
        and k.is_contiguous() and v.is_contiguous()
        and lengths.dtype == torch.int64 and lengths.is_contiguous()
        and pages.ndim == 2 and pages.shape[0] == batch
        and pages.dtype == torch.int32 and pages.stride(1) == 1
        and cu_q.shape == (batch + 1,)
        and gate.shape == (batch * QL, 16 * HEAD_DIM)
        and gate.dtype == q.dtype and gate.stride(1) == 1
        and k_scale.shape == v_scale.shape == (1,)
        and k_scale.dtype == v_scale.dtype == torch.float32
        and q.is_cuda and torch.version.hip
        and torch.cuda.get_device_properties(q.device).gcnArchName.split(":")[0] == "gfx950"
    )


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
    if _supports_paged_verify(
        q, k_cache, v_cache, seqused_k, block_table, cu_seqlens_q, gate, k_descale, v_descale, window,
    ):
        batch = seqused_k.numel()
        splits = 32 if window else 200
        key_tile = 64 if window else 128
        q_rows, warps = (16, 1) if window else (64, 2)
        fp8_qk = not window and batch == 2
        if window:
            partial_dtype = torch.float32 if batch == 1 else torch.float16
        else:
            partial_dtype = torch.bfloat16
        offset_u32 = not window and k_cache.numel() <= (1 << 32)
        partial = torch.empty((batch * 2, splits, 64, 64), dtype=partial_dtype, device=q.device)
        stats = torch.empty((batch * 2, 64, splits, 1 if window else 2), dtype=torch.float32, device=q.device)
        _verify_partials[(splits, batch * 2 * (64 // q_rows))](
            q, k_cache, v_cache, seqused_k, block_table, k_descale, partial, stats,
            block_table.stride(0), window, splits, key_tile, warps, q_rows,
            offset_u32, fp8_qk, num_warps=warps,
            num_stages=1, matrix_instr_nonkdim=32 if fp8_qk else 16,
        )
        _verify_merge[(q.shape[0] * q.shape[1],)](
            partial, stats, gate, v_descale, out, gate.stride(0), window, splits, num_warps=1 if window else 4,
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
