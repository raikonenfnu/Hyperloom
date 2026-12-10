"""Split-K paged attention and gated RMSNorm for Muse Spark target verification."""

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
def _verify_tile(
    q, K, V, Pages, left, length, last_key, scale, kv_head, d, n,
    PAGE_STRIDE: tl.constexpr, WINDOW_SIZE: tl.constexpr, POOL_U32: tl.constexpr,
):
    BLOCK_N: tl.constexpr = n.shape[0]
    page_in_tile = tl.arange(0, BLOCK_N // 16)
    page_idx = (left.to(tl.uint32) // 16 + page_in_tile).to(tl.int32)
    # The full cache pool can exceed the signed 32-bit byte address range.
    last_page = (length - 1) // 16
    physical = tl.load(Pages + tl.minimum(page_idx, last_page))
    if POOL_U32:
        physical = physical.to(tl.uint32)
    else:
        physical = physical.to(tl.int64)
    key = left + n
    # Fill the padded tile with a valid row before applying the attention mask.
    safe_row = tl.where(key < length, n % 16, (length - 1) % 16)
    safe_row = tl.reshape(safe_row, (BLOCK_N // 16, 16))
    offsets = physical[:, None, None] * PAGE_STRIDE + (
        safe_row[:, :, None] * 128 + kv_head * 64 + d[None, None, :]
    )
    kv_offset = tl.reshape(offsets, (BLOCK_N, 64))
    k = tl.load(K + kv_offset).to(tl.bfloat16)
    v = tl.load(V + kv_offset)
    scores = tl.dot(q, tl.trans(k))
    if WINDOW_SIZE:
        scores *= scale
    if WINDOW_SIZE:
        distance = (last_key[:, None] - key[None, :]).to(tl.uint32)
        visible = distance < WINDOW_SIZE
    else:
        visible = key[None, :] <= last_key[:, None]
    scores = tl.where(visible, scores, float("-inf"))
    return scores, v


@triton.jit
def _sliding_pair_tile(q, K, V, Pages, start, first_key, length, last_key, scale, kv_head, d, n,
                       PAGE_STRIDE: tl.constexpr, WINDOW_SIZE: tl.constexpr, POOL_U32: tl.constexpr):
    key = start + n
    wraps = key < first_key
    key += tl.where(wraps, 2048, 0)
    page = start // 16 + tl.arange(0, n.shape[0] // 16)
    end_page = (length - 1) // 16
    physical = tl.load(Pages + tl.minimum(page, end_page))
    overflow = tl.load(Pages + first_key // 16 + 128, first_key > start, other=0)
    physical = tl.where(tl.reshape(wraps, (n.shape[0] // 16, 16)), overflow, physical[:, None])
    if POOL_U32:
        physical = physical.to(tl.uint32)
    else:
        physical = physical.to(tl.int64)
    in_page = tl.where(key < length, n % 16, (length - 1) % 16)
    offset = tl.reshape(physical, (n.shape[0],)) * PAGE_STRIDE + in_page * 128 + kv_head * 64
    k = tl.load(K + offset[:, None] + d[None, :]).to(tl.bfloat16)
    v = tl.load(V + offset[:, None] + d[None, :])
    scores = tl.dot(q, tl.trans(k)) * scale
    distance = (last_key[:, None] - key[None, :]).to(tl.uint32)
    return tl.where(distance < WINDOW_SIZE, scores, float("-inf")), v


@triton.jit
def _verify_pv(probs, v, WARPS: tl.constexpr):
    mfma: tl.constexpr = tlx.amd_mfma_layout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[WARPS, 1],
    )
    # An eight-element FP8 V operand enables vectorized transpose reads from LDS.
    lhs: tl.constexpr = tlx.dot_operand_layout(0, mfma, k_width=8)
    rhs: tl.constexpr = tlx.dot_operand_layout(1, mfma, k_width=8)
    p_operand = tlx.require_layout(probs.to(tl.bfloat16), lhs)
    v_operand = tlx.require_layout(v, rhs).to(tl.bfloat16)
    return tl.dot(p_operand, v_operand, tlx.zeros((probs.shape[0], 64), tl.float32, layout=mfma))


@triton.jit
def _full_pages(pages, left, BLOCK_N: tl.constexpr):
    return tl.load(pages + left // 16 + tl.arange(0, BLOCK_N // 16)).to(tl.int64)


@triton.jit
def _full_tile(q, K, V, physical, kv_head, d, BLOCK_N: tl.constexpr, PAGE_STRIDE: tl.constexpr, POOL_U32: tl.constexpr):
    if POOL_U32:
        physical = physical.to(tl.uint32)
    in_page = tl.arange(0, 16) * 128 + kv_head * 64
    offsets = physical[:, None, None] * PAGE_STRIDE + in_page[None, :, None] + d[None, None, :]
    offsets = tl.reshape(offsets, (BLOCK_N, 64))
    k = tl.load(K + offsets).to(tl.bfloat16)
    v = tl.load(V + offsets)
    return tl.dot(q, tl.trans(k)), v


@triton.jit
def _merge_tile(scores, v, m, total, acc, WARPS: tl.constexpr):
    new_m = tl.maximum(m, tl.max(scores, 1))
    safe_m = tl.where(new_m == float("-inf"), 0.0, new_m)
    alpha = tl.exp2(m - safe_m)
    probs = tl.exp2(scores - safe_m[:, None])
    total = total * alpha + tl.sum(probs, 1)
    acc = acc * alpha[:, None] + _verify_pv(probs, v, WARPS)
    return new_m, total, acc


@triton.jit
def _full_partition(
    q, K, V, pages, first_physical, split, start, length, last_key, scale, kv_head, d, n,
    PAGE_STRIDE: tl.constexpr, STEP: tl.constexpr, WARPS: tl.constexpr, POOL_U32: tl.constexpr,
    PREFIX_PASSES: tl.constexpr, TAIL_N: tl.constexpr, CONTIGUOUS: tl.constexpr,
):
    BLOCK_N: tl.constexpr = n.shape[0]
    TILE_STEP: tl.constexpr = BLOCK_N if CONTIGUOUS else STEP
    tl.static_assert(PREFIX_PASSES == 3)
    prefix_end = PREFIX_PASSES * STEP
    interior_end = tl.minimum(prefix_end, (length - 7) // BLOCK_N * BLOCK_N)
    tail_start = prefix_end + split * TAIL_N
    tail_stride = STEP // BLOCK_N * TAIL_N
    use_stable = True
    m = tl.full((64,), float("-inf"), tl.float32)
    total = tl.full((64,), 0.0, tl.float32)
    acc = tl.full((64, 64), 0.0, tl.float32)
    # Three fully visible tiles and at most one masked page share a zero shift.
    if interior_end == prefix_end and length <= prefix_end + tail_stride:
        physical1 = _full_pages(pages, start + TILE_STEP, BLOCK_N)
        scores, v = _full_tile(q, K, V, first_physical, kv_head, d, BLOCK_N, PAGE_STRIDE, POOL_U32)
        physical2 = _full_pages(pages, start + 2 * TILE_STEP, BLOCK_N)
        probs = tl.exp2(scores)
        total = tl.sum(probs, 1)
        acc = _verify_pv(probs, v, WARPS)
        scores, v = _full_tile(q, K, V, physical1, kv_head, d, BLOCK_N, PAGE_STRIDE, POOL_U32)
        probs = tl.exp2(scores)
        total += tl.sum(probs, 1)
        acc += _verify_pv(probs, v, WARPS)
        scores, v = _full_tile(q, K, V, physical2, kv_head, d, BLOCK_N, PAGE_STRIDE, POOL_U32)
        probs = tl.exp2(scores)
        total += tl.sum(probs, 1)
        acc += _verify_pv(probs, v, WARPS)
        m = tl.full((64,), 0.0, tl.float32)
        if tail_start < length:
            tail_n = tl.arange(0, TAIL_N)
            tail_scores, tail_v = _verify_tile(
                q, K, V, pages, tail_start, length, last_key, scale, kv_head, d, tail_n, PAGE_STRIDE, 0, POOL_U32,
            )
            tail_probs = tl.exp2(tail_scores)
            total += tl.sum(tail_probs, 1)
            acc += _verify_pv(tail_probs, tail_v, WARPS)
        # These bounds leave headroom for FP8 values in the FP32 numerator and for the reciprocal.
        # Retry with per-row maxima if any row falls outside the safe range.
        bad_mass = ~((total >= 2.0**-64) & (total <= 2.0**64))
        use_stable = tl.max(bad_mass.to(tl.int32), 0) != 0
    if use_stable:
        stop = start + PREFIX_PASSES * BLOCK_N if CONTIGUOUS else prefix_end
        end = tl.minimum(interior_end, stop)
        if start < end:
            physical = first_physical
            next_pages = _full_pages(pages, tl.minimum(start + TILE_STEP, end - BLOCK_N), BLOCK_N)
            scores, v = _full_tile(q, K, V, physical, kv_head, d, BLOCK_N, PAGE_STRIDE, POOL_U32)
            m = tl.max(scores, 1)
            probs = tl.exp2(scores - m[:, None])
            total = tl.sum(probs, 1)
            acc = _verify_pv(probs, v, WARPS)
            physical = next_pages
            for left in tl.range(start + TILE_STEP, end, TILE_STEP, loop_unroll_factor=2):
                next_pages = _full_pages(pages, tl.minimum(left + TILE_STEP, end - BLOCK_N), BLOCK_N)
                scores, v = _full_tile(q, K, V, physical, kv_head, d, BLOCK_N, PAGE_STRIDE, POOL_U32)
                m, total, acc = _merge_tile(scores, v, m, total, acc, WARPS)
                physical = next_pages
        else:
            m = tl.full((64,), float("-inf"), tl.float32)
            total = tl.full((64,), 0.0, tl.float32)
            acc = tl.full((64, 64), 0.0, tl.float32)
        tail = start + tl.maximum(tl.cdiv(end - start, TILE_STEP), 0) * TILE_STEP
        # The causal fringe can cross a tile boundary in a contiguous partition.
        for left in range(tail, tl.minimum(length, stop), TILE_STEP):
            scores, v = _verify_tile(
                q, K, V, pages, left, length, last_key, scale, kv_head, d, n, PAGE_STRIDE, 0, POOL_U32,
            )
            m, total, acc = _merge_tile(scores, v, m, total, acc, WARPS)
        for left in range(tail_start, length, tail_stride):
            tail_n = tl.arange(0, TAIL_N)
            tail_scores, tail_v = _verify_tile(
                q, K, V, pages, left, length, last_key, scale, kv_head, d, tail_n, PAGE_STRIDE, 0, POOL_U32,
            )
            m, total, acc = _merge_tile(tail_scores, tail_v, m, total, acc, WARPS)
    return m, total, acc


@triton.jit
def _verify_partials(
    Q, K, V, Lengths, Pages, KScale, Partial, Lse,
    PAGE_STRIDE: tl.constexpr, TABLE_STRIDE: tl.constexpr,
    WINDOW_SIZE: tl.constexpr, SPLITS: tl.constexpr, BLOCK_N: tl.constexpr,
    WARPS: tl.constexpr, ROWS: tl.constexpr, GROUPS: tl.constexpr, POOL_U32: tl.constexpr, BLOCK_M: tl.constexpr,
):
    # One partition of a (request, KV head), shared by up to 64 query rows.
    if WINDOW_SIZE:
        # Schedule query tiles for the same KV partition together.
        group = tl.program_id(0)
        split = tl.program_id(1)
    else:
        split = tl.program_id(0)
        group = tl.program_id(1)
        # Keep both KV heads adjacent for each group of sixteen splits.
        tl.static_assert(SPLITS % 16 == 0)
        flat = group * SPLITS + split
        split = flat // (GROUPS * 16) * 16 + flat % 16
        group = flat // 16 % GROUPS
    row_group = group % (64 // BLOCK_M)
    group = group // (64 // BLOCK_M)
    request = group // 2
    kv_head = group % 2
    length = tl.load(Lengths + request).to(tl.int32)
    first_query = length - 8
    first_page = 0
    PAIRED_QUERIES: tl.constexpr = WINDOW_SIZE and BLOCK_M == 16 and SPLITS == 32
    if WINDOW_SIZE:
        first_key = first_query - WINDOW_SIZE + 1
        if PAIRED_QUERIES:
            first_key += row_group * 2
        first_key = tl.maximum(first_key, 0)
        first_page = first_key // 16
    # Two full requests benefit from visiting three adjacent tiles per split.
    CONTIGUOUS: tl.constexpr = WINDOW_SIZE == 0 and GROUPS == 4
    if CONTIGUOUS:
        start = split * 3 * BLOCK_N
    else:
        start = first_page * 16 + split * BLOCK_N

    if start < length:
        row = tl.arange(0, BLOCK_M) + row_group * BLOCK_M
        d = tl.arange(0, 64)
        n = tl.arange(0, BLOCK_N)
        token = request * 8 + row // 8
        head = kv_head * 8 + row % 8
        pages = Pages + request * TABLE_STRIDE
        if WINDOW_SIZE == 0:
            page = start // 16 + tl.arange(0, BLOCK_N // 16)
            first_physical = tl.load(pages + tl.minimum(page, (length - 1) // 16)).to(tl.int64)
        q = tl.load(Q + (token * 16 + head)[:, None] * 64 + d[None, :])
        scale = tl.load(KScale) * (0.125 * 1.4426950408889634)
        if WINDOW_SIZE == 0:
            # Pay the score scaling once per query tile across the full-attention loop.
            q = (q.to(tl.float32) * scale).to(tl.bfloat16)
        last_key = first_query + row // 8

        if WINDOW_SIZE:
            # The sliding union adds seven query positions and at most 15 keys for page alignment.
            if PAIRED_QUERIES:
                tl.static_assert(SPLITS * BLOCK_N == WINDOW_SIZE + 1)
                scores, v = _sliding_pair_tile(
                    q, K, V, pages, start, first_key, length, last_key, scale, kv_head, d, n,
                    PAGE_STRIDE, WINDOW_SIZE, POOL_U32,
                )
            else:
                tl.static_assert(SPLITS * BLOCK_N >= WINDOW_SIZE + 22)
                scores, v = _verify_tile(
                    q, K, V, pages, start, length, last_key, scale, kv_head, d, n, PAGE_STRIDE, WINDOW_SIZE, POOL_U32,
                )
            m = tl.max(scores, 1)
            probs = tl.exp2(scores - tl.where(m == float("-inf"), 0.0, m)[:, None])
            total = tl.sum(probs, 1)
            acc = _verify_pv(probs, v, WARPS)
        else:
            m, total, acc = _full_partition(
                q, K, V, pages, first_physical, split, start, length, last_key, scale, kv_head, d, n,
                PAGE_STRIDE, SPLITS * BLOCK_N, WARPS, POOL_U32, 3, 16, CONTIGUOUS,
            )

        lse = m + tl.log2(total)
        inv_total = 1.0 / tl.where(total > 0, total, 1.0)
        state = (((group * 64 + row) // ROWS) * SPLITS + split) * ROWS + row % ROWS
        tl.store(Partial + state[:, None] * 64 + d[None, :], acc * inv_total[:, None])
        tl.store(Lse + (group * 64 + row) * SPLITS + split, lse)
    elif WINDOW_SIZE == 0 or PAIRED_QUERIES:
        # Publish every slot for the reducers that load a complete split tile.
        row = tl.arange(0, BLOCK_M) + row_group * BLOCK_M
        d = tl.arange(0, 64)
        state = (((group * 64 + row) // ROWS) * SPLITS + split) * ROWS + row % ROWS
        tl.store(Partial + state[:, None] * 64 + d[None, :], 0.0)
        tl.store(Lse + (group * 64 + row) * SPLITS + split, float("-inf"))


@triton.jit
def _verify_reduce(
    Partial, Lse, Lengths, VScale, Gate, Out,
    GATE_STRIDE: tl.constexpr, WINDOW_SIZE: tl.constexpr, BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr, BLOCK_SPLITS: tl.constexpr, ROWS: tl.constexpr,
):
    group = tl.program_id(0) // 64
    row = tl.program_id(0) % 64
    request = group // 2
    token = request * 8 + row // 8
    head = (group % 2) * 8 + row % 8
    active = SPLITS
    if WINDOW_SIZE and SPLITS != 32:
        length = tl.load(Lengths + request).to(tl.int32)
        first_page = tl.maximum(length - 8 - WINDOW_SIZE + 1, 0) // 16
        active = tl.minimum(SPLITS, tl.cdiv(length - first_page * 16, BLOCK_N))
    if WINDOW_SIZE:
        s = tl.arange(0, BLOCK_SPLITS)
        d = tl.arange(0, 64)
        state = (((group * 64 + row) // ROWS) * SPLITS + s) * ROWS + row % ROWS
        lse = tl.load(Lse + (group * 64 + row) * SPLITS + s, s < active, other=float("-inf"))
        max_lse = tl.maximum(tl.max(lse, 0), -3.4028234663852886e38)
        weights = tl.exp2(lse - max_lse)
        partial = tl.load(Partial + state[:, None] * 64 + d[None, :], s[:, None] < active, other=0.0)
        weight_sum = tl.sum(weights, 0)
        x = tl.sum(weights[:, None] * partial.to(tl.float32), 0)
    else:
        PAIRS: tl.constexpr = BLOCK_SPLITS // 2
        s = tl.arange(0, PAIRS) * 2
        d = tl.arange(0, 64)
        row_base = ((group * 64 + row) // ROWS) * SPLITS * ROWS + row % ROWS
        state0 = row_base + s * ROWS
        state1 = state0 + ROWS
        lse0 = tl.load(Lse + state0, s < active, other=float("-inf"))
        lse1 = tl.load(Lse + state1, s + 1 < active, other=float("-inf"))
        max_lse = tl.max(tl.maximum(lse0, lse1), 0)
        max_lse = tl.maximum(max_lse, -3.4028234663852886e38)
        weight0 = tl.exp2(lse0 - max_lse)
        weight1 = tl.exp2(lse1 - max_lse)
        p0 = tl.load(Partial + state0[:, None] * 64 + d[None, :], s[:, None] < active, other=0.0)
        p1 = tl.load(Partial + state1[:, None] * 64 + d[None, :], s[:, None] + 1 < active, other=0.0)
        products = weight0[:, None] * p0.to(tl.float32) + weight1[:, None] * p1.to(tl.float32)
        x = tl.sum(products, 0)
        weight_sum = tl.sum(weight0 + weight1, 0)
    x *= tl.load(VScale) / tl.where(weight_sum > 0, weight_sum, 1.0)
    # Serving rounds the merged attention to BF16 before RMSNorm.
    x = x.to(tl.bfloat16).to(tl.float32)
    x *= tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 64) + 1e-5)
    gate = tl.load(Gate + token * GATE_STRIDE + head * 64 + d).to(tl.float32)
    tl.store(Out + (token * 16 + head) * 64 + d, x * tl.sigmoid(gate))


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
    batch = seqused_k.numel()
    if (
        batch in (1, 2)
        and q.shape == (batch * QL, 16, HEAD_DIM)
        and q.dtype == torch.bfloat16
        and q.is_contiguous()
        and k_cache.shape == v_cache.shape
        and k_cache.shape[1:] == (16, 2, HEAD_DIM)
        and k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
        and k_cache.is_contiguous() and v_cache.is_contiguous()
        and seqused_k.ndim == 1 and seqused_k.is_contiguous()
        and block_table.ndim == 2
        and block_table.shape[0] == batch
        and block_table.stride(1) == 1
        and gate.shape == out.shape
        and gate.dtype == torch.bfloat16
        and gate.stride(1) == 1
        and k_descale.numel() == v_descale.numel() == 1
        and window in (0, WINDOW)
    ):
        if window:
            block_n, splits, stages, rows = 64, 32, 1, 16
        else:
            splits = 128
            block_n, stages, rows = 128, 3 if batch == 2 else 2, 1
        block_m = 16 if window else 64
        warps = block_m // 16
        # Scratch tiles keep adjacent output rows together for the sliding merge.
        state_shape = (batch * 128 // rows, splits, rows)
        partial = torch.empty((*state_shape, HEAD_DIM), dtype=torch.bfloat16, device=q.device)
        lse = torch.empty(state_shape, dtype=torch.float32, device=q.device)
        query_tiles = batch * 2 * (64 // block_m)
        grid = (query_tiles, splits) if window else (splits, query_tiles)
        _verify_partials[grid](
            q, k_cache, v_cache, seqused_k, block_table, k_descale, partial, lse,
            k_cache.stride(0), block_table.stride(0), window, splits, block_n, warps, rows,
            batch * 2, k_cache.numel() <= 2**32, block_m,
            num_warps=warps, num_stages=stages, matrix_instr_nonkdim=16,
            waves_per_eu=0 if window else 3,
            enable_sched_group_barrier_scheduler=not window,
        )
        _verify_reduce[(batch * 128,)](
            partial, lse, seqused_k, v_descale, gate, out,
            gate.stride(0), window, block_n, splits, triton.next_power_of_2(splits), rows,
            num_warps=1,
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
