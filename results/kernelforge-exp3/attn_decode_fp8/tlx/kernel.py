"""Muse Spark target-verify attention on the FP8 paged KV cache."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import tlx
from sglang.kernels.ops.attention.muse_verify_flydsl import gqa_verify_flydsl
from sglang.kernels.ops.attention.swa_verify_splitkv import swa_verify_splitkv
from sglang.kernels.ops.attention.verify_reduce_norm_gate import verify_reduce_norm_gate

QL = 8  # verify tokens per request
HEAD_DIM = 64
SOFTMAX_SCALE = HEAD_DIM**-0.5
NORM_EPS = 1e-5  # rms_norm_eps of the weightless output norm
WINDOW = 2047  # sliding layers: window_size (2046, 0), 2047 keys per query including itself


@triton.jit
def _cache_offsets(Table, tile_start, key_len, BN: tl.constexpr, WINDOW_SIZE: tl.constexpr, pages=None):
    n = tile_start + tl.arange(0, BN)
    # Token indices are nonnegative. Tail lanes borrow the last live token's
    # address and are masked in QK.
    loaded_n = tl.minimum(n, key_len - 1)
    if WINDOW_SIZE:
        page = tl.load(Table + (loaded_n >> 4)).to(tl.int64)
    else:
        # Full-attention tiles are page aligned. Broadcast one ID per page.
        if pages is None:
            page_ids = (tile_start >> 4) + tl.arange(0, BN // 16)
            page_ids = tl.minimum(page_ids, (key_len - 1) >> 4)
            pages = tl.load(Table + page_ids)
        page = tl.broadcast_to(pages[:, None], (BN // 16, 16)).reshape((BN,)).to(tl.int64)
    return page * 2048 + (loaded_n & 15) * 128


@triton.jit
def _verify_tile(
    K, V, offsets, query, scale, tile_start, first_query, last_query, query_pos,
    anchor, denominator, acc,
    BN: tl.constexpr, WINDOW_SIZE: tl.constexpr, WARPS: tl.constexpr,
    ZERO_ANCHOR: tl.constexpr = False,
    ASYNC_V: tl.constexpr = False,
):
    n = tile_start + tl.arange(0, BN)
    d = tl.arange(0, 64)
    keys = tl.load(K + offsets[None, :] + d[:, None]).to(tl.bfloat16)
    if ASYNC_V:
        # Overlap the value copy with QK and the probability reduction.
        v_smem: tl.constexpr = tlx.swizzled_shared_layout_encoding(
            8, 4, 4, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0],
        )
        v_buf = tlx.local_alloc((BN, 64), tl.float8e4nv, 1, layout=v_smem)
        v_tile = tlx.local_view(v_buf, 0)
        v_copy = tlx.async_load(V + offsets[:, None] + d[None, :], v_tile)
        tlx.async_load_commit_group([v_copy])
    else:
        values = tl.load(V + offsets[:, None] + d[None, :]).to(tl.bfloat16)

    # Keep the gathered K in the QK operand layout. The value tile is
    # coalesced in D before the compiler transposes it for PV.
    if WINDOW_SIZE:
        mfma: tl.constexpr = tlx.amd_mfma_layout(4, [16, 16, 32], True, [1, WARPS])
    else:
        mfma: tl.constexpr = tlx.amd_mfma_layout(4, [32, 32, 16], True, [1, WARPS])
    k_layout: tl.constexpr = tlx.dot_operand_layout(1, mfma, k_width=8)
    keys = tlx.require_layout(keys, k_layout)
    scores = tl.dot(query, keys) * scale
    interior = tile_start + BN - 1 <= first_query
    if WINDOW_SIZE:
        interior &= tile_start > last_query - WINDOW_SIZE
    if not interior:
        visible = n[None, :] <= query_pos[:, None]
        if WINDOW_SIZE:
            visible &= n[None, :] > query_pos[:, None] - WINDOW_SIZE
        scores = tl.where(visible, scores, float("-inf"))

    if ZERO_ANCHOR:
        new_anchor = tl.full((query.shape[0],), 0.0, tl.float32)
        p = tl.exp2(scores)
    else:
        new_anchor = tl.maximum(anchor, tl.max(scores, 1))
        safe_anchor = tl.where(new_anchor == float("-inf"), 0.0, new_anchor)
        p = tl.exp2(scores - safe_anchor[:, None])
        alpha = tl.exp2(anchor - safe_anchor)
        denominator *= alpha
        acc *= alpha[:, None]

    denominator += tl.sum(p, 1)
    if ASYNC_V:
        tlx.async_load_wait_group(0)
        pv_mfma: tl.constexpr = tlx.amd_mfma_layout(4, [32, 32, 16], True, [2, 2])
        v_layout: tl.constexpr = tlx.dot_operand_layout(1, pv_mfma, k_width=8)
        values = tlx.local_load(v_tile, layout=v_layout).to(tl.bfloat16)
    acc = tl.dot(p.to(tl.bfloat16), values, acc=acc)
    return new_anchor, denominator, acc


@triton.jit
def _verify_partials(
    Q, K, V, Length, Table, KScale, Partial, Stats,
    TS: tl.constexpr, SPLITS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    WINDOW_SIZE: tl.constexpr, WARPS: tl.constexpr, FAST_TILES: tl.constexpr,
):
    split = tl.program_id(0)
    qgroup = tl.program_id(1) % (64 // BM)
    head = tl.program_id(1) // (64 // BM)
    seq = tl.program_id(2)
    key_len = tl.load(Length + seq).to(tl.int32)
    first_query = key_len - 8 + qgroup * (BM // 8)
    last_query = first_query + BM // 8 - 1
    if WINDOW_SIZE:
        # Two consecutive queries share a union of at most 2048 keys.
        # Start exactly at the left edge to cover it with 32 splits.
        begin = tl.maximum(0, first_query - WINDOW_SIZE + 1) + split * BN
        end = last_query + 1
    else:
        tiles = tl.cdiv(key_len, BN)

    m = tl.arange(0, BM)
    d = tl.arange(0, 64)
    qrel = qgroup * (BM // 8) + m // 8
    row = (seq * 8 + qrel) * 16 + head * 8 + m % 8
    query = tl.load(Q + row[:, None] * 64 + d[None, :])
    scale = tl.load(KScale) * (0.125 * 1.4426950408889634)
    anchor = tl.full((BM,), float("-inf"), tl.float32)
    denominator = tl.full((BM,), 0.0, tl.float32)
    acc = tl.full((BM, 64), 0.0, tl.float32)
    table = Table + seq * TS
    if WINDOW_SIZE:
        if begin < end:
            offsets = _cache_offsets(table, begin, key_len, BN, WINDOW_SIZE)
            anchor, denominator, acc = _verify_tile(
                K + head * 64, V + head * 64, offsets, query, scale,
                begin, first_query, last_query, first_query + m // 8,
                anchor, denominator, acc, BN, WINDOW_SIZE, WARPS,
            )
    else:
        needs_stable_pass = tiles > FAST_TILES * SPLITS
        if not needs_stable_pass and split < tiles:
            if FAST_TILES == 2:
                # Issue both page-table lookups before processing either tile.
                pair = split + tl.arange(0, 2) * SPLITS
                page_ids = pair[None, :] * (BN // 16) + tl.arange(0, BN // 16)[:, None]
                page0, page1 = tl.split(tl.load(table + tl.minimum(page_ids, (key_len - 1) >> 4)))
            for slot in tl.static_range(FAST_TILES):
                tile = split + slot * SPLITS
                if tile < tiles:
                    tile_start = tile * BN
                    if FAST_TILES == 2:
                        pages = page0 if slot == 0 else page1
                        offsets = _cache_offsets(table, tile_start, key_len, BN, WINDOW_SIZE, pages)
                    else:
                        offsets = _cache_offsets(table, tile_start, key_len, BN, WINDOW_SIZE)
                    anchor, denominator, acc = _verify_tile(
                        K + head * 64, V + head * 64, offsets, query, scale,
                        tile_start, first_query, last_query, first_query + m // 8,
                        anchor, denominator, acc, BN, WINDOW_SIZE, WARPS,
                        ZERO_ANCHOR=True, ASYNC_V=FAST_TILES == 2,
                    )
            # The split mass bounds every nonnegative exponentiated score.
            # Check once after the split, and recompute with stable anchors
            # when the mass is outside the safe range.
            in_range = (denominator >= 2.0**-64) & (denominator <= 2.0**64)
            needs_stable_pass = tl.sum((~in_range).to(tl.int32), 0) != 0
        if needs_stable_pass:
            anchor = tl.full((BM,), float("-inf"), tl.float32)
            denominator = tl.full((BM,), 0.0, tl.float32)
            acc = tl.full((BM, 64), 0.0, tl.float32)
            for tile in range(split, tiles, SPLITS):
                tile_start = tile * BN
                offsets = _cache_offsets(table, tile_start, key_len, BN, WINDOW_SIZE)
                anchor, denominator, acc = _verify_tile(
                    K + head * 64, V + head * 64, offsets, query, scale,
                    tile_start, first_query, last_query, first_query + m // 8,
                    anchor, denominator, acc, BN, WINDOW_SIZE, WARPS,
                )

    index = row * SPLITS + split
    # Store the unnormalized numerator and its FP32 anchor and mass.
    anchor_bits = anchor.to(tl.uint32, bitcast=True).to(tl.uint64)
    mass_bits = denominator.to(tl.uint32, bitcast=True).to(tl.uint64)
    tl.store(Stats + index, anchor_bits | (mass_bits << 32))
    tl.store(Partial + index[:, None] * 64 + d[None, :], acc)


@triton.jit
def _merge_verify(
    Partial, Stats, Gate, VScale, Out,
    SPLITS: tl.constexpr, BS: tl.constexpr, GS: tl.constexpr, TRY_ANCHOR: tl.constexpr,
):
    row = tl.program_id(0)
    s = tl.arange(0, BS)
    d = tl.arange(0, 64)
    index = row * SPLITS + s
    # A masked record has a -inf anchor and zero mass.
    packed = tl.load(Stats + index, s < SPLITS, other=0xff800000)
    anchor = packed.to(tl.uint32).to(tl.float32, bitcast=True)
    denominator = (packed >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    partial_ptr = Partial + index[:, None] * 64 + d[None, :]
    live = s[:, None] < SPLITS
    # Load one reduction tile per branch for the wider merge to limit VGPRs.
    if BS != 256:
        partials = tl.load(partial_ptr, live, other=0)
    if TRY_ANCHOR and tl.max(tl.where(denominator > 0, tl.abs(anchor), 0.0), 0) == 0:
        if BS == 256:
            partials = tl.load(partial_ptr, live, other=0)
        total = tl.sum(denominator, 0)
        value = tl.sum(partials.to(tl.float32), 0)
    else:
        global_anchor = tl.max(anchor, 0)
        weights = tl.exp2(anchor - tl.where(global_anchor == float("-inf"), 0.0, global_anchor))
        if BS == 256:
            partials = tl.load(partial_ptr, live, other=0)
        total = tl.sum(weights * denominator, 0)
        value = tl.sum(partials * weights[:, None], 0)
    value = value * (tl.load(VScale) / tl.where(total > 0, total, 1.0))
    # Match the BF16 attention output rounding before the RMSNorm.
    x = value.to(tl.bfloat16).to(tl.float32)
    rms = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 64) + 1e-5)
    gate = tl.load(Gate + row // 16 * GS + row % 16 * 64 + d).to(tl.float32)
    tl.store(Out + row * 64 + d, x * rms * tl.sigmoid(gate))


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
        window in (0, WINDOW)
        and requests in (1, 2)
        and q.is_cuda
        and q.shape == (requests * QL, 16, 64)
        and gate.shape == out.shape
        and q.dtype == gate.dtype == torch.bfloat16
        and q.is_contiguous()
        and k_cache.shape == v_cache.shape
        and k_cache.shape[1:] == (16, 2, 64)
        and k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
        and k_cache.is_contiguous() and v_cache.is_contiguous()
        and seqused_k.ndim == 1
        and seqused_k.dtype == torch.int64 and seqused_k.is_contiguous()
        and cu_seqlens_q.shape == (requests + 1,)
        and cu_seqlens_q.is_contiguous()
        and block_table.ndim == 2
        and block_table.shape[0] == requests
        and block_table.dtype == torch.int32
        and block_table.stride(1) == gate.stride(1) == 1
        and k_descale is not None and v_descale is not None
        and triton.runtime.driver.active.get_current_target().arch == "gfx950"
    ):
        # The verify query starts at request * QL in this packed layout.
        if window:
            bm, bn, splits, warps = 16, 64, 32, 1
        else:
            bm, bn, splits, warps = 64, 256, 200 if requests == 1 else 112, 4
        rows = q.shape[0] * 16
        partial_dtype = torch.float32 if window else torch.bfloat16
        partial = torch.empty((rows, splits, 64), dtype=partial_dtype, device=q.device)
        stats = torch.empty((rows, splits), dtype=torch.uint64, device=q.device)
        _verify_partials[(splits, 128 // bm, requests)](
            q, k_cache, v_cache, seqused_k, block_table, k_descale,
            partial, stats, block_table.stride(0), splits, bm, bn, window, warps, requests,
            num_warps=warps, num_stages=1, matrix_instr_nonkdim=16 if window else 32,
        )
        _merge_verify[(rows,)](
            partial, stats, gate, v_descale, out, splits, triton.next_power_of_2(splits),
            gate.stride(0), not window, num_warps=1,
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
