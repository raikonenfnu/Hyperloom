"""Muse Spark FP8-KV paged extend attention on gfx950."""

from __future__ import annotations

from functools import lru_cache

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from sglang.kernels.ops.attention.muse_extend_flydsl import muse_extend_attention_fly
from sglang.kernels.ops.attention.muse_extend_gluon import muse_extend_attention


@lru_cache(maxsize=None)
def _lds_layout(rows, cols):
    # Each 16-byte MFMA fragment is contiguous across the 32 matrix rows.
    bases = (
        [[0, x] for x in (1, 2, 4, 8)]
        + [[x, 0] for x in (1, 2, 4, 8, 16)]
        + [[0, 1 << i] for i in range(4, cols.bit_length() - 1)]
        + [[1 << i, 0] for i in range(5, rows.bit_length() - 1)]
    )
    return tlx.shared_linear_layout_encoding(bases)


@lru_cache(maxsize=None)
def _v_pack_source_layout(tile):
    # Map offsets in the DMA tile to byte offsets in the final PV packet.
    # Contiguous source bytes are V features, and contiguous packet bytes
    # are the permuted keys used by the FP8 MFMA.
    def key_offset(row):
        key = (row & ~63) | ((row & 4) << 3) | ((row & 56) >> 1) | (row & 3)
        return key // 16 * 512 + key % 16

    return tlx.shared_linear_layout_encoding(
        [[feature * 16] for feature in (1, 2, 4, 8)]
        + [[key_offset(row)] for row in (1, 2, 4, 8, 16)]
        + [[16 * 16], [tile * 32]]
        + [[key_offset(1 << bit)] for bit in range(5, tile.bit_length() - 1)]
    )


@triton.jit
def _fragment_offset(row, col, COLS: tl.constexpr):
    return row // 32 * (32 * COLS) + col // 16 * 512 + row % 32 * 16 + col % 16


@triton.jit
def _pack_kv(
    K, V, Packed, BT, Lens, CuQ,
    CAP: tl.constexpr, BT_STRIDE: tl.constexpr, TILE: tl.constexpr, WINDOW: tl.constexpr,
    V_SRC_LAYOUT: tl.constexpr,
):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    seq = tl.program_id(2)
    q_len = tl.load(CuQ + seq + 1) - tl.load(CuQ + seq)
    length = tl.load(Lens + seq).to(tl.int32)
    start = 0
    if WINDOW > 0:
        # The pool may have released pages before the first query's window.
        start = tl.maximum(length - q_len - WINDOW + 1, 0)
    if q_len > 0 and tile * TILE < length and (tile + 1) * TILE > start:
        row = tl.arange(0, TILE)
        dim = tl.arange(0, 64)
        pos = tile * TILE + row
        live = (pos >= start) & (pos < length)
        page = tl.load(BT + seq * BT_STRIDE + pos // 16, live, 0)
        offset = (page * 2048 + row % 16 * 128 + head * 64)[:, None] + dim[None, :]
        k = tl.load(K + offset, live[:, None], 0.0)
        # Keep each tile's K and V fragments contiguous for one LDS copy.
        base = ((seq * 2 + head) * CAP + tile * TILE) * 128
        tl.store(Packed + base + _fragment_offset(row[:, None], dim[None, :], 64), k)
        # Stage V with consecutive dimensions, then transpose and relabel
        # keys in the LDS read so the packet writes are vectorized.
        i = tl.arange(0, TILE * 64)
        v_row = i // 2048 * 32 + i // 16 % 32
        v_dim = i // 512 % 4 * 16 + i % 16
        v_pos = tile * TILE + v_row
        v_live = tl.max_constancy((v_pos >= start) & (v_pos < length), 16)
        v_page = tl.load(BT + seq * BT_STRIDE + v_pos // 16, v_live, 0)
        v_offset = v_page * 2048 + v_row % 16 * 128 + head * 64 + v_dim
        v_offset = tl.max_contiguous(tl.multiple_of(v_offset, 16), 16)
        stage = tlx.local_alloc((TILE * 64,), tl.float8e4nv, 1)[0]
        token = tlx.async_load(V + v_offset, stage, v_live, 0.0)
        tlx.async_load_commit_group([token])
        tlx.async_load_wait_group(0)
        view = tlx.local_reinterpret(stage, tl.float8e4nv, (TILE * 64,), V_SRC_LAYOUT)
        v = tlx.local_load(view)
        tl.store(Packed + base + TILE * 64 + i, v)


@triton.jit
def _copy_kv(Packed, tile, buffers, slot, TILE: tl.constexpr):
    offs = tile * TILE * 128 + tl.arange(0, TILE * 128)
    token = tlx.async_load(Packed + offs, buffers[slot])
    tlx.async_load_commit_group([token])


@triton.jit
def _first(a, b):
    return a


@triton.jit
def _extend_tile(
    Packed, tile, buffers, last, qt, qpos, m, l, acc, c,
    TILE: tl.constexpr, BM: tl.constexpr, WINDOW: tl.constexpr,
    MASK: tl.constexpr, NW: tl.constexpr, KL: tl.constexpr, VL: tl.constexpr,
):
    mma: tl.constexpr = tlx.amd_mfma_layout(4, [32, 32, 64], False, [1, NW])
    a: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=32)
    b: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=32)
    r: tl.constexpr = tlx.slice_layout(mma, 1)
    slot = tile % 2
    # Finish the current DMA group and release the previous tile's slot.
    tlx.async_load_wait_group(0)
    tl.debug_barrier()
    _copy_kv(Packed, tl.minimum(tile + 1, last), buffers, 1 - slot, TILE)
    packet = buffers[slot]
    k_slot = tlx.local_slice(packet, [0], [TILE * 64])
    k_tile = tlx.local_reinterpret(k_slot, tl.float8e4nv, (TILE, 64), KL)
    ka = tlx.local_load(k_tile, layout=a)
    scores = tlx.require_layout(
        tl.dot_scaled(
            ka, None, "e4m3", qt, None, "e4m3",
            tlx.zeros((TILE, BM), tl.float32, layout=mma),
        ),
        mma,
    )
    if MASK:
        kpos = (tlx.require_layout(tl.arange(0, TILE), r) + tile * TILE)[:, None]
        if MASK == 1:
            valid = kpos <= qpos[None, :]
        elif MASK == 2:
            valid = kpos > qpos[None, :] - WINDOW
        else:
            valid = (kpos <= qpos[None, :]) & (kpos > qpos[None, :] - WINDOW)
        scores = tl.where(valid, scores, float("-inf"))
    m_new = tl.maximum(m, tl.max(scores, 0) * c)
    # log2(448) maps the running maximum to the top of the E4M3 range.
    p = tl.exp2(scores * c - (m_new - 8.807354922057604)[None, :])
    alpha = tl.exp2(m - m_new)
    # Match the key permutation applied to V in _pack_kv. The FP8 P registers
    # then have the PV operand layout without a workgroup transpose.
    p8 = p.to(tl.float8e4nv)
    p8 = tl.reshape(p8, (TILE // 64, 2, 4, 2, 4, BM))
    p8 = tl.permute(p8, (0, 3, 1, 2, 4, 5))
    pb = tlx.require_layout(tl.reshape(p8, (TILE, BM)), b)
    # Use the same FP8 weights in the denominator and PV.
    ones = tlx.require_layout(tl.full((32, TILE), 1.0, tl.float8e4nv), a)
    sums = tl.dot_scaled(
        ones, None, "e4m3", pb, None, "e4m3",
        tlx.zeros((32, BM), tl.float32, layout=mma),
    )
    # Multiplication by ones gives the same sum in every output row.
    row_sum = tl.reduce(tlx.extract_slice(sums, (8, BM), (0, 0)), 0, _first)
    l = l * alpha + tlx.require_layout(row_sum, tlx.slice_layout(mma, 0))
    v_slot = tlx.local_slice(packet, [TILE * 64], [TILE * 64])
    v_tile = tlx.local_reinterpret(v_slot, tl.float8e4nv, (64, TILE), VL)
    vt = tlx.local_load(v_tile, layout=a)
    acc = tlx.require_layout(
        tl.dot_scaled(vt, None, "e4m3", pb, None, "e4m3", acc * alpha[None, :]), mma
    )
    return m_new, l, acc


@triton.jit
def _extend_packed(
    Q, Packed, Out, Lens, CuQ, QD, KD, VD,
    SCALE: tl.constexpr, CAP: tl.constexpr, BQ: tl.constexpr, TILE: tl.constexpr,
    WINDOW: tl.constexpr, NW: tl.constexpr, BATCH: tl.constexpr, BLOCKS: tl.constexpr,
    KL: tl.constexpr, VL: tl.constexpr,
):
    if WINDOW == 0:
        # The eight gfx950 chiplets receive program IDs round-robin.
        # Each chiplet handles one KV head and visits eight consecutive Q blocks.
        pid = tl.program_id(0)
        head = pid // 4 % 2
        qb = pid // 64 * 32 + pid % 4 * 8 + pid // 8 % 8
        if qb >= BLOCKS:
            return
    else:
        head = tl.program_id(1)
        qb = BLOCKS - 1 - tl.program_id(0)
    lo = 0
    hi = BATCH
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if tl.load(CuQ + mid) // BQ + mid <= qb:
            lo = mid
        else:
            hi = mid
    seq = lo
    q_start = tl.load(CuQ + seq)
    q_len = tl.load(CuQ + seq + 1) - q_start
    q_base = (qb - (q_start // BQ + seq)) * BQ
    if q_base >= q_len:
        return
    if WINDOW == 0:
        # Later causal blocks attend more keys, so launch them first within a sequence.
        q_base = ((q_len - 1) // BQ) * BQ - q_base
    length = tl.load(Lens + seq).to(tl.int32)
    first_q = length - q_len + q_base
    last_q = first_q + tl.minimum(BQ, q_len - q_base) - 1
    first_key = 0
    first_interior = 0
    if WINDOW > 0:
        first_key = tl.maximum(0, first_q - WINDOW + 1) // TILE
        first_interior = tl.cdiv(tl.maximum(0, last_q - WINDOW + 1), TILE)
    last_key = last_q // TILE + 1
    last_interior = (first_q + 1) // TILE
    first_interior = tl.minimum(first_interior, last_interior)
    kv_base = (seq * 2 + head) * CAP * 128
    c = SCALE * 1.4426950408889634 * tl.load(QD) * tl.load(KD)

    BM: tl.constexpr = BQ * 8
    mma: tl.constexpr = tlx.amd_mfma_layout(4, [32, 32, 64], False, [1, NW])
    b: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=32)
    col: tl.constexpr = tlx.slice_layout(mma, 0)
    qrow = tl.arange(0, BM)
    dim = tl.arange(0, 64)
    q_token = q_base + qrow // 8
    qoffset = (q_start + q_token) * 1024 + (head * 8 + qrow % 8) * 64
    qt = tlx.require_layout(
        tl.load(Q + dim[:, None] + qoffset[None, :], (q_token < q_len)[None, :], 0.0), b
    )
    qpos = tlx.require_layout(first_q + qrow // 8, col)
    m = tlx.require_layout(tl.full((BM,), -1.0e30, tl.float32), col)
    l = tlx.require_layout(tl.full((BM,), 0.0, tl.float32), col)
    acc = tlx.zeros((64, BM), tl.float32, layout=mma)
    buffers = tlx.local_alloc((TILE * 128,), tl.float8e4nv, 2)
    packed = Packed + kv_base
    # The edge tiles can overlap when the window is narrow relative to the
    # query and key tiles. Wide windows need only one bound at each edge.
    LEFT_MASK: tl.constexpr = 2 if WINDOW >= TILE + BQ else 3
    RIGHT_MASK: tl.constexpr = 1 if WINDOW == 0 or WINDOW >= TILE + BQ else 3
    _copy_kv(packed, first_key, buffers, first_key % 2, TILE)
    for tile in range(first_key, first_interior):
        m, l, acc = _extend_tile(
            packed, tile, buffers, last_key - 1, qt, qpos, m, l, acc, c,
            TILE, BM, WINDOW, LEFT_MASK, NW, KL, VL,
        )
    for tile in range(first_interior, last_interior):
        m, l, acc = _extend_tile(
            packed, tile, buffers, last_key - 1, qt, qpos, m, l, acc, c,
            TILE, BM, WINDOW, 0, NW, KL, VL,
        )
    for tile in range(last_interior, last_key):
        m, l, acc = _extend_tile(
            packed, tile, buffers, last_key - 1, qt, qpos, m, l, acc, c,
            TILE, BM, WINDOW, RIGHT_MASK, NW, KL, VL,
        )
    tlx.async_load_wait_group(0)
    y = tlx.release_layout(acc * (tl.load(VD) / l)[None, :])
    tl.store(Out + dim[:, None] + qoffset[None, :], y, (q_token < q_len)[None, :])


def muse_extend(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    q_descale: torch.Tensor,
    k_descale: torch.Tensor,
    v_descale: torch.Tensor,
    scale: float,
    window: int = 0,
) -> torch.Tensor:
    """Causal extend attention. Writes ``out [tokens, 16, 64]`` (BF16) and returns it.

    ``q [tokens, 16, 64]`` FP8 e4m3 with per-tensor ``q_descale [1]`` FP32. ``k_cache`` / ``v_cache``
    ``[pages, 16, 2, 64]`` FP8 e4m3 with per-tensor ``k_descale`` / ``v_descale [1]`` FP32. ``block_table
    [seqs, max_pages]`` int32 page ids, ``seq_lens [seqs]`` KV lengths with the new tokens, ``cu_seqlens_q
    [seqs + 1]`` int32 query offsets. ``window > 0``: a query sees only the last ``window`` keys.
    """
    tile, bq, warps = 128, 16, 4
    batch = seq_lens.numel()
    max_pages = block_table.shape[1] if block_table.ndim == 2 else 0
    cap = triton.cdiv(max_pages * 16, tile) * tile
    if (
        torch.version.hip
        and q.is_cuda
        and q.shape[1:] == (16, 64)
        and k_cache.ndim == 4
        and k_cache.shape[1:] == (16, 2, 64)
        and v_cache.shape == k_cache.shape
        and out.shape == q.shape
        and q.dtype == k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
        and out.dtype == torch.bfloat16
        and q.is_contiguous()
        and out.is_contiguous()
        and k_cache.is_contiguous()
        and v_cache.is_contiguous()
        and 0 < batch <= 65535
        and 0 < cap * batch * 2 * 128 < 2**31
        and q.numel() + bq * 1024 < 2**31
        and k_cache.numel() < 2**31
        and max_pages > 0
        and block_table.shape[0] == batch
        and block_table.dtype == torch.int32
        and block_table.stride(1) == 1
        and block_table.stride(0) * batch < 2**31
        and cu_seqlens_q.shape == (batch + 1,)
        and cu_seqlens_q.dtype == torch.int32
        and seq_lens.ndim == 1
        and seq_lens.dtype in (torch.int32, torch.int64)
        and cu_seqlens_q.is_contiguous()
        and seq_lens.is_contiguous()
        and all(s.dtype == torch.float32 and s.numel() == 1 for s in (q_descale, k_descale, v_descale))
        and all(
            t.device == q.device
            for t in (k_cache, v_cache, out, block_table, cu_seqlens_q, seq_lens, q_descale, k_descale, v_descale)
        )
        and q.numel() > 0
        and window >= 0
        and torch.cuda.get_device_properties(q.device).gcnArchName.split(":")[0] == "gfx950"
    ):
        packed = torch.empty((batch, 2, cap // tile, tile * 128), dtype=q.dtype, device=q.device)
        _pack_kv[(cap // tile, 2, batch)](
            k_cache, v_cache, packed, block_table, seq_lens, cu_seqlens_q,
            cap, block_table.stride(0), tile, window, _v_pack_source_layout(tile),
            num_warps=4,
        )
        blocks = triton.cdiv(q.shape[0], bq) + batch - 1
        # Each launch group covers 32 query blocks for each KV head.
        grid = (triton.cdiv(blocks, 32) * 64,) if window == 0 else (blocks, 2)
        _extend_packed[grid](
            q, packed, out, seq_lens, cu_seqlens_q, q_descale, k_descale, v_descale,
            scale, cap, bq, tile, window, warps, batch, blocks, _lds_layout(tile, 64), _lds_layout(64, tile),
            num_warps=warps, num_stages=1, matrix_instr_nonkdim=32,
        )
        return out
    extend = muse_extend_attention_fly if window == 0 else muse_extend_attention
    extend(
        q,
        k_cache,
        v_cache,
        out,
        cu_seqlens_q,
        seq_lens,
        block_table,
        q_descale,
        k_descale,
        v_descale,
        scale,
        window=window,
    )
    return out
