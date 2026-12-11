"""Muse Spark FP8 paged extend attention on gfx950."""

from __future__ import annotations

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd.cdna4 import async_copy, mfma_scaled
from triton.experimental.gluon.language.amd.hint import sched_barrier

from sglang.kernels.ops.attention.muse_extend_flydsl import muse_extend_attention_fly
from sglang.kernels.ops.attention.muse_extend_gluon import muse_extend_attention


_MAX_PACKED_KV_BYTES = 256 * 1024**2


@gluon.jit
def _lane_offset(row, col):
    # A 32x64 operand is two planes of 64 lanes, each holding 16 bytes.
    plane = (row // 32) * 2 + (col // 16) % 2
    lane = row % 32 + (col // 32) * 32
    return (plane * 64 + lane) * 16 + col % 16


@gluon.jit
def _pack_kv(
    K, V, PK, PV, BT, LENS, CU,
    PAGES: gl.constexpr, HEADS: gl.constexpr, SPAN: gl.constexpr,
    GROUP: gl.constexpr, TILE: gl.constexpr, WINDOW: gl.constexpr,
):
    READ: gl.constexpr = gl.BlockedLayout([1, 16], [16, 4], [gl.num_warps(), 1], [1, 0])
    TRANSPOSED: gl.constexpr = gl.BlockedLayout([16, 1], [2, 32], [1, gl.num_warps()], [0, 1])
    h = gl.program_id(1)
    seq = gl.program_id(2)
    length = gl.load(LENS + seq).to(gl.int32)
    q_len = gl.load(CU + seq + 1) - gl.load(CU + seq)
    if WINDOW > 0:
        first = gl.maximum(length - q_len - WINDOW + 1, 0)
    else:
        first = 0
    start = gl.program_id(0) * GROUP
    if (q_len > 0) & (start < gl.cdiv(length, TILE) * TILE) & (start + GROUP > (first // TILE) * TILE):
        keys = gl.arange(0, GROUP, layout=gl.SliceLayout(1, READ))
        row = start + keys
        d = gl.arange(0, 64, layout=gl.SliceLayout(0, READ))
        valid = (row >= first) & (row < length)
        page = gl.load(BT + seq * PAGES + row // 16, valid, 0)
        src = ((page[:, None] * 16 + row[:, None] % 16) * HEADS + h) * 64 + d[None, :]
        k = gl.load(K + src, valid[:, None], 0.0)
        v = gl.load(V + src, valid[:, None], 0.0)
        base = ((seq * HEADS + h) * SPAN + start) * 64
        ko = _lane_offset(keys[:, None], d[None, :])
        ko = gl.max_contiguous(gl.multiple_of(ko, (1, 16)), (1, 16))
        gl.store(PK + base + ko, k)

        # Arrange each V panel in PV's key order before transposing to the MFMA operand.
        v = v.reshape((GROUP // 64, 2, 4, 2, 4, 64)).permute((0, 3, 1, 2, 4, 5)).reshape((GROUP, 64))
        v = gl.convert_layout(v, TRANSPOSED)
        vkey = gl.arange(0, GROUP, layout=gl.SliceLayout(1, TRANSPOSED))[:, None]
        vd = gl.arange(0, 64, layout=gl.SliceLayout(0, TRANSPOSED))[None, :]
        vo = (vkey // 64) * 4096 + _lane_offset(vd, vkey & 63)
        vo = gl.max_contiguous(gl.multiple_of(vo, (16, 1)), (16, 1))
        gl.store(PV + base + vo, v)


@gluon.jit
def _query_block(CU, block, seqs, BLOCK_Q: gl.constexpr):
    # Each sequence starts at its first query tile plus one grid slot per preceding sequence.
    lo = 0
    hi = seqs
    while lo < hi:
        mid = (lo + hi) // 2
        if gl.load(CU + mid) // BLOCK_Q + mid <= block:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


@gluon.jit
def _load_dense_tile(K, V, k_buffer, v_buffer, offsets, tile, TILE: gl.constexpr, COMPACT: gl.constexpr = False):
    # Packed storage is bounded by the workspace limit.
    if COMPACT:
        start = (tile * (TILE * 64)).to(gl.uint32)
    else:
        start = tile.to(gl.int64) * (TILE * 64)
    async_copy.buffer_load_to_shared(k_buffer, K + start, offsets)
    async_copy.buffer_load_to_shared(v_buffer, V + start, offsets)
    async_copy.commit_group()


@gluon.jit
def _key_lane_pair(x, KEYS: gl.constexpr, BM: gl.constexpr):
    # The 32x32 score layout places key bit 2 in lane bit 5.
    # Group all other key bits so the first-axis reduction stays in registers.
    return x.reshape((KEYS // 8, 2, 4, BM)).permute((0, 2, 1, 3)).reshape((KEYS // 2, 2, BM))


@gluon.jit
def _expand_key_halves(value, ROWS: gl.constexpr, BM: gl.constexpr, MFMA: gl.constexpr):
    TILE_LAYOUT: gl.constexpr = gl.BlockedLayout([1, 1, 1], [1, 2, 32], [1, 1, gl.num_warps()], [2, 1, 0])
    value = gl.convert_layout(value, gl.SliceLayout(0, TILE_LAYOUT), assert_trivial=True)
    data = gl.full((ROWS // 2, 2, BM), 0, gl.float32, TILE_LAYOUT) + value[None, :, :]
    data = data.reshape((ROWS // 8, 4, 2, BM)).permute((0, 2, 1, 3)).reshape((ROWS, BM))
    return gl.convert_layout(data, MFMA, assert_trivial=True)


# Each lane updates sixteen pairs of FP32 value accumulators. Tie their
# inputs to their outputs so the unchanged-maximum path can leave them in place.
# Lanes that differ by 32 share a row maximum. The explicit delay after v_exp
# makes its result available to the multiplies inside the same assembly block.
_WAVE_RESCALE = gl.constexpr(
    """
    v_mul_f32_e32 v0, $36, $37
    v_cmp_gt_f32_e64 vcc, v0, $0
    s_cbranch_vccz 1f
    v_mov_b32_e32 v1, v0
    s_nop 1
    v_permlane32_swap_b32_e32 v0, v1
    v_max3_f32 v0, v0, v1, $0
    v_sub_f32_e32 v1, $0, v0
    v_mov_b32_e32 $0, v0
    v_exp_f32_e32 v0, v1
    s_nop 4
    v_mov_b32_e32 v1, v0
    v_mul_f32_e32 $1, $1, v0
    """
    + "\n".join(f"v_pk_mul_f32 ${i}, ${i}, v[0:1]" for i in range(2, 18))
    + "\n1:"
)
_WAVE_RESCALE_CONSTRAINTS = gl.constexpr(
    ",".join(["=v"] * 18 + [str(i) for i in range(18)] + ["v", "s", "~{vcc}", "~{v0}", "~{v1}"])
)
_WAVE_RESCALE_TYPES = gl.constexpr((gl.float32, gl.float32) + (gl.uint64,) * 16)


@gluon.jit
def _wave_rescale(peak, m, total, acc, c, BM: gl.constexpr, MFMA: gl.constexpr, TOTAL: gl.constexpr):
    # Group adjacent values within a lane for the packed FP32 multiply.
    grouped = _key_lane_pair(acc, 64, BM)
    lo, hi = gl.split(grouped.reshape((16, 2, 2, BM)).permute((0, 2, 3, 1)))
    lo = lo.to(gl.uint32, bitcast=True).to(gl.uint64)
    hi = hi.to(gl.uint32, bitcast=True).to(gl.uint64)
    packed = lo | (hi << 32)
    pairs = ()
    for i in gl.static_range(16):
        selection = gl.full((1, 2, BM), i, gl.int32, packed.type.layout)
        pair = gl.gather(packed, selection, 0).reshape((2, BM))
        pairs += (gl.convert_layout(pair, TOTAL, assert_trivial=True),)
    ops = (m, total) + pairs + (peak, c)
    result = gl.inline_asm_elementwise(
        _WAVE_RESCALE, _WAVE_RESCALE_CONSTRAINTS, ops, _WAVE_RESCALE_TYPES, is_pure=True, pack=1,
    )
    pairs = result[2:]
    for level in gl.static_range(4):
        joined = ()
        for i in gl.static_range(8 >> level):
            joined += (gl.join(pairs[2 * i], pairs[2 * i + 1]),)
        pairs = joined
    packed = pairs[0].permute((5, 4, 3, 2, 0, 1)).reshape((16, 2, BM))
    lo = packed.to(gl.uint32).to(gl.float32, bitcast=True)
    hi = (packed >> 32).to(gl.uint32).to(gl.float32, bitcast=True)
    acc = gl.join(lo, hi).permute((0, 3, 1, 2)).reshape((8, 4, 2, BM))
    acc = acc.permute((0, 2, 1, 3)).reshape((64, BM))
    return result[0], result[1], gl.convert_layout(acc, MFMA, assert_trivial=True)


@gluon.jit
def _read_lane_operand(buf, ROWS: gl.constexpr, A: gl.constexpr):
    # Each wave reads the same operand. Consecutive lanes own contiguous
    # 16-byte vectors, with the second vector in a separate plane.
    LANES: gl.constexpr = gl.DistributedLinearLayout(
        [[1], [2], [4], [8], [1024], [2048]] + ([[4096]] if ROWS == 128 else []),
        [[16], [32], [64], [128], [256], [512]],
        [[0]] * (gl.num_warps().bit_length() - 1), [], [ROWS * 64],
    )
    x = async_copy.load_shared_relaxed(buf, LANES)
    x = x.reshape((ROWS // 32, 2, 2, 32, 16)).permute((0, 3, 2, 1, 4)).reshape((ROWS, 64))
    return gl.convert_layout(x, A, assert_trivial=True)


@gluon.jit
def _extend_tile(
    k_buffer, v_buffer, qt, m, total, acc, c, earliest_q, tile,
    MFMA: gl.constexpr, A: gl.constexpr, B: gl.constexpr, TOTAL: gl.constexpr,
    TILE: gl.constexpr, BM: gl.constexpr, WINDOW: gl.constexpr, MASKED: gl.constexpr,
):
    ka = _read_lane_operand(k_buffer, TILE, A)
    scores = mfma_scaled(
        ka, None, "e4m3", qt, None, "e4m3", gl.zeros((TILE, BM), gl.float32, MFMA)
    )
    if MASKED:
        qr = gl.arange(0, BM, layout=gl.SliceLayout(0, MFMA)) // 8
        kr = gl.arange(0, TILE, layout=gl.SliceLayout(1, MFMA))
        relative = qr[None, :] - kr[:, None]
        distance = (earliest_q - tile * TILE) + relative
        if WINDOW > 0:
            keep = distance.to(gl.uint32) < WINDOW
        else:
            keep = distance >= 0
        scores = gl.where(keep, scores, float("-inf"))
    # Shift probabilities into the FP8 range. The numerator and denominator share the shift.
    # Consume two PV panels under a single running maximum for the 128-key tile.
    first, second = gl.split(scores.reshape((2, 64, BM)).permute((1, 2, 0)))
    if WINDOW == 0:
        peak = gl.convert_layout(gl.max(_key_lane_pair(scores, TILE, BM), 0), TOTAL, assert_trivial=True)
        new_m, total, acc = _wave_rescale(peak, m, total, acc, c, BM, MFMA, TOTAL)
        bias = _expand_key_halves(new_m - 8.807354922057604, 64, BM, MFMA)
    else:
        new_m = gl.maximum(m, gl.max(scores, 0) * c)
        alpha = gl.exp2(m - new_m)
        alpha_half = gl.convert_layout(alpha, gl.SliceLayout(0, TOTAL), assert_trivial=True)
        total = total * alpha_half[None, :]
        acc = acc * alpha[None, :]
    for half in gl.static_range(2):
        if half == 0:
            sub = gl.convert_layout(first, MFMA, assert_trivial=True)
        else:
            sub = gl.convert_layout(second, MFMA, assert_trivial=True)
        if WINDOW == 0:
            p = gl.exp2(sub * c - bias)
        else:
            p = gl.exp2(sub * c - (new_m - 8.807354922057604)[None, :])
        part = gl.sum(_key_lane_pair(p, 64, BM), 0)
        total = total + gl.convert_layout(part, TOTAL, assert_trivial=True)
        packed = p.to(gl.float8e4nv).reshape((2, 4, 2, 4, BM))
        packed = packed.permute((2, 0, 1, 3, 4)).reshape((64, BM))
        pb = gl.convert_layout(packed, B, assert_trivial=True)
        if WINDOW > 0:
            # Keep V operands out of registers until the current P panel is ready.
            sched_barrier()
        vt = _read_lane_operand(v_buffer.slice(half * 4096, 4096), 64, A)
        acc = mfma_scaled(vt, None, "e4m3", pb, None, "e4m3", acc)
    return new_m, total, acc


@gluon.jit
def _muse_dense_extend(
    OUT, Q, K, V, LENS, CU, QD, KD, VD, scale,
    SEQS: gl.constexpr, HEADS: gl.constexpr, SPAN: gl.constexpr, Q_BLOCKS: gl.constexpr,
    TILE: gl.constexpr, NW: gl.constexpr, WINDOW: gl.constexpr,
):
    BLOCK_Q: gl.constexpr = NW * 4
    BM: gl.constexpr = BLOCK_Q * 8
    MFMA: gl.constexpr = gl.amd.AMDMFMALayout(4, [32, 32, 64], False, [1, NW])
    A: gl.constexpr = gl.DotOperandLayout(0, MFMA, 32)
    B: gl.constexpr = gl.DotOperandLayout(1, MFMA, 32)
    COL: gl.constexpr = gl.SliceLayout(0, MFMA)
    TOTAL: gl.constexpr = gl.BlockedLayout([1, 1], [2, 32], [1, NW], [1, 0])
    COPY: gl.constexpr = gl.BlockedLayout([16], [64], [NW], [0])
    if WINDOW > 0:
        # Match the query operand layout up to a register reorder.
        QUERY: gl.constexpr = gl.BlockedLayout([32, 1], [2, 32], [1, NW], [1, 0])
    else:
        QUERY: gl.constexpr = gl.BlockedLayout([16, 1], [4, 16], [1, NW], [0, 1])
    SHARED: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])

    h = gl.program_id(0)
    if WINDOW > 0:
        b = Q_BLOCKS - 1 - gl.program_id(1)
    else:
        b = gl.program_id(1)
    seq = _query_block(CU, b, SEQS, BLOCK_Q)
    q_start = gl.load(CU + seq)
    q_len = gl.load(CU + seq + 1) - q_start
    first_q = (b - (q_start // BLOCK_Q + seq)) * BLOCK_Q
    if first_q < q_len:
        if WINDOW <= 0:
            # Schedule the longest query blocks within each request first.
            first_q = (gl.cdiv(q_len, BLOCK_Q) - 1) * BLOCK_Q - first_q
        length = gl.load(LENS + seq).to(gl.int32)
        earliest_q = length - q_len + first_q
        latest_q = length - q_len + gl.minimum(first_q + BLOCK_Q, q_len) - 1
        c = scale * 1.4426950408889634 * gl.load(QD) * gl.load(KD)

        qr = gl.arange(0, BM, layout=gl.SliceLayout(0, QUERY))
        qd = gl.arange(0, 64, layout=gl.SliceLayout(1, QUERY))
        qtok = first_q + qr // 8
        qi = (q_start + qtok).to(gl.int64) * (HEADS * 512) + h * 512 + qr % 8 * 64
        qt = gl.load(Q + qi[None, :] + qd[:, None], (qtok < q_len)[None, :], 0.0)
        qt = gl.convert_layout(qt, B, assert_trivial=WINDOW > 0)

        SLOTS: gl.constexpr = 4 if WINDOW == 0 else 2
        k_bufs = gl.allocate_shared_memory(K.dtype.element_ty, (SLOTS, TILE * 64), SHARED)
        v_bufs = gl.allocate_shared_memory(V.dtype.element_ty, (SLOTS, TILE * 64), SHARED)
        offsets = gl.arange(0, TILE * 64, layout=COPY)
        if WINDOW == 0:
            base = ((seq * HEADS + h) * (SPAN * 64)).to(gl.uint32)
        else:
            base = ((seq * HEADS + h).to(gl.int64) * SPAN) * 64
        k = K + base
        v = V + base

        if WINDOW == 0:
            m = gl.full((2, BM), -1.0e30, gl.float32, TOTAL)
        else:
            m = gl.full((BM,), -1.0e30, gl.float32, COL)
        total = gl.zeros((2, BM), gl.float32, TOTAL)
        acc = gl.zeros((64, BM), gl.float32, MFMA)

        end = latest_q // TILE + 1
        interior_end = (earliest_q + 1) // TILE
        if WINDOW > 0:
            start = gl.maximum(earliest_q - WINDOW + 1, 0) // TILE
            interior_start = gl.minimum(
                gl.cdiv(gl.maximum(latest_q - WINDOW + 1, 0), TILE), gl.minimum(interior_end, end - 1)
            )
        else:
            start = 0
            interior_start = 0
        if WINDOW == 0:
            # Overlap the next pair of DMA tiles with both current tiles.
            # One wait and workgroup barrier cover each pair of interior tiles.
            pair_end = gl.minimum(interior_end, end - 1) // 2
            if pair_end > 0:
                _load_dense_tile(k, v, k_bufs.index(0), v_bufs.index(0), offsets, gl.cast(0, gl.int32), TILE, True)
                _load_dense_tile(k, v, k_bufs.index(1), v_bufs.index(1), offsets, gl.cast(1, gl.int32), TILE, True)
            for pair in range(0, pair_end):
                async_copy.wait_group(0)
                gl.barrier()
                slot = pair % 2 * 2
                if pair + 1 < pair_end:
                    nxt = 2 - slot
                    _load_dense_tile(k, v, k_bufs.index(nxt), v_bufs.index(nxt), offsets, (pair + 1) * 2, TILE, True)
                    _load_dense_tile(k, v, k_bufs.index(nxt + 1), v_bufs.index(nxt + 1), offsets, (pair + 1) * 2 + 1, TILE, True)
                for half in range(0, 2):
                    i = slot + half
                    m, total, acc = _extend_tile(
                        k_bufs.index(i), v_bufs.index(i), qt, m, total, acc, c, earliest_q, pair * 2 + half,
                        MFMA, A, B, TOTAL, TILE, BM, WINDOW, False,
                    )
            for j in range(pair_end * 2, end):
                gl.barrier()
                _load_dense_tile(k, v, k_bufs.index(0), v_bufs.index(0), offsets, j, TILE, True)
                async_copy.wait_group(0)
                gl.barrier()
                m, total, acc = _extend_tile(
                    k_bufs.index(0), v_bufs.index(0), qt, m, total, acc, c, earliest_q, j,
                    MFMA, A, B, TOTAL, TILE, BM, WINDOW, True,
                )
        else:
            # Peel the masked edges and retain two slots for the shorter traversal.
            i = start % 2
            _load_dense_tile(k, v, k_bufs.index(i), v_bufs.index(i), offsets, start, TILE)
            if WINDOW > 0:
                for j in range(start, interior_start):
                    async_copy.wait_group(0)
                    gl.barrier()
                    i = j % 2
                    _load_dense_tile(k, v, k_bufs.index(1 - i), v_bufs.index(1 - i), offsets, j + 1, TILE)
                    m, total, acc = _extend_tile(
                        k_bufs.index(i), v_bufs.index(i), qt, m, total, acc, c, earliest_q, j,
                        MFMA, A, B, TOTAL, TILE, BM, WINDOW, True,
                    )
            for j in range(interior_start, gl.minimum(interior_end, end - 1)):
                async_copy.wait_group(0)
                gl.barrier()
                i = j % 2
                _load_dense_tile(k, v, k_bufs.index(1 - i), v_bufs.index(1 - i), offsets, j + 1, TILE)
                m, total, acc = _extend_tile(
                    k_bufs.index(i), v_bufs.index(i), qt, m, total, acc, c, earliest_q, j,
                    MFMA, A, B, TOTAL, TILE, BM, WINDOW, False,
                )
            for j in range(gl.minimum(interior_end, end - 1), end):
                async_copy.wait_group(0)
                gl.barrier()
                i = j % 2
                if j + 1 < end:
                    _load_dense_tile(k, v, k_bufs.index(1 - i), v_bufs.index(1 - i), offsets, j + 1, TILE)
                m, total, acc = _extend_tile(
                    k_bufs.index(i), v_bufs.index(i), qt, m, total, acc, c, earliest_q, j,
                    MFMA, A, B, TOTAL, TILE, BM, WINDOW, True,
                )

        denom = gl.convert_layout(gl.sum(total, 0), COL, assert_trivial=True)
        o = acc * (gl.load(VD) / denom)[None, :]
        if WINDOW > 0:
            # Store contiguous 16-byte BF16 vectors on the shorter sliding path.
            STORE: gl.constexpr = gl.BlockedLayout([8, 4], [8, 8], [1, NW], [0, 1])
        else:
            STORE: gl.constexpr = MFMA
        o = gl.convert_layout(o.to(OUT.dtype.element_ty), STORE)
        od = gl.arange(0, 64, layout=gl.SliceLayout(1, STORE))
        col = gl.arange(0, BM, layout=gl.SliceLayout(0, STORE))
        tok = first_q + col // 8
        oi = (q_start + tok).to(gl.int64) * (HEADS * 512) + h * 512 + col % 8 * 64
        gl.store(OUT + oi[None, :] + od[:, None], o, (tok < q_len)[None, :])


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
    if q.shape[0] == 0:
        return out
    if (
        q.is_cuda
        and k_cache.ndim == 4
        and k_cache.shape[1] == 16
        and q.shape[1:] == (k_cache.shape[2] * 8, 64)
        and k_cache.shape == v_cache.shape
        and k_cache.shape[3] == 64
        and q.dtype == k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
        and k_cache.numel() <= 2**31
        and out.dtype == torch.bfloat16
        and all(t.is_contiguous() for t in (q, k_cache, v_cache, out, block_table, seq_lens, cu_seqlens_q))
        and getattr(torch.cuda.get_device_properties(q.device), "gcnArchName", "").split(":")[0] == "gfx950"
        # Two FP8 workspaces with the page-table rows rounded to 128-key tiles.
        and (
            seq_lens.numel() * k_cache.shape[2] * triton.cdiv(block_table.shape[1], 8)
            * (2 * 128 * 64) <= _MAX_PACKED_KV_BYTES
        )
    ):
        seqs = seq_lens.numel()
        heads = k_cache.shape[2]
        pages = block_table.shape[1]
        tile = 128
        # A wider window cannot expose more keys than the page table can hold.
        active_window = min(window, pages * 16)
        span = triton.cdiv(pages * 16, tile) * tile
        packed = torch.empty((2, seqs, heads, span, 64), dtype=k_cache.dtype, device=q.device)
        pk, pv = packed[0], packed[1]
        _pack_kv[(span // 64, heads, seqs)](
            k_cache, v_cache, pk, pv, block_table, seq_lens, cu_seqlens_q,
            pages, heads, span, 64, tile, active_window, num_warps=4,
        )
        nw = 4
        q_blocks = q.shape[0] // (nw * 4) + seqs
        _muse_dense_extend[(heads, q_blocks)](
            out, q, pk, pv, seq_lens, cu_seqlens_q, q_descale, k_descale, v_descale, scale,
            seqs, heads, span, q_blocks, tile, nw, active_window,
            num_warps=nw, waves_per_eu=0 if window == 0 else 2,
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
