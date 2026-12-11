"""Muse Spark Ulysses QKV + gate projection on FP8 rows: the target KernelForge optimizes.

``fp8_prefill_gemm`` has the signature and the contract of SGLang's
``sglang.kernels.ops.gemm.fp8_prefill_gemm.fp8_prefill_gemm``:
``out = (xq * xs[:, None]) @ (wq * ws[:, None]).T`` in BF16, with FP8 e4m3 activation rows ``xq`` [M, K],
their FP32 row scales ``xs`` [M], and ``fp8_weight = (wq [N, K] FP8 e4m3, ws [N] FP32)``.
The aligned gfx950 prefill uses Gluon. The unaligned prefill uses Triton, and
other shapes use SGLang's aiter CK GEMM.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from aiter import gemm_a8w8_CK
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._core import builtin
from triton.experimental.gluon.language.amd.cdna4 import async_copy


@gluon.constexpr_function
def _panel_layouts(rows, waves, pad):
    # Contiguous 128-bit lane vectors, with the low row bits padded in LDS.
    k = [[0, 1 << i] for i in range(7)]
    row = [[1 << i, 0] for i in range(rows.bit_length() - 1)]
    row = row[4:] + row[:4] if rows >= 128 else row
    bases = k + row
    lanes = bases[4:10]
    warp_bits = waves.bit_length() - 1
    regs_start = 10 + warp_bits
    warps = (bases[10:regs_start] + [[0, 0]] * warp_bits)[:warp_bits]
    regs = bases[:4] + bases[regs_start:]
    return (
        gl.DistributedLinearLayout(regs, lanes, warps, [], [rows, 128]),
        gl.PaddedSharedLayout([[1024, pad]], bases, [], [rows, 128]),
    )


@gluon.jit
def _load_offsets(K: gl.constexpr, ROWS: gl.constexpr, L: gl.constexpr):
    r = gl.arange(0, ROWS, gl.SliceLayout(1, L))
    k = gl.arange(0, 128, gl.SliceLayout(0, L))
    return r, r[:, None] * K + k[None, :]


@builtin
def _fp8_mfma(a, b, acc, _semantic=None):
    # Omit block scales so the compiler selects the native unscaled FP8 MFMA.
    result = _semantic.dot_scaled(
        a, None, "e4m3", b, None, "e4m3", acc, fast_math=False,
        lhs_k_pack=True, rhs_k_pack=True, out_dtype=gl.float32,
    )
    return gl.tensor(result.handle, acc.type)


@gluon.constexpr_function
def _prefix(parts, count):
    return sum(parts[:count])


@gluon.constexpr_function
def _wide_store_layout(layout):
    # Move the four-column lane bit into registers for eight contiguous BF16 values per lane.
    regs = list(layout.reg_bases)
    lanes = list(layout.lane_bases)
    lane = lanes.index([0, 4])
    reg = next(i for i, (m, n) in enumerate(regs) if m == 0 and n >= 32)
    regs[reg], lanes[lane] = lanes[lane], regs[reg]
    return gl.DistributedLinearLayout(regs, lanes, layout.warp_bases, layout.block_bases, layout.shape)


@gluon.jit
def _store_tile(
    Y, XS, WS, acc, row, col,
    M: gl.constexpr, N: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr, MMA: gl.constexpr,
):
    rows = row + gl.arange(0, BM, gl.SliceLayout(1, MMA))
    cols = col + gl.arange(0, BN, gl.SliceLayout(0, MMA))
    a_scale = gl.load(XS + rows, rows < M, 0.0)
    b_scale = gl.load(WS + cols)
    result = (acc * a_scale[:, None]) * b_scale[None, :]
    if BN >= 128:
        linear: gl.constexpr = gl.to_linear_layout(MMA, (BM, BN))
        store_layout: gl.constexpr = _wide_store_layout(linear)
        result = gl.convert_layout(result.to(gl.bfloat16), store_layout)
        store_rows = row + gl.arange(0, BM, gl.SliceLayout(1, store_layout))
        store_cols = col + gl.arange(0, BN, gl.SliceLayout(0, store_layout))
        gl.store(Y + store_rows[:, None] * N + store_cols[None, :], result, store_rows[:, None] < M)
    else:
        gl.store(Y + rows[:, None] * N + cols[None, :], result, rows[:, None] < M)


@gluon.jit
def _weight_panel(W, K: gl.constexpr, PART: gl.constexpr, WARPS: gl.constexpr, PAD: gl.constexpr):
    layout: gl.constexpr = _panel_layouts(PART, WARPS, PAD)
    panel = gl.allocate_shared_memory(W.dtype.element_ty, [2, PART, 128], layout[1])
    _, offsets = _load_offsets(K, PART, layout[0])
    async_copy.buffer_load_to_shared(panel.index(0), W, offsets)
    return panel, offsets


@gluon.jit
def _k_pointer(base, k_offset, ROW_ALIGNED: gl.constexpr):
    if ROW_ALIGNED:
        # A K offset lies wholly in the zero low bits of an aligned row pointer.
        return gl.multiple_of((base.to(gl.uint64) | k_offset.to(gl.uint64)).to(base.dtype), 16)
    return base + k_offset


@gluon.jit
def _reuse_gemm(
    X, W, XS, WS, Y,
    M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    BM: gl.constexpr, PARTS: gl.constexpr, GROUP_M: gl.constexpr, NUM_XCDS: gl.constexpr,
    WARPS: gl.constexpr, WAVE_M: gl.constexpr, B_PAD: gl.constexpr,
    ROW_ALIGNED: gl.constexpr,
):
    BN: gl.constexpr = _prefix(PARTS, len(PARTS))
    pid = gl.program_id(0)
    tm: gl.constexpr = triton.cdiv(M, BM)
    tn: gl.constexpr = N // BN
    # Neighboring XCDs consume the same weight columns for different row groups.
    m_groups: gl.constexpr = tm // GROUP_M
    xcds_per_group: gl.constexpr = NUM_XCDS // m_groups
    xcd = pid % NUM_XCDS
    partition = (xcd % m_groups) * xcds_per_group + xcd // m_groups
    pid = partition * (tm * tn // NUM_XCDS) + pid // NUM_XCDS
    tile_m = (pid // (GROUP_M * tn)) * GROUP_M + pid % GROUP_M
    tile_n = (pid % (GROUP_M * tn)) // GROUP_M
    row = tile_m * BM
    col = tile_n * BN

    mma: gl.constexpr = gl.amd.AMDMFMALayout(4, [16, 16, 128], True, [WAVE_M, WARPS // WAVE_M])
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    # A and B have different strides between adjacent MFMA rows in LDS.
    a_layout: gl.constexpr = _panel_layouts(BM, WARPS, 16)
    # Read the current stage while the async copies fill the other stage.
    a_panel = gl.allocate_shared_memory(X.dtype.element_ty, [2, BM, 128], a_layout[1])
    a_rows, a_off = _load_offsets(K, BM, a_layout[0])
    x_base = X + row * K
    w_base = W + col * K
    a_valid = (row + a_rows < M)[:, None]
    async_copy.buffer_load_to_shared(a_panel.index(0), x_base, a_off, a_valid)
    panels = ()
    offsets = ()
    acc = ()
    for j in gl.static_range(len(PARTS)):
        panel, off = _weight_panel(w_base + _prefix(PARTS, j) * K, K, PARTS[j], WARPS, B_PAD)
        panels += (panel,)
        offsets += (off,)
        acc += (gl.full((BM, PARTS[j]), 0, gl.float32, mma),)
    async_copy.commit_group()

    for i in tl.range(K // 128 - 1, loop_unroll_factor=1):
        async_copy.wait_group(0)
        now = i % 2
        nxt = 1 - now
        next_k = (i + 1) * 128
        async_copy.buffer_load_to_shared(a_panel.index(nxt), _k_pointer(x_base, next_k, ROW_ALIGNED), a_off, a_valid)
        a = async_copy.load_shared_relaxed(a_panel.index(now), dot_a)
        new_acc = ()
        for j in gl.static_range(len(PARTS)):
            async_copy.buffer_load_to_shared(
                panels[j].index(nxt), _k_pointer(w_base + _prefix(PARTS, j) * K, next_k, ROW_ALIGNED),
                offsets[j],
            )
            b = async_copy.load_shared_relaxed(panels[j].index(now).permute((1, 0)), dot_b)
            new_acc += (_fp8_mfma(a, b, acc[j]),)
            if j == 0:
                # Keep later copies behind the first panel's MFMA batch.
                gl.amd.hint.sched_barrier()
        async_copy.commit_group()
        acc = new_acc

    async_copy.wait_group(0)
    a = async_copy.load_shared_relaxed(a_panel.index(1), dot_a)
    for j in gl.static_range(len(PARTS)):
        b = async_copy.load_shared_relaxed(panels[j].index(1).permute((1, 0)), dot_b)
        result = _fp8_mfma(a, b, acc[j])
        _store_tile(Y, XS, WS, result, row, col + _prefix(PARTS, j), M, N, BM, PARTS[j], mma)


@triton.jit
def _fp8_gemm(
    X, W, XS, WS, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr, NUM_XCDS: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_m = tl.cdiv(M, BM)
    tiles_n = N // BN

    # Give each chiplet a contiguous range of tiles. Within an M group,
    # consecutive tiles share the same weight panel.
    pid = (pid % NUM_XCDS) * (tiles_m * tiles_n // NUM_XCDS) + pid // NUM_XCDS
    group = pid // (GROUP_M * tiles_n)
    local = pid % (GROUP_M * tiles_n)
    tile_m = group * GROUP_M + local % GROUP_M
    tile_n = local // GROUP_M

    rows = tile_m * BM + tl.arange(0, BM)
    cols = tile_n * BN + tl.arange(0, BN)
    valid_rows = rows < M
    k = tl.arange(0, BK)
    a_ptr = X + rows[:, None] * K + k[None, :]
    b_ptr = W + cols[None, :] * K + k[:, None]
    acc = tl.full((BM, BN), 0, tl.float32)
    for block_k in range(K // BK):
        a = tl.load(a_ptr + block_k * BK, valid_rows[:, None], other=0.0)
        b = tl.load(b_ptr + block_k * BK)
        acc = tl.dot(a, b, acc)

    a_scale = tl.load(XS + rows, valid_rows, other=0)
    b_scale = tl.load(WS + cols)
    result = (acc * a_scale[:, None]) * b_scale[None, :]
    tl.store(Y + rows[:, None] * N + cols[None, :], result, valid_rows[:, None])


def fp8_prefill_gemm(xq: torch.Tensor, xs: torch.Tensor, fp8_weight) -> torch.Tensor:
    """Return ``(xq * xs[:, None]) @ (wq * ws[:, None]).T`` as BF16 [M, N]."""
    wq, ws = fp8_weight
    m, n, k = 2032, 18432, 8192
    if (
        xq.shape == (m, k)
        and wq.shape == (n, k)
        and torch.version.hip is not None
        and xq.is_cuda
        and xq.dtype == wq.dtype == torch.float8_e4m3fn
        and xs.dtype == ws.dtype == torch.float32
        and xs.numel() == m and ws.numel() == n
        and all(t.is_contiguous() and t.device == xq.device for t in (xq, wq, xs, ws))
        and torch.cuda.get_device_properties(xq.device).gcnArchName.split(":")[0] == "gfx950"
    ):
        out = torch.empty((m, n), device=xq.device, dtype=torch.bfloat16)
        if xq.data_ptr() % 16 == 0 and wq.data_ptr() % 16 == 0:
            # The 256×288 tile gives 512 workgroups. Separate weight panels
            # bound the live MFMA operands within each eight-wave workgroup.
            bm, parts = 256, (128, 128, 32)
            row_aligned = xq.data_ptr() % k == 0 and wq.data_ptr() % k == 0
            _reuse_gemm[(triton.cdiv(m, bm) * (n // sum(parts)),)](
                xq, wq, xs, ws, out, m, n, k, bm, parts,
                GROUP_M=4, NUM_XCDS=8, WARPS=8, WAVE_M=4, B_PAD=32,
                ROW_ALIGNED=row_aligned, num_warps=8,
            )
            return out
        bm, bn, bk = 128, 128, 128
        _fp8_gemm[(triton.cdiv(m, bm) * (n // bn),)](
            xq, wq, xs, ws, out, m, n, k, bm, bn, bk,
            GROUP_M=4, NUM_XCDS=8, num_warps=4, num_stages=2, matrix_instr_nonkdim=16,
        )
        return out
    return gemm_a8w8_CK(xq, wq, xs.view(-1, 1), ws.view(-1, 1), bias=None, dtype=torch.bfloat16)
