# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tile matmul with LDS operands: C = A @ B for one K tile, with tl.dot on tiles read from LDS."""

import sys

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx


@triton.jit
def tile_mma_kernel(a_ptr, b_ptr, c_ptr, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_tile = tlx.local_view(tlx.local_alloc((BLOCK_M, BLOCK_K), tlx.dtype_of(a_ptr), 1), 0)
    b_tile = tlx.local_view(tlx.local_alloc((BLOCK_K, BLOCK_N), tlx.dtype_of(b_ptr), 1), 0)

    # Two ways to fill LDS: A goes through registers (local_store), B goes direct (async copy).
    tlx.local_store(a_tile, tl.load(a_ptr + offs_m[:, None] * BLOCK_K + offs_k[None, :]))
    token = tlx.async_load(b_ptr + offs_k[:, None] * N + offs_n[None, :], b_tile)
    tlx.async_load_commit_group([token])
    tlx.async_load_wait_group(0)

    c = tl.dot(tlx.local_load(a_tile), tlx.local_load(b_tile))
    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], c)


M, N, K = 128, 128, 64
BLOCK_M, BLOCK_N = 64, 64
a = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
b = torch.randn(K, N, dtype=torch.bfloat16, device="cuda")
c = torch.empty(M, N, dtype=torch.float32, device="cuda")

tile_mma_kernel[(M // BLOCK_M, N // BLOCK_N)](a, b, c, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=K, num_warps=4)
torch.cuda.synchronize()

ref = a.float() @ b.float()
if torch.allclose(c, ref, atol=1e-2, rtol=1e-2):
    print("PASS")
else:
    print("FAIL: max abs diff", (c - ref).abs().max().item())
    sys.exit(1)
