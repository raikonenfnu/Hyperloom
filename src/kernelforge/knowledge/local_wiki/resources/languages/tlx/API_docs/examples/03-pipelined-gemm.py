# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Pipelined GEMM: a ring of NUM_BUFFERS LDS slots, async copies NUM_BUFFERS - 1 tiles ahead of tl.dot."""

import sys

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx


@triton.jit
def pipelined_gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_BUFFERS: tl.constexpr,
):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = b_ptr + offs_k[:, None] * N + offs_n[None, :]
    a_bufs = tlx.local_alloc((BLOCK_M, BLOCK_K), tlx.dtype_of(a_ptr), NUM_BUFFERS)
    b_bufs = tlx.local_alloc((BLOCK_K, BLOCK_N), tlx.dtype_of(b_ptr), NUM_BUFFERS)
    k_iters = K // BLOCK_K

    # Prologue: copy tiles 0 .. NUM_BUFFERS - 2. Each tile is one commit group.
    for i in tl.static_range(NUM_BUFFERS - 1):
        tok_a = tlx.async_load(a_ptrs + i * BLOCK_K, tlx.local_view(a_bufs, i))
        tok_b = tlx.async_load(b_ptrs + i * BLOCK_K * N, tlx.local_view(b_bufs, i))
        tlx.async_load_commit_group([tok_a, tok_b])

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(k_iters - (NUM_BUFFERS - 1)):
        # Groups for tiles k .. k + NUM_BUFFERS - 2 are in flight. Tile k is complete at NUM_BUFFERS - 2.
        tlx.async_load_wait_group(NUM_BUFFERS - 2)
        a = tlx.local_load(tlx.local_view(a_bufs, k % NUM_BUFFERS))
        b = tlx.local_load(tlx.local_view(b_bufs, k % NUM_BUFFERS))
        # Copy tile k + NUM_BUFFERS - 1 into the slot of tile k - 1, which the previous iteration read.
        nxt = k + NUM_BUFFERS - 1
        tok_a = tlx.async_load(a_ptrs + nxt * BLOCK_K, tlx.local_view(a_bufs, nxt % NUM_BUFFERS))
        tok_b = tlx.async_load(b_ptrs + nxt * BLOCK_K * N, tlx.local_view(b_bufs, nxt % NUM_BUFFERS))
        tlx.async_load_commit_group([tok_a, tok_b])
        acc = tl.dot(a, b, acc)

    # Drain: no copies are left to issue. Wait for all of them and use the last NUM_BUFFERS - 1 tiles.
    tlx.async_load_wait_group(0)
    for k in range(k_iters - (NUM_BUFFERS - 1), k_iters):
        a = tlx.local_load(tlx.local_view(a_bufs, k % NUM_BUFFERS))
        b = tlx.local_load(tlx.local_view(b_bufs, k % NUM_BUFFERS))
        acc = tl.dot(a, b, acc)

    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc)


M, N, K = 256, 256, 1024
BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS = 128, 128, 64, 3
assert K % BLOCK_K == 0 and K // BLOCK_K >= NUM_BUFFERS - 1
a = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
b = torch.randn(K, N, dtype=torch.bfloat16, device="cuda")
c = torch.empty(M, N, dtype=torch.float32, device="cuda")

pipelined_gemm_kernel[(M // BLOCK_M, N // BLOCK_N)](
    a, b, c, N, K, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, NUM_BUFFERS=NUM_BUFFERS, num_warps=4
)
torch.cuda.synchronize()

ref = a.float() @ b.float()
if torch.allclose(c, ref, atol=1e-2, rtol=1e-2):
    print("PASS")
else:
    print("FAIL: max abs diff", (c - ref).abs().max().item())
    sys.exit(1)
