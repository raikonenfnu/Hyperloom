# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""FP8 (OCP E4M3) GEMM with LDS operands: uint8 LDS buffers, a bitcast to FP8 in registers, then tl.dot."""

import sys

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx


@triton.jit
def fp8_gemm_kernel(a_ptr, b_ptr, c_ptr, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = b_ptr + offs_k[:, None] * N + offs_n[None, :]
    # The buffers hold the FP8 bytes as uint8. This works also on a TLX build whose local_alloc takes no FP8 dtype.
    a_tile = tlx.local_view(tlx.local_alloc((BLOCK_M, BLOCK_K), tl.uint8, 1), 0)
    b_tile = tlx.local_view(tlx.local_alloc((BLOCK_K, BLOCK_N), tl.uint8, 1), 0)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        tok_a = tlx.async_load(a_ptrs + k, a_tile)
        tok_b = tlx.async_load(b_ptrs + k * N, b_tile)
        tlx.async_load_commit_group([tok_a, tok_b])
        tlx.async_load_wait_group(0)
        a = tlx.local_load(a_tile).to(tl.float8e4nv, bitcast=True)
        b = tlx.local_load(b_tile).to(tl.float8e4nv, bitcast=True)
        acc = tl.dot(a, b, acc)

    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc)


M, N, K = 128, 128, 512
BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 128
a = torch.randn(M, K, device="cuda").to(torch.float8_e4m3fn)
b = torch.randn(K, N, device="cuda").to(torch.float8_e4m3fn)
c = torch.empty(M, N, dtype=torch.float32, device="cuda")

fp8_gemm_kernel[(M // BLOCK_M, N // BLOCK_N)](
    a.view(torch.uint8), b.view(torch.uint8), c, N, K, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4
)
torch.cuda.synchronize()

ref = a.float() @ b.float()
if torch.allclose(c, ref, atol=1e-2, rtol=1e-2):
    print("PASS")
else:
    print("FAIL: max abs diff", (c - ref).abs().max().item())
    sys.exit(1)
