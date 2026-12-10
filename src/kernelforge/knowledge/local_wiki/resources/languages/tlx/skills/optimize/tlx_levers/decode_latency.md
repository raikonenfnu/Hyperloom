---
title: TLX for decode and other latency-bound kernels — when explicit LDS staging loses
kind: skill
gens: [gfx950]
regimes: [decode, speculative_verify]
status: experimental
updated: 2026-12-10
sources:
  - https://github.com/raikonenfnu/Hyperloom/issues/4
---

# TLX for decode and other latency-bound kernels

A decode program, including a speculative decoding step, reads each K and V tile once. Its time is load latency and fixed cost per tile. It is not
MFMA throughput or bandwidth. TLX makes LDS staging easy to write, but staging pays only when the kernel reuses the data or when
the copy overlaps other work. Read this card before you add `tlx.local_alloc` or `tlx.async_load` to a kernel that
reads its data once.

## Evidence (attention decode, FP8 KV, MI350X, issue #4)
| Case | TLX kernel | Triton-backend kernel | Result |
|---|---|---|---|
| Full attention, 1 request | K and V through LDS with `async_load`, one slot, `async_load_wait_group(0)`. 272 VGPR + 16 AGPR, 1 wave per SIMD, 32,768 B LDS. | `tl.load` to registers, one `kWidth = 8` layout pin on the PV operand. 166 VGPR, 3 waves per SIMD, 8,192 B LDS. | Triton backend 25 % faster (11.1 vs 14.8 us) |
| Sliding window, 1 request | 2 copies (K, V). The V copy overlaps QK and softmax (`wait 1`, then `wait 0`). Masks only on edge tiles. 52 VGPR, 8 waves. | Direct loads, masks on every tile. 67 VGPR, 7 waves. | TLX 10 % faster (5.55 vs 6.18 us) |

## Rules
1. **No reuse: load to registers.** Use `tl.load` straight to the operand registers. Pin the operand layout with
   `tlx.require_layout(x, tlx.dot_operand_layout(op_idx, mfma, k_width=8))` so the compiler does not stage it through
   LDS. In issue #4, removing the pin made the compiler pick `kWidth = 4`, add 16 async copies, use 8 times the LDS
   and spill 116 bytes.
2. **Pipeline only with real overlap.** A copy overlaps work only with 2 or more buffer slots, or with independent
   work between the commit and the wait. One slot followed by `async_load_wait_group(0)` gives no overlap: the
   program issues the copy and then waits for all of it.
3. **Compare registers and waves before and after each change.** Read `.vgpr_count`, `.agpr_count` and
   `; Occupancy:` in the AMDGCN dump, or the forge `[registers]` line. Know the trap: 272 VGPR gives 1 wave per SIMD,
   and at 1 wave no other wave hides a load. A change that adds LDS buffers or a second dtype path often adds
   registers. If the waves drop, the change must win on its own work per wave.
4. **Use the light pattern or the heavy pattern by case class.**
   - Light: direct loads, a layout pin, few registers, many waves. Use it for programs that do 2 to 3 tiles of
     latency-bound work, such as full-attention decode splits.
   - Heavy: LDS staging with an overlapped copy, exact tiling and boundary-only masks. Use it when one program has
     independent work to put between the copy and its wait, such as the sliding-window tile.
   - When cases of one operator differ in class, give each class its own kernel behind one entry
     (`per_case_dispatch.md`).

## Read the IR
- Count the slots and the waits in the TTGIR: `ttg.async_copy_global_to_local`, `ttg.async_commit_group`,
  `ttg.async_wait {num = N}`. `num = 0` right after the only commit means no overlap.
- Compare LDS bytes and waves per SIMD with the incumbent's kernel before you keep a staged design.
