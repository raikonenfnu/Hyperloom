---
name: debug-tlx-kernel
description: >
  Find the cause of a wrong TLX kernel from its symptom. TLX bugs are silent: a wrong wait count, an off-by-one
  buffer index, or a single-slot buffer gives plausible numbers, not errors. Use when a TLX kernel fails
  correctness on some cases, changes between runs, or loses its expected overlap.
---

# Debugging a TLX kernel

## Start from the symptom
| Symptom | Likely cause | Section |
|---|---|---|
| Wrong only on large K, or the error changes between runs | Wait count too high: a read starts before its copy lands | 1 |
| Wrong by a structured amount that follows the K tiling | Buffer index off by one: the read uses the slot of another K tile | 2 |
| Correct, but no faster than without the copy | One slot, or a wait of 0 right after the commit: no overlap | 3 |
| Correct on small shapes, wrong on the ragged last tile | Clamped or masked rows, or a copy past the buffer end | 4 |

## 1. Wait count too high
`tlx.async_load_wait_group(n)` lets `n` groups stay in flight. If the group that a read needs is among them, the read
gets old bytes from the previous use of that slot.
- Test: set every wait to `0`. If the result is now correct, a wait count is wrong.
- Then count the commits between each copy and its read. The wait value must be at most that count minus one.
- In the ISA, find the `s_waitcnt vmcnt(N)` before the `ds_read` of that slot. `N` divided by the loads per group is
  the group count that stays in flight.

## 2. Buffer index off by one
A ring of `S` slots fills slot `i % S` for K tile `i`. A read of slot `(i + 1) % S` or `(i - 1) % S` uses another tile.
- Test: make the inputs zero except one K tile. The output then shows which tile each step read.
- Check the prologue and the epilogue apart from the loop. Off-by-one errors are most common there.

## 3. One slot, or no work between the copy and its wait
A copy that refills a slot while a wave reads it is a race. One slot with `wait 0` right after the commit is
correct but gives no overlap.
- Use 2 or more slots, or put independent work (another operand's MFMA, the softmax) between the commit and the
  wait.
- Read `decode_latency.md` before you stage data that the kernel reads once.

## 4. Ragged tiles
Direct copies need in-bounds addresses. Clamp the source rows of the last tile, and mask those rows at the store.

## Differential check
Keep a plain `tl.load` version of the kernel for one config. Compare its output with the TLX version case by case.
Read the per-case SNR, not only the aggregate.
