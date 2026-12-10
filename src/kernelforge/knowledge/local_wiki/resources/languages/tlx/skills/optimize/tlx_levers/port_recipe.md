---
title: Port a TLX ops reference kernel to a forge task — the shared recipe
kind: recipe
scope: languages/tlx
updated: 2026-12-09
sources:
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels
---

# Port a reference kernel to a forge task

Use this recipe for every operator card in `../../../operators/`. The card gives the operator-specific steps.
This file gives the steps that are the same for all operators.

## Before the first edit
1. Find the operator card for the task. Read its contract table. Compare it with the task's public entry:
   dtypes, layouts, scale formats, shapes and output dtype.
2. If one item in the contract does not match, write down the difference. Decide the adapter before you copy
   code: a layout view, a scale repack, or a small pre-pass kernel. An adapter inside the timed call counts
   toward the measured time.
3. Probe the installed TLX names (`forge_integration.md` § 1). Compare them with the names that the
   reference kernel calls. A plugin build can lack a name that the fork has.

## Port steps
1. Copy the reference kernel functions into the tracked kernel file. Copy the helpers that they call. Do not
   import the reference module at runtime.
2. Keep the public entry signature of the task. Call the ported kernel from that entry.
3. Add a guard for the shapes and dtypes that the port supports. Keep the incumbent call as the fallback for
   all other inputs.
4. Pin the config that the reference picks for each task shape. Call its `pick_config` (or the heuristic
   function that the card names) once on the host with the task shape, and hard-code the result for the
   first version.
5. Run correctness for every case. Then run the benchmark.
6. Change one knob per measurement after that. Use the knobs in the card's config section.
7. If two sessions in a row keep nothing, change a design constant of the reference, not only a tuning value: the
   slot count, the LDS layout (padding or swizzle), the tile split, or the store path. The card's lever table lists
   them. A port that keeps every design constant of the reference can stall at the reference's ceiling.

## The scored-path rule
The scored path is the code that the benchmark times for a supported shape. It must run only kernels in the
tracked kernel file. It must not call an incumbent kernel (aiter, FlyDSL, SGLang or vendor library ops).
Call the incumbent only in the guarded fallback, for shapes that the new kernel does not support.

## Checks that find most port errors
- Registers and waves per SIMD before and after each change (`decode_latency.md`). A port that drops to 1 wave
  must win on its own work per wave.
- Scale byte order and scale layout (natural, preshuffled or packed). A wrong order gives a plausible error,
  not a crash.
- FP8 dialect: OCP `e4m3fn` on gfx950 and gfx1250. FNUZ formats are gfx942 only.
- Wavefront width: 64 lanes on gfx950, 32 lanes on gfx1250. Do not copy a gfx1250 layout to gfx950.
- HIP graph capture: no host read of a device value inside the timed call.
