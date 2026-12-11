---
title: TLX on AMD Instinct knowledge map — index, file roles, problem routing and pinned sources
kind: index
scope: languages/tlx
updated: 2026-12-11
---

# TLX on AMD — knowledge map

This file is the entry index for `languages/tlx/`. Load it whole. It gives the scope, the reading order,
the files to read for each task, the role of each file, and the pinned sources.

## What this knowledge base is
How to author, port and tune TLX kernels on AMD Instinct gfx950 (CDNA4, MI350X and MI355X), with notes for
gfx1250. TLX (Triton Low-level Extensions) adds `triton.language.extra.tlx` to Triton. A TLX kernel is a
`@triton.jit` kernel. It uses the same compiler, the same JIT cache and the same AMDGCN dump as Triton. TLX
gives the kernel explicit control of LDS buffers, async copies, wait groups, warp-pipeline stages and
scheduling barriers.

This folder holds only what TLX adds. The Triton lowering, the ISA check and the hardware facts are in
`languages/triton/` and `hardware/`.

## Reading order
1. `skills/optimize/tlx_levers/reference_kernels.md` — the tuned TLX kernels for your operator, and the
   operator card to read next. Read this first. A port of a reference kernel is the fastest route to the
   target.
2. `operators/<operator>/tlx.md` — the contract, config rule, port steps and pitfalls for one operator.
3. `skills/optimize/tlx_levers/port_recipe.md` — the port steps for every operator, and the scored-path rule.
4. `skills/optimize/tlx_levers/forge_integration.md` — the toolchain probe, the change shape that a KEEP can
   carry, the compile-cost rule and the version traps. Read it before your first edit.
5. `API_docs/programming_model.md` — the TLX surface on AMD.
6. `API_docs/language_api.md` and `API_docs/kernel_authoring_guide.md` — every `tlx` name in the run image, and
   the steps to write a gfx950 kernel. Read them before you write or change TLX code.
7. `API_docs/amd_targets.md` — gfx950 facts that TLX kernels use, and the gfx1250 differences.
8. `skills/optimize/tlx_levers/overview.md` — when TLX is the correct tool, and the step order.

## Golden rules
- Start from the reference kernel for the operator. Do not start from an empty file.
- Copy the reference code into the tracked kernel file. Do not import it at runtime.
- Probe the installed TLX names before you use a name. A Triton plugin build and a fork build can differ.
- A wavefront has 64 lanes on gfx950 and 32 lanes on gfx1250.
- On CDNA, overlap comes from async copies plus `tlx.warp_pipeline_stage`. Warp specialization,
  mbarriers, TMA and TMEM are NVIDIA paths.
- Measure each change alone. Check correctness after each change.

## Problem -> files -> order
Paths are relative to this folder.

| Task or symptom | Read in this order |
|---|---|
| Any operator with a reference kernel (GEMM, MoE, paged attention, router GEMM) | `skills/optimize/tlx_levers/reference_kernels.md` -> `operators/<operator>/tlx.md` -> `skills/optimize/tlx_levers/port_recipe.md` -> `skills/optimize/tlx_levers/forge_integration.md` |
| Decode, verify, or any kernel that reads its data once | `skills/optimize/tlx_levers/decode_latency.md` |
| Scored cases of different classes (for example full and sliding-window attention) | `skills/optimize/tlx_levers/per_case_dispatch.md` |
| Each correctness check takes tens of seconds | `skills/optimize/tlx_levers/forge_integration.md` (§ Measurement hygiene, compile cost) |
| First edit inside a forge campaign | `skills/optimize/tlx_levers/forge_integration.md` |
| Import fails, a name is missing, or the plugin does not load | `skills/optimize/tlx_levers/forge_integration.md` (§ Probe, § Version traps) |
| Write a new TLX kernel, or find the call form of a `tlx` name | `API_docs/kernel_authoring_guide.md` -> `API_docs/language_api.md` -> `API_docs/examples/` |
| A `tlx` call fails to compile, or a name seems to have no effect | `API_docs/language_api.md` -> `API_docs/kernel_authoring_guide.md` (§ 11) |
| LDS buffers, async copies, wait groups | `API_docs/programming_model.md` -> `API_docs/examples/03-pipelined-gemm.py` |
| Which knob to sweep next, and in which order | `skills/optimize/tlx_levers/tlx_knob_space.md` -> `skills/optimize/tlx_levers/common_levers_in_tlx.md` |
| Warp-pipeline stages, scheduling barriers, s_setprio | `API_docs/programming_model.md` (§ Pipelines) -> `API_docs/amd_targets.md` |
| MXFP4 or MXFP8 weights, scaled MFMA | `API_docs/amd_targets.md` (§ Scaled MFMA and FP4 upcast) |
| Should I use TLX for this kernel? | `skills/optimize/tlx_levers/overview.md` |
| A TLX kernel is wrong on some cases, changes between runs, or loses its overlap | `skills/bottleneck/debug-tlx-kernel.md` |
| Time a TLX kernel, read its ISA patterns, capture a kernel trace, ATT trace or PMC counters | `skills/profile/profile-tlx-kernel.md` -> `../../common_methodology/profiling/measure_rocpc_workflow.md` |
| Read the ISA, register pressure, spills | `../triton/skills/optimize/triton_levers/triton_isa_check.md` |
| gfx1250 or MI450 | `API_docs/amd_targets.md` (§ gfx1250) |
| Bottleneck classification and roofline | `../../common_methodology/` |

## Folder structure and file roles
```
languages/tlx/
├── INDEX.md                              ← this map
├── API_docs/
│   ├── programming_model.md              # tlx module surface on AMD: buffers, async copy, waits, pipelines
│   ├── language_api.md                   # every tlx name in the run-image uTLX: call form, errors, gfx950 status
│   ├── kernel_authoring_guide.md         # gfx950 steps: LDS ring, wait rule, buffer loads, warp-pipeline stages, LDS budget, mistakes
│   ├── examples/                         # 01-04: tiled copy, MMA, pipelined GEMM, FP8 MMA (PASS on MI355X)
│   └── amd_targets.md                    # gfx950 facts for TLX kernels; gfx1250 differences
├── operators/<operator>/tlx.md           # one card per operator: contract, configs, port steps, pitfalls
├── skills/bottleneck/debug-tlx-kernel.md   # symptom -> cause: wait counts, buffer indices, single slots
├── skills/profile/profile-tlx-kernel.md    # timing, TLX ISA patterns, rocprofv3 kernel trace, ATT and PMC with the shared analyzers
└── skills/optimize/tlx_levers/
    ├── overview.md                       # when TLX is the correct tool; step order
    ├── reference_kernels.md              # tuned TLX kernels by operator, and the card for each
    ├── port_recipe.md                    # the port steps for every operator; the scored-path rule
    ├── decode_latency.md                 # when LDS staging loses: direct loads, layout pins, occupancy
    ├── per_case_dispatch.md              # one kernel strategy per case class behind one entry
    ├── tlx_knob_space.md                 # launch knobs and TLX knobs with explicit LDS buffers; sweep order
    ├── common_levers_in_tlx.md           # the TLX construct for each shared optimization lever
    └── forge_integration.md              # probe, change shape, compile cost, version traps
```

## Pinned sources
- fbtriton (TLX fork): https://github.com/facebookexperimental/triton at
  `7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4`. TLX source: `third_party/tlx/language/tlx/`. Ops:
  `third_party/tlx/ops/kernels/`. Tutorials: `third_party/tlx/tutorials/`.
- TLX documentation: https://facebookexperimental.github.io/triton/website/tlx.html
- uTLX plugin in the run image: https://github.com/triton-lang/triton-ext at
  `e02b02f56c2ae2d31fe59f73a133a131800e616b` ("[uTLX] Update for Triton 3.9"), on Triton
  https://github.com/triton-lang/triton release/3.9.x at `b7ddcf86c095de79527ba3098503e73158bb94bd` (v3.9.0).
  The package label is 3.8.0.post1, but it is not the PyPI wheel with that label.
- TLX.ops design notes: https://pytorch.org/blog/tlx-ops-bridging-kernel-research-and-real-world-performance/
