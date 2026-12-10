# TTGIR and AMDGCN of the attention-decode winners (gfx950)

These files come from a CPU-only compile of the kernels in `../triton_best.py` and `../tlx_best.py`. No GPU was used.
The compile ran in the SGLang ROCm image `v1.0.0-rocm10-mi35x-20261205` (Triton `3.9.0+gitb7ddcf86`, `triton-utlx`
3.8.0.post1) with `triton.compile` and the target `GPUTarget("hip", "gfx950", 64)`. `compile_ir.py` holds the
signatures, the constexprs, and the launch options. They are the values that each file's `verify_attention` passes for
one request (case `full_b1` or `swa_b1`).

| File prefix | Kernel | Case |
|---|---|---|
| `triton_full_partials` | Triton backend `_verify_partials` (`_verify_pv` inlined) | full attention |
| `triton_full_partials_nopin` | The same kernel with `_verify_pv` as a plain `tl.dot` (no TLX layout pin) | full attention |
| `triton_full_reduce`, `triton_swa_reduce` | Triton backend `_verify_reduce` | full, sliding |
| `triton_swa_partials` | Triton backend `_verify_partials` | sliding window |
| `tlx_full_partials`, `tlx_swa_partials` | TLX backend `_verify_partials` | full, sliding |
| `tlx_full_merge`, `tlx_swa_merge` | TLX backend `_verify_merge` | full, sliding |

To compile again, copy both kernel files next to `compile_ir.py`. Replace their three
`from sglang.kernels.ops.attention... import ...` lines with `name = None`, because those incumbent calls are only
fallbacks and the import needs a GPU environment. Then run `python3 compile_ir.py`. The published IR has all `loc(...)`
attributes and debug sections removed.
