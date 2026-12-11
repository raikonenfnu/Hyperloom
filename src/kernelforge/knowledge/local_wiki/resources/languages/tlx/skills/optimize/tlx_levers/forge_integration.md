---
title: Authoring TLX inside a forge-loop campaign — probe, change shape, version traps
kind: skill
gens: [gfx950, gfx1250]
dtypes: [both]
regimes: [both]
status: experimental
updated: 2026-12-09
sources:
  - https://github.com/facebookexperimental/triton/blob/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/README.md
  - https://pypi.org/project/triton-utlx/
---

# TLX inside a forge campaign

Read this before your first edit.

## 1. Probe
TLX comes from one of two builds:
- fbtriton, a Triton fork. It replaces `triton` and includes `triton.tlx.ops`.
- uTLX (`triton-utlx`), a plugin for upstream Triton. It loads into a Triton build with
  `TRITON_EXT_ENABLED`. It does not include `triton.tlx.ops`.

Run this probe before you write code:
```bash
python - <<'PY'
import triton
import triton.language.extra.tlx as tlx
print("triton", triton.__version__)
names = sorted(n for n in dir(tlx) if not n.startswith("_"))
print(len(names), "tlx names")
need = ["local_alloc", "async_load", "async_load_commit_group", "async_load_wait_group",
        "buffer_load_to_local", "warp_pipeline_stage", "amd_sched_barrier", "local_reinterpret"]
print("missing:", [n for n in need if n not in names])
try:
    import triton.tlx.ops  # noqa: F401
    print("tlx.ops: present")
except ImportError:
    print("tlx.ops: absent")
PY
pip list 2>/dev/null | grep -iE "^(triton|fbtriton|triton-utlx) "
```
Then compile and run one small TLX kernel on the GPU. An import can pass while the compiler plugin fails.

## 2. Change shape
- Put the TLX kernel in the same tracked file as the code it replaces. A KEEP does not commit a new file
  unless the campaign names it with `--commit-new-path`.
- Keep the public entry signature. The driver and the harness are protected.
- Select the TLX path at dispatch with a guard on shape, dtype and arch. Keep the incumbent as the
  fallback. A consumer can call shapes that the benchmark does not use.
- Do not import the reference kernel from `triton.tlx.ops` at runtime. Copy the code into the file.

## 3. Measurement hygiene
- The benchmark runs under HIP graph capture. Do not read a device value on the host. Do not allocate
  on the host path inside the timed step. Allocate workspaces once.
- Set `TRITON_ENABLE_LLIR_SCHED`, `TRITON_ENABLE_AMDGCN_AS` or `TRITON_PLUGIN_PATHS` in the kernel module
  if the candidate needs them. A value that you export only in your shell is not in the canonical run.
- Compile cost. A TLX kernel compiles slower than a plain Triton kernel, and every edit to the kernel source
  changes its cache key. Pin one config for each case while you port. Use the config that the reference
  kernel picks for that shape (its `pick_config` or heuristic function). Add `@triton.autotune` or a sweep
  only after the port is correct, and keep its config list short.
- Do not set `TRITON_CACHE_DIR` in the kernel module. The forge harness reserves it, and Triton's default
  cache already persists between iterations.
- A high aggregate SNR does not prove correctness. A wrong wait count or a wrong scale byte order can fail
  one case only. Read the per-case results.

## 4. Version traps
- A reference kernel at a newer fbtriton revision can use a name that an older uTLX build does not
  export. Examples: `warp_pipeline_stage(scope="intra_wave")`, `amd_scheduled_mfma`, `amd_sched_group_barrier`,
  `amd_scaled_upcast_fp4` and `amd_concat` are not in the run-image uTLX. Probe each name.
- A uTLX wheel must match the Triton build it loads into. A mismatch can stop the process with no error
  message. If a kernel run prints nothing and exits, test the plugin with a minimal kernel.
- Clear the Triton cache (`rm -rf ~/.triton/cache`) after you change the TLX build.
