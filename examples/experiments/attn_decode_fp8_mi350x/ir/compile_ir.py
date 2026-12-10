"""CPU-only compile of the attention-decode winners for gfx950; writes TTGIR and AMDGCN."""
import importlib.util, os, sys, dataclasses, traceback
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

TARGET = GPUTarget("hip", "gfx950", 64)
PTR = {"bf16": "*bf16", "fp8": "*fp8e4nv", "i64": "*i64", "i32": "*i32", "f32": "*fp32", "f16": "*fp16"}

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def compile_one(fn, ptrs, consts, opts, out):
    params = fn.arg_names
    sig, cons, attrs = {}, {}, {}
    for i, p in enumerate(params):
        if p in ptrs:
            sig[p] = PTR[ptrs[p]]; attrs[(i,)] = [["tt.divisibility", 16]]
        else:
            sig[p] = "constexpr"; cons[(i,)] = consts[p]
    src = ASTSource(fn=fn, signature=sig, constexprs=cons, attrs=attrs)
    from triton.backends.amd.compiler import HIPOptions
    fields = {f.name for f in dataclasses.fields(HIPOptions)}
    used = {k: v for k, v in opts.items() if k in fields}
    dropped = sorted(set(opts) - fields)
    k = triton.compile(src, target=TARGET, options=used)
    for ext in ("ttgir", "amdgcn"):
        open(f"{out}.{ext}", "w").write(k.asm[ext])
    print("OK", out, "dropped options:", dropped, "shared:", k.metadata.shared)

tri = load("triton_best.py", "triton_best"); tlx = load("tlx_best.py", "tlx_best")  # see README: stub the sglang imports first
P = 65536
jobs = [
 ("triton_full_partials", tri._verify_partials,
  dict(Q="bf16", K="fp8", V="fp8", Lengths="i64", Pages="i32", KScale="f32", Partial="bf16", Lse="f32"),
  dict(PAGE_STRIDE=2048, TABLE_STRIDE=P, WINDOW_SIZE=0, SPLITS=128, BLOCK_N=128, WARPS=4, ROWS=1, GROUPS=2, POOL_U32=True, BLOCK_M=64),
  dict(num_warps=4, num_stages=2, matrix_instr_nonkdim=16, waves_per_eu=3, enable_sched_group_barrier_scheduler=True)),
 ("triton_full_reduce", tri._verify_reduce,
  dict(Partial="bf16", Lse="f32", Lengths="i64", VScale="f32", Gate="bf16", Out="bf16"),
  dict(GATE_STRIDE=2304, WINDOW_SIZE=0, BLOCK_N=128, SPLITS=128, BLOCK_SPLITS=128, ROWS=1), dict(num_warps=1)),
 ("triton_swa_partials", tri._verify_partials,
  dict(Q="bf16", K="fp8", V="fp8", Lengths="i64", Pages="i32", KScale="f32", Partial="bf16", Lse="f32"),
  dict(PAGE_STRIDE=2048, TABLE_STRIDE=P, WINDOW_SIZE=2047, SPLITS=32, BLOCK_N=64, WARPS=1, ROWS=16, GROUPS=2, POOL_U32=True, BLOCK_M=16),
  dict(num_warps=1, num_stages=1, matrix_instr_nonkdim=16, waves_per_eu=0, enable_sched_group_barrier_scheduler=False)),
 ("triton_swa_reduce", tri._verify_reduce,
  dict(Partial="bf16", Lse="f32", Lengths="i64", VScale="f32", Gate="bf16", Out="bf16"),
  dict(GATE_STRIDE=2304, WINDOW_SIZE=2047, BLOCK_N=64, SPLITS=32, BLOCK_SPLITS=32, ROWS=16), dict(num_warps=1)),
 ("tlx_full_partials", tlx._verify_partials,
  dict(Q="bf16", K="fp8", V="fp8", Lengths="i64", Pages="i32", KScale="f32", Partial="bf16", Stats="f32"),
  dict(TABLE_STRIDE=P, WINDOW=0, SPLITS=200, KEY_TILE=128, WARPS=2, Q_ROWS=64, OFFSET_U32=True, FP8_QK=False),
  dict(num_warps=2, num_stages=1, matrix_instr_nonkdim=16)),
 ("tlx_full_merge", tlx._verify_merge,
  dict(Partial="bf16", Stats="f32", Gate="bf16", VScale="f32", Out="bf16"),
  dict(GATE_STRIDE=2304, WINDOW=0, SPLITS=200), dict(num_warps=4)),
 ("tlx_swa_partials", tlx._verify_partials,
  dict(Q="bf16", K="fp8", V="fp8", Lengths="i64", Pages="i32", KScale="f32", Partial="f32", Stats="f32"),
  dict(TABLE_STRIDE=P, WINDOW=2047, SPLITS=32, KEY_TILE=64, WARPS=1, Q_ROWS=16, OFFSET_U32=False, FP8_QK=False),
  dict(num_warps=1, num_stages=1, matrix_instr_nonkdim=16)),
 ("tlx_swa_merge", tlx._verify_merge,
  dict(Partial="f32", Stats="f32", Gate="bf16", VScale="f32", Out="bf16"),
  dict(GATE_STRIDE=2304, WINDOW=2047, SPLITS=32), dict(num_warps=1)),
]
os.makedirs("ir", exist_ok=True)
for name, fn, ptrs, consts, opts in jobs:
    try:
        compile_one(fn, ptrs, consts, opts, f"ir/{name}")
    except Exception:
        print("FAIL", name); traceback.print_exc(limit=3)
