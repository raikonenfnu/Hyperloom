---
title: Per-case dispatch — one kernel strategy per case class behind one entry
kind: skill
gens: [gfx950, gfx1250]
regimes: [prefill, decode]
status: experimental
updated: 2026-12-10
sources:
  - https://github.com/raikonenfnu/Hyperloom/issues/4
---

# Per-case dispatch

The scored cases of one operator can fall into classes that need different kernels. An example is full attention
and sliding-window attention. One kernel design that serves every class often loses on some of them. Write one
kernel strategy per class, and select it in the public entry.

## Evidence (attention decode, FP8 KV, MI350X, issue #4)
| Case | Incumbent (us) | Best kernel (us) | Best design |
|---|---:|---:|---|
| `full_b1` | 24.153 | 11.098 | light: direct loads, layout pin (Triton backend) |
| `full_b2` | 25.895 | 14.453 | light (Triton backend) |
| `swa_b1` | 9.330 | 5.553 | heavy: overlapped LDS copy, edge-only masks (TLX) |
| `swa_b2` | 9.700 | 5.950 | heavy (TLX) |

The best design per class gives a mean speedup of about 1.82x. That is more than either single kernel: 1.745x for
the Triton-backend kernel and 1.607x for the TLX kernel. This is an estimate from the measured per-case times. No
one ran the combined kernel.

## Pattern
```python
def paged_attention(query, key_cache, value_cache, ..., sliding_window: int, ...):
    # The class comes from host-known arguments. The entry reads no device value, so a graph can capture it.
    if sliding_window > 0:
        return _sliding_window_attention(query, key_cache, value_cache, ...)  # heavy pattern
    return _full_attention(query, key_cache, value_cache, ...)  # light pattern


def _full_attention(...):
    ...
    _full_partials[grid](..., num_warps=4, waves_per_eu=3)  # direct loads, kWidth pin


def _sliding_window_attention(...):
    ...
    _window_partials[grid](..., num_warps=1)  # async V copy overlaps QK, edge masks
```

## Rules
1. Classify with host-known arguments only: shape, window size, dtype, a batch bucket. Do not read a device tensor
   to choose a class.
2. Give each class its own kernel, config and launch options. Share helpers, not the schedule.
3. Keep each class guarded. A case outside every class goes to the fallback.
4. Read the per-case times, not only the mean speedup. One class can improve while another one gets slower.
5. In the `tlx` backend, a class can use a TLX kernel or a plain `@triton.jit` kernel. Both pass the scored-path rule.
