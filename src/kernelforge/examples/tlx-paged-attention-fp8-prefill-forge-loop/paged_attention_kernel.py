# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""FP8-KV paged attention: the PyTorch v0 of the TLX paged-attention prefill example.

Q is packed ``(tokens, q_heads, D)``. Sequence ``b`` owns query rows ``cu_seqlens_q[b]:cu_seqlens_q[b + 1]``, which
are the last ``q_len`` of its ``context_lens[b]`` keys, and query row ``i`` sees keys ``j <= ctx - q_len + i``. The
KV cache is SGLang's page-major pool ``(blocks, page_size, kv_heads, D)`` in E4M3, with one FP32 dequant scale for
K and one for V. This is the contract of the TLX ops kernel ``paged_attn/gfx950_prefill.py``.

The v0 runs padded batched PyTorch math with no host read, so the graph harness can capture it.
"""

import torch


def paged_attention(
    query,
    key_cache,
    value_cache,
    k_scale,
    v_scale,
    cu_seqlens_q,
    context_lens,
    block_tables,
    max_seqlen_q: int,
    max_context_len: int,
    sm_scale: float,
) -> torch.Tensor:
    """Return the BF16 attention output, shaped like ``query``."""
    batch = context_lens.numel()
    total_q, q_heads, head_dim = query.shape
    page_size, kv_heads = key_cache.shape[1], key_cache.shape[2]
    group = q_heads // kv_heads
    max_pages = (max_context_len + page_size - 1) // page_size
    keys_len = max_pages * page_size
    device = query.device
    pages = block_tables[:, :max_pages].long()
    k = key_cache[pages].reshape(batch, keys_len, kv_heads, head_dim).float() * k_scale
    v = value_cache[pages].reshape(batch, keys_len, kv_heads, head_dim).float() * v_scale
    q_len = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
    rows = torch.arange(max_seqlen_q, device=device)
    q_idx = cu_seqlens_q[:-1, None] + rows[None, :]
    q_valid = rows[None, :] < q_len[:, None]
    q = query[q_idx.clamp(max=total_q - 1)].float().view(batch, max_seqlen_q, kv_heads, group, head_dim)
    scores = torch.einsum("bmhgd,bkhd->bhgmk", q, k) * sm_scale
    last_key = (context_lens - q_len)[:, None] + rows[None, :]
    key_pos = torch.arange(keys_len, device=device)[None, None, :]
    visible = (key_pos <= last_key[:, :, None]) & (key_pos < context_lens[:, None, None])
    scores = scores.masked_fill(~visible[:, None, None], float("-inf"))
    probs = torch.nan_to_num(scores.softmax(-1))
    out = torch.einsum("bhgmk,bkhd->bmhgd", probs, v).reshape(batch * max_seqlen_q, q_heads, head_dim)
    # Rows past a sequence's q_len go to one spare row, so the scatter has a static shape.
    target = torch.where(q_valid, q_idx, total_q).reshape(-1)
    padded = torch.empty(total_q + 1, q_heads, head_dim, device=device, dtype=query.dtype)
    padded.index_put_((target,), out.to(query.dtype))
    return padded[:total_q]
