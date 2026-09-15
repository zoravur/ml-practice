"""Incremental (single-token) decoding with a key/value cache.

The cache stores the keys and values of every layer so that generating token
``t`` only requires a forward pass over the *new* token instead of the whole
prefix.  :func:`decode_step` is the cached analogue of
:func:`charformer.forward` and is verified to be numerically equivalent to it
by ``tests/test_kv_cache.py``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from .charformer import (
    TransformerConfig,
    _cast,
    feedforward,
    layernorm,
    rope,
)

__all__ = ["init_cache", "decode_step", "prefill", "generate"]


def init_cache(config: TransformerConfig, batch_size: int = 1):
    """Allocate an empty cache.

    The cache is a dict with ``"K"``/``"V"`` of shape
    ``(num_blocks, batch, n_heads, max_seq_len, d_head)`` and a scalar ``"pos"``
    cursor pointing at the next slot to write.
    """
    shape = (
        config.num_blocks,
        batch_size,
        config.n_heads,
        config.max_seq_len,
        config.d_head,
    )
    return dict(
        K=jnp.zeros(shape, dtype=config.dtype),
        V=jnp.zeros(shape, dtype=config.dtype),
        pos=jnp.array(0, dtype=jnp.int32),
    )


def _split_heads(mat, n_heads):
    b, seq, d_model = mat.shape
    return mat.reshape(b, seq, n_heads, d_model // n_heads).transpose(0, 2, 1, 3)


def decode_step(params, tokens, cache, sin, cos, config: TransformerConfig):
    """Forward one new token (``tokens`` has shape ``(batch, 1)``).

    Returns ``(logits, new_cache)`` where ``logits`` has shape
    ``(batch, 1, vocab)`` and models the distribution for the *next* token.
    """
    if tokens.shape[1] != 1:
        raise ValueError("decode_step expects exactly one token per batch element")

    params = _cast(params, config.dtype)
    dtype = config.dtype
    n_heads, d_head, d_model = config.n_heads, config.d_head, config.d_model

    pos = cache["pos"]
    new_k, new_v = cache["K"], cache["V"]

    x = params["We"][tokens]
    for i, block in enumerate(params["blocks"]):
        x_ln = layernorm(block["ln1"], x, dtype=dtype)

        q = _split_heads(x_ln @ block["attn"]["Wq"], n_heads)
        k = _split_heads(x_ln @ block["attn"]["Wk"], n_heads)
        v = _split_heads(x_ln @ block["attn"]["Wv"], n_heads)

        # RoPE for the current absolute position only.
        sin_pos = sin[:, :, pos, :][:, :, None, :]
        cos_pos = cos[:, :, pos, :][:, :, None, :]
        q, k = rope(q, sin_pos, cos_pos), rope(k, sin_pos, cos_pos)

        k = k.astype(dtype)
        v = v.astype(dtype)
        new_k_i = lax.dynamic_update_slice(new_k[i], k, (0, 0, pos, 0))
        new_v_i = lax.dynamic_update_slice(new_v[i], v, (0, 0, pos, 0))
        new_k = new_k.at[i].set(new_k_i)
        new_v = new_v.at[i].set(new_v_i)

        # Attend to every cached position up to and including the current one.
        scores = (q @ jnp.swapaxes(new_k_i, -1, -2)) / jnp.sqrt(d_head)
        allowed = jnp.arange(config.max_seq_len)[None, None, None, :] <= pos
        scores = jnp.where(allowed, scores, -jnp.inf)

        scores32 = scores.astype(jnp.float32)
        scores32 = scores32 - jnp.max(scores32, axis=-1, keepdims=True)
        probs = jax.nn.softmax(scores32, axis=-1).astype(dtype)

        attn_out = probs @ new_v_i
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(tokens.shape[0], 1, d_model)
        x = x + attn_out @ block["attn"]["Wo"]
        x = x + feedforward(block["ffn"], layernorm(block["ln2"], x, dtype=dtype))

    x = layernorm(params["final_ln"], x, dtype=dtype)
    logits = x @ params["We"].T
    return logits, dict(K=new_k, V=new_v, pos=pos + jnp.array(1, dtype=jnp.int32))


def prefill(params, prompt_tokens, cache, sin, cos, config: TransformerConfig):
    """Run every prompt token through the cache and return the last logits.

    ``prompt_tokens`` has shape ``(batch, seq)``.  Returns ``(logits, cache)``
    where ``logits`` is ``(batch, vocab)`` for the position *after* the prompt.
    """
    logits = None
    for t in range(prompt_tokens.shape[1]):
        logits, cache = decode_step(params, prompt_tokens[:, t : t + 1], cache, sin, cos, config)
    return logits[:, -1], cache


def generate(
    params,
    prompt_tokens,
    *,
    config: TransformerConfig,
    max_new_tokens: int = 100,
    temperature: float = 0.0,
    key=None,
):
    """Autoregressively generate ``max_new_tokens`` tokens with the KV cache.

    ``temperature == 0`` selects greedy decoding.  Returns ``(all_tokens, logits)``
    where ``all_tokens`` is ``(batch, seq + max_new_tokens)``.
    """
    from .charformer import compute_rope_factors

    sin, cos = compute_rope_factors(config)
    cache = init_cache(config, batch_size=prompt_tokens.shape[0])
    logits, cache = prefill(params, prompt_tokens, cache, sin, cos, config)

    tokens = prompt_tokens
    if key is None:
        key = jax.random.key(0)
    for _ in range(max_new_tokens):
        if temperature == 0.0:
            next_tok = jnp.argmax(logits, axis=-1)
        else:
            key, sub = jax.random.split(key)
            next_tok = jax.random.categorical(sub, logits / temperature, axis=-1)
        tokens = jnp.concatenate([tokens, next_tok[:, None]], axis=1)
        logits, cache = decode_step(params, tokens[:, -1:], cache, sin, cos, config)
        logits = logits[:, -1]  # (batch, vocab) for the next step
    return tokens, logits
