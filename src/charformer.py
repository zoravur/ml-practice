"""From-scratch, GPT-2 style character-level transformer in pure JAX.

This module is the canonical, importable implementation that used to live
entirely inside the ``char-xformer`` notebooks.  It defines

* the model :class:`TransformerConfig` (a plain dataclass),
* the parameter tree (:func:`init_params`) and a counter for it,
* the forward pass (RoPE + causal multi-head attention + pre-LN blocks +
  weight-tied embeddings),
* the masked language-modelling :func:`masked_loss`.

Incremental decoding with a KV cache lives in :mod:`kv_cache`; data loading in
:mod:`data`; training in :mod:`train`; sampling in :mod:`sample`.

Design note: every function takes the :class:`TransformerConfig` as an explicit
argument.  It is a *Python* value, so it must be captured in a closure (or
marked ``static_argnames``) rather than passed as a traced ``jax.jit`` argument.
The jitted wrappers in the other modules follow that rule.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

__all__ = [
    "TransformerConfig",
    "init_params",
    "count_params",
    "compute_rope_factors",
    "rope",
    "layernorm",
    "feedforward",
    "attention",
    "forward",
    "masked_loss",
]


@dataclass(frozen=True)
class TransformerConfig:
    """Hyper-parameters for the character transformer.

    Using ``frozen=True`` makes the config hashable so it can safely be used as
    a ``jax.jit`` static argument or closed over by a jitted function.
    """

    vocab_size: int
    d_model: int = 256
    n_heads: int = 8
    #: Hidden width of the feed-forward network.  NOTE: this is kept at 4 to
    #: reproduce the model that produced the published samples; upstream GPT-2
    #: would use ``4 * d_model`` here.  It is the *width*, not a multiplier.
    d_ff: int = 4
    max_seq_len: int = 1024
    num_blocks: int = 8
    rope_base: float = 10_000.0
    #: Compute dtype used inside the forward pass (the parameters themselves
    #: are always stored in float32 so the optimizer stays well-conditioned).
    dtype: object = jnp.float32

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.d_head % 2 != 0:
            raise ValueError("d_head must be even for RoPE")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads


def init_params(key, config: TransformerConfig):
    """Initialise the parameter tree (float32) for ``config``.

    Parameters are returned as a nested dict::

        {
          "We": (vocab_size, d_model),               # tied embedding / unembed
          "blocks": [ {ln1, ln2, attn, ffn} * n ],
          "final_ln": {gamma, beta},
        }
    """
    d_model = config.d_model
    key, sub = jax.random.split(key)
    We = jax.random.normal(sub, (config.vocab_size, d_model)) / jnp.sqrt(d_model)

    def make_block(key):
        key, sub = jax.random.split(key)
        Wq = jax.random.normal(sub, (d_model, d_model)) / jnp.sqrt(d_model)
        key, sub = jax.random.split(key)
        Wk = jax.random.normal(sub, (d_model, d_model)) / jnp.sqrt(d_model)
        key, sub = jax.random.split(key)
        Wv = jax.random.normal(sub, (d_model, d_model)) / jnp.sqrt(d_model)
        key, sub = jax.random.split(key)
        Wo = jax.random.normal(sub, (d_model, d_model)) / jnp.sqrt(d_model)

        key, sub = jax.random.split(key)
        W1 = jax.random.normal(sub, (d_model, config.d_ff)) / jnp.sqrt(d_model)
        b1 = jnp.zeros((config.d_ff,))
        key, sub = jax.random.split(key)
        W2 = jax.random.normal(sub, (config.d_ff, d_model)) / jnp.sqrt(config.d_ff)
        b2 = jnp.zeros((d_model,))

        return dict(
            ln1=dict(gamma=jnp.ones(d_model), beta=jnp.zeros(d_model)),
            ln2=dict(gamma=jnp.ones(d_model), beta=jnp.zeros(d_model)),
            attn=dict(Wq=Wq, Wk=Wk, Wv=Wv, Wo=Wo),
            ffn=dict(W1=W1, b1=b1, W2=W2, b2=b2),
        )

    blocks = [make_block(k) for k in jax.random.split(key, config.num_blocks)]
    final_ln = dict(gamma=jnp.ones(d_model), beta=jnp.zeros(d_model))
    return dict(We=We, blocks=blocks, final_ln=final_ln)


def count_params(params) -> int:
    """Total number of scalar parameters in a parameter tree."""
    return int(sum(leaf.size for leaf in jax.tree_util.tree_leaves(params)))


def _cast(tree, dtype):
    return jax.tree_util.tree_map(lambda x: x.astype(dtype), tree)


def compute_rope_factors(config: TransformerConfig):
    """Precompute RoPE sin/cos tables of shape ``(1, 1, max_seq_len, d_head//2)``."""
    half = config.d_head // 2
    freqs = 1.0 / (config.rope_base ** (jnp.arange(0, half) / half))
    positions = jnp.arange(config.max_seq_len)
    angles = positions[:, None] * freqs[None, :]
    return jnp.sin(angles)[None, None], jnp.cos(angles)[None, None]


def rope(x, sin, cos):
    """Rotary position embedding applied to the last axis of ``x``.

    ``sin``/``cos`` broadcast against ``x`` along the sequence axis.
    """
    half = x.shape[-1] // 2
    fst, snd = x[..., :half], x[..., half:]
    return jnp.concatenate([fst * cos - snd * sin, fst * sin + snd * cos], axis=-1)


def layernorm(params, x, eps: float = 1e-5, dtype=None):
    """Layer norm computed in float32, optionally cast back to ``dtype``."""
    x32 = x.astype(jnp.float32)
    mean = jnp.mean(x32, axis=-1, keepdims=True)
    var = jnp.var(x32, axis=-1, keepdims=True)
    y = params["gamma"] * ((x32 - mean) / jnp.sqrt(var + eps)) + params["beta"]
    return y if dtype is None else y.astype(dtype)


def feedforward(params, x):
    return jax.nn.gelu(x @ params["W1"] + params["b1"]) @ params["W2"] + params["b2"]


def _split_heads(mat, n_heads):
    b, seq, d_model = mat.shape
    return mat.reshape(b, seq, n_heads, d_model // n_heads).transpose(0, 2, 1, 3)


def attention(params, x, mask, sin, cos, config: TransformerConfig):
    """Causal multi-head self-attention with RoPE.

    ``mask`` is a boolean padding mask of shape ``(batch, seq)``; a position is
    attended to only if it is both causal (``j <= i``) and unmasked.
    """
    n_heads, d_head = config.n_heads, config.d_head
    b, seq, _ = x.shape

    q = _split_heads(x @ params["Wq"], n_heads)
    k = _split_heads(x @ params["Wk"], n_heads)
    v = _split_heads(x @ params["Wv"], n_heads)

    sin = sin[:, :, :seq, :]
    cos = cos[:, :, :seq, :]
    q, k = rope(q, sin, cos), rope(k, sin, cos)

    scores = (q @ jnp.swapaxes(k, -1, -2)) / jnp.sqrt(d_head)
    causal = jnp.tril(jnp.ones((seq, seq), dtype=bool))
    allowed = causal & mask[:, None, None, :]
    scores = jnp.where(allowed, scores, -jnp.inf)

    scores32 = scores.astype(jnp.float32)
    scores32 = scores32 - jnp.max(scores32, axis=-1, keepdims=True)
    probs = jax.nn.softmax(scores32, axis=-1).astype(config.dtype)

    out = probs @ v
    out = out.transpose(0, 2, 1, 3).reshape(b, seq, config.d_model)
    return out @ params["Wo"]


def forward(params, tokens, mask, sin, cos, config: TransformerConfig):
    """Full-sequence forward pass returning logits of shape ``(batch, seq, vocab)``."""
    params = _cast(params, config.dtype)
    dtype = config.dtype

    x = params["We"][tokens]
    for block in params["blocks"]:
        x = x + attention(
            block["attn"], layernorm(block["ln1"], x, dtype=dtype), mask, sin, cos, config
        )
        x = x + feedforward(block["ffn"], layernorm(block["ln2"], x, dtype=dtype))

    x = layernorm(params["final_ln"], x, dtype=dtype)
    return x @ params["We"].T  # weight tying: unembed is the embedding transpose


def masked_loss(params, tokens, targets, mask, sin, cos, config: TransformerConfig):
    """Masked next-token cross-entropy (mean over unmasked positions)."""
    logits = forward(params, tokens, mask, sin, cos, config).astype(jnp.float32)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    nll = -jnp.take_along_axis(log_probs, targets[..., None], axis=-1).squeeze(-1)
    return (nll * mask).sum() / mask.sum()
