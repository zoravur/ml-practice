"""Model presets and helpers for building :class:`TransformerConfig` objects."""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp

from .charformer import TransformerConfig

__all__ = ["shakespeare_config", "config_from_params"]


def shakespeare_config(
    vocab_size: int,
    *,
    dtype=jnp.bfloat16,
    max_seq_len: int = 1024,
    **overrides,
) -> TransformerConfig:
    """The 8-layer, 256-wide char transformer used for the TinyShakespeare run.

    ``overrides`` are forwarded to :func:`dataclasses.replace`, e.g.
    ``shakespeare_config(v, d_model=128)``.
    """
    config = TransformerConfig(
        vocab_size=vocab_size,
        d_model=256,
        n_heads=8,
        d_ff=4,
        max_seq_len=max_seq_len,
        num_blocks=8,
        dtype=dtype,
    )
    return replace(config, **overrides) if overrides else config


def config_from_params(
    params,
    *,
    n_heads: int,
    max_seq_len: int,
    dtype=jnp.float32,
) -> TransformerConfig:
    """Reconstruct a config from an initialised parameter tree.

    Everything except ``n_heads`` and ``max_seq_len`` (which are not recoverable
    from the parameter shapes) is inferred directly from the tree.
    """
    we = params["We"]
    block0 = params["blocks"][0]
    return TransformerConfig(
        vocab_size=we.shape[0],
        d_model=we.shape[1],
        n_heads=n_heads,
        d_ff=block0["ffn"]["W1"].shape[1],
        max_seq_len=max_seq_len,
        num_blocks=len(params["blocks"]),
        dtype=dtype,
    )
