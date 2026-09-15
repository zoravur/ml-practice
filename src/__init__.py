"""Importable building blocks for the character-level transformer (LLM) demo.

Modules
-------
* :mod:`src.charformer` -- config, parameters, forward pass, masked LM loss
* :mod:`src.kv_cache`   -- incremental decoding with a key/value cache
* :mod:`src.data`       -- character dataset + random-window batcher
* :mod:`src.train`      -- AdamW + warmup/cosine training loop and checkpoints
* :mod:`src.sample`     -- greedy / temperature sampling CLI
* :mod:`src.config`     -- model presets
"""

from .charformer import TransformerConfig, forward, init_params, masked_loss
from .kv_cache import decode_step, generate, init_cache

__all__ = [
    "TransformerConfig",
    "init_params",
    "forward",
    "masked_loss",
    "init_cache",
    "decode_step",
    "generate",
]
