"""Character-level dataset and random-window batcher.

The batcher samples ``batch_size`` random windows of length ``max_seq_len`` from
the corpus and builds the shifted ``(x, y)`` next-token pairs.  Because JAX needs
uniformly shaped batches, a boolean ``mask`` records how much of each window is
"real" (the rest is padding to be ignored by the loss).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

__all__ = ["CharDataset"]


class CharDataset:
    """A tiny character vocabulary over a UTF-8 text file.

    Characters are sorted before being assigned ids so that the vocabulary (and
    therefore token ids and checkpoints) is deterministic across runs.
    """

    def __init__(self, path: str):
        self.path = path
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        if not text:
            raise ValueError(f"{path} is empty")

        chars = sorted(set(text))
        self.vocab = {i: c for i, c in enumerate(chars)}
        self.inv_vocab = {c: i for i, c in self.vocab.items()}
        self.data = jnp.array([self.inv_vocab[c] for c in text], dtype=jnp.int32)

    def __len__(self) -> int:
        return int(self.data.shape[0])

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> np.ndarray:
        return np.array([self.inv_vocab[c] for c in text], dtype=np.int32)

    def decode(self, ids) -> str:
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        return "".join(self.vocab[int(i)] for i in ids)

    def make_batch(self, key, *, batch_size: int, max_seq_len: int):
        """Sample ``(x, y, mask)`` each of shape ``(batch_size, max_seq_len)``."""
        length = self.data.shape[0]
        if max_seq_len + 1 >= length:
            raise ValueError(
                f"max_seq_len={max_seq_len} is too large for a corpus of {length} tokens"
            )

        key, start_key, mask_key = jax.random.split(key, 3)
        starts = jax.random.randint(start_key, (batch_size,), 0, length - max_seq_len - 1)

        def get_window(start):
            x = lax.dynamic_slice(self.data, (start,), (max_seq_len,))
            y = lax.dynamic_slice(self.data, (start + 1,), (max_seq_len,))
            return x, y

        x, y = jax.vmap(get_window)(starts)

        prefix_len = jax.random.randint(mask_key, (batch_size,), 1, max_seq_len + 1)
        mask = jnp.arange(max_seq_len)[None, :] < prefix_len[:, None]
        return x, y, mask
