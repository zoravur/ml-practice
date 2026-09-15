import jax.numpy as jnp
import pytest

from src.charformer import TransformerConfig


@pytest.fixture
def tiny_config():
    """A small, float32 config that keeps the tests fast on CPU."""
    return TransformerConfig(
        vocab_size=13,
        d_model=16,
        n_heads=4,
        d_ff=16,
        max_seq_len=16,
        num_blocks=2,
        dtype=jnp.float32,
    )
