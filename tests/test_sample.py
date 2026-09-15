"""Tests for the sampling helpers (cached vs. uncached generation)."""

import jax
import jax.numpy as jnp
import numpy as np

from src.charformer import init_params
from src.kv_cache import generate
from src.sample import generate_nocache


def test_nocache_matches_cache_greedy(tiny_config):
    """Greedy decoding must give identical tokens with and without the cache."""
    params = init_params(jax.random.key(0), tiny_config)
    prompt = jnp.zeros((1, 4), dtype=jnp.int32)

    cached, _ = generate(params, prompt, config=tiny_config, max_new_tokens=6, temperature=0.0)
    uncached, _ = generate_nocache(
        params, prompt, config=tiny_config, max_new_tokens=6, temperature=0.0
    )

    assert cached.shape == uncached.shape == (1, 10)
    np.testing.assert_array_equal(np.asarray(cached), np.asarray(uncached))


def test_temperature_sampling_is_deterministic(tiny_config):
    """With a fixed key, temperature sampling is reproducible (and doesn't crash)."""
    params = init_params(jax.random.key(0), tiny_config)
    prompt = jnp.zeros((1, 4), dtype=jnp.int32)

    first, _ = generate(
        params,
        prompt,
        config=tiny_config,
        max_new_tokens=6,
        temperature=0.8,
        key=jax.random.key(1),
    )
    second, _ = generate(
        params,
        prompt,
        config=tiny_config,
        max_new_tokens=6,
        temperature=0.8,
        key=jax.random.key(1),
    )

    assert first.shape == (1, 10)
    np.testing.assert_array_equal(np.asarray(first), np.asarray(second))


def test_nocache_temperature_sampling_runs(tiny_config):
    params = init_params(jax.random.key(0), tiny_config)
    prompt = jnp.zeros((1, 4), dtype=jnp.int32)

    tokens, _ = generate_nocache(
        params,
        prompt,
        config=tiny_config,
        max_new_tokens=4,
        temperature=1.0,
        key=jax.random.key(2),
    )
    assert tokens.shape == (1, 8)
