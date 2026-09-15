"""The KV-cache equivalence test: incremental decoding must match the full pass."""

import jax
import jax.numpy as jnp
import numpy as np

from src.charformer import compute_rope_factors, forward, init_params
from src.kv_cache import decode_step, generate, init_cache


def test_kv_cache_matches_full_forward(tiny_config):
    params = init_params(jax.random.key(0), tiny_config)
    sin, cos = compute_rope_factors(tiny_config)

    seq_len = tiny_config.max_seq_len - 1
    tokens = jax.random.randint(jax.random.key(2), (1, seq_len), 0, tiny_config.vocab_size)
    mask = jnp.ones((1, seq_len), dtype=bool)

    # Full-sequence reference.
    full_logits = forward(params, tokens, mask, sin, cos, tiny_config)

    # Incremental decode, one token at a time.
    cache = init_cache(tiny_config, batch_size=1)
    step_logits = []
    for t in range(seq_len):
        logits, cache = decode_step(params, tokens[:, t : t + 1], cache, sin, cos, tiny_config)
        step_logits.append(logits)
    incremental_logits = jnp.concatenate(step_logits, axis=1)

    np.testing.assert_allclose(full_logits, incremental_logits, atol=1e-4, rtol=1e-4)


def test_cache_pos_advances(tiny_config):
    params = init_params(jax.random.key(0), tiny_config)
    sin, cos = compute_rope_factors(tiny_config)
    cache = init_cache(tiny_config, batch_size=1)

    for t in range(3):
        _, cache = decode_step(
            params, jnp.zeros((1, 1), dtype=jnp.int32), cache, sin, cos, tiny_config
        )
        assert int(cache["pos"]) == t + 1


def test_generate_shapes_and_agreement(tiny_config):
    params = init_params(jax.random.key(0), tiny_config)
    prompt = jnp.zeros((1, 4), dtype=jnp.int32)

    tokens, _ = generate(params, prompt, config=tiny_config, max_new_tokens=5, temperature=0.0)
    assert tokens.shape == (1, 9)

    # Greedy decoding must be deterministic.
    tokens2, _ = generate(params, prompt, config=tiny_config, max_new_tokens=5, temperature=0.0)
    np.testing.assert_array_equal(np.asarray(tokens), np.asarray(tokens2))
