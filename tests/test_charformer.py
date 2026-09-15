import jax
import jax.numpy as jnp
import numpy as np

from src.charformer import (
    compute_rope_factors,
    count_params,
    forward,
    init_params,
    masked_loss,
    rope,
)


def test_param_shapes(tiny_config):
    params = init_params(jax.random.key(0), tiny_config)
    d = tiny_config.d_model

    assert params["We"].shape == (tiny_config.vocab_size, d)
    assert len(params["blocks"]) == tiny_config.num_blocks

    block = params["blocks"][0]
    assert block["attn"]["Wq"].shape == (d, d)
    assert block["ffn"]["W1"].shape == (d, tiny_config.d_ff)
    assert block["ffn"]["b1"].shape == (tiny_config.d_ff,)
    assert block["ln1"]["gamma"].shape == (d,)
    assert params["final_ln"]["gamma"].shape == (d,)


def test_count_params_matches_analytic_formula(tiny_config):
    params = init_params(jax.random.key(0), tiny_config)
    d, v, f, n = (
        tiny_config.d_model,
        tiny_config.vocab_size,
        tiny_config.d_ff,
        tiny_config.num_blocks,
    )
    per_block = 4 * d * d + 2 * d * f + f + 5 * d
    expected = v * d + n * per_block + 2 * d
    assert count_params(params) == expected


def test_no_future_leakage(tiny_config):
    """Changing a token must not change the logits of any earlier position."""
    params = init_params(jax.random.key(0), tiny_config)
    sin, cos = compute_rope_factors(tiny_config)

    seq_len = tiny_config.max_seq_len - 1
    tokens = jax.random.randint(jax.random.key(1), (1, seq_len), 0, tiny_config.vocab_size)
    mask = jnp.ones((1, seq_len), dtype=bool)

    logits = forward(params, tokens, mask, sin, cos, tiny_config)
    tokens2 = tokens.at[0, -1].set((tokens[0, -1] + 1) % tiny_config.vocab_size)
    logits2 = forward(params, tokens2, mask, sin, cos, tiny_config)

    np.testing.assert_allclose(logits[0, :-1], logits2[0, :-1], atol=1e-5)
    assert not np.allclose(logits[0, -1], logits2[0, -1])


def test_padding_mask_excludes_masked_keys(tiny_config):
    params = init_params(jax.random.key(0), tiny_config)
    sin, cos = compute_rope_factors(tiny_config)

    seq_len = 6
    tokens = jax.random.randint(jax.random.key(2), (1, seq_len), 0, tiny_config.vocab_size)

    full = jnp.ones((1, seq_len), dtype=bool)
    masked = full.at[0, 2].set(False)

    logits_full = forward(params, tokens, full, sin, cos, tiny_config)
    logits_masked = forward(params, tokens, masked, sin, cos, tiny_config)

    # Positions before the masked key are unaffected; later ones are.
    np.testing.assert_allclose(logits_full[0, :2], logits_masked[0, :2], atol=1e-5)
    assert not np.allclose(logits_full[0, 2:], logits_masked[0, 2:])


def test_rope_preserves_norm(tiny_config):
    sin, cos = compute_rope_factors(tiny_config)
    seq_len = 5
    x = jax.random.normal(jax.random.key(3), (2, 3, seq_len, tiny_config.d_head))
    y = rope(x, sin[:, :, :seq_len, :], cos[:, :, :seq_len, :])

    before = jnp.linalg.norm(x, axis=-1)
    after = jnp.linalg.norm(y, axis=-1)
    np.testing.assert_allclose(before, after, atol=1e-5)


def test_masked_loss_is_scalar_and_finite(tiny_config):
    params = init_params(jax.random.key(0), tiny_config)
    sin, cos = compute_rope_factors(tiny_config)

    seq_len = 8
    x = jax.random.randint(jax.random.key(4), (2, seq_len), 0, tiny_config.vocab_size)
    y = jax.random.randint(jax.random.key(5), (2, seq_len), 0, tiny_config.vocab_size)
    mask = jnp.ones((2, seq_len), dtype=bool)

    loss = masked_loss(params, x, y, mask, sin, cos, tiny_config)
    assert loss.shape == ()
    assert jnp.isfinite(loss)


def test_loss_gradients_are_finite(tiny_config):
    params = init_params(jax.random.key(0), tiny_config)
    sin, cos = compute_rope_factors(tiny_config)

    seq_len = 8
    x = jax.random.randint(jax.random.key(6), (2, seq_len), 0, tiny_config.vocab_size)
    y = jax.random.randint(jax.random.key(7), (2, seq_len), 0, tiny_config.vocab_size)
    mask = jnp.ones((2, seq_len), dtype=bool)

    grads = jax.grad(masked_loss)(params, x, y, mask, sin, cos, tiny_config)
    for leaf in jax.tree_util.tree_leaves(grads):
        assert jnp.all(jnp.isfinite(leaf))
