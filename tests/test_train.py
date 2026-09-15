import jax
import jax.numpy as jnp
import numpy as np

from src.charformer import TransformerConfig, init_params
from src.train import load_checkpoint, make_schedule, save_checkpoint, train


def test_schedule_warms_up_then_decays():
    schedule = make_schedule(base_lr=1.0, warmup_steps=10, total_steps=100)
    assert float(schedule(0)) == 0.0
    assert float(schedule(10)) == 1.0  # peak at end of warmup
    assert float(schedule(100)) < float(schedule(10))


def test_train_overfits_a_single_batch():
    config = TransformerConfig(
        vocab_size=11,
        d_model=32,
        n_heads=4,
        d_ff=32,
        max_seq_len=16,
        num_blocks=2,
        dtype=jnp.float32,
    )
    key = jax.random.key(0)
    x = jax.random.randint(key, (4, config.max_seq_len), 0, config.vocab_size)
    y = jax.random.randint(key, (4, config.max_seq_len), 0, config.vocab_size)
    mask = jnp.ones((4, config.max_seq_len), dtype=bool)

    def make_batch(_key, *, batch_size, max_seq_len):
        return x, y, mask

    _, losses = train(
        config,
        make_batch,
        steps=80,
        batch_size=4,
        base_lr=5e-3,
        warmup_steps=5,
        log_every=0,
    )

    assert losses[-1] < losses[0]
    # Averaging smooths out step-to-step noise; require a clear downward trend.
    assert float(np.mean(losses[-10:])) < 0.8 * float(np.mean(losses[:10]))


def test_checkpoint_roundtrip(tmp_path):
    config = TransformerConfig(
        vocab_size=7, d_model=8, n_heads=2, d_ff=8, max_seq_len=8, num_blocks=1
    )
    params = init_params(jax.random.key(0), config)
    path = tmp_path / "model.ckpt"
    save_checkpoint(str(path), params, step=42)

    template = init_params(jax.random.key(99), config)  # same structure
    loaded = load_checkpoint(str(path), template)

    assert loaded["step"] == 42
    for original, restored in zip(
        jax.tree_util.tree_leaves(params),
        jax.tree_util.tree_leaves(loaded["params"]),
    ):
        np.testing.assert_allclose(original, restored)
