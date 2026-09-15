"""Training loop, optimizer schedule and checkpoint (de)serialisation.

Training uses AdamW with a linear-warmup -> cosine-decay learning-rate schedule
(the schedule ``optax.warmup_cosine_decay_schedule``).  Checkpoints are written
with ``flax.serialization`` (``msgpack``) so they are portable and can be loaded
back with a parameter *template* to validate structural compatibility.
"""

from __future__ import annotations

import time

import flax.serialization as serialization
import jax
import optax

from .charformer import (
    TransformerConfig,
    compute_rope_factors,
    init_params,
    masked_loss,
)

__all__ = ["make_schedule", "make_optimizer", "train", "save_checkpoint", "load_checkpoint"]


def make_schedule(base_lr: float, warmup_steps: int, total_steps: int, end_ratio: float = 0.1):
    """Linear warmup from 0 to ``base_lr`` then cosine decay to ``base_lr*end_ratio``.

    ``total_steps`` is the *whole* schedule length (warmup included), matching
    ``optax.warmup_cosine_decay_schedule``.  ``warmup_steps`` is clamped so the
    schedule is always valid even for short runs.
    """
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    warmup_steps = int(min(max(warmup_steps, 0), total_steps - 1))
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=base_lr,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
        end_value=base_lr * end_ratio,
    )


def make_optimizer(base_lr: float, warmup_steps: int, total_steps: int, weight_decay: float = 1e-4):
    schedule = make_schedule(base_lr, warmup_steps, total_steps)
    return optax.adamw(learning_rate=schedule, weight_decay=weight_decay), schedule


def train(
    config: TransformerConfig,
    make_batch,
    *,
    steps: int = 10_000,
    batch_size: int = 16,
    base_lr: float = 1e-3,
    warmup_steps: int = 1000,
    weight_decay: float = 1e-4,
    seed: int = 0,
    params=None,
    log_every: int = 1000,
):
    """Train a fresh (or supplied) parameter tree.

    ``make_batch(key, *, batch_size, max_seq_len) -> (x, y, mask)`` is the
    batcher produced by :class:`data.CharDataset`.  Returns ``(params, losses)``.
    """
    sin, cos = compute_rope_factors(config)

    key = jax.random.key(seed)
    if params is None:
        key, sub = jax.random.split(key)
        params = init_params(sub, config)

    optimizer, schedule = make_optimizer(base_lr, warmup_steps, steps, weight_decay)
    opt_state = optimizer.init(params)

    @jax.jit
    def train_step(params, opt_state, x, y, mask):
        loss, grads = jax.value_and_grad(masked_loss)(params, x, y, mask, sin, cos, config)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    losses: list[float] = []
    t0 = time.time()
    for step in range(steps):
        key, batch_key = jax.random.split(key)
        x, y, mask = make_batch(batch_key, batch_size=batch_size, max_seq_len=config.max_seq_len)
        params, opt_state, loss = train_step(params, opt_state, x, y, mask)
        losses.append(float(loss))

        if log_every and step % log_every == 0:
            print(
                f"step {step:>7d}  loss {float(loss):.4f}  "
                f"lr {float(schedule(step)):.2e}  elapsed {time.time() - t0:.1f}s"
            )

    return params, losses


def save_checkpoint(path: str, params, opt_state=None, step: int = 0):
    """Serialise ``params`` (and optionally optimizer state) to ``path``."""
    payload = dict(version=1, step=step, params=params, opt_state=opt_state)
    with open(path, "wb") as f:
        f.write(serialization.to_bytes(payload))


def load_checkpoint(path: str, params_template: dict, *, opt_state_template=None, step: int = 0):
    """Load a checkpoint, validating shapes against ``params_template``.

    ``params_template`` is a structurally matching parameter tree (typically the
    output of :func:`charformer.init_params`) that ``flax.serialization`` uses to
    restore the exact pytree structure.  The returned dict contains the stored
    ``params``, ``step`` and ``opt_state``.
    """
    with open(path, "rb") as f:
        raw = f.read()

    target = dict(version=1, step=step, params=params_template, opt_state=opt_state_template)
    payload = serialization.from_bytes(target, raw)

    def check_shape(a, b):
        if a.shape != b.shape:
            raise ValueError(f"Checkpoint shape mismatch: {a.shape} vs {b.shape}")
        return a

    jax.tree_util.tree_map(check_shape, params_template, payload["params"])
    return payload
