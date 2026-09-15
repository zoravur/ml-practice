"""Sampling CLI and helpers for the character transformer.

Two generation paths are available:

* ``generate`` (from :mod:`src.kv_cache`) -- incremental decoding using the KV
  cache; per-step cost is O(prefix) instead of O(prefix^2).
* :func:`generate_nocache` -- the naive baseline that re-runs the full forward
  pass over the growing prefix at every step.

Run ``python -m src.sample --checkpoint path.ckpt --benchmark`` to compare the
two and print a tokens/second table.
"""

from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp

from .charformer import compute_rope_factors, forward, init_params
from .config import shakespeare_config
from .data import CharDataset
from .kv_cache import generate
from .train import load_checkpoint

__all__ = ["generate_nocache", "main"]


def generate_nocache(
    params,
    prompt_tokens,
    *,
    config,
    max_new_tokens: int = 100,
    temperature: float = 0.0,
    key=None,
):
    """Baseline autoregressive generation without a KV cache."""
    sin, cos = compute_rope_factors(config)
    tokens = prompt_tokens
    if key is None:
        key = jax.random.key(0)

    logits = None
    for _ in range(max_new_tokens):
        mask = jnp.ones(tokens.shape, dtype=bool)
        logits = forward(params, tokens, mask, sin, cos, config)[:, -1]
        if temperature == 0.0:
            next_tok = jnp.argmax(logits, axis=-1)
        else:
            key, sub = jax.random.split(key)
            next_tok = jax.random.categorical(sub, logits / temperature, axis=-1)
        tokens = jnp.concatenate([tokens, next_tok[:, None]], axis=1)
    return tokens, logits


def _timed(fn, *args, **kwargs):
    start = time.perf_counter()
    tokens, _ = fn(*args, **kwargs)
    jax.block_until_ready(tokens)
    return time.perf_counter() - start, tokens


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="path to a .ckpt file")
    parser.add_argument("--data", default="data/tinyshakespeare/input.txt")
    parser.add_argument("--prompt", default="\n", help="prompt text")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-cache", action="store_true", help="disable the KV cache")
    parser.add_argument("--benchmark", action="store_true", help="compare cache vs no-cache")
    return parser


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)

    dataset = CharDataset(args.data)
    config = shakespeare_config(dataset.vocab_size, max_seq_len=args.max_seq_len)

    template = init_params(jax.random.key(0), config)
    params = load_checkpoint(args.checkpoint, template)["params"]

    prompt = jnp.array(dataset.encode(args.prompt))[None, :]

    if args.benchmark:
        rows = []
        for name, fn in (("cache", generate), ("no-cache", generate_nocache)):
            seconds, _ = _timed(
                fn,
                params,
                prompt,
                config=config,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                key=jax.random.key(args.seed),
            )
            rows.append((name, seconds, args.max_new_tokens / seconds))
        print(f"{'mode':<10}{'seconds':>10}{'tokens/sec':>14}")
        for name, seconds, rate in rows:
            print(f"{name:<10}{seconds:>10.2f}{rate:>14.1f}")
        return 0

    generator = generate_nocache if args.no_cache else generate
    tokens, _ = generator(
        params,
        prompt,
        config=config,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        key=jax.random.key(args.seed),
    )
    print(dataset.decode(tokens[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
