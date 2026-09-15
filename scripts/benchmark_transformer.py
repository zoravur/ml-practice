"""Short, reproducible benchmark run for the character transformer.

Trains for a fixed number of steps on TinyShakespeare, records the loss curve
and training throughput, saves a checkpoint, and writes:

* ``<out-dir>/loss_curve.png``  -- training loss (raw + moving average)
* ``<out-dir>/results.json``    -- hyper-parameters and measured numbers
* ``<out-dir>/shakespeare.ckpt``-- checkpoint loadable by ``python -m src.sample``

Example
-------
    python scripts/benchmark_transformer.py --steps 1200 --batch-size 8 \
        --max-seq-len 256 --out-dir results
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.charformer import count_params, init_params  # noqa: E402
from src.config import shakespeare_config  # noqa: E402
from src.data import CharDataset  # noqa: E402
from src.kv_cache import generate  # noqa: E402
from src.sample import generate_nocache  # noqa: E402
from src.train import save_checkpoint, train  # noqa: E402


def _moving_average(values: list[float], window: int) -> np.ndarray:
    window = max(1, min(window, len(values)))
    kernel = np.ones(window) / window
    return np.convolve(np.asarray(values, dtype=float), kernel, mode="valid")


def _sample_throughput(params, config, max_new_tokens: int) -> dict[str, float]:
    """Time cached vs. uncached greedy generation (a fixed 8-char seed)."""
    prompt = jnp.zeros((1, 8), dtype=jnp.int32)
    rates: dict[str, float] = {}
    for name, fn in (("tok_per_s_cache", generate), ("tok_per_s_no_cache", generate_nocache)):
        start = time.perf_counter()
        tokens, _ = fn(
            params, prompt, config=config, max_new_tokens=max_new_tokens, temperature=0.0
        )
        jax.block_until_ready(tokens)
        rates[name] = max_new_tokens / (time.perf_counter() - start)
    return rates


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/tinyshakespeare/input.txt")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--sample-tokens", type=int, default=64)
    args = parser.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)

    dataset = CharDataset(args.data)
    config = shakespeare_config(dataset.vocab_size, max_seq_len=args.max_seq_len)
    n_params = count_params(init_params(jax.random.key(args.seed), config))

    print(f"params={n_params:,}  vocab={dataset.vocab_size}  config={config}")

    start = time.perf_counter()
    params, losses = train(
        config,
        dataset.make_batch,
        steps=args.steps,
        batch_size=args.batch_size,
        base_lr=args.lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        seed=args.seed,
        log_every=args.log_every,
    )
    elapsed = time.perf_counter() - start

    tokens_per_step = args.batch_size * args.max_seq_len
    results: dict[str, object] = {
        "params": n_params,
        "vocab_size": dataset.vocab_size,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "max_seq_len": args.max_seq_len,
        "learning_rate": args.lr,
        "warmup_steps": args.warmup_steps,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "elapsed_seconds": round(elapsed, 2),
        "steps_per_second": round(args.steps / elapsed, 2),
        "tokens_per_second": round(args.steps * tokens_per_step / elapsed, 1),
        "loss_initial": round(float(losses[0]), 4),
        "loss_final": round(float(losses[-1]), 4),
        "loss_best": round(float(min(losses)), 4),
    }

    try:
        results.update(_sample_throughput(params, config, args.sample_tokens))
    except Exception as exc:  # noqa: BLE001 - benchmark must not fail the run
        results["sample_benchmark_error"] = str(exc)

    # Loss curve.
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(losses, alpha=0.3, label="train loss")
    if len(losses) >= 10:
        smooth = _moving_average(losses, window=min(50, max(2, len(losses) // 20)))
        ax.plot(range(len(losses) - len(smooth), len(losses)), smooth, label="moving average")
    ax.set_xlabel("step")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(
        f"TinyShakespeare char transformer ({n_params:,} params, "
        f"seq={args.max_seq_len}, bs={args.batch_size})"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "loss_curve.png"), dpi=120)
    plt.close(fig)

    save_checkpoint(os.path.join(args.out_dir, "shakespeare.ckpt"), params, step=args.steps)
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    print(f"wrote {args.out_dir}/loss_curve.png, results.json, shakespeare.ckpt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
