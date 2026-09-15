"""Train the character transformer on TinyShakespeare.

Example
-------
    python scripts/train_shakespeare.py --steps 20000 --out-dir checkpoints

The script is intentionally thin: it wires :mod:`src.data` to :mod:`src.train`
and writes a checkpoint that ``python -m src.sample`` can consume.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import shakespeare_config  # noqa: E402
from src.data import CharDataset  # noqa: E402
from src.train import save_checkpoint, train  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/tinyshakespeare/input.txt")
    parser.add_argument("--out-dir", default="checkpoints")
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=1000)
    args = parser.parse_args(argv)

    dataset = CharDataset(args.data)
    config = shakespeare_config(dataset.vocab_size, max_seq_len=args.max_seq_len)
    print(
        f"corpus: {len(dataset)} chars, vocab {dataset.vocab_size}; "
        f"config: {config.num_blocks} blocks x {config.d_model} dim"
    )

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

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "shakespeare.ckpt")
    save_checkpoint(path, params, step=args.steps)
    print(f"final loss {losses[-1]:.4f}; saved checkpoint to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
