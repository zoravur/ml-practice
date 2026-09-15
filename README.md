# JAX Algorithms

Common machine-learning algorithms — from linear regression to a from-scratch
character-level **transformer (LLM)** — implemented in [JAX](https://github.com/jax-ml/jax).

The headline work is a GPT-2-style decoder written in *pure JAX* (no Flax model
code), including a **KV-cache incremental-decoding path** that is unit-tested to
be numerically equivalent to the full-sequence forward pass.

---

## Headline: a character transformer, from scratch

`src/charformer.py` + `src/kv_cache.py` implement a decoder-only transformer that
trains on TinyShakespeare one character at a time. Architecture highlights:

- **Rotary position embeddings (RoPE)** — no learned position embeddings.
- **Causal multi-head self-attention** with a padding mask.
- **Pre-LN residual blocks** (LayerNorm before attention and MLP).
- **Weight-tied embedding / unembedding** (`logits = h @ W_Eᵀ`).
- **GELU feed-forward** network.
- **bf16** compute with fp32 master parameters (well-conditioned optimiser).
- **Masked language-modelling loss** ignoring padding.
- **AdamW** with a linear-warmup → cosine-decay schedule.
- **KV-cache incremental decoding** for O(prefix) per-token generation.

### Decoder block

```
        x ────────────────────────────┐
        │                             │
     ┌──▼───┐                        (residual)
     │ LN 1 │
     └──┬───┘
        │
   ┌────▼──────────────────┐
   │ Multi-head attention  │
   │   causal, with RoPE   │
   └────┬──────────────────┘
        │
     ┌──▼──┐
     │  +  │◄───────────────────── x
     └──┬──┘
        │
     ┌──▼───┐
     │ LN 2 │
     └──┬───┘
        │
   ┌────▼────────────┐
   │ Feed-forward    │
   │  GELU(d→d_ff→d) │
   └────┬────────────┘
        │
     ┌──▼──┐
     │  +  │◄───────────────────── x
     └──┬──┘
        │
        ▼
```

Stack `num_blocks` of these, then a final LayerNorm and the tied unembedding.

### Models

| Model                     | Dataset                              | Notebook / code                              |
|---------------------------|--------------------------------------|----------------------------------------------|
| Linear Regression         | California housing                   | `notebooks/linear-regression.ipynb`          |
| Logistic Regression       | Wisconsin Diagnostic Breast Cancer   | `notebooks/logistic-regression.ipynb`        |
| MLP                       | MNIST                                | `notebooks/mlp.ipynb`                         |
| MLP (Pax framework)       | MNIST                                | `notebooks/mlp-pax.ipynb`, `src/pax.py`      |
| CNN                       | CIFAR-10                             | `notebooks/cnn.ipynb`, `cifar-redux.ipynb`   |
| **Char transformer (LLM)**| **TinyShakespeare**                  | **`src/charformer.py`, `src/kv_cache.py`**   |
| char2vec embeddings       | TinyShakespeare                      | `notebooks/char2vec.ipynb`                   |
| BPE tokenizer             | TinyShakespeare                      | `notebooks/bpe.ipynb`                        |
| Mech. interpretability    | TinyShakespeare                      | `notebooks/mech-interp/TMS.ipynb`            |
| BoW + TFIDF + LogReg      | IMDB sentiment                       | `notebooks/nlp-intro*.ipynb`                 |

---

## Reproducing

```bash
# 1. install (CPU JAX; swap the extra for jax[cuda12] on a GPU box)
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt        # for the test suite

# 2. fetch data (TinyShakespeare + CIFAR-10; other sources are printed)
python scripts/download_data.py tinyshakespeare

# 3. train (~2.1M params) and write checkpoints/shakespeare.ckpt
python scripts/train_shakespeare.py --steps 20000

# 4. sample
python -m src.sample --checkpoint checkpoints/shakespeare.ckpt \
    --prompt "ROMEO:" --max-new-tokens 400 --temperature 0.8

# 5. compare KV-cache vs. no-cache generation throughput
python -m src.sample --checkpoint checkpoints/shakespeare.ckpt --benchmark

# 6. tests
pytest -q
```

The same behaviour is available programmatically:

```python
import jax, jax.numpy as jnp
from src.config import shakespeare_config
from src.charformer import init_params
from src.kv_cache import generate

config = shakespeare_config(vocab_size=65)
params = init_params(jax.random.key(0), config)
tokens, _ = generate(params, jnp.zeros((1, 8), dtype=jnp.int32),
                     config=config, max_new_tokens=64)
```

---

## Results

All numbers below come from `scripts/benchmark_transformer.py` (a short, bounded
run) and are reproducible from the fixed seed. They are honest signals, **not a
benchmark — there is no held-out perplexity number yet.**

| Signal                              | Value                                                        |
|-------------------------------------|--------------------------------------------------------------|
| Parameters (TinyShakespeare preset) | **2,140,960**                                                 |
| Run                                 | 1,200 steps, batch 8, seq 256, lr 1e-3 (warmup 100), seed 0  |
| Training loss                       | **4.71 → 1.85** (best **1.47**)                               |
| Training throughput (CPU)           | **~8.5 steps/s → ~17,450 tokens/s**                           |
| Generation throughput (CPU, 64 tok) | **~20.7 tok/s (KV cache) vs ~1.1 tok/s (no cache) → ~19×**    |

```bash
python scripts/benchmark_transformer.py --steps 1200 --batch-size 8 \
    --max-seq-len 256 --out-dir results
```

This writes `results/loss_curve.png` and `results/results.json` (the checkpoint
is regenerated by the command rather than committed):

![training loss curve](results/loss_curve.png)

Sample from the resulting checkpoint (`--temperature 0.8 --seed 0`,
prompt `ROMEO:`):

```text
ROMEO:
Ay, is I now of the tround struant:
The here, when so sweet is my being one thee, my soul.

BOMPERCA:
The shall be do a bid in the heart all win' thy right
```

The cached and naive generation paths produce identical greedy output
(`tests/test_sample.py`); the ~19× is the incremental-decoding speedup.
`python -m src.sample --checkpoint <ckpt> --benchmark` measures it directly.

---

## Repository layout

```
src/
  charformer.py   # config, params, forward pass, masked LM loss
  kv_cache.py     # KV cache + incremental decoding / generation
  data.py         # char dataset + random-window batcher
  train.py        # AdamW + warmup→cosine loop, checkpointing
  sample.py       # greedy/temperature sampling CLI + benchmark
  config.py       # model presets
  pax.py          # small from-scratch layer framework (MLP/CNN notebooks)
scripts/
  train_shakespeare.py     # one-command training entry point
  benchmark_transformer.py # short run -> loss curve + throughput + checkpoint
  download_data.py         # dataset fetcher / documented sources
results/          # committed loss curve + results.json (checkpoint is regenerated)
tests/            # parameter, masking, RoPE, KV-cache-equivalence, training tests
notebooks/        # thin exploratory notebooks (the transformer lives in src/)
```

## Testing

`pytest` covers:

- parameter shapes and the analytic parameter count,
- **causal masking** (no future-token leakage) and the padding mask,
- RoPE preserving vector norms,
- **KV-cache ⇄ full-forward equivalence** (the correctness proof for the cache),
- a tiny single-batch overfit that shows the loss decreasing,
- checkpoint save/load round-trips.

CI runs the suite on Python 3.10 and 3.11 (`.github/workflows/ci.yml`).

## Datasets

Large datasets are **not** committed (see `.gitignore`). Use
`scripts/download_data.py`, which fetches TinyShakespeare and CIFAR-10 and prints
the sources for MNIST and IMDB.

## License

MIT — see [LICENSE](LICENSE).
