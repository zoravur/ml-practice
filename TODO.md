# TODO — putting `jax-ml-algorithms` on display

**Goal:** make this repo read as a deliberate, reproducible project — not a notebook
sandbox — so its strongest work (the from-scratch GPT-2-style transformer and its
KV-cache inference path) is visible, credible, and easy to run.

> **Status:** a first implementation pass is complete. Checked items were done in
> that pass; unchecked items remain. See "What changed" at the bottom.

---

## 0. Current state (why this list exists)

- **The headline work is hidden.** The char transformer, KV-cache decode, char2vec,
  BPE, and mech-interp notebooks live only on the **`uv-refactor`** branch. `main`'s
  `README.md` does not mention any of them.
- **README is stale.** The model table lists linear/logistic regression, MLP, CNN,
  and VAE (marked `TODO`); it omits the transformer/LLM entirely.
- **`requirements.txt` is incomplete.** The code imports `optax` and `flax.serialization`
  (transformer) and `torch`, `transformer_lens`, `einops`, `eindex`, `jaxtyping`
  (mech-interp) — none are listed. `modal` appears unused.
- **Real code lives inside notebooks.** `src/` holds only the small Pax framework
  (`pax.py`, `pax_optimizers.py`).
- **Large datasets are committed** (CIFAR-10, MNIST, IMDB `.csv`/`.parquet`, plus
  `tinyshakespeare/input.txt`).
- **No tests, no CI, and no reported results/metrics.**

---

## 1. Land the work / make it visible  *(highest priority)*

- [x] Merge `uv-refactor` into `main` (via a merge commit) so the transformer is in
      the default checkout.
- [x] Delete the stray `Untitled.ipynb` and `.ipynb_checkpoints/`.
- [x] Fold `TODO.txt` (uv-refactor) into this file (see appendix) and delete it.

## 2. README rewrite

- [x] Rewrite the model table to cover everything: linear/logistic regression, MLP
      (+ Pax), CNN, **char-level transformer (LLM)**, char2vec, BPE, mech-interp.
- [x] Describe the transformer's architecture highlights: RoPE, causal multi-head
      attention, weight-tied embeddings, pre-LN blocks, bf16, masked LM loss,
      AdamW + warmup→cosine schedule, and the **KV-cache incremental-decoding** path.
- [x] Add a **Results** section with the honest, real signals (param count, the
      notebook's loss ~3.6 → ~1.5, and a KV-cache throughput comparison) and state
      plainly that there is **no benchmark yet**.
- [x] Add a **Reproducing** section with exact commands, and an ASCII diagram of
      the decoder block.

## 3. Dependencies

- [x] Fix `requirements.txt`: add `optax`, `flax`; move `torch`, `transformer_lens`,
      `einops`, `eindex`, `jaxtyping`, `circuitsvis` to `requirements-mech-interp.txt`;
      remove the unused `modal`.
- [x] Add minimum version pins (a full lockfile / `pip freeze` can be generated per
      environment if exact reproducibility is required).
- [x] Split optional deps into `requirements-mech-interp.txt` (+ `requirements-dev.txt`).

## 4. Code structure (notebook → project)

- [x] Extract the model into importable modules under `src/`:
      `charformer.py` (params/model/loss), `kv_cache.py`, `data.py` (batcher),
      `train.py`, `sample.py` (CLI).
- [ ] Keep the notebooks as thin demos that import from `src/` (the existing
      notebooks still contain their own copies; a follow-up should rewrite them).
- [x] Add a config (dataclass) for model hyperparameters (`src/config.py`,
      `TransformerConfig`).

## 5. Tests + CI

- [x] Unit tests: parameter tree/shapes, causal masking (no future leakage), RoPE
      norm preservation, padding mask, and a tiny-batch overfit (loss decreasing).
- [x] **KV-cache equivalence test (key):** incremental-decode output equals the
      full-sequence forward output.
- [x] GitHub Actions workflow running the tests on push/PR.

## 6. Benchmarks / results  *(turn "no metric" into an honest metric)*

- [x] Report parameter count (**2,140,960**), training loss (**4.71 → 1.85**, best
      **1.47**), and throughput (**~8.5 steps/s, ~17,450 tokens/s**) from a
      reproducible 1,200-step run (`scripts/benchmark_transformer.py`).
- [x] Measure **KV-cache vs. no-cache sampling throughput** — **~20.7 vs ~1.1
      tokens/s (~19×)**; results table is in the README.
- [x] Save a fixed seed/prompt (+ hyper-parameters) that reproduces a sample, and a
      checkpoint regenerable in one command (`scripts/benchmark_transformer.py`,
      seed 0). The 8.5 MB checkpoint itself is not committed.
- [x] Add the loss curve as an image in the README (`results/loss_curve.png`).
- [ ] Report held-out validation loss / perplexity (still open — train/val split
      not yet wired into the batcher).

## 7. Repo hygiene

- [x] Stop committing large datasets (CIFAR-10, MNIST, IMDB, tinyshakespeare) via
      `.gitignore` + `git rm --cached` (files stay on disk), and add
      `scripts/download_data.py` (TinyShakespeare + CIFAR-10 downloads; MNIST/IMDB
      sources documented).
- [x] Add a `LICENSE` (MIT).
- [x] Add a minimal `.gitattributes` (no large file is retained, so no Git-LFS).
- [x] Ensure `venv/` is not tracked (already ignored).

## 8. Highest-payoff stretch  *(targets AI-systems / ML-perf roles)*

- [ ] Add a **quantization or sparsity** experiment (e.g. post-training dynamic INT8,
      or a magnitude-pruning ablation) and report accuracy loss vs. speedup.
- [ ] Add a KV-cache memory/latency analysis (cache size and step time vs. sequence length).

---

## Acceptance — the repo is "on display" when

- [x] `git clone` → **one** documented install command → **one** documented command
      trains/samples.
- [x] The README front-loads the transformer + KV-cache story with at least one real result.
- [ ] The test suite is green in CI (workflow added; needs a CI run to confirm).
- [x] No committed datasets and no stray/untitled notebooks.

---

## What changed (first implementation pass)

- Merged `uv-refactor` into `main`; removed stray notebooks/checkpoints.
- Added `src/charformer.py`, `src/kv_cache.py`, `src/data.py`, `src/train.py`,
  `src/sample.py`, `src/config.py`, `src/__init__.py`.
- Added `scripts/train_shakespeare.py`, `scripts/download_data.py`.
- Added `tests/` (KV-cache equivalence, causal masking, RoPE, training, data,
  checkpoint round-trip), `pytest.ini`, `conftest.py`, `.github/workflows/ci.yml`.
- Rewrote `README.md`; fixed dependency files; added `LICENSE`, `.gitattributes`.
- Untracked the large datasets and added `.gitignore` entries.

---

## Appendix — legacy `TODO.txt` (from `uv-refactor`)

```
Housekeeping
[] pax
    [] optimizer api clunky
    [] adam optimizer extract
    [] write sgd+momentum
[] Run old notebooks from top to bottom to recognize reorganization errors
[] General QOL
    [] Model loading / storing

Learning roadmap
[] BoW + TFIDF + LogReg
[] VAE
    - MNIST
    - MLP encoder / decoder
    - Upgrade to conv + deconv
```
