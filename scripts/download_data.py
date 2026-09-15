"""Download / regenerate the datasets used by the notebooks.

Datasets are intentionally *not* committed to the repository (see
``.gitignore``).  A few of them can be fetched directly; the rest are documented
with their canonical sources.

    python scripts/download_data.py tinyshakespeare
    python scripts/download_data.py cifar10
    python scripts/download_data.py all

Sources
-------
* tinyshakespeare -- karpathy/char-rnn (``input.txt``).
* cifar-10        -- Toronto ``cifar-10-python.tar.gz`` (the "python" release
                     whose batches match ``data/cifar-10/``).
* mnist          -- ``data/mnist/*.parquet`` were exported from
                     ``torchvision.datasets.MNIST`` (see ``prepare_mnist`` note).
* imdb           -- Kaggle "IMDB Dataset of 50K Movie Reviews"
                     (``imdb_dataset.csv``).
* housing        -- ``sklearn.datasets.fetch_california_housing``.
* wisconsin      -- ``sklearn.datasets.load_breast_cancer`` / UCI WDBC.
"""

from __future__ import annotations

import argparse
import io
import os
import tarfile
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

TINYSHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"

DOCUMENTED_ONLY = {
    "mnist": "export with torchvision.datasets.MNIST -> to_parquet(data/mnist/mnist_{train,test}.parquet)",
    "imdb": "download 'IMDB Dataset of 50K Movie Reviews' from Kaggle -> data/imdb/imdb_dataset.csv",
}


def _download(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        print(f"exists, skipping: {dest}")
        return
    print(f"downloading {url} -> {dest}")
    with urllib.request.urlopen(url) as response, open(dest, "wb") as f:
        f.write(response.read())


def download_tinyshakespeare() -> None:
    _download(TINYSHAKESPEARE_URL, os.path.join(DATA, "tinyshakespeare", "input.txt"))


def download_cifar10() -> None:
    os.makedirs(os.path.join(DATA, "cifar-10"), exist_ok=True)
    print(f"downloading {CIFAR10_URL}")
    with urllib.request.urlopen(CIFAR10_URL) as response:
        payload = response.read()
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
        for member in tar.getmembers():
            if os.path.basename(member.name) in {
                "batches.meta",
                "data_batch_1",
                "data_batch_2",
                "data_batch_3",
                "data_batch_4",
                "data_batch_5",
                "test_batch",
            }:
                member.name = os.path.basename(member.name)
                tar.extract(member, os.path.join(DATA, "cifar-10"))
    print("extracted CIFAR-10 batches -> data/cifar-10/")


def document_remaining() -> None:
    for name, note in DOCUMENTED_ONLY.items():
        print(f"{name}: {note}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        choices=["tinyshakespeare", "cifar10", "all"],
        nargs="?",
        default="all",
    )
    args = parser.parse_args(argv)

    if args.dataset in ("tinyshakespeare", "all"):
        download_tinyshakespeare()
    if args.dataset in ("cifar10", "all"):
        download_cifar10()
    document_remaining()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
