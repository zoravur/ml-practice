import jax
import numpy as np

from src.data import CharDataset


def _write_corpus(tmp_path, text="hello world\n"):
    path = tmp_path / "corpus.txt"
    path.write_text(text)
    return str(path)


def test_encode_decode_roundtrip(tmp_path):
    dataset = CharDataset(_write_corpus(tmp_path))
    text = "hello world"
    assert dataset.decode(dataset.encode(text)) == text


def test_vocab_is_sorted_and_deterministic(tmp_path):
    path = _write_corpus(tmp_path)
    first = CharDataset(path)
    second = CharDataset(path)
    assert first.vocab == second.vocab
    chars = [first.vocab[i] for i in range(first.vocab_size)]
    assert chars == sorted(chars)


def test_make_batch_shapes_and_targets(tmp_path):
    dataset = CharDataset(_write_corpus(tmp_path, "abcdefghijklmnopqrstuvwxyz"))
    x, y, mask = dataset.make_batch(jax.random.key(0), batch_size=3, max_seq_len=5)
    assert x.shape == (3, 5)
    assert y.shape == (3, 5)
    assert mask.shape == (3, 5)

    x = np.asarray(x)
    y = np.asarray(y)
    data = np.asarray(dataset.data)
    # y must be x shifted by one within the same contiguous window.
    for row in range(3):
        matches = np.where(data == x[row, 0])[0]
        starts = [s for s in matches if np.array_equal(data[s : s + 5], x[row])]
        assert starts, "sampled window not found in the corpus"
        s = starts[0]
        assert np.array_equal(data[s + 1 : s + 6], y[row])
