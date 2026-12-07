"""Small dataset loaders (vendored from subbit). Files are cached under $SUBBIT_DATA (default ~/.cache/subbit)."""
from __future__ import annotations

import gzip
import os
import urllib.request
from pathlib import Path

import numpy as np

MNIST_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
MNIST_FILES = ["train-images-idx3-ubyte", "train-labels-idx1-ubyte",
               "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"]
SHAKESPEARE_URL = ("https://raw.githubusercontent.com/karpathy/char-rnn/master/"
                   "data/tinyshakespeare/input.txt")


def data_dir() -> Path:
    d = Path(os.environ.get("SUBBIT_DATA", Path.home() / ".cache" / "subbit"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _fetch(url: str, path: Path):
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path


def _idx(path: Path):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    ndim = raw[3]
    dims = [int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_mnist():
    """Returns (Xtr, ytr, Xte, yte) with pixels in [0,1]. Falls back to sklearn digits."""
    try:
        d = data_dir()
        arrs = [_idx(_fetch(MNIST_URL + f + ".gz", d / (f + ".gz"))) for f in MNIST_FILES]
        Xtr = arrs[0].reshape(len(arrs[0]), -1).astype(np.float32) / 255.0
        Xte = arrs[2].reshape(len(arrs[2]), -1).astype(np.float32) / 255.0
        return Xtr, arrs[1].astype(np.int64), Xte, arrs[3].astype(np.int64), "mnist"
    except Exception as e:  # pragma: no cover - network dependent
        print(f"MNIST download failed ({e}); using sklearn digits")
        from sklearn.datasets import load_digits
        X, y = load_digits(return_X_y=True)
        X = (X / 16.0).astype(np.float32)
        return X[:1400], y[:1400], X[1400:], y[1400:], "digits"


def load_shakespeare(ctx=8, val_frac=0.1):
    text = _fetch(SHAKESPEARE_URL, data_dir() / "tinyshakespeare.txt").read_text()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = np.array([stoi[c] for c in text], np.int64)
    n = int(len(ids) * (1 - val_frac))

    def windows(a):
        X = np.lib.stride_tricks.sliding_window_view(a[:-1], ctx)
        return np.ascontiguousarray(X), a[ctx:]

    Xtr, ytr = windows(ids[:n])
    Xva, yva = windows(ids[n:])
    return Xtr, ytr, Xva, yva, len(chars)
