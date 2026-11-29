"""Fashion-MNIST download, checksum verification and the fixed three-way split.

The official files are hosted by Zalando Research (MIT license):
https://github.com/zalandoresearch/fashion-mnist
"""
from __future__ import annotations

import gzip
import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BASE_URL = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
FILES = {
    "train_images": ("train-images-idx3-ubyte.gz", "8d4fb7e6c68d591d4c3dfef9ec88bf0d"),
    "train_labels": ("train-labels-idx1-ubyte.gz", "25c81989df183df01b3e8a0aad5dffbe"),
    "test_images": ("t10k-images-idx3-ubyte.gz", "bef4ecab320f06d8554ea6380940ec79"),
    "test_labels": ("t10k-labels-idx1-ubyte.gz", "bb300cfdad3c16e7a12a480ee83cd310"),
}

# Split sizes of the 60,000 official training images (proposal, "Data").
N_CLIENT_TRAIN = 42_500
N_CLIENT_HOLDOUT = 7_500
N_DEV_VAL = 10_000
SPLIT_SEED = 20261029  # fixed once; every run uses the same split manifest
NUM_CLASSES = 10


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, md5 in FILES.values():
        target = raw_dir / name
        if not target.exists():
            urllib.request.urlretrieve(BASE_URL + name, target)
        got = _md5(target)
        if got != md5:
            raise RuntimeError(f"Checksum mismatch for {name}: {got} != {md5}")


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        data = f.read()
    magic = int.from_bytes(data[0:4], "big")
    ndim = magic & 0xFF
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims).copy()


@dataclass
class FashionMNIST:
    train_x: np.ndarray  # (60000, 28, 28) uint8
    train_y: np.ndarray  # (60000,) int64
    test_x: np.ndarray
    test_y: np.ndarray


def load(raw_dir: Path) -> FashionMNIST:
    get = lambda key: _read_idx(raw_dir / FILES[key][0])
    return FashionMNIST(
        train_x=get("train_images"),
        train_y=get("train_labels").astype(np.int64),
        test_x=get("test_images"),
        test_y=get("test_labels").astype(np.int64),
    )


def stratified_split(labels: np.ndarray, seed: int = SPLIT_SEED) -> dict[str, np.ndarray]:
    """Split the official training indices into client-train / client-holdout / dev-val.

    Class proportions are preserved exactly (6,000 images per class ->
    4,250 / 750 / 1,000) and the three index sets are disjoint.
    """
    rng = np.random.default_rng(seed)
    n = len(labels)
    fracs = np.array([N_CLIENT_TRAIN, N_CLIENT_HOLDOUT, N_DEV_VAL]) / n
    parts: list[list[np.ndarray]] = [[], [], []]
    for c in range(NUM_CLASSES):
        idx = np.flatnonzero(labels == c)
        idx = rng.permutation(idx)
        sizes = np.round(fracs * len(idx)).astype(int)
        sizes[-1] = len(idx) - sizes[:-1].sum()
        bounds = np.cumsum(sizes)[:-1]
        for p, chunk in zip(parts, np.split(idx, bounds)):
            p.append(chunk)
    out = {
        name: np.sort(np.concatenate(p))
        for name, p in zip(["client_train", "client_holdout", "dev_val"], parts)
    }
    assert len(out["client_train"]) == N_CLIENT_TRAIN
    assert len(out["client_holdout"]) == N_CLIENT_HOLDOUT
    assert len(out["dev_val"]) == N_DEV_VAL
    return out


def write_manifest(split: dict[str, np.ndarray], labels: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), **split)
    summary = {
        "split_seed": SPLIT_SEED,
        "source": BASE_URL,
        "md5": {v[0]: v[1] for v in FILES.values()},
        "sizes": {k: int(len(v)) for k, v in split.items()},
        "class_counts": {
            k: np.bincount(labels[v], minlength=NUM_CLASSES).tolist() for k, v in split.items()
        },
        "sha256_of_indices": {
            k: hashlib.sha256(v.astype(np.int64).tobytes()).hexdigest() for k, v in split.items()
        },
    }
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def load_manifest(path: Path) -> dict[str, np.ndarray]:
    with np.load(path.with_suffix(".npz")) as z:
        return {k: z[k] for k in z.files}
