"""Class-wise Dirichlet allocation of client-train and client-holdout images.

For every class c we draw client proportions p_c ~ Dir(alpha * 1_N) once and use
the same proportions to split the class-c client-train images and the class-c
client-holdout images. Allocations where any client has fewer than
``min_train`` training or ``min_holdout`` holdout images are rejected and redrawn
(at most ``max_attempts`` times). The rejection step changes the distribution,
so we report how often draws are accepted.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Partition:
    train: list[np.ndarray]  # indices into the client-train subset, one array per client
    holdout: list[np.ndarray]
    attempts: int  # draws needed until acceptance (1 = first draw accepted)
    proportions: np.ndarray = field(repr=False)  # (num_classes, num_clients)


def _split_by_props(idx: np.ndarray, props: np.ndarray) -> list[np.ndarray]:
    bounds = np.floor(np.cumsum(props)[:-1] * len(idx)).astype(int)
    return np.split(idx, bounds)


def draw_once(train_y: np.ndarray, holdout_y: np.ndarray, n_clients: int, alpha: float,
              rng: np.random.Generator, num_classes: int = 10):
    train_parts = [[] for _ in range(n_clients)]
    hold_parts = [[] for _ in range(n_clients)]
    props = np.zeros((num_classes, n_clients))
    for c in range(num_classes):
        p = rng.dirichlet(np.full(n_clients, alpha))
        props[c] = p
        tr = rng.permutation(np.flatnonzero(train_y == c))
        ho = rng.permutation(np.flatnonzero(holdout_y == c))
        for k, chunk in enumerate(_split_by_props(tr, p)):
            train_parts[k].append(chunk)
        for k, chunk in enumerate(_split_by_props(ho, p)):
            hold_parts[k].append(chunk)
    train = [np.sort(np.concatenate(p)) for p in train_parts]
    hold = [np.sort(np.concatenate(p)) for p in hold_parts]
    return train, hold, props


def dirichlet_partition(train_y: np.ndarray, holdout_y: np.ndarray, n_clients: int = 20,
                        alpha: float = 0.1, rng: np.random.Generator | None = None,
                        min_train: int = 200, min_holdout: int = 20,
                        max_attempts: int = 1000) -> Partition:
    rng = rng if rng is not None else np.random.default_rng(0)
    for attempt in range(1, max_attempts + 1):
        train, hold, props = draw_once(train_y, holdout_y, n_clients, alpha, rng)
        if min(len(t) for t in train) >= min_train and min(len(h) for h in hold) >= min_holdout:
            return Partition(train=train, holdout=hold, attempts=attempt, proportions=props)
    raise RuntimeError(
        f"No acceptable allocation in {max_attempts} attempts (alpha={alpha}, N={n_clients})"
    )


def acceptance_rate(train_y, holdout_y, n_clients=20, alpha=0.1, draws=1000, seed=0,
                    min_train=200, min_holdout=20) -> float:
    rng = np.random.default_rng(seed)
    ok = 0
    for _ in range(draws):
        train, hold, _ = draw_once(train_y, holdout_y, n_clients, alpha, rng)
        ok += min(map(len, train)) >= min_train and min(map(len, hold)) >= min_holdout
    return ok / draws


def label_tv_distance(client_labels: np.ndarray, global_labels: np.ndarray,
                      num_classes: int = 10) -> float:
    """Total-variation distance between a client's and the global label histogram."""
    p = np.bincount(client_labels, minlength=num_classes) / max(len(client_labels), 1)
    q = np.bincount(global_labels, minlength=num_classes) / len(global_labels)
    return 0.5 * float(np.abs(p - q).sum())
