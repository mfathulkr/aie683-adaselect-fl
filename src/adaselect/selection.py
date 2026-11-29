"""Update selection rules (M2-M7) and aggregation rules.

All functions operate on a (num_clients, num_params) tensor of flattened
updates ``U``. Selection rules return a list of client indices in selection
order. Aggregation is uniform (no dataset-size weighting).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import rankdata


# ---------------------------------------------------------------- aggregation
def mean_aggregate(U: torch.Tensor) -> torch.Tensor:
    return U.mean(dim=0)


def trimmed_mean(U: torch.Tensor, trim: int) -> torch.Tensor:
    """Coordinate-wise trimmed mean removing ``trim`` values from each end."""
    n = U.shape[0]
    if 2 * trim >= n:
        raise ValueError(f"cannot trim {trim} per end from {n} updates")
    if trim == 0:
        return U.mean(dim=0)
    s, _ = torch.sort(U, dim=0)
    return s[trim: n - trim].mean(dim=0)


# ------------------------------------------------------------------ helpers
def scaled_avg_rank(x: np.ndarray) -> np.ndarray:
    """Average ranks scaled to [0, 1] (smallest -> 0, largest -> 1)."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 1:
        return np.zeros(1)
    return (rankdata(x, method="average") - 1.0) / (len(x) - 1.0)


def cosine_matrix(U: torch.Tensor) -> np.ndarray:
    """Pairwise cosine similarity; any pair involving a zero vector gets 0."""
    norms = U.norm(dim=1)
    safe = torch.where(norms > 0, norms, torch.ones_like(norms))
    V = U / safe[:, None]
    C = (V @ V.T).double()
    zero = norms == 0
    C[zero, :] = 0.0
    C[:, zero] = 0.0
    return C.cpu().numpy()


# ------------------------------------------------------------- AdaSelect
@dataclass(frozen=True)
class AdaWeights:
    wq: float = 1.0
    wd: float = 1.0
    wg: float = 1.0


def adaselect(q: np.ndarray, U: torch.Tensor, k: int, weights: AdaWeights,
              client_order: np.ndarray) -> list[int]:
    """Greedy AdaSelect.

    score_i = wq * r(q)_i - wd * r(d)_i + wg * r(g)_i, where r(.) are scaled
    average ranks. r(q) and r(d) are ranked once over all clients; the
    diversity g_i is the mean cosine dissimilarity (1 - cos) / 2 between client i
    and the already-selected updates (0 before the first pick) and is re-ranked
    among the remaining clients at every step. Ties within
    1e-12 * (|wq| + |wd| + |wg|) are broken by the fixed seeded ``client_order``.
    """
    n = U.shape[0]
    rq = scaled_avg_rank(q)
    d = U.norm(dim=1).double().cpu().numpy()
    rd = scaled_avg_rank(d)
    C = cosine_matrix(U) if weights.wg != 0 else None
    tol = 1e-12 * (abs(weights.wq) + abs(weights.wd) + abs(weights.wg))
    position = np.empty(n, dtype=int)
    position[np.asarray(client_order)] = np.arange(n)

    selected: list[int] = []
    remaining = list(range(n))
    while len(selected) < k:
        rem = np.array(remaining)
        if C is not None and selected:
            g = ((1.0 - C[np.ix_(rem, selected)]) / 2.0).mean(axis=1)
        else:
            g = np.zeros(len(rem))
        rg = scaled_avg_rank(g)
        score = weights.wq * rq[rem] - weights.wd * rd[rem] + weights.wg * rg
        best = score.max()
        cands = rem[score >= best - tol]
        pick = int(cands[np.argmin(position[cands])])
        selected.append(pick)
        remaining.remove(pick)
    return selected


# ----------------------------------------------------------------- others
def krum_scores(U: torch.Tensor, f: int) -> np.ndarray:
    """Krum score: sum of squared distances to the n - f - 2 nearest other updates."""
    n = U.shape[0]
    m = n - f - 2
    D = torch.cdist(U.double(), U.double()) ** 2
    D.fill_diagonal_(float("inf"))
    nearest, _ = torch.topk(D, m, dim=1, largest=False)
    return nearest.sum(dim=1).cpu().numpy()


def krum_select(U: torch.Tensor, k: int, f: int, client_order: np.ndarray) -> list[int]:
    s = krum_scores(U, f)
    position = np.empty(len(s), dtype=int)
    position[np.asarray(client_order)] = np.arange(len(s))
    # lexsort: primary key score (ascending), secondary seeded order
    order = np.lexsort((position, s))
    return [int(i) for i in order[:k]]


def random_select(n: int, k: int, rng: np.random.Generator) -> list[int]:
    return [int(i) for i in rng.choice(n, size=k, replace=False)]


METHODS = {
    "M0": "all-update mean (FedAvg-style, uniform)",
    "M1": "all-update coordinate-wise trimmed mean",
    "M2": "random K + subset trimmed mean",
    "M3": "K smallest Krum scores + subset trimmed mean",
    "M4": "AdaSelect (q, d, g) + subset trimmed mean",
    "M5": "AdaSelect without q + subset trimmed mean",
    "M6": "AdaSelect without d + subset trimmed mean",
    "M7": "AdaSelect without g + subset trimmed mean",
}

ADA_WEIGHTS = {
    "M4": AdaWeights(1.0, 1.0, 1.0),
    "M5": AdaWeights(0.0, 1.0, 1.0),
    "M6": AdaWeights(1.0, 0.0, 1.0),
    "M7": AdaWeights(1.0, 1.0, 0.0),
}


def select_and_aggregate(method: str, U: torch.Tensor, q: np.ndarray, k: int, f: int,
                         client_order: np.ndarray, sel_rng: np.random.Generator):
    """Return (aggregate_update, selected_indices or None for all-update rules)."""
    n = U.shape[0]
    if method == "M0":
        return mean_aggregate(U), None
    if method == "M1":
        return trimmed_mean(U, f), None
    if method == "M2":
        sel = random_select(n, k, sel_rng)
    elif method == "M3":
        sel = krum_select(U, k, f, client_order)
    elif method in ADA_WEIGHTS:
        sel = adaselect(q, U, k, ADA_WEIGHTS[method], client_order)
    else:
        raise ValueError(method)
    sub_trim = int(round(f * k / n))  # 4 * 10 / 20 = 2 per end
    return trimmed_mean(U[sel], sub_trim), sel
