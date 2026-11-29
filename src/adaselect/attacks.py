"""Poisoning attacks applied to the uploaded updates of the fixed attacker set."""
from __future__ import annotations

import numpy as np
import torch


def apply_attack(U: torch.Tensor, attackers: np.ndarray, attack: str, z: float) -> torch.Tensor:
    """Return a poisoned copy of U.

    clean: no change.
    A1   : each attacker sends the reverse of its own honest update (same norm).
    A2   : omniscient ALIE-style attack: every attacker sends mu + z * sigma, where
           mu and sigma are the coordinate-wise mean and population standard
           deviation of all N updates before poisoning.
    """
    if attack == "clean" or len(attackers) == 0:
        return U
    P = U.clone()
    idx = torch.as_tensor(attackers, device=U.device, dtype=torch.long)
    if attack == "A1":
        P[idx] = -U[idx]
    elif attack == "A2":
        mu = U.mean(dim=0)
        sigma = U.std(dim=0, unbiased=False)
        P[idx] = (mu + z * sigma).unsqueeze(0).expand(len(attackers), -1)
    else:
        raise ValueError(attack)
    return P


def reported_q(q_honest: np.ndarray, attackers: np.ndarray, attack: str) -> np.ndarray:
    """Attackers report q = 1 under attack; in clean runs they are honest."""
    q = q_honest.copy()
    if attack != "clean":
        q[attackers] = 1.0
    return q
