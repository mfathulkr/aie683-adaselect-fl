"""Federated simulation: all N clients train every round, the server selects/aggregates.

Randomness is split into independent streams derived from the run seed so that
data partition, attacker identities, initial weights and every client's
minibatch order are identical across methods for the same seed, and the
selection rule cannot change training randomness.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from . import data as data_mod
from .attacks import apply_attack, reported_q
from .model import CNN
from .partition import dirichlet_partition, label_tv_distance
from .selection import select_and_aggregate

STREAM_PARTITION, STREAM_ATTACKERS, STREAM_INIT, STREAM_SELECTION, STREAM_ORDER = range(5)


@dataclass
class RunConfig:
    method: str = "M1"
    attack: str = "clean"  # clean | A1 | A2
    seed: int = 0
    rounds: int = 40
    n_clients: int = 20
    k: int = 10
    f: int = 4  # number of attackers (fixed set, honest in clean runs)
    alpha: float = 0.1
    lr: float = 0.01
    batch_size: int = 32
    local_epochs: int = 1
    z: float = 0.38
    eval_test: bool = False  # the official test set stays closed until the plan is fixed
    save_update_rounds: tuple[int, ...] = ()
    data_dir: str = "data"
    device: str = "cuda"

    def as_params(self) -> dict:
        d = asdict(self)
        d["save_update_rounds"] = ",".join(map(str, self.save_update_rounds))
        return d


@dataclass
class RunResult:
    config: dict
    dev_acc: list[float]
    test_acc: list[float]
    final5_dev: float
    final5_test: float | None
    attackers: list[int]
    partition_attempts: int
    client_sizes: list[int]
    attackers_selected: list[int] = field(default_factory=list)
    selection_counts: list[int] = field(default_factory=list)
    holdout_acc: list[float] = field(default_factory=list)
    rarity_tv: list[float] = field(default_factory=list)
    rare5_clients: list[int] = field(default_factory=list)
    rare5_holdout_acc: float = float("nan")
    frac_rounds_ge3_attackers: float = float("nan")
    diverged_round: int | None = None
    seconds: float = 0.0


def _streams(seed: int) -> list[np.random.SeedSequence]:
    return np.random.SeedSequence(seed).spawn(5)


def _rng(ss: np.random.SeedSequence) -> np.random.Generator:
    return np.random.default_rng(ss)


@torch.no_grad()
def _accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor, bs: int = 4096) -> float:
    model.eval()
    correct = 0
    for i in range(0, len(x), bs):
        correct += (model(x[i:i + bs]).argmax(1) == y[i:i + bs]).sum().item()
    return correct / max(len(x), 1)


class Simulator:
    """Holds the data on the device; one instance can run many configurations."""

    def __init__(self, data_dir: str | Path = "data", device: str = "cuda") -> None:
        data_dir = Path(data_dir)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        ds = data_mod.load(data_dir / "raw")
        split = data_mod.load_manifest(data_dir / "split_manifest")
        to_x = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.device).div_(255.0).unsqueeze(1)
        to_y = lambda a: torch.as_tensor(a, dtype=torch.long, device=self.device)
        self.train_y_np = ds.train_y[split["client_train"]]
        self.hold_y_np = ds.train_y[split["client_holdout"]]
        self.train_x = to_x(ds.train_x[split["client_train"]])
        self.train_y = to_y(self.train_y_np)
        self.hold_x = to_x(ds.train_x[split["client_holdout"]])
        self.hold_y = to_y(self.hold_y_np)
        self.dev_x = to_x(ds.train_x[split["dev_val"]])
        self.dev_y = to_y(ds.train_y[split["dev_val"]])
        self.test_x = to_x(ds.test_x)
        self.test_y = to_y(ds.test_y)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    # ------------------------------------------------------------------
    def run(self, cfg: RunConfig, on_round=None, update_dir: Path | None = None) -> RunResult:
        t0 = time.time()
        dev = self.device
        ss = _streams(cfg.seed)
        part = dirichlet_partition(self.train_y_np, self.hold_y_np, cfg.n_clients, cfg.alpha,
                                   _rng(ss[STREAM_PARTITION]))
        attackers = np.sort(_rng(ss[STREAM_ATTACKERS]).choice(cfg.n_clients, cfg.f, replace=False))
        client_order = _rng(ss[STREAM_ORDER]).permutation(cfg.n_clients)
        sel_rng = _rng(ss[STREAM_SELECTION])
        init_seed = int(ss[STREAM_INIT].generate_state(1)[0])

        torch.manual_seed(init_seed)
        model = CNN().to(dev)
        w = parameters_to_vector(model.parameters()).detach().clone()
        loss_fn = nn.CrossEntropyLoss()
        client_idx = [torch.as_tensor(t, device=dev) for t in part.train]

        dev_acc, test_acc, att_sel = [], [], []
        sel_counts = np.zeros(cfg.n_clients, dtype=int)
        diverged_round = None
        for rnd in range(1, cfg.rounds + 1):
            updates = torch.empty(cfg.n_clients, w.numel(), device=dev)
            q_honest = np.zeros(cfg.n_clients)
            for k in range(cfg.n_clients):
                vector_to_parameters(w.clone(), model.parameters())
                xk, yk = self.train_x[client_idx[k]], self.train_y[client_idx[k]]
                q_honest[k] = _accuracy(model, xk, yk)  # global model on local training data
                opt = torch.optim.SGD(model.parameters(), lr=cfg.lr)  # fresh, no momentum / wd
                model.train()
                order_rng = np.random.default_rng([cfg.seed, 7, rnd, k])
                for _ in range(cfg.local_epochs):
                    perm = torch.as_tensor(order_rng.permutation(len(xk)), device=dev)
                    for i in range(0, len(perm), cfg.batch_size):
                        b = perm[i:i + cfg.batch_size]
                        opt.zero_grad(set_to_none=True)
                        loss_fn(model(xk[b]), yk[b]).backward()
                        opt.step()
                updates[k] = parameters_to_vector(model.parameters()).detach() - w

            if update_dir is not None and rnd in cfg.save_update_rounds:
                update_dir.mkdir(parents=True, exist_ok=True)
                torch.save({"round": rnd, "w": w.cpu(), "updates": updates.cpu(),
                            "q_honest": q_honest, "attackers": attackers},
                           update_dir / f"round{rnd:03d}.pt")

            U = apply_attack(updates, attackers, cfg.attack, cfg.z)
            q = reported_q(q_honest, attackers, cfg.attack)
            if torch.isfinite(U).all():
                agg, sel = select_and_aggregate(cfg.method, U, q, cfg.k, cfg.f, client_order, sel_rng)
                w = w + agg  # server step size 1
            else:  # local training from a broken global model produced non-finite updates
                sel = None
                w = w + float("nan")
            if sel is not None:
                sel_counts[sel] += 1
                att_sel.append(int(np.isin(sel, attackers).sum()))

            vector_to_parameters(w.clone(), model.parameters())
            dev_acc.append(_accuracy(model, self.dev_x, self.dev_y))
            if cfg.eval_test:
                test_acc.append(_accuracy(model, self.test_x, self.test_y))
            if on_round is not None:
                on_round(rnd, dev_acc[-1], test_acc[-1] if test_acc else None)
            if not torch.isfinite(w).all():
                # The global model has broken down (non-finite weights) and cannot recover:
                # stop and carry its accuracy forward for the remaining rounds.
                diverged_round = rnd
                dev_acc += [dev_acc[-1]] * (cfg.rounds - rnd)
                if test_acc:
                    test_acc += [test_acc[-1]] * (cfg.rounds - rnd)
                break

        # final-model holdout accuracy per client and rarity of honest clients
        vector_to_parameters(w.clone(), model.parameters())
        hold_acc = [_accuracy(model, self.hold_x[torch.as_tensor(h, device=dev)],
                              self.hold_y[torch.as_tensor(h, device=dev)]) for h in part.holdout]
        rarity = [label_tv_distance(self.train_y_np[t], self.train_y_np) for t in part.train]
        honest = [k for k in range(cfg.n_clients) if k not in set(attackers.tolist())]
        rare5 = sorted(honest, key=lambda k: (-rarity[k], k))[:5]

        return RunResult(
            config=cfg.as_params(),
            dev_acc=dev_acc,
            test_acc=test_acc,
            final5_dev=float(np.mean(dev_acc[-5:])),
            final5_test=float(np.mean(test_acc[-5:])) if test_acc else None,
            attackers=attackers.tolist(),
            partition_attempts=part.attempts,
            client_sizes=[len(t) for t in part.train],
            attackers_selected=att_sel,
            selection_counts=sel_counts.tolist(),
            holdout_acc=hold_acc,
            rarity_tv=rarity,
            rare5_clients=rare5,
            rare5_holdout_acc=float(np.mean([hold_acc[k] for k in rare5])),
            frac_rounds_ge3_attackers=float(np.mean(np.array(att_sel) >= 3)) if att_sel else float("nan"),
            diverged_round=diverged_round,
            seconds=time.time() - t0,
        )
