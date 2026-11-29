"""Run a grid of (method x attack x seed) configurations, resumable.

Example:
    uv run python scripts/run_grid.py --experiment calib-lr --methods M1 --attacks clean \
        --seeds 100 101 102 --rounds 20 --lr 0.01 --out results/calib_lr.jsonl
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from adaselect.fl import RunConfig, Simulator
from adaselect.tracking import config_key, load_done, run_tracked

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True)
    p.add_argument("--methods", nargs="+", default=["M1"])
    p.add_argument("--attacks", nargs="+", default=["clean"])
    p.add_argument("--seeds", nargs="+", type=int, default=[100, 101, 102])
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--z", type=float, default=0.38)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--save-update-rounds", type=int, nargs="*", default=[])
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    out = ROOT / a.out
    done = load_done(out)
    sim = Simulator(ROOT / "data")
    # seed-major order: all methods of one seed finish before the next seed starts
    todo = [RunConfig(method=m, attack=att, seed=s, rounds=a.rounds, lr=a.lr, z=a.z, alpha=a.alpha,
                      save_update_rounds=tuple(a.save_update_rounds))
            for s in a.seeds for att in a.attacks for m in a.methods]
    todo = [c for c in todo if config_key(c) not in done]
    print(f"{len(todo)} runs to do ({len(done)} already in {out.name})", flush=True)
    for i, cfg in enumerate(todo, 1):
        t = time.time()
        upd = None
        if cfg.save_update_rounds and cfg.method == "M1":  # replay pools come from M1 only
            upd = ROOT / "data" / "updates" / f"{cfg.method}-{cfg.attack}-s{cfg.seed}-T{cfg.rounds}"
        row = run_tracked(sim, cfg, a.experiment, out, update_dir=upd)
        print(f"[{i}/{len(todo)}] {config_key(cfg)} final5_dev={row['final5_dev']:.4f} "
              f"({time.time() - t:.0f}s) run_id={row['run_id']}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
