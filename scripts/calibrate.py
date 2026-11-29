"""Development-only calibration exactly as fixed in the proposal.

1. Learning rate: clean all-update trimmed mean (M1), T=20, development seeds
   100-102, lr in {0.01, 0.05}; pick the higher mean final (round-20)
   development-validation accuracy; ties choose 0.01.
2. ALIE strength: with the chosen lr, compare clean vs A2 M1 on the same seeds
   (T=20) at z=0.38. If the mean development-validation accuracy drops by less
   than two percentage points, final runs use z=1.
3. A1 effect: report clean vs A1 development accuracy for M0 and M1 (T=20)
   without strengthening A1.

The official test set is never evaluated here. Output: results/calibration.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from adaselect.fl import RunConfig, Simulator
from adaselect.tracking import config_key, load_done, run_tracked

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "calibration_runs.jsonl"
SEEDS = [100, 101, 102]
T = 20
EXP = "calibration"


def get(sim, done, **kw):
    cfg = RunConfig(rounds=T, **kw)
    key = config_key(cfg)
    if key not in done:
        done[key] = run_tracked(sim, cfg, EXP, OUT)
        print(f"{key}: round-{T} dev={done[key]['dev_acc'][-1]:.4f}", flush=True)
    return done[key]


def main():
    sim = Simulator(ROOT / "data")
    done = load_done(OUT)
    report: dict = {"seeds": SEEDS, "rounds": T}

    # 1. learning rate
    lr_scores = {}
    for lr in (0.01, 0.05):
        rows = [get(sim, done, method="M1", attack="clean", seed=s, lr=lr) for s in SEEDS]
        lr_scores[lr] = {"mean_final_dev": float(np.mean([r["dev_acc"][-1] for r in rows])),
                         "per_seed": [r["dev_acc"][-1] for r in rows],
                         "run_ids": [r["run_id"] for r in rows]}
    lr = 0.05 if lr_scores[0.05]["mean_final_dev"] > lr_scores[0.01]["mean_final_dev"] else 0.01
    report["lr"] = {"candidates": lr_scores, "chosen": lr, "rule": "higher mean round-20 dev acc; ties -> 0.01"}

    # 2. ALIE strength
    clean = [get(sim, done, method="M1", attack="clean", seed=s, lr=lr) for s in SEEDS]
    a2 = [get(sim, done, method="M1", attack="A2", seed=s, lr=lr, z=0.38) for s in SEEDS]
    drop = float(np.mean([c["dev_acc"][-1] for c in clean]) - np.mean([a["dev_acc"][-1] for a in a2]))
    z = 0.38 if drop >= 0.02 else 1.0
    report["z"] = {"drop_at_z0.38_pp": 100 * drop, "chosen": z,
                   "clean_run_ids": [r["run_id"] for r in clean], "a2_run_ids": [r["run_id"] for r in a2],
                   "rule": "drop < 2 pp at z=0.38 -> z=1"}
    if z == 1.0:
        a2z1 = [get(sim, done, method="M1", attack="A2", seed=s, lr=lr, z=1.0) for s in SEEDS]
        report["z"]["drop_at_z1_pp"] = 100 * float(
            np.mean([c["dev_acc"][-1] for c in clean]) - np.mean([a["dev_acc"][-1] for a in a2z1]))

    # 3. A1 effect on M0 and M1 (reported, never strengthened)
    a1 = {}
    for m in ("M0", "M1"):
        c = [get(sim, done, method=m, attack="clean", seed=s, lr=lr) for s in SEEDS]
        a = [get(sim, done, method=m, attack="A1", seed=s, lr=lr) for s in SEEDS]
        a1[m] = {"clean": float(np.mean([r["dev_acc"][-1] for r in c])),
                 "A1": float(np.mean([r["dev_acc"][-1] for r in a])),
                 "drop_pp": 100 * float(np.mean([r["dev_acc"][-1] for r in c]) - np.mean([r["dev_acc"][-1] for r in a]))}
    report["A1_effect"] = a1
    report["timing_seconds_T20"] = {k: v["seconds"] for k, v in done.items()}
    (ROOT / "results" / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("lr", "z", "A1_effect")}, indent=2))


if __name__ == "__main__":
    main()
