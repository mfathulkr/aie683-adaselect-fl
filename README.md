# Adaptive Update Selection in Heterogeneous Federated Learning — code

AIE683 Machine Learning term project (Hacettepe University).
Authors: Erkam Akbas, Mehmet Fatih Ulker.

The study asks whether choosing K=10 of N=20 client updates with three scores
— reported local accuracy *q*, update norm *d* and diversity *g* (AdaSelect) —
improves clean accuracy under two poisoning attacks compared with an
all-update coordinate-wise trimmed mean, and which score explains the effect.

## Setup

```bash
uv sync                      # Python 3.12, exact versions from uv.lock (torch 2.10.0 + CUDA 12.8)
uv run python scripts/prepare_data.py   # downloads Fashion-MNIST (MD5-checked) and writes the split manifest
uv run pytest                # unit + integration tests
```

`data/split_manifest.{npz,json}` is committed, so every machine uses the same
42,500 client-train / 7,500 client-holdout / 10,000 development-validation
indices (class-stratified, disjoint). The official 10,000-image test set is
**not evaluated** until the experiment plan is frozen (`eval_test=False`).

## What is implemented

| File | Content |
|---|---|
| `src/adaselect/data.py` | download + checksum, IDX reader, stratified split, manifest |
| `src/adaselect/partition.py` | class-wise Dirichlet allocation shared by train/holdout, rejection (≥200 train, ≥20 holdout, ≤1,000 draws), label TV distance |
| `src/adaselect/model.py` | CNN with 184,586 parameters |
| `src/adaselect/attacks.py` | A1 (reversed update), A2 (omniscient ALIE, μ + zσ over all 20 pre-poison updates); attackers report q = 1 |
| `src/adaselect/selection.py` | M0 mean, M1 trimmed mean (4 per end), M2 random, M3 Krum score (14 nearest), M4 AdaSelect, M5–M7 ablations without q/d/g; subset trimmed mean (2 per end) |
| `src/adaselect/fl.py` | simulator: all 20 clients train each round (1 local epoch, batch 32, fresh SGD), server step 1, independent RNG streams |
| `src/adaselect/tracking.py` | MLflow logging (`mlflow.db`, SQLite) + resumable JSONL rows that store the MLflow run ID |
| `scripts/calibrate.py` | development-only learning-rate and ALIE-strength calibration fixed in the proposal |
| `scripts/run_grid.py` | resumable grid runner |
| `scripts/summarize.py` | tables, paired differences, t intervals and figures |

## Reproducing the progress-report numbers

```bash
uv run python scripts/calibrate.py                         # -> results/calibration.json
for s in 100 101 102; do
  uv run python scripts/run_grid.py --experiment dev-grid \
    --methods M0 M1 M2 M3 M4 M5 M6 M7 --attacks clean A1 A2 \
    --seeds $s --rounds 40 --lr 0.05 --z 1.0 --save-update-rounds 1 10 20 40 \
    --out results/dev_grid_s$s.jsonl
done
uv run python scripts/summarize.py                         # -> results/summary/*
cd report/progress && tectonic main.tex                    # -> report/progress/main.pdf
```

Run the seeds one after another: one 40-round run takes about 1.5 minutes on a
laptop RTX 4060, and parallel GPU jobs on an 8 GB card slow everything down.
`results/summary/abstract_numbers.tex` (numbers quoted in the abstract) is
written by hand from `results/summary/summary.json`; `summarize.py` does not
overwrite it. If a global model breaks down (non-finite weights or updates),
the run stops, records `diverged_round` and carries its last accuracy forward.

Every row of `results/*.jsonl` has a `run_id`; open it with
`uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.

Seeds: development 100–102 (calibration and preliminary results), final 0–7.
Randomness is split into separate streams (partition, attackers, initial
weights, selection, tie order); minibatch order depends only on (seed, round,
client), so the selection rule never changes training randomness.

## License

Code: MIT. Fashion-MNIST: MIT (Zalando Research).
