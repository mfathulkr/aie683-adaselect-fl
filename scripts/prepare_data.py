"""Download Fashion-MNIST (MD5-verified), write the fixed split manifest and
estimate the Dirichlet acceptance rate. Run once: uv run python scripts/prepare_data.py"""
import json
from pathlib import Path

from adaselect import data, partition

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    raw = ROOT / "data" / "raw"
    data.download(raw)
    ds = data.load(raw)
    split = data.stratified_split(ds.train_y)
    data.write_manifest(split, ds.train_y, ROOT / "data" / "split_manifest")
    ty, hy = ds.train_y[split["client_train"]], ds.train_y[split["client_holdout"]]
    rates = {str(a): partition.acceptance_rate(ty, hy, alpha=a, draws=2000, seed=0) for a in (0.1, 1.0)}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "partition_acceptance.json").write_text(
        json.dumps({"draws": 2000, "min_train": 200, "min_holdout": 20, "n_clients": 20,
                    "acceptance_rate": rates}, indent=2), encoding="utf-8")
    print("split sizes:", {k: len(v) for k, v in split.items()}, "acceptance:", rates)
