"""MLflow logging and resumable JSONL result files.

Every result row stores the MLflow run ID, so each number in the paper can be
traced back to a tracked run.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow  # noqa: E402

from .fl import RunConfig, RunResult, Simulator  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"


def config_key(cfg: RunConfig) -> str:
    return f"{cfg.method}|{cfg.attack}|seed{cfg.seed}|T{cfg.rounds}|lr{cfg.lr}|z{cfg.z}|a{cfg.alpha}"


def load_done(path: Path) -> dict[str, dict]:
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["key"]] = row
    return done


def run_tracked(sim: Simulator, cfg: RunConfig, experiment: str, out_path: Path,
                update_dir: Path | None = None) -> dict:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(experiment)
    name = f"{cfg.method}-{cfg.attack}-s{cfg.seed}"
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(cfg.as_params())
        steps: list[tuple[int, float]] = []
        res: RunResult = sim.run(cfg, on_round=lambda r, a, _t: steps.append((r, a)),
                                 update_dir=update_dir)
        for r, a in steps:
            mlflow.log_metric("dev_acc", a, step=r)
        for r, a in enumerate(res.test_acc, start=1):
            mlflow.log_metric("test_acc", a, step=r)
        mlflow.log_metrics({
            "final5_dev": res.final5_dev,
            "rare5_holdout_acc": res.rare5_holdout_acc,
            "seconds": res.seconds,
            "partition_attempts": res.partition_attempts,
        })
        if res.final5_test is not None:
            mlflow.log_metric("final5_test", res.final5_test)
        if res.attackers_selected:
            mlflow.log_metric("frac_rounds_ge3_attackers", res.frac_rounds_ge3_attackers)
        mlflow.log_dict(asdict(res), "result.json")
        run_id = run.info.run_id
    row = {"key": config_key(cfg), "run_id": run_id, "experiment": experiment, **asdict(res)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    return row
