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


def _log_with_retry(experiment: str, name: str, cfg: RunConfig, res: RunResult, tries: int = 20) -> str:
    import random
    import time

    from mlflow.entities import Metric, Param
    from mlflow.tracking import MlflowClient

    last = None
    for attempt in range(tries):
        try:
            client = MlflowClient(TRACKING_URI)
            exp = client.get_experiment_by_name(experiment)
            exp_id = exp.experiment_id if exp else client.create_experiment(experiment)
            run = client.create_run(exp_id, run_name=name)
            rid = run.info.run_id
            ts = int(time.time() * 1000)
            metrics = [Metric("dev_acc", a, ts, r) for r, a in enumerate(res.dev_acc, start=1)]
            metrics += [Metric("test_acc", a, ts, r) for r, a in enumerate(res.test_acc, start=1)]
            scalars = {"final5_dev": res.final5_dev, "rare5_holdout_acc": res.rare5_holdout_acc,
                       "seconds": res.seconds, "partition_attempts": res.partition_attempts}
            if res.final5_test is not None:
                scalars["final5_test"] = res.final5_test
            if res.attackers_selected:
                scalars["frac_rounds_ge3_attackers"] = res.frac_rounds_ge3_attackers
            metrics += [Metric(k, float(v), ts, 0) for k, v in scalars.items()]
            params = [Param(k, str(v)) for k, v in cfg.as_params().items()]
            client.log_batch(rid, metrics=metrics, params=params)
            client.log_dict(rid, asdict(res), "result.json")
            client.set_terminated(rid)
            return rid
        except Exception as e:  # sqlite "database is locked" and similar transient errors
            last = e
            time.sleep(1 + random.random() * 3)
    raise RuntimeError(f"MLflow logging failed after {tries} tries") from last


def run_tracked(sim: Simulator, cfg: RunConfig, experiment: str, out_path: Path,
                update_dir: Path | None = None) -> dict:
    name = f"{cfg.method}-{cfg.attack}-s{cfg.seed}"
    # simulate first, then log everything in a few batched writes (safe with
    # several worker processes sharing the SQLite store)
    res: RunResult = sim.run(cfg, update_dir=update_dir)
    run_id = _log_with_retry(experiment, name, cfg, res)
    row = {"key": config_key(cfg), "run_id": run_id, "experiment": experiment, **asdict(res)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    return row
