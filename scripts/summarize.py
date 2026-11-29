"""Summaries, paired comparisons and figures from results/dev_grid_*.jsonl.

Primary measure (proposal): for each method and seed, average clean accuracy
over the final five rounds under each attack and take the lower of the two
attack averages. Primary comparison: M4 - M1. Here everything is computed on
the development-validation split with development seeds (preliminary).

    uv run python scripts/summarize.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "summary"
METHODS = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]
LABELS = {"M0": "Mean (all)", "M1": "Trimmed mean (all)", "M2": "Random K", "M3": "Krum-score K",
          "M4": "AdaSelect", "M5": "AdaSelect $-q$", "M6": "AdaSelect $-d$", "M7": "AdaSelect $-g$"}
ATTACKS = ["clean", "A1", "A2"]


def load() -> pd.DataFrame:
    rows = []
    for p in sorted((ROOT / "results").glob("dev_grid_s*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                c = r["config"]
                rows.append({"method": c["method"], "attack": c["attack"], "seed": int(c["seed"]),
                             "final5_dev": r["final5_dev"], "dev_acc": r["dev_acc"], "run_id": r["run_id"],
                             "rare5_holdout_acc": r["rare5_holdout_acc"],
                             "att_sel_mean": float(np.mean(r["attackers_selected"])) if r["attackers_selected"] else np.nan,
                             "frac_ge3": r["frac_rounds_ge3_attackers"], "seconds": r["seconds"],
                             "attempts": r["partition_attempts"], "sizes": r["client_sizes"],
                             "diverged_round": r.get("diverged_round"),
                             "sel_counts": r["selection_counts"], "rare5": r["rare5_clients"],
                             "rounds": int(c["rounds"])})
    return pd.DataFrame(rows)


def paired(df_w: pd.DataFrame, a: str, b: str) -> dict:
    d = (df_w[a] - df_w[b]).dropna()
    n = len(d)
    mean = float(d.mean())
    if n > 1:
        half = float(stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n))
    else:
        half = float("nan")
    return {"contrast": f"{a}-{b}", "n_seeds": n, "mean_pp": 100 * mean,
            "ci95_pp": [100 * (mean - half), 100 * (mean + half)], "per_seed_pp": (100 * d).round(2).tolist()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    if df.empty:
        raise SystemExit("no dev_grid results yet")
    n_seeds = df.seed.nunique()

    # Table 1: mean +- sd of final-5 dev accuracy by method x condition
    tab = df.pivot_table(index="method", columns="attack", values="final5_dev", aggfunc=["mean", "std", "count"])
    tab.to_csv(OUT / "final5_dev_by_method_attack.csv")

    # worst-case over the two attacks per (method, seed)
    att = df[df.attack.isin(["A1", "A2"])].pivot_table(index=["seed"], columns=["method", "attack"], values="final5_dev")
    worst = pd.DataFrame({m: att[m].min(axis=1) for m in METHODS if m in att.columns.get_level_values(0)})
    worst.to_csv(OUT / "worst_attack_final5_dev.csv")
    contrasts = [paired(worst, "M4", "M1")] + [paired(worst, m, "M1") for m in ("M5", "M3", "M0", "M2", "M6", "M7")]
    clean = df[df.attack == "clean"].pivot_table(index="seed", columns="method", values="final5_dev")
    clean_contrasts = [paired(clean, m, "M1") for m in METHODS if m != "M1" and m in clean.columns]

    sel = df[df.method.isin(METHODS[2:])].groupby(["method", "attack"])[["att_sel_mean", "frac_ge3"]].mean()
    # concentration of selection in clean runs: clients never selected, share of the 10 most selected
    conc = {}
    for m in METHODS[2:]:
        sub = df[(df.method == m) & (df.attack == "clean")]
        never = [int((np.asarray(c) == 0).sum()) for c in sub.sel_counts]
        top10 = [float(np.sort(c)[::-1][:10].sum() / np.sum(c)) for c in sub.sel_counts]
        rare_rate = [float(np.asarray(c)[list(r5)].mean() / T) for c, r5, T in zip(sub.sel_counts, sub.rare5, sub.rounds)]
        conc[m] = {"never_selected_per_seed": never, "top10_share": float(np.mean(top10)),
                   "rare5_selection_rate": float(np.mean(rare_rate))}
    sel.to_csv(OUT / "attacker_selection.csv")
    rare = df.pivot_table(index="method", columns="attack", values="rare5_holdout_acc", aggfunc="mean")
    rare.to_csv(OUT / "rare5_holdout_acc.csv")
    timing = df.groupby("method")["seconds"].median()

    sizes = df.drop_duplicates("seed")[["seed", "attempts", "sizes"]]
    part = [{"seed": int(r.seed), "attempts": int(r.attempts), "min_size": int(min(r.sizes)),
             "max_size": int(max(r.sizes))} for r in sizes.itertuples()]

    summary = {
        "n_runs": len(df), "seeds": sorted(df.seed.unique().tolist()), "split": "development-validation",
        "mean_final5_dev": {m: {a: float(df[(df.method == m) & (df.attack == a)].final5_dev.mean())
                                for a in ATTACKS} for m in METHODS},
        "sd_final5_dev": {m: {a: float(df[(df.method == m) & (df.attack == a)].final5_dev.std(ddof=1))
                              for a in ATTACKS} for m in METHODS},
        "worst_attack_mean": {m: float(worst[m].mean()) for m in worst.columns},
        "primary_and_secondary_contrasts": contrasts,
        "clean_contrasts": clean_contrasts,
        "attacker_selection": {f"{m}|{a}": v for (m, a), v in sel.to_dict(orient="index").items()},
        "rare5_holdout_acc": rare.to_dict(orient="index"),
        "median_seconds_per_run": timing.to_dict(),
        "selection_concentration_clean": conc,
        "partition": part,
        "diverged_runs": [f"{r.method}|{r.attack}|{r.seed}@{int(r.diverged_round)}" for r in df.itertuples()
                          if r.diverged_round is not None and not pd.isna(r.diverged_round)],
        "run_ids": {f"{r.method}|{r.attack}|{r.seed}": r.run_id for r in df.itertuples()},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    acc = json.loads((ROOT / "results" / "partition_acceptance.json").read_text(encoding="utf-8"))
    rate = acc["acceptance_rate"]["0.1"]
    sent = (f"with $\\alpha=0.1$, {100 * rate:.1f}\\% of 2,000 independent draws are accepted. "
            "For development seeds " + "/".join(str(p["seed"]) for p in part) + " the accepted allocation was draw "
            + "/".join(str(p["attempts"]) for p in part) + ", and client training sets range from "
            + ", ".join(f"{p['min_size']}--{p['max_size']}" for p in part) + " images.")
    (OUT / "partition_sentence.tex").write_text(sent, encoding="utf-8")

    # LaTeX table for the report
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Method & Clean & A1 & A2 & Worst attack \\", r"\midrule"]
    for m in METHODS:
        cells = []
        for a in ATTACKS:
            s = df[(df.method == m) & (df.attack == a)].final5_dev
            cells.append(f"{100 * s.mean():.1f} $\\pm$ {100 * s.std(ddof=1):.1f}" if len(s) else "--")
        w = worst[m] if m in worst else pd.Series(dtype=float)
        cells.append(f"{100 * w.mean():.1f}" if len(w) else "--")
        lines.append(f"{m} {LABELS[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_main.tex").write_text("\n".join(lines), encoding="utf-8")

    # attackers among the K selected updates per round (mean over rounds and seeds)
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Method & \multicolumn{2}{c}{A1} & \multicolumn{2}{c}{A2} \\",
             r" & mean & $\geq 3$ (\%) & mean & $\geq 3$ (\%) \\", r"\midrule"]
    for m in METHODS[2:]:
        cells = []
        for a in ("A1", "A2"):
            if (m, a) in sel.index:
                v = sel.loc[(m, a)]
                cells += [f"{v.att_sel_mean:.2f}", f"{100 * v.frac_ge3:.0f}"]
            else:
                cells += ["--", "--"]
        lines.append(f"{m} {LABELS[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_attsel.tex").write_text("\n".join(lines), encoding="utf-8")

    # timing table (median seconds per 40-round run; used to budget the final runs)
    # (maxima are not shown: a few early runs shared the GPU with other jobs and are inflated)
    lines = [r"\begin{tabular}{lc}", r"\toprule", r"Method & Median s/run \\", r"\midrule"]
    for m in METHODS:
        s = df[df.method == m].seconds
        if len(s):
            lines.append(f"{m} {LABELS[m]} & {s.median():.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_timing.tex").write_text("\n".join(lines), encoding="utf-8")

    # Figure: mean dev-accuracy curves
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True)
    colors = plt.cm.tab10(np.arange(8))
    for ax, a in zip(axes, ATTACKS):
        for i, m in enumerate(METHODS):
            sub = df[(df.method == m) & (df.attack == a)]
            if sub.empty:
                continue
            curve = np.mean(np.stack(sub.dev_acc.values), axis=0)
            ax.plot(np.arange(1, len(curve) + 1), 100 * curve, label=m, color=colors[i],
                    lw=1.8 if m in ("M1", "M4") else 1.0, ls="-" if m in ("M0", "M1", "M4") else "--")
        ax.set_title({"clean": "Clean", "A1": "A1 (reversed)", "A2": "A2 (ALIE, z=1)"}[a])
        ax.set_xlabel("Round")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Dev-val accuracy (%)")
    axes[-1].legend(fontsize=7, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "curves.pdf")
    fig.savefig(OUT / "curves.png", dpi=150)
    print(json.dumps({k: summary[k] for k in ("n_runs", "worst_attack_mean", "primary_and_secondary_contrasts")}, indent=1))
    print(f"{n_seeds} seeds")


if __name__ == "__main__":
    main()
