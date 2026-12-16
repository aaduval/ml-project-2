"""Every run under three ways of grouping seconds into alarms, then smoothing and averages under each. No training.

    python scripts/analysis/v2/scoring_rules.py

The 44 scored validation days. Writes data/v2/derived/compare_approaches/rules_{runs,smoothing}.csv; does not touch the results
table. Smoothing: mean of the log-odds over the last n seconds, past only, restarted after a missing second.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np
import pandas as pd

from acras_v2.config import DERIVED
from acras_v2.evaluation import EVERY_RUN, MERGED, MERGED_MIN_3, OPERATING_POINTS, day_counts, load_labels
from acras_v2.research.runs import RUNS_CSV, RUNS_DATA, compare, load_counts, recalls, score
from acras_v2.models.training import fold_days, load_split

OUT = DERIVED / "compare_approaches"
RULES = {"every run": EVERY_RUN, "merged 5 s": MERGED, "merged 5 s, min 3 s": MERGED_MIN_3}
SMOOTHED = ("cnn", "lightgbm_extra")
SECONDS = (3, 5, 10, 20, 30)
AVERAGES = {
    "3 seeds": ("cnn", "cnn_seed1", "cnn_seed2"),
    "cnn + lightgbm": ("cnn", "lightgbm_extra"),
    "3 seeds + lightgbm": ("cnn", "cnn_seed1", "cnn_seed2", "lightgbm_extra"),
}


def log_odds(p) -> np.ndarray:
    q = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    return np.log(q / (1 - q))


def smooth(d: pd.DataFrame, n: int) -> pd.DataFrame:
    """Detections replaced by the mean log-odds of the last n seconds."""
    d = d.sort_values(["station", "t"], ignore_index=True)
    piece = ((d["t"].diff() != 1) | (d["station"] != d["station"].shift())).cumsum()
    x = pd.Series(log_odds(d["probability"])).groupby(piece).rolling(n, min_periods=1).mean().to_numpy()
    return d.assign(probability=1 / (1 + np.exp(-x)))


def detections(name: str, k: int) -> pd.DataFrame:
    return pd.read_parquet(RUNS_DATA / name / f"fold{k}.parquet")


def averaged(names: tuple[str, ...], k: int) -> pd.DataFrame:
    table = detections(names[0], k)[["station", "t"]]
    for n in names:
        table = table.merge(detections(n, k).rename(columns={"probability": n}), on=["station", "t"])
    x = np.mean([log_odds(table[n]) for n in names], axis=0)
    return table[["station", "t"]].assign(probability=1 / (1 + np.exp(-x)))


def one_fold(k: int) -> dict:
    labels = load_labels([date.fromisoformat(d) for d in fold_days(load_split("44days"), k)[1]])
    out = {}
    runs = list(pd.read_csv(RUNS_CSV)["name"])
    variants = {n: (lambda n=n: detections(n, k)) for n in runs}
    variants |= {f"{n}, smoothed {s} s": (lambda n=n, s=s: smooth(detections(n, k), s)) for n in SMOOTHED for s in SECONDS}
    variants |= {n: (lambda v=v: averaged(v, k)) for n, v in AVERAGES.items()}
    for name, make in variants.items():
        d = make()
        for r, rule in RULES.items():
            out[name, r] = day_counts(d, *labels, rule=rule)
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        folds = list(pool.map(one_fold, range(5)))
    counts = {key: [f[key] for f in folds] for key in folds[0]}
    check = load_counts("cnn")
    print("same as the results table for cnn:", round(score(counts["cnn", "every run"]), 4), round(score(check), 4))
    rows = []
    for (name, rule), c in counts.items():
        base = "cnn" if not name.startswith("lightgbm_extra, smoothed") else "lightgbm_extra"
        line = [rule, name, *recalls(c), score(c)]
        try:
            x = compare(c, counts[base, rule])
            line += [x.difference, x.low, x.high, x.folds_better]
        except ValueError:  # another window length: not the same passages scored
            line += [score(c) - score(counts[base, rule]), np.nan, np.nan, np.nan]
        rows.append(line)
    names = [f"at_{r:g}" for r in OPERATING_POINTS]
    table = pd.DataFrame(rows, columns=["rule", "run", *names, "score", "vs_base", "low", "high", "folds"])
    table.to_csv(OUT / "rules_runs.csv", index=False)
    for r, t in table.groupby("rule", sort=False):
        print(f"\n{r}\n{t.drop(columns='rule').round(3).to_string(index=False)}")
