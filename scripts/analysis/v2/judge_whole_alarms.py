"""Second stage on whole alarms: do the height, the length and the context of an alarm say more than its smoothed level?

    uv run python scripts/analysis/v2/judge_whole_alarms.py cnn_base cnn_base_seed1

The first stage is smoothed (mean of the log-odds over the last 30 s) and cut into alarms at a low threshold. A logistic
regression trained on the alarms of the four other folds then judges each alarm: peak, mean, length, level over 2 minutes,
and how agitated the hour before was. Compared with the 30 s mean alone. An alarm is judged once it is over, so a live
detector would answer later. Validation days only.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from acras_v2.evaluation import day_counts, load_labels
from acras_v2.research.runs import RUNS_DATA, compare_seeds, recalls, score
from acras_v2.schema import NEGATIVE
from acras_v2.models.second_stage import log_odds
from acras_v2.models.training import fold_days, load_split

KEYS = ["station", "t"]
LOW = -1.5  # smoothed log-odds above which an alarm starts
JOIN_S = 6
FEATURES = ["peak", "raw", "mean", "long", "q75", "logdur", "loghigh", "busy"]


def alarms_of(args: tuple[str, int]):
    """Seconds with the number of their alarm (-1: none), the table of the alarms, and the labels of the fold."""
    run, k = args
    labels, passages = load_labels(fold_days(load_split(), k)[1])
    d = pd.read_parquet(RUNS_DATA / run / f"fold{k}.parquet").sort_values(KEYS, ignore_index=True)
    d["x"] = log_odds(d["probability"].to_numpy())
    stretch = ((d["t"].diff() != 1) | (d["station"] != d["station"].shift())).cumsum()
    for name, span in (("s", 30), ("s120", 120)):
        d[name] = d.groupby(stretch)["x"].rolling(span, min_periods=1).mean().to_numpy()
    d = d.merge(labels[[*KEYS, "label"]], on=KEYS)
    i = np.flatnonzero(d["s"] > LOW)
    far = (np.diff(d["t"].to_numpy()[i]) > JOIN_S) | (d["station"].to_numpy()[i][1:] != d["station"].to_numpy()[i][:-1])
    number = np.full(len(d), -1)
    number[i] = np.cumsum(np.r_[True, far]) - 1
    d["alarm"] = number
    g = d[d["alarm"] >= 0].groupby("alarm")
    e = pd.DataFrame({"station": g["station"].first(), "t0": g["t"].min(), "t1": g["t"].max(), "peak": g["s"].max(),
                      "raw": g["x"].max(), "mean": g["x"].mean(), "long": g["s120"].max(), "q75": g["x"].quantile(0.75)})  # fmt: skip
    e["logdur"] = np.log(e["t1"] - e["t0"] + 1)
    e["loghigh"] = np.log1p((d["x"] > 2).groupby(d["alarm"]).sum().reindex(e.index))
    busy, truth = np.zeros(len(e)), np.full(len(e), np.nan)
    for s, q in e.groupby("station"):
        t0, t1, level = q["t0"].to_numpy(), q["t1"].to_numpy(), np.r_[0, np.cumsum(q["peak"] - LOW)]
        busy[q.index] = np.log1p(level[np.arange(len(q))] - level[np.searchsorted(t0, t0 - 3600)])
        p = passages[passages["station"] == s]
        a, b = p["start_t"].to_numpy() - 10, p["end_t"].to_numpy() + 10
        truth[q.index] = ((t0[:, None] <= b) & (t1[:, None] >= a)).any(axis=1)
    unknown = (d["label"] != NEGATIVE).groupby(d["alarm"]).any().reindex(e.index).to_numpy()
    truth[(truth == 0) & unknown] = np.nan  # touches only don't-care seconds
    return d[[*KEYS, "s", "alarm"]], e.assign(busy=busy, truth=truth), (labels, passages)


def counts_of(args):
    d, judged, labels = args
    z = np.where(d["alarm"] >= 0, np.r_[judged, 0][d["alarm"]], -12 + 0.1 * np.clip(d["s"], -10, 0))
    return [day_counts(d[KEYS].assign(probability=1 / (1 + np.exp(-x))), *labels) for x in (z, d["s"])]


def main() -> None:
    judged, smoothed = [], []
    with ProcessPoolExecutor(5) as pool:
        for run in sys.argv[1:]:
            parts, jobs = list(pool.map(alarms_of, [(run, k) for k in range(5)])), []
            for k in range(5):
                rows = pd.concat([parts[j][1] for j in range(5) if j != k]).dropna(subset=["truth"])
                m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=1000))
                m.fit(rows[FEATURES], rows["truth"])
                jobs.append((parts[k][0], m.decision_function(parts[k][1][FEATURES]), parts[k][2]))
            res = list(pool.map(counts_of, jobs))
            judged.append([a for a, _ in res])
            smoothed.append([b for _, b in res])
            for title, c in (("alarms judged", judged[-1]), ("30 s mean", smoothed[-1])):
                print(f"{run:16s} {title:14s} {score(c):.3f}", recalls(c).round(2))
    c = compare_seeds(judged, smoothed)
    print(f"alarms judged against the 30 s mean: {c.difference:+.3f} ({c.low:+.3f} to {c.high:+.3f}), "
          f"{c.folds_better}/5 folds, keep: {c.verdict}")  # fmt: skip


if __name__ == "__main__":
    main()
