"""Smoothing and the average of 3 seeds together, and how late the alarm comes. No training.

    python scripts/analysis/v2/smoothing_delay.py

Delay: first second of the passage at or above the threshold, minus the first second of the passage, over the passages
detected, at 5 false alarms per station-day (merged alarms, each fold with its own threshold).
Writes data/v2/derived/compare_approaches/smoothing_delay.csv.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from scoring_rules import OUT, averaged, detections, smooth  # noqa: E402

from acras_v2.evaluation import MERGED, MERGED_MIN_3, OPERATING_POINTS, day_counts, load_labels
from acras_v2.research.runs import compare, recalls, score
from acras_v2.models.training import fold_days, load_split

SEEDS = ("cnn", "cnn_seed1", "cnn_seed2")
LENGTHS = (1, 5, 10, 20, 30, 45, 60)
RULES = {"merged 5 s": MERGED, "merged 5 s, min 3 s": MERGED_MIN_3}


def delays(d: pd.DataFrame, passages: pd.DataFrame, threshold: float) -> list[float]:
    """Seconds from the start of each detected passage to its first second at or above the threshold."""
    above = d[d["probability"] >= threshold]
    out = []
    for st, p in passages.groupby("station"):
        t = np.sort(above.loc[above["station"] == st, "t"].to_numpy())
        i = np.searchsorted(t, p["start_t"].to_numpy())
        ok = i < t.size
        first = t[i[ok]]
        out += (first - p["start_t"].to_numpy()[ok])[first <= p["end_t"].to_numpy()[ok]].tolist()
    return out


def one_fold(k: int) -> dict:
    labels, passages = load_labels([date.fromisoformat(d) for d in fold_days(load_split("44days"), k)[1]])
    base = {"1 seed": detections("cnn", k), "3 seeds": averaged(SEEDS, k)}
    out = {}
    for who, d in base.items():
        for n in LENGTHS:
            x = smooth(d, n)
            for r, rule in RULES.items():
                c = day_counts(x, labels, passages, rule=rule)
                late = []
                if rule == MERGED:
                    rate = c.false_alarms.sum(axis=(0, 1)) / c.station_days.sum()
                    late = delays(x, passages, c.thresholds[np.flatnonzero(rate > 5)[-1] + 1])
                out[who, n, r] = (c, late)
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        folds = list(pool.map(one_fold, range(5)))
    rows = []
    for who, n, r in folds[0]:
        c, ref = [f[who, n, r][0] for f in folds], [f["1 seed", 1, r][0] for f in folds]
        x, late = compare(c, ref), np.concatenate([f[who, n, r][1] for f in folds])
        q = np.percentile(late, [50, 90]) if late.size else [np.nan, np.nan]
        rows.append([r, who, n, *recalls(c), score(c), x.difference, x.low, x.high, x.folds_better, *q])
    names = [f"at_{v:g}" for v in OPERATING_POINTS]
    cols = ["rule", "model", "smoothing_s", *names, "score", "gain", "low", "high", "folds", "delay_med", "delay_p90"]
    table = pd.DataFrame(rows, columns=cols).sort_values(["rule", "model", "smoothing_s"])
    table.to_csv(OUT / "smoothing_delay.csv", index=False)
    print(table.round(3).to_string(index=False))
