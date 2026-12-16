"""Does a threshold that follows the last hour help, as radars do? No training (report/experiment_record.md).

    uv run python scripts/analysis/v2/adaptive_threshold.py cnn_1hz+cnn_1hz_seed1+tcn_1hz+tcn_1hz_seed1

The runs are averaged (log-odds) and smoothed over 30 s. Then each second loses a part of the agitation of the past:
x - share * max(q - rest, 0), where q is a quantile of the same output over the past `span`, the last 5 minutes left out
so that a passage does not hide itself, and rest is the usual value of q (its median over the fold).
Settings chosen for each fold on the four others. Validation days only.
"""

from __future__ import annotations

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from mix_and_smooth import mixed

from acras_v2.evaluation import day_counts, load_labels
from acras_v2.research.runs import compare, recalls, score, station_scores
from acras_v2.models.training import fold_days, load_split

STEP, SKIP_S = 10, 300
GRID = [(0.0, 3600, 0.9)] + list(itertools.product((0.15, 0.3, 0.6), (1800, 3600, 7200), (0.8, 0.95, 0.99)))


def agitation(d: pd.DataFrame, span: int, q: float) -> np.ndarray:
    """Quantile q of x over the seconds from t - SKIP_S - span to t - SKIP_S (one in STEP); NaN without 10 min of it."""
    out = np.full(len(d), np.nan)
    for _, rows in d.groupby("station").indices.items():
        t, x = d["t"].to_numpy()[rows], d["x"].to_numpy()[rows]
        grid = pd.Series(np.nan, index=np.arange(t[0] // STEP, t[-1] // STEP + 1))
        keep = t % STEP == 0
        grid.loc[t[keep] // STEP] = x[keep]
        r = grid.rolling(span // STEP, min_periods=600 // STEP).quantile(q).shift(SKIP_S // STEP)
        out[rows] = r.loc[t // STEP].to_numpy()
    return out


def one(args: tuple[str, int]):
    runs, fold = args
    labels = load_labels(fold_days(load_split(), fold)[1])
    d = mixed(runs.split("+"), fold).sort_values(["station", "t"], ignore_index=True)
    stretch = ((d["t"].diff() != 1) | (d["station"] != d["station"].shift())).cumsum()
    d["x"] = d.groupby(stretch)["x"].rolling(30, min_periods=1).mean().to_numpy()
    seen, out = {}, []
    for share, span, q in GRID:
        if (span, q) not in seen:
            a = agitation(d, span, q)
            seen[span, q] = np.nan_to_num(np.maximum(a - np.nanmedian(a), 0))
        p = 1 / (1 + np.exp(-(d["x"] - share * seen[span, q])))
        out.append(day_counts(d[["station", "t"]].assign(probability=p), *labels))
    return out


def main() -> None:
    with ProcessPoolExecutor(5) as pool:
        res = list(pool.map(one, [(sys.argv[1], k) for k in range(5)]))
    table = pd.DataFrame(GRID, columns=["share", "span", "q"])
    table["score"] = [score([r[i] for r in res]) for i in range(len(GRID))]
    table["at 1 per day"] = [recalls([r[i] for r in res])[0] for i in range(len(GRID))]
    print(table.sort_values("score", ascending=False).head(10).round(4).to_string(index=False), "\nwithout:", table["score"][0])
    best = [int(np.argmax([score([r[i] for j, r in enumerate(res) if j != k]) for i in range(len(GRID))])) for k in range(5)]
    new, base = [res[k][i] for k, i in enumerate(best)], [r[0] for r in res]
    c = compare(new, base)
    print("chosen", [GRID[i] for i in best], f"\n{score(base):.4f} -> {score(new):.4f}", recalls(base).round(3), recalls(new).round(3), station_scores(new))
    print(f"gain {c.difference:+.4f} ({c.low:+.4f} to {c.high:+.4f}), folds {c.folds_better}/5, {c.stations}, {c.verdict}")


if __name__ == "__main__":
    main()
