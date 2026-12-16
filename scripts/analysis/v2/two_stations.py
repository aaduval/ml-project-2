"""Does hearing the other station help, how should it be added, and is the gain real? No training (report/experiment_record.md).

    uv run python scripts/analysis/v2/two_stations.py two_stations_of_4 cnn_1hz+cnn_1hz_seed1+tcn_1hz+tcn_1hz_seed1

The runs are averaged (log-odds), smoothed over 30 s, then each station gets a part of the other one
(both_stations.Sum). The four numbers of the sum are chosen for each fold on the four other folds. Everything is scored
twice: with our labels, and with "strict" labels, where an aircraft that stays between 5 and 10 km of a station is no
longer don't-care but negative: an alarm at a station for an aircraft that only crosses the zone of the other one then
counts as false. Validation days only. The counts are kept under the given name.
"""

from __future__ import annotations

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from mix_and_smooth import mixed

from acras_v2.research.both_stations import Sum, add_other_station, at_other_station, smoothed
from acras_v2.evaluation import day_counts, load_labels
from acras_v2.research.runs import compare, recalls, save_counts, score, station_scores
from acras_v2.schema import DONT_CARE, NEGATIVE, POSITIVE
from acras_v2.models.training import fold_days, load_split

INF = np.inf
GRID = [Sum()] + [
    Sum(w, f, top, g)
    for w, f, top, g in itertools.product((0.5, 0.8, 1.2), (-4.0, -2.0, 0.0), (1.0, 3.0, INF), (-INF, -5.0))
    if top > f + 1
]


def strict(labels: pd.DataFrame) -> pd.DataFrame:
    """Don't-care seconds with a propeller within 10 km become negative, unless the same stretch enters the zone."""
    lab = labels["label"].to_numpy()
    new = labels["station"].ne(labels["station"].shift()).to_numpy() | np.r_[True, np.diff(labels["t"]) != 1]
    stretch = np.cumsum(new | np.r_[True, (lab[1:] == NEGATIVE) != (lab[:-1] == NEGATIVE)])
    enters = np.zeros(stretch[-1] + 1, bool)
    enters[stretch[lab == POSITIVE]] = True
    far = (lab == DONT_CARE) & (labels["prop_dist_m"] < 10_000).to_numpy() & ~enters[stretch]
    return labels.assign(label=np.where(far, NEGATIVE, lab).astype(lab.dtype))


_cache: dict = {}


def one(args: tuple[str, int, int]):
    runs, fold, i = args
    if (runs, fold) not in _cache:
        _cache.clear()
        labels, passages = load_labels(fold_days(load_split(), fold)[1])
        d = smoothed(mixed(runs.split("+"), fold))
        _cache[runs, fold] = d, at_other_station(d), labels, strict(labels), passages
    d, b, labels, hard, passages = _cache[runs, fold]
    x = add_other_station(d["x"].to_numpy(), b, GRID[i])
    out = d[["station", "t"]].assign(probability=1 / (1 + np.exp(-x)))
    return day_counts(out, labels, passages), day_counts(out, hard, passages)


def describe(title: str, x) -> None:
    print(f"  {title:14s} {score(x):.4f}", recalls(x).round(3), {s: round(v, 3) for s, v in station_scores(x).items()})
    for e in ("piston", "turboprop"):
        print(f"     {e:11s}", recalls(x, mask=lambda p, e=e: (p["engine"] == e).to_numpy()).round(3))


def main() -> None:
    name, runs = sys.argv[1:3]
    jobs = [(runs, k, i) for k in range(5) for i in range(len(GRID))]
    with ProcessPoolExecutor(10) as pool:
        res = list(pool.map(one, jobs, chunksize=max(1, len(GRID) // 2)))
    for view, title in enumerate(("our labels", "strict labels")):
        folds = [[res[k * len(GRID) + i][view] for i in range(len(GRID))] for k in range(5)]
        table = pd.DataFrame(GRID).assign(score=[score([f[i] for f in folds]) for i in range(len(GRID))])
        best = [
            int(np.argmax([score([f[i] for j, f in enumerate(folds) if j != k]) for i in range(len(GRID))]))
            for k in range(5)
        ]
        base, new = [f[0] for f in folds], [folds[k][i] for k, i in enumerate(best)]
        c = compare(new, base)
        print(f"\n=== {title}\nbest on all folds (optimistic):")
        print(table.sort_values("score", ascending=False).head(8).round(4).to_string(index=False))
        print("chosen per fold:", *[GRID[i] for i in best], sep="\n  ")
        describe("one station", base)
        describe("two stations", new)
        print(f"  gain {c.difference:+.4f} ({c.low:+.4f} to {c.high:+.4f}), folds {c.folds_better}/{c.n_folds}, "
              f"stations { {s: round(v, 3) for s, v in c.stations.items()} }, rule: {c.verdict}")  # fmt: skip
        if view == 0:
            save_counts(name, new)


if __name__ == "__main__":
    main()
