"""One detector for the area of both stations: is there a propeller in the zone of either one? No training.

    uv run python scripts/analysis/v2/one_area.py cnn_1hz+cnn_1hz_seed1+tcn_1hz+tcn_1hz_seed1

A fairer test of listening together than scripts/analysis/v2/two_stations.py: every rule is scored on the same single output and
the same labels, so none can gain by ringing where a station does not care. A second is positive when a propeller is in
the zone of a station, negative when it is negative at both, don't-care otherwise. An aircraft that crosses both zones is one
passage. The base is the highest of the two outputs; the sums add a part of the lower one. weight chosen on the four
other folds. Scored with our labels and with the strict ones (two_stations.strict).
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from mix_and_smooth import mixed
from two_stations import strict

from acras_v2.research.both_stations import Sum, add_other_station, smoothed
from acras_v2.evaluation import day_counts, load_labels
from acras_v2.research.runs import compare, recalls, score
from acras_v2.schema import DONT_CARE, NEGATIVE, POSITIVE
from acras_v2.models.training import fold_days, load_split

GRID = [Sum()] + [Sum(w, f, t) for w in (0.3, 0.6, 1.0) for f in (-6.0, -4.0, -2.0, 0.0) for t in (1.0, 3.0, np.inf)]


def area(labels: pd.DataFrame, passages: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    a, b = (labels[labels["station"] == s].set_index("t") for s in sorted(labels["station"].unique()))
    t = a.index.union(b.index)
    la, lb = (x["label"].reindex(t).fillna(DONT_CARE).to_numpy() for x in (a, b))
    lab = np.where((la == POSITIVE) | (lb == POSITIVE), POSITIVE,
                   np.where((la == NEGATIVE) & (lb == NEGATIVE), NEGATIVE, DONT_CARE))  # fmt: skip
    near = {c: np.fmin(a[c].reindex(t), b[c].reindex(t)).to_numpy()
            for c in ("prop_dist_m", "any_dist_m", "jet_dist_m", "heli_dist_m")}  # fmt: skip
    out = pd.DataFrame({"station": "AREA", "t": t, "label": lab.astype(np.int8), **near})
    p = passages.sort_values(["icao24", "start_t"], ignore_index=True)
    new = p["icao24"].ne(p["icao24"].shift()) | (p["start_t"] > p.groupby("icao24")["end_t"].cummax().shift() + 60)
    g = p.groupby(new.cumsum())
    one = g.first().assign(start_t=g["start_t"].min(), end_t=g["end_t"].max(), min_dist_m=g["min_dist_m"].min())
    return out, one.assign(station="AREA", duration_s=one["end_t"] - one["start_t"] + 1).reset_index(drop=True)


def one_fold(args: tuple[str, int]):
    runs, fold = args
    labels, passages = load_labels(fold_days(load_split(), fold)[1])
    d = smoothed(mixed(runs.split("+"), fold))
    both = d.pivot(index="t", columns="station", values="x")
    high, low = np.nanmax(both.to_numpy(), axis=1), np.nanmin(both.to_numpy(), axis=1)
    low[both.isna().any(axis=1).to_numpy()] = np.nan
    views = [area(labels, passages), area(strict(labels), passages)]
    out = []
    for rule in GRID:
        x = add_other_station(high, low, rule)
        det = pd.DataFrame({"station": "AREA", "t": both.index, "probability": 1 / (1 + np.exp(-x))})
        out.append([day_counts(det, *v) for v in views])
    return out


def main() -> None:
    with ProcessPoolExecutor(5) as pool:
        res = list(pool.map(one_fold, [(sys.argv[1], k) for k in range(5)]))
    for v, title in enumerate(("our labels", "strict labels")):
        table = [score([res[k][i][v] for k in range(5)]) for i in range(len(GRID))]
        best = [int(np.argmax([score([res[j][i][v] for j in range(5) if j != k]) for i in range(len(GRID))]))
                for k in range(5)]  # fmt: skip
        base, new = [r[0][v] for r in res], [res[k][i][v] for k, i in enumerate(best)]
        c = compare(new, base)
        print(f"\n=== {title}: {sum(len(x.passages) for x in base)} passages of the area")
        for i in np.argsort(table)[::-1][:5]:
            print("  ", round(table[i], 4), GRID[i])
        for name, x in (("highest of both", base), ("sum", new)):
            print(f"  {name:16s} {score(x):.4f}", recalls(x).round(3), "pistons",
                  recalls(x, mask=lambda p: (p["engine"] == "piston").to_numpy()).round(3))  # fmt: skip
        print(f"  gain {c.difference:+.4f} ({c.low:+.4f} to {c.high:+.4f}), folds {c.folds_better}/5; chosen", best)


if __name__ == "__main__":
    main()
