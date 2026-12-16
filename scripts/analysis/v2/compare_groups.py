"""Where a change helps and where it hurts: the score of each group of passages, the change against its base.

    uv run python scripts/analysis/v2/compare_groups.py cnn_summer cnn_summer_seed1 --to cnn_61days cnn_61days_seed1

Mean over the seeds. Reads saved counts only: no training, no test day. For reading, never for deciding: with this many
groups, some move by luck.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from reference_weak_points import bins, of_days

from acras_v2.days import season
from acras_v2.research.runs import load_counts, recalls, score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--to", nargs="+", required=True)
    args = ap.parse_args()
    new, old = [load_counts(n) for n in args.runs], [load_counts(n) for n in args.to]

    r = {"base": np.mean([recalls(c) for c in old], axis=0), "change": np.mean([recalls(c) for c in new], axis=0)}
    print(pd.DataFrame(r, index=["1/day", "2/day", "5/day", "10/day", "20/day"]).T.round(3).to_string(), "\n")

    def engine(name):
        return lambda p: (p["engine"] == name).to_numpy()

    masks = {"piston": engine("piston"), "turboprop": engine("turboprop")}
    masks |= bins("min_dist_m", [0, 2000, 3000, 5001], "m") | bins("elev_closest_deg", [0, 10, 15, 30, 91], "°")
    masks |= bins("duration_s", [0, 30, 60, 1e6], "s")
    masks["piston, 3 km or more, under 10°"] = lambda p: (
        (p["engine"] == "piston") & (p["min_dist_m"] >= 3000) & (p["elev_closest_deg"] < 10)
    ).to_numpy()
    rows = []
    for name, mask in masks.items():
        a, b = (np.mean([recalls(c, mask=mask).mean() for c in x]) for x in (new, old))
        rows.append((name, sum(int(mask(c.passages).sum()) for c in old[0]), b, a, a - b))
    for s, title in (("DJF", "winter"), ("MAM", "spring"), ("JJA", "summer"), ("SON", "autumn")):

        def keep(d, s=s):
            return season(np.datetime64(d).astype(object)) == s

        a, b = (np.mean([score(of_days(c, keep)) for c in x]) for x in (new, old))
        rows.append((f"{title} (own thresholds)", sum(len(c.passages) for c in of_days(old[0], keep)), b, a, a - b))
    t = pd.DataFrame(rows, columns=["group", "passages", "base", "change", "difference"])
    print(t.to_string(index=False, float_format=lambda v: f"{v:+.3f}" if abs(v) < 0.2 else f"{v:.3f}"))


if __name__ == "__main__":
    main()
