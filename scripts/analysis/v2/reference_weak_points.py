"""Experiment 18: the new references (61 validation days) and where the CNN fails.

    uv run python scripts/analysis/v2/reference_weak_points.py

Reads the saved counts and detections of runs; trains nothing, opens no test day. Prints aggregate numbers only.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pandas as pd

from acras_v2.days import season
from acras_v2.research.errors import passages_at
from acras_v2.evaluation import DayCounts
from acras_v2.research.runs import compare, load_counts, of_station, recalls, score, station_scores
from acras_v2.models.training import load_split

SEEDS = ("cnn_61days", "cnn_61days_seed1", "cnn_61days_seed2")
BEFORE = ("cnn", "cnn_seed1", "cnn_seed2")
TREES, TREES_BEFORE = "lightgbm_61days", "lightgbm_extra"


def of_days(counts: list[DayCounts], keep: Callable[[str], bool]) -> list[DayCounts]:
    """The same counts on some of the days only: the thresholds are chosen again on these days."""
    out = []
    for c in counts:
        on = np.array([keep(d) for d in c.days])
        new = np.cumsum(on) - 1
        p = c.passages[on[c.passages["day"]]].reset_index(drop=True)
        p = p.assign(day=new[p["day"]])
        out.append(replace(c, days=c.days[on], false_alarms=c.false_alarms[:, on], station_days=c.station_days[:, on],
                           passages=p))  # fmt: skip
    return out


def line(name: str, counts: list[DayCounts]) -> dict:
    r = recalls(counts)
    s = station_scores(counts)
    return {"run": name, "score": score(counts), **{f"{q:g}/day": v for q, v in zip((1, 2, 5, 10, 20), r, strict=True)},
            "Sauverny": s["ACRAS1-8"], "Tannay": s["ACRAS2-8"],
            "passages": sum(len(c.passages) for c in counts)}  # fmt: skip


def show(title: str, rows: list[dict]) -> None:
    print(f"\n{title}\n{pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f'{v:.3f}')}")


def bins(column: str, edges: list[float], unit: str) -> dict[str, Callable]:
    return {
        f"{a:g} to {b:g} {unit}": lambda p, a=a, b=b: ((p[column] >= a) & (p[column] < b)).to_numpy()
        for a, b in zip(edges[:-1], edges[1:], strict=True)
    }


def main() -> None:
    old_days = set(load_split("44days")["folds"])
    new = {n: load_counts(n) for n in (TREES, *SEEDS)}
    before = {n: load_counts(n) for n in (TREES_BEFORE, *BEFORE)}

    show("All 61 days", [line(n, c) for n, c in new.items()])
    show("The 44 earlier days: new runs", [line(n, of_days(c, old_days.__contains__)) for n, c in new.items()])
    show("The 44 earlier days: first runs", [line(n, c) for n, c in before.items()])
    show("The 17 winter days", [line(n, of_days(c, lambda d: d not in old_days)) for n, c in new.items()])

    print("\nComparisons (variant - reference)")
    pairs = [(n, TREES) for n in SEEDS] + [(n, SEEDS[0]) for n in SEEDS[1:]]
    for a, b in pairs:
        c = compare(new[a], new[b])
        stations = ", ".join(f"{s} {v:+.3f}" for s, v in c.stations.items())
        print(f"{a} - {b}: {c.difference:+.3f} ({c.low:+.3f} to {c.high:+.3f}), {c.folds_better}/5 folds, {stations}")
    print("per fold:", {n: [round(score([c]), 3) for c in new[n]] for n in SEEDS})

    groups: dict[str, dict[str, Callable]] = {
        "engine": {e: lambda p, e=e: (p["engine"] == e).to_numpy() for e in ("piston", "turboprop")},
        "closest distance": bins("min_dist_m", [0, 1000, 2000, 3000, 4000, 5001], "m"),
        "elevation at the closest point": bins("elev_closest_deg", [0, 10, 15, 30, 60, 91], "°"),
        "duration": bins("duration_s", [0, 30, 60, 90, 120, 1e6], "s"),
        "pistons, distance": {
            k: lambda p, f=f: f(p) & (p["engine"] == "piston").to_numpy()
            for k, f in bins("min_dist_m", [0, 1500, 3000, 5001], "m").items()
        },
        "turboprops, distance": {
            k: lambda p, f=f: f(p) & (p["engine"] == "turboprop").to_numpy()
            for k, f in bins("min_dist_m", [0, 1500, 3000, 5001], "m").items()
        },
    }
    for title, masks in groups.items():
        rows = []
        for name, mask in masks.items():
            n = sum(int(mask(c.passages).sum()) for c in new[SEEDS[0]])
            per_seed = [recalls(new[s], mask=mask) for s in SEEDS]
            r = np.mean(per_seed, axis=0)
            spread = np.ptp([x.mean() for x in per_seed])
            missed = n * (1 - r[2])
            rows.append({"group": name, "passages": n, "mean of 5 rates": r.mean(), "spread over seeds": spread,
                         "found at 5/day": r[2], "missed at 5/day": missed, LGB: recalls(new[TREES], mask=mask).mean()})  # fmt: skip
        show(f"By {title} (mean of the 3 seeds)", rows)

    rows = []
    for s in ("DJF", "MAM", "JJA", "SON"):
        part = {n: of_days(new[n], lambda d, s=s: season(np.datetime64(d).astype(object)) == s) for n in SEEDS}
        stations = np.mean([[score(of_station(c, st)) for st in ("ACRAS1-8", "ACRAS2-8")] for c in part.values()], axis=0)
        rows.append({"season": s, "days": sum(len(c.days) for c in part[SEEDS[0]]),
                     "passages": sum(len(c.passages) for c in part[SEEDS[0]]),
                     "score": np.mean([score(c) for c in part.values()]), "Sauverny": stations[0],
                     "Tannay": stations[1]})  # fmt: skip
    print("\nMissed at 5 false alarms per station-day\n" + missed_table().to_string())
    show("By season (thresholds chosen again on the days of the season; mean of the 3 seeds)", rows)


def missed_table() -> pd.DataFrame:
    """Passages missed at 5 false alarms per station-day, by engine, distance and elevation (mean of the 3 seeds)."""
    parts = [passages_at(load_counts(s), 5.0) for s in SEEDS]
    p = parts[0].assign(missed=1 - np.mean([x["detected"].to_numpy() for x in parts], axis=0))
    far = np.where(p["min_dist_m"] >= 3000, "3 to 5 km", "under 3 km")
    low = np.where(p["elev_closest_deg"] < 10, "under 10°", "10° or more")
    g = p.groupby([p["engine"], pd.Series(far, name="distance"), pd.Series(low, name="elevation")])["missed"]
    t = pd.DataFrame({"passages": g.size(), "missed": g.sum().round(0), "missed_%": (100 * g.mean()).round(0)})
    t["share of all missed_%"] = (100 * g.sum() / p["missed"].sum()).round(0)
    return t.astype(int)


LGB = "LightGBM, mean of 5 rates"

if __name__ == "__main__":
    main()
