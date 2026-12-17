"""Where a run fails: passages it misses and false alarms it makes, at a given false alarm rate.

    uv run python -m acras_v2.cli errors lightgbm

Each fold uses its own threshold, as in the score. Only validation days are read.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v2.evaluation import aircraft_of, evaluate_tables, load_labels
from acras_v2.models.training import fold_days, load_split
from acras_v2.research.runs import RUNS_DATA, Counts, _pick, load_counts, split_name

NEAR_M = 5_000.0


def fold_thresholds(counts: Counts, rate: float) -> list[float]:
    """Threshold of each fold at the given false alarm rate (above every detection if none respects it)."""
    out = []
    for c in counts:
        k = int(_pick((c.false_alarms.sum(axis=(0, 1)) / c.station_days.sum())[None, :], rate)[0])
        out.append(float(c.thresholds[k]) if k < len(c.thresholds) else float("inf"))
    return out


def passages_at(counts: Counts, rate: float) -> pd.DataFrame:
    """Every scorable passage of the validation days, with `detected` at the given rate and its fold."""
    th = fold_thresholds(counts, rate)
    parts = [
        c.passages.assign(detected=c.passages["p_max"] >= t, fold=k)
        for k, (c, t) in enumerate(zip(counts, th, strict=True))
    ]
    return pd.concat(parts, ignore_index=True)


def false_alarms_at(name: str, counts: Counts, rate: float, folder: Path = RUNS_DATA) -> pd.DataFrame:
    """Every false alarm of the validation days at the given rate (columns of evaluation.top_false_alarms + fold)."""
    parts = []
    for k, t in enumerate(fold_thresholds(counts, rate)):
        det = pd.read_parquet(folder / name / f"fold{k}.parquet")
        r = evaluate_tables(det, *load_labels(counts[k].days.tolist()), threshold=min(t, 1.0), top_k=10**6)
        parts.append(r.top_false_alarms.assign(fold=k))
    return pd.concat(parts, ignore_index=True)


def recall_table(p: pd.DataFrame, by: pd.Series, label: str) -> pd.DataFrame:
    g = p.groupby([by.rename(label), "station"], observed=True)["detected"]
    t = pd.DataFrame({"passages": g.size(), "detected_%": (100 * g.mean()).round(0)}).unstack("station")
    return t.astype("Int64")


def error_tables(name: str, rate: float = 5.0) -> dict[str, pd.DataFrame]:
    """Tables of the error analysis, by title. Aggregate numbers only."""
    counts = load_counts(name)
    p = passages_at(counts, rate)
    split = load_split(split_name(counts))
    known = [aircraft_of([date.fromisoformat(d) for d in fold_days(split, k)[0]]) for k in range(len(counts))]
    p["aircraft"] = [
        "seen in training" if a in known[k] else "new" for a, k in zip(p["icao24"], p["fold"], strict=True)
    ]
    top = p["type_designator"].value_counts().index[:8]
    out = {
        "Passages detected, by elevation at closest approach (degrees)": recall_table(
            p, pd.cut(p["elev_closest_deg"], [0, 10, 15, 30, 60, 91], right=False), "elevation"
        ),
        "Passages detected, by closest distance (km)": recall_table(
            p, pd.cut(p["min_dist_m"] / 1000, [0, 1, 2, 3, 4, 5.01], right=False), "distance"
        ),
        "Passages detected, by engine": recall_table(p, p["engine"], "engine"),
        "Passages detected, by aircraft type": recall_table(
            p, p["type_designator"].where(p["type_designator"].isin(top), "other"), "type"
        ),
        "Passages detected, by duration (s)": recall_table(
            p, pd.cut(p["duration_s"], [0, 10, 30, 60, 90, 1e6], right=False), "duration"
        ),
        "Passages detected, aircraft seen in training or not": recall_table(p, p["aircraft"], "aircraft"),
    }
    fa = false_alarms_at(name, counts, rate)
    jet, heli = fa["min_jet_dist_m"] < NEAR_M, fa["min_heli_dist_m"] < NEAR_M
    fa["near"] = np.select([heli, jet], ["helicopter within 5 km", "jet within 5 km"], "neither")
    fa["utc"] = pd.cut((fa["start_t"] % 86_400) / 3600, [0, 5, 9, 13, 17, 21, 24], right=False)
    n = fa.groupby(["near", "station"]).size().unstack(fill_value=0)
    out["False alarms, by aircraft nearby"] = n
    out["False alarms, by hour (UTC)"] = fa.groupby(["utc", "station"], observed=False).size().unstack(fill_value=0)
    per_day = fa.groupby(["station", fa["start_t"] // 86_400]).size()
    out["False alarms per station-day, most loaded days"] = (
        per_day.rename("false_alarms").reset_index(level=0).groupby("station")["false_alarms"]
        .agg(["max", "median", "sum"]).astype(int)
    )  # fmt: skip
    out["False alarm length (s)"] = (
        fa.groupby("station")["duration_s"].describe()[["25%", "50%", "75%", "max"]].round(0)
    )
    return out
