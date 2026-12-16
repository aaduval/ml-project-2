"""When does an alarm detect a passage? Recall and chance hits of several rules, for the first CNN and the new one. No training.

    python scripts/analysis/v2/hit_rules.py

The 26 common days, alarms merged up to 5 s and at least 3 s long, each fold at the threshold that gives 5 (or 10) false
alarms per station-day. An alarm detects a passage when it overlaps the rule's window around it. Chance hits: the same
with every alarm of the station-day shifted by 10 to 60 minutes (20 shifts, wrapped within the day).
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from compare_approaches import load_detections  # noqa: E402

from acras_v2.config import DERIVED  # noqa: E402
from acras_v2.evaluation import MERGED_MIN_3, _alarms, day_counts, load_labels  # noqa: E402

MODELS = ("first_cnn", "cnn")
RULES = ("passage", "passage +-10 s", "closest approach -15 to +35 s", "within 10 km +-10 s")
SHIFTS_S = [s * m * 60 for m in np.linspace(10, 60, 10).round() for s in (-1, 1)]
DAY = 86_400


def windows(passages: pd.DataFrame, labels: pd.DataFrame) -> dict[str, np.ndarray]:
    """First and last second of each rule's window, one row per passage."""
    a, b = passages["start_t"].to_numpy(float), passages["end_t"].to_numpy(float)
    near, zone = np.empty(len(a)), np.full((len(a), 2), np.nan)
    by = {k: g.sort_values("t") for k, g in labels.groupby(["station", labels["t"] // DAY])}
    truth = {}
    for i, p in enumerate(passages.itertuples()):
        g = by[p.station, p.start_t // DAY]
        t, r = g["t"].to_numpy(), g["prop_dist_m"].to_numpy()
        s = slice(np.searchsorted(t, p.start_t), np.searchsorted(t, p.end_t, "right"))
        near[i] = t[s][np.nanargmin(r[s])]
        d = str(np.datetime64(int(p.start_t) // DAY, "D"))
        if d not in truth:
            q = pd.read_parquet(DERIVED / "first_truth" / f"{d}.parquet")
            truth[d] = q.assign(icao24=q["pass_id"].str.split("|").str[1].str.lower())
        q = truth[d]
        q = q[(q["station"] == p.station) & (q["icao24"] == str(p.icao24).lower())]
        q = q[(q["arr_start"] <= p.end_t + 5) & (q["arr_end"] >= p.start_t - 5)]
        if len(q):
            zone[i] = q["arr_start"].min() - 10, q["arr_end"].max() + 10
    print(f"passages without the zone of the first approach: {int(np.isnan(zone[:, 0]).sum())} of {len(a)}")
    lost = np.isnan(zone[:, 0])
    zone[lost] = np.c_[a, b][lost]
    return {
        "passage": np.c_[a, b],
        "passage +-10 s": np.c_[a - 10, b + 10],
        "closest approach -15 to +35 s": np.c_[near - 15, near + 35],
        "within 10 km +-10 s": zone,
    }


def hits(passages: pd.DataFrame, w: np.ndarray, start: dict, end: dict, shift: float = 0) -> np.ndarray:
    """Passages whose window overlaps an alarm of the same station-day (alarms shifted, wrapped within the day)."""
    out = np.zeros(len(passages), bool)
    keys = list(zip(passages["station"], passages["start_t"] // DAY, strict=True))
    for key in set(keys):
        if key not in start:
            continue
        i = np.array([k == key for k in keys])
        t0 = key[1] * DAY
        s = (start[key] - t0 + shift) % DAY + t0
        e = s + (end[key] - start[key])
        out[i] = ((s[None] <= w[i, 1:2]) & (e[None] >= w[i, 0:1])).any(axis=1)
    return out


if __name__ == "__main__":
    dets, days = load_detections()
    rows = []
    folds = []
    for k, v in enumerate(days):
        labels, passages = load_labels([date.fromisoformat(d) for d in v])
        folds.append((labels, passages, windows(passages, labels)))
    for n in MODELS:
        for rate in (5, 10):
            real, chance, high, length = {r: [] for r in RULES}, {r: [] for r in RULES}, [], {r: [] for r in RULES}
            for k, (labels, passages, w) in enumerate(folds):
                d = dets[n][k]
                c = day_counts(d, labels, passages, rule=MERGED_MIN_3)
                fa = c.false_alarms.sum(axis=(0, 1)) / c.station_days.sum()
                th = c.thresholds[np.flatnonzero(fa > rate)[-1] + 1]
                start, end = {}, {}
                for key, g in d.groupby(["station", d["t"] // DAY]):
                    t = g["t"].to_numpy()
                    s, e = _alarms(g["probability"].to_numpy() >= th, t, MERGED_MIN_3)
                    start[key], end[key] = t[s], t[e]
                high.append(passages["elev_closest_deg"].to_numpy() >= 15)
                for r in RULES:
                    real[r].append(hits(passages, w[r], start, end))
                    chance[r].append(np.mean([hits(passages, w[r], start, end, x) for x in SHIFTS_S], axis=0))
                    length[r].append(w[r][:, 1] - w[r][:, 0] + 1)
            h = np.concatenate(high)
            for r in RULES:
                x, y = np.concatenate(real[r]), np.concatenate(chance[r])
                rows.append([rate, n, r, np.median(np.concatenate(length[r])), x.mean(), y.mean(), x[h].mean(), y[h].mean()])
    cols = ["fa_per_day", "model", "rule", "window_s", "recall", "chance", "recall_15deg", "chance_15deg"]
    table = pd.DataFrame(rows, columns=cols)
    table.to_csv(DERIVED / "compare_approaches" / "hit_rules.csv", index=False)
    print(table.round(3).to_string(index=False))
