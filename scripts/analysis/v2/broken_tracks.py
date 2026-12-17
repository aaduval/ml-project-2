"""Are some false alarms aircraft whose track is broken? Alarms against random moments of the same station, day and hour.

    uv run python scripts/analysis/v2/broken_tracks.py        # after false_alarm_audio.py list <runs>

The labels know an aircraft only between two positions received less than 60 s apart, and leave out a short time after a track
stops (LabelConfig.track_edge_dc_s). An aircraft flies on after its last position. For each false alarm of
data/v2/false_alarm_audio/list.csv and for random negative moments: was there a propeller (or an aircraft of unknown type) whose
track started or stopped within 1, 2, 5 or 10 min, close enough to be within 5 km of the station at that moment, at its own
speed? If the share is the same for the alarms and the random moments, broken tracks explain nothing. Aggregates only.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from acras_v2.aircraft_types import PROPELLER, UNKNOWN, TypeTable
from acras_v2.api import RawCache, stations
from acras_v2.build import label_paths
from acras_v2.config import DATA, MAX_TRACK_GAP_S
from acras_v2.labels import build_tracks, load_flight_rows, segments, to_enu
from acras_v2.schema import NEGATIVE

LIST, MINUTES, N_RANDOM = DATA / "false_alarm_audio" / "list.csv", (1, 2, 5, 10), 10
ZONE_M, HIGHEST_M, SLOWEST_MS = 5000.0, 4500.0, 40.0


def edges(tracks, place: dict) -> np.ndarray:
    """(time, distance, speed, +1 when the track stops there or -1 when it starts) of every airborne end of a track that
    is close enough to matter and low enough to be heard."""
    out = []
    for k in tracks:
        if k.cls not in (PROPELLER, UNKNOWN):
            continue
        e, n, u = to_enu(k, place)
        r = np.sqrt(e * e + n * n + u * u)
        for a, b in segments(k.t, MAX_TRACK_GAP_S):
            speed = SLOWEST_MS
            if b > a:
                speed = max(SLOWEST_MS, min(150.0, float(np.median(np.hypot(np.diff(e[a : b + 1]), np.diff(n[a : b + 1])) /
                                                                   np.maximum(np.diff(k.t[a : b + 1]), 1)))))  # fmt: skip
            for i, sign in ((a, -1), (b, 1)):
                if not k.on_ground[i] and r[i] < 60_000 and u[i] < HIGHEST_M:
                    out.append((k.t[i], r[i], speed, sign))
    return np.array(out).reshape(-1, 4)


def day_rows(args: tuple[str, list[tuple]]) -> list[dict]:
    day, alarms = args
    d, cache = date.fromisoformat(day), RawCache()
    place, tracks = stations(cache), build_tracks(load_flight_rows(cache, d), TypeTable.load())
    at = {s: edges(tracks, place[s]) for s in {a[0] for a in alarms}}
    rng, moments = np.random.default_rng(0), []
    for st, start, end, rate in alarms:
        moments.append((st, start, end, rate))
        lab = pd.read_parquet(label_paths(st, d)[0], columns=["t", "label"])
        free = lab["t"][(lab["label"] == NEGATIVE) & ((lab["t"] % 86_400) // 3600 == (start % 86_400) // 3600)]
        if len(free):
            moments += [(st, int(t), int(t) + end - start, np.nan) for t in rng.choice(free, size=min(N_RANDOM, len(free)), replace=False)]
    out = []
    for st, start, end, rate in moments:
        t, r, v, sign = at[st].T
        wait = np.where(sign > 0, np.maximum(end - t, 0), np.maximum(t - start, 0))  # seconds flown without any position
        row = {"what": "random" if np.isnan(rate) else "1 per day" if rate <= 1 else "1 to 5 per day", "day": day}
        for m in MINUTES:
            on_time = np.where(sign > 0, t <= end, t >= start) & (wait <= 60 * m)
            row[f"{m} min"] = bool((on_time & (r <= ZONE_M + v * wait)).any())
        out.append(row)
    return out


def main() -> None:
    t = pd.read_csv(LIST)
    t["day"] = [datetime.fromtimestamp(x, UTC).date().isoformat() for x in t["start_t"]]
    jobs = [(d, list(g[["station", "start_t", "end_t", "rate"]].itertuples(index=False, name=None))) for d, g in t.groupby("day")]
    with ProcessPoolExecutor(8) as pool:
        r = pd.DataFrame([x for part in pool.map(day_rows, jobs) for x in part])
    cols = [f"{m} min" for m in MINUTES]
    print((r.groupby("what")[cols].mean() * 100).round(1).assign(moments=r.groupby("what").size()).to_string())
    days, rng = r["day"].unique(), np.random.default_rng(0)
    a, b = r[r["what"] != "random"], r[r["what"] == "random"]
    for c in cols:
        x, y = (q.groupby("day")[c].agg(["sum", "size"]).reindex(days, fill_value=0).to_numpy(float) for q in (a, b))
        pick = rng.integers(0, len(days), (2000, len(days)))
        d = x[pick].sum(1)[:, 0] / x[pick].sum(1)[:, 1] - y[pick].sum(1)[:, 0] / y[pick].sum(1)[:, 1]
        print(f"{c}: alarms minus random {100 * (a[c].mean() - b[c].mean()):+.1f} points "
              f"({100 * np.quantile(d, 0.025):+.1f} to {100 * np.quantile(d, 0.975):+.1f})")  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
