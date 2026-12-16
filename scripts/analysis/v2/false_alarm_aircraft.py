"""Which aircraft are near the false alarms: kinds, types and distance, against ordinary moments of the same days.

    uv run python scripts/analysis/v2/false_alarm_aircraft.py        # after false_alarm_audio.py list <runs>

For each alarm of data/v2/false_alarm_audio/list.csv, and for five random negative moments of the same station-day, every
aircraft within 12 km (slant range when its sound left). Prints aggregates only: types, never addresses. Question: are the
jets near the false alarms jets, or propellers with a wrong type? An aircraft type that is far more common near the
alarms than at random moments deserves a look. Validation days only.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from acras_v2.aircraft_types import TypeTable
from acras_v2.api import RawCache, stations
from acras_v2.build import label_paths
from acras_v2.config import DATA, MAX_TRACK_GAP_S
from acras_v2.labels import build_tracks, elevation_deg, emission_ranges, load_flight_rows, qnh_function, to_enu
from acras_v2.meteo import grid_table, station_series
from acras_v2.schema import NEGATIVE

LIST, NEAR_M, N_RANDOM = DATA / "false_alarm_audio" / "list.csv", 12_000.0, 5


def day_rows(args: tuple[str, list[tuple]]) -> list[dict]:
    day, alarms = args
    d, cache = date.fromisoformat(day), RawCache()
    station = stations(cache)
    grid = grid_table(cache, d)
    first = next(iter(station.values()))
    tracks = build_tracks(load_flight_rows(cache, d), TypeTable.load(),
                          qnh_function(station_series(grid, first["latitude"], first["longitude"])))  # fmt: skip
    rng, moments = np.random.default_rng(0), []
    for st, start, end, rate in alarms:
        moments.append((st, start, end, rate))
        lab = pd.read_parquet(label_paths(st, d)[0], columns=["t", "label"])
        free = lab["t"][(lab["label"] == NEGATIVE) & ((lab["t"] % 86_400) // 3600 == (start % 86_400) // 3600)]
        if len(free):
            for t in rng.choice(free, size=min(N_RANDOM, len(free)), replace=False):
                moments.append((st, int(t), int(t) + end - start, np.nan))
    out = []
    for st, start, end, rate in moments:
        t = np.arange(start, end + 1, dtype=float)
        best = {}
        for k in tracks:
            air = ~k.on_ground
            if air.sum() < 2 or k.t[air][0] > end or k.t[air][-1] < start - 60:
                continue
            e, n, u = to_enu(k, station[st])
            r, te = emission_ranges(k.t[air], e[air], n[air], u[air], t, np.full(len(t), 340.0))
            i = np.clip(np.searchsorted(k.t[air], te), 1, air.sum() - 1)
            between = (k.t[air][i] - k.t[air][i - 1] <= MAX_TRACK_GAP_S) & (te >= k.t[air][0]) & (te <= k.t[air][-1])
            r = np.where(between, r, np.nan)  # nothing is known of an aircraft between two distant positions
            if not np.isfinite(r).any() or np.nanmin(r) > NEAR_M:
                continue
            i = int(np.nanargmin(r))
            height = float(np.interp(te[i], k.t[air], u[air]))
            if not best or r[i] < best["km"] * 1000:
                best = {"cls": k.cls, "type": k.type_designator, "description": k.description, "source": k.type_source,
                        "km": float(r[i]) / 1000, "elevation": float(elevation_deg(np.array([height]), r[i : i + 1])[0]),
                        "height_m": height}  # fmt: skip
        out.append({"station": st, "rate": rate, "start_t": start, "seconds": end - start + 1, **(best or {"cls": "none"})})
    return out


def main() -> None:
    t = pd.read_csv(LIST)
    t["day"] = [datetime.fromtimestamp(x, UTC).date().isoformat() for x in t["start_t"]]
    jobs = [(d, list(g[["station", "start_t", "end_t", "rate"]].itertuples(index=False, name=None))) for d, g in t.groupby("day")]
    with ProcessPoolExecutor(8) as pool:
        r = pd.DataFrame([x for part in pool.map(day_rows, jobs) for x in part])
    r["what"] = np.where(r["rate"].isna(), "random", np.where(r["rate"] <= 1, "alarms up to 1/day", "alarms 1 to 5/day"))
    print(r.groupby("what").size(), "\n")
    r["ring"] = pd.cut(r["km"], [0, 5, 8, 12]).astype(str).where(r["km"].notna(), "no aircraft")
    print((pd.crosstab([r["cls"], r["ring"]], r["what"], normalize="columns") * 100).round(1).to_string(), "\n")
    near = r[(r["km"] < 8) & r["cls"].ne("none")]
    print("how the type was found (within 8 km):\n", (pd.crosstab(near["source"], near["what"], normalize="columns") * 100).round(1))
    a, b = near[near["what"] != "random"], near[near["what"] == "random"]
    n_a, n_b = (r["what"] != "random").sum(), (r["what"] == "random").sum()
    c = pd.DataFrame({"alarms": a["type"].fillna("?").value_counts(), "random": b["type"].fillna("?").value_counts()}).fillna(0)
    c["sure"] = near[near["what"] == "alarms up to 1/day"]["type"].fillna("?").value_counts()
    c["times more"] = ((c["alarms"] + 0.5) / n_a / ((c["random"] + 0.5) / n_b)).round(1)
    info = near.drop_duplicates("type").assign(type=lambda x: x["type"].fillna("?")).set_index("type")[["cls", "description"]]
    print(c.join(info).sort_values("alarms", ascending=False).head(30).to_string())
    r.to_parquet(DATA / "false_alarm_audio" / "aircraft.parquet")


if __name__ == "__main__":
    main()
