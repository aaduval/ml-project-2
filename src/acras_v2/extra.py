"""The extra hours: every remaining hour with a propeller passage, for training only
(report/2_what_worked_what_failed.md, step 1).

    uv run python -m acras_v2.cli download extra --dry-run              # the list, no network
    uv run python -m acras_v2.cli download extra --pistons-only         # about 36 GB of traffic
    uv run python -m acras_v2.cli download extra                        # everything, about 150 GB of traffic
    uv run python -m acras_v2.cli download extra --helicopters --with-noon-gaps   # hard negatives

A passage counts if its day is not one of the 60 days and is more than one day away from every test day, and its station
was recording during the 10 s probe at noon. `--with-noon-gaps` also takes the days when it was not: hours
without sound are dropped later, when the compact files are built. We take the hours of each passage, the 10 minutes
before it (the background needs them) and one minute after.

`--helicopters` takes instead the hours when a helicopter is within 5 km of a station: hard negatives (rotor blades make
tones like a propeller), with the same rules. Hours already downloaded are skipped.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v2.compact import BG_PAST_S
from acras_v2.config import DERIVED
from acras_v2.models.training import OTHER_AIRCRAFT_M, _gap_days

log = logging.getLogger(__name__)

PERIOD_PASSAGES = DERIVED / "period_passages.parquet"
AFTER_S = 60
MB_PER_REQUEST = 24.7  # 2,762 requests received 68.2 GB
HELICOPTER_PASSES = DERIVED / "helicopter_passes.parquet"
AIRCRAFT_TABLES = DERIVED / "aircraft"  # one table per day of the feasibility run: every aircraft near a station
HELI_MERGE_S = 60  # helicopter seconds less than this apart belong to one pass


def period_passages(path: Path = PERIOD_PASSAGES) -> pd.DataFrame:
    """Passages of every day with complete flight data, from the raw cache with the current label rule. Computed once:
    delete the file after a change of the rule."""
    if not path.exists():
        from acras_v2.aircraft_types import TypeTable
        from acras_v2.api import RawCache
        from acras_v2.days import feasibility_day
        from acras_v2.labels import flight_hours_cached

        cache, types, parts = RawCache(), TypeTable.load(), []
        for d in sorted(date.fromisoformat(p.name) for p in (cache.root / "flights").iterdir()):
            if flight_hours_cached(cache, d) == 24 and cache.meteo(d).exists():
                parts.append(feasibility_day(cache, types, d)[1].drop(columns=["icao24"]))
                log.info("passages of %s", d)
        pd.concat(parts, ignore_index=True).to_parquet(path, index=False)
    return pd.read_parquet(path)


def intervals(t: np.ndarray, merge_s: int = HELI_MERGE_S) -> tuple[np.ndarray, np.ndarray]:
    """First and last second of each run of sorted seconds t, runs closer than merge_s joined."""
    if t.size == 0:
        return t[:0], t[:0]
    cut = np.flatnonzero(np.diff(t) > merge_s)
    return np.r_[t[0], t[cut + 1]], np.r_[t[cut], t[-1]]


def _helicopter_day(day: str) -> pd.DataFrame:
    """Passes of a helicopter within 5 km of each station during one day, at the time their sound arrives."""
    from acras_v2.aircraft_types import TypeTable
    from acras_v2.api import RawCache, stations
    from acras_v2.labels import (
        LabelConfig,
        build_tracks,
        label_station_day,
        load_flight_rows,
        qnh_function,
        temperature_seconds,
    )
    from acras_v2.meteo import grid_table, station_series

    cache, types, d = RawCache(), TypeTable.load(), date.fromisoformat(day)
    rows, grid, parts = load_flight_rows(cache, d), grid_table(cache, d), []
    for name, st in stations(cache).items():
        series = station_series(grid, st["latitude"], st["longitude"])
        temp = temperature_seconds(series, d, LabelConfig().default_temp_c)
        lab = label_station_day(build_tracks(rows, types, qnh_function(series)), name, st, d, temp).labels
        start, end = intervals(lab["t"].to_numpy()[lab["heli_dist_m"].to_numpy() < OTHER_AIRCRAFT_M])
        parts.append(pd.DataFrame({"station": name, "start_t": start, "end_t": end}))
    return pd.concat(parts, ignore_index=True).assign(day=day)


def helicopter_passes(path: Path = HELICOPTER_PASSES, workers: int = 6) -> pd.DataFrame:
    """Helicopter passes within 5 km on every day with complete flight data where the feasibility run saw one.
    Computed once (labels of those days, in parallel); delete the file after a change of the label rule."""
    if not path.exists():
        from acras_v2.api import RawCache
        from acras_v2.labels import flight_hours_cached

        cache, days = RawCache(), []
        for f in sorted(AIRCRAFT_TABLES.glob("*.parquet")):
            a = pd.read_parquet(f, columns=["cls", "min_dist_m"])
            d = date.fromisoformat(f.stem)
            if ((a["cls"] == "helicopter") & (a["min_dist_m"] < OTHER_AIRCRAFT_M)).any() and (
                flight_hours_cached(cache, d) == 24 and cache.meteo(d).exists()
            ):
                days.append(f.stem)
        log.info("helicopter passes: labelling %d days", len(days))
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_helicopter_day, days))
        out = pd.concat(parts, ignore_index=True)
        out.assign(engine="helicopter").to_parquet(path, index=False)
    return pd.read_parquet(path)


def extra_passages(
    passages: pd.DataFrame, split: dict, coverage: pd.DataFrame, with_noon_gaps: bool = False
) -> pd.DataFrame:
    """The passages we may add to the training set. coverage: one row per day, one boolean column per station."""
    up = coverage.assign(day=coverage["day"].astype(str)).set_index("day")
    recording = {(s, d) for s in up.columns for d in up.index[up[s].fillna(False).astype(bool)]}
    closed = set(split["train"]) | set(split["test"]) | _gap_days(split["test"])
    ok = [
        d not in closed and (with_noon_gaps or (s, d) in recording)
        for s, d in zip(passages["station"], passages["day"], strict=True)
    ]
    return passages[ok].reset_index(drop=True)


def station_hours(passages: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Hours to download: station, day, hour, piston. Hours needed by a piston come first. In each of the two groups the
    station-days are in random order, so a download stopped early still covers the whole period."""
    need: dict[tuple[str, int], bool] = {}
    for s, a, b, engine in passages[["station", "start_t", "end_t", "engine"]].itertuples(index=False):
        for h in range((a - BG_PAST_S) // 3600, (b + AFTER_S) // 3600 + 1):
            need[s, h] = need.get((s, h), False) or engine == "piston"
    out = pd.DataFrame([(s, h, p) for (s, h), p in need.items()], columns=["station", "h", "piston"])
    out["day"] = np.datetime_as_string((out["h"].to_numpy() // 24).astype("datetime64[D]"))
    out["hour"] = out["h"] % 24
    station_days = out[["station", "day"]].drop_duplicates().sort_values(["station", "day"])
    station_days["order"] = np.random.default_rng(seed).permutation(len(station_days))
    out = out.merge(station_days, on=["station", "day"])
    out = out.sort_values(["piston", "order", "hour"], ascending=[False, True, True])
    return out[["station", "day", "hour", "piston"]].reset_index(drop=True)
