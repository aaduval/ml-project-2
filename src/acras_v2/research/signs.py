"""Does a passage leave a visible sign in the sound? One row per passage, used to choose the training examples.

    uv run python -m acras_v2.cli signs          # every fold and extra day, about 10 min

- direction: around the closest approach (±20 s), the LF azimuth correlogram points at the aircraft. Its counts are
  averaged at a constant angle from the true bearing; the aircraft's sector (±6°) must beat 24 of the 25 other sectors.
  By chance: about 1 passage in 13.
- line: during the passage, a narrow spectral line stands out (audibility.line_excess) in more than LINE_SHARE of the
  seconds, "standing out" meaning above the 95th percentile of the station's seconds without any aircraft nearby.
- faint: neither of the two. A passage with too little sound to tell is not faint.

Written to data/v2/packs/passages.parquet: station, day, start_t, end_t, engine, heard, direction, line, faint. No
address, and never a test day. The true bearing comes from the flight data and is used here only: no model sees it.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v2.aircraft_types import TypeTable
from acras_v2.api import RawCache, stations
from acras_v2.build import label_paths
from acras_v2.compact import DB_OFFSET, LF_LO_HZ, CompactDay, load_day, usable
from acras_v2.labels import (
    LabelConfig,
    build_tracks,
    emission_ranges,
    load_flight_rows,
    qnh_function,
    temperature_seconds,
    to_enu,
)
from acras_v2.meteo import grid_table, station_series
from acras_v2.packs import PACKS
from acras_v2.research.audibility import BAND_HZ, line_excess, smoothed_rows
from acras_v2.schema import NEGATIVE

log = logging.getLogger(__name__)

PASSAGES_FILE = PACKS / "passages.parquet"
AROUND_S = 20
MIN_SECONDS = 5
LINE_SHARE = 0.2
LINE_QUANTILE = 0.95
FAR_M = 6_000.0


def direction_points(azimuth: np.ndarray, bearing_deg: np.ndarray) -> bool:
    """azimuth: (n, 180) correlogram counts of n seconds, bins of 2°; bearing_deg: where the aircraft was, each
    second. True when the direction of the sound follows the aircraft."""
    x = azimuth.astype(np.float32)
    x -= np.median(x, axis=1, keepdims=True)
    b = np.round(np.asarray(bearing_deg) / 2).astype(int)
    at = x[np.arange(len(x))[:, None], (b[:, None] + np.arange(180)) % 180].mean(axis=0)  # count vs angle from it
    at = sum(np.roll(at, k) for k in range(-2, 3)) / 5
    sectors = np.array([at[np.arange(s - 3, s + 4) % 180].max() for s in range(0, 180, 7)])
    return bool((sectors[1:] >= sectors[0]).mean() <= 0.04)


def _bearings(track, station: dict, t: np.ndarray, sound_speed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Slant range (m) and bearing (degrees) of an aircraft at the emission of what is heard at each second of t."""
    e, n, u = to_enu(track, station)
    air = ~track.on_ground
    r, te = emission_ranges(track.t[air], e[air], n[air], u[air], t.astype(float), sound_speed)
    return r, np.degrees(np.arctan2(np.interp(te, track.t[air], e[air]), np.interp(te, track.t[air], n[air]))) % 360


def _rows(x: CompactDay) -> np.ndarray:
    """For each second of the day, its row in the stored hours; -1 when it is not stored or not usable."""
    out = np.full(86_400, -1)
    seconds = (x.hours.astype(int)[:, None] * 3600 + np.arange(3600)).ravel()
    good = usable(x).ravel()
    out[seconds[good]] = np.flatnonzero(good)
    return out


def _station_day(args: tuple[str, str]) -> tuple[pd.DataFrame, np.ndarray]:
    """Passages of a station-day with their direction sign and the line excess of their seconds, and the line excess of
    seconds without aircraft nearby (one in 30, 06:00 to 19:59 UTC)."""
    name, day = args
    d = date.fromisoformat(day)
    x = load_day(name, d)
    lp, pp = label_paths(name, d)
    p = pd.read_parquet(pp)
    if x is None or not len(x.hours):
        return p.iloc[:0].assign(day=day, direction=[], seconds=[], excess=[]), np.zeros(0, np.float32)
    labels = pd.read_parquet(lp, columns=["t", "label", "jet_dist_m", "heli_dist_m"])
    t0, row = int(labels["t"].iloc[0]), _rows(x)
    n = len(x.hours) * 3600
    a = BAND_HZ[0] - LF_LO_HZ
    lf = x.lf.reshape(n, -1)[:, a : a + BAND_HZ[1] - BAND_HZ[0] + 1].astype(np.int16) - DB_OFFSET
    bg = x.bg.reshape(-1, x.bg.shape[2])[:, a : a + lf.shape[1]]
    good, azimuth = usable(x).ravel(), x.dir.reshape(n, -1)[:, :180]

    def excess(rows: np.ndarray) -> np.ndarray:
        return line_excess(smoothed_rows(lf, good, rows), bg[rows // 60])

    second = np.arange(86_400)
    quiet = (
        (row >= 0)
        & (labels["label"].to_numpy() == NEGATIVE)
        & ~(labels["jet_dist_m"].to_numpy() < FAR_M)
        & ~(labels["heli_dist_m"].to_numpy() < FAR_M)
        & (second // 3600 >= 6)
        & (second // 3600 < 20)
        & (second % 30 == 0)
    )
    cache = RawCache()
    station = stations(cache)[name]
    series = station_series(grid_table(cache, d), station["latitude"], station["longitude"])
    tracks = {t.icao24: t for t in build_tracks(load_flight_rows(cache, d), TypeTable.load(), qnh_function(series))}
    speed = 331.3 + 0.606 * temperature_seconds(series, d, LabelConfig().default_temp_c)

    direction, seconds, excesses = [], [], []
    for q in p.itertuples():
        t = np.arange(max(q.start_t, t0), min(q.end_t, t0 + 86_399) + 1)
        r, bearing = _bearings(tracks[q.icao24], station, t, speed[t - t0])
        i = int(np.argmin(r))
        near = slice(max(0, i - AROUND_S), i + AROUND_S + 1)
        k = row[t - t0]
        ok = k[near] >= 0
        points = direction_points(azimuth[k[near][ok]], bearing[near][ok]) if ok.sum() >= MIN_SECONDS else None
        direction.append(points)
        seconds.append(int((k >= 0).sum()))
        excesses.append(excess(k[k >= 0]) if (k >= 0).any() else np.zeros(0, np.float32))
    return p.assign(day=day, direction=direction, seconds=seconds, excess=excesses), excess(row[quiet])


def build_signs(station_days: list[tuple[str, str]], path: Path = PASSAGES_FILE, workers: int = 6) -> pd.DataFrame:
    """Signs of every passage of the given station-days, written to path."""
    parts, quiet = [], {}
    with ProcessPoolExecutor(workers) as pool:
        for i, ((station, _), (p, q)) in enumerate(
            zip(station_days, pool.map(_station_day, station_days, chunksize=2), strict=True)
        ):
            parts.append(p)
            quiet.setdefault(station, []).append(q)
            if (i + 1) % 100 == 0 or i + 1 == len(station_days):
                log.info("signs %d/%d", i + 1, len(station_days))
    limit = {s: float(np.nanquantile(np.concatenate(q), LINE_QUANTILE)) for s, q in quiet.items()}
    log.info("line excess above %s dB stands out", {s: round(v, 1) for s, v in limit.items()})
    t = pd.concat([p for p in parts if len(p)], ignore_index=True)
    heard = t["seconds"] >= MIN_SECONDS
    share = np.array([np.mean(e > limit[s]) if len(e) else 0.0 for s, e in zip(t["station"], t["excess"], strict=True)])
    out = t[["station", "day", "start_t", "end_t", "engine"]].assign(
        heard=heard,
        direction=t["direction"].fillna(False).astype(bool),
        line=share > LINE_SHARE,
    )
    out["faint"] = heard & t["direction"].notna() & ~out["direction"] & ~out["line"]
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return out
