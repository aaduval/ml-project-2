"""Meteo download and reduction: nearest grid point per station, one parquet per day."""

import logging
import math
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from acras_v1.api import AuthError, fetch_meteo
from acras_v1.config import Config

log = logging.getLogger(__name__)

DAY_S = 86400
EARTH_RADIUS_KM = 6371.0
CURRENT_FIELDS = {
    "temperature_c": "temperature_2m",
    "wind_speed_kmh": "wind_speed_10m",
    "wind_dir_deg": "wind_direction_10m",
    "gusts_kmh": "wind_gusts_10m",
    "humidity_pct": "relative_humidity_2m",
    "pressure_hpa": "surface_pressure",
    "cloud_cover_pct": "cloud_cover",
}
COLS = ["station", "ts", *CURRENT_FIELDS]


def _empty() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object" if c == "station" else "float64") for c in COLS})


def _great_circle_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (
        math.sin((p2 - p1) / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def _grid_frame(rows: list[dict]) -> pd.DataFrame:
    """Successful GRID records as a flat frame (grid point = top-level lat/lon)."""
    out = []
    for r in rows:
        content = r.get("content")
        if r.get("kind") != "GRID" or not r.get("success") or not content:
            continue
        current = content.get("current") or {}
        rec = {
            "glat": r["latitude"],
            "glon": r["longitude"],
            "ts": float(datetime.fromisoformat(r["dateTime"]).timestamp()),
        }
        rec.update({col: current.get(src) for col, src in CURRENT_FIELDS.items()})
        out.append(rec)
    return pd.DataFrame(out)


def reduce_meteo(rows: list[dict], cfg: Config) -> pd.DataFrame:
    """Per station, the series of the nearest GRID point; failed/PROFILE records dropped."""
    grid = _grid_frame(rows)
    if grid.empty:
        return _empty()
    points = grid[["glat", "glon"]].drop_duplicates()
    parts = []
    for name, st in cfg.stations.items():
        dist = [_great_circle_km(st.lat, st.lon, la, lo) for la, lo in zip(points["glat"], points["glon"], strict=True)]
        best = points.iloc[min(range(len(dist)), key=dist.__getitem__)]
        sel = grid[(grid["glat"] == best["glat"]) & (grid["glon"] == best["glon"])]
        parts.append(sel.assign(station=name))
    out = pd.concat(parts, ignore_index=True)
    out = out.drop_duplicates(["station", "ts"])
    out = out.astype({c: "float64" for c in CURRENT_FIELDS})
    return out[COLS].sort_values(["station", "ts"], ignore_index=True)


def _meteo_dir(cfg: Config) -> Path:
    return cfg.data_dir() / "raw" / "meteo"


def _day_path(cfg: Config, day: date) -> Path:
    return _meteo_dir(cfg) / f"{day.isoformat()}.parquet"


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def download_meteo(
    client: Any, start_day: date, end_day: date, cfg: Config
) -> tuple[int, int]:
    """Fetch and store [start_day, end_day) one day at a time; return (fetched, failed).

    Days whose parquet already exists are skipped. A failed day is logged and left
    missing (a rerun retries it); AuthError aborts.
    """
    fetched = failed = 0
    day = start_day
    while day < end_day:
        path = _day_path(cfg, day)
        if not path.exists():
            a = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp())
            try:
                rows = fetch_meteo(client, a, a + DAY_S)
            except AuthError:
                raise
            except RuntimeError as e:
                log.error("meteo %s failed: %s", day, e)
                failed += 1
                day += timedelta(days=1)
                continue
            reduced = reduce_meteo(rows, cfg)
            n_raw = len(rows)
            del rows  # free the raw day before moving on
            _write_parquet_atomic(reduced, path)
            log.info("meteo %s: %d raw records, %d rows kept", day, n_raw, len(reduced))
            fetched += 1
        day += timedelta(days=1)
    return fetched, failed


def load_meteo(cfg: Config, start_ts: int, end_ts: int) -> pd.DataFrame:
    """Stored meteo rows with start_ts <= ts < end_ts, sorted by station and time."""
    lo = datetime.fromtimestamp(start_ts, UTC).date()
    hi = datetime.fromtimestamp(end_ts - 1, UTC).date() + timedelta(days=1)
    parts = []
    for path in sorted(_meteo_dir(cfg).glob("*.parquet")):
        if lo <= date.fromisoformat(path.stem) < hi:
            parts.append(pd.read_parquet(path))
    parts = [p for p in parts if not p.empty]
    if not parts:
        return _empty()
    df = pd.concat(parts, ignore_index=True)
    df = df[(df["ts"] >= start_ts) & (df["ts"] < end_ts)]
    return df.sort_values(["station", "ts"], ignore_index=True)


def temperature_at(meteo: pd.DataFrame, station: str, ts: int, cfg: Config) -> float:
    """Last temperature at or before ts for the station, else cfg.default_temp_c."""
    sel = meteo[(meteo["station"] == station) & (meteo["ts"] <= ts)].dropna(subset=["temperature_c"])
    if sel.empty:
        return cfg.default_temp_c
    return float(sel.sort_values("ts")["temperature_c"].iloc[-1])
