"""Meteo from the raw cache: grid records (every 15 min, 25 points) and station profiles (hourly, since 2026-10-07).

The grid content is the raw Open-Meteo "current" reply; failed fetches are stored with success = false and skipped.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from acras_v2.api import RawCache

GRID_FIELDS = (
    "temperature_2m",
    "relative_humidity_2m",
    "apparent_temperature",
    "precipitation",
    "rain",
    "showers",
    "snowfall",
    "weather_code",
    "pressure_msl",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
)


def grid_table(cache: RawCache, day: date) -> pd.DataFrame:
    """One row per successful grid point record: time, latitude, longitude and the current fields."""
    p = cache.meteo(day)
    if not p.exists():
        return pd.DataFrame(columns=["time", "latitude", "longitude", *GRID_FIELDS])
    rows = []
    for r in RawCache.read_json(p):
        if r.get("kind") != "GRID" or not r.get("success"):
            continue
        cur = (r.get("content") or {}).get("current") or {}
        rows.append(
            {
                "time": pd.Timestamp(r["dateTime"]),
                "latitude": r["latitude"],
                "longitude": r["longitude"],
                **{k: cur.get(k) for k in GRID_FIELDS},
            }
        )
    df = pd.DataFrame(rows, columns=["time", "latitude", "longitude", *GRID_FIELDS])
    if not df.empty:
        df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def station_series(grid: pd.DataFrame, lat: float, lon: float) -> pd.DataFrame:
    """Grid fields at a station: inverse-distance mean of the 4 nearest grid points, per 15-min time step."""
    if grid.empty:
        return pd.DataFrame(columns=["time", *GRID_FIELDS])
    pts = grid[["latitude", "longitude"]].drop_duplicates().to_numpy()
    d = np.hypot(pts[:, 0] - lat, (pts[:, 1] - lon) * np.cos(np.radians(lat)))
    near = pts[np.argsort(d)[:4]]
    w = {(a, b): 1.0 / max(dd, 1e-6) for (a, b), dd in zip(map(tuple, near), np.sort(d)[:4], strict=True)}
    sub = grid[[(a, b) in w for a, b in zip(grid["latitude"], grid["longitude"], strict=True)]].copy()
    sub["w"] = [w[(a, b)] for a, b in zip(sub["latitude"], sub["longitude"], strict=True)]
    num_fields = [f for f in GRID_FIELDS if f not in ("weather_code", "wind_direction_10m")]
    out = []
    for t, g in sub.groupby("time"):
        row = {"time": t}
        for f in num_fields:
            v = pd.to_numeric(g[f], errors="coerce")
            ok = v.notna()
            row[f] = float(np.average(v[ok], weights=g["w"][ok])) if ok.any() else np.nan
        row["weather_code"] = pd.to_numeric(g["weather_code"], errors="coerce").max()
        # circular mean of the wind direction
        ang = np.radians(pd.to_numeric(g["wind_direction_10m"], errors="coerce").dropna())
        mean_dir = np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360 if len(ang) else np.nan
        row["wind_direction_10m"] = float(mean_dir)
        out.append(row)
    return pd.DataFrame(out).sort_values("time").reset_index(drop=True)


def at_seconds(series: pd.DataFrame, field: str, seconds_utc: np.ndarray, default: float) -> np.ndarray:
    """Linear interpolation of a station series field to UNIX seconds; held at the ends, default if empty."""
    s = series.dropna(subset=[field]) if not series.empty else series
    if s.empty:
        return np.full(len(seconds_utc), default, dtype=float)
    ts = s["time"].map(pd.Timestamp.timestamp).to_numpy(dtype=float)
    return np.interp(seconds_utc, ts, s[field].to_numpy(dtype=float))


def day_summary(cache: RawCache, day: date) -> dict:
    """Weather of one day over the zone, for day selection."""
    g = grid_table(cache, day)
    out = {"day": day.isoformat(), "meteo_records": len(g)}
    if g.empty:
        return out
    by_t = g.groupby("time")
    out.update(
        {
            "meteo_steps": int(by_t.ngroups),
            # precipitation: per 15-min step, zone mean; summed over the day (index, mm)
            "precip_mm": float(by_t["precipitation"].mean().sum()),
            "precip_steps": int((by_t["precipitation"].max() > 0).sum()),
            "wind_mean_kmh": float(g["wind_speed_10m"].mean()),
            "gust_max_kmh": float(g["wind_gusts_10m"].max()),
            "temp_mean_c": float(g["temperature_2m"].mean()),
            "thunder_steps": int((by_t["weather_code"].max() >= 95).sum()),
            "snow_steps": int((by_t["snowfall"].max() > 0).sum()),
        }
    )
    return out
