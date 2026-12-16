"""Station-relative geometry and the aircraft-position to sound-time mapping."""

import math
from typing import NamedTuple

import numpy as np
import pandas as pd

from acras_v1.config import Station

EARTH_RADIUS_KM = 6371.0
_TRACK_COLS = ["icao24", "ts", "lat", "lon", "alt_m", "on_ground", "cls"]
_APPARENT_COLS = [
    "icao24", "seg", "ts_sound", "slant_km", "azimuth_deg", "elevation_deg", "on_ground", "cls",
]


class Geo(NamedTuple):
    horiz_km: np.ndarray
    slant_km: np.ndarray
    azimuth_deg: np.ndarray
    elevation_deg: np.ndarray


def station_geometry(lat: np.ndarray, lon: np.ndarray, alt_m: np.ndarray, station: Station) -> Geo:
    """Distance, bearing (clockwise from true north) and elevation of points seen from station."""
    lat_r = np.radians(np.asarray(lat, dtype=float))
    lon_r = np.radians(np.asarray(lon, dtype=float))
    alt = np.asarray(alt_m, dtype=float)
    lat0, lon0 = math.radians(station.lat), math.radians(station.lon)
    dlat, dlon = lat_r - lat0, lon_r - lon0
    a = np.sin(dlat / 2) ** 2 + math.cos(lat0) * np.cos(lat_r) * np.sin(dlon / 2) ** 2
    horiz = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    y = np.sin(dlon) * np.cos(lat_r)
    x = math.cos(lat0) * np.sin(lat_r) - math.sin(lat0) * np.cos(lat_r) * np.cos(dlon)
    azimuth = np.degrees(np.arctan2(y, x)) % 360.0
    dalt_km = (alt - station.alt_m) / 1000.0
    slant = np.where(np.isnan(dalt_km), horiz, np.hypot(horiz, dalt_km))
    elevation = np.degrees(np.arctan2(dalt_km, horiz))  # NaN where altitude is NaN
    return Geo(horiz, slant, azimuth, elevation)


def speed_of_sound(temp_c: float) -> float:
    """Speed of sound in air (m/s) at temp_c degrees Celsius."""
    return 331.3 * math.sqrt(1.0 + temp_c / 273.15)


def _interpolate_segment(g: pd.DataFrame, seg: int) -> pd.DataFrame | None:
    ts = g["ts"].to_numpy(dtype=float)
    grid = np.arange(math.ceil(ts[0]), math.floor(ts[-1]) + 1, dtype=np.int64)
    if grid.size == 0:
        return None
    prev = np.clip(np.searchsorted(ts, grid, side="right") - 1, 0, len(ts) - 1)
    out = pd.DataFrame({"icao24": g["icao24"].iloc[0], "ts": grid.astype(float)})
    for col in ("lat", "lon", "alt_m"):
        out[col] = np.interp(grid, ts, g[col].to_numpy(dtype=float))
    out["on_ground"] = g["on_ground"].to_numpy()[prev]
    out["cls"] = g["cls"].to_numpy()[prev]
    out["seg"] = seg
    return out


def interpolate_tracks(points: pd.DataFrame, gap_s: int) -> pd.DataFrame:
    """Resample each aircraft to integer seconds, never bridging gaps larger than gap_s."""
    columns = [*_TRACK_COLS, "seg"]
    parts: list[pd.DataFrame] = []
    for _, grp in points.groupby("icao24", sort=True):
        grp = grp.sort_values("ts").drop_duplicates("ts")
        seg_id = (grp["ts"].diff() > gap_s).cumsum().to_numpy()
        for seg in np.unique(seg_id):
            piece = _interpolate_segment(grp[seg_id == seg], int(seg))
            if piece is not None:
                parts.append(piece)
    if not parts:
        return pd.DataFrame({c: pd.Series(dtype=points[c].dtype if c in points else "int64")
                             for c in columns})
    return pd.concat(parts, ignore_index=True)[columns]


def _apparent_segment(g: pd.DataFrame, station: Station, c: float, delta_s: float) -> pd.DataFrame | None:
    geo = station_geometry(g["lat"].to_numpy(), g["lon"].to_numpy(), g["alt_m"].to_numpy(), station)
    t_arr = g["ts"].to_numpy(dtype=float) + geo.slant_km * 1000.0 / c + delta_s
    running_max = np.maximum.accumulate(t_arr)
    keep = np.concatenate([[True], t_arr[1:] > running_max[:-1]])
    t_arr = t_arr[keep]
    first, last = math.ceil(t_arr[0]), math.floor(t_arr[-1])
    if last < first:
        return None
    grid = np.arange(first, last + 1, dtype=np.int64)
    az = np.unwrap(np.radians(geo.azimuth_deg[keep]))
    prev = np.clip(np.searchsorted(t_arr, grid, side="right") - 1, 0, len(t_arr) - 1)
    return pd.DataFrame(
        {
            "icao24": g["icao24"].iloc[0],
            "seg": g["seg"].iloc[0],
            "ts_sound": grid,
            "slant_km": np.interp(grid, t_arr, geo.slant_km[keep]),
            "azimuth_deg": np.degrees(np.interp(grid, t_arr, az)) % 360.0,
            "elevation_deg": np.interp(grid, t_arr, geo.elevation_deg[keep]),
            "on_ground": g["on_ground"].to_numpy()[keep][prev],
            "cls": g["cls"].to_numpy()[keep][prev],
        }
    )


def apparent_geometry(
    track_1s: pd.DataFrame, station: Station, temp_c: float, delta_s: float
) -> pd.DataFrame:
    """Map 1 Hz positions to the sound second in which their noise reaches the station."""
    c = speed_of_sound(temp_c)
    parts = [
        piece
        for _, g in track_1s.sort_values("ts").groupby(["icao24", "seg"], sort=True)
        if (piece := _apparent_segment(g, station, c, delta_s)) is not None
    ]
    if not parts:
        return pd.DataFrame(
            {
                "icao24": pd.Series(dtype=object),
                "seg": pd.Series(dtype="int64"),
                "ts_sound": pd.Series(dtype="int64"),
                "slant_km": pd.Series(dtype=float),
                "azimuth_deg": pd.Series(dtype=float),
                "elevation_deg": pd.Series(dtype=float),
                "on_ground": pd.Series(dtype=bool),
                "cls": pd.Series(dtype=object),
            }
        )[_APPARENT_COLS]
    return pd.concat(parts, ignore_index=True)[_APPARENT_COLS]
