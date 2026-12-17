"""Flight tracks: rolling one-hour download/reduce batches, then per-station passes."""

import logging
import os
from collections.abc import Iterable, Iterator
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from acras_v1.aircraft_types import classify
from acras_v1.api import HOUR_S, AuthError, chunks, fetch_flights, iso
from acras_v1.config import Config
from acras_v1.geometry import station_geometry

log = logging.getLogger(__name__)

TRACK_COLS = [
    "icao24", "callsign", "type_code", "category", "cls",
    "ts", "lat", "lon", "alt_m", "on_ground", "source",
]
PASS_COLS = [
    "pass_id", "station", "icao24", "callsign", "type_code", "cls",
    "start_ts", "end_ts", "tmin_ts", "min_slant_km", "elev_at_min_deg", "airborne",
]
_RAW_COLS = [
    "source", "icao24", "callsign", "positionDateTime", "dateTime", "latitude", "longitude",
    "baroAltitudeM", "geoAltitudeM", "onGround", "category", "icaoTypeCode",
]


def _empty_tracks() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=object) for c in TRACK_COLS}).astype(
        {"ts": float, "lat": float, "lon": float, "alt_m": float, "on_ground": bool}
    )


def _epoch(col: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(col, format="ISO8601", utc=True)
    return parsed.astype("datetime64[ns, UTC]").astype("int64") / 1e9


def _norm_type(code: Any) -> str | None:
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return None
    text = str(code).strip().upper()
    return text or None


def reduce_flight_batch(rows: list[dict], cfg: Config) -> pd.DataFrame:
    """Reduce one batch of raw flight rows to deduplicated points near the stations."""
    if not rows:
        return _empty_tracks()
    raw = pd.DataFrame(rows).reindex(columns=_RAW_COLS)
    del rows
    raw = raw.dropna(subset=["latitude", "longitude", "icao24"])
    when = raw["positionDateTime"].fillna(raw["dateTime"])
    raw = raw[when.notna()]
    when = when[when.notna()]
    if raw.empty:
        return _empty_tracks()
    df = pd.DataFrame(
        {
            "icao24": raw["icao24"].astype(str).str.strip().str.lower().to_numpy(),
            "callsign": raw["callsign"].to_numpy(),
            "type_code": [_norm_type(c) for c in raw["icaoTypeCode"]],
            "category": raw["category"].to_numpy(),
            "ts": _epoch(when).to_numpy(),
            "lat": raw["latitude"].astype(float).to_numpy(),
            "lon": raw["longitude"].astype(float).to_numpy(),
            "alt_m": raw["geoAltitudeM"].combine_first(raw["baroAltitudeM"]).astype(float).to_numpy(),
            "on_ground": raw["onGround"].fillna(False).astype(bool).to_numpy(),
            "source": raw["source"].to_numpy(),
        }
    )
    del raw
    df = df.drop_duplicates(["icao24", "ts"], keep="first")
    near = np.zeros(len(df), dtype=bool)
    for st in cfg.stations.values():
        geo = station_geometry(df["lat"].to_numpy(), df["lon"].to_numpy(), df["alt_m"].to_numpy(), st)
        near |= geo.slant_km <= cfg.keep_km
    df = df[near].reset_index(drop=True)
    df["cls"] = [
        str(classify(t, None if pd.isna(c) else c)) for t, c in zip(df["type_code"], df["category"])
    ]
    return df[TRACK_COLS]


def _flights_dir(cfg: Config) -> Path:
    return cfg.data_dir() / "raw" / "flights"


def _hour_path(cfg: Config, hour_ts: int) -> Path:
    dt = datetime.fromtimestamp(hour_ts, UTC)
    return _flights_dir(cfg) / "tracks" / dt.strftime("%Y-%m-%d") / f"{dt:%H}.parquet"


def _read_done(cfg: Config) -> set[str]:
    path = _flights_dir(cfg) / "_done.txt"
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def download_flights(
    client: Any, start_ts: int, end_ts: int, cfg: Config
) -> tuple[int, int]:
    """Fetch, reduce and store [start_ts, end_ts) one hour at a time; return (fetched, failed).

    A failed hour is logged and left undone (a rerun retries it); AuthError aborts.

    Hours already listed in _done.txt are skipped. The hour's parquet is written first
    (atomically, overwriting any leftover from a crash), then the hour is appended to
    _done.txt, so a rerun never produces duplicate rows.
    """
    if start_ts % HOUR_S or end_ts % HOUR_S:
        raise ValueError("start_ts and end_ts must be a multiple of 3600 (whole UTC hours)")
    done = _read_done(cfg)
    done_path = _flights_dir(cfg) / "_done.txt"
    fetched = failed = 0
    for a, b in chunks(start_ts, end_ts, HOUR_S):
        key = iso(a)
        if key in done:
            continue
        try:
            batch = reduce_flight_batch(fetch_flights(client, a, b), cfg)
        except AuthError:
            raise
        except RuntimeError as e:
            log.error("flights %s failed: %s", key, e)
            failed += 1
            continue
        _write_parquet_atomic(batch, _hour_path(cfg, a))
        with done_path.open("a") as fh:
            fh.write(key + "\n")
        log.info("flights %s: %d rows kept", key, len(batch))
        del batch  # raw rows were already freed inside reduce; drop the reduced frame too
        fetched += 1
    return fetched, failed


def missing_flight_days(cfg: Config, days: Iterable[date]) -> list[date]:
    """Days for which not all 24 hours are listed in the flights _done.txt."""
    done = _read_done(cfg)
    missing = []
    for day in sorted(set(days)):
        start = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp())
        if any(iso(start + h * HOUR_S) not in done for h in range(24)):
            missing.append(day)
    return missing


def _hour_paths(cfg: Config, start_ts: int, end_ts: int) -> Iterator[Path]:
    """Stored hour files overlapping [start_ts, end_ts), found by listing (not by counting)."""
    lo = start_ts - start_ts % HOUR_S
    for path in sorted((_flights_dir(cfg) / "tracks").glob("*/*.parquet")):
        hour = datetime.strptime(f"{path.parent.name} {path.stem}", "%Y-%m-%d %H").replace(tzinfo=UTC)
        if lo <= hour.timestamp() < end_ts:
            yield path


def load_tracks(cfg: Config, start_ts: int, end_ts: int) -> pd.DataFrame:
    """Reduced tracks stored for [start_ts, end_ts), de-duplicated and sorted."""
    parts = [pd.read_parquet(p) for p in _hour_paths(cfg, start_ts, end_ts)]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return _empty_tracks()
    df = pd.concat(parts, ignore_index=True)
    df = df[(df["ts"] >= start_ts) & (df["ts"] < end_ts)]
    df = df.drop_duplicates(["icao24", "ts"]).sort_values(["icao24", "ts"], ignore_index=True)
    return _resolve_types(df)


def _mode_per_icao(df: pd.DataFrame, col: str) -> pd.Series:
    """Most frequent non-null value of `col` per icao24; ties go to the smallest value."""
    counts = df.dropna(subset=[col]).groupby(["icao24", col]).size().reset_index(name="n")
    best = counts.sort_values(["icao24", "n", col], ascending=[True, False, True])
    return best.drop_duplicates("icao24").set_index("icao24")[col]


def _resolve_types(df: pd.DataFrame) -> pd.DataFrame:
    """Give every row of an aircraft the same type code, category and class."""
    if df.empty:
        return df
    type_code = df["icao24"].map(_mode_per_icao(df, "type_code"))
    category = df["icao24"].map(_mode_per_icao(df, "category"))
    cls = [
        str(classify(None if pd.isna(t) else t, None if pd.isna(c) else c))
        for t, c in zip(type_code, category, strict=True)
    ]
    return df.assign(type_code=type_code, category=category, cls=cls)


def _first_valid(s: pd.Series) -> Any:
    valid = s.dropna()
    return valid.iloc[0] if len(valid) else None


def _passes_for_station(tracks: pd.DataFrame, name: str, cfg: Config) -> pd.DataFrame:
    st = cfg.stations[name]
    geo = station_geometry(
        tracks["lat"].to_numpy(), tracks["lon"].to_numpy(), tracks["alt_m"].to_numpy(), st
    )
    d = tracks.assign(slant=geo.slant_km, elev=geo.elevation_deg)
    d = d[d["slant"] <= cfg.keep_km].sort_values(["icao24", "ts"])
    if d.empty:
        return pd.DataFrame(columns=PASS_COLS)
    gap = d.groupby("icao24")["ts"].diff() > cfg.pass_gap_s
    d = d.assign(seg=gap.groupby(d["icao24"]).cumsum())
    out = []
    for (icao, _), g in d.groupby(["icao24", "seg"], sort=True):
        i = g["slant"].to_numpy().argmin()
        start = int(g["ts"].iloc[0])
        out.append(
            {
                "pass_id": f"{name}|{icao}|{start}",
                "station": name,
                "icao24": icao,
                "callsign": _first_valid(g["callsign"]) if "callsign" in g else None,
                "type_code": _first_valid(g["type_code"]) if "type_code" in g else None,
                "cls": g["cls"].iloc[0],
                "start_ts": start,
                "end_ts": int(g["ts"].iloc[-1]),
                "tmin_ts": float(g["ts"].iloc[i]),
                "min_slant_km": float(g["slant"].iloc[i]),
                "elev_at_min_deg": float(g["elev"].iloc[i]),
                "airborne": bool((~g["on_ground"].astype(bool)).any()),
            }
        )
    return pd.DataFrame(out, columns=PASS_COLS)


def build_passes(tracks: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Per station and aircraft, split points within keep_km at gaps > pass_gap_s."""
    if tracks.empty:
        return pd.DataFrame(columns=PASS_COLS)
    parts = [_passes_for_station(tracks, name, cfg) for name in cfg.stations]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=PASS_COLS)
    return pd.concat(parts, ignore_index=True)


def passes_path(cfg: Config) -> Path:
    return cfg.data_dir() / "interim" / "passes.parquet"
