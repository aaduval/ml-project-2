"""Build stage: frame arrays and label tables for a list of days (usually the days of the split file)."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v2.aircraft_types import TypeTable
from acras_v2.api import RawCache, stations
from acras_v2.config import DERIVED, FIRST_DAY, FRAMES, LABELS
from acras_v2.frames import build_frames, frame_paths
from acras_v2.labels import (
    LabelConfig,
    build_tracks,
    label_station_day,
    load_flight_rows,
    qnh_function,
    temperature_seconds,
)
from acras_v2.meteo import grid_table, station_series

log = logging.getLogger(__name__)


def label_paths(station: str, day: date, labels_dir: Path = LABELS) -> tuple[Path, Path]:
    folder = labels_dir / station
    return folder / f"{day.isoformat()}.parquet", folder / f"{day.isoformat()}_passages.parquet"


def build_labels(
    cache: RawCache,
    types: TypeTable,
    day: date,
    labels_dir: Path = LABELS,
    cfg: LabelConfig | None = None,
) -> list[dict]:
    """Label table and passage table of every station for one day. Returns the label statistics."""
    rows = load_flight_rows(cache, day)
    grid = grid_table(cache, day)
    out = []
    for name, st in stations(cache).items():
        series = station_series(grid, st["latitude"], st["longitude"])
        tracks = build_tracks(rows, types, qnh_function(series))
        temp = temperature_seconds(series, day, (cfg or LabelConfig()).default_temp_c)
        res = label_station_day(tracks, name, st, day, temp, cfg)
        lp, pp = label_paths(name, day, labels_dir)
        lp.parent.mkdir(parents=True, exist_ok=True)
        res.labels.to_parquet(lp, index=False)
        res.passages.to_parquet(pp, index=False)
        out.append({k: v for k, v in res.stats.items() if k != "sources"})
    return out


def build_days(
    days: list[date],
    cache: RawCache | None = None,
    frames_dir: Path = FRAMES,
    labels_dir: Path = LABELS,
    cfg: LabelConfig | None = None,
    with_frames: bool = True,
    types: TypeTable | None = None,
    write_summary: bool = True,
) -> pd.DataFrame:
    """Frames (when SONIC is cached) and labels for each day; one summary row per station-day."""
    cache = cache or RawCache()
    types = types or TypeTable.load()
    names = sorted(stations(cache))
    rows = []
    for d in days:
        label_stats = {s["station"]: s for s in build_labels(cache, types, d, labels_dir, cfg)}
        for name in names:
            row = {"station": name, "day": d.isoformat(), **label_stats.get(name, {})}
            if with_frames:
                row.update(build_frames(cache, name, d, frames_dir))
            else:  # keep the uptime of frames built earlier, for the report
                vpath = frame_paths(name, d, frames_dir)[1]
                if vpath.exists():
                    row["valid_s"] = int(np.load(vpath).sum())
            rows.append(row)
        log.info("built %s", d)
    summary = pd.DataFrame(rows)
    if write_summary and labels_dir == LABELS:
        DERIVED.mkdir(parents=True, exist_ok=True)
        summary.to_parquet(DERIVED / "build_summary.parquet", index=False)
    return summary


def _complete(cache: RawCache, names: list[str], d: date) -> bool:
    """All SONIC hours of every station, all flight hours, and the last flight hour of the previous day."""
    return (
        all(cache.sonic(n, d, h).exists() for n in names for h in range(24))
        and all(cache.flights(d, h).exists() for h in range(24))
        and (d == FIRST_DAY or cache.flights(d - timedelta(days=1), 23).exists())
    )


def build_when_ready(split_path: Path, poll_s: float = 120.0, cache: RawCache | None = None) -> pd.DataFrame:
    """Build each day of the split as soon as all its SONIC hours are cached at every station; return when all
    days are built. Runs next to the SONIC download so that building overlaps with downloading."""
    import json
    import time

    cache = cache or RawCache()
    while not split_path.exists():
        time.sleep(poll_s)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    todo = sorted(date.fromisoformat(d) for d in split["test"] + split["train"])
    names = sorted(stations(cache))
    types = TypeTable.load()
    done: list[pd.DataFrame] = []
    while todo:
        ready = [d for d in todo if _complete(cache, names, d)]
        for d in ready:
            done.append(build_days([d], cache, types=types, write_summary=False))
            todo.remove(d)
        if todo and not ready:
            time.sleep(poll_s)
    summary = pd.concat(done, ignore_index=True)
    DERIVED.mkdir(parents=True, exist_ok=True)
    summary.to_parquet(DERIVED / "build_summary.parquet", index=False)
    return summary
