"""Labels, compact files and features of the extra hours (report/2_what_worked_what_failed.md, step 1).

    uv run python -m acras_v2.cli build-extra        # labels and compact files, then features

For every day with downloaded extra hours (any day that is not one of the 60): the label tables of both stations for
the whole day (flights are complete), then per station the frame array of the downloaded hours, its compact file, and
the loudness used by the sampler. The frame array is deleted afterwards (250 MB per station-day); its valid flags stay,
so that the sampler knows which windows are complete. Hours without sound are not stored. An hour whose median level
between 400 and 800 Hz is above FAULT_DB is dropped and its seconds marked invalid (sensor fault: about -85 to -76 dB on
the faulty Tannay days, at most -87.3 on the good days but for one hour of about 2,800). An hour whose median level
between 40 and 500 Hz is under QUIET_DB is dropped too: the microphone hears nothing (about -119 dB, where the quietest
winter night at Tannay is at -103). One summary row per station-day in EXTRA_BUILD; the build resumes where it stopped.
"""

from __future__ import annotations

import gc
import json
import logging
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v2.aircraft_types import TypeTable
from acras_v2.api import RawCache
from acras_v2.build import build_labels
from acras_v2.compact import DB_OFFSET, LF_LO_HZ, CompactDay, compact_path, make_day, save_day
from acras_v2.config import DATA, DERIVED, FRAMES, LABELS
from acras_v2.dataset import STATION_NAMES, FrameStore
from acras_v2.frames import build_frames, frame_paths
from acras_v2.models.features import build_features
from acras_v2.models.training import LOUD_BAND_HZ, _gap_days, load_split, loudness

log = logging.getLogger(__name__)

FAULT_DB = -87.0
FAULT_BAND_HZ = (400, 800)
QUIET_DB = -105.0  # R88
EXTRA_BUILD = DERIVED / "extra_build.parquet"
DONE = DERIVED / "extra_build"  # one json per built day, so that the build can resume
FRAMES_TMP = DATA / "frames_tmp"
FIRST_HELD_OUT = ("2025-07-02", "2025-07-19", "2025-12-16", "2026-02-21")  # first approach, never trained on

_types: TypeTable | None = None


def hour_levels(x: CompactDay, band_hz: tuple[int, int] = FAULT_BAND_HZ) -> np.ndarray:
    """Per stored hour: median, over its valid seconds, of the mean level in the band (dB). NaN when the hour has fewer
    than 60 valid seconds."""
    a, b = band_hz[0] - LF_LO_HZ, band_hz[1] - LF_LO_HZ
    db = x.lf[:, :, a:b].mean(axis=2, dtype=np.float32) - DB_OFFSET
    out = np.full(len(x.hours), np.nan, dtype=np.float32)
    for i in range(len(x.hours)):
        v = x.valid[i]
        if v.sum() >= 60:
            out[i] = np.median(db[i][v])
    return out


def good_hours(
    station: str, day: date, store: FrameStore
) -> tuple[CompactDay, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The compact day without its faulty hours and its dead-microphone hours. These hours become invalid before the
    backgrounds are computed, so that the hour after them does not inherit their level. Returns the day, the valid
    flags of its 86,400 seconds, and for each recorded hour its level, whether it is faulty, whether the mic is dead."""
    x = make_day(station, day, store)
    level = hour_levels(x)
    faulty, dead = level > FAULT_DB, hour_levels(x, LOUD_BAND_HZ) < QUIET_DB
    valid = np.array(store.valid(station, day), copy=True)
    if (faulty | dead).any():
        for h in x.hours[faulty | dead]:
            valid[int(h) * 3600 : (int(h) + 1) * 3600] = False
        store.set_valid(station, day, valid)
        x = make_day(station, day, store)
    return x, valid, level, faulty, dead


def extra_days(cache: RawCache | None = None) -> list[date]:
    """Days with at least one downloaded SONIC hour that are not days of the split file."""
    split = load_split()
    core = set(split["folds"]) | set(split["train"]) | set(split["test"])
    days: set[str] = set()
    for st in STATION_NAMES:
        folder = (cache or RawCache()).root / "sonic" / st
        if folder.exists():
            days |= {p.name for p in folder.iterdir() if p.is_dir() and any(p.glob("*.json.gz"))}
    return sorted(date.fromisoformat(d) for d in days - core)


def extra_training_days(path: Path = EXTRA_BUILD) -> list[str]:
    """Days of the extra hours a model may train on, summer 2025 included (training.extra_days_of chooses): at least
    one hour kept at a station, not within one day of the held-out days of the first approach (R82), and not a
    fold day (the 17 winter days had extra hours before they joined the folds). fold_days removes the days next to test
    and validation days."""
    t = pd.read_parquet(path)
    days = set(t.loc[t["hours_kept"] > 0, "day"])
    return sorted(days - _gap_days(FIRST_HELD_OUT) - set(load_split()["folds"]))


def _remove(folder: Path) -> None:
    for attempt in range(5):  # Windows keeps a file busy for a moment after its memory map is closed
        try:
            shutil.rmtree(folder)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            gc.collect()
            time.sleep(1 + attempt)
    log.warning("could not remove %s", folder)


def _station(cache: RawCache, station: str, day: date) -> dict:
    n = sum(cache.sonic(station, day, h).exists() for h in range(24))
    row = {"hours_cached": n, "hours_kept": 0, "hours_faulty": 0, "hours_dead_mic": 0, "hours_silent": n, "valid_s": 0,
           "max_level_db": float("nan")}  # fmt: skip
    if n == 0:
        return row
    tmp = FRAMES_TMP / f"{station}_{day.isoformat()}"
    build_frames(cache, station, day, tmp, overwrite=True)
    store = FrameStore(tmp)
    loudness(station, day, store)  # cached for the sampler
    x, valid, level, faulty, dead = good_hours(station, day, store)
    del store
    gc.collect()
    _remove(tmp)
    vpath = frame_paths(station, day, FRAMES)[1]
    vpath.parent.mkdir(parents=True, exist_ok=True)
    np.save(vpath, valid)
    if len(x.hours):
        save_day(x, compact_path(station, day))
    top = float(np.nanmax(level)) if np.isfinite(level).any() else float("nan")
    row.update(hours_kept=len(x.hours), hours_faulty=int(faulty.sum()), hours_dead_mic=int(dead.sum()),
               hours_silent=n - len(level),
               valid_s=int(valid.sum()), max_level_db=top)  # fmt: skip
    return row


def build_extra_day(day: date) -> list[dict]:
    """Labels of the whole day at both stations, compact files of the downloaded hours. Resumes: a built day is read
    back from its json."""
    global _types
    done = DONE / f"{day.isoformat()}.json"
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    cache = RawCache()
    _types = _types or TypeTable.load()
    try:
        build_labels(cache, _types, day, LABELS)
        rows = [{"station": st, "day": day.isoformat(), **_station(cache, st, day)} for st in STATION_NAMES]
    except Exception as exc:  # one bad day must not stop the night
        log.exception("extra day %s failed", day)
        return [{"station": st, "day": day.isoformat(), "error": repr(exc)} for st in STATION_NAMES]
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(rows, default=float), encoding="utf-8")
    return rows


def build_extra(workers: int = 6, days: list[date] | None = None, features: bool = True) -> pd.DataFrame:
    """Build every extra day (labels, compact files), write the summary, then the features of the kept hours."""
    days = extra_days() if days is None else days
    rows: list[dict] = []
    start = time.time()
    with ProcessPoolExecutor(workers) as pool:
        for i, (d, day_rows) in enumerate(zip(days, pool.map(build_extra_day, days), strict=True)):
            rows += day_rows
            if (i + 1) % 10 == 0 or i + 1 == len(days):
                kept = sum(r.get("hours_kept", 0) for r in rows)
                log.info("extra days %d/%d (%s), hours kept %d, %.1f min", i + 1, len(days), d, kept,
                         (time.time() - start) / 60)  # fmt: skip
    table = pd.DataFrame(rows)
    EXTRA_BUILD.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(EXTRA_BUILD, index=False)
    if "error" in table and table["error"].notna().any():
        log.warning("%d station-days failed: see the log", table["error"].notna().sum())
    if features:
        ok = table[table["hours_kept"].fillna(0) > 0]
        build_features([(r.station, date.fromisoformat(r.day)) for r in ok.itertuples()], workers=workers)
    return table
