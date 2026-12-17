"""Compact SONIC files: one byte per value, with the background of every minute. Model inputs are read from them.

Per station-day, in data/v2/compact/<station>/:
    <day>.npz with
    hours   int16  (h,)              UTC hours stored, increasing (extra days hold only a few hours)
    lf      uint8  (h, 3600, 760)    LF spectrogram, 1 Hz bins from 40 to 799 Hz, dB + DB_OFFSET
    vlf     uint8  (h, 3600, 200)    VLF spectrogram, 0.2 Hz bins, dB + DB_OFFSET; 0 in a second without VLF (summer
                                     2025), which is not a level: no real value is near -200 dB
    dir     uint8  (h, 3600, 225)    LF azimuth (180 bins) then LF elevation (45 bins), as received
    valid   bool   (h, 3600)         second present in all blocks, or in the LF blocks before FIRST_DAY (frames.py);
                                     invalid rows are zero and must not be read
    bg      float32 (h, 60, 760)     background of the LF bins for each minute, in dB
    ready   bool   (h, 60)           the background is known (see below)

Background (R75): per bin, the median of the valid seconds among the 10 minutes before the minute
starts. A frame therefore only depends on the past, as a live detector requires. It is known when at least 5 of these
10 minutes are valid; otherwise the detector is not ready.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from acras_v2.config import BLOCK_SLICES, COMPACT
from acras_v2.dataset import FrameStore

log = logging.getLogger(__name__)

LF_LO_HZ, LF_HI_HZ = 40, 800  # LF bin k is k Hz; the upper limit is excluded
N_LF = LF_HI_HZ - LF_LO_HZ
DB_OFFSET = 200  # stored value = dB + 200: covers -200 to +55 dB
BG_PAST_S = 600
BG_MIN_VALID_S = 300
DB_SCALE = 10.0


@dataclass(frozen=True)
class CompactDay:
    hours: np.ndarray
    lf: np.ndarray
    vlf: np.ndarray
    dir: np.ndarray
    valid: np.ndarray
    bg: np.ndarray
    ready: np.ndarray


def compact_path(station: str, day: date, folder: Path = COMPACT) -> Path:
    return folder / station / f"{day.isoformat()}.npz"


def to_byte(db: np.ndarray) -> np.ndarray:
    """dB (integers) -> uint8. Refuses values outside the range instead of clipping them silently."""
    if db.size and (db.min() < -DB_OFFSET or db.max() > 255 - DB_OFFSET):
        raise ValueError(f"dB values outside the stored range: {db.min()} to {db.max()}")
    return (db.astype(np.int16) + DB_OFFSET).astype(np.uint8)


def background(lf: np.ndarray, valid: np.ndarray, minutes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Background of each requested minute from the seconds before it.

    lf: (seconds, bins) in dB; valid: (seconds,); minutes: index of the first second of each minute in lf. Only
    seconds before that index, at most BG_PAST_S of them, are read.
    """
    out = np.zeros((len(minutes), lf.shape[1]), dtype=np.float32)
    ready = np.zeros(len(minutes), dtype=bool)
    for i, m in enumerate(minutes):
        a = max(0, int(m) - BG_PAST_S)
        past = lf[a:m][valid[a:m]]
        if len(past) >= BG_MIN_VALID_S:
            out[i] = np.median(past, axis=0)
            ready[i] = True
    return out, ready


def make_day(station: str, day: date, store: FrameStore) -> CompactDay | None:
    """Compact arrays of one station-day, from its frame array. None if it was not built."""
    frames = store.frames(station, day)
    if frames is None:
        return None
    valid = np.asarray(store.valid(station, day))
    hours = np.flatnonzero(valid.reshape(24, 3600).any(axis=1)).astype(np.int16)
    lf0 = BLOCK_SLICES["lf_spectrogram"].start
    cols = slice(lf0 + LF_LO_HZ, lf0 + LF_HI_HZ)
    lf_day = np.asarray(frames[:, cols])
    before = store.frames(station, day - timedelta(days=1))  # last 10 minutes of the day before, when we have them
    if before is None:
        past, past_valid = np.zeros((BG_PAST_S, N_LF), lf_day.dtype), np.zeros(BG_PAST_S, dtype=bool)
    else:
        past = np.asarray(before[-BG_PAST_S:, cols])
        past_valid = np.asarray(store.valid(station, day - timedelta(days=1)))[-BG_PAST_S:]
    starts = BG_PAST_S + (hours[:, None].astype(np.int64) * 3600 + np.arange(60) * 60).ravel()
    bg, ready = background(np.concatenate([past, lf_day]), np.concatenate([past_valid, valid]), starts)

    def by_hour(x: np.ndarray) -> np.ndarray:
        return x.reshape(24, 3600, *x.shape[1:])[hours]

    ok = by_hour(valid)
    vlf_db = by_hour(np.asarray(frames[:, BLOCK_SLICES["vlf_spectrogram"]]))
    lf, vlf = to_byte(by_hour(lf_day)), to_byte(vlf_db)
    lf[~ok], vlf[~ok | ~vlf_db.any(axis=2)] = 0, 0  # a block that was not sent is a row of zeros in the frame array
    direction = np.concatenate([np.asarray(frames[:, BLOCK_SLICES[b]]) for b in ("lf_azimuth", "lf_elevation")], axis=1)
    if direction.min() < 0 or direction.max() > 255:
        raise ValueError("direction counts outside 0 to 255")
    return CompactDay(
        hours=hours,
        lf=lf,
        vlf=vlf,
        dir=by_hour(direction.astype(np.uint8)),
        valid=ok,
        bg=bg.reshape(len(hours), 60, N_LF),
        ready=ready.reshape(len(hours), 60),
    )


def save_day(x: CompactDay, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **x.__dict__)
    tmp.replace(path)  # a file either exists complete or not at all


def load_day(station: str, day: date, folder: Path = COMPACT) -> CompactDay | None:
    path = compact_path(station, day, folder)
    if not path.exists():
        return None
    with np.load(path) as f:
        return CompactDay(**{k: f[k] for k in CompactDay.__dataclass_fields__})


def bands(x: CompactDay, width_hz: int = 5) -> np.ndarray:
    """Spectrogram above the background, in units of 10 dB, averaged over bands of `width_hz`.

    Shape (hours, 3600, 760 // width_hz), float32. Seconds that are invalid or not ready are NaN.
    """
    if N_LF % width_hz:
        raise ValueError(f"{N_LF} bins cannot be split into bands of {width_hz} Hz")
    h = len(x.hours)
    db = x.lf.reshape(h, 3600, -1, width_hz).mean(axis=3, dtype=np.float32) - DB_OFFSET
    bg = x.bg.reshape(h, 60, -1, width_hz).mean(axis=3)
    out = (db - np.repeat(bg, 60, axis=1)) / DB_SCALE
    out[~usable(x)] = np.nan
    return out


def usable(x: CompactDay) -> np.ndarray:
    """(hours, 3600): the second is valid and its background is known."""
    return x.valid & np.repeat(x.ready, 60, axis=1)


def _one(args: tuple[str, date, Path, Path]) -> tuple[str, str, int]:
    station, day, frames_dir, folder = args
    path = compact_path(station, day, folder)
    if not path.exists():
        x = make_day(station, day, FrameStore(frames_dir))
        if x is None:
            return station, day.isoformat(), 0
        save_day(x, path)
    return station, day.isoformat(), path.stat().st_size


def build_compact(
    station_days: list[tuple[str, date]], frames_dir: Path, folder: Path = COMPACT, workers: int = 6
) -> int:
    """Write the missing compact files. Returns the total size in bytes."""
    total = 0
    jobs = [(s, d, frames_dir, folder) for s, d in station_days]
    with ProcessPoolExecutor(workers) as pool:
        for i, (station, day, size) in enumerate(pool.map(_one, jobs)):
            total += size
            log.info("compact %d/%d: %s %s, %.0f MB", i + 1, len(jobs), station, day, size / 1e6)
    return total
