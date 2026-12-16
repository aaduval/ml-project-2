"""Extra input blocks of the CNN, finer than the packs: one byte per value, one row per second.

    uv run python -m acras_v2.cli wide vlf          # or lf1, dir; fold days and extra days, never test days

data/v2/wide/<block>/<station>/<day>.npy, uint8 (h * 3600, bins). The rows are the stored hours of the pack of the
same station-day, in the same order, so that one row number points into both.

    vlf   200 bins   VLF spectrogram, 0.2 Hz per bin, dB above its background
    lf1   760 bins   LF spectrogram, 1 Hz per bin from 40 to 799 Hz, dB above its background
    dir   225 bins   LF azimuth (180 bins of 2°) then LF elevation (45 bins of 2°), counts as received
    air   3 columns  distance of the closest propeller, jet and helicopter, in steps of 50 m; 255: none within 12.7 km.
                     From the label tables: a target of the training (side_tasks.py), never an input
    lines, comb, log, log1   made from the lf1 files (tonal.py), here or on Kuma

Levels are stored in steps of STEP_DB around CENTRE (`encode`); 0 means that the second is missing. The steps are exact:
the spectrograms are whole decibels and a median of them is a whole or a half. The background is the rule of compact.py:
the median of the 10 minutes before the minute starts, known from 5 valid minutes on. The VLF has its own, made here.
The stored azimuth is absolute; the model turns it (cnn.py) and never sees where north is.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v2 import tonal
from acras_v2.build import label_paths
from acras_v2.compact import BG_PAST_S, DB_OFFSET, CompactDay, background, load_day, usable
from acras_v2.config import DATA

log = logging.getLogger(__name__)

WIDE = DATA / "wide"
BINS = {"vlf": 200, "lf1": 760, "dir": 225, "air": 3} | tonal.BINS
CENTRE = 90
STEP_DB = 0.5
AIR_STEP_M = 50.0


def encode(db: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Levels (..., bins) or (...) in dB -> uint8, 0 where `present` (same shape without the bins) is False."""
    out = np.clip(np.round(db / STEP_DB) + CENTRE, 1, 255).astype(np.uint8)
    out[~present] = 0
    return out


def wide_path(block: str, station: str, day: date | str, folder: Path = WIDE) -> Path:
    return folder / block / station / f"{day}.npy"


def lf1_block(x: CompactDay, before: CompactDay | None = None) -> np.ndarray:
    h = len(x.hours)
    out = np.empty((h * 3600, x.lf.shape[2]), np.uint8)
    good = usable(x)
    for i in range(h):  # one hour at a time, to bound the memory
        db = x.lf[i].astype(np.float32) - DB_OFFSET - np.repeat(x.bg[i], 60, axis=0)
        out[i * 3600 : (i + 1) * 3600] = encode(db, good[i])
    return out


def _vlf_seconds(x: CompactDay) -> tuple[np.ndarray, np.ndarray]:
    """VLF of a whole day in dB (86,400 × 200, float32) and where it exists. Byte 0 of the compact file: no VLF."""
    db, there = np.zeros((86_400, x.vlf.shape[2]), np.float32), np.zeros(86_400, bool)
    for i, h in enumerate(x.hours):
        s = slice(int(h) * 3600, (int(h) + 1) * 3600)
        db[s] = x.vlf[i].astype(np.float32) - DB_OFFSET
        there[s] = x.valid[i] & x.vlf[i].any(axis=1)
    return db, there


def vlf_block(x: CompactDay, before: CompactDay | None = None) -> np.ndarray:
    """before: the day before, for the background of the first ten minutes."""
    db, there = _vlf_seconds(x)
    past, past_there = np.zeros((BG_PAST_S, db.shape[1]), np.float32), np.zeros(BG_PAST_S, bool)
    if before is not None and 23 in before.hours:
        a, b = _vlf_seconds(before)
        past, past_there = a[-BG_PAST_S:], b[-BG_PAST_S:]
    minutes = BG_PAST_S + (x.hours.astype(int)[:, None] * 3600 + np.arange(60) * 60).ravel()
    bg, ready = background(np.concatenate([past, db]), np.concatenate([past_there, there]), minutes)
    rows = (x.hours.astype(int)[:, None] * 3600 + np.arange(3600)).ravel()
    return encode(db[rows] - np.repeat(bg, 60, axis=0), there[rows] & np.repeat(ready, 60))


def dir_block(x: CompactDay, before: CompactDay | None = None) -> np.ndarray:
    return np.where(usable(x)[..., None], x.dir, 0).astype(np.uint8).reshape(-1, x.dir.shape[2])


def air_block(hours: np.ndarray, station: str, day: date) -> np.ndarray:
    labels = pd.read_parquet(label_paths(station, day)[0], columns=["prop_dist_m", "jet_dist_m", "heli_dist_m"])
    rows = (hours.astype(int)[:, None] * 3600 + np.arange(3600)).ravel()
    steps = np.round(labels.to_numpy(np.float64)[rows] / AIR_STEP_M)
    return np.where(steps < 255, steps, 255).astype(np.uint8)  # NaN (no aircraft) is not below 255


BUILDERS = {"vlf": vlf_block, "lf1": lf1_block, "dir": dir_block}


def _one(args: tuple[str, str, str, Path]) -> int:
    block, station, day, folder = args
    path, d = wide_path(block, station, day, folder), date.fromisoformat(day)
    if not path.exists():
        x = load_day(station, d)
        if x is None or not len(x.hours):
            return 0
        before = load_day(station, d - timedelta(days=1)) if block == "vlf" and 0 in x.hours else None
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npy")
        np.save(tmp, air_block(x.hours, station, d) if block == "air" else BUILDERS[block](x, before))
        tmp.replace(path)
    return path.stat().st_size


def build_wide(block: str, station_days: list[tuple[str, str]], folder: Path = WIDE, workers: int = 6) -> int:
    """Write the missing files of a block. Returns the total size in bytes."""
    total, jobs = 0, [(block, s, d, folder) for s, d in station_days]
    with ProcessPoolExecutor(workers) as pool:
        for i, size in enumerate(pool.map(_one, jobs, chunksize=2)):
            total += size
            if (i + 1) % 100 == 0 or i + 1 == len(jobs):
                log.info("%s %d/%d, %.1f GB", block, i + 1, len(jobs), total / 1e9)
    return total


def build_tonal(blocks: list[str], packs: Path, folder: Path = WIDE) -> int:
    """Write the missing files of the blocks of tonal.py, from the lf1 files and the hours of the packs. Uses the GPU
    when there is one. Returns the number of files written."""
    import torch

    device, n = "cuda" if torch.cuda.is_available() else "cpu", 0
    files = sorted((folder / "lf1").glob("*/*.npy"))
    for i, f in enumerate(files):
        station, day = f.parent.name, f.stem
        todo = [b for b in blocks if not wide_path(b, station, day, folder).exists()]
        if todo:
            lf1 = np.load(f)
            with np.load(packs / station / f"{day}.npz") as p:
                hours = p["hours"]
            for b in todo:
                path = wide_path(b, station, day, folder)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.stem + ".tmp.npy")
                np.save(tmp, tonal.BLOCKS[b](lf1, hours, device))
                tmp.replace(path)
                n += 1
        if (i + 1) % 100 == 0 or i + 1 == len(files):
            log.info("%s %d/%d", " ".join(blocks), i + 1, len(files))
    return n
