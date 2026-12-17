"""Frame arrays: SONIC replies of one station-day -> data/v2/frames/<station>/<day>.npy (86,400 × 1,451 int16)
plus <day>_valid.npy (bool). Row k is the second day_start + k. Columns are the six blocks of config.BLOCKS.

A frame is valid when its second is present in all six arrays of the reply with the expected number of bins. Before
FIRST_DAY the stations sent no VLF: there, the three LF arrays are enough, and the VLF columns of such a row are zero.
Invalid rows are zero-filled and must never be read as silence.
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

import numpy as np

from acras_v2.api import RawCache, day_start
from acras_v2.config import (
    BLOCK_SLICES,
    BLOCKS,
    FIRST_DAY,
    FRAMES,
    N_COLUMNS,
    REST_BLOCK_KEYS,
    SECONDS_PER_DAY,
)

log = logging.getLogger(__name__)

DTYPE = np.int16


def frame_paths(station: str, day: date, frames_dir: Path = FRAMES) -> tuple[Path, Path]:
    folder = frames_dir / station
    return folder / f"{day.isoformat()}.npy", folder / f"{day.isoformat()}_valid.npy"


def needed_blocks(day: date) -> list[int]:
    """Indices in BLOCKS of the arrays a valid second must have."""
    return [i for i, (_name, band, _array, _n) in enumerate(BLOCKS) if band == "lf" or day >= FIRST_DAY]


def fill_hour(reply: dict, t0_ms: int, out: np.ndarray, valid_parts: np.ndarray) -> int:
    """Write one REST SONIC reply into the day array. Returns the number of out-of-range values clipped."""
    clipped = 0
    info = np.iinfo(DTYPE)
    for b, (name, _band, _array, n_bins) in enumerate(BLOCKS):
        entries = reply.get(REST_BLOCK_KEYS[name]) or []
        if not entries:
            continue
        rows = np.fromiter(((e["startTime"] - t0_ms) // 1000 for e in entries), dtype=np.int64, count=len(entries))
        ok = np.array([len(e["values"] or []) == n_bins for e in entries]) & (rows >= 0) & (rows < SECONDS_PER_DAY)
        if not ok.any():
            continue
        vals = np.array([e["values"] for e, good in zip(entries, ok, strict=True) if good], dtype=np.int64)
        clipped += int(((vals < info.min) | (vals > info.max)).sum())
        out[rows[ok], BLOCK_SLICES[name]] = np.clip(vals, info.min, info.max).astype(DTYPE)
        valid_parts[rows[ok], b] = True
    return clipped


def build_frames(cache: RawCache, station: str, day: date, frames_dir: Path = FRAMES, overwrite: bool = False) -> dict:
    """Build the frame array of one station-day from the cached SONIC hours. Returns summary numbers."""
    path, vpath = frame_paths(station, day, frames_dir)
    hours = [cache.sonic(station, day, h) for h in range(24)]
    n_hours = sum(p.exists() for p in hours)
    meta = path.with_name(f"{day.isoformat()}_meta.json")
    built_hours = json.loads(meta.read_text(encoding="utf-8"))["hours_cached"] if meta.exists() else -1
    if path.exists() and vpath.exists() and built_hours == n_hours and not overwrite:
        valid = np.load(vpath)
        return {"station": station, "day": day.isoformat(), "hours_cached": n_hours, "valid_s": int(valid.sum())}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=DTYPE, shape=(SECONDS_PER_DAY, N_COLUMNS))
    out[:] = 0
    valid_parts = np.zeros((SECONDS_PER_DAY, len(BLOCKS)), dtype=bool)
    t0_ms = int(day_start(day).timestamp()) * 1000
    clipped = 0
    for p in hours:
        if p.exists():
            clipped += fill_hour(RawCache.read_json(p), t0_ms, out, valid_parts)
    valid = valid_parts[:, needed_blocks(day)].all(axis=1)
    out[~valid] = 0
    out.flush()
    del out
    tmp.replace(path)
    np.save(vpath, valid)
    meta.write_text(json.dumps({"hours_cached": n_hours}), encoding="utf-8")  # rebuilt when more hours arrive
    summary = {
        "station": station,
        "day": day.isoformat(),
        "hours_cached": n_hours,
        "valid_s": int(valid.sum()),
        "partial_s": int((valid_parts.any(axis=1) & ~valid).sum()),
        "clipped_values": clipped,
    }
    for b, (name, *_rest) in enumerate(BLOCKS):
        summary[f"present_{name}_s"] = int(valid_parts[:, b].sum())
    return summary
