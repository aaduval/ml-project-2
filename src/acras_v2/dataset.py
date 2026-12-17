"""Model inputs: causal windows of frames, read from the memory-mapped frame arrays.

    store = FrameStore()
    w = get_window("ACRAS1-8", t, 30, store)   # the 30 frames ending at second t (inclusive), or None

A window is returned only if all its frames exist and are valid. Windows may cross midnight.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from acras_v2.config import BLOCK_SLICES, FRAMES, SECONDS_PER_DAY
from acras_v2.frames import frame_paths

STATION_NAMES = ("ACRAS1-8", "ACRAS2-8")  # index = station_id given to models


class FrameStore:
    """Opens frame arrays lazily as read-only memory maps and keeps them open."""

    def __init__(self, frames_dir: Path = FRAMES) -> None:
        self.frames_dir = frames_dir
        self._frames: dict[tuple[str, date], np.ndarray | None] = {}
        self._valid: dict[tuple[str, date], np.ndarray | None] = {}

    def _load(self, station: str, day: date) -> None:
        key = (station, day)
        if key in self._frames:
            return
        path, vpath = frame_paths(station, day, self.frames_dir)
        if vpath.exists():  # extra days keep only their valid flags: the frame array is deleted after compacting
            self._valid[key] = np.load(vpath)
            self._frames[key] = np.load(path, mmap_mode="r") if path.exists() else None
        else:
            self._frames[key] = self._valid[key] = None

    def frames(self, station: str, day: date) -> np.ndarray | None:
        self._load(station, day)
        return self._frames[(station, day)]

    def valid(self, station: str, day: date) -> np.ndarray:
        """Valid flags of a station-day (all False if the day was not built)."""
        self._load(station, day)
        v = self._valid[(station, day)]
        return v if v is not None else np.zeros(SECONDS_PER_DAY, dtype=bool)

    def set_valid(self, station: str, day: date, valid: np.ndarray) -> None:
        """Use these valid flags from now on, in this store only: the files do not change."""
        self._load(station, day)
        self._valid[(station, day)] = valid


def _day_and_row(t: int) -> tuple[date, int]:
    dt = datetime.fromtimestamp(int(t), tz=UTC)
    return dt.date(), dt.hour * 3600 + dt.minute * 60 + dt.second


def window_array(station: str, t: int, n: int, store: FrameStore) -> np.ndarray | None:
    """The n raw frames ending at second t (inclusive) as one array (n × 1451 columns, int16), or None if any frame
    of the window is missing or invalid."""
    day, row = _day_and_row(t)
    parts = []
    need, cur_day, end = n, day, row + 1
    while need > 0:
        frames, valid = store.frames(station, cur_day), store.valid(station, cur_day)
        if frames is None:
            return None
        start = max(0, end - need)
        if not valid[start:end].all():
            return None
        parts.append(frames[start:end])
        need -= end - start
        cur_day, end = cur_day - timedelta(days=1), SECONDS_PER_DAY
    return np.concatenate(parts[::-1], axis=0) if len(parts) > 1 else np.asarray(parts[0])


def get_window(station: str, t: int, n: int, store: FrameStore | None = None) -> dict | None:
    """The n frames ending at second t (inclusive), split into the six SONIC blocks (n × bins each).

    Returns None if any frame of the window is missing or invalid. Meteo inputs are not attached yet
    (`meteo_physics` and `meteo_full` are None).
    """
    x = window_array(station, t, n, store or FrameStore())
    if x is None:
        return None
    out = {name: x[:, sl] for name, sl in BLOCK_SLICES.items()}
    out.update(
        {"station": station, "station_id": STATION_NAMES.index(station), "t": int(t), "meteo_physics": None,
         "meteo_full": None}
    )  # fmt: skip
    return out


def window_ok(station: str, day: date, n: int, store: FrameStore | None = None) -> np.ndarray:
    """For every second of the day: True if the window of n frames ending there is complete and valid."""
    store = store or FrameStore()
    v = store.valid(station, day).astype(np.int32)
    prev = store.valid(station, day - timedelta(days=1)).astype(np.int32)[-(n - 1) :] if n > 1 else np.zeros(0, int)
    both = np.concatenate([prev, v])
    c = np.concatenate([[0], np.cumsum(both)])
    ends = np.arange(len(prev), len(both)) + 1
    return (c[ends] - c[ends - n]) == n
