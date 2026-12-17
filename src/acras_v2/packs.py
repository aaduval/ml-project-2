"""CNN inputs: one pack per station-day with everything a training or scoring job needs, copied to Kuma.

    uv run python -m acras_v2.cli packs          # fold days and extra training days, never test days

data/v2/packs/<station>/<day>.npz, over the stored hours only (h of them):
    t0       int64    (,)            UNIX second of the day start
    hours    int16    (h,)           UTC hours stored, increasing
    z        float16  (h, 3600, 152) 5 Hz bands from 40 to 800 Hz, dB above the background / 10; 0 where not usable
    d        float16  (h, 3600, 3)   direction: elevation of the strongest direction / 90°, turn of the strongest
                                     azimuth since the second before / 180°, height of the azimuth peak / 40
    usable   bool     (h, 3600)      the second is valid and its background is known
    label    int8     (h, 3600)      POSITIVE, NEGATIVE or DONT_CARE (label table, 5° rule)
    near     bool     (h, 3600)      a jet or a helicopter within 5 km (hard negatives of the sampler)
    level    float16  (h, 3600)      mean LF level from 40 to 500 Hz, in dB (loud negatives of the sampler)

The direction series are smoothed like the features (3 s, and ±2° in azimuth). The raw azimuth is never stored.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v2.build import label_paths
from acras_v2.compact import DB_OFFSET, LF_LO_HZ, CompactDay, bands, load_day, usable
from acras_v2.config import DATA, EXCLUDED_STATION_DAYS
from acras_v2.models.features import _past_mean, peak_azimuth
from acras_v2.models.training import DIRECTION_SCALE, LOUD_BAND_HZ, OTHER_AIRCRAFT_M, load_split

log = logging.getLogger(__name__)

PACKS = DATA / "packs"
BAND_HZ = 5
N_DIRECTION = 3


def pack_path(station: str, day: date | str, folder: Path = PACKS) -> Path:
    return folder / station / f"{day}.npz"


def direction_series(direction: np.ndarray) -> np.ndarray:
    """(n, 225) direction counts of consecutive seconds -> (n, 3): elevation / 90°, azimuth turn / 180°, peak / 40."""
    d = direction.astype(np.float32)
    az = _past_mean(d[:, :180], 3)
    az = (az + np.roll(az, 1, axis=1) + np.roll(az, -1, axis=1)) / 3
    el = _past_mean(d[:, 180:], 3)
    peak = peak_azimuth(az)
    turn = (np.diff(peak, prepend=peak[:1]) + 180.0) % 360.0 - 180.0
    return np.stack([el.argmax(axis=1) * 2.0 / 90.0, turn / 180.0, az.max(axis=1) / DIRECTION_SCALE], axis=1)


def make_pack(x: CompactDay, labels: pd.DataFrame, t0: int) -> dict[str, np.ndarray]:
    """The pack arrays of one station-day from its compact file and its (whole-day) label table."""
    h = len(x.hours)
    z = bands(x, BAND_HZ)
    good = usable(x)
    z[~good] = 0.0
    rows = (x.hours.astype(np.int64)[:, None] * 3600 + np.arange(3600)).ravel()
    lab = labels.set_index("t").reindex(t0 + rows)
    near = ((lab["jet_dist_m"] < OTHER_AIRCRAFT_M) | (lab["heli_dist_m"] < OTHER_AIRCRAFT_M)).to_numpy()
    a, b = LOUD_BAND_HZ[0] - LF_LO_HZ, LOUD_BAND_HZ[1] - LF_LO_HZ + 1
    level = x.lf[:, :, a:b].mean(axis=2, dtype=np.float32) - DB_OFFSET
    d = direction_series(x.dir.reshape(h * 3600, -1)).reshape(h, 3600, N_DIRECTION)
    return {
        "t0": np.int64(t0),
        "hours": x.hours,
        "z": z.astype(np.float16),
        "d": np.where(good[..., None], d, 0).astype(np.float16),
        "usable": good,
        "label": lab["label"].to_numpy().astype(np.int8).reshape(h, 3600),
        "near": near.reshape(h, 3600),
        "level": level.astype(np.float16),
    }


def _one(args: tuple[str, str, Path]) -> str:
    station, day, folder = args
    path = pack_path(station, day, folder)
    if path.exists():
        return f"{station} {day} (kept)"
    x = load_day(station, date.fromisoformat(day))
    if x is None or not len(x.hours):
        return f"{station} {day} (no compact file)"
    labels = pd.read_parquet(label_paths(station, date.fromisoformat(day))[0], columns=["t", "label", "jet_dist_m",
                                                                                      "heli_dist_m"])  # fmt: skip
    t0 = int(np.datetime64(day, "s").astype(np.int64))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **make_pack(x, labels, t0))
    tmp.replace(path)
    return f"{station} {day}: {len(x.hours)} h"


def pack_station_days(extra: list[str]) -> list[tuple[str, str]]:
    """Station-days to pack: the fold days and the given extra days, never a test day or a faulty station-day."""
    split = load_split()
    days = sorted((set(split["folds"]) | set(extra)) - set(split["test"]))
    return [(s, d) for d in days for s in ("ACRAS1-8", "ACRAS2-8") if (s, d) not in EXCLUDED_STATION_DAYS]


def build_packs(station_days: list[tuple[str, str]], folder: Path = PACKS, workers: int = 6) -> None:
    jobs = [(s, d, folder) for s, d in station_days]
    with ProcessPoolExecutor(workers) as pool:
        for i, note in enumerate(pool.map(_one, jobs)):
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                log.info("packs %d/%d: %s", i + 1, len(jobs), note)
