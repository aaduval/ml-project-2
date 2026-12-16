"""Ordinary hours: hours without any propeller, for training only, so that the models hear more of what is not one.

    uv run python -m acras_v2.cli ordinary list        # the choice, no network
    uv run python -m acras_v2.cli ordinary download    # about 25 MB of traffic per hour, resumes
    uv run python -m acras_v2.cli ordinary build       # packs, 1 Hz block and distances of the aircraft

Why: every extra hour was chosen because an aircraft we care about was there (a propeller or a helicopter). The other
sounds of the year are only heard on the fold days. 1,100 of the new hours have a jet within 5 km; 400 have none, half
by day and half by night as far as they exist (nearly every day hour without a propeller has a jet). They are taken
on the extra training days, which follow the rules on test days, held-out days and folds.

Everything lives in data/v2/ordinary (raw, packs, wide), apart from the other hours: no file of an earlier run
changes, and a run uses them only when its config says `ordinary = true`. Each hour stands alone, so its first 5
minutes have no background yet and are not used.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np
import pandas as pd

from acras_v2.api import RawCache
from acras_v2.build import label_paths
from acras_v2.config import DATA, EXCLUDED_STATION_DAYS
from acras_v2.dataset import STATION_NAMES, FrameStore
from acras_v2.models.training import OTHER_AIRCRAFT_M, extra_days_of
from acras_v2.schema import NEGATIVE, POSITIVE

log = logging.getLogger(__name__)

ORDINARY = DATA / "ordinary"
HOURS_FILE = ORDINARY / "hours.parquet"
JET_S = 300  # a jet hour has a jet within 5 km during at least this long
DAY_HOURS = (6, 19)  # UTC, first and last
N_JET, N_OTHER = 1100, 400


def pick_hours(table: pd.DataFrame, n_jet: int = N_JET, n_other: int = N_OTHER, seed: int = 0) -> pd.DataFrame:
    """Hours to download, in random order, as many at each station. table: one row per station-hour with station, day,
    hour, jet_s and prop_s (seconds with a jet within 5 km, and positive seconds) and stored (already downloaded)."""
    free = table[~table["stored"] & (table["prop_s"] == 0)].sort_values(["station", "day", "hour"])
    rng = np.random.default_rng(seed)
    parts = []
    stations = free["station"].nunique()
    for _, rows in free.groupby("station"):
        jet = np.flatnonzero(rows["jet_s"] >= JET_S)
        by_day = rows["hour"].between(*DAY_HOURS).to_numpy()
        other = rng.permutation(np.flatnonzero(rows["jet_s"] < JET_S))
        day, night = other[by_day[other]], other[~by_day[other]]
        n = n_other // stations
        n_night = min(len(night), max(n // 2, n - len(day)))  # one half each, the other fills a shortage
        other = np.concatenate([night[:n_night], day[: n - n_night]])
        jet = rng.choice(jet, size=min(n_jet // stations, len(jet)), replace=False)
        for kind, at in (("jet", jet), ("other", other)):
            parts.append(rows.iloc[np.sort(at)].assign(kind=kind))
    out = pd.concat(parts, ignore_index=True)
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


def _hours_of(args: tuple[str, str]) -> pd.DataFrame:
    station, day = args
    d = date.fromisoformat(day)
    lab = pd.read_parquet(label_paths(station, d)[0], columns=["label", "jet_dist_m"])
    hour = np.arange(len(lab)) // 3600
    cache = RawCache()
    return pd.DataFrame(
        {
            "station": station,
            "day": day,
            "hour": np.arange(24),
            "jet_s": np.bincount(hour, (lab["jet_dist_m"] < OTHER_AIRCRAFT_M).to_numpy(), 24).astype(int),
            "prop_s": np.bincount(hour, (lab["label"] == POSITIVE).to_numpy(), 24).astype(int),
            "known_s": np.bincount(hour, (lab["label"] == NEGATIVE).to_numpy(), 24).astype(int),
            "stored": [cache.sonic(station, d, h).exists() for h in range(24)],
        }
    )


def chosen_hours(workers: int = 6) -> pd.DataFrame:
    """The hours of this experiment, chosen once and kept in HOURS_FILE. Hours with less than 30 min of certain
    negatives (holes in the flight data, aircraft of unknown type) are left out."""
    if not HOURS_FILE.exists():
        from acras_v2.extra_build import extra_training_days

        days = extra_days_of({"extra": True}, extra_training_days())
        jobs = [(s, d) for s in STATION_NAMES for d in days if (s, d) not in EXCLUDED_STATION_DAYS]
        jobs = [(s, d) for s, d in jobs if label_paths(s, date.fromisoformat(d))[0].exists()]
        with ProcessPoolExecutor(workers) as pool:
            table = pd.concat(list(pool.map(_hours_of, jobs, chunksize=8)), ignore_index=True)
        HOURS_FILE.parent.mkdir(parents=True, exist_ok=True)
        pick_hours(table[table["known_s"] >= 1800]).to_parquet(HOURS_FILE, index=False)
    return pd.read_parquet(HOURS_FILE)


def _build_day(args: tuple[str, str]) -> dict:
    import gc

    from acras_v2.extra_build import _remove, good_hours
    from acras_v2.frames import build_frames
    from acras_v2.packs import make_pack, pack_path
    from acras_v2.wide import lf1_block, wide_path

    station, day = args
    d, cache = date.fromisoformat(day), RawCache(ORDINARY / "raw")
    path, fine = pack_path(station, day, ORDINARY / "packs"), wide_path("lf1", station, day, ORDINARY / "wide")
    row = {"station": station, "day": day, "kept": 0, "faulty": 0, "dead_mic": 0}
    if path.exists() and fine.exists():
        return row
    tmp = ORDINARY / "frames_tmp" / f"{station}_{day}"
    build_frames(cache, station, d, tmp, overwrite=True)
    store = FrameStore(tmp)
    x, _, _, faulty, dead = good_hours(station, d, store)
    del store
    gc.collect()
    _remove(tmp)
    row |= {"kept": len(x.hours), "faulty": int(faulty.sum()), "dead_mic": int(dead.sum())}
    if not len(x.hours):
        return row
    labels = pd.read_parquet(label_paths(station, d)[0], columns=["t", "label", "jet_dist_m", "heli_dist_m"])
    fine.parent.mkdir(parents=True, exist_ok=True)
    np.save(fine, lf1_block(x))
    path.parent.mkdir(parents=True, exist_ok=True)
    half = path.with_name(path.stem + ".tmp.npz")
    np.savez(half, **make_pack(x, labels, int(np.datetime64(day, "s").astype(np.int64))))
    half.replace(path)
    return row


def build_air() -> int:
    """Distances of the aircraft (wide.py, "air") for every pack of ordinary hours. Returns the number of files."""
    from acras_v2.wide import air_block, wide_path

    files = sorted((ORDINARY / "packs").glob("*/*.npz"))
    for f in files:
        with np.load(f) as p:
            block = air_block(p["hours"], f.parent.name, date.fromisoformat(f.stem))
        path = wide_path("air", f.parent.name, f.stem, ORDINARY / "wide")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, block)
    return len(files)


def build_ordinary(workers: int = 6) -> pd.DataFrame:
    """Packs (and 1 Hz blocks) of every downloaded ordinary hour. Days already built are kept."""
    cache, hours = RawCache(ORDINARY / "raw"), chosen_hours()
    here = [cache.sonic(r.station, date.fromisoformat(r.day), r.hour).exists() for r in hours.itertuples()]
    jobs = list(hours[here][["station", "day"]].drop_duplicates().itertuples(index=False, name=None))
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for i, row in enumerate(pool.map(_build_day, jobs)):
            rows.append(row)
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                log.info("ordinary days %d/%d, hours kept %d", i + 1, len(jobs), sum(r["kept"] for r in rows))
    return pd.DataFrame(rows)
