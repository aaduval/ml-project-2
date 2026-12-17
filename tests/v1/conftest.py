import dataclasses
import shutil
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from helpers import straight_track, synthetic_block, ts, write_slot, write_tracks

from acras_v1.config import CFG, Config
from acras_v1.download import SoundSlot, load_slots, slot_path


@pytest.fixture
def tmp_cfg(tmp_path: Path) -> Config:
    """Config whose data and output directories are an isolated tmp dir."""
    return dataclasses.replace(CFG, data_root=tmp_path, out_root=tmp_path)


@pytest.fixture
def one_slot_study(tmp_cfg: Config) -> tuple[Config, SoundSlot]:
    """One 900 s prop slot (sound, labels, slots.parquet) on a winter study day; (cfg, slot)."""
    write_slot(tmp_cfg, "ACRAS1-8", date(2026, 1, 13), "prop")
    return tmp_cfg, load_slots(tmp_cfg)[0]


# --- tiny_study (Task 18) ----------------------------------------------------------------------

TINY_WEEKS_SUMMER = ("2025-07-07", "2025-07-14", "2025-07-21", "2025-07-28", "2025-08-04")
TINY_WEEKS_WINTER = ("2026-01-05", "2026-01-12", "2026-01-19", "2026-01-26", "2026-02-02")
TINY_EVAL_DAYS = ("2025-06-25", "2025-12-17")  # outside the study weeks
_DAY_S = 86_400
_SOURCE_DIR = (120, 16)  # (azimuth bin, elevation bin) of a steady background source


def _write_day_sound(cfg: Config, station: str, day: date, kind: str, n: int, hour: int,
                     labels: bool, tone_db: int = 0, tone_at: int = 300) -> None:
    """n seconds of sound from `hour` UTC in the whole-day file `download-eval` writes; all-NONE
    labels for the day if `labels`. `tone_db` adds a 60 s tone `tone_at` s in, as write_slot's
    PROP one."""
    from acras_v1.labels import Label, save_labels
    from acras_v1.sound import save_sound

    day0 = ts(day.isoformat())
    path = slot_path(cfg, SoundSlot(station, day0, day0 + _DAY_S, kind))
    path.parent.mkdir(parents=True, exist_ok=True)
    save_sound(synthetic_block(n=n, station=station, start_ts=day0 + hour * 3600,
                               burst=(tone_at, tone_at + 60, 100, tone_db) if tone_db else None,
                               fixed_dir=_SOURCE_DIR), path)
    if labels:
        save_labels(cfg, station, day, pd.DataFrame({
            "ts": day0 + np.arange(_DAY_S, dtype=np.int64),
            "label": np.full(_DAY_S, int(Label.NONE), dtype=np.int8),
        }))


def _prop_track(day: date, i: int, hour: int = 10, station: str = "ACRAS1-8",
                at_s: int = 330) -> pd.DataFrame:
    """A PROP aircraft 1 km from `station`, closest `at_s` s into `hour` UTC of `day` (by
    default mid-tone)."""
    closest = ts(day.isoformat()) + hour * 3600 + at_s
    track = straight_track(CFG.stations[station], 1.0, 1500.0, 60.0, closest, 600,
                           icao24=f"p{i:05d}")
    return track.assign(type_code="C172", callsign="TEST1")


def tiny_cfg(root: Path) -> Config:
    """tiny_study's config; a 120 s hum window keeps preprocessing its short sound quick."""
    mondays = [date.fromisoformat(w) for w in TINY_WEEKS_SUMMER + TINY_WEEKS_WINTER]
    return dataclasses.replace(
        CFG, data_root=root, out_root=root, hum_window_s=120,
        study_weeks_summer=TINY_WEEKS_SUMMER, study_weeks_winter=TINY_WEEKS_WINTER,
        val_days=tuple((m + timedelta(days=2)).isoformat() for m in mondays),
        eval_days=TINY_EVAL_DAYS, robustness_days=(),
    )


@pytest.fixture(scope="session")
def _tiny_study_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """tiny_study written once per session (compressing its sound takes seconds)."""
    from acras_v1.dataset import build_dataset
    from acras_v1.flights import build_passes, passes_path

    root = tmp_path_factory.mktemp("tiny_study")
    cfg = tiny_cfg(root)
    tracks = []
    for i, monday in enumerate(map(date.fromisoformat, cfg.study_weeks_summer
                                   + cfg.study_weeks_winter)):
        for st in sorted(cfg.stations):
            write_slot(cfg, st, monday + timedelta(days=1), "prop", tone_db=30,
                       fixed_dir=_SOURCE_DIR)
            _write_day_sound(cfg, st, monday + timedelta(days=2), "val", 1200, 14, labels=True,
                             tone_db=30)
            if not (i % 2 and st == "ACRAS2-8"):  # odd weeks: ACRAS2-8's tone has no aircraft
                tracks.append(_prop_track(monday + timedelta(days=2), 100 * (1 + i) + len(tracks),
                                          14, st))
        tracks.append(_prop_track(monday + timedelta(days=1), i))
    for day in map(date.fromisoformat, TINY_EVAL_DAYS):
        for st in sorted(cfg.stations):
            _write_day_sound(cfg, st, day, "eval", 900, 10, labels=False)
    trk = pd.concat(tracks, ignore_index=True)
    write_tracks(cfg, trk)
    passes_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    build_passes(trk, cfg).to_parquet(passes_path(cfg), index=False)
    build_dataset(cfg)
    return root


@pytest.fixture
def tiny_study(_tiny_study_root: Path, tmp_path: Path) -> Config:
    """Ten study weeks (5 summer, 5 winter: two per CV group) at both stations, in tmp_path.

    Per week and station: a 900 s prop slot on Tuesday 10:00 UTC (PROP labels and a 30 dB tone
    300-360 s into it; one PROP aircraft in tracks and passes) and 1200 s of sound from 14:00 on
    Wednesday, the week's val day (all-NONE labels; a 30 dB tone 300-360 s in with a
    PROP aircraft 1 km from the station (a hit), except ACRAS2-8 in odd weeks (no
    aircraft). The saturated baseline scores every tone ~1, so the cap binds across the lower
    candidates, where noise seconds become false alarms). Both eval days carry 900 s of sound and no
    labels. All sound has a steady background source at _SOURCE_DIR. Windows are built by
    build_dataset. Returns the study's config (data and outputs under tmp_path).
    """
    shutil.copytree(_tiny_study_root, tmp_path, dirs_exist_ok=True)
    return tiny_cfg(tmp_path)


# --- tiny_study_with_eval (Task 20) ------------------------------------------------------------


@pytest.fixture(scope="session")
def _tiny_study_with_eval_root(_tiny_study_root: Path, tmp_path_factory: pytest.TempPathFactory
                               ) -> Path:
    """tiny_study with an aircraft on each eval day, written once per session."""
    from acras_v1.flights import build_passes, passes_path

    root = tmp_path_factory.mktemp("tiny_study_with_eval")
    shutil.copytree(_tiny_study_root, root, dirs_exist_ok=True)
    cfg = tiny_cfg(root)
    days = [date.fromisoformat(d) for d in TINY_EVAL_DAYS]
    for day in days:
        for st in sorted(cfg.stations):  # replaces tiny_study's 900 s from 10:00
            _write_day_sound(cfg, st, day, "eval", 3900, 5, labels=False, tone_db=30,
                             tone_at=3530)
    trk = pd.concat([_prop_track(d, 50_000 + i, 5, at_s=3580) for i, d in enumerate(days)],
                    ignore_index=True)
    write_tracks(cfg, trk)  # new hourly files: tiny_study has no tracks on eval days
    passes = pd.concat([pd.read_parquet(passes_path(cfg)), build_passes(trk, cfg)],
                       ignore_index=True)
    passes.to_parquet(passes_path(cfg), index=False)
    return root


@pytest.fixture
def tiny_study_with_eval(_tiny_study_with_eval_root: Path, tmp_path: Path) -> Config:
    """tiny_study whose two eval days carry sound from 05:00 to 06:05 UTC at both stations (an
    hour of night, then 5 min of day), a 30 dB tone from 05:58:50 to 05:59:50, and one PROP
    aircraft flying east, closest 1 km south of ACRAS1-8 at 05:59:40 and about 1 km from
    ACRAS2-8 63 s later (06:00:43): a core pass at each station whose core (about +-1 min)
    straddles 06:00, its closest approach at night at ACRAS1-8 and by day at ACRAS2-8. Returns
    the config (data and outputs under tmp_path)."""
    shutil.copytree(_tiny_study_with_eval_root, tmp_path, dirs_exist_ok=True)
    return tiny_cfg(tmp_path)
