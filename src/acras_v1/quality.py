"""Data quality gate: outages, missing hours, completeness and the electrical-fault flag."""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v1.config import Config, all_study_days, in_outage
from acras_v1.download import load_sound
from acras_v1.sound import SoundBlock

log = logging.getLogger(__name__)

HOUR_S = 3600
DAY_S = 86_400
COLUMNS = ["station", "day", "kind", "n_records", "complete_hours", "fault"]


def quality_path(cfg: Config) -> Path:
    return cfg.data_dir() / "interim" / "quality.parquet"


def _epoch(iso: str) -> int:
    return int(datetime.fromisoformat(iso).timestamp())


def excluded_day(station: str, day: date, cfg: Config) -> bool:
    """True if the station was in a known outage on `day`."""
    return in_outage(station, day, cfg)


def excluded_hour(ts: int, cfg: Config) -> bool:
    """True if the UTC hour containing `ts` is a known missing hour."""
    hour = ts - ts % HOUR_S
    return any(_epoch(h) == hour for h in cfg.missing_hours_utc)


def hour_completeness(block: SoundBlock) -> pd.DataFrame:
    """Records per UTC hour; an hour is complete with 3600 distinct seconds."""
    hours = block.t // HOUR_S * HOUR_S
    uniq, counts = np.unique(hours, return_counts=True)
    return pd.DataFrame(
        {"hour_ts": uniq, "n_records": counts, "complete": counts >= HOUR_S}
    )


def fault_flag(block: SoundBlock, cfg: Config) -> bool | None:
    """True if the night-time median energy-mean LF level in cfg.fault_band_hz exceeds cfg.fault_db.

    Per second the level is 10*log10(mean(10**(x/10))) over the band, so narrow
    mains-harmonic lines on a quiet background are not averaged away.

    None when the block has no seconds in cfg.fault_hours_utc (unknown, not clean).
    """
    lo, hi = cfg.fault_hours_utc
    hour = block.t // HOUR_S % 24
    night = (hour >= lo) & (hour < hi)
    if not night.any():
        return None
    f_lo, f_hi = cfg.fault_band_hz
    band = block.lf[night, f_lo : f_hi + 1].astype(np.float64)
    level = 10.0 * np.log10(np.mean(10.0 ** (band / 10.0), axis=1))
    return bool(np.median(level) > cfg.fault_db)


def select_days(cfg: Config) -> dict[str, list[date]]:
    """Study days per station minus outages and (when known) faulty station-days."""
    faulty: set[tuple[str, str]] = set()
    path = quality_path(cfg)
    if path.exists():
        q = pd.read_parquet(path)
        bad = q[q["fault"].eq(True)]
        faulty = set(zip(bad["station"], bad["day"], strict=True))
    return {
        st: [
            d
            for d in all_study_days(cfg)
            if not excluded_day(st, d, cfg) and (st, d.isoformat()) not in faulty
        ]
        for st in cfg.stations
    }


def _day_rows(cfg: Config) -> list[tuple[str, date, str]]:
    val = {date.fromisoformat(d) for d in cfg.val_days}
    evals = {date.fromisoformat(d) for d in cfg.eval_days}
    days = [(d, "val" if d in val else "study") for d in all_study_days(cfg)]
    days += [(d, "eval") for d in sorted(evals)]
    days += [(d, "val") for d in sorted(val - set(all_study_days(cfg)))]
    return [(st, d, kind) for st in cfg.stations for d, kind in days]


def _day_quality(cfg: Config, station: str, day: date, kind: str) -> dict:
    start = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp())
    block = load_sound(cfg, station, start, start + DAY_S)
    comp = hour_completeness(block)
    complete = set(comp.loc[comp["complete"], "hour_ts"])
    n_ok = sum(
        1
        for h in range(start, start + DAY_S, HOUR_S)
        if h in complete or excluded_hour(h, cfg)
    )
    return {
        "station": station,
        "day": day.isoformat(),
        "kind": kind,
        "n_records": len(block.t),
        "complete_hours": n_ok,
        "fault": fault_flag(block, cfg),
    }


def quality_report(cfg: Config) -> pd.DataFrame:
    """One row per station x day over study, val and eval days; written to parquet."""
    rows = [_day_quality(cfg, st, d, kind) for st, d, kind in _day_rows(cfg)]
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["fault"] = df["fault"].astype(object)
    path = quality_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def expected_seconds(day: str, cfg: Config) -> int:
    """Seconds in the UTC day `day` (ISO date) minus its known missing hours."""
    start = _epoch(f"{day}T00:00:00+00:00")
    missing = sum(excluded_hour(h, cfg) for h in range(start, start + DAY_S, HOUR_S))
    return DAY_S - HOUR_S * missing


def check_eval_days(cfg: Config) -> pd.DataFrame:
    """Eval/val station-days that are faulty or have under cfg.min_day_coverage of their seconds.

    Coverage, not whole hours: a few short dropouts spoil every hour they touch while
    leaving the day usable (scoring already skips windows that contain a gap).
    """
    q = pd.read_parquet(quality_path(cfg)) if quality_path(cfg).exists() else quality_report(cfg)
    faulty = q["fault"].eq(True)
    gated = q["kind"].isin(["eval", "val"])
    expected = q["day"].map(lambda d: expected_seconds(d, cfg))
    incomplete = q["n_records"] < cfg.min_day_coverage * expected
    return q[gated & (faulty | incomplete)].reset_index(drop=True)

