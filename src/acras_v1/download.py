"""Plan, download and load the sound slots used for training and evaluation."""

import logging
import os
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from acras_v1.api import AuthError, fetch_sonic, iso
from acras_v1.config import Config
from acras_v1.sound import (
    SoundBlock,
    concat,
    empty,
    load_sound_file,
    save_sound,
    slice_time,
)

log = logging.getLogger(__name__)

DAY_S = 86_400
HOUR_S = 3_600
Kind = Literal["prop", "other", "none", "eval", "val"]
_PRIORITY: dict[str, int] = {"none": 0, "other": 1, "prop": 2}
_TMP_SUFFIX = ".tmp.npz"
_KIND_NONE, _KIND_OTHER = 0, 1


@dataclass(frozen=True)
class SoundSlot:
    station: str
    start_ts: int
    end_ts: int
    kind: Kind


def _day_start(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp())


def _day_of(ts: int) -> date:
    return datetime.fromtimestamp(ts, UTC).date()


def _none_slots(station: str, day: date, cfg: Config, rng: np.random.Generator) -> list[SoundSlot]:
    """Random slots, one per distinct hour, each lying inside its own UTC hour."""
    n = min(cfg.none_slots_per_day, 24)
    hours = np.sort(rng.choice(24, size=n, replace=False))
    lo, hi = cfg.hum_window_s, HOUR_S - cfg.none_slot_s
    out = []
    for h in hours:
        s = _day_start(day) + int(h) * HOUR_S + int(rng.integers(lo, hi + 1))
        out.append(SoundSlot(station, s - cfg.hum_window_s, s + cfg.none_slot_s, "none"))
    return out


def _pass_slots(rows: pd.DataFrame, station: str, kind: Kind, cfg: Config) -> list[SoundSlot]:
    return [
        SoundSlot(
            station,
            int(r.start_ts) - cfg.hum_window_s - cfg.slot_pad_s,
            int(r.end_ts) + cfg.slot_pad_s,
            kind,
        )
        for r in rows.itertuples()
    ]


def _merge(slots: list[SoundSlot]) -> list[SoundSlot]:
    """Merge overlapping or touching slots of one station; highest-priority kind wins."""
    out: list[SoundSlot] = []
    for s in sorted(slots, key=lambda x: (x.start_ts, x.end_ts)):
        if out and s.start_ts <= out[-1].end_ts:
            last = out[-1]
            kind = max(last.kind, s.kind, key=lambda k: _PRIORITY[k])
            out[-1] = SoundSlot(last.station, last.start_ts, max(last.end_ts, s.end_ts), kind)
        else:
            out.append(s)
    return out


def plan_slots(
    passes: pd.DataFrame, days: dict[str, list[date]], cfg: Config, seed: int
) -> list[SoundSlot]:
    """Prop, other and none slots per station and day, merged per station.

    Every (station, day, kind) draws from its own generator, so one day's passes never
    shift the random choices of another day (same config, same files across teammates).
    """
    station_index = {name: i for i, name in enumerate(sorted(cfg.stations))}

    def rng_for(station: str, day: date, kind: int) -> np.random.Generator:
        return np.random.default_rng([seed, station_index[station], day.toordinal(), kind])

    result: list[SoundSlot] = []
    for station in sorted(days):
        mine = passes[passes["station"] == station]
        day_of_pass = mine["tmin_ts"].map(_day_of)
        slots: list[SoundSlot] = []
        for day in sorted(days[station]):
            today = mine[day_of_pass == day]
            prop = today[
                (today["cls"] == "PROP")
                & today["airborne"]
                & (today["min_slant_km"] <= cfg.slot_prop_km)
            ]
            cand = today[
                today["cls"].isin(["JET", "HELI"]) & (today["min_slant_km"] <= cfg.slot_other_km)
            ].sort_values("pass_id")
            k = min(cfg.other_slots_per_day, len(cand))
            pick = rng_for(station, day, _KIND_OTHER).choice(len(cand), size=k, replace=False)
            chosen = cand.iloc[np.sort(pick)]
            slots += _pass_slots(prop, station, "prop", cfg)
            slots += _pass_slots(chosen, station, "other", cfg)
            slots += _none_slots(station, day, cfg, rng_for(station, day, _KIND_NONE))
        result += _merge(slots)
    return result


def planned_hours(slots: list[SoundSlot]) -> dict[str, float]:
    """Total planned sound hours per slot kind."""
    out: dict[str, float] = {}
    for s in slots:
        out[s.kind] = out.get(s.kind, 0.0) + (s.end_ts - s.start_ts) / HOUR_S
    return out


def estimated_gb(slots: list[SoundSlot], cfg: Config) -> float:
    """Download size estimate from cfg.mb_per_station_hour."""
    return sum(planned_hours(slots).values()) * cfg.mb_per_station_hour / 1000.0


def plan_eval_slots(
    days: list[date], cfg: Config, kind: Literal["eval", "val"] = "eval"
) -> list[SoundSlot]:
    """Whole UTC days for every station."""
    return [
        SoundSlot(st, _day_start(d), _day_start(d) + DAY_S, kind)
        for d in sorted(days)
        for st in sorted(cfg.stations)
    ]


def eval_slots(cfg: Config) -> list[SoundSlot]:
    """Eval and robustness days (kind eval) and val days (kind val).

    Robustness days are former eval days (Task 19), so their files keep the eval kind.
    """
    ev = [date.fromisoformat(d) for d in cfg.eval_days + cfg.robustness_days]
    va = [date.fromisoformat(d) for d in cfg.val_days]
    return plan_eval_slots(ev, cfg, "eval") + plan_eval_slots(va, cfg, "val")


def _sound_dir(cfg: Config) -> Path:
    return cfg.data_dir() / "raw" / "sound"


def slot_path(cfg: Config, slot: SoundSlot) -> Path:
    day = _day_of(slot.start_ts).isoformat()
    name = f"{slot.start_ts}_{slot.end_ts}_{slot.kind}.npz"
    return _sound_dir(cfg) / slot.station / day / name


_slot_path = slot_path  # historic private name, still used by older tests


def download_slots(client: Any, slots: list[SoundSlot], cfg: Config) -> tuple[int, int]:
    """Fetch missing slots one at a time; return (fetched, failed).

    An empty response is stored as an empty block so a rerun skips it. A failed slot
    is logged and left missing (a rerun retries it); AuthError aborts.
    """
    n = failed = 0
    for i, slot in enumerate(slots, 1):
        path = slot_path(cfg, slot)
        if path.exists():
            continue
        log.info(
            "slot %d/%d %s %s -> %s %s",
            i, len(slots), slot.station, iso(slot.start_ts), iso(slot.end_ts), slot.kind,
        )
        try:
            block = fetch_sonic(client, slot.station, slot.start_ts, slot.end_ts)
        except AuthError:
            raise
        except RuntimeError as e:
            log.error(
                "slot %s %d-%d (%s) failed: %s",
                slot.station, slot.start_ts, slot.end_ts, slot.kind, e,
            )
            failed += 1
            continue
        if len(block.t) == 0:
            log.warning("empty response for %s %d-%d", slot.station, slot.start_ts, slot.end_ts)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + _TMP_SUFFIX)
        save_sound(block, tmp)
        os.replace(tmp, path)
        del block
        n += 1
    return n, failed


def _parse_name(path: Path) -> tuple[int, int] | None:
    parts = path.stem.split("_")
    if path.name.endswith(_TMP_SUFFIX) or len(parts) != 3:
        return None
    return int(parts[0]), int(parts[1])


def load_sound(cfg: Config, station: str, start_ts: int, end_ts: int) -> SoundBlock:
    """All stored seconds of `station` in [start_ts, end_ts), merged across files."""
    root = _sound_dir(cfg) / station
    blocks = []
    day = _day_of(start_ts) - timedelta(days=1)  # a file may start the day before
    while _day_start(day) < end_ts:
        for path in sorted((root / day.isoformat()).glob("*.npz")):
            span = _parse_name(path)
            if span and span[0] < end_ts and span[1] > start_ts:
                blocks.append(load_sound_file(path))
        day += timedelta(days=1)
    if not blocks:
        return empty(station)
    return slice_time(concat(blocks), start_ts, end_ts)


def assert_not_eval(ts_or_days: Iterable[Any] | np.ndarray, cfg: Config) -> None:
    """Raise RuntimeError naming the first held-out day (eval or robustness) among epoch seconds
    or dates: only the final evaluation may read those days."""
    items = np.asarray(ts_or_days) if isinstance(ts_or_days, np.ndarray) else list(ts_or_days)
    days: set[date] = set()
    if isinstance(items, np.ndarray):
        days = {_day_of(int(d) * DAY_S) for d in np.unique(items // DAY_S)}
    else:
        for x in items:
            days.add(x if isinstance(x, date) else _day_of(int(x)))
    held_out = set(cfg.eval_days) | set(cfg.robustness_days)
    bad = sorted(d.isoformat() for d in days if d.isoformat() in held_out)
    if bad:
        raise RuntimeError(
            f"held-out day {bad[0]} (eval or robustness) must never enter training or CV data"
        )


def slots_path(cfg: Config) -> Path:
    return cfg.data_dir() / "interim" / "slots.parquet"


def load_slots(cfg: Config) -> list[SoundSlot]:
    df = pd.read_parquet(slots_path(cfg))
    return [
        SoundSlot(str(r.station), int(r.start_ts), int(r.end_ts), r.kind)  # type: ignore[arg-type]
        for r in df.itertuples()
    ]


def save_slots(cfg: Config, slots: list[SoundSlot]) -> None:
    df = pd.DataFrame(
        [(s.station, s.start_ts, s.end_ts, s.kind) for s in slots],
        columns=["station", "start_ts", "end_ts", "kind"],
    )
    path = slots_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
