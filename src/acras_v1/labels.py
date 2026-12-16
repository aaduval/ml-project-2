"""Per-second ground-truth labels per station from ADS-B geometry (spec 6.5)."""

import json
import logging
import math
import os
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, date, datetime
from enum import IntEnum
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v1.aircraft_types import AircraftClass
from acras_v1.config import Config, Station
from acras_v1.flights import load_tracks, passes_path
from acras_v1.geometry import apparent_geometry, interpolate_tracks
from acras_v1.meteo import load_meteo, temperature_at
from acras_v1.quality import excluded_hour

log = logging.getLogger(__name__)

DAY_S = 86_400
HOUR_S = 3600
TRACK_LEAD_S = 600  # tracks are loaded from day - 600 s so labels after 00:00 see earlier aircraft
LABEL_COLS = ["ts", "label", "prop_icao", "nearest_km", "nearest_cls"]
_OTHER_CORE = (AircraftClass.JET, AircraftClass.HELI)
_TYPED = tuple(c for c in AircraftClass if c is not AircraftClass.UNKNOWN)


SweepProvider = Callable[[str, date], np.ndarray | None]


class Label(IntEnum):
    NONE = 0
    PROP = 1
    OTHER = 2
    UNSURE = 3


def day_start(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp())


def labels_path(cfg: Config, station: str, day: date) -> Path:
    return cfg.data_dir() / "interim" / "labels" / station / f"{day.isoformat()}.parquet"


def calibration_path(cfg: Config) -> Path:
    return cfg.data_dir() / "interim" / "calibration.json"


def inaudible_path(cfg: Config) -> Path:
    return cfg.data_dir() / "interim" / "inaudible.parquet"


def load_delta(cfg: Config) -> dict[str, float]:
    """Sound delay offset per station: calibration.json "delta_s" if fitted, else the config."""
    delta = {st: float(v) for st, v in cfg.delay_offset_s.items()}
    path = calibration_path(cfg)
    if not path.exists():
        return delta
    fitted = json.loads(path.read_text()).get("delta_s") or {}
    usable = {
        st: float(v)
        for st, v in fitted.items()
        if isinstance(v, int | float) and math.isfinite(v)
    }
    skipped = sorted(set(fitted) - set(usable))
    if skipped:
        log.warning("calibration.json has no usable delta_s for %s; using the config value", skipped)
    return {**delta, **usable}


def _containing_pass(icao24: np.ndarray, ts: np.ndarray, passes: pd.DataFrame) -> np.ndarray:
    """Row position in `passes` of the pass with the same icao24 and start_ts <= ts <= end_ts, else -1.

    Assumes passes of one aircraft do not overlap (true for one station's passes).
    """
    out = np.full(len(ts), -1, dtype=np.int64)
    if len(ts) == 0 or passes.empty:
        return out
    left = pd.DataFrame(
        {"icao24": np.asarray(icao24, dtype=object), "ts": np.asarray(ts, dtype=float),
         "row": np.arange(len(ts))}
    ).sort_values("ts", kind="stable")
    right = pd.DataFrame(
        {"icao24": passes["icao24"].to_numpy(dtype=object),
         "start": passes["start_ts"].to_numpy(dtype=float),
         "end": passes["end_ts"].to_numpy(dtype=float), "pos": np.arange(len(passes))}
    ).sort_values("start", kind="stable")
    m = pd.merge_asof(left, right, left_on="ts", right_on="start", by="icao24", direction="backward")
    inside = (m["ts"] <= m["end"]).to_numpy()  # no earlier pass -> NaN end -> False
    out[m["row"].to_numpy()[inside]] = m["pos"].to_numpy()[inside].astype(np.int64)
    return out


def classes_from_passes(tracks: pd.DataFrame, passes: pd.DataFrame, station: str) -> pd.DataFrame:
    """Copy of tracks whose cls is the station's pass cls inside each pass (ADS-B time).

    Labels then use the same class as the passes (and the evaluation truth built from them);
    points outside the station's passes keep the tracks' own cls.
    """
    own = passes[passes["station"] == station]
    pos = _containing_pass(tracks["icao24"].to_numpy(), tracks["ts"].to_numpy(), own)
    cls = tracks["cls"].to_numpy(dtype=object).copy()
    hit = pos >= 0
    cls[hit] = own["cls"].to_numpy(dtype=object)[pos[hit]]
    return tracks.assign(cls=cls)


def _near_any(mask: np.ndarray, m: int) -> np.ndarray:
    """True where `mask` is true at any position within m (inclusive): a moving max."""
    c = np.concatenate([[0], np.cumsum(mask, dtype=np.int64)])
    i = np.arange(mask.size)
    return c[np.minimum(i + m + 1, mask.size)] - c[np.maximum(i - m, 0)] > 0


def _radius_km(cls: pd.Series, on_ground: np.ndarray, cfg: Config) -> np.ndarray:
    """Outer radius per row: ground_outer_km on the ground or for GROUND, else outer_km[cls]."""
    outer = cls.map(cfg.outer_km).astype(float).fillna(cfg.outer_km[AircraftClass.UNKNOWN])
    ground = on_ground | (cls == AircraftClass.GROUND).to_numpy()
    return np.where(ground, cfg.ground_outer_km, outer.to_numpy())


def _first_per_second(
    idx: np.ndarray, slant: np.ndarray, n: int, values: np.ndarray, fill: object
) -> np.ndarray:
    """Per grid second, `values` of the row with the smallest slant range; `fill` where no row."""
    out = np.full(n, fill, dtype=values.dtype)
    if idx.size:
        order = np.lexsort((slant, idx))
        uniq, first = np.unique(idx[order], return_index=True)
        out[uniq] = values[order][first]
    return out


def _grid_rows(app: pd.DataFrame, lo: int, n: int, cfg: Config) -> dict[str, np.ndarray]:
    """Per-row flags of the apparent-geometry rows that fall on the grid [lo, lo + n)."""
    idx_all = app["ts_sound"].to_numpy(dtype=np.int64) - lo
    a = app[(idx_all >= 0) & (idx_all < n)]
    a = a.sort_values("slant_km", kind="stable").drop_duplicates(["icao24", "ts_sound"])
    cls = a["cls"].astype(object)
    on_ground = a["on_ground"].to_numpy(dtype=bool)
    slant = a["slant_km"].to_numpy(dtype=float)
    core_r = cls.map(cfg.core_km).astype(float).to_numpy()  # NaN for a class without a core
    core = ~on_ground & (slant <= core_r)
    is_prop = (cls == AircraftClass.PROP).to_numpy()
    prop_core = core & is_prop & (a["elevation_deg"].to_numpy(dtype=float) >= cfg.elev_cutoff_deg)
    other_core = core & cls.isin(_OTHER_CORE).to_numpy()
    untyped = ~cls.isin(_TYPED).to_numpy()  # UNKNOWN (or unmapped): may be a prop
    other_cls = (cls == AircraftClass.OTHER).to_numpy()  # e.g. a gyroplane: may be a prop too
    zone = (slant <= _radius_km(cls, on_ground, cfg)) | prop_core | other_core
    return {
        "idx": a["ts_sound"].to_numpy(dtype=np.int64) - lo, "slant": slant,
        "icao24": a["icao24"].to_numpy(dtype=object), "cls": cls.to_numpy(dtype=object),
        "prop_core": prop_core, "other_core": other_core, "zone": zone,
        "blocks_other": zone & (is_prop | untyped | other_cls),
    }


def _base_labels(r: dict[str, np.ndarray], n: int) -> np.ndarray:
    """Rule 4 (with R26): PROP / OTHER / NONE / UNSURE per second before margins.

    OTHER needs no PROP, no untyped and no OTHER-class aircraft near: OTHER seconds are training negatives.
    """
    def count(flag: str) -> np.ndarray:
        return np.bincount(r["idx"][r[flag]], minlength=n)

    n_zone = count("zone")
    base = np.full(n, Label.UNSURE, dtype=np.int8)
    base[n_zone == 0] = Label.NONE
    base[(count("prop_core") > 0) & (n_zone == 1)] = Label.PROP
    base[(count("other_core") > 0) & (count("blocks_other") == 0)] = Label.OTHER
    return base


def _apply_margins(base: np.ndarray, m: int) -> np.ndarray:
    """Rule 5: NONE near any non-NONE, and PROP/OTHER near a different label, become UNSURE."""
    out = base.copy()
    out[(base == Label.NONE) & _near_any(base != Label.NONE, m)] = Label.UNSURE
    for lab in (Label.PROP, Label.OTHER):
        out[(base == lab) & _near_any(base != lab, m)] = Label.UNSURE
    return out


def _excluded_mask(start: int, cfg: Config) -> np.ndarray:
    hours = [excluded_hour(start + h * HOUR_S, cfg) for h in range(DAY_S // HOUR_S)]
    return np.repeat(np.array(hours, dtype=bool), HOUR_S)


def label_station_day(
    station: Station,
    day: date,
    tracks_1s: pd.DataFrame,
    temp_c: float,
    delta_s: float,
    cfg: Config,
    sweep: np.ndarray | None = None,
) -> pd.DataFrame:
    """One label per sound second of `day` (UTC) at `station`, from 1 Hz tracks.

    Columns: ts, label (Label as int8), prop_icao (the nearest aircraft meeting the PROP core
    rule, NA if none), nearest_km and nearest_cls (nearest aircraft of any class; NaN / "" if none).
    `sweep` (bool[86400]) marks overhead sweeping sources; it turns NONE seconds into UNSURE.
    """
    if sweep is not None and np.shape(sweep) != (DAY_S,):
        raise ValueError(f"sweep must have {DAY_S} entries (one per second), got {np.shape(sweep)}")
    start, pad = day_start(day), cfg.margin_s
    lo, n = start - pad, DAY_S + 2 * pad  # pad so margins see the neighbouring days' seconds
    r = _grid_rows(apparent_geometry(tracks_1s, station, temp_c, delta_s), lo, n, cfg)
    label = _apply_margins(_base_labels(r, n), cfg.margin_s)[pad: pad + DAY_S]
    if sweep is not None:
        label[(label == Label.NONE) & np.asarray(sweep, dtype=bool)] = Label.UNSURE
    label[_excluded_mask(start, cfg)] = Label.UNSURE
    pc, day_part = r["prop_core"], slice(pad, pad + DAY_S)
    prop_icao = _first_per_second(r["idx"][pc], r["slant"][pc], n, r["icao24"][pc], None)
    return pd.DataFrame(
        {
            "ts": np.arange(start, start + DAY_S, dtype=np.int64),
            "label": label.astype(np.int8),
            "prop_icao": prop_icao[day_part],
            "nearest_km": _first_per_second(r["idx"], r["slant"], n, r["slant"], np.nan)[day_part],
            "nearest_cls": _first_per_second(r["idx"], r["slant"], n, r["cls"], "")[day_part],
        }
    )[LABEL_COLS]


def apply_audibility(
    labels: pd.DataFrame, inaudible: pd.DataFrame, station: str | None = None
) -> pd.DataFrame:
    """Copy of labels where PROP seconds of inaudible passes become UNSURE (never NONE).

    `inaudible` has icao24, start_ts, end_ts in sound time (inclusive). A table with a
    `station` column (data/interim/inaudible.parquet) is filtered to `station`, which is then
    required.
    """
    rows = inaudible
    if "station" in inaudible.columns:
        if station is None:
            raise ValueError("inaudible has a station column: pass station= to filter it")
        rows = inaudible[inaudible["station"] == station]
    label = labels["label"].to_numpy().copy()
    is_prop = np.flatnonzero(label == Label.PROP)
    pos = _containing_pass(
        labels["prop_icao"].to_numpy(dtype=object)[is_prop], labels["ts"].to_numpy()[is_prop], rows
    )
    label[is_prop[pos >= 0]] = Label.UNSURE
    return labels.assign(label=label.astype(labels["label"].dtype))


def save_labels(cfg: Config, station: str, day: date, labels: pd.DataFrame) -> Path:
    """Write labels atomically to data/interim/labels/{station}/{day}.parquet."""
    path = labels_path(cfg, station, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    labels.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return path


def load_labels(cfg: Config, station: str, day: date) -> pd.DataFrame:
    path = labels_path(cfg, station, day)
    if not path.exists():
        raise FileNotFoundError(f"no labels for {station} {day}: run `acras-v1 label` first")
    return pd.read_parquet(path)


def load_day_inputs(
    cfg: Config, day: date, stations: Iterable[str], delta: Mapping[str, float]
) -> tuple[pd.DataFrame, dict[str, tuple[float, float]]]:
    """What labels and evaluation truth both need for one UTC day: 1-s tracks from TRACK_LEAD_S
    before it, and per station (the day's noon temperature in C, the calibrated delay in s)."""
    start = day_start(day)
    tracks = interpolate_tracks(load_tracks(cfg, start - TRACK_LEAD_S, start + DAY_S), cfg.pass_gap_s)
    meteo = load_meteo(cfg, start, start + DAY_S)
    env = {st: (temperature_at(meteo, st, start + DAY_S // 2, cfg), delta[st]) for st in stations}
    return tracks, env


def _label_day(
    cfg: Config,
    day: date,
    stations: Iterable[str],
    passes: pd.DataFrame,
    inaudible: pd.DataFrame | None,
    delta: Mapping[str, float],
    sweep_for: SweepProvider | None = None,
) -> None:
    tracks, env = load_day_inputs(cfg, day, stations, delta)
    for st, (temp_c, delta_s) in env.items():
        trk = classes_from_passes(tracks, passes, st)
        sweep = sweep_for(st, day) if sweep_for else None
        labels = label_station_day(cfg.stations[st], day, trk, temp_c, delta_s, cfg, sweep)
        if inaudible is not None:
            labels = apply_audibility(labels, inaudible, station=st)
        save_labels(cfg, st, day, labels)
        counts = np.bincount(labels["label"].to_numpy(), minlength=len(Label))
        log.info("labels %s %s: %s", st, day, ", ".join(f"{k.name} {counts[k]} s" for k in Label))


def build_labels(
    cfg: Config, days: Mapping[str, Iterable[date]], sweep_for: SweepProvider | None = None
) -> int:
    """Label every (station, day) in `days`; return the number of station-days written.

    Uses passes.parquet for aircraft classes, calibration.json for the delay (else the
    config) and inaudible.parquet for audibility when present. `sweep_for(station, day)` may
    return the day's bool[86400] sweep mask (already dilated), or None.
    """
    passes = pd.read_parquet(passes_path(cfg))
    inaudible = pd.read_parquet(inaudible_path(cfg)) if inaudible_path(cfg).exists() else None
    if inaudible is None:
        log.info("no %s yet: PROP labels are not audibility-checked", inaudible_path(cfg).name)
    delta = load_delta(cfg)
    by_day: dict[date, list[str]] = {}
    for st, ds in days.items():
        for d in ds:
            by_day.setdefault(d, []).append(st)
    for day in sorted(by_day):
        _label_day(cfg, day, by_day[day], passes, inaudible, delta, sweep_for)
    return sum(len(v) for v in by_day.values())
