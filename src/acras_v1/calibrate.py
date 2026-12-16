"""Sound-delay calibration and per-pass audibility from the station's own direction streams."""

import json
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from acras_v1.background import (
    DEG_PER_BIN,
    NoiseMap,
    load_noise_map,
    noise_density,
    noise_map_path,
)
from acras_v1.config import Config, Station, season_of
from acras_v1.download import load_sound
from acras_v1.flights import load_tracks, passes_path
from acras_v1.geometry import apparent_geometry, interpolate_tracks
from acras_v1.labels import calibration_path, inaudible_path, load_delta
from acras_v1.meteo import load_meteo, temperature_at
from acras_v1.quality import select_days
from acras_v1.sound import SoundBlock

log = logging.getLogger(__name__)

LEVEL_BINS = slice(50, 401)  # LF column k is k Hz: 50-400 Hz
LEVEL_WINDOW_S = 120
LEAD_S = 120  # sound loaded before a pass so the trailing level median has history
TAIL_S = 60  # sound delay of a 15 km pass is about 45 s
# Passes.parquet's min_slant_km comes from the raw points; the 1-s track the labels use can come
# closer between two points. Passes this far beyond the PROP core are loaded and kept for the
# audible flag when their 1-s track enters the core. ponytail: a raw gap of ~110 s at closest
# approach could still hide a pass; select on the 1-s minimum in build-passes if that matters.
CORE_SELECT_MARGIN_KM = 1.0
FIT_CLASSES = ("PROP", "JET")
INAUDIBLE_COLS = ["station", "pass_id", "icao24", "start_ts", "end_ts"]
DELTA_GRID = np.arange(-10, 11)


@dataclass(frozen=True)
class PassAgreement:
    n_seconds: int
    n_agree: int
    median_az_err: float
    median_el_err: float


def measured_direction(block: SoundBlock) -> pd.DataFrame:
    """Per second: dominant azimuth and elevation (deg), azimuth peak height and LF level."""
    if len(block.t) == 0:
        return pd.DataFrame(
            {c: pd.Series(dtype=float) for c in ("az_deg", "el_deg", "peak", "level_db")}
        ).assign(ts=pd.Series(dtype="int64"))[["ts", "az_deg", "el_deg", "peak", "level_db"]]
    return pd.DataFrame(
        {
            "ts": block.t.astype(np.int64),
            "az_deg": block.lf_az.argmax(axis=1) * 2.0,
            "el_deg": block.lf_el.argmax(axis=1) * 2.0,
            "peak": block.lf_az.max(axis=1).astype(float),
            "level_db": block.lf[:, LEVEL_BINS].mean(axis=1),
        }
    )


def _circular_err(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.abs(a - b) % 360.0
    return np.minimum(d, 360.0 - d)


def pass_agreement(
    app: pd.DataFrame, meas: pd.DataFrame, cfg: Config, nm: NoiseMap | None = None
) -> PassAgreement:
    """Evidence for the audible flag (R43): agreement over the audible_window_s seconds centred
    on the pass's closest approach.

    The window has the same length at any distance, so the chance that random directions reach
    audible_min_seconds does not grow with distance: 2.5-4 % at 60 m/s and 1-3.5 % at 40 m/s
    from 1 to 4.9 km (synthetic mute passes, 200 seeds, 30° elevation). A fixed background
    bearing near the aircraft's still agrees on many seconds of a distant pass; only `nm`
    removes it: seconds whose measured peak sits in a cell of `nm` at or above
    noise_density_max are left out.
    """
    m = _around_closest_approach(_merged(app, meas), app, cfg)
    if nm is not None:
        m = m[~_on_noise_map(m, nm, cfg)]
    return _evaluate(m, cfg)[0]


def _merged(app: pd.DataFrame, meas: pd.DataFrame) -> pd.DataFrame:
    """Apparent geometry joined, per sound second, with the measured direction and the trailing
    median of its level."""
    meas = meas.sort_values("ts").assign(
        level_med=lambda m: m["level_db"].rolling(LEVEL_WINDOW_S, min_periods=1).median()
    )
    return app.drop_duplicates("ts_sound").merge(meas, left_on="ts_sound", right_on="ts")


def _around_closest_approach(m: pd.DataFrame, app: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Rows of `m` in the audible_window_s sound seconds centred on app's closest approach."""
    slant = app["slant_km"].to_numpy(dtype=float)
    if not np.isfinite(slant).any():
        return m.iloc[0:0]
    lo = int(app["ts_sound"].to_numpy()[np.nanargmin(slant)]) - cfg.audible_window_s // 2
    return m[(m["ts_sound"] >= lo) & (m["ts_sound"] < lo + cfg.audible_window_s)]


def _on_noise_map(m: pd.DataFrame, nm: NoiseMap, cfg: Config) -> np.ndarray:
    """Seconds whose measured peak cell has noise density >= noise_density_max (as sweep_mask)."""
    az_bin = (m["az_deg"].to_numpy() / DEG_PER_BIN).astype(int)
    el_bin = (m["el_deg"].to_numpy() / DEG_PER_BIN).astype(int)
    return noise_density(nm, az_bin, el_bin) >= cfg.noise_density_max


def _errors(m: pd.DataFrame, cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per `_merged` row: azimuth error, elevation error (NaN without altitude), overhead flag."""
    az_err = _circular_err(m["az_deg"].to_numpy(), m["azimuth_deg"].to_numpy())
    el_err = np.abs(m["el_deg"].to_numpy() - m["elevation_deg"].to_numpy())
    return az_err, el_err, m["elevation_deg"].to_numpy() >= cfg.overhead_elev_deg


def agreement_mask(m: pd.DataFrame, cfg: Config) -> np.ndarray:
    """Per `_merged` row: the measured direction agrees with the aircraft's. Below
    overhead_elev_deg the azimuth must be within audible_az_tol_deg; overhead, the elevation
    within audible_el_tol_deg and the level audible_level_db above its trailing median."""
    az_err, el_err, overhead = _errors(m, cfg)
    loud = m["level_db"].to_numpy() >= m["level_med"].to_numpy() + cfg.audible_level_db
    with np.errstate(invalid="ignore"):
        return np.where(overhead, (el_err <= cfg.audible_el_tol_deg) & loud,
                        az_err <= cfg.audible_az_tol_deg).astype(bool)


def _evaluate(m: pd.DataFrame, cfg: Config) -> tuple[PassAgreement, float]:
    """Agreement over the `_merged` rows `m`, plus a soft score: each agreeing second counts
    1 - error / tolerance."""
    if m.empty:
        return PassAgreement(0, 0, float("nan"), float("nan")), 0.0
    az_err, el_err, overhead = _errors(m, cfg)
    agree = agreement_mask(m, cfg)
    with np.errstate(invalid="ignore"):
        soft = np.where(
            agree & ~overhead, 1.0 - az_err / cfg.audible_az_tol_deg,
            np.where(agree, 1.0 - el_err / cfg.audible_el_tol_deg, 0.0),
        )
    agr = PassAgreement(
        n_seconds=len(m),
        n_agree=int(agree.sum()),
        median_az_err=float(np.median(az_err[~overhead])) if (~overhead).any() else float("nan"),
        median_el_err=_nan_median(el_err),
    )
    return agr, float(soft.sum())


def _nan_median(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else float("nan")


def is_audible(a: PassAgreement, cfg: Config) -> bool:
    return a.n_agree >= cfg.audible_min_seconds


def _grid_score(
    pairs: list[tuple[pd.DataFrame, pd.DataFrame]],
    station: Station,
    temps: list[float],
    delta: float,
    cfg: Config,
) -> float:
    """Soft agreement over all passes' seconds within calib_km at one delta: larger is better."""
    return sum(
        _fit_score(apparent_geometry(trk, station, t, delta), meas, cfg)
        for (trk, meas), t in zip(pairs, temps, strict=True)
    )


def _fit_score(app: pd.DataFrame, meas: pd.DataFrame, cfg: Config) -> float:
    """Soft agreement of one pass over its seconds within calib_km (the delay fit)."""
    m = _merged(app, meas)
    return _evaluate(m[m["slant_km"] <= cfg.calib_km], cfg)[1]


def _fit_delta_meas(
    pairs: list[tuple[pd.DataFrame, pd.DataFrame]],
    station: Station,
    temp_c: float | list[float],
    cfg: Config,
    grid: np.ndarray,
) -> tuple[float, bool]:
    """(delta, fell_back). Without evidence the configured offset is kept.

    Ties go to the candidate closest to the configured offset.
    """
    configured = float(cfg.delay_offset_s.get(station.name, 0.0))
    temps = temp_c if isinstance(temp_c, list) else [temp_c] * len(pairs)
    scores = [_grid_score(pairs, station, temps, float(d), cfg) for d in grid]
    best = max(scores, default=0.0)
    if best < cfg.audible_min_seconds:
        log.warning(
            "%s: best delay score %.1f < %d: no evidence, keeping configured %.1f s",
            station.name, best, cfg.audible_min_seconds, configured,
        )
        return configured, True
    tied = [float(d) for d, sc in zip(grid, scores, strict=True) if np.isclose(sc, best)]
    return min(tied, key=lambda d: abs(d - configured)), False


def fit_delta(
    pairs: list[tuple[pd.DataFrame, SoundBlock]],
    station: Station,
    temp_c: float,
    cfg: Config,
    grid: np.ndarray = DELTA_GRID,
) -> float:
    """Delay offset on `grid` (s) maximising the soft agreement (closer alignment scores higher)."""
    meas_pairs = [(trk, measured_direction(blk)) for trk, blk in pairs]
    return _fit_delta_meas(meas_pairs, station, temp_c, cfg, grid)[0]


@dataclass(frozen=True)
class _PassData:
    row: pd.Series
    track: pd.DataFrame
    meas: pd.DataFrame
    temp_c: float


PROGRESS_EVERY = 25  # passes between progress log lines


def _fits_delay(passes: pd.DataFrame, cfg: Config) -> pd.Series:
    """PROP and JET passes within calib_km: they fit the sound delay."""
    return passes["cls"].isin(FIT_CLASSES) & (passes["min_slant_km"] <= cfg.calib_km)


def _near_prop_core(passes: pd.DataFrame, cfg: Config) -> pd.Series:
    """PROP passes whose raw minimum is within the PROP core plus CORE_SELECT_MARGIN_KM: the
    candidates for the audible flag (R43)."""
    reach = cfg.core_km["PROP"] + CORE_SELECT_MARGIN_KM
    return (passes["cls"] == "PROP") & (passes["min_slant_km"] <= reach)


def _collect(cfg: Config, station: str, sel: pd.DataFrame, days: set[str]) -> list[_PassData]:
    """Track, measured direction and temperature of the passes in `sel` on `days` with sound."""
    sel = sel[pd.to_datetime(sel["tmin_ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d").isin(days)]
    if sel.empty:
        return []
    meteo = load_meteo(cfg, int(sel["start_ts"].min()), int(sel["end_ts"].max()) + 1)
    out: list[_PassData] = []
    for n_done, row in enumerate(sel.itertuples(index=False), 1):
        if n_done % PROGRESS_EVERY == 0:
            log.info("calibrate %s: %d/%d passes", station, n_done, len(sel))
        start, end = int(row.start_ts), int(row.end_ts)
        blk = load_sound(cfg, station, start - LEAD_S, end + TAIL_S + 1)
        if len(blk.t) == 0:
            continue
        pts = load_tracks(cfg, start, end + 1)
        pts = pts[pts["icao24"] == row.icao24]
        if pts.empty:
            continue
        trk = interpolate_tracks(pts, cfg.pass_gap_s)
        out.append(
            _PassData(
                pd.Series(row._asdict()), trk, measured_direction(blk),
                temperature_at(meteo, station, int(row.tmin_ts), cfg),
            )
        )
    return out


def _station_passes(
    cfg: Config, station: str, passes: pd.DataFrame, days: set[str]
) -> tuple[list[_PassData], list[_PassData]]:
    """(delay-fit passes, audible-flag candidates) of one station.

    Fit passes are collected on their own, exactly as before R43, so the delay reproduces;
    the other candidates near the PROP core are collected apart and only checked for audibility.
    """
    mine = passes[passes["station"] == station]
    fits, near = _fits_delay(mine, cfg), _near_prop_core(mine, cfg)
    fit = _collect(cfg, station, mine[fits], days)
    extra = _collect(cfg, station, mine[near & ~fits], days)
    near_ids = set(mine.loc[near, "pass_id"])
    return fit, [d for d in fit + extra if d.row["pass_id"] in near_ids]


def _noise_map(
    cfg: Config, station: str, ts: int, maps: dict[tuple[str, str], NoiseMap | None]
) -> NoiseMap | None:
    """The station-season noise map, read from disk once; None (logged once) when absent."""
    key = (station, season_of(ts))
    if key not in maps:
        path = noise_map_path(cfg, *key)
        maps[key] = load_noise_map(path) if path.exists() else None
        if maps[key] is None:
            log.warning("no noise map for %s %s: the audible flag keeps every bearing", *key)
    return maps[key]


def _inaudible_rows(
    cfg: Config,
    station: str,
    data: list[_PassData],
    delta: float,
    maps: dict[tuple[str, str], NoiseMap | None],
) -> list[tuple[str, str, str, int, int]]:
    """Candidates whose 1-s track enters the PROP core (as the labels see it) and whose sound
    never follows them, off the station-season noise map."""
    rows = []
    for d in data:
        trk = apparent_geometry(d.track, cfg.stations[station], d.temp_c, delta)
        if not (trk["slant_km"] <= cfg.core_km["PROP"]).any():
            continue
        nm = _noise_map(cfg, station, int(d.row["tmin_ts"]), maps)
        if is_audible(pass_agreement(trk, d.meas, cfg, nm), cfg):
            continue
        rows.append(
            (station, d.row["pass_id"], d.row["icao24"],
             int(trk["ts_sound"].min()), int(trk["ts_sound"].max()))
        )
    return rows


def calibrate(cfg: Config) -> dict:
    """Fit the sound delay per station, flag inaudible PROP passes, write both results.

    The delay fits PROP/JET passes and seconds within calib_km; the audible flag covers every
    PROP pass whose 1-s track enters the PROP label core, judged by pass_agreement (R43).
    """
    passes = pd.read_parquet(passes_path(cfg))
    days = select_days(cfg)
    delta_s: dict[str, float] = {}
    n_passes: dict[str, int] = {}
    fallback: dict[str, bool] = {}
    checked: dict[str, list[_PassData]] = {}
    for station, st in cfg.stations.items():
        fit, checked[station] = _station_passes(
            cfg, station, passes, {d.isoformat() for d in days[station]}
        )
        n_passes[station] = len(fit)
        if not fit:
            log.warning("%s: no passes with sound; keeping the configured delay", station)
            fallback[station] = True
            continue
        delta_s[station], fallback[station] = _fit_delta_meas(
            [(d.track, d.meas) for d in fit], st, [d.temp_c for d in fit], cfg, DELTA_GRID
        )
        log.info("%s: delta %.1f s from %d pass(es)", station, delta_s[station], len(fit))
    result = {"delta_s": delta_s, "n_passes": n_passes, "fallback": fallback}
    path = calibration_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    delta = load_delta(cfg)
    maps: dict[tuple[str, str], NoiseMap | None] = {}
    rows = [
        r
        for st, data in checked.items()
        for r in _inaudible_rows(cfg, st, data, delta[st], maps)
    ]
    inaudible = pd.DataFrame(rows, columns=INAUDIBLE_COLS).astype(
        {"start_ts": "int64", "end_ts": "int64"}
    )
    inaudible.to_parquet(inaudible_path(cfg), index=False)
    n_cand = sum(len(data) for data in checked.values())
    log.info("%d inaudible PROP pass(es) of %d candidate(s) with sound", len(inaudible), n_cand)
    return result
