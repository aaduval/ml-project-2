"""Sound preprocessing: hum removal, noise maps and the sweeping-source mask."""

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from acras.config import Config, season_of
from acras.sound import SoundBlock, slice_time

log = logging.getLogger(__name__)

DAY_S = 86_400
N_AZ, N_EL = 180, 45
DEG_PER_BIN = 2.0
_VLF_STEP_HZ = 0.2  # VLF columns are 0.2 Hz wide


@dataclass(frozen=True)
class Features1s:
    """Hum-removed 1-s features of one station."""

    station: str
    t: np.ndarray  # int64 [n]
    spec: np.ndarray  # float32 [n, 163]: 123 LF groups then 40 VLF groups
    az: np.ndarray  # float32 [n, 180]
    el: np.ndarray  # float32 [n, 45]
    hum_ok: np.ndarray  # bool [n]


@dataclass(frozen=True)
class NoiseMap:
    """Share of background seconds whose bearing/elevation peak falls in each cell."""

    station: str
    season: str
    density: np.ndarray  # float32 [180, 45]; sums to 1 (or 0 when empty)


def _grouped_spectrum(block: SoundBlock, cfg: Config) -> np.ndarray:
    lo, hi = cfg.lf_band_hz
    width = cfg.lf_bin_hz
    n_lf = (hi - lo) // width
    lf = block.lf[:, lo : lo + n_lf * width].astype(np.float32)
    lf = lf.reshape(len(block.t), n_lf, width).mean(axis=2)
    per_group = round(cfg.vlf_bin_hz / _VLF_STEP_HZ)
    n_vlf = block.vlf.shape[1] // per_group
    vlf = block.vlf[:, : n_vlf * per_group].astype(np.float32)
    vlf = vlf.reshape(len(block.t), n_vlf, per_group).mean(axis=2)
    return np.concatenate([lf, vlf], axis=1)


def _hum_floor(t: np.ndarray, raw: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Per-second hum estimate (median of the preceding present seconds) and hum_ok.

    The estimate is recomputed at the first present second of each absolute `hum_step_s` bin.
    """
    step, window = cfg.hum_step_s, cfg.hum_window_s
    bins = t // step
    _, first, bin_of = np.unique(bins, return_index=True, return_inverse=True)
    floors = np.zeros((len(first), raw.shape[1]), dtype=np.float32)
    for k, a in enumerate(first):
        lo = int(np.searchsorted(t, t[a] - window, side="left"))
        if a > lo:
            floors[k] = np.median(raw[lo:a], axis=0)
    own_lo = np.searchsorted(t, t - window, side="left")
    hum_ok = (np.arange(len(t)) - own_lo) >= cfg.hum_min_history_s
    return floors[bin_of], hum_ok


def preprocess(block: SoundBlock, cfg: Config) -> Features1s:
    """Group the spectrum into bands and subtract the past-only running-median hum."""
    n = len(block.t)
    raw = _grouped_spectrum(block, cfg)
    if n == 0:
        return Features1s(block.station, block.t, raw, block.lf_az.astype(np.float32),
                          block.lf_el.astype(np.float32), np.zeros(0, dtype=bool))
    floor, hum_ok = _hum_floor(block.t, raw, cfg)
    return Features1s(
        block.station,
        block.t,
        raw - floor,
        block.lf_az.astype(np.float32),
        block.lf_el.astype(np.float32),
        hum_ok,
    )


def peak_counts(az: np.ndarray, el: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Histogram of (azimuth peak bin, elevation peak bin) over the masked seconds."""
    counts = np.zeros((N_AZ, N_EL), dtype=np.int64)
    mask = np.asarray(mask, dtype=bool)
    np.add.at(counts, (az[mask].argmax(axis=1), el[mask].argmax(axis=1)), 1)
    return counts


def map_from_counts(counts: np.ndarray, station: str, season: str) -> NoiseMap:
    total = counts.sum()
    density = (counts / total if total else np.zeros_like(counts)).astype(np.float32)
    return NoiseMap(station, season, density)


def build_noise_map(
    feats: list[Features1s], masks: list[np.ndarray], station: str, season: str
) -> NoiseMap:
    """Density of the direction peaks over the seconds selected by `masks` (one per Features1s)."""
    counts = np.zeros((N_AZ, N_EL), dtype=np.int64)
    for f, m in zip(feats, masks, strict=True):
        counts += peak_counts(f.az, f.el, m)
    return map_from_counts(counts, station, season)


def _day_start(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp())


def day_none_counts(cfg: Config, station: str, day: date) -> np.ndarray | None:
    """Direction-peak counts (`peak_counts`) over the NONE seconds of one station-day.

    None when the day has no labels or no stored sound.
    """
    from acras.download import load_sound
    from acras.labels import Label, labels_path, load_labels

    if not labels_path(cfg, station, day).exists():
        return None
    start = _day_start(day)
    block = load_sound(cfg, station, start, start + DAY_S)
    if not len(block.t):
        return None
    lab = load_labels(cfg, station, day).set_index("ts")["label"]
    none = lab.reindex(block.t, fill_value=Label.UNSURE).to_numpy() == Label.NONE
    return peak_counts(block.lf_az, block.lf_el, none)


def none_counts_by_season(
    cfg: Config,
    days: Mapping[str, Iterable[date]],
    cache: dict[tuple[str, date], np.ndarray | None] | None = None,
) -> dict[tuple[str, str], np.ndarray]:
    """NONE-second peak counts of the given station-days, summed per (station, season).

    `cache` keeps each station-day's counts across calls, so cross-validation reads a day's
    sound once however many folds train on it.
    """
    cache = {} if cache is None else cache
    counts: dict[tuple[str, str], np.ndarray] = {}
    for st, ds in sorted(days.items()):
        for day in ds:
            if (st, day) not in cache:
                cache[(st, day)] = day_none_counts(cfg, st, day)
            c = cache[(st, day)]
            if c is not None:
                key = (st, season_of(_day_start(day)))
                counts[key] = counts.get(key, 0) + c
    return counts


def noise_density(nm: NoiseMap, az_bin: np.ndarray, el_bin: np.ndarray) -> np.ndarray:
    return nm.density[np.asarray(az_bin), np.asarray(el_bin)]


def noise_map_path(cfg: Config, station: str, season: str) -> Path:
    return cfg.data_dir() / "interim" / "noise_maps" / f"{station}_{season}.npz"


def save_noise_map(nm: NoiseMap, path: Path) -> None:
    np.savez_compressed(path, density=nm.density, station=np.array(nm.station),
                        season=np.array(nm.season))


def load_noise_map(path: Path) -> NoiseMap:
    with np.load(path) as z:
        return NoiseMap(str(z["station"]), str(z["season"]), z["density"])


def _trailing_line_fit(deg: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Slope (deg/s) and median |residual| of a line fitted to each trailing window of w seconds.

    `deg` is a contiguous 1-s series; entry i of the result describes deg[i-w+1 .. i]
    (NaN for i < w-1). Azimuth is unwrapped inside each window.
    """
    slope = np.full(len(deg), np.nan)
    resid = np.full(len(deg), np.nan)
    if len(deg) < w:
        return slope, resid
    win = np.lib.stride_tricks.sliding_window_view(deg, w)
    win = np.unwrap(win, period=360.0, axis=1)
    x = np.arange(w) - (w - 1) / 2
    centred = win - win.mean(axis=1, keepdims=True)
    k = centred @ x / (x @ x)
    slope[w - 1 :] = k
    resid[w - 1 :] = np.median(np.abs(centred - k[:, None] * x), axis=1)
    return slope, resid


def sweep_mask(feats: Features1s, nm: NoiseMap | None, cfg: Config) -> np.ndarray:
    """Seconds with a high, off-map source whose bearing sweeps steadily over the trailing window.

    Needs a full `sweep_window_s` of consecutive seconds ending at the second.
    """
    n = len(feats.t)
    out = np.zeros(n, dtype=bool)
    if n == 0:
        return out
    az_bin, el_bin = feats.az.argmax(axis=1), feats.el.argmax(axis=1)
    cand = (el_bin * DEG_PER_BIN >= cfg.elev_cutoff_deg) & (
        feats.az.max(axis=1) >= cfg.sweep_min_peak
    )
    if nm is not None:
        cand &= noise_density(nm, az_bin, el_bin) < cfg.noise_density_max
    w = cfg.sweep_window_s
    deg = az_bin * DEG_PER_BIN
    breaks = np.flatnonzero(np.diff(feats.t) != 1) + 1
    for lo, hi in zip(np.r_[0, breaks], np.r_[breaks, n], strict=True):
        slope, resid = _trailing_line_fit(deg[lo:hi].astype(np.float64), w)
        with np.errstate(invalid="ignore"):
            fits = (
                (np.abs(slope) >= cfg.sweep_min_deg_s)
                & (np.abs(slope) <= cfg.sweep_max_deg_s)
                & (resid <= cfg.sweep_resid_deg)
            )
        out[lo:hi] = fits
    return out & cand


def dilate_mask(mask: np.ndarray, m: int) -> np.ndarray:
    """True within m seconds (either side) of a True entry."""
    c = np.concatenate([[0], np.cumsum(mask, dtype=np.int64)])
    idx = np.arange(len(mask))
    hi = np.minimum(idx + m + 1, len(mask))
    lo = np.maximum(idx - m, 0)
    return c[hi] - c[lo] > 0


def day_sweep(cfg: Config, station: str, day: date, nm: NoiseMap) -> np.ndarray:
    """bool[86400] sweep mask of a station-day on the day's second grid, dilated by margin_s."""
    from acras.download import load_sound

    start = _day_start(day)
    block = slice_time(load_sound(cfg, station, start, start + DAY_S), start, start + DAY_S)
    grid = np.zeros(DAY_S, dtype=bool)
    if len(block.t):
        grid[block.t - start] = sweep_mask(preprocess(block, cfg), nm, cfg)
    return dilate_mask(grid, cfg.margin_s)
