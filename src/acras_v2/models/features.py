"""Hand-made features of every second, for the simple models (logistic regression, LightGBM).

Each feature describes the window of the last WINDOW_S seconds, ending at the second itself: nothing after it is read.
Levels are in dB above the background (compact.py). Frequencies use the 1 Hz bins. Groups:

- loudness: level of 7 bands over the last 10 s, and its change since the first 10 s of the window;
- lines: narrow lines standing out of their neighbourhood. A propeller makes lines at its blade passing frequency
  (shaft speed × blades, about 70 to 160 Hz) and at its multiples;
- harmonics: how well lines at f, 2f, 3f, 4f fit together, and the best f;
- movement: how the strongest line moves during the window (the Doppler effect lowers it as the aircraft passes);
- direction: elevation of the loudest direction and its change, speed of its azimuth, strength of the peak. The azimuth
  itself is not a feature: a model would learn the flight paths of the site.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from acras_v2.compact import DB_SCALE, LF_LO_HZ, CompactDay, bands, load_day, usable
from acras_v2.config import COMPACT, FEATURES, SECONDS_PER_DAY

log = logging.getLogger(__name__)

WINDOW_S = 30
BLOCK_S = 5  # lines are read on means of 5 s: a single second is too noisy (about 5.6 dB per bin)
RECENT_S = 10
BANDS_HZ = ((40, 80), (80, 120), (120, 200), (200, 300), (300, 500), (500, 650), (650, 800))
LINE_HZ = (60, 400)  # where the strongest line is searched: blade passing frequency and its first multiples
NEIGHBOURHOOD_HZ = 21  # a line is measured against the median of the bins within ±10 Hz
BLADE_HZ = (60, 160)
N_HARMONICS = 4
LINE_DB = 8.0  # a line this far above its neighbourhood counts as clear

FEATURE_NAMES: tuple[str, ...] = (
    *(f"level_{a}_{b}" for a, b in BANDS_HZ),
    *(f"change_{a}_{b}" for a, b in BANDS_HZ),
    "level_spread",
    "spectrum_centre_hz",
    "line_db",
    "line_hz",
    "line_db_mean",
    "line_db_max",
    "line_2nd_db",
    "line_low_db",
    "line_high_db",
    "n_lines",
    "line_moves_hz",
    "line_slope_hz_s",
    "line_seen_share",
    "harmonic_db",
    "harmonic_hz",
    "harmonic_db_mean",
    "elevation_deg",
    "elevation_spread_deg",
    "elevation_change_deg",
    "azimuth_speed_deg_s",
    "azimuth_jumps_deg",
    "direction_peak",
    "direction_contrast",
)
N_FEATURES = len(FEATURE_NAMES)


def _past_mean(x: np.ndarray, n: int) -> np.ndarray:
    """Mean of the rows t - n + 1 .. t, for every row t (the first n - 1 rows use what exists)."""
    c = np.cumsum(x, axis=0, dtype=np.float64)
    out = c.copy()
    out[n:] -= c[:-n]
    count = np.minimum(np.arange(1, len(x) + 1), n)
    return (out / count.reshape(-1, *[1] * (x.ndim - 1))).astype(np.float32)


def _lag(x: np.ndarray, s: int) -> np.ndarray:
    """Row t holds row t - s of x (the first rows repeat row 0)."""
    return x[np.maximum(np.arange(len(x)) - s, 0)]


def line_excess(mean_spectrum: np.ndarray) -> np.ndarray:
    """How far each 1 Hz bin stands above the median of its neighbourhood (dB)."""
    return mean_spectrum - median_filter(mean_spectrum, size=(1, NEIGHBOURHOOD_HZ), mode="nearest")


def harmonic_score(excess: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(score, frequency) of the best family of lines f, 2f, 3f, 4f with f in BLADE_HZ: the mean excess of the family,
    each line read within ±1 Hz per harmonic number. Lines are capped so that a single strong one cannot win alone."""
    capped = np.clip(excess, 0, 15)
    f0 = np.arange(*BLADE_HZ)
    total = np.zeros((len(excess), len(f0)), dtype=np.float32)
    for k in range(1, N_HARMONICS + 1):
        centre = k * f0 - LF_LO_HZ
        total += np.max([capped[:, centre + d] for d in range(-k, k + 1)], axis=0)
    best = total.argmax(axis=1)
    return total[np.arange(len(total)), best] / N_HARMONICS, f0[best].astype(np.float32)


def peak_azimuth(az: np.ndarray) -> np.ndarray:
    """Azimuth (degrees) of the strongest direction of each row of az (n, 180). Counts are small integers, so several
    bins often tie: their circular mean is taken. Taking the first one would depend on where north is."""
    tied = az >= az.max(axis=1, keepdims=True) - 1e-3
    angle = np.radians(np.arange(az.shape[1]) * 2.0)
    return np.degrees(np.arctan2(tied @ np.sin(angle), tied @ np.cos(angle)))


def _segment(z: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Features of consecutive seconds. z: (n, 760) dB above the background; direction: (n, 225) counts. The first
    WINDOW_S - 1 rows have no full window and are dropped by the caller."""
    n = len(z)
    out = np.empty((n, N_FEATURES), dtype=np.float32)
    col = {name: i for i, name in enumerate(FEATURE_NAMES)}

    def put(name: str, values: np.ndarray) -> None:
        out[:, col[name]] = values

    level = np.stack([z[:, a - LF_LO_HZ : b - LF_LO_HZ].mean(axis=1) for a, b in BANDS_HZ], axis=1)
    recent = _past_mean(level, RECENT_S)
    early = _lag(recent, WINDOW_S - RECENT_S)
    for i, (a, b) in enumerate(BANDS_HZ):
        put(f"level_{a}_{b}", recent[:, i])
        put(f"change_{a}_{b}", recent[:, i] - early[:, i])
    wide = z[:, 40:460].mean(axis=1)
    m = _past_mean(wide, WINDOW_S)
    put("level_spread", np.sqrt(np.maximum(_past_mean(wide**2, WINDOW_S) - m**2, 0)))

    s5 = _past_mean(z, BLOCK_S)
    power = np.maximum(10 ** (np.clip(s5, 0, 60) / 10) - 1, 0)
    hz = np.arange(z.shape[1]) + LF_LO_HZ
    put("spectrum_centre_hz", (power @ hz.astype(np.float32)) / np.maximum(power.sum(axis=1), 1e-3))

    ex = line_excess(s5)
    lo, hi = LINE_HZ[0] - LF_LO_HZ, LINE_HZ[1] - LF_LO_HZ
    part = ex[:, lo:hi]
    rows = np.arange(n)
    pos = part.argmax(axis=1)
    top = part[rows, pos]
    freq = (pos + LINE_HZ[0]).astype(np.float32)
    put("line_db", top)
    put("line_hz", freq)
    far = np.abs(np.arange(hi - lo)[None, :] - pos[:, None]) > 5
    put("line_2nd_db", np.where(far, part, -np.inf).max(axis=1))
    put("line_low_db", ex[:, 60 - LF_LO_HZ : 160 - LF_LO_HZ].max(axis=1))
    put("line_high_db", ex[:, 160 - LF_LO_HZ : 500 - LF_LO_HZ].max(axis=1))
    local_top = (part[:, 1:-1] > LINE_DB) & (part[:, 1:-1] >= part[:, :-2]) & (part[:, 1:-1] > part[:, 2:])
    put("n_lines", local_top.sum(axis=1))

    lags = np.arange(0, WINDOW_S, BLOCK_S)[::-1]  # the 6 blocks of the window, oldest first
    tops = np.stack([_lag(top, int(k)) for k in lags], axis=1)
    freqs = np.stack([_lag(freq, int(k)) for k in lags], axis=1)
    put("line_db_mean", tops.mean(axis=1))
    put("line_db_max", tops.max(axis=1))
    step = np.diff(freqs, axis=1)
    put("line_moves_hz", np.median(np.abs(step), axis=1))
    put("line_slope_hz_s", np.median(step, axis=1) / BLOCK_S)
    put("line_seen_share", (tops > LINE_DB).mean(axis=1))

    score, f0 = harmonic_score(ex)
    put("harmonic_db", score)
    put("harmonic_hz", f0)
    put("harmonic_db_mean", np.stack([_lag(score, int(k)) for k in lags], axis=1).mean(axis=1))

    az = _past_mean(direction[:, :180], 3)
    az = (az + np.roll(az, 1, axis=1) + np.roll(az, -1, axis=1)) / 3
    el = _past_mean(direction[:, 180:], 3)
    az_deg, el_deg = peak_azimuth(az), el.argmax(axis=1) * 2.0
    blocks_el = np.stack([_lag(el_deg, int(k)) for k in lags], axis=1)
    blocks_az = np.stack([_lag(az_deg, int(k)) for k in lags], axis=1)
    turn = (np.diff(blocks_az, axis=1) + 180.0) % 360.0 - 180.0
    middle = np.median(turn, axis=1)
    put("elevation_deg", np.median(blocks_el, axis=1))
    put("elevation_spread_deg", blocks_el.std(axis=1))
    put("elevation_change_deg", blocks_el[:, -2:].mean(axis=1) - blocks_el[:, :2].mean(axis=1))
    put("azimuth_speed_deg_s", np.abs(middle) / BLOCK_S)
    put("azimuth_jumps_deg", np.median(np.abs(turn - middle[:, None]), axis=1))
    peak = az.max(axis=1)
    put("direction_peak", _past_mean(peak, RECENT_S))
    put("direction_contrast", _past_mean(peak - np.median(az, axis=1), RECENT_S))
    return out


def day_features(x: CompactDay, before: CompactDay | None = None) -> np.ndarray:
    """Features of every second of a station-day: (86,400, N_FEATURES), NaN where the window is not complete (a second
    is missing or its background is unknown). `before` is the day before, so that windows can cross midnight."""
    need = WINDOW_S - 1
    z = np.full((SECONDS_PER_DAY + need, x.lf.shape[2]), np.nan, dtype=np.float32)
    direction = np.zeros((SECONDS_PER_DAY + need, x.dir.shape[2]), dtype=np.float32)
    ok = np.zeros(SECONDS_PER_DAY + need, dtype=bool)
    full, good = bands(x, 1), usable(x)
    for i, h in enumerate(x.hours):
        a = need + int(h) * 3600
        z[a : a + 3600], direction[a : a + 3600], ok[a : a + 3600] = full[i] * DB_SCALE, x.dir[i], good[i]
    if before is not None and 23 in before.hours:
        i = int(np.flatnonzero(before.hours == 23)[0])
        z[:need] = bands(before, 1)[i, -need:] * DB_SCALE
        direction[:need], ok[:need] = before.dir[i, -need:], usable(before)[i, -need:]

    out = np.full((SECONDS_PER_DAY, N_FEATURES), np.nan, dtype=np.float32)
    edges = np.flatnonzero(np.diff(np.concatenate([[False], ok, [False]]).astype(np.int8)))
    for a, b in zip(edges[::2], edges[1::2], strict=True):  # stretches without any gap
        for c in range(a, b, 7200):  # two hours at a time, to bound the memory
            s, e = max(a, c - need), min(b, c + 7200)
            f = _segment(z[s:e], direction[s:e])
            first = max(c, a + need)  # first second with a complete window
            if first < e:
                out[first - need : e - need] = f[first - s :]
    return out


def feature_path(station: str, day: date | str, folder: Path = FEATURES) -> Path:
    return folder / station / f"{day}.npy"


def _one(args: tuple[str, date, Path, Path]) -> str:
    station, day, compact, folder = args
    path = feature_path(station, day.isoformat(), folder)
    if path.exists():
        return f"{station} {day} (kept)"
    x = load_day(station, day, compact)
    if x is None:
        return f"{station} {day} (no compact file)"
    f = day_features(x, load_day(station, day - timedelta(days=1), compact))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, f)
    tmp.replace(path)
    return f"{station} {day}: {np.isfinite(f[:, 0]).mean():.1%} of the seconds"


def build_features(
    station_days: list[tuple[str, date]], compact: Path = COMPACT, folder: Path = FEATURES, workers: int = 5
) -> None:
    """Write the missing feature tables."""
    with ProcessPoolExecutor(workers) as pool:
        jobs = [(s, d, compact, folder) for s, d in station_days]
        for i, note in enumerate(pool.map(_one, jobs)):
            log.info("features %d/%d: %s", i + 1, len(jobs), note)
