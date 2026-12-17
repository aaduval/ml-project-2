"""Summary features of a window, for the gradient-boosting baseline."""

from itertools import pairwise

import numpy as np

from acras_v1.background import DEG_PER_BIN
from acras_v1.config import CFG
from acras_v1.dataset import WindowArrays

TAIL_S = 10  # band levels (and the energy reference) look at the last TAIL_S seconds
_LO_HZ, _HI_HZ = CFG.lf_band_hz
N_LF = (_HI_HZ - _LO_HZ) // CFG.lf_bin_hz  # spec holds the LF columns first, then VLF
_LF_EDGES_HZ = (_LO_HZ, 80, 150, 250, 400, _HI_HZ)
# (name, first column, end column); "vlf" is the whole VLF block (0-40 Hz).
_BANDS: tuple[tuple[str, int, int | None], ...] = (
    *(
        (f"lf_{a}_{b}", (a - _LO_HZ) // CFG.lf_bin_hz, (b - _LO_HZ) // CFG.lf_bin_hz)
        for a, b in pairwise(_LF_EDGES_HZ)
    ),
    ("vlf", N_LF, None),
)
_PEAK_CHUNK = 4096  # windows per float64 pass in azimuth_peak (~120 MB), bounds memory
_DEG_DECIMALS = 6  # bearings and steps are rounded so float noise never flips a +-180 step
_MIN_R = 1e-6  # resultant length below which tied bins cancel (no peak) / std is capped
_R_ONE_TOL = 1e-12  # resultant length this close to 1 is a steady bearing (float rounding)

FEATURE_NAMES: tuple[str, ...] = (
    *(f"{name}_{stat}" for name, _, _ in _BANDS for stat in ("mean", "max")),
    "tonality",
    "spectral_flux",
    "el_mean_deg",
    "el_std_deg",
    "az_circ_std_deg",
    "az_slope_deg_s",
    "dir_peak_mean",
    "noise_density",
)


def window_features(x: WindowArrays) -> np.ndarray:
    """float32 [n, len(FEATURE_NAMES)], columns in FEATURE_NAMES order.

    Band `_mean`/`_max`: band level per second (mean over the band's columns), then mean and
    max over the last TAIL_S seconds. The rest is over the whole window: tonality (per second
    LF max minus LF median), spectral flux (mean |second-to-second change| over all columns),
    elevation of the direction peak (argmax bin in degrees), azimuth circular std and slope
    of the azimuth peak (`azimuth_peak`, linear fit to the unwrapped bearing), mean azimuth
    peak strength, mean noise density `x.nd`.

    Spec 6.7: no absolute bearing reaches the model. The azimuth statistics use only seconds
    that have a peak and are unchanged when every bearing is rotated. A window with no such
    second gives NaN circular std, fewer than two give NaN slope (the gradient-boosting
    baseline handles NaN natively).
    """
    # ponytail: whole-set float32 copy of spec (2x the float16 input); chunk over windows if
    # memory bites.
    spec = x.spec.astype(np.float32)
    lf = spec[:, :, :N_LF]
    cols = []
    for _, lo, hi in _BANDS:
        level = spec[:, -TAIL_S:, lo:hi].mean(axis=2)
        cols += [level.mean(axis=1), level.max(axis=1)]
    el_deg = x.el.argmax(axis=2) * DEG_PER_BIN
    az_deg, peaked = azimuth_peak(x.az)
    cols += [
        (lf.max(axis=2) - np.median(lf, axis=2)).mean(axis=1),
        np.abs(np.diff(spec, axis=1)).mean(axis=(1, 2)),
        el_deg.mean(axis=1),
        el_deg.std(axis=1),
        _circular_std_deg(az_deg, peaked),
        np.abs(_slope(_unwrap_deg(_hold_last_peak(az_deg, peaked)), peaked)),
        x.az.max(axis=2).astype(np.float32).mean(axis=1),
        x.nd.mean(axis=1),
    ]
    return np.column_stack(cols).astype(np.float32)


def azimuth_peak(az: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-second azimuth peak of az [n, W, bins]: (bearing in degrees [n, W], has_peak [n, W]).

    The peak is the circular mean of every bin tied for the second's maximum count, so it turns
    with the array; argmax would take the lowest tied bin and so depend on where north is (the
    arrays are small integer counts: most seconds have ties). A second with no positive count,
    or whose tied bins cancel out, has no peak. Bearings are rounded to _DEG_DECIMALS so float
    noise cannot move a difference across +-180 deg. Shared by the baseline and the CNN.
    """
    ang = np.radians(np.arange(az.shape[2]) * DEG_PER_BIN)
    unit = np.stack([np.cos(ang), np.sin(ang)], axis=1)  # [bins, 2]
    deg = np.zeros(az.shape[:2])
    has = np.zeros(az.shape[:2], dtype=bool)
    for i in range(0, len(az), _PEAK_CHUNK):
        a = az[i : i + _PEAK_CHUNK]
        mx = a.max(axis=2, keepdims=True)
        v = ((a == mx) & (mx > 0)).astype(np.float64) @ unit  # [m, W, 2]
        deg[i : i + _PEAK_CHUNK] = (
            np.round(np.degrees(np.arctan2(v[..., 1], v[..., 0])), _DEG_DECIMALS) % 360.0
        )
        has[i : i + _PEAK_CHUNK] = np.hypot(v[..., 0], v[..., 1]) > _MIN_R
    return deg, has


def motion_channels(az: np.ndarray, el: np.ndarray) -> np.ndarray:
    """float32 [n, W, 3] from az [n, W, bins], el [n, W, bins]: per-second motion of the source.

    Channels: azimuth velocity (deg/s, step of `azimuth_peak` wrapped into [-180, 180), 0 at
    second 0 and wherever either second has no peak), elevation velocity (deg/s, step of the
    argmax elevation, 0 at second 0 and wherever either second has no elevation mass), has-peak
    flag. Differences of bearings, so unchanged when
    every bearing is rotated (spec 6.7: no absolute bearing).
    """
    deg, peaked = azimuth_peak(az)
    step = np.round(np.diff(deg, axis=1, prepend=deg[:, :1]), _DEG_DECIMALS)
    az_vel = np.where(_with_previous(peaked), (step + 180.0) % 360.0 - 180.0, 0.0)
    el_deg = el.argmax(axis=2) * DEG_PER_BIN
    el_vel = np.where(_with_previous(el.max(axis=2) > 0),
                      np.diff(el_deg, axis=1, prepend=el_deg[:, :1]), 0.0)
    return np.stack([az_vel, el_vel, peaked], axis=2).astype(np.float32)


def _with_previous(has: np.ndarray) -> np.ndarray:
    """bool [n, W]: `has` at this second and the one before (False at second 0)."""
    return has & np.concatenate([np.zeros_like(has[:, :1]), has[:, :-1]], axis=1)


def _circular_std_deg(deg: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Circular std per row over the seconds where `use`, sqrt(-2 ln R), in degrees; NaN if none.

    R is floored at _MIN_R so float noise of antipodal seconds cannot drive the log, and snapped
    to 1 within _R_ONE_TOL so a steady bearing reads exactly 0 whatever the bearing."""
    n = use.sum(axis=1)
    r = np.abs((np.exp(1j * np.radians(deg)) * use).sum(axis=1)) / np.maximum(n, 1)
    r = np.where(r > 1.0 - _R_ONE_TOL, 1.0, r)
    std = np.degrees(np.sqrt(-2.0 * np.log(np.clip(r, _MIN_R, 1.0))))
    return np.where(n > 0, std, np.nan)


def _unwrap_deg(deg: np.ndarray) -> np.ndarray:
    """Cumulative bearing per row from second-to-second steps wrapped into [-180, 180).

    An exact 180 deg step always reads -180; np.unwrap keeps its sign, which tells whether the
    bearing lay east or west of north before the step (absolute bearing)."""
    step = np.round(np.diff(deg, axis=1, prepend=deg[:, :1]), _DEG_DECIMALS)
    return np.cumsum((step + 180.0) % 360.0 - 180.0, axis=1)


def _hold_last_peak(deg: np.ndarray, use: np.ndarray) -> np.ndarray:
    """deg with each unused second set to the last used one (the first used one before it), so
    unwrapping sees no jump into or out of a quiet second."""
    idx = np.maximum.accumulate(np.where(use, np.arange(deg.shape[1]), -1), axis=1)
    idx = np.where(idx < 0, use.argmax(axis=1)[:, None], idx)
    return np.take_along_axis(deg, idx, axis=1)


def _slope(y: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Least-squares slope per row of y [n, W] per second over the seconds where `use`; NaN with
    fewer than two."""
    t = np.arange(y.shape[1], dtype=np.float64)
    w = use.astype(np.float64)
    n = w.sum(axis=1)
    dt = (t - (w * t).sum(axis=1)[:, None] / np.maximum(n, 1)[:, None]) * w
    num = (dt * y).sum(axis=1)
    den = (dt * dt).sum(axis=1)
    return np.where(n >= 2, num / np.where(den > 0, den, 1.0), np.nan)
