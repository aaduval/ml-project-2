"""Summary features of a window, for the gradient-boosting baseline."""

from itertools import pairwise

import numpy as np

from acras.background import DEG_PER_BIN
from acras.config import CFG
from acras.dataset import WindowArrays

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
    elevation and azimuth of the direction peak (argmax bin in degrees), azimuth slope from a
    linear fit to the unwrapped azimuth, mean azimuth peak strength, mean noise density `x.nd`.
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
    az_deg = x.az.argmax(axis=2) * DEG_PER_BIN
    cols += [
        (lf.max(axis=2) - np.median(lf, axis=2)).mean(axis=1),
        np.abs(np.diff(spec, axis=1)).mean(axis=(1, 2)),
        el_deg.mean(axis=1),
        el_deg.std(axis=1),
        _circular_std_deg(az_deg),
        np.abs(_slope(np.unwrap(az_deg, period=360.0, axis=1))),
        x.az.max(axis=2).astype(np.float32).mean(axis=1),
        x.nd.mean(axis=1),
    ]
    return np.column_stack(cols).astype(np.float32)


def _circular_std_deg(deg: np.ndarray) -> np.ndarray:
    """Circular standard deviation per row, sqrt(-2 ln R), in degrees."""
    r = np.abs(np.exp(1j * np.radians(deg)).mean(axis=1))
    return np.degrees(np.sqrt(-2.0 * np.log(np.clip(r, np.finfo(np.float64).tiny, 1.0))))


def _slope(y: np.ndarray) -> np.ndarray:
    """Least-squares slope of each row of y [n, W] per second (t is centred, y need not be)."""
    t = np.arange(y.shape[1]) - (y.shape[1] - 1) / 2
    return y @ t / (t @ t)
