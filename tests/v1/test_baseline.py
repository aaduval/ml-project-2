from dataclasses import replace

import numpy as np
import pytest
from helpers import (
    loud_and_quiet_windows,
    random_windows,
    separable_window_sets,
    spy,
    windows_with_az_ramp,
    windows_with_tone,
)
from sklearn.metrics import roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

from acras_v1.background import DEG_PER_BIN, N_AZ
from acras_v1.config import CFG
from acras_v1.models.baseline import BaselineModel, EnergyModel
from acras_v1.models.features import FEATURE_NAMES, azimuth_peak, window_features


def test_feature_shape():
    assert window_features(random_windows(n=7)).shape == (7, len(FEATURE_NAMES))


def test_tonality_feature_rises_with_tone():
    i = FEATURE_NAMES.index("tonality")
    assert (
        window_features(windows_with_tone(n=1))[0, i]
        > window_features(random_windows(n=1))[0, i] + 10
    )


def test_azimuth_slope_feature():
    i = FEATURE_NAMES.index("az_slope_deg_s")
    assert window_features(windows_with_az_ramp(n=1, deg_s=2.0))[0, i] == pytest.approx(
        2.0, abs=0.3
    )


AZ_FEATURES = ("az_circ_std_deg", "az_slope_deg_s")


def _ramp_with_quiet_start(quiet_s: int, start_bin: int = 40):
    """One 2 deg/s azimuth ramp from start_bin whose first quiet_s seconds carry no peak."""
    x = windows_with_az_ramp(n=1, deg_s=2.0)
    az = np.roll(x.az, start_bin, axis=2)
    az[:, :quiet_s, :] = 0
    return replace(x, az=az)


@pytest.mark.parametrize("quiet_s", [0, 3])
def test_azimuth_features_ignore_absolute_bearing(quiet_s):
    # spec 6.7: no absolute bearing in the model; a quiet second must not read as north
    cols = [FEATURE_NAMES.index(f) for f in AZ_FEATURES]
    x = _ramp_with_quiet_start(quiet_s)
    base = window_features(x)[0, cols]
    for k in (37, 90, 170):
        rolled = window_features(replace(x, az=np.roll(x.az, k, axis=2)))[0, cols]
        assert rolled == pytest.approx(base, abs=1e-3)


def test_azimuth_slope_skips_quiet_seconds():
    i = FEATURE_NAMES.index("az_slope_deg_s")
    assert window_features(_ramp_with_quiet_start(quiet_s=3))[0, i] == pytest.approx(2.0, abs=0.3)


def test_azimuth_features_are_nan_without_any_peak():
    x = random_windows(n=1)
    cols = [FEATURE_NAMES.index(f) for f in AZ_FEATURES]
    assert np.isnan(window_features(replace(x, az=np.zeros_like(x.az)))[0, cols]).all()


def test_one_peaked_second_has_std_but_no_slope():
    x = random_windows(n=1)
    az = np.zeros_like(x.az)
    az[0, 5, 30] = 4
    std, slope = window_features(replace(x, az=az))[0, [FEATURE_NAMES.index(f) for f in AZ_FEATURES]]
    assert std == pytest.approx(0.0, abs=1e-3) and np.isnan(slope)


def test_steady_bearing_has_zero_spread_at_any_bearing():
    x = random_windows(n=1)
    az = np.zeros_like(x.az)
    az[0, :, 7] = 5
    i = FEATURE_NAMES.index("az_circ_std_deg")
    assert all(
        window_features(replace(x, az=np.roll(az, k, axis=2)))[0, i] == 0.0 for k in range(N_AZ)
    )


def test_slope_reads_a_single_180_step_the_same_at_any_bearing():
    # np.unwrap keeps the sign of an exact 180 deg step: east/west of north before it
    x = random_windows(n=1)
    az = np.zeros_like(x.az)
    for s in range(CFG.window_s):
        az[0, s, 10 + s if s < 5 else 99 + s] = 5  # bins 10..14, then 104..118
    i = FEATURE_NAMES.index("az_slope_deg_s")
    base = window_features(replace(x, az=az))[0, i]
    assert all(
        window_features(replace(x, az=np.roll(az, k, axis=2)))[0, i] == pytest.approx(base, abs=1e-9)
        for k in range(N_AZ)
    )


def test_cancelling_tied_bins_have_no_peak():
    az = np.zeros((1, 2, N_AZ), np.float16)
    az[0, 0, [10, 100]] = 5  # two antipodal tied bins: no direction
    az[0, 1, 20] = 5
    for k in range(N_AZ):
        assert azimuth_peak(np.roll(az, k, axis=2))[1].tolist() == [[False, True]]


def _tied_counts(n: int = 40, seed: int = 3) -> np.ndarray:
    """az like the real arrays: small integer counts, so most seconds have tied maxima."""
    return np.random.default_rng(seed).integers(0, 4, (n, CFG.window_s, N_AZ)).astype(np.float16)


def test_azimuth_peak_turns_with_the_array():
    # argmax would take the lowest tied bin, i.e. depend on where north is
    az = _tied_counts()
    deg, peaked = azimuth_peak(az)
    for k in range(N_AZ):
        d, p = azimuth_peak(np.roll(az, k, axis=2))
        turn = (d - deg - k * DEG_PER_BIN + 180.0) % 360.0 - 180.0
        assert np.array_equal(p, peaked) and np.abs(turn[peaked]).max() < 1e-6
    north = np.zeros((1, 1, N_AZ), np.float16)
    north[0, 0, [178, 179, 0, 1]] = 5  # 356..2 deg: peaks at its centre, not at bin 0 (argmax)
    d, p = azimuth_peak(north)
    assert p[0, 0] and abs(d[0, 0] - 359.0) < 1e-6


def test_azimuth_features_ignore_absolute_bearing_with_ties_gaps_and_flips():
    az = _tied_counts()
    az[0:10, :4] = 0  # quiet start
    az[10:20, 8:12] = 0  # quiet middle
    az[20:30, -4:] = 0  # quiet end
    az[30] = 0
    az[30, ::2, 10] = 5  # the peak jumps by exactly 180 deg every second
    az[30, 1::2, 100] = 5
    x = replace(random_windows(n=len(az)), az=az)
    cols = [FEATURE_NAMES.index(f) for f in AZ_FEATURES]
    base = window_features(x)[:, cols]
    for k in range(N_AZ):
        rolled = window_features(replace(x, az=np.roll(az, k, axis=2)))[:, cols]
        assert np.allclose(rolled, base, atol=1e-6, equal_nan=True), k


def test_baseline_learns_separable_data():
    tr, va, te = separable_window_sets()  # PROP windows carry a tone, NONE do not
    m = BaselineModel()
    m.fit(tr, va)
    assert roc_auc_score(te.y, m.predict_proba(te.x)) > 0.9


def test_baseline_save_load(tmp_path):
    tr, va, te = separable_window_sets()
    m = BaselineModel()
    m.fit(tr, va)
    m.save(tmp_path / "b")
    assert np.allclose(BaselineModel.load(tmp_path / "b").predict_proba(te.x), m.predict_proba(te.x))


def test_noise_density_feature_reads_nd():
    i = FEATURE_NAMES.index("noise_density")
    x = random_windows(n=2)
    assert (window_features(x)[:, i] == 0).all()
    assert window_features(replace(x, nd=np.full_like(x.nd, 0.5)))[:, i] == pytest.approx(
        [0.5, 0.5]
    )


def test_baseline_early_stops_on_val_group(monkeypatch):
    tr, va, _ = separable_window_sets()
    keep = np.flatnonzero((va.y == 0) | (np.arange(len(va.y)) < 40))  # 1 PROP per 5 NONE
    va = replace(va, x=va.x.take(keep), y=va.y[keep])
    fits = spy(monkeypatch, "sklearn.ensemble.HistGradientBoostingClassifier.fit")
    BaselineModel().fit(tr, va)
    kw = fits[0].kwargs
    assert kw["y_val"] is va.y and np.array_equal(
        kw["X_val"], window_features(va.x), equal_nan=True
    )
    # the val loss is class-balanced like the training loss
    assert np.array_equal(kw["sample_weight_val"], compute_sample_weight("balanced", va.y))


def test_energy_model_ranks_loud_windows_higher():
    m = EnergyModel()
    m.fit(*separable_window_sets()[:2])
    p = m.predict_proba(loud_and_quiet_windows())  # window 0 is 20 dB louder over the last 10 s
    assert p.shape == (2,) and p[0] > p[1]


def test_fit_survives_an_all_nan_feature_column():
    tr, va, te = separable_window_sets()
    tr, va, te = (replace(s, x=replace(s.x, az=np.zeros_like(s.x.az))) for s in (tr, va, te))
    assert np.isnan(window_features(tr.x)[:, [FEATURE_NAMES.index(n) for n in AZ_FEATURES]]).all()
    m = BaselineModel()
    m.fit(tr, va)
    assert np.isfinite(m.predict_proba(te.x)).all()


def test_fit_does_not_write_into_the_feature_matrices(monkeypatch):
    tr, va, _ = separable_window_sets()
    tr, va = (replace(s, x=replace(s.x, az=np.zeros_like(s.x.az))) for s in (tr, va))

    def read_only_features(x):
        out = window_features(x)
        out.setflags(write=False)
        return out

    monkeypatch.setattr("acras_v1.models.baseline.window_features", read_only_features)
    BaselineModel().fit(tr, va)
