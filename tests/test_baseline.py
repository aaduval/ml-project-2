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

from acras.models.baseline import BaselineModel, EnergyModel
from acras.models.features import FEATURE_NAMES, window_features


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
    assert kw["y_val"] is va.y and np.array_equal(kw["X_val"], window_features(va.x))
    # the val loss is class-balanced like the training loss
    assert np.array_equal(kw["sample_weight_val"], compute_sample_weight("balanced", va.y))


def test_energy_model_ranks_loud_windows_higher():
    m = EnergyModel()
    m.fit(*separable_window_sets()[:2])
    p = m.predict_proba(loud_and_quiet_windows())  # window 0 is 20 dB louder over the last 10 s
    assert p.shape == (2,) and p[0] > p[1]
