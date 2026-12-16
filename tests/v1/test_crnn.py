from dataclasses import replace

import numpy as np
import pytest
from helpers import random_windows, separable_window_sets
from sklearn.metrics import roc_auc_score
from test_cnn import quiet_start_ramps

from acras_v1.config import CFG
from acras_v1.detector import BUILTIN_KINDS, MODEL_TYPES
from acras_v1.models.crnn import CrnnModel, CrnnSettings


def test_forward_shape_and_range():
    p = CrnnModel().predict_proba(random_windows(n=5))
    assert p.shape == (5,) and np.all((p >= 0) & (p <= 1))


def test_quiet_window_scores_finite():
    x = random_windows(n=2)
    x = replace(x, az=np.zeros_like(x.az))  # no azimuth peak anywhere
    assert np.isfinite(CrnnModel().predict_proba(x)).all()


@pytest.mark.parametrize("bi", [False, True])
def test_crnn_sees_no_absolute_bearing(bi):
    x = quiet_start_ramps()  # one azimuth peak per second after a quiet start
    m = CrnnModel(settings=CrnnSettings(bidirectional=bi))
    p = m.predict_proba(x)
    for k in (37, 170):
        assert np.allclose(m.predict_proba(replace(x, az=np.roll(x.az, k, axis=2))), p, atol=1e-6)


def test_crnn_learns_separable_data():
    tr, va, te = separable_window_sets(n=400)
    m = CrnnModel(replace(CFG, cnn_max_epochs=5))
    m.fit(tr, va)
    assert roc_auc_score(te.y, m.predict_proba(te.x)) > 0.9


def test_crnn_save_load_keeps_settings(tmp_path):
    tr, va, te = separable_window_sets(n=200)
    m = CrnnModel(replace(CFG, cnn_max_epochs=1), CrnnSettings(hidden=32, bidirectional=True))
    m.fit(tr, va)
    m.save(tmp_path / "c")
    back = CrnnModel.load(tmp_path / "c")
    assert back.settings == m.settings == {
        "hidden": 32, "bidirectional": True, "enc_channels": 32, "dropout": 0.1,
    }
    assert np.allclose(back.predict_proba(te.x), m.predict_proba(te.x), atol=1e-5)


def test_same_seed_same_scores():
    x = random_windows(n=4)
    assert np.array_equal(CrnnModel().predict_proba(x), CrnnModel().predict_proba(x))


def test_detector_resolves_crnn_kind():
    assert MODEL_TYPES["crnn"] is CrnnModel and "crnn" in BUILTIN_KINDS


def test_crnn_refuses_motion_inputs():
    with pytest.raises(ValueError, match="cnn_motion"):
        CrnnModel(replace(CFG, cnn_motion=True))


def test_crnn_refuses_noise_density_inputs():
    with pytest.raises(ValueError, match="use_noise_density"):
        CrnnModel(replace(CFG, use_noise_density=True))
