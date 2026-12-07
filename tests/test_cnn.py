from dataclasses import replace

import numpy as np
import pytest
import torch
from helpers import random_windows, separable_window_sets, spy, windows_with_az_ramp
from sklearn.metrics import roc_auc_score

from acras.config import CFG
from acras.detector import MODEL_TYPES
from acras.models.baseline import BaselineModel
from acras.models.cnn import CnnModel, device, rotate_azimuth


def test_forward_shape():
    m = CnnModel()
    assert m.predict_proba(random_windows(n=5)).shape == (5,)


QUIET = (0, 1, 2, CFG.window_s)  # leading seconds without an azimuth peak, per window


def quiet_start_ramps():
    """windows_with_az_ramp (second t peaks at bin t), window i silent for its first QUIET[i] s."""
    x = windows_with_az_ramp(n=len(QUIET), deg_s=2.0)
    az = x.az.copy()
    for i, q in enumerate(QUIET):
        az[i, :q] = 0
    return replace(x, az=az)


def test_rotate_azimuth_puts_first_peak_at_bin_0():
    az = windows_with_az_ramp(n=2, deg_s=2.0).az  # the first second already peaks at bin 0
    assert np.array_equal(rotate_azimuth(np.roll(az, 170, axis=2)), az)  # wraps past bin 179
    quiet = quiet_start_ramps().az
    rot = rotate_azimuth(np.roll(quiet, 170, axis=2))
    assert [rot[i, q].argmax() for i, q in enumerate(QUIET[:-1])] == [0, 0, 0]
    assert np.array_equal(rot, rotate_azimuth(quiet)) and not rot[-1].any()


def test_rotate_azimuth_ignores_absolute_bearing_with_tied_peaks():
    # real azimuth arrays are small integer counts: most seconds have several tied maxima
    az = np.random.default_rng(3).integers(0, 4, (40, CFG.window_s, 180)).astype(np.float16)
    az[:10, :3] = 0  # quiet start: the anchor is a later second
    base = rotate_azimuth(az)
    for k in range(180):
        assert np.array_equal(rotate_azimuth(np.roll(az, k, axis=2)), base), k


def test_rotate_azimuth_turns_a_half_bin_anchor_exactly():
    # two adjacent tied bins centre on half a bin: float noise must not move the rounded anchor
    az = np.zeros((1, CFG.window_s, 180), np.float16)
    az[0, 0, [40, 41]] = 5
    az[0, 1:, 70] = 3
    base = rotate_azimuth(az)
    for k in range(180):
        assert np.array_equal(rotate_azimuth(np.roll(az, k, axis=2)), base), k


def test_cnn_sees_no_absolute_bearing():
    x = quiet_start_ramps()  # one azimuth peak per second after a quiet start
    m = CnnModel()
    p = m.predict_proba(x)
    for k in (37, 170):
        assert np.allclose(m.predict_proba(replace(x, az=np.roll(x.az, k, axis=2))), p, atol=1e-6)


def test_cnn_learns_separable_data():
    tr, va, te = separable_window_sets(n=400)
    m = CnnModel(replace(CFG, cnn_max_epochs=5))
    m.fit(tr, va)
    assert roc_auc_score(te.y, m.predict_proba(te.x)) > 0.9


def test_cnn_save_load(tmp_path):
    tr, va, te = separable_window_sets(n=200)
    m = CnnModel(replace(CFG, cnn_max_epochs=1))
    m.fit(tr, va)
    m.save(tmp_path / "c")
    assert np.allclose(
        CnnModel.load(tmp_path / "c").predict_proba(te.x), m.predict_proba(te.x), atol=1e-5
    )


def test_cnn_load_is_weights_only(tmp_path, monkeypatch):
    tr, va, _ = separable_window_sets(n=200)
    m = CnnModel(replace(CFG, cnn_max_epochs=1))
    m.fit(tr, va)
    m.save(tmp_path / "c")
    loads = spy(monkeypatch, "torch.load")
    CnnModel.load(tmp_path / "c")
    assert loads and all(c.kwargs.get("weights_only") is True for c in loads)


def test_detector_resolves_cnn_kind():
    assert MODEL_TYPES["cnn"] is CnnModel


def test_device_prefers_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert device().type == "cuda"


def test_cnn_fit_without_a_kept_epoch_raises():
    tr, va, _ = separable_window_sets(n=20)
    with pytest.raises(ValueError, match="no epoch"):
        CnnModel(replace(CFG, cnn_max_epochs=0)).fit(tr, va)


def test_zero_windows_score_to_empty():
    tr, va, _ = separable_window_sets()
    baseline = BaselineModel()
    baseline.fit(tr, va)
    for m in (baseline, CnnModel()):
        p = m.predict_proba(random_windows(n=0))
        assert p.shape == (0,) and p.dtype == m.predict_proba(random_windows(n=1)).dtype


def test_fit_restores_the_best_epoch(monkeypatch):
    tr, va, _ = separable_window_sets(n=20)
    m = CnnModel(replace(CFG, cnn_max_epochs=8, cnn_patience=3))
    aps = iter([0.5, 0.9, 0.6, 0.4, 0.3, 0.2, 0.1, 0.1])
    seen: list[float] = []
    best: dict = {}

    def scripted(y, p):
        ap = next(aps)
        seen.append(ap)
        if ap == 0.9:
            best.update({k: v.clone() for k, v in m._net.state_dict().items()})
        return ap

    monkeypatch.setattr("acras.models.cnn.average_precision_score", scripted)
    m.fit(tr, va)
    assert len(seen) == 5  # epoch 2 was best; three stale epochs stop it
    assert all((v == m._net.state_dict()[k]).all() for k, v in best.items())
