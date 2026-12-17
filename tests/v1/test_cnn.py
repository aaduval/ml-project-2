import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from helpers import random_windows, separable_window_sets, spy, windows_with_az_ramp
from sklearn.metrics import roc_auc_score

from acras_v1.background import DEG_PER_BIN, N_AZ, N_EL
from acras_v1.config import CFG
from acras_v1.detector import MODEL_TYPES
from acras_v1.models.baseline import BaselineModel
from acras_v1.models.cnn import CnnModel, device, rotate_azimuth
from acras_v1.models.features import motion_channels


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

    monkeypatch.setattr("acras_v1.models.cnn.average_precision_score", scripted)
    m.fit(tr, va)
    assert len(seen) == 5  # epoch 2 was best; three stale epochs stop it
    assert all((v == m._net.state_dict()[k]).all() for k, v in best.items())


def _moving(n_s=20, step_bins=2, start=0):
    az = np.zeros((1, n_s, N_AZ), np.float32)
    el = np.zeros((1, n_s, N_EL), np.float32)
    for t in range(n_s):
        az[0, t, (start + step_bins * t) % N_AZ] = 12
        el[0, t, 10] = 12
    return az, el


def test_motion_fixed_source_is_still():
    m = motion_channels(*_moving(step_bins=0))
    assert np.all(m[..., :2] == 0) and np.all(m[..., 2] == 1)


def test_motion_velocity_in_deg_per_s_and_wraps_north():
    m = motion_channels(*_moving(step_bins=2, start=170))  # crosses bin 179 -> 1
    assert np.allclose(m[0, 1:, 0], 2 * DEG_PER_BIN) and m[0, 0, 0] == 0


def test_motion_is_rotation_invariant_and_flips_with_time():
    az, el = _moving(step_bins=3)
    assert np.array_equal(motion_channels(np.roll(az, 37, axis=2), el), motion_channels(az, el))
    assert np.allclose(motion_channels(az[:, ::-1], el[:, ::-1])[0, 1:, 0], -3 * DEG_PER_BIN)


def test_motion_zero_where_a_second_has_no_peak():
    az, el = _moving(step_bins=2)
    az[0, 5] = 0
    m = motion_channels(az, el)
    assert m[0, 5, 2] == 0 and m[0, 5, 0] == 0 and m[0, 6, 0] == 0


def test_elevation_velocity_zero_where_a_second_has_no_elevation_mass():
    az, el = _moving(step_bins=0)  # elevation peak at bin 10 every second
    el[0, 5] = 0  # a quiet second, then the peak at bin 14 for one second
    el[0, 6] = 0
    el[0, 6, 14] = 12
    m = motion_channels(az, el)
    assert m[0, 5, 1] == 0 and m[0, 6, 1] == 0  # both steps touch the quiet second
    assert m[0, 7, 1] == -4 * DEG_PER_BIN and m[0, 0, 1] == 0


def _first_dir_conv(model):
    return next(m for m in model._net.direction.modules() if isinstance(m, torch.nn.Conv1d))


def test_cnn_direction_channels_follow_the_flag():
    assert _first_dir_conv(CnnModel(CFG)).in_channels == 225
    assert _first_dir_conv(CnnModel(replace(CFG, cnn_motion=True))).in_channels == 228


@pytest.fixture
def tiny_windows():
    return separable_window_sets(n=200)[0]


def test_cnn_motion_saves_loads_and_scores_identically(tmp_path, tiny_windows):
    m = CnnModel(replace(CFG, cnn_motion=True, cnn_max_epochs=1))
    m.fit(tiny_windows, tiny_windows)
    m.save(tmp_path)
    back = CnnModel.load(tmp_path)
    assert json.loads((tmp_path / "meta.json").read_text())["cnn_motion"] is True
    assert np.array_equal(back.predict_proba(tiny_windows.x), m.predict_proba(tiny_windows.x))


def test_cnn_meta_without_motion_key_loads_as_off(tmp_path):
    CnnModel(CFG).save(tmp_path)
    meta = json.loads((tmp_path / "meta.json").read_text())
    del meta["cnn_motion"]
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    assert _first_dir_conv(CnnModel.load(tmp_path)).in_channels == 225


ND = replace(CFG, use_noise_density=True)
N_CELLS = N_AZ * N_EL  # a noise map's density sums to 1 over its cells: 1 / N_CELLS if uniform


def with_nd(x, seed: int = 1):
    """x with a noise density per second of a real map's order, 1 / N_CELLS (uniform) to 2e-3."""
    rng = np.random.default_rng(seed)
    return replace(x, nd=rng.uniform(1 / N_CELLS, 2e-3, x.nd.shape).astype(np.float32))


def test_cnn_reads_noise_density_only_under_the_flag():
    x = random_windows(n=6)
    a, b = with_nd(x, seed=1), with_nd(x, seed=2)
    on = CnnModel(ND)
    assert not np.allclose(on.predict_proba(a), on.predict_proba(b))
    off = CnnModel(CFG)
    assert np.array_equal(off.predict_proba(a), off.predict_proba(b))
    _, direction = off._inputs(a, slice(None))  # flag off: the inputs of before, az | el
    want = np.concatenate([rotate_azimuth(a.az), a.el], axis=2).astype(np.float32)
    assert np.array_equal(direction.cpu().numpy(), want.transpose(0, 2, 1))


def test_noise_density_is_the_last_direction_channel_scaled_to_order_one():
    x = with_nd(random_windows(n=3))
    uniform = replace(x, nd=np.full_like(x.nd, 1 / N_CELLS))
    for cfg in (ND, replace(ND, cnn_motion=True)):
        m = CnnModel(cfg)
        nd = m._inputs(x, slice(None))[1][:, -1].cpu().numpy()
        assert np.array_equal(nd, x.nd * float(N_CELLS)) and 0.5 <= nd.max() <= 20
        assert np.allclose(m._inputs(uniform, slice(None))[1][:, -1].cpu().numpy(), 1.0)


def test_cnn_direction_width_with_noise_density():
    assert _first_dir_conv(CnnModel(ND)).in_channels == 226
    assert _first_dir_conv(CnnModel(replace(ND, cnn_motion=True))).in_channels == 229


def test_cnn_noise_density_saves_loads_and_scores_identically(tmp_path, tiny_windows):
    m = CnnModel(replace(ND, cnn_max_epochs=1))
    m.fit(tiny_windows, tiny_windows)
    m.save(tmp_path)
    assert json.loads((tmp_path / "meta.json").read_text())["use_noise_density"] is True
    back = CnnModel.load(tmp_path)
    x = with_nd(tiny_windows.x)
    assert _first_dir_conv(back).in_channels == 226
    assert np.array_equal(back.predict_proba(x), m.predict_proba(x))


def test_cnn_meta_without_noise_density_key_loads_as_off(tmp_path):
    CnnModel(CFG).save(tmp_path)
    meta = json.loads((tmp_path / "meta.json").read_text())
    del meta["use_noise_density"]
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    assert _first_dir_conv(CnnModel.load(tmp_path)).in_channels == 225
