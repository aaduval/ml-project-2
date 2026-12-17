from dataclasses import asdict, replace

import numpy as np
import pytest
from helpers import SYNTH_START, TONE_COLS, random_windows, windows_with_az_ramp
from scipy.special import softmax
from sklearn.metrics import log_loss, roc_auc_score

from acras_v1.config import CFG
from acras_v1.dataset import WindowSet
from acras_v1.labels import Label
from acras_v1.models.baseline import BaselineModel
from acras_v1.models.cnn import CnnModel
from acras_v1.research.models import (
    TypedBaselineModel,
    TypedCnnModel,
    TypedCnnSettings,
    _prop_vs_rest_loss,
)
from acras_v1.research.targets import CLASSES, TYPED

# (columns, dB) per class: PROP the binary tests' LF tone, JET broadband over LF, HELI a VLF
# tone. The CNN pools over frequency, so the classes differ in shape, not only in place.
SOUND = {1: (TONE_COLS, 30), 2: (slice(0, 123), 10), 3: (slice(135, 140), 30)}
_LABEL_OF = np.array([Label.NONE, Label.PROP, Label.OTHER, Label.OTHER], dtype=np.int8)
NO_SAMPLER = TypedCnnSettings(batch_shares=None)


def typed_set(
    n: int, group: int, db: float = 1.0, classes: int = 4
) -> tuple[WindowSet, np.ndarray]:
    """(windows, typed targets): the first `classes` CLASSES in turn, each with its SOUND
    scaled by `db`."""
    t = (np.arange(n) % classes).astype(np.int8)
    x = random_windows(n, seed=group)
    spec = x.spec.copy()
    for code, (cols, level) in SOUND.items():
        spec[t == code, :, cols] += level * db
    ws = WindowSet(
        x=replace(x, spec=spec), y=(t == 1).astype(np.int8), label=_LABEL_OF[t],
        station=np.full(n, "ACRAS1-8"), ts=SYNTH_START + CFG.window_s * np.arange(n),
        week=np.full(n, CFG.study_weeks_summer[0]), group=np.full(n, group, dtype=np.int8),
    )
    return ws, np.stack([t == k for k in (1, 2, 3)], axis=1)


def test_typed_baseline_separates_the_four_classes():
    (tr, p_tr), (va, _), (te, p_te) = typed_set(200, 0), typed_set(200, 1), typed_set(200, 2)
    m = TypedBaselineModel()
    m.fit_targets(tr, p_tr, va)
    p = m.predict_proba_all(te.x)
    assert m.classes == CLASSES and p.shape == (200, 4) and np.allclose(p.sum(axis=1), 1.0)
    t_te = np.where(p_te.any(axis=1), p_te.argmax(axis=1) + 1, 0)
    assert (p.argmax(axis=1) == t_te).mean() > 0.9
    assert np.array_equal(m.predict_proba(te.x), p[:, CLASSES.index("PROP")])
    assert m.n_train_pos == {"PROP": 50, "JET": 50, "HELI": 50}  # every window is kept
    # M1's PROP-vs-rest weights: PROP half the weight, JET and HELI weigh as NONE (M1 negatives)
    prior = softmax(np.ravel(m._clf._baseline_prediction))
    assert np.allclose(prior, [1 / 6, 1 / 2, 1 / 6, 1 / 6])


def test_prop_vs_rest_loss_reads_p_prop_from_multiclass_scores():
    rng = np.random.default_rng(0)
    raw, y, w = rng.normal(size=(50, 4)), rng.integers(0, 2, 50), rng.uniform(0.5, 2, 50)
    want = log_loss(y, softmax(raw, axis=1)[:, 1], sample_weight=w)
    assert _prop_vs_rest_loss(raw, 1, y, w) == pytest.approx(want)
    want = log_loss(y, softmax(np.column_stack([np.zeros(50), raw[:, 0]]), axis=1)[:, 1],
                    sample_weight=w)
    assert _prop_vs_rest_loss(raw[:, 0], 1, y, w) == pytest.approx(want)  # binary: one column


def test_typed_baseline_without_typed_windows_is_m1_exactly():
    # weak tones: the val loss turns early, so the stopping rule is exercised before max_iter
    (tr, p_tr), (va, _), (te, _) = (typed_set(300, g, db=0.02, classes=2) for g in range(3))
    m1, m3 = BaselineModel(), TypedBaselineModel()
    m1.fit(tr, va)
    m3.fit_targets(tr, p_tr, va)
    assert m1._clf.n_iter_ < 300 and m3.n_iter_ == m1._clf.n_iter_
    assert np.array_equal(m3.predict_proba(te.x), m1.predict_proba(te.x))


def test_typed_baseline_gives_zero_to_a_class_training_never_saw():
    (tr, p_tr), (va, _) = typed_set(200, 0), typed_set(200, 1)
    p_tr[:, 2] = False  # no HELI target to learn: the windows stay, as NONE
    m = TypedBaselineModel()
    m.fit_targets(tr, p_tr, va)
    p = m.predict_proba_all(random_windows(40, seed=2))
    heli = CLASSES.index("HELI")
    assert p.shape == (40, 4) and not p[:, heli].any() and np.allclose(p.sum(axis=1), 1.0)
    assert m.n_train_pos["HELI"] == 0 and sum(m.n_train_pos.values()) == 100
    assert m.predict_proba_all(random_windows(0)).shape == (0, 4)
    assert m.predict_proba(random_windows(0)).shape == (0,)


def test_typed_cnn_settings_are_pre_registered():
    s = TypedCnnSettings()
    assert s.head_weights == (1.0, 0.5, 0.5) and s.pos_weight_cap == 20.0
    assert s.batch_shares == (2.0, 1.0, 1.0, 0.5)
    assert TypedCnnModel().settings == asdict(s)


def test_typed_cnn_shapes():
    m = TypedCnnModel()
    p = m.predict_proba_all(random_windows(5))
    assert m.classes == TYPED and p.shape == (5, 3)
    assert np.array_equal(m.predict_proba(random_windows(5)), p[:, 0])
    assert m.predict_proba_all(random_windows(0)).shape == (0, 3)
    assert m.predict_proba(random_windows(0)).shape == (0,)


def test_typed_cnn_sees_no_absolute_bearing():
    x = windows_with_az_ramp(n=4, deg_s=2.0)
    m = TypedCnnModel()
    p = m.predict_proba_all(x)
    for k in (37, 170):
        assert np.allclose(m.predict_proba_all(replace(x, az=np.roll(x.az, k, axis=2))), p,
                           atol=1e-6)


def test_typed_cnn_draws_the_pre_registered_batch_shares():
    # 900 NONE, 60 PROP, 26 JET only, 14 HELI of which 4 also JET (drawn as HELI)
    y = np.zeros((1000, 3), dtype=bool)
    y[900:960, 0], y[960:990, 1], y[990:, 2], y[986:990, 2] = True, True, True, True
    m = TypedCnnModel()
    w = m._draw_weights(y)
    share = [w[sl].sum() / w.sum() for sl in (slice(0, 900), slice(900, 960), slice(960, 986),
                                               slice(986, 1000))]
    assert np.allclose(share, np.array([2.0, 1.0, 1.0, 0.5]) / 4.5)
    # PROP is 1/4.5 of the draw, JET (1 + 4/14 of 0.5)/4.5, HELI 0.5/4.5
    assert np.allclose(m._pos_weight(y, w), [3.5, 4.5 / (1 + 0.5 * 4 / 14) - 1, 8.0])
    assert np.array_equal(TypedCnnModel(settings=NO_SAMPLER)._draw_weights(y), np.ones(1000))


def test_typed_cnn_caps_pos_weight():
    y = np.zeros((1000, 3), dtype=bool)
    y[:100, 0], y[100, 1] = True, True  # one JET window: 899 / 1 without the cap; no HELI
    pw = TypedCnnModel(settings=NO_SAMPLER)._pos_weight(y, np.ones(1000))
    assert pw.tolist() == [9.0, 20.0, 1.0]


def test_typed_cnn_learns_every_head():
    (tr, p_tr), (va, _), (te, p_te) = typed_set(400, 0), typed_set(400, 1), typed_set(400, 2)
    m = TypedCnnModel(replace(CFG, cnn_max_epochs=5))
    m.fit_targets(tr, p_tr, va)
    p = m.predict_proba_all(te.x)
    assert m.n_train_pos == {"PROP": 100, "JET": 100, "HELI": 100}
    for k, name in enumerate(m.classes):
        assert roc_auc_score(p_te[:, k], p[:, k]) > 0.9, name


def test_typed_cnn_prop_head_alone_without_sampler_trains_as_the_binary_cnn():
    (tr, p_tr), (va, _), (te, _) = typed_set(200, 0), typed_set(200, 1), typed_set(100, 2)
    cfg = replace(CFG, cnn_max_epochs=2)
    binary = CnnModel(cfg)
    typed = TypedCnnModel(cfg, replace(NO_SAMPLER, head_weights=(1.0, 0.0, 0.0)))
    binary.fit(tr, va)
    typed.fit_targets(tr, p_tr, va)
    assert np.allclose(typed.predict_proba(te.x), binary.predict_proba(te.x), atol=1e-4)


def test_x9c_control_trains_the_prop_head_alone_with_the_same_sampler():
    from acras_v1.research.run import EXPERIMENTS

    control = EXPERIMENTS["x9c_cnn3_prop_only"](replace(CFG, cnn_max_epochs=2))
    main = TypedCnnModel(CFG)
    assert control.settings == {**main.settings, "head_weights": (1.0, 0.0, 0.0)}
    y = np.zeros((100, 3), dtype=bool)
    y[:10, 0], y[10:20, 1], y[20:25, 2] = True, True, True
    assert np.array_equal(control._draw_weights(y), main._draw_weights(y))
    (tr, p_tr), (va, _) = typed_set(200, 0), typed_set(200, 1)
    before = control._net.head[-1].weight.detach().cpu().clone()
    control.fit_targets(tr, p_tr, va)
    after = control._net.head[-1].weight.detach().cpu()
    assert not np.array_equal(before[0].numpy(), after[0].numpy())  # the PROP row learns
    assert np.array_equal(before[1:].numpy(), after[1:].numpy())  # JET/HELI: zero loss weight


def test_typed_cnn_needs_both_prop_classes():
    tr, p = typed_set(20, 0)
    no_prop = replace(tr, y=np.zeros_like(tr.y))
    with pytest.raises(ValueError, match="PROP"):
        TypedCnnModel(replace(CFG, cnn_max_epochs=1)).fit_targets(no_prop, p, tr)
    with pytest.raises(ValueError, match="PROP"):
        TypedBaselineModel().fit_targets(no_prop, p, tr)


def test_typed_cnn_reads_noise_density_under_the_flag():
    """The typed CNN shares CnnModel's inputs and network: one more direction channel."""
    m = TypedCnnModel(replace(CFG, use_noise_density=True))
    assert m._net.direction[0].in_channels == 226
    x = random_windows(n=4)
    a, b = (replace(x, nd=np.random.default_rng(s).uniform(1 / 8100, 2e-3, x.nd.shape)
                    .astype(np.float32)) for s in (1, 2))  # a real noise map's order
    assert not np.allclose(m.predict_proba_all(a), m.predict_proba_all(b))
