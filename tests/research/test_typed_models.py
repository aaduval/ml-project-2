from dataclasses import replace

import numpy as np
import pytest
from helpers import SYNTH_START, TONE_COLS, random_windows, windows_with_az_ramp
from sklearn.metrics import roc_auc_score

from acras.config import CFG
from acras.dataset import WindowSet
from acras.labels import Label
from acras.models.cnn import CnnModel
from acras.research.models import TypedBaselineModel, TypedCnnModel
from acras.research.targets import CLASSES, NO_TARGET

# (columns, dB) per class: PROP the binary tests' LF tone, JET broadband over LF, HELI a VLF
# tone. The CNN pools over frequency, so the classes differ in shape, not only in place.
SOUND = {1: (TONE_COLS, 30), 2: (slice(0, 123), 10), 3: (slice(135, 140), 30)}
_LABEL_OF = np.array([Label.NONE, Label.PROP, Label.OTHER, Label.OTHER], dtype=np.int8)


def typed_set(n: int, group: int) -> tuple[WindowSet, np.ndarray]:
    """(windows, typed targets): classes NONE, PROP, JET, HELI in turn, each with its SOUND."""
    t = (np.arange(n) % len(CLASSES)).astype(np.int8)
    x = random_windows(n, seed=group)
    spec = x.spec.copy()
    for code, (cols, db) in SOUND.items():
        spec[t == code, :, cols] += db
    ws = WindowSet(
        x=replace(x, spec=spec), y=(t == 1).astype(np.int8), label=_LABEL_OF[t],
        station=np.full(n, "ACRAS1-8"), ts=SYNTH_START + CFG.window_s * np.arange(n),
        week=np.full(n, CFG.study_weeks_summer[0]), group=np.full(n, group, dtype=np.int8),
    )
    return ws, t


def test_typed_baseline_separates_the_four_classes():
    (tr, t_tr), (va, t_va), (te, t_te) = typed_set(200, 0), typed_set(200, 1), typed_set(200, 2)
    m = TypedBaselineModel()
    m.fit_targets(tr, t_tr, va, t_va)
    p = m.predict_proba_all(te.x)
    assert m.classes == CLASSES and p.shape == (200, 4) and np.allclose(p.sum(axis=1), 1.0)
    assert (p.argmax(axis=1) == t_te).mean() > 0.9
    assert np.array_equal(m.predict_proba(te.x), p[:, CLASSES.index("PROP")])


def test_typed_baseline_drops_untargeted_windows_and_keeps_every_column():
    (tr, t_tr), (va, t_va), (te, _) = typed_set(200, 0), typed_set(200, 1), typed_set(40, 2)
    heli = CLASSES.index("HELI")
    t_tr = np.where(t_tr == heli, NO_TARGET, t_tr).astype(np.int8)  # no HELI target to learn
    m = TypedBaselineModel()
    m.fit_targets(tr, t_tr, va, t_va)  # val HELI windows are dropped too
    p = m.predict_proba_all(te.x)
    assert p.shape == (40, 4) and not p[:, heli].any() and np.allclose(p.sum(axis=1), 1.0)
    assert m.predict_proba_all(random_windows(0)).shape == (0, 4)
    assert m.predict_proba(random_windows(0)).shape == (0,)


def test_typed_cnn_shapes():
    m = TypedCnnModel()
    p = m.predict_proba_all(random_windows(5))
    assert m.classes == CLASSES[1:] and p.shape == (5, 3)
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


def test_typed_cnn_learns_every_head():
    (tr, t_tr), (va, _), (te, t_te) = typed_set(400, 0), typed_set(400, 1), typed_set(400, 2)
    m = TypedCnnModel(replace(CFG, cnn_max_epochs=5))
    m.fit_targets(tr, t_tr, va)
    p = m.predict_proba_all(te.x)
    for k, name in enumerate(m.classes):
        assert roc_auc_score(t_te == CLASSES.index(name), p[:, k]) > 0.9, name


def test_typed_cnn_prop_head_alone_trains_as_the_binary_cnn():
    (tr, t_tr), (va, _), (te, _) = typed_set(200, 0), typed_set(200, 1), typed_set(100, 2)
    cfg = replace(CFG, cnn_max_epochs=2)
    binary, typed = CnnModel(cfg), TypedCnnModel(cfg, head_weights=(1.0, 0.0, 0.0))
    binary.fit(tr, va)
    typed.fit_targets(tr, t_tr, va)
    assert np.allclose(typed.predict_proba(te.x), binary.predict_proba(te.x), atol=1e-4)


def test_typed_cnn_masks_heads_of_untargeted_windows():
    (tr, _), (va, _) = typed_set(100, 0), typed_set(100, 1)
    none_typed = np.full(len(tr.y), NO_TARGET, dtype=np.int8)  # no JET/HELI target anywhere
    m = TypedCnnModel(replace(CFG, cnn_max_epochs=1))
    before = m._net.head[-1].weight.detach().clone()
    m.fit_targets(tr, none_typed, va)
    after = m._net.head[-1].weight.detach()
    assert not np.allclose(after[0].cpu(), before[0].cpu())  # PROP learns from train.y
    assert np.array_equal(after[1:].cpu(), before[1:].cpu())  # JET/HELI saw no target


def test_typed_cnn_needs_both_prop_classes():
    tr, t = typed_set(20, 0)
    no_prop = replace(tr, y=np.zeros_like(tr.y))
    with pytest.raises(ValueError, match="PROP"):
        TypedCnnModel(replace(CFG, cnn_max_epochs=1)).fit_targets(no_prop, t, tr)
