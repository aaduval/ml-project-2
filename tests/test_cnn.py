from dataclasses import replace

import numpy as np
from helpers import random_windows, separable_window_sets, spy
from sklearn.metrics import roc_auc_score

from acras.config import CFG
from acras.detector import MODEL_TYPES
from acras.models.cnn import CnnModel


def test_forward_shape():
    m = CnnModel()
    assert m.predict_proba(random_windows(n=5)).shape == (5,)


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
