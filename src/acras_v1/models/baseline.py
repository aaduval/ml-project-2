"""Gradient-boosting baseline on window features, and an energy-only reference detector."""

import json
import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

from acras_v1.config import CFG
from acras_v1.dataset import WindowArrays, WindowSet
from acras_v1.models.features import N_LF, TAIL_S, window_features

log = logging.getLogger(__name__)

_MODEL_FILE = "model.joblib"
_META_FILE = "meta.json"
_ENERGY_SCALE_DB = 10.0


class BaselineModel:
    """HistGradientBoosting on `window_features`; the noise map reaches it only through x.nd."""

    def __init__(self) -> None:
        self._clf = HistGradientBoostingClassifier(
            class_weight="balanced", max_iter=300, early_stopping=True, random_state=CFG.seed
        )

    def fit(self, train: WindowSet, val: WindowSet) -> None:
        """Early stopping scores the `val` windows, never a random split of the training ones.

        The val loss gets the classifier's class weights, as the training loss does.
        """
        X, X_val = window_features(train.x), window_features(val.x)
        # An azimuth feature is NaN without an azimuth peak (R36); sklearn crashes on a column
        # that is NaN in every training window. predict_proba keeps its NaNs.
        dead = np.isnan(X).all(axis=0)
        X, X_val = np.where(dead, 0.0, X), np.where(dead, 0.0, X_val)
        self._clf.fit(
            X, train.y, X_val=X_val, y_val=val.y,
            sample_weight_val=compute_sample_weight(self._clf.class_weight, val.y),
        )
        log.info(
            "baseline: %d boosting iterations on %d windows (early stopping on %d val windows)",
            self._clf.n_iter_, len(train.y), len(val.y),
        )

    def predict_proba(self, x: WindowArrays) -> np.ndarray:
        if len(x) == 0:
            return np.zeros(0, dtype=np.float64)  # sklearn refuses zero rows
        return self._clf.predict_proba(window_features(x))[:, 1]

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._clf, path / _MODEL_FILE)

    @classmethod
    def load(cls, path: Path) -> "BaselineModel":
        model = cls()
        model._clf = joblib.load(path / _MODEL_FILE)
        return model


class EnergyModel:
    """Energy-only reference: sigmoid of the mean hum-removed LF level of the last TAIL_S s."""

    def fit(self, train: WindowSet, val: WindowSet) -> None:
        """Nothing to learn."""

    def predict_proba(self, x: WindowArrays) -> np.ndarray:
        e = x.spec[:, -TAIL_S:, :N_LF].astype(np.float64).mean(axis=(1, 2))
        return 1.0 / (1.0 + np.exp(-e / _ENERGY_SCALE_DB))

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / _META_FILE).write_text(json.dumps({"model": "energy"}))

    @classmethod
    def load(cls, path: Path) -> "EnergyModel":
        json.loads((path / _META_FILE).read_text())  # fails if path holds no saved model
        return cls()
