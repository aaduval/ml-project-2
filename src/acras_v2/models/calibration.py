"""The detector's probability, made to mean what it says (R81).

A model trained on 1 positive second for 3 negatives learns that propellers are common, while a whole day has only about
1.5% of positive seconds: its raw output overstates the chance of a propeller (a raw 0.8 is a propeller about one time
in five). Platt scaling corrects it: a logistic regression of the truth on the log-odds of the raw output, fitted on
validation days, on positive and negative seconds only (a don't-care second has no defined truth).

    platt = Platt.fit(raw, is_positive)
    p = platt(raw)                                 # same order as raw: the detection score does not change
    scores, platt = calibration_scores([(raw, truth) for each fold])

The Brier score is the mean of (probability - truth)^2, truth 0 or 1: lower is better. Each fold is calibrated by a
correction fitted on the other folds, so the score is measured on seconds the correction never saw. The reference always
says the share of positive seconds of the other folds; the skill is 1 - Brier / Brier of the reference (0: no better
than that constant, 1: perfect).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from acras_v2.schema import DONT_CARE, POSITIVE

EPS = 1e-6  # raw outputs are clipped to [EPS, 1 - EPS] before the log-odds
PLATT_FILE = "platt.json"


def _log_odds(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


@dataclass(frozen=True)
class Platt:
    """Calibrated probability = sigmoid(shift + slope * log-odds of the raw output)."""

    shift: float
    slope: float

    @classmethod
    def fit(cls, raw, truth) -> Platt:
        z, y = _log_odds(raw), np.asarray(truth, dtype=bool)
        if not 0 < y.sum() < y.size:
            raise ValueError("calibration needs both positive and negative seconds")
        if np.ptp(z) == 0:  # a constant output can only be mapped to the share of positives
            m = y.mean()
            return cls(float(np.log(m / (1 - m))), 0.0)
        lr = LogisticRegression(C=np.inf).fit(z[:, None], y)  # no penalty: two numbers, millions of seconds
        return cls(float(lr.intercept_[0]), float(lr.coef_[0, 0]))

    def __call__(self, raw) -> np.ndarray:
        return 1 / (1 + np.exp(-(self.shift + self.slope * _log_odds(raw))))

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / PLATT_FILE).write_text(json.dumps(asdict(self)), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> Platt:
        return cls(**json.loads((folder / PLATT_FILE).read_text(encoding="utf-8")))


def seconds_of(detections: pd.DataFrame, labels: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Raw output and truth (positive or not) of the seconds that have a detection and a positive or negative label."""
    m = detections.dropna(subset=["probability"]).merge(labels[["station", "t", "label"]], on=["station", "t"])
    m = m[m["label"] != DONT_CARE]
    return m["probability"].to_numpy(np.float64), (m["label"] == POSITIVE).to_numpy()


def calibration_scores(folds: list[tuple[np.ndarray, np.ndarray]]) -> tuple[dict, Platt]:
    """Brier score and skill of the calibrated output over all folds, each fold calibrated by the other folds; and the
    correction fitted on all folds, the one to apply to new days. folds: (raw output, truth) of each fold."""
    raws, truths = [f[0] for f in folds], [f[1] for f in folds]
    squared, squared_ref, n = 0.0, 0.0, 0
    for k in range(len(raws)):
        raw_o = np.concatenate([r for j, r in enumerate(raws) if j != k])
        truth_o = np.concatenate([t for j, t in enumerate(truths) if j != k])
        y = truths[k].astype(np.float64)
        squared += float(np.sum((Platt.fit(raw_o, truth_o)(raws[k]) - y) ** 2))
        squared_ref += float(np.sum((truth_o.mean() - y) ** 2))
        n += y.size
    scores = {"brier": round(squared / n, 5), "brier_skill": round(1 - squared / squared_ref, 3)}
    return scores, Platt.fit(np.concatenate(raws), np.concatenate(truths))
