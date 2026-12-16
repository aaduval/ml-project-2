"""Platt scaling: a strictly increasing map from a model's score to a readable 0-1 probability.

The map is fitted on a bundle's threshold days and applied only to what a person reads
(`detector.predict`); events, thresholds and metrics stay on the raw scores (R51).
"""

import logging
from datetime import date

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from acras_v1.config import Config
from acras_v1.dataset import day_of
from acras_v1.evaluate import ScoredSegment
from acras_v1.labels import DAY_S, Label, labels_path, load_labels

log = logging.getLogger(__name__)

_EPS = 1e-7  # scores are clipped to [_EPS, 1 - _EPS] so a saturated 0 or 1 keeps a finite logit
_C = 1e6  # inverse L2 strength: near-unregularised, yet finite on separable scores


def _logit(scores: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(scores, dtype=np.float64), _EPS, 1 - _EPS))


def fit_platt(scores: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
    """(a, b) of P(y = 1) = sigmoid(a * logit(score) + b), a > 0; None (logged) when y has one
    class or the fitted slope is not positive, since the map must keep the scores' order."""
    if len(np.unique(y)) < 2:
        log.warning("no calibration: the targets hold %s class(es), need both",
                    len(np.unique(y)))
        return None
    fit = LogisticRegression(C=_C, max_iter=1000).fit(_logit(scores)[:, None], y)
    a, b = float(fit.coef_[0, 0]), float(fit.intercept_[0])
    if a <= 0:
        log.warning("no calibration: the fitted slope %.3g is not positive", a)
        return None
    return a, b


def apply_platt(scores: np.ndarray, ab: tuple[float, float]) -> np.ndarray:
    """sigmoid(a * logit(score) + b) as float32; NaN stays NaN."""
    a, b = ab
    return expit(a * _logit(scores) + b).astype(np.float32)


def second_targets(segs: list[ScoredSegment], cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """The segments' finite scores and their 0/1 targets from the stored labels: 1 for PROP, 0
    for NONE or OTHER. UNSURE seconds, seconds without a label row and station-days without a
    label file (logged) are dropped."""
    scores, targets = [], []
    for seg in segs:
        days = seg.ts // DAY_S  # UTC day numbers
        for d in np.unique(days):
            on_day = days == d
            label = _day_labels(cfg, seg.station, day_of(int(d) * DAY_S))
            if label is None:
                continue
            lab = label.reindex(seg.ts[on_day], fill_value=Label.UNSURE).to_numpy()
            s = seg.scores[on_day]
            keep = np.isfinite(s) & (lab != Label.UNSURE)
            scores.append(s[keep])
            targets.append((lab[keep] == Label.PROP).astype(np.int8))
    if not scores:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int8)
    return np.concatenate(scores), np.concatenate(targets)


def _day_labels(cfg: Config, station: str, day: date) -> pd.Series | None:
    if not labels_path(cfg, station, day).exists():
        log.warning("no calibration targets from %s %s: no label file", station, day)
        return None
    return load_labels(cfg, station, day).set_index("ts")["label"]
