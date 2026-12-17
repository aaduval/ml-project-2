import numpy as np
import pandas as pd
import pytest

from acras_v2.models.calibration import Platt, calibration_scores, seconds_of
from acras_v2.schema import DONT_CARE, NEGATIVE, POSITIVE


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def test_platt_undoes_a_known_shift_and_keeps_the_order(tmp_path):
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, 200_000)
    truth = rng.random(z.size) < sigmoid(z - 3)  # the raw output overstates the odds 20 times
    raw = sigmoid(z)
    platt = Platt.fit(raw, truth)
    assert platt.shift == pytest.approx(-3, abs=0.1) and platt.slope == pytest.approx(1, abs=0.05)
    p = platt(raw)
    assert np.array_equal(np.argsort(p, kind="stable"), np.argsort(raw, kind="stable"))
    platt.save(tmp_path)
    assert Platt.load(tmp_path) == platt


def test_a_constant_output_becomes_the_share_of_positives():
    truth = np.arange(1000) < 100
    p = Platt.fit(np.full(1000, 0.25), truth)(np.full(3, 0.25))
    assert p == pytest.approx(0.1)


def test_calibration_needs_both_kinds_of_seconds():
    with pytest.raises(ValueError, match="both"):
        Platt.fit(np.linspace(0, 1, 10), np.ones(10, bool))


def test_each_fold_is_calibrated_by_the_other_folds():
    # A constant output: each fold gets the share of positives of the other four, never its own
    shares = [0.05, 0.15, 0.25, 0.35, 0.45]
    raws = [np.full(100, 0.5) for _ in shares]
    truths = [np.arange(100) < 100 * s for s in shares]
    scores, platt = calibration_scores(list(zip(raws, truths, strict=True)))
    expected = 0.0
    for s in shares:
        p = (1.25 - s) / 4
        expected += s * (1 - p) ** 2 + (1 - s) * p**2
    assert scores["brier"] == pytest.approx(expected / 5, abs=1e-5)
    assert scores["brier_skill"] == pytest.approx(0, abs=1e-3)  # a constant is no better than the constant reference
    assert platt(np.array([0.5]))[0] == pytest.approx(0.25)  # the correction for new days uses every fold


def test_seconds_of_leaves_out_dont_care_and_missing_seconds():
    det = pd.DataFrame({"station": ["A"] * 4, "t": [0, 1, 2, 3], "probability": [0.9, np.nan, 0.2, 0.7]})
    labels = pd.DataFrame({"station": ["A"] * 4, "t": [0, 1, 2, 3], "label": [POSITIVE, POSITIVE, NEGATIVE, DONT_CARE]})
    raw, truth = seconds_of(det, labels)
    assert raw.tolist() == [0.9, 0.2] and truth.tolist() == [True, False]
