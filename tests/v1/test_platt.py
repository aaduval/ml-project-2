import logging
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest
from helpers import ts

from acras_v1.detector import load_bundle, save_bundle
from acras_v1.evaluate import ScoredSegment
from acras_v1.labels import Label, load_labels, save_labels
from acras_v1.models.cv import add_calibration, train_final
from acras_v1.models.platt import apply_platt, fit_platt, second_targets


def test_fit_platt_is_increasing_and_calibrated():
    rng = np.random.default_rng(0)
    y = rng.random(20_000) < 0.1
    logit = np.where(y, 3.0, -3.0) + rng.normal(0, 1.5, y.size)
    s = 1 / (1 + np.exp(-(logit + 4)))  # scores pushed up, as class weighting does
    a, b = fit_platt(s, y)
    assert a > 0
    p = apply_platt(s, (a, b))
    assert abs(p.mean() - y.mean()) < 0.01  # calibrated to the base rate
    order = np.argsort(s, kind="stable")
    assert np.all(np.diff(p[order]) >= 0)


def test_fit_platt_refuses_one_class():
    assert fit_platt(np.array([0.2, 0.9]), np.array([0, 0])) is None


def test_fit_platt_refuses_a_decreasing_map(caplog):
    with caplog.at_level(logging.WARNING, logger="acras_v1.models.platt"):
        assert fit_platt(np.array([0.1, 0.2, 0.8, 0.9]), np.array([1, 1, 0, 0])) is None
    assert "slope" in caplog.text


def test_apply_platt_keeps_nan():
    out = apply_platt(np.array([np.nan, 0.5], dtype=np.float32), (1.0, 0.0))
    assert np.isnan(out[0]) and out[1] == pytest.approx(0.5)
    assert out.dtype == np.float32


DAY = date(2026, 1, 14)


def test_second_targets_keep_labelled_finite_seconds(tmp_cfg, caplog):
    t0 = ts(DAY.isoformat())
    lab = [Label.PROP, Label.NONE, Label.PROP, Label.UNSURE, Label.OTHER, Label.PROP]
    save_labels(tmp_cfg, "ACRAS1-8", DAY, pd.DataFrame({
        "ts": t0 + np.arange(len(lab), dtype=np.int64), "label": np.array(lab, dtype=np.int8)}))
    seg = ScoredSegment(  # the last second has no label row, the second day no label file
        "ACRAS1-8", t0 + np.array([0, 1, 2, 3, 4, 5, 6, 86_400]),
        np.array([0.1, 0.2, np.nan, 0.4, 0.5, 0.6, 0.7, 0.8], dtype=np.float32),
        np.zeros(8, dtype=bool))
    with caplog.at_level(logging.WARNING, logger="acras_v1.models.platt"):
        s, y = second_targets([seg], tmp_cfg)
    assert np.array_equal(s, np.array([0.1, 0.2, 0.5, 0.6], dtype=np.float32))
    assert np.array_equal(y, [1, 0, 0, 1])
    assert "ACRAS1-8 2026-01-15" in caplog.text


def label_val_tones_prop(cfg) -> None:
    """Every val day's tone (300-360 s after 14:00 UTC, see tiny_study) becomes PROP seconds."""
    for day in map(date.fromisoformat, cfg.val_days):
        lo = ts(day.isoformat()) + 14 * 3600 + 300
        for st in cfg.stations:
            lab = load_labels(cfg, st, day)
            tone = lab["ts"].between(lo, lo + 59).to_numpy()
            lab.loc[tone, "label"] = np.int8(Label.PROP)
            save_labels(cfg, st, day, lab)


def test_final_bundle_is_calibrated_on_its_threshold_days(tiny_study):
    from acras_v1.cli import _cmd_calibrate_bundle, build_parser

    label_val_tones_prop(tiny_study)
    path = train_final("baseline", tiny_study)
    fitted = load_bundle(path).calibration
    assert fitted is not None and fitted[0] > 0
    save_bundle(replace(load_bundle(path), calibration=None), path)
    args = build_parser().parse_args(["calibrate-bundle", "--model-dir", str(path)])
    assert _cmd_calibrate_bundle(args, tiny_study) == 0
    assert load_bundle(path).calibration == pytest.approx(fitted)  # the same days, the same fit


def test_calibrating_a_bundle_without_both_classes_keeps_it(tiny_study):
    path = train_final("baseline", tiny_study)  # tiny_study's val days are all NONE
    assert load_bundle(path).calibration is None
    save_bundle(replace(load_bundle(path), calibration=(2.0, -1.0)), path)
    with pytest.raises(ValueError, match="no calibration"):
        add_calibration(path, tiny_study)
    assert load_bundle(path).calibration == (2.0, -1.0)
