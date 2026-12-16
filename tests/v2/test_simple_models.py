"""The four simple models: they learn what they should, and features line up with the right station and second."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from acras_v2.models import simple_models as sm
from acras_v2.models.features import FEATURE_NAMES

LINE, ELEV = FEATURE_NAMES.index("line_db"), FEATURE_NAMES.index("elevation_deg")


def rows(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, len(FEATURE_NAMES))).astype(np.float32)
    return x, ((x[:, LINE] > 0) & (x[:, ELEV] > 0)).astype(int)  # positive only when both are high


def accuracy(model, seed=0):
    x, y = rows()
    z, truth = rows(seed=1)
    return (
        (sm.fit(model, x, y, seed, {"min_child_samples": 20} if model == "lightgbm" else {})(z) > 0.5) == truth
    ).mean()


def test_constant_gives_the_share_of_positives():
    x, y = rows()
    assert np.unique(sm.fit("constant", x, y, 0, {})(x)) == pytest.approx([y.mean()])


def test_line_grows_with_the_line_and_stays_between_0_and_1():
    x, y = rows()
    p = sm.fit("line", x, y, 0, {})(x)
    assert 0 < p.min() and p.max() < 1
    assert (np.argsort(p, kind="stable") == np.argsort(x[:, LINE].astype(float), kind="stable")).all()


def test_trees_learn_a_combination_that_a_weighted_sum_cannot():
    assert accuracy("lightgbm") > 0.97 > accuracy("logistic") > 0.8


def test_same_seed_same_model():
    x, y = rows()
    a, b = (sm.fit("lightgbm", x, y, 3, {})(x) for _ in range(2))
    np.testing.assert_array_equal(a, b)


def test_a_feature_left_out_is_not_used():
    cols = sm.kept_columns(["elevation_deg"])
    assert ELEV not in cols and len(cols) == len(FEATURE_NAMES) - 1
    x, y = rows()
    predict = sm.fit("lightgbm", x[:, cols], y, 0, {}, [FEATURE_NAMES[i] for i in cols])
    assert "elevation_deg" not in predict.importance and len(predict.importance) == len(cols)
    with pytest.raises(ValueError, match="unknown"):
        sm.kept_columns(["elevation"])


def test_validation_gap_variants():
    from acras_v2.models.training import load_split

    split = load_split()
    for k in range(5):
        rule, val = sm.fold_split(split, k, "yes", 0)
        none, _ = sm.fold_split(split, k, "none", 0)
        same, _ = sm.fold_split(split, k, "none_same_size", 0)
        neighbours = set(none) - set(rule)
        assert set(rule) < set(none) and neighbours <= set(same) and len(same) == len(rule)
        assert not (set(none) | set(same)) & set(val)


def test_features_follow_station_and_second(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "feature_path", lambda st, d: tmp_path / f"{st}_{d}.npy")
    days = ("2026-01-15", "2026-01-16")
    for i, st in enumerate(("ACRAS1-8", "ACRAS2-8")):
        for j, d in enumerate(days):
            f = np.zeros((86_400, len(FEATURE_NAMES)), dtype=np.float32)
            f[:, 0] = np.arange(86_400) + 100_000 * (2 * i + j)
            np.save(tmp_path / f"{st}_{d}.npy", f)
    t0 = int(np.datetime64(days[0], "s").astype(int))
    s = pd.DataFrame({"station": ["ACRAS2-8", "ACRAS1-8", "ACRAS2-8"], "t": [t0 + 86_400 + 7, t0 + 5, t0 + 86_399]})
    assert sm.feature_table(s)[:, 0].tolist() == [300_007, 5, 286_399]
    det = sm.detections_of(lambda z: z[:, 0], [days[1]])
    assert len(det) == 2 * 86_400 and det["t"].min() == t0 + 86_400
    assert det.loc[det["station"] == "ACRAS1-8", "probability"].iloc[3] == 100_003


def test_a_run_and_its_parent_are_compared_on_the_seconds_both_scored(tmp_path):
    from acras_v2.models.simple_models import on_common_seconds

    parent = pd.DataFrame({"station": "ACRAS1-8", "t": [1, 2, 3], "probability": [0.1, 0.2, 0.3]})
    (tmp_path / "p").mkdir()
    parent.to_parquet(tmp_path / "p" / "fold0.parquet")
    same, none = on_common_seconds([parent.copy()], "p", tmp_path)
    assert none is None and len(same[0]) == 3
    longer = pd.DataFrame({"station": "ACRAS1-8", "t": [0, 1, 2, 3], "probability": [0.9, 0.4, 0.5, 0.6]})
    dets, pdets = on_common_seconds([longer], "p", tmp_path)
    assert dets[0]["t"].tolist() == [1, 2, 3] and dets[0]["probability"].tolist() == [0.4, 0.5, 0.6]
    assert pdets[0]["probability"].tolist() == [0.1, 0.2, 0.3]
    assert on_common_seconds([longer], "", tmp_path)[1] is None
