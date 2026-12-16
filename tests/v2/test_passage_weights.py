"""A passage is found by one alarm: its clearest seconds may count more than its ends."""

from __future__ import annotations

import numpy as np
import pytest

from acras_v2.models.training import closeness_weights


def test_weights_fall_with_the_distance_from_the_closest_approach_of_each_passage():
    positive = np.array([0, 1, 1, 1, 0, 1, 1], bool)
    km = np.array([6.0, 5.0, 3.0, 4.0, 6.0, 4.9, 4.4])
    stretch = np.zeros(7, int)
    w = closeness_weights(positive, km, stretch, scale_km=1.0, least=0.1)
    np.testing.assert_allclose(w[[1, 2, 3]], [np.exp(-2), 1, np.exp(-1)])
    np.testing.assert_allclose(w[[5, 6]], [np.exp(-0.5), 1])  # a far passage keeps its closest second at 1
    assert w[0] == w[4] == 1  # negatives do not change
    assert closeness_weights(positive, km, stretch, 0.5, 0.1)[1] == pytest.approx(0.1)  # never below the least


def test_passages_of_two_stretches_are_not_joined():
    w = closeness_weights(np.ones(2, bool), np.array([1.0, 4.0]), np.array([0, 1]), 1.0, 0.1)
    assert w.tolist() == [1, 1]


def test_training_with_passage_weights_and_focal_loss(tmp_path):
    pytest.importorskip("torch")
    from acras_v2.models import cnn, tcn
    from acras_v2.models.cnn import Store
    from acras_v2.wide import wide_path
    from v2.test_tcn import DAY, SMALL, store_of

    spans = [(a, a + 60) for a in range(400, 3100, 300)]
    store_of(tmp_path, [5], positives=spans, loud=spans)
    air = np.full((3600, 3), 255, np.uint8)
    for a, b in spans:
        air[a:b, 0] = 40 + np.abs(np.arange(60) - 30)
    path = wide_path("air", "ACRAS1-8", DAY, tmp_path / "wide")
    path.parent.mkdir(parents=True)
    np.save(path, air)
    for change in ({"closest_km": 1.0}, {"focal": 2.0}):
        settings = SMALL | {"epochs": 3, "chunks": 400, "supervised": 120, "batch": 8, "lr": 5e-3} | change
        s = Store([("ACRAS1-8", DAY)], "cpu", tmp_path, tcn.blocks_of(settings), tmp_path / "wide")
        model, history, _ = tcn.train_fold(s, [DAY], settings, 0, "cpu")
        assert history[-1]["loss"] < history[0]["loss"], change
    small = cnn.DEFAULTS | {"channels": [2, 2, 2, 2], "hidden": 2, "epochs": 3, "closest_km": 1.0}
    s = Store([("ACRAS1-8", DAY)], "cpu", tmp_path, cnn.blocks_of(small), tmp_path / "wide")
    pool, weight = cnn.training_pool(s, [DAY], small)
    assert weight.min() < 1 == weight.max() and (weight[s.label[pool] == 0] == 1).all()
    model, history, _ = cnn.train_fold(s, [DAY], small, 0, "cpu")  # the distances never reach the network
    assert np.isfinite(history[-1]["loss"]) and len(cnn.detections(model, s, [DAY], "cpu", small)) == 3600 - 29
