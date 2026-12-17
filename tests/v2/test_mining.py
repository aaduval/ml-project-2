"""What a half-trained network teaches its own training: its worst errors, or the labels it does not believe."""

from __future__ import annotations

import numpy as np
import pytest

from acras_v2.models.training import worst_flags

torch = pytest.importorskip("torch")

from acras_v2.models import cnn, tcn  # noqa: E402
from acras_v2.models.side_tasks import side_targets  # noqa: E402
from v2.test_tcn import DAY, SMALL, store_of  # noqa: E402


def test_the_worst_negatives_are_the_highest_outputs_of_each_station():
    station = np.repeat([0, 1], 100)
    label = np.zeros(200, np.int8)
    label[:10] = 1  # positives are never among them, whatever their output
    p = np.concatenate([np.linspace(1, 0, 100), np.linspace(0, 0.1, 100)])
    worst = worst_flags(station, label, p, share=0.10)
    assert not worst[:10].any()
    assert worst[10:19].all() and not worst[19:100].any()  # 9 of the 90 negatives of the first station
    assert worst[190:].all() and worst[100:190].sum() == 0


def test_the_network_looks_at_its_errors_once_before_the_chosen_pass(tmp_path):
    """Loud seconds are positive, but for one machine: its seconds are the errors to find."""
    spans = [(a, a + 60) for a in range(400, 3100, 300)]
    machine = [(3300, 3360)]
    s = store_of(tmp_path, [5], positives=spans, loud=spans + machine)
    settings = SMALL | {"epochs": 3, "chunks": 400, "supervised": 120, "batch": 8, "lr": 5e-3, "mine_at": 1}
    for mine in ("harder", "ignore"):
        _, history, _ = tcn.train_fold(s, [DAY], settings | {"mine": mine}, 0, "cpu")
        assert history[1]["looked"] > 0 and "looked" not in history[0], mine


def test_side_tasks_are_learned_with_the_main_one(tmp_path):
    from acras_v2.models.cnn import Store
    from acras_v2.wide import wide_path

    spans = [(a, a + 60) for a in range(400, 3100, 300)]
    store_of(tmp_path, [5], positives=spans, loud=spans)
    air = np.full((3600, 3), 255, np.uint8)
    for a, b in spans:
        air[a:b, 0] = 40  # 2 km
    air[1000:1300, 1] = 60  # a jet at 3 km
    path = wide_path("air", "ACRAS1-8", DAY, tmp_path / "wide")
    path.parent.mkdir(parents=True)
    np.save(path, air)
    settings = SMALL | {"epochs": 3, "chunks": 400, "supervised": 120, "batch": 8, "lr": 5e-3, "side": 0.3}
    s = Store([("ACRAS1-8", DAY)], "cpu", tmp_path, tcn.blocks_of(settings), tmp_path / "wide")
    model, history, _ = tcn.train_fold(s, [DAY], settings, 0, "cpu")
    assert history[-1]["side_loss"] < history[0]["side_loss"]
    assert len(tcn.detections(model, s, [DAY], "cpu", settings)) == 3600 - 29  # the output is still one probability
    small = cnn.DEFAULTS | {"channels": [4, 4, 4, 4], "hidden": 8, "epochs": 6, "side": 0.3, "lr": 5e-3, "batch": 32}
    s = Store([("ACRAS1-8", DAY)], "cpu", tmp_path, cnn.blocks_of(small), tmp_path / "wide")
    model, history, _ = cnn.train_fold(s, [DAY], small, 0, "cpu")
    assert history[-1]["side_loss"] < history[0]["side_loss"]
    assert len(cnn.detections(model, s, [DAY], "cpu", small)) == 3600 - 29


def test_the_targets_of_the_side_tasks():
    """Distances in steps of 50 m, 255: no such aircraft. Closeness: 1 overhead, 0 from 10 km on."""
    air = torch.tensor([[[40.0, 255.0, 255.0], [150.0, 60.0, 99.0], [255.0, 100.0, 255.0]]])
    target = side_targets(air)
    assert target[0, :, 0].tolist() == [1, 1, 0]  # a propeller within 10 km
    assert target[0, :, 1].tolist() == [0, 1, 0]  # a jet within 5 km
    assert target[0, :, 2].tolist() == [0, 1, 0]  # a helicopter within 5 km
    np.testing.assert_allclose(target[0, :, 3], [0.8, 0.25, 0], atol=1e-6)
