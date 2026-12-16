import json

import numpy as np
import pandas as pd
import pytest

from acras_v2.models.cnn import read_meta
from acras_v2.packs import direction_series, pack_path


def _pack(folder, station, day, hours, unusable=(), positives=(), loud=()):
    h = len(hours)
    label = np.zeros((h, 3600), np.int8)
    z = np.zeros((h, 3600, 152), np.float16)
    for a, b in positives:  # seconds of the first stored hour
        label[0, a:b] = 1
    for a, b in loud:
        z[0, a:b] = 2
    usable = np.ones((h, 3600), bool)
    for i, s in unusable:
        usable[i, s] = False
    p = pack_path(station, day, folder)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        p,
        t0=np.int64(np.datetime64(day, "s").astype(np.int64)),
        hours=np.array(hours, np.int16),
        z=z,
        d=np.zeros((h, 3600, 3), np.float16),
        usable=usable,
        label=label,
        near=np.zeros((h, 3600), bool),
        level=np.zeros((h, 3600), np.float16),
    )


def test_a_window_needs_30_consecutive_usable_seconds_of_one_station(tmp_path):
    pytest.importorskip("torch")
    from acras_v2.models.cnn import Store

    _pack(tmp_path, "ACRAS1-8", "2026-01-01", [5, 6, 9], unusable=[(1, 100)])
    _pack(tmp_path, "ACRAS1-8", "2026-01-02", [0])  # follows 2026-01-01 23h? no: hour 23 is missing
    _pack(tmp_path, "ACRAS2-8", "2026-01-01", [23])
    _pack(tmp_path, "ACRAS2-8", "2026-01-02", [0])
    s = Store([(st, d) for st in ("ACRAS1-8", "ACRAS2-8") for d in ("2026-01-01", "2026-01-02")], "cpu", tmp_path)
    t0 = int(np.datetime64("2026-01-01", "s").astype(np.int64))
    ok = dict(zip(zip(s.station.tolist(), s.t.tolist(), strict=True), s.complete.tolist(), strict=True))
    assert not ok[(0, t0 + 5 * 3600 + 28)] and ok[(0, t0 + 5 * 3600 + 29)]
    assert ok[(0, t0 + 6 * 3600 + 5)]  # crosses from hour 5 into hour 6
    assert not ok[(0, t0 + 6 * 3600 + 100)] and not ok[(0, t0 + 6 * 3600 + 129)] and ok[(0, t0 + 6 * 3600 + 130)]
    assert not ok[(0, t0 + 9 * 3600 + 10)]  # hours 7 and 8 are missing
    assert not ok[(0, t0 + 86_400 + 10)]  # the day before ends at 9h
    assert ok[(1, t0 + 86_400 + 10)]  # Tannay: 23h of the day before, then 0h: crosses midnight
    assert s.windows(__import__("torch").tensor([100]))["z"].shape == (1, 30, 152)


def test_direction_series_turns_wrap_around_north():
    d = np.zeros((4, 225), np.uint8)
    d[:, 180 + 10] = 5  # elevation bin 10: 20°
    d[0:2, 179] = 9  # azimuth 358°
    d[2:4, 1] = 9  # azimuth 2°
    out = direction_series(d)
    assert out.shape == (4, 3)
    assert np.allclose(out[:, 0], 20 / 90)
    assert np.all(np.abs(out[:, 1]) * 180 <= 4.0 + 1e-6)  # never a turn of about 356°


def test_the_training_leaves_faint_passages_out(tmp_path):
    pytest.importorskip("torch")
    from acras_v2.models.cnn import DEFAULTS, Store, train_fold

    day = "2026-01-01"
    _pack(tmp_path, "ACRAS1-8", day, [5], positives=[(600, 660), (1800, 1900)])
    t0 = int(np.datetime64(day, "s").astype(np.int64)) + 5 * 3600
    passages = pd.DataFrame(
        {
            "station": "ACRAS1-8",
            "start_t": [t0 + 600, t0 + 1800],
            "end_t": [t0 + 659, t0 + 1899],
            "engine": ["piston", "turboprop"],
            "faint": [True, False],
        }
    )
    s = DEFAULTS | {"epochs": 1, "channels": [2, 2, 2, 2], "hidden": 2, "pos_every": 1}
    positives = {}
    for drop in (False, True):
        store = Store([("ACRAS1-8", day)], "cpu", tmp_path)
        pool = train_fold(store, [day], s | {"drop_faint": drop}, 0, "cpu", passages)[2]
        positives[drop] = pool["pool_positive"]
    assert positives == {False: 160, True: 100}


def test_a_longer_window_pooled_over_time_does_not_grow_the_network():
    torch = pytest.importorskip("torch")
    from acras_v2.models.cnn import DEFAULTS, model_of

    def head_in(model):
        return model.head[0].in_features - model.window_s * 3

    short, pooled = model_of(DEFAULTS), model_of(DEFAULTS | {"window": 60, "time": "pool"})
    assert head_in(model_of(DEFAULTS | {"window": 60})) == 3 * head_in(short)  # 3 steps of 16 s, one after the other
    assert head_in(pooled) == 2 * head_in(short)  # the last step, and the maximum over the steps
    x = {"z": torch.zeros(1, 60, 152), "d": torch.zeros(1, 60, 3)}
    assert pooled.eval()(x).shape == (1,)


def test_folds_trained_in_separate_jobs_are_read_as_one_run(tmp_path):
    parts = {"cnn_meta_0-1.json": ([0, 1], 100.0), "cnn_meta_2-3-4.json": ([2, 3, 4], 250.0)}
    for name, (folds, seconds) in parts.items():
        meta = {"weights": 7, "seconds": seconds, "folds": [{"fold": k} for k in folds]}
        (tmp_path / name).write_text(json.dumps(meta), encoding="utf-8")
    meta = read_meta(tmp_path)
    assert [f["fold"] for f in meta["folds"]] == [0, 1, 2, 3, 4]
    assert meta["seconds"] == 350.0 and meta["weights"] == 7


def test_a_run_trained_in_one_job_is_read_as_it_is(tmp_path):
    whole = {"seconds": 10.0, "folds": [{"fold": k} for k in range(5)]}
    (tmp_path / "cnn_meta.json").write_text(json.dumps(whole), encoding="utf-8")
    assert read_meta(tmp_path) == whole


def test_a_run_with_a_missing_fold_is_refused(tmp_path):
    (tmp_path / "cnn_meta_0.json").write_text(json.dumps({"seconds": 1.0, "folds": [{"fold": 0}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="folds"):
        read_meta(tmp_path)
