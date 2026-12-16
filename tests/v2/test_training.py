"""Training inputs: normalization, sampler, day subsets. Hand-made frames and labels with known answers."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from acras_v2.api import day_start
from acras_v2.build import label_paths
from acras_v2.config import BLOCK_SLICES, N_COLUMNS, SECONDS_PER_DAY
from acras_v2.dataset import STATION_NAMES
from acras_v2.models.training import (
    MODEL_COLUMNS,
    MODEL_SLICES,
    Stats,
    compute_stats,
    extra_days_of,
    fold_days,
    load_split,
    load_windows,
    nested_subsets,
    sample,
)
from acras_v2.schema import DONT_CARE, NEGATIVE, POSITIVE

DAY = date(2026, 1, 15)
T0 = int(day_start(DAY).timestamp())
N = 10
POS, DC = slice(1000, 1100), slice(1100, 1200)
LOUD, JET = slice(20_000, 30_000), slice(40_000, 45_000)  # LOUD: more than the loudest 10%
GAP = slice(60_000, 60_100)


class FakeStore:
    """One station-day per station: the level alternates by ±2 dB around -80 (station 0) or -60 dB (station 1)."""

    def __init__(self):
        self.v = np.ones(SECONDS_PER_DAY, dtype=bool)
        self.v[GAP] = False
        self.x = {}
        for i, st in enumerate(STATION_NAMES):
            level = (-80 + 20 * i + np.where(np.arange(SECONDS_PER_DAY) // 30 % 2, 2, -2)).astype(np.int16)
            level[LOUD] = -20
            self.x[st] = np.broadcast_to(level[:, None], (SECONDS_PER_DAY, N_COLUMNS))

    def frames(self, station, day):
        return self.x[station] if day == DAY else None

    def valid(self, station, day):
        return self.v if day == DAY else np.zeros(SECONDS_PER_DAY, dtype=bool)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("training")
    label = np.full(SECONDS_PER_DAY, NEGATIVE, dtype=np.int8)
    label[POS], label[DC] = POSITIVE, DONT_CARE
    jet = np.full(SECONDS_PER_DAY, np.nan, dtype=np.float32)
    jet[JET] = 2_000
    for st in STATION_NAMES:
        p = label_paths(st, DAY, root / "labels")[0]
        p.parent.mkdir(parents=True)
        pd.DataFrame({"t": T0 + np.arange(SECONDS_PER_DAY), "label": label, "jet_dist_m": jet,
                      "heli_dist_m": np.float32(np.nan)}).to_parquet(p)  # fmt: skip
    return {"store": FakeStore(), "labels_dir": root / "labels", "loudness_dir": root / "loudness"}


def test_stats_are_per_station_and_normalize_to_zero_mean_unit_std(world):
    store = world["store"]
    stats = compute_stats([DAY], store, step=1)
    for st in STATION_NAMES:
        z = stats.apply(store.frames(st, DAY)[store.v], st)
        assert z.shape[1] == len(MODEL_COLUMNS) == 761 + 180 + 45 + 200
        spec = z[:, MODEL_SLICES["lf_spectrogram"]]
        assert spec.mean() == pytest.approx(0, abs=1e-2) and spec.std() == pytest.approx(1, abs=1e-2)
    raw = np.full((1, N_COLUMNS), 20, dtype=np.int16)
    assert np.allclose(stats.apply(raw, "ACRAS1-8")[:, MODEL_SLICES["lf_azimuth"]], 0.5)  # 20 / 40


def test_dropped_columns_are_the_low_lf_bins_and_the_vlf_direction():
    dropped = set(range(N_COLUMNS)) - set(MODEL_COLUMNS.tolist())
    vlf_direction = set(range(BLOCK_SLICES["vlf_azimuth"].start, BLOCK_SLICES["vlf_elevation"].stop))
    assert dropped == set(range(40)) | vlf_direction


def test_stats_save_and_load(world, tmp_path):
    stats = compute_stats([DAY], world["store"], step=100)
    stats.save(tmp_path / "s.npz")
    back = Stats.load(tmp_path / "s.npz")
    assert np.array_equal(back.mean, stats.mean) and np.array_equal(back.scale, stats.scale) and back.days == stats.days


def test_sampler_composition(world):
    s = sample([DAY], N, **world)
    sec = s["t"] - T0
    n_pos = 2 * 100
    assert s["kind"].value_counts().to_dict() == {"positive": n_pos, "random": 300, "loud": 150, "aircraft": 150}
    assert (s.loc[s["kind"] == "positive", "label"] == POSITIVE).all()
    assert (s.loc[s["kind"] != "positive", "label"] == NEGATIVE).all()
    assert sec[s["kind"] == "loud"].between(LOUD.start, LOUD.stop - 1).all()
    assert sec[s["kind"] == "aircraft"].between(JET.start, JET.stop - 1).all()
    assert not sec.between(DC.start, DC.stop - 1).any()
    assert not sec.between(GAP.start, GAP.stop + N - 2).any()  # no window may touch the gap
    assert not s.duplicated(["station", "t"]).any()
    assert s.equals(sample([DAY], N, **world))  # same seed, same samples


def test_mined_intervals_are_all_taken_with_their_weight(world):
    mined = pd.DataFrame({"station": ["ACRAS1-8", "ACRAS1-8"], "start_t": [T0 + 70_000, T0 + 1_090],
                          "end_t": [T0 + 70_049, T0 + 1_209]})  # fmt: skip
    s = sample([DAY], N, mined=mined, mined_weight=5, **world)
    m = s[s["kind"] == "mined"]
    # 50 s of the first interval; of the second, only the 10 negative seconds after the don't-care ones
    assert len(m) == 50 + 10 and (m["weight"] == 5).all() and (m["station"] == "ACRAS1-8").all()
    assert (s.loc[s["kind"] != "mined", "weight"] == 1).all()
    assert not s.duplicated(["station", "t"]).any()


def test_load_windows_returns_normalized_causal_windows(world):
    store, stats = world["store"], compute_stats([DAY], world["store"], step=1)
    s = pd.DataFrame({"station": ["ACRAS2-8"], "t": [T0 + LOUD.start], "label": [0], "weight": [1.0]})
    x, y, w = load_windows(s, N, stats, store)
    assert x.shape == (1, N, 1186) and x.dtype == np.float32 and y.tolist() == [0] and w.tolist() == [1]
    assert x[0, -1, 0] > 2 and (x[0, :-1, 0] < 1).all()  # only the last frame is in the loud part: no future frame


def test_test_days_are_refused(world):
    test_day = load_split()["test"][0]
    with pytest.raises(ValueError, match="test days"):
        compute_stats([test_day], world["store"])
    with pytest.raises(ValueError, match="test days"):
        sample([test_day], N, **world)


def test_folds_and_learning_curve_subsets():
    split = load_split()
    train, val = fold_days(split, 0)
    sub = nested_subsets(train, (10, 20, len(train)))
    assert [len(v) for v in sub.values()] == [10, 20, len(train)]
    assert set(sub[10]) < set(sub[20]) < set(sub[len(train)]) == set(train)


def days_apart(a: str, b: str) -> int:
    return abs((date.fromisoformat(a) - date.fromisoformat(b)).days)


@pytest.mark.parametrize(("name", "scored"), [("44days", 44), ("61days", 61)])
def test_folds_keep_a_day_between_training_validation_and_test(name, scored):
    split = load_split(name)
    extra = ["2025-10-12", "2025-10-13", "2025-10-14", "2025-10-16"]  # around the test day 2025-10-13
    seen = []
    for k in range(5):
        train, val = fold_days(split, k, extra)
        assert all(days_apart(a, b) > 1 for a in train for b in val + split["test"])
        assert all(days_apart(a, b) > 1 for a in val for b in split["test"])
        assert "2025-10-16" in train and not set(extra[:3]) & set(train)
        seen += val
    assert len(seen) == len(set(seen)) == scored  # every day validated once; 4 fold days are next to a test day
    assert not set(extra) & set(seen)


def test_summer_2025_is_only_used_when_the_run_asks_for_it():
    days = ["2025-06-30", "2025-08-06", "2025-08-07", "2025-10-16"]
    assert extra_days_of({}, days) == extra_days_of({"summer": True}, days) == []
    assert extra_days_of({"extra": True}, days) == days[2:]
    assert extra_days_of({"extra": True, "summer": True}, days) == days


def test_station_days_with_a_sensor_fault_are_skipped(world, monkeypatch):
    monkeypatch.setattr("acras_v2.models.training.EXCLUDED_STATION_DAYS", {("ACRAS2-8", DAY.isoformat())})
    assert set(sample([DAY], N, **world)["station"]) == {"ACRAS1-8"}
    with pytest.raises(ValueError, match="no valid frame of ACRAS2-8"):
        compute_stats([DAY], world["store"])
