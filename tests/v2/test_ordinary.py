"""Ordinary hours: which ones are picked, and how the training reads them next to the other packs."""

import numpy as np
import pandas as pd
import pytest

from acras_v2.ordinary import pick_hours
from v2.test_cnn import _pack


def _hours(n, station="ACRAS1-8", jet_s=0, prop_s=0, stored=False, first_day=0, hour=10):
    days = [str(np.datetime64("2026-01-01") + np.timedelta64(first_day + i, "D")) for i in range(n)]
    return pd.DataFrame(
        {"station": station, "day": days, "hour": hour, "jet_s": jet_s, "prop_s": prop_s, "stored": stored}
    )


def test_hours_already_stored_or_with_a_propeller_are_never_picked():
    table = pd.concat([_hours(20), _hours(20, stored=True, first_day=30), _hours(20, prop_s=1, first_day=60)])
    picked = pick_hours(table, n_jet=0, n_other=100)
    assert len(picked) == 20  # day hours only here: they also take the places of the night hours
    assert picked["day"].max() <= "2026-01-20"


def test_jet_hours_and_other_hours_are_shared_between_the_stations():
    table = pd.concat(
        [_hours(50, st, jet_s=j, first_day=f) for st in ("ACRAS1-8", "ACRAS2-8") for j, f in ((600, 0), (0, 60))]
    )
    picked = pick_hours(table, n_jet=20, n_other=10)
    assert picked.groupby(["station", "kind"]).size().to_dict() == {
        ("ACRAS1-8", "jet"): 10, ("ACRAS1-8", "other"): 5, ("ACRAS2-8", "jet"): 10, ("ACRAS2-8", "other"): 5,
    }  # fmt: skip
    again = pick_hours(table, n_jet=20, n_other=10)
    pd.testing.assert_frame_equal(picked, again)  # the same list at each call: a download can stop and resume


def test_hours_without_a_jet_are_half_by_day_and_half_by_night():
    table = pd.concat([_hours(200, hour=2), _hours(30, hour=10)])
    picked = pick_hours(table, n_jet=0, n_other=40)
    assert picked["hour"].value_counts().to_dict() == {2: 20, 10: 20}


def test_the_store_adds_the_ordinary_hours_without_joining_them_to_the_others(tmp_path):
    pytest.importorskip("torch")
    from acras_v2.models.cnn import Store

    day = "2026-01-01"
    _pack(tmp_path / "packs", "ACRAS1-8", day, [5, 9])
    _pack(tmp_path / "ordinary" / "packs", "ACRAS1-8", day, [7])
    s = Store([("ACRAS1-8", day)], "cpu", tmp_path / "packs", ordinary=tmp_path / "ordinary")
    t0 = int(np.datetime64(day, "s").astype(np.int64))
    assert len(s.t) == 3 * 3600
    ok = dict(zip((s.t - t0).tolist(), s.complete.tolist(), strict=True))
    assert not ok[7 * 3600 + 28] and ok[7 * 3600 + 29]  # its first window starts with the hour
    assert s.in_days([day]).all()  # same day: the gap rules of the folds apply to it
    assert len(Store([("ACRAS1-8", day)], "cpu", tmp_path / "packs").t) == 2 * 3600  # off unless asked for


def test_an_unknown_day_is_left_out(tmp_path):
    pytest.importorskip("torch")
    from acras_v2.models.cnn import Store

    _pack(tmp_path / "packs", "ACRAS1-8", "2026-01-01", [5])
    _pack(tmp_path / "ordinary" / "packs", "ACRAS1-8", "2026-01-05", [7])  # not a training day
    s = Store([("ACRAS1-8", "2026-01-01")], "cpu", tmp_path / "packs", ordinary=tmp_path / "ordinary")
    assert s.days == ["2026-01-01"]
    assert len(s.t) == 3600


def test_asking_for_ordinary_hours_that_are_not_there_is_an_error(tmp_path):
    pytest.importorskip("torch")
    from acras_v2.models.cnn import Store

    _pack(tmp_path / "packs", "ACRAS1-8", "2026-01-01", [5])
    with pytest.raises(FileNotFoundError, match="ordinary"):
        Store([("ACRAS1-8", "2026-01-01")], "cpu", tmp_path / "packs", ordinary=tmp_path / "ordinary")
