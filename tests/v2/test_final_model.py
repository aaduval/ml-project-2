"""The final model: which networks answer, the averaging and smoothing rule, the closed test days, the shipped files."""

from __future__ import annotations

import json
import logging
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from acras_v2 import cli, final_model  # noqa: E402
from acras_v2.config import CONFIGS  # noqa: E402
from acras_v2.final_model import RUNS, FinalModel, averaged, smoothed  # noqa: E402
from acras_v2.models import cnn, tcn  # noqa: E402
from acras_v2.models.training import fold_days, load_split  # noqa: E402
from acras_v2.wide import BINS, wide_path  # noqa: E402
from v2.test_cnn import _pack  # noqa: E402

STATION = "ACRAS1-8"
NEW_DAY = "2026-11-03"  # in no fold
HEARD_S = 100
SCORED_S = HEARD_S - 29  # the first 29 seconds have no complete window
SMALL = {
    "tcn": (tcn, {"inputs": ["log", "d"], "channels": [4, 4, 4, 4], "width": 8, "dilations": [1, 2]}),
    "cnn": (cnn, {"inputs": ["log", "dir"], "channels": [2, 2, 2, 2], "hidden": 2}),
}


def table(t, p, station=STATION):
    return pd.DataFrame({"station": station, "t": t, "probability": np.asarray(p, np.float32)})


# -------------------------------------------------------------------------------------------------------- the rule


def test_the_average_is_taken_on_the_log_odds():
    """Odds of 1 and 9: the log-odds are 0 and ln 9, their mean is ln 3, odds of 3. The mean of 0.5 and 0.9 is 0.7."""
    d = averaged([table([10], [0.5]), table([10], [0.9])])
    assert list(d.columns) == ["station", "t", "x"]
    assert d["x"].item() == pytest.approx(np.log(3), abs=1e-6)
    assert smoothed(d)["probability"].item() == pytest.approx(0.75, abs=1e-6)


def test_the_average_keeps_the_seconds_that_every_run_scored():
    d = averaged([table([10, 11, 12], [0.5, 0.5, 0.5]), table([11, 12, 13], [0.9, 0.5, 0.9])])
    assert d["t"].tolist() == [11, 12]
    assert d["x"].to_numpy() == pytest.approx([np.log(3), 0], abs=1e-6)


def test_a_sure_output_does_not_decide_alone():
    """A probability of 1 counts as one in a million from it (float32 rounds it to 1)."""
    d = averaged([table([10], [1.0]), table([10], [0.5])])
    assert d["x"].item() == pytest.approx(np.log(1e6 - 1) / 2)


def test_the_mean_reads_the_last_30_seconds():
    """One second with log-odds 30 ln 3, then zeros. After n seconds the mean is 30 ln 3 / n, and the second leaves the
    window 30 s after it."""
    x = np.zeros(32)
    x[0] = 30 * np.log(3)
    p = smoothed(pd.DataFrame({"station": STATION, "t": np.arange(100, 132), "x": x}))["probability"].to_numpy()
    assert p[14] == pytest.approx(9 / 10)  # 15 seconds: 2 ln 3, odds of 9
    assert p[29] == pytest.approx(3 / 4)  # 30 seconds: ln 3
    assert p[30] == p[31] == 0.5


def test_the_mean_starts_again_after_a_break_and_at_another_station():
    a = pd.DataFrame({"station": STATION, "t": [1, 2, 5, 6], "x": [0, 2 * np.log(3), 0, 0]})
    b = pd.DataFrame({"station": "ACRAS2-8", "t": [7, 8], "x": [np.log(9), np.log(9)]})
    d = smoothed(pd.concat([b, a]))  # the order of the rows does not matter
    assert d["t"].tolist() == [1, 2, 5, 6, 7, 8]
    assert d["probability"].to_numpy() == pytest.approx([0.5, 0.75, 0.5, 0.5, 0.9, 0.9])


# ------------------------------------------------------------------------------------------------- a small bundle


@pytest.fixture
def bundle(tmp_path):
    """The four runs with small random networks, in the files of the shipped bundle."""
    folder = tmp_path / "bundle"
    for i, name in enumerate(RUNS):
        kind = name[:3]
        family, settings = SMALL[kind]
        (folder / name).mkdir(parents=True)
        text = f'name = "{name}"\nquestion = ""\nparent = ""\nchange = ""\nmodel = "{kind}"\nseed = {i}\nextra = true\n'
        (folder / name / f"{name}.toml").write_text(text, encoding="utf-8")
        for k in range(5):
            torch.manual_seed(10 * i + k)
            net = family.model_of(family.DEFAULTS | settings)
            torch.save(net.state_dict(), folder / name / f"fold{k}.pt")
            meta = {"settings": settings, "seconds": 1.0, "folds": [{"fold": k}]}
            (folder / name / f"cnn_meta_{k}.json").write_text(json.dumps(meta), encoding="utf-8")
    return folder


def station_day(folder, day, hour, station=STATION, first=0):
    """A pack of one hour and its two wide blocks, with sound that changes every second. Only HEARD_S seconds of the
    hour are usable, from `first` on: a whole hour takes the networks much longer."""
    heard = range(first, first + HEARD_S)
    _pack(folder / "packs", station, day, [hour], unusable=[(0, s) for s in range(3600) if s not in heard])
    rng = np.random.default_rng(int(day.replace("-", "")))
    for block in ("log", "dir"):
        path = wide_path(block, station, day, folder / "wide")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, rng.integers(60, 120, (3600, BINS[block]), dtype=np.uint8))


def by_hand(bundle, folder, day, folds):
    """The rule written out, from the detections of cnn.py and tcn.py."""
    store = cnn.Store([(STATION, day)], "cpu", folder / "packs", ("log", "d", "dir"), folder / "wide")
    xs = []
    for name in RUNS:
        family, settings = SMALL[name[:3]]
        s = family.DEFAULTS | settings
        for k in folds:
            net = family.model_of(s)
            net.load_state_dict(torch.load(bundle / name / f"fold{k}.pt", weights_only=True))
            p = family.detections(net, store, [day], "cpu", s)["probability"].to_numpy(np.float64)
            xs.append(np.log(p / (1 - p)))
    x = np.mean(xs, axis=0)
    return np.array([1 / (1 + np.exp(-x[max(0, i - 29) : i + 1].mean())) for i in range(len(x))])


@pytest.mark.parametrize("fold", [0, 3])
def test_a_validation_day_is_answered_by_the_networks_that_did_not_train_on_it(bundle, tmp_path, fold):
    day = fold_days(load_split(), fold)[1][0]
    station_day(tmp_path, day, 5)
    d = FinalModel.load(bundle).detections([(STATION, day)], tmp_path / "packs", tmp_path / "wide")
    assert list(d.columns) == ["station", "t", "probability"] and len(d) == SCORED_S
    assert d["probability"].to_numpy() == pytest.approx(by_hand(bundle, tmp_path, day, [fold]), abs=1e-6)
    assert d["probability"].to_numpy() != pytest.approx(by_hand(bundle, tmp_path, day, [fold + 1]), abs=1e-3)


def test_a_new_day_is_answered_by_the_mean_of_the_five_folds(bundle, tmp_path):
    station_day(tmp_path, NEW_DAY, 5)
    d = FinalModel.load(bundle).detections([(STATION, NEW_DAY)], tmp_path / "packs", tmp_path / "wide")
    assert d["probability"].to_numpy() == pytest.approx(by_hand(bundle, tmp_path, NEW_DAY, range(5)), abs=1e-6)


def test_the_day_before_gives_its_context_but_is_not_answered(bundle, tmp_path):
    before = (date.fromisoformat(NEW_DAY) - timedelta(days=1)).isoformat()
    station_day(tmp_path, before, 23, first=3600 - HEARD_S)
    station_day(tmp_path, NEW_DAY, 0)
    d = FinalModel.load(bundle).detections([(STATION, NEW_DAY)], tmp_path / "packs", tmp_path / "wide")
    assert (d["t"] % 86_400).tolist() == list(range(HEARD_S))


def test_several_station_days_come_sorted_in_one_table(bundle, tmp_path):
    scored = fold_days(load_split(), 2)[1][0]
    asked = [("ACRAS2-8", scored), (STATION, NEW_DAY), (STATION, scored)]
    for s, d in asked:
        station_day(tmp_path, d, 7, s)
    model = FinalModel.load(bundle)
    d = model.detections(asked, tmp_path / "packs", tmp_path / "wide")
    assert len(d) == 3 * SCORED_S and d.equals(d.sort_values(["station", "t"], ignore_index=True))
    one = model.detections(asked[:1], tmp_path / "packs", tmp_path / "wide")
    assert d.merge(one, on=["station", "t"], suffixes=("", "_alone")).eval("probability == probability_alone").all()


# ------------------------------------------------------------------------------------------------- what it refuses


@pytest.mark.parametrize("day", json.loads((CONFIGS / "test_days.json").read_text(encoding="utf-8"))["test"])
def test_the_test_days_are_closed(bundle, tmp_path, day):
    with pytest.raises(ValueError, match=f"test days are closed.*{day}"):  # before looking for any file
        FinalModel.load(bundle).detections([(STATION, NEW_DAY), (STATION, day)], tmp_path, tmp_path)


def test_a_test_day_is_not_read_as_the_context_of_the_next_day(bundle, tmp_path):
    test_day = load_split()["test"][0]
    after = (date.fromisoformat(test_day) + timedelta(days=1)).isoformat()
    station_day(tmp_path, test_day, 23, first=3600 - HEARD_S)
    station_day(tmp_path, after, 0)
    d = FinalModel.load(bundle).detections([(STATION, after)], tmp_path / "packs", tmp_path / "wide")
    assert (d["t"] % 86_400).tolist() == list(range(29, HEARD_S))


def test_a_station_day_without_pack_is_an_error(bundle, tmp_path):
    with pytest.raises(FileNotFoundError, match=f"{STATION} {NEW_DAY}"):
        FinalModel.load(bundle).detections([(STATION, NEW_DAY)], tmp_path, tmp_path)


def test_it_warns_when_the_networks_have_learned_the_day(bundle, tmp_path, caplog):
    station_day(tmp_path, NEW_DAY, 5)
    (tmp_path / "packs" / cnn.EXTRA_DAYS_FILE).write_text(json.dumps([NEW_DAY]), encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        FinalModel.load(bundle).detections([(STATION, NEW_DAY)], tmp_path / "packs", tmp_path / "wide")
    assert "trained on" in caplog.text and NEW_DAY in caplog.text


# ----------------------------------------------------------------------------------------------- the shipped files


def test_the_shipped_weights_load_into_the_networks_of_their_settings():
    """load_state_dict refuses a missing, unknown or differently shaped block of weights."""
    model = FinalModel.load()
    assert [m.config["name"] for m in model.members] == list(RUNS)
    for m in model.members:
        metas = [
            json.loads((final_model.BUNDLE / m.config["name"] / f"cnn_meta_{k}.json").read_text(encoding="utf-8"))
            for k in range(5)
        ]
        assert all(meta["settings"] == metas[0]["settings"] for meta in metas)
        assert [f["fold"] for meta in metas for f in meta["folds"]] == list(range(5))
        assert len(m.networks) == 5
        firsts = []
        for net, meta in zip(m.networks, metas, strict=True):
            weights = list(net.parameters())
            assert sum(w.numel() for w in weights) == meta["weights"]
            assert all(torch.isfinite(w).all() for w in weights)
            firsts.append(weights[0])
        assert not any(torch.equal(firsts[0], other) for other in firsts[1:])  # five different networks


# ---------------------------------------------------------------------------------------------------- command line


@pytest.mark.parametrize("name", ["out.parquet", "out.csv"])
def test_detect_writes_the_probabilities(monkeypatch, tmp_path, name):
    asked = []

    class Fake:
        def detections(self, station_days):
            asked.extend(station_days)
            return table([1, 2], [0.25, 0.5])

    monkeypatch.setattr(FinalModel, "load", lambda: Fake())
    cli.main(["detect", f"{STATION}/{NEW_DAY}", "ACRAS2-8/2026-11-04", "--out", str(tmp_path / name)])
    read = pd.read_parquet if name.endswith("parquet") else pd.read_csv
    d = read(tmp_path / name)
    assert asked == [(STATION, NEW_DAY), ("ACRAS2-8", "2026-11-04")]
    assert d["station"].tolist() == [STATION] * 2 and d["probability"].tolist() == [0.25, 0.5]


@pytest.mark.parametrize("bad", [["2026-11-03"], [f"{STATION}/yesterday"], ["ACRAS9/2026-11-03"]])
def test_detect_refuses_what_is_not_a_station_day(tmp_path, bad):
    with pytest.raises(SystemExit):
        cli.main(["detect", *bad, "--out", str(tmp_path / "out.csv")])
