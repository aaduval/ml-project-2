"""Scoring, comparing and recording runs, on scenes whose answers are known by hand."""

from __future__ import annotations

import pickle
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from acras_v2.config import CONFIGS
from acras_v2.evaluation import OPERATING_POINTS, day_counts, evaluate_tables
from acras_v2.models.training import SPLITS, fold_days, load_split
from acras_v2.plots import detection_curves
from acras_v2.research import runs
from acras_v2.research.errors import passages_at
from acras_v2.research.runs import (
    Comparison,
    compare,
    compare_seeds,
    detection_curve,
    load_config,
    of_station,
    recalls,
    record,
    score,
    split_name,
    station_scores,
)
from v2.test_evaluation import OTHER, STATION, N, P, Scene, seq

DAYS = ("2026-01-10", "2026-01-20", "2026-01-30")


def fold(passage_probs, alarm_probs=(), days=DAYS, engine=None):
    """Every day, at both stations: one 20 s passage per value of passage_probs, then one 5 s alarm per value of
    alarm_probs, all 200 s apart. Background probability 0.01."""
    s = Scene()
    for day in days:
        for st in (STATION, OTHER):
            labels, probs, spans = [], [], []
            for p in passage_probs:
                spans.append((len(labels) + 200, len(labels) + 219))
                labels += [N] * 200 + [P] * 20
                probs += [0.01] * 200 + [p] * 20
            for a in alarm_probs:
                labels += [N] * 205
                probs += [0.01] * 200 + [a] * 5
            labels += [N] * 200
            probs += [0.01] * 200
            s.add(labels, probs, station=st, day=day)
            for a, b in spans:
                s.passage(a, b, station=st, day=day)
    det, lab, pas = s.tables()
    return day_counts(det, lab, pas)


def test_day_counts_agree_with_the_evaluation():
    s = Scene()
    s.add(seq((N, 100), (P, 20), (N, 300)), seq((0.1, 100), (0.8, 20), (0.1, 100), (0.6, 5), (0.1, 195)))
    s.passage(100, 119)
    det, lab, pas = s.tables()
    c = day_counts(det, lab, pas)
    r = evaluate_tables(det, lab, pas, threshold=0.5)
    i = np.searchsorted(c.thresholds, 0.5)
    assert c.false_alarms[0, 0, i] == r.n_false_alarms == 1
    assert c.detected()[1][0, i] == r.passage_recall * r.n_passages == 1
    assert c.average_precision == pytest.approx(r.average_precision)


def test_score_uses_the_threshold_that_respects_the_rate():
    # passages at 0.9 and 0.5, three alarms at 0.7: above 0.7 half the passages and no alarm, below it everything and 3
    c = [fold((0.9, 0.5), (0.7, 0.7, 0.7))]
    np.testing.assert_allclose(recalls(c, (1, 2, 3, 5)), [0.5, 0.5, 1, 1])
    assert score(c) == pytest.approx(np.mean([0.5, 0.5, 1, 1, 1]))  # at 1, 2, 5, 10, 20


def test_each_fold_has_its_own_threshold_and_passages_are_pooled():
    a, b = fold((0.9, 0.8)), fold((0.3,), (0.2,) * 4)  # b speaks lower: one common threshold would miss it
    assert recalls([a, b], (1,))[0] == 1
    c = fold((0.2,), (0.3,) * 4)  # its only passage is hidden below 4 alarms
    assert recalls([a, c], (1,))[0] == pytest.approx(2 / 3)


def test_groups():
    c = [fold((0.9, 0.5), (0.7,) * 3)]
    assert recalls(c, (1,), lambda p: (p["station"] == STATION).to_numpy())[0] == 0.5
    assert np.isnan(recalls(c, (1,), lambda p: (p["engine"] == "electric").to_numpy())[0])


def test_compare_finds_a_clear_gain_and_no_gain_against_itself():
    weak = [fold((0.9, 0.5), (0.7,) * 25) for _ in range(5)]
    strong = [fold((0.9, 0.8), (0.7,) * 25) for _ in range(5)]
    c = compare(strong, weak, draws=200)
    assert c.difference == pytest.approx(0.5) and c.low == pytest.approx(0.5) and c.folds_better == 5
    assert c.stations == pytest.approx({STATION: 0.5, OTHER: 0.5}) and c.verdict == "yes"
    same = compare(weak, weak, draws=200)
    assert (same.difference, same.low, same.high, same.folds_better) == (0, 0, 0, 0)
    assert same.verdict == "no"


def test_several_seeds_are_compared_on_their_mean():
    weak = [fold((0.9, 0.5), (0.7,) * 25) for _ in range(5)]
    strong = [fold((0.9, 0.8), (0.7,) * 25) for _ in range(5)]
    c = compare_seeds([strong, weak], [weak, weak], draws=200)  # +0.5 with one seed, 0 with the other
    assert c.difference == pytest.approx(0.25) and c.low == pytest.approx(0.25) and c.folds_better == 5
    assert c.stations == pytest.approx({STATION: 0.25, OTHER: 0.25})
    assert compare_seeds([strong], [weak], draws=200) == compare(strong, weak, draws=200)


def test_keep_rule():
    both = {STATION: 0.05, OTHER: 0.05}
    assert Comparison(0.05, 0.01, 0.09, 4, 5, both).verdict == "yes"
    assert Comparison(0.015, 0.01, 0.02, 4, 5, both).verdict == "second seed"
    assert Comparison(0.015, 0.01, 0.02, 4, 5, both, n_seeds=2).verdict == "yes"  # the second seed has spoken
    assert Comparison(0.05, -0.001, 0.09, 5, 5, both).verdict == "no"  # the interval contains zero
    assert Comparison(0.05, 0.01, 0.09, 3, 5, both).verdict == "no"
    assert Comparison(0.05, 0.01, 0.09, 5, 5, {STATION: 0.10, OTHER: -0.031}).verdict == "no"
    assert Comparison(0.05, 0.01, 0.09, 5, 5, {STATION: 0.10, OTHER: -0.029}).verdict == "yes"


def test_the_score_of_a_station_uses_its_own_passages_and_false_alarms():
    s = Scene()
    for day in DAYS:  # the passage is at 0.5 at both stations; only the other one has 25 alarms at 0.7
        for st, alarms in ((STATION, 0), (OTHER, 25)):
            s.add(seq((N, 200), (P, 20), (N, 200)), seq((0.01, 200), (0.5, 20), (0.01, 200)), station=st, day=day)
            s.passage(200, 219, station=st, day=day)
            for i in range(alarms):
                s.add(seq((N, 205)), seq((0.01, 200), (0.7, 5)), start=420 + 205 * i, station=st, day=day)
    c = [day_counts(*s.tables())]
    assert station_scores(c) == {STATION: 1.0, OTHER: 0.0}
    assert 0 < score(c) < 1  # one threshold for both: 12.5 false alarms per station-day, so only the rate 20 allows it
    assert len(of_station(c, OTHER)[0].passages) == len(DAYS)


def test_the_split_of_a_run_is_found_from_its_days():
    c = fold((0.9,))
    for name in SPLITS:
        days = [fold_days(load_split(name), k)[1] for k in range(5)]
        assert split_name([replace(c, days=np.array(d)) for d in days]) == name
    assert split_name([c] * 5) == ""


def test_a_gain_on_three_folds_is_not_kept():
    weak = [fold((0.9, 0.5), (0.7,) * 25) for _ in range(5)]
    mixed = [fold((0.9, 0.8), (0.7,) * 25) for _ in range(3)] + weak[:2]
    c = compare(mixed, weak, draws=200)
    assert c.difference > 0.2 and c.folds_better == 3 and c.verdict == "no"


def test_compare_refuses_other_days():
    with pytest.raises(ValueError, match="same days"):
        compare([fold((0.9,))], [fold((0.9,), days=DAYS[:2])])


def test_curve_stops_at_the_highest_rate_the_detector_reaches():
    c = [fold((0.9, 0.5), (0.7,) * 8)]
    curve = detection_curve(c)
    assert curve["false_alarms_per_day"].iloc[-1] == pytest.approx(8)
    assert curve["pct_passages_detected"].is_monotonic_increasing and curve["pct_passages_detected"].iloc[-1] == 100


CONFIG = """
name = "{name}"
question = "Does it work?"
parent = "{parent}"
change = "first run"
model = "test"
seed = 0
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "code_version", lambda: "abc1234")
    monkeypatch.setattr(runs, "data_version", lambda: "0f-00000000")

    def config(name, parent=""):
        (tmp_path / f"{name}.toml").write_text(CONFIG.format(name=name, parent=parent), encoding="utf-8")
        return load_config(tmp_path / f"{name}.toml")

    return tmp_path, config


def test_record_writes_one_line_per_run(project):
    root, config = project
    weak = [fold((0.9, 0.5), (0.7,) * 25) for _ in range(5)]
    strong = [fold((0.9, 0.8), (0.7,) * 25) for _ in range(5)]
    record(config("base"), weak, 60, root / "runs.csv", root / "counts")
    record(config("better", "base"), strong, 90, root / "runs.csv", root / "counts")
    t = pd.read_csv(root / "runs.csv")
    assert t["name"].tolist() == ["base", "better"] and t["minutes"].tolist() == [1.0, 1.5]
    assert t["folds_better"].tolist()[1] == "5/5" and t["vs_parent"].tolist()[1] == pytest.approx(0.5)
    assert {f"recall_{r:g}fa" for r in OPERATING_POINTS} <= set(t.columns)
    assert t["recall_piston"].tolist() == [0.5, 1.0]
    assert t["keep_rule"].fillna("").tolist() == ["", "yes"]
    assert t[f"vs_parent_{OTHER}"].tolist()[1] == pytest.approx(0.5) and t[f"score_{OTHER}"].tolist() == [0.5, 1.0]
    with pytest.raises(ValueError, match="already in"):
        record(config("base"), weak, 60, root / "runs.csv", root / "counts")
    calibration = {"brier": 0.0096, "brier_skill": 0.35}
    record(config("calibrated", "base"), strong, 30, root / "runs.csv", root / "counts", calibration=calibration)
    t = pd.read_csv(root / "runs.csv")
    assert t["brier"].tolist()[2] == 0.0096 and t["brier"].isna().tolist()[:2] == [True, True]
    assert t.columns[-1] == "verdict" and t["name"].tolist()[2] == "calibrated"


def test_config_must_say_what_it_asks(tmp_path):
    (tmp_path / "x.toml").write_text('name = "x"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="question"):
        load_config(tmp_path / "x.toml")


def test_curves_figure(tmp_path):
    curves = {f"run {i}": detection_curve([fold((0.9, 0.5 + i / 10), (0.7,) * 8)]) for i in range(3)}
    detection_curves({"one": curves, "two": curves}, tmp_path / "c.png", highlight=["run 2", "run 0"])
    assert (tmp_path / "c.png").stat().st_size > 10_000
    with pytest.raises(ValueError, match="at most"):
        detection_curves({"one": dict.fromkeys(map(str, range(9)), curves["run 0"])}, tmp_path / "d.png")


def test_each_fold_marks_its_detected_passages_with_its_own_threshold():
    counts = [fold((0.9, 0.5), (0.7,) * 3), fold((0.3, 0.1), (0.2,) * 3)]
    p = passages_at(counts, 1)
    assert p.groupby("fold")["detected"].mean().tolist() == [0.5, 0.5]
    assert passages_at(counts, 5)["detected"].all()


def test_counts_saved_under_the_old_package_name_are_still_read(tmp_path):
    counts = [fold((0.9, 0.5), (0.7,))]
    old = pickle.dumps(counts, protocol=2).replace(b"cacras_v2.", b"cacras_detector.")
    assert b"cacras_detector.evaluation" in old
    (tmp_path / "old.pkl").write_bytes(old)
    assert score(runs.load_counts("old", tmp_path)) == score(counts)


def test_a_run_of_the_repository_is_found_by_its_name():
    assert load_config("tcn_big64") == load_config(CONFIGS / "runs" / "tcn_big64.toml")
    assert load_config("tcn_big64")["name"] == "tcn_big64"
