"""Detection rate against false alarms per day (spec 8.1): the curve, its operating point, the CLI."""

import shutil

import numpy as np
import pandas as pd
import pytest
from conftest import tiny_cfg
from stage0_data import T8, row, seg

from acras_v1.config import CFG
from acras_v1.labels import HOUR_S
from acras_v1.research import curves, run, stage0
from acras_v1.research.paired import FoldSplit
from acras_v1.research.run import EXPERIMENTS, run_experiment

CLEAN = "c" * 40
DIRTY_OK: list[bool] = []  # allow_dirty of each curves.code_version call


@pytest.fixture(scope="module", autouse=True)
def _pinned_code():
    def pinned(allow_dirty=False, repo=None):
        DIRTY_OK.append(allow_dirty)
        return CLEAN

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(run, "code_version", lambda allow_dirty=False, repo=None: CLEAN)
        mp.setattr(curves, "code_version", pinned)
        yield


@pytest.fixture(scope="module")
def study(_tiny_study_root, tmp_path_factory):
    """tiny_study with an x0_hgb cache (fold 0, val and test)."""
    root = tmp_path_factory.mktemp("curves")
    shutil.copytree(_tiny_study_root, root, dirs_exist_ok=True)
    cfg = tiny_cfg(root)
    run_experiment("x0_hgb", EXPERIMENTS["x0_hgb"], cfg, folds=[0], seal=False)
    return cfg


def _splits(cfg, split: str = "val") -> list[FoldSplit]:
    folds = stage0.load_folds(cfg.results_dir() / "research", ["x0_hgb"], None, split,
                              stage0._Truths(cfg))
    return [f.split() for f in folds["x0_hgb"]]


def _perfect(n_pass: int, start: int = T8) -> FoldSplit:
    """100 s per core PROP pass (cpa 50, 150, ...; arrival = core = cpa +- 30), scored 1 on its
    61 core seconds and with noise under 0.9 elsewhere. Match intervals are cpa +- 40, so the 19 s
    between passes and the first 10 s and last 9 s lie outside all of them: a threshold reaching
    the noise there gives false alarms. Ones are 61 % of the seconds, so every candidate is 1."""
    scores = np.random.default_rng(n_pass).uniform(0, 0.9, 100 * n_pass)
    rows = []
    for i in range(n_pass):
        cpa = 50 + 100 * i
        scores[cpa - 30: cpa + 31] = 1
        rows.append(row(f"p{start}{i}", "PROP", start + cpa, half=30))
    s = [seg(scores, start)]
    truth = pd.DataFrame(rows)
    return FoldSplit(s, truth, s, truth)


def _noisy() -> FoldSplit:
    """One hour: noise under 0.5, one core PROP pass scored 1 and two 5 s alarms scored 1 well
    outside it. Every candidate fires both alarms: never under 2 per hour, 48 per day."""
    scores = np.random.default_rng(0).uniform(0, 0.5, HOUR_S)
    scores[1800 - 30: 1800 + 31] = 1
    scores[300:305] = scores[3300:3305] = 1
    s = [seg(scores)]
    truth = pd.DataFrame([row("p0", "PROP", T8 + 1800)])
    return FoldSplit(s, truth, s, truth)


def _merging() -> FoldSplit:
    """600 s (one alarm = 144 per day), background 0. Core PROP pass A (cpa 100, match 60-140)
    scored 1 on 95-105 and 0.6 on 106-140; three 5 s alarms scored 0.9 from 141, 11 s apart,
    bridged by 0.6; core PROP pass B (cpa 400) scored 0.6 on its core. Above 0.6 the alarms are
    three events (432 per day, B missed); at 0.6 and under they merge with A into one matched
    event with one leftover piece (144 per day) and B is hit."""
    scores = np.zeros(600)
    scores[95:106] = 1
    scores[106:168] = 0.6
    for a in (141, 152, 163):
        scores[a: a + 5] = 0.9
    scores[370:431] = 0.6
    s = [seg(scores)]
    truth = pd.DataFrame([row("pa", "PROP", T8 + 100, half=30), row("pb", "PROP", T8 + 400,
                                                                        half=30)])
    return FoldSplit(s, truth, s, truth)


def test_pick_stops_where_false_alarms_first_exceed_the_level():
    """R51: scanning high to low, the last candidate before FA per day first exceeds the level
    (R45's rule), not a lower one where merged alarms bring the count back under it."""
    fs = _merging()
    rows = curves._fold_rows(fs, CFG, None, 45)
    assert [r["n_fa"] for r in rows if r["n_core_hit"] == 2][-1] == 1  # merged: 144 per day
    c = curves.detection_curve([fs], CFG, None).set_index("target_fa_day")
    assert c["reached"].all()
    for level in (1, 100, 200):  # 432 per day just under the top candidate stops the scan
        assert c.loc[level, "n_fa"] == 0 and c.loc[level, "recall_core"] == 50
    assert c.loc[500, "recall_core"] == 100 and c.loc[500, "fa_day"] <= 500


def test_curve_is_monotone_and_within_levels(study):
    c = curves.detection_curve(_splits(study), study, None)
    assert list(c.columns) == ["target_fa_day", "fa_day", "recall_core", "n_core", "n_core_hit",
                               "n_fa", "hours", "reached"]
    assert list(c["target_fa_day"]) == list(curves.LEVELS)
    assert c["recall_core"].is_monotonic_increasing
    assert c["n_core"].nunique() == 1 and c["n_core"].iloc[0] > 0
    r = c[c["reached"]]
    assert len(r) and (r["fa_day"] <= r["target_fa_day"] + 1e-9).all()
    np.testing.assert_allclose(c["fa_day"], c["n_fa"] / c["hours"] * 24)
    np.testing.assert_allclose(c["recall_core"], 100 * c["n_core_hit"] / c["n_core"])


def test_operating_point_is_the_threshold_rules_readout(study):
    """Each fold's threshold is threshold_for_far's on its val days (R45), read on its readout
    segments, then pooled: stage0.readout's counts."""
    for split in ("val", "test"):
        splits = _splits(study, split)
        p = curves.operating_point(splits, study, None)
        want = [stage0.readout(fs, study, None, 0, 0) for fs in splits]
        n_fa, hours = sum(w["n_fa"] for w in want), sum(w["hours"] for w in want)
        hit, n = sum(w["n_core_hit"] for w in want), sum(w["n_core"] for w in want)
        assert p["fa_day"] == pytest.approx(n_fa / hours * 24)
        assert p["recall_core"] == pytest.approx(100 * hit / n)


def test_unreachable_level_is_flagged():
    c = curves.detection_curve([_perfect(6), _noisy()], CFG, None).set_index("target_fa_day")
    # the noisy fold never gets under 48 FA/day: levels up to 20 are not reached, even though
    # the perfect fold reaches them all
    assert list(c["reached"]) == [False] * 5 + [True] * 5
    # an unreached level is read at the noisy fold's highest candidate, at its own rate
    hours = 600 / HOUR_S + 1
    assert c.loc[1, "n_fa"] == 2 and c.loc[1, "hours"] == pytest.approx(hours)
    assert c.loc[1, "fa_day"] == pytest.approx(2 / hours * 24) and c.loc[1, "fa_day"] > 1
    assert c.loc[1, "recall_core"] == 100 and c.loc[1, "n_core"] == 7
    r = c[c["reached"]]
    assert (r["fa_day"] <= r.index + 1e-9).all()


def test_perfect_scores_give_full_recall_without_alarms():
    c = curves.detection_curve([_perfect(6), _perfect(4, T8 + HOUR_S)], CFG, None)
    assert (c["recall_core"] == 100).all() and (c["n_fa"] == 0).all()
    assert (c["n_core"] == 10).all() and (c["n_core_hit"] == 10).all()
    assert (c["fa_day"] == 0).all() and c["reached"].all()
    assert c["hours"].iloc[0] == pytest.approx(1000 / HOUR_S)


def test_plot_draws_lines_at_measured_rates(tmp_path):
    c = pd.DataFrame({"fa_day": [3.0, 8.0, 40.0], "recall_core": [50.0, 60.0, 70.0],
                      "reached": [True, True, False]})
    point = {"fa_day": 6.0, "recall_core": 55.0}
    fig = curves.plot_curves({"r": c}, {"r": point}, tmp_path / "f.png")
    line, x = fig.axes[0].lines
    assert list(line.get_xdata()) == [3.0, 8.0] and list(x.get_xdata()) == [6.0]
    assert fig.axes[0].get_xlim() == pytest.approx((1, 1000))


def test_cli_writes_csv_and_png_and_seals_test(study, tmp_path):
    assert curves.main(["--runs", "x0_hgb", "--out", str(tmp_path)], study) == 0
    assert (tmp_path / "det_val.csv").exists() and (tmp_path / "det_val.png").exists()
    t = pd.read_csv(tmp_path / "det_val.csv")
    assert set(t["run"]) == {"x0_hgb"}
    assert list(t.loc[t["point"] == "curve", "target_fa_day"]) == list(curves.LEVELS)
    assert (t["point"] == "operating").sum() == 1
    assert {"code_version", "data_fp"} <= set(t.columns) and (t["code_version"] == CLEAN).all()
    assert DIRTY_OK[-1] is False
    with pytest.raises(PermissionError, match="sealed"):
        curves.main(["--runs", "x0_hgb", "--split", "test", "--out", str(tmp_path)], study)
    assert not list(tmp_path.glob("det_test*"))
    assert curves.main(["--runs", "x0_hgb", "--split", "test", "--unseal", "--out",
                        str(tmp_path), "--allow-dirty-src"], study) == 0
    assert DIRTY_OK[-1] is True
    assert (tmp_path / "det_test.csv").exists() and (tmp_path / "det_test.png").exists()
