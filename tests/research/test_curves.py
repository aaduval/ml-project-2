"""Detection rate against false alarms per day (spec 8.1): the curve, its operating point, the CLI."""

import shutil

import numpy as np
import pandas as pd
import pytest
from conftest import tiny_cfg
from stage0_data import T8, row, seg

from acras.config import CFG
from acras.labels import HOUR_S
from acras.research import curves, stage0
from acras.research.paired import FoldSplit
from acras.research.run import EXPERIMENTS, run_experiment


@pytest.fixture(scope="module")
def study(_tiny_study_root, tmp_path_factory):
    """tiny_study with an x0_hgb cache (fold 0, val and test)."""
    root = tmp_path_factory.mktemp("curves")
    shutil.copytree(_tiny_study_root, root, dirs_exist_ok=True)
    cfg = tiny_cfg(root)
    run_experiment("x0_hgb", EXPERIMENTS["x0_hgb"], cfg, folds=[0], seal=False, allow_dirty=True)
    return cfg


def _splits(cfg, split: str = "val") -> list[FoldSplit]:
    folds = stage0.load_folds(cfg.results_dir() / "research", ["x0_hgb"], None, split,
                              stage0._Truths(cfg))
    return [f.split() for f in folds["x0_hgb"]]


def _perfect(n_pass: int, start: int = T8) -> FoldSplit:
    """600 s scored 1 inside each of n_pass core PROP passes (100 s apart), 0 elsewhere: the
    passes hold most seconds, so every candidate is 1."""
    scores = np.zeros(600)
    rows = []
    for i in range(n_pass):
        cpa = 50 + 100 * i
        scores[cpa - 30: cpa + 31] = 1
        rows.append(row(f"p{start}{i}", "PROP", start + cpa))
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
    assert c["hours"].iloc[0] == pytest.approx(1200 / HOUR_S)


def test_cli_writes_csv_and_png_and_seals_test(study, tmp_path):
    assert curves.main(["--runs", "x0_hgb", "--out", str(tmp_path)], study) == 0
    assert (tmp_path / "det_val.csv").exists() and (tmp_path / "det_val.png").exists()
    t = pd.read_csv(tmp_path / "det_val.csv")
    assert set(t["run"]) == {"x0_hgb"}
    assert list(t.loc[t["point"] == "curve", "target_fa_day"]) == list(curves.LEVELS)
    assert (t["point"] == "operating").sum() == 1
    assert {"code_version", "data_fp"} <= set(t.columns)
    with pytest.raises(PermissionError, match="sealed"):
        curves.main(["--runs", "x0_hgb", "--split", "test", "--out", str(tmp_path)], study)
    assert not list(tmp_path.glob("det_test*"))
    assert curves.main(["--runs", "x0_hgb", "--split", "test", "--unseal", "--out",
                        str(tmp_path)], study) == 0
    assert (tmp_path / "det_test.csv").exists() and (tmp_path / "det_test.png").exists()
