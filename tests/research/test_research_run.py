import shutil
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from conftest import tiny_cfg
from helpers import MeanModel

from acras.config import Config
from acras.evaluate import TRUTH_COLS, events_from_scores, match_events, summarize
from acras.models.cv import run_cv
from acras.research import run
from acras.research.run import EXPERIMENTS, load_scores, match_confusion, run_experiment

FOLD = "0"
CONFUSION = ["n_match_PROP", "n_match_JET", "n_match_HELI", "n_match_false_alarm",
             "n_match_untracked"]


class FakeTyped(MeanModel):
    """Three heads that all score as MeanModel: views, not scores, set their thresholds apart."""

    classes = ("PROP", "JET", "HELI")

    def predict_proba_all(self, x) -> np.ndarray:
        return np.repeat(self.predict_proba(x)[:, None], 3, axis=1)


@dataclass(frozen=True)
class Runs:
    cfg: Config
    cv: pd.DataFrame  # run_cv("baseline")
    hgb: pd.DataFrame  # the x0_hgb experiment
    typed: pd.DataFrame  # FakeTyped


@pytest.fixture(scope="module")
def runs(_tiny_study_root, tmp_path_factory) -> Runs:
    root = tmp_path_factory.mktemp("research_run")
    shutil.copytree(_tiny_study_root, root, dirs_exist_ok=True)
    cfg = tiny_cfg(root)
    return Runs(cfg, run_cv("baseline", cfg, folds=[0]),
                run_experiment("hgb", EXPERIMENTS["x0_hgb"], cfg, folds=[0]),
                run_experiment("typed", lambda c: FakeTyped(), cfg, folds=[0]))


def rows(df: pd.DataFrame, head: str) -> pd.DataFrame:
    return df[df["head"] == head].drop(columns="head").set_index("fold")


def test_prop_head_reproduces_run_cv_exactly(runs):
    prop = rows(runs.hgb, "PROP")
    cv = runs.cv.set_index("fold")
    assert list(prop.index) == [FOLD, "mean", "std", "pooled"]
    assert prop.loc[FOLD, "n_core_passes"] > 0
    pd.testing.assert_frame_equal(prop[cv.columns], cv, check_dtype=False)
    assert set(runs.hgb["head"]) == {"PROP"}  # a binary model has one head


def test_results_land_under_results_research(runs):
    out = runs.cfg.results_dir() / "research"
    written = pd.read_csv(out / "hgb.csv", dtype={"fold": str})
    assert len(written) == len(runs.hgb) and list(written.columns[:2]) == ["head", "fold"]
    assert (out / "hgb" / "fold0" / "test_scores.parquet").exists()


def test_cached_scores_and_truth_rebuild_the_fold_row(runs):
    cfg, fold = runs.cfg, runs.cfg.results_dir() / "research" / "typed" / "fold0"
    segs = load_scores(fold / "test_scores.parquet")
    assert list(segs) == ["PROP", "JET", "HELI"]
    for head in segs:
        truth = pd.read_parquet(fold / f"test_truth_{head}.parquet")
        assert list(truth.columns) == TRUTH_COLS
        row = rows(runs.typed, head).loc[FOLD]
        events = [e for s in segs[head] for e in events_from_scores(s, row["threshold"], cfg)]
        got = summarize(match_events(events, truth, segs[head], cfg), truth, segs[head], cfg)
        for k in ("n_core_passes", "n_core_hit", "n_false_alarm", "n_wrong_type", "scored_hours"):
            assert got[k] == pytest.approx(row[k]), (head, k)


def test_every_head_is_scored_from_one_pass_over_the_sound(runs):
    fold = runs.cfg.results_dir() / "research" / "typed" / "fold0"
    for split in ("val", "test"):
        df = pd.read_parquet(fold / f"{split}_scores.parquet")
        assert df["PROP"].notna().any()
        for head in ("JET", "HELI"):  # FakeTyped's heads are equal, so aligned columns are too
            assert np.array_equal(df[head].to_numpy(), df["PROP"].to_numpy(), equal_nan=True)


def test_typed_heads_are_scored_in_their_own_truth_view(runs):
    prop, jet = rows(runs.typed, "PROP").loc[FOLD], rows(runs.typed, "JET").loc[FOLD]
    assert prop["n_core_passes"] > 0 and jet["n_core_passes"] == 0  # tiny_study flies props only
    # same scores, but the JET view counts the props' tones as cross-triggers
    assert jet["threshold"] > prop["threshold"]
    assert set(runs.typed["head"]) == {"PROP", "JET", "HELI"}


@pytest.mark.parametrize("head", ["PROP", "JET", "HELI"])
def test_confusion_refines_the_outcomes(runs, head):
    r = rows(runs.typed, head).loc[[FOLD, "pooled"]]
    others = [f"n_match_{c}" for c in ("PROP", "JET", "HELI") if c != head]
    assert (r[f"n_match_{head}"] == r["n_hit"] + r["n_hit_at_range"]).all()
    assert (r[others].sum(axis=1) == r["n_wrong_type"]).all()
    assert (r["n_match_false_alarm"] == r["n_false_alarm"]).all()
    assert (r["n_match_untracked"] == r["n_untracked"]).all()


def test_match_confusion_names_the_class_each_row_matched():
    # the JET head's view: the original PROP pass "a" is labelled JET, the JET pass "b" PROP
    truth = pd.DataFrame({"pass_id": ["a", "b", "c"], "cls": ["JET", "PROP", "HELI"]})
    matched = pd.DataFrame({
        "pass_id": ["b", "a", "c", "c", None, None],
        "outcome": ["hit", "wrong_type", "wrong_type", "wrong_type", "false_alarm", "untracked"],
    })
    assert match_confusion(matched, truth, "JET") == dict(zip(CONFUSION, [1, 1, 2, 1, 1],
                                                              strict=True))


def test_cli_names_the_run_and_parses_folds(monkeypatch):
    calls: list[tuple] = []
    monkeypatch.setattr(run, "run_experiment", lambda *a: calls.append(a))  # never real data
    assert run.main(["--exp", "x0_cnn", "--folds", "0,2", "--folds", "4", "--seed", "1"]) == 0
    name, make, cfg, folds = calls[0]
    assert name == "x0_cnn_seed1" and folds == [0, 2, 4] and cfg.seed == 1
    assert make is EXPERIMENTS["x0_cnn"]
    with pytest.raises(SystemExit):
        run.main(["--exp", "nope"])
