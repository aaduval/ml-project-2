import json
import shutil
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd
import pytest
from conftest import tiny_cfg
from helpers import MeanModel, random_windows

from acras.config import Config
from acras.dataset import build_dataset
from acras.evaluate import TRUTH_COLS, events_from_scores, match_events, summarize
from acras.labels import build_labels
from acras.models.cv import run_cv
from acras.research import run
from acras.research.provenance import data_fingerprint
from acras.research.run import EXPERIMENTS, load_scores, match_confusion, run_experiment
from acras.research.targets import presence_dir

FOLD = "0"
CONFUSION = ["n_match_PROP", "n_match_JET", "n_match_HELI", "n_match_false_alarm",
             "n_match_untracked"]
PROV = ["git_sha", "data_fp", "settings"]


class FourClass(MeanModel):
    """Class-specific scores with NONE in column 0: NONE 1 - s, PROP s, JET s / 2, HELI s / 4,
    s being MeanModel's score. The halvings are exact in float32, so JET and HELI heads see
    the PROP scores scaled, and a head reading the wrong column shows."""

    classes = ("NONE", "PROP", "JET", "HELI")

    def predict_proba_all(self, x) -> np.ndarray:
        s = super().predict_proba(x)
        return np.stack([1 - s, s, s / 2, s / 4], axis=1)

    def predict_proba(self, x) -> np.ndarray:
        raise AssertionError("the runner must read P(PROP) through predict_proba_all")


@dataclass(frozen=True)
class Runs:
    cfg: Config
    cv: pd.DataFrame  # run_cv("baseline")
    hgb: pd.DataFrame  # the x0_hgb experiment
    typed: pd.DataFrame  # FourClass


@pytest.fixture(scope="module")
def runs(_tiny_study_root, tmp_path_factory) -> Runs:
    root = tmp_path_factory.mktemp("research_run")
    shutil.copytree(_tiny_study_root, root, dirs_exist_ok=True)
    cfg = tiny_cfg(root)
    return Runs(cfg, run_cv("baseline", cfg, folds=[0]),
                run_experiment("hgb", EXPERIMENTS["x0_hgb"], cfg, folds=[0]),
                run_experiment("typed", lambda c: FourClass(), cfg, folds=[0]))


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


def test_rows_and_fold_cache_carry_the_provenance(runs):
    fold = runs.cfg.results_dir() / "research" / "typed" / "fold0"
    meta = json.loads((fold / "provenance.json").read_text())
    assert meta["fold"] == 0 and meta["data_fp"] == data_fingerprint(runs.cfg)
    assert meta["git_sha"] and meta["settings"] == {}
    for df in (runs.hgb, runs.typed):
        assert (df[PROV[:2]] == [meta["git_sha"], meta["data_fp"]]).all(axis=None)
    assert (runs.typed["settings"] == "{}").all()


def test_table_refuses_to_merge_rows_of_other_provenance(runs, tmp_path):
    written = runs.cfg.results_dir() / "research" / "hgb.csv"
    row = pd.read_csv(written, dtype=dict.fromkeys(["fold", *PROV], str)).iloc[0].to_dict()
    for change in ({"data_fp": "0" * 16}, {"git_sha": "f" * 40}, {"settings": '{"a": 1}'}):
        path = tmp_path / "t.csv"
        shutil.copy(written, path)
        with pytest.raises(ValueError, match="refusing to merge"):
            run._table(path, [{**row, **change, "fold": "1"}])
    old_format = tmp_path / "old.csv"  # a table written before rows carried provenance
    pd.read_csv(written).drop(columns=PROV).to_csv(old_format, index=False)
    with pytest.raises(ValueError, match="refusing to merge"):
        run._table(old_format, [{**row, "fold": "1"}])
    assert len(run._table(path, [{**row, "fold": "1"}])) == 5  # same provenance: merged


def test_a_fold_fails_if_the_data_changes_while_it_runs(tiny_study, monkeypatch):
    stamps = iter(["a" * 16, "b" * 16])
    monkeypatch.setattr(run, "data_fingerprint", lambda cfg: next(stamps))
    with pytest.raises(RuntimeError, match="changed while it ran"):
        run_experiment("hgb", EXPERIMENTS["x0_hgb"], tiny_study, folds=[0])
    assert not (tiny_study.results_dir() / "research" / "hgb.csv").exists()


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


def test_heads_pick_the_prop_column_by_class_not_position():
    heads = run._Heads(FourClass())
    x = random_windows(6)
    assert heads.heads == ("PROP", "JET", "HELI")
    assert np.array_equal(heads.predict_proba(x), MeanModel().predict_proba(x))
    assert np.array_equal(heads.seen[0], FourClass().predict_proba_all(x))


def test_every_head_caches_its_own_column_from_one_pass(runs):
    fold = runs.cfg.results_dir() / "research" / "typed" / "fold0"
    hgb = runs.cfg.results_dir() / "research" / "hgb" / "fold0"
    for split in ("val", "test"):
        df = pd.read_parquet(fold / f"{split}_scores.parquet")
        prop = df["PROP"].to_numpy()
        assert np.isfinite(prop).any() and (prop[np.isfinite(prop)] > 0.5).any()
        assert np.array_equal(df["JET"].to_numpy() * 2, prop, equal_nan=True)
        assert np.array_equal(df["HELI"].to_numpy() * 4, prop, equal_nan=True)
        # the same seconds as the binary run, scored once per slot
        ref = pd.read_parquet(hgb / f"{split}_scores.parquet")
        assert np.array_equal(df[["seg", "ts"]].to_numpy(), ref[["seg", "ts"]].to_numpy())


def test_typed_heads_are_scored_in_their_own_truth_view(runs):
    prop, jet = rows(runs.typed, "PROP").loc[FOLD], rows(runs.typed, "JET").loc[FOLD]
    assert prop["n_core_passes"] > 0 and jet["n_core_passes"] == 0  # tiny_study flies props only
    # JET scores are the PROP scores halved, but the JET view counts the props' tones as
    # cross-triggers, so its threshold sits higher on the PROP scale
    assert jet["threshold"] * 2 > prop["threshold"]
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


@pytest.fixture(scope="module")
def geo_cfg(_tiny_study_root, tmp_path_factory) -> Config:
    """tiny_study relabelled by `build_labels` from its own tracks and passes, and its windows
    rebuilt: tiny_study's hand-written labels do not follow its tracks, so the typed targets
    would refuse them."""
    root = tmp_path_factory.mktemp("research_geo")
    shutil.copytree(_tiny_study_root, root, dirs_exist_ok=True)
    cfg = tiny_cfg(root)
    labels = root / "interim" / "labels"
    build_labels(cfg, {st.name: [date.fromisoformat(p.stem) for p in st.glob("*.parquet")]
                       for st in labels.iterdir()})
    build_dataset(cfg)
    return cfg


@pytest.mark.parametrize("exp", ["x6_hgb4", "x9_cnn3"])
def test_typed_experiments_run_end_to_end(geo_cfg, exp):
    cfg = replace(geo_cfg, cnn_max_epochs=1)
    table = run_experiment(exp, EXPERIMENTS[exp], cfg, folds=[0])
    prop = rows(table, "PROP")
    assert prop.loc[FOLD, "n_core_passes"] > 0
    assert np.isfinite(prop.loc[[FOLD, "pooled"], "recall_core"]).all()
    for head in ("JET", "HELI"):  # tiny_study flies props only: nothing to learn, no metrics
        assert rows(table, head).drop(columns=PROV).isna().all(axis=None), head
    assert list(presence_dir(cfg).glob("*/*/*.npz"))  # the presence cache, outside data/
    settings = json.loads(table["settings"].iloc[0])
    if exp == "x9_cnn3":
        assert settings["head_weights"] == [1.0, 0.5, 0.5]
    else:  # with no JET or HELI window the 4-class HGB is M1: the same PROP rows
        hgb = run_experiment("x0_hgb", EXPERIMENTS["x0_hgb"], cfg, folds=[0])
        pd.testing.assert_frame_equal(prop.drop(columns=PROV),
                                      rows(hgb, "PROP").drop(columns=PROV))


def test_cli_names_the_run_and_parses_folds(monkeypatch):
    calls: list[tuple] = []
    monkeypatch.setattr(run, "run_experiment", lambda *a: calls.append(a))  # never real data
    assert run.main(["--exp", "x0_cnn", "--folds", "0,2", "--folds", "4", "--seed", "1"]) == 0
    name, make, cfg, folds = calls[0]
    assert name == "x0_cnn_seed1" and folds == [0, 2, 4] and cfg.seed == 1
    assert make is EXPERIMENTS["x0_cnn"]
    with pytest.raises(SystemExit):
        run.main(["--exp", "nope"])
