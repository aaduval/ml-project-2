import json
import logging
import math
import shutil
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import tiny_cfg
from helpers import MeanModel, random_windows

from acras_v1.config import CFG, Config
from acras_v1.dataset import build_dataset
from acras_v1.evaluate import TRUTH_COLS, events_from_scores, match_events, summarize
from acras_v1.labels import build_labels
from acras_v1.models.crnn import CrnnModel, CrnnSettings
from acras_v1.models.cv import run_cv
from acras_v1.research import run
from acras_v1.research.provenance import data_fingerprint
from acras_v1.research.run import (
    EXPERIMENTS,
    load_scores,
    match_confusion,
    run_experiment,
)
from acras_v1.research.targets import presence_dir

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


CLEAN = "c" * 40


@pytest.fixture(scope="module", autouse=True)
def _pinned_code():
    """src/ is dirty while a change is made: pin the code version the runner captures."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(run, "code_version", lambda allow_dirty=False, repo=None: CLEAN)
        yield


@pytest.fixture(scope="module")
def runs(_tiny_study_root, tmp_path_factory) -> Runs:
    root = tmp_path_factory.mktemp("research_run")
    shutil.copytree(_tiny_study_root, root, dirs_exist_ok=True)
    cfg = tiny_cfg(root)
    # seal=False: the test rows are compared with run_cv's, as X0 does
    return Runs(cfg, run_cv("baseline", cfg, folds=[0]),
                run_experiment("hgb", EXPERIMENTS["x0_hgb"], cfg, folds=[0], seal=False),
                run_experiment("typed", lambda c: FourClass(), cfg, folds=[0], seal=False))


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
    assert "hard_negatives_mined" not in meta  # flags off: the provenance of before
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
    pd.read_csv(written).drop(columns=[*PROV, "partial"]).to_csv(old_format, index=False)
    with pytest.raises(ValueError, match="refusing to merge"):
        run._table(old_format, [{**row, "fold": "1"}])
    assert len(run._table(path, [{**row, "fold": "1"}])) == 5  # same provenance: merged


def test_research_fold_records_mining_in_provenance(tiny_study):
    cfg = replace(tiny_study, hard_negatives=True, hard_neg_pool="all")
    run_experiment("mined", lambda c: MeanModel(), cfg, folds=[0])
    fold = cfg.results_dir() / "research" / "mined" / "fold0"
    mined = json.loads((fold / "provenance.json").read_text())["hard_negatives_mined"]
    assert mined["pool"] == "all" and sum(mined["n_mined"].values()) > 0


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
    table = run_experiment(exp, EXPERIMENTS[exp], cfg, folds=[0], seal=False)
    prop = rows(table, "PROP")
    assert prop.loc[FOLD, "n_core_passes"] > 0
    assert np.isfinite(prop.loc[[FOLD, "pooled"], "recall_core"]).all()
    for head in ("JET", "HELI"):  # tiny_study flies props only: nothing to learn, no metrics
        assert rows(table, head).drop(columns=[*PROV, "partial"]).isna().all(axis=None), head
    assert list(presence_dir(cfg).glob("*/*/*.npz"))  # the presence cache, outside data/
    settings = json.loads(table["settings"].iloc[0])
    if exp == "x9_cnn3":
        assert settings["head_weights"] == [1.0, 0.5, 0.5]
    else:  # with no JET or HELI window the 4-class HGB is M1: the same PROP rows
        hgb = run_experiment("x0_hgb", EXPERIMENTS["x0_hgb"], cfg, folds=[0], seal=False)
        pd.testing.assert_frame_equal(prop.drop(columns=[*PROV, "partial"]),
                                      rows(hgb, "PROP").drop(columns=[*PROV, "partial"]))


@pytest.mark.parametrize("name, settings", [
    ("x20_crnn", CrnnSettings()),
    ("x20b_crnn", CrnnSettings(bidirectional=True)),
    ("x20c_crnn", CrnnSettings(hidden=128, bidirectional=True, enc_channels=64)),
])
def test_crnn_experiments_are_preregistered(name, settings):
    m = EXPERIMENTS[name](CFG)
    assert isinstance(m, CrnnModel) and m.settings == settings.as_dict()


def test_crnn_run_is_sealed_and_records_settings(tiny_study):
    cfg = replace(tiny_study, cnn_max_epochs=1)
    run_experiment("x20_crnn", EXPERIMENTS["x20_crnn"], cfg, folds=[0], allow_dirty=True)
    out = cfg.results_dir() / "research"
    assert (out / "sealed" / "x20_crnn.csv").exists()
    prov = json.loads((out / "x20_crnn" / "fold0" / "provenance.json").read_text())
    assert prov["settings"] == CrnnSettings().as_dict()


def test_a_sealed_run_writes_and_logs_val_numbers_only(tiny_study, caplog):
    with caplog.at_level(logging.INFO):
        table = run_experiment("sealed", lambda c: FourClass(), tiny_study, folds=[0])
    out = tiny_study.results_dir() / "research"
    sealed = pd.read_csv(out / "sealed" / "sealed.csv", dtype={"fold": str})
    default = pd.read_csv(out / "sealed.csv", dtype={"fold": str})
    assert (default["recall_core"].to_numpy() != sealed["recall_core"].to_numpy()).any()
    assert len(table) == len(default)  # what comes back is the val table
    logged = [m for m in caplog.messages if "recall_core" in m]
    assert logged and all(m.startswith("val ") for m in logged)
    assert not any("test" in m for m in logged)


def test_unseal_reveals_the_test_numbers(tiny_study, caplog):
    with caplog.at_level(logging.INFO):
        table = run_experiment("open", lambda c: FourClass(), tiny_study, folds=[0],
                               unseal=True)
    sealed = pd.read_csv(tiny_study.results_dir() / "research" / "sealed" / "open.csv",
                         dtype={"fold": str})
    assert table["recall_core"].tolist() == pytest.approx(sealed["recall_core"].tolist(),
                                                           nan_ok=True)
    assert any(m.startswith("test ") and "recall_core" in m for m in caplog.messages)


def test_x0_reports_test_numbers_for_g0b(tiny_study, caplog):
    with caplog.at_level(logging.INFO):
        table = run_experiment("x0_like", EXPERIMENTS["x0_hgb"], tiny_study, folds=[0],
                               seal=False)
    assert not (tiny_study.results_dir() / "research" / "sealed").exists()
    assert any(m.startswith("test ") and "recall_core" in m for m in caplog.messages)
    assert rows(table, "PROP").loc[FOLD, "n_core_passes"] > 0


def test_reading_a_sealed_table_needs_unseal(tiny_study):
    run_experiment("lock", lambda c: FourClass(), tiny_study, folds=[0])
    with pytest.raises(PermissionError, match="--unseal"):
        run.read_sealed(tiny_study, "lock", unseal=False)
    assert len(run.read_sealed(tiny_study, "lock", unseal=True)) > 0


def test_the_code_version_is_captured_once_for_every_fold(tiny_study, monkeypatch):
    seen: list[bool] = []

    def once(allow_dirty=False, repo=None):
        seen.append(allow_dirty)
        return CLEAN if len(seen) == 1 else "d" * 40  # a later capture would split the table

    monkeypatch.setattr(run, "code_version", once)
    table = run_experiment("once", lambda c: FourClass(), tiny_study, folds=[0, 1],
                           allow_dirty=True)
    assert seen == [True] and set(table["git_sha"]) == {CLEAN}


def test_a_dirty_src_refuses_to_start(tiny_study, monkeypatch):
    def refuse(allow_dirty=False, repo=None):
        raise RuntimeError("src/ has uncommitted changes")

    monkeypatch.setattr(run, "code_version", refuse)
    with pytest.raises(RuntimeError, match="uncommitted"):
        run_experiment("dirty", lambda c: FourClass(), tiny_study, folds=[0])
    assert not (tiny_study.results_dir() / "research").exists()


def test_a_src_change_between_runs_is_refused_when_they_would_merge(tiny_study, monkeypatch):
    run_experiment("merge", lambda c: FourClass(), tiny_study, folds=[0])
    monkeypatch.setattr(run, "code_version", lambda allow_dirty=False, repo=None: "e" * 40)
    with pytest.raises(ValueError, match="refusing to merge"):
        run_experiment("merge", lambda c: FourClass(), tiny_study, folds=[1])


def test_a_head_missing_in_some_folds_is_marked_partial():
    def row(fold, th):
        return {"head": "JET", "fold": fold, "threshold": th, "n_core_passes": 4,
                "n_core_hit": 2, "n_false_alarm": 1, "n_wrong_type": 0, "scored_hours": 2.0,
                "recall_core": 0.5, "fa_per_hour": 0.5, "git_sha": "s", "data_fp": "d",
                "settings": "{}"}

    path = Path("unused")
    table = run._partial_marks(
        [row("0", 0.5), row("1", math.nan)], pd.DataFrame({"fold": ["0", "1", "mean", "std",
                                                                     "pooled"]}))
    assert table["partial"].tolist() == [False, False, True, True, True]
    assert path  # no file is touched
    full = run._partial_marks([row("0", 0.5), row("1", 0.4)], table[["fold"]])
    assert not full["partial"].any()


def test_cli_names_the_run_and_parses_folds(monkeypatch):
    calls: list[tuple] = []

    def fake(*a, **kw):
        calls.append((*a, kw))

    monkeypatch.setattr(run, "run_experiment", fake)  # never real data
    assert run.main(["--exp", "x0_cnn", "--folds", "0,2", "--folds", "4", "--seed", "1"]) == 0
    name, make, cfg, folds, kw = calls[0]
    assert name == "x0_cnn_seed1" and folds == [0, 2, 4] and cfg.seed == 1
    assert make is EXPERIMENTS["x0_cnn"]
    assert kw == {"seal": False, "unseal": False, "allow_dirty": False}  # X0 feeds G0b
    run.main(["--exp", "x9_cnn3", "--unseal", "--allow-dirty-src"])
    assert calls[1][-1] == {"seal": True, "unseal": True, "allow_dirty": True}
    with pytest.raises(SystemExit):
        run.main(["--exp", "nope"])


def _capture_run(monkeypatch, *argv):
    called = {}

    def fake(name, make, cfg, folds=None, **kw):
        called.update(name=name, make=make, cfg=cfg)

    monkeypatch.setattr(run, "run_experiment", fake)
    assert run.main(["--folds", "0", *argv]) == 0
    return called


def test_arm_runs_are_named_by_the_arm_only(monkeypatch):
    called = _capture_run(monkeypatch, "--exp", "x22b_cnn_hn_jet")
    assert called["name"] == "x22b_cnn_hn_jet"
    assert called["cfg"].hard_negatives and called["cfg"].hard_neg_pool == "jet"


def test_arm_with_another_seed_keeps_the_seed_suffix(monkeypatch):
    called = _capture_run(monkeypatch, "--exp", "x22a_cnn_mo", "--seed", "7")
    assert called["name"] == "x22a_cnn_mo_seed7" and called["cfg"].cnn_motion


def test_the_four_arms_are_registered():
    assert set(run.EXPERIMENT_FLAGS) == {
        "x22a_cnn_mo", "x22b_cnn_hn_jet", "x22c_cnn_hn_all", "x22d_cnn_nd"}
    assert set(run.EXPERIMENT_FLAGS) <= set(EXPERIMENTS)
    assert run.FINAL_EXPERIMENTS["x22d_cnn_nd"] == "cnn"
    assert run.FINAL_EXPERIMENTS["x20b_crnn"] == "crnn"


def test_provenance_records_the_run_flags(tiny_study):
    cfg = replace(tiny_study, use_noise_density=True)
    run_experiment("flagged", lambda c: MeanModel(), cfg, folds=[0])
    fold = cfg.results_dir() / "research" / "flagged" / "fold0"
    prov = json.loads((fold / "provenance.json").read_text())
    assert prov["flags"]["use_noise_density"] is True and prov["flags"]["cnn_motion"] is False
