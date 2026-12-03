"""python -m acras.research.stage0 end to end on tiny_study caches, and its seal rule."""

import json
import shutil

import pandas as pd
import pytest
from conftest import tiny_cfg

from acras.evaluate import threshold_for_far
from acras.research import run, stage0
from acras.research.provenance import data_fingerprint
from acras.research.run import EXPERIMENTS, load_scores, run_experiment

CLEAN = "c" * 40
SMALL = ["--n-null", "4", "--n-draws", "2", "--n-chance", "2", "--n-boot", "20"]


@pytest.fixture(scope="module", autouse=True)
def _pinned_code():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(run, "code_version", lambda allow_dirty=False, repo=None: CLEAN)
        mp.setattr(stage0, "code_version", lambda allow_dirty=False, repo=None: CLEAN)
        yield


@pytest.fixture(scope="module")
def study(_tiny_study_root, tmp_path_factory):
    """tiny_study with an x0_hgb cache (fold 0), a sealed twin of it and a copy named x0_twin."""
    root = tmp_path_factory.mktemp("stage0")
    shutil.copytree(_tiny_study_root, root, dirs_exist_ok=True)
    cfg = tiny_cfg(root)
    run_experiment("x0_hgb", EXPERIMENTS["x0_hgb"], cfg, folds=[0], seal=False)
    research = cfg.results_dir() / "research"
    shutil.copytree(research / "x0_hgb", research / "x0_twin")
    shutil.copytree(research / "x0_hgb", research / "x9_sealed")
    return cfg


def _out(cfg):
    return cfg.results_dir() / "research" / "stage0"


def test_x1_writes_val_tables_with_provenance(study):
    stage0.main(["--x1", "--runs", "x0_hgb", *SMALL], study)
    out = _out(study)
    names = {p.name for p in out.iterdir()}
    for t in ("attribution", "ceilings", "fa_rate", "causal_tol", "peaks"):
        assert f"x1_{t}_x0_hgb_val.csv" in names
    ceil = pd.read_csv(out / "x1_ceilings_x0_hgb_val.csv", dtype={"fold": str})
    assert "grid" not in ceil.columns  # one rule: production's refined threshold
    pooled = ceil[ceil["fold"] == "pooled"].set_index("ceiling")
    assert list(pooled.index) == ["base", "U", "U_core", "C", "E"]
    assert pooled.loc["base", "n_core"] > 0 and (pooled["delta_recall_core"] >= 0).all()
    assert {"chance_recall_core", "chance_recall_causal"} <= set(ceil.columns)
    assert (ceil["code_version"] == CLEAN).all()
    assert (ceil["data_fp"] == data_fingerprint(study)).all()
    att = pd.read_csv(out / "x1_attribution_x0_hgb_val.csv", dtype={"fold": str})
    assert {"wrong_type_share", "null_wrong_type_share", "excess_points", "g1b_share",
            "hour_null_wrong_type_share", "excess_share_E", "excess_null_band_lo",
            "excess_null_band_hi"} <= set(att.columns)
    assert not {"excess_lo", "excess_hi"} & set(att.columns)
    # attribution, null and E's excess share are read at the ceilings' base threshold, which is
    # production's
    segs = load_scores(study.results_dir() / "research" / "x0_hgb" / "fold0"
                       / "val_scores.parquet")["PROP"]
    truth = pd.read_parquet(study.results_dir() / "research" / "x0_hgb" / "fold0"
                            / "val_truth_PROP.parquet")
    want = threshold_for_far(segs, truth, study.max_fa_per_hour, study)
    base = ceil[(ceil["fold"] == "0") & (ceil["ceiling"] == "base")]["threshold"].iloc[0]
    assert att.loc[att["fold"] == "0", "threshold"].iloc[0] == base == want
    meta = json.loads((out / "x1_x0_hgb_val.provenance.json").read_text())
    assert meta["tool"] == "x1" and meta["caches"]["x0_hgb"]["0"]["git_sha"] == CLEAN


def test_x2_strata(study):
    stage0.main(["--x2", "--runs", "x0_hgb"], study)
    t = pd.read_csv(_out(study) / "x2_strata_x0_hgb_val.csv")
    assert {"band", "station", "season", "type_group", "elev_bin", "concurrent",
            "vlf_missing"} <= set(t["stratum"])
    assert t.loc[t["stratum"] == "all", "n_core"].iloc[0] > 0


def test_x4_transforms_and_paired_choice(study):
    stage0.main(["--x4", "--runs", "x0_hgb", *SMALL], study)
    t = pd.read_csv(_out(study) / "x4_transforms_x0_hgb_val.csv", dtype={"fold": str})
    pooled = t[t["fold"] == "pooled"]
    assert set(pooled["transform"]) == {"none", "mean3", "mean5", "mean10", "median5", "hyst1",
                                        "hyst2", "min5", "min8", "cmean5", "cmean11"}
    assert set(pooled["match_tol_s"]) == {10, 5}
    assert (pooled.loc[pooled["transform"] == "none", "delta_recall_core"] == 0).all()
    paired = pd.read_csv(_out(study) / "x4_paired_x0_hgb_val.csv")
    assert paired["comparison"].str.startswith("none vs ").all()
    assert not paired["comparison"].str.contains("cmean").any()  # latency ablation only
    assert t.loc[t["selected"], "transform"].nunique() == 1
    folds = pd.read_csv(_out(study) / "x4_paired_folds_x0_hgb_val.csv", dtype={"fold": str})
    none = t[(t["transform"] == "none") & (t["match_tol_s"] == 10) & (t["fold"] == "0")]
    assert folds.loc[(folds["fold"] == "0") & (folds["arm"] == "a"), "threshold"].iloc[0] \
        == none["threshold"].iloc[0]  # the bootstrap compares the arms the table reads


def test_x4_test_readout_reads_only_the_val_pick(study, tmp_path, monkeypatch):
    seen = []  # every table the pick is made from
    real = stage0.pick_transform
    monkeypatch.setattr(stage0, "pick_transform", lambda t, tol: seen.append(t) or real(t, tol))
    out = ["--out", str(tmp_path)]
    stage0.main(["--x4", "--runs", "x0_hgb", *SMALL, *out], study)
    val = pd.read_csv(tmp_path / "x4_transforms_x0_hgb_val.csv", dtype={"fold": str})
    pick = val.loc[val["selected"], "transform"].iloc[0]
    stage0.main(["--x4", "--runs", "x0_hgb", "--split", "test", "--unseal", *SMALL, *out], study)
    sealed = tmp_path / "sealed"
    sel = pd.read_csv(sealed / "x4_selection_x0_hgb_test.csv")  # chosen on val days only
    assert sel.loc[sel["selected"], "transform"].iloc[0] == pick
    test = pd.read_csv(sealed / "x4_transforms_x0_hgb_test.csv", dtype={"fold": str})
    assert set(test["transform"]) == {"none", pick}
    n_val, n_test = ({int(n) for n in t.loc[t["fold"] == "pooled", "n_core"]} for t in (val, test))
    assert n_val != n_test  # the fixture tells the splits apart: so does the check below
    assert len(seen) == 2 and all(
        {int(n) for n in t.loc[t["fold"] == "pooled", "n_core"]} == n_val for t in seen)
    paired = pd.read_csv(sealed / "x4_paired_x0_hgb_test.csv")
    assert set(paired["comparison"]) == {f"none vs {pick}"}


def test_pick_skips_latency_only_transforms():
    t = pd.DataFrame({"fold": "pooled", "match_tol_s": 10,
                      "transform": ["none", "mean3", "cmean11", "hyst1"],
                      "delta_recall_core": [0.0, 0.01, 0.10, 0.03],
                      "delta_recall_causal": [0.0, 0.02, 0.10, -0.01]})
    assert stage0.pick_transform(t, 10) == "mean3"  # min of the two changes; cmean11 never


def test_x5_averages_of_identical_arms_change_nothing(study):
    stage0.main(["--x5", "--runs", "x0_hgb,x0_twin", *SMALL], study)
    t = pd.read_csv(_out(study) / "x5_average_x0_hgb_x0_twin_val.csv", dtype={"fold": str})
    pooled = t[t["fold"] == "pooled"].set_index("method")
    assert set(pooled.index) == {"x0_hgb", "x0_twin", "mean_prob", "mean_logit", "rank"}
    assert pooled.loc["mean_prob", "recall_core"] == pooled.loc["x0_hgb", "recall_core"]
    p = pd.read_csv(_out(study) / "x5_paired_x0_hgb_x0_twin_val.csv")
    assert set(p["comparison"]) == {"x0_hgb vs mean_prob", "x0_hgb vs mean_logit",
                                    "x0_hgb vs rank"}
    assert "p_holm" in p.columns


def test_seal_rule(study, tmp_path):
    out = ["--out", str(tmp_path)]
    for runs in ("x9_sealed", "x0_hgb"):  # every test-fold readout is sealed, X0 too
        with pytest.raises(PermissionError, match="sealed"):
            stage0.main(["--x4", "--runs", runs, "--split", "test", *SMALL, *out], study)
    with pytest.raises(PermissionError, match="sealed"):
        stage0.main(["--x5", "--runs", "x0_hgb,x0_twin", "--split", "test", *SMALL, *out],
                    study)
    with pytest.raises(SystemExit):
        stage0.main(["--x1", "--runs", "x0_hgb", "--split", "test", "--unseal", *out], study)
    for runs in ("x0_hgb", "x9_sealed"):
        stage0.main(["--x4", "--runs", runs, "--split", "test", "--unseal", *SMALL, *out],
                    study)
        assert (tmp_path / "sealed" / f"x4_transforms_{runs}_test.csv").exists()
    assert not list(tmp_path.glob("*_test.*"))  # nothing of the test folds outside sealed/


def test_refuses_caches_of_other_data(study, monkeypatch, tmp_path):
    monkeypatch.setattr(stage0, "data_fingerprint", lambda cfg: "0" * 16)
    with pytest.raises(ValueError, match="data"):
        stage0.main(["--x2", "--runs", "x0_hgb", "--out", str(tmp_path)], study)


def test_truth_days_come_from_the_runners_slots_not_the_scored_sound(_tiny_study_root,
                                                                     tmp_path):
    """A test slot with no sound scores nothing but its station-day is still in the cached
    truth: the extras must be recomputed for it."""
    shutil.copytree(_tiny_study_root, tmp_path, dirs_exist_ok=True)
    cfg = tiny_cfg(tmp_path)
    gone = sorted((cfg.data_dir() / "raw" / "sound" / "ACRAS2-8" / "2025-07-08").glob("*_prop.npz"))
    assert gone  # fold 0's test group holds the week of 2025-07-07
    for f in gone:
        f.unlink()
    run_experiment("x0_hgb", EXPERIMENTS["x0_hgb"], cfg, folds=[0], seal=False)
    stage0.main(["--x4", "--runs", "x0_hgb", "--split", "test", "--unseal", *SMALL], cfg)
    assert (_out(cfg) / "sealed" / "x4_transforms_x0_hgb_test.csv").exists()


def test_excess_share_reads_observed_against_null_on_the_pooled_row():
    att = pd.DataFrame({"fold": ["0", "pooled"], "pure_per_event": [0.9, 0.4],
                        "null_pure_per_event": [0.1, 0.3]})
    assert stage0.pooled_excess_share(att) == pytest.approx(0.25)
