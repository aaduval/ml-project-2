"""python -m acras_v1.research.stage0 end to end on tiny_study caches, and its seal rule."""

import dataclasses
import json
import shutil

import numpy as np
import pandas as pd
import pytest
from conftest import tiny_cfg
from helpers import spy

from acras_v1.config import FLAG_FIELDS
from acras_v1.evaluate import threshold_for_far
from acras_v1.research import run, stage0
from acras_v1.research.provenance import data_fingerprint
from acras_v1.research.run import EXPERIMENTS, load_scores, run_experiment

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


def _pair_folds(cfg):
    """x0_hgb and its copy x0_twin, as `main` loads them."""
    runs = ["x0_hgb", "x0_twin"]
    folds = stage0.load_folds(cfg.results_dir() / "research", runs, None, "val",
                              stage0._Truths(cfg))
    return [folds[r] for r in runs]


def _pair_args():
    return stage0._parser().parse_args(["--pair", "--runs", "x0_hgb,x0_twin", *SMALL])


def test_pair_of_identical_arms_changes_nothing(study):
    folds_a, folds_b = _pair_folds(study)
    t = stage0.pair(folds_a, folds_b, ("a", "b"), study, None, _pair_args())
    core = t["paired"].set_index("metric").loc["recall_core"]
    assert core["delta"] == 0 and core["ci_lo"] <= 0 <= core["ci_hi"]
    assert set(t["stations"]["level"]) == {"ACRAS1-8", "ACRAS2-8"}
    assert (t["stations"]["d_core"] == 0).all() and (t["stations"]["d_causal"] == 0).all()
    # the station rows split the passes the readout pools, arm by arm
    pooled = t["readouts"][t["readouts"]["fold"] == "pooled"].set_index("method")
    per_arm = t["stations"].groupby("method")[["n_core", "n_core_hit", "n_causal_hit"]].sum()
    assert set(per_arm.index) == {"a", "b"} and per_arm.loc["a", "n_core"] > 0
    for col in ("n_core", "n_core_hit", "n_causal_hit"):
        assert (per_arm[col] == pooled.loc[per_arm.index, col]).all()
    assert (pooled["delta_recall_core"] == 0).all()
    assert set(t["paired"]["comparison"]) == {"a vs b"}
    assert (t["paired"]["p_holm"] == t["paired"]["p_boot"]).all()  # a family of one
    assert not t["paired"]["w_screen"].any()  # no gain, so no pass
    air = t["airport_path"]
    assert set(air["method"]) == {"a", "b"} and set(air["level"]) == {"ACRAS2-8 30-150"}
    assert (air["d_core"].dropna() == 0).all()
    kinds = t["fa_kinds"].set_index("method")
    assert set(kinds.index) == {"a", "b"} and (kinds["hours"] > 0).all()
    assert (kinds[["jet_overlap", "untracked", "no_aircraft"]] >= 0).all(axis=None)


def test_pair_station_changes_are_read_against_the_reference(study):
    """The second arm is the reference with ACRAS2-8 silenced (score 0, still scorable): that
    station's changes are minus the reference's recalls."""
    ref, _ = _pair_folds(study)

    def silenced(segs):
        return [dataclasses.replace(s, scores=np.where(np.isfinite(s.scores), np.float32(0),
                                                       s.scores))
                if s.station == "ACRAS2-8" else s for s in segs]

    other = [dataclasses.replace(f, val_segs=v, segs=v) for f in ref for v in [silenced(f.val_segs)]]
    t = stage0.pair(ref, other, ("ref", "silenced"), study, None, _pair_args())
    assert (t["readouts"]["threshold"].dropna() > 0).all()  # a silenced second never fires
    st = t["stations"].set_index(["method", "level"])
    want, got = st.loc[("ref", "ACRAS2-8")], st.loc[("silenced", "ACRAS2-8")]
    assert want["n_core_hit"] > 0 and got["n_core"] == want["n_core"] and got["n_core_hit"] == 0
    assert got["d_core"] == -want["recall_core"] and got["d_causal"] == -want["recall_causal"]
    assert (st.loc["ref", ["d_core", "d_causal"]] == 0).all(axis=None)
    assert not t["paired"]["w_screen"].iloc[0]


_PATH_OK = pd.DataFrame({"level": ["ACRAS2-8 30-150"], "d_core": [0.0]})


def test_w_screen_rule():
    paired = pd.DataFrame({"metric": ["recall_core", "recall_causal"], "delta": [0.011, 0.010]})
    ok = pd.DataFrame({"d_core": [0.02, -0.03], "d_causal": [0.0, -0.03]})
    assert stage0.w_screen(paired, ok, _PATH_OK)
    assert not stage0.w_screen(paired.assign(delta=[0.011, 0.009]), ok, _PATH_OK)
    assert not stage0.w_screen(paired.assign(delta=[0.009, 0.011]), ok, _PATH_OK)
    assert not stage0.w_screen(paired, ok.assign(d_core=[0.02, -0.031]), _PATH_OK)
    assert not stage0.w_screen(paired, ok.assign(d_causal=[-0.031, 0.0]), _PATH_OK)
    # recalls are count ratios: a change of exactly a bound passes despite float rounding
    edge = pd.DataFrame({"d_core": [97 / 100 - 1.0], "d_causal": [0.0]})
    assert stage0.w_screen(paired.assign(delta=[0.57 - 0.56, 0.011]), edge, _PATH_OK)


def test_pair_test_split_needs_unseal(study, monkeypatch):
    opened = spy(monkeypatch, "acras_v1.research.stage0.load_folds")
    with pytest.raises(PermissionError, match="sealed"):
        stage0.main(["--pair", "--runs", "x0_hgb,x0_twin", "--split", "test"], study)
    assert not opened


def test_pair_writes_its_tables_and_the_verdict_on_val_only(study, tmp_path):
    out = ["--out", str(tmp_path)]
    stage0.main(["--pair", "--runs", "x0_hgb,x0_twin", *SMALL, *out], study)
    for t in ("readouts", "paired", "paired_folds", "stations", "airport_path", "fa_kinds"):
        assert (tmp_path / f"pair_{t}_x0_hgb_x0_twin_val.csv").exists()
    meta = json.loads((tmp_path / "pair_x0_hgb_x0_twin_val.provenance.json").read_text())
    assert meta["tool"] == "pair" and set(meta["caches"]) == {"x0_hgb", "x0_twin"}
    paired = pd.read_csv(tmp_path / "pair_paired_x0_hgb_x0_twin_val.csv")
    assert set(paired["comparison"]) == {"x0_hgb vs x0_twin"} and not paired["w_screen"].any()
    st = pd.read_csv(tmp_path / "pair_stations_x0_hgb_x0_twin_val.csv")
    assert set(st["method"]) == {"x0_hgb", "x0_twin"}
    stage0.main(["--pair", "--runs", "x0_hgb,x0_twin", "--split", "test", "--unseal", *SMALL,
                 *out], study)
    sealed = pd.read_csv(tmp_path / "sealed" / "pair_paired_x0_hgb_x0_twin_test.csv")
    assert "w_screen" not in sealed.columns  # the screen is read on val days only
    assert not list(tmp_path.glob("*_test.*"))
    with pytest.raises(SystemExit):
        stage0.main(["--pair", "--runs", "x0_hgb", *out], study)


def test_w_screen_airport_path_guard():
    paired = pd.DataFrame({"metric": ["recall_core", "recall_causal"], "delta": [0.02, 0.02]})
    ok = pd.DataFrame({"d_core": [0.0], "d_causal": [0.0]})
    path = pd.DataFrame({"level": ["ACRAS2-8 30-150"], "d_core": [-0.031]})
    assert not stage0.w_screen(paired, ok, path)
    assert stage0.w_screen(paired, ok, path.assign(d_core=-0.029))
    assert not stage0.w_screen(paired, ok, path.assign(d_core=np.nan))  # no slice passes
    assert not stage0.w_screen(paired, ok, path.iloc[:0])


def _copy_cache(cfg, name: str, flags: dict | None) -> None:
    """research/x0_hgb copied as run `name`, its provenance flags replaced (None: no key)."""
    research = cfg.results_dir() / "research"
    shutil.copytree(research / "x0_hgb", research / name, dirs_exist_ok=True)
    for f in (research / name).glob("fold*/provenance.json"):
        prov = json.loads(f.read_text())
        prov.pop("flags", None)
        f.write_text(json.dumps(prov if flags is None else {**prov, "flags": flags}))


def test_pair_refuses_an_arm_cache_without_its_flags(study, tmp_path):
    out = ["--out", str(tmp_path)]
    flags = {f: getattr(study, f) for f in FLAG_FIELDS}
    for prov in ({**flags, "cnn_motion": False}, None):  # off, or a cache from before `flags`
        _copy_cache(study, "x22a_cnn_mo", prov)
        with pytest.raises(ValueError, match="x22a_cnn_mo"):
            stage0.main(["--pair", "--runs", "x0_hgb,x22a_cnn_mo", *SMALL, *out], study)
    assert not list(tmp_path.iterdir())
    _copy_cache(study, "x22a_cnn_mo", {**flags, "cnn_motion": True})
    stage0.main(["--pair", "--runs", "x0_hgb,x22a_cnn_mo", *SMALL, *out], study)
    assert (tmp_path / "pair_paired_x0_hgb_x22a_cnn_mo_val.csv").exists()
