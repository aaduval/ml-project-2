import logging
import shutil
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from conftest import tiny_cfg
from helpers import (
    Call,
    MeanModel,
    bundle_with,
    quality_row,
    random_windows,
    spy,
    ts,
    write_quality,
)

from acras_v1.config import Config, season_of
from acras_v1.dataset import fold_split, load_windows, week_groups
from acras_v1.detector import load_bundle
from acras_v1.download import (
    SoundSlot,
    load_slots,
    load_sound,
    plan_eval_slots,
    save_slots,
)
from acras_v1.evaluate import (
    events_from_scores,
    is_daytime,
    match_events,
    threshold_candidates,
)
from acras_v1.models.crnn import CrnnSettings
from acras_v1.models.cv import (
    Filter,
    _all_stations,
    _check_flags,
    _fold_maps,
    _Study,
    cv_table,
    fit_model,
    run_cv,
    run_suffix,
    run_transfer,
    score_slots,
    select_final,
    train_final,
    val_day_slots,
)
from acras_v1.research.run import EXPERIMENTS

FOLD_ROWS = "fold != 'mean' and fold != 'std' and fold != 'pooled'"


def utc_day(t: int) -> date:
    return datetime.fromtimestamp(int(t), UTC).date()


def group_of_day(day: date, cfg) -> int:
    return week_groups(cfg)[(day - timedelta(days=day.weekday())).isoformat()]


def group_of(seg, cfg) -> int:
    """CV group of a ScoredSegment, from the week of its first second."""
    return group_of_day(utc_day(seg.ts[0]), cfg)


def groups_of(call, cfg) -> list[int]:
    """CV groups of the station-day one `day_none_counts(cfg, station, day)` call counted."""
    return [group_of_day(call.args[2], cfg)]


def write_cv_means(
    cfg, recall: dict[str, float], fa: dict[str, float] | None = None, folds: int | None = None,
    suffix: str = "",
) -> None:
    """results/cv_{kind}.csv: rows for folds 0..folds-1 (default: every group), then mean and std
    rows, all with that kind's recall_core and fa_per_hour."""
    cfg.results_dir().mkdir(parents=True, exist_ok=True)
    n = cfg.n_groups if folds is None else folds
    for kind, r in recall.items():
        f = (fa or {}).get(kind, 1.0)
        pd.DataFrame({"fold": [*map(str, range(n)), "mean", "std"],
                      "recall_core": [r] * (n + 1) + [0.0],
                      "fa_per_hour": [f] * (n + 1) + [0.0]}).to_csv(
            cfg.results_dir() / f"cv_{kind}{suffix}.csv", index=False)


@dataclass(frozen=True)
class RecordedRun:
    """One full 5-fold baseline `run_cv` with its spies; tests only read it."""

    cfg: Config
    df: pd.DataFrame
    fits: list[Call]  # BaselineModel.fit(self, train, early_stop), one per fold
    thr: list[Call]  # threshold_for_far(segs, truth, ...), one per fold
    maps: list[Call]  # none_counts_by_season(cfg, days, cache): the days one fold's maps count


def record_run(
    root: Path, tmp_path_factory: pytest.TempPathFactory, folds: list[int] | None = None,
    **changes: Any,
) -> RecordedRun:
    path = tmp_path_factory.mktemp("cv_run")
    shutil.copytree(root, path, dirs_exist_ok=True)
    cfg = replace(tiny_cfg(path), **changes)
    with pytest.MonkeyPatch.context() as mp:
        fits = spy(mp, "acras_v1.models.baseline.BaselineModel.fit")
        thr = spy(mp, "acras_v1.models.cv.threshold_for_far")
        maps = spy(mp, "acras_v1.models.cv.none_counts_by_season")
        df = run_cv("baseline", cfg, folds=folds)
    return RecordedRun(cfg, df, fits, thr, maps)


@pytest.fixture(scope="module")
def baseline_run(_tiny_study_root, tmp_path_factory) -> RecordedRun:
    return record_run(_tiny_study_root, tmp_path_factory)


@pytest.fixture(scope="module")
def noise_density_run(_tiny_study_root, tmp_path_factory) -> RecordedRun:
    # fold 0 only: its checks (nd filled, copies reversed) hold per fold, and fold 0 is the one read
    return record_run(_tiny_study_root, tmp_path_factory, folds=[0], use_noise_density=True)


def test_cv_has_one_row_per_fold(baseline_run):
    cfg, df = baseline_run.cfg, baseline_run.df
    folds = df.query(FOLD_ROWS)
    assert len(folds) == cfg.n_groups and "recall_core" in df
    assert {"n_core_passes", "n_core_hit", "n_false_alarm", "n_wrong_type", "scored_hours",
            "threshold"} <= set(df.columns)
    assert list(df["fold"].iloc[-3:]) == ["mean", "std", "pooled"]
    assert df.set_index("fold").loc["mean", "scored_hours"] == pytest.approx(
        folds["scored_hours"].mean())
    assert folds["n_core_passes"].sum() > 0  # truth reaches the test slots
    assert len(pd.read_csv(cfg.results_dir() / "cv_baseline.csv")) == len(df)


def test_noise_maps_use_training_groups_only(baseline_run):
    cfg = baseline_run.cfg
    assert len(baseline_run.maps) == cfg.n_groups
    for k, call in enumerate(baseline_run.maps):
        days = [d for ds in call.args[1].values() for d in ds]
        assert days and {group_of_day(d, cfg) for d in days} == set(fold_split(k, cfg.n_groups)[0])


def test_a_cold_fold_counts_none_seconds_of_training_days_only(tiny_study, monkeypatch):
    """The days `day_none_counts` really loads (a fresh run, so no cached counts hide any)."""
    counted = spy(monkeypatch, "acras_v1.background.day_none_counts")
    run_cv("baseline", tiny_study, folds=[0])
    train = set(fold_split(0, tiny_study.n_groups)[0])
    assert counted and {group_of_day(c.args[2], tiny_study) for c in counted} == train


def test_threshold_uses_val_group_val_days_only(baseline_run):
    cfg, seen = baseline_run.cfg, baseline_run.thr
    assert len(seen) == cfg.n_groups
    for k, call in enumerate(seen):
        val = fold_split(k, cfg.n_groups)[1]
        segs = call.args[0]
        assert segs and all(
            group_of(s, cfg) == val and utc_day(s.ts[0]).isoformat() in cfg.val_days for s in segs
        )


def daytime_false_alarms_per_hour(call: Call, threshold: float, cfg: Config) -> float:
    """Daytime FA/h of the threshold_for_far(segs, truth, ...) call's segments at `threshold`."""
    segs, truth = call.args[:2]
    events = [e for s in segs for e in events_from_scores(s, threshold, cfg)]
    m = match_events(events, truth, segs, cfg)
    false = m[m["outcome"].isin(("false_alarm", "wrong_type"))]
    hours = sum(int((np.isfinite(s.scores) & is_daytime(s.ts, cfg)).sum()) for s in segs) / 3600
    return int(is_daytime(false["start_ts"], cfg).sum()) / hours


def test_each_threshold_holds_the_daytime_fa_cap_and_is_set_by_it(baseline_run):
    cfg = baseline_run.cfg
    thresholds = baseline_run.df.query(FOLD_ROWS)["threshold"]
    for call, th in zip(baseline_run.thr, thresholds, strict=True):
        scores = np.concatenate([s.scores for s in call.args[0]])
        candidates = np.unique(threshold_candidates(scores, cfg))
        # Trivially true when the fixture's false alarms all sit at the top scores (0 FA/h at th);
        # the two checks below are the ones that bind: th is not the lowest candidate, and the
        # next lower one breaches the cap.
        assert daytime_false_alarms_per_hour(call, th, cfg) <= cfg.max_fa_per_hour
        assert th > candidates[0]  # not the lowest candidate: the cap is what stopped the scan
        below = candidates[candidates < th][-1]
        assert daytime_false_alarms_per_hour(call, below, cfg) > cfg.max_fa_per_hour


def test_training_windows_carry_fold_noise_density(noise_density_run):
    fits = noise_density_run.fits
    assert fits and all(c.args[1].x.nd.any() and c.args[2].x.nd.any() for c in fits)


def test_site_free_training_windows_have_no_noise_density(baseline_run):
    fits = baseline_run.fits
    assert fits and not any(c.args[1].x.nd.any() or c.args[2].x.nd.any() for c in fits)


def assert_reversed_copies(train, n: int, fields: tuple[str, ...]) -> None:
    for f in fields:
        a = getattr(train.x, f)
        assert np.array_equal(a[n:], a[:n, ::-1]), f
    for f in ("y", "ts"):
        assert np.array_equal(getattr(train, f)[n:], getattr(train, f)[:n]), f


def test_time_reversed_copies_only_for_training_windows(baseline_run):
    cfg = baseline_run.cfg
    train_groups, val, _ = fold_split(0, cfg.n_groups)
    train, early = baseline_run.fits[0].args[1], baseline_run.fits[0].args[2]
    n = len(load_windows(cfg, train_groups).y)
    assert len(train.y) == 2 * n
    assert len(early.y) == len(load_windows(cfg, [val]).y)  # early stopping sees no copies
    assert_reversed_copies(train, n, ("spec", "az"))
    assert set(early.group) == {val}  # early stopping sees the val group only
    assert set(train.group) == set(train_groups)


def test_time_reversed_copies_reverse_elevation_and_noise_density(noise_density_run):
    cfg = noise_density_run.cfg
    train = noise_density_run.fits[0].args[1]
    n = len(load_windows(cfg, fold_split(0, cfg.n_groups)[0]).y)
    assert train.x.nd[:n].any()  # a real nd, so reversing it proves something
    assert_reversed_copies(train, n, ("el", "nd"))


def test_with_time_reversed_reverses_every_input_over_a_varying_window():
    """tiny_study's source never moves, so its el and nd are flat in time: use varying ones."""
    from acras_v1.dataset import WindowSet
    from acras_v1.models.cv import _with_time_reversed

    n, W = 3, 6
    x = random_windows(n, W)
    x = replace(x, nd=np.random.default_rng(1).uniform(0, 1, (n, W)).astype(np.float32))
    ws = WindowSet(x, np.arange(n, dtype=np.int8), np.arange(n, dtype=np.int8),
                   np.array(["a"] * n), np.arange(n, dtype=np.int64), np.array(["w"] * n),
                   np.arange(n, dtype=np.int8))
    both = _with_time_reversed(ws)
    assert len(both.y) == 2 * n
    for f in ("spec", "az", "el", "nd"):
        a = getattr(both.x, f)
        assert not np.array_equal(a[:n], a[:n, ::-1]), f  # varying, so the check can fail
        assert np.array_equal(a[n:], a[:n, ::-1]), f
        assert np.array_equal(a[:n], getattr(x, f)), f


def test_no_time_reversed_copies_when_augmentation_is_off(tiny_study, monkeypatch):
    cfg = replace(tiny_study, augment_time_reverse=False)
    fits = spy(monkeypatch, "acras_v1.models.baseline.BaselineModel.fit")
    run_cv("baseline", cfg, folds=[0])
    train_groups, val, _ = fold_split(0, cfg.n_groups)
    assert len(fits[0].args[1].y) == len(load_windows(cfg, train_groups).y)
    assert len(fits[0].args[2].y) == len(load_windows(cfg, [val]).y)


def test_val_day_slots_skip_faulty_station_days(tiny_study):
    d = date.fromisoformat(tiny_study.val_days[0])
    write_quality(tiny_study, [quality_row("ACRAS2-8", d, kind="val", fault=True)])
    s = [x for x in val_day_slots(range(tiny_study.n_groups), tiny_study)
         if utc_day(x.start_ts) == d]
    assert [x.station for x in s] == ["ACRAS1-8"] and all(x.kind == "val" for x in s)


def test_station_transfer_splits_by_group(tiny_study, monkeypatch):
    cfg = tiny_study
    tr, test = set(fold_split(0, cfg.n_groups)[0]), fold_split(0, cfg.n_groups)[2]
    fits = spy(monkeypatch, "acras_v1.models.baseline.BaselineModel.fit")
    counted = spy(monkeypatch, "acras_v1.background.day_none_counts")
    thr = spy(monkeypatch, "acras_v1.models.cv.threshold_for_far")
    scored = spy(monkeypatch, "acras_v1.models.cv.evaluate_segments")
    run_transfer("baseline", Filter(("ACRAS1-8",), None), Filter(("ACRAS2-8",), None), cfg,
                 folds=[0])
    assert set(fits[0].args[1].station) == {"ACRAS1-8"} and set(fits[0].args[1].group) <= tr
    assert set(fits[0].args[2].station) == {"ACRAS1-8"}
    assert counted and all(set(groups_of(c, cfg)) <= tr for c in counted)
    assert {c.args[1] for c in counted} == {"ACRAS1-8", "ACRAS2-8"}  # incl. the ACRAS2-8 map
    assert all(s.station == "ACRAS1-8" for s in thr[0].args[0])
    segs = scored[0].args[0]
    assert segs and all(s.station == "ACRAS2-8" and group_of(s, cfg) == test for s in segs)
    assert (cfg.results_dir() / "transfer_baseline_ACRAS1-8_to_ACRAS2-8.csv").exists()


def test_season_transfer_trains_on_one_season_and_tests_on_the_other(tiny_study, monkeypatch):
    cfg = tiny_study
    both = tuple(sorted(cfg.stations))
    fits = spy(monkeypatch, "acras_v1.models.baseline.BaselineModel.fit")
    thr = spy(monkeypatch, "acras_v1.models.cv.threshold_for_far")
    scored = spy(monkeypatch, "acras_v1.models.cv.evaluate_segments")
    df = run_transfer("baseline", Filter(both, "summer"), Filter(both, "winter"), cfg, folds=[0])
    assert len(df.query(FOLD_ROWS)) == 1
    assert {season_of(int(t)) for c in fits for ws in c.args[1:3] for t in ws.ts} == {"summer"}
    assert {season_of(int(s.ts[0])) for s in thr[0].args[0]} == {"summer"}
    assert {season_of(int(s.ts[0])) for s in scored[0].args[0]} == {"winter"}
    assert (cfg.results_dir() / "transfer_baseline_summer_to_winter.csv").exists()


def test_score_slots_never_scores_eval_days(tiny_study):
    b = load_bundle(train_final("baseline", tiny_study))
    ev = plan_eval_slots([date.fromisoformat(tiny_study.eval_days[0])], tiny_study)
    assert score_slots(b, ev, tiny_study) == []
    with pytest.raises(RuntimeError, match=tiny_study.eval_days[0]):
        score_slots(b, [replace(ev[0], kind="none")], tiny_study)


def test_score_slots_refuses_robustness_days(tiny_study):
    day = tiny_study.eval_days[0]
    cfg = replace(tiny_study, eval_days=tiny_study.eval_days[1:], robustness_days=(day,))
    slot = replace(plan_eval_slots([date.fromisoformat(day)], cfg)[0], kind="none")
    with pytest.raises(RuntimeError, match=day):
        score_slots(bundle_with(MeanModel()), [slot], cfg)


def test_score_slots_refuses_a_lead_in_on_an_eval_day(tiny_study):
    day_after = ts(tiny_study.eval_days[0]) + 86_400
    slot = SoundSlot("ACRAS1-8", day_after + 30, day_after + 900, "none")  # lead-in: day before
    with pytest.raises(RuntimeError, match=tiny_study.eval_days[0]):
        score_slots(bundle_with(MeanModel()), [slot], tiny_study)


def test_test_slots_lie_wholly_on_selected_days_of_the_test_group(tiny_study, monkeypatch):
    cfg = tiny_study
    sunday = ts(cfg.study_weeks_summer[1]) - 600  # 10 min before week 1 (group 1) starts
    thursday = date.fromisoformat(cfg.study_weeks_summer[0]) + timedelta(days=3)  # week 0
    night = ts(thursday.isoformat()) - 600  # Wednesday 23:50, crossing into Thursday
    crosses_week = SoundSlot("ACRAS1-8", sunday, sunday + 1200, "prop")
    onto_faulty = SoundSlot("ACRAS1-8", night, night + 1200, "prop")
    onto_healthy = SoundSlot("ACRAS2-8", night, night + 1200, "prop")
    save_slots(cfg, load_slots(cfg) + [crosses_week, onto_faulty, onto_healthy])
    write_quality(cfg, [quality_row("ACRAS1-8", thursday, fault=True)])
    scored = spy(monkeypatch, "acras_v1.models.cv.score_slots")
    run_cv("energy", cfg, folds=[0])  # test group 0, val group 1
    slots = {s for c in scored for s in c.args[1]}
    assert onto_healthy in slots
    assert crosses_week not in slots and onto_faulty not in slots


def test_score_slots_scores_only_slot_seconds_after_a_lead_in(tiny_study):
    day0 = ts(tiny_study.val_days[0])
    t0 = int(load_sound(tiny_study, "ACRAS1-8", day0, day0 + 86_400).t[0])
    slot = SoundSlot("ACRAS1-8", t0 + 600, t0 + 900, "none")
    [seg] = score_slots(bundle_with(MeanModel()), [slot], tiny_study)
    assert seg.ts[0] == slot.start_ts and seg.ts[-1] == slot.end_ts - 1
    assert np.isfinite(seg.scores).all()  # the lead-in gave even the first second its history


def test_train_final_writes_bundle(tiny_study):
    p = train_final("baseline", tiny_study)
    assert p == tiny_study.models_dir() / "final_baseline"
    assert (p / "meta.json").exists() and load_bundle(p).threshold > 0
    prov = load_bundle(p).provenance
    assert (prov["train_groups"], prov["threshold_groups"]) == ([0, 1, 2, 3], [4])
    assert "hard_negatives_mined" not in prov  # flags off: the provenance of before


def test_train_final_uses_the_given_factory(tiny_study):
    cfg = replace(tiny_study, cnn_max_epochs=1)
    p = train_final("crnn", cfg, make=EXPERIMENTS["x20b_crnn"])
    assert p == cfg.models_dir() / "final_crnn"
    b = load_bundle(p)
    assert b.kind == "crnn" and b.threshold > 0
    assert b.model.settings == CrnnSettings(bidirectional=True).as_dict()


def test_select_final_by_cv_recall(tiny_study):
    cfg = replace(tiny_study, cnn_max_epochs=1)
    for kind in ("baseline", "cnn"):
        train_final(kind, cfg)
    write_cv_means(cfg, {"baseline": 0.6, "cnn": 0.7})  # mean-row recall_core per cv_{kind}.csv
    b = load_bundle(select_final(cfg))
    assert b.kind == "cnn" and b.provenance["selected_by"]["baseline"]["recall_core"] == 0.6
    assert b.provenance["train_groups"] == [0, 1, 2, 3]
    write_cv_means(cfg, {"baseline": 0.7, "cnn": 0.7}, fa={"baseline": 0.5, "cnn": 0.9})
    assert load_bundle(select_final(cfg)).kind == "baseline"  # tie: lower mean FA/h


def test_select_final_force(tiny_study):
    cfg = replace(tiny_study, cnn_max_epochs=1)
    write_cv_means(cfg, {"baseline": 0.6, "cnn": 0.7})  # CV alone would pick the CNN
    with pytest.raises(ValueError, match="final_crnn"):
        select_final(cfg, force="crnn", reason="R52")  # no final_crnn bundle yet
    train_final("crnn", cfg)
    path = select_final(cfg, force="crnn", reason="R52")
    assert path == cfg.models_dir() / "final"
    b = load_bundle(path)
    assert b.kind == "crnn" and b.provenance["selected_by"] == {"forced": "crnn", "reason": "R52"}
    assert b.provenance["train_groups"] == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="unknown model kind 'rnn'"):
        select_final(cfg, force="rnn", reason="R52")


def test_select_final_refuses_a_partial_cv_table(tmp_cfg):
    write_cv_means(tmp_cfg, {"baseline": 0.6})
    write_cv_means(tmp_cfg, {"cnn": 0.9}, folds=1)  # as left by run_cv("cnn", cfg, folds=[0])
    with pytest.raises(ValueError, match=r"cv_cnn\.csv.*\[1, 2, 3, 4\]"):
        select_final(tmp_cfg)


# --- two-round fit with hard negatives (spec docs/v1_design/hard_negatives_design.md, 5.1-5.4) ---------


class Recorder:
    """make(cfg) -> a new MeanModel (scores by spectrum energy); `fits` holds (model, train, val)
    of every fit, in call order."""

    def __init__(self) -> None:
        self.models: list[MeanModel] = []
        self.fits: list[tuple[MeanModel, Any, Any]] = []

    def make(self, cfg: Config) -> MeanModel:
        m = MeanModel()
        m.fit = lambda train, val: self.fits.append((m, train, val))  # type: ignore[method-assign]
        self.models.append(m)
        return m


def fit_fold0(cfg: Config, side: Filter | None = None) -> tuple[Recorder, Any, dict, dict]:
    """(recorder, model, mining info, maps) of `fit_model` on fold 0, with the fold's maps."""
    study = _Study.load(cfg)
    train_groups, val, _ = fold_split(0, cfg.n_groups)
    side = side or _all_stations(cfg)
    maps = _fold_maps(study, train_groups, (side,))
    rec = Recorder()
    model, info = fit_model(study, rec.make, train_groups, val, side, maps, "baseline")
    return rec, model, info, maps


def test_fit_model_without_the_flag_fits_once_as_before(tiny_study):
    rec, model, info, _ = fit_fold0(tiny_study)
    train_groups, val, _ = fold_split(0, tiny_study.n_groups)
    assert len(rec.models) == 1 and model is rec.models[0] and info == {}
    [(_, train, early)] = rec.fits
    n = len(load_windows(tiny_study, train_groups).y)
    assert len(train.y) == 2 * n  # R40 copies
    assert_reversed_copies(train, n, ("spec",))
    assert len(early.y) == len(load_windows(tiny_study, [val]).y)


def test_fit_model_with_hard_negatives_refits_on_stored_plus_mined(tiny_study, monkeypatch):
    cfg = replace(tiny_study, hard_negatives=True, hard_neg_pool="all")
    scored = spy(monkeypatch, "acras_v1.models.cv.score_slots")
    rec, model, info, maps = fit_fold0(cfg)
    train_groups = fold_split(0, cfg.n_groups)[0]
    n, n_mined = len(load_windows(cfg, train_groups).y), sum(info["n_mined"].values())
    assert len(rec.models) == 2 and n_mined > 0 and model is rec.models[1]
    (m1, train1, early1), (m2, train2, early2) = rec.fits
    assert m1 is rec.models[0] and m2 is rec.models[1]  # round 2 is a fresh make(cfg)
    assert len(train2.y) == 2 * (n + n_mined) and early2 is early1  # same early-stopping windows
    assert_reversed_copies(train2, n + n_mined, ("spec", "az"))  # mined windows reversed too
    assert np.array_equal(train2.ts[:n], train1.ts[:n]) and not train2.y[n:n + n_mined].any()
    [call] = scored  # round 1 scores the training groups' val days, with the fold maps (R39)
    assert call.args[0].model is rec.models[0] and call.args[0].noise_maps is maps
    slots = call.args[1]
    assert {s.kind for s in slots} == {"val"}
    assert {group_of_day(utc_day(s.start_ts), cfg) for s in slots} == set(train_groups)


def test_fit_model_refuses_an_unknown_pool_before_round_1(tiny_study):
    cfg = replace(tiny_study, hard_negatives=True, hard_neg_pool="jets")
    study = _Study.load(cfg)
    train_groups, val, _ = fold_split(0, cfg.n_groups)
    rec = Recorder()
    with pytest.raises(ValueError, match="hard_neg_pool"):
        fit_model(study, rec.make, train_groups, val, _all_stations(cfg), {}, "baseline")
    assert rec.models == [] and rec.fits == []


def test_fit_model_mines_only_its_sides_val_days(tiny_study, monkeypatch):
    cfg = replace(tiny_study, hard_negatives=True, hard_neg_pool="all")
    side = Filter(("ACRAS1-8",), "summer")
    scored = spy(monkeypatch, "acras_v1.models.cv.score_slots")
    rec, _, info, _ = fit_fold0(cfg, side)
    assert set(info["n_mined"]) == {"ACRAS1-8"} and info["n_mined"]["ACRAS1-8"] > 0
    slots = scored[0].args[1]
    assert slots and all(side.keeps(s.station, s.start_ts) for s in slots)
    train2 = rec.fits[1][1]
    assert all(side.keeps(str(st), int(t)) for st, t in zip(train2.station, train2.ts,
                                                             strict=True))


def test_mined_windows_get_noise_density_when_the_site_option_is_on(tiny_study):
    cfg = replace(tiny_study, hard_negatives=True, hard_neg_pool="all", use_noise_density=True)
    rec, _, info, _ = fit_fold0(cfg)
    n = len(load_windows(cfg, fold_split(0, cfg.n_groups)[0]).y)
    n_mined = sum(info["n_mined"].values())
    assert n_mined and rec.fits[1][1].x.nd[n:n + n_mined].any()  # mined come back with nd 0


def test_train_final_records_the_mined_hard_negatives(tiny_study, monkeypatch):
    cfg = replace(tiny_study, hard_negatives=True, hard_neg_pool="all")
    scored = spy(monkeypatch, "acras_v1.models.cv.score_slots")
    p = train_final("energy", cfg)
    assert p == cfg.models_dir() / "final_energy_hn_all"
    mined = load_bundle(p).provenance["hard_negatives_mined"]
    assert mined["pool"] == "all" and sum(mined["n_mined"].values()) > 0
    # mining reads groups 0..n-2's val days, the threshold group n-1's after it
    assert {group_of_day(utc_day(s.start_ts), cfg) for s in scored[0].args[1]} == {0, 1, 2, 3}
    assert {group_of_day(utc_day(s.start_ts), cfg) for s in scored[1].args[1]} == {4}


# --- resumable tables, flag suffixes, NaN folds, pooled row --------------------------------------


def hand_rows() -> list[dict]:
    base = {"n_untracked": 0, "n_hit": 0, "n_hit_at_range": 0, "n_miss": 0}
    return [
        {"fold": "0", "threshold": 0.5, "n_core_passes": 4, "n_core_hit": 3, "n_false_alarm": 1,
         "n_wrong_type": 1, "scored_hours": 10.0, "recall_core": 0.75, "fa_per_hour": 0.2, **base},
        {"fold": "1", "threshold": 0.6, "n_core_passes": 6, "n_core_hit": 6, "n_false_alarm": 0,
         "n_wrong_type": 2, "scored_hours": 30.0, "recall_core": 1.0, "fa_per_hour": 2 / 30,
         **base},
    ]


def test_cv_table_has_a_pooled_row_with_intervals():
    from acras_v1.evaluate import poisson_interval, wilson_interval

    df = cv_table(hand_rows()).set_index("fold")
    assert list(df.index) == ["0", "1", "mean", "std", "pooled"]
    p = df.loc["pooled"]
    assert p["recall_core"] == pytest.approx(9 / 10) and p["fa_per_hour"] == pytest.approx(4 / 40)
    assert (p["recall_core_lo"], p["recall_core_hi"]) == pytest.approx(wilson_interval(9, 10))
    assert (p["fa_per_hour_lo"], p["fa_per_hour_hi"]) == pytest.approx(poisson_interval(4, 40.0))
    assert np.isnan(p["threshold"])
    assert df.loc["mean", "recall_core"] == pytest.approx(0.875)  # mean row stays a fold mean


def test_run_suffix_names_the_training_flags(tmp_cfg):
    assert run_suffix(tmp_cfg) == ""
    assert run_suffix(replace(tmp_cfg, use_noise_density=True)) == "_nd"
    assert run_suffix(replace(tmp_cfg, augment_time_reverse=False)) == "_norev"
    both = replace(tmp_cfg, use_noise_density=True, augment_time_reverse=False)
    assert run_suffix(both) == "_nd_norev"


@pytest.mark.parametrize("flags, suffix", [
    ({}, ""),
    ({"hard_negatives": True}, "_hn_jet"),
    ({"hard_negatives": True, "hard_neg_pool": "all"}, "_hn_all"),
    ({"hard_neg_pool": "all"}, ""),  # the pool means nothing without hard_negatives
    ({"cnn_motion": True}, "_mo"),
    ({"use_noise_density": True, "augment_time_reverse": False, "hard_negatives": True,
      "hard_neg_pool": "all", "cnn_motion": True}, "_nd_norev_hn_all_mo"),
])
def test_run_suffix_names_every_flag(tmp_cfg, flags, suffix):
    assert run_suffix(replace(tmp_cfg, **flags)) == suffix


def test_check_flags_rejects_other_hard_negative_flags(tmp_cfg, tmp_path):
    b = bundle_with(MeanModel(), provenance={"augment_time_reverse": True, "hard_negatives": False})
    _check_flags(b, tmp_path, tmp_cfg)  # the keys a pre-flag bundle lacks read as defaults
    with pytest.raises(ValueError, match="hard_negatives"):
        _check_flags(b, tmp_path, replace(tmp_cfg, hard_negatives=True))


def test_default_flags_keep_the_default_file_names(tiny_study):
    run_cv("energy", tiny_study, folds=[0])
    assert (tiny_study.results_dir() / "cv_energy.csv").exists()
    assert train_final("baseline", tiny_study) == tiny_study.models_dir() / "final_baseline"


def test_flagged_runs_write_suffixed_names(tiny_study):
    cfg = replace(tiny_study, augment_time_reverse=False)
    run_cv("energy", cfg, folds=[0])
    both = tuple(sorted(cfg.stations))
    run_transfer("energy", Filter(both, "summer"), Filter(both, "winter"), cfg, folds=[0])
    assert (cfg.results_dir() / "cv_energy_norev.csv").exists()
    assert (cfg.results_dir() / "transfer_energy_summer_to_winter_norev.csv").exists()
    assert not (cfg.results_dir() / "cv_energy.csv").exists()
    assert train_final("baseline", cfg) == cfg.models_dir() / "final_baseline_norev"
    prov = load_bundle(cfg.models_dir() / "final_baseline_norev").provenance
    assert prov["augment_time_reverse"] is False


def test_select_final_reads_and_writes_suffixed_names(tiny_study):
    cfg = replace(tiny_study, cnn_max_epochs=1, augment_time_reverse=False)
    for kind in ("baseline", "cnn"):
        train_final(kind, cfg)
    write_cv_means(cfg, {"baseline": 0.6, "cnn": 0.7}, suffix="_norev")
    assert select_final(cfg) == cfg.models_dir() / "final_norev"
    assert load_bundle(cfg.models_dir() / "final_norev").kind == "cnn"


@pytest.mark.parametrize(
    ("flags", "suffix", "key"),
    [({"use_noise_density": True}, "_nd", "use_noise_density"),
     ({"augment_time_reverse": False}, "_norev", "augment_time_reverse")],
)
def test_select_final_refuses_a_bundle_trained_with_other_flags(tiny_study, flags, suffix, key):
    cfg = replace(tiny_study, cnn_max_epochs=1)
    flagged = replace(cfg, **flags)
    for kind in ("baseline", "cnn"):  # default-flag bundles, filed under the flagged names
        shutil.copytree(train_final(kind, cfg), flagged.models_dir() / f"final_{kind}{suffix}")
    write_cv_means(flagged, {"baseline": 0.6, "cnn": 0.7}, suffix=suffix)
    with pytest.raises(ValueError, match=key):
        select_final(flagged)


def test_a_failing_last_fold_keeps_the_earlier_rows(tiny_study, monkeypatch):
    from acras_v1.models import cv

    real, calls = cv._fit_bundle, []

    def fail_in_fold_3(*a, **kw):
        calls.append(1)
        if len(calls) == 4:
            raise RuntimeError("fold 3 died")
        return real(*a, **kw)

    monkeypatch.setattr(cv, "_fit_bundle", fail_in_fold_3)
    with pytest.raises(RuntimeError, match="fold 3 died"):
        run_cv("energy", tiny_study, folds=[0, 1, 2, 3])
    saved = pd.read_csv(tiny_study.results_dir() / "cv_energy.csv", dtype={"fold": str})
    assert list(saved["fold"]) == ["0", "1", "2", "mean", "std", "pooled"]


def test_a_partial_run_replaces_its_fold_and_keeps_the_others(tiny_study):
    path = tiny_study.results_dir() / "cv_energy.csv"
    full = run_cv("energy", tiny_study)
    path.write_text(full.assign(threshold=full["threshold"].where(
        full["fold"] != "2", 123.0)).to_csv(index=False))
    df = run_cv("energy", tiny_study, folds=[2])
    folds = df.query(FOLD_ROWS).set_index("fold")
    assert list(folds.index) == ["0", "1", "2", "3", "4"]
    assert folds.loc["2", "threshold"] != 123.0  # replaced by the new run
    assert folds.loc["0", "threshold"] == pytest.approx(
        full.set_index("fold").loc["0", "threshold"])  # kept
    assert df.set_index("fold").loc["mean", "scored_hours"] == pytest.approx(
        folds["scored_hours"].mean())  # recomputed over the merged rows


def test_cv_cli_parses_folds(tiny_study):
    from acras_v1.cli import build_parser

    p = build_parser()
    assert p.parse_args(["cv", "--model", "energy"]).folds is None
    assert p.parse_args(["cv", "--model", "energy", "--folds", "0,2", "--folds", "4"]).folds == [
        0, 2, 4]
    assert p.parse_args(["transfer", "--model", "energy", "--folds", "1"]).folds == [1]


def test_cv_cli_runs_only_the_given_folds(tiny_study):
    from acras_v1.cli import _cmd_cv, build_parser

    args = build_parser().parse_args(["cv", "--model", "energy", "--folds", "1"])
    assert _cmd_cv(args, tiny_study) == 0
    saved = pd.read_csv(tiny_study.results_dir() / "cv_energy.csv", dtype={"fold": str})
    assert list(saved["fold"][:1]) == ["1"] and len(saved.query(FOLD_ROWS)) == 1


def test_a_fold_without_scorable_core_passes_is_refused_and_warned(tiny_study, caplog):
    write_cv_means(tiny_study, {"baseline": 0.6, "cnn": 0.7})
    path = tiny_study.results_dir() / "cv_cnn.csv"
    df = pd.read_csv(path, dtype={"fold": str})
    df.loc[df["fold"] == "2", "recall_core"] = np.nan
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match=r"folds \[2\]"):
        select_final(tiny_study)


def test_run_cv_warns_about_a_nan_fold(tiny_study, monkeypatch, caplog):
    from acras_v1.models import cv

    real = cv.evaluate_segments
    monkeypatch.setattr(cv, "evaluate_segments",
                        lambda *a, **kw: {**real(*a, **kw), "recall_core": float("nan")})
    with caplog.at_level(logging.WARNING, logger="acras_v1.models.cv"):
        run_cv("energy", tiny_study, folds=[0])
    assert "fold 0" in caplog.text and "NaN" in caplog.text


# --- CLI -------------------------------------------------------------------------------------


def test_cv_cli_writes_results(tiny_study):
    from acras_v1.cli import _cmd_cv, build_parser

    assert _cmd_cv(build_parser().parse_args(["cv", "--model", "energy"]), tiny_study) == 0
    saved = pd.read_csv(tiny_study.results_dir() / "cv_energy.csv")
    assert len(saved) == tiny_study.n_groups + 3  # folds, mean, std, pooled


def test_transfer_cli_station_check(tiny_study):
    from acras_v1.cli import _cmd_transfer, build_parser

    args = build_parser().parse_args(
        ["transfer", "--model", "energy", "--train-station", "ACRAS2-8",
         "--test-station", "ACRAS1-8"])
    assert _cmd_transfer(args, tiny_study) == 0
    assert (tiny_study.results_dir() / "transfer_energy_ACRAS2-8_to_ACRAS1-8.csv").exists()


def test_model_commands_registered_and_out_of_order(monkeypatch, tmp_path, caplog):
    from acras_v1.cli import main

    monkeypatch.setenv("ACRAS_DATA_DIR", str(tmp_path))
    assert main(["cv", "--model", "baseline"]) == 1 and "acras-v1 build-passes" in caplog.text
    assert main(["train-final", "--model", "cnn"]) == 1
    assert main(["transfer", "--model", "cnn", "--train", "summer", "--test", "winter"]) == 1


def test_train_final_cli_exp_picks_a_crnn_variant(tiny_study, monkeypatch, caplog):
    from acras_v1.cli import _cmd_train_final, build_parser
    from acras_v1.models import cv

    calls: list[tuple] = []
    monkeypatch.setattr(cv, "train_final",  # never a real training run
                        lambda kind, cfg, make=None: calls.append((kind, make)) or Path("b"))

    def train_final_cli(*flags: str) -> int:
        return _cmd_train_final(build_parser().parse_args(["train-final", *flags]), tiny_study)

    assert train_final_cli("--model", "cnn", "--exp", "x20b_crnn") == 2  # kind mismatch
    assert "--exp" in caplog.text
    assert train_final_cli("--model", "crnn", "--exp", "x22a_cnn_mo") == 2  # kind mismatch
    assert train_final_cli("--model", "crnn", "--exp", "x0_cnn") == 2  # not a final experiment
    assert train_final_cli("--model", "crnn", "--exp", "x99_crnn") == 2  # not registered
    assert calls == []
    assert train_final_cli("--model", "crnn", "--exp", "x20b_crnn") == 0
    assert train_final_cli("--model", "crnn") == 0
    assert calls == [("crnn", EXPERIMENTS["x20b_crnn"]), ("crnn", None)]


def select_final_args(*flags: str):
    from acras_v1.cli import build_parser

    return build_parser().parse_args(["select-final", *flags])


def test_select_final_cli_needs_cv_results(tmp_cfg, caplog):
    from acras_v1.cli import _cmd_select_final

    assert _cmd_select_final(select_final_args(), tmp_cfg) == 1
    assert "acras-v1 cv --model baseline" in caplog.text


def test_select_final_cli_reports_a_partial_cv_table(tmp_cfg, caplog):
    from acras_v1.cli import _cmd_select_final

    write_cv_means(tmp_cfg, {"baseline": 0.6})
    write_cv_means(tmp_cfg, {"cnn": 0.9}, folds=1)
    for kind in ("baseline", "cnn"):
        (tmp_cfg.models_dir() / f"final_{kind}").mkdir(parents=True)
    assert _cmd_select_final(select_final_args(), tmp_cfg) == 1
    assert "cv_cnn.csv" in caplog.text


def test_select_final_cli_force_skips_the_cv_tables(tmp_cfg, caplog):
    from acras_v1.cli import _cmd_select_final

    args = select_final_args("--force", "crnn", "--reason", "R52")
    assert (args.force, args.reason) == ("crnn", "R52")
    assert _cmd_select_final(args, tmp_cfg) == 1  # no CV table is asked for, the bundle is
    assert "final_crnn" in caplog.text and "acras-v1 cv" not in caplog.text
    assert _cmd_select_final(select_final_args("--force", "crnn"), tmp_cfg) == 2
    assert "--force and --reason" in caplog.text


@pytest.mark.parametrize("flags", [["--train", "summer"], ["--test", "winter"]])
def test_transfer_cli_season_flags_come_in_pairs(tiny_study, caplog, flags):
    from acras_v1.cli import _cmd_transfer, build_parser

    args = build_parser().parse_args(["transfer", "--model", "energy", *flags])
    assert _cmd_transfer(args, tiny_study) == 2
    assert "--train and --test" in caplog.text
    assert not list(tiny_study.results_dir().glob("transfer_*"))


def test_train_final_cli_exp_applies_the_arm_flags(tiny_study, monkeypatch):
    from acras_v1.cli import _cmd_train_final, build_parser
    from acras_v1.models import cv

    seen = []
    monkeypatch.setattr(cv, "train_final",
                        lambda kind, cfg, make=None: seen.append((kind, cfg)) or Path("b"))
    args = build_parser().parse_args(["train-final", "--model", "cnn", "--exp", "x22b_cnn_hn_jet"])
    assert _cmd_train_final(args, tiny_study) == 0
    assert seen[0][0] == "cnn" and seen[0][1].hard_negatives


def test_promote_writes_models_final_from_a_flagged_bundle(tiny_study):
    cfg = replace(tiny_study, cnn_max_epochs=1)
    flagged = replace(cfg, hard_negatives=True)
    path = train_final("cnn", flagged)
    assert path == cfg.models_dir() / "final_cnn_hn_jet"
    out = select_final(flagged, force="cnn", reason="R56", promote=True)
    assert out == cfg.models_dir() / "final"
    assert load_bundle(out).provenance["selected_by"] == {"forced": "cnn", "reason": "R56"}


def test_promote_needs_force_and_reason(tmp_cfg):
    with pytest.raises(ValueError, match="promote"):
        select_final(tmp_cfg, promote=True)
    with pytest.raises(ValueError, match="promote"):
        select_final(tmp_cfg, force="cnn", promote=True)


def test_select_final_cli_promote_needs_force_and_reason(tmp_cfg, caplog):
    from acras_v1.cli import _cmd_select_final

    assert _cmd_select_final(select_final_args("--promote"), tmp_cfg) == 2
    assert _cmd_select_final(select_final_args("--force", "cnn", "--promote"), tmp_cfg) == 2
