from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from helpers import MeanModel, bundle_with, quality_row, spy, ts, write_quality

from acras.config import season_of
from acras.dataset import fold_split, load_windows, week_groups
from acras.detector import load_bundle
from acras.download import (
    SoundSlot,
    load_slots,
    load_sound,
    plan_eval_slots,
    save_slots,
)
from acras.models.cv import (
    Filter,
    run_cv,
    run_transfer,
    score_slots,
    select_final,
    train_final,
    val_day_slots,
)

FOLD_ROWS = "fold != 'mean' and fold != 'std'"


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
    cfg, recall: dict[str, float], fa: dict[str, float] | None = None, folds: int | None = None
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
            cfg.results_dir() / f"cv_{kind}.csv", index=False)


def test_cv_has_one_row_per_fold(tiny_study):
    df = run_cv("baseline", tiny_study)
    folds = df.query(FOLD_ROWS)
    assert len(folds) == tiny_study.n_groups and "recall_core" in df
    assert {"n_core_passes", "n_core_hit", "n_false_alarm", "n_wrong_type", "scored_hours",
            "threshold"} <= set(df.columns)
    assert list(df["fold"].iloc[-2:]) == ["mean", "std"]
    assert df.set_index("fold").loc["mean", "scored_hours"] == pytest.approx(
        folds["scored_hours"].mean())
    assert folds["n_core_passes"].sum() > 0  # truth reaches the test slots
    assert len(pd.read_csv(tiny_study.results_dir() / "cv_baseline.csv")) == len(df)


def test_noise_maps_use_training_groups_only(tiny_study, monkeypatch):
    for k in range(tiny_study.n_groups):
        seen = spy(monkeypatch, "acras.background.day_none_counts")
        run_cv("baseline", tiny_study, folds=[k])
        train = set(fold_split(k, tiny_study.n_groups)[0])
        assert {g for c in seen for g in groups_of(c, tiny_study)} == train


def test_threshold_uses_val_group_val_days_only(tiny_study, monkeypatch):
    seen = spy(monkeypatch, "acras.models.cv.threshold_for_far")
    run_cv("baseline", tiny_study)
    assert len(seen) == tiny_study.n_groups
    for k, call in enumerate(seen):
        val = fold_split(k, tiny_study.n_groups)[1]
        segs = call.args[0]
        assert segs and all(
            group_of(s, tiny_study) == val and utc_day(s.ts[0]).isoformat() in tiny_study.val_days
            for s in segs
        )


def test_training_windows_carry_fold_noise_density(tiny_study, monkeypatch):
    fits = spy(monkeypatch, "acras.models.baseline.BaselineModel.fit")
    run_cv("baseline", replace(tiny_study, use_noise_density=True))
    assert fits and all(c.args[1].x.nd.any() and c.args[2].x.nd.any() for c in fits)


def test_site_free_training_windows_have_no_noise_density(tiny_study, monkeypatch):
    fits = spy(monkeypatch, "acras.models.baseline.BaselineModel.fit")
    run_cv("baseline", tiny_study, folds=[0])
    assert fits and not any(c.args[1].x.nd.any() or c.args[2].x.nd.any() for c in fits)


@pytest.mark.parametrize("augment", [True, False])
def test_time_reversed_copies_only_for_training_windows(tiny_study, monkeypatch, augment):
    cfg = replace(tiny_study, augment_time_reverse=augment)
    fits = spy(monkeypatch, "acras.models.baseline.BaselineModel.fit")
    run_cv("baseline", cfg, folds=[0])
    train_groups, val, _ = fold_split(0, cfg.n_groups)
    train, early = fits[0].args[1], fits[0].args[2]
    n = len(load_windows(cfg, train_groups).y)
    assert len(train.y) == (2 if augment else 1) * n
    assert len(early.y) == len(load_windows(cfg, [val]).y)  # early stopping sees no copies
    if augment:
        assert np.array_equal(train.x.spec[n:], train.x.spec[:n, ::-1])
        assert np.array_equal(train.x.az[n:], train.x.az[:n, ::-1])
        assert np.array_equal(train.y[n:], train.y[:n])
        assert np.array_equal(train.ts[n:], train.ts[:n])


def test_val_day_slots_skip_faulty_station_days(tiny_study):
    d = date.fromisoformat(tiny_study.val_days[0])
    write_quality(tiny_study, [quality_row("ACRAS2-8", d, kind="val", fault=True)])
    s = [x for x in val_day_slots(range(tiny_study.n_groups), tiny_study)
         if utc_day(x.start_ts) == d]
    assert [x.station for x in s] == ["ACRAS1-8"] and all(x.kind == "val" for x in s)


def test_station_transfer_splits_by_group(tiny_study, monkeypatch):
    cfg = tiny_study
    tr, test = set(fold_split(0, cfg.n_groups)[0]), fold_split(0, cfg.n_groups)[2]
    fits = spy(monkeypatch, "acras.models.baseline.BaselineModel.fit")
    counted = spy(monkeypatch, "acras.background.day_none_counts")
    thr = spy(monkeypatch, "acras.models.cv.threshold_for_far")
    scored = spy(monkeypatch, "acras.models.cv.evaluate_segments")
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
    fits = spy(monkeypatch, "acras.models.baseline.BaselineModel.fit")
    thr = spy(monkeypatch, "acras.models.cv.threshold_for_far")
    scored = spy(monkeypatch, "acras.models.cv.evaluate_segments")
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
    scored = spy(monkeypatch, "acras.models.cv.score_slots")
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


def test_select_final_refuses_a_partial_cv_table(tmp_cfg):
    write_cv_means(tmp_cfg, {"baseline": 0.6})
    write_cv_means(tmp_cfg, {"cnn": 0.9}, folds=1)  # as left by run_cv("cnn", cfg, folds=[0])
    with pytest.raises(ValueError, match=r"cv_cnn\.csv.*\[1, 2, 3, 4\]"):
        select_final(tmp_cfg)


# --- CLI -------------------------------------------------------------------------------------


def test_cv_cli_writes_results(tiny_study):
    from acras.cli import _cmd_cv, build_parser

    assert _cmd_cv(build_parser().parse_args(["cv", "--model", "energy"]), tiny_study) == 0
    saved = pd.read_csv(tiny_study.results_dir() / "cv_energy.csv")
    assert len(saved) == tiny_study.n_groups + 2  # folds, mean, std


def test_transfer_cli_station_check(tiny_study):
    from acras.cli import _cmd_transfer, build_parser

    args = build_parser().parse_args(
        ["transfer", "--model", "energy", "--train-station", "ACRAS2-8",
         "--test-station", "ACRAS1-8"])
    assert _cmd_transfer(args, tiny_study) == 0
    assert (tiny_study.results_dir() / "transfer_energy_ACRAS2-8_to_ACRAS1-8.csv").exists()


def test_model_commands_registered_and_out_of_order(monkeypatch, tmp_path, caplog):
    from acras.cli import main

    monkeypatch.setenv("ACRAS_DATA_DIR", str(tmp_path))
    assert main(["cv", "--model", "baseline"]) == 1 and "acras build-passes" in caplog.text
    assert main(["train-final", "--model", "cnn"]) == 1
    assert main(["transfer", "--model", "cnn", "--train", "summer", "--test", "winter"]) == 1


def test_select_final_cli_needs_cv_results(tmp_cfg, caplog):
    from acras.cli import _cmd_select_final

    assert _cmd_select_final(None, tmp_cfg) == 1 and "acras cv --model baseline" in caplog.text


def test_select_final_cli_reports_a_partial_cv_table(tmp_cfg, caplog):
    from acras.cli import _cmd_select_final

    write_cv_means(tmp_cfg, {"baseline": 0.6})
    write_cv_means(tmp_cfg, {"cnn": 0.9}, folds=1)
    for kind in ("baseline", "cnn"):
        (tmp_cfg.models_dir() / f"final_{kind}").mkdir(parents=True)
    assert _cmd_select_final(None, tmp_cfg) == 1
    assert "cv_cnn.csv" in caplog.text


@pytest.mark.parametrize("flags", [["--train", "summer"], ["--test", "winter"]])
def test_transfer_cli_season_flags_come_in_pairs(tiny_study, caplog, flags):
    from acras.cli import _cmd_transfer, build_parser

    args = build_parser().parse_args(["transfer", "--model", "energy", *flags])
    assert _cmd_transfer(args, tiny_study) == 2
    assert "--train and --test" in caplog.text
    assert not list(tiny_study.results_dir().glob("transfer_*"))
