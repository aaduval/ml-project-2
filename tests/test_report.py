import logging
import shutil
from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from helpers import spy, ts

from acras.evaluate import TRUTH_COLS, ScoredSegment
from acras.models.cv import train_final
from acras.report import (
    evaluate_days,
    heldout_curve,
    make_figures,
    paired_cv,
    unmatched_for_review,
)
from acras.research.curves import LEVELS


def cv_frame(**metrics: list[float]) -> pd.DataFrame:
    """A CV table: fold rows 0..n-1 with these metrics, then mean and std rows paired_cv skips."""
    folds = pd.DataFrame({"fold": [str(i) for i in range(len(next(iter(metrics.values()))))],
                          **metrics})
    junk = pd.DataFrame([{"fold": f, **dict.fromkeys(metrics, 9.0)} for f in ("mean", "std")])
    return pd.concat([folds, junk], ignore_index=True)


def evaluate_cli(cfg, *flags: str) -> int:
    from acras.cli import _cmd_evaluate_days, build_parser

    return _cmd_evaluate_days(build_parser().parse_args(["evaluate-days", *flags]), cfg)


def held_out_split(cfg):
    """cfg with its last eval day moved to the robustness days."""
    e = cfg.eval_days
    return replace(cfg, eval_days=e[:-1], robustness_days=e[-1:])


def test_evaluate_days_rows(tiny_study_with_eval):
    cfg = tiny_study_with_eval
    df = evaluate_days(train_final("baseline", cfg), cfg)
    assert set(df.columns) >= {"station", "day", "period", "split", "recall_core", "fa_per_hour",
                               "n_core_passes", "n_false_alarm", "scored_hours"}
    assert {"recall_0_3", "recall_3_5", "recall_5_10"} <= set(df.columns)  # R43 bands
    assert len(df) == len(cfg.eval_days) * 2 * 2  # stations x day/night
    assert set(df["day"]) == set(cfg.eval_days) and set(df["split"]) == {"eval"}
    for name in ("eval", "eval_passes", "eval_events", "curve"):
        assert (cfg.results_dir() / f"{name}_baseline.csv").exists()
    passes = pd.read_csv(cfg.results_dir() / "eval_passes_baseline.csv")
    assert {"engine", "band", "detected", "period", "split"} <= set(passes.columns)


def test_periods_split_seconds_and_passes_by_utc_hour(tiny_study_with_eval):
    cfg = tiny_study_with_eval  # sound 05:00-06:05 UTC, the aircraft at 05:05
    df = evaluate_days(train_final("baseline", cfg), cfg).set_index(["station", "day", "period"])
    for st in cfg.stations:
        for day in cfg.eval_days:
            night, day_ = df.loc[(st, day, "night")], df.loc[(st, day, "day")]
            assert day_["scored_hours"] == pytest.approx(300 / 3600)  # 06:00-06:05
            assert 0.9 < night["scored_hours"] < 1.0  # less the first seconds' missing history
            assert (night["n_core_passes"], day_["n_core_passes"]) == (1, 0)


def test_robustness_days_reported_separately(tiny_study_with_eval, monkeypatch):
    cfg = held_out_split(tiny_study_with_eval)
    curve = spy(monkeypatch, "acras.report.heldout_curve")
    df = evaluate_days(train_final("baseline", cfg), cfg)
    rob = df["split"] == "robustness"
    assert rob.sum() == 2 * 2 and set(df.loc[rob, "day"]) == set(cfg.robustness_days)
    [call] = curve
    days = {datetime.fromtimestamp(int(s.ts[0]), UTC).date().isoformat() for s in call.args[0]}
    assert days == set(cfg.eval_days)  # the curve pools eval-split days only


def test_heldout_curve(tiny_study_with_eval):
    cfg = tiny_study_with_eval
    evaluate_days(train_final("baseline", cfg), cfg)
    c = pd.read_csv(cfg.results_dir() / "curve_baseline.csv")
    assert {"threshold", "n_core_hit", "n_core_passes", "recall_core", "fa_per_hour",
            "fa_per_day", "fa_per_day_daytime"} <= set(c.columns)
    assert len(c) > 1 and c["threshold"].is_monotonic_increasing


def test_heldout_curve_counts_false_alarms_per_day(tmp_cfg):
    t0 = ts("2025-06-25T04:00:00Z")
    scores = np.zeros(4 * 3600, dtype=np.float32)
    for start in (600, 2400, 9000):  # alarms at 04:10 and 04:40 (night) and 06:30 (day)
        scores[start : start + 10] = 1.0
    seg = ScoredSegment("ACRAS1-8", t0 + np.arange(scores.size), scores,
                        np.zeros(scores.size, dtype=bool))
    c = heldout_curve([seg], pd.DataFrame(columns=TRUTH_COLS), tmp_cfg).set_index("threshold")
    top = c.loc[1.0]
    assert top["fa_per_hour"] == pytest.approx(3 / 4)
    assert top["fa_per_day"] == pytest.approx(3 / 4 * 24)  # all 4 hours
    assert top["fa_per_day_daytime"] == pytest.approx(1 / 2 * 24)  # 06:00-08:00 only


def test_paired_cv_differences():
    a = cv_frame(recall_core=[0.5, 0.6], fa_per_hour=[1.0, 0.8])
    b = cv_frame(recall_core=[0.7, 0.6], fa_per_hour=[0.9, 0.9])
    d = paired_cv(a, b).set_index("fold")
    assert d.loc["mean", "recall_core"] == pytest.approx(0.1)
    assert d.loc["std", "recall_core"] == pytest.approx(0.1414, abs=1e-3)
    assert d.loc["0", "fa_per_hour"] == pytest.approx(-0.1)
    with pytest.raises(ValueError, match="folds"):
        paired_cv(a, cv_frame(recall_core=[0.7], fa_per_hour=[0.9]))


def test_review_list_only_unmatched(tiny_study_with_eval):
    cfg = tiny_study_with_eval
    path = train_final("baseline", cfg)
    with pytest.raises(FileNotFoundError, match="acras evaluate-days --model baseline"):
        unmatched_for_review(path, cfg, n=5)  # it never scores held-out days itself
    evaluate_days(path, cfg)
    r = unmatched_for_review(path, cfg, n=5)
    assert set(r["outcome"]) <= {"untracked", "false_alarm"} and len(r) <= 5
    events = pd.read_csv(cfg.results_dir() / "eval_events_baseline.csv")
    assert len(r) == min(5, events["outcome"].isin(["untracked", "false_alarm"]).sum())
    assert {"station", "start_utc", "end_utc"} <= set(r.columns)


def test_review_list_cli_writes_the_manual_check(tiny_study_with_eval, caplog):
    from acras.cli import _cmd_review_list, build_parser

    cfg = tiny_study_with_eval
    path = train_final("baseline", cfg)
    evaluate_days(path, cfg)

    def review_list(*flags: str) -> int:
        return _cmd_review_list(build_parser().parse_args(["review-list", *flags]), cfg)

    assert review_list() == 1 and "acras select-final" in caplog.text  # no models/final yet
    assert review_list("--model-dir", str(path)) == 0
    assert (cfg.results_dir() / "manual_check.csv").exists()


def test_evaluate_days_cli_reads_the_held_out_days_once(tiny_study_with_eval, monkeypatch,
                                                         caplog):
    cfg = tiny_study_with_eval
    train_final("baseline", cfg)
    scored = spy(monkeypatch, "acras.report._score_slot")
    assert evaluate_cli(cfg, "--model", "baseline") == 0
    n = len(scored)
    assert n == 2 * len(cfg.eval_days) and (cfg.results_dir() / "curve_baseline.csv").exists()
    assert evaluate_cli(cfg, "--model", "baseline") == 1
    assert len(scored) == n  # refused before any held-out sound is read
    assert "eval_baseline.csv" in caplog.text and "--force" in caplog.text
    caplog.clear()
    assert evaluate_cli(cfg, "--model", "baseline", "--force") == 0 and len(scored) == 2 * n
    assert any(r.levelno == logging.WARNING and "eval_baseline.csv" in r.getMessage()
               for r in caplog.records)


def test_evaluate_days_cli_names_train_final_for_a_missing_bundle(tiny_study_with_eval, caplog):
    assert evaluate_cli(tiny_study_with_eval, "--model", "crnn") == 1
    assert "acras train-final --model crnn" in caplog.text
    with pytest.raises(SystemExit):
        evaluate_cli(tiny_study_with_eval, "--model", "energy")  # no final energy bundle


def test_make_figures_draws_the_supervisors_graph(tiny_study_with_eval, monkeypatch):
    cfg = held_out_split(tiny_study_with_eval)
    evaluate_days(train_final("baseline", cfg), cfg)
    res = cfg.results_dir()
    for name in ("eval", "eval_passes", "curve"):  # a second model; no crnn files
        shutil.copy(res / f"{name}_baseline.csv", res / f"{name}_cnn.csv")
    drawn = spy(monkeypatch, "acras.report.plot_curves")
    paths = make_figures(cfg)
    [call] = drawn
    curves, points, png = call.args
    assert set(curves) == set(points) == {"baseline", "cnn"}
    c, curve = curves["baseline"], pd.read_csv(res / "curve_baseline.csv")
    assert list(c["target_fa_day"]) == list(LEVELS)
    assert set(zip(c["fa_day"], c["recall_core"], strict=True)) <= set(
        zip(curve["fa_per_day"], 100 * curve["recall_core"], strict=True))  # per day, in %
    ev = pd.read_csv(res / "eval_baseline.csv").query("split == 'eval'")
    fa_day = 24 * (ev["n_false_alarm"] + ev["n_wrong_type"]).sum() / ev["scored_hours"].sum()
    assert points["baseline"]["fa_day"] == pytest.approx(fa_day)
    assert points["baseline"]["recall_core"] == pytest.approx(
        100 * ev["n_core_hit"].sum() / ev["n_core_passes"].sum())
    assert png == cfg.report_dir() / "figures" / "detection_curve.png" and png.exists()
    assert {p.name for p in paths} >= {
        "detection_curve.png", "recall_by_band.png", "table_station_season.csv",
        "table_period.csv", "table_band.csv", "table_engine.csv"}
    period = pd.read_csv(res / "table_period.csv")
    assert set(zip(period["model"], period["split"], period["period"], strict=True)) == {
        (m, s, p) for m in ("baseline", "cnn") for s in ("eval", "robustness")
        for p in ("day", "night")}


def test_make_figures_writes_the_paired_cv_table(tmp_cfg):
    tmp_cfg.results_dir().mkdir(parents=True)
    for kind, recall in (("baseline", [0.5, 0.6]), ("cnn", [0.7, 0.6]), ("energy", [0.2, 0.3])):
        cv_frame(recall_core=recall, fa_per_hour=[1.0, 0.8]).to_csv(
            tmp_cfg.results_dir() / f"cv_{kind}.csv", index=False)
    assert make_figures(tmp_cfg) == [tmp_cfg.results_dir() / "table_cv.csv"]
    t = pd.read_csv(tmp_cfg.results_dir() / "table_cv.csv", dtype={"fold": str}).set_index("fold")
    assert list(t.index) == ["0", "1", "mean", "std", "energy_mean"]
    assert t.loc["mean", "recall_core"] == pytest.approx(0.1)
    assert t.loc["energy_mean", "recall_core"] == 9.0  # the energy table's own mean row


def test_figures_cli_with_nothing_to_draw(tmp_cfg, caplog):
    from acras.cli import _cmd_figures, build_parser

    assert _cmd_figures(build_parser().parse_args(["figures"]), tmp_cfg) == 1
    assert "acras evaluate-days" in caplog.text
