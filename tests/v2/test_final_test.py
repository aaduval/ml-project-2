"""The final scoring, on scenes whose answers are known by hand."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from acras_v2 import final_test as ft
from acras_v2.evaluation import day_counts, evaluate_tables
from acras_v2.final_model import averaged, smoothed
from acras_v2.labels import LABELS_VERSION
from v2.test_evaluation import OTHER, STATION, N, P, Scene, seq

DAYS = ("2026-01-10", "2026-01-20", "2026-01-30")


def table(p, t0=0, station=STATION):
    return pd.DataFrame({"station": station, "t": t0 + np.arange(len(p)), "probability": p})


def scene(days=DAYS, stations=(STATION, OTHER)):
    """Every station-day: a passage at 0.9, one at 0.5, and a false alarm at 0.7."""
    s = Scene()
    for day in days:
        for st in stations:
            s.add(
                seq((N, 200), (P, 20), (N, 200), (P, 20), (N, 405)),
                seq((0.01, 200), (0.9, 20), (0.01, 200), (0.5, 20), (0.01, 200), (0.7, 5), (0.01, 200)),
                station=st,
                day=day,
            )
            s.passage(200, 219, station=st, day=day)
            s.passage(420, 439, station=st, day=day)
    return s.tables()


def test_the_average_is_taken_on_the_log_odds_and_over_shared_seconds():
    d = averaged([table([0.5, 0.9, 0.5]), table([0.5, 0.1])])
    assert d["t"].tolist() == [0, 1]
    np.testing.assert_allclose(d["x"], 0, atol=1e-12)


def test_the_smoothing_uses_the_past_only_and_starts_again_after_a_break():
    d = pd.concat([table([0.5, 0.9, 0.5]), table([0.1], t0=10)], ignore_index=True)
    x = smoothed(averaged([d]), 2)["probability"].to_numpy()
    half = 1 / (1 + np.exp(-np.log(9) / 2))
    np.testing.assert_allclose(x, [0.5, half, half, 0.1])


def test_day_counts_at_fixed_thresholds_agree_with_the_evaluation():
    det, lab, pas = scene()
    c = day_counts(det, lab, pas, thresholds=[0.4, 0.6, 0.8])
    for i, th in enumerate((0.4, 0.6, 0.8)):
        r = evaluate_tables(det, lab, pas, threshold=th)
        assert c.false_alarms[:, :, i].sum() == r.n_false_alarms
        assert c.detected()[1][:, i].sum() == round(r.passage_recall * r.n_passages)
    with pytest.raises(ValueError, match="increasing"):
        day_counts(det, lab, pas, thresholds=[0.8, 0.4])


def test_each_fold_model_keeps_its_own_thresholds_on_the_test_days():
    det, lab, pas = scene()
    # rates aimed at: 1 then 5. Model a: 0.8 then 0.4. Model b: 0.6 then 0.4
    counts = [day_counts(det, lab, pas, thresholds=t[::-1]) for t in ([0.8, 0.4], [0.6, 0.4])]
    strict, loose = ft.at_fixed_thresholds(counts, [1.0, 5.0], draws=50)
    assert strict["found_models"] == [0.5, 0.5] and loose["found"] == 1
    assert strict["false_alarms_models"] == [0, 1] and strict["false_alarms"] == 0.5 and loose["false_alarms"] == 1
    assert strict["found_interval"] == [0.5, 0.5]  # every day is the same
    assert ft.found_by_group(counts, [1.0, 5.0], "station")[STATION] == {"passages": 6, "found": [0.5, 1.0]}


def test_a_station_day_can_be_left_out():
    det, lab, pas = scene()
    out = {(OTHER, DAYS[1])}
    c = day_counts(ft._without(det, out, "t"), ft._without(lab, out, "t"), ft._without(pas, out, "start_t"))
    assert c.station_days.sum() == 5 and len(c.passages) == 10


@pytest.fixture
def frozen(tmp_path):
    """A frozen model of one member, its detections of the test days, and the label tables on disk."""
    det, lab, pas = scene()
    day = pd.to_datetime(DAYS).astype("datetime64[s]").astype(np.int64)
    for st in (STATION, OTHER):
        (tmp_path / "labels" / st).mkdir(parents=True)
        for d, t0 in zip(DAYS, day, strict=True):
            t = t0 + np.arange(86_400)
            whole = lab[(lab["station"] == st) & (lab["t"] // 86_400 == t0 // 86_400)].set_index("t").reindex(t)
            whole["station"], whole["label"] = st, whole["label"].fillna(N).astype(np.int8)
            whole.reset_index(names="t").to_parquet(tmp_path / "labels" / st / f"{d}.parquet")
            mine = pas[(pas["station"] == st) & (pas["start_t"] // 86_400 == t0 // 86_400)]
            mine.to_parquet(tmp_path / "labels" / st / f"{d}_passages.parquet")
    folder = tmp_path / "data" / "detections" / "net"
    folder.mkdir(parents=True)
    for k in range(5):
        det.to_parquet(folder / f"fold{k}.parquet")
    one = {"members": ["net"], "thresholds": [[0.8, 0.8, 0.6, 0.3, 0.3]] * 5, "platt": {"shift": 0.0, "slope": 1.0}}
    model = {
        "test_days": list(DAYS),
        "labels_version": LABELS_VERSION,
        "rates": [1.0, 2.0, 5.0, 10.0, 20.0],
        "span_s": ft.SPAN_S,
        "models": {"final": one},
    }
    (tmp_path / "frozen.json").write_text(json.dumps(model))
    return tmp_path


def paths(root, result="result.json"):
    return root / "frozen.json", root / result, root / "data", root / "labels"


def test_the_test_days_are_scored_once_from_any_folder(frozen):
    r = ft.score_test_days(*paths(frozen))["models"]["final"]
    assert r["passages"] == 12 and r["passages_without_sound"] == 0
    assert (frozen / "data" / "SCORED").read_text() == (frozen / "result.json").read_text()
    for name in ("result.json", "another_folder.json"):
        with pytest.raises(FileExistsError, match="once"):
            ft.score_test_days(*paths(frozen, name))


def test_a_crash_before_the_end_leaves_nothing_behind(frozen, monkeypatch):
    real = ft.score_model
    monkeypatch.setattr(ft, "score_model", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        ft.score_test_days(*paths(frozen))
    monkeypatch.setattr(ft, "score_model", real)
    assert ft.score_test_days(*paths(frozen))


def change(root, fold, keep):
    f = root / "data" / "detections" / "net" / f"fold{fold}.parquet"
    d = pd.read_parquet(f)
    d[keep(d)].to_parquet(f)


def test_incomplete_detections_stop_the_scoring(frozen):
    change(frozen, 3, lambda d: np.arange(len(d)) != 7)
    with pytest.raises(ValueError, match="fold 3: not the same seconds"):
        ft.score_test_days(*paths(frozen))
    for k in range(5):  # a whole station-day missing everywhere
        change(frozen, k, lambda d: ~((d["station"] == OTHER) & (d["t"] > d["t"].max() - 86_400)))
    with pytest.raises(ValueError, match="missing or unexpected"):
        ft.score_test_days(*paths(frozen))
    assert not (frozen / "data" / "SCORED").exists()


def test_a_missing_label_table_stops_the_scoring(frozen):
    (frozen / "labels" / OTHER / f"{DAYS[0]}.parquet").unlink()
    with pytest.raises(UserWarning, match="no label tables"):
        ft.score_test_days(*paths(frozen))


def test_labels_made_after_the_freeze_are_refused(frozen):
    path = frozen / "frozen.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"labels_version": "other"}))
    with pytest.raises(ValueError, match="labels changed"):
        ft.score_test_days(*paths(frozen))
