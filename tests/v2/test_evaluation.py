"""Seam 2: evaluation. Tiny hand-made detections, label and passage tables whose answers are known by hand.
Unless stated, the scenes cover a single station-day. Very short scenes use tolerance_s=0, so that
their false alarms may sit close to a passage."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from acras_v2.evaluation import (
    ALL_STATIONS,
    COMMON,
    EVERY_RUN,
    MERGED,
    MERGED_MIN_3,
    AlarmRule,
    _alarms,
    day_counts,
    evaluate,
    evaluate_tables,
    load_labels,
)
from acras_v2.schema import DONT_CARE, NEGATIVE, PASSAGE_COLUMNS, POSITIVE

P, N, D = POSITIVE, NEGATIVE, DONT_CARE
DAY = "2026-01-15"
STATION = "ACRAS1-8"
OTHER = "ACRAS2-8"
DISTANCES = ("prop_dist_m", "any_dist_m", "jet_dist_m", "heli_dist_m", "unknown_dist_m")


def day_start(day: str) -> int:
    return int(pd.Timestamp(day, tz="UTC").timestamp())


def seq(*parts: tuple[float, int]) -> np.ndarray:
    """seq((N, 3), (P, 2)) -> [N, N, N, P, P]."""
    return np.concatenate([np.full(n, v, dtype=np.float64) for v, n in parts])


class Scene:
    """Hand-made label, passage and detection tables, built from segments of consecutive seconds."""

    def __init__(self) -> None:
        self.labels: list[pd.DataFrame] = []
        self.detections: list[pd.DataFrame] = []
        self.passages: list[dict] = []

    def add(self, labels, probs=None, *, start=0, station=STATION, day=DAY, **dists) -> Scene:
        """Seconds day + start, start + 1, ... probs None: no detection rows; a NaN in probs: no row that second."""
        labels = np.asarray(labels).astype(np.int8)
        n = labels.size
        t = day_start(day) + start + np.arange(n, dtype=np.int64)
        table = {"station": station, "t": t, "label": labels, "passage_id": np.full(n, -1, dtype=np.int32)}
        for c in DISTANCES:
            table[c] = np.broadcast_to(np.asarray(dists.get(c, np.nan), dtype=np.float32), n).copy()
        table["ground_ignored"] = np.zeros(n, dtype=bool)
        self.labels.append(pd.DataFrame(table))
        if probs is not None:
            p = np.broadcast_to(np.asarray(probs, dtype=np.float64), n)
            ok = ~np.isnan(p)
            self.detections.append(pd.DataFrame({"station": station, "t": t[ok], "probability": p[ok]}))
        return self

    def passage(self, start: int, end: int, *, station=STATION, day=DAY) -> Scene:
        t0 = day_start(day)
        self.passages.append(
            {
                "station": station,
                "passage_id": len(self.passages),
                "icao24": "4b1234",
                "type_designator": "C172",
                "description": "L1P",
                "engine": "piston",
                "start_t": t0 + start,
                "end_t": t0 + end,
                "duration_s": end - start + 1,
                "min_dist_m": 1000.0,
                "truncated": False,
            }
        )
        return self

    def tables(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        det = pd.concat(self.detections, ignore_index=True)
        lab = pd.concat(self.labels, ignore_index=True)
        return det, lab, pd.DataFrame(self.passages, columns=list(PASSAGE_COLUMNS))

    def evaluate(self, **kwargs):
        """The scenes use alarms of one second, so each run of seconds is an alarm unless a rule is given."""
        return evaluate_tables(*self.tables(), **({"rule": EVERY_RUN} | kwargs))


def fa_per_day_at(result, threshold: float, station: str = ALL_STATIONS) -> float:
    c = result.curve
    row = c[(c["station"] == station) & np.isclose(c["threshold"], threshold)]
    assert len(row) == 1, f"threshold {threshold} not in the curve"
    return float(row["false_alarms_per_day"].iloc[0])


def two_passages_scene() -> Scene:
    """300 s: passage 1 (50-59, prob 0.9), passage 2 (150-159, prob 0.2), two false alarm spikes at 0.5."""
    labels = seq((N, 50), (P, 10), (N, 90), (P, 10), (N, 140))
    probs = seq((0.0, 50), (0.9, 10), (0.0, 90), (0.2, 10), (0.0, 140))
    probs[100] = probs[200] = 0.5
    return Scene().add(labels, probs).passage(50, 59).passage(150, 159)


def run_scene(missing_second: bool = False, dont_care_second: bool = False) -> Scene:
    """300 s of negative frames: a 60 s run at 0.8 (seconds 100-159) and ten 1 s spikes at 0.3 (enough of them for
    the quantile thresholds to land on 0.3)."""
    labels = seq((N, 300))
    probs = seq((0.0, 100), (0.8, 60), (0.0, 140))
    probs[np.arange(170, 290, 12)] = 0.3
    if missing_second:
        probs[130] = np.nan
    if dont_care_second:
        labels[130] = D
    return Scene().add(labels, probs)


def test_two_passages_one_detected_gives_passage_recall_one_half():
    r = two_passages_scene().evaluate()
    # The spikes give 2 false alarms per day up to 0.5, so the operating threshold lies above 0.5
    assert 0.5 < r.operating_threshold <= 0.9
    assert r.passage_recall == 0.5
    assert r.n_passages == 2 and r.n_unscorable_passages == 0
    assert r.n_false_alarms == 0
    assert r.frame_recall == 0.5


def test_60_s_run_over_negative_frames_is_one_false_alarm():
    r = run_scene().evaluate()
    assert fa_per_day_at(r, 0.8) == 1.0
    # Below 0.3 the spikes add 2 false alarms, so the operating threshold sits in (0.3, 0.8]
    assert 0.3 < r.operating_threshold <= 0.8
    assert r.n_false_alarms == 1 and r.false_alarms_per_day == 1.0
    top = r.top_false_alarms
    assert len(top) == 1
    t0 = day_start(DAY)
    assert (top["start_t"].iloc[0], top["end_t"].iloc[0]) == (t0 + 100, t0 + 159)
    assert top["duration_s"].iloc[0] == 60 and top["max_probability"].iloc[0] == 0.8


def test_missing_second_splits_the_run_into_two_false_alarms():
    r = run_scene(missing_second=True).evaluate()
    assert r.station_days_heard < 1  # the missing second was not listened to
    assert fa_per_day_at(r, 0.8) == pytest.approx(2.0 / r.station_days_heard)
    r = run_scene(missing_second=True).evaluate(target_false_alarms_per_day=2.1)
    assert r.n_false_alarms == 2
    assert sorted(r.top_false_alarms["duration_s"]) == [29, 30]


def test_run_within_30_s_of_a_dont_care_frame_is_not_a_false_alarm():
    assert fa_per_day_at(run_scene(dont_care_second=True).evaluate(), 0.8) == 0.0


def test_dont_care_frames_change_no_metric():
    base = two_passages_scene().add(seq((N, 5), (D, 3), (N, 5)), 0.0, start=400)
    rng = np.random.default_rng(0)
    probs = rng.uniform(0, 1, 100)
    probs[:10] = 1.0
    extra = two_passages_scene().add(seq((N, 5), (D, 3), (N, 5)), 0.0, start=400)
    extra.add(np.full(100, D), probs, start=1000)  # separate time range, same day
    a, b = base.evaluate(), extra.evaluate()
    for name in ("average_precision", "passage_recall", "n_false_alarms", "false_alarms_per_day", "coverage"):
        assert getattr(a, name) == getattr(b, name), name
    assert a.operating_threshold == b.operating_threshold
    pd.testing.assert_frame_equal(a.curve, b.curve)
    assert a.average_precision < 1.0  # the scene is not trivial


def test_perfect_detector_has_average_precision_one():
    labels = seq((N, 30), (D, 5), (P, 20), (D, 5), (N, 40))
    probs = np.where(labels == P, 1.0, 0.0)
    probs[labels == D] = np.random.default_rng(1).uniform(0, 1, 10)
    r = Scene().add(labels, probs).passage(35, 54).evaluate(threshold=0.5)
    assert r.average_precision == 1.0
    assert r.passage_recall == 1.0
    assert r.n_false_alarms == 0


def test_false_alarms_per_day_divides_by_the_station_days_heard():
    spike = seq((0.0, 3), (0.7, 1), (0.0, 3), (0.7, 1), (0.0, 2))  # two 1 s false alarms over 10 s
    one = spike.copy()
    one[7] = 0.0
    s = Scene()
    s.add(seq((N, 10)), one, day="2026-01-15")  # station 1, day 1: 1 false alarm
    s.add(seq((N, 10)), spike, day="2026-01-16")  # station 1, day 2: 2 false alarms
    s.add(seq((N, 10)), 0.0, station=OTHER, day="2026-01-15")  # station 2, day 1: none
    s.add(seq((N, 10)), None, station=OTHER, day="2026-01-16")  # station 2, day 2: labels without detections
    r = s.evaluate(target_false_alarms_per_day=10.0)
    assert r.n_station_days == 4 and r.station_days_heard == 3  # the day without any detection was not listened to
    assert fa_per_day_at(r, 0.7) == 3 / 3
    assert fa_per_day_at(r, 0.7, STATION) == 3 / 2
    assert fa_per_day_at(r, 0.7, OTHER) == 0.0
    by = r.by_station.set_index("station")
    assert by.loc[STATION, "n_days"] == 2 and by.loc[OTHER, "n_days"] == 1


def test_a_day_half_heard_counts_as_half_a_day():
    probs = seq((0.0, 3), (0.7, 1), (0.0, 6))
    probs[5:] = np.nan  # no detection for the last half: missing sound
    r = Scene().add(seq((N, 10)), probs).evaluate(target_false_alarms_per_day=10.0)
    assert r.station_days_heard == 0.5
    assert fa_per_day_at(r, 0.7) == 1 / 0.5


def test_a_partly_downloaded_day_counts_by_the_seconds_heard():
    # The whole day is labelled (flights are complete) but only 6 hours were downloaded: a quarter of a day
    probs = np.full(86_400, np.nan)
    probs[: 6 * 3600] = 0.0
    probs[100] = 0.7
    r = Scene().add(np.full(86_400, N), probs).evaluate(target_false_alarms_per_day=10.0)
    assert r.station_days_heard == 0.25
    assert fa_per_day_at(r, 0.7) == 1 / 0.25


def test_operating_threshold_respects_the_target():
    # One contiguous span: spikes at 0.2, 0.4, 0.6, 0.8 over negative frames, then a passage at 0.9
    labels = seq((N, 20), (P, 10), (N, 2))
    probs = seq((0.0, 20), (0.9, 10), (0.0, 2))
    probs[[3, 7, 11, 15]] = [0.2, 0.4, 0.6, 0.8]
    r = Scene().add(labels, probs).passage(20, 29).evaluate(target_false_alarms_per_day=2.0, tolerance_s=0)
    assert 0.4 < r.operating_threshold <= 0.6
    assert r.false_alarms_per_day == 2.0
    all_rows = r.curve[r.curve["station"] == ALL_STATIONS]
    assert (all_rows.loc[all_rows["threshold"] >= r.operating_threshold, "false_alarms_per_day"] <= 2.0).all()
    assert all_rows.loc[all_rows["threshold"] < r.operating_threshold, "false_alarms_per_day"].iloc[-1] > 2.0
    # At 0 the runs merge into one before and one after the passage: 2 again, yet 0 is not the operating threshold
    assert fa_per_day_at(r, 0.0) == 2.0
    assert r.passage_recall == 1.0


def test_no_threshold_reaching_the_target_warns_and_uses_the_highest():
    probs = seq((0.0, 3), (1.0, 1), (0.0, 3), (1.0, 1), (0.0, 2))
    with pytest.warns(UserWarning, match="no threshold"):
        r = Scene().add(seq((N, 10)), probs).evaluate()
    assert r.operating_threshold == 1.0
    assert r.false_alarms_per_day == 2.0


def test_recall_vs_distance_on_a_hand_made_case():
    s = Scene()
    s.add(np.full(10, P), [1, 1, 1, 0, 1, 1, 0, 0, 0, 0], prop_dist_m=seq((500, 4), (1500, 4), (2500, 2)))
    s.add(np.full(4, D), [1, 1, 0, 0], start=20, prop_dist_m=6500)  # between detection sphere and far radius
    s.add(np.full(5, N), 0.0, start=40)  # no propeller aircraft: not in the table
    s.add(np.full(5, N), 0.0, start=60, prop_dist_m=11_000)  # beyond the last edge
    r = s.passage(0, 9).evaluate(tolerance_s=0)
    assert 0.0 < r.operating_threshold <= 1.0  # the two negative segments are false alarms at 0
    rd = r.recall_vs_distance.set_index("dist_lo_m")
    assert rd["n_frames"].tolist() == [4, 4, 2, 0, 0, 0, 4, 0, 0, 0]
    np.testing.assert_allclose(rd["recall"], [0.75, 0.5, 0.0] + [np.nan] * 3 + [0.5] + [np.nan] * 3)
    assert rd.loc[0.0, "bin"] == "[0, 1000)"


def test_passage_without_detection_rows_is_unscorable():
    s = two_passages_scene()
    s.add(np.full(10, P), None, start=500).passage(500, 509)
    r = s.evaluate()
    assert r.n_unscorable_passages == 1 and r.n_passages == 2
    assert r.passage_recall == 0.5


def test_coverage_counts_non_dont_care_labelled_frames_with_a_detection():
    probs = seq((0.0, 8), (np.nan, 2))
    s = Scene().add(np.full(10, N), probs).add(np.full(5, D), None, start=20)
    det, lab, pas = s.tables()
    t0 = day_start(DAY)
    stray = pd.DataFrame({"station": ["NOWHERE", STATION], "t": [t0, t0 + 50_000], "probability": [0.5, 0.5]})
    r = evaluate_tables(pd.concat([det, stray], ignore_index=True), lab, pas)
    assert r.coverage == 0.8
    assert r.n_frames == 8


def test_breakdown_per_condition():
    s = Scene()
    for day, passage_prob in (("2026-01-15", 0.9), ("2026-01-16", 0.1), ("2026-01-17", 0.9)):
        probs = seq((0.0, 5), (passage_prob, 5), (0.0, 10))
        if day == "2026-01-16":
            probs[15] = 0.6  # false alarm below the operating threshold
        if day == "2026-01-17":
            probs[17] = 0.95  # false alarm above it
        s.add(seq((N, 5), (P, 5), (N, 10)), probs, day=day).passage(5, 9, day=day)
    conditions = {"2026-01-15": "sunny", date(2026, 1, 16): "rain"}  # 2026-01-17 is missing
    r = s.evaluate(target_false_alarms_per_day=0.4, tolerance_s=0, day_conditions=conditions)
    assert 0.6 < r.operating_threshold <= 0.9
    bc = r.by_condition.set_index("condition")
    assert bc.index.tolist() == ["rain", "sunny", "unknown"]
    assert bc["n_days"].tolist() == [1, 1, 1]
    assert bc["passage_recall"].tolist() == [0.0, 1.0, 1.0]
    assert bc["n_false_alarms"].tolist() == [0, 0, 1]
    assert bc["false_alarms_per_day"].tolist() == [0.0, 0.0, 1.0]
    assert bc["n_frames"].tolist() == [20, 20, 20]
    assert r.by_station["n_passages"].tolist() == [3]


def test_top_false_alarms_sorted_and_limited():
    s = Scene()  # three runs of negative frames separated by missing seconds
    s.add(np.full(3, N), [0.5, 0.7, 0.6], start=100, any_dist_m=[4000, 3000, np.nan], heli_dist_m=[np.nan, 2500, 2600])
    s.add(np.full(2, N), [0.9, 0.8], start=200, any_dist_m=[1000, 1200], jet_dist_m=[1000, 1200])
    s.add(np.full(4, N), 0.4, start=300)
    r = s.evaluate(target_false_alarms_per_day=3.0, top_k=2)
    assert r.n_false_alarms == 3
    top = r.top_false_alarms
    t0 = day_start(DAY)
    assert top["start_t"].tolist() == [t0 + 200, t0 + 100]
    assert top["max_probability"].tolist() == [0.9, 0.7]
    assert top["duration_s"].tolist() == [2, 3]
    np.testing.assert_allclose(top["min_any_dist_m"], [1000, 3000])
    np.testing.assert_allclose(top["min_jet_dist_m"], [1000, np.nan])
    np.testing.assert_allclose(top["min_heli_dist_m"], [np.nan, 2500])
    assert top["station"].tolist() == [STATION, STATION]


def test_load_labels_and_evaluate_read_the_label_files(tmp_path):
    s = two_passages_scene()
    s.add(seq((N, 86_400 - 300)), start=300)  # label tables on disk cover the whole day
    s.add(seq((N, 20)), 0.0, station=OTHER).add(seq((N, 86_400 - 20)), start=20, station=OTHER)
    det, lab, pas = s.tables()
    for station in (STATION, OTHER):
        folder = tmp_path / station
        folder.mkdir()
        lab[lab["station"] == station].to_parquet(folder / f"{DAY}.parquet")
        pas[pas["station"] == station].to_parquet(folder / f"{DAY}_passages.parquet")
    labels, passages = load_labels([date.fromisoformat(DAY)], labels_dir=tmp_path)
    assert len(labels) == len(lab) and len(passages) == len(pas)
    with pytest.warns(UserWarning, match="1 station-days"):  # 2026-01-16 has no label table
        r = evaluate(det, [DAY, "2026-01-16"], stations=[STATION], labels_dir=tmp_path)
    assert r.n_station_days == 1
    expected = evaluate_tables(det, lab[lab["station"] == STATION], pas[pas["station"] == STATION])
    assert r.summary() == expected.summary()
    lab[lab["station"] == STATION].iloc[:-1].to_parquet(tmp_path / STATION / f"{DAY}.parquet")
    with pytest.raises(ValueError, match="whole day"):
        load_labels([DAY], labels_dir=tmp_path)


def test_row_order_and_categorical_stations_do_not_matter():
    s = two_passages_scene().add(seq((N, 20)), 0.3, station=OTHER)
    det, lab, pas = s.tables()
    shuffled_det = det.sample(frac=1.0, random_state=0).astype({"station": "category"})
    shuffled_lab = lab.sample(frac=1.0, random_state=1)
    a, b = evaluate_tables(det, lab, pas), evaluate_tables(shuffled_det, shuffled_lab, pas)
    assert a.summary() == b.summary()
    pd.testing.assert_frame_equal(a.curve, b.curve)


def test_duplicate_detection_rows_raise():
    det, lab, pas = run_scene().tables()
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_tables(pd.concat([det, det.iloc[:1]], ignore_index=True), lab, pas)


def test_summary_holds_the_scalar_numbers():
    summary = two_passages_scene().evaluate().summary()
    for name in ("average_precision", "operating_threshold", "passage_recall", "frame_recall"):
        assert isinstance(summary[name], float)
    assert summary["n_unscorable_passages"] == 0 and summary["coverage"] == 1.0


def always_on_scene() -> Scene:
    """1000 s always at 0.9, with a passage at 500-519."""
    return Scene().add(seq((N, 500), (P, 20), (N, 480)), 0.9).passage(500, 519)


def test_always_on_detector_gets_false_alarms_on_both_sides_of_a_passage():
    r = always_on_scene().evaluate(threshold=0.5)
    assert r.passage_recall == 1.0
    assert r.n_false_alarms == 2
    t0 = day_start(DAY)
    top = r.top_false_alarms.sort_values("start_t")
    assert top["start_t"].tolist() == [t0, t0 + 550]  # 30 s ignored on each side of the passage
    assert top["end_t"].tolist() == [t0 + 469, t0 + 999]
    assert r.negative_seconds_above_per_day == 980.0  # the tolerance does not hide them here
    # With one false alarm per day allowed, the only way out is to detect nothing
    assert always_on_scene().evaluate().passage_recall == 0.0


def test_tolerance_is_30_s_to_the_second():
    labels = seq((P, 10), (N, 100))  # last positive frame at second 9
    for second, expected in ((39, 0), (40, 1)):  # 30 s and 31 s after it
        probs = np.zeros(110)
        probs[second] = 0.9
        assert Scene().add(labels, probs).passage(0, 9).evaluate(threshold=0.5).n_false_alarms == expected


def test_tolerance_uses_labels_even_where_the_detector_gave_nothing():
    labels, probs = seq((N, 50), (D, 1), (N, 50)), np.zeros(101)
    probs[50] = np.nan  # no detection on the don't-care second
    probs[60] = 0.9
    assert Scene().add(labels, probs).evaluate(threshold=0.5).n_false_alarms == 0


def test_given_threshold_is_used_as_is():
    r = two_passages_scene().evaluate(threshold=0.15)
    assert r.operating_threshold == 0.15 and np.isnan(r.target_false_alarms_per_day)
    assert r.passage_recall == 1.0 and r.n_false_alarms == 2  # the two spikes at 0.5


def test_test_days_need_a_given_threshold(tmp_path):
    from acras_v2.models.training import load_split

    det, _, _ = two_passages_scene().tables()
    with pytest.raises(ValueError, match="fixed threshold"):
        evaluate(det, [load_split()["test"][0]], labels_dir=tmp_path)


def test_recall_by_engine_and_by_seen_or_unseen_aircraft():
    det, lab, pas = two_passages_scene().tables()
    pas["engine"], pas["icao24"] = ["piston", "turboprop"], ["aaaaaa", "bbbbbb"]
    r = evaluate_tables(det, lab, pas, threshold=0.7, known_aircraft={"bbbbbb"})  # only the first one is detected
    got = {(g.group_by, g.group): (g.n_passages, g.passage_recall) for g in r.by_passage_group.itertuples()}
    assert got == {("engine", "piston"): (1, 1.0), ("engine", "turboprop"): (1, 0.0), ("aircraft", "unseen"): (1, 1.0),
                   ("aircraft", "seen"): (1, 0.0)}  # fmt: skip


def test_operating_points_give_the_recall_for_each_false_alarm_rate():
    op = two_passages_scene().evaluate().operating_points.set_index("false_alarms_per_day")
    assert op.loc[1.0, "passage_recall"] == 0.5  # above the two spikes at 0.5
    assert op.loc[1.0, "negative_seconds_above_per_day"] == 0.0
    assert (op["passage_recall"].diff().dropna() >= 0).all()


def test_station_days_with_a_sensor_fault_are_not_scored(tmp_path, monkeypatch):
    scene = two_passages_scene().add(seq((N, 86_400 - 300)), start=300)  # whole days, as on disk
    _, lab, pas = scene.add(seq((N, 86_400)), 0.0, station=OTHER).tables()
    for station in (STATION, OTHER):
        (tmp_path / station).mkdir()
        lab[lab["station"] == station].to_parquet(tmp_path / station / f"{DAY}.parquet")
        pas[pas["station"] == station].to_parquet(tmp_path / station / f"{DAY}_passages.parquet")
    monkeypatch.setattr("acras_v2.evaluation.EXCLUDED_STATION_DAYS", {(OTHER, DAY)})
    assert set(load_labels([DAY], labels_dir=tmp_path)[0]["station"]) == {STATION}


# ------------------------------------------------------------------------------------------------ grouping into alarms


def _runs(above: np.ndarray, cont: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First and last index (inclusive) of every maximal run of consecutive seconds above threshold: the first way
    alarms were counted, kept here to check `_alarms`."""
    link = above[1:] & above[:-1] & cont[1:]  # frame i continues the run of frame i - 1
    start = above.copy()
    start[1:] &= ~link
    end = above.copy()
    end[:-1] &= ~link
    return np.flatnonzero(start), np.flatnonzero(end)


def alarms_at_half(scene: Scene, rule: AlarmRule) -> tuple[int, int]:
    """(false alarms, passages detected) at the highest threshold that keeps the seconds at 0.9 above it."""
    c = day_counts(*scene.tables(), tolerance_s=0, rule=rule)
    i = int(np.searchsorted(c.thresholds, 0.9))
    return int(c.false_alarms[:, :, i].sum()), int((c.passages["p_max"] >= c.thresholds[i]).sum())


@pytest.mark.parametrize(("gap", "merged"), [(1, 1), (5, 1), (6, 2)])
def test_alarms_at_most_5_s_apart_are_one_false_alarm(gap, merged):
    s = Scene().add(seq((N, 102 + gap)), seq((0.1, 50), (0.9, 1), (0.1, gap), (0.9, 1), (0.1, 50)))
    assert alarms_at_half(s, EVERY_RUN)[0] == 2
    assert alarms_at_half(s, MERGED)[0] == merged


def test_a_one_second_alarm_is_dropped_by_the_3_s_rule_for_false_alarms_and_for_passages():
    probs = seq((0.1, 50), (0.9, 1), (0.1, 60), (0.9, 1), (0.1, 60))
    s = Scene().add(seq((N, 100), (P, 30), (N, 42)), probs).passage(100, 129)
    assert alarms_at_half(s, EVERY_RUN) == (1, 1)
    assert alarms_at_half(s, MERGED) == (1, 1)
    assert alarms_at_half(s, MERGED_MIN_3) == (0, 0)


def test_the_3_s_are_counted_after_merging():
    s = Scene().add(seq((N, 103)), seq((0.1, 50), (0.9, 1), (0.1, 1), (0.9, 1), (0.1, 50)))
    assert alarms_at_half(s, MERGED_MIN_3)[0] == 1


def test_an_alarm_that_starts_before_the_passage_detects_it():
    s = Scene().add(seq((N, 50), (P, 30), (N, 50)), seq((0.1, 48), (0.9, 3), (0.1, 79))).passage(50, 79)
    assert alarms_at_half(s, MERGED_MIN_3)[1] == 1


@pytest.mark.parametrize(("gap", "found"), [(1, 1), (10, 1), (11, 0)])
def test_an_alarm_up_to_10_s_before_the_passage_detects_it_under_the_common_rule(gap, found):
    """gap: seconds from the last second of the alarm to the first second of the passage."""
    probs = seq((0.1, 50 - gap - 2), (0.9, 3), (0.1, gap + 29 + 50))
    s = Scene().add(seq((N, 50), (P, 30), (N, 50)), probs).passage(50, 79)
    assert alarms_at_half(s, COMMON)[1] == found
    assert alarms_at_half(s, MERGED_MIN_3)[1] == 0


def test_the_evaluation_and_the_day_counts_follow_the_same_rule():
    """Two bursts 4 s apart make one alarm that ends 8 s before the passage; a lone second makes none."""
    probs = seq((0.1, 100), (0.9, 2), (0.1, 4), (0.9, 2), (0.1, 92), (0.9, 1), (0.1, 99), (0.9, 5), (0.1, 225))
    s = Scene().add(seq((N, 312), (P, 30), (N, 188)), probs).passage(312, 341)
    for rule, expected in ((EVERY_RUN, (4, 0)), (COMMON, (2, 1))):
        r = s.evaluate(threshold=0.5, tolerance_s=0, rule=rule)
        assert (r.n_false_alarms, round(r.passage_recall * r.n_passages)) == expected
        assert alarms_at_half(s, rule) == expected
        at = r.operating_points.set_index("false_alarms_per_day").loc[2.0]
        assert at["passage_recall"] == expected[1]
    assert evaluate_tables(*s.tables(), threshold=0.5, tolerance_s=0).n_false_alarms == 2  # COMMON is the default


def test_without_merging_alarms_are_the_runs_of_consecutive_seconds():
    rng = np.random.default_rng(0)
    key = np.cumsum(rng.choice([1, 1, 1, 2, 7, 10**10], size=5_000))
    above = rng.random(key.size) > 0.5
    cont = np.r_[False, np.diff(key) == 1]
    for a, b in zip(_alarms(above, key, EVERY_RUN), _runs(above, cont), strict=True):
        assert np.array_equal(a, b)
