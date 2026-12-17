"""Research truth: CPA sound time, causal hits, the audible filter and flights (synthetic data)."""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from helpers import DAY, NOON, ST1, straight_track, ts, write_tracks

from acras_v1.config import CFG
from acras_v1.evaluate import (
    Event,
    ScoredSegment,
    events_from_scores,
    match_events,
    pass_outcomes,
    truth_passes,
)
from acras_v1.flights import build_passes
from acras_v1.geometry import apparent_geometry, interpolate_tracks, speed_of_sound
from acras_v1.labels import load_delta
from acras_v1.models.cv import truth_for_day
from acras_v1.research.truth import (
    EXTRA_COLS,
    enrich_truth,
    event_hits,
    flight_ids,
    is_audible,
    overlap_any,
    pass_table,
    peak_offsets,
    recall_counts,
    segment_days,
    sky_busy,
    truth_extras,
    week_of,
)

ST = ST1.name


def _passes_and_tracks(*tracks: pd.DataFrame):
    trk = pd.concat(tracks, ignore_index=True).assign(type_code="C172", callsign="T1")
    return trk, build_passes(trk, CFG), interpolate_tracks(trk, CFG.pass_gap_s)


def test_cpa_sound_ts_is_the_sound_second_of_minimum_slant():
    _, passes, tracks = _passes_and_tracks(straight_track(ST1, 1.0, 1500.0, 60.0, NOON, 600))
    delta = CFG.delay_offset_s[ST]
    truth = truth_passes(passes, tracks, ST1, CFG.default_temp_c, delta, CFG)
    ex = truth_extras(passes, tracks, ST1, CFG.default_temp_c, delta, CFG)
    assert list(ex.columns) == ["pass_id", "station", "min_slant_km", *EXTRA_COLS]
    row = ex.set_index("pass_id").loc[truth["pass_id"].iloc[0]]
    app = apparent_geometry(tracks, ST1, CFG.default_temp_c, delta)
    assert row["cpa_sound_ts"] == app["ts_sound"].iloc[int(app["slant_km"].argmin())]
    assert row["min_slant_km"] == truth["min_slant_km"].iloc[0]
    # sound of the closest point arrives slant / c + delta after it, within a second
    assert abs(row["cpa_sound_ts"] - (NOON + row["min_slant_km"] * 1000 / speed_of_sound(CFG.default_temp_c) + delta)) <= 1
    assert truth["arr_start"].iloc[0] <= row["cpa_sound_ts"] <= truth["arr_end"].iloc[0]
    assert row["icao24"] == "abc123" and row["type_code"] == "C172"
    # a PROP's class core is its truth core (5 km at >= 15 deg)
    assert (row["cls_core_start"], row["cls_core_end"]) == tuple(
        truth[["core_start", "core_end"]].iloc[0])


def test_class_core_uses_each_class_radius_without_elevation_cut():
    jet = straight_track(ST1, 4.0, 1000.0, 120.0, NOON, 600, cls="JET", icao24="jet001")
    heli = straight_track(ST1, 4.0, 1000.0, 40.0, NOON + 3000, 600, cls="HELI", icao24="hel001")
    _, passes, tracks = _passes_and_tracks(jet, heli)
    ex = truth_extras(passes, tracks, ST1, CFG.default_temp_c, 0.0, CFG).set_index("icao24")
    assert ex.loc["jet001", "cls_core_start"] > 0  # 4 km < 5 km JET core, elevation ~ 7 deg
    assert ex.loc["jet001", "in5_start"] == ex.loc["jet001", "cls_core_start"]
    assert ex.loc["hel001", "cls_core_start"] == -1  # never within the 3 km HELI core
    assert ex.loc["hel001", "in5_start"] > 0


def test_enrich_truth_joins_extras_per_station_day_and_checks_the_geometry(tmp_cfg):
    trk, passes, _ = _passes_and_tracks(straight_track(ST1, 1.0, 1500.0, 60.0, NOON, 600))
    write_tracks(tmp_cfg, trk)
    delta = load_delta(tmp_cfg)
    truth = truth_for_day(tmp_cfg, DAY, [ST], passes, delta)
    days = {DAY: {ST}}  # the runner's station-days (its slots'), with or without scored sound
    out = enrich_truth(truth, days, tmp_cfg, passes, delta)
    pd.testing.assert_frame_equal(out[truth.columns], truth)
    assert out["cpa_sound_ts"].dtype == np.int64 and (out["cpa_sound_ts"] > NOON).all()
    with pytest.raises(ValueError, match="min_slant_km"):
        enrich_truth(truth.assign(min_slant_km=truth["min_slant_km"] + 0.5), days, tmp_cfg,
                     passes, delta)
    with pytest.raises(ValueError, match="no extras"):
        enrich_truth(truth.assign(pass_id="nowhere"), days, tmp_cfg, passes, delta)
    with pytest.raises(ValueError, match="no extras"):  # its day not listed
        enrich_truth(truth, {DAY + timedelta(days=1): {ST}}, tmp_cfg, passes, delta)


def test_segment_days():
    seg = ScoredSegment(ST, NOON + 11 * 3600 + np.arange(7200), np.zeros(7200, np.float32),
                        np.zeros(7200, bool))
    assert segment_days([seg]) == {DAY: {ST}, DAY + timedelta(days=1): {ST}}


def test_overlap_any():
    got = overlap_any(np.array([10, 30]), np.array([20, 40]),
                      np.array([0, 20, 21, 25, 41, 0]), np.array([9, 20, 29, 30, 50, 100]))
    assert got.tolist() == [False, True, False, True, False, True]
    assert overlap_any(np.array([], int), np.array([], int), np.array([1]), np.array([2])).tolist() \
        == [False]


def _truth(cpa: int, arr=(NOON, NOON + 600), station: str = ST, cls: str = "PROP") -> pd.DataFrame:
    return pd.DataFrame([{
        "pass_id": f"{station}|p|{cpa}", "station": station, "cls": cls, "engine": "piston",
        "arr_start": arr[0], "arr_end": arr[1], "core_start": cpa - 30, "core_end": cpa + 30,
        "min_slant_km": 1.0, "elev_at_min_deg": 45.0, "band": "0-3", "core": cls == "PROP",
        "icao24": "p", "type_code": "C172", "cpa_sound_ts": cpa, "cls_core_start": cpa - 30,
        "cls_core_end": cpa + 30, "in5_start": cpa - 60, "in5_end": cpa + 60,
    }])


@pytest.mark.parametrize(("start", "end", "hit"), [
    (NOON + 200, NOON + 285, True),  # ends exactly at cpa - 15
    (NOON + 200, NOON + 284, False),
    (NOON + 335, NOON + 400, True),  # starts exactly at cpa + window_s + 15
    (NOON + 336, NOON + 400, False),
    (NOON + 290, NOON + 291, True),
])
def test_causal_hit_is_an_overlap_with_the_cpa_window(start, end, hit):
    truth = _truth(NOON + 300)
    core, causal = event_hits([Event(ST, start, end, 1.0)], truth, CFG)
    assert causal.tolist() == [hit]
    assert core.tolist() == [True]  # all inside the arrival interval
    other_station = event_hits([Event("ACRAS2-8", start, end, 1.0)], truth, CFG)
    assert not other_station[0].any() and not other_station[1].any()


def test_core_hit_is_what_evaluate_counts_as_detected():
    rng = np.random.default_rng(3)
    rows = [_truth(NOON + 300 + 900 * i, (NOON + 900 * i, NOON + 900 * i + 600))
            for i in range(20)]
    truth = pd.concat(rows, ignore_index=True)
    scores = np.zeros(20 * 900, np.float32)
    for i in rng.choice(scores.size - 5, 25, replace=False):
        scores[i:i + 5] = 1  # 5 s runs: events
    seg = ScoredSegment(ST, NOON + np.arange(scores.size), scores, np.zeros(scores.size, bool))
    events = events_from_scores(seg, 0.5, CFG)
    assert 0 < len(events)
    po = pass_outcomes(match_events(events, truth, [seg], CFG), truth, [seg], CFG)
    core, _ = event_hits(events, truth, CFG)
    assert core.tolist() == po["detected"].tolist()
    assert 0 < core.sum() < len(core)


def test_audible_drops_listed_core_passes_by_station_aircraft_and_overlap():
    truth = pd.concat([_truth(NOON + 300), _truth(NOON + 300, station="ACRAS2-8"),
                       _truth(NOON + 5000, (NOON + 4700, NOON + 5300))], ignore_index=True)
    inaudible = pd.DataFrame({"station": [ST, ST], "pass_id": ["x", "y"], "icao24": ["p", "p"],
                              "start_ts": [NOON + 250, NOON + 6000],
                              "end_ts": [NOON + 400, NOON + 7000]})
    assert is_audible(truth, inaudible).tolist() == [False, True, True]
    assert is_audible(truth, None).all()


def test_pass_table_and_recall_counts():
    truth = pd.concat([_truth(NOON + 300), _truth(NOON + 3000, (NOON + 2700, NOON + 3300))],
                      ignore_index=True)
    scores = np.zeros(3600, np.float32)
    scores[300:310] = 1  # causal hit on the first pass only
    seg = ScoredSegment(ST, NOON + np.arange(3600), scores, np.zeros(3600, bool))
    events = events_from_scores(seg, 0.5, CFG)
    pt = pass_table(events, truth, [seg], CFG, audible=np.array([True, False]))
    assert pt[["detected", "causal", "audible", "scorable"]].values.tolist() == [
        [True, True, True, True], [False, False, False, True]]
    c = recall_counts(pt)
    assert (c["n_core"], c["n_core_hit"], c["n_causal_hit"]) == (2, 1, 1)
    assert (c["n_audible"], c["n_audible_hit"], c["n_audible_causal_hit"]) == (1, 1, 1)


def test_flight_is_one_aircraft_whose_cpas_chain_within_pass_gap_s():
    t = pd.DataFrame({"icao24": ["a", "a", "a", "b"],
                      "cpa_sound_ts": [NOON, NOON + 100, NOON + 400, NOON + 20],
                      "station": [ST, "ACRAS2-8", ST, ST]})
    f = flight_ids(t, CFG.pass_gap_s)  # 120 s: both stations' passes of one passage
    assert f[0] == f[1] and len({f[0], f[2], f[3]}) == 3
    g = flight_ids(t, 60)
    assert g[0] != g[1]


@pytest.mark.parametrize(("start", "end", "hit"), [
    (NOON - 15, NOON - 10, True), (NOON - 16, NOON - 11, False),
    (NOON + 610, NOON + 615, True), (NOON + 611, NOON + 616, False)])
def test_core_hit_reaches_match_tol_s_around_the_arrival(start, end, hit):
    core, _ = event_hits([Event(ST, start, end, 1.0)], _truth(NOON + 300), CFG)
    assert core.tolist() == [hit]


def test_week_of_is_the_monday_of_the_utc_day():
    days = ["2026-07-13T00:00:00", "2026-07-19T23:59:59", "2026-07-20T00:00:00",
            "1970-01-01T12:00:00"]
    assert week_of(np.array([ts(d) for d in days])).tolist() == [
        "2026-07-13", "2026-07-13", "2026-07-20", "1969-12-29"]


def test_a_pass_over_midnight_keeps_the_later_days_copy(tmp_cfg):
    """As run.truth_views: tracks load from 600 s before each day, so the later day's copy of a
    pass with its CPA at 23:48 starts at 23:50 and its min slant is larger."""
    midnight = ts((DAY + timedelta(days=1)).isoformat())
    trk, passes, _ = _passes_and_tracks(
        straight_track(ST1, 1.0, 1500.0, 60.0, midnight - 720, 1200))
    write_tracks(tmp_cfg, trk)
    delta = load_delta(tmp_cfg)
    both = pd.concat([truth_for_day(tmp_cfg, d, [ST], passes, delta)
                      for d in (DAY, DAY + timedelta(days=1))], ignore_index=True)
    assert len(both) == 2 and both["min_slant_km"].iloc[1] > both["min_slant_km"].iloc[0] + 1
    truth = both.drop_duplicates(["station", "pass_id"], keep="last", ignore_index=True)
    out = enrich_truth(truth, {DAY: {ST}, DAY + timedelta(days=1): {ST}}, tmp_cfg, passes, delta)
    assert out["cpa_sound_ts"].iloc[0] >= midnight - 600


def test_peak_offsets_are_the_score_peak_minus_the_cpa():
    truth = pd.concat([_truth(NOON + 300), _truth(NOON + 3000, (NOON + 2700, NOON + 3300)),
                       _truth(NOON + 300, cls="JET")], ignore_index=True)
    scores = np.zeros(3600, np.float32)
    scores[[310, 320]] = [0.9, 0.95]
    scores[2700:3301] = np.nan
    seg = ScoredSegment(ST, NOON + np.arange(3600), scores, np.zeros(3600, bool))
    off = peak_offsets(truth, [seg])
    assert off[0] == 20 and np.isnan(off[1]) and np.isnan(off[2])  # JET: not core


def test_sky_busy_marks_sound_seconds_with_any_aircraft_within_10_km(tmp_cfg):
    trk = straight_track(ST1, 2.0, 1500.0, 60.0, NOON, 1200, cls="JET", icao24="jet001")
    write_tracks(tmp_cfg, trk.assign(type_code="A320", callsign="T1"))
    seg = ScoredSegment(ST, NOON - 3600 + np.arange(7200), np.zeros(7200, np.float32),
                        np.zeros(7200, bool))
    b = sky_busy(tmp_cfg, [seg], load_delta(tmp_cfg))[ST]
    assert np.all(np.diff(b) > 0)
    assert NOON + 10 in b and NOON - 3000 not in b and NOON + 400 not in b
    assert 250 < b.size < 350  # +-~160 s inside 10 km at 60 m/s


def test_extras_keep_only_passes_truth_passes_keeps():
    # never within the 10 km JET arrival radius: truth_passes drops it, so must the extras (or a
    # midnight pass's later, out-of-radius copy would replace the copy the truth kept)
    far = straight_track(ST1, 11.0, 3000.0, 120.0, NOON, 600, cls="JET", icao24="far001")
    near = straight_track(ST1, 2.0, 1500.0, 60.0, NOON + 3000, 600)
    _, passes, tracks = _passes_and_tracks(far, near)
    args = (passes, tracks, ST1, CFG.default_temp_c, 0.0, CFG)
    assert truth_extras(*args)["pass_id"].tolist() == truth_passes(*args)["pass_id"].tolist()
