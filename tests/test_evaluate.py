from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from helpers import (
    NOON,
    ST1,
    constant_segment_with_passes,
    core_pass_with_nan_scores,
    one_hour_noise_with_spikes,
    scenario,
    segment_from,
    spikes_on_plateau,
    straight_track,
    truth_for,
    ts,
    two_core_passes_one_hit_one_fa_over_2h,
)

from acras.config import CFG
from acras.evaluate import (
    events_from_scores,
    is_daytime,
    match_events,
    poisson_interval,
    pool_counts,
    summarize,
    threshold_candidates,
    threshold_for_far,
    wilson_interval,
)


def test_events_merge_and_min_length():
    seg = segment_from([0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0] + [0] * 10 + [1, 0])
    ev = events_from_scores(seg, 0.5, replace(CFG, event_merge_s=2, event_min_s=3))
    assert [(e.start_ts - seg.ts[0], e.end_ts - seg.ts[0]) for e in ev] == [(1, 9)]


@pytest.mark.parametrize("truth_kind,sweep,outcome", [
    ("prop_core", False, "hit"), ("prop_far", False, "hit_at_range"), ("jet", False, "wrong_type"),
    (None, True, "untracked"), (None, False, "false_alarm")])
def test_outcomes(truth_kind, sweep, outcome):
    ev, truth, segs = scenario(truth_kind, sweep)
    assert match_events(ev, truth, segs, CFG)["outcome"].tolist() == [outcome]


def test_tolerance():
    ev, truth, segs = scenario("prop_core", False, event_shift_s=CFG.match_tol_s + 5)
    assert match_events(ev, truth, segs, CFG)["outcome"].tolist() == ["false_alarm"]


def test_event_spilling_past_pass_adds_false_alarm_piece():
    ev, truth, segs = scenario("prop_core", False, event_extend_s=CFG.match_tol_s + CFG.event_min_s + 5)
    assert match_events(ev, truth, segs, CFG)["outcome"].tolist() == ["hit", "false_alarm"]


def test_constant_high_scorer_gives_many_false_alarms():
    seg, truth = constant_segment_with_passes(score=0.99, hours=1, core_props=1, jets=5)  # passes evenly spaced, not overlapping
    m = match_events(events_from_scores(seg, 0.5, CFG), truth, [seg], CFG)
    s = summarize(m, truth, [seg], CFG)
    assert s["recall_core"] == 1.0 and s["n_wrong_type"] == 5 and s["fa_per_hour"] >= 10


def test_summarize_counts_miss_and_fa_rate():
    s = summarize(*two_core_passes_one_hit_one_fa_over_2h(), CFG)
    assert s["recall_core"] == 0.5 and s["fa_per_hour"] == 0.5 and (s["n_core_passes"], s["n_false_alarm"]) == (2, 1)


def test_recall_ignores_mostly_unscorable_passes():
    m, truth, segs = core_pass_with_nan_scores(frac_nan=0.6)    # undetected; 60 % of its core seconds NaN
    assert summarize(m, truth, segs, CFG)["n_core_passes"] == 0


def test_band_recall_only_on_request():
    args = two_core_passes_one_hit_one_fa_over_2h()
    assert "recall_3_6" not in summarize(*args, CFG) and "recall_3_6" in summarize(*args, CFG, bands=True)


def test_truth_prop_radius_and_engine():
    trk = straight_track(ST1, closest_km=7.0, alt_m=1500, speed_ms=60, t_closest=NOON, duration_s=900)
    t = truth_for(trk, type_code="P28A", cfg=CFG)              # builds passes + 1-s tracks, calls truth_passes
    assert CFG.truth_prop_outer_km == 10.0 and CFG.min_scorable_frac == 0.5
    assert len(t) == 1 and t["band"].iloc[0] == "6-10" and t["engine"].iloc[0] == "piston" and not t["core"].iloc[0]
    assert len(truth_for(trk, type_code="P28A", cfg=replace(CFG, truth_prop_outer_km=5.0))) == 0


def test_intervals():
    lo, hi = wilson_interval(9, 9)
    assert lo == pytest.approx(0.701, abs=1e-3) and hi == pytest.approx(1.0)
    assert poisson_interval(0, 10.0) == pytest.approx((0.0, 0.384), abs=1e-3)


def test_pool_counts_sums_before_rates():
    rows = pd.DataFrame({"station": ["ACRAS1-8"] * 2, "n_core_passes": [4, 5], "n_core_hit": [4, 5], "n_false_alarm": [0, 1],
                         "n_wrong_type": [0, 1], "n_untracked": [0, 0], "scored_hours": [24.0, 24.0]})
    p = pool_counts(rows, ["station"]).iloc[0]
    assert p["n_core_passes"] == 9 and p["recall_core_lo"] == pytest.approx(0.701, abs=1e-3)
    assert p["fa_per_hour"] == pytest.approx(2 / 48) and p["fa_per_hour_lo"] < p["fa_per_hour"] < p["fa_per_hour_hi"]


def test_threshold_for_far():
    segs, truth = one_hour_noise_with_spikes(heights=[0.6, 0.7, 0.8])  # 3 isolated false spikes
    th = threshold_for_far(segs, truth, 1.0, CFG)
    assert 0.7 < th <= 0.8


def test_threshold_scan_stops_at_first_violation():
    # daytime hour: a 20-min plateau at 0.5 carrying isolated false spikes 0.9, 0.85, 0.8 (5 s each)
    segs, truth = spikes_on_plateau(plateau=0.5, heights=[0.9, 0.85, 0.8])
    assert threshold_for_far(segs, truth, 1.0, CFG) > 0.85    # not ≤ 0.5, where everything merges into one event


def test_threshold_candidates_and_daytime_window():
    scores = np.array([np.nan, *np.arange(1000, dtype=np.float32) / 1000], dtype=np.float32)
    cand = threshold_candidates(scores, CFG)
    assert len(cand) == CFG.n_thresholds and np.all(np.diff(cand) >= 0)
    assert cand[0] == pytest.approx(np.quantile(scores[1:], CFG.threshold_q[0]))
    day = ts("2026-07-18")
    hours = [CFG.day_hours_utc[0] - 1, CFG.day_hours_utc[0], CFG.day_hours_utc[1] - 1, CFG.day_hours_utc[1]]
    assert is_daytime(np.array([day + h * 3600 for h in hours]), CFG).tolist() == [False, True, True, False]


def test_threshold_for_far_ignores_night_false_alarms():
    day_segs, truth = one_hour_noise_with_spikes(heights=[0.8])
    night_segs, _ = one_hour_noise_with_spikes(heights=[0.9, 0.9, 0.9], start_ts=NOON - 12 * 3600)
    th = threshold_for_far(day_segs + night_segs, truth, 1.0, CFG)
    assert th <= 0.8                                                   # night spikes do not count
    assert threshold_for_far(day_segs + night_segs, truth, 1.0, CFG, daytime_only=False) > 0.8
