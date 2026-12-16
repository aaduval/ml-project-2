import logging
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from helpers import NOON, ST1, straight_track, ts

from acras_v1.aircraft_types import AircraftClass
from acras_v1.config import CFG
from acras_v1.evaluate import (
    BANDS,
    MATCH_COLS,
    TRUTH_COLS,
    Event,
    ScoredSegment,
    events_from_scores,
    is_daytime,
    match_events,
    poisson_interval,
    pool_counts,
    summarize,
    threshold_candidates,
    threshold_for_far,
    truth_passes,
    wilson_interval,
)
from acras_v1.flights import build_passes
from acras_v1.geometry import interpolate_tracks

# --- builders (moved from helpers.py; only this module uses them) -------------------------

EVAL_STATION = "ACRAS1-8"


def segment_from(scores, start_ts: int = NOON, station: str = EVAL_STATION, sweep=False):
    """ScoredSegment of consecutive seconds from start_ts; sweep is one bool or one per second."""
    s = np.asarray(scores, dtype=np.float32)
    t = start_ts + np.arange(s.size, dtype=np.int64)
    return ScoredSegment(station, t, s, np.broadcast_to(np.asarray(sweep, dtype=bool), s.shape).copy())


def truth_row(
    pass_id: str,
    cls: str,
    arr: tuple[int, int],
    core: tuple[int, int] | None = None,
    band: str = "0-3",
    station: str = EVAL_STATION,
) -> dict:
    """One truth_passes row; `core` given = a core PROP pass with that core interval."""
    near = band == "0-3"
    return {
        "pass_id": pass_id, "station": station, "cls": cls,
        "engine": "piston" if cls == "PROP" else "unknown",
        "arr_start": arr[0], "arr_end": arr[1],
        "core_start": core[0] if core else -1, "core_end": core[1] if core else -1,
        "min_slant_km": 1.0 if near else 7.0, "elev_at_min_deg": 45.0 if near else 10.0,
        "band": band, "core": core is not None,
    }


def truth_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=TRUTH_COLS)


def matched_frame(rows: list[tuple]) -> pd.DataFrame:
    """match_events-shaped frame from (start_ts, end_ts, outcome, pass_id) tuples at EVAL_STATION."""
    return pd.DataFrame([(EVAL_STATION, *r) for r in rows], columns=MATCH_COLS)


_PASS_ARR = (NOON, NOON + 59)
_PASS_CORE = (NOON + 20, NOON + 39)


def scenario(
    truth_kind: str | None, sweep: bool, event_shift_s: int | None = None, event_extend_s: int = 0
):
    """(events, truth, segs): one event and at most one pass with arrival interval NOON..NOON+59.

    truth_kind: "prop_core", "prop_far" (PROP 5-10 km), "jet" or None (no pass). The event covers
    the arrival interval, extended by event_extend_s at its end; with event_shift_s it instead
    starts event_shift_s after the arrival interval ends. Every second of the segment has `sweep`.
    """
    rows = {
        "prop_core": [truth_row("p1", "PROP", _PASS_ARR, core=_PASS_CORE)],
        "prop_far": [truth_row("p1", "PROP", _PASS_ARR, band="5-10")],
        "jet": [truth_row("p1", "JET", _PASS_ARR)],
        None: [],
    }[truth_kind]
    start, end = _PASS_ARR[0], _PASS_ARR[1] + event_extend_s
    if event_shift_s is not None:
        start, end = _PASS_ARR[1] + event_shift_s, _PASS_ARR[1] + event_shift_s + 59
    seg = segment_from(np.full(1200, 0.9), start_ts=NOON - 300, sweep=sweep)
    return [Event(EVAL_STATION, start, end, 0.9)], truth_frame(rows), [seg]


def constant_segment_with_passes(score: float, hours: int, core_props: int, jets: int):
    """(seg, truth): a constant-score segment from NOON with evenly spaced, non-overlapping passes."""
    n = hours * 3600
    k = core_props + jets
    spacing = n // (k + 1)
    rows = []
    for i in range(k):
        mid = NOON + (i + 1) * spacing
        arr = (mid - 60, mid + 60)
        if i < core_props:
            rows.append(truth_row(f"p{i}", "PROP", arr, core=(mid - 20, mid + 20)))
        else:
            rows.append(truth_row(f"j{i}", "JET", arr))
    return segment_from(np.full(n, score)), truth_frame(rows)


def two_core_passes_one_hit_one_fa_over_2h():
    """(matched, truth, segs): 2 h of finite scores, 2 core PROP passes (one hit), 1 false alarm."""
    a, b = NOON + 600, NOON + 3600
    truth = truth_frame([
        truth_row("pA", "PROP", (a, a + 119), core=(a + 40, a + 79)),
        truth_row("pB", "PROP", (b, b + 119), core=(b + 40, b + 79)),
    ])
    matched = matched_frame(
        [(a + 40, a + 79, "hit", "pA"), (NOON + 5400, NOON + 5459, "false_alarm", None)]
    )
    return matched, truth, [segment_from(np.full(7200, 0.1))]


def core_pass_with_nan_scores(frac_nan: float):
    """(matched, truth, segs): one undetected core PROP pass whose first frac_nan core seconds are NaN."""
    core = (NOON + 640, NOON + 679)
    scores = np.full(3600, 0.1)
    n_nan = round(frac_nan * (core[1] - core[0] + 1))
    scores[core[0] - NOON : core[0] - NOON + n_nan] = np.nan
    truth = truth_frame([truth_row("p1", "PROP", (NOON + 600, NOON + 719), core=core)])
    return matched_frame([]), truth, [segment_from(scores)]


def truth_for(track: pd.DataFrame, type_code: str, cfg) -> pd.DataFrame:
    """truth_passes at ACRAS1-8 for one straight track: passes and 1-s tracks built from it."""
    trk = track.assign(type_code=type_code, callsign="TEST1")
    return truth_passes(
        build_passes(trk, cfg), interpolate_tracks(trk, cfg.pass_gap_s), cfg.stations[EVAL_STATION],
        cfg.default_temp_c, cfg.delay_offset_s[EVAL_STATION], cfg,
    )


_SPIKE_S = 5


def _f32_at_most(h: float) -> np.float32:
    """The float32 nearest h from below, so a threshold equal to a spike never exceeds h itself."""
    x = np.float32(h)
    return x if float(x) <= h else np.nextafter(x, np.float32(0))


def _noise_hour(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0.0, 0.3, 3600).astype(np.float32)


def one_hour_noise_with_spikes(heights: list[float], start_ts: int = NOON, seed: int = 0):
    """([seg], empty truth): an hour of low noise with isolated 5-s false spikes every 10 min."""
    scores = _noise_hour(seed)
    for i, h in enumerate(heights):
        scores[600 * (i + 1) : 600 * (i + 1) + _SPIKE_S] = _f32_at_most(h)
    return [segment_from(scores, start_ts=start_ts)], truth_frame([])


def spikes_on_plateau(plateau: float, heights: list[float], start_ts: int = NOON, seed: int = 0):
    """([seg], empty truth): an hour of low noise with a 20-min plateau carrying 5-s false spikes."""
    scores = _noise_hour(seed)
    scores[600:1800] = _f32_at_most(plateau)
    for i, h in enumerate(heights):
        scores[600 + 300 * (i + 1) : 600 + 300 * (i + 1) + _SPIKE_S] = _f32_at_most(h)
    return [segment_from(scores, start_ts=start_ts)], truth_frame([])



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


@pytest.mark.parametrize("jet_arr,outcomes", [
    ((NOON + 30, NOON + 89), ["hit"]),                  # inside the PROP interval: no row of its own
    ((NOON + 60, NOON + 239), ["hit", "wrong_type"]),   # running past it: wrong_type as well
])
def test_jet_inside_a_prop_interval_adds_no_row(jet_arr, outcomes):
    truth = truth_frame([
        truth_row("p1", "PROP", (NOON, NOON + 119), core=(NOON + 40, NOON + 79)),
        truth_row("j1", "JET", jet_arr),
    ])
    ev = [Event(EVAL_STATION, NOON, max(NOON + 119, jet_arr[1]), 0.9)]
    segs = [segment_from(np.full(600, 0.9), start_ts=NOON - 100)]
    assert match_events(ev, truth, segs, CFG)["outcome"].tolist() == outcomes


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
    assert "recall_3_5" not in summarize(*args, CFG) and "recall_3_5" in summarize(*args, CFG, bands=True)


def test_truth_prop_radius_and_engine():
    trk = straight_track(ST1, closest_km=7.0, alt_m=1500, speed_ms=60, t_closest=NOON, duration_s=900)
    t = truth_for(trk, type_code="P28A", cfg=CFG)              # builds passes + 1-s tracks, calls truth_passes
    assert CFG.truth_prop_outer_km == 10.0 and CFG.min_scorable_frac == 0.5
    assert len(t) == 1 and t["band"].iloc[0] == "5-10" and t["engine"].iloc[0] == "piston" and not t["core"].iloc[0]
    assert len(truth_for(trk, type_code="P28A", cfg=replace(CFG, truth_prop_outer_km=5.0))) == 0


def test_truth_prop_core_reaches_5_km():
    elev = np.radians(30.0)  # 4 km slant at closest approach, above the cut-off
    trk = straight_track(ST1, 4.0 * np.cos(elev), ST1.alt_m + 4000 * np.sin(elev), 60, NOON, 900)
    t = truth_for(trk, type_code="P28A", cfg=CFG)
    assert len(t) == 1 and t["band"].iloc[0] == "3-5" and t["core"].iloc[0]
    assert t["core_start"].iloc[0] < t["core_end"].iloc[0]


def test_truth_keeps_only_airborne_prop_jet_heli_passes():
    trk = straight_track(ST1, closest_km=1.0, alt_m=1500, speed_ms=60, t_closest=NOON, duration_s=900)
    trk = trk.assign(type_code="P28A", callsign="TEST1")
    p = build_passes(trk, CFG).query("station == @EVAL_STATION")
    assert len(p) == 1 and p["airborne"].iloc[0] and p["cls"].iloc[0] == AircraftClass.PROP
    passes = pd.concat([
        p.assign(pass_id="kept"),
        p.assign(pass_id="ground", airborne=False),
        p.assign(pass_id="other", cls=AircraftClass.OTHER),
        p.assign(pass_id="unknown", cls=AircraftClass.UNKNOWN),
    ], ignore_index=True)
    t = truth_passes(
        passes, interpolate_tracks(trk, CFG.pass_gap_s), CFG.stations[EVAL_STATION],
        CFG.default_temp_c, CFG.delay_offset_s[EVAL_STATION], CFG,
    )
    assert t["pass_id"].tolist() == ["kept"]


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


def test_threshold_for_far_warns_when_the_cap_cannot_be_met(caplog):
    segs, truth = one_hour_noise_with_spikes(heights=[0.6, 0.7, 0.8])
    with caplog.at_level(logging.WARNING, logger="acras_v1.evaluate"):
        th = threshold_for_far(segs, truth, 0.0, CFG)  # no threshold gives 0 FA/h here
    assert th > 0 and "cannot meet" in caplog.text and "0.00" in caplog.text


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


def test_band_edges_match_the_truth_radii():
    edges = [edge for _, edge in BANDS]
    assert CFG.core_km["PROP"] in edges and edges[-1] == CFG.truth_prop_outer_km


# --- threshold refinement ---------------------------------------------------------------------

def _coarse_gap_case():
    """One hour, spikes 0.6 / 0.7 / 0.8 and a hit PROP pass scoring 0.65; a 5-point grid is coarse."""
    segs, _ = one_hour_noise_with_spikes(heights=[0.6, 0.7, 0.8])
    segs[0].scores[3000:3060] = np.float32(0.65)
    truth = truth_frame([truth_row("p1", "PROP", (NOON + 3000, NOON + 3059), core=(NOON + 3010, NOON + 3049))])
    return segs, truth


def _recall_and_fa(segs, truth, th):
    m = match_events(events_from_scores(segs[0], th, CFG), truth, segs, CFG)
    s = summarize(m, truth, segs, CFG)
    return s["recall_core"], s["fa_per_hour"]


def test_refinement_uses_the_budget_the_coarse_grid_left_unused():
    segs, truth = _coarse_gap_case()
    coarse = replace(CFG, n_thresholds=5, threshold_refine_steps=0)
    fine = replace(coarse, threshold_refine_steps=50)
    th0, th1 = threshold_for_far(segs, truth, 2.0, coarse), threshold_for_far(segs, truth, 2.0, fine)
    (r0, fa0), (r1, fa1) = _recall_and_fa(segs, truth, th0), _recall_and_fa(segs, truth, th1)
    assert th1 < th0 and fa1 <= 2.0 and fa0 <= 2.0 and r1 >= r0 and (r0, r1) == (0.0, 1.0)


def test_refinement_off_is_the_coarse_scan_and_never_above_it_when_on():
    segs, truth = _coarse_gap_case()
    off = replace(CFG, n_thresholds=5, threshold_refine_steps=0)
    cands = np.unique(threshold_candidates(np.concatenate([s.scores for s in segs]), off))
    assert threshold_for_far(segs, truth, 2.0, off) in cands
    assert threshold_for_far(segs, truth, 2.0, replace(off, threshold_refine_steps=50)) <= threshold_for_far(
        segs, truth, 2.0, off)


@pytest.mark.parametrize("seed", range(5))
def test_refined_threshold_holds_the_cap_and_never_exceeds_the_coarse_one(seed):
    rng = np.random.default_rng(seed)
    scores = rng.uniform(0, 1, 3600).astype(np.float32) ** 3
    segs, truth = [segment_from(scores)], truth_frame([])
    for cap in (0.0, 1.0, 3.0, 8.0):
        off = replace(CFG, n_thresholds=int(rng.integers(5, 60)), threshold_refine_steps=0)
        th0 = threshold_for_far(segs, truth, cap, off)
        th1 = threshold_for_far(segs, truth, cap, replace(off, threshold_refine_steps=30))
        assert th1 <= th0
        fa = _recall_and_fa(segs, truth, th1)[1]
        coarse_fa = _recall_and_fa(segs, truth, th0)[1]
        assert fa <= cap or coarse_fa > cap  # only the unreachable-cap case may breach


def test_refinement_leaves_the_no_failure_and_first_failure_paths_alone():
    segs, truth = one_hour_noise_with_spikes(heights=[0.6, 0.7, 0.8])
    off = replace(CFG, threshold_refine_steps=0)
    assert threshold_for_far(segs, truth, 1e9, CFG) == threshold_for_far(segs, truth, 1e9, off)  # never fails
    assert threshold_for_far(segs, truth, 0.0, CFG) == threshold_for_far(segs, truth, 0.0, off)  # first fails


def _old_threshold_for_far(segs, truth, cap, cfg):
    """Frozen copy of the pre-refinement scan (candidates compared as Python floats)."""
    from acras_v1.evaluate import HOUR_S, _n_false, _scored_seconds
    hours = _scored_seconds(segs, cfg, True) / HOUR_S
    candidates = np.unique(threshold_candidates(np.concatenate([s.scores for s in segs]), cfg))[::-1]
    chosen = candidates[0]
    for th in candidates:
        if _n_false(segs, truth, float(th), cfg, True) / hours > cap:
            break
        chosen = th
    return float(chosen)


def _random_case(seed: int, levels: int | None = None):
    rng = np.random.default_rng(seed)
    scores = (rng.uniform(0, 1, 3600) ** 3).astype(np.float32)
    if levels:  # 5-s false spikes every 20 s on adjacent float32 levels near 0.99
        scores = np.full(3600, 0.1, dtype=np.float32)
        for k in range(180):
            scores[20 * k : 20 * k + 5] = np.float32(0.99) + rng.integers(0, levels) * np.float32(6e-8)
    return [segment_from(scores)], truth_frame([])


@pytest.mark.parametrize("seed", range(4))
def test_refinement_off_equals_the_frozen_old_loop(seed):
    segs, truth = _random_case(seed)
    for cap in (0.0, 2.0, 6.0):
        off = replace(CFG, n_thresholds=int(20 + 30 * seed), threshold_refine_steps=0)
        assert threshold_for_far(segs, truth, cap, off) == _old_threshold_for_far(segs, truth, cap, off)


def test_refined_threshold_is_strictly_between_the_failing_and_the_coarse_choice():
    segs, truth = _coarse_gap_case()
    coarse = replace(CFG, n_thresholds=5, threshold_refine_steps=0)
    cands = np.unique(threshold_candidates(np.concatenate([s.scores for s in segs]), coarse))
    th0 = threshold_for_far(segs, truth, 2.0, coarse)
    fail = cands[cands < th0][-1]
    for steps in (50, 3000):  # 50: even split (few unique scores in the gap); 3000: more steps than scores
        th1 = threshold_for_far(segs, truth, 2.0, replace(coarse, threshold_refine_steps=steps))
        assert fail < th1 < th0
    segs2, truth2 = _random_case(1)  # many unique scores in the gap: quantile branch
    off = replace(CFG, n_thresholds=8, threshold_refine_steps=0)
    assert threshold_for_far(segs2, truth2, 3.0, replace(off, threshold_refine_steps=10)) < threshold_for_far(
        segs2, truth2, 3.0, off)


@pytest.mark.parametrize("seed", range(40))
def test_refined_threshold_holds_the_cap_as_consumers_compare_it(seed):
    segs, truth = _random_case(seed, levels=12)
    cap = 40.0 + seed
    cfg = replace(CFG, n_thresholds=int(5 + seed % 7))
    th = threshold_for_far(segs, truth, cap, cfg)
    assert float(np.float32(th)) == th or th == threshold_for_far(segs, truth, cap, replace(cfg, threshold_refine_steps=0))
    assert _recall_and_fa(segs, truth, float(th))[1] <= cap  # float(th) against float32 scores
