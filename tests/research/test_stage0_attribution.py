"""X1 tools on synthetic val days: tagged matches, the local-shift null, oracle ceilings, FA rates."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from helpers import NOON

from acras.config import CFG
from acras.evaluate import (
    Event,
    ScoredSegment,
    events_from_scores,
    match_events,
    threshold_for_far,
)
from acras.labels import DAY_S, HOUR_S
from acras.research.attribution import (
    chance_hits,
    choose_thresholds,
    fa_counts,
    fa_events,
    fa_rate_counts,
    hour_shift_events,
    match_tagged,
    oracle_ceilings,
    prior_counts,
    rate_table,
    shift_events,
    shift_null,
)

ST = "ACRAS1-8"
DAY0 = NOON - 12 * HOUR_S
T8 = DAY0 + 8 * HOUR_S  # segments start at 08:00 UTC
CFG4 = dataclasses.replace(CFG, max_fa_per_hour=1.0)


def row(pid: str, cls: str, cpa: int, half: int = 300, slant: float = 1.0) -> dict:
    """A truth row with the research extras: arrival cpa +- half, core (and class core) cpa +- 30,
    within 5 km cpa +- 60; a PROP at 1 km is core."""
    core = cls == "PROP" and slant <= 5
    return {"pass_id": f"{ST}|{pid}|{cpa}", "station": ST, "cls": cls, "engine": "unknown",
            "arr_start": cpa - half, "arr_end": cpa + half,
            "core_start": cpa - 30 if core else -1, "core_end": cpa + 30 if core else -1,
            "min_slant_km": slant, "elev_at_min_deg": 45.0, "band": "0-3", "core": core,
            "icao24": pid, "type_code": "C172", "cpa_sound_ts": cpa, "cls_core_start": cpa - 30,
            "cls_core_end": cpa + 30, "in5_start": cpa - 60, "in5_end": cpa + 60}


def seg(scores: np.ndarray, start: int = T8) -> ScoredSegment:
    s = np.asarray(scores, dtype=np.float32)
    return ScoredSegment(ST, start + np.arange(s.size, dtype=np.int64), s, np.zeros(s.size, bool))


def test_match_tagged_is_match_events_with_event_and_kind():
    truth = pd.DataFrame([row("p", "PROP", T8 + 1000, 100), row("j1", "JET", T8 + 1150, 100),
                          row("j2", "JET", T8 + 3000, 100), row("j3", "JET", T8 + 3200, 100),
                          row("j4", "JET", T8 + 5000, 100)])
    events = [Event(ST, T8 + 1050, T8 + 1200, 1.0),  # PROP hit spilling into j1 only: co-hit
              Event(ST, T8 + 3050, T8 + 3200, 1.0),  # j2 and j3: multi-pass
              Event(ST, T8 + 5000, T8 + 5010, 1.0),  # j4 alone: pure
              Event(ST, T8 + 7000, T8 + 7010, 1.0)]  # nothing: false alarm
    s = [seg(np.zeros(9000))]
    tagged = match_tagged(events, truth, s, CFG)
    pd.testing.assert_frame_equal(tagged.drop(columns=["event", "kind"]),
                                  match_events(events, truth, s, CFG))
    wt = tagged[tagged["outcome"] == "wrong_type"]
    assert wt["kind"].tolist() == ["co_hit", "multi_pass", "multi_pass", "pure"]
    assert wt["event"].tolist() == [0, 1, 1, 2]
    assert tagged.loc[tagged["outcome"] != "wrong_type", "kind"].isna().all()
    assert fa_counts(tagged) == {"n_events": 4, "n_fa_rows": 5, "n_false_alarm": 1,
                                 "n_wrong_type": 4, "n_co_hit": 1, "n_multi_pass": 2, "n_pure": 1,
                                 "n_untracked": 0}
    assert fa_events(tagged, events, CFG) == events[1:]  # the hit event is no false alarm


def _ceiling_day(seed: int = 0):
    """4 daytime hours; 3 core PROP passes at 0.5, 3 jets at 0.8 and 3 at 0.5, noise < 0.1.
    At 1 FA/h (4 allowed) the six jets keep the base threshold above the PROPs."""
    rng = np.random.default_rng(seed)
    scores = rng.uniform(0, 0.1, 4 * HOUR_S)
    rows = []
    for i, (cls, level) in enumerate([("PROP", 0.5), ("JET", 0.8), ("JET", 0.5)] * 3):
        cpa = T8 + 600 + 1500 * i
        rows.append(row(f"a{i}", cls, cpa, slant=1.0 if cls == "PROP" else 4.0))
        scores[cpa - T8: cpa - T8 + 10] = level
    return pd.DataFrame(rows), [seg(scores)]


def test_choose_thresholds_reproduces_threshold_for_far():
    truth, s = _ceiling_day()
    got = choose_thresholds(s, truth, CFG4, {"base": lambda r: np.zeros(len(r), bool)})
    assert got["base"] == threshold_for_far(s, truth, CFG4.max_fa_per_hour, CFG4)


def test_oracle_ceilings_reopen_the_prop_passes():
    truth, s = _ceiling_day()
    out = oracle_ceilings(s, truth, CFG4, excess_share=1.0, n_draws=5).set_index("ceiling")
    assert list(out.index) == ["base", "U", "U_core", "C", "E"]
    assert out.loc["base", "n_core"] == 3 and out.loc["base", "n_core_hit"] == 0
    for c in ("U", "U_core", "C", "E"):
        assert out.loc[c, "threshold"] < out.loc["base", "threshold"]
        assert out.loc[c, "n_core_hit"] == 3 and out.loc[c, "n_causal_hit"] == 3
    none = oracle_ceilings(s, truth, CFG4, excess_share=0.0, n_draws=3).set_index("ceiling")
    assert none.loc["E", "threshold"] == none.loc["base", "threshold"]
    assert none.loc["E", "n_core_hit"] == 0


def test_u_core_and_c_keep_false_alarms_away_from_the_jet_core():
    truth, s = _ceiling_day()
    # the jets' events now sit 200 s after their CPA: inside the arrival interval (U removes
    # them), outside the class core +- 10 s and the causal window (U_core and C keep them)
    scores = s[0].scores.copy()
    for cpa in truth.loc[truth["cls"] == "JET", "cpa_sound_ts"]:
        level = scores[cpa - T8]
        scores[cpa - T8: cpa - T8 + 10] = 0.05
        scores[cpa - T8 + 200: cpa - T8 + 210] = level
    out = oracle_ceilings([seg(scores)], truth, CFG4, 0.0, n_draws=1).set_index("ceiling")
    assert out.loc["U", "n_core_hit"] == 3
    assert out.loc["U_core", "n_core_hit"] == 0 and out.loc["C", "n_core_hit"] == 0


def test_shift_events_stays_local_daytime_and_scored():
    s = [seg(np.zeros(4 * HOUR_S))]
    ev = Event(ST, T8 + 2 * HOUR_S, T8 + 2 * HOUR_S + 9, 1.0)
    got = [shift_events([ev], s, CFG, np.random.default_rng(i))[0] for i in range(50)]
    off = np.array([e.start_ts - ev.start_ts for e in got])
    assert ((np.abs(off) >= 120) & (np.abs(off) <= 1800)).all() and (off < 0).any() \
        and (off > 0).any()
    assert all(e.end_ts - e.start_ts == 9 and T8 <= e.start_ts and e.end_ts < T8 + 4 * HOUR_S
               for e in got)
    assert shift_events([ev], s, CFG, np.random.default_rng(1)) == \
        shift_events([ev], s, CFG, np.random.default_rng(1))
    # 08:00-08:01:40 scored only: nowhere to go, so dropped
    assert shift_events([Event(ST, T8, T8 + 4, 1.0)], [seg(np.zeros(100))], CFG,
                        np.random.default_rng(0)) == []
    # a night event stays in the night of its day
    night = [seg(np.zeros(3 * HOUR_S), DAY0 + 2 * HOUR_S)]
    moved = shift_events([Event(ST, DAY0 + 3 * HOUR_S, DAY0 + 3 * HOUR_S + 4, 1.0)], night, CFG,
                         np.random.default_rng(0))[0]
    assert DAY0 + 2 * HOUR_S <= moved.start_ts < DAY0 + 5 * HOUR_S


def test_hour_shift_keeps_hour_of_day_across_days():
    s = [seg(np.zeros(HOUR_S), DAY0 + d * DAY_S + 10 * HOUR_S) for d in range(3)]
    ev = Event(ST, DAY0 + 10 * HOUR_S + 900, DAY0 + 10 * HOUR_S + 905, 1.0)
    got = [hour_shift_events([ev], s, CFG, np.random.default_rng(i))[0] for i in range(40)]
    assert all((e.start_ts % DAY_S) // HOUR_S == 10 and e.end_ts - e.start_ts == 5 for e in got)
    assert len({e.start_ts // DAY_S for e in got}) == 3


def test_local_shift_null_finds_the_time_coincidence_share():
    # jets cover every other 600 s block; every observed false alarm sits on a jet
    truth = pd.DataFrame([row(f"j{i}", "JET", T8 + 1200 * i + 300, 300, slant=4.0)
                          for i in range(12)])
    s = [seg(np.zeros(4 * HOUR_S))]
    events = [Event(ST, T8 + 1200 * i + 100, T8 + 1200 * i + 104, 1.0) for i in range(12)]
    obs = fa_counts(match_tagged(events, truth, s, CFG))
    assert obs["n_wrong_type"] == obs["n_fa_rows"] == 12
    null = shift_null(events, truth, s, CFG, n_rep=60, seed=0)
    assert len(null) == 60 and set(obs) <= set(null.columns)
    share = (null["n_wrong_type"] / null["n_fa_rows"]).mean()
    assert 0.35 < share < 0.65
    hour = shift_null(events, truth, s, CFG, n_rep=20, seed=0, how="hour")
    assert len(hour) == 20
    with pytest.raises(ValueError, match="how"):
        shift_null(events, truth, s, CFG, n_rep=1, how="circular")


def test_chance_hits_are_seeded_shares():
    truth, s = _ceiling_day()
    events = events_from_scores(s[0], 0.4, CFG)
    a = chance_hits(events, truth, s, CFG, n_rep=10, seed=1)
    assert a == chance_hits(events, truth, s, CFG, n_rep=10, seed=1)
    assert a["n_core"] == 3 and 0 <= a["n_core_hit"] <= 3 and 0 <= a["n_causal_hit"] <= 3


def test_fa_rate_counts_and_ratio():
    truth = pd.DataFrame([row("j", "JET", T8 + 1000, slant=4.0), row("h", "HELI", T8 + 3000)])
    s = [seg(np.zeros(2 * HOUR_S))]
    busy = {ST: np.arange(T8 + 500, T8 + 3500)}
    tagged = pd.DataFrame({
        "station": ST, "start_ts": [T8 + 990, T8 + 1000, T8 + 2990, T8 + 4000, T8 + 6000],
        "end_ts": [T8 + 995, T8 + 1010, T8 + 3000, T8 + 4004, T8 + 6004],
        "outcome": ["wrong_type", "wrong_type", "wrong_type", "false_alarm", "hit"],
        "pass_id": ["j", "j", "h", None, None]})
    c = fa_rate_counts(tagged, truth, s, busy, CFG)
    assert c == {"jet_core_n": 2, "jet_core_s": 61, "heli_core_n": 1, "heli_core_s": 61,
                 "empty_n": 1, "empty_s": 2 * HOUR_S - 3000}
    t = rate_table(pd.DataFrame([c])).set_index("stratum")
    assert t.loc["jet_core", "rate_per_hour"] == pytest.approx(2 / (61 / HOUR_S))
    assert t.loc["jet_core", "ratio_to_empty"] == pytest.approx(
        (2 / 61) / (1 / (2 * HOUR_S - 3000)))
    assert t.loc["jet_core", "ratio_lo"] < t.loc["jet_core", "ratio_to_empty"] \
        < t.loc["jet_core", "ratio_hi"]


def test_prior_counts():
    truth = pd.DataFrame([row("j", "JET", T8 + 1000, 100), row("p", "PROP", T8 + 3000, 100)])
    s = [seg(np.zeros(HOUR_S))]
    tagged = pd.DataFrame({"station": ST, "start_ts": [T8 + 950, T8 + 2000],
                           "end_ts": [T8 + 960, T8 + 2010],
                           "outcome": ["wrong_type", "false_alarm"], "pass_id": ["j", None]})
    assert prior_counts(tagged, truth, s, CFG) == {
        "n_fa_day": 2, "n_wrong_type_day": 1, "day_s": HOUR_S, "jet_heli_arr_s": 201,
        "jet_heli_arr_tol_s": 221}
