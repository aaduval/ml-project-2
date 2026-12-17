"""X1 tools on synthetic val days: tagged matches, the local-shift null, oracle ceilings, FA rates."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from stage0_data import DAY0, ST, T8, row, seg

from acras_v1.config import CFG
from acras_v1.evaluate import (
    Event,
    _n_false,
    events_from_scores,
    match_events,
    threshold_for_far,
    wilson_interval,
)
from acras_v1.labels import DAY_S, HOUR_S
from acras_v1.research.attribution import (
    capped_search,
    ceiling_removers,
    chance_hits,
    choose_thresholds,
    excess_share,
    fa_counts,
    fa_events,
    fa_rate_counts,
    fa_totals,
    hour_shift_events,
    match_tagged,
    oracle_ceilings,
    prior_counts,
    rate_table,
    shift_events,
    shift_null,
)

CFG4 = dataclasses.replace(CFG, max_fa_per_hour=1.0)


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


def _none(r):
    return np.zeros(len(r), bool)


def _random_day(seed: int, levels: bool):
    """1 h of daytime scores: a skewed continuum, or 5 s false alarms every 20 s on adjacent
    float32 levels near 0.99 (where a float64 comparison would differ from a float32 one)."""
    rng = np.random.default_rng(seed)
    scores = (rng.uniform(0, 1, HOUR_S) ** 3).astype(np.float32)
    if levels:
        scores = np.full(HOUR_S, 0.1, dtype=np.float32)
        for k in range(180):
            scores[20 * k: 20 * k + 5] = (np.float32(0.99)
                                          + rng.integers(0, 12) * np.float32(6e-8))
    truth = pd.DataFrame([row("p", "PROP", T8 + 900, 60), row("j", "JET", T8 + 2000, 200,
                                                                slant=4.0)])
    return truth, [seg(scores)]


def test_base_is_exactly_threshold_for_far():
    """The removers' search is production's (R45): same candidates, refine steps and rounds,
    float32 snapping and first-exceed rule, so the base threshold is threshold_for_far's own."""
    refined = 0
    for seed in range(12):
        for levels, cap in ((False, 2.0), (False, 6.0), (True, 40.0 + seed), (True, 1e9),
                            (False, 0.0)):
            truth, s = _random_day(seed, levels)
            cfg = dataclasses.replace(CFG, max_fa_per_hour=cap, n_thresholds=5 + 7 * (seed % 5))
            off = dataclasses.replace(cfg, threshold_refine_steps=0)
            for c in (cfg, off, dataclasses.replace(cfg, threshold_refine_rounds=1),
                      dataclasses.replace(cfg, threshold_refine_steps=7,
                                          threshold_refine_rounds=3)):
                got = choose_thresholds(s, truth, c, {"base": _none})["base"]
                assert got == threshold_for_far(s, truth, cap, c), (seed, levels, cap)
            refined += threshold_for_far(s, truth, cap, cfg) < threshold_for_far(s, truth, cap, off)
    assert refined > 20  # the cases do reach the refinement


def test_fa_totals_are_productions_count_at_every_threshold():
    """Events are matched once and reused: at any threshold, in any order, the total is
    evaluate's own count. Slow scores make events that grow as the threshold falls, so many
    share a start and not an end, and spill into other passes and leftover pieces."""
    rng = np.random.default_rng(4)
    x = np.convolve(rng.normal(size=2 * HOUR_S), np.ones(60) / 60, "same")
    s = [seg((x - x.min()) / (x.max() - x.min()))]
    truth = pd.DataFrame([row(f"x{i}", "PROP" if i % 3 == 0 else "JET", T8 + 400 * i + 200, 60,
                              slant=1.0 if i % 3 == 0 else 4.0) for i in range(17)])
    at = fa_totals(s, truth, CFG, 2, lambda r: np.column_stack(
        [np.ones(len(r), bool), (r["outcome"] == "wrong_type").to_numpy()]))
    ths = rng.permutation(np.quantile(s[0].scores, np.linspace(0.3, 0.999, 60)))
    got = [at(float(t)) for t in ths]
    assert [g[0] for g in got] == [_n_false(s, truth, float(t), CFG, True) for t in ths]
    for t, g in zip(ths, got, strict=True):
        m = match_events(events_from_scores(s[0], float(t), CFG), truth, s, CFG)
        assert g[1] == (m["outcome"] == "wrong_type").sum()
    assert len({int(g[0]) for g in got}) > 10


def test_search_compares_at_python_floats_as_every_consumer_does():
    """R45: NumPy compares a Python float with float32 scores in float32, a np.float64 in
    float64; production counts FA/h at float(th)."""
    _, s = _random_day(0, True)
    seen = set()
    capped_search(s, dataclasses.replace(CFG, max_fa_per_hour=1.0))(
        lambda th: seen.add(type(th)) or float(th < 0.99))
    assert seen == {float}


def _graded_day():
    """4 daytime hours of noise < 0.1 and ten 5 s false alarms at 0.50, 0.54, ..., 0.86: at
    1 FA/h (4 allowed) the threshold lies above the 5th highest, 0.70, and at most at 0.74."""
    scores = np.random.default_rng(0).uniform(0, 0.1, 4 * HOUR_S)
    for i in range(10):
        scores[600 + 1000 * i: 605 + 1000 * i] = 0.5 + 0.04 * i
    return pd.DataFrame([row("far", "JET", T8 - 10 * HOUR_S)]), [seg(scores)]


def test_every_remover_is_refined_by_the_same_rule():
    truth, s = _graded_day()
    cfg = dataclasses.replace(CFG4, n_thresholds=20)
    top2 = {T8 + 600 + 1000 * i for i in (8, 9)}  # drops the two highest false alarms
    removers = {"base": _none, "drop2": lambda r: r["start_ts"].isin(top2).to_numpy()}
    got = choose_thresholds(s, truth, cfg, removers)
    assert got["base"] == threshold_for_far(s, truth, 1.0, cfg)
    assert 0.70 < got["base"] <= np.float32(0.74) and 0.62 < got["drop2"] <= np.float32(0.66)
    off = choose_thresholds(s, truth, dataclasses.replace(cfg, threshold_refine_steps=0), removers)
    assert off["base"] > got["base"] and off["drop2"] > got["drop2"]  # both were refined


def test_night_false_alarms_never_count():
    rng = np.random.default_rng(1)
    day, night = rng.uniform(0, 0.1, 4 * HOUR_S), rng.uniform(0, 0.1, 4 * HOUR_S)
    day[[600, 601, 602, 3000, 3001, 3002]] = 0.6  # 2 day false alarms: within the cap
    for i in range(20):  # 20 night false alarms (00:00-04:00) above every day level
        night[300 + 600 * i: 305 + 600 * i] = 0.95
    truth = pd.DataFrame([row("far", "JET", T8 - 10 * HOUR_S)])
    segs = [seg(day), seg(night, DAY0)]
    got = choose_thresholds(segs, truth, CFG4, {"base": _none})
    assert got["base"] < 0.6


def test_oracle_ceilings_reopen_the_prop_passes():
    truth, s = _ceiling_day()
    out = oracle_ceilings(s, truth, CFG4, excess_share=1.0, n_draws=5).set_index("ceiling")
    assert list(out.index) == ["base", "U", "U_core", "C", "E"]
    assert out.loc["base", "threshold"] == threshold_for_far(s, truth, 1.0, CFG4)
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


@pytest.mark.parametrize(("seg_h", "ev_s", "bound"), [
    (5, 6 * HOUR_S + 300, "start"),  # scored 05:00-07:00: 06:00 binds
    (21, 21 * HOUR_S + 3000, "end"),  # scored 21:00-23:00: 22:00 binds
])
def test_shift_events_never_leave_daytime(seg_h, ev_s, bound):
    s = [seg(np.zeros(2 * HOUR_S), DAY0 + seg_h * HOUR_S)]
    ev = Event(ST, DAY0 + ev_s, DAY0 + ev_s + 4, 1.0)
    got = [e for i in range(60) for e in shift_events([ev], s, CFG, np.random.default_rng(i))]
    assert len(got) == 60
    if bound == "start":
        assert all(e.start_ts >= DAY0 + 6 * HOUR_S for e in got)
    else:
        assert all(e.end_ts < DAY0 + 22 * HOUR_S for e in got)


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


def test_null_counts_only_shifted_events_that_hit_no_prop():
    # PROP and JET arrival intervals alternate with no gap: about half the shifted events land
    # on a PROP pass; like fa_events on the observed side, they leave the null's counts
    truth = pd.DataFrame([row(f"x{i}", "PROP" if i % 2 else "JET", T8 + 620 * i + 300, 300,
                              slant=1.0 if i % 2 else 4.0) for i in range(24)])
    s = [seg(np.zeros(4 * HOUR_S))]
    events = [Event(ST, T8 + 1240 * i + 100, T8 + 1240 * i + 104, 1.0) for i in range(12)]
    null = shift_null(events, truth, s, CFG, n_rep=20, seed=0)
    assert (null["n_co_hit"] == 0).all()
    assert null["n_events"].mean() < 9  # 12 shifted events per repeat, about half hit a PROP


def test_chance_hits_are_seeded_shares():
    truth, s = _ceiling_day()
    events = events_from_scores(s[0], 0.4, CFG)
    a = chance_hits(events, truth, s, CFG, n_rep=10, seed=1)
    assert a == chance_hits(events, truth, s, CFG, n_rep=10, seed=1)
    assert a["n_core"] == 3 and 0 <= a["n_core_hit"] <= 3 and 0 <= a["n_causal_hit"] <= 3


def test_fa_rate_counts_events_at_their_midpoint_and_rows_beside():
    truth = pd.DataFrame([row("j", "JET", T8 + 1000, slant=4.0),
                          row("j2", "JET", T8 + 1010, slant=4.0), row("h", "HELI", T8 + 3000),
                          row("p", "PROP", T8 + 6000, 100)])
    s = [seg(np.zeros(2 * HOUR_S))]
    busy = {ST: np.arange(T8 + 500, T8 + 3500)}
    events = [Event(ST, T8 + 995, T8 + 1005, 1.0),  # two jets: 1 event, 2 wrong_type rows
              Event(ST, T8 + 2990, T8 + 3000, 1.0),  # HELI core
              Event(ST, T8 + 4000, T8 + 4004, 1.0),  # empty sky
              Event(ST, T8 + 6000, T8 + 6004, 1.0)]  # a PROP hit: no false alarm
    tagged = match_tagged(events, truth, s, CFG)
    c = fa_rate_counts(tagged, events, truth, s, busy, CFG)
    assert c == {"jet_core_n": 1, "jet_core_rows": 2, "jet_core_s": 71,
                 "heli_core_n": 1, "heli_core_rows": 1, "heli_core_s": 61,
                 "empty_n": 1, "empty_rows": 1, "empty_s": 2 * HOUR_S - 3000}


def test_rate_table_ratio_and_its_interval():
    t = rate_table(pd.DataFrame([{"jet_core_n": 10, "jet_core_rows": 12, "jet_core_s": HOUR_S,
                                  "heli_core_n": 0, "heli_core_rows": 0, "heli_core_s": 0,
                                  "empty_n": 20, "empty_rows": 20, "empty_s": 10 * HOUR_S}]))
    j = t.set_index("stratum").loc["jet_core"]
    assert j["rate_per_hour"] == 10 and j["ratio_to_empty"] == pytest.approx(5.0)
    p_lo, p_hi = wilson_interval(10, 30)  # conditional binomial: 10 of the 30 FA, 1 h vs 10 h
    assert j["ratio_lo"] == pytest.approx(p_lo / (1 - p_lo) * 10)
    assert j["ratio_hi"] == pytest.approx(p_hi / (1 - p_hi) * 10)
    assert j["rows_per_hour"] == 12


def test_prior_counts():
    truth = pd.DataFrame([row("j", "JET", T8 + 1000, 100), row("p", "PROP", T8 + 3000, 100)])
    s = [seg(np.zeros(HOUR_S))]
    tagged = pd.DataFrame({"station": ST, "start_ts": [T8 + 950, T8 + 2000],
                           "end_ts": [T8 + 960, T8 + 2010],
                           "outcome": ["wrong_type", "false_alarm"], "pass_id": ["j", None]})
    assert prior_counts(tagged, truth, s, CFG) == {
        "n_fa_day": 2, "n_wrong_type_day": 1, "day_s": HOUR_S, "jet_heli_arr_s": 201,
        "jet_heli_arr_tol_s": 221}


def _rows(*rows):
    return pd.DataFrame(rows, columns=["station", "start_ts", "end_ts", "outcome", "pass_id",
                                       "kind"])


def _removers_truth():
    return pd.DataFrame([row("near", "JET", T8 + 1000, slant=4.0),
                         row("far", "JET", T8 + 3000, slant=6.0),
                         row("other", "JET", T8 + 5000, slant=4.0)])


def _id(name: str, cpa: int) -> str:
    return f"{ST}|{name}|{cpa}"


def test_c_removes_false_alarms_only_near_a_jet_within_5_km():
    c = ceiling_removers(_removers_truth(), CFG, 0.0, 0, 0)["C"]
    r = _rows((ST, T8 + 1000, T8 + 1005, "wrong_type", _id("near", T8 + 1000), "pure"),
              (ST, T8 + 3000, T8 + 3005, "wrong_type", _id("far", T8 + 3000), "pure"))
    assert c(r).tolist() == [True, False]


@pytest.mark.parametrize(("start", "end", "removed"), [
    (-75, -40, True), (-75, -41, False),  # class core = CPA - 30 .. CPA + 30, +- 10 s
    (40, 75, True), (41, 75, False)])
def test_u_core_tolerance_is_match_tol_s(start, end, removed):
    u = ceiling_removers(_removers_truth(), CFG, 0.0, 0, 0)["U_core"]
    cpa = T8 + 1000
    r = _rows((ST, cpa + start, cpa + end, "wrong_type", _id("near", cpa), "pure"))
    assert u(r).tolist() == [removed]


def test_e_thins_pure_wrong_type_rows_only_and_nested_by_pass():
    t = _removers_truth()
    ids = [_id("near", T8 + 1000), _id("far", T8 + 3000), _id("other", T8 + 5000)]
    r = _rows((ST, 1, 2, "wrong_type", ids[0], "pure"),
              (ST, 1, 2, "wrong_type", ids[1], "multi_pass"),
              (ST, 1, 2, "wrong_type", ids[2], "co_hit"), (ST, 1, 2, "false_alarm", None, None))
    assert ceiling_removers(t, CFG, 1.0, 1, 0)["E0"](r).tolist() == [True, False, False, False]
    assert not ceiling_removers(t, CFG, 0.0, 1, 0)["E0"](r).any()
    half = ceiling_removers(t, CFG, 0.5, 8, 0)
    pure = _rows(*[(ST, k, k, "wrong_type", ids[k % 3], "pure") for k in range(30)])
    decided = set()
    for k in range(8):  # a pass's rows are removed (or kept) together, at every threshold
        got = half[f"E{k}"](pure)
        assert all(len(set(got[(pure["pass_id"] == i).to_numpy()])) == 1 for i in ids)
        assert np.array_equal(got, half[f"E{k}"](pure.iloc[::-1])[::-1])
        decided |= {tuple(got[:3])}
    assert len(decided) > 1  # the draws differ


def test_excess_share_is_one_minus_null_over_observed():
    assert excess_share(0.4, 0.3) == pytest.approx(0.25)
    assert excess_share(0.3, 0.4) == 0.0
    assert excess_share(0.0, 0.1) == 0.0
