"""paired_stats: two-level week/flight bootstrap with the threshold re-chosen per replicate."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from stage0_data import T8, row, seg

from acras_v1.config import CFG
from acras_v1.evaluate import events_from_scores, match_events, threshold_for_far
from acras_v1.labels import DAY_S, HOUR_S
from acras_v1.research.paired import (
    FoldSplit,
    holm,
    paired_stats,
    pass_weights,
    percentile_ci,
    week_draws,
    week_search,
)

CFG1 = dataclasses.replace(CFG, max_fa_per_hour=1.0)
JETS = (4, 12, 12, 12)  # jets at 0.5 per val day (one day per week): 40 over 32 h > 1 FA/h


def _days(prop_level: float, jets=JETS, start: int = T8, seed: int = 0):
    """One 4 h day per week: 6 core PROP passes (flights `p{i}` seen at both stations: the
    second station's copy 30 s later) at `prop_level`, `jets[d]` jets at 0.5, noise < 0.1."""
    rng = np.random.default_rng(seed)
    rows, segs = [], []
    for d, n_jets in enumerate(jets):
        t0 = start + 7 * DAY_S * d
        scores = {st: rng.uniform(0, 0.1, 4 * HOUR_S) for st in ("ACRAS1-8", "ACRAS2-8")}
        for i in range(6):
            cpa = t0 + 600 + 2000 * i
            for k, st in enumerate(scores):
                rows.append(row(f"p{d}{i}", "PROP", cpa + 30 * k, station=st))
                scores[st][cpa + 30 * k - t0: cpa + 30 * k - t0 + 10] = prop_level
        jets_at = [t0 + 1100 + 2000 * i + 600 * j for i in range(6) for j in range(2)]
        for j, cpa in enumerate(jets_at[:n_jets]):  # in the gaps between PROP arrivals
            rows.append(row(f"j{d}{j}", "JET", cpa, 200, slant=4.0))
            scores["ACRAS1-8"][cpa - t0: cpa - t0 + 10] = 0.5
        segs += [seg(s, t0, st) for st, s in scores.items()]
    return pd.DataFrame(rows), segs


def _fold(prop_level: float, **kw) -> FoldSplit:
    truth, segs = _days(prop_level, **kw)
    return FoldSplit(segs, truth, segs, truth)


def _noisy_weeks(seed: int):
    """Three val weeks of 1 h each whose scores have a continuum of false-alarm levels."""
    rng = np.random.default_rng(seed)
    segs = [seg((rng.uniform(0, 1, HOUR_S) ** (2 + w)).astype(np.float32), T8 + 7 * DAY_S * w)
            for w in range(3)]
    truth = pd.DataFrame([row(f"p{w}", "PROP", T8 + 7 * DAY_S * w + 1800, 60) for w in range(3)])
    return segs, truth


def test_replicate_thresholds_follow_threshold_for_far():
    """Unit weeks give threshold_for_far itself; a replicate that draws each week as often as
    it repeats it gives threshold_for_far's choice on those weeks' FA/h (same grids)."""
    refined = 0
    for seed in range(6):
        segs, truth = _noisy_weeks(seed)
        cfg = dataclasses.replace(CFG, max_fa_per_hour=6.0, n_thresholds=12)
        search = week_search(segs, truth, cfg)
        assert search.weeks == sorted(search.weeks) and len(search.weeks) == 3
        ths = search.thresholds(np.array([[1, 1, 1], [2, 2, 2], [3, 0, 0]]))
        assert ths[0] == threshold_for_far(segs, truth, 6.0, cfg)
        assert ths[1] == ths[0]  # only the FA/h counts, not the number of weeks
        off = dataclasses.replace(cfg, threshold_refine_steps=0)
        refined += ths[0] < threshold_for_far(segs, truth, 6.0, off)
        m = match_events(events_from_scores(segs[0], float(ths[2]), cfg), truth, segs, cfg)
        n_fa = m["outcome"].isin(["false_alarm", "wrong_type"]).sum()
        assert n_fa <= 6  # 1 h per week: the cap holds on the week drawn
    assert refined > 3


def test_pass_weights_resample_weeks_then_flights():
    week = np.array([0, 0, 0, 1, 1])
    flight = np.array([0, 0, 1, 2, 3])  # passes 0 and 1: one flight at both stations
    rng = np.random.default_rng(0)
    for _ in range(50):
        counts = rng.multinomial(2, [0.5, 0.5])
        w = pass_weights(week, flight, counts, rng)
        assert w[0] == w[1]
        assert w[[0, 2]].sum() == 2 * counts[0] and w[[3, 4]].sum() == 2 * counts[1]


def test_identical_arms_have_zero_change():
    a = [_fold(0.3)]
    summary, per_fold = paired_stats(a, a, CFG1, n_boot=50, seed=0)
    s = summary.set_index("metric")
    assert list(s.index) == ["recall_core", "recall_causal", "recall_audible_core",
                             "recall_audible_causal"]
    assert (s["delta"] == 0).all() and (s["ci_lo"] == 0).all() and (s["ci_hi"] == 0).all()
    assert (s["p_boot"] == 1).all() and (s["p_mcnemar"] == 1).all()
    assert set(per_fold["arm"]) == {"a", "b"}


def test_threshold_rechoice_carries_the_threshold_noise():
    a, b = [_fold(0.3)], [_fold(0.95)]
    summary, per_fold = paired_stats(a, b, CFG1, n_boot=400, seed=1)
    th = per_fold.set_index(["fold", "arm"])["threshold"]
    assert th[("0", "a")] == threshold_for_far(a[0].val_segs, a[0].val_truth, 1.0, CFG1)
    s = summary.set_index("metric").loc["recall_core"]
    # full data: A's threshold sits above the jets (0.5), so A misses every PROP at 0.3; B at
    # 0.95 hits them all. A replicate drawing the 4-jet week twice or more lets A's threshold
    # under 0.3 (P = 0.26), and A then hits them all too.
    assert (s["recall_a"], s["recall_b"], s["delta"]) == (0.0, 1.0, 1.0)
    assert s["ci_lo"] == 0.0 and s["ci_hi"] == 1.0
    assert 0.3 < s["p_boot"] < 0.8
    assert (s["mcnemar_b"], s["mcnemar_c"]) == (0, 48) and s["p_mcnemar"] < 1e-10
    assert s["n_passes"] == 48


def test_seeded_and_readout_on_other_days():
    a, b = [_fold(0.3)], [_fold(0.95)]
    one = paired_stats(a, b, CFG1, n_boot=40, seed=3)[0]
    pd.testing.assert_frame_equal(one, paired_stats(a, b, CFG1, n_boot=40, seed=3)[0])
    test_truth, test_segs = _days(0.95, jets=(0, 0), start=T8 + 4 * 7 * DAY_S, seed=9)
    fold_a = dataclasses.replace(a[0], segs=test_segs, truth=test_truth)
    fold_b = dataclasses.replace(b[0], segs=test_segs, truth=test_truth)
    s = paired_stats([fold_a], [fold_b], CFG1, n_boot=40, seed=0)[0].set_index("metric")
    assert s.loc["recall_core", "n_passes"] == 24 and s.loc["recall_core", "delta"] == 0


def test_mismatched_truth_raises():
    a, b = _fold(0.3), _fold(0.95)
    other = dataclasses.replace(b, truth=b.truth.iloc[1:])
    with pytest.raises(ValueError, match="same truth"):
        paired_stats([a], [other], CFG1, n_boot=5)


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm([]) == []


def test_on_val_one_week_draw_sets_both_the_threshold_and_the_passes():
    rng = np.random.default_rng(0)
    wv, we = week_draws(4, 4, True, 50, rng)
    assert wv.shape == (50, 4) and (wv.sum(axis=1) == 4).all() and np.array_equal(we, wv)
    wv, we = week_draws(4, 3, False, 50, rng)  # a test readout: its weeks drawn on their own
    assert we.shape == (50, 3) and (we.sum(axis=1) == 3).all()
    assert not np.array_equal(we, wv[:, :3])


def test_percentile_ci_is_95_percent():
    assert percentile_ci(np.arange(1001) / 1000) == pytest.approx((0.025, 0.975))
    assert np.isnan(percentile_ci(np.zeros(0))).all()


def _split_weeks(level_week1: float, level_week2: float) -> FoldSplit:
    """Two weeks, one station, 4 h each, 6 PROP passes per week. Week 1 also has 12 jets at 0.5
    (over the cap whenever it is drawn); week 2 has no false alarm above the noise."""
    rng, rows, segs = np.random.default_rng(5), [], []
    for d, level in enumerate((level_week1, level_week2)):
        t0 = T8 + 7 * DAY_S * d
        scores = rng.uniform(0, 0.02, 4 * HOUR_S)
        for i in range(6):
            cpa = t0 + 600 + 2000 * i
            rows.append(row(f"p{d}{i}", "PROP", cpa))
            scores[cpa - t0: cpa - t0 + 10] = level
            for j in range(2 if d == 0 else 0):
                jet = cpa + 500 + 600 * j
                rows.append(row(f"j{d}{i}{j}", "JET", jet, 200, slant=4.0))
                scores[jet - t0: jet - t0 + 10] = 0.5
        segs.append(seg(scores, t0))
    truth = pd.DataFrame(rows)
    return FoldSplit(segs, truth, segs, truth)


def test_paired_stats_couples_threshold_and_pass_weeks_on_val():
    # A can hit week 2's passes (0.3) only when week 1 (its false alarms) is not drawn. Coupled,
    # that replicate (P = 1/4) holds week 2's passes alone: delta 0, so p_boot = 2 x 1/4. Drawn
    # apart, week 1's undetectable passes mix in and delta 0 is much rarer.
    a, b = _split_weeks(0.0, 0.3), _split_weeks(0.95, 0.95)
    s = paired_stats([a], [b], CFG1, n_boot=600, seed=2)[0].set_index("metric")
    assert s.loc["recall_causal", "delta"] == 1.0
    assert 0.40 < s.loc["recall_causal", "p_boot"] < 0.60


def test_observed_thresholds_are_the_refined_ones():
    segs, truth = _noisy_weeks(1)
    cfg = dataclasses.replace(CFG, max_fa_per_hour=6.0, n_thresholds=12)
    f = FoldSplit(segs, truth, segs, truth)
    per_fold = paired_stats([f], [f], cfg, n_boot=10)[1]
    want = threshold_for_far(segs, truth, 6.0, cfg)
    assert want < threshold_for_far(segs, truth, 6.0,
                                    dataclasses.replace(cfg, threshold_refine_steps=0))
    assert (per_fold.loc[per_fold["fold"] == "0", "threshold"] == want).all()
