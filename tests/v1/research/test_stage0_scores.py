"""X4 score transforms and X5 score averaging (synthetic segments)."""

import numpy as np
import pytest
from scipy.special import expit, logit
from stage0_data import T8, seg

from acras_v1.evaluate import ScoredSegment
from acras_v1.research.postproc import (
    LATENCY_ONLY,
    TRANSFORMS,
    average_scores,
    transform_scores,
)


def _one(name: str, scores, ts=None) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float32)
    t = T8 + (np.arange(s.size) if ts is None else np.asarray(ts))
    out = transform_scores([ScoredSegment("ACRAS1-8", t, s, np.zeros(s.size, bool))], name)[0]
    assert np.array_equal(out.ts, t) and out.station == "ACRAS1-8"
    return out.scores


def test_registry_is_the_pre_registered_grid():
    assert set(TRANSFORMS) == {"none", "mean3", "mean5", "mean10", "median5", "hyst1", "hyst2",
                               "min5", "min8", "cmean5", "cmean11"}
    with pytest.raises(ValueError, match="unknown transform"):
        transform_scores([seg(np.zeros(3))], "mean4")
    assert np.array_equal(_one("none", [0.1, 0.2]), np.float32([0.1, 0.2]))


def test_trailing_and_centred_means_and_median():
    assert _one("mean3", [0, 0, 0.9, 0, 0]) == pytest.approx([0, 0, 0.3, 0.3, 0.3])
    assert _one("cmean5", [0, 0, 0.5, 0, 0]) == pytest.approx([0.5 / 3, 0.125, 0.1, 0.125,
                                                                0.5 / 3])
    assert _one("median5", [0, 0, 1, 1, 1, 0, 0]) == pytest.approx([0, 0, 0, 0.5, 1, 1, 1])
    # NaN stays NaN and is skipped inside a window; a gap in ts is not bridged
    got = _one("mean3", [0.6, np.nan, 0.3])
    assert got[0] == pytest.approx(0.6) and np.isnan(got[1]) and got[2] == pytest.approx(0.45)
    assert _one("mean3", [0.9, 0.9, 0.9, 0.0], ts=[0, 1, 2, 10]) == pytest.approx(
        [0.9, 0.9, 0.9, 0.0])


def _from_first_seed(mask: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """Seconds of runs of `mask` at or after the run's first `seed` second (causal: a run is
    switched on by a seed and never backdated before it)."""
    out = np.zeros(mask.size, bool)
    on = False
    for i in range(mask.size):
        on = bool(mask[i]) and (on or bool(seed[i]))
        out[i] = on
    return out


@pytest.mark.parametrize("d", [1, 2])
def test_hysteresis_is_causal_and_exact_at_every_threshold(d):
    """h(t) = max(x_t, min(x_t + d, h(t - 1))): once on at logit(th), stays on while the logit
    stays >= logit(th) - d; never on before the first second >= th."""
    rng = np.random.default_rng(d)
    s = expit(np.cumsum(rng.normal(0, 0.8, 400)) / 3).astype(np.float32)
    s[[50, 51, 200]] = np.nan
    got = _one(f"hyst{d}", s)
    x = logit(s.astype(np.float64))
    assert np.isnan(got[[50, 51, 200]]).all()
    for th in np.quantile(s[np.isfinite(s)], [0.3, 0.6, 0.9]):
        low = np.nan_to_num(x, nan=-np.inf) >= logit(np.float64(th)) - d
        expected = _from_first_seed(low, np.nan_to_num(s, nan=-1) >= th)
        assert np.array_equal(np.nan_to_num(got, nan=-1) >= th, expected)


@pytest.mark.parametrize("k", [5, 8])
def test_minimum_duration_fires_once_the_score_has_held_k_seconds(k):
    rng = np.random.default_rng(k)
    s = rng.random(500).astype(np.float32)
    s[100] = np.nan
    got = _one(f"min{k}", s)
    for th in (0.3, 0.5, 0.7):
        above = np.nan_to_num(s, nan=-1) >= th
        expected = np.array([i >= k - 1 and above[i - k + 1:i + 1].all() for i in range(s.size)])
        assert np.array_equal(np.nan_to_num(got, nan=-1) >= th, expected)


@pytest.mark.parametrize("name", sorted(set(TRANSFORMS) - set(LATENCY_ONLY)))
def test_selectable_transforms_never_read_the_future(name):
    rng = np.random.default_rng(7)
    s = expit(rng.normal(0, 2, 300)).astype(np.float32)
    future = s.copy()
    future[150:] = expit(rng.normal(0, 2, 150))
    assert np.array_equal(_one(name, s)[:150], _one(name, future)[:150], equal_nan=True)


def test_latency_only_transforms_are_the_centred_ones():
    assert set(LATENCY_ONLY) == {"cmean5", "cmean11"}


def test_average_scores():
    a = [seg(np.array([0.2, 0.8, np.nan, 0.5]))]
    b = [seg(np.array([0.4, 0.4, 0.3, 0.5]))]
    assert average_scores(a, b, "mean_prob")[0].scores == pytest.approx(
        [0.3, 0.6, np.nan, 0.5], nan_ok=True)
    want = expit((logit(np.array([0.2, 0.8])) + logit(np.array([0.4, 0.4]))) / 2)
    assert average_scores(a, b, "mean_logit")[0].scores[:2] == pytest.approx(want)
    sure = average_scores([seg(np.array([1.0]))], [seg(np.array([0.0]))], "mean_logit")
    assert sure[0].scores == pytest.approx([0.5])  # saturated scores stay finite
    # rank: each arm's empirical CDF over its reference (val) scores, then averaged
    r = average_scores(a, b, "rank")[0].scores
    assert r == pytest.approx([(1 / 3 + 3 / 4) / 2, (3 / 3 + 3 / 4) / 2, np.nan,
                               (2 / 3 + 4 / 4) / 2], nan_ok=True)
    ref = average_scores(a, b, "rank", ref_a=[seg(np.array([0.0, 1.0]))],
                         ref_b=[seg(np.array([0.0, 1.0]))])[0].scores
    assert ref[0] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="align"):
        average_scores(a, [seg(np.zeros(4), T8 + 1)], "mean_prob")
    with pytest.raises(ValueError, match="how"):
        average_scores(a, b, "max")
