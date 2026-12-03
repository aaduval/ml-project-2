"""X4 score transforms and X5 score averaging, applied to cached per-second scores before
`events_from_scores` (plan section 4). event_merge_s, event_min_s and match_tol_s stay as they
are; the caller re-chooses the threshold on val days per transform or average.

Every output keeps the input's seconds and NaN seconds (so scored hours and scorable passes do
not move), and windows run over clock seconds, never across a gap in a segment's ts.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from acras.evaluate import ScoredSegment

Transform = Callable[[np.ndarray], np.ndarray]


def _rolling(how: str, k: int, center: bool = False) -> Transform:
    """NaN-skipping rolling statistic over the last k seconds (or the k centred on each)."""
    return lambda x: getattr(pd.Series(x).rolling(k, min_periods=1, center=center), how)() \
        .to_numpy()


def _hysteresis(d: float) -> Transform:
    """Δlogit hysteresis as a score: at any threshold th, the seconds with output >= th are the
    runs of logit(score) >= logit(th) - d that hold a second >= th. The output is
    h(t) = max_u min(x_u, d + min x over t..u) in logit space, computed by one pass each way
    (h_R(t) = max(x_t, min(x_t + d, h_R(t + 1))), and mirrored); a second that is its own peak
    keeps its score exactly."""
    def f(p: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(logit(p), nan=-np.inf)
        h = x.copy()
        for order in (range(1, len(x)), range(len(x) - 2, -1, -1)):
            run = x.copy()
            step = 1 if order.step == 1 else -1
            for t in order:  # ponytail: a Python loop, ~1 s per million seconds; numba if slow
                run[t] = max(x[t], min(x[t] + d, run[t - step]))
            h = np.maximum(h, run)
        return np.where(h == x, p, expit(h))
    return f


def _min_duration(k: int) -> Transform:
    """At any threshold th, output >= th exactly on runs of >= k consecutive seconds >= th:
    the max over the k-second windows holding t of each window's min (0 where none is whole)."""
    def f(p: np.ndarray) -> np.ndarray:
        m = pd.Series(np.nan_to_num(p, nan=-np.inf)).rolling(k, min_periods=k).min()
        out = m[::-1].rolling(k, min_periods=1).max()[::-1].to_numpy()
        return np.where(np.isfinite(out), out, 0.0)
    return f


TRANSFORMS: dict[str, Transform] = {
    "none": lambda x: x,
    **{f"mean{k}": _rolling("mean", k) for k in (3, 5, 10)},
    "median5": _rolling("median", 5),
    **{f"hyst{d}": _hysteresis(float(d)) for d in (1, 2)},
    **{f"min{k}": _min_duration(k) for k in (5, 8)},
    # latency ablation only: a centred window reads the future
    **{f"cmean{k}": _rolling("mean", k, center=True) for k in (5, 11)},
}


def _apply(seg: ScoredSegment, f: Transform) -> ScoredSegment:
    if len(seg.ts) == 0:
        return seg
    dense = np.full(int(seg.ts[-1] - seg.ts[0]) + 1, np.nan)
    pos = seg.ts - seg.ts[0]
    dense[pos] = seg.scores
    out = f(dense)[pos].astype(np.float32)
    out[~np.isfinite(seg.scores)] = np.nan
    return ScoredSegment(seg.station, seg.ts, out, seg.sweep)


def transform_scores(segs: list[ScoredSegment], name: str) -> list[ScoredSegment]:
    """`segs` with TRANSFORMS[name] applied to each segment's scores."""
    if name not in TRANSFORMS:
        raise ValueError(f"unknown transform {name!r}; one of {sorted(TRANSFORMS)}")
    return [_apply(s, TRANSFORMS[name]) for s in segs]


def _cdf(ref: list[ScoredSegment]) -> Callable[[np.ndarray], np.ndarray]:
    r = np.sort(np.concatenate([s.scores[np.isfinite(s.scores)] for s in ref]).astype(np.float64))
    return lambda x: np.where(np.isfinite(x), np.searchsorted(r, x, "right") / max(len(r), 1),
                              np.nan)


AVERAGES = ("mean_prob", "mean_logit", "rank")
_EPS = 1e-7


def average_scores(a: list[ScoredSegment], b: list[ScoredSegment], how: str,
                   ref_a: list[ScoredSegment] | None = None,
                   ref_b: list[ScoredSegment] | None = None) -> list[ScoredSegment]:
    """Per second, the average of two arms' scores of the same segments: mean probability, mean
    logit (back to a probability) or rank, each arm's empirical CDF over its reference scores
    (its val-day scores, so a threshold set on val carries to test; default: `a`/`b` themselves)
    averaged. NaN where either arm is NaN. Raises ValueError if the segments do not align."""
    if how not in AVERAGES:
        raise ValueError(f"how must be one of {AVERAGES}, not {how!r}")
    if len(a) != len(b) or any(x.station != y.station or not np.array_equal(x.ts, y.ts)
                               for x, y in zip(a, b, strict=False)):
        raise ValueError("the arms' segments do not align (station and ts)")
    ca, cb = (_cdf(ref_a or a), _cdf(ref_b or b)) if how == "rank" else (None, None)
    out = []
    for x, y in zip(a, b, strict=True):
        p, q = x.scores.astype(np.float64), y.scores.astype(np.float64)
        if how == "mean_prob":
            s = (p + q) / 2
        elif how == "mean_logit":  # clipped so a saturated 0 or 1 stays finite
            s = expit((logit(np.clip(p, _EPS, 1 - _EPS)) + logit(np.clip(q, _EPS, 1 - _EPS))) / 2)
        else:
            s = (ca(p) + cb(q)) / 2
        out.append(ScoredSegment(x.station, x.ts, s.astype(np.float32), x.sweep | y.sweep))
    return out
