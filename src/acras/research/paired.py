"""paired_stats (plan section 5, "Statistics"): one arm against its reference on the same folds,
slots and scorable core passes.

Two-level cluster bootstrap: per fold, resample study weeks with replacement, then flights
(`truth.flight_ids`: both stations' passes of one passage stay together) within each drawn week.
Every replicate re-chooses each arm's threshold with threshold_for_far's scan on its resampled
val-day weeks, then reads recall at that threshold. Events per threshold candidate are computed
once (`sweep`). Percentile 95% CI, two-sided bootstrap p (for Holm across a short list),
McNemar (exact binomial on discordant passes; descriptive only: passes are clustered).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from acras.config import Config
from acras.evaluate import (
    ScoredSegment,
    is_daytime,
    match_events,
    poisson_interval,
    wilson_interval,
)
from acras.labels import HOUR_S
from acras.research.attribution import FA_OUTCOMES, candidates, events_at
from acras.research.truth import (
    RECALLS,
    event_hits,
    flight_ids,
    is_audible,
    scorable,
    week_of,
)

STOP_FACTOR = 4.0  # sweep candidates until full-data daytime FA/h passes this x the cap
_METRICS = [name for name, _, _ in RECALLS]


@dataclass(frozen=True)
class FoldSplit:
    """One arm on one fold: its val-day segments and truth (threshold) and the segments and truth
    recall is read on (the val ones themselves, or the test group's). Truth views carry the
    research extras (`enrich_truth`) and are the same for both arms."""

    val_segs: list[ScoredSegment]
    val_truth: pd.DataFrame
    segs: list[ScoredSegment]
    truth: pd.DataFrame

    @property
    def on_val(self) -> bool:
        return self.segs is self.val_segs


def _day_seconds_by_week(segs: list[ScoredSegment], cfg: Config) -> pd.Series:
    t = np.concatenate([s.ts[np.isfinite(s.scores) & is_daytime(s.ts, cfg)] for s in segs])
    return pd.Series(week_of(t)).value_counts().sort_index()


def sweep(f: FoldSplit, cfg: Config, stop_factor: float = STOP_FACTOR) -> dict:
    """Per threshold candidate of the val segments, highest first, until full-data daytime FA/h
    exceeds stop_factor x max_fa_per_hour: daytime FA rows per val week (`fa` [n_c, n_weeks])
    and the core and causal hit of every row of f.truth (`core`, `causal` [n_c, n_truth])."""
    secs = _day_seconds_by_week(f.val_segs, cfg)
    weeks = list(secs.index)
    hours = secs.to_numpy(float) / HOUR_S
    fa, core, causal, ths = [], [], [], []
    cands = candidates(f.val_segs, cfg)
    for th in cands:
        ev = events_at(f.val_segs, th, cfg)
        m = match_events(ev, f.val_truth, f.val_segs, cfg)
        m = m[m["outcome"].isin(FA_OUTCOMES) & is_daytime(m["start_ts"], cfg)]
        idx = pd.Index(weeks).get_indexer(week_of(m["start_ts"].to_numpy()))
        fa.append(np.bincount(idx, minlength=len(weeks)))
        c, k = event_hits(ev if f.on_val else events_at(f.segs, th, cfg), f.truth, cfg)
        core.append(c)
        causal.append(k)
        ths.append(float(th))
        if fa[-1].sum() / hours.sum() > stop_factor * cfg.max_fa_per_hour:
            break
    return {"thresholds": np.array(ths), "weeks": weeks, "hours": hours, "fa": np.array(fa),
            "core": np.array(core), "causal": np.array(causal), "complete": len(ths) == len(cands)}


def choose_index(fa: np.ndarray, hours: np.ndarray, w: np.ndarray, cap: float,
                 complete: bool) -> tuple[np.ndarray, np.ndarray]:
    """threshold_for_far's choice per replicate (rows of week weights `w`) over the swept
    candidates: the last before FA/h first exceeds `cap` (the first if it already does).
    `truncated`: never exceeded within an incomplete sweep, so the true choice may lie lower."""
    rate = (w @ fa.T) / (w @ hours)[:, None]
    over = rate > cap
    first = np.where(over.any(axis=1), over.argmax(axis=1), fa.shape[0])
    return np.maximum(first - 1, 0), ~over.any(axis=1) & (not complete)


def pass_weights(week: np.ndarray, flight: np.ndarray, week_counts: np.ndarray,
                 rng: np.random.Generator) -> np.ndarray:
    """Per pass, how often its flight is drawn: each week w drawn week_counts[w] times, and per
    draw its flights resampled with replacement (week, flight: int codes per pass)."""
    out = np.zeros(len(week), dtype=np.int64)
    for w in np.flatnonzero(week_counts):
        in_w = week == w
        fl, inv = np.unique(flight[in_w], return_inverse=True)
        drawn = rng.multinomial(len(fl) * int(week_counts[w]), np.full(len(fl), 1 / len(fl)))
        out[in_w] = drawn[inv]
    return out


def week_draws(n_val: int, n_eval: int, on_val: bool, n_boot: int,
               rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(val week counts, readout week counts), [n_boot, weeks] each: weeks drawn with
    replacement. On val days one draw sets both the threshold and the passes; a test readout
    draws its own weeks."""
    wv = rng.multinomial(n_val, np.full(n_val, 1 / n_val), size=n_boot)
    return wv, wv if on_val else rng.multinomial(n_eval, np.full(n_eval, 1 / n_eval),
                                                 size=n_boot)


def percentile_ci(delta: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of the replicates (NaN, NaN without any)."""
    if not delta.size:
        return (np.nan, np.nan)
    a = (1 - level) / 2
    return (float(np.quantile(delta, a)), float(np.quantile(delta, 1 - a)))


def holm(p: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in input order."""
    order = np.argsort(p)
    adj = np.minimum(1.0, np.maximum.accumulate(
        [(len(p) - i) * p[j] for i, j in enumerate(order)])) if len(p) else []
    out = np.empty(len(p))
    out[order] = adj
    return out.tolist()


def fa_readout(f: FoldSplit, th: float, cfg: Config) -> dict[str, float]:
    m = match_events(events_at(f.segs, th, cfg), f.truth, f.segs, cfg)
    fa = m["outcome"].isin(FA_OUTCOMES)
    fin = [(np.isfinite(s.scores), is_daytime(s.ts, cfg)) for s in f.segs]
    return {"n_fa": int(fa.sum()), "hours": sum(int(a.sum()) for a, _ in fin) / HOUR_S,
            "n_fa_day": int((fa & is_daytime(m["start_ts"], cfg)).sum()),
            "hours_day": sum(int((a & d).sum()) for a, d in fin) / HOUR_S}


def paired_stats(a: list[FoldSplit], b: list[FoldSplit], cfg: Config,
                 inaudible: pd.DataFrame | None = None, n_boot: int = 2000, seed: int = 0,
                 stop_factor: float = STOP_FACTOR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Arm b against reference a, fold by fold (lists aligned by fold). Returns (summary, per
    fold): summary has one row per recall metric (core, causal, audible-only of both) with each
    arm's pooled recall (Wilson), the pooled change b - a, its percentile 95% CI and two-sided
    p over `n_boot` replicates, McNemar's discordant counts (b: a hit, b missed; c: the reverse)
    and exact p, the change per fold and the replicates whose threshold scan was truncated.
    The per-fold frame has each arm's observed threshold (threshold_for_far's), recall counts
    and FA counts (all hours and daytime) on the readout segments; pooled rows add Poisson
    intervals."""
    rng = np.random.default_rng(seed)
    cap = cfg.max_fa_per_hour
    folds, per_fold = [], []
    for k, (fa_, fb_) in enumerate(zip(a, b, strict=True)):
        if not (fa_.truth["pass_id"].equals(fb_.truth["pass_id"])
                and fa_.val_truth["pass_id"].equals(fb_.val_truth["pass_id"])):
            raise ValueError(f"fold {k}: the arms must be read on the same truth passes")
        sw = {"a": sweep(fa_, cfg, stop_factor), "b": sweep(fb_, cfg, stop_factor)}
        t = fa_.truth
        keep = (t["core"].to_numpy(bool) & scorable(t, fa_.segs, cfg)
                & scorable(t, fb_.segs, cfg))
        tk = t[keep]
        weeks = sw["a"]["weeks"] if fa_.on_val else sorted(set(week_of(tk["cpa_sound_ts"])))
        if sw["a"]["weeks"] != sw["b"]["weeks"]:
            raise ValueError(f"fold {k}: the arms' val days differ")
        pweek = pd.Index(weeks).get_indexer(week_of(tk["cpa_sound_ts"].to_numpy()))
        if (pweek < 0).any():
            raise ValueError(f"fold {k}: a readout pass lies outside the val weeks")
        aud = is_audible(tk, inaudible)
        hits = {arm: {"recall_core": s["core"][:, keep], "recall_causal": s["causal"][:, keep],
                      "recall_audible_core": s["core"][:, keep] & aud,
                      "recall_audible_causal": s["causal"][:, keep] & aud}
                for arm, s in sw.items()}
        ones = np.ones((1, len(sw["a"]["weeks"])))
        obs = {arm: int(choose_index(s["fa"], s["hours"], ones, cap, s["complete"])[0][0])
               for arm, s in sw.items()}
        for arm, f in (("a", fa_), ("b", fb_)):
            th = sw[arm]["thresholds"][obs[arm]]
            h = hits[arm]
            per_fold.append({"fold": str(k), "arm": arm, "threshold": th,
                             "n_core": int(keep.sum()), "n_audible": int(aud.sum()),
                             **{n_hit: int(h[m][obs[arm]].sum()) for m, n_hit, _ in RECALLS},
                             **fa_readout(f, th, cfg)})
        folds.append({"sw": sw, "hits": hits, "obs": obs, "pweek": pweek, "aud": aud,
                      "flight": flight_ids(tk, cfg.pass_gap_s), "n_weeks": len(weeks),
                      "val_weeks": len(sw["a"]["weeks"]), "on_val": fa_.on_val})
    num = {arm: {m: np.zeros(n_boot) for m in _METRICS} for arm in "ab"}
    den = {m: np.zeros(n_boot) for m in _METRICS}
    truncated = np.zeros(n_boot, dtype=bool)
    for fd in folds:
        wv, we = week_draws(fd["val_weeks"], fd["n_weeks"], fd["on_val"], n_boot, rng)
        pw = np.array([pass_weights(fd["pweek"], fd["flight"], we[r], rng) for r in range(n_boot)])
        for arm, s in fd["sw"].items():
            idx, tr = choose_index(s["fa"], s["hours"], wv, cap, s["complete"])
            truncated |= tr
            for m in _METRICS:
                num[arm][m] += (pw * fd["hits"][arm][m][idx]).sum(axis=1)
        for m in _METRICS:
            den[m] += (pw * (fd["aud"] if "audible" in m else 1)).sum(axis=1)
    return _summary(folds, num, den, truncated, n_boot), _pool_fa(pd.DataFrame(per_fold))


def _summary(folds: list[dict], num: dict, den: dict, truncated: np.ndarray,
             n_boot: int) -> pd.DataFrame:
    rows = []
    for m in _METRICS:
        hit = {arm: np.concatenate([fd["hits"][arm][m][fd["obs"][arm]] for fd in folds])
               for arm in "ab"}
        n = int(sum((fd["aud"].sum() if "audible" in m else len(fd["aud"])) for fd in folds))
        rec = {arm: hit[arm].sum() / n if n else np.nan for arm in "ab"}
        with np.errstate(invalid="ignore", divide="ignore"):
            delta = num["b"][m] / den[m] - num["a"][m] / den[m]
        delta = delta[np.isfinite(delta)]
        nb = int((hit["a"] & ~hit["b"]).sum())
        nc = int((~hit["a"] & hit["b"]).sum())
        p_boot = min(1.0, 2 * min((delta <= 0).mean(), (delta >= 0).mean())) if delta.size \
            else np.nan
        per_fold = {}
        for k, fd in enumerate(folds):
            h = {arm: fd["hits"][arm][m][fd["obs"][arm]] for arm in "ab"}
            nk = fd["aud"].sum() if "audible" in m else len(fd["aud"])
            per_fold[f"delta_fold{k}"] = (h["b"].sum() - h["a"].sum()) / nk if nk else np.nan
        rows.append({
            "metric": m, "n_passes": n,
            **{f"recall_{arm}": rec[arm] for arm in "ab"},
            **{f"recall_{arm}_{x}": v for arm in "ab"
               for x, v in zip(("lo", "hi"), wilson_interval(int(hit[arm].sum()), n),
                               strict=True)},
            "delta": rec["b"] - rec["a"],
            **dict(zip(("ci_lo", "ci_hi"), percentile_ci(delta), strict=True)),
            "p_boot": p_boot, "mcnemar_b": nb, "mcnemar_c": nc,
            "p_mcnemar": binomtest(nc, nb + nc, 0.5).pvalue if nb + nc else 1.0,
            **per_fold, "n_boot": n_boot, "n_truncated": int(truncated.sum())})
    return pd.DataFrame(rows)


def _pool_fa(per_fold: pd.DataFrame) -> pd.DataFrame:
    """per_fold with a pooled row per arm: counts summed, FA/h (all hours and daytime) with
    Poisson 95% intervals on every row."""
    counts = [c for c in per_fold.columns if c.startswith(("n_", "hours"))]
    pooled = per_fold.groupby("arm", as_index=False)[counts].sum().assign(fold="pooled")
    out = pd.concat([per_fold, pooled], ignore_index=True)
    for fa, h, name in (("n_fa", "hours", "fa_per_hour"), ("n_fa_day", "hours_day",
                                                            "fa_per_hour_day")):
        ci = [poisson_interval(int(k), x) for k, x in zip(out[fa], out[h], strict=True)]
        out[name] = out[fa] / out[h].where(out[h] > 0)
        out[f"{name}_lo"], out[f"{name}_hi"] = [c[0] for c in ci], [c[1] for c in ci]
    return out
