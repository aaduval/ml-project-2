"""Stage-0 analysis from the research runner's caches (plan sections 4-6): X1, X2, X4, X5, and
the paired comparison of two runs.

    python -m acras_v1.research.stage0 --x1|--x2|--x4|--x5|--pair --runs x0_cnn[,x0_hgb] [--folds 0,1]

Reads results/research/<run>/fold<k>/ (per-second PROP scores, truth, provenance.json),
recomputes the research truth extras from the current tracks (refusing caches whose data
fingerprint is not the current one), and writes tables under results/research/stage0/, every
row carrying the code version and data fingerprint, with a provenance.json per call.

  --x1  val days only: false-alarm attribution (co-hit / pure / multi-pass), the local-shift
        null and its hour-of-day cross-check, ceilings U / U_core / C / E with chance-hit
        rates, FA rates by sky state, the causal window's tolerance check (gate G1, G1b).
  --x2  val days only: recall of core PROP passes by stratum, with miss shares.
  --x4  each score transform at match_tol_s 10 and 5, threshold re-chosen on val per
        transform; the one picked on val against none with paired_stats.
  --x5  two runs (reference first): mean probability, mean logit and rank averages
        (optionally after --transform), each against the reference with paired_stats + Holm.
  --pair two runs (reference first): each one's readout, the second against the reference with
        paired_stats, recall per station with its change (W-screen's station guard), the airport-path
        slice's recall change (ACRAS2-8 passes at 30-150 deg), false alarms per 24 h by kind; on
        val days the W-screen verdict. A run named in run.EXPERIMENT_FLAGS must carry its flags
        in every fold's provenance.

Seal: everything reads val days by default. --split test reads the test folds (X4, X5, --pair), and
only with --unseal (X0 runs too); it is written under <out>/sealed/. X4 picks its transform on
val days even then, and reads only none and that pick on the test folds.
"""

import argparse
import dataclasses
import json
import logging
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from acras_v1.config import CFG, Config
from acras_v1.dataset import fold_split, slot_days
from acras_v1.evaluate import (
    ScoredSegment,
    is_daytime,
    poisson_interval,
    threshold_for_far,
)
from acras_v1.labels import inaudible_path, load_delta
from acras_v1.models import cv
from acras_v1.research.airport import airport_path_recall
from acras_v1.research.attribution import (
    chance_hits,
    events_at,
    excess_share,
    fa_counts,
    fa_events,
    fa_kinds,
    fa_rate_counts,
    match_tagged,
    oracle_ceilings,
    prior_counts,
    rate_table,
    shift_null,
)
from acras_v1.research.paired import FoldSplit, fa_readout, holm, paired_stats
from acras_v1.research.postproc import (
    AVERAGES,
    LATENCY_ONLY,
    TRANSFORMS,
    average_scores,
    transform_scores,
)
from acras_v1.research.provenance import code_version, data_fingerprint
from acras_v1.research.run import EXPERIMENT_FLAGS, load_scores
from acras_v1.research.strata import strata_recall, vlf_missing
from acras_v1.research.truth import (
    RECALLS,
    enrich_truth,
    event_hits,
    is_audible,
    pass_table,
    peak_offsets,
    recall_counts,
    scorable,
    sky_busy,
    with_recalls,
)

log = logging.getLogger(__name__)

TOLS = (0, 5, 10, 15, 20, 30, 60)  # causal-window tolerances checked (plan section 5)
_HIT_COLS = [k for _, k, _ in RECALLS]


@dataclasses.dataclass(frozen=True)
class Fold:
    """One fold of one run: val segments and truth, the readout split's, and its provenance."""

    k: int
    prov: dict
    val_segs: list[ScoredSegment]
    val_truth: pd.DataFrame
    segs: list[ScoredSegment]
    truth: pd.DataFrame

    def split(self, val_segs: list[ScoredSegment] | None = None,
              segs: list[ScoredSegment] | None = None) -> FoldSplit:
        """A FoldSplit of this fold, its segments optionally replaced (a transform, an average)."""
        v = self.val_segs if val_segs is None else val_segs
        on_val = self.segs is self.val_segs
        return FoldSplit(v, self.val_truth, v if on_val else (self.segs if segs is None else segs),
                         self.truth)


def runner_days(study: cv._Study, k: int, split: str) -> dict[date, set[str]]:
    """The station-days of fold k's `split` slots, as `run._fold` picks them and
    `run.truth_views` builds their truth (a slot without sound included)."""
    _, val, test = fold_split(k, study.cfg.n_groups)
    slots = (cv.val_day_slots([val], study.cfg) if split == "val"
             else cv._test_slots(study, test, cv._all_stations(study.cfg)))
    out: dict[date, set[str]] = {}
    for s in slots:
        for d in slot_days(s):
            out.setdefault(d, set()).add(s.station)
    return out


class _Truths:
    """Enriched truth views, computed once per (fold, split) and shared by the runs."""

    def __init__(self, cfg: Config) -> None:
        self.study = cv._Study.load(cfg)
        self.done: dict[tuple[int, str], tuple[pd.DataFrame, pd.DataFrame]] = {}

    def get(self, k: int, split: str, truth: pd.DataFrame) -> pd.DataFrame:
        key = (k, split)
        if key not in self.done:
            st = self.study
            self.done[key] = (truth, enrich_truth(truth, runner_days(st, k, split), st.cfg,
                                                  st.passes, st.delta))
        cached, enriched = self.done[key]
        if not cached.equals(truth):
            raise ValueError(f"fold {k} {split}: the runs' cached truth differs")
        return enriched


def load_folds(cache_root: Path, runs: list[str], folds: list[int] | None, split: str,
               truths: _Truths) -> dict[str, list[Fold]]:
    """Each run's folds (default: every fold<k> of the first run) from its caches."""
    if folds is None:
        folds = sorted(int(p.name[4:]) for p in (cache_root / runs[0]).glob("fold*"))
    out: dict[str, list[Fold]] = {}
    for r in runs:
        out[r] = []
        for k in folds:
            d = cache_root / r / f"fold{k}"
            if not d.is_dir():
                raise FileNotFoundError(f"no cache {d}")
            prov = json.loads((d / "provenance.json").read_text())
            val = load_scores(d / "val_scores.parquet")["PROP"]
            vt = truths.get(k, "val", pd.read_parquet(d / "val_truth_PROP.parquet"))
            if split == "val":
                out[r].append(Fold(k, prov, val, vt, val, vt))
                continue
            seg = load_scores(d / f"{split}_scores.parquet")["PROP"]
            t = truths.get(k, split, pd.read_parquet(d / f"{split}_truth_PROP.parquet"))
            out[r].append(Fold(k, prov, val, vt, seg, t))
    return out


def _check_data(folds: dict[str, list[Fold]], cfg: Config) -> str:
    fps = {f.prov["data_fp"] for fs in folds.values() for f in fs}
    now = data_fingerprint(cfg)
    if fps != {now}:
        raise ValueError(f"caches were built from data {sorted(fps)}, the data is now {now}: "
                         "the truth extras would not match the cached truth; rerun the runner")
    return now


def _pool(rows: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """rows (one per fold) plus a pooled row per `by` group: counts summed, recalls (Wilson) and
    chance-hit recalls recomputed."""
    counts = [c for c in rows.columns if c.startswith(("n_", "chance_n_", "hours"))]
    pooled = rows.groupby(by, as_index=False, sort=False)[counts].sum(min_count=1).assign(
        fold="pooled")
    out = with_recalls(pd.concat([rows, pooled], ignore_index=True))
    for name, k, n in RECALLS[:2]:
        if f"chance_{k}" in out:
            out[f"chance_{name}"] = out[f"chance_{k}"] / out[n].where(out[n] > 0)
    for fa, h, name in (("n_fa", "hours", "fa_per_hour"), ("n_fa_day", "hours_day",
                                                            "fa_per_hour_day")):
        if fa in out:
            ci = [poisson_interval(int(k), x) for k, x in zip(out[fa], out[h], strict=True)]
            out[name] = out[fa] / out[h].where(out[h] > 0)
            out[f"{name}_lo"], out[f"{name}_hi"] = [c[0] for c in ci], [c[1] for c in ci]
    return out


def _deltas(df: pd.DataFrame, by: list[str], ref: dict[str, Any]) -> pd.DataFrame:
    """Each recall minus that of the `ref` row (column values) with the same fold and `by`."""
    base = df.loc[np.logical_and.reduce([df[c] == v for c, v in ref.items()])]
    keys = ["fold", *by]
    m = df[keys].merge(base[[*keys, *[n for n, _, _ in RECALLS]]], on=keys, how="left")
    return df.assign(**{f"delta_{n}": df[n].to_numpy() - m[n].to_numpy() for n, _, _ in RECALLS})


# --- X1 ----------------------------------------------------------------------------------------

def _null_shares(null: pd.DataFrame) -> dict[str, float]:
    s = null["n_wrong_type"] / null["n_fa_rows"].where(null["n_fa_rows"] > 0)
    p = null["n_pure"] / null["n_events"].where(null["n_events"] > 0)
    return {"mean": float(s.mean()), "lo": float(s.quantile(0.025)),
            "hi": float(s.quantile(0.975)), "pure_per_event": float(p.mean())}


def _ratio(a: float, b: float) -> float:
    return a / b if b else np.nan


def _attribution_row(fold: str, every: dict, fa: dict, null: pd.DataFrame, hour: pd.DataFrame,
                     prior: dict, threshold: float = np.nan) -> dict:
    """every: fa_counts of all daytime rows at `threshold`, production's on the fold's val days
    (G1b, the prior); fa: of the false-alarm events alone, the ones the null shifts (the excess
    is read on those)."""
    share = _ratio(fa["n_wrong_type"], fa["n_fa_rows"])
    n, h = _null_shares(null), _null_shares(hour)
    return {"fold": fold, "threshold": threshold, **every,
            **{f"fa_{k}": v for k, v in fa.items()}, **prior,
            "wrong_type_share": _ratio(every["n_wrong_type"], every["n_fa_rows"]),
            "g1b_share": _ratio(every["n_co_hit"] + every["n_multi_pass"], every["n_wrong_type"]),
            "fa_wrong_type_share": share, "null_wrong_type_share": n["mean"],
            "null_lo": n["lo"], "null_hi": n["hi"], "excess_points": share - n["mean"],
            # the null's 2.5-97.5% band carried to the excess: null spread only, not a CI of
            # the observed share
            "excess_null_band_lo": share - n["hi"], "excess_null_band_hi": share - n["lo"],
            "hour_null_wrong_type_share": h["mean"], "hour_null_lo": h["lo"],
            "hour_null_hi": h["hi"], "pure_per_event": _ratio(fa["n_pure"], fa["n_events"]),
            "null_pure_per_event": n["pure_per_event"],
            "prior_wrong_type_share_day": _ratio(prior["n_wrong_type_day"], prior["n_fa_day"]),
            "prior_jet_heli_cover": _ratio(prior["jet_heli_arr_s"], prior["day_s"]),
            "prior_jet_heli_cover_tol": _ratio(prior["jet_heli_arr_tol_s"], prior["day_s"])}


def pooled_excess_share(att: pd.DataFrame) -> float:
    """`excess_share` of the attribution table's pooled row."""
    r = att[att["fold"] == "pooled"].iloc[0]
    return excess_share(r["pure_per_event"], r["null_pure_per_event"])


def _sum(dicts: list[dict]) -> dict:
    return {k: sum(d[k] for d in dicts) for k in dicts[0]}


def _x1_fold(f: Fold, cfg: Config, a: argparse.Namespace) -> dict[str, Any]:
    """One fold's attribution parts at production's threshold (threshold_for_far, refined) on
    its val days."""
    segs, truth = f.val_segs, f.val_truth
    th = threshold_for_far(segs, truth, cfg.max_fa_per_hour, cfg)
    events = events_at(segs, th, cfg)
    tagged = match_tagged(events, truth, segs, cfg)
    fev = fa_events(tagged, events, cfg)
    base = truth["core"].to_numpy(bool) & scorable(truth, segs, cfg)
    tols = [{"fold": str(f.k), "tol_s": tol, "n_core": int(base.sum()),
             "n_causal_hit": int(event_hits(events, truth, cfg, tol)[1][base].sum())}
            for tol in TOLS]
    return {"threshold": th, "every": fa_counts(tagged[is_daytime(tagged["start_ts"], cfg)]),
            "fa": fa_counts(match_tagged(fev, truth, segs, cfg)),
            "null": shift_null(fev, truth, segs, cfg, a.n_null, a.seed),
            "hour": shift_null(fev, truth, segs, cfg, a.n_null, a.seed, how="hour"),
            "prior": prior_counts(tagged, truth, segs, cfg),
            "rates": {"fold": str(f.k), **fa_rate_counts(
                tagged, events, truth, segs, sky_busy(cfg, segs, load_delta(cfg)), cfg)},
            "tols": tols,
            "peaks": peak_offsets(truth, segs)[base & event_hits(events, truth, cfg)[0]]}


def x1(folds: list[Fold], cfg: Config, inaudible: pd.DataFrame | None,
       a: argparse.Namespace) -> dict[str, pd.DataFrame]:
    parts = [_x1_fold(f, cfg, a) for f in folds]
    keys = ("every", "fa", "null", "hour", "prior", "threshold")
    att = pd.DataFrame([*(_attribution_row(str(f.k), *(p[k] for k in keys))
                          for f, p in zip(folds, parts, strict=True)),
                        _attribution_row("pooled", _sum([p["every"] for p in parts]),
                                         _sum([p["fa"] for p in parts]),
                                         sum(p["null"] for p in parts),
                                         sum(p["hour"] for p in parts),
                                         _sum([p["prior"] for p in parts]))])
    excess = pooled_excess_share(att)
    ceilings = []
    for f, p in zip(folds, parts, strict=True):
        aud = is_audible(f.val_truth, inaudible)
        c = oracle_ceilings(f.val_segs, f.val_truth, cfg, excess, a.n_draws, a.seed, aud)
        base = c["ceiling"] == "base"
        if c.loc[base, "threshold"].iloc[0] != p["threshold"]:
            raise RuntimeError(f"fold {f.k}: the ceilings' base threshold is not production's")
        chance = chance_hits(events_at(f.val_segs, p["threshold"], cfg), f.val_truth, f.val_segs,
                             cfg, a.n_chance, a.seed, aud)
        c.loc[base, [f"chance_{k}" for k in _HIT_COLS]] = [chance[k] for k in _HIT_COLS]
        ceilings.append(c.assign(fold=str(f.k)))
    ceil = _deltas(_pool(pd.concat(ceilings, ignore_index=True), ["ceiling"]), [],
                   {"ceiling": "base"})
    tol = pd.DataFrame([t for p in parts for t in p["tols"]])
    tol = pd.concat([tol, tol.groupby("tol_s", as_index=False)[["n_core", "n_causal_hit"]].sum()
                     .assign(fold="pooled")], ignore_index=True)
    off = np.concatenate([p["peaks"] for p in parts])
    q = {f"q{int(x * 100)}": float(np.quantile(off, x)) if off.size else np.nan
         for x in (0.05, 0.25, 0.5, 0.75, 0.95)}
    peak = pd.DataFrame([{"n": off.size, **q, "share_in_0_window": float(
        ((off >= 0) & (off <= cfg.window_s)).mean()) if off.size else np.nan}])
    rates = pd.DataFrame([p["rates"] for p in parts])
    rate = pd.concat([*(rate_table(rates[rates["fold"] == r].drop(columns="fold")).assign(fold=r)
                        for r in rates["fold"]),
                      rate_table(rates.drop(columns="fold")).assign(fold="pooled")],
                     ignore_index=True)
    return {"attribution": att.assign(excess_share_E=excess), "ceilings": ceil,
            "fa_rate": rate,
            "causal_tol": tol.assign(recall_causal=tol["n_causal_hit"] / tol["n_core"]),
            "peaks": peak}


# --- X2 ----------------------------------------------------------------------------------------

def x2(folds: list[Fold], cfg: Config, inaudible: pd.DataFrame | None) -> pd.DataFrame:
    pts, vlf = [], []
    for f in folds:
        th = threshold_for_far(f.val_segs, f.val_truth, cfg.max_fa_per_hour, cfg)
        pts.append(pass_table(events_at(f.val_segs, th, cfg), f.val_truth, f.val_segs, cfg,
                              is_audible(f.val_truth, inaudible)))
        vlf.append(vlf_missing(f.val_truth, cfg))
    return strata_recall(pd.concat(pts, ignore_index=True), cfg, np.concatenate(vlf))


# --- X4 / X5 -----------------------------------------------------------------------------------

def readout(fs: FoldSplit, cfg: Config, inaudible: pd.DataFrame | None, n_chance: int,
            seed: int) -> dict[str, Any]:
    """Threshold re-chosen on fs's val days, then recall counts, FA counts and chance hits on its
    readout segments."""
    th = threshold_for_far(fs.val_segs, fs.val_truth, cfg.max_fa_per_hour, cfg)
    ev = events_at(fs.segs, th, cfg)
    aud = is_audible(fs.truth, inaudible)
    chance = chance_hits(ev, fs.truth, fs.segs, cfg, n_chance, seed, aud) if n_chance else {}
    return {"threshold": th, **recall_counts(pass_table(ev, fs.truth, fs.segs, cfg, aud)),
            **fa_readout(fs, th, cfg), **{f"chance_{k}": chance.get(k, np.nan) for k in _HIT_COLS}}


def pick_transform(t: pd.DataFrame, tol: int) -> str:
    """The transform with the largest min(change in recall_core, change in causal recall) on the
    pooled rows at match_tol_s = tol; never none or a LATENCY_ONLY one."""
    pick = t[(t["fold"] == "pooled") & (t["match_tol_s"] == tol)
             & ~t["transform"].isin(("none", *LATENCY_ONLY))]
    return str(pick.loc[np.minimum(pick["delta_recall_core"], pick["delta_recall_causal"])
                        .idxmax(), "transform"])


def _x4_table(splits: dict[str, list[FoldSplit]], folds: list[Fold], cfg: Config,
              inaudible: pd.DataFrame | None, a: argparse.Namespace) -> pd.DataFrame:
    """readout() of every transform's splits at match_tol_s cfg's and 5, pooled, with each
    recall's change against none."""
    rows = [{"transform": name, "match_tol_s": tol, "fold": str(f.k),
             **readout(fs, dataclasses.replace(cfg, match_tol_s=tol), inaudible, a.n_chance,
                       a.seed)}
            for name, fss in splits.items() for tol in dict.fromkeys((cfg.match_tol_s, 5))
            for f, fs in zip(folds, fss, strict=True)]
    return _deltas(_pool(pd.DataFrame(rows), ["transform", "match_tol_s"]), ["match_tol_s"],
                   {"transform": "none"})


def x4(folds: list[Fold], cfg: Config, inaudible: pd.DataFrame | None,
       a: argparse.Namespace) -> dict[str, pd.DataFrame]:
    """Every transform read on val days and the pick made there (`pick_transform`); a test
    readout then reads only none and the pick (selection table beside it)."""
    val = {name: [FoldSplit(v, f.val_truth, v, f.val_truth)
                  for f in folds for v in [transform_scores(f.val_segs, name)]]
           for name in TRANSFORMS}
    sel = _x4_table(val, folds, cfg, inaudible, a)
    best = pick_transform(sel, cfg.match_tol_s)
    log.info("X4: the val-selected transform is %s", best)
    sel = sel.assign(selected=sel["transform"] == best)
    on_val = all(f.segs is f.val_segs for f in folds)
    read = {n: val[n] if on_val else [f.split(fs.val_segs, transform_scores(f.segs, n))
                                      for f, fs in zip(folds, val[n], strict=True)]
            for n in ("none", best)}
    summary, per_fold = paired_stats(read["none"], read[best], cfg, inaudible, a.n_boot, a.seed)
    out = {"transforms": sel} if on_val else {
        "selection": sel,
        "transforms": _x4_table(read, folds, cfg, inaudible, a).assign(selected=lambda d: d[
            "transform"] == best)}
    return {**out, "paired": summary.assign(comparison=f"none vs {best}"),
            "paired_folds": per_fold.assign(comparison=f"none vs {best}")}


def x5(ref: list[Fold], other: list[Fold], names: tuple[str, str], cfg: Config,
       inaudible: pd.DataFrame | None, a: argparse.Namespace) -> dict[str, pd.DataFrame]:
    def tf(segs: list[ScoredSegment]) -> list[ScoredSegment]:
        return transform_scores(segs, a.transform)

    arms: dict[str, list[FoldSplit]] = {
        names[0]: [f.split(tf(f.val_segs), tf(f.segs)) for f in ref],
        names[1]: [f.split(tf(f.val_segs), tf(f.segs)) for f in other]}
    for how in AVERAGES:
        arms[how] = [f.split(tf(average_scores(f.val_segs, g.val_segs, how)),
                             tf(average_scores(f.segs, g.segs, how, f.val_segs, g.val_segs)))
                     for f, g in zip(ref, other, strict=True)]
    rows = [{"method": m, "transform": a.transform, "fold": str(f.k),
             **readout(fs, cfg, inaudible, a.n_chance, a.seed)}
            for m, splits in arms.items() for f, fs in zip(ref, splits, strict=True)]
    t = _deltas(_pool(pd.DataFrame(rows), ["method"]), [], {"method": names[0]})
    summaries, per = [], []
    for how in AVERAGES:
        s, pf = paired_stats(arms[names[0]], arms[how], cfg, inaudible, a.n_boot, a.seed)
        summaries.append(s.assign(comparison=f"{names[0]} vs {how}"))
        per.append(pf.assign(comparison=f"{names[0]} vs {how}"))
    paired = pd.concat(summaries, ignore_index=True)
    paired["p_holm"] = paired.groupby("metric")["p_boot"].transform(lambda p: holm(list(p)))
    return {"average": t, "paired": paired, "paired_folds": pd.concat(per, ignore_index=True)}


def check_arm_flags(folds: dict[str, list[Fold]]) -> None:
    """Raise ValueError naming the run if a run named in EXPERIMENT_FLAGS has a fold whose
    cached provenance `flags` lack that arm's flag values (a cache from before `flags` too)."""
    for r, fs in folds.items():
        want = EXPERIMENT_FLAGS.get(r, {})
        for f in fs:
            got = f.prov.get("flags", {})
            if any(got.get(k) != v for k, v in want.items()):
                raise ValueError(f"run {r} fold {f.k}: its cache was run with flags {got}, not "
                                 f"the arm's {want}; rerun the arm")


# --- paired comparison (W-screen, W-final) -----------------------------------------------------

W_SCREEN_GAIN = 0.01  # recall_core and causal recall both up by at least this (CRNN spec 5.6)
W_SCREEN_STATION_DROP = 0.03  # and no station's recall_core or causal recall down by more
_BOUND_TOL = 1e-9  # recalls are count ratios: a change of exactly a bound is not lost to rounding
_STATION_COLS = ["level", "n_core", "n_core_hit", "n_causal_hit", "recall_core", "recall_causal"]


def station_recall(splits: list[FoldSplit], cfg: Config,
                   inaudible: pd.DataFrame | None) -> pd.DataFrame:
    """Per station (`level`), pooled over the folds: core passes, hits and both recalls, each
    fold read at the threshold chosen on its val segments (as `readout`)."""
    pts = []
    for fs in splits:
        th = threshold_for_far(fs.val_segs, fs.val_truth, cfg.max_fa_per_hour, cfg)
        pts.append(pass_table(events_at(fs.segs, th, cfg), fs.truth, fs.segs, cfg,
                              is_audible(fs.truth, inaudible)))
    st = strata_recall(pd.concat(pts, ignore_index=True), cfg)
    return st.loc[st["stratum"] == "station", _STATION_COLS].reset_index(drop=True)


def w_screen(paired: pd.DataFrame, stations: pd.DataFrame, path: pd.DataFrame) -> bool:
    """W-screen: recall_core and causal recall both up by >= W_SCREEN_GAIN (`paired`'s delta)
    and no station's `d_core` or `d_causal` below -W_SCREEN_STATION_DROP, nor the airport-path
    slice's `d_core` (`path`, as `airport_path_recall` with d_core). A missing value fails."""
    d = paired.set_index("metric")["delta"]
    gain = d.reindex(["recall_core", "recall_causal"]) >= W_SCREEN_GAIN - _BOUND_TOL
    guard = stations[["d_core", "d_causal"]] >= -W_SCREEN_STATION_DROP - _BOUND_TOL
    air = path["d_core"] >= -W_SCREEN_STATION_DROP - _BOUND_TOL
    return bool(gain.all() and guard.to_numpy().all() and not path.empty and air.all())


def _fa_kind_table(arms: list[list[FoldSplit]], rows: list[dict], names: tuple[str, str],
                   cfg: Config) -> pd.DataFrame:
    """Per method: false-alarm events per 24 h of each `fa_kinds` kind, each fold at the threshold
    and over the scored hours of its `readout` row, pooled over the folds."""
    out = []
    for n, splits in zip(names, arms, strict=True):
        mine = [r for r in rows if r["method"] == n]
        counts = Counter()
        for fs, r in zip(splits, mine, strict=True):
            counts.update(fa_kinds(events_at(fs.segs, r["threshold"], cfg), fs.truth, fs.segs, cfg))
        hours = sum(r["hours"] for r in mine)
        out.append({"method": n, "hours": hours,
                    **{k: 24 * v / hours if hours else np.nan for k, v in counts.items()}})
    return pd.DataFrame(out)


def pair(ref: list[Fold], other: list[Fold], names: tuple[str, str], cfg: Config,
         inaudible: pd.DataFrame | None, a: argparse.Namespace) -> dict[str, pd.DataFrame]:
    """`names[1]` against the reference `names[0]` on the same folds: each one's readout (pooled,
    with changes against the reference), paired_stats (one comparison: p_holm is its bootstrap
    p) and recall per station with its change. On val days the W-screen verdict is logged and
    joins the paired table."""
    arms = [[f.split() for f in fs] for fs in (ref, other)]
    rows = [{"method": n, "fold": str(f.k), **readout(fs, cfg, inaudible, a.n_chance, a.seed)}
            for n, splits in zip(names, arms, strict=True)
            for f, fs in zip(ref, splits, strict=True)]
    readouts = _deltas(_pool(pd.DataFrame(rows), ["method"]), [], {"method": names[0]})
    summary, per_fold = paired_stats(*arms, cfg, inaudible, a.n_boot, a.seed)
    comparison = f"{names[0]} vs {names[1]}"
    paired = summary.assign(comparison=comparison, p_holm=summary["p_boot"])
    st = pd.concat([station_recall(s, cfg, inaudible).assign(method=n)
                    for n, s in zip(names, arms, strict=True)], ignore_index=True)
    base = st[st["method"] == names[0]].set_index("level")
    st = st.assign(**{f"d_{m}": st[f"recall_{m}"] - st["level"].map(base[f"recall_{m}"])
                      for m in ("core", "causal")})
    air = pd.concat([airport_path_recall(s, cfg, inaudible).assign(method=n)
                     for n, s in zip(names, arms, strict=True)], ignore_index=True)
    air = air.assign(d_core=air["recall_core"] - air["level"].map(
        air[air["method"] == names[0]].set_index("level")["recall_core"]))
    kinds = _fa_kind_table(arms, rows, names, cfg)
    if all(f.segs is f.val_segs for f in ref):
        ok = w_screen(paired, st, air[air["method"] == names[1]])
        log.info("W-screen %s: %s", comparison, "pass" if ok else "fail")
        paired = paired.assign(w_screen=ok)
    return {"readouts": readouts, "paired": paired,
            "paired_folds": per_fold.assign(comparison=comparison), "stations": st,
            "airport_path": air, "fa_kinds": kinds}


# --- CLI ---------------------------------------------------------------------------------------

def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m acras_v1.research.stage0", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    tool = p.add_mutually_exclusive_group(required=True)
    for t in ("x1", "x2", "x4", "x5", "pair"):
        tool.add_argument(f"--{t}", action="store_const", const=t, dest="tool")
    p.add_argument("--runs", required=True, type=lambda s: s.split(","),
                   help="cached runs under results/research, comma list (X5, --pair: reference "
                        "first)")
    p.add_argument("--folds", type=lambda s: [int(f) for f in s.split(",")], default=None)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--unseal", action="store_true",
                   help="allow a test-fold readout (any run; after the short list), written "
                        "under <out>/sealed/")
    p.add_argument("--transform", default="none", choices=sorted(TRANSFORMS),
                   help="X5: transform applied after averaging and to the single arms")
    p.add_argument("--n-null", type=int, default=200)
    p.add_argument("--n-draws", type=int, default=50)
    p.add_argument("--n-chance", type=int, default=50)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache-root", type=Path, default=None,
                   help="default: <results>/research")
    p.add_argument("--out", type=Path, default=None, help="default: <results>/research/stage0")
    p.add_argument("--allow-dirty-src", action="store_true")
    return p


def _write(tables: dict[str, pd.DataFrame], out: Path, stem: str, meta: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        tool, rest = stem.split("_", 1)
        path = out / f"{tool}_{name}_{rest}.csv"
        df.assign(code_version=meta["code_version"], data_fp=meta["data_fp"]).to_csv(path,
                                                                                    index=False)
        log.info("wrote %s", path)
    (out / f"{stem}.provenance.json").write_text(json.dumps(meta, indent=1, sort_keys=True))


def main(argv: list[str] | None = None, cfg: Config = CFG) -> int:
    p = _parser()
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.tool in ("x1", "x2") and a.split != "val":
        p.error(f"--{a.tool} reads val days only")
    if a.tool in ("x5", "pair") and (len(a.runs) != 2 or a.runs[0] == a.runs[1]):
        p.error(f"--{a.tool} needs exactly two different runs, the reference first")
    sealed = a.split == "test"
    if sealed and not a.unseal:
        raise PermissionError(f"{a.runs}: test folds are sealed (X0 too); pass --unseal once "
                              "the short list is registered (plan, selection hygiene)")
    sha = code_version(allow_dirty=a.allow_dirty_src)
    root = a.cache_root or cfg.results_dir() / "research"
    folds = load_folds(root, a.runs, a.folds, a.split, _Truths(cfg))
    fp = _check_data(folds, cfg)
    inaudible = pd.read_parquet(inaudible_path(cfg)) if inaudible_path(cfg).exists() else None
    if inaudible is None:
        log.warning("no inaudible.parquet: audible-only recall equals recall")
    out = (a.out or cfg.results_dir() / "research" / "stage0") / ("sealed" if sealed else "")
    meta = {"tool": a.tool, "runs": a.runs, "split": a.split, "code_version": sha,
            "data_fp": fp, "args": {k: str(v) for k, v in vars(a).items()},
            "caches": {r: {str(f.k): f.prov for f in fs} for r, fs in folds.items()}}
    if a.tool == "pair":
        check_arm_flags(folds)
    if a.tool in ("x5", "pair"):
        tool = x5 if a.tool == "x5" else pair
        tables = tool(folds[a.runs[0]], folds[a.runs[1]], (a.runs[0], a.runs[1]), cfg, inaudible,
                      a)
        _write(tables, out, f"{a.tool}_{a.runs[0]}_{a.runs[1]}_{a.split}", meta)
        return 0
    for r in a.runs:
        if a.tool == "x1":
            tables = x1(folds[r], cfg, inaudible, a)
        elif a.tool == "x2":
            tables = {"strata": x2(folds[r], cfg, inaudible)}
        else:
            tables = x4(folds[r], cfg, inaudible, a)
        _write(tables, out, f"{a.tool}_{r}_{a.split}", {**meta, "runs": [r]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
