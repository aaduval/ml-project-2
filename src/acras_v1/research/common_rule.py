"""The scoring rule shared with the other team (agreed 2026-12-15), beside our own (evaluate.py):

1. alarms are runs of seconds at or above the threshold, merged over gaps <= 5 s, at least 3 s
   long (cfg.event_merge_s, cfg.event_min_s: the same as ours);
2. a propeller pass is truth when it comes within 5 km at an elevation of at least 5 deg; it is
   found when an alarm of its station touches the seconds it spends there, give or take 10 s;
3. an alarm that finds no truth pass is one false alarm, however many aircraft it overlaps;
4. the score is the mean recall at 1, 2, 5, 10 and 20 false alarms per day per station.

    python -m acras_v1.research.common_rule --runs x0_hgb,x0_cnn --split val|test [--unseal]
    python -m acras_v1.research.common_rule --heldout cnn,baseline

Research runs: each fold scans its candidate thresholds (curves.candidates) and takes, per level,
the last one before its own rate exceeds it (R45's first-exceed rule, as curves.py); counts are
pooled over folds. The operating point is each fold's R45 threshold. Held-out days: the final
bundles (models/final_{kind}) score the eval and robustness days again, the curve is read off
those days and the operating point is the bundle's threshold; the per-second scores are written
too, to exchange with the other team. Out: <results>/research/common_rule/.
"""

import argparse
import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v1.aircraft_types import AircraftClass
from acras_v1.config import CFG, Config
from acras_v1.evaluate import ScoredSegment, threshold_for_far
from acras_v1.labels import HOUR_S
from acras_v1.research.attribution import events_at
from acras_v1.research.curves import _pick, candidates
from acras_v1.research.provenance import code_version
from acras_v1.research.truth import overlap_any

log = logging.getLogger(__name__)

LEVELS = (1, 2, 5, 10, 20)  # false alarms per day per station
HIT_TOL_S = 10


def common_counts(segs: list[ScoredSegment], truth: pd.DataFrame, th: float,
                  cfg: Config) -> dict[str, float]:
    """Truth passes, those found, false alarms and scored hours of `segs` at threshold th.
    `truth` needs station, pass_id, cls, c5_start, c5_end (research.truth extras); a pass whose
    window holds fewer than cfg.min_scorable_frac finite seconds is left out, as in pass_table."""
    ev = events_at(segs, th, cfg)
    prop = truth[(truth["cls"] == AircraftClass.PROP) & (truth["c5_start"] >= 0)]
    finite = {s.station: [] for s in segs}
    for s in segs:
        finite[s.station].append(s.ts[np.isfinite(s.scores)])
    n_pass = n_found = n_fa = 0
    for st in sorted({*finite, *(e.station for e in ev)}):
        p = prop[prop["station"] == st]
        lo = p["c5_start"].to_numpy(np.int64) - HIT_TOL_S
        hi = p["c5_end"].to_numpy(np.int64) + HIT_TOL_S
        es = [e for e in ev if e.station == st]
        starts = np.array([e.start_ts for e in es], dtype=np.int64)
        ends = np.array([e.end_ts for e in es], dtype=np.int64)
        t = np.sort(np.concatenate(finite.get(st) or [np.empty(0, np.int64)]))
        a, b = p["c5_start"].to_numpy(np.int64), p["c5_end"].to_numpy(np.int64)
        n_fin = np.searchsorted(t, b, "right") - np.searchsorted(t, a, "left")
        ok = n_fin >= cfg.min_scorable_frac * (b - a + 1)
        n_pass += int(ok.sum())
        n_found += int((overlap_any(starts, ends, lo, hi) & ok).sum())
        n_fa += int((~overlap_any(lo, hi, starts, ends)).sum())
    hours = sum(int(np.isfinite(s.scores).sum()) for s in segs) / HOUR_S
    return {"n_pass": n_pass, "n_found": n_found, "n_fa": n_fa, "hours": hours}


def _rows(segs: list[ScoredSegment], truth: pd.DataFrame, cfg: Config, n: int) -> list[dict]:
    """common_counts at each candidate threshold, ascending, with FA per day."""
    out = []
    for th in candidates(segs, n):
        c = common_counts(segs, truth, th, cfg)
        out.append({"threshold": th, **c, "fa_day": c["n_fa"] / c["hours"] * 24})
    return out


def _pooled(parts: list[dict]) -> dict:
    c = {k: sum(p[k] for p in parts) for k in ("n_pass", "n_found", "n_fa", "hours")}
    return {"fa_day": c["n_fa"] / c["hours"] * 24,
            "recall_pct": 100 * c["n_found"] / c["n_pass"] if c["n_pass"] else np.nan, **c}


def pick_levels(folds: list[list[dict]], levels: tuple[float, ...] = LEVELS) -> pd.DataFrame:
    """Per level, each fold's pick by the first-exceed rule (curves._pick), pooled; reached only
    if every fold stayed at or under the level."""
    out = []
    for level in levels:
        picks = [_pick(rows, level) for rows in folds]
        out.append({"target_fa_day": level, **_pooled([p for p, _ in picks]),
                    "reached": all(r for _, r in picks)})
    return pd.DataFrame(out)


def common_score(levels: pd.DataFrame) -> float:
    """The shared score: mean recall (%) over the level rows."""
    return float(levels["recall_pct"].mean())


def _table(name: str, folds: list[list[dict]], op: list[dict]) -> pd.DataFrame:
    lv = pick_levels(folds)
    return pd.concat([lv.assign(point="level"), pd.DataFrame([_pooled(op)]).assign(point="operating"),
                      pd.DataFrame([{"point": "score", "recall_pct": common_score(lv)}])],
                     ignore_index=True).assign(run=name)


def _research(runs: list[str], split: str, cfg: Config, n: int) -> pd.DataFrame:
    from acras_v1.research.stage0 import _check_data, _Truths, load_folds

    folds = load_folds(cfg.results_dir() / "research", runs, None, split, _Truths(cfg))
    _check_data(folds, cfg)
    tables = []
    for run, fs in folds.items():
        sp = [f.split() for f in fs]
        rows = [_rows(s.segs, s.truth, cfg, n) for s in sp]
        op = [common_counts(s.segs, s.truth, threshold_for_far(s.val_segs, s.val_truth,
                                                               cfg.max_fa_per_hour, cfg), cfg)
              for s in sp]
        tables.append(_table(run, rows, op))
        log.info("%s %s: common score %.1f %%", run, split, common_score(pick_levels(rows)))
    return pd.concat(tables, ignore_index=True)


def _heldout(kinds: list[str], cfg: Config, out: Path, n: int) -> pd.DataFrame:
    from acras_v1.detector import load_bundle
    from acras_v1.flights import passes_path
    from acras_v1.labels import load_delta
    from acras_v1.report import _score_held_out
    from acras_v1.research.truth import enrich_truth

    passes, delta = pd.read_parquet(passes_path(cfg)), load_delta(cfg)
    tables = []
    for kind in kinds:
        b = load_bundle(cfg.models_dir() / f"final_{kind}")
        days = _score_held_out(b, cfg)
        pd.concat([pd.DataFrame({"station": d.station, "ts": d.seg.ts, "score": d.seg.scores,
                                 "split": d.split}) for d in days]).to_parquet(
            out / f"heldout_scores_{kind}.parquet", index=False)
        for split in ("eval", "robustness"):
            ds = [d for d in days if d.split == split]
            truth = pd.concat([d.truth for d in ds], ignore_index=True).drop_duplicates(
                ["station", "pass_id"], keep="last", ignore_index=True)  # a pass over midnight
            when: dict[date, set[str]] = {}
            for d in ds:
                when.setdefault(date.fromisoformat(d.day), set()).add(d.station)
            truth = enrich_truth(truth, when, cfg, passes, delta)
            segs = [d.seg for d in ds]
            t = _table(f"final_{kind}_{split}", [_rows(segs, truth, cfg, n)],
                       [common_counts(segs, truth, b.threshold, cfg)])
            tables.append(t)
            log.info("final_%s on the %s days: common score %.1f %%", kind, split,
                     float(t.loc[t["point"] == "score", "recall_pct"].iloc[0]))
    return pd.concat(tables, ignore_index=True)


def main(argv: list[str] | None = None, cfg: Config = CFG) -> int:
    p = argparse.ArgumentParser(prog="python -m acras_v1.research.common_rule", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--runs", type=lambda s: s.split(","), help="cached research runs")
    g.add_argument("--heldout", type=lambda s: s.split(","), help="final bundle kinds")
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--unseal", action="store_true", help="allow a test-fold readout")
    p.add_argument("--candidates", type=int, default=45)
    p.add_argument("--allow-dirty-src", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.runs and a.split == "test" and not a.unseal:
        raise PermissionError(f"{a.runs}: test folds are sealed; pass --unseal")
    sha = code_version(allow_dirty=a.allow_dirty_src)
    out = cfg.results_dir() / "research" / "common_rule"
    out.mkdir(parents=True, exist_ok=True)
    if a.runs:
        table, name = _research(a.runs, a.split, cfg, a.candidates), f"common_{a.split}.csv"
    else:
        table, name = _heldout(a.heldout, cfg, out, a.candidates), "common_heldout.csv"
    table.assign(code_version=sha).to_csv(out / name, index=False)
    log.info("wrote %s", out / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
