"""What are the false alarms? Profile of every false-alarm event on the continuous val days of each
fold (threshold from those days by the R45 rule, as in CV), from the cached research scores and
truth. An event counts as a false alarm when none of its matched rows is a hit. Aggregate counts
only. Usage: python fa_profile.py RUN [RUN ...]"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v1.config import CFG
from acras_v1.evaluate import (
    events_from_scores,
    is_daytime,
    match_events,
    threshold_for_far,
)
from acras_v1.labels import HOUR_S
from acras_v1.research.run import load_scores

cfg = CFG
root = cfg.results_dir() / "research"
HIT = {"hit", "hit_at_range"}


def utc_hour(ts) -> np.ndarray:
    return (np.asarray(ts, dtype=np.int64) % 86400) // 3600


def covered(segs, truth, cls_set) -> tuple[int, int]:
    """(scored seconds inside any arrival window of these classes, all scored seconds)."""
    inside = total = 0
    for s in segs:
        ok = np.isfinite(s.scores)
        t = s.ts[ok]
        tr = truth[(truth["station"] == s.station) & truth["cls"].isin(cls_set)]
        mask = np.zeros(len(t), dtype=bool)
        for a, b in zip(tr["arr_start"] - cfg.match_tol_s, tr["arr_end"] + cfg.match_tol_s, strict=True):
            mask |= (t >= a) & (t <= b)
        inside += int(mask.sum())
        total += len(t)
    return inside, total


for run in sys.argv[1:]:
    ev_rows, hours, day_hours, cover = [], 0.0, 0.0, [0, 0]
    for k in range(cfg.n_groups):
        d = root / run / f"fold{k}"
        segs = load_scores(d / "val_scores.parquet")["PROP"]
        truth = pd.read_parquet(d / "val_truth_PROP.parquet")
        th = threshold_for_far(segs, truth, cfg.max_fa_per_hour, cfg)
        events = [e for s in segs for e in events_from_scores(s, th, cfg)]
        m = match_events(events, truth, segs, cfg)
        t_by_id = truth.set_index("pass_id")
        for ev in events:
            rows = m[(m["station"] == ev.station) & (m["start_ts"] >= ev.start_ts)
                     & (m["start_ts"] <= ev.end_ts)]
            outs = set(rows["outcome"])
            if outs & HIT or not outs:
                continue
            wt = rows[rows["outcome"] == "wrong_type"]
            near = None
            if len(wt):
                cand = t_by_id.loc[[p for p in wt["pass_id"] if p in t_by_id.index]]
                if len(cand):
                    near = cand.sort_values("min_slant_km").iloc[0]
            kind = ("wrong_type" if near is not None else
                    "untracked" if "untracked" in outs else "false_alarm")
            mid = None if near is None else (near["arr_start"] + near["arr_end"]) / 2
            ev_rows.append({
                "fold": k, "station": ev.station, "kind": kind,
                "cls": None if near is None else near["cls"],
                "km": np.nan if near is None else float(near["min_slant_km"]),
                "elev": np.nan if near is None else float(near["elev_at_min_deg"]),
                "n_aircraft": len(wt), "offset_s": np.nan if mid is None else ev.start_ts - mid,
                "dur_s": ev.end_ts - ev.start_ts + 1, "peak": ev.peak,
                "hour": int(utc_hour(ev.start_ts)), "day": bool(is_daytime(ev.start_ts, cfg)),
                "month": int(pd.Timestamp(ev.start_ts, unit="s", tz="UTC").month)})
        hours += sum(int(np.isfinite(s.scores).sum()) for s in segs) / HOUR_S
        day_hours += sum(int((np.isfinite(s.scores) & is_daytime(s.ts, cfg)).sum()) for s in segs) / HOUR_S
        a, b = covered(segs, truth, {"JET", "HELI"})
        cover[0] += a
        cover[1] += b
    fa = pd.DataFrame(ev_rows)
    print(f"\n===== {run}: {len(fa)} false-alarm events on {hours:.0f} h of val days "
          f"({len(fa) / hours * 24:.1f} per 24 h; daytime {fa['day'].sum() / day_hours:.2f} per daytime h)")
    print(f"share of scored seconds inside a JET/HELI arrival window (chance level): {cover[0] / cover[1]:.3f}")
    print("kind:", fa["kind"].value_counts().to_dict())
    print("station x kind:\n", pd.crosstab(fa["station"], fa["kind"]))
    w = fa[fa["kind"] == "wrong_type"]
    print("wrong_type nearest aircraft class:", w["cls"].value_counts().to_dict())
    print("wrong_type nearest aircraft distance (km):",
          pd.cut(w["km"], [0, 3, 5, 10, 15, 100]).value_counts().sort_index().to_dict())
    print("wrong_type aircraft elevation at closest approach (deg):",
          pd.cut(w["elev"], [-90, 0, 15, 30, 60, 90]).value_counts().sort_index().to_dict())
    print("wrong_type aircraft overlapping each alarm:", w["n_aircraft"].clip(upper=4).value_counts().sort_index().to_dict())
    print("alarm start minus nearest aircraft's arrival midpoint (s):",
          pd.cut(w["offset_s"], [-1e9, -300, -60, 0, 60, 300, 1e9]).value_counts().sort_index().to_dict())
    print("duration (s) quantiles:", fa["dur_s"].quantile([0.1, 0.5, 0.9]).round(0).to_dict())
    print("peak score quantiles:", fa["peak"].quantile([0.1, 0.5, 0.9]).round(4).to_dict())
    print("UTC hour:", fa["hour"].value_counts().sort_index().to_dict())
    print("month:", fa["month"].value_counts().sort_index().to_dict())
    print("by fold:", fa["fold"].value_counts().sort_index().to_dict())
    out_dir = Path("results/fa_analysis")  # git-ignored: per-event times
    out_dir.mkdir(parents=True, exist_ok=True)
    fa.to_csv(out_dir / f"fa_events_{run}.csv", index=False)
