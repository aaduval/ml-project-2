"""Option 3 readout (descriptive, val days, pre-R54 caches): one pooled threshold (R45) vs one
threshold per station (the R45 rule applied to each station's own val-day scores), pooled over the
5 folds. Usage: python per_station_th.py RUN [RUN ...]"""

import sys

import numpy as np
import pandas as pd

from acras_v1.config import CFG
from acras_v1.evaluate import (
    events_from_scores,
    is_daytime,
    match_events,
    pass_outcomes,
    threshold_for_far,
)
from acras_v1.labels import HOUR_S
from acras_v1.research.run import load_scores

cfg = CFG
FA = ("false_alarm", "wrong_type")


def counts(segs, truth, th_of) -> pd.DataFrame:
    """Per station: core passes, hits, FA (all hours, daytime), hours (all, daytime)."""
    events = [e for s in segs for e in events_from_scores(s, th_of[s.station], cfg)]
    m = match_events(events, truth, segs, cfg)
    po = pass_outcomes(m, truth, segs, cfg)
    out = []
    for st in sorted({s.station for s in segs}):
        core = po[(po["station"] == st) & po["core"] & po["scorable"]]
        fa = m[(m["station"] == st) & m["outcome"].isin(FA)]
        ss = [s for s in segs if s.station == st]
        out.append({"station": st, "n_core": len(core), "n_hit": int(core["detected"].sum()),
                    "fa": len(fa), "fa_day": int(is_daytime(fa["start_ts"].to_numpy(), cfg).sum()),
                    "h": sum(int(np.isfinite(s.scores).sum()) for s in ss) / HOUR_S,
                    "h_day": sum(int((np.isfinite(s.scores) & is_daytime(s.ts, cfg)).sum()) for s in ss) / HOUR_S})
    return pd.DataFrame(out)


for run in sys.argv[1:]:
    parts = []
    for k in range(cfg.n_groups):
        d = cfg.results_dir() / "research" / run / f"fold{k}"
        segs = load_scores(d / "val_scores.parquet")["PROP"]
        truth = pd.read_parquet(d / "val_truth_PROP.parquet")
        stations = sorted({s.station for s in segs})
        th = threshold_for_far(segs, truth, cfg.max_fa_per_hour, cfg)
        per = {st: threshold_for_far([s for s in segs if s.station == st],
                                     truth[truth["station"] == st], cfg.max_fa_per_hour, cfg)
               for st in stations}
        parts.append(counts(segs, truth, {st: th for st in stations}).assign(rule="pooled", fold=k))
        parts.append(counts(segs, truth, per).assign(rule="per_station", fold=k))
        print(run, f"fold{k} pooled th {th:.4f} | per station",
              {st: round(v, 4) for st, v in per.items()})
    df = pd.concat(parts)
    tot = df.groupby(["rule", "station"])[["n_core", "n_hit", "fa", "fa_day", "h", "h_day"]].sum()
    allst = df.groupby("rule")[["n_core", "n_hit", "fa", "fa_day", "h", "h_day"]].sum()
    allst["station"] = "both"
    tot = pd.concat([tot.reset_index(), allst.reset_index()])
    tot["recall_core"] = tot["n_hit"] / tot["n_core"]
    tot["fa_per_24h"] = tot["fa"] / tot["h"] * 24
    tot["fa_per_day_h"] = tot["fa_day"] / tot["h_day"]
    print(f"\n== {run}\n", tot[["rule", "station", "n_core", "n_hit", "recall_core", "fa",
                               "fa_per_24h", "fa_per_day_h"]].round(3).to_string(index=False), "\n")
