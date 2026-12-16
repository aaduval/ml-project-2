"""How many CNN false alarms that overlap a jet would have overlapped one anyway? Each false-alarm
event is shifted in time by a random offset of 10-60 min (either sign, same station, kept only if it
lands on scored seconds), 200 draws, and the share of shifted events overlapping a JET/HELI arrival
window (+- match_tol_s) is the chance level. Jet-caused share f = (observed - chance) / (1 - chance).
Aggregate output only. Usage: python jet_null.py RUN"""

import sys

import numpy as np
import pandas as pd

from acras_v1.config import CFG
from acras_v1.evaluate import events_from_scores, match_events, threshold_for_far
from acras_v1.research.run import load_scores

cfg = CFG
run = sys.argv[1]
rng = np.random.default_rng(0)
HIT = {"hit", "hit_at_range"}
obs, null_draws = [], []
for k in range(cfg.n_groups):
    d = cfg.results_dir() / "research" / run / f"fold{k}"
    segs = load_scores(d / "val_scores.parquet")["PROP"]
    truth = pd.read_parquet(d / "val_truth_PROP.parquet")
    th = threshold_for_far(segs, truth, cfg.max_fa_per_hour, cfg)
    events = [e for s in segs for e in events_from_scores(s, th, cfg)]
    m = match_events(events, truth, segs, cfg)
    jets = truth[truth["cls"].isin(["JET", "HELI"])]
    win = {st: np.stack([g["arr_start"].to_numpy() - cfg.match_tol_s,
                         g["arr_end"].to_numpy() + cfg.match_tol_s], axis=1)
           for st, g in jets.groupby("station")}
    scored = {}
    for s in segs:
        scored.setdefault(s.station, []).append(s.ts[np.isfinite(s.scores)])
    scored = {st: np.sort(np.concatenate(v)) for st, v in scored.items()}

    def overlaps(st, a, b, win=win):
        w = win.get(st)
        return w is not None and bool(((w[:, 0] <= b) & (w[:, 1] >= a)).any())

    for ev in events:
        rows = m[(m["station"] == ev.station) & (m["start_ts"] >= ev.start_ts) & (m["start_ts"] <= ev.end_ts)]
        if set(rows["outcome"]) & HIT or rows.empty:
            continue
        obs.append(overlaps(ev.station, ev.start_ts, ev.end_ts))
        sc, dur, hits = scored[ev.station], ev.end_ts - ev.start_ts, []
        for _ in range(200):
            off = int(rng.integers(600, 3601)) * (1 if rng.random() < 0.5 else -1)
            a = ev.start_ts + off
            i = np.searchsorted(sc, a)
            if i >= len(sc) or sc[i] != a:
                continue
            hits.append(overlaps(ev.station, a, a + dur))
        if hits:
            null_draws.append(np.mean(hits))
p_obs, p_null = float(np.mean(obs)), float(np.mean(null_draws))
f = (p_obs - p_null) / (1 - p_null)
print(f"{run}: {len(obs)} false-alarm events; overlap a jet window: observed {p_obs:.3f}, "
      f"chance {p_null:.3f}; jet-caused share of all false alarms f = {f:.3f} "
      f"(about {f * len(obs):.0f} events); jet-overlapping alarms that are coincidence: "
      f"{(1 - f / p_obs):.3f}")
