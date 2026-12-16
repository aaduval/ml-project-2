"""Does the CNN miss mostly the passages that the station cannot hear? No training.

    python scripts/analysis/v2/heard_passages.py <table of the direction check, one row per passage>

The table (git-ignored) says for each passage whether the sound direction points at the aircraft
around its closest approach (within 6 degrees, first of 26 sectors: 4% by chance). Recall of `cnn` per group, with the
merged-alarm rule left out: one second above the threshold detects the passage, as in the results table.
"""

import sys

import numpy as np
import pandas as pd

from acras_v2.research.runs import load_counts, recalls

heard = pd.read_parquet(sys.argv[1], columns=["station", "start_t", "end_t", "doa_hit", "rank"])
counts = load_counts("cnn")
rows, n_lost = [], 0
for c in counts:
    p = c.passages
    best = np.full(len(p), np.nan)
    for st, g in heard.groupby("station"):
        g = g.sort_values("start_t")
        for i in np.flatnonzero(p["station"].to_numpy() == st):
            a, b = p["start_t"].iloc[i], p["start_t"].iloc[i] + p["duration_s"].iloc[i]
            over = g[(g["start_t"] <= b) & (g["end_t"] >= a)]
            if len(over):
                share = np.minimum(over["end_t"], b) - np.maximum(over["start_t"], a)
                best[i] = float(over["doa_hit"].to_numpy()[int(np.argmax(share.to_numpy()))])
    p["heard"] = best
    n_lost += int(np.isnan(best).sum())
print("passages without an answer:", n_lost, "of", sum(len(c.passages) for c in counts))
groups = {
    "all": lambda p: p.heard.notna(),
    "direction points at the aircraft": lambda p: p.heard == 1,
    "direction does not": lambda p: p.heard == 0,
    "15 or more, points": lambda p: (p.heard == 1) & (p.elev_closest_deg >= 15),
    "15 or more, does not": lambda p: (p.heard == 0) & (p.elev_closest_deg >= 15),
    "5 to 15, points": lambda p: (p.heard == 1) & (p.elev_closest_deg < 15),
    "5 to 15, does not": lambda p: (p.heard == 0) & (p.elev_closest_deg < 15),
    "piston, points": lambda p: (p.heard == 1) & (p.engine == "piston"),
    "piston, does not": lambda p: (p.heard == 0) & (p.engine == "piston"),
}
for g, f in groups.items():
    n = sum(int(np.asarray(f(c.passages)).sum()) for c in counts)
    r = recalls(counts, mask=lambda p, f=f: np.asarray(f(p)))
    rows.append([g, n, *(100 * r).round(0), round(float(r.mean()), 3)])
print(pd.DataFrame(rows, columns=["group", "n", "1", "2", "5", "10", "20", "score"]).to_string(index=False))
