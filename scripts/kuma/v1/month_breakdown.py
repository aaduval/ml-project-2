"""Per-month recall and false alarms on the CV test slots (R54 check of the April, May and
September weeks). For each X0 run and fold: threshold from that fold's val days (as stage0's
readout), events on its test slots, passes and false alarms grouped by the UTC month of the
pass's core start or the alarm's start. Aggregate counts only. Writes
results/research/month_breakdown_test.csv."""

import numpy as np
import pandas as pd

from acras_v1.config import CFG
from acras_v1.evaluate import match_events, wilson_interval
from acras_v1.labels import HOUR_S
from acras_v1.research import stage0 as s0
from acras_v1.research.attribution import FA_OUTCOMES

cfg = CFG
runs = ["x0_hgb", "x0_cnn"]
folds = s0.load_folds(cfg.results_dir() / "research", runs, None, "test", s0._Truths(cfg))
inaud = pd.read_parquet(s0.inaudible_path(cfg)) if s0.inaudible_path(cfg).exists() else None


def month(ts) -> np.ndarray:
    return pd.to_datetime(np.asarray(ts, dtype=np.int64), unit="s", utc=True).month.to_numpy()


rows = []
for run in runs:
    for f in folds[run]:
        th = s0.threshold_for_far(f.val_segs, f.val_truth, cfg.max_fa_per_hour, cfg)
        ev = s0.events_at(f.segs, th, cfg)
        pt = s0.pass_table(ev, f.truth, f.segs, cfg, s0.is_audible(f.truth, inaud))
        base = pt[pt["core"].astype(bool) & pt["scorable"].astype(bool)]
        m = match_events(ev, f.truth, f.segs, cfg)
        fa = m[m["outcome"].isin(FA_OUTCOMES)]
        secs = np.concatenate([s.ts[np.isfinite(s.scores)] for s in f.segs])
        for mo in range(1, 13):
            b = base[month(base["core_start"]) == mo]
            rows.append({"run": run, "fold": f.k, "month": mo, "n_core": len(b),
                         "n_hit": int(b["detected"].sum()), "n_causal": int(b["causal"].sum()),
                         "n_fa": int((month(fa["start_ts"]) == mo).sum()),
                         "hours": float((month(secs) == mo).sum()) / HOUR_S})
df = pd.DataFrame(rows).groupby(["run", "month"], as_index=False)[
    ["n_core", "n_hit", "n_causal", "n_fa", "hours"]].sum()
df = df[df["hours"] > 0]
df["recall_core"] = df["n_hit"] / df["n_core"]
df["recall_causal"] = df["n_causal"] / df["n_core"]
ci = [wilson_interval(int(h), int(n)) if n else (np.nan, np.nan)
      for h, n in zip(df["n_hit"], df["n_core"], strict=True)]
df["recall_lo"], df["recall_hi"] = [c[0] for c in ci], [c[1] for c in ci]
df["fa_per_day"] = df["n_fa"] / df["hours"] * 24
df["new_month"] = df["month"].isin([4, 5, 9])
out = cfg.results_dir() / "research" / "month_breakdown_test.csv"
df.to_csv(out, index=False)
pd.set_option("display.width", 200)
print(df.round(3).to_string(index=False))
print("wrote", out)
