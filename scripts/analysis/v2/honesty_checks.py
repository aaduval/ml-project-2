"""Checks behind experiments 13 to 16. No training.

    python scripts/analysis/v2/honesty_checks.py . <table of the direction check>

1. Leakage: training days of each fold against its validation days and the test days (one day of gap).
2. The first CNN at its own delivered threshold, under its own rules, on the 26 common days.
3. Passages with and without a visible direction or tonal line: recall of `cnn`, and hits by chance.
4. When the alarm starts: from the start of the passage and from the closest approach.
"""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from compare_approaches import load_detections  # noqa: E402
from hit_rules import DAY, SHIFTS_S, hits  # noqa: E402

from acras_v2.config import DERIVED  # noqa: E402
from acras_v2.evaluation import MERGED_MIN_3, _alarms, day_counts, load_labels  # noqa: E402
from acras_v2.packs import PACKS  # noqa: E402
from acras_v2.research.runs import RUNS_DATA  # noqa: E402
from acras_v2.models.training import fold_days, load_split  # noqa: E402


def leakage() -> None:
    split, extra = load_split("44days"), json.loads((PACKS / "extra_days.json").read_text(encoding="utf-8"))
    near = lambda days: {str(date.fromisoformat(d) + timedelta(days=k)) for d in days for k in (-1, 0, 1)}  # noqa: E731
    for k in range(5):
        train, val = fold_days(split, k, extra)
        scored = set()
        for st, t in pd.read_parquet(RUNS_DATA / "cnn" / f"fold{k}.parquet", columns=["station", "t"]).groupby("station"):
            scored |= {str(np.datetime64(int(d), "D")) for d in np.unique(t["t"].to_numpy() // DAY)}
        print(f"fold {k}: {len(train)} training days, {len(val)} validation days; training days within a day of a "
              f"validation day: {len(set(train) & near(val))}, of a test day: {len(set(train) & near(split['test']))}; "
              f"scored days that are not validation days: {len(scored - set(val))}")  # fmt: skip


def first_cnn_at_own_threshold(repo: Path) -> None:
    sys.path.insert(0, str(repo / "src"))
    from acras_v1.config import CFG
    from acras_v1.evaluate import ScoredSegment, events_from_scores, match_events, summarize

    dets, days = load_detections()
    parts = []
    for k, table in enumerate(dets["first_cnn"]):
        truth = pd.concat([pd.read_parquet(DERIVED / "first_truth" / f"{d}.parquet") for d in days[k]])
        truth = truth.drop_duplicates(["station", "pass_id"], keep="last", ignore_index=True)
        segs = [
            ScoredSegment(st, g["t"].to_numpy(), g["probability"].to_numpy(np.float32), g["sweep"].to_numpy(bool))
            for (st, _), g in table.groupby(["station", table["t"] // DAY])
        ]
        for st in ("ACRAS1-8", "ACRAS2-8"):
            own, tr = [s for s in segs if s.station == st], truth[truth["station"] == st]
            ev = [e for s in own for e in events_from_scores(s, 0.964169442653656, CFG)]
            parts.append(summarize(match_events(ev, tr, own, CFG), tr, own, CFG) | {"station": st})
    t = pd.DataFrame(parts)
    for name, g in [("both", t), *t.groupby("station")]:
        fa = g["n_false_alarm"].sum() + g["n_wrong_type"].sum()
        print(f"{name}: recall {g['n_core_hit'].sum() / g['n_core_passes'].sum():.3f} ({g['n_core_hit'].sum():.0f} of "
              f"{g['n_core_passes'].sum():.0f}), {fa / g['scored_hours'].sum():.2f} false alarms per hour")  # fmt: skip


def faint_and_timing(heard: pd.DataFrame) -> None:
    split, rows, when = load_split("44days"), [], []
    for k in range(5):
        val = fold_days(split, k)[1]
        labels, p = load_labels([date.fromisoformat(d) for d in val])
        d = pd.read_parquet(RUNS_DATA / "cnn" / f"fold{k}.parquet")
        c = day_counts(d, labels, p, rule=MERGED_MIN_3)
        fa = c.false_alarms.sum(axis=(0, 1)) / c.station_days.sum()
        dist = labels.set_index(["station", "t"])["prop_dist_m"]
        for rate in (5, 10):
            th = c.thresholds[np.flatnonzero(fa > rate)[-1] + 1]
            start, end = {}, {}
            for key, g in d.groupby(["station", d["t"] // DAY]):
                g = g.sort_values("t")
                t = g["t"].to_numpy()
                s, e = _alarms(g["probability"].to_numpy() >= th, t, MERGED_MIN_3)
                start[key], end[key] = t[s], t[e]
            w = np.c_[p["start_t"], p["end_t"]].astype(float)
            real = hits(p, w, start, end)
            chance = np.mean([hits(p, w, start, end, x) for x in SHIFTS_S], axis=0)
            rows.append(p[["station", "start_t", "end_t", "engine"]].assign(rate=rate, real=real, chance=chance))
            if rate != 5:
                continue
            for q in p[real].itertuples():
                s, e = start[q.station, q.start_t // DAY], end[q.station, q.start_t // DAY]
                first = s[np.flatnonzero(e >= q.start_t)[0]]
                r = dist.loc[q.station].loc[q.start_t : q.end_t]
                when.append([first - q.start_t, first - int(r.idxmin()), q.end_t - q.start_t + 1])
    t = pd.concat(rows, ignore_index=True)
    doa, line = np.full(len(t), np.nan), np.full(len(t), np.nan)
    for st, g in heard.groupby("station"):
        for i in np.flatnonzero(t["station"].to_numpy() == st):
            a, b = t["start_t"].iat[i], t["end_t"].iat[i]
            o = g[(g["start_t"] <= b) & (g["end_t"] >= a)]
            if len(o):
                j = int(np.argmax((np.minimum(o["end_t"], b) - np.maximum(o["start_t"], a)).to_numpy()))
                doa[i], line[i] = o["doa_hit"].iat[j], o["line"].iat[j]
    t["direction"], t["line"] = doa, np.where(np.isnan(line), np.nan, line > 0.2)
    t = t.dropna(subset=["direction", "line"])
    print(t.groupby(["rate", "direction", "line"]).agg(n=("real", "size"), pistons=("engine", lambda x: (x == "piston").sum()),
          recall=("real", "mean"), chance=("chance", "mean")).round(3).to_string())  # fmt: skip
    x = pd.DataFrame(when, columns=["after_start_s", "after_closest_s", "length_s"])
    print(x.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(0).to_string())
    print("alarm already on when the passage starts:", round(float((x.after_start_s <= 0).mean()), 3),
          "| before the closest approach:", round(float((x.after_closest_s <= 0).mean()), 3))  # fmt: skip


if __name__ == "__main__":
    leakage()
    print()
    first_cnn_at_own_threshold(Path(sys.argv[1]))
    print()
    faint_and_timing(pd.read_parquet(sys.argv[2], columns=["station", "start_t", "end_t", "doa_hit", "line"]))
