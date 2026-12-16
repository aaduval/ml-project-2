"""The two models of the first approach on its 4 held-out days: do the two versions of the common rule agree? No new model here.

    uv run python scripts/analysis/v2/first_heldout.py

Reads the scores per second of these models (data/v2/first_exchange) and the new labels of these days. Two ways to count a false
alarm: that of the first code (every alarm that touches no passage, with 10 s of tolerance) and that of the second (the seconds where the
truth is unknown are left out first, with 30 s around them: a propeller between 5 and 10 km or under 5°, an unknown type...).
The numbers of the first code, on its truth of 77 passages, are printed next to them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from acras_v2.config import DATA
from acras_v2.evaluation import (
    COMMON,
    OPERATING_POINTS,
    _alarms,
    _join,
    _passage_levels,
    _thresholds,
    day_counts,
    load_labels,
)
from acras_v2.research.runs import recalls
from acras_v2.schema import DONT_CARE

DAYS = ["2025-07-02", "2025-07-19", "2025-12-16", "2026-02-21"]
OUT = DATA / "first_exchange"
REPORTED = {"cnn": [7.8, 9.1, 39.0, 71.4, 81.8], "baseline": None}
THRESHOLD = 0.964169442653656  # of the delivered CNN, on the raw score


def first_counts(det, labels, passages, thresholds):
    """(false alarms per station-day, share of passages found) at each threshold, false alarms counted as in the first code."""
    fr = _join(det, labels, 0)
    ok, level = _passage_levels(fr, passages, thresholds, COMMON)
    code = passages["station"].map({s: i for i, s in enumerate(fr.stations)}).to_numpy()
    stride = fr.key[0] - fr.t[0] if fr.code[0] else 10**10
    first = np.sort(code * stride + passages["start_t"].to_numpy() - COMMON.reach_s)
    last = np.sort(code * stride + passages["end_t"].to_numpy() + COMMON.reach_s)
    days = len(fr.t) / 86_400
    rate, found, kinds = [], [], []
    for th in thresholds:
        s, e = _alarms(fr.prob >= th, fr.key, COMMON)
        # an alarm touches a passage when more passages start before its end than end before its start
        touches = np.searchsorted(first, fr.key[e], "right") > np.searchsorted(last, fr.key[s], "left")
        unknown = np.add.reduceat(np.r_[fr.label == DONT_CARE, 0], np.c_[s, e + 1].ravel())[::2] > 0 if len(s) else s > 0
        rate.append((~touches).sum() / days)
        kinds.append((~touches & unknown).sum() / days)
        found.append((level[ok] >= th).mean())
    return np.array(rate), np.array(found), np.array(kinds)


def main() -> None:
    labels, passages = load_labels(DAYS, labels_dir=OUT / "labels")
    print(len(passages), "passages,", (passages["engine"] == "piston").sum(), "pistons")
    rows = []
    for kind in ("cnn", "baseline"):
        t = pd.read_parquet(OUT / f"heldout_scores_{kind}.parquet")
        det = t[t["split"] == "eval"].rename(columns={"ts": "t", "score": "probability"})[["station", "t", "probability"]]
        det = det.dropna()
        th = _thresholds(det["probability"].to_numpy(float), 601)
        rate, found, kinds = first_counts(det, labels, passages, th)
        pick = [np.flatnonzero(rate > r)[-1] + 1 if (rate > r).any() else 0 for r in OPERATING_POINTS]
        as_first = [100 * found[i] if i < len(th) else 0.0 for i in pick]
        share = [kinds[i] / rate[i] if i < len(th) and rate[i] else np.nan for i in pick]
        ours = 100 * recalls([day_counts(det, labels, passages, n_thresholds=601)])
        rows.append([kind, "first code", *(REPORTED[kind] or [np.nan] * 5)])
        rows.append([kind, "second code, false alarms counted as in the first", *as_first])
        rows.append([kind, "our code, our way", *ours])
        rows.append([kind, "share of false alarms with a doubtful aircraft (%)", *(100 * np.array(share))])
        if kind == "cnn":
            r, f, _ = first_counts(det, labels, passages, np.array([THRESHOLD]))
            print(f"at its own threshold: {f[0]:.1%} of the passages, {r[0]:.1f} false alarms per station-day")
    out = pd.DataFrame(rows, columns=["model", "rule", "1", "2", "5", "10", "20"])
    out["score"] = out[["1", "2", "5", "10", "20"]].mean(axis=1)
    print(out.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
