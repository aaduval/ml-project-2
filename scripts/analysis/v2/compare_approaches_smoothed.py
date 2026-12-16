"""The first CNN and the new ones with the same smoothing (mean log-odds of the last 30 s), on the common days. No training.

    python scripts/analysis/v2/compare_approaches_smoothed.py

Same days, seconds and folds as compare_approaches.py. Writes data/v2/derived/compare_approaches/smoothed.csv.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from compare_approaches import OUT, load_detections  # noqa: E402
from scoring_rules import smooth  # noqa: E402

from acras_v2.evaluation import MERGED, MERGED_MIN_3, OPERATING_POINTS, day_counts, load_labels
from acras_v2.research.runs import compare, recalls, score

RULES = {"merged 5 s": MERGED, "merged 5 s, min 3 s": MERGED_MIN_3}
MODELS = ("first_cnn", "cnn", "cnn, 3 seeds averaged", "cnn and first_cnn averaged")


def one_fold(job: tuple[list[str], dict[str, pd.DataFrame]]) -> dict:
    days, dets = job
    labels = load_labels([date.fromisoformat(d) for d in days])
    out = {}
    for n, d in dets.items():
        d = d[["station", "t", "probability"]]
        for s in (1, 30):
            x = d if s == 1 else smooth(d, s)
            for r, rule in RULES.items():
                out[r, n, s] = day_counts(x, *labels, rule=rule)
    return out


if __name__ == "__main__":
    dets, days = load_detections()
    with ProcessPoolExecutor(3) as pool:
        folds = list(pool.map(one_fold, [(days[k], {n: dets[n][k] for n in MODELS}) for k in range(5)]))
    counts, rows = {key: [f[key] for f in folds] for key in folds[0]}, []
    for (r, n, s), c in counts.items():
        for against in (("first_cnn", 1), ("first_cnn", 30)):
            if (n, s) == against:
                continue
            x = compare(c, counts[r, *against])
            rows.append([r, n, s, *recalls(c), score(c), f"{against[0]} {against[1]} s", x.difference, x.low, x.high,
                         x.folds_better])  # fmt: skip
    names = [f"at_{v:g}" for v in OPERATING_POINTS]
    cols = ["rule", "model", "smoothing_s", *names, "score", "against", "difference", "low", "high", "folds"]
    table = pd.DataFrame(rows, columns=cols)
    table.to_csv(OUT / "smoothed.csv", index=False)
    print(table.round(3).to_string(index=False))
