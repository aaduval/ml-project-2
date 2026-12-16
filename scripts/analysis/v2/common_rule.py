"""The first CNN and the new models under the old alarm rule and the common one, on the 26 common days. No training.

    python scripts/analysis/v2/common_rule.py
"""

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from compare_approaches import OUT, load_detections  # noqa: E402

from acras_v2.evaluation import COMMON, EVERY_RUN, OPERATING_POINTS, day_counts, load_labels  # noqa: E402
from acras_v2.research.runs import compare, recalls, score  # noqa: E402

dets, days = load_detections()
labels = [load_labels([date.fromisoformat(d) for d in v]) for v in days]
rows = []
for name, rule in (("our old rule", EVERY_RUN), ("proposed", COMMON)):
    counts = {n: [day_counts(d, *labels[k], rule=rule) for k, d in enumerate(dets[n])] for n in
              ("first_cnn", "cnn", "cnn_seed1", "cnn_seed2", "lightgbm_extra")}  # fmt: skip
    for n, c in counts.items():
        high = recalls(c, mask=lambda p: np.asarray(p.elev_closest_deg >= 15))
        x = compare(c, counts["first_cnn"])
        n_all = sum(len(f.passages) for f in c)
        rows.append([name, n, n_all, *recalls(c), score(c), high[2], high.mean(), x.difference, x.low, x.high, x.folds_better])
cols = ["rule", "model", "passages", *[f"at_{r:g}" for r in OPERATING_POINTS], "score", "at_5_15deg", "score_15deg",
        "lead", "low", "high", "folds"]  # fmt: skip
table = pd.DataFrame(rows, columns=cols)
table.to_csv(OUT / "common_rule.csv", index=False)
print(table.round(3).to_string(index=False))
