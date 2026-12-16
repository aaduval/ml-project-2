"""Crossed test: how much of the gain over the first CNN comes from the network, how much from the rest?

    uv run python scripts/analysis/v2/crossed_test.py

On the common days that neither model was trained on (compare_approaches.py), under the common alarm rule and on the seconds
that all the models scored: the delivered CNN of the first approach, its network trained on the new data with the new procedure
(first_net, two seeds), and the new CNN (cnn_base, two seeds).
"""

from __future__ import annotations

import pandas as pd
from compare_approaches import load_detections

from acras_v2.evaluation import day_counts, load_labels
from acras_v2.research.runs import RUNS_DATA, compare_seeds, recalls, score

KEYS = ["station", "t"]
RUNS = ["first_net", "first_net_seed1", "cnn_base", "cnn_base_seed1"]


def main() -> None:
    dets, days = load_detections()
    out = {n: [] for n in ("first approach, as delivered", *RUNS)}
    for k, fold_days in enumerate(days):
        tables = {"first approach, as delivered": dets["first_cnn"][k][[*KEYS, "probability"]]}
        tables |= {n: pd.read_parquet(RUNS_DATA / n / f"fold{k}.parquet") for n in RUNS}
        common = tables["first approach, as delivered"][KEYS]
        for n in RUNS:
            common = common.merge(tables[n][KEYS], on=KEYS)
        labels = load_labels(fold_days)
        for n, d in tables.items():
            out[n].append(day_counts(d.merge(common, on=KEYS), *labels))
    n_days, n_passages = sum(map(len, days)), sum(len(c.passages) for c in out[RUNS[0]])
    print(f"{n_days} days, {n_passages} passages")
    for n, c in out.items():
        print(f"{n:26s} {score(c):.3f}", recalls(c).round(2))
    delivered, net, ours = [out["first approach, as delivered"]] * 2, [out[n] for n in RUNS[:2]], [out[n] for n in RUNS[2:]]
    for title, a, b in (
        ("same network, new data and training", net, delivered),
        ("new network, same data and training", ours, net),
        ("everything", ours, delivered),
    ):
        c = compare_seeds(a, b)
        print(f"{title}: {c.difference:+.3f} ({c.low:+.3f} to {c.high:+.3f}), {c.folds_better}/5 folds")


if __name__ == "__main__":
    main()
