"""What averaging models and smoothing would bring at the end (report/2_what_worked_what_failed.md: never used to compare experiments).

    uv run python scripts/analysis/v2/mix_and_smooth.py cnn_base cnn_base+cnn_base_seed1 cnn_base+tcn

Each argument is a run or an average of runs (of their log-odds, second by second); name=run+run also saves the counts of
the smoothed average under that name, for the `curves` command. Each is scored as it is and after a
causal mean of its log-odds over the last 30 s (10 and 60 s are worse: experiment 14). Validation days only, common alarm rule.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from acras_v2.evaluation import day_counts, load_labels
from acras_v2.final_model import averaged, smoothed
from acras_v2.research.runs import RUNS_DATA, compare, recalls, save_counts, score, station_scores
from acras_v2.models.training import fold_days, load_split

SPANS = (0, 30)


def mixed(names: list[str], fold: int) -> pd.DataFrame:
    return averaged([pd.read_parquet(RUNS_DATA / n / f"fold{fold}.parquet") for n in names])


def one(args: tuple[str, int]):
    name, fold = args
    labels = load_labels(fold_days(load_split(), fold)[1])
    d = mixed(name.split("+"), fold)
    return [day_counts(smoothed(d, s), *labels) for s in SPANS]


def main() -> None:
    saved = dict(reversed(a.split("=")) for a in sys.argv[1:] if "=" in a)
    names = [a.split("=")[-1] for a in sys.argv[1:]]
    with ProcessPoolExecutor(5) as pool:
        res = list(pool.map(one, [(n, k) for n in names for k in range(5)]))
    counts = {(n, s): [res[5 * i + k][j] for k in range(5)] for i, n in enumerate(names) for j, s in enumerate(SPANS)}
    for n, name in saved.items():
        save_counts(name, counts[n, SPANS[-1]])
    base, rows = counts[names[0], 0], []
    for (n, s), c in counts.items():
        d, st = compare(c, base), station_scores(c)
        rows.append([n, s, score(c), *recalls(c), *st.values(), d.difference, d.low, d.high, d.folds_better])
    cols = ["model", "mean over s", "score", "1", "2", "5", "10", "20", "Sauverny", "Tannay", "gain", "low", "high", "folds"]
    print(pd.DataFrame(rows, columns=cols).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
