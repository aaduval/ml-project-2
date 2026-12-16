"""Runs or averages of runs against a base, as they are and after the 30 s mean of the final model (report/2_what_worked_what_failed.md, step 4b).

    uv run python scripts/analysis/v2/compare_smoothed.py --base tcn_average tcn_average_seed1 -- tcn_side tcn_side_seed1
    uv run python scripts/analysis/v2/compare_smoothed.py --base a+b+c+d -- e+f+g+h          # averages of the log-odds

x, x_seed1 and x_seed2 are one change: seed by seed against the base with the same seed, with the keep rule. Validation days
only, from the saved detections; the counts are cached in data/v2/derived/smoothed_counts (delete after a change of labels).
"""

from __future__ import annotations

import pickle
import re
import sys
from concurrent.futures import ProcessPoolExecutor

from mix_and_smooth import SPANS, mixed, smoothed

from acras_v2.config import DERIVED
from acras_v2.evaluation import day_counts, load_labels
from acras_v2.labels import LABELS_VERSION
from acras_v2.research.runs import compare_seeds, read_counts, recalls, score
from acras_v2.models.training import fold_days, load_split

CACHE = DERIVED / "smoothed_counts"


def one(args: tuple[str, int]):
    name, fold = args
    labels = load_labels(fold_days(load_split(), fold)[1])
    d = mixed(name.split("+"), fold)
    return [day_counts(smoothed(d, span), *labels) for span in SPANS]


def counts_of(names: list[str]) -> dict:
    """name -> [counts of the five folds as they are, the same after the 30 s mean]"""
    CACHE.mkdir(parents=True, exist_ok=True)
    out, todo = {}, []
    for n in dict.fromkeys(names):
        f = CACHE / f"{n}_v{LABELS_VERSION}.pkl"
        if f.exists():
            out[n] = read_counts(f.read_bytes())
        else:
            todo.append(n)
    with ProcessPoolExecutor(8) as pool:
        res = list(pool.map(one, [(n, k) for n in todo for k in range(5)]))
    for j, n in enumerate(todo):
        out[n] = [[r[i] for r in res[5 * j : 5 * j + 5]] for i in range(len(SPANS))]
        (CACHE / f"{n}_v{LABELS_VERSION}.pkl").write_bytes(pickle.dumps(out[n]))
    return out


def line(c) -> str:
    raw, smooth = c
    r = recalls(smooth)
    pistons = recalls(smooth, mask=lambda p: (p["engine"] == "piston").to_numpy()).mean()
    return f"as it is {score(raw):.4f}  30 s mean {score(smooth):.4f}  at 1 per day {r[0]:.3f}, 5 per day {r[2]:.3f}  pistons {pistons:.3f}"


def main() -> None:
    args = sys.argv[1:]
    i = args.index("--")
    base, names = args[1:i], args[i + 1 :]
    c = counts_of(base + names)
    for n in base:
        print(f"base {n}: {line(c[n])}")
    changes: dict[str, list[str]] = {}
    for n in names:
        print(f"{n}: {line(c[n])}")
        changes.setdefault(re.sub(r"_seed\d$", "", n), []).append(n)
    for change, runs in changes.items():
        seeds = [int(m[1]) if (m := re.search(r"_seed(\d)$", n)) else 0 for n in runs]
        if max(seeds) >= len(base):
            continue
        for j, span in enumerate(SPANS):
            d = compare_seeds([c[n][j] for n in runs], [c[base[k]][j] for k in seeds])
            stations = ", ".join(f"{s} {v:+.3f}" for s, v in d.stations.items())
            print(f"{change}, {span} s mean, {len(runs)} seeds: {d.difference:+.4f} ({d.low:+.4f} to {d.high:+.4f}), "
                  f"{d.folds_better}/5 folds, {stations}: {d.verdict}")  # fmt: skip


if __name__ == "__main__":
    main()
