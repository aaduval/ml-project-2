"""From the first approach to the proposed final model, step by step, on the same days and under the common rule. No training.

    uv run python scripts/analysis/v2/steps_on_common_days.py

Days: the 26 validation days that are more than one day away from every day the first approach used (compare_approaches.py).
Every model is scored on the seconds that all of them scored, and no network is scored on a day it was trained on. Writes
artifacts/tables/v2/compare_approaches/steps.csv and report/figures/steps_common_days.png. The choices of the second
approach were made on validation days that hold these 26, so its last steps are a little optimistic.
"""

from __future__ import annotations

from datetime import date

import matplotlib
import numpy as np
import pandas as pd
from compare_approaches import load_detections
from report_tables import AXIS, BLUE, FIGURES, INK, INK_2, ORANGE, TABLES_DIR, _style, _titles

from acras_v2.evaluation import OPERATING_POINTS, day_counts, load_labels
from acras_v2.final_model import RUNS, averaged, log_odds, smoothed
from acras_v2.research.runs import RUNS_DATA, compare_seeds, recalls, score

KEYS = ["station", "t"]
FIRST, NEW = "first approach", "second approach"
FIXED = ("cnn_1hz", "cnn_1hz_seed1", "tcn_1hz", "tcn_1hz_seed1")  # the fixed reference (experiment 31)
STEPS = (  # name, data and labels, what the bar says
    ("first approach, as delivered", FIRST, "First approach: CNN as delivered"),
    ("first network, new data", NEW, "Same network, new data and training"),
    ("new CNN", NEW, "New CNN, with its own inputs"),
    ("fixed reference", NEW, "Four networks at 1 Hz, 30 s mean"),
    ("proposed final model", NEW, "New recipe, four networks, 30 s mean"),
)
SEEDS = {"first network, new data": ("first_net", "first_net_seed1"), "new CNN": ("cnn_base", "cnn_base_seed1")}


def run_detections(name: str) -> pd.DataFrame:
    """Detections of a run on all the validation days: each day by the network of its fold, which did not train on it."""
    d = pd.concat([pd.read_parquet(RUNS_DATA / name / f"fold{k}.parquet") for k in range(5)], ignore_index=True)
    if d.duplicated(KEYS).any():
        raise ValueError(f"{name}: a second is scored by two folds")
    return d[[*KEYS, "probability"]]


def main() -> None:
    dets, days = load_detections()
    models = {(step, i): run_detections(run) for step, runs in SEEDS.items() for i, run in enumerate(runs)}
    for step, runs in (("fixed reference", FIXED), ("proposed final model", RUNS)):
        models[step, 0] = smoothed(averaged([run_detections(r) for r in runs]))
    counts: dict = {}
    for k, fold_days in enumerate(days):
        first = dets["first_cnn"][k][[*KEYS, "probability"]]
        tables = {("first approach, as delivered", 0): first} | models
        # for information: the 30 s mean on the first CNN too
        tables["first approach, 30 s mean", 0] = smoothed(first[KEYS].assign(x=log_odds(first["probability"].to_numpy())))
        common = first[KEYS]
        for d in tables.values():
            common = common.merge(d[KEYS], on=KEYS)
        labels = load_labels([date.fromisoformat(d) for d in fold_days])
        for key, d in tables.items():
            counts.setdefault(key, []).append(day_counts(d.merge(common, on=KEYS), *labels))
    delivered = counts["first approach, as delivered", 0]
    rows, before = [], None
    for step, data in [(s, d) for s, d, _ in STEPS] + [("first approach, 30 s mean", FIRST)]:
        seeds = [c for (name, _), c in counts.items() if name == step]
        gain = compare_seeds(seeds, [delivered] * len(seeds))
        row = {"step": step, "data_and_labels": data, "seeds": len(seeds), "days": sum(map(len, days)),
               "passages": sum(len(c.passages) for c in delivered), "score": np.mean([score(c) for c in seeds])}  # fmt: skip
        row |= {f"recall_{r:g}fa": v for r, v in zip(OPERATING_POINTS, np.mean([recalls(c) for c in seeds], axis=0), strict=True)}
        high = [recalls(c, mask=lambda p: np.asarray(p.elev_closest_deg >= 15)).mean() for c in seeds]
        row |= {"score_15deg": np.mean(high), "vs_first": gain.difference, "vs_first_low": gain.low, "vs_first_high": gain.high,
                "folds_better": f"{gain.folds_better}/5"}  # fmt: skip
        row["vs_step_before"] = np.nan if before is None or data == FIRST else row["score"] - before
        before = row["score"]
        rows.append(row)
    table = pd.DataFrame(rows).round(4)
    table.to_csv(TABLES_DIR / "compare_approaches" / "steps.csv", index=False)
    print(table.to_string(index=False))
    figure(table.set_index("step"))


def figure(table: pd.DataFrame) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    fig.subplots_adjust(left=0.365, right=0.955, top=0.70, bottom=0.135)
    for y, (step, data, _) in enumerate(STEPS):
        v = 100 * table.loc[step, "score"]
        ax.barh(y, v, 0.58, color=ORANGE if data == FIRST else BLUE, zorder=3)
        ax.text(v + 1.2, y, f"{v:.1f}%", va="center", ha="left", color=INK, fontsize=9)
    ax.set_yticks(range(len(STEPS)), [label for _, _, label in STEPS], fontsize=9)
    ax.set_ylim(len(STEPS) - 0.5, -0.5)
    ax.set_xlim(0, 104)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Passages found (%), mean over the five false alarm rates", color=INK_2, fontsize=9)
    _style(ax, "x")
    ax.tick_params(axis="y", length=0, colors=INK)
    ax.spines["left"].set_color(AXIS)
    marks = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (ORANGE, BLUE)]
    fig.legend(marks, ["data, labels and preprocessing of the first approach", "of the second approach"], loc="upper left",
               bbox_to_anchor=(0.0, 0.81), fontsize=8.5, frameon=False, labelcolor=INK, ncols=2, handlelength=1.1)  # fmt: skip
    n = table.loc["proposed final model"]
    _titles(fig, "From the first approach to the final model, on the same days",
            f"{n['days']:.0f} common days, {n['passages']:,.0f} passages, one alarm rule, mean over 1, 2, 5, 10 and 20 false alarms per "
            "station-day.\nThe choices of the second approach were made on days that include these.", left=0.012)  # fmt: skip
    fig.savefig(FIGURES / "steps_common_days.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
