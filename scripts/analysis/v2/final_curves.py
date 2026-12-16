"""The graphs of the final scoring (artifacts/tables/v2/test_days/final_test.json), from the counts it saved. Aggregate numbers only.

    uv run python scripts/analysis/v2/final_curves.py

v2_detection_curve_test_days.png            the final model: test days against validation days, both stations together
v2_detection_curve_test_days_by_station.png   the final model and its two families on the test days, one panel per station
"""

from __future__ import annotations

import json
import pickle

import matplotlib.pyplot as plt
import numpy as np
from compare_smoothed import counts_of

from acras_v2 import final_test as ft
from acras_v2.plots import INK, SERIES_COLORS, _curve_axes, detection_curves
from acras_v2.research.runs import ROOT, _recalls, detection_curve, of_station

NAMES = {"final": "final model (4 networks)", "tcn": "sequence networks (2)", "window_cnn": "window CNNs (2)"}
TITLES = {"ACRAS1-8": "Sauverny, 12 test days", "ACRAS2-8": "Tannay, 12 test days"}
FIGURES = ROOT / "report" / "figures"


def main() -> None:
    test = pickle.loads((ft.TEST_DATA / "counts.pkl").read_bytes())
    validation = counts_of(["+".join(ft.MODELS["final"])])["+".join(ft.MODELS["final"])][1]
    curves = {"test, 12 days": detection_curve(test["final"]), "validation, 61 days": detection_curve(validation)}
    x = curves["test, 12 days"]["false_alarms_per_day"].to_numpy()
    w = ft._draws(len(test["final"][0].days), 2000)[1:]
    low, high = np.nanpercentile(_recalls(test["final"], x, [w] * ft.N_FOLDS), [2.5, 97.5], axis=0) * 100
    fixed = json.loads(ft.RESULT.read_text(encoding="utf-8"))["models"]["final"]["fixed_thresholds"]

    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    _curve_axes(ax, curves, list(curves), 30, "Final model, both stations")
    ax.fill_between(x, low, high, color=SERIES_COLORS[0], alpha=0.15, lw=0, label="95% interval over the test days")
    ax.plot([q["false_alarms"] for q in fixed], [100 * q["found"] for q in fixed], "o", ms=8, mec="white", mew=1.5,
            color=INK, zorder=4, label="test, thresholds fixed on validation")  # fmt: skip
    ax.set_ylabel("Passages detected (%)", color=INK)
    ax.legend(frameon=False, labelcolor=INK, loc="lower right", fontsize=9)
    fig.savefig(FIGURES / "v2_detection_curve_test_days.png", dpi=200)

    panels = {
        title: {NAMES[m]: detection_curve(of_station(c, st)) for m, c in test.items()} for st, title in TITLES.items()
    }
    detection_curves(panels, FIGURES / "v2_detection_curve_test_days_by_station.png")


if __name__ == "__main__":
    main()
