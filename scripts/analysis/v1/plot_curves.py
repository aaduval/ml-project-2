"""Report figure: detection rate against false alarms per day, val days (left) and test folds
(right), from the det_val.csv / det_test.csv that `python -m acras_v1.research.curves` writes. Same
drawing rule as that module (a line through each run's reached levels at their measured rate, an
x at its operating point, log x axis 1 to 1000 per day), with readable model names and one colour
per model across every figure. No scoring: it only re-plots the CSVs.
Usage: python plot_curves.py CURVES_DIR OUT_PNG TITLE"""

import sys
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

NAMES = {  # run id -> (legend name, colour)
    "x0_hgb": ("HGB baseline", "#1f77b4"),
    "x0_cnn": ("CNN", "#ff7f0e"),
    "x20_crnn": ("CRNN, GRU (x20)", "#2ca02c"),
    "x20b_crnn": ("CRNN, bi-GRU (x20b)", "#d62728"),
    "x20c_crnn": ("CRNN, wide bi-GRU (x20c)", "#9467bd"),
    "x22a_cnn_mo": ("CNN + motion (x22a)", "#8c564b"),
    "x22b_cnn_hn_jet": ("CNN + jet negatives (x22b)", "#e377c2"),
    "x22c_cnn_hn_all": ("CNN + all negatives (x22c)", "#17becf"),
    "x22d_cnn_nd": ("CNN + noise map (x22d)", "#7f7f7f"),
}


def panel(ax, det: pd.DataFrame, title: str) -> None:
    for run, (name, colour) in NAMES.items():
        d = det[det["run"] == run]
        if d.empty:
            continue
        curve = d[(d["point"] == "curve") & (d["reached"] == True)]  # reached is NaN on operating rows
        ax.plot(curve["fa_day"], curve["recall_core"], marker="o", ms=4, color=colour, label=name)
        op = d[d["point"] == "operating"]
        ax.plot(op["fa_day"], op["recall_core"], "x", ms=10, mew=2, color=colour)
    n = int(det.loc[det["point"] == "operating", "n_core"].iloc[0])
    ax.set_title(f"{title} ({n:,} core passes)", fontsize=10)
    ax.set_xscale("log")
    ax.set_xlim(1, 1000)
    ax.set_ylim(0, 100)
    ax.set_xlabel("False alarms per day")
    ax.grid(True, which="both", alpha=0.3)


def main(src: Path, out: Path, title: str) -> None:
    fig = Figure(figsize=(12, 4.8))
    left, right = fig.subplots(1, 2, sharey=True)
    panel(left, pd.read_csv(src / "det_val.csv"), "Validation days")
    panel(right, pd.read_csv(src / "det_test.csv"), "Test folds")
    left.set_ylabel("Detection rate (%)")
    right.legend(loc="lower right", fontsize=8)
    fig.suptitle(f"{title}: x = operating point (at most 1 false alarm per daytime hour)", fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
