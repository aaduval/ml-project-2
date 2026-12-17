"""The two figures of report/report.tex, steps.pdf and curves.pdf, made from the tables of results only (no ACRAS data).

uv run python scripts/analysis/report_figures.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator, PercentFormatter

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "artifacts" / "tables" / "v2"
RATES = [1, 2, 5, 10, 20]  # false alarms per station-day of the score
INK, SOFT, GRID = "#1D1128", "#5E5768", "#E4E0E8"
PLUM, CORAL, GREY = "#8C2981", "#E8543F", "#8A8494"
STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8,
    "axes.edgecolor": SOFT,
    "axes.linewidth": 0.6,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
}


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout(pad=0.3)
    fig.savefig(ROOT / "report" / "figures" / f"{name}.pdf")
    plt.close(fig)


def plot_steps() -> None:
    """Score of each step of the project on the same 26 days."""
    scores = 100 * pd.read_csv(TABLES / "compare_approaches" / "steps.csv")["score"].iloc[:5]
    names = [
        "First approach, as delivered",
        "Same network, new data\nand training",
        "New CNN",
        "Four networks at 1 Hz,\n30 s mean",
        "Final detector",
    ]
    rows = list(range(len(scores)))[::-1]
    fig, ax = plt.subplots(figsize=(3.45, 1.95))
    ax.barh(rows, scores, height=0.62, color=[GREY] + [PLUM] * 4)
    for row, score in zip(rows, scores, strict=True):
        ax.text(score + 1.2, row, f"{score:.1f}", va="center", color=INK)
    ax.set_yticks(rows, names)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Score (%)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True, color=GRID, lw=0.5)
    save(fig, "steps")


def validation_curves() -> dict[str, pd.Series]:
    """Share of passages found at each rate, 61 validation days."""
    runs = pd.read_csv(TABLES / "runs.csv").set_index("name")
    averages = pd.read_csv(TABLES / "averages.csv").set_index("average")
    columns = [f"recall_{r}fa" for r in RATES]
    seeds = ["cnn_61days", "cnn_61days_seed1", "cnn_61days_seed2"]
    final = "proposed model: two sequence networks and two window CNN"
    return {
        "LightGBM, 37 features": runs.loc["lightgbm_61days", columns].astype(float),
        "First new CNN (3 seeds)": runs.loc[seeds, columns].astype(float).mean(),
        "Final detector": averages.loc[final, [f"{c}_30s_mean" for c in columns]].astype(float),
    }


def plot_curves() -> None:
    """Passages found against false alarms: three models on validation, the final one on the test days."""
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    looks = [(GREY, "s", "--"), (INK, "^", "-."), (PLUM, "o", "-")]
    for (label, found), (color, marker, line) in zip(validation_curves().items(), looks, strict=True):
        ax.plot(RATES, 100 * found.to_numpy(), color=color, marker=marker, ls=line, ms=4, lw=1.4, label=label)

    final = json.loads((TABLES / "test_days" / "final_test.json").read_text(encoding="utf-8"))["models"]["final"]
    points = final["fixed_thresholds"]
    found = [100 * p["found"] for p in points]
    below = [100 * (p["found"] - p["found_interval"][0]) for p in points]
    above = [100 * (p["found_interval"][1] - p["found"]) for p in points]
    ax.errorbar(
        [p["false_alarms"] for p in points],
        found,
        yerr=[below, above],
        color=CORAL,
        marker="D",
        ms=4,
        lw=1.4,
        elinewidth=0.8,
        capsize=2,
        label="Final detector, 12 test days",
    )
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(RATES))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(RATES)
    ax.set_xlim(0.9, 34)
    ax.set_ylim(50, 100)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlabel("False alarms per station-day (log scale)")
    ax.set_ylabel("Passages found")
    ax.grid(True, color=GRID, lw=0.5)
    ax.legend(loc="lower right", fontsize=7, framealpha=1, edgecolor="none", borderpad=0.2)
    save(fig, "curves")


if __name__ == "__main__":
    plt.rcParams.update(STYLE)
    plot_steps()
    plot_curves()
