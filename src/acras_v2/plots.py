"""Labels over the SONIC data, to check by eye that passages are heard. Figures show ACRAS data: they go to the
git-ignored data/ folder and are never committed."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullLocator  # noqa: E402

from acras_v2.config import BLOCK_SLICES, SECONDS_PER_DAY  # noqa: E402
from acras_v2.dataset import FrameStore  # noqa: E402
from acras_v2.schema import DONT_CARE, POSITIVE  # noqa: E402


def plot_window(
    store: FrameStore,
    labels: pd.DataFrame,
    passages: pd.DataFrame,
    station: str,
    t_start: int,
    t_end: int,
    out_path: Path,
    title: str = "",
) -> None:
    """Spectrograms, LF azimuth correlogram and ADS-B truth over [t_start, t_end] of one station-day."""
    day = datetime.fromtimestamp(t_start, tz=UTC).date()
    t0 = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp())
    r0, r1 = max(0, t_start - t0), min(SECONDS_PER_DAY, t_end - t0 + 1)
    frames, valid = store.frames(station, day), store.valid(station, day)
    if frames is None:
        raise FileNotFoundError(f"no frames for {station} {day}")
    x = np.asarray(frames[r0:r1], dtype=np.float32)
    v = valid[r0:r1]
    x[~v] = np.nan
    lab = labels.set_index("t").loc[t0 + r0 : t0 + r1 - 1]
    secs = np.arange(r1 - r0)

    fig, ax = plt.subplots(4, 1, figsize=(12, 10), sharex=True, gridspec_kw={"height_ratios": [3, 2, 2, 1.5]})
    for a, (name, hi, unit) in zip(ax[:3], (("lf_spectrogram", 800, "Hz"), ("vlf_spectrogram", 40, "Hz"),
                                            ("lf_azimuth", 360, "°")), strict=True):  # fmt: skip
        img = x[:, BLOCK_SLICES[name]].T
        finite = img[np.isfinite(img)]
        vmin, vmax = np.percentile(finite, [5, 99.5]) if finite.size else (0, 1)
        a.imshow(img, aspect="auto", origin="lower", extent=(0, len(secs), 0, hi), vmin=vmin, vmax=vmax,
                 cmap="magma", interpolation="nearest")  # fmt: skip
        a.set_ylabel(f"{name}\n({unit})")
    a = ax[3]
    a.plot(secs, lab["prop_dist_m"].to_numpy() / 1e3, color="tab:green", label="nearest propeller aircraft")
    a.plot(secs, lab["jet_dist_m"].to_numpy() / 1e3, color="tab:red", alpha=0.7, label="nearest jet")
    a.plot(secs, lab["heli_dist_m"].to_numpy() / 1e3, color="tab:purple", alpha=0.7, label="nearest helicopter")
    a.axhline(5, color="k", lw=0.8, ls="--")
    a.axhline(8, color="gray", lw=0.8, ls=":")
    lv = lab["label"].to_numpy()
    for value, color in ((POSITIVE, "tab:green"), (DONT_CARE, "lightgray")):
        a.fill_between(secs, 0, 0.6, where=lv == value, color=color, step="mid", alpha=0.8)
    a.fill_between(secs, 0, 0.3, where=~v, color="black", step="mid")
    a.set_ylim(0, 10)
    a.set_ylabel("slant range\nat emission (km)")
    a.set_xlabel(f"seconds after {datetime.fromtimestamp(t0 + r0, tz=UTC):%Y-%m-%d %H:%M:%S} UTC")
    a.legend(loc="upper right", fontsize=8)
    in_win = passages[(passages["end_t"] >= t_start) & (passages["start_t"] <= t_end)]
    types = ", ".join(f"{r.type_designator} ({r.engine}, {r.min_dist_m / 1e3:.1f} km)" for r in in_win.itertuples())
    fig.suptitle(f"{station}  {title}\npassages: {types or 'none'}", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=90)
    plt.close(fig)


# Colour-blind safe order, checked with a palette validator; a colour belongs to a model, not to its rank.
SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def _curve_axes(ax, curves: dict[str, pd.DataFrame], highlight: list[str], hi: float, title: str) -> None:
    """One panel of detection curves. hi: right end of the x axis, shared by the panels."""
    ax.set_axisbelow(True)
    ax.grid(color=GRID, lw=1)
    x, y = "false_alarms_per_day", "pct_passages_detected"
    others = [n for n in curves if n not in highlight]
    for i, n in enumerate(others):
        ax.plot(curves[n][x], curves[n][y], color="#c9c9c9", lw=1.2, label="other runs" if i == 0 else None)
    for n, color in zip(highlight, SERIES_COLORS, strict=False):
        c = curves[n]
        ax.plot(c[x], c[y], color=color, lw=2, solid_capstyle="round", solid_joinstyle="round", label=n, zorder=3)
    ax.set_xscale("log")
    ticks = [t for t in (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if t <= hi * 1.05]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(0.5, hi * 1.05)
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", pad=7)  # keeps the first label clear of the 0 of the other axis
    ax.set_xlabel("False alarms per station-day (log scale)", color=INK)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    if title:
        ax.set_title(title, loc="left", color=INK, fontsize=11)


def detection_curves(
    panels: dict[str, dict[str, pd.DataFrame]], out_path: Path, highlight: list[str] | None = None
) -> None:
    """Detection curves (runs.detection_curve) of several runs: passages detected (%) against false alarms per
    station-day, log scale. panels: title of the panel (one per station) -> run -> curve. The runs of `highlight` get a
    colour and a name in the legend; the others are drawn in grey. Aggregate numbers only: the figure may go in the
    report."""
    names = list(next(iter(panels.values())))
    highlight = names if highlight is None else highlight
    if len(highlight) > len(SERIES_COLORS):
        raise ValueError(f"at most {len(SERIES_COLORS)} highlighted runs, got {len(highlight)}")
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(7.2 if n == 1 else 4.8 * n, 4.4), layout="constrained", sharey=True,
                             squeeze=False)  # fmt: skip
    hi = max(float(c["false_alarms_per_day"].max()) for curves in panels.values() for c in curves.values())
    for ax, (title, curves) in zip(axes[0], panels.items(), strict=True):
        _curve_axes(ax, curves, highlight, hi, title)
    axes[0, 0].set_ylabel("Passages detected (%)", color=INK)
    if len(names) > 1:
        axes[0, -1].legend(frameon=False, labelcolor=INK, loc="lower right", fontsize=9)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
