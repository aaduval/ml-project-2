"""Audibility vs distance: how far above the station's background narrow spectral lines rise while a propeller
aircraft is at a given slant range. An analysis for the label design (far radius), not a detector: the score is
deliberately simple and non-causal. Training days only.

Score of one second ("line excess", dB): LF spectrogram averaged over 5 s centred on the second, minus a per-bin
background, minus the median of that difference over the neighbouring bins, maximum over 40 to 500 Hz.
- The 5 s average lowers the noise of single 1 s spectra (about ±5.6 dB per bin); on a training day (2025-08-11)
  it separated passages from the background better than 1 s or 9 s.
- Background: median of the 60 s block medians over 11 blocks centred on the second (about ±5 min).
- The neighbour median (±8 bins) removes broadband rises (wind, rain, a jet), so only narrow lines score: the
  harmonics of a propeller. Steady lines of the station (machinery) are already in the background.
LF bin k is taken as k Hz (inferred in the API first look, not confirmed by IAV).

Seconds kept, per station-day:
- passage: within 300 s of a propeller passage, not within 300 s of another one, no jet, helicopter or aircraft of
  unknown type within 3 km; distance = airborne propeller slant range (prop_dist_m), engine of the passage.
- background: no airborne propeller within 12 km and nothing else within 6 km, 06:00 to 19:59 UTC, 1 in 10.
- jet: a jet within 3 km, no airborne propeller within 10 km, nothing else within 6 km, 1 in 2.
"""

from __future__ import annotations

import json
import logging
import warnings
from datetime import date

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from acras_v2.build import label_paths
from acras_v2.config import BLOCK_SLICES, CONFIGS, DERIVED, SECONDS_PER_DAY
from acras_v2.dataset import FrameStore

log = logging.getLogger(__name__)

BAND_HZ = (40, 500)
BLOCK_S = 60
BG_BLOCKS = 11
HALF_WIDTH_BINS = 8
PASSAGE_MARGIN_S = 300
SMOOTH_S = 5
DIST_BINS_KM = np.arange(0, 13, 1.0)


def block_background(
    lf: np.ndarray, valid: np.ndarray, block_s: int = BLOCK_S, n_blocks: int = BG_BLOCKS
) -> np.ndarray:
    """Per-bin background of a day: (n_seconds // block_s, n_bins), the median over n_blocks centred blocks of the
    per-block medians of the valid seconds. Blocks without any valid second are NaN and ignored."""
    x = lf.astype(np.float32)
    x[~valid] = np.nan
    n = len(x) // block_s
    with warnings.catch_warnings():  # blocks without any valid second give 'All-NaN slice' warnings
        warnings.simplefilter("ignore", category=RuntimeWarning)
        med = np.nanmedian(x[: n * block_s].reshape(n, block_s, -1), axis=1)
        half = n_blocks // 2
        padded = np.pad(med, ((half, half), (0, 0)), constant_values=np.nan)
        return np.nanmedian(sliding_window_view(padded, n_blocks, axis=0), axis=-1)


def line_excess(x: np.ndarray, bg: np.ndarray, half_width: int = HALF_WIDTH_BINS, chunk: int = 2000) -> np.ndarray:
    """Line-excess score (dB) of each row of x given its background rows bg (same shape): max over bins of
    (x - bg) minus the median of (x - bg) over ±half_width neighbouring bins."""
    out = np.empty(len(x), dtype=np.float32)
    for a in range(0, len(x), chunk):
        z = x[a : a + chunk].astype(np.float32) - bg[a : a + chunk]
        zp = np.pad(z, ((0, 0), (half_width, half_width)), mode="edge")
        local = np.median(sliding_window_view(zp, 2 * half_width + 1, axis=1), axis=-1)
        out[a : a + chunk] = np.max(z - local, axis=1)
    return out


def smoothed_rows(lf: np.ndarray, valid: np.ndarray, rows: np.ndarray, width: int = SMOOTH_S) -> np.ndarray:
    """Mean of the valid frames among the `width` seconds centred on each row (invalid frames are zero-filled and
    must not count). Rows whose window has no valid frame are NaN."""
    half = width // 2
    acc = np.zeros((len(rows), lf.shape[1]), dtype=np.float32)
    cnt = np.zeros(len(rows), dtype=np.float32)
    for k in range(-half, half + 1):
        rk = np.clip(rows + k, 0, len(lf) - 1)
        v = valid[rk].astype(np.float32)
        acc += lf[rk].astype(np.float32) * v[:, None]
        cnt += v
    with np.errstate(invalid="ignore", divide="ignore"):
        return acc / cnt[:, None]


def _far(col: pd.Series, m: float) -> np.ndarray:
    v = col.to_numpy(dtype=float)
    return ~(v < m)  # NaN (nothing seen) counts as far


def select_seconds(labels: pd.DataFrame, passages: pd.DataFrame, valid: np.ndarray, t0: int) -> pd.DataFrame:
    """Seconds of one station-day to score (see the module docstring): columns row, kind, dist_m, engine."""
    others_far = {m: _far(labels["heli_dist_m"], m) & _far(labels["unknown_dist_m"], m) for m in (3000.0, 6000.0)}
    jet_far = {m: _far(labels["jet_dist_m"], m) for m in (3000.0, 6000.0)}
    prop_air = labels["prop_dist_m"].to_numpy(dtype=float)
    rows = np.arange(SECONDS_PER_DAY)
    parts = []

    cover = np.zeros(SECONDS_PER_DAY, dtype=np.int16)
    engine = np.full(SECONDS_PER_DAY, None, dtype=object)
    for p in passages.itertuples():
        a = max(int(p.start_t) - t0 - PASSAGE_MARGIN_S, 0)
        b = min(int(p.end_t) - t0 + PASSAGE_MARGIN_S + 1, SECONDS_PER_DAY)
        cover[a:b] += 1
        engine[a:b] = p.engine
    keep = (cover == 1) & valid & np.isfinite(prop_air) & jet_far[3000.0] & others_far[3000.0]
    parts.append(pd.DataFrame({"row": rows[keep], "kind": "passage", "dist_m": prop_air[keep], "engine": engine[keep]}))

    hour = rows // 3600
    no_prop = ~(prop_air < 12_000)
    bg = valid & no_prop & jet_far[6000.0] & others_far[6000.0] & (hour >= 6) & (hour < 20) & (rows % 10 == 0)
    parts.append(pd.DataFrame({"row": rows[bg], "kind": "background", "dist_m": np.nan, "engine": None}))

    jet_dist = labels["jet_dist_m"].to_numpy(dtype=float)
    jet = valid & (jet_dist < 3000) & ~(prop_air < 10_000) & others_far[6000.0] & (rows % 2 == 0)
    parts.append(pd.DataFrame({"row": rows[jet], "kind": "jet", "dist_m": jet_dist[jet], "engine": None}))
    return pd.concat(parts, ignore_index=True)


def score_station_day(station: str, day: date, store: FrameStore) -> pd.DataFrame | None:
    frames = store.frames(station, day)
    lp, pp = label_paths(station, day)
    if frames is None or not lp.exists():
        return None
    labels, passages = pd.read_parquet(lp), pd.read_parquet(pp)
    valid = store.valid(station, day)
    t0 = int(labels["t"].iloc[0])
    sel = select_seconds(labels, passages, valid, t0)
    lf0 = BLOCK_SLICES["lf_spectrogram"].start
    lf = np.asarray(frames[:, lf0 + BAND_HZ[0] : lf0 + BAND_HZ[1] + 1])
    bg = block_background(lf, valid)
    r = sel["row"].to_numpy()
    blk = np.minimum(r // BLOCK_S, len(bg) - 1)
    sel["score"] = line_excess(smoothed_rows(lf, valid, r), bg[blk])
    sel = sel[np.isfinite(sel["score"])]
    return sel.assign(station=station, day=day.isoformat(), t=t0 + sel["row"]).drop(columns="row")


def run_audibility(store: FrameStore | None = None) -> pd.DataFrame:
    """Scores of the selected seconds of every training station-day -> data/v2/derived/audibility.parquet."""
    store = store or FrameStore()
    split = json.loads((CONFIGS / "splits.json").read_text(encoding="utf-8"))
    days = sorted(date.fromisoformat(d) for d in split["train"])
    assert not {d.isoformat() for d in days} & set(split["test"]), "test days must stay unseen"
    parts = []
    for i, d in enumerate(days):
        for st in ("ACRAS1-8", "ACRAS2-8"):
            res = score_station_day(st, d, store)
            if res is not None:
                parts.append(res)
        log.info("audibility: %s done (%d/%d)", d, i + 1, len(days))
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(DERIVED / "audibility.parquet", index=False)
    return df


def summary_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(reference: background and jet score percentiles per station; curve: passage seconds per station, engine
    and 1 km distance bin, with the median score and the share of seconds above the station's background p95)."""
    ref_rows, p95 = [], {}
    for (st, kind), g in df[df["kind"] != "passage"].groupby(["station", "kind"]):
        q = np.percentile(g["score"], [50, 90, 95, 99])
        ref_rows.append({"station": st, "seconds": kind, "n": len(g), "p50": q[0], "p90": q[1], "p95": q[2],
                         "p99": q[3]})  # fmt: skip
        if kind == "background":
            p95[st] = q[2]
    ref = pd.DataFrame(ref_rows)
    pas = df[(df["kind"] == "passage") & df["engine"].isin(["turboprop", "piston"])].copy()
    pas["dist_bin"] = pd.cut(pas["dist_m"] / 1000, DIST_BINS_KM, right=False)
    pas["above"] = pas["score"] > pas["station"].map(p95)
    curve = (
        pas.groupby(["station", "engine", "dist_bin"], observed=True)
        .agg(
            n=("score", "size"),
            median=("score", "median"),
            p75=("score", lambda s: s.quantile(0.75)),
            above_bg_p95=("above", "mean"),
        )  # fmt: skip
        .reset_index()
    )
    curve["above_bg_p95"] *= 100
    curve["km"] = [f"{iv.left:.0f}-{iv.right:.0f}" for iv in curve["dist_bin"]]
    return ref, curve.drop(columns="dist_bin")


# Chart tokens (dataviz reference palette, light mode): categorical slots 1-2, inks, chrome.
ENGINE_COLORS = {"turboprop": "#257de0", "piston": "#f47230"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def plot_curves(df: pd.DataFrame, out_path) -> None:
    """Median line excess vs distance (IQR band) per station and engine, with the background p50 and p95."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pas = df[(df["kind"] == "passage") & df["engine"].isin(list(ENGINE_COLORS)) & (df["dist_m"] < 12_000)].copy()
    pas["bin"] = np.floor(pas["dist_m"] / 1000).astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, st in zip(axes, ("ACRAS1-8", "ACRAS2-8"), strict=True):
        bg = df[(df["station"] == st) & (df["kind"] == "background")]["score"]
        for q, name in ((50, "background median"), (95, "background p95")):
            v = float(np.percentile(bg, q))
            ax.axhline(v, color=INK_2, lw=1, ls=(0, (4, 3)), zorder=1)
            ax.text(12.2, v, name, color=INK_2, fontsize=8, va="center", ha="left")
        for eng, color in ENGINE_COLORS.items():
            g = pas[(pas["station"] == st) & (pas["engine"] == eng)].groupby("bin")["score"]
            stats = g.quantile([0.25, 0.5, 0.75]).unstack()
            stats = stats[g.size() >= 30]  # bins with too few seconds are left out
            if stats.empty:
                continue
            x = stats.index.to_numpy() + 0.5
            ax.fill_between(x, stats[0.25], stats[0.75], color=color, alpha=0.15, lw=0, zorder=2)
            ax.plot(x, stats[0.5], color=color, lw=2, marker="o", ms=5, zorder=3, label=eng)
            k = int(np.argmin(np.abs(x - 2.5)))  # direct label next to the 2-3 km point: piston above, turboprop below
            dy, va = (1.0, "bottom") if eng == "piston" else (-1.0, "top")
            ax.text(x[k] + 0.2, stats[0.5].iloc[k] + dy, eng, color=INK, fontsize=8, va=va)
        ax.axvline(5, color=AXIS, lw=1, zorder=0)
        ax.axvline(10, color=AXIS, lw=1, zorder=0)
        ax.set_title(st, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("slant range at emission time (km)", color=INK_2, fontsize=9)
        ax.set_xlim(0, 12)
        ax.set_xticks(range(0, 13, 1))
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.tick_params(colors=INK_2, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
    axes[0].set_ylabel("line excess above background (dB)", color=INK_2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper right")
    fig.suptitle(
        "Propeller harmonics above the station background vs distance (training days; median, band = IQR; "
        "vertical lines: 5 km detection sphere, 10 km far radius)",
        color=INK,
        fontsize=9,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, facecolor="#ffffff")
    plt.close(fig)
