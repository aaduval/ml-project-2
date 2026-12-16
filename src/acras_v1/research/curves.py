"""Detection rate against false alarms per day (spec 8.1), from the research runner's caches.

    python -m acras_v1.research.curves --runs x0_hgb,x0_cnn[,...] [--split val|test --unseal]
                                    [--allow-dirty-src]

Per fold, the candidate thresholds are float32 quantiles of its finite readout scores; for each
false-alarm level (per 24 h, all hours) each fold scans its candidates from high to low and takes
the last one before its own rate first exceeds the level (R45's first-exceed rule, R51: merged
alarms make the rate non-monotone in the threshold), and the counts are summed over folds. A fold
whose highest candidate already exceeds it takes that one and the level is marked
`reached = False`, read at its real rate. The operating
point is each fold's threshold_for_far threshold (R45, chosen on its val days), pooled.

Writes results/research/curves/det_{split}.csv (curve rows and the operating point per run) and
det_{split}.png (one line per run through its reached levels at their measured FA per day, an
x at its operating point; x axis 1 to 1000 per day). Test folds are sealed: --split test needs
--unseal. src/ must be committed (the CSV names its code) unless --allow-dirty-src.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from acras_v1.config import CFG, Config
from acras_v1.evaluate import ScoredSegment, threshold_for_far
from acras_v1.labels import inaudible_path
from acras_v1.research.attribution import events_at
from acras_v1.research.paired import FoldSplit, fa_readout
from acras_v1.research.provenance import code_version
from acras_v1.research.stage0 import _check_data, _Truths, load_folds
from acras_v1.research.truth import is_audible, pass_table, recall_counts, scorable

log = logging.getLogger(__name__)

LEVELS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)  # false alarms per 24 h
_COUNTS = ("n_core", "n_core_hit", "n_fa", "hours")
COLS = ["target_fa_day", "fa_day", "recall_core", *_COUNTS, "reached"]


def candidates(segs: list[ScoredSegment], n: int) -> np.ndarray:
    """Distinct float32 quantiles of the segments' finite scores at 1 - 10**linspace(-0.3, -5.5,
    n), ascending (a Python float is compared as float32)."""
    s = np.concatenate([x.scores for x in segs]).astype(np.float64)
    q = np.quantile(s[np.isfinite(s)], 1 - 10 ** np.linspace(-0.3, -5.5, n))
    return np.unique(q.astype(np.float32)).astype(np.float64)


def _counts(fs: FoldSplit, th: float, cfg: Config, aud: np.ndarray,
            ok: np.ndarray | None = None) -> dict:
    """Core passes, those hit, false alarms and scored hours of fs's readout at th."""
    rc = recall_counts(pass_table(events_at(fs.segs, th, cfg), fs.truth, fs.segs, cfg, aud, ok))
    fa = fa_readout(fs, th, cfg)
    return {"n_core": rc["n_core"], "n_core_hit": rc["n_core_hit"], "n_fa": fa["n_fa"],
            "hours": fa["hours"]}


def _pooled(parts: list[dict]) -> dict:
    """Counts summed over folds, with FA per day and recall_core in percent."""
    c = {k: sum(p[k] for p in parts) for k in _COUNTS}
    return {"fa_day": c["n_fa"] / c["hours"] * 24,
            "recall_core": 100 * c["n_core_hit"] / c["n_core"] if c["n_core"] else np.nan, **c}


def _fold_rows(fs: FoldSplit, cfg: Config, inaudible: pd.DataFrame | None,
               n: int) -> list[dict]:
    """Counts and FA per day at each candidate of one fold, ascending threshold."""
    aud, ok = is_audible(fs.truth, inaudible), scorable(fs.truth, fs.segs, cfg)
    rows = [_counts(fs, th, cfg, aud, ok) for th in candidates(fs.segs, n)]
    return [{**r, "fa_day": r["n_fa"] / r["hours"] * 24} for r in rows]


def _pick(rows: list[dict], level: float) -> tuple[dict, bool]:
    """Scanning rows (ascending threshold) from high to low, the last one before FA per day first
    exceeds level (R45's rule, R51); the highest, not reached, if it already exceeds it."""
    i = next((i for i in range(len(rows) - 1, -1, -1) if rows[i]["fa_day"] > level), -1) + 1
    return (rows[-1], False) if i == len(rows) else (rows[i], True)


def detection_curve(splits: list[FoldSplit], cfg: Config, inaudible: pd.DataFrame | None,
                    levels: tuple[float, ...] = LEVELS, n_candidates: int = 45) -> pd.DataFrame:
    """One row per false-alarm level (COLS): the folds' picks pooled; reached only if every fold
    reached it."""
    folds = [_fold_rows(fs, cfg, inaudible, n_candidates) for fs in splits]
    out = []
    for level in levels:
        picks = [_pick(rows, level) for rows in folds]
        out.append({"target_fa_day": level, **_pooled([p for p, _ in picks]),
                    "reached": all(r for _, r in picks)})
    return pd.DataFrame(out, columns=COLS)


def operating_point(splits: list[FoldSplit], cfg: Config,
                    inaudible: pd.DataFrame | None) -> dict:
    """fa_day and recall_core (%) pooled at each fold's threshold_for_far threshold (R45, on its
    val days), read on its readout segments; with the counts behind them."""
    return _pooled([_counts(fs, threshold_for_far(fs.val_segs, fs.val_truth,
                                                  cfg.max_fa_per_hour, cfg),
                            cfg, is_audible(fs.truth, inaudible)) for fs in splits])


def plot_curves(curves: dict[str, pd.DataFrame], points: dict[str, dict], path: Path) -> Figure:
    """One line per run through its reached levels (an unreached one is no point), each at its
    measured fa_day like the x at its operating point; log x axis from 1 to 1000 per day (a
    rate under 1 lies left of it). Rendered by Agg, no pyplot state; returns the figure."""
    fig = Figure(figsize=(6.4, 4.4))
    ax = fig.subplots()
    for name, c in curves.items():
        r = c[c["reached"]]
        (line,) = ax.plot(r["fa_day"], r["recall_core"], marker="o", label=name)
        if name in points:
            ax.plot(points[name]["fa_day"], points[name]["recall_core"], "x", markersize=10,
                    markeredgewidth=2, color=line.get_color())
    ax.set_xscale("log")
    ax.set_xlim(1, 1000)
    ax.set_xlabel("False alarms per day")
    ax.set_ylabel("Detection rate (%)")
    ax.set_ylim(0, 100)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m acras_v1.research.curves", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True, type=lambda s: s.split(","),
                   help="cached runs under results/research, comma list")
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--unseal", action="store_true", help="allow a test-fold readout")
    p.add_argument("--out", type=Path, default=None, help="default: <results>/research/curves")
    p.add_argument("--allow-dirty-src", action="store_true")
    return p


def main(argv: list[str] | None = None, cfg: Config = CFG) -> int:
    a = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.split == "test" and not a.unseal:
        raise PermissionError(f"{a.runs}: test folds are sealed; pass --unseal once the short "
                              "list is registered (plan, selection hygiene)")
    sha = code_version(allow_dirty=a.allow_dirty_src)
    folds = load_folds(cfg.results_dir() / "research", a.runs, None, a.split, _Truths(cfg))
    fp = _check_data(folds, cfg)
    inaudible = pd.read_parquet(inaudible_path(cfg)) if inaudible_path(cfg).exists() else None
    splits = {r: [f.split() for f in fs] for r, fs in folds.items()}
    curves = {r: detection_curve(s, cfg, inaudible) for r, s in splits.items()}
    points = {r: operating_point(s, cfg, inaudible) for r, s in splits.items()}
    out = a.out or cfg.results_dir() / "research" / "curves"
    out.mkdir(parents=True, exist_ok=True)
    table = pd.concat([pd.concat([c.assign(point="curve"),
                                  pd.DataFrame([points[r]]).assign(point="operating")])
                       .assign(run=r) for r, c in curves.items()], ignore_index=True)
    csv = out / f"det_{a.split}.csv"
    table.assign(code_version=sha, data_fp=fp).to_csv(csv, index=False)
    plot_curves(curves, points, out / f"det_{a.split}.png")
    log.info("wrote %s and its figure", csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
