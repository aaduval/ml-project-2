"""Final evaluation on the held-out days, and the report's figures and tables (plan Task 20).

`evaluate_days` is the only code that scores eval and robustness days, and a model's held-out
days are read once: it refuses to run over an existing results/eval_{kind}.csv unless forced.
Events use the bundle's stored threshold on raw scores (R51: calibration is for `predict` only).
Day = day_hours_utc (06:00-22:00 UTC), night = the rest.
"""

import logging
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from acras_v1.config import Config, season_of
from acras_v1.detector import ModelBundle, load_bundle
from acras_v1.download import plan_eval_slots
from acras_v1.evaluate import (
    BANDS,
    ScoredSegment,
    _scored_seconds,
    events_from_scores,
    is_daytime,
    match_events,
    pass_outcomes,
    pool_counts,
    summarize,
    summarize_outcomes,
    threshold_candidates,
    wilson_interval,
)
from acras_v1.flights import passes_path
from acras_v1.labels import HOUR_S, day_start, load_delta
from acras_v1.models.cv import _concat_truth, _score_slot, run_suffix, truth_for_day
from acras_v1.research.curves import LEVELS, _pick, plot_curves

log = logging.getLogger(__name__)

KINDS = ("baseline", "cnn", "crnn")  # the kinds with a models/final_{kind} bundle
PERIODS = ("day", "night")
_FALSE = ("false_alarm", "wrong_type")  # what fa_per_hour counts
_UNMATCHED = ("untracked", "false_alarm")
_CURVE_COUNTS = ("n_core_hit", "n_core_passes", "recall_core", "fa_per_hour")


@dataclass(frozen=True)
class _HeldOutDay:
    station: str
    day: str  # ISO date
    split: str  # "eval" or "robustness"
    seg: ScoredSegment
    truth: pd.DataFrame


def _score_held_out(b: ModelBundle, cfg: Config) -> list[_HeldOutDay]:
    """Raw scores and truth of each station on each eval and robustness day, a whole UTC day
    scored with its hum_window_s lead-in; a station-day without sound is skipped (warned)."""
    passes, delta = pd.read_parquet(passes_path(cfg)), load_delta(cfg)
    out = []
    for split, days in (("eval", cfg.eval_days), ("robustness", cfg.robustness_days)):
        for day in map(date.fromisoformat, days):
            truth = truth_for_day(cfg, day, sorted(cfg.stations), passes, delta)
            for slot in plan_eval_slots([day], cfg):
                if (seg := _score_slot(b, slot, cfg)) is not None:
                    out.append(_HeldOutDay(slot.station, day.isoformat(), split, seg,
                                           truth[truth["station"] == slot.station]))
    return out


def _pass_time(truth: pd.DataFrame) -> np.ndarray:
    """Sound time of each pass's closest approach, taken as the midpoint of the interval its
    scorability is judged on (`pass_outcomes`: the core for core passes, else arrival)."""
    core = truth["core"].to_numpy(dtype=bool)
    a = np.where(core, truth["core_start"], truth["arr_start"]).astype(np.int64)
    b = np.where(core, truth["core_end"], truth["arr_end"]).astype(np.int64)
    return (a + b) // 2


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    kept = [f for f in frames if len(f)]  # concat warns on empty frames of another dtype
    return pd.concat(kept, ignore_index=True) if kept else frames[0]


def evaluate_days(bundle_path: Path, cfg: Config, force: bool = False) -> pd.DataFrame:
    """One row per station x held-out day x period: station, day (ISO), period (day/night),
    split (eval for cfg.eval_days, robustness for cfg.robustness_days), season, then the
    `summarize(..., bands=True)` counts and rates at the bundle's stored threshold.

    Each day is scored and matched whole, so scorability and hits are judged on the whole day;
    then each pass goes to the period of its closest approach (`_pass_time`), each event to
    the period of its start (as `threshold_for_far` counts daytime alarms) and each scored
    second to its own, so a station-day's two rows sum exactly to its whole-day counts.

    Writes, under results/ with name {kind}{run_suffix}: eval_passes_ (the scorable
    `pass_outcomes` rows of each period), eval_events_ (the matched events), curve_
    (`heldout_curve` of the eval-split days) and, last, eval_. Raises FileExistsError, before
    reading any sound, if eval_{name}.csv exists and not `force`; ValueError if no eval day has
    sound.
    """
    b = load_bundle(bundle_path)
    name = f"{b.kind}{run_suffix(cfg)}"
    path = cfg.results_dir() / f"eval_{name}.csv"
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists: the held-out days are read once per model; pass "
                              "--force to read them again")
    if path.exists():
        log.warning("%s exists: reading the held-out days again (--force) and overwriting it", path)
    days = _score_held_out(b, cfg)
    ev = [d for d in days if d.split == "eval"]
    if not ev:
        raise ValueError("no eval day has sound: run `acras-v1 download-eval`")
    rows, passes, events = [], [], []
    for d in days:
        m = match_events(events_from_scores(d.seg, b.threshold, cfg), d.truth, [d.seg], cfg)
        po = pass_outcomes(m, d.truth, [d.seg], cfg)
        sec_day = is_daytime(d.seg.ts[np.isfinite(d.seg.scores)], cfg)
        pass_day, event_day = is_daytime(_pass_time(d.truth), cfg), is_daytime(m["start_ts"], cfg)
        for period in PERIODS:
            want = period == "day"
            pp, mp = po[pass_day == want], m[event_day == want]
            key = {"station": d.station, "day": d.day, "period": period, "split": d.split,
                   "season": season_of(day_start(date.fromisoformat(d.day)))}
            hours = int((sec_day == want).sum()) / HOUR_S
            rows.append(key | summarize_outcomes(pp, mp, hours, bands=True))
            passes.append(pp[pp["scorable"]].assign(**key))
            events.append(mp.assign(**key))
    truth = _concat_truth([d.truth for d in ev]).drop_duplicates(  # a pass over midnight
        ["station", "pass_id"], keep="last", ignore_index=True)
    out = {"eval_passes": _concat(passes), "eval_events": _concat(events),
           "curve": heldout_curve([d.seg for d in ev], truth, cfg), "eval": pd.DataFrame(rows)}
    path.parent.mkdir(parents=True, exist_ok=True)
    for stem, df in out.items():  # eval_ last: it exists only once the run is complete
        df.to_csv(path.with_name(f"{stem}_{name}.csv"), index=False)
    log.info("wrote %s and its passes, events and curve", path)
    return out["eval"]


def heldout_curve(segs: list[ScoredSegment], truth: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Counts pooled over segs at each distinct float32 level (what a Python float is compared
    as) of the n_thresholds score quantiles spanning threshold_q, ascending: threshold, n_core_hit,
    n_core_passes, recall_core, fa_per_hour and fa_per_day (all hours), and
    fa_per_day_daytime: daytime false alarms per daytime hour x 24, the rate the threshold
    rule caps (max_fa_per_hour x 24)."""
    scores = np.concatenate([s.scores for s in segs])
    grid = np.unique(threshold_candidates(scores, cfg).astype(np.float32)).astype(np.float64)
    day_h = _scored_seconds(segs, cfg, daytime_only=True) / HOUR_S
    rows = []
    for th in grid:
        m = match_events([e for s in segs for e in events_from_scores(s, float(th), cfg)],
                         truth, segs, cfg)
        r = summarize(m, truth, segs, cfg)
        n_day = int((m["outcome"].isin(_FALSE) & is_daytime(m["start_ts"], cfg)).sum())
        rows.append({"threshold": float(th), **{k: r[k] for k in _CURVE_COUNTS},
                     "fa_per_day": 24 * r["fa_per_hour"],
                     "fa_per_day_daytime": 24 * n_day / day_h if day_h else math.nan})
    return pd.DataFrame(rows)


def _fold_rows(cv: pd.DataFrame, metrics: tuple[str, ...]) -> pd.DataFrame:
    folds = cv.assign(fold=cv["fold"].astype(str))
    return folds[folds["fold"].str.isdigit()].set_index("fold")[list(metrics)]


def paired_cv(
    cv_a: pd.DataFrame, cv_b: pd.DataFrame,
    metrics: tuple[str, ...] = ("recall_core", "fa_per_hour"),
) -> pd.DataFrame:
    """Per fold b - a of each metric, then `mean` and `std` rows over the folds (column fold).
    Raises ValueError if the two CV tables hold different folds."""
    a, b = _fold_rows(cv_a, metrics), _fold_rows(cv_b, metrics)
    if set(a.index) != set(b.index):
        raise ValueError(f"CV tables hold different folds: {sorted(a.index)} vs {sorted(b.index)}")
    d = b.loc[a.index] - a
    return pd.concat([d, d.agg(["mean", "std"])]).rename_axis("fold").reset_index()


def unmatched_for_review(
    bundle_path: Path, cfg: Config, n: int = 50, seed: int = 0
) -> pd.DataFrame:
    """n random untracked and false_alarm events (all if fewer) of the eval-split days, from the
    events `evaluate_days` stored for the bundle's kind, by station and time: station, day,
    period, outcome, start_utc, end_utc (inclusive), start_ts, end_ts. Never scores sound:
    FileNotFoundError naming the command if there are no stored events yet."""
    kind = load_bundle(bundle_path).kind
    path = cfg.results_dir() / f"eval_events_{kind}{run_suffix(cfg)}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `acras-v1 evaluate-days --model {kind}` first")
    ev = pd.read_csv(path)
    pool = ev[(ev["split"] == "eval") & ev["outcome"].isin(_UNMATCHED)]
    pick = pool.sample(n=min(n, len(pool)), random_state=seed).sort_values(["station", "start_ts"])
    utc = {f"{c}_utc": pd.to_datetime(pick[f"{c}_ts"], unit="s", utc=True)
           .dt.strftime("%Y-%m-%dT%H:%M:%SZ") for c in ("start", "end")}
    cols = ["station", "day", "period", "outcome", "start_utc", "end_utc", "start_ts", "end_ts"]
    return pick.assign(**utc)[cols].reset_index(drop=True)


def _by_kind(cfg: Config, stem: str) -> dict[str, pd.DataFrame]:
    """results/{stem}_{kind}{run_suffix}.csv of each kind in KINDS that has one."""
    paths = {k: cfg.results_dir() / f"{stem}_{k}{run_suffix(cfg)}.csv" for k in KINDS}
    return {k: pd.read_csv(p) for k, p in paths.items() if p.exists()}


def _at_levels(curve: pd.DataFrame) -> pd.DataFrame:
    """The curve read at each LEVELS false alarms per day by R45's first-exceed rule, as
    `acras_v1.research.curves` reads its own: fa_day, recall_core in %, reached."""
    rows = curve.sort_values("threshold").assign(
        fa_day=curve["fa_per_day"], recall_core=100 * curve["recall_core"]).to_dict("records")
    return pd.DataFrame([{"target_fa_day": lvl, **row, "reached": ok}
                         for lvl in LEVELS for row, ok in [_pick(rows, lvl)]])


def _operating_point(rows: pd.DataFrame) -> dict[str, float]:
    """fa_day and recall_core (%) of the eval-split rows pooled (the stored threshold)."""
    p = pool_counts(rows[rows["split"] == "eval"].assign(_all=0), ["_all"]).iloc[0]
    return {"fa_day": 24 * p["fa_per_hour"], "recall_core": 100 * p["recall_core"]}


def _recall_table(passes: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Passes and hits per group, recall with its 95 % Wilson interval."""
    g = passes.groupby(by, as_index=False)["detected"].agg(n_passes="size", n_hit="sum")
    ci = [wilson_interval(int(k), int(n)) for k, n in zip(g["n_hit"], g["n_passes"], strict=True)]
    return g.assign(recall=g["n_hit"] / g["n_passes"], recall_lo=[c[0] for c in ci],
                    recall_hi=[c[1] for c in ci])


def _plot_bands(t: pd.DataFrame, path: Path) -> None:
    """Recall (%) per distance band, one bar per model (eval split), Wilson 95 % error bars."""
    t = t[(t["split"] == "eval") & t["n_passes"].gt(0)]
    labels = [label for label, _ in BANDS]
    models = list(dict.fromkeys(t["model"]))
    width = 0.8 / max(len(models), 1)
    fig = Figure(figsize=(6.4, 4.0))
    ax = fig.subplots()
    for i, (model, r) in enumerate(t.groupby("model", sort=False)):
        x = np.array([labels.index(b) for b in r["band"]]) + i * width
        err = 100 * np.vstack([r["recall"] - r["recall_lo"], r["recall_hi"] - r["recall"]])
        ax.bar(x, 100 * r["recall"], width, yerr=err, capsize=3, label=model)
    shift = width * (max(len(models), 1) - 1)
    ax.set_xticks(np.arange(len(labels)) + shift / 2, [f"{label} km" for label in labels])
    ax.set_xlim(-0.5, len(labels) - 0.5 + shift)  # every band, drawn or not
    ax.set_xlabel("Closest approach")
    ax.set_ylabel("Recall (%)")
    ax.set_ylim(0, 100)
    if models:
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def _cv_table(cfg: Config) -> pd.DataFrame | None:
    """paired_cv(baseline, cnn) of the CV tables, plus the energy-only CV mean as a reference
    row (fold energy_mean, absolute values); None without both CV tables."""
    path = {k: cfg.results_dir() / f"cv_{k}{run_suffix(cfg)}.csv"
            for k in ("baseline", "cnn", "energy")}
    if not (path["baseline"].exists() and path["cnn"].exists()):
        return None
    read = {k: pd.read_csv(p, dtype={"fold": str}) for k, p in path.items() if p.exists()}
    t = paired_cv(read["baseline"], read["cnn"])
    if "energy" in read:
        mean = read["energy"].set_index("fold").loc["mean", ["recall_core", "fa_per_hour"]]
        t = pd.concat([t, pd.DataFrame([{"fold": "energy_mean", **mean}])], ignore_index=True)
    return t


def make_figures(cfg: Config) -> list[Path]:
    """Aggregate figures (report/figures/) and tables (results/table_*.csv) from the results of
    each kind that has them; returns the paths written. Every name ends in run_suffix(cfg)
    (empty with the default flags), like the results it reads.

    - v1_detection_curve_held_out_days.png, the supervisors' graph (design 8.1): recall_core (%) against false
      alarms per day, log x 1-1000, one line per curve_{kind}.csv read at LEVELS, an x at the
      stored threshold's eval-split operating point.
    - v1_recall_by_distance.png and tables via `pool_counts` (Wilson recall, Poisson FA/h intervals),
      by model and split: table_station_season, table_period; from eval_passes_{kind}.csv:
      table_band (PROP passes) and table_engine (core passes).
    - table_cv: `paired_cv` CNN - baseline per CV fold, plus the energy-only reference row.
    """
    figs, sfx = cfg.report_dir() / "figures", run_suffix(cfg)
    curves, evals = _by_kind(cfg, "curve"), _by_kind(cfg, "eval")
    passes = _by_kind(cfg, "eval_passes")
    written, tables = [], {}
    if curves or evals:
        figs.mkdir(parents=True, exist_ok=True)
    if curves:
        png = figs / f"v1_detection_curve_held_out_days{sfx}.png"
        plot_curves({k: _at_levels(c) for k, c in curves.items()},
                    {k: _operating_point(e) for k, e in evals.items() if k in curves}, png)
        written.append(png)
    if evals:
        rows = _concat([e.assign(model=k) for k, e in evals.items()])
        tables["station_season"] = pool_counts(rows, ["model", "split", "station", "season"])
        tables["period"] = pool_counts(rows, ["model", "split", "period"])
    if passes:
        p = _concat([x.assign(model=k) for k, x in passes.items()])
        prop = p[p["cls"] == "PROP"]
        tables["band"] = _recall_table(prop, ["model", "split", "band"])
        tables["engine"] = _recall_table(prop[prop["core"].astype(bool)],
                                         ["model", "split", "engine"])
        bars = figs / f"v1_recall_by_distance{sfx}.png"
        _plot_bands(tables["band"], bars)
        written.append(bars)
    if (cv := _cv_table(cfg)) is not None:
        tables["cv"] = cv
    for name, t in tables.items():
        path = cfg.results_dir() / f"table_{name}{sfx}.csv"
        t.to_csv(path, index=False)
        written.append(path)
    return written
