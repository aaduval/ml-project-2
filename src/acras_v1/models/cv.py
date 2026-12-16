"""Week-grouped cross-validation, transfer checks and final training (spec 6.7-6.8).

Fold k (`fold_split`) trains on its training groups and stops early on its validation group's
windows. Model-input noise maps come from NONE seconds of the training groups only; the
threshold from the validation group's continuous val days, never from slots, which
over-represent passes; metrics from the test group's slots. Eval and robustness days are never
scored here: they are the held-out test of the final evaluation (Task 20).
"""

import dataclasses
import logging
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from acras_v1.background import NoiseMap, map_from_counts, none_counts_by_season
from acras_v1.config import CFG, FLAG_FIELDS, Config, season_of
from acras_v1.dataset import (
    WindowArrays,
    WindowSet,
    concat_windows,
    day_of,
    fill_noise_density,
    fold_split,
    load_windows,
    slot_days,
    week_groups,
)
from acras_v1.detector import (
    BUILTIN_KINDS,
    MODEL_TYPES,
    ModelBundle,
    load_bundle,
    make_provenance,
    save_bundle,
    score_sound,
    scoring_config,
)
from acras_v1.download import (
    SoundSlot,
    assert_not_eval,
    load_slots,
    load_sound,
    plan_eval_slots,
)
from acras_v1.evaluate import (
    TRUTH_COLS,
    ScoredSegment,
    events_from_scores,
    match_events,
    pool_counts,
    summarize,
    threshold_for_far,
    truth_passes,
)
from acras_v1.flights import passes_path
from acras_v1.labels import DAY_S, TRACK_LEAD_S, day_start, load_day_inputs, load_delta
from acras_v1.models import WindowModel
from acras_v1.models.hardneg import POOLS, mine_hard_negatives
from acras_v1.models.platt import fit_platt, second_targets
from acras_v1.quality import select_days

log = logging.getLogger(__name__)

FINAL_KINDS = ("baseline", "cnn")  # select_final ranks these; other kinds only by force
_SLOT_KINDS = ("prop", "other", "none")  # test slots (eval and val days are whole days)


@dataclass(frozen=True)
class Filter:
    """One side of a transfer check: these stations, and one season or both (None)."""

    stations: tuple[str, ...]
    season: str | None = None

    def keeps(self, station: str, ts: int) -> bool:
        return station in self.stations and (self.season is None or season_of(ts) == self.season)


def make_model(kind: Literal["baseline", "cnn", "crnn", "energy"], cfg: Config) -> WindowModel:
    """A new, untrained model of `kind`; the CNN and CRNN take their settings from cfg (the CRNN
    its default architecture)."""
    cls = MODEL_TYPES[kind]
    return cls(cfg) if kind in ("cnn", "crnn") else cls()


@dataclass(frozen=True)
class _Study:
    """What every fold of one run reads; `counts` caches each station-day's NONE peak counts."""

    cfg: Config
    passes: pd.DataFrame
    delta: dict[str, float]
    slots: list[SoundSlot]
    selected: dict[str, set[date]]
    counts: dict[tuple[str, date], np.ndarray | None]

    @classmethod
    def load(cls, cfg: Config) -> "_Study":
        selected = {st: set(days) for st, days in select_days(cfg).items()}
        return cls(cfg, pd.read_parquet(passes_path(cfg)), load_delta(cfg), load_slots(cfg),
                   selected, {})


def _group_of(day: date, cfg: Config) -> int | None:
    return week_groups(cfg).get((day - timedelta(days=day.weekday())).isoformat())


def val_day_slots(groups: Iterable[int], cfg: Config) -> list[SoundSlot]:
    """Whole val days (kind val) in the given groups' weeks, on station-days `select_days` keeps
    (it drops outage and faulty station-days)."""
    wanted = set(groups)
    days = [d for d in map(date.fromisoformat, cfg.val_days) if _group_of(d, cfg) in wanted]
    selected = {st: set(ds) for st, ds in select_days(cfg).items()}
    return [s for s in plan_eval_slots(days, cfg, kind="val")
            if day_of(s.start_ts) in selected.get(s.station, set())]


def _test_slots(study: _Study, group: int, side: Filter) -> list[SoundSlot]:
    """prop/other/none slots of `side` whose every day is a selected day of `group`'s weeks.

    A slot crossing into another group's week would share seconds with that group's windows
    (the next week is the fold's val group); one crossing into a dropped day would score it.
    """
    selected = study.selected
    return [
        s for s in study.slots
        if s.kind in _SLOT_KINDS and side.keeps(s.station, s.start_ts)
        and all(d in selected.get(s.station, set()) and _group_of(d, study.cfg) == group
                for d in slot_days(s))
    ]


def score_slots(b: ModelBundle, slots: list[SoundSlot], cfg: Config) -> list[ScoredSegment]:
    """Per-second scores of every slot except eval ones, one slot at a time.

    Each slot is loaded with up to hum_window_s of stored lead-in, so its first seconds have
    hum history, and its segment keeps only the slot's own seconds (lead-in seconds never count
    as scored hours). Raises RuntimeError naming the day (`assert_not_eval`) if a slot or its
    lead-in touches an eval or robustness day.
    """
    todo = [s for s in slots if s.kind != "eval"]
    read = [dataclasses.replace(s, start_ts=s.start_ts - cfg.hum_window_s) for s in todo]
    assert_not_eval([d for s in read for d in slot_days(s)], cfg)
    return [seg for s in todo if (seg := _score_slot(b, s, cfg)) is not None]


def _score_slot(b: ModelBundle, slot: SoundSlot, cfg: Config) -> ScoredSegment | None:
    block = load_sound(cfg, slot.station, slot.start_ts - cfg.hum_window_s, slot.end_ts)
    if len(block.t):
        seg = score_sound(b, block)
        keep = seg.ts >= slot.start_ts
        if keep.any():
            return ScoredSegment(seg.station, seg.ts[keep], seg.scores[keep], seg.sweep[keep])
    log.warning("no sound for %s %s slot %d-%d", slot.station, slot.kind, slot.start_ts,
                slot.end_ts)
    return None


def truth_for_day(
    cfg: Config, day: date, stations: Iterable[str], passes: pd.DataFrame,
    delta: dict[str, float],
) -> pd.DataFrame:
    """`truth_passes` of each station on one UTC day, built as `acras-v1 label` builds labels:
    1-s tracks from TRACK_LEAD_S before the day, the day's noon temperature, the calibrated delay.
    """
    start = day_start(day)
    lo, hi = start - TRACK_LEAD_S, start + DAY_S
    near = passes[(passes["end_ts"] >= lo) & (passes["start_ts"] < hi)]
    tracks, env = load_day_inputs(cfg, day, stations, delta)
    return _concat_truth([
        truth_passes(near, tracks, cfg.stations[st], temp_c, delta_s, cfg)
        for st, (temp_c, delta_s) in env.items()
    ])


def _concat_truth(parts: list[pd.DataFrame]) -> pd.DataFrame:
    parts = [p for p in parts if len(p)]  # concat warns on empty frames of another dtype
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=TRUTH_COLS)


def _truth(study: _Study, slots: list[SoundSlot]) -> pd.DataFrame:
    """Truth of every station-day the slots touch."""
    by_day: dict[date, set[str]] = {}
    for s in slots:
        for d in slot_days(s):
            by_day.setdefault(d, set()).add(s.station)
    truth = _concat_truth([
        truth_for_day(study.cfg, d, sorted(st), study.passes, study.delta)
        for d, st in sorted(by_day.items())
    ])
    # ponytail: a pass over midnight is truth on both days, each cut at the day's tracks; keep
    # the later copy. Load tracks across the boundary if night passes ever matter.
    return truth.drop_duplicates(["station", "pass_id"], keep="last", ignore_index=True)


def evaluate_segments(
    segs: list[ScoredSegment], truth: pd.DataFrame, threshold: float, cfg: Config,
    bands: bool = False,
) -> dict[str, float]:
    """`summarize` of the events at `threshold` in segs, matched to truth."""
    events = [e for s in segs for e in events_from_scores(s, threshold, cfg)]
    return summarize(match_events(events, truth, segs, cfg), truth, segs, cfg, bands=bands)


def _fold_maps(
    study: _Study, groups: list[int], sides: Iterable[Filter]
) -> dict[tuple[str, str], NoiseMap]:
    """Noise maps from the NONE seconds of the selected days in `groups` that a side keeps."""
    sides = list(sides)
    days = {
        st: [d for d in sorted(ds) if _group_of(d, study.cfg) in groups
             and any(f.keeps(st, day_start(d)) for f in sides)]
        for st, ds in study.selected.items()
    }
    counts = none_counts_by_season(study.cfg, days, study.counts)
    return {k: map_from_counts(c, *k) for k, c in counts.items()}


def _take(ws: WindowSet, keep: np.ndarray) -> WindowSet:
    idx = np.flatnonzero(keep)
    rest = {f.name: getattr(ws, f.name)[idx] for f in dataclasses.fields(ws) if f.name != "x"}
    return WindowSet(x=ws.x.take(idx), **rest)


def _with_time_reversed(ws: WindowSet) -> WindowSet:
    """ws followed by a copy of each window with its seconds in reverse order (spec 6.8)."""
    # ponytail: the copy doubles training memory; reverse per batch in the models if it bites.
    x = ws.x
    both = WindowArrays(*(np.concatenate([a, a[:, ::-1]]) for a in (x.spec, x.az, x.el, x.nd)))
    rest = {f.name: np.concatenate([getattr(ws, f.name)] * 2)
            for f in dataclasses.fields(ws) if f.name != "x"}
    return WindowSet(x=both, **rest)


def _windows(
    study: _Study, groups: list[int], side: Filter, maps: dict[tuple[str, str], NoiseMap]
) -> WindowSet:
    """Stored windows of `groups` that `side` keeps; nd from `maps` when the site option is on."""
    cfg = study.cfg
    ws = load_windows(cfg, groups, side.stations)
    if side.season is not None:
        ws = _take(ws, np.array([season_of(int(t)) == side.season for t in ws.ts], dtype=bool))
    if cfg.use_noise_density:
        ws = dataclasses.replace(ws, x=fill_noise_density(ws.x, ws.station, ws.ts, maps))
    return ws


def _fit(model: WindowModel, train: WindowSet, val: WindowSet, cfg: Config) -> WindowModel:
    """`model` fitted on `train` (with time-reversed copies when augment_time_reverse, R40),
    early-stopped on `val`."""
    model.fit(_with_time_reversed(train) if cfg.augment_time_reverse else train, val)
    return model


def fit_model(
    study: _Study, make: Callable[[Config], WindowModel], train_groups: list[int], val_group: int,
    side: Filter, maps: dict[tuple[str, str], NoiseMap], kind: str,
) -> tuple[WindowModel, dict[str, Any]]:
    """`make(cfg)` fitted on `side`'s windows of `train_groups`, early-stopped on its `val_group`
    windows, and {} as mining info.

    With hard_negatives (spec docs/v1_design/hard_negatives_design.md, 5.1-5.4) that model is round 1:
    with the fold `maps` (R39) it scores the training groups' val days on `side`,
    `mine_hard_negatives` mines them (nd from `maps` when use_noise_density), and a fresh
    `make(cfg)` (same seed, so same initialisation) is fitted on the stored plus the mined
    windows, early-stopped on the same windows. Returns it and the mining info. Raises
    ValueError, before round 1 trains, for an unknown hard_neg_pool.
    """
    cfg = study.cfg
    if cfg.hard_negatives and cfg.hard_neg_pool not in POOLS:
        raise ValueError(f"hard_neg_pool must be one of {POOLS}, got {cfg.hard_neg_pool!r}")
    train = _windows(study, train_groups, side, maps)
    val = _windows(study, [val_group], side, maps)
    model = _fit(make(cfg), train, val, cfg)
    if not cfg.hard_negatives:
        return model, {}
    round1 = ModelBundle(model, kind, maps, math.nan, scoring_config(cfg), {})
    days = [s for s in val_day_slots(train_groups, cfg) if side.keeps(s.station, s.start_ts)]
    mined, info = mine_hard_negatives(score_slots(round1, days, cfg), train, study, cfg)
    if cfg.use_noise_density:
        mined = dataclasses.replace(
            mined, x=fill_noise_density(mined.x, mined.station, mined.ts, maps))
    return _fit(make(cfg), concat_windows([train, mined]), val, cfg), info


def _fit_bundle(
    study: _Study, kind: str, train_groups: list[int], val_group: int, side: Filter,
    map_sides: Iterable[Filter], provenance: dict[str, Any] | None = None,
    make: Callable[[Config], WindowModel] | None = None,
) -> ModelBundle:
    """Fit on `side`'s training windows (`fit_model`), then set the threshold and fit the Platt
    calibration on its val days of the val group. Maps cover every side in `map_sides`. The model
    is `make(cfg)` when given (a research experiment's), else `make_model(kind, cfg)`; mined hard
    negatives are recorded in the provenance as hard_negatives_mined."""
    cfg = study.cfg
    maps = _fold_maps(study, train_groups, map_sides)
    new = make if make is not None else (lambda c: make_model(kind, c))  # type: ignore[arg-type]
    model, mined = fit_model(study, new, train_groups, val_group, side, maps, kind)
    prov = {**(provenance or {}), **({"hard_negatives_mined": mined} if mined else {})}
    b = ModelBundle(model, kind, maps, math.nan, scoring_config(cfg), prov)
    days = [s for s in val_day_slots([val_group], cfg) if side.keeps(s.station, s.start_ts)]
    segs = score_slots(b, days, cfg)
    th = threshold_for_far(segs, _truth(study, days), cfg.max_fa_per_hour, cfg)
    return dataclasses.replace(b, threshold=th, calibration=fit_platt(*second_targets(segs, cfg)))


def run_suffix(cfg: Config) -> str:
    """Name suffix of a run's outputs: "" for default flags, else "_nd" (use_noise_density), "_norev"
    (no time-reverse augmentation), "_hn_{pool}" (hard_negatives) and "_mo" (cnn_motion), in that
    order, so a flagged run never overwrites the default one."""
    return (("_nd" if cfg.use_noise_density else "")
            + ("" if cfg.augment_time_reverse else "_norev")
            + (f"_hn_{cfg.hard_neg_pool}" if cfg.hard_negatives else "")
            + ("_mo" if cfg.cnn_motion else ""))


def cv_table(fold_rows: list[dict[str, Any]]) -> pd.DataFrame:
    """The fold rows, then `mean` and `std` over them and a `pooled` row: counts summed over the
    folds, recall_core and fa_per_hour from the sums with 95 % Wilson and Poisson bounds."""
    per_fold = pd.DataFrame(fold_rows)
    num = per_fold.drop(columns="fold")
    pooled = pool_counts(num.assign(_all=0), ["_all"]).drop(columns="_all").iloc[0]
    return pd.DataFrame(
        [*fold_rows, {"fold": "mean", **num.mean()}, {"fold": "std", **num.std()},
         {"fold": "pooled", **pooled}])


def _nan_folds(df: pd.DataFrame) -> list[int]:
    """Folds of a CV table whose recall_core or fa_per_hour is NaN."""
    folds = df[df["fold"].str.isdigit()]
    return [int(f) for f in folds.loc[folds[["recall_core", "fa_per_hour"]].isna().any(axis=1),
                                      "fold"]]


def _merged_fold_rows(path: Path, new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold rows of the table at `path` (if any) with `new` rows replacing the same folds."""
    old: list[dict[str, Any]] = []
    if path.exists():
        df = pd.read_csv(path, dtype={"fold": str})
        old = df[df["fold"].str.isdigit()].to_dict("records")
    by_fold = {r["fold"]: r for r in [*old, *new]}
    return [by_fold[f] for f in sorted(by_fold, key=int)]


def _run_folds(
    kind: str, cfg: Config, train: Filter, test: Filter, folds: Iterable[int] | None, path: Path
) -> pd.DataFrame:
    """Fold rows (`summarize` counts and rates, threshold) merged into the table at `path`, then
    mean, std and pooled rows. The table is rewritten after every fold, so a crash keeps the
    folds done; rows already in it for other folds stay (they may come from other runs)."""
    study = _Study.load(cfg)
    rows: list[dict[str, Any]] = []
    table = pd.DataFrame()
    for k in range(cfg.n_groups) if folds is None else folds:
        train_groups, val, test_group = fold_split(k, cfg.n_groups)
        b = _fit_bundle(study, kind, train_groups, val, train, (train, test))
        slots = _test_slots(study, test_group, test)
        segs = score_slots(b, slots, cfg)
        row = evaluate_segments(segs, _truth(study, slots), b.threshold, cfg)
        log.info("%s fold %d: recall_core %.3f, %.2f FA/h over %.1f h", kind, k,
                 row["recall_core"], row["fa_per_hour"], row["scored_hours"])
        if math.isnan(row["recall_core"]) or math.isnan(row["fa_per_hour"]):
            log.warning("%s fold %d has NaN recall_core or fa_per_hour (no scorable core pass or "
                        "no scored hours): select_final will refuse the table", kind, k)
        rows.append({"fold": str(k), "threshold": b.threshold, **row})
        table = _save_csv(cv_table(_merged_fold_rows(path, rows)), path)
    return table


def _save_csv(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    log.info("wrote %s", path)
    return df


def _all_stations(cfg: Config) -> Filter:
    return Filter(tuple(sorted(cfg.stations)))


def run_cv(kind: str, cfg: Config, folds: Iterable[int] | None = None) -> pd.DataFrame:
    """Cross-validate `kind` over `folds` (all by default) -> results/cv_{kind}{run_suffix}.csv.

    The new fold rows are merged into the existing table, which keeps its other folds (possibly
    from different runs); mean, std and pooled rows are recomputed over the merged fold rows."""
    every = _all_stations(cfg)
    return _run_folds(kind, cfg, every, every, folds,
                      cfg.results_dir() / f"cv_{kind}{run_suffix(cfg)}.csv")


def _side_name(side: Filter, cfg: Config) -> str:
    stations = [] if set(side.stations) == set(cfg.stations) else list(side.stations)
    return "_".join([*stations, *([side.season] if side.season else [])]) or "all"


def run_transfer(
    kind: str, train: Filter, test: Filter, cfg: Config, folds: Iterable[int] | None = None
) -> pd.DataFrame:
    """The CV fold loop with training windows, early stopping and threshold days from `train`
    and metrics on `test` slots of the test group only (the stations hear the same passes, so
    the two sides never share weeks) -> results/transfer_{kind}_{train}_to_{test}{run_suffix}.csv
    (R25). Merges into an existing table like `run_cv`."""
    name = (f"transfer_{kind}_{_side_name(train, cfg)}_to_{_side_name(test, cfg)}"
            f"{run_suffix(cfg)}.csv")
    return _run_folds(kind, cfg, train, test, folds, cfg.results_dir() / name)


def train_final(
    kind: str, cfg: Config, make: Callable[[Config], WindowModel] | None = None
) -> Path:
    """Bundle trained on groups 0..n-2, early-stopped and thresholded on group n-1's windows and
    val days -> models/final_{kind}{run_suffix}/. `make` replaces `make_model(kind, cfg)`, so the
    bundle can be a registered research variant of `kind` (e.g. EXPERIMENTS["x20b_crnn"])."""
    study = _Study.load(cfg)
    train, val = list(range(cfg.n_groups - 1)), cfg.n_groups - 1
    every = _all_stations(cfg)
    b = _fit_bundle(study, kind, train, val, every, (every,),
                    make_provenance(cfg, train, [val], study.delta), make)
    path = cfg.models_dir() / f"final_{kind}{run_suffix(cfg)}"
    save_bundle(b, path)
    return path


def add_calibration(path: Path, cfg: Config) -> ModelBundle:
    """Fit the Platt calibration of the bundle at `path` on its threshold groups' val days and
    save it there; for bundles trained before calibration existed. Raises ValueError, leaving
    the bundle as it was, if the provenance names no threshold groups or no map can be fitted."""
    b = load_bundle(path)
    groups = b.provenance.get("threshold_groups")
    if not groups:
        raise ValueError(f"{path} names no threshold_groups in its provenance")
    segs = score_slots(b, val_day_slots(groups, cfg), cfg)
    cal = fit_platt(*second_targets(segs, cfg))
    if cal is None:
        raise ValueError(f"no calibration for {path}: its val days lack PROP or NONE/OTHER seconds"
                         " with labels")
    b = dataclasses.replace(b, calibration=cal)
    save_bundle(b, path)
    log.info("calibrated %s: a=%.4g b=%.4g", path, *cal)
    return b


def _cv_means(cfg: Config, kind: str) -> dict[str, float]:
    """Mean-row recall_core and fa_per_hour of a CV table that holds every fold 0..n_groups-1,
    none with a NaN metric (the mean would skip it)."""
    path = cfg.results_dir() / f"cv_{kind}{run_suffix(cfg)}.csv"
    df = pd.read_csv(path, dtype={"fold": str})
    missing = sorted(set(range(cfg.n_groups)) - {int(f) for f in df["fold"] if f.isdigit()})
    if missing:
        raise ValueError(
            f"{path} lacks fold rows {missing} of {cfg.n_groups}: rerun `acras-v1 cv --model {kind}`"
            " over all folds"
        )
    if nan_folds := _nan_folds(df):
        raise ValueError(f"{path} has NaN recall_core or fa_per_hour in folds {nan_folds}")
    df = df.set_index("fold")
    means = {m: float(df.loc["mean", m]) for m in ("recall_core", "fa_per_hour")}
    if any(math.isnan(v) for v in means.values()):
        raise ValueError(f"{path.name} has no mean recall_core / fa_per_hour: {means}")
    return means


def _check_flags(b: ModelBundle, path: Path, cfg: Config) -> None:
    """Raise ValueError if the bundle was trained with other training flags than cfg. A flag the
    bundle does not record (trained before it existed) reads as its default."""
    got = {f: (b.config if f == "use_noise_density" else b.provenance).get(f, getattr(CFG, f))
           for f in FLAG_FIELDS}
    want = {f: getattr(cfg, f) for f in FLAG_FIELDS}
    if got != want:
        raise ValueError(f"{path} was trained with {got}, but select_final runs with {want}")


def _candidate(cfg: Config, kind: str) -> ModelBundle:
    """models/final_{kind}{run_suffix}; ValueError if it is missing or has other flags than cfg."""
    path = cfg.models_dir() / f"final_{kind}{run_suffix(cfg)}"
    if not path.exists():
        raise ValueError(f"no bundle at {path}: run `acras-v1 train-final --model {kind}`")
    b = load_bundle(path)
    _check_flags(b, path, cfg)
    return b


def select_final(cfg: Config, force: str | None = None, reason: str | None = None,
                 promote: bool = False) -> Path:
    """Copy final_{kind}{run_suffix} of the kind with the higher CV mean recall_core (tie: lower
    mean fa_per_hour) to models/final{run_suffix}/, with both CV means as `selected_by`.

    `force` skips the CV ranking: final_{force}{run_suffix} is copied whatever the CV says, with
    `selected_by` = {"forced": force, "reason": reason} (the ruling that chose it). Raises
    ValueError if a candidate bundle is missing or its flags differ from cfg's, or if `force` is
    not a built-in kind. Eval days play no part.

    `promote` (needs `force` and `reason`) writes models/final whatever run_suffix(cfg): the
    bundle of a flagged run becomes the final model."""
    if promote and (force is None or reason is None):
        raise ValueError("promote needs both force and reason")
    if force is not None:
        if force not in BUILTIN_KINDS:
            raise ValueError(f"unknown model kind {force!r}; built-in kinds: {BUILTIN_KINDS}")
        best, selected_by = force, {"forced": force, "reason": reason}
        b = _candidate(cfg, force)
    else:
        means = {kind: _cv_means(cfg, kind) for kind in FINAL_KINDS}
        bundles = {kind: _candidate(cfg, kind) for kind in FINAL_KINDS}
        best = max(FINAL_KINDS, key=lambda k: (means[k]["recall_core"], -means[k]["fa_per_hour"]))
        b, selected_by = bundles[best], means
    path = cfg.models_dir() / ("final" if promote else f"final{run_suffix(cfg)}")
    save_bundle(dataclasses.replace(b, provenance={**b.provenance, "selected_by": selected_by}),
                path)
    log.info("selected %s: %s", best, selected_by)
    return path
