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
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from acras.background import NoiseMap, map_from_counts, none_counts_by_season
from acras.config import Config, season_of
from acras.dataset import (
    WindowArrays,
    WindowSet,
    _day_of,
    _slot_days,
    fill_noise_density,
    fold_split,
    load_windows,
    week_groups,
)
from acras.detector import (
    MODEL_TYPES,
    ModelBundle,
    load_bundle,
    make_provenance,
    save_bundle,
    score_sound,
    scoring_config,
)
from acras.download import (
    SoundSlot,
    assert_not_eval,
    load_slots,
    load_sound,
    plan_eval_slots,
)
from acras.evaluate import (
    TRUTH_COLS,
    ScoredSegment,
    events_from_scores,
    match_events,
    summarize,
    threshold_for_far,
    truth_passes,
)
from acras.flights import load_tracks, passes_path
from acras.geometry import interpolate_tracks
from acras.labels import DAY_S, TRACK_LEAD_S, _day_start, load_delta
from acras.meteo import load_meteo, temperature_at
from acras.models import WindowModel
from acras.quality import select_days

log = logging.getLogger(__name__)

FINAL_KINDS = ("baseline", "cnn")  # select_final chooses between these
_SLOT_KINDS = ("prop", "other", "none")  # test slots (eval and val days are whole days)


@dataclass(frozen=True)
class Filter:
    """One side of a transfer check: these stations, and one season or both (None)."""

    stations: tuple[str, ...]
    season: str | None = None

    def keeps(self, station: str, ts: int) -> bool:
        return station in self.stations and (self.season is None or season_of(ts) == self.season)


def make_model(kind: Literal["baseline", "cnn", "energy"], cfg: Config) -> WindowModel:
    """A new, untrained model of `kind`; the CNN takes its settings from cfg."""
    cls = MODEL_TYPES[kind]
    return cls(cfg) if kind == "cnn" else cls()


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
            if _day_of(s.start_ts) in selected.get(s.station, set())]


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
                for d in _slot_days(s))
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
    assert_not_eval([d for s in read for d in _slot_days(s)], cfg)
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
    """`truth_passes` of each station on one UTC day, built as `acras label` builds labels:
    1-s tracks from TRACK_LEAD_S before the day, the day's noon temperature, the calibrated delay.
    """
    start = _day_start(day)
    lo, hi = start - TRACK_LEAD_S, start + DAY_S
    near = passes[(passes["end_ts"] >= lo) & (passes["start_ts"] < hi)]
    tracks = interpolate_tracks(load_tracks(cfg, lo, hi), cfg.pass_gap_s)
    meteo = load_meteo(cfg, start, hi)
    return _concat_truth([
        truth_passes(near, tracks, cfg.stations[st],
                     temperature_at(meteo, st, start + DAY_S // 2, cfg), delta[st], cfg)
        for st in stations
    ])


def _concat_truth(parts: list[pd.DataFrame]) -> pd.DataFrame:
    parts = [p for p in parts if len(p)]  # concat warns on empty frames of another dtype
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=TRUTH_COLS)


def _truth(study: _Study, slots: list[SoundSlot]) -> pd.DataFrame:
    """Truth of every station-day the slots touch."""
    by_day: dict[date, set[str]] = {}
    for s in slots:
        for d in _slot_days(s):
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
             and any(f.keeps(st, _day_start(d)) for f in sides)]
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


def _fit_bundle(
    study: _Study, kind: str, train_groups: list[int], val_group: int, side: Filter,
    map_sides: Iterable[Filter], provenance: dict[str, Any] | None = None,
) -> ModelBundle:
    """Fit on `side`'s training windows (early stopping on its val-group windows), then set the
    threshold on its val days of the val group. Maps cover every side in `map_sides`."""
    cfg = study.cfg
    maps = _fold_maps(study, train_groups, map_sides)
    train = _windows(study, train_groups, side, maps)
    model = make_model(kind, cfg)  # type: ignore[arg-type]
    model.fit(_with_time_reversed(train) if cfg.augment_time_reverse else train,
              _windows(study, [val_group], side, maps))
    b = ModelBundle(model, kind, maps, math.nan, scoring_config(cfg), dict(provenance or {}))
    days = [s for s in val_day_slots([val_group], cfg) if side.keeps(s.station, s.start_ts)]
    segs = score_slots(b, days, cfg)
    th = threshold_for_far(segs, _truth(study, days), cfg.max_fa_per_hour, cfg)
    return dataclasses.replace(b, threshold=th)


def _run_folds(
    kind: str, cfg: Config, train: Filter, test: Filter, folds: Iterable[int] | None
) -> pd.DataFrame:
    """One row per fold (`summarize` counts and rates, threshold), then mean and std rows."""
    study = _Study.load(cfg)
    rows = []
    for k in range(cfg.n_groups) if folds is None else folds:
        train_groups, val, test_group = fold_split(k, cfg.n_groups)
        b = _fit_bundle(study, kind, train_groups, val, train, (train, test))
        slots = _test_slots(study, test_group, test)
        segs = score_slots(b, slots, cfg)
        row = evaluate_segments(segs, _truth(study, slots), b.threshold, cfg)
        log.info("%s fold %d: recall_core %.3f, %.2f FA/h over %.1f h", kind, k,
                 row["recall_core"], row["fa_per_hour"], row["scored_hours"])
        rows.append({"fold": str(k), "threshold": b.threshold, **row})
    per_fold = pd.DataFrame(rows)
    num = per_fold.drop(columns="fold")
    return pd.DataFrame([*rows, {"fold": "mean", **num.mean()}, {"fold": "std", **num.std()}])


def _save_csv(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    log.info("wrote %s", path)
    return df


def _all_stations(cfg: Config) -> Filter:
    return Filter(tuple(sorted(cfg.stations)))


def run_cv(kind: str, cfg: Config, folds: Iterable[int] | None = None) -> pd.DataFrame:
    """Cross-validate `kind` over `folds` (all by default) -> results/cv_{kind}.csv."""
    every = _all_stations(cfg)
    return _save_csv(_run_folds(kind, cfg, every, every, folds),
                     cfg.results_dir() / f"cv_{kind}.csv")


def _side_name(side: Filter, cfg: Config) -> str:
    stations = [] if set(side.stations) == set(cfg.stations) else list(side.stations)
    return "_".join([*stations, *([side.season] if side.season else [])]) or "all"


def run_transfer(
    kind: str, train: Filter, test: Filter, cfg: Config, folds: Iterable[int] | None = None
) -> pd.DataFrame:
    """The CV fold loop with training windows, early stopping and threshold days from `train`
    and metrics on `test` slots of the test group only (the stations hear the same passes, so
    the two sides never share weeks) -> results/transfer_{kind}_{train}_to_{test}.csv (R25)."""
    name = f"transfer_{kind}_{_side_name(train, cfg)}_to_{_side_name(test, cfg)}.csv"
    return _save_csv(_run_folds(kind, cfg, train, test, folds), cfg.results_dir() / name)


def train_final(kind: str, cfg: Config) -> Path:
    """Bundle trained on groups 0..n-2, early-stopped and thresholded on group n-1's windows and
    val days -> models/final_{kind}/."""
    study = _Study.load(cfg)
    train, val = list(range(cfg.n_groups - 1)), cfg.n_groups - 1
    every = _all_stations(cfg)
    b = _fit_bundle(study, kind, train, val, every, (every,),
                    make_provenance(cfg, train, [val], study.delta))
    path = cfg.models_dir() / f"final_{kind}"
    save_bundle(b, path)
    return path


def _cv_means(cfg: Config, kind: str) -> dict[str, float]:
    """Mean-row recall_core and fa_per_hour of a CV table that holds every fold 0..n_groups-1."""
    path = cfg.results_dir() / f"cv_{kind}.csv"
    df = pd.read_csv(path, dtype={"fold": str}).set_index("fold")
    missing = sorted(set(range(cfg.n_groups)) - {int(f) for f in df.index if f.isdigit()})
    if missing:
        raise ValueError(
            f"{path} lacks fold rows {missing} of {cfg.n_groups}: rerun `acras cv --model {kind}`"
            " over all folds"
        )
    means = {m: float(df.loc["mean", m]) for m in ("recall_core", "fa_per_hour")}
    if any(math.isnan(v) for v in means.values()):
        raise ValueError(f"cv_{kind}.csv has no mean recall_core / fa_per_hour: {means}")
    return means


def select_final(cfg: Config) -> Path:
    """Copy final_{kind} of the kind with the higher CV mean recall_core (tie: lower mean
    fa_per_hour) to models/final/, with both CV means as `selected_by`. Eval days play no part."""
    means = {kind: _cv_means(cfg, kind) for kind in FINAL_KINDS}
    best = max(FINAL_KINDS, key=lambda k: (means[k]["recall_core"], -means[k]["fa_per_hour"]))
    b = load_bundle(cfg.models_dir() / f"final_{best}")
    path = cfg.models_dir() / "final"
    save_bundle(dataclasses.replace(b, provenance={**b.provenance, "selected_by": means}), path)
    log.info("selected %s by CV: %s", best, means)
    return path
