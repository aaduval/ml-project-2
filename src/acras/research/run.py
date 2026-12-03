"""Experiment runner: cv.py's folds, thresholds and evaluation, for every head of a model.

    python -m acras.research.run --exp x0_hgb --folds 0,1,2,3,4

Per fold, as `cv.run_cv` (same calls, so the PROP rows compare with results/cv_{kind}.csv):
fit on the training groups' windows (time-reversed copies when cfg says so) with early stopping
on the val group's, a threshold per head on the val group's val days at <= max_fa_per_hour
daytime false alarms, metrics on the test group's slots. A JET or HELI head is matched to the
truth `as_target` gives, so its hits are passes of its class, its wrong_type rows cross-triggers
and its threshold FA-only. Writes results/research/{name}.csv (one row per head and fold, then
each head's mean, std and pooled rows; n_match_* split each head's matched rows by the class of
the pass they matched) and, per fold, the per-second val and test scores of every head and
their truth under results/research/{name}/fold{k}/. A head with no training positives gets
NaN rows. Every row and each fold's provenance.json carry the code's git SHA, the data
fingerprint and the model's pre-registered settings; a table never merges rows that differ in
them, and a fold fails if the data changes while it runs. Eval and robustness days are never
scored.
"""

import argparse
import dataclasses
import json
import logging
import math
from collections.abc import Callable, Iterable
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from acras.aircraft_types import AircraftClass
from acras.config import CFG, Config
from acras.dataset import fold_split, slot_days
from acras.detector import ModelBundle, score_sound, scoring_config
from acras.download import SoundSlot, assert_not_eval, load_sound
from acras.evaluate import (
    ScoredSegment,
    events_from_scores,
    match_events,
    summarize,
    threshold_for_far,
    truth_passes,
)
from acras.labels import DAY_S, TRACK_LEAD_S, day_start, load_day_inputs
from acras.models import cv
from acras.models.baseline import BaselineModel
from acras.research.models import TypedBaselineModel, TypedCnnModel
from acras.research.provenance import data_fingerprint, git_sha
from acras.research.targets import as_target

log = logging.getLogger(__name__)

_PROP = AircraftClass.PROP
_TYPED = (AircraftClass.PROP, AircraftClass.JET, AircraftClass.HELI)
_UNMATCHED = ("false_alarm", "untracked")
_SEG_COLS = ("seg", "station", "ts", "sweep")
_PROV_COLS = ("git_sha", "data_fp", "settings")


def _cnn(cfg: Config) -> Any:
    from acras.models.cnn import CnnModel  # torch loads only for the CNN arms

    return CnnModel(cfg)


# Plan ids (docs/research/2026-12-02-three-type-plan.md): x0 = M0/M1 as in cv.py, x6_hgb4 = M3
# on the current window_features, x9_cnn3 = M6 without mixing. Each makes an untrained model.
EXPERIMENTS: dict[str, Callable[[Config], Any]] = {
    "x0_hgb": lambda cfg: BaselineModel(),
    "x0_cnn": _cnn,
    "x6_hgb4": TypedBaselineModel,
    "x9_cnn3": TypedCnnModel,
}


class _Heads:
    """A model as `score_sound` sees it: predict_proba = P(PROP), every head's scores kept.

    `seen` holds the [n, classes] scores of each predict_proba call, in call order.
    """

    def __init__(self, model: Any) -> None:
        self.model = model
        self.classes = tuple(getattr(model, "classes", (_PROP,)))
        self.heads = tuple(str(c) for c in self.classes if c in _TYPED)
        self.seen: list[np.ndarray] = []

    def predict_proba(self, x: Any) -> np.ndarray:
        p = (self.model.predict_proba_all(x) if hasattr(self.model, "predict_proba_all")
             else self.model.predict_proba(x)[:, None])
        self.seen.append(p)
        return p[:, self.classes.index(_PROP)]


def score_heads(
    b: ModelBundle, slots: list[SoundSlot], cfg: Config
) -> dict[str, list[ScoredSegment]]:
    """Per head of b.model (a _Heads), the segments `cv.score_slots` would give for its scores.

    Each slot is read once with its hum_window_s lead-in, and scored by `score_sound`: the PROP
    head is exactly what the headline path scores. Raises RuntimeError on an eval or robustness
    day, as score_slots does.
    """
    heads: _Heads = b.model  # type: ignore[assignment]
    todo = [s for s in slots if s.kind != "eval"]
    read = [dataclasses.replace(s, start_ts=s.start_ts - cfg.hum_window_s) for s in todo]
    assert_not_eval([d for s in read for d in slot_days(s)], cfg)
    out: dict[str, list[ScoredSegment]] = {h: [] for h in heads.heads}
    for s in todo:
        block = load_sound(cfg, s.station, s.start_ts - cfg.hum_window_s, s.end_ts)
        heads.seen.clear()
        seg = score_sound(b, block) if len(block.t) else None
        keep = seg.ts >= s.start_ts if seg is not None else np.zeros(0, dtype=bool)
        if not keep.any():
            log.warning("no sound for %s %s slot %d-%d", s.station, s.kind, s.start_ts, s.end_ts)
            continue
        scored = np.isfinite(seg.scores)
        p = np.concatenate(heads.seen) if heads.seen else np.zeros((0, len(heads.classes)))
        if len(p) != scored.sum():
            raise RuntimeError(f"{s.station} slot {s.start_ts}: {len(p)} head scores for "
                               f"{int(scored.sum())} scored seconds (a NaN model output?)")
        if not np.array_equal(p[:, heads.classes.index(_PROP)].astype(np.float32),
                              seg.scores[scored]):
            raise RuntimeError(f"{s.station} slot {s.start_ts}: the PROP column is not what "
                               "the headline path scored")
        for h in heads.heads:
            scores = np.full(len(seg.ts), np.nan, dtype=np.float32)
            scores[scored] = p[:, heads.classes.index(h)]
            out[h].append(ScoredSegment(seg.station, seg.ts[keep], scores[keep], seg.sweep[keep]))
    return out


def truth_views(
    study: cv._Study, slots: list[SoundSlot], heads: Iterable[str]
) -> dict[str, pd.DataFrame]:
    """`cv._truth` of the slots in each head's `as_target` view, each day's tracks read once."""
    views = {h: as_target(study.passes, study.cfg, h) for h in heads}
    by_day: dict[date, set[str]] = {}
    for s in slots:
        for d in slot_days(s):
            by_day.setdefault(d, set()).add(s.station)
    parts: dict[str, list[pd.DataFrame]] = {h: [] for h in views}
    for day, stations in sorted(by_day.items()):  # as cv.truth_for_day, for every view
        lo, hi = day_start(day) - TRACK_LEAD_S, day_start(day) + DAY_S
        tracks, env = load_day_inputs(study.cfg, day, sorted(stations), study.delta)
        for h, (passes, vcfg) in views.items():
            near = passes[(passes["end_ts"] >= lo) & (passes["start_ts"] < hi)]
            parts[h] += [truth_passes(near, tracks, vcfg.stations[st], temp_c, delta_s, vcfg)
                         for st, (temp_c, delta_s) in env.items()]
    # as cv._truth: a pass over midnight keeps its later copy
    return {h: cv._concat_truth(p).drop_duplicates(["station", "pass_id"], keep="last",
                                                   ignore_index=True) for h, p in parts.items()}


def match_confusion(matched: pd.DataFrame, truth: pd.DataFrame, head: str) -> dict[str, int]:
    """Counts of one head's matched rows (MATCH_COLS) by the class of the pass each matched, in
    `head`'s view `truth` (classes swapped back), else by outcome (false_alarm, untracked)."""
    swap = {_PROP: head, head: _PROP}
    cls_of = {p: str(swap.get(c, c)) for p, c in zip(truth["pass_id"], truth["cls"], strict=True)}
    what = [o if o in _UNMATCHED else cls_of[p]
            for p, o in zip(matched["pass_id"], matched["outcome"], strict=True)]
    return {f"n_match_{k}": what.count(k) for k in (*map(str, _TYPED), *_UNMATCHED)}


def _save_scores(path: Path, segs: dict[str, list[ScoredSegment]]) -> None:
    first = next(iter(segs.values()))
    n = [len(s.ts) for s in first]

    def cat(arrays: list[np.ndarray], dtype: Any) -> np.ndarray:
        return np.concatenate(arrays) if arrays else np.zeros(0, dtype)

    pd.DataFrame({
        "seg": np.repeat(np.arange(len(first)), n),
        "station": np.repeat(np.array([s.station for s in first], dtype=object), n),
        "ts": cat([s.ts for s in first], np.int64),
        "sweep": cat([s.sweep for s in first], bool),
        **{h: cat([s.scores for s in ss], np.float32) for h, ss in segs.items()},
    }).to_parquet(path, index=False)


def load_scores(path: Path) -> dict[str, list[ScoredSegment]]:
    """The per-head segments a run cached at `path` ({split}_scores.parquet)."""
    df = pd.read_parquet(path)
    groups = [g for _, g in df.groupby("seg", sort=True)]
    return {
        h: [ScoredSegment(str(g["station"].iloc[0]), g["ts"].to_numpy(np.int64),
                          g[h].to_numpy(np.float32), g["sweep"].to_numpy(bool)) for g in groups]
        for h in df.columns if h not in _SEG_COLS
    }


def _fold(
    study: cv._Study, make: Callable[[Config], Any], k: int, cache: Path
) -> list[dict[str, Any]]:
    """One fold, as cv._run_folds with _fit_bundle (all stations, both seasons): its rows."""
    cfg = study.cfg
    prov = {"git_sha": git_sha(), "data_fp": data_fingerprint(cfg)}
    every = cv._all_stations(cfg)
    train_groups, val, test_group = fold_split(k, cfg.n_groups)
    maps = cv._fold_maps(study, train_groups, (every,))
    model = _Heads(make(cfg))
    train = cv._windows(study, train_groups, every, maps)
    model.model.fit(cv._with_time_reversed(train) if cfg.augment_time_reverse else train,
                    cv._windows(study, [val], every, maps))
    b = ModelBundle(model, "research", maps, math.nan, scoring_config(cfg), {})
    slots = {"val": cv.val_day_slots([val], cfg), "test": cv._test_slots(study, test_group, every)}
    segs = {split: score_heads(b, s, cfg) for split, s in slots.items()}
    truth = {split: truth_views(study, s, model.heads) for split, s in slots.items()}
    if data_fingerprint(cfg) != prov["data_fp"]:
        raise RuntimeError(f"fold {k}: labels, windows, inaudible.parquet or calibration.json "
                           "changed while it ran; rerun it on stable data")
    settings = getattr(model.model, "settings", {})
    prov["settings"] = json.dumps(settings, sort_keys=True)
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "provenance.json").write_text(
        json.dumps({"fold": k, **prov, "settings": settings}, indent=1, sort_keys=True))
    for split in slots:
        _save_scores(cache / f"{split}_scores.parquet", segs[split])
        for h, t in truth[split].items():
            t.to_parquet(cache / f"{split}_truth_{h}.parquet", index=False)
    n_pos = getattr(model.model, "n_train_pos", {})
    rows: dict[str, dict[str, Any]] = {}
    for h in model.heads:
        if n_pos.get(h, 1) == 0:
            log.warning("%s head fold %d: no training positives, so no metrics", h, k)
            continue
        th = threshold_for_far(segs["val"][h], truth["val"][h], cfg.max_fa_per_hour, cfg)
        test, t = segs["test"][h], truth["test"][h]
        matched = match_events([e for s in test for e in events_from_scores(s, th, cfg)], t,
                               test, cfg)
        row = summarize(matched, t, test, cfg, bands=True)
        log.info("%s head fold %d: recall_core %.3f, %.2f FA/h over %.1f h", h, k,
                 row["recall_core"], row["fa_per_hour"], row["scored_hours"])
        rows[h] = {"threshold": th, **row, **match_confusion(matched, t, h)}
    blank = dict.fromkeys(rows[_PROP], math.nan)  # PROP always trains: fit raises otherwise
    return [{"head": h, "fold": str(k), **rows.get(h, blank), **prov} for h in model.heads]


def _table(path: Path, new: list[dict[str, Any]]) -> pd.DataFrame:
    """Fold rows of the table at `path` (if any) with `new` replacing the same (head, fold), then
    per head cv.cv_table's mean, std and pooled rows (all NaN for a head never trained);
    written to `path`. Raises ValueError rather than merge rows of different provenance."""
    old: list[dict[str, Any]] = []
    if path.exists():
        df = pd.read_csv(path, dtype=dict.fromkeys(("fold", *_PROV_COLS), str))
        old = df[df["fold"].str.isdigit()].to_dict("records")
    by_key = {(r["head"], r["fold"]): r for r in [*old, *new]}
    provs = {tuple(r.get(c) for c in _PROV_COLS) for r in by_key.values()}
    if len(provs) > 1:
        raise ValueError(f"{path}: refusing to merge fold rows of different code, data or "
                         f"settings {sorted(map(str, provs))}; move it away or rerun every fold")
    heads = sorted({h for h, _ in by_key}, key=lambda h: _TYPED.index(h))
    parts = []
    for h in heads:
        rows = [{c: v for c, v in by_key[(h, f)].items() if c not in ("head", *_PROV_COLS)}
                for f in sorted((f for g, f in by_key if g == h), key=int)]
        trained = any(not math.isnan(r["threshold"]) for r in rows)
        parts.append((cv.cv_table(rows) if trained else pd.DataFrame(
            [*rows, *({"fold": s} for s in ("mean", "std", "pooled"))])).assign(head=h))
    table = pd.concat(parts, ignore_index=True).assign(**dict(zip(_PROV_COLS, provs.pop(),
                                                                   strict=True)))
    return cv._save_csv(table[["head", *table.columns.drop("head")]], path)


def run_experiment(
    name: str, make: Callable[[Config], Any], cfg: Config, folds: Iterable[int] | None = None
) -> pd.DataFrame:
    """Every fold in `folds` (all by default) of the model `make(cfg)` -> the table written to
    results/research/{name}.csv, which keeps rows of folds this call does not run. The table is
    rewritten after every fold, so a crash keeps the folds done."""
    study = cv._Study.load(cfg)
    out = cfg.results_dir() / "research"
    rows: list[dict[str, Any]] = []
    table = pd.DataFrame()
    for k in range(cfg.n_groups) if folds is None else folds:
        rows += _fold(study, make, k, out / name / f"fold{k}")
        table = _table(out / f"{name}.csv", rows)
    return table


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m acras.research.run", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    p.add_argument("--folds", type=lambda s: [int(f) for f in s.split(",")], action="extend",
                   default=None, help="fold numbers, comma list or repeated (default: all)")
    p.add_argument("--seed", type=int, default=CFG.seed,
                   help="cfg.seed: the CNN's init and shuffle (BaselineModel keeps CFG's)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = dataclasses.replace(CFG, seed=args.seed)
    name = (args.exp + ("" if args.seed == CFG.seed else f"_seed{args.seed}")
            + cv.run_suffix(cfg))
    run_experiment(name, EXPERIMENTS[args.exp], cfg, args.folds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
