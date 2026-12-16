"""Hard-negative mining (spec docs/v1_design/hard_negatives_design.md, 5.1-5.3).

A round-1 model scores the whole val days of a fold's training groups; the negative windows it
scores highest become extra training negatives for round 2. A candidate window ends on the
train_stride_s grid, is valid (R30), has only NONE and OTHER labels, no second the fold's sweep
mask flags and no second shared with a stored training window of its station. Pool "jet" keeps
the candidates whose sound follows a tracked JET or HELI on at least half their seconds
(calibration's per-second agreement rule), pool "all" keeps every one.

cv imports this module, so `_Study` is imported for type checking only.
"""

import bisect
import logging
from datetime import date, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from acras_v1.aircraft_types import AircraftClass
from acras_v1.background import Features1s, preprocess
from acras_v1.calibrate import _merged, agreement_mask, measured_direction
from acras_v1.config import Config, season_of
from acras_v1.dataset import (
    WindowArrays,
    WindowSet,
    _day_labels,
    _day_windows,
    _valid_ends,
    _whole_none,
    concat_windows,
    day_of,
    empty_windows_like,
    week_groups,
)
from acras_v1.download import assert_not_eval, load_sound
from acras_v1.evaluate import ScoredSegment
from acras_v1.geometry import apparent_geometry
from acras_v1.labels import (
    DAY_S,
    Label,
    classes_from_passes,
    day_start,
    load_day_inputs,
)
from acras_v1.sound import SoundBlock

if TYPE_CHECKING:
    from acras_v1.models.cv import _Study

log = logging.getLogger(__name__)

POOLS = ("jet", "all")
_JET_CLASSES = (AircraftClass.JET, AircraftClass.HELI)


def select_hard(ends: np.ndarray, scores: np.ndarray, quota: int, window_s: int) -> np.ndarray:
    """Up to `quota` of `ends`, highest score first, each at least `window_s` s from every end
    already taken (their windows share no second); sorted int64."""
    taken: list[int] = []
    for i in np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable"):
        if len(taken) >= quota:
            break
        e = int(ends[i])
        k = bisect.bisect_left(taken, e)
        if all(abs(e - taken[j]) >= window_s for j in (k - 1, k) if 0 <= j < len(taken)):
            taken.insert(k, e)
    return np.array(taken, dtype=np.int64)


def _none_within(sorted_ts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """True where no value of `sorted_ts` lies in [lo, hi]."""
    return np.searchsorted(sorted_ts, hi, "right") == np.searchsorted(sorted_ts, lo, "left")


def candidate_ends(
    labels: pd.DataFrame, f: Features1s, sweep_ts: np.ndarray, stored: np.ndarray, cfg: Config
) -> np.ndarray:
    """Minable window ends of one station-day: on the train_stride_s grid, valid (R30), all
    window_s labels NONE or OTHER, no second in `sweep_ts`, and no second shared with the stored
    training window of the station ending at any of `stored`."""
    W = cfg.window_s
    t = labels["ts"].to_numpy(dtype=np.int64)
    lab = labels["label"].to_numpy()
    _, ok = _valid_ends(f, t, W)
    negative = np.where(lab == Label.OTHER, Label.NONE, lab)  # OTHER windows are minable too
    e = t[ok & (t % cfg.train_stride_s == 0) & _whole_none(t, negative, W)]
    sweep = np.sort(np.asarray(sweep_ts, dtype=np.int64))
    stored = np.sort(np.asarray(stored, dtype=np.int64))
    return e[_none_within(sweep, e - (W - 1), e) & _none_within(stored, e - (W - 1), e + (W - 1))]


def jet_agreeing(
    ends: np.ndarray, app: pd.DataFrame, meas: pd.DataFrame, cfg: Config
) -> np.ndarray:
    """Per end: one JET or HELI of `app` (apparent geometry) agrees with the measured direction
    `meas` (`agreement_mask`) on at least half the seconds of the window ending there."""
    ends = np.asarray(ends, dtype=np.int64)
    W = cfg.window_s
    out = np.zeros(len(ends), dtype=bool)
    for _, rows in app[app["cls"].isin(_JET_CLASSES)].groupby("icao24", sort=True):
        m = _merged(rows, meas)
        agree = np.sort(m["ts_sound"].to_numpy(dtype=np.int64)[agreement_mask(m, cfg)])
        n = np.searchsorted(agree, ends, "right") - np.searchsorted(agree, ends - (W - 1), "left")
        out |= n >= W / 2
    return out


def _day_block(cfg: Config, station: str, day: date) -> SoundBlock:
    """The station-day's sound with a hum_window_s lead-in, as `cv.score_slots` reads it."""
    start = day_start(day)
    assert_not_eval([start - cfg.hum_window_s, start + DAY_S - 1], cfg)
    return load_sound(cfg, station, start - cfg.hum_window_s, start + DAY_S)


def _apparent(study: "_Study", cfg: Config, station: str, day: date) -> pd.DataFrame:
    """Apparent geometry of the day's tracks at the station, classed by its passes (as labels)."""
    tracks, env = load_day_inputs(cfg, day, [station], study.delta)
    temp_c, delta_s = env[station]
    trk = classes_from_passes(tracks, study.passes, station)
    return apparent_geometry(trk, cfg.stations[station], temp_c, delta_s)


def _day_candidates(
    seg: ScoredSegment, day: date, stored: np.ndarray, study: "_Study", cfg: Config
) -> tuple[np.ndarray, np.ndarray]:
    """(candidate ends, their round-1 scores) of the segment's station on `day`."""
    labels = _day_labels(cfg, seg.station, day)
    if labels is None:
        return np.zeros(0, np.int64), np.zeros(0, np.float32)
    block = _day_block(cfg, seg.station, day)
    ends = candidate_ends(labels, preprocess(block, cfg), seg.ts[seg.sweep], stored, cfg)
    if cfg.hard_neg_pool == "jet" and len(ends):
        app = _apparent(study, cfg, seg.station, day)
        ends = ends[jet_agreeing(ends, app, measured_direction(block), cfg)]
    scores = pd.Series(seg.scores, index=seg.ts).reindex(ends).to_numpy()  # NaN: not scored
    keep = np.isfinite(scores)
    return ends[keep], scores[keep]


def _cut(cfg: Config, station: str, ends: np.ndarray) -> list[WindowSet]:
    """The windows ending at `ends`, cut again from the sound of the days holding them."""
    groups, out = week_groups(cfg), []
    for d in np.unique(ends // DAY_S):
        day = day_of(int(d) * DAY_S)
        labels = _day_labels(cfg, station, day)
        if labels is None:
            continue
        f = preprocess(_day_block(cfg, station, day), cfg)
        chunk = _day_windows(f, labels, ends[ends // DAY_S == d], cfg)
        if chunk is None:
            continue
        n, week = len(chunk["ts"]), (day - timedelta(days=day.weekday())).isoformat()
        out.append(WindowSet(
            x=WindowArrays(chunk["spec"], chunk["az"], chunk["el"],
                           np.zeros((n, cfg.window_s), np.float32)),
            y=np.zeros(n, np.int8), label=chunk["label"], station=np.full(n, station),
            ts=chunk["ts"].astype(np.int64), week=np.full(n, week),
            group=np.full(n, groups[week], np.int8),
        ))
    return out


def _check_training_days(segs: list[ScoredSegment], train: WindowSet, cfg: Config) -> None:
    """Raise ValueError if a day of `segs` lies in a week group, or a season, that `train` holds
    no window of: mining never reads the fold's val or test group (anti-goal, spec 2)."""
    groups, kept = week_groups(cfg), set(train.group.tolist())
    seasons = {season_of(int(d) * DAY_S) for d in np.unique(train.ts // DAY_S)}
    for d in sorted({int(d) for s in segs for d in np.unique(s.ts // DAY_S)}):
        day = day_of(d * DAY_S)
        group = groups.get((day - timedelta(days=day.weekday())).isoformat())
        if group not in kept or season_of(d * DAY_S) not in seasons:
            raise ValueError(f"refusing to mine {day} (group {group}, {season_of(d * DAY_S)}): "
                             "no training windows of its group and season")


def mine_hard_negatives(
    segs: list[ScoredSegment], train: WindowSet, study: "_Study", cfg: Config
) -> tuple[WindowSet, dict[str, Any]]:
    """Hard negatives from `segs`, round 1's scores of the fold's training groups' val days
    (`cv.score_slots(round1, cv.val_day_slots(train_groups, cfg), cfg)`).

    Two passes bound memory: the first keeps each station-day's candidates (pool "jet": the
    `jet_agreeing` ones) with their scores; the second selects per station (`select_hard`, quota
    round(hard_neg_ratio x the station's PROP windows in `train`, before time reversal)), checks
    every selected end with `assert_not_eval` (R41) and cuts the windows again from the days
    holding them. Mined windows get y 0, their end second's label (NONE or OTHER), the week and
    group of their day and nd zeros. Returns them and {"pool", "ratio", "n_mined": {station: n},
    "labels": {station: {"NONE": n, "OTHER": n}}}; a station whose quota is 0 is never read and
    mines 0. Raises ValueError for an unknown pool or for a segment day in a week group or season
    with no window in `train` (`_check_training_days`).
    """
    if cfg.hard_neg_pool not in POOLS:
        raise ValueError(f"hard_neg_pool must be one of {POOLS}, got {cfg.hard_neg_pool!r}")
    _check_training_days(segs, train, cfg)
    quota = {st: round(cfg.hard_neg_ratio * int((train.y[train.station == st] == 1).sum()))
             for st in sorted({s.station for s in segs})}
    none = (np.zeros(0, np.int64), np.zeros(0, np.float32))
    found: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {st: [none] for st in quota}
    for seg in segs:
        if quota[seg.station] == 0:
            continue  # nothing to select: skip its sound and tracks
        stored = train.ts[train.station == seg.station]
        for d in np.unique(seg.ts // DAY_S):
            found[seg.station].append(
                _day_candidates(seg, day_of(int(d) * DAY_S), stored, study, cfg))
    parts: list[WindowSet] = []
    info: dict[str, Any] = {"pool": cfg.hard_neg_pool, "ratio": cfg.hard_neg_ratio,
                            "n_mined": {}, "labels": {}}
    for st, cands in found.items():
        ends = np.concatenate([c[0] for c in cands])
        scores = np.concatenate([c[1] for c in cands])
        picked = select_hard(ends, scores, quota[st], cfg.window_s)
        assert_not_eval(picked, cfg)
        mined = _cut(cfg, st, picked)
        label = np.concatenate([m.label for m in mined]) if mined else np.zeros(0, np.int8)
        info["n_mined"][st] = len(label)
        info["labels"][st] = {k.name: int((label == k).sum()) for k in (Label.NONE, Label.OTHER)}
        log.info("hard negatives %s (%s pool): %d candidates, quota %d, mined %d",
                 st, cfg.hard_neg_pool, len(ends), quota[st], len(label))
        parts += mined
    return concat_windows([empty_windows_like(train), *parts]), info
