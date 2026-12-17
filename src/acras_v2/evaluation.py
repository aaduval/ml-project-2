"""Evaluation of a detector against the label tables (see report/6_results_guide.md#terms, sections "Frame labels" and
"Evaluation").

Detections (station, t, probability) are joined to the label table on (station, t). Frames without a detection row
are not scored; `coverage` says how many were scored.

- Average precision: over positive and negative frames, don't-care frames excluded.
- Alarm at θ (`AlarmRule`, the rule COMMON unless another is given): seconds with probability >= θ, those at most 5 s
  apart joined, alarms under 3 s dropped (R85, R86: the common rule of the two approaches).
- Detected passage at θ: an alarm touches the passage, with 10 s of tolerance on each side. A passage without any
  detection row is unscorable and left out of the denominator.
- False alarm at θ: an alarm made only of negative frames more than `tolerance_s` (30 s) away from any positive or
  don't-care frame. Negative frames closer than that are ignored: they neither make nor extend a false alarm. So a
  detector that stays on between two passages is counted (R71).
- False alarms per day: false alarms / station-days, the station-days being the distinct (station, UTC date) of the
  labels passed in.
- Operating threshold: given by the caller, or else where the false alarms per day first exceed the target when θ is
  lowered from 1 (see `evaluate_tables`). All "at threshold" numbers use it. Test days need a given threshold, chosen on
  validation days: picking it on the test days would be leakage.

Everything is vectorized over frames; only the thresholds are looped over.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from acras_v2.config import CONFIGS, EXCLUDED_STATION_DAYS, LABELS, SECONDS_PER_DAY
from acras_v2.schema import DETECTION_COLUMNS, DONT_CARE, NEGATIVE, POSITIVE

SPLIT_FILE = CONFIGS / "splits.json"
ALL_STATIONS = "all"  # station name of the overall rows of the curve
UNKNOWN_CONDITION = "unknown"  # condition of days missing from day_conditions
DEFAULT_DISTANCE_EDGES_M = tuple(float(d) for d in range(0, 10_001, 1_000))
TOLERANCE_S = 30  # negative frames this close to a positive or don't-care frame make no false alarm
# False alarms per station-day. Not higher: a detector that is always on makes about 28 per day (one per gap between
# passages and don't-care zones) while detecting every passage.
OPERATING_POINTS = (1.0, 2.0, 5.0, 10.0, 20.0)


@dataclass(frozen=True)
class AlarmRule:
    """How seconds above the threshold are grouped into alarms. The rule is the same for the alarms that count as false
    and for the alarms that detect a passage."""

    merge_s: int = 0  # alarms with at most this many seconds between them are one alarm
    min_s: int = 1  # shorter alarms (first to last second, after merging) are dropped
    reach_s: int = 0  # an alarm this close to a passage still detects it


EVERY_RUN = AlarmRule()  # each run of consecutive seconds is an alarm (first rule, experiments 1 to 13)
MERGED = AlarmRule(merge_s=5)  # R84
MERGED_MIN_3 = AlarmRule(merge_s=5, min_s=3)  # the grouping of the first approach
COMMON = AlarmRule(merge_s=5, min_s=3, reach_s=10)  # the common rule, behind every score (R85, R86)

_LABEL_NEEDED = ("station", "t", "label", "prop_dist_m", "any_dist_m", "jet_dist_m", "heli_dist_m")
_PASSAGE_NEEDED = ("station", "start_t", "end_t")
_PASSAGE_KEPT = ("icao24", "type_designator", "start_t", "duration_s", "min_dist_m", "elev_closest_deg")
_KEY_STRIDE = 10**10  # (station code, t) -> one int64 key; larger than any UNIX second before 2286
_DAY_STRIDE = 10**6  # (station code, day number) -> one int64 key
_SCALARS = (
    "average_precision",
    "operating_threshold",
    "target_false_alarms_per_day",
    "passage_recall",
    "frame_recall",
    "false_alarms_per_day",
    "negative_seconds_above_per_day",
    "coverage",
    "n_passages",
    "n_unscorable_passages",
    "n_false_alarms",
    "n_station_days",
    "station_days_heard",
    "n_frames",
)


@dataclass
class EvaluationResult:
    """Scores of one set of detections. "At θ" means at the operating threshold.

    curve: station, threshold, pct_passages_detected (0 to 100), false_alarms_per_day; one row per threshold for
        each station and for station "all".
    recall_vs_distance: bin, dist_lo_m, dist_hi_m, n_frames, recall (share of frames >= θ), over scored frames with
        a finite prop_dist_m, any label.
    by_station, by_condition: one row per group with n_days, n_frames, n_passages, average_precision, frame_recall,
        passage_recall, n_false_alarms, false_alarms_per_day. by_condition is None without day_conditions.
    by_passage_group: group_by, group, n_passages, passage_recall: scorable passages split by "engine", and by
        "aircraft" (seen / unseen) when known_aircraft is given.
    operating_points: false_alarms_per_day (target), threshold, passage_recall, negative_seconds_above_per_day, over
        all stations. Its thresholds are picked on the scored data, so on test days it only describes the curve.
    top_false_alarms: station, start_t, end_t, duration_s, max_probability, min_any_dist_m, min_jet_dist_m,
        min_heli_dist_m; highest max_probability first.
    """

    average_precision: float
    operating_threshold: float
    target_false_alarms_per_day: float
    passage_recall: float  # detected passages / scorable passages, at θ
    frame_recall: float  # scored positive frames >= θ / scored positive frames
    false_alarms_per_day: float  # at θ, all stations
    # Scored negative frames >= θ per station-day, tolerance included. A run counts as one false alarm whatever its
    # length; this number shows how long the detector is wrongly on.
    negative_seconds_above_per_day: float
    coverage: float  # scored non-don't-care frames / labelled non-don't-care frames
    n_passages: int  # scorable passages
    n_unscorable_passages: int  # passages without any detection row
    n_false_alarms: int  # at θ, all stations
    n_station_days: int  # labelled station-days
    station_days_heard: float  # the same, each counted by its share of seconds with a detection: divides false alarms
    n_frames: int  # scored frames, any label
    curve: pd.DataFrame
    recall_vs_distance: pd.DataFrame
    by_station: pd.DataFrame
    by_condition: pd.DataFrame | None
    by_passage_group: pd.DataFrame
    operating_points: pd.DataFrame
    top_false_alarms: pd.DataFrame

    def summary(self) -> dict[str, float | int]:
        """The scalar numbers, for a results file."""
        return {name: getattr(self, name) for name in _SCALARS}


def load_labels(
    days: Iterable[date | str], stations: Iterable[str] | None = None, labels_dir: Path | str = LABELS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label tables and passage tables of the given UTC days, concatenated.

    stations defaults to every subfolder of labels_dir. A station-day whose label table or passage table is missing
    is skipped with a warning; one with a sensor fault (config.EXCLUDED_STATION_DAYS) is skipped silently.
    """
    labels_dir = Path(labels_dir)
    day_list = sorted({_as_date(d) for d in days})
    if stations is None:
        stations = sorted(p.name for p in labels_dir.iterdir() if p.is_dir())
    label_parts, passage_parts, missing = [], [], []
    for station in stations:
        for d in day_list:
            if (station, d.isoformat()) in EXCLUDED_STATION_DAYS:
                continue
            label_path = labels_dir / station / f"{d.isoformat()}.parquet"
            passage_path = labels_dir / station / f"{d.isoformat()}_passages.parquet"
            if not (label_path.exists() and passage_path.exists()):
                missing.append(f"{station} {d.isoformat()}")
                continue
            table = pd.read_parquet(label_path)
            if len(table) != SECONDS_PER_DAY:
                # False alarms per day are per day heard: the seconds scored over the labelled seconds of the day
                raise ValueError(f"{label_path}: {len(table)} labelled seconds; a label table covers the whole day")
            label_parts.append(table)
            passage_parts.append(pd.read_parquet(passage_path))
    if missing:
        warnings.warn(f"no label tables for {len(missing)} station-days: {', '.join(missing)}", stacklevel=2)
    if not label_parts:
        raise FileNotFoundError(f"no label tables found in {labels_dir} for the given days")
    return _concat(label_parts), _concat(passage_parts)


def evaluate(
    detections: pd.DataFrame,
    days: Iterable[date | str],
    *,
    stations: Iterable[str] | None = None,
    labels_dir: Path | str = LABELS,
    **kwargs,
) -> EvaluationResult:
    """Score detections on the given UTC days: `load_labels` then `evaluate_tables` (kwargs go to the latter).

    Days of the test split are refused without a `threshold`.
    """
    days = [_as_date(d) for d in days]
    if kwargs.get("threshold") is None:
        test = {d.isoformat() for d in days} & set(json.loads(SPLIT_FILE.read_text(encoding="utf-8"))["test"])
        if test:
            raise ValueError(f"test days need a fixed threshold, chosen on validation days: {sorted(test)}")
    labels, passages = load_labels(days, stations=stations, labels_dir=labels_dir)
    return evaluate_tables(detections, labels, passages, **kwargs)


def aircraft_of(days: Iterable[date | str], labels_dir: Path | str = LABELS) -> set[str]:
    """Addresses of the aircraft with a passage on the given days: `known_aircraft` for the seen / unseen split."""
    return set(load_labels(days, labels_dir=labels_dir)[1]["icao24"])


def evaluate_tables(
    detections: pd.DataFrame,
    labels: pd.DataFrame,
    passages: pd.DataFrame,
    *,
    threshold: float | None = None,
    target_false_alarms_per_day: float = 1.0,
    tolerance_s: int = TOLERANCE_S,
    known_aircraft: Iterable[str] | None = None,
    day_conditions: Mapping[str | date, str] | None = None,
    distance_edges_m: Iterable[float] = DEFAULT_DISTANCE_EDGES_M,
    n_thresholds: int = 101,
    top_k: int = 50,
    rule: AlarmRule = COMMON,
) -> EvaluationResult:
    """Score a detections table against label and passage tables (formats in schema.py). No file IO.

    Thresholds: the quantiles of the probabilities of the scored positive and negative frames at n_thresholds
    levels, plus 0 and 1. The levels are spaced geometrically in the share of frames above the threshold (from all
    frames down to one frame), so that the rare high thresholds where a few false alarms per day sit are resolved.
    Don't-care frames are left out so that they change no threshold.

    rule: how seconds above a threshold are grouped into alarms, for the false alarms and for the passages.

    Operating threshold: `threshold` if given (target_false_alarms_per_day is then ignored). Otherwise the smallest
    threshold such that it and every higher threshold give at most target_false_alarms_per_day. The false alarm count
    is not monotone: lowering θ also merges neighbouring runs. If even the highest threshold exceeds the target, the
    highest threshold is used with a warning.

    known_aircraft: addresses (icao24) of the aircraft seen in training, to score seen and unseen aircraft apart.

    day_conditions maps a UTC day ("YYYY-MM-DD") to a condition name such as "rain"; days missing from it go to
    the condition "unknown". Passages and false alarms count for the day they start in.
    """
    if n_thresholds < 2:
        raise ValueError("n_thresholds must be at least 2")
    edges = np.asarray(list(distance_edges_m), dtype=np.float64)
    if edges.size < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("distance_edges_m must be at least two increasing values")
    _require(detections, DETECTION_COLUMNS, "detections")
    _require(labels, _LABEL_NEEDED, "labels")
    _require(passages, _PASSAGE_NEEDED, "passages")
    if labels.empty:
        raise ValueError("labels is empty")

    fr = _join(detections, labels, tolerance_s)
    n_st = len(fr.stations)
    pos_neg = fr.label != DONT_CARE  # frames that count for average precision, thresholds and coverage

    # Station-days of the labels (sorted keys, so distinct values are where the key changes)
    sd = (fr.label_keys // _KEY_STRIDE) * _DAY_STRIDE + (fr.label_keys % _KEY_STRIDE) // SECONDS_PER_DAY
    sd = sd[np.concatenate([[True], sd[1:] != sd[:-1]])]
    sd_code, sd_day = sd // _DAY_STRIDE, sd % _DAY_STRIDE
    heard = _heard_share(fr, sd)
    days_per_station = np.bincount(sd_code, weights=heard, minlength=n_st)
    n_station_days, n_heard = int(sd.size), float(heard.sum())

    # Passages: the highest threshold that detects them, once for all thresholds
    thresholds = _thresholds(fr.prob[pos_neg], n_thresholds)
    p_scorable, p_max = _passage_levels(fr, passages, thresholds, rule)
    p_code = _codes(passages["station"], fr.stations)[p_scorable]
    p_day = passages["start_t"].to_numpy(np.int64)[p_scorable] // SECONDS_PER_DAY
    p_max = p_max[p_scorable]

    # Curve: passages detected and false alarms for every threshold
    fa_counts = np.zeros((thresholds.size, n_st), dtype=np.int64)
    for i, th in enumerate(thresholds):
        s, _ = _alarms((fr.prob >= th) & fr.clear, fr.key, rule)
        fa_counts[i] = np.bincount(fr.code[s], minlength=n_st)
    fa_per_day_all = fa_counts.sum(axis=1) / n_heard
    curve = _curve(fr.stations, thresholds, fa_counts, days_per_station, p_code, p_max)

    # Operating threshold
    if threshold is not None:
        theta = float(threshold)
    else:
        k = _operating_index(fa_per_day_all, target_false_alarms_per_day)
        if k == thresholds.size:
            k -= 1
            warnings.warn(
                f"no threshold reaches {target_false_alarms_per_day} false alarms per day; "
                f"using the highest one ({thresholds[k]:.6g}, {fa_per_day_all[k]:.3g} false alarms per day)",
                stacklevel=2,
            )
        theta = float(thresholds[k])

    # Numbers at the operating threshold
    above = fr.prob >= theta
    fa_s, fa_e = _alarms(above & fr.clear, fr.key, rule)
    p_detected = _passage_levels(fr, passages, np.array([theta]), rule)[1][p_scorable] >= theta
    positive = fr.label == POSITIVE

    station_groups = (fr.code, p_code, fr.code[fa_s], sd_code)
    by_station = _group_table("station", fr.stations, station_groups, fr, above, p_detected, heard)
    by_condition = None
    if day_conditions is not None:
        names, day_ids = _condition_groups(day_conditions, sd_day)
        frame_day = fr.t // SECONDS_PER_DAY
        groups = (day_ids(frame_day), day_ids(p_day), day_ids(fr.t[fa_s] // SECONDS_PER_DAY), day_ids(sd_day))
        by_condition = _group_table("condition", names, groups, fr, above, p_detected, heard)
        by_condition = by_condition[by_condition["n_days"] > 0].reset_index(drop=True)

    n_labelled = int(np.sum(labels["label"].to_numpy() != DONT_CARE))
    return EvaluationResult(
        average_precision=_average_precision(fr.label, fr.prob),
        operating_threshold=theta,
        target_false_alarms_per_day=float("nan") if threshold is not None else float(target_false_alarms_per_day),
        passage_recall=_mean(p_detected),
        frame_recall=_mean(above[positive]),
        false_alarms_per_day=float(fa_s.size / n_heard),
        negative_seconds_above_per_day=float(np.sum(above & (fr.label == NEGATIVE)) / n_heard),
        coverage=float(pos_neg.sum() / n_labelled) if n_labelled else float("nan"),
        n_passages=int(p_max.size),
        n_unscorable_passages=int(np.sum(~p_scorable)),
        n_false_alarms=int(fa_s.size),
        n_station_days=n_station_days,
        station_days_heard=n_heard,
        n_frames=int(fr.t.size),
        curve=curve,
        recall_vs_distance=_recall_vs_distance(fr.prop_dist, above, edges),
        by_station=by_station,
        by_condition=by_condition,
        by_passage_group=_by_passage_group(passages[p_scorable], p_detected, known_aircraft),
        operating_points=_operating_points(thresholds, fa_per_day_all, p_max, fr, n_heard),
        top_false_alarms=_top_false_alarms(fr, fa_s, fa_e, top_k),
    )


@dataclass
class _Frames:
    """Scored frames (labelled frames with a detection row), sorted by (station, t)."""

    stations: list[str]  # station code i -> name
    code: np.ndarray  # int64 station code
    t: np.ndarray  # int64
    key: np.ndarray  # code * _KEY_STRIDE + t, strictly increasing
    label: np.ndarray  # int8
    clear: np.ndarray  # bool: negative and more than the tolerance away from any positive or don't-care frame
    prob: np.ndarray  # float64
    prop_dist: np.ndarray
    any_dist: np.ndarray
    jet_dist: np.ndarray
    heli_dist: np.ndarray
    label_keys: np.ndarray  # sorted keys of every labelled frame, scored or not


def _heard_share(fr: _Frames, sd: np.ndarray) -> np.ndarray:
    """For each station-day key of sd (sorted), the share of its labelled seconds that have a detection. A station-day
    whose sound is half missing, or with only 6 hours downloaded, counts as half or a quarter of a day: false alarms per
    day are per day of listening. Label tables on disk always cover the whole day (`load_labels` checks it), so on real
    days this is the share of the 86,400 seconds; a hand-made table in the tests stands for a whole day."""
    labelled = (fr.label_keys // _KEY_STRIDE) * _DAY_STRIDE + (fr.label_keys % _KEY_STRIDE) // SECONDS_PER_DAY
    scored = fr.code * _DAY_STRIDE + fr.t // SECONDS_PER_DAY
    n_lab = np.bincount(np.searchsorted(sd, labelled), minlength=sd.size)
    n_det = np.bincount(np.searchsorted(sd, scored), minlength=sd.size)
    return n_det / np.maximum(n_lab, 1)


def _join(detections: pd.DataFrame, labels: pd.DataFrame, tolerance_s: int) -> _Frames:
    """Inner join of detections and labels on (station, t), by sorted int64 keys. Rows with NaN probability count
    as missing; detections of unlabelled frames are ignored."""
    lab_code, uniques = pd.factorize(labels["station"], sort=True)
    stations = [str(s) for s in uniques]
    lab_key = lab_code.astype(np.int64) * _KEY_STRIDE + labels["t"].to_numpy(np.int64)
    order = None
    if np.any(lab_key[1:] <= lab_key[:-1]):
        order = np.argsort(lab_key, kind="stable")
        lab_key = lab_key[order]
        if np.any(lab_key[1:] == lab_key[:-1]):
            raise ValueError("labels have duplicate (station, t) rows")

    det_code = _codes(detections["station"], stations)
    det_prob = detections["probability"].to_numpy(np.float64, na_value=np.nan)
    keep = (det_code >= 0) & ~np.isnan(det_prob)
    det_key = det_code[keep] * _KEY_STRIDE + detections["t"].to_numpy(np.int64)[keep]
    det_prob = det_prob[keep]
    pos = np.minimum(np.searchsorted(lab_key, det_key), lab_key.size - 1)
    hit = lab_key[pos] == det_key
    pos, det_prob = pos[hit], det_prob[hit]
    if pos.size == 0:
        raise ValueError("no detection matches a labelled frame")
    o = np.argsort(pos, kind="stable")
    pos, det_prob = pos[o], det_prob[o]
    if np.any(pos[1:] == pos[:-1]):
        raise ValueError("detections have duplicate (station, t) rows")

    src = pos if order is None else order[pos]  # rows of the labels table

    def col(name: str) -> np.ndarray:
        return labels[name].to_numpy()[src].astype(np.float64)

    key = lab_key[pos]
    # Distance to the nearest positive or don't-care frame of the label table, scored or not. Stations are a large
    # stride apart in the keys, so they never mix.
    lab = labels["label"].to_numpy()
    bad_key = lab_key[(lab if order is None else lab[order]) != NEGATIVE]
    padded = np.concatenate([[-_KEY_STRIDE], bad_key, [np.iinfo(np.int64).max]])
    nxt = np.searchsorted(padded, key, side="left")
    clear = (padded[nxt] - key > tolerance_s) & (key - padded[nxt - 1] > tolerance_s)
    return _Frames(
        stations=stations,
        code=key // _KEY_STRIDE,
        t=key % _KEY_STRIDE,
        key=key,
        label=labels["label"].to_numpy()[src].astype(np.int8),
        clear=clear,
        prob=det_prob,
        prop_dist=col("prop_dist_m"),
        any_dist=col("any_dist_m"),
        jet_dist=col("jet_dist_m"),
        heli_dist=col("heli_dist_m"),
        label_keys=lab_key,
    )


def _alarms(above: np.ndarray, key: np.ndarray, rule: AlarmRule) -> tuple[np.ndarray, np.ndarray]:
    """First and last index (inclusive) of every alarm of the rule. Stations are a large stride apart in the
    keys, so an alarm never joins two stations."""
    idx = np.flatnonzero(above)
    if idx.size == 0:
        return idx, idx
    cut = np.flatnonzero(np.diff(key[idx]) - 1 > rule.merge_s)
    start, end = idx[np.r_[0, cut + 1]], idx[np.r_[cut, idx.size - 1]]
    long = key[end] - key[start] + 1 >= rule.min_s
    return start[long], end[long]


def _detecting_threshold(
    prob: np.ndarray, key: np.ndarray, thresholds: np.ndarray, first: np.ndarray, last: np.ndarray, rule: AlarmRule
) -> np.ndarray:
    """For each passage (first and last key), the highest of the thresholds at which an alarm of the rule overlaps it;
    -inf if none does. Lowering the threshold only makes alarms longer, so every lower threshold detects it too."""
    out = np.full(first.size, -np.inf)
    for th in thresholds:  # increasing: the last one that detects the passage is kept
        s, e = _alarms(prob >= th, key, rule)
        if s.size == 0:
            continue
        i = np.searchsorted(key[s], last, side="right") - 1  # last alarm starting before the passage ends
        hit = (i >= 0) & (key[e[np.maximum(i, 0)]] >= first)
        out[hit] = th
    return out


def _passage_levels(
    fr: _Frames, passages: pd.DataFrame, thresholds: np.ndarray, rule: AlarmRule
) -> tuple[np.ndarray, np.ndarray]:
    """For each passage: whether it can be scored (at least one second has a detection), and its level: every threshold
    up to this level detects it. With EVERY_RUN, the highest probability of its seconds."""
    code = _codes(passages["station"], fr.stations)
    first = code * _KEY_STRIDE + passages["start_t"].to_numpy(np.int64)
    last = code * _KEY_STRIDE + passages["end_t"].to_numpy(np.int64)
    lo = np.searchsorted(fr.key, first, side="left")
    hi = np.searchsorted(fr.key, last, side="right")
    scorable = (hi > lo) & (code >= 0)
    if rule.min_s <= 1 and not rule.reach_s:  # one second above the threshold inside the passage is enough
        return scorable, _interval_reduce(np.maximum, fr.prob, lo, hi, np.nan)
    return scorable, _detecting_threshold(fr.prob, fr.key, thresholds, first - rule.reach_s, last + rule.reach_s, rule)


def _interval_reduce(ufunc: np.ufunc, values: np.ndarray, lo: np.ndarray, hi: np.ndarray, fill: float) -> np.ndarray:
    """ufunc over values[lo:hi] for each interval (intervals may overlap); fill for empty ones."""
    out = np.full(lo.size, fill, dtype=np.float64)
    ok = hi > lo
    if ok.any():
        ext = np.append(values.astype(np.float64), fill)  # so that hi == len(values) is a valid index
        idx = np.empty(2 * int(ok.sum()), dtype=np.intp)
        idx[0::2], idx[1::2] = lo[ok], hi[ok]
        out[ok] = ufunc.reduceat(ext, idx)[0::2]
    return out


def _thresholds(prob: np.ndarray, n: int) -> np.ndarray:
    """Quantiles of prob, geometrically spaced in the share of frames above threshold, plus 0 and 1."""
    if prob.size == 0:
        return np.array([0.0, 1.0])
    levels = np.concatenate([1.0 - np.geomspace(1.0, 1.0 / prob.size, n - 1), [1.0]])
    return np.unique(np.concatenate([[0.0], np.quantile(prob, np.clip(levels, 0.0, 1.0)), [1.0]]))


def _operating_index(fa_per_day: np.ndarray, target: float) -> int:
    """Index of the smallest threshold such that it and all higher ones respect the target (the size if none does)."""
    over = np.flatnonzero(fa_per_day > target)
    return 0 if over.size == 0 else int(over[-1]) + 1


def _operating_points(
    thresholds: np.ndarray, fa_per_day: np.ndarray, p_max: np.ndarray, fr: _Frames, n_heard: float
) -> pd.DataFrame:
    rows = []
    negative = fr.label == NEGATIVE
    for target in OPERATING_POINTS:
        k = _operating_index(fa_per_day, target)
        th = recall = on = float("nan")
        if k < thresholds.size:
            th = float(thresholds[k])
            recall = _mean(p_max >= th)
            on = float(np.sum((fr.prob >= th) & negative) / n_heard)
        rows.append(
            {
                "false_alarms_per_day": target,
                "threshold": th,
                "passage_recall": recall,
                "negative_seconds_above_per_day": on,
            }
        )
    return pd.DataFrame(rows)


def _by_passage_group(
    passages: pd.DataFrame, detected: np.ndarray, known_aircraft: Iterable[str] | None
) -> pd.DataFrame:
    groups = {}
    if "engine" in passages:
        groups["engine"] = passages["engine"].fillna("unknown").to_numpy(dtype=object)
    if known_aircraft is not None:
        groups["aircraft"] = np.where(passages["icao24"].isin(set(known_aircraft)), "seen", "unseen").astype(object)
    rows = [
        {"group_by": by, "group": g, "n_passages": int((v == g).sum()), "passage_recall": _mean(detected[v == g])}
        for by, v in groups.items()
        for g in sorted(set(v))
    ]
    return pd.DataFrame(rows, columns=["group_by", "group", "n_passages", "passage_recall"])


def _curve(
    stations: list[str],
    thresholds: np.ndarray,
    fa_counts: np.ndarray,
    days_per_station: np.ndarray,
    p_code: np.ndarray,
    p_max: np.ndarray,
) -> pd.DataFrame:
    parts = []
    groups = [(name, p_code == i, fa_counts[:, i], days_per_station[i]) for i, name in enumerate(stations)]
    groups.append((ALL_STATIONS, np.ones(p_code.size, dtype=bool), fa_counts.sum(axis=1), days_per_station.sum()))
    for name, p_mask, fa, n_days in groups:
        maxp = np.sort(p_max[p_mask])
        n_detected = maxp.size - np.searchsorted(maxp, thresholds, side="left")
        pct = 100.0 * n_detected / maxp.size if maxp.size else np.full(thresholds.size, np.nan)
        parts.append(
            pd.DataFrame(
                {
                    "station": name,
                    "threshold": thresholds,
                    "pct_passages_detected": pct,
                    "false_alarms_per_day": fa / n_days if n_days else np.nan,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _group_table(
    name_col: str,
    names: list[str],
    groups: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    fr: _Frames,
    above: np.ndarray,
    p_detected: np.ndarray,
    heard: np.ndarray,
) -> pd.DataFrame:
    """Metrics per group. groups holds the group index of each frame, scorable passage, false alarm and
    station-day; heard is the share of each station-day with a detection."""
    frame_g, passage_g, fa_g, day_g = groups
    rows = []
    for g, name in enumerate(names):
        fm = frame_g == g
        label = fr.label[fm]
        detected = p_detected[passage_g == g]
        n_days = float(np.sum(heard[day_g == g]))
        n_fa = int(np.sum(fa_g == g))
        rows.append(
            {
                name_col: name,
                "n_days": n_days,
                "n_frames": int(fm.sum()),
                "n_passages": int(detected.size),
                "average_precision": _average_precision(label, fr.prob[fm]),
                "frame_recall": _mean(above[fm][label == POSITIVE]),
                "passage_recall": _mean(detected),
                "n_false_alarms": n_fa,
                "false_alarms_per_day": n_fa / n_days if n_days else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _condition_groups(
    day_conditions: Mapping[str | date, str], sd_day: np.ndarray
) -> tuple[list[str], Callable[[np.ndarray], np.ndarray]]:
    """Condition names and a function mapping day numbers (days since 1970-01-01) to condition indices."""
    epoch = date(1970, 1, 1)
    cond_of_day = {(_as_date(d) - epoch).days: str(c) for d, c in day_conditions.items()}
    names = sorted(set(cond_of_day.values()))
    if any(int(d) not in cond_of_day for d in np.unique(sd_day)):
        names.append(UNKNOWN_CONDITION)
    index = {name: i for i, name in enumerate(names)}

    def day_ids(day: np.ndarray) -> np.ndarray:
        u, inv = np.unique(day, return_inverse=True)
        ids = np.array([index.get(cond_of_day.get(int(d), UNKNOWN_CONDITION), -1) for d in u], dtype=np.int64)
        return ids[inv]

    return names, day_ids


def _recall_vs_distance(prop_dist: np.ndarray, above: np.ndarray, edges: np.ndarray) -> pd.DataFrame:
    n_bins = edges.size - 1
    b = np.searchsorted(edges, prop_dist, side="right") - 1  # bins are [lo, hi)
    ok = np.isfinite(prop_dist) & (b >= 0) & (b < n_bins)
    n = np.bincount(b[ok], minlength=n_bins)
    hits = np.bincount(b[ok], weights=above[ok], minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.where(n > 0, hits / n, np.nan)
    return pd.DataFrame(
        {
            "bin": [f"[{a:g}, {z:g})" for a, z in zip(edges[:-1], edges[1:], strict=True)],
            "dist_lo_m": edges[:-1],
            "dist_hi_m": edges[1:],
            "n_frames": n,
            "recall": recall,
        }
    )


def _top_false_alarms(fr: _Frames, fa_s: np.ndarray, fa_e: np.ndarray, top_k: int) -> pd.DataFrame:
    max_prob = _interval_reduce(np.maximum, fr.prob, fa_s, fa_e + 1, np.nan)
    order = np.lexsort((fr.t[fa_s], fr.code[fa_s], -max_prob))[:top_k]
    s, e = fa_s[order], fa_e[order]
    return pd.DataFrame(
        {
            "station": [fr.stations[c] for c in fr.code[s]],
            "start_t": fr.t[s],
            "end_t": fr.t[e],
            "duration_s": fr.t[e] - fr.t[s] + 1,
            "max_probability": max_prob[order],
            "min_any_dist_m": _interval_reduce(np.fmin, fr.any_dist, s, e + 1, np.nan),
            "min_jet_dist_m": _interval_reduce(np.fmin, fr.jet_dist, s, e + 1, np.nan),
            "min_heli_dist_m": _interval_reduce(np.fmin, fr.heli_dist, s, e + 1, np.nan),
        }
    )


def _average_precision(label: np.ndarray, prob: np.ndarray) -> float:
    """Average precision over positive vs negative frames; NaN without any positive frame."""
    m = label != DONT_CARE
    y = label[m] == POSITIVE
    if not y.any():
        return float("nan")
    return float(average_precision_score(y, prob[m]))


def _mean(x: np.ndarray) -> float:
    return float(np.mean(x)) if x.size else float("nan")


def _codes(station: pd.Series, stations: list[str]) -> np.ndarray:
    """Index of each station name in stations, -1 if absent."""
    index = pd.Index(stations)
    if isinstance(station.dtype, pd.CategoricalDtype):
        cat_idx = np.append(index.get_indexer(station.cat.categories.astype(str)), -1)
        return cat_idx[station.cat.codes.to_numpy()].astype(np.int64)  # code -1 (missing) picks the last entry
    return index.get_indexer(station.astype(str)).astype(np.int64)


def _as_date(d: date | str) -> date:
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    return date.fromisoformat(str(d))


def _require(df: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} lacks columns {missing}")


def _concat(parts: list[pd.DataFrame]) -> pd.DataFrame:
    non_empty = [p for p in parts if len(p)]
    return pd.concat(non_empty, ignore_index=True) if non_empty else parts[0].reset_index(drop=True)


# ------------------------------------------------------------------------------------- counts per day, to compare runs


@dataclass
class DayCounts:
    """What is needed to score one fold again on any resampling of its days: T thresholds, D days, S stations.

    Days are UTC days holding both stations, since the stations hear the same aircraft.
    """

    stations: list[str]
    days: np.ndarray  # (D,) "YYYY-MM-DD"
    thresholds: np.ndarray  # (T,) increasing
    false_alarms: np.ndarray  # (S, D, T) false alarms starting that day
    station_days: np.ndarray  # (S, D) share of the station-day's labelled seconds with a detection (0 to 1)
    passages: pd.DataFrame  # station, day (index in days), engine, p_max and _PASSAGE_KEPT; scorable passages only
    average_precision: float

    def detected(self, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(passages per day (D,), passages detected per day and threshold (D, T)), over the passages of the mask."""
        p = self.passages if mask is None else self.passages[mask]
        hit = p["p_max"].to_numpy()[:, None] >= self.thresholds[None, :]
        day, n_days = p["day"].to_numpy(), len(self.days)
        out = np.zeros((n_days, len(self.thresholds)))
        np.add.at(out, day, hit)
        return np.bincount(day, minlength=n_days).astype(float), out


def day_counts(
    detections: pd.DataFrame,
    labels: pd.DataFrame,
    passages: pd.DataFrame,
    tolerance_s: int = TOLERANCE_S,
    n_thresholds: int = 301,
    rule: AlarmRule = COMMON,
    thresholds: Iterable[float] | None = None,
) -> DayCounts:
    """False alarms and passages of one set of detections, per day and threshold (same definitions as evaluate). rule:
    how seconds are grouped into alarms, for the false alarms and for the passages. thresholds: fixed ones, increasing
    (the test days); without them, a grid of n_thresholds taken from the scored detections."""
    fr = _join(detections, labels, tolerance_s)
    n_st = len(fr.stations)
    if thresholds is None:
        thresholds = _thresholds(fr.prob[fr.label != DONT_CARE], n_thresholds)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if np.any(np.diff(thresholds) < 0):
        raise ValueError("thresholds must be in increasing order")
    sd = np.unique((fr.label_keys // _KEY_STRIDE) * _DAY_STRIDE + (fr.label_keys % _KEY_STRIDE) // SECONDS_PER_DAY)
    days = np.unique(sd % _DAY_STRIDE)
    station_days = np.zeros((n_st, days.size))
    station_days[sd // _DAY_STRIDE, np.searchsorted(days, sd % _DAY_STRIDE)] = _heard_share(fr, sd)

    fa = np.zeros((n_st, days.size, thresholds.size))
    frame_day = np.searchsorted(days, fr.t // SECONDS_PER_DAY)
    for i, th in enumerate(thresholds):
        s, _ = _alarms((fr.prob >= th) & fr.clear, fr.key, rule)
        np.add.at(fa[:, :, i], (fr.code[s], frame_day[s]), 1)

    ok, p_max = _passage_levels(fr, passages, thresholds, rule)
    start = passages["start_t"].to_numpy(np.int64)
    table = pd.DataFrame(
        {
            "station": passages["station"].to_numpy(),
            "day": np.searchsorted(days, start // SECONDS_PER_DAY),
            "engine": passages["engine"].fillna("unknown").to_numpy(),
            "p_max": p_max,
            **{c: passages[c].to_numpy() for c in _PASSAGE_KEPT if c in passages},
        }
    )[ok].reset_index(drop=True)
    names = np.array([str(np.datetime64(int(d), "D")) for d in days])
    return DayCounts(fr.stations, names, thresholds, fa, station_days, table, _average_precision(fr.label, fr.prob))
