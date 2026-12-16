"""Training inputs for the models: day subsets, normalization statistics, sampler, normalized windows.

    split = load_split()
    train_days, val_days = fold_days(split, fold=0)
    store = FrameStore()
    stats = compute_stats(train_days, store)                     # training days of the fold only
    samples = sample(train_days, n=30, store=store)              # station, t, label, kind, weight
    x, y, w = load_windows(samples.iloc[:256], 30, stats, store) # x: (256, 30, 1186) float32

Only training uses the sampler. Validation needs a probability for every second of the validation days
(evaluation.evaluate), never a subsample. Test days are refused everywhere in this module, and station-days with a
sensor fault (config.EXCLUDED_STATION_DAYS) are skipped.

Normalization (R70, D3), per station:
- spectrograms: z-score per bin (mean and standard deviation over the given days), LF bins below 40 Hz dropped;
- LF azimuth and elevation: divided by 40 (about their maximum);
- VLF azimuth and elevation: dropped (always zero at Tannay).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v2.build import label_paths
from acras_v2.config import (
    BLOCK_SLICES,
    CONFIGS,
    DERIVED,
    EXCLUDED_STATION_DAYS,
    LABELS,
    N_COLUMNS,
    SECONDS_PER_DAY,
)
from acras_v2.dataset import STATION_NAMES, FrameStore, window_array, window_ok
from acras_v2.days import SEASON_ORDER, season
from acras_v2.schema import NEGATIVE, POSITIVE

# Splits, by number of scored validation days. The test days are the same in both.
SPLITS = {"44days": "splits_44days.json", "61days": "splits.json"}
SPLIT = "61days"  # used by every new run (17 winter days added to the folds, R84)
# Extra days of summer 2025 (LF only, no VLF), for training only: used by the runs whose config says `summer = true`
SUMMER_2025 = ("2025-06-16", "2025-08-06")
GAP_DAYS = 1  # days left out on each side of a test day, and of a validation day
LF_MIN_HZ = 40  # LF bin k is taken as k Hz
DIRECTION_SCALE = 40.0
LOUD_BAND_HZ = (40, 500)
OTHER_AIRCRAFT_M = 5_000.0

# Model columns: which raw columns are kept, and where each block sits in the normalized array.
_KEPT = {
    "lf_spectrogram": np.arange(BLOCK_SLICES["lf_spectrogram"].start + LF_MIN_HZ, BLOCK_SLICES["lf_spectrogram"].stop),
    **{b: np.arange(BLOCK_SLICES[b].start, BLOCK_SLICES[b].stop) for b in ("lf_azimuth", "lf_elevation")},
    "vlf_spectrogram": np.arange(BLOCK_SLICES["vlf_spectrogram"].start, BLOCK_SLICES["vlf_spectrogram"].stop),
}
MODEL_COLUMNS = np.concatenate(list(_KEPT.values()))
MODEL_SLICES: dict[str, slice] = {}
for _name, _cols in _KEPT.items():
    _a = sum(sl.stop - sl.start for sl in MODEL_SLICES.values())
    MODEL_SLICES[_name] = slice(_a, _a + len(_cols))


# ------------------------------------------------------------------------------------------------------- days


def load_split(name: str = SPLIT) -> dict:
    return json.loads((CONFIGS / SPLITS[name]).read_text(encoding="utf-8"))


def _training_days(days: Iterable[str | date]) -> list[date]:
    """The days as dates, sorted. Refuses test days: they are scored once, at the end."""
    out = sorted({d if isinstance(d, date) else date.fromisoformat(d) for d in days})
    bad = {d.isoformat() for d in out} & set(load_split()["test"])
    if bad:
        raise ValueError(f"test days must not be used for training: {sorted(bad)}")
    if not out:
        raise ValueError("no days given")
    return out


def _gap_days(days: Iterable[str]) -> set[str]:
    """The given days and their neighbours (GAP_DAYS before and after)."""
    return {
        (date.fromisoformat(d) + timedelta(days=k)).isoformat() for d in days for k in range(-GAP_DAYS, GAP_DAYS + 1)
    }


def fold_days(
    split: dict, fold: int, extra_days: Iterable[str] = (), validation_gap: bool = True
) -> tuple[list[str], list[str]]:
    """(training days, validation days) of one fold, with a one-day gap against leakage (R75).

    Days next to a test day are used for nothing. Days next to a validation day of the fold are left out of its
    training days. extra_days (the extra hours) are for training only and follow the same two rules.
    validation_gap=False keeps the days next to a validation day (only to measure what the gap changes).
    """
    near_test = _gap_days(split["test"])
    val = sorted(d for d, f in split["folds"].items() if f == fold and d not in near_test)
    train = (set(split["folds"]) | set(extra_days)) - near_test - (_gap_days(val) if validation_gap else set())
    train -= {d for d, f in split["folds"].items() if f == fold}
    return sorted(train), val


def extra_days_of(cfg: dict, days: Iterable[str]) -> list[str]:
    """The extra training days a run uses, among all the built ones: none without `extra`, and the days of summer 2025
    only with `summer`."""
    if not cfg.get("extra", False):
        return []
    first, last = SUMMER_2025
    return [d for d in days if cfg.get("summer", False) or not first <= d <= last]


def nested_subsets(days: list[str], sizes: Iterable[int], seed: int = 0) -> dict[int, list[str]]:
    """Day subsets for a learning curve: each size contains the smaller ones, seasons kept balanced."""
    rng = np.random.default_rng(seed)
    per_season = {s: sorted(d for d in days if season(date.fromisoformat(d)) == s) for s in SEASON_ORDER}
    for v in per_season.values():
        rng.shuffle(v)
    order = []
    while any(per_season.values()):
        order += [v.pop() for v in per_season.values() if v]
    if max(sizes := list(sizes)) > len(order):
        raise ValueError(f"asked for {max(sizes)} days, only {len(order)} available")
    return {k: sorted(order[:k]) for k in sizes}


# ---------------------------------------------------------------------------------------------- normalization


@dataclass(frozen=True)
class Stats:
    """Per-station offset and scale of every raw column (2 stations × 1451)."""

    mean: np.ndarray
    scale: np.ndarray
    days: tuple[str, ...]

    def apply(self, x: np.ndarray, station: str) -> np.ndarray:
        """Raw frames (..., 1451) -> normalized model columns (..., 1186), float32. Blocks: MODEL_SLICES."""
        i = STATION_NAMES.index(station)
        z = np.asarray(x)[..., MODEL_COLUMNS].astype(np.float32)
        return (z - self.mean[i, MODEL_COLUMNS]) / self.scale[i, MODEL_COLUMNS]

    def save(self, path: Path) -> None:
        np.savez(path, mean=self.mean, scale=self.scale, days=np.array(self.days))

    @classmethod
    def load(cls, path: Path) -> Stats:
        with np.load(path) as f:
            return cls(f["mean"], f["scale"], tuple(str(d) for d in f["days"]))


def compute_stats(days: Iterable[str | date], store: FrameStore | None = None, step: int = 30) -> Stats:
    """Normalization statistics from the valid frames of the given training days (one second in `step`)."""
    store, days = store or FrameStore(), _training_days(days)
    mean = np.zeros((len(STATION_NAMES), N_COLUMNS), dtype=np.float32)
    scale = np.ones_like(mean)
    for i, st in enumerate(STATION_NAMES):
        n, s1, s2 = 0, np.zeros(N_COLUMNS), np.zeros(N_COLUMNS)
        for d in days:
            frames = store.frames(st, d)
            if frames is None or (st, d.isoformat()) in EXCLUDED_STATION_DAYS:
                continue
            x = np.asarray(frames[np.flatnonzero(store.valid(st, d))[::step]]).astype(np.float64)
            n, s1, s2 = n + len(x), s1 + x.sum(axis=0), s2 + (x * x).sum(axis=0)
        if n == 0:
            raise ValueError(f"no valid frame of {st} in the given days")
        m = s1 / n
        sd = np.sqrt(np.maximum(s2 / n - m * m, 0))
        for block in ("lf_spectrogram", "vlf_spectrogram"):
            sl = BLOCK_SLICES[block]
            mean[i, sl] = m[sl]
            scale[i, sl] = np.where(sd[sl] > 1e-3, sd[sl], 1.0)  # constant bin: centred only
        for block in ("lf_azimuth", "lf_elevation"):
            scale[i, BLOCK_SLICES[block]] = DIRECTION_SCALE
    return Stats(mean, scale, tuple(d.isoformat() for d in days))


# ---------------------------------------------------------------------------------------------------- sampler


def loudness(station: str, day: date, store: FrameStore, cache_dir: Path = DERIVED / "loudness") -> np.ndarray:
    """Mean LF level (dB, 40 to 500 Hz) of every second of a station-day, cached. NaN where the frame is invalid."""
    path = cache_dir / station / f"{day.isoformat()}.npy"
    if path.exists():
        return np.load(path)
    sl = BLOCK_SLICES["lf_spectrogram"].start
    frames, valid = store.frames(station, day), store.valid(station, day)
    out = np.full(SECONDS_PER_DAY, np.nan, dtype=np.float32)
    if frames is not None:
        out = frames[:, sl + LOUD_BAND_HZ[0] : sl + LOUD_BAND_HZ[1] + 1].mean(axis=1, dtype=np.float32)
        out[~valid] = np.nan
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


def loud_flags(station: np.ndarray, label: np.ndarray, level: np.ndarray, loud_top: float = 0.10) -> np.ndarray:
    """Negatives among the loudest `loud_top` of their station's negatives in the pool."""
    loud = np.zeros(len(label), dtype=bool)
    for i in range(len(STATION_NAMES)):
        neg = (station == i) & (label == NEGATIVE)
        if neg.any():
            loud |= neg & (level >= np.nanquantile(level[neg], 1 - loud_top))
    return loud


def worst_flags(station: np.ndarray, label: np.ndarray, p: np.ndarray, share: float = 0.02) -> np.ndarray:
    """Negatives a half-trained model is the most wrong about: the `share` of their station's negatives with the highest
    output p."""
    return loud_flags(station, label, p, share)


def covered(station: np.ndarray, t: np.ndarray, passages: pd.DataFrame) -> np.ndarray:
    """For each second (station index, UNIX time), True inside one of the passages (columns station, start_t, end_t)."""
    out = np.zeros(len(t), dtype=bool)
    for i, name in enumerate(STATION_NAMES):
        rows = np.flatnonzero(station == i)
        p = passages[passages["station"] == name]
        start, end = np.sort(p["start_t"].to_numpy()), np.sort(p["end_t"].to_numpy())
        # started and not ended yet: more starts up to t than ends before t
        out[rows] = np.searchsorted(start, t[rows], side="right") > np.searchsorted(end, t[rows], side="left")
    return out


def positive_weights(
    station: np.ndarray, t: np.ndarray, passages: pd.DataFrame, drop_faint: bool = False, piston: float = 1.0
) -> np.ndarray:
    """Weight of each positive second in the loss, from the passages it belongs to (signs.build_signs). drop_faint: 0
    for a second that only belongs to passages without any visible sign. piston: weight of a second with a piston
    aircraft; a passage left out no longer counts."""
    w = np.ones(len(t), dtype=np.float32)
    kept = passages
    if drop_faint:
        kept = passages[~passages["faint"]]
        w[covered(station, t, passages[passages["faint"]]) & ~covered(station, t, kept)] = 0
    w[(w > 0) & covered(station, t, kept[kept["engine"] == "piston"])] = piston
    return w


def closeness_weights(
    positive: np.ndarray, km: np.ndarray, stretch: np.ndarray, scale_km: float, least: float = 0.1
) -> np.ndarray:
    """Weight of each second: in a passage (positive seconds that follow each other in a stretch), 1 at its closest
    approach, then falling by a factor e for every scale_km further away, never under `least`. 1 for the others. km is
    the distance of the nearest propeller: passages of two aircraft that touch (3% of them) are weighed as one."""
    w = np.ones(len(positive), np.float32)
    rows = np.flatnonzero(positive)
    if len(rows):
        first = np.flatnonzero(np.r_[True, (np.diff(rows) > 1) | (np.diff(stretch[rows]) != 0)])
        closest = np.repeat(np.minimum.reduceat(km[rows], first), np.diff(np.r_[first, len(rows)]))
        w[rows] = np.maximum(np.exp(-(km[rows] - closest) / scale_km), least)
    return w


def draw(
    station: np.ndarray,
    label: np.ndarray,
    near: np.ndarray,
    level: np.ndarray | None,
    rng: np.random.Generator,
    neg_per_pos: float = 3.0,
    loud_share: float = 0.25,
    aircraft_share: float = 0.25,
    loud_top: float = 0.10,
    pos_every: int = 1,
    mined_hit: np.ndarray | None = None,
    loud: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Indices into a pool of seconds (arrays of the same length) for one training pass, by kind: the rules of
    `sample`. `loud` can be given (loud_flags) when the same pool is drawn from many times; else it is computed from
    `level`."""
    pos = np.flatnonzero(label == POSITIVE)
    if pos_every > 1:
        pos = np.sort(rng.choice(pos, size=len(pos) // pos_every, replace=False))
    free = label == NEGATIVE  # negatives not drawn yet
    picked = {"positive": pos}
    if mined_hit is not None:
        picked["mined"] = np.flatnonzero(mined_hit & free)
        free[picked["mined"]] = False
    loud = loud_flags(station, label, level, loud_top) if loud is None else loud
    total = round(neg_per_pos * len(pos))
    n_loud, n_air = round(loud_share * total), round(aircraft_share * total)
    for kind, pool, k in (("loud", loud, n_loud), ("aircraft", near, n_air), ("random", None, None)):
        cand = np.flatnonzero(free if pool is None else free & pool)
        k = total - sum(len(picked[q]) for q in ("loud", "aircraft")) if k is None else k  # random fills any shortage
        picked[kind] = rng.choice(cand, size=min(k, len(cand)), replace=False)
        free[picked[kind]] = False
    return picked


def sample(
    days: Iterable[str | date],
    n: int,
    store: FrameStore | None = None,
    neg_per_pos: float = 3.0,
    loud_share: float = 0.25,
    aircraft_share: float = 0.25,
    loud_top: float = 0.10,
    pos_every: int = 1,
    mined: pd.DataFrame | None = None,
    mined_weight: float = 2.0,
    seed: int = 0,
    labels_dir: Path = LABELS,
    loudness_dir: Path = DERIVED / "loudness",
) -> pd.DataFrame:
    """Training seconds whose window of n frames is complete: columns station, t, label, kind, weight (shuffled).

    - positive: every positive second, or a random draw of one in `pos_every` (neighbours are near-copies).
    - negatives, `neg_per_pos` times as many, without repetition:
        loud      `loud_share`: among the station's loudest `loud_top` negatives (trains, traffic, works, wind...);
        aircraft  `aircraft_share`: a jet or a helicopter within 5 km;
        random    the rest, drawn from all remaining negatives.
    - mined: all negative seconds of the intervals in `mined` (columns station, start_t, end_t, such as
      `top_false_alarms` of the evaluation), with weight `mined_weight`. Intervals outside `days` are ignored.
    Don't-care seconds are never used. Every other weight is 1.
    """
    store, days = store or FrameStore(), _training_days(days)
    rng = np.random.default_rng(seed)
    parts = []
    for i, st in enumerate(STATION_NAMES):
        for d in days:
            path = label_paths(st, d, labels_dir)[0]
            if not path.exists() or (st, d.isoformat()) in EXCLUDED_STATION_DAYS:
                continue
            lab = pd.read_parquet(path, columns=["t", "label", "jet_dist_m", "heli_dist_m"])
            ok = window_ok(st, d, n, store) & lab["label"].isin([POSITIVE, NEGATIVE]).to_numpy()
            near = ((lab["jet_dist_m"] < OTHER_AIRCRAFT_M) | (lab["heli_dist_m"] < OTHER_AIRCRAFT_M)).to_numpy()
            level = loudness(st, d, store, loudness_dir)
            parts.append((np.full(ok.sum(), i, np.int8), lab["t"].to_numpy()[ok], lab["label"].to_numpy()[ok], near[ok],
                          level[ok]))  # fmt: skip
    if not parts:
        raise ValueError("no label table for the given days")
    station, t, label, near, level = (np.concatenate(c) for c in zip(*parts, strict=True))

    hit = None
    if mined is not None and len(mined):
        hit = np.zeros(len(t), dtype=bool)
        for r in mined.itertuples():
            if r.station in STATION_NAMES:
                hit |= (station == STATION_NAMES.index(r.station)) & (t >= r.start_t) & (t <= r.end_t)
    picked = draw(station, label, near, level, rng, neg_per_pos, loud_share, aircraft_share, loud_top, pos_every, hit)

    idx = np.concatenate(list(picked.values()))
    kinds = np.repeat(list(picked), [len(v) for v in picked.values()])
    out = pd.DataFrame(
        {
            "station": np.array(STATION_NAMES)[station[idx]],
            "t": t[idx],
            "label": label[idx],
            "kind": kinds,
            "weight": np.where(kinds == "mined", mined_weight, 1.0).astype(np.float32),
        }
    )
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


def load_windows(
    samples: pd.DataFrame, n: int, stats: Stats, store: FrameStore
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalized windows of a few samples (a batch): x (batch, n, 1186) float32, labels 0/1, weights."""
    x = np.empty((len(samples), n, len(MODEL_COLUMNS)), dtype=np.float32)
    for i, (st, t) in enumerate(zip(samples["station"], samples["t"], strict=True)):
        raw = window_array(st, int(t), n, store)
        if raw is None:
            raise ValueError(f"incomplete window: {st} {t}")
        x[i] = stats.apply(raw, st)
    return x, samples["label"].to_numpy(dtype=np.float32), samples["weight"].to_numpy(dtype=np.float32)


# ------------------------------------------------------------------------------------------------ fitting a network


class Fitter:
    """The steps of a training, the same for every network: Adam, and two ways to end on steadier weights.

    Settings: lr; decay (False): the learning rate follows a half cosine from lr down to 0, so that the last steps stop
    jumping around; average (0, off): the result is a running mean of the weights, each step keeping this share of it
    (0.999: about the last 1,000 steps), batch normalization included.
    """

    def __init__(self, model, settings: dict, n_steps: int) -> None:
        import torch
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

        self.model, self.n_steps, self.done = model, n_steps, 0
        self.lr, self.decay = settings["lr"], settings.get("decay", False)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        self.mean = None
        if average := settings.get("average", 0):
            self.mean = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(average), use_buffers=True)

    def step(self, loss) -> None:
        if self.decay:
            for group in self.optimizer.param_groups:
                group["lr"] = self.lr * 0.5 * (1 + np.cos(np.pi * min(self.done / self.n_steps, 1)))
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.done += 1
        if self.mean is not None:
            self.mean.update_parameters(self.model)

    def result(self):
        """The network to use after the last step."""
        return self.model if self.mean is None else self.mean.module
