"""Training windows: sliding windows over preprocessed sound, label-based sampling, week groups.

`nd` (noise density at each second's direction peak) is never stored: it depends on the noise
map of the fold, so cv.py and score_sound refill it with `fill_noise_density`, the only code
that computes it, when the `use_noise_density` site option is on (spec 6.8; off for the
site-free model). `build_dataset` and `load_windows` leave it at zero.
"""

import dataclasses
import logging
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v1.background import Features1s, NoiseMap, noise_density, preprocess
from acras_v1.config import Config, season_of
from acras_v1.download import SoundSlot, assert_not_eval, load_slots, load_sound
from acras_v1.labels import Label, labels_path, load_labels
from acras_v1.quality import select_days

log = logging.getLogger(__name__)

_BUILD_KINDS = ("prop", "other", "none")
_FIELDS = ("spec", "az", "el")
_DISK_DTYPE = np.float16
_KIND_STREAM = {"other": 1}
_N_FEATURES = {"spec": 163, "az": 180, "el": 45}


@dataclass(frozen=True)
class WindowArrays:
    spec: np.ndarray  # [n, W, 163]
    az: np.ndarray  # [n, W, 180]
    el: np.ndarray  # [n, W, 45]
    nd: np.ndarray  # float32 [n, W]; zeros until fill_noise_density

    def __len__(self) -> int:
        return len(self.spec)

    def take(self, idx: np.ndarray) -> "WindowArrays":
        return WindowArrays(self.spec[idx], self.az[idx], self.el[idx], self.nd[idx])


@dataclass(frozen=True)
class WindowSet:
    x: WindowArrays
    y: np.ndarray  # int8 [n]: 1 = PROP, 0 = NONE or OTHER
    label: np.ndarray  # int8 [n]
    station: np.ndarray  # str [n]
    ts: np.ndarray  # int64 [n]: window end
    week: np.ndarray  # str [n]: ISO date of the Monday
    group: np.ndarray  # int8 [n]


def concat_windows(sets: list[WindowSet]) -> WindowSet:
    """The window sets one after the other."""
    x = WindowArrays(*(np.concatenate([getattr(s.x, k) for s in sets])
                       for k in ("spec", "az", "el", "nd")))
    rest = {f.name: np.concatenate([getattr(s, f.name) for s in sets])
            for f in dataclasses.fields(WindowSet) if f.name != "x"}
    return WindowSet(x=x, **rest)


def empty_windows_like(ws: WindowSet) -> WindowSet:
    """No windows, with the shapes and dtypes of `ws`."""
    none = np.zeros(0, np.int64)
    return WindowSet(x=ws.x.take(none), **{f.name: getattr(ws, f.name)[none]
                                           for f in dataclasses.fields(ws) if f.name != "x"})


def day_of(ts: int) -> date:
    return datetime.fromtimestamp(int(ts), UTC).date()


def _valid_ends(f: Features1s, ends: np.ndarray, W: int) -> tuple[np.ndarray, np.ndarray]:
    """(row index of each end in f, bool ok): all W seconds present and hum_ok on all of them."""
    ends = np.asarray(ends, dtype=np.int64)
    n = len(f.t)
    idx = np.searchsorted(f.t, ends)
    safe = np.minimum(idx, max(n - 1, 0))
    ok = (idx < n) & (idx >= W - 1) if n else np.zeros(len(ends), dtype=bool)
    if n:
        ok &= f.t[safe] == ends
        start = np.maximum(idx - (W - 1), 0)
        ok &= f.t[start] == ends - (W - 1)  # sorted unique seconds: equal span means contiguous
        bad = np.concatenate([[0], np.cumsum(~f.hum_ok, dtype=np.int64)])
        ok &= bad[np.minimum(idx + 1, n)] - bad[start] == 0
    return idx, ok


def sliding_windows(
    f: Features1s, ends: np.ndarray, W: int
) -> tuple[WindowArrays, np.ndarray]:
    """Windows of seconds `end - W + 1 .. end` for each end, plus a validity flag.

    A window is valid only if all W seconds exist and hum_ok holds on every one of them.
    Invalid rows are zero-filled; callers keep `x.take(np.flatnonzero(ok))`.
    """
    idx, ok = _valid_ends(f, ends, W)
    n = len(idx)
    out = {
        name: np.zeros((n, W, getattr(f, name).shape[1]), dtype=_DISK_DTYPE) for name in _FIELDS
    }
    rows = np.flatnonzero(ok)
    if len(rows):
        gather = idx[rows][:, None] + np.arange(-(W - 1), 1)
        for name in _FIELDS:
            out[name][rows] = getattr(f, name)[gather].astype(_DISK_DTYPE)
    return WindowArrays(out["spec"], out["az"], out["el"], np.zeros((n, W), np.float32)), ok


def fill_noise_density(
    x: WindowArrays,
    station: str | np.ndarray,
    ts: np.ndarray,
    maps: Mapping[tuple[str, str], NoiseMap],
) -> WindowArrays:
    """New WindowArrays with nd = noise-map density at each second's direction peak.

    The map is chosen per window by (station, season of the window end); 0 where there is none.
    """
    n = len(x)
    stations = np.broadcast_to(np.asarray(station), (n,))
    seasons = np.array([season_of(int(t)) for t in ts]) if n else np.array([], dtype=str)
    az_bin, el_bin = x.az.argmax(axis=2), x.el.argmax(axis=2)
    nd = np.zeros((n, x.spec.shape[1]), dtype=np.float32)
    for st, season in {(str(a), str(b)) for a, b in zip(stations, seasons, strict=True)}:
        nm = maps.get((st, season))
        if nm is None:
            continue
        rows = (stations == st) & (seasons == season)
        nd[rows] = noise_density(nm, az_bin[rows], el_bin[rows])
    return dataclasses.replace(x, nd=nd)


@dataclass(frozen=True)
class EndCandidates:
    """Window ends of one station-day: PROP ends, OTHER and all-NONE ends to draw from."""

    prop: np.ndarray
    other: np.ndarray
    none: np.ndarray

    @property
    def n_prop(self) -> int:
        return len(self.prop)


def end_candidates(labels: pd.DataFrame, f: Features1s, cfg: Config) -> EndCandidates:
    """PROP/OTHER ends on the stride grid; NONE candidates need an all-NONE valid window."""
    W = cfg.window_s
    t = labels["ts"].to_numpy(dtype=np.int64)
    lab = labels["label"].to_numpy()
    _, ok = _valid_ends(f, t, W)
    grid = ok & (t % cfg.train_stride_s == 0)
    return EndCandidates(
        t[grid & (lab == Label.PROP)], t[grid & (lab == Label.OTHER)],
        t[ok & _whole_none(t, lab, W)],
    )


def _quota(ratio: int, cands: Iterable[EndCandidates], pick: str) -> int:
    cs = list(cands)
    n_prop = sum(c.n_prop for c in cs)
    return min(ratio * n_prop, sum(len(getattr(c, pick)) for c in cs))


def none_quota(cfg: Config, cands: Iterable[EndCandidates]) -> int:
    """min(neg_pos_ratio * #PROP, #all-NONE candidates); independent of OTHER (R32)."""
    return _quota(cfg.neg_pos_ratio, cands, "none")


def other_quota(cfg: Config, cands: Iterable[EndCandidates]) -> int:
    """min(other_pos_ratio * #PROP, #OTHER candidates): OTHER ends are capped (R32)."""
    return _quota(cfg.other_pos_ratio, cands, "other")


def allocate_none(quota: int, counts: list[int]) -> list[int]:
    """Split `quota` over buckets in proportion to `counts` (largest remainder, ties: first)."""
    total = sum(counts)
    assert quota <= total, "quota exceeds the available candidates"
    if quota <= 0 or total == 0:
        return [0] * len(counts)
    share = [quota * c for c in counts]
    base = [v // total for v in share]
    order = sorted(range(len(counts)), key=lambda i: (-(share[i] % total), i))
    for i in order[: quota - sum(base)]:
        base[i] += 1
    return base


def _draw(rng: np.random.Generator, pool: np.ndarray, k: int) -> np.ndarray:
    return rng.choice(pool, size=k, replace=False) if k else pool[:0]


def sample_ends(
    labels: pd.DataFrame, f: Features1s, cfg: Config, rng: np.random.Generator
) -> np.ndarray:
    """Window ends of one period: PROP on the stride grid plus capped OTHER and NONE draws.

    OTHER ends number `other_quota`, NONE ends `none_quota` (R32); a NONE end needs all
    `window_s` labels of its window to be NONE; UNSURE is never drawn.
    `build_dataset` applies the same quotas per station-week instead of per call.
    """
    c = end_candidates(labels, f, cfg)
    other = _draw(rng, c.other, other_quota(cfg, [c]))
    none = _draw(rng, c.none, none_quota(cfg, [c]))
    return np.sort(np.concatenate([c.prop, other, none]))


def _whole_none(t: np.ndarray, lab: np.ndarray, W: int) -> np.ndarray:
    """True where the W seconds ending at t[i] all exist in `labels` and are all NONE."""
    if len(t) < W:
        return np.zeros(len(t), dtype=bool)
    not_none = np.concatenate([[0], np.cumsum(lab != Label.NONE, dtype=np.int64)])
    i = np.arange(len(t))
    lo = np.maximum(i - (W - 1), 0)
    contiguous = (i >= W - 1) & (t - t[lo] == W - 1)
    return contiguous & (not_none[i + 1] - not_none[lo] == 0)


def day_rng(
    cfg: Config, station: str, day: date, kind: str = "none"
) -> np.random.Generator:
    """Generator of one station-day; the station index is over the sorted names (as in plan_slots).

    `kind` gives the OTHER draw its own stream, independent of the NONE draw.
    """
    index = sorted(cfg.stations).index(station)
    extra = [] if kind == "none" else [_KIND_STREAM[kind]]
    return np.random.default_rng([cfg.seed, index, day.toordinal(), *extra])


def week_groups(cfg: Config) -> dict[str, int]:
    """Monday ISO -> group: within each season the study weeks, in date order, go round-robin to
    the n_groups groups, so every group mixes summer and winter weeks (spec 6.7, R38)."""
    groups: dict[str, int] = {}
    for season in (cfg.study_weeks_summer, cfg.study_weeks_winter):
        if len(season) < cfg.n_groups:
            raise ValueError("need at least n_groups study weeks in each season")
        groups |= {w: i % cfg.n_groups for i, w in enumerate(sorted(season))}
    return groups


def fold_split(k: int, n_groups: int) -> tuple[list[int], int, int]:
    """(train groups, validation group, test group) of fold k."""
    test, val = k, (k + 1) % n_groups
    return [g for g in range(n_groups) if g not in (test, val)], val, test


def windows_dir(cfg: Config) -> Path:
    return cfg.data_dir() / "processed" / "windows"


def _week_path(cfg: Config, station: str, week: str) -> Path:
    return windows_dir(cfg) / station / f"{week}.npz"


def slot_days(slot: SoundSlot) -> list[date]:
    first, last = day_of(slot.start_ts), day_of(slot.end_ts - 1)
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


def _day_features(cfg: Config, station: str, slots: list[SoundSlot]) -> Features1s | None:
    """Preprocessed features of the given slots, merged on one sorted second grid."""
    parts = []
    for s in slots:
        block = load_sound(cfg, station, s.start_ts, s.end_ts)
        if len(block.t):
            parts.append(preprocess(block, cfg))
    if not parts:
        return None
    t = np.concatenate([p.t for p in parts])
    t, first = np.unique(t, return_index=True)
    cat = {k: np.concatenate([getattr(p, k) for p in parts])[first] for k in
           ("spec", "az", "el", "hum_ok")}
    return Features1s(station, t, **cat)


def _day_labels(cfg: Config, station: str, day: date) -> pd.DataFrame | None:
    try:
        return load_labels(cfg, station, day)
    except FileNotFoundError as e:
        log.warning("skipping %s %s: %s", station, day, e)
        return None


def _day_windows(
    f: Features1s, labels: pd.DataFrame, ends: np.ndarray, cfg: Config
) -> dict[str, np.ndarray] | None:
    assert_not_eval(ends, cfg)
    x, ok = sliding_windows(f, ends, cfg.window_s)
    x, ends = x.take(np.flatnonzero(ok)), ends[ok]
    if not len(ends):
        return None
    label = labels.set_index("ts")["label"].loc[ends].to_numpy().astype(np.int8)
    return {"spec": x.spec, "az": x.az, "el": x.el, "ts": ends, "label": label}


def _build_week(
    cfg: Config, station: str, week: str, days: dict[date, list[SoundSlot]]
) -> Path | None:
    """Two passes over a station-week: count candidates, then draw ends and cut windows.

    The OTHER and NONE quotas (R32) are set for the whole week and split over its days in
    proportion to each day's candidates, so prop-free days still supply negatives.
    Returns the written file, or None when the week has no windows.
    """
    cands: dict[date, EndCandidates] = {}
    for day, slots in sorted(days.items()):
        f, labels = _day_features(cfg, station, slots), _day_labels(cfg, station, day)
        if f is not None and labels is not None:
            cands[day] = end_candidates(labels, f, cfg)
    order = sorted(cands)
    n_prop = sum(c.n_prop for c in cands.values())
    quotas = {"other": other_quota(cfg, cands.values()), "none": none_quota(cfg, cands.values())}
    log.info(
        "%s %s: %d PROP; OTHER %d candidates, %d drawn; NONE %d candidates, %d drawn",
        station, week, n_prop, sum(len(c.other) for c in cands.values()), quotas["other"],
        sum(len(c.none) for c in cands.values()), quotas["none"],
    )
    if n_prop == 0:
        log.info("%s %s: no PROP windows, no windows written for this week", station, week)
        return None
    take = {k: allocate_none(q, [len(getattr(cands[d], k)) for d in order])
            for k, q in quotas.items()}
    chunks = []
    for i, day in enumerate(order):
        c = cands[day]
        picked = [_draw(day_rng(cfg, station, day, k), getattr(c, k), take[k][i])
                  for k in ("other", "none")]
        ends = np.sort(np.concatenate([c.prop, *picked]))
        f, labels = _day_features(cfg, station, days[day]), _day_labels(cfg, station, day)
        chunk = _day_windows(f, labels, ends, cfg) if f is not None and labels is not None else None
        if chunk is not None:
            chunks.append(chunk)
    return _write_week(cfg, station, week, chunks) if chunks else None


def _write_week(
    cfg: Config, station: str, week: str, chunks: list[dict[str, np.ndarray]]
) -> Path:
    path = _week_path(cfg, station, week)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    arrays["window_s"] = np.array(cfg.window_s)
    arrays["n_features"] = np.array(_N_FEATURES["spec"])
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    log.info("wrote %d windows to %s", len(arrays["ts"]), path)
    return path


def _remove_stale(cfg: Config, written: set[Path]) -> None:
    """Delete week files under processed/windows that this run did not (re)write."""
    for path in sorted(windows_dir(cfg).glob("*/*.npz")):
        if path not in written:
            path.unlink()
            log.warning("removed stale week file %s", path)


def build_dataset(cfg: Config) -> None:
    """Write data/processed/windows/{station}/{week}.npz from the prop/other/none slots.

    One station-week at a time (see `_build_week`); a week file is written once it is done, and
    week files this run did not write are removed. Only days in `select_days` are used. Eval and val
    slots are skipped; a used slot or a window end on an eval day raises RuntimeError.
    """
    slots = [s for s in load_slots(cfg) if s.kind in _BUILD_KINDS]
    assert_not_eval([t for s in slots for t in (s.start_ts, s.end_ts - 1)], cfg)
    groups = week_groups(cfg)
    selected = select_days(cfg)
    written: set[Path] = set()
    for station in sorted({s.station for s in slots}):
        mine = [s for s in slots if s.station == station]
        by_day: dict[date, list[SoundSlot]] = {}
        for s in mine:
            for d in slot_days(s):
                by_day.setdefault(d, []).append(s)
        weeks: dict[str, dict[date, list[SoundSlot]]] = {}
        for day in sorted(by_day):
            weeks.setdefault((day - timedelta(days=day.weekday())).isoformat(), {})[day] = by_day[
                day
            ]
        for week, days in weeks.items():
            if week not in groups:
                _check_outside_study(cfg, station, week, days)
                continue
            kept = {d: v for d, v in days.items() if d in selected.get(station, ())}
            for d in sorted(set(days) - set(kept)):
                log.warning("skipping %s %s: not a selected study day", station, d)
            path = _build_week(cfg, station, week, kept) if kept else None
            if path is not None:
                written.add(path)
    _remove_stale(cfg, written)


def _check_outside_study(
    cfg: Config, station: str, week: str, days: dict[date, list[SoundSlot]]
) -> None:
    """Slots may spill over a block edge: unlabelled days are skipped, labelled ones are an error."""
    for day in sorted(days):
        if labels_path(cfg, station, day).exists():
            raise RuntimeError(
                f"{station} {day} has labels but lies in {week}, which is not a study week"
            )
        log.warning("skipping %s %s: slot spills outside the study weeks (no labels)", station, day)


def load_windows(
    cfg: Config, groups: Iterable[int], stations: Iterable[str] | None = None
) -> WindowSet:
    """All stored windows of the given week groups (and stations); `x.nd` is zeros."""
    wanted, by_week = set(groups), week_groups(cfg)
    names = sorted(cfg.stations if stations is None else stations)
    parts: list[tuple[str, str, dict[str, np.ndarray]]] = []
    for st in names:
        for week in sorted(w for w, g in by_week.items() if g in wanted):
            path = _week_path(cfg, st, week)
            if path.exists():
                with np.load(path) as z:
                    stored = int(z["window_s"]) if "window_s" in z.files else None
                    if stored != cfg.window_s:
                        raise ValueError(
                            f"{path} holds windows of {stored} s but window_s is {cfg.window_s}:"
                            " rerun `acras-v1 build-dataset`"
                        )
                    parts.append((st, week, {k: z[k] for k in z.files}))
    W = cfg.window_s
    cat = {
        k: np.concatenate([p[2][k] for p in parts]) if parts else np.zeros((0, W, w), _DISK_DTYPE)
        for k, w in (_N_FEATURES.items())
    }
    ts = np.concatenate([p[2]["ts"] for p in parts]) if parts else np.zeros(0, np.int64)
    label = np.concatenate([p[2]["label"] for p in parts]) if parts else np.zeros(0, np.int8)
    n_each = [len(p[2]["ts"]) for p in parts]
    return WindowSet(
        x=WindowArrays(cat["spec"], cat["az"], cat["el"], np.zeros((len(ts), W), np.float32)),
        y=(label == Label.PROP).astype(np.int8),
        label=label.astype(np.int8),
        station=np.repeat(np.array([p[0] for p in parts], dtype=str), n_each),
        ts=ts.astype(np.int64),
        week=np.repeat(np.array([p[1] for p in parts], dtype=str), n_each),
        group=np.repeat(np.array([by_week[p[1]] for p in parts], dtype=np.int8), n_each),
    )
