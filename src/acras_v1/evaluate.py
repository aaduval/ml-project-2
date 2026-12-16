"""Event-based evaluation: events, truth passes, matching, metrics, intervals, thresholds (spec 6.8)."""

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from acras_v1.aircraft_types import AircraftClass, load_type_table
from acras_v1.config import Config, Station
from acras_v1.geometry import apparent_geometry
from acras_v1.labels import DAY_S, HOUR_S

log = logging.getLogger(__name__)

Engine = Literal["piston", "turboprop", "electric", "unknown"]
_ENGINES: dict[str, Engine] = {"P": "piston", "T": "turboprop", "E": "electric"}
_TRUTH_CLASSES = (AircraftClass.PROP, AircraftClass.JET, AircraftClass.HELI)  # R16
# Distance bands (label, upper edge in km); the labels name their edges, so the edges live here.
BANDS: tuple[tuple[str, float], ...] = (("0-3", 3.0), ("3-5", 5.0), ("5-10", 10.0))
BAND_KEYS = tuple(label.replace("-", "_") for label, _ in BANDS)
OUTCOMES = ("hit", "hit_at_range", "wrong_type", "untracked", "false_alarm")
_DETECTED = ("hit", "hit_at_range")
_FALSE = ("false_alarm", "wrong_type")
_SWEEP_MAJORITY = 0.5  # spec rule, not a tuning knob: a piece swept on half its seconds is untracked
TRUTH_COLS = [
    "pass_id", "station", "cls", "engine", "arr_start", "arr_end", "core_start", "core_end",
    "min_slant_km", "elev_at_min_deg", "band", "core",
]
MATCH_COLS = ["station", "start_ts", "end_ts", "outcome", "pass_id"]
_PASS_OUTCOME_COLS = ["pass_id", "station", "cls", "engine", "band", "core"]


@dataclass(frozen=True)
class ScoredSegment:
    """Per-second scores of one station; NaN marks seconds that cannot be scored."""

    station: str
    ts: np.ndarray  # int64[n], ascending
    scores: np.ndarray  # float32[n]
    sweep: np.ndarray  # bool[n]: an overhead sweeping source is present


@dataclass(frozen=True)
class Event:
    station: str
    start_ts: int
    end_ts: int  # inclusive
    peak: float


def events_from_scores(seg: ScoredSegment, threshold: float, cfg: Config) -> list[Event]:
    """Runs of seconds >= threshold, merged over gaps <= event_merge_s, at least event_min_s long."""
    above = seg.scores >= threshold  # NaN never passes
    t, s = seg.ts[above], seg.scores[above]
    if t.size == 0:
        return []
    cut = np.flatnonzero(np.diff(t) - 1 > cfg.event_merge_s) + 1
    return [
        Event(seg.station, int(tt[0]), int(tt[-1]), float(ss.max()))
        for tt, ss in zip(np.split(t, cut), np.split(s, cut), strict=True)
        if tt[-1] - tt[0] + 1 >= cfg.event_min_s
    ]


def engine_of(type_code: str | None) -> Engine:
    """Engine type from the third character of the ICAO description (spec 9 split)."""
    desc = load_type_table().get(type_code or "", "")
    return _ENGINES.get(desc[2:3], "unknown")


def _band(km: float) -> str | None:
    return next((label for label, edge in BANDS if km <= edge), None)


def _truth_row(
    p: Any, track: pd.DataFrame | None, station: Station, temp_c: float, delta_s: float, cfg: Config
) -> dict | None:
    """Sound-time truth of one pass, or None when it never comes within its truth radius."""
    if track is None:
        return None
    app = apparent_geometry(
        track[(track["ts"] >= p.start_ts) & (track["ts"] <= p.end_ts)], station, temp_c, delta_s
    )
    t = app["ts_sound"].to_numpy(dtype=np.int64)
    slant = app["slant_km"].to_numpy(dtype=float)
    elev = app["elevation_deg"].to_numpy(dtype=float)
    is_prop = p.cls == AircraftClass.PROP
    arr = t[slant <= (cfg.truth_prop_outer_km if is_prop else cfg.outer_km[p.cls])]
    if arr.size == 0:
        return None
    core_km = cfg.core_km[AircraftClass.PROP]  # only PROP passes are core (headline recall)
    core_t = t[(slant <= core_km) & (elev >= cfg.elev_cutoff_deg)]
    i = int(np.argmin(slant))
    min_km, elev_min = float(slant[i]), float(elev[i])
    return {
        "pass_id": p.pass_id, "station": station.name, "cls": p.cls, "engine": engine_of(p.type_code),
        "arr_start": int(arr.min()), "arr_end": int(arr.max()),
        "core_start": int(core_t.min()) if core_t.size else -1,
        "core_end": int(core_t.max()) if core_t.size else -1,
        "min_slant_km": min_km, "elev_at_min_deg": elev_min, "band": _band(min_km),
        "core": bool(is_prop and min_km <= core_km and elev_min >= cfg.elev_cutoff_deg),
    }


def truth_passes(
    passes: pd.DataFrame,
    tracks_1s: pd.DataFrame,
    station: Station,
    temp_c: float,
    delta_s: float,
    cfg: Config,
) -> pd.DataFrame:
    """Evaluation truth per airborne PROP/JET/HELI pass of `station`, in sound time (TRUTH_COLS).

    arr_start/arr_end: first/last second within truth_prop_outer_km (PROP) or outer_km[cls];
    core_start/core_end: first/last second within core_km["PROP"] at elevation >= elev_cutoff_deg
    (-1 if none). min_slant_km / elev_at_min_deg / band come from the same 1-s apparent geometry.
    """
    own = passes[
        (passes["station"] == station.name)
        & passes["airborne"].astype(bool)
        & passes["cls"].isin(_TRUTH_CLASSES)
    ]
    by_icao = dict(tuple(tracks_1s.groupby("icao24")))
    rows = [
        row
        for p in own.itertuples(index=False)
        if (row := _truth_row(p, by_icao.get(p.icao24), station, temp_c, delta_s, cfg)) is not None
    ]
    return pd.DataFrame(rows, columns=TRUTH_COLS)


def _station_seconds(
    segs: list[ScoredSegment], pick: Callable[[ScoredSegment], np.ndarray]
) -> dict[str, np.ndarray]:
    """Sorted unique seconds per station where pick(seg) is true."""
    return {
        st: np.unique(np.concatenate([s.ts[pick(s)] for s in segs if s.station == st]))
        for st in {s.station for s in segs}
    }


def _count_in(seconds: np.ndarray | None, a: int, b: int) -> int:
    """Number of sorted `seconds` in [a, b]."""
    if seconds is None:
        return 0
    return int(np.searchsorted(seconds, b, "right") - np.searchsorted(seconds, a, "left"))


def _row(station: str, t: np.ndarray, outcome: str, pass_id: str | None) -> dict:
    return {"station": station, "start_ts": int(t[0]), "end_ts": int(t[-1]),
            "outcome": outcome, "pass_id": pass_id}


def _leftover_rows(
    station: str, t: np.ndarray, sweep_s: np.ndarray | None, cfg: Config
) -> list[dict]:
    """untracked / false_alarm rows for the contiguous pieces of `t` at least event_min_s long."""
    if t.size == 0:
        return []
    pieces = np.split(t, np.flatnonzero(np.diff(t) > 1) + 1)
    return [
        _row(station, piece,
             "untracked" if _count_in(sweep_s, piece[0], piece[-1]) >= _SWEEP_MAJORITY * piece.size
             else "false_alarm", None)
        for piece in pieces
        if piece.size >= cfg.event_min_s
    ]


def _match_event(ev: Event, truth: pd.DataFrame, sweep_s: np.ndarray | None, cfg: Config) -> list[dict]:
    t = np.arange(ev.start_ts, ev.end_ts + 1, dtype=np.int64)
    lo = truth["arr_start"].to_numpy(dtype=np.int64) - cfg.match_tol_s
    hi = truth["arr_end"].to_numpy(dtype=np.int64) + cfg.match_tol_s
    over = np.flatnonzero((lo <= ev.end_ts) & (hi >= ev.start_ts))
    inside = [(t >= lo[i]) & (t <= hi[i]) for i in over]
    is_prop = truth["cls"].to_numpy(dtype=object)[over] == AircraftClass.PROP
    covered = np.zeros(t.size, dtype=bool)
    prop_cov = np.zeros(t.size, dtype=bool)
    for m, prop in zip(inside, is_prop, strict=True):
        covered |= m
        prop_cov |= m & prop
    core = truth["core"].to_numpy(dtype=bool)
    pass_ids = truth["pass_id"].to_numpy(dtype=object)
    rows = [
        _row(ev.station, t[m],
             ("hit" if core[i] else "hit_at_range") if prop else "wrong_type", pass_ids[i])
        for i, m, prop in zip(over, inside, is_prop, strict=True)
        if prop or not prop_cov[m].all()  # JET/HELI fully inside a PROP interval adds no row
    ]
    return rows + _leftover_rows(ev.station, t[~covered], sweep_s, cfg)


def match_events(
    events: list[Event], truth: pd.DataFrame, segs: list[ScoredSegment], cfg: Config
) -> pd.DataFrame:
    """One row per (event, overlapped pass) and per uncovered event piece (MATCH_COLS), by start_ts.

    Pass intervals are [arr_start - match_tol_s, arr_end + match_tol_s]: core PROP -> hit, other
    PROP -> hit_at_range, JET/HELI -> wrong_type. Event pieces outside every interval that last
    at least event_min_s are untracked when swept on half their seconds, else false_alarm.
    """
    sweep = _station_seconds(segs, lambda s: s.sweep)
    by_station = dict(tuple(truth.groupby("station")))
    rows = [
        row
        for ev in events
        for row in _match_event(ev, by_station.get(ev.station, truth.iloc[:0]), sweep.get(ev.station), cfg)
    ]
    return pd.DataFrame(rows, columns=MATCH_COLS).sort_values("start_ts", kind="stable", ignore_index=True)


def pass_outcomes(
    matched: pd.DataFrame, truth: pd.DataFrame, segs: list[ScoredSegment], cfg: Config
) -> pd.DataFrame:
    """Per truth pass: identity, band, core, scorable (enough finite seconds) and detected."""
    finite = _station_seconds(segs, lambda s: np.isfinite(s.scores))
    core = truth["core"].to_numpy(dtype=bool)
    a = np.where(core, truth["core_start"], truth["arr_start"]).astype(np.int64)
    b = np.where(core, truth["core_end"], truth["arr_end"]).astype(np.int64)
    n_finite = np.array(
        [_count_in(finite.get(st), x, y) for st, x, y in zip(truth["station"], a, b, strict=True)],
        dtype=float,
    )
    hits = matched.loc[matched["outcome"].isin(_DETECTED), "pass_id"]
    return truth[_PASS_OUTCOME_COLS].assign(
        scorable=n_finite >= cfg.min_scorable_frac * (b - a + 1),
        detected=truth["pass_id"].isin(set(hits)),
    ).reset_index(drop=True)


def _ratio(num: float, den: float) -> float:
    return num / den if den else math.nan


def _scored_seconds(segs: list[ScoredSegment], cfg: Config, daytime_only: bool = False) -> int:
    return sum(
        int((np.isfinite(s.scores) & (is_daytime(s.ts, cfg) if daytime_only else True)).sum())
        for s in segs
    )


def _band_counts(po: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    scorable_prop = po[po["scorable"] & (po["cls"] == AircraftClass.PROP)]
    for (label, _), key in zip(BANDS, BAND_KEYS, strict=True):
        band = scorable_prop[scorable_prop["band"] == label]
        n, k = len(band), int(band["detected"].sum())
        out |= {f"n_passes_{key}": n, f"n_hit_{key}": k, f"recall_{key}": _ratio(k, n)}
    return out


def summarize(
    matched: pd.DataFrame,
    truth: pd.DataFrame,
    segs: list[ScoredSegment],
    cfg: Config,
    bands: bool = False,
) -> dict[str, float]:
    """Raw counts and the rates derived from them; band recalls only with bands=True."""
    return summarize_outcomes(pass_outcomes(matched, truth, segs, cfg), matched,
                              _scored_seconds(segs, cfg) / HOUR_S, bands)


def summarize_outcomes(
    po: pd.DataFrame, matched: pd.DataFrame, hours: float, bands: bool = False
) -> dict[str, float]:
    """`summarize` from its parts: `pass_outcomes` rows, matched events and scored hours."""
    core = po[po["core"] & po["scorable"]]
    counts = matched["outcome"].value_counts()
    n = {o: int(counts.get(o, 0)) for o in OUTCOMES}
    n_core, n_core_hit = len(core), int(core["detected"].sum())
    fa, detected = n["false_alarm"] + n["wrong_type"], n["hit"] + n["hit_at_range"]
    out: dict[str, float] = {
        "n_core_passes": n_core, "n_core_hit": n_core_hit,
        **{f"n_{o}": n[o] for o in OUTCOMES}, "scored_hours": hours,
        "recall_core": _ratio(n_core_hit, n_core),
        "fa_per_hour": _ratio(fa, hours),
        "fa_untracked_per_hour": _ratio(fa + n["untracked"], hours),
        "wrong_type_per_hour": _ratio(n["wrong_type"], hours),
        "precision_worst": _ratio(detected, len(matched)),
        "precision_likely": _ratio(detected, len(matched) - n["untracked"]),
    }
    return out | _band_counts(po) if bands else out


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of a proportion k / n; (0, 1) when n == 0."""
    if n == 0:
        return (0.0, 1.0)
    p, z2 = k / n, z * z
    den = 1 + z2 / n
    mid = (p + z2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def poisson_interval(k: int, hours: float, z: float = 1.96) -> tuple[float, float]:
    """Score interval of a Poisson rate k / hours (NaN, NaN when hours is 0)."""
    if not hours:
        return (math.nan, math.nan)
    centre, half = k + z * z / 2, z * math.sqrt(k + z * z / 4)
    return (max(0.0, centre - half) / hours, (centre + half) / hours)


def pool_counts(rows: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Sum counts per group, then recompute recalls (Wilson) and fa_per_hour (Poisson) from them."""
    count_cols = [c for c in rows.columns if c.startswith("n_") or c == "scored_hours"]
    p = rows.groupby(by, as_index=False, sort=True)[count_cols].sum()
    recalls = [("recall_core", "n_core_hit", "n_core_passes")] + [
        (f"recall_{b}", f"n_hit_{b}", f"n_passes_{b}") for b in BAND_KEYS if f"n_passes_{b}" in p
    ]
    new: dict[str, list[float]] = {}
    for name, k_col, n_col in recalls:
        pairs = list(zip(p[k_col].astype(int), p[n_col].astype(int), strict=True))
        ci = [wilson_interval(k, n) for k, n in pairs]
        new |= {name: [_ratio(k, n) for k, n in pairs],
                f"{name}_lo": [c[0] for c in ci], f"{name}_hi": [c[1] for c in ci]}
    fa = (p["n_false_alarm"] + p["n_wrong_type"]).astype(int)
    ci = [poisson_interval(k, h) for k, h in zip(fa, p["scored_hours"], strict=True)]
    new |= {"fa_per_hour": [_ratio(k, h) for k, h in zip(fa, p["scored_hours"], strict=True)],
            "fa_per_hour_lo": [c[0] for c in ci], "fa_per_hour_hi": [c[1] for c in ci]}
    return p.assign(**new)


def is_daytime(ts: np.ndarray | int, cfg: Config) -> np.ndarray:
    """True for seconds within [day_hours_utc[0], day_hours_utc[1]) UTC."""
    hour = (np.asarray(ts, dtype=np.int64) % DAY_S) // HOUR_S
    lo, hi = cfg.day_hours_utc
    return (hour >= lo) & (hour < hi)


def threshold_candidates(scores: np.ndarray, cfg: Config) -> np.ndarray:
    """n_thresholds score quantiles spanning threshold_q, ascending (NaN scores ignored)."""
    finite = np.asarray(scores, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise ValueError("no finite scores to take threshold candidates from")
    return np.quantile(finite, np.linspace(*cfg.threshold_q, cfg.n_thresholds))


def _n_false(
    segs: list[ScoredSegment], truth: pd.DataFrame, threshold: float, cfg: Config, daytime_only: bool
) -> int:
    events = [e for s in segs for e in events_from_scores(s, threshold, cfg)]
    m = match_events(events, truth, segs, cfg)
    m = m[m["outcome"].isin(_FALSE)]
    return int(is_daytime(m["start_ts"], cfg).sum()) if daytime_only else len(m)


def threshold_for_far(
    segs: list[ScoredSegment],
    truth: pd.DataFrame,
    max_fa_per_hour: float,
    cfg: Config,
    daytime_only: bool = True,
) -> float:
    """Lowest threshold, scanning candidates from high to low, before FA/h first exceeds the cap.

    FA = false_alarm + wrong_type rows (as fa_per_hour); with daytime_only both they and the
    scored hours count only daytime seconds (is_daytime).
    """
    hours = _scored_seconds(segs, cfg, daytime_only) / HOUR_S
    if hours == 0:
        raise ValueError(f"no scored seconds (daytime_only={daytime_only}) to select a threshold on")
    scores = np.concatenate([s.scores for s in segs])
    candidates = np.unique(threshold_candidates(scores, cfg))[::-1]

    def scan(grid: np.ndarray, chosen: float) -> tuple[float, float | None, float]:
        """(last passing value, first failing value or None, its FA/h) scanning grid high to low."""
        for th in grid:
            fa = _n_false(segs, truth, float(th), cfg, daytime_only) / hours
            if fa > max_fa_per_hour:
                return chosen, th, fa
            chosen = th
        return chosen, None, 0.0

    chosen, fail, fa = scan(candidates, candidates[0])
    if fail is not None and fail == candidates[0]:
        log.warning("cannot meet %.2f FA/h: even the highest threshold %.4f reaches %.2f",
                    max_fa_per_hour, fail, fa)
    elif fail is not None:
        finite = scores[np.isfinite(scores)]
        for _ in range(cfg.threshold_refine_rounds if cfg.threshold_refine_steps > 0 else 0):
            inside = finite[(finite > fail) & (finite < chosen)]
            n = cfg.threshold_refine_steps
            if np.unique(inside).size >= n:
                grid = np.unique(np.quantile(inside, np.linspace(0, 1, n + 2)[1:-1]))
            else:  # too few scores in the gap: split it evenly
                grid = np.linspace(fail, chosen, n + 2)[1:-1]
            grid = grid.astype(np.float32).astype(np.float64)  # a Python float is compared as float32
            grid = np.unique(grid[(grid > fail) & (grid < chosen)])[::-1]
            if grid.size == 0:
                break
            chosen, new_fail, _ = scan(grid, chosen)
            fail = fail if new_fail is None else new_fail
    log.info("threshold %.4f for <= %.2f FA/h over %.1f scored h", chosen, max_fa_per_hour, hours)
    return float(chosen)
