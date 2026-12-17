"""Research truth beside `evaluate.truth_passes` (which stays unchanged): the sound time of
closest approach, class cores, flights, the causal hit and the audible filter (plan section 5).

The extras come from the same 1-s apparent geometry `evaluate._truth_row` uses, per station-day
as `run.truth_views` builds the cached truth, and are joined onto that cached truth.
"""

from collections.abc import Iterable
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from acras_v1.aircraft_types import AircraftClass
from acras_v1.config import Config, Station
from acras_v1.dataset import day_of
from acras_v1.evaluate import (
    MATCH_COLS,
    Event,
    ScoredSegment,
    pass_outcomes,
    wilson_interval,
)
from acras_v1.geometry import apparent_geometry
from acras_v1.labels import DAY_S, TRACK_LEAD_S, day_start, load_day_inputs

EXTRA_COLS = ["icao24", "type_code", "cpa_sound_ts", "cls_core_start", "cls_core_end",
              "in5_start", "in5_end", "c5_start", "c5_end"]
CAUSAL_TOL_S = 15  # plan section 5: [CPA_sound - 15 s, CPA_sound + window_s + 15 s]
NEAR_KM = 5.0  # "within 5 km": the C ceiling's passes and the concurrent JET/HELI stratum
COMMON_ELEV_DEG = 5.0  # the common rule (research/common_rule.py): within NEAR_KM at >= 5 deg
_TRUTH_CLASSES = (AircraftClass.PROP, AircraftClass.JET, AircraftClass.HELI)
_KEY = ["station", "pass_id"]


def _first_last(t: np.ndarray, mask: np.ndarray) -> tuple[int, int]:
    return (int(t[mask].min()), int(t[mask].max())) if mask.any() else (-1, -1)


def _extras_row(p: Any, track: pd.DataFrame | None, station: Station, temp_c: float,
                delta_s: float, cfg: Config) -> dict | None:
    if track is None:
        return None
    app = apparent_geometry(track[(track["ts"] >= p.start_ts) & (track["ts"] <= p.end_ts)],
                            station, temp_c, delta_s)
    if app.empty:
        return None
    t = app["ts_sound"].to_numpy(dtype=np.int64)
    slant = app["slant_km"].to_numpy(dtype=float)
    arrival_km = cfg.truth_prop_outer_km if p.cls == AircraftClass.PROP else cfg.outer_km[p.cls]
    if not (slant <= arrival_km).any():  # as _truth_row: never within its arrival radius
        return None
    core = slant <= cfg.core_km[p.cls]
    if p.cls == AircraftClass.PROP:  # the truth's own core: PROP needs the elevation cut
        core &= app["elevation_deg"].to_numpy(dtype=float) >= cfg.elev_cutoff_deg
    i = int(np.argmin(slant))
    cs, ce = _first_last(t, core)
    n5, x5 = _first_last(t, slant <= NEAR_KM)
    c5, y5 = _first_last(t, (slant <= NEAR_KM)
                         & (app["elevation_deg"].to_numpy(dtype=float) >= COMMON_ELEV_DEG))
    return {"pass_id": p.pass_id, "station": station.name, "min_slant_km": float(slant[i]),
            "icao24": p.icao24, "type_code": p.type_code, "cpa_sound_ts": int(t[i]),
            "cls_core_start": cs, "cls_core_end": ce, "in5_start": n5, "in5_end": x5,
            "c5_start": c5, "c5_end": y5}


def truth_extras(passes: pd.DataFrame, tracks_1s: pd.DataFrame, station: Station, temp_c: float,
                 delta_s: float, cfg: Config) -> pd.DataFrame:
    """Per pass of `station` truth_passes keeps (airborne PROP/JET/HELI coming within its
    arrival radius): pass_id, station, min_slant_km and EXTRA_COLS. cpa_sound_ts is the sound
    second of minimum slant; cls_core_* the first/last sound second within core_km[cls] (PROP
    also at elevation >= elev_cutoff_deg, so its truth core; JET and HELI with no cut); in5_*
    within NEAR_KM; c5_* within NEAR_KM at elevation >= COMMON_ELEV_DEG; -1 if never."""
    own = passes[(passes["station"] == station.name) & passes["airborne"].astype(bool)
                 & passes["cls"].isin(_TRUTH_CLASSES)]
    by_icao = dict(tuple(tracks_1s.groupby("icao24")))
    rows = [r for p in own.itertuples(index=False)
            if (r := _extras_row(p, by_icao.get(p.icao24), station, temp_c, delta_s, cfg))]
    return pd.DataFrame(rows, columns=["pass_id", "station", "min_slant_km", *EXTRA_COLS])


def segment_days(segs: Iterable[ScoredSegment]) -> dict[date, set[str]]:
    """The stations each UTC day of the segments' seconds touches. A slot without sound has no
    segment, so for the truth's own station-days use the runner's slots (`stage0.runner_days`)."""
    out: dict[date, set[str]] = {}
    for s in segs:
        if len(s.ts):
            first, last = day_of(int(s.ts[0])), day_of(int(s.ts[-1]))
            for i in range((last - first).days + 1):
                out.setdefault(first + timedelta(days=i), set()).add(s.station)
    return out


def enrich_truth(truth: pd.DataFrame, days: dict[date, set[str]], cfg: Config,
                 passes: pd.DataFrame, delta: dict[str, float]) -> pd.DataFrame:
    """`truth` (a cached truth view) with EXTRA_COLS, recomputed from each day's tracks for the
    stations of `days` (the station-days its slots touch), as `run.truth_views` built it (a pass
    over midnight keeps its later copy). Raises ValueError if a pass gets no extras or its
    min_slant_km differs from the cached one: the cache and the tracks, passes or station-days
    then differ."""
    parts = []
    for day, stations in sorted(days.items()):
        lo, hi = day_start(day) - TRACK_LEAD_S, day_start(day) + DAY_S
        near = passes[(passes["end_ts"] >= lo) & (passes["start_ts"] < hi)]
        tracks, env = load_day_inputs(cfg, day, sorted(stations), delta)
        parts += [truth_extras(near, tracks, cfg.stations[st], temp_c, delta_s, cfg)
                  for st, (temp_c, delta_s) in env.items()]
    parts = [p for p in parts if len(p)]
    ex = (pd.concat(parts, ignore_index=True).drop_duplicates(_KEY, keep="last")
          if parts else pd.DataFrame(columns=["pass_id", "station", "min_slant_km", *EXTRA_COLS]))
    out = truth.merge(ex, on=_KEY, how="left", suffixes=("", "_x"), validate="one_to_one")
    missing = out["cpa_sound_ts"].isna()
    if missing.any():
        raise ValueError(f"{int(missing.sum())} truth passes got no extras (first "
                         f"{out.loc[missing, 'pass_id'].iloc[0]}): tracks or passes changed")
    if not np.array_equal(out["min_slant_km"].to_numpy(float), out["min_slant_km_x"].to_numpy(float)):
        raise ValueError("recomputed min_slant_km differs from the cached truth: the cache and "
                         "the tracks or passes come from different builds")
    ints = ["cpa_sound_ts", "cls_core_start", "cls_core_end", "in5_start", "in5_end"]
    return out.drop(columns="min_slant_km_x").astype(dict.fromkeys(ints, np.int64))


def sky_busy(cfg: Config, segs: list[ScoredSegment], delta: dict[str, float],
             km: float = 10.0) -> dict[str, np.ndarray]:
    """Per station, the sorted sound seconds of the segments' days at which any aircraft of the
    day's 1-s tracks (any class, on the ground too) is within `km`: the complement is the
    empty sky of `attribution.fa_rate_counts`."""
    parts: dict[str, list[np.ndarray]] = {}
    for day, stations in sorted(segment_days(segs).items()):
        tracks, env = load_day_inputs(cfg, day, sorted(stations), delta)
        for st, (temp_c, delta_s) in env.items():
            app = apparent_geometry(tracks, cfg.stations[st], temp_c, delta_s)
            t = app["ts_sound"].to_numpy(dtype=np.int64)[app["slant_km"].to_numpy() <= km]
            parts.setdefault(st, []).append(t[(t >= day_start(day)) & (t < day_start(day) + DAY_S)])
    return {st: np.unique(np.concatenate(p)) for st, p in parts.items()}


def overlap_any(starts: np.ndarray, ends: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """bool per query [lo_i, hi_i]: some interval [starts_j, ends_j] (inclusive) overlaps it."""
    lo, hi = np.asarray(lo, dtype=np.int64), np.asarray(hi, dtype=np.int64)
    if len(starts) == 0:
        return np.zeros(lo.shape, dtype=bool)
    order = np.argsort(starts, kind="stable")
    s = np.asarray(starts, dtype=np.int64)[order]
    reach = np.maximum.accumulate(np.asarray(ends, dtype=np.int64)[order])
    k = np.searchsorted(s, hi, "right")  # intervals starting at or before hi
    return (k > 0) & (reach[np.maximum(k - 1, 0)] >= lo)


def causal_window(truth: pd.DataFrame, cfg: Config,
                  tol_s: int = CAUSAL_TOL_S) -> tuple[np.ndarray, np.ndarray]:
    """[cpa_sound_ts - tol_s, cpa_sound_ts + window_s + tol_s] per truth row: scores are stamped
    at the window end, so a pass's score peaks between CPA_sound and CPA_sound + window_s."""
    cpa = truth["cpa_sound_ts"].to_numpy(dtype=np.int64)
    return cpa - tol_s, cpa + cfg.window_s + tol_s


def event_hits(events: list[Event], truth: pd.DataFrame, cfg: Config,
               tol_s: int = CAUSAL_TOL_S) -> tuple[np.ndarray, np.ndarray]:
    """(core hit, causal hit) per truth row. Core: an event of its station overlaps
    [arr_start - match_tol_s, arr_end + match_tol_s], evaluate's hit; causal: an event overlaps
    `causal_window` (an overlap, not the peak second)."""
    core, causal = np.zeros(len(truth), dtype=bool), np.zeros(len(truth), dtype=bool)
    st = truth["station"].to_numpy(dtype=object)
    c_lo, c_hi = causal_window(truth, cfg, tol_s)
    a_lo = truth["arr_start"].to_numpy(dtype=np.int64) - cfg.match_tol_s
    a_hi = truth["arr_end"].to_numpy(dtype=np.int64) + cfg.match_tol_s
    for station in set(st):
        evs = [e for e in events if e.station == station]
        s = np.array([e.start_ts for e in evs], dtype=np.int64)
        e = np.array([e.end_ts for e in evs], dtype=np.int64)
        rows = st == station
        core[rows] = overlap_any(s, e, a_lo[rows], a_hi[rows])
        causal[rows] = overlap_any(s, e, c_lo[rows], c_hi[rows])
    return core, causal


def peak_offsets(truth: pd.DataFrame, segs: list[ScoredSegment]) -> np.ndarray:
    """Per truth row: the second of its station's highest finite score inside its arrival
    interval minus cpa_sound_ts; NaN for non-core rows or no finite score. Ties take the first
    second: on a saturated plateau that is the plateau's start, which biases the offsets early
    (the causal hit is an overlap and does not depend on it).
    The check behind the causal window's tolerance (plan section 5)."""
    out = np.full(len(truth), np.nan)
    by_station = {}
    for st in {s.station for s in segs}:
        ts = np.concatenate([s.ts for s in segs if s.station == st])
        sc = np.concatenate([s.scores for s in segs if s.station == st]).astype(np.float64)
        order = np.argsort(ts, kind="stable")
        by_station[st] = (ts[order], np.where(np.isfinite(sc[order]), sc[order], -np.inf))
    for i in np.flatnonzero(truth["core"].to_numpy(dtype=bool)):
        ts, sc = by_station.get(truth["station"].iat[i], (np.zeros(0, np.int64), np.zeros(0)))
        a = np.searchsorted(ts, truth["arr_start"].iat[i], "left")
        b = np.searchsorted(ts, truth["arr_end"].iat[i], "right")
        if b > a and np.isfinite(sc[a:b].max()):
            out[i] = ts[a + int(np.argmax(sc[a:b]))] - truth["cpa_sound_ts"].iat[i]
    return out


def is_audible(truth: pd.DataFrame, inaudible: pd.DataFrame | None) -> np.ndarray:
    """False for core passes inaudible.parquet lists (same station and icao24, its [start_ts,
    end_ts] overlapping the pass's core seconds), True otherwise. The audible-only recall drops
    those passes from its denominator; matching and thresholds are unchanged."""
    out = np.ones(len(truth), dtype=bool)
    if inaudible is None or inaudible.empty:
        return out
    icao = truth["pass_id"].str.split("|").str[1].to_numpy(dtype=object)
    core = truth["core"].to_numpy(dtype=bool)
    for i in np.flatnonzero(core):
        rows = inaudible[(inaudible["station"] == truth["station"].iat[i])
                         & (inaudible["icao24"] == icao[i])]
        if ((rows["start_ts"] <= truth["core_end"].iat[i])
                & (rows["end_ts"] >= truth["core_start"].iat[i])).any():
            out[i] = False
    return out


def scorable(truth: pd.DataFrame, segs: list[ScoredSegment], cfg: Config) -> np.ndarray:
    """evaluate's scorable flag per truth row (enough finite seconds); threshold-free."""
    return pass_outcomes(pd.DataFrame(columns=MATCH_COLS), truth, segs, cfg)["scorable"].to_numpy()


def pass_table(events: list[Event], truth: pd.DataFrame, segs: list[ScoredSegment], cfg: Config,
               audible: np.ndarray | None = None, scorable_: np.ndarray | None = None,
               tol_s: int = CAUSAL_TOL_S) -> pd.DataFrame:
    """truth with scorable, detected (recall_core's hit), causal and audible per pass.
    `audible` and `scorable_` (threshold-free) may be passed in to skip recomputing them."""
    core, causal = event_hits(events, truth, cfg, tol_s)
    return truth.assign(
        scorable=scorable(truth, segs, cfg) if scorable_ is None else scorable_,
        detected=core, causal=causal,
        audible=np.ones(len(truth), dtype=bool) if audible is None else audible)


def recall_counts(pt: pd.DataFrame) -> dict[str, int]:
    """Counts behind recall_core, causal recall and their audible-only versions over the
    scorable core passes of a `pass_table`."""
    base = pt[pt["core"].astype(bool) & pt["scorable"].astype(bool)]
    aud = base[base["audible"]]
    return {"n_core": len(base), "n_core_hit": int(base["detected"].sum()),
            "n_causal_hit": int(base["causal"].sum()), "n_audible": len(aud),
            "n_audible_hit": int(aud["detected"].sum()),
            "n_audible_causal_hit": int(aud["causal"].sum())}


RECALLS = (("recall_core", "n_core_hit", "n_core"), ("recall_causal", "n_causal_hit", "n_core"),
           ("recall_audible_core", "n_audible_hit", "n_audible"),
           ("recall_audible_causal", "n_audible_causal_hit", "n_audible"))


def with_recalls(counts: pd.DataFrame) -> pd.DataFrame:
    """`counts` (columns of recall_counts, summed as wanted) with each recall and its Wilson 95%
    interval. Fractional counts (means over draws) are rounded for the interval only."""
    new = {}
    for name, k, n in RECALLS:
        kk, nn = counts[k].to_numpy(float), counts[n].to_numpy(float)
        ci = [wilson_interval(round(a), round(b)) for a, b in zip(kk, nn, strict=True)]
        new |= {name: np.where(nn > 0, kk / np.where(nn > 0, nn, 1), np.nan),
                f"{name}_lo": [c[0] for c in ci], f"{name}_hi": [c[1] for c in ci]}
    return counts.assign(**new)


def flight_ids(truth: pd.DataFrame, gap_s: int) -> np.ndarray:
    """int per row: rows of one icao24 whose cpa_sound_ts follow each other within gap_s
    (cfg.pass_gap_s: both stations' passes of one passage, 3.7 km apart) share an id."""
    order = np.lexsort((truth["cpa_sound_ts"].to_numpy(np.int64),
                        truth["icao24"].to_numpy(dtype=str)))
    icao = truth["icao24"].to_numpy(dtype=str)[order]
    cpa = truth["cpa_sound_ts"].to_numpy(np.int64)[order]
    new = np.ones(len(order), dtype=bool)
    new[1:] = (icao[1:] != icao[:-1]) | (np.diff(cpa) > gap_s)
    out = np.empty(len(order), dtype=np.int64)
    out[order] = np.cumsum(new) - 1
    return out


def week_of(ts: np.ndarray) -> np.ndarray:
    """Monday (ISO date string) of each epoch second's UTC day: the study-week key."""
    days = np.asarray(ts, dtype=np.int64) // DAY_S
    monday = days - (days + 3) % 7  # 1970-01-01 was a Thursday
    return np.array([(date(1970, 1, 1) + timedelta(days=int(d))).isoformat() for d in monday],
                    dtype=object)
