"""Frame labels at emission time, from ADS-B flight data (see report/6_results_guide.md#terms).

For each station and each second t of a UTC day (the time the station heard the sound), every aircraft is placed
at its emission time t_e, the solution of t_e = t - r(t_e)/c, found by fixed-point iteration (it converges because
aircraft fly slower than sound). r is the slant range in local east-north-up coordinates of the station, with the
track interpolated linearly between ADS-B positions, and c = 331.3 + 0.606·T (T in °C, from the meteo grid).

Three zones: positive if a propeller aircraft is inside the detection sphere and at least `min_elevation_deg` above
the horizon of the station; else don't-care if a propeller aircraft or an aircraft of unknown type is within the far
radius, or a track of either starts or ends within the far radius less than `track_edge_dc_s` seconds away, or the
flight data has a hole (`flight_data_holes`); else negative.

Objects on the ground (aircraft and airport vehicles) are ignored everywhere: labels, distances and passages only use
airborne positions (R69). Geneva airport lies 8 to 10 km from the stations.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from acras_v2.aircraft_types import HELICOPTER, JET, PROPELLER, UNKNOWN, TypeTable, engine_of
from acras_v2.api import RawCache, day_start
from acras_v2.config import (
    DETECTION_RADIUS_M,
    FAR_RADIUS_M,
    MAX_TRACK_GAP_S,
    MIN_ELEVATION_DEG,
    SECONDS_PER_DAY,
)
from acras_v2.meteo import at_seconds
from acras_v2.schema import AIRCRAFT_COLUMNS, DONT_CARE, LABEL_COLUMNS, NEGATIVE, PASSAGE_COLUMNS, POSITIVE

EARTH_RADIUS_M = 6_371_000.0
ISA_QNH_HPA = 1013.25

# Bump when the label logic changes, so that stored per-day results are recomputed.
# 1: first build. 2: OpenSky fallback for type codes unknown to Doc 8643, prop_air_dist_m column,
# per-aircraft table. 3: objects on the ground ignored (prop_air_dist_m dropped, ground_only_dc -> ground_ignored).
# 4: positives need an elevation of at least 5° (prop_elev_deg and elev_closest_deg added).
# 5: don't-care in the holes of the flight data (R88).
LABELS_VERSION = 5


@dataclass(frozen=True)
class LabelConfig:
    detection_radius_m: float = DETECTION_RADIUS_M
    far_radius_m: float = FAR_RADIUS_M
    min_elevation_deg: float = MIN_ELEVATION_DEG  # -90 gives the rule without elevation
    max_track_gap_s: float = MAX_TRACK_GAP_S
    track_edge_dc_s: float = 60.0  # don't-care before a track starts / after it ends inside the far radius
    consider_radius_m: float = 12_000.0  # aircraft never closer than this horizontally are skipped
    m_per_hpa: float = 8.3  # barometric altitude correction near sea level (ISA)
    default_temp_c: float = 10.0
    fixed_point_iterations: int = 8
    flight_hole_min_s: float | None = (
        600.0  # no position of any aircraft for this long: a hole in the data (None: no check)
    )
    flight_hole_utc_hours: tuple[int, int] = (5, 21)  # only between these UTC hours: at night an empty sky is normal


@dataclass
class Track:
    icao24: str
    type_designator: str | None
    description: str | None
    cls: str
    adsb_type_code: str | None  # most frequent type code sent over ADS-B, before any lookup
    type_source: str  # how the class was found (aircraft_types.SOURCE_*)
    t: np.ndarray  # UNIX seconds of the positions, increasing
    lat: np.ndarray
    lon: np.ndarray
    alt: np.ndarray  # metres above sea level (NaN if unknown)
    on_ground: np.ndarray
    sources: Counter = field(default_factory=Counter)


def load_flight_rows(cache: RawCache, day: date) -> list[dict]:
    """Flight rows of the day, plus the last hour of the previous day (sound heard after midnight left before)."""
    rows: list[dict] = []
    prev = day - timedelta(days=1)
    for d, hours in ((prev, [23]), (day, range(24))):
        for h in hours:
            p = cache.flights(d, h)
            if p.exists():
                rows.extend(RawCache.read_json(p))
    return rows


def flight_hours_cached(cache: RawCache, day: date) -> int:
    return sum(cache.flights(day, h).exists() for h in range(24))


def build_tracks(
    rows: list[dict],
    types: TypeTable,
    qnh_hpa_at=None,
    m_per_hpa: float = 8.3,
) -> list[Track]:
    """One track per aircraft from raw flight rows: de-duplicated positions, corrected altitude, class."""
    if not rows:
        return []
    df = pd.DataFrame(rows)
    for col in ("positionDateTime", "dateTime", "baroAltitudeM", "geoAltitudeM", "onGround", "icaoTypeCode", "source"):
        if col not in df:
            df[col] = None
    tpos = df["positionDateTime"].fillna(df["dateTime"])
    df["t"] = pd.to_datetime(tpos, utc=True, format="ISO8601").map(pd.Timestamp.timestamp)
    df = df.dropna(subset=["t", "latitude", "longitude"])
    df = df.drop_duplicates(subset=["icao24", "t"], keep="last").sort_values(["icao24", "t"])
    baro = pd.to_numeric(df["baroAltitudeM"], errors="coerce").to_numpy(dtype=float)
    geo = pd.to_numeric(df["geoAltitudeM"], errors="coerce").to_numpy(dtype=float)
    t = df["t"].to_numpy(dtype=float)
    if qnh_hpa_at is not None:
        baro = baro + (qnh_hpa_at(t) - ISA_QNH_HPA) * m_per_hpa
    alt = np.where(np.isfinite(baro), baro, geo)
    df["alt"] = alt
    df["on_ground"] = df["onGround"].fillna(False).astype(bool)
    tracks = []
    for icao24, g in df.groupby("icao24", sort=False):
        codes = g["icaoTypeCode"].dropna()
        code = codes.mode().iloc[0] if len(codes) else None
        info = types.lookup(icao24, code)
        tracks.append(
            Track(
                icao24=icao24,
                type_designator=info.designator,
                description=info.description,
                cls=info.cls,
                adsb_type_code=code,
                type_source=info.source,
                t=g["t"].to_numpy(dtype=float),
                lat=g["latitude"].to_numpy(dtype=float),
                lon=g["longitude"].to_numpy(dtype=float),
                alt=g["alt"].to_numpy(dtype=float),
                on_ground=g["on_ground"].to_numpy(dtype=bool),
                sources=Counter(g["source"].dropna()),
            )
        )
    return tracks


def to_enu(track: Track, station: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Local east-north-up coordinates (m) of the track around a station (flat-earth, fine within ~15 km)."""
    lat0, lon0, alt0 = station["latitude"], station["longitude"], station["altitude"]
    k = math.pi / 180 * EARTH_RADIUS_M
    e = (track.lon - lon0) * k * math.cos(math.radians(lat0))
    n = (track.lat - lat0) * k
    alt = track.alt.copy()
    alt[track.on_ground] = alt0  # on the ground: same height as the station
    if np.isnan(alt).any():  # fill missing altitudes along the track, else assume station height
        ok = np.isfinite(alt)
        alt = np.interp(track.t, track.t[ok], alt[ok]) if ok.any() else np.full_like(alt, alt0)
    return e, n, alt - alt0


def segments(t: np.ndarray, max_gap_s: float) -> list[tuple[int, int]]:
    """Index ranges [a, b] of consecutive positions closer than max_gap_s in time."""
    if len(t) == 0:
        return []
    cuts = np.flatnonzero(np.diff(t) > max_gap_s)
    starts = np.r_[0, cuts + 1]
    ends = np.r_[cuts, len(t) - 1]
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def emission_ranges(
    ts: np.ndarray,
    e: np.ndarray,
    n: np.ndarray,
    u: np.ndarray,
    t_recv: np.ndarray,
    c: np.ndarray,
    iterations: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Slant range at emission time for each reception time: fixed-point iteration t_e <- t - r(t_e)/c.

    Positions are interpolated linearly between ts and held constant outside (callers keep t_e inside).
    Returns (r, t_e).
    """
    te = t_recv.astype(float).copy()
    r = np.zeros_like(te)
    for _ in range(iterations):
        x, y, z = np.interp(te, ts, e), np.interp(te, ts, n), np.interp(te, ts, u)
        r = np.sqrt(x * x + y * y + z * z)
        te = t_recv - r / c
    return r, te


def elevation_deg(u: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Angle above the horizon of the station, from the height above it and the slant range."""
    return np.degrees(np.arcsin(np.clip(u / np.maximum(r, 1.0), -1.0, 1.0)))


def flight_data_holes(times: list[np.ndarray], t0: int, min_s: float, hours: tuple[int, int]) -> np.ndarray:
    """(86,400,) True in the stretches of at least min_s without a position of any aircraft, between the two UTC hours:
    the flight data stopped and nobody knows what flew. At night an empty sky is normal, so nothing is marked."""
    out = np.zeros(SECONDS_PER_DAY, dtype=bool)
    lo, hi = hours[0] * 3600, hours[1] * 3600
    t = np.sort(np.concatenate([*times, [t0 + lo, t0 + hi]]) - t0)
    t = t[(t >= lo) & (t <= hi)]
    for i in np.flatnonzero(np.diff(t) >= min_s):
        out[int(math.ceil(t[i])) : int(math.floor(t[i + 1])) + 1] = True
    out[hi:] = False
    return out


@dataclass
class StationDayResult:
    labels: pd.DataFrame
    passages: pd.DataFrame
    stats: dict
    aircraft: pd.DataFrame  # one row per aircraft heard during the day within consider_radius_m (audit)


def label_station_day(
    tracks: list[Track],
    station_name: str,
    station: dict,
    day: date,
    temp_c: np.ndarray | None = None,
    cfg: LabelConfig | None = None,
) -> StationDayResult:
    """Label table, passage table and summary numbers for one station and one UTC day."""
    cfg = cfg or LabelConfig()
    t0 = int(day_start(day).timestamp())
    secs = t0 + np.arange(SECONDS_PER_DAY, dtype=np.int64)
    c_all = 331.3 + 0.606 * (temp_c if temp_c is not None else np.full(SECONDS_PER_DAY, cfg.default_temp_c))

    inf = np.full(SECONDS_PER_DAY, np.inf)
    near = {k: inf.copy() for k in (PROPELLER, JET, HELICOPTER, UNKNOWN)}  # airborne positions only
    edge_dc = np.zeros(SECONDS_PER_DAY, dtype=bool)
    ground_dc = np.zeros(SECONDS_PER_DAY, dtype=bool)  # would be don't-care if objects on the ground counted
    near_elev = np.full(SECONDS_PER_DAY, np.nan)  # elevation of the nearest propeller aircraft
    prop_runs: list[tuple[Track, np.ndarray, np.ndarray, np.ndarray]] = []  # (track, seconds, ranges, elevations)
    n_no_alt = 0
    intervals: list[float] = []
    sources: Counter = Counter()
    in_sphere: Counter = Counter()  # aircraft per class that come inside the detection sphere
    aircraft_rows: list[dict] = []

    for tr in tracks:
        e, n, u = to_enu(tr, station)
        if np.min(np.hypot(e, n)) > cfg.consider_radius_m:
            continue
        if np.isnan(tr.alt[~tr.on_ground]).all() and (~tr.on_ground).any():
            n_no_alt += 1
        idx_all, r_all, elev_all, ground_all = [], [], [], []
        for a, b in segments(tr.t, cfg.max_track_gap_s):
            ts, es, ns, us = tr.t[a : b + 1], e[a : b + 1], n[a : b + 1], u[a : b + 1]
            r_first, r_last = (
                math.sqrt(es[0] ** 2 + ns[0] ** 2 + us[0] ** 2),
                math.sqrt(es[-1] ** 2 + ns[-1] ** 2 + us[-1] ** 2),
            )
            c_mid = float(np.median(c_all))
            lo, hi = ts[0] + r_first / c_mid, ts[-1] + r_last / c_mid
            recv = np.arange(math.ceil(lo), math.floor(hi) + 1, dtype=np.int64)
            if len(recv) == 0:  # a single position: heard at one second
                recv = np.array([round(lo)], dtype=np.int64)
            recv = recv[(recv >= t0) & (recv < t0 + SECONDS_PER_DAY)]
            if len(recv) > 0:
                k = recv - t0
                r, te = emission_ranges(ts, es, ns, us, recv.astype(float), c_all[k], cfg.fixed_point_iterations)
                ground = tr.on_ground[a : b + 1][np.clip(np.searchsorted(ts, te), 0, len(ts) - 1)]
                idx_all.append(k)
                r_all.append(r)
                elev_all.append(elevation_deg(np.interp(te, ts, us), r))
                ground_all.append(ground)
            if tr.cls in (PROPELLER, UNKNOWN) and cfg.track_edge_dc_s > 0:
                airborne_edges = (not tr.on_ground[a], not tr.on_ground[b])
                for (edge_r, edge_t, sign), airborne in zip(
                    ((r_first, lo, -1), (r_last, hi, +1)), airborne_edges, strict=True
                ):
                    if edge_r < cfg.far_radius_m:
                        span = cfg.track_edge_dc_s
                        lo_e, hi_e = (edge_t - span, edge_t) if sign < 0 else (edge_t, edge_t + span)
                        i0 = int(np.clip(math.floor(lo_e) - t0, 0, SECONDS_PER_DAY))
                        i1 = int(np.clip(math.ceil(hi_e) - t0 + 1, 0, SECONDS_PER_DAY))
                        (edge_dc if airborne else ground_dc)[i0:i1] = True
        if not idx_all:
            continue
        k = np.concatenate(idx_all)
        r = np.concatenate(r_all)
        elev = np.concatenate(elev_all)
        ground = np.concatenate(ground_all)
        aircraft_rows.append(
            {
                "station": station_name,
                "icao24": tr.icao24,
                "adsb_type_code": tr.adsb_type_code,
                "type_designator": tr.type_designator,
                "description": tr.description,
                "cls": tr.cls,
                "engine": engine_of(tr.description) if tr.cls == PROPELLER else None,
                "type_source": tr.type_source,
                "min_dist_m": float(r.min()),
                "min_dist_air_m": float(r[~ground].min()) if (~ground).any() else float("nan"),
                "heard_s": int(len(np.unique(k))),
            }
        )
        if tr.cls in (PROPELLER, UNKNOWN):
            ground_dc[k[ground & (r < cfg.far_radius_m)]] = True
        k, r, elev = k[~ground], r[~ground], elev[~ground]
        if len(k) == 0:  # never airborne
            continue
        if tr.cls == PROPELLER:
            closer = r < near[PROPELLER][k]
            near_elev[k[closer]] = elev[closer]
        np.minimum.at(near[tr.cls], k, r)
        if r.min() < cfg.detection_radius_m:
            in_sphere[tr.cls] += 1
        if r.min() < cfg.far_radius_m:
            sources.update(tr.sources)
            air = ~tr.on_ground
            if air.sum() > 1:
                intervals.extend(np.diff(tr.t[air]).tolist())
        if tr.cls == PROPELLER:
            order = np.argsort(k)
            prop_runs.append((tr, k[order], r[order], elev[order]))

    # --- three zones
    R5, RF = cfg.detection_radius_m, cfg.far_radius_m
    pos = np.zeros(SECONDS_PER_DAY, dtype=bool)
    for _, k, r, elev in prop_runs:
        pos[k[(r < R5) & (elev >= cfg.min_elevation_deg)]] = True
    hole = np.zeros(SECONDS_PER_DAY, dtype=bool)
    if cfg.flight_hole_min_s is not None:
        hole = flight_data_holes([tr.t for tr in tracks], t0, cfg.flight_hole_min_s, cfg.flight_hole_utc_hours)
    dc = ~pos & ((near[PROPELLER] < RF) | (near[UNKNOWN] < RF) | edge_dc | hole)
    ground_ignored = ground_dc & ~pos & ~dc
    label = np.full(SECONDS_PER_DAY, NEGATIVE, dtype=np.int8)
    label[dc] = DONT_CARE
    label[pos] = POSITIVE

    # --- passages: runs of consecutive positive seconds of one propeller aircraft
    passage_rows = []
    best = np.full(SECONDS_PER_DAY, np.inf)
    pid = np.full(SECONDS_PER_DAY, -1, dtype=np.int32)
    for tr, k, r, elev in prop_runs:
        ok = (r < R5) & (elev >= cfg.min_elevation_deg)
        inside, r_in, elev_in = k[ok], r[ok], elev[ok]
        if len(inside) == 0:
            continue
        cuts = np.flatnonzero(np.diff(inside) > 1)
        for a, b in zip(np.r_[0, cuts + 1], np.r_[cuts, len(inside) - 1], strict=True):
            this = len(passage_rows)
            ks, rs, els = inside[a : b + 1], r_in[a : b + 1], elev_in[a : b + 1]
            passage_rows.append(
                {
                    "station": station_name,
                    "passage_id": this,
                    "icao24": tr.icao24,
                    "type_designator": tr.type_designator,
                    "description": tr.description,
                    "engine": engine_of(tr.description),
                    "start_t": int(t0 + ks[0]),
                    "end_t": int(t0 + ks[-1]),
                    "duration_s": int(ks[-1] - ks[0] + 1),
                    "min_dist_m": float(rs.min()),
                    "elev_closest_deg": float(els[rs.argmin()]),
                    "truncated": bool(ks[0] == 0 or ks[-1] == SECONDS_PER_DAY - 1),
                }
            )
            better = rs < best[ks]
            best[ks[better]] = rs[better]
            pid[ks[better]] = this
            near_elev[ks[better]] = els[better]  # positive seconds: elevation of the aircraft of passage_id

    def f32(x: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(x), x, np.nan).astype(np.float32)

    any_near = np.minimum.reduce([near[k] for k in near])
    labels = pd.DataFrame(
        {
            "station": station_name,
            "t": secs,
            "label": label,
            "passage_id": pid,
            "prop_dist_m": f32(near[PROPELLER]),
            "prop_elev_deg": f32(near_elev),
            "any_dist_m": f32(any_near),
            "jet_dist_m": f32(near[JET]),
            "heli_dist_m": f32(near[HELICOPTER]),
            "unknown_dist_m": f32(near[UNKNOWN]),
            "ground_ignored": ground_ignored,
        },
        columns=list(LABEL_COLUMNS),
    )
    passages = pd.DataFrame(passage_rows, columns=list(PASSAGE_COLUMNS))
    passages = passages.astype(
        {"passage_id": "int32", "duration_s": "int32", "min_dist_m": "float32", "elev_closest_deg": "float32"}
    )

    stats = {
        "station": station_name,
        "day": day.isoformat(),
        "labels_version": LABELS_VERSION,
        "far_radius_m": float(RF),
        "min_elevation_deg": float(cfg.min_elevation_deg),
        "n_positive": int(pos.sum()),
        "n_dont_care": int(dc.sum()),
        "n_negative": int((label == NEGATIVE).sum()),
        "n_dc_low": int((dc & (near[PROPELLER] < R5)).sum()),  # inside the sphere, below the minimum elevation
        "n_dc_unknown_only": int((dc & (near[UNKNOWN] < RF) & ~(near[PROPELLER] < RF) & ~edge_dc).sum()),
        "n_dc_edge_only": int((dc & edge_dc & ~(near[PROPELLER] < RF) & ~(near[UNKNOWN] < RF)).sum()),
        "n_ground_ignored": int(ground_ignored.sum()),
        "n_flight_hole": int(hole.sum()),
        "n_passages": len(passage_rows),
        "n_passages_piston": sum(p["engine"] == "piston" for p in passage_rows),
        "n_passages_turboprop": sum(p["engine"] == "turboprop" for p in passage_rows),
        "n_passages_electric": sum(p["engine"] == "electric" for p in passage_rows),
        "n_jet_seconds_in_sphere": int((near[JET] < R5).sum()),
        "n_heli_seconds_in_sphere": int((near[HELICOPTER] < R5).sum()),
        "n_jets_in_sphere": in_sphere[JET],
        "n_helicopters_in_sphere": in_sphere[HELICOPTER],
        "n_unknown_in_sphere": in_sphere[UNKNOWN],
        "n_aircraft_no_altitude": n_no_alt,
        "median_update_interval_s": float(np.median(intervals)) if intervals else float("nan"),
        "sources": dict(sources),
    }
    aircraft = pd.DataFrame(aircraft_rows, columns=list(AIRCRAFT_COLUMNS))
    return StationDayResult(labels=labels, passages=passages, stats=stats, aircraft=aircraft)


def temperature_seconds(series: pd.DataFrame, day: date, default: float) -> np.ndarray:
    t0 = day_start(day).timestamp()
    return at_seconds(series, "temperature_2m", t0 + np.arange(SECONDS_PER_DAY, dtype=float), default)


def qnh_function(series: pd.DataFrame):
    def f(t: np.ndarray) -> np.ndarray:
        return at_seconds(series, "pressure_msl", np.asarray(t, dtype=float), ISA_QNH_HPA)

    return f
