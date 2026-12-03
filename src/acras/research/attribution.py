"""X1 tools (plan sections 4 and 6, gate G1), for val caches: false-alarm attribution, the
local-shift null, oracle ceilings U / U_core / C / E, and false-alarm rates by sky state.

Every threshold here is re-chosen with `threshold_for_far`'s scan (`choose_thresholds`), the
false alarms an oracle removes not counted.
"""

from collections import Counter
from collections.abc import Callable

import numpy as np
import pandas as pd

from acras.aircraft_types import AircraftClass
from acras.config import Config
from acras.evaluate import (
    MATCH_COLS,
    Event,
    ScoredSegment,
    _match_event,
    _station_seconds,
    events_from_scores,
    is_daytime,
    poisson_interval,
    threshold_candidates,
    wilson_interval,
)
from acras.labels import DAY_S, HOUR_S
from acras.research.truth import (
    NEAR_KM,
    causal_window,
    overlap_any,
    pass_table,
    recall_counts,
    scorable,
)

FA_OUTCOMES = ("false_alarm", "wrong_type")
_DETECTED = ("hit", "hit_at_range")
_TYPED_OTHER = (AircraftClass.JET, AircraftClass.HELI)
SHIFT_S = (120, 1800)  # the local shift: +-2 to 30 min
TRIES = 200  # ponytail: candidate draws per event before it is dropped as unplaceable
Remover = Callable[[pd.DataFrame], np.ndarray]


def match_tagged(events: list[Event], truth: pd.DataFrame, segs: list[ScoredSegment],
                 cfg: Config) -> pd.DataFrame:
    """`match_events` (one `evaluate._match_event` call per event) with each row's `event`
    (index into `events`) and, on wrong_type rows, its `kind`: co_hit (its event also hit a PROP
    pass), multi_pass (its event made several wrong_type rows and hit no PROP) or pure."""
    sweep = _station_seconds(segs, lambda s: s.sweep)
    by_station = dict(tuple(truth.groupby("station")))
    rows = []
    for i, ev in enumerate(events):
        got = _match_event(ev, by_station.get(ev.station, truth.iloc[:0]), sweep.get(ev.station),
                           cfg)
        outs = [r["outcome"] for r in got]
        kind = ("co_hit" if any(o in _DETECTED for o in outs)
                else "multi_pass" if outs.count("wrong_type") > 1 else "pure")
        rows += [{**r, "event": i, "kind": kind if r["outcome"] == "wrong_type" else None}
                 for r in got]
    return pd.DataFrame(rows, columns=[*MATCH_COLS, "event", "kind"]).sort_values(
        "start_ts", kind="stable", ignore_index=True)


def fa_counts(tagged: pd.DataFrame) -> dict[str, int]:
    """Events and rows of a `match_tagged` frame by outcome and wrong_type kind."""
    o, k = tagged["outcome"], tagged["kind"]
    return {"n_events": int(tagged["event"].nunique()), "n_fa_rows": int(o.isin(FA_OUTCOMES).sum()),
            "n_false_alarm": int((o == "false_alarm").sum()),
            "n_wrong_type": int((o == "wrong_type").sum()), "n_co_hit": int((k == "co_hit").sum()),
            "n_multi_pass": int((k == "multi_pass").sum()), "n_pure": int((k == "pure").sum()),
            "n_untracked": int((o == "untracked").sum())}


def fa_events(tagged: pd.DataFrame, events: list[Event], cfg: Config) -> list[Event]:
    """The false-alarm events the null shifts: daytime start, some false_alarm or wrong_type row,
    no PROP hit (an event that hit a PROP is a hit; its co-hit rows stay where they are)."""
    fa = set(tagged.loc[tagged["outcome"].isin(FA_OUTCOMES), "event"])
    hit = set(tagged.loc[tagged["outcome"].isin(_DETECTED), "event"])
    return [e for i, e in enumerate(events)
            if i in fa and i not in hit and bool(is_daytime(e.start_ts, cfg))]


def events_at(segs: list[ScoredSegment], th: float, cfg: Config) -> list[Event]:
    return [e for s in segs for e in events_from_scores(s, th, cfg)]


def candidates(segs: list[ScoredSegment], cfg: Config) -> np.ndarray:
    """threshold_for_far's candidates, highest first."""
    return np.unique(threshold_candidates(np.concatenate([s.scores for s in segs]), cfg))[::-1]


def day_hours(segs: list[ScoredSegment], cfg: Config) -> float:
    return sum(int((np.isfinite(s.scores) & is_daytime(s.ts, cfg)).sum()) for s in segs) / HOUR_S


def choose_thresholds(segs: list[ScoredSegment], truth: pd.DataFrame, cfg: Config,
                      removers: dict[str, Remover]) -> dict[str, float]:
    """threshold_for_far (daytime) once per remover, sharing one match per candidate: the lowest
    candidate before daytime FA/h first exceeds max_fa_per_hour, rows the remover marks
    (a bool per `match_tagged` row) not counted. A no-op remover gives threshold_for_far's."""
    hours = day_hours(segs, cfg)
    if hours == 0:
        raise ValueError("no daytime scored seconds to select a threshold on")
    cands = candidates(segs, cfg)
    chosen = dict.fromkeys(removers, float(cands[0]))
    live = set(removers)
    for th in cands:
        rows = match_tagged(events_at(segs, th, cfg), truth, segs, cfg)
        fa = (rows["outcome"].isin(FA_OUTCOMES) & is_daytime(rows["start_ts"], cfg)).to_numpy()
        for name in sorted(live):
            if (fa & ~removers[name](rows)).sum() / hours > cfg.max_fa_per_hour:
                live.discard(name)
            else:
                chosen[name] = float(th)
        if not live:
            break
    return chosen


def _per_station_overlap(rows: pd.DataFrame, st: np.ndarray, lo: np.ndarray,
                         hi: np.ndarray) -> np.ndarray:
    """bool per row: its [start_ts, end_ts] overlaps one of the intervals [lo, hi] of its station."""
    out = np.zeros(len(rows), dtype=bool)
    rs = rows["station"].to_numpy(dtype=object)
    for station in set(rs):
        m, k = rs == station, st == station
        out[m] = overlap_any(lo[k], hi[k], rows["start_ts"].to_numpy()[m],
                             rows["end_ts"].to_numpy()[m])
    return out


def ceiling_removers(truth: pd.DataFrame, cfg: Config, excess_share: float, n_draws: int,
                     seed: int) -> dict[str, Remover]:
    """base (nothing), U (every wrong_type row: each overlaps a JET 10 km / HELI 5 km arrival
    interval +- match_tol_s), U_core (wrong_type rows overlapping their pass's class core, JET
    5 km / HELI 3 km, +- match_tol_s), C (false alarms overlapping the causal window of a
    JET/HELI pass at <= NEAR_KM) and E0..E{n-1} (each pure wrong_type row with probability
    `excess_share`, a fresh draw per candidate and draw)."""
    core_of = dict(zip(truth["pass_id"], zip(truth["cls_core_start"], truth["cls_core_end"],
                                             strict=True), strict=True))
    near = truth[truth["cls"].isin(_TYPED_OTHER) & (truth["min_slant_km"] <= NEAR_KM)]
    c_lo, c_hi = causal_window(near, cfg)
    c_st = near["station"].to_numpy(dtype=object)

    def wrong_type(r: pd.DataFrame) -> np.ndarray:
        return (r["outcome"] == "wrong_type").to_numpy()

    def u_core(r: pd.DataFrame) -> np.ndarray:
        cs, ce = (np.array([core_of.get(p, (-1, -1))[j] for p in r["pass_id"]], dtype=np.int64)
                  for j in (0, 1))
        tol = cfg.match_tol_s
        return wrong_type(r) & (cs >= 0) & (r["start_ts"].to_numpy() <= ce + tol) \
            & (r["end_ts"].to_numpy() >= cs - tol)

    def causal(r: pd.DataFrame) -> np.ndarray:
        return r["outcome"].isin(FA_OUTCOMES).to_numpy() & _per_station_overlap(r, c_st, c_lo, c_hi)

    def thinning(k: int) -> Remover:
        rng = np.random.default_rng([seed, k])
        return lambda r: (r["kind"] == "pure").to_numpy() & (rng.random(len(r)) < excess_share)

    return {"base": lambda r: np.zeros(len(r), dtype=bool), "U": wrong_type, "U_core": u_core,
            "C": causal, **{f"E{k}": thinning(k) for k in range(n_draws)}}


def oracle_ceilings(segs: list[ScoredSegment], truth: pd.DataFrame, cfg: Config,
                    excess_share: float, n_draws: int = 50, seed: int = 0,
                    audible: np.ndarray | None = None) -> pd.DataFrame:
    """One row per ceiling (base, U, U_core, C, E): the re-chosen threshold and the recall
    counts (`recall_counts`) on these segments at it; E's are the means over `n_draws` draws.
    `truth` needs the research extras (`enrich_truth`). The ceiling is a row's recall minus
    base's (pooled over folds by the caller)."""
    th = choose_thresholds(segs, truth, cfg, ceiling_removers(truth, cfg, excess_share, n_draws,
                                                              seed))
    sc = scorable(truth, segs, cfg)
    cache: dict[float, dict[str, int]] = {}

    def counts(t: float) -> dict[str, int]:
        if t not in cache:
            cache[t] = recall_counts(pass_table(events_at(segs, t, cfg), truth, segs, cfg, audible,
                                                sc))
        return cache[t]

    rows = [{"ceiling": c, "threshold": th[c], **counts(th[c])} for c in ("base", "U", "U_core",
                                                                          "C")]
    draws = pd.DataFrame([{"threshold": th[f"E{k}"], **counts(th[f"E{k}"])}
                          for k in range(n_draws)])
    return pd.DataFrame([*rows, {"ceiling": "E", **draws.mean().to_dict()}])


def _place(events: list[Event], segs: list[ScoredSegment], cfg: Config,
           draw: Callable[[np.ndarray, np.ndarray], np.ndarray],
           ok: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]) -> list[Event]:
    """Each event moved to the first of TRIES candidate starts `draw(starts, scored seconds)`
    gives ([n, TRIES]) at which the whole event lies on scored seconds of its station and
    `ok(orig starts, new starts, new ends)` holds; unplaceable events are dropped. Input order."""
    finite = _station_seconds(segs, lambda s: np.isfinite(s.scores))
    placed: dict[int, Event] = {}
    for st in sorted({e.station for e in events}):
        idx = [i for i, e in enumerate(events) if e.station == st]
        sec = finite.get(st, np.zeros(0, dtype=np.int64))
        if sec.size == 0:
            continue
        s = np.array([events[i].start_ts for i in idx], dtype=np.int64)
        n = np.array([events[i].end_ts for i in idx], dtype=np.int64) - s + 1
        new = draw(s, sec)
        end = new + n[:, None] - 1
        good = (np.searchsorted(sec, end, "right") - np.searchsorted(sec, new, "left")
                == n[:, None]) & ok(s[:, None], new, end)
        first = good.argmax(axis=1)
        for j in np.flatnonzero(good.any(axis=1)):
            a = int(new[j, first[j]])
            placed[idx[j]] = Event(st, a, a + int(n[j]) - 1, events[idx[j]].peak)
    return [placed[i] for i in sorted(placed)]


def _same_part(cfg: Config) -> Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """ok(): the moved event lies wholly inside daytime of the original start's day if that
    start is daytime, else wholly inside that day's night."""
    lo_h, hi_h = cfg.day_hours_utc

    def ok(s: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        day0 = s // DAY_S * DAY_S
        dlo, dhi = day0 + lo_h * HOUR_S, day0 + hi_h * HOUR_S
        inside_day = (a >= dlo) & (b < dhi)
        inside_night = (a >= day0) & (b < day0 + DAY_S) & ((b < dlo) | (a >= dhi))
        return np.where(is_daytime(s, cfg), inside_day, inside_night)
    return ok


def shift_events(events: list[Event], segs: list[ScoredSegment], cfg: Config,
                 rng: np.random.Generator) -> list[Event]:
    """The G1 local shift: each event's start moves by a random +-SHIFT_S offset, redrawn until
    the event lies wholly inside daytime of the same day (night if it started at night) and on
    scored seconds; events that cannot be placed in TRIES draws are dropped."""
    def draw(s: np.ndarray, _: np.ndarray) -> np.ndarray:
        shape = (len(s), TRIES)
        return s[:, None] + rng.choice([-1, 1], shape) * rng.integers(SHIFT_S[0], SHIFT_S[1] + 1,
                                                                    shape)
    return _place(events, segs, cfg, draw, _same_part(cfg))


def hour_shift_events(events: list[Event], segs: list[ScoredSegment], cfg: Config,
                      rng: np.random.Generator) -> list[Event]:
    """The cross-check: each event moved to a random start in the same UTC hour of day on any
    scored day of its station (redrawn as `shift_events`; daytime kept)."""
    def draw(s: np.ndarray, sec: np.ndarray) -> np.ndarray:
        days = np.unique(sec // DAY_S)
        shape = (len(s), TRIES)
        hour0 = (s % DAY_S) // HOUR_S * HOUR_S
        return rng.choice(days, shape) * DAY_S + hour0[:, None] + rng.integers(0, HOUR_S, shape)

    part = _same_part(cfg)

    def ok(s: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return part(a // DAY_S * DAY_S + s % DAY_S, a, b)  # the original time on the new day
    return _place(events, segs, cfg, draw, ok)


def shift_null(events: list[Event], truth: pd.DataFrame, segs: list[ScoredSegment], cfg: Config,
               n_rep: int = 200, seed: int = 0, how: str = "local") -> pd.DataFrame:
    """`fa_counts` of the matched `events` (the false-alarm events, `fa_events`) after each of
    `n_rep` seeded shifts: how="local" (`shift_events`, the G1 null) or "hour"
    (`hour_shift_events`, the cross-check)."""
    move = {"local": shift_events, "hour": hour_shift_events}.get(how)
    if move is None:
        raise ValueError(f"how must be 'local' or 'hour', not {how!r}")
    return pd.DataFrame([
        fa_counts(match_tagged(move(events, segs, cfg, np.random.default_rng([seed, r])), truth,
                               segs, cfg))
        for r in range(n_rep)])


def chance_hits(events: list[Event], truth: pd.DataFrame, segs: list[ScoredSegment], cfg: Config,
                n_rep: int = 50, seed: int = 0,
                audible: np.ndarray | None = None) -> dict[str, float]:
    """`recall_counts` averaged over `n_rep` local shifts (`shift_events`) of all of an arm's
    events: the chance-hit rate is n_core_hit / n_core (and causal, audible alike)."""
    sc = scorable(truth, segs, cfg)
    total: Counter[str] = Counter()
    for r in range(n_rep):
        moved = shift_events(events, segs, cfg, np.random.default_rng([seed, r]))
        total.update(recall_counts(pass_table(moved, truth, segs, cfg, audible, sc)))
    return {k: v / n_rep for k, v in total.items()}


def _day_seconds(segs: list[ScoredSegment], cfg: Config) -> dict[str, np.ndarray]:
    return _station_seconds(segs, lambda s: np.isfinite(s.scores) & is_daytime(s.ts, cfg))


def _in_any(sec: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return overlap_any(lo, hi, sec, sec)


STRATA = ("jet_core", "heli_core", "empty")


def fa_rate_counts(tagged: pd.DataFrame, truth: pd.DataFrame, segs: list[ScoredSegment],
                   busy: dict[str, np.ndarray], cfg: Config) -> dict[str, int]:
    """Daytime false alarms (false_alarm + wrong_type rows, placed at their middle second) and
    daytime scored seconds in JET class-core seconds (5 km), HELI class-core seconds (3 km) and
    empty sky (no aircraft within 10 km: not in `busy`, the per-station sorted seconds
    `sky_busy` gives). Keys {stratum}_n and {stratum}_s."""
    fa = tagged[tagged["outcome"].isin(FA_OUTCOMES) & is_daytime(tagged["start_ts"], cfg)]
    mid = ((fa["start_ts"] + fa["end_ts"]) // 2).to_numpy(dtype=np.int64)
    out = dict.fromkeys([f"{s}_{x}" for s in STRATA for x in "ns"], 0)
    for st, sec in _day_seconds(segs, cfg).items():
        t = truth[(truth["station"] == st) & (truth["cls_core_start"] >= 0)]
        m = mid[fa["station"].to_numpy(dtype=object) == st]
        b = busy.get(st, np.zeros(0, dtype=np.int64))
        for name, cls in (("jet_core", AircraftClass.JET), ("heli_core", AircraftClass.HELI)):
            c = t[t["cls"] == cls]
            lo, hi = c["cls_core_start"].to_numpy(), c["cls_core_end"].to_numpy()
            out[f"{name}_s"] += int(_in_any(sec, lo, hi).sum())
            out[f"{name}_n"] += int(_in_any(m, lo, hi).sum())
        out["empty_s"] += int((~np.isin(sec, b)).sum())
        out["empty_n"] += int((~np.isin(m, b)).sum())
    return out


def rate_table(counts: pd.DataFrame) -> pd.DataFrame:
    """Per stratum (`fa_rate_counts` rows summed): FA per hour with its Poisson 95% interval and
    the rate ratio to empty sky, its 95% interval from the conditional binomial (Wilson)."""
    c = counts.sum()
    n_e, h_e = int(c["empty_n"]), c["empty_s"] / HOUR_S
    rows = []
    for s in STRATA:
        n, h = int(c[f"{s}_n"]), c[f"{s}_s"] / HOUR_S
        lo, hi = poisson_interval(n, h)
        ratio = (n / h) / (n_e / h_e) if h and h_e and n_e else np.nan
        p_lo, p_hi = wilson_interval(n, n + n_e)
        r_lo, r_hi = ((p_lo / (1 - p_lo) * h_e / h if p_lo < 1 else np.inf,
                       p_hi / (1 - p_hi) * h_e / h if p_hi < 1 else np.inf)
                      if h and h_e and s != "empty" else (np.nan, np.nan))
        rows.append({"stratum": s, "n_fa": n, "hours": h, "rate_per_hour": n / h if h else np.nan,
                     "rate_lo": lo, "rate_hi": hi,
                     "ratio_to_empty": ratio if s != "empty" else np.nan,
                     "ratio_lo": r_lo, "ratio_hi": r_hi})
    return pd.DataFrame(rows)


def prior_counts(tagged: pd.DataFrame, truth: pd.DataFrame, segs: list[ScoredSegment],
                 cfg: Config) -> dict[str, int]:
    """The section-1 prior on val days: daytime FA and wrong_type rows, and the daytime scored
    seconds inside JET/HELI arrival intervals (and +- match_tol_s)."""
    day = is_daytime(tagged["start_ts"], cfg)
    out = {"n_fa_day": int((tagged["outcome"].isin(FA_OUTCOMES) & day).sum()),
           "n_wrong_type_day": int(((tagged["outcome"] == "wrong_type") & day).sum()),
           "day_s": 0, "jet_heli_arr_s": 0, "jet_heli_arr_tol_s": 0}
    jh = truth[truth["cls"].isin(_TYPED_OTHER)]
    for st, sec in _day_seconds(segs, cfg).items():
        t = jh[jh["station"] == st]
        lo, hi = t["arr_start"].to_numpy(), t["arr_end"].to_numpy()
        out["day_s"] += sec.size
        out["jet_heli_arr_s"] += int(_in_any(sec, lo, hi).sum())
        out["jet_heli_arr_tol_s"] += int(_in_any(sec, lo - cfg.match_tol_s,
                                                 hi + cfg.match_tol_s).sum())
    return out
