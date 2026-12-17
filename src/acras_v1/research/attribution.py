"""X1 tools (plan sections 4 and 6, gate G1), for val caches: false-alarm attribution, the
local-shift null, oracle ceilings U / U_core / C / E, and false-alarm rates by sky state.

Every threshold here is re-chosen by `threshold_for_far`'s rule, refinement included
(`capped_search`), the false alarms an oracle removes not counted.
"""

from collections import Counter
from collections.abc import Callable

import numpy as np
import pandas as pd

from acras_v1.aircraft_types import AircraftClass
from acras_v1.config import Config
from acras_v1.evaluate import (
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
from acras_v1.labels import DAY_S, HOUR_S
from acras_v1.research.truth import (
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


def fa_kinds(events: list[Event], truth: pd.DataFrame, segs: list[ScoredSegment],
             cfg: Config) -> dict[str, int]:
    """False-alarm events (not rows) by kind: jet_overlap (a wrong_type row), else untracked (an
    untracked row), else no_aircraft. An event with a hit row is not a false alarm."""
    tagged = match_tagged(events, truth, segs, cfg)
    out = dict.fromkeys(("jet_overlap", "untracked", "no_aircraft"), 0)
    for _, g in tagged.groupby("event"):
        o = set(g["outcome"])
        if o & set(_DETECTED):
            continue
        out["jet_overlap" if "wrong_type" in o else "untracked" if "untracked" in o
            else "no_aircraft"] += 1
    return out


def events_at(segs: list[ScoredSegment], th: float, cfg: Config) -> list[Event]:
    return [e for s in segs for e in events_from_scores(s, th, cfg)]


def day_hours(segs: list[ScoredSegment], cfg: Config) -> float:
    return sum(int((np.isfinite(s.scores) & is_daytime(s.ts, cfg)).sum()) for s in segs) / HOUR_S


def capped_search(segs: list[ScoredSegment],
                  cfg: Config) -> Callable[[Callable[[float], float]], float]:
    """evaluate.threshold_for_far's search (R45) over the scores of `segs`, for any false-alarm
    count: search(fa_per_hour) with fa_per_hour(th) the FA/h at a Python float th. It cannot be
    called itself with rows left out or weeks resampled, so this is its loop, line for line
    (candidates, refine steps and rounds, float32 snapping, first-exceed rule); a test holds the
    two equal. Grids are computed once per bracket."""
    scores = np.concatenate([s.scores for s in segs])
    candidates = np.unique(threshold_candidates(scores, cfg))[::-1]
    finite = scores[np.isfinite(scores)]
    grids: dict[tuple[float, float], np.ndarray] = {}

    def grid_between(fail: float, chosen: float) -> np.ndarray:
        key = (float(fail), float(chosen))
        if key not in grids:
            inside = finite[(finite > fail) & (finite < chosen)]
            n = cfg.threshold_refine_steps
            if np.unique(inside).size >= n:
                grid = np.unique(np.quantile(inside, np.linspace(0, 1, n + 2)[1:-1]))
            else:
                grid = np.linspace(fail, chosen, n + 2)[1:-1]
            grid = grid.astype(np.float32).astype(np.float64)
            grids[key] = np.unique(grid[(grid > fail) & (grid < chosen)])[::-1]
        return grids[key]

    def search(fa_per_hour: Callable[[float], float]) -> float:
        def scan(grid: np.ndarray, chosen: float) -> tuple[float, float | None]:
            for th in grid:
                if fa_per_hour(float(th)) > cfg.max_fa_per_hour:
                    return chosen, th
                chosen = th
            return chosen, None

        chosen, fail = scan(candidates, candidates[0])
        if fail is not None and fail != candidates[0]:
            for _ in range(cfg.threshold_refine_rounds if cfg.threshold_refine_steps > 0 else 0):
                grid = grid_between(fail, chosen)
                if grid.size == 0:
                    break
                chosen, new_fail = scan(grid, chosen)
                fail = fail if new_fail is None else new_fail
        return float(chosen)
    return search


def fa_totals(segs: list[ScoredSegment], truth: pd.DataFrame, cfg: Config, n: int,
              split: Callable[[pd.DataFrame], np.ndarray]) -> Callable[[float], np.ndarray]:
    """th -> int [n]: the daytime FA rows (false_alarm + wrong_type) of the events at th, each
    row counted in the groups `split(rows)` marks ([rows, n] bool; `rows` are `match_tagged`
    rows). An event's rows depend on its station, start and end only, so each event is matched
    once however many thresholds it appears at."""
    of_event: dict[tuple[str, int, int], np.ndarray] = {}
    totals: dict[float, np.ndarray] = {}

    def at(th: float) -> np.ndarray:
        if th not in totals:
            events = events_at(segs, th, cfg)
            keys = [(e.station, e.start_ts, e.end_ts) for e in events]
            new = {k: e for k, e in zip(keys, events, strict=True) if k not in of_event}
            rows = match_tagged(list(new.values()), truth, segs, cfg)
            rows = rows[rows["outcome"].isin(FA_OUTCOMES) & is_daytime(rows["start_ts"], cfg)]
            add = np.zeros((len(new), n), dtype=np.int64)
            if len(rows):
                np.add.at(add, rows["event"].to_numpy(dtype=np.int64), split(rows).astype(np.int64))
            of_event.update(zip(new, add, strict=True))
            totals[th] = sum((of_event[k] for k in keys), np.zeros(n, dtype=np.int64))
        return totals[th]
    return at


def choose_thresholds(segs: list[ScoredSegment], truth: pd.DataFrame, cfg: Config,
                      removers: dict[str, Remover]) -> dict[str, float]:
    """threshold_for_far's threshold (daytime, cfg.max_fa_per_hour) per remover, the FA rows it
    marks (a bool per `match_tagged` row) not counted: `capped_search`, so a no-op remover gives
    threshold_for_far's own."""
    hours = day_hours(segs, cfg)
    if hours == 0:
        raise ValueError("no daytime scored seconds to select a threshold on")
    search, names = capped_search(segs, cfg), list(removers)
    fa = fa_totals(segs, truth, cfg, len(names),
                   lambda rows: np.column_stack([~removers[name](rows) for name in names]))
    return {name: search(lambda th, i=i: fa(th)[i] / hours) for i, name in enumerate(names)}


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
    JET/HELI pass at <= NEAR_KM) and E0..E{n-1} (pure wrong_type rows thinned with probability
    `excess_share`; each draw fixes one uniform per pass, so a pass's rows go together and the
    removal is nested across thresholds)."""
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
        drop = {p for p, x in zip(truth["pass_id"],
                                  np.random.default_rng([seed, k]).random(len(truth)),
                                  strict=True) if x < excess_share}
        return lambda r: (r["kind"] == "pure").to_numpy() & r["pass_id"].isin(drop).to_numpy()

    return {"base": lambda r: np.zeros(len(r), dtype=bool), "U": wrong_type, "U_core": u_core,
            "C": causal, **{f"E{k}": thinning(k) for k in range(n_draws)}}


def oracle_ceilings(segs: list[ScoredSegment], truth: pd.DataFrame, cfg: Config,
                    excess_share: float, n_draws: int = 50, seed: int = 0,
                    audible: np.ndarray | None = None) -> pd.DataFrame:
    """One row per ceiling (base, U, U_core, C, E): the threshold re-chosen by production's rule
    (`choose_thresholds`; base's is threshold_for_far's) and the recall counts (`recall_counts`)
    on these segments at it; E's are the means over `n_draws` draws. `truth` needs the research
    extras (`enrich_truth`). A ceiling is a row's recall minus base's (pooled over folds by the
    caller)."""
    th = choose_thresholds(segs, truth, cfg, ceiling_removers(truth, cfg, excess_share, n_draws,
                                                              seed))
    sc = scorable(truth, segs, cfg)
    cache: dict[float, dict[str, int]] = {}

    def counts(t: float) -> dict[str, int]:
        if t not in cache:
            cache[t] = recall_counts(pass_table(events_at(segs, t, cfg), truth, segs, cfg, audible,
                                                sc))
        return cache[t]

    rows = [{"ceiling": c, "threshold": th[c], **counts(th[c])}
            for c in ("base", "U", "U_core", "C")]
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
    (`hour_shift_events`, the cross-check). As `fa_events` on the observed side, a shifted event
    that hits a PROP pass is left out of the counts."""
    move = {"local": shift_events, "hour": hour_shift_events}.get(how)
    if move is None:
        raise ValueError(f"how must be 'local' or 'hour', not {how!r}")
    out = []
    for r in range(n_rep):
        t = match_tagged(move(events, segs, cfg, np.random.default_rng([seed, r])), truth, segs,
                         cfg)
        out.append(fa_counts(t[~t["event"].isin(t.loc[t["outcome"].isin(_DETECTED), "event"])]))
    return pd.DataFrame(out)


def excess_share(obs_pure_per_event: float, null_pure_per_event: float) -> float:
    """E's share of pure wrong_type rows in excess of the null: 1 - null / observed (pure rows
    per false-alarm event), floored at 0."""
    if not obs_pure_per_event > 0:
        return 0.0
    return float(max(0.0, 1 - null_pure_per_event / obs_pure_per_event))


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


def fa_rate_counts(tagged: pd.DataFrame, events: list[Event], truth: pd.DataFrame,
                   segs: list[ScoredSegment], busy: dict[str, np.ndarray],
                   cfg: Config) -> dict[str, int]:
    """Per sky state, daytime false alarms and daytime scored seconds: JET class-core seconds
    (5 km), HELI class-core seconds (3 km), empty sky (no aircraft within 10 km: not in `busy`,
    the per-station sorted seconds `sky_busy` gives). {stratum}_n counts false-alarm events
    (`fa_events` of `tagged`, the `match_tagged` rows of `events`), one each at its middle second;
    {stratum}_rows counts the false_alarm + wrong_type rows at theirs (secondary: an event over
    k jets is k rows); {stratum}_s the seconds."""
    fa = tagged[tagged["outcome"].isin(FA_OUTCOMES) & is_daytime(tagged["start_ts"], cfg)]
    fev = fa_events(tagged, events, cfg)
    mids = {"n": ([(e.start_ts + e.end_ts) // 2 for e in fev], [e.station for e in fev]),
            "rows": (((fa["start_ts"] + fa["end_ts"]) // 2).tolist(), fa["station"].tolist())}
    out = dict.fromkeys([f"{s}_{x}" for s in STRATA for x in ("n", "rows", "s")], 0)
    for st, sec in _day_seconds(segs, cfg).items():
        t = truth[(truth["station"] == st) & (truth["cls_core_start"] >= 0)]
        b = busy.get(st, np.zeros(0, dtype=np.int64))
        at = {x: np.array([m for m, s in zip(*mids[x], strict=True) if s == st], dtype=np.int64)
              for x in mids}
        for name, cls in (("jet_core", AircraftClass.JET), ("heli_core", AircraftClass.HELI)):
            c = t[t["cls"] == cls]
            lo, hi = c["cls_core_start"].to_numpy(), c["cls_core_end"].to_numpy()
            out[f"{name}_s"] += int(_in_any(sec, lo, hi).sum())
            for x, m in at.items():
                out[f"{name}_{x}"] += int(_in_any(m, lo, hi).sum())
        out["empty_s"] += int((~np.isin(sec, b)).sum())
        for x, m in at.items():
            out[f"empty_{x}"] += int((~np.isin(m, b)).sum())
    return out


def rate_table(counts: pd.DataFrame) -> pd.DataFrame:
    """Per stratum (`fa_rate_counts` rows summed): false-alarm events per hour with their
    Poisson 95% interval, the rate ratio to empty sky with its 95% interval from the
    conditional binomial (Wilson), and FA rows per hour beside (secondary)."""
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
                     "ratio_lo": r_lo, "ratio_hi": r_hi, "n_fa_rows": int(c[f"{s}_rows"]),
                     "rows_per_hour": c[f"{s}_rows"] / h if h else np.nan})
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
