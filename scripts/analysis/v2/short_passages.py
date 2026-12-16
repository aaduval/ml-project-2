"""Are the passages that are never found, and the short ones, real? A look at the flight data behind each passage.

    uv run python scripts/analysis/v2/short_passages.py tcn_big64+tcn_big64_seed1+cnn_recipe64_maps+cnn_recipe64_maps_seed1

The flight feed sometimes repeats an old position with a new time ("Ghost positions", end of report/3_all_experiments.md): the aircraft seems to
jump back, and a short passage appears where nothing flies. For each scorable passage of the 61 validation days: the
positions received from 60 s before it to 60 s after it, and
    ghost     a step backwards to a place where the aircraft was at least 5 s before, or a speed no such aircraft reaches
    grazing   the aircraft only touches the edge of the zone: never under 4.7 km, or never above 6°
    few       fewer than 2 positions received during the passage: its path is interpolated
Found or not: the average of the given runs, 30 s mean, at 20 false alarms per station-day. Prints aggregates only.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np
import pandas as pd
from compare_smoothed import counts_of

from acras_v2.aircraft_types import TypeTable
from acras_v2.api import RawCache, stations
from acras_v2.labels import build_tracks, load_flight_rows, to_enu
from acras_v2.research.runs import _pick

AROUND_S, FASTEST_MS, BACK_M, BACK_S = 60, 250.0, 30.0, 5.0
RATES = (1, 5, 20)


def found(runs: str) -> pd.DataFrame:
    """Every scorable passage, and whether the model finds it at each rate."""
    out = []
    for c in counts_of([runs])[runs][1]:
        rate = c.false_alarms.sum(axis=(0, 1)) / c.station_days.sum()
        p = c.passages.assign(date=np.asarray(c.days)[c.passages["day"].to_numpy()])
        out.append(p.assign(**{f"hit{r}": p["p_max"] >= c.thresholds[_pick(rate[None], r)[0]] for r in RATES}))
    return pd.concat(out, ignore_index=True)


def path_signs(t: np.ndarray, e: np.ndarray, n: np.ndarray) -> dict:
    """Signs of a wrong path in positions (s, m, m) in order of time."""
    step, dt = np.hypot(np.diff(e), np.diff(n)), np.diff(t)
    back = False
    for i in range(2, len(t)):  # back where it was, after having been elsewhere
        old = t[:i] <= t[i] - BACK_S
        same = old & (np.hypot(e[:i] - e[i], n[:i] - n[i]) < BACK_M)
        if same.any():
            j = int(np.flatnonzero(same)[0])
            back |= bool(np.hypot(e[j:i] - e[i], n[j:i] - n[i]).max() > 5 * BACK_M and step[i - 1] / max(dt[i - 1], 0.5) > 120)
    return {"back": back, "speed": float((step / np.maximum(dt, 1.0)).max()) if len(dt) else np.nan,
            "gap": float(dt.max()) if len(dt) else np.nan}  # fmt: skip


def one_day(args: tuple[str, pd.DataFrame]) -> pd.DataFrame:
    day, p = args
    cache, d = RawCache(), date.fromisoformat(day)
    place, rows = stations(cache), []
    tracks = {k.icao24: k for k in build_tracks(load_flight_rows(cache, d), TypeTable.load())}
    for q in p.itertuples():
        k, end = tracks[q.icao24], q.start_t + q.duration_s
        e, n, _ = to_enu(k, place[q.station])
        near = (k.t >= q.start_t - AROUND_S) & (k.t <= end + AROUND_S)
        rows.append({"positions": int(((k.t >= q.start_t - 20) & (k.t <= end)).sum()), **path_signs(k.t[near], e[near], n[near])})
    return p.assign(**pd.DataFrame(rows, index=p.index))


def main() -> None:
    p = found(sys.argv[1])
    with ProcessPoolExecutor(6) as pool:
        p = pd.concat(list(pool.map(one_day, list(p.groupby("date")))))
    p["ghost"] = p["back"] | (p["speed"] > FASTEST_MS)
    p["grazing"] = (p["min_dist_m"] > 4700) | (p["elev_closest_deg"] < 6)
    p["few"] = p["positions"] < 2
    p["length"] = pd.cut(p["duration_s"], [0, 10, 30, 60, 1e9], labels=["under 10 s", "10 to 30 s", "30 to 60 s", "longer"], right=False)
    g = p.groupby("length", observed=True)
    print(g.agg(passages=("hit1", "size"), **{f"found_{r}": (f"hit{r}", "mean") for r in RATES}, ghost=("ghost", "sum"),
                grazing=("grazing", "sum"), few=("few", "sum"), positions=("positions", "median"), speed=("speed", "median"),
                km=("min_dist_m", "median"), elevation=("elev_closest_deg", "median")).round(2).to_string())  # fmt: skip
    for name, m in (("never found at 20 per day", ~p["hit20"]), ("missed at 1 per day", ~p["hit1"]), ("found at 1 per day", p["hit1"])):
        q = p[m]
        sure = q["grazing"] | q["ghost"] | q["few"]
        print(f"{name}: {len(q)}; ghost {q.ghost.sum()}, grazing {q.grazing.sum()}, few positions {q.few.sum()}, any of them {sure.sum()}; "
              f"largest speed {q.speed.quantile([0.5, 0.9, 1]).round(0).tolist()} m/s")  # fmt: skip
    for sign in ("ghost", "grazing", "few"):
        q = p[p[sign]]
        print(f"{sign}: {len(q)} passages, found at 1 / 5 / 20 per day: {[round(q[f'hit{r}'].mean(), 2) for r in RATES]}")
    for name, keep in (("all", p), ("without the few", p[~p["few"]]), ("10 s or more", p[p["duration_s"] >= 10])):
        print(f"{name}: {len(keep)} passages, found at 1 / 5 / 20 per day: {[round(keep[f'hit{r}'].mean(), 4) for r in RATES]}")


if __name__ == "__main__":
    main()
