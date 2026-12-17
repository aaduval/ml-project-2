"""Per-day summaries (feasibility, weather, coverage), day selection and splits.

Day selection (R64, D2): 60 days = 12 test + 48 training.
- Test days: 3 random candidate days per season, fixed seed, not enriched.
- Training days: 12 per season among the remaining candidates: 5 richest in propeller passages (pistons count
  triple), 4 with the worst weather, 3 random weekdays (typical rail and road noise at Tannay).
- Candidate day: flight data for the required hours (this run: 05:00 to 19:59 UTC, `min_flight_hours` 15 in the
  split file), meteo present, SONIC present at both stations in the noon probe.
Folds: 5 folds grouped by day, balanced in propeller passages (snake order within each season). The CNN uses fold 0
as its validation set. Summer to winter: train on training days from April to September, evaluate on training days
from December to February.
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v2.aircraft_types import TypeTable
from acras_v2.api import RawCache, stations
from acras_v2.config import DATA, DERIVED
from acras_v2.labels import (
    LABELS_VERSION,
    LabelConfig,
    build_tracks,
    flight_hours_cached,
    label_station_day,
    load_flight_rows,
    qnh_function,
    temperature_seconds,
)
from acras_v2.meteo import day_summary, grid_table, station_series

log = logging.getLogger(__name__)

SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON",
           10: "SON", 11: "SON"}  # fmt: skip


def season(day: date) -> str:
    return SEASONS[day.month]


def condition(row: pd.Series) -> str:
    """Weather condition of a day, for the evaluation breakdowns."""
    if row.get("thunder_steps", 0) > 0:
        return "storm"
    if row.get("precip_mm", 0) >= 2.0:
        return "rain"
    if row.get("gust_max_kmh", 0) >= 50.0:
        return "wind"
    return "calm"


# ----------------------------------------------------------------------------------------------- feasibility


def feasibility_day(
    cache: RawCache, types: TypeTable, day: date, cfg: LabelConfig | None = None
) -> tuple[list[dict], pd.DataFrame, pd.DataFrame]:
    """Label statistics of one day for every station, plus its passage and aircraft tables (labels not stored)."""
    rows = load_flight_rows(cache, day)
    grid = grid_table(cache, day)
    out, passages, aircraft = [], [], []
    for name, st in stations(cache).items():
        series = station_series(grid, st["latitude"], st["longitude"])
        tracks = build_tracks(rows, types, qnh_function(series))
        temp = temperature_seconds(series, day, (cfg or LabelConfig()).default_temp_c)
        res = label_station_day(tracks, name, st, day, temp, cfg)
        stats = res.stats
        stats["flight_hours"] = flight_hours_cached(cache, day)
        stats["flight_rows"] = len(rows)
        stats["sources"] = json.dumps(stats["sources"])
        out.append(stats)
        passages.append(res.passages)
        aircraft.append(res.aircraft)
    day_col = {"day": day.isoformat()}
    return (
        out,
        pd.concat(passages, ignore_index=True).assign(**day_col),
        pd.concat(aircraft, ignore_index=True).assign(**day_col),
    )


def _feasibility_current(out: Path, n_hours: int, cfg: LabelConfig) -> bool:
    """The stored results of a day exist, used at least n_hours of flight data, and match the label logic."""
    day = out.stem
    if not (out.exists() and (DERIVED / "passages" / f"{day}.parquet").exists()):
        return False
    if not (DERIVED / "aircraft" / f"{day}.parquet").exists():
        return False
    first = json.loads(out.read_text(encoding="utf-8"))[0]
    return (
        first["flight_hours"] >= n_hours
        and first.get("labels_version") == LABELS_VERSION
        and first.get("far_radius_m") == cfg.far_radius_m
        and first.get("min_elevation_deg") == cfg.min_elevation_deg
    )


def run_feasibility(
    days: list[date], cache: RawCache | None = None, min_hours: int = 24, cfg: LabelConfig | None = None
) -> pd.DataFrame:
    """Compute (or reuse) the per-station-day statistics, passages and aircraft of the given days. Days with
    fewer than min_hours of cached flight data are skipped; a day is recomputed when more hours are cached than
    when it was computed, or when the label logic (LABELS_VERSION) or the far radius changed."""
    cache = cache or RawCache()
    cfg = cfg or LabelConfig()
    folder = DERIVED / "feasibility"
    for sub in (folder, DERIVED / "passages", DERIVED / "aircraft"):
        sub.mkdir(parents=True, exist_ok=True)
    types = None
    for i, d in enumerate(days):
        out = folder / f"{d.isoformat()}.json"
        n_hours = flight_hours_cached(cache, d)
        if n_hours < min_hours or not cache.meteo(d).exists():
            continue
        if _feasibility_current(out, n_hours, cfg):
            continue
        types = types or TypeTable.load()
        stats, passages, aircraft = feasibility_day(cache, types, d, cfg)
        passages.to_parquet(DERIVED / "passages" / f"{d.isoformat()}.parquet", index=False)
        aircraft.to_parquet(DERIVED / "aircraft" / f"{d.isoformat()}.parquet", index=False)
        out.write_text(json.dumps(stats), encoding="utf-8")  # last: its presence marks the day as done
        if i % 20 == 0:
            log.info("feasibility: %s done", d)
    return load_feasibility()


def load_feasibility() -> pd.DataFrame:
    rows = []
    for f in sorted((DERIVED / "feasibility").glob("*.json")):
        rows.extend(json.loads(f.read_text(encoding="utf-8")))
    return pd.DataFrame(rows)


def run_weather(days: list[date], cache: RawCache | None = None) -> pd.DataFrame:
    cache = cache or RawCache()
    df = pd.DataFrame([day_summary(cache, d) for d in days if cache.meteo(d).exists()])
    if not df.empty:
        df["condition"] = df.apply(condition, axis=1)
    DERIVED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(DERIVED / "weather.parquet", index=False)
    return df


def load_coverage() -> pd.DataFrame:
    """Noon SONIC probe per day and station (scripts/analysis/v2/api_first_look.py coverage)."""
    rows = json.loads((DATA / "exploration" / "coverage.json").read_text(encoding="utf-8"))
    df = pd.DataFrame(rows)
    df["sonic_up"] = df["n_lfSpectrogram"].fillna(0) > 0
    return df.pivot_table(index="day", columns="station", values="sonic_up", aggfunc="max").reset_index()


def base_table() -> pd.DataFrame:
    """Weather, SONIC coverage and calendar for every day of the period (needs no flight data)."""
    weather = pd.read_parquet(DERIVED / "weather.parquet")
    cov = load_coverage()
    names = [c for c in cov.columns if c != "day"]
    cov["sonic_up_all"] = cov[names].fillna(False).astype(bool).all(axis=1)
    t = weather.merge(cov[["day", "sonic_up_all"]], on="day", how="outer")
    d = pd.to_datetime(t["day"])
    t["season"] = [season(x.date()) for x in d]
    t["weekday"] = d.dt.day_of_week < 5
    return t.sort_values("day").reset_index(drop=True)


def day_table() -> pd.DataFrame:
    """One row per day: base table plus the feasibility numbers of both stations (summed and per station)."""
    feas = load_feasibility()
    if feas.empty:
        raise RuntimeError("no feasibility results yet")
    num = [c for c in feas.columns if c.startswith("n_")]
    wide = feas.pivot_table(index="day", columns="station", values=num, aggfunc="sum")
    wide.columns = [f"{a}__{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    for c in num:
        wide[c] = wide[[k for k in wide.columns if k.startswith(c + "__")]].sum(axis=1)
    first = feas.groupby("day").first()[["flight_hours", "flight_rows", "sources", "median_update_interval_s"]]
    wide = wide.merge(first.reset_index(), on="day", how="left")
    wide = base_table().merge(wide, on="day", how="left")
    wide["source_regime"] = [regime(json.loads(s) if isinstance(s, str) else {}) for s in wide["sources"]]
    return wide.sort_values("day").reset_index(drop=True)


def regime(sources: dict) -> str:
    """Flight-data period, from the sources seen near the stations: the update interval differs between them."""
    keys = {k for k, v in sources.items() if v}
    if "ADSB_RECEIVER" in keys:
        return "receivers"
    if keys == {"AIRPLANESLIVE"}:
        return "airplaneslive"
    if keys == {"OPENSKY"}:
        return "opensky"
    return "mixed" if keys else "none"


# ----------------------------------------------------------------------------------------------- selection


SEASON_ORDER = ("DJF", "MAM", "JJA", "SON")
SEED = 20261208
SEED_ADDED = 20261215


def select_test_days(table: pd.DataFrame, seed: int = SEED, n_per_season: int = 3) -> list[str]:
    """Test days: random days per season among days with SONIC at both stations and meteo. Not enriched."""
    rng = np.random.default_rng(seed)
    cand = table["sonic_up_all"].fillna(False).astype(bool) & table["meteo_records"].fillna(0).gt(0)
    test: list[str] = []
    for s in SEASON_ORDER:
        pool = table.loc[cand & (table["season"] == s), "day"].to_numpy()
        test += [str(x) for x in rng.choice(pool, size=n_per_season, replace=False)]
    return sorted(test)


def select_days(
    table: pd.DataFrame,
    seed: int = SEED,
    test: list[str] | None = None,
    n_test_per_season: int = 3,
    n_rich: int = 5,
    n_bad_weather: int = 4,
    n_weekday: int = 3,
    n_folds: int = 5,
    min_flight_hours: int = 24,
) -> dict:
    """Training days, folds and the derived splits, around fixed test days (chosen here if not given)."""
    test = sorted(test) if test is not None else select_test_days(table, seed, n_test_per_season)
    rng = np.random.default_rng(seed + 1)
    t = table.copy()
    t["candidate"] = (
        (t["flight_hours"] >= min_flight_hours)
        & t["sonic_up_all"].fillna(False).astype(bool)
        & t["meteo_records"].fillna(0).gt(0)
    )
    t["prop_score"] = t["n_passages"] + 2 * t["n_passages_piston"]
    t["weather_score"] = t["precip_mm"].fillna(0) + t["gust_max_kmh"].fillna(0) / 10 + 5 * t["thunder_steps"].fillna(0)
    train: list[str] = []
    reason = {d: "test (random)" for d in test}
    for s in SEASON_ORDER:
        rest = t[t["candidate"] & (t["season"] == s) & ~t["day"].isin(test)]
        rich = rest.sort_values(["prop_score", "day"], ascending=[False, True]).head(n_rich)["day"].tolist()
        rest = rest[~rest["day"].isin(rich)]
        bad = rest.sort_values(["weather_score", "day"], ascending=[False, True]).head(n_bad_weather)["day"].tolist()
        rest = rest[~rest["day"].isin(bad) & rest["weekday"]]
        wk = [str(x) for x in rng.choice(rest["day"].to_numpy(), size=n_weekday, replace=False)]
        train += rich + bad + wk
        reason.update({d: "train (propeller-rich)" for d in rich})
        reason.update({d: "train (bad weather)" for d in bad})
        reason.update({d: "train (random weekday)" for d in wk})
    # folds: snake order on propeller score within each season
    folds, k, step = {}, 0, 1
    for s in SEASON_ORDER:
        days_s = t[t["day"].isin(train) & (t["season"] == s)].sort_values("prop_score", ascending=False)["day"]
        for d in days_s:
            folds[d] = k
            if not 0 <= k + step < n_folds:
                step = -step
            else:
                k += step
    months = {d: int(d[5:7]) for d in train}
    return {
        "version": 1,
        "seed": seed,
        "min_flight_hours": min_flight_hours,
        "rule": __doc__.split("Day selection")[1].split("Folds:")[0].strip(),
        "test": sorted(str(d) for d in test),
        "train": sorted(str(d) for d in train),
        "folds": {str(d): int(f) for d, f in sorted(folds.items())},
        "cnn_validation_fold": 0,
        "summer_to_winter": {
            "train": sorted(d for d in train if 4 <= months[d] <= 9),
            "eval": sorted(d for d in train if months[d] in (12, 1, 2)),
        },
        "reason": {str(d): r for d, r in sorted(reason.items())},
    }


def add_fold_days(split: dict, days: list[str], scored: list[int], reason: str, seed: int = SEED_ADDED) -> dict:
    """The split with more fold days, drawn at random into the folds (R84): the days are shuffled,
    then each goes to the fold with the fewest scored days. scored: validation days that each fold scores today. The
    test days and the folds of the other days do not change."""
    taken = set(days) & (set(split["folds"]) | set(split["test"]))
    if taken or len(set(days)) != len(days):
        raise ValueError(f"days already in the split, or given twice: {sorted(taken)}")
    size, folds = list(scored), dict(split["folds"])
    for d in np.random.default_rng(seed).permutation(sorted(days)):
        k = int(np.argmin(size))
        folds[str(d)] = k
        size[k] += 1
    return split | {
        "version": split["version"] + 1,
        "seed_added": seed,
        "train": sorted([*split["train"], *days]),
        "folds": dict(sorted(folds.items())),
        "reason": dict(sorted((split["reason"] | dict.fromkeys(days, reason)).items())),
    }
