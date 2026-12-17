"""Aircraft audit: which type and class every aircraft heard near the stations got, and every propeller passage of
the whole period. Inputs are the per-day tables written by the feasibility stage (data/v2/derived/aircraft/ and
data/v2/derived/passages/). Outputs stay in the git-ignored data/v2/derived/ (they contain aircraft addresses).

- data/v2/derived/aircraft_classes.csv: one row per (type designator, description, class, engine), with the number
  of aircraft, of station-days, of aircraft within 5 and 10 km, of propeller passages, and how the type was found.
- data/v2/derived/passages_all.parquet: every propeller passage within 5 km, all days, both stations.
"""

from __future__ import annotations

import pandas as pd

from acras_v2.config import DERIVED, DETECTION_RADIUS_M, FAR_RADIUS_M


def load_daily(kind: str) -> pd.DataFrame:
    files = sorted((DERIVED / kind).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no per-day {kind} tables yet: run the feasibility stage")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def class_table(aircraft: pd.DataFrame, passages: pd.DataFrame) -> pd.DataFrame:
    a = aircraft.copy()
    key = ["type_designator", "description", "cls", "engine"]
    for k in key:
        a[k] = a[k].fillna("")
    a["within_5km"] = a["min_dist_m"] < DETECTION_RADIUS_M
    a["within_far"] = a["min_dist_m"] < FAR_RADIUS_M
    a["within_far_air"] = a["min_dist_air_m"] < FAR_RADIUS_M
    g = a.groupby(key)
    out = pd.DataFrame(
        {
            "n_aircraft": g["icao24"].nunique(),
            "n_station_days": g.size(),
            "n_aircraft_within_5km": a[a["within_5km"]].groupby(key)["icao24"].nunique(),
            "n_aircraft_within_far": a[a["within_far"]].groupby(key)["icao24"].nunique(),
            "n_aircraft_within_far_airborne": a[a["within_far_air"]].groupby(key)["icao24"].nunique(),
            "type_sources": g["type_source"].agg(lambda s: ", ".join(f"{k}:{v}" for k, v in s.value_counts().items())),
            "adsb_codes": g["adsb_type_code"].agg(
                lambda s: ", ".join(f"{k}:{v}" for k, v in s.fillna("(none)").value_counts().head(5).items())
            ),
        }
    ).fillna(0)
    p = passages.copy()
    for k in ("type_designator", "description", "engine"):
        p[k] = p[k].fillna("")
    n_pass = p.groupby(["type_designator", "description", "engine"]).size().rename("n_passages")
    out = out.reset_index().merge(n_pass.reset_index(), on=["type_designator", "description", "engine"], how="left")
    out["n_passages"] = out["n_passages"].fillna(0).astype(int)
    for c in out.columns:
        if c.startswith("n_"):
            out[c] = out[c].astype(int)
    return out.sort_values(["cls", "n_passages", "n_aircraft_within_far"], ascending=[True, False, False])


def run_audit() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Write the class table and the full passage list; return (aircraft, passages, class table)."""
    aircraft, passages = load_daily("aircraft"), load_daily("passages")
    classes = class_table(aircraft, passages)
    classes.to_csv(DERIVED / "aircraft_classes.csv", index=False)
    passages.to_parquet(DERIVED / "passages_all.parquet", index=False)
    return aircraft, passages, classes
