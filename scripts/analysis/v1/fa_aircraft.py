"""What are the false alarms, by flight data? For every CNN false-alarm event on the val days
(threshold by R45, as in CV), every tracked aircraft of any class within keep_km (15 km), including
types the truth leaves out (UNKNOWN, OTHER, GROUND, on the ground, PROP beyond 10 km), is put in
apparent geometry (sound delay, as the labels) and compared with the measured sound direction
second by second (calibration's rule: azimuth within 10 deg below overhead, elevation and level
when overhead). An aircraft "explains" the alarm when it agrees on at least half the alarm's
seconds. Chance level: the same alarm's sound against the aircraft geometry shifted by a random
10-60 min (20 draws). Aggregate output; per-event CSV in the job folder.
RUN "heldout" reads Task 20's review list (results/manual_check.csv) instead.
Usage: python fa_aircraft.py RUN [TOL]"""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v1.calibrate import _evaluate, _merged, measured_direction
from acras_v1.config import CFG
from acras_v1.download import load_sound
from acras_v1.evaluate import events_from_scores, match_events, threshold_for_far
from acras_v1.flights import passes_path
from acras_v1.geometry import apparent_geometry
from acras_v1.labels import classes_from_passes, load_day_inputs, load_delta
from acras_v1.research.run import load_scores

TOL = sys.argv[2] if len(sys.argv) > 2 else "10"  # azimuth tolerance in degrees (calibration's is 10)
cfg = dataclasses.replace(CFG, audible_az_tol_deg=float(TOL))
run = sys.argv[1]
rng = np.random.default_rng(0)
HIT = {"hit", "hit_at_range"}
PAD, N_NULL, MIN_FRAC = 120, 20, 0.5

if run == "heldout":  # Task 20's review list: the CNN's unmatched events on the held-out days
    mc = pd.read_csv(cfg.results_dir() / "manual_check.csv")
    kinds = {"false_alarm": "no aircraft in truth", "untracked": "untracked"}
    events = mc.assign(kind=mc["outcome"].map(kinds))[["station", "start_ts", "end_ts", "kind"]]
else:
    events = []
    for k in range(cfg.n_groups):
        d = cfg.results_dir() / "research" / run / f"fold{k}"
        segs = load_scores(d / "val_scores.parquet")["PROP"]
        truth = pd.read_parquet(d / "val_truth_PROP.parquet")
        th = threshold_for_far(segs, truth, cfg.max_fa_per_hour, cfg)
        evs = [e for s in segs for e in events_from_scores(s, th, cfg)]
        m = match_events(evs, truth, segs, cfg)
        for ev in evs:
            r = m[(m["station"] == ev.station) & (m["start_ts"] >= ev.start_ts) & (m["start_ts"] <= ev.end_ts)]
            outs = set(r["outcome"])
            if not outs or outs & HIT:
                continue
            kind = ("jet/heli in truth" if "wrong_type" in outs else
                    "untracked" if "untracked" in outs else "no aircraft in truth")
            events.append({"fold": k, "station": ev.station, "start_ts": ev.start_ts,
                           "end_ts": ev.end_ts, "kind": kind})
ev = pd.DataFrame(events)
ev["day"] = pd.to_datetime(ev["start_ts"], unit="s", utc=True).dt.date
passes = pd.read_parquet(passes_path(cfg))
delta = load_delta(cfg)


def best_match(app: pd.DataFrame, meas: pd.DataFrame, a: int, b: int) -> dict | None:
    """Aircraft with the highest share of agreeing seconds over [a, b], or None."""
    w = app[(app["ts_sound"] >= a) & (app["ts_sound"] <= b)]
    best = None
    for icao, g in w.groupby("icao24"):
        mm = _merged(g, meas)
        mm = mm[(mm["ts_sound"] >= a) & (mm["ts_sound"] <= b)]
        if mm.empty:
            continue
        agr = _evaluate(mm, cfg)[0]
        frac = agr.n_agree / max(b - a + 1, 1)
        if best is None or frac > best["frac"]:
            best = {"icao24": icao, "frac": frac, "cls": g["cls"].iloc[0],
                    "slant_km": float(g["slant_km"].min()),
                    "elev_deg": float(g["elevation_deg"].max()),
                    "on_ground": bool(g["on_ground"].any())}
    return best


rows = []
for day, day_ev in ev.groupby("day"):
    stations = sorted(day_ev["station"].unique())
    tracks, env = load_day_inputs(cfg, day, stations, delta)
    for st in stations:
        temp_c, delta_s = env[st]
        app = apparent_geometry(classes_from_passes(tracks, passes, st), cfg.stations[st], temp_c, delta_s)
        app = app[app["slant_km"] <= cfg.keep_km]
        for _, e in day_ev[day_ev["station"] == st].iterrows():
            a, b = int(e.start_ts), int(e.end_ts)
            meas = measured_direction(load_sound(cfg, st, a - PAD, b + PAD + 1))
            present = app[(app["ts_sound"] >= a) & (app["ts_sound"] <= b)]
            bm = best_match(app, meas, a, b)
            hits = 0
            for _ in range(N_NULL):
                o = int(rng.integers(600, 3601)) * (1 if rng.random() < 0.5 else -1)
                sh = app[(app["ts_sound"] >= a + o) & (app["ts_sound"] <= b + o)]
                sh = sh.assign(ts_sound=sh["ts_sound"] - o)
                nb = best_match(sh, meas, a, b)
                hits += nb is not None and nb["frac"] >= MIN_FRAC
            em = meas[(meas["ts"] >= a) & (meas["ts"] <= b)]
            rows.append({**e.to_dict(),
                         "n_aircraft_15km": present["icao24"].nunique(),
                         "nearest_cls": None if present.empty else present.loc[present["slant_km"].idxmin(), "cls"],
                         "nearest_km": present["slant_km"].min() if len(present) else np.nan,
                         "match": bm is not None and bm["frac"] >= MIN_FRAC,
                         **({f"m_{k}": v for k, v in bm.items()} if bm else {}),
                         "null_rate": hits / N_NULL,
                         "sound_el_med": float(em["el_deg"].median()) if len(em) else np.nan,
                         "sound_peak_med": float(em["peak"].median()) if len(em) else np.nan})
out = pd.DataFrame(rows)
out_dir = Path("results/fa_analysis")  # git-ignored: holds icao24 and event times
out_dir.mkdir(parents=True, exist_ok=True)
out.to_csv(out_dir / f"fa_aircraft_{run}_tol{TOL}.csv", index=False)


def label(r: pd.Series) -> str:
    if r["match"]:
        if r["m_on_ground"] or r["m_cls"] == "GROUND":
            return "matches aircraft ON GROUND"
        if r["m_cls"] == "PROP":
            return f"matches PROP {'<=10' if r['m_slant_km'] <= 10 else '10-15'} km"
        return f"matches {r['m_cls']}"
    return "aircraft within 15 km, none in direction" if r["n_aircraft_15km"] else "no aircraft within 15 km"


out["verdict"] = out.apply(label, axis=1)
print(f"{run}: {len(out)} false-alarm events")
print(pd.crosstab(out["verdict"], out["kind"], margins=True).to_string())
for kind, g in out.groupby("kind"):
    print(f"{kind}: matched {g['match'].mean():.3f} vs chance {g['null_rate'].mean():.3f} "
          f"(n={len(g)}); median sound elevation {g['sound_el_med'].median():.0f} deg")
print("matched aircraft class x station:\n", pd.crosstab(out["verdict"], out["station"]).to_string())
low = out[~out["match"]]
print("unmatched: sound elevation <10 deg share", round(float((low["sound_el_med"] < 10).mean()), 3),
      "| by station", low.groupby("station")["sound_el_med"].apply(lambda s: round(float((s < 10).mean()), 3)).to_dict())
