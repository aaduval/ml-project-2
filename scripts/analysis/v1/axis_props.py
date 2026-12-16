"""How many ACRAS2-8 val core PROP passes fly the airport-path sector (bearing 30-150 deg at
closest approach), and the CNN's val recall in and out of it. Aggregates only."""
import numpy as np
import pandas as pd

from acras_v1.config import CFG
from acras_v1.evaluate import (
    events_from_scores,
    match_events,
    pass_outcomes,
    threshold_for_far,
)
from acras_v1.flights import load_tracks
from acras_v1.geometry import station_geometry
from acras_v1.research.run import load_scores

rows = []
for k in range(CFG.n_groups):
    d = CFG.results_dir() / "research" / "x0_cnn" / f"fold{k}"
    segs = load_scores(d / "val_scores.parquet")["PROP"]
    truth = pd.read_parquet(d / "val_truth_PROP.parquet")
    th = threshold_for_far(segs, truth, CFG.max_fa_per_hour, CFG)
    m = match_events([e for s in segs for e in events_from_scores(s, th, CFG)], truth, segs, CFG)
    po = pass_outcomes(m, truth, segs, CFG).merge(truth[["pass_id", "core_start", "core_end"]], on="pass_id")
    po = po[po["core"] & po["scorable"] & (po["cls"] == "PROP")]
    rows.append(po)
po = pd.concat(rows)
az = []
for _, r in po.iterrows():
    _, icao, start = r["pass_id"].split("|")
    t = load_tracks(CFG, int(r["core_start"]) - 300, int(r["core_end"]) + 300)
    t = t[t["icao24"] == icao]
    g = station_geometry(t["lat"].to_numpy(), t["lon"].to_numpy(), t["alt_m"].to_numpy(), CFG.stations[r["station"]])
    az.append(g.azimuth_deg[np.argmin(g.slant_km)] if len(t) else np.nan)
po["az"] = az
po["axis"] = po["az"].between(30, 150)
print(po.groupby(["station", "axis"])["detected"].agg(["size", "mean"]).round(3).to_string())
