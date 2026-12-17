"""Absolute sound azimuth of each CNN false alarm (circular mean of the per-second peak), by
verdict and station, in 30 deg sectors; share in the top two opposite sectors. Aggregates only."""
import numpy as np
import pandas as pd

from acras_v1.calibrate import measured_direction
from acras_v1.config import CFG
from acras_v1.download import load_sound

df = pd.read_csv("results/fa_analysis/fa_aircraft_x0_cnn_tol10.csv")  # written by fa_aircraft.py
az, el = [], []
for _, r in df.iterrows():
    m = measured_direction(load_sound(CFG, r.station, int(r.start_ts), int(r.end_ts) + 1))
    m = m[m["peak"] > 0]
    a = np.radians(m["az_deg"].to_numpy())
    az.append(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360 if len(a) else np.nan)
    el.append(m["el_deg"].median() if len(m) else np.nan)
df["az"], df["el"] = az, el
df["jet"] = df["match"] & df["m_cls"].isin(["JET", "HELI"])
df["sector"] = (df["az"] // 30 * 30).astype("Int64")
for (st, jet), g in df.groupby(["station", "jet"]):
    c = g["sector"].value_counts().sort_index()
    axis = max(((c.get(s, 0) + c.get((s + 180) % 360, 0)), s) for s in range(0, 180, 30))
    print(f"{st} {'jet-matched' if jet else 'other FAs'} n={len(g)}: sectors {c.to_dict()} | "
          f"top opposite pair {axis[1]}/{axis[1]+180} deg holds {axis[0]/len(g):.0%} | el median {g['el'].median():.0f}")
