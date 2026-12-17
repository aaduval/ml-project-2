"""What makes the CNN's false alarms at 5 per station-day, on the validation days. Aggregates only."""
import sys
from datetime import date
import numpy as np, pandas as pd
from acras_v2.research.errors import false_alarms_at
from acras_v2.research.runs import load_counts
from acras_v2.evaluation import load_labels
from acras_v2.models.training import fold_days, load_split
from acras_v2.models.features import FEATURE_NAMES
from acras_v2.config import DERIVED, FEATURES
from acras_v2.schema import NEGATIVE, POSITIVE

name, rate = sys.argv[1], float(sys.argv[2])
pd.set_option("display.width", 200)
counts = load_counts(name)
fa = false_alarms_at(name, counts, rate)
split = load_split("44days")
days = sorted({d for k in range(5) for d in fold_days(split, k)[1]})
lab, pas = load_labels([date.fromisoformat(d) for d in days])
print(f"{len(fa)} false alarms on {lab.groupby('station')['t'].apply(lambda t: (t // 86400).nunique()).sum()} station-days")

# --- chance: how often is an aircraft near on a random negative second
neg = lab[lab["label"] == NEGATIVE]
def share(df, col, m):
    return (df[col] < m).groupby(df["station"]).mean().round(3)
print("\nRandom negative second, share with ...")
print(pd.DataFrame({"jet<5km": share(neg, "jet_dist_m", 5000), "heli<5km": share(neg, "heli_dist_m", 5000),
                    "any<10km": share(neg, "any_dist_m", 10000)}))
print("False alarms, share with ... (anywhere in the alarm)")
print(pd.DataFrame({"jet<5km": share(fa, "min_jet_dist_m", 5000), "heli<5km": share(fa, "min_heli_dist_m", 5000),
                    "any<10km": share(fa, "min_any_dist_m", 10000)}))

# --- features: mean over each alarm, against random positive and negative seconds
cache = {}
def feats(station, t0, t1):
    d = date.fromtimestamp(0).fromordinal(date(1970, 1, 1).toordinal() + int(t0 // 86400)).isoformat()
    key = (station, d)
    if key not in cache:
        cache[key] = np.load(FEATURES / station / f"{d}.npy", mmap_mode="r")
    a, b = int(t0 % 86400), int(t1 % 86400)
    if t1 // 86400 != t0 // 86400:
        b = 86399
    return np.nanmean(np.asarray(cache[key][a : b + 1]), axis=0)

F = pd.DataFrame([feats(s, a, b) for s, a, b in zip(fa["station"], fa["start_t"], fa["end_t"])], columns=FEATURE_NAMES)
rng = np.random.default_rng(0)
def sample(df, n=5000):
    df = df.iloc[rng.choice(len(df), size=min(n, len(df)), replace=False)]
    return pd.DataFrame([feats(s, t, t) for s, t in zip(df["station"], df["t"])], columns=FEATURE_NAMES)
P = sample(lab[lab["label"] == POSITIVE])
N = sample(neg)
cols = ["elevation_deg", "azimuth_speed_deg_s", "direction_peak", "line_db", "line_hz", "harmonic_db",
        "level_40_80", "level_80_120", "level_120_200", "level_200_300", "level_500_650", "n_lines", "line_moves_hz"]
print("\nMedian feature value: false alarms vs propeller seconds vs random negative seconds")
print(pd.DataFrame({"false alarms": F[cols].median(), "propeller": P[cols].median(), "negative": N[cols].median()}).round(2))

# --- a coarse cause per alarm
fa = fa.join(F[["elevation_deg", "azimuth_speed_deg_s", "line_db", "direction_peak"]])
jet = fa["min_jet_dist_m"] < 5000; heli = fa["min_heli_dist_m"] < 5000; any10 = fa["min_any_dist_m"] < 10000
sky = fa["elevation_deg"] >= 15; tonal = fa["line_db"] >= 8
fa["cause"] = np.select(
    [heli, jet, any10, sky & tonal, sky, tonal],
    ["helicopter <5 km", "jet <5 km", "other tracked aircraft 5-10 km", "no track, sound from the sky, clear line",
     "no track, sound from the sky, no clear line", "no track, low sound, clear line"],
    "no track, low sound, no clear line")
print("\nCoarse cause (first rule that applies)")
print(fa.groupby(["cause", "station"]).size().unstack(fill_value=0).assign(all=lambda x: x.sum(axis=1)).sort_values("all", ascending=False))

# --- length and confidence
fa["len"] = pd.cut(fa["duration_s"], [0, 1, 2, 4, 10, 1e6], labels=["1 s", "2 s", "3-4 s", "5-10 s", ">10 s"])
print("\nAlarm length"); print(fa.groupby(["len", "station"], observed=False).size().unstack(fill_value=0))
print("\nMedian max probability by length"); print(fa.groupby("len", observed=False)["max_probability"].median().round(3))

# --- days and weather
fa["day"] = pd.to_datetime(fa["start_t"], unit="s").dt.date.astype(str)
w = pd.read_parquet(DERIVED / "days.parquet")[["day", "condition", "precip_mm", "wind_mean_kmh", "gust_max_kmh"]]
w["day"] = w["day"].astype(str)
per = fa.groupby(["day", "station"]).size().rename("fa").reset_index().merge(w, on="day", how="left")
print("\nMost loaded station-days"); print(per.sort_values("fa", ascending=False).head(10).to_string(index=False))
alld = pd.DataFrame({"day": days}).merge(w, on="day", how="left")
cnt = fa.groupby("day").size()
alld["fa"] = alld["day"].map(cnt).fillna(0)
print("\nFalse alarms per day (both stations) by weather condition")
print(alld.groupby("condition")["fa"].agg(["count", "mean", "sum"]).round(1))

# --- night alarms at Tannay
night = fa[(fa["start_t"] % 86400) < 5 * 3600]
print("\nNight alarms (0-5 UTC) by station-day"); print(night.groupby(["station", "day"]).size().sort_values(ascending=False).head(8))

# --- most confident 20
top = fa.sort_values("max_probability", ascending=False).head(20)
top = top.assign(utc=pd.to_datetime(top["start_t"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S"))
print("\nTop 20 most confident")
print(top[["station", "utc", "duration_s", "max_probability", "min_any_dist_m", "min_jet_dist_m", "elevation_deg",
           "azimuth_speed_deg_s", "line_db", "cause"]].round(2).to_string(index=False))
fa.to_parquet(sys.argv[3])
