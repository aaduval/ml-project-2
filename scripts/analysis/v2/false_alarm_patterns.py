import sys
from datetime import date
import numpy as np, pandas as pd
from acras_v2.evaluation import load_labels
from acras_v2.models.training import fold_days, load_split
from acras_v2.schema import NEGATIVE, POSITIVE
from acras_v2.models.features import FEATURE_NAMES
from acras_v2.config import FEATURES

fa = pd.read_parquet(sys.argv[1]).sort_values(["station", "start_t"])
# clusters: alarms of one station less than G s apart
for g in (5, 30, 60):
    gap = fa.groupby("station")["start_t"].diff().to_numpy() - fa.groupby("station")["duration_s"].shift().to_numpy()
    new = ~(gap <= g)
    print(f"episodes if alarms closer than {g:>2} s are merged: {new.sum()} (from {len(fa)})")

# local time, weekend
loc = pd.to_datetime(fa["start_t"], unit="s", utc=True).dt.tz_convert("Europe/Zurich")
fa["local_h"] = loc.dt.hour
fa["weekend"] = loc.dt.dayofweek >= 5
print("\nAlarms by local hour band")
print(pd.cut(fa["local_h"], [0, 6, 9, 12, 15, 18, 21, 24], right=False).value_counts(sort=False))
print("night 23-05 local:", int(((fa["local_h"] >= 23) | (fa["local_h"] < 5)).sum()))

split = load_split("44days")
days = sorted({d for k in range(5) for d in fold_days(split, k)[1]})
lab, pas = load_labels([date.fromisoformat(d) for d in days])
dd = pd.DataFrame({"day": days})
dd["weekend"] = pd.to_datetime(dd["day"]).dt.dayofweek >= 5
fa["day"] = loc.dt.date.astype(str)  # local day
fa_day = pd.to_datetime(fa["start_t"], unit="s").dt.date.astype(str)
dd["fa"] = dd["day"].map(fa_day.value_counts()).fillna(0)
pas_day = pd.to_datetime(pas["start_t"], unit="s").dt.date.astype(str)
dd["prop_passages"] = dd["day"].map(pas_day.value_counts()).fillna(0)
jet = lab[(lab["label"] == NEGATIVE) & (lab["jet_dist_m"] < 5000)]
dd["jet_seconds"] = dd["day"].map(pd.to_datetime(jet["t"], unit="s").dt.date.astype(str).value_counts()).fillna(0)
print("\nPer day (both stations), weekday vs weekend")
print(dd.groupby("weekend")[["fa", "prop_passages", "jet_seconds"]].agg(["count", "mean"]).round(1))
print("correlation across days, false alarms vs propeller passages:", round(dd["fa"].corr(dd["prop_passages"]), 2),
      "| vs jet seconds:", round(dd["fa"].corr(dd["jet_seconds"]), 2))

# moving source: azimuth speed distribution
cache = {}
def feat(station, t):
    d = pd.to_datetime(t, unit="s").date().isoformat()
    if (station, d) not in cache:
        cache[(station, d)] = np.load(FEATURES / station / f"{d}.npy", mmap_mode="r")
    return np.asarray(cache[(station, d)][int(t % 86400)])
rng = np.random.default_rng(1)
def samp(df, n=4000):
    df = df.iloc[rng.choice(len(df), min(n, len(df)), replace=False)]
    return pd.DataFrame([feat(s, t) for s, t in zip(df["station"], df["t"])], columns=FEATURE_NAMES)
P, N = samp(lab[lab["label"] == POSITIVE]), samp(lab[lab["label"] == NEGATIVE])
def shares(x):
    return pd.Series({">1 deg/s": (x["azimuth_speed_deg_s"] > 1).mean(), "line >20 dB": (x["line_db"] > 20).mean(),
                      "both": ((x["azimuth_speed_deg_s"] > 1) & (x["line_db"] > 20)).mean()})
print("\nShare of seconds / alarms with a moving source and a strong line")
print(pd.DataFrame({"false alarms": shares(fa), "propeller s": shares(P), "negative s": shares(N)}).round(2))
