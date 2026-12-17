"""Inaudible-pass counts per station and ISO week (Monday) -> CSV. Usage: python inaud_counts.py OUT.csv"""
import sys

import pandas as pd

from acras_v1.config import CFG
from acras_v1.labels import inaudible_path

d = pd.read_parquet(inaudible_path(CFG))
day = pd.to_datetime(d["start_ts"], unit="s", utc=True).dt.normalize()
d["week"] = (day - pd.to_timedelta(day.dt.day_of_week, unit="D")).dt.date.astype(str)
d.groupby(["station", "week"]).size().rename("n").reset_index().to_csv(sys.argv[1], index=False)
print(len(d), "inaudible passes")
