"""Aggregate snapshot of the data products R54 regenerates, for before/after comparison at each
stage: delay fit, inaudible flags, label seconds per class, training windows per class, all per
station and per study week. Aggregate counts only. Usage: python snapshot.py OUT_DIR"""

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v1.config import CFG
from acras_v1.dataset import week_groups, windows_dir
from acras_v1.labels import Label, calibration_path, inaudible_path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
cfg = CFG
data = cfg.data_dir()
groups = week_groups(cfg)


def monday(d: date) -> str:
    return (d - timedelta(days=d.weekday())).isoformat()


cal = json.loads(calibration_path(cfg).read_text()) if calibration_path(cfg).exists() else {}
(out / "calibration.json").write_text(json.dumps(cal, indent=1, sort_keys=True))

inaud = pd.read_parquet(inaudible_path(cfg)) if inaudible_path(cfg).exists() else pd.DataFrame()
flag = [c for c in inaud.columns if "audible" in c.lower()]
inaud_summary = {"rows": len(inaud), "columns": list(inaud.columns)}
if flag:
    inaud_summary["value_counts"] = {str(k): int(v) for k, v in inaud[flag[0]].value_counts().items()}
(out / "inaudible.json").write_text(json.dumps(inaud_summary, indent=1))

names = {int(v): k for k, v in Label.__members__.items()}
rows = []
for st in sorted(cfg.stations):
    for p in sorted((data / "interim" / "labels" / st).glob("*.parquet")):
        d = date.fromisoformat(p.stem)
        lab = pd.read_parquet(p, columns=["label"])["label"].to_numpy()
        vals, counts = np.unique(lab, return_counts=True)
        for v, c in zip(vals, counts, strict=True):
            rows.append({"station": st, "week": monday(d), "label": names.get(int(v), str(v)),
                         "seconds": int(c)})
labels = pd.DataFrame(rows).groupby(["station", "week", "label"], as_index=False)["seconds"].sum()
labels.to_csv(out / "label_seconds.csv", index=False)

rows = []
for p in sorted(windows_dir(cfg).glob("*/*.npz")):
    with np.load(p) as z:
        vals, counts = np.unique(z["label"], return_counts=True)
    for v, c in zip(vals, counts, strict=True):
        rows.append({"station": p.parent.name, "week": p.stem, "group": groups.get(p.stem),
                     "label": names.get(int(v), str(v)), "windows": int(c)})
wins = pd.DataFrame(rows)
wins.to_csv(out / "windows.csv", index=False)

pd.set_option("display.width", 200)
print("calibration:", json.dumps(cal, sort_keys=True)[:600])
print("inaudible:", inaud_summary)
print("label seconds by station x label (millions):")
print((labels.pivot_table(index="station", columns="label", values="seconds", aggfunc="sum") / 1e6).round(3))
print("windows by station x label:")
print(wins.pivot_table(index="station", columns="label", values="windows", aggfunc="sum"))
print("windows by group x label:")
print(wins.pivot_table(index="group", columns="label", values="windows", aggfunc="sum"))
print("wrote", out)
