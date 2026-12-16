"""Stage-1 before/after comparison (aggregates only). Usage:
python compare_s1.py BEFORE_DIR AFTER_DIR [INAUD_BEFORE.csv INAUD_AFTER.csv]
BEFORE/AFTER hold snapshot.py output (calibration.json, label_seconds.csv); the optional CSVs are
inaudible-pass counts per station and week. Windows are not compared: stage 1 does not rebuild them.
"""

import json
import sys
from pathlib import Path

import pandas as pd

NEW_WEEKS = ("2026-04-13", "2026-05-25", "2026-09-14")
WEEK_S = 7 * 86400
b, a = Path(sys.argv[1]), Path(sys.argv[2])

cb, ca = (json.loads((d / "calibration.json").read_text()) for d in (b, a))
print("== delay fit")
for st in sorted(cb["delta_s"]):
    print(f"  {st}: delta {cb['delta_s'][st]} -> {ca['delta_s'][st]} s, fit passes "
          f"{cb['n_passes'][st]} -> {ca['n_passes'][st]}, fallback {cb['fallback'][st]} -> {ca['fallback'][st]}")

lb, la = (pd.read_csv(d / "label_seconds.csv") for d in (b, a))
for df in (lb, la):
    df["new"] = df["week"].isin(NEW_WEEKS)
old_b = lb[~lb["new"]].pivot_table(index="station", columns="label", values="seconds", aggfunc="sum")
old_a = la[~la["new"]].pivot_table(index="station", columns="label", values="seconds", aggfunc="sum")
print("\n== label seconds on the 26 old weeks (millions): before -> after (change %)")
for st in old_b.index:
    parts = [f"{lab} {old_b.loc[st, lab] / 1e6:.3f} -> {old_a.loc[st, lab] / 1e6:.3f} "
             f"({(old_a.loc[st, lab] / old_b.loc[st, lab] - 1) * 100:+.1f} %)" for lab in old_b.columns]
    print(f"  {st}: " + "; ".join(parts))

key = ["station", "week", "label"]
m = lb[~lb["new"]].merge(la[~la["new"]], on=key, how="outer", suffixes=("_b", "_a")).fillna(0)
m["d"] = m["seconds_a"] - m["seconds_b"]
big = m[(m["label"].isin(["PROP", "UNSURE"])) & (m["d"].abs() > 0.05 * m["seconds_b"].clip(lower=1000))]
print(f"\n== old station-weeks whose PROP or UNSURE seconds moved by more than 5 %: {len(big)}")
if len(big):
    print(big.sort_values("d", key=abs, ascending=False).head(12)[key + ["seconds_b", "seconds_a"]]
          .to_string(index=False))

print("\n== new weeks (seconds by label; share of the week's 604,800 s labelled)")
nw = la[la["new"]].pivot_table(index=["station", "week"], columns="label", values="seconds", aggfunc="sum")
nw["coverage"] = nw.sum(axis=1) / WEEK_S
med = la[~la["new"]].pivot_table(index=["station", "week"], columns="label", values="seconds", aggfunc="sum")
med["coverage"] = med.sum(axis=1) / WEEK_S
print(nw.round(3).to_string())
print("  old-week median per station:")
print(med.groupby("station").median().round(3).to_string())
print("  PROP seconds added by the new weeks:",
      {st: int(g["PROP"].sum()) for st, g in nw.groupby("station")},
      "vs old weeks", {st: int(v) for st, v in old_a["PROP"].items()})

if len(sys.argv) > 4:
    ib, ia = pd.read_csv(sys.argv[3]), pd.read_csv(sys.argv[4])
    for df in (ib, ia):
        df["new"] = df["week"].isin(NEW_WEEKS)
    print("\n== inaudible passes per station (old weeks before -> after; new weeks after)")
    for st in sorted(set(ib["station"]) | set(ia["station"])):
        ob = int(ib[(ib["station"] == st) & ~ib["new"]]["n"].sum())
        oa = int(ia[(ia["station"] == st) & ~ia["new"]]["n"].sum())
        na = int(ia[(ia["station"] == st) & ia["new"]]["n"].sum())
        print(f"  {st}: {ob} -> {oa} (old weeks), +{na} in new weeks")
