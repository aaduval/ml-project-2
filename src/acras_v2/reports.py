"""Aggregate summaries for the decision points (D2, D3) as Markdown. Only aggregate numbers, never raw data."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from acras_v2.config import BLOCK_SLICES
from acras_v2.dataset import FrameStore, window_ok

STATIONS = ("ACRAS1-8", "ACRAS2-8")


def md_table(df: pd.DataFrame, floatfmt: str = "{:.1f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, float) else str(v) for v in r.tolist()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def feasibility_section(table: pd.DataFrame, min_hours: int = 15) -> str:
    t = table[table["flight_hours"] >= min_hours].copy()
    n_full = int((t["flight_hours"] >= 24).sum())
    out = [f"Days with flight data: {len(t)}, of which {n_full} with all 24 hours."]
    if n_full < len(t):
        out.append(
            f"Days with {min_hours} to 23 hours miss part of the night, so their counts miss the rare night passages."
        )
    out.append("")
    rows = []
    for s in STATIONS:
        p = t[f"n_passages__{s}"]
        pis = t[f"n_passages_piston__{s}"]
        pos = t[f"n_positive__{s}"] / 86_400
        dc = t[f"n_dont_care__{s}"] / 86_400
        rows.append(
            {"station": s, "passages/day mean": p.mean(), "median": float(p.median()), "p10": float(p.quantile(0.1)),
             "p90": float(p.quantile(0.9)), "days with 0": int((p == 0).sum()), "piston share %": 100 * pis.sum()
             / max(p.sum(), 1), "positive %": 100 * pos.mean(), "don't-care %": 100 * dc.mean()}
        )  # fmt: skip
    out += [md_table(pd.DataFrame(rows)), ""]
    by = (
        t.groupby("season")[["n_passages", "n_passages_piston", "n_passages_turboprop"]]
        .mean()
        .reindex(["DJF", "MAM", "JJA", "SON"])
        .reset_index()
    )
    by.columns = ["season", "passages/day (both stations)", "piston", "turboprop"]
    out += ["Per season (both stations together):", "", md_table(by), ""]
    by = t.groupby("source_regime")[["n_passages", "n_passages_piston"]].agg(["mean", "count"])
    by.columns = [f"{a} {b}" for a, b in by.columns]
    out += ["Per flight-source period:", "", md_table(by.reset_index()), ""]
    dc_total = t["n_dont_care"].sum()
    out.append(
        f"Don't-care frames: {100 * dc_total / (len(t) * 2 * 86_400):.2f}% of all frames; of these, "
        f"{100 * t['n_dc_unknown_only'].sum() / max(dc_total, 1):.1f}% only because of aircraft of unknown type, "
        f"{100 * t['n_dc_edge_only'].sum() / max(dc_total, 1):.1f}% only because of track ends. Negative frames that "
        f"would be don't-care if objects on the ground counted: "
        f"{100 * t['n_ground_ignored'].sum() / (len(t) * 2 * 86_400):.2f}% of all frames."
    )
    return "\n".join(out)


def selection_section(split: dict, table: pd.DataFrame) -> str:
    t = table.set_index("day")
    rows = []
    for d in split["test"] + split["train"]:
        r = t.loc[d]
        rows.append(
            {"day": d, "weekday": pd.Timestamp(d).day_name()[:3], "role": split["reason"][d], "fold":
             split["folds"].get(d, ""), "season": r["season"], "condition": r.get("condition", ""), "flight source":
             r["source_regime"], "propeller passages (1-8 / 2-8)": f"{int(r['n_passages__ACRAS1-8'])} / "
             f"{int(r['n_passages__ACRAS2-8'])}", "piston": int(r["n_passages_piston"])}
        )  # fmt: skip
    return md_table(pd.DataFrame(rows))


def build_section(summary: pd.DataFrame, split: dict) -> str:
    s = summary.copy()
    s["role"] = ["test" if d in split["test"] else "train" for d in s["day"]]
    s["uptime %"] = 100 * s["valid_s"] / 86_400
    agg = s.groupby(["role", "station"]).agg(
        station_days=("day", "count"),
        uptime_mean=("uptime %", "mean"),
        uptime_min=("uptime %", "min"),
        positive=("n_positive", "sum"),
        dont_care=("n_dont_care", "sum"),
        negative=("n_negative", "sum"),
        passages=("n_passages", "sum"),
    )
    low = s[s["uptime %"] < 90][["day", "station", "uptime %"]]
    out = [md_table(agg.reset_index())]
    if len(low):
        out += ["", "Station-days below 90% uptime:", "", md_table(low)]
    return "\n".join(out)


def d3_section(split: dict, store: FrameStore | None = None, step: int = 60) -> str:
    """Value ranges and per-bin statistics on the training days (every `step`-th second), window loss."""
    store = store or FrameStore()
    days = [date.fromisoformat(d) for d in split["train"]]
    out = []
    rows, binrows = [], []
    for st in STATIONS:
        samples = []
        for d in days:
            f, v = store.frames(st, d), store.valid(st, d)
            if f is None:
                continue
            idx = np.flatnonzero(v)[::step]
            samples.append(np.asarray(f[idx]))
        if not samples:
            continue
        x = np.concatenate(samples).astype(np.float32)
        for name, sl in BLOCK_SLICES.items():
            b = x[:, sl]
            p = np.percentile(b, [0.1, 1, 50, 99, 99.9])
            rows.append({"station": st, "block": name, "p0.1": p[0], "p1": p[1], "median": p[2], "p99": p[3],
                         "p99.9": p[4], "zero %": 100 * float((b == 0).mean())})  # fmt: skip
            mean_bin, std_bin = b.mean(axis=0), b.std(axis=0)
            binrows.append({"station": st, "block": name, "bin mean min": float(mean_bin.min()), "bin mean max":
                            float(mean_bin.max()), "bin std min": float(std_bin.min()), "bin std median":
                            float(np.median(std_bin)), "bin std max": float(std_bin.max())})  # fmt: skip
    out += ["Value percentiles per block (training days, valid frames, 1 in " + str(step) + " seconds):", ""]
    out += [md_table(pd.DataFrame(rows)), "", "Spread of per-bin mean and std:", "", md_table(pd.DataFrame(binrows))]
    loss = []
    for st in STATIONS:
        tot_valid, ok = 0, {n: 0 for n in (10, 30, 60, 120)}
        for d in days:
            v = store.valid(st, d)
            tot_valid += int(v.sum())
            for n in ok:
                ok[n] += int(window_ok(st, d, n, store).sum())
        loss.append({"station": st, "valid frames": tot_valid, **{f"N={n} kept %": 100 * ok[n] / max(tot_valid, 1)
                     for n in ok}})  # fmt: skip
    out += ["", "Windows kept by the all-frames-valid rule (share of valid frames whose window is complete):", ""]
    out.append(md_table(pd.DataFrame(loss)))
    return "\n".join(out)


def audit_section(aircraft: pd.DataFrame, passages: pd.DataFrame, classes: pd.DataFrame) -> str:
    """How aircraft got their class (aggregates only: type codes, never addresses)."""
    from acras_v2.config import FAR_RADIUS_M

    far_km = FAR_RADIUS_M / 1000
    a = aircraft[aircraft["min_dist_m"] < FAR_RADIUS_M]
    out = [
        f"Aircraft heard within {far_km:.0f} km of a station over the whole period (one aircraft counted once per "
        "class, whatever the number of days):",
        "",
    ]
    rows = []
    for cls, g in a.groupby("cls"):
        rows.append({"class": cls, "aircraft": g["icao24"].nunique(), "station-days": len(g),
                     "of which within 5 km": int((g["min_dist_m"] < 5000).sum()),
                     "airborne within far radius": int((g["min_dist_air_m"] < FAR_RADIUS_M).sum())})  # fmt: skip
    out += [md_table(pd.DataFrame(rows)), ""]
    src = a.groupby("type_source").agg(station_days=("icao24", "size"), aircraft=("icao24", "nunique")).reset_index()
    out += ["How the type was found (aircraft-station-days within the far radius):", "", md_table(src), ""]
    fixed = a[(a["type_source"] != "adsb") & a["adsb_type_code"].notna() & (a["cls"] != "unknown")]
    out.append(
        f"Aircraft-station-days classified only thanks to the OpenSky fallback for ADS-B codes unknown to Doc 8643 "
        f"(the fix of R68): {len(fixed)}, of which {int((fixed['cls'] == 'propeller').sum())} propeller "
        f"(ADS-B codes: {', '.join(sorted(fixed['adsb_type_code'].unique())[:15]) or 'none'})."
    )
    out.append("")
    top = classes[classes["cls"] == "propeller"].sort_values("n_passages", ascending=False).head(20)
    top = top[["type_designator", "description", "engine", "n_passages", "n_aircraft_within_5km",
               "n_aircraft_within_far_airborne"]]  # fmt: skip
    top.columns = ["type", "description", "engine", "passages (both stations)", "aircraft within 5 km",
                   f"aircraft airborne within {far_km:.0f} km"]  # fmt: skip
    out += ["Most frequent propeller types (passages within 5 km, whole period):", "", md_table(top), ""]
    pe = passages.groupby(["station", "engine"]).size().unstack(fill_value=0)
    pe["total"] = pe.sum(axis=1)
    pe["piston %"] = 100 * pe.get("piston", 0) / pe["total"]
    out += ["Propeller passages within 5 km, whole period:", "", md_table(pe.reset_index()), ""]
    unk = a[a["cls"] == "unknown"]
    codes = unk["adsb_type_code"].fillna("(none)").value_counts().head(15)
    out.append(
        f"Aircraft of unknown type within {far_km:.0f} km: {unk['icao24'].nunique()} aircraft, "
        f"{len(unk)} aircraft-station-days. Their ADS-B type codes (most frequent first): "
        + ", ".join(f"{k} ({v})" for k, v in codes.items())
        + "."
    )
    odd = a[a["description"].fillna("").str[:1].isin(["G", "T"])]
    out.append(
        f"Gyrocopters and tiltrotors (description G... or T..., class unknown by rule) within {far_km:.0f} km: "
        f"{odd['icao24'].nunique()} aircraft ({', '.join(sorted(odd['type_designator'].dropna().unique())) or '-'})."
    )
    return "\n".join(out)


def far_radius_section() -> str:
    """Label shares over the whole period under the two earlier rules (kept copies) and the current one."""
    from acras_v2.config import DERIVED, FAR_RADIUS_M
    from acras_v2.days import load_feasibility

    earlier = (("8 km, ground counted", "feasibility_far8km"), ("10 km, ground counted", "feasibility_far10km_ground"))
    variants = [
        (name, pd.concat([pd.read_json(f) for f in sorted((DERIVED / d).glob("*.json"))], ignore_index=True))
        for name, d in earlier
        if (DERIVED / d).exists()
    ]
    if not variants:
        return ""
    variants.append((f"{FAR_RADIUS_M / 1000:.0f} km, ground ignored (current)", load_feasibility()))
    rows = []
    for name, t in variants:
        t = t[t["flight_hours"] >= 24]
        for st, g in t.groupby("station"):
            n = 86_400 * len(g)
            rows.append({"far radius and ground rule": name, "station": st, "days": len(g),
                         "positive %": 100 * g["n_positive"].sum() / n,
                         "don't-care %": 100 * g["n_dont_care"].sum() / n,
                         "negative %": 100 * g["n_negative"].sum() / n,
                         "don't-care only from unknown types %": 100 * g["n_dc_unknown_only"].sum() / n,
                         "passages": int(g["n_passages"].sum())})  # fmt: skip
    return md_table(pd.DataFrame(rows), floatfmt="{:.2f}")


def audibility_section() -> str:
    from acras_v2.config import DERIVED
    from acras_v2.research.audibility import summary_tables

    path = DERIVED / "audibility.parquet"
    if not path.exists():
        return ""
    ref, curve = summary_tables(pd.read_parquet(path))
    out = [
        "Line excess (dB): how far the strongest narrow line of 40 to 500 Hz rises above the station's background "
        "(method in `src/acras_v2/research/audibility.py`). Training days only. Figure: "
        "`data/v2/derived/plots/audibility_vs_distance.png`.",
        "",
        "Reference seconds (background: no aircraft nearby, daytime; jet: a jet within 3 km, no propeller):",
        "",
        md_table(ref),
        "",
        "Seconds around propeller passages, by airborne slant range: median line excess, and share of seconds above "
        "the station's background p95 (5% of background seconds are above it by construction).",
        "",
    ]
    for st, g in curve.groupby("station"):
        wide = g.pivot_table(index="km", columns="engine", values=["median", "above_bg_p95", "n"], aggfunc="first")
        wide.columns = [f"{eng} {m}" for m, eng in wide.columns]
        order = [f"{e} {m}" for e in ("turboprop", "piston") for m in ("median", "above_bg_p95", "n")]
        wide = wide[[c for c in order if c in wide.columns]]
        wide = wide.rename(columns=lambda c: c.replace("above_bg_p95", "% above p95").replace(" median", " median dB"))
        wide = wide.reindex(sorted(wide.index, key=lambda k: int(k.split("-")[0]))).reset_index()
        out += [f"**{st}**", "", md_table(wide), ""]
    return "\n".join(out)


def data_build_report(out_path, with_d3: bool = True) -> None:
    """Write the D2/D3 summary: feasibility over the period, chosen days, build, inputs for standardization."""
    import json
    from pathlib import Path

    from acras_v2.config import CONFIGS, DERIVED

    table = pd.read_parquet(DERIVED / "days.parquet")
    split = json.loads((CONFIGS / "splits.json").read_text(encoding="utf-8"))
    parts = ["# Data build: feasibility, day selection, frames and labels", ""]
    parts += ["Generated by `python -m acras_v2.cli report`. Aggregate numbers only.", ""]
    parts += ["## Feasibility over the whole period", "", feasibility_section(table), ""]
    parts += ["## Chosen days", "", f"Rule: {split['rule']}", "", selection_section(split, table), ""]
    summary_path = DERIVED / "build_summary.parquet"
    if summary_path.exists():
        parts += ["## Build", "", build_section(pd.read_parquet(summary_path), split), ""]
    far = far_radius_section()
    if far:
        parts += [
            "## Far radius and ground rule: earlier vs current",
            "",
            "Whole period, days with 24 flight hours.",
            "",
        ]
        parts += [far, ""]
    if (DERIVED / "aircraft").exists():
        from acras_v2.research.audit import run_audit

        parts += ["## Aircraft classes (audit)", "", audit_section(*run_audit()), ""]
    aud = audibility_section()
    if aud:
        parts += ["## Audibility vs distance", "", aud, ""]
    if with_d3:
        parts += ["## Inputs for D3 (standardization)", "", d3_section(split), ""]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(parts), encoding="utf-8")
