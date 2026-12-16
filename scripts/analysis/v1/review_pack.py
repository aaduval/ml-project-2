"""Review pack: renders sampled CNN false alarms (and a few real propeller hits for reference) from the
continuous val days as PNGs plus an index.html, for the user to look at on the laptop. Each image:
hum-removed LF spectrogram, azimuth and elevation histograms over time, and the score trace, over
the event +- PAD_S seconds. Images stay local; nothing is published. Usage:
python review_pack.py RUN OUT_DIR (RUN "heldout": Task 20's review list on the held-out days)"""

import html
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from acras_v1.background import preprocess
from acras_v1.config import CFG
from acras_v1.download import load_sound
from acras_v1.evaluate import events_from_scores, match_events, threshold_for_far
from acras_v1.research.run import load_scores

cfg = CFG
run, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
PAD_S, N_LF = 120, 123
QUOTA = {"no aircraft": 30, "untracked": 10, "jet or heli": 10, "real propeller (reference)": 6}
HIT = {"hit", "hit_at_range"}
rng = np.random.default_rng(0)

if run == "heldout":  # Task 20's review list, scored again around each event, plus 4 hits
    from acras_v1.detector import load_bundle, score_sound

    b = load_bundle(cfg.models_dir() / "final")
    mc = pd.read_csv(cfg.results_dir() / "manual_check.csv").assign(
        kind=lambda d: d["outcome"].map({"false_alarm": "no aircraft", "untracked": "untracked"}))
    e = pd.read_csv(cfg.results_dir() / "eval_events_cnn.csv")
    hits = e[(e["split"] == "eval") & (e["outcome"] == "hit")].drop_duplicates(["station", "start_ts"])
    hits = hits.sample(n=4, random_state=0).assign(kind="real propeller (reference)")
    rows, segs_by_fold = [], {}
    for k, r in enumerate(pd.concat([mc, hits]).itertuples()):
        a = int(r.start_ts) - PAD_S - cfg.hum_window_s
        seg = score_sound(b, load_sound(cfg, r.station, a, int(r.end_ts) + PAD_S + 1))
        segs_by_fold[k] = [seg]
        inside = (seg.ts >= r.start_ts) & (seg.ts <= r.end_ts)
        rows.append({"fold": k, "station": r.station, "kind": r.kind, "start_ts": int(r.start_ts),
                     "end_ts": int(r.end_ts), "peak": float(np.nanmax(seg.scores[inside])),
                     "threshold": b.threshold, "aircraft": ""})
    QUOTA = dict.fromkeys(("no aircraft", "untracked", "real propeller (reference)"), 50)
else:
    rows, segs_by_fold = [], {}
    for k in range(cfg.n_groups):
        d = cfg.results_dir() / "research" / run / f"fold{k}"
        segs = load_scores(d / "val_scores.parquet")["PROP"]
        truth = pd.read_parquet(d / "val_truth_PROP.parquet").set_index("pass_id")
        segs_by_fold[k] = segs
        th = threshold_for_far(segs, truth.reset_index(), cfg.max_fa_per_hour, cfg)
        events = [e for s in segs for e in events_from_scores(s, th, cfg)]
        m = match_events(events, truth.reset_index(), segs, cfg)
        for ev in events:
            r = m[(m["station"] == ev.station) & (m["start_ts"] >= ev.start_ts) & (m["start_ts"] <= ev.end_ts)]
            outs = set(r["outcome"])
            if not outs:
                continue
            near = r[r["outcome"].isin(["hit", "wrong_type"])]["pass_id"]
            near = truth.loc[[p for p in near if p in truth.index]].sort_values("min_slant_km")
            if "hit" in outs:
                kind = "real propeller (reference)"
            elif outs & HIT:
                continue
            elif len(near):
                kind = "jet or heli"
            elif "untracked" in outs:
                kind = "untracked"
            else:
                kind = "no aircraft"
            top = near.iloc[0] if len(near) else None
            rows.append({"fold": k, "station": ev.station, "kind": kind, "start_ts": ev.start_ts,
                         "end_ts": ev.end_ts, "peak": ev.peak, "threshold": th,
                         "aircraft": "" if top is None else f"{top['cls']} {top['min_slant_km']:.1f} km, "
                                                            f"elev {top['elev_at_min_deg']:.0f} deg"})
ev = pd.DataFrame(rows)
picked = pd.concat([g.sample(n=min(QUOTA[kind], len(g)), random_state=0)
                    for kind, g in ev.groupby("kind")]).sort_values(["kind", "station", "start_ts"])


def render(i: int, r: pd.Series) -> str:
    a, b = int(r.start_ts) - PAD_S, int(r.end_ts) + PAD_S
    f = preprocess(load_sound(cfg, r.station, a, b + 1), cfg)
    seg = next(s for s in segs_by_fold[r.fold] if s.station == r.station and s.ts[0] <= r.start_ts <= s.ts[-1])
    sel = (seg.ts >= a) & (seg.ts <= b)
    x = f.t - r.start_ts
    fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True,
                           gridspec_kw={"height_ratios": [3, 2, 1.3, 1]})
    ext = [x[0], x[-1]] if len(x) else [-PAD_S, PAD_S]
    if len(x):
        ax[0].imshow(f.spec[:, :N_LF].T, aspect="auto", origin="lower", cmap="magma",
                     extent=[*ext, 0, N_LF], vmin=0, vmax=np.nanpercentile(f.spec[:, :N_LF], 99.5))
        ax[1].imshow(f.az.T, aspect="auto", origin="lower", cmap="viridis", extent=[*ext, 0, 360])
        ax[2].imshow(f.el.T, aspect="auto", origin="lower", cmap="viridis", extent=[*ext, 0, 90])
    ax[0].set_ylabel("LF band (hum removed)\nlow -> high freq")
    ax[1].set_ylabel("azimuth (deg)")
    ax[2].set_ylabel("elevation (deg)")
    ax[3].plot(seg.ts[sel] - r.start_ts, seg.scores[sel], lw=1)
    ax[3].axhline(r.threshold, color="r", lw=0.8, ls="--")
    ax[3].set_ylim(0, 1.02)
    ax[3].set_ylabel("CNN score")
    ax[3].set_xlabel("seconds from alarm start")
    for axis in ax:
        axis.axvspan(0, r.end_ts - r.start_ts, color="w", alpha=0.12)
        axis.axvline(0, color="w" if axis is not ax[3] else "k", lw=0.6, ls=":")
    when = pd.Timestamp(int(r.start_ts), unit="s", tz="UTC").tz_convert("Europe/Zurich")
    fig.suptitle(f"#{i} {r.kind} | {r.station} | {when:%Y-%m-%d %H:%M:%S} local | "
                 f"{r.end_ts - r.start_ts + 1} s, peak {r.peak:.4f} | {r.aircraft}", fontsize=10)
    fig.tight_layout()
    name = f"{i:03d}.png"
    fig.savefig(out / name, dpi=90)
    plt.close(fig)
    return name


items = []
for i, (_, r) in enumerate(picked.iterrows()):
    name = render(i, r)
    items.append(f"<h3>#{i} {html.escape(r.kind)} - {r.station}</h3>"
                 f"<p>Your verdict: plane / not a plane / unsure</p><img src='{name}' width='100%'>")
(out / "index.html").write_text(
    "<html><body style='font-family:sans-serif;max-width:1100px;margin:auto'>"
    "<h1>False alarms to review (" + ("held-out" if run == "heldout" else "val") + " days, CNN)</h1><p>Each image: 2 min before to 2 min after the "
    "alarm (shaded). A propeller usually shows tonal lines (with a Doppler shift as it passes) and a "
    "direction peak that moves across azimuth and elevation. The images marked real propeller "
    "(reference) are real passes, for comparison.</p>" + "".join(items) + "</body></html>")
picked.to_csv(out / "picked.csv", index=False)
print(len(ev), "events;", picked["kind"].value_counts().to_dict(), "->", out / "index.html")
