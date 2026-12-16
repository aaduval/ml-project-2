"""The delivered CNN of the first approach and the new ones on the days neither has seen, under both sets of rules.

    python scripts/analysis/v2/compare_approaches.py .

Inputs (git-ignored): data/v2/runs/<run>/fold*.parquet (second approach), data/v2/runs/first_cnn/*.parquet (first CNN on the same frames),
data/v2/derived/first_truth/*.parquet (passes of the first approach, from the same flights). Both models are scored on the seconds both have,
fold by fold, each fold choosing its threshold for each false alarm rate. Days: our validation days that are scored
(not next to a test day) and more than one day away from every day the first approach used.
Writes the tables to data/v2/derived/compare_approaches/*.csv.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v2.config import DERIVED
from acras_v2.evaluation import EVERY_RUN, MERGED, MERGED_MIN_3, OPERATING_POINTS, day_counts, load_labels
from acras_v2.research.runs import RUNS_DATA, compare, recalls, score
from acras_v2.models.training import fold_days, load_split

OUT = DERIVED / "compare_approaches"
RULES = {"every run": EVERY_RUN, "merged 5 s": MERGED, "merged 5 s, min 3 s": MERGED_MIN_3}
OURS = ["cnn", "cnn_seed1", "cnn_seed2", "cnn_epochs16", "cnn_window10", "lightgbm_extra"]
KEYS = ["station", "t"]


def log_odds(p: pd.Series) -> np.ndarray:
    q = np.clip(p.to_numpy(float), 1e-7, 1 - 1e-7)
    return np.log(q / (1 - q))


def load_detections() -> tuple[dict[str, list[pd.DataFrame]], list[list[str]]]:
    """Detections of every model per fold, on the common seconds; and the days of each fold."""
    files = {}
    for f in (RUNS_DATA / "first_cnn").glob("*.parquet"):
        station, day = f.stem.split("_")
        files.setdefault(day, []).append(f)
    split, days, dets = load_split("44days"), [], {n: [] for n in ["first_cnn", *OURS]}
    for k in range(5):
        val = [d for d in fold_days(split, k)[1] if d in files]
        days.append(val)
        table = pd.concat([pd.read_parquet(f) for d in val for f in files[d]], ignore_index=True)
        table = table.rename(columns={"probability": "first_cnn"})
        for n in OURS:
            d = pd.read_parquet(RUNS_DATA / n / f"fold{k}.parquet").rename(columns={"probability": n})
            table = table.merge(d, on=KEYS)
        table = table.sort_values(KEYS, ignore_index=True)
        for n in dets:
            dets[n].append(table[[*KEYS, "sweep"]].assign(probability=table[n]))
    mean = lambda names: [  # noqa: E731
        dets[names[0]][k].assign(
            probability=1 / (1 + np.exp(-np.mean([log_odds(dets[n][k]["probability"]) for n in names], axis=0)))
        )
        for k in range(5)
    ]
    dets["cnn, 3 seeds averaged"] = mean(["cnn", "cnn_seed1", "cnn_seed2"])
    dets["cnn and first_cnn averaged"] = mean(["cnn", "first_cnn"])
    dets["cnn and lightgbm averaged"] = mean(["cnn", "lightgbm_extra"])
    return dets, days


# ------------------------------------------------------------------------------------------------------ our rules


GROUPS = {
    "all": lambda p: np.ones(len(p), bool),
    "elevation 15 or more": lambda p: p.elev_closest_deg >= 15,
    "elevation 5 to 15": lambda p: p.elev_closest_deg < 15,
    "elevation 15 to 30": lambda p: p.elev_closest_deg.between(15, 30, inclusive="left"),
    "elevation 30 or more": lambda p: p.elev_closest_deg >= 30,
    "up to 3 km": lambda p: p.min_dist_m <= 3000,
    "3 to 5 km": lambda p: p.min_dist_m > 3000,
    "3 to 5 km, 15 or more": lambda p: (p.min_dist_m > 3000) & (p.elev_closest_deg >= 15),
    "piston": lambda p: p.engine == "piston",
    "piston, 15 or more": lambda p: (p.engine == "piston") & (p.elev_closest_deg >= 15),
    "turboprop": lambda p: p.engine == "turboprop",
    "Sauverny": lambda p: p.station == "ACRAS1-8",
    "Tannay": lambda p: p.station == "ACRAS2-8",
}


def our_rules(dets: dict, days: list[list[str]]) -> None:
    labels = [load_labels([date.fromisoformat(d) for d in v]) for v in days]
    rows, groups, versus, kept = [], [], [], {}
    for rule_name, rule in RULES.items():
        counts = {n: [day_counts(d, *labels[k], rule=rule) for k, d in enumerate(v)] for n, v in dets.items()}
        kept[rule_name] = counts
        for n, c in counts.items():
            high = np.mean(recalls(c, mask=lambda p: np.asarray(p.elev_closest_deg >= 15)))
            rows.append([rule_name, n, *recalls(c), score(c), high])
            if n != "first_cnn":
                x = compare(c, counts["first_cnn"])
                versus.append([rule_name, n, "first_cnn", x.difference, x.low, x.high, x.folds_better])
            if n not in ("first_cnn", "cnn"):
                x = compare(c, counts["cnn"])
                versus.append([rule_name, n, "cnn", x.difference, x.low, x.high, x.folds_better])
        for g, f in GROUPS.items():
            mask = lambda p, f=f: np.asarray(f(p))  # noqa: E731
            n_pass = sum(int(mask(c.passages).sum()) for c in counts["cnn"])
            for n in ("first_cnn", "cnn", "cnn and first_cnn averaged"):
                r = recalls(counts[n], mask=mask)
                groups.append([rule_name, g, n_pass, n, *r, r.mean()])
    names = [f"at_{r:g}" for r in OPERATING_POINTS]
    save(pd.DataFrame(rows, columns=["rule", "model", *names, "score", "score_15deg"]), "our_rules")
    save(pd.DataFrame(versus, columns=["rule", "model", "against", "difference", "low", "high", "folds"]), "versus")
    save(pd.DataFrame(groups, columns=["rule", "group", "passages", "model", *names, "score"]), "groups")
    # Which passages only one of them detects, at 5 false alarms per station-day
    both = []
    for a, b in zip(kept["merged 5 s"]["first_cnn"], kept["merged 5 s"]["cnn"], strict=True):
        hit = []
        for c in (a, b):
            rate = c.false_alarms.sum(axis=(0, 1)) / c.station_days.sum()
            over = np.flatnonzero(rate > 5)
            hit.append(c.passages["p_max"].to_numpy() >= c.thresholds[over[-1] + 1 if over.size else 0])
        both.append(pd.DataFrame({"first_cnn": hit[0], "cnn": hit[1]}))
    print("\nPassages detected at 5 false alarms per station-day (merged 5 s)")
    print(pd.concat(both).value_counts().to_string())


# ---------------------------------------------------------------------------------------------------- rules of the first approach


def first_rules(dets: dict, days: list[list[str]], repo: Path) -> None:
    """Events, matching and passes of the first approach. Two ways to count a false alarm: its own (one per jet or helicopter
    overlapped, plus one per piece without any aircraft) and one per alarm that touches no propeller pass."""
    sys.path.insert(0, str(repo / "src"))
    from acras_v1.config import CFG
    from acras_v1.evaluate import ScoredSegment, _match_event, events_from_scores, pass_outcomes
    from acras_v1.research.curves import _pick

    rows = []
    for n in ("first_cnn", "cnn", "lightgbm_extra", "cnn and first_cnn averaged"):
        folds = []
        for k, table in enumerate(dets[n]):
            truth = pd.concat([pd.read_parquet(DERIVED / "first_truth" / f"{d}.parquet") for d in days[k]])
            truth = truth.drop_duplicates(["station", "pass_id"], keep="last", ignore_index=True)
            by = dict(tuple(truth.groupby("station")))
            segs = [
                ScoredSegment(st, g["t"].to_numpy(), g["probability"].to_numpy(np.float32), g["sweep"].to_numpy(bool))
                for (st, _), g in table.groupby(["station", table["t"] // 86_400])
            ]
            sweep = {
                st: np.unique(np.concatenate([s.ts[s.sweep] for s in segs if s.station == st])) for st in by
            }
            s = table["probability"].to_numpy(float)
            grid = np.unique(np.quantile(s, 1 - 10 ** np.linspace(-0.3, -5.5, 60)).astype(np.float32)).astype(float)
            out, hours = [], len(table) / 3600
            for th in grid:
                matched, fa_alarms = [], 0
                for seg in segs:
                    for ev in events_from_scores(seg, th, CFG):
                        m = _match_event(ev, by[seg.station], sweep.get(seg.station), CFG)
                        matched += m
                        kinds = {r["outcome"] for r in m}
                        fa_alarms += not kinds & {"hit", "hit_at_range"} and bool(kinds & {"false_alarm", "wrong_type"})
                md = pd.DataFrame(matched, columns=["station", "start_ts", "end_ts", "outcome", "pass_id"])
                po = pass_outcomes(md, truth, segs, CFG)
                core = po[po["core"] & po["scorable"]]
                n_fa = int(md["outcome"].isin(["false_alarm", "wrong_type"]).sum())
                out.append({"n": len(core), "hit": int(core["detected"].sum()), "rows": n_fa / hours * 24,
                            "alarms": fa_alarms / hours * 24})  # fmt: skip
            folds.append(out)
        for count in ("rows", "alarms"):
            line = [count, n]
            for level in OPERATING_POINTS:
                picks = [_pick([r | {"fa_day": r[count]} for r in f], level) for f in folds]
                line.append(sum(p["hit"] for p, ok in picks if ok) / sum(p["n"] for p, _ in picks))
            rows.append([*line, sum(f[0]["n"] for f in folds), np.mean(line[2:])])
            print(rows[-1], flush=True)
    names = [f"at_{r:g}" for r in OPERATING_POINTS]
    save(pd.DataFrame(rows, columns=["false alarms counted per", "model", *names, "passages", "score"]), "first_rules")


def save(table: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / f"{name}.csv", index=False)
    print(f"\n{name}\n{table.round(3).to_string(index=False)}", flush=True)


if __name__ == "__main__":
    detections, fold_lists = load_detections()
    print("days per fold", [len(d) for d in fold_lists], "total", sum(map(len, fold_lists)))
    print("seconds", sum(len(d) for d in detections["cnn"]))
    our_rules(detections, fold_lists)
    first_rules(detections, fold_lists, Path(sys.argv[1]))
