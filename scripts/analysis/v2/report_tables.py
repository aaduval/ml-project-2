"""The tables and figures of the second approach that the report is written from.

    $env:ACRAS_V2_DATA_DIR = "<data folder>"                     # only when it is not data/v2
    uv run python scripts/analysis/v2/report_tables.py                    # everything, about 5 min
    uv run python scripts/analysis/v2/report_tables.py curves figures     # some parts only

Parts: curves, groups, averages, seeds, history, two_approaches, false_alarms, audibility, experiments, figures.

Writes aggregate numbers only, to artifacts/tables/v2/ (csv) and report/figures/*_v2.png. Never an aircraft
address, a single passage or alarm, a time, or a value per second. Trains nothing and writes nothing in the data folder.
`figures` and `experiments` read only files of the repository, so the figures can be drawn again without the data.

Reads, in the data folder (git-ignored, on the laptop that holds the data):
- runs/<run>.pkl: the counts per day of a run (false alarms and passages found at each threshold);
- runs/<run>/fold*.parquet: the detections of a run on its validation days, for the averages of runs that
  derived/smoothed_counts/ does not hold yet (cache of compare_smoothed.py, read when there), and for the crossed test;
- labels_elev5/: the labels of the validation days, for the same averages;
- derived/compare_approaches/*.csv: the tables of the comparison of the two approaches (compare_approaches.py, compare_approaches_smoothed.py,
  compare_approaches_gate.py, hit_rules.py, common_rule.py, scoring_rules.py, smoothing_delay.py), copied as they are;
- runs/first_cnn/ and derived/first_truth/: the delivered CNN of the first approach on the 26 common days (crossed test);
- false_alarm_audio/aircraft.parquet: the closest aircraft of each false alarm (false_alarm_aircraft.py);
- derived/audibility.parquet: the line excess of the seconds around passages (research/audibility.py).
Reads, in the repository: artifacts/tables/v2/runs.csv, artifacts/models/v2/<run>/cnn_meta_*.json (training
log), report/experiment_record.md (to check experiments.csv).

Validation days only: the 12 test days are closed and nothing here reads them. Every model is scored by the functions of
the project (research.runs.recalls, compare, of_station; final_model.averaged and smoothed through mix_and_smooth.py).

Checks, written to checks.csv. A single run must give back its line of runs.csv (4 decimals), an average of runs the
score written in the record (3 decimals). What does not is left out of the tables and named at the end of the run.
experiments.csv is the one table written by hand, from the record; the part `experiments` checks it against the record.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from mix_and_smooth import SPANS, one
from reference_weak_points import bins, of_days

from acras_v2 import final_model
from acras_v2.config import CONFIGS, DATA, DERIVED, ROOT
from acras_v2.days import season
from acras_v2.evaluation import OPERATING_POINTS
from acras_v2.labels import LABELS_VERSION
from acras_v2.research import audibility
from acras_v2.research.runs import (
    RUNS_CSV,
    RUNS_DATA,
    TABLES_DIR,
    Counts,
    compare,
    compare_seeds,
    load_counts,
    of_station,
    read_counts,
    recalls,
    score,
    split_name,
)

FIGURES = ROOT / "report" / "figures"
RECORD = ROOT / "report" / "experiment_record.md"
DECISIONS = "docs/superpowers/plans/2026-11-26-acras-prop-detector-rulings.md"
CACHE = DERIVED / "smoothed_counts"  # written by compare_smoothed.py; read only here
STATIONS = {"ACRAS1-8": "Sauverny", "ACRAS2-8": "Tannay"}
RECALLS = [f"recall_{r:g}fa" for r in OPERATING_POINTS]  # the names of runs.csv
CURVE_RATES = (0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.2, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 9, 10, 12, 15, 17.5, 20, 25,
               30, 40, 50)  # fmt: skip
WORKERS = 5
# Columns that would make a table a list of aircraft, passages, alarms or seconds
FORBIDDEN = {"icao24", "registration", "callsign", "type_designator", "start_t", "end_t", "t", "p_max", "probability",
             "local_time", "file", "type", "description"}  # fmt: skip


@dataclass(frozen=True)
class Model:
    key: str  # its name in the tables
    label: str
    runs: str  # one run, or several joined by "+": the mean of their log-odds, second by second
    mean_s: int = 0  # 30: then the mean of the log-odds over the last 30 s (final_model.smoothed)
    entry: str = ""  # entry of the record
    recorded: tuple[float, ...] = ()  # averages: score and share found at 1, 2, 5, 10 and 20 per day, in the record
    recorded_stations: tuple[float, ...] = ()  # averages: score of Sauverny, of Tannay, in the record


LATE = "tcn_big64_late30+tcn_big64_late30_seed1+cnn_recipe64_maps+cnn_recipe64_maps_seed1"
FIXED = "cnn_1hz+cnn_1hz_seed1+tcn_1hz+tcn_1hz_seed1"
PROPOSED = "+".join(final_model.RUNS)
MODELS_61 = (
    Model("lightgbm_61days", "LightGBM on 37 hand-made features", "lightgbm_61days", entry="18"),
    Model("cnn_61days", "first CNN (30 s window and 5 Hz bands)", "cnn_61days", entry="18"),
    Model("tcn_average", "first sequence network kept (averaged weights)", "tcn_average", entry="27"),
    Model("tcn_big64", "sequence network of the proposed model alone", "tcn_big64", entry="46"),
    Model("cnn_recipe64_maps", "window CNN of the proposed model alone", "cnn_recipe64_maps", entry="46"),
    Model("fixed_reference", "fixed reference: 4 networks at 1 Hz then a 30 s mean", FIXED, 30, "31",
          (0.877, 0.799, 0.848, 0.887, 0.918, 0.934), (0.876, 0.877)),  # fmt: skip
    Model("proposed", "proposed model: 4 networks then a 30 s mean", PROPOSED, 30, "47",
          (0.910, 0.857, 0.883, 0.922, 0.936, 0.949)),  # fmt: skip
    Model("proposed_late", "proposed model with sequence networks that answer 30 s later", LATE, 30, "47",
          (0.916, 0.862, 0.899, 0.925, 0.940, 0.954)),  # fmt: skip
)
MODELS_44 = (
    Model("constant", "the same probability every second", "constant", entry="1"),
    Model("line", "one feature: the strongest narrow line", "line", entry="1"),
    Model("logistic", "logistic regression on 37 hand-made features", "logistic", entry="1"),
    Model("lightgbm", "LightGBM on 37 hand-made features", "lightgbm", entry="1"),
    Model("lightgbm_extra", "LightGBM with the extra hours in training", "lightgbm_extra", entry="3"),
    Model("cnn", "first CNN with the extra hours in training", "cnn", entry="2"),
)
# Scores of single runs that the record gives under other rules than runs.csv: (value, where, why). They are written in
# checks.csv next to the score of runs.csv, for the reader; the reference of a single run is its line of runs.csv.
SCORED_AGAIN = (
    "Written before the holes in the flight data became don't-care: every run was then scored again and runs.csv has "
    f"the new score (R88)"
)
FIRST_RULE = (
    "Entries 1 to 12 use the first alarm rule (each run of consecutive seconds is an alarm): runs.csv has every run "
    "scored again with the common rule (header of the record)"
)
OTHER_RULES = {
    "lightgbm_61days": [(0.721, "record entry 18", SCORED_AGAIN)],
    "cnn_61days": [(0.811, "record entry 18", SCORED_AGAIN)],
    "line": [(0.038, "record entry 1", FIRST_RULE)],
    "logistic": [(0.246, "record entry 1", FIRST_RULE)],
    "lightgbm": [(0.641, "record entry 1", FIRST_RULE)],
    "lightgbm_extra": [(0.714, "record entry 18", SCORED_AGAIN)],
    "cnn": [(0.740, "record entry 2", FIRST_RULE), (0.810, "record entry 18", SCORED_AGAIN)],
}


class Checks:
    """Every number compared with its reference, and what is left out because it differs."""

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.left_out: list[str] = []

    def same(self, table: str, item: str, quantity: str, computed: float, reference: float, source: str, decimals: int,
             note: str = "", documented: bool = False) -> bool:  # fmt: skip
        """True when computed is the reference at this number of decimals. documented: a difference whose reason is
        written down, kept in the table for the reader and never a reason to leave something out."""
        ok = bool(abs(float(computed) - float(reference)) <= 0.5 * 10**-decimals + 1e-9)
        self.rows.append({"table": table, "item": item, "quantity": quantity, "computed": round(float(computed), 4),
                          "reference": reference, "reference_from": source, "decimals": decimals,
                          "same": "yes" if ok else "no", "note": note})  # fmt: skip
        return ok or documented

    def drop(self, table: str, item: str) -> None:
        self.left_out.append(f"{table}: {item}")

    def table(self) -> pd.DataFrame:
        out = pd.DataFrame(self.rows)
        gone = {tuple(x.split(": ", 1)) for x in self.left_out}
        kept = ["no" if x in gone else "yes" for x in zip(out["table"], out["item"], strict=True)]
        out.insert(8, "in_the_tables", kept)
        return out


def write(table: pd.DataFrame, name: str) -> None:
    """One csv under artifacts/tables/v2, refused when a column could hold single aircraft, passages or seconds."""
    bad = FORBIDDEN & {str(c).lower() for c in table.columns}
    if bad:
        raise ValueError(f"{name}: not an aggregate table, columns {sorted(bad)}")
    path = TABLES_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")
    print(f"wrote {path.relative_to(ROOT).as_posix()} ({len(table)} lines)")


def average_counts(names: list[str]) -> dict[str, list[Counts]]:
    """name -> [counts as it is, counts after the 30 s mean] of an average of runs, as compare_smoothed.py does.
    Read from its cache when there, computed otherwise (about 1 min per fold); nothing is written in the data folder."""
    out, todo = {}, []
    for n in dict.fromkeys(names):
        f = CACHE / f"{n}_v{LABELS_VERSION}.pkl"
        if f.exists():
            out[n] = read_counts(f.read_bytes())
        else:
            todo.append(n)
    if todo:
        print(f"scoring {len(todo)} averages from the detections: {', '.join(todo)}", flush=True)
        with ProcessPoolExecutor(WORKERS) as pool:
            res = list(pool.map(one, [(n, k) for n in todo for k in range(5)]))
        for j, n in enumerate(todo):
            out[n] = [[r[i] for r in res[5 * j : 5 * j + 5]] for i in range(len(SPANS))]
    return out


def counts_of(models: tuple[Model, ...]) -> dict[str, Counts]:
    averages = average_counts([m.runs for m in models if m.mean_s or "+" in m.runs])
    return {m.key: averages[m.runs][SPANS.index(m.mean_s)] if m.runs in averages else load_counts(m.runs)
            for m in models}  # fmt: skip


def size(counts: Counts) -> dict:
    return {"days": sum(len(c.days) for c in counts),
            "station_days_heard": round(sum(float(c.station_days.sum()) for c in counts), 1),
            "passages": sum(len(c.passages) for c in counts)}  # fmt: skip


def runs_table() -> pd.DataFrame:
    return pd.read_csv(RUNS_CSV, dtype=str, keep_default_na=False).set_index("name")


# ------------------------------------------------------------------------------------------------ detection curves


def curves(checks: Checks) -> None:
    """Share of passages found against false alarms per station-day, both stations together and each alone (its
    passages against its own false alarms). One folder per set of days: 44 and 61 days are never in one table."""
    table = runs_table()
    for split, models in (("61days", MODELS_61), ("44days", MODELS_44)):
        file, points, curve = f"curves_{split}/points.csv", [], []
        for m, counts in zip(models, counts_of(models).values(), strict=True):
            if split_name(counts) != split:
                raise ValueError(f"{m.key} is not scored on the {split} validation days")
            parts = {"all": counts} | {s: of_station(counts, s) for s in STATIONS}
            ok = True
            if m.recorded:  # an average of runs: the record is its only reference
                source = f"record entry {m.entry}"
                got = [score(counts), *recalls(counts)]
                for q, a, b in zip(["score", *RECALLS], got, m.recorded, strict=True):
                    ok &= checks.same(file, m.key, q, a, b, source, 3)
                for s, b in zip(STATIONS, m.recorded_stations, strict=False):
                    ok &= checks.same(file, m.key, f"score_{s}", score(parts[s]), b, source, 3)
            else:
                line = table.loc[m.runs]
                got = {"score": score(counts)} | dict(zip(RECALLS, recalls(counts), strict=True))
                got |= {f"score_{s}": score(parts[s]) for s in STATIONS}
                for q, a in got.items():
                    ok &= checks.same(file, m.key, q, a, float(line[q]), "runs.csv", 4)
                for value, where, why in OTHER_RULES.get(m.key, ()):
                    checks.same(file, m.key, "score", got["score"], value, where, 3, why, documented=True)
            if not ok:
                checks.drop(file, m.key)
                continue
            for station, c in parts.items():
                head = {"model": m.key, "station": station, "station_name": STATIONS.get(station, "both stations")}
                row = head | {"label": m.label, "runs": m.runs, "mean_over_s": m.mean_s, "entry": m.entry} | size(c)
                points.append(row | {"score": score(c)} | dict(zip(RECALLS, recalls(c), strict=True)))
                curve += [head | {"false_alarms_per_station_day": r, "recall": v}
                          for r, v in zip(CURVE_RATES, recalls(c, CURVE_RATES), strict=True)]  # fmt: skip
        write(pd.DataFrame(points).round(4), file)
        write(pd.DataFrame(curve).round(4), f"curves_{split}/curve.csv")


# ---------------------------------------------------------------------------------------------- groups of passages

# Entry 47: passages, then the score of the fixed reference, of the proposed model and of its late version
ENTRY_47 = {
    ("engine", "turboprop"): (1091, 0.934, 0.958, 0.962),
    ("engine", "piston"): (331, 0.691, 0.750, 0.765),
    ("closest distance", "3.5 to 5 km"): (455, 0.738, 0.798, 0.814),
    ("elevation at the closest point", "5 to 10 deg"): (147, 0.403, 0.483, 0.510),
    ("engine with distance and elevation", "piston at 3 km or more and under 10 deg"): (93, 0.355, 0.454, 0.486),
    ("duration", "under 30 s"): (87, 0.439, 0.508, 0.533),
    ("elevation at the closest point", "15 deg or more"): (1002, 0.939, 0.963, 0.967),
}
SEASONS = {"DJF": "winter", "MAM": "spring", "JJA": "summer", "SON": "autumn"}
FAR_LOW = "engine with distance and elevation"


def _named(masks: dict, names: list[str]) -> dict:
    return dict(zip(names, masks.values(), strict=True))


def passage_groups() -> list[tuple[str, str, object]]:
    """(kind, group, function of the passage table): the groups of compare_groups.py and of entries 18 and 47."""

    def both(f, g):
        return lambda p: f(p) & g(p)

    engine = {e: lambda p, e=e: (p["engine"] == e).to_numpy() for e in ("turboprop", "piston")}
    far = {"under 3 km": lambda p: (p["min_dist_m"] < 3000).to_numpy(),
           "3 km or more": lambda p: (p["min_dist_m"] >= 3000).to_numpy()}  # fmt: skip
    low = {"under 10 deg": lambda p: (p["elev_closest_deg"] < 10).to_numpy(),
           "10 deg or more": lambda p: (p["elev_closest_deg"] >= 10).to_numpy()}  # fmt: skip
    out = [("all", "all passages", lambda p: np.ones(len(p), bool))]
    out += [("engine", k, f) for k, f in engine.items()]
    kind = "closest distance"
    out += [(kind, k, f) for k, f in _named(bins("min_dist_m", [0, 2000, 3000, 5001], "m"),
                                            ["under 2 km", "2 to 3 km", "3 to 5 km"]).items()]  # fmt: skip
    out += [(kind, "3.5 to 5 km", lambda p: (p["min_dist_m"] >= 3500).to_numpy())]
    out += [(f"{kind} in 1 km steps", k, f) for k, f in _named(
        bins("min_dist_m", [0, 1000, 2000, 3000, 4000, 5001], "m"),
        ["under 1 km", "1 to 2 km", "2 to 3 km", "3 to 4 km", "4 to 5 km"]).items()]  # fmt: skip
    kind = "elevation at the closest point"
    names = ["5 to 10 deg", "10 to 15 deg", "15 to 30 deg", "30 deg or more"]
    out += [(kind, k, f) for k, f in _named(bins("elev_closest_deg", [0, 10, 15, 30, 91], "°"), names).items()]
    out += [(kind, "15 deg or more", lambda p: (p["elev_closest_deg"] >= 15).to_numpy())]
    out += [("duration", k, f) for k, f in _named(bins("duration_s", [0, 30, 60, 1e6], "s"),
                                                  ["under 30 s", "30 to 60 s", "60 s or more"]).items()]  # fmt: skip
    for e, f in engine.items():
        out += [(FAR_LOW, f"{e} under 3 km", both(f, far["under 3 km"]))]
        g3 = both(f, far["3 km or more"])
        out += [(FAR_LOW, f"{e} at 3 km or more and {k}", both(g3, g)) for k, g in low.items()]
    return out


def groups(checks: Checks) -> None:
    """Score of each group of passages for the fixed reference, the proposed model and its late version, and the gain
    over the reference with its interval (research.runs.compare on the passages of the group). For reading, never for
    deciding: with this many groups, some move by luck."""
    file = "groups/recall_by_group.csv"
    models = [m for m in MODELS_61 if m.key in ("fixed_reference", "proposed", "proposed_late")]
    counts = counts_of(tuple(models))
    pooled = "of the whole fold as in the score"
    parts = [(kind, name, pooled,
              {k: [replace(c, passages=c.passages[f(c.passages)].reset_index(drop=True)) for c in v]
               for k, v in counts.items()})
             for kind, name, f in passage_groups()]  # fmt: skip
    own = "chosen again on the false alarms of the station"
    parts += [("station", STATIONS[s], own, {k: of_station(v, s) for k, v in counts.items()}) for s in STATIONS]
    own = "chosen again on the days of the season"
    for code, name in SEASONS.items():
        def keep(d, code=code):
            return season(np.datetime64(d).astype(object)) == code

        parts.append(("season", name, own, {k: of_days(v, keep) for k, v in counts.items()}))
    rows = []
    for kind, name, thresholds, part in parts:
        expected = ENTRY_47.get((kind, name))
        if expected:
            got = [size(part["proposed"])["passages"], *(score(part[m.key]) for m in models)]
            ok = True
            for q, a, b in zip(["passages", *(f"score of {m.key}" for m in models)], got, expected, strict=True):
                ok &= checks.same(file, f"{kind} / {name}", q, a, b, "record entry 47", 3 if q != "passages" else 0)
            if not ok:
                checks.drop(file, f"{kind} / {name}")
                continue
        for m in models:
            c = part[m.key]
            row = {"group_kind": kind, "group": name, "thresholds": thresholds, "model": m.key} | size(c)
            row |= {"score": score(c)} | dict(zip(RECALLS, recalls(c), strict=True))
            gain = {"gain_over_reference": "", "gain_low": "", "gain_high": "", "folds_better": ""}
            if m.key != "fixed_reference":
                d = compare(c, part["fixed_reference"])
                with_passages = sum(len(x.passages) > 0 for x in c)
                gain = {"gain_over_reference": round(d.difference, 4), "gain_low": round(d.low, 4),
                        "gain_high": round(d.high, 4), "folds_better": f"{d.folds_better}/{with_passages}"}  # fmt: skip
            rows.append(row | gain)
    write(pd.DataFrame(rows).round(4), file)


# ------------------------------------------------------------------------------------------- averages and the mean

# Average of runs, entry, score as it is and after the 30 s mean as the record gives them (None: not written there)
AVERAGES = (
    ("first reference: one seed", "cnn_base", "31", 0.819, 0.838),
    ("first reference: three seeds", "cnn_61days+cnn_61days_seed1+cnn_61days_seed2", "31", 0.836, 0.852),
    ("sequence network with averaged weights: one seed", "tcn_average", "31", 0.833, 0.856),
    ("sequence network with averaged weights: three seeds", "tcn_average+tcn_average_seed1+tcn_average_seed2", "31",
     0.841, 0.860),
    ("CNN at 1 Hz: two seeds", "cnn_1hz+cnn_1hz_seed1", "31", 0.846, 0.865),
    ("sequence network at 1 Hz: two seeds", "tcn_1hz+tcn_1hz_seed1", "31", 0.845, 0.864),
    ("two CNN and two sequence networks at 1 Hz: the fixed reference", FIXED, "31", 0.862, 0.877),
    ("proposed model: two sequence networks and two window CNN", PROPOSED, "47", None, 0.910),
    ("proposed model with the direction maps in all four networks",
     "tcn_big64_maps+tcn_big64_maps_seed1+cnn_recipe64_maps+cnn_recipe64_maps_seed1", "47", None, 0.906),
    ("proposed model with sequence networks that answer 30 s later", LATE, "47", None, 0.916),
    ("proposed model with the larger window CNN", "tcn_big64+tcn_big64_seed1+cnn_big64_maps+cnn_big64_maps_seed1",
     "50", None, 0.912),
)  # fmt: skip


def averages(checks: Checks) -> None:
    """What the average of several networks and the 30 s mean bring (entries 31, 47 and 50), 61 validation days."""
    file, rows = "averages.csv", []
    counts = average_counts([a[1] for a in AVERAGES])
    for label, names, entry, raw, smooth in AVERAGES:
        a, b = counts[names]
        ok = checks.same(file, names, "score after the 30 s mean", score(b), smooth, f"record entry {entry}", 3)
        if raw is not None:
            ok &= checks.same(file, names, "score as it is", score(a), raw, f"record entry {entry}", 3)
        if not ok:
            checks.drop(file, names)
            continue
        rows.append({"average": label, "runs": names, "networks": names.count("+") + 1, "entry": entry} | size(b)
                    | {"score_as_it_is": score(a), "score_30s_mean": score(b)}
                    | {"gain_of_the_30s_mean": score(b) - score(a)}
                    | {f"{r}_30s_mean": v for r, v in zip(RECALLS, recalls(b), strict=True)}
                    | {f"score_{s}_30s_mean": score(of_station(b, s)) for s in STATIONS})  # fmt: skip
    write(pd.DataFrame(rows).round(4), file)


# ------------------------------------------------------------------------------------------------------- seeds


def seeds(checks: Checks) -> None:
    """How much the score moves between trainings that differ only by their seed: every setting of runs.csv trained with
    three seeds or more. Derived from runs.csv alone."""
    t = runs_table().reset_index()
    t["setting"] = t["name"].str.replace(r"_seed\d+$", "", regex=True)
    t["score"] = t["score"].astype(float)
    rows = []
    for (setting, split), g in t.groupby(["setting", "split"], sort=False):
        if len(g) >= 3:
            s = g["score"]
            rows.append({"setting": setting, "model": g["model"].iloc[0], "split": split, "seeds": len(g),
                         "scores": " ".join(f"{v:.4f}" for v in s), "mean": s.mean(), "lowest": s.min(),
                         "highest": s.max(), "spread": s.max() - s.min()})  # fmt: skip
    write(pd.DataFrame(rows).round(4), "seeds.csv")


# -------------------------------------------------------------------------------------------- training history


def history(checks: Checks) -> None:
    """Training loss at each pass of the 4 networks of the proposed model, per fold, from the log saved with the weights
    (artifacts/models/v2/<run>/cnn_meta_<fold>.json)."""
    rows = []
    for run in final_model.RUNS:
        for meta in sorted((final_model.BUNDLE / run).glob("cnn_meta_*.json")):
            m = json.loads(meta.read_text(encoding="utf-8"))
            for fold in m["folds"]:
                rows += [{"run": run, "network": "sequence network" if run.startswith("tcn") else "window CNN",
                          "weights": m["weights"], "fold": fold["fold"], "training_days": fold["training_days"],
                          "pass": h["epoch"] + 1, "training_seconds": h["seconds"], "loss": round(h["loss"], 5),
                          "minutes": h["minutes"]} for h in fold["history"]]  # fmt: skip
    write(pd.DataFrame(rows), "training_history.csv")


# ------------------------------------------------------------------------------------- the two approaches on common days

FIRST_FILES = {  # written by the scripts named in the docstring, copied as they are
    "compare_approaches": ("our_rules", "first_rules", "groups", "versus", "smoothed", "gate", "hit_rules", "common_rule"),
    "alarm_rule": ("rules_runs", "smoothing_delay"),
}
# file, the columns that name a line, the column read, the value in the record, its decimals, entry
FIRST_CHECKS = (
    ("our_rules", {"rule": "merged 5 s", "model": "first_cnn"}, "score", 0.509, 3, "15"),
    ("our_rules", {"rule": "merged 5 s", "model": "cnn"}, "score", 0.779, 3, "15"),
    ("versus", {"rule": "merged 5 s", "model": "cnn", "against": "first_cnn"}, "difference", 0.270, 3, "15"),
    ("first_rules", {"false alarms counted per": "rows", "model": "cnn"}, "at_5", 0.88, 2, "15"),
    ("gate", {"days": "gate passed", "model": "cnn"}, "vs_first_cnn", 0.226, 3, "15"),
    ("smoothed", {"rule": "merged 5 s", "model": "cnn", "smoothing_s": "30", "against": "first_cnn 30 s"}, "difference",
     0.277, 3, "15"),
    ("groups", {"rule": "merged 5 s", "group": "turboprop", "model": "cnn"}, "score", 0.871, 3, "15"),
    ("hit_rules", {"fa_per_day": "5", "model": "cnn", "rule": "passage"}, "recall", 0.78, 2, "16"),
    ("common_rule", {"rule": "proposed", "model": "first_cnn"}, "score", 0.533, 3, "16"),
    ("common_rule", {"rule": "proposed", "model": "cnn"}, "score", 0.798, 3, "16"),
    ("common_rule", {"rule": "proposed", "model": "cnn"}, "lead", 0.265, 3, "16"),
    ("rules_runs", {"rule": "merged 5 s", "run": "cnn"}, "score", 0.787, 3, "14"),
    ("smoothing_delay", {"rule": "merged 5 s", "model": "1 seed", "smoothing_s": "30"}, "score", 0.822, 3, "14"),
)  # fmt: skip
# Entry 26: score on the 26 common days, then the two differences with their intervals
ENTRY_26 = {"First approach as delivered": 0.533, "first_net": 0.709, "first_net_seed1": 0.734, "cnn_base": 0.789,
            "cnn_base_seed1": 0.792}  # fmt: skip
ENTRY_26_GAINS = {"First network: new data and training against the first ones": (0.188, 0.142, 0.231),
                  "New data and training: new network against the first one": (0.069, 0.045, 0.097)}  # fmt: skip


def two_approaches(checks: Checks) -> None:
    """The tables behind entries 14, 15 and 16, copied, and the crossed test of entry 26, scored again by the code of
    crossed_test.py. Common days: 26 validation days that are more than one day away from every day the first approach used."""
    for folder, names in FIRST_FILES.items():
        tables = {n: pd.read_csv(DERIVED / "compare_approaches" / f"{n}.csv", dtype=str) for n in names}
        bad = set()
        for name, where, column, value, decimals, entry in (c for c in FIRST_CHECKS if c[0] in names):
            line = tables[name]
            for k, v in where.items():
                line = line[line[k] == v]
            item = " / ".join(where.values())
            if not checks.same(f"{folder}/{name}.csv", item, column, float(line[column].iloc[0]), value,
                               f"record entry {entry}", decimals):  # fmt: skip
                bad.add(name)
                checks.drop(f"{folder}/{name}.csv", item)
        for n in names:
            if n in bad:
                continue
            if FORBIDDEN & {c.lower() for c in tables[n].columns}:
                raise ValueError(f"{n}.csv is not an aggregate table")
            (TABLES_DIR / folder).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(DERIVED / "compare_approaches" / f"{n}.csv", TABLES_DIR / folder / f"{n}.csv")
            print(f"copied {folder}/{n}.csv ({len(tables[n])} lines)")
    crossed(checks)


def crossed(checks: Checks) -> None:
    from compare_approaches import load_detections
    from crossed_test import KEYS, RUNS

    from acras_v2.evaluation import day_counts, load_labels

    delivered = "First approach as delivered"
    dets, days = load_detections()
    out: dict[str, Counts] = {n: [] for n in (delivered, *RUNS)}
    for k, fold_days in enumerate(days):
        tables = {delivered: dets["first_cnn"][k][[*KEYS, "probability"]]}
        tables |= {n: pd.read_parquet(RUNS_DATA / n / f"fold{k}.parquet") for n in RUNS}
        common = tables[delivered][KEYS]
        for n in RUNS:
            common = common.merge(tables[n][KEYS], on=KEYS)
        labels = load_labels(fold_days)
        for n, d in tables.items():
            out[n].append(day_counts(d.merge(common, on=KEYS), *labels))
    labels_of = {delivered: "First approach as delivered (trained on 29 study weeks)",
                 "first_net": "First network trained on the new data (seed 0)",
                 "first_net_seed1": "First network trained on the new data (seed 1)",
                 "cnn_base": "New CNN (seed 0)", "cnn_base_seed1": "New CNN (seed 1)"}  # fmt: skip
    file, ok = "compare_approaches/crossed_test.csv", True
    for n, c in out.items():
        ok &= checks.same(file, n, "score", score(c), ENTRY_26[n], "record entry 26", 3)
    two, net, ours = [out[delivered]] * 2, [out[n] for n in RUNS[:2]], [out[n] for n in RUNS[2:]]
    gains = []
    first, second = ENTRY_26_GAINS
    for title, a, b in ((first, net, two), (second, ours, net),
                        ("New CNN against the first approach as delivered", ours, two)):  # fmt: skip
        c = compare_seeds(a, b)
        for q, x, y in zip(("difference", "low", "high"), (c.difference, c.low, c.high),
                           ENTRY_26_GAINS.get(title, ()), strict=False):  # fmt: skip
            ok &= checks.same("compare_approaches/crossed_test_gains.csv", title, q, x, y, "record entry 26", 3)
        gains.append({"comparison": title, "seeds": 2, "difference": c.difference, "low": c.low, "high": c.high,
                      "folds_better": f"{c.folds_better}/{c.n_folds}"})  # fmt: skip
    if not ok:
        checks.drop(file, "the whole crossed test")
        return
    rows = [{"model": labels_of[n], "run": "" if n == delivered else n} | size(c) | {"score": score(c)}
            | dict(zip(RECALLS, recalls(c), strict=True)) for n, c in out.items()]  # fmt: skip
    write(pd.DataFrame(rows).round(4), file)
    write(pd.DataFrame(gains).round(4), "compare_approaches/crossed_test_gains.csv")


# ---------------------------------------------------------------------------------------------- false alarms

# Entry 43, "again with the model of experiment 47": estimated share of aircraft among the false alarms, and interval
ENTRY_43 = {1.0: (0.19, 0.02, 0.38), 2.0: (0.32, 0.17, 0.47), 5.0: (0.29, 0.19, 0.38)}
ENTRY_43_JETS = {
    "false alarms that still ring at 1 per station-day": (99, 0.23),
    "the other false alarms at 5 per station-day": (422, 0.32),
    "random negative moments": (None, 0.37),
}


def false_alarms(checks: Checks) -> None:
    """What the false alarms of the proposed model are (entry 43), 61 validation days: how often the other station
    rings too (untracked_aircraft.py, scored again), and the closest known aircraft (false_alarm_aircraft.py)."""
    import untracked_aircraft as ua

    with ProcessPoolExecutor(WORKERS) as pool:
        t = pd.concat(list(pool.map(ua.one, [(PROPOSED, k) for k in range(5)])), ignore_index=True)
    names = {
        "false": "false alarm (the other station has a false alarm too)",
        "chance": "false alarm moved by 20 to 60 min (chance)",
        "piston": "detected passage of a piston aircraft",
        "turboprop": "detected passage of a turboprop",
    }
    rng, rings, shares, ok = np.random.default_rng(0), [], [], True  # the draws of untracked_aircraft.main, same order
    for rate, r in t.groupby("rate"):
        for what in names:
            v = r[r["what"] == what]
            if len(v):
                n = len(v) // 10 if what == "chance" else len(v)  # each false alarm is moved 10 times
                rings.append({"false_alarms_per_station_day": rate, "event": names[what], "events": n,
                              "share_other_station_rings_within_3_min": v["both"].mean()})  # fmt: skip
        days, by_day = r["day"].unique(), dict(list(r.groupby("day")))
        for name, like in (("as all detected passages", ["piston", "turboprop"]), ("as detected pistons", ["piston"])):
            draws = [ua.share(pd.concat([by_day[d] for d in rng.choice(days, len(days))]), like) for _ in range(300)]
            low, high = np.nanpercentile(draws, [2.5, 97.5])
            got = (ua.share(r, like), low, high)
            shares.append({"false_alarms_per_station_day": rate, "unknown_aircraft_ring_at_the_other_station": name,
                           "share_of_false_alarms_that_are_aircraft": got[0], "low": low, "high": high})  # fmt: skip
            if like != ["piston"]:
                for q, a, b in zip(("share", "low", "high"), got, ENTRY_43[rate], strict=True):
                    ok &= checks.same("false_alarms/unknown_aircraft_share.csv", f"{rate:g} per station-day", q, a, b,
                                      "record entry 43", 2)  # fmt: skip
    if ok:
        write(pd.DataFrame(rings).round(4), "false_alarms/other_station_rings.csv")
        write(pd.DataFrame(shares).round(4), "false_alarms/unknown_aircraft_share.csv")
    else:
        checks.drop("false_alarms/unknown_aircraft_share.csv", "the two tables of the other station")

    file = "false_alarms/closest_aircraft.csv"
    r = pd.read_parquet(DATA / "false_alarm_audio" / "aircraft.parquet", columns=["rate", "cls", "km"])
    r["moments"] = np.where(r["rate"].isna(), "random negative moments",
                            np.where(r["rate"] <= 1, "false alarms that still ring at 1 per station-day",
                                     "the other false alarms at 5 per station-day"))  # fmt: skip
    r["distance"] = pd.cut(r["km"], [0, 5, 8, 12], labels=["under 5 km", "5 to 8 km", "8 to 12 km"]).astype(str)
    r.loc[r["km"].isna(), "distance"] = "no aircraft within 12 km"
    order = ["false alarms that still ring at 1 per station-day", "the other false alarms at 5 per station-day",
             "random negative moments"]  # fmt: skip
    rings = ["under 5 km", "5 to 8 km", "8 to 12 km", "no aircraft within 12 km"]
    r["moments"] = pd.Categorical(r["moments"], order, ordered=True)
    r["distance"] = pd.Categorical(r["distance"], rings, ordered=True)
    g = r.groupby(["moments", "cls", "distance"], observed=True).size().rename("number").reset_index()
    g[["moments", "distance"]] = g[["moments", "distance"]].astype(str)
    g["of"] = g.groupby("moments")["number"].transform("sum")
    g["share"] = g["number"] / g["of"]
    ok = True
    for moments, (n, share) in ENTRY_43_JETS.items():
        line = g[(g["moments"] == moments) & (g["cls"] == "jet") & (g["distance"] == "under 5 km")].iloc[0]
        ok &= checks.same(file, moments, "share with a jet within 5 km", line["share"], share, "record entry 43", 2)
        if n:
            ok &= checks.same(file, moments, "number", line["of"], n, "record entry 43", 0)
    if ok:
        write(g.rename(columns={"cls": "closest_known_aircraft", "of": "moments_in_all"}).round(4), file)
    else:
        checks.drop(file, "the whole table")


# ------------------------------------------------------------------------------------------------- audibility


def audible(checks: Checks) -> None:
    """How far above the background the lines of a propeller rise, by distance (research/audibility.py, its tables).
    Days of the folds only: the analysis was made to choose the label radius, before any model."""
    df = pd.read_parquet(DERIVED / "audibility.parquet")
    test = set(json.loads((CONFIGS / "test_days.json").read_text(encoding="utf-8"))["test"])
    if set(df["day"]) & test:
        raise ValueError("audibility.parquet holds test days")
    reference, curve = audibility.summary_tables(df)
    pas = df[(df["kind"] == "passage") & df["engine"].isin(["turboprop", "piston"])]
    km = pd.cut(pas["dist_m"] / 1000, audibility.DIST_BINS_KM, right=False)
    p25 = pas.groupby([pas["station"], pas["engine"], km], observed=True)["score"].quantile(0.25).rename("p25")
    p25 = p25.reset_index().rename(columns={"dist_m": "km"})
    p25["km"] = [f"{iv.left:.0f}-{iv.right:.0f}" for iv in p25["km"]]
    curve = curve.merge(p25, on=["station", "engine", "km"], validate="one_to_one")
    days = df.drop_duplicates(["station", "day"]).groupby("station").size()
    for t in (reference, curve):
        t.insert(1, "station_name", t["station"].map(STATIONS))
    reference.insert(2, "station_days", reference["station"].map(days))
    curve = curve.rename(columns={"n": "seconds", "median": "median_db", "p25": "p25_db", "p75": "p75_db",
                                  "above_bg_p95": "pct_above_background_p95"})  # fmt: skip
    reference = reference.rename(columns={"seconds": "kind_of_seconds", "n": "seconds", "p50": "p50_db",
                                          "p90": "p90_db", "p95": "p95_db", "p99": "p99_db"})  # fmt: skip
    cols = ["station", "station_name", "engine", "km", "seconds", "p25_db", "median_db", "p75_db",
            "pct_above_background_p95"]  # fmt: skip
    write(reference.round(2), "audibility/reference.csv")
    write(curve[cols].round(2), "audibility/by_distance.csv")


# ---------------------------------------------------------------------------------------------- experiments.csv


def experiments(checks: Checks) -> None:
    """experiments.csv is written by hand from the record. Here: every entry of the record has its line, and every
    number of a line is written in its entry."""
    table = pd.read_csv(TABLES_DIR / "experiments.csv", dtype=str, keep_default_na=False)
    text = RECORD.read_text(encoding="utf-8")
    heads = list(re.finditer(r"^## Entry (\d+[a-f]?)\. ", text, flags=re.M))
    ends = [m.start() for m in re.finditer(r"^#{1,2} ", text, flags=re.M)] + [len(text)]
    section = {m[1]: text[m.start() : min(e for e in ends if e > m.start())] for m in heads}
    missing, extra = sorted(set(section) - set(table["entry"])), sorted(set(table["entry"]) - set(section))
    wrong = []
    for row in table.itertuples():
        for column in ("score", "gain", "gain_low", "gain_high", "folds_better"):
            value = getattr(row, column)
            if value == "" or row.entry not in section:
                continue
            number = value.lstrip("+-")
            pattern = (r"-" if value.startswith("-") else r"(?<![-\d.])\+?") + re.escape(number) + r"(?!\d)"
            if not re.search(pattern, section[row.entry]):
                wrong.append(f"entry {row.entry}, {column} {value}")
    print(f"experiments.csv: {len(table)} lines for {len(section)} entries of the record; missing {missing or 'none'};",
          f"not in the record {extra or 'none'}; numbers not found {wrong or 'none'}")
    if missing or extra or wrong:
        checks.drop("experiments.csv", "see the message above")


# ------------------------------------------------------------------------------------------------------ figures

# Colours: reference palette of the dataviz skill, light surface, slots 1 to 4 in their fixed order
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
CURVE_FIGURE = (
    ("proposed", "proposed model: 4 networks, 30 s mean", BLUE, "o"),
    ("fixed_reference", "fixed reference: 4 networks at 1 Hz, 30 s mean", ORANGE, "s"),
    ("cnn_61days", "first CNN", AQUA, "^"),
    ("lightgbm_61days", "LightGBM, 37 features", YELLOW, "D"),
)
GROUP_FIGURE = (("all", ("all passages",)), ("engine", ("turboprop", "piston")), ("station", ("Sauverny", "Tannay")),
                ("closest distance", ("under 2 km", "2 to 3 km", "3 to 5 km")),
                ("elevation at the closest point", ("5 to 10 deg", "10 to 15 deg", "15 to 30 deg", "30 deg or more")),
                ("duration", ("under 30 s", "30 to 60 s", "60 s or more")),
                ("season", ("winter", "spring", "summer", "autumn")))  # fmt: skip


def _style(ax, grid: str = "both") -> None:
    ax.grid(axis=grid, which="major", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, labelsize=9, length=3, color=AXIS)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def _titles(fig, title: str, caption: str, left: float = 0.01) -> None:
    fig.text(left, 0.985, title, color=INK, fontsize=11, fontweight="bold", va="top", ha="left")
    fig.text(left, 0.93, caption, color=INK_2, fontsize=8.5, va="top", ha="left", linespacing=1.35)


def figure_curve(plt) -> None:
    points = pd.read_csv(TABLES_DIR / "curves_61days" / "points.csv")
    curve = pd.read_csv(TABLES_DIR / "curves_61days" / "curve.csv")
    both = points[points["station"] == "all"].set_index("model")
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    fig.subplots_adjust(left=0.105, right=0.975, top=0.80, bottom=0.115)
    for key, label, color, marker in CURVE_FIGURE:
        c = curve[(curve["model"] == key) & (curve["station"] == "all")]
        c = c[c["false_alarms_per_station_day"].between(1, 20)]
        ax.plot(c["false_alarms_per_station_day"], 100 * c["recall"], color=color, lw=2, solid_capstyle="round",
                solid_joinstyle="round", zorder=3)  # fmt: skip
        y = [100 * both.loc[key, r] for r in RECALLS]
        ax.plot(OPERATING_POINTS, y, ls="none", marker=marker, ms=7.5, color=color, mec="white", mew=1.5, zorder=4)
        ax.plot([], [], color=color, lw=2, marker=marker, ms=7.5, mec="white", mew=1.5,
                label=f"{label}  ({both.loc[key, 'score']:.3f})")  # fmt: skip
        ax.annotate(f"{y[0]:.1f}%", (1, y[0]), xytext=(-8, 0), textcoords="offset points", ha="right", va="center",
                    color=INK, fontsize=8.5)  # fmt: skip
        up = {"proposed": 4, "fixed_reference": -4}.get(key, 0)  # these two end 1.5 points apart
        ax.annotate(f"{y[-1]:.1f}%", (20, y[-1]), xytext=(8, up), textcoords="offset points", ha="left", va="center",
                    color=INK, fontsize=8.5)  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlim(0.72, 27)
    ax.set_ylim(40, 100)
    ax.set_xticks(OPERATING_POINTS, [f"{r:g}" for r in OPERATING_POINTS])
    ax.minorticks_off()
    ax.set_xlabel("False alarms per station-day", color=INK_2, fontsize=9.5)
    ax.set_ylabel("Detection rate (% of passages found)", color=INK_2, fontsize=9.5)
    _style(ax)
    legend = ax.legend(loc="lower right", fontsize=8.5, frameon=True, framealpha=1, edgecolor=GRID, labelcolor=INK,
                       title="Model  (mean of the five marked points)", title_fontsize=8.5)  # fmt: skip
    legend.get_title().set_color(INK_2)
    legend._legend_box.align = "left"
    n = both.loc["proposed"]
    _titles(fig, "Propeller passages found against false alarms, validation days",
            f"{n['days']:.0f} validation days, {n['passages']:,.0f} passages, both stations "
            f"({n['station_days_heard']:.0f} station-days heard). Five folds of whole days;\neach fold chooses its "
            "thresholds on its own validation days. The 12 test days are not used.")  # fmt: skip
    fig.savefig(FIGURES / "detection_curve_v2.png", dpi=150)
    plt.close(fig)


def figure_groups(plt) -> None:
    t = pd.read_csv(TABLES_DIR / "groups" / "recall_by_group.csv").set_index(["group_kind", "group", "model"])
    series = (("fixed_reference", "fixed reference", ORANGE), ("proposed", "proposed model", BLUE))
    columns = (GROUP_FIGURE[:4], GROUP_FIGURE[4:])  # all, engine, station, distance | elevation, duration, season
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 5.0), sharex=True, gridspec_kw={"wspace": 0.78})
    fig.subplots_adjust(left=0.215, right=0.965, top=0.765, bottom=0.095)
    short = {"elevation at the closest point": "elevation", "closest distance": "distance"}
    thick = 0.36
    for ax, kinds in zip(axes, columns, strict=True):
        y, ticks, labels = 0.0, [], []
        for kind, names in kinds:
            if kind != "all":  # the first line needs no heading
                ax.text(-0.03, y - 0.05, short.get(kind, kind), color=INK, fontsize=8, fontweight="bold", ha="right",
                        va="center", transform=ax.get_yaxis_transform())  # fmt: skip
                y += 1
            for name in names:
                values = [100 * t.loc[(kind, name, key), "score"] for key, _, _ in series]
                for j, (v, (_, label, color)) in enumerate(zip(values, series, strict=True)):
                    ax.barh(y + (j - 0.5) * (thick + 0.04), v, thick, color=color, zorder=3, label=label)
                ax.text(max(values) + 1.5, y + 0.5 * (thick + 0.04), f"+{values[1] - values[0]:.1f}", ha="left",
                        va="center", color=INK, fontsize=7.5)  # fmt: skip
                ticks.append(y)
                passages = int(t.loc[(kind, name, "proposed"), "passages"])
                labels.append(f"{name.replace(' deg', '°')}  ({passages:,})")
                y += 1
            y += 0.45
        ax.set_yticks(ticks, labels, fontsize=8)
        ax.set_ylim(y - 0.6, -0.75)
        ax.set_xlim(0, 109)
        ax.set_xticks(range(0, 101, 20))
        ax.set_xlabel("Passages found (%)", color=INK_2, fontsize=9)
        _style(ax, "x")
        ax.tick_params(axis="y", length=0, colors=INK)
        ax.spines["left"].set_color(AXIS)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles[:2], names[:2], loc="upper left", bbox_to_anchor=(0.0, 0.845), fontsize=8.5, frameon=False,
               labelcolor=INK, ncols=2, handlelength=1.1, columnspacing=1.8)  # fmt: skip
    n = t.loc[("all", "all passages", "proposed")]
    _titles(fig, "Passages found in each group of passages, validation days",
            f"{n['days']:.0f} validation days, {n['passages']:,.0f} passages; in brackets, the passages of each group. "
            "Bars: share of the passages of a group\nthat are found, mean over 1, 2, 5, 10 and 20 false alarms per "
            "station-day. Right of each pair: gain in points.\nStations and seasons: thresholds chosen again on "
            "their own days. Distance and elevation: at the closest point.",
            left=0.012)  # fmt: skip
    fig.savefig(FIGURES / "recall_by_group_v2.png", dpi=150)
    plt.close(fig)


def figure_audibility(plt) -> None:
    curve = pd.read_csv(TABLES_DIR / "audibility" / "by_distance.csv")
    reference = pd.read_csv(TABLES_DIR / "audibility" / "reference.csv")
    reference = reference[reference["kind_of_seconds"] == "background"].set_index("station")
    curve["x"] = curve["km"].str.split("-").str[0].astype(float) + 0.5
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.6), sharey=True, gridspec_kw={"wspace": 0.06})
    fig.subplots_adjust(left=0.075, right=0.865, top=0.735, bottom=0.115)
    for ax, (station, name) in zip(axes, STATIONS.items(), strict=True):
        for q, label in (("p50_db", "background:\nmedian"), ("p95_db", "background:\n95% is below")):
            v = reference.loc[station, q]
            ax.axhline(v, color=INK_2, lw=1, ls=(0, (4, 3)), zorder=2)
            if ax is axes[1]:
                ax.text(12.25, v, label, color=INK_2, fontsize=8, va="center", ha="left", linespacing=1.2)
        for engine, color, marker in (("piston", ORANGE, "s"), ("turboprop", BLUE, "o")):
            g = curve[(curve["station"] == station) & (curve["engine"] == engine) & (curve["seconds"] >= 30)]
            ax.fill_between(g["x"], g["p25_db"], g["p75_db"], color=color, alpha=0.14, lw=0, zorder=1)
            ax.plot(g["x"], g["median_db"], color=color, lw=2, marker=marker, ms=6.5, mec="white", mew=1.2, zorder=3,
                    label=engine)  # fmt: skip
        for x, label in ((5, "detection\nradius"), (10, "far\nradius")):
            ax.axvline(x, color=AXIS, lw=1, zorder=0)
            ax.text(x + 0.12, 33.6, label, color=INK_2, fontsize=7.5, va="top", ha="left", linespacing=1.15)
        days = reference.loc[station, "station_days"]
        ax.set_title(f"{name} ({station}), {days} station-days", color=INK, fontsize=9.5, loc="left", pad=6)
        ax.set_xlabel("Distance of the aircraft when the sound left it (km)", color=INK_2, fontsize=9.5)
        ax.set_xlim(0, 12)
        ax.set_ylim(8, 34)
        ax.set_xticks(range(0, 13))
        _style(ax, "y")
    axes[0].set_ylabel("Strongest narrow line above the background (dB)", color=INK_2, fontsize=9.5)
    axes[0].legend(loc="upper right", bbox_to_anchor=(0.985, 0.86), fontsize=9, frameon=False, labelcolor=INK)
    seconds = int(curve["seconds"].sum())
    _titles(fig, "How far a propeller aircraft is heard: narrow lines above the background by distance",
            f"Days of the folds only (training and validation), no test day: {seconds:,} seconds within 5 min of a "
            "propeller passage,\nno other aircraft within 3 km. Line: median of the seconds of each km; band: the "
            "middle half of them.\nStrongest line of 40 to 500 Hz in a 5 s mean, above the background of the 10 min "
            "around.",
            left=0.008)  # fmt: skip
    fig.savefig(FIGURES / "audibility_vs_distance_v2.png", dpi=150)
    plt.close(fig)


def figures(checks: Checks) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    for draw in (figure_curve, figure_groups, figure_audibility):
        draw(plt)
        print(f"drew {draw.__name__}")


PARTS = {
    "curves": curves, "groups": groups, "averages": averages, "seeds": seeds, "history": history, "two_approaches": two_approaches,
    "false_alarms": false_alarms, "audibility": audible, "experiments": experiments, "figures": figures,
}  # fmt: skip


def main() -> None:
    wanted = sys.argv[1:] or list(PARTS)
    unknown = [p for p in wanted if p not in PARTS]
    if unknown:
        raise SystemExit(f"unknown part {unknown}; parts: {', '.join(PARTS)}")
    checks = Checks()
    for part in wanted:
        print(f"\n== {part}", flush=True)
        PARTS[part](checks)
    if checks.rows:
        new = checks.table()
        path = TABLES_DIR / "checks.csv"
        if path.exists():  # the lines of the parts that did not run this time are kept
            old = pd.read_csv(path, dtype=str, keep_default_na=False)
            new = pd.concat([old[~old["table"].isin(set(new["table"]))], new.astype(str)], ignore_index=True)
        write(new, "checks.csv")
    differing = [r for r in checks.rows if r["same"] == "no"]
    print(f"\n{len(checks.rows)} numbers checked, {len(differing)} differ from their reference")
    for r in differing:
        print(f"  {r['table']}, {r['item']}, {r['quantity']}: {r['computed']} against {r['reference']} "
              f"({r['reference_from']}) {r['note']}")  # fmt: skip
    print("left out:", "; ".join(checks.left_out) or "nothing")


if __name__ == "__main__":
    main()
