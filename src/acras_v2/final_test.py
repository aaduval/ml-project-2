"""The final scoring: the frozen model on the 12 test days, once (report/2_what_worked_what_failed.md, step 5).

    acras-v2 final inputs      # inputs of the test days, from the compact files (laptop)
    acras-v2 final freeze      # thresholds and calibration, from the validation days only -> final_model.json
    acras-v2 final check       # the detection code gives again the saved detections of a validation fold
    acras-v2 final detect      # detections of the test days (GPU); their labels are not used
    acras-v2 final score       # final_test.json; refused when it exists. Both in artifacts/tables/v2/test_days

Order: `final_model.json` is committed before the test days are scored, so nothing can be chosen on them. Each of the
five fold models scores all the test days with its own thresholds. The inputs of the test days live apart, in
data/v2/test_days, so that no training can read them. The scoring stops before any label is read when a station-day or a
second is missing in the detections of one network.

Two readings of the test days:
- at the fixed thresholds: what a user gets. The thresholds aim at 1, 2, 5, 10 and 20 false alarms per station-day on
  the validation days; on new days the rate differs, and it is measured next to the passages found.
- the detection curve: the same score as on the validation days (thresholds read on the scored days themselves), to be
  compared with the validation score. It sets no threshold.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v2.config import CONFIGS, DATA, LABELS
from acras_v2.dataset import STATION_NAMES
from acras_v2.evaluation import COMMON, OPERATING_POINTS, TOLERANCE_S, DayCounts, day_counts, load_labels
from acras_v2.final_model import averaged, smoothed
from acras_v2.labels import LABELS_VERSION
from acras_v2.models.calibration import Platt, calibration_scores, seconds_of
from acras_v2.models.training import fold_days, load_split
from acras_v2.research.runs import RUNS_DATA, TABLES_DIR, Counts, _recalls, load_config, recalls, score, station_scores

log = logging.getLogger(__name__)

TCN = ["tcn_big64", "tcn_big64_seed1"]
WINDOW_CNN = ["cnn_recipe64_maps", "cnn_recipe64_maps_seed1"]
MODELS = {"final": TCN + WINDOW_CNN, "tcn": TCN, "window_cnn": WINDOW_CNN}  # the final model, then its two families
SPAN_S = 30  # mean of the last seconds
N_FOLDS = 5
TEST_DATA = DATA / "test_days"
FROZEN = TABLES_DIR / "test_days" / "final_model.json"
RESULT = TABLES_DIR / "test_days" / "final_test.json"
HUM = {("ACRAS2-8", "2026-04-25"), ("ACRAS2-8", "2026-04-28")}  # 50 Hz hum at Tannay: a second reading without them


SCORED = "SCORED"  # marker next to the detections: one scoring, whatever the code folder it is run from


def average_of(names: list[str], fold: int, span: int, folder: Path = RUNS_DATA) -> pd.DataFrame:
    """Detections of an average of runs, for one fold: mean of the log-odds, then their mean over the last seconds."""
    return smoothed(averaged([pd.read_parquet(folder / n / f"fold{fold}.parquet") for n in names]), span)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def build_inputs(days: list[str], data: Path = TEST_DATA, workers: int = 2) -> None:
    """Packs and wide blocks of the days, made by the functions that made those of the training days."""
    from acras_v2.packs import build_packs
    from acras_v2.wide import build_tonal, build_wide

    both = [(st, d) for st in STATION_NAMES for d in days]
    build_packs(both, data / "packs", workers)
    for block in ("lf1", "dir"):
        build_wide(block, both, data / "wide", workers)
    build_tonal(["log"], data / "packs", data / "wide")


# ------------------------------------------------------------------------------------------------------- freeze


def fixed_thresholds(counts: Counts, rates=OPERATING_POINTS) -> list[list[float]]:
    """Per fold, the threshold of each rate on its validation days (errors.fold_thresholds)."""
    from acras_v2.research.errors import fold_thresholds

    return np.array([fold_thresholds(counts, r) for r in rates]).T.tolist()


def freeze_model(names: list[str], folder: Path = RUNS_DATA) -> dict:
    """Everything the test days need from the validation days: thresholds per fold and the calibration."""
    split, counts, seconds = load_split(), [], []
    for k in range(N_FOLDS):
        d, labels = average_of(names, k, SPAN_S, folder), load_labels(fold_days(split, k)[1])
        counts.append(day_counts(d, *labels))
        seconds.append(seconds_of(d, labels[0]))
    brier, platt = calibration_scores(seconds)
    found = recalls(counts)
    log.info("%s: validation score %.4f", "+".join(names), score(counts))
    return {
        "members": names,
        "weights": {n: [_sha(folder / n / f"fold{k}.pt") for k in range(N_FOLDS)] for n in names},
        "thresholds": fixed_thresholds(counts),
        "platt": {"shift": platt.shift, "slope": platt.slope},
        "validation": {"score": score(counts), "recalls": found.tolist(), **station_scores(counts), **brier},
    }


def freeze(path: Path = FROZEN) -> dict:
    if path.exists():
        raise FileExistsError(f"{path.name} exists: the model is already frozen")
    out = {
        "test_days": load_split()["test"],
        "rates": list(OPERATING_POINTS),
        "span_s": SPAN_S,
        "alarm_rule": vars(COMMON) | {"tolerance_s": TOLERANCE_S},
        "labels_version": LABELS_VERSION,
        "models": {m: freeze_model(names) for m, names in MODELS.items()},
    }
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# ------------------------------------------------------------------------------------------------------- detect


def _networks(name: str, device: str, folder: Path):
    """(family module, settings, the five trained networks) of a run."""
    import torch

    from acras_v2.models import cnn, tcn

    cfg = load_config(CONFIGS / "runs" / f"{name}.toml")
    family = {"cnn": cnn, "tcn": tcn}[cfg["model"]]
    s = family.DEFAULTS | cfg["settings"]
    models = []
    for k in range(N_FOLDS):
        m = family.model_of(s).to(device)
        m.load_state_dict(torch.load(folder / name / f"fold{k}.pt", map_location=device, weights_only=True))
        models.append(m)
    return family, s, models


def _store(days: list[str], s: dict, device: str, data: Path):
    from acras_v2.models.cnn import Store

    both = [(st, d) for st in STATION_NAMES for d in days]
    store = Store(both, device, data / "packs", tuple(s["inputs"]), data / "wide")
    store.set_window(s["window"])
    return store


def check_detections(name: str, fold: int, device: str, folder: Path = RUNS_DATA) -> float:
    """Largest difference between the saved detections of a validation fold and the ones made again here."""
    split = load_split()
    days = fold_days(split, fold)[1]
    family, s, models = _networks(name, device, folder)
    near = {str(np.datetime64(d) + k) for d in days for k in (-1, 0, 1)}  # the context of the first minutes
    again = family.detections(models[fold], _store(sorted(near), s, device, DATA), days, device, s)
    saved = pd.read_parquet(folder / name / f"fold{fold}.parquet")
    both = saved.merge(again, on=["station", "t"], suffixes=("", "_again"))
    if not len(saved) == len(again) == len(both):
        raise ValueError(f"{name} fold {fold}: {len(saved)} seconds saved, {len(again)} made again")
    return float((both["probability"] - both["probability_again"]).abs().max())


def detect(name: str, frozen: dict, device: str, folder: Path = RUNS_DATA, data: Path = TEST_DATA) -> None:
    """Detections of the five networks of a run on the test days, in data/v2/test_days/detections."""
    for m in frozen["models"].values():
        for k, sha in enumerate(m["weights"].get(name, [])):
            if _sha(folder / name / f"fold{k}.pt") != sha:
                raise ValueError(f"{name} fold {k}: these are not the frozen weights")
    family, s, models = _networks(name, device, folder)
    store, out = _store(frozen["test_days"], s, device, data), data / "detections" / name
    out.mkdir(parents=True, exist_ok=True)
    for k, m in enumerate(models):
        d = family.detections(m, store, frozen["test_days"], device, s)
        d.to_parquet(out / f"fold{k}.parquet", index=False)
        log.info("%s fold %d: %d seconds", name, k, len(d))


# -------------------------------------------------------------------------------------------------------- score


def _interval(values: np.ndarray) -> list[float]:
    return [float(v) for v in np.nanpercentile(values, [2.5, 97.5])]


def _draws(n_days: int, draws: int, seed: int = 0) -> np.ndarray:
    """First row: every day once. Then random draws of the days; a day brings both stations."""
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n_days, np.full(n_days, 1 / n_days), size=draws)
    return np.concatenate([np.ones((1, n_days)), w]).astype(float)


def at_fixed_thresholds(counts: Counts, rates: list[float], draws: int = 2000) -> list[dict]:
    """counts: one per fold model, on the same days, each with its fixed thresholds (increasing, so the highest rate
    comes first). For each rate aimed at: the share of passages found and the false alarms per station-day, mean and
    spread over the fold models, 95% interval over the days."""
    w = _draws(len(counts[0].days), draws)
    found, alarms = [], []
    for c in counts:
        n, det = c.detected()
        found.append((w @ det) / (w @ n)[:, None])
        alarms.append((w @ c.false_alarms.sum(axis=0)) / (w @ c.station_days.sum(axis=0))[:, None])
    found, alarms = np.array(found)[:, :, ::-1], np.array(alarms)[:, :, ::-1]  # models, draws, rates
    out = []
    for j, rate in enumerate(rates):
        row: dict = {"aimed_at": rate}
        for key, x in (("found", found[:, :, j]), ("false_alarms", alarms[:, :, j])):
            row[key] = float(x[:, 0].mean())
            row[f"{key}_models"] = [float(v) for v in x[:, 0]]
            row[f"{key}_interval"] = _interval(x[:, 1:].mean(axis=0))
        out.append(row)
    return out


def found_by_group(counts: Counts, rates: list[float], column: str) -> dict[str, dict]:
    """Share of the passages found at the fixed thresholds, mean over the fold models, per value of a column."""
    out = {}
    for v in sorted(counts[0].passages[column].unique()):
        per_model = []
        for c in counts:
            n, det = c.detected((c.passages[column] == v).to_numpy())
            per_model.append(det.sum(axis=0)[::-1] / n.sum())
        out[str(v)] = {"passages": int(n.sum()), "found": np.mean(per_model, axis=0).tolist()}
    return out


def curve_score(counts: Counts, draws: int = 2000) -> dict:
    """The score of the validation days, on the test days: thresholds read on the scored days, mean over the models."""
    w, rates = _draws(len(counts[0].days), draws), np.asarray(OPERATING_POINTS)
    r = _recalls(counts, rates, [w] * len(counts))
    return {
        "score": float(r[0].mean()),
        "score_interval": _interval(r[1:].mean(axis=1)),
        "score_models": [score([c]) for c in counts],
        "recalls": r[0].tolist(),
        **station_scores(counts),
    }


def _without(table: pd.DataFrame, station_days: set[tuple[str, str]], column: str) -> pd.DataFrame:
    out = np.zeros(len(table), bool)
    for st, d in station_days:
        t0 = np.datetime64(d, "s").astype(np.int64)
        out |= (table["station"] == st).to_numpy() & (table[column].to_numpy() // 86_400 == t0 // 86_400)
    return table[~out].reset_index(drop=True)


def check_complete(members: list[str], days: list[str], folder: Path) -> None:
    """Every network scored every station-day, and all of them the same seconds."""
    expected, first = {(st, d) for st in STATION_NAMES for d in days}, None
    for n in members:
        for k in range(N_FOLDS):
            d = pd.read_parquet(folder / n / f"fold{k}.parquet")
            if first is None:
                first = d
                day = np.datetime_as_string(d["t"].to_numpy().astype("datetime64[s]"), unit="D")
                found = set(zip(d["station"], day, strict=True))
                if found != expected:
                    raise ValueError(f"{n} fold {k}: station-days {sorted(found ^ expected)} missing or unexpected")
            if not d[["station", "t"]].equals(first[["station", "t"]]):
                raise ValueError(f"{n} fold {k}: not the same seconds as {members[0]} fold 0")
            if not np.isfinite(d["probability"]).all():
                raise ValueError(f"{n} fold {k}: seconds without a probability")


def score_model(frozen: dict, labels, passages, folder: Path, without=frozenset()) -> tuple[dict, list[DayCounts]]:
    """Both readings of one model, and the counts of its curve."""
    labels, passages = _without(labels, without, "t"), _without(passages, without, "start_t")
    fixed, free, brier = [], [], []
    platt = Platt(**frozen["platt"])
    for k in range(N_FOLDS):
        d = _without(average_of(frozen["members"], k, SPAN_S, folder), without, "t")
        fixed.append(day_counts(d, labels, passages, thresholds=frozen["thresholds"][k][::-1]))
        free.append(day_counts(d, labels, passages))
        raw, truth = seconds_of(d, labels)
        brier.append([np.mean((platt(raw) - truth) ** 2), truth.mean() * (1 - truth.mean())])
    rates = list(OPERATING_POINTS)
    b = np.array(brier)
    return {
        "passages": len(fixed[0].passages),
        "passages_without_sound": len(passages) - len(fixed[0].passages),  # no second scored: left out, as always
        "station_days": float(fixed[0].station_days.sum()),
        "fixed_thresholds": at_fixed_thresholds(fixed, rates),
        "by_engine": found_by_group(fixed, rates, "engine"),
        "by_station": found_by_group(fixed, rates, "station"),
        "curve": curve_score(free),
        "brier": float(b[:, 0].mean()),
        "brier_skill": float((1 - b[:, 0] / b[:, 1]).mean()),
    }, free


def score_test_days(
    frozen_path: Path = FROZEN, result: Path = RESULT, data: Path = TEST_DATA, labels_dir: Path = LABELS
) -> dict:
    """Once: refused when the result or the marker exists. Nothing is shown or written before everything is computed."""
    marker = data / SCORED
    if result.exists() or marker.exists():
        raise FileExistsError(f"{result.name} or {marker} exists: the test days are scored once")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if frozen["labels_version"] != LABELS_VERSION:
        raise ValueError("the labels changed since the model was frozen")
    if (frozen["rates"], frozen["span_s"]) != (list(OPERATING_POINTS), SPAN_S):
        raise ValueError("the rates or the smoothing changed since the model was frozen")
    members = list(dict.fromkeys(n for f in frozen["models"].values() for n in f["members"]))
    check_complete(members, frozen["test_days"], data / "detections")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a missing label table is only a warning elsewhere
        labels, passages = load_labels(frozen["test_days"], list(STATION_NAMES), labels_dir)
    out: dict = {"frozen": _sha(frozen_path), "models": {}}
    counts = {}
    for m, f in frozen["models"].items():
        out["models"][m], counts[m] = score_model(f, labels, passages, data / "detections")
    out["without_hum"], _ = score_model(frozen["models"]["final"], labels, passages, data / "detections", HUM)
    (data / "counts.pkl").write_bytes(pickle.dumps(counts))
    text = json.dumps(out, indent=1)
    with marker.open("x", encoding="utf-8") as f:  # the marker holds the result too: a lost folder loses nothing
        f.write(text)
    result.write_text(text, encoding="utf-8")
    return out
