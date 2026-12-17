"""Experiment 1: how far do simple models get? Four models on the hand-made features (features.py).

    uv run python -m acras_v2.cli run lightgbm

- constant: the same probability every second. Checks the whole chain; it must detect nothing.
- line: one feature, the strongest narrow line (dB). The detection grows with it.
- logistic: logistic regression on all features. A weighted sum: each feature pushes the detection up or down.
- lightgbm: boosted trees on the same features. Trees can combine features ("a strong line AND a high elevation").

For each fold: draw training seconds, fit, give a detection to every second of the validation days, count. Nothing is
tuned here and validation days are only used to score. `without` in the config lists features the model does not get.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from acras_v2.dataset import STATION_NAMES
from acras_v2.evaluation import DayCounts, day_counts, load_labels
from acras_v2.extra_build import extra_training_days
from acras_v2.models.calibration import calibration_scores, seconds_of
from acras_v2.models.cnn import read_meta
from acras_v2.models.features import FEATURE_NAMES, WINDOW_S, feature_path
from acras_v2.models.training import extra_days_of, fold_days, load_split, sample
from acras_v2.research.runs import RUNS_CSV, RUNS_DATA, record, save_counts, score, scores_of
from acras_v2.schema import POSITIVE

log = logging.getLogger(__name__)

Predict = Callable[[np.ndarray], np.ndarray]


def feature_table(samples: pd.DataFrame) -> np.ndarray:
    """Features of the given seconds (columns station, t), in the same order."""
    out = np.full((len(samples), len(FEATURE_NAMES)), np.nan, dtype=np.float32)
    t = samples["t"].to_numpy()
    day = t // 86_400
    for (station, d), rows in samples.groupby([samples["station"], day]).indices.items():
        path = feature_path(station, str(np.datetime64(int(d), "D")))
        if path.exists():
            out[rows] = np.load(path, mmap_mode="r")[t[rows] % 86_400]
    return out


def fit(model: str, x: np.ndarray, y: np.ndarray, seed: int, settings: dict, names=FEATURE_NAMES) -> Predict:
    """Train one model; returns the function that gives the probabilities of new rows. `names`: the columns of x."""
    if model == "constant":
        p = float(y.mean())
        return lambda z: np.full(len(z), p)
    if model == "line":
        column = names.index(settings.get("feature", "line_db"))
        middle, scale = np.median(x[:, column]), x[:, column].std()
        return lambda z: 1 / (1 + np.exp(-(z[:, column].astype(float) - middle) / scale))  # keeps the order
    if model == "logistic":
        m = make_pipeline(StandardScaler(), LogisticRegression(C=settings.get("C", 1.0), max_iter=2000))
        m.fit(x, y)
        return lambda z: m.predict_proba(z)[:, 1]
    if model == "lightgbm":
        from lightgbm import LGBMClassifier

        defaults = {  # cautious values, not tuned (experiment 11)
            "n_estimators": 400,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 200,  # a leaf needs many seconds: neighbours are near-copies
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        }
        m = LGBMClassifier(**(defaults | settings), random_state=seed, deterministic=True, force_row_wise=True,
                           n_jobs=8, verbose=-1)  # fmt: skip
        m.fit(x, y, feature_name=list(names))

        def predict(z: np.ndarray) -> np.ndarray:
            return m.booster_.predict(z)

        predict.importance = dict(zip(names, m.booster_.feature_importance("gain"), strict=True))
        return predict
    raise ValueError(f"unknown model {model!r}")


def detections_of(predict: Predict, days: list[str]) -> pd.DataFrame:
    """A detection for every second of the days whose window is complete."""
    parts = []
    for d in days:
        t0 = int(np.datetime64(d, "s").astype(int))
        for station in STATION_NAMES:
            path = feature_path(station, d)
            if not path.exists():
                raise FileNotFoundError(f"no features for {station} {d}: run the features command")
            f = np.load(path)
            ok = np.flatnonzero(np.isfinite(f).all(axis=1))
            if len(ok):
                parts.append(pd.DataFrame({"station": station, "t": t0 + ok, "probability": predict(f[ok])}))
    return pd.concat(parts, ignore_index=True)


def training_rows(days: list[str], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A random fifth of the positive seconds and 3 negatives for each (training.sample)."""
    s = sample(days, WINDOW_S, pos_every=5, seed=seed)
    x = feature_table(s)
    ok = np.isfinite(x).all(axis=1)  # the background is not known just after a gap
    return x[ok], (s["label"].to_numpy()[ok] == POSITIVE).astype(int)


def kept_columns(without: list[str]) -> list[int]:
    """Columns of the features a run uses: all but the ones it leaves out."""
    unknown = set(without) - set(FEATURE_NAMES)
    if unknown:
        raise ValueError(f"unknown features: {', '.join(sorted(unknown))}")
    return [i for i, n in enumerate(FEATURE_NAMES) if n not in without]


def fold_split(split: dict, k: int, gap: str, seed: int, extra: list[str] = ()) -> tuple[list[str], list[str]]:
    """Training and validation days of fold k. gap: "yes" (the rule), "none" (days next to a validation day are kept),
    "none_same_size" (they are kept, and as many other training days are dropped at random). extra: days of the extra
    hours, for training only (same gap rules)."""
    train, val = fold_days(split, k, extra)
    if gap == "yes":
        return train, val
    wide = fold_days(split, k, extra, validation_gap=False)[0]
    if gap == "none":
        return wide, val
    if gap == "none_same_size":
        drop = np.random.default_rng(seed).choice(train, len(wide) - len(train), replace=False)
        return sorted(set(wide) - set(drop)), val
    raise ValueError(f"unknown validation gap {gap!r}")


def on_common_seconds(
    dets: list[pd.DataFrame], parent: str, folder: Path = RUNS_DATA
) -> tuple[list[pd.DataFrame], list[pd.DataFrame] | None]:
    """A run's detections and its parent's, both restricted to the seconds both scored, when the runs did not score
    the same seconds (another window length scores a few more or fewer seconds after a gap). (dets, None) when they
    did: the parent's saved counts then apply as they are."""
    if not parent:
        return dets, None
    keys = ["station", "t"]
    pdets = [pd.read_parquet(folder / parent / f"fold{k}.parquet") for k in range(len(dets))]
    common = [a[keys].merge(b[keys], on=keys) for a, b in zip(dets, pdets, strict=True)]
    if all(len(c) == len(a) == len(b) for c, a, b in zip(common, dets, pdets, strict=True)):
        return dets, None
    return (
        [a.merge(c, on=keys) for a, c in zip(dets, common, strict=True)],
        [b.merge(c, on=keys) for b, c in zip(pdets, common, strict=True)],
    )


def rescore(csv_path: Path = RUNS_CSV, folder: Path = RUNS_DATA) -> pd.DataFrame:
    """Score every run of the results table again from its saved detections, in the order of the table (parents come
    first), after a change of the evaluation. Each run is scored on the validation days of its own split. Only the score
    columns change; the table is rewritten."""
    table = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    if "split" not in table:  # tables written before the winter days joined the folds
        table["split"] = "44days"
    labels_of = {
        name: [load_labels([date.fromisoformat(d) for d in fold_days(load_split(name), k)[1]]) for k in range(5)]
        for name in table["split"].unique()
    }
    for i, r in table.iterrows():
        labels = labels_of[r["split"]]
        dets = [pd.read_parquet(folder / r["name"] / f"fold{k}.parquet") for k in range(5)]
        dets, pdets = on_common_seconds(dets, r["parent"], folder)
        counts = [day_counts(d, *labels[k]) for k, d in enumerate(dets)]
        parent_counts = None if pdets is None else [day_counts(d, *labels[k]) for k, d in enumerate(pdets)]
        save_counts(r["name"], counts, folder)
        calibration, platt = calibration_scores([seconds_of(d, labels[k][0]) for k, d in enumerate(dets)])
        platt.save(folder / r["name"])
        for column, value in (scores_of(counts, r["parent"], folder, parent_counts) | calibration).items():
            table.loc[i, column] = str(value)
        log.info("%s: score %s, Brier %s", r["name"], table.loc[i, "score"], table.loc[i, "brier"])
    table = table.fillna("")
    table[[c for c in table.columns if c != "verdict"] + ["verdict"]].to_csv(csv_path, index=False)
    return table


def run(cfg: dict, n_folds: int = 5) -> dict:
    """Train and score one run on every fold, write its line in the results table, keep its detections."""
    split, start = load_split(), time.time()
    counts: list[DayCounts] = []
    seconds: list[tuple[np.ndarray, np.ndarray]] = []  # raw output and truth of the scored seconds, per fold
    importance: list[dict] = []
    cols = kept_columns(cfg.get("without", []))
    names = [FEATURE_NAMES[i] for i in cols]
    extra = extra_days_of(cfg, extra_training_days()) if cfg.get("extra", False) else []
    for k in range(n_folds):
        train_days, val_days = fold_split(split, k, cfg.get("validation_gap", "yes"), cfg["seed"] * 100 + k, extra)
        x, y = training_rows(train_days, seed=cfg["seed"] * 100 + k)
        predict = fit(cfg["model"], x[:, cols], y, cfg["seed"], cfg.get("settings", {}), names)
        det = detections_of(lambda z, p=predict: p(z[:, cols]), val_days)
        labels = load_labels([date.fromisoformat(d) for d in val_days])
        counts.append(day_counts(det, *labels))
        seconds.append(seconds_of(det, labels[0]))
        folder = RUNS_DATA / cfg["name"]
        folder.mkdir(parents=True, exist_ok=True)
        det.astype({"probability": "float32"}).to_parquet(folder / f"fold{k}.parquet", index=False)
        if hasattr(predict, "importance"):
            importance.append(predict.importance)
        log.info("%s fold %d: %d training seconds (%d positive), score %.3f", cfg["name"], k, len(y), y.sum(),
                 score(counts[-1:]))  # fmt: skip
    if importance:
        table = pd.DataFrame(importance).T
        (table / table.sum()).mean(axis=1).sort_values(ascending=False).to_csv(folder / "importance.csv")
    calibration, platt = calibration_scores(seconds)
    platt.save(RUNS_DATA / cfg["name"])
    return record(cfg, counts, time.time() - start, calibration=calibration)


def score_saved(cfg: dict, folder: Path = RUNS_DATA) -> dict:
    """Record a run trained elsewhere (the CNN, on Kuma) from its saved detections, like `run` does. When the run and
    its parent did not score the same seconds, both are scored on the seconds they share (`on_common_seconds`)."""
    split, counts, seconds, parent_counts = load_split(), [], [], []
    meta = read_meta(folder / cfg["name"])
    dets = [pd.read_parquet(folder / cfg["name"] / f"fold{k}.parquet") for k in range(5)]
    dets, pdets = on_common_seconds(dets, cfg["parent"], folder)
    if pdets is not None:
        log.info("%s and %s did not score the same seconds: both scored on the seconds they share", cfg["name"],
                 cfg["parent"])  # fmt: skip
    for k, det in enumerate(dets):
        labels = load_labels([date.fromisoformat(d) for d in fold_days(split, k)[1]])
        counts.append(day_counts(det, *labels))
        seconds.append(seconds_of(det, labels[0]))
        if pdets is not None:
            parent_counts.append(day_counts(pdets[k], *labels))
        log.info("%s fold %d: score %.3f", cfg["name"], k, score(counts[-1:]))
    calibration, platt = calibration_scores(seconds)
    platt.save(folder / cfg["name"])
    return record(cfg, counts, meta["seconds"], calibration=calibration, parent_counts=parent_counts or None)
