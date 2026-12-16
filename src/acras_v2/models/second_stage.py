"""A second stage on top of a trained network (report/2_what_worked_what_failed.md, step 10): the first one
finds, the second one judges.

    uv run python -m acras_v2.cli second-stage two_stage

The first stage gives a probability every second. An aircraft makes it rise and stay high for a minute; a door, a car
or a gust makes it jump. The second stage reads the last two minutes of this output (`history`: the value now, its mean
and maximum over several spans, how long it has been high) and gives its own probability. Boosted trees, the past only,
so it runs live.

No fold sees its own labels. The detections of a fold come from a first-stage model that was not trained on it. The
second stage that judges fold k is trained on the detections and labels of the four other folds.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from acras_v2.evaluation import day_counts, load_labels
from acras_v2.models.calibration import calibration_scores, seconds_of
from acras_v2.models.training import fold_days, load_split
from acras_v2.research.runs import RUNS_DATA, record, score
from acras_v2.schema import NEGATIVE, POSITIVE

log = logging.getLogger(__name__)

MEANS_S = (5, 15, 30, 60, 120)
MAXIMA_S = (15, 30, 60, 120)
KEYS = ["station", "t"]
HIGH = 0.0  # log-odds above which the first stage counts as "high"
NEG_PER_POS = 5
SURE_SHARE = 0.5  # half of the negatives come from the seconds the first stage finds most likely


def log_odds(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def history(detections: list[pd.DataFrame]) -> pd.DataFrame:
    """What the last two minutes of one or several first-stage outputs look like, at every second that all of them
    scored. Seconds before a break (a missing second, another station) are never read."""
    out = detections[0][KEYS]
    for d in detections[1:]:
        out = out.merge(d[KEYS], on=KEYS)
    out = out.sort_values(KEYS, ignore_index=True)
    stretch = ((out["t"].diff() != 1) | (out["station"] != out["station"].shift())).cumsum()
    cols = {}
    for i, d in enumerate(detections):
        x = pd.Series(log_odds(out.merge(d, on=KEYS, how="left")["probability"].to_numpy()))
        g, high = x.groupby(stretch), (x > HIGH).astype(float).groupby(stretch)

        def over(groups, span, how):
            return getattr(groups.rolling(span, min_periods=1), how)().to_numpy()

        cols[f"run{i}_now"] = x.to_numpy()
        cols |= {f"run{i}_mean_{s}": over(g, s, "mean") for s in MEANS_S}
        cols |= {f"run{i}_max_{s}": over(g, s, "max") for s in MAXIMA_S}
        cols[f"run{i}_min_15"] = over(g, 15, "min")
        cols |= {f"run{i}_above_{s}": over(high, s, "sum") for s in (30, 60, 120)}
        cols[f"run{i}_rise"] = cols[f"run{i}_mean_15"] - cols[f"run{i}_mean_60"]
    return out.assign(**{k: np.asarray(v, dtype=np.float32) for k, v in cols.items()})


def _training_rows(table: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Every positive second, and NEG_PER_POS negatives for each: half of them among the seconds the first stage finds
    most likely (its false alarms), the rest at random."""
    label = table["label"].to_numpy()
    pos, neg = np.flatnonzero(label == POSITIVE), np.flatnonzero(label == NEGATIVE)
    n = min(NEG_PER_POS * len(pos), len(neg))
    sure = neg[np.argsort(-table["run0_mean_15"].to_numpy()[neg], kind="stable")[: round(SURE_SHARE * n)]]
    rest = np.setdiff1d(neg, sure, assume_unique=True)
    return table.iloc[np.r_[pos, sure, rng.choice(rest, size=min(n - len(sure), len(rest)), replace=False)]]


def _trees(seed: int):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=500, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, reg_lambda=10.0, random_state=seed, n_jobs=8,
                          deterministic=True, force_row_wise=True, verbose=-1)  # fmt: skip


def _weighted_sum(seed: int):
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))


JUDGES = {"trees": _trees, "weighted_sum": _weighted_sum}


def judge(tables: list[pd.DataFrame], seed: int, kind: str = "trees") -> list[pd.DataFrame]:
    """tables: for each fold, its `history` with the column label. Returns the detections of each fold, given by a
    second stage trained on the other folds: boosted trees, or a weighted sum of the history (logistic regression)."""
    names = [c for c in tables[0] if c.startswith("run")]
    out = []
    for k, table in enumerate(tables):
        rng = np.random.default_rng(seed * 100 + k)
        rows = pd.concat([_training_rows(t, rng) for j, t in enumerate(tables) if j != k], ignore_index=True)
        m = JUDGES[kind](seed)
        m.fit(rows[names].to_numpy(), (rows["label"] == POSITIVE).to_numpy())
        p = m.predict_proba(table[names].to_numpy())[:, 1]
        out.append(table[KEYS].assign(probability=p))
    return out


def _fold_table(args: tuple[list[str], int, Path]) -> tuple[pd.DataFrame, tuple]:
    runs, k, folder = args
    labels = load_labels(fold_days(load_split(), k)[1])
    h = history([pd.read_parquet(folder / r / f"fold{k}.parquet") for r in runs])
    return h.merge(labels[0][[*KEYS, "label"]], on=KEYS), labels


def run_second_stage(cfg: dict, folder: Path = RUNS_DATA) -> dict:
    """Train and score the second stage of a run config (settings.first: the first-stage runs), write its line."""
    start = time.time()
    with ProcessPoolExecutor(5) as pool:
        parts = list(pool.map(_fold_table, [(cfg["settings"]["first"], k, folder) for k in range(5)]))
    out, counts, seconds = folder / cfg["name"], [], []
    out.mkdir(parents=True, exist_ok=True)
    judged = judge([t for t, _ in parts], cfg["seed"], cfg["settings"].get("judge", "trees"))
    for k, d in enumerate(judged):
        d.to_parquet(out / f"fold{k}.parquet", index=False)
        counts.append(day_counts(d, *parts[k][1]))
        seconds.append(seconds_of(d, parts[k][1][0]))
        log.info("%s fold %d: score %.3f", cfg["name"], k, score(counts[-1:]))
    calibration, platt = calibration_scores(seconds)
    platt.save(out)
    return record(cfg, counts, time.time() - start, calibration=calibration)
