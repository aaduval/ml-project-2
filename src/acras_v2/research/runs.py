"""Experiments: scoring a run over its folds, comparing two runs, and the results table
(report/2_what_worked_what_failed.md, step 3).

    cfg = load_config("cnn")
    counts = [day_counts(detections_of_fold_k, *load_labels(validation_days_of_fold_k)) for k in range(5)]
    record(cfg, counts, duration_s)                # one line in artifacts/tables/v2/runs.csv
    compare(counts_of_the_variant, counts_of_the_parent)   # difference, interval, folds that improved

Each fold has its own thresholds: the one that respects a false alarm rate on the fold's validation days. Passages are
then pooled over the folds. Deciding score: mean share of passages detected at 1, 2, 5, 10 and 20 false alarms per
station-day. Score of a station: the same, with its passages against its own false alarms, so it summarizes the
station's own detection curve.

Keeping a change (R84): the 95% interval of the gain is above zero, at least 4 of the 5 folds
improve, and no station loses more than STATION_LOSS. A gain under SMALL_GAIN also needs a second seed.
"""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import re
import subprocess
import tomllib
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v2.config import COMPACT, CONFIGS, DATA, ROOT
from acras_v2.evaluation import OPERATING_POINTS, DayCounts
from acras_v2.labels import LABELS_VERSION
from acras_v2.models.training import SPLITS, fold_days, load_split

TABLES_DIR = ROOT / "artifacts" / "tables" / "v2"
FIGURES = ROOT / "artifacts" / "figures" / "v2"
RUNS_CSV = TABLES_DIR / "runs.csv"
RUNS_DATA = DATA / "runs"  # counts per day of every run (git-ignored)
REQUIRED = ("name", "question", "parent", "change", "model", "seed")
STATION_LOSS = 0.03  # a change is refused when a station loses more than this
SMALL_GAIN = 0.02  # below this gain, a second seed decides
RATE_FOR_GROUPS = 5.0  # false alarms per station-day at which the recall per station and engine is given

Counts = list[DayCounts]  # one per fold


def load_config(path: Path | str) -> dict:
    """Settings of a run: a TOML file, or the name of a run in resources/runs. The file name is the run name; a run
    without parent says parent = ""."""
    path = Path(path)
    if path.parent == Path(".") and not path.suffix:  # only a name: one of the shipped runs
        path = CONFIGS / "runs" / f"{path}.toml"
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"{path.name}: missing {', '.join(missing)}")
    if cfg["name"] != path.stem:
        raise ValueError(f"{path.name}: the run is called {cfg['name']!r}, the file should have the same name")
    return cfg


# ------------------------------------------------------------------------------------------------------ scoring


def _pick(rate: np.ndarray, target: float) -> np.ndarray:
    """Index of the smallest threshold such that it and all higher ones respect the target, for each row of rate
    (…, T). T where none does."""
    over = rate > target
    last = rate.shape[-1] - 1 - np.argmax(over[..., ::-1], axis=-1)
    return np.where(over.any(axis=-1), last + 1, 0)


def _recalls(counts: Counts, rates: np.ndarray, weights: list[np.ndarray], mask=None) -> np.ndarray:
    """Share of passages detected at each false alarm rate, for each draw of days: (draws, rates).

    weights: per fold, how many times each day is drawn (draws, D). A rate that no threshold respects counts as no
    passage detected. mask: function of the passage table selecting some passages.
    """
    n_draws = weights[0].shape[0]
    hits, total = np.zeros((n_draws, len(rates))), np.zeros((n_draws, 1))
    for c, w in zip(counts, weights, strict=True):
        rate = (w @ c.false_alarms.sum(axis=0)) / (w @ c.station_days.sum(axis=0))[:, None]
        n, det = c.detected(None if mask is None else mask(c.passages))
        found = np.concatenate([w @ det, np.zeros((n_draws, 1))], axis=1)  # last column: no threshold works
        for j, target in enumerate(rates):
            hits[:, j] += np.take_along_axis(found, _pick(rate, target)[:, None], axis=1)[:, 0]
        total[:, 0] += w @ n
    return np.divide(hits, total, out=np.full_like(hits, np.nan), where=total > 0)


def _every_day_once(counts: Counts) -> list[np.ndarray]:
    return [np.ones((1, len(c.days))) for c in counts]


def recalls(counts: Counts, rates=OPERATING_POINTS, mask=None) -> np.ndarray:
    """Share of passages detected (0 to 1) at each false alarm rate, folds pooled."""
    return _recalls(counts, np.asarray(rates, float), _every_day_once(counts), mask)[0]


def score(counts: Counts) -> float:
    """The deciding score."""
    return float(recalls(counts).mean())


def of_station(counts: Counts, station: str) -> Counts:
    """The same counts with one station only: its passages, its false alarms, its hours heard."""
    out = []
    for c in counts:
        i = c.stations.index(station)
        p = c.passages[(c.passages["station"] == station).to_numpy()].reset_index(drop=True)
        out.append(
            replace(c, stations=[station], false_alarms=c.false_alarms[i : i + 1],
                    station_days=c.station_days[i : i + 1], passages=p)
        )  # fmt: skip
    return out


def station_scores(counts: Counts) -> dict[str, float]:
    """The score of each station alone."""
    return {s: score(of_station(counts, s)) for s in counts[0].stations}


def split_name(counts: Counts) -> str:
    """Name of the split (training.SPLITS) whose validation days are the days of the counts; "" when none is."""
    days = [c.days.tolist() for c in counts]
    for name in SPLITS:
        split = load_split(name)
        if days == [fold_days(split, k)[1] for k in range(len(counts))]:
            return name
    return ""


def detection_curve(counts: Counts, n: int = 60) -> pd.DataFrame:
    """Detection curve from 0.5 false alarms per station-day to the highest rate that every fold reaches. Our
    definition of a false alarm bounds it: a detector that is always on makes one long run, not one per second."""
    top = min((c.false_alarms.sum(axis=(0, 1)) / c.station_days.sum()).max() for c in counts)
    rates = np.geomspace(0.5, max(top, 0.5), n)
    return pd.DataFrame({"false_alarms_per_day": rates, "pct_passages_detected": 100 * recalls(counts, rates)})


# --------------------------------------------------------------------------------------------------- comparison


@dataclass(frozen=True)
class Comparison:
    difference: float  # score of the variant minus score of the parent
    low: float  # 95% interval, from draws of validation days
    high: float
    folds_better: int
    n_folds: int
    stations: dict[str, float] = field(default_factory=dict)  # change of the score of each station
    n_seeds: int = 1

    @property
    def verdict(self) -> str:
        """The keep rule, agreed before any result: "yes", "no", or "second seed" (passes with one seed, but the gain is
        small). With two seeds or more, the mean over the seeds decides."""
        passes = (
            self.low > 0
            and self.folds_better >= 0.8 * self.n_folds
            and min(self.stations.values(), default=0.0) >= -STATION_LOSS
        )
        if not passes:
            return "no"
        return "second seed" if self.n_seeds == 1 and self.difference < SMALL_GAIN else "yes"


def compare(variant: Counts, parent: Counts, draws: int = 2000, seed: int = 0) -> Comparison:
    """Difference in deciding score. Both runs are scored on the same random draws of days, taken within each fold;
    a day brings both stations, and the thresholds are chosen again for every draw."""
    return compare_seeds([variant], [parent], draws, seed)


def compare_seeds(variants: list[Counts], parents: list[Counts], draws: int = 2000, seed: int = 0) -> Comparison:
    """The same for a change trained with several seeds: variants[i] and parents[i] share a seed, and every number is
    the mean over the pairs (the score of a fold, of a station, and of each draw of days)."""
    first = parents[0]
    for run in (*variants, *parents):
        for a, b in zip(run, first, strict=True):
            if a.days.tolist() != b.days.tolist() or len(a.passages) != len(b.passages):
                raise ValueError("the two runs were not scored on the same days and passages")
    pairs = list(zip(variants, parents, strict=True))
    rng = np.random.default_rng(seed)
    w = [rng.multinomial(len(c.days), np.full(len(c.days), 1 / len(c.days)), size=draws).astype(float) for c in first]
    rates = np.asarray(OPERATING_POINTS)
    diff = np.mean([(_recalls(v, rates, w) - _recalls(p, rates, w)).mean(axis=1) for v, p in pairs], axis=0)
    per_fold = np.mean([[score([a]) - score([b]) for a, b in zip(v, p, strict=True)] for v, p in pairs], axis=0)
    stations = [(station_scores(v), station_scores(p)) for v, p in pairs]
    low, high = np.nanpercentile(diff, [2.5, 97.5])
    return Comparison(
        float(np.mean([score(v) - score(p) for v, p in pairs])),
        float(low),
        float(high),
        int((per_fold > 0).sum()),
        len(first),
        {s: float(np.mean([a[s] - b[s] for a, b in stations])) for s in first[0].stations},
        len(pairs),
    )


# ------------------------------------------------------------------------------------------------- results table


def code_version() -> str:
    """Short commit, with "+" when the code has uncommitted changes."""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()

    return git("rev-parse", "--short", "HEAD") + ("+" if git("status", "--porcelain", "--", "src") else "")


def data_version(compact: Path = COMPACT) -> str:
    """Changes when the label rule, the split or the set of compact files changes."""
    files = sorted((p.parent.name, p.name, p.stat().st_size) for p in compact.glob("*/*.npz"))
    content = json.dumps([LABELS_VERSION, (CONFIGS / "splits.json").read_text(encoding="utf-8"), files])
    return f"{len(files)}f-{hashlib.sha256(content.encode()).hexdigest()[:8]}"


class _OldNames(pickle.Unpickler):
    """Reads the counts saved when the package had an earlier name."""

    def find_class(self, module: str, name: str):
        return super().find_class(re.sub(r"^acras_(detector|baltha)\b", "acras_v2", module), name)


def read_counts(content: bytes) -> Counts:
    return _OldNames(io.BytesIO(content)).load()


def save_counts(name: str, counts: Counts, folder: Path = RUNS_DATA) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.pkl").write_bytes(pickle.dumps(counts))


def load_counts(name: str, folder: Path = RUNS_DATA) -> Counts:
    """Counts written by `save_counts` on this machine or our Kuma folder (pickle: never open a file from elsewhere)."""
    return read_counts((folder / f"{name}.pkl").read_bytes())


def scores_of(counts: Counts, parent: str, folder: Path = RUNS_DATA, parent_counts: Counts | None = None) -> dict:
    """The score columns of a run's line, and its comparison with its parent run (whose counts are in folder, unless
    parent_counts gives them: the parent scored again on the seconds both runs scored)."""
    row: dict = {"score": round(score(counts), 4)}
    row |= {f"recall_{r:g}fa": round(v, 4) for r, v in zip(OPERATING_POINTS, recalls(counts), strict=True)}
    row |= {f"score_{s}": round(v, 4) for s, v in station_scores(counts).items()}
    row["average_precision"] = round(float(np.mean([c.average_precision for c in counts])), 4)
    for column, values in (("station", counts[0].stations), ("engine", ("piston", "turboprop"))):
        for v in values:
            part = recalls(counts, (RATE_FOR_GROUPS,), lambda p, c=column, v=v: (p[c] == v).to_numpy())[0]
            row[f"recall_{v}"] = round(float(part), 4)
    row |= {"vs_parent": "", "vs_parent_low": "", "vs_parent_high": "", "folds_better": ""}
    row |= {f"vs_parent_{s}": "" for s in counts[0].stations} | {"keep_rule": ""}
    if parent:
        c = compare(counts, parent_counts if parent_counts is not None else load_counts(parent, folder))
        row |= {
            "vs_parent": round(c.difference, 4),
            "vs_parent_low": round(c.low, 4),
            "vs_parent_high": round(c.high, 4),
            "folds_better": f"{c.folds_better}/{c.n_folds}",
            "keep_rule": c.verdict,
        }
        row |= {f"vs_parent_{s}": round(v, 4) for s, v in c.stations.items()}
    return row


def record(
    cfg: dict,
    counts: Counts,
    duration_s: float,
    csv_path: Path = RUNS_CSV,
    folder: Path = RUNS_DATA,
    calibration: dict | None = None,
    parent_counts: Counts | None = None,
) -> dict:
    """Write the line of a run and keep its counts. A run name is used once: a new setting is a new run.
    calibration: the Brier columns from `calibration.calibration_scores`, left empty when not given.
    parent_counts: see `scores_of`."""
    old = (
        pd.read_csv(csv_path, dtype=str, keep_default_na=False) if csv_path.exists() else pd.DataFrame(columns=["name"])
    )
    if cfg["name"] in set(old["name"]):
        raise ValueError(f"run {cfg['name']!r} is already in {csv_path.name}; give the new one another name")
    row = {k: cfg[k] for k in REQUIRED}
    row |= {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "code": code_version(),
        "data": data_version(),
        "split": split_name(counts),
        "minutes": round(duration_s / 60, 1),
    }
    row |= scores_of(counts, cfg["parent"], folder, parent_counts)
    row |= calibration if calibration is not None else {"brier": "", "brier_skill": ""}
    row |= {"verdict": ""}
    save_counts(cfg["name"], counts, folder)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    # The whole table is written again, so that a line always has the columns of the header
    table = pd.concat([old, pd.DataFrame([{k: str(v) for k, v in row.items()}])], ignore_index=True).fillna("")
    table[list(row) + [c for c in old.columns if c not in row]].to_csv(csv_path, index=False)
    return row
