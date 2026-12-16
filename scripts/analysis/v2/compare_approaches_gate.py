"""Is the gap due to days the quality gate of the first approach would reject? Common days, without the faulty station-days. No training.

    python scripts/analysis/v2/compare_approaches_gate.py

That gate: a station-day is faulty when the median, over the night seconds (00 to 04 UTC), of the energy-mean level
from 400 to 800 Hz is above -95 dB. Writes data/v2/derived/compare_approaches/gate.csv.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from compare_approaches import OUT, load_detections  # noqa: E402

from acras_v2.config import BLOCK_SLICES, FRAMES
from acras_v2.dataset import STATION_NAMES
from acras_v2.evaluation import MERGED, OPERATING_POINTS, day_counts, load_labels
from acras_v2.research.runs import compare, recalls, score

MODELS = ("first_cnn", "cnn", "lightgbm_extra")


def night_level(job: tuple[str, str]) -> tuple[str, str, float]:
    station, day = job
    x = np.load(FRAMES / station / f"{day}.npy", mmap_mode="r")[:14_400]
    ok = np.load(FRAMES / station / f"{day}_valid.npy")[:14_400]
    s = BLOCK_SLICES["lf_spectrogram"].start
    db = np.asarray(x[:, s + 400 : s + 801])[ok].astype(float)
    return station, day, float(np.median(10 * np.log10(np.mean(10 ** (db / 10), axis=1)))) if len(db) else np.nan


def one_fold(job: tuple[list[str], dict[str, pd.DataFrame], set]) -> dict:
    days, dets, faulty = job
    labels, passages = load_labels([date.fromisoformat(d) for d in days])
    day_of = lambda t: np.datetime_as_string(t.to_numpy().astype("datetime64[s]").astype("datetime64[D]"))  # noqa: E731
    good = lambda x, c: ~pd.Series(zip(x["station"], day_of(x[c]), strict=True)).isin(faulty).to_numpy()  # noqa: E731
    out = {}
    for which in ("all", "gate passed"):
        lab, pas = (labels, passages) if which == "all" else (labels[good(labels, "t")], passages[good(passages, "start_t")])
        for n, d in dets.items():
            d = d[["station", "t", "probability"]]
            x = d if which == "all" else d[good(d, "t")]
            out[which, n] = day_counts(x, lab.reset_index(drop=True), pas.reset_index(drop=True), rule=MERGED)
    return out


if __name__ == "__main__":
    dets, days = load_detections()
    jobs = [(s, d) for v in days for d in v for s in STATION_NAMES]
    with ProcessPoolExecutor(3) as pool:
        levels = list(pool.map(night_level, jobs))
        faulty = {(s, d) for s, d, db in levels if not db <= -95}
        print(len(faulty), "of", len(jobs), "station-days rejected by the gate:", sorted(faulty))
        folds = list(pool.map(one_fold, [(days[k], {n: dets[n][k] for n in MODELS}, faulty) for k in range(5)]))
    rows = []
    for which, n in folds[0]:
        c, ref = [f[which, n] for f in folds], [f[which, "first_cnn"] for f in folds]
        x = compare(c, ref)
        rows.append([which, n, sum(len(y.passages) for y in c), *recalls(c), score(c), x.difference, x.low, x.high])
    names = [f"at_{v:g}" for v in OPERATING_POINTS]
    table = pd.DataFrame(rows, columns=["days", "model", "passages", *names, "score", "vs_first_cnn", "low", "high"])
    table.to_csv(OUT / "gate.csv", index=False)
    print(table.round(3).to_string(index=False))
