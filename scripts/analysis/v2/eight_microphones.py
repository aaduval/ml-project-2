"""Do the eight microphones, taken apart, hear the pistons that leave no visible sign? (report/3_all_experiments.md)

    uv run python scripts/analysis/v2/eight_microphones.py download     # WAV clips of one minute, data/v2/audio_clips (never in git)
    uv run python scripts/analysis/v2/eight_microphones.py compare

The API gives the raw signal of the eight microphones (1,600 Hz). Our models only see one spectrogram made from them. A
plane wave reaches all the microphones with fixed phases; wind and electronic noise do not. Two measures of the same
minute, at each 1 Hz bin:
  mean       power averaged over the microphones: what a single spectrogram can show
  together   highest eigenvalue of the 8 x 8 matrix of cross spectra over 8 s, against the mean of the seven others: the
             part that all the microphones hear as one source. Needs no knowledge of where the microphones are.
For each one, the strongest line and the strongest family of harmonics (50 to 150 Hz, 5 harmonics) above their neighbours
in frequency, averaged over the middle 40 s of the minute. Clips: the 40 s around the closest approach of the pistons without
any visible sign, as many with a sign, and moments of the same station-days without any aircraft within 10 km. Validation
days only. A measure helps if it separates the faint pistons from the empty moments (AUC; 0.5: not at all).
"""

from __future__ import annotations

import io
import logging
import sys
import wave
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from acras_v2.build import label_paths
from acras_v2.config import DATA
from acras_v2.schema import NEGATIVE
from acras_v2.models.training import load_split

CLIPS = DATA / "audio_clips"
RATE, CLIP_S, SPAN = 1600, 60, 8
COMB = np.arange(50, 150.5, 0.5)


def wanted() -> pd.DataFrame:
    p = pd.read_parquet(DATA / "packs" / "passages.parquet")
    p = p[p["day"].isin(load_split()["folds"]) & p["heard"] & (p["engine"] == "piston")]
    p = p.assign(sign=p["direction"] | p["line"])
    rng, rows = np.random.default_rng(0), []
    clear = p[p["sign"]].sample(int((~p["sign"]).sum()), random_state=0)
    for kind, part in (("faint piston", p[~p["sign"]]), ("clear piston", clear)):
        for q in part.itertuples():
            lab = pd.read_parquet(label_paths(q.station, date.fromisoformat(q.day))[0], columns=["t", "prop_dist_m"])
            inside = lab[lab["t"].between(q.start_t, q.end_t)]
            rows.append((kind, q.station, int(inside["t"].iloc[int(inside["prop_dist_m"].to_numpy().argmin())])))
    for q in p[~p["sign"]].itertuples():  # two empty moments per faint piston, same station-day, 6 to 20 h UTC
        lab = pd.read_parquet(label_paths(q.station, date.fromisoformat(q.day))[0])
        far = (lab["label"] == NEGATIVE) & ~(lab["any_dist_m"] < 10_000)
        whole = far.rolling(CLIP_S).min().fillna(0).astype(bool) & (lab["t"] % 86_400).between(6 * 3600, 20 * 3600)
        for t in rng.choice(lab["t"][whole], size=min(2, int(whole.sum())), replace=False):
            rows.append(("empty", q.station, int(t) - CLIP_S // 2))
    return pd.DataFrame(rows, columns=["kind", "station", "t"]).drop_duplicates()


def path(station: str, t: int):
    return CLIPS / station / f"{t}.wav"


def download() -> None:
    from acras_v2.api import AcrasClient, ApiError

    def iso(t):
        return datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    clips = wanted()
    print(clips["kind"].value_counts().to_dict())
    with AcrasClient(shared_pacer=DATA / "logs" / "api_pacer", max_retries=2) as client:
        client._http.headers["Accept"] = "audio/wav"
        for q in clips.itertuples():
            f = path(q.station, q.t)
            if not f.exists():
                window = {"from": iso(q.t - CLIP_S // 2), "to": iso(q.t + CLIP_S // 2), "stationName": q.station}
                try:
                    body = client.get("/api/sonic-raw-signal/historic", window)
                except ApiError as exc:
                    print(q.station, q.t, str(exc)[:80])
                    continue
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(body)
        print(f"{client.bytes_received / 1e6:.0f} MB")


def levels(file) -> dict[str, np.ndarray]:
    """dB of the two measures: (seconds / SPAN, bins from 40 to 799 Hz)."""
    with wave.open(io.BytesIO(file.read_bytes())) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels()).astype(np.float64)
    x = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-9)  # the microphones do not have the same gain
    step, window = RATE // 2, np.hanning(RATE)[:, None]
    frames = np.stack([np.fft.rfft(x[a : a + RATE] * window, axis=0)[40:800] for a in range(0, len(x) - RATE + 1, step)])
    out = {"mean": [], "together": []}
    n = SPAN * 2
    for a in range(0, len(frames) - n + 1, n):
        f = frames[a : a + n]  # (time, bins, microphones)
        s = np.einsum("tfi,tfj->fij", f, f.conj()) / n
        values = np.linalg.eigvalsh(s)
        out["mean"].append(10 * np.log10(np.trace(s, axis1=1, axis2=2).real + 1e-12))
        out["together"].append(10 * np.log10(values[:, -1] / (values[:, :-1].mean(axis=1) + 1e-12) + 1e-12))
    return {k: np.array(v) for k, v in out.items()}


def strength(db: np.ndarray) -> dict[str, float]:
    from scipy.ndimage import maximum_filter1d, median_filter

    e = db - median_filter(db, size=(1, 25), mode="nearest")
    near = maximum_filter1d(e, 3, axis=1)
    comb = np.mean([(e if k < 3 else near)[:, np.round(k * COMB).astype(int) - 40] for k in range(1, 6)], axis=0)
    return {"line": float(e[:, :460].max(axis=1).mean()), "harmonics": float(comb.max(axis=1).mean())}


def compare() -> None:
    from sklearn.metrics import roc_auc_score

    clips, rows = wanted(), []
    for q in clips.itertuples():
        f = path(q.station, q.t)
        if f.exists() and f.stat().st_size > RATE * 8 * 2 * CLIP_S * 0.9:
            db = levels(f)
            rows.append({"kind": q.kind, "station": q.station}
                        | {f"{m}, {k}": v for m in db for k, v in strength(db[m][1:-1]).items()})  # fmt: skip
    t = pd.DataFrame(rows)
    t.to_parquet(CLIPS / "strength.parquet")
    print(t["kind"].value_counts().to_dict())
    for kind in ("clear piston", "faint piston"):
        for st in ("ACRAS1-8", "ACRAS2-8"):
            part = t[t["kind"].isin([kind, "empty"]) & (t["station"] == st)]
            y = part["kind"] == kind
            print(kind, st, f"{y.sum()} against {(~y).sum()}",
                  {c: round(roc_auc_score(y, part[c]), 2) for c in t.columns[2:]})  # fmt: skip


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    {"download": download, "compare": compare}[sys.argv[1]]()
