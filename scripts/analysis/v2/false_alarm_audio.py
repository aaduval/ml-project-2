"""The sound of every false alarm of a model, one folder per station, to listen to them.

    uv run python scripts/analysis/v2/false_alarm_audio.py list  cnn_1hz+cnn_1hz_seed1+tcn_1hz+tcn_1hz_seed1
    uv run python scripts/analysis/v2/false_alarm_audio.py sound                    # downloads the clips, resumes

The model is an average of runs, smoothed over 30 s (scripts/analysis/v2/mix_and_smooth.py), at 5 false alarms per station-day: the
threshold of each fold, as in the score. Files go to data/v2/false_alarm_audio (never in git: the microphones can hear
voices): <station>/001_2026-05-01_14h32m10.wav, from the surest alarm to the least sure, list.csv, and index.html, a
page with a player and the closest known aircraft for each alarm. A clip starts 20 s before its alarm and ends 20 s after
it, 2 min at most. One microphone, from 50 to 800 Hz, all clips at the same loudness. Validation days only.
"""

from __future__ import annotations

import html
import io
import sys
import wave
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from acras_v2.config import DATA
from acras_v2.evaluation import COMMON, TOLERANCE_S, _alarms, _join, day_counts, load_labels
from acras_v2.research.runs import _pick
from acras_v2.models.training import fold_days, load_split

OUT = DATA / "false_alarm_audio"
RATE_PER_DAY, AROUND_S, LONGEST_S = 5.0, 20, 120
NAMES = {"ACRAS1-8": "Sauverny", "ACRAS2-8": "Tannay"}


def _rate(c) -> np.ndarray:
    return c.false_alarms.sum(axis=(0, 1)) / c.station_days.sum()


def fold_alarms(args: tuple[str, int]) -> pd.DataFrame:
    from mix_and_smooth import mixed, smoothed

    runs, fold = args
    labels, passages = load_labels(fold_days(load_split(), fold)[1])
    d = smoothed(mixed(runs.split("+"), fold), 30)
    c = day_counts(d, labels, passages)
    threshold = c.thresholds[_pick(_rate(c)[None], RATE_PER_DAY)[0]]
    fr = _join(d, labels, TOLERANCE_S)
    start, end = _alarms((fr.prob >= threshold) & fr.clear, fr.key, COMMON)
    near = labels.set_index(["station", "t"])
    rows = []
    for a, b in zip(start, end, strict=True):
        station, t0, t1 = fr.stations[fr.code[a]], int(fr.t[a]), int(fr.t[b])
        around = near.loc[(station, t0 - AROUND_S) : (station, t1 + AROUND_S)]
        p = float(fr.prob[a : b + 1].max())
        row = {"station": station, "start_t": t0, "end_t": t1, "fold": fold, "probability": p}
        for kind in ("jet", "heli", "any"):
            row[f"{kind}_km"] = round(float(around[f"{kind}_dist_m"].min()) / 1000, 1)
        # at which rate does this alarm still ring? comparable between folds, unlike the raw probability
        row["rate"] = float(_rate(c)[np.searchsorted(c.thresholds, p, side="right") - 1])
        rows.append(row)
    return pd.DataFrame(rows)


def make_list(runs: str) -> None:
    with ProcessPoolExecutor(5) as pool:
        t = pd.concat(list(pool.map(fold_alarms, [(runs, k) for k in range(5)])), ignore_index=True)
    t = t.sort_values(["station", "rate"], ignore_index=True)
    t["number"] = t.groupby("station").cumcount() + 1
    local = [datetime.fromtimestamp(x, UTC).astimezone(ZoneInfo("Europe/Zurich")) for x in t["start_t"]]
    t["local_time"] = [x.strftime("%Y-%m-%d %H:%M:%S") for x in local]
    t["file"] = [f"{s}/{n:03d}_{x:%Y-%m-%d_%Hh%Mm%S}.wav"
                 for s, n, x in zip(t["station"].map(NAMES), t["number"], local, strict=True)]  # fmt: skip
    t["also_at_1_per_day"] = t["rate"] <= 1
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "list.csv", index=False)
    (OUT / "model.txt").write_text(runs, encoding="utf-8")
    print(t.groupby("station")["also_at_1_per_day"].agg(["size", "sum"]))


def listenable(body: bytes) -> bytes:
    """WAV of one microphone, 50 to 800 Hz, at a comfortable and constant loudness, 16 kHz so that any player reads it."""
    from scipy.signal import butter, resample_poly, sosfiltfilt

    with wave.open(io.BytesIO(body)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels())[:, 0].astype(float)
        rate = w.getframerate()
    x = sosfiltfilt(butter(4, 50, "high", fs=rate, output="sos"), x - x.mean())
    x = resample_poly(x, 16_000 // rate, 1)
    x = np.clip(x / max(np.percentile(np.abs(x), 99.5), 1e-9) * 0.7, -1, 1)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16_000)
        w.writeframes((x * 32_767).astype("<i2").tobytes())
    return out.getvalue()


def sound() -> None:
    from acras_v2.api import AcrasClient, ApiError

    def iso(t):
        return datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    t = pd.read_csv(OUT / "list.csv")
    with AcrasClient(shared_pacer=DATA / "logs" / "api_pacer", max_retries=3) as client:
        client._http.headers["Accept"] = "audio/wav"
        for i, q in enumerate(t.sort_values("rate").itertuples()):  # the surest first, at both stations
            f = OUT / q.file
            if f.exists():
                continue
            a = q.start_t - AROUND_S
            window = {"from": iso(a), "to": iso(min(q.end_t + AROUND_S, a + LONGEST_S)), "stationName": q.station}
            try:
                body = listenable(client.get("/api/sonic-raw-signal/historic", window))
            except (ApiError, wave.Error, ValueError) as exc:
                print(q.file, "no sound:", str(exc)[:80])
                continue
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(body)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(t)}, {client.bytes_received / 1e6:.0f} MB", flush=True)
                page(t)
    page(t)


def page(t: pd.DataFrame) -> None:
    def km(x):
        return "aucun" if pd.isna(x) else f"{x:.1f} km"

    parts = []
    for station, rows in t.groupby("station"):
        body = "".join(
            f"<tr{' class=sure' if q.also_at_1_per_day else ''}><td>{q.number}<td>{html.escape(q.local_time)}"
            f"<td>{q.end_t - q.start_t + 1} s<td>{km(q.jet_km)}<td>{km(q.heli_km)}<td>{km(q.any_km)}"
            f"<td><audio controls preload=none src='{html.escape(q.file)}'></audio>"
            for q in rows.itertuples() if (OUT / q.file).exists()
        )  # fmt: skip
        parts.append(f"<h2>{NAMES[station]}</h2><table><tr><th>N°<th>Heure suisse<th>Durée<th>Jet<th>Hélico"
                     f"<th>Avion le plus proche<th>Écouter (l'alarme commence à 20 s)</tr>{body}</table>")  # fmt: skip
    (OUT / "index.html").write_text(
        "<!doctype html><html lang=fr><meta charset=utf-8><title>Fausses alarmes</title><style>"
        "body{font:16px system-ui;margin:2rem auto;max-width:70rem;padding:0 1rem}table{border-collapse:collapse;width:100%}"
        "td,th{text-align:left;padding:.35rem .6rem;border-bottom:1px solid #ddd}.sure{background:#fff3d6}"
        "audio{height:2rem;width:20rem}</style><h1>Fausses alarmes, de la plus sûre à la moins sûre</h1>"
        "<p>Fond jaune : elles sonnent encore au réglage de 1 fausse alarme par jour. Mets un casque : le son s'arrête à "
        "800 Hz. Distances : avions connus, à leur point le plus proche pendant l'extrait.</p>" + "".join(parts),
        encoding="utf-8",
    )


if __name__ == "__main__":
    make_list(sys.argv[2]) if sys.argv[1] == "list" else sound()
