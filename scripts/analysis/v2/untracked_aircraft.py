"""How many false alarms are real aircraft that the flight data does not know? An estimate without listening.

    uv run python scripts/analysis/v2/untracked_aircraft.py          # after false_alarm_audio.py list <runs>

A machine on the ground is heard by one station. An aircraft crosses the 3.8 km between them and often rings at both,
within a few minutes. So: how often does the other station also ring within 3 min
  a  of a false alarm;
  b  of a detected real passage (what an aircraft does);
  c  of a false alarm moved by 20 to 60 min (what chance does)?
If a share s of the false alarms are aircraft, a = s * b + (1 - s) * c. The estimate assumes that unknown aircraft ring at the
other station as often as known ones; the interval draws the days again. For a, the alarm of the other station must be a
false alarm too, so that no known aircraft explains both. Validation days only.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from false_alarm_audio import OUT, _rate
from mix_and_smooth import mixed, smoothed

from acras_v2.evaluation import COMMON, TOLERANCE_S, _alarms, _join, day_counts, load_labels
from acras_v2.research.runs import _pick
from acras_v2.models.training import fold_days, load_split

WITHIN_S, RATES = 180, (1.0, 2.0, 5.0)


def one(args: tuple[str, int]) -> pd.DataFrame:
    runs, fold = args
    labels, passages = load_labels(fold_days(load_split(), fold)[1])
    d = smoothed(mixed(runs.split("+"), fold), 30)
    c = day_counts(d, labels, passages)
    fr = _join(d, labels, TOLERANCE_S)
    rng, out = np.random.default_rng(fold), []
    for rate in RATES:
        threshold = c.thresholds[_pick(_rate(c)[None], rate)[0]]
        every = _alarms(fr.prob >= threshold, fr.key, COMMON)
        false = _alarms((fr.prob >= threshold) & fr.clear, fr.key, COMMON)
        at = {kind: {s: (fr.t[a[fr.code[a] == s]], fr.t[b[fr.code[a] == s]]) for s in (0, 1)}
              for kind, (a, b) in (("every", every), ("false", false))}  # fmt: skip

        def rings(kind: str, station: int, start: np.ndarray, end: np.ndarray) -> np.ndarray:
            s, e = at[kind][1 - station]
            return np.array([bool(((s <= y + WITHIN_S) & (e >= x - WITHIN_S)).any()) for x, y in zip(start, end, strict=True)])

        for s in (0, 1):
            start, end = at["false"][s]
            day = start // 86_400
            out += [pd.DataFrame({"what": "false", "day": day, "both": rings("false", s, start, end)})]
            for _ in range(10):
                move = rng.choice([-1, 1]) * rng.integers(1200, 3600)
                out += [pd.DataFrame({"what": "chance", "day": day, "both": rings("false", s, start + move, end + move)})]
            p = passages[passages["station"] == fr.stations[s]]
            a, b = at["every"][s]
            found = p[[bool(((a <= y + 10) & (b >= x - 10)).any()) for x, y in zip(p["start_t"], p["end_t"], strict=True)]]
            out += [pd.DataFrame({"what": found["engine"].to_numpy(), "day": found["start_t"].to_numpy() // 86_400,
                                  "both": rings("every", s, found["start_t"].to_numpy(), found["end_t"].to_numpy())})]  # fmt: skip
            for part in out[-12:]:
                part["rate"] = part.get("rate", rate)
    return pd.concat(out, ignore_index=True)


def share(t: pd.DataFrame, like: list[str]) -> float:
    a, c = (t.loc[t["what"] == k, "both"].mean() for k in ("false", "chance"))
    return (a - c) / (t.loc[t["what"].isin(like), "both"].mean() - c)


def main() -> None:
    runs = sys.argv[1] if len(sys.argv) > 1 else (OUT / "model.txt").read_text(encoding="utf-8")
    with ProcessPoolExecutor(5) as pool:
        t = pd.concat(list(pool.map(one, [(runs, k) for k in range(5)])), ignore_index=True)
    rng = np.random.default_rng(0)
    for rate, r in t.groupby("rate"):
        print(f"\nat {rate:g} per station-day:", {k: (round(v["both"].mean(), 3), len(v)) for k, v in r.groupby("what")})
        days = r["day"].unique()
        groups = dict(list(r.groupby("day")))
        for name, like in (("as all aircraft", ["piston", "turboprop"]), ("as pistons", ["piston"])):
            draws = [share(pd.concat([groups[d] for d in rng.choice(days, len(days))]), like) for _ in range(300)]
            low, high = np.nanpercentile(draws, [2.5, 97.5])
            print(f"  share of the false alarms that are aircraft, ringing at the other station {name}: "
                  f"{share(r, like):.0%} ({low:.0%} to {high:.0%})")  # fmt: skip


if __name__ == "__main__":
    main()
