"""Two stations that listen together: what the other one hears is added to the output of a station, second by second.

    d = smoothed(pd.DataFrame({"station", "t", "x"}))      # x: log-odds, then their mean over the last 30 s
    x = add_other_station(d["x"], at_other_station(d), Sum(weight=0.8, floor=-2, top=4))

The stations are 3.8 km apart and each one covers 5 km, so most aircraft cross both zones, often at the same time, while
a train or a machine is heard by one of them only. No training and no label: four numbers, chosen on validation folds.
The output no longer says "this station hears a propeller" but "there is one in its zone".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SPAN_S = 30


@dataclass(frozen=True)
class Sum:
    """x = a + weight * (b between floor and top, minus floor), where b is the log-odds of the other station. gate: the
    other station counts only when a is above it (-inf: always)."""

    weight: float = 0.0
    floor: float = -2.0
    top: float = np.inf
    gate: float = -np.inf


def smoothed(d: pd.DataFrame, span: int = SPAN_S) -> pd.DataFrame:
    """Mean of x over the last `span` seconds that follow each other, shorter after a break. Sorted by station, t."""
    d = d.sort_values(["station", "t"], ignore_index=True)
    stretch = ((d["t"].diff() != 1) | (d["station"] != d["station"].shift())).cumsum()
    return d.assign(x=d.groupby(stretch)["x"].rolling(span, min_periods=1).mean().to_numpy())


def at_other_station(d: pd.DataFrame) -> np.ndarray:
    """For each row of d (two stations at most), x at the other station at the same second; NaN when it has no sound."""
    names = sorted(d["station"].unique())
    if len(names) > 2:
        raise ValueError(f"two stations at most: {names}")
    other = dict(zip(names, names[::-1], strict=True)) if len(names) == 2 else {}
    x = d.set_index(["station", "t"])["x"]
    key = pd.MultiIndex.from_arrays([d["station"].map(other), d["t"]])
    return x.reindex(key).to_numpy()


def add_other_station(a: np.ndarray, b: np.ndarray, rule: Sum) -> np.ndarray:
    """The output of a station (a) with what the other one hears (b, NaN where it has no sound)."""
    a = np.asarray(a, float)
    heard = np.nan_to_num(np.clip(b, rule.floor, rule.top) - rule.floor)
    return a + rule.weight * heard * (a >= rule.gate)
