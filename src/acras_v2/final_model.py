"""The final model: four networks averaged, then a mean over the past 30 s (report/3_all_experiments.md,
entry 47).

    uv run python -m acras_v2.cli detect ACRAS1-8/2025-11-21 --out detections.parquet

    model = FinalModel.load()                                           # artifacts/models/v2_final_model
    detections = model.detections([("ACRAS1-8", "2025-11-21")])         # station, t, probability

The rule, in this order: the log-odds of each run at every second, their mean over the runs, the mean over the last
PAST_S seconds that follow each other, and back to a probability. scripts/analysis/v2/mix_and_smooth.py scores it.

Which networks answer. Each run has five networks, one per fold, and none was trained on all the days.
- Validation day: the networks of its fold, which did not train on it. This is what was scored (0.910).
- Any other day: the mean of the log-odds of the five folds. This is a choice that has NOT been scored: every validation
  day is in the training days of four of the five networks, so no day is left to measure it.
- Test day: refused. They were scored once (final_test.py), each fold on its own, and are used up.

The probability has the order of the detections, which is all the score uses. It is too high as a chance of a propeller
(calibration.py says why), and no correction was fitted on this average.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from acras_v2.config import CONFIGS, ROOT
from acras_v2.models import cnn, tcn
from acras_v2.models.second_stage import KEYS, log_odds
from acras_v2.models.training import extra_days_of, fold_days, load_split
from acras_v2.packs import PACKS, pack_path
from acras_v2.research.runs import load_config
from acras_v2.wide import WIDE

log = logging.getLogger(__name__)

BUNDLE = ROOT / "artifacts" / "models" / "v2_final_model"
RUNS = ("tcn_big64", "tcn_big64_seed1", "cnn_recipe64_maps", "cnn_recipe64_maps_seed1")
FOLDS = tuple(range(5))
PAST_S = 30  # 10 and 60 s are worse (experiment 14)
FAMILIES = {"cnn": cnn, "tcn": tcn}


def averaged(detections: list[pd.DataFrame]) -> pd.DataFrame:
    """Mean of the log-odds of several detections tables, on the seconds that all of them scored: station, t, x."""
    out = detections[0][KEYS].copy()
    for i, d in enumerate(detections):
        out = out.merge(d.assign(**{f"x{i}": log_odds(d["probability"].to_numpy())})[[*KEYS, f"x{i}"]])
    return out[KEYS].assign(x=out[[f"x{i}" for i in range(len(detections))]].mean(axis=1))


def smoothed(d: pd.DataFrame, span: int = PAST_S) -> pd.DataFrame:
    """Probability from the mean of the log-odds x over the last `span` seconds that follow each other; shorter after a
    break. span = 0: as it is."""
    if span:
        d = d.sort_values(KEYS, ignore_index=True)
        stretch = ((d["t"].diff() != 1) | (d["station"] != d["station"].shift())).cumsum()
        x = d.groupby(stretch)["x"].rolling(span, min_periods=1).mean().to_numpy()
        d = d.assign(x=x)
    return d.assign(probability=1 / (1 + np.exp(-d["x"])))[[*KEYS, "probability"]]


@dataclass(frozen=True)
class Member:
    """One run of the average: its config, its settings and its five networks, in the order of the folds."""

    config: dict
    settings: dict
    networks: list

    @property
    def family(self) -> ModuleType:
        return FAMILIES[self.config["model"]]

    @classmethod
    def load(cls, folder: Path, device: str) -> Member:
        import torch

        config = load_config(folder / f"{folder.name}.toml")
        family = FAMILIES[config["model"]]
        # a run trained before a setting existed does not name it: its default is how the run was trained
        settings = family.DEFAULTS | cnn.read_meta(folder)["settings"]
        networks = []
        for k in FOLDS:
            net = family.model_of(settings).to(device)
            net.load_state_dict(torch.load(folder / f"fold{k}.pt", map_location=device, weights_only=True))
            networks.append(net.eval())
        return cls(config, settings, networks)


@dataclass(frozen=True)
class FinalModel:
    members: list[Member]
    device: str = "cpu"

    @classmethod
    def load(cls, folder: Path = BUNDLE, device: str = "cpu") -> FinalModel:
        return cls([Member.load(folder / name, device) for name in RUNS], device)

    def detections(
        self,
        station_days: Iterable[tuple[str, str]],
        packs: Path = PACKS,
        wide: Path = WIDE,
        open_test_days: bool = False,
    ) -> pd.DataFrame:
        """Detections table (station, t, probability) of the station-days: one row per second whose last 30 s are
        complete. Reads the packs and the wide blocks `log` and `dir` of each day, and of the day before when it has a
        pack, for the context of the first seconds. The 30 s mean uses the asked days only: it starts again at midnight
        when the day before is not asked for, or is answered by other networks."""
        asked = sorted({(station, str(day)) for station, day in station_days})
        closed = _test_days() if not open_test_days else set()
        refused = sorted({day for _, day in asked} & closed)
        if refused:
            raise ValueError(f"the test days are used up, they were scored once: {', '.join(refused)}")
        missing = [f"{station} {day}" for station, day in asked if not pack_path(station, day, packs).exists()]
        if missing:
            raise FileNotFoundError(f"no pack in {packs} for: {', '.join(missing)}")
        split = load_split()
        fold_of = {day: k for k in FOLDS for day in fold_days(split, k)[1]}
        self._warn_if_learned({day for _, day in asked} - set(fold_of), split, packs)
        answers: dict[tuple[int, ...], list[pd.DataFrame]] = {}
        for station, day in asked:
            folds = (fold_of[day],) if day in fold_of else FOLDS
            answers.setdefault(folds, []).append(self._average(station, day, folds, packs, wide, closed))
        parts = [smoothed(pd.concat(days)) for days in answers.values()]
        return pd.concat(parts).sort_values(KEYS, ignore_index=True)

    def _average(
        self, station: str, day: str, folds: tuple[int, ...], packs: Path, wide: Path, closed: set[str]
    ) -> pd.DataFrame:
        """Mean log-odds of one station-day over the runs and the given folds, before the 30 s mean."""
        before = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
        days = [day] if before in closed else [before, day]
        inputs = tuple(dict.fromkeys(block for m in self.members for block in cnn.inputs_of(m.settings)))
        store = cnn.Store([(station, d) for d in days], self.device, packs, inputs, wide)
        found = []
        for m in self.members:
            store.set_window(m.settings["window"])
            found += [m.family.detections(m.networks[k], store, [day], self.device, m.settings) for k in folds]
        return averaged(found)

    def _warn_if_learned(self, days: set[str], split: dict, packs: Path) -> None:
        """Says when a day that is not a validation day was a training day: its detections flatter the model. The list
        of the extra training days is in the packs folder."""
        path = packs / cnn.EXTRA_DAYS_FILE
        if not days or not path.exists():
            return
        extra = extra_days_of(self.members[0].config, json.loads(path.read_text(encoding="utf-8")))
        learned = sorted(days & {d for k in FOLDS for d in fold_days(split, k, extra)[0]})
        if learned:
            log.warning("the networks were trained on %s: they look better there than on a new day", ", ".join(learned))


def _test_days() -> set[str]:
    return set(json.loads((CONFIGS / "test_days.json").read_text(encoding="utf-8"))["test"])
