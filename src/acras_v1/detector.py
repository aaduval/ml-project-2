"""Detector: a trained model bundle, per-second scoring of sound, and the `predict` entry point."""

import dataclasses
import json
import logging
import pkgutil
import shutil
import subprocess
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from acras_v1.background import (
    NoiseMap,
    load_noise_map,
    preprocess,
    save_noise_map,
    sweep_mask,
)
from acras_v1.config import CFG, FLAG_FIELDS, Config, season_of
from acras_v1.dataset import fill_noise_density, sliding_windows
from acras_v1.evaluate import ScoredSegment
from acras_v1.models import WindowModel
from acras_v1.models.baseline import BaselineModel, EnergyModel
from acras_v1.models.platt import apply_platt
from acras_v1.sound import SoundBlock, parse_sonic_payload

log = logging.getLogger(__name__)

SCORING_FIELDS: tuple[str, ...] = (
    "window_s", "hum_window_s", "hum_step_s", "hum_min_history_s", "lf_band_hz", "lf_bin_hz",
    "vlf_bin_hz", "elev_cutoff_deg", "sweep_window_s", "sweep_min_deg_s", "sweep_max_deg_s",
    "sweep_resid_deg", "sweep_min_peak", "noise_density_max", "use_noise_density",
)
_LAYOUT_FIELDS = ("lf_band_hz", "lf_bin_hz", "vlf_bin_hz")
_META_FILE = "meta.json"
_MODEL_DIR = "model"
_MAPS_DIR = "noise_maps"


_TORCH_KINDS = {"cnn": "acras_v1.models.cnn:CnnModel", "crnn": "acras_v1.models.crnn:CrnnModel"}


class _ModelTypes(dict[str, type]):
    """Model kind -> class; the torch kinds are imported on first use, so torch loads only when
    needed."""

    def __missing__(self, kind: str) -> type:
        if kind not in _TORCH_KINDS:
            raise KeyError(f"unknown model kind {kind!r}")
        cls = pkgutil.resolve_name(_TORCH_KINDS[kind])
        self[kind] = cls
        return cls


MODEL_TYPES: dict[str, type] = _ModelTypes(baseline=BaselineModel, energy=EnergyModel)
# Every built-in kind; iterating MODEL_TYPES misses a torch kind until something has looked it up.
BUILTIN_KINDS: tuple[str, ...] = ("baseline", "energy", "cnn", "crnn")


@dataclass(frozen=True)
class ModelBundle:
    """A trained model with everything scoring needs: its noise maps, threshold and settings."""

    model: WindowModel
    kind: str  # key of MODEL_TYPES
    noise_maps: dict[tuple[str, str], NoiseMap]  # (station, season) -> map
    threshold: float
    config: dict[str, Any]  # scoring_config of the training Config
    provenance: dict[str, Any]
    calibration: tuple[float, float] | None = None  # Platt (a, b) for `predict` only (R51)


def scoring_config(cfg: Config) -> dict[str, Any]:
    """The SCORING_FIELDS of cfg, JSON-ready (tuples as lists)."""
    values = {k: getattr(cfg, k) for k in SCORING_FIELDS}
    return {k: list(v) if isinstance(v, tuple) else v for k, v in values.items()}


def bundle_config(b: ModelBundle) -> Config:
    """CFG with the bundle's scoring settings (JSON lists turned back into tuples)."""
    return dataclasses.replace(
        CFG, **{k: tuple(v) if isinstance(v, list) else v for k, v in b.config.items()}
    )


def _git(*args: str) -> str | None:
    """Stdout of `git args` run in the package directory; None when git is unavailable or fails."""
    try:
        out = subprocess.run(
            ["git", *args], cwd=Path(__file__).parent, capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout


def _git_sha() -> str:
    out = _git("rev-parse", "HEAD")
    return "unknown" if out is None else out.strip()


def _git_dirty() -> bool | None:
    out = _git("status", "--porcelain", "--untracked-files=no")
    return None if out is None else bool(out.strip())


def make_provenance(
    cfg: Config, train_groups: list[int], threshold_groups: list[int], delta_s: dict[str, float]
) -> dict[str, Any]:
    """What a bundle was trained from: code version, data split, calibration, seed, libraries."""
    return {
        "git_sha": _git_sha(),
        "git_dirty": _git_dirty(),
        "delta_s": dict(delta_s),
        "train_groups": list(train_groups),
        "threshold_groups": list(threshold_groups),
        "seed": cfg.seed,
        **{f: getattr(cfg, f) for f in FLAG_FIELDS if f != "use_noise_density"},
        "sklearn_version": metadata.version("scikit-learn"),
        "torch_version": metadata.version("torch"),  # without importing torch
    }


def save_bundle(b: ModelBundle, path: Path) -> None:
    """Write `model/`, `noise_maps/{station}_{season}.npz` and `meta.json` (last) into a sibling
    directory, then replace `path` with it: the saved bundle holds exactly its own files.
    """
    if path.exists() and not (path / _META_FILE).is_file():
        raise ValueError(f"{path} exists and is not a model bundle; refusing to replace it")
    old = path.with_name(f".{path.name}.old")
    if not path.exists() and (old / _META_FILE).is_file():
        log.warning("restoring %s from %s: an earlier save failed to roll back", path, old)
        old.rename(path)  # the last good bundle; never delete it
    tmp = path.with_name(f".{path.name}.saving")
    if tmp.exists():  # left by a save that died
        shutil.rmtree(tmp)
    maps_dir = tmp / _MAPS_DIR
    maps_dir.mkdir(parents=True)
    b.model.save(tmp / _MODEL_DIR)
    for (station, season), nm in b.noise_maps.items():
        save_noise_map(nm, maps_dir / f"{station}_{season}.npz")
    cal = b.calibration
    shown = None if cal is None else float(apply_platt(np.array([b.threshold]), cal)[0])
    meta = {"kind": b.kind, "threshold": b.threshold, "config": b.config,
            "provenance": b.provenance, "calibration": None if cal is None else list(cal),
            "threshold_calibrated": shown}  # display only: events always use the raw threshold
    (tmp / _META_FILE).write_text(json.dumps(meta, indent=2))
    if old.exists():  # left by a save that died
        shutil.rmtree(old)
    had_old = path.exists()
    if had_old:
        path.rename(old)
    try:
        tmp.rename(path)
    except OSError:
        if had_old:
            _restore(old, path)  # never leave `path` missing
        raise
    _remove_old(old)
    log.info("wrote %s bundle to %s", b.kind, path)


def _restore(old: Path, path: Path) -> None:
    """Move the replaced bundle back; a failure is logged so the original error still surfaces."""
    try:
        old.rename(path)
    except OSError as exc:
        log.error("could not restore %s to %s: %s", old, path, exc)


def _remove_old(old: Path) -> None:
    try:
        shutil.rmtree(old)
    except OSError as exc:
        log.warning("could not remove the replaced bundle %s: %s", old, exc)


def _check_config(config: dict[str, Any]) -> None:
    """Reject keys scoring does not know, and a spectrum layout other than CFG's."""
    if unknown := sorted(set(config) - set(SCORING_FIELDS)):
        raise ValueError(f"bundle config has unknown keys {unknown}")
    if missing := [k for k in SCORING_FIELDS if k not in config]:
        log.warning("bundle config lacks %s; scoring uses the current CFG values", missing)
    # features.py and EnergyModel fix their spectrum columns from CFG at import time
    here = scoring_config(CFG)
    for k in _LAYOUT_FIELDS:
        if k in config and config[k] != here[k]:
            raise ValueError(
                f"bundle {k}={config[k]!r} differs from CFG's {here[k]!r}; "
                "the spectrum columns would not line up"
            )


def load_bundle(path: Path) -> ModelBundle:
    meta = json.loads((path / _META_FILE).read_text())
    _check_config(meta["config"])
    model = MODEL_TYPES[meta["kind"]].load(path / _MODEL_DIR)
    maps = [load_noise_map(p) for p in sorted((path / _MAPS_DIR).glob("*.npz"))]
    cal = meta.get("calibration")  # absent from bundles saved before calibration existed
    return ModelBundle(
        model, meta["kind"], {(nm.station, nm.season): nm for nm in maps},
        float(meta["threshold"]), meta["config"], meta["provenance"],
        None if cal is None else (float(cal[0]), float(cal[1])),
    )


def score_sound(b: ModelBundle, block: SoundBlock, chunk_s: int = 3600) -> ScoredSegment:
    """P(propeller) for every second of `block` (NaN where its window is not valid).

    Windows are cut exactly as `build_dataset` cuts training windows: `sliding_windows` returns
    them in the float16 storage dtype. `nd` is filled with the bundle's noise maps only when the
    bundle's `use_noise_density` site option is on; otherwise it stays zero, as `load_windows`
    returns it. Task 18's cv.py must fill training `nd` under the same flag.

    Preprocessing (hum removal, direction arrays) runs over the whole block before the ends are
    scored `chunk_s` at a time, so chunking bounds only the window memory: score long stretches
    one station-day at a time, each with a `hum_window_s` lead-in.
    """
    cfg = bundle_config(b)
    f = preprocess(block, cfg)
    scores = np.full(len(f.t), np.nan, dtype=np.float32)
    for lo in range(0, len(f.t), chunk_s):
        ends = f.t[lo : lo + chunk_s]
        x, ok = sliding_windows(f, ends, cfg.window_s)
        rows = np.flatnonzero(ok)
        if len(rows):
            x = x.take(rows)
            if cfg.use_noise_density:
                x = fill_noise_density(x, block.station, ends[rows], b.noise_maps)
            scores[lo + rows] = b.model.predict_proba(x)
    # ponytail: one map per block, by its first second; split blocks that cross a season change
    nm = b.noise_maps.get((block.station, season_of(int(f.t[0])))) if len(f.t) else None
    return ScoredSegment(block.station, f.t, scores, sweep_mask(f, nm, cfg))


def predict(
    sonic_records: dict | list[dict], station: str, model_dir: Path | None = None
) -> pd.Series:
    """P(propeller) per input second of `station`; NaN where the second cannot be scored.

    The scores go through the bundle's Platt calibration when it has one (0.7 reads as about
    70 %), else they are the model's raw scores; `score_sound` and every evaluation stay raw.

    `sonic_records`: a historic sound payload or /last record(s). A second is scored once
    hum_min_history_s earlier seconds and its whole window are present, so pass enough history.
    Index: UTC DatetimeIndex of the input seconds. `model_dir` defaults to `models/final`.
    The whole payload is preprocessed at once (see `score_sound`): for long stretches, call
    once per station-day, each with a `hum_window_s` lead-in.
    """
    if station not in CFG.stations:
        raise ValueError(f"unknown station {station!r}; expected one of {sorted(CFG.stations)}")
    b = load_bundle(model_dir if model_dir is not None else CFG.models_dir() / "final")
    seg = score_sound(b, parse_sonic_payload(sonic_records, station))
    scores = seg.scores if b.calibration is None else apply_platt(seg.scores, b.calibration)
    return pd.Series(scores, index=pd.to_datetime(seg.ts, unit="s", utc=True), name=station)
