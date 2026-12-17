"""Experiment 2: a basic CNN on the 5 Hz spectrogram (report/2_what_worked_what_failed.md).
It trains on Kuma; the laptop scores it.

    uv run python -m acras_v2.cli cnn cnn     # GPU node, through Slurm
    uv run python -m acras_v2.cli score cnn               # laptop, after copying back

Input of second t: the last 30 s of the packs (packs.py), 30 × 152 bands and 30 × 3 direction numbers.
Network: 4 blocks [3×3 convolution, batch normalization, ReLU, 2×2 max pooling] with 16, 32, 64 and 64 channels, which
take the image from 30 × 152 to 1 × 9. The 64 × 9 numbers (where in frequency, coarsely) and the 90 direction numbers go
through a dense layer of 64, then one output: the log-odds of a propeller. About 100,000 weights.
Training: binary cross-entropy, Adam, learning rate 0.001, batches of 256, a fixed number of passes. Each pass draws a
new random fifth of the positive seconds, with 3 negatives for each (training.draw: the rules LightGBM uses). No early
stopping: it would choose with the validation days. Settings are reasoned, not tuned (experiment 11).
For each fold: the detections of its validation days (fold<k>.parquet) and the weights (fold<k>.pt) are saved.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v2.config import ROOT
from acras_v2.dataset import STATION_NAMES
from acras_v2.models.augment import DEFAULTS as HARDER
from acras_v2.models.augment import augment, changes
from acras_v2.models.side_tasks import N_SIDE, side_loss, side_targets
from acras_v2.models.training import (
    DIRECTION_SCALE,
    Fitter,
    closeness_weights,
    draw,
    extra_days_of,
    fold_days,
    load_split,
    loud_flags,
    positive_weights,
)
from acras_v2.packs import N_DIRECTION, PACKS, pack_path
from acras_v2.research.runs import RUNS_DATA
from acras_v2.schema import NEGATIVE, POSITIVE
from acras_v2.tonal import harmonic_stack
from acras_v2.wide import AIR_STEP_M, BINS, CENTRE, STEP_DB, WIDE, wide_path

log = logging.getLogger(__name__)

WINDOW_S = 30
N_BANDS = 152
EXTRA_DAYS_FILE = "extra_days.json"  # in the packs folder: the extra training days (extra_build.extra_training_days)
PASSAGES_FILE = "passages.parquet"  # in the packs folder: every passage and its visible signs (signs.build_signs)
DEFAULTS = {"epochs": 8, "batch": 256, "lr": 1e-3, "channels": [16, 32, 64, 64], "hidden": 64, "pos_every": 5,
            "neg_per_pos": 3.0, "window": WINDOW_S, "frequency": "keep", "direction": True, "drop_faint": False,
            "piston_weight": 1.0, "inputs": ["z", "d"], "vlf_hide": 0.15, "time": "keep",
            "network": "small", "decay": False, "average": 0.0, "leaky_head": False,
            "closest_km": 0.0, "side": 0.0, "harmonics": []} | HARDER  # fmt: skip
# window: seconds of input (experiment 7); frequency: "keep" flattens the frequency position, "mean" averages over it
# (experiment 5); direction: False leaves the 3 direction series out (experiment 6). drop_faint: passages without any
# visible sign are not trained on; piston_weight: weight of their seconds in the loss (training.positive_weights).
# inputs: blocks the network sees. One spectrogram, "z" (5 Hz bands), "log" or "lf1" (1 Hz bins); then any of "d"
# (3 direction series), "dir" (full direction maps), "vlf". vlf_hide: share of the training windows whose VLF is
# hidden, so that the network also works on hours without VLF. time: after the convolutions, "keep" all the time
# steps of about 16 s side by side, or "pool" them into the last step (now) and the maximum over the steps (what was
# heard in the window). network: "small" (this file), or "first" (first_net.py: needs the inputs z, vlf and dir; the
# other settings of the network do not apply). decay, average: steadier training (training.Fitter).
# leaky_head: the units of the dense layer keep a slope of 0.1 when they are off. With plain ReLU the clearest windows
# can switch all of them off and then share one output (8,979 seconds of a fold of cnn_window60).
# closest_km: the positive seconds count less when the aircraft is further than at its closest approach, by a factor e
# for this many km (training.closeness_weights). side: weight of the side tasks (side_tasks.py).
# harmonics: multiples of each frequency shown beside it, on the log scale only (tonal.harmonic_stack): [2, 3, 4].
# mix, weaken_db, stretch, mask, shift_db: harder examples (augment.py).


class Store:
    """Every stored second of the given station-days, in (station, day, time) order so that a window can cross
    midnight. x: the input blocks, torch tensors on `device` (float16 for z and d, uint8 for the wide blocks); the
    other columns are numpy arrays."""

    def __init__(
        self,
        station_days: list[tuple[str, str]],
        device: str,
        folder: Path = PACKS,
        inputs: tuple[str, ...] = ("z", "d"),
        wide: Path = WIDE,
        ordinary: Path | None = None,
    ) -> None:
        """ordinary: folder of the ordinary hours (ordinary.py), read after the other hours of the same station-day."""
        import torch

        if ordinary and not any((ordinary / "packs").glob("*/*.npz")):
            raise FileNotFoundError(f"no ordinary hours in {ordinary}")
        sources = [(folder, wide)] + ([(ordinary / "packs", ordinary / "wide")] if ordinary else [])
        metas, n = [], 0
        for st, d in sorted(station_days, key=lambda x: (STATION_NAMES.index(x[0]), x[1])):
            for packs, fine in sources:
                p = pack_path(st, d, packs)
                if p.exists():
                    with np.load(p) as f:
                        h = len(f["hours"])
                    metas.append((st, d, p, fine, n, h))
                    n += h * 3600
        self.days = sorted({m[1] for m in metas})
        self.day_index = {d: i for i, d in enumerate(self.days)}
        width = {"z": N_BANDS, "d": N_DIRECTION} | BINS
        self.x = {
            k: torch.zeros((n, width[k]), dtype=torch.uint8 if k in BINS else torch.float16, device=device)
            for k in inputs
        }
        self.t = np.zeros(n, np.int64)
        self.station = np.zeros(n, np.int8)
        self.day = np.zeros(n, np.int32)
        self.label = np.zeros(n, np.int8)
        self.near = np.zeros(n, bool)
        self.level = np.zeros(n, np.float32)
        good = np.zeros(n, bool)
        for st, d, p, fine, a, h in metas:
            b = a + h * 3600
            with np.load(p) as f:
                for k, x in self.x.items():
                    block = np.load(wide_path(k, st, d, fine)) if k in BINS else f[k].reshape(-1, width[k])
                    if len(block) != b - a:
                        raise ValueError(f"{k} of {st} {d}: {len(block)} rows, the pack has {b - a}")
                    x[a:b] = torch.from_numpy(block).to(device)
                self.t[a:b] = int(f["t0"]) + (f["hours"].astype(np.int64)[:, None] * 3600 + np.arange(3600)).ravel()
                self.label[a:b] = f["label"].ravel()
                self.near[a:b] = f["near"].ravel()
                self.level[a:b] = f["level"].ravel()
                good[a:b] = f["usable"].ravel()
            self.station[a:b] = STATION_NAMES.index(st)
            self.day[a:b] = self.day_index[d]
        self.good, self.device = good, device
        self.set_window(WINDOW_S)
        log.info("store: %d station-days, %.1f M seconds, %.1f M complete windows, inputs %s", len(metas), n / 1e6,
                 self.complete.sum() / 1e6, ", ".join(inputs))  # fmt: skip

    def set_window(self, n_s: int) -> None:
        """The window ending at row r is complete: n_s usable rows of consecutive seconds of one station."""
        import torch

        c = np.concatenate([[0], np.cumsum(self.good)])
        r = np.arange(len(self.good))
        s = np.maximum(r - (n_s - 1), 0)
        self.complete = (
            (r >= n_s - 1)
            & ((c[r + 1] - c[s]) == n_s)
            & (self.t[r] - self.t[s] == n_s - 1)
            & (self.station[r] == self.station[s])
        )
        self.offsets = torch.arange(-(n_s - 1), 1, device=self.device)

    def in_days(self, days: list[str]) -> np.ndarray:
        return np.isin(self.day, [self.day_index[d] for d in days if d in self.day_index])

    def windows(self, rows):
        """Inputs of the windows ending at the given rows (a tensor on the device): block -> (B, seconds, bins)."""
        idx = rows[:, None] + self.offsets
        return {k: x[idx] if k in BINS else x[idx].float() for k, x in self.x.items()}


def turned_azimuth(az):
    """(B, seconds, 180) azimuth counts, each window turned so that its main direction sits at bin 90."""
    import torch

    mean = az.mean(dim=1)
    main = (mean + mean.roll(1, 1) + mean.roll(-1, 1)).argmax(dim=1)
    turn = (torch.arange(180, device=az.device)[None] + main[:, None] - 90) % 180
    return az.gather(2, turn[:, None].expand(-1, az.shape[1], -1))


def make_model(channels: list[int], hidden: int, window: int = WINDOW_S, frequency: str = "keep",
               inputs: tuple[str, ...] = ("z", "d"), vlf_hide: float = 0.0, time: str = "keep",
               leaky_head: bool = False, n_side: int = 0, harmonics: tuple[float, ...] = ()):  # fmt: skip
    """The network: one branch of convolutions per spectrogram or map, their outputs side by side, a dense layer, one
    output (log-odds). Its input is the dict of Store.windows.

    - log: 152 bands that grow by 2% (tonal.py), read by the same blocks as the 5 Hz bands.
    - lf1: a first layer reads the 1 Hz bins (9 Hz wide filters) and keeps the maximum of every 5 bins, then the same
      blocks as for the 5 Hz bands. The network learns how to go from 1 Hz to 5 Hz instead of averaging.
    - n_side: more outputs for the side tasks, given only when the forward pass is asked for them.
    - vlf: a smaller branch, and the share of the window that has a VLF. A missing second is 0, the background level.
    - dir: the azimuth map is turned so that the main direction of the window sits in the middle, and it wraps around;
      the elevation map has its own branch.
    """
    import torch
    from torch import nn

    if frequency not in ("keep", "mean") or time not in ("keep", "pool"):
        raise ValueError(f"unknown frequency or time setting: {frequency!r}, {time!r}")
    main = {"z", "lf1", "log", "log1"} & set(inputs)
    fine = next((k for k in ("lf1", "log1") if k in inputs), None)  # finer bins, joined by a first layer
    if len(main) != 1 or set(inputs) - main - {"d", "dir", "vlf"}:
        raise ValueError(f"inputs need one spectrogram (z, log, log1 or lf1) and only known blocks: {inputs}")
    if harmonics and "log" not in inputs:
        raise ValueError("harmonics need the log scale, where a multiple of a frequency is a fixed shift")

    class Wrap(nn.Module):
        """Pads the angle axis with its other end, so that 358° and 0° are neighbours."""

        def forward(self, x):
            return nn.functional.pad(x, (1, 1, 0, 0), mode="circular")

    def blocks(c_in: int, channels: list[int], bins: int, wrap: bool = False):
        layers, t, f = [], window, bins
        for c in channels:
            pt = 2 if t >= 2 else 1  # short windows stop pooling in time
            conv = [Wrap(), nn.Conv2d(c_in, c, 3, padding=(1, 0))] if wrap else [nn.Conv2d(c_in, c, 3, padding=1)]
            layers += [*conv, nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d((pt, 2))]
            c_in, t, f = c, t // pt, f // 2
        return nn.Sequential(*layers), c_in, t, f

    class SmallCnn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.window_s = window
            self.conv, c, t, f = blocks(channels[0] if fine else 1 + len(harmonics), channels, N_BANDS)
            n_in = c * (t if time == "keep" else 2) * (f if frequency == "keep" else 1)
            n_in += window * N_DIRECTION if "d" in inputs else 0
            if fine:
                c = channels[0]
                self.fine = nn.Sequential(
                    nn.Conv2d(1, c, (3, 9), padding=(1, 4)),
                    nn.BatchNorm2d(c),
                    nn.ReLU(),
                    nn.MaxPool2d((1, BINS[fine] // N_BANDS)),
                )
            if "vlf" in inputs:
                self.vlf, c, t, f = blocks(1, [8, 16, 32, 32], BINS["vlf"])
                n_in += c * t * f + 1
            if "dir" in inputs:
                self.azimuth, c, t, f = blocks(1, [8, 16, 32, 32], 180, wrap=True)
                n_in += c * t * f
                self.elevation, c, t, f = blocks(1, [8, 16, 32, 32], 45)
                n_in += c * t * f
            unit = nn.LeakyReLU(0.1) if leaky_head else nn.ReLU()
            self.head = nn.Sequential(nn.Linear(n_in, hidden), unit, nn.Linear(hidden, 1 + n_side))

        @staticmethod
        def level(x):
            """Wide bytes -> (dB above the background / 10, 0 where missing)."""
            return torch.where(x > 0, (x.float() - CENTRE) * (STEP_DB / 10), 0.0)

        def vlf_features(self, x):
            if self.training and vlf_hide > 0:
                x = x * (torch.rand(len(x), 1, 1, device=x.device) >= vlf_hide)
            there = x.any(dim=2).float().mean(dim=1, keepdim=True)
            return [self.vlf(self.level(x)[:, None]).flatten(1), there]

        def direction_features(self, x):
            x = x.float() / DIRECTION_SCALE
            az, el = turned_azimuth(x[:, :, :180]), x[:, :, 180:]
            return [self.azimuth(az[:, None]).flatten(1), self.elevation(el[:, None]).flatten(1)]

        def forward(self, x, side: bool = False):
            if fine:
                h = self.conv(self.fine(self.level(x[fine])[:, None]))
            else:
                h = self.conv(x["z"][:, None] if "z" in inputs else harmonic_stack(self.level(x["log"]), harmonics))
            h = h if time == "keep" else torch.cat([h[:, :, -1:], h.amax(dim=2, keepdim=True)], dim=2)
            parts = [(h if frequency == "keep" else h.mean(dim=3)).flatten(1)]
            if "d" in inputs:
                parts.append(x["d"].flatten(1))
            if "vlf" in inputs:
                parts += self.vlf_features(x["vlf"])
            if "dir" in inputs:
                parts += self.direction_features(x["dir"])
            out = self.head(torch.cat(parts, dim=1))
            return (out[:, 0], out[:, 1:]) if side else out[:, 0]

    return SmallCnn()


def inputs_of(s: dict) -> tuple[str, ...]:
    """The blocks of a run; `direction = false` (experiment 6) is the earlier way to leave the 3 series out."""
    return tuple(k for k in s["inputs"] if k != "d" or s.get("direction", True))


def blocks_of(s: dict) -> tuple[str, ...]:
    """The blocks the Store has to load: the inputs, and the distances of the aircraft when the training needs them."""
    return inputs_of(s) + (("air",) if s["closest_km"] > 0 or s["side"] > 0 else ())


def model_of(s: dict):
    if s["network"] == "first":
        from acras_v2.models.first_net import make_first_net

        return make_first_net()
    return make_model(s["channels"], s["hidden"], s["window"], s["frequency"], inputs_of(s), s["vlf_hide"], s["time"],
                      s["leaky_head"], N_SIDE * (s["side"] > 0), tuple(s["harmonics"]))  # fmt: skip


def training_pool(store: Store, train_days: list[str], s: dict, passages=None) -> tuple[np.ndarray, np.ndarray]:
    """Rows a model may train on (positive or negative, complete window, training day), and their weight in the loss."""
    pool = np.flatnonzero(store.complete & store.in_days(train_days) & np.isin(store.label, [POSITIVE, NEGATIVE]))
    weight = np.ones(len(pool), np.float32)
    if s["drop_faint"] or s["piston_weight"] != 1:
        pos = store.label[pool] == POSITIVE
        rows = pool[pos]
        weight[pos] = positive_weights(
            store.station[rows], store.t[rows], passages, s["drop_faint"], s["piston_weight"]
        )
        pool, weight = pool[weight > 0], weight[weight > 0]
    if s["closest_km"] > 0:
        km = store.x["air"][:, 0].cpu().numpy() * AIR_STEP_M / 1000
        stretch = np.cumsum(np.r_[True, (np.diff(store.t) != 1) | (np.diff(store.station) != 0)])
        weight = weight * closeness_weights(store.label == POSITIVE, km, stretch, s["closest_km"])[pool]
    return pool, weight


def train_fold(store: Store, train_days: list[str], s: dict, seed: int, device: str, passages=None):
    """One model trained on the training days of a fold. Returns the model and one summary per pass. passages: the table
    of signs.build_signs, needed when the settings treat some passages apart."""
    import torch

    if s["mix"] > 0 and s["side"] > 0:
        raise ValueError("a mix has no defined side targets: the second sound comes unchecked")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pool, weight = training_pool(store, train_days, s, passages)
    st, lab, near = store.station[pool], store.label[pool], store.near[pool]
    loud = loud_flags(st, lab, store.level[pool])
    model = model_of(s).to(device)
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")
    history = []
    for epoch in range(s["epochs"]):
        start = time.time()
        picked = draw(st, lab, near, None, rng, s["neg_per_pos"], pos_every=s["pos_every"], loud=loud)
        idx = np.concatenate(list(picked.values()))
        rng.shuffle(idx)
        rows = torch.from_numpy(pool[idx]).to(device)
        y = torch.from_numpy((lab[idx] == POSITIVE).astype(np.float32)).to(device)
        w = torch.from_numpy(weight[idx]).to(device)
        if epoch == 0:  # every pass has the same number of steps
            fitter = Fitter(model, s, s["epochs"] * -(-len(rows) // s["batch"]))
        model.train()
        total, extra = torch.zeros((), device=device), torch.zeros((), device=device)
        for b in range(0, len(rows), s["batch"]):
            x, target, weights = store.windows(rows[b : b + s["batch"]]), y[b : b + s["batch"]], w[b : b + s["batch"]]
            if changes(s):
                there = torch.ones(len(target), len(store.offsets), device=device)
                x = {k: v.float() for k, v in x.items()}
                x, _, target, weights = augment(x, there, target[:, None], weights[:, None], s)
                target, weights = target[:, 0], weights[:, 0]
            air = x.pop("air", None)
            out, sides = model(x, side=True) if s["side"] > 0 else (model(x), None)
            loss, more = (loss_fn(out, target) * weights).mean(), 0.0
            if sides is not None:  # the pool holds no don't-care second: every distance is known
                more = side_loss(sides, side_targets(air[:, -1].float())).mean()
                extra += more.detach() * len(target)
            fitter.step(loss + s["side"] * more)
            total += loss.detach() * len(target)
        history.append({"epoch": epoch, "seconds": len(idx), "positive": len(picked["positive"]),
                        "loss": float(total) / len(idx), "minutes": round((time.time() - start) / 60, 2),
                        **({"side_loss": float(extra) / len(idx)} if s["side"] > 0 else {})})  # fmt: skip
        log.info("pass %d: %d seconds, loss %.4f, %.1f min", epoch, len(idx), history[-1]["loss"],
                 history[-1]["minutes"])  # fmt: skip
    return fitter.result(), history, {"pool": len(pool), "pool_positive": int((lab == POSITIVE).sum())}


def detections(model, store: Store, days: list[str], device: str, s: dict, batch: int | None = None) -> pd.DataFrame:
    """A probability for every second of the days whose window is complete. The batch shrinks with longer windows and
    with the wide blocks (8,192 windows of 60 s, or of 30 s with the VLF, ran out of memory on a 24 GB slice); it does
    not change the result."""
    import torch

    batch = batch or max(1024, 8192 * WINDOW_S // len(store.offsets)) // (4 if set(store.x) & set(BINS) else 1)
    model.eval()
    rows = np.flatnonzero(store.complete & store.in_days(days))
    out = []
    with torch.no_grad():
        for b in range(0, len(rows), batch):
            x = store.windows(torch.from_numpy(rows[b : b + batch]).to(device))
            out.append(torch.sigmoid(model(x)).float().cpu().numpy())
    p = np.concatenate(out) if out else np.zeros(0, np.float32)
    return pd.DataFrame({"station": np.array(STATION_NAMES)[store.station[rows]], "t": store.t[rows],
                         "probability": p.astype(np.float32)})  # fmt: skip


def _meta_name(folds: list[int] | None) -> str:
    return "cnn_meta.json" if folds is None else f"cnn_meta_{'-'.join(map(str, folds))}.json"


def read_meta(run: Path) -> dict:
    """What run_cnn wrote about a run: in one file, or in one file per job when its folds were trained in separate jobs
    (their times are added)."""
    whole = run / _meta_name(None)
    files = [whole] if whole.exists() else sorted(run.glob("cnn_meta_*.json"))
    parts = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    folds = sorted((f for p in parts for f in p["folds"]), key=lambda f: f["fold"])
    if [f["fold"] for f in folds] != list(range(5)):
        raise ValueError(f"{run.name}: folds {[f['fold'] for f in folds]} instead of 0 to 4")
    return parts[0] | {"folds": folds, "seconds": sum(p["seconds"] for p in parts)}


def run_cnn(cfg: dict, folds: list[int] | None = None, packs: Path = PACKS, folder: Path = RUNS_DATA) -> dict:
    """Train and keep the detections of every fold. The laptop scores them (`score`). model = "cnn" (this file) or
    "tcn" (tcn.py): both offer DEFAULTS, model_of, train_fold and detections, on the same Store."""
    import torch

    from acras_v2.models import tcn

    device = "cuda" if torch.cuda.is_available() else "cpu"
    family = {"cnn": sys.modules[__name__], "tcn": tcn}[cfg["model"]]
    unknown = set(cfg.get("settings", {})) - set(family.DEFAULTS)
    if unknown:
        raise ValueError(f"{cfg['name']}: unknown settings {sorted(unknown)}")
    s = family.DEFAULTS | cfg.get("settings", {})
    split, start = load_split(), time.time()
    extra = []
    if cfg.get("extra", False):
        extra = extra_days_of(cfg, json.loads((packs / EXTRA_DAYS_FILE).read_text(encoding="utf-8")))
    days = sorted(set(split["folds"]) | set(extra))
    store = Store([(st, d) for st in STATION_NAMES for d in days], device, packs, family.blocks_of(s),
                  packs.parent / "wide", packs.parent / "ordinary" if cfg.get("ordinary", False) else None)  # fmt: skip
    store.set_window(s["window"])
    out = folder / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    passages = pd.read_parquet(packs / PASSAGES_FILE) if s["drop_faint"] or s["piston_weight"] != 1 else None
    meta = {"device": torch.cuda.get_device_name() if device == "cuda" else "cpu", "settings": s,
            "weights": sum(p.numel() for p in family.model_of(s).parameters()),
            "extra_days": len(extra), "ordinary": cfg.get("ordinary", False),
            "stored_seconds": len(store.t), "folds": [],
            "code": (ROOT / "COMMIT").read_text().strip() if (ROOT / "COMMIT").exists() else "?"}  # fmt: skip
    for k in folds if folds is not None else range(5):
        train_days, val_days = fold_days(split, k, extra)
        model, history, pool = family.train_fold(store, train_days, s, cfg["seed"] * 100 + k, device, passages)
        det = family.detections(model, store, val_days, device, s)
        det.to_parquet(out / f"fold{k}.parquet", index=False)
        torch.save(model.state_dict(), out / f"fold{k}.pt")
        meta["folds"].append({"fold": k, "training_days": len(train_days), **pool, "history": history,
                              "scored_seconds": len(det)})  # fmt: skip
        meta["seconds"] = time.time() - start
        (out / _meta_name(folds)).write_text(json.dumps(meta, indent=1), encoding="utf-8")
        log.info("%s fold %d done, %.1f min since the start", cfg["name"], k, meta["seconds"] / 60)
    return meta
