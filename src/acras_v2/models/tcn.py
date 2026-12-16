"""A network that reads a sequence: one output per second, from about the last two minutes
(report/2_what_worked_what_failed.md, step 10).

    model = "tcn" in a run config; trained on Kuma like the CNN (cnn.run_cnn)

Why: the window CNN judges each second on 30 s alone. Averaging its output over 30 s already helps (experiment 14), so
the past holds something it does not use: how the sound came up, whether the same line was there two minutes ago.

Network. Every second, the same 4 convolution blocks as the CNN, but pooling only in frequency, so that the seconds stay
apart; they give 64 numbers per second, together with the 3 direction numbers and a flag "this second exists". Then a
temporal convolutional network: residual blocks whose filters skip 1, 2, 4, 8, 16 then 32 seconds, so that the last one
sees far back with few weights. Every filter looks at the past only (padding on the left), as a live detector requires.

Training. A sequence is drawn like a window of the CNN (training.draw: a positive second or one of its 3 negatives) and
placed at random around that second. The loss is the mean over all the positive and negative seconds of the sequence,
after the first `context_s` seconds that only serve as context: one sequence teaches hundreds of seconds at once.

Seconds that do not follow each other (hours that were not downloaded) never share a sequence: what lies before a break
is given as missing. The same seconds are scored as with the window CNN.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from acras_v2.dataset import STATION_NAMES
from acras_v2.models.augment import DEFAULTS as HARDER
from acras_v2.models.augment import augment
from acras_v2.models.side_tasks import N_SIDE, side_loss, side_targets
from acras_v2.models.training import DIRECTION_SCALE, Fitter, draw, loud_flags, worst_flags
from acras_v2.packs import N_DIRECTION
from acras_v2.schema import DONT_CARE, NEGATIVE, POSITIVE
from acras_v2.tonal import harmonic_stack
from acras_v2.wide import BINS, CENTRE, STEP_DB

log = logging.getLogger(__name__)

N_BANDS = 152
MAIN_S = 60  # the main direction of the sound is taken over this many past seconds
DEFAULTS = {"epochs": 8, "chunks": 30_000, "supervised": 240, "batch": 16, "lr": 1e-3, "channels": [16, 32, 32, 32],
            "width": 64, "dilations": [1, 2, 4, 8, 16, 32], "dropout": 0.1, "pos_every": 5, "neg_per_pos": 3.0,
            "drop_faint": False, "piston_weight": 1.0, "window": 30, "inputs": ["z", "d"],
            "decay": False, "average": 0.0, "vlf_hide": 0.15, "dir_hide": 0.0, "mine": "", "mine_at": 4, "side": 0.0,
            "closest_km": 0.0, "focal": 0.0, "late": 0, "memory": "tcn", "harmonics": []} | HARDER  # fmt: skip
# chunks: sequences per pass; supervised: seconds of each that count in the loss; window: seconds that must be
# complete before a second is scored, as for the CNN; decay, average: steadier training (training.Fitter).
# inputs: one spectrogram, "z" (5 Hz bands), "log" (152 bands that grow by 2%), or finer bins read by a first
# layer that ends on 152 bands, "log1" (1% each) and "lf1" (1 Hz); then any of "d" (3 direction series), "dir" (full
# direction maps), "vlf", "lines" (a second channel beside z) and "comb" (families of harmonics, its own branch).
# vlf_hide: share of the sequences where the VLF is hidden, as in cnn.py. dir_hide: the same for the direction maps,
# in training only, so that the network cannot rely on them alone nor learn them by heart.
# harmonics: multiples of each frequency shown beside it, on the log scale only (tonal.harmonic_stack): [2, 3, 4].
# mine: before pass `mine_at`, the half-trained network listens to all its training seconds. "harder": the negatives
# that were drawn among the loudest seconds (a quarter) now come from its worst false positives
# (training.worst_flags). "ignore": the negatives it gives DOUBT or more are no longer trained on (aircraft without
# a transponder, perhaps). side: weight of four more things to learn at each second, not used in detection: a
# propeller within 10 km, a jet, a helicopter within 5 km, and how close the propeller is (side_targets).
# closest_km: the positive seconds count less when the aircraft is further than at its closest approach, by a factor e
# for this many km (training.closeness_weights). focal: the loss of a second is multiplied by (1 - p) to this power, p
# being the probability given to the right answer: seconds already well understood count less.
# mix, weaken_db, stretch, mask, shift_db: harder examples (augment.py).
# late: the probability of second t is given at t + late, from everything heard until then. It still runs live, but
# every answer comes that much later (0: at once, the rule of R60).
# memory: what follows the seconds through time. "tcn": the blocks above; "gru": two recurrent layers of `width` numbers
# (with the convolutions on the frequencies before them, a CRNN); "attention": two layers where each second looks at the
# past seconds of the sequence, the recent ones first. The last two could look back further than `dilations` says: they
# get the same context, so that the families can be compared.
DOUBT = 0.95


def blocks_of(s: dict) -> tuple[str, ...]:
    """The blocks the Store has to load: the inputs, and the distances of the aircraft when the training needs them."""
    return tuple(s["inputs"]) + (("air",) if s["side"] > 0 or s["closest_km"] > 0 else ())


def context_s(s: dict) -> int:
    """Seconds an output depends on, itself included."""
    main_direction = MAIN_S - 1 if "dir" in s["inputs"] else 0
    return 1 + 2 * len(s["channels"]) + 2 * sum(s["dilations"]) + main_direction


def turned_azimuth(az):
    """(B, seconds, 180) azimuth counts, each second turned so that the main direction of the last MAIN_S seconds sits
    at bin 90. A moving aircraft shows as a peak that leads the middle; where north is cannot be seen."""
    import torch

    total = az.cumsum(dim=1)
    recent = total - torch.nn.functional.pad(total, (0, 0, MAIN_S, 0))[:, : az.shape[1]]
    main = (recent + recent.roll(1, 2) + recent.roll(-1, 2)).argmax(dim=2)
    return az.gather(2, (torch.arange(180, device=az.device) + main[:, :, None] - 90) % 180)


def model_of(s: dict):
    import torch
    from torch import nn

    class FrequencyBlock(nn.Module):
        def __init__(self, c_in: int, c: int, wrap: bool = False) -> None:
            super().__init__()
            self.wrap = wrap  # angles: the last bin is the neighbour of the first
            self.net = nn.Sequential(nn.Conv2d(c_in, c, 3), nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d((1, 2)))

        def forward(self, x):  # 2 seconds of the past, 1 band on each side
            if self.wrap:
                x = nn.functional.pad(x, (1, 1, 0, 0), mode="circular")
            return self.net(nn.functional.pad(x, (0, 0, 2, 0) if self.wrap else (1, 1, 2, 0)))

    class TimeBlock(nn.Module):
        def __init__(self, width: int, dilation: int) -> None:
            super().__init__()
            self.past = 2 * dilation
            self.net = nn.Sequential(
                nn.Conv1d(width, width, 3, dilation=dilation),
                nn.BatchNorm1d(width),
                nn.ReLU(),
                nn.Dropout(s["dropout"]),
            )

        def forward(self, x):
            return x + self.net(nn.functional.pad(x, (self.past, 0)))

    class Gru(nn.Module):
        def __init__(self, width: int) -> None:
            super().__init__()
            self.net = nn.GRU(width, width, num_layers=2, batch_first=True, dropout=s["dropout"])

        def forward(self, x):
            return x + self.net(x.transpose(1, 2))[0].transpose(1, 2)

    class Attention(nn.Module):
        """Attention over the past `reach` seconds with a learned penalty for their age, then a dense block."""

        def __init__(self, width: int, reach: int, heads: int = 4) -> None:
            super().__init__()
            self.heads, self.reach = heads, reach
            self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
            self.ask, self.give = nn.Linear(width, 3 * width), nn.Linear(width, width)
            self.age = nn.Parameter(torch.tensor([-1.0 / 2 ** (2 * h + 1) for h in range(heads)]))
            self.dense = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(s["dropout"]),
                                       nn.Linear(2 * width, width))  # fmt: skip

        def forward(self, x):
            h = x.transpose(1, 2)
            b, n, c = h.shape
            q, k, v = self.ask(self.norm1(h)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
            age = torch.arange(n, device=x.device)[:, None] - torch.arange(n, device=x.device)[None]
            bias = (self.age[:, None, None] * age).to(q.dtype)
            bias = bias.masked_fill((age < 0) | (age > self.reach), float("-inf"))
            got = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias[None])
            h = h + self.give(got.transpose(1, 2).reshape(b, n, c))
            return (h + self.dense(self.norm2(h))).transpose(1, 2)

    def memory(width: int):
        if s["memory"] == "gru":
            return Gru(width)
        if s["memory"] == "attention":  # together they reach as far as the tcn
            return nn.Sequential(*[Attention(width, sum(s["dilations"])) for _ in range(2)])
        return nn.Sequential(*[TimeBlock(width, d) for d in s["dilations"]])

    inputs = tuple(s["inputs"])
    main = {"z", "lf1", "log", "log1"} & set(inputs)
    fine = next((k for k in ("lf1", "log1") if k in inputs), None)  # finer bins, joined by a first layer
    if len(main) != 1 or set(inputs) - main - {"d", "dir", "vlf", "lines", "comb"}:
        raise ValueError(
            f"inputs need one spectrogram (z, log, log1 or lf1), then d, dir, vlf, lines or comb: {inputs}"
        )
    if s["harmonics"] and "log" not in inputs:
        raise ValueError("harmonics need the log scale, where a multiple of a frequency is a fixed shift")
    if "lines" in inputs and "z" not in inputs:
        raise ValueError("lines is a second channel of z: it lies on the same bands")

    def blocks(c_in: int, channels: list[int], bins: int, wrap: bool = False):
        layers = []
        for c in channels:
            layers.append(FrequencyBlock(c_in, c, wrap))
            c_in, bins = c, bins // 2
        return nn.Sequential(*layers), c_in * bins

    def level(x):
        """Wide bytes -> (dB above the background / 10, 0 where missing)."""
        return torch.where(x > 0, (x - CENTRE) * (STEP_DB / 10), 0.0)

    class Tcn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.frequency, n = blocks(
                s["channels"][0] if fine else 1 + ("lines" in inputs) + len(s["harmonics"]), s["channels"], N_BANDS
            )
            if fine:
                c = s["channels"][0]
                self.fine = nn.Sequential(
                    nn.Conv2d(1, c, (1, 9), padding=(0, 4)),
                    nn.BatchNorm2d(c),
                    nn.ReLU(),
                    nn.MaxPool2d((1, BINS[fine] // N_BANDS)),
                )
            if "vlf" in inputs:
                self.vlf, more = blocks(1, [8, 16, 32, 32], BINS["vlf"])
                n += more + 1
            if "comb" in inputs:
                self.comb, more = blocks(1, [8, 16, 32, 32], BINS["comb"])
                n += more
            if "dir" in inputs:
                self.azimuth, more = blocks(1, [8, 16, 32, 32], 180, wrap=True)
                n += more
                self.elevation, more = blocks(1, [8, 16, 32, 32], 45)
                n += more
            n += N_DIRECTION * ("d" in inputs) + 1
            width = s["width"]
            self.join = nn.Sequential(nn.Conv1d(n, width, 1), nn.BatchNorm1d(width), nn.ReLU())
            self.time = memory(width)
            self.out = nn.Conv1d(width, 1 + N_SIDE * (s["side"] > 0), 1)

        def forward(self, x, there, side: bool = False):
            """x: blocks (B, seconds, bins); there: (B, seconds), 1 where the second exists. Log-odds (B, seconds); with
            side, also the outputs of the side tasks (B, seconds, 4)."""

            def per_second(h):  # B, C, seconds, F -> B, C * F, seconds
                return h.permute(0, 1, 3, 2).flatten(1, 2)

            if fine:
                h = self.fine(level(x[fine])[:, None])
            elif "lines" in inputs:
                h = torch.stack([x["z"], level(x["lines"])], dim=1)
            elif "log" in inputs:
                h = harmonic_stack(level(x["log"]), s["harmonics"])
            else:
                h = x["z"][:, None]
            parts = [per_second(self.frequency(h))]
            if "d" in inputs:
                parts.append(x["d"].transpose(1, 2))
            parts.append(there[:, None])
            if "vlf" in inputs:
                v = x["vlf"]
                if self.training and s["vlf_hide"] > 0:
                    v = v * (torch.rand(len(v), 1, 1, device=v.device) >= s["vlf_hide"])
                parts += [per_second(self.vlf(level(v)[:, None])), v.any(dim=2).float()[:, None]]
            if "comb" in inputs:
                parts.append(per_second(self.comb(level(x["comb"])[:, None])))
            if "dir" in inputs:
                maps = x["dir"]
                if self.training and s["dir_hide"] > 0:
                    maps = maps * (torch.rand(len(maps), 1, 1, device=maps.device) >= s["dir_hide"])
                az, el = turned_azimuth(maps[:, :, :180]), maps[:, :, 180:]
                parts += [per_second(self.azimuth(az[:, None] / DIRECTION_SCALE))]
                parts += [per_second(self.elevation(el[:, None] / DIRECTION_SCALE))]
            out = self.out(self.time(self.join(torch.cat(parts, dim=1))))
            return (out[:, 0], out[:, 1:].transpose(1, 2)) if side else out[:, 0]

    return Tcn()


class Sequences:
    """Sequences of consecutive rows of a cnn.Store. A row belongs to one stretch of seconds that follow each other at
    one station; rows of another stretch are given as missing."""

    def __init__(self, store) -> None:
        import torch

        follows = np.zeros(len(store.t), dtype=bool)
        follows[1:] = (np.diff(store.t) == 1) & (store.station[1:] == store.station[:-1])
        self.store, self.stretch = store, np.cumsum(~follows)
        self._stretch = torch.from_numpy(self.stretch).to(store.device)
        self._good = torch.from_numpy(store.good).to(store.device)

    def get(self, rows, of):
        """rows: (B, L) row numbers, possibly outside the store; of: (B,) a row of the stretch each sequence is about.
        Returns the inputs, 0 where missing, and which seconds exist."""
        safe = rows.clamp(0, len(self._good) - 1)
        there = (rows == safe) & (self._stretch[safe] == self._stretch[of][:, None]) & self._good[safe]
        x = {k: v[safe].float() * there[..., None] for k, v in self.store.x.items()}
        return x, there.float()


def train_fold(store, train_days: list[str], s: dict, seed: int, device: str, passages=None):
    """One model trained on the training days of a fold. Returns the model and one summary per pass."""
    import torch

    from acras_v2.models.cnn import training_pool

    if s["mine"] not in ("", "harder", "ignore"):
        raise ValueError(f"mine: {s['mine']!r}")
    if s["mix"] > 0 and s["side"] > 0:
        raise ValueError("a mix has no defined side targets: the second sound comes unchecked")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pool, weight = training_pool(store, train_days, s, passages)
    st, lab, near = store.station[pool], store.label[pool], store.near[pool]
    loud = loud_flags(st, lab, store.level[pool])
    seq, context, n = Sequences(store), context_s(s), s["supervised"]
    w = torch.zeros(len(store.t), device=device)  # weight of each row in the loss; 0 outside the pool
    w[torch.from_numpy(pool).to(device)] = torch.from_numpy(weight).to(device)
    y = torch.from_numpy((store.label == POSITIVE).astype(np.float32)).to(device)
    steps = torch.arange(-(context - 1), n, device=device) + s["late"]
    about = slice(context - 1 - s["late"], len(steps) - s["late"])  # the seconds the outputs are about
    model = model_of(s).to(device)
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")
    if s["side"] > 0:  # any second of a training day, don't-care included when the reason is a propeller not far away
        listed = torch.from_numpy(store.in_days(train_days) & store.good).to(device)
        dont_care = torch.from_numpy(store.label == DONT_CARE).to(device)
    history, fitter = [], None
    for epoch in range(s["epochs"]):
        start, note = time.time(), {}
        if s["mine"] and epoch == s["mine_at"]:
            p = probabilities(fitter.result(), store, store.in_days(train_days), device, s)[pool]
            if s["mine"] == "harder":
                loud = flagged = worst_flags(st, lab, p)
            else:
                flagged = (lab == NEGATIVE) & (p >= DOUBT)
                w[torch.from_numpy(pool[flagged]).to(device)] = 0
            note = {"looked": int(flagged.sum())}
        picked = draw(st, lab, near, None, rng, s["neg_per_pos"], pos_every=s["pos_every"], loud=loud)
        idx = np.concatenate(list(picked.values()))
        centre = pool[rng.choice(idx, size=min(s["chunks"], len(idx)), replace=False)]
        first = torch.from_numpy(centre - rng.integers(0, n, len(centre))).to(device)  # first second of the loss
        centre = torch.from_numpy(centre).to(device)
        if epoch == 0:  # every pass has the same number of steps
            fitter = Fitter(model, s, s["epochs"] * -(-len(centre) // s["batch"]))
        model.train()
        total, seconds, extra = (torch.zeros((), device=device) for _ in range(3))
        for b in range(0, len(centre), s["batch"]):
            rows, of = first[b : b + s["batch"], None] + steps, centre[b : b + s["batch"]]
            x, there = seq.get(rows, of)
            safe = rows[:, about].clamp(0, len(w) - 1)
            x, there, label, weights = augment(x, there, y[safe], w[safe] * there[:, about], s)
            air = x.pop("air", None)
            out, sides = model(x, there, side=True) if s["side"] > 0 else (model(x, there), None)
            each = loss_fn(out[:, context - 1 :], label)
            if s["focal"] > 0:
                each = each * (1 - torch.exp(-each)) ** s["focal"]
            loss = (each * weights).sum()
            count = weights.sum().clamp(min=1)
            more = 0.0
            if sides is not None:
                target = side_targets(air[:, about])
                ok = there[:, about] * listed[safe] * ~(dont_care[safe] & (target[..., 0] == 0))
                more = (side_loss(sides[:, context - 1 :], target) * ok).sum() / ok.sum().clamp(min=1)
                extra += more.detach()
            fitter.step(loss / count + s["side"] * more)
            total, seconds = total + loss.detach(), seconds + count
        if s["side"] > 0:
            note["side_loss"] = float(extra) / -(-len(centre) // s["batch"])
        history.append({"epoch": epoch, "sequences": len(centre), "seconds": int(seconds),
                        "loss": float(total / seconds), "minutes": round((time.time() - start) / 60, 2),
                        **note})  # fmt: skip
        log.info("pass %d: %d sequences, loss %.4f, %.1f min", epoch, len(centre), history[-1]["loss"],
                 history[-1]["minutes"])  # fmt: skip
    return fitter.result(), history, {"pool": len(pool), "pool_positive": int((lab == POSITIVE).sum())}


def probabilities(model, store, wanted: np.ndarray, device: str, s: dict, chunk: int = 3600) -> np.ndarray:
    """The output at the wanted rows of the store (0 elsewhere). The store is read `chunk` seconds at a time, each time
    with the context before them: the cut does not change the result."""
    import torch

    model.eval()
    seq, context = Sequences(store), context_s(s)
    p = np.zeros(len(wanted), np.float32)
    bounds = np.r_[np.flatnonzero(np.diff(seq.stretch, prepend=-1)), len(wanted)]
    with torch.no_grad():
        for a, b in zip(bounds[:-1], bounds[1:], strict=True):
            for c in range(a, b, chunk):
                e = min(c + chunk, b)
                if not wanted[c:e].any():
                    continue
                rows = torch.arange(c - context + 1, e, device=device)[None] + s["late"]
                x, there = seq.get(rows, torch.tensor([c], device=device))
                p[c:e] = torch.sigmoid(model(x, there)[0, context - 1 :]).float().cpu().numpy()
    return p


def detections(model, store, days: list[str], device: str, s: dict, chunk: int = 3600) -> pd.DataFrame:
    """A probability for every second of the days whose last `window` seconds are complete."""
    wanted = store.complete & store.in_days(days)
    p = probabilities(model, store, wanted, device, s, chunk)
    rows = np.flatnonzero(wanted)
    return pd.DataFrame(
        {"station": np.array(STATION_NAMES)[store.station[rows]], "t": store.t[rows], "probability": p[rows]}
    )
