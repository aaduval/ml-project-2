"""Harder training examples made from real ones, on the GPU, a new version at each pass
(report/2_what_worked_what_failed.md, step 4b).

    x, there, y, w = augment(x, there, y, w, settings)     # a batch of training sequences or windows

Why: the passages the models miss are faint, and the sequence network learns its examples by heart after 8 passes. Each
change makes a sound that could have been recorded, and its label stays right:

    mix      share of the sequences that get the sound of another sequence of the batch on top, and are themselves
             weakened by 0 to `weaken_db`. Levels are dB above the background, so the powers are added and the sum is
             divided by the new background. A second is positive when either sound is; don't-care when neither is and
             one is. The direction follows the louder of the two, as it does at the station.
    stretch  largest change of every frequency, as a share (0.05: 5%): the same engine, turning faster or slower.
    mask     number of hidden parts: each time up to 20 bands in a row and up to 20 s, put at the background level.
    shift_db largest change of the whole level, the same for the whole sequence.

Everything is off by default, and then no random number is drawn: earlier runs are reproduced to the bit.
"""

from __future__ import annotations

import numpy as np

from acras_v2.tonal import LOG1_HZ, LOG_HZ
from acras_v2.wide import CENTRE, STEP_DB

DEFAULTS = {"mix": 0.0, "weaken_db": 10.0, "stretch": 0.0, "mask": 0, "shift_db": 0.0}
BIN_HZ = {  # middle of each bin of the spectrograms
    "z": 42.5 + 5 * np.arange(152),
    "lf1": 40.0 + np.arange(760),
    "log": np.sqrt(LOG_HZ[1:] * LOG_HZ[:-1]),
    "log1": np.sqrt(LOG1_HZ[1:] * LOG1_HZ[:-1]),
}
MASK_SHARE, MASK_S = 20 / 152, 20  # 20 bands of 5 Hz are 100 Hz


def changes(s: dict) -> bool:
    """Whether the settings change anything."""
    return any(s[k] for k in ("mix", "stretch", "mask", "shift_db"))


def _db(name: str, x):
    """Level above the background, in dB."""
    return x * 10 if name == "z" else (x - CENTRE) * STEP_DB


def _stored(name: str, db, there):
    """Back to the unit of the block; 0 where the second is missing."""
    x = db / 10 if name == "z" else (db / STEP_DB + CENTRE).clamp(1, 255)
    return x * there[..., None]


def _spectrograms(x: dict) -> list[str]:
    unknown = set(x) - set(BIN_HZ) - {"d", "dir", "air"}
    if unknown:
        raise ValueError(f"no rule to change these inputs: {sorted(unknown)}")
    return [k for k in x if k in BIN_HZ]


def mix(x: dict, there, y, w, other, gain_db, late: int = 0):
    """Each sequence weakened by gain_db (B,), plus the sequence `other` (B,). y, w (B, n): labels and weights of the
    seconds of each sequence that end `late` seconds before its last one."""
    import torch

    gain = 10 ** (gain_db / 10)
    both = there * there[other]
    out, power = dict(x), {}
    for k in _spectrograms(x):
        own = 10 ** (_db(k, x[k]) / 10)
        power[k] = own.mean(dim=2) * gain[:, None], own[other].mean(dim=2)
        total = (own * gain[:, None, None] + own[other]) / (gain[:, None, None] + 1)
        out[k] = _stored(k, 10 * torch.log10(total.clamp(min=1e-12)), both)
    own, added = next(iter(power.values()))
    for k in {"d", "dir"} & set(x):  # three series or full maps: what the station points at is the louder sound
        out[k] = torch.where((own >= added)[..., None], x[k], x[k][other]) * both[..., None]
    end = there.shape[1] - late
    known = both[:, end - y.shape[1] : end]
    first, second = (y > 0) & (w > 0), (y[other] > 0) & (w[other] > 0)
    label = (first | second).to(y.dtype)
    positive = torch.maximum(w * first, w[other] * second)  # the clearer of the two passages
    weight = torch.where(first | second, positive, w * w[other])
    return out, both, label, weight * known


def stretch(x: dict, factor):
    """Every frequency of sequence i multiplied by factor[i], read between the bins; the ends repeat the last bin."""
    import torch

    out = dict(x)
    for k in _spectrograms(x):
        hz = torch.from_numpy(BIN_HZ[k]).to(factor)
        from_hz = (hz[None] / factor[:, None]).clamp(hz[0], hz[-1])
        low = (torch.searchsorted(hz, from_hz, right=True) - 1).clamp(0, len(hz) - 2)
        at = low + (from_hz - hz[low]) / (hz[low + 1] - hz[low])
        part = (at - low)[:, None, :]
        low = low[:, None, :].expand(x[k].shape)
        out[k] = x[k].gather(2, low) * (1 - part) + x[k].gather(2, low + 1) * part
    return out


def _mask(x: dict, there) -> dict:
    import torch

    out = dict(x)
    b, n = there.shape
    second = torch.arange(n, device=there.device)[None]
    start, length = (torch.rand(b, 1, device=there.device) * m for m in (n, MASK_S))
    late = (second >= start) & (second < start + length)
    place, wide = (torch.rand(b, 1, device=there.device) for _ in range(2))
    for k in _spectrograms(x):
        part = torch.linspace(0, 1, x[k].shape[2], device=there.device)[None]
        hidden = late[:, :, None] | ((part >= place) & (part < place + wide * MASK_SHARE))[:, None, :]
        out[k] = torch.where(hidden & (there[..., None] > 0), 0.0 if k == "z" else float(CENTRE), x[k])
    return out


def augment(x: dict, there, y, w, s: dict):
    """x: blocks (B, seconds, bins); there (B, seconds); y, w (B, n): labels and weights of n seconds in a row, the last
    ones, or those that end s["late"] seconds before."""
    import torch

    b, device = len(there), there.device
    if s["mix"] > 0:
        chosen = torch.rand(b, device=device) < s["mix"]
        other, gain = torch.randperm(b, device=device), -s["weaken_db"] * torch.rand(b, device=device)
        mixed, both, label, weight = mix(x, there, y, w, other, gain, s.get("late", 0))
        x = {k: torch.where(chosen[:, None, None], mixed[k], x[k]) for k in x}
        there, y, w = (torch.where(chosen[:, None], new, old) for new, old in ((both, there), (label, y), (weight, w)))
    if s["stretch"] > 0:
        x = stretch(x, 1 + s["stretch"] * (2 * torch.rand(b, device=device) - 1))
    if s["shift_db"] > 0:
        shift = s["shift_db"] * (2 * torch.rand(b, 1, 1, device=device) - 1)
        x = x | {k: _stored(k, _db(k, x[k]) + shift, there) for k in _spectrograms(x)}
    for _ in range(s["mask"]):
        x = _mask(x, there)
    return x, there, y, w
