"""Inputs that bring out the lines of an engine, made from the 1 Hz block (wide.py, "lf1"), one row per second.

Why: a faint propeller is a few thin lines, f, 2f, 3f, a little above a noise that moves by about 5.6 dB from one second
to the next in each 1 Hz bin. The mean of the last SMOOTH_S seconds brings this noise down to about 2 dB, and the lines
that stay come out. A car or the wind is loud over a wide range and is taken away with the level of the neighbours.

    lines  152 bins   how much each bin of the mean stands above the median of its neighbours (±NEIGHBOURS Hz); the
                      highest of every 5 bins, so that it lies on the grid of the 5 Hz bands
    comb   201 bins   mean of these excesses at f, 2f, ... 5f, for f from 50 to 150 Hz by half a hertz: one number for a
                      whole family of harmonics (blade rate of propellers: 80 to 130 Hz)
    log    152 bins   the spectrogram on frequencies that grow by 2% per band, without the mean: an engine that turns
                      faster is the same picture moved, which is what a convolution recognizes

    log1   304 bins   the same with bands that grow by 1%, half as wide

Bytes as in wide.py: steps of 0.5 dB around 90, 0 where the second is missing. Only the past is used.
"""

from __future__ import annotations

import numpy as np

from acras_v2.compact import LF_HI_HZ, LF_LO_HZ

SMOOTH_S = 8
NEIGHBOURS = 12
N_HARMONICS = 5
COMB_HZ = np.arange(50, 150.5, 0.5)
LOG_HZ = np.geomspace(LF_LO_HZ, LF_HI_HZ, 153)  # edges of the 152 bands
LOG1_HZ = np.geomspace(LF_LO_HZ, LF_HI_HZ, 305)  # twice as many
CENTRE, STEP_DB = 90, 0.5  # wide.py
ROWS = 3600


def past_mean(x, there, stretch, span: int):
    """Mean over the last `span` rows of the same stretch, missing rows left out (0 when there is none)."""
    import torch

    first = torch.zeros_like(stretch)
    starts = torch.nonzero(torch.diff(stretch, prepend=stretch[:1] - 1) != 0).ravel()
    first[starts] = 1
    start = starts[torch.cumsum(first, 0) - 1]  # first row of the stretch of each row
    total = torch.cat([x.new_zeros(1, x.shape[1], dtype=torch.float64), (x * there[:, None]).double().cumsum(0)])
    count = torch.cat([x.new_zeros(1), there.to(x.dtype).cumsum(0)])
    end = torch.arange(1, len(x) + 1, device=x.device)
    begin = torch.maximum(end - span, start)
    return ((total[end] - total[begin]) / (count[end] - count[begin]).clamp(min=1)[:, None]).to(x.dtype)


def _read(lf1: np.ndarray, hours: np.ndarray, device: str):
    """(level in dB, which seconds exist, number of the stretch of hours that follow each other)"""
    import torch

    if len(lf1) != len(hours) * ROWS:
        raise ValueError(f"{len(lf1)} rows for {len(hours)} hours")
    x = torch.from_numpy(lf1).to(device)
    hours = np.asarray(hours).astype(int)
    stretch = np.repeat(np.cumsum(np.diff(hours, prepend=hours[:1]) > 1), ROWS)
    return (x.float() - CENTRE) * STEP_DB, x[:, 0] > 0, torch.from_numpy(stretch).to(device)


def _bytes(db, there) -> np.ndarray:
    import torch

    out = (db / STEP_DB + CENTRE).round().clamp(1, 255)
    return (out * there[:, None]).to(torch.uint8).cpu().numpy()


def _excess(db, there, stretch):
    """Excess of each 1 Hz bin of the mean spectrum over the median of its neighbours."""
    import torch

    x = past_mean(db, there, stretch, SMOOTH_S)
    out = torch.empty_like(x)
    for a in range(0, len(x), ROWS):  # one hour at a time, to bound the memory
        part = torch.nn.functional.pad(x[a : a + ROWS][None], (NEIGHBOURS, NEIGHBOURS), mode="replicate")[0]
        out[a : a + ROWS] = x[a : a + ROWS] - part.unfold(1, 2 * NEIGHBOURS + 1, 1).median(dim=2).values
    return out


def lines_block(lf1: np.ndarray, hours: np.ndarray, device: str = "cpu") -> np.ndarray:
    db, there, stretch = _read(lf1, hours, device)
    e = _excess(db, there, stretch)
    return _bytes(e.reshape(len(e), -1, 5).amax(dim=2), there)


def comb_block(lf1: np.ndarray, hours: np.ndarray, device: str = "cpu") -> np.ndarray:
    import torch

    db, there, stretch = _read(lf1, hours, device)
    e = _excess(db, there, stretch)
    total = torch.zeros((len(e), len(COMB_HZ)), device=e.device)
    near = torch.nn.functional.max_pool1d(e[:, None], 3, stride=1, padding=1)[:, 0]  # a bin or its neighbours
    for k in range(1, N_HARMONICS + 1):
        bins = torch.from_numpy(np.round(k * COMB_HZ).astype(int) - LF_LO_HZ).to(e.device)
        # the bin itself for the first two, where half a hertz is a bin at most; then a hertz on each side
        total += (e if k <= 2 else near)[:, bins]
    return _bytes(total / N_HARMONICS, there)


def log_block(lf1: np.ndarray, hours: np.ndarray, device: str = "cpu", edges: np.ndarray = LOG_HZ) -> np.ndarray:
    """Each band: the mean of the spectrogram over its range, read between the bins (the lowest bands are narrower
    than 1 Hz)."""
    import torch

    db, there, _ = _read(lf1, hours, device)
    total = torch.cat([db.new_zeros(len(db), 1), db.cumsum(dim=1)], dim=1)  # sum from 40 Hz to each whole hertz
    at = torch.from_numpy(np.clip(edges - LF_LO_HZ, 0, db.shape[1])).to(db)
    low = at.floor().long().clamp(max=db.shape[1] - 1)
    edge = total[:, low] + (total[:, low + 1] - total[:, low]) * (at - low)
    return _bytes(torch.diff(edge, dim=1) / torch.diff(at), there)


def log1_block(lf1: np.ndarray, hours: np.ndarray, device: str = "cpu") -> np.ndarray:
    return log_block(lf1, hours, device, LOG1_HZ)


def harmonic_stack(x, multiples: list[float]):
    """(B, seconds, 152) levels on the log scale, 0 at the background -> (B, 1 + multiples, seconds, 152): the
    spectrogram, then itself read at 2, 3... times each frequency. On this scale a multiple is a fixed shift, so a small
    filter sees f, 2f, 3f at one place: the whole family of a propeller. Beyond 40 to 800 Hz: background."""
    import torch

    bands = x.shape[-1]
    out = [x]
    for m in multiples:
        shift = round(np.log(m) / np.log(LF_HI_HZ / LF_LO_HZ) * bands)
        moved = torch.zeros_like(x)
        if shift >= 0:
            moved[..., : bands - shift] = x[..., shift:]
        else:
            moved[..., -shift:] = x[..., :shift]
        out.append(moved)
    return torch.stack(out, dim=1)


BLOCKS = {"lines": lines_block, "comb": comb_block, "log": log_block, "log1": log1_block}
BINS = {"lines": 152, "comb": len(COMB_HZ), "log": len(LOG_HZ) - 1, "log1": len(LOG1_HZ) - 1}
