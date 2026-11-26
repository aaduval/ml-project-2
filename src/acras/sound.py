"""SoundBlock: per-second acoustic data and parsing of API sound payloads."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

# (SoundBlock field, API stream name, values per second)
_STREAMS: tuple[tuple[str, str, int], ...] = (
    ("lf", "lfSpectrogram", 801),
    ("vlf", "vlfSpectrogram", 200),
    ("lf_az", "lfAzimuth", 180),
    ("lf_el", "lfElevation", 45),
    ("vlf_az", "vlfAzimuth", 180),
    ("vlf_el", "vlfElevation", 45),
)
_ARRAY_FIELDS: tuple[str, ...] = tuple(f for f, _, _ in _STREAMS)


@dataclass(frozen=True)
class SoundBlock:
    """Sound for one station: sorted unique epoch seconds and per-second arrays."""

    station: str
    t: np.ndarray
    lf: np.ndarray
    vlf: np.ndarray
    lf_az: np.ndarray
    lf_el: np.ndarray
    vlf_az: np.ndarray
    vlf_el: np.ndarray


def empty(station: str) -> SoundBlock:
    """A block with zero seconds."""
    arrays = {f: np.zeros((0, w), dtype=np.int16) for f, _, w in _STREAMS}
    return SoundBlock(station, np.zeros(0, dtype=np.int64), **arrays)


def _last_second(rec: dict) -> int:
    """Epoch second of a /last record: floor of its dateTime."""
    dt = datetime.fromisoformat(str(rec["dateTime"]))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp() // 1)


def _stream_rows(records: list[dict], key: str, width: int) -> dict[int, list]:
    """Map second -> values for one stream across all records.

    A record with "dateTime" is a flat /last record ({stream: [ints]}); any
    other record is a historic payload ({stream: [{startTime, values}]}).
    """
    rows: dict[int, list] = {}
    for rec in records:
        if "dateTime" in rec:
            pairs = [(_last_second(rec), rec[key])] if rec.get(key) is not None else []
        else:
            pairs = [(int(i["startTime"]) // 1000, i["values"]) for i in rec.get(key) or []]
        for sec, values in pairs:
            if len(values) != width:
                raise ValueError(f"{key}: expected {width} values, got {len(values)}")
            rows[sec] = values
    return rows


def parse_sonic_payload(payload: dict | list[dict], station: str) -> SoundBlock:
    """Parse a historic payload or /last record(s); keep seconds present in lf."""
    records = [payload] if isinstance(payload, dict) else list(payload)
    streams = {f: _stream_rows(records, key, w) for f, key, w in _STREAMS}
    seconds = sorted(streams["lf"])
    if not seconds:
        return empty(station)
    arrays: dict[str, np.ndarray] = {}
    for field, _, width in _STREAMS:
        out = np.zeros((len(seconds), width), dtype=np.int16)
        for i, sec in enumerate(seconds):
            row = streams[field].get(sec)
            if row is not None:
                out[i] = row
        arrays[field] = out
    return SoundBlock(station, np.asarray(seconds, dtype=np.int64), **arrays)


def save_sound(block: SoundBlock, path: Path) -> None:
    """Write a block to a compressed npz file."""
    arrays = {f: getattr(block, f) for f in _ARRAY_FIELDS}
    np.savez_compressed(path, t=block.t, station=np.array(block.station), **arrays)


def load_sound_file(path: Path) -> SoundBlock:
    """Read a block written by save_sound."""
    with np.load(path) as z:
        arrays = {f: z[f] for f in _ARRAY_FIELDS}
        return SoundBlock(str(z["station"]), z["t"], **arrays)


def _take(block: SoundBlock, idx: np.ndarray | slice) -> SoundBlock:
    arrays = {f: getattr(block, f)[idx] for f in _ARRAY_FIELDS}
    return SoundBlock(block.station, block.t[idx], **arrays)


def concat(blocks: list[SoundBlock]) -> SoundBlock:
    """Merge blocks of one station: sorted by time, first occurrence wins on duplicates."""
    if not blocks:
        return empty("")
    station = blocks[0].station
    t = np.concatenate([b.t for b in blocks])
    merged = {f: np.concatenate([getattr(b, f) for b in blocks]) for f in _ARRAY_FIELDS}
    _, first = np.unique(t, return_index=True)  # sorted unique, first occurrence index
    return SoundBlock(station, t[first], **{f: a[first] for f, a in merged.items()})


def slice_time(block: SoundBlock, start_ts: int, end_ts: int) -> SoundBlock:
    """Seconds with start_ts <= t < end_ts."""
    return _take(block, (block.t >= start_ts) & (block.t < end_ts))
