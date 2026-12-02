"""Shared synthetic-data builders for tests."""

import email.message
import functools
import io
import json
import pkgutil
import urllib.error
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from typing import Any, Self

import numpy as np
import pandas as pd
import pytest

from acras.config import CFG, Station


def ts(iso: str) -> int:
    """Parse an ISO date or datetime (UTC assumed) to int epoch seconds."""
    text = iso.replace("Z", "+00:00")
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp())


STREAM_WIDTHS: dict[str, int] = {
    "lfSpectrogram": 801,
    "vlfSpectrogram": 200,
    "lfAzimuth": 180,
    "vlfAzimuth": 180,
    "lfElevation": 45,
    "vlfElevation": 45,
}


def _values(sec_idx: int, width: int, salt: int) -> list[int]:
    """Deterministic small ints (-100..99) derived from the second index."""
    return [((sec_idx * 7 + i * 3 + salt) % 200) - 100 for i in range(width)]


def historic_payload(start_ts: int, n: int, drop: Iterable[int] = (), **overrides: list) -> dict:
    """Historic-API payload with n consecutive seconds in every stream, minus the `drop` offsets."""
    dropped = set(drop)
    keep = [k for k in range(n) if k not in dropped]
    payload: dict = {
        name: [
            {"startTime": (start_ts + k) * 1000, "values": _values(start_ts + k, width, j)}
            for k in keep
        ]
        for j, (name, width) in enumerate(STREAM_WIDTHS.items())
    }
    payload.update(overrides)
    return payload


def last_record(ts: int) -> dict:
    """A flat /last record: dateTime with fractional seconds, one int list per stream."""
    iso = datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%dT%H:%M:%S") + ".022Z"
    rec: dict = {"dateTime": iso}
    for j, (name, width) in enumerate(STREAM_WIDTHS.items()):
        rec[name] = _values(ts, width, j)
    return rec


class _FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class FakeOpener:
    """Stand-in for urllib.request.urlopen: replays (status, json, headers) in order."""

    def __init__(self, responses: list[tuple[int, dict | list, dict[str, str]]]) -> None:
        self._responses = list(responses)
        self.requests: list[urllib.request.Request] = []

    def __call__(self, req: urllib.request.Request, timeout: float | None = None) -> _FakeResponse:
        self.requests.append(req)
        code, body, headers = self._responses.pop(0)
        if code >= 400:
            msg = email.message.Message()
            for k, v in headers.items():
                msg[k] = v
            raise urllib.error.HTTPError(
                req.full_url, code, "error", msg, io.BytesIO(json.dumps(body).encode())
            )
        return _FakeResponse(json.dumps(body).encode())


KM_PER_DEG_LAT = 111.2
KM_PER_DEG_LON_EQ = 111.32


def straight_track(
    station: Station,
    closest_km: float,
    alt_m: float,
    speed_ms: float,
    t_closest: float,
    duration_s: float,
    cls: str = "PROP",
    icao24: str = "abc123",
) -> pd.DataFrame:
    """Aircraft flying due east, 1 point/s; at t_closest it is closest_km due south of station.

    alt_m is absolute (above sea level) and may be NaN. Flat-earth conversion.
    """
    ts_arr = np.arange(t_closest - duration_s / 2, t_closest + duration_s / 2 + 1e-9, 1.0)
    lat = station.lat - closest_km / KM_PER_DEG_LAT
    km_per_deg_lon = KM_PER_DEG_LON_EQ * np.cos(np.radians(lat))
    lon = station.lon + speed_ms * (ts_arr - t_closest) / 1000.0 / km_per_deg_lon
    return pd.DataFrame(
        {
            "icao24": icao24,
            "ts": ts_arr,
            "lat": lat,
            "lon": lon,
            "alt_m": float(alt_m),
            "on_ground": False,
            "cls": cls,
        }
    )


MIDNIGHT = ts("2026-07-18T00:00:00Z")
T0 = MIDNIGHT + 10 * 3600

# A summer study day (week of 2026-07-13) and its station for the label/calibration tests.
DAY = date(2026, 7, 18)
DAY_TS = MIDNIGHT
NOON = DAY_TS + 12 * 3600
ST1 = CFG.stations["ACRAS1-8"]


def write_tracks(cfg, tracks: pd.DataFrame) -> None:
    """Store tracks as the hourly parquet files `load_tracks` reads; missing columns are null."""
    from acras.flights import TRACK_COLS, _hour_path

    full = tracks.reindex(columns=TRACK_COLS)
    hour = (full["ts"] // 3600 * 3600).astype("int64")
    for h, part in full.groupby(hour):
        path = _hour_path(cfg, int(h))
        path.parent.mkdir(parents=True, exist_ok=True)
        part.to_parquet(path, index=False)


def _iso_z(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def flight_row(
    km_east: float = 2.0,
    geo: float | None = 1200.0,
    baro: float | None = None,
    source: str = "ADSB_RECEIVER",
    pos: str | None = "2026-07-18T10:00:00Z",
    icao24: str = "abc123",
    type_code: str | None = "C172",
    on_ground: bool = False,
) -> dict:
    """One realistic flight-data row, km_east of ACRAS1-8 (same latitude)."""
    from acras.config import CFG

    st = CFG.stations["ACRAS1-8"]
    lon = st.lon + km_east / (KM_PER_DEG_LON_EQ * np.cos(np.radians(st.lat)))
    return {
        "source": source,
        "sourceId": "x",
        "dateTime": pos,
        "icao24": icao24,
        "callsign": "TEST1",
        "positionDateTime": pos,
        "lastContactDateTime": pos,
        "longitude": lon,
        "latitude": st.lat,
        "baroAltitudeM": baro,
        "geoAltitudeM": geo,
        "onGround": on_ground,
        "groundSpeedMs": 60.0,
        "trueTrackDeg": 90.0,
        "verticalRateMs": 0.0,
        "squawk": None,
        "spi": False,
        "positionSource": 0,
        "category": "A1",
        "registration": None,
        "icaoTypeCode": type_code,
        "photoUrl": None,
    }


class FakeClient:
    """Fake ApiClient for flights: a few rows per hour; raises at call index fail_at."""

    def __init__(self, hours: int, fail_at: int | None = None) -> None:
        self.hours = hours
        self.fail_at = fail_at
        self.calls = 0

    def get_json(self, path: str, params: dict[str, str]) -> list[dict]:
        idx = self.calls
        self.calls += 1
        if self.fail_at is not None and idx == self.fail_at:
            raise RuntimeError("simulated network failure")
        start = ts(params["from"])
        rows = []
        for k in range(3):
            pos = _iso_z(start + 600 * k)
            for src in ("OPENSKY", "ADSB_RECEIVER"):
                rows.append(flight_row(km_east=1.0 + k, source=src, pos=pos))
        return rows


def tracks_for(
    spans: list[tuple[float, float]],
    closest_km: float = 2.0,
    alt_m: float = 1000.0,
    icao24: str = "abc123",
) -> pd.DataFrame:
    """Reduced-track frame: one straight pass per (start, end) offset from MIDNIGHT-free epoch 0."""
    parts = [
        straight_track(
            _ST1(), closest_km, alt_m, 60.0, (a + b) / 2, b - a, icao24=icao24
        )
        for a, b in spans
    ]
    out = pd.concat(parts, ignore_index=True)
    out["callsign"] = "TEST1"
    out["type_code"] = "C172"
    return out


def _ST1() -> Station:
    from acras.config import CFG

    return CFG.stations["ACRAS1-8"]


_METEO_CURRENT = {
    "interval": 900,
    "wind_speed_10m": 3.3,
    "wind_direction_10m": 13,
    "wind_gusts_10m": 7.6,
    "relative_humidity_2m": 93,
    "surface_pressure": 957.3,
    "cloud_cover": 100,
}


def meteo_row(
    lat: float = 46.31,
    lon: float = 6.13,
    temp: float = 5.0,
    ts: str = "2026-01-12T10:00:00Z",
    kind: str = "GRID",
    success: bool = True,
    content: dict | None | str = "default",
) -> dict:
    """One meteo-data/historic record; content="default" builds a realistic payload."""
    if isinstance(content, str):
        current = {**_METEO_CURRENT, "time": ts[:16], "temperature_2m": temp}
        content = {"latitude": lat, "longitude": lon, "elevation": 451.0, "current": current}
    return {
        "id": f"{kind}-{lat}-{lon}-{ts}",
        "kind": kind,
        "zoneId": "z",
        "stationId": None,
        "dateTime": ts,
        "latitude": lat,
        "longitude": lon,
        "success": success,
        "httpStatusCode": 200 if success else 503,
        "content": content,
    }


class FakeMeteoClient:
    """Fake ApiClient for meteo: one GRID record per requested day-window."""

    def __init__(self) -> None:
        self.calls = 0

    def get_json(self, path: str, params: dict[str, str]) -> list[dict]:
        self.calls += 1
        return [meteo_row(ts=params["from"], temp=3.0)]


class FakeSonicClient:
    """Fake ApiClient for sound: one synthetic second per requested second."""

    def __init__(self, empty: bool = False) -> None:
        self.empty = empty
        self.calls = 0

    def get_json(self, path: str, params: dict[str, str]) -> dict:
        self.calls += 1
        a, b = ts(params["from"]), ts(params["to"])
        return historic_payload(a, 0 if self.empty else b - a)


def _flat_block(station: str, start: int, n: int, level_db: float):
    """SoundBlock of n consecutive seconds from start, every LF bin at level_db."""
    from acras.sound import _STREAMS, SoundBlock

    t = np.arange(start, start + n, dtype=np.int64)
    arrays = {f: np.zeros((n, w), dtype=np.int16) for f, _, w in _STREAMS}
    arrays["lf"][:] = int(level_db)
    return SoundBlock(station, t, **arrays)


def night_block(level_db: float, station: str = "ACRAS2-8", n: int = 60):
    """n seconds inside the fault hours (01:00 UTC)."""
    return _flat_block(station, ts("2026-07-18T01:00:00Z"), n, level_db)


def noon_block(level_db: float, station: str = "ACRAS2-8", n: int = 60):
    """n seconds outside the fault hours (12:00 UTC)."""
    return _flat_block(station, ts("2026-07-18T12:00:00Z"), n, level_db)


def block_with_seconds(n: int, station: str = "ACRAS1-8"):
    """n consecutive seconds from the start of an hour."""
    return _flat_block(station, ts("2026-07-18T12:00:00Z"), n, -100.0)


def quality_row(
    station: str,
    day,
    kind: str = "study",
    n_records: int = 86_400,
    complete_hours: int = 24,
    fault: bool | None = None,
) -> dict:
    return {
        "station": station,
        "day": day.isoformat(),
        "kind": kind,
        "n_records": n_records,
        "complete_hours": complete_hours,
        "fault": fault,
    }


def write_quality(cfg, rows: list[dict]) -> None:
    path = cfg.data_dir() / "interim" / "quality.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=list(quality_row("s", datetime(2026, 1, 1)).keys()))
    df["fault"] = df["fault"].astype(object)
    df.to_parquet(path, index=False)


def mark_flights_done(cfg, days) -> None:
    """Write a flights _done.txt listing all 24 hours of each given date."""
    from acras.api import iso

    path = cfg.data_dir() / "raw" / "flights" / "_done.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    start = {int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp()) for d in days}
    lines = [iso(s + h * 3600) for s in sorted(start) for h in range(24)]
    with path.open("a") as fh:
        fh.write("\n".join(lines) + "\n")


def block_with_peak(az_bin: int, el_bin: int, station: str = "ACRAS1-8", n: int = 1):
    """n seconds from NOON whose direction peaks sit at az_bin / el_bin."""
    blk = _flat_block(station, NOON, n, 20.0)
    blk.lf_az[:, az_bin] = 50
    blk.lf_el[:, el_bin] = 50
    return blk


def _peak_block(station: str, t: np.ndarray, az_bin: np.ndarray, el_bin: np.ndarray, level):
    blk = _flat_block(station, int(t[0]), len(t), 20.0)
    rows = t - t[0]
    blk.lf[:] = (20 + np.asarray(level))[:, None].astype(np.int16)
    blk.lf_az[rows, az_bin] = 50
    blk.lf_el[rows, el_bin] = 50
    return blk


def block_following(
    track: pd.DataFrame,
    station: Station,
    delta_s: float,
    temp_c: float,
    az_noise: bool = False,
    level_rise_db: float = 0.0,
):
    """Sound whose direction peaks follow the aircraft's apparent azimuth/elevation.

    Seconds with slant <= 1 km get level_rise_db added; az_noise draws random azimuth peaks
    (as when the azimuth is meaningless overhead).
    """
    from acras.geometry import apparent_geometry

    app = apparent_geometry(track, station, temp_c, delta_s).drop_duplicates("ts_sound")
    t = app["ts_sound"].to_numpy(dtype=np.int64)
    rng = np.random.default_rng(0)
    az = np.round(app["azimuth_deg"].to_numpy() / 2).astype(int) % 180
    if az_noise:
        az = rng.integers(0, 180, len(t))
    el = np.clip(np.round(app["elevation_deg"].to_numpy() / 2), 0, 44).astype(int)
    level = np.where(app["slant_km"].to_numpy() <= 1.0, level_rise_db, 0.0)
    return _peak_block(station.name, t, az, el, level)


def random_block(track: pd.DataFrame, station: Station = ST1, seed: int = 1):
    """Sound over the track's time span with random direction peaks."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(track["ts"].min()), int(track["ts"].max()) + 40, dtype=np.int64)
    return _peak_block(
        station.name, t, rng.integers(0, 180, len(t)), rng.integers(0, 45, len(t)), np.zeros(len(t))
    )


SYNTH_START = 1_784_340_000  # a multiple of hum_step_s


def synthetic_block(
    n: int = 900,
    station: str = "ACRAS1-8",
    start_ts: int = SYNTH_START,
    tone_hz: int | None = None,
    burst: tuple[int, int, int, float] | None = None,
    fixed_dir: tuple[int, int] | None = None,
    az_ramp_deg_s: float | None = None,
    el_bin: int | None = None,
    noise_db: float = 1.0,
    seed: int = 0,
):
    """n consecutive seconds of low-noise sound.

    tone_hz: a constant +30 dB hum on the 5 LF bins tone_hz..tone_hz+4.
    burst=(start, end, freq_hz, db): +db on bins freq_hz..freq_hz+4 for indices start <= i < end.
    fixed_dir=(az_bin, el_bin): a source of level 20 at that direction in every second.
    az_ramp_deg_s: the azimuth peak sweeps at that rate (overrides the fixed azimuth).
    el_bin: elevation peak bin (overrides the fixed elevation).
    Without any direction argument the az/el arrays are zero (no peak).
    """
    from acras.sound import _STREAMS, SoundBlock

    rng = np.random.default_rng(seed)
    t = start_ts + np.arange(n, dtype=np.int64)
    arrays = {f: np.zeros((n, w), dtype=np.int16) for f, _, w in _STREAMS}
    arrays["lf"][:] = np.rint(-60 + rng.normal(0, noise_db, (n, 801))).astype(np.int16)
    arrays["vlf"][:] = np.rint(-50 + rng.normal(0, noise_db, (n, 200))).astype(np.int16)
    if tone_hz is not None:
        arrays["lf"][:, tone_hz : tone_hz + 5] += 30
    if burst is not None:
        b0, b1, freq, db = burst
        arrays["lf"][b0:b1, freq : freq + 5] += int(db)
    az_bin = np.full(n, -1)
    el = None
    if fixed_dir is not None:
        az_bin[:], el = fixed_dir[0], fixed_dir[1]
    if az_ramp_deg_s is not None:
        az_bin = (np.arange(n) * az_ramp_deg_s / 2).astype(int) % 180
    if el_bin is not None:
        el = el_bin
    rows = np.arange(n)
    has_az = az_bin >= 0
    arrays["lf_az"][rows[has_az], az_bin[has_az]] = 20
    if el is not None:
        arrays["lf_el"][rows, el] = 20
    return SoundBlock(station, t, **arrays)


def with_changed_tail(block, from_index: int):
    """Copy of `block` whose LF and VLF spectra differ from from_index on."""
    lf, vlf = block.lf.copy(), block.vlf.copy()
    lf[from_index:] += 7
    vlf[from_index:] += 7
    return type(block)(block.station, block.t, lf, vlf, block.lf_az, block.lf_el,
                       block.vlf_az, block.vlf_el)


def features_with_ramp(n: int = 100, start_ts: int = SYNTH_START, station: str = "ACRAS1-8"):
    """Features1s of n consecutive seconds; spec[:, 0] == t - start_ts, everything else 0."""
    from acras.background import N_AZ, N_EL, Features1s

    t = start_ts + np.arange(n, dtype=np.int64)
    spec = np.zeros((n, 163), dtype=np.float32)
    spec[:, 0] = t - start_ts
    return Features1s(
        station, t, spec, np.zeros((n, N_AZ), np.float32), np.zeros((n, N_EL), np.float32),
        np.ones(n, dtype=bool),
    )


def drop_seconds(f, offsets):
    """Copy of Features1s `f` without the seconds at the given row offsets."""
    keep = np.ones(len(f.t), dtype=bool)
    keep[list(offsets)] = False
    return type(f)(f.station, f.t[keep], f.spec[keep], f.az[keep], f.el[keep], f.hum_ok[keep])


def labels_from_runs(runs, start_ts: int = SYNTH_START):
    """Labels frame (ts, label) from consecutive runs [(Label, n_seconds), ...]."""
    labels = np.concatenate([np.full(n, int(lab), dtype=np.int8) for lab, n in runs])
    return pd.DataFrame({"ts": start_ts + np.arange(len(labels), dtype=np.int64), "label": labels})


def labels_with_prop(n: int = 900, prop: tuple[int, int] = (400, 460), start_ts: int = SYNTH_START):
    """NONE labels with a PROP block [prop) and CFG.margin_s UNSURE seconds on both sides."""
    from acras.labels import Label

    m = CFG.margin_s
    return labels_from_runs(
        [
            (Label.NONE, prop[0] - m),
            (Label.UNSURE, m),
            (Label.PROP, prop[1] - prop[0]),
            (Label.UNSURE, m),
            (Label.NONE, n - prop[1] - m),
        ],
        start_ts,
    )


def one_hot_density(az_bin: int, el_bin: int):
    """Noise density [180, 45] that is 1 in one cell and 0 elsewhere."""
    d = np.zeros((180, 45), dtype=np.float32)
    d[az_bin, el_bin] = 1.0
    return d


def windows_with_peak(n: int, az_bin: int, el_bin: int, W: int = CFG.window_s):
    """WindowArrays whose every second peaks at (az_bin, el_bin); nd zeros."""
    from acras.dataset import WindowArrays

    az = np.zeros((n, W, 180), dtype=np.float16)
    el = np.zeros((n, W, 45), dtype=np.float16)
    az[:, :, az_bin] = 1
    el[:, :, el_bin] = 1
    return WindowArrays(np.zeros((n, W, 163), np.float16), az, el, np.zeros((n, W), np.float32))


def write_slot(
    cfg, station: str, day: date, kind: str, n: int = 900, prop: bool = True
) -> None:
    """Sound, labels and a slots.parquet row for one slot of n seconds from 10:00 UTC of `day`.

    Labels: whole day NONE except (if `prop`) a PROP block 300..360 s into the slot.
    """
    from acras.download import SoundSlot, load_slots, save_slots, slot_path, slots_path
    from acras.labels import Label, save_labels
    from acras.sound import save_sound

    start = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()) + 10 * 3600
    slot = SoundSlot(station, start, start + n, kind)
    path = slot_path(cfg, slot)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_sound(synthetic_block(n=n, station=station, start_ts=start), path)
    day0 = start - 10 * 3600
    label = np.full(86_400, int(Label.NONE), dtype=np.int8)
    if prop:
        label[start - day0 + 300 : start - day0 + 360] = int(Label.PROP)
    save_labels(
        cfg, station, day,
        pd.DataFrame({"ts": day0 + np.arange(86_400, dtype=np.int64), "label": label}),
    )
    old = load_slots(cfg) if slots_path(cfg).exists() else []
    save_slots(cfg, old + [slot])


def random_windows(n: int, W: int = CFG.window_s, seed: int = 0):
    """WindowArrays of n windows: spec ~ N(0, 1) dB, random direction arrays, nd zeros."""
    from acras.dataset import WindowArrays

    rng = np.random.default_rng(seed)
    return WindowArrays(
        rng.normal(0, 1, (n, W, 163)).astype(np.float16),
        rng.uniform(0, 10, (n, W, 180)).astype(np.float16),
        rng.uniform(0, 10, (n, W, 45)).astype(np.float16),
        np.zeros((n, W), np.float32),
    )


TONE_COLS = slice(20, 25)  # 5 LF columns (135-160 Hz)


def windows_with_tone(n: int, seed: int = 0):
    """random_windows with a +30 dB tone on TONE_COLS in every second."""
    x = random_windows(n, seed=seed)
    spec = x.spec.copy()
    spec[:, :, TONE_COLS] += 30
    return replace(x, spec=spec)


def windows_with_az_ramp(n: int, deg_s: float):
    """random_windows whose azimuth peak sweeps at deg_s (bin = floor(i * deg_s / 2))."""
    from acras.background import DEG_PER_BIN

    x = random_windows(n)
    W = x.az.shape[1]
    az = np.zeros_like(x.az)
    az[:, np.arange(W), (np.arange(W) * deg_s / DEG_PER_BIN).astype(int) % 180] = 20
    return replace(x, az=az)


def loud_and_quiet_windows():
    """Two random windows; window 0 is 20 dB louder on every LF column over the last 10 s."""
    x = random_windows(2)
    spec = x.spec.copy()
    spec[0, -10:, :123] += 20
    return replace(x, spec=spec)


def _tone_set(n: int, group: int):
    from acras.dataset import WindowSet
    from acras.labels import Label

    y = (np.arange(n) % 2).astype(np.int8)
    x = random_windows(n, seed=group)
    spec = x.spec.copy()
    spec[y == 1, :, TONE_COLS] += 30
    return WindowSet(
        x=replace(x, spec=spec),
        y=y,
        label=np.where(y == 1, Label.PROP, Label.NONE).astype(np.int8),
        station=np.full(n, "ACRAS1-8"),
        ts=SYNTH_START + CFG.window_s * np.arange(n, dtype=np.int64),
        week=np.full(n, CFG.study_weeks_summer[0]),
        group=np.full(n, group, dtype=np.int8),
    )


def separable_window_sets(n: int = 200):
    """(train, val, test) WindowSets of n windows each (groups 0, 1, 2), half PROP.

    PROP windows carry a +30 dB tone on TONE_COLS, NONE windows do not.
    """
    return _tone_set(n, 0), _tone_set(n, 1), _tone_set(n, 2)


@dataclass(frozen=True)
class Call:
    """One recorded call: the positional and keyword arguments as passed."""

    args: tuple
    kwargs: dict[str, Any]


def spy(monkeypatch: pytest.MonkeyPatch, dotted_path: str) -> list[Call]:
    """Wrap the callable at dotted_path; record each call's args/kwargs and pass it through.

    A method patched on its class records `self` as args[0].
    """
    original = pkgutil.resolve_name(dotted_path)
    calls: list[Call] = []

    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        calls.append(Call(args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(dotted_path, wrapper)
    return calls


# --- evaluation (Task 15) ---------------------------------------------------------------------

EVAL_STATION = "ACRAS1-8"


def segment_from(scores, start_ts: int = NOON, station: str = EVAL_STATION, sweep=False):
    """ScoredSegment of consecutive seconds from start_ts; sweep is one bool or one per second."""
    from acras.evaluate import ScoredSegment

    s = np.asarray(scores, dtype=np.float32)
    t = start_ts + np.arange(s.size, dtype=np.int64)
    return ScoredSegment(station, t, s, np.broadcast_to(np.asarray(sweep, dtype=bool), s.shape).copy())


def truth_row(
    pass_id: str,
    cls: str,
    arr: tuple[int, int],
    core: tuple[int, int] | None = None,
    band: str = "0-3",
    station: str = EVAL_STATION,
) -> dict:
    """One truth_passes row; `core` given = a core PROP pass with that core interval."""
    near = band == "0-3"
    return {
        "pass_id": pass_id, "station": station, "cls": cls,
        "engine": "piston" if cls == "PROP" else "unknown",
        "arr_start": arr[0], "arr_end": arr[1],
        "core_start": core[0] if core else -1, "core_end": core[1] if core else -1,
        "min_slant_km": 1.0 if near else 4.5, "elev_at_min_deg": 45.0 if near else 10.0,
        "band": band, "core": core is not None,
    }


def truth_frame(rows: list[dict]) -> pd.DataFrame:
    from acras.evaluate import TRUTH_COLS

    return pd.DataFrame(rows, columns=TRUTH_COLS)


def matched_frame(rows: list[tuple]) -> pd.DataFrame:
    """match_events-shaped frame from (start_ts, end_ts, outcome, pass_id) tuples at EVAL_STATION."""
    from acras.evaluate import MATCH_COLS

    return pd.DataFrame([(EVAL_STATION, *r) for r in rows], columns=MATCH_COLS)


_PASS_ARR = (NOON, NOON + 59)
_PASS_CORE = (NOON + 20, NOON + 39)


def scenario(
    truth_kind: str | None, sweep: bool, event_shift_s: int | None = None, event_extend_s: int = 0
):
    """(events, truth, segs): one event and at most one pass with arrival interval NOON..NOON+59.

    truth_kind: "prop_core", "prop_far" (PROP 3-6 km), "jet" or None (no pass). The event covers
    the arrival interval, extended by event_extend_s at its end; with event_shift_s it instead
    starts event_shift_s after the arrival interval ends. Every second of the segment has `sweep`.
    """
    from acras.evaluate import Event

    rows = {
        "prop_core": [truth_row("p1", "PROP", _PASS_ARR, core=_PASS_CORE)],
        "prop_far": [truth_row("p1", "PROP", _PASS_ARR, band="3-6")],
        "jet": [truth_row("p1", "JET", _PASS_ARR)],
        None: [],
    }[truth_kind]
    start, end = _PASS_ARR[0], _PASS_ARR[1] + event_extend_s
    if event_shift_s is not None:
        start, end = _PASS_ARR[1] + event_shift_s, _PASS_ARR[1] + event_shift_s + 59
    seg = segment_from(np.full(1200, 0.9), start_ts=NOON - 300, sweep=sweep)
    return [Event(EVAL_STATION, start, end, 0.9)], truth_frame(rows), [seg]


def constant_segment_with_passes(score: float, hours: int, core_props: int, jets: int):
    """(seg, truth): a constant-score segment from NOON with evenly spaced, non-overlapping passes."""
    n = hours * 3600
    k = core_props + jets
    spacing = n // (k + 1)
    rows = []
    for i in range(k):
        mid = NOON + (i + 1) * spacing
        arr = (mid - 60, mid + 60)
        if i < core_props:
            rows.append(truth_row(f"p{i}", "PROP", arr, core=(mid - 20, mid + 20)))
        else:
            rows.append(truth_row(f"j{i}", "JET", arr))
    return segment_from(np.full(n, score)), truth_frame(rows)


def two_core_passes_one_hit_one_fa_over_2h():
    """(matched, truth, segs): 2 h of finite scores, 2 core PROP passes (one hit), 1 false alarm."""
    a, b = NOON + 600, NOON + 3600
    truth = truth_frame([
        truth_row("pA", "PROP", (a, a + 119), core=(a + 40, a + 79)),
        truth_row("pB", "PROP", (b, b + 119), core=(b + 40, b + 79)),
    ])
    matched = matched_frame(
        [(a + 40, a + 79, "hit", "pA"), (NOON + 5400, NOON + 5459, "false_alarm", None)]
    )
    return matched, truth, [segment_from(np.full(7200, 0.1))]


def core_pass_with_nan_scores(frac_nan: float):
    """(matched, truth, segs): one undetected core PROP pass whose first frac_nan core seconds are NaN."""
    core = (NOON + 640, NOON + 679)
    scores = np.full(3600, 0.1)
    n_nan = round(frac_nan * (core[1] - core[0] + 1))
    scores[core[0] - NOON : core[0] - NOON + n_nan] = np.nan
    truth = truth_frame([truth_row("p1", "PROP", (NOON + 600, NOON + 719), core=core)])
    return matched_frame([]), truth, [segment_from(scores)]


def truth_for(track: pd.DataFrame, type_code: str, cfg) -> pd.DataFrame:
    """truth_passes at ACRAS1-8 for one straight track: passes and 1-s tracks built from it."""
    from acras.evaluate import truth_passes
    from acras.flights import build_passes
    from acras.geometry import interpolate_tracks

    trk = track.assign(type_code=type_code, callsign="TEST1")
    return truth_passes(
        build_passes(trk, cfg), interpolate_tracks(trk, cfg.pass_gap_s), cfg.stations[EVAL_STATION],
        cfg.default_temp_c, cfg.delay_offset_s[EVAL_STATION], cfg,
    )


_SPIKE_S = 5


def _f32_at_most(h: float) -> np.float32:
    """The float32 nearest h from below, so a threshold equal to a spike never exceeds h itself."""
    x = np.float32(h)
    return x if float(x) <= h else np.nextafter(x, np.float32(0))


def _noise_hour(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0.0, 0.3, 3600).astype(np.float32)


def one_hour_noise_with_spikes(heights: list[float], start_ts: int = NOON, seed: int = 0):
    """([seg], empty truth): an hour of low noise with isolated 5-s false spikes every 10 min."""
    scores = _noise_hour(seed)
    for i, h in enumerate(heights):
        scores[600 * (i + 1) : 600 * (i + 1) + _SPIKE_S] = _f32_at_most(h)
    return [segment_from(scores, start_ts=start_ts)], truth_frame([])


def spikes_on_plateau(plateau: float, heights: list[float], start_ts: int = NOON, seed: int = 0):
    """([seg], empty truth): an hour of low noise with a 20-min plateau carrying 5-s false spikes."""
    scores = _noise_hour(seed)
    scores[600:1800] = _f32_at_most(plateau)
    for i, h in enumerate(heights):
        scores[600 + 300 * (i + 1) : 600 + 300 * (i + 1) + _SPIKE_S] = _f32_at_most(h)
    return [segment_from(scores, start_ts=start_ts)], truth_frame([])


# --- detector (Task 16) -----------------------------------------------------------------------


class MeanModel:
    """WindowModel: sigmoid of the window's mean spec value (dB)."""

    def fit(self, train, val) -> None:
        """Nothing to learn."""

    def _logit(self, x) -> np.ndarray:
        return x.spec.astype(np.float64).mean(axis=(1, 2))

    def predict_proba(self, x) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self._logit(x)))

    def save(self, path) -> None:
        path.mkdir(parents=True, exist_ok=True)

    @classmethod
    def load(cls, path) -> Self:
        return cls()


class MeanNdModel(MeanModel):
    """MeanModel whose logit also gains 1e3 x the window mean of x.nd."""

    def _logit(self, x) -> np.ndarray:
        return super()._logit(x) + 1e3 * x.nd.astype(np.float64).mean(axis=1)


def bundle_with(model, noise_maps=None, config=None, provenance=None, fitted: bool = False):
    """ModelBundle of `model` (threshold 0.5); `config` overrides scoring_config(CFG).

    fitted: fit the model on separable_window_sets() first. The kind is the MODEL_TYPES key of
    the model's class (tests register theirs with monkeypatch.setitem), else the class name.
    BUILTIN_KINDS are looked up too, so "cnn" resolves whether or not it is registered yet.
    """
    from acras.detector import BUILTIN_KINDS, MODEL_TYPES, ModelBundle, scoring_config

    if fitted:
        train, val, _ = separable_window_sets()
        model.fit(train, val)
    kind = next(
        (k for k in (*MODEL_TYPES, *BUILTIN_KINDS) if MODEL_TYPES[k] is type(model)),
        type(model).__name__,
    )
    return ModelBundle(
        model, kind, dict(noise_maps or {}), 0.5, {**scoring_config(CFG), **(config or {})},
        dict(provenance or {}),
    )
