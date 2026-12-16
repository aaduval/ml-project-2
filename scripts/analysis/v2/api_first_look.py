"""Read-only first look at the ACRAS API.

Run one step at a time, for example:

    uv run python -I scripts/analysis/v2/api_first_look.py hello --stations 12

Raw replies are saved gzipped under data/v2/exploration/raw/ (git-ignored). Only aggregate numbers are printed.
The API key is read from .env and never printed. No RAW channel is ever requested.

Throwaway code: the real API client is src/acras_v2/api.py.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from dotenv import dotenv_values
from websockets.exceptions import InvalidStatus
from websockets.sync.client import connect

from acras_v2.api import RawCache
from acras_v2.config import DATA

ROOT = Path(__file__).resolve().parents[3]
RAW = DATA / "exploration" / "raw"
WS_URL = "wss://acras.iav.ch/api/live"
USER_AGENT = "acras-exploration/0.1"
REPLAY_MAX_S = 600  # per the API documentation, without RAW


# --------------------------------------------------------------------------- connection


def api_key() -> str:
    key = dotenv_values(ROOT / ".env").get("ACRAS_API_KEY")
    if not key:
        sys.exit("ACRAS_API_KEY missing from .env")
    return key.strip()


def open_ws():
    try:
        return connect(
            WS_URL,
            additional_headers={"X-Api-Key": api_key()},
            user_agent_header=USER_AGENT,
            max_size=None,
            open_timeout=20,
        )
    except InvalidStatus as exc:
        sys.exit(f"WebSocket upgrade refused: HTTP {exc.response.status_code}")


def parse_time(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def save_jsonl_gz(path: Path, texts: list[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for t in texts:
            f.write(t)
            f.write("\n")
    return path.stat().st_size


def load_jsonl_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def collect_for(ws, seconds: float) -> list[str]:
    """Collect text messages for a fixed time (live subscriptions)."""
    out, end = [], time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        try:
            msg = ws.recv(timeout=left)
        except TimeoutError:
            break
        if isinstance(msg, str):
            out.append(msg)
    return out


def replay(ws, request_id: int, body: dict, timeout_s: float = 120) -> tuple[list[str], dict]:
    """Send one REPLAY and collect its messages until REPLAY_END, REPLAY_CANCELLED or ERROR."""
    t0 = time.perf_counter()
    ws.send(json.dumps({"kind": "REPLAY", "requestId": request_id, **body}))
    texts, first_at, end_kind, nbytes = [], None, None, 0
    while True:
        msg = ws.recv(timeout=timeout_s)
        if not isinstance(msg, str):
            continue  # binary RAW frames are never requested
        nbytes += len(msg.encode("utf-8"))
        m = json.loads(msg)
        if m.get("requestId") not in (request_id, None):
            continue
        if m.get("requestId") is None and m.get("kind") != "ERROR":
            continue  # live stream messages, not ours
        texts.append(msg)
        if first_at is None:
            first_at = time.perf_counter() - t0
        if m["kind"] in ("REPLAY_END", "REPLAY_CANCELLED", "ERROR"):
            end_kind = m["kind"]
            if m["kind"] == "ERROR":
                print(f"  ERROR {m.get('code')}: {m.get('message')}")
            break
    timing = {
        "wall_s": round(time.perf_counter() - t0, 2),
        "first_message_s": round(first_at or 0, 2),
        "bytes": nbytes,
        "end": end_kind,
    }
    return texts, timing


# --------------------------------------------------------------------------- steps


def cmd_hello(args):
    """Connect, read WELCOME, optionally SUBSCRIBE by stations to HEALTH to read the station metadata."""
    t0 = time.perf_counter()
    with open_ws() as ws:
        welcome = json.loads(ws.recv(timeout=10))
        print(f"connected in {time.perf_counter() - t0:.2f} s")
        print({k: welcome.get(k) for k in ("kind", "proto", "serverTime")})
        if not args.stations:
            return
        ws.send(json.dumps({"kind": "SUBSCRIBE", "channels": ["HEALTH"], "stations": args.stations}))
        texts = collect_for(ws, args.listen)
        ws.send(json.dumps({"kind": "UNSUBSCRIBE"}))
    save_jsonl_gz(RAW / f"hello_{'_'.join(map(str, args.stations))}.jsonl.gz", texts)
    kinds = Counter(json.loads(t)["kind"] for t in texts)
    print("messages:", dict(kinds))
    for t in texts:
        m = json.loads(t)
        if m["kind"] == "SUBSCRIBED":
            print("SUBSCRIBED keys:", sorted(m))
            for s in m.get("stations") or []:
                print("  station:", s)
        elif m["kind"] == "ERROR":
            print("  ERROR:", m.get("code"), m.get("message"))
        elif m["kind"] == "STATION_HEALTH":
            tel = m.get("telemetry") or {}
            link = m.get("link") or {}
            print(
                f"  health station {m.get('stationId')}: online={m.get('online')} "
                f"fw={tel.get('fw')} timeValid={tel.get('timeValid')} gpsRatio={link.get('gpsRatio')} "
                f"packetsLost={link.get('packetsLost')}/{link.get('packetsReceived')}"
            )


def cmd_replay(args):
    """Replay [start, start + duration) in windows of at most 600 s, saving every window."""
    start = parse_time(args.start)
    end = start + timedelta(seconds=args.duration)
    body_common = {"channels": args.channels, "stations": args.stations, "flightMode": args.flight_mode}
    if args.zone:
        body_common["zoneId"] = args.zone
    rows = []
    with open_ws() as ws:
        ws.recv(timeout=10)  # WELCOME
        t, rid = start, 1
        while t < end:
            t_to = min(t + timedelta(seconds=REPLAY_MAX_S), end)
            body = {**body_common, "from": iso(t), "to": iso(t_to)}
            texts, timing = replay(ws, rid, body)
            name = f"{args.label}_{t.strftime('%Y%m%dT%H%M%S')}.jsonl.gz"
            gz = save_jsonl_gz(RAW / name, texts)
            kinds = Counter(json.loads(x)["kind"] for x in texts)
            print(f"{iso(t)} -> {iso(t_to)}: {timing}, gz {gz / 1e6:.2f} MB, kinds {dict(kinds)}")
            rows.append({"from": iso(t), "to": iso(t_to), **timing, "gz_bytes": gz, "kinds": dict(kinds)})
            if timing["end"] != "REPLAY_END":
                break
            t, rid = t_to, rid + 1
    meta = RAW / f"{args.label}_timing.json"
    meta.write_text(json.dumps(rows, indent=1))
    wall = sum(r["wall_s"] for r in rows)
    span = sum((parse_time(r["to"]) - parse_time(r["from"])).total_seconds() for r in rows)
    print(f"total: {span:.0f} s of data in {wall:.1f} s wall ({span / max(wall, 1e-9):.1f}x real time), "
          f"{sum(r['bytes'] for r in rows) / 1e6:.1f} MB JSON, {sum(r['gz_bytes'] for r in rows) / 1e6:.1f} MB gz")


def _load_registry() -> tuple[dict[str, dict], str | None]:
    """Stations and zone id from the replies of /api/station-registry and /api/zones that `acras-v2 download registry`
    keeps in the data folder. Empty before that command was run."""
    cache = RawCache()
    try:
        reg = RawCache.read_json(cache.registry("station-registry"))
        zones = RawCache.read_json(cache.registry("zones"))
    except FileNotFoundError:
        return {}, None
    stations = {s["name"]: {"id": s["id"], "lat": s["latitude"], "lon": s["longitude"], "alt": s["altitude"]}
                for s in reg}
    return stations, (zones[0]["id"] if zones else None)


STATIONS, ZONE_GENEVE = _load_registry()


REST_MIN_INTERVAL_S = 1.1  # the server answers 429 "At most 60 requests per minute."
_last_call = [0.0]


def rest_get(path: str, params: dict, timeout: float = 300, retries: int = 3) -> tuple[int, bytes, dict]:
    """Paced GET on the REST API, retried after a pause on 429. Returns status, decoded body, timing/size info."""
    for attempt in range(retries + 1):
        wait = _last_call[0] + REST_MIN_INTERVAL_S - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.monotonic()
        status, body, info = _rest_get_once(path, params, timeout)
        if status != 429 or attempt == retries:
            return status, body, info
        print(f"  429 on {path}, pausing 61 s", flush=True)
        time.sleep(61)
    raise AssertionError("unreachable")


def _rest_get_once(path: str, params: dict, timeout: float) -> tuple[int, bytes, dict]:
    import urllib.error
    import urllib.parse
    import urllib.request

    url = f"https://acras.iav.ch{path}" + (f"?{urllib.parse.urlencode(params)}" if params else "")
    req = urllib.request.Request(url, headers={
        "X-API-Key": api_key(), "Accept": "application/json", "Accept-Encoding": "gzip", "User-Agent": USER_AGENT,
    })
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status, enc = resp.status, resp.headers.get("Content-Encoding")
            ttfb = time.perf_counter() - t0
            wire = resp.read()
    except urllib.error.HTTPError as exc:
        status, enc, ttfb, wire = exc.code, exc.headers.get("Content-Encoding"), time.perf_counter() - t0, exc.read()
    body = gzip.decompress(wire) if enc == "gzip" else wire
    info = {"ttfb_s": ttfb, "wall_s": time.perf_counter() - t0, "wire_bytes": len(wire), "encoding": enc}
    return status, body, info


def cmd_rest(args):
    """One GET on the REST API; saves the decoded body gzipped and prints status, timing and sizes."""
    params = dict(p.split("=", 1) for p in args.param)
    status, body, info = rest_get(args.path, params, args.timeout)
    out = RAW / f"rest_{args.out}.json.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(body))
    print(f"{args.path} {params}: HTTP {status}, first byte {info['ttfb_s']:.2f} s, total {info['wall_s']:.2f} s, "
          f"wire {info['wire_bytes'] / 1e6:.2f} MB (encoding {info['encoding']}), body {len(body) / 1e6:.2f} MB, "
          f"saved gz {out.stat().st_size / 1e6:.2f} MB")
    if status != 200 or len(body) < 2000:
        print("body:", body[:1000].decode("utf-8", "replace"))


def cmd_coverage(args):
    """One short SONIC window per day and station (REST). Resumable; writes data/v2/exploration/coverage.json."""
    if not STATIONS:
        sys.exit("no station known: run `acras-v2 download registry` first")
    out_path = RAW.parent / "coverage.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out_path.read_text()) if out_path.exists() else []
    done = {(r["day"], r["station"]) for r in rows}
    d, last = date.fromisoformat(args.first), date.fromisoformat(args.last)
    n_new = 0
    while d <= last:
        for name in STATIONS:
            if (d.isoformat(), name) in done:
                continue
            t = datetime(d.year, d.month, d.day, args.hour, tzinfo=timezone.utc)
            params = {"from": iso(t), "to": iso(t + timedelta(seconds=args.seconds)), "stationName": name}
            status, body, info = rest_get("/api/sonic-data/historic", params)
            row = {"day": d.isoformat(), "station": name, "status": status, "wall_s": round(info["wall_s"], 3)}
            if status == 200:
                data = json.loads(body)
                row.update({f"n_{k}": len(v or []) for k, v in data.items()})
                lf = data.get("lfSpectrogram") or []
                if lf:
                    row["lf_median"] = float(np.median([s["values"] for s in lf]))
                for k in ("lfAzimuth", "vlfAzimuth", "vlfElevation"):
                    segs = data.get(k) or []
                    row[f"{k}_all_zero"] = bool(segs) and not any(any(s["values"]) for s in segs)
            rows.append(row)
            n_new += 1
        if n_new and d.day == 1:
            out_path.write_text(json.dumps(rows))
            print(f"{d}: {n_new} calls so far", flush=True)
        d += timedelta(days=1)
    out_path.write_text(json.dumps(rows))
    print(f"done: {n_new} new calls, {len(rows)} rows in {out_path.name}")


def cmd_coverage_summary(args):
    rows = json.loads((RAW.parent / "coverage.json").read_text())
    full = args.seconds
    for name in STATIONS:
        rs = sorted((r for r in rows if r["station"] == name), key=lambda r: r["day"])
        n = Counter("error" if r["status"] != 200 else "full" if r.get("n_lfSpectrogram", 0) == full
                    else "empty" if r.get("n_lfSpectrogram", 0) == 0 else "partial" for r in rs)
        print(f"\n== {name}: {len(rs)} days probed, {dict(n)}, statuses {dict(Counter(r['status'] for r in rs))}, "
              f"median call {np.median([r['wall_s'] for r in rs]):.2f} s")
        uneven = [r["day"] for r in rs if r["status"] == 200 and len({v for k, v in r.items() if k.startswith("n_")}) > 1]
        print(f"   days where the six arrays have different lengths: {len(uneven)} {uneven[:5]}")
        by_month: dict[str, Counter] = defaultdict(Counter)
        for r in rs:
            by_month[r["day"][:7]]["up" if r.get("n_lfSpectrogram", 0) > 0 else "down"] += 1
        print("   month: days up/probed | VLF azimuth all-zero days | median LF level")
        for m, c in sorted(by_month.items()):
            mr = [r for r in rs if r["day"].startswith(m) and r.get("n_lfSpectrogram", 0) > 0]
            vz = sum(r.get("vlfAzimuth_all_zero", False) for r in mr)
            lev = np.median([r["lf_median"] for r in mr]) if mr else float("nan")
            print(f"   {m}: {c['up']:2d}/{c['up'] + c['down']:2d} | {vz:2d} | {lev:6.1f}")
        # longest runs of down days
        runs, cur = [], []
        for r in rs:
            if r.get("n_lfSpectrogram", 0) == 0:
                cur.append(r["day"])
            elif cur:
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        runs.sort(key=len, reverse=True)
        print("   longest gaps (days):", [(g[0], g[-1], len(g)) for g in runs[:6]])


def cmd_profile_start(args):
    """Binary search for the first day with METEO PROFILE records (REST, 09-12 UTC windows)."""
    lo, hi = date.fromisoformat(args.without), date.fromisoformat(args.with_)
    while (hi - lo).days > 1:
        mid = lo + (hi - lo) // 2
        _, body, _ = rest_get("/api/meteo-data/historic",
                              {"from": f"{mid}T09:00:00Z", "to": f"{mid}T12:00:00Z", "zoneId": ZONE_GENEVE})
        n = sum(r.get("kind") == "PROFILE" for r in json.loads(body))
        print(mid, "PROFILE records:", n)
        lo, hi = (lo, mid) if n else (mid, hi)
    print("first day with profiles:", hi)


def cmd_flight_sample(args):
    """Full days of flight data (REST, 24 one-hour calls per day), one gz file per day."""
    for day in args.days:
        out = RAW / f"flightday_{day}.json.gz"
        if out.exists():
            continue
        d, rows, t0, errors = date.fromisoformat(day), [], time.perf_counter(), 0
        for h in range(24):
            t = datetime(d.year, d.month, d.day, h, tzinfo=timezone.utc)
            params = {"from": iso(t), "to": iso(t + timedelta(hours=1)), "zoneId": ZONE_GENEVE}
            status, body, _ = rest_get("/api/flight-data/historic", params)
            if status != 200:
                errors += 1
                print(f"  {iso(t)}: HTTP {status} {body[:200]!r}", flush=True)
                continue
            rows.extend(json.loads(body))
        out.write_bytes(gzip.compress(json.dumps(rows).encode()))
        print(f"{day}: {len(rows)} records, {errors} failed calls, {time.perf_counter() - t0:.1f} s, "
              f"gz {out.stat().st_size / 1e6:.1f} MB", flush=True)


# Rough hand classification of the type codes met near the stations in the sample (src/acras_v2/aircraft_types.py replaces it
# with ICAO Doc 8643). P = propeller aircraft, J = jet, H = helicopter, O = other (glider, ultralight, ...).
_JETS = """A19N A20N A21N A306 A318 A319 A320 A321 A332 A333 A339 A359 B38M B734 B737 B738 B739 B752 B762 B763
B764 B77W B788 B789 BCS1 BCS3 BE40 C17 C25A C25B C25M C510 C525 C56X C680 C68A CL30 CL35 CL60 CRJ2 CRJ9 CRJX E135
E145 E190 E195 E290 E295 E35L E50P E550 E55P E75L E75S EA50 F2TH F900 FA7X FA8X GL5T GL7T GLEX GLF4 GLF5 GLF6 HDJT
LJ45 PC24"""
_PROPS = """PC12 DH8D AT72 AT76 B350 TBM7 TBM8 SW4 P28A P28B P28S P32R PA18 C206 BE33 BE36 M20P S22T F260 CP10 WT9"""
_HELIS = """EC45 AS32 AS50 B407 B429"""
TYPE_CLASS: dict[str, str] = {
    **{t: "J" for t in _JETS.split()}, **{t: "P" for t in _PROPS.split()}, **{t: "H" for t in _HELIS.split()},
}


def passages_for(rows: list[dict], station: dict, radius_m: float, max_gap_s: float = 60):
    """Runs of positions inside the sphere, per aircraft; airborne, de-duplicated positions only."""
    seen, by_ac = set(), defaultdict(list)
    for r in rows:
        if r.get("onGround") or r.get("positionDateTime") is None:
            continue
        k = (r["icao24"], r["positionDateTime"])
        if k in seen:
            continue
        seen.add(k)
        by_ac[r["icao24"]].append(r)
    out = []
    for ac, rs in by_ac.items():
        rs.sort(key=lambda r: r["positionDateTime"])
        ts = np.array([parse_time(r["positionDateTime"]).timestamp() for r in rs])
        lat = np.array([r["latitude"] for r in rs])
        lon = np.array([r["longitude"] for r in rs])
        alt = np.array([r.get("geoAltitudeM") if r.get("geoAltitudeM") is not None
                        else r.get("baroAltitudeM") if r.get("baroAltitudeM") is not None else np.nan for r in rs])
        h = haversine_m(station["lat"], station["lon"], lat, lon)
        dz = np.nan_to_num(alt - station["alt"], nan=0.0)
        slant = np.sqrt(h**2 + dz**2)
        inside = slant < radius_m
        start = None
        for i in range(len(rs)):
            gap_break = i > 0 and ts[i] - ts[i - 1] > max_gap_s
            if start is not None and (not inside[i] or gap_break):
                out.append((ac, rs, start, i - 1, slant, alt))
                start = None
            if inside[i] and start is None:
                start = i
        if start is not None:
            out.append((ac, rs, start, len(rs) - 1, slant, alt))
    result = []
    for ac, rs, a, b, slant, alt in out:
        types = [r.get("icaoTypeCode") for r in rs if r.get("icaoTypeCode")]
        tc = types[0] if types else None
        result.append({
            "icao24": ac, "type": tc, "class": TYPE_CLASS.get(tc, "?") if tc else "unknown",
            "start": rs[a]["positionDateTime"], "duration_s": parse_time(rs[b]["positionDateTime"]).timestamp()
            - parse_time(rs[a]["positionDateTime"]).timestamp(),
            "min_slant_m": float(np.min(slant[a:b + 1])), "min_alt_agl_m": float(np.nanmin(alt[a:b + 1]) - station["alt"])
            if np.isfinite(alt[a:b + 1]).any() else None,
            "n_positions": b - a + 1,
        })
    return result


def cmd_passages(args):
    files = sorted(RAW.glob("flightday_*.json.gz"))
    all_types = Counter()
    for f in files:
        rows = json.loads(gzip.decompress(f.read_bytes()))
        day = f.name[len("flightday_"):-len(".json.gz")]
        wd = date.fromisoformat(day).strftime("%a")
        srcs = Counter(r.get("source") for r in rows)
        print(f"\n== {day} ({wd}): {len(rows)} records, {len({r['icao24'] for r in rows})} aircraft, sources {dict(srcs)}")
        for name, st in STATIONS.items():
            for radius in args.radii:
                ps = passages_for(rows, st, radius * 1e3)
                cls = Counter(p["class"] for p in ps)
                if radius == args.radii[0]:
                    all_types.update(p["type"] for p in ps)
                props = [p for p in ps if p["class"] == "P"]
                print(f"   {name} < {radius} km: {len(ps)} passages {dict(cls)}; propeller types "
                      f"{dict(Counter(p['type'] for p in props))}; propeller duration median "
                      f"{np.median([p['duration_s'] for p in props]) if props else float('nan'):.0f} s, "
                      f"min AGL {min((p['min_alt_agl_m'] for p in props if p['min_alt_agl_m'] is not None), default=float('nan')):.0f} m")
    print("\ntype codes of passages at the first radius, all days:", dict(all_types.most_common()))
    unclassified = sorted(t for t in all_types if t and t not in TYPE_CLASS)
    print("unclassified type codes:", unclassified)


def cmd_probe(args):
    """Coverage: short replays at several dates, counting SONIC seconds per station and aircraft."""
    with open_ws() as ws:
        ws.recv(timeout=10)
        for rid, day in enumerate(args.dates, start=1):
            t = parse_time(day)
            body = {
                "channels": ["SONIC", "FLIGHTS"],
                "stations": args.stations,
                "from": iso(t),
                "to": iso(t + timedelta(seconds=args.seconds)),
            }
            texts, timing = replay(ws, rid, body)
            save_jsonl_gz(RAW / f"probe_{t.strftime('%Y%m%dT%H%M%S')}.jsonl.gz", texts)
            msgs = [json.loads(x) for x in texts]
            per_station = Counter(m["stationId"] for m in msgs if m["kind"] == "SONIC")
            null_lf = Counter(m["stationId"] for m in msgs if m["kind"] == "SONIC" and m.get("lf") is None)
            n_ac = [len(m.get("flights") or []) for m in msgs if m["kind"] == "FLIGHTS"]
            print(
                f"{iso(t)}: SONIC seconds {dict(per_station)} of {args.seconds}, lf null {dict(null_lf)}, "
                f"aircraft per snapshot {min(n_ac, default=0)}-{max(n_ac, default=0)}, "
                f"wall {timing['wall_s']} s, end {timing['end']}"
            )


# --------------------------------------------------------------------------- analysis


def load_messages(label: str) -> list[dict]:
    files = sorted(RAW.glob(f"{label}_*.jsonl.gz"))
    if not files:
        sys.exit(f"no files for label {label}")
    msgs = []
    for f in files:
        msgs.extend(load_jsonl_gz(f))
    return msgs


def stations_from(msgs: list[dict]) -> dict[int, dict]:
    for m in msgs:
        if m["kind"] == "REPLAY_START":
            return {s["id"]: s for s in m.get("stations") or []}
    return {}


def describe(values: np.ndarray) -> str:
    if values.size == 0:
        return "empty"
    p = np.percentile(values, [0, 1, 50, 99, 100])
    return (f"min {p[0]:g}, p1 {p[1]:g}, median {p[2]:g}, p99 {p[3]:g}, max {p[4]:g}, "
            f"mean {values.mean():.2f}, integers {bool(np.all(np.mod(values, 1) == 0))}")


def cmd_sonic(args):
    msgs = load_messages(args.label)
    stations = stations_from(msgs)
    print("stations:", stations)
    sonic = [m for m in msgs if m["kind"] == "SONIC"]
    by_station: dict[int, list[dict]] = defaultdict(list)
    for m in sonic:
        by_station[m["stationId"]].append(m)
    span_s = None
    starts = [parse_time(m["from"]) for m in msgs if m["kind"] == "REPLAY_START"]
    ends = [parse_time(m["to"]) for m in msgs if m["kind"] == "REPLAY_START"]
    if starts:
        span_s = int((max(ends) - min(starts)).total_seconds())
    for sid, ms in sorted(by_station.items()):
        times = [parse_time(m["time"]) for m in ms]
        uniq = sorted(set(times))
        subsec = sum(1 for t in uniq if t.microsecond)
        gaps = [(b - a).total_seconds() for a, b in zip(uniq, uniq[1:])]
        size = sum(len(json.dumps(m, separators=(",", ":"))) for m in ms)
        print(f"\n== station {sid}: {len(ms)} SONIC messages, {len(uniq)} distinct seconds of {span_s}, "
              f"duplicates {len(ms) - len(uniq)}, non-integer seconds {subsec}, "
              f"gaps > 1 s: {sum(g > 1 for g in gaps)} (largest {max(gaps, default=0):.0f} s), "
              f"compact JSON {size / 1e6:.1f} MB")
        print("   message keys:", sorted(ms[0]))
        for band in ("lf", "vlf"):
            n_null_band = sum(m.get(band) is None for m in ms)
            print(f"   {band}: band null in {n_null_band} s")
            for arr in ("spectrogram", "azimuth", "elevation"):
                rows = [m[band][arr] for m in ms if m.get(band) and m[band].get(arr) is not None]
                n_null = sum(1 for m in ms if m.get(band) and m[band].get(arr) is None)
                lengths = Counter(len(r) for r in rows)
                if not rows:
                    print(f"     {arr}: no data ({n_null} null)")
                    continue
                common = lengths.most_common(1)[0][0]
                x = np.array([r for r in rows if len(r) == common], dtype=float)
                nonfinite = int(np.sum(~np.isfinite(x)))
                const_rows = int(np.sum(np.ptp(x, axis=1) == 0))
                print(f"     {arr}: null {n_null}, lengths {dict(lengths)}, {describe(x[np.isfinite(x)])}, "
                      f"non-finite {nonfinite}, constant rows {const_rows}")
                if arr == "spectrogram":
                    med = np.median(x, axis=0)
                    k = len(med)
                    idx = [0, k // 8, k // 4, k // 2, 3 * k // 4, k - 1]
                    print(f"       median per bin at idx {idx}: {[round(float(med[i]), 1) for i in idx]}")
                    tmed = np.median(x, axis=1)
                    print(f"       per-second median over bins: {describe(tmed)}")


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6_371_000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(np.asarray(lon2) - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def cmd_flights(args):
    msgs = load_messages(args.label)
    stations = stations_from(msgs)
    states = []
    for m in msgs:
        if m["kind"] == "FLIGHTS":
            states.extend(m.get("flights") or [])
        elif m["kind"] == "FLIGHTS_DELTA":
            states.extend(m.get("upserts") or [])
    print(f"{len(states)} flight states, kinds {dict(Counter(m['kind'] for m in msgs))}")
    if not states:
        return
    fields = sorted({k for s in states for k in s})
    print("fields filled (share of states):")
    for k in fields:
        print(f"   {k}: {np.mean([s.get(k) is not None for s in states]):.3f}")
    by_ac: dict[str, list[dict]] = defaultdict(list)
    for s in states:
        by_ac[s["icao24"]].append(s)
    n_ac = len(by_ac)
    no_type = [a for a, ss in by_ac.items() if not any(s.get("icaoTypeCode") for s in ss)]
    print(f"\n{n_ac} aircraft; without icaoTypeCode in any state: {len(no_type)} ({len(no_type) / n_ac:.1%})")
    print("sources (states):", dict(Counter(s.get("source") for s in states)))
    print("sourceId (states):", dict(Counter(s.get("sourceId") for s in states)))
    print("category (aircraft):", dict(Counter(ss[-1].get("category") for ss in by_ac.values())))
    print("onGround (states):", dict(Counter(s.get("onGround") for s in states)))
    lat = np.array([s["latitude"] for s in states], dtype=float)
    lon = np.array([s["longitude"] for s in states], dtype=float)
    alt = np.array([np.nan if s.get("baroAltitudeM") is None else s["baroAltitudeM"] for s in states])
    src = np.array([s.get("source") for s in states])
    print(f"lat range {np.nanmin(lat):.2f}..{np.nanmax(lat):.2f}, lon range {np.nanmin(lon):.2f}..{np.nanmax(lon):.2f}")
    for sid, st in sorted(stations.items()):
        d = haversine_m(st["latitude"], st["longitude"], lat, lon)
        st_alt = st.get("altitude") or st.get("altitudeM") or 0.0
        slant = np.sqrt(d**2 + np.nan_to_num(alt - st_alt, nan=0.0) ** 2)
        print(f"\n== station {sid} ({st.get('name')}): horizontal distance of states, km")
        for source in sorted(set(src)):
            sel = src == source
            print(f"   {source}: {describe(d[sel] / 1e3)}")
        for radius in (5, 10, 20):
            near = slant < radius * 1e3
            acs = {states[i]["icao24"] for i in np.flatnonzero(near)}
            types = Counter(
                next((s.get("icaoTypeCode") for s in by_ac[a] if s.get("icaoTypeCode")), None) for a in acs
            )
            srcs = Counter(src[near])
            print(f"   within {radius} km slant (approx.): {len(acs)} aircraft, types {dict(types)}, "
                  f"states by source {dict(srcs)}")
        near20 = slant < 20e3
        if near20.any():
            print(f"   baro altitude of states within 20 km, m: {describe(alt[near20 & np.isfinite(alt)])}")
            # position update interval of aircraft near the station
            ivals = []
            for a in {states[i]["icao24"] for i in np.flatnonzero(near20)}:
                pts = sorted({s["positionTime"] for s in by_ac[a] if s.get("positionTime")})
                ts = [parse_time(p).timestamp() for p in pts]
                ivals.extend(np.diff(ts))
            if ivals:
                print(f"   position update interval of aircraft within 20 km, s: {describe(np.array(ivals))}")


def cmd_meteo(args):
    msgs = load_messages(args.label)
    meteo = [m for m in msgs if m["kind"] == "METEO"]
    prof = [m for m in msgs if m["kind"] == "METEO_PROFILE"]
    print(f"METEO messages {len(meteo)}, METEO_PROFILE messages {len(prof)}")
    if meteo:
        pts = [p for m in meteo for p in m.get("points") or []]
        print(f"grid points per message: {[len(m.get('points') or []) for m in meteo]}")
        print("times:", [m["time"] for m in meteo])
        for k in sorted({k for p in pts for k in p}):
            print(f"   {k}: filled {np.mean([p.get(k) is not None for p in pts]):.2f}")
    for m in prof:
        surf = m.get("surface") or {}
        print(f"profile station {m.get('stationId')} at {m.get('time')} initial={m.get('initial')}: "
              f"hours {m.get('hours')}, surface filled {sum(v is not None for v in surf.values())}/{len(surf)}, "
              f"pressure levels {[lv.get('hPa') for lv in m.get('pressureLevels') or []]}, "
              f"height levels {[lv.get('m') for lv in m.get('heightLevels') or []]}")
    if prof:
        lv = (prof[0].get("pressureLevels") or [{}])[0]
        print("pressure level keys:", sorted(lv))
        nulls = sum(v is None for p in prof for lv in p.get("pressureLevels") or []
                    for k, arr in lv.items() if isinstance(arr, list) for v in arr)
        print(f"null values across pressure levels: {nulls}")


# --------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("hello")
    p.add_argument("--stations", type=int, nargs="*", default=[])
    p.add_argument("--listen", type=float, default=5.0)
    p.set_defaults(func=cmd_hello)

    p = sub.add_parser("replay")
    p.add_argument("--label", required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--duration", type=int, default=3600)
    p.add_argument("--stations", type=int, nargs="+", required=True)
    p.add_argument("--channels", nargs="+", default=["SONIC", "FLIGHTS"])
    p.add_argument("--flight-mode", default="DELTA", choices=["SNAPSHOT", "DELTA"])
    p.add_argument("--zone")
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("rest")
    p.add_argument("--path", required=True)
    p.add_argument("--param", nargs="*", default=[], help="key=value query parameters")
    p.add_argument("--out", required=True)
    p.add_argument("--timeout", type=float, default=300)
    p.set_defaults(func=cmd_rest)

    p = sub.add_parser("coverage")
    p.add_argument("--first", default="2025-08-08")
    p.add_argument("--last", default="2026-12-07")
    p.add_argument("--hour", type=int, default=12)
    p.add_argument("--seconds", type=int, default=10)
    p.set_defaults(func=cmd_coverage)

    p = sub.add_parser("coverage-summary")
    p.add_argument("--seconds", type=int, default=10)
    p.set_defaults(func=cmd_coverage_summary)

    p = sub.add_parser("profile-start")
    p.add_argument("--without", default="2026-09-19")
    p.add_argument("--with", dest="with_", default="2026-12-06")
    p.set_defaults(func=cmd_profile_start)

    p = sub.add_parser("flight-sample")
    p.add_argument("--days", nargs="+", required=True)
    p.set_defaults(func=cmd_flight_sample)

    p = sub.add_parser("passages")
    p.add_argument("--radii", type=float, nargs="+", default=[5.0, 8.0])
    p.set_defaults(func=cmd_passages)

    p = sub.add_parser("probe")
    p.add_argument("--stations", type=int, nargs="+", required=True)
    p.add_argument("--dates", nargs="+", required=True)
    p.add_argument("--seconds", type=int, default=60)
    p.set_defaults(func=cmd_probe)

    for name, func in (("sonic", cmd_sonic), ("flights", cmd_flights), ("meteo", cmd_meteo)):
        p = sub.add_parser(name)
        p.add_argument("--label", required=True)
        p.set_defaults(func=func)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
